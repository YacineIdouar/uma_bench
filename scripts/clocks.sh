#!/bin/sh
# Fixes the clocks of the CPU, of the uncore (memory path) and of the GPU, so that a benchmark does not measure them
# going up and down. "restore" puts back exactly what was there. A reboot also undoes everything.
#
#   clocks.sh show                                  no root needed
#   sudo clocks.sh lock [--cpu MHZ] [--uncore MHZ] [--gpu MHZ] [--dry-run]
#   sudo clocks.sh restore [--dry-run]
#
# A clock without a value on the command line gets the default below. "keep" leaves it alone. The CPU value is a ceiling:
# cores that cannot reach it are fixed at their own maximum.
#
# For the tests: UMA_SYSFS (default /sys) and UMA_STATE (default /run/uma_bench_clocks) can point elsewhere.

set -u

# From 'uma-bench settle' on a Core Ultra 7 165H (45 W): with free clocks the GPU falls to about 1550 MHz when the
# P-cores compute, and its copy gets only 2.5% slower. Lock, then run 'settle' again: nothing should move.
default_cpu=2500
default_uncore=3000
default_gpu=1500

sysfs=${UMA_SYSFS:-/sys}
state=${UMA_STATE:-/run/uma_bench_clocks}
cpus=$sysfs/devices/system/cpu
dry=no
problems=0

die() {
    echo "clocks.sh: $*" >&2
    exit 1
}

value() {
    cat "$1" 2>/dev/null
}

# Every pair of limits, as "group<TAB>file of the minimum<TAB>file of the maximum<TAB>kHz per unit of the files".
limits() {
    for d in "$cpus"/cpu[0-9]*/cpufreq; do
        [ -e "$d/scaling_min_freq" ] && printf 'cpu\t%s\t%s\t1\n' "$d/scaling_min_freq" "$d/scaling_max_freq"
    done
    for d in "$cpus"/intel_uncore_frequency/package_*; do
        [ -e "$d/min_freq_khz" ] && printf 'uncore\t%s\t%s\t1\n' "$d/min_freq_khz" "$d/max_freq_khz"
    done
    for d in "$sysfs"/class/drm/card*/device/tile*/gt0/freq0; do # Intel, xe driver; gt1 is the video engine
        [ -e "$d/min_freq" ] && printf 'gpu\t%s\t%s\t1000\n' "$d/min_freq" "$d/max_freq"
    done
    for d in "$sysfs"/class/drm/card*; do # Intel, i915 driver
        [ -e "$d/gt_min_freq_mhz" ] && printf 'gpu\t%s\t%s\t1000\n' "$d/gt_min_freq_mhz" "$d/gt_max_freq_mhz"
    done
}

put() { # value file
    if [ "$dry" = yes ]; then
        echo "would write $1 to $2"
        return
    fi
    if ! { echo "$1" >"$2"; } 2>/dev/null; then
        echo "clocks.sh: cannot write $1 to $2" >&2
        problems=$((problems + 1))
        return
    fi
    got=$(value "$2")
    if [ "$got" != "$1" ]; then
        echo "clocks.sh: wrote $1 to $2, but it reads $got" >&2
        problems=$((problems + 1))
    fi
}

# Linux refuses a minimum above the maximum, even for an instant: widen before narrowing.
put_pair() { # new_min new_max file_min file_max
    if [ "$1" -gt "$(value "$4")" ]; then
        put "$2" "$4"
        put "$1" "$3"
    else
        put "$1" "$3"
        put "$2" "$4"
    fi
}

# The highest value that the hardware accepts, next to a file of limits; empty if unknown.
ceiling() {
    d=${1%/*}
    for f in cpuinfo_max_freq rp0_freq gt_RP0_freq_mhz initial_max_freq_khz; do
        [ -r "$d/$f" ] && value "$d/$f" && return
    done
}

show() {
    limits | while IFS='	' read -r group min max unit; do
        now=
        d=${min%/*}
        for f in scaling_cur_freq current_freq_khz act_freq gt_act_freq_mhz; do
            [ -r "$d/$f" ] && now=$(value "$d/$f") && break
        done
        name=${d#"$sysfs"/}
        name=${name#devices/system/cpu/}
        name=${name#class/drm/}
        printf '%-7s %-52s %5d to %5d MHz' "$group" "$name" $(($(value "$min") * unit / 1000)) \
            $(($(value "$max") * unit / 1000))
        [ -n "$now" ] && printf ', now %d' $((now * unit / 1000))
        echo
    done
    [ -e "$state" ] && echo "locked: 'restore' will put back the values saved in $state"
    return 0
}

lock() {
    [ -e "$state" ] && die "already locked; run 'restore' first ($state holds the original values)"
    list=$(limits)
    [ -n "$list" ] || die "no clock can be set on this machine"
    if [ "$dry" = no ]; then
        # first the way back, then the changes; a partial file must not look like a complete one
        (umask 022 && echo "$list" | while IFS='	' read -r _ min max _; do
            printf '%s\t%s\t%s\t%s\n' "$(value "$min")" "$(value "$max")" "$min" "$max"
        done >"$state.tmp") && mv "$state.tmp" "$state" || die "cannot save the current values in $state (root needed)"
    fi
    while IFS='	' read -r group min max unit; do
        case $group in
            cpu) mhz=$cpu ;;
            uncore) mhz=$uncore ;;
            *) mhz=$gpu ;;
        esac
        [ "$mhz" = keep ] && continue
        want=$((mhz * 1000 / unit))
        top=$(ceiling "$min")
        [ -n "$top" ] && [ "$want" -gt "$top" ] && want=$top
        put_pair "$want" "$want" "$min" "$max"
    done <<LIST
$list
LIST
}

restore() {
    [ -e "$state" ] || die "nothing to restore: $state does not exist"
    while IFS='	' read -r old_min old_max min max; do
        put_pair "$old_min" "$old_max" "$min" "$max"
    done <"$state"
    [ "$dry" = yes ] && return
    [ "$problems" -eq 0 ] || die "$problems values could not be restored; $state is kept"
    rm "$state"
}

[ $# -ge 1 ] || set -- help
command=$1
shift
cpu=$default_cpu uncore=$default_uncore gpu=$default_gpu
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) dry=yes ;;
        --cpu | --uncore | --gpu)
            [ $# -ge 2 ] || die "$1 needs a value in MHz, or 'keep'"
            case $2 in
                keep) ;;
                '' | *[!0-9]* | 0*) die "$1: '$2' is not a number of MHz" ;;
            esac
            case $1 in
                --cpu) cpu=$2 ;;
                --uncore) uncore=$2 ;;
                --gpu) gpu=$2 ;;
            esac
            shift
            ;;
        *) die "unknown option $1" ;;
    esac
    shift
done

case $command in
    show) show ;;
    lock)
        lock
        [ "$problems" -eq 0 ] || die "$problems values were not accepted; 'restore' still puts everything back"
        [ "$dry" = yes ] || show
        ;;
    restore)
        restore
        [ "$dry" = yes ] || show
        ;;
    *)
        sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
        [ "$command" = help ] || exit 1
        ;;
esac
