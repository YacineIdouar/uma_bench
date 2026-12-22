#!/bin/sh
# clocks.sh on a copy of the relevant part of /sys, without root: nothing real is changed.
set -u
script=$1
dir=$(mktemp -d) || exit 1
trap 'rm -rf "$dir"' EXIT
export UMA_SYSFS="$dir/sys" UMA_STATE="$dir/state"
failures=0
check() { # text command...
    text=$1
    shift
    "$@" || {
        echo "FAILED: $text"
        failures=$((failures + 1))
    }
}
fails() { ! "$@" >/dev/null 2>&1; }
all() { find "$UMA_SYSFS" -type f | sort | while read -r f; do echo "$f $(cat "$f")"; done; }
is() { [ "$(cat "$UMA_SYSFS/$1")" = "$2" ]; }

cpu() { # number min max top
    d=$UMA_SYSFS/devices/system/cpu/cpu$1/cpufreq
    mkdir -p "$d"
    echo "$2" >"$d/scaling_min_freq"
    echo "$3" >"$d/scaling_max_freq"
    echo "$4" >"$d/cpuinfo_max_freq"
}
cpu 0 400000 4700000 4700000
cpu 1 500000 3000000 4700000
cpu 20 400000 2500000 2500000
uncore=devices/system/cpu/intel_uncore_frequency/package_00_die_00
mkdir -p "$UMA_SYSFS/$uncore"
echo 400000 >"$UMA_SYSFS/$uncore/min_freq_khz"
echo 3400000 >"$UMA_SYSFS/$uncore/max_freq_khz"
echo 3400000 >"$UMA_SYSFS/$uncore/initial_max_freq_khz"
gpu=class/drm/card0/device/tile0/gt0/freq0
mkdir -p "$UMA_SYSFS/$gpu"
echo 800 >"$UMA_SYSFS/$gpu/min_freq"
echo 2300 >"$UMA_SYSFS/$gpu/max_freq"
echo 2300 >"$UMA_SYSFS/$gpu/rp0_freq"
original=$(all)
c=devices/system/cpu

check "show works" sh "$script" show >/dev/null
check "restore without lock is refused" fails sh "$script" restore
for wrong in "--cpu" "--cpu fast" "--cpu -3" "--cpu 08" "--what 3"; do
    # shellcheck disable=SC2086
    check "'$wrong' is refused" fails sh "$script" lock $wrong
done
sh "$script" lock --cpu 3500 --uncore 2400 --gpu 1500 --dry-run >"$dir/dry" || failures=$((failures + 1))
check "the dry run lists what it would write" grep -q "would write 3500000 to .*cpu0/cpufreq/scaling_max_freq" "$dir/dry"
check "the dry run changes nothing" [ "$(all)" = "$original" ]
check "the dry run saves nothing" [ ! -e "$UMA_STATE" ]

check "lock works" sh "$script" lock --cpu 3500 --uncore 2400 --gpu 1500 >/dev/null
check "CPU 0 minimum" is $c/cpu0/cpufreq/scaling_min_freq 3500000
check "CPU 0 maximum" is $c/cpu0/cpufreq/scaling_max_freq 3500000
check "CPU 1, whose maximum had to go up" is $c/cpu1/cpufreq/scaling_min_freq 3500000
check "CPU 20 stops at its own maximum" is $c/cpu20/cpufreq/scaling_max_freq 2500000
check "uncore" is $uncore/min_freq_khz 2400000
check "GPU, in MHz" is $gpu/max_freq 1500
locked=$(all)
check "a second lock is refused" fails sh "$script" lock --cpu 1000
check "and changes nothing" [ "$(all)" = "$locked" ]
check "restore works" sh "$script" restore >/dev/null
check "everything is back" [ "$(all)" = "$original" ]
check "the saved values are gone" [ ! -e "$UMA_STATE" ]

check "one clock can be locked alone" sh "$script" lock --cpu keep --uncore keep --gpu 1200 >/dev/null
check "the GPU is locked" is $gpu/min_freq 1200
check "the CPU is not" is $c/cpu0/cpufreq/scaling_max_freq 4700000
if [ "$(id -u)" != 0 ]; then # root ignores the permissions
    chmod a-w "$UMA_SYSFS/$gpu/min_freq"
    check "a failed restore is reported" fails sh "$script" restore
    check "and keeps the saved values" [ -e "$UMA_STATE" ]
    chmod u+w "$UMA_SYSFS/$gpu/min_freq"
fi
check "restore works after that" sh "$script" restore >/dev/null
check "everything is back again" [ "$(all)" = "$original" ]
UMA_STATE=/does/not/exist
check "nothing is locked if the old values cannot be saved" fails sh "$script" lock --gpu 1200
check "the GPU was left alone" [ "$(all)" = "$original" ]
[ "$failures" -eq 0 ] && echo "clocks.sh: all good"
exit "$failures"
