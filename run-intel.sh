#!/usr/bin/env bash
# Convenience wrapper for Intel laptops with a second GPU.
set -eu
cd "$(dirname "$0")"
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec ./run.sh --help ;;
        --api|--api=*|--gpu|--gpu=*|--no-gpu) echo "Use ./run.sh to choose a different device." >&2; exit 2 ;;
    esac
done
nodes=()
for dev in /sys/class/drm/renderD*; do
    [[ -r $dev/device/vendor && $(<"$dev/device/vendor") == 0x8086 ]] || continue
    [[ $(readlink -f "$dev/device") == *:00:02.0 ]] || continue
    nodes+=("${dev##*/}")
done
if ((${#nodes[@]} != 1)); then
    echo "Expected one Intel iGPU at PCI 00:02.0. Use ./run.sh for automatic selection." >&2
    exit 1
fi
export VK_LOADER_DRIVERS_SELECT='*intel*'
exec ./run.sh --build build-intel --out results/intel-igpu --api vulkan --gpu "${nodes[0]}" "$@"
