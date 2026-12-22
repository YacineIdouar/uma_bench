#!/bin/sh
# Builds uma_bench if needed and runs all the benchmarks.
#   ./run.sh [--build DIR] [OPTIONS]    DIR: build folder (default: build). The options go to uma-bench.
set -e
cd "$(dirname "$0")"
build=build
if [ "$1" = --build ]; then
    build=${2:?"--build needs a folder name"}
    shift 2
fi
[ -f "$build/CMakeCache.txt" ] || cmake -S . -B "$build"
cmake --build "$build" -j
exec "$build/uma-bench" all "$@"
