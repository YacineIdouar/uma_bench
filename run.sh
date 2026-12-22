#!/bin/sh
# Builds uma_bench if needed and runs all the benchmarks.
#   ./run.sh [--build DIR] [--cxx COMPILER] [OPTIONS]
# DIR: build folder (default: build). COMPILER: for example clang++. The other options go to uma-bench.
set -e
cd "$(dirname "$0")"
build=build
cxx=
while true; do
    case "$1" in
        --build) build=${2:?"--build needs a folder name"} ;;
        --cxx) cxx=${2:?"--cxx needs a compiler"} ;;
        *) break ;;
    esac
    shift 2
done
if [ -n "$cxx" ] || [ ! -f "$build/CMakeCache.txt" ]; then
    cmake -S . -B "$build" ${cxx:+"-DCMAKE_CXX_COMPILER=$cxx"}
fi
cmake --build "$build" -j
exec "$build/uma-bench" all "$@"
