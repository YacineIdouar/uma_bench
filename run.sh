#!/bin/sh
# Builds uma_bench if needed and runs all the benchmarks.
#   ./run.sh [--build DIR] [--cxx COMPILER] [--api cuda|hip|sycl] [OPTIONS]
# DIR: build folder (default: build). COMPILER: for example clang++. --api also builds this API. The other options go to uma-bench.
set -e
cd "$(dirname "$0")"
build=build
cxx=
api=
while true; do
    case "$1" in
        --build) build=${2:?"--build needs a folder name"} ;;
        --cxx) cxx=${2:?"--cxx needs a compiler"} ;;
        --api) api=${2:?"--api needs cuda, hip or sycl"} ;;
        *) break ;;
    esac
    shift 2
done
# always: it takes no time when nothing changed, and it repairs a folder whose first cmake was interrupted
module=$(printf %s "$api" | tr '[:lower:]' '[:upper:]')
[ "$module" != VULKAN ] || module=
cmake -S . -B "$build" ${cxx:+"-DCMAKE_CXX_COMPILER=$cxx"} ${module:+"-DUMA_BENCH_$module=ON"}
cmake --build "$build" -j
exec "$build/uma-bench" all ${api:+--api "$api"} "$@"
