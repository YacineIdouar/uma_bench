#!/bin/sh
# Builds uma_bench if needed and runs all the benchmarks. Options go to uma-bench (see build/uma-bench --help).
set -e
cd "$(dirname "$0")"
[ -f build/CMakeCache.txt ] || cmake -S . -B build
cmake --build build -j
exec build/uma-bench all "$@"
