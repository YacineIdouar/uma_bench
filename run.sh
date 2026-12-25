#!/bin/sh
# Build the CLI and run the benchmarks available on this machine.
set -eu
cd "$(dirname "$0")"
exec python3 scripts/suite.py "$@"
