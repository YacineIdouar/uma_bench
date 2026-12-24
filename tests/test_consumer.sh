#!/bin/sh
# Installs the library somewhere, moves it, and uses it from another project through find_package().
set -eu
cmake=$1 build=$2 source=$3 compiler=$4 flags=$5
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
"$cmake" --install "$build" --prefix "$dir/first" >/dev/null
mv "$dir/first" "$dir/installed" # what an archive unpacked elsewhere would be
if grep -rlF -e "$build" -e "$dir/first" "$dir/installed" --include='*.cmake' --include='*.hpp'; then
    echo "these installed files still name the build folder"
    exit 1
fi
"$cmake" -S "$source" -B "$dir/build" -DCMAKE_PREFIX_PATH="$dir/installed" -DCMAKE_CXX_COMPILER="$compiler" \
    -DCMAKE_CXX_FLAGS="$flags" >/dev/null
"$cmake" --build "$dir/build" >/dev/null
"$dir/build/consumer"
if [ -x "$dir/installed/bin/uma-bench" ]; then
    "$dir/installed/bin/uma-bench" --help >/dev/null
fi
