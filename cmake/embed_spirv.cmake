# Turns a compiled shader (.spv) into a C++ header, so that the library has no file to find at run time.
# Adapted from StreamPU (cmake/Vulkan/embed_spirv.cmake).
#
# Usage: cmake -DSPV_FILE=<path> -DOUT_FILE=<path> -DSYMBOL=<name> -P embed_spirv.cmake

if(NOT DEFINED SPV_FILE OR NOT DEFINED OUT_FILE OR NOT DEFINED SYMBOL)
    message(FATAL_ERROR "embed_spirv.cmake needs SPV_FILE, OUT_FILE and SYMBOL")
endif()

file(READ "${SPV_FILE}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
file(WRITE "${OUT_FILE}"
"// Generated from a shader by cmake/embed_spirv.cmake: do not edit.
#pragma once

namespace uma_bench::shaders
{
alignas(4) inline constexpr unsigned char ${SYMBOL}[] = { ${bytes} };
}
")
