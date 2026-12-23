# MIPP 2 has no headers in its repository: a Python program writes them in lib/MIPP/include, which its .gitignore excludes.
# This runs it once for all the build folders, then again when lib/MIPP moves to another commit. Sets 'mipp_include'.
#
# The program needs the Python packages jinja2 and jsonschema. If they are missing, they are installed in the build folder,
# which needs a network. Without it, take the headers of a release and give their folder with UMA_BENCH_MIPP_INCLUDE.

set(UMA_BENCH_MIPP_INCLUDE "" CACHE PATH "Folder of the headers of MIPP 2 (mipp.hpp). Empty: they are generated from lib/MIPP")
set(mipp_help "Or download mipp-v2.6.0-headers.tar.gz from https://github.com/aff3ct/MIPP/releases, and give the folder that "
              "contains mipp.hpp: cmake -DUMA_BENCH_MIPP_INCLUDE=...")
string(CONCAT mipp_help ${mipp_help})

if(UMA_BENCH_MIPP_INCLUDE)
    if(NOT EXISTS ${UMA_BENCH_MIPP_INCLUDE}/mipp.hpp)
        message(FATAL_ERROR "UMA_BENCH_MIPP_INCLUDE: no mipp.hpp in ${UMA_BENCH_MIPP_INCLUDE}")
    endif()
    set(mipp_include ${UMA_BENCH_MIPP_INCLUDE})
    return()
endif()

set(mipp_source ${CMAKE_CURRENT_SOURCE_DIR}/lib/MIPP)
if(NOT EXISTS ${mipp_source}/generator/gen_mipp_headers.py)
    message(FATAL_ERROR "lib/MIPP is empty or is still MIPP 1. Run: git submodule update --init")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(mipp_isa avx) # with SSE
else()
    set(mipp_isa neon)
endif()

# which MIPP? The commit, and its file so that CMake runs again when it changes
set(mipp_version unknown)
find_package(Git QUIET)
if(Git_FOUND AND EXISTS ${mipp_source}/.git)
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${mipp_source} rev-parse HEAD
                    OUTPUT_VARIABLE mipp_version OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${mipp_source} rev-parse --absolute-git-dir
                    OUTPUT_VARIABLE mipp_git OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(EXISTS ${mipp_git}/HEAD)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${mipp_git}/HEAD)
    endif()
endif()

set(mipp_include ${mipp_source}/include)
set(mipp_stamp ${mipp_include}/uma_bench_version.txt) # written last: an interrupted generation starts again
set(mipp_done "")
if(EXISTS ${mipp_stamp})
    file(READ ${mipp_stamp} mipp_done)
endif()
if(mipp_done STREQUAL "${mipp_version} ${mipp_isa}")
    return()
endif()

message(STATUS "Generating the headers of MIPP (${mipp_isa}): about 20 s, only once. Do not interrupt")
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
set(mipp_python ${Python3_EXECUTABLE})
execute_process(COMMAND ${mipp_python} -c "import jinja2, jsonschema" RESULT_VARIABLE mipp_error OUTPUT_QUIET ERROR_QUIET)
if(mipp_error)
    set(mipp_venv ${CMAKE_CURRENT_BINARY_DIR}/mipp-venv)
    set(mipp_python ${mipp_venv}/bin/python)
    execute_process(COMMAND ${Python3_EXECUTABLE} -m venv ${mipp_venv}
                    RESULT_VARIABLE mipp_error OUTPUT_VARIABLE mipp_log ERROR_VARIABLE mipp_log)
    if(NOT mipp_error)
        execute_process(COMMAND ${mipp_python} -m pip install --quiet --disable-pip-version-check
                                -r ${mipp_source}/generator/requirements.txt
                        RESULT_VARIABLE mipp_error OUTPUT_VARIABLE mipp_log ERROR_VARIABLE mipp_log)
    endif()
    if(mipp_error)
        message(FATAL_ERROR "The generator of MIPP needs the Python packages jinja2 and jsonschema, and they could not be "
                            "installed in ${mipp_venv}:\n${mipp_log}\nInstall them. ${mipp_help}")
    endif()
endif()

# it first deletes ../include, with the stamp. UTF8: it reads its files with the encoding of the terminal, which may be ASCII
execute_process(COMMAND ${CMAKE_COMMAND} -E env PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
                        ${mipp_python} gen_mipp_headers.py --simd-ext ${mipp_isa} --granularity coarse --audit none
                WORKING_DIRECTORY ${mipp_source}/generator
                RESULT_VARIABLE mipp_error OUTPUT_VARIABLE mipp_log ERROR_VARIABLE mipp_log)
if(mipp_error OR NOT EXISTS ${mipp_include}/mipp.hpp)
    message(FATAL_ERROR "The generator of MIPP failed:\n${mipp_log}\n${mipp_help}")
endif()
file(WRITE ${mipp_stamp} "${mipp_version} ${mipp_isa}")
