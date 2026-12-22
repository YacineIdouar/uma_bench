cmake_minimum_required(VERSION 3.20)
project(uma_bench VERSION 0.1.0 LANGUAGES CXX
        DESCRIPTION "Micro-benchmarks to characterize how a CPU and a GPU share the memory bandwidth")

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(top_level ON)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
    endif()
else()
    set(top_level OFF)
endif()

option(BUILD_SHARED_LIBS "Build a shared library instead of a static one" OFF)
option(UMA_BENCH_VULKAN "Build the GPU side (needs Vulkan and glslc)" ON)
option(UMA_BENCH_TOOLS "Build the 'uma-bench' program" ${top_level})
option(UMA_BENCH_TESTS "Build the tests" ${top_level})

include(GNUInstallDirs)
include(GenerateExportHeader)
include(CMakePackageConfigHelpers)

# ------------------------------------------------------------------------------------------------------- dependencies
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
# 2.4: core types (cpukinds). 3.0 changes the functions used here.
set(UMA_BENCH_HWLOC_SPEC "hwloc>=2.4" "hwloc<3")
pkg_check_modules(hwloc REQUIRED IMPORTED_TARGET ${UMA_BENCH_HWLOC_SPEC})

set(mipp_include ${CMAKE_CURRENT_SOURCE_DIR}/lib/MIPP/include)
if(NOT EXISTS ${mipp_include}/mipp.h)
    message(FATAL_ERROR "lib/MIPP is empty. Run: git submodule update --init")
endif()

# ------------------------------------------------------------------------------------------------------------ library
# apart, because the tests use these objects too
add_library(uma_bench_kernels OBJECT src/cpu_kernels.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    target_sources(uma_bench_kernels PRIVATE src/cpu_kernels_avx2.cpp)
    set_source_files_properties(src/cpu_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
endif()
target_include_directories(uma_bench_kernels SYSTEM PRIVATE ${mipp_include})

add_library(uma_bench
    src/affinity.cpp
    src/benchmarks_counters.cpp
    src/benchmarks_neighbours.cpp
    src/benchmarks_settle.cpp
    src/benchmarks_bandwidth.cpp
    src/counters.cpp
    src/cpu_load.cpp
    src/machine.cpp
    src/perf_events.cpp
    src/results.cpp
    src/topology.cpp
    $<TARGET_OBJECTS:uma_bench_kernels>)
add_library(uma_bench::uma_bench ALIAS uma_bench)

target_compile_features(uma_bench PUBLIC cxx_std_17)
target_compile_features(uma_bench_kernels PRIVATE cxx_std_17)
set_target_properties(uma_bench PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}) # the API may change until 1.0
set_target_properties(uma_bench uma_bench_kernels PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON) # so that the static library can go into a shared one
target_compile_options(uma_bench PRIVATE -Wall -Wextra)
target_compile_options(uma_bench_kernels PRIVATE -Wall -Wextra)
target_compile_definitions(uma_bench PRIVATE UMA_BENCH_VERSION="${PROJECT_VERSION}")

set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
generate_export_header(uma_bench EXPORT_FILE_NAME ${generated}/uma_bench/export.hpp)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(uma_bench PUBLIC UMA_BENCH_STATIC_DEFINE)
endif()

target_include_directories(uma_bench
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<BUILD_INTERFACE:${generated}>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE src)
target_link_libraries(uma_bench PRIVATE Threads::Threads PkgConfig::hwloc)

if(UMA_BENCH_VULKAN)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    target_link_libraries(uma_bench PRIVATE Vulkan::Vulkan)
    target_sources(uma_bench PRIVATE src/gpu_vulkan.cpp)
    # Vulkan structures are written { sType }: the other fields are zero, which is what Vulkan wants
    set_source_files_properties(src/gpu_vulkan.cpp PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)
    set(embed ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake)
    foreach(shader load compute)
        set(comp ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp)
        set(spv ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader}.spv)
        set(header ${generated}/shaders/${shader}_spv.hpp)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/shaders ${generated}/shaders)
        add_custom_command(OUTPUT ${header}
            COMMAND Vulkan::glslc -O --target-env=vulkan1.1 ${comp} -o ${spv}
            COMMAND ${CMAKE_COMMAND} -DSPV_FILE=${spv} -DOUT_FILE=${header} -DSYMBOL=${shader}_spv -P ${embed}
            DEPENDS ${comp} ${embed} VERBATIM)
        target_sources(uma_bench PRIVATE ${header})
    endforeach()
    target_include_directories(uma_bench PRIVATE ${generated})
else()
    target_sources(uma_bench PRIVATE src/gpu_none.cpp)
endif()

# ------------------------------------------------------------------------------------------------------------ program
if(UMA_BENCH_TOOLS)
    add_executable(uma-bench tools/uma-bench.cpp)
    target_link_libraries(uma-bench PRIVATE uma_bench::uma_bench)
    target_compile_options(uma-bench PRIVATE -Wall -Wextra)
    file(RELATIVE_PATH bin_to_lib /${CMAKE_INSTALL_BINDIR} /${CMAKE_INSTALL_LIBDIR})
    set_target_properties(uma-bench PROPERTIES INSTALL_RPATH "$ORIGIN/${bin_to_lib}") # the archive can be moved
    install(TARGETS uma-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(PROGRAMS scripts/clocks.sh DESTINATION ${CMAKE_INSTALL_DATADIR}/uma_bench)
endif()

# ------------------------------------------------------------------------------------------------ install and package
set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/uma_bench)
install(TARGETS uma_bench EXPORT uma_bench-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/uma_bench DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")
install(FILES ${generated}/uma_bench/export.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/uma_bench)
install(EXPORT uma_bench-targets NAMESPACE uma_bench:: DESTINATION ${package_dir})
configure_package_config_file(cmake/uma_bench-config.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/uma_bench-config.cmake
    INSTALL_DESTINATION ${package_dir})
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/uma_bench-config-version.cmake
    COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/uma_bench-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/uma_bench-config-version.cmake
    DESTINATION ${package_dir})

if(top_level)
    set(CPACK_GENERATOR TGZ)
    set(CPACK_PACKAGE_FILE_NAME "uma_bench-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
    include(CPack)
endif()

if(UMA_BENCH_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
