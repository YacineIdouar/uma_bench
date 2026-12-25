cmake_minimum_required(VERSION 3.20)
project(uma_bench VERSION 0.2.0 LANGUAGES CXX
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
option(UMA_BENCH_VULKAN "Build the GPU side with Vulkan (needs glslc)" ON)
option(UMA_BENCH_CUDA "Build the same GPU kernels with CUDA (needs nvcc)" OFF)
option(UMA_BENCH_HIP "Build the same GPU kernels with HIP (needs hipcc)" OFF)
option(UMA_BENCH_SYCL "Build the same GPU kernels with SYCL (needs icpx, or a clang++ with SYCL)" OFF)
option(UMA_BENCH_PYTHON "Build the optional Python experiment module (pybind11)" OFF)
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

include(cmake/mipp.cmake) # sets mipp_include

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
    src/benchmarks_caches.cpp
    src/benchmarks_latency.cpp
    src/benchmarks_memories.cpp
    src/experiment.cpp
    src/saturation.cpp
    src/contention.cpp
    src/counters.cpp
    src/cpu_load.cpp
    src/gpu.cpp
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
target_compile_definitions(uma_bench PRIVATE UMA_BENCH_VERSION="${PROJECT_VERSION}"
                                             UMA_BENCH_LIBDIR="${CMAKE_INSTALL_LIBDIR}")

set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_custom_target(uma_bench_revision
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DOUTPUT=${generated}/revision.hpp
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/revision.cmake
    BYPRODUCTS ${generated}/revision.hpp VERBATIM)
add_dependencies(uma_bench uma_bench_revision)
string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type)
file(CONFIGURE OUTPUT "${generated}/build_flags.hpp" CONTENT
    "#define UMA_BENCH_BUILD_FLAGS R\"flags(@CMAKE_CXX_FLAGS@ ${CMAKE_CXX_FLAGS_${build_type}})flags\"\n" @ONLY)
generate_export_header(uma_bench EXPORT_FILE_NAME ${generated}/uma_bench/export.hpp)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(uma_bench PUBLIC UMA_BENCH_STATIC_DEFINE)
endif()

target_include_directories(uma_bench
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<BUILD_INTERFACE:${generated}>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE src)
target_link_libraries(uma_bench PRIVATE Threads::Threads PkgConfig::hwloc ${CMAKE_DL_LIBS})

if(UMA_BENCH_VULKAN STREQUAL "AUTO")
    find_package(Vulkan QUIET COMPONENTS glslc)
    if(Vulkan_FOUND AND TARGET Vulkan::glslc)
        set(UMA_BENCH_VULKAN ON)
    else()
        message(STATUS "Vulkan development files or glslc unavailable, building CPU only")
        set(UMA_BENCH_VULKAN OFF)
    endif()
endif()
if(UMA_BENCH_VULKAN)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    target_link_libraries(uma_bench PRIVATE Vulkan::Vulkan)
    target_compile_definitions(uma_bench PRIVATE UMA_BENCH_HAS_VULKAN)
    target_sources(uma_bench PRIVATE src/gpu_vulkan.cpp)
    # Vulkan structures are written { sType }: the other fields are zero, which is what Vulkan wants
    set_source_files_properties(src/gpu_vulkan.cpp PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)
    set(embed ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake)
    foreach(shader load window chase message compute)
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
endif()

# The other APIs: each one is a module, a single source file that the compiler of the vendor turns into a shared library. The
# library opens it when it is asked for this API: the program also works on a machine without it, and nobody links with it.
function(uma_bench_gpu_module api source) # then the command, without the common options and the source
    set(module ${PROJECT_BINARY_DIR}/libuma_bench_${api}.so)
    set(sources ${CMAKE_CURRENT_SOURCE_DIR}/src)
    separate_arguments(more UNIX_COMMAND "${UMA_BENCH_${api}_FLAGS}")
    add_custom_command(OUTPUT ${module}
        COMMAND ${ARGN} -std=c++17 -O3 -shared -DUMA_BENCH_STATIC_DEFINE -I${CMAKE_CURRENT_SOURCE_DIR}/include
                -I${generated} -I${sources} ${more} ${sources}/${source} -o ${module} ${UMA_BENCH_${api}_LIBS}
        DEPENDS ${sources}/${source} ${sources}/gpu_device.hpp ${sources}/gpu_kernels.hpp ${sources}/gpu_cuda_hip.hpp
                ${CMAKE_CURRENT_SOURCE_DIR}/include/uma_bench/gpu.hpp
        COMMENT "Building the ${api} module" VERBATIM)
    add_custom_target(uma_bench_${api} ALL DEPENDS ${module})
    install(PROGRAMS ${module} DESTINATION ${CMAKE_INSTALL_LIBDIR}/uma_bench)
endfunction()

if(UMA_BENCH_CUDA)
    find_program(UMA_BENCH_NVCC nvcc HINTS $ENV{CUDA_PATH}/bin PATHS /opt/cuda/bin /usr/local/cuda/bin REQUIRED)
    set(UMA_BENCH_cuda_FLAGS "" CACHE STRING "More options for nvcc")
    set(UMA_BENCH_cuda_LIBS -lcuda)
    uma_bench_gpu_module(cuda gpu_cuda.cu ${UMA_BENCH_NVCC} -Xcompiler -fPIC,-Wall)
endif()
if(UMA_BENCH_HIP)
    find_program(UMA_BENCH_HIPCC hipcc HINTS $ENV{ROCM_PATH}/bin PATHS /opt/rocm/bin REQUIRED)
    set(UMA_BENCH_hip_FLAGS "" CACHE STRING "More options for hipcc, e.g. --offload-arch=gfx1150 to build for another machine")
    uma_bench_gpu_module(hip gpu_hip.cpp ${UMA_BENCH_HIPCC} -fPIC)
endif()
if(UMA_BENCH_SYCL)
    find_program(UMA_BENCH_SYCL_COMPILER icpx PATHS /opt/intel/oneapi/compiler/latest/bin REQUIRED)
    set(UMA_BENCH_sycl_FLAGS "" CACHE STRING "More options for the SYCL compiler, e.g. -fsycl-targets=nvptx64-nvidia-cuda")
    # icpx changes the arithmetic by default. Its library is not where the system looks for them: the module says where it is
    execute_process(COMMAND ${UMA_BENCH_SYCL_COMPILER} -print-file-name=libsycl.so
                    OUTPUT_VARIABLE libsycl OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(sycl_folder "${libsycl}" DIRECTORY)
    find_library(UMA_BENCH_ZE_LOADER ze_loader) # for the kinds of memory that only Level Zero has
    find_path(UMA_BENCH_ZE_INCLUDE level_zero/ze_api.h)
    if(UMA_BENCH_ZE_LOADER AND UMA_BENCH_ZE_INCLUDE)
        set(UMA_BENCH_sycl_LIBS ${UMA_BENCH_ZE_LOADER} -DUMA_BENCH_LEVEL_ZERO)
    endif()
    uma_bench_gpu_module(sycl gpu_sycl.cpp ${UMA_BENCH_SYCL_COMPILER} -fsycl -ffp-model=precise -fPIC
                         -Wl,-rpath,${sycl_folder})
endif()

# ------------------------------------------------------------------------------------------------------------ program
if(UMA_BENCH_TOOLS)
    # The launcher must use the configured modules, including those enabled by a previous CMake invocation.
    set(vendor_apis "")
    foreach(api cuda hip sycl)
        if(TARGET uma_bench_${api})
            string(APPEND vendor_apis "${api}\n")
        endif()
    endforeach()
    file(CONFIGURE OUTPUT "${generated}/vendor_apis.txt" CONTENT "@vendor_apis@" @ONLY)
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

if(UMA_BENCH_PYTHON)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(uma_bench_python NO_EXTRAS python/module.cpp)
    target_link_libraries(uma_bench_python PRIVATE uma_bench::uma_bench)
    set_target_properties(uma_bench_python PROPERTIES OUTPUT_NAME uma_bench INSTALL_RPATH "$ORIGIN/../..")
    install(TARGETS uma_bench_python LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages)
endif()

if(UMA_BENCH_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
