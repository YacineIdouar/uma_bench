set(tests topology analysis cpu)
if(UMA_BENCH_VULKAN)
    list(APPEND tests gpu)
endif()
foreach(name ${tests})
    add_executable(test_${name} test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE uma_bench::uma_bench)
    target_compile_options(test_${name} PRIVATE -Wall -Wextra)
    target_compile_definitions(test_${name} PRIVATE TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endforeach()
# the kernels are not part of the public interface: a shared library does not show them
target_sources(test_cpu PRIVATE $<TARGET_OBJECTS:uma_bench_kernels>)
target_include_directories(test_cpu PRIVATE ${PROJECT_SOURCE_DIR}/src)
# these two use all the cores or the GPU
set_tests_properties(cpu PROPERTIES RUN_SERIAL ON)
if(UMA_BENCH_VULKAN)
    set_tests_properties(gpu PROPERTIES RUN_SERIAL ON)
endif()
# the same test for the modules, which are in the build folder
foreach(api cuda hip sycl)
    string(TOUPPER ${api} name)
    if(UMA_BENCH_${name})
        if(NOT TARGET test_gpu)
            add_executable(test_gpu test_gpu.cpp)
            target_link_libraries(test_gpu PRIVATE uma_bench::uma_bench)
        endif()
        add_test(NAME gpu_${api} COMMAND test_gpu ${api})
        set_tests_properties(gpu_${api} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 RUN_SERIAL ON
                             ENVIRONMENT UMA_BENCH_MODULES=${PROJECT_BINARY_DIR})
    endif()
endforeach()

add_test(NAME clocks COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test_clocks.sh ${PROJECT_SOURCE_DIR}/scripts/clocks.sh)
add_test(NAME consumer
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test_consumer.sh ${CMAKE_COMMAND} ${PROJECT_BINARY_DIR}
                 ${CMAKE_CURRENT_SOURCE_DIR}/consumer ${CMAKE_CXX_COMPILER} "${CMAKE_CXX_FLAGS}")
