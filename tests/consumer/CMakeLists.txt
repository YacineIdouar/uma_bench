# A project that knows nothing of uma_bench except that it is installed.
cmake_minimum_required(VERSION 3.20)
project(consumer LANGUAGES CXX)
find_package(uma_bench 0.1 REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE uma_bench::uma_bench)
