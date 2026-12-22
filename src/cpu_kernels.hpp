#pragma once

#include <cstddef>
#include <vector>

namespace uma_bench
{
// 'n' is a multiple of 256 bytes and the pointers are aligned on 64 bytes.
struct Kernels
{
    const char* name;
    void (*read)(const char* p, size_t n);
    void (*write)(char* p, size_t n);
    void (*write_nt)(char* p, size_t n);
    void (*copy)(char* to, const char* from, size_t n);
    void (*copy_nt)(char* to, const char* from, size_t n);
    void (*compute)(size_t iterations);
};

// The kernels that this CPU can run, the best first.
const std::vector<Kernels>&
kernels();
}
