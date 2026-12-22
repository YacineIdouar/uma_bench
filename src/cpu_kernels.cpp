// Compiled for what any CPU of the architecture has: SSE2 on x86-64, NEON on 64-bit Arm.
#define mipp uma_bench_mipp_base
#include "cpu_kernels_mipp.hpp"

namespace uma_bench
{
#if defined(__x86_64__)
Kernels
avx2_kernels(); // cpu_kernels_avx2.cpp
#endif

const std::vector<Kernels>&
kernels()
{
    static const std::vector<Kernels> all = []
    {
        std::vector<Kernels> v;
#if defined(__x86_64__)
        if (__builtin_cpu_supports("avx2")) v.push_back(avx2_kernels());
        v.push_back(mipp::kernels("sse2"));
#else
        v.push_back(mipp::kernels("neon"));
#endif
        return v;
    }();
    return all;
}
}
