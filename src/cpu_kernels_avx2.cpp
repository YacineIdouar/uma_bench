// Compiled with -mavx2, only on x86-64.
#define mipp uma_bench_mipp_avx2
#include "cpu_kernels_mipp.hpp"

namespace uma_bench
{
Kernels
avx2_kernels()
{
    return mipp::kernels("avx2");
}
}
