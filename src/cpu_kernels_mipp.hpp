// The CPU kernels, written once with MIPP for all the instruction sets. The width of a register is the one of the
// compiler flags: each file that includes this one makes one version.
//
// Such a file first gives another name to the namespace of MIPP (#define mipp ...). Otherwise the linker could mix two
// versions, or one of them with the MIPP of a program that uses this library.
//
// Everything uses floats, whatever the data: a register of MIPP is made of floats, and with the other types GCC adds
// copies between registers, which slows down the reads in the L1.
#pragma once

#ifndef mipp
#error "define mipp as another name first"
#endif

#include <cstdint>

#include <mipp.h>

#include "cpu_kernels.hpp"

#ifdef MIPP_NO_INTRINSICS
#error "uma_bench needs a CPU with SSE2, AVX or NEON"
#endif

// Tells the compiler that the memory may have been read or written here. Without it, it could replace a loop by
// memset() or memcpy(), which choose their own instructions (non-temporal or not) from the size.
#define BARRIER(p) asm volatile("" : : "r"(p) : "memory")
// Makes the compiler believe that a value is used.
#define KEEP(v) asm volatile("" : : "m"(v))

namespace mipp
{
constexpr size_t width = sizeof(reg); // bytes

inline reg
load_at(const char* const p)
{
    return load<float>((const float*)p);
}

// Stores two registers. NT: goes around the caches. MIPP 1 has no such store, so these are the only intrinsics here.
// On Arm it is only a hint (STNP), that a CPU may ignore.
template<bool NT>
inline void
store_pair(char* const p, const reg a, const reg b)
{
    if (!NT)
    {
        store<float>((float*)p, a);
        store<float>((float*)(p + width), b);
        return;
    }
#if defined(MIPP_AVX)
    _mm256_stream_ps((float*)p, a);
    _mm256_stream_ps((float*)(p + width), b);
#elif defined(MIPP_SSE)
    _mm_stream_ps((float*)p, a);
    _mm_stream_ps((float*)(p + width), b);
#elif defined(__aarch64__)
    asm volatile("stnp %q[a], %q[b], [%[p]]" : : [a] "w"(a), [b] "w"(b), [p] "r"(p) : "memory");
#else
#error "no non-temporal store for this instruction set"
#endif
}

// Orders the non-temporal stores before what follows.
template<bool NT>
inline void
fence()
{
#if defined(MIPP_AVX) || defined(MIPP_SSE)
    if (NT) _mm_sfence();
#endif
}

inline void
read_kernel(const char* const p, const size_t n)
{
    reg a = set0<float>(), b = a, c = a, d = a;
    for (size_t i = 0; i < n; i += 4 * width)
    {
        a = xorb<float>(a, load_at(p + i));
        b = xorb<float>(b, load_at(p + i + width));
        c = xorb<float>(c, load_at(p + i + 2 * width));
        d = xorb<float>(d, load_at(p + i + 3 * width));
    }
    a = xorb<float>(xorb<float>(a, b), xorb<float>(c, d));
    KEEP(a);
}

template<bool NT>
inline void
write_kernel(char* const p, const size_t n)
{
    const reg v = set1<int64_t>(0x0123456789abcdef);
    for (size_t i = 0; i < n; i += 2 * width)
    {
        store_pair<NT>(p + i, v, v);
        BARRIER(p + i);
    }
    fence<NT>();
}

template<bool NT>
inline void
copy_kernel(char* const to, const char* const from, const size_t n)
{
    for (size_t i = 0; i < n; i += 2 * width)
    {
        const reg a = load_at(from + i); // not as arguments: GCC would then go through each line backwards, which
        const reg b = load_at(from + i + width); // makes the copies in DRAM slower on Meteor Lake (47 GB/s and not 56)
        store_pair<NT>(to + i, a, b);
        BARRIER(to + i);
    }
    fence<NT>();
}

inline void
compute_kernel(const size_t iterations)
{
    Reg<float> a = 0.50f, b = 0.51f, c = 0.52f, d = 0.53f, e = 0.54f, f = 0.55f, g = 0.56f, h = 0.57f;
    const Reg<float> m = 0.99991f, s = 0.00007f;
    for (size_t i = 0; i < iterations; i++)
    {
        a = a * m + s;
        b = b * m + s;
        c = c * m + s;
        d = d * m + s;
        e = e * m + s;
        f = f * m + s;
        g = g * m + s;
        h = h * m + s;
    }
    a = ((a + b) + (c + d)) + ((e + f) + (g + h));
    KEEP(a);
}

inline uma_bench::Kernels
kernels(const char* const name)
{
    return { name, read_kernel, write_kernel<false>, write_kernel<true>, copy_kernel<false>, copy_kernel<true>,
             compute_kernel };
}
}
