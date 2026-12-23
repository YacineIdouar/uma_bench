// The CPU kernels, written once with MIPP 2 for all the instruction sets. The width of a register is the one of the
// compiler flags: each file that includes this one makes one version.
//
// Such a file first gives another name to the namespace of MIPP (#define mipp ...). Otherwise the linker could mix two
// versions, or one of them with the MIPP of a program that uses this library.
//
// Everything uses floats, whatever the data: these kernels only move bits, except compute_kernel(), which needs floats.
#pragma once

#ifndef mipp
#error "define mipp as another name first"
#endif

#include <cstdint>

// only the functions used here: all of MIPP takes longer to compile
#include <mipp/cpp/fun/add.hpp>
#include <mipp/cpp/fun/cast.hpp>
#include <mipp/cpp/fun/load.hpp>
#include <mipp/cpp/fun/mul.hpp>
#include <mipp/cpp/fun/set0.hpp>
#include <mipp/cpp/fun/set1.hpp>
#include <mipp/cpp/fun/store.hpp>
#include <mipp/cpp/fun/storent.hpp>
#include <mipp/cpp/fun/xorb.hpp>
#include <mipp/cpp/utils.hpp>

#include "cpu_kernels.hpp"

#ifdef MIPP_SCALAR
#error "uma_bench needs a CPU with SSE2, AVX or NEON"
#endif

// Tells the compiler that the memory may have been read or written here. Without it, it could replace a loop by
// memset() or memcpy(), which choose their own instructions (non-temporal or not) from the size.
#define BARRIER(p) asm volatile("" : : "r"(p) : "memory")
// Makes the compiler believe that a value is used.
#define KEEP(v) asm volatile("" : : "m"(v))

namespace mipp
{
using reg = vd<float>;
constexpr size_t width = sizeof(reg); // bytes

// The loads and the stores of MIPP 2 need aligned pointers. Those of these kernels are.
inline reg
load_at(const char* const p)
{
    return load((const float*)p);
}

// Stores two registers. NT: goes around the caches. On Arm it is only a hint (STNP), that a CPU may ignore, and MIPP only
// gives it with Clang: with GCC, its storent() is an ordinary store. So it is written here, for both compilers.
template<bool NT>
inline void
store_pair(char* const p, const reg a, const reg b)
{
    if (!NT)
    {
        store((float*)p, a);
        store((float*)(p + width), b);
        return;
    }
#ifdef __aarch64__
    asm volatile("stnp %q[a], %q[b], [%[p]]" : : [a] "w"(a.vd), [b] "w"(b.vd), [p] "r"(p) : "memory");
#else
    storent((float*)p, a);
    storent((float*)(p + width), b);
#endif
}

// Eight registers, because a xor takes two cycles on many Arm cores: with four, it would limit the reads in the L1.
inline void
read_kernel(const char* const p, const size_t n)
{
    reg a = set0<float>(), b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    for (size_t i = 0; i < n; i += 8 * width)
    {
        a = xorb(a, load_at(p + i));
        b = xorb(b, load_at(p + i + width));
        c = xorb(c, load_at(p + i + 2 * width));
        d = xorb(d, load_at(p + i + 3 * width));
        e = xorb(e, load_at(p + i + 4 * width));
        f = xorb(f, load_at(p + i + 5 * width));
        g = xorb(g, load_at(p + i + 6 * width));
        h = xorb(h, load_at(p + i + 7 * width));
    }
    a = xorb(xorb(a, b), xorb(c, d));
    e = xorb(xorb(e, f), xorb(g, h));
    a = xorb(a, e);
    KEEP(a);
}

template<bool NT>
inline void
write_kernel(char* const p, const size_t n)
{
    const reg v = cast_float32(set1<int64_t>(0x0123456789abcdef));
    for (size_t i = 0; i < n; i += 2 * width)
    {
        store_pair<NT>(p + i, v, v);
        BARRIER(p + i);
    }
    if (NT) storent_fence(); // orders the non-temporal stores before what follows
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
    if (NT) storent_fence(); // orders the non-temporal stores before what follows
}

inline void
compute_kernel(const size_t iterations)
{
    reg a = set1(0.50f), b = set1(0.51f), c = set1(0.52f), d = set1(0.53f);
    reg e = set1(0.54f), f = set1(0.55f), g = set1(0.56f), h = set1(0.57f);
    const reg m = set1(0.99991f), s = set1(0.00007f);
    for (size_t i = 0; i < iterations; i++)
    {
        a = add(mul(a, m), s);
        b = add(mul(b, m), s);
        c = add(mul(c, m), s);
        d = add(mul(d, m), s);
        e = add(mul(e, m), s);
        f = add(mul(f, m), s);
        g = add(mul(g, m), s);
        h = add(mul(h, m), s);
    }
    a = add(add(add(a, b), add(c, d)), add(add(e, f), add(g, h)));
    KEEP(a);
}

inline uma_bench::Kernels
kernels(const char* const name)
{
    return { name, read_kernel, write_kernel<false>, write_kernel<true>, copy_kernel<false>, copy_kernel<true>,
             compute_kernel };
}
}
