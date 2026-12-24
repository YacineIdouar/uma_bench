// The kernels of shaders/ for CUDA, HIP and SYCL: the same loops, the same accesses, the same values. Only what the languages write
// differently is given by the file that includes this one:
//   KERNEL_CODE          what comes before a function of the GPU
//   Vec4                 the vector of 4 floats of the language, with + between two of them and * by a float
//   vec4(x, y, z, w)     makes one
//   total(v)             the sum of its components
// The comments on the choices are in the shaders.
#pragma once

#include <cstdint>

#include "gpu_device.hpp"

namespace uma_bench
{
namespace kernels
{
struct Thread // where a thread is
{
    uint32_t group, groups, local;
};

KERNEL_CODE Vec4
value(const uint32_t i) // what the memory holds: always positive
{
    return vec4((float)i, (float)(i ^ 0x5a5a5u), (float)(i * 3u), (float)(i + 7u)) * 1.0001f + vec4(1.f, 1.f, 1.f, 1.f);
}

// load.comp
template<Gpu_kernel K>
KERNEL_CODE void
load(Vec4* const data, const Kernel_args a, const Thread t)
{
    const uint32_t stride = t.groups * group_size;
    const uint32_t first = a.base + t.group * group_size + t.local;
    const uint32_t end = a.base + a.n;
    if constexpr (K == Gpu_kernel::READ)
    {
        Vec4 sum = vec4(0.f, 0.f, 0.f, 0.f);
        for (uint32_t i = first; i < end; i += stride)
            sum = sum + data[i];
        if (total(sum) < 0.f) data[first] = sum; // never true: keeps the reads
    }
    else if constexpr (K == Gpu_kernel::WRITE)
    {
        for (uint32_t i = first; i < end; i += stride)
            data[i] = value(i);
    }
    else if constexpr (K == Gpu_kernel::READ2_WRITE || K == Gpu_kernel::READ_WRITE2)
    {
        const uint32_t third = a.n / 3;
        for (uint32_t i = first; i < a.base + third; i += stride)
        {
            const Vec4 x = data[i];
            if constexpr (K == Gpu_kernel::READ2_WRITE)
                data[i + 2 * third] = (x + data[i + third]) * 0.5f;
            else
            {
                data[i + third] = x;
                data[i + 2 * third] = x * 0.5f;
            }
        }
    }
    else
    {
        const uint32_t half = a.n / 2;
        for (uint32_t i = first; i < a.base + half; i += stride)
            data[half + i] = data[i];
    }
}

// compute.comp
KERNEL_CODE void
compute(Vec4* const data, const Kernel_args a, const Thread t)
{
    const uint32_t id = t.group * group_size + t.local;
    const float x = (float)id * 1e-3f + 0.5f;
    const Vec4 add = vec4(0.00007f, 0.00007f, 0.00007f, 0.00007f);
    Vec4 v = vec4(x, x, x, x);
    for (uint32_t i = 0; i < a.iterations; i++)
        v = v * 0.99991f + add;
    data[id % a.n] = v + vec4(1.f, 1.f, 1.f, 1.f);
}

// window.comp
KERNEL_CODE uint32_t
next(const uint32_t i, const uint32_t n)
{
    return i + 64 < n ? i + 64 : i + 64 - n;
}

template<Gpu_kernel K>
KERNEL_CODE void
window(Vec4* const data, const Kernel_args a, const Thread t)
{
    const uint32_t start = (uint32_t)(((uint64_t)(t.group * 2654435769u) * (a.n / 64)) >> 32);
    uint32_t i = start * 64 + t.local;
    if constexpr (K == Gpu_kernel::WINDOW_READ)
    {
        Vec4 s = vec4(0.f, 0.f, 0.f, 0.f), b = s, c = s, d = s;
        for (uint32_t k = 0; k < a.iterations; k += 4)
        {
            s = s + data[i];
            i = next(i, a.n);
            b = b + data[i];
            i = next(i, a.n);
            c = c + data[i];
            i = next(i, a.n);
            d = d + data[i];
            i = next(i, a.n);
        }
        s = s + b + c + d;
        if (total(s) < 0.f) data[i] = s;
    }
    else
        for (uint32_t k = 0; k < a.iterations; k++)
        {
            data[i] = value(i);
            i = next(i, a.n);
        }
}

// chase.comp. KEEP_VECTOR: what the language needs to read with the same cache as the other kernels.
#ifndef KEEP_VECTOR
#define KEEP_VECTOR(i)
#endif
KERNEL_CODE void
chase(uint32_t* const data, const Kernel_args a)
{
    uint32_t i = data[1];
    for (uint32_t k = 0; k < a.iterations; k++)
    {
        KEEP_VECTOR(i);
        i = data[i];
    }
    data[1] = i;
}

// message.comp. 'Look' has the ways to read, write and wait of the language, see OP in the shader.
template<typename Look>
KERNEL_CODE void
message(uint32_t* const data, const Kernel_args a)
{
    constexpr uint32_t stop = 0xffffffffu;
    for (uint32_t expected = 1;; expected++)
    {
        Look::write(data + a.n, expected); // the first one says that the kernel has started
        Look::fence();
        uint32_t left = a.iterations, seen;
        do // a single read in the code: with two, the compiler of Intel forgets that no cache may answer
            seen = Look::read(data);
        while (seen != expected && seen != stop && left-- > 0);
        if (seen != expected) return;
    }
}
constexpr uint32_t never = 0xfffffffeu; // the CPU never writes it: an exchange with it only reads
}
}
