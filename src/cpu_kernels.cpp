#include "cpu_kernels.hpp"

#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

// Tells the compiler that the memory may have been read or written here. Without it, it could replace a loop by
// memset() or memcpy(), which choose their own instructions (non-temporal or not) from the size.
#define BARRIER(p) asm volatile("" : : "r"(p) : "memory")
// Makes the compiler believe that a value is used.
#define KEEP(v) asm volatile("" : : "m"(v))

namespace uma_bench
{
namespace
{
// ------------------------------------------------------------------------------------------------------------- x86-64
#if defined(__x86_64__)
#define AVX2 __attribute__((target("avx2")))

AVX2 void
avx2_read(const char* const p, const size_t n)
{
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (size_t i = 0; i < n; i += 128)
    {
        a = _mm256_xor_si256(a, _mm256_load_si256((const __m256i*)(p + i)));
        b = _mm256_xor_si256(b, _mm256_load_si256((const __m256i*)(p + i + 32)));
        c = _mm256_xor_si256(c, _mm256_load_si256((const __m256i*)(p + i + 64)));
        d = _mm256_xor_si256(d, _mm256_load_si256((const __m256i*)(p + i + 96)));
    }
    a = _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d));
    KEEP(a);
}

template<bool NT>
AVX2 void
avx2_write(char* const p, const size_t n)
{
    const __m256i v = _mm256_set1_epi64x(0x0123456789abcdef);
    for (size_t i = 0; i < n; i += 64)
    {
        if (NT)
        {
            _mm256_stream_si256((__m256i*)(p + i), v);
            _mm256_stream_si256((__m256i*)(p + i + 32), v);
        }
        else
        {
            _mm256_store_si256((__m256i*)(p + i), v);
            _mm256_store_si256((__m256i*)(p + i + 32), v);
        }
        BARRIER(p + i);
    }
    if (NT) _mm_sfence();
}

template<bool NT>
AVX2 void
avx2_copy(char* const to, const char* const from, const size_t n)
{
    for (size_t i = 0; i < n; i += 64)
    {
        const __m256i a = _mm256_load_si256((const __m256i*)(from + i));
        const __m256i b = _mm256_load_si256((const __m256i*)(from + i + 32));
        if (NT)
        {
            _mm256_stream_si256((__m256i*)(to + i), a);
            _mm256_stream_si256((__m256i*)(to + i + 32), b);
        }
        else
        {
            _mm256_store_si256((__m256i*)(to + i), a);
            _mm256_store_si256((__m256i*)(to + i + 32), b);
        }
        BARRIER(to + i);
    }
    if (NT) _mm_sfence();
}

AVX2 void
avx2_compute(const size_t iterations)
{
    __m256d v[8];
    for (int k = 0; k < 8; k++)
        v[k] = _mm256_set1_pd(0.5 + 0.01 * k);
    __m256d a = v[0], b = v[1], c = v[2], d = v[3], e = v[4], f = v[5], g = v[6], h = v[7];
    const __m256d m = _mm256_set1_pd(0.99991), s = _mm256_set1_pd(0.00007);
    for (size_t i = 0; i < iterations; i++)
    {
        a = _mm256_add_pd(_mm256_mul_pd(a, m), s);
        b = _mm256_add_pd(_mm256_mul_pd(b, m), s);
        c = _mm256_add_pd(_mm256_mul_pd(c, m), s);
        d = _mm256_add_pd(_mm256_mul_pd(d, m), s);
        e = _mm256_add_pd(_mm256_mul_pd(e, m), s);
        f = _mm256_add_pd(_mm256_mul_pd(f, m), s);
        g = _mm256_add_pd(_mm256_mul_pd(g, m), s);
        h = _mm256_add_pd(_mm256_mul_pd(h, m), s);
    }
    a = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d)),
                      _mm256_add_pd(_mm256_add_pd(e, f), _mm256_add_pd(g, h)));
    KEEP(a);
}
#undef AVX2

void
sse2_read(const char* const p, const size_t n)
{
    __m128i a = _mm_setzero_si128(), b = a, c = a, d = a;
    for (size_t i = 0; i < n; i += 64)
    {
        a = _mm_xor_si128(a, _mm_load_si128((const __m128i*)(p + i)));
        b = _mm_xor_si128(b, _mm_load_si128((const __m128i*)(p + i + 16)));
        c = _mm_xor_si128(c, _mm_load_si128((const __m128i*)(p + i + 32)));
        d = _mm_xor_si128(d, _mm_load_si128((const __m128i*)(p + i + 48)));
    }
    a = _mm_xor_si128(_mm_xor_si128(a, b), _mm_xor_si128(c, d));
    KEEP(a);
}

template<bool NT>
void
sse2_write(char* const p, const size_t n)
{
    const __m128i v = _mm_set1_epi64x(0x0123456789abcdef);
    for (size_t i = 0; i < n; i += 64)
    {
        for (size_t k = 0; k < 64; k += 16)
            if (NT)
                _mm_stream_si128((__m128i*)(p + i + k), v);
            else
                _mm_store_si128((__m128i*)(p + i + k), v);
        BARRIER(p + i);
    }
    if (NT) _mm_sfence();
}

template<bool NT>
void
sse2_copy(char* const to, const char* const from, const size_t n)
{
    for (size_t i = 0; i < n; i += 64)
    {
        for (size_t k = 0; k < 64; k += 16)
        {
            const __m128i v = _mm_load_si128((const __m128i*)(from + i + k));
            if (NT)
                _mm_stream_si128((__m128i*)(to + i + k), v);
            else
                _mm_store_si128((__m128i*)(to + i + k), v);
        }
        BARRIER(to + i);
    }
    if (NT) _mm_sfence();
}
#endif

// ------------------------------------------------------------------------------------------------------------- 64-bit Arm
#if defined(__aarch64__)
void
neon_read(const char* const p, const size_t n)
{
    uint64x2_t a = vdupq_n_u64(0), b = a, c = a, d = a;
    for (size_t i = 0; i < n; i += 64)
    {
        a = veorq_u64(a, vld1q_u64((const uint64_t*)(p + i)));
        b = veorq_u64(b, vld1q_u64((const uint64_t*)(p + i + 16)));
        c = veorq_u64(c, vld1q_u64((const uint64_t*)(p + i + 32)));
        d = veorq_u64(d, vld1q_u64((const uint64_t*)(p + i + 48)));
    }
    a = veorq_u64(veorq_u64(a, b), veorq_u64(c, d));
    KEEP(a);
}

// STNP: a hint that the line is not worth keeping in the caches. Unlike on x86, a CPU may ignore it.
template<bool NT>
inline void
neon_store_pair(char* const p, const uint64x2_t a, const uint64x2_t b)
{
    if (NT)
        asm volatile("stnp %q[a], %q[b], [%[p]]" : : [a] "w"(a), [b] "w"(b), [p] "r"(p) : "memory");
    else
        asm volatile("stp %q[a], %q[b], [%[p]]" : : [a] "w"(a), [b] "w"(b), [p] "r"(p) : "memory");
}

template<bool NT>
void
neon_write(char* const p, const size_t n)
{
    const uint64x2_t v = vdupq_n_u64(0x0123456789abcdef);
    for (size_t i = 0; i < n; i += 64)
    {
        neon_store_pair<NT>(p + i, v, v);
        neon_store_pair<NT>(p + i + 32, v, v);
    }
}

template<bool NT>
void
neon_copy(char* const to, const char* const from, const size_t n)
{
    for (size_t i = 0; i < n; i += 64)
    {
        neon_store_pair<NT>(to + i, vld1q_u64((const uint64_t*)(from + i)), vld1q_u64((const uint64_t*)(from + i + 16)));
        neon_store_pair<NT>(
          to + i + 32, vld1q_u64((const uint64_t*)(from + i + 32)), vld1q_u64((const uint64_t*)(from + i + 48)));
    }
}
#endif

// ----------------------------------------------------------------------------------------------------------- everywhere
void
generic_read(const char* const p, const size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i += 8)
    {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        sum ^= v;
    }
    KEEP(sum);
}

void
generic_write(char* const p, const size_t n)
{
    const uint64_t v = 0x0123456789abcdef;
    for (size_t i = 0; i < n; i += 64)
    {
        for (size_t k = 0; k < 64; k += 8)
            std::memcpy(p + i + k, &v, 8);
        BARRIER(p + i);
    }
}

void
generic_copy(char* const to, const char* const from, const size_t n)
{
    for (size_t i = 0; i < n; i += 64)
    {
        for (size_t k = 0; k < 64; k += 8)
        {
            uint64_t v;
            std::memcpy(&v, from + i + k, 8);
            std::memcpy(to + i + k, &v, 8);
        }
        BARRIER(to + i);
    }
}

void
generic_compute(const size_t iterations)
{
    double v[16];
    for (int k = 0; k < 16; k++)
        v[k] = 0.5 + 0.01 * k;
    for (size_t i = 0; i < iterations; i++)
        for (double& x : v)
            x = x * 0.99991 + 0.00007;
    KEEP(v);
}
}

const std::vector<Kernels>&
kernels()
{
    static const std::vector<Kernels> all = []
    {
        std::vector<Kernels> v;
#if defined(__x86_64__)
        if (__builtin_cpu_supports("avx2"))
            v.push_back({ "avx2", avx2_read, avx2_write<false>, avx2_write<true>, avx2_copy<false>, avx2_copy<true>,
                          avx2_compute });
        v.push_back({ "sse2", sse2_read, sse2_write<false>, sse2_write<true>, sse2_copy<false>, sse2_copy<true>,
                      generic_compute });
#elif defined(__aarch64__)
        v.push_back({ "neon", neon_read, neon_write<false>, neon_write<true>, neon_copy<false>, neon_copy<true>,
                      generic_compute });
#endif
        // no portable way to go around the caches: here the "nt" kernels are the normal ones
        v.push_back({ "generic", generic_read, generic_write, generic_write, generic_copy, generic_copy,
                      generic_compute });
        return v;
    }();
    return all;
}
}
