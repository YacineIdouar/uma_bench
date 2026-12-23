#pragma once

#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace uma_bench
{
// Bytes between two links of a chain: the smallest line of these chips. With more, some lines would never be used, and a
// cache that spreads its lines well would seem larger than it is: twice for the L2 of an Intel GPU, with 128 bytes.
constexpr size_t link_size = 64;

// next[i] is the link that follows i. One random cycle through all the links (Sattolo's algorithm): a prefetcher finds
// nothing to guess, and no part of the window is left out. Another 'seed' gives another order.
inline std::vector<uint32_t>
random_cycle(const size_t links, const size_t seed = 0)
{
    std::vector<uint32_t> next(links);
    std::iota(next.begin(), next.end(), 0u);
    std::mt19937_64 random(12345 + seed);
    for (size_t i = links; i > 1; i--)
        std::swap(next[i - 1], next[random() % (i - 1)]);
    return next;
}

// Writes a chain through the links of a window, in another random order at each turn. Some large Arm cores remember the order of
// the reads that missed: with a single order, a CIX P1 reads 1.5 MB, three times its L2, as fast as its L2. The orders are in
// different words of the same lines. When a turn is longer than a measure, two orders are enough.
inline void
write_chain(char* const data, const size_t links)
{
    const size_t orders = links > 1u << 18 ? 2 : link_size / sizeof(char*);
    for (size_t order = 0; order < orders; order++)
    {
        const std::vector<uint32_t> next = random_cycle(links, order);
        for (size_t i = 0; i < links; i++)
        {
            const size_t word = next[i] ? order : (order + 1) % orders; // back to the first link: the next order begins
            *(char**)(data + i * link_size + order * sizeof(char*)) = data + next[i] * link_size + word * sizeof(char*);
        }
    }
}
}
