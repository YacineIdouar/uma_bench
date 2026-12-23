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
// nothing to guess, and no part of the window is left out.
inline std::vector<uint32_t>
random_cycle(const size_t links)
{
    std::vector<uint32_t> next(links);
    std::iota(next.begin(), next.end(), 0u);
    std::mt19937_64 random(12345);
    for (size_t i = links; i > 1; i--)
        std::swap(next[i - 1], next[random() % (i - 1)]);
    return next;
}
}
