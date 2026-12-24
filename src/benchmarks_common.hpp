#pragma once

#include <algorithm>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "uma_bench/benchmarks.hpp"
#include "uma_bench/run.hpp"
#include "uma_bench/topology.hpp"

namespace uma_bench
{
inline void
sleep_s(const double seconds)
{
    if (seconds > 0.) std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

// Bytes per second during the 'seconds' that follow the first 'skipped' ones. Only what all the threads do at the same time
// counts: not the end, when the fast ones have finished.
inline double
steady_rate(const Run& run, const double skipped, const double seconds)
{
    size_t passes = 0;
    double overlap = 0.; // in passes
    for (const auto& thread : run.passes)
        for (const auto& p : thread)
        {
            const double from = std::max(p.start, skipped), to = std::min(p.start + p.seconds, skipped + seconds);
            if (to > from) overlap += (to - from) / p.seconds;
            passes++;
        }
    return run.bytes / (double)passes * overlap / seconds;
}

// The placements asked for, or by default all the cores of each type, one type at a time.
inline std::vector<std::string>
placements_or_all(const Topology& topology, std::vector<std::string> placements)
{
    if (placements.empty())
        for (const auto& kind : topology.kinds())
            placements.push_back(kind.name + ":0");
    return placements;
}

// The same, then all the cores of the machine together if there are several types.
inline std::vector<std::string>
placements_and_all(const Topology& topology, const std::vector<std::string>& placements)
{
    auto all = placements_or_all(topology, placements);
    if (placements.empty() && topology.kinds().size() > 1) all.push_back("all:0");
    return all;
}

// Memory large enough for the caches not to matter: 'times' the last-level cache, but at most a quarter of the DRAM.
// Only the caches that 'cpus' can use count, if some are given.
inline size_t
beyond_caches(const Topology& topology, const size_t times, const std::vector<int>& cpus = {})
{
    size_t cache = 0;
    for (const auto* level : { &topology.l2(), &topology.l3() })
    {
        size_t sum = 0;
        for (const auto& c : *level)
            if (cpus.empty() || std::any_of(cpus.begin(), cpus.end(),
                                            [&](const int cpu)
                                            { return std::find(c.cpus.begin(), c.cpus.end(), cpu) != c.cpus.end(); }))
                sum += c.bytes;
        cache = std::max(cache, sum);
    }
    if (!cache) cache = 16u << 20; // Arm boards do not always declare their caches
    const size_t dram = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    return std::min(cache * times, dram / 4);
}

// One round of a benchmark, for the one that compares the memories of the GPU: the same measures.
Bandwidth::Round
one_bandwidth_round(const Topology& topology, Gpu* gpu, const Bandwidth_options& o, const Progress& say);

// 'fine': bytes from which the steps are finer. 'last': bytes of the largest window.
std::vector<Cache_bandwidth::Point>
one_gpu_cache_round(Gpu& gpu, double seconds, size_t fine, size_t last);

std::vector<Cache_latency::Point>
one_gpu_latency_round(Gpu& gpu, size_t largest);
}
