#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

#include "benchmarks_common.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
Gpu_memories
measure_gpu_memories(const Topology& topology, const Gpu_info& info, const Memory_options& o, const Progress& progress)
{
    if (!(o.seconds > 0.) || !(o.cache_seconds > 0.) || !o.rounds)
        throw std::invalid_argument("measure_gpu_memories: nothing to measure");
    constexpr size_t largest = 128u << 20; // bytes of the largest window: well beyond the caches of an integrated GPU

    Gpu_memories result;
    Gpu_options go;
    result.usual = Gpu(info, go).memory_type().index;
    for (const auto& type : info.memory_types)
    {
        const auto& known = result.memories;
        if (!type.usable || std::any_of(known.begin(), known.end(), [&](const auto& k) { return k.name() == type.name(); }))
            continue;
        try
        {
            go.memory_type = type.index;
            Gpu(info, go);
            result.memories.push_back(type);
        }
        catch (const std::invalid_argument&) // not for buffers; the next one with the same flags may be
        {
        }
    }
    size_t heap = SIZE_MAX; // the smallest: the same bytes in every memory, or the largest one would seem faster
    for (const auto& m : result.memories)
        heap = std::min(heap, m.heap_bytes);
    go.parts = (unsigned)std::clamp<size_t>(heap / 4 / go.bytes, 1, go.parts);

    Bandwidth_options bo;
    bo.seconds = o.seconds;
    bo.placements = { placements_and_all(topology, {}).back() };
    result.cpu = bo.placements[0];
    for (size_t r = 0; r < o.rounds; r++)
        for (size_t i = 0; i < result.memories.size(); i++)
        {
            const int memory = result.memories[(r + i) % result.memories.size()].index;
            const Progress say = [&](const std::string& text)
            {
                if (progress)
                    progress("memory " + std::to_string(memory) + ", round " + std::to_string(r + 1) + " of " +
                             std::to_string(o.rounds) + ": " + text);
            };
            go.memory_type = memory;
            Gpu gpu(info, go);
            const Bandwidth b = one_bandwidth_round(topology, &gpu, bo, say);
            for (const auto& x : b.alone)
            {
                const bool cpu = x.device != "gpu";
                result.rates.push_back({ memory, r, cpu ? x.op : "none", cpu ? "none" : x.op, cpu ? x.bytes_per_second : 0.,
                                         cpu ? 0. : x.bytes_per_second });
            }
            for (const auto& x : b.together)
                result.rates.push_back({ memory, r, x.cpu_op, x.gpu_op, x.cpu_bytes_per_second, x.gpu_bytes_per_second });
            say("gpu, caches");
            for (const auto& p : one_gpu_cache_round(gpu, o.cache_seconds, SIZE_MAX, largest))
                result.windows.push_back({ memory, r, p.window, p.read, p.write });
            say("gpu, latency");
            for (const auto& p : one_gpu_latency_round(gpu, largest))
                result.latencies.push_back({ memory, r, p.window, p.ns });
        }
    return result;
}

void
Gpu_memories::save(const std::string& dir) const
{
    Csv m(dir + "/memory_types.csv", { "memory", "flags", "heap_bytes", "usual", "vulkan" });
    for (const auto& x : memories)
        m.row(x.index, x.name(), x.heap_bytes, x.index == usual ? 1 : 0, x.vulkan_name());
    Csv b(dir + "/memory_bandwidth.csv", { "memory", "round", "cpu", "cpu_op", "gpu_op", "cpu_bytes_per_s", "gpu_bytes_per_s" });
    for (const auto& x : rates)
        b.row(x.memory, x.round, cpu, x.cpu_op, x.gpu_op, x.cpu_bytes_per_second, x.gpu_bytes_per_second);
    Csv c(dir + "/memory_curves.csv", { "memory", "round", "window_bytes", "read_bytes_per_s", "write_bytes_per_s" });
    for (const auto& x : windows)
        c.row(x.memory, x.round, x.window, x.read, x.write);
    Csv l(dir + "/memory_latency.csv", { "memory", "round", "window_bytes", "ns" });
    for (const auto& x : latencies)
        l.row(x.memory, x.round, x.window, x.ns);
}
}
