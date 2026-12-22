#include <algorithm>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

#include "benchmarks_common.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
constexpr double warm_up = 0.3; // seconds, not counted: B2 finds copies steady well before that

// Bytes per second during the 'seconds' that follow the warm-up. Only what all the threads do at the same time counts:
// not the end, when the fast ones have finished.
double
steady_rate(const Run& run, const double seconds)
{
    size_t passes = 0;
    double overlap = 0.; // in passes
    for (const auto& thread : run.passes)
        for (const auto& p : thread)
        {
            const double from = std::max(p.start, warm_up), to = std::min(p.start + p.seconds, warm_up + seconds);
            if (to > from) overlap += (to - from) / p.seconds;
            passes++;
        }
    return run.bytes / (double)passes * overlap / seconds;
}

Bandwidth
one_round(const Topology& topology, Gpu* const gpu, const Bandwidth_options& o, const Progress& say)
{
    const double duration = warm_up + o.seconds;
    Bandwidth result;
    std::unique_ptr<Cpu_load> cpu;
    std::string device;
    for (const auto& text : placements_and_all(topology, o.placements))
    {
        device = "cpu " + text;
        const auto cpus = topology.place(Placement::parse(text));
        cpu.reset(); // gives its memory back before the next one takes some
        const size_t bytes = std::max<size_t>(beyond_caches(topology, 16, cpus), 64u << 20);
        cpu = std::make_unique<Cpu_load>(cpus, bytes / cpus.size());
        for (const auto op : { Cpu_op::READ, Cpu_op::WRITE, Cpu_op::COPY })
        {
            say(device + ", " + to_string(op));
            result.alone.push_back({ device, to_string(op), steady_rate(cpu->run_for(op, duration), o.seconds) });
        }
    }
    if (!gpu) return result;
    for (const auto op : { Gpu_op::READ, Gpu_op::WRITE, Gpu_op::COPY })
    {
        say(std::string("gpu, ") + to_string(op));
        result.alone.push_back({ "gpu", to_string(op), steady_rate(gpu->run_for(op, duration), o.seconds) });
    }
    const std::vector<std::pair<Cpu_op, Gpu_op>> mixes = { { Cpu_op::READ, Gpu_op::READ },
                                                          { Cpu_op::WRITE, Gpu_op::WRITE },
                                                          { Cpu_op::READ, Gpu_op::WRITE },
                                                          { Cpu_op::WRITE, Gpu_op::READ },
                                                          { Cpu_op::COPY, Gpu_op::COPY } };
    for (const auto& mix : mixes)
    {
        say(device + ", " + to_string(mix.first) + ", with gpu, " + to_string(mix.second));
        auto gpu_run = std::async(std::launch::async, [&] { return gpu->run_for(mix.second, duration); });
        const Run cpu_run = cpu->run_for(mix.first, duration);
        result.together.push_back({ device, to_string(mix.first), to_string(mix.second), steady_rate(cpu_run, o.seconds),
                                    steady_rate(gpu_run.get(), o.seconds) });
    }
    return result;
}
}

Bandwidth
measure_bandwidth(const Topology& topology, Gpu* const gpu, const Bandwidth_options& o, const Progress& progress)
{
    if (!(o.seconds > 0.) || !o.rounds) throw std::invalid_argument("measure_bandwidth: nothing to measure");
    std::vector<Bandwidth> rounds;
    for (size_t i = 1; i <= o.rounds; i++)
    {
        const std::string round = "bandwidth, round " + std::to_string(i) + " of " + std::to_string(o.rounds) + ": ";
        rounds.push_back(one_round(topology, gpu, o, [&](const std::string& text) { if (progress) progress(round + text); }));
    }

    // the same measure in all the rounds
    const auto middle = [&](const auto& value)
    {
        std::vector<double> values;
        for (const auto& r : rounds)
            values.push_back(value(r));
        return median(values);
    };
    Bandwidth result = rounds[0];
    for (size_t i = 0; i < result.alone.size(); i++)
        result.alone[i].bytes_per_second = middle([i](const Bandwidth& r) { return r.alone[i].bytes_per_second; });
    for (size_t i = 0; i < result.together.size(); i++)
    {
        auto& x = result.together[i];
        x.cpu_bytes_per_second = middle([i](const Bandwidth& r) { return r.together[i].cpu_bytes_per_second; });
        x.gpu_bytes_per_second = middle([i](const Bandwidth& r) { return r.together[i].gpu_bytes_per_second; });
    }
    return result;
}

void
Bandwidth::save(const std::string& dir) const
{
    Csv a(dir + "/bandwidth_alone.csv", { "device", "op", "bytes_per_s" });
    for (const auto& x : alone)
        a.row(x.device, x.op, x.bytes_per_second);
    Csv t(dir + "/bandwidth_together.csv", { "device", "cpu_op", "gpu_op", "cpu_bytes_per_s", "gpu_bytes_per_s" });
    for (const auto& x : together)
        t.row(x.device, x.cpu_op, x.gpu_op, x.cpu_bytes_per_second, x.gpu_bytes_per_second);
}
}
