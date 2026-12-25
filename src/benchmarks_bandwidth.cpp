#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "benchmarks_common.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
Bandwidth::Round
one_bandwidth_round(const Topology& topology, Gpu* const gpu, const Bandwidth_options& o, const Progress& say)
{
    const double warm_up = o.warm_up;
    const double duration = warm_up + o.seconds;
    Bandwidth::Round result;
    std::unique_ptr<Cpu_load> cpu;
    std::string device;
    const auto placements = placements_and_all(topology, o.placements);
    for (const auto& text : placements)
    {
        device = "cpu " + text;
        const auto cpus = topology.place(Placement::parse(text));
        cpu.reset(); // gives its memory back before the next one takes some
        const size_t bytes = std::max<size_t>(beyond_caches(topology, 16, cpus), 64u << 20);
        cpu = std::make_unique<Cpu_load>(cpus, bytes / cpus.size());
        for (const auto op : { Cpu_op::READ, Cpu_op::WRITE, Cpu_op::COPY })
        {
            say(device + ", " + to_string(op));
            const Run run = cpu->run_for(op, duration);
            result.alone.push_back({ device, to_string(op), steady_rate(run, warm_up, o.seconds) });
        }
    }
    if (!gpu) return result;
    for (const auto op : { Gpu_op::READ, Gpu_op::WRITE, Gpu_op::COPY })
    {
        say(std::string("gpu, ") + to_string(op));
        result.alone.push_back({ "gpu", to_string(op), steady_rate(gpu->run_for(op, duration), warm_up, o.seconds) });
    }
    const std::vector<std::pair<Cpu_op, Gpu_op>> mixes = { { Cpu_op::READ, Gpu_op::READ },
                                                           { Cpu_op::WRITE, Gpu_op::WRITE },
                                                           { Cpu_op::READ, Gpu_op::WRITE },
                                                           { Cpu_op::WRITE, Gpu_op::READ },
                                                           { Cpu_op::COPY, Gpu_op::COPY } };
    for (const auto& text : placements)
    {
        if (!o.pair_all && text != placements.back()) continue;
        if (device != "cpu " + text)
        {
            device = "cpu " + text;
            const auto cpus = topology.place(Placement::parse(text));
            cpu.reset();
            const auto bytes = std::max<size_t>(beyond_caches(topology, 16, cpus), 64u << 20);
            cpu = std::make_unique<Cpu_load>(cpus, bytes / cpus.size());
        }
        for (const auto& mix : mixes)
        {
            say(device + ", " + to_string(mix.first) + ", with gpu, " + to_string(mix.second));
            Trial trial;
            for (int attempt = 1; attempt <= 3; ++attempt)
            {
                trial = run_trial([&](double s) { return cpu->run_for(mix.first, s); },
                                  [&](double s) { return gpu->run_for(mix.second, s); },
                                  { warm_up, o.seconds, gpu->info().render_node });
                if (trial.valid()) break;
                const auto problem = "incomplete overlap (" + std::to_string(trial.overlap) + " of " +
                                     std::to_string(trial.seconds) + " s, clock uncertainty " +
                                     std::to_string(trial.uncertainty) + " s)";
                if (attempt == 3) throw std::runtime_error("bandwidth: " + problem + " after 3 attempts");
                say(problem + ", retrying this pair");
            }
            result.timing.push_back(trial);
            result.together.push_back(
              { device, to_string(mix.first), to_string(mix.second), *trial.cpu_rate, *trial.gpu_rate });
        }
    }
    return result;
}

Bandwidth
measure_bandwidth(const Topology& topology, Gpu* const gpu, const Bandwidth_options& o, const Progress& progress)
{
    if (!(o.seconds > 0.) || !(o.warm_up >= 0.) || !std::isfinite(o.seconds + o.warm_up) || !o.rounds)
        throw std::invalid_argument("measure_bandwidth: nothing to measure");
    std::vector<Bandwidth::Round> rounds;
    for (size_t i = 1; i <= o.rounds; i++)
    {
        const std::string round = "bandwidth, round " + std::to_string(i) + " of " + std::to_string(o.rounds) + ": ";
        rounds.push_back(one_bandwidth_round(topology,
                                             gpu,
                                             o,
                                             [&](const std::string& text)
                                             {
                                                 if (progress) progress(round + text);
                                             }));
    }

    // the same measure in all the rounds
    const auto middle = [&](const auto& value)
    {
        std::vector<double> values;
        for (const auto& r : rounds)
            values.push_back(value(r));
        return median(values);
    };
    Bandwidth result;
    result.alone = rounds.front().alone;
    result.together = rounds.front().together;
    for (size_t i = 0; i < result.alone.size(); i++)
        result.alone[i].bytes_per_second =
          middle([i](const Bandwidth::Round& r) { return r.alone[i].bytes_per_second; });
    for (size_t i = 0; i < result.together.size(); i++)
    {
        auto& x = result.together[i];
        x.cpu_bytes_per_second = middle([i](const Bandwidth::Round& r) { return r.together[i].cpu_bytes_per_second; });
        x.gpu_bytes_per_second = middle([i](const Bandwidth::Round& r) { return r.together[i].gpu_bytes_per_second; });
    }
    result.rounds = std::move(rounds);
    return result;
}

void
Bandwidth::save(const std::string& dir) const
{
    Csv raw(dir + "/bandwidth_rounds.csv",
            { "round",
              "device",
              "cpu_op",
              "gpu_op",
              "cpu_bytes_per_s",
              "gpu_bytes_per_s",
              "combined_bytes_per_s",
              "overlap_s",
              "skew_s",
              "uncertainty_s",
              "dram_read_bytes_per_s",
              "dram_write_bytes_per_s",
              "package_watts",
              "cpu_mhz",
              "gpu_mhz" });
    for (size_t i = 0; i < rounds.size(); ++i)
    {
        for (const auto& x : rounds[i].alone)
        {
            const bool gpu = x.device == "gpu";
            raw.row(i,
                    x.device,
                    gpu ? "none" : x.op,
                    gpu ? x.op : "none",
                    gpu ? 0. : x.bytes_per_second,
                    gpu ? x.bytes_per_second : 0.,
                    x.bytes_per_second,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "");
        }
        for (size_t j = 0; j < rounds[i].together.size(); ++j)
        {
            const auto& x = rounds[i].together[j];
            const auto& t = rounds[i].timing.at(j);
            raw.row(i,
                    x.device,
                    x.cpu_op,
                    x.gpu_op,
                    x.cpu_bytes_per_second,
                    x.gpu_bytes_per_second,
                    x.cpu_bytes_per_second + x.gpu_bytes_per_second,
                    t.overlap,
                    t.skew,
                    t.uncertainty,
                    t.dram_read,
                    t.dram_write,
                    t.watts,
                    t.cpu_mhz,
                    t.gpu_mhz);
        }
    }
    Csv a(dir + "/bandwidth_alone.csv", { "device", "op", "bytes_per_s" });
    for (const auto& x : alone)
        a.row(x.device, x.op, x.bytes_per_second);
    Csv t(dir + "/bandwidth_together.csv", { "device", "cpu_op", "gpu_op", "cpu_bytes_per_s", "gpu_bytes_per_s" });
    for (const auto& x : together)
        t.row(x.device, x.cpu_op, x.gpu_op, x.cpu_bytes_per_second, x.gpu_bytes_per_second);
}
}
