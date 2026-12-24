#include "benchmarks_common.hpp"
#include "uma_bench/experiment.hpp"

#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

namespace uma_bench
{
std::vector<Saturation::Peak>
find_saturation(const std::vector<Saturation::Point>& points, double threshold)
{
    if (!(threshold > 0. && threshold <= 1.)) throw std::invalid_argument("threshold must be in (0,1]");
    using Key = std::pair<std::string, std::string>;
    std::map<Key, std::map<size_t, double>> curves;
    for (const auto& p : points)
    {
        if (!p.workers || p.rates.empty() ||
            std::any_of(p.rates.begin(), p.rates.end(), [](double x) { return !(x > 0.) || !std::isfinite(x); }))
            throw std::invalid_argument("invalid saturation point");
        if (!curves[{ p.device, p.op }].emplace(p.workers, median(p.rates)).second)
            throw std::invalid_argument("duplicate saturation point");
    }
    std::vector<Saturation::Peak> result;
    for (const auto& [key, curve] : curves)
    {
        auto best = std::max_element(curve.begin(), curve.end(), [](auto a, auto b) { return a.second < b.second; });
        auto enough =
          std::find_if(curve.begin(), curve.end(), [&](auto x) { return x.second >= threshold * best->second; });
        result.push_back({ key.first, key.second, best->first, enough->first, best->second, enough->second });
    }
    return result;
}

Saturation
measure_saturation(const Topology& topology,
                   const Gpu_info* info,
                   const Saturation_options& o,
                   const Experiment_progress& progress)
{
    if (!o.rounds || !(o.seconds > 0.) || !(o.warm_up >= 0.) || !std::isfinite(o.seconds + o.warm_up) ||
        !(o.threshold > 0. && o.threshold <= 1.))
        throw std::invalid_argument("invalid saturation options");
    std::mt19937 rng(o.seed);
    Saturation result;
    struct Configuration
    {
        std::vector<int> cpus;
        unsigned groups;
        size_t bytes, first;
    };
    std::vector<Configuration> configs;
    for (const auto& name : placements_and_all(topology, o.placements))
    {
        auto cpus = topology.place(Placement::parse(name));
        const size_t bytes = o.bytes ? o.bytes : std::max<size_t>(64u << 20, beyond_caches(topology, 16, cpus));
        for (size_t n = 1; n <= cpus.size() && !o.cpu_ops.empty(); ++n)
        {
            configs.push_back({ { cpus.begin(), cpus.begin() + n }, 0, bytes, result.points.size() });
            for (auto op : o.cpu_ops)
            {
                if (op == Cpu_op::COMPUTE) throw std::invalid_argument("saturation requires memory operations");
                result.points.push_back({ "cpu " + name, to_string(op), n, 0, {} });
            }
        }
    }
    if (info && !o.gpu_ops.empty())
        for (unsigned n : o.groups)
        {
            if (!n) throw std::invalid_argument("zero work groups");
            configs.push_back({ {}, n, 0, result.points.size() });
            for (auto op : o.gpu_ops)
            {
                if (op == Gpu_op::COMPUTE) throw std::invalid_argument("saturation requires memory operations");
                result.points.push_back({ "gpu", to_string(op), n, 0, {} });
            }
        }
    if (configs.empty()) throw std::invalid_argument("no saturation configurations");
    for (size_t round = 0; round < o.rounds; ++round)
    {
        std::shuffle(configs.begin(), configs.end(), rng);
        for (const auto& config : configs)
        {
            const auto measure = [&](auto& device, const auto& operations, size_t bytes)
            {
                const auto& point = result.points[config.first];
                if (progress)
                    progress("saturation " + point.device + " " + std::to_string(point.workers) + ", round " +
                             std::to_string(round + 1));
                std::vector<size_t> order(operations.size());
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                for (size_t i : order)
                {
                    auto& p = result.points[config.first + i];
                    auto run = device.run_for(operations[i], o.warm_up + o.seconds);
                    p.bytes = bytes;
                    p.rates.push_back(steady_rate(run, o.warm_up, o.seconds));
                }
            };
            if (config.groups)
            {
                auto options = o.gpu;
                options.groups = config.groups;
                Gpu gpu(*info, options);
                if (gpu.groups() != config.groups)
                    throw std::invalid_argument("requested workgroup count exceeds device limit");
                measure(gpu, o.gpu_ops, gpu.all_bytes());
            }
            else
            {
                Cpu_load cpu(config.cpus, (config.bytes - 1) / config.cpus.size() + 1);
                measure(cpu, o.cpu_ops, cpu.bytes_per_thread() * cpu.threads());
            }
        }
    }
    result.peaks = find_saturation(result.points, o.threshold);
    return result;
}

void
Saturation::save(const std::string& dir) const
{
    Csv raw(dir + "/saturation.csv", { "device", "op", "workers", "bytes", "round", "bytes_per_s" });
    for (const auto& p : points)
        for (size_t r = 0; r < p.rates.size(); ++r)
            raw.row(p.device, p.op, p.workers, p.bytes, r, p.rates[r]);
    Csv summary(dir + "/saturation_peaks.csv",
                { "device", "op", "peak_workers", "threshold_workers", "peak_bytes_per_s", "threshold_bytes_per_s" });
    for (const auto& p : peaks)
        summary.row(p.device, p.op, p.best, p.enough, p.peak, p.sustained);
}
}
