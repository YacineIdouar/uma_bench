#include "benchmarks_common.hpp"
#include "chain.hpp"
#include "clock.hpp"
#include "memory.hpp"
#include "uma_bench/affinity.hpp"
#include "uma_bench/experiment.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace uma_bench
{
namespace
{
constexpr size_t batch = 1024;

// Only attribute a VMA's huge pages when the whole mapping belongs to the probe.
std::optional<size_t>
huge_bytes(const Buffer& buffer)
{
    std::ifstream file("/proc/self/smaps");
    const auto address = reinterpret_cast<uintptr_t>(buffer.data);
    bool found = false;
    for (std::string line; std::getline(file, line);)
    {
        unsigned long first, last, kib;
        if (std::sscanf(line.c_str(), "%lx-%lx", &first, &last) == 2)
            found = first == address && last - first == buffer.bytes;
        else if (found && std::sscanf(line.c_str(), "AnonHugePages: %lu kB", &kib) == 1)
            return kib * 1024;
    }
    return {};
}

// Stride across each residue class, then join the classes so every line participates.
void
write_stride(char* data, size_t links, size_t stride)
{
    size_t previous = 0;
    const auto groups = std::gcd(links, stride);
    for (size_t group = 0; group < groups; ++group)
    {
        size_t index = group;
        do
        {
            *(char**)(data + previous * link_size) = data + index * link_size;
            previous = index;
            index = (index + stride) % links;
        } while (index != group);
    }
    *(char**)(data + previous * link_size) = data;
}

template<size_t N>
Run
probe_cpu(int cpu, std::array<char*, 8> pointers, double seconds)
{
    Pin pin(cpu);
    Run r;
    r.passes.resize(1);
    auto& passes = r.passes.front();
    passes.reserve(16384);
    r.host_start = now_s();
    double t = r.host_start;
    do
    {
        if constexpr (N == 1)
            pointers[0] = follow(pointers[0], batch);
        else
            for (size_t step = 0; step < batch / N; ++step)
                for (size_t i = 0; i < N; ++i)
                    pointers[i] = *(char**)pointers[i];
        const double end = now_s();
        passes.push_back({ t - r.host_start, end - t });
        t = end;
    } while (t < r.host_start + seconds);
    asm volatile("" : : "m"(pointers));
    r.seconds = t - r.host_start;
    return r;
}

std::optional<double>
satisfaction(const std::optional<double>& actual, double target)
{
    if (!actual || !(target > 0.)) return {};
    return *actual / target;
}
}

Experiment
measure_experiment(Experiment_kind kind,
                   const Topology& topology,
                   Gpu* gpu,
                   const Experiment_options& o,
                   const Experiment_progress& progress)
{
    const bool idle = kind == Experiment_kind::IDLE, loaded = kind == Experiment_kind::LOADED;
    const bool probe = idle || loaded, cpu_probe = probe && o.probe == Probe::CPU;
    const bool power = kind == Experiment_kind::POWER;
    const bool cpu_control = loaded && !gpu && cpu_probe;
    if (!gpu && !cpu_control && !(idle && cpu_probe)) throw std::invalid_argument("this experiment needs a GPU");
    if (!o.rounds || !(o.seconds > 0.) || !(o.warm_up >= 0.) || !(o.burst_seconds >= 0.) ||
        !std::isfinite(o.seconds + o.warm_up + o.burst_seconds) || o.steps > 1000 ||
        (probe && (o.window < 2048 || o.window % link_size || o.window / link_size > UINT32_MAX)))
        throw std::invalid_argument(
          "invalid experiment options, use a window of at least 2048 bytes aligned to 64 bytes");
    if (!power && (o.cpu_op == Cpu_op::COMPUTE || o.gpu_op == Gpu_op::COMPUTE))
        throw std::invalid_argument("use power for compute workloads");
    if (gpu && gpu->window()) throw std::invalid_argument("reset the GPU cache window before starting an experiment");
    const size_t steps = o.steps ? o.steps : loaded ? 12 : 5;
    Experiment result;
    Trial_options timing{ o.warm_up, o.seconds, gpu ? gpu->info().render_node : "" };
    Workload chase;
    std::unique_ptr<Buffer> memory;
    if (cpu_probe)
    {
        result.probe_cpu = o.probe_cpu < 0 ? topology.place(Placement::parse("all:1")).front() : o.probe_cpu;
        const Pin pin(result.probe_cpu);
        memory = std::make_unique<Buffer>(o.window, o.huge_pages);
        if ((o.chains != 1 && o.chains != 2 && o.chains != 4 && o.chains != 8) || o.window % (link_size * o.chains))
            throw std::invalid_argument("the CPU probe needs 1, 2, 4 or 8 equally sized chains");
        const size_t links = o.window / link_size / o.chains;
        if (o.stride >= links) throw std::invalid_argument("stride must be smaller than one chain");
        std::array<char*, 8> starts{};
        for (size_t i = 0; i < o.chains; i++)
        {
            starts[i] = memory->data + i * links * link_size;
            if (o.stride)
                write_stride(starts[i], links, o.stride);
            else
                write_chain(starts[i], links, 100 * i);
            follow(starts[i], links);
        }
        result.probe_huge_bytes = huge_bytes(*memory);
        const auto fn = o.chains == 1   ? probe_cpu<1>
                        : o.chains == 2 ? probe_cpu<2>
                        : o.chains == 4 ? probe_cpu<4>
                                        : probe_cpu<8>;
        chase = [&, fn, starts](double s) { return fn(result.probe_cpu, starts, s); };
        if (cpu_control)
            timing.gpu_probe_reads = batch; // second worker slot, no GPU traffic
        else
            timing.cpu_probe_reads = batch;
    }
    else if (probe)
    {
        if (o.chains != 1 || o.stride) throw std::invalid_argument("stride and chains require a CPU probe");
        if (!gpu->latency(o.window)) throw std::runtime_error("cannot initialize GPU chase");
        chase = [&](double s) { return gpu->chase_for(s, batch); };
        timing.gpu_probe_reads = batch;
    }

    std::unique_ptr<Cpu_load> cpu;
    if (!idle && (!cpu_probe || cpu_control))
    {
        auto placement = Placement::parse(o.placement);
        if (cpu_control) placement.avoid.push_back(result.probe_cpu);
        result.cpus = topology.place(placement);
        size_t bytes = power         ? result.cpus.size() * 4096
                       : o.cpu_bytes ? o.cpu_bytes
                                     : std::max<size_t>(64u << 20, beyond_caches(topology, 16, result.cpus));
        cpu = std::make_unique<Cpu_load>(result.cpus, (bytes - 1) / result.cpus.size() + 1);
        result.cpu_bytes = cpu->bytes_per_thread() * cpu->threads();
    }
    if (gpu) result.gpu_bytes = gpu->all_bytes();
    const bool gpu_load = gpu && !idle && (!probe || cpu_probe);
    const auto cpu_op = power ? Cpu_op::COMPUTE : o.cpu_op;
    const auto gpu_op = power ? Gpu_op::COMPUTE : o.gpu_op;
    const auto calibrate = [&](auto& device, auto op)
    {
        std::vector<double> rates;
        for (size_t i = 0; i < std::min<size_t>(3, o.rounds); ++i)
            rates.push_back(steady_rate(device.run_for(op, o.warm_up + o.seconds), o.warm_up, o.seconds));
        const double peak = median(rates);
        if (!(peak > 0.)) throw std::runtime_error("calibration failed");
        return peak;
    };
    if (cpu && !power) result.cpu_peak = calibrate(*cpu, cpu_op);
    if (gpu_load && !power) result.gpu_peak = calibrate(*gpu, gpu_op);

    std::vector<std::pair<double, double>> cells;
    if (idle)
        cells.emplace_back(0., 0.);
    else if (power)
        cells = { { 1., 0. }, { 0., 1. }, { 1., 1. } };
    else
        for (size_t i = 0; i <= (cpu ? steps : 0); ++i)
            for (size_t j = 0; j <= (gpu_load ? steps : 0); ++j)
                cells.emplace_back((double)i / steps, (double)j / steps);
    std::mt19937 rng(o.seed);
    const auto rate = [&](double fraction, double peak)
    {
        // An unregulated full-demand endpoint makes the single-device cells comparable to B3.
        return fraction == 1. ? Load_rate{} : Load_rate{ fraction * peak, o.burst_seconds };
    };
    for (size_t round = 0; round < o.rounds; ++round)
    {
        std::shuffle(cells.begin(), cells.end(), rng);
        for (const auto& cell : cells)
        {
            const double a = cell.first, b = cell.second;
            if (progress)
                progress("round " + std::to_string(round + 1) + ", CPU " + std::to_string(a) + ", GPU " +
                         std::to_string(b));
            Workload first, second;
            if (cpu_probe && !cpu_control)
                first = chase;
            else if (probe)
                second = chase;
            if (a) first = [&](double s) { return cpu->run_for(cpu_op, s, rate(a, result.cpu_peak)); };
            if (b) second = [&](double s) { return gpu->run_for(gpu_op, s, rate(b, result.gpu_peak)); };
            auto t = run_trial(first, second, timing);
            // A scheduling delay or inconclusive device timestamps can leave a probe with no usable batch.
            for (int retry = 0; probe && t.latency_ns.empty() && retry < 2; ++retry)
            {
                if (progress) progress("no complete latency batch, retrying this point");
                t = run_trial(first, second, timing);
            }
            if (cpu_control) t.gpu_passes.reset();
            if (probe && t.latency_ns.empty()) throw std::runtime_error("no complete latency batch, increase duration");
            result.rows.push_back({ round, a, b, std::move(t) });
        }
    }
    return result;
}

void
Experiment::save(const std::string& dir) const
{
    Csv csv(dir + "/trials.csv",
            { "round",
              "cpu_fraction",
              "gpu_fraction",
              "cpu_requested",
              "gpu_requested",
              "cpu_bytes_per_s",
              "gpu_bytes_per_s",
              "cpu_satisfaction",
              "gpu_satisfaction",
              "cpu_passes_per_s",
              "gpu_passes_per_s",
              "seconds",
              "overlap_s",
              "skew_s",
              "uncertainty_s",
              "valid",
              "cpu_mhz",
              "gpu_mhz",
              "package_watts",
              "dram_read_bytes_per_s",
              "dram_write_bytes_per_s",
              "throttling",
              "batches",
              "median_ns",
              "p95_ns",
              "p99_ns" });
    Csv samples(dir + "/latency_batches.csv", { "round", "cpu_fraction", "gpu_fraction", "batch", "ns_per_read" });
    for (const auto& r : rows)
    {
        const auto& t = r.trial;
        const auto& ns = t.latency_ns;
        const auto percentile = [&](double q) -> std::optional<double>
        {
            if (ns.empty()) return {};
            return quantile(ns, q);
        };
        const double a = r.cpu_fraction * cpu_peak, b = r.gpu_fraction * gpu_peak;
        csv.row(r.round,
                r.cpu_fraction,
                r.gpu_fraction,
                a,
                b,
                t.cpu_rate,
                t.gpu_rate,
                satisfaction(t.cpu_rate, a),
                satisfaction(t.gpu_rate, b),
                t.cpu_passes,
                t.gpu_passes,
                t.seconds,
                t.overlap,
                t.skew,
                t.uncertainty,
                (int)t.valid(),
                t.cpu_mhz,
                t.gpu_mhz,
                t.watts,
                t.dram_read,
                t.dram_write,
                t.throttling,
                ns.size(),
                percentile(.5),
                percentile(.95),
                percentile(.99));
        for (size_t i = 0; i < ns.size(); ++i)
            samples.row(r.round, r.cpu_fraction, r.gpu_fraction, i, ns[i]);
    }
}
}
