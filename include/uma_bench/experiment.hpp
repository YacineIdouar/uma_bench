#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "uma_bench/cpu_load.hpp"
#include "uma_bench/gpu.hpp"
#include "uma_bench/results.hpp"

namespace uma_bench
{
// A prepared workload. The argument includes warm-up and a short guard after the measurement.
// The returned passes must have a monotonic host origin (see Run). An empty function means idle.
using Workload = std::function<Run(double)>;

struct Trial
{
    double seconds = 0., overlap = 0., skew = 0., uncertainty = 0.;
    std::optional<double> cpu_rate, gpu_rate;     // bytes/s
    std::optional<double> cpu_passes, gpu_passes; // passes/s, also for compute
    std::optional<double> cpu_mhz, gpu_mhz, watts, dram_read, dram_write;
    std::string throttling;
    std::vector<double> latency_ns; // each value is the mean of one complete batch
    bool valid() const { return seconds > 0. && overlap >= seconds * 0.999; }
};

struct Trial_options
{
    double warm_up = 0.3, seconds = 0.5;
    std::string render_node;
    size_t cpu_probe_reads = 0, gpu_probe_reads = 0; // dependent reads per pass on the probe side
};

// Starts both functions together. Rates and counters refer to the same host interval.
// A late start or early finish invalidates the trial. Errors from either workload propagate to the caller.
UMA_BENCH_EXPORT Trial
run_trial(const Workload& cpu, const Workload& gpu, const Trial_options& options = {});

struct Saturation_options
{
    std::vector<std::string> placements; // sweep from one thread through each placement's limit
    std::vector<unsigned> groups = { 1, 4, 16, 64, 256, 1024 };
    std::vector<Cpu_op> cpu_ops = { Cpu_op::READ,    Cpu_op::WRITE,       Cpu_op::COPY,       Cpu_op::WRITE_NT,
                                    Cpu_op::COPY_NT, Cpu_op::READ2_WRITE, Cpu_op::READ_WRITE2 };
    std::vector<Gpu_op> gpu_ops = { Gpu_op::READ,
                                    Gpu_op::WRITE,
                                    Gpu_op::COPY,
                                    Gpu_op::READ2_WRITE,
                                    Gpu_op::READ_WRITE2 };
    Gpu_options gpu;
    size_t bytes = 0; // total CPU footprint, zero sizes it from the caches
    double seconds = 0.2, warm_up = 0.1, threshold = 0.95;
    size_t rounds = 3;
    unsigned seed = 12345;
};

struct Saturation
{
    struct Point
    {
        std::string device, op;
        size_t workers = 0, bytes = 0;
        std::vector<double> rates;
    };
    struct Peak
    {
        std::string device, op;
        size_t best = 0, enough = 0;
        double peak = 0., sustained = 0.;
    };
    std::vector<Point> points;
    std::vector<Peak> peaks;
    UMA_BENCH_EXPORT void save(const std::string& dir) const;
};

UMA_BENCH_EXPORT std::vector<Saturation::Peak>
find_saturation(const std::vector<Saturation::Point>& points, double threshold = 0.95);

using Experiment_progress = std::function<void(const std::string&)>;
UMA_BENCH_EXPORT Saturation
measure_saturation(const Topology& topology,
                   const Gpu_info* gpu,
                   const Saturation_options& options = {},
                   const Experiment_progress& progress = {});

enum class Experiment_kind
{
    IDLE,
    LOADED,
    SHARING,
    POWER
};
enum class Probe
{
    CPU,
    GPU
};

struct Experiment_options
{
    std::string placement = "all:0";
    Cpu_op cpu_op = Cpu_op::READ;
    Gpu_op gpu_op = Gpu_op::READ;
    Probe probe = Probe::CPU;
    int probe_cpu = -1;        // first available core by default
    size_t window = 64u << 20; // chase footprint
    size_t chains = 1;         // 1, 2, 4 or 8 independent CPU chains in disjoint regions
    size_t stride = 0;         // zero for random order, otherwise CPU stride in cache lines
    size_t cpu_bytes = 0;
    bool huge_pages = true; // request for the CPU probe, observed coverage is reported separately
    double seconds = 0.5, warm_up = 0.3, burst_seconds = 0.;
    size_t rounds = 3, steps = 0; // steps excludes zero, defaults to 12 for B5 and 5 for B6
    unsigned seed = 12345;
};

struct Experiment
{
    struct Row
    {
        size_t round = 0;
        double cpu_fraction = 0., gpu_fraction = 0.;
        Trial trial;
    };
    std::vector<Row> rows;
    double cpu_peak = 0., gpu_peak = 0.;
    std::optional<size_t> probe_huge_bytes;
    std::vector<int> cpus;
    int probe_cpu = -1;
    size_t cpu_bytes = 0, gpu_bytes = 0;
    UMA_BENCH_EXPORT void save(const std::string& dir) const;
};

// B4 to B7. B5 with no GPU reserves the probe's physical core and drives the remaining CPU workers.
UMA_BENCH_EXPORT Experiment
measure_experiment(Experiment_kind kind,
                   const Topology& topology,
                   Gpu* gpu,
                   const Experiment_options& options = {},
                   const Experiment_progress& progress = {});
}
