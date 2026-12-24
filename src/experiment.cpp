#include "uma_bench/experiment.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <stdexcept>

#include "benchmarks_common.hpp"
#include "clock.hpp"

namespace uma_bench
{
Trial
run_trial(const Workload& cpu, const Workload& gpu, const Trial_options& o)
{
    if (!(o.seconds > 0.) || !(o.warm_up >= 0.) || !std::isfinite(o.seconds + o.warm_up) ||
        (o.cpu_probe_reads && o.gpu_probe_reads) || (o.cpu_probe_reads && !cpu) || (o.gpu_probe_reads && !gpu))
        throw std::invalid_argument("run_trial: invalid interval or probe");

    const Counters counters;
    const Gpu_sensors sensors(o.render_node);
    // A small dispatch guard is needed even when no thermal warm-up was requested.
    const double lead = std::max(o.warm_up, 0.005);
    const double duration = lead + o.seconds + 0.02;
    std::future<Run> a, b;
    std::promise<void> start;
    const auto gate = start.get_future().share();
    const auto launch = [&](Workload load)
    {
        return std::async(std::launch::async,
                          [gate, load, duration]
                          {
                              gate.get();
                              return load(duration);
                          });
    };
    if (cpu) a = launch(cpu);
    if (gpu) b = launch(gpu);
    start.set_value();
    sleep_s(lead);
    const auto before = counters.read();
    Trial trial;
    sleep_s(before.time + o.seconds / 2. - now_s());
    trial.gpu_mhz = sensors.mhz();
    trial.throttling = sensors.throttling().value_or("");
    sleep_s(before.time + o.seconds - now_s());
    const auto after = counters.read();
    const auto delta = after - before;
    if (!(delta.time > 0.)) throw std::runtime_error("run_trial: interval below clock resolution");
    trial.seconds = delta.time;
    if (delta.energy_package) trial.watts = *delta.energy_package / delta.time;
    if (delta.dram_read) trial.dram_read = *delta.dram_read / delta.time;
    if (delta.dram_write) trial.dram_write = *delta.dram_write / delta.time;
    double left = before.time, right = after.time;
    const auto collect = [&](const Run& run, size_t reads, std::optional<double>& rate, std::optional<double>& passes)
    {
        if (run.passes.empty() || !std::isfinite(run.host_start) || !(run.seconds > 0.) ||
            !std::isfinite(run.seconds) || !(run.uncertainty >= 0.))
            throw std::runtime_error("run_trial: workload returned no usable timeline");
        trial.uncertainty += run.uncertainty;
        left = std::max(left, run.host_start + run.uncertainty);
        right = std::min(right, run.host_start + run.seconds - run.uncertainty);
        double count = 0.;
        size_t total = 0;
        for (const auto& thread : run.passes)
        {
            if (thread.empty()) throw std::runtime_error("run_trial: worker returned no passes");
            left = std::max(left, run.host_start + thread.front().start + run.uncertainty);
            for (const auto& p : thread)
            {
                const double from = run.host_start + p.start, to = from + p.seconds;
                const double overlap = std::min(to, after.time) - std::max(from, before.time);
                if (overlap > 0.) count += overlap / p.seconds;
                if (reads && from - run.uncertainty >= before.time && to + run.uncertainty <= after.time)
                    trial.latency_ns.push_back(p.seconds * 1e9 / reads);
                ++total;
            }
        }
        passes = count / delta.time;
        if (run.bytes > 0.) rate = *passes * run.bytes / total;
    };
    double origin = 0.;
    if (cpu)
    {
        const Run r = a.get();
        origin = r.host_start;
        trial.cpu_mhz = r.mhz;
        collect(r, o.cpu_probe_reads, trial.cpu_rate, trial.cpu_passes);
    }
    if (gpu)
    {
        const Run r = b.get();
        if (cpu) trial.skew = r.host_start - origin;
        collect(r, o.gpu_probe_reads, trial.gpu_rate, trial.gpu_passes);
    }
    trial.overlap = std::max(0., right - left);
    return trial;
}
}
