#include <atomic>
#include <cmath>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>

#include "benchmarks_common.hpp"
#include "clock.hpp"
#include "perf_events.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
struct Load
{
    std::string name;
    std::function<Run(size_t)> run;
    std::function<Run(double)> run_for;
    size_t short_run = 1; // passes that last about 50 ms
};

// Sets the length of an arithmetic pass to 'seconds', once the clocks have risen.
template<class Device, class Op>
void
calibrate(Device& device, const Op op, const double seconds)
{
    for (int i = 0; i < 4; i++)
    {
        const Run r = device.run_for(op, 0.1);
        std::vector<double> t;
        for (const auto& p : r.passes[0])
            t.push_back(p.seconds);
        device.set_compute_iterations((uint32_t)std::clamp((double)device.compute_iterations() * seconds / median(t),
                                                          1., 4e9));
    }
}

// Adds the bytes of each pass to the second during which they moved.
void
spread(const Run& run, std::vector<double>& per_second)
{
    size_t passes = 0;
    for (const auto& thread : run.passes)
        passes += thread.size();
    const double bytes = run.bytes / (double)passes;
    for (const auto& thread : run.passes)
        for (const auto& p : thread)
            for (size_t s = (size_t)p.start; s < per_second.size() && (double)s < p.start + p.seconds; s++)
            {
                const double from = std::max(p.start, (double)s), to = std::min(p.start + p.seconds, (double)s + 1.);
                per_second[s] += bytes * (to - from) / p.seconds;
            }
}

std::optional<double>
mean(const std::vector<double>& v)
{
    if (v.empty()) return std::nullopt;
    double sum = 0.;
    for (const double x : v)
        sum += x;
    return sum / (double)v.size();
}

// The CPU and the GPU copy memory together for a long time: do they slow down as the chip heats up?
std::vector<Settle::Second>
long_run(Cpu_load& cpu, const std::vector<int>& os_cpus, Gpu* const gpu, const size_t seconds)
{
    const Counters counters;
    const Gpu_sensors sensors(gpu ? gpu->info().render_node : "");
    auto cpu_run = std::async(std::launch::async, [&] { return cpu.run_for(Cpu_op::COPY, (double)seconds); });
    std::future<Run> gpu_run;
    if (gpu) gpu_run = std::async(std::launch::async, [&] { return gpu->run_for(Gpu_op::COPY, (double)seconds); });

    std::vector<Settle::Second> out(seconds);
    const double begin = now_s();
    Sample before = counters.read();
    for (size_t s = 0; s < seconds; s++)
    {
        std::vector<double> cpu_mhz, gpu_mhz;
        for (int k = 1; k <= 10; k++)
        {
            sleep_s(begin + (double)s + 0.1 * k - now_s());
            for (const int c : os_cpus)
                if (const auto khz =
                      read_number("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/scaling_cur_freq"))
                    cpu_mhz.push_back(*khz * 1e-3);
            if (const auto mhz = sensors.mhz()) gpu_mhz.push_back(*mhz);
            const auto why = sensors.throttling();
            if (why && *why != "none" && out[s].throttling.find(*why) == std::string::npos)
                out[s].throttling += (out[s].throttling.empty() ? "" : "; ") + *why;
        }
        const Sample now = counters.read(), d = now - before;
        before = now;
        out[s].time = (double)s;
        out[s].cpu_mhz = mean(cpu_mhz);
        out[s].gpu_mhz = mean(gpu_mhz);
        if (d.energy_package) out[s].package_watts = *d.energy_package / d.time;
    }
    std::vector<double> cpu_bytes(seconds), gpu_bytes(seconds);
    spread(cpu_run.get(), cpu_bytes);
    if (gpu) spread(gpu_run.get(), gpu_bytes);
    for (size_t s = 0; s < seconds; s++)
    {
        out[s].cpu_bytes_per_second = cpu_bytes[s];
        if (gpu) out[s].gpu_bytes_per_second = gpu_bytes[s];
    }
    return out;
}
}

std::optional<Background>
measure_background(const double seconds)
{
    const Counters counters;
    if (!counters.has_dram()) return std::nullopt;
    std::vector<double> rates;
    Sample before = counters.read();
    for (const double end = now_s() + seconds; rates.empty() || now_s() < end;)
    {
        sleep_s(0.05);
        const Sample now = counters.read(), d = now - before;
        before = now;
        if (!d.dram_read || !d.dram_write) return std::nullopt;
        rates.push_back((*d.dram_read + *d.dram_write) / d.time);
    }
    return Background{ median(rates), quantile(rates, 0.9) };
}

std::vector<Settle::Warm_up>
analyse_warm_up(const std::vector<Settle::Curve>& curves)
{
    constexpr double slice = 0.02; // seconds; single passes are too often disturbed by other programs
    constexpr size_t calm = 5;     // slices in a row
    std::vector<Settle::Warm_up> out;
    for (size_t c = 0; c < curves.size(); c++)
    {
        const std::string& load = curves[c].load;
        if (std::any_of(out.begin(), out.end(), [&](const auto& w) { return w.load == load; })) continue;
        std::map<size_t, std::vector<double>> slices; // all the repeats together
        std::vector<double> first, late;
        double end = 0.;
        for (const auto& x : curves)
            if (x.load == load && !x.passes.empty()) end = std::max(end, x.passes.back().start);
        for (const auto& x : curves)
        {
            if (x.load != load || x.passes.empty()) continue;
            first.push_back(x.passes.front().seconds);
            for (const auto& p : x.passes)
            {
                slices[(size_t)(p.start / slice)].push_back(p.seconds);
                if (p.start >= end * 2. / 3.) late.push_back(p.seconds);
            }
        }
        if (late.empty()) throw std::invalid_argument("analyse_warm_up: no pass for " + load);
        Settle::Warm_up w;
        w.load = load;
        w.steady_seconds = median(late);
        w.first_slowdown = median(first) / w.steady_seconds;
        w.band = 0.05;
        const auto off = [&](const std::vector<double>& t) { return std::fabs(median(t) / w.steady_seconds - 1.); };
        const size_t last = (size_t)(end / slice); // not complete: left out
        for (const auto& [i, t] : slices)
            if ((double)i * slice >= end * 2. / 3. && i < last) w.band = std::max(w.band, off(t));
        size_t in_a_row = 0;
        for (const auto& [i, t] : slices)
        {
            if (w.band > 0.15) break;
            in_a_row = off(t) <= w.band ? in_a_row + 1 : 0;
            if (in_a_row < calm) continue;
            w.settled_after = (double)(i + 1 - calm) * slice;
            break;
        }
        out.push_back(w);
    }
    return out;
}

Settle
measure_settling(const Topology& topology, Gpu* const gpu, const Settle_options& o, const Progress& progress)
{
    const auto say = [&](const std::string& text)
    {
        if (progress) progress(text);
    };
    struct Cores
    {
        std::string placement;
        std::vector<int> cpus;
        std::unique_ptr<Cpu_load> load;
    };
    say("setting the length of the arithmetic kernels");
    std::vector<Cores> cores;
    auto placements = placements_or_all(topology, o.placements);
    if (o.placements.empty() && topology.kinds().size() > 1) placements.push_back("all:0");
    for (const auto& text : placements)
    {
        const auto cpus = topology.place(Placement::parse(text));
        // a pass must stay short, even for two slow cores: hence only the caches that they can use
        const size_t bytes = std::max<size_t>(beyond_caches(topology, 16, cpus), 64u << 20);
        cores.push_back({ text, cpus, std::make_unique<Cpu_load>(cpus, bytes / cpus.size()) });
        calibrate(*cores.back().load, Cpu_op::COMPUTE, 1e-3);
    }
    if (gpu) calibrate(*gpu, Gpu_op::COMPUTE, 1e-3);

    std::vector<Load> loads;
    for (const auto& c : cores)
        for (const Cpu_op op : { Cpu_op::COPY, Cpu_op::COMPUTE })
            loads.push_back({ "cpu " + c.placement + " " + to_string(op),
                              [&cpu = *c.load, op](const size_t n) { return cpu.run(op, n); },
                              [&cpu = *c.load, op](const double s) { return cpu.run_for(op, s); } });
    if (gpu)
        for (const Gpu_op op : { Gpu_op::COPY, Gpu_op::COMPUTE })
            loads.push_back({ std::string("gpu ") + to_string(op),
                              [gpu, op](const size_t n) { return gpu->run(op, n); },
                              [gpu, op](const double s) { return gpu->run_for(op, s); } });

    if (!o.warm_up_repeats) throw std::invalid_argument("measure_settling: at least one warm-up is needed");
    Settle result;
    for (const auto& load : loads)
    {
        say("warm-up of " + load.name);
        for (size_t r = 0; r < o.warm_up_repeats; r++)
        {
            sleep_s(o.idle);
            Settle::Curve c;
            c.load = load.name;
            c.repeat = r;
            c.passes = load.run_for(o.warm_up).passes[0];
            result.curves.push_back(std::move(c));
        }
    }
    result.warm_ups = analyse_warm_up(result.curves);
    for (size_t i = 0; i < loads.size(); i++)
        loads[i].short_run = std::max<size_t>(1, (size_t)std::lround(0.05 / result.warm_ups[i].steady_seconds));
    for (const auto& load : loads)
    {
        say("sleeping between two runs of " + load.name);
        double reference = 0.;
        for (const double gap : o.gaps)
        {
            load.run_for(0.3); // the same start for each gap
            std::vector<double> t;
            // short passes need many more repeats: 20 ms of measure would only show one mood of the clocks
            for (const double begin = now_s(); t.size() < o.gap_repeats || now_s() < begin + o.gap_seconds;)
            {
                sleep_s(gap);
                t.push_back(load.run(1).seconds);
            }
            const double seconds = median(t);
            if (reference == 0.) reference = seconds;
            result.gaps.push_back({ load.name, gap, seconds, seconds / reference });
        }
    }
    if (o.same_pairs)
        for (const auto& load : loads)
        {
            say("comparing " + load.name + " with itself");
            load.run_for(0.5);
            std::vector<double> a, b;
            for (size_t i = 0; i < o.same_pairs; i++)
                for (int turn = 0; turn < 2; turn++) // A B, B A, A B...
                    ((i + (size_t)turn) % 2 ? b : a).push_back(load.run(load.short_run).seconds);
            result.same.push_back({ load.name, o.same_pairs, compare(a, b) });
        }
    say("bandwidth of each side alone");
    for (const auto& c : cores)
    {
        c.load->run_for(Cpu_op::COPY, 0.5);
        result.bandwidths.push_back({ "cpu " + c.placement, c.load->run_for(Cpu_op::COPY, 1.).bytes_per_second(), {} });
    }
    if (gpu)
    {
        gpu->run_for(Gpu_op::COPY, 0.5);
        result.bandwidths.push_back({ "gpu", gpu->run_for(Gpu_op::COPY, 1.).bytes_per_second(), {} });
    }
    if (o.drift >= 1.)
    {
        say("full load for " + std::to_string(std::lround(o.drift)) + " s");
        result.drift = long_run(*cores.back().load, cores.back().cpus, gpu, (size_t)std::lround(o.drift));
        if (gpu)
        {
            std::vector<double> cpu_rates, gpu_rates;
            for (const auto& second : result.drift)
            {
                cpu_rates.push_back(second.cpu_bytes_per_second);
                gpu_rates.push_back(*second.gpu_bytes_per_second);
            }
            result.bandwidths[cores.size() - 1].together = mean(cpu_rates);
            result.bandwidths.back().together = mean(gpu_rates);
        }
    }
    return result;
}

void
Settle::save(const std::string& dir) const
{
    Csv c(dir + "/settle_curves.csv", { "load", "repeat", "start_s", "seconds", "slowdown" });
    for (const auto& x : curves)
        for (const auto& w : warm_ups)
            for (size_t i = 0; w.load == x.load && i < x.passes.size(); i++)
                c.row(x.load, x.repeat, x.passes[i].start, x.passes[i].seconds, x.passes[i].seconds / w.steady_seconds);
    Csv u(dir + "/settle_warm_up.csv", { "load", "steady_s", "first_slowdown", "band", "settled_after_s" });
    for (const auto& x : warm_ups)
        u.row(x.load, x.steady_seconds, x.first_slowdown, x.band, x.settled_after);
    Csv g(dir + "/settle_gaps.csv", { "load", "gap_s", "seconds", "slowdown" });
    for (const auto& x : gaps)
        g.row(x.load, x.gap, x.seconds, x.slowdown);
    Csv d(dir + "/settle_drift.csv", { "time_s", "cpu_bytes_per_s", "gpu_bytes_per_s", "cpu_mhz", "gpu_mhz",
                                       "package_watts", "gpu_throttling" });
    for (const auto& x : drift)
        d.row(x.time, x.cpu_bytes_per_second, x.gpu_bytes_per_second, x.cpu_mhz, x.gpu_mhz, x.package_watts,
              x.throttling);
    Csv b(dir + "/settle_bandwidth.csv", { "device", "alone_bytes_per_s", "together_bytes_per_s" });
    for (const auto& x : bandwidths)
        b.row(x.device, x.alone, x.together);
    Csv s(dir + "/settle_same.csv", { "load", "pairs", "difference", "low", "high" });
    for (const auto& x : same)
        s.row(x.load, x.pairs, x.difference.relative, x.difference.low, x.difference.high);
}
}
