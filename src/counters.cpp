#include "uma_bench/counters.hpp"

#include <unistd.h>

#include "clock.hpp"
#include "perf_events.hpp"

namespace uma_bench
{
namespace
{
std::optional<double>
minus(const std::optional<double>& a, const std::optional<double>& b)
{
    if (!a || !b) return std::nullopt;
    return *a - *b;
}

std::optional<double>
times(const std::optional<double>& a, const double k)
{
    if (!a) return std::nullopt;
    return *a * k;
}

// The memory controllers of Intel's laptop and desktop chips.
const std::vector<std::string> intel_imc = { "uncore_imc_free_running_0", "uncore_imc_free_running_1" };
constexpr double mebi = 1024. * 1024.;
}

Sample
operator-(const Sample& a, const Sample& b)
{
    Sample d;
    d.time = a.time - b.time;
    d.dram_read = minus(a.dram_read, b.dram_read);
    d.dram_write = minus(a.dram_write, b.dram_write);
    d.energy_package = minus(a.energy_package, b.energy_package);
    d.energy_cores = minus(a.energy_cores, b.energy_cores);
    d.energy_gpu = minus(a.energy_gpu, b.energy_gpu);
    return d;
}

struct Counters::Impl
{
    Pmu_event read{ intel_imc, "data_read" };
    Pmu_event write{ intel_imc, "data_write" };
    Pmu_event package{ { "power" }, "energy-pkg" };
    Pmu_event cores{ { "power" }, "energy-cores" };
    Pmu_event gpu{ { "power" }, "energy-gpu" };
};

Counters::Counters()
  : impl(new Impl)
{
}

Counters::~Counters() = default;

Sample
Counters::read() const
{
    Sample s;
    s.time = now_s();
    s.dram_read = times(impl->read.read(), mebi);
    s.dram_write = times(impl->write.read(), mebi);
    s.energy_package = impl->package.read();
    s.energy_cores = impl->cores.read();
    s.energy_gpu = impl->gpu.read();
    return s;
}

bool
Counters::has_dram() const
{
    return impl->read.status() == "ok" && impl->write.status() == "ok";
}

std::vector<Counter_status>
Counters::status() const
{
    return { { "dram_read", impl->read.status() },
             { "dram_write", impl->write.status() },
             { "energy_package", impl->package.status() },
             { "energy_cores", impl->cores.status() },
             { "energy_gpu", impl->gpu.status() },
             { "thread_cycles", Thread_cycles().now() ? "ok" : "cannot be opened" } };
}

Gpu_sensors::Gpu_sensors(const std::string& render_node)
{
    if (render_node.empty() || render_node.find('/') != std::string::npos) return;
    const std::string device = "/sys/class/drm/" + render_node + "/device/";
    const std::string xe = device + "tile0/gt0/freq0/";
    if (access((xe + "act_freq").c_str(), R_OK) == 0)
    {
        act = xe + "act_freq";
        min = xe + "min_freq";
        max = xe + "max_freq";
        reasons = xe + "throttle/reasons";
        return;
    }
    for (int card = 0; card < 16; card++) // i915 has them on the card, not on the render node
    {
        const std::string i915 = device + "drm/card" + std::to_string(card) + "/";
        if (access((i915 + "gt_act_freq_mhz").c_str(), R_OK) != 0) continue;
        act = i915 + "gt_act_freq_mhz";
        min = i915 + "gt_min_freq_mhz";
        max = i915 + "gt_max_freq_mhz";
        return;
    }
}

std::optional<double>
Gpu_sensors::mhz() const
{
    return read_number(act);
}

std::optional<double>
Gpu_sensors::min_mhz() const
{
    return read_number(min);
}

std::optional<double>
Gpu_sensors::max_mhz() const
{
    return read_number(max);
}

std::optional<std::string>
Gpu_sensors::throttling() const
{
    return read_line(reasons);
}
}
