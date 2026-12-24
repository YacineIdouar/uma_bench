#include "uma_bench/counters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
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

struct Dram_events
{
    std::vector<std::string> pmus;
    std::string read = "data_read", write = "data_write";
    double bytes = 1024. * 1024.;
};

Dram_events
dram_events()
{
    Dram_events result;
    if (const char* config = std::getenv("UMA_BENCH_DRAM_EVENTS"))
    {
        // Opt-in aliases exposed by a different kernel PMU. B1 tests the configured units.
        std::istringstream input(config);
        std::string devices, extra;
        if (!(input >> devices >> result.read >> result.write >> result.bytes) || (input >> extra) ||
            !(result.bytes > 0.) || !std::isfinite(result.bytes) || result.read == result.write ||
            devices.back() == ',' || std::string(config).find('/') != std::string::npos ||
            std::string(config).find("..") != std::string::npos)
            throw std::invalid_argument(
              "UMA_BENCH_DRAM_EVENTS expects 'pmu[,pmu] read_event write_event bytes_per_scaled_unit'");
        std::istringstream list(devices);
        for (std::string name; std::getline(list, name, ',');)
        {
            if (name.empty() || std::count(result.pmus.begin(), result.pmus.end(), name))
                throw std::invalid_argument("empty or duplicate memory controller");
            result.pmus.push_back(name);
        }
        return result;
    }
    std::error_code error;
    const std::string prefix = "uncore_imc_free_running_";
    for (const auto& entry : std::filesystem::directory_iterator("/sys/bus/event_source/devices", error))
    {
        const auto name = entry.path().filename().string();
        if (name.rfind(prefix, 0) == 0 && name.size() > prefix.size() &&
            name.find_first_not_of("0123456789", prefix.size()) == std::string::npos)
            result.pmus.push_back(name);
    }
    return result;
}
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
    Dram_events events = dram_events();
    Pmu_event read{ events.pmus, events.read };
    Pmu_event write{ events.pmus, events.write };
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
    s.dram_read = times(impl->read.read(), impl->events.bytes);
    s.dram_write = times(impl->write.read(), impl->events.bytes);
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
