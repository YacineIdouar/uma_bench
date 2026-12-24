#include "uma_bench/machine.hpp"
#include "revision.hpp"
#include "build_flags.hpp"
#include <cstdlib>

#include <cctype>
#include <cmath>
#include <ctime>
#include <fstream>
#include <map>

#include <sys/utsname.h>
#include <unistd.h>

#include "perf_events.hpp"
#include "uma_bench/counters.hpp"

namespace uma_bench
{
namespace
{
// systemd copies the firmware's list of memory modules here, readable without root.
std::vector<Memory_module>
memory_modules()
{
    std::ifstream f("/run/udev/data/+dmi:id");
    std::map<int, std::map<std::string, std::string>> raw;
    const std::string prefix = "E:MEMORY_DEVICE_";
    for (std::string line; std::getline(f, line);) // "E:MEMORY_DEVICE_0_TYPE=DDR5"
    {
        if (line.rfind(prefix, 0) != 0) continue;
        const auto key = line.find('_', prefix.size()), eq = line.find('=');
        if (key == std::string::npos || eq == std::string::npos || eq < key) continue;
        raw[std::atoi(line.c_str() + prefix.size())][line.substr(key + 1, eq - key - 1)] = line.substr(eq + 1);
    }
    std::vector<Memory_module> v;
    for (auto& [slot, fields] : raw)
    {
        Memory_module m;
        m.type = fields["TYPE"];
        m.bytes = std::strtoull(fields["SIZE"].c_str(), nullptr, 10);
        m.width_bits = (unsigned)std::atoi(fields["DATA_WIDTH"].c_str());
        m.mega_transfers = std::atof(fields["CONFIGURED_SPEED_MTS"].c_str());
        if (m.bytes) v.push_back(m); // an empty slot has no size
    }
    return v;
}

std::string
folder_name(const std::string& model)
{
    std::string text = model;
    for (const char* noise : { "(R)", "(TM)", " Processor", " CPU" })
        for (size_t at; (at = text.find(noise)) != std::string::npos;)
            text.erase(at, std::string(noise).size());
    text = text.substr(0, text.find('@'));
    std::string out;
    for (const char c : text)
        if (std::isalnum((unsigned char)c))
            out += (char)std::tolower((unsigned char)c);
        else if (!out.empty() && out.back() != '-')
            out += '-';
    while (!out.empty() && out.back() == '-')
        out.pop_back();
    return out.empty() ? "unknown" : out;
}
}

std::optional<double>
Machine::dram_peak() const
{
    double sum = 0.;
    for (const auto& m : modules)
    {
        if (!m.width_bits || m.mega_transfers <= 0.) return std::nullopt;
        sum += m.width_bits / 8. * m.mega_transfers * 1e6;
    }
    if (sum <= 0.) return std::nullopt;
    return sum;
}

Machine
Machine::detect(const Topology& topology)
{
    Machine m;
    m.cpu_model = topology.cpu_model();
    if (m.cpu_model.empty()) // Arm boards: their name is in the device tree
        if (const auto model = read_line("/proc/device-tree/model")) m.cpu_model = model->substr(0, model->find('\0'));
    m.name = folder_name(m.cpu_model);
    utsname u{};
    if (uname(&u) == 0)
    {
        m.kernel = std::string(u.sysname) + " " + u.release;
        m.architecture = u.machine;
    }
    m.memory_bytes = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    m.modules = memory_modules();
    return m;
}

Settings
current_settings(const Topology& topology, const std::string& render_node)
{
    Settings s{{"uma_bench", UMA_BENCH_VERSION}, {"revision", UMA_BENCH_REVISION}, {"compiler", __VERSION__},
               {"cxx_flags", UMA_BENCH_BUILD_FLAGS}, {"cpu_model", topology.cpu_model()}};
    const char* events=std::getenv("UMA_BENCH_DRAM_EVENTS");
    s.emplace_back("dram_events", events ? events : "auto: uncore_imc_free_running_* data_read data_write 1048576");
    char date[64] = "";
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    if (localtime_r(&now, &local)) std::strftime(date, sizeof(date), "%Y-%m-%dT%H:%M:%S%z", &local);
    s.emplace_back("date", date);
    const auto file = [&](const std::string& name, const std::string& path)
    {
        if (const auto v = read_line(path)) s.emplace_back(name, *v);
    };
    file("load_average", "/proc/loadavg");
    file("power_plugged_in", "/sys/class/power_supply/AC/online");
    file("platform_profile", "/sys/firmware/acpi/platform_profile");
    for (const std::string zone : { "intel-rapl", "intel-rapl-mmio" }) // the lower of the two applies
        for (const std::string limit : { "0", "1" })
        {
            const std::string base = "/sys/class/powercap/" + zone + ":0/constraint_" + limit;
            file(zone + "_limit_" + limit + "_uw", base + "_power_limit_uw");
            file(zone + "_window_" + limit + "_us", base + "_time_window_us");
        }
    file("intel_no_turbo", "/sys/devices/system/cpu/intel_pstate/no_turbo");
    file("amd_boost", "/sys/devices/system/cpu/cpufreq/boost");
    for (const auto& k : topology.kinds())
    {
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(k.cpus.front()) + "/cpufreq/";
        file("cpu_" + k.name + "_governor", dir + "scaling_governor");
        file("cpu_" + k.name + "_energy_preference", dir + "energy_performance_preference");
        file("cpu_" + k.name + "_min_khz", dir + "scaling_min_freq");
        file("cpu_" + k.name + "_max_khz", dir + "scaling_max_freq");
    }
    const std::string uncore = "/sys/devices/system/cpu/intel_uncore_frequency/package_00_die_00/";
    file("uncore_min_khz", uncore + "min_freq_khz");
    file("uncore_max_khz", uncore + "max_freq_khz");
    const Gpu_sensors gpu(render_node);
    if (const auto v = gpu.min_mhz()) s.emplace_back("gpu_min_mhz", std::to_string(std::lround(*v)));
    if (const auto v = gpu.max_mhz()) s.emplace_back("gpu_max_mhz", std::to_string(std::lround(*v)));
    file("huge_pages", "/sys/kernel/mm/transparent_hugepage/enabled");
    file("perf_event_paranoid", "/proc/sys/kernel/perf_event_paranoid");
    return s;
}
}
