#include "perf_events.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace uma_bench
{
namespace
{
const std::string devices = "/sys/bus/event_source/devices/";

int
open_event(perf_event_attr& attr, const int pid, const int cpu)
{
    attr.size = sizeof(attr);
    return (int)syscall(SYS_perf_event_open, &attr, pid, cpu, -1, PERF_FLAG_FD_CLOEXEC);
}

// Puts 'value' in the bits that a PMU gives to a field, e.g. "config:0-7,21". Only 'config' is supported.
bool
set_field(const std::string& format, const uint64_t value, uint64_t& config)
{
    if (format.rfind("config:", 0) != 0) return false;
    std::stringstream ss(format.substr(7));
    int used = 0;
    for (std::string range; std::getline(ss, range, ',');)
    {
        const auto dash = range.find('-');
        const int first = std::atoi(range.c_str());
        const int last = dash == std::string::npos ? first : std::atoi(range.c_str() + dash + 1);
        for (int bit = first; bit <= last && used < 64; bit++, used++)
            config |= ((value >> used) & 1u) << bit;
    }
    return true;
}
}

std::optional<std::string>
read_line(const std::string& path)
{
    std::ifstream f(path);
    std::string s;
    if (!std::getline(f, s)) return std::nullopt;
    return s;
}

std::optional<double>
read_number(const std::string& path)
{
    const auto s = read_line(path);
    if (!s) return std::nullopt;
    char* end = nullptr;
    const double v = std::strtod(s->c_str(), &end);
    if (end == s->c_str()) return std::nullopt;
    return v;
}

Pmu_event::Pmu_event(const std::vector<std::string>& pmus, const std::string& event)
  : status_("this machine has no such counter")
{
    for (const auto& pmu : pmus)
    {
        const std::string dir = devices + pmu;
        const auto type = read_number(dir + "/type");
        const auto description = read_line(dir + "/events/" + event);
        if (!type || !description)
        {
            status_ = "missing " + pmu + "/" + event;
            break;
        }
        perf_event_attr attr{};
        attr.type = (uint32_t)*type;
        uint64_t config = 0;
        bool known = true;
        std::stringstream ss(*description); // e.g. "event=0xff,umask=0x20"
        for (std::string term; std::getline(ss, term, ',');)
        {
            const auto eq = term.find('=');
            const uint64_t value = eq == std::string::npos ? 1 : std::strtoull(term.c_str() + eq + 1, nullptr, 0);
            const auto format = read_line(dir + "/format/" + term.substr(0, eq));
            known = known && format && set_field(*format, value, config);
        }
        if (!known)
        {
            status_ = "unknown event description: " + *description;
            break;
        }
        attr.config = config;
        const auto cpu = read_number(dir + "/cpumask"); // the CPU in charge of reading it
        const int fd = open_event(attr, -1, cpu ? (int)*cpu : 0);
        if (fd < 0)
        {
            status_ = errno == EACCES || errno == EPERM
                        ? "not allowed: see /proc/sys/kernel/perf_event_paranoid"
                        : std::string("cannot be opened: ") + std::strerror(errno);
            break;
        }
        fds.push_back(fd);
        scales.push_back(read_number(dir + "/events/" + event + ".scale").value_or(1.));
    }
    // Never use a partial sum across controllers.
    if (fds.size() != pmus.size())
    {
        for (const int fd : fds) close(fd);
        fds.clear();
    }
    if (!fds.empty()) status_ = "ok";
}

Pmu_event::~Pmu_event()
{
    for (const int fd : fds)
        close(fd);
}

std::optional<double>
Pmu_event::read() const
{
    if (fds.empty()) return std::nullopt;
    double sum = 0.;
    for (size_t i = 0; i < fds.size(); i++)
    {
        uint64_t v = 0;
        if (::read(fds[i], &v, sizeof(v)) != (ssize_t)sizeof(v)) return std::nullopt;
        sum += (double)v * scales[i];
    }
    return sum;
}

Thread_cycles::Thread_cycles()
{
    std::vector<uint64_t> types; // hybrid Intel CPUs have one PMU per type of core
    for (const char* pmu : { "cpu_core", "cpu_atom" })
        if (const auto t = read_number(devices + pmu + "/type")) types.push_back((uint64_t)*t);
    if (types.empty()) types.push_back(0);
    for (const uint64_t type : types)
    {
        perf_event_attr attr{};
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = PERF_COUNT_HW_CPU_CYCLES | (type << 32);
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        const int fd = open_event(attr, 0, -1);
        if (fd >= 0) fds.push_back(fd);
    }
}

Thread_cycles::~Thread_cycles()
{
    for (const int fd : fds)
        close(fd);
}

std::optional<uint64_t>
Thread_cycles::now() const
{
    if (fds.empty()) return std::nullopt;
    uint64_t sum = 0;
    for (const int fd : fds)
    {
        uint64_t v = 0;
        if (::read(fd, &v, sizeof(v)) != (ssize_t)sizeof(v)) return std::nullopt;
        sum += v;
    }
    return sum;
}
}
