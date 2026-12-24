// Thin layer over Linux's perf_event_open(). What this machine does not have, or does not allow, has no value.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace uma_bench
{
// First line of a small file such as those of /sys; no value if it cannot be read.
std::optional<std::string>
read_line(const std::string& path);

std::optional<double>
read_number(const std::string& path);

// The sum over several PMUs of one system-wide event that the kernel describes in /sys/bus/event_source/devices.
class Pmu_event
{
    std::vector<int> fds;
    std::vector<double> scales;
    std::string status_;

  public:
    Pmu_event(const std::vector<std::string>& pmus, const std::string& event);
    ~Pmu_event();
    Pmu_event(const Pmu_event&) = delete;
    Pmu_event& operator=(const Pmu_event&) = delete;

    std::optional<double> read() const;                  // in the unit that the kernel gives
    const std::string& status() const { return status_; } // "ok", or why there is no value
};

// Cycles of the calling thread, whatever the type of the core it runs on.
class Thread_cycles
{
    std::vector<int> fds;

  public:
    Thread_cycles();
    ~Thread_cycles();
    Thread_cycles(const Thread_cycles&) = delete;
    Thread_cycles& operator=(const Thread_cycles&) = delete;

    std::optional<uint64_t> now() const;
};
}
