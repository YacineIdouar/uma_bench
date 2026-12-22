// Counters of the whole machine: DRAM traffic, energy, GPU clock. No root needed, but Linux must allow them
// (kernel.perf_event_paranoid <= 0). What cannot be read has no value: never a zero that looks like a measurement.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "uma_bench/export.hpp"

namespace uma_bench
{
struct Sample
{
    double time = 0.;                     // seconds, any origin
    std::optional<double> dram_read;      // bytes, all agents together: CPU, GPU, display...
    std::optional<double> dram_write;     // bytes
    std::optional<double> energy_package; // joules
    std::optional<double> energy_cores;
    std::optional<double> energy_gpu;
};

// What happened between two samples; a field that one of them lacks has no value.
UMA_BENCH_EXPORT Sample
operator-(const Sample& later, const Sample& earlier);

struct Counter_status
{
    std::string name;
    std::string status; // "ok", or why it cannot be read
};

class UMA_BENCH_EXPORT Counters
{
  public:
    Counters(); // opens what this machine has
    ~Counters();
    Counters(const Counters&) = delete;
    Counters& operator=(const Counters&) = delete;

    Sample read() const;
    bool has_dram() const;
    std::vector<Counter_status> status() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Clock and throttling of a GPU, from the files of its Linux driver (Intel xe and i915 for now).
class UMA_BENCH_EXPORT Gpu_sensors
{
  public:
    explicit Gpu_sensors(const std::string& render_node); // e.g. "renderD128"

    std::optional<double> mhz() const; // 0 when the GPU sleeps
    std::optional<double> min_mhz() const;
    std::optional<double> max_mhz() const;
    std::optional<std::string> throttling() const; // "none", or the reasons

  private:
    std::string act, min, max, reasons;
};
}
