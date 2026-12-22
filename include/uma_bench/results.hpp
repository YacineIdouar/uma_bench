// Statistics and result files, common to all the benchmarks.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "uma_bench/counters.hpp"
#include "uma_bench/export.hpp"
#include "uma_bench/gpu.hpp"
#include "uma_bench/machine.hpp"
#include "uma_bench/topology.hpp"

namespace uma_bench
{
// 'q' between 0 and 1, linear between two values. Throws if 'values' is empty.
UMA_BENCH_EXPORT double
quantile(std::vector<double> values, double q);

UMA_BENCH_EXPORT double
median(std::vector<double> values);

// median(b) / median(a) - 1, with its 95% interval (bootstrap; always the same draw, so the same result).
struct Difference
{
    double relative = 0.;
    double low = 0.;
    double high = 0.;
};

UMA_BENCH_EXPORT Difference
compare(const std::vector<double>& a, const std::vector<double>& b);

// A CSV file. An optional without a value gives an empty cell.
class UMA_BENCH_EXPORT Csv
{
  public:
    Csv(const std::string& path, const std::vector<std::string>& header);
    ~Csv();
    Csv(const Csv&) = delete;
    Csv& operator=(const Csv&) = delete;

    template<typename... T>
    void row(const T&... values)
    {
        write({ cell(values)... });
    }
    void write(const std::vector<std::string>& cells); // throws if their number is not the one of the header

  private:
    static std::string cell(const std::string& v) { return v; }
    static std::string cell(const char* v) { return v; }
    static std::string cell(double v);
    static std::string cell(size_t v) { return std::to_string(v); }
    static std::string cell(int v) { return std::to_string(v); }
    static std::string cell(const std::optional<double>& v) { return v ? cell(*v) : std::string(); }

    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Everything that B0 knows without measuring: DIR/machine.json and DIR/topology.xml. Creates the folder.
UMA_BENCH_EXPORT void
save_inventory(const std::string& dir,
               const Machine& machine,
               const Topology& topology,
               const std::vector<Gpu_info>& gpus,
               const std::vector<Counter_status>& counters,
               const Settings& settings);

// The settings of one run, in DIR/<name>.json. Creates the folder.
UMA_BENCH_EXPORT void
save_settings(const std::string& dir, const std::string& name, const Settings& settings);
}
