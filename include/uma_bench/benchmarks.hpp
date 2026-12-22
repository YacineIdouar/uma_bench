// The benchmarks. Each one returns its results; save() writes them as CSV files in a folder that exists. Nothing is
// printed: 'Progress', if given, is called with one line of text from time to time.
//
// They measure the DRAM, which everything on the machine shares: run them one at a time.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "uma_bench/cpu_load.hpp"
#include "uma_bench/export.hpp"
#include "uma_bench/gpu.hpp"
#include "uma_bench/results.hpp"
#include "uma_bench/topology.hpp"

namespace uma_bench
{
using Progress = std::function<void(const std::string&)>;

// ------------------------------------------------------------------------------------- is the machine quiet enough?
// DRAM traffic of the other programs, in bytes/s. A video in a browser is enough to spoil the measures.
struct Background
{
    double median = 0.;
    double high = 0.; // 90% of the time below

    // Above 3 GB/s, or bursts of more than 2 GB/s.
    bool noisy() const { return high > 3e9 || high - median > 2e9; }
};

// Listens for 'seconds' without doing anything. No value if the traffic cannot be counted.
UMA_BENCH_EXPORT std::optional<Background>
measure_background(double seconds = 2.);

// ------------------------------------------------------------------------------------- B0: are neighbours really close?
struct Neighbour_pair
{
    int cpu_a = 0, cpu_b = 0; // Linux numbers
    double ns = 0.;           // for a cache line to go from one to the other
};

// The pairs with the same types of cores at the same distance.
struct Neighbour_group
{
    std::string kinds; // e.g. "P-E"
    Distance distance = Distance::MEMORY;
    size_t pairs = 0;
    double min_ns = 0., median_ns = 0., max_ns = 0.;
};

struct Neighbours
{
    std::vector<Neighbour_pair> pairs;
    std::vector<Neighbour_group> groups;
    // Where a CPU that hwloc puts nearer is not faster to reach. It does not prove hwloc wrong: some chips do pass a
    // line faster between two clusters than inside one.
    std::vector<std::string> surprises;

    UMA_BENCH_EXPORT void save(const std::string& dir) const; // neighbours.csv
};

// Two CPUs pass a cache line back and forth, for each pair of CPUs.
UMA_BENCH_EXPORT Neighbours
measure_neighbours(const Topology& topology, const Progress& progress = {});

// The analysis alone, on given latencies.
UMA_BENCH_EXPORT Neighbours
analyse_neighbours(const Topology& topology, std::vector<Neighbour_pair> pairs);

// ------------------------------------------------------------------------------- B1: do the DRAM counters tell the truth?
struct Counter_check_options
{
    std::vector<std::string> placements; // see Placement; empty: all the cores of each type, one type at a time
    double bytes = 4e9; // touched by each run
    size_t repeats = 9; // the median hides the bursts of traffic from other programs
};

struct Counter_check
{
    struct Row // one kernel on one device
    {
        std::string device; // "cpu P:0" or "gpu"
        std::string op;
        double bytes = 0.;            // touched by the kernel
        double seconds = 0.;          // median
        Traffic expected;             // bytes, from the kernel's code; see expected_traffic()
        Traffic counted;              // bytes, median, traffic of the idle machine removed
        double idle_per_second = 0.;  // that traffic
        // counted / expected - 1, median and extremes. On read + write, except for the normal CPU writes: there only on
        // the writes, because the CPU may skip a part of the reads.
        double min_error = 0., error = 0., max_error = 0.;
        // Normal CPU writes: part of the written lines that the CPU did read first, 1 for all of them.
        std::optional<double> lines_read_first;
    };
    std::vector<Row> rows;

    UMA_BENCH_EXPORT void save(const std::string& dir) const; // counters.csv
};

// Compares the counters with loads whose traffic is known. 'gpu' may be null. Throws if there is no DRAM counter.
UMA_BENCH_EXPORT Counter_check
check_counters(const Topology& topology, Gpu* gpu, const Counter_check_options& options = {},
               const Progress& progress = {});

// ------------------------------------------------------------------------- B2: how long before the clocks are steady?
struct Settle_options
{
    // The CPU threads, see Placement; empty: all the cores of each type, one type at a time, then all the cores of the
    // machine. The long run uses the last one.
    std::vector<std::string> placements;
    double idle = 0.5;                                      // seconds of sleep before each warm-up
    double warm_up = 0.6;                                   // seconds of load whose first passes are studied
    size_t warm_up_repeats = 6;
    std::vector<double> gaps = { 0., 1e-4, 1e-3, 1e-2, 1e-1 }; // seconds of sleep between two short loads
    size_t gap_repeats = 15;                                // for each gap, at least
    double gap_seconds = 0.3;                               // for each gap, at least
    double drift = 30.;                                     // seconds of full load, CPU and GPU together
    size_t same_pairs = 15;                                 // of the test that compares a load with itself
};

struct Settle
{
    struct Curve // the passes of a load that starts on an idle machine
    {
        std::string load; // device and kernel: "gpu copy", "cpu P:0 compute"...
        size_t repeat = 0;
        std::vector<Pass> passes;
    };
    struct Warm_up // what the curves of one load say together
    {
        std::string load;
        double steady_seconds = 0.; // duration of a pass at the end
        double first_slowdown = 0.; // first pass / steady one
        double band = 0.;           // what counts as steady: 5%, or more if the end of the curves itself moves more
        // Seconds before the passes stay within the band for 100 ms. No value if they never do, or if the curves are too
        // noisy to tell (band above 15%).
        std::optional<double> settled_after;
    };
    struct Gap // cost of letting the machine sleep between two loads
    {
        std::string load;
        double gap = 0.;     // seconds
        double seconds = 0.; // median duration of a pass after such a gap
        double slowdown = 0.; // relative to the shortest gap
    };
    struct Second // of the long run
    {
        double time = 0.;
        double cpu_bytes_per_second = 0.;
        std::optional<double> gpu_bytes_per_second, cpu_mhz, gpu_mhz, package_watts;
        std::string throttling;
    };
    struct Same // the same load under two names, taken in turn: any difference comes from the method
    {
        std::string load;
        size_t pairs = 0;
        Difference difference;
    };
    std::vector<Curve> curves;
    std::vector<Warm_up> warm_ups;
    std::vector<Gap> gaps;
    std::vector<Second> drift;
    std::vector<Same> same;

    // settle_curves.csv, settle_warm_up.csv, settle_gaps.csv, settle_drift.csv, settle_same.csv
    UMA_BENCH_EXPORT void save(const std::string& dir) const;
};

// The analysis alone. One result per load, in the order of the curves.
UMA_BENCH_EXPORT std::vector<Settle::Warm_up>
analyse_warm_up(const std::vector<Settle::Curve>& curves);

// 'gpu' may be null.
UMA_BENCH_EXPORT Settle
measure_settling(const Topology& topology, Gpu* gpu, const Settle_options& options = {},
                 const Progress& progress = {});

// --------------------------------------------------------------- B3: how fast can each side read, write and copy memory?
struct Bandwidth_options
{
    // The CPU threads, see Placement; empty: all the cores of each type, one type at a time, then all the cores of the
    // machine. Only the last one also runs together with the GPU.
    std::vector<std::string> placements;
    double seconds = 0.5; // of each measure, after 0.3 s of warm-up
    size_t rounds = 3;    // all the measures, this many times; the median is kept, so that a burst of another program
                          // does not count
};

struct Bandwidth // in bytes that the program reads and writes, per second. The DRAM may move more.
{
    struct Alone
    {
        std::string device; // "cpu P:0", "cpu all:0", "gpu"
        std::string op;     // "read", "write", "copy"
        double bytes_per_second = 0.;
    };
    struct Together // the CPU and the GPU at the same time
    {
        std::string device; // of the CPU side
        std::string cpu_op, gpu_op;
        double cpu_bytes_per_second = 0., gpu_bytes_per_second = 0.;
    };
    std::vector<Alone> alone;
    std::vector<Together> together; // both read, both write, one reads and the other writes, both copy

    UMA_BENCH_EXPORT void save(const std::string& dir) const; // bandwidth_alone.csv, bandwidth_together.csv
};

// 'gpu' may be null: then nothing is measured together.
UMA_BENCH_EXPORT Bandwidth
measure_bandwidth(const Topology& topology, Gpu* gpu, const Bandwidth_options& options = {},
                  const Progress& progress = {});
}
