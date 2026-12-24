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
#include "uma_bench/experiment.hpp"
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

struct Gpu_neighbours
{
    struct Row
    {
        int cpu = 0;    // Linux number
        double ns = 0.; // for a message to go from this CPU to a thread of the GPU, or back
    };
    Gpu_memory_type memory; // where the messages are
    std::string read;       // how the GPU reads them, see Gpu::message_read()
    std::vector<Row> rows;  // empty: in no memory do the CPU and a running kernel see what the other one writes

    struct Kind
    {
        Gpu_memory_type memory;
        std::string read;
        std::optional<double> ns; // with the first CPU. No value: one of the two does not see what the other one writes
    };
    std::vector<Kind> kinds; // all the memories that both can use

    UMA_BENCH_EXPORT void save(const std::string& dir) const; // neighbours_gpu.csv and neighbours_gpu_memories.csv
};

// The same with the GPU: each CPU exchanges messages with a thread of the GPU, see Gpu::message_time(). In the memory where
// it is the fastest.
UMA_BENCH_EXPORT Gpu_neighbours
measure_gpu_neighbours(const Topology& topology, const Gpu_info& gpu, const Progress& progress = {});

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
    // machine. By default only the last one also runs together with the GPU.
    std::vector<std::string> placements;
    double seconds = 0.5; // of each measure, after 0.3 s of warm-up
    size_t rounds = 3;    // all the measures, this many times; the median is kept, so that a burst of another program
                          // does not count
    bool pair_all = false; // measure simultaneous loads on every placement
    double warm_up = 0.3;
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
    struct Round
    {
        std::vector<Alone> alone;
        std::vector<Together> together;
        std::vector<Trial> timing;
    };
    std::vector<Alone> alone;
    std::vector<Together> together; // both read, both write, one reads and the other writes, both copy

    std::vector<Round> rounds;
    UMA_BENCH_EXPORT void save(const std::string& dir) const; // bandwidth_alone.csv, bandwidth_together.csv, bandwidth_rounds.csv
};

// 'gpu' may be null: then nothing is measured together.
UMA_BENCH_EXPORT Bandwidth
measure_bandwidth(const Topology& topology, Gpu* gpu, const Bandwidth_options& options = {},
                  const Progress& progress = {});

// ----------------------------------------------------------------------- where do the caches end, when nothing declares them?
struct Latency_options
{
    bool everywhere = false;       // also on the cores whose caches are declared, to compare
    double seconds = 0.005;        // of each measure
    size_t rounds = 3;             // all the measures, this many times; the fastest is kept: other programs only add time
    size_t largest = 128u << 20;   // bytes of the largest window
};

struct Cache_latency
{
    struct Point // the time of a read whose place depends on the previous one, at random in a window
    {
        std::string device; // "cpu P:1": one core. "cpu P:0": all of them at once, each one in its own window. "gpu"
        size_t window = 0;  // bytes
        double ns = 0.;
    };
    struct Level
    {
        std::string device;   // "cpu P" or "gpu"
        std::string name;     // "L1", "L2"... then "DRAM"
        size_t bytes = 0;     // that one core can keep in it, about: one cache. 0 for the DRAM
        size_t share = 0;     // the same, for each core when all those of this type work: less if they share the cache
        double ns = 0.;
    };
    std::vector<Point> points; // by device, then from the smallest window to the largest
    std::vector<Level> levels; // by device, then from the L1 to the DRAM

    UMA_BENCH_EXPORT void save(const std::string& dir) const; // cache_latency.csv, cache_latency_levels.csv
};

// The analysis alone, on the points of one device: the windows between which the latency hardly changes. A cache ends
// where about half of the reads miss it. 'all': the points of the same cores when they all work, for 'share'.
UMA_BENCH_EXPORT std::vector<Cache_latency::Level>
find_latency_levels(const std::vector<Cache_latency::Point>& one, const std::vector<Cache_latency::Point>& all = {});

// On the GPU, and on each type of cores that has a cache without a declared size. The others are not measured, unless
// 'everywhere' is set. 'gpu' may be null.
UMA_BENCH_EXPORT Cache_latency
measure_cache_latency(const Topology& topology, Gpu* gpu, const Latency_options& options = {},
                      const Progress& progress = {});

// ------------------------------------------------------------------------------------ B3, caches: how fast is each level?
struct Cache_options
{
    // See Placement. Empty: all the cores of each type, one type at a time, then one core of the first type: its own
    // caches are small next to a system cache, those of all the cores together are not.
    std::vector<std::string> placements;
    double seconds = 0.06;               // of each measure
    size_t rounds = 3;                   // all the measures, this many times; the median is kept
};

struct Cache_bandwidth // in bytes that the program reads or writes, per second, all the threads together
{
    struct Point // all the threads go around a window, again and again
    {
        std::string device;  // "cpu P:0" or "gpu"
        size_t window = 0;   // bytes. CPU: each thread has its own. GPU: the same one for all the threads
        double read = 0., write = 0.;
    };
    struct Level
    {
        std::string device;
        std::string name;      // "L1", "L2", "L3"
        bool declared = false; // false: found in the points, because nothing gives its size (every GPU, some Arm boards)
        // Size of one cache. If it was found: the largest window before the bandwidth falls, which is only an estimate; for
        // a CPU, that is the part of one thread.
        size_t bytes = 0;
        bool by_latency = false; // not declared, but found by use_latency(): 'bytes' is then the size of one cache
        size_t threads = 0;    // CPU: fewer than the placement if the level above would hold everything. GPU: 0
        size_t window = 0;     // of the measure
        double read = 0., write = 0.;
    };
    // A step of the curve after the last known cache. Often a system cache, in front of the DRAM and shared by the CPU
    // and the GPU, which nothing declares. The step may be small, and a curve does not say what causes it: look at the
    // figure, and see if several devices find about the same size.
    struct Possible
    {
        std::string device;
        size_t bytes = 0;                       // of all the threads together: the largest window before the fall
        double read = 0., write = 0.;           // before the fall
        double dram_read = 0., dram_write = 0.; // after it
        double noise = 0.; // how far the points are from the two parts of the curve, relative; the step is larger
    };
    std::vector<Point> points; // by device, then from the smallest window to the largest
    std::vector<Level> levels; // by device, then from the L1 on. The DRAM is not one of them
    std::vector<Possible> possible; // at most one per device

    // cache_curves.csv, cache_levels.csv, cache_possible.csv
    UMA_BENCH_EXPORT void save(const std::string& dir) const;
};

// The analysis alone, on the points of one device: the windows between which the bandwidth hardly changes. The last flat
// part is taken for the DRAM. A cache hardly larger than what is above it has no flat part, and is missed.
UMA_BENCH_EXPORT std::vector<Cache_bandwidth::Level>
find_cache_levels(const std::vector<Cache_bandwidth::Point>& points);

// Looks for one more cache on the points of one device, after a 'known' window that fills the last known cache. A cache
// less than about 4 times larger than 'known' is missed: the end of the known one hides it. 'bytes' is in the unit of
// the windows, and often below the real size: a cache loses data before it is full.
UMA_BENCH_EXPORT std::optional<Cache_bandwidth::Possible>
find_possible_cache(const std::vector<Cache_bandwidth::Point>& points, size_t known);

// Replaces the levels that were found in the bandwidth by those of the latency, which also sees two caches that are equally
// fast. The bandwidths come from the points that are already there. The declared levels do not change.
UMA_BENCH_EXPORT void
use_latency(Cache_bandwidth& result, const Cache_latency& latency, const Topology& topology);

// 'gpu' may be null: CPU only. Its memory limits the largest window.
UMA_BENCH_EXPORT Cache_bandwidth
measure_cache_bandwidth(const Topology& topology, Gpu* gpu, const Cache_options& options = {},
                        const Progress& progress = {});

// ------------------------------------------------------------- B3, memories: does the kind of GPU memory change anything?
struct Memory_options
{
    double seconds = 0.5;        // of each bandwidth measure, after 0.3 s of warm-up
    double cache_seconds = 0.06; // of each window
    size_t rounds = 3; // all the measures on every memory, this many times. The memories take turns, and another one begins
                       // each round: a chip that heats up slows them all down
};

// The measures of B3, on each kind of memory that the driver has for the GPU. The CPU keeps its own memory: it does not
// touch the one of the GPU. All the rounds are kept, to see which differences are larger than the noise.
struct Gpu_memories
{
    struct Rate // of one round
    {
        int memory = 0; // index of the Gpu_memory_type
        size_t round = 0;
        std::string cpu_op, gpu_op; // "none": this side sleeps. The CPU alone does not depend on the memory: it shows the noise
        double cpu_bytes_per_second = 0., gpu_bytes_per_second = 0.;
    };
    struct Window
    {
        int memory = 0;
        size_t round = 0;
        size_t window = 0;
        double read = 0., write = 0.; // bytes/s; see Cache_bandwidth
    };
    struct Latency
    {
        int memory = 0;
        size_t round = 0;
        size_t window = 0;
        double ns = 0.; // see Cache_latency
    };
    std::vector<Gpu_memory_type> memories; // one for each set of flags, in the order of the driver
    int usual = 0;                         // index of the one that all the other benchmarks use
    std::string cpu;                       // the CPU threads, see Placement
    std::vector<Rate> rates;
    std::vector<Window> windows;
    std::vector<Latency> latencies;

    // memory_types.csv, memory_bandwidth.csv, memory_curves.csv, memory_latency.csv
    UMA_BENCH_EXPORT void save(const std::string& dir) const;
};

// Opens the GPU on one memory at a time. The CPU side is all the cores.
UMA_BENCH_EXPORT Gpu_memories
measure_gpu_memories(const Topology& topology, const Gpu_info& gpu, const Memory_options& options = {},
                     const Progress& progress = {});
}
