#include <cmath>
#include <stdexcept>

#include "benchmarks_common.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
constexpr double idle_window = 0.1; // seconds, before and after each run

// 'skips': the CPU may read less than expected.
Counter_check::Row
check_one(const Counters& counters,
          const size_t repeats,
          const std::string& device,
          const std::string& op,
          const bool skips,
          const std::function<Run()>& run,
          const std::function<Traffic(double)>& expected)
{
    std::vector<double> reads, writes, idles, seconds, errors;
    Counter_check::Row row;
    row.device = device;
    row.op = op;
    row.bytes = run().bytes; // also leaves the caches and the clocks as each measured run will find them
    row.expected = expected(row.bytes);
    for (size_t r = 0; r < repeats; r++)
    {
        const Sample s0 = counters.read();
        sleep_s(idle_window);
        const Sample s1 = counters.read();
        const Run result = run();
        const Sample s2 = counters.read();
        sleep_s(idle_window);
        const Sample s3 = counters.read();
        const Sample before = s1 - s0, during = s2 - s1, after = s3 - s2;
        if (!before.dram_read || !before.dram_write || !during.dram_read || !during.dram_write || !after.dram_read ||
            !after.dram_write)
            throw std::runtime_error("the DRAM counters stopped working");
        const double idle_time = before.time + after.time;
        const double idle_read = (*before.dram_read + *after.dram_read) / idle_time;
        const double idle_write = (*before.dram_write + *after.dram_write) / idle_time;
        reads.push_back(*during.dram_read - idle_read * during.time);
        writes.push_back(*during.dram_write - idle_write * during.time);
        idles.push_back(idle_read + idle_write);
        seconds.push_back(result.seconds);
        errors.push_back(skips ? writes.back() / row.expected.write - 1.
                               : (reads.back() + writes.back()) / row.expected.total() - 1.);
    }
    row.counted = { median(reads), median(writes) };
    row.idle_per_second = median(idles);
    row.seconds = median(seconds);
    row.min_error = quantile(errors, 0.);
    row.error = median(errors);
    row.max_error = quantile(errors, 1.);
    if (skips) row.lines_read_first = 1. - (row.expected.read - row.counted.read) / row.expected.write;
    return row;
}
}

Counter_check
check_counters(const Topology& topology, Gpu* const gpu, const Counter_check_options& o, const Progress& progress)
{
    if (!o.repeats || !(o.bytes > 0.)) throw std::invalid_argument("check_counters: nothing to measure");
    const Counters counters;
    if (!counters.has_dram())
        throw std::runtime_error("the DRAM traffic cannot be counted on this machine: " +
                                 counters.status().front().status);
    Counter_check check;
    for (const auto& text : placements_or_all(topology, o.placements))
    {
        const auto cpus = topology.place(Placement::parse(text));
        Cpu_load load(cpus, beyond_caches(topology, 64) / cpus.size());
        const size_t all = load.bytes_per_thread() * load.threads();
        const size_t passes = std::max<size_t>(1, (size_t)std::ceil(o.bytes / (double)all));
        for (const Cpu_op op : { Cpu_op::READ, Cpu_op::WRITE, Cpu_op::WRITE_NT, Cpu_op::COPY, Cpu_op::COPY_NT })
        {
            if (progress) progress("cpu " + text + ", " + to_string(op));
            const bool skips = op == Cpu_op::WRITE || op == Cpu_op::COPY;
            check.rows.push_back(check_one(counters, o.repeats, "cpu " + text, to_string(op), skips,
                                           [&] { return load.run(op, passes); },
                                           [&](const double bytes) { return expected_traffic(op, bytes); }));
        }
    }
    if (gpu)
    {
        const size_t passes = std::max<size_t>(1, (size_t)std::ceil(o.bytes / (double)gpu->bytes()));
        for (const Gpu_op op : { Gpu_op::READ, Gpu_op::WRITE, Gpu_op::COPY })
        {
            if (progress) progress(std::string("gpu, ") + to_string(op));
            check.rows.push_back(check_one(counters, o.repeats, "gpu", to_string(op), false,
                                           [&] { return gpu->run(op, passes); },
                                           [&](const double bytes) { return expected_traffic(op, bytes); }));
        }
    }
    return check;
}

void
Counter_check::save(const std::string& dir) const
{
    Csv csv(dir + "/counters.csv",
            { "device", "op", "bytes", "seconds", "expected_read", "expected_write", "counted_read", "counted_write",
              "idle_bytes_per_s", "min_error", "error", "max_error", "lines_read_first" });
    for (const auto& r : rows)
        csv.row(r.device, r.op, r.bytes, r.seconds, r.expected.read, r.expected.write, r.counted.read, r.counted.write,
                r.idle_per_second, r.min_error, r.error, r.max_error, r.lines_read_first);
}
}
