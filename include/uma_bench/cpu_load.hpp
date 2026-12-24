// Threads pinned to chosen CPUs that all run one memory or arithmetic kernel.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "uma_bench/export.hpp"
#include "uma_bench/run.hpp"

namespace uma_bench
{
enum class Cpu_op
{
    READ,
    WRITE,    // the CPU normally reads a line before writing it
    WRITE_NT, // non-temporal: goes around the caches, without that read
    COPY,     // from the first half of the memory to the second half
    COPY_NT,  // the same, with non-temporal writes
    READ2_WRITE,  // two reads per write
    READ_WRITE2,  // one read per two writes
    COMPUTE   // arithmetic in registers, no memory
};

UMA_BENCH_EXPORT const char*
to_string(Cpu_op op);

// What the DRAM should see when a kernel touches 'bytes' bytes that are not in the caches. For WRITE and COPY the reads
// are a maximum: a CPU that sees that a whole line will be written may not read it first (Intel's P-cores do that, only
// under load).
UMA_BENCH_EXPORT Traffic
expected_traffic(Cpu_op op, double bytes);

class UMA_BENCH_EXPORT Cpu_load
{
  public:
    // One thread per CPU (Linux numbers), each with its own memory that it touches first. 'bytes_per_thread' is rounded
    // up to 4 KiB. The threads sleep between two runs.
    Cpu_load(const std::vector<int>& os_cpus, size_t bytes_per_thread);
    ~Cpu_load();
    Cpu_load(const Cpu_load&) = delete;
    Cpu_load& operator=(const Cpu_load&) = delete;

    // The threads start together; a pass goes once over the memory of the thread.
    Run run(Cpu_op op, size_t passes);
    // Each thread starts new passes until 'seconds' have elapsed.
    Run run_for(Cpu_op op, double seconds);
    Run run_for(Cpu_op op, double seconds, Load_rate rate);

    // For the caches: from now on, a pass goes 'laps' times over the first 'bytes' bytes of the memory of each thread. Once
    // over a few KB would be shorter than reading the clock. 'bytes' is rounded up to 4 KiB; 0: back to once over all the
    // memory.
    void set_window(size_t bytes, size_t laps);
    size_t window() const; // 0: none

    void set_compute_iterations(size_t n); // length of a COMPUTE pass
    size_t compute_iterations() const;
    size_t bytes_per_thread() const;
    size_t threads() const;

    static std::string instruction_set(); // the one the kernels use on this CPU: "avx2", "sse2", "neon"

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
