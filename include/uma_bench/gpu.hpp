// The GPU side: finds the GPUs and runs a memory or arithmetic kernel on one of them, with Vulkan.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "uma_bench/export.hpp"
#include "uma_bench/run.hpp"

namespace uma_bench
{
struct Gpu_memory_type
{
    int index = 0;
    size_t heap_bytes = 0;
    bool device_local = false;
    bool host_visible = false;
    bool host_coherent = false;
    bool host_cached = false;
};

struct Gpu_info
{
    int index = 0; // position in list_gpus()
    std::string name;
    std::string driver;
    bool integrated = false;
    unsigned vendor_id = 0;
    unsigned device_id = 0;
    std::string render_node;      // e.g. "renderD128", the name that hwloc gives; empty if the driver does not tell
    std::string pci;              // e.g. "0000:00:02.0", empty if it is not a PCI device
    double timestamp_period = 0.; // ns
    unsigned timestamp_bits = 0;  // 0: the GPU cannot time its kernels
    bool compute_queue = false;   // it has a queue for computing only, not shared with the display
    unsigned subgroup_size = 0;
    std::vector<Gpu_memory_type> memory_types;
};

// Every GPU that Vulkan sees, software ones excluded. Empty if there is none or if the library was built without Vulkan.
UMA_BENCH_EXPORT std::vector<Gpu_info>
list_gpus();

enum class Gpu_op
{
    READ,
    WRITE,
    COPY,   // from the first half of the memory to the second half
    COMPUTE // arithmetic, no memory
};

UMA_BENCH_EXPORT const char*
to_string(Gpu_op op);

UMA_BENCH_EXPORT Traffic
expected_traffic(Gpu_op op, double bytes);

struct Gpu_options
{
    size_t bytes = 256u << 20; // memory that a pass goes over
    unsigned groups = 1024;    // work groups of 64 threads
    int memory_type = -1;      // index of a Gpu_memory_type; -1: local to the GPU, and visible to the CPU if possible
};

class UMA_BENCH_EXPORT Gpu
{
  public:
    explicit Gpu(const Gpu_info& info, const Gpu_options& options = {});
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    // One pass is one kernel launch. The next launches are queued in advance, so that the GPU does not wait for the CPU
    // between two passes. The times come from the GPU's own clock.
    Run run(Gpu_op op, size_t passes);
    Run run_for(Gpu_op op, double seconds);

    void set_compute_iterations(uint32_t n); // length of a COMPUTE pass
    uint32_t compute_iterations() const;

    // Runs each memory kernel and compares the memory with what it should hold. Throws if they differ; returns false if
    // the CPU cannot see that memory.
    bool verify();

    const Gpu_info& info() const;
    size_t bytes() const;
    const Gpu_memory_type& memory_type() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
