// The GPU side: finds the GPUs and runs a memory or arithmetic kernel on one of them, with Vulkan, CUDA, HIP or SYCL.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "uma_bench/export.hpp"
#include "uma_bench/run.hpp"

namespace uma_bench
{
// Vulkan is part of the library. The others are modules beside it (libuma_bench_cuda.so...), loaded when they are needed.
enum class Gpu_api
{
    VULKAN,
    CUDA,
    HIP,
    SYCL
};

UMA_BENCH_EXPORT const char*
to_string(Gpu_api api); // "vulkan", "cuda", "hip" or "sycl"

// A kind of memory: a memory type of Vulkan, or a way to allocate with another API. The flags are those of Vulkan; for another
// API, those that say the same thing.
struct Gpu_memory_type
{
    int index = 0;
    size_t heap_bytes = 0;
    bool device_local = false;
    bool host_visible = false;
    bool host_coherent = false;
    bool host_cached = false;
    bool device_coherent = false; // AMD: the threads of the GPU see the writes of each other without a barrier
    bool device_uncached = false; // AMD: the GPU does not cache it, like the fine-grained memory of HIP
    bool rdma_capable = false;    // NVIDIA: other devices can access it directly
    unsigned flags = 0;           // all the VkMemoryPropertyFlags, also those above
    bool ordinary = true;         // only the first four flags, which all the brands have
    bool usable = true;           // or a flag of AMD or NVIDIA that the driver lets us use. Not protected memory, for example
    std::string call;             // how the API allocates it, e.g. "cudaMalloc"; empty with Vulkan

    std::string name() const { return call.empty() ? vulkan_name() : call; }

    std::string vulkan_name() const // "DEVICE_LOCAL|HOST_VISIBLE", or "none"
    {
        const std::pair<bool, const char*> all[] = { { device_local, "DEVICE_LOCAL" },
                                                     { host_visible, "HOST_VISIBLE" },
                                                     { host_coherent, "HOST_COHERENT" },
                                                     { host_cached, "HOST_CACHED" },
                                                     { device_coherent, "DEVICE_COHERENT_AMD" },
                                                     { device_uncached, "DEVICE_UNCACHED_AMD" },
                                                     { rdma_capable, "RDMA_CAPABLE_NV" } };
        std::string s;
        for (const auto& [set, flag] : all)
            if (set) s += (s.empty() ? "" : "|") + std::string(flag);
        return s.empty() ? "none" : s;
    }
};

struct Gpu_info
{
    Gpu_api api = Gpu_api::VULKAN;
    int index = 0; // position in list_gpus(api)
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

// Every GPU that this API sees, software ones excluded. Empty if there is none or if the API is not there: see gpu_api_problem().
UMA_BENCH_EXPORT std::vector<Gpu_info>
list_gpus(Gpu_api api = Gpu_api::VULKAN);

// Also return the driver or module diagnostic if enumeration failed.
UMA_BENCH_EXPORT std::vector<Gpu_info>
list_gpus(Gpu_api api, std::string& diagnostic);

// Why nothing can be done with this API: it was not built, or a library of the vendor is missing. Empty if it is there.
UMA_BENCH_EXPORT std::string
gpu_api_problem(Gpu_api api);

enum class Gpu_op
{
    READ,
    WRITE,
    COPY,   // from the first half of the memory to the second half
    COMPUTE, // arithmetic, no memory
    READ2_WRITE,
    READ_WRITE2
};

UMA_BENCH_EXPORT const char*
to_string(Gpu_op op);

UMA_BENCH_EXPORT Traffic
expected_traffic(Gpu_op op, double bytes);

struct Gpu_options
{
    size_t bytes = 256u << 20; // memory that a pass goes over
    unsigned parts = 4; // the passes take turns on this many such memories, so that a large system cache does not
                        // hold what comes next. At most 4; fewer if the driver or the memory does not allow it
    unsigned groups = 1024;    // work groups of 64 threads
    int memory_type = -1;      // index of a usable Gpu_memory_type; -1: an ordinary one, local to the GPU, and visible to
                               // the CPU if possible
};

// Discovery is thread safe. Serialize operations on the same Gpu instance.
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
    Run run_for(Gpu_op op, double seconds, Load_rate rate);

    // For the caches: from now on, every thread of a READ or WRITE pass goes around the first 'window' bytes of
    // all_bytes(), and all of them together touch about 'laps' times that size. A window that fits in a cache stays in
    // it, one copy per cache. 'window' is rounded up to 1 KiB; 0: back to one pass over bytes(). COPY does not change.
    void set_window(size_t window, size_t laps);
    size_t window() const; // 0: none

    // Seconds between two reads that depend on each other, at random places of the first 'window' bytes. One thread of
    // the GPU does it, after going through the window once. If the CPU cannot write in that memory, the GPU copies the
    // places there. No value if the driver has no memory at all that the CPU can write.
    std::optional<double> latency(size_t window);

    // Seconds for a message to go from the calling thread to a thread of the GPU, or back: half a round trip. The kernel
    // runs all along, its launch does not count. Pin the thread first. No value if the CPU cannot write in this memory
    // without a flush, or if one of the two does not see what the other one writes: Vulkan does not promise it. Nor do the
    // other APIs, but for some of their memories.
    std::optional<double> message_time();
    std::string message_read() const; // how the GPU sees them: "volatile", "atomic" or "non-temporal"; empty: not at all, or
                                      // not tried yet

    void set_compute_iterations(uint32_t n); // length of a COMPUTE pass
    uint32_t compute_iterations() const;

    // Runs each memory kernel and compares the memory with what it should hold, also in the window if there is one: keep
    // it below a few MB, every thread goes around it. Throws if they differ; returns false if the CPU cannot see that
    // memory.
    bool verify();

    const Gpu_info& info() const;
    unsigned groups() const;
    // Time batches on the chain previously initialized by latency().
    Run chase_for(double seconds, uint32_t reads_per_pass);
    size_t bytes() const;     // that a pass goes over
    size_t all_bytes() const; // with all the parts
    const Gpu_memory_type& memory_type() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
