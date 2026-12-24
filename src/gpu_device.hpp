// What an API has to provide: a GPU with one piece of memory, and launches of the kernels on it. Gpu, in gpu.cpp, does all the
// rest, in the same way for all the APIs: only this part differs between two results.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "uma_bench/gpu.hpp"

namespace uma_bench
{
constexpr uint32_t group_size = 64; // threads of a work group
constexpr size_t vec4_size = 16;    // what a thread reads or writes at a time
constexpr size_t in_flight = 4;     // launches queued at the same time, each one on its part of the memory

enum class Gpu_kernel // in shaders/ for Vulkan, in gpu_kernels.hpp for the others
{
    READ,
    WRITE,
    COPY,
    COMPUTE,
    READ2_WRITE,
    READ_WRITE2,
    WINDOW_READ,
    WINDOW_WRITE,
    CHASE,
    MESSAGE_VOLATILE,
    MESSAGE_ATOMIC,
    MESSAGE_NON_TEMPORAL
};
constexpr size_t gpu_kernel_count = 12;

constexpr bool
is_message(const Gpu_kernel k)
{
    return k >= Gpu_kernel::MESSAGE_VOLATILE;
}

struct Kernel_args
{
    uint32_t n;          // vec4 to go over; for the messages, where to answer
    uint32_t iterations; // of COMPUTE; in a window, vec4 that each thread touches; for CHASE, reads; for the messages, looks
                         // before giving up
    uint32_t base;       // of READ, WRITE and COPY: where the part starts, in vec4
};

class Gpu_device
{
  public:
    Gpu_info info;
    Gpu_memory_type type;
    size_t bytes = 0; // of a part
    size_t parts = 1; // one after the other in the memory
    uint32_t groups = 0;

    Gpu_device() = default;
    virtual ~Gpu_device() = default;
    Gpu_device(const Gpu_device&) = delete;
    Gpu_device& operator=(const Gpu_device&) = delete;

    // The launches: 'in_flight' slots, that Gpu fills in turn. A launch starts when the previous one is over.
    virtual void prepare(Gpu_kernel) {} // before the first record() of this kernel: some APIs build it here
    virtual void record(size_t slot, Gpu_kernel kernel, const Kernel_args& args, uint32_t groups) = 0;
    virtual void submit(size_t slot) = 0;            // as recorded; as many times as needed
    virtual bool over(size_t slot) = 0;              // without waiting
    virtual bool finish(size_t slot) = 0;            // waits, asleep if possible; false: still running after 20 s
    virtual Pass times(size_t slot, bool first) = 0; // of a finished launch, on the clock of the GPU. 'first': the origin

    // The memory. The CPU only has it between map() and unmap(), and between two launches if it is not coherent.
    virtual void* map() = 0; // only if type.host_visible
    virtual void unmap() {}
    virtual void flush() {}      // what the CPU wrote, before a launch
    virtual void invalidate() {} // before the CPU reads what a launch wrote
    // 'fill' writes 'size' bytes somewhere, and they go at the start of a memory that the CPU cannot write. Returns false if
    // the API cannot do it.
    virtual bool upload(size_t size, const std::function<void(void*)>& fill) = 0;

  protected:
    // The size of the memory, for an API where any size will do up to 'largest', in memories of 'heap' bytes.
    void plan(const Gpu_options& o, const size_t largest, const size_t heap, const uint32_t most_groups = UINT32_MAX)
    {
        bytes = std::min(o.bytes, largest) / 4096 * 4096; // whole vec4, the same number in both halves
        if (!bytes) throw std::invalid_argument("Gpu: the memory must be at least 4096 bytes");
        parts = std::clamp<size_t>(std::min<size_t>(o.parts, std::min(largest, heap / 4) / bytes), 1, in_flight);
        groups = std::min(o.groups, most_groups);
        if (!groups) throw std::invalid_argument("Gpu: 0 work groups");
    }

    // The memory that 'o' asks for among info.memory_types: the one with this index, or the best one for the usual measures.
    void choose_memory(const Gpu_options& o, const std::function<bool(const Gpu_memory_type&)>& possible)
    {
        int best_score = -1;
        for (const auto& t : info.memory_types)
        {
            if (!possible(t) || (o.memory_type < 0 ? !t.ordinary : o.memory_type != t.index || !t.usable)) continue;
            const int score = 4 * t.device_local + 2 * (t.host_visible && t.host_coherent) + !t.host_cached;
            if (score <= best_score) continue;
            type = t;
            best_score = score;
        }
        if (best_score < 0) throw std::invalid_argument("Gpu: no usable memory of type " + std::to_string(o.memory_type));
    }
};

// An API. The modules give theirs with uma_bench_gpu_module().
struct Gpu_module
{
    static constexpr int current = 2; // to change with this file: a module built before must not be used
    int version;
    std::vector<Gpu_info> (*list)();
    // Throws std::invalid_argument if the options cannot be satisfied.
    std::unique_ptr<Gpu_device> (*open)(const Gpu_info& wanted, const Gpu_options& options);
};

const Gpu_module&
vulkan_module(); // in gpu_vulkan.cpp

// The one that 'wanted' describes, in what the same API lists now.
inline Gpu_info
same_gpu(const std::vector<Gpu_info>& gpus, const Gpu_info& wanted)
{
    for (const auto& g : gpus)
        if (g.index == wanted.index && g.name == wanted.name) return g;
    throw std::runtime_error("the GPU '" + wanted.name + "' is not there any more");
}

// "renderD128" for the PCI device "0000:00:02.0"; empty if the system does not know it.
std::string
render_node_of(const std::string& pci);
}

#define UMA_BENCH_GPU_MODULE_SYMBOL "uma_bench_gpu_module"
