// The SYCL module. Made for the GPUs of Intel, through Level Zero; the compiler can also target those of NVIDIA and AMD.
#ifdef UMA_BENCH_LEVEL_ZERO
#include <level_zero/ze_api.h>
#endif
#include <sycl/sycl.hpp>
#ifdef UMA_BENCH_LEVEL_ZERO
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#endif
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <thread>

#define KERNEL_CODE inline
using Vec4 = sycl::float4;
KERNEL_CODE Vec4
vec4(const float x, const float y, const float z, const float w)
{
    return { x, y, z, w };
}
KERNEL_CODE float
total(const Vec4 v)
{
    return v.x() + v.y() + v.z() + v.w();
}

#include "gpu_kernels.hpp"

namespace uma_bench
{
namespace
{
namespace intel = sycl::ext::intel::experimental;
namespace oneapi = sycl::ext::oneapi::experimental;

struct Volatile_look
{
    static uint32_t read(uint32_t* const p) { return *(volatile uint32_t*)p; }
    static void write(uint32_t* const p, const uint32_t v) { *(volatile uint32_t*)p = v; }
    static void fence() { sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system); }
};
struct Atomic_look : Volatile_look
{
    static uint32_t read(uint32_t* const p)
    {
        uint32_t seen = kernels::never;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(*p)
          .compare_exchange_strong(seen, kernels::never);
        return seen;
    }
};
// No cache of the GPU may answer: what SYCL has for it is the cache controls of Intel.
struct Non_temporal_look : Volatile_look
{
    using Nowhere = intel::cache_control<intel::cache_mode::uncached, intel::cache_level::L1, intel::cache_level::L3>;

    static uint32_t read(uint32_t* const p)
    {
        fence(); // this read is not volatile: the compiler must not do it only once
        return *oneapi::annotated_ptr{ p, oneapi::properties{ intel::read_hint<Nowhere> } };
    }
    static void write(uint32_t* const p, const uint32_t v)
    {
        *oneapi::annotated_ptr{ p, oneapi::properties{ intel::write_hint<Nowhere> } } = v;
    }
};

// A way to allocate, in the context of a queue.
struct Memory_kind
{
    Gpu_memory_type type;
    std::function<void*(const sycl::queue&, size_t)> allocate; // null: this GPU does not have it
};

Memory_kind
memory_kind(const std::vector<Memory_kind>& all, const char* const call, const size_t heap, const char* const flags,
            std::function<void*(const sycl::queue&, size_t)> allocate)
{
    Memory_kind k;
    k.allocate = std::move(allocate);
    Gpu_memory_type& t = k.type;
    t.call = call;
    t.heap_bytes = heap;
    const std::string text = flags;
    const auto has = [&](const char* const flag, const unsigned bit)
    {
        const bool set = text.find(flag) != std::string::npos;
        if (set) t.flags |= bit;
        return set;
    };
    t.device_local = has("local", 0x1);
    t.host_visible = has("visible", 0x2);
    t.host_coherent = has("coherent", 0x4);
    t.host_cached = has("cached", 0x8);
    t.device_uncached = t.device_coherent = has("bypass", 0xc0);
    t.index = (int)all.size();
    t.ordinary = all.empty();
    return k;
}

#ifdef UMA_BENCH_LEVEL_ZERO
// SYCL has no word for these: Level Zero, which is below it, takes them as hints. The memory belongs to the same context, so SYCL
// can use it and free it.
void*
level_zero_memory(const sycl::queue& q, const size_t size, const bool on_host, const ze_host_mem_alloc_flags_t host,
                  const ze_device_mem_alloc_flags_t device)
{
    const auto context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    const auto gpu = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    // more than 4 GB would need another option, and the other measures stay below it
    const ze_host_mem_alloc_desc_t h{ ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, host };
    const ze_device_mem_alloc_desc_t d{ ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, device, 0 };
    void* p = nullptr;
    const ze_result_t r = on_host ? zeMemAllocHost(context, &h, size, 4096, &p) : zeMemAllocDevice(context, &d, size, 4096, gpu, &p);
    return r == ZE_RESULT_SUCCESS ? p : nullptr;
}
#endif

std::vector<Memory_kind>
memory_kinds(const sycl::device& device)
{
    std::vector<Memory_kind> all;
    const size_t vram = device.get_info<sycl::info::device::global_mem_size>();
    const size_t ram = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    const auto add = [&](auto&&... a) { all.push_back(memory_kind(all, a...)); };
    // an integrated GPU has a single memory: with Vulkan too, all of it is then local to the GPU
    const std::string local = device.has(sycl::aspect::ext_oneapi_is_integrated_gpu) ? "local " : "";

    add("malloc_device", vram, "local", [](const sycl::queue& q, const size_t n) { return sycl::aligned_alloc_device(4096, n, q); });
    if (device.has(sycl::aspect::usm_host_allocations))
        add("malloc_host", ram, (local + "visible coherent cached").c_str(),
            [](const sycl::queue& q, const size_t n) { return sycl::aligned_alloc_host(4096, n, q); });
    if (device.has(sycl::aspect::usm_shared_allocations))
        add("malloc_shared", vram, "local visible coherent cached",
            [](const sycl::queue& q, const size_t n) { return sycl::aligned_alloc_shared(4096, n, q); });
#ifdef UMA_BENCH_LEVEL_ZERO
    if (device.get_backend() == sycl::backend::ext_oneapi_level_zero)
    {
        add("zeMemAllocHost(BIAS_WRITE_COMBINED)", ram, (local + "visible coherent").c_str(),
            [](const sycl::queue& q, const size_t n)
            { return level_zero_memory(q, n, true, ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED, 0); });
        add("zeMemAllocHost(BIAS_UNCACHED)", ram, (local + "visible coherent bypass").c_str(),
            [](const sycl::queue& q, const size_t n)
            { return level_zero_memory(q, n, true, ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED, 0); });
        add("zeMemAllocDevice(BIAS_UNCACHED)", vram, "local bypass",
            [](const sycl::queue& q, const size_t n)
            { return level_zero_memory(q, n, false, 0, ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED); });
    }
#endif
    return all;
}

std::vector<sycl::device>
devices()
{
    // Level Zero only, unless the user has chosen. OpenCL shows the same GPUs again, and going through the drivers of all the
    // brands crashes some machines: 'sycl-ls' too, on a laptop with an NVIDIA GPU after setvars.sh
    setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu", 0);
    try
    {
        return sycl::device::get_devices(sycl::info::device_type::gpu);
    }
    catch (const sycl::exception&) // none of them is there
    {
        return {};
    }
}

Gpu_info
describe(const sycl::device& d, const int index)
{
    Gpu_info g;
    g.index = index;
    g.name = d.get_info<sycl::info::device::name>();
    g.driver = d.get_platform().get_info<sycl::info::platform::name>() + ", " + d.get_info<sycl::info::device::driver_version>();
    g.integrated = d.has(sycl::aspect::ext_oneapi_is_integrated_gpu);
    g.vendor_id = d.get_info<sycl::info::device::vendor_id>();
    if (d.has(sycl::aspect::ext_intel_pci_address)) g.pci = d.get_info<sycl::ext::intel::info::device::pci_address>();
    g.timestamp_period = 1.; // the API gives nanoseconds
    g.timestamp_bits = d.has(sycl::aspect::queue_profiling) ? 64 : 0;
    g.compute_queue = true;
    for (const auto& k : memory_kinds(d))
        g.memory_types.push_back(k.type);
    return g;
}

std::vector<Gpu_info>
list()
{
    std::vector<Gpu_info> v;
    for (const auto& d : devices())
        v.push_back(describe(d, (int)v.size()));
    return v;
}

class Sycl_device final : public Gpu_device
{
    struct Slot
    {
        Gpu_kernel kernel;
        Kernel_args args;
        uint32_t groups;
        sycl::event done;
    };

    std::unique_ptr<sycl::queue> queue;
    void* data = nullptr;
    Slot slots[in_flight];
    Pass previous;               // what times() gave for the launch before
    uint64_t previous_start = 0; // ns, of the clock of the GPU

    template<Gpu_kernel K>
    void launch(Slot& s)
    {
        const uint32_t threads = K == Gpu_kernel::CHASE || is_message(K) ? 1 : group_size;
        void* const memory = data;
        const uint64_t address = (uint64_t)data;
        const Kernel_args a = s.args;
        s.done = queue->parallel_for(sycl::nd_range<1>{ (size_t)s.groups * threads, threads },
                                     [=](const sycl::nd_item<1> i)
                                     {
                                         const kernels::Thread t{ (uint32_t)i.get_group(0), (uint32_t)i.get_group_range(0),
                                                                  (uint32_t)i.get_local_id(0) };
                                         if constexpr (K == Gpu_kernel::READ || K == Gpu_kernel::WRITE || K == Gpu_kernel::COPY ||
                                                       K == Gpu_kernel::READ2_WRITE || K == Gpu_kernel::READ_WRITE2)
                                             kernels::load<K>((Vec4*)memory, a, t);
                                         else if constexpr (K == Gpu_kernel::COMPUTE)
                                             kernels::compute((Vec4*)memory, a, t);
                                         else if constexpr (K == Gpu_kernel::WINDOW_READ || K == Gpu_kernel::WINDOW_WRITE)
                                             kernels::window<K>((Vec4*)memory, a, t);
                                         else if constexpr (K == Gpu_kernel::CHASE)
                                             kernels::chase((uint32_t*)memory, a);
                                         else if constexpr (K == Gpu_kernel::MESSAGE_VOLATILE)
                                             kernels::message<Volatile_look>((uint32_t*)memory, a);
                                         else if constexpr (K == Gpu_kernel::MESSAGE_ATOMIC)
                                             kernels::message<Atomic_look>((uint32_t*)memory, a);
                                         else // from a pointer, the compiler of Intel makes a surface, and forgets the hints
                                             kernels::message<Non_temporal_look>((uint32_t*)address, a);
                                     });
    }

    using Launch = void (Sycl_device::*)(Slot&);
    static constexpr Launch launches[gpu_kernel_count] = {
        &Sycl_device::launch<Gpu_kernel::READ>,         &Sycl_device::launch<Gpu_kernel::WRITE>,
        &Sycl_device::launch<Gpu_kernel::COPY>,         &Sycl_device::launch<Gpu_kernel::COMPUTE>,
        &Sycl_device::launch<Gpu_kernel::READ2_WRITE>,  &Sycl_device::launch<Gpu_kernel::READ_WRITE2>,
        &Sycl_device::launch<Gpu_kernel::WINDOW_READ>,  &Sycl_device::launch<Gpu_kernel::WINDOW_WRITE>,
        &Sycl_device::launch<Gpu_kernel::CHASE>,        &Sycl_device::launch<Gpu_kernel::MESSAGE_VOLATILE>,
        &Sycl_device::launch<Gpu_kernel::MESSAGE_ATOMIC>, &Sycl_device::launch<Gpu_kernel::MESSAGE_NON_TEMPORAL>
    };

    static bool is_over(const sycl::event& e)
    {
        return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    }

  public:
    ~Sycl_device() override
    {
        if (!queue) return;
        try
        {
            queue->wait();
            if (data) sycl::free(data, *queue);
        }
        catch (const sycl::exception&)
        {
        }
    }

    void open(const Gpu_info& wanted, const Gpu_options& o)
    {
        info = same_gpu(list(), wanted);
        if (!info.timestamp_bits) throw std::runtime_error("the GPU '" + info.name + "' cannot time its kernels");
        const sycl::device device = devices()[(size_t)info.index];
        // one context for this memory only; an error of a kernel comes with the next wait
        queue = std::make_unique<sycl::queue>(sycl::context(device), device,
                                              [](const sycl::exception_list all)
                                              {
                                                  for (const auto& e : all)
                                                      std::rethrow_exception(e);
                                              },
                                              sycl::property_list{ sycl::property::queue::in_order{},
                                                                   sycl::property::queue::enable_profiling{} });
        choose_memory(o, [](const Gpu_memory_type&) { return true; });
        const size_t most = device.get_info<sycl::info::device::max_mem_alloc_size>();
        plan(o, std::min<size_t>(most, UINT32_MAX), type.heap_bytes);
        while (parts > 1 && bytes * parts > most)
            parts--; // a single allocation holds them all
        data = memory_kinds(device)[(size_t)type.index].allocate(*queue, bytes * parts);
        if (!data) throw std::invalid_argument("Gpu: " + type.call + " failed");
    }

    void record(const size_t slot, const Gpu_kernel kernel, const Kernel_args& args, const uint32_t groups_) override
    {
        slots[slot].kernel = kernel;
        slots[slot].args = args;
        slots[slot].groups = groups_;
    }

    void submit(const size_t slot) override { (this->*launches[(size_t)slots[slot].kernel])(slots[slot]); }

    bool over(const size_t slot) override { return is_over(slots[slot].done); }

    // event::wait() would keep a core busy, which the CPU benchmarks need. The other launches wait in the queue meanwhile.
    bool finish(const size_t slot) override
    {
        using clock = std::chrono::steady_clock;
        for (const auto limit = clock::now() + std::chrono::seconds(20); !is_over(slots[slot].done);)
        {
            if (clock::now() > limit) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        slots[slot].done.wait_and_throw();
        return true;
    }

    Pass times(const size_t slot, const bool first) override
    {
        const uint64_t start = slots[slot].done.get_profiling_info<sycl::info::event_profiling::command_start>();
        const uint64_t end = slots[slot].done.get_profiling_info<sycl::info::event_profiling::command_end>();
        // The clock of the Intel GPUs has 32 bits: it starts again from 0 every few minutes (224 s on a Core Ultra 7 165H). The
        // duration is right all the same, SYCL sees to it. The launch then counts as following the previous one at once.
        const double since = start >= previous_start ? (double)(start - previous_start) * 1e-9 : previous.seconds;
        previous = { first ? 0. : previous.start + since, (double)(end - start) * 1e-9 };
        previous_start = start;
        return previous;
    }

    void* map() override { return data; }

    bool upload(const size_t size, const std::function<void(void*)>& fill) override
    {
        std::vector<char> here(size);
        fill(here.data());
        queue->memcpy(data, here.data(), size).wait_and_throw();
        return true;
    }
};

std::unique_ptr<Gpu_device>
open(const Gpu_info& wanted, const Gpu_options& options)
{
    auto device = std::make_unique<Sycl_device>();
    device->open(wanted, options);
    return device;
}
}
}

extern "C" __attribute__((visibility("default"))) const uma_bench::Gpu_module*
uma_bench_gpu_module()
{
    static const uma_bench::Gpu_module module{ uma_bench::Gpu_module::current, uma_bench::list, uma_bench::open };
    return &module;
}
