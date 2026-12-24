// The CUDA and HIP modules. HIP copies the functions of CUDA with another prefix, so both share this file. The one that includes it
// has defined:
//   API(name)                the function or the constant: cudaName or hipName
//   Properties, Status, Stream, Event   the types
//   Vec4, vec4(), total()    see gpu_kernels.hpp
//   Volatile_look, Atomic_look, Non_temporal_look   the three ways to look at a message
//   memory_kinds(device, properties)                what this API can allocate
//   api_version()                                   for the name of the driver
#pragma once

#include <cstdio>
#include <functional>
#include <vector>

#include "gpu_kernels.hpp"

namespace uma_bench
{
namespace
{
void
check(const Status s, const char* const what)
{
    if (s != API(Success)) throw std::runtime_error(std::string(what) + " failed (" + API(GetErrorName)(s) + ")");
}
#define CHECK_CALL(name, ...) check(API(name)(__VA_ARGS__), TEXT_OF(API(name)) "()")
#define TEXT_OF(x) TEXT_OF_THIS(x)
#define TEXT_OF_THIS(x) #x

template<Gpu_kernel K>
__global__ void
kernel(void* const data, const Kernel_args a)
{
    const kernels::Thread t{ blockIdx.x, gridDim.x, threadIdx.x };
    if constexpr (K == Gpu_kernel::READ || K == Gpu_kernel::WRITE || K == Gpu_kernel::COPY ||
                      K == Gpu_kernel::READ2_WRITE || K == Gpu_kernel::READ_WRITE2)
        kernels::load<K>((Vec4*)data, a, t);
    else if constexpr (K == Gpu_kernel::COMPUTE)
        kernels::compute((Vec4*)data, a, t);
    else if constexpr (K == Gpu_kernel::WINDOW_READ || K == Gpu_kernel::WINDOW_WRITE)
        kernels::window<K>((Vec4*)data, a, t);
    else if constexpr (K == Gpu_kernel::CHASE)
        kernels::chase((uint32_t*)data, a);
    else if constexpr (K == Gpu_kernel::MESSAGE_VOLATILE)
        kernels::message<Volatile_look>((uint32_t*)data, a);
    else if constexpr (K == Gpu_kernel::MESSAGE_ATOMIC)
        kernels::message<Atomic_look>((uint32_t*)data, a);
    else
        kernels::message<Non_temporal_look>((uint32_t*)data, a);
}

template<Gpu_kernel K>
void
launch(void* const data, const Kernel_args& args, const uint32_t groups, Stream stream)
{
    const uint32_t threads = K == Gpu_kernel::CHASE || is_message(K) ? 1 : group_size;
    kernel<K><<<groups, threads, 0, stream>>>(data, args);
    CHECK_CALL(GetLastError);
}

constexpr void (*launches[gpu_kernel_count])(void*, const Kernel_args&, uint32_t, Stream) = {
    launch<Gpu_kernel::READ>,          launch<Gpu_kernel::WRITE>,        launch<Gpu_kernel::COPY>,
    launch<Gpu_kernel::COMPUTE>,
    launch<Gpu_kernel::READ2_WRITE>, launch<Gpu_kernel::READ_WRITE2>,
    launch<Gpu_kernel::WINDOW_READ>,  launch<Gpu_kernel::WINDOW_WRITE>,
    launch<Gpu_kernel::CHASE>,         launch<Gpu_kernel::MESSAGE_VOLATILE>, launch<Gpu_kernel::MESSAGE_ATOMIC>,
    launch<Gpu_kernel::MESSAGE_NON_TEMPORAL>
};

// A way to allocate. 'allocate' gives the memory, and 'release' takes it back.
struct Memory_kind
{
    Gpu_memory_type type;
    std::function<Status(void**, size_t)> allocate;
    std::function<void(void*)> release;
};

std::vector<Memory_kind>
memory_kinds(int device, const Properties& p);
std::string
api_version();

// The flags are those of Vulkan, see Gpu_memory_type.
Memory_kind
memory_kind(std::vector<Memory_kind>& all, const char* const call, const size_t heap, const char* const flags,
            std::function<Status(void**, size_t)> allocate, std::function<void(void*)> release)
{
    Memory_kind k;
    k.allocate = std::move(allocate);
    k.release = std::move(release);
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
    t.rdma_capable = has("rdma", 0x100);
    t.index = (int)all.size();
    t.ordinary = all.empty(); // the first one is what every program uses
    return k;
}

Gpu_info
describe(const int index)
{
    Properties p;
    CHECK_CALL(GetDeviceProperties, &p, index);
    Gpu_info g;
    g.index = index;
    g.name = p.name;
    g.driver = api_version();
    g.integrated = p.integrated;
    char pci[32];
    std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.0", (unsigned)p.pciDomainID, (unsigned)p.pciBusID, (unsigned)p.pciDeviceID);
    if (p.pciBusID || p.pciDeviceID) g.pci = pci;
    g.timestamp_period = 1.; // the API gives the times itself
    g.timestamp_bits = 64;
    g.compute_queue = true;
    for (const auto& k : memory_kinds(index, p))
        g.memory_types.push_back(k.type);
    return g;
}

std::vector<Gpu_info>
list()
{
    int n = 0;
    std::vector<Gpu_info> v;
    if (API(GetDeviceCount)(&n) != API(Success)) return v; // no GPU of this brand
    for (int i = 0; i < n; i++)
        v.push_back(describe(i));
    return v;
}

class Device final : public Gpu_device
{
    struct Slot
    {
        Gpu_kernel kernel;
        Kernel_args args;
        uint32_t groups;
        size_t launch = 0;
    };
    // The time between two launches needs the events of the previous one, when up to in_flight - 1 others follow
    static constexpr size_t kept = 2 * in_flight;

    void* data = nullptr;
    Memory_kind kind;
    Stream stream = nullptr;
    Event begins[kept] = {}, ends[kept] = {};
    Slot slots[in_flight];
    size_t launched = 0;
    double start = 0.; // of the last launch that times() has seen

    void use() const { CHECK_CALL(SetDevice, info.index); } // each thread of the CPU has its own current GPU

  public:
    ~Device() override
    {
        if (!stream) return;
        (void)API(SetDevice)(info.index);
        (void)API(StreamSynchronize)(stream);
        for (const Event e : begins)
            if (e) (void)API(EventDestroy)(e);
        for (const Event e : ends)
            if (e) (void)API(EventDestroy)(e);
        if (data) kind.release(data);
        (void)API(StreamDestroy)(stream);
    }

    void open(const Gpu_info& wanted, const Gpu_options& o)
    {
        info = same_gpu(list(), wanted);
        use();
        CHECK_CALL(StreamCreate, &stream);
        for (size_t i = 0; i < kept; i++)
        {
            CHECK_CALL(EventCreateWithFlags, &begins[i], API(EventDefault));
            CHECK_CALL(EventCreateWithFlags, &ends[i], API(EventBlockingSync)); // the thread that waits must not take a core
        }
        choose_memory(o, [](const Gpu_memory_type&) { return true; });
        plan(o, (size_t)UINT32_MAX, type.heap_bytes); // the indices are on 32 bits
        Properties p;
        CHECK_CALL(GetDeviceProperties, &p, info.index);
        kind = memory_kinds(info.index, p)[(size_t)type.index];
        const Status s = kind.allocate(&data, bytes * parts);
        if (s == API(Success) && data) return;
        data = nullptr;
        const std::string why = type.call + " failed (" + API(GetErrorName)(s) + ")";
        if (s == OUT_OF_MEMORY) throw std::runtime_error(why);
        throw std::invalid_argument("Gpu: " + why); // this GPU does not have this kind
    }

    void record(const size_t slot, const Gpu_kernel kernel, const Kernel_args& args, const uint32_t groups_) override
    {
        slots[slot].kernel = kernel;
        slots[slot].args = args;
        slots[slot].groups = groups_;
    }

    void submit(const size_t slot) override
    {
        use();
        Slot& s = slots[slot];
        s.launch = launched++;
        CHECK_CALL(EventRecord, begins[s.launch % kept], stream);
        launches[(size_t)s.kernel](data, s.args, s.groups, stream);
        CHECK_CALL(EventRecord, ends[s.launch % kept], stream);
    }

    bool over(const size_t slot) override
    {
        const Status s = API(EventQuery)(ends[slots[slot].launch % kept]);
        if (s != API(ErrorNotReady)) check(s, "the kernel");
        return s == API(Success);
    }

    bool finish(const size_t slot) override // without a limit: neither API can wait for some time only
    {
        use();
        check(API(EventSynchronize)(ends[slots[slot].launch % kept]), "the kernel");
        return true;
    }

    Pass times(const size_t slot, const bool first) override
    {
        const size_t i = slots[slot].launch;
        float gap = 0.f, length = 0.f; // ms: a single float since the origin would soon lose the microseconds
        if (!first) CHECK_CALL(EventElapsedTime, &gap, begins[(i - 1) % kept], begins[i % kept]);
        CHECK_CALL(EventElapsedTime, &length, begins[i % kept], ends[i % kept]);
        start = first ? 0. : start + gap * 1e-3;
        return { start, length * 1e-3 };
    }

    void* map() override { return data; }

    // An event is not enough for the memories that the GPU caches (HIP: coarse-grained)
    void invalidate() override { CHECK_CALL(StreamSynchronize, stream); }

    bool upload(const size_t size, const std::function<void(void*)>& fill) override
    {
        use();
        std::vector<char> here(size);
        fill(here.data());
        CHECK_CALL(Memcpy, data, here.data(), size, API(MemcpyHostToDevice));
        CHECK_CALL(StreamSynchronize, stream);
        return true;
    }
};

std::unique_ptr<Gpu_device>
open(const Gpu_info& wanted, const Gpu_options& options)
{
    auto device = std::make_unique<Device>();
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
