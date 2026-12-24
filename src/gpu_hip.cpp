// The HIP module, see gpu_cuda_hip.hpp. HIP also runs on the GPUs of NVIDIA, without the kinds of memory that only AMD has.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <string>

#define API(name) hip##name
#define KERNEL_CODE __device__ inline
#define OUT_OF_MEMORY hipErrorOutOfMemory
using Properties = hipDeviceProp_t;
using Status = hipError_t;
using Stream = hipStream_t;
using Event = hipEvent_t;

using Vec4 = float4;
KERNEL_CODE Vec4
vec4(const float x, const float y, const float z, const float w)
{
    return make_float4(x, y, z, w);
}
KERNEL_CODE float
total(const Vec4 v)
{
    return v.x + v.y + v.z + v.w;
}
#ifndef __HIP_PLATFORM_AMD__ // these come with the headers of AMD
KERNEL_CODE Vec4
operator+(const Vec4 a, const Vec4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
KERNEL_CODE Vec4
operator*(const Vec4 a, const float b)
{
    return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}
#endif

struct Volatile_look
{
    static KERNEL_CODE uint32_t read(uint32_t* const p) { return *(volatile uint32_t*)p; }
    static KERNEL_CODE void write(uint32_t* const p, const uint32_t v) { *(volatile uint32_t*)p = v; }
    static KERNEL_CODE void fence() { __threadfence_system(); }
};
struct Atomic_look : Volatile_look
{
    static KERNEL_CODE uint32_t read(uint32_t* const p) // see 'never'
    {
#ifdef __HIP_PLATFORM_AMD__
        uint32_t seen = 0xfffffffeu;
        __hip_atomic_compare_exchange_strong(p, &seen, 0xfffffffeu, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
        return seen;
#else
        return atomicCAS(p, 0xfffffffeu, 0xfffffffeu);
#endif
    }
};
struct Non_temporal_look : Volatile_look
{
#ifdef __HIP_PLATFORM_AMD__
    static KERNEL_CODE uint32_t read(uint32_t* const p)
    {
        fence(); // this read is not volatile: the compiler must not do it only once
        return __builtin_nontemporal_load(p);
    }
    static KERNEL_CODE void write(uint32_t* const p, const uint32_t v) { __builtin_nontemporal_store(v, p); }
#endif
};

#ifdef __HIP_PLATFORM_AMD__
// With a single thread, the compiler sees that the address is the same for all, and reads through the scalar cache (16 KB). The
// shader and all the other kernels use the vector cache: here, an empty instruction puts the index in a vector register.
#define KEEP_VECTOR(i) asm volatile("" : "+v"(i))
#endif

#include "gpu_cuda_hip.hpp"

namespace uma_bench
{
namespace
{
std::string
api_version()
{
    int v = 0;
    (void)hipRuntimeGetVersion(&v);
#ifdef __HIP_PLATFORM_AMD__
    return "HIP " + std::to_string(v / 10000000) + "." + std::to_string(v / 100000 % 100) + "." + std::to_string(v % 100000);
#else
    return "HIP on CUDA " + std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10);
#endif
}

std::vector<Memory_kind>
memory_kinds(const int device, const Properties& p)
{
    std::vector<Memory_kind> all;
    const size_t vram = p.totalGlobalMem, ram = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    const auto add = [&](auto&&... a) { all.push_back(memory_kind(all, a...)); };
    const auto free_device = [](void* const x) { (void)hipFree(x); };
    const auto free_host = [](void* const x) { (void)hipHostFree(x); };
    const auto attribute = [&](const hipDeviceAttribute_t a)
    {
        int v = 0;
        return hipDeviceGetAttribute(&v, a, device) == hipSuccess && v;
    };

    add("hipMalloc", vram, "local", [](void** const x, const size_t n) { return hipMalloc(x, n); }, free_device);
#ifdef __HIP_PLATFORM_AMD__
    // Two families. Coarse-grained: the GPU caches it, and the CPU sees the writes once the kernel is over. Fine-grained: both see
    // them while it runs, so the L2 of the GPU cannot keep it. That is what DEVICE_COHERENT and DEVICE_UNCACHED say in Vulkan.
    // The CPU could write in the memory of the GPU on some machines (large BAR), but nothing promises it: not used.
    // There is no write-combined memory: hip_runtime_api.h says that this flag does nothing on AMD.
    const auto device_memory = [&](const char* const call, const unsigned flags)
    {
        add(call, vram, "local bypass", [flags](void** const x, const size_t n) { return hipExtMallocWithFlags(x, n, flags); },
            free_device);
    };
    const auto host_memory = [&](const char* const call, const char* const like, const unsigned flags)
    { add(call, ram, like, [flags](void** const x, const size_t n) { return hipHostMalloc(x, n, flags); }, free_host); };
    device_memory("hipExtMallocWithFlags(Finegrained)", hipDeviceMallocFinegrained);
    device_memory("hipExtMallocWithFlags(Uncached)", hipDeviceMallocUncached);
    host_memory("hipHostMalloc(NonCoherent)", "visible coherent cached", hipHostMallocNonCoherent);
    host_memory("hipHostMalloc(Coherent)", "visible coherent cached bypass", hipHostMallocCoherent);
    host_memory("hipHostMalloc(Uncached)", "visible coherent cached bypass", hipHostMallocUncached);
    if (attribute(hipDeviceAttributeManagedMemory))
    {
        add("hipMallocManaged", ram, "visible coherent cached bypass",
            [](void** const x, const size_t n) { return hipMallocManaged(x, n, hipMemAttachGlobal); }, free_device);
        add("hipMallocManaged + SetCoarseGrain", ram, "visible coherent cached",
            [device](void** const x, const size_t n)
            {
                const hipError_t e = hipMallocManaged(x, n, hipMemAttachGlobal);
                return e == hipSuccess ? hipMemAdvise(*x, n, hipMemAdviseSetCoarseGrain, device) : e;
            },
            free_device);
    }
#else
    const std::string local = p.integrated ? "local " : "";
    add("hipHostMalloc", ram, (local + "visible coherent cached").c_str(),
        [](void** const x, const size_t n) { return hipHostMalloc(x, n, hipHostMallocDefault); }, free_host);
    add("hipHostMalloc(WriteCombined)", ram, (local + "visible coherent").c_str(),
        [](void** const x, const size_t n) { return hipHostMalloc(x, n, hipHostMallocWriteCombined); }, free_host);
    if (attribute(hipDeviceAttributeManagedMemory))
        add("hipMallocManaged", vram,
            attribute(hipDeviceAttributeConcurrentManagedAccess) ? "local visible coherent cached" : "local visible cached",
            [](void** const x, const size_t n) { return hipMallocManaged(x, n, hipMemAttachGlobal); }, free_device);
#endif
    return all;
}
}
}
