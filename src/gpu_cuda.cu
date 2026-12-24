// The CUDA module, see gpu_cuda_hip.hpp.
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <string>

#define API(name) cuda##name
#define KERNEL_CODE __device__ inline
#define OUT_OF_MEMORY cudaErrorMemoryAllocation
using Properties = cudaDeviceProp;
using Status = cudaError_t;
using Stream = cudaStream_t;
using Event = cudaEvent_t;

using Vec4 = float4;
KERNEL_CODE Vec4
vec4(const float x, const float y, const float z, const float w)
{
    return make_float4(x, y, z, w);
}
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
KERNEL_CODE float
total(const Vec4 v)
{
    return v.x + v.y + v.z + v.w;
}

struct Volatile_look
{
    static KERNEL_CODE uint32_t read(uint32_t* const p) { return *(volatile uint32_t*)p; }
    static KERNEL_CODE void write(uint32_t* const p, const uint32_t v) { *(volatile uint32_t*)p = v; }
    static KERNEL_CODE void fence() { __threadfence_system(); }
};
struct Atomic_look : Volatile_look
{
    static KERNEL_CODE uint32_t read(uint32_t* const p) { return atomicCAS(p, 0xfffffffeu, 0xfffffffeu); } // see 'never'
};
// "Do not cache and fetch again": what CUDA has for a value that the CPU changes.
struct Non_temporal_look : Volatile_look
{
    static KERNEL_CODE uint32_t read(uint32_t* const p)
    {
        uint32_t v;
        asm volatile("ld.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
    }
    static KERNEL_CODE void write(uint32_t* const p, const uint32_t v)
    {
        asm volatile("st.wt.u32 [%0], %1;" ::"l"(p), "r"(v));
    }
};

#include "gpu_cuda_hip.hpp"

namespace uma_bench
{
namespace
{
std::string
api_version()
{
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    const auto text = [](const int v) { return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10); };
    return "CUDA " + text(runtime) + ", driver for CUDA " + text(driver);
}

// The runtime cannot ask for it, only the driver API below it can.
struct Rdma_memory
{
    size_t size = 0;
    CUmemGenericAllocationHandle handle = 0;

    CUresult allocate(const int device, void** const data, const size_t wanted)
    {
        CUmemAllocationProp p{};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = device;
        p.allocFlags.gpuDirectRDMACapable = 1;
        size_t page = 0;
        CUdeviceptr address = 0;
        CUresult r = cuMemGetAllocationGranularity(&page, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (r != CUDA_SUCCESS) return r;
        size = (wanted + page - 1) / page * page;
        if ((r = cuMemCreate(&handle, size, &p, 0)) != CUDA_SUCCESS) return r;
        CUmemAccessDesc access{};
        access.location = p.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if ((r = cuMemAddressReserve(&address, size, 0, 0, 0)) != CUDA_SUCCESS) return r;
        if ((r = cuMemMap(address, size, 0, handle, 0)) != CUDA_SUCCESS) return r;
        *data = (void*)address;
        return cuMemSetAccess(address, size, &access, 1);
    }

    void release(void* const data) const
    {
        cuMemUnmap((CUdeviceptr)data, size);
        cuMemAddressFree((CUdeviceptr)data, size);
        cuMemRelease(handle);
    }
};

std::vector<Memory_kind>
memory_kinds(const int device, const Properties& p)
{
    std::vector<Memory_kind> all;
    const size_t vram = p.totalGlobalMem, ram = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
    const auto add = [&](auto&&... a) { all.push_back(memory_kind(all, a...)); };
    // an integrated GPU has a single memory: with Vulkan too, all of it is then local to the GPU
    const std::string local = p.integrated ? "local " : "";
    const auto free_host = [](void* const x) { cudaFreeHost(x); };
    const auto free_device = [](void* const x) { cudaFree(x); };

    add("cudaMalloc", vram, "local", [](void** const x, const size_t n) { return cudaMalloc(x, n); }, free_device);
    add("cudaHostAlloc", ram, (local + "visible coherent cached").c_str(),
        [](void** const x, const size_t n) { return cudaHostAlloc(x, n, cudaHostAllocDefault); }, free_host);
    add("cudaHostAlloc(WriteCombined)", ram, (local + "visible coherent").c_str(),
        [](void** const x, const size_t n) { return cudaHostAlloc(x, n, cudaHostAllocWriteCombined); }, free_host);
    // Without this property (Jetson), the CPU must not touch it while a kernel runs
    if (p.managedMemory)
        add("cudaMallocManaged", vram, p.concurrentManagedAccess ? "local visible coherent cached" : "local visible cached",
            [](void** const x, const size_t n) { return cudaMallocManaged(x, n); }, free_device);
    int rdma = 0;
    if (cuDeviceGetAttribute(&rdma, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device) == CUDA_SUCCESS && rdma)
    {
        const auto memory = std::make_shared<Rdma_memory>();
        add("cuMemCreate(gpuDirectRDMACapable)", vram, "local rdma",
            [memory, device](void** const x, const size_t n)
            {
                const CUresult r = memory->allocate(device, x, n);
                return r == CUDA_SUCCESS                   ? cudaSuccess
                       : r == CUDA_ERROR_OUT_OF_MEMORY ? cudaErrorMemoryAllocation
                                                       : cudaErrorNotSupported;
            },
            [memory](void* const x) { memory->release(x); });
    }
    return all;
}
}
}
