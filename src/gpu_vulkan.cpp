#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <vulkan/vulkan.h>

#include "chain.hpp"
#include "clock.hpp"
#include "gpu_common.hpp"
#include "shaders/chase_spv.hpp"
#include "shaders/compute_spv.hpp"
#include "shaders/load_spv.hpp"
#include "shaders/message_spv.hpp"
#include "shaders/window_spv.hpp"
#include "uma_bench/results.hpp"

namespace uma_bench
{
namespace
{
constexpr uint32_t group_size = 64; // local_size_x of the shaders
constexpr size_t vec4_size = 16;    // what a thread reads or writes at a time
constexpr size_t in_flight = 4;     // launches queued at the same time, each one on its part of the memory
constexpr uint64_t timeout_ns = 20'000'000'000;

void
check(const VkResult r, const char* const what)
{
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan: ") + what + " failed (" + std::to_string(r) + ")");
}

constexpr VkMemoryPropertyFlags common_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkMemoryPropertyFlags amd_flags =
  VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
constexpr VkMemoryPropertyFlags nvidia_flags = VK_MEMORY_PROPERTY_RDMA_CAPABLE_BIT_NV;

struct Instance
{
    VkInstance handle = VK_NULL_HANDLE;

    Instance()
    {
        VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        app.pApplicationName = "uma_bench";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        info.pApplicationInfo = &app;
        check(vkCreateInstance(&info, nullptr, &handle), "vkCreateInstance()");
    }
    ~Instance() { vkDestroyInstance(handle, nullptr); }
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    std::vector<VkPhysicalDevice> devices() const
    {
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(handle, &n, nullptr), "vkEnumeratePhysicalDevices()");
        std::vector<VkPhysicalDevice> v(n);
        if (n) check(vkEnumeratePhysicalDevices(handle, &n, v.data()), "vkEnumeratePhysicalDevices()");
        return v;
    }
};

std::vector<VkQueueFamilyProperties>
queue_families(const VkPhysicalDevice device)
{
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &n, nullptr);
    std::vector<VkQueueFamilyProperties> v(n);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &n, v.data());
    return v;
}

// The family for the kernels: one that only computes if there is one. Returns -1 if none can compute.
int
compute_family(const std::vector<VkQueueFamilyProperties>& families)
{
    int found = -1;
    for (size_t i = 0; i < families.size(); i++)
    {
        const VkQueueFlags f = families[i].queueFlags;
        if (!(f & VK_QUEUE_COMPUTE_BIT)) continue;
        if (!(f & VK_QUEUE_GRAPHICS_BIT)) return (int)i;
        if (found < 0) found = (int)i;
    }
    return found;
}

Gpu_info
describe(const VkPhysicalDevice device, const int index)
{
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> extensions(n);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &n, extensions.data());
    const auto has = [&](const char* const name)
    {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const auto& e) { return !std::strcmp(e.extensionName, name); });
    };

    VkPhysicalDeviceSubgroupProperties subgroup{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
    VkPhysicalDeviceDrmPropertiesEXT drm{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT };
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
    VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    properties.pNext = &subgroup;
    const bool has_drm = has(VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    const bool has_pci = has(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    const auto add = [&](auto& s)
    {
        s.pNext = properties.pNext;
        properties.pNext = &s;
    };
    if (has(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)) add(driver);
    if (has_drm) add(drm);
    if (has_pci) add(pci);
    vkGetPhysicalDeviceProperties2(device, &properties);

    Gpu_info g;
    const VkPhysicalDeviceProperties& p = properties.properties;
    g.index = index;
    g.name = p.deviceName;
    g.driver = driver.driverName;
    if (driver.driverInfo[0]) g.driver += std::string(", ") + driver.driverInfo;
    g.integrated = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    g.vendor_id = p.vendorID;
    g.device_id = p.deviceID;
    g.subgroup_size = subgroup.subgroupSize;
    if (has_drm && drm.hasRender) g.render_node = "renderD" + std::to_string(drm.renderMinor);
    if (has_pci)
    {
        char text[32];
        std::snprintf(text, sizeof(text), "%04x:%02x:%02x.%01x", pci.pciDomain, pci.pciBus, pci.pciDevice,
                      pci.pciFunction);
        g.pci = text;
    }
    const auto families = queue_families(device);
    const int family = compute_family(families);
    g.compute_queue = family >= 0 && !(families[(size_t)family].queueFlags & VK_QUEUE_GRAPHICS_BIT);
    g.timestamp_period = p.limits.timestampPeriod;
    g.timestamp_bits = family >= 0 ? families[(size_t)family].timestampValidBits : 0;

    // the memories with a flag of AMD or NVIDIA need a feature: see open()
    VkPhysicalDeviceCoherentMemoryFeaturesAMD amd{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD };
    VkPhysicalDeviceExternalMemoryRDMAFeaturesNV nvidia{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_RDMA_FEATURES_NV };
    VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    if (has(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME)) features.pNext = &amd;
    if (has(VK_NV_EXTERNAL_MEMORY_RDMA_EXTENSION_NAME))
    {
        nvidia.pNext = features.pNext;
        features.pNext = &nvidia;
    }
    if (features.pNext) vkGetPhysicalDeviceFeatures2(device, &features);
    const VkMemoryPropertyFlags usable =
      common_flags | (amd.deviceCoherentMemory ? amd_flags : 0) | (nvidia.externalMemoryRDMA ? nvidia_flags : 0);

    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(device, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
    {
        const VkMemoryPropertyFlags f = memory.memoryTypes[i].propertyFlags;
        Gpu_memory_type t;
        t.index = (int)i;
        t.heap_bytes = memory.memoryHeaps[memory.memoryTypes[i].heapIndex].size;
        t.device_local = f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        t.host_visible = f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        t.host_coherent = f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        t.host_cached = f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        t.flags = f;
        t.device_coherent = f & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;
        t.device_uncached = f & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
        t.rdma_capable = f & VK_MEMORY_PROPERTY_RDMA_CAPABLE_BIT_NV;
        t.ordinary = !(f & ~common_flags);
        t.usable = !(f & ~usable);
        g.memory_types.push_back(t);
    }
    return g;
}

bool
is_usable(const VkPhysicalDevice device)
{
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(device, &p);
    return p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && p.apiVersion >= VK_API_VERSION_1_1 &&
           compute_family(queue_families(device)) >= 0;
}

// The message must leave the core now, also from the write buffers of a memory that the CPU does not cache.
inline void
push_out()
{
#if defined(__aarch64__)
    asm volatile("dsb st" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

struct Push
{
    uint32_t n;          // vec4 to go over; for message.comp, where to answer
    uint32_t iterations; // of compute.comp; for window.comp, vec4 that each thread touches; for chase.comp, reads; for
                         // message.comp, looks before giving up
    uint32_t base;       // of load.comp: where the part starts, in vec4
};
}

std::vector<Gpu_info>
list_gpus()
{
    std::vector<Gpu_info> v;
    std::unique_ptr<Instance> instance;
    try
    {
        instance.reset(new Instance);
    }
    catch (const std::runtime_error&) // no driver on this machine
    {
        return v;
    }
    for (const VkPhysicalDevice d : instance->devices())
        if (is_usable(d)) v.push_back(describe(d, (int)v.size()));
    return v;
}

const char*
to_string(const Gpu_op op)
{
    return gpu_op_name(op);
}

Traffic
expected_traffic(const Gpu_op op, const double bytes)
{
    return gpu_traffic(op, bytes);
}

struct Gpu::Impl
{
    struct Slot
    {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

    Gpu_info info;
    Gpu_memory_type type;
    size_t bytes = 0; // of a part
    size_t parts = 1; // one after the other in the buffer; launch i goes over part i % parts
    uint32_t groups = 0;
    uint32_t iterations = 1000;
    size_t window = 0;  // bytes, 0: none
    uint32_t steps = 0; // vec4 that each thread touches in the window
    uint32_t reads = 0; // of the next passes, which follow the chain; 0: ordinary passes
    size_t chain = 0;   // bytes that a chain covers, instead of the data of the other kernels

    Instance instance;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipelines[4] = {};        // indexed by Gpu_op
    VkPipeline window_pipelines[2] = {}; // READ and WRITE in a window
    VkPipeline chase_pipeline = VK_NULL_HANDLE;
    VkPipeline message_pipelines[3] = {}; // see OP in message.comp
    int looks_with = -1;                  // the one of them that works in this memory; -1: not known yet
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    Slot slots[in_flight];

    ~Impl()
    {
        if (!device) return;
        vkDeviceWaitIdle(device);
        for (const auto& s : slots)
            vkDestroyFence(device, s.fence, nullptr);
        vkDestroyQueryPool(device, queries, nullptr);
        vkDestroyCommandPool(device, command_pool, nullptr);
        for (const auto p : pipelines)
            vkDestroyPipeline(device, p, nullptr);
        for (const auto p : window_pipelines)
            vkDestroyPipeline(device, p, nullptr);
        for (const auto p : message_pipelines)
            vkDestroyPipeline(device, p, nullptr);
        vkDestroyPipeline(device, chase_pipeline, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
        vkDestroyDevice(device, nullptr);
    }

    // 'memory_type': see Gpu_options. Its flags may need an extension, which is only enabled then: the other memories are
    // measured on a device without it.
    void open(const Gpu_info& wanted, const int memory_type)
    {
        int index = 0;
        for (const VkPhysicalDevice d : instance.devices())
        {
            if (!is_usable(d)) continue;
            info = describe(d, index++);
            if (info.index != wanted.index) continue;
            if (info.name != wanted.name) break;
            physical = d;
            break;
        }
        if (!physical) throw std::runtime_error("the GPU '" + wanted.name + "' is not there any more");
        if (!info.timestamp_bits) throw std::runtime_error("the GPU '" + info.name + "' cannot time its kernels");

        const float priority = 1.f;
        VkDeviceQueueCreateInfo queue_info{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        queue_info.queueFamilyIndex = (uint32_t)compute_family(queue_families(physical));
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        unsigned flags = 0;
        for (const auto& t : info.memory_types)
            if (t.index == memory_type && t.usable) flags = t.flags;
        VkPhysicalDeviceCoherentMemoryFeaturesAMD amd{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD };
        amd.deviceCoherentMemory = VK_TRUE;
        VkPhysicalDeviceExternalMemoryRDMAFeaturesNV nvidia{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_RDMA_FEATURES_NV };
        nvidia.externalMemoryRDMA = VK_TRUE;
        std::vector<const char*> extensions;
        if (flags & amd_flags)
        {
            extensions.push_back(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
            device_info.pNext = &amd;
        }
        if (flags & nvidia_flags)
        {
            extensions.push_back(VK_NV_EXTERNAL_MEMORY_RDMA_EXTENSION_NAME);
            nvidia.pNext = const_cast<void*>(device_info.pNext);
            device_info.pNext = &nvidia;
        }
        device_info.enabledExtensionCount = (uint32_t)extensions.size();
        device_info.ppEnabledExtensionNames = extensions.data();
        check(vkCreateDevice(physical, &device_info, nullptr, &device), "vkCreateDevice()");
        vkGetDeviceQueue(device, queue_info.queueFamilyIndex, 0, &queue);

        VkCommandPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = queue_info.queueFamilyIndex;
        check(vkCreateCommandPool(device, &pool_info, nullptr, &command_pool), "vkCreateCommandPool()");
        VkCommandBuffer commands[in_flight];
        VkCommandBufferAllocateInfo alloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        alloc.commandPool = command_pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = in_flight;
        check(vkAllocateCommandBuffers(device, &alloc, commands), "vkAllocateCommandBuffers()");
        const VkFenceCreateInfo fence_info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        for (size_t i = 0; i < in_flight; i++)
        {
            slots[i].commands = commands[i];
            check(vkCreateFence(device, &fence_info, nullptr, &slots[i].fence), "vkCreateFence()");
        }
        VkQueryPoolCreateInfo query_info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query_info.queryCount = 2 * in_flight;
        check(vkCreateQueryPool(device, &query_info, nullptr, &queries), "vkCreateQueryPool()");
    }

    void allocate(const Gpu_options& o)
    {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(physical, &p);
        // whole vec4, the same number in both halves
        bytes = std::min<size_t>(o.bytes, p.limits.maxStorageBufferRange) / 4096 * 4096;
        if (!bytes) throw std::invalid_argument("Gpu: the memory must be at least 4096 bytes");
        size_t heap = 0;
        for (const auto& t : info.memory_types)
            if (o.memory_type < 0 ? t.device_local : o.memory_type == t.index) heap = std::max(heap, t.heap_bytes);
        const size_t room = std::min<size_t>(p.limits.maxStorageBufferRange, heap / 4) / bytes;
        parts = std::clamp<size_t>(std::min<size_t>(o.parts, room), 1, in_flight);
        groups = std::min(o.groups, p.limits.maxComputeWorkGroupCount[0]);
        if (!groups) throw std::invalid_argument("Gpu: 0 work groups");

        VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        buffer_info.size = bytes * parts;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; // see upload()
        check(vkCreateBuffer(device, &buffer_info, nullptr, &buffer), "vkCreateBuffer()");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(device, buffer, &needs);
        int best = -1, best_score = -1;
        for (const auto& t : info.memory_types)
        {
            if (!(needs.memoryTypeBits & (1u << t.index))) continue;
            if (o.memory_type < 0 ? !t.ordinary : o.memory_type != t.index || !t.usable) continue;
            const int score = 4 * t.device_local + 2 * (t.host_visible && t.host_coherent) + !t.host_cached;
            if (score > best_score)
            {
                best = t.index;
                best_score = score;
            }
        }
        if (best < 0) throw std::invalid_argument("Gpu: no usable memory of type " + std::to_string(o.memory_type));
        type = info.memory_types[(size_t)best];
        VkMemoryAllocateInfo alloc{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = needs.size;
        alloc.memoryTypeIndex = (uint32_t)best;
        check(vkAllocateMemory(device, &alloc, nullptr, &memory), "vkAllocateMemory()");
        check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory()");
    }

    // Memory that the CPU can write, mapped. The caches of the CPU count if it is not coherent.
    void* map() const
    {
        void* mapped = nullptr;
        check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory()");
        return mapped;
    }

    VkMappedMemoryRange whole() const
    {
        VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;
        return range;
    }

    // 'fill' writes the first 'size' bytes. Directly if the CPU can, or else in another memory that the GPU then copies.
    // Returns false if there is no such memory.
    template<typename Fill>
    bool upload(const size_t size, const Fill& fill)
    {
        if (type.host_visible)
        {
            fill(map());
            const VkMappedMemoryRange range = whole();
            if (!type.host_coherent) check(vkFlushMappedMemoryRanges(device, 1, &range), "vkFlushMappedMemoryRanges()");
            vkUnmapMemory(device, memory);
            return true;
        }
        struct Staging
        {
            VkDevice device;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            ~Staging()
            {
                vkDestroyBuffer(device, buffer, nullptr);
                vkFreeMemory(device, memory, nullptr);
            }
        } staging{ device };
        VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        buffer_info.size = size;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        check(vkCreateBuffer(device, &buffer_info, nullptr, &staging.buffer), "vkCreateBuffer()");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(device, staging.buffer, &needs);
        VkMemoryAllocateInfo alloc{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = needs.size;
        const auto usable = std::find_if(info.memory_types.begin(), info.memory_types.end(), [&](const Gpu_memory_type& t)
                                         { return t.ordinary && t.host_visible && t.host_coherent && needs.memoryTypeBits & (1u << t.index); });
        if (usable == info.memory_types.end()) return false;
        alloc.memoryTypeIndex = (uint32_t)usable->index;
        check(vkAllocateMemory(device, &alloc, nullptr, &staging.memory), "vkAllocateMemory()");
        check(vkBindBufferMemory(device, staging.buffer, staging.memory, 0), "vkBindBufferMemory()");
        void* mapped = nullptr;
        check(vkMapMemory(device, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory()");
        fill(mapped);

        const VkCommandBuffer c = slots[0].commands;
        const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(c, &begin), "vkBeginCommandBuffer()");
        const VkBufferCopy all{ 0, 0, size };
        vkCmdCopyBuffer(c, staging.buffer, buffer, 1, &all);
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
        check(vkEndCommandBuffer(c), "vkEndCommandBuffer()");
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &c;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit()");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle()"); // before the staging memory goes away
        return true;
    }

    void build_pipelines()
    {
        VkDescriptorSetLayoutBinding binding{};
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        set_info.bindingCount = 1;
        set_info.pBindings = &binding;
        check(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout), "vkCreateDescriptorSetLayout()");
        const VkDescriptorPoolSize size{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
        VkDescriptorPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool()");
        VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool = descriptor_pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &set_layout;
        check(vkAllocateDescriptorSets(device, &alloc, &set), "vkAllocateDescriptorSets()");
        const VkDescriptorBufferInfo range{ buffer, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = set;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &range;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        const VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push) };
        VkPipelineLayoutCreateInfo layout_info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout()");

        for (const Gpu_op op : { Gpu_op::READ, Gpu_op::WRITE, Gpu_op::COPY })
            pipelines[(size_t)op] = build_pipeline(shaders::load_spv, sizeof(shaders::load_spv), (uint32_t)op);
        pipelines[(size_t)Gpu_op::COMPUTE] =
          build_pipeline(shaders::compute_spv, sizeof(shaders::compute_spv));
    }

    // Apart, for the first window only: if a driver fails on this shader, the other loads still work.
    void build_window_pipelines()
    {
        for (const Gpu_op op : { Gpu_op::READ, Gpu_op::WRITE })
            if (!window_pipelines[(size_t)op])
                window_pipelines[(size_t)op] = build_pipeline(shaders::window_spv, sizeof(shaders::window_spv), (uint32_t)op);
    }

    // 'op': value of the constant OP of the shader, if it has one.
    VkPipeline build_pipeline(const unsigned char* const code, const size_t size, const std::optional<uint32_t> op = {}) const
    {
        VkShaderModuleCreateInfo module_info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        module_info.codeSize = size;
        module_info.pCode = (const uint32_t*)code;
        VkShaderModule module;
        check(vkCreateShaderModule(device, &module_info, nullptr, &module), "vkCreateShaderModule()");
        const uint32_t constant = op.value_or(0);
        const VkSpecializationMapEntry entry{ 0, 0, sizeof(constant) };
        const VkSpecializationInfo constants{ 1, &entry, sizeof(constant), &constant };
        VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = op ? &constants : nullptr;
        info.layout = pipeline_layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        check(r, "vkCreateComputePipelines()");
        return pipeline;
    }

    bool in_window(const Gpu_op op) const { return window && (op == Gpu_op::READ || op == Gpu_op::WRITE); }

    void record(const size_t slot, const Gpu_op op)
    {
        const VkCommandBuffer c = slots[slot].commands;
        const uint32_t query = 2 * (uint32_t)slot;
        const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(c, &begin), "vkBeginCommandBuffer()");
        vkCmdResetQueryPool(c, queries, query, 2);
        // the previous launch must be over before this one starts, and before the clock is read
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        const bool small = in_window(op);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                          reads ? chase_pipeline : (small ? window_pipelines : pipelines)[(size_t)op]);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        const Push push{ (uint32_t)((small ? window : bytes) / vec4_size),
                         reads ? reads : small ? steps : iterations,
                         (uint32_t)(slot % parts * (bytes / vec4_size)) };
        vkCmdPushConstants(c, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, query);
        // Asahi's driver writes a time at the end of a block of commands: without this barrier, the launch would be in
        // the same block, and the first time would be read after it
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        vkCmdDispatch(c, reads ? 1 : groups, 1, 1);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, query + 1);
        // the CPU may read the result once the fence is signalled
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
        check(vkEndCommandBuffer(c), "vkEndCommandBuffer()");
    }

    // The CPU and message.comp answer each other. No value if one of them does not see the messages of the other.
    std::optional<double> exchange(const uint32_t op, volatile uint32_t* const data)
    {
        constexpr uint32_t answer = 64;      // index: 256 bytes further, another line in any cache
        constexpr uint32_t looks = 1u << 20; // of the GPU, a fraction of a second
        constexpr uint32_t stop = 0xffffffff;
        constexpr double warm_up = 20e-3; // seconds, for the clock of the GPU to rise
        constexpr int batches = 15, round_trips = 200;

        if (!message_pipelines[op])
            message_pipelines[op] = build_pipeline(shaders::message_spv, sizeof(shaders::message_spv), op);
        data[0] = 0;
        data[answer] = 0;
        push_out();
        chain = 1; // the data of the other kernels is gone

        const VkCommandBuffer c = slots[0].commands;
        const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(c, &begin), "vkBeginCommandBuffer()");
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, message_pipelines[op]);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        const Push push{ answer, looks, 0 };
        vkCmdPushConstants(c, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(c, 1, 1, 1);
        check(vkEndCommandBuffer(c), "vkEndCommandBuffer()");
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &c;
        check(vkQueueSubmit(queue, 1, &submit, slots[0].fence), "vkQueueSubmit()");

        uint32_t v = 0;
        const auto answered = [&] // v + 1: the GPU has seen v
        {
            for (uint32_t i = 1; data[answer] != v + 1; i++)
                if (i % 4096 == 0 && vkGetFenceStatus(device, slots[0].fence) == VK_SUCCESS) return data[answer] == v + 1;
            return true;
        };
        const auto batch = [&]
        {
            for (int i = 0; i < round_trips; i++)
            {
                data[0] = ++v;
                push_out();
                if (!answered()) return false;
            }
            return true;
        };
        std::vector<double> times;
        bool works = answered();
        for (const double start = now_s(); works && now_s() < start + warm_up;)
            works = batch();
        while (works && times.size() < batches)
        {
            const double start = now_s();
            works = batch();
            times.push_back((now_s() - start) / (2. * round_trips));
        }
        data[0] = stop;
        push_out();
        check(vkWaitForFences(device, 1, &slots[0].fence, VK_TRUE, timeout_ns), "vkWaitForFences()");
        check(vkResetFences(device, 1, &slots[0].fence), "vkResetFences()");
        if (!works) return {};
        return median(times);
    }

    Run execute(const Gpu_op op, const size_t passes, const double seconds)
    {
        if (chain && !reads) // the other kernels need their data back
        {
            chain = 0;
            execute(Gpu_op::WRITE, parts, 0.);
        }
        for (size_t s = 0; s < in_flight; s++)
            record(s, op);
        const uint64_t mask = info.timestamp_bits >= 64 ? ~0ull : (1ull << info.timestamp_bits) - 1;
        uint64_t origin = 0;
        std::vector<Pass> done;
        const auto collect = [&](const size_t slot)
        {
            const VkResult r = vkWaitForFences(device, 1, &slots[slot].fence, VK_TRUE, timeout_ns);
            if (r == VK_TIMEOUT)
                throw std::runtime_error(std::string("the GPU kernel '") + gpu_op_name(op) +
                                         "' is still running after " + std::to_string(timeout_ns / 1'000'000'000) +
                                         " s");
            check(r, "vkWaitForFences()");
            check(vkResetFences(device, 1, &slots[slot].fence), "vkResetFences()");
            uint64_t t[2];
            check(vkGetQueryPoolResults(device, queries, 2 * (uint32_t)slot, 2, sizeof(t), t, sizeof(t[0]),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                  "vkGetQueryPoolResults()");
            if (done.empty()) origin = t[0];
            const double tick = info.timestamp_period * 1e-9; // the counter wraps: only differences make sense
            done.push_back({ (double)((t[0] - origin) & mask) * tick, (double)((t[1] - t[0]) & mask) * tick });
        };
        const double begin = now_s();
        size_t submitted = 0;
        while (passes ? submitted < passes : now_s() < begin + seconds)
        {
            const size_t slot = submitted % in_flight;
            if (submitted >= in_flight) collect(slot);
            VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &slots[slot].commands;
            check(vkQueueSubmit(queue, 1, &submit, slots[slot].fence), "vkQueueSubmit()");
            submitted++;
        }
        while (done.size() < submitted)
            collect(done.size() % in_flight);

        Run r;
        r.seconds = done.back().start + done.back().seconds;
        const double touched = in_window(op) ? (double)groups * group_size * steps * vec4_size : (double)bytes;
        if (op != Gpu_op::COMPUTE) r.bytes = touched * (double)done.size();
        r.passes.push_back(std::move(done));
        return r;
    }
};

Gpu::Gpu(const Gpu_info& info, const Gpu_options& options)
  : impl(new Impl)
{
    impl->open(info, options.memory_type);
    impl->allocate(options);
    impl->build_pipelines();
    impl->execute(Gpu_op::WRITE, impl->parts, 0.); // the memory now exists, with data that does not compress

    // Launches that wait in a queue follow each other closely, at least sometimes: other programs may use the GPU
    // between two of them. If a duration never comes near the time from one start to the next, the durations are wrong,
    // and so would be every result. Very short launches are left out: the time between two of them does count.
    const std::vector<Pass> passes = impl->execute(Gpu_op::WRITE, 30, 0.).passes[0];
    std::vector<double> durations, periods;
    for (size_t i = 1; i < passes.size(); i++)
    {
        durations.push_back(passes[i].seconds);
        periods.push_back(passes[i].start - passes[i - 1].start);
    }
    const double closest = *std::min_element(periods.begin(), periods.end());
    if (closest > 0.25e-3 && median(durations) < closest / 4.)
        throw std::runtime_error("the driver of the GPU '" + impl->info.name + "' does not time its kernels correctly");
}

Gpu::~Gpu() = default;

Run
Gpu::run(const Gpu_op op, const size_t passes)
{
    if (!passes) throw std::invalid_argument("Gpu::run: 0 passes");
    return impl->execute(op, passes, 0.);
}

Run
Gpu::run_for(const Gpu_op op, const double seconds)
{
    if (!(seconds > 0.)) throw std::invalid_argument("Gpu::run_for: the duration must be positive");
    return impl->execute(op, 0, seconds);
}

void
Gpu::set_window(const size_t window, const size_t laps)
{
    const size_t block = group_size * vec4_size; // what a group touches at a time
    const size_t rounded = (window + block - 1) / block * block;
    if (rounded > all_bytes()) throw std::invalid_argument("Gpu::set_window: larger than the memory");
    if (window && !laps) throw std::invalid_argument("Gpu::set_window: 0 laps");
    if (window) impl->build_window_pipelines();
    const double per_thread = (double)rounded * (double)laps / ((double)impl->groups * (double)block);
    impl->window = rounded;
    impl->steps = 4 * (uint32_t)std::clamp(std::ceil(per_thread / 4.), 1., 1e8); // the shader reads four at a time
}

size_t
Gpu::window() const
{
    return impl->window;
}

std::optional<double>
Gpu::latency(const size_t window)
{
    const size_t links = window / link_size;
    if (links < 2 || window > all_bytes()) throw std::invalid_argument("Gpu::latency: no chain of this size");
    if (!impl->chase_pipeline)
        impl->chase_pipeline = impl->build_pipeline(shaders::chase_spv, sizeof(shaders::chase_spv));
    if (impl->chain != links * link_size)
    {
        constexpr size_t words = link_size / sizeof(uint32_t);
        const std::vector<uint32_t> next = random_cycle(links);
        const auto fill = [&](void* const mapped)
        {
            for (size_t i = 0; i < links; i++)
                ((uint32_t*)mapped)[i * words] = (uint32_t)(next[i] * words);
        };
        if (!impl->upload(links * link_size, fill)) return {};
        impl->chain = links * link_size;
    }
    // Two passes, the first one only fills the caches. The small caches may be emptied between them: enough turns for that
    // not to count. At most half a million reads, a fraction of a second: a driver stops a kernel that seems stuck.
    impl->reads = (uint32_t)std::clamp<size_t>(16 * links, 1u << 14, 1u << 19);
    Run r;
    try
    {
        r = impl->execute(Gpu_op::COMPUTE, 2, 0.);
    }
    catch (...)
    {
        impl->reads = 0;
        throw;
    }
    const double seconds = r.passes[0][1].seconds / impl->reads;
    impl->reads = 0;
    return seconds;
}

std::optional<double>
Gpu::message_time()
{
    if (!impl->type.host_visible || !impl->type.host_coherent) return {};
    struct Mapped
    {
        const Impl& impl;
        volatile uint32_t* const data = (volatile uint32_t*)impl.map();
        ~Mapped() { vkUnmapMemory(impl.device, impl.memory); }
    } const mapped{ *impl };
    for (const int op : { 0, 1, 2 }) // some caches of a GPU keep the old value, but not for all the ways to read it
    {
        if (impl->looks_with >= 0 && impl->looks_with != op) continue;
        const auto seconds = impl->exchange((uint32_t)op, mapped.data);
        if (!seconds) continue;
        impl->looks_with = op;
        return seconds;
    }
    return {};
}

std::string
Gpu::message_read() const
{
    const char* const names[] = { "volatile", "atomic", "non-temporal" };
    return impl->looks_with < 0 ? "" : names[impl->looks_with];
}

void
Gpu::set_compute_iterations(const uint32_t n)
{
    impl->iterations = std::max(1u, n);
}

uint32_t
Gpu::compute_iterations() const
{
    return impl->iterations;
}

bool
Gpu::verify()
{
    if (!impl->type.host_visible) return false;
    const float* const data = (const float*)impl->map();
    const size_t n = impl->bytes / 16, half = n / 2, parts = impl->parts;
    // the same formula as in shaders/load.comp; a prime step visits every group and every thread of a group
    const auto expected = [](const size_t i) { return (float)i * 1.0001f + 1.f; };
    std::string wrong;
    const auto compare = [&](const char* const op, const size_t to, const size_t from, const size_t count)
    {
        const VkMappedMemoryRange range = impl->whole();
        if (!impl->type.host_coherent)
            check(vkInvalidateMappedMemoryRanges(impl->device, 1, &range), "vkInvalidateMappedMemoryRanges()");
        for (size_t k = 0; k <= count && wrong.empty(); k += 997)
        {
            const size_t i = std::min(k, count - 1);
            const float got = data[4 * (to + i)], want = expected(from + i);
            if (std::fabs(got - want) > 1e-5f * want)
                wrong = std::string("the GPU kernel '") + op + "' wrote " + std::to_string(got) + " instead of " +
                        std::to_string(want) + " at index " + std::to_string(to + i);
        }
    };
    const size_t window = impl->window;
    const uint32_t steps = impl->steps;
    impl->window = 0;
    impl->execute(Gpu_op::WRITE, parts, 0.);
    compare("write", 0, 0, n * parts);
    impl->execute(Gpu_op::READ, parts, 0.);
    compare("read", 0, 0, n * parts); // must leave the memory as it was
    impl->execute(Gpu_op::COPY, parts, 0.);
    for (size_t p = 0; p < parts; p++)
        compare("copy", p * n + half, p * n, half);
    if (window) // the copy has changed the second half: a window that reaches it must put the right values back
    {
        impl->window = window;
        impl->steps = (uint32_t)((window / (group_size * vec4_size) + 3) / 4 * 4);
        impl->execute(Gpu_op::WRITE, 1, 0.);
        impl->execute(Gpu_op::READ, 1, 0.);
        compare("write in a window", 0, 0, window / vec4_size);
        impl->window = 0;
    }
    impl->execute(Gpu_op::WRITE, parts, 0.);
    impl->window = window;
    impl->steps = steps;
    vkUnmapMemory(impl->device, impl->memory);
    if (!wrong.empty()) throw std::runtime_error(wrong);
    return true;
}

const Gpu_info&
Gpu::info() const
{
    return impl->info;
}

size_t
Gpu::bytes() const
{
    return impl->bytes;
}

size_t
Gpu::all_bytes() const
{
    return impl->bytes * impl->parts;
}

const Gpu_memory_type&
Gpu::memory_type() const
{
    return impl->type;
}
}
