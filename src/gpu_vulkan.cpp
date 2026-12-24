#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <vulkan/vulkan.h>

#include "gpu_device.hpp"
#include "shaders/chase_spv.hpp"
#include "shaders/compute_spv.hpp"
#include "shaders/load_spv.hpp"
#include "shaders/message_spv.hpp"
#include "shaders/window_spv.hpp"

namespace uma_bench
{
namespace
{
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

std::vector<Gpu_info>
list()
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

class Vulkan_device final : public Gpu_device
{
    struct Slot
    {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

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
    VkPipeline pipelines[gpu_kernel_count] = {}; // indexed by Gpu_kernel
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    Slot slots[in_flight];
    uint64_t origin = 0; // ticks: the start of the first launch

  public:
    ~Vulkan_device() override
    {
        if (!device) return;
        vkDeviceWaitIdle(device);
        for (const auto& s : slots)
            vkDestroyFence(device, s.fence, nullptr);
        vkDestroyQueryPool(device, queries, nullptr);
        vkDestroyCommandPool(device, command_pool, nullptr);
        for (const auto p : pipelines)
            vkDestroyPipeline(device, p, nullptr);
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
            if (info.index != wanted.index || info.name != wanted.name) continue;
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
        size_t heap = 0;
        for (const auto& t : info.memory_types)
            if (o.memory_type < 0 ? t.device_local : o.memory_type == t.index) heap = std::max(heap, t.heap_bytes);
        plan(o, p.limits.maxStorageBufferRange, heap, p.limits.maxComputeWorkGroupCount[0]);

        VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        buffer_info.size = bytes * parts;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; // see upload()
        check(vkCreateBuffer(device, &buffer_info, nullptr, &buffer), "vkCreateBuffer()");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(device, buffer, &needs);
        choose_memory(o, [&](const Gpu_memory_type& t) { return (needs.memoryTypeBits & (1u << t.index)) != 0; });
        VkMemoryAllocateInfo alloc{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = needs.size;
        alloc.memoryTypeIndex = (uint32_t)type.index;
        check(vkAllocateMemory(device, &alloc, nullptr, &memory), "vkAllocateMemory()");
        check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory()");
        describe_buffer();
    }

    void* map() override
    {
        void* mapped = nullptr;
        check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory()");
        return mapped;
    }

    void unmap() override { vkUnmapMemory(device, memory); }

    void flush() override // the caches of the CPU count if the memory is not coherent
    {
        const VkMappedMemoryRange range = whole();
        if (!type.host_coherent) check(vkFlushMappedMemoryRanges(device, 1, &range), "vkFlushMappedMemoryRanges()");
    }

    void invalidate() override
    {
        const VkMappedMemoryRange range = whole();
        if (!type.host_coherent) check(vkInvalidateMappedMemoryRanges(device, 1, &range), "vkInvalidateMappedMemoryRanges()");
    }

    // In a memory that the CPU can write, which the GPU then copies.
    bool upload(const size_t size, const std::function<void(void*)>& fill) override
    {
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

  private:
    VkMappedMemoryRange whole() const
    {
        VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;
        return range;
    }

    void describe_buffer()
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

        const VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Kernel_args) };
        VkPipelineLayoutCreateInfo layout_info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout()");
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

  public:
    void prepare(const Gpu_kernel k) override
    {
#define BUILD(shader, ...) build_pipeline(shaders::shader##_spv, sizeof(shaders::shader##_spv), __VA_ARGS__)
        const auto build = [&]
        {
            switch (k)
            {
                case Gpu_kernel::READ:
                case Gpu_kernel::WRITE:
                case Gpu_kernel::COPY:
                    return BUILD(load, (uint32_t)k - (uint32_t)Gpu_kernel::READ);
                case Gpu_kernel::WINDOW_READ:
                case Gpu_kernel::WINDOW_WRITE:
                    return BUILD(window, (uint32_t)k - (uint32_t)Gpu_kernel::WINDOW_READ);
                case Gpu_kernel::CHASE:
                    return BUILD(chase, {});
                case Gpu_kernel::COMPUTE:
                    return BUILD(compute, {});
                default:
                    return BUILD(message, (uint32_t)k - (uint32_t)Gpu_kernel::MESSAGE_VOLATILE);
            }
        };
#undef BUILD
        if (!pipelines[(size_t)k]) pipelines[(size_t)k] = build();
    }

    void record(const size_t slot, const Gpu_kernel kernel, const Kernel_args& args, const uint32_t launched) override
    {
        const VkCommandBuffer c = slots[slot].commands;
        const uint32_t query = 2 * (uint32_t)slot;
        const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(c, &begin), "vkBeginCommandBuffer()");
        if (is_message(kernel)) // the CPU measures it, and nothing comes before it
        {
            bind(c, kernel, args);
            vkCmdDispatch(c, launched, 1, 1);
            check(vkEndCommandBuffer(c), "vkEndCommandBuffer()");
            return;
        }
        vkCmdResetQueryPool(c, queries, query, 2);
        // the previous launch must be over before this one starts, and before the clock is read
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        bind(c, kernel, args);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, query);
        // Asahi's driver writes a time at the end of a block of commands: without this barrier, the launch would be in
        // the same block, and the first time would be read after it
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        vkCmdDispatch(c, launched, 1, 1);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, query + 1);
        // the CPU may read the result once the fence is signalled
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
        check(vkEndCommandBuffer(c), "vkEndCommandBuffer()");
    }

    void submit(const size_t slot) override
    {
        VkSubmitInfo info{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        info.commandBufferCount = 1;
        info.pCommandBuffers = &slots[slot].commands;
        check(vkQueueSubmit(queue, 1, &info, slots[slot].fence), "vkQueueSubmit()");
    }

    bool over(const size_t slot) override { return vkGetFenceStatus(device, slots[slot].fence) == VK_SUCCESS; }

    bool finish(const size_t slot) override
    {
        const VkResult r = vkWaitForFences(device, 1, &slots[slot].fence, VK_TRUE, timeout_ns);
        if (r == VK_TIMEOUT) return false;
        check(r, "vkWaitForFences()");
        check(vkResetFences(device, 1, &slots[slot].fence), "vkResetFences()");
        return true;
    }

    Pass times(const size_t slot, const bool first) override
    {
        uint64_t t[2];
        check(vkGetQueryPoolResults(device, queries, 2 * (uint32_t)slot, 2, sizeof(t), t, sizeof(t[0]),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults()");
        if (first) origin = t[0];
        const uint64_t mask = info.timestamp_bits >= 64 ? ~0ull : (1ull << info.timestamp_bits) - 1;
        const double tick = info.timestamp_period * 1e-9; // the counter wraps: only differences make sense
        return { (double)((t[0] - origin) & mask) * tick, (double)((t[1] - t[0]) & mask) * tick };
    }

  private:
    void bind(const VkCommandBuffer c, const Gpu_kernel kernel, const Kernel_args& args) const
    {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[(size_t)kernel]);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(c, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
    }
};

std::unique_ptr<Gpu_device>
open(const Gpu_info& wanted, const Gpu_options& options)
{
    auto device = std::make_unique<Vulkan_device>();
    device->open(wanted, options.memory_type);
    device->allocate(options);
    return device;
}
}

const Gpu_module&
vulkan_module()
{
    static const Gpu_module module{ Gpu_module::current, list, open };
    return module;
}
}
