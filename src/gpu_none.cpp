// Used instead of gpu_vulkan.cpp when the library is built without Vulkan.
#include <stdexcept>

#include "gpu_common.hpp"

namespace uma_bench
{
struct Gpu::Impl
{
    Gpu_info info;
    Gpu_memory_type type;
};

std::vector<Gpu_info>
list_gpus()
{
    return {};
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

Gpu::Gpu(const Gpu_info&, const Gpu_options&)
{
    throw std::runtime_error("uma_bench was built without Vulkan (UMA_BENCH_VULKAN=OFF)");
}

Gpu::~Gpu() = default;

Run
Gpu::run(Gpu_op, size_t)
{
    return {};
}

Run
Gpu::run_for(Gpu_op, double)
{
    return {};
}

void
Gpu::set_window(size_t, size_t)
{
}

size_t
Gpu::window() const
{
    return 0;
}

std::optional<double>
Gpu::latency(size_t)
{
    return {};
}

std::optional<double>
Gpu::message_time()
{
    return {};
}

std::string
Gpu::message_read() const
{
    return {};
}

void
Gpu::set_compute_iterations(uint32_t)
{
}

uint32_t
Gpu::compute_iterations() const
{
    return 0;
}

bool
Gpu::verify()
{
    return false;
}

const Gpu_info&
Gpu::info() const
{
    return impl->info;
}

size_t
Gpu::bytes() const
{
    return 0;
}

size_t
Gpu::all_bytes() const
{
    return 0;
}

const Gpu_memory_type&
Gpu::memory_type() const
{
    return impl->type;
}
}
