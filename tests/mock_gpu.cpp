// A host-only backend to exercise dispatch scheduling, the real chase kernel and reporting in CI.
// Its timing has no performance meaning. The module lives outside the normal search path.
#include "chain.hpp"
#include "clock.hpp"
#include "gpu_device.hpp"
#include <chrono>
#include <thread>

#define KERNEL_CODE inline
using Vec4 = float;
inline float
vec4(float x, float, float, float)
{
    return x;
}
inline float
total(float x)
{
    return x;
}
#include "gpu_kernels.hpp"

namespace uma_bench
{
namespace
{
std::vector<Gpu_info>
list()
{
    // More than one launch. A kernel that restarts at zero would stop at the same link twice.
    static const bool covered = []
    {
        constexpr uint32_t links = Chase_plan::limit + 1, words = link_size / sizeof(uint32_t);
        std::vector<uint32_t> cycle(links * words);
        for (uint32_t i = 0; i < links; ++i)
            cycle[i * words] = ((i + 1) % links) * words;
        const Chase_plan plan(links);
        for (size_t launch = 1; launch <= plan.launches; ++launch)
        {
            kernels::chase(cycle.data(), { 0, plan.reads, 0 });
            if (cycle[1] != ((launch * plan.reads) % links) * words) return false;
        }
        return true;
    }();
    if (!covered) throw std::runtime_error("partial GPU traversal");
    Gpu_info g;
    g.name = "test";
    Gpu_memory_type m;
    m.host_visible = true;
    m.heap_bytes = 1u << 30;
    g.memory_types.push_back(m);
    return { g };
}

class Host final : public Gpu_device
{
    std::vector<uint32_t> data;
    Gpu_kernel kernel{};
    Kernel_args args{};
    Pass passes[in_flight];
    double origin = 0.;

  public:
    Host(const Gpu_info& g, const Gpu_options& options)
    {
        info = g;
        type = info.memory_types.front();
        plan(options, 1u << 28, type.heap_bytes);
        data.resize(bytes * parts / 4);
    }
    void* map() override { return data.data(); }
    bool upload(size_t, const std::function<void(void*)>&) override { return false; }
    void record(size_t, Gpu_kernel k, const Kernel_args& a, uint32_t) override
    {
        kernel = k;
        args = a;
    }
    void submit(size_t slot) override
    {
        double begin = now_s();
        if (kernel == Gpu_kernel::CHASE) kernels::chase(data.data(), args);
        std::this_thread::sleep_for(std::chrono::microseconds(80));
        passes[slot] = { begin, now_s() - begin };
    }
    bool over(size_t) override { return true; }
    bool finish(size_t) override { return true; }
    Pass times(size_t slot, bool first) override
    {
        auto p = passes[slot];
        if (first) origin = p.start;
        p.start -= origin;
        return p;
    }
};
std::unique_ptr<Gpu_device>
open(const Gpu_info& info, const Gpu_options& o)
{
    return std::make_unique<Host>(info, o);
}
}
}
extern "C" const uma_bench::Gpu_module*
uma_bench_gpu_module()
{
    static const uma_bench::Gpu_module module{ uma_bench::Gpu_module::current, uma_bench::list, uma_bench::open };
    return &module;
}
