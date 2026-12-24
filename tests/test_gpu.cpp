// The GPU kernels write what they should, and their times make sense, with the API of the first argument (default: vulkan).
// Skipped without a GPU for it. With Vulkan, only an integrated one will do; the others also take a graphics card.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.hpp"
#include "uma_bench/gpu.hpp"

using namespace uma_bench;

// Says what comes next: when a driver crashes, the last line tells where.
static void
step(const char* const what)
{
    std::fprintf(stderr, "%s\n", what);
}

int
main(const int argc, char** const argv)
{
    Gpu_api api = Gpu_api::VULKAN;
    for (const Gpu_api a : { Gpu_api::CUDA, Gpu_api::HIP, Gpu_api::SYCL })
        if (argc > 1 && std::string(argv[1]) == to_string(a)) api = a;
    CHECK(argc < 2 || std::string(argv[1]) == to_string(api));
    step("list of the GPUs");
    const Gpu_info* chosen = nullptr;
    const auto gpus = list_gpus(api);
    CHECK(gpus.empty() || gpu_api_problem(api).empty());
    for (const auto& g : gpus)
        if (g.integrated && !chosen) chosen = &g;
    if (!chosen && !gpus.empty() && api != Gpu_api::VULKAN) chosen = &gpus[0];
    if (!chosen)
    {
        Gpu_info invented;
        invented.api = api;
        invented.name = "none";
        CHECK_THROWS(Gpu(invented));
        std::printf("no GPU for %s: test skipped. %s\n", to_string(api), gpu_api_problem(api).c_str());
        return failures ? 1 : skipped;
    }
    step((chosen->name + ", " + chosen->driver + ", " + chosen->render_node + " " + chosen->pci).c_str());
    CHECK(chosen->api == api);
    CHECK(chosen->timestamp_bits > 0 && chosen->timestamp_period > 0. && !chosen->memory_types.empty());

    for (const unsigned groups : { 1u, 37u, 1024u }) // 37: the last turn of the loop is not complete
    {
        step("loads on a small memory");
        Gpu_options small;
        small.bytes = 8u << 20;
        small.groups = groups;
        Gpu gpu(*chosen, small);
        CHECK(gpu.bytes() == small.bytes && gpu.all_bytes() == 4 * small.bytes);
        if (gpu.memory_type().host_visible) CHECK(gpu.verify());
    }
    {
        Gpu_options small;
        small.bytes = 1u << 20;
        small.parts = 2;
        Gpu gpu(*chosen, small);
        step("windows (window.comp)");
        CHECK(gpu.bytes() == small.bytes && gpu.all_bytes() == 2 * small.bytes);
        for (const size_t window : { (size_t)1024, (size_t)100000, gpu.all_bytes() }) // 100000: rounded up to 98 KiB
        {
            gpu.set_window(window, 1000);
            CHECK(gpu.window() >= window && gpu.window() < window + 1024);
            if (gpu.memory_type().host_visible) CHECK(gpu.verify());
            const Run r = gpu.run(Gpu_op::READ, 2);
            CHECK(r.bytes >= 2. * 1000. * (double)gpu.window() && r.bytes_per_second() > 1e8);
        }
        CHECK(gpu.run(Gpu_op::COPY, 2).bytes == 2. * (double)gpu.bytes()); // no window for the copies
        CHECK_THROWS(gpu.set_window(gpu.all_bytes() + 1, 1));
        CHECK_THROWS(gpu.set_window(1024, 0));
        gpu.set_window(0, 0);
        CHECK(gpu.run(Gpu_op::READ, 2).bytes == 2. * (double)gpu.bytes());
    }
    {
        Gpu_options small;
        small.bytes = 16u << 20;
        Gpu gpu(*chosen, small);
        step("latency (chase.comp)");
        const auto near = gpu.latency(16u << 10), far = gpu.latency(gpu.all_bytes());
        CHECK(near && far && *near > 1e-9 && *near < 1e-4 && *far > 1.2 * *near);
        CHECK_THROWS(gpu.latency(64));
        CHECK_THROWS(gpu.latency(gpu.all_bytes() + 4096));
        if (gpu.memory_type().host_visible) CHECK(gpu.verify()); // the chain is gone, the data of the other kernels is back
        CHECK(gpu.run(Gpu_op::READ, 2).bytes == 2. * (double)gpu.bytes());
    }
    {
        step("messages (message.comp)");
        bool answered = false;
        for (const auto& type : chosen->memory_types)
        {
            if (!type.usable) continue;
            Gpu_options small;
            small.bytes = 1u << 20;
            small.parts = 1;
            small.memory_type = type.index;
            try
            {
                Gpu gpu(*chosen, small);
                const auto seconds = gpu.message_time();
                step((type.name() + (seconds ? ": answers, " + gpu.message_read() + " reads" : ": no answer")).c_str());
                CHECK(gpu.message_read().empty() == !seconds);
                CHECK(!seconds || (type.host_visible && type.host_coherent && *seconds > 1e-9 && *seconds < 1e-3));
                if (type.host_visible) CHECK(gpu.verify()); // also after a kernel that gave up
                answered = answered || seconds;
            }
            catch (const std::invalid_argument&) // some memories are not for buffers
            {
            }
        }
        if (!answered) step("no memory for messages on this GPU: not an error, Vulkan does not promise any");
    }
    for (const auto& type : chosen->memory_types)
    {
        Gpu_options small;
        small.bytes = 16u << 20;
        small.memory_type = type.index;
        step(("memory " + std::to_string(type.index) + ", " + type.name()).c_str());
        if (!type.usable)
        {
            CHECK_THROWS(Gpu(*chosen, small));
            continue;
        }
        try
        {
            Gpu gpu(*chosen, small);
            CHECK(gpu.memory_type().index == type.index && gpu.verify() == type.host_visible);
            const auto near = gpu.latency(16u << 10), far = gpu.latency(gpu.all_bytes());
            CHECK(near && far && *near > 1e-9 && *near < 1e-4);
            // a wrong chain would stay in the L1. Without any cache, the two are the same: a graphics card has none for the
            // memory of the CPU
            if (near && far && !type.device_uncached && (type.device_local || chosen->integrated)) CHECK(*far > 1.2 * *near);
            if (near && far)
                std::fprintf(stderr, "  %.0f ns in 16 KB, %.0f ns in %zu MB, read at %.1f GB/s\n", *near * 1e9, *far * 1e9,
                             gpu.all_bytes() >> 20, gpu.run(Gpu_op::READ, 40).bytes_per_second() * 1e-9);
        }
        catch (const std::invalid_argument& e) // some memories are not for buffers
        {
            step(e.what());
        }
    }
    step("loads on the default memory");
    Gpu gpu(*chosen);
    CHECK(gpu.memory_type().ordinary);
    for (const Gpu_op op : { Gpu_op::READ, Gpu_op::WRITE, Gpu_op::COPY, Gpu_op::READ2_WRITE, Gpu_op::READ_WRITE2 })
    {
        const Run r = gpu.run(op, 10);
        CHECK(r.passes.size() == 1 && r.passes[0].size() == 10);
        const bool mixed = op == Gpu_op::READ2_WRITE || op == Gpu_op::READ_WRITE2;
        CHECK(r.bytes == 10. * (double)(mixed ? gpu.bytes() / 48 * 48 : gpu.bytes()));
        CHECK(r.passes[0][0].start == 0.);
        for (size_t i = 1; i < 10; i++) // launches must not overlap: their times would count twice
            CHECK(r.passes[0][i].start >= r.passes[0][i - 1].start + r.passes[0][i - 1].seconds - 1e-6);
        CHECK(r.bytes_per_second() > 1e8 && r.bytes_per_second() < 1e13);
    }
    CHECK(gpu.run(Gpu_op::COPY, 1).passes[0].size() == 1);
    step("compute");
    gpu.set_compute_iterations(2000);
    gpu.run_for(Gpu_op::COMPUTE, 0.1);
    const double once = gpu.run(Gpu_op::COMPUTE, 20).seconds;
    gpu.set_compute_iterations(8000);
    const Run longer = gpu.run(Gpu_op::COMPUTE, 20);
    CHECK(longer.seconds > 2. * once && longer.bytes == 0.);
    const Run timed = gpu.run_for(Gpu_op::COPY, 0.1);
    CHECK(timed.seconds > 0.05 && timed.seconds < 1.);
    CHECK_THROWS(gpu.run(Gpu_op::READ, 0));
    CHECK_THROWS(gpu.run_for(Gpu_op::READ, 0.));
    CHECK_THROWS(gpu.run_for(Gpu_op::READ, INFINITY));
    CHECK(!gpu.run_for(Gpu_op::READ, 1e-20).passes[0].empty());
    Gpu_options wrong;
    wrong.memory_type = 1000;
    CHECK_THROWS(Gpu(*chosen, wrong));
    wrong = {};
    wrong.groups = 0;
    CHECK_THROWS(Gpu(*chosen, wrong));
    return failures != 0;
}
