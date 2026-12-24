// The CPU kernels do what their name says, and the threads run where and as long as asked.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <sched.h>

#include "check.hpp"
#include "chain.hpp"
#include "cpu_kernels.hpp"
#include "memory.hpp"
#include "uma_bench/benchmarks.hpp"
#include "uma_bench/counters.hpp"
#include "uma_bench/cpu_load.hpp"
#include "uma_bench/topology.hpp"

using namespace uma_bench;

namespace
{
void
check_kernels(const Kernels& k)
{
    constexpr size_t n = 4096, guard = 256;
    Buffer to(n + 2 * guard), from(n);
    for (size_t i = 0; i < n; i++)
        from.data[i] = (char)(i * 7 + i / 256);
    const auto clean = [&] { std::memset(to.data, 0x11, to.bytes); };
    const auto guards_intact = [&]
    {
        for (size_t i = 0; i < guard; i++)
            if (to.data[i] != 0x11 || to.data[guard + n + i] != 0x11) return false;
        return true;
    };
    for (const auto write : { k.write, k.write_nt })
    {
        clean();
        write(to.data + guard, n);
        const uint64_t want = 0x0123456789abcdef;
        for (size_t i = 0; i < n; i += 8)
            if (std::memcmp(to.data + guard + i, &want, 8))
            {
                std::printf("%s write: wrong value at byte %zu\n", k.name, i);
                failures++;
                break;
            }
        CHECK(guards_intact());
    }
    for (const auto copy : { k.copy, k.copy_nt })
    {
        clean();
        copy(to.data + guard, from.data, n);
        CHECK(!std::memcmp(to.data + guard, from.data, n));
        CHECK(guards_intact());
    }
    clean();
    k.read(to.data + guard, n);
    CHECK(guards_intact());
    k.compute(100);
}
}

int
main()
{
    const Chase_plan plan((128u << 20) / link_size);
    CHECK(plan.launches == 4 && plan.reads == (1u << 19));
    CHECK(!kernels().empty());
    for (const auto& k : kernels())
        check_kernels(k);

    const Topology topology = Topology::detect();
    const auto all = topology.place(Placement::parse("all:0"));
    const std::vector<int> cpus(all.begin(), all.begin() + (long)std::min<size_t>(all.size(), 4));
    cpu_set_t before, after;
    sched_getaffinity(0, sizeof(before), &before);
    {
        Cpu_load load(cpus, (1u << 20) + 1);
        CHECK(load.threads() == cpus.size() && load.bytes_per_thread() == (1u << 20) + 4096);
        const Run r = load.run(Cpu_op::COPY, 7);
        CHECK(r.passes.size() == cpus.size() && r.passes[0].size() == 7);
        CHECK(r.bytes == 7. * (double)(load.bytes_per_thread() * cpus.size()));
        double first = 1e9;
        for (const auto& thread : r.passes)
        {
            first = std::min(first, thread.front().start);
            for (size_t i = 1; i < thread.size(); i++)
                CHECK(thread[i].start >= thread[i - 1].start + thread[i - 1].seconds - 1e-9);
            CHECK(thread.back().start + thread.back().seconds <= r.seconds + 1e-9);
        }
        CHECK(first == 0.);

        const Run timed = load.run_for(Cpu_op::READ, 0.05);
        CHECK(timed.seconds >= 0.05 && timed.seconds < 0.5);

        // twice the iterations: more time (not exactly twice, the clocks move)
        load.set_compute_iterations(2000000);
        load.run(Cpu_op::COMPUTE, 5);
        const double once = load.run(Cpu_op::COMPUTE, 5).seconds;
        load.set_compute_iterations(8000000);
        const Run longer = load.run(Cpu_op::COMPUTE, 5);
        CHECK(longer.seconds > 2. * once);
        CHECK(longer.bytes == 0.);
        if (longer.mhz) CHECK(*longer.mhz > 100. && *longer.mhz < 10000.);
        for (int i = 0; i < 200; i++) // the hand-over between the caller and the threads
            CHECK(load.run(Cpu_op::READ, 1).passes.size() == cpus.size());
        CHECK_THROWS(load.run(Cpu_op::READ, 0));
        CHECK_THROWS(load.run_for(Cpu_op::READ, 0.));
        CHECK_THROWS(load.run_for(Cpu_op::READ, INFINITY));
        CHECK(!load.run_for(Cpu_op::READ, 1e-20).passes[0].empty());
        CHECK_THROWS(load.run_for(Cpu_op::READ, std::nan("")));

        load.set_window(5000, 100); // rounded up to 8 KiB
        CHECK(load.window() == 8192);
        CHECK(load.run(Cpu_op::READ, 3).bytes == 3. * 100. * 8192. * (double)cpus.size());
        CHECK(load.run(Cpu_op::COMPUTE, 1).bytes == 0.);
        CHECK_THROWS(load.set_window(2u << 20, 1)); // more than the memory of a thread
        CHECK_THROWS(load.set_window(4096, 0));
        load.set_window(0, 0);
        CHECK(!load.window() && load.run(Cpu_op::READ, 1).bytes == (double)(load.bytes_per_thread() * cpus.size()));
    }
    sched_getaffinity(0, sizeof(after), &after);
    CHECK(CPU_EQUAL(&before, &after)); // the caller's own thread was not moved
    CHECK_THROWS(Cpu_load({}, 4096));
    CHECK_THROWS(Cpu_load({ 0, 0 }, 4096));
    CHECK_THROWS(Cpu_load({ cpus[0], 100000 }, 4096)); // one thread fails, the other one must not wait for it

    const Counters counters;
    const Sample s0 = counters.read(), s1 = counters.read();
    CHECK(s1.time >= s0.time);
    CHECK(counters.has_dram() == (s0.dram_read && s0.dram_write));
    if (s0.dram_read) CHECK(*s1.dram_read >= *s0.dram_read);
    for (const auto& s : counters.status())
        CHECK(!s.name.empty() && !s.status.empty());

    Latency_options small;
    small.largest = 8192;
    small.everywhere = true;
    for (const auto& k : topology.kinds())
        if (topology.place(Placement::parse(k.name + ":0")).size() > 4)
            CHECK_THROWS(measure_cache_latency(topology, nullptr, small));

    Bandwidth_options quick;
    quick.placements = { topology.kinds()[0].name + ":1" };
    quick.seconds = 0.1;
    quick.rounds = 2;
    size_t steps = 0;
    const auto b = measure_bandwidth(topology, nullptr, quick, [&](const std::string&) { steps++; });
    CHECK(steps == 6 && b.alone.size() == 3 && b.together.empty()); // read, write, copy, twice; no GPU
    for (const auto& x : b.alone)
        CHECK(x.device == "cpu " + quick.placements[0] && x.bytes_per_second > 1e7 && x.bytes_per_second < 1e12);
    CHECK(b.rounds.size() == 2 && b.rounds[0].alone.size() == 3);
    quick.rounds = 0;
    CHECK_THROWS(measure_bandwidth(topology, nullptr, quick));

    Cache_options short_caches;
    short_caches.placements = quick.placements;
    short_caches.seconds = 0.01;
    short_caches.rounds = 1;
    const auto c = measure_cache_bandwidth(topology, nullptr, short_caches);
    CHECK(c.points.size() > 10);
    for (const auto& x : c.points)
        CHECK(x.device == "cpu " + quick.placements[0] && x.read > 1e8 && x.write > 1e8);
    for (size_t i = 1; i < c.levels.size(); i++) // a window measures its own level: larger than what is above it
        CHECK(c.levels[i].window > c.levels[i - 1].window && c.levels[i].threads == 1);
    short_caches.rounds = 0;
    CHECK_THROWS(measure_cache_bandwidth(topology, nullptr, short_caches));

    const Gpu_sensors none(""), odd("../../x");
    CHECK(!none.mhz() && !none.throttling() && !odd.mhz());
    return failures != 0;
}
