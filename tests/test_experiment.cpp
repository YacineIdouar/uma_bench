#include "check.hpp"
#include "clock.hpp"
#include "uma_bench/benchmarks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
#include <set>

using namespace uma_bench;

int
main()
{
    setenv("UMA_BENCH_DRAM_EVENTS", "bad,bad read write 1", 1);
    CHECK_THROWS(Counters{});
    setenv("UMA_BENCH_DRAM_EVENTS", "absent_controller read write 64", 1);
    CHECK(!Counters().has_dram());
    unsetenv("UMA_BENCH_DRAM_EVENTS");
    using Point = Saturation::Point;
    const std::vector<Point> points = { { "cpu", "read", 4, 4096, { 100, 100, 1000 } },
                                        { "cpu", "read", 1, 4096, { 30 } },
                                        { "cpu", "read", 2, 4096, { 95 } } };
    auto peaks = find_saturation(points);
    CHECK(peaks.size() == 1 && peaks[0].best == 4 && peaks[0].enough == 2 && peaks[0].peak == 100.);
    CHECK(find_saturation(points, 1.)[0].enough == 4);
    CHECK_THROWS(find_saturation(points, 0.));
    CHECK_THROWS(find_saturation({ points.front(), points.front() }));

    Trial_options timing{ .01, .015, "" };
    const auto early = [](double)
    {
        Run r;
        r.host_start = now_s();
        r.passes = { { { 0., .001 } } };
        r.seconds = .001;
        return r;
    };
    CHECK(!run_trial(early, {}, timing).valid());
    CHECK(!run_trial(
             {},
             [&](double s)
             {
                 auto r = early(s);
                 r.host_start += 1.;
                 return r;
             },
             timing)
             .valid());
    CHECK_THROWS(run_trial(early, [](double) -> Run { throw std::runtime_error("worker error"); }, timing));
    CHECK_THROWS(run_trial({}, {}, { 0., INFINITY, "" }));

    std::vector<std::future<std::vector<Gpu_info>>> discoveries;
    for (int i = 0; i < 8; i++)
        discoveries.push_back(std::async(std::launch::async, [] { return list_gpus(Gpu_api::CUDA); }));
    for (auto& d : discoveries)
        CHECK(d.get().size() == 1);
    const auto g = list_gpus(Gpu_api::CUDA).at(0);
    CHECK(g.name == "test");
    Gpu_options go;
    go.bytes = 1u << 20;
    Gpu gpu(g, go);
    CHECK_THROWS(gpu.chase_for(.01, 1024));
    CHECK(gpu.latency(4096).has_value());
    CHECK(!gpu.chase_for(.01, 1024).passes[0].empty());
    CHECK_THROWS(gpu.run_for(Gpu_op::COMPUTE, .01, { 1e9, 0. }));
    CHECK(gpu.run(Gpu_op::READ_WRITE2, 2).bytes == 2 * (go.bytes / 48 * 48));
    CHECK_THROWS(gpu.run_for(Gpu_op::READ, INFINITY));
    CHECK(!gpu.run_for(Gpu_op::READ, 1e-20).passes[0].empty());
    auto topology = Topology::detect();
    Cpu_load cpu(topology.place(Placement::parse("all:1")), 1u << 20);
    CHECK(cpu.run(Cpu_op::READ2_WRITE, 2).bytes == 2 * ((1u << 20) / 768 * 768));
    CHECK_THROWS(cpu.run_for(Cpu_op::COPY, .01, { -1., 0. }));
    CHECK_THROWS(cpu.run_for(Cpu_op::COPY, .01, { 0., .01 }));
    CHECK(cpu.run_for(Cpu_op::COPY, .02, { 1e8, .005 }).bytes > 0.);
    Saturation_options sat;
    sat.placements = { "all:1" };
    sat.groups = { 1, 4 };
    sat.gpu = go;
    sat.cpu_ops = { Cpu_op::READ };
    sat.gpu_ops = { Gpu_op::WRITE };
    sat.bytes = 1u << 20;
    sat.seconds = .01;
    sat.warm_up = .005;
    sat.rounds = 2;
    auto curve = measure_saturation(topology, &g, sat);
    CHECK(curve.points.size() == 3 && curve.peaks.size() == 2 && curve.points[0].rates.size() == 2);
    Experiment_options o;
    o.placement = "all:1";
    o.cpu_bytes = 1u << 20;
    o.steps = 2;
    o.rounds = 1;
    o.seconds = .03;
    o.warm_up = .025;
    o.window = 64u << 10;
    auto matrix = measure_experiment(Experiment_kind::SHARING, topology, &gpu, o);
    CHECK(matrix.rows.size() == 9);
    std::set<std::pair<double, double>> cells;
    for (const auto& row : matrix.rows)
    {
        cells.emplace(row.cpu_fraction, row.gpu_fraction);
        CHECK(row.trial.cpu_rate.has_value() == (row.cpu_fraction > 0.));
        CHECK(row.trial.gpu_rate.has_value() == (row.gpu_fraction > 0.));
    }
    CHECK(cells.size() == 9);
    CHECK_THROWS(measure_experiment(Experiment_kind::SHARING, topology, nullptr, o));
    for (auto side : { Probe::CPU, Probe::GPU })
    {
        o.probe = side;
        auto loaded = measure_experiment(Experiment_kind::LOADED, topology, &gpu, o);
        CHECK(loaded.rows.size() == 3);
        for (auto& r : loaded.rows)
            CHECK(!r.trial.latency_ns.empty());
    }
    o.probe = Probe::CPU;
    o.chains = 4;
    o.stride = 8;
    CHECK(!measure_experiment(Experiment_kind::IDLE, topology, nullptr, o).rows.front().trial.latency_ns.empty());
    o.chains = 3;
    CHECK_THROWS(measure_experiment(Experiment_kind::IDLE, topology, nullptr, o));
    o.stride = 0;
    o.chains = 1;
    if (topology.place(Placement::parse("all:0")).size() > 1)
    {
        auto control = measure_experiment(Experiment_kind::LOADED, topology, nullptr, o);
        CHECK(topology.cpu(control.cpus.front()).core != topology.cpu(control.probe_cpu).core);
    }
    CHECK(measure_experiment(Experiment_kind::POWER, topology, &gpu, o).rows.size() == 3);
    return failures != 0;
}
