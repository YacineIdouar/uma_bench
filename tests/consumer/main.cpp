#include <cstdio>

#include <uma_bench/benchmarks.hpp>

int
main()
{
    const auto topology = uma_bench::Topology::detect();
    uma_bench::Cpu_load load(topology.place(uma_bench::Placement::parse("all:1")), 1u << 20);
    const auto run = load.run(uma_bench::Cpu_op::COPY, 10);
    std::printf("%zu CPUs, %zu GPUs, %.0f bytes copied\n", topology.cpus().size(), uma_bench::list_gpus().size(),
                run.bytes);
    return run.bytes > 0. ? 0 : 1;
}
