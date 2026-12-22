// What a load returns, on the CPU or on the GPU.
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace uma_bench
{
struct Pass
{
    double start = 0.;   // seconds since the first pass of the run
    double seconds = 0.; // duration
};

struct Run
{
    double seconds = 0.; // from the start of the first pass to the end of the last one
    double bytes = 0.;   // bytes touched by the kernels: a copy of n bytes touches 2n. 0 for the arithmetic kernels
    std::vector<std::vector<Pass>> passes; // one list per CPU thread; a single list for a GPU
    std::optional<double> mhz;             // CPU: mean clock of the threads while they ran, if it can be counted

    double bytes_per_second() const { return seconds > 0. ? bytes / seconds : 0.; }
};

// Bytes that go through the DRAM.
struct Traffic
{
    double read = 0.;
    double write = 0.;

    double total() const { return read + write; }
};
}
