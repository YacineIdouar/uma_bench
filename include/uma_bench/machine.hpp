// What the computer is, and the settings under which a benchmark ran.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "uma_bench/export.hpp"
#include "uma_bench/topology.hpp"

namespace uma_bench
{
struct Memory_module
{
    std::string type; // e.g. "DDR5"
    size_t bytes = 0;
    unsigned width_bits = 0;
    double mega_transfers = 0.; // per second
};

struct Machine
{
    std::string name; // for folders and tables, e.g. "intel-core-ultra-7-165h": the model, not the host name
    std::string cpu_model;
    std::string kernel;
    std::string architecture;
    size_t memory_bytes = 0; // that Linux can use
    std::vector<Memory_module> modules; // as the firmware declares them; empty if it does not

    // Peak bandwidth of the DRAM in bytes/s, from the modules.
    UMA_BENCH_EXPORT std::optional<double> dram_peak() const;

    UMA_BENCH_EXPORT static Machine detect(const Topology& topology);
};

using Settings = std::vector<std::pair<std::string, std::string>>;

// The settings that change the results: clock limits, governor, power source and limits, load of the machine...
// Those that this machine does not have are left out.
UMA_BENCH_EXPORT Settings
current_settings(const Topology& topology, const std::string& render_node = "");
}
