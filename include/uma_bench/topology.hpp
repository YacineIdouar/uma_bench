// The CPUs of the machine and who is whose neighbour, read with hwloc.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "uma_bench/export.hpp"

namespace uma_bench
{
// The closest thing that two CPUs share.
enum class Distance
{
    SAME_CPU,
    SAME_CORE, // two threads of one core
    SAME_L2,
    SAME_L3,
    MEMORY // no cache in common
};

UMA_BENCH_EXPORT const char*
to_string(Distance d);

// A CPU as Linux counts them, i.e. a hardware thread. 'core', 'l2' and 'l3' only serve to compare CPUs with each other.
struct Cpu
{
    int os = -1;     // Linux number: the one of 'taskset' and /proc/cpuinfo
    int core = -1;   // physical core
    int thread = 0;  // rank among the threads of its core
    int l2 = -1;     // index in Topology::l2(), -1: none
    int l3 = -1;     // index in Topology::l3(), -1: none
    int kind = 0;    // index in Topology::kinds()
};

// Cores of the same type.
struct Core_kind
{
    // "P", "E", "LPE" on Intel. Elsewhere, from the fastest to the slowest: "P", "M", "E" ("P" if there is only one
    // type). "K0", "K1"... if hwloc cannot rank them.
    std::string name;
    double base_mhz = 0.; // 0: unknown
    double max_mhz = 0.;
    std::vector<int> cpus; // Linux numbers
};

struct Cache
{
    size_t bytes = 0;      // 0: not declared, as on some Arm boards
    std::vector<int> cpus; // the CPUs that share it, Linux numbers
};

struct Gpu_node
{
    std::string render_node; // e.g. "renderD128"
    std::string pci;         // e.g. "0000:00:02.0"
    unsigned vendor_id = 0;
    unsigned device_id = 0;
};

enum class Spread
{
    APART,   // over as many L2 caches as possible
    TOGETHER // fills an L2 cache before going to the next one
};

// A way to choose CPUs without writing their numbers.
struct Placement
{
    std::string kind = "P"; // name of a Core_kind, or "all": every type, the fastest first
    size_t threads = 1;     // 0: as many as possible
    Spread spread = Spread::APART;
    bool siblings = false;  // also use the other threads of each core, before going to the next core
    std::vector<int> avoid; // Linux numbers: the cores of these CPUs are left alone

    // "P:4", "E:4:together", "P:4:siblings", "all:0"
    UMA_BENCH_EXPORT static Placement parse(const std::string& text);
};

class UMA_BENCH_EXPORT Topology
{
  public:
    // The running machine: what every benchmark uses. Call it once and keep the result: hwloc 2 does not give back about
    // 1 MB when it looks at the PCI devices.
    static Topology detect();
    // Another machine, from a file written there by save_xml() or by "lstopo --whole-io file.xml".
    static Topology from_xml(const std::string& path);

    const std::vector<Cpu>& cpus() const { return cpus_; } // sorted by Linux number
    const std::vector<Core_kind>& kinds() const { return kinds_; } // the fastest first
    const std::vector<Cache>& l1() const { return l1_; } // data only
    const std::vector<Cache>& l2() const { return l2_; }
    const std::vector<Cache>& l3() const { return l3_; }
    const std::vector<Gpu_node>& gpus() const { return gpus_; } // only the PCI ones: not those of most Arm chips
    const std::string& cpu_model() const { return cpu_model_; }

    const Cpu& cpu(int os) const; // throws if there is no such CPU
    const Core_kind& kind_of(int os) const { return kinds_[(size_t)cpu(os).kind]; }
    Distance distance(int os_a, int os_b) const;

    // Linux numbers of the CPUs of a placement. Throws if there are not enough of them.
    std::vector<int> place(const Placement& placement) const;

    // hwloc's own description, without the names and serial numbers that identify the computer.
    void save_xml(const std::string& path) const;

  private:
    Topology() = default;
    static Topology load(const std::string* xml_path);

    std::vector<Cpu> cpus_;
    std::vector<Core_kind> kinds_;
    std::vector<Cache> l1_, l2_, l3_;
    std::vector<Gpu_node> gpus_;
    std::string cpu_model_;
    std::string xml_;
};
}
