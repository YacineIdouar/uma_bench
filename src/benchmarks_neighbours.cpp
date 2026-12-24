#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "clock.hpp"
#include "uma_bench/affinity.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
constexpr int round_trips = 300; // in one batch
constexpr int batches = 15;
constexpr double warm_up = 2e-3; // seconds, for the clocks of the two cores to rise
constexpr double outlier = 1.4;  // times the median of the group

// Time in ns for a cache line to go from one CPU to the other: half a round trip, median of the batches.
double
line_transfer_ns(const int cpu_a, const int cpu_b)
{
    struct alignas(128) Shared // two lines: the CPU may fetch them by pairs
    {
        std::atomic<uint32_t> turn{ 0 };
    };
    Shared line;
    std::atomic<int> arrived{ 0 };
    std::atomic<bool> failed{ false };
    std::exception_ptr error;
    std::mutex mutex;
    std::vector<double> times;
    constexpr uint32_t stop = 0xffffffff;

    const auto start = [&](const int cpu) -> std::unique_ptr<Pin>
    {
        std::unique_ptr<Pin> pin;
        try
        {
            pin.reset(new Pin(cpu));
        }
        catch (...)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            error = std::current_exception();
            failed = true;
        }
        arrived++;
        while (arrived.load() < 2)
            cpu_relax();
        return pin;
    };
    std::thread a(
      [&]
      {
          const auto pin = start(cpu_a);
          if (failed) return;
          uint32_t v = 0; // even: it is the turn of 'a'
          const auto batch = [&]
          {
              const double begin = now_s();
              for (int i = 0; i < round_trips; i++)
              {
                  line.turn.store(++v, std::memory_order_release);
                  ++v;
                  while (line.turn.load(std::memory_order_acquire) != v)
                      ; // no pause instruction: it alone lasts longer than what is measured here
              }
              return now_s() - begin;
          };
          for (const double begin = now_s(); now_s() < begin + warm_up;)
              batch();
          for (int b = 0; b < batches; b++)
              times.push_back(batch() * 1e9 / (2. * round_trips));
          line.turn.store(stop, std::memory_order_release);
      });
    std::thread b(
      [&]
      {
          const auto pin = start(cpu_b);
          if (failed) return;
          for (uint32_t v = 1;; v += 2)
          {
              uint32_t seen;
              while ((seen = line.turn.load(std::memory_order_acquire)) != v && seen != stop)
                  ;
              if (seen == stop) return;
              line.turn.store(v + 1, std::memory_order_release);
          }
      });
    a.join();
    b.join();
    if (error) std::rethrow_exception(error);
    return median(times);
}

std::string
ns_text(const double ns)
{
    std::ostringstream s;
    s.precision(ns < 1000 ? 3 : 4); // 1041 and not 1.04e+03
    s << ns << " ns";
    return s.str();
}
}

Neighbours
analyse_neighbours(const Topology& topology, std::vector<Neighbour_pair> pairs)
{
    Neighbours n;
    n.pairs = std::move(pairs);
    std::map<std::pair<std::pair<int, int>, Distance>, std::vector<const Neighbour_pair*>> sorted;
    for (const auto& p : n.pairs)
    {
        const auto kinds = std::minmax({ topology.cpu(p.cpu_a).kind, topology.cpu(p.cpu_b).kind });
        sorted[{ kinds, topology.distance(p.cpu_a, p.cpu_b) }].push_back(&p);
    }
    for (const auto& [key, members] : sorted)
    {
        std::vector<double> ns;
        for (const auto* p : members)
            ns.push_back(p->ns);
        Neighbour_group g;
        g.kinds = topology.kinds()[(size_t)key.first.first].name + "-" + topology.kinds()[(size_t)key.first.second].name;
        g.distance = key.second;
        g.pairs = ns.size();
        g.min_ns = quantile(ns, 0.);
        g.median_ns = median(ns);
        g.max_ns = quantile(ns, 1.);

        // the previous group is the nearest one before this one, for the same types of cores
        if (!n.groups.empty() && n.groups.back().kinds == g.kinds && n.groups.back().median_ns > 0.9 * g.median_ns)
            n.surprises.push_back(g.kinds + ": '" + to_string(n.groups.back().distance) + "' (" +
                                  ns_text(n.groups.back().median_ns) + ") is not faster than '" +
                                  to_string(g.distance) + "' (" + ns_text(g.median_ns) + ")");
        // One slow pair is bad luck. A CPU that is far from all the others is perhaps not where hwloc puts it.
        std::map<int, std::vector<double>> per_cpu;
        for (const auto* p : members)
        {
            per_cpu[p->cpu_a].push_back(p->ns);
            per_cpu[p->cpu_b].push_back(p->ns);
        }
        std::string odd;
        for (const auto& [cpu, times] : per_cpu)
            if (median(times) > outlier * g.median_ns || median(times) < g.median_ns / outlier)
                odd += " " + std::to_string(cpu) + " (" + ns_text(median(times)) + ")";
        if (!odd.empty())
            n.surprises.push_back(g.kinds + ", '" + to_string(g.distance) + "': far from the median of " +
                                  ns_text(g.median_ns) + ", CPUs" + odd);
        n.groups.push_back(g);
    }
    return n;
}

Neighbours
measure_neighbours(const Topology& topology, const Progress& progress)
{
    std::vector<Neighbour_pair> pairs;
    const auto& cpus = topology.cpus();
    for (size_t i = 0; i < cpus.size(); i++)
        for (size_t j = i + 1; j < cpus.size(); j++)
            pairs.push_back({ cpus[i].os, cpus[j].os, 0. });
    if (progress) progress("cache line between " + std::to_string(pairs.size()) + " pairs of CPUs");
    // other programs can only make a pair slower: keep the best of three rounds, done at different moments
    for (int round = 0; round < 3; round++)
        for (auto& p : pairs)
        {
            const double ns = line_transfer_ns(p.cpu_a, p.cpu_b);
            p.ns = round ? std::min(p.ns, ns) : ns;
        }
    // a pair that stands out was perhaps only unlucky: give it more chances
    for (int round = 0; round < 5; round++)
    {
        std::map<std::pair<std::pair<int, int>, Distance>, std::vector<double>> groups;
        const auto group_of = [&](const Neighbour_pair& p) -> std::vector<double>&
        {
            return groups[{ std::minmax({ topology.cpu(p.cpu_a).kind, topology.cpu(p.cpu_b).kind }),
                            topology.distance(p.cpu_a, p.cpu_b) }];
        };
        for (const auto& p : pairs)
            group_of(p).push_back(p.ns);
        for (auto& p : pairs)
            if (p.ns > outlier * median(group_of(p))) p.ns = std::min(p.ns, line_transfer_ns(p.cpu_a, p.cpu_b));
    }
    return analyse_neighbours(topology, std::move(pairs));
}

void
Neighbours::save(const std::string& dir) const
{
    Csv csv(dir + "/neighbours.csv", { "cpu_a", "cpu_b", "ns" });
    for (const auto& p : pairs)
        csv.row(p.cpu_a, p.cpu_b, p.ns);
}

Gpu_neighbours
measure_gpu_neighbours(const Topology& topology, const Gpu_info& info, const Progress& progress)
{
    // Best of a few launches: other programs can only make one slower. Two launches may also differ by a factor of two, but
    // the same few values come back.
    const auto message_ns = [](Gpu& gpu, const int cpu, const int launches) -> std::optional<double>
    {
        const Pin pin(cpu);
        std::optional<double> best;
        for (int i = 0; i < launches; i++)
        {
            const auto seconds = gpu.message_time();
            if (!seconds) return {};
            best = std::min(best.value_or(1.), *seconds);
        }
        return *best * 1e9;
    };
    Gpu_neighbours n;
    const auto& cpus = topology.cpus();
    std::unique_ptr<Gpu> gpu;
    double fastest = 0.;
    std::set<std::string> tried;
    for (const auto& type : info.memory_types)
    {
        if (!type.usable || !type.host_visible || !type.host_coherent || tried.count(type.name())) continue;
        Gpu_options small;
        small.bytes = 1u << 20;
        small.parts = 1;
        small.memory_type = type.index;
        std::unique_ptr<Gpu> candidate;
        try
        {
            candidate.reset(new Gpu(info, small));
        }
        catch (const std::invalid_argument&) // not for buffers
        {
            continue;
        }
        tried.insert(type.name());
        const auto ns = message_ns(*candidate, cpus[0].os, 5);
        if (progress)
            progress("messages between CPU " + std::to_string(cpus[0].os) + " and the GPU, " + type.name() + ": " +
                     (ns ? ns_text(*ns) + ", " + candidate->message_read() + " reads" : "one does not see what the other writes"));
        n.kinds.push_back({ type, candidate->message_read(), ns });
        if (!ns || (gpu && *ns >= fastest)) continue;
        fastest = *ns;
        gpu = std::move(candidate);
    }
    if (!gpu) return n;
    n.memory = gpu->memory_type();
    n.read = gpu->message_read();
    if (progress) progress("messages between " + std::to_string(cpus.size()) + " CPUs and the GPU");
    for (int round = 0; round < 3; round++) // at different moments, like the pairs of CPUs
        for (size_t i = 0; i < cpus.size(); i++)
        {
            const auto ns = message_ns(*gpu, cpus[i].os, 2);
            if (!ns) continue; // the thread was stopped for too long: the kernel has given up
            const auto row = std::find_if(n.rows.begin(), n.rows.end(), [&](const auto& r) { return r.cpu == cpus[i].os; });
            if (row == n.rows.end())
                n.rows.push_back({ cpus[i].os, *ns });
            else
                row->ns = std::min(row->ns, *ns);
        }
    return n;
}

void
Gpu_neighbours::save(const std::string& dir) const
{
    Csv csv(dir + "/neighbours_gpu.csv", { "cpu", "memory", "flags", "read", "ns" });
    for (const auto& r : rows)
        csv.row(r.cpu, memory.index, memory.name(), read, r.ns);
    Csv all(dir + "/neighbours_gpu_memories.csv", { "memory", "flags", "vulkan", "read", "ns" });
    for (const auto& k : kinds)
        all.row(k.memory.index, k.memory.name(), k.memory.vulkan_name(), k.ns ? k.read : "none", k.ns);
}
}
