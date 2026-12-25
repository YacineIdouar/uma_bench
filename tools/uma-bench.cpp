// Command line of the library: runs a benchmark, prints a summary, writes the result files.
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "uma_bench/benchmarks.hpp"

using namespace uma_bench;

namespace
{
const char* const usage = R"(uma-bench COMMAND [OPTIONS]

Commands
  inventory   B0: cores, caches, GPUs, counters; checks with a cache line who is close to whom (5 s)
  counters    B1: compares the DRAM counters with loads whose traffic is known (1 min)
  settle      B2: how long before the clocks are steady (3 min)
  bandwidth   B3: read, write and copy bandwidth of the CPU and of the GPU, alone and together (1 min)
  caches      B3: read and write bandwidth of each cache level of the CPU and of the GPU; the sizes that nothing declares
              are found with the latency (2 min)
  memory      B3: the same measures of the GPU on each kind of memory that its driver has (cached by the CPU or not...), to
              compare them (1 min for each kind: 3 or 4 on most integrated GPUs, 8 on those of AMD)
  all         the six original benchmarks above
  saturation  B3: find the smallest thread and workgroup counts reaching the threshold
  idle        B4: pointer-chase latency distribution
  loaded      B5: loaded latency (use --no-gpu for a CPU-only control)
  sharing     B6: CPU and GPU demand matrix
  power       B7: compute alone and together

Options
  --out DIR     where to write the results (default: results/<machine>)
  --api NAME    how to run the GPU kernels: vulkan (default), cuda, hip or sycl. The last three must have been built, see
                README.md. Their results go to results/<machine>/<api>
  --gpu NAME    render node, e.g. renderD128 (default: the first integrated GPU, or else the first one that --api finds)
  --no-gpu      CPU only
  --detect-only inventory: save device and counter information without running benchmarks
  --drift S     settle: seconds of full load, 0 for none (default: 30)
  --latency     caches: measure the latency everywhere, also where the sizes are declared
  --placement P CPU placement e.g. P:4:apart (bandwidth and new commands)
  --pair-all    bandwidth: pair each CPU placement with the GPU
  --rounds N    repetitions for bandwidth and new commands
  --seconds S   measurement duration per cell
  --warm-up S   warm-up duration
  --seed N      order randomization for the new commands
  --threshold X saturation: fraction of peak (default 0.95)
  --probe SIDE  idle/loaded: cpu (default) or gpu
  --probe-cpu N Linux CPU index for the latency probe
  --window N    probe window in KiB (default 65536)
  --chains N    independent CPU probe chains (1, 2, 4 or 8)
  --stride N    CPU probe stride in 64-byte lines (default random)
  --cpu-mib N   total CPU workload buffer in MiB
  --gpu-mib N   GPU buffer per dispatch in MiB
  --groups N    GPU workgroups for loaded, sharing and power
  --small-pages request ordinary pages for the CPU probe
  --cpu-op OP   load: read, write, copy, read2_write, read_write2, write_nt or copy_nt
  --gpu-op OP   load: same operations except write_nt and copy_nt
  --steps N     intervals excluding zero (loaded 12, sharing 5)
  --burst S     group intermediate demand into bursts every S seconds
  --quick       shorter and less precise, to see that everything works
)";

struct Options
{
    std::string command, out, gpu;
    Gpu_api api = Gpu_api::VULKAN;
    bool explicit_api = false, use_gpu = true, quick = false, latency = false;
    double drift = 30.;
    bool drift_given = false, pair_all = false, placement_given = false, detect_only = false;
    bool rounds_given = false, seconds_given = false, warm_given = false;
    Experiment_options experiment;
    Gpu_options gpu_options;
    bool gpu_bytes_given = false;
    double threshold = 0.95;
};

Options
parse(const int argc, char** const argv)
{
    Options o;
    if (argc < 2) throw std::invalid_argument("a command is missing");
    o.command = argv[1];
    for (int i = 2; i < argc; i++)
    {
        const std::string name = argv[i];
        const auto value = [&]() -> std::string
        {
            if (i + 1 >= argc) throw std::invalid_argument(name + " needs a value");
            return argv[++i];
        };
        auto number = [&](double maximum, bool integer = false, bool zero = false)
        {
            const auto v = value();
            size_t used = 0;
            const double n = std::stod(v, &used);
            if (used != v.size() || !std::isfinite(n) || n < 0 || (!zero && n == 0) || n > maximum ||
                (integer && std::floor(n) != n))
                throw std::invalid_argument("invalid value for " + name);
            return n;
        };
        auto& e = o.experiment;
        if (name == "--placement")
        {
            e.placement = value();
            o.placement_given = true;
        }
        else if (name == "--pair-all")
            o.pair_all = true;
        else if (name == "--steps")
            e.steps = (size_t)number(1000, true);
        else if (name == "--rounds")
        {
            e.rounds = (size_t)number(10000, true);
            o.rounds_given = true;
        }
        else if (name == "--seconds")
        {
            e.seconds = number(3600);
            o.seconds_given = true;
        }
        else if (name == "--warm-up")
        {
            e.warm_up = number(3600, false, true);
            o.warm_given = true;
        }
        else if (name == "--burst")
            e.burst_seconds = number(3600);
        else if (name == "--seed")
            e.seed = (unsigned)number(UINT32_MAX, true, true);
        else if (name == "--threshold")
            o.threshold = number(1);
        else if (name == "--window")
            e.window = (size_t)number(1u << 22, true) * 1024;
        else if (name == "--probe-cpu")
            e.probe_cpu = (int)number(100000, true, true);
        else if (name == "--chains")
            e.chains = (size_t)number(8, true);
        else if (name == "--stride")
            e.stride = (size_t)number(UINT32_MAX, true);
        else if (name == "--cpu-mib")
            e.cpu_bytes = (size_t)number(1u << 20, true) << 20;
        else if (name == "--groups")
            o.gpu_options.groups = (unsigned)number(65535, true);
        else if (name == "--gpu-mib")
        {
            o.gpu_options.bytes = (size_t)number(4095, true) << 20;
            o.gpu_bytes_given = true;
        }
        else if (name == "--small-pages")
            e.huge_pages = false;
        else if (name == "--probe")
        {
            const auto side = value();
            if (side != "cpu" && side != "gpu") throw std::invalid_argument("expected cpu or gpu");
            e.probe = side == "cpu" ? Probe::CPU : Probe::GPU;
        }
        else if (name == "--cpu-op" || name == "--gpu-op")
        {
            const auto op = value();
            bool found = false;
            if (name == "--cpu-op")
            {
                for (auto candidate : Saturation_options{}.cpu_ops)
                    if (op == to_string(candidate))
                    {
                        e.cpu_op = candidate;
                        found = true;
                    }
            }
            else
            {
                for (auto candidate : Saturation_options{}.gpu_ops)
                    if (op == to_string(candidate))
                    {
                        e.gpu_op = candidate;
                        found = true;
                    }
            }
            if (!found) throw std::invalid_argument("unsupported operation for " + name);
        }
        else if (name == "--out")
            o.out = value();
        else if (name == "--gpu")
            o.gpu = value();
        else if (name == "--api")
        {
            o.explicit_api = true;
            const std::string v = value();
            bool known = false;
            for (const Gpu_api a : { Gpu_api::VULKAN, Gpu_api::CUDA, Gpu_api::HIP, Gpu_api::SYCL })
                if (v == to_string(a))
                {
                    o.api = a;
                    known = true;
                }
            if (!known) throw std::invalid_argument("--api: '" + v + "' is not vulkan, cuda, hip or sycl");
        }
        else if (name == "--no-gpu")
            o.use_gpu = false;
        else if (name == "--detect-only")
            o.detect_only = true;
        else if (name == "--quick")
            o.quick = true;
        else if (name == "--latency")
            o.latency = true;
        else if (name == "--drift")
        {
            const std::string v = value();
            size_t used = 0;
            try
            {
                o.drift = std::stod(v, &used);
            }
            catch (const std::exception&)
            {
            }
            if (!used || used != v.size() || !(o.drift >= 0.) || o.drift > 3600.)
                throw std::invalid_argument("--drift: '" + v + "' is not a number of seconds between 0 and 3600");
            o.drift_given = true;
        }
        else
            throw std::invalid_argument("unknown option " + name);
    }
    if (o.explicit_api && !o.use_gpu) throw std::invalid_argument("cannot combine --api and --no-gpu");
    if (o.quick)
    {
        if (!o.rounds_given) o.experiment.rounds = 1;
        if (!o.seconds_given && o.command != "bandwidth" && o.command != "all") o.experiment.seconds = 0.06;
        if (!o.warm_given && o.command != "bandwidth" && o.command != "all") o.experiment.warm_up = 0.05;
        if (!o.experiment.steps) o.experiment.steps = 2;
    }
    return o;
}

const Gpu_info*
choose(const std::vector<Gpu_info>& gpus, const Options& o)
{
    if (!o.use_gpu) return nullptr;
    for (const auto& g : gpus)
        if (o.gpu.empty() ? g.integrated : g.render_node == o.gpu) return &g;
    if (o.api != Gpu_api::VULKAN || o.explicit_api) // asked for: without a GPU, there is nothing to do
    {
        if (o.gpu.empty() && !gpus.empty()) return &gpus[0];
        const std::string problem = gpu_api_problem(o.api);
        if (!problem.empty()) throw std::runtime_error(problem);
        if (gpus.empty()) throw std::runtime_error(std::string("no GPU for --api ") + to_string(o.api));
    }
    if (o.gpu.empty()) return nullptr;
    throw std::invalid_argument("no GPU on " + o.gpu);
}

std::string
join(const std::vector<int>& v)
{
    std::string s;
    for (const int x : v)
        s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
}

// "-" for what this machine cannot measure: a zero would look like a result.
std::string
text(const std::optional<double>& value, const int decimals, const double scale = 1.)
{
    if (!value) return "-";
    char s[32];
    std::snprintf(s, sizeof(s), "%.*f", decimals, *value * scale);
    return s;
}

struct Session
{
    Options options;
    Topology topology = Topology::detect();
    Machine machine = Machine::detect(topology);
    std::string diagnostic;
    std::vector<Gpu_info> discover()
    {
        auto devices = list_gpus(options.api, diagnostic);
        if (!diagnostic.empty())
        {
            if (options.explicit_api || !options.gpu.empty()) throw std::runtime_error(diagnostic);
            std::cerr << diagnostic << "\n";
        }
        if (devices.empty() && options.explicit_api) throw std::runtime_error("no GPU for the requested API");
        return devices;
    }
    std::vector<Gpu_info> gpus = options.use_gpu ? discover() : std::vector<Gpu_info>{};
    const Gpu_info* chosen = choose(gpus, options);
    std::unique_ptr<Gpu> gpu;
    std::string dir = !options.out.empty() ? options.out
                                           : "results/" + machine.name +
                                               (options.api == Gpu_api::VULKAN ? "" : std::string("/") + to_string(options.api));
    Progress progress = [](const std::string& text) { std::cerr << "  ... " << text << std::endl; };

    explicit Session(const Options& o)
      : options(o)
    {
        std::filesystem::create_directories(dir);
    }

    Settings settings() const
    {
        Settings all = current_settings(topology, chosen ? chosen->render_node : "");
        if (chosen)
        {
            all.emplace_back("gpu", chosen->name);
            all.emplace_back("gpu_render_node", chosen->render_node); // the APIs do not give the same name to a GPU
            all.emplace_back("gpu_pci", chosen->pci);
            all.emplace_back("gpu_driver", chosen->driver);
            all.emplace_back("gpu_api", to_string(chosen->api));
        }
        return all;
    }

    // The settings of a run and the traffic of the other programs just before it. To be saved with the results, not before:
    // an interrupted run must not leave its conditions next to older results.
    Settings conditions() const
    {
        Settings all = settings();
        if (const auto b = measure_background())
        {
            all.emplace_back("background_bytes_per_s", std::to_string((long long)b->median));
            all.emplace_back("background_high_bytes_per_s", std::to_string((long long)b->high));
            std::printf("\nTraffic of the other programs: %.1f GB/s, bursts at %.1f GB/s%s\n", b->median * 1e-9,
                        b->high * 1e-9, b->noisy() ? "  <- NOISY: close what you can (browser, video) and run again" : "");
            std::fflush(stdout);
        }
        return all;
    }

    Gpu* open_gpu()
    {
        if (chosen && !gpu) gpu.reset(new Gpu(*chosen));
        return gpu.get();
    }

    // The usual memory of CUDA, HIP and SYCL is not for the CPU: the same kernels are checked in one that it can read.
    bool verify_elsewhere() const
    {
        for (const auto& t : chosen->memory_types)
            if (t.usable && t.host_visible)
                try
                {
                    Gpu_options small;
                    small.bytes = 16u << 20;
                    small.memory_type = t.index;
                    return Gpu(*chosen, small).verify();
                }
                catch (const std::invalid_argument&) // this GPU does not have it: the next one
                {
                }
        return false;
    }

    void inventory()
    {
        const Counters counters;
        save_inventory(dir, machine, topology, gpus, counters.status(), settings());
        if (options.detect_only) return;
        std::printf("\n%s (%s)\n", machine.cpu_model.c_str(), machine.name.c_str());
        for (const auto& k : topology.kinds())
            std::printf("  %-4s cores: CPUs %-32s max %.0f MHz\n", k.name.c_str(), join(k.cpus).c_str(), k.max_mhz);
        for (const auto& c : topology.l2())
            std::printf("  L2 %4zu KB: CPUs %s\n", c.bytes >> 10, join(c.cpus).c_str());
        for (const auto& c : topology.l3())
            std::printf("  L3 %4zu MB: CPUs %s\n", c.bytes >> 20, join(c.cpus).c_str());
        if (const auto peak = machine.dram_peak())
            std::printf("  DRAM: %zu x %s, %.1f GB/s at most\n", machine.modules.size(),
                        machine.modules.front().type.c_str(), *peak * 1e-9);
        else
            std::printf("  DRAM: speed unknown\n");
        for (const auto& g : gpus)
            std::printf("  GPU: %s, %s%s\n", g.name.c_str(), g.render_node.c_str(),
                        &g == chosen ? " (the one under test)" : "");
        for (const auto& c : counters.status())
            std::printf("  counter %-14s %s\n", c.name.c_str(), c.status.c_str());
        std::fflush(stdout);
        if (Gpu* const g = open_gpu()) std::printf("  GPU kernels: %s\n", g->verify() || verify_elsewhere() ? "ok" : "cannot be checked");

        const Neighbours n = measure_neighbours(topology, progress);
        n.save(dir);
        std::printf("\nCache line from one CPU to another, ns\n  %-8s %-12s %6s %8s %8s %8s\n", "cores", "in common",
                    "pairs", "min", "median", "max");
        for (const auto& g : n.groups)
            std::printf("  %-8s %-12s %6zu %8.1f %8.1f %8.1f\n", g.kinds.c_str(), to_string(g.distance), g.pairs,
                        g.min_ns, g.median_ns, g.max_ns);
        for (const auto& s : n.surprises)
            std::printf("  unexpected: %s\n", s.c_str());

        if (!chosen) return;
        const Gpu_neighbours g = measure_gpu_neighbours(topology, *chosen, progress);
        g.save(dir);
        std::printf("\nMessage between a CPU and a thread of the GPU, ns\n");
        for (const auto& k : g.kinds)
            std::printf("  %2d  %-60s %s\n", k.memory.index, k.memory.name().c_str(),
                        k.ns ? (text(k.ns, 0) + " ns, " + k.read + " reads").c_str() : "no answer");
        if (g.rows.empty())
        {
            std::printf("  not measured: in no memory do the CPU and a running kernel see what the other one writes\n");
            return;
        }
        std::printf("  in memory %d, %s, with %s reads\n  %-8s %8s %8s %8s\n", g.memory.index, g.memory.name().c_str(),
                    g.read.c_str(), "cores", "min", "median", "max");
        for (const auto& k : topology.kinds())
        {
            std::vector<double> ns;
            for (const auto& r : g.rows)
                if (std::count(k.cpus.begin(), k.cpus.end(), r.cpu)) ns.push_back(r.ns);
            if (!ns.empty())
                std::printf("  %-8s %8.1f %8.1f %8.1f\n", (k.name + "-GPU").c_str(), quantile(ns, 0.), median(ns),
                            quantile(ns, 1.));
        }
    }

    void counters()
    {
        Counter_check_options o;
        if (options.quick)
        {
            o.bytes = 1e9;
            o.repeats = 2;
        }
        const Settings before = conditions();
        const Counter_check c = check_counters(topology, open_gpu(), o, progress);
        c.save(dir);
        save_settings(dir, "counters_settings", before);
        std::printf("\nDRAM counters against known loads, GB\n%29s %15s\n  %-9s %-9s | %6s %6s | %6s %6s | %7s %18s | %6s\n",
                    "expected", "counted", "device", "kernel", "read", "write", "read", "write", "error", "range",
                    "GB/s");
        for (const auto& r : c.rows)
        {
            std::printf("  %-9s %-9s | %6.2f %6.2f | %6.2f %6.2f | %+6.1f%% %+7.1f%% to %+5.1f%% | %6.1f",
                        r.device.c_str(), r.op.c_str(), r.expected.read * 1e-9, r.expected.write * 1e-9,
                        r.counted.read * 1e-9, r.counted.write * 1e-9, 100. * r.error, 100. * r.min_error,
                        100. * r.max_error, r.counted.total() / r.seconds * 1e-9);
            if (r.lines_read_first) std::printf("   %.0f%% of the lines read first", std::max(0., 100. * *r.lines_read_first));
            std::printf("\n");
        }
        std::printf("  Traffic of the idle machine removed. For the normal CPU writes, the error is on the writes only.\n");
    }

    void settle()
    {
        Settle_options o;
        o.drift = options.drift;
        if (options.quick)
        {
            o.warm_up_repeats = 2;
            o.gaps = { 0., 1e-2 };
            o.gap_repeats = 10;
            o.same_pairs = 5;
            if (!options.drift_given) o.drift = 3.;
        }
        const Settings before = conditions();
        const Settle s = measure_settling(topology, open_gpu(), o, progress);
        s.save(dir);
        save_settings(dir, "settle_settings", before);
        std::printf("\nWarm-up after %.1f s of sleep\n  %-17s %12s %12s   %s\n", o.idle, "load", "steady pass",
                    "first pass", "steady after");
        for (const auto& w : s.warm_ups)
        {
            std::printf("  %-17s %9.2f ms %11.2fx   ", w.load.c_str(), w.steady_seconds * 1e3, w.first_slowdown);
            if (w.settled_after)
                std::printf("%.0f ms (within %.0f%%)\n", *w.settled_after * 1e3, 100. * w.band);
            else
                std::printf("cannot tell: moves by %.0f%% even at the end\n", 100. * w.band);
        }
        std::printf("\nSleeping between two passes: how much slower is the next one?\n");
        for (size_t i = 0; i < s.gaps.size(); i++)
        {
            const auto& g = s.gaps[i];
            if (!i || g.load != s.gaps[i - 1].load) std::printf("%s  %-17s", i ? "\n" : "", g.load.c_str());
            std::printf("  %g ms: x%.2f", g.gap * 1e3, g.slowdown);
        }
        std::printf("\n\nA load compared with itself (should contain 0)\n");
        for (const auto& x : s.same)
            std::printf("  %-17s %+.2f%%, 95%% interval %+.2f%% to %+.2f%%\n",
                        x.load.c_str(),
                        100. * x.difference.relative,
                        100. * x.difference.low,
                        100. * x.difference.high);
        if (s.drift.empty()) return;
        std::printf("\nCPU and GPU copy together, GB/s\n  %6s %8s %8s %9s %9s %8s  %s\n",
                    "second",
                    "CPU",
                    "GPU",
                    "CPU MHz",
                    "GPU MHz",
                    "watts",
                    "GPU throttling");
        for (size_t i = 0; i < s.drift.size(); i += i + 1 < 5 ? 1 : 5)
        {
            const auto& d = s.drift[i];
            std::printf("  %6.0f %8.1f %8s %9s %9s %8s  %s\n",
                        d.time,
                        d.cpu_bytes_per_second * 1e-9,
                        text(d.gpu_bytes_per_second, 1, 1e-9).c_str(),
                        text(d.cpu_mhz, 0).c_str(),
                        text(d.gpu_mhz, 0).c_str(),
                        text(d.package_watts, 1).c_str(),
                        d.throttling.c_str());
        }
    }

    void bandwidth()
    {
        Bandwidth_options o;
        o.pair_all = options.pair_all;
        if (options.placement_given) o.placements = { options.experiment.placement };
        o.rounds = options.experiment.rounds;
        o.seconds = options.experiment.seconds;
        o.warm_up = options.experiment.warm_up;
        auto before = conditions();
        before.emplace_back("seconds", std::to_string(o.seconds));
        before.emplace_back("rounds", std::to_string(o.rounds));
        before.emplace_back("warm_up_s", std::to_string(o.warm_up));
        before.emplace_back("pair_all", o.pair_all ? "yes" : "no");
        const Bandwidth b = measure_bandwidth(topology, open_gpu(), o, progress);
        b.save(dir);
        save_settings(dir, "bandwidth_settings", before);
        std::printf("\nGB/s that the program reads and writes\n\n  alone\n");
        std::map<std::pair<std::string, std::string>, double> alone;
        for (const auto& x : b.alone)
        {
            alone[{ x.device, x.op }] = x.bytes_per_second;
            std::printf("  %-10s %-6s %7.1f\n", x.device.c_str(), x.op.c_str(), x.bytes_per_second * 1e-9);
        }
        if (b.together.empty()) return;
        std::printf("\n  together, and the change from alone\n");
        std::string previous;
        for (size_t i = 0; i < b.together.size(); ++i)
        {
            const auto& x = b.together[i];
            if (previous != x.device)
            {
                std::printf("  %-16s %-16s %8s\n", x.device.c_str(), "gpu", "combined");
                previous = x.device;
            }
            std::vector<double> combined;
            for (const auto& r : b.rounds)
                combined.push_back(r.together[i].cpu_bytes_per_second + r.together[i].gpu_bytes_per_second);
            const double cpu = x.cpu_bytes_per_second, gpu_rate = x.gpu_bytes_per_second;
            std::printf("  %-5s %4.1f %+4.0f%%  %-5s %4.1f %+4.0f%% %8.1f\n",
                        x.cpu_op.c_str(),
                        cpu * 1e-9,
                        100. * (cpu / alone[{ x.device, x.cpu_op }] - 1.),
                        x.gpu_op.c_str(),
                        gpu_rate * 1e-9,
                        100. * (gpu_rate / alone[{ "gpu", x.gpu_op }] - 1.),
                        median(combined) * 1e-9);
        }
    }

    void experiment()
    {
        const auto& command = options.command;
        const auto& e = options.experiment;
        const auto stamp = std::chrono::system_clock::now().time_since_epoch();
        const auto parent = dir + "/" + command + "-" +
                            std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(stamp).count());
        if (!std::filesystem::create_directory(parent)) throw std::runtime_error("experiment directory already exists");
        dir = parent;
        auto metadata = conditions();
        metadata.insert(metadata.end(),
                        { { "format", "1" },
                          { "command", command },
                          { "placement", e.placement },
                          { "warm_up_s", std::to_string(e.warm_up) },
                          { "seconds", std::to_string(e.seconds) },
                          { "seed", std::to_string(e.seed) },
                          { "rounds", std::to_string(e.rounds) },
                          { "quick", options.quick ? "yes" : "no" } });
        if (command == "saturation")
        {
            Saturation_options o;
            o.seconds = e.seconds;
            o.warm_up = e.warm_up;
            o.rounds = e.rounds;
            o.seed = e.seed;
            o.threshold = options.threshold;
            o.bytes = e.cpu_bytes;
            o.gpu = options.gpu_options;
            if (!options.placement_given)
                for (auto& [key, v] : metadata)
                    if (key == "placement") v = "each core type, then all";
            if (options.placement_given) o.placements = { e.placement };
            if (options.quick)
            {
                o.cpu_ops = { Cpu_op::READ, Cpu_op::COPY };
                o.gpu_ops = { Gpu_op::READ, Gpu_op::COPY };
                o.groups = { 1, 64, 1024 };
            }
            const auto result = measure_saturation(topology, chosen, o, progress);
            result.save(dir);
            metadata.emplace_back("threshold", std::to_string(o.threshold));
            for (const auto& p : result.peaks)
                std::printf("%s %s %.2f GB/s at %zu workers, threshold at %zu\n",
                            p.device.c_str(),
                            p.op.c_str(),
                            p.peak * 1e-9,
                            p.best,
                            p.enough);
        }
        else
        {
            const auto kind = command == "idle"      ? Experiment_kind::IDLE
                              : command == "loaded"  ? Experiment_kind::LOADED
                              : command == "sharing" ? Experiment_kind::SHARING
                                                     : Experiment_kind::POWER;
            if (command == "loaded" && !chosen && options.use_gpu)
                throw std::invalid_argument("loaded needs a GPU or --no-gpu for the CPU control");
            const bool needs_gpu = !(command == "idle" && e.probe == Probe::CPU);
            if (chosen && needs_gpu)
            {
                Gpu_options go = options.gpu_options;
                if (!options.gpu_bytes_given && (command == "loaded" || command == "sharing"))
                    go.bytes = e.probe == Probe::GPU && command == "loaded"
                                 ? std::max<size_t>(16u << 20, (e.window + 16383) / 16384 * 4096)
                                 : 16u << 20;
                gpu = std::make_unique<Gpu>(*chosen, go);
                metadata.emplace_back("gpu_groups", std::to_string(gpu->groups()));
                metadata.emplace_back("gpu_memory", gpu->memory_type().name());
            }
            const auto result = measure_experiment(kind, topology, gpu.get(), e, progress);
            result.save(dir);
            metadata.insert(metadata.end(),
                            { { "cpu_op", command == "power" ? "compute" : to_string(e.cpu_op) },
                              { "gpu_op", command == "power" ? "compute" : to_string(e.gpu_op) },
                              { "probe", e.probe == Probe::CPU ? "cpu" : "gpu" },
                              { "probe_cpu", std::to_string(result.probe_cpu) },
                              { "chains", std::to_string(e.chains) },
                              { "stride_lines", std::to_string(e.stride) },
                              { "probe_window", std::to_string(e.window) },
                              { "batch_reads", "1024" },
                              { "request_huge_pages", e.huge_pages ? "yes" : "no" },
                              { "cpu_ids", join(result.cpus) },
                              { "cpu_bytes", std::to_string(result.cpu_bytes) },
                              { "gpu_bytes", std::to_string(result.gpu_bytes) },
                              { "cpu_peak", std::to_string(result.cpu_peak) },
                              { "gpu_peak", std::to_string(result.gpu_peak) },
                              { "burst_seconds", std::to_string(e.burst_seconds) },
                              { "steps",
                                std::to_string(e.steps               ? e.steps
                                               : command == "loaded" ? 12
                                                                     : 5) } });
            if (result.probe_huge_bytes)
                metadata.emplace_back("probe_huge_bytes", std::to_string(*result.probe_huge_bytes));
            const auto valid =
              std::count_if(result.rows.begin(), result.rows.end(), [](const auto& r) { return r.trial.valid(); });
            std::cout << valid << " of " << result.rows.size() << " trials cover the measurement interval\n";
        }
        if (const auto b = measure_background())
            metadata.emplace_back("background_after_bytes_per_s", std::to_string(b->median));
        save_settings(dir, "settings", metadata);
    }

    void caches()
    {
        Cache_options o;
        if (options.quick) o.rounds = 1;
        const Settings before = conditions();
        Cache_bandwidth c = measure_cache_bandwidth(topology, open_gpu(), o, progress);
        c.save(dir); // already: a driver that fails in what follows must not lose it
        save_settings(dir, "cache_settings", before);
        Latency_options lo;
        lo.everywhere = options.latency;
        lo.rounds = o.rounds;
        const Cache_latency latency = measure_cache_latency(topology, open_gpu(), lo, progress);
        latency.save(dir);
        use_latency(c, latency, topology);
        c.save(dir);
        if (!latency.levels.empty())
            std::printf("\nLatency of a random read\n  %-10s %-5s %10s %22s %8s\n", "device", "level", "size",
                        "for each, all working", "ns");
        for (const auto& l : latency.levels)
            if (l.bytes)
                std::printf("  %-10s %-5s ~%6zu KB %19zu KB %8.1f\n", l.device.c_str(), l.name.c_str(), l.bytes >> 10,
                            l.share >> 10, l.ns);
            else
                std::printf("  %-10s %-5s %10s %22s %8.1f\n", l.device.c_str(), l.name.c_str(), "", "", l.ns);
        std::printf("\nCaches, GB/s that the program reads or writes, all the threads together\n  %-10s %-5s %10s %8s %9s %9s\n",
                    "device", "level", "size", "threads", "read", "write");
        for (const auto& l : c.levels)
            std::printf("  %-10s %-5s %1s%6zu KB %8s %9.0f %9.0f\n", l.device.c_str(), l.name.c_str(), l.declared ? "" : "~",
                        l.bytes >> 10, l.threads ? std::to_string(l.threads).c_str() : "-", l.read * 1e-9, l.write * 1e-9);
        std::printf("  ~: not declared, estimated from the latency, or else from where the bandwidth falls\n");
        if (c.possible.empty())
            std::printf("\nNo sign of a system cache. One less than about 4 times larger than the last cache above "
                        "would be missed.\n");
        else
            std::printf("\nPossible system cache: look at the curve, and see if the sizes agree\n");
        for (const auto& p : c.possible)
            std::printf(
              "  %-10s ~%4zu MB   read %4.0f, then %4.0f GB/s   write %4.0f, then %4.0f GB/s   noise %.0f%%\n",
              p.device.c_str(),
              p.bytes >> 20,
              p.read * 1e-9,
              p.dram_read * 1e-9,
              p.write * 1e-9,
              p.dram_write * 1e-9,
              100. * p.noise);
    }

    void memory()
    {
        if (!chosen) throw std::invalid_argument("memory: a GPU is needed");
        Memory_options o;
        if (options.quick) o.rounds = 1;
        const Settings before = conditions();
        const Gpu_memories m = measure_gpu_memories(topology, *chosen, o, progress);
        m.save(dir);
        save_settings(dir, "memory_settings", before);

        std::printf("\nKinds of memory for the GPU\n");
        for (const auto& t : m.memories)
            std::printf("  %2d  %s%s\n", t.index, t.name().c_str(), t.index == m.usual ? "  <- the other benchmarks" : "");
        const auto line = [&](const char* const label, const auto& items, const auto& wanted, const auto& value, const double scale)
        {
            std::printf("  %-30s", label);
            for (const auto& t : m.memories)
            {
                std::vector<double> values;
                for (const auto& x : items)
                    if (x.memory == t.index && wanted(x)) values.push_back(value(x) * scale);
                std::printf(" %8.1f", values.empty() ? 0. : median(values));
            }
            std::printf("\n");
        };
        std::printf("\nMedian of the rounds\n  %-30s", "memory");
        for (const auto& t : m.memories)
            std::printf(" %8d", t.index);
        std::printf("\n");
        const std::string none = "none";
        for (const auto& mix : m.rates)
        {
            if (&mix - m.rates.data() >= (long)(m.rates.size() / m.memories.size() / o.rounds)) break; // the first round has them all
            const auto same = [&](const Gpu_memories::Rate& x) { return x.cpu_op == mix.cpu_op && x.gpu_op == mix.gpu_op; };
            const std::string with_cpu = mix.cpu_op == none ? "" : ", CPU " + mix.cpu_op;
            const std::string with_gpu = mix.gpu_op == none ? "" : ", GPU " + mix.gpu_op;
            if (mix.gpu_op != none)
                line(("GPU " + mix.gpu_op + with_cpu + ", GB/s").c_str(), m.rates, same,
                     [](const auto& x) { return x.gpu_bytes_per_second; }, 1e-9);
            if (mix.cpu_op != none)
                line(("CPU " + mix.cpu_op + with_gpu + ", GB/s").c_str(), m.rates, same,
                     [](const auto& x) { return x.cpu_bytes_per_second; }, 1e-9);
        }
        for (const size_t kb : { 16, 1024, 131072 })
        {
            const auto here = [&](const auto& x) { return x.window == kb << 10; };
            const std::string size = kb < 1024 ? std::to_string(kb) + " KB" : std::to_string(kb >> 10) + " MB";
            line(("GPU read in " + size + ", GB/s").c_str(), m.windows, here, [](const auto& x) { return x.read; }, 1e-9);
            line(("GPU write in " + size + ", GB/s").c_str(), m.windows, here, [](const auto& x) { return x.write; }, 1e-9);
            line(("GPU latency in " + size + ", ns").c_str(), m.latencies, here, [](const auto& x) { return x.ns; }, 1.);
        }
    }
};
}

int
main(int argc, char** argv)
{
    try
    {
        const std::string first = argc > 1 ? argv[1] : "";
        if (first == "-h" || first == "--help" || first == "help")
        {
            std::cout << usage;
            return 0;
        }
        const Options o = parse(argc, argv);
        const bool all = o.command == "all";
        const bool experiment = o.command == "saturation" || o.command == "loaded" || o.command == "idle" ||
                                o.command == "sharing" || o.command == "power";
        if (!all && !experiment && o.command != "inventory" && o.command != "counters" && o.command != "settle" &&
            o.command != "bandwidth" && o.command != "caches" && o.command != "memory")
            throw std::invalid_argument("unknown command " + o.command);
        Session s(o);
        if (o.use_gpu && !s.chosen) std::cerr << "no integrated GPU found: CPU only\n";
        if (experiment) s.experiment();
        if (all || o.command == "inventory") s.inventory();
        if (all && !Counters().has_dram())
            std::printf("\nB1 skipped: this machine has no DRAM counter to check\n");
        else if (all || o.command == "counters")
            s.counters();
        if (all || o.command == "settle") s.settle();
        if (all || o.command == "bandwidth") s.bandwidth();
        if (all || o.command == "caches") s.caches();
        if (all && !s.chosen)
            std::printf("\nMemories skipped: no GPU to test\n");
        else if (all || o.command == "memory")
            s.memory();
        std::printf("\nresults in %s\n", s.dir.c_str());
    }
    catch (const std::invalid_argument& e)
    {
        std::cerr << "uma-bench: " << e.what() << "\n\n" << usage;
        return 2;
    }
    catch (const std::exception& e)
    {
        std::cerr << "uma-bench: " << e.what() << "\n";
        return 1;
    }
}
