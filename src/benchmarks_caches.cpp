#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>

#include "benchmarks_common.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
using Point = Cache_bandwidth::Point;
using Level = Cache_bandwidth::Level;

constexpr double warm_up = 0.3;  // seconds, once per device: the measures then follow each other without a pause
constexpr double skipped = 0.02; // seconds, at the start of each measure: the caches still hold the previous window
constexpr size_t fine_from = 4u << 20; // bytes, for all the threads: finer steps from here on if no cache is declared
constexpr size_t reach =
  512u << 20; // bytes, for all the threads of the CPU: well beyond the largest system caches (96 MB)

// 1, 1.5, 2, 3, 4, 6, 8... times 'first', up to 'last'. From 'fine' on, 1.25 and 1.75 too: a small step needs more
// points.
std::vector<size_t>
window_sizes(const size_t first, const size_t last, const size_t fine)
{
    std::vector<size_t> v;
    for (size_t w = first; w <= last; w *= 2)
        for (size_t quarter = 0; quarter < 4; quarter++)
        {
            const size_t x = w + w / 4 * quarter;
            if (x <= last && (quarter % 2 == 0 || x >= fine)) v.push_back(x);
        }
    return v;
}

// One of the windows that do not depend on 'fine'.
bool
is_coarse(size_t window)
{
    while (window && window % 2 == 0)
        window /= 2;
    return window == 1 || window == 3;
}

// Bytes of a cache for each of the 'cpus', when they all use their caches at the same time. 0: no such cache for one of
// them, or its size is not declared.
size_t
share(const std::vector<Cache>& caches, const std::vector<int>& cpus)
{
    size_t smallest = 0;
    for (const int cpu : cpus)
    {
        const auto uses = [](const Cache& c, const int x) { return std::count(c.cpus.begin(), c.cpus.end(), x) > 0; };
        const auto cache = std::find_if(caches.begin(), caches.end(), [&](const Cache& c) { return uses(c, cpu); });
        if (cache == caches.end() || !cache->bytes) return 0;
        const auto users = std::count_if(cpus.begin(), cpus.end(), [&](const int x) { return uses(*cache, x); });
        const size_t part = cache->bytes / (size_t)users;
        smallest = smallest ? std::min(smallest, part) : part;
    }
    return smallest;
}

// Bytes of the last declared cache for each of the 'cpus'. 0: nothing is declared.
size_t
last_declared(const Topology& topology, const std::vector<int>& cpus)
{
    return std::max(share(topology.l2(), cpus), share(topology.l3(), cpus));
}

// The levels whose size is known, with the window that measures each of them: half of the L1, then halfway (in ratio)
// between what the level above holds and what this one holds. Nothing if the L1 or the L2 is not declared.
std::vector<Level>
declared_levels(const Topology& topology, const std::string& device, const std::vector<int>& cpus)
{
    std::vector<Level> levels;
    const std::vector<std::pair<const char*, const std::vector<Cache>*>> all = { { "L1", &topology.l1() },
                                                                                 { "L2", &topology.l2() },
                                                                                 { "L3", &topology.l3() } };
    const std::vector<Cache>* above = nullptr;
    for (const auto& [name, caches] : all)
    {
        // With all the cores, their L2 together may be as large as the L3, which then never works alone: use fewer
        // cores.
        std::vector<int> some = cpus;
        while (some.size() > 1 && above && share(*caches, some) && share(*caches, some) < 2 * share(*above, some))
            some.pop_back();
        const size_t here = share(*caches, some), before = above ? share(*above, some) : here / 4;
        if (!here || !before || here < 2 * before) break;
        Level l;
        l.device = device;
        l.name = name;
        l.declared = true;
        l.threads = some.size();
        for (const auto& c : *caches)
            if (std::count(c.cpus.begin(), c.cpus.end(), some[0])) l.bytes = c.bytes;
        const double middle = std::sqrt((double)here * (double)before);
        l.window = (size_t)std::max(middle, 1.5 * (double)before) / 4096 * 4096; // 1.5: or the level above still helps
        levels.push_back(l);
        above = caches;
    }
    if (levels.size() < 2) levels.clear();
    return levels;
}

double
cpu_rate(Cpu_load& cpu, const Cpu_op op, const size_t window, const double seconds)
{
    constexpr size_t pass =
      4u << 20; // bytes, for one thread: long enough for the clock, short enough to be cut anywhere
    cpu.set_window(window, std::max<size_t>(1, pass / window));
    return steady_rate(cpu.run_for(op, skipped + seconds), skipped, seconds);
}

void
one_cpu_round(const Topology& topology,
              const std::string& placement,
              const Cache_options& o,
              const Progress& say,
              Cache_bandwidth& result)
{
    const std::string device = "cpu " + placement;
    const auto cpus = topology.place(Placement::parse(placement));
    const size_t all = std::max(beyond_caches(topology, 4, cpus), reach);
    Cpu_load cpu(cpus, all / cpus.size());
    say(device);
    cpu.run_for(Cpu_op::COPY, warm_up);
    const size_t known = last_declared(topology, cpus);
    for (const size_t w : window_sizes(4096, cpu.bytes_per_thread(), known ? known : fine_from / cpus.size()))
        result.points.push_back(
          { device, w, cpu_rate(cpu, Cpu_op::READ, w, o.seconds), cpu_rate(cpu, Cpu_op::WRITE, w, o.seconds) });
    for (auto& l : declared_levels(topology, device, cpus))
    {
        std::unique_ptr<Cpu_load> fewer;
        if (l.threads < cpus.size())
        {
            fewer =
              std::make_unique<Cpu_load>(std::vector<int>(cpus.begin(), cpus.begin() + (long)l.threads), l.window);
            fewer->run_for(Cpu_op::COPY, warm_up);
        }
        Cpu_load& used = fewer ? *fewer : cpu;
        l.read = cpu_rate(used, Cpu_op::READ, l.window, o.seconds);
        l.write = cpu_rate(used, Cpu_op::WRITE, l.window, o.seconds);
        result.levels.push_back(l);
    }
}

// Time per byte in a window w, when a cache too small for it still serves a part of it: a - b / w. With b = 0, the
// cache does not help any more.
struct Tail
{
    double a = 0., b = 0.;
    double error = 0.; // sum of the squares, relative
    double at(const size_t window) const { return a - b / (double)window; }
};

Tail
fit_tail(const std::vector<Point>& points, const size_t from, const size_t to, double Point::* const rate)
{
    double k = 0., kx = 0., kxx = 0., kt = 0., kxt = 0.;
    for (size_t i = from; i < to; i++)
    {
        const double t = 1. / (points[i].*rate), x = 1. / (double)points[i].window, weight = 1. / (t * t);
        k += weight;
        kx += weight * x;
        kxx += weight * x * x;
        kt += weight * t;
        kxt += weight * x * t;
    }
    Tail f;
    const double det = k * kxx - kx * kx;
    if (det > 1e-12 * k * kxx) f.b = std::max(0., (kx * kt - k * kxt) / det);
    f.a = (kt + f.b * kx) / k;
    for (size_t i = from; i < to; i++)
        f.error += std::pow(1. - f.at(points[i].window) * (points[i].*rate), 2.);
    return f;
}
}

std::vector<Cache_bandwidth::Point>
one_gpu_cache_round(Gpu& gpu, const double seconds, const size_t fine, const size_t last)
{
    std::vector<Point> points;
    gpu.set_window(0, 0);
    gpu.run_for(Gpu_op::COPY, warm_up);
    double rates[2] = { 100e9, 100e9 }; // of the previous window: sets the length of a pass, about 2 ms
    for (const size_t w : window_sizes(1024, std::min(last, gpu.all_bytes()), fine))
    {
        for (const auto op : { Gpu_op::READ, Gpu_op::WRITE })
        {
            double& rate = rates[op == Gpu_op::WRITE];
            gpu.set_window(w, (size_t)std::ceil(rate * 2e-3 / (double)w));
            rate = steady_rate(gpu.run_for(op, skipped + seconds), skipped, seconds);
        }
        points.push_back({ "gpu", w, rates[0], rates[1] });
    }
    gpu.set_window(0, 0);
    return points;
}

std::optional<Cache_bandwidth::Possible>
find_possible_cache(const std::vector<Cache_bandwidth::Point>& all, const size_t known)
{
    // Chosen on invented curves, with four windows per doubling: no false alarm, even with 10% of noise.
    constexpr double smallest_step = 0.1, noises = 4., better = 6.;
    constexpr size_t part = 3; // points, at least, on each side of the step

    std::vector<Point> points; // where the known cache hardly helps any more
    for (const auto& p : all)
        if (known && p.window >= 2 * known && p.read > 0. && p.write > 0.) points.push_back(p);
    const size_t n = points.size();
    if (n < 2 * part) return {};

    std::optional<Cache_bandwidth::Possible> found;
    double clearest = 0.;
    for (double Point::* const rate : { &Point::read, &Point::write }) // some caches hold only one of them
    {
        size_t cut = 0;
        Tail before, after;
        for (size_t i = part; i + part <= n; i++)
        {
            const Tail x = fit_tail(points, 0, i, rate), y = fit_tail(points, i, n, rate);
            if (cut && x.error + y.error >= before.error + after.error) continue;
            cut = i;
            before = x;
            after = y;
        }
        const double error = std::max(before.error + after.error, 1e-12), noise = std::sqrt(error / (double)n);
        // in the largest window: what the memory does, against what it would do if the first part went on
        const double step = after.at(points[n - 1].window) / before.at(points[n - 1].window) - 1.;
        if (step < std::max(smallest_step, noises * noise) || step / noise <= clearest) continue;
        if (fit_tail(points, 0, n, rate).error < better * error) continue; // the known cache alone explains the curve
        clearest = step / noise;
        const auto middle = [&](const size_t from, double Point::* const r)
        {
            std::vector<double> v;
            for (size_t i = from; i < from + part; i++)
                v.push_back(points[i].*r);
            return median(v);
        };
        found = Cache_bandwidth::Possible{ points[0].device,
                                           points[cut - 1].window,
                                           middle(cut - part, &Point::read),
                                           middle(cut - part, &Point::write),
                                           middle(n - part, &Point::read),
                                           middle(n - part, &Point::write),
                                           noise };
    }
    return found;
}

std::vector<Cache_bandwidth::Level>
find_cache_levels(const std::vector<Cache_bandwidth::Point>& points)
{
    constexpr double steep = 0.45; // bandwidth ~ window^-slope: 0 in a cache, 1 or more just after its end
    constexpr double same = 1.25;  // two flat parts closer than this are one level, cut by a burst of another program
    struct Flat
    {
        size_t first, last;
    };
    const auto fall = [](const Point& from, const Point& to) // the larger of the two
    { return std::max(from.read / to.read, from.write / to.write); };
    const auto best = [&](const Flat& f) // of the whole part: a disturbed window must not stand for it
    {
        Point p = points[f.first];
        for (size_t i = f.first; i <= f.last; i++)
        {
            p.read = std::max(p.read, points[i].read);
            p.write = std::max(p.write, points[i].write);
        }
        return p;
    };

    std::vector<Flat> parts;
    for (size_t i = 0; i < points.size(); i++)
    {
        const bool flat = i && std::log(fall(points[i - 1], points[i])) <
                                 steep * std::log((double)points[i].window / (double)points[i - 1].window);
        if (flat)
            parts.back().last = i;
        else
            parts.push_back({ i, i });
    }
    std::vector<Flat> levels;
    for (const auto& p : parts)
    {
        if (points[p.last].window < 2 * points[p.first].window) continue; // in the middle of a fall
        if (!levels.empty() && fall(points[levels.back().last], best(p)) < same)
            levels.back().last = p.last;
        else
            levels.push_back(p);
    }
    if (!levels.empty() && levels.back().last + 1 == points.size()) levels.pop_back(); // the DRAM

    std::vector<Level> out;
    for (const auto& f : levels)
    {
        // half of the size: far enough from the end, and from the level above, which still helps just after its own end
        size_t i = f.last;
        while (i > f.first && points[i].window > points[f.last].window / 2)
            i--;
        Level l;
        l.device = points[i].device;
        l.name = "L" + std::to_string(out.size() + 1);
        l.bytes = points[f.last].window;
        l.window = points[i].window;
        l.read = points[i].read;
        l.write = points[i].write;
        out.push_back(l);
    }
    return out;
}

Cache_bandwidth
measure_cache_bandwidth(const Topology& topology, Gpu* const gpu, const Cache_options& o, const Progress& progress)
{
    if (!(o.seconds > 0.) || !o.rounds) throw std::invalid_argument("measure_cache_bandwidth: nothing to measure");
    auto placements = placements_or_all(topology, o.placements);
    if (o.placements.empty()) placements.push_back(topology.kinds()[0].name + ":1");
    std::vector<Cache_bandwidth> rounds(o.rounds);
    for (size_t i = 0; i < o.rounds; i++)
    {
        const std::string round = "caches, round " + std::to_string(i + 1) + " of " + std::to_string(o.rounds) + ": ";
        const Progress say = [&](const std::string& text)
        {
            if (progress) progress(round + text);
        };
        for (const auto& p : placements)
            one_cpu_round(topology, p, o, say, rounds[i]);
        if (!gpu) continue;
        say("gpu");
        const auto points = one_gpu_cache_round(*gpu, o.seconds, fine_from, gpu->all_bytes());
        rounds[i].points.insert(rounds[i].points.end(), points.begin(), points.end());
    }

    // the same measures in all the rounds
    const auto middle = [&](const auto& value)
    {
        std::vector<double> values;
        for (const auto& r : rounds)
            values.push_back(value(r));
        return median(values);
    };
    Cache_bandwidth result = rounds[0];
    for (size_t i = 0; i < result.points.size(); i++)
    {
        result.points[i].read = middle([i](const Cache_bandwidth& r) { return r.points[i].read; });
        result.points[i].write = middle([i](const Cache_bandwidth& r) { return r.points[i].write; });
    }
    for (size_t i = 0; i < result.levels.size(); i++)
    {
        result.levels[i].read = middle([i](const Cache_bandwidth& r) { return r.levels[i].read; });
        result.levels[i].write = middle([i](const Cache_bandwidth& r) { return r.levels[i].write; });
    }

    // the devices whose caches are not declared, then what may come after the known caches of each device
    std::vector<Level> levels;
    for (size_t i = 0; i < result.points.size();)
    {
        const std::string device = result.points[i].device;
        std::vector<Point> points;
        for (; i < result.points.size() && result.points[i].device == device; i++)
            points.push_back(result.points[i]);
        std::vector<Level> known;
        for (const auto& l : result.levels)
            if (l.device == device) known.push_back(l);
        std::vector<int> cpus;
        if (device != "gpu") cpus = topology.place(Placement::parse(device.substr(4))); // after "cpu "
        size_t last = known.empty() ? 0 : last_declared(topology, cpus);
        if (known.empty())
        {
            std::vector<Point> coarse;
            std::copy_if(points.begin(),
                         points.end(),
                         std::back_inserter(coarse),
                         [](const Point& p) { return is_coarse(p.window); });
            known = find_cache_levels(coarse);
            for (auto& l : known)
                l.threads = cpus.size();
            if (!known.empty()) last = known.back().bytes;
        }
        levels.insert(levels.end(), known.begin(), known.end());
        if (auto p = find_possible_cache(points, last))
        {
            p->bytes *= std::max<size_t>(1, cpus.size()); // each thread has its own window
            result.possible.push_back(*p);
        }
    }
    result.levels = levels;
    return result;
}

void
Cache_bandwidth::save(const std::string& dir) const
{
    Csv c(dir + "/cache_curves.csv", { "device", "window_bytes", "read_bytes_per_s", "write_bytes_per_s" });
    for (const auto& x : points)
        c.row(x.device, x.window, x.read, x.write);
    Csv l(dir + "/cache_levels.csv",
          { "device", "level", "size", "bytes", "threads", "window_bytes", "read_bytes_per_s", "write_bytes_per_s" });
    for (const auto& x : levels)
        l.row(x.device, x.name, x.declared ? "declared" : x.by_latency ? "latency" : "found", x.bytes, x.threads, x.window, x.read, x.write);
    Csv p(dir + "/cache_possible.csv",
          { "device",
            "bytes",
            "read_bytes_per_s",
            "write_bytes_per_s",
            "dram_read_bytes_per_s",
            "dram_write_bytes_per_s",
            "noise" });
    for (const auto& x : possible)
        p.row(x.device, x.bytes, x.read, x.write, x.dram_read, x.dram_write, x.noise);
}
}
