#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "benchmarks_common.hpp"
#include "chain.hpp"
#include "clock.hpp"
#include "memory.hpp"
#include "uma_bench/affinity.hpp"
#include "uma_bench/benchmarks.hpp"

namespace uma_bench
{
namespace
{
constexpr size_t smallest = 2048; // bytes of the first window
constexpr double warm_up = 0.3;   // seconds, for the clocks

// 1, 1.5, 2, 3, 4, 6... times the smallest: caches have such sizes.
std::vector<size_t>
windows(const size_t last)
{
    std::vector<size_t> v;
    for (size_t w = smallest; w && w <= last; w *= 2)
        for (const size_t x : { w, w + w / 2 })
            if (x <= last) v.push_back(x);
    return v;
}

// Nanoseconds per read in each window, the mean of the 'cpus', which all work at the same time on their own memory.
std::vector<double>
chase(const std::vector<int>& cpus, const std::vector<size_t>& sizes, const double seconds)
{
    std::vector<std::vector<double>> ns(cpus.size(), std::vector<double>(sizes.size()));
    std::vector<std::atomic<size_t>> ready(2 * sizes.size()); // threads that wait at each meeting point
    std::atomic<bool> stop{ false };
    std::mutex mutex;
    std::exception_ptr error;
    const auto work = [&](const size_t thread)
    {
        const auto meet = [&](const size_t point)
        {
            ready[point]++;
            while (ready[point].load() < cpus.size() && !stop)
                cpu_relax();
        };
        try
        {
            const Pin pin(cpus[thread]);
            const Buffer memory(sizes.back());
            char* const data = memory.data;
            for (size_t begin = 0; begin < memory.bytes; begin += 4096) // the pages now exist
                data[begin] = 0;
            for (size_t s = 0; s < sizes.size() && !stop; s++)
            {
                const size_t links = sizes[s] / link_size;
                write_chain(data, links);
                meet(2 * s);
                constexpr size_t chunk = 4096;
                // One turn: the caches hold what they can. Then half of the next one: its first links may be, by chance, the
                // last ones of the turn before, which even a small cache still holds.
                char* p = follow(data, (links * 3 / 2 + 15) / 16 * 16);
                for (const double begin = now_s(); s == 0 && now_s() < begin + warm_up;) // the clock rises with the work
                    p = follow(p, chunk);
                meet(2 * s + 1);
                const double start = now_s();
                double now = start;
                size_t steps = 0;
                while (now < start + seconds)
                {
                    p = follow(p, chunk);
                    steps += chunk;
                    now = now_s();
                }
                ns[thread][s] = (now - start) / (double)steps * 1e9;
            }
        }
        catch (...)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
            stop = true;
        }
    };
    std::vector<std::thread> threads;
    for (size_t i = 0; i < cpus.size(); i++)
        threads.emplace_back(work, i);
    for (auto& t : threads)
        t.join();
    if (error) std::rethrow_exception(error);
    std::vector<double> mean(sizes.size());
    for (size_t s = 0; s < sizes.size(); s++)
        for (size_t i = 0; i < cpus.size(); i++)
            mean[s] += ns[i][s] / (double)cpus.size();
    return mean;
}

// Without the bursts of the other programs, which only add time: the latency cannot be lower in a larger window.
std::vector<double>
without_bursts(const std::vector<Cache_latency::Point>& points)
{
    std::vector<double> v;
    for (const auto& p : points)
        v.push_back(p.ns);
    for (size_t i = v.size(); i-- > 1;)
        v[i - 1] = std::min(v[i - 1], v[i]);
    return v;
}
}

std::vector<Cache_latency::Level>
find_latency_levels(const std::vector<Cache_latency::Point>& one, const std::vector<Cache_latency::Point>& all)
{
    constexpr double flat = 1.3; // the latency of a level stays within this ratio, over a doubling of the window at least
    constexpr double same = 1.3; // two flat parts closer than this are one level
    // The order changes at each turn. A window 1.5 times larger than a cache then misses it 70% of the time if the cache
    // drops its oldest lines, 58% if it drops them at random. A window 1.33 times larger: 60% and 45%. One that just fits
    // should always hit, but other programs also use the cache.
    constexpr double missed = 0.5;
    const std::vector<double> ns = without_bursts(one), ns_all = without_bursts(all);
    const size_t n = one.size();
    std::vector<double> flats; // latencies
    std::vector<size_t> ends;  // last window of each of these flat parts
    double last_of_flat = 0.;
    bool to_the_end = false;
    for (size_t i = 0; i < n;)
    {
        size_t last = i;
        while (last + 1 < n && ns[last + 1] <= flat * ns[i])
            last++;
        if (one[last].window < 2 * one[i].window)
        {
            i++;
            continue;
        }
        const double middle = ns[(i + last) / 2];
        if (flats.empty() || middle >= same * flats.back())
        {
            flats.push_back(middle);
            ends.push_back(0);
        }
        ends.back() = one[last].window;
        last_of_flat = ns[last];
        to_the_end = last + 1 == n;
        i = last + 1;
    }
    // The windows may stop before the latency of the DRAM is steady. A slow rise is not the end of a cache: it comes from the
    // translation of the addresses.
    if (!flats.empty() && !to_the_end && ns.back() >= same * last_of_flat) flats.push_back(ns.back());
    if (flats.size() < 2) return {};

    const auto end = [](const std::vector<Cache_latency::Point>& points, const std::vector<double>& v, const double limit)
    {
        size_t bytes = 0;
        for (size_t i = 0; i < points.size() && v[i] < limit; i++)
            bytes = points[i].window;
        return bytes;
    };
    const std::string device = one[0].device.substr(0, one[0].device.find(':'));
    std::vector<Cache_latency::Level> levels;
    for (size_t i = 0; i + 1 < flats.size(); i++)
    {
        const double limit = flats[i] + missed * (flats[i + 1] - flats[i]);
        // at most twice the flat part: if the next cache was missed, this one must not take its place
        const size_t bytes = std::min(end(one, ns, limit), 2 * ends[i]), share = all.empty() ? bytes : std::min(bytes, end(all, ns_all, limit));
        levels.push_back({ device, "L" + std::to_string(i + 1), bytes, share, flats[i] });
    }
    levels.push_back({ device, "DRAM", 0, 0, flats.back() });
    return levels;
}

namespace
{
// The cache of one level that a CPU uses. Null: none is listed. Its size may be 0: listed, but not declared.
const Cache*
cache_of(const std::vector<Cache>& level, const int cpu)
{
    const auto c = std::find_if(level.begin(), level.end(),
                                [&](const Cache& x) { return std::count(x.cpus.begin(), x.cpus.end(), cpu) > 0; });
    return c == level.end() ? nullptr : &*c;
}

// The sizes of the L1 and of the L2 are declared, but not the one of the L3.
bool
only_l3_unknown(const Topology& topology, const int cpu)
{
    const Cache *l1 = cache_of(topology.l1(), cpu), *l2 = cache_of(topology.l2(), cpu), *l3 = cache_of(topology.l3(), cpu);
    return l1 && l1->bytes && l2 && l2->bytes && l3 && !l3->bytes;
}

// Every cache of this CPU has a declared size. No L3 at all is fine: many cores have none.
bool
all_declared(const Topology& topology, const int cpu)
{
    const Cache *l1 = cache_of(topology.l1(), cpu), *l2 = cache_of(topology.l2(), cpu);
    return l1 && l1->bytes && l2 && l2->bytes && !only_l3_unknown(topology, cpu);
}
}

std::vector<Cache_latency::Point>
one_gpu_latency_round(Gpu& gpu, const size_t largest)
{
    std::vector<Cache_latency::Point> points;
    gpu.run_for(Gpu_op::COPY, warm_up);
    for (const size_t window : windows(std::min(largest, gpu.all_bytes())))
        if (const auto seconds = gpu.latency(window)) points.push_back({ "gpu", window, *seconds * 1e9 });
    return points;
}

void
use_latency(Cache_bandwidth& result, const Cache_latency& latency, const Topology& topology)
{
    std::vector<Cache_bandwidth::Level> levels;
    for (size_t i = 0; i < result.points.size();)
    {
        const std::string device = result.points[i].device;
        std::vector<Cache_bandwidth::Point> points;
        for (; i < result.points.size() && result.points[i].device == device; i++)
            points.push_back(result.points[i]);
        std::vector<Cache_bandwidth::Level> before, now;
        for (const auto& l : result.levels)
            if (l.device == device) before.push_back(l);
        std::vector<int> cpus;
        if (device != "gpu") cpus = topology.place(Placement::parse(device.substr(4))); // after "cpu "
        const size_t threads = cpus.size();
        size_t above = 0; // bytes that the previous level holds for each thread
        const bool declared = !before.empty() && before[0].declared;
        size_t last = 0; // bytes of the last declared cache
        if (declared && !cpus.empty() && only_l3_unknown(topology, cpus[0])) // the L1 and the L2 stay
        {
            const Cache& l2 = *cache_of(topology.l2(), cpus[0]);
            above = l2.bytes / (size_t)std::count_if(cpus.begin(), cpus.end(), [&](const int x)
                                                     { return std::count(l2.cpus.begin(), l2.cpus.end(), x) > 0; });
            now = before;
            last = l2.bytes;
        }
        for (const auto& l : latency.levels)
        {
            const size_t here = threads == 1 ? l.bytes : l.share;
            if (l.device != device.substr(0, device.find(':')) || here < above + above / 2 || !here) continue;
            if (declared && (now.size() != 2 || l.bytes < 2 * last)) continue; // only the L3 is missing
            const double middle = above ? std::max(std::sqrt((double)here * (double)above), 1.5 * (double)above)
                                        : (double)here / 2.; // as for the declared levels
            const auto far = [&](const Cache_bandwidth::Point& p) { return std::fabs(std::log((double)p.window / middle)); };
            const auto p = *std::min_element(points.begin(), points.end(),
                                             [&](const auto& a, const auto& b) { return far(a) < far(b); });
            Cache_bandwidth::Level x;
            x.device = device;
            x.name = declared ? "L3" : l.name;
            x.by_latency = true;
            x.bytes = l.bytes;
            x.threads = threads;
            x.window = p.window;
            x.read = p.read;
            x.write = p.write;
            now.push_back(x);
            above = here;
        }
        if (now.empty() || (declared && now.size() == before.size()))
        {
            levels.insert(levels.end(), before.begin(), before.end());
            continue;
        }
        levels.insert(levels.end(), now.begin(), now.end());
        // one more step after the last cache? It has changed
        auto& possible = result.possible;
        possible.erase(std::remove_if(possible.begin(), possible.end(), [&](const auto& p) { return p.device == device; }),
                       possible.end());
        if (auto p = find_possible_cache(points, above))
        {
            p->bytes *= std::max<size_t>(1, threads); // each thread has its own window
            possible.push_back(*p);
        }
    }
    result.levels = levels;
}

Cache_latency
measure_cache_latency(const Topology& topology, Gpu* const gpu, const Latency_options& o, const Progress& progress)
{
    if (!(o.seconds > 0.) || !std::isfinite(o.seconds) || !o.rounds || o.largest < 4 * smallest || o.largest / link_size > UINT32_MAX)
        throw std::invalid_argument("measure_cache_latency: nothing to measure");
    for (const auto& kind : topology.kinds())
    {
        const auto cpus = topology.place(Placement::parse(kind.name + ":0"));
        if ((o.everywhere || !all_declared(topology, cpus.front())) && o.largest / cpus.size() < smallest)
            throw std::invalid_argument("measure_cache_latency: largest needs at least 2048 bytes per active core");
    }
    std::vector<std::vector<Cache_latency::Point>> rounds(o.rounds);
    for (size_t r = 0; r < o.rounds; r++)
    {
        const auto say = [&](const std::string& device)
        {
            if (progress)
                progress("latency, round " + std::to_string(r + 1) + " of " + std::to_string(o.rounds) + ": " + device);
        };
        for (const auto& kind : topology.kinds())
        {
            const auto cpus = topology.place(Placement::parse(kind.name + ":0"));
            if (!o.everywhere && all_declared(topology, cpus[0])) continue;
            for (const size_t threads : cpus.size() > 1 ? std::vector<size_t>{ 1, 0 } : std::vector<size_t>{ 1 })
            {
                const std::string device = "cpu " + kind.name + ":" + std::to_string(threads);
                say(device);
                const auto used = threads ? std::vector<int>{ cpus[0] } : cpus;
                const auto sizes = windows(o.largest / used.size());
                const auto ns = chase(used, sizes, o.seconds);
                for (size_t i = 0; i < sizes.size(); i++)
                    rounds[r].push_back({ device, sizes[i], ns[i] });
            }
        }
        if (!gpu) continue;
        say("gpu");
        const auto points = one_gpu_latency_round(*gpu, o.largest);
        rounds[r].insert(rounds[r].end(), points.begin(), points.end());
    }
    Cache_latency result;
    // An upload may be unavailable in only some rounds. Preserve the order of the first observation per device.
    for (const auto& round : rounds)
        for (const auto& point : round)
        {
            auto pos = std::find_if(result.points.begin(), result.points.end(), [&](const auto& p)
                                    { return p.device == point.device && p.window >= point.window; });
            if (pos == result.points.end() || pos->window != point.window)
                result.points.insert(pos, point);
            else
                pos->ns = std::min(pos->ns, point.ns);
        }
    const auto of = [&](const std::string& device)
    {
        std::vector<Cache_latency::Point> v;
        std::copy_if(result.points.begin(), result.points.end(), std::back_inserter(v),
                     [&](const Cache_latency::Point& p) { return p.device == device; });
        return v;
    };
    std::vector<std::vector<Cache_latency::Level>> found;
    for (const auto& kind : topology.kinds())
        found.push_back(find_latency_levels(of("cpu " + kind.name + ":1"), of("cpu " + kind.name + ":0")));
    found.push_back(find_latency_levels(of("gpu")));
    for (const auto& levels : found)
        result.levels.insert(result.levels.end(), levels.begin(), levels.end());
    return result;
}

void
Cache_latency::save(const std::string& dir) const
{
    Csv c(dir + "/cache_latency.csv", { "device", "window_bytes", "ns" });
    for (const auto& x : points)
        c.row(x.device, x.window, x.ns);
    Csv l(dir + "/cache_latency_levels.csv", { "device", "level", "bytes", "bytes_each_when_all_work", "ns" });
    for (const auto& x : levels)
        l.row(x.device, x.name, x.bytes, x.share, x.ns);
}
}
