// Statistics, result files and the analysis of the benchmarks, on invented measures whose answer is known.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

#include "../src/chain.hpp"
#include "check.hpp"
#include "uma_bench/benchmarks.hpp"

using namespace uma_bench;

namespace
{
bool
near(const double a, const double b)
{
    return std::fabs(a - b) < 1e-9 * (1. + std::fabs(b));
}
}

int
main()
{
    CHECK(near(median({ 3., 1., 2. }), 2.));
    CHECK(near(median({ 4., 1., 2., 3. }), 2.5));
    CHECK(near(quantile({ 0., 10. }, 0.25), 2.5));
    CHECK(near(quantile({ 5. }, 0.9), 5.));
    CHECK_THROWS(median({}));

    std::vector<double> a, b, c;
    for (int i = 0; i < 40; i++)
    {
        a.push_back(100. + i % 7);
        b.push_back(100. + (i + 3) % 7);
        c.push_back(110. + i % 7);
    }
    const Difference same = compare(a, b), slower = compare(a, c);
    CHECK(same.low <= 0. && same.high >= 0.);
    CHECK(slower.low > 0. && slower.relative > 0.09 && slower.relative < 0.11);
    CHECK(slower.low <= slower.relative && slower.relative <= slower.high);

    // differences of counters: a missing value stays missing, it does not become a zero
    Sample s0, s1;
    s0.time = 1.;
    s1.time = 3.;
    s0.dram_read = 10.;
    s1.dram_read = 25.;
    s1.energy_gpu = 4.;
    const Sample d = s1 - s0;
    CHECK(near(d.time, 2.) && d.dram_read && near(*d.dram_read, 15.) && !d.dram_write && !d.energy_gpu);

    // passes of 5 ms; 'speed' gives how much slower a pass is at a given time, 'odd' one disturbed repeat
    const auto invent_curves = [](const auto& speed, const bool odd)
    {
        std::vector<Settle::Curve> curves;
        for (size_t r = 0; r < 5; r++)
        {
            Settle::Curve c;
            c.load = "x";
            c.repeat = r;
            for (double at = 0.; at < 0.6;)
            {
                const double seconds = 0.005 * speed(at) * (odd && r == 2 && at > 0.2 ? 1.5 : 1.);
                c.passes.push_back({ at, seconds });
                at += seconds;
            }
            curves.push_back(c);
        }
        return analyse_warm_up(curves);
    };
    for (const bool odd : { false, true }) // twice slower during the first 50 ms
    {
        const auto w = invent_curves([](const double at) { return at < 0.05 ? 2. : 1.; }, odd);
        CHECK(w.size() == 1 && near(w[0].steady_seconds, 0.005) && near(w[0].first_slowdown, 2.));
        CHECK(near(w[0].band, 0.05));
        CHECK(w[0].settled_after && *w[0].settled_after >= 0.04 - 1e-9 && *w[0].settled_after <= 0.06 + 1e-9);
    }
    const auto flat = invent_curves([](double) { return 1.; }, false);
    CHECK(flat[0].settled_after && *flat[0].settled_after == 0.);
    // faster for a while, as when a chip gets hot: steady only after that
    const auto boost = invent_curves([](const double at) { return at < 0.25 ? 0.8 : 1.; }, false);
    CHECK(boost[0].settled_after && *boost[0].settled_after >= 0.2 && *boost[0].settled_after <= 0.3);
    // jumps all the time, in all the repeats: no answer rather than a wrong one
    const auto noise = invent_curves([](const double at) { return (int)(at / 0.03) % 2 ? 1.6 : 1.; }, false);
    CHECK(!noise[0].settled_after && noise[0].band > 0.15);
    CHECK_THROWS(analyse_warm_up({ Settle::Curve{} }));
    CHECK(analyse_warm_up({}).empty());

    const Topology topology = Topology::from_xml(std::string(TEST_DATA) + "/core_ultra_7_165h.xml");
    // 'slow_pair': the pair 0-1 alone; 'slow_cpu': CPU 3 with all those that share only the L3 with it
    const auto invent = [&](const double e_same_l2, const double slow_pair, const double slow_cpu)
    {
        std::vector<Neighbour_pair> pairs;
        for (const auto& x : topology.cpus())
            for (const auto& y : topology.cpus())
            {
                if (x.os >= y.os) continue;
                double ns = 0.;
                switch (topology.distance(x.os, y.os))
                {
                    case Distance::SAME_CORE:
                        ns = 10.;
                        break;
                    case Distance::SAME_L2:
                        ns = e_same_l2;
                        break;
                    case Distance::SAME_L3:
                        ns = x.os == 3 || y.os == 3 ? slow_cpu : 50.;
                        break;
                    default:
                        ns = 90.;
                }
                pairs.push_back({ x.os, y.os, x.os == 0 && y.os == 1 ? slow_pair : ns });
            }
        return analyse_neighbours(topology, pairs);
    };
    CHECK(invent(25., 50., 50.).surprises.empty());
    CHECK(invent(25., 50., 50.).groups.size() == 8);
    CHECK(invent(70., 50., 50.).surprises.size() == 1); // two E-cores of one L2, slower than across the L3
    CHECK(invent(25., 200., 50.).surprises.empty());
    CHECK(invent(25., 50., 100.).surprises.size() == 2); // once with the P-cores, once with the E-cores
    CHECK(invent(25., 50., 100.).surprises[0].find("CPUs 3 (100 ns)") != std::string::npos);

    const std::string path = "test_analysis.csv";
    {
        Csv csv(path, { "name", "value", "missing" });
        csv.row("plain", 1.5, std::optional<double>());
        csv.row("with, comma and \"quotes\"", (size_t)3, std::optional<double>(0.25));
        CHECK_THROWS(csv.row("too short"));
    }
    std::ifstream f(path);
    std::stringstream text;
    text << f.rdbuf();
    std::remove(path.c_str());
    CHECK(text.str() == "name,value,missing\nplain,1.5,\n\"with, comma and \"\"quotes\"\"\",3,0.25\n");
    CHECK_THROWS(Csv("/does/not/exist.csv", { "a" }));

    CHECK(near(expected_traffic(Cpu_op::COPY, 8.).total(), 12.));
    CHECK(near(expected_traffic(Cpu_op::COPY_NT, 8.).total(), 8.));
    CHECK(near(expected_traffic(Gpu_op::COPY, 8.).total(), 8.));
    CHECK(near(expected_traffic(Cpu_op::COMPUTE, 8.).total(), 0.));
    // caches: 1, 1.5, 2, 3, 4... KB; 'rate' gives the bandwidth in a window
    const auto invent_levels = [](const auto& rate, const size_t last)
    {
        std::vector<Cache_bandwidth::Point> points;
        for (size_t w = 1024; w <= last; w *= 2)
            for (const size_t x : { w, w + w / 2 })
                if (x <= last) points.push_back({ "gpu", x, rate(x), rate(x) / 2. });
        return find_cache_levels(points);
    };
    const auto stairs = [](const size_t w) { return w <= 128u << 10 ? 2000e9 : w <= 4u << 20 ? 900e9 : 80e9; };
    auto levels = invent_levels(stairs, 64u << 20);
    CHECK(levels.size() == 2 && levels[0].name == "L1" && levels[0].bytes == 128u << 10 && near(levels[0].read, 2000e9));
    CHECK(levels[1].name == "L2" && levels[1].bytes == 4u << 20 && near(levels[1].write, 450e9) && !levels[1].declared);
    // the last cache is larger than the largest window: it is taken for the DRAM, which is why the windows go far
    CHECK(invent_levels(stairs, 3u << 20).size() == 1);
    // a real one falls over several windows, and a burst of another program (at 1 MB) does not cut a level in two
    levels = invent_levels(
      [&](const size_t w)
      {
          const double past = (double)w / (double)(4u << 20);
          return w == 1u << 20 ? 500e9 : past <= 1. || past >= 8. ? stairs(w) : 900e9 * std::pow(past, -1.2);
      },
      64u << 20);
    CHECK(levels.size() == 2 && levels[1].bytes == 4u << 20 && near(levels[1].read, 900e9));
    CHECK(invent_levels([](size_t) { return 80e9; }, 64u << 20).empty() && find_cache_levels({}).empty());

    // a hidden cache of 96 MB behind a known one of 8 MB. 'after': the part of the accesses that a cache still serves
    // when the window is x times larger than it. The points are up to 'noise' away from the curve, always in the same
    // way
    const auto search =
      [](const double faster, const auto& after, const double noise, const size_t hidden, const size_t last)
    {
        const auto mix = [&](const size_t w, const size_t size, const double in, const double out)
        {
            const double hits = w <= size ? 1. : after((double)w / (double)size);
            return 1. / (hits / in + (1. - hits) / out);
        };
        std::vector<Cache_bandwidth::Point> points;
        for (size_t w = 1u << 20; w <= last; w *= 2)
            for (const size_t x : { w, w + w / 4, w + w / 2, w + w / 4 * 3 })
            {
                if (x > last) continue;
                const double off = 1. + noise * std::sin(12.9898 * (double)points.size());
                const double rate = off * mix(x, 8u << 20, 2000e9, mix(x, hidden, faster * 300e9, 300e9));
                points.push_back({ "gpu", x, rate, rate / 2. });
            }
        return find_possible_cache(points, 8u << 20);
    };
    const auto sharp = [](double) { return 0.; };
    const auto gradual = [](const double x) { return 1. / x; };
    for (const double faster : { 1.3, 1.5, 2.4 })
        for (const bool slowly : { false, true })
        {
            const auto found = slowly ? search(faster, gradual, 0.02, 96u << 20, 1u << 30)
                                      : search(faster, sharp, 0.02, 96u << 20, 1u << 30);
            CHECK(found && found->device == "gpu" && found->bytes >= 64u << 20 && found->bytes <= 128u << 20);
            CHECK(found && found->read > 1.15 * found->dram_read && found->noise < 0.05 &&
                  near(found->write, found->read / 2.));
        }
    for (const double noise : { 0., 0.02, 0.1 }) // nothing hidden: a known cache that ends slowly is not a new one
        for (const size_t last : { 256u << 20, 1u << 30 })
            CHECK(!search(1., sharp, noise, 96u << 20, last) && !search(1., gradual, noise, 96u << 20, last));
    CHECK(!search(2., sharp, 0.02, 16u << 20, 1u << 30));  // too close to the known one: missed, as documented
    CHECK(!search(2., sharp, 0.02, 96u << 20, 96u << 20)); // the windows stop before its end
    const std::vector<Cache_bandwidth::Point> single = { { "gpu", 1024, 1e9, 1e9 } };
    CHECK(!find_possible_cache({}, 1024) && !find_possible_cache(single, 1024) && !find_possible_cache(single, 0));

    // the chain of the latency: each turn goes once through every link, in another order than the turn before
    for (const size_t links : { 32u, 1000u })
    {
        std::vector<char*> memory(links * link_size / sizeof(char*));
        char* const data = (char*)memory.data();
        write_chain(data, links);
        std::vector<size_t> before;
        const char* p = data;
        for (size_t turn = 0; turn < 9; turn++)
        {
            std::vector<size_t> order;
            for (size_t i = 0; i < links; i++, p = *(char* const*)p)
                order.push_back((size_t)(p - data) / link_size);
            size_t same = 0;
            for (size_t i = 0; turn && i < links; i++)
                same += order[i] == before[i];
            CHECK(order[0] == 0 && same < links / 4);
            before = order;
            std::sort(order.begin(), order.end());
            for (size_t i = 0; i < links; i++)
                if (order[i] != i) CHECK(!"a link is missing");
        }
    }

    // latency: what the sweep gave on a Core Ultra 7 165H, whose real sizes are known. 2, 3, 4, 6... KB
    const std::vector<double> p_one = { 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.2, 2.5, 3.2, 3.4, 3.6, 3.6, 3.5, 3.5, 3.7, 3.7, 3.7, 4.2,
        11.4, 13.6, 15.7, 17.3, 21.4, 67.0, 131.3, 135.5, 134.7, 140.7, 130.9, 128.0 };
    const std::vector<double> p_all = { 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.2, 2.5, 3.2, 3.4, 3.5, 3.5, 3.6, 3.6, 3.6, 3.6, 3.6, 3.8,
        12.3, 19.5, 66.5, 103.0, 122.8, 124.1 };
    const std::vector<double> e_one = { 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9, 4.0, 4.5, 5.1, 5.1, 5.2, 5.5, 5.5, 5.3, 5.3, 5.5, 6.6, 6.0,
        16.2, 16.0, 17.2, 17.2, 19.9, 28.5, 100.5, 111.6, 130.2, 139.5, 131.3, 134.4 };
    const std::vector<double> e_all = { 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.2, 5.2, 6.1, 6.8, 6.9, 7.1, 7.1, 7.2, 7.4, 17.6, 19.2, 20.8, 22.1,
        59.3, 90.6, 124.4, 135.1, 126.4, 141.7 };
    const std::vector<double> lpe_one = { 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.3, 5.8, 6.8, 7.6, 7.8, 8.0, 8.0, 8.0, 8.1, 8.1, 8.1, 8.2, 20.9,
        123.1, 158.5, 160.1, 162.2, 160.6, 159.7, 164.9, 159.4, 161.6, 158.5, 158.5, 156.2 };
    const std::vector<double> gpu_one = { 79.2, 79.5, 87.2, 80.2, 93.6, 81.6, 82.4, 94.3, 86.2, 89.8, 93.5, 93.4, 99.9, 117.8, 144.6, 142.4,
        143.4, 139.2, 139.8, 138.3, 138.3, 145.1, 150.8, 270.4, 322.0, 319.7, 321.8, 321.4, 326.7, 325.1, 324.1, 317.9,
        329.5 };
    // CIX P1: the E-cores go from their L1 to the L3 of 12 MB; after the L2 of the GPU, the latency only rises slowly
    const std::vector<double> cix_e = { 2.2, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 4.1, 25.0, 32.5, 37.1, 38.4, 38.8, 38.8, 39.0, 38.8, 38.9, 38.8,
        38.8, 38.8, 39.3, 39.1, 41.4, 43.7, 48.1, 65.0, 114.7, 143.1, 176.2, 192.1, 207.7, 215.8 };
    const std::vector<double> cix_gpu = { 76.0, 76.0, 76.1, 76.3, 76.4, 76.6, 76.8, 83.6, 78.1, 142.4, 142.4, 134.2, 150.2, 150.0, 141.8, 141.7,
        133.7, 133.7, 141.6, 162.2, 198.6, 461.7, 473.8, 477.7, 484.1, 525.3, 545.0, 566.2, 574.9, 586.1, 589.6,
        646.1, 684.0 };
    const auto latency_curve = [](const std::string& device, const std::vector<double>& ns)
    {
        std::vector<Cache_latency::Point> points;
        for (size_t i = 0; i < ns.size(); i++)
            points.push_back({ device, (size_t)(i % 2 ? 3072 : 2048) << i / 2, ns[i] });
        return points;
    };
    auto found = find_latency_levels(latency_curve("cpu P:1", p_one), latency_curve("cpu P:0", p_all));
    CHECK(found.size() == 4 && found[0].device == "cpu P" && found[3].name == "DRAM" &&
          std::fabs(found[3].ns / 131. - 1.) < 0.05);
    CHECK(found.size() == 4 && found[0].bytes == 48u << 10 && found[1].bytes == 2u << 20 &&
          found[2].bytes >= 16u << 20 && found[2].bytes <= 24u << 20); // the other programs use a part of the L3
    CHECK(found.size() == 4 && found[1].share == 2u << 20 && found[2].share >= 4u << 20 &&
          found[2].share <= 6u << 20); // one L2 per core; 24 MB for 6 cores
    found = find_latency_levels(latency_curve("cpu E:1", e_one), latency_curve("cpu E:0", e_all));
    CHECK(found.size() == 4 && found[0].bytes == 32u << 10 && found[1].bytes == 2u << 20);
    CHECK(found.size() == 4 && found[1].share == 512u << 10 && found[2].share >= 3u << 20 &&
          found[2].share <= 4u << 20); // 2 MB for 4 cores; 24 MB for 8 cores
    found = find_latency_levels(latency_curve("cpu LPE:1", lpe_one)); // no L3
    CHECK(found.size() == 3 && found[0].bytes == 32u << 10 && found[1].bytes == 2u << 20 && found[1].share == 2u << 20);
    found = find_latency_levels(latency_curve("gpu", gpu_one));
    CHECK(found.size() == 3 && found[0].bytes >= 128u << 10 && found[0].bytes <= 192u << 10 && found[1].bytes == 4u << 20);
    found = find_latency_levels(latency_curve("cpu E:1", cix_e));
    CHECK(found.size() == 3 && found[0].bytes == 32u << 10 && found[1].bytes == 12u << 20);
    found = find_latency_levels(latency_curve("gpu", cix_gpu));
    CHECK(found.size() == 3 && found[0].bytes == 32u << 10 && found[1].bytes == 2u << 20); // no cache of 64 MB
    CHECK(find_latency_levels({}).empty() && find_latency_levels(latency_curve("gpu", { 5., 5., 5., 5. })).empty());
    // the bandwidth sees one cache where there are two, equally fast: the latency gives both
    {
        Cache_bandwidth b;
        for (size_t w = 1024; w <= 64u << 20; w *= 2)
            for (const size_t x : { w, w + w / 2 })
                b.points.push_back({ "gpu", x, x <= 4u << 20 ? 900e9 : 80e9, x <= 4u << 20 ? 500e9 : 70e9 });
        b.levels = find_cache_levels(b.points);
        CHECK(b.levels.size() == 1);
        Cache_latency l;
        l.levels = found = find_latency_levels(latency_curve("gpu", gpu_one));
        use_latency(b, l, topology);
        CHECK(b.levels.size() == 2 && b.levels[1].name == "L2" && b.levels[1].bytes == 4u << 20 && b.levels[1].by_latency);
        CHECK(b.levels.size() == 2 && near(b.levels[0].read, 900e9) && near(b.levels[1].read, 900e9) && b.possible.empty());
        b.levels[0].declared = true; // what the firmware says is not replaced
        b.levels[0].bytes = 1;
        use_latency(b, l, topology);
        CHECK(b.levels.size() == 2 && b.levels[0].bytes == 1);
    }
    // only the size of the L3 is unknown: it is guessed, and the declared L1 and L2 stay. If all are declared, nothing changes
    {
        std::ifstream in(std::string(TEST_DATA) + "/core_ultra_7_165h.xml");
        std::string xml((std::istreambuf_iterator<char>(in)), {});
        const std::string size = "cache_size=\"25165824\"";
        CHECK(xml.find(size) != std::string::npos);
        xml.replace(xml.find(size), size.size(), "cache_size=\"0\"");
        std::ofstream("l3_unknown.xml") << xml;
        const Topology unknown = Topology::from_xml("l3_unknown.xml");
        CHECK(unknown.l3().size() == 1 && unknown.l3()[0].bytes == 0);

        Cache_bandwidth b;
        for (size_t w = 4096; w <= 64u << 20; w *= 2)
        {
            const double rate = w <= 48u << 10 ? 1500e9 : w <= 2u << 20 ? 500e9 : w <= 4u << 20 ? 200e9 : 70e9;
            b.points.push_back({ "cpu P:0", w, rate, rate / 2. });
        }
        for (const size_t bytes : { 48u << 10, 2u << 20 })
        {
            Cache_bandwidth::Level x;
            x.device = "cpu P:0";
            x.name = bytes < 1u << 20 ? "L1" : "L2";
            x.declared = true;
            x.bytes = bytes;
            b.levels.push_back(x);
        }
        Cache_latency l;
        l.levels = find_latency_levels(latency_curve("cpu P:1", p_one), latency_curve("cpu P:0", p_all));
        Cache_bandwidth same = b;
        use_latency(same, l, topology);
        CHECK(same.levels.size() == 2);
        use_latency(b, l, unknown);
        CHECK(b.levels.size() == 3 && b.levels[0].declared && b.levels[1].declared && b.levels[1].bytes == 2u << 20);
        CHECK(b.levels.size() == 3 && b.levels[2].name == "L3" && b.levels[2].by_latency && !b.levels[2].declared &&
              b.levels[2].bytes >= 16u << 20 && near(b.levels[2].read, 200e9));

        // every size is declared: nothing to sweep
        Latency_options o;
        o.seconds = 1e-4;
        o.rounds = 1;
        o.largest = 64u << 10;
        CHECK(measure_cache_latency(topology, nullptr, o).points.empty());
    }

    return failures != 0;
}
