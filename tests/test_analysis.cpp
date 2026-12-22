// Statistics, result files and the analysis of the benchmarks, on invented measures whose answer is known.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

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
    return failures != 0;
}
