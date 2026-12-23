// The topology of the running machine against what Linux says in /sys, then the placements on saved machines whose
// answers are known.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <vector>

#include "check.hpp"
#include "uma_bench/affinity.hpp"
#include "uma_bench/topology.hpp"

using namespace uma_bench;
using List = std::vector<int>;

namespace
{
// "0-3,8" -> 0 1 2 3 8; empty if the file does not exist
List
cpu_list(const std::string& path)
{
    std::ifstream f(path);
    List v;
    for (std::string range; std::getline(f, range, ',');)
    {
        int first = 0, last = 0;
        const int n = std::sscanf(range.c_str(), "%d-%d", &first, &last);
        for (int c = first; n > 0 && c <= (n == 2 ? last : first); c++)
            v.push_back(c);
    }
    return v;
}

void
check_running_machine()
{
    const Topology here = Topology::detect();
    const std::string sys = "/sys/devices/system/cpu/";
    CHECK(!here.cpus().empty() && !here.kinds().empty());
    const auto has = [](const List& v, const int x) { return std::count(v.begin(), v.end(), x) > 0; };
    size_t compared = 0;
    for (const Cpu& a : here.cpus())
    {
        const std::string dir = sys + "cpu" + std::to_string(a.os) + "/";
        const List core = cpu_list(dir + "topology/thread_siblings_list");
        List shared[4]; // the CPUs that share the L2 and the L3 of 'a'
        for (int i = 0; i < 8; i++)
        {
            const std::string cache = dir + "cache/index" + std::to_string(i) + "/";
            int level = 0;
            std::ifstream(cache + "level") >> level;
            if (level == 2 || level == 3) shared[level] = cpu_list(cache + "shared_cpu_list");
        }
        for (const Cpu& b : here.cpus())
        {
            if (core.empty()) continue;
            const Distance want = a.os == b.os              ? Distance::SAME_CPU
                                  : has(core, b.os)      ? Distance::SAME_CORE
                                  : has(shared[2], b.os) ? Distance::SAME_L2
                                  : has(shared[3], b.os) ? Distance::SAME_L3
                                                         : Distance::MEMORY;
            CHECK(here.distance(a.os, b.os) == want);
            compared++;
        }
    }
    // hybrid Intel CPUs: the types of cores, from the kernel's counters
    for (const auto& [pmu, names] : { std::pair<std::string, List>{ "cpu_core", { 1 } }, { "cpu_atom", { 0 } } })
        for (const int c : cpu_list("/sys/bus/event_source/devices/" + pmu + "/cpus"))
            CHECK((here.kind_of(c).name == "P") == (names[0] == 1));
    for (const auto& k : here.kinds())
        for (const int c : k.cpus)
            CHECK(here.kind_of(c).name == k.name);
    // every PCI GPU that has a render node
    size_t nodes = 0;
    for (int i = 128; i < 144; i++)
    {
        const std::string node = "renderD" + std::to_string(i);
        char target[512];
        const ssize_t n = readlink(("/sys/class/drm/" + node + "/device").c_str(), target, sizeof(target) - 1);
        if (n <= 0) continue;
        const std::string link(target, (size_t)n), pci = link.substr(link.rfind('/') + 1);
        if (pci.size() != 12 || pci[4] != ':') continue; // not a PCI device
        nodes++;
        CHECK(std::any_of(here.gpus().begin(), here.gpus().end(),
                          [&](const Gpu_node& g) { return g.render_node == node && g.pci == pci; }));
    }
    CHECK(here.gpus().size() >= nodes);
    std::printf("running machine: %zu CPUs, %zu pairs compared with /sys, %zu GPUs\n", here.cpus().size(), compared,
                nodes);
    { const Pin pin(here.cpus().back().os); }
    CHECK_THROWS(Pin(-1));
    CHECK_THROWS(Pin(1000000));
}
}

int
main()
{
    check_running_machine();

    const std::string data = TEST_DATA;
    const auto place = [](const Topology& t, const char* const text) { return t.place(Placement::parse(text)); };

    // Core Ultra 7 165H: 6 P-cores with two threads, 2 x 4 E-cores, 2 low-power E-cores outside the L3
    const Topology t = Topology::from_xml(data + "/core_ultra_7_165h.xml");
    CHECK(t.cpus().size() == 22);
    CHECK(t.l1().size() == 14 + 2 && t.l1()[0].bytes == 48u << 10);
    CHECK(t.l2().size() == 9);
    CHECK(t.l3().size() == 1 && t.l3()[0].bytes == 24u << 20);
    CHECK(t.kinds().size() == 3);
    CHECK(t.kinds()[0].name == "P" && t.kinds()[0].cpus.size() == 12 && t.kinds()[0].max_mhz == 4700.);
    CHECK(t.kinds()[1].name == "E" && t.kinds()[1].cpus.size() == 8);
    CHECK(t.kinds()[2].name == "LPE" && (t.kinds()[2].cpus == List{ 20, 21 }));
    CHECK(t.kind_of(13).name == "E");
    CHECK(t.distance(3, 3) == Distance::SAME_CPU);
    CHECK(t.distance(0, 5) == Distance::SAME_CORE && t.distance(5, 0) == Distance::SAME_CORE);
    CHECK(t.distance(0, 1) == Distance::SAME_L3);
    CHECK(t.distance(12, 15) == Distance::SAME_L2);
    CHECK(t.distance(15, 16) == Distance::SAME_L3);
    CHECK(t.distance(0, 12) == Distance::SAME_L3);
    CHECK(t.distance(12, 20) == Distance::MEMORY);
    CHECK(t.distance(20, 21) == Distance::SAME_L2);
    CHECK_THROWS(t.cpu(22));
    CHECK_THROWS(t.distance(0, -1));
    CHECK(!t.gpus().empty() && t.gpus()[0].render_node == "renderD128" && t.gpus()[0].pci == "0000:00:02.0");

    CHECK((place(t, "P:0") == List{ 0, 1, 3, 6, 8, 10 })); // one thread per core
    CHECK((place(t, "P:3:siblings") == List{ 0, 5, 1 }));
    CHECK(place(t, "P:0:siblings").size() == 12);
    CHECK((place(t, "E:4:together") == List{ 12, 13, 14, 15 }));
    CHECK((place(t, "E:4:apart") == List{ 12, 16, 13, 17 }));
    CHECK((place(t, "E:4") == place(t, "E:4:apart")));
    CHECK(place(t, "all:0").size() == 16);
    CHECK_THROWS(place(t, "P:7"));
    CHECK_THROWS(place(t, "X:1"));
    for (const char* wrong : { "", "P", "P:", ":4", "P:x", "P:-1", "P:4:near", "P:9999999999" })
        CHECK_THROWS(Placement::parse(wrong));
    Placement p = Placement::parse("P:0");
    p.avoid = { 5 }; // the other thread of CPU 0: the whole core is left alone
    CHECK((t.place(p) == List{ 1, 3, 6, 8, 10 }));
    CHECK_THROWS(t.place([&] { p.avoid = { 99 }; return p; }()));

    // a machine without L3, without core types and without two threads per core, like many Arm boards
    const Topology arm = Topology::from_xml(data + "/no_l3_no_smt.xml");
    CHECK(arm.cpus().size() == 12 && arm.l2().size() == 3 && arm.l3().empty() && arm.kinds().size() == 1);
    CHECK(arm.distance(0, 1) == Distance::SAME_L2);
    CHECK(arm.distance(0, 4) == Distance::MEMORY);
    CHECK((place(arm, "P:4") == List{ 0, 4, 8, 1 }));
    CHECK((place(arm, "P:5:together") == List{ 0, 1, 2, 3, 4 }));
    CHECK((place(arm, "P:2:siblings") == List{ 0, 4 }));

    // saved then read again: the same machine
    const std::string copy = "test_topology_copy.xml";
    t.save_xml(copy);
    const Topology again = Topology::from_xml(copy);
    std::remove(copy.c_str());
    CHECK(place(again, "all:0") == place(t, "all:0"));
    CHECK(again.kinds()[2].max_mhz == t.kinds()[2].max_mhz && again.gpus().size() == t.gpus().size());
    CHECK_THROWS(Topology::from_xml("does_not_exist.xml"));
    CHECK_THROWS(t.save_xml("/does/not/exist.xml"));
    return failures != 0;
}
