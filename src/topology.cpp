#include "uma_bench/topology.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

#include <hwloc.h>

namespace uma_bench
{
namespace
{
using Bitmap = std::unique_ptr<hwloc_bitmap_s, decltype(&hwloc_bitmap_free)>;
using Handle = std::unique_ptr<hwloc_topology, decltype(&hwloc_topology_destroy)>;

std::vector<int>
to_vector(const hwloc_const_bitmap_t set)
{
    std::vector<int> v;
    for (int i = hwloc_bitmap_first(set); i >= 0; i = hwloc_bitmap_next(set, i))
        v.push_back(i);
    return v;
}

// The caches of one level, in hwloc's order.
std::vector<Cache>
caches(const hwloc_topology_t topo, const hwloc_obj_type_t type)
{
    std::vector<Cache> v;
    for (hwloc_obj_t o = nullptr; (o = hwloc_get_next_obj_by_type(topo, type, o));)
        v.push_back({ (size_t)o->attr->cache.size, to_vector(o->cpuset) });
    return v;
}

int
index_of(const std::vector<Cache>& all, const int os)
{
    for (size_t i = 0; i < all.size(); i++)
        if (std::find(all[i].cpus.begin(), all[i].cpus.end(), os) != all[i].cpus.end()) return (int)i;
    return -1;
}

std::vector<Core_kind>
core_kinds(const hwloc_topology_t topo)
{
    struct Raw
    {
        int efficiency; // hwloc: the higher, the faster; -1: unknown
        std::string intel;
        Core_kind kind;
    };
    std::vector<Raw> raw;
    const int n = hwloc_cpukinds_get_nr(topo, 0);
    for (int k = 0; k < n; k++)
    {
        const Bitmap set(hwloc_bitmap_alloc(), hwloc_bitmap_free);
        Raw r{ -1, "", {} };
        unsigned n_infos = 0;
        hwloc_info_s* infos = nullptr;
        if (hwloc_cpukinds_get_info(topo, (unsigned)k, set.get(), &r.efficiency, &n_infos, &infos, 0)) continue;
        for (unsigned i = 0; i < n_infos; i++)
        {
            const std::string name = infos[i].name, value = infos[i].value;
            if (name == "FrequencyBaseMHz") r.kind.base_mhz = std::stod(value);
            if (name == "FrequencyMaxMHz") r.kind.max_mhz = std::stod(value);
            // the low-power cores have two types: IntelAtom and IntelLowPower
            if (value == "IntelLowPower") r.intel = "LPE";
            if (value == "IntelAtom" && r.intel.empty()) r.intel = "E";
            if (value == "IntelCore") r.intel = "P";
        }
        r.kind.cpus = to_vector(set.get());
        if (!r.kind.cpus.empty()) raw.push_back(r);
    }
    if (raw.empty()) // hwloc sees no difference between the cores
    {
        Core_kind all;
        all.name = "P";
        all.cpus = to_vector(hwloc_topology_get_topology_cpuset(topo));
        return { all };
    }
    std::stable_sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) { return a.efficiency > b.efficiency; });
    const bool ranked = raw.size() == 1 || raw.back().efficiency >= 0;
    std::vector<Core_kind> kinds;
    for (size_t i = 0; i < raw.size(); i++)
    {
        Core_kind& k = raw[i].kind;
        if (!raw[i].intel.empty())
            k.name = raw[i].intel;
        else if (!ranked)
            k.name = "K" + std::to_string(i);
        else if (i == 0)
            k.name = "P";
        else if (i + 1 == raw.size())
            k.name = "E";
        else
            k.name = raw.size() == 3 ? "M" : "M" + std::to_string(i);
        const auto same = std::find_if(kinds.begin(), kinds.end(), [&](const Core_kind& o) { return o.name == k.name; });
        if (same == kinds.end())
            kinds.push_back(k);
        else // one type that hwloc splits, e.g. for its few faster cores
        {
            same->cpus.insert(same->cpus.end(), k.cpus.begin(), k.cpus.end());
            std::sort(same->cpus.begin(), same->cpus.end());
        }
    }
    return kinds;
}

std::vector<Gpu_node>
gpu_nodes(const hwloc_topology_t topo)
{
    std::vector<Gpu_node> v;
    for (hwloc_obj_t o = nullptr; (o = hwloc_get_next_osdev(topo, o));)
    {
        if (o->attr->osdev.type != HWLOC_OBJ_OSDEV_GPU || !o->name) continue;
        Gpu_node g;
        g.render_node = o->name;
        if (g.render_node.rfind("renderD", 0) != 0) continue;
        for (hwloc_obj_t p = o->parent; p; p = p->parent)
            if (p->type == HWLOC_OBJ_PCI_DEVICE)
            {
                const auto& a = p->attr->pcidev;
                char text[32];
                std::snprintf(text, sizeof(text), "%04x:%02x:%02x.%01x", (unsigned)a.domain, a.bus, a.dev, a.func);
                g.pci = text;
                g.vendor_id = a.vendor_id;
                g.device_id = a.device_id;
                break;
            }
        v.push_back(g);
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.render_node < b.render_node; });
    return v;
}

// hwloc writes one <info> per line. Those that identify the computer rather than its model are dropped.
std::string
anonymous(const std::string& xml)
{
    std::istringstream in(xml);
    std::string out;
    for (std::string line; std::getline(in, line);)
    {
        bool keep = true;
        for (const char* name : { "\"HostName\"", "SerialNumber\"", "AssetTag\"", "\"ProcessName\"", "\"LinuxCgroup\"",
                                  "\"Address\"", "UUID\"" })
            keep = keep && !(line.find("<info ") != std::string::npos && line.find(name) != std::string::npos);
        if (keep) out += line + "\n";
    }
    return out;
}
}

const char*
to_string(const Distance d)
{
    switch (d)
    {
        case Distance::SAME_CPU:
            return "same CPU";
        case Distance::SAME_CORE:
            return "same core";
        case Distance::SAME_L2:
            return "same L2";
        case Distance::SAME_L3:
            return "same L3";
        case Distance::MEMORY:
            return "memory only";
    }
    return "?";
}

Placement
Placement::parse(const std::string& text)
{
    std::stringstream ss(text);
    std::vector<std::string> parts;
    for (std::string s; std::getline(ss, s, ':');)
        parts.push_back(s);
    const std::string help = "placement '" + text + "': expected KIND:THREADS[:apart|together][:siblings], e.g. E:4:together";
    if (parts.size() < 2 || parts[0].empty() || parts[1].empty() ||
        parts[1].find_first_not_of("0123456789") != std::string::npos || parts[1].size() > 6)
        throw std::invalid_argument(help);
    Placement p;
    p.kind = parts[0];
    p.threads = std::stoul(parts[1]);
    for (size_t i = 2; i < parts.size(); i++)
        if (parts[i] == "apart")
            p.spread = Spread::APART;
        else if (parts[i] == "together")
            p.spread = Spread::TOGETHER;
        else if (parts[i] == "siblings")
            p.siblings = true;
        else
            throw std::invalid_argument(help);
    return p;
}

Topology
Topology::load(const std::string* const xml_path)
{
    hwloc_topology_t raw = nullptr;
    if (hwloc_topology_init(&raw)) throw std::runtime_error("hwloc_topology_init() failed");
    const Handle handle(raw, hwloc_topology_destroy);
    // the GPU runtimes are slow to start and can wake up a sleeping GPU: the PCI tree is enough
    for (const char* c : { "opencl", "cuda", "nvml", "rsmi", "levelzero", "gl" })
        hwloc_topology_set_components(raw, HWLOC_TOPOLOGY_COMPONENTS_FLAG_BLACKLIST, c);
    hwloc_topology_set_io_types_filter(raw, HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
    hwloc_topology_set_type_filter(raw, HWLOC_OBJ_OS_DEVICE, HWLOC_TYPE_FILTER_KEEP_ALL); // or no "renderD128"
    if (xml_path && hwloc_topology_set_xml(raw, xml_path->c_str()))
        throw std::runtime_error("hwloc cannot read '" + *xml_path + "'");
    if (hwloc_topology_load(raw))
        throw std::runtime_error(xml_path ? "hwloc cannot load '" + *xml_path + "'" : "hwloc_topology_load() failed");

    Topology t;
    t.l1_ = caches(raw, HWLOC_OBJ_L1CACHE);
    t.l2_ = caches(raw, HWLOC_OBJ_L2CACHE);
    t.l3_ = caches(raw, HWLOC_OBJ_L3CACHE);
    t.kinds_ = core_kinds(raw);
    t.gpus_ = gpu_nodes(raw);
    const hwloc_obj_t package = hwloc_get_obj_by_type(raw, HWLOC_OBJ_PACKAGE, 0);
    for (const hwloc_obj_t o : { package, hwloc_get_root_obj(raw) })
        if (const char* model = o && t.cpu_model_.empty() ? hwloc_obj_get_info_by_name(o, "CPUModel") : nullptr)
            t.cpu_model_ = model;

    std::map<int, int> threads; // per core
    for (hwloc_obj_t pu = nullptr; (pu = hwloc_get_next_obj_by_type(raw, HWLOC_OBJ_PU, pu));)
    {
        Cpu c;
        c.os = (int)pu->os_index;
        const hwloc_obj_t core = hwloc_get_ancestor_obj_by_type(raw, HWLOC_OBJ_CORE, pu);
        c.core = core ? (int)core->logical_index : -1 - (int)pu->logical_index; // unknown core: one of its own
        c.thread = threads[c.core]++;
        c.l2 = index_of(t.l2_, c.os);
        c.l3 = index_of(t.l3_, c.os);
        for (size_t k = 0; k < t.kinds_.size(); k++)
            if (std::count(t.kinds_[k].cpus.begin(), t.kinds_[k].cpus.end(), c.os)) c.kind = (int)k;
        t.cpus_.push_back(c);
    }
    if (t.cpus_.empty()) throw std::runtime_error("hwloc reports no CPU");
    std::sort(t.cpus_.begin(), t.cpus_.end(), [](const Cpu& a, const Cpu& b) { return a.os < b.os; });

    char* buffer = nullptr;
    int length = 0;
    if (hwloc_topology_export_xmlbuffer(raw, &buffer, &length, 0))
        throw std::runtime_error("hwloc cannot export the topology");
    t.xml_ = anonymous(std::string(buffer, (size_t)std::max(0, length - 1))); // without the final '\0'
    hwloc_free_xmlbuffer(raw, buffer);
    return t;
}

Topology
Topology::detect()
{
    return load(nullptr);
}

Topology
Topology::from_xml(const std::string& path)
{
    return load(&path);
}

const Cpu&
Topology::cpu(const int os) const
{
    const auto it = std::lower_bound(cpus_.begin(), cpus_.end(), os, [](const Cpu& c, const int v) { return c.os < v; });
    if (it == cpus_.end() || it->os != os) throw std::invalid_argument("no CPU " + std::to_string(os));
    return *it;
}

Distance
Topology::distance(const int os_a, const int os_b) const
{
    const Cpu &a = cpu(os_a), &b = cpu(os_b);
    if (a.os == b.os) return Distance::SAME_CPU;
    if (a.core == b.core) return Distance::SAME_CORE;
    if (a.l2 >= 0 && a.l2 == b.l2) return Distance::SAME_L2;
    if (a.l3 >= 0 && a.l3 == b.l3) return Distance::SAME_L3;
    return Distance::MEMORY;
}

std::vector<int>
Topology::place(const Placement& p) const
{
    std::vector<int> avoided;
    for (const int os : p.avoid)
        avoided.push_back(cpu(os).core);
    std::vector<int> chosen;
    bool known = false;
    for (size_t k = 0; k < kinds_.size(); k++)
    {
        if (p.kind != "all" && p.kind != kinds_[k].name) continue;
        known = true;
        // its cores, one list per L2 cache
        std::vector<std::vector<std::vector<int>>> groups;
        std::map<int, size_t> group_of_l2, group_of_core;
        std::map<int, size_t> rank;
        for (const Cpu& c : cpus_)
        {
            if (c.kind != (int)k || std::count(avoided.begin(), avoided.end(), c.core)) continue;
            if (group_of_core.count(c.core))
            {
                groups[group_of_core[c.core]][rank[c.core]].push_back(c.os);
                continue;
            }
            size_t g = groups.size();
            if (c.l2 >= 0 && group_of_l2.count(c.l2))
                g = group_of_l2[c.l2];
            else
                groups.emplace_back();
            if (c.l2 >= 0) group_of_l2[c.l2] = g;
            group_of_core[c.core] = g;
            rank[c.core] = groups[g].size();
            groups[g].push_back({ c.os });
        }
        const auto take = [&](const std::vector<int>& core)
        { chosen.insert(chosen.end(), core.begin(), p.siblings ? core.end() : core.begin() + 1); };
        if (p.spread == Spread::TOGETHER)
            for (const auto& g : groups)
                for (const auto& core : g)
                    take(core);
        else
        {
            size_t largest = 0;
            for (const auto& g : groups)
                largest = std::max(largest, g.size());
            for (size_t i = 0; i < largest; i++)
                for (const auto& g : groups)
                    if (i < g.size()) take(g[i]);
        }
    }
    if (!known)
    {
        std::string names;
        for (const auto& k : kinds_)
            names += " " + k.name;
        throw std::invalid_argument("no cores of type '" + p.kind + "' here; there are:" + names + " all");
    }
    if (chosen.size() < std::max<size_t>(p.threads, 1))
        throw std::invalid_argument("placement asks for " + std::to_string(p.threads) + " threads on '" + p.kind +
                                    "' cores, only " + std::to_string(chosen.size()) + " possible");
    if (p.threads) chosen.resize(p.threads);
    return chosen;
}

void
Topology::save_xml(const std::string& path) const
{
    std::ofstream f(path);
    f << xml_;
    if (!f.flush()) throw std::runtime_error("cannot write '" + path + "'");
}
}
