#include "uma_bench/results.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

#include "uma_bench/cpu_load.hpp"

namespace uma_bench
{
namespace
{
std::string
number(const double v)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", v);
    return text;
}

// JSON values are plain strings here: these functions only add what the syntax needs.
std::string
quoted(const std::string& s)
{
    std::string out = "\"";
    for (const char c : s)
        if (c == '"' || c == '\\')
            (out += '\\') += c;
        else if ((unsigned char)c < 0x20)
            out += ' ';
        else
            out += c;
    return out + "\"";
}

using Fields = std::vector<std::pair<std::string, std::string>>;

std::string
object(const Fields& fields, const int depth)
{
    if (fields.empty()) return "{}";
    const std::string indent(2 * (size_t)depth + 2, ' ');
    std::string out = "{";
    for (size_t i = 0; i < fields.size(); i++)
        out += (i ? ",\n" : "\n") + indent + quoted(fields[i].first) + ": " + fields[i].second;
    return out + "\n" + std::string(2 * (size_t)depth, ' ') + "}";
}

std::string
array(const std::vector<std::string>& values, const int depth)
{
    if (values.empty()) return "[]";
    const std::string indent(2 * (size_t)depth + 2, ' ');
    std::string out = "[";
    for (size_t i = 0; i < values.size(); i++)
        out += (i ? ",\n" : "\n") + indent + values[i];
    return out + "\n" + std::string(2 * (size_t)depth, ' ') + "]";
}

std::string
list(const std::vector<int>& values)
{
    std::string out = "[";
    for (size_t i = 0; i < values.size(); i++)
        out += (i ? ", " : "") + std::to_string(values[i]);
    return out + "]";
}

std::string
settings_object(const Settings& settings, const int depth)
{
    Fields f;
    for (const auto& [name, value] : settings)
        f.emplace_back(name, quoted(value));
    return object(f, depth);
}

void
write_file(const std::string& path, const std::string& text)
{
    std::ofstream f(path);
    f << text;
    if (!f.flush()) throw std::runtime_error("cannot write '" + path + "'");
}

const char*
boolean(const bool b)
{
    return b ? "true" : "false";
}
}

double
quantile(std::vector<double> v, const double q)
{
    if (v.empty()) throw std::invalid_argument("quantile of nothing");
    std::sort(v.begin(), v.end());
    const double at = std::clamp(q, 0., 1.) * (double)(v.size() - 1);
    const size_t i = (size_t)at;
    if (i + 1 >= v.size()) return v.back();
    return v[i] + (at - (double)i) * (v[i + 1] - v[i]);
}

double
median(std::vector<double> v)
{
    return quantile(std::move(v), 0.5);
}

Difference
compare(const std::vector<double>& a, const std::vector<double>& b)
{
    Difference d;
    d.relative = median(b) / median(a) - 1.;
    std::mt19937 random(12345);
    const auto resample = [&](const std::vector<double>& v)
    {
        std::uniform_int_distribution<size_t> pick(0, v.size() - 1);
        std::vector<double> r(v.size());
        for (double& x : r)
            x = v[pick(random)];
        return median(std::move(r));
    };
    std::vector<double> draws(2000);
    for (double& x : draws)
    {
        const double ma = resample(a);
        x = resample(b) / ma - 1.;
    }
    d.low = quantile(draws, 0.025);
    d.high = quantile(draws, 0.975);
    return d;
}

struct Csv::Impl
{
    std::string path;
    std::ofstream file;
    size_t columns;
};

Csv::Csv(const std::string& path, const std::vector<std::string>& header)
  : impl(new Impl{ path, std::ofstream(path), header.size() })
{
    if (!impl->file) throw std::runtime_error("cannot write '" + path + "'");
    write(header);
}

Csv::~Csv() = default;

std::string
Csv::cell(const double v)
{
    return number(v);
}

void
Csv::write(const std::vector<std::string>& cells)
{
    if (cells.size() != impl->columns)
        throw std::logic_error("'" + impl->path + "': " + std::to_string(cells.size()) + " cells for " +
                               std::to_string(impl->columns) + " columns");
    for (size_t i = 0; i < cells.size(); i++)
    {
        const bool quote = cells[i].find_first_of(",\"\n") != std::string::npos;
        std::string text = cells[i];
        for (size_t at = 0; quote && (at = text.find('"', at)) != std::string::npos; at += 2)
            text.insert(at, 1, '"');
        impl->file << (i ? "," : "") << (quote ? "\"" + text + "\"" : text);
    }
    impl->file << '\n';
    if (!impl->file.flush()) throw std::runtime_error("cannot write '" + impl->path + "'");
}

void
save_settings(const std::string& dir, const std::string& name, const Settings& settings)
{
    std::filesystem::create_directories(dir);
    write_file(dir + "/" + name + ".json", settings_object(settings, 0) + "\n");
}

void
save_inventory(const std::string& dir,
               const Machine& m,
               const Topology& t,
               const std::vector<Gpu_info>& gpus,
               const std::vector<Counter_status>& counters,
               const Settings& settings)
{
    std::filesystem::create_directories(dir);
    t.save_xml(dir + "/topology.xml");

    std::vector<std::string> modules, kinds, cores, l2, l3, gpu_list;
    std::map<int, std::vector<int>> threads; // of each core
    for (const auto& c : t.cpus())
        threads[c.core].push_back(c.os);
    for (const auto& [core, cpus] : threads)
        cores.push_back(list(cpus));
    for (const auto& x : m.modules)
        modules.push_back(object({ { "type", quoted(x.type) },
                                   { "bytes", std::to_string(x.bytes) },
                                   { "width_bits", std::to_string(x.width_bits) },
                                   { "mega_transfers", number(x.mega_transfers) } },
                                 2));
    for (const auto& k : t.kinds())
        kinds.push_back(object({ { "name", quoted(k.name) },
                                 { "base_mhz", number(k.base_mhz) },
                                 { "max_mhz", number(k.max_mhz) },
                                 { "cpus", list(k.cpus) } },
                               2));
    for (const auto& c : t.l2())
        l2.push_back("{ \"bytes\": " + std::to_string(c.bytes) + ", \"cpus\": " + list(c.cpus) + " }");
    for (const auto& c : t.l3())
        l3.push_back("{ \"bytes\": " + std::to_string(c.bytes) + ", \"cpus\": " + list(c.cpus) + " }");
    for (const auto& g : gpus)
    {
        const auto& nodes = t.gpus();
        const bool seen = std::any_of(nodes.begin(), nodes.end(),
                                      [&](const Gpu_node& n)
                                      {
                                          return (!g.render_node.empty() && n.render_node == g.render_node) ||
                                                 (!g.pci.empty() && n.pci == g.pci);
                                      });
        std::vector<std::string> types;
        for (const auto& x : g.memory_types)
            types.push_back("{ \"index\": " + std::to_string(x.index) + ", \"heap_bytes\": " +
                            std::to_string(x.heap_bytes) + ", \"device_local\": " + boolean(x.device_local) +
                            ", \"host_visible\": " + boolean(x.host_visible) + ", \"host_coherent\": " +
                            boolean(x.host_coherent) + ", \"host_cached\": " + boolean(x.host_cached) + ", \"flags\": " +
                            std::to_string(x.flags) + ", \"name\": " + quoted(x.name()) + " }");
        gpu_list.push_back(object({ { "name", quoted(g.name) },
                                    { "driver", quoted(g.driver) },
                                    { "integrated", boolean(g.integrated) },
                                    { "render_node", quoted(g.render_node) },
                                    { "pci", quoted(g.pci) },
                                    { "found_by_hwloc", boolean(seen) },
                                    { "timestamp_period_ns", number(g.timestamp_period) },
                                    { "timestamp_bits", std::to_string(g.timestamp_bits) },
                                    { "compute_queue", boolean(g.compute_queue) },
                                    { "subgroup_size", std::to_string(g.subgroup_size) },
                                    { "memory_types", array(types, 3) } },
                                  2));
    }
    Fields counter_fields;
    for (const auto& c : counters)
        counter_fields.emplace_back(c.name, quoted(c.status));
    const auto peak = m.dram_peak();
    write_file(dir + "/machine.json",
               object({ { "uma_bench", quoted(UMA_BENCH_VERSION) },
                        { "name", quoted(m.name) },
                        { "cpu_model", quoted(m.cpu_model) },
                        { "architecture", quoted(m.architecture) },
                        { "kernel", quoted(m.kernel) },
                        { "cpu_kernels", quoted(Cpu_load::instruction_set()) },
                        { "memory_bytes", std::to_string(m.memory_bytes) },
                        { "memory_modules", array(modules, 1) },
                        { "dram_peak_bytes_per_s", peak ? number(*peak) : "null" },
                        { "core_kinds", array(kinds, 1) },
                        { "cores", array(cores, 1) },
                        { "l2", array(l2, 1) },
                        { "l3", array(l3, 1) },
                        { "gpus", array(gpu_list, 1) },
                        { "counters", object(counter_fields, 1) },
                        { "settings", settings_object(settings, 1) } },
                      0) +
                 "\n");
}
}
