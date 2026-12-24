// Optional bindings for running and analyzing experiments without invoking the CLI.
#include "uma_bench/experiment.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace uma_bench;

PYBIND11_MODULE(uma_bench, m)
{
    m.doc() = "CPU and GPU memory experiments";
    py::enum_<Gpu_api>(m, "GpuApi")
      .value("VULKAN", Gpu_api::VULKAN)
      .value("CUDA", Gpu_api::CUDA)
      .value("HIP", Gpu_api::HIP)
      .value("SYCL", Gpu_api::SYCL);
    py::enum_<Experiment_kind>(m, "Kind")
      .value("IDLE", Experiment_kind::IDLE)
      .value("LOADED", Experiment_kind::LOADED)
      .value("SHARING", Experiment_kind::SHARING)
      .value("POWER", Experiment_kind::POWER);
    py::enum_<Probe>(m, "Probe").value("CPU", Probe::CPU).value("GPU", Probe::GPU);
    auto cpu = py::enum_<Cpu_op>(m, "CpuOp");
    for (auto op : Saturation_options{}.cpu_ops)
        cpu.value(to_string(op), op);
    auto gpu = py::enum_<Gpu_op>(m, "GpuOp");
    for (auto op : Saturation_options{}.gpu_ops)
        gpu.value(to_string(op), op);
    py::class_<Gpu_info>(m, "GpuInfo")
      .def_readonly("name", &Gpu_info::name)
      .def_readonly("driver", &Gpu_info::driver)
      .def_readonly("api", &Gpu_info::api)
      .def_readonly("integrated", &Gpu_info::integrated)
      .def_readonly("pci", &Gpu_info::pci)
      .def_readonly("render_node", &Gpu_info::render_node);
    m.def(
      "list_gpus",
      [](Gpu_api api)
      {
          std::string diagnostic;
          auto devices = list_gpus(api, diagnostic);
          if (!diagnostic.empty()) throw std::runtime_error(diagnostic);
          return devices;
      },
      py::arg("api") = Gpu_api::VULKAN);

#define RW(T, F) def_readwrite(#F, &T::F)
#define RO(T, F) def_readonly(#F, &T::F)
    using Options = Experiment_options;
    using Sweep = Saturation_options;
    using Row = Experiment::Row;
    using Point = Saturation::Point;
    using Peak = Saturation::Peak;
    py::class_<Gpu_options>(m, "GpuOptions")
      .def(py::init<>())
      .RW(Gpu_options, bytes)
      .RW(Gpu_options, groups)
      .RW(Gpu_options, parts)
      .RW(Gpu_options, memory_type);
    py::class_<Options>(m, "Options")
      .def(py::init<>())
      .RW(Options, placement)
      .RW(Options, cpu_op)
      .RW(Options, gpu_op)
      .RW(Options, probe)
      .RW(Options, probe_cpu)
      .RW(Options, window)
      .RW(Options, cpu_bytes)
      .RW(Options, huge_pages)
      .RW(Options, chains)
      .RW(Options, stride)
      .RW(Options, seconds)
      .RW(Options, warm_up)
      .RW(Options, burst_seconds)
      .RW(Options, rounds)
      .RW(Options, steps)
      .RW(Options, seed);
    py::class_<Trial>(m, "Trial")
      .def_property_readonly("valid", &Trial::valid)
      .RO(Trial, seconds)
      .RO(Trial, overlap)
      .RO(Trial, uncertainty)
      .RO(Trial, skew)
      .RO(Trial, cpu_rate)
      .RO(Trial, gpu_rate)
      .RO(Trial, cpu_passes)
      .RO(Trial, gpu_passes)
      .RO(Trial, cpu_mhz)
      .RO(Trial, gpu_mhz)
      .RO(Trial, watts)
      .RO(Trial, dram_read)
      .RO(Trial, dram_write)
      .RO(Trial, throttling)
      .RO(Trial, latency_ns);
    py::class_<Row>(m, "Row").RO(Row, round).RO(Row, cpu_fraction).RO(Row, gpu_fraction).RO(Row, trial);
    py::class_<Experiment>(m, "Experiment")
      .def("save", &Experiment::save)
      .RO(Experiment, rows)
      .RO(Experiment, cpu_peak)
      .RO(Experiment, gpu_peak)
      .RO(Experiment, probe_huge_bytes)
      .RO(Experiment, cpus)
      .RO(Experiment, probe_cpu)
      .RO(Experiment, cpu_bytes)
      .RO(Experiment, gpu_bytes);
    py::class_<Sweep>(m, "Sweep")
      .def(py::init<>())
      .RW(Sweep, placements)
      .RW(Sweep, groups)
      .RW(Sweep, cpu_ops)
      .RW(Sweep, gpu_ops)
      .RW(Sweep, gpu)
      .RW(Sweep, bytes)
      .RW(Sweep, seconds)
      .RW(Sweep, warm_up)
      .RW(Sweep, threshold)
      .RW(Sweep, rounds)
      .RW(Sweep, seed);
    py::class_<Point>(m, "Point").RO(Point, device).RO(Point, op).RO(Point, workers).RO(Point, bytes).RO(Point, rates);
    py::class_<Peak>(m, "Peak")
      .RO(Peak, device)
      .RO(Peak, op)
      .RO(Peak, best)
      .RO(Peak, enough)
      .RO(Peak, peak)
      .RO(Peak, sustained);
    py::class_<Saturation>(m, "Saturation").def("save", &Saturation::save).RO(Saturation, points).RO(Saturation, peaks);
#undef RW
#undef RO
    m.def(
      "measure",
      [](Experiment_kind kind, Options options, std::optional<Gpu_info> info, Gpu_options go)
      {
          py::gil_scoped_release release;
          const auto topology = Topology::detect();
          std::unique_ptr<Gpu> device;
          if (info) device = std::make_unique<Gpu>(*info, go);
          return measure_experiment(kind, topology, device.get(), options);
      },
      py::arg("kind"),
      py::arg("options"),
      py::arg("device") = py::none(),
      py::arg("gpu_options") = Gpu_options{});
    m.def(
      "saturation",
      [](Sweep options, std::optional<Gpu_info> info)
      {
          py::gil_scoped_release release;
          return measure_saturation(Topology::detect(), info ? &*info : nullptr, options);
      },
      py::arg("options"),
      py::arg("device") = py::none());
    m.def("find_saturation", &find_saturation, py::arg("points"), py::arg("threshold") = .95);
}
