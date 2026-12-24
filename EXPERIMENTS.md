# CPU and GPU contention experiments

The five commands below are opt-in. The original `all` command still runs the six classic benchmarks. For each new command, `--out` selects a parent directory. The CLI creates a fresh subdirectory and prints its path on the last line. Pass that path to `scripts/experiment.py` for a Markdown report and, when available, a Matplotlib figure. Use `--no-plots` for a text-only report.

## First run

On a machine with at least two available physical cores, start with a CPU-only control.

```sh
build/uma-bench loaded --no-gpu --quick --placement all:1 --out results/checks
# Substitute the exact directory printed by the command.
scripts/experiment.py "results/checks/loaded-<timestamp>"
```

The latency probe reserves one physical core. The load uses the remaining cores according to the placement. To compare machines, start with `inventory`, check background traffic, and use `settle` to choose a warm-up. Where available, validate DRAM counters with `counters`.

`--quick` uses one round, a short interval and a smaller sweep. It checks the setup. The normal CLI defaults are three rounds with 0.3 s of warm-up and 0.5 s of measurement per cell. For comparisons use more rounds, for example `--rounds 10`, and repeat if the uncertainty is large. `--seed` controls the order of the sweep, which is shuffled each round.

## B3 · Find saturation

```sh
build/uma-bench saturation --placement all:0 --threshold 0.95
build/uma-bench saturation --placement P:4:apart --no-gpu --cpu-mib 256
build/uma-bench bandwidth --pair-all --rounds 5
```

The saturation sweep tests every thread count through the placement limit. Without a placement, each core kind and the combined placement are tested. The GPU sweep tests 1, 4, 16, 64, 256 and 1024 workgroups of 64 threads. The C++ API accepts a custom list. Keep the CPU footprint constant across thread counts, allowing for alignment. `--gpu-mib` sets bytes per GPU dispatch in MiB, with up to four rotating buffers.

- `saturation.csv` contains individual measurements. Each device label identifies the placement limit. The workers column gives the actual count.
- `saturation_peaks.csv` gives the highest median and the smallest tested count that reaches the chosen fraction of that peak. Ties favor fewer workers.
- The classic `bandwidth` command adds `bandwidth_rounds.csv` with paired observations, timing, available counters and clock data. The original summary files remain available. By default only the last placement runs with the GPU. Use `--pair-all` to pair every placement.

## B4 and B5 · Latency at idle and under load

```sh
build/uma-bench idle --probe cpu --window 65536 --no-gpu
build/uma-bench loaded --probe cpu --gpu-op write --steps 12 --rounds 10
build/uma-bench loaded --probe gpu --cpu-op copy_nt --placement all:0
build/uma-bench loaded --no-gpu --cpu-op read --burst 0.01
```

The window is in KiB. Change it between runs to compare private caches, shared caches and DRAM. `--probe-cpu` selects a Linux CPU index. The default probe follows a randomized linked list. One latency observation is the mean time per read in **one complete batch of 1,024 reads**. The report summarizes batch medians, p95 and p99 across repetitions. These percentiles do not describe individual loads. On a GPU the probe times kernel execution on the device. Host launches and gaps between batches are excluded.

The CPU probe requests transparent huge pages by default. Use `--small-pages` for the ordinary-page control. When Linux exposes an exact matching mapping, `probe_huge_bytes` records observed anonymous huge-page bytes after initialization. An absent value means unknown. To explore memory-level parallelism, use `--chains 2`, `4` or `8`. Multiple independent chains measure reciprocal throughput. `--stride N` chooses a stride in 64-byte lines within each CPU chain. The traversal connects disjoint cycles to cover the full region.

B5 drives the opposite side from idle through full demand. The CPU-only control requires explicit `--no-gpu`. The report pairs each measurement with the idle observation from that round. It identifies the first observed achieved load reaching 1.5× and 2× idle latency. It does not interpolate between points.

## B6 · Sharing and B7 · Power

```sh
build/uma-bench sharing --cpu-op read --gpu-op write --rounds 10
build/uma-bench sharing --cpu-op read2_write --gpu-op copy --groups 256
build/uma-bench power --seconds 10 --rounds 5
```

Sharing uses six demand levels per side by default. `--steps N` makes an (N+1) by (N+1) matrix including idle. The program measures solo rates for the chosen configuration before each sweep. Intermediate rates target a fraction of those rates. Full demand is unregulated. Changing `--placement`, `--groups`, memory size or operation changes the reference. The two heatmaps show each side's achieved rate divided by requested rate. An idle side has no ratio.

The operations are `read`, `write`, `copy`, `read2_write` and `read_write2`, plus CPU-only `write_nt` and `copy_nt`. Ratios describe application bytes. The two mixed kernels use three aligned regions and omit the small alignment remainder from byte accounting. Actual DRAM traffic can include reads before stores, cache effects, the probe and other programs.

**Pacing limits.** Fixed rates are average targets. CPU workers use chunks of at most 64 KiB. The GPU is paced at dispatch boundaries, using 16 MiB per dispatch by default for a 64 MiB B5/B6 window. Each side schedules work against elapsed host time. `--burst S` groups work due within each S-second interval. Scheduling and the size of a dispatch can produce bursts even with this option disabled. Compare achieved traffic and repeat with different group counts, buffer sizes and burst intervals. A smaller buffer can fit in cache. Choose the same footprint explicitly for baseline comparisons.

Power runs arithmetic workloads on each device alone and together. Compare passes per second for the same device, clocks and package watts. Repeat with several `--seconds` values to distinguish short transients from sustained changes. Package power includes the entire package.

## B8 · Held-out prediction

Run `sharing` twice on the same hardware with different operation mixes. Keep the placement, allocation, group counts, burst settings and demand grid fixed. Supply the two printed paths.

```sh
scripts/experiment.py "$test_directory" --train "$training_directory"
```

The baseline model transfers the training matrix's ratio of solo throughput to simultaneous throughput at matched demand fractions. The report compares predicted slowdown to the measured ratio on the held-out mix and reports absolute relative error against a no-slowdown baseline. Cells missing a valid solo reference are excluded. This is an empirical test of transfer between mixes. It does not establish a general memory-controller model.

## Timing, counters and output

- A common start signal releases prepared workloads. A minimum 5 ms lead and a 20 ms tail allow for dispatch. The host samples counters around the measurement interval. GPU execution timestamps are aligned to the host using bounds from submission and observed completion, assuming clocks run at the same rate. Skew and uncertainty are in seconds. A trial requires at least 99.9% interval coverage. That test includes intentional pacing gaps.
- `trials.csv` keeps each paired observation, including the validity flag. Rates count fractions of passes intersecting the measurement interval. Clock and power fields are blank when unavailable. CPU MHz comes from the CPU workers' cycle counts over their run. GPU clock and throttling are sampled near the middle. `latency_batches.csv` stores individual batch means.
- `settings.json` includes the build revision, compiler and flags, CLI parameters, placement, available GPU identifiers, calibration and background traffic when available. `experiment.md` excludes incomplete trials. With at least three observations, 95% intervals resample paired observations using the stored seed. Small samples can give misleadingly narrow intervals.
- By default the library discovers Intel free-running memory-controller PMUs. To test another Linux driver with named perf event aliases, set `UMA_BENCH_DRAM_EVENTS='pmu0,pmu1 read_event write_event bytes_per_scaled_unit'` using actual sysfs names and units. The multiplier applies after each event's sysfs scale. Every listed controller must supply both events for complete traffic. Validate against B1 before interpreting the result as DRAM traffic. A custom alias alone cannot establish what the hardware counts. The current perf parser supports fields in `config` and one representative CPU per PMU.

## C++ API

Include [experiment.hpp](include/uma_bench/experiment.hpp). The library returns the raw observations without writing files until you call `save()`. The caller creates the destination directory. A simple paired trial on prepared workloads is shown below.

```cpp
using namespace uma_bench;
const auto t = Topology::detect();
Cpu_load cpu(t.place(Placement::parse("all:1")), 64u << 20);
Gpu gpu(list_gpus().at(0));
auto trial = run_trial(
    [&](double s) { return cpu.run_for(Cpu_op::READ, s); },
    [&](double s) { return gpu.run_for(Gpu_op::WRITE, s, {20e9, 0.}); },
    {0.3, 0.5, gpu.info().render_node});
if (trial.valid()) {
    // trial.cpu_rate and trial.gpu_rate are application bytes per second.
}
```

Use `measure_saturation()` for worker sweeps and `measure_experiment()` for B4 through B7. Each workload needs exclusive use of its own load object during a trial. The in-tree host test backend checks scheduling and reporting without a GPU. It cannot validate real device timings.

## Python bindings

With Python development headers and pybind11 installed, enable the optional extension.

```sh
cmake -S . -B build-python -DUMA_BENCH_PYTHON=ON
cmake --build build-python -j
PYTHONPATH=build-python python3 tests/test_bindings.py
```

If CMake cannot locate a Python-installed pybind11, add `-Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"` when configuring. Use the same Python interpreter for building and loading the module.

```python
import statistics
import uma_bench as ub

options = ub.Options()
options.rounds = 5
options.window = 32 * 1024 * 1024
for row in ub.measure(ub.Kind.IDLE, options).rows:
    if row.trial.valid:
        print(row.round, statistics.median(row.trial.latency_ns), "ns")

sweep = ub.Sweep()
sweep.placements = ["all:2"]
sweep.cpu_ops = [ub.CpuOp.read]
for peak in ub.saturation(sweep).peaks:
    print(peak.device, peak.enough, peak.peak / 1e9, "GB/s")
```

Pass a device from `ub.list_gpus(ub.GpuApi.VULKAN)` to `ub.measure(kind, options, device)` or `ub.saturation(sweep, device)` to include a GPU. Omitting the device selects CPU-only execution. Both calls release the Python interpreter lock while measuring. Run one experiment at a time to avoid interference. Like C++, the bindings return results in memory and expose `save(directory)` for CSV export. The CLI additionally creates settings and report metadata.
