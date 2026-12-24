# uma_bench library review and development roadmap

Reviewed on 24 December 2026 against commit `bda7d26` and the local working tree, including the in-progress GPU backend changes.

This review describes the state before implementation. All five Vulkan shader sources are present on the feature branch. See the [experiment guide](EXPERIMENTS.md) for the new commands, APIs and measurement limits. Hardware validation of the GPU experiments remains open.

## Recommendation

The most useful question for the next version is **how much GPU traffic a machine can sustain while keeping CPU latency within a chosen limit**. Answering it requires a reliable baseline, a way to control demand, and evidence that both devices were active throughout each measurement.

I would tackle the work in this order.

1. Fix the build, crashes and GPU pointer-chase coverage.
2. Measure where bandwidth saturates for each operation and processor type.
3. Give CPU and GPU workloads a common measurement interval.
4. Add controlled traffic generation and preserve individual trials.
5. Measure loaded latency (B5) and bandwidth sharing (B6).

The existing separation between the C++ library, CLI and Python reports is worth keeping. The [topology API](include/uma_bench/topology.hpp), [pinned CPU workers](src/cpu_load.cpp), [GPU device interface](src/gpu_device.hpp) and [statistical helpers](src/results.cpp) already cover much of what these experiments need.

## 1. What was verified

The review covered the current source, public headers, tests, build configuration, reporting scripts and saved measurements from seven machines. Builds and reproductions ran in temporary directories using the existing MIPP headers.

| Check | Result |
|---|---|
| CPU-only static build | Successful. All five tests passed, including the installed-package consumer. |
| Default Vulkan build | Failed. [CMake](CMakeLists.txt#L99) still expects five deleted shader sources. |
| Shared build with Vulkan, CUDA, HIP and SYCL | Compiled in a temporary copy with the five shaders restored from Git. HIP targeted `gfx1150`. |
| Tests in that shared build | Four passed, three vendor GPU tests skipped, and two aborted during Vulkan device enumeration. |
| GPU execution | No GPU was exposed in the review environment. Kernel correctness and performance remain unverified on hardware. |

The saved measurements discussed below come from the local `results/` directory, which Git ignores. They predate this review and may reflect different code revisions. Treat them as evidence for choosing experiments, not as validation of the current backends.

## 2. Fixes before collecting more data

### Reproduced failures

| Finding | Evidence | Recommended fix and regression test |
|---|---|---|
| Missing Vulkan shaders | The default build needs `load.comp`, `window.comp`, `chase.comp`, `message.comp` and `compute.comp`. Restoring them in a temporary copy allowed compilation. | Restore the sources or update the generation rules and [Vulkan includes](src/gpu_vulkan.cpp#L9) together. Test a clean checkout in CI. |
| Small latency window crashes the process | With `everywhere = true`, `largest = 8192` and six cores, [the per-thread limit](src/benchmarks_latency.cpp#L320) falls below the first 2 KiB window. The worker calls [sizes.back()](src/benchmarks_latency.cpp#L70) on an empty vector. The probe exited with signal 11. | Validate the per-thread limit before starting workers. Test the smallest valid size and one byte below it. |
| A positive duration can produce no passes | A CPU `run_for` call with `1e-20` seconds returned zero passes. [CPU result assembly](src/cpu_load.cpp#L193) assumes at least one pass. [GPU result assembly](src/gpu.cpp#L268) makes the same assumption. | Reject nonfinite durations and either guarantee one completed pass or reject durations below a documented minimum. Test both paths. |
| GPU discovery can abort CPU-capable programs | The Vulkan and installed-consumer tests both aborted when `vkEnumeratePhysicalDevices` returned `-3`. [Discovery](src/gpu_vulkan.cpp#L187) catches instance creation failures only. | Distinguish an unavailable backend from a driver failure. Let automatic selection fall back to CPU with a diagnostic. Preserve the error when the user explicitly requests the failing device. |

### GPU latency coverage

The [GPU latency implementation](src/gpu.cpp#L369) caps a launch at 524,288 dependent reads. Each [chain link](src/chain.hpp) occupies 64 bytes. The [kernel](src/gpu_kernels.hpp#L113) starts at index zero on both the warm-up and timed passes. For large windows the two passes therefore visit the same subset of links.

| Requested window | Fraction of distinct links visited per pass |
|---|---:|
| 16 MiB | 100% |
| 32 MiB | 100% |
| 64 MiB | 50% |
| 128 MiB | 25% |
| 256 MiB | 12.5% |

The visited links are scattered across the requested address range. Repeating the same subset may bias the result on machines with large caches. The size of that bias needs hardware testing.

Keep each launch short enough for the driver and carry the final link index into the next launch. Complete a full warm-up traversal before timing. Verify coverage on a known cycle larger than 32 MiB and compare the old and new curves on the same GPU.

### Other risks found by inspection

- [GPU module loading](src/gpu.cpp#L86) accesses a mutable static map without synchronization. Protect concurrent first use and document which operations are safe on a shared device.
- [CPU allocation](src/memory.hpp) requests huge pages without checking what Linux actually supplied. Record observed page coverage before attributing latency changes to address translation.
- [Latency aggregation](src/benchmarks_latency.cpp#L336) assumes every round contains identical points in the same order. Match samples by device and window so missing GPU measurements cannot misalign later points.

## 3. Complete the bandwidth baseline (B3)

The saved CPU copy results show why a sweep is useful. On three machines, using all core types delivered less throughput than using the P-cores alone.

| Machine | P-cores only, GB/s | All core types, GB/s | Change |
|---|---:|---:|---:|
| Intel Core Ultra 7 165H | 65.8 | 60.7 | −7.7% |
| Intel Core Ultra 7 256V | 59.1 | 65.3 | +10.5% |
| AMD Ryzen AI 9 HX 370 | 47.9 | 42.4 | −11.4% |
| CIX P1 | 53.4 | 44.9 | −16.0% |
| Apple M1 Ultra | 188.4 | 225.6 | +19.8% |

Source data are the `cpu P:0` and `cpu all:0` copy rows in each machine's `bandwidth_alone.csv`. Percentages use the original values before rounding. These comparisons do not establish which thread count is optimal.

Extend [the bandwidth benchmark](src/benchmarks_bandwidth.cpp#L18) to sweep CPU thread counts, placement, SMT, GPU workgroup counts and working-set sizes. Include normal and non-temporal CPU stores, copies and explicit read/write ratios. The current implementation pairs only the last CPU placement with the GPU. Let callers choose which placements to pair.

Report both the highest repeatable throughput and the smallest configuration that achieves a configurable fraction of it. **95% of peak** is a useful starting threshold. Preserve the full curve so users can choose another threshold later.

## 4. Build a reusable experiment runner

[Concurrent bandwidth runs](src/benchmarks_bandwidth.cpp#L52) start the GPU asynchronously and then start the CPU. Each [Run](include/uma_bench/run.hpp) measures time from its own first pass. Calculating both rates over the same relative interval does not establish how much work overlapped in real time.

A shared runner could serve bandwidth, settling, latency, sharing and power experiments.

1. Prepare allocations, pinned workers and GPU kernels before timing.
2. Warm up both sides and confirm the background workload is active.
3. Record a common measurement interval with host timestamps and device timing information. Record clock alignment uncertainty where applicable.
4. Keep the background load running until the probe has finished.
5. Save start skew, measured overlap, achieved rates, counters and frequencies with each trial. Flag trials with insufficient overlap.

Test the runner with deliberately delayed starts, early finishes and a failed worker. A partial overlap should be visible in the result.

### Control the offered load

Support three workload modes.

| Mode | Purpose |
|---|---|
| Maximum | Establish the unconstrained baseline. |
| Fixed rate | Sweep intermediate demand using calibrated worker counts and arithmetic between memory accesses. |
| Bursts | Vary burst duration and gaps while holding average demand constant. |

Record requested demand, achieved application bandwidth and measured aggregate DRAM reads and writes separately. The saved 165H counter check estimated that ordinary stores read approximately 34% of destination lines first on P-cores and 99% on E-cores. The same application write rate can therefore create very different DRAM demand.

Calibrate each configuration alone before pairing devices. If a regulator adjusts demand during contention, save its adjustments and compare against an unregulated run. Aggregate DRAM counters alone cannot identify each device's contribution.

## 5. Run the core research experiments

| Benchmark | Experiment | Main output | Sanity check |
|---|---|---|---|
| B4 · Idle latency | Sweep dependent random reads across cache and DRAM sizes. Compare verified page sizes where available. | Baseline latency by device, working set and page size. | Confirm full chain coverage. |
| B5 · Loaded latency | Probe CPU latency under GPU load, then reverse roles. Include CPU-only and GPU-only controls. Sweep roughly 12 load levels. | Median, p95 and p99 latency against achieved traffic. Identify where latency reaches 1.5× and 2× idle. | Zero background load should reproduce B4. |
| B6 · Sharing matrix | Sweep each side from 0% to 100% of its calibrated demand in 20% steps. Repeat for read/write combinations and selected placements. | A 6 × 6 heatmap per device showing achieved bandwidth divided by requested bandwidth. Leave zero-demand ratios undefined. | With one side idle, the other should reproduce its B3 baseline at maximum demand. |
| B7 · Shared power | Run arithmetic-heavy kernels alone and together for durations from milliseconds to a minute. | Throughput loss, frequencies, package energy and throttling. | Check that memory traffic remains low. |
| B8 · Prediction | Reserve workloads and load levels that were excluded from model fitting. | Prediction error by device and workload. | Compare with a simple baseline and report where predictions fail. |

For B5, the current fastest-of-three cache estimate cannot describe tail latency. Collect enough independent samples and specify whether percentiles describe individual loads, batches of dependent loads or whole runs. A percentile of batch averages answers a different question from a percentile of individual reads.

## 6. Make results reproducible

- **Preserve paired trials.** [Bandwidth aggregation](src/benchmarks_bandwidth.cpp#L72) computes the CPU and GPU medians separately. Save both values from every round so combined throughput and slowdown can be calculated from observations that occurred together.
- **Control drift.** Randomize trial order with a recorded seed, interleave idle baselines and measure background traffic before and after each block. Use B2 to choose warm-up time.
- **Report uncertainty.** Extend the [bootstrap utilities](src/results.cpp) to resample paired trials together. Start with ten or more repetitions for research runs and increase the count when intervals remain wide.
- **Save the experiment configuration.** Add the Git revision and dirty state, compiler and flags, effective benchmark options, page coverage, CPU placement, GPU identity, driver, allocation type and seed to each run. Give each run a unique directory to prevent accidental mixing of results.
- **Check cross-API comparisons.** [The comparison script](scripts/apis.py) can assign the same fallback identity to GPUs without a render node. Prefer a stable device identifier and flag uncertain matches.

## 7. Longer-term opportunities

| Enhancement | Benefit |
|---|---|
| Platform-specific counter providers | Extend the [Intel counter implementation](src/counters.cpp) to additional platforms. Record each counter's scope and validate it with B1 before using it as DRAM traffic. |
| Multiple pointer chains, strided and random accesses | Separate memory-level parallelism, locality and latency effects. |
| Cache interference and producer–consumer pipelines | Measure eviction and the cost of handing shared data between CPU and GPU. |
| Energy per byte and per completed task | Find efficient operating points under a power limit. |
| Python bindings and versioned result files | Make sweeps and analysis easier to automate once the experiment API stabilizes. |

## Suggested milestones

These are proposed milestones, not release commitments.

| Milestone | Deliverable |
|---|---|
| v0.2 | Build fixes, boundary checks, full GPU chain coverage and CI for CPU-only and GPU-enabled configurations. |
| v0.3 | Saturation sweeps, configurable traffic mixes and idle latency baselines. |
| v0.4 | Shared experiment runner, controlled demand and per-trial results. |
| v0.5 | Loaded latency curves and sharing heatmaps validated against B3 and B4. |
| v0.6–v0.7 | Power isolation and prediction tests on held-out workloads. |
| v1.0 | Stable public API, documented backend capabilities and reproducible packages. |

The first research deliverable should be a curve for one machine showing **CPU latency versus achieved GPU bandwidth**, with uncertainty, observed clocks and a zero-load reference. That single experiment exercises the most important parts of the proposed framework before expanding to the full machine and backend matrix.
