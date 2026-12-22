# uma_bench

Micro-benchmarks that characterize how the CPU and the GPU of a chip with unified memory share the DRAM bandwidth. A C++17
library, with a small command-line program on top. The reasons behind each benchmark are in
[the study's note](../Hardware_characterization_microbenchmarks.md). What each function does, and why to use it, is in
[FUNCTIONS.md](FUNCTIONS.md).

| | Benchmark | State |
|---|---|---|
| B0 | Inventory: cores and who is close to whom (hwloc), caches, GPUs, counters | done |
| B1 | DRAM counters against loads whose traffic is known | done |
| B2 | How long before the clocks are steady | done |
| B3 | Read, write and copy bandwidth of the CPU and of the GPU, alone and together | done with all the cores; no search for the best number of threads |
| B4–B8 | Latency, sharing, power, prediction | not started |

## Build and run

Needs CMake 3.20, a C++17 compiler, hwloc 2.4 or later (not 3) and, for the GPU, Vulkan and `glslc`. The CPU kernels use
[MIPP](https://github.com/aff3ct/MIPP) (version 1, branch `master`), a git submodule.

```sh
git submodule update --init                  # once after cloning, or after pulling a version that did not have MIPP
cmake -B build && cmake --build build -j     # another compiler: cmake -B build -DCMAKE_CXX_COMPILER=clang++
ctest --test-dir build

./run.sh                                     # builds if needed, then runs B0 to B3 (5 min)
./run.sh --build build-clang --cxx clang++   # the same, with another build folder and another compiler
scripts/report.py results/<machine>          # tables and figures in report.md
scripts/snapshot.py results/<machine>        # a simple picture: who shares what, who gets how much bandwidth
```

No root needed, but Linux must open the DRAM counters: `sysctl kernel.perf_event_paranoid` must give 0 or less.

**Close the browser first.** A video alone moves 5 to 10 GB/s, and everything here measures the DRAM. The program prints
the traffic of the others before each benchmark, saves it with the results, and says when it is too high.

### Fixed clocks

The only step that needs root. `restore` puts back exactly what was there; a reboot does too.

```sh
sudo scripts/clocks.sh lock                  # or with --cpu, --uncore, --gpu MHZ; --dry-run shows without writing
build/uma-bench settle --out results/<machine>-locked
sudo scripts/clocks.sh restore
```

The default clocks were chosen for a Core Ultra 7 165H. For another machine, take what `settle` shows it can sustain.

## Use it in another project

```sh
cmake --install build --prefix ~/.local      # or: cd build && cpack, for an archive
```

```cmake
find_package(uma_bench 0.1 REQUIRED)         # or add_subdirectory(uma_bench)
target_link_libraries(app PRIVATE uma_bench::uma_bench)
```

```cpp
#include <uma_bench/cpu_load.hpp>
#include <uma_bench/gpu.hpp>
#include <uma_bench/topology.hpp>
using namespace uma_bench;

const Topology topology = Topology::detect();                        // the running machine, through hwloc
topology.distance(0, 5);                                             // Distance::SAME_CORE, SAME_L2, SAME_L3, MEMORY
const auto cpus = topology.place(Placement::parse("E:4:together"));  // 4 E-cores that share an L2

Cpu_load cpu(cpus, 64 << 20);                                        // one pinned thread per CPU, 64 MB each
const Run run = cpu.run_for(Cpu_op::COPY, 0.5);                      // run.bytes_per_second(), run.passes
Gpu gpu(list_gpus().at(0));
gpu.run(Gpu_op::READ, 100);
```

The library prints nothing, reports errors as exceptions, leaves the caller's thread where it was, and gives no value
(`std::optional`) for what a machine cannot count. No hwloc or Vulkan type appears in its headers.

CMake options: `BUILD_SHARED_LIBS`, `UMA_BENCH_VULKAN` (OFF: CPU only), `UMA_BENCH_TOOLS`, `UMA_BENCH_TESTS`.

## Good to know

- **Placements** are written `KIND:THREADS[:apart|together][:siblings]`. Kinds are `P`, `E`, `LPE` on Intel, and `all`; 0
  threads means as many as possible. One thread per core unless `siblings` is given.
- **Bytes** are those that a kernel touches: a copy of *n* bytes touches 2*n*.
- **A normal CPU write** may or may not read the line first, depending on the core and on the load. Use the
  non-temporal kernels (`WRITE_NT`, `COPY_NT`) when the traffic must be known.
- **Counters** exist for Intel laptop and desktop chips only for now. Elsewhere B1 is skipped; B0 and B2 run.
- **Arm**: B0 and B2 have run on a Jetson AGX Orin, where the GPU kernels give the right results.
- With several GPUs, Vulkan also wakes the discrete one. `VK_LOADER_DRIVERS_SELECT='*intel*'` avoids it.
