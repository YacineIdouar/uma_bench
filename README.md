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
| B3 | Read, write and copy bandwidth of the CPU and of the GPU, alone and together | includes thread and GPU workgroup sweeps |
| | Read and write bandwidth of each cache level, on the CPU and on the GPU | done |
| B4–B5 | Idle and loaded latency, including CPU-only controls | `idle` and `loaded` |
| B6–B7 | Sharing matrix and compute-only power controls | `sharing` and `power` |
| B8 | Transfer slowdown predictions to a held-out operation mix | `scripts/experiment.py --train` |

See [the experiment guide](EXPERIMENTS.md) for examples, result formats, pacing limits, the C++ API and optional [Python bindings](EXPERIMENTS.md#python-bindings).
Version 0.2 changes public result structures and the GPU module interface. Rebuild consumers and optional GPU modules together.

## Build and run

### Packages to install

Arch Linux:

```sh
sudo pacman -S --needed base-devel git cmake hwloc vulkan-headers vulkan-icd-loader shaderc \
    python python-jinja python-jsonschema python-matplotlib
sudo pacman -S --needed vulkan-intel         # the driver of the GPU: or vulkan-radeon, or vulkan-asahi
```

Ubuntu 24.04, Debian 12, or later:

```sh
sudo apt install build-essential git cmake pkg-config libhwloc-dev libvulkan-dev glslc mesa-vulkan-drivers \
    python3 python3-jinja2 python3-jsonschema python3-matplotlib
```

Fedora, and Fedora Asahi Remix on a Mac:

```sh
sudo dnf install gcc-c++ make git cmake pkgconf-pkg-config hwloc-devel vulkan-headers vulkan-loader-devel glslc \
    mesa-vulkan-drivers python3 python3-jinja2 python3-jsonschema python3-matplotlib
```

| What | Version | Needed for |
|---|---|---|
| C++ compiler, CMake, `make`, `pkg-config`, `git` | C++17, CMake 3.20 | The build |
| hwloc, with its headers | 2.4 or later, but not 3 | The cores and the caches |
| Vulkan headers and loader, `glslc` | Vulkan 1.1 | The GPU side. Without them: `cmake -B build -DUMA_BENCH_VULKAN=OFF`, for the CPU only |
| Vulkan driver of the GPU | | Running on the GPU. Mesa has those of Intel, AMD and Apple GPUs. Those of NVIDIA GPUs, of a Jetson and of a recent Mali come with the system of the vendor |
| Python with `jinja2` and `jsonschema` | Python 3.9 | The headers of MIPP, generated once |
| `matplotlib` | | `scripts/report.py` and `scripts/snapshot.py`. Not needed on a machine that only measures |

**CUDA, HIP and SYCL** (not needed): the same GPU kernels with the API of the vendor, to compare it with Vulkan. Install the one of
your GPU:

| API | For | Install | `cmake` option |
|---|---|---|---|
| CUDA | NVIDIA, also a Jetson (JetPack has it) | `cuda` on Arch, or the packages of [NVIDIA](https://developer.nvidia.com/cuda-downloads) | `-DUMA_BENCH_CUDA=ON` |
| HIP | AMD | `rocm-hip-sdk` on Arch, or the packages of [AMD](https://rocm.docs.amd.com/) | `-DUMA_BENCH_HIP=ON` |
| SYCL | Intel | `intel-oneapi-dpcpp-cpp intel-compute-runtime level-zero-headers level-zero-loader` on Arch, or the packages of [Intel](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html) | `-DUMA_BENCH_SYCL=ON` |

- **Ubuntu 22.04** has no `glslc` package. Take it from the [Vulkan SDK](https://vulkan.lunarg.com/), or build without the
  GPU.
- **Check the GPU** with `vulkaninfo --summary` (package `vulkan-tools`): it must be in the list.
- **Font of the figures:** Libertinus Serif if it is installed (`otf-libertinus` on Arch), otherwise STIX, which comes with
  `matplotlib`.
- **Root** is only needed to install these packages, to open the DRAM counters and to fix the clocks (below).

[MIPP](https://github.com/aff3ct/MIPP) (version 2.6.0, branch `develop`), for the CPU kernels, is a git submodule: there is
nothing to install. It does not store its headers, so the first `cmake` generates them in `lib/MIPP/include`, in about 20 s.
Let it finish: if it is interrupted, the build then says that there is no `Makefile`, and `cmake -B build` must be run again. If
`jinja2` or `jsonschema` is missing, `cmake` installs both in the build folder, which needs a network (and `python3-venv` on
Ubuntu and Debian). On a machine without one, unpack `mipp-v2.6.0-headers.tar.gz` from the
[releases](https://github.com/aff3ct/MIPP/releases) and add `-DUMA_BENCH_MIPP_INCLUDE=<folder of mipp.hpp>`.

### Build, test and run

Run `./run.sh` from the repository root. **Vulkan runs first**, followed by every vendor API enabled in that CMake build directory. The launcher runs B0 through B8 where supported. Use `--no-gpu` for a CPU-only build and run.

```sh
git submodule update --init                   # once after cloning
./run.sh                                      # Vulkan on a fresh build
./run.sh --api sycl                           # Vulkan, then SYCL
./run.sh --api cuda --api hip                 # add CUDA and HIP to the build
./run.sh --quick                              # shorter check of the configured backends
./run.sh --quick --new-only                   # start at saturation
./run.sh --no-gpu                             # CPU only, no Vulkan required
./run.sh --gpu renderD129                     # select this render node for every backend
./run.sh --build build-clang --cxx clang++    # choose a build folder and compiler
```

The `--api` option enables a CMake module and stays in effect for that build directory. You can also configure it directly. These two examples both run Vulkan followed by CUDA on a fresh build.

```sh
./run.sh --build build-cuda --api cuda

cmake -S . -B build-cuda -DUMA_BENCH_CUDA=ON
./run.sh --build build-cuda
```

To remove CUDA from that build, run `cmake -S . -B build-cuda -DUMA_BENCH_CUDA=OFF`. Each backend prefers an integrated GPU and otherwise uses its first available GPU. On laptops with two GPUs, check the device names in the report before comparing results. If a backend cannot find a GPU, the launcher reports the failure, attempts the remaining backends and exits with an error.

Each suite creates a fresh directory under `results/<machine>/`. Use `--out DIR` to choose another parent. With multiple backends, the printed `README.md` links to separate folders such as `vulkan/` and `cuda/`, each with reports and a `run.log`. The suite covers both latency probe directions, a CPU-only control and two sharing matrices. The `sharing-write` report includes the B8 prediction check trained on `sharing-read`. The launcher skips B1 when DRAM counters are unavailable.

On Intel laptops, `./run-intel.sh --api sycl` selects the Intel iGPU at PCI `00:02.0` for both Vulkan and SYCL.

### Classic benchmarks and individual commands

```sh
cmake -B build && cmake --build build -j
ctest --test-dir build
./run.sh --classic-only                      # original B0–B3 suite, writes directly to results/<machine> or --out DIR
scripts/report.py results/<machine>          # tables and figures in report.md
scripts/snapshot.py results/<machine>        # M1u_architecture.svg for example: caches, memory, bandwidths. Its caption in .txt
                                             # M1u_latency.svg: the same with the latencies, if they were all measured
                                             # Both scripts take --pdf: also a PDF of each figure, for LaTeX

build/uma-bench caches --latency             # needed for M1u_latency.svg, unless the machine declares no cache size

build/uma-bench caches                       # one benchmark alone, here the caches: adds its files to results/<machine>
build/uma-bench memory                       # the one that compares the kinds of GPU memory (cached by the CPU or not...)
scripts/memories.py results/<machine>        # its figure, memories.svg, and its tables, memories.md. --pdf: a PDF too
```

With the API of the vendor, here CUDA. It is the same for `hip` and `sycl`:

```sh
cmake -B build -DUMA_BENCH_CUDA=ON && cmake --build build -j
build/uma-bench inventory --api cuda         # results in results/<machine>/cuda: the messages between the CPU and the GPU
build/uma-bench memory --api cuda            # and each way to allocate, 1 min for each one
scripts/apis.py results/<machine>            # Vulkan and CUDA side by side: apis.svg and apis.md. The Vulkan results are needed too
./run.sh --api cuda --classic-only           # Vulkan in results/<machine>, CUDA in results/<machine>/cuda
```

- **HIP builds for the GPU of this machine.** For another one, add `-DUMA_BENCH_hip_FLAGS=--offload-arch=gfx1150`.
- **SYCL only looks at Level Zero,** the driver of Intel. For another one, set `ONEAPI_DEVICE_SELECTOR` (e.g. `cuda:gpu`).

No root needed, but Linux must open the DRAM counters: `sysctl kernel.perf_event_paranoid` must give 0 or less.

**Close the browser first.** A video alone moves 5 to 10 GB/s, and everything here measures the DRAM. The program prints
the traffic of the others before each benchmark, saves it with the results, and says when it is too high.

### Fixed clocks

The only step of a measurement that needs root. `restore` puts back exactly what was there; a reboot does too.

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
find_package(uma_bench 0.2 REQUIRED)         # or add_subdirectory(uma_bench)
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

CMake options: `BUILD_SHARED_LIBS`, `UMA_BENCH_VULKAN`, `UMA_BENCH_CUDA`, `UMA_BENCH_HIP`, `UMA_BENCH_SYCL` (all OFF: CPU only),
`UMA_BENCH_TOOLS`, `UMA_BENCH_TESTS`. The last three APIs are modules, `libuma_bench_cuda.so` and so on, opened only when
`list_gpus(Gpu_api::CUDA)` asks for them. They are looked for beside the program, then in `lib/uma_bench`; `UMA_BENCH_MODULES`
gives another folder.

## Good to know

- **Placements** are written `KIND:THREADS[:apart|together][:siblings]`. Kinds are `P`, `E`, `LPE` on Intel, and `all`; 0
  threads means as many as possible. One thread per core unless `siblings` is given.
- **Bytes** are those that a kernel touches: a copy of *n* bytes touches 2*n*.
- **Cache sizes** come from hwloc for the CPU. Vulkan gives none for the GPU, and some Arm boards declare none: `caches` then
  finds them, and who shares them, with the latency of random reads. They are written with a `~`. `--latency` does the
  same everywhere, to compare with the declared sizes.
- **A system cache**, shared by the CPU and the GPU, is declared by no machine. `caches` looks for one and calls it *possible*. The
  figures then show it as `SLC`: check it on the curve. See [FUNCTIONS.md](FUNCTIONS.md), §2.6.
- **A normal CPU write** may or may not read the line first, depending on the core and on the load. Use the
  non-temporal kernels (`WRITE_NT`, `COPY_NT`) when the traffic must be known.
- **Counters** are detected automatically on supported Intel systems. Other Linux PMUs can be configured explicitly. See [counter setup](EXPERIMENTS.md#timing-counters-and-output).
- **Arm**: B0 and B2 have run on a Jetson AGX Orin, where the GPU kernels give the right results.
- With several GPUs, Vulkan also wakes the discrete one. `VK_LOADER_DRIVERS_SELECT='*intel*'` avoids it.
