# uma_bench: what each function does, and why to use it

*22 December 2026, version 0.1.0. To build and run: [README](README.md). Reasons behind the choice of benchmarks:
[the study's note](../Hardware_characterization_microbenchmarks.md). The figures come from the laptop, a Core Ultra 7
165H.*

The library has two layers:

- **Four benchmarks** (§2). Each answers one question about the machine. Run them first on any new machine.
- **Building blocks** (§3): choose CPUs, load the CPU or the GPU, read the counters, compare results. The benchmarks are
  made of them, and so will be your own experiments (§4).

---

## 1. Which function do I need?

| I want to | Use |
|---|---|
| Know if the machine is quiet enough to measure | `measure_background()` |
| Know which cores are really close to each other | `measure_neighbours()` (B0) |
| Know if the DRAM counters can be trusted | `check_counters()` (B1) |
| Know how long to warm up before measuring | `measure_settling()` (B2) |
| Know how fast each side reads and writes, alone and together | `measure_bandwidth()` (B3) |
| Choose cores without writing their numbers | `Topology::place()` |
| Load the DRAM from the CPU | `Cpu_load` |
| Load the DRAM from the GPU | `Gpu` |
| Load the cores or the GPU **without** the DRAM | The `COMPUTE` kernel of either |
| Measure the traffic, energy or power of the whole machine | `Counters` |
| Know if the GPU slowed down because of its clock | `Gpu_sensors` |
| Know if a difference is real or just noise | `compare()` |
| Remember under which conditions a result was obtained | `current_settings()`, `save_settings()` |

---

## 2. The benchmarks

Header: `uma_bench/benchmarks.hpp`. Each function returns its results, and `save(dir)` writes them as CSV files in a folder
that exists. Nothing is printed. To follow a run, pass a `Progress` function: it receives a line of text at each step. The
results are structures (`Background`, `Neighbours`, `Counter_check`, `Settle`, `Bandwidth`), whose fields are described in the header.

**Run them one at a time.** They all measure the DRAM, so two at once would measure each other.

### 2.1 `measure_background()`: is the machine quiet?

- **Does:** listens to the DRAM counters for 2 s without doing anything. Returns the median traffic of the other programs and
  their bursts. `noisy()` says if it is too much: bursts above 3 GB/s, or more than 2 GB/s above the median.
- **Why:** a video in a browser moves 5 to 10 GB/s, and this traffic ends up in every result. Call it before each
  measurement and save the value with the results.
- **No value** if the machine has no DRAM counter.

### 2.2 `measure_neighbours()`: B0, who is close to whom?

- **Does:** for each pair of CPUs, two threads pass a cache line back and forth. The result is the time for one trip, in ns.
  Pairs are then grouped by type of core and by what hwloc says they share: core, L2, L3, or only the memory.
- **Why:** hwloc repeats what the firmware declares, which can be incomplete, especially on Arm boards. If the declared
  neighbours are wrong, every experiment such as "4 cores sharing an L2" is wrong too.
- **Look at:** `surprises`, the cases where a closer CPU is not faster to reach.
- **On the laptop:** two E-cores sharing an L2 take 73 ns, but only 46 ns when they are in different groups. This is normal on
  these chips. The line was just written, so it is still in the L1 of the other core, and the request goes out to the L3 and
  back even when both share an L2.
- **It is not the latency of the L2.** For a buffer too large for the L1 (32 KB), sharing the L2 is 4 to 8 times faster.

`analyse_neighbours()` does the grouping alone, on times you already have. Use it to study saved results on another computer.

### 2.3 `check_counters()`: B1, do the DRAM counters tell the truth?

- **Does:** runs kernels whose traffic is known (CPU and GPU: read, write, copy) and compares it with what the counters saw.
  The traffic of the idle machine, measured just before and after each run, is subtracted.
- **Why:** every later result about shared bandwidth relies on these counters. A counter that misses the GPU, or counts twice,
  would not be visible later.
- **Look at:** `error` for each kernel, and `lines_read_first`: the part of the written lines that the CPU read before writing
  them.
- **On the laptop:** the counters are right within 1.5%. But the six P-cores together read only a third of the lines before a
  plain write, while the E-cores read them all. The same C code therefore costs 1.5 times more traffic on the E-cores.
- **Throws an exception** if the machine has no DRAM counter. `uma-bench all` then skips B1 and goes on with B2.

| Option (`Counter_check_options`) | Default | Change it to |
|---|---|---|
| `placements` | All the cores of each type | Test other groups of cores, such as `{"P:1"}` |
| `bytes` | 4 GB per run, or a little more | Get a better precision (more) or a faster run (less) |
| `repeats` | 9 | Resist the bursts of other programs better |

### 2.4 `measure_settling()`: B2, when is a measurement valid?

It runs four tests. The first three use a memory copy and arithmetic, on each type of core, on all the cores together and on
the GPU. The last one only copies:

| Test | Question | What to do with the answer |
|---|---|---|
| **Warm-up** (`warm_ups`, `curves`) | After a sleep, when do passes reach a steady duration? | Warm up at least that long before measuring |
| **Pauses** (`gaps`) | How much slower is a pass after 0.1 to 100 ms of sleep? | Know which pauses an experiment can afford |
| **Same** (`same`) | Does a load compared with itself show a difference? | Its interval is the smallest effect you can claim |
| **Long run** (`drift`) | Do 30 s of copy by all the cores and the GPU slow down as the chip heats up? | Know if long experiments need fixed clocks |

- **Why:** without it, a change of clock looks like a memory effect. After 100 ms of sleep, arithmetic on the P-cores is 2.4
  times slower, with no memory involved.
- **On the laptop:** copies are steady after 60 ms at most, and GPU arithmetic, the slowest, after 0.3 s. Nothing drifts over
  30 s.

| Option (`Settle_options`) | Default | Meaning |
|---|---|---|
| `placements` | All the cores of each type, then all the cores | Cores to test. The long run uses the last placement |
| `idle`, `warm_up`, `warm_up_repeats` | 0.5 s, 0.6 s, 6 | Sleep before each warm-up, its length, how many |
| `gaps`, `gap_repeats`, `gap_seconds` | 0 to 100 ms, 15, 0.3 s | Pauses to try, and the least number and duration of each |
| `same_pairs` | 15 | Pairs in the "same" test; 0 skips it |
| `drift` | 30 s | Length of the long run; 0 skips it |

`analyse_warm_up()` does the analysis alone, on curves you already have. `settled_after` has no value when the curves are too
noisy to tell: measure again on a quiet machine, do not guess.

### 2.5 `measure_bandwidth()`: B3, how fast can each side read and write?

| Result | What is measured |
|---|---|
| `alone` | Read, write and copy, on each type of core, on all the cores together, then on the GPU |
| `together` | All the cores and the GPU at the same time: both read, both write, one reads while the other writes (both ways), both copy |

- **Why:** this is the first picture of the sharing. It says who loses what, and that depends on who reads and who writes.
- **On the laptop**, in GB/s:

| All the cores | GPU | Cores, alone → together | GPU, alone → together | Sum |
|---|---|---|---|---|
| Read | Read | 83 → 43 | 78 → 37 | 80 |
| Write | Write | 39 → 21 | 69 → 20 | 41 |
| Read | Write | 83 → 30 | 69 → 40 | 70 |
| Write | Read | 39 → 38 | 78 → 15 | 53 |

- **The side that writes wins** when the other one reads. While the cores write, the GPU loses 80% of its reads and the cores
  almost nothing.
- **The bandwidth is what the program reads and writes.** It can be measured on every machine, even without DRAM counters. The
  DRAM may move more, because a CPU may read a line before writing it (§2.3).

| Option (`Bandwidth_options`) | Default | Meaning |
|---|---|---|
| `placements` | All the cores of each type, then all the cores | Cores to test. Only the last placement runs with the GPU |
| `seconds` | 0.5 s | Length of each measure, after 0.3 s of warm-up |
| `rounds` | 3 | How many times everything is measured. The median is kept, so a short burst of another program does not count |

---

## 3. The building blocks

### 3.1 Choosing the cores: `topology.hpp`, `affinity.hpp`

**Why:** Linux numbers its CPUs in an order that means nothing. On the laptop, CPUs 0 and 5 are the same core, but 0 and 1 are
not. A program with fixed numbers is wrong on the next machine.

| Function | What it does | Why use it |
|---|---|---|
| `Topology::detect()` | Reads the running machine with hwloc | The start of every program. Call it once and keep the result |
| `Topology::from_xml(path)` | Reads another machine from a file | Prepare or analyse experiments for a machine you cannot reach |
| `save_xml(path)` | Writes that file, without host name or serial numbers | Keep the machine with its results |
| `place(placement)` | Gives the CPU numbers of a placement | The normal way to choose cores |
| `Placement::parse(text)` | Turns `"E:4:together"` into a placement | Take placements from a command line or a list |
| `distance(a, b)` | Says what two CPUs share: core, L2, L3 or only the memory | Know if they can disturb each other before the DRAM |
| `kinds()` | Lists the types of cores, the fastest first, with their clocks | Repeat an experiment on each type |
| `cpus()`, `cpu(n)`, `kind_of(n)` | Describe all the CPUs, or CPU *n* | Write a placement rule of your own |
| `l2()`, `l3()` | List the caches: size and CPUs | Choose a buffer larger than the caches |
| `gpus()`, `cpu_model()` | PCI GPUs, name of the processor | Match a GPU with its Linux files; label results |
| `Pin pin(n);` | Keeps the current thread on CPU *n* until the end of the scope | Your own measuring thread. `Cpu_load` pins its threads itself |

A placement is written `KIND:THREADS[:apart|together][:siblings]`:

| Text | On the laptop | Use it to study |
|---|---|---|
| `P:4` | 4 P-cores, one thread each | The usual case |
| `E:4` | 4 E-cores, two in each L2 group | Cores that share as little as possible |
| `E:4:together` | 4 E-cores in one L2 group | The effect of sharing an L2 |
| `P:4:siblings` | 2 P-cores, both threads of each | The effect of sharing a core |
| `LPE:0` | Both low-power cores (0: as many as possible) | Cores outside the L3 |
| `all:0` | One thread on each of the 16 cores | The most the CPU can ask for |

The `avoid` field of `Placement` leaves the cores of given CPUs free, for example the one of your measuring thread.

### 3.2 Loading the CPU: `cpu_load.hpp`

`Cpu_load(cpus, bytes_per_thread)` creates one pinned thread per CPU, each with its own memory. The threads sleep between two
runs. Give enough memory to exceed the caches, or you will measure the caches: in total, the benchmarks use 16 to 64 times
their size.

| Function | What it does | Why use it |
|---|---|---|
| `run(op, passes)` | Goes *passes* times over the memory | The **bytes** are known: check counters, compare durations |
| `run_for(op, seconds)` | Repeats passes until the time is over | The **duration** is known: warm up, or load the DRAM while something else is measured |
| `set_compute_iterations(n)`, `compute_iterations()` | Set or read the length of a `COMPUTE` pass | Give it the duration of a memory pass, for a fair comparison |
| `bytes_per_thread()`, `threads()` | Real size and number of threads | Compute the total memory (the size is rounded up to 4 KiB) |
| `Cpu_load::instruction_set()` | Kernels in use: `avx2`, `sse2`, `neon` or `generic` | Save it with the results: two machines may not run the same code |

**Which kernel?** The traffic is for each byte that the kernel touches; a copy of *n* bytes touches 2*n*.

| `Cpu_op` | DRAM reads | DRAM writes | Why choose it |
|---|---|---|---|
| `READ` | 1 | 0 | The simplest load, with no doubt about its traffic |
| `WRITE` | Up to 1 | 1 | What ordinary code does. Its reads depend on the core and on the load (§2.3) |
| `WRITE_NT` | 0 | 1 | Writes only, when the traffic must be known |
| `COPY` | Up to 1 | 0.5 | What `memcpy` and many pipeline stages look like. Same doubt as `WRITE` |
| `COPY_NT` | 0.5 | 0.5 | As many reads as writes, when the traffic must be known |
| `COMPUTE` | 0 | 0 | **The control.** If it slows the other side down too, the cause is not the memory but the clocks or the power |

`NT` means non-temporal: the write goes around the caches. On Arm it is only a hint, which the CPU may ignore.

### 3.3 Loading the GPU: `gpu.hpp`

| Function | What it does | Why use it |
|---|---|---|
| `list_gpus()` | Describes each GPU that Vulkan sees | Find the integrated one (`integrated`), its driver and its memory types |
| `Gpu(info, options)` | Opens a GPU and allocates its memory | The GPU counterpart of `Cpu_load` |
| `run(op, passes)`, `run_for(op, seconds)` | Same as for the CPU | Same reasons. Kernels are queued in advance, so the load has no gaps, and the GPU's own clock times them |
| `verify()` | Runs the kernels and checks what they wrote | Do it once per machine: a driver bug could give a fast but wrong kernel. Returns `false` if the CPU cannot see that memory |
| `set_compute_iterations(n)`, `compute_iterations()` | Set or read the length of a `COMPUTE` pass | Same as for the CPU |
| `info()`, `bytes()`, `memory_type()` | What was really opened and allocated | The driver may limit the size you asked for: save the real one |

The kernels are `READ`, `WRITE`, `COPY` and `COMPUTE`. A GPU writes whole lines without reading them, so there is no `NT`
version, and the traffic of `WRITE` is known.

| Option (`Gpu_options`) | Default | Change it to |
|---|---|---|
| `groups` | 1024 groups of 64 threads | **Make the GPU ask for less bandwidth.** Fewer groups move the same bytes with fewer threads at once |
| `bytes` | 256 MB | Change the duration of a pass, thus how finely you can observe the load |
| `memory_type` | Local to the GPU, visible to the CPU if possible | Compare cached and uncached memory |

**On the laptop, `groups` only matters below about 16.** A GPU copy alone reaches 66 GB/s with 1024 groups, 61 with 16, 24
with 4 and 6 with 1.

### 3.4 What a run gives: `run.hpp`

Both `run()` and `run_for()` return a `Run`:

| Field or function | Content | Why look at it |
|---|---|---|
| `bytes_per_second()` | Bytes touched ÷ duration | The usual result. This is what the **kernel** touched; the counters say what the **DRAM** moved |
| `passes` | Start and duration of each pass, one list per CPU thread | The average hides everything that varies: warm-up, bursts, slowest passes |
| `mhz` | Mean clock of the CPU threads, if it can be counted | Tell a slower clock from a slower memory |
| `seconds`, `bytes` | Totals | Compare with the counters |

`expected_traffic(op, bytes)` gives the DRAM reads and writes that a kernel should cause, as a `Traffic` whose `total()` adds
both. Use it to compare a run with the counters, or to know one side's traffic, since the counters only give the sum.

`to_string()` gives the name of a kernel or of a distance, for tables and files.

### 3.5 Counting: `counters.hpp`

| Function | What it does | Why use it |
|---|---|---|
| `Counters::read()` | Takes a `Sample`: time, DRAM bytes read and written, energy of the package, cores and GPU | Take one before and one after what you study |
| `after - before` | What happened between two samples | Divide by `time` for GB/s or watts |
| `has_dram()` | Says if the DRAM traffic can be counted | Decide early what the experiment can do on this machine |
| `status()` | For each counter, `ok` or the reason why it is missing | Tell a missing permission from missing hardware |
| `Gpu_sensors(render_node)` | Opens the clock files of a GPU, such as `renderD128` | See below |
| `mhz()`, `min_mhz()`, `max_mhz()` | Its clock now, and its limits | A GPU slowed by its clock is not slowed by the memory |
| `throttling()` | Why the driver lowers the clock: power, heat... | Separate the shared power budget from the shared memory |

- **The counters see the whole machine:** CPU, GPU, display and other programs, all added.
- **What cannot be read has no value** (`std::optional`), never zero. A zero would look like a measurement.

### 3.6 Describing the conditions: `machine.hpp`

| Function | What it does | Why use it |
|---|---|---|
| `Machine::detect(topology)` | Processor, kernel, memory modules, and a name for the results folder | Label the results |
| `dram_peak()` | Theoretical bandwidth, from the memory modules: 89.6 GB/s on the laptop | Express results as a part of the peak, and spot impossible ones. No value if the firmware does not describe the modules |
| `current_settings(topology, render_node)` | Clock limits, governor, power limits, mains or battery... | Two runs that disagree often had different settings. Take them just before each run |

### 3.7 Comparing and saving: `results.hpp`

| Function | What it does | Why use it |
|---|---|---|
| `median(values)` | Middle value | One pass disturbed by another program does not move it, unlike a mean |
| `quantile(values, q)` | Value below which a part *q* of them falls | `0.99` gives the slow passes, those that make a pipeline miss a deadline |
| `compare(a, b)` | How much the median of *b* differs from that of *a*, with a 95% interval | If the interval contains 0, no difference was shown |
| `Csv(path, header)`, `row(...)`, `write(cells)` | Writes a CSV file; `row` takes values, `write` takes texts | A missing value gives an empty cell, not a zero, and a row of the wrong length is an error |
| `save_settings(dir, name, settings)` | Writes the conditions of a run as JSON | Do it with the results, once the run is over |
| `save_inventory(dir, ...)` | Writes `machine.json` and `topology.xml` | Study the results later, on another computer |

---

## 4. Putting them together

The basic experiment of the thesis: how much does the CPU lose when the GPU copies memory?

```cpp
#include <chrono>
#include <cstdio>
#include <future>
#include <thread>

#include <uma_bench/cpu_load.hpp>
#include <uma_bench/gpu.hpp>
#include <uma_bench/topology.hpp>

using namespace uma_bench;

int main()
{
    const Topology topology = Topology::detect();
    Cpu_load cpu(topology.place(Placement::parse("P:0")), 256 << 20); // all the P-cores, 256 MB each
    for (const Gpu_info& info : list_gpus())
    {
        if (!info.integrated) continue;
        Gpu gpu(info);

        cpu.run_for(Cpu_op::READ, 0.3); // warm-up, see B2
        const Run alone = cpu.run_for(Cpu_op::READ, 1.);

        // the GPU starts before the measure and stops after it
        auto other = std::async(std::launch::async, [&] { return gpu.run_for(Gpu_op::COPY, 2.); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const Run shared = cpu.run_for(Cpu_op::READ, 1.);
        const Run gpu_run = other.get();

        std::printf("CPU alone %.1f GB/s, with the GPU %.1f GB/s; GPU %.1f GB/s\n", alone.bytes_per_second() * 1e-9,
                    shared.bytes_per_second() * 1e-9, gpu_run.bytes_per_second() * 1e-9);
    }
}
```

The GPU figure covers its whole 2 s, including the moments when the CPU was not reading. To keep only the common part, use
`passes`.

**To turn it into a result:**

1. Run it again with `Gpu_op::COMPUTE`. What the CPU still loses is not due to the memory.
2. Repeat it, mixing the order of the two cases, and give both lists of durations to `compare()`.
3. Save `measure_background()` and `current_settings()` with the numbers.

---

## 5. From the command line

| Command | What it runs | Time |
|---|---|---|
| `./run.sh` | Builds if needed, then B0 to B3 | 5 min |
| `build/uma-bench inventory` | `save_inventory()`, `verify()`, then B0 | 5 s |
| `build/uma-bench counters` | `measure_background()`, then B1 | 1 min |
| `build/uma-bench settle` | `measure_background()`, then B2 | 3 min |
| `build/uma-bench bandwidth` | `measure_background()`, then B3 | 1 min |
| `scripts/report.py results/<machine>` | Tables and figures, in `report.md` | |
| `scripts/snapshot.py results/<machine>` | A simple picture: who shares what, and who gets how much bandwidth. The details are in `report.md` | |
| `sudo scripts/clocks.sh lock`, then `restore` | Fixes the clocks, then puts them back | |

`uma-bench` also takes `--out DIR`, `--gpu NAME`, `--no-gpu`, `--drift S` and `--quick`. Without `--out`, a new run replaces the
previous results of the machine.

---

## 6. What the library cannot do yet

- **Measure memory latency.** `measure_neighbours()` times the exchange between two CPUs, not an access to the DRAM. This is
  B4 and B5.
- **Load at a chosen rate.** A load goes as fast as it can. The only controls are the number of CPU threads and the number of
  GPU groups. B6 needs a rate that can be set.
- **Split the counted traffic** between the CPU and the GPU. Each side's traffic must be computed with `expected_traffic()`.
- **Count DRAM traffic outside Intel laptop and desktop chips.** The clock of the GPU is also read on Intel only.
- **Promise much on Arm.** B0 and B2 have run on one machine, a Jetson AGX Orin. B1 has no counter to check there.
