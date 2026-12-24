# uma_bench: what each function does, and why to use it

*22 December 2026, version 0.1.0. To build and run: [README](README.md). Reasons behind the choice of benchmarks:
[the study's note](../Hardware_characterization_microbenchmarks.md). The figures come from the laptop, a Core Ultra 7
165H.*

The library has two layers:

- **Five benchmarks** (§2). Each answers one question about the machine. Run them first on any new machine.
- **Building blocks** (§3): choose CPUs, load the CPU or the GPU, read the counters, compare results. The benchmarks are
  made of them, and so will be your own experiments (§4).

---

## 1. Which function do I need?

| I want to | Use |
|---|---|
| Know if the machine is quiet enough to measure | `measure_background()` |
| Know which cores are really close to each other | `measure_neighbours()` (B0) |
| Know how long a message takes between a core and the GPU | `measure_gpu_neighbours()` (B0) |
| Know if the DRAM counters can be trusted | `check_counters()` (B1) |
| Know how long to warm up before measuring | `measure_settling()` (B2) |
| Know how fast each side reads and writes, alone and together | `measure_bandwidth()` (B3) |
| Know how fast each cache is, on the CPU and on the GPU | `measure_cache_bandwidth()` (B3) |
| Know what a write really moves in the DRAM | `check_counters()` (B1), and §2.7 |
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
results are structures (`Background`, `Neighbours`, `Counter_check`, `Settle`, `Bandwidth`,
`Cache_bandwidth`), whose fields are described in the header.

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

#### And with the GPU? `measure_gpu_neighbours()`

- **Does:** a kernel with a single thread runs on the GPU. Each CPU, one after the other, exchanges messages with it. The result is
  half a round trip, in ns. The launch of the kernel does not count: it is already running. It adds a GPU line to
  `neighbours.svg`, whose colours then follow a log scale.
- **Two places, not one:** the CPU writes its messages in one line and the GPU answers in another, 256 bytes further. Between two
  CPUs, a single line goes back and forth. A GPU that writes back an old copy of a line could otherwise erase a message.
- **It contains the wait of the GPU** between two looks at the memory, as a GPU reads slowly. It is the time to react to a
  message, not only the time for the data to move.
- **The kind of memory matters:** Vulkan does not promise that a running kernel sees what the CPU writes. Some GPUs keep the old
  value in their caches. All the kinds of memory that the CPU can write without a flush are tried, and the fastest one that works
  is used: it is in `neighbours_gpu.csv`. If none works, the file is empty and the figure has no GPU. The kernel gives up by
  itself, in less than a second.
- **On the laptop** (Core Ultra 7 165H, 24 December 2026): 343 ns with a P-core or an E-core, 365 ns with an LPE-core. Between two
  cores, it is 15 to 98 ns. `HOST_CACHED` memory is a little slower, 385 ns.
- **Vulkan may fail where the API of the vendor works.** With Vulkan, the NVIDIA GPU of this laptop does not see the messages in
  the memory of the CPU, only in its own (660 to 820 ns). With CUDA, it sees them in both, in about 1000 ns, with volatile reads.
  The reason is very probably its L2: with Vulkan it keeps a copy of the memory of the CPU, with CUDA it does not (see "The same
  kernels with CUDA, HIP and SYCL", §2.6). The Jetson AGX Orin, the M1 Ultra and the CIX P1 gave no answer with Vulkan, whatever the memory
  and the read. On the Jetson, try `uma-bench inventory --api cuda`.
- **Three ways to read the message,** tried in this order: a volatile read, an atomic operation, a non-temporal read. The first one
  that works is used: it is in the column `read` of `neighbours_gpu.csv`. For a volatile read, Mesa skips all the caches of an Intel
  GPU like the one of the laptop, but only the first one from Xe2 on: a Core Ultra 7 256V read the old value for ever in its last
  cache (8 MB). A non-temporal read skips them all: 529 ns there, from any core. On the laptop, it takes about 20 ns more than a
  volatile one.
- **Run it twice.** In one run on the laptop, started 50 s after the machine, the E-cores took 604 ns and not about 345 as in the
  others. The lines between the E-cores and the LPE-cores took twice as long too (180 ns and not 84). The P-cores had not changed
  (347 ns).

### 2.3 `check_counters()`: B1, do the DRAM counters tell the truth?

- **Does:** runs kernels whose traffic is known (CPU and GPU: read, write, copy) and compares it with what the counters saw.
  The traffic of the idle machine, measured just before and after each run, is subtracted.
- **Why:** every later result about shared bandwidth relies on these counters. A counter that misses the GPU, or counts twice,
  would not be visible later.
- **Look at:** `error` for each kernel, and `lines_read_first`: the part of the written lines that the CPU read before writing
  them.
- **On the laptop:** the counters are right within 1.5%. But the six P-cores together read only a third of the lines before a
  plain write, while the E-cores read them all. The same C code therefore costs 1.5 times more traffic on the E-cores. §2.7
  explains why, and what it changes in the other results.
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
  DRAM may move more, because a CPU may read a line before writing it. In this table, the sums of the two rows where the cores
  write are therefore only the least that the DRAM moved: see §2.7.

| Option (`Bandwidth_options`) | Default | Meaning |
|---|---|---|
| `placements` | All the cores of each type, then all the cores | Cores to test. Only the last placement runs with the GPU |
| `seconds` | 0.5 s | Length of each measure, after 0.3 s of warm-up |
| `rounds` | 3 | How many times everything is measured. The median is kept, so a short burst of another program does not count |

### 2.6 `measure_cache_bandwidth()`: B3, how fast is each cache?

- **Does:** all the threads of a type of core, then of the GPU, go around a small window of memory again and again. The window
  grows from a few KB to beyond the last cache: each time it no longer fits in one, the bandwidth falls.
- **Why:** it says how much a kernel gains when its data stay in a cache, so how much traffic it can spare the DRAM.
- **On the laptop**, in GB/s, all the threads together:

| | L1, read / write | L2, read / write | L3, read / write | DRAM, read / write (§2.5) |
|---|---|---|---|---|
| 6 P-cores | 1103 / 1269 | 760 / 403 | 376 / 198 | 84 / 45 |
| 8 E-cores | 700 / 674 | 331 / 92 | 88 / 57 | 48 / 30 |
| 2 LPE-cores (low-power E-cores) | 156 / 152 | 119 / 41 | none | 18 / 15 |
| GPU | 2028 / 1745 | 958 / 539 | not measured apart | 79 / 74 |

- **CPU:** each thread has its own window. The size of the caches comes from hwloc, and the window is about halfway between what
  the level above holds and what this one holds. If the L2 of all the cores together hold as much as the L3, the L3 is measured
  with fewer cores: see `threads`.
- **GPU:** all the threads share the same window, so each first-level cache has its own copy of it. Vulkan does not give the size
  of the caches: `find_cache_levels()` finds them in the curve. `bytes` is then only an
  estimate, and a cache hardly larger than the one above is missed. Some reads of the L2 are still served by the L1: its real bandwidth is a little lower.
- **Sizes that nothing declares** (every GPU, and the CPU of some Arm boards) come from the latency: `measure_cache_latency()`,
  then `use_latency()`. The bandwidth alone misses a cache as fast as the one above it: on the CIX P1, the L1 and the L2 both give
  104 GB/s. See below.
- **A GPU level that is a part of the next one:** if the bandwidth of the two is the same within 10%, and the latency grows less than
  1.5 times, the figures and the report keep only the second one. On the Core Ultra 7 256V, the search gives 32 KB (32 ns), then
  192 KB (42 ns) with the same bandwidth: this is one cache of 192 KB. The CSV files keep both.
- **Look at the curve** (`cache_curves.svg` in the report) before trusting a level that was found, especially on a new GPU.
- **System cache** (or SLC): some chips have one more cache in front of the DRAM, shared by the CPU and the GPU, and nothing declares
  it. `find_possible_cache()` looks for a second step after the last known cache, on every device. The result is in `possible` and
  in `cache_possible.csv`, not in `levels`: the step may be small, and the curve does not say what causes it.
  - **Trust it more** if the CPU and the GPU find about the same size. The size is often too small: a cache loses data before it
    is full. On the laptop, which has no system cache, nothing is found. If only the L2 of a P-core is given as known, the search
    finds the L3.
  - **In the figures and in the report**, the step is called `SLC` if the bandwidth falls less than 2.5 times. After a larger fall, it
    was the last cache of the device itself (the 2 MB of the GPU of the Ryzen AI 9 HX 370, 16 times faster than the DRAM). If the
    devices do not agree on the size, the clearest fall is kept. A published size (`SYSTEM_CACHES` in `scripts/report.py`) always
    replaces the estimate, and a step far from it is not the SLC. A step as large as the L3 of the CPU is not a second cache
    either. On the seven machines measured, three have an SLC in the figures: the M1 Ultra, the 256V and the Orin.

    | | Seen by | Size found | Read before / after | Write before / after | Is it one? |
    |---|---|---|---|---|---|
    | M1 Ultra | The E-cores | ~112 MB | 85 / 72 GB/s | 79 / 61 GB/s | Yes: 96 MB in the published specifications. The figures use this size |
    | Core Ultra 7 256V | Nothing near 8 MB | ~24 MB (LPE-cores), ~96 MB (P-cores) | 57 / 50, 119 / 96 GB/s | 46 / 33, 46 / 40 GB/s | These steps are not: the published size is 8 MB. The figures show it without a measure |
    | CIX P1 | The GPU | ~16 MB | 82 / 54 GB/s | 59 / 39 GB/s | No: it is as large as the L3 of the CPU (~16 MB found, 12 MB published), and one core finds a single cache there, then the DRAM. Radxa, which sells boards with this chip, calls this L3 the "System Cache". The GPU very probably uses it too: from 3 to 16 MB, its latency is 150 ns shorter in `HOST_CACHED` memory than in the usual one, which is what the CPU gains there (187 ns in the DRAM, 35 in the L3), and the two are almost the same in 64 MB. The translation of addresses should be the same for both, so it is a cache. The figures draw this L3 as shared with the GPU (`GPU_IN_L3` in `scripts/report.py`) |
    | CIX P1 | The E-cores, in the run of 24 December 2026 | ~48 MB | 42 / 40 GB/s | 76 / 53 GB/s | No: the latency shows no cache of this size on any core, it goes from the L3 to the DRAM. When the latency found the caches of these cores, the figures ignore a step that only the bandwidth shows |
    | Jetson AGX Orin | Not found by the search, but visible in the curve of one core | | 28 GB/s in 4 MB / 10 in the DRAM | 29 / 20 GB/s | Yes: 4 MB in the slides of NVIDIA (Hot Chips 2022). The figures use this size, without a measure. The latency of the GPU shows no cache after its own L2, of 4 MB too |

  - **It misses** a cache less than about 4 times larger than what is above it. All the cores together have large caches, so one
    core is measured alone too. The 4 MB of a Jetson AGX Orin are missed: the search starts at twice the L3 (2 MB), exactly
    where this cache ends. From 1.5 times the L3, it would find it.

#### Where do the caches end? `measure_cache_latency()`

Each read gives the place of the next one, at random in a window. The processor can neither guess it nor do several reads at the
same time, so the time of a read is the latency. It jumps when the window no longer fits in a cache.

- **Another order at each turn** (`write_chain()`), against the prefetchers that remember an order: see below.
- **The clock first:** each core works for 0.3 s before the first measure. Without that, the CIX P1 was still at 800 MHz in the
  smallest windows, and its L1 seemed three times slower.
- **One core, then all of them.** If each core has less of a cache when they all work, they share it. This matters: the CIX P1
  says that all its cores share one L2.
- **The end of a cache** (`find_latency_levels()`) is where about half of the reads miss it. The windows are 1, 1.5, 2, 3, 4... KB, so
  another size is rounded.
- **When:** in `uma-bench caches`, only where a size is unknown: always on the GPU, and on a type of cores if one of its caches has no
  declared size. If only the L3 has none, the declared L1 and L2 are kept. `--latency` does it everywhere, to compare. The bandwidths
  are saved before, so a driver that fails here does not lose them.
- **Check on the laptop**, as if nothing were declared (three rounds). L1 and L2 are right. The L3 is found too small when other
  programs use a part of it:

| | L1 | L2 | L3 | DRAM | Really |
|---|---|---|---|---|---|
| P-core | 48 KB, 1.1 ns | 2 MB, 3.5 ns, one per core | 16 MB, 16 ns | 128 ns | 48 KB, 2 MB, 24 MB |
| E-core | 32 KB, 0.8 ns | 2 MB, 4.5 ns, for 4 cores | 16 MB, 17 ns | 112 ns | 32 KB, 2 MB for 4 cores, 24 MB |
| LPE-core | 32 KB, 1.2 ns | 2 MB, 8.0 ns, for 2 cores | none | 156 ns | 32 KB, 2 MB for 2 cores |
| GPU | 128 KB, 82 ns | 4 MB, 138 ns | | 318 ns | not declared |

- **Other causes of a jump:** the translation of the addresses, when Linux gives no huge pages. If the bandwidth does not fall after
  the last level, the report does not count this level as a cache.
- **Do not read the latencies of a GPU as those of a program:** a single thread runs, and the clock may not be the highest.

##### Why the order changes at each turn: the prefetcher

A prefetcher loads data in a cache before the program asks for it. The program then waits less, and the sweep no longer measures
the cache, but the prefetcher. There are two kinds to avoid:

- **Those that look for a regular step** (the next line, one line out of four...). A random order is enough: there is no step to find.
- **Those that remember** (temporal prefetchers). They write down which miss followed which one. When the same address misses again,
  they load what came next the last time. A random order does not stop them if it comes back: they learn it in the first turn and
  replay it in the next ones. Arm has had one in its large cores since the Cortex-X1 and A78, which keeps its notes in the L2
  ([Triangel, 2024](https://arxiv.org/abs/2406.10627)).

**What it did.** The first version of the sweep went through the window in a random order, but the same one at each turn. This is all
that it gave on the CIX P1 (23 December 2026), in ns per read, one core alone or the GPU. P, M1, M2 and M3 are Cortex-A720 cores, E
is a Cortex-A520. In bold, the reads that take more than twice as long as in a larger window, up to four times larger:

| Window | P | M1 | M2 | M3 | E | GPU |
|---|---|---|---|---|---|---|
| 2 KB | 5.0 | 5.0 | 5.0 | 5.0 | 2.2 | 76.0 |
| 3 KB | 4.0 | 4.2 | 5.0 | 5.0 | 2.3 | 76.0 |
| 4 KB | 3.4 | 3.3 | 5.0 | 4.5 | 2.3 | 76.1 |
| 6 KB | 3.3 | 3.3 | 3.6 | 3.3 | 2.3 | 76.3 |
| 8 KB | 3.3 | 3.3 | 3.3 | 3.3 | 2.3 | 76.4 |
| 12 KB | 3.3 | 3.1 | 3.3 | 3.3 | 2.3 | 76.6 |
| 16 KB | 2.8 | 2.7 | 3.3 | 3.2 | 2.3 | 76.8 |
| 24 KB | 2.7 | 2.7 | 2.9 | 2.7 | 2.3 | 83.6 |
| 32 KB | 2.5 | 2.7 | 2.7 | 2.7 | 4.1 | 78.1 |
| 48 KB | 2.1 | 2.1 | 2.6 | 2.7 | 25.0 | 142 |
| 64 KB | 2.1 | 2.1 | 2.3 | 2.6 | 32.5 | 142 |
| 96 KB | 4.8 | 4.8 | 5.1 | 5.2 | 37.1 | 134 |
| 128 KB | 4.8 | 4.6 | 5.0 | 4.6 | 38.4 | 150 |
| 192 KB | 4.4 | 4.5 | 4.7 | 4.3 | 38.8 | 150 |
| 256 KB | 4.2 | 4.2 | 4.4 | 4.3 | 38.8 | 142 |
| 384 KB | 4.0 | 3.9 | 4.4 | 4.3 | 39.0 | 142 |
| 512 KB | 3.8 | 4.0 | 4.3 | 4.3 | 38.8 | 134 |
| 768 KB | **20.1** | **10.7** | **12.5** | **19.7** | 38.9 | 134 |
| 1 MB | **25.4** | 5.1 | 5.6 | **24.5** | 38.8 | 142 |
| 1.5 MB | 4.4 | 4.8 | 5.3 | 5.2 | 38.8 | 162 |
| 2 MB | 4.9 | 4.9 | 5.5 | 5.6 | 38.8 | 199 |
| 3 MB | 5.1 | 5.2 | 5.5 | 5.7 | 39.3 | 462 |
| 4 MB | 5.6 | 5.6 | 6.0 | 6.3 | 39.1 | 474 |
| 6 MB | 7.1 | 6.6 | 7.2 | 7.7 | 41.4 | 478 |
| 8 MB | 11.5 | 10.2 | 11.9 | 11.3 | 43.7 | 484 |
| 12 MB | 26.4 | 23.1 | 26.6 | 25.6 | 48.1 | 525 |
| 16 MB | 28.3 | 26.3 | 30.6 | 27.1 | 65.0 | 545 |
| 24 MB | 67.9 | 65.1 | 70.8 | 72.0 | 115 | 566 |
| 32 MB | 82.6 | 85.8 | 72.6 | 70.0 | 143 | 575 |
| 48 MB | 59.6 | 61.3 | 93.3 | **157** | 176 | 586 |
| 64 MB | 64.6 | 77.9 | 60.9 | 57.8 | 192 | 590 |
| 96 MB | 97.7 | 136 | 198 | 89.1 | 208 | 646 |
| 128 MB | 132 | 178 | 165 | 126 | 216 | 684 |

- **2 to 64 KB, the L1.** It should give the same time everywhere. The fall from 5.0 ns to 2.1 ns (P) or 2.6 ns (M3) is the clock, which rises from 800 MHz:
  the second error of this version.
- **96 to 512 KB, the L2** of the A720 cores, about 4 ns. The E-core has none that the sweep can see: it goes from its L1 to 39 ns.
- **768 KB and 1 MB:** the window no longer fits in the L2. The reads go to the L3, and take up to 25 ns. At 1 MB, the M1 and M2 cores
  already show the error of the next line.
- **1.5 to 6 MB: the error.** There is more data, but the A720 cores are back to 4 to 8 ns, as if it were in the L2. A cache cannot do
  that. The E-core stays at 39 ns, the time of the L3 for it.
- **From 12 MB on,** the end of the L3, then the DRAM. The times of the A720 cores go up and down there: do not use them.

The analysis took the bold values for the noise of another program, as a latency cannot fall when the window grows. It then missed
the end of the L2 on three of the four types of A720 cores (1.5 to 6 MB instead of about 512 KB), and the figure showed an L3 of
64 MB. That the A720 has this prefetcher is very likely, but no document that we found says so.

**What the sweep does now.** Each turn still reads every line once, so a cache has as much to hold, but in another order. What a
prefetcher learned in one turn is wrong in the next one. With five lines:

| | Turn 1 | Turn 2 | Turn 3 |
|---|---|---|---|
| Before | 0 3 1 4 2 | 0 3 1 4 2 | 0 3 1 4 2 |
| Now | 0 3 1 4 2 | 0 2 4 1 3 | 0 4 3 2 1 |

- **Eight orders, then the first one again.** A line of 64 bytes has room for eight addresses: the word *k* of each line gives the next
  line in the order *k*. Everything is written before the measure, so a read costs the same as before.
- **Two orders above 16 MB:** one turn is then longer than the measure.
- **The measure begins in the middle of a turn.** The first lines of an order may be, by chance, the last ones of the order before. Even
  a cache that is too small still holds them, and would seem larger.
- **The orders are the same in each run:** the random numbers always start from the same seed.
- **The GPU keeps a single order:** the two GPUs measured so far (Intel laptop, CIX P1) show no such fall.

**Checked on the CIX P1.** With the new sweep, the latency never falls when the window grows, on any type of core. The L1 takes 1.5 ns,
which is 4 cycles at 2.6 GHz:

| ns per read, one P-core | 2 KB | 64 KB | 512 KB | 1 MB | 1.5 MB | 4 MB | 12 MB | 16 MB | 24 MB | 128 MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Same order at each turn | 5.0 | 2.1 | 3.8 | 25.4 | 4.4 | 5.6 | 26.4 | 28.3 | 67.9 | 132 |
| Another order at each turn | 1.5 | 1.6 | 3.6 | 25.1 | 30.9 | 36.5 | 42.8 | 50.8 | 132 | 219 |

All the A720 cores now have the same caches: 64 KB of L1 and 512 KB of L2 each. The E-cores have 32 KB of L1, then the L3. This L3
seems to hold 16 MB, as only a few reads miss it there, but the published size is 12 MB
([Radxa](https://docs.radxa.com/en/orion/o6)). We do not know where the difference comes from.

| Option (`Latency_options`) | Default | Meaning |
|---|---|---|
| `everywhere` | No | Also on the cores whose caches are declared |
| `seconds` | 0.005 s | Length of each measure on the CPU, after one turn and a half of the window |
| `rounds` | 3 | How many times everything is measured. The fastest is kept: other programs only add time |
| `largest` | 128 MB | Largest window |

| Option (`Cache_options`) | Default | Meaning |
|---|---|---|
| `placements` | All the cores of each type, then one core of the first type | Cores to test, one placement at a time |
| `seconds` | 0.06 s | Length of each measure. The warm-up, 0.3 s, is done once per device |
| `rounds` | 3 | How many times everything is measured. The median is kept |

#### Does the kind of GPU memory matter? `measure_gpu_memories()`

A Vulkan driver has several kinds of memory, also when they are all in the same DRAM. The flags say who can use it, and how. All the
other benchmarks use a single one: `DEVICE_LOCAL`, `HOST_VISIBLE` and `HOST_COHERENT`, without `HOST_CACHED` if possible. This one
runs the same measures on each kind: the bandwidth alone and with the CPU, the caches of the GPU, and its latency.

- **One kind for each set of flags,** with those that only one vendor has: `DEVICE_COHERENT_AMD` and `DEVICE_UNCACHED_AMD` (memory
  that the GPU does not cache, like the fine-grained memory of HIP), and `RDMA_CAPABLE_NV`. Their extension is enabled only for
  them. Protected memory, and memory that is only for images (`LAZILY_ALLOCATED`), are left out.
- **The same size everywhere,** set by the smallest heap: a larger memory could seem faster or slower.
- **The kinds take turns** at each round, and another one begins each time. A chip that heats up slows them all down.
- **All the rounds are saved,** to compare a difference with the noise. The CPU alone is measured each time too. It does not use
  the memory of the GPU, so its bandwidth must not change: if it does, the machine was not quiet.
- **What it does not measure:** the CPU never reads or writes the memory of the GPU. That is where `HOST_CACHED` should help.
- **Memory that the GPU compresses:** on Intel GPUs from Xe2 on (Core Ultra 7 256V), Mesa compresses the kind that is only
  `DEVICE_LOCAL` (`anv_xe_physical_device_init_memory_types()` in its source). Our data compresses, although no two values are
  alike: 156 GB/s of reads, for a peak of 136.5 GB/s. It is the bandwidth of the program, not the one of the DRAM. The latency is
  longer: 804 ns and not 568. The usual memory, which all the other benchmarks use, is not compressed.

On the laptop (Core Ultra 7 165H, 23 December 2026, 3 rounds, with 5 GB/s of traffic from other programs):

| | `DEVICE_LOCAL` | + `HOST_VISIBLE`, `HOST_COHERENT` | + `HOST_CACHED` |
|---|---|---|---|
| GPU reads alone | 72.4 GB/s | 72.2 GB/s | 67.7 GB/s |
| GPU writes alone | 63.5 GB/s | 64.6 GB/s | 36.9 GB/s |
| GPU copies alone | 63.1 GB/s | 63.2 GB/s | 60.2 GB/s |
| GPU reads while the CPU writes: GPU, CPU | 12.2, 36.9 GB/s | 12.0, 36.9 GB/s | 28.7, 21.9 GB/s |
| GPU latency in 128 MB | 326 ns | 321 ns | 399 ns |

On the Ryzen AI 9 HX 370 (24 December 2026, 3 rounds, 8 kinds), the memory that the GPU does not cache skips the L2. Reads in 16 KB
do not change: the first cache still keeps them. In the DRAM, all the kinds have the same bandwidth:

| `DEVICE_LOCAL`, `HOST_VISIBLE`, `HOST_COHERENT` | Usual | + `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD` |
|---|---|---|
| GPU reads in 16 KB | 5190 GB/s | 5190 GB/s |
| GPU reads in 1 MB | 1773 GB/s | 98 GB/s |
| GPU writes in 1 MB | 695 GB/s | 92 GB/s |
| GPU latency in 1 MB | 102 ns | 411 ns |
| GPU reads in 128 MB | 97 GB/s | 96 GB/s |

#### The same kernels with CUDA, HIP and SYCL

- **Why:** Vulkan is not what programs use to compute on these GPUs. Is a difference between two machines a difference of the
  hardware, or of the driver? With `--api cuda`, `hip` or `sycl`, the same benchmarks run with the API of the vendor.
- **The same work:** the kernels of `src/gpu_kernels.hpp` are the shaders, written once for the three languages: same loops,
  accesses of 16 bytes, groups of 64 threads, same values. Only the compiler and the driver change. `verify()` checks them too.
- **Modules:** each API is a library of its own, `libuma_bench_cuda.so` for example, which its own compiler builds. The program
  opens it only when it is asked for: it needs neither CUDA, nor ROCm, nor oneAPI otherwise. Where it runs, the API must be there.
- **Results apart:** in `results/<machine>/cuda`, with the same files. The column `vulkan` of `memory_types.csv` and
  `neighbours_gpu_memories.csv` gives the flags that say the same in Vulkan. `scripts/apis.py` uses it to draw them side by side.

What does the same as each kind of Vulkan memory. On an integrated GPU, all of them are `DEVICE_LOCAL` too:

| Vulkan flags | CUDA | HIP, on AMD | SYCL, on Intel |
|---|---|---|---|
| `DEVICE_LOCAL` | `cudaMalloc` | `hipMalloc` | `malloc_device` |
| `HOST_VISIBLE`, `HOST_COHERENT` | `cudaHostAlloc(WriteCombined)` | None: the flag exists but does nothing | `zeMemAllocHost(BIAS_WRITE_COMBINED)` |
| + `HOST_CACHED` | `cudaHostAlloc` | `hipHostMalloc(NonCoherent)`, `hipMallocManaged` + `SetCoarseGrain` | `malloc_host` |
| + `HOST_CACHED` and `DEVICE_LOCAL` | `cudaMallocManaged` | | `malloc_shared` |
| `DEVICE_LOCAL`, `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD` | None | `hipExtMallocWithFlags(Finegrained)`, `(Uncached)` | `zeMemAllocDevice(BIAS_UNCACHED)` |
| `HOST_VISIBLE`, `HOST_COHERENT`, and the two of AMD | None | `hipHostMalloc(Coherent)`, `(Uncached)`, `hipMallocManaged` (these three are `HOST_CACHED` too) | `zeMemAllocHost(BIAS_UNCACHED)` |
| `DEVICE_LOCAL`, `RDMA_CAPABLE_NV` | `cuMemCreate(gpuDirectRDMACapable)` | None | None |

- **The flags are what the documentation says, not a measure.** For HIP, it is the table of
  [AMD](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/coherence_control.html):
  coarse-grained memory is cached by the GPU, and fine-grained memory is seen by both sides while a kernel runs. The library
  cannot tell if a driver ignores a flag: the measures can.
- **On a Jetson,** the GPU caches `cudaMalloc` and `cudaMallocManaged` but not `cudaHostAlloc`
  ([NVIDIA](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)). The CPU must not touch managed memory while a kernel
  runs there: it is not tried for the messages.
- **What has no equivalent:** the memory of a graphics card that the CPU writes directly (`DEVICE_LOCAL` and `HOST_VISIBLE`, its
  *BAR*). `cudaMallocManaged` is not the same: its pages move to the side that uses them.
- **The compilers change the reads.** We looked at the code that they give for the GPU:
  - On AMD, the compiler of HIP sees that the latency kernel has a single thread, and reads through the scalar cache. The shader
    goes through the vector cache, like all the other kernels. An empty instruction (`KEEP_VECTOR`) makes HIP do the same.
  - On Intel, the compiler of SYCL forgets that a read must skip the caches when the memory is an argument of the kernel, or when
    the kernel has two such reads. The GPU then never saw the messages in `malloc_host`. The kernel gets the address as a number,
    and has a single read.
- **The clock of the Intel GPUs starts again from 0** every 224 s: SYCL gives the times of the kernels on 32 bits of a clock at
  19.2 MHz. The module takes care of it. With Vulkan, the library already did.
- **HIP has not run on an AMD GPU yet.** It is compiled for the HX 370 and the BC-250, and the same source passes the tests on the
  NVIDIA GPU of the laptop, but without the kinds of memory that only AMD has.

**CUDA and Vulkan on the same GPU** (RTX 500 Ada of the laptop, 24 December 2026, one round). It is a graphics card: its own
memory is not the one of the CPU. The kernels are worth the same, 1 to 2% apart in its memory. The difference is in the L2: CUDA
does not use it for the memory of the CPU, and Vulkan does:

| | `DEVICE_LOCAL`: Vulkan | `cudaMalloc` | `HOST_VISIBLE`, `HOST_COHERENT`, `HOST_CACHED`: Vulkan | `cudaHostAlloc` |
|---|---|---|---|---|
| Reads in 1 MB | 1368 GB/s | 1089 GB/s | 1894 GB/s | 14 GB/s |
| Latency in 1 MB | 104 ns | 103 ns | 155 ns | 938 ns |
| Reads, writes in the memory | 124, 123 GB/s | 122, 121 GB/s | 13, 13 GB/s | 13, 13 GB/s |
| Latency in 128 MB | 241 ns | 241 ns | 1098 ns | 959 ns |
| Message between the CPU and the GPU | The CPU cannot use it | The CPU cannot use it | No answer | 1089 ns |

### 2.7 What does a write really cost?

**In short:** every "write" of B3, of the caches and of the figures is an ordinary store, and its bandwidth is what the
*program* writes. The CPU often has to read the line before it writes it, so the DRAM can move up to twice as much. B1 measures
this; the other benchmarks do not correct it.

#### Why a write can cause a read

The caches of these CPUs are *write-back*: a store changes the line in the cache, and the DRAM only gets it later. When the line
is not in the cache yet:

1. The core asks for the line, with the right to change it (*read for ownership*).
2. The whole line comes from the DRAM: 64 bytes on most CPUs. This is the hidden read.
3. The store changes the line in the cache.
4. Later, the line has to leave the cache to make room, and it is written in the DRAM.

One byte written by the program then costs two bytes of DRAM traffic: one read and one written. The read looks useless when the
program is about to replace the whole line, but one store writes at most 32 bytes here, and the core does not know that the rest
will follow.

| How the write is done | DRAM reads, per byte written | DRAM writes | Where we see it |
|---|---|---|---|
| Write-back, the line is read first (*write-allocate*) | 1 | 1 | E-cores and LPE-cores |
| Write-back, the core guesses that the whole line will be replaced and skips the read | Between 0 and 1 | 1 | P-cores, for two lines out of three |
| Non-temporal store: goes around the caches | 0 | 1 | `WRITE_NT` and `COPY_NT` |
| Write-through: each store also goes to the next level at once | Depends on the cache | 1 | Not in the L1 of these CPUs |

**How we know that the L1 is not write-through:** each store would also go to the L2, so writing in the L1 could not be faster
than what the L2 accepts. But the P-cores write 1269 GB/s in the L1 and 403 in the L2, and the E-cores 674 and 92 (§2.6). Even
if the L2 really moves twice the second number, because of the hidden read, it is far below the first.

**Why some cores skip the read:** this is known on other chips. Arm describes a *write streaming mode* in the manuals of its
cores, and recent Intel server chips can ask for the right to change a line without its data when the memory is busy
(*SpecI2M*). We have not checked that the P-cores of the laptop do the same. We only see the result in the counters.

#### What B1 measures on the laptop

GB/s, with all the cores of each type. The traffic of the DRAM comes from its counters, without the traffic of the idle machine:

| | Write | Program writes | DRAM reads | DRAM writes | DRAM total | Lines read first |
|---|---|---|---|---|---|---|
| 6 P-cores | ordinary | 44 | 15 | 43 | 59 | 35% |
| | non-temporal | 70 | 0 | 70 | 70 | none |
| 8 E-cores | ordinary | 29 | 29 | 29 | 57 | 99% |
| | non-temporal | 71 | 0 | 71 | 71 | none |
| 2 LPE-cores | ordinary | 17 | 17 | 17 | 33 | 101% |
| | non-temporal | 28 | 0 | 28 | 28 | none |
| GPU | ordinary | 71 | 0 | 71 | 71 | none |

101% means all of them: the counters are only right within 1.5%. The values are rounded, so the sums may differ by 1.

- **The E-cores are not slow at writing, they do twice the work.** They write 29 GB/s but move 57. Without the hidden read, they
  write 71 GB/s: 2.4 times as much, and the same as the GPU. The factor is 1.6 on the P-cores and 1.7 on the LPE-cores.
- **The GPU never reads first.** It replaces whole lines and the counters see no read. Its write bandwidth is its real traffic.
- **Copies have the same problem, in the half that is written.** The E-cores read 99% of these lines first: they copy at 35 GB/s
  and the DRAM moves 52. The P-cores read only 1% of them, so they skip the read more often in a copy than in a write.
- **A non-temporal write is not simply better.** The data end up in the DRAM and not in the cache. A program that reads them again
  soon has to fetch them from the DRAM. This is why the ordinary write stays the reference: it is what most code does.

#### How to read the other results

**B3, CPU and GPU together (§2.5).** The real traffic is between the sum of the table (no line read first) and that sum plus
the writes of the cores (every line read first). B3 does not save the counters, so we do not know where in between:

| All the cores | GPU | Sum in the table | What the DRAM moved |
|---|---|---|---|
| Read | Read | 80 | 80 |
| Read | Write | 70 | 70: the GPU does not read first |
| Write | Write | 41 | From 41 to 62 |
| Write | Read | 53 | From 53 to 89.6. With every line read first it would be 91, more than the peak |

- **Do not say that the DRAM is half used when both write.** 41 GB/s is 46% of the peak, but the traffic may reach 69% of it.
- **Do not compare the writes of the CPU and of the GPU as if they were traffic.** 39 GB/s by the cores may load the DRAM as much
  as 78 GB/s by the GPU.
- **"The side that writes wins" may partly come from this.** The writes of the cores can take up to twice the bandwidth that the
  table shows, which leaves less for the reads of the GPU. This is a possible explanation, not a result: check it with
  `WRITE_NT`.

**The caches (§2.6).** The same thing happens between two levels. To write in a window that fits in the L2 but not in the L1,
each line first comes up from the L2, then goes back down. So 403 GB/s written by the P-cores in the L2 may be about 800 GB/s
between the L1 and the L2. No counter confirms it here, and non-temporal stores cannot help since they go around the caches. The
numbers of the L1 do not have this problem: the lines are already there.

**The architecture figure.** In (a), the write arrow gives what the program writes. The hidden read goes the other way on the
same link and is not drawn. In (b), the CPU part of a bar is too short, as traffic, when the cores write or copy. The caption
reminds it for the DRAM.

#### On the other machines

They have no DRAM counter that we can read, so the hidden read cannot be measured. We can only compare the bandwidth with what
it would mean if every line was read first. All the cores, alone, in GB/s:

| | Read | Write | DRAM traffic if every line is read first | Peak | What it says |
|---|---|---|---|---|---|
| CIX P1 | 41 | 59 | 119 | 102.4 | **Impossible, so some reads are skipped.** At most 72% of the lines are read first |
| Jetson AGX Orin | 66 | 96 | 192 | Not declared | Reads probably skipped: it would move three times more in writes than in reads |
| Apple M1 Ultra | 203 | 212 | 425 | Not declared | Reads probably skipped, for the same reason: twice more |
| AMD Ryzen AI 9 HX 370 | 96 | 37 | 74 | 120 | Lines probably read first, but a slow write can have other causes |

Only the first line is a proof. The peak comes from the memory modules, as the firmware describes them (`dram_peak()`, §3.6).

#### What to do in an experiment

| You want | Use |
|---|---|
| What ordinary code gets | `WRITE`, and say that it is the bandwidth of the program |
| A write whose DRAM traffic is known, on x86 | `WRITE_NT` |
| To know if the hidden read explains a result | Both, and compare. If the GPU loses less with `WRITE_NT` for the same bytes written, the read was a part of the cause |
| A write whose DRAM traffic is known, on Arm | The GPU. On the CPU, `WRITE_NT` is only a hint: without counters, nothing proves that the read was skipped |
| The real traffic, on the laptop | The counters, around the run: |

```cpp
#include <cstdio>

#include <uma_bench/counters.hpp>
#include <uma_bench/cpu_load.hpp>
#include <uma_bench/topology.hpp>

using namespace uma_bench;

int main()
{
    const Topology topology = Topology::detect();
    Cpu_load cpu(topology.place(Placement::parse("E:0")), 256 << 20); // all the E-cores, 256 MB each
    const Counters counters;
    for (const Cpu_op op : { Cpu_op::WRITE, Cpu_op::WRITE_NT })
    {
        cpu.run_for(op, 0.3); // warm-up, see B2
        const Sample before = counters.read();
        const Run run = cpu.run_for(op, 1.);
        const Sample d = counters.read() - before;
        if (!d.dram_read || !d.dram_write) return 1; // no counter on this machine
        std::printf("%-8s: the program writes %.1f GB/s, the DRAM reads %.1f and writes %.1f\n", to_string(op),
                    run.bytes_per_second() * 1e-9, *d.dram_read / d.time * 1e-9, *d.dram_write / d.time * 1e-9);
    }
}
```

The counters see the whole machine. For a precise number, also measure the idle traffic and subtract it, as B1 does.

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
| `LPE:0` | Both LPE-cores (0: as many as possible) | Cores outside the L3 |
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
| `set_window(bytes, laps)`, `window()` | A pass goes *laps* times over the first *bytes* bytes of each thread | Load a cache and not the DRAM. One lap in the L1 is shorter than reading the clock |
| `bytes_per_thread()`, `threads()` | Real size and number of threads | Compute the total memory (the size is rounded up to 4 KiB) |
| `Cpu_load::instruction_set()` | Kernels in use: `avx2`, `sse2` or `neon` | Save it with the results: two machines may not run the same code |

**Which kernel?** The traffic is for each byte that the kernel touches; a copy of *n* bytes touches 2*n*.

| `Cpu_op` | DRAM reads | DRAM writes | Why choose it |
|---|---|---|---|
| `READ` | 1 | 0 | The simplest load, with no doubt about its traffic |
| `WRITE` | Up to 1 | 1 | What ordinary code does. Its reads depend on the core and on the load (§2.7) |
| `WRITE_NT` | 0 | 1 | Writes only, when the traffic must be known |
| `COPY` | Up to 1 | 0.5 | What `memcpy` and many pipeline stages look like. Same doubt as `WRITE` |
| `COPY_NT` | 0.5 | 0.5 | As many reads as writes, when the traffic must be known |
| `COMPUTE` | 0 | 0 | **The control.** If it slows the other side down too, the cause is not the memory but the clocks or the power |

`NT` means non-temporal: the write goes around the caches. On Arm it is only a hint, which the CPU may ignore. §2.7 compares
both kinds of writes.

### 3.3 Loading the GPU: `gpu.hpp`

| Function | What it does | Why use it |
|---|---|---|
| `list_gpus(api)`, `gpu_api_problem(api)` | Describes each GPU that Vulkan sees, or CUDA, HIP or SYCL. If there is none, says what is missing | Find the integrated one (`integrated`), its driver and its memory types. `Gpu` then uses the same API |
| `Gpu(info, options)` | Opens a GPU and allocates its memory | The GPU counterpart of `Cpu_load` |
| `run(op, passes)`, `run_for(op, seconds)` | Same as for the CPU | Same reasons. Kernels are queued in advance, so the load has no gaps, and the GPU's own clock times them |
| `verify()` | Runs the kernels and checks what they wrote | Do it once per machine: a driver bug could give a fast but wrong kernel. Returns `false` if the CPU cannot see that memory |
| `set_compute_iterations(n)`, `compute_iterations()` | Set or read the length of a `COMPUTE` pass | Same as for the CPU |
| `set_window(window, laps)`, `window()` | `READ` and `WRITE` go around the first *window* bytes, the same for all the threads | Load a cache of the GPU and not the DRAM |
| `info()`, `bytes()`, `all_bytes()`, `memory_type()` | What was really opened and allocated | The driver may limit the size you asked for: save the real one |

The kernels are `READ`, `WRITE`, `COPY` and `COMPUTE`. A GPU writes whole lines without reading them, so there is no `NT`
version, and the traffic of `WRITE` is known.

| Option (`Gpu_options`) | Default | Change it to |
|---|---|---|
| `groups` | 1024 groups of 64 threads | **Make the GPU ask for less bandwidth.** Fewer groups move the same bytes with fewer threads at once |
| `bytes` | 256 MB | Change the duration of a pass, thus how finely you can observe the load |
| `parts` | 4, so 1 GB in all | The passes take turns on this many memories of `bytes`. With 1, a large system cache (96 MB on an M1 Ultra) may serve a part of the load, which then is not only DRAM |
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
both. Use it to compare a run with the counters, or to know one side's traffic, since the counters only give the sum. For
`WRITE` and `COPY` it assumes that every line is read first, so it gives the most that the DRAM can move (§2.7).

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
| `dram_peak()` | Theoretical bandwidth, from the memory modules: 89.6 GB/s on the laptop | Express results as a part of the peak, and spot impossible ones. No value if the firmware does not describe the modules: the figures then use the published one, if it is in `PEAKS` in `scripts/report.py` (448 GB/s for the BC-250) |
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
| `./run.sh` | Builds if needed, then B0 to B3, on every kind of GPU memory | 10 to 12 min, about 4 more on AMD (8 kinds) |
| `build/uma-bench inventory` | `save_inventory()`, `verify()`, then B0, with the GPU too | 5 to 10 s |
| `build/uma-bench counters` | `measure_background()`, then B1 | 1 min |
| `build/uma-bench settle` | `measure_background()`, then B2 | 3 min |
| `build/uma-bench bandwidth` | `measure_background()`, then B3 | 1 min |
| `build/uma-bench caches` | `measure_background()`, then the caches of B3 | 2 min |
| `build/uma-bench memory` | `measure_background()`, then `measure_gpu_memories()` | 1 min for each kind of memory |
| `scripts/memories.py results/<machine>` | The kinds of memory side by side: `memories.svg` and `memories.md`. `--pdf` for a paper | |
| `scripts/apis.py results/<machine>` | Vulkan and the API of the vendor side by side, after both `memory` runs: `apis.svg` and `apis.md`. `--pdf` for a paper | |
| `scripts/report.py results/<machine>` | Tables in `report.md`, and figures in SVG. `--pdf`: also in PDF, for LaTeX | |
| `scripts/snapshot.py results/<machine>` | `NAME_architecture.svg`, where `NAME` is a short name such as `M1u` or `AI370`: (a) caches and memory with the bandwidth of each level, (b) how the CPU and the GPU share the DRAM. The caption is in the `.txt` file. If the latencies of all the cores were measured (`uma-bench caches --latency`), `NAME_latency.svg` too: the same machine, with the latencies only (`--latency`: this one alone). `--pdf`: also in PDF, for LaTeX | |
| `sudo scripts/clocks.sh lock`, then `restore` | Fixes the clocks, then puts them back | |

`uma-bench` also takes `--api cuda|hip|sycl`, `--out DIR`, `--gpu NAME`, `--no-gpu`, `--drift S` and `--quick`. Without `--out`,
a new run replaces the previous results of the machine, those of the same API only.

---

## 6. What the library cannot do yet

- **Measure memory latency.** `measure_neighbours()` times the exchange between two CPUs, not an access to the DRAM. This is
  B4 and B5.
- **Give the DRAM traffic of the writes in B3.** `measure_bandwidth()` only uses the ordinary write and does not save the
  counters. Only B1 has the non-temporal write and the real traffic (§2.7).
- **Load at a chosen rate.** A load goes as fast as it can. The only controls are the number of CPU threads and the number of
  GPU groups. B6 needs a rate that can be set.
- **Split the counted traffic** between the CPU and the GPU. Each side's traffic must be computed with `expected_traffic()`.
- **Count DRAM traffic outside Intel laptop and desktop chips.** The clock of the GPU is also read on Intel only.
- **Promise much on Arm.** B0 and B2 have run on one machine, a Jetson AGX Orin. B1 has no counter to check there.
