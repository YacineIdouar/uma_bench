#!/usr/bin/env python3
"""Turns the results of uma-bench into tables and figures.

usage: report.py results/<machine> [--pdf]

Writes report.md, and SVG figures if matplotlib is there, in the same folder. With --pdf, each figure is also written as a
PDF, for LaTeX. Benchmarks that were not run are left out.
"""
import csv
import json
import math
import pathlib
import statistics
import sys

# The colours of the papers: blue for the CPU, green for the GPU, grey for the memory
SURFACE, INK, MUTED, RULE, GRID = "#ffffff", "#1a1a1a", "#6e6e6e", "#6e6e6e", "#dedede"
CPU, GPU = "#0071c5", "#76b900"
GPU_LINE = "#578a00"  # the same green, darker: thin lines on white
# a time, from short to long: always darker, also in black and white; neither the blue of the CPU nor the green of the GPU
HEAT = ["#fff8dc", "#fee6a0", "#fdc967", "#fb9f3f", "#ee6c2b", "#cf3a26", "#9c1a2e", "#5e0f2e"]
KINDS = {"all": "all the cores"}  # the others: P-cores, E-cores, LPE-cores...
# published sizes: used instead of the estimate
SYSTEM_CACHES = {"M1 Ultra": 96 * 2**20, "Ultra 7 256V": 8 * 2**20, "AGX Orin": 4 * 2**20}
GPU_IN_L3 = ("CIX P1",)  # the GPU uses the L3 of the CPU. Nothing declares it: deduced from the measures, see FUNCTIONS.md
PEAKS = {"BC-250": 448e9}  # bytes per second. Published too, for the memories whose speed the firmware does not declare
OWN_CACHE = 2.5  # times. A system cache is little faster than the DRAM: after a larger fall, it was a cache of the device itself


def rows(folder, name):
    path = folder / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def dram_peak(machine):
    """In bytes per second, and True if it comes from PEAKS. None if nothing gives it."""
    declared = machine["dram_peak_bytes_per_s"]
    published = next((peak for name, peak in PEAKS.items() if name in machine["cpu_model"]), None)
    return declared or published, bool(published and not declared)


def number(text):
    try:
        return float(text)
    except ValueError:
        return text if text else None


def gb(count):
    return f"{count / 1e9:.2f}".replace("-0.00", "0.00")


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in line) + " |" for line in lines] + [""]


def background(folder, name):
    path = folder / f"{name}_settings.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    if "background_bytes_per_s" not in settings:
        return []
    usual, high = (float(settings[k]) / 1e9 for k in ("background_bytes_per_s", "background_high_bytes_per_s"))
    note = " **Noisy: to be measured again on a quiet machine.**" if high > 3 or high - usual > 2 else ""
    return [f"Traffic of the other programs just before: {usual:.1f} GB/s, bursts at {high:.1f} GB/s.{note}", ""]


def grouped(items, key):
    groups = {}
    for i in items:
        groups.setdefault(i[key], []).append(i)
    return groups


def fall(step):  # of the bandwidth, in times, for a line of cache_possible.csv
    return max(step[f"{op}_bytes_per_s"] / step[f"dram_{op}_bytes_per_s"] for op in ("read", "write"))


def l3_of_gpu(folder, before, l3):
    """The L3 of the CPU as one more level of the GPU, measured like the others: in a window between 'before', the size of the
    last cache of the GPU, and 'l3'. "ns" is the latency in HOST_CACHED memory, if 'uma-bench memory' has run: in the usual
    memory, the latency does not show this cache."""
    def middle(windows):
        return min(windows, key=lambda w: abs(math.log(w * w / (before * l3))))

    points = {r["window_bytes"]: r for r in rows(folder, "cache_curves.csv") if r["device"] == "gpu"}
    window = middle(points)
    cached = next((t["memory"] for t in rows(folder, "memory_types.csv") if "HOST_CACHED" in t["flags"]), None)
    times = {}
    for r in rows(folder, "memory_latency.csv"):
        if r["memory"] == cached:
            times.setdefault(r["window_bytes"], []).append(r["ns"])
    return {**points[window], "level": "L3", "size": "latency", "bytes": l3, "threads": 0, "shared": True,
            "ns": statistics.median(times[middle(times)]) if times else None}


def cache_results(folder, machine):
    """The lines of cache_levels.csv and of cache_possible.csv, and the system cache (SLC) as one more level, or None.

    uma-bench numbers the levels that nothing declares in the order of the curve. Here, some of them get their real place:
    - found in the bandwidth, the last one of a CPU that has an L3 is this L3, and a large fall in cache_possible.csv is the
      last cache of the device;
    - found in the latency, the last one of a GPU, or one more than a CPU has, may be a system cache if the bandwidth hardly
      falls after it. If it does not fall at all, it is no cache: the latency also grows with the translation of addresses.
      And a single type of cores is not enough: a system cache is behind all of them;
    - found in the latency, the last one of cores for which the firmware lists no L3 is the L3 of the others if it is as
      large (the E-cores of the CIX P1, which have no L2);
    - found in the latency of a GPU, a level with the bandwidth of the next one and almost its latency is a part of it;
    - found in the bandwidth only, after the caches that the latency found on the same cores, a step is no cache: the
      latency goes as far, and would show it too (the ~48 MB of the E-cores of the CIX P1).
    What remains there may be a system cache, unless it is as large as the L3 of the CPU: this is then the same cache, or no
    cache at all, but nothing shows two of them (GPU_IN_L3: the same one, so a level of the GPU too). There is only one
    system cache in a machine: if the sizes do not agree, the clearest fall is kept. If its size is published
    (SYSTEM_CACHES), it is this one, and only a step near this size can be its end: without such a step, it was not
    measured, and has no "device". Each line of cache_possible.csv gets a "verdict".
    """
    levels, steps = grouped(rows(folder, "cache_levels.csv"), "device"), rows(folder, "cache_possible.csv")
    kinds = {k["name"]: set(k["cpus"]) for k in machine["core_kinds"]}

    def as_level(step, name):
        kind, count = step["device"].split()[-1].split(":") if step["device"] != "gpu" else ("", 0)
        cpus = kinds.get(kind) or set().union(*kinds.values())
        threads = int(count) or (len([c for c in machine["cores"] if cpus & set(c)]) if kind else 0)
        window = step["bytes"] / max(1, threads)
        return {**step, "level": name, "size": "found", "threads": threads, "window_bytes": window, "whole": step["bytes"],
                "bytes": window}

    ns = {(c["device"], c["bytes"]): c["ns"] for c in rows(folder, "cache_latency_levels.csv")}
    mine = levels.get("gpu", [])
    for level, after in list(zip(mine, mine[1:])):
        same = all(level[f"{op}_bytes_per_s"] < 1.1 * after[f"{op}_bytes_per_s"] for op in ("read", "write"))
        times = [ns.get(("gpu", c["bytes"])) if c["size"] == "latency" else None for c in (level, after)]
        if same and all(times) and times[1] < 1.5 * times[0]:
            mine.remove(level)
    for i, level in enumerate(mine):
        level["level"] = f"L{i + 1}"
    for device, mine in levels.items():
        cpus = kinds.get(device.split()[-1].split(":")[0], set())
        if mine[-1]["size"] == "latency":
            dram = [c for c in rows(folder, "cache_curves.csv") if c["device"] == device][-1]
            has = 1 if device == "gpu" else 3 if any(cpus & set(c["cpus"]) for c in machine["l3"]) else 2
            step = {**mine[-1], **{f"dram_{op}_bytes_per_s": dram[f"{op}_bytes_per_s"] for op in ("read", "write")}}
            later = any(s["device"] == device for s in steps)  # one more step after it: this one is a cache of the device
            if len(mine) > has and fall(step) <= OWN_CACHE and not later:
                mine.pop()
                if fall(step) > 1.05:
                    steps.append(step)
        if mine[-1]["size"] == "found" and any(cpus & set(c["cpus"]) for c in machine["l3"]):
            mine[-1]["level"] = "L3"
    last = {d: mine[-1] for d, mine in levels.items() if d != "gpu" and mine and mine[-1]["size"] == "latency"}
    with_l3 = {d for d in last if any(kinds.get(d.split()[-1].split(":")[0], set()) & set(c["cpus"]) for c in machine["l3"])}
    for device in last.keys() - with_l3:
        if any(last[d]["level"] == "L3" and 0.5 <= last[device]["bytes"] / last[d]["bytes"] <= 2 for d in with_l3):
            last[device]["level"] = "L3"
    for step in steps:
        if fall(step) > OWN_CACHE:
            mine = levels.setdefault(step["device"], [])
            mine.append(as_level(step, f"L{len(mine) + 1}"))
            step["verdict"] = f"its own last cache, called {mine[-1]['level']} above"
    for step in steps:
        alike = [s for s in steps if s["device"].split(":")[0] != step["device"].split(":")[0] and
                 0.5 <= s["bytes"] / step["bytes"] <= 2]
        if step.get("size") == "latency" and step["device"] != "gpu" and not alike and "verdict" not in step:
            step["verdict"] = "not kept: only this type of cores sees it"
    for step in steps:
        mine = levels.get(step["device"], [])
        if step["device"] != "gpu" and "size" not in step and "verdict" not in step and mine and \
                all(c["size"] == "latency" for c in mine):
            step["verdict"] = "not a cache: the latency shows none of this size"
    size = next((size for name, size in SYSTEM_CACHES.items() if name in machine["cpu_model"]), None)
    for step in steps:
        if size and "verdict" not in step and not 0.5 <= step["bytes"] / size <= 2:
            step["verdict"] = f"not the system cache: it has {size_text(size)} in the specifications"
    l3 = max((c["bytes"] for d, mine in levels.items() for c in mine if d != "gpu" and c["level"] == "L3"), default=0)
    for step in steps:
        if not size and l3 and "verdict" not in step and 0.5 <= step["bytes"] / l3 <= 2:
            step["verdict"] = "not a second cache: it is as large as the L3 of the CPU"
            if step["device"] == "gpu" and any(name in machine["cpu_model"] for name in GPU_IN_L3):
                step["verdict"] = "the L3 of the CPU, which the GPU uses too"
                levels["gpu"].append(l3_of_gpu(folder, levels["gpu"][-1]["bytes"], l3))
    others = [s for s in steps if "verdict" not in s]
    best = max(others, key=fall, default=None)
    for step in others:
        same = 0.5 <= step["bytes"] / best["bytes"] <= 2
        step["verdict"] = "**system cache (SLC)**" if same else "not kept: another size than the clearest one"
    system = best and as_level(best, "SLC")
    if size:
        system = {**(system or {"device": None, "level": "SLC", "threads": 0}), "size": "published", "whole": size}
        system["window_bytes"] = size / max(1, system["threads"])
        for step in steps:
            step["verdict"] = step["verdict"].replace("(SLC)**", f"(SLC)**, {size_text(size)} in the specifications")
    return [level for mine in levels.values() for level in mine], steps, system


def pyplot():
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib import font_manager

    known = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": next(f for f in ("Libertinus Serif", "STIXGeneral") if f in known),  # the second is in matplotlib
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.edgecolor": RULE, "axes.labelcolor": INK, "xtick.color": RULE, "ytick.color": RULE,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.solid_capstyle": "round", "axes.labelpad": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "ytick.alignment": "center",
        "pdf.fonttype": 42})  # publishers often refuse the default Type 3 fonts
    return plt


def sharers(folder, machine):
    """How many cores share a cache that nothing declares: {"cpu P": {"L2": 1, "L3": 8}}. When all the cores work, each one
    has its part of a shared cache, but all of its own."""
    count = {}
    for level in rows(folder, "cache_latency_levels.csv"):
        if level["bytes"] and level["bytes_each_when_all_work"]:
            count.setdefault(level["device"], {})[level["level"]] = round(level["bytes"] / level["bytes_each_when_all_work"])
    return count


def device_name(device, only_kind=False):  # "cpu P:0" -> "P-cores", "cpu P:1" -> "1 P-core"
    if device == "gpu":
        return "GPU"
    kind, count = (device.split()[-1].split(":") + ["0"])[:2]
    name = "cores" if only_kind else KINDS.get(kind, f"{kind}-cores")
    return name if count == "0" else f"{count} {name[:-1] if count == '1' else name}"


def contrast(a, b):
    """Between two colors, from 1 (the same) to 21 (black on white), as the W3C defines it."""
    from matplotlib.colors import to_rgb

    def light(color):
        parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2] + 0.05

    return max(light(a), light(b)) / min(light(a), light(b))


def save(plt, fig, path):
    for end in (".svg", ".pdf") if "--pdf" in sys.argv else (".svg",):
        fig.savefig(path.with_suffix(end), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- figures
def neighbours_figure(plt, folder, pairs, machine, gpu):
    """The whole matrix. Each pair is measured once, so its two halves are the same. The threads of a core are next to each
    other. The GPU, if it was measured, comes last. It is much further: the colours then follow a log scale."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    from matplotlib.transforms import offset_copy
    from numpy.ma import masked_invalid

    kinds = machine["core_kinds"]
    groups = [[cpu for core in machine["cores"] for cpu in core if cpu in k["cpus"]] for k in kinds] + ([["GPU"]] if gpu else [])
    order = [cpu for g in groups for cpu in g]
    at, n = {c: i for i, c in enumerate(order)}, len(order)
    grid = [[float("nan")] * n for _ in order]
    times = [(int(p["cpu_a"]), int(p["cpu_b"]), p["ns"]) for p in pairs] + [(int(p["cpu"]), "GPU", p["ns"]) for p in gpu]
    for a, b, ns in times:
        grid[at[a]][at[b]] = grid[at[b]][at[a]] = ns
    low, top = min(ns for _, _, ns in times), max(ns for _, _, ns in times)
    side = min(5.6, 0.235 * n + 0.2)
    fig, ax = plt.subplots(figsize=(side, side))
    edges = [i - 0.5 for i in range(n + 1)]
    # shapes, and not an image; each one has an edge of its color: without it, many viewers show white lines between them
    image = ax.pcolormesh(edges, edges, masked_invalid(grid), cmap=LinearSegmentedColormap.from_list("heat", HEAT),
                          norm=LogNorm(low, top) if gpu else Normalize(0, top), edgecolors="face", linewidth=0.2)
    ax.set_aspect("equal")
    if n <= 32:
        for y, line in enumerate(grid):
            for x, ns in enumerate(line):
                if ns == ns:
                    ax.text(x, y, f"{ns:.0f}", ha="center", va="center", fontsize=min(6, 130 / n),
                            color=max((INK, SURFACE), key=lambda ink: contrast(ink, image.cmap(image.norm(ns)))))
    ticks = ["" if cpu == "GPU" else cpu for cpu in order]  # its name is under the bracket
    ax.set_xticks(range(n), ticks, fontsize=6)
    ax.set_yticks(range(n), ticks, fontsize=6)
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    names = [device_name(f"cpu {k['name']}:0", len(kinds) == 1) for k in kinds] + (["GPU"] if gpu else [])
    if any(0.058 * len(name) > side * 0.77 / n * len(g) for name, g in zip(names, groups)):  # too long for their brackets
        names = [name.replace("-cores", "") for name in names]
    below = offset_copy(ax.get_xaxis_transform(), fig, 0, -11, units="points")
    left = offset_copy(ax.get_yaxis_transform(), fig, -12, 0, units="points")
    start = 0
    for name, g in zip(names, groups):
        end = start + len(g)
        line, middle = [start - 0.35, end - 0.65], (start + end - 1) / 2
        ax.plot(line, [0, 0], color=INK, lw=0.6, transform=below, clip_on=False)
        ax.plot([0, 0], line, color=INK, lw=0.6, transform=left, clip_on=False)
        ax.annotate(name, (middle, 0), xycoords=below, xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                    fontsize=7.5)
        ax.annotate(name, (0, middle), xycoords=left, xytext=(-2, 0), textcoords="offset points", ha="right", va="center",
                    rotation=90, fontsize=7.5)
        if start:
            ax.plot([-0.5, n - 0.5], [start - 0.5] * 2, color=INK, lw=0.6)
            ax.plot([start - 0.5] * 2, [-0.5, n - 0.5], color=INK, lw=0.6)
        start = end
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    inch = 1 / (0.77 * side)  # in the unit of the axes
    bar = fig.colorbar(image, cax=ax.inset_axes([1 + 0.1 * inch, 0, 0.08 * inch, 1]))
    bar.outline.set_visible(False)
    bar.solids.set(edgecolor="face", linewidth=0.2, rasterized=False)
    bar.ax.set_title("ns", pad=4)
    if gpu:
        bar.ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        bar.ax.yaxis.set_minor_locator(NullLocator())
    save(plt, fig, folder / "neighbours.svg")


def curves_figure(plt, folder, curves):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    loads = grouped(curves, "load")  # "cpu P:0 copy": one column per device, one line per kernel
    devices, kernels = ([*dict.fromkeys(load.rsplit(" ", 1)[part] for load in loads)] for part in (0, 1))
    fig, axes = plt.subplots(len(kernels), len(devices), figsize=(min(7, 1.6 * len(devices) + 0.4), 1.05 * len(kernels) + 0.4),
                             sharex=True, sharey=True, squeeze=False)
    only_kind = len({d.split(":")[0] for d in devices} - {"gpu"}) == 1
    window = 0.3
    slice_s = 0.01
    top = max(p["slowdown"] for p in curves if p["start_s"] < window)
    for load, points in loads.items():
        device, kernel = load.rsplit(" ", 1)
        ax = axes[kernels.index(kernel)][devices.index(device)]
        near = [p for p in points if p["start_s"] < window]
        ax.plot([p["start_s"] * 1e3 for p in near], [p["slowdown"] for p in near], ".", ms=1.6, mew=0, color="#a8a8a8")
        slices = {}
        for p in near:
            slices.setdefault(int(p["start_s"] / slice_s), []).append(p["slowdown"])
        x = sorted(slices)
        ax.plot([(i + 0.5) * slice_s * 1e3 for i in x], [statistics.median(slices[i]) for i in x],
                color=GPU_LINE if device == "gpu" else CPU, lw=1.2)
    for ax, device in zip(axes[0], devices):
        ax.set_title(device_name(device, only_kind), pad=4)
        ax.set_yscale("log")
        ax.set_ylim(0.8, max(2.2, top * 1.08))
        ax.set_xlim(0, window * 1e3)
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.xaxis.set_major_locator(FixedLocator([0, 100, 200]))
    for line, kernel in zip(axes, kernels):
        line[0].set_ylabel(kernel)
    fig.supxlabel("time since the start (ms)", fontsize=8, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.7, h_pad=0.7)
    save(plt, fig, folder / "settle_curves.svg")


def drift_figure(plt, folder, drift):
    t = [d["time_s"] for d in drift]
    panels = [("GB/s", [("CPU", CPU, "cpu_bytes_per_s", 1e-9), ("GPU", GPU_LINE, "gpu_bytes_per_s", 1e-9)]),
              ("clock (GHz)", [("CPU", CPU, "cpu_mhz", 1e-3), ("GPU", GPU_LINE, "gpu_mhz", 1e-3)]),
              ("package (W)", [("", INK, "package_watts", 1)])]
    panels = [(label, [s for s in series if drift[0][s[2]] is not None]) for label, series in panels]
    panels = [p for p in panels if p[1]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.4, 0.85 * len(panels) + 0.3), sharex=True, squeeze=False)
    for ax, (label, series) in zip(axes[:, 0], panels):
        top = max(d[column] * scale for d in drift for _, _, column, scale in series)
        ends = sorted(drift[-1][column] * scale for _, _, column, scale in series)
        close = len(ends) > 1 and ends[1] - ends[0] < 0.2 * top  # then one name goes up and the other one down
        for name, color, column, scale in series:
            y = [d[column] * scale for d in drift]
            ax.plot(t, y, color=color, lw=1.2)
            shift = (4 if y[-1] == ends[1] else -4) if close else 0
            ax.annotate(name, (t[-1], y[-1]), xytext=(4, shift), textcoords="offset points", va="center",
                        fontsize=7.5)
        ax.set_ylim(0, top * 1.12)
        ax.set_xlim(0, t[-1])
        ax.set_ylabel(label)
        ax.locator_params(axis="y", nbins=4)
    fig.align_ylabels()
    axes[-1][0].set_xlabel("time (s)")
    fig.tight_layout(pad=0.3, h_pad=0.7)
    save(plt, fig, folder / "settle_drift.svg")


def size_text(count):
    return f"{count / 2**20:g} MB" if count >= 2**20 else f"{count / 2**10:g} KB"


def caches_figure(plt, folder, curves, levels):
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

    devices = grouped(curves, "device")
    only_kind = len({d.split(":")[0] for d in devices} - {"gpu"}) == 1
    ticks = (12, 17, 22, 27) if len(devices) <= 4 else (12, 20, 28) if len(devices) <= 5 else (12, 24)
    rates = [p[f"{op}_bytes_per_s"] for p in curves for op in ("read", "write")]
    fig, axes = plt.subplots(1, len(devices), figsize=(min(7, 1.75 * len(devices) + 0.4), 2.0), sharey=True, squeeze=False)
    for ax, (device, points) in zip(axes[0], devices.items()):
        color = GPU_LINE if device == "gpu" else CPU
        x = [p["window_bytes"] for p in points]
        for column, style in (("read_bytes_per_s", "-"), ("write_bytes_per_s", (0, (3, 1.6)))):
            ax.plot(x, [p[column] / 1e9 for p in points], color=color, lw=1.2, ls=style)
        mine = [level for level in levels if level["device"] == device]
        for level, after in zip(mine, mine[1:] + [None]):
            if level["threads"] == max(m["threads"] for m in mine):  # with fewer threads, it is not on the curve
                at = level["window_bytes"], level["read_bytes_per_s"] / 1e9
                ax.plot(*at, "o", ms=3.2, color=color, mec=SURFACE, mew=0.5)
                below = level["write_bytes_per_s"] > 1.1 * level["read_bytes_per_s"]  # the other curve is just above
                close = after and after["window_bytes"] < 32 * at[0] and after["read_bytes_per_s"] > 0.8 * at[1] * 1e9
                ax.annotate(level["level"], at, xytext=(-1 if below else 0 if close else 1, -9 if below else 4),
                            textcoords="offset points", fontsize=7.5, ha="right" if below else "center" if close else "left")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([2**i for i in ticks if x[0] <= 2**i <= x[-1]]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_text(v)))
        if max(rates) < 100 * min(rates):  # or a single power of ten would have its number
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(device_name(device, only_kind), pad=4)
    ax = axes[0][0]
    ax.plot([], [], color=INK, lw=1.2, label="read")
    ax.plot([], [], color=INK, lw=1.2, ls=(0, (3, 1.6)), label="write")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5, handlelength=2.2, borderaxespad=0.1, labelspacing=0.2)
    ax.set_ylabel("GB/s")
    ax.set_ylim(top=max(p["read_bytes_per_s"] for p in curves) / 1e9 * 1.6)
    fig.supxlabel("memory that each core, or the whole GPU, goes around", fontsize=8, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.7)
    save(plt, fig, folder / "cache_curves.svg")


def latency_figure(plt, folder, points, levels):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    curves = grouped(points, "device")
    devices = [d for d in curves if not d.endswith(":0")]
    fig, axes = plt.subplots(1, len(devices), figsize=(min(7, 1.75 * len(devices) + 0.4), 2.0), sharey=True, squeeze=False)
    for ax, device in zip(axes[0], devices):
        color, kind = GPU_LINE if device == "gpu" else CPU, device.split(":")[0]
        x = [p["window_bytes"] for p in curves[device]]
        ns = [min(p["ns"] for p in curves[device][i:]) for i in range(len(x))]  # like uma-bench: without the bursts
        ax.plot(x, [p["ns"] for p in curves[device]], color=color, lw=1.2)
        if kind + ":0" in curves:
            ax.plot([p["window_bytes"] for p in curves[kind + ":0"]], [p["ns"] for p in curves[kind + ":0"]], color=color,
                    lw=1.2, ls=(0, (3, 1.6)))
        for level in levels:
            if level["device"] == kind and level["bytes"]:
                at = level["bytes"], ns[x.index(level["bytes"])]
                ax.plot(*at, "o", ms=3.2, color=color, mec=SURFACE, mew=0.5)
                ax.annotate(f"{level['level']}\n{size_text(level['bytes'])}", at, xytext=(2, -3), textcoords="offset points",
                            fontsize=6.5, va="top", linespacing=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([2**i for i in ((12, 19, 26) if len(devices) <= 5 else (12, 24))]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_text(v)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(device_name(kind + ":0") if device != "gpu" else "GPU", pad=4)
    if len(devices) > 1:
        ax = axes[0][0]
        ax.plot([], [], color=INK, lw=1.2, label="one core")
        ax.plot([], [], color=INK, lw=1.2, ls=(0, (3, 1.6)), label="all of them")
        ax.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.6, handletextpad=0.5, borderaxespad=0,
                  labelspacing=0.2)
    axes[0][0].set_ylabel("ns per read")
    axes[0][0].set_ylim(bottom=min(p["ns"] for p in points) / 5)  # room for the names under the curves
    fig.supxlabel("memory where each core, or the GPU, reads at random", fontsize=8, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.7)
    save(plt, fig, folder / "cache_latency.svg")


# -------------------------------------------------------------------------------------------------------------- tables
def main():
    args = [a for a in sys.argv[1:] if a != "--pdf"]
    if len(args) != 1 or args[0].startswith("-"):
        sys.exit(__doc__.strip())
    folder = pathlib.Path(args[0])
    if not (folder / "machine.json").exists():
        sys.exit(f"{folder}/machine.json is missing: run 'uma-bench inventory' first")
    machine = json.loads((folder / "machine.json").read_text())
    plt = pyplot()
    if not plt:
        print("matplotlib is not installed: no figures", file=sys.stderr)
    out = [f"# {machine['cpu_model']}", ""]

    peak, published = dram_peak(machine)
    lines = [[f"{k['name']}-cores", f"CPUs {', '.join(map(str, k['cpus']))}, " +
              (f"at most {k['max_mhz']:.0f} MHz" if k["max_mhz"] else "clock not declared")]
             for k in machine["core_kinds"]]
    lines += [["L3", f"{c['bytes'] / 2**20:.0f} MB for CPUs {', '.join(map(str, c['cpus']))}"] for c in machine["l3"]]
    lines += [["DRAM", f"{len(machine['memory_modules'])} modules, {peak / 1e9:.1f} GB/s at most" +
               (" (published, not declared by the firmware)" if published else "") if peak
               else "speed not declared"]]
    lines += [["GPU", f"{g['name']} ({g['render_node'] or 'no render node'})"] for g in machine["gpus"]]
    missing = [name for name, status in machine["counters"].items() if status != "ok"]
    lines += [["Counters", "all available" if not missing else "missing: " + ", ".join(missing)]]
    out += table(["", ""], lines)

    pairs = rows(folder, "neighbours.csv")
    if pairs:
        kind_of = {c: k["name"] for k in machine["core_kinds"] for c in k["cpus"]}

        def shared(a, b):
            if any(a in core and b in core for core in machine["cores"]):
                return "the same core"
            for name, caches in (("the same L2", machine["l2"]), ("the same L3", machine["l3"])):
                if any(a in c["cpus"] and b in c["cpus"] for c in caches):
                    return name
            return "only the memory"

        groups, order = {}, [k["name"] for k in machine["core_kinds"]]
        for p in pairs:
            a, b = sorted((int(p["cpu_a"]), int(p["cpu_b"])), key=lambda c: order.index(kind_of[c]))
            groups.setdefault((f"{kind_of[a]}-{kind_of[b]}", shared(a, b)), []).append(p["ns"])
        gpu = rows(folder, "neighbours_gpu.csv")
        for p in gpu:
            groups.setdefault((f"{kind_of[int(p['cpu'])]}-GPU", "a message in the memory"), []).append(p["ns"])
        out += ["## B0: cache line between two CPUs" + (", and with the GPU" if gpu else ""), ""]
        out += table(["Cores", "In common", "Pairs", "Median, ns", "Range, ns"],
                     [[k, s, len(v), f"{statistics.median(v):.0f}", f"{min(v):.0f} to {max(v):.0f}"]
                      for (k, s), v in groups.items()])
        if gpu:
            out += [f"GPU: messages between a CPU and one thread of a kernel that runs all along, in memory {gpu[0]['memory']:.0f} "
                    f"({gpu[0]['flags'].replace('|', ', ')}), the one where it is the fastest" +
                    (f", with {gpu[0]['read']} reads" if gpu[0].get("read") else "") + ". The time contains the wait of the "
                    "GPU between two looks at the memory.", ""]
        if plt:
            neighbours_figure(plt, folder, pairs, machine, gpu)
            out += ["![Cache line latency](neighbours.svg)", "",
                    "*Time for a cache line to go from one CPU to another. Each pair is measured once, so the two halves are the "
                    "same. The brackets are the types of cores." +
                    (" The colours follow a log scale." if gpu else "") + "*", ""]

    checks = rows(folder, "counters.csv")
    if checks:
        out += ["## B1: DRAM counters against known loads", "",
                "Traffic of the idle machine removed. For the normal CPU writes, the error is on the writes only: the CPU "
                "may skip the read that comes before a write.", ""] + background(folder, "counters")
        out += table(["Device", "Kernel", "Expected read / write, GB", "Counted, GB", "Error (range)",
                      "Lines read before being written"],
                     [[c["device"], c["op"], f"{gb(c['expected_read'])} / {gb(c['expected_write'])}",
                       f"{gb(c['counted_read'])} / {gb(c['counted_write'])}",
                       f"{c['error']:+.1%} ({c['min_error']:+.1%} to {c['max_error']:+.1%})",
                       "" if c["lines_read_first"] is None else f"{max(0, c['lines_read_first']):.0%}"] for c in checks])

    curves = rows(folder, "settle_curves.csv")
    if curves:
        out += ["## B2: when are the clocks steady?", ""] + background(folder, "settle")
        if plt:
            curves_figure(plt, folder, curves)
            out += ["![Warm-up](settle_curves.svg)", "",
                    "*Duration of each pass after 0.5 s of sleep, compared with a steady one: every pass (dots) and their "
                    "median over 10 ms (line).*", ""]
        out += table(["Load", "Steady pass", "First pass", "Steady after"],
                     [[w["load"], f"{w['steady_s'] * 1e3:.2f} ms", f"x{w['first_slowdown']:.2f}",
                       f"cannot tell: moves by {w['band']:.0%} even at the end" if w["settled_after_s"] is None
                       else f"{w['settled_after_s'] * 1e3:.0f} ms (within {w['band']:.0%})"]
                      for w in rows(folder, "settle_warm_up.csv")])
        gaps = grouped(rows(folder, "settle_gaps.csv"), "load")
        if gaps:
            out += ["Duration of one pass after a pause, compared with the shortest pause:", ""]
            first = next(iter(gaps.values()))
            out += table(["Load"] + [f"{g['gap_s'] * 1e3:g} ms" for g in first],
                         [[load] + [f"x{g['slowdown']:.2f}" for g in line] for load, line in gaps.items()])
        same = rows(folder, "settle_same.csv")
        if same:
            out += ["A load compared with itself; the interval should contain 0, and its width is the smallest "
                    "difference that can be seen:", ""]
            out += table(["Load", "Difference", "95% interval"],
                         [[s["load"], f"{s['difference']:+.1%}", f"{s['low']:+.1%} to {s['high']:+.1%}"] for s in same])
        drift = rows(folder, "settle_drift.csv")
        if drift:
            if plt:
                drift_figure(plt, folder, drift)
                out += ["![Long run](settle_drift.svg)", "", "*All the cores and the GPU copy memory together.*", ""]
            part = max(1, len(drift) // 3)

            def change(column):
                early = [d[column] for d in drift[1:1 + part] if d[column] is not None]
                late = [d[column] for d in drift[-part:] if d[column] is not None]
                if not early or not late or not statistics.mean(early):
                    return "not measured", ""
                a, b = statistics.mean(early), statistics.mean(late)
                return a, b, f"{b / a - 1:+.1%}"

            lines = []
            for name, column, scale, unit in (("CPU copy", "cpu_bytes_per_s", 1e-9, "GB/s"),
                                              ("GPU copy", "gpu_bytes_per_s", 1e-9, "GB/s"),
                                              ("CPU clock", "cpu_mhz", 1, "MHz"), ("GPU clock", "gpu_mhz", 1, "MHz"),
                                              ("Package", "package_watts", 1, "W")):
                c = change(column)
                if len(c) == 3:
                    digits = 0 if unit == "MHz" else 1
                    lines.append([name, f"{c[0] * scale:.{digits}f} {unit}", f"{c[1] * scale:.{digits}f} {unit}", c[2]])
            out += ["First and last third of the long run:", ""] + table(["", "First", "Last", "Change"], lines)

    alone = {}
    for b in rows(folder, "bandwidth_alone.csv"):
        alone.setdefault(b["device"], {})[b["op"]] = b["bytes_per_s"]
    if alone:
        out += ["## B3: how fast can each side read, write and copy memory?", ""] + background(folder, "bandwidth")
        out += ["In GB/s that the program reads and writes: the DRAM may move more. Each one alone:", ""]
        out += table(["", "Read", "Write", "Copy"],
                     [[device] + [f"{rates[op] / 1e9:.1f}" for op in ("read", "write", "copy")]
                      for device, rates in alone.items()])
        mixes = rows(folder, "bandwidth_together.csv")

        def side(rate, before):
            return f"{rate / 1e9:.1f} ({rate / before - 1:+.0%})"

        if mixes:
            totals = {}
            for r in rows(folder, "bandwidth_rounds.csv"):
                key = r["device"], r["cpu_op"], r["gpu_op"]
                totals.setdefault(key, []).append(r["combined_bytes_per_s"])

            def combined(m):
                paired = totals.get((m["device"], m["cpu_op"], m["gpu_op"]))
                total = statistics.median(paired) if paired else m["cpu_bytes_per_s"] + m["gpu_bytes_per_s"]
                return f"{total / 1e9:.1f}"

            out += ["CPU and GPU running together, with the change from running alone.", ""]
            if totals:
                out += ["The combined rate is the median of the paired sums.", ""]
            out += table(["Placement", "CPU", "GPU", "CPU, GB/s", "GPU, GB/s", "Combined GB/s"],
                         [[m["device"], m["cpu_op"], m["gpu_op"],
                           side(m["cpu_bytes_per_s"], alone[m["device"]][m["cpu_op"]]),
                           side(m["gpu_bytes_per_s"], alone["gpu"][m["gpu_op"]]), combined(m)] for m in mixes])

    levels, steps, system = cache_results(folder, machine)
    curves = rows(folder, "cache_curves.csv")
    if curves:
        out += ["## B3: how fast is each cache?", ""] + background(folder, "cache")
        out += ["In GB/s, all the threads together, each one with its own data (for the GPU, all of them with the same). "
                "~: size not declared, estimated from where the latency grows if it was measured (see below), or else from where "
                "the bandwidth falls; for a CPU, the second one is the part of one thread.",
                ""]
        out += table(["", "Level", "Size", "Threads", "Window", "Read", "Write"],
                     [[c["device"], c["level"], ("" if c["size"] == "declared" else "~") + size_text(c["bytes"]),
                       f"{c['threads']:.0f}" if c["threads"] else "", f"{c['window_bytes'] / 1024:.0f} KB",
                       f"{c['read_bytes_per_s'] / 1e9:.0f}", f"{c['write_bytes_per_s'] / 1e9:.0f}"] for c in levels])
        if plt:
            caches_figure(plt, folder, curves, levels + ([system] if system and system["device"] else []))
            out += ["![Bandwidth of the caches](cache_curves.svg)", "",
                    "*Bandwidth of all the cores of a type, of one core, or of the GPU, on a small part of the memory: "
                    "it falls when this part no longer fits in a cache. Dots: the measures of the table" +
                    (", and SLC: what may be a system cache.*" if system and system["device"] else ".*"), ""]
        if (folder / "cache_possible.csv").exists():
            out += ["The curves have one more step. No firmware declares a system cache (SLC), which the CPU and the GPU share in "
                    "front of the DRAM: it can only be guessed from there, and other causes are possible." if steps else
                    "No other step after these caches, so no sign of a system cache. One that is less than about 4 times larger than "
                    "what is above it cannot be seen like this.", ""]
            if steps:
                out += table(["", "Size", "Read before and after", "Write before and after", "Probably"],
                             [[c["device"], "~" + size_text(c["bytes"])] +
                              [f"{c[f'{op}_bytes_per_s'] / 1e9:.0f}, {c[f'dram_{op}_bytes_per_s'] / 1e9:.0f} GB/s"
                               for op in ("read", "write")] + [c["verdict"]] for c in steps])

    points, found = rows(folder, "cache_latency.csv"), rows(folder, "cache_latency_levels.csv")
    names = {(c["device"].split(":")[0], c["bytes"]): c["level"] for c in levels if c["size"] == "latency"}
    gpu = {size for device, size in names if device == "gpu"}  # without those that are a part of the next one
    found = [c for c in found if c["device"] != "gpu" or not gpu or not c["bytes"] or c["bytes"] in gpu]
    for c in found:  # the same names as above
        c["level"] = names.get((c["device"], c["bytes"]), c["level"])
    if points:
        out += ["## Where do the caches end?", "",
                "Time of a random read that depends on the previous one. It jumps at the end of each cache, even where the bandwidth "
                "does not change. This gives the size of the caches that nothing declares, always for a GPU. If all the cores "
                "together have less each than one core alone, they share the cache.", ""]
        out += table(["", "Level", "Size", "For each, all working", "Latency"],
                     [[c["device"], c["level"], "~" + size_text(c["bytes"]) if c["bytes"] else "",
                       "~" + size_text(c["bytes_each_when_all_work"]) if c["bytes"] and c["device"] != "gpu" else "",
                       f"{c['ns']:.1f} ns"] for c in found])
        if plt:
            latency_figure(plt, folder, points, found)
            out += ["![Latency of the caches](cache_latency.svg)", "",
                    "*Time of a random read, in a growing part of the memory. Dots: the end of each cache.*", ""]

    (folder / "report.md").write_text("\n".join(out))
    print(folder / "report.md")


if __name__ == "__main__":
    main()
