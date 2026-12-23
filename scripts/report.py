#!/usr/bin/env python3
"""Turns the results of uma-bench into tables and figures.

usage: report.py results/<machine>

Writes report.md, and PNG figures if matplotlib is there, in the same folder. Benchmarks that were not run are left out.
"""
import csv
import json
import pathlib
import statistics
import sys

# The colours of the papers: blue for the CPU, green for the GPU, grey for the memory
SURFACE, INK, MUTED, RULE, GRID = "#ffffff", "#1a1a1a", "#6e6e6e", "#6e6e6e", "#dedede"
CPU, GPU = "#0071c5", "#76b900"
GPU_LINE = "#578a00"  # the same green, darker: thin lines on white
BLUES = ["#f4f9fd", "#b9d9f0", "#5fa8dc", "#0071c5", "#003d6b"]
KINDS = {"LPE": "LP E-cores", "all": "all the cores"}


def rows(folder, name):
    path = folder / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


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


def device_name(device, only_kind=False):  # "cpu P:0" -> "P-cores", "cpu P:1" -> "1 P-core"
    if device == "gpu":
        return "GPU"
    kind, count = (device.split()[-1].split(":") + ["0"])[:2]
    name = "cores" if only_kind else KINDS.get(kind, f"{kind}-cores")
    return name if count == "0" else f"{count} {name[:-1] if count == '1' else name}"


def save(plt, fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- figures
def neighbours_figure(plt, folder, pairs, machine):
    """Half of a matrix, as the other half is the same. The threads of a core are next to each other."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.transforms import offset_copy

    kinds = machine["core_kinds"]
    groups = [[cpu for core in machine["cores"] for cpu in core if cpu in k["cpus"]] for k in kinds]
    order = [cpu for g in groups for cpu in g]
    at, n = {c: i for i, c in enumerate(order)}, len(order)
    grid = [[float("nan")] * n for _ in order]
    for p in pairs:
        a, b = sorted((at[int(p["cpu_a"])], at[int(p["cpu_b"])]))
        grid[b][a] = p["ns"]
    top = max(p["ns"] for p in pairs)
    side = min(5.6, 0.235 * n + 0.2)
    fig, ax = plt.subplots(figsize=(side, side))
    image = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("blues", BLUES), vmin=0, vmax=top)
    if n <= 32:
        for y, line in enumerate(grid):
            for x, ns in enumerate(line):
                if ns == ns:
                    ax.text(x, y, f"{ns:.0f}", ha="center", va="center", fontsize=min(6, 130 / n),
                            color=INK if ns < 0.6 * top else SURFACE)
    ax.set_xticks(range(n), order, fontsize=6)
    ax.set_yticks(range(n), order, fontsize=6)
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    names = [device_name(f"cpu {k['name']}:0", len(kinds) == 1) for k in kinds]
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
            ax.plot([-0.5, start - 0.5], [start - 0.5] * 2, color=INK, lw=0.6)
            ax.plot([start - 0.5] * 2, [start - 0.5, n - 0.5], color=INK, lw=0.6)
        start = end
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    bar = fig.colorbar(image, cax=ax.inset_axes([0.56, 0.9, 0.4, 0.022]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_label("ns", labelpad=1)
    save(plt, fig, folder / "neighbours.png")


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
    save(plt, fig, folder / "settle_curves.png")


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
    save(plt, fig, folder / "settle_drift.png")


def size_text(count):
    return f"{count / 2**20:g} MB" if count >= 2**20 else f"{count / 2**10:g} KB"


def caches_figure(plt, folder, curves, levels):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    devices = grouped(curves, "device")
    only_kind = len({d.split(":")[0] for d in devices} - {"gpu"}) == 1
    ticks = (12, 17, 22, 27) if len(devices) <= 4 else (12, 20, 28)
    fig, axes = plt.subplots(1, len(devices), figsize=(min(7, 1.75 * len(devices) + 0.4), 2.0), sharey=True, squeeze=False)
    for ax, (device, points) in zip(axes[0], devices.items()):
        color = GPU_LINE if device == "gpu" else CPU
        x = [p["window_bytes"] for p in points]
        for column, style in (("read_bytes_per_s", "-"), ("write_bytes_per_s", (0, (3, 1.6)))):
            ax.plot(x, [p[column] / 1e9 for p in points], color=color, lw=1.2, ls=style)
        mine = [level for level in levels if level["device"] == device]
        for level in mine:
            if level["threads"] == max(m["threads"] for m in mine):  # with fewer threads, it is not on the curve
                at = level["window_bytes"], level["read_bytes_per_s"] / 1e9
                ax.plot(*at, "o", ms=3.2, color=color, mec=SURFACE, mew=0.5)
                ax.annotate(level["level"], at, xytext=(1, 4), textcoords="offset points", fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([2**i for i in ticks if x[0] <= 2**i <= x[-1]]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_text(v)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(device_name(device, only_kind), pad=4)
    ax = axes[0][0]
    ax.plot([], [], color=INK, lw=1.2, label="read")
    ax.plot([], [], color=INK, lw=1.2, ls=(0, (3, 1.6)), label="write")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5, handlelength=2.2, borderaxespad=0.1, labelspacing=0.2)
    ax.set_ylabel("GB/s")
    ax.set_ylim(top=max(p["read_bytes_per_s"] for p in curves) / 1e9 * 1.6)
    fig.supxlabel("memory that each core, or the whole GPU, goes around", fontsize=8, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.7)
    save(plt, fig, folder / "cache_curves.png")


# -------------------------------------------------------------------------------------------------------------- tables
def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__.strip())
    folder = pathlib.Path(sys.argv[1])
    if not (folder / "machine.json").exists():
        sys.exit(f"{folder}/machine.json is missing: run 'uma-bench inventory' first")
    machine = json.loads((folder / "machine.json").read_text())
    plt = pyplot()
    if not plt:
        print("matplotlib is not installed: no figures", file=sys.stderr)
    out = [f"# {machine['cpu_model']}", ""]

    peak = machine["dram_peak_bytes_per_s"]
    lines = [[f"{k['name']}-cores", f"CPUs {', '.join(map(str, k['cpus']))}, at most {k['max_mhz']:.0f} MHz"]
             for k in machine["core_kinds"]]
    lines += [["L3", f"{c['bytes'] / 2**20:.0f} MB for CPUs {', '.join(map(str, c['cpus']))}"] for c in machine["l3"]]
    lines += [["DRAM", f"{len(machine['memory_modules'])} modules, {peak / 1e9:.1f} GB/s at most" if peak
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
        out += ["## B0: cache line between two CPUs", ""]
        out += table(["Cores", "In common", "Pairs", "Median, ns", "Range, ns"],
                     [[k, s, len(v), f"{statistics.median(v):.0f}", f"{min(v):.0f} to {max(v):.0f}"]
                      for (k, s), v in groups.items()])
        if plt:
            neighbours_figure(plt, folder, pairs, machine)
            out += ["![Cache line latency](neighbours.png)", "",
                    "*Time for a cache line to go from one CPU to another. The brackets are the types of cores.*", ""]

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
            out += ["![Warm-up](settle_curves.png)", "",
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
                out += ["![Long run](settle_drift.png)", "", "*All the cores and the GPU copy memory together.*", ""]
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
            out += ["All the cores and the GPU at the same time, with the change from alone:", ""]
            out += table(["CPU", "GPU", "CPU, GB/s", "GPU, GB/s", "Sum"],
                         [[m["cpu_op"], m["gpu_op"], side(m["cpu_bytes_per_s"], alone[m["device"]][m["cpu_op"]]),
                           side(m["gpu_bytes_per_s"], alone["gpu"][m["gpu_op"]]),
                           f"{(m['cpu_bytes_per_s'] + m['gpu_bytes_per_s']) / 1e9:.1f}"] for m in mixes])

    levels, curves = rows(folder, "cache_levels.csv"), rows(folder, "cache_curves.csv")
    if curves:
        out += ["## B3: how fast is each cache?", ""] + background(folder, "cache")
        out += ["In GB/s, all the threads together, each one with its own data (for the GPU, all of them with the same). "
                "~: size not declared, estimated from where the bandwidth falls; for a CPU, it is the part of one thread.",
                ""]
        out += table(["", "Level", "Size", "Threads", "Window", "Read", "Write"],
                     [[c["device"], c["level"], ("" if c["size"] == "declared" else "~") + size_text(c["bytes"]),
                       f"{c['threads']:.0f}" if c["threads"] else "", f"{c['window_bytes'] / 1024:.0f} KB",
                       f"{c['read_bytes_per_s'] / 1e9:.0f}", f"{c['write_bytes_per_s'] / 1e9:.0f}"] for c in levels])
        if plt:
            caches_figure(plt, folder, curves, levels)
            out += ["![Bandwidth of the caches](cache_curves.png)", "",
                    "*Bandwidth of all the cores of a type, of one core, or of the GPU, on a small part of the memory: "
                    "it falls when this part no longer fits in a cache. Dots: the measures of the table.*", ""]
        if (folder / "cache_possible.csv").exists():
            steps = rows(folder, "cache_possible.csv")
            out += ["After these caches, one more step in the curve, which may be a system cache:" if steps else
                    "No other step after these caches, so no sign of a system cache. One that is less than about 4 times larger than "
                    "what is above it cannot be seen like this.", ""]
            if steps:
                out += table(["", "Size, at least", "Read before and after", "Write before and after"],
                             [[c["device"], "~" + size_text(c["bytes"])] +
                              [f"{c[f'{op}_bytes_per_s'] / 1e9:.0f}, {c[f'dram_{op}_bytes_per_s'] / 1e9:.0f} GB/s"
                               for op in ("read", "write")] for c in steps])

    (folder / "report.md").write_text("\n".join(out))
    print(folder / "report.md")


if __name__ == "__main__":
    main()
