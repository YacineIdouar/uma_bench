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

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
CPU, GPU = "#257de0", "#f47230"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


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

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titlelocation": "left", "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0})
    return plt


# ------------------------------------------------------------------------------------------------------------- figures
def neighbours_figure(plt, folder, pairs, kinds):
    from matplotlib.colors import LinearSegmentedColormap

    kind_of = {c: k["name"] for k in kinds for c in k["cpus"]}
    order = [c for k in kinds for c in k["cpus"]]
    at = {c: i for i, c in enumerate(order)}
    grid = [[float("nan")] * len(order) for _ in order]
    for p in pairs:
        a, b = at[int(p["cpu_a"])], at[int(p["cpu_b"])]
        grid[a][b] = grid[b][a] = p["ns"]
    size = max(4.0, 0.3 * len(order) + 1.4)
    fig, ax = plt.subplots(figsize=(size + 0.8, size))
    image = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("blues", BLUES), vmin=0)
    if len(order) <= 32:
        middle = max(p["ns"] for p in pairs) * 0.5
        for y, line in enumerate(grid):
            for x, ns in enumerate(line):
                if ns == ns:
                    ax.text(x, y, f"{ns:.0f}", ha="center", va="center", fontsize=6.5,
                            color=INK if ns < middle else SURFACE)
    ax.set_xticks(range(len(order)), order, fontsize=7)
    ax.set_yticks(range(len(order)), [f"{kind_of[c]} {c}" for c in order], fontsize=7)
    ax.grid(False)
    for edge in range(1, len(order)):  # a white gap between the cells, wider between two types of cores
        width = 4 if kind_of[order[edge]] != kind_of[order[edge - 1]] else 1
        ax.axhline(edge - 0.5, color=SURFACE, lw=width)
        ax.axvline(edge - 0.5, color=SURFACE, lw=width)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Time for a cache line to go from one CPU to another (ns)")
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    fig.savefig(folder / "neighbours.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves_figure(plt, folder, curves):
    loads = grouped(curves, "load")  # "cpu P:0 copy": one column per device, one line per kernel
    devices, kernels = ([*dict.fromkeys(load.rsplit(" ", 1)[part] for load in loads)] for part in (0, 1))
    fig, axes = plt.subplots(len(kernels), len(devices), figsize=(2.6 * len(devices), 2.1 * len(kernels) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    window = 0.3
    slice_s = 0.01
    for load, points in loads.items():
        device, kernel = load.rsplit(" ", 1)
        ax = axes[kernels.index(kernel)][devices.index(device)]
        color = CPU if load.startswith("cpu") else GPU
        near = [p for p in points if p["start_s"] < window]
        ax.plot([p["start_s"] * 1e3 for p in near], [p["slowdown"] for p in near], ".", ms=3, alpha=0.35, mew=0,
                color=color)
        slices = {}
        for p in near:
            slices.setdefault(int(p["start_s"] / slice_s), []).append(p["slowdown"])
        x = sorted(slices)
        ax.plot([(i + 0.5) * slice_s * 1e3 for i in x], [statistics.median(slices[i]) for i in x], color=color, lw=2)
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_title(load)
    for ax in axes[-1]:
        ax.set_xlabel("ms since the start")
    for line in axes:
        line[0].set_ylabel("pass time / steady")
    top = max(p["slowdown"] for p in curves if p["start_s"] < window)
    axes[0][0].set_ylim(0.5, min(max(top * 1.05, 1.5), 4))
    fig.suptitle("Warm-up after 0.5 s of sleep: each pass (dots) and the median over 10 ms (line)", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / "settle_curves.png", dpi=160)
    plt.close(fig)


def drift_figure(plt, folder, drift):
    t = [d["time_s"] for d in drift]
    panels = [("GB/s", [("CPU", CPU, "cpu_bytes_per_s", 1e-9), ("GPU", GPU, "gpu_bytes_per_s", 1e-9)]),
              ("clock, MHz", [("CPU", CPU, "cpu_mhz", 1), ("GPU", GPU, "gpu_mhz", 1)]),
              ("package, W", [("", INK, "package_watts", 1)])]
    panels = [(label, [s for s in series if drift[0][s[2]] is not None]) for label, series in panels]
    panels = [p for p in panels if p[1]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.5, 1.7 * len(panels) + 0.5), sharex=True, squeeze=False)
    for ax, (label, series) in zip(axes[:, 0], panels):
        top = max(d[column] * scale for d in drift for _, _, column, scale in series)
        ends = [drift[-1][column] * scale for _, _, column, scale in series]
        apart = max(ends) - min(ends) > 0.08 * top  # or the names would be on top of each other: the legend is enough
        for name, color, column, scale in series:
            y = [d[column] * scale for d in drift]
            ax.plot(t, y, color=color, lw=2, label=name)
            if name and apart:
                ax.annotate(name, (t[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
        ax.set_ylim(0, top * 1.15)
        ax.set_ylabel(label)
    axes[0][0].set_title("CPU and GPU copy memory together")
    axes[0][0].legend(loc="lower left", ncols=2)
    axes[-1][0].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(folder / "settle_drift.png", dpi=160)
    plt.close(fig)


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
            neighbours_figure(plt, folder, pairs, machine["core_kinds"])
            out += ["![Cache line latency](neighbours.png)", ""]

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
            out += ["![Warm-up](settle_curves.png)", ""]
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
                out += ["![Long run](settle_drift.png)", ""]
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

    (folder / "report.md").write_text("\n".join(out))
    print(folder / "report.md")


if __name__ == "__main__":
    main()
