#!/usr/bin/env python3
"""Compares the kinds of memory that the driver of a GPU has, from the results of 'uma-bench memory'.

usage: memories.py results/<machine> [--pdf]

Writes memories.svg and memories.md in the same folder. --pdf: also a PDF of the figure, for LaTeX.
"""
import argparse
import json
import pathlib
import statistics
import sys

from report import pyplot, rows, size_text, table

# The colour says how the CPU sees the memory. Full marks and lines: DEVICE_LOCAL; hollow marks and dashes: not.
UNSEEN, UNCACHED, CACHED = "#5b3a9e", "#1b9aa0", "#d9600f"
SMALLEST = 0.03  # a smaller difference is not worth a word, even if it is larger than the noise
OPS = [("none", "read"), ("none", "write"), ("none", "copy"), ("read", "none"), ("write", "none"), ("copy", "none"),
       ("read", "read"), ("write", "write"), ("copy", "copy"), ("read", "write"), ("write", "read")]


class Kind:
    """A kind of memory, and everything that was measured on it: {what: [one value per round]}."""

    def __init__(self, line, folder):
        self.index, self.usual = int(line["memory"]), bool(line["usual"])
        self.flags = [] if line["flags"] == "none" else line["flags"].split("|")
        self.local = "DEVICE_LOCAL" in self.flags
        self.color = UNSEEN if "HOST_VISIBLE" not in self.flags else CACHED if "HOST_CACHED" in self.flags else UNCACHED
        mine = {name: [r for r in rows(folder, f"memory_{name}.csv") if r["memory"] == self.index]
                for name in ("bandwidth", "curves", "latency")}
        self.rates, self.curves = {}, {"read": {}, "write": {}, "ns": {}}
        for r in mine["bandwidth"]:
            for side in ("cpu", "gpu"):
                if r[f"{side}_op"] != "none":
                    self.rates.setdefault((side, r["cpu_op"], r["gpu_op"]), []).append(r[f"{side}_bytes_per_s"] / 1e9)
        for r in mine["curves"]:
            for op in ("read", "write"):
                self.curves[op].setdefault(r["window_bytes"], []).append(r[f"{op}_bytes_per_s"] / 1e9)
        for r in mine["latency"]:
            self.curves["ns"].setdefault(r["window_bytes"], []).append(r["ns"])

    @property
    def name(self):
        return ", ".join(self.flags) or "no flag"


def differs(values, usual):
    """The change from the usual memory. True if it is larger than the noise: no round of one within the rounds of the other."""
    change = statistics.median(values) / statistics.median(usual) - 1
    apart = min(values) > max(usual) or max(values) < min(usual)
    return change, len(values) > 1 and apart and abs(change) >= SMALLEST


def label(side, cpu_op, gpu_op):
    me, other, op = ("GPU", "CPU", cpu_op) if side == "gpu" else ("CPU", "GPU", gpu_op)
    mine = gpu_op if side == "gpu" else cpu_op
    does = {"read": "reads", "write": "writes", "copy": "copies"}
    return f"{me} {does[mine]}" + (f", {other} {does[op]}" if op != "none" else " alone")


def figure(plt, kinds, folder, pdf):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

    fig = plt.figure(figsize=(7, 5.1))
    top = fig.add_gridspec(1, 2, left=0.17, right=0.995, top=0.86, bottom=0.44, wspace=0.62)
    low = fig.add_gridspec(1, 3, left=0.065, right=0.995, top=0.33, bottom=0.075, wspace=0.27)

    def mark(kind, **more):
        return {"color": kind.color, "marker": "o", "ms": 4, "mfc": kind.color if kind.local else "white", "mew": 1, **more}

    for i, side in enumerate(("gpu", "cpu")):
        ax = fig.add_subplot(top[i])
        lines = [(side, *ops) for ops in OPS if (side, *ops) in kinds[0].rates]
        for y, line in enumerate(lines):
            ax.axhspan(y - 0.5, y + 0.5, color="#f5f5f5" if y % 2 else "white", lw=0, zorder=0)
            for k, kind in enumerate(kinds):
                values, at = kind.rates[line], y + (k - (len(kinds) - 1) / 2) * 0.8 / len(kinds)
                ax.plot([min(values), max(values)], [at, at], color=kind.color, lw=1)
                ax.plot(statistics.median(values), at, ls="", **mark(kind))
        ax.set_yticks(range(len(lines)), [label(*line) for line in lines])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(lines) - 0.5, -0.5)
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel(f"GB/s of the {side.upper()}")
        ax.set_title(f"({'ab'[i]}) What the {side.upper()} gets from the DRAM", loc="left", x=0 if i else -0.35)
    for i, (what, title) in enumerate((("read", "(c) GPU reads, GB/s"), ("write", "(d) GPU writes, GB/s"),
                                       ("ns", "(e) GPU latency, ns per read"))):
        ax = fig.add_subplot(low[i])
        for kind in kinds:
            pick = min if what == "ns" else statistics.median  # other programs only add time to a read
            x = sorted(kind.curves[what])
            ax.plot(x, [pick(kind.curves[what][w]) for w in x], color=kind.color, lw=1.2,
                    ls="-" if kind.local else (0, (3, 1.6)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([2**n for n in (12, 17, 22, 27)]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_text(v)))
        if what == "ns":  # less than a power of ten
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left")
    fig.text(0.53, 0.005, "memory that the GPU goes around", ha="center", fontsize=8)
    fig.legend([Line2D([], [], ls="-" if k.local else (0, (3, 1.6)), lw=1.2, **mark(k)) for k in kinds],
               [k.name + (" (all the other figures)" if k.usual else "") for k in kinds], loc="upper left",
               bbox_to_anchor=(0, 1), frameon=False, fontsize=7.5, ncols=1 if len(kinds) < 4 else 2, handlelength=2.6,
               borderaxespad=0, labelspacing=0.35, columnspacing=1.5)
    for end in ("svg", "pdf")[:1 + pdf]:
        fig.savefig(folder / f"memories.{end}", bbox_inches="tight", pad_inches=0.04)
        print(folder / f"memories.{end}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="memories.py results/<machine> [--pdf]")
    parser.add_argument("folder", type=pathlib.Path, help="a results folder of uma-bench")
    parser.add_argument("--pdf", action="store_true", help="also a PDF of the figure")
    args = parser.parse_args()
    folder = args.folder
    kinds = [Kind(line, folder) for line in rows(folder, "memory_types.csv")]
    if not kinds:
        sys.exit(f"{folder}/memory_types.csv is missing: run 'uma-bench memory' first")
    usual = next((k for k in kinds if k.usual), kinds[0])

    def line(name, values, decimals):
        cells = []
        for kind in kinds:
            text = f"{statistics.median(values(kind)):.{decimals}f}"
            if kind is not usual:
                change, clear = differs(values(kind), values(usual))
                text += f" (**{change:+.0%}**)" if clear else " (=)" if len(values(kind)) > 1 else f" ({change:+.0%})"
            cells.append(text)
        return [name] + cells

    path = folder / "machine.json"
    title = json.loads(path.read_text())["cpu_model"] if path.exists() else folder.resolve().name
    head = ["", *(f"Memory {k.index}" for k in kinds)]
    rounds = len(next(iter(usual.rates.values())))
    out = [f"# {title.strip()}: the kinds of memory of the GPU", ""]
    out += table(["Memory", "Flags", ""], [[k.index, k.name, "used by all the other benchmarks" if k is usual else ""] for k in kinds])
    out += [f"Median of {rounds} rounds. In brackets, the change from memory {usual.index}. **Bold**: larger than {SMALLEST:.0%} and than the "
            "noise, as no round of one memory is within the rounds of the other. (=): no clear difference. The CPU always works on its "
            "own memory, not on the one of the GPU: alone, it must not change.", "", "## DRAM, GB/s", ""]
    out += table(head, [line(label(*key), lambda k, key=key: k.rates[key], 1)
                        for key in ((side, *ops) for side in ("gpu", "cpu") for ops in OPS) if key in usual.rates])
    out += ["## In a part of the memory of the GPU", ""]
    windows = [w for w in (2**14, 2**17, 2**20, 2**22, 2**27) if w in usual.curves["read"]]
    for what, name, decimals in (("read", "Read, GB/s", 0), ("write", "Write, GB/s", 0), ("ns", "Latency, ns", 0)):
        out += table([name, *head[1:]], [line(size_text(w), lambda k, w=w: k.curves[what][w], decimals)
                                         for w in windows if all(w in k.curves[what] for k in kinds)])
    plt = pyplot()
    if plt:
        out += ["![The kinds of memory of the GPU](memories.svg)", "",
                "*Dots: median of the rounds; lines through them: from the slowest round to the fastest.*", ""]
        figure(plt, kinds, folder, args.pdf)
    (folder / "memories.md").write_text("\n".join(out))
    print(folder / "memories.md")


if __name__ == "__main__":
    main()
