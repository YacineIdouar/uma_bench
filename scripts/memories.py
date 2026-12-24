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

SAME, OTHER = "#76b900", "#d9600f"  # in the figure: like the usual memory, or not
VISIBLE = 0.10  # the change that gives the second colour
SMALLEST = 0.03  # a smaller difference is not worth a word, even if it is larger than the noise
OPS = [("none", "read"), ("none", "write"), ("none", "copy"), ("read", "none"), ("write", "none"), ("copy", "none"),
       ("read", "read"), ("write", "write"), ("copy", "copy"), ("read", "write"), ("write", "read")]


class Kind:
    """A kind of memory, and everything that was measured on it: {what: [one value per round]}."""

    def __init__(self, line, folder):
        self.index, self.usual = int(line["memory"]), bool(line["usual"])
        self.flags = [] if line["flags"] == "none" else line["flags"].split("|")
        self.uncached = "DEVICE_UNCACHED_AMD" in self.flags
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

    @property
    def common(self):  # the flags that all the vendors have
        return [f for f in self.flags if not f.endswith("_AMD")]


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


def figure(plt, kinds, usual, folder, pdf):
    """A row for each kind of memory, a column for each question."""
    from matplotlib.patches import Patch

    cache, dram = 2**20, max(usual.curves["ns"])
    questions = [("Reads in the caches", f"{size_text(cache)}, GB/s", lambda k: k.curves["read"][cache]),
                 ("Reads in the DRAM", "GB/s", lambda k: k.rates["gpu", "none", "read"]),
                 ("Writes in the DRAM", "GB/s", lambda k: k.rates["gpu", "none", "write"]),
                 ("Latency of the DRAM", "ns, lower is better", lambda k: k.curves["ns"][dram])]
    # the usual memory first, then the others in the same order in both groups
    kinds = sorted(kinds, key=lambda k: (k.uncached, k.common != usual.common, k.index))
    split = any(k.uncached for k in kinds)
    places, titles, y = [], [], 0.
    for i, kind in enumerate(kinds):
        if split and (i == 0 or kind.uncached != kinds[i - 1].uncached):
            y += 0.35 if i else 0
            titles.append((y, "Not cached by the GPU (AMD only)" if kind.uncached else "Cached by the GPU"))
            y += 0.85
        places.append(y)
        y += 1

    height = 0.3 * y + 0.75
    fig, axes = plt.subplots(1, len(questions), figsize=(7, height), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.995, top=1 - 0.68 / height, bottom=0.02 / height, wspace=0.12)
    for i, (ax, (title, unit, values)) in enumerate(zip(axes, questions)):
        middle = [statistics.median(values(k)) for k in kinds]
        for kind, at, value in zip(kinds, places, middle):
            change, clear = differs(values(kind), values(usual))
            other = kind is not usual and clear and abs(change) >= VISIBLE
            ax.barh(at, value, height=0.62, color=OTHER if other else SAME, lw=0)
            ax.text(value + 0.03 * max(middle), at, f"{value:.0f}", va="center", fontsize=8,
                    fontweight="bold" if other else "normal")
        ax.set_xlim(0, 1.3 * max(middle))
        ax.set_ylim(y - 0.5, -0.5)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"({'abcd'[i]}) {title}\n     {unit}", loc="left", fontsize=8)
    names = []
    for kind in kinds:
        lines = [", ".join(kind.common[n:n + 2]) for n in range(0, len(kind.common), 2)] or ["no flag"]
        names.append(",\n".join(lines) + (" (usual)" if kind is usual else ""))
    axes[0].set_yticks(places, names, fontsize=7)
    for at, text in titles:
        axes[0].text(-0.02, at, text, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=8, fontweight="bold")
    fig.legend([Patch(color=SAME), Patch(color=OTHER)],
               ["like the usual memory, used in all the other figures", f"more than {VISIBLE:.0%} away from it"], loc="upper left",
               bbox_to_anchor=(0, 1), frameon=False, fontsize=8, ncols=2, handlelength=1, borderaxespad=0)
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
                f"*What the GPU gets alone, median of the rounds. Orange: more than {VISIBLE:.0%} away from the usual memory, and more than the noise.*", ""]
        figure(plt, kinds, usual, folder, args.pdf)
    (folder / "memories.md").write_text("\n".join(out))
    print(folder / "memories.md")


if __name__ == "__main__":
    main()
