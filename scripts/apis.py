#!/usr/bin/env python3
"""Compares Vulkan with the API of the vendor (CUDA, HIP or SYCL) on the same GPU, memory by memory.

usage: apis.py results/<machine> [--pdf]

Needs the results of 'uma-bench memory' and 'uma-bench memory --api cuda' (or hip, or sycl), which go to results/<machine> and
results/<machine>/cuda. With 'uma-bench inventory' too, for both: the messages between the CPU and the GPU.
Writes apis.svg and apis.md in results/<machine>. --pdf: also a PDF of the figure, for LaTeX.
"""
import argparse
import json
import pathlib
import statistics
import sys

from memories import Kind, differs
from report import GPU, MUTED, pyplot, rows, size_text, table

NAMES = {"vulkan": "Vulkan", "cuda": "CUDA", "hip": "HIP", "sycl": "SYCL"}
VENDOR = "#6a51a3"  # the vendor's API, beside the green of Vulkan
CACHE, DRAM = 2**20, 2**27  # bytes: windows of the two latencies and of the reads in the caches


def gpu_of(folder):
    """What tells which GPU was measured: its render node, or its PCI address. None: not known."""
    path = folder / "memory_settings.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    if "gpu" in settings:
        return settings.get("gpu_pci") or settings.get("gpu_render_node")
    path = folder / "machine.json"  # results of an older version, which always took the first integrated GPU
    gpus = json.loads(path.read_text())["gpus"] if path.exists() else []
    return next((g.get("pci") or g["render_node"] for g in gpus if g["integrated"]), None)


class Memory:
    """A kind of memory of an API, with what is compared."""

    def __init__(self, api, folder, line, messages):
        self.api, self.kind = api, Kind(line, folder)
        self.vulkan = line.get("vulkan") or line["flags"]
        self.call = line["flags"] if api != "vulkan" else "Vulkan"
        curves, rates = self.kind.curves, self.kind.rates
        self.values = {"cache": curves["read"].get(CACHE), "read": rates.get(("gpu", "none", "read")),
                       "write": rates.get(("gpu", "none", "write")), "ns": curves["ns"].get(DRAM)}
        answer = messages.get(line["flags"])
        self.message = None if answer is None else answer["ns"] or "no answer"  # None: not tried, the CPU cannot use it


def load(api, folder):
    messages = {r["flags"]: r for r in rows(folder, "neighbours_gpu_memories.csv")}
    return [Memory(api, folder, line, messages) for line in rows(folder, "memory_types.csv")]


def flag_text(vulkan, group):
    """The title of a group. Only the Vulkan drivers of AMD have flags for a memory that the GPU does not cache."""
    if vulkan == "none":
        return "No flag: the memory of the computer, for the GPU only"
    flags = vulkan.split("|")
    if all(m.api in ("cuda", "sycl") for m in group) and any(f.endswith("_AMD") for f in flags):
        flags = [f for f in flags if not f.endswith("_AMD")] + ["not cached by the GPU (no Vulkan flag for it here)"]
    return ", ".join(flags)


def figure(plt, groups, folder, pdf):
    from matplotlib.patches import Patch

    columns = [("cache", f"Reads in {size_text(CACHE)}\n     GB/s"), ("read", "Reads, DRAM\n     GB/s"),
               ("write", "Writes, DRAM\n     GB/s"), ("ns", "Latency, DRAM\n     ns, lower is better"),
               ("message", "Message, CPU-GPU\n     ns, lower is better")]
    if all(m.message is None for g in groups.values() for m in g):
        columns.pop()
    places, titles, y = [], [], 0.
    for vulkan, group in groups.items():
        titles.append((y, flag_text(vulkan, group)))
        y += 0.85
        for m in group:
            places.append((y, m))
            y += 0.8
        y += 0.35
    height = 0.27 * y + 0.75
    fig, axes = plt.subplots(1, len(columns), figsize=(7, height), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.995, top=1 - 0.7 / height, bottom=0.02 / height, wspace=0.12)
    for i, (ax, (what, title)) in enumerate(zip(axes, columns)):
        def value(m):
            if what == "message":
                return m.message
            return statistics.median(m.values[what]) if m.values[what] else None

        largest = max((v for _, m in places if isinstance(v := value(m), float)), default=1.)
        for at, m in places:
            v = value(m)
            if isinstance(v, float):
                ax.barh(at, v, height=0.6, color=GPU if m.api == "vulkan" else VENDOR, lw=0)
                ax.text(v + 0.03 * largest, at, f"{v:.0f}", va="center", fontsize=8)
            else:
                ax.text(0.03 * largest, at, v or "–", va="center", fontsize=7, color=MUTED)
        ax.set_xlim(0, 1.35 * largest)
        ax.set_ylim(y - 0.6, -0.6)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"({'abcde'[i]}) {title}", loc="left", fontsize=8)
    axes[0].set_yticks([at for at, _ in places], [m.call.replace("(", "\n(") if len(m.call) > 30 else m.call for _, m in places],
                       fontsize=7)
    for at, title in titles:  # over the bars, where there is nothing
        fig.text(0.002, 0, title, transform=axes[0].get_yaxis_transform(), va="center", fontsize=7.5,
                 fontweight="bold").set_position((-0.24 / axes[0].get_position().width, at))
    present = [a for a in NAMES if any(m.api == a for _, m in places)]
    fig.legend([Patch(color=GPU), Patch(color=VENDOR)], ["Vulkan", " and ".join(NAMES[a] for a in present if a != "vulkan")],
               loc="upper left", bbox_to_anchor=(0, 1), frameon=False, fontsize=8, ncols=2, handlelength=1, borderaxespad=0)
    for end in ("svg", "pdf")[:1 + pdf]:
        fig.savefig(folder / f"apis.{end}", bbox_inches="tight", pad_inches=0.04)
        print(folder / f"apis.{end}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="apis.py results/<machine> [--pdf]")
    parser.add_argument("folder", type=pathlib.Path, help="a results folder of uma-bench")
    parser.add_argument("--pdf", action="store_true", help="also a PDF of the figure")
    args = parser.parse_args()
    folder = args.folder
    memories = load("vulkan", folder)
    if not memories:
        sys.exit(f"{folder}/memory_types.csv is missing: run 'uma-bench memory' first")
    for api in list(NAMES)[1:]:
        found = load(api, folder / api)
        if found and (not gpu_of(folder / api) or not gpu_of(folder)):
            print(f"{NAMES[api]} left out because the physical GPU identity is unknown")
        elif found and gpu_of(folder / api) != gpu_of(folder):
            print(f"{NAMES[api]} left out: it measured another GPU ({gpu_of(folder / api)}) than Vulkan ({gpu_of(folder)})")
        else:
            memories += found
    if all(m.api == "vulkan" for m in memories):
        sys.exit(f"nothing to compare: run 'uma-bench memory --api cuda' (or hip, or sycl) on this machine first")

    groups = {}  # the Vulkan memories in their order, each one followed by what does the same with the other API
    for m in memories:
        groups.setdefault(m.vulkan, []).append(m)

    path = folder / "machine.json"
    title = json.loads(path.read_text())["cpu_model"].strip() if path.exists() else folder.resolve().name
    path = folder / "memory_settings.json"
    gpu = json.loads(path.read_text()).get("gpu") if path.exists() else None
    title += f", {gpu}" if gpu else ""
    out = [f"# {title}: Vulkan and the API of the vendor", "",
           "Each group is a kind of memory: the flags of Vulkan, then what does the same with the other API. In brackets, the change "
           "from Vulkan: **bold** if it is larger than the noise. A dash: not measured, or the CPU cannot use this memory.", ""]
    lines = []
    for vulkan, group in groups.items():
        first = group[0] if group[0].api == "vulkan" else None
        for m in group:
            cells = []
            for what in ("cache", "read", "write", "ns"):
                values, usual = m.values[what], first and first.values[what]
                text = f"{statistics.median(values):.0f}" if values else "–"
                if values and usual and m is not first:
                    change, clear = differs(values, usual)
                    text += f" (**{change:+.0%}**)" if clear else f" ({change:+.0%})"
                cells.append(text)
            cells.append(f"{m.message:.0f}" if isinstance(m.message, float) else m.message or "–")
            lines.append([flag_text(vulkan, group) if m is group[0] else "", NAMES[m.api], m.call if m.api != "vulkan" else "", *cells])
    out += table(["Vulkan flags", "API", "Call", f"Reads in {size_text(CACHE)}, GB/s", "DRAM reads, GB/s", "DRAM writes, GB/s",
                  f"Latency in {size_text(DRAM)}, ns", "Message, ns"], lines)
    plt = pyplot()
    if plt:
        out += ["![Vulkan and the API of the vendor](apis.svg)", ""]
        figure(plt, groups, folder, args.pdf)
    (folder / "apis.md").write_text("\n".join(out))
    print(folder / "apis.md")


if __name__ == "__main__":
    main()
