#!/usr/bin/env python3
"""Draws the machine that uma-bench discovered: who shares what, and who gets how much memory bandwidth.

usage: snapshot.py results/<machine> [--pdf] [--latency] [--out FILE]

Writes NAME_architecture.svg in the same folder, and the caption of the figure in a .txt file next to it. NAME is short, such
as M1u: see SHORT_NAMES. Another machine gets the name of its folder. If the latencies of all the cores were measured, writes
NAME_latency.svg too: the same machine, with the latencies in place of the bandwidths. --latency: only this one. --pdf: also a
PDF of each figure, for LaTeX. --out: a single .svg or .pdf file. Only 'uma-bench inventory' is required: what was not measured
is left out. report.py gives all the measures.

(a) Each cache is under the cores that share it. The numbers on a link are what all the cores of this type, or the GPU,
read (up) and write (down) in the level below. SLC: a system cache, if the curves of 'uma-bench caches' show one. (b) All
the cores and the GPU, alone then at the same time. All of them come from B3 ('uma-bench bandwidth' and 'uma-bench caches').
"""
import argparse
import json
import math
import pathlib
import re
import sys
import xml.etree.ElementTree

from report import CPU, GPU, GPU_LINE, INK, MUTED, RULE, cache_results, device_name, dram_peak, grouped, pyplot, rows, sharers

CPU_FILL, CPU_CACHE, GPU_FILL, GPU_CACHE, MEMORY = "#cfe3f4", "#eef5fb", "#d6eab3", "#f1f8e5", "#e9e9e9"
SHORT_NAMES = {"M1 Ultra": "M1u", "HX 370": "AI370", "165H": "165H", "185H": "185H", "256V": "256V",
               "AGX Orin": "AGX-Orin", "CIX P1": "CIX-P1", "BC-250": "BC-250"}  # for the files
WIDTH = 7.0  # inches, like all the lengths here: the text width of a two-column paper
MARGIN, PART_GAP, GROUP_GAP, GPU_WIDTH = 0.62, 0.16, 0.05, 1.05
CORE_H, CACHE_H, LINK_H = 0.24, 0.19, 0.3


def plain(name):
    return re.sub(r"\((R|TM|tm)\)", "", name).strip()


def size_text(count, estimate=False):
    if not count:
        return "?"
    for unit, name in ((2**20, "M"), (2**10, "K")):
        if count >= unit:
            return f"{'~' if estimate else ''}{count / unit:.1f}".removesuffix(".0") + name
    return f"{count:.0f}"


def rate_text(rate):
    return f"{rate / 1e9:.0f}"


def time_text(ns):
    return f"{ns:.1f}" if ns < 10 else f"{ns:.0f}"


def clock_text(settings, prefix, unit, fallback=0):
    low, high = (float(settings.get(f"{prefix}_{end}_{unit}") or 0) for end in ("min", "max"))
    mhz = high / (1000 if unit == "khz" else 1) or fallback
    return f"{mhz / 1000:.1f} GHz" + (", fixed" if high and low == high else "") if mhz else ""


def l1_sizes(folder):
    """Bytes of the L1 of each CPU: hwloc knows them, machine.json does not."""
    sizes = {}
    if (folder / "topology.xml").exists():
        for cache in xml.etree.ElementTree.parse(folder / "topology.xml").iter("object"):
            if cache.get("type") == "L1Cache":
                mask = int("".join(word.removeprefix("0x").rjust(8, "0") for word in cache.get("cpuset").split(",")), 16)
                sizes.update({cpu: int(cache.get("cache_size")) for cpu in range(mask.bit_length()) if mask >> cpu & 1})
    return sizes


class Part:
    """A type of cores, or the GPU: a column of the figure."""

    def __init__(self, title, clock, color, line, groups=(), l3s=(), dram=None, levels=()):
        self.title, self.clock, self.color, self.line = title, clock, color, line
        self.groups = groups  # cores that share an L2: [(bytes, [[Linux CPUs of a core]...])...]
        self.l3s = l3s        # indices of the L3 caches that these cores use
        self.dram = dram      # {"read": bytes per second, "write": ...}, alone; None: not measured
        self.levels = {level["level"]: level for level in levels}  # lines of cache_levels.csv
        measured = {level["size"] for level in levels} == {"latency"}
        self.no_l2 = measured and "L3" in self.levels and "L2" not in self.levels  # the L3 comes just after the L1
        self.x = self.width = 0
        self.cells = []  # left edge of each core
        self.ns = {}  # latency of each level, and of the "DRAM"

    def rate(self, level):
        if level == "DRAM":
            return self.dram and (self.dram["read"], self.dram["write"])
        return level in self.levels and tuple(self.levels[level][f"{op}_bytes_per_s"] for op in ("read", "write"))


def read_parts(info, alone, levels, shared):
    settings, kinds, parts = info["settings"], info["core_kinds"], []

    def cache_of(level, cpu):
        return next((i for i, c in enumerate(info[level]) if cpu in c["cpus"]), None)

    for kind in kinds:
        name, groups = kind["name"], {}
        cores = [core for core in info["cores"] if set(core) & set(kind["cpus"])]
        for core in cores:
            groups.setdefault((cache_of("l3", core[0]), cache_of("l2", core[0])), []).append(core)
        order = sorted(groups, key=lambda k: [math.inf if v is None else v for v in k])  # those without an L3 come last
        mine = levels.get(f"cpu {name}:0", ())
        together = shared.get(f"cpu {name}", {}).get("L2") if any(level["level"] == "L2" for level in mine) else None
        split = []  # one L2 each. If its size is not declared, those who share it are not known either: the latency tells
        for k in order:
            size = 0 if k[1] is None else info["l2"][k[1]]["bytes"]
            step = min(together, len(groups[k])) if together and not size else len(groups[k])
            split += [(size, groups[k][i:i + step]) for i in range(0, len(groups[k]), step)]
        prefix = "" if len(kinds) == 1 else name + "-"
        parts.append(Part(f"{len(cores)} {prefix}core" + "s" * (len(cores) > 1),
                          clock_text(settings, f"cpu_{name}", "khz", kind["max_mhz"]), CPU, CPU,
                          split,
                          sorted({k[0] for k in groups if k[0] is not None}), alone.get(f"cpu {name}:0"),
                          mine))
    chip = next((g for g in info["gpus"] if g["integrated"]), None)
    if chip:
        mine = levels.get("gpu", ())
        parts.append(Part("GPU", clock_text(settings, "gpu", "mhz"), GPU, GPU_LINE, dram=alone.get("gpu"), levels=mine,
                          l3s=[0] if any(level.get("shared") for level in mine) else ()))
    return parts, chip


def add_latencies(folder, parts, info, system):
    """The latency sweep finds the caches by itself: each one gets the name of the known cache that has about its size."""
    found = grouped(rows(folder, "cache_latency_levels.csv"), "device")
    for part, device in zip(parts, [f"cpu {k['name']}" for k in info["core_kinds"]] + ["gpu"]):
        sizes = {name: level["bytes"] for name, level in part.levels.items() if name != "SLC"}
        if system:
            sizes["SLC"] = system["whole"]
        for level in found.get(device, ()):
            if level["level"] == "DRAM":
                part.ns["DRAM"] = level["ns"]
            elif sizes:
                near = min(sizes, key=lambda name: abs(math.log(sizes[name] / level["bytes"])))
                if 0.5 <= sizes[near] / level["bytes"] <= 2:
                    part.ns.setdefault(near, level["ns"])
        part.ns.update({name: level["ns"] for name, level in part.levels.items() if level.get("ns")})


def place(parts):
    """Gives its columns to each part, with cores as wide as possible."""
    cpus = [p for p in parts if p.groups]
    room = WIDTH - 0.02 - MARGIN - PART_GAP * (len(parts) - 1) - GPU_WIDTH * (len(parts) - len(cpus))
    least = min(0.95, room / max(1, len(cpus)))

    def widths(cell):
        return [max(least, cell * sum(len(g[1]) for g in p.groups) + GROUP_GAP * (len(p.groups) - 1)) for p in cpus]

    cell = 0.42
    while sum(widths(cell)) > room + 1e-6:
        cell -= 0.002
    x = MARGIN
    for p in parts:
        p.x, p.width = x, widths(cell)[cpus.index(p)] if p in cpus else GPU_WIDTH
        x += p.width + PART_GAP
        at = p.x + (p.width - cell * sum(len(g[1]) for g in p.groups) - GROUP_GAP * (len(p.groups) - 1)) / 2
        for _, cores in p.groups:
            p.cells.append([at + i * cell for i in range(len(cores))])
            at += cell * len(cores) + GROUP_GAP
    return cell, x - PART_GAP


def draw_hierarchy(ax, parts, info, chip, l1, cell, right, system, latency):
    from matplotlib.patches import FancyArrowPatch, Rectangle

    renderer = ax.figure.canvas.get_renderer()

    def text(x, y, s, size=7.5, color=INK, room=None, **more):
        t = ax.text(x, y, s, fontsize=size, color=color, va="center", **{"ha": "center", **more})
        while room and size > 4.5 and t.get_window_extent(renderer).width / ax.figure.dpi > room:
            size -= 0.25
            t.set_fontsize(size)

    def box(x, y, w, h, fill, edge, label, known=True, size=6.5):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill if known else "none", ec=edge, lw=0.7, ls="-" if known else (0, (3, 2))))
        text(x + w / 2, y + h / 2, label, size, room=w - 0.04)

    names = [n for n in ("L1", "L2", "L3", "L4") if n in ("L1", "L2") or (n == "L3" and info["l3"]) or
             any(n in p.levels for p in parts)]
    if not l1 and not any("L1" in p.levels for p in parts):
        names.remove("L1")
    if system:
        names.append("SLC")
    tops, y = {}, 0.38 + CORE_H + LINK_H
    for n in names:
        tops[n] = y
        y += CACHE_H + LINK_H
    tops["DRAM"] = y

    text(0, 0.38 + CORE_H / 2, "Cores", ha="left")
    for n in names:
        text(0, tops[n] + CACHE_H / 2, n + ("d" if n == "L1" else ""), ha="left")
    text(0, tops["DRAM"] + CORE_H / 2, "DRAM", ha="left")
    total, peak = sum(d["bytes"] for d in info["memory_modules"]), dram_peak(info)[0]
    box(MARGIN, tops["DRAM"], right - MARGIN, CORE_H, MEMORY, MUTED,
        (f"{total / 2**30:.0f} GB" if total else f"{info['memory_bytes'] / 2**30:.0f} GB usable") +
        (f", {peak / 1e9:.1f} GB/s peak" if peak and not latency else ""), size=7.5)

    if system:  # in front of the DRAM: for everybody, even if a single device shows it
        known = system["size"] == "published"
        box(MARGIN, tops["SLC"], right - MARGIN, CACHE_H, MEMORY, MUTED,
            size_text(system["whole"], not known) + ("" if known else f", seen by {seen_by(system, info)}"), known)

    for i, cache in enumerate(info["l3"]):  # it may span several parts
        columns = [x for p in parts if i in p.l3s for (_, cores), xs in zip(p.groups, p.cells)
                   for core, x in zip(cores, xs) if core[0] in cache["cpus"]]
        if columns:
            seen = [p.levels["L3"] for p in parts if i in p.l3s and "L3" in p.levels]
            found = [max(c["bytes"] for c in seen)] if seen and seen[0]["size"] == "latency" else \
                [c["bytes"] * c["threads"] for c in seen]
            gpu = next((p for p in parts if i in p.l3s and not p.groups), None)
            end = gpu.x + gpu.width if gpu else max(columns) + cell
            box(min(columns), tops["L3"], end - min(columns), CACHE_H, *((MEMORY, MUTED) if gpu else (CPU_CACHE, CPU)),
                size_text(cache["bytes"] or min(found, default=0), not cache["bytes"]), bool(cache["bytes"]))

    for p in parts:
        middle = p.x + p.width / 2
        text(middle, 0.08, p.title, 8.5, fontweight="bold", room=p.width + PART_GAP - 0.04)
        text(middle, 0.23, p.clock, 6.5, MUTED)
        bottoms = [("Cores", 0.38 + CORE_H)]  # of what this part has at each level
        if not p.groups:
            box(p.x, 0.38, p.width, CORE_H, GPU_FILL, p.line, re.sub(r" \([^()]*\)$", "", plain(chip["name"])))
        for (l2, cores), xs in zip(p.groups, p.cells):
            for core, x in zip(cores, xs):
                box(x, 0.38, cell, CORE_H, CPU_FILL, p.line, " ".join(map(str, core)))
                if "L1" in names:
                    known = l1.get(core[0])
                    box(x, tops["L1"], cell, CACHE_H, CPU_CACHE, p.line,
                        size_text(known or p.levels.get("L1", {}).get("bytes"), not known), bool(known), 6)
            if not p.no_l2:
                box(xs[0], tops["L2"], cell * len(cores), CACHE_H, CPU_CACHE, p.line,
                    size_text(l2 or p.levels.get("L2", {}).get("bytes"), not l2), bool(l2))
        for n in names:
            if n == "SLC" or (n == "L3" and p.l3s) or (p.groups and (n == "L1" or (n == "L2" and not p.no_l2))):
                bottoms.append((n, tops[n] + CACHE_H))
            elif not p.groups and n in p.levels:
                box(p.x, tops[n], p.width, CACHE_H, GPU_CACHE, p.line, size_text(p.levels[n]["bytes"], True))
                bottoms.append((n, tops[n] + CACHE_H))
        for (_, start), (n, _) in zip(bottoms, bottoms[1:] + [("DRAM", 0)]):
            end, rate = tops[n], p.ns.get(n) if latency else p.rate(n)
            if not rate:
                ends = [x + cell / 2 for xs in p.cells for x in xs] if n in ("L1", "L2") else \
                    [(xs[0] + xs[-1] + cell) / 2 for xs in p.cells] if n == "L3" or not p.l3s else [middle]
                for x in ends if p.groups else [middle]:  # one line per cache: nothing was measured for them all
                    ax.plot([x, x], [start, end], color=RULE, lw=0.5)
                continue
            if latency:
                ax.add_patch(FancyArrowPatch((middle, end), (middle, start), arrowstyle="-|>,head_length=2.6,head_width=1.3",
                                             mutation_scale=1, shrinkA=1.5, shrinkB=1.5, lw=0.8, color=p.line))
                text(middle + 0.06, end - LINK_H / 2, time_text(rate), 8, ha="left")
                continue
            for x, (a, b) in ((middle - 0.035, (end, start)), (middle + 0.035, (start, end))):
                ax.add_patch(FancyArrowPatch((x, a), (x, b), arrowstyle="-|>,head_length=2.6,head_width=1.3",
                                             mutation_scale=1, shrinkA=1.5, shrinkB=1.5, lw=0.8, color=p.line))
            few = "" if n == "DRAM" or not p.groups or p.levels[n]["threads"] >= sum(len(g[1]) for g in p.groups) else \
                f" ({p.levels[n]['threads']:.0f} cores)"
            text(middle - 0.09, end - LINK_H / 2, rate_text(rate[0]), 8, ha="right")
            text(middle + 0.09, end - LINK_H / 2, rate_text(rate[1]) + few, 8, ha="left")
    if latency:
        text(0, 0.08, "ns per read,", 6.5, MUTED, ha="left")
        text(0, 0.18, "from the core", 6.5, MUTED, ha="left")
    elif any(p.rate(n) for p in parts for n in [*names, "DRAM"]):
        text(0, 0.08, "GB/s", 6.5, MUTED, ha="left")
        for x, a, b, s in ((0.03, 0.29, 0.17, "read"), (0.29, 0.17, 0.29, "write")):
            ax.add_patch(FancyArrowPatch((x, a), (x, b), arrowstyle="-|>,head_length=2.6,head_width=1.3", mutation_scale=1,
                                         shrinkA=0, shrinkB=0, lw=0.8, color=MUTED))
            text(x + 0.04, 0.23, s, 6, MUTED, ha="left")


def seen_by(system, info):
    name = device_name(system["device"], len(info["core_kinds"]) == 1)
    return name if name[0].isdigit() else f"the {name}"


def draw_sharing(ax, mixes, alone, peak):
    from matplotlib.patches import Patch

    both = {(m["cpu_op"], m["gpu_op"]): (m["cpu_bytes_per_s"], m["gpu_bytes_per_s"]) for m in mixes}
    lines, y = [], 0.0  # position, label, CPU, GPU
    for op, does in (("read", "reads"), ("write", "writes"), ("copy", "copies")):
        lines += [(y, f"CPU {does} alone", alone[mixes[0]["device"]][op], 0), (y + 1, f"GPU {does} alone", 0, alone["gpu"][op]),
                  (y + 2, f"both {op}", *both[op, op])]
        y += 3.6
    lines += [(y, "CPU reads, GPU writes", *both["read", "write"]), (y + 1, "CPU writes, GPU reads", *both["write", "read"])]
    top = max([peak or 0] + [c + g for _, _, c, g in lines]) / 1e9
    for y, _, cpu, gpu in lines:
        for start, rate, color, ink in ((0, cpu, CPU, "white"), (cpu, gpu, GPU, INK)):
            if rate:
                ax.barh(y, rate / 1e9, 0.78, start / 1e9, color=color, ec="white", lw=0.6)
                if rate / 1e9 > 0.035 * top:
                    ax.text((start + rate / 2) / 1e9, y, rate_text(rate), color=ink, fontsize=7, ha="center",
                            va="center")
        if cpu and gpu:
            ax.text((cpu + gpu) / 1e9 + 0.008 * top, y, rate_text(cpu + gpu), fontsize=7, va="center",
                    bbox={"fc": "white", "ec": "none", "pad": 0.4})
    if peak:
        ax.axvline(peak / 1e9, color=INK, lw=0.7, ls=(0, (4, 2)))
        ax.annotate("peak", (peak / 1e9, 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                    ha="center", fontsize=6.5, color=MUTED)
    ax.set_yticks([line[0] for line in lines], [line[1] for line in lines], fontsize=7.5)
    ax.set_ylim(lines[-1][0] + 0.6, -0.6)
    ax.set_xlim(0, top * 1.06)
    ax.set_xlabel("GB/s")
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    ax.legend([Patch(fc=CPU), Patch(fc=GPU)], ["all the cores", "GPU"], loc="lower left", bbox_to_anchor=(0, 1), ncols=2,
              frameon=False, fontsize=7.5, handlelength=0.8, handleheight=0.8, handletextpad=0.4, columnspacing=1.2,
              borderaxespad=0.1)


def caption(info, parts, chip, mixes, measured, system, latency):
    text = [f"{plain(info['cpu_model']) or info['name']}. {'' if latency else '(a) '}Caches and memory, each one under the cores " +
            "that share it. " +
            "The small numbers in the cores are those of Linux" +
            (" (two numbers: two threads of one core)." if any(len(c) > 1 for c in info["cores"]) else ".")]
    if latency:
        text.append("On the links: time, in ns, of a read that finds its data in the level below. It is the whole time that the core "
                    "waits, not the one between the two levels. A single core works, or a single thread of the GPU. The place of each "
                    "read depends on the previous one, at random: two reads cannot overlap.")
    elif any(p.dram for p in parts):
        text.append("On the links: GB/s that all the cores of this type, or the GPU, read (up) and write (down) in the level "
                    "below when they work alone.")
    if measured:
        if not latency:
            text.append("In a cache, each core works on its own data; the threads of the GPU share the same.")
        if any(level["size"] != "declared" for p in parts for level in p.levels.values()):
            by_latency = any(level["size"] == "latency" for p in parts for level in p.levels.values())
            text.append(f"~: size estimated from where the {'latency grows' if by_latency else 'bandwidth falls'}.")
    if system and not system["device"]:
        text.append("SLC: the system cache, with its published size. The search for hidden caches did not find it: its bandwidth is not given.")
    elif system:
        who = seen_by(system, info)
        if system["size"] == "published":
            text.append(f"SLC: the system cache, with its published size. The bandwidth of {who} falls near this size.")
        else:
            text.append("SLC: a possible system cache, which nothing declares. Its place and its size are guessed from the last fall "
                        f"of the bandwidth of {who}." +
                        (" It may also be a cache of the GPU itself." if system["device"] == "gpu" else ""))
    if any(not c["bytes"] for c in info["l2"] + info["l3"]):
        text.append("Dashed: the firmware declares neither the size of these caches nor, reliably, who shares them.")
    if mixes:
        text.append("(b) All the cores and the GPU, alone then at the same time. A copy counts the bytes read and the bytes written.")
    if dram_peak(info)[1] and not latency:
        text.append("The peak of the DRAM is the published one: the firmware does not declare it.")
    if any(p.dram for p in parts) and not latency:
        text.append("Bandwidths are those of the program: the DRAM may move more, as a CPU may read a line before writing it.")
    shared = next((p.levels["L3"] for p in parts if not p.groups and p.l3s), None)
    if shared:
        text.append("Nothing declares that the GPU uses the L3 of the CPU: this is deduced from its bandwidth and its latency, which "
                    "change near the size of the L3." + (" Its latency there is the one in HOST_CACHED memory: in the usual "
                    "memory, used for the rest of the figure, it does not show this cache." if latency and shared["ns"] else ""))
    elif chip and info["l3"]:
        text.append("Whether the GPU uses the L3 was not measured.")
    others = [plain(g["name"]) for g in info["gpus"] if g is not chip]
    if others:
        text.append("Not shown: " + ", ".join(others) + ".")
    return " ".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="snapshot.py results/<machine> [--pdf] [--latency] [--out FILE]")
    parser.add_argument("folder", type=pathlib.Path, help="a results folder of uma-bench")
    parser.add_argument("--out", type=pathlib.Path, help="a single .svg or .pdf file")
    parser.add_argument("--latency", action="store_true", help="only the figure with the latencies")
    parser.add_argument("--pdf", action="store_true", help="also a PDF of each figure")
    args = parser.parse_args()
    folder = args.folder
    if not (folder / "machine.json").exists():
        sys.exit(f"{folder}/machine.json is missing: run 'uma-bench inventory' first")
    if args.out and args.out.suffix not in (".svg", ".pdf"):
        sys.exit(f"{args.out}: the name must end with .svg or .pdf")
    info = json.loads((folder / "machine.json").read_text())
    if "cores" not in info:
        sys.exit(f"{folder}/machine.json comes from an older version: run 'uma-bench inventory' again")
    plt = pyplot()
    if not plt:
        sys.exit("snapshot.py needs matplotlib")

    alone = {}
    for b in rows(folder, "bandwidth_alone.csv"):
        alone.setdefault(b["device"], {})[b["op"]] = b["bytes_per_s"]
    levels, _, system = cache_results(folder, info)
    levels = grouped(levels + ([system] if system else []), "device")
    for kind in info["core_kinds"]:  # those that use the only L3, although the firmware does not say so
        found = any(level["level"] == "L3" and level["size"] == "latency" for level in levels.get(f"cpu {kind['name']}:0", ()))
        if found and len(info["l3"]) == 1 and not set(kind["cpus"]) & set(info["l3"][0]["cpus"]):
            info["l3"][0]["cpus"] += kind["cpus"]
    mixes = rows(folder, "bandwidth_together.csv")
    # With --pair-all the figure must use the same CPU placement for solo and paired rates.
    if mixes:
        placement = next((m["device"] for m in mixes if m["device"] == "cpu all:0"), mixes[-1]["device"])
        mixes = [m for m in mixes if m["device"] == placement]
    for found, command in ((alone, "bandwidth"), (levels, "caches")):
        if not found:
            print(f"not measured, left out: run 'uma-bench {command}'", file=sys.stderr)
    parts, chip = read_parts(info, alone, levels, sharers(folder, info))
    cell, right = place(parts)

    add_latencies(folder, parts, info, system)
    all_ns = all("DRAM" in p.ns for p in parts if p.groups)
    if args.latency and not all_ns:
        sys.exit("the latencies of all the cores are needed: run 'uma-bench caches --latency'")
    short = next((s for part, s in SHORT_NAMES.items() if part in info["cpu_model"]), folder.resolve().name)
    for latency in [True] if args.latency else [False, True] if all_ns and not args.out else [False]:
        fig = draw(plt, info, parts, chip, l1_sizes(folder), cell, right, system, latency, () if latency else mixes, alone)
        name = folder / f"{short}_{'latency' if latency else 'architecture'}"
        files = [args.out] if args.out else [name.with_suffix(end) for end in (".svg", ".pdf")[:1 + args.pdf]]
        for f in files:
            fig.savefig(f, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        note = files[0].with_suffix(".txt")
        note.write_text(caption(info, parts, chip, () if latency else mixes, bool(levels), system, latency) + "\n")
        print(*files, note, sep="\n")


def draw(plt, info, parts, chip, l1, cell, right, system, latency, mixes, alone):
    rows_drawn = 2 + bool(info["l3"] or any("L3" in p.levels for p in parts)) + any("L4" in p.levels for p in parts) + bool(system)
    high = 0.38 + CORE_H + rows_drawn * (CACHE_H + LINK_H) + LINK_H + CORE_H + 0.03
    low = 2.42 if mixes else 0
    title = 0.24
    fig = plt.figure(figsize=(WIDTH, title + high + low))
    whole = title + high + low
    fig.text(0, 1 - 0.09 / whole, ("(a)  " if mixes else "") + (plain(info["cpu_model"]) or info["name"]), fontsize=9,
             va="center")
    ax = fig.add_axes([0, low / whole, 1, high / whole])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(high, 0)
    ax.axis("off")
    draw_hierarchy(ax, parts, info, chip, l1, cell, right, system, latency)
    if mixes:
        lower = fig.add_axes([1.38 / WIDTH, 0.36 / whole, (right - 1.38) / WIDTH, (low - 0.36 - 0.36) / whole])
        draw_sharing(lower, mixes, alone, dram_peak(info)[0])
        fig.text(0, (low - 0.25) / whole, "(b)", fontsize=9, va="center")
    return fig


if __name__ == "__main__":
    main()
