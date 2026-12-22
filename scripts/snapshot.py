#!/usr/bin/env python3
"""Draws the machine that uma-bench discovered: who shares what, and who gets how much memory bandwidth.

usage: snapshot.py results/<machine> [--out FILE]

Writes architecture.svg and architecture.png in the same folder, or FILE (.svg, .png or .pdf). Only 'uma-bench inventory'
is required: what was not measured is left out. The picture stays simple on purpose: report.py gives all the measures.

The thickness of a pipe is the DRAM traffic of that part of the chip when it copies memory alone (B1). The bar in the DRAM
is what the fastest cores and the GPU get when they copy at the same time (B2, long run).
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

from report import CPU, GPU, INK, MUTED, SURFACE, grouped, pyplot, rows

CPU_FILL, CPU_EDGE, GPU_FILL, GPU_EDGE = "#eaf3fe", "#9dc8f7", "#fdeadf", "#f6ab85"
CORE, CACHE, CACHE_EDGE, TRACK = "#9dc8f7", "#f1f1f1", "#cfcfcf", "#e4e4e4"
LONG_NAMES = {"LPE": "low-power E"}
CELL, GAP, PAD = 0.4, 0.05, 0.16  # inches, like all the lengths here: side of a core, space between two, margin in a box
PIPE = 0.8                        # thickness of a pipe that would carry the peak of the DRAM


class Canvas:
    """Boxes and texts placed in inches from the top left corner. A text that is too wide gets smaller."""

    def __init__(self, plt):
        self.plt, self.items = plt, []

    def box(self, x, y, w, h, fill, edge="none", rounding=0.06):
        self.items.append(("box", x, y, w, h, fill, edge, rounding))

    def text(self, x, y, text, size=10, color=INK, bold=False, align="left", room=None):
        self.items.append(("text", x, y, text, size, color, bold, align, room))

    def save(self, files, w, h):
        from matplotlib.patches import FancyBboxPatch

        fig = self.plt.figure(figsize=(w, h), dpi=170)  # texts do not have quite the same width at another resolution
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis("off")
        renderer = fig.canvas.get_renderer()
        for order, (kind, x, y, *a) in enumerate(self.items):
            if kind == "box":
                bw, bh, fill, edge, r = a
                r = min(r, bw / 2, bh / 2)
                ax.add_patch(FancyBboxPatch((x + r, y + r), bw - 2 * r, bh - 2 * r, boxstyle=f"round,pad={r}", fc=fill,
                                            ec=edge, lw=1, zorder=order))
            else:
                text, size, color, bold, align, room = a
                t = ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center", zorder=order,
                            fontweight="bold" if bold else "normal")
                while room and size > 6 and t.get_window_extent(renderer).width / fig.dpi > room:
                    size -= 0.25
                    t.set_fontsize(size)
        for f in files:
            fig.savefig(f)
        self.plt.close(fig)


def size_text(count):
    for unit, name in ((2**30, "GB"), (2**20, "MB"), (2**10, "KB")):
        if count >= unit:
            return f"{count / unit:.0f} {name}"
    return f"{count} B"


def clock_text(low_mhz, high_mhz, fallback=0):
    low, high = float(low_mhz or 0), float(high_mhz or fallback or 0)
    if not high:
        return ""
    return ("fixed at " if low == high else "up to ") + f"{high / 1000:.1f} GHz"


def plain(name):
    return re.sub(r"\((R|TM|tm)\)", "", name)


def gb(rate):
    return f"{rate / 1e9:.0f}"


class Part:
    """A type of cores or the GPU: a box at the top of the picture, with its pipe to the memory."""

    def __init__(self, title, name, clock, copy, color, groups=(), l3s=()):
        self.title, self.name, self.clock, self.color = title, name, clock, color
        self.groups = groups  # cores that share an L2: (size of the L2 or None, [[Linux CPUs of a core]...])
        self.l3s = l3s        # indices of the L3 caches that these cores use
        self.rate = (copy["counted_read"] + copy["counted_write"]) / copy["seconds"] if copy else None
        self.x = 0
        self.width = max(2.5, sum(map(self.group_width, groups)) + 0.1 * (len(groups) - 1) + 2 * PAD)

    @staticmethod
    def shape(group):  # columns and rows of cores
        n = len(group[1])
        return (n, 1) if n <= 4 else ((n + 1) // 2, 2)

    @classmethod
    def group_width(cls, group):
        columns = cls.shape(group)[0]
        return max(columns * CELL + (columns - 1) * GAP + 0.12, 0.58)


def read_parts(folder, info, traffic):
    settings, kinds, parts = info["settings"], info["core_kinds"], []

    def copy_of(device):
        return next((r for r in traffic.get(device, []) if r["op"] == "copy"), None)

    def cache_of(level, cpu):
        return next((i for i, c in enumerate(info[level]) if cpu in c["cpus"]), None)

    for kind in kinds:
        name, groups = kind["name"], {}
        cores = [core for core in info["cores"] if set(core) & set(kind["cpus"])]
        for core in cores:
            l2 = cache_of("l2", core[0])
            groups.setdefault((cache_of("l3", core[0]), l2, core[0] if l2 is None else 0), []).append(core)
        order = sorted(groups, key=lambda k: [-1 if v is None else v for v in k])
        title = "" if len(kinds) == 1 else LONG_NAMES.get(name, name) + "-"
        parts.append(Part(f"{len(cores)} {title}core" + "s" * (len(cores) > 1), title + "cores" if title else "CPU",
                          clock_text(settings.get(f"cpu_{name}_min_khz", 0) and float(settings[f"cpu_{name}_min_khz"]) / 1e3,
                                     settings.get(f"cpu_{name}_max_khz", 0) and float(settings[f"cpu_{name}_max_khz"]) / 1e3,
                                     kind["max_mhz"]),
                          copy_of(f"cpu {name}:0"), CPU,
                          [(None if k[1] is None else info["l2"][k[1]]["bytes"], groups[k]) for k in order],
                          sorted({k[0] for k in groups if k[0] is not None})))
    chip = next((g for g in info["gpus"] if g["integrated"]), None)
    if chip:
        parts.append(Part("GPU", "GPU", clock_text(settings.get("gpu_min_mhz"), settings.get("gpu_max_mhz")),
                          copy_of("gpu"), GPU))
        parts[-1].model = plain(chip["name"])
    return parts, chip


def draw(c, folder):
    info = json.loads((folder / "machine.json").read_text())
    if "cores" not in info:
        sys.exit(f"{folder}/machine.json comes from an older version: run 'uma-bench inventory' again")
    traffic = grouped(rows(folder, "counters.csv"), "device")
    parts, chip = read_parts(folder, info, traffic)
    peak = info["dram_peak_bytes_per_s"]

    # what the first type of cores and the GPU get together, as DRAM traffic: see "read before write" in B1
    together = []
    drift = [d for d in rows(folder, "settle_drift.csv")[1:] if d["cpu_bytes_per_s"] and d["gpu_bytes_per_s"]]
    if drift and chip:
        copy = next((r for r in traffic.get(f"cpu {info['core_kinds'][0]['name']}:0", []) if r["op"] == "copy"), None)
        per_byte = (copy["counted_read"] + copy["counted_write"]) / copy["bytes"] if copy else 1.0
        together = [(parts[0], per_byte * statistics.mean(d["cpu_bytes_per_s"] for d in drift)),
                    (parts[-1], statistics.mean(d["gpu_bytes_per_s"] for d in drift))]
    full = peak or max([p.rate for p in parts if p.rate] + [sum(rate for _, rate in together)] + [1.0])

    left = x = 0.35
    for p in parts:
        p.x = x
        x += p.width + 0.2
    right = max(x - 0.2, left + 7.5)
    room = right - left

    # title, and what there is to remember
    c.text(left, 0.42, plain(info["cpu_model"]) or info["name"], 19, bold=True, room=room)
    message = "Who shares what on the way to the memory"
    if together and all(p.rate for p, _ in together):
        (cpu, _), (gpu, _) = together
        message = (f"Copying memory, the {cpu.name} alone reach {gb(cpu.rate)} GB/s and the GPU {gb(gpu.rate)}. "
                   f"Together, they share {gb(sum(rate for _, rate in together))}.")
    c.text(left, 0.84, message, 12, room=room)

    # the cores and the GPU
    top = 1.2
    l2_y = top + 0.88
    lines = max([p.shape(g)[1] for p in parts for g in p.groups] or [1])
    cells_h = lines * CELL + (lines - 1) * GAP
    bottom = l2_y + 0.06 + cells_h + 0.36 + PAD
    l3_y, l3_h = bottom + 0.12, 0.42 if info["l3"] else 0
    pipe_end = l3_y + l3_h + 1.0
    for p in parts:
        is_gpu = p.color == GPU
        c.box(p.x, top, p.width, bottom - top, GPU_FILL if is_gpu else CPU_FILL, GPU_EDGE if is_gpu else CPU_EDGE, 0.1)
        inner = p.width - 2 * PAD
        c.text(p.x + PAD, top + 0.28, p.title, 14, bold=True, room=inner)
        c.text(p.x + PAD, top + 0.58, p.clock, 10, MUTED, room=inner)
        if is_gpu:
            c.text(p.x + PAD, l2_y + 0.06 + CELL / 2, p.model, 10, room=inner)
        gx = p.x + (p.width - sum(map(p.group_width, p.groups)) - 0.1 * (len(p.groups) - 1)) / 2
        for group in p.groups:
            l2, cores = group
            w, (columns, _) = p.group_width(group), p.shape(group)
            c.box(gx, l2_y, w, cells_h + 0.42, SURFACE, CACHE_EDGE)
            start = gx + (w - columns * CELL - (columns - 1) * GAP) / 2
            for i, core in enumerate(cores):
                cx, cy = start + i % columns * (CELL + GAP), l2_y + 0.06 + i // columns * (CELL + GAP)
                c.box(cx, cy, CELL, CELL, CORE)
                c.text(cx + CELL / 2, cy + CELL / 2, " ".join(map(str, core)), 9, align="center", room=CELL - 0.04)
            c.text(gx + w / 2, l2_y + cells_h + 0.24, "L2 ?" if l2 is None else f"L2 {size_text(l2)}", 9, align="center",
                   room=w - 0.06)
            gx += w + 0.1

    # the L3 caches, under the cores that use them
    for i, cache in enumerate(info["l3"]):
        users = [p for p in parts if i in p.l3s]
        if not users:
            continue
        first, last = users[0], users[-1]
        step = first.width / len(first.l3s)
        x0 = first.x + first.l3s.index(i) * step
        x1 = last.x + last.width if last is not first else x0 + step - (0.08 if i != first.l3s[-1] else 0)
        c.box(x0, l3_y, x1 - x0, l3_h, CACHE, CACHE_EDGE)
        shared = ", shared by the " + " and the ".join(p.name for p in users) if len(users) > 1 else ""
        c.text((x0 + x1) / 2, l3_y + l3_h / 2, f"L3 {size_text(cache['bytes'])}{shared}", 11, align="center",
               room=x1 - x0 - 0.1)

    # the pipes
    for p in parts:
        begin = l3_y + l3_h if p.l3s else bottom
        thick = PIPE * p.rate / full if p.rate else 0.04
        px = p.x + p.width / 2 - ((thick + 1.15) / 2 if p.rate else 0)
        if len(p.l3s) > 1:  # the traffic of all these caches goes into the same pipe
            c.box(p.x, begin + 0.06, p.width, 0.05, p.color if p.rate else MUTED, rounding=0)
            begin += 0.06
        c.box(px, begin, thick, pipe_end - begin, p.color if p.rate else MUTED, rounding=0)
        if p.rate:
            middle = (l3_y + l3_h + pipe_end) / 2
            c.text(px + thick + 0.12, middle - 0.1, f"{gb(p.rate)} GB/s", 15, bold=True)
            c.text(px + thick + 0.12, middle + 0.17, "copying alone", 9.5, MUTED)

    # the memory
    dram_h = 1.62 if together else 0.6
    c.box(left, pipe_end, room, dram_h, CACHE, CACHE_EDGE, 0.1)
    total = sum(d["bytes"] for d in info["memory_modules"]) or info["memory_bytes"]
    c.text(left + PAD, pipe_end + 0.3, f"DRAM {size_text(total)}", 14, bold=True)
    if peak:
        c.text(right - PAD, pipe_end + 0.3, f"{peak / 1e9:.1f} GB/s at most", 11, align="right")
    if together:
        track, bar_y, bx = room - 2 * PAD, pipe_end + 0.86, left + PAD
        c.text(bx, pipe_end + 0.66, f"{together[0][0].name} and GPU copying together", 10, MUTED)
        if peak:
            c.box(bx, bar_y, track, 0.28, TRACK, rounding=0)
        for p, rate in together:
            w = track * rate / full
            c.box(bx, bar_y, w - 0.03, 0.28, p.color, rounding=0)
            c.text(bx, bar_y + 0.45, f"{p.name} {gb(rate)} GB/s", 11, bold=True)
            bx += w
        if peak:
            c.text(right - PAD, bar_y + 0.45, f"{1 - sum(rate for _, rate in together) / peak:.0%} unused", 10, MUTED,
                   align="right")

    # small print
    notes = ["Small squares: cores, with their Linux CPU numbers" +
             (" (two numbers: two threads of one core)." if any(len(core) > 1 for core in info["cores"]) else ".")]
    if any(p.rate for p in parts):
        notes[0] += " Thickness of a pipe: its DRAM traffic."
    others = [plain(g["name"]) for g in info["gpus"] if g is not chip]
    if others:
        notes.append("Not drawn, not tested: " + ", ".join(others) + ".")
    if chip and info["l3"]:
        notes.append("Whether the GPU uses the L3 was not measured.")
    y = pipe_end + dram_h + 0.28
    for note in notes:
        c.text(left, y, note, 9, MUTED, room=room)
        y += 0.2
    return right + left, y + 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="snapshot.py results/<machine> [--out FILE]")
    parser.add_argument("folder", type=pathlib.Path, help="a results folder of uma-bench")
    parser.add_argument("--out", type=pathlib.Path, help="a single .svg, .png or .pdf file")
    args = parser.parse_args()
    if not (args.folder / "machine.json").exists():
        sys.exit(f"{args.folder}/machine.json is missing: run 'uma-bench inventory' first")
    if args.out and args.out.suffix not in (".svg", ".png", ".pdf"):
        sys.exit(f"{args.out}: the name must end with .svg, .png or .pdf")
    plt = pyplot()
    if not plt:
        sys.exit("snapshot.py needs matplotlib")
    canvas = Canvas(plt)
    width, height = draw(canvas, args.folder)
    files = [args.out] if args.out else [args.folder / f"architecture.{end}" for end in ("svg", "png")]
    canvas.save(files, width, height)
    print(*files, sep="\n")


if __name__ == "__main__":
    main()
