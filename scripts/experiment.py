#!/usr/bin/env python3
"""Summarize one experiment. Optionally test a sharing model on a held-out operation."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

from report import pyplot, rows, table


def interval(values, seed):
    """Resample whole trials, retaining the pairing within each observation."""
    if len(values) < 3:
        return "–"
    rng = random.Random(seed)
    draws = sorted(median(rng.choices(values, k=len(values))) for _ in range(2000))
    return f"{draws[49]:.2f}–{draws[1949]:.2f}"


def grouped(folder):
    groups = defaultdict(list)
    for row in rows(folder, "trials.csv"):
        if row["valid"]:
            groups[row["cpu_fraction"], row["gpu_fraction"]].append(row)
    if not groups:
        raise ValueError(f"{folder} has no trials with sufficient overlap")
    return dict(sorted(groups.items()))


def value(group, field, scale=1):
    values = [r[field] * scale for r in group if r[field] is not None]
    return median(values) if values else None


def number(v):
    return "–" if v is None else f"{v:.2f}"


def latency(groups, seed, plt):
    idle = {r["round"]: r["median_ns"] for r in groups.get((0, 0), [])}
    if not idle:
        raise ValueError("the idle reference is missing")
    out = ["Each latency sample averages 1,024 dependent reads. Percentiles are summarized by their median across trials.",
           "Slowdown compares each trial with the idle measurement from its own round.", ""]
    lines, points = [], []
    for (a, b), group in groups.items():
        rates = [((r["cpu_bytes_per_s"] or 0) + (r["gpu_bytes_per_s"] or 0)) / 1e9 for r in group]
        dram = [(r["dram_read_bytes_per_s"] + r["dram_write_bytes_per_s"]) / 1e9 for r in group
                if r["dram_read_bytes_per_s"] is not None and r["dram_write_bytes_per_s"] is not None]
        ratios = [r["median_ns"] / idle[r["round"]] for r in group if r["round"] in idle]
        ns = [value(group, key) for key in ("median_ns", "p95_ns", "p99_ns")]
        slowdown = median(ratios) if ratios else None
        lines.append([f"{a+b:.0%}", len(group), number(median(rates)), number(median(dram) if dram else None),
                      *map(number, ns), number(slowdown), interval(ratios, seed)])
        points.append((median(rates), *ns, slowdown))
    out += table(["Demand", "Trials", "Load GB/s", "DRAM GB/s", "Median ns", "p95 ns", "p99 ns",
                  "Slowdown ×", "95% interval"], lines)
    points.sort()
    for factor in (1.5, 2):
        crossing = next((p[0] for p in points if p[-1] is not None and p[-1] >= factor), None)
        out.append(f"- First observed load at {factor}× idle is {crossing:.2f} GB/s." if crossing is not None
                   else f"- No observed load reached {factor}× idle.")
    if plt:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for i, label in enumerate(("Median", "p95", "p99"), 1):
            ax.plot([p[0] for p in points], [p[i] for p in points], "o-", label=label)
        ax.set(xlabel="Achieved background load (GB/s)", ylabel="Time per dependent read (ns)")
        ax.legend()
    return out


def sharing(groups, seed, plt):
    lines = []
    for (a, b), group in groups.items():
        totals = [((r["cpu_bytes_per_s"] or 0) + (r["gpu_bytes_per_s"] or 0)) / 1e9 for r in group]
        energy = [r["package_watts"] / rate for r, rate in zip(group, totals)
                  if r["package_watts"] is not None and rate > 0]
        lines.append([f"{a:.0%}", f"{b:.0%}", len(group), number(value(group, "cpu_satisfaction")),
                      number(value(group, "gpu_satisfaction")), number(median(totals)), interval(totals, seed),
                      number(median(energy) if energy else None)])
    out = table(["CPU demand", "GPU demand", "Trials", "CPU achieved/requested", "GPU achieved/requested",
                 "Combined GB/s", "95% interval", "Package nJ/byte"], lines)
    if plt:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
        x, y = sorted({b for a, b in groups}), sorted({a for a, b in groups})
        for ax, side in zip(axes, ("cpu", "gpu")):
            data = [[value(groups.get((a, b), []), side + "_satisfaction") for b in x] for a in y]
            image = ax.imshow([[float("nan") if v is None else v for v in row] for row in data],
                              origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(x)), [f"{v:.0%}" for v in x])
            ax.set_yticks(range(len(y)), [f"{v:.0%}" for v in y])
            ax.set(title=side.upper(), xlabel="GPU demand", ylabel="CPU demand")
        fig.colorbar(image, ax=axes, label="Achieved / requested")
    return out


def predict(training, test):
    """Use the slowdown surface from a different kernel mix, evaluated at matched demand levels."""
    def slowdown(groups, cell, side):
        a, b = cell
        alone = (a, 0) if side == "cpu" else (0, b)
        field = side + "_bytes_per_s"
        base = value(groups.get(alone, []), field)
        shared = value(groups.get(cell, []), field)
        return base / shared if base and shared else None

    lines = []
    for cell in sorted(training.keys() & test.keys()):
        if not all(cell):
            continue
        for side in ("cpu", "gpu"):
            predicted, measured = (slowdown(g, cell, side) for g in (training, test))
            if measured and predicted:
                lines.append([f"{cell[0]:.0%}", f"{cell[1]:.0%}", side, number(predicted), number(measured),
                              f"{abs(predicted / measured - 1):.1%}", f"{abs(1 / measured - 1):.1%}"])
    if not lines:
        raise ValueError("no matched sharing cells with solo references")
    return ["## Held-out slowdown test", "",
            "Predictions transfer the training run's solo/shared throughput ratio at each matched demand. "
            "The baseline assumes no slowdown.", ""] + table(
                ["CPU", "GPU", "Side", "Predicted ×", "Measured ×", "Absolute error", "Baseline error"], lines)


def summarize(folder, train=None, plots=True):
    settings = json.loads((folder / "settings.json").read_text())
    command, seed = settings["command"], int(settings["seed"])
    out = [f"# {command.capitalize()} experiment", ""]
    if int(settings.get("chains", 1)) > 1:
        out += ["Multiple independent chains overlap. Time per read measures reciprocal throughput.", ""]
    if settings.get("quick") == "yes":
        out += ["Quick run for checking the setup. Repeat with longer trials before drawing conclusions.", ""]
    if float(settings.get("background_high_bytes_per_s", 0)) > 3e9:
        out += ["**High background traffic was observed before the run.**", ""]
    plt = pyplot() if plots and command in ("loaded", "sharing", "saturation") else None
    if train and command != "sharing":
        raise ValueError("--train requires a sharing experiment")
    if command == "saturation":
        peaks = rows(folder, "saturation_peaks.csv")
        out += table(["Device", "Operation", "Peak GB/s", "Peak workers", f"Workers at {float(settings['threshold']):.0%}"],
                     [[r["device"], r["op"], number(r["peak_bytes_per_s"]/1e9), int(r["peak_workers"]),
                       int(r["threshold_workers"])] for r in peaks])
        if plt:
            curves = defaultdict(lambda: defaultdict(list))
            for r in rows(folder, "saturation.csv"):
                curves[r["device"], r["op"]][r["workers"]].append(r["bytes_per_s"]/1e9)
            fig, ax = plt.subplots(figsize=(8, 4))
            for (device, op), curve in curves.items():
                ax.plot(sorted(curve), [median(curve[n]) for n in sorted(curve)], ".-", label=f"{device} {op}")
            ax.set(xlabel="Threads or workgroups", ylabel="Application bandwidth (GB/s)", xscale="log")
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    else:
        groups = grouped(folder)
        dropped = sum(not r["valid"] for r in rows(folder, "trials.csv"))
        if dropped:
            out += [f"Excluded {dropped} trials with incomplete overlap.", ""]
        if command in ("idle", "loaded"):
            out += latency(groups, seed, plt)
        elif command == "sharing":
            out += sharing(groups, seed, plt)
            if train:
                source = json.loads((train / "settings.json").read_text())
                if source["command"] != "sharing" or all(source[k] == settings[k] for k in ("cpu_op", "gpu_op")):
                    raise ValueError("select a separate training matrix with a different operation mix")
                for key in ("cpu_model", "gpu", "gpu_pci", "gpu_render_node", "gpu_api", "cpu_ids", "gpu_groups", "gpu_memory",
                            "cpu_bytes", "gpu_bytes", "burst_seconds"):
                    if source.get(key) != settings.get(key):
                        raise ValueError(f"training and test runs differ in {key}")
                out += predict(grouped(train), groups)
        elif command == "power":
            out += table(["CPU", "GPU", "CPU passes/s", "GPU passes/s", "CPU MHz", "GPU MHz", "Package W"],
                         [[int(a), int(b), *[number(value(group, k)) for k in
                           ("cpu_passes_per_s", "gpu_passes_per_s", "cpu_mhz", "gpu_mhz", "package_watts")]]
                          for (a, b), group in groups.items()])
    if plt:
        plt.savefig(folder / "experiment.svg", bbox_inches="tight")
        plt.close()
        out += ["", "![Experiment](experiment.svg)"]
    (folder / "experiment.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", type=Path, help="a separate sharing run used to predict this workload")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    summarize(args.folder, args.train, not args.no_plots)
