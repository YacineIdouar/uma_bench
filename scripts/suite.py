"""Build and run the UMA benchmarks supported by this machine."""

import argparse
from datetime import datetime
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def arguments():
    parser = argparse.ArgumentParser(prog="./run.sh", description=__doc__, allow_abbrev=False,
                                     epilog="Other options are passed to uma-bench. Paths start at the repository root.")
    parser.add_argument("--build", type=Path, default=Path("build"), help="CMake build directory")
    parser.add_argument("--cxx", help="C++ compiler")
    parser.add_argument("--out", type=Path, help="parent of a fresh suite directory (classic-only uses DIR directly)")
    parser.add_argument("--api", choices=["vulkan", "cuda", "hip", "sycl"], help="require this GPU backend")
    parser.add_argument("--gpu", help="select a render node, e.g. renderD128")
    parser.add_argument("--no-gpu", action="store_true", help="build and run CPU benchmarks only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--new-only", action="store_true", help="start with saturation and skip classic benchmarks")
    group.add_argument("--classic-only", action="store_true", help="original run.sh behaviour, run uma-bench all")
    parser.add_argument("--quick", action="store_true", help="shorter setup check")
    args, extra = parser.parse_known_args()
    if args.no_gpu and (args.api or args.gpu):
        parser.error("--no-gpu cannot be combined with --api or --gpu")
    if "--detect-only" in extra:
        parser.error("--detect-only is reserved for device discovery")
    if args.quick:
        extra.append("--quick")
    return args, extra


def build(args):
    vulkan = "OFF" if args.no_gpu or args.api in ("cuda", "hip", "sycl") else (
        "ON" if args.api or args.gpu else "AUTO")
    configure = ["cmake", "-S", ".", "-B", str(args.build), "-DUMA_BENCH_TOOLS=ON",
                 f"-DUMA_BENCH_VULKAN={vulkan}"]
    if args.cxx:
        configure.append(f"-DCMAKE_CXX_COMPILER={args.cxx}")
    targets = ["uma-bench"]
    if args.api and args.api != "vulkan":
        configure.append(f"-DUMA_BENCH_{args.api.upper()}=ON")
        targets.append(f"uma_bench_{args.api}")
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", args.build, "--parallel", os.getenv("CMAKE_BUILD_PARALLEL_LEVEL", "4"),
                    "--target", *targets], check=True)
    return args.build.resolve() / "uma-bench"


def suite(bench, args, common):
    device = ["--no-gpu"] if args.no_gpu else []
    if args.api:
        device.extend(["--api", args.api])
    if args.gpu:
        device.extend(["--gpu", args.gpu])
    if args.classic_only:
        output = ["--out", args.out] if args.out else []
        return subprocess.call([bench, "all", *device, *common, *output])

    # Let the CLI choose the device, including on machines without DRM render nodes.
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([bench, "inventory", "--detect-only", *device, *common, "--out", tmp], check=True)
        machine = json.loads((Path(tmp) / "machine.json").read_text())
    settings = machine["settings"]
    gpu = settings.get("gpu")
    if gpu:
        device = ["--api", settings["gpu_api"]]
        if settings.get("gpu_render_node"):
            device.extend(["--gpu", settings["gpu_render_node"]])
    else:
        device = ["--no-gpu"]
    parent = Path("results") / machine["name"]
    if args.api and args.api != "vulkan":
        parent /= args.api
    parent = args.out or parent
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("suite-%Y%m%d-%H%M%S-"), dir=parent))
    index = root / "README.md"
    log = root / "run.log"
    print(f"Saving results in {root}", flush=True)
    title = f"{machine['cpu_model']} · {gpu} ({settings['gpu_api']})" if gpu else f"{machine['cpu_model']} · CPU only"
    index.write_text(f"# {title}\n\n[Run log](run.log)\n\n")
    failed = []
    os.environ["MPLBACKEND"] = "Agg"

    def note(message):
        print(message, flush=True)
        with index.open("a") as out:
            print("-", message, file=out)

    def run(*cmd):
        line = shlex.join(list(map(str, cmd)))
        with log.open("a") as stream:
            print("\n>>>", line, flush=True)
            print("\n>>>", line, file=stream)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                for text in process.stdout:
                    print(text, end="", flush=True)
                    stream.write(text)
        if process.returncode:
            failed.append(line)
            note(f"**Failed** `{line}`")
            return False
        return True

    def report(script, folder, label, *options):
        if run(sys.executable, f"scripts/{script}.py", folder, *options):
            note(f"[{label}]({folder.relative_to(root)}/{script}.md)")

    if not args.new_only:
        classic = root / "classic"

        def original(command, *options):
            run(bench, command, *device, *common, *options, "--out", classic)

        original("inventory")
        if all(machine["counters"].get(k) == "ok" for k in ("dram_read", "dram_write")):
            original("counters")
        else:
            note("B1 skipped because DRAM counters are unavailable.")
        original("settle")
        original("bandwidth", "--pair-all")
        original("caches", "--latency")
        if gpu:
            original("memory")
        if (classic / "machine.json").exists():
            report("report", classic, "Classic benchmarks")
            if (classic / "memory_types.csv").exists():
                report("memories", classic, "GPU memory types")
            if find_spec("matplotlib") and run(sys.executable, "scripts/snapshot.py", classic):
                for figure in sorted(classic.glob("*_architecture.svg")) + sorted(classic.glob("*_latency.svg")):
                    note(f"[{figure.name}](classic/{figure.name})")

    def experiment(label, command, *options, cpu=False, train=None):
        folder = root / label
        selected = ["--no-gpu"] if cpu else device
        if not run(bench, command, *selected, *common, *options, "--out", folder):
            return None
        # The CLI creates one timestamped directory inside this fresh parent.
        path, = folder.glob(f"{command}-*")
        report("experiment", path, label, *(["--train", train] if train else []))
        return path

    experiment("saturation", "saturation")
    experiment("idle-cpu", "idle", "--probe", "cpu", cpu=True)
    if len(machine["cores"]) >= 2:
        experiment("cpu-control", "loaded", "--probe", "cpu", cpu=True)
    else:
        note("CPU control skipped because it needs two physical cores.")
    if gpu:
        experiment("idle-gpu", "idle", "--probe", "gpu")
        experiment("cpu-under-gpu", "loaded", "--probe", "cpu")
        experiment("gpu-under-cpu", "loaded", "--probe", "gpu")
        train = experiment("sharing-read", "sharing", "--cpu-op", "read", "--gpu-op", "read")
        experiment("sharing-write", "sharing", "--cpu-op", "read", "--gpu-op", "write", train=train)
        experiment("power", "power")
    else:
        note("GPU stages skipped because no GPU was selected.")
    print(f"{len(failed)} failed steps. Open {index}")
    return int(bool(failed))


if __name__ == "__main__":
    args, extra = arguments()
    try:
        sys.exit(suite(build(args), args, extra))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except KeyboardInterrupt:
        sys.exit(130)
