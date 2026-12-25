"""Check the launch order and result directories without running long measurements."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, sys.argv[2])
import suite


def check(bench, *options, cached=(), fail=None):
    commands = []
    with tempfile.TemporaryDirectory() as output:
        build = Path(output) / "build"
        with patch.object(sys, "argv", ["run.sh", "--out", output, "--build", str(build), *options]):
            args, extra = suite.arguments()

        # Simulate the CMake list of enabled targets, including previously enabled APIs.
        vendors = sorted(set(cached).union(args.api) - {"vulkan"})
        (build / "generated").mkdir(parents=True)
        (build / "generated/vendor_apis.txt").write_text("\n".join(vendors))
        with patch.object(subprocess, "run") as cmake:
            _, apis = suite.build(args)
        configure, compile_cmd = [call.args[0] for call in cmake.call_args_list]
        assert ("-DUMA_BENCH_VULKAN=OFF" if args.no_gpu else "-DUMA_BENCH_VULKAN=ON") in configure
        for api in vendors:
            assert (f"uma_bench_{api}" in compile_cmd) == (not args.no_gpu)
            if api in args.api:
                assert configure.count(f"-DUMA_BENCH_{api.upper()}=ON") == 1

        # Use the real CPU and mock CUDA inventory. Stand in for a Vulkan driver on GPU-less CI.
        popen = subprocess.Popen

        def launch(command, **kwargs):
            if "--detect-only" in command:
                if "vulkan" not in command:
                    return popen(command, **kwargs)
                folder = Path(command[command.index("--out") + 1])
                machine = {"cpu_model": "test", "name": "test", "cores": [[0], [1]], "counters": {},
                           "settings": {"gpu": "test", "gpu_api": "vulkan", "gpu_render_node": "renderD130"}}
                (folder / "machine.json").write_text(json.dumps(machine))
                return popen(["true"], **kwargs)
            commands.append(command)
            if command[0] == bench:
                stage = command[1]
                if stage == fail and "vulkan" in command:
                    return popen(["false"], **kwargs)
                folder = Path(command[command.index("--out") + 1])
                if stage in ("saturation", "idle", "loaded", "sharing", "power"):
                    (folder / f"{stage}-123").mkdir(parents=True)
            return popen(["true"], **kwargs)

        with patch.object(subprocess, "Popen", launch):
            assert suite.suite(bench, args, extra, apis) == int(bool(fail))
        if len(apis) > 1 and not args.classic_only:
            root, = Path(output).glob("suite-*")
            for api in apis:
                assert (root / api / "README.md").exists()
                assert f"({api}/README.md)" in (root / "README.md").read_text()
    return commands


bench = sys.argv[1]
cpu = check(bench, "--no-gpu", "--quick", cached=["cuda"])
stages = [cmd[1] for cmd in cpu if cmd[0] == bench]
assert {"inventory", "settle", "bandwidth", "caches", "idle", "saturation"} <= set(stages)
assert not {"memory", "power", "sharing"} & set(stages)
assert all("--no-gpu" in cmd and "--quick" in cmd for cmd in cpu if cmd[0] == bench)

gpu = check(bench, "--api", "cuda", "--api", "cuda")
assert {"memory", "power", "sharing"} <= {cmd[1] for cmd in gpu}
assert sum("--train" in cmd for cmd in gpu) == 2
assert all("--gpu" not in cmd for cmd in gpu if "cuda" in cmd)  # mock GPU has no render node
assert all("renderD130" in cmd for cmd in gpu if "vulkan" in cmd)
for stage in ("memory", "saturation", "power"):
    assert [cmd[cmd.index("--api") + 1] for cmd in gpu if cmd[1] == stage] == ["vulkan", "cuda"]

cached = check(bench, "--quick", "--new-only", cached=["cuda"], fail="power")
assert [cmd[cmd.index("--api") + 1] for cmd in cached if cmd[1] == "power"] == ["vulkan", "cuda"]

classic = check(bench, "--classic-only", "--no-gpu", "--drift", "0")
assert len(classic) == 1 and list(classic[0][1:5]) == ["all", "--no-gpu", "--drift", "0"]
multiple = check(bench, "--classic-only", "--api", "sycl", "--api", "vulkan", "--api", "hip")
assert [cmd[3] for cmd in multiple] == ["vulkan", "hip", "sycl"]
assert [cmd[-1] for cmd in multiple[1:]] == [multiple[0][-1] / api for api in ("hip", "sycl")]
