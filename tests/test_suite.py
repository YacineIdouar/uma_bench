"""Use real device discovery, then check the launcher commands without running long measurements."""
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, sys.argv[2])
import suite


def check(bench, *options):
    commands = []
    with tempfile.TemporaryDirectory() as output:
        with patch.object(sys, "argv", ["run.sh", "--out", output, *options]):
            args, extra = suite.arguments()

        # Keep the actual --detect-only call. Simulate the output layout of subsequent stages.
        popen = subprocess.Popen

        def launch(command, **kwargs):
            if "--detect-only" in command:
                return popen(command, **kwargs)
            commands.append(command)
            if command[0] == bench:
                stage = command[1]
                folder = Path(command[command.index("--out") + 1])
                if stage in ("saturation", "idle", "loaded", "sharing", "power"):
                    (folder / f"{stage}-123").mkdir(parents=True)
            return popen(["true"], **kwargs)

        with patch.object(subprocess, "Popen", launch):
            assert suite.suite(bench, args, extra) == 0
    return commands


bench = sys.argv[1]
cpu = check(bench, "--no-gpu", "--quick")
stages = [cmd[1] for cmd in cpu if cmd[0] == bench]
assert {"inventory", "settle", "bandwidth", "caches", "idle", "saturation"} <= set(stages)
assert not {"memory", "power", "sharing"} & set(stages)
assert all("--no-gpu" in cmd and "--quick" in cmd for cmd in cpu if cmd[0] == bench)

gpu = check(bench, "--api", "cuda")
assert {"memory", "power", "sharing"} <= {cmd[1] for cmd in gpu}
assert any("--train" in cmd for cmd in gpu)
assert all("--gpu" not in cmd for cmd in gpu)  # mock GPU has no render node
assert all("--api" in cmd and "cuda" in cmd for cmd in gpu if cmd[1] in ("memory", "sharing", "power"))

classic = check(bench, "--classic-only", "--no-gpu", "--drift", "0")
assert len(classic) == 1 and list(classic[0][1:5]) == ["all", "--no-gpu", "--drift", "0"]
