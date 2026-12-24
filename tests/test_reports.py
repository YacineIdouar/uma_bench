"""Full CLI-to-report test using the isolated host backend. No performance assertions."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, sys.argv[2])
from experiment import summarize


with tempfile.TemporaryDirectory() as folder:
    def run(command, *args):
        process = subprocess.run([sys.argv[1], command, "--quick", "--out", folder, "--api", "cuda",
                                  "--placement", "all:1", "--cpu-mib", "1", "--gpu-mib", "1", *args],
                                 text=True, capture_output=True)
        assert not process.returncode, process.stderr
        path = Path(process.stdout.strip().split("results in ")[-1])
        settings = json.loads((path / "settings.json").read_text())
        assert settings["command"] == command and settings["revision"]
        summarize(path, plots=False)
        return path

    training = run("sharing", "--steps", "1")
    test = run("sharing", "--steps", "1", "--cpu-op", "copy")
    assert test != training
    with (test / "trials.csv").open() as f:
        cells = list(csv.DictReader(f))
    assert len(cells) == 4
    for cell in cells:
        for side in ("cpu", "gpu"):
            assert bool(cell[side + "_satisfaction"]) == bool(float(cell[side + "_fraction"]))
    summarize(test, train=training, plots=False)
    assert "Held-out slowdown" in (test / "experiment.md").read_text()
    try:
        summarize(test, train=test, plots=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Training on the held-out mix must fail")
    run("saturation")
    run("power")
    run("loaded", "--window", "64", "--probe", "gpu", "--steps", "1")
    run("idle", "--window", "64", "--chains", "2", "--stride", "4")
