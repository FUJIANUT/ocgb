"""Reproduce the OCGB numerical results from the 2,173 retained run records.

Usage: python -m pip install -r requirements.txt
       python reproduce.py
       python -m pytest -q code/tests

Tables and figures are generated under manuscript/. No paper source is required.
Use code/run_all.py --list for independent reruns. Synthetic streams are generated
from seeds. Real stream reruns require the original benchmarks, not redistributed
here. See code/exp_real.py (load_stream) for the expected tabular, Yearbook
and CIFAR-10-C feature files and code/gentd26_prep.py for the cluster trace.
Use a separate --out directory for fresh runs. Timing depends on the machine.
"""
from pathlib import Path
import os
import sys
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, ROOT / 'code' / script, *args],
                   cwd=ROOT / 'code', check=True)


def main():
    os.environ.setdefault("MPLBACKEND", "Agg")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(ROOT / "runs.zip") as runs:
        if len(runs.namelist()) != 2173:
            raise ValueError("Unexpected number of run records")
        runs.extractall(tmp)
        for script in ("aggregate", "check_claims", "make_tables", "make_numbers", "make_figures"):
            run(script + ".py", "--results", tmp)
        run("make_schematics.py")


if __name__ == "__main__":
    main()
