#!/usr/bin/env python3
"""Execute every solution notebook from its week folder, then run that week's checkpoints.

This is what CI runs: it proves that the worked solutions produce numbers that pass the same
tests your own lab has to pass.

Usage:  python tools/run_solutions.py [<week folder> ...]
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))  # notebooks run from their own folders


def execute(nb_path: Path, cwd: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    print(f"executing {nb_path.relative_to(ROOT)} ...", flush=True)
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(cwd)}}).execute()


def run(week: Path) -> bool:
    solved = sorted((week / "solutions").glob("*_solution.ipynb")) if (week / "solutions").exists() else []
    if solved:
        for nb_path in solved:
            try:
                execute(nb_path, week)
            except Exception as error:  # report it and go on with the other weeks
                print(f"FAILED to execute {nb_path.relative_to(ROOT)}: {str(error)[-1500:]}", flush=True)
                return False
    else:  # a walkthrough notebook with nothing to solve, such as Week 0
        for master in sorted(week.glob("*_master.py")):
            execute(week / (master.name.removesuffix("_master.py") + ".ipynb"), week)
    tests = week / "tests"
    if tests.exists():
        return subprocess.call([sys.executable, "-m", "pytest", "-q", str(tests)], cwd=ROOT) == 0
    return True


if __name__ == "__main__":
    weeks = [Path(a).resolve() for a in sys.argv[1:]] or sorted({p.parent for p in ROOT.glob("**/*_master.py")} | {p.parent.parent for p in ROOT.glob("*/*/tests/test_*.py")})
    ok = all([run(w) for w in weeks])
    sys.exit(0 if ok else 1)
