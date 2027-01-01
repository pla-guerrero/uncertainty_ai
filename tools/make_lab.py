#!/usr/bin/env python3
"""Build lab.ipynb and solutions/lab_solution.ipynb from one master file, so they cannot drift.

Master format (`lab_master.py` or any `<name>_master.py`, "percent" cells):

    # %% [markdown]
    # Markdown text, each line prefixed with "# ".

    # %% [markdown] solution
    # Markdown that appears only in the solution notebook.

    # %%
    code shared by both notebooks
    # >>> SOLUTION
    code that appears only in the solution notebook
    # === STUB
    #| code that appears only in the student notebook (the "#| " prefix is stripped)
    # <<< END

Usage:  python tools/make_lab.py <week folder> [<week folder> ...]   or   --all
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]


def parse(text: str):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            header = line[4:].strip()
            kind = ("markdown_solution" if "solution" in header else "markdown") if "[markdown]" in header else "code"
            buf = []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    return cells


def strip_md(lines):
    return "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip()


def split_code(lines, solution: bool) -> str:
    out, mode = [], "shared"
    for line in lines:
        s = line.strip()
        if s == "# >>> SOLUTION":
            mode = "solution"
        elif s == "# === STUB":
            mode = "stub"
        elif s == "# <<< END":
            mode = "shared"
        elif mode == "shared":
            out.append(line)
        elif mode == "solution" and solution:
            out.append(line)
        elif mode == "stub" and not solution:
            indent = line[: len(line) - len(line.lstrip())]
            body = line.lstrip()
            out.append(indent + (body[3:] if body.startswith("#| ") else body[2:] if body.startswith("#|") else body))
    return "\n".join(out).strip("\n")


def build(master: Path) -> None:
    """Build <name>.ipynb, and solutions/<name>_solution.ipynb if the master has solution blocks."""
    week = master.parent
    stem = master.name.removesuffix("_master.py")
    text = master.read_text()
    cells = parse(text)
    has_solution = ">>> SOLUTION" in text
    for solution in ((False, True) if has_solution else (False,)):
        nb = new_notebook()
        nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
        for kind, buf in cells:
            if kind == "markdown" or (kind == "markdown_solution" and solution):
                nb.cells.append(new_markdown_cell(strip_md(buf)))
            elif kind == "code":
                src = split_code(buf, solution)
                if src:
                    nb.cells.append(new_code_cell(src))
        for i, cell in enumerate(nb.cells):
            cell["id"] = f"cell-{i:03d}"
        target = week / "solutions" / f"{stem}_solution.ipynb" if solution else week / f"{stem}.ipynb"
        target.parent.mkdir(exist_ok=True)
        nbformat.write(nb, target)
        print("wrote", target.relative_to(ROOT))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--all"]:
        masters = sorted(ROOT.glob("**/*_master.py"))
    else:
        masters = [m for a in args for m in sorted(Path(a).resolve().glob("*_master.py"))]
    if not masters:
        sys.exit(__doc__)
    for m in masters:
        build(m)
