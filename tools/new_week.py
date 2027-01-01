#!/usr/bin/env python3
"""Create the two learner-owned templates of a week: attempt.md and explain.md.

Usage:  python tools/new_week.py 1.2 --problems "P1 P2 P3 C1 C2" --explain "Prompt for the 300-word explanation"
Existing files are left untouched, so this never overwrites your work.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reveal import ROOT, find_week  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("week")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--explain", required=True)
    args = ap.parse_args()
    week = find_week(args.week)

    attempt = week / "attempt.md"
    if not attempt.exists():
        lines = [f"# Attempt — Week {args.week}", "",
                 f"<!-- Closed-book. Commit this file before running `make reveal WEEK={args.week}`. -->",
                 "<!-- Note for each problem which hint level you used (0 = none). -->", "",
                 "## Problem zero", "", "## Why? prompts", ""]
        for p in args.problems.split():
            lines += [f"## {p}", ""]
        attempt.write_text("\n".join(lines))
        print("wrote", attempt.relative_to(ROOT))

    explain = week / "explain.md"
    if not explain.exists():
        explain.write_text("\n".join([
            f"# Explain — Week {args.week}", "",
            "About 300 words, for a first-year PhD student in remote sensing who has not taken this course. No formulas beyond one.", "",
            f"**Prompt.** {args.explain}", "", "<!-- write below -->", ""]))
        print("wrote", explain.relative_to(ROOT))


if __name__ == "__main__":
    main()
