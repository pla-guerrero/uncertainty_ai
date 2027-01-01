#!/usr/bin/env python3
"""Solution lock: show a week's solutions only after an attempt has been committed.

This is a commitment device, not security: the solutions are ordinary files in `solutions/`.
The point is to make "I will just peek" take a deliberate step.

Usage:  python tools/reveal.py 1.1
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_WORDS = 150


def find_week(week_id: str) -> Path:
    if week_id in ("0", "week0"):
        return ROOT / "week0_orientation"
    sem, num = week_id.split(".")
    prefix = f"{sem}.{int(num):02d}_"
    matches = [p for p in ROOT.glob(f"*/{prefix}*") if p.is_dir()]
    if not matches:
        sys.exit(f"no folder found for week {week_id}")
    return matches[0]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    week = find_week(sys.argv[1])
    attempt = week / "attempt.md"
    if not attempt.exists():
        sys.exit(f"Locked. Write your attempt in {attempt.relative_to(ROOT)} first.")
    words = len([w for w in attempt.read_text().split() if not w.startswith(("#", "<!--"))])
    if words < MIN_WORDS:
        sys.exit(f"Locked. {attempt.relative_to(ROOT)} has {words} words; a real attempt has at least {MIN_WORDS}.")
    status = subprocess.run(["git", "status", "--porcelain", "--", str(attempt)], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(attempt)], cwd=ROOT,
                             capture_output=True, text=True).returncode == 0
    if status or not tracked:
        sys.exit("Locked. Commit your attempt first:  git add attempt.md && git commit -m 'attempt'")
    print(f"Unlocked: {week.relative_to(ROOT)}/solutions/\n")
    print("1. Mark your attempt against solutions/rubric.md (or give both to the grader prompt in tutor/PROMPTS.md).")
    print("2. Read only the steps you missed.")
    print("3. Log each miss in log/errors.md and turn it into a card.\n")
    for p in sorted((week / "solutions").iterdir()):
        print("  ", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
