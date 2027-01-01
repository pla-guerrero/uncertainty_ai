#!/usr/bin/env python3
"""Re-derivation ladder: list the derivations that are due for review today.

Each key derivation comes back 1, 4 and 12 weeks after the week was finished. Record finished
weeks in log/progress.yaml:

    finished:
      "1.1": 2027-01-24
      "1.2": 2027-01-31

Usage:  python tools/due.py [YYYY-MM-DD]
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LADDER = (1, 4, 12)
WINDOW = 7  # days a review stays on the list


def main() -> None:
    today = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    progress = ROOT / "log" / "progress.yaml"
    finished = (yaml.safe_load(progress.read_text()) or {}).get("finished") or {} if progress.exists() else {}
    course = yaml.safe_load((ROOT / "course.yaml").read_text())
    derive = {w["id"]: (w["title"], w["derive"]) for s in course["semesters"] for p in s["parts"]
              for w in p["weeks"] if w["kind"] == "content"}
    due = []
    for week_id, done in finished.items():
        done = done if isinstance(done, date) else date.fromisoformat(str(done))
        for weeks in LADDER:
            when = done + timedelta(weeks=weeks)
            if when <= today < when + timedelta(days=WINDOW) and str(week_id) in derive:
                title, text = derive[str(week_id)]
                due.append((when, str(week_id), title, text, weeks))
    if not due:
        print(f"Nothing due on {today}.")
        return
    print(f"Due on {today}: re-derive from a blank page, then compare with the notes.\n")
    for when, week_id, title, text, weeks in sorted(due):
        print(f"- Week {week_id} ({title}), +{weeks} wk: {text}")


if __name__ == "__main__":
    main()
