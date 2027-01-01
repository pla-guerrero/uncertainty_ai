#!/usr/bin/env python3
"""Collect every week's cards.yaml into one tab-separated file that Anki imports directly.

Usage:  python tools/build_deck.py            # writes deck/uq_course.tsv
        In Anki: File > Import, fields separated by tab, allow HTML. Columns: Front, Back, Tags.
Card text may use MathJax: \\( ... \\) inline and \\[ ... \\] for display.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = []
    for path in sorted(ROOT.glob("**/cards.yaml")):
        week = path.parent.name
        for card in yaml.safe_load(path.read_text()) or []:
            front = " ".join(str(card["q"]).split())
            back = " ".join(str(card["a"]).split())
            tags = " ".join(["uqcourse", "week_" + week.split("_")[0]] + card.get("tags", []))
            rows.append(f"{front}\t{back}\t{tags}")
    out = ROOT / "deck" / "uq_course.tsv"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(rows) + "\n")
    print(f"wrote {out.relative_to(ROOT)} with {len(rows)} cards")


if __name__ == "__main__":
    main()
