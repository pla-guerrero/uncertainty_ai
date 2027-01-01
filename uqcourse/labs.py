"""Small helpers for the lab notebooks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_results(results: dict, path: str | Path = "results.json") -> Path:
    """Write the numbers a lab produced, so the pytest checkpoints can mark them."""
    path = Path(path)
    path.write_text(json.dumps(results, indent=2, cls=_Encoder))
    print(f"wrote {path.resolve()}  ({len(results)} entries)")
    return path


def load_results(week_dir: str | Path) -> dict:
    path = Path(week_dir) / "results.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the lab notebook to its last cell first; it writes this file.")
    return json.loads(path.read_text())
