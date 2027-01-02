"""Author's check, run AFTER the sealed comparison: the primary comparison repeated on 1500 new fields.

It is not part of the pre-registered analysis and does not change its verdict. It shows what one comparison of 300 fields is worth.
Run: PYTHONPATH=<repository> python block5/5.09_project/solutions/replication.py   (about 2 minutes; writes replication.json)
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["MPLBACKEND"] = "agg"
HERE = Path(__file__).resolve().parent
os.chdir(HERE.parent)
import numpy as np  # noqa: E402

cells = ["".join(c["source"]) for c in json.loads((HERE / "project_solution.ipynb").read_text())["cells"] if c["cell_type"] == "code"]
g = {"__name__": "replication"}
for src in cells[: next(i for i, c in enumerate(cells) if "def seal(" in c)]:
    exec(src, g)
R = g["flights"](g["fs"].World(), 200, 1500)
L, Q = R["lawnmower"], R["planner"]
blocks = [g["compare"](Q["cost"][k : k + 300], L["cost"][k : k + 300]) for k in range(0, 1500, 300)]
out = dict(cost=g["compare"](Q["cost"], L["cost"]), stated=g["compare"](Q["stated"], L["stated"]), wrong=g["compare"](Q["wrong"], L["wrong"]), optimism=g["compare"](Q["stated"] - Q["cost"], L["stated"] - L["cost"]), lawnmower=float(L["cost"].mean()), blocks=blocks)
out["power_300"] = float(np.mean([g["compare"](Q["cost"][s], L["cost"][s])["p"] < 0.05 and Q["cost"][s].mean() < L["cost"][s].mean() for s in (np.random.default_rng(k).choice(1500, 300) for k in range(1000))]))
(HERE / "replication.json").write_text(json.dumps(out, indent=2))
print({k: (round(v["mean"], 4), round(v["half"], 4)) for k, v in out.items() if k in ("cost", "stated", "wrong", "optimism")}, out["lawnmower"], out["power_300"])
print([(round(b["mean"], 4), round(b["half"], 4), round(b["p"], 3)) for b in blocks])
