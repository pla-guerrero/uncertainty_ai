"""Numbers of the reference report, pre-registration and answers against the executed notebook; the functions of the
solution and the simulator on cases with known answers; the claims of the brief, section 5B; the arithmetic of the documents.

Digits of one reference run are checked only with UQCOURSE_STRICT=1: your own choices change them.
"""
import ast
import json
import os
import re
import sys
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK))
import flightsim as fs  # noqa: E402

REPORT, PREREG = ((WEEK / "solutions" / f"reference_{n}.md").read_text() for n in ("report", "preregistration"))
MASTER, BRIEF = (WEEK / "project_master.py").read_text(), (WEEK / "brief.md").read_text()
REP, LOG = (json.loads((WEEK / "solutions" / f"{n}.json").read_text()) for n in ("replication", "exploration_log"))
WORLDS = ("patches 15 m", "path noise x3", "offset x3", "displaced 6 m")
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: digits of the reference run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


# --------------------------------------------------------------------------------------------------------------- digits
def tokens(text):
    text = text.replace("−", "-")
    text = re.sub(r"(Weeks? \d\.\d+|Projects? \d|Result \d|[Ss]ections? \d+[A-G]?|\bM\d\b|\bfields? \d+)", " ", text)
    text = re.sub(r"^#+ .*$", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.])(?:(?<![\w)\]}])[-+])?\d+(?:\.\d+)?(?![\w])", text)


def check(text, claims, settings):
    printed = tokens(text)
    for token, value in claims:
        assert token in printed, f"{token} is not in the text any more"
        decimals = len(token.split(".")[1]) if "." in token else 0
        assert abs(float(token) - value) <= 0.505 * 10**-decimals, f"the text prints {token}, the run gives {value:.6g}"
    missing = sorted(set(printed) - {t for t, _ in claims} - set(settings))
    assert not missing, f"numbers without a check: {missing}"


def z(toks, values):
    toks, values = toks.split(), list(values)
    assert len(toks) == len(values), (toks, values)
    return list(zip(toks, values))


mh = lambda r, f=1.0: (f * r["mean"], f * r["half"])


def log_half(k):
    return stats.t.ppf(0.975, LOG[k]["fields"] - 1) * LOG[k]["se"]


def log_claims():
    return [x for k, t in (("exploration", "+0.0153 0.0165"), ("check without tilt", "+0.0026 0.0080"), ("check without any displacement", "-0.0006 0.0078")) for x in z(t, (LOG[k]["mean"], log_half(k)))]


def report_claims(r):
    m, c, g, a, s, b, t = (r[k] for k in ("main", "coverage", "regimes", "ablation", "stopping", "before_takeoff", "trial"))
    base = m["cost"]["lawnmower"]["mean"]
    out = log_claims() + z("-0.0073 0.0055 5.8", (*mh(m["primary"]), -100 * m["primary"]["mean"] / base)) + z("-0.0030 0.0025 2.4", (*mh(REP["cost"]), -100 * REP["cost"]["mean"] / REP["lawnmower"]))
    out += z("-0.0082 0.0128", mh(r["pilot"])) + z("22", (100 * r["stressed_share"],)) + z("0.34 0.73 2.00 13", (*(r["reading"][k]["sd"] for k in ("10", "20", "40")), 100 * r["reading"]["10"]["shares"][2]))
    out += z("7 230 0.1223 0.1270", (b["240"]["lines"], b["240"]["one_pass"], b["240"]["cost"], b["240"]["greedy_fixed"]))
    for k, cost, st, w in (("lawnmower", "0.126 0.009", "0.126", "7.2"), ("planner", "0.119 0.008", "0.120", "7.3")):
        out += z(cost, mh(m["cost"][k])) + z(st, (m["stated"][k]["mean"],)) + z(w, (100 * m["wrong"][k]["mean"],))
    out += z("-0.0060 0.0023", mh(m["stated_diff"])) + z("+0.07 0.29", mh(m["wrong_diff"], 100)) + z("0.0096 50 40 0.0078", (m["primary"]["p"], 100 * m["primary"]["first_better"], 100 * m["primary"]["first_worse"], m["primary"]["detectable"]))
    out += z("19 -0.0057 0.0010 0.0027 0.0026", (100 * REP["power_300"], *mh(REP["stated"]), -REP["optimism"]["mean"], REP["optimism"]["half"]))
    out += z("1.71 1.77", (r["factors"][k]["q"] for k in ("lawnmower", "planner")))
    for w, toks in {"as modelled": "0.91 0.01 0.92 0.01 0.95 0.03 0.94 0.03", "patches 15 m": "0.76 0.02 0.79 0.01 0.87 0.07 0.85 0.07", "path noise x3": "0.88 0.01 0.79 0.02 0.92 0.05 0.90 0.06",
                    "offset x3": "0.67 0.06 0.71 0.05 0.60 0.10 0.56 0.10", "displaced 6 m": "0.78 0.03 0.81 0.02 0.87 0.07 0.87 0.07"}.items():
        out += z(toks, [x for q in ("plots_cal", "area_cal") for k in ("lawnmower", "planner") for x in mh(c[f"{w}, {k}"][q])])
    o, gt = r["offset_ignored"], r["ground_truth"]
    out += z("0.42 0.44", (c[f"as modelled, {k}"]["area_indep"]["mean"] for k in ("lawnmower", "planner"))) + z("0.075 0.207 0.57 0.93", (o["width"], o["width_with"], o["area"]["mean"], o["area_with"]["mean"]))
    out += z("0.891 0.894", (c[f"as modelled, {k}"]["plots"]["mean"] for k in ("planner", "lawnmower")))
    out += z("0.94 0.95 0.90 0.95 0.77", (min(v["plots"] for v in gt.values()), max(v["plots"] for v in gt.values()), min(v["area"] for v in gt.values()), max(v["area"] for v in gt.values()), gt["offset x3"]["area_low"]))
    for k, toks in {"90 s": "-0.0119 0.0215 -5 0.92", "400 s": "-0.0040 0.0066 -4 0.92", "patches 15 m, known": "+0.0149 0.0102 +9 0.032", "pause 3 s": "-0.0047 0.0101 -4 0.92", "wrong: patches 15 m": "-0.0141 0.0115 -7 0.10",
                    "wrong: offset x3": "-0.0065 0.0095 -3 0.89", "wrong: displaced 6 m": "-0.0022 0.0097 -1 0.92"}.items():
        out += z(toks, (*mh(g[k]), 100 * g[k]["mean"] / g[k]["lawnmower"], g[k]["holm"]))
    for k, toks in {"threshold changed": "+0.0178 0.0071 +11", "wrong: path noise x3": "+0.0418 0.0142 +29"}.items():
        out += z(toks, (*mh(g[k]), 100 * g[k]["mean"] / g[k]["lawnmower"]))
    out += z("29 11 9", (100 * g[k]["mean"] / g[k]["lawnmower"] for k in ("wrong: path noise x3", "threshold changed", "patches 15 m, known"))) + z("89", (100 * m["planner_legs_above_10"],))
    out += z("+0.0110 0.0100", mh(a["fixed plan"])) + z("+0.0084 0.0108", mh(a["survey first"])) + z("+0.0010 0.0035", mh(a["20 m only"])) + z("0.0107 0.0045", mh(a["fixed plan"]["stated_diff"]))
    out += z("94 334 206 200", (*s["seconds_range"], s["seconds"]["mean"], s["T_star"])) + z("-0.57 0.76", mh(s["minus_240"])) + z("+0.49 1.25", mh(s["minus_pattern"]))
    return out + z("117 31 15 38", (*(t["fields"][k] for k in ("10", "20", "30")), 100 * t["detectable"]["10"]))


REPORT_SETTINGS = {"300": "n_main", "240": "T", "1500": "replication", "90": "level", "95": "level", "0.85": "rule", "5": "test level; per cent", "120": "field", "40": "fields of pilot; altitude; 40 % checked below", "150": "check", "30": "patch; per cent",
                   "10": "plot, altitude, per cent, fields", "20": "altitude, per cent", "0.3": "pixel", "0.1": "path", "1.5": "u_pos", "1": "tilt", "0.2": "offset", "0.25": "treat above", "3": "cost; factor; pause", "33": "patterns", "99": "n_cal",
                   "100": "n_side", "15": "patch", "6": "displacement", "400": "T", "0.001": "bound", "0.03": "price", "2": "gain of 2 to 6 %"}


@strict
def test_reference_report(res):
    check(REPORT, report_claims(res), REPORT_SETTINGS)
    g = res["regimes"]
    assert all(res["reading"][k]["formula"] / res["reading"][k]["drawn"] == pytest.approx(1.4, abs=0.05) for k in ("10", "20", "40"))
    assert [k for k, v in g.items() if v["by_cost"] == "lawnmower" and v["holm"] < 0.05] == ["patches 15 m, known", "threshold changed", "wrong: path noise x3"]
    assert not [k for k, v in g.items() if v["mean"] < 0 and v["holm"] < 0.05], "the planner wins no case after correction"
    assert max(g["threshold changed"]["holm"], g["wrong: path noise x3"]["holm"]) < 0.001
    assert {k: v["before_takeoff"] for k, v in g.items() if "stated" in v} == {"90 s": "planner", "400 s": "planner", "patches 15 m, known": "lawnmower", "pause 3 s": "open"}
    assert res["adopted"] == "planner" and res["ablation_same_path"] and all(v["w"] == 0 for v in res["factors"].values())
    assert len(REP["blocks"]) == 5 and all(b["p"] > 0.05 for b in REP["blocks"]), "no significant result in any of the five"
    assert all(v["holm"] > 0.05 for v in res["ablation"].values())


@strict
def test_preregistration_numbers(res):
    printed = tokens(PREREG)
    for t, v in log_claims() + z("-0.0082 0.0128", mh(res["pilot"])):
        assert t in printed and abs(float(t) - v) <= 0.505e-4
    w = json.loads((WEEK.glob("../5.04*/results.json").__next__()).read_text())["a6"]["diff"]["adaptive area"]
    assert w["diff"] == pytest.approx(-0.62, abs=0.005)


def answers():
    return [re.sub(r"^# ?", "", c, flags=re.M) for c in re.findall(r"^# %% \[markdown\] solution\n(.*?)(?=^# %%)", MASTER, flags=re.S | re.M) if "**Answer.**" in c]


def answer_claims(r):
    m, c, g, a, s, gt, rd = (r[k] for k in ("main", "coverage", "regimes", "ablation", "stopping", "ground_truth", "reading"))
    cal = lambda k, q: [c[f"{w}, {k}"][q]["mean"] for w in WORLDS]
    three = [c[f"{w}, {k}"]["area_cal"]["mean"] for w in WORLDS if w != "offset x3" for k in ("planner", "lawnmower")]
    return [
        (z("13 0.7", (100 * rd["10"]["shares"][2], 40 * np.tan(np.radians(1)))), ("10", "40", "1", "1.5", "5")),
        (z("-0.67", (r["objective"]["indifferent_a"],)), ("240", "400", "90")),
        (z("0.1191 0.1264 -0.0073 0.0055 0.0096 5.8 50 40 0.0078", (m["cost"]["planner"]["mean"], m["cost"]["lawnmower"]["mean"], *mh(m["primary"]), m["primary"]["p"], -100 * m["primary"]["mean"] / m["cost"]["lawnmower"]["mean"],
            100 * m["primary"]["first_better"], 100 * m["primary"]["first_worse"], m["primary"]["detectable"])) + z("+0.07 0.29", mh(m["wrong_diff"], 100)) + z("-0.0060 0.0023", mh(m["stated_diff"])), ("240", "300", "95")),
        (z("1.77 0.92 0.71 0.81 0.91 0.67 0.88 0.79 0.88 89", (r["factors"]["planner"]["q"], c["as modelled, planner"]["plots_cal"]["mean"], min(cal("planner", "plots_cal")), max(cal("planner", "plots_cal")), c["as modelled, lawnmower"]["plots_cal"]["mean"],
            min(cal("lawnmower", "plots_cal")), max(cal("lawnmower", "plots_cal")), c["path noise x3, planner"]["plots_cal"]["mean"], c["path noise x3, lawnmower"]["plots_cal"]["mean"], 100 * m["planner_legs_above_10"]))
         + z("0.85 0.92 0.56 0.60", (min(three), max(three), c["offset x3, planner"]["area_cal"]["mean"], c["offset x3, lawnmower"]["area_cal"]["mean"])) + z("0.44 0.57 0.93", (c["as modelled, planner"]["area_indep"]["mean"], r["offset_ignored"]["area"]["mean"], r["offset_ignored"]["area_with"]["mean"]))
         + z("0.94 0.95 0.90 0.95 3.3 0.77", (min(v["plots"] for v in gt.values()), max(v["plots"] for v in gt.values()), min(v["area"] for v in gt.values()), max(v["area"] for v in gt.values()), max(v["q"] for v in gt.values()), gt["offset x3"]["area_low"]))
         + z("0.891 0.894", (c["as modelled, planner"]["plots"]["mean"], c["as modelled, lawnmower"]["plots"]["mean"])), ("1.645", "10", "19", "5")),
        (z("+0.0110 0.0100 +0.0084 0.0108 +0.0010 0.0035", (*mh(a["fixed plan"]), *mh(a["survey first"]), *mh(a["20 m only"]))) + z("+0.0149 0.0102 +0.0178 0.0071 +0.0418 0.0142 29", (*mh(g["patches 15 m, known"]), *mh(g["threshold changed"]), *mh(g["wrong: path noise x3"]),
            100 * g["wrong: path noise x3"]["mean"] / g["wrong: path noise x3"]["lawnmower"])) + z("94 334 206 200 -0.57 0.76 +0.49 1.25", (*s["seconds_range"], s["seconds"]["mean"], s["T_star"], *mh(s["minus_240"]), *mh(s["minus_pattern"]))), ("20", "90", "400", "240")),
    ]


@strict
@pytest.mark.parametrize("i", range(5), ids=["M1", "M2", "M4", "M5", "M6"])
def test_answers(res, i):
    cells = answers()
    assert len(cells) == 5
    check(cells[i], *answer_claims(res)[i])


@strict
def test_statements_without_digits(res):
    a, b = res["ablation"], res["before_takeoff"]
    sd = {k: abs(v["stated_diff"]["mean"]) > v["stated_diff"]["half"] for k, v in a.items()}
    assert sd == {"20 m only": False, "survey first": True, "fixed plan": True, "variance": True}
    assert b["90"]["greedy_fixed"] < b["90"]["cost"] and all(b[t]["greedy_fixed"] > b[t]["cost"] for t in ("240", "400"))
    assert all(res["coverage"][f"{w}, {k}"]["plots_cal"]["mean"] + res["coverage"][f"{w}, {k}"]["plots_cal"]["half"] < 0.9 for w in WORLDS for k in ("planner", "lawnmower")), "every interval per plot is too narrow"
    assert res["datasheet"] == (WEEK / "solutions" / "reference_datasheet.md").read_text()


# --------------------------------------------------------------------------------------------- the solution's functions
@pytest.fixture(scope="module")
def sol():
    """Functions of the solved notebook, without running it. The cost table is coarser than in the notebook."""
    nb = json.loads((WEEK / "solutions" / "project_solution.ipynb").read_text())
    src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    names = ("CHOICES", "BELIEF", "TAB", "Z_DRAWS", "KP")
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and (getattr(n.targets[0], "id", "") in names or (isinstance(n.targets[0], ast.Tuple) and getattr(n.targets[0].elts[0], "id", "") == "T")))]
    import hashlib
    g = dict(np=np, stats=stats, ndtr=ndtr, fs=fs, json=json, hashlib=hashlib, ceil=ceil, NC=fs.NC)
    exec(compile(ast.Module(keep, []), "solution", "exec"), g)
    return g


def test_objective(sol):
    c = sol["cost_after"]
    assert c(0.0, 0.6, 1, 1) == pytest.approx(np.arccos(0.6) / np.pi, abs=1e-5)
    rng = np.random.default_rng(0)                                                  # simulation: f ~ N(a, 1), threshold 0, a look with rho^2 = 1/(1 + s2)
    a, rho, n = -0.5, 0.7, 400_000
    f = a + rng.standard_normal(n)
    y = f + sqrt(1 / rho**2 - 1) * rng.standard_normal(n)
    p = ndtr((a + rho**2 * (y - a)) / sqrt(1 - rho**2))
    cost = np.where(p > 0.25, 1.0 * (f < 0), 3.0 * (f > 0))
    assert c(a, rho) == pytest.approx(cost.mean(), abs=4 * cost.std() / sqrt(n))
    assert c(a, 0.0) == pytest.approx(min(ndtr(-a), 3 * ndtr(a)), abs=1e-6)


def test_update_against_the_gp_formula(sol):
    """Sequential updates with the offset in the state equal one batch in the full covariance; new_variance agrees."""
    m, P0 = fs.prior(sol["BELIEF"])
    rng = np.random.default_rng(1)
    l1, l2 = (np.where(rng.uniform(size=fs.NC) < 0.3, q, 0.0) for q in (4.0, 1.5))
    y1, y2 = (rng.standard_normal(fs.NC) * (q > 0) for q in (l1, l2))
    ms, Ps = fs.update(*fs.update(m, P0, l1, y1), l2, y2)
    H = np.vstack([np.hstack([np.eye(fs.NC)[q > 0], np.ones((int((q > 0).sum()), 1))]) for q in (l1, l2)])
    R = np.diag(1 / np.concatenate([l1[l1 > 0], l2[l2 > 0]]))
    G = P0 @ H.T @ np.linalg.inv(H @ P0 @ H.T + R)
    np.testing.assert_allclose(ms, G @ np.concatenate([y1[l1 > 0], y2[l2 > 0]]), atol=1e-8)
    np.testing.assert_allclose(Ps, P0 - G @ H @ P0, atol=1e-8)
    np.testing.assert_allclose(fs.new_variance(fs.update(m, P0, l1, y1)[1], l2), np.diag(Ps)[: fs.NC], atol=1e-8)
    # the offset does not average out: infinite precision everywhere leaves it
    v = fs.update(m, P0, np.full(fs.NC, 1e8), np.zeros(fs.NC))[1]
    assert sqrt(v[fs.NC, fs.NC]) > 0.15


def test_simulator():
    """Plot covariance of drawn fields equals the prior; legs have the stated time; both flights use the same minutes."""
    K = fs.prior(fs.Belief())[1][: fs.NC, : fs.NC]
    F = np.array([fs.Field(fs.World(), i).f for i in range(1500)])
    S = F.T @ F / len(F)
    i, j = np.triu_indices(fs.NC)
    zs = (S - K)[i, j] / np.sqrt((K[i, i] * K[j, j] + K[i, j] ** 2) / len(F))
    assert abs(zs.mean()) < 0.5 and zs.std() == pytest.approx(1, abs=0.35)
    imgs, dt, new = fs.leg((5.0, 5.0, 0.0, None), (65.0, 5.0, 30.0))
    assert dt == pytest.approx(30 / 3 + 2 + 60 / 5) and len(imgs) == 6
    w = fs.lawnmower(10.0, 7)
    a, b = fs.pattern(w, 240.0)[0], fs.pattern(w, 300.0)[0]
    n = lambda legs: sum(c.sum() for _, c in legs)
    assert n(a) < n(b) and fs.pattern(w, 240.0)[1] == pytest.approx(230.3, abs=0.1)
    f = fs.Field(fs.World(), 3)
    g = fs.Field(fs.World(u_offset=0.6), 3)
    np.testing.assert_allclose(f.f, g.f)
    assert g.offset == pytest.approx(3 * f.offset)


def test_planner_keeps_to_the_clock_and_to_the_model(sol):
    b, s2 = sol["BELIEF"], sol["sigma2"]
    f = fs.Field(fs.World(), 5)
    runs = [fs.fly_planner(b, 120.0, sol["make_gain"]("variance"), s2, fs.Field(fs.World(), k), np.random.default_rng(k))[2] for k in (5, 6)]
    assert [w for w, _ in runs[0]] == [w for w, _ in runs[1]], "a variance planner ignores the readings"
    for kw in ({}, dict(overhead=3.0), dict(price=0.1)):
        m, P, legs, t, prom = fs.fly_planner(b, 120.0, sol["make_gain"]("adaptive"), s2, f, np.random.default_rng(0), **kw)
        state, clock = fs.START, 0.0
        for w, c in legs:
            images, dt, state = fs.leg(state, w)
            clock += dt + kw.get("overhead", 0.0)
            assert (c <= fs.image_counts(images, w[2])).all()
        assert t == pytest.approx(min(clock, 120.0)) and prom > 0
    assert t < 120


def test_field_factor_and_area_widening(sol):
    rng = np.random.default_rng(2)
    q = sol["field_factor"]
    assert np.isinf(q(np.ones((8, 4)))) and np.isfinite(q(np.ones((9, 4))))
    zz = rng.uniform(size=(19, 144))
    v = q(zz)
    assert (zz <= v).mean(axis=1).sum() >= 0.9 * 20 - 1e-9 > (zz < v).mean(axis=1).sum()
    r = dict(lo=np.zeros(19), hi=np.ones(19), area=1 + np.arange(19) / 100)
    assert sol["area_widening"](r) == pytest.approx(0.17), "18th smallest of 19 scores"
    assert sol["area_widening"](dict(r, area=np.full(19, 0.5))) == 0


def test_claims_5b(sol):
    """(a) coverage given a path chosen by the readings, also for a selected plot; (b) equal expectations; on a small exact model."""
    rng, n = np.random.default_rng(3), 60_000
    L = np.linalg.cholesky(np.array([[1, 0.5], [0.5, 1]]))
    f = rng.standard_normal((n, 2)) @ L.T
    y1 = f[:, 0] + rng.standard_normal(n)
    second = (y1 < 0).astype(int)                                                  # the second look depends on the first reading
    y2 = f[np.arange(n), second] + 0.5 * rng.standard_normal(n)
    K = L @ L.T
    m, v = np.empty((n, 2)), np.empty((n, 2))
    for s in (0, 1):
        H = np.array([[1, 0], [1 - s, s]], float)
        G = K @ H.T @ np.linalg.inv(H @ K @ H.T + np.diag([1, 0.25]))
        k = second == s
        m[k] = np.column_stack([y1, y2])[k] @ G.T
        v[k] = np.diag(K - G @ H @ K)
    pick = np.argmax(m / np.sqrt(v), axis=1)                                       # a plot selected by looking at the data
    i = np.arange(n)
    hit = np.abs(f - m) <= 1.644854 * np.sqrt(v)
    assert hit.mean() == pytest.approx(0.9, abs=0.005) and hit[i, pick].mean() == pytest.approx(0.9, abs=0.006)
    p = ndtr((m - 0.8) / np.sqrt(v))
    S, R = np.minimum(1 - p, 3 * p).mean(axis=1), np.where(p > 0.25, 1.0 * (f <= 0.8), 3.0 * (f > 0.8)).mean(axis=1)
    assert S.mean() == pytest.approx(R.mean(), abs=4 * (S - R).std() / sqrt(n)) and S.var() < R.var()


def test_compare_holm_seal_verdict(sol, tmp_path):
    r = sol["compare"]([1.0, 2.0, 4.0], [0.0, 2.0, 1.0])
    t = stats.ttest_rel([1.0, 2.0, 4.0], [0.0, 2.0, 1.0])
    assert r["p"] == pytest.approx(t.pvalue) and r["first_worse"] == pytest.approx(2 / 3)
    np.testing.assert_allclose(sol["holm"]([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    assert [sol["verdict"](dict(mean=m, half=1.0)) for m in (-2, 0.5, 2)] == ["planner", "open", "lawnmower"]
    h = sol["seal"](dict(a=1), tmp_path / "p.json")
    assert sol["seal"](dict(a=1), tmp_path / "p.json") == h
    with pytest.raises(AssertionError):
        sol["seal"](dict(a=2), tmp_path / "p.json")


def test_area_interval(sol):
    m, P = fs.prior(sol["BELIEF"])
    (lo, hi), (li, hi_i), mean = sol["area_interval"](m, P)
    assert mean == pytest.approx(ndtr(-0.8 / np.sqrt(np.diag(P)[: fs.NC])).mean()) and hi - lo > 2 * (hi_i - li)


# --------------------------------------------------------------------------------------------------------- the documents
def table(path, start):
    lines = (WEEK / path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(start))
    out = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def test_brief_arithmetic():
    plan = table("brief.md", "| Day | Milestone")
    h = lambda f: sum(float(r[-1]) for r in plan if f(r[1]))
    assert len(plan) == 10 and h(lambda _: True) == 20 and h(lambda m: m.startswith("M")) == 14 and h(lambda m: m == "Report") == 4
    assert "Analysis 14 h, report 4 h, talk and review 2 h" in BRIEF and {f"M{k}" for k in range(8)} <= set(re.findall(r"M\d", " ".join(r[1] for r in plan)))
    mvp = BRIEF.split("### Minimum viable version (about 10 h)")[1].split("## 5.")[0]
    assert sum(int(k) for k in re.findall(r"\((\d) h\)", mvp)) == 10
    for code in ("T=240.0", "h=0.8", "c_fp=1.0, c_fn=3.0", "n_main=300, n_side=100, n_cal=99, n_truth=19, min_coverage=0.85", "pause=3.0", "ell=15.0", "u_pos=6.0", "3 * fs.PATH", "3 * fs.U_OFFSET"):
        assert code in MASTER, code
    assert len(fs.ALTS) * (fs.N - 1) == 33 and len(fs.way_points()) == 97
    assert (fs.PIXEL, fs.PATH, fs.U_OFFSET, fs.U_POS) == (0.3, 0.1, 0.2, 1.5) and fs.U_TILT == pytest.approx(np.radians(1))


def test_rubric_arithmetic():
    text = (WEEK / "solutions" / "rubric.md").read_text()
    c = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| ([ADRT]\d) \| [^|]+ \| (\d+) \|", text, flags=re.M)}
    cat = {k: sum(v for n, v in c.items() if n[0] == k) for k in "ADRT"}
    assert cat == {"A": 44, "D": 12, "R": 32, "T": 12} and sum(cat.values()) == 100 and "analysis 44, datasheet 12, report 32, talk 12" in text
    assert 100 - c["A4"] - c["A5"] - c["T1"] - c["T2"] == 70


def test_templates():
    pages = table("report_template.md", "| Section | Pages")
    assert sum(float(r[1]) for r in pages) == 8.0
    for r in pages[1:]:
        assert f"## {r[0]}" in (WEEK / "report_template.md").read_text() and f"## {r[0]}" in REPORT, r[0]
    assert sum(float(r[-1]) for r in table("talk_outline.md", "| # | Slide")) == 15
    a, b = table("preregistration_template.md", "| | Field"), table("solutions/reference_preregistration.md", "| | Field")
    assert [re.sub(r"\*\*(.+?)\.?\*\*.*", r"\1", r[1]) for r in a] == [r[1] for r in b] and all(r[2] for r in b)
