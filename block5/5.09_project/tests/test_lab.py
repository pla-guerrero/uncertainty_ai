"""Checkpoints for Project 5. They mark the numbers in results.json.

Structure and theory are checked for any settings; values of the teaching world only if the settings of the reference are
in use, with bounds that leave room for another seed or for your own random numbers. Which flight wins is not marked.
Milestones left out (minimum viable version) are skipped.
"""
import json
from math import acos, pi, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
FLIGHTS = ("lawnmower", "planner")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def need(res, *keys):
    node = res
    for k in keys:
        if not isinstance(node, dict) or node.get(k) in (None, {}, []):
            pytest.skip(f"no {'/'.join(keys)} in the results")
        node = node[k]
    return node


def standard(res):
    s = res["settings"]
    if (s["T"], s["h"], s["c_fp"], s["c_fn"], s["alpha"]) != (240.0, 0.8, 1.0, 3.0, 0.1):
        pytest.skip("known values of the reference settings")


def check_pair(r):
    n = r["n"]
    assert r["half"] == pytest.approx(stats.t.ppf(0.975, n - 1) * r["se"], rel=1e-9) and r["sd"] == pytest.approx(r["se"] * sqrt(n), rel=1e-9)
    assert r["p"] == pytest.approx(2 * stats.t.sf(abs(r["mean"]) / r["se"], n - 1), rel=1e-6)
    assert r["detectable"] == pytest.approx((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * r["se"], rel=1e-6)


def check_holm(family):
    ps = sorted(r["p"] for r in family)
    for r in family:
        i = ps.index(r["p"])
        assert r["holm"] == pytest.approx(min(1, max((len(ps) - j) * ps[j] for j in range(i + 1))), rel=1e-6)


def test_m1_reading(res):
    for z, r in res["reading"].items():
        assert sum(r["shares"]) == pytest.approx(1)
        assert r["drawn"] < r["formula"] < 2 * r["drawn"], f"{z} m: the displacement term is a cautious approximation"
    standard(res)
    assert [res["reading"][z]["sd"] for z in ("10", "20", "40")] == pytest.approx([0.339, 0.732, 2.005], abs=1e-3)
    assert res["stressed_share"] == pytest.approx(0.21, abs=0.03)


def test_m2_objective_and_pattern(res):
    o = res["objective"]
    assert o["equal_costs_at_zero"] == pytest.approx(acos(0.6) / pi, abs=1e-4) and o["table_gap"] < 2e-3
    assert o["most_valuable_a"] == pytest.approx(o["indifferent_a"], abs=0.11), "a look is worth most where both actions cost the same"
    b = res["before_takeoff"]
    assert b["no flight"] > b["90"]["cost"] > b["240"]["cost"] > b["400"]["cost"]
    standard(res)
    assert (b["240"]["altitude"], b["240"]["lines"]) == (10.0, 7) and b["240"]["cost"] == pytest.approx(0.1223, abs=5e-4)


def test_m3_sealed(res):
    files = [p for p in (WEEK / "preregistration.json", WEEK / "solutions" / "preregistration.json") if p.exists()]
    assert res["sha256"] in [json.loads(p.read_text())["sha256"] for p in files], "the sealed file does not belong to these results"
    check_pair(res["pilot"])


def test_m4_primary(res):
    m = res["main"]
    assert m["primary"]["n"] == res["settings"]["n_main"], "the unit is the field"
    for k in ("primary", "wrong_diff", "stated_diff"):
        check_pair(m[k])
    for key, d in (("cost", "primary"), ("stated", "stated_diff"), ("wrong", "wrong_diff")):
        assert m[d]["mean"] == pytest.approx(m[key]["planner"]["mean"] - m[key]["lawnmower"]["mean"], abs=1e-9)
    assert m["stated_diff"]["sd"] < m["primary"]["sd"]
    for k in FLIGHTS:                                                         # brief, 5B (b), up to the approximation of the displacement
        assert abs(m["optimism"][k]["mean"]) < 2 * m["optimism"][k]["half"]


def test_m5_factors_and_believed_world(res):
    c = res["coverage"]
    for k in FLIGHTS:
        assert 1.4 < res["factors"][k]["q"] < 2.3 and res["factors"][k]["w"] >= 0
        r = c[f"as modelled, {k}"]
        assert r["plots_cal"]["n"] == res["settings"]["n_main"]
        # expectation between 1 - alpha and 1 - alpha + about 1/(K + 1), plus the scatter of the 99 calibration fields
        assert abs(r["plots_cal"]["mean"] - (1 - res["settings"]["alpha"])) < 0.04
        assert r["area_cal"]["mean"] > 1 - res["settings"]["alpha"] - 0.05
        assert r["area_indep"]["mean"] < r["area"]["mean"] - 0.2, "plots of a field are not independent"
    assert abs(c["as modelled, planner"]["plots"]["mean"] - c["as modelled, lawnmower"]["plots"]["mean"]) < 0.03, "a path chosen by the readings does not cost coverage"


def test_m5_wrong_worlds(res):
    c = res["coverage"]
    standard(res)
    for k in FLIGHTS:
        good = c[f"as modelled, {k}"]["plots_cal"]["mean"]
        for w in res["settings"]["worlds"]:
            assert c[f"{w}, {k}"]["plots_cal"]["mean"] < good
    assert c["offset x3, planner"]["area_cal"]["mean"] < 0.75 and c["path noise x3, planner"]["plots_cal"]["mean"] < 0.86


def test_m5_ground_truth(res):
    a = res["settings"]["alpha"]
    for name, r in need(res, "ground_truth").items():
        assert 1 - a - 0.02 <= r["plots"] <= 1 - a + 1 / (res["settings"]["n_truth"] + 1) + 0.02, name
        assert r["area"] > 1 - a - 0.03 and r["area_low"] <= r["area"], name
    o = need(res, "offset_ignored")
    assert o["width"] < o["width_with"] and o["area"]["mean"] < o["area_with"]["mean"] - 0.1


def test_m6_ablation(res):
    a = need(res, "ablation")
    assert set(a) == {"20 m only", "survey first", "fixed plan", "variance"}
    for r in a.values():
        check_pair(r)
    check_holm(list(a.values()))


def test_m6_cases(res):
    g = need(res, "regimes")
    assert len(g) == 5 + len(res["settings"]["worlds"])
    check_holm(list(g.values()))
    for r in g.values():
        check_pair(r)
        v = lambda q: "planner" if q["mean"] + q["half"] < 0 else "lawnmower" if q["mean"] - q["half"] > 0 else "open"
        assert r["by_cost"] == v(r) and r["mean"] == pytest.approx(r["planner"] - r["lawnmower"], abs=1e-9)
        assert "stated" not in r or r["before_takeoff"] == v(r["stated"])
    standard(res)
    assert g["wrong: path noise x3"]["mean"] > 0 and g["threshold changed"]["mean"] > 0, "the pattern wins these two"


def test_m6_stopping(res):
    s = need(res, "stopping")
    check_pair(s["minus_240"]); check_pair(s["minus_pattern"])
    assert 0 < s["seconds_range"][0] <= s["seconds"]["mean"] <= s["seconds_range"][1] <= 400
    assert s["promised"] == pytest.approx(s["gained"], abs=0.06), "promised and realised gain agree if the model is right"


def test_m7_verdict_and_trial(res):
    p, s = res["main"]["primary"], res["settings"]
    want = "planner" if p["mean"] < 0 and p["p"] < 0.05 and res["coverage"]["as modelled, planner"]["area"]["mean"] >= s["min_coverage"] else "lawnmower"
    assert res["adopted"] == want, "the sealed rule"
    t = need(res, "trial")
    base = res["main"]["cost"]["lawnmower"]["mean"]
    power = lambda n: (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * p["sd"] / sqrt(n) / base
    for n, d in t["detectable"].items():
        assert d == pytest.approx(power(int(n)), rel=1e-6)
    for share, n in t["fields"].items():
        assert power(n) <= int(share) / 100 < power(n - 1)


def test_m7_datasheet(res):
    t = res["datasheet"]
    first = lambda text: [line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Field")]
    assert first(t) == first((WEEK / "datasheet_template.md").read_text()), "the fields of the template, in its order"
    for line in t.splitlines():
        if line.startswith("| "):
            assert len(line.split("|")[2].strip()) > 3 and "TODO" not in line
    assert res["sha256"][:16] in t and "SIMULATED" in t
