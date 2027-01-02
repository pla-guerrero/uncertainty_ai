"""Checkpoints for Project 4. They mark the numbers in results.json.

The simulated campaigns (M2, M7) do not depend on your data: their bounds are theory where there is one, otherwise wide.
The campaign of M1 to M6 may be yours: structure is checked for any data, known values only on the stand-in.
Milestones left out (minimum viable version) are skipped.
"""
import json
from math import ceil, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
METHODS = ("FLD", "repair", "network")
ROWS = ("signal noise", "reference noise", "haze drift", "correction", "scale", "session", "path height")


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


def standin(res):
    if not res["campaign"]["standin"]:
        pytest.skip("known values of the generated campaign")


def test_m0_choices(res):
    s, d = res["settings"], res["campaign"]["days"]
    assert s["units_needed"] == ceil((1 - s["alpha"]) / s["alpha"] - 1e-9)
    assert d["calibration"] >= s["units_needed"], "too few calibration days for the level"
    assert d["test"] >= 4 and d["training"] >= s["days"]["min_training"]


def test_m1_calibration_and_budget(res):
    c, b = res["campaign"]["calibration"], res["baseline"]
    assert sum(b["shares"].values()) == pytest.approx(1)
    assert b["z2"]["n"] == res["campaign"]["days"]["training"], "the unit of the check is the day"
    standin(res)
    for cam, gain in (("in", 298.8), ("out", 288.8)):
        assert c[cam]["gain"] == pytest.approx(gain, rel=1e-3) and c[cam]["K"] == pytest.approx(0.5, abs=0.01) and sqrt(c[cam]["read"]) == pytest.approx(4, abs=0.1)
    assert abs(b["z2"]["mean"] - 1) < 2 * b["z2"]["half"]


def test_m1_minimum_viable(res):
    m = res["minimum_viable"]
    assert m["largest_level"] == pytest.approx(m["days"] / (m["days"] + 1))
    for f in m["flights"].values():
        assert sum(f["shares"].values()) == pytest.approx(1) and set(f["shares"]) == set(ROWS) and f["u_median"] > 0
    if res["standin"]:
        assert list(m["flights"]) == ["flight_fov"] and m["refused"] == ["flight_demo"]
        assert max(m["flights"]["flight_fov"]["shares"], key=m["flights"]["flight_fov"]["shares"].get) == "correction"


def test_m2_weight_decay_and_spread(res):
    w = res["weight_decay"]
    assert res["decay"] == float(min(w, key=lambda k: w[k]["mean"]))
    s = need(res, "spread_check")
    assert s["repair, init"]["ratio"] == "infinite", "a convex fit has no spread between starting values"
    for m in ("repair", "network"):
        assert s[f"{m}, day"]["spread"] > s[f"{m}, pass"]["spread"] > s[f"{m}, init"]["spread"]
    assert s["network, init"]["ratio"] > 4, "starting values alone understate the error"
    assert 0.85 < s["repair, day"]["ratio"] < 1.6 and s["network, day"]["ratio"] < 0.4 * s["network, init"]["ratio"]


def test_m3_sealed_before_the_test_days(res):
    assert len(res["sha256"]) == 64
    o = res["opened"]
    assert o[:3] == ["training", "calibration", "test"] and o.count("test") == 1
    files = [p for p in (WEEK / "preregistration.json", WEEK / "solutions" / "preregistration.json") if p.exists()]
    assert res["sha256"] in [json.loads(p.read_text())["sha256"] for p in files], "the sealed file does not belong to these results"


def test_m4_reporting(res):
    n = res["campaign"]["days"]["test"]
    for m in METHODS:
        assert res["test"][m]["score"]["n"] == n and 0 <= res["test"][m]["coverage"]["mean"] <= 1
    fam = res["family"]
    assert len(fam) == len(res["settings"]["family"])
    ps = sorted(r["p"] for r in fam.values())
    for k, r in fam.items():
        a, b = k.split(" - ")
        assert r["mean"] == pytest.approx(res["test"][a]["score"]["mean"] - res["test"][b]["score"]["mean"], abs=1e-9)
        assert r["p"] == pytest.approx(2 * stats.t.sf(abs(r["mean"]) / r["se"], n - 1), rel=1e-6)
        assert r["detectable"] == pytest.approx((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * r["se"], rel=1e-6)
        i = ps.index(r["p"])
        assert r["holm"] == pytest.approx(min(1, max((len(ps) - j) * ps[j] for j in range(i + 1))), rel=1e-6)
    ok = lambda a, b: fam[f"{a} - {b}"]["mean"] < 0 and fam[f"{a} - {b}"]["holm"] < 0.05 and res["test"][a]["coverage"]["mean"] >= res["settings"]["min_coverage"]
    want = "network" if ok("network", "FLD") and ok("network", "repair") else "repair" if ok("repair", "FLD") else "FLD"
    assert res["product"] == want, "the adoption rule of the brief"


def test_m5_gates(res):
    for g in res["gates"].values():
        assert sum(g[k] for k in ("reported", "support", "null test", "requirement")) == pytest.approx(1)
    standin(res)
    assert res["gates"]["low sun"]["support"] == 1 and res["gates"]["haze"]["support"] == 0
    assert res["gates"]["low sun"]["half_median"] < res["gates"]["test"]["half_median"], "the darker scene states the smaller uncertainty"


def test_m5_gates_over_campaigns(res):
    g = need(res, "gates_sim")
    # exchangeable days: P(alarm) <= 1/16; the mean over 40 campaigns scatters by about 0.01
    assert g["test"]["days_alarmed"] < 1 / 16 + 0.03 and g["haze"]["days_alarmed"] > 0.35 and g["low sun"]["support"] == 1
    assert g["haze"]["coverage_reported"] > g["haze"]["coverage_all"] + 0.15


def test_m6_drivers(res):
    d = res["drivers"]
    for s in d.values():
        assert sum(s[r] for r in ROWS) == pytest.approx(1)
    u = [d[s]["u"] for s in ("patch", "flight", "day", "campaign")]
    assert u == sorted(u, reverse=True) and d["campaign"]["signal noise"] < d["patch"]["signal noise"]
    assert d["campaign"]["scale"] * d["campaign"]["u"] ** 2 == pytest.approx(d["patch"]["scale"] * d["patch"]["u"] ** 2, rel=0.25), "the scale does not average out; the rest is the scatter of F"
    standin(res)
    lead = {s: max(ROWS, key=lambda r: d[s][r]) for s in d}
    assert lead["patch"] == "haze drift" and lead["campaign"] == "scale"


def test_m7_units(res):
    u = need(res, "units")
    K, m, a = 15, 36, res["settings"]["alpha"]
    for name in ("repair, day", "network, day", "repair in haze x3, day"):
        # brief, 5B: between 1 - alpha and 1 - alpha + (1 + 1/m)/(K + 1), up to the scatter over campaigns
        assert 1 - a - 2 * u[name]["half"] <= u[name]["mean"] <= 1 - a + (1 + 1 / m) / (K + 1) + 2 * u[name]["half"]
    for m_ in ("repair", "network", "repair in haze x3"):
        assert u[f"{m_}, patch"]["q"] < u[f"{m_}, day"]["q"]
    assert u["repair, budget, k = 1.645"]["mean"] == pytest.approx(1 - a, abs=0.03) and u["repair in haze x3, budget, k = 1.645"]["mean"] < 1 - a - 0.15


def test_m7_error_bar(res):
    e = need(res, "error_bar")
    for r in e.values():
        assert r["covers_own"] > r["covers"] and r["sd_between_campaigns"] > r["rms_se_over_days"]
    assert e["repair - FLD"]["covers_own"] > 0.85
    f = res["campaigns"]["panels"]["family"]
    assert f["repair - FLD"]["mean"] + f["repair - FLD"]["half"] < 0 < f["network - repair"]["mean"] - f["network - repair"]["half"]


def test_m7_interventions(res):
    w = need(res, "interventions")
    good, bad = w["as stated"], w["haze x3"]
    for r in ROWS:
        v = good["rows"][r]
        assert abs(v["found"] - v["stated"]) < 2 * v["half"] + 0.01, r
    assert good["mse"]["mean"] / good["stated_variance"] == pytest.approx(1, abs=0.25)
    assert bad["rows"]["haze drift"]["stated"] == pytest.approx(good["rows"]["haze drift"]["stated"], abs=0.02)
    assert bad["rows"]["haze drift"]["found"] > 0.7 and bad["mse"]["mean"] / bad["stated_variance"] > 3


def test_m7_supports(res):
    s = need(res, "supports")
    for r in s.values():
        assert abs((r["rms_error"] / r["stated"]) ** 2 - 1) < 2 * r["half_of_squares"] + 0.05
    assert s["campaign"]["divided_by_root_n"] < 0.3 * s["campaign"]["rms_error"]


def test_m7_planning(res):
    p = need(res, "planning")
    sd = res["error_bar"]["repair - FLD"]["sd_days"]
    for D, r in p.items():
        D = int(D)
        assert r["largest_level"] == pytest.approx(D / (D + 1))
        assert r["detectable"] == pytest.approx((stats.t.ppf(0.975, D - 1) + stats.t.ppf(0.8, D - 1)) * sd / sqrt(D), rel=1e-6)


def test_m8_datasheet(res):
    t = res["datasheet"]
    template = (WEEK / "datasheet_template.md").read_text()
    first = lambda text: [line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Field")]
    assert first(t) == first(template), "the fields of the template, in its order"
    for line in t.splitlines():
        if line.startswith("| "):
            assert len(line.split("|")[2].strip()) > 3 and "TODO" not in line
    assert res["sha256"][:16] in t
    if res["campaign"]["standin"]:
        assert "GENERATED" in t
