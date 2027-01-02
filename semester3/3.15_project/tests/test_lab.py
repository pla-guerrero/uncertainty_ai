"""Checkpoints for Project 3. They mark the numbers in results.json.

M1 to M6 are simulations and do not depend on your data: their checks apply to any run that keeps the stated sizes.
M7 depends on the data: structural checks apply to any manifest, known values only to the stand-in (results["standin"]).
Bounds are theory where there is one, otherwise wide enough for another version of torch or another seed.
"""
from math import ceil, pi, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
LEVEL = 0.90
SETS = ("within", "new flights, panels", "new flights, field")
ROWS = ("spread", "learned noise", "propagated budget", "spread + noise", "spread + noise + hidden rows", "counted twice")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def need(res, *keys):
    """Skip a test when the data set did not have the product it marks."""
    node = res
    for k in keys:
        if not isinstance(node, dict) or k not in node or node[k] in (None, {}, []):
            pytest.skip(f"results have no {'/'.join(keys)} for this data set")
        node = node[k]
    return node


def test_m0_settings(res):
    s = res["settings"]
    assert s["alpha"] == pytest.approx(0.10) and s["n_campaigns"] >= 10 and s["members"] >= 3
    assert s["depth_30"] == pytest.approx(0.40, abs=1e-3)
    assert s["slope"]["30"] == pytest.approx(-0.0054, abs=1e-4), "Week 1.8: -0.54 % per degree at 30 degrees"
    assert s["rate"] == pytest.approx(s["sun_30"] / abs(s["slope"]["30"])) and s["sun"] > s["sun_30"]


def test_m1_baseline_is_fair(res):
    b = res["baseline"]
    assert sum(b["shares"].values()) == pytest.approx(1)
    assert b["z_rms"] == pytest.approx(1, abs=0.10), "the budget of the baseline must be right in the training season"
    assert max(b["shares"], key=b["shares"].get) == "sun drift"


def test_m2_choice_of_the_weight_decay(res):
    w = res["weight_decay"]
    best = {key: float(min(w, key=lambda k: w[k][key])) for key in ("patches", "flights")}
    assert res["settings"]["decay"] == best["flights"]
    assert best["patches"] < best["flights"], "held-out patches favour the network that stores the flights"
    for v in w.values():
        assert v["patches"] < v["flights"]


def test_m2_errors(res):
    w, p, f = (res["rmse"][k] for k in SETS)
    assert w["hybrid"] < w["repair"] and p["hybrid"] > p["repair"], "the network wins on held-out patches and loses in new flights"
    assert p["hybrid"] > 1.15 * w["hybrid"] and p["FLD"] == pytest.approx(w["FLD"], rel=0.1)
    assert f["hybrid"] < f["FLD"] and f["direct"] > f["hybrid"]
    c = res["repair"]
    assert -0.0075 < c["c0"] < -0.005 and c["c1"] < 0, "the drift per degree grows with the sun angle"
    k = res["correction_at_60"]
    assert k["true"] < k["repair"] < 0 and k["true"] < k["hybrid"] < 0, "both corrections are too small outside the training range"


def test_m3_ablation(res):
    a = res["ablation"]
    for name in SETS:
        t = a[name]
        assert set(ROWS) <= set(t)
        order = [t[r]["coverage"] for r in ("spread", "learned noise", "spread + noise", "spread + noise + hidden rows", "counted twice")]
        assert order == sorted(order), "adding variance cannot lower the coverage"
        assert t["spread"]["score"] == max(t[r]["score"] for r in ROWS)
    w, p, f = (a[k] for k in SETS)
    assert w["spread + noise"]["coverage"] == pytest.approx(LEVEL, abs=0.05), "right on the patches of its own flights"
    assert p["spread + noise"]["coverage"] < w["spread + noise"]["coverage"] - 0.05, "and too narrow in new ones"
    assert f["spread + noise"]["coverage"] < p["spread + noise"]["coverage"], "the field adds the hidden rows"
    assert w["counted twice"]["coverage"] > 0.97, "counting twice is visible where the learned noise is right"
    c = res["component_sd"]["new flights, field"]
    assert c["spread"] < 0.3 * c["learned noise"] and c["spread"] < 0.3 * c["rmse"]


def test_m3_flight_mean(res):
    m = need(res, "flight_mean")                # may be cut, brief section 4
    i, c = m["learned noise as independent"], m["rows with their correlation"]
    assert i["u"] < c["u"] and i["coverage"] < c["coverage"] and i["coverage"] < 0.75


def test_m4_calibration(res):
    s, st = res["split"], res["settings"]
    K, m = st["K_cal"], st["m"]
    assert K + 1 >= 10
    assert s["coverage_within"] == pytest.approx(LEVEL, abs=0.02)
    assert s["coverage_patches"] < LEVEL - 0.04 and s["q_patches"] < s["q_flights"], "patches of the training flights are not exchangeable with those of a new flight"
    # the theorem gives at least 0.90 on average over calibration sets; the mean over a dozen campaigns scatters by about 0.01
    assert LEVEL - 0.03 <= s["coverage_flights"] < LEVEL + 1 / (K + 1) + 1 / (K * m) + 0.03
    assert res["q_median"]["hybrid"] > stats.norm.ppf(0.95)


def test_m4_decision(res):
    v, c = res["verdict"], res["comparison"]
    for name, new, base in (("against FLD", "hybrid, calibrated", "FLD, budget"), ("against repair", "hybrid, calibrated", "repair, calibrated"), ("direct against FLD", "direct, calibrated", "FLD, budget")):
        d = v[name]["difference"]
        assert d["mean"] == pytest.approx(c[new]["score"] - c[base]["score"], abs=1e-9) and d["lower"] < d["mean"] < d["upper"]
        assert v[name]["worth_using"] == (d["upper"] < 0 and c[new]["coverage"] >= 0.85)
    assert v["against FLD"]["worth_using"] and not v["against repair"]["worth_using"] and not v["direct against FLD"]["worth_using"]
    assert c["repair, calibrated"]["score"] < c["FLD, budget"]["score"]


def test_m4_learning_curve(res):
    lc = res["learning_curve"]
    K = sorted(lc, key=int)
    assert len(K) >= 3 and lc[K[-1]]["hybrid"]["score"] < lc[K[0]]["hybrid"]["score"]
    assert lc[K[0]]["hybrid"]["against FLD"]["upper"] > 0, "with few flights the network does not pass"
    for k in K:
        assert lc[k]["repair"]["score"] < lc[k]["hybrid"]["score"]
        assert lc[k]["hybrid"]["coverage"] > 0.85, "calibration repairs the coverage at the price of the width"


def test_m5_shifts(res):
    s = res["shift"]
    assert {"late", "low sun", "haze"} <= set(s)
    for w in s.values():
        v = w["verdict"]
        assert v["worth_using"] == (v["difference"]["upper"] < 0 and w["hybrid, calibrated"]["coverage"] >= 0.85)
    assert s["late"]["hybrid, calibrated"]["coverage"] > 0.85
    for bad in ("low sun", "haze"):
        assert s[bad]["hybrid, calibrated"]["coverage"] < 0.8 and not s[bad]["verdict"]["worth_using"]
    assert s["low sun"]["direct, calibrated"]["rmse"] > 5 * s["low sun"]["hybrid, calibrated"]["rmse"], "the direct network extrapolates without constraint"


def test_m5_alarms_and_recalibration(res):
    a, r, n = res["alarms"], res["recalibrated"], res["settings"]["n_campaigns"]
    assert a["same season"]["support"] == 0 and a["haze"]["support"] == 0 and a["low sun"]["support"] == 1
    # false alarms: in one campaign Beta(1, 20), mean 1/21, sd 0.045; here the mean over n campaigns
    assert a["same season"]["null_test"] == pytest.approx(1 / 21, abs=4 * stats.beta.std(1, 20) / sqrt(n))
    assert a["haze"]["null_test"] > 0.25
    assert r["late_panels"]["after"] >= LEVEL - 0.03 and r["late"]["q"] >= res["q_median"]["hybrid"]
    assert r["low_sun_calibration_flights"] == 0 and r["low_sun_q"] == "infinite"


def test_m5_abstention(res):
    a = need(res, "abstention")                 # may be cut, brief section 4
    assert a["learned noise"]["low_sun_kept"] > 0.6, "the darker scene has the smaller learned noise"
    assert a["distance from the training range"]["low_sun_kept"] < 0.01
    assert a["distance from the training range"]["rmse_kept"] < a["all"]


def test_m6_blindness(res):
    b = res["blind"]
    a = b["as stated"]
    for world in ("path x10", "slope"):
        assert b[world]["apparent"] == a["apparent"] and b[world]["q"] == a["q"], "Claim 1 of the brief: the labels are the same, number by number"
        assert b[world]["true"] < a["true"] - 0.03
    assert b["scale x3"]["apparent"] == pytest.approx(a["apparent"], abs=0.02) and b["scale x3"]["true"] < a["true"] - 0.1
    assert b["haze x4"]["apparent"] < 0.8, "haze is in the labels of the flight"
    # bias from a reflectance slope, d * slope * 2.8 nm * E_out / pi / (1 - d), at the default scene; the season is close to it
    assert b["slope"]["mean_error"] - a["mean_error"] == pytest.approx(0.4 * 2e-4 * 2.8 * 1200 / pi / 0.6, rel=0.1)
    g = b["increment_response"]
    assert g["hybrid"]["mean"] == pytest.approx(1, abs=1e-9) and g["hybrid"]["sd"] < 1e-9, "Claim 2"
    assert g["direct"]["sd"] > 1e-3


def test_tables_are_complete(res):
    C = res["components"]
    assert len(C) >= 4
    for name, row in C.items():
        for col in ("measures", "missing_from_it", "needs", "demonstrated"):
            assert len(row.get(col, "").strip()) > 10, f"{name}: the cell '{col}' is empty"
        assert any(ch.isdigit() for ch in row["demonstrated"]), f"{name}: 'demonstrated' needs a number"
    B = res["blind_table"]
    assert len(B) >= 6
    for name, cells in B.items():
        assert len(cells) == 2 and cells[0].lower().startswith(("yes", "no")) and len(cells[1]) > 5, name
    for row in ("scale", "session", "path"):
        assert any(k.startswith(row) and v[0].lower().startswith("no") for k, v in B.items()), f"{row} is hidden from injected labels"


def test_m7_structure(res):
    o = res["own"]
    assert o["flights_needed"] == ceil(1 / 0.10) - 1 == 9
    assert o["largest_level"] == pytest.approx(o["n_reference_flights"] / (o["n_reference_flights"] + 1))
    if "leave one flight out" in o:
        assert (o["leave one flight out"]["q"] == "infinite") == (len(o["leave one flight out"]["rmse"]) < 9)


def test_m7_within_the_flight(res):
    w = need(res, "own", "within")
    for r in w.values():
        assert 0 <= r["coverage"] <= 1 and r["rmse"] > 0
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    c = res["own"]["calibration"]
    for cam, gain in (("in", 298.8), ("out", 288.8)):
        assert c[cam]["gain"] == pytest.approx(gain, rel=1e-3) and c[cam]["K"] == pytest.approx(0.5, abs=0.01) and sqrt(c[cam]["read"]) == pytest.approx(4, abs=0.1)
    assert w["hybrid"]["rmse"] < 0.1 * w["one depth"]["rmse"], "the network has learned the depth map"
    assert w["hybrid"]["coverage"] > 0.85 and w["one depth"]["coverage"] < 0.1


def test_m7_other_flight(res):
    o, w = need(res, "own", "other flight"), need(res, "own", "within")
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    assert o["hybrid"]["rmse"] > 10 * w["hybrid"]["rmse"] and o["hybrid"]["coverage"] < 0.2, "the depth map of one flight does not belong to another"
    assert o["one depth"]["coverage"] > 0.85
