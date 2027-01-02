"""Checkpoints for Lab 4.13. They mark the numbers in results.json.

Identities and large simulations are tested tightly, results of trained models as statements with room for
differences between machines. Tests of the digits quoted in the prose run only with UQCOURSE_STRICT=1 (author's check).
"""
import json
import os
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: digits of the reference run")
ap = pytest.approx


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1(res):
    r = res["a1"]
    assert r["truth"] == ap(sqrt(2 * 0.05**2 / 12 + 2 * 0.1**2 / 480), rel=1e-6)
    assert r["cr1"] == ap(r["library"], rel=1e-6), "CR1 is what statsmodels returns"
    assert r["cr0"] == ap(r["cr1"] * sqrt(11 / 12), rel=1e-6)
    assert r["boot"] == ap(r["cr0"], rel=0.05), "the cluster bootstrap reproduces CR0"
    assert r["naive"] < r["unpaired"] and r["naive"] < 0.5 * r["cr1"] < r["cluster_score"] / 4
    assert r["icc_diff"] < r["icc_score"]


def test_a2_equal(res):
    a = res["a2"]
    for G in (3, 5, 10, 20, 50):
        q = a[f"equal {G}"]
        assert q["ratio"] == ap(1 - 1 / G, rel=1e-9) and q["ratio_sim"] == ap(q["ratio"], abs=0.05)
        assert q["CR1 t"] == ap(0.95, abs=0.012), "exact for equal sizes and normal cluster means"
        assert 0.44 < q["naive z"] < 0.52, "no better with more clusters"
        assert q["boot"] == ap(q["CR0 z"], abs=0.025)
        # with 40 cases per cluster the cluster means are normal: exact coverages
        assert q["CR1 z"] == ap(2 * stats.t.cdf(1.96, G - 1) - 1, abs=0.016)
        assert q["CR0 z"] == ap(2 * stats.t.cdf(1.96 * sqrt((G - 1) / G), G - 1) - 1, abs=0.018)


def test_a2_unequal(res):
    a = res["a2"]
    for G in (3, 5, 10, 20, 50):
        q = a[f"unequal {G}"]
        assert q["ratio_sim"] == ap(q["ratio"], abs=0.05) and q["ratio"] < 1 - 1 / G and q["eff"] < G
        assert q["CR1 t"] < a[f"equal {G}"]["CR1 t"] + 0.01
    assert a["unequal 5"]["CR1 t"] == ap(0.87, abs=0.02)


def test_a3(res):
    a = res["a3"]
    assert [a[m]["z"] for m in ("5", "10", "40", "200", "10000")] == [48, 28, 13, 9, 8]
    assert [a[m]["t"] for m in ("5", "10", "40", "200", "10000")] == [50, 30, 15, 11, 10]
    for m in ("5", "10", "40", "200", "10000"):
        assert a[m]["sim"] == ap(a[m]["power_t"], abs=0.012) and a[m]["power_z"] < 0.8 <= a[m]["power_t"]
        assert a[m]["naive_plots"] == 205
    assert [a["six flights"][m] for m in ("40", "200", "10000")] == ap([0.35, 0.46, 0.51], abs=0.005)
    assert a["mde six flights, 200 plots"] == ap(0.0304, abs=0.0001)


def test_a4(res):
    for S in (3, 5, 10, 30):
        q = res["a4"][str(S)]
        assert q["seeds"]["coverage"] == ap(q["formula"], abs=0.012)
        assert q["formula"] == ap(2 * stats.t.cdf(stats.t.ppf(0.975, S - 1) / sqrt(1 + S), S - 1) - 1)
        assert q["seeds"]["stated"] == ap(sqrt(1 / S), rel=0.03) and q["seeds"]["true"] == ap(sqrt(1 + 1 / S), rel=0.03)
        assert q["sets"]["stated"] == ap(q["sets"]["true"], rel=0.03) and q["sets"]["coverage"] == ap(0.95, abs=0.01)
        assert q["sets"]["true"] < q["seeds"]["true"]


def test_a5(res):
    a = res["a5"]
    assert a["any_unadjusted"] == ap(0.47, abs=0.05) and a["any_holm"] <= 0.05 + 0.02
    assert a["winner_bias_in_se"] == ap(1.352 / sqrt(2), abs=0.06)
    assert a["winner_first_share"] == ap(0.51, abs=0.04) and a["winner_over_half"] == ap(0.47, abs=0.06)
    assert a["rank_coverage"] >= 0.95 - 0.02


def test_b1_fields(res):
    r, b = res["b1"]["random"], res["b1"]["blocked"]
    assert b["rmse210"] == ap([0.277, 0.287], abs=0.004), "field 210 is the field of Week 4.1"
    assert r["rmse210"] == ap([0.251, 0.209], abs=0.006)
    assert r["wins"] == 12 and r["p"] < 1e-4
    for q in (r, b):
        assert q["se_blocks"] > 3 * q["se_cells"]
        assert q["mean"] == ap(np.mean(q["d_fields"])) and q["half"] == ap(stats.t.ppf(0.975, 11) * np.std(q["d_fields"], ddof=1) / sqrt(12))
    assert b["p"] > 0.05 and b["d210"] > 0 and b["d210"] < 1.96 * b["se_blocks"]


def test_b2_training_sets(res):
    q = res["b2"]["pairs"]
    assert all(v["p_holm"] < 0.05 for v in q.values())
    assert q["hidden cause|joint 1 - staged"]["mean"] > 0.03 and q["control|joint 1 - staged"]["mean"] < 0
    assert q["hidden cause|joint 1 - true concepts"]["mean"] < -0.03
    for v in q.values():
        assert v["se_both"] == ap(np.hypot(v["se_sets"], v["se_test"])) and abs(v["mean"]) > 2.5 * v["se_both"]
    assert q["hidden cause|joint 1 - staged"]["se_test"] > q["hidden cause|joint 1 - staged"]["se_sets"]


def test_b3_equal_cost(res):
    b = res["b3"]
    q = b["recomputed"]
    assert q["in|5 x 12 epochs - 1 x 60"]["mean"] > 0.06 and q["in|5 x 12 epochs - 1 x 60"]["p"] < 0.001
    n = q["in|5 x 60 epochs - 1 x 300"]
    assert abs(n["mean"]) < 0.05 and n["mde"] == ap((stats.t.ppf(0.975, 11) + stats.t.ppf(0.8, 11)) * n["se"])
    assert (b["n_unadjusted"], b["n_holm"]) == (17, 5) and b["mde_published"] == ap(0.075, abs=0.001)
    assert b["family"]["ens 1500 - 300 [in]"]["p_holm"] == ap(0.11, abs=0.005)
    assert b["family"]["ens - one, 60 [in]"]["p_holm"] < 0.01


def test_b4_campaigns(res):
    b = res["b4"]
    for t, ref in (("panel", (0.104, 0.061, 0.068, 0.114)), ("field", (0.119, 0.076, 0.084, 0.112))):
        assert list(b["rmse"][t].values()) == ap(ref, abs=0.006), "the table of Project 3"
    assert b["pairs"]["panel|repair - hybrid"]["p_holm"] < 0.05 and b["pairs"]["field|repair - hybrid"]["mean"] < 0
    assert b["one"]["ratio_median"] > 1.5 and b["one"]["sd_campaigns"] > b["one"]["se_flights_median"]
    for t in ("panel", "field"):
        assert b["ranks"][t]["repair"][0] == 1 and b["ranks"][t]["FLD"][0] >= 2


def test_b5_family(res):
    b = res["b5"]
    assert (b["n_unadjusted"], b["n_holm"]) == (7, 4)
    assert all(b["family"][f"ivr [{n}]"]["p_holm"] <= 0.0255 for n in (30, 50, 72))
    assert b["family"]["total [30]"]["p"] == ap(0.007, abs=0.0005) and b["family"]["total [30]"]["p_holm"] == ap(0.056, abs=0.001)
    assert b["sign_12_of_12"] == ap(0.0005, abs=0.00002)


def test_b6_verdicts(res):
    v = res["b6"]
    assert len(v) == 10 and set(v.values()) <= {"survives", "not resolved", "reversed"}
    assert v["1"] == v["3"] == v["4"] == v["5"] == v["9"] == "survives"
    assert v["2"] == v["6"] == v["10"] == "not resolved"


@pytest.mark.parametrize("folder, key", [("semester3/3.05_ensembles_swag_and_laplace_in_practice", "b1_pairs"),
                                         ("semester3/3.13_active_learning_bayesian_optimisation_experimental_design", "a2")])
@strict
def test_typed_in_numbers_match_their_source(res, folder, key):
    src = WEEK.parents[1] / folder / "results.json"
    if not src.exists():
        pytest.skip("results of the earlier week are not present")
    src = json.loads(src.read_text())[key]
    if key == "b1_pairs":
        for name, row in src.items():
            for s, (m, se) in row.items():
                q = res["b3"]["family"][f"{name} [{s}]"]
                assert (q["mean"], q["se"]) == ap((m, se), abs=0.00011)
    else:
        for name in ("total", "epistemic", "bald", "ivr"):
            for n in ("30", "50", "72"):
                q = res["b5"]["family"][f"{name} [{n}]"]
                assert (q["mean"], q["se"]) == ap((src[name][n]["diff"], src[name][n]["se_diff"]), abs=1e-6)


@strict
def test_digits_quoted_in_the_prose(res):
    a1, b1, b2, b3, b4 = (res[k] for k in ("a1", "b1", "b2", "b3", "b4"))
    assert res["a2"]["equal 5"]["boot"] == ap(0.84, abs=0.005)
    r, b = b1["random"], b1["blocked"]
    assert (1000 * r["mean"], 1000 * r["half"]) == ap((-17.1, 3.2), abs=0.05) and r["p"] == ap(1e-7, rel=0.5)
    assert (1000 * b["mean"], 1000 * b["half"], b["p"], b["wins"]) == ap((-2.5, 5.1, 0.31, 7), abs=0.05)
    assert (1000 * b["d210"], 1000 * b["se_cells"]) == ap((6.0, 1.6), abs=0.05)
    assert all(5 < q["se_blocks"] / q["se_cells"] < 6 for q in (r, b))
    p = b2["pairs"]; j, c, k = (p[x] for x in ("hidden cause|joint 1 - staged", "control|joint 1 - staged", "hidden cause|joint 1 - true concepts"))
    assert (j["mean"], j["se_sets"], j["se_test"], j["se_both"], j["se_seeds"]) == ap((0.050, 0.0018, 0.0038, 0.0042, 0.0008), abs=0.0005)
    assert (c["mean"], c["se_sets"]) == ap((-0.011, 0.0018), abs=0.0005) and (k["mean"], k["se_sets"]) == ap((-0.055, 0.0024), abs=0.0005)
    assert max(v["p_holm"] for v in p.values()) < 0.001 and j["se_seeds"] < j["se_sets"] / 2 and any(v["se_seeds"] > v["se_sets"] for v in p.values())
    q = b3["recomputed"]["in|5 x 12 epochs - 1 x 60"]
    assert (q["mean"], q["se"]) == ap((0.118, 0.010), abs=0.0006)
    q = b3["recomputed"]["in|5 x 60 epochs - 1 x 300"]
    assert q["mde"] == ap(0.05, abs=0.004) and (sqrt(q["v_data"]), sqrt(q["v_init"]), q["se_test"]) == ap((0.050, 0.046, 0.012), abs=0.0006)
    f = b3["family"]
    assert f["ens - SWAG, 300 [in]"]["p_holm"] > 0.05
    P = b4["pairs"]
    for key, m, se, h in (("panel|repair - hybrid", -0.0076, 0.0013, 0.0005), ("field|repair - hybrid", -0.0072, 0.0025, 0.043),
                          ("panel|FLD - direct", -0.0097, 0.0038, 0.052), ("field|FLD - direct", 0.0081, 0.0045, 0.099)):
        assert (P[key]["mean"], P[key]["se"], P[key]["p_holm"]) == ap((m, se, h), abs=0.0006)
    assert 6 * P["field|repair - hybrid"]["p"] == ap(0.09, abs=0.005) and b4["ranks"]["field"]["repair"] == [1, 2] == b4["ranks"]["field"]["hybrid"]
    assert (1000 * b4["one"]["sd_campaigns"], 1000 * b4["one"]["se_flights_median"]) == ap((0.61, 0.30), abs=0.006)
    assert list(res["b6"].values()) == ["survives", "not resolved", "survives", "survives", "survives", "not resolved", "survives", "not resolved", "survives", "not resolved"]
