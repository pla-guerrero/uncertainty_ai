"""Checkpoints for Lab 5.4. They mark the numbers in results.json."""
import os
from math import acos, e, pi, sqrt
from pathlib import Path

import pytest
from scipy.stats import norm

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of quoted digits; set UQCOURSE_STRICT=1")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_update(res):
    a = res["a1"]
    assert a["batch_gap"] < 1e-9, "two legs in sequence must equal one batch"
    assert a["cov_gap"] < 1e-12, "the covariance must not depend on the readings"
    assert a["mean_gap"] > 0.5
    assert a["stressed_prior"] == pytest.approx(norm.sf(0.8), abs=1e-6)


def test_a1_learned_length_scale(res):
    a = res["a1"]
    assert a["var_fixed"] == pytest.approx([0.531, 0.117], abs=0.002)
    assert a["var_mix_q95"] - a["var_mix_q05"] > 0.3, "with an unknown length-scale the variance depends on the data"
    assert a["p_true"] == pytest.approx(0.92, abs=0.04)


def test_a2_expected_error(res):
    a = res["a2"]
    assert a["zero"] == pytest.approx(acos(0.6) / pi, abs=1e-5) and a["zero_exact"] == pytest.approx(acos(0.6) / pi, abs=1e-9)
    assert a["formula"] == pytest.approx(0.2089, abs=2e-4)
    assert a["mc"] == pytest.approx(a["formula"], abs=4 * sqrt(0.2 * 0.8 / 400_000))
    assert a["table_gap"] < 0.002
    g0, g2 = a["looks"]["0.0"], a["looks"]["2.0"]
    assert g0 == pytest.approx([0.2500, 0.3041, 0.3524], abs=2e-4) and g2 == pytest.approx([0.00052, 0.00231, 0.00550], abs=2e-5)
    assert g0[1] - g0[0] < g0[0], "diminishing returns at the threshold"
    assert g2[1] - g2[0] > 3 * g2[0], "increasing returns far from it"


def test_a3_greedy(res):
    a = res["a3"]
    assert a["bound"] == pytest.approx(1 - 0.75**4)
    assert a["bound"] <= a["ratio_min"] <= a["ratio_mean"] <= 1 + 1e-9
    assert a["ratio_min"] > 0.98 and a["optimal"] >= 95
    v = a["violations"]
    assert a["trials"] == 1000 and v["information"] == 0, "information about the field is submodular"
    assert v["field_mean"] == pytest.approx(74, abs=30) and v["area"] == pytest.approx(879, abs=40)


def test_a3_routes(res):
    r = res["a3"]["route"]
    assert r["gain_mean"] == pytest.approx(0.772, abs=0.03) and r["rate_mean"] == pytest.approx(0.892, abs=0.03)
    assert r["gain_min"] < 1 - 1 / e, "the bound for equal costs is broken under a travel budget"
    assert r["below_bound_gain"] > r["below_bound_rate"]


def test_a4_camera_and_pattern(res):
    a = res["a4"]
    assert [a["sigma"][k] for k in ("10", "20", "40")] == pytest.approx([0.3162, 0.7211, 2.0], abs=1e-3)
    p = a["patterns"]
    assert [(p[t]["z"], p[t]["n"]) for t in ("90", "150", "240", "400")] == [(40, 2), (20, 4), (10, 7), (10, 12)]
    assert [p[t]["first"] for t in ("90", "150", "240", "400")] == pytest.approx([78.6, 137.1, 230.3, 380.3], abs=0.1)
    assert [100 * p[t]["error"] for t in ("90", "150", "240", "400")] == pytest.approx([11.15, 7.47, 5.86, 4.74], abs=0.02)


def test_a5_planner(res):
    a = res["a5"]
    assert a["n_way"] == 97
    assert a["distinct_variance"] == 1 and a["same_as_offline"], "a variance planner has nothing to learn from the readings"
    assert a["distinct_area"] == 5
    assert a["lawn_error"] < min(a["offline_area_error"], a["offline_var_error"]), "the tuned pattern is the better fixed plan here"
    assert [100 * a[k] for k in ("lawn_error", "offline_area_error", "offline_var_error")] == pytest.approx([5.86, 6.25, 6.25], abs=0.03)
    assert a["lawn_var"] < a["offline_var_var"]


def test_a6_primary_comparison(res):
    a = res["a6"]
    d = a["diff"]["adaptive area"]
    assert d["n"] == 160 and d["hi"] < 0 and d["p_holm"] < 0.05
    assert d["lo"] <= -0.62 + 0.2 and d["diff"] == pytest.approx(-0.62, abs=0.35)
    for k in ("offline variance", "offline area"):
        assert a["diff"][k]["p_holm"] > 0.05 and a["diff_expected"][k]["diff"] > 0
    assert a["adaptive_minus_offline"]["hi"] < 0
    # under the right model the error the maps expect agrees with the true one
    for k in a["mean"]:
        assert a["mean"][k] == pytest.approx(a["expected"][k], abs=0.6)
    # fixed plans: the expectation computed before take-off agrees with the average over fields
    assert a["expected"]["lawnmower"] == pytest.approx(100 * res["a5"]["lawn_error"], abs=0.6)


def test_a6_averages(res):
    a = res["a6"]["average"]
    assert a["readings"]["lo"] > 0.2, "the plots an adaptive flight reads are not a sample of the field"
    assert abs(a["posterior"]["diff"]) < 4 * a["posterior"]["se"]


def test_a7_regimes(res):
    a = res["a7"]
    assert len(a) == 8 and all(r["n"] == 60 for r in a.values())
    assert a["T = 90 s"]["diff"] < 0 and a["T = 90 s"]["p_holm"] < 0.05
    for k in ("wrong: 15 m, believed 30 m", "wrong: noise twice stated"):
        r = a[k]
        assert r["adaptive_true"] > 1.5 * r["adaptive_expected"] and r["lawn_true"] > 1.4 * r["lawn_expected"]
        assert r["adaptive_true"] / r["adaptive_expected"] > r["lawn_true"] / r["lawn_expected"]


@strict
def test_quoted_digits(res):
    a1, a3, a5, a6, a7 = (res[k] for k in ("a1", "a3", "a5", "a6", "a7"))
    assert (round(a3["ratio_min"], 4), a3["optimal"], a3["violations"]["field_mean"], a3["violations"]["area"]) == (0.9942, 99, 74, 879)
    r = a3["route"]
    assert (round(r["gain_mean"], 2), r["below_bound_gain"], round(r["rate_mean"], 2), r["below_bound_rate"]) == (0.77, 18, 0.89, 1)
    assert {k: round(v, 2) for k, v in a6["mean"].items()} == {"lawnmower": 5.64, "offline variance": 5.86, "offline area": 5.66, "adaptive area": 5.02}
    q = lambda d: tuple(round(d[k], 2) for k in ("diff", "lo", "hi"))
    assert q(a6["diff"]["offline variance"]) == (0.22, -0.11, 0.56) and q(a6["diff"]["offline area"]) == (0.02, -0.32, 0.36)
    assert q(a6["diff"]["adaptive area"]) == (-0.62, -0.97, -0.28) and q(a6["adaptive_minus_offline"]) == (-0.64, -0.94, -0.34)
    assert [round(a6["diff"][k]["p_holm"], 4) for k in ("offline variance", "offline area", "adaptive area")] == [0.3861, 0.8996, 0.0015]
    assert a6["diff"]["adaptive area"]["worse"] == pytest.approx(0.28, abs=0.006) and a6["sd_pair"] == pytest.approx(2.21, abs=0.005)
    for k, v in (("offline variance", (0.38, 0.09)), ("offline area", (0.26, 0.10))):
        assert (a6["diff_expected"][k]["diff"], a6["diff_expected"][k]["se"]) == pytest.approx(v, abs=0.006)
    assert a6["fields_needed"] == 100
    av = a6["average"]
    assert (av["readings"]["diff"], av["readings"]["se"]) == pytest.approx((0.31, 0.02), abs=0.005)
    resolved = {k for k, v in a7.items() if v["p_holm"] < 0.05}
    assert resolved == {"T = 90 s", "T = 400 s", "rare stress, h = 1.3"} and all(v["diff"] < 0 for v in a7.values())
    assert [round(a7[k]["diff"], 2) for k in ("T = 90 s", "T = 400 s", "rare stress, h = 1.3")] == [-2.06, -0.98, -0.66]
    w = ("adaptive_expected", "adaptive_true", "lawn_expected", "lawn_true")
    wl, wn = a7["wrong: 15 m, believed 30 m"], a7["wrong: noise twice stated"]
    assert [round(wl[k], 2) for k in w] == [4.87, 9.31, 6.14, 10.12] and [round(wn[k], 2) for k in w] == [4.68, 8.59, 5.43, 8.88]
    assert [round(x[i] / x[j], 1) for x in (wl, wn) for i, j in (("adaptive_true", "adaptive_expected"), ("lawn_true", "lawn_expected"))] == [1.9, 1.6, 1.8, 1.6]
