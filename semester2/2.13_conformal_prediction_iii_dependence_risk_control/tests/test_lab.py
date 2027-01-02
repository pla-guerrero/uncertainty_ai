"""Checkpoints for Lab 2.13. They mark the numbers in results.json.

Tolerances: about four Monte Carlo standard errors of the lab's own repetition numbers, or exact theory where it exists.
"""
from math import exp, sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
ALPHA = 0.10


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_plots_not_pixels(res):
    a = res["a1"]["K"]
    exact = {"5": 1.0, "10": 10 / 11, "20": 19 / 21, "40": 37 / 41}
    for K, p in exact.items():
        assert a[K]["same_plots"] == pytest.approx(0.90, abs=0.013), "random pixel of the same plots: exchangeable"
        assert a[K]["one"] == pytest.approx(p, abs=0.012), "one pixel per plot: exactly k/(K+1)"
        assert a[K]["plot_event"] == pytest.approx(p, abs=0.012), "plot-level score: exactly k/(K+1)"
        assert a[K]["weighted"] >= 0.90 - 0.005, "Result 2"
    assert [a[K]["pooled"] for K in ("5", "10", "20")] == pytest.approx([0.875, 0.887, 0.892], abs=0.007)
    assert a["5"]["pooled"] < a["10"]["pooled"] < 0.90
    assert a["10"]["weighted"] == pytest.approx(0.975, abs=0.006)
    assert all(0.045 < a[K]["pooled_by_plot"] < 0.08 for K in exact), "5 to 7 % of new plots are less than half covered"
    assert all(0.5 < a[K]["pooled_full"] < 0.65 for K in exact), "more than half are covered to over 95 %"
    w = a["40"]["median_width"]
    assert w["plot"] == pytest.approx(1.34, abs=0.02) and w["one"] == pytest.approx(1.06, abs=0.02)
    for name in ("one", "weighted", "plot"):
        assert a["5"]["median_width"][name] == float("inf"), "five plots cannot give a finite 90 % interval"


def test_a1_limits_of_blocking(res):
    f = res["a1"]["flight"]
    assert f["same"] == pytest.approx(19 / 21, abs=0.012), "plots of one flight are exchangeable with each other"
    assert f["other"] == pytest.approx(0.835, abs=0.015), "not with plots of another flight"
    t = res["a1"]["time"]
    assert t["0.0"] == pytest.approx(0.90, abs=0.006)
    assert t["0.9"] == pytest.approx(0.89, abs=0.008)
    assert t["0.99"] == pytest.approx(0.843, abs=0.008)


def test_a2_risk_control(res):
    a = res["a2"]
    for n in ("10", "20", "50", "200"):
        row = a["n"][n]
        assert row["crc"]["risk"] <= ALPHA + 4 * row["crc"]["se"], "the guarantee"
        assert row["crc"]["risk"] < row["plug-in"]["risk"]
    r10, r200 = a["n"]["10"], a["n"]["200"]
    assert r10["plug-in"]["risk"] > ALPHA + 4 * r10["plug-in"]["se"], "the plug-in rule exceeds the target"
    assert r10["plug-in"]["risk"] == pytest.approx(0.112, abs=0.004)
    assert r10["crc"]["risk"] == pytest.approx(0.015, abs=0.003)
    assert r200["plug-in"]["risk"] == pytest.approx(0.100, abs=0.002)
    assert r200["crc"]["risk"] == pytest.approx(0.096, abs=0.002)
    assert r200["crc"]["exceed"] == pytest.approx(1 / 3, abs=0.045), "the guarantee is not per calibration set"


def test_a2_learn_then_test(res):
    a = res["a2"]
    t = a["ltt"]
    for name, v in t.items():
        if not name.startswith("crc"):
            assert v["exceed"] <= 0.10, "P(risk > alpha) <= delta"
    assert t["sequence_200"]["risk"] == pytest.approx(0.024, abs=0.003)
    assert t["sequence_200"]["lost"] / t["crc_200"]["lost"] == pytest.approx(3.5, abs=0.3)
    assert exp(-2 * 200 * ALPHA**2) > 0.1 / 201 and t["bonferroni_200"]["lost"] == 1.0, "nothing certified: flag everything"
    assert t["bonferroni_1000"]["lost"] > t["sequence_1000"]["lost"] > t["crc_1000"]["lost"]
    b = a["nonmonotone"]
    assert b["crc_rule"] == pytest.approx(0.15, abs=0.003), "without monotonicity the rule fails"
    assert b["ltt_exceed"] <= 0.10 and b["ltt_finds"] > 0.98


def test_a3_exact_uniformity(res):
    a = res["a3"]
    assert a["randomised"]["ks"] < 1.95 / sqrt(100_000), "uniform for n = 9, with ties (level 0.001)"
    assert a["tau_one"]["ks"] > 0.15 and a["tau_one"]["mean"] > 0.58


def test_a3_scores(res):
    s = res["a3"]["scores"]
    c, b, g = s["conformal, constant"], s["conformal, budget"], s["Gaussian, budget"]
    for v in (c, b):
        assert v["ks"] < 0.02 and v["var12"] == pytest.approx(1.0, abs=0.025)
    assert c["crps"] == pytest.approx(0.113, abs=0.0015) and b["crps"] == pytest.approx(0.110, abs=0.0015)
    assert res["a3"]["gain"]["mean"] > 20 * res["a3"]["gain"]["se"], "a small difference, many standard errors from zero"
    assert c["dark12"] == pytest.approx(0.49, abs=0.03) and c["bright12"] == pytest.approx(1.42, abs=0.05)
    assert b["dark12"] == pytest.approx(0.95, abs=0.04) and b["bright12"] == pytest.approx(1.08, abs=0.04)
    assert g["var12"] == pytest.approx(1.22, abs=0.03) and g["dark12"] > 1.1 and g["bright12"] > 1.2
    assert 0.0 < res["a3"]["example"]["p_below_1"] < 0.4


def test_a4_prediction_powered_mean(res):
    a, th = res["a4"], res["a4"]["theory"]
    assert th == pytest.approx(dict(labelled=0.0639, ppi=0.0421, tuned=0.0352), abs=5e-5)
    g = a["good"]
    for k in ("labelled", "ppi", "tuned"):
        assert abs(g[k]["bias"]) < 4 * g[k]["sd"] / sqrt(20_000)
        assert g[k]["sd"] == pytest.approx(th[k], rel=0.03)
    assert g["map"]["bias"] == pytest.approx(-0.12, abs=0.001) and g["map"]["cover"] < 0.001
    assert abs(g["map"]["bias"]) > 10 * g["map"]["se"]
    assert g["ppi"]["cover"] == pytest.approx(0.95, abs=0.007) and g["labelled"]["cover"] == pytest.approx(0.95, abs=0.007)
    assert g["tuned"]["cover"] == pytest.approx(0.942, abs=0.006)
    u = a["useless"]
    assert u["ppi"]["sd"] > 1.4 * u["labelled"]["sd"] and u["tuned"]["sd"] < 1.05 * u["labelled"]["sd"]


def test_a4_where_the_plots_stand(res):
    f = res["a4"]["field"]
    assert f["random"]["cover"] == pytest.approx(0.95, abs=0.012), "random placement: correlation is irrelevant"
    assert f["random"]["sd"] < 0.75 * f["random_labelled"]["sd"]
    assert f["corner"]["cover"] == pytest.approx(0.31, abs=0.03)
    assert f["clusters_naive"]["cover"] == pytest.approx(0.73, abs=0.025)
    assert f["clusters"]["cover"] == pytest.approx(0.95, abs=0.012)
    assert f["clusters"]["sd"] == pytest.approx(0.069, abs=0.003)
    a = f["area"]
    assert a["true"] == pytest.approx(0.19, abs=0.01) and a["map_bias"] == pytest.approx(0.14, abs=0.01)
    assert abs(a["ppi_bias"]) < 0.002 and a["ppi_cover"] == pytest.approx(0.95, abs=0.015)
    assert (a["ppi_sd"], a["labelled_sd"], a["strat_sd"]) == pytest.approx((0.039, 0.036, 0.030), abs=0.0015)
    assert a["strat_sd"] < a["labelled_sd"] < a["ppi_sd"]


def test_l_mapie(res):
    a = res["l"]
    assert a["mapie"] == pytest.approx(a["own"], abs=0.011), "agreement within one grid step"
    if a["version"].startswith("1.6"):
        assert a["empty_tile"] == "refused"
    t = a["ltt"]
    assert t["true_precision_min"] >= 0.8, "every certified threshold meets the target on the pool"
    assert t["true_precision_min"] == pytest.approx(0.87, abs=0.01) and t["n_valid"] == 54
    assert t["precision_peak"] == pytest.approx(0.96, abs=0.005) and t["peak_t"] == pytest.approx(0.95, abs=0.011)
    assert t["unflagged_last"] == pytest.approx(0.06, abs=0.005)
    assert t["precision_last"] < t["precision_peak"], "precision is not monotone"
