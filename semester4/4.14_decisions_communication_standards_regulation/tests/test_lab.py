"""Checkpoints for Lab 4.14. They mark the numbers in results.json."""
import os
from math import sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check: digits quoted from the reference run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


@pytest.fixture(scope="module")
def standin(res):
    if not res["own"]["standin"]:
        pytest.skip("numbers of the synthetic stand-in")
    return res


def test_a1_interval(res):
    a = res["a1"]
    assert (a["perfect"]["lo"], a["perfect"]["hi"]) == pytest.approx((0.08, 0.7333), abs=1e-3)
    assert (a["fallible"]["lo"], a["fallible"]["hi"]) == pytest.approx((0.1183, 0.5135), abs=1e-3)
    for k in ("perfect", "fallible"):
        assert a[k]["brute"] == pytest.approx([a[k]["lo"], a[k]["hi"]], abs=1e-4)
    assert a["dear"]["lo"] == a["dear"]["hi"] == pytest.approx(30 / 130) and a["dear"]["brute"] is None


def test_a1_population(res):
    p = res["a1"]["population"]
    assert p["irrigate_all"] == pytest.approx(20.0, abs=0.1) and p["leave_all"] == pytest.approx(33.3, abs=0.2)   # 30 * 2/3, 100 * 1/3
    assert p["defer"] < p["defer_fallible"] < p["bayes"] < p["half"] < p["leave_all"]
    assert (p["bayes"], p["defer"]) == pytest.approx((13.6, 7.19), abs=0.1)


def test_a2_regret(res):
    a = res["a2"]
    for k in ("overconfident", "underconfident", "biased"):
        assert 0 < a[k]["regret"] < a[k]["bound"]
        assert a[k]["avg_over_t"] == pytest.approx(a[k]["half_sq"], rel=0.02), "average regret over cost ratios is half the squared error"
    o = a["overconfident"]
    assert (o["believed"], o["paid"], o["regret"], o["bound"]) == pytest.approx((5.1, 9.1, 1.9, 12.6), abs=0.1)
    assert 0.4 < o["regret"] / (o["paid"] - o["believed"]) < 0.55
    assert a["underconfident"]["paid"] < a["underconfident"]["believed"]


def test_a2_regression(res):
    r = res["a2"]["regression"]
    assert r["believed"] < r["optimal"] < r["paid"] < r["no_option"]
    assert (r["optimal"], r["paid"], r["no_option"]) == pytest.approx((0.071, 0.106, 0.124), abs=0.0015)
    assert (r["no_option"] - r["paid"]) / (r["no_option"] - r["optimal"]) == pytest.approx(0.34, abs=0.03)
    assert r["answered"] == pytest.approx(0.96, abs=0.01)


def test_a3_value_of_information(res):
    a = res["a3"]
    assert a["now"] == pytest.approx(13.18, abs=0.01)
    want = dict(flight_believed=5.14, flight_actual=0.62, panel=8.06)
    for k, v in want.items():
        assert a["evsi"][k]["quad"] == pytest.approx(v, abs=0.01)
        assert abs(a["evsi"][k]["mc"] - a["evsi"][k]["quad"]) < 4.5 * a["evsi"][k]["se"]
        assert a["linear"][k]["mc"] == pytest.approx(a["linear"][k]["formula"], abs=0.02)
    assert a["drops"]["flight_actual"] == pytest.approx(0.12 / sqrt(2))


def test_b2_budget(standin):
    b = standin["b2"]
    want = {"noise": 0.033, "flat field": 0.055, "light drift": 0.10, "band calibration": 0.22, "scale": 0.021, "band depth": 0.10}
    for k, v in want.items():
        assert b["u_plot"][k] == pytest.approx(v, abs=0.003)
    assert (b["u_r"], b["u_c"], b["u_F"]) == pytest.approx((0.12, 0.24, 0.27), abs=0.005)
    f = b["field_mean"]
    assert (f["full"], f["if_independent"]) == pytest.approx((0.249, 0.030), abs=0.001)
    assert f["full"] / f["if_independent"] == pytest.approx(8.2, abs=0.2)


def test_b3_datasheet(res):
    b = res["b3"]
    assert b["err_from_radiances"] < 1e-10, "the radiance table and the from-scratch covariance are the same object"
    assert b["err_from_F_table"] < 1e-3, "declaring the band calibration systematic is a good approximation"
    assert b["round_trip"] is True and b["n_effects"] == 6
    assert isinstance(b["missing"], list)


def test_b3_placeholder_is_found(standin):
    assert "provider" in standin["b3"]["missing"] or standin["b3"]["missing"] == [], "either found or filled in"


def test_b4_decision(standin):
    b = standin["b4"]
    t = b["total"]
    assert b["n_plots"] == 80 and b["irrigated"]["significance"] == 0
    assert t["significance"] > t["ignore"] > t["noise only"] > t["cost rule"] > t["repeat"] > t["panel"]
    assert [t[k] for k in ("ignore", "noise only", "cost rule", "repeat", "panel")] == pytest.approx([1160, 1094, 955, 948, 673], abs=2)
    assert b["believed_noise_only"] == pytest.approx(168, abs=1)
    assert b["max_evsi_flight"] < b["max_evsi_panel"] and b["value_panel"] > 150


def test_b4_rules_hold_on_any_data(res):
    t = res["b4"]["total"]
    assert t["cost rule"] <= min(t["ignore"], t["significance"], t["noise only"]) + 1e-9, "the cost rule minimises the expected cost"
    assert t["repeat"] <= t["cost rule"] + 1e-9


def test_b5_known_truth(standin):
    b = standin["b5"]
    p = b["policies"]
    assert b["known_truth"] and b["n_stressed"] == 57
    assert b["coverage"] == pytest.approx(0.95, abs=0.01) and b["coverage_sd_between_flights"] == pytest.approx(0.15, abs=0.02)
    assert p["significance"]["mean"] > p["ignore"]["mean"] > p["noise only"]["mean"] > p["cost rule"]["mean"] > p["panel"]["mean"]
    a, i = p["cost rule"], p["cost rule, independent errors"]
    assert a["mean"] == pytest.approx(i["mean"], abs=4 * a["sd"] / sqrt(4000)), "expected costs do not see the correlation"
    assert i["sd"] < 0.25 * a["sd"] and i["worst"] < 0.4 * a["worst"]
    assert p["panel"]["sd"] < 0.5 * a["sd"]


@strict
def test_strict_digits_in_the_prose(res):
    p = res["b5"]["policies"]
    assert p["cost rule"]["worst"] == pytest.approx(4850, abs=10)
    assert p["cost rule, independent errors"]["worst"] == pytest.approx(1660, abs=5)
    assert p["ignore"]["mean"] / res["b4"]["total"]["ignore"] == pytest.approx(2.0, abs=0.1)
    assert res["b4"]["n_again"] == 4
