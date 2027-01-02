"""Checkpoints for Lab 5.6. They mark the numbers in results.json.

Part B depends on the MuJoCo version and on the learner's code only through rounding, but flights amplify rounding:
the checks below test the findings. Digits quoted in the notes are compared with UQCOURSE_STRICT=1."""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.evaluation import clopper_pearson
from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_weights(res):
    for lam, r in res["a1"].items():
        lam = float(lam); wider = 0.06 if lam == 10 else 0.03
        assert r["m0"] == pytest.approx(2 / (1 + lam), abs=wider) and r["m1"] == pytest.approx(2 / (1 + lam), abs=wider)
        assert r["free"] == pytest.approx(r["free_exact"], abs=0.05)
        assert r["no_cross"] == pytest.approx((1.5 + 2 / lam) / (1 + 1 / lam), abs=0.05), "the biased answer has its own closed form"
    assert res["a1"]["0.1"]["ess0"] < 0.1 < 0.3 < res["a1"]["0.1"]["ess1"]
    assert res["a1"]["10.0"]["ess0"] > 0.9 > 0.3 > res["a1"]["10.0"]["ess1"]


def test_a2_tightening(res):
    a = res["a2"]
    for d in (0.1, 0.05, 0.01):
        assert a[f"gauss_{d}"]["normal"] == pytest.approx(d, abs=0.002)
        assert a[f"cantelli_{d}"]["two_point"] == pytest.approx(d, abs=0.002), "Cantelli is sharp"
        assert all(a[f"cantelli_{d}"][k] <= d + 0.002 for k in ("normal", "student_t3", "exponential", "two_point"))
        assert a[f"gauss_{d}"]["two_point"] == pytest.approx(1 / (1 + a[f"gauss_{d}"]["kappa"] ** 2), abs=0.003)
    assert a["gauss_0.05"]["student_t3"] < 0.05 and a["gauss_0.01"]["student_t3"] > 0.01
    assert a["gauss_0.01"]["exponential"] == pytest.approx(0.036, abs=0.002)
    assert a["cantelli_0.01"]["kappa"] / a["gauss_0.01"]["kappa"] > 4


def test_a3_filter(res):
    a = res["a3"]
    assert a["max_diff"] < 1e-6 and 0 < a["active"] < 1
    assert a["velocity"]["0.5"] >= 0 and a["velocity"]["1.0"] == 0 and a["velocity"]["1.5"] == pytest.approx(-0.5) and a["velocity"]["2.5"] < -1e3
    assert min(a["period"][t] for t in ("0.01", "0.05", "0.2")) > -1e-6 and a["period"]["0.5"] == pytest.approx(-0.0833, abs=1e-3)
    for e, (low, final) in a["error"].items():
        assert final == pytest.approx(float(e) / 4, abs=1e-3) and low >= float(e) / 4 - 1e-3


def test_a4_units(res):
    a = res["a4"]
    assert a["steps"]["step"] == pytest.approx(0.90, abs=0.01) and a["steps"]["flight"] == pytest.approx(0.59, abs=0.03)
    assert a["flights"]["flight"] == pytest.approx(181 / 201, abs=0.015) and a["flights"]["flight_sd"] == pytest.approx(0.0211, abs=0.004)
    assert a["boole"]["flight"] > 0.95
    assert 250 < 0.09 / a["steps"]["step_sd"] ** 2 < 650, "worth a few hundred scores, not 14 000"


def test_b1_b2_model(res):
    assert res["b1"]["final"] == pytest.approx(2, abs=0.01) and 0.03 < res["b1"]["t63"] < 0.1 and 0.15 < res["b1"]["first_period"] < 0.45
    p, f = res["b2"]["planner only"], res["b2"]["with filter"]
    assert p["h_min"] > 0 and p["active"] == 0 and f["active"] > 0.1 and f["h_med"] > p["h_med"] and f["h_min"] > p["h_min"]
    assert 15 < p["n_eff"] < 64 and p["x_end"] > 2


def test_b3_confounding(res):
    b = res["b3"]; y, m, w = (np.array(b[k]) for k in ("grid", "mean", "wind"))
    i, j = list(y).index(1.0), list(y).index(1.5)
    assert w[j] < w[i] and m[j] > m[i], "the learned wind weakens where the true one grows"
    assert b["corr_wind_y"] > 0.4
    k = list(y).index(1.25); assert b["sd"][k] < 1.2 * min(b["sd"]) and max(b["sd"]) > 1.3
    assert b["parts_train"]["lag_sd"] < b["parts_train"]["wind_sd"] and b["parts_train"]["wind_mean"] < 0


def test_b4_rates(res):
    r = res["b4"]
    for q in r.values():
        for k in ("flight", "enter"):
            assert q[k + "_ci"] == pytest.approx(clopper_pearson(round(300 * q[k]), 300))
        assert q["step_ci"][0] <= q["step"] <= q["step_ci"][1] and q["limited"] == 0
    assert r["planner only"]["enter"] > r["filter, no residual"]["enter"] > 0.2 > 0.06 > r["filter + mean"]["enter"]
    assert r["+ Gaussian"]["step_ci"][0] > 0.10, "nominal 0.05 per step is not met"
    assert r["+ Gaussian"]["flight"] > 0.7
    assert r["+ Cantelli"]["step_ci"][1] < 0.05 and r["+ Cantelli"]["enter"] < 0.02
    assert r["+ conformal"]["flight_ci"][0] > 0.20, "nominal 0.10 per flight is not met once the margin is installed"
    assert r["+ conformal"]["enter"] < 0.02


def test_b5_closing_the_loop(res):
    b = res["b5"]; bias = [q["mu_mean"] - q["d_mean"] for q in b["rounds"]]
    assert b["rounds"][1]["kappa"] == pytest.approx(b["rounds"][0]["q_after"])
    assert b["rounds"][1]["q_after"] > b["rounds"][1]["kappa"] + 0.3
    assert bias[1] > bias[0] + 0.1 and b["rounds"][-1]["y_mean"] > b["rounds"][0]["y_mean"] + 0.05
    assert b["rounds"][-1]["flight"] < b["rounds"][1]["flight"]
    assert b["final"]["flight"] < 0.25 and b["final"]["enter"] < 0.02 and b["clearance_bound"] > 0


@strict
def test_quoted_digits(res):
    """Every lab number in notes, solutions and lab prose, against the reference run (MuJoCo 4.2.0)."""
    q = lambda v, x, d: v == pytest.approx(x, abs=0.5 * 10**-d + 1e-9)
    r = res["b4"]
    table = {"planner only": (None, None, 0.630, 0.573, 0.685), "filter, no residual": (None, None, 0.407, 0.351, 0.465),
             "filter + mean": (0.787, 1.000, 0.017, 0.005, 0.038), "+ Gaussian": (0.224, 0.890, 0.003, 0.000, 0.018),
             "+ Cantelli": (0.005, 0.077, 0.000, 0.000, 0.012), "+ conformal": (0.050, 0.440, 0.000, 0.000, 0.012)}
    for name, (s, f, e, lo, hi) in table.items():
        if s is not None: assert q(r[name]["step"], s, 3) and q(r[name]["flight"], f, 3)
        assert q(r[name]["enter"], e, 3) and q(r[name]["enter_ci"][0], lo, 3) and q(r[name]["enter_ci"][1], hi, 3)
    assert q(r["+ conformal"]["kappa"], 3.07, 2) and q(res["b5"]["final"]["kappa"], 4.31, 2)
    f = res["b5"]["final"]; assert q(f["flight"], 0.097, 3) and f["enter"] == 0
    assert q(res["a4"]["steps"]["flight"], 0.59, 2) and 0.09 / res["a4"]["steps"]["step_sd"] ** 2 == pytest.approx(400, abs=50)
    assert q(res["b3"]["parts_train"]["wind_sd"], 0.47, 2) and min(res["b3"]["sd"]) == pytest.approx(0.38, abs=0.01)
    assert r["filter, no residual"]["d_mean"] == pytest.approx(-0.5, abs=0.05)
    assert q(res["a1"]["1.0"]["no_cross"], 1.75, 2)
    assert q(res["a2"]["gauss_0.05"]["two_point"], 0.27, 2)
