"""Checkpoints for Lab 4.1. They mark the numbers in results.json."""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_exact(res):
    a = res["a1"]
    assert a["max_diff"] < 1e-12 and a["efficiency"] < 1e-12
    assert a["div_ret"] == pytest.approx([0, 0.757, 0.135, 0, 0.034, 0.063, 0.011, 0], abs=0.001)
    assert a["sh_ret"] == pytest.approx([0.789, 0.141, 0.071], abs=0.001), "the Shapley effects of Week 2.3"
    assert a["sh_irr"] == pytest.approx([1 / 12, 1 / 3, 7 / 12]) and a["single_irr"] == 0 and a["total_irr"] == 0
    assert a["div_irr"][6] == pytest.approx(-0.5), "redundancy is a negative dividend"


def test_a2_value_functions(res):
    a = res["a2"]
    assert a["rho"] == pytest.approx(0.99719, abs=1e-5)
    assert a["common"]["marginal"] == pytest.approx([2.0872, -2.0572], abs=1e-4)
    assert a["common"]["conditional"] == pytest.approx([0.0208, 0.0092], abs=1e-4)
    d = a["differential"]
    assert d["marginal"] == pytest.approx(d["conditional"], rel=0.01) and d["f"] == pytest.approx(0.1554, abs=1e-4)
    assert a["common"]["modes_marginal"] == pytest.approx([0.03, 0], abs=1e-9) and d["modes_marginal"] == pytest.approx([0, 0.1554], abs=1e-4)
    for c in ("common", "differential"):
        assert sum(a[c]["marginal"]) == pytest.approx(a[c]["f"]) and sum(a[c]["conditional"]) == pytest.approx(a[c]["f"])
        assert a[c]["modes_marginal"] == pytest.approx(a[c]["modes_conditional"], abs=1e-12)
    assert a["hybrid_outside_3u"] == pytest.approx(0.873, abs=0.005)
    assert a["hybrid_f_sd"] == pytest.approx(2.93, abs=0.03) and a["real_f_sd"] == pytest.approx(0.158, abs=0.002)


def test_a3_sampling(res):
    a = res["a3"]
    assert sum(a["exact"]) == pytest.approx(a["f"] - a["base"])
    for kind in ("plain", "antithetic"):
        assert np.all(np.abs(np.array(a[kind]["coverage"]) - 0.95) < 0.045)
        assert a[kind]["se"] == pytest.approx(a[kind]["sd"], rel=0.15), "the standard error describes the scatter over repeats"
        assert np.all(np.abs(a[kind]["bias"]) < 4 * np.array(a[kind]["sd"]) / 20)
    assert a["slope"] == pytest.approx(-0.5, abs=0.06)
    assert a["antithetic_order_sd"] < 1e-12, "pair interactions only: an order and its reverse give the exact split"
    ratio = np.array(a["antithetic"]["sd"]) / np.array(a["plain"]["sd"])
    assert np.sum(ratio > 1) == 6 and ratio[2] < 1 and ratio.max() < 1.5
    assert a["plain"]["sd"][1] == pytest.approx(0.0189, abs=0.0015) and a["background_sd"][1] == pytest.approx(0.0123, abs=0.003)
    assert 100 * (a["plain"]["sd"][1] / a["background_sd"][1]) ** 2 == pytest.approx(230, abs=10)     # notes, section 8


def test_a4_effects(res):
    p, q = res["a4"]["product"], res["a4"]["x2 only"]
    assert (p["pd"], p["ale"], p["m"]) == pytest.approx((0, 0.4, 0.8), abs=0.03)
    assert (q["pd"], q["ale"], q["m"]) == pytest.approx((0, 0, 0.8), abs=0.03)
    assert p["perm"] == pytest.approx([3.28, 3.28], rel=0.05) and q["perm"][0] == 0 and q["perm"][1] == pytest.approx(2, rel=0.03)


def test_b1_same_function(res):
    b = res["b1"]
    assert b["max_pred_diff"] < 1e-9 and b["corr_raw"] == pytest.approx(0.9995, abs=0.0001) and b["sd_F"] == pytest.approx(0.446, abs=0.001)
    assert b["raw"]["mean_abs"][:2] == pytest.approx([5.70, 5.44], abs=0.01)
    assert b["physical"]["mean_abs"][:2] == pytest.approx([0.17, 0.22], abs=0.005)
    assert b["raw"]["corr12"] < -0.999


def test_b2_shap(res):
    b = res["b2"]
    for s in ("raw", "physical"):
        assert b[s]["own_vs_shap"] < 1e-6, "your exact values and the interventional TreeExplainer are the same quantity"
        assert b[s]["path_rms_diff"] > 0.01, "the path-dependent values are another quantity"
    assert b["outside"] == pytest.approx(0.94, abs=0.01) and b["outside_pd"] > 0.9
    assert b["fld_slope"] == pytest.approx(1.67, abs=0.005) and b["pd_slope"] < 0.1


def test_b3_ebm(res):
    b = res["b3"]
    r = b["rmse"]
    quoted = {"boosting": (0.209, 0.287), "EBM": (0.229, 0.281), "EBM + 3 pairs": (0.218, 0.276), "linear": (0.251, 0.277)}
    for name, (ran, blo) in quoted.items():
        assert (r[f"physical/{name}"]["random"], r[f"physical/{name}"]["blocked"]) == pytest.approx((ran, blo), abs=0.003)
    assert b["terms_vs_shapley"] < 1e-9
    assert (b["theta_curvature"], b["slope_F0"], b["ratio"], b["physics"]) == pytest.approx((0.25, 0.36, 0.71, 0.76), abs=0.02)
    assert b["theta_curvature"] / b["physics"] == pytest.approx(1 / 3, abs=0.03)


def test_b4_importances(res):
    b = res["b4"]
    S, T, m, c = (np.array(b[k]) for k in ("S", "T", "msq", "cov"))
    tol = 0.035
    assert np.all(S <= m + tol) and np.all(m <= c + 0.005) and np.all(c <= T + tol)
    assert c.sum() == pytest.approx(1, abs=1e-6)
    assert (S[1], m[1], c[1], T[1]) == pytest.approx((0.63, 0.63, 0.66, 0.73), abs=0.02)
    assert c[2] == pytest.approx(0.06, abs=0.01) and b["r2_single"][2] == pytest.approx(0.22, abs=0.01)
    assert b["drop"][2] == pytest.approx(0.024, abs=0.003) and b["r2_full"] == pytest.approx(0.78, abs=0.01)
    assert sum(b["info"]) == pytest.approx(b["r2_full"])


def test_b5_stability(res):
    b = res["b5"]
    assert b["opposite_marginal"] == pytest.approx(0.80, abs=0.03) and b["opposite_conditional"] == pytest.approx(0.12, abs=0.03)
    raw, ph = b["raw"], b["physical"]
    assert raw["sd_phi"][0] / ph["sd_phi"][0] == pytest.approx(2.1, abs=0.2) and raw["sd_phi"][1] / ph["sd_phi"][1] == pytest.approx(1.3, abs=0.15)
    assert (raw["sd_sum12"], raw["sd_pred"], ph["sd_sum12"], ph["sd_pred"]) == pytest.approx((0.053, 0.061, 0.037, 0.046), abs=0.003)


def test_numbers_taken_from_week_2_10(res):
    """The lab quotes the noise of F0 (0.34) and the angle coefficient (0.67) of Week 2.10, whose field it copies."""
    folder = next(WEEK.parents[1].glob("semester2/2.10_*"), None)
    if folder is None or not (folder / "results.json").exists():
        pytest.skip("Week 2.10 has not been run here")
    a = load_results(folder)["a2"]
    assert a["u_median"] == pytest.approx(0.34, abs=0.005) and -a["angle_slope"] == pytest.approx(0.666, abs=0.001)
    assert a["F_sd"] == pytest.approx(res["b1"]["sd_F"], abs=1e-9), "the same field"
