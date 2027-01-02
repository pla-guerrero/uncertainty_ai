"""Checkpoints for Lab 2.2. They mark the numbers in results.json."""
from math import exp, sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SN, SS, A_RANGE, SC, F_TRUE = 0.30, 0.15, 6.0, 0.03, 1.5
U_PIXEL = sqrt(SN**2 + SS**2 + SC**2)


def rho_bar(n, a=A_RANGE):
    d = np.arange(-(n - 1), n)
    count = n - np.abs(d)
    return float((count[:, None] * count[None, :] * np.exp(-np.hypot(d[:, None], d[None, :]) / a)).sum() / n**4)


def plot_distances(n=20):
    yy, xx = np.mgrid[0:n, 0:n]
    X = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_error_field(res):
    a = res["a1"]
    assert a["u_pixel"] == pytest.approx(U_PIXEL)
    assert a["sd_pixel"] == pytest.approx(U_PIXEL, rel=0.01) and a["sd_structured"] == pytest.approx(SS, rel=0.03)
    for lag in ("1", "6", "30"):
        c = a["corr"][lag]
        assert c["g_theory"] == pytest.approx(exp(-int(lag) / A_RANGE))
        assert c["g"] == pytest.approx(c["g_theory"], abs=0.03) and c["e"] == pytest.approx(c["e_theory"], abs=0.012)
    assert a["corr"]["1"]["e"] < 0.2, "neighbouring pixels of the total error are only weakly correlated"


def test_a2_plot_mean_checkpoint(res):
    a = res["a2"]
    assert a["double_sum_10"] == pytest.approx(a["budget_10"], rel=1e-9), "the double sum and the three-term formula agree"
    for n in (5, 10, 20, 30, 50):
        p = a["plots"][str(n)]
        rb = rho_bar(n)
        correct = sqrt(SN**2 / n**2 + SS**2 * rb + SC**2)
        assert p["rho_bar"] == pytest.approx(rb, rel=1e-9) and p["correct"] == pytest.approx(correct, rel=1e-9)
        assert p["naive"] == pytest.approx(U_PIXEL / n, rel=1e-9)
        assert (p["independent"], p["structured"], p["common"]) == pytest.approx((SN / n, SS * sqrt(rb), SC), rel=1e-9)
        assert p["simulated"] == pytest.approx(correct, rel=0.04), "the simulated plot means scatter as the formula says"
        assert p["simulated"] > 1.8 * p["naive"]
    ratios = [a["plots"][str(n)]["ratio"] for n in (5, 10, 20, 30, 50)]
    assert ratios == sorted(ratios) and ratios[0] == pytest.approx(2.07, abs=0.01) and ratios[-1] == pytest.approx(7.28, abs=0.01)
    assert a["plots"]["20"]["correct"] == pytest.approx(0.0809, abs=0.0001) and a["plots"]["20"]["naive"] == pytest.approx(0.0168, abs=0.0001)
    assert a["plots"]["50"]["n_eff_structured"] == pytest.approx(15.3, abs=0.05)
    assert a["plots"]["5"]["n_eff_structured"] == pytest.approx(1.5, abs=0.05)
    assert a["n_cross"] == 67 and a["corr_area"] == pytest.approx(226.2, abs=0.1)


def test_a3_variogram(res):
    a = res["a3"]
    assert a["max_dev"] < 0.0015, "the mean empirical variogram follows nugget + sill (1 - exp(-h/a))"
    assert a["shift_invariance"] < 1e-10, "a constant added to the field is invisible"
    assert a["gamma_theory"][0] == pytest.approx(SN**2 + SS**2 * (1 - exp(-a["h"][0] / A_RANGE)))
    assert a["median_fit"][:2] == pytest.approx([SN**2, SS**2], abs=0.004) and a["median_fit"][2] == pytest.approx(A_RANGE, abs=1.5)
    assert SS**2 / SN**2 == pytest.approx(0.25), "the structured part is a quarter of the nugget"
    assert a["q25_fit"][2] < A_RANGE < a["q75_fit"][2]
    assert a["sill_true"] == pytest.approx(0.1125) and a["point_variance_true"] == pytest.approx(0.1134)
    assert a["sample_var_expected"] == pytest.approx(SN**2 + SS**2 * (1 - rho_bar(50)) * 2500 / 2499)
    assert a["sample_var_mean"] == pytest.approx(a["sample_var_expected"], rel=0.01) and a["sample_var_mean"] < a["sill_true"]
    p = a["plot20"]
    assert p["true_without_common"] == pytest.approx(sqrt(SN**2 / 400 + SS**2 * rho_bar(20)))
    assert p["true_with_common"] == pytest.approx(0.0809, abs=0.0001)
    assert p["median"] == pytest.approx(p["true_without_common"], abs=0.008)
    assert p["q05"] < 0.055 and p["q95"] > 0.105, "one field determines the plot-level figure only within a wide factor"
    assert (p["first"], p["first_with_common"]) == pytest.approx((0.0675, 0.0738), abs=0.001)
    assert p["first_with_common"] == pytest.approx(sqrt(p["first"] ** 2 + SC**2))


def test_a4_block_kriging(res):
    a = res["a4"]
    for name in ("random 40 %", "8 of 20 columns missing", "all pixels"):
        r = a[name]
        assert r["sum_w"] == pytest.approx(1.0, abs=1e-3), "a wide prior on the mean makes the weights sum to one"
        assert r["rmse_simple"] == pytest.approx(r["sd_simple_formula"], rel=0.05)
        assert r["rmse_kriging"] == pytest.approx(r["sd_kriging"], rel=0.05)
        assert r["cover_kriging"] == pytest.approx(0.95, abs=0.012)
        assert r["sd_kriging"] <= r["sd_simple_formula"] + 1e-9
    strip, rand, full = a["8 of 20 columns missing"], a["random 40 %"], a["all pixels"]
    assert strip["n_obs"] == 240 and full["n_obs"] == 400
    assert strip["cover_naive"] == pytest.approx(0.69, abs=0.03), "s / sqrt(n) knows nothing of the missing strip"
    assert strip["sd_simple_formula"] / strip["se_naive"] == pytest.approx(1.9, abs=0.15)
    assert rand["cover_naive"] == pytest.approx(0.95, abs=0.015)
    assert 1 - strip["sd_kriging"] / strip["sd_simple_formula"] == pytest.approx(0.12, abs=0.01)
    assert sqrt(strip["sd_simple_formula"] ** 2 - SN**2 / 240) == pytest.approx(0.035, abs=0.001)
    assert full["sd_kriging"] == pytest.approx(SN / 20, rel=0.01) and full["se_naive"] > full["sd_kriging"]
    assert a["weight_ratio_edge_to_far"] == pytest.approx(2.5, abs=0.1)


def test_a5_leave_one_out(res):
    a = res["a5"]
    h = plot_distances(20)
    Ky = SS**2 * np.exp(-h / A_RANGE) + 100.0 + SN**2 * np.eye(400)
    P = np.linalg.inv(Ky)
    assert a["loo_sd_formula"] == pytest.approx(sqrt(np.mean(1 / np.diag(P))), rel=1e-6)
    assert a["loo_apparent_map_error"] == pytest.approx(0.0888, abs=0.0005)
    krig, mean = a["kriging"], a["mean of the others"]
    assert krig["loo"] == pytest.approx(a["loo_sd_formula"], rel=0.01)
    assert krig["loo"] < mean["loo"], "leave-one-out prefers kriging"
    assert krig["truth_signal"] < mean["truth_signal"], "rightly so if the structure is signal"
    assert krig["truth_error"] > 1.4 * mean["truth_error"], "and wrongly if the structure is error"
    # the same four numbers from the covariance algebra: predictions are H y
    Ce = SS**2 * np.exp(-h / A_RANGE) + SN**2 * np.eye(400) + SC**2
    Cs = SN**2 * np.eye(400) + SC**2                       # reading S: the error of a reading is noise plus the common term
    for row, H in ((krig, np.eye(400) - P / np.diag(P)[:, None]), (mean, (np.ones((400, 400)) - np.eye(400)) / 399)):
        bias2 = (F_TRUE * (H.sum(axis=1) - 1)) ** 2
        truth_error = sqrt(np.mean(np.einsum("ij,jk,ik->i", H, Ce, H) + bias2))
        D = H - np.eye(400)                                # reading S: prediction minus (mu + g) = H (g + noise + c) - g
        G = SS**2 * np.exp(-h / A_RANGE)
        truth_signal = sqrt(np.mean(np.einsum("ij,jk,ik->i", D, G, D) + np.einsum("ij,jk,ik->i", H, Cs, H) + bias2))
        assert row["truth_error"] == pytest.approx(truth_error, rel=0.03)
        assert row["truth_signal"] == pytest.approx(truth_signal, rel=0.03)
    assert (krig["truth_signal"], krig["truth_error"]) == pytest.approx((0.094, 0.127), abs=0.004)
    assert (mean["truth_signal"], mean["truth_error"]) == pytest.approx((0.135, 0.081), abs=0.004)
    b = a["buffer"]
    assert b["0.0"]["n"] == 399 and b["0.0"]["sd"] ** 2 == pytest.approx(a["loo_var_centre"], rel=1e-8), "radius 0 is leave-one-out"
    excess = [b[k]["excess"] for k in ("0.0", "1.5", "3.0", "6.0", "9.0", "12.0")]
    assert excess == sorted(excess), "the farther the nearest data, the worse the prediction"
    assert excess[0] == pytest.approx(0.0857, abs=0.0005) and b["6.0"]["excess"] == pytest.approx(0.126, abs=0.001)
    assert b["12.0"]["n"] == 25 and b["12.0"]["excess"] == pytest.approx(0.161, abs=0.001) and b["12.0"]["excess"] > SS


def test_a6_inducing_points(res):
    a = res["a6"]
    for name in ("exponential", "squared exponential"):
        e = a[name]
        gaps = [e["M"][m]["gap"] for m in ("25", "100", "400")]
        sds = [e["M"][m]["sd"] for m in ("25", "100", "400")]
        assert all(g > -1e-6 for g in gaps) and gaps == sorted(gaps, reverse=True), "the bound is below the exact value and tightens with M"
        assert all(s > e["sd"] - 1e-6 for s in sds) and sds == sorted(sds, reverse=True), "the approximate posterior is wider, and narrows with M"
        assert abs(e["mean"] - e["truth"]) < 4 * e["sd"]
    ex, se = a["exponential"], a["squared exponential"]
    assert (ex["sd"], se["sd"]) == pytest.approx((0.0139, 0.0137), abs=0.0002)
    assert se["M"]["100"]["gap"] < 2.0 and se["M"]["400"]["gap"] < 0.1, "a smooth field is captured by a hundred inducing points"
    assert se["M"]["100"]["sd"] == pytest.approx(se["sd"], rel=1e-3) and se["M"]["100"]["rms_diff"] < 0.002
    assert ex["M"]["100"]["gap"] == pytest.approx(119, abs=1.0) and ex["M"]["400"]["gap"] == pytest.approx(58, abs=1.0)
    assert ex["M"]["100"]["sd"] == pytest.approx(0.020, abs=0.001) and ex["M"]["400"]["sd"] == pytest.approx(0.015, abs=0.0005)
    assert ex["M"]["400"]["rms_diff"] > 5 * se["M"]["100"]["rms_diff"]


def test_a7_library(res):
    a = res["a7"]
    assert a["lib_mean"] == pytest.approx(a["scratch_mean"], rel=1e-8) and a["lib_var"] == pytest.approx(a["scratch_var"], rel=1e-6)
    assert sqrt(a["scratch_var"]) == pytest.approx(res["a4"]["8 of 20 columns missing"]["sd_kriging"], rel=1e-9)
    assert a["sd_pointwise_only"] < 0.25 * sqrt(a["lib_var"]), "pointwise variances over N are the naive rule again"
    assert a["lib_var_white"] - a["lib_var"] == pytest.approx(SN**2 / 400, rel=1e-3)
    assert abs(a["scratch_mean"] - a["truth"]) < 3 * sqrt(a["scratch_var"])
    ml = a["ml"]
    assert 0.05 < ml["nugget"] < 0.11 and 0.008 < ml["psill"] < 0.06 and 1.5 < ml["a"] < 15
    assert a["u20_ml"] == pytest.approx(0.070, abs=0.004)
    assert a["u20_ml"] == pytest.approx(res["a3"]["plot20"]["first"], rel=0.1), "two estimators, one field, nearly the same plot-level figure"


def test_b1_own_orthomosaic(res):
    own = res["own"]
    assert own["nugget"] >= 0 and own["psill"] >= 0 and own["a"] > 0 and own["u_variogram"] > 0
    assert own["u_with_common_median"] >= own["u_variogram"]
    assert 0 <= own["structured_fraction"] <= 1 and own["n_cross"] > 0
    r = own["resampled"]
    assert r["sd_pixel_ratio"] < 1.0 and r["u_variogram"] > 0
    if own["standin"]:
        assert own["source"] == "orthomosaic" and own["shape"] == [64, 80] and own["u_cal"] == pytest.approx(0.02)
        assert own["structured_fraction"] < 0.05, "the stand-in's mosaic has independent pixels"
        assert own["u_variogram"] == pytest.approx(own["u_naive"], rel=0.1)
        assert own["n_cross"] == pytest.approx(130, abs=10)
        t = own["truth"]
        assert t["n_plots"] == 80 and t["z_sd"] == pytest.approx(1.05, abs=0.15)
        assert t["cover_without"] >= 0.9 and t["cover_with"] >= t["cover_without"]
        assert abs(t["common_error"]) < 0.02 and t["common_error"] == pytest.approx(0.0035, abs=0.001)
        assert abs(t["common_error"]) / own["u_cal"] == pytest.approx(1 / 6, abs=0.03)
        w = own["whatif"]
        cover = [w[k]["cover_without"] for k in ("4", "8", "16", "32", "64")]
        assert cover == sorted(cover, reverse=True), "without the common term, coverage falls as the plots grow"
        assert cover == pytest.approx([0.947, 0.9375, 0.80, 0.50, 0.0], abs=0.03)
        assert all(w[k]["cover_with"] >= w[k]["cover_without"] for k in w)
        assert 4 < w["64"]["z_mean"] < 5
        assert r["sd_pixel_ratio"] == pytest.approx(0.5, abs=0.02), "a 2 x 2 average halves the per-pixel scatter"
        assert r["gamma_first_over_plateau"] == pytest.approx(0.625, abs=0.03), "and correlates neighbours: 1 - mean(0.5, 0.5, 0.25, 0.25)"
        assert r["ratio_actual_to_naive"] == pytest.approx(2.0, abs=0.25), "the naive figure is then half the actual error"
        assert r["u_variogram"] == pytest.approx(r["sd_error"], rel=0.15), "the variogram-based figure recovers it"
        assert r["sd_error"] == pytest.approx(t["sd_error"], rel=0.12), "resampling barely changes the error of a plot mean"
        assert (r["sd_error"], t["sd_error"], r["u_variogram"]) == pytest.approx((0.033, 0.036, 0.035), abs=0.001)


def test_b2_band_depth_map(res):
    own = res["own"]
    bd = own["band_depth"]
    if not bd["has_reference"]:
        pytest.skip("the data set has no reference frames")
    assert 0 < bd["sd_kriged_rel"] < bd["u_raw_rel"], "kriging lowers the per-pixel uncertainty"
    assert bd["ratio_full_to_pointwise"] > 1, "posterior errors of neighbouring pixels are positively correlated"
    assert bd["plot_sd_full_rel"] > bd["plot_sd_pointwise_rel"]
    assert bd["u_F_pixel_kriged"] == pytest.approx(101.86 * bd["sd_kriged_rel"], rel=1e-3)
    if own["standin"]:
        assert bd["shape"] == [64, 80] and bd["n_inducing"] == 80 and bd["bin"] == 1
        assert not bd["ell_at_edge"] and not bd["sill_at_edge"]
        assert bd["u_raw_rel"] == pytest.approx(0.00178, abs=0.00005)
        assert bd["sd_kriged_rel"] == pytest.approx(0.00013, abs=0.00003) and bd["sd_kriged_rel"] < 0.1 * 0.00147
        assert bd["frac_meeting_kriged"] == 1.0
        assert bd["plot_sd_full_rel"] == pytest.approx(0.00012, abs=0.00003)
        assert bd["ratio_full_to_pointwise"] == pytest.approx(7.4, abs=1.0), "dividing pixel uncertainties by sqrt(N) understates the plot mean seven-fold"
        assert bd["plot_sd_full_rel"] < bd["plot_sd_raw_rel"]
        assert (bd["u_F_pixel_raw"], bd["u_F_pixel_kriged"]) == pytest.approx((0.18, 0.013), abs=0.003)
        t = bd["truth"]
        assert t["raw_rmse_rel"] == pytest.approx(bd["u_raw_rel"], rel=0.05), "the raw map errs by its noise"
        assert t["rmse_rel"] < 0.15 * t["raw_rmse_rel"] and t["rmse_rel"] == pytest.approx(0.00017, abs=0.00003)
        assert bd["u_raw_rel"] / t["rmse_rel"] == pytest.approx(10, abs=1.5)
        assert 0.8 < t["z_rms"] < 1.5 and t["z_rms"] == pytest.approx(1.2, abs=0.1), "stated uncertainties are about a fifth too small"
        assert t["plot_rmse_rel"] == pytest.approx(0.00014, abs=0.00003) and t["plot_z_rms"] == pytest.approx(1.2, abs=0.1)
        assert t["plot_z_rms_pointwise"] > 5
