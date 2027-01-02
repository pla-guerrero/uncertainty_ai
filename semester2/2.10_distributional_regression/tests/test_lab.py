"""Checkpoints for Lab 2.10. They mark the numbers in results.json.

The field is synthetic and every seed is fixed, so the numbers are reproducible. Tolerances are wider
than that: they allow for another seed of the networks or another library version, and they are narrow
enough to fail if a method is implemented wrongly. The last tests pin the numbers quoted in notes.md,
predictions.md and the answer cells of the lab to the executed values.
"""
import os
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
FIVE = ["linear QR", "quantile forest", "NG boosting", "Gaussian network", "mixture network"]
IDEAL_90 = 4.1254          # expected 90 % interval score of an ideal Gaussian forecast, in units of its sigma


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_pinball(res):
    a = res["a1"]
    assert (a["five_0.7"]["lo"], a["five_0.7"]["hi"]) == pytest.approx((1.6, 1.6)), "tau = 0.7: unique minimiser, the fourth value"
    assert a["five_0.7"]["min_risk"] == pytest.approx(0.25)
    assert (a["five_0.8"]["lo"], a["five_0.8"]["hi"]) == pytest.approx((1.6, 2.7)), "tau = 0.8: a flat minimum between the fourth and fifth value"
    assert a["five_0.8"]["min_risk"] == pytest.approx(0.24)
    for tau in ("0.1", "0.5", "0.9"):
        assert a["skewed"][tau]["minimiser"] == pytest.approx(a["skewed"][tau]["order_statistic"]), "the minimiser is the order statistic of rank ceil(n tau)"
    assert a["skewed"]["0.5"]["minimiser"] < a["skewed"]["0.5"]["mean"], "skewed sample: the median is below the mean"
    assert a["skewed"]["0.5"]["minimiser"] == pytest.approx(1.0, abs=0.06) and a["skewed"]["0.9"]["minimiser"] == pytest.approx(2.157, abs=0.2)
    assert a["crps_exact"] == pytest.approx(0.8963, abs=0.0001)
    assert a["crps_fine"] == pytest.approx(a["crps_exact"], abs=1e-4)
    assert a["crps_ten"] == pytest.approx(0.904, abs=0.002)
    assert a["ratio_ten"] == pytest.approx(1.0069, abs=0.003), "ten levels over-estimate the CRPS of an ideal Gaussian by 0.7 %"


def test_a2_field_and_physics(res):
    a = res["a2"]
    assert a["F_mean"] == pytest.approx(1.139, abs=0.01) and a["F_sd"] == pytest.approx(0.446, abs=0.01)
    assert (a["u_min"], a["u_median"], a["u_max"]) == pytest.approx((0.166, 0.338, 0.658), abs=0.01)
    assert a["u_max"] / a["u_min"] == pytest.approx(4.0, abs=0.3), "the noise varies four-fold"
    assert a["n_patch"] == 137
    assert a["F0_coverage"] == pytest.approx(0.727, abs=0.02), "noise-only intervals around the reference-depth retrieval under-cover"
    assert a["F0_rmse"] > 1.3 * a["u_median"]
    p = a["physical"]
    assert p["coverage"] == pytest.approx(0.90, abs=0.015), "with the true depth of each cell the noise interval is honest"
    assert a["z_sd_physical"] == pytest.approx(1.0, abs=0.04)
    assert p["width"] == pytest.approx(1.163, abs=0.01) and p["width"] > 2 * a["F_sd"]
    assert p["interval"] == pytest.approx(1.453, abs=0.03)
    assert p["interval"] / IDEAL_90 == pytest.approx(p["width"] / 3.29, rel=0.03), "interval score / 4.125 is the noise sd"
    assert a["shade_slope"] == pytest.approx(1.13, abs=0.06)
    assert a["depth_ratio_edge"] == pytest.approx(0.9897, abs=0.0005), "the depth falls by 1 % at one degree"
    theory = -0.40 * (1 - a["depth_ratio_edge"]) * 100 / (1 - 0.40)          # dF/dd ~ -L_out / (1 - d), L_out = 100
    assert theory == pytest.approx(-0.69, abs=0.01)
    assert a["angle_slope"] == pytest.approx(theory, abs=0.06)
    assert a["corr_err0_theta2"] < -0.3 and a["L_out_mean"] == pytest.approx(114.0, abs=1.0)


def test_a3_linear_quantile_regression(res):
    lp = res["a3"]["lp"]
    for tau in ("0.05", "0.5", "0.95"):
        assert lp[tau]["n_zero"] == 7, "a vertex of the linear programme has p zero residuals"
        assert float(tau) - 7 / 300 - 1e-9 <= lp[tau]["share_negative"] <= float(tau) + 1e-9
        assert lp[tau]["loss_mm"] >= lp[tau]["loss_lp"] - 1e-9, "the linear programme is exact"
        assert lp[tau]["loss_mm"] == pytest.approx(lp[tau]["loss_lp"], rel=1e-3), "majorisation reaches the same loss"
    hom, lin = res["a3"]["split0"]["homoscedastic"], res["a3"]["split0"]["linear_qr"]
    assert hom["coverage"] == pytest.approx(0.90, abs=0.03) and lin["coverage"] == pytest.approx(0.90, abs=0.03)
    assert hom["coverage_by_noise_third"][0] > 0.94 and hom["coverage_by_noise_third"][2] < 0.89, "one width for all: too wide where quiet, too narrow where noisy"
    assert np.ptp(hom["width_by_noise_third"]) < 1e-9
    assert all(0.86 < c < 0.92 for c in lin["coverage_by_noise_third"]), "quantile regression is level across the noise thirds"
    assert lin["width_by_noise_third"][0] < lin["width_by_noise_third"][1] < lin["width_by_noise_third"][2]
    assert lin["interval"] < 0.9 * hom["interval"] and lin["crps"] < hom["crps"], "the proper scores reward the difference"
    assert 0 < res["a3"]["crossing"] < 0.01


def test_a4_gaussian_likelihood(res):
    a = res["a4"]
    assert a["gradient_error"] < 1e-3
    names = ("full", "no angle term", "brightness only")
    for name in names:
        assert a[name]["z2_train"] == pytest.approx(1.0, abs=2e-3), "z^2 averages to one on the training data for any mean model"
        assert 0.88 < a[name]["coverage"] < 0.93
    assert a["full"]["rmse"] < a["no angle term"]["rmse"] < a["brightness only"]["rmse"]
    assert a["full"]["mean_sigma"] < a["no angle term"]["mean_sigma"] < a["brightness only"]["mean_sigma"], "sigma grows by what the mean lost"
    assert a["brightness only"]["rmse"] == pytest.approx(0.338, abs=0.02) and a["full"]["rmse"] == pytest.approx(0.249, abs=0.02)
    e = a["edge"]
    assert e["var_deficient"] > 1.1 * e["var_full"]
    assert e["var_deficient"] == pytest.approx(e["var_full_plus_bias"], rel=0.12), "variance = noise + squared shift of the mean"
    assert e["mean_shift"] < -0.05
    assert e["miss_above"] > 0.06 and e["miss_below"] < 0.02, "the misses are one-sided"


def test_b1_quantile_forest(res):
    b = res["b1"]
    assert b["row_sum_error"] < 1e-9 and b["mean_error"] < 1e-9, "weights sum to one and reproduce the forest's mean"
    assert b["max_upper"] <= b["max_train"] + 1e-12, "no quantile outside the range of the training targets"
    assert 40 < b["effective_neighbours"] < 120
    assert 0.87 < b["coverage"] < 0.92 and b["interval"] == pytest.approx(0.87, abs=0.05)
    assert sum(b["importances"]) == pytest.approx(1.0) and b["importances"][4] < 0.02
    assert b["weight_within"]["4"] > 8 * b["cells_within"]["4"], "the weights are local on the ground although no coordinate was given"
    assert b["weight_within"]["4"] == pytest.approx(0.14, abs=0.03) and b["weight_within"]["8"] == pytest.approx(0.24, abs=0.04)
    assert b["cells_within"]["4"] == pytest.approx(0.011, abs=0.002) and b["cells_within"]["8"] == pytest.approx(0.043, abs=0.004)


def test_b2_natural_gradient(res):
    b = res["b2"]
    for key in ("rmse", "mean_sigma", "coverage"):
        assert b["natural_1"][key] == pytest.approx(b["natural_10"][key], rel=1e-6), "the natural gradient has no unit"
    assert b["sd_target"] == pytest.approx(0.441, abs=0.005)
    assert b["natural_1"]["rmse"] == pytest.approx(0.223, abs=0.01)
    assert b["ordinary_10"]["rmse"] == pytest.approx(0.383, abs=0.015), "large numbers: the mean has hardly moved"
    assert b["natural_1"]["rmse"] * 1.5 < b["ordinary_10"]["rmse"] < b["sd_target"]
    assert 0.87 < b["ordinary_10"]["coverage"] < 0.92, "and sigma reports the error of that mean, correctly"
    assert b["ordinary_1"]["rmse"] > b["sd_target"], "original unit: the steps grow as the variance shrinks and the fit diverges"
    assert b["ordinary_1"]["coverage"] < 0.85
    assert 0.83 < b["natural_1"]["coverage"] < 0.89 and b["natural_1"]["z2_test"] > 1.1, "variance fitted on training residuals is too small"


def test_b3_mixture_network(res):
    b = res["b3"]
    assert 0.86 < b["coverage"] < 0.92
    assert b["interval"] < 0.90 and b["width"] < 0.70
    assert 0.2 < b["share_between"] < 0.8 and 0.4 < b["mean_largest_weight"] < 0.9
    assert b["skew_ratio_median"] > 1.0, "the predictive distributions are skewed to the right"


def test_b4_two_splits(res):
    b, phys = res["b4"], res["a2"]["physical"]
    expected = {  # coverage random, coverage blocked, interval random, interval blocked
        "linear QR": (0.895, 0.846, 0.923, 1.108), "quantile forest": (0.909, 0.776, 0.835, 1.478),
        "NG boosting": (0.872, 0.747, 0.865, 1.433), "Gaussian network": (0.882, 0.728, 0.844, 1.523),
        "mixture network": (0.885, 0.689, 0.790, 1.702)}
    for name, (cr, cb, ir, ib) in expected.items():
        m = b[name]
        assert m["random"]["coverage"] == pytest.approx(cr, abs=0.02) and m["blocked"]["coverage"] == pytest.approx(cb, abs=0.035)
        assert m["random"]["interval"] == pytest.approx(ir, rel=0.05) and m["blocked"]["interval"] == pytest.approx(ib, rel=0.08)
        assert m["random"]["coverage"] > 0.85, "random split: about nominal"
        assert m["blocked"]["coverage"] < m["random"]["coverage"] - 0.03, "blocked split: the same intervals miss more often"
        assert 0.90 < m["width_change"] < 1.02, "and they are about as wide as before"
        assert m["optimism"] > 1.15
        assert m["random"]["interval"] < 0.7 * phys["interval"], "random split: far sharper than the physical retrieval"
        assert m["random"]["crps"] < m["blocked"]["crps"]
    assert b["best_random"] == "mixture network" and b["best_blocked"] == "linear QR", "the ranking reverses"
    assert max(FIVE, key=lambda n: b[n]["optimism"]) == "mixture network" and min(FIVE, key=lambda n: b[n]["optimism"]) == "linear QR"
    assert sum(b[n]["blocked"]["interval"] > phys["interval"] for n in FIVE) == 3, "three learned methods are worse than the physical retrieval"
    assert b["homoscedastic"]["optimism"] < b["linear QR"]["optimism"]


def test_b4_blocks_are_the_test_cases(res):
    b = res["b4"]
    assert len(b["yield_block"]) == 16
    richest = int(np.argmax(b["yield_block"]))
    assert b["patch_block"] == 9 and richest == 14
    assert max(b["yield_block"]) == pytest.approx(1.74, abs=0.02) and min(b["yield_block"]) == pytest.approx(0.70, abs=0.02)
    for name in FIVE:
        m = b[name]
        assert m["worst_block"] == richest != b["patch_block"], "the worst block has the highest hidden yield; it is not the patch"
        assert m["block_coverage_min"] < 0.45 and 0.15 < m["block_coverage_sd"] < 0.28
        assert m["se_blocks"] == pytest.approx(m["block_coverage_sd"] / 4)
        c = m["blocked"]["coverage"]
        assert m["n_eff"] == pytest.approx(c * (1 - c) / m["se_blocks"] ** 2, rel=1e-6)
        assert m["ci_half_width"] == pytest.approx(1.96 * sqrt(c * (1 - c) / 4096), rel=0.05), "Clopper-Pearson for 4096 independent cells"
        assert m["se_blocks"] > 3 * m["ci_half_width"] / 1.96
        assert 40 < m["n_eff"] < 90, "about sixty effective cells, not 4096"


def test_b5_block_size(res):
    b = res["b5"]
    assert b["sizes"] == [1, 4, 8, 16, 32] and b["lags"] == [1, 4, 8, 16]
    for name in ("linear QR", "boosted quantiles"):
        cov, isc = b[name]["coverage"], b[name]["interval"]
        assert abs(cov[1] - cov[0]) < 0.02 and isc[1] < 1.05 * isc[0], "blocks of four cells change nothing"
        assert cov[3] < cov[0] - 0.04 and cov[4] < cov[3] - 0.1, "blocks of 16 and 32 do"
        assert isc[0] < isc[2] < isc[3] < isc[4]
    assert b["linear QR"]["coverage"][4] == pytest.approx(0.67, abs=0.03) and b["boosted quantiles"]["coverage"][4] == pytest.approx(0.58, abs=0.04)
    assert b["boosted quantiles"]["interval"][4] > 2.0
    lin, forest = b["residual_autocorrelation"]["linear QR"], b["residual_autocorrelation"]["quantile forest"]
    assert lin == pytest.approx([0.66, 0.62, 0.50, 0.26], abs=0.03), "residuals of the random split are correlated over many cells"
    assert forest == pytest.approx([0.53, 0.41, 0.32, 0.20], abs=0.04)
    assert lin[0] > lin[2] > lin[3] and all(f < l for f, l in zip(forest, lin)), "the flexible model hides part of the structure"
    assert b["yield_autocorrelation"] == pytest.approx([0.97, 0.82, 0.57, 0.15], abs=0.02)


def test_b6_area_of_applicability(res):
    b = res["b6"]
    assert b["blocked"]["share_outside"] == pytest.approx(0.05, abs=0.015)
    assert b["blocked"]["patch_flagged"] > 0.75 and b["random"]["patch_flagged"] < 0.2, "the patch is outside the area only when its block is held out"
    assert b["blocked"]["rest_flagged"] < 0.04 and b["random"]["share_outside"] < 0.04
    assert b["blocked"]["patch_flagged_q95"] > 0.75 and b["blocked"]["share_outside_q95"] == pytest.approx(0.042, abs=0.015), "the other threshold gives the same picture"
    assert b["blocked"]["threshold"] > b["random"]["threshold"] > 0
    assert b["worst_block_flagged"] == pytest.approx(0.145, abs=0.03), "most of the worst-covered block is inside the area"
    for name in FIVE:
        m = b["methods"][name]
        assert m["coverage_outside"] < 0.45 and m["interval_outside"] > 1.5 * m["interval_inside"], "outside the area the methods fail"
        assert 0.68 < m["coverage_inside"] < 0.89, "inside it the coverage is still below nominal: concept shift is invisible to the index"
        assert m["coverage_inside"] < res["b4"][name]["random"]["coverage"]


# ---------------------------------------------------------------------------------------------
# Numbers quoted in the prose, pinned to the executed values
# ---------------------------------------------------------------------------------------------

def test_numbers_quoted_in_notes_section_8(res):
    b, phys = res["b4"], res["a2"]["physical"]
    table = {  # coverage random, coverage blocked, width random, interval random, interval blocked
        "linear QR": (0.895, 0.846, 0.753, 0.923, 1.108), "quantile forest": (0.909, 0.776, 0.674, 0.835, 1.478),
        "NG boosting": (0.872, 0.747, 0.591, 0.865, 1.433), "Gaussian network": (0.882, 0.728, 0.608, 0.844, 1.523),
        "mixture network": (0.885, 0.689, 0.595, 0.790, 1.702)}
    for name, row in table.items():
        got = (b[name]["random"]["coverage"], b[name]["blocked"]["coverage"], b[name]["random"]["width"],
               b[name]["random"]["interval"], b[name]["blocked"]["interval"])
        # trained networks differ in the second decimal between processors; the quoted digits are an author check
        tol = 0.03 if "network" in name and not os.environ.get("UQCOURSE_STRICT") else 0.0006
        assert got == pytest.approx(row, abs=tol), name
    assert (phys["coverage"], phys["width"], phys["interval"]) == pytest.approx((0.900, 1.163, 1.453), abs=0.0006)
    assert phys["interval"] / IDEAL_90 == pytest.approx(0.352, abs=0.0006)
    assert b["mixture network"]["random"]["interval"] / IDEAL_90 == pytest.approx(0.192, abs=0.0006 if os.environ.get("UQCOURSE_STRICT") else 0.02)
    changes = [abs(1 - b[n]["width_change"]) for n in FIVE]
    assert max(changes) < (0.07 if os.environ.get("UQCOURSE_STRICT") else 0.1), "the widths change by less than 7 %"
    drops = [b[n]["random"]["coverage"] - b[n]["blocked"]["coverage"] for n in FIVE]
    assert min(drops) == pytest.approx(0.05, abs=0.005 if os.environ.get("UQCOURSE_STRICT") else 0.02) and max(drops) == pytest.approx(0.20, abs=0.006 if os.environ.get("UQCOURSE_STRICT") else 0.03), "coverages fall by 5 to 20 points"
    sds = [b[n]["block_coverage_sd"] for n in FIVE]
    assert (min(sds), max(sds)) == pytest.approx((0.18, 0.25), abs=0.005 if os.environ.get("UQCOURSE_STRICT") else 0.02)
    assert np.mean([b[n]["se_blocks"] for n in FIVE]) == pytest.approx(0.05, abs=0.01)
    assert np.mean([b[n]["ci_half_width"] for n in FIVE]) == pytest.approx(0.01, abs=0.005)
    assert np.mean([b[n]["n_eff"] for n in FIVE]) == pytest.approx(60, abs=5 if os.environ.get("UQCOURSE_STRICT") else 12)
    mins = [b[n]["block_coverage_min"] for n in FIVE]
    assert (min(mins), max(mins)) == pytest.approx((0.14, 0.40), abs=0.005 if os.environ.get("UQCOURSE_STRICT") else 0.04)
    a = res["b6"]
    assert a["blocked"]["share_outside"] == pytest.approx(0.05, abs=0.005) and a["blocked"]["patch_flagged"] == pytest.approx(0.86, abs=0.005)
    outside = [a["methods"][n]["coverage_outside"] for n in FIVE]
    inside = [a["methods"][n]["coverage_inside"] for n in FIVE]
    assert (min(outside), max(outside)) == pytest.approx((0.18, 0.36), abs=0.005 if os.environ.get("UQCOURSE_STRICT") else 0.04)
    assert (min(inside), max(inside)) == pytest.approx((0.71, 0.87), abs=0.005 if os.environ.get("UQCOURSE_STRICT") else 0.03)
    assert 1 - a["worst_block_flagged"] == pytest.approx(0.85, abs=0.01)


def test_numbers_quoted_in_predictions_and_answer_cells(res):
    a2, b2, b4 = res["a2"], res["b2"], res["b4"]
    # predictions.md, header and questions 6 and 7
    assert (a2["F_mean"], a2["F_sd"]) == pytest.approx((1.14, 0.45), abs=0.006)
    assert (a2["u_min"], a2["u_median"], a2["u_max"]) == pytest.approx((0.17, 0.34, 0.66), abs=0.006)
    assert (b2["natural_1"]["rmse"], b2["sd_target"]) == pytest.approx((0.22, 0.44), abs=0.006)
    assert a2["physical"]["interval"] == pytest.approx(1.45, abs=0.006)
    # Why? prompt of notes section 6 and its answer
    assert (b4["linear QR"]["random"]["interval"], b4["linear QR"]["blocked"]["interval"]) == pytest.approx((0.92, 1.11), abs=0.006)
    # answer cells of the lab
    assert res["a1"]["ratio_ten"] - 1 == pytest.approx(0.007, abs=0.001)
    assert a2["shade_slope"] == pytest.approx(1.1, abs=0.06) and a2["angle_slope"] == pytest.approx(-0.7, abs=0.06)
    assert res["a3"]["crossing"] < 0.01
    assert res["b1"]["weight_within"]["4"] / res["b1"]["cells_within"]["4"] > 10
    assert b2["ordinary_10"]["rmse"] == pytest.approx(0.38, abs=0.006) and b2["natural_1"]["coverage"] == pytest.approx(0.86, abs=0.006)
    assert b2["sd_target"] ** 2 == pytest.approx(0.2, abs=0.01) and (10 * b2["sd_target"]) ** 2 == pytest.approx(19, abs=0.5)
    assert b2["natural_1"]["mean_sigma"] == pytest.approx(0.18, abs=0.006)
    assert 0.1 / b2["natural_1"]["mean_sigma"] ** 2 == pytest.approx(3.0, abs=0.3), "ordinary gradient: a step above 2 near a good fit"
    rand = [b4[n]["random"]["coverage"] for n in FIVE]
    assert (min(rand), max(rand)) == pytest.approx((0.87, 0.91), abs=0.005)
