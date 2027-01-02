"""Checkpoints for Lab 2.14. They mark the numbers in results.json."""
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
U = sqrt(0.15**2 + 0.10**2)
TC_SD, TC_BETA, VAR_T = np.array([0.15, 0.10, 0.25]), np.array([1.0, 0.9, 1.2]), 0.25


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def chi2_power(scale=1.0, shift=0.0, n=30):
    lo, hi = stats.chi2.ppf([0.025, 0.975], n)
    dist = stats.ncx2(n, n * shift**2) if shift else stats.chi2(n)
    return dist.cdf(lo / scale**2) + dist.sf(hi / scale**2)


def test_a1_compatibility_scores(res):
    a = res["a1"]
    expected = {"correct": (0.0, 1.0), "reference understated": (0.0, sqrt(0.15**2 + 0.20**2) / U), "product biased": (0.10 / U, 1.0),
                "footprint mismatch": (0.0, sqrt(U**2 + 0.20**2) / U), "shared error": (0.0, sqrt(U**2 - 2 * 0.08**2) / U)}
    for name, (mean, sd) in expected.items():
        assert a[name]["mean"] == pytest.approx(mean, abs=0.04), name
        assert a[name]["sd"] == pytest.approx(sd, abs=0.03), name
        frac = stats.norm.cdf((2 - mean) / sd) - stats.norm.cdf((-2 - mean) / sd)
        assert a[name]["frac_en"] == pytest.approx(frac, abs=0.012), name
        assert a[name]["reject"] == pytest.approx(chi2_power(sd, mean), abs=0.07), name
    assert a["footprint mismatch"]["sd"] > 1.4 and a["shared error"]["sd"] < 0.82
    assert a["product biased"]["frac_en"] > 0.9, "one comparison at a time hardly sees a bias of half the uncertainty"
    assert a["repaired"]["sd_with_rep"] == pytest.approx(1.0, abs=0.03) and a["repaired"]["sd_with_cov"] == pytest.approx(1.0, abs=0.03)


def test_a2_attenuation_and_deming(res):
    a = res["a2"]
    assert a["kappa"] == pytest.approx(0.8) and a["lam"] == pytest.approx(0.5625)
    big = a["1600"]
    assert big["ols"] == pytest.approx(0.80, abs=0.005) and big["intercept"] == pytest.approx(0.30, abs=0.008)
    assert big["reverse"] == pytest.approx(1.1406, abs=0.006)
    assert big["deming"] == pytest.approx(1.0, abs=0.006), "Deming with the right lambda is consistent"
    assert big["deming_x4"] == pytest.approx(0.8813, abs=0.006) and big["deming_d4"] == pytest.approx(1.0934, abs=0.006)
    assert 0.45 < a["25"]["coverage"] < 0.66 and a["100"]["coverage"] < 0.08 and a["400"]["coverage"] == 0.0
    assert a["1600"]["se"] < a["25"]["se"] / 7, "the interval shrinks around the attenuated value"
    for n in ("25", "100", "400", "1600"):
        assert a[n]["ols"] < 1 < a[n]["reverse"], "the two least-squares lines bracket the truth"


def test_a3_york_closed_forms(res):
    a = res["a3"]
    assert a["deming_diff"] < 1e-9, "equal errors and r = 0: York is Deming"
    assert a["wls_diff"] < 1e-9, "no error in x: York is weighted least squares, standard errors included"
    assert a["full_diff"] < 1e-6 and a["full_S_diff"] < 1e-6, "York finds the minimum of the full objective"
    assert 2 <= a["n_iter"] < 100


def test_a3_york_simulation(res):
    sim = res["a3"]["sim"]
    york, wls, r0, ols = sim["York"], sim["WLS, x exact"], sim["York, r ignored"], sim["OLS"]
    assert york["mean"] == pytest.approx(0.9, abs=0.004)
    assert york["se"] == pytest.approx(york["sd"], rel=0.06), "the stated standard error matches the scatter"
    assert york["coverage"] == pytest.approx(0.95, abs=0.015)
    assert res["a3"]["S_reduced"] == pytest.approx(1.0, abs=0.03)
    assert wls["mean"] < 0.885 and ols["mean"] < 0.885, "attenuation"
    assert wls["se"] < 0.9 * wls["sd"] and wls["coverage"] < 0.9
    assert r0["se"] > 1.25 * r0["sd"] and r0["coverage"] > 0.98, "ignoring a positive correlation overstates the uncertainty"
    assert abs(r0["mean"] - york["mean"]) < 0.006


def tc_sampling_sd(j, N):
    s = (TC_SD * TC_BETA[j] / TC_BETA) ** 2
    k, l = [m for m in range(3) if m != j]
    return sqrt((2 * s[j] ** 2 + s[j] * s[k] + s[j] * s[l] + s[k] * s[l]) / N)


def test_a4_triple_collocation_recovers(res):
    base = res["a4"]["base"]
    for j in range(3):
        tol = 4 * tc_sampling_sd(j, 2000) / (2 * TC_SD[j])            # four standard deviations of the estimate, as an sd
        assert base["sd"][j] == pytest.approx(TC_SD[j], abs=tol)
    assert base["scale"] == pytest.approx(TC_BETA.tolist(), abs=0.04) and base["sd_truth"] == pytest.approx(0.5, abs=0.04)


def test_a4_sampling(res):
    for N in ("30", "100"):
        s = res["a4"]["sampling"][N]
        for j in range(3):
            assert s["formula"][j] == pytest.approx(tc_sampling_sd(j, int(N)), rel=1e-9)
            assert s["sd"][j] == pytest.approx(s["formula"][j], rel=0.10), "first-order formula against 2000 campaigns"
    s30 = res["a4"]["sampling"]["30"]
    assert s30["frac_negative"][1] == pytest.approx(0.08, abs=0.025), "the best system has the least certain error variance"
    assert s30["frac_negative"][2] < 0.01 and res["a4"]["sampling"]["100"]["frac_negative"][1] < 0.02


def test_a4_breaking_the_assumptions(res):
    b = res["a4"]["break"]
    tol = 8e-4
    assert b["assumptions hold"]["var"] == pytest.approx((TC_SD**2).tolist(), abs=tol)
    c = 0.5 * 0.10 * 0.25
    assert b["correlated errors"]["var"] == pytest.approx([0.0225 + 0.25 * c / (0.27 + c), 0.01 - 0.75 * c, 0.0625 - c * 1.2 / 0.9], abs=tol)
    assert b["correlated errors"]["sd"][0] > 0.175 and b["correlated errors"]["sd"][1] < 0.04, "the independent system is blamed"
    assert b["correlated errors"]["scale"] == pytest.approx([1, (0.27 + c) / 0.30, (0.27 + c) / 0.225], abs=0.006)
    assert b["non-linear system 3"]["var"] == pytest.approx([0.0225, 0.01, 0.0625 + 2 * 1.44 * 0.09 * VAR_T**2], abs=tol)
    assert b["error depends on truth"]["var"] == pytest.approx((TC_SD**2).tolist(), abs=tol), "a gain error leaves no trace in the variance"
    assert b["error depends on truth"]["scale"] == pytest.approx([1, 1.125, 1.5], abs=0.006)
    assert b["error depends on truth"]["sd_truth"] == pytest.approx(0.4, abs=0.004)
    assert b["representativeness"]["var"] == pytest.approx([0.0225, 0.01, 0.0625 + 1.44 * VAR_T * 0.04 / 0.29], abs=tol)
    assert b["representativeness"]["scale"] == pytest.approx([1, 0.9, 1.2 * 0.25 / 0.29], abs=0.006)


def test_a5_footprint_mismatch(res):
    a = res["a5"]
    assert a["white"]["formula"] == pytest.approx(0.3 * sqrt(1 / 9 - 1 / 225), rel=1e-9)
    yy, xx = np.mgrid[0:21, 0:21]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    dist = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))

    def block(cy, cx, half):
        w = np.zeros((21, 21))
        w[cy - half:cy + half + 1, cx - half:cx + half + 1] = 1
        return (w / w.sum()).ravel()

    prod, ref, shifted = block(10, 10, 7), block(10, 10, 1), block(10, 14, 1)
    for length in ("0.5", "5", "50"):
        C = 0.09 * np.exp(-dist / float(length))
        for key, w in (("centred", prod - ref), ("shifted", prod - shifted), ("spot_to_spot", ref - shifted)):
            assert a[length][key] == pytest.approx(sqrt(w @ C @ w), rel=1e-8), (length, key)
    assert a["0.5"]["centred"] < a["5"]["centred"] > a["50"]["centred"], "largest when the correlation length matches the footprints"
    u = a["5"]["centred"]
    assert a["sampled_sd"] == pytest.approx(u, rel=0.04)
    assert a["zeta_sd_without"] == pytest.approx(sqrt(0.005 + u**2) / sqrt(0.005), rel=0.04)
    assert a["zeta_sd_with"] == pytest.approx(1.0, abs=0.04)


def test_a6_effective_sample_size(res):
    for sig_o in (0.0, 0.05):
        a = res["a6"][f"sig_o={sig_o}"]
        var = sig_o**2 / 3 + 0.08**2 / 30 + 0.73**2 / 12_000
        total = 0.73**2 + 0.08**2 + sig_o**2
        assert a["sd_formula"] == pytest.approx(sqrt(var), rel=1e-9) and a["sd_naive"] == pytest.approx(sqrt(total / 12_000), rel=1e-9)
        assert a["sd_mean"] == pytest.approx(a["sd_formula"], rel=0.08)
        assert a["n_eff_pixels"] == pytest.approx(total / var, rel=1e-9)
        assert a["reject_pixels"] == pytest.approx(2 * stats.norm.sf(1.96 * a["sd_naive"] / a["sd_formula"]), abs=0.05)
        assert a["reject_overpasses"] == pytest.approx(0.05, abs=0.025), "the overpass is always a valid unit"
    assert res["a6"]["sig_o=0.0"]["n_eff_pixels"] == pytest.approx(2092, abs=1)
    assert res["a6"]["sig_o=0.0"]["reject_cells"] == pytest.approx(0.05, abs=0.025), "cells are the unit when nothing is shared between them"
    assert 0.2 < res["a6"]["sig_o=0.05"]["reject_cells"] < 0.4, "an error shared by an overpass breaks the test over cells"
    f = res["a6"]["floor"]
    assert f["limit"] == pytest.approx(0.08 / sqrt(30)) and f["limit"] < f["m40000"] < f["m400"]
    assert f["m40000"] == pytest.approx(f["limit"], rel=0.01), "a hundred times more pixels reach the floor and no further"


def test_b_led_series(res):
    led = res["own_led"]
    assert led["n_cells"] >= 3 and led["n_pixels"] >= led["n_cells"]
    assert led["u_slope_total"] >= led["u_slope_fit"] > 0
    assert abs(led["zeta_slope"]) <= abs(led["zeta_slope_fit_only"]) + 1e-12
    assert led["zeta_cell_noise_sd"] > 0 and led["zeta_cell_full_sd"] <= led["zeta_cell_noise_sd"] + 1e-12
    if not (res["standin"] and led["simulated"]):
        return
    assert (led["n_panels"], led["levels_per_panel_and_pass"], led["n_overpasses"], led["n_cells"], led["n_pixels"]) == (2, 5, 3, 30, 12_000)
    assert led["u_pixel"] == pytest.approx(0.64, abs=0.03) and led["u_noise_cell"] == pytest.approx(0.032, abs=0.002)
    # the simulated LED reads 2 % high: the expected slope is 1/1.02
    assert led["slope"] == pytest.approx(1 / 1.02, abs=3.5 * led["u_slope_fit"])
    assert led["u_slope_fit"] == pytest.approx(0.0078, abs=0.0008) and led["u_rel_common"] == pytest.approx(0.03)
    assert led["u_slope_total"] == pytest.approx(sqrt(led["u_slope_fit"] ** 2 + (led["slope"] * 0.03) ** 2))
    assert led["wls"]["sb"] < 0.8 * led["york_all"]["sb"], "taking the LED as exact understates the slope's uncertainty"
    assert led["york_all"]["S_reduced"] > 1.5, "a term is missing from a fit over all cells: the overpass"
    G = 0.4 * 0.4 * 1200 / (pi * 0.6)
    for ov, drift in (("1", 6e-4), ("2", -2e-4), ("3", -5e-4)):
        p = led["per_pass"][ov]
        assert p["a"] == pytest.approx(G * drift, abs=4 * p["sa"]), "the intercept of a pass is G times its depth error"
        assert p["S_reduced"] < 3.0
    assert led["sd_between_passes"] > 2 * led["mean_sa_per_pass"], "the intercepts scatter by more than each fit states"
    assert led["t_quantile"] == pytest.approx(4.30, abs=0.005)
    assert led["zeta_pixel_sd"] == pytest.approx(1.0, abs=0.03), "per pixel the noise hides everything"
    assert abs(led["zeta_pixel_mean_in_se"]) > 4
    assert led["zeta_cell_noise_sd"] > 2.0 and 0.6 < led["zeta_cell_full_sd"] < 1.4
    # the prose of the lab and the notes quotes this realisation
    assert led["slope"] == pytest.approx(0.97, abs=0.005) and led["zeta_slope_fit_only"] == pytest.approx(-3.9, abs=0.2)
    assert led["zeta_slope"] == pytest.approx(-1.0, abs=0.1) and led["zeta_cell_noise_sd"] == pytest.approx(2.7, abs=0.1)


def test_b_zero_fluorescence_target(res):
    zero = res["own_zero"]
    if not (zero["has_reference"] and zero["enough_frames"]):
        pytest.skip("no in-flight reference with at least four frames")
    for key in ("one_ratio_for_the_frame", "raw_map_test_noise_only", "raw_map_map_noise_included", "fitted_map"):
        assert zero[key]["zeta_sd"] > 0 and 0 <= zero[key]["frac_en"] <= 1
    assert zero["raw_map_map_noise_included"]["zeta_sd"] < zero["raw_map_test_noise_only"]["zeta_sd"]
    if not res["standin"]:
        return
    assert zero["n_pixels"] == 5120 and zero["n_build"] == zero["n_test"] == 5
    assert zero["one_ratio_for_the_frame"]["zeta_sd"] > 4 and zero["one_ratio_for_the_frame"]["frac_en"] < 0.3
    assert abs(zero["one_ratio_for_the_frame"]["mean_zeta_scaled"]) > 100
    assert zero["raw_map_test_noise_only"]["zeta_sd"] == pytest.approx(sqrt(2), abs=0.04), "the map's own noise equals the test noise"
    assert zero["raw_map_map_noise_included"]["zeta_sd"] == pytest.approx(1.0, abs=0.03)
    assert zero["fitted_map"]["zeta_sd"] == pytest.approx(1.0, abs=0.03)
    assert zero["fitted_map"]["frac_en"] == pytest.approx(0.9545, abs=0.01)
    for key in ("raw_map_test_noise_only", "raw_map_map_noise_included", "fitted_map"):
        assert abs(zero[key]["mean_zeta_scaled"]) < 3, "no shared error in the stand-in's reference"
        assert abs(zero[key]["mean_F"]) < 0.02
