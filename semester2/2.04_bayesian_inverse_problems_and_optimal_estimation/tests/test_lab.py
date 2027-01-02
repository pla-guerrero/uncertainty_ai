"""Checkpoints for Lab 2.4. They mark the numbers in results.json.

Tolerances: quantities that are deterministic given the forward model are checked tightly; Monte Carlo
estimates are given about three standard errors; the sampler is compared with the exact posterior.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


# ------------------------------------------------------------------------------------------ A1
def test_a1_two_bands_are_the_fld(res):
    a = res["a1"]
    assert a["sv_two"] == pytest.approx([410.87, 0.5072], rel=1e-3)
    assert a["cond_two"] == pytest.approx(810, rel=5e-3)
    assert a["fld_weight_error"] < 1e-9, "the F-row of the inverse is the FLD with path and fluorescence shape"
    assert a["d_band"] == pytest.approx(0.3990, abs=3e-4)
    assert a["sd_F_two"] == pytest.approx(0.6975, rel=2e-3)
    assert a["f_row_norm"] == pytest.approx(1 / a["sv_two"][1], rel=1e-3), "1 / smallest singular value is the length of the F-row"
    assert a["diff_gain"] == pytest.approx(113.4, rel=2e-3), "the differential-mode gain of Week 1.6, with this forward model"


def test_a1_null_space_and_whitening(res):
    a = res["a1"]
    assert a["null_dr"] == pytest.approx(0.00512, rel=5e-3) and a["null_dF"] == pytest.approx(-0.799, rel=5e-3)
    w = a["whitened"]
    assert w["two bands, (r, F)"] == pytest.approx([133.3, 1.433], rel=2e-3)
    assert len(w["two bands, (r, a, F)"]) == 2 and w["two bands, (r, a, F)"] == pytest.approx([133.3, 1.835], rel=2e-3)
    assert w["eight channels, (r, a, F)"] == pytest.approx([278.0, 13.12, 2.362], rel=2e-3)


# ------------------------------------------------------------------------------------------ A2
def test_a2_retrieval(res):
    a = res["a2"]
    assert a["gain_forms_differ"] < 1e-8 and a["blr_differs"] < 1e-8, "two forms of the gain; Week 1.9's formula"
    assert a["dofs"] == pytest.approx(a["dofs_from_sv"], abs=1e-8) and a["dofs"] == pytest.approx(2.842, abs=2e-3)
    assert a["bits"] == pytest.approx(13.20, abs=0.02)
    assert a["sd"] == pytest.approx([0.00143, 0.0000844, 0.3881], rel=0.01)
    truth = np.array([0.40, 0.0002, 1.5])
    assert np.all(np.abs(np.array(a["x_hat"]) - truth) < 4 * np.array(a["sd"]))
    A = np.array(a["A"])
    assert A[2, 2] == pytest.approx(0.849, abs=2e-3) and A[2, 1] == pytest.approx(-14.0, abs=0.1) and A[2, 0] == pytest.approx(0.0228, abs=5e-4)
    assert a["corr_rF"] == pytest.approx(-0.926, abs=3e-3) and a["corr_aF"] == pytest.approx(0.427, abs=3e-3)


def test_a2_table_of_instruments(res):
    t = res["a2"]["table"]
    two, two3 = t["two bands, (r, F) | 100"], t["two bands, (r, a, F) | 100"]
    assert t["two bands, (r, F) | 1"]["dofs"] == pytest.approx(1.672, abs=2e-3) and two["sd_F"] == pytest.approx(0.0696, rel=0.01)
    assert two3["sd_F"] == pytest.approx(0.626, rel=0.01), "no amount of data resolves the null direction"
    assert two3["dofs"] < 2.0 and two3["dofs"] == pytest.approx(1.997, abs=2e-3)
    assert t["two bands, (r, a, F) | 1"]["A_Fa"] == pytest.approx(375.7, rel=0.01) and two3["A_Fa"] == pytest.approx(485.9, rel=0.01)
    assert t["two bands, (r, a, F) | 1"]["A_FF"] == pytest.approx(0.471, abs=2e-3) and two3["A_FF"] == pytest.approx(0.609, abs=2e-3)
    assert t["three bands, (r, a, F) | 100"]["dofs"] == pytest.approx(2.996, abs=2e-3)
    eight = t["eight channels, (r, a, F) | 100"]
    assert eight["A_FF"] == pytest.approx(0.998, abs=1e-3) and eight["sd_F"] == pytest.approx(0.0421, rel=0.01)
    assert eight["bits"] == pytest.approx(23.04, abs=0.02)


def test_a2_flat_prior_is_the_fld(res):
    f = res["a2"]["flat"]
    assert f["G_minus_Kinv"] < 1e-6 and f["A_minus_I"] < 1e-6 and f["dofs"] == pytest.approx(2.0, abs=1e-6)
    assert f["sd_F"] == pytest.approx(f["sd_F_lpu"], rel=1e-6), "the posterior covariance is the law of propagation"


# ------------------------------------------------------------------------------------------ A3
def test_a3_smoothing_and_measurement_error(res):
    a = res["a3"]
    fixed, prior, narrow = a["fixed"], a["prior"], a["narrow"]
    assert fixed["bias_F_pred"] == pytest.approx(-0.0770, abs=5e-4)
    assert fixed["bias_F_mc"] == pytest.approx(fixed["bias_F_pred"], abs=0.008), "20 000 draws: standard error 0.0025"
    assert fixed["sd_F_mc"] == pytest.approx(fixed["sd_F_pred"], rel=0.02) and fixed["sd_F_pred"] == pytest.approx(0.3574, rel=2e-3)
    assert prior["sd_F_smoothing"] ** 2 + prior["sd_F_measurement"] ** 2 == pytest.approx(prior["sd_F_hat"] ** 2, rel=1e-6)
    assert prior["sd_F_mc"] == pytest.approx(prior["sd_F_hat"], rel=0.02) and prior["max_cov_diff"] < 0.04
    assert narrow["sd_F_mc"] == pytest.approx(narrow["sd_F_pred"], rel=0.02)
    assert narrow["sd_F_pred"] < narrow["sd_F_hat"], "a prior wider than the population: S_hat overstates the error"


def test_a3_model_parameter_error(res):
    a = res["a3"]
    m = a["model"]
    assert m["sd_F_pred"] == pytest.approx(0.0649, rel=0.01)
    assert m["sd_F_mc"] == pytest.approx(m["sd_F_pred"], rel=0.08), "1000 draws through the full model"
    assert [m["per_parameter"][k] for k in ("shift", "height", "sun angle")] == pytest.approx([0.0202, 0.0391, 0.0477], rel=0.01)
    assert m["dF_per_unit"]["shift"] == pytest.approx(-4.03, abs=0.05)
    b = a["budget"]
    assert b["1"]["total"] == pytest.approx(0.3935, rel=5e-3) and b["10000"]["total"] == pytest.approx(0.0766, rel=5e-3)
    assert b["1"]["model"] == pytest.approx(0.065, abs=1e-3) and b["10000"]["model"] == pytest.approx(0.0765, abs=1e-3)
    assert b["10000"]["measurement"] == pytest.approx(0.0042, abs=1e-4) and b["10000"]["smoothing"] < 1e-4
    assert a["n_cross"] == 31
    assert a["s_hat_too_small_at_10000"] == pytest.approx(18.2, abs=0.2), "S_hat does not contain the model-parameter error"


def test_a3_two_band_camera(res):
    t = res["a3"]["two_band"]["dF_per_unit"]
    assert t["slope"] == pytest.approx(799.4, rel=2e-3)
    assert t["shift"] == pytest.approx(41.2, abs=0.2) and t["height"] == pytest.approx(-0.0100, abs=2e-4) and t["sun angle"] == pytest.approx(-0.596, abs=5e-3)
    u = res["a3"]["two_band"]["dF_at_u"]
    assert u["slope"] == pytest.approx(0.160, abs=1e-3) and u["shift"] == pytest.approx(0.206, abs=2e-3)
    assert abs(t["shift"]) > 8 * abs(res["a3"]["model"]["dF_per_unit"]["shift"]), "eight channels are ten times less sensitive to a shift"


# ------------------------------------------------------------------------------------------ A4
def test_a4_case_1_all_three_agree(res):
    c = res["a4"]["case1"]
    oe, h, ex = c["oe"], c["hmc"], c["exact"]
    assert c["n_iter"] <= 10
    assert oe["F"] == pytest.approx(ex["F"], abs=1e-4) and oe["sd_F"] == pytest.approx(ex["sd_F"], abs=1e-4)
    assert oe["sd_delta"] == pytest.approx(0.0046, abs=2e-4) and abs(oe["F"] - c["F_true"]) < 4 * oe["sd_F"]
    assert abs(ex["skew_F"]) < 0.02
    assert h["rhat_max"] < 1.02 and h["ess_min"] > 2000 and 0.6 < h["accept"] < 0.99
    assert h["F"] == pytest.approx(ex["F"], abs=0.008) and h["sd_F"] == pytest.approx(ex["sd_F"], rel=0.02) and abs(h["skew_F"]) < 0.15
    assert h["q025"] == pytest.approx(ex["q025"], abs=0.04) and h["q975"] == pytest.approx(ex["q975"], abs=0.04)


def test_a4_case_2_the_gaussian_fails(res):
    c = res["a4"]["case2"]
    oe, h, ex = c["oe"], c["hmc"], c["exact"]
    assert res["a4"]["c_min"] == pytest.approx(760.391, abs=0.002)
    assert abs(oe["delta"]) < 1e-3 and oe["sd_delta"] == pytest.approx(0.030, rel=0.01), "Gauss-Newton returns the prior for the shift"
    assert oe["sd_F"] == pytest.approx(0.0622, rel=0.01)
    assert ex["sd_F"] > 1.8 * oe["sd_F"] and ex["sd_F"] == pytest.approx(0.132, abs=0.006)
    assert ex["skew_F"] == pytest.approx(-1.86, abs=0.1)
    assert oe["F"] - ex["F"] == pytest.approx(0.083, abs=0.01), "the posterior mean lies below the MAP by c sigma^2"
    assert oe["F"] - ex["q025"] == pytest.approx(0.43, abs=0.03)
    assert h["rhat_max"] < 1.02 and h["ess_min"] > 1000 and h["ess_tail_min"] > 500 and h["accept"] > 0.9
    assert h["F"] == pytest.approx(ex["F"], abs=0.015) and h["sd_F"] == pytest.approx(ex["sd_F"], rel=0.08)
    assert h["q025"] == pytest.approx(ex["q025"], abs=0.03) and h["q975"] == pytest.approx(ex["q975"], abs=0.01)
    assert -2.8 < h["skew_F"] < -1.1, "a third moment from a few thousand effective draws is noisy; its sign and size are not"


def test_a4_coverage(res):
    c = res["a4"]["coverage"]
    assert c["n_rep"] == 400
    assert c["exact"] == pytest.approx(0.95, abs=0.035), "binomial standard error 0.011"
    assert c["oe"] == pytest.approx(0.775, abs=0.065), "binomial standard error 0.021"
    assert c["oe"] < c["exact"] - 0.08 and c["z_sd"] > 1.5 and c["z_mean"] > 0.6


# ------------------------------------------------------------------------------------------ A5
def test_a5_spatial_prior(res):
    a = res["a5"]
    sw = a["sweep"]
    ells = ("2", "5", "10", "15", "25", "40")
    assert [sw[k]["dofs"] for k in ells] == pytest.approx([66.54, 32.40, 18.44, 13.29, 8.89, 6.28], abs=0.02)
    meas = [sw[k]["measurement"] for k in ells]
    assert all(x > y for x, y in zip(meas, meas[1:])), "a longer correlation length averages more noise away"
    assert sw["10"]["smoothing"] < sw["15"]["smoothing"] < sw["25"]["smoothing"] < sw["40"]["smoothing"]
    assert [sw[k]["peak_bias"] for k in ("15", "25", "40")] == pytest.approx([-0.079, -0.229, -0.416], abs=2e-3)
    assert sw["15"]["measurement"] == pytest.approx(0.0625, abs=1e-3) and sw["15"]["smoothing"] == pytest.approx(0.0208, abs=1e-3)
    assert a["ell_best"] == 15.0
    best = sw["15"]["log_evidence"]
    assert [best - sw[k]["log_evidence"] for k in ("2", "25", "40")] == pytest.approx([20.9, 6.7, 28.9], abs=0.2)
    assert best - sw["10"]["log_evidence"] > 1
    assert sw["15"]["rmse"] < 0.35 * a["rmse_raw"] and a["rmse_raw"] == pytest.approx(0.26, abs=0.04)
    assert sw["15"]["rmse"] == pytest.approx(sw["15"]["total"], rel=0.25)
    assert a["pixels_per_dof"] == pytest.approx(16.1, abs=0.1) and abs(a["kernel_fwhm"] - 19) <= 1
    assert a["row_sum"] == pytest.approx(1.0, abs=2e-3) and a["common_out_mean"] == pytest.approx(0.100, abs=1e-3)
    assert 0.7 < a["z_sd"] < 1.4


def test_a5_grid_refinement(res):
    r = res["a5"]["refine"]
    assert r["Gaussian process"]["fine"] == pytest.approx(r["Gaussian process"]["coarse"], abs=0.02), "a prior on the function"
    assert r["white per pixel"]["coarse"] == pytest.approx(140.6, abs=0.05) and r["white per pixel"]["fine"] == pytest.approx(297.4, abs=0.05)


# ------------------------------------------------------------------------------------------ B
def test_b_own_frames(res):
    own = res["own"]
    assert "standin" in own and "has_flight" in own
    if not own["has_flight"]:
        pytest.skip("no flight with frames of both cameras in the manifest")
    scale = max(1.0, abs(own["F_mean"]), own["sd_F_pixel"])
    assert own["dofs_per_pixel"] == pytest.approx(2.0, abs=1e-6) and own["fld_difference"] < 1e-8 * scale, "the retrieval is the FLD"
    assert own["sd_F_pixel"] > 0 and own["sd_r_pixel"] > 0 and -1 <= own["corr_rF"] < 0
    m, sp = own["model"], own["spatial"]
    assert m["sd_model"] == pytest.approx(sqrt(sum(v**2 for v in m["contributions"].values())), rel=1e-9)
    assert m["n_pixels_equal"] == pytest.approx((own["sd_F_pixel"] / m["sd_model"]) ** 2, rel=1e-9)
    assert 0 < sp["dofs"] < sp["n_pixels"] and sp["noise_reduction"] >= 1.0
    if own["standin"]:
        assert own["calibrated"] and own["irradiance_from_manifest"] and own["n_frames"] == 6 and own["d"] == pytest.approx(0.40)
        assert own["sd_F_pixel"] == pytest.approx(0.264, rel=0.03) and own["corr_rF"] == pytest.approx(-0.90, abs=0.01)
        assert own["rmse_pixel"] == pytest.approx(own["sd_F_pixel"], rel=0.08), "1280 pixels"
        assert abs(own["bias_pixel"]) < 0.03
        assert m["dlnd_dshift"] == pytest.approx(0.369, abs=0.003) and m["kappa_r"] == pytest.approx(8.0e-5, rel=0.02) and m["kappa_F"] == pytest.approx(3.98e-4, rel=0.02)
        assert [m["contributions"][k] for k in ("ln_d", "shift_nm", "height_m")] == pytest.approx([0.102, 0.076, 0.046], abs=2e-3)
        assert m["sd_model"] == pytest.approx(0.135, abs=2e-3) and m["n_pixels_equal"] == pytest.approx(3.8, abs=0.3)
        assert m["sd_model"] / m["sd_patch_noise"] == pytest.approx(18, abs=1.5)
        assert sp["ell"] == 12.0 and not own["evidence_at_grid_edge"]
        assert sp["sd_a"] == pytest.approx(own["sd_F_pixel"], rel=1e-6)
        assert sp["dofs"] == pytest.approx(16.7, abs=0.5) and sp["pixels_per_dof"] == pytest.approx(77, abs=3)
        assert sp["noise_reduction"] == pytest.approx(10.1, abs=0.5)
        assert sp["rmse"] < 0.2 * own["rmse_pixel"] and sp["z_sd"] == pytest.approx(0.96, abs=0.05)
        assert sp["peak_smoothing"] == pytest.approx(-0.023, abs=0.004) and abs(sp["peak_smoothing"]) < 1.5 * sp["peak_sd"]
        assert sp["pattern_in"] == pytest.approx(0.103, abs=2e-3)
        assert sp["pattern_out"] == pytest.approx(sp["pattern_in"], rel=0.01), "a smooth common pattern passes through the averaging kernel"
        assert sp["row_sum_centre"] == pytest.approx(1.0, abs=1e-3)
