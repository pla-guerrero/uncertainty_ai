"""Checkpoints for Lab 3.2. They mark the numbers in results.json.

Tolerances allow for Monte Carlo noise and for small differences between machines in the trained networks.
"""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
BETA = np.array([1.0, -0.4]) / 0.6


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_attenuation(res):
    a = res["a1"]
    assert a["corr_xi"] == pytest.approx(0.9983, abs=1e-4) and a["eig_ratio"] == pytest.approx(2435, rel=1e-3)
    assert a["beta_limit"] == pytest.approx([0.9709, -0.3872], abs=2e-4)
    assert a["beta_ols"] == pytest.approx(a["beta_limit"], abs=0.01), "least squares on noisy inputs converges to Lambda beta"
    assert a["beta_corrected"] == pytest.approx(BETA, rel=0.02), "the moment correction recovers the FLD coefficients"
    assert a["response_F"] == pytest.approx(0.584, abs=0.006) and a["response_r"] == pytest.approx(0.43, abs=0.08)
    assert a["sigma_F"] == pytest.approx(0.7326, abs=1e-4) and a["lam_scalar"] == pytest.approx(0.5829, abs=1e-4)


def test_a1_predictor_against_retrieval(res):
    a = res["a1"]
    for n, row in a["rmse"].items():
        assert row["fit"] == pytest.approx(row["fit_formula"], abs=0.004) and row["fld"] == pytest.approx(row["fld_formula"], abs=0.004)
    assert a["rmse"]["1"]["fit"] < a["rmse"]["1"]["fld"] and a["rmse"]["2"]["fit"] < a["rmse"]["2"]["fld"]
    assert a["rmse"]["3"]["fit"] > a["rmse"]["3"]["fld"], "from three pixels on the exact retrieval is better"
    assert a["n_cross"] == pytest.approx(2.72, abs=0.005) and a["rmse_floor"] == pytest.approx(0.3614, abs=2e-4)
    assert a["rmse"]["100"]["fit"] > a["rmse_floor"]


def test_a2_clean_network(res):
    a = res["a2"]
    assert a["rmse_clean_on_clean"] < 0.02
    assert a["J_clean"] == pytest.approx(BETA, rel=0.03), "the network trained on simulations has learned the FLD's sensitivities"
    assert a["batch_matches"] is True
    assert a["euler_clean"] == pytest.approx(1.5, abs=0.08)
    assert abs(a["J_dot_g"]) < 0.2 and a["J_dot_one"] == pytest.approx(1.0, abs=0.03)
    assert a["rmse_single"]["net_clean"] == pytest.approx(a["rmse_single"]["fld"], abs=0.01)
    assert a["rmse_single"]["fld"] == pytest.approx(0.7326, abs=0.006)


def test_a2_noisy_network(res):
    a = res["a2"]
    assert a["rmse_single"]["ols_noisy"] == pytest.approx(0.559, abs=0.005)
    assert a["rmse_single"]["net_noisy"] < a["rmse_single"]["ols_noisy"] < a["rmse_single"]["fld"]
    assert a["rmse_single"]["net_noisy"] == pytest.approx(0.547, abs=0.008)
    assert a["rms_noisy_vs_ideal"] < 0.08
    for row in a["noisy"].values():
        assert row["response_F"] == pytest.approx(row["slope_theory"], abs=0.07), "slope = posterior variance / noise variance"
        assert row["f"] == pytest.approx(row["mean_theory"], abs=0.05)
    assert a["noisy"]["1.5"]["slope_theory"] == pytest.approx(0.791, abs=0.001) and a["noisy"]["0.0"]["slope_theory"] == pytest.approx(0.363, abs=0.001)
    assert a["noisy"]["1.5"]["response_F"] > a["noisy"]["0.0"]["response_F"] + 0.2
    g = a["J_dot_g_by_r"]
    assert np.max(np.abs(g["net_clean"])) < 0.3
    assert np.max(np.abs(g["net_noisy"])) > 3 * np.max(np.abs(g["net_clean"])), "the fit to noisy pixels has not learned to be blind to reflectance"


def test_a3_budget_through_the_network(res):
    a = res["a3"]
    assert a["corr_all"] == pytest.approx(0.9362, abs=1e-4) and a["corr_cal"] == pytest.approx(0.9944, abs=1e-4)
    exact = {"noise": 0.7326, "band-specific calibration": 0.2198, "common calibration": 0.0300, "calibration": 0.2218, "all": 0.7655}
    for label, row in a["rows"].items():
        assert row["analytic"] == pytest.approx(exact[label], abs=1e-4)
        assert row["jacobian"] == pytest.approx(row["analytic"], rel=0.05)
        assert row["sampling"] == pytest.approx(row["jacobian"], rel=0.03), "in range the network is linear over the input spread"
    assert a["rows"]["noise"]["diagonal"] == pytest.approx(a["rows"]["noise"]["jacobian"], rel=1e-9)
    assert a["rows"]["calibration"]["diagonal"] == pytest.approx(2.94, rel=0.04)
    assert a["overstatement_cal"] == pytest.approx(13.2, abs=0.7), "dropping the between-band covariance overstates u(F) thirteen-fold"


def test_a3_field_mean(res):
    f = res["a3"]["field"]
    assert f["fast"] == pytest.approx(f["full"], rel=1e-8), "the effect-by-effect formula equals the matrix"
    assert f["sampling"] == pytest.approx(f["full"], rel=0.04)
    assert f["full"] == pytest.approx(0.234, abs=0.015)
    assert f["components"]["band-specific calibration"] > 2.5 * f["components"]["noise"] > 2.5 * f["components"]["common calibration"]
    assert f["understatement"] == pytest.approx(3.05, abs=0.3), "treating pixels as independent understates the field mean's uncertainty"


def test_a4_curvature(res):
    c = res["a4"]["curvature"]
    assert c["0.2"]["ratio"] < 0.97 and c["1.5"]["ratio"] > 1.10, "first order is too low near the bound and too high at the centre"
    assert c["0.2"]["ratio"] == pytest.approx(0.92, abs=0.05) and c["1.5"]["ratio"] == pytest.approx(1.19, abs=0.06)
    assert c["0.2"]["mean_shift"] == pytest.approx(0.08, abs=0.02)
    assert c["0.2"]["bias_second_order"] == pytest.approx(c["0.2"]["mean_shift"], rel=0.35)
    assert abs(c["1.5"]["mean_shift"]) < 0.03


def test_a4_extrapolation(res):
    e = res["a4"]["extrapolation"]
    assert e["0.4"]["jacobian"] == pytest.approx(e["0.4"]["analytic"], rel=0.03)
    for row in e.values():
        assert row["sampling"] == pytest.approx(row["jacobian"], rel=0.06), "Jacobian and sampling agree, inside the range and outside"
    assert e["0.4"]["spread_outputs"] < 0.02 and e["0.4"]["spread_J_in"] < 0.05
    assert e["1.0"]["spread_outputs"] > 5 * e["0.4"]["spread_outputs"] and e["1.0"]["spread_outputs"] > 0.1
    assert e["1.0"]["spread_J_in"] > 5 * e["0.4"]["spread_J_in"], "outside the range the seed decides the function"
    assert min(e["1.0"]["J_in_seeds"]) < 1.45, "the learned sensitivity decays far from the training data"


def test_a4_noise_the_network_was_trained_on(res):
    s = res["a4"]["same_noise"]
    assert s["coverage_gaussian_theory"] == pytest.approx(0.8654, abs=5e-4)
    assert s["coverage_jj"] == pytest.approx(0.85, abs=0.03) and s["coverage_jj"] < 0.90, "J S J^T understates the error of a shrunk estimate"
    assert s["coverage_jb"] == pytest.approx(0.955, abs=0.015), "J S beta is the posterior variance"
    assert s["coverage_fld"] == pytest.approx(0.95, abs=0.006)
    assert s["rms_u_jb"] == pytest.approx(s["rmse"], rel=0.03) and s["rms_u_jj"] < 0.85 * s["rmse"]
    assert s["rmse"] < 0.80 * 0.7326


def test_a5_label_noise_detection(res):
    a = res["a5"]
    assert a["noise_rate"] == pytest.approx(0.155, abs=0.025)
    assert a["noise_rate_estimated"] == pytest.approx(a["noise_rate"], abs=0.06)
    assert np.array(a["T_empirical"]) == pytest.approx(np.array(a["T_true"]), abs=0.05)
    assert np.array(a["T_hat"]) == pytest.approx(np.array(a["T_true"]), abs=0.10)
    assert np.array(a["confident_joint"]).sum() <= 3000
    cl, oracle = a["confident_learning"], a["oracle"]
    assert cl["precision"] > 0.65 and cl["recall"] > 0.65 and cl["f1"] > 0.70
    assert cl["precision"] > a["argmax_disagreement"]["precision"], "thresholds per class make the flags more precise than plain disagreement"
    assert oracle["f1"] == pytest.approx(0.85, abs=0.05) and oracle["f1"] > cl["f1"] - 0.02, "class overlap limits every detector"
    assert oracle["precision"] < 0.95 and oracle["recall"] < 0.95
    assert 0.88 < a["auroc_self_confidence"] < a["auroc_oracle"] < 1.0


def test_a5_cost_of_label_noise(res):
    acc = res["a5"]["accuracy"]
    assert acc["true"]["against_true"] == pytest.approx(res["a5"]["bayes_accuracy"], abs=0.01)
    assert acc["noisy"]["against_true"] < acc["true"]["against_true"] - 0.005, "asymmetric noise moves the boundary"
    assert acc["flagged removed"]["against_true"] > acc["noisy"]["against_true"], "removing the flagged examples recovers accuracy"
    noisy_scores = [v["against_noisy"] for v in acc.values()]
    assert max(noisy_scores) < 0.82 and max(noisy_scores) - min(noisy_scores) < 0.012, "noisy test labels hide the difference"
    assert res["a5"]["bayes_accuracy"] == pytest.approx(0.912, abs=0.008)


def test_a6_missing_input(res):
    a = res["a6"]
    assert a["cond_mean"] == pytest.approx(70.6735, abs=1e-3) and a["cond_sd"] == pytest.approx(0.5192, abs=1e-4)
    assert a["mean_imputation_fld"] == pytest.approx(-11.90, abs=0.005)
    assert abs(a["mean_imputation_net"] - 2.5) > 2.0
    assert a["conditional"] == pytest.approx(1.53, abs=0.05)
    assert a["u_conditional"] == pytest.approx(0.865, abs=0.03) and a["u_conditional"] == pytest.approx(a["prior_sd_F"], rel=0.04)
    assert a["multiple_sd"] == pytest.approx(a["u_conditional"], rel=0.04) and a["multiple_mean"] == pytest.approx(a["conditional"], abs=0.03)


def test_b_own_budget(res):
    own = res["own"]
    if not own["complete"]:
        pytest.skip("Part B needs a calibration of cameras 'in' and 'out' and a flight")
    S = np.array(own["covariance"])
    assert S == pytest.approx(S.T) and np.all(np.linalg.eigvalsh(S) > 0)
    assert 0 < own["corr_all"] <= own["corr_cal"] <= 1
    assert own["u_noise_in"] > 0 and own["u_noise_out"] > 0 and own["u_band"] >= 0.15 - 1e-12 and own["u_common"] > 0
    b = own["budget"]
    assert b["noise"]["diagonal"] == pytest.approx(b["noise"]["full"], rel=1e-9)
    assert b["common calibration"]["full"] < b["common calibration"]["diagonal"]
    assert 0 <= own["frac_in_range"] <= 1 and own["u_field_mean"] > 0
    assert own["u_field_if_independent"] <= own["u_field_mean"] * 1.0001
    if own["standin"]:
        assert own["n_levels"] == 3 and own["n_frames"] == 6 and own["band_assumed"] and not own["common_assumed"]
        assert own["u_d_emp"] < 0.02, "the stand-in's spectrometer error is one common factor"
        assert own["u_noise_in"] == pytest.approx(0.21, abs=0.02) and own["u_noise_out"] == pytest.approx(0.137, abs=0.015)
        assert own["corr_cal"] == pytest.approx(0.9944, abs=1e-4) and own["corr_all"] == pytest.approx(0.987, abs=0.003)
        assert b["calibration"]["full"] == pytest.approx(0.221, abs=0.005) and b["calibration"]["diagonal"] > 12 * b["calibration"]["full"]
        assert own["frac_in_range"] > 0.99 and own["net_vs_fld_rms"] < 0.03
        assert own["u_field_mean"] == pytest.approx(0.218, abs=0.012)
        assert own["u_field_components"]["band-specific calibration"] > 5 * own["u_field_components"]["common calibration"]
        assert own["u_field_if_independent"] < own["u_field_mean"] / 20
        assert own["z_sd"] == pytest.approx(1.0, abs=0.08), "the measured noise explains the per-pixel scatter about the truth"
        assert own["rmse_truth"] == pytest.approx(0.255, abs=0.03) and abs(own["bias_truth"]) < own["u_field_mean"]
