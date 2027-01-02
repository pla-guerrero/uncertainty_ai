"""Checkpoints for Lab 2.5. They mark the numbers in results.json.

A1 to A3 draw no random numbers in the learner's code, so they are checked tightly against an independent
recomputation. From A4 on the learner's own draws enter (and shift the stream for everything after), so the
tolerances there are those of the Monte Carlo noise, measured by running the solved lab under other seeds.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
DT, QC, S_LOOK, REQ, RATE = 1.0 / 6.0, 4e-4, 0.05, 0.147, 0.09
K_STEPS, LOOKS = 121, np.arange(0, 121, 30)
N_PF = 2000


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def flight_covariances(qc=QC):
    """Predicted, filtered and smoothed covariances of the teaching flight, recomputed here."""
    F = np.array([[1.0, DT], [0.0, 1.0]])
    Q = qc * np.array([[DT**3 / 3, DT**2 / 2], [DT**2 / 2, DT]])
    H = np.array([[1.0, 0.0]])
    P, Pp, Pf = np.diag([1.0, 0.05**2]), [], []
    for k in range(K_STEPS):
        if k > 0:
            P = F @ P @ F.T + Q
        Pp.append(P)
        if k in LOOKS:
            gain = P @ H.T / (H @ P @ H.T + S_LOOK**2)
            P = P - gain @ H @ P
        Pf.append(P)
    Pp, Pf = np.array(Pp), np.array(Pf)
    Ps = Pf.copy()
    for k in range(K_STEPS - 2, -1, -1):
        G = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return Pp, Pf, Ps


def ess_fraction(P, s=S_LOOK):
    return s * sqrt(2 * P + s**2) / (P + s**2)


def test_a1_checkpoint_1_recursive_regression_is_batch_regression(res):
    a = res["a1"]
    assert a["diff_mean"] < 1e-10 and a["diff_cov"] < 1e-12, "the Kalman filter with F = I, Q = 0 is the batch posterior"
    t = 2.0 * np.arange(11)
    X = np.column_stack([np.ones(11), t])
    sd_slope = [sqrt(np.linalg.inv(np.diag([1.0, 1 / 0.2**2]) + X[:n].T @ X[:n] / S_LOOK**2)[1, 1]) for n in (2, 5, 11)]
    assert a["sd_slope_after"] == pytest.approx(sd_slope, rel=1e-6)
    assert a["sd_slope_after"] == pytest.approx([0.0348, 0.0079, 0.00238], rel=5e-3)
    assert a["sd_slope_batch"] == pytest.approx(a["sd_slope_after"][2], rel=1e-9)
    assert abs(a["slope"] - RATE) < 4 * a["sd_slope_batch"]
    assert a["sd_level_end"] == pytest.approx(0.0282, abs=0.0001)


def test_a2_the_sawtooth(res):
    a = res["a2"]
    Pp, Pf, _ = flight_covariances()
    sd = np.sqrt(Pf[:, 0, 0])
    assert a["sd_after_look"] == pytest.approx(sd[90], rel=1e-6) and a["sd_after_look"] == pytest.approx(0.0487, abs=0.0001)
    assert a["sd_before_look"] == pytest.approx(sd[119], rel=1e-6) and a["sd_before_look"] == pytest.approx(0.206, abs=0.0005)
    assert a["frac_over_req"] == pytest.approx(np.mean(sd[30:] > REQ), abs=1e-9) and a["frac_over_req"] == pytest.approx(0.30, abs=0.005)
    assert a["minutes_within_req"] == pytest.approx(3.33, abs=0.01), "a look is good for 20 steps of 10 s"
    assert a["sd_rate_end"] == pytest.approx(sqrt(Pf[-1, 1, 1]), rel=1e-6) and a["sd_rate_end"] == pytest.approx(0.0293, abs=0.0001)


def test_a2_right_and_wrong_process_noise(res):
    a = res["a2"]
    right, zero, big = a["right"], a["q_zero"], a["q_times_100"]
    assert right["coverage"] == pytest.approx(0.95, abs=0.015)
    assert right["nis"] == pytest.approx(1.0, abs=0.08), "the innovations confirm the stated uncertainty"
    assert right["rmse_before_look"] == pytest.approx(right["sd_before_look"], rel=0.08)
    assert a["hold_rmse_before_look"] == pytest.approx(0.63, abs=0.06) and a["hold_rmse_before_look"] > 2.5 * right["rmse_before_look"]
    # Q = 0: overconfident
    assert zero["sd_before_look"] == pytest.approx(sqrt(flight_covariances(0.0)[1][119, 0, 0]), rel=1e-6)
    assert zero["sd_before_look"] == pytest.approx(0.060, abs=0.0005)
    assert zero["rmse_before_look"] == pytest.approx(0.32, abs=0.02) and zero["rmse_before_look"] > 4 * zero["sd_before_look"]
    assert zero["coverage"] == pytest.approx(0.70, abs=0.025)
    assert zero["nis"] == pytest.approx(7.6, abs=1.0), "the warning that needs no truth"
    # 100 Q: safe and wasteful
    assert big["sd_before_look"] == pytest.approx(sqrt(flight_covariances(100 * QC)[1][119, 0, 0]), rel=1e-6)
    assert big["sd_before_look"] == pytest.approx(1.695, abs=0.002) and 7.5 < big["sd_before_look"] / right["sd_before_look"] < 9
    assert big["coverage"] > 0.99 and big["nis"] < 0.05
    assert 1.0 < big["rmse_before_look"] / right["rmse_before_look"] < 1.12, "the error itself is only slightly larger"


def test_a2_likelihood_of_the_process_noise(res):
    a = res["a2"]
    assert a["qc_hat_pooled"] == pytest.approx(QC, rel=1e-6), "a thousand flights find the process noise"
    assert a["frac_flights_within_factor_3"] == pytest.approx(0.50, abs=0.06), "one flight does not"
    assert 0.7 < a["ll_drop_tenth_one_flight"] < 1.8 and 1.7 < a["ll_drop_tenfold_one_flight"] < 2.5


def test_a3_smoother(res):
    a = res["a3"]
    _, Pf, Ps = flight_covariances()
    sd_s = np.sqrt(Ps[:, 0, 0])
    assert a["diff_mean"] < 1e-9 and a["diff_cov"] < 1e-9, "the smoother is the posterior of the whole path"
    assert a["sd_max_in_gaps"] == pytest.approx(sd_s[:120].max(), rel=1e-6) and a["sd_max_in_gaps"] == pytest.approx(0.0478, abs=0.0001)
    assert a["sd_at_look"] == pytest.approx(sd_s[60], rel=1e-6) and a["sd_at_look"] == pytest.approx(0.0421, abs=0.0001)
    assert a["sd_end"] == pytest.approx(a["sd_filter_end"], rel=1e-9), "at the last step the smoother is the filter"
    assert a["sd_end"] == pytest.approx(0.0487, abs=0.0001) and a["frac_over_req"] == 0.0
    assert a["coverage"] == pytest.approx(0.95, abs=0.015)
    mid = LOOKS[:-1] + 15
    assert a["rmse_mid_filter"] == pytest.approx(sqrt(np.mean(Pf[mid, 0, 0])), rel=0.05)
    assert a["rmse_mid_smoother"] == pytest.approx(sqrt(np.mean(Ps[mid, 0, 0])), rel=0.05)
    assert a["rmse_mid_filter"] == pytest.approx(0.120, abs=0.006) and a["rmse_mid_smoother"] == pytest.approx(0.046, abs=0.003)
    assert a["sd_rate_mid_filter"] == pytest.approx(sqrt(Pf[75, 1, 1]), rel=1e-6) and a["sd_rate_mid_filter"] == pytest.approx(0.0432, abs=0.0001)
    assert a["sd_rate_mid_smoother"] == pytest.approx(sqrt(Ps[75, 1, 1]), rel=1e-6) and a["sd_rate_mid_smoother"] == pytest.approx(0.0178, abs=0.0001)


def test_a3_dark_level(res):
    a = res["a3"]
    first = 1 / (1 / 25.0 + 1 / 0.06**2)                   # variance after the measurement before take-off
    assert a["sd_dark_filter"] == pytest.approx(sqrt(first + 0.2 * 10), rel=1e-6)
    assert a["sd_dark_filter"] == pytest.approx(1.41, abs=0.01) and a["sd_dark_smoother"] == pytest.approx(1.00, abs=0.01)
    assert a["sd_dark_filter"] / a["sd_dark_smoother"] == pytest.approx(sqrt(2), rel=2e-3), "pinned at both ends: half the variance"


def test_a4_weights_degenerate(res):
    a = res["a4"]
    Pp = flight_covariances()[0]
    assert a["ess_frac_best_first"] == pytest.approx(ess_fraction(1.0), rel=1e-6) and a["ess_frac_best_first"] == pytest.approx(0.0706, abs=0.0001)
    assert a["ess_frac_best_later"] == pytest.approx(ess_fraction(Pp[120, 0, 0]), rel=1e-6) and a["ess_frac_best_later"] == pytest.approx(0.318, abs=0.0005)
    theory, sis, resampled = np.array(a["ess_theory"]), np.array(a["ess_no_resampling"]), np.array(a["ess_resampling"])
    assert len(theory) == len(sis) == len(resampled) == 5
    assert theory[0] <= N_PF * a["ess_frac_best_first"] + 1e-9 and np.all(theory[1:] <= N_PF * a["ess_frac_best_later"] + 1e-9)
    assert sis[0] == pytest.approx(theory[0], rel=0.25), "the first look costs what the formula says"
    assert sis[1] < sis[0] and sis[-1] < 10, "without resampling one particle ends with nearly all the weight"
    assert resampled[1:] == pytest.approx(theory[1:], rel=0.4), "with resampling each look costs one factor, not a product"
    assert resampled[1:].min() > 5 * sis[-1]
    assert N_PF / theory[4] == pytest.approx(8.6, abs=0.1), "the fifth look of this flight falls far from its prediction"
    assert 10 <= a["n_ancestors"] <= 200, "resampling moves the degeneracy to the ancestry"
    assert a["err_sis_end"] >= 0


def test_a4_convergence_and_the_ensemble_filter(res):
    a = res["a4"]
    e = a["err_by_n"]
    assert e["100"] < 0.45 and e["1000"] < 0.12 and e["10000"] < 0.06
    assert e["100"] > 3 * e["10000"], "the error falls roughly like 1 / sqrt(N)"
    assert a["err_pf_30"] > 0.8 and 0.1 < a["err_enkf_30"] < 0.35
    assert a["err_pf_30"] > 3 * a["err_enkf_30"], "thirty members track the depth, thirty particles do not"
    assert a["enkf_var_ratio_30"] == pytest.approx(1.0, abs=0.08)
    assert a["enkf_var_ratio_sd_30"] == pytest.approx(sqrt(2 / 29), abs=0.07), "a sample variance from thirty members"
    assert a["enkf_var_ratio_sd_30"] / sqrt(200) == pytest.approx(0.02, abs=0.005), "the mean of 200 runs cannot resolve a deficit of a few percent"


def test_a5_spoiled_looks(res):
    a = res["a5"]
    plain, inflated, gated, particle = a["plain"], a["inflated"], a["gated"], a["particle"]
    assert a["sd_inflated_look"] == pytest.approx(sqrt(0.8 * 0.05**2 + 0.2 * 2.0**2), rel=1e-6)
    assert a["gate_halfwidth"] == pytest.approx(3 * sqrt(flight_covariances()[0][120, 0, 0] + S_LOOK**2), rel=1e-6)
    assert a["gate_halfwidth"] == pytest.approx(0.66, abs=0.005) and a["frac_spoiled_passing_gate"] == pytest.approx(0.257, abs=0.002)
    assert plain["sd_after_look"] == pytest.approx(0.0488, abs=0.0005) and plain["rmse_after_look"] > 10 * plain["sd_after_look"]
    assert plain["coverage"] == pytest.approx(0.68, abs=0.04), "a spoiled look is believed in full"
    assert inflated["sd_after_look"] == pytest.approx(0.594, abs=0.003) and inflated["rmse_after_look"] == pytest.approx(0.60, abs=0.10)
    assert inflated["coverage"] == pytest.approx(0.94, abs=0.03)
    assert particle["rmse_after_look"] < 0.85 * inflated["rmse_after_look"], "the mixture likelihood has the smallest error"
    assert particle["coverage"] == pytest.approx(0.945, abs=0.025) and 0.18 < particle["sd_after_look"] < 0.30
    assert gated["rmse_after_look"] > 0.95 * inflated["rmse_after_look"], "the gate does no better than the right variance"
    assert gated["coverage"] == pytest.approx(0.79, abs=0.05) and gated["coverage"] < inflated["coverage"] - 0.08
    assert 20 <= a["n_first_bad"] <= 62
    assert a["gated_rejections_first_bad"] == pytest.approx(2.0, abs=0.6) and a["gated_rejections_first_good"] == pytest.approx(0.7, abs=0.2)
    assert a["gated_rmse_end_first_bad"] > 1.2 * a["gated_rmse_end_first_good"], "a gate cannot revise an earlier yes"
    assert a["gated_rmse_end_first_bad"] > 1.5 * a["particle_rmse_end_first_bad"]


def test_a6_library_agrees_with_scratch(res):
    a = res["a6"]
    if a["library"] == "none":
        pytest.skip("dynamax is not installed: the library part was skipped")
    assert a["library"] == "dynamax"
    for key in ("diff_filter_mean", "diff_filter_cov", "diff_smoother_mean", "diff_smoother_cov"):
        assert a[key] < 1e-5, key
    assert a["ll_library"] == pytest.approx(a["ll_scratch"], abs=1e-5), "after the correction for the steps without a look"


def test_a6_raw_signals(res):
    raw = res["a6"]["raw"]
    warm, cold = raw["informative"], raw["cold"]
    assert warm["second_order_term"] == pytest.approx(0.01) and cold["second_order_term"] == pytest.approx(0.30)
    assert warm["noise"] == pytest.approx(0.05 / sqrt(2), rel=1e-6)
    assert warm["second_order_term"] < warm["noise"] < cold["second_order_term"]
    assert warm["iterated"]["sd"] == pytest.approx(0.0507, abs=0.0005) and cold["iterated"]["sd"] == pytest.approx(0.0716, abs=0.001)
    assert abs(warm["iterated"]["z"]) < 4 and abs(cold["iterated"]["z"]) < 4, "the iterated update is honest in both cases"
    if "ekf" not in cold:
        pytest.skip("dynamax is not installed: extended and unscented filter were skipped")
    for row in (warm, cold):
        assert row["ekf"]["sd"] == pytest.approx(0.0499, abs=0.0005), "the tangent at the prior mean states the same precision in both cases"
        assert row["ukf"]["err"] == pytest.approx(row["ekf"]["err"], abs=1e-6) and row["ukf"]["sd"] == pytest.approx(row["ekf"]["sd"], abs=1e-6)
        assert abs(row["z_last_ekf"]) < 4 and abs(row["z_last_ukf"]) < 4, "after the first look the illumination is known"
    assert warm["ekf"]["minus_iterated"] == pytest.approx(-0.01, abs=0.005), "second-order term below the noise: the tangent is adequate"
    assert cold["ekf"]["minus_iterated"] == pytest.approx(-0.30, abs=0.10)
    assert cold["ekf"]["err"] == pytest.approx(-0.30, abs=0.18) and cold["ekf"]["z"] < -2.5, "wrong by several of its own standard deviations"
    assert cold["iterated"]["sd"] > 1.35 * cold["ekf"]["sd"]


def test_b_own_reference_series(res):
    own = res["own"]
    assert isinstance(own["standin"], bool) and isinstance(own["has_series"], bool)
    if own["standin"]:
        assert own["has_series"], "the stand-in has a reference series"
    if not own["has_series"]:
        pytest.skip("no usable reference series in the manifest")
    assert own["n_looks"] >= 6 and own["u_look"] > 0 and own["minutes"] > 0
    assert 0 < own["qc_hat"] <= own["qc_upper"] and own["sd_rate_end"] > 0
    assert own["n_kept"] >= 2 and own["n_hidden"] >= 1
    assert own["z_rms_filter"] > 0 and own["z_rms_smoother"] > 0
    assert own["sd_max_smoother"] <= own["sd_max_filter"] + 1e-12
    assert own["err_max_filter"] >= own["err_rms_filter"] > 0 and own["err_max_smoother"] >= own["err_rms_smoother"] > 0
    if own["standin"]:
        assert own["n_looks"] == 11 and own["minutes"] == pytest.approx(20.0) and own["u_look"] == pytest.approx(0.020, abs=0.002)
        assert own["qc_upper"] == pytest.approx(10**-4.25, rel=1e-6) and own["qc_upper"] < QC / 5, "the stand-in drifts more smoothly than Part A assumes"
        assert not own["qc_hat_at_grid_edge"] and own["ll_gain_over_smallest"] < 0.5, "only the upper limit means anything"
        assert own["ll_drop_at_part_a"] == pytest.approx(4.95, abs=0.3)
        assert own["rate_end"] == pytest.approx(RATE, abs=2 * own["sd_rate_end"]) and own["sd_rate_end"] == pytest.approx(0.0105, abs=0.001)
        assert own["nis_mean"] == pytest.approx(0.43, abs=0.05)
        assert own["n_kept"] == 4 and own["n_hidden"] == 5 and own["gap_minutes"] == pytest.approx(6.0)
        assert own["z_rms_filter"] == pytest.approx(0.69, abs=0.05) and own["z_rms_smoother"] == pytest.approx(0.75, abs=0.05)
        assert own["err_max_filter"] == pytest.approx(own["err_max_smoother"], abs=1e-9), "the last hidden look lies after the last kept one"
        assert own["err_max_filter"] == pytest.approx(0.060, abs=0.003)
        assert own["sd_max_filter"] == pytest.approx(0.098, abs=0.003) and own["sd_max_filter"] < REQ
        assert own["sd_max_smoother"] == pytest.approx(0.021, abs=0.002)
        assert own["hold_err_max"] == pytest.approx(0.545, abs=0.01) and own["hold_err_max"] > 3 * REQ
        assert own["illum_range"] < 0.1 and abs(own["illum_rate_end"]) < 3 * own["illum_sd_rate_end"], "the stand-in's continuum is flat"


def test_b_own_dark_level(res):
    own = res["own"]
    if not own["dark"]:
        assert not own["standin"], "the stand-in has dark frames"
        pytest.skip("no dark frames in the calibration")
    for cam, c in own["dark"].items():
        assert c["n_frames"] >= 4 and c["sd_frame_mean"] > 0 and c["sd_level"] > 0, cam
        assert c["q_hat"] >= 0 and c["ll_gain_over_constant"] >= -1e-9 and c["range_smoothed"] >= 0, cam
        if own["standin"]:
            assert c["n_frames"] == 10 and c["sd_frame_mean"] == pytest.approx(0.056, abs=0.002), cam
            assert c["q_hat"] < 1e-3 and c["ll_gain_over_constant"] < 0.5, "a constant plus read noise: no drift to find"
            assert c["sd_level"] == pytest.approx(c["sd_frame_mean"] / sqrt(c["n_frames"]), rel=0.25), "the local level reduces to the mean"
            assert 0.5 < c["scatter_of_means"] / c["sd_frame_mean"] < 1.6 and c["range_smoothed"] < 0.05, cam
