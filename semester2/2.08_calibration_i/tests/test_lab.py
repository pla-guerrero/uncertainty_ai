"""Checkpoints for Lab 2.8. They mark the numbers in results.json.

Tolerances reflect Monte Carlo noise: single test sets of 2000 pixels, averages over 100 scenes,
calibration sets of 2000 pixels. Exact identities (the likelihood equation, the in-sample ECE of
an isotonic fit, agreement with scikit-learn) are checked to rounding.
"""
from math import log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
RHO, B_PRIOR = 0.9, log(0.3 / 0.7)
CE1, CE2 = 0.0692, 0.0947            # exact naive Bayes, by quadrature in test_solutions.py


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_reliability_and_ece(res):
    a = res["a1"]
    assert a["bayes_accuracy"] == pytest.approx(0.8558, abs=0.004)
    assert a["bayes_accuracy"] - 0.02 < a["accuracy"] <= a["bayes_accuracy"] + 0.002
    assert a["confidence"] > a["accuracy"] + 0.04, "the classifier is overconfident"
    assert a["distance_to_truth"] == pytest.approx(CE1, abs=0.008)
    for B in ("5", "10", "15", "30"):
        assert a["ece"][B]["width"] == pytest.approx(0.069, abs=0.02) and a["ece"][B]["mass"] == pytest.approx(0.069, abs=0.02)
    # the true posterior is calibrated and its ECE still grows with the number of bins
    truth = [a["ece"][B]["truth_mass"] for B in ("5", "15", "100")]
    assert truth[0] < truth[1] < truth[2] and truth[2] > 0.035
    assert a["ece"]["100"]["truth_width"] > 3 * a["ece"]["5"]["truth_width"]
    assert a["ece"]["15"]["truth_mass"] == pytest.approx(sqrt(2 * 15 / (pi * 2000)) * 0.2865, abs=0.012)


def test_a2_bias_of_the_calibrated_forecaster(res):
    a = res["a2"]
    assert a["ce1"] == pytest.approx(CE1, abs=0.0005) and a["ce2"] == pytest.approx(CE2, abs=0.0005)
    cal = a["calibrated"]
    for strategy in ("width", "mass"):
        for n in ("1000", "10000"):
            for B in ("5", "15", "50"):
                cell = cal[strategy][n][B]
                assert cell["ece"] == pytest.approx(cell["formula"], rel=0.12), "sqrt(2/(pi n)) * sum sqrt(w_b) sigma_b"
                assert abs(cell["debiased_sq"]) < 0.25 * cell["ece"] ** 2, "the debiased square is centred on zero"
        # sqrt(B / n) scaling
        assert cal[strategy]["1000"]["50"]["ece"] / cal[strategy]["1000"]["5"]["ece"] == pytest.approx(sqrt(10), rel=0.15)
        assert cal[strategy]["1000"]["15"]["ece"] / cal[strategy]["10000"]["15"]["ece"] == pytest.approx(sqrt(10), rel=0.15)
    assert cal["mass"]["1000"]["15"]["formula"] == pytest.approx(sqrt(2 * 15 / (pi * 1000)) * 0.2865, rel=0.02)
    assert cal["mass"]["1000"]["15"]["ece"] > 0.02, "a calibrated forecaster does not score zero"


def test_a2_bias_of_the_overconfident_forecaster(res):
    a = res["a2"]["overconfident"]
    for strategy in ("width", "mass"):
        for n in ("300", "1000", "10000"):
            assert a[strategy][n]["1"]["ece"] < 0.5 * CE1, "one bin: only the calibration in the large"
            assert a[strategy][n]["1"]["ece"] == pytest.approx(0.0223, abs=0.008)
        assert a[strategy]["10000"]["5"]["ece"] < CE1 + 0.001, "binning bias is downwards"
        assert a[strategy]["10000"]["15"]["ece"] == pytest.approx(CE1, abs=0.003)
        assert a[strategy]["300"]["50"]["ece"] > CE1 + 0.02, "sampling bias is upwards"
        assert a[strategy]["300"]["50"]["ece"] > a[strategy]["1000"]["50"]["ece"] > a[strategy]["10000"]["50"]["ece"]
        for n in ("1000", "10000"):
            for B in ("15", "50"):
                assert a[strategy][n][B]["debiased"] == pytest.approx(CE2, abs=0.009), "the debiased root estimates the L2 error"
                assert a[strategy][n][B]["debiased"] < CE2 + 0.003


def test_a3_temperature(res):
    a = res["a3"]
    assert a["T"] == pytest.approx(1.82, abs=0.12), "pseudo-true value 1.818 for exact naive Bayes"
    assert abs(a["likelihood_equation"]) < 1e-9
    assert a["nll_after"] < a["nll_before"] - 0.03
    assert a["accuracy_after"] == a["accuracy_before"], "a monotone map through 1/2 changes no decision"
    assert a["dist_before"] == pytest.approx(CE1, abs=0.008)
    assert a["dist_after"] == pytest.approx(0.041, abs=0.012) and a["dist_after"] > 0.5 * a["dist_before"]
    assert a["base_rate"] == pytest.approx(0.30, abs=0.004)
    assert a["mean_p_after"] > a["mean_p_before"] > a["base_rate"] + 0.01, "shrinking towards 1/2 moves the mean away from 0.3"
    assert a["ece_after"] == pytest.approx(a["dist_after"], abs=0.004), "with 200 000 pixels the ECE has little bias left"
    h = a["half"]
    assert h["T"] == pytest.approx(1 + RHO, abs=0.12)
    assert h["dist_before"] == pytest.approx(0.0733, abs=0.008) and h["dist_after"] < 0.012


def test_a4_isotonic(res):
    a = res["a4"]
    assert a["ece_on_own_data_max"] < 1e-12, "isotonic regression is calibrated on its own data for every binning"
    assert a["ece_before_cal"] > 0.04
    assert 8 <= a["n_blocks"] <= 80
    assert 0.01 < a["dist_after"] < 0.04 and a["dist_after"] < res["a3"]["dist_after"]
    assert 0.005 < a["frac_zero_or_one"] < 0.5
    assert 0 < a["frac_infinite_log_score"] < 0.01, "some pixels declared certain turn out the other way"
    assert a["brier_truth"] == pytest.approx(0.1030, abs=0.002)
    assert a["brier_truth"] < a["brier_after"] < a["brier_temperature"] < a["brier_before"]
    assert a["brier_before"] - a["brier_truth"] == pytest.approx(CE2**2, abs=0.002), "excess Brier score = mean squared distance to the truth"


def test_a5_library_and_three_recalibrators(res):
    a = res["a5"]
    assert a["check_curve"] < 1e-12 and a["check_iso"] < 1e-9
    assert a["sklearn_T"] == pytest.approx(res["a3"]["T"], rel=1e-4)
    assert a["platt_slope_theory"] == pytest.approx(1 / 1.9) and a["platt_intercept_theory"] == pytest.approx(B_PRIOR * RHO / (1 + RHO))
    assert a["platt_slope_big"] == pytest.approx(1 / 1.9, abs=0.04) and a["platt_intercept_big"] == pytest.approx(-0.401, abs=0.1)
    assert a["platt_slope"] == pytest.approx(a["platt_slope_big"], abs=0.08) and a["platt_intercept"] == pytest.approx(a["platt_intercept_big"], abs=0.25)
    assert a["platt_dist"] < 0.025 and a["platt_mean_p"] == pytest.approx(0.30, abs=0.025)
    assert a["raw_rms"] == pytest.approx(CE2, abs=0.006)
    t = a["table"]
    for n in ("100", "300", "1000", "10000"):
        assert t[n]["temperature"] == pytest.approx(0.060, abs=0.012), "one parameter: little variance, a bias floor"
        assert t[n]["platt"] < t[n]["temperature"] and t[n]["platt"] < t[n]["isotonic"]
    assert t["10000"]["temperature"] > 0.05, "more calibration data does not remove the floor (exact value 0.054)"
    assert t["100"]["platt"] > 2.5 * t["1000"]["platt"] > 2.5 * t["10000"]["platt"] and t["10000"]["platt"] < 0.01
    assert t["100"]["isotonic"] > t["100"]["temperature"] + 0.01, "with 100 pixels the flexible map loses"
    assert t["1000"]["isotonic"] < t["1000"]["temperature"] - 0.01 and t["10000"]["isotonic"] < 0.03
    assert t["100"]["isotonic"] > t["300"]["isotonic"] > t["1000"]["isotonic"] > t["10000"]["isotonic"]
    assert t["100"]["isotonic_certain"] > 0.2 > t["10000"]["isotonic_certain"] > 0.01


def test_numbers_quoted_in_the_answers(res):
    """Values the solved notebook quotes in its answers and that no checkpoint above pins down."""
    a1, a2, a5 = res["a1"], res["a2"], res["a5"]
    every = [a1["ece"][B][s] for B in ("5", "10", "15", "30", "100") for s in ("width", "mass")]
    assert 0.05 < min(every) and max(every) < 0.095, "ten values of 'the' ECE for one classifier and one test set"
    assert a1["ece"]["5"]["truth_width"] < 0.025 and a1["ece"]["5"]["truth_mass"] < 0.025
    assert 0.035 < a1["ece"]["100"]["truth_mass"] < 0.075 and 0.035 < a1["ece"]["100"]["truth_width"] < 0.075
    for strategy in ("width", "mass"):
        for B in ("10", "15", "30", "100"):        # each of these splits the five bins into whole parts
            assert a1["ece"]["5"][strategy] <= a1["ece"][B][strategy] + 1e-9, "splitting bins never lowers the ECE"
        for n in ("300", "1000", "10000"):
            for B in ("1", "5", "15", "50"):
                cell = a2["calibrated"][strategy][n][B]
                assert cell["ece"] == pytest.approx(cell["formula"], rel=0.25 if B == "1" else 0.15)
    # 300 pixels in 50 bins of equal width: many bins hold one case and the correction cannot be formed
    assert a2["overconfident"]["width"]["300"]["50"]["debiased"] > CE2 + 0.02
    assert a2["calibrated"]["width"]["300"]["50"]["debiased"] > 0.04
    t = a5["table"]
    assert abs(t["100"]["isotonic"] - a5["raw_rms"]) < 0.012, "with 100 pixels isotonic is hardly closer to the truth than the raw classifier"
    assert abs(t["300"]["isotonic"] - t["300"]["temperature"]) < 0.01, "level with the temperature at 300 pixels"
    assert t["100"]["platt"] / t["10000"]["platt"] == pytest.approx(10, rel=0.35), "variance only: 1 / sqrt(n)"
    assert 3 < t["100"]["isotonic"] / t["10000"]["isotonic"] < 7.5, "slower than 1 / sqrt(n)"
    assert res["a7"]["member_sd"] == pytest.approx(0.005, abs=0.002)
    assert res["a8_null"]["mean"] == pytest.approx(0.017, abs=0.003)
    assert res["a8_null"]["q05"] == pytest.approx(0.012, abs=0.003) and res["a8_null"]["q95"] == pytest.approx(0.023, abs=0.004)
    sim = res["a6"]["simulation"]
    assert sim["constant"]["coverage"] == pytest.approx(sim["heteroscedastic"]["coverage"], abs=0.01), "coverage does not separate them"
    assert res["a4"]["dist_after"] == pytest.approx(0.024, abs=0.008)


def _covers(block, nominal=0.90):
    return block["ci"][0] <= nominal <= block["ci"][1]


def test_a6_regressor_in_the_simulation(res):
    sim = res["a6"]["simulation"]
    const, het = sim["constant"], sim["heteroscedastic"]
    assert _covers(const) and _covers(het), "both are calibrated on average"
    assert 12 * het["pit_var"] == pytest.approx(1.0, abs=0.06) and 12 * const["pit_var"] == pytest.approx(1.0, abs=0.09)
    assert het["interval_score"] < const["interval_score"] and het["crps"] < const["crps"] and het["log_score"] < const["log_score"] - 0.02
    spread, rmse = np.array(het["spread"]), np.array(het["rmse"])
    assert np.all(np.diff(spread) > 0) and rmse == pytest.approx(spread, rel=0.12), "spread matches skill in every tenth"
    assert rmse[-1] > 1.7 * rmse[0], "the error doubles from the darkest to the brightest tenth"
    assert spread[0] == pytest.approx(0.17, abs=0.02) and spread[-1] == pytest.approx(0.36, abs=0.02)
    assert const["rmse_by_brightness"] == pytest.approx(het["rmse"])


def test_a6_regressor_in_the_field_and_recalibration(res):
    field, rec = res["a6"]["field"], res["a6"]["recalibrated"]
    for name in ("constant", "heteroscedastic"):
        assert field[name]["coverage"] == pytest.approx(0.77, abs=0.03) and not _covers(field[name])
        assert 12 * field[name]["pit_var"] > 1.15, "PIT values pile up at both ends"
    assert rec["s"] == pytest.approx(1.38, abs=0.07)
    assert rec["ratio_after"] == pytest.approx(rec["s"] * rec["ratio_before"], rel=1e-9)
    # s equalises the mean of z^2, not the ratio of the mean squares: where the spread is most wrong it is also largest
    assert 0.90 < rec["ratio_after"] < 1.0 and rec["ratio_before"] == pytest.approx(0.69, abs=0.04)
    assert rec["level_lo"] < 0.03 and rec["level_hi"] > 0.97, "ask the original forecast for wider quantiles"
    assert stats.norm.ppf(rec["level_hi"]) == pytest.approx(1.645 * rec["s"], rel=0.12)
    for name in ("scaled", "pit_map"):
        assert _covers(rec[name]) and 12 * rec[name]["pit_var"] == pytest.approx(1.0, abs=0.07)
        assert rec[name]["interval_score"] < field["heteroscedastic"]["interval_score"] - 0.1
    assert rec["scaled"]["crps"] < field["heteroscedastic"]["crps"] and rec["scaled"]["log_score"] < field["heteroscedastic"]["log_score"] - 0.05
    ratio = np.array(rec["ratio_by_tenth"])
    assert ratio[0] > 1.12 and ratio[-1] < 0.95, "one factor: too wide for dark pixels, too narrow for bright ones"
    assert np.mean(ratio[:3]) - np.mean(ratio[-3:]) > 0.2


def test_a7_rank_histograms(res):
    a = res["a7"]
    assert a["expected_outside"] == pytest.approx(0.10)
    assert a["member_sd"] < 0.05 * a["noise_sd"], "the members differ only by the uncertainty of the fitted line"
    for name in ("means", "with_noise", "with_scaled_noise"):
        assert len(a[name]["counts"]) == 20 and sum(a[name]["counts"]) == 5000
    assert a["means"]["outside"] > 0.9
    assert a["with_noise"]["outside"] == pytest.approx(0.21, abs=0.04) and a["with_noise"]["chi2_p"] < 1e-6
    assert a["with_scaled_noise"]["outside"] == pytest.approx(0.10, abs=0.02) and a["with_scaled_noise"]["chi2_p"] > 1e-4


def test_a8_agreement_with_the_evaluation_module(res):
    assert set(res["a8"]) >= {"reliability_curve", "ece", "ece_debiased", "ece_if_calibrated", "fit_temperature", "isotonic",
                              "spread_skill", "fit_sigma_scale", "pit_map", "rank_histogram"}
    for name, ok in res["a8"].items():
        assert ok, f"your {name} differs from evaluation.py"
    null = res["a8_null"]
    assert null["observed"] == pytest.approx(res["a1"]["ece"]["15"]["width"])
    assert null["q05"] < null["mean"] < null["q95"] < 0.03
    assert null["observed"] > 2 * null["q95"], "far outside what a calibrated forecaster produces"
