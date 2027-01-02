"""Checkpoints for Lab 2.11. They mark the numbers in results.json.

Tolerances on coverage are set from the theory of the week: the coverage measured on m test points after
calibrating on n has standard deviation sqrt(alpha (1 - alpha) (1/m + 1/(n + 2))), not the binomial value.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
ALPHA = 0.10


def sd_coverage(n_cal, m_test):
    return sqrt(ALPHA * (1 - ALPHA) * (1 / m_test + 1 / (n_cal + 2)))


TOL_ONE_CALIBRATION = 3.5 * sd_coverage(1000, 20_000)      # 0.034: one calibration set of 1000, tested on 20 000


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_quantile_lemma(res):
    a = res["a1"]
    ranks = {"8": 9, "9": 9, "19": 18, "20": 19, "99": 90, "100": 91}
    for n, k in ranks.items():
        row = a["iid"][n]
        assert row["k"] == k
        theory = min(k / (int(n) + 1), 1.0)
        assert row["theory"] == pytest.approx(theory)
        assert row["conformal"] == pytest.approx(theory, abs=0.003), "rank of the test score among n + 1 is uniform"
        assert row["conformal"] >= 1 - ALPHA - 0.003
        assert row["naive"] < 1 - ALPHA - 0.005, "the empirical quantile of n scores under-covers"
    assert a["iid"]["8"]["conformal"] == 1.0, "k > n: the set is everything"
    assert a["iid"]["20"]["naive"] == pytest.approx(0.8655, abs=0.004)
    assert a["exchangeable"] == pytest.approx(0.90, abs=0.003), "dependence through a common scale does not matter"
    assert a["shifted"] == pytest.approx(0.8169, abs=0.004), "a test score 1.5 times too large breaks exchangeability"


def test_a2_split_conformal(res):
    a = res["a2"]
    assert a["k"] == 901
    assert 1.40 < a["w"][1] < 1.667 and -0.667 < a["w"][2] < -0.55, "the regression is a shrunk FLD retrieval"
    assert a["coverage"] == pytest.approx(901 / 1001, abs=TOL_ONE_CALIBRATION)
    assert a["cp"][0] < a["coverage"] < a["cp"][1] and a["cp"][1] - a["cp"][0] < 0.01
    assert a["width"] == pytest.approx(2 * a["q_hat"]) and 0.5 < a["width"] < 0.8
    assert a["interval_score"] > a["width"]
    assert a["q_hat"] == pytest.approx(1.645 * a["rmse"], rel=0.08), "residuals are close to Gaussian overall"


def test_a2_calibrating_on_training_residuals(res):
    s = res["a2"]["small"]
    assert s["theory"] == pytest.approx(10 / 11)
    assert s["split"] == pytest.approx(10 / 11, abs=0.012)
    assert 0.70 < s["in_sample"] < 0.82, "training residuals are too small: the interval under-covers"


def test_a3_coverage_is_beta(res):
    a = res["a3"]
    tol = {"20": (0.004, 0.008), "100": (0.0025, 0.004), "1000": (0.002, 0.003)}
    for n, k in (("20", 19), ("100", 91), ("1000", 901)):
        row, beta = a[n], stats.beta(k, int(n) + 1 - k)
        assert row["k"] == k
        assert row["beta_mean"] == pytest.approx(k / (int(n) + 1)) and row["beta_sd"] == pytest.approx(beta.std())
        assert row["mean"] == pytest.approx(beta.mean(), abs=tol[n][0])
        assert row["sd"] == pytest.approx(beta.std(), rel=0.08)
        assert row["q05"] == pytest.approx(beta.ppf(0.05), abs=tol[n][1]) and row["q95"] == pytest.approx(beta.ppf(0.95), abs=tol[n][1])
        assert row["draws"] == 1_000_000 // int(n)
        # Kolmogorov-Smirnov: 1.95 / sqrt(draws) is the 0.1 % point; 0.002 for the finite test pool (10^6 scores)
        assert row["ks"] < 1.95 / sqrt(row["draws"]) + 0.002
    assert a["20"]["sd"] > 2 * a["100"]["sd"] > 4 * a["1000"]["sd"]


def test_a3_binomial_test_and_tolerance_rank(res):
    b, p = res["a3"]["binomial_test"], res["a3"]["pac"]
    assert b["reject_theory"] == pytest.approx(0.245, abs=0.003)
    assert b["reject_sim"] == pytest.approx(b["reject_theory"], abs=0.06)
    assert b["reject_fixed"] <= 0.05 and b["reject_fixed"] == pytest.approx(0.044, abs=0.003)
    assert b["reject_sim"] > 3 * b["reject_fixed"], "the binomial test rejects a correct procedure several times too often"
    assert b["sd_betabinom"] == pytest.approx(sd_coverage(1000, 2000), rel=0.01)
    assert b["sd_observed"] == pytest.approx(b["sd_betabinom"], rel=0.10) and b["sd_observed"] > 1.5 * b["sd_binom"]
    assert (p["k"], p["k_pac"]) == (901, 916)
    assert p["beta_ok_pac"] == pytest.approx(0.9515, abs=0.001) and p["beta_ok_plain"] == pytest.approx(0.515, abs=0.001)
    assert p["frac_ok_pac"] == pytest.approx(p["beta_ok_pac"], abs=0.035) and p["frac_ok_pac"] > 0.92
    assert p["frac_ok_plain"] == pytest.approx(p["beta_ok_plain"], abs=0.08)
    assert p["mean_cov_pac"] == pytest.approx(916 / 1001, abs=0.002)
    assert 1.03 < p["width_ratio"] < 1.10


def test_a4_three_scores(res):
    a = res["a4"]
    for name in ("absolute", "normalised", "cqr"):
        assert a[name]["coverage"] == pytest.approx(901 / 1001, abs=TOL_ONE_CALIBRATION), f"{name}: marginal coverage"
    bins = a["absolute"]["by_bin"]
    assert bins[0] > 0.98 and bins[4] < 0.82 and all(x > y for x, y in zip(bins, bins[1:])), "constant width: dark over-covered, bright under-covered"
    assert max(a["absolute"]["width_by_bin"]) - min(a["absolute"]["width_by_bin"]) < 1e-9
    for name in ("normalised", "cqr"):
        assert all(0.86 < x < 0.96 for x in a[name]["by_bin"]), f"{name}: coverage roughly even across brightness"
        assert all(x < y for x, y in zip(a[name]["width_by_bin"], a[name]["width_by_bin"][1:])), f"{name}: width grows with brightness"
        assert a[name]["interval_score"] < 0.95 * a["absolute"]["interval_score"], "the interval score separates methods of equal coverage"
        assert a[name]["width"] < a["absolute"]["width"]
    assert a["absolute"]["interval_score"] == pytest.approx(0.879, abs=0.02) and a["cqr"]["interval_score"] == pytest.approx(0.788, abs=0.02)


def test_a4_budget_and_quantile_regression(res):
    a = res["a4"]
    assert 1.8 < a["normalised"]["q_hat"] < 2.3, "the coverage factor exceeds 1.645: the budget is incomplete"
    assert a["raw_budget"]["coverage"] < 0.86
    assert all(r > u for r, u in zip(a["resid_sd_by_bin"], a["u_F_by_bin"]))
    assert all(x < y for x, y in zip(a["u_F_by_bin"], a["u_F_by_bin"][1:])) and a["u_F_by_bin"][4] > 2 * a["u_F_by_bin"][0]
    assert abs(a["cqr"]["q_hat"]) < 0.03, "the CQR correction is small against a width of 0.6"
    assert np.sign(a["cqr"]["q_hat"]) == np.sign(0.9 - a["raw_qr"]["coverage"]) or abs(a["raw_qr"]["coverage"] - 0.9) < 0.005
    assert a["train_below"] == pytest.approx([0.05, 0.95], abs=0.008), "a fitted tau-quantile line has a fraction tau of the training targets below it"
    assert a["pinball"]["lo_fit"] < a["pinball"]["lo_ols_shifted"]


def test_a5_prediction_sets(res):
    a = res["a5"]
    lac, aps = a["lac"], a["aps"]
    assert 0.80 < a["accuracy"] < 0.90
    for m in (lac, aps):
        assert m["coverage"] == pytest.approx(901 / 1001, abs=TOL_ONE_CALIBRATION)
    assert lac["size"] < aps["size"] < 1.5, "LAC has the smaller sets"
    assert lac["empty"] == 0 and 0.005 < aps["empty"] < 0.10
    assert lac["size_clear"] == pytest.approx(1.0, abs=0.01) and aps["size_ambiguous"] > lac["size_ambiguous"]
    assert lac["clear"] - lac["ambiguous"] > 0.05, "LAC puts its misses on the ambiguous patches"
    assert abs(aps["clear"] - aps["ambiguous"]) < 0.05, "APS covers ambiguous and clear patches about equally"
    spread = lambda v: max(v) - min(v)
    assert spread(aps["by_class"]) < spread(lac["by_class"])


def test_library_agrees_with_from_scratch(res):
    lib = res["lib"]
    assert int(lib["mapie_version"].split(".")[0]) >= 1
    assert lib["split"]["max_diff"] < 1e-9 and lib["split"]["coef_diff"] < 1e-8
    c = lib["cqr"]
    assert c["coef_diff"] < 1e-6, "scikit-learn's quantile regression solves the same linear programme"
    assert c["sym_vs_mine"] < 1e-9, "symmetric_correction=True is the CQR of the notes"
    assert c["default_vs_two_sided"] < 1e-9, "the default is two one-sided corrections at alpha / 2"
    assert c["coverage_default"] == pytest.approx(901 / 1001, abs=TOL_ONE_CALIBRATION)
    assert c["miss_low_default"] < 0.05 + 3.5 * sd_coverage(1000, 20_000) * 0.75 and c["miss_high_default"] < 0.05 + 3.5 * sd_coverage(1000, 20_000) * 0.75
    cl = lib["classification"]
    assert cl["lac_identical"] is True
    assert cl["mine_aps"]["coverage"] == pytest.approx(901 / 1001, abs=TOL_ONE_CALIBRATION) and cl["mine_aps"]["negligible_included"] == 0
    assert cl["aps_default"]["coverage"] > 0.95 and cl["aps_default"]["empty"] == 0, "include_last_label=True is conservative and never empty"
    assert cl["aps_default"]["size"] > cl["mine_aps"]["size"]
    assert cl["aps_randomized"]["coverage"] > 901 / 1001 - TOL_ONE_CALIBRATION
    assert cl["aps_randomized"]["coverage"] < cl["aps_default"]["coverage"]


def test_b_own_frames(res):
    own = res["own"]
    if "skipped" in own:
        pytest.skip(own["skipped"])
    tol = 4 * sd_coverage(own["n_cal_random"], own["random"]["n_test"])
    assert own["random"]["coverage"] > 1 - ALPHA - tol, "a random split is exchangeable by construction"
    assert own["random"]["cp"][0] <= own["random"]["coverage"] <= own["random"]["cp"][1]
    assert 0 <= own["spatial"]["coverage"] <= 1
    if own["standin"]:
        assert own["source"] == "orthomosaic" and own["n_pixels"] == 5120
        assert own["random"]["coverage"] < 1 - ALPHA + tol
        assert own["spatial"]["coverage"] < 0.85, "the right half contains a fluorescence hot spot the left half hardly has"
