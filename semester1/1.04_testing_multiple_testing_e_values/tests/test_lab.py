"""Checkpoints for Lab 1.4. They mark the numbers in results.json.

Most quantities here are averages over a few hundred to a few thousand simulated runs, so the
tolerances are bands wide enough that a correct implementation with a different random seed
passes, and narrow enough that the usual mistakes (first failure instead of largest k in BH, a
two-sided instead of one-sided test, a sign error in the martingale) fail.
"""
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
M, M1 = 5120, 253


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_unadjusted(res):
    u = res["unadjusted"]
    expected_false = (M - M1) * 0.05
    assert abs(u["false"] - expected_false) < 5 * (expected_false * 0.95) ** 0.5
    assert u["true"] >= 0.95 * M1


def test_a2_hand_example(res):
    assert res["bh_hand"] == 3, "BH takes the largest k with p_(k) <= k q / m"
    assert res["bonferroni_hand"] == 1


def test_a3_bonferroni(res):
    b = res["image_study"]["white"]["bonferroni"]
    assert b["fwer"] <= 0.11, "Bonferroni must control the family-wise error rate (200 runs: 0.05 +- 0.05)"
    assert b["power"] == pytest.approx(stats.norm.sf(stats.norm.isf(0.05 / M) - 4), abs=0.03)


def test_a3_benjamini_hochberg(res):
    bh = res["image_study"]["white"]["bh"]
    assert bh["fdr"] == pytest.approx(0.05 * (M - M1) / M, abs=0.006)
    assert 0.82 < bh["power"] < 0.93
    assert bh["fwer"] > 0.9
    assert bh["power"] > 2 * res["image_study"]["white"]["bonferroni"]["power"]


def test_a3_dependence(res):
    white, smooth = res["image_study"]["white"]["bh"], res["image_study"]["smooth"]["bh"]
    assert smooth["fdr"] < 0.07, "BH stays controlled in expectation under positive spatial correlation"
    assert smooth["fdp_sd"] > 1.8 * white["fdp_sd"], "but the realised proportion is much more variable"


def test_a4_wrong_noise_model(res):
    w = res["wrong_noise"]
    assert w["frac_null_p_below_005"] == pytest.approx(stats.norm.sf(1.645 * 0.8), abs=0.015)
    assert w["bh_fdr"] > 0.10, "BH loses control when the null p-values are not uniform"


def test_b1_peeking(res):
    p = res["peeking"]
    assert p["at_end"] <= 0.065
    assert 0.25 < p["ever"] < 0.45, "recomputing the interval at every step should give a false-alarm rate near 35 %"


def test_b2_test_martingale(res):
    assert res["e_process_false_alarm"] <= 0.05, "Ville's inequality"
    assert res["e_process_false_alarm"] > 0.005, "suspiciously few alarms: check the direction of the ratio"
    assert res["e_process_exact_mean"] == pytest.approx(1.0, abs=1e-6), "E[M_n] must be exactly 1 under the null"
    assert res["e_process_median"] < 0.5, "typical wealth under the null shrinks"


def test_b3_detection(res):
    d90, d93 = res["detection"]["0.9"], res["detection"]["0.93"]
    assert d90["rate"] > 0.99
    assert 170 < d90["median"] < 300
    assert 0.55 < d93["rate"] < 0.76
    assert d93["fixed_n_power"] > 0.93
    assert d93["rate"] < d93["fixed_n_power"], "anytime validity costs power at a fixed n"


def test_b4_confidence_sequence(res):
    lo, hi = res["cs_1900_of_2000"]
    assert lo == pytest.approx(0.929, abs=0.002) and hi == pytest.approx(0.9665, abs=0.002)
    assert 1.7 < res["width_ratio_2000"] < 2.1
