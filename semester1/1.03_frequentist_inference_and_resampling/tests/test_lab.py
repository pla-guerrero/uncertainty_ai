"""Checkpoints for Lab 1.3. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results
from uqcourse.metrics import clopper_pearson, coverage_consistent

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def rate(pair):
    return pair[0] / pair[1]


def test_a1_mean_interval(res):
    # half-width is t * s / sqrt(n); s scatters around 0.7327, so allow a generous band
    assert 0.18 < res["half_width_one"] < 0.55
    k, n = res["coverage_mean_interval"]["t"]
    assert coverage_consistent(k, n, 0.95), f"t-interval coverage {k / n:.4f} is not consistent with 0.95"
    k, n = res["coverage_mean_interval"]["z"]
    assert coverage_consistent(k, n, 1 - 2 * stats.t.sf(1.96, 19)), "z-interval should cover about 93.5 %"
    assert not coverage_consistent(k, n, 0.95, alpha=0.05)


def test_a2_bootstrap_intervals(res):
    cov = res["coverage_bootstrap"]
    assert 0.90 < rate(cov["percentile"]) < 0.945, "the percentile interval should under-cover at n = 20"
    assert 0.90 < rate(cov["basic"]) < 0.945
    k, n = cov["studentised"]
    assert coverage_consistent(k, n, 0.95), "the studentised interval should be close to nominal"
    assert rate(cov["studentised"]) > rate(cov["percentile"])


def test_a3_maximum(res):
    assert res["p_resample_contains_max"] == pytest.approx(1 - (1 - 1 / 20) ** 20, abs=0.01)


def test_a4_dependence(res):
    dep = res["dependence"]
    assert rate(dep["t"]) == pytest.approx(2 * stats.norm.cdf(1.96 / sqrt(17 / 3)) - 1, abs=0.05)
    assert rate(dep["block"]) > rate(dep["t"]) + 0.15, "the block bootstrap should recover a large part of the coverage"
    assert rate(dep["block"]) < 0.95
    assert dep["variance_inflation"] == pytest.approx(17 / 3, rel=0.15)


def test_a5_misspecification(res):
    m = res["misspecification"]
    assert rate(m["2.0"]["model"]) == pytest.approx(0.834, abs=0.015)
    assert rate(m["0.5"]["model"]) > 0.985
    for K in ("2.0", "0.5"):
        assert 0.93 < rate(m[K]["robust"]) < 0.96


def test_a6_cramer_rao(res):
    assert res["crb_ratio"]["poisson_mean"] == pytest.approx(1.0, abs=0.04)
    assert res["crb_ratio"]["normal_median"] == pytest.approx(np.pi / 2, abs=0.08)


def test_b_own_data(res):
    own = res["own"]
    assert own["ratio_boot_to_type_a"] > 0
    assert own["se_ratio_paired"] > 0 and own["se_ratio_unpaired"] > 0
    if own["standin"]:
        n = own["n_frames"]
        assert own["ratio_boot_to_type_a"] == pytest.approx(sqrt((n - 1) / n), abs=0.05)
        # independent stand-in frames: pairing makes no systematic difference
        assert own["se_ratio_paired"] == pytest.approx(own["se_ratio_unpaired"], rel=0.5)
