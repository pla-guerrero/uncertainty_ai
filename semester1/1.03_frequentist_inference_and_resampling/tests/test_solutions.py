"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 1.3, recomputed."""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy import stats

from uqcourse.metrics import clopper_pearson


def test_notes_interval_numbers():
    assert stats.t.ppf(0.975, 19) == pytest.approx(2.093, abs=5e-4)
    assert 1 - 2 * stats.t.sf(1.96, 19) == pytest.approx(0.935, abs=5e-4)
    # percentile bootstrap at n = 20: plug-in spread and near-normal quantiles
    assert 1 - 2 * stats.t.sf(1.96 * sqrt(19 / 20), 19) == pytest.approx(0.93, abs=5e-3)
    assert 1 - exp(-1) == pytest.approx(0.632, abs=5e-4)


def test_notes_worked_example():
    sd = sqrt(0.5218**2 + 0.5143**2)
    assert sd == pytest.approx(0.7327, abs=5e-5)
    assert sd / sqrt(20) == pytest.approx(0.1638, abs=5e-5)
    assert 2.093 * 0.1638 == pytest.approx(0.343, abs=5e-4)
    assert 0.343 / 1.5 == pytest.approx(0.23, abs=5e-3)


def test_notes_and_p7_misspecification():
    assert 2 * stats.norm.cdf(1.96 / sqrt(2)) - 1 == pytest.approx(0.834, abs=5e-4)
    assert 2 * stats.norm.cdf(1.96 / sqrt(0.5)) - 1 == pytest.approx(0.994, abs=5e-4)
    assert 1.96 / sqrt(2) == pytest.approx(1.386, abs=5e-4)
    assert 1.96 * sqrt(2) == pytest.approx(2.772, abs=5e-4)


def test_variance_estimators():
    # divisor n + 1 has the smallest mean squared error for normal data
    rng = np.random.default_rng(0)
    n = 8
    x = rng.standard_normal((400_000, n))
    q = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    mse = {d: np.mean((q / d - 1.0) ** 2) for d in (n - 1, n, n + 1, n + 2)}
    assert min(mse, key=mse.get) == n + 1
    assert np.var(q / (n - 1)) == pytest.approx(2 / (n - 1), rel=0.02)
    assert 2 / (n - 1) > 2 / n


def test_uniform_score_is_not_mean_zero():
    theta = 3.0
    assert -1 / theta != 0


def test_p5():
    c1, c2, s1, s2 = 5 / 3, -2 / 3, 0.3131, 0.7714
    v = (c1 * s1) ** 2 + (c2 * s2) ** 2
    assert v == pytest.approx(0.5368, abs=5e-5)
    cross = 2 * c1 * c2 * 0.8 * s1 * s2
    assert cross == pytest.approx(-0.4294, abs=5e-5)
    assert sqrt(v + cross) == pytest.approx(0.3277, abs=5e-5)
    assert sqrt((v + cross) / 20) == pytest.approx(0.0733, abs=5e-5)
    assert sqrt(v / (v + cross)) == pytest.approx(2.24, abs=5e-3)


def test_p6():
    x = np.array([1.0, 2.0, 6.0])
    plug_in = np.mean((x - x.mean()) ** 2)
    assert plug_in == pytest.approx(14 / 3)
    assert sqrt(plug_in / 3) == pytest.approx(1.247, abs=5e-4)
    assert x.std(ddof=1) / sqrt(3) == pytest.approx(1.528, abs=5e-4)
    assert sqrt(2 / 3) == pytest.approx(0.816, abs=5e-4)
    assert 6 / 27 == pytest.approx(2 / 9)
    assert 1 - (1 - 1 / 20) ** 20 == pytest.approx(0.6415, abs=5e-5)


def test_c1():
    se = sqrt(0.95 * 0.05 / 10_000)
    assert se == pytest.approx(0.00218, abs=5e-6)
    z = (0.9436 - 0.95) / se
    assert z == pytest.approx(-2.94, abs=5e-3)
    assert 2 * stats.norm.cdf(z) == pytest.approx(0.0033, abs=5e-5)
    assert clopper_pearson(9436, 10_000, 0.05) == pytest.approx((0.9389, 0.9480), abs=5e-5)
    assert clopper_pearson(9436, 10_000, 0.001) == pytest.approx((0.9356, 0.9509), abs=5e-5)
    q = stats.norm.ppf
    n = ((q(0.975) * sqrt(0.95 * 0.05) + q(0.80) * sqrt(0.944 * 0.056)) / 0.006) ** 2
    assert n == pytest.approx(11_000, rel=0.05)


def test_c2_c3():
    frame = 0.34 / 2.093
    assert frame == pytest.approx(0.162, abs=5e-4)
    assert sqrt(frame**2 + (0.02 * 1.52) ** 2) == pytest.approx(0.165, abs=5e-4)
    assert sqrt((frame / 10) ** 2 + (0.02 * 1.52) ** 2) == pytest.approx(0.034, abs=5e-4)
    assert stats.t.ppf(0.975, 49) == pytest.approx(2.010, abs=5e-4)
    assert 2.010 * 0.10 / sqrt(50) == pytest.approx(0.028, abs=5e-4)
    assert sqrt(log(40) / 100) == pytest.approx(0.192, abs=5e-4)
