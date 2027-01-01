"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.11, recomputed."""
from math import e, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

H = lambda p: -sum(x * log(x) for x in p if x > 0)
kl_normal = lambda m1, s1, m2, s2: log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5


def test_kl_and_expected_log_scores():
    assert kl_normal(0, 1, 0, 0.5) == pytest.approx(0.807, abs=0.0005) and kl_normal(0, 1, 0, 2) == pytest.approx(0.318, abs=0.0005)
    el = lambda s: 0.5 * log(2 * pi * s * s) + 1 / (2 * s * s)
    assert (el(0.5), el(1), el(2)) == pytest.approx((2.226, 1.419, 1.737), abs=0.0005)
    assert el(0.5) - el(1) == pytest.approx(kl_normal(0, 1, 0, 0.5)) and el(2) - el(1) == pytest.approx(kl_normal(0, 1, 0, 2))
    assert el(1) == pytest.approx(0.5 * log(2 * pi * e))
    assert log(0.5) + 2 - 0.5 == pytest.approx(0.807, abs=0.0005) and log(2) + 1 / 8 - 0.5 == pytest.approx(0.318, abs=0.0005)


def test_expected_crps():
    ec = lambda s: sqrt(2 * (1 + s * s) / pi) - s / sqrt(pi)
    assert (ec(0.5), ec(1), ec(2)) == pytest.approx((0.610, 0.564, 0.656), abs=0.0005)
    assert (ec(0.5) - ec(1), ec(2) - ec(1)) == pytest.approx((0.046, 0.092), abs=0.0006)
    rng = np.random.default_rng(0)
    y = rng.standard_normal(400_000)
    for s in (0.5, 2.0):
        z = y / s
        sim = np.mean(s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / sqrt(pi)))
        assert sim == pytest.approx(ec(s), abs=0.003)


def test_crps_kernel_form_against_definition():
    rng = np.random.default_rng(1)
    x = np.sort(rng.gamma(2.0, 1.5, 4000))          # a skewed forecast, as an ensemble
    y = 4.2
    kernel = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
    t = np.linspace(-1, 40, 200_001)
    F = np.searchsorted(x, t, side="right") / x.size
    assert integrate.trapezoid((F - (y <= t)) ** 2, t) == pytest.approx(kernel, abs=2e-3)
    assert np.mean(np.abs(np.full(10, 3.0) - y)) == pytest.approx(1.2)      # point forecast: absolute error


def test_local_score_condition():
    # x f'(x) is constant for the log score and not for the linear score; for the Brier form it is symmetric in q, 1 - q
    for q in (0.2, 0.5, 0.7):
        assert q * (-1 / q) == -1
        assert q * (-2 * (1 - q)) == pytest.approx((1 - q) * (-2 * q))
    assert 0.2 * (-1) != 0.7 * (-1)
    # numerically: with three outcomes the linear score is optimised away from the truth
    q = np.array([0.5, 0.3, 0.2])
    assert -(q @ np.array([1.0, 0.0, 0.0])) < -(q @ q)


def test_worked_example():
    z = 0.75
    assert 0.5 * log(8 * pi) + z * z / 2 == pytest.approx(1.893, abs=0.0005)
    assert 2 * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / sqrt(pi)) == pytest.approx(0.896, abs=0.0005)
    assert 1 / sqrt(pi) == pytest.approx(0.564, abs=0.0005) and stats.norm.cdf(z) == pytest.approx(0.773, abs=0.0005)
    assert 2 * 1.959964 * 2 == pytest.approx(7.84, abs=0.001) and 1 + 1.959964 * 2 == pytest.approx(4.92, abs=0.001)
    assert 7.84 + 40 * (7.0 - 4.92) == pytest.approx(91.0, abs=0.05)


def test_binary():
    q = 0.7
    es = lambda p: q * (1 - p) ** 2 + (1 - q) * p**2
    assert es(q) == pytest.approx(0.21) and es(1.0) == pytest.approx(0.30)
    ps = np.linspace(0, 1, 1001)
    assert ps[np.argmin([es(p) for p in ps])] == pytest.approx(q)
    lin = lambda p: -(q * p + (1 - q) * (1 - p))
    assert lin(q) == pytest.approx(-0.58) and lin(1.0) == pytest.approx(-0.70)
    assert ps[np.argmin([lin(p) for p in ps])] == 1.0


def test_calibrated_and_useless():
    hI, hC = 0.5 * log(2 * pi * e * 0.25), 0.5 * log(2 * pi * e * 1.25)
    assert (hI, hC) == pytest.approx((0.726, 1.531), abs=0.0005)
    assert hC - hI == pytest.approx(0.5 * log(5)) and 0.5 * log(5) == pytest.approx(0.805, abs=0.0005)
    assert -0.5 * log(1 - 1 / 1.25) == pytest.approx(0.805, abs=0.0005)
    assert (0.5 / sqrt(pi), sqrt(1.25) / sqrt(pi)) == pytest.approx((0.282, 0.631), abs=0.0005)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(200_000)
    y = x + 0.5 * rng.standard_normal(x.size)
    assert stats.kstest(stats.norm.cdf(y, 0, sqrt(1.25)), "uniform").statistic < 0.006
    assert stats.kstest(stats.norm.cdf(y, x, 0.5), "uniform").statistic < 0.006


def test_decomposition():
    total, m1, m2 = H([0.55, 0.45]), H([0.7, 0.3]), H([0.4, 0.6])
    assert (total, m1, m2, (m1 + m2) / 2) == pytest.approx((0.688, 0.611, 0.673, 0.642), abs=0.0005)
    assert total - (m1 + m2) / 2 == pytest.approx(0.046, abs=0.0005)
    assert H([0.99, 0.01]) == pytest.approx(0.056, abs=0.0005) and -log(0.01) == pytest.approx(4.6, abs=0.01)


def test_cumulative():
    assert 1 - 2 * stats.t.sf(1.96, 5) == pytest.approx(0.893, abs=0.0005)
    assert 1 - 2 * stats.t.sf(1.96, 2) == pytest.approx(0.811, abs=0.0005)
    assert (stats.t.ppf(0.975, 5), stats.t.ppf(0.975, 2)) == pytest.approx((2.57, 4.30), abs=0.005)
    assert 1 - 0.9944**2 == pytest.approx(0.0112, abs=0.00005)
    assert -0.5 * log(1 - 0.9944**2) == pytest.approx(2.25, abs=0.005)
