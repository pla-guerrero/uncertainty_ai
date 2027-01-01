"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 1.2, recomputed."""
from math import log, sqrt

import numpy as np
import pytest
from scipy import stats

from uqcourse.metrics import clopper_pearson


def test_notes_table_of_half_widths():
    lo, hi = clopper_pearson(3800, 4000)
    assert (hi - lo) / 2 == pytest.approx(0.0069, abs=5e-5)
    assert 1.96 * sqrt(0.0475 / 4000) == pytest.approx(0.0068, abs=5e-5)
    assert sqrt(log(40) / 8000) == pytest.approx(0.0215, abs=5e-5)
    # Bernstein: n t^2 = log(2/alpha) (2 sigma^2 + 2 b t / 3)
    L, s2, b, n = log(40), 0.0475, 0.95, 4000
    t = ((2 * b * L / 3) + sqrt((2 * b * L / 3) ** 2 + 8 * n * s2 * L)) / (2 * n)
    assert t == pytest.approx(0.0097, abs=5e-5)


def test_notes_sample_size():
    z = stats.norm.ppf
    n = ((z(0.975) * sqrt(0.95 * 0.05) + z(0.80) * sqrt(0.93 * 0.07)) / 0.02) ** 2
    assert n == pytest.approx(1030, abs=1)
    assert sqrt(0.95 * 0.05) == pytest.approx(0.2179, abs=5e-5)
    assert sqrt(0.93 * 0.07) == pytest.approx(0.2551, abs=5e-5)


def test_p1():
    assert 1 / sqrt(0.05) == pytest.approx(4.47, abs=5e-3)
    assert 1 / sqrt(0.05) / 1.96 == pytest.approx(2.28, abs=5e-3)


def test_p2_lemma_numerically():
    # the bound holds with room for an asymmetric two-point distribution with mean zero
    a, b = -0.2, 0.8
    p_b = -a / (b - a)
    for s in (-5.0, -1.0, 0.5, 2.0, 6.0):
        mgf = (1 - p_b) * np.exp(s * a) + p_b * np.exp(s * b)
        assert mgf <= np.exp(s**2 * (b - a) ** 2 / 8)


def test_p3():
    assert log(40) / (2 * 1e-4) == pytest.approx(18445, abs=1)
    assert 1.96**2 * 0.0475 / 0.01**2 == pytest.approx(1825, abs=1)
    assert 0.25 / 0.0475 == pytest.approx(5.3, abs=0.05)
    assert 2 * log(40) / 1.96**2 == pytest.approx(1.92, abs=5e-3)


def test_p4():
    n, k, p = 12, 5, 0.37
    assert stats.binom.sf(k - 1, n, p) == pytest.approx(stats.beta.cdf(p, k, n - k + 1), rel=1e-10)
    assert 1 - 0.025**0.1 == pytest.approx(0.3085, abs=5e-5)
    assert 1 - 0.05 ** (1 / 100) == pytest.approx(0.0295, abs=5e-5)
    assert -log(0.05) == pytest.approx(2.996, abs=5e-4)


def test_p5_shrinkage():
    rng = np.random.default_rng(0)
    tau, sigma = 2.0, 1.0
    theta = rng.normal(0, tau, 400_000)
    y = theta + rng.normal(0, sigma, theta.size)
    c = tau**2 / (tau**2 + sigma**2)
    assert np.mean((theta - c * y) ** 2) == pytest.approx(tau**2 * sigma**2 / (tau**2 + sigma**2), rel=0.01)
    assert np.mean((theta - c * y) ** 2) < min(np.mean((theta - y) ** 2), np.mean(theta**2))


def test_p6():
    kl = 0.9 * log(0.90 / 0.95) + 0.1 * log(0.10 / 0.05)
    assert kl == pytest.approx(0.0207, abs=5e-5)
    assert log(20) / kl == pytest.approx(145, abs=1)
    # E[L_n] = 1 under p
    rng = np.random.default_rng(1)
    x = rng.random((200_000, 30)) < 0.95
    L = np.prod(np.where(x, 0.90 / 0.95, 0.10 / 0.05), axis=1)
    assert L.mean() == pytest.approx(1.0, abs=0.03)
    assert np.mean(L >= 20) <= 0.05


def test_c1_c2_c3():
    assert 1.96 * sqrt(0.92 * 0.08 / 5000) == pytest.approx(0.008, abs=5e-4)
    assert 0.8 * sqrt(11) == pytest.approx(2.7, abs=0.05)
    x1, x2 = 0.5, 0.1
    c1, c2 = 2 * x2 / (x1 + x2) ** 2, -2 * x1 / (x1 + x2) ** 2
    assert (c1, c2) == pytest.approx((0.5556, -2.7778), abs=5e-5)
    assert sqrt((c1 * 0.02 * x1) ** 2 + (c2 * 0.02 * x2) ** 2) == pytest.approx(0.0079, abs=5e-5)
    assert c1 * x1 + c2 * x2 == pytest.approx(0.0, abs=1e-12)
    assert stats.t.ppf(0.975, 24) == pytest.approx(2.064, abs=5e-4)
    assert 2.064 * 0.40 == pytest.approx(0.83, abs=5e-3)
    assert 25 * sqrt(log(40) / 50) == pytest.approx(6.79, abs=5e-3)


def test_overconfident_forecaster_coverage():
    assert 2 * stats.norm.cdf(0.8 * 1.96) - 1 == pytest.approx(0.883, abs=5e-4)
