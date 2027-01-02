"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.7, recomputed."""
from itertools import permutations
from math import log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

Phi = stats.norm.cdf


def gaussian_classes(c, sharp=1.0):
    """Threshold, error share, reject share for classes at +-1 when the logits are multiplied by `sharp`."""
    t = 0.5 * log((1 - c) / c) / sharp
    e = Phi(-1 - t)
    return t, e, Phi(t - 1) - e


def test_p1():
    assert 1 - 0.70 == pytest.approx(0.30) and 1 - 1 / 3 == pytest.approx(0.667, abs=0.0005)
    r = np.array([0.01, 0.02, 0.03, 0.06, 0.13])
    curve = np.cumsum(r) / np.arange(1, 6)
    assert curve == pytest.approx([0.01, 0.015, 0.02, 0.03, 0.05]) and curve.mean() == pytest.approx(0.025)
    assert np.sum(r <= 0.04) == 3 and np.minimum(r, 0.04).mean() == pytest.approx(0.028)
    assert r / 4 == pytest.approx([0.0025, 0.005, 0.0075, 0.015, 0.0325]) and np.all(r / 4 <= 0.04)
    assert r.mean() == pytest.approx(0.05) and (r / 4).mean() == pytest.approx(0.0125)


def test_chow_two_classes():
    t, e, rej = gaussian_classes(0.1)
    assert t == pytest.approx(1.099, abs=0.0005) and 0.5 * log(9) == pytest.approx(t)
    assert e == pytest.approx(0.0179, abs=5e-5) and rej == pytest.approx(0.521, abs=0.0005)
    assert 0.1 * rej == pytest.approx(0.0521, abs=5e-5) and e + 0.1 * rej == pytest.approx(0.0701, abs=5e-5)
    assert rej == pytest.approx(Phi(0.0986) - Phi(-2.0986), abs=1e-4) and Phi(-1) == pytest.approx(0.159, abs=0.0005)
    t2, e2, rej2 = gaussian_classes(0.1, 2.0)
    assert (t2, e2, rej2) == pytest.approx((0.549, 0.0607, 0.265), abs=0.0005)
    assert e2 + 0.1 * rej2 == pytest.approx(0.0872, abs=5e-5)
    assert (e2 + 0.1 * rej2) / (e + 0.1 * rej) - 1 == pytest.approx(0.24, abs=0.006)


def test_tradeoff_slope_and_identity():
    rej = lambda c: gaussian_classes(c)[2]
    err = lambda c: gaussian_classes(c)[1]
    for c in (0.05, 0.1, 0.3):
        h = 1e-5
        assert (err(c + h) - err(c - h)) / (rej(c + h) - rej(c - h)) == pytest.approx(-c, rel=1e-4)
        assert integrate.quad(rej, 1e-13, c)[0] == pytest.approx(err(c) + c * rej(c), rel=1e-5)


def test_regression_reject():
    s2 = lambda a, b: ((0.1 + 0.4 * b) ** 3 - (0.1 + 0.4 * a) ** 3) / 1.2
    assert s2(0.2, 0.5) == pytest.approx(0.01764, abs=5e-6) and s2(0, 0.2) == pytest.approx(0.00403, abs=5e-6)
    assert s2(0.2, 0.5) + 0.7 * 0.09 == pytest.approx(0.0806, abs=5e-5)
    assert s2(0, 0.2) + 0.05 + s2(0.2, 0.5) + 0.5 * 0.09 == pytest.approx(0.1167, abs=5e-5)
    assert s2(0, 1) + 0.05 == pytest.approx(0.1533, abs=5e-5)
    assert (0.1 + 0.4 * 0.5) ** 2 == pytest.approx(0.09) and 0.1**2 + 0.25 > 0.09
    assert s2(0, 0.2) / 0.2 + 0.25 == pytest.approx(0.27, abs=0.001), "risk of the fifth with the smallest noise"


def test_ranking_is_optimal_by_enumeration():
    rng = np.random.default_rng(0)
    r = rng.exponential(size=10)
    masks = (np.arange(1, 2**10)[:, None] >> np.arange(10)) & 1
    risk, size = masks @ r / masks.sum(axis=1), masks.sum(axis=1)
    best = np.cumsum(np.sort(r)) / np.arange(1, 11)
    for k in range(1, 11):
        assert risk[size >= k].min() == pytest.approx(best[k - 1]), "no selector with at least this coverage does better"


def test_label_shift():
    old = 0.7 / 0.3
    new = old * 0.1 / 0.9
    assert (old, 0.1 / 0.9, new) == pytest.approx((2.33, 0.111, 0.259), abs=0.004) and new / (1 + new) == pytest.approx(0.206, abs=0.0005)
    m, s, lam = 1.3, 0.15, 4.0
    g = np.linspace(m - 2, m + 2, 200_001)
    w = stats.norm.pdf(g, m, s) * np.exp(lam * g)
    w /= w.sum()
    mean = np.sum(w * g)
    assert mean - m == pytest.approx(0.09, abs=1e-6) and sqrt(np.sum(w * (g - mean) ** 2)) == pytest.approx(s, abs=1e-6)
    assert 0.09 / 0.15 == pytest.approx(0.6)


def test_detectability():
    delta = 2 * Phi(0.5) - 1
    assert Phi(1 / sqrt(2)) == pytest.approx(0.760, abs=0.0005) and delta == pytest.approx(0.383, abs=0.0005)
    assert delta**2 / 2 == pytest.approx(0.073, abs=0.0005) and 0.5 + delta - delta**2 / 2 == pytest.approx(0.810, abs=0.0005)
    for D in np.linspace(0, 6, 25):
        tv = 2 * Phi(D / 2) - 1
        assert Phi(D / sqrt(2)) <= 0.5 + tv - tv**2 / 2 + 1e-12


def test_relative_ranks_are_a_bijection():
    seen = {tuple(sum(p[i] > p[t] for i in range(t)) for t in range(5)) for p in permutations(range(5))}
    assert len(seen) == 120, "each order has its own vector of relative ranks"


def test_monitor_numbers():
    assert 1 - 0.95**10 == pytest.approx(0.401, abs=0.0005)
    loss = lambda k: log(k) + 1 - k
    for k in (0.5, 0.9):
        assert integrate.quad(lambda p: log(k) + (k - 1) * log(p), 0, 1)[0] == pytest.approx(loss(k), abs=1e-8)
    assert loss(0.9) == pytest.approx(-0.00536, abs=5e-6) and 300 * loss(0.9) == pytest.approx(-1.6, abs=0.01)
    assert loss(0.5) == pytest.approx(-0.193, abs=0.0005) and 300 * loss(0.5) == pytest.approx(-58, abs=0.1)
    need, gain = log(20) + log(9) - 300 * loss(0.9), log(0.9) + 0.1 * (log(1300) + 1)
    assert need == pytest.approx(6.8, abs=0.01) and log(1300) + 1 == pytest.approx(8.17, abs=0.005) and gain == pytest.approx(0.71, abs=0.005)
    assert need / gain == pytest.approx(9.6, abs=0.05)


def test_cumulative():
    assert 18 / 480 == 0.0375
    assert stats.beta.ppf(0.95, 19, 462) == pytest.approx(0.055, abs=0.0005) and stats.beta.ppf(1 - 0.05 / 20, 19, 462) == pytest.approx(0.069, abs=0.0005)
    assert stats.binom.cdf(18, 480, stats.beta.ppf(0.95, 19, 462)) == pytest.approx(0.05, abs=1e-6)
    b = 0.4 * 1200 * 0.4 * 0.003 / (pi * 0.6)
    assert b == pytest.approx(0.306, abs=0.0005) and 0.26**2 == pytest.approx(0.068, abs=0.0005) and b**2 == pytest.approx(0.093, abs=0.0005)
    assert 0.26**2 + b**2 == pytest.approx(0.161, abs=0.0005) and 0.26**2 < 0.09 < 0.26**2 + b**2
    assert stats.chi2.cdf(3 / 1.2, 3) == pytest.approx(0.525, abs=0.0005)
