"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.9, recomputed."""
from math import exp, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

L = np.array([60.0, 90.0, 120.0, 150.0])
SIGMA, BETA = 30.0, 306.0
X = np.column_stack([np.ones(4), L])


def test_normal_normal():
    prec = 1 / 0.004**2 + 1 / 0.0012**2
    assert (1 / 0.004**2, 1 / 0.0012**2, prec) == pytest.approx((62_500, 694_444, 756_944), abs=0.5)
    assert prec**-0.5 == pytest.approx(0.00115, abs=0.000005)
    assert (62_500 * 0.400 + 694_444 * 0.4035) / prec == pytest.approx(0.40321, abs=0.000005)
    assert 62_500 / prec == pytest.approx(0.083, abs=0.0005)
    assert 0.021 * 3 == pytest.approx(0.063) and 0.063 / 0.147 == pytest.approx(0.43, abs=0.005)
    # pixel-frames needed, notes section 8
    s1, s0, d = 0.00556 * 0.4032, 0.004, 0.4032
    need = lambda prior: int(np.ceil((1 / (0.00147 * d) ** 2 - (1 / s0**2 if prior else 0)) * s1**2))
    assert (need(True), need(False)) == (14, 15)


def test_conjugate_update_by_brute_force():
    grid = np.linspace(0.38, 0.42, 40_001)
    post = stats.norm.pdf(grid, 0.400, 0.004) * stats.norm.pdf(0.4035, grid, 0.0012)
    post /= integrate.trapezoid(post, grid)
    mean = integrate.trapezoid(grid * post, grid)
    assert mean == pytest.approx(0.40321, abs=1e-5)
    assert sqrt(integrate.trapezoid((grid - mean) ** 2 * post, grid)) == pytest.approx(0.00115, abs=1e-5)


def test_flat_prior_line():
    V = SIGMA**2 * np.linalg.inv(X.T @ X)
    sxx = np.sum((L - L.mean()) ** 2)
    assert sxx == 4500 and np.mean(L**2) == 12_150
    assert sqrt(V[1, 1]) == pytest.approx(SIGMA / sqrt(sxx)) and sqrt(V[1, 1]) == pytest.approx(0.447, abs=0.0005)
    assert sqrt(V[0, 0]) == pytest.approx(49.3, abs=0.05)
    assert V[0, 1] / sqrt(V[0, 0] * V[1, 1]) == pytest.approx(-L.mean() / sqrt(np.mean(L**2)))
    assert -105 / sqrt(12_150) == pytest.approx(-0.953, abs=0.0005) and sqrt(12_150) == pytest.approx(110.2, abs=0.05)
    Xc = np.column_stack([np.ones(4), L - L.mean()])
    Vc = SIGMA**2 * np.linalg.inv(Xc.T @ Xc)
    assert Vc[0, 1] == pytest.approx(0, abs=1e-9) and sqrt(Vc[0, 0]) == pytest.approx(15.0)


def test_worked_example_with_prior():
    P = np.diag([1 / 2500, 1 / 900]) + X.T @ X / 900
    V = np.linalg.inv(P)
    assert np.sqrt(np.diag(V)) == pytest.approx([35.1, 0.332], abs=0.002)
    assert V[0, 1] / sqrt(V[0, 0] * V[1, 1]) == pytest.approx(-0.912, abs=0.0005)
    terms = np.array([V[0, 0], 2 * 100 * V[0, 1], 100**2 * V[1, 1]])
    assert terms == pytest.approx([1232, -2130, 1106], abs=1.0)
    assert sqrt(terms.sum()) / BETA == pytest.approx(0.047, abs=0.0005)
    assert sqrt(terms[0] + terms[2]) / BETA == pytest.approx(0.158, abs=0.0005)
    assert 0.158 / 0.047 > 3


def test_prediction():
    assert SIGMA * sqrt(1 + 1 / 4) == pytest.approx(33.5, abs=0.05)
    assert 1 + 1 / 4 + 105**2 / 4500 == pytest.approx(3.70) and SIGMA * sqrt(3.70) == pytest.approx(57.7, abs=0.05)
    u105 = SIGMA * sqrt(1 / 4) / BETA
    u20 = SIGMA * sqrt(1 / 4 + 85**2 / 4500) / BETA
    assert (u105, u105 / 105) == pytest.approx((0.049, 0.00047), abs=0.0005)
    assert (u20, u20 / 20) == pytest.approx((0.134, 0.0067), abs=0.0005)
    assert (u20 / 20) / (u105 / 105) == pytest.approx(14, abs=0.5)


def test_bayes_factor():
    bf = lambda t2: sqrt(1 / (1 + t2)) * exp(2 * (1 - 1 / (1 + t2)))
    assert bf(100) == pytest.approx(0.72, abs=0.005) and bf(3) == pytest.approx(2.24, abs=0.005)
    assert sqrt(1 / 101) == pytest.approx(0.0995, abs=0.00005) and exp(2 * (1 - 1 / 101)) == pytest.approx(7.24, abs=0.005)
    assert exp(1.5) == pytest.approx(4.48, abs=0.005)
    assert 2 * stats.norm.sf(2) == pytest.approx(0.046, abs=0.0005)
    assert bf(1e8) < 1e-3
    # the formula against the ratio of the two marginal densities
    s, tau, ybar = 0.7, 2.3, 1.1
    direct = stats.norm.pdf(ybar, 0, sqrt(s**2 + tau**2)) / stats.norm.pdf(ybar, 0, s)
    formula = sqrt(s**2 / (s**2 + tau**2)) * exp(ybar**2 / 2 * (1 / s**2 - 1 / (s**2 + tau**2)))
    assert direct == pytest.approx(formula)


def test_marginal_likelihood_sigma():
    rng = np.random.default_rng(0)
    y = rng.normal(3.0, 2.0, 12)
    Q = np.sum((y - y.mean()) ** 2)
    sig2 = np.linspace(1.0, 12.0, 4001)
    log_marg = -(len(y) - 1) / 2 * np.log(sig2) - Q / 2 / sig2
    assert sig2[np.argmax(log_marg)] == pytest.approx(Q / (len(y) - 1), abs=0.005)


def test_two_coverages():
    w = 4 / 9
    post, samp = 1 / 3, (1 - w) * 0.4472
    assert (w, w * 1.0, post, samp) == pytest.approx((0.44, 0.44, 0.333, 0.248), abs=0.005)
    lo, hi = (-1.96 * post + w) / samp, (1.96 * post + w) / samp
    assert (lo, hi) == pytest.approx((-0.84, 4.42), abs=0.01)
    assert stats.norm.cdf(hi) - stats.norm.cdf(lo) == pytest.approx(0.80, abs=0.002)


def test_misspecification():
    assert 2 * stats.norm.cdf(0.98) - 1 == pytest.approx(0.67, abs=0.005)
    slope = BETA * (1 - 2 * 0.02 * 105 / 150)
    assert slope == pytest.approx(297.4, abs=0.05) and slope - BETA == pytest.approx(-8.6, abs=0.05)
    assert (slope - BETA) / BETA == pytest.approx(-0.028, abs=0.0005)
    x = np.linspace(60, 150, 2001)
    fit = np.polyfit(x, 20 + BETA * x * (1 - 0.02 * x / 150), 1)
    assert fit[0] == pytest.approx(slope, abs=0.01)
    assert 8.6 / 0.036 == pytest.approx(240, abs=5)


def test_cumulative():
    xi = np.linspace(60, 150, 40)
    assert xi.var() / (xi.var() + 0.03**2 * np.mean(xi**2)) == pytest.approx(0.985, abs=0.0005)
    assert stats.t.ppf(0.975, 2) == pytest.approx(4.30, abs=0.005)
    assert stats.t.ppf(0.975, 2) / 1.96 == pytest.approx(2.2, abs=0.01)
