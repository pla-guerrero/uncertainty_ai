"""Every analytic number quoted in notes.md, the problems and their solutions of Week 3.14, recomputed."""
from fractions import Fraction as Fr
from itertools import product
from math import factorial, hypot, log, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

Phi, Z90 = stats.norm.cdf, 1.6449


def urn_probability(n, seq):
    counts, p = [1] * n, Fr(1)
    for j in seq:
        p *= Fr(counts[j], sum(counts))
        counts[j] += 1
    return p


def kl(m, s, mu, v):
    return log(v / s) + (s**2 + (m - mu) ** 2) / (2 * v**2) - 0.5


def growth(k2, n, N):
    i = np.arange(n, N, dtype=float)
    return float(np.exp(np.sum(np.log(i / (i + 1) * (1 + (k2(i) if callable(k2) else k2) / (i + 1))))))


def test_urn_formula_by_enumeration():
    n, T = 3, 4
    total, mean, second = Fr(0), Fr(0), Fr(0)
    y = [Fr(1), Fr(2), Fr(6)]
    for seq in product(range(n), repeat=T):
        t = [seq.count(j) for j in range(n)]
        p = urn_probability(n, seq)
        assert p == Fr(factorial(n - 1) * np.prod([factorial(k) for k in t], dtype=object), factorial(n + T - 1))
        m = (sum(y) + sum(y[j] for j in seq)) / (n + T)
        total, mean, second = total + p, mean + p * m, second + p * m**2
    s2 = sum(v**2 for v in y) / n - (sum(y) / n) ** 2
    assert total == 1 and mean == sum(y) / n
    assert second - mean**2 == s2 / (n + 1) * Fr(T, n + T), "exact variance at finite N"


def test_dirichlet_integral_numerically():
    f = lambda w2, w1: w1**2 * w2 * (1 - w1 - w2) * 2          # n = 3, t = (2, 1, 1), density (n-1)! = 2
    val, _ = integrate.dblquad(f, 0, 1, 0, lambda w1: 1 - w1)
    assert val == pytest.approx(2 * 2 / factorial(6))


def test_bayesian_against_ordinary_bootstrap():
    for n in (5, 25):
        y = np.random.default_rng(n).normal(size=n)
        cov = (np.eye(n) / n - 1 / n**2) / (n + 1)
        assert y @ cov @ y == pytest.approx(y.var() / (n + 1))
        assert np.diag(cov)[0] == pytest.approx(stats.beta(1, n - 1).var())
        assert sqrt(y.var() / (n + 1)) / sqrt(y.var(ddof=1) / n) == pytest.approx(sqrt((n - 1) / (n + 1)))


def test_worked_example():
    y = np.array([0.8, 1.1, 1.3, 2.0, 2.8])
    s = y.std()
    assert (y.mean(), s) == pytest.approx((1.6, 0.718), abs=0.0005)
    assert urn_probability(5, (4, 4)) == Fr(1, 15)
    assert (s / sqrt(6), s / sqrt(5), y.std(ddof=1) / sqrt(5)) == pytest.approx((0.293, 0.321, 0.359), abs=0.0005)
    assert sqrt(4 / 6) == pytest.approx(0.816, abs=0.0005)
    assert stats.beta(1, 4).sf(0.5) == pytest.approx(0.0625)
    assert kl(0, 1, 0.2, 1) == pytest.approx(0.020)
    assert (kl(0, 1, 0, 1.1), kl(0, 1, 0, 0.9)) == pytest.approx((0.0085, 0.0119), abs=0.00005)
    assert 0.178**2 / 2 == pytest.approx(0.016, abs=0.0005)


def test_normal_resampling_telescopes():
    sig2, s02 = 0.36, 0.25
    s2 = lambda i: 1 / (1 / s02 + i / sig2)
    for i in (10, 11, 50):
        g = s2(i) / (s2(i) + sig2)
        assert g**2 * (sig2 + s2(i)) == pytest.approx(s2(i) - s2(i + 1))
        assert s2(i) * (1 - g) == pytest.approx(s2(i + 1))
    tail = sum(1 / (i + 1) ** 2 for i in range(10, 10**6))
    assert tail == pytest.approx(1 / 10.5, rel=0.002) and tail < 1 / 10


def test_plugin_rule_is_not_a_martingale():
    i, sig, y = 10, 1.0, 0.7                                   # P_{i+1}(y) averaged over y_{i+1} ~ N(0, 1)
    avg, _ = integrate.quad(lambda x: Phi(y, x / (i + 1), sig) * stats.norm.pdf(x), -9, 9)
    assert avg == pytest.approx(Phi(y / sqrt(1 + 1 / (i + 1) ** 2)), abs=1e-8)
    assert abs(avg - Phi(y)) > 1e-4


def test_variance_drift():
    i, k2 = 10, 0.64
    d = np.sqrt(k2) * np.random.default_rng(0).standard_normal(2_000_000)
    assert np.mean(i / (i + 1) * (1 + d**2 / (i + 1))) == pytest.approx(i / (i + 1) * (1 + k2 / (i + 1)), rel=1e-4)
    assert growth(1.0, 10, 2000) == pytest.approx(10 * 2001 / (11 * 2000)) and 10 / 11 == pytest.approx(0.909, abs=0.0005)
    assert (growth(0.64, 10, 100), growth(0.64, 10, 2000)) == pytest.approx((0.417, 0.141), abs=0.0005)
    assert growth(0.64, 10, 2000) / growth(0.64, 10, 100) == pytest.approx(20 ** (0.64 - 1), rel=0.01), "power law"
    assert growth(lambda i: (i + 1) / i, 10, 2000) == pytest.approx(1.0)
    assert 100 ** (0.81 - 1) == pytest.approx(0.417, abs=0.0005) and growth(0.81, 1000, 100_000) == pytest.approx(0.417, abs=0.001)


def test_p1():
    assert urn_probability(4, (3, 3, 0)) == urn_probability(4, (3, 0, 3)) == Fr(1, 60) == Fr(12, 720)
    b = stats.beta(1, 3)
    assert (b.mean(), b.var(), b.std(), b.sf(0.5)) == pytest.approx((0.25, 0.0375, 0.194, 0.125), abs=0.0005)
    s = np.array([1.0, 1.4, 1.6, 2.4]).std()
    assert s**2 == pytest.approx(0.26)
    assert (s, s / sqrt(5), s / sqrt(5) * sqrt(0.5), s / 2) == pytest.approx((0.510, 0.228, 0.161, 0.255), abs=0.0005)


def test_p3():
    assert kl(0, 1, 0.15, 1.08) == pytest.approx(0.0153, abs=0.00005)
    assert (log(1.08), (1 + 0.15**2) / (2 * 1.08**2)) == pytest.approx((0.0770, 0.4383), abs=0.00005)
    assert sqrt(0.020 / 2) == pytest.approx(0.10)
    # excess log loss equals the KL divergence, and moment matching is the best Gaussian for a mixture
    f = lambda x: stats.norm.pdf(x) * (stats.norm.logpdf(x) - stats.norm.logpdf(x, 0.15, 1.08))
    assert integrate.quad(f, -9, 9)[0] == pytest.approx(kl(0, 1, 0.15, 1.08), abs=1e-8)
    m, s2 = 0.3, 0.45
    loss = lambda mu, v: 0.5 * log(v**2) + (s2 + (m - mu) ** 2) / (2 * v**2)
    grid = [(loss(mu, v), mu, v) for mu in np.linspace(0, 0.6, 61) for v in np.linspace(0.4, 1.0, 601)]
    assert min(grid)[1:] == pytest.approx((0.3, sqrt(0.45)), abs=0.001)


def test_p5_copula():
    H = lambda u, v, r: Phi((stats.norm.ppf(u) - r * stats.norm.ppf(v)) / sqrt(1 - r * r))
    for u in (0.1, 0.5, 0.8):
        for r in (0.5, 0.9):
            assert integrate.quad(lambda z: H(u, Phi(z), r) * stats.norm.pdf(z), -8, 8)[0] == pytest.approx(u, abs=1e-6)
    assert H(0.5, 0.4, 0.999999) > 0.999 and H(0.5, 0.6, 0.999999) < 0.001


def test_p6_and_outside_the_prior():
    assert 2 * Phi(Z90 * 0.3 / 0.6) - 1 == pytest.approx(0.59, abs=0.002)
    per = -log(2) + 0.18 * (1 / 0.09 - 1 / 0.36)
    assert per == pytest.approx(0.807, abs=0.0005) and per == pytest.approx(kl(0, 0.6, 0, 0.3))
    assert 0.36 / 2 * (1 / 0.09 - 1 / 0.36) == pytest.approx(1.5)
    assert 40 * per == pytest.approx(32.3, abs=0.05) and 0.020 / 0.02 == pytest.approx(1.0)


def test_cumulative():
    plots, common = 0.53 / sqrt(26), 103.61 * 0.0010
    assert (plots, 0.53 / 5, common, hypot(plots, common)) == pytest.approx((0.104, 0.106, 0.104, 0.147), abs=0.0005)
    k = int(np.ceil(round(21 * 0.9, 9)))
    b = stats.beta(k, 21 - k)
    assert k == 19 and b.mean() == pytest.approx(0.905, abs=0.0005) and b.std() == pytest.approx(0.063, abs=0.0005)
    assert b.ppf([0.05, 0.95]) == pytest.approx([0.78, 0.98], abs=0.005)
    assert [n for n in range(1, 200) if np.ceil(round((n + 1) * 0.99, 9)) <= n][0] == 99
    w, sd = 4 / 9, 1 / 3
    samp = (1 - w) * 1 / sqrt(5)
    assert (w, sd, samp) == pytest.approx((0.44, 0.333, 0.248), abs=0.005)
    cov = Phi((w + 1.96 * sd) / samp) - Phi((w - 1.96 * sd) / samp)
    assert cov == pytest.approx(0.80, abs=0.005)
