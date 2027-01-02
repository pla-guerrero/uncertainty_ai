"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.13, recomputed."""
from itertools import product
from math import sqrt

import numpy as np
import pytest
from scipy import integrate, stats

Z2 = (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) ** 2
tq = lambda df, q=0.975: float(stats.t.ppf(q, df))
inside = lambda c, df: float(2 * stats.t.cdf(c, df) - 1)
ap = pytest.approx


def power(G, delta, v):
    nc, c = delta / sqrt(v / G), tq(G - 1)
    return stats.nct.sf(c, G - 1, nc)


def flights(delta, v):
    G = 2
    while power(G, delta, v) < 0.8:
        G += 1
    return G


def expected_ratio(m, v):
    """E[CR0] over the true variance, from the formula of Result 2."""
    m, v = np.asarray(m, float), np.asarray(v, float)
    n = m.sum()
    return ((v * (1 - 2 * m / n)).sum() + (m**2).sum() / n**2 * v.sum()) / v.sum()


def holm(p):
    p = np.sort(p)
    return np.minimum(np.maximum.accumulate(p * np.arange(len(p), 0, -1)), 1)


def test_result_1_by_matrix_algebra():
    m = np.array([3, 5, 2]); n = m.sum(); rho, s2 = 0.3, 1.7
    g = np.repeat(np.arange(3), m)
    C = s2 * np.where(g[:, None] == g[None], rho, 0.0); np.fill_diagonal(C, s2)
    exact = C.sum() / n**2
    kappa = (m**2).sum() / n**2
    assert exact == ap(s2 / n * (1 + (n * kappa - 1) * rho))
    # Result 2: expectation of a quadratic form, trace(A C)
    M = np.eye(n) - 1 / n
    Z = (g[:, None] == np.arange(3)).astype(float)
    e0 = np.trace(M.T @ Z @ Z.T @ M @ C) / n**2
    v = s2 * m * (1 + (m - 1) * rho)
    assert e0 / exact == ap(expected_ratio(m, v))
    assert expected_ratio([4, 4, 4], [1, 7, 2]) == ap(1 - 1 / 3), "equal sizes: factor 1 - 1/G whatever the v_g"
    assert expected_ratio(m, m) == ap(1 - kappa)


def test_notes_sections_2_and_3():
    assert (0.30**2 + 0.05**2) / (0.30**2 + 0.05**2 + 0.20**2 + 0.10**2) == ap(0.65, abs=0.005)
    assert 2 * 0.05**2 / (2 * 0.05**2 + 2 * 0.10**2) == ap(0.20)
    assert sqrt(2 / 4) == ap(0.71, abs=0.003)
    assert [inside(1.96, G - 1) for G in (3, 5, 10, 50)] == ap([0.81, 0.88, 0.92, 0.94], abs=0.005)
    assert inside(1.96 * sqrt(2 / 3), 2) == ap(0.75, abs=0.002)
    assert 1 + 39 * 0.2 == ap(8.8)
    assert 2 * stats.norm.cdf(1.96 / sqrt(8.8)) - 1 < 0.5


def test_notes_section_4_and_worked_example():
    assert Z2 == ap(7.85, abs=0.002) and stats.norm.ppf(0.975) == ap(1.960, abs=0.0005) and stats.norm.ppf(0.8) == ap(0.842, abs=0.0005)
    vD = 0.02**2 + 0.10**2
    rho = 0.0004 / vD
    de = 1 + 199 * rho
    assert (vD, rho, de, 1200 / de) == (ap(0.0104), ap(0.0385, abs=0.0001), ap(8.65, abs=0.005), ap(139, abs=0.5))
    se_p, se_f = sqrt(vD / 1200), sqrt((0.0004 + 0.00005) / 6)
    assert (se_p, se_f) == ap((0.0029, 0.0087), abs=0.00005) and se_f == ap(se_p * sqrt(de))
    assert 0.02 / se_p == ap(6.8, abs=0.01) and 0.02 / se_f == ap(2.31, abs=0.002) and tq(5) == ap(2.57, abs=0.002)
    assert 2 * stats.t.sf(0.02 / se_f, 5) == ap(0.069, abs=0.0005) and tq(5) * se_f == ap(0.022, abs=0.0005)
    assert power(6, 0.0304, 0.00045) == ap(0.80, abs=0.005)
    assert int(np.ceil(Z2 * 0.00045 / 0.0004)) == 9 and flights(0.02, 0.00045) == 11
    assert flights(0.02, 0.0004 + 0.01 / 10_000) == 10


def test_notes_section_5_and_6():
    cov = lambda S, lam: inside(tq(S - 1) / sqrt(1 + S * lam), S - 1)
    assert [cov(S, 1) for S in (3, 5, 10, 30)] == ap([0.84, 0.68, 0.49, 0.28], abs=0.005)
    assert sqrt((1 / 4 + 1 / 3) / (1 / 4)) == ap(1.53, abs=0.003)
    # correlated splits: with rho = n_test / (n_test + n_train), rho / (1 - rho) = n_test / n_train
    rho = 1 / 4
    assert rho / (1 - rho) == ap(1 / 3)
    J, s2 = 4, 1.0
    C = s2 * (np.eye(J) * (1 - rho) + rho)
    assert C.mean() / (np.trace((np.eye(J) - 1 / J) @ C) / (J - 1)) == ap(1 / J + rho / (1 - rho))
    assert 1 - 0.95**21 == ap(0.66, abs=0.001)
    emax = integrate.quad(lambda x: 7 * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** 6, -9, 9)[0]
    assert emax == ap(1.35, abs=0.005)


def test_holm_controls_the_family():
    rng = np.random.default_rng(0)
    # five true nulls with strongly dependent p-values and two strong effects
    z = sqrt(0.7) * rng.standard_normal((20_000, 1)) + sqrt(0.3) * rng.standard_normal((20_000, 7)) + np.r_[0, 0, 0, 0, 0, 4, 4]
    p = 2 * stats.norm.sf(np.abs(z))
    o = np.argsort(p, 1)
    adj = np.maximum.accumulate(np.take_along_axis(p, o, 1) * np.arange(7, 0, -1), 1)
    false = np.any((adj <= 0.05) & (o < 5), axis=1).mean()
    assert false <= 0.05 + 0.005


def test_p1():
    v = 0.03**2 + 0.12**2
    rho = 0.0009 / v
    de = 1 + 49 * rho
    assert (v, rho, de) == (ap(0.0153), ap(0.0588, abs=0.0001), ap(3.88, abs=0.005))
    a, b = sqrt(v / 300), sqrt(v / 300 * de)
    assert a == ap(0.00714, abs=0.00001) and b == ap(0.01407, abs=0.00001) and b == ap(sqrt((0.0009 + 0.0144 / 50) / 6))
    assert 300 / de == ap(77, abs=0.5) and 6 / rho == ap(102)
    assert 1.96 * a == ap(0.014, abs=0.0001) and tq(5) * b == ap(0.036, abs=0.0005) and tq(5) == ap(2.571, abs=0.0005)
    assert tq(5) * b / (1.96 * a) == ap(2.6, abs=0.05) and sqrt(de) == ap(1.97, abs=0.005) and 2.571 / 1.96 == ap(1.31, abs=0.003)


def test_p2():
    m = np.array([10, 10, 10, 70])
    v = m * (1 + (m - 1) * 0.2)
    assert v.tolist() == ap([28, 28, 28, 1036]) and v.sum() == ap(1120)
    assert (v * (1 - 2 * m / 100)).sum() == ap(-347.2) and (m**2).sum() == 5200 and 0.52 * 1120 == ap(582.4)
    assert -347.2 + 582.4 == ap(235.2)
    assert expected_ratio(m, v) == ap(0.21) and 4 / 3 * expected_ratio(m, v) == ap(0.28)
    means = np.array([0.3, -0.1, 0.5, 0.2])
    boot = np.array([np.mean(c) for c in product(means, repeat=4)])
    assert boot.var() == ap(((means - means.mean()) ** 2).sum() / 16), "exact enumeration of the cluster bootstrap"


def test_p3():
    G = {m: Z2 * (0.0004 + 0.01 / m) / 0.0004 for m in (10, 40, 200)}
    assert list(G.values()) == ap([27.5, 12.8, 8.8], abs=0.05)
    n = {m: int(np.ceil(g)) for m, g in G.items()}
    assert n == {10: 28, 40: 13, 200: 9} and [n[m] * (60 + m) for m in n] == [1960, 1300, 2340]
    assert [flights(0.02, 0.0004 + 0.01 / m) - n[m] for m in n] == [2, 2, 2]
    grid = np.linspace(5, 200, 100_000)
    assert sqrt(60 * 0.01 / 0.0004) == ap(38.7, abs=0.05) == grid[np.argmin((0.0004 + 0.01 / grid) * (60 + grid))]


def test_p4():
    d, i = 0.050**2, 0.046**2
    assert sqrt(i / 10) == ap(0.0145, abs=0.0001) and sqrt(d + i / 10) == ap(0.052, abs=0.0002)
    assert sqrt(d + i / 10) / sqrt(i / 10) == ap(3.6, abs=0.03) and d / i == ap(1.18, abs=0.003) and 1 + 10 * d / i == ap(12.8, abs=0.03)
    assert tq(9) == ap(2.262, abs=0.0005) and inside(tq(9) / sqrt(1 + 10 * d / i), 9) == ap(0.46, abs=0.005)
    assert [sqrt(d + i / 20), sqrt(d / 10 + i / 20), sqrt((d + i) / 20)] == ap([0.051, 0.019, 0.015], abs=0.0005)
    assert 0.012 > 0.010


def test_p5_and_c2():
    p = np.array([0.004, 0.011, 0.019, 0.030, 0.24, 0.62])
    assert holm(p).tolist() == ap([0.024, 0.055, 0.076, 0.090, 0.48, 0.62])
    assert np.sum(p <= 0.05 / 6) == 1 and 0.05 / 6 == ap(0.0083, abs=0.00005)
    line = 0.05 * np.arange(1, 7) / 6
    assert line.tolist() == ap([0.0083, 0.0167, 0.025, 0.033, 0.042, 0.05], abs=0.0005)
    assert np.max(np.flatnonzero(p <= line)) + 1 == 4


def test_p6():
    d = np.array([-0.031, -0.012, -0.027, 0.004, -0.019])
    se = d.std(ddof=1) / sqrt(5)
    assert (d.mean(), d.std(ddof=1), se) == ap((-0.0170, 0.0138, 0.0062), abs=0.00005)
    assert d.mean() / se == ap(-2.75, abs=0.005) and 2 * stats.t.sf(-d.mean() / se, 4) == ap(0.052, abs=0.0005)
    assert tq(4) == ap(2.776, abs=0.0005) and tq(4) * se == ap(0.017, abs=0.0003)
    assert d.mean() - tq(4) * se == ap(-0.034, abs=0.0003) and abs(d.mean() + tq(4) * se) < 0.0005
    means = [abs(np.mean(d * np.array(s))) for s in product((1, -1), repeat=5)]
    assert sum(x >= abs(d.mean()) - 1e-12 for x in means) == 4 and 4 / 32 == 0.125 and 2 / 32 == 0.0625


def test_c1():
    assert sqrt(0.01 * (2 - 2 * 0.95)) == ap(0.032, abs=0.0005) and sqrt(0.02) == ap(0.141, abs=0.0005)
    assert sqrt(0.02) / sqrt(0.001) == ap(4.5, abs=0.03)
