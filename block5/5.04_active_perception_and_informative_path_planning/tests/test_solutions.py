"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.4, recomputed."""
import itertools
from math import acos, atan, e, exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

U = np.linspace(-9, 9, 18001)


def err(a, rho):
    return integrate.trapezoid(norm.pdf(U) * norm.cdf(-np.abs(a + rho * U) / sqrt(1 - rho**2)), U)


def gain(a, rho):
    return norm.cdf(-abs(a)) - err(a, rho)


def test_precision_form_equals_gp_formula_for_mixed_footprints():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6)); K = A @ A.T + np.eye(6)
    G = rng.random((4, 6)); R = np.diag(rng.uniform(0.1, 2, 4))
    lhs = np.linalg.inv(np.linalg.inv(K) + G.T @ np.linalg.inv(R) @ G)
    assert lhs == pytest.approx(K - K @ G.T @ np.linalg.inv(G @ K @ G.T + R) @ G @ K, abs=1e-10)


def test_posterior_is_calibrated_under_an_adaptive_policy():
    """Result 1(a): the second look depends on the first reading; the stated variance still holds."""
    rng = np.random.default_rng(1)
    n, K = 200_000, np.array([[1, 0.5], [0.5, 1]])
    f = rng.standard_normal((n, 2)) @ np.linalg.cholesky(K).T
    y1 = f[:, 0] + rng.standard_normal(n)
    second = np.where(y1 > 0, 0, 1)
    y2 = f[np.arange(n), second] + 0.5 * rng.standard_normal(n)
    for s in (0, 1):
        G = np.eye(2)[[0, s]]; S = G @ K @ G.T + np.diag([1, 0.25]); W = K @ G.T @ np.linalg.inv(S)
        q = second == s
        r = f[q] - np.column_stack([y1[q], y2[q]]) @ W.T
        P = K - W @ G @ K
        assert r.mean(0) == pytest.approx([0, 0], abs=0.01) and np.cov(r.T) == pytest.approx(P, abs=0.012)


def test_labelling_error():
    for r in (0.3, 0.6, 0.9):
        assert err(0, r) == pytest.approx(acos(r) / pi, abs=1e-5)
    f = lambda a, n: gain(a, sqrt(n / (n + 1)))
    assert (f(2, 1), f(2, 2) - f(2, 1)) == pytest.approx((0.0005, 0.0018), abs=5e-5)
    assert (f(0, 1), f(0, 2) - f(0, 1)) == pytest.approx((0.250, 0.054), abs=5e-4)
    assert (f(2, 2) - f(2, 1)) / f(2, 1) > 3
    a = np.linspace(0, 4, 81)
    for r in (0.3, 0.7):
        g = np.array([gain(x, r) for x in a])
        assert (g > -1e-9).all()


def test_worked_example():
    r1, r2, r3 = sqrt(1 / 2), sqrt(2 / 3), sqrt(1 / 3)
    assert (acos(r1) / pi, acos(r2) / pi) == pytest.approx((0.250, 0.196), abs=5e-4)
    assert acos(r1) / pi + acos(r2) / pi == pytest.approx(0.446, abs=5e-4)
    assert acos(sqrt(3 / 4)) / pi + 0.5 > 0.446
    assert (gain(0, r3), gain(1, r3)) == pytest.approx((0.196, 0.009), abs=5e-4) and gain(2, r3) < 1e-4
    a = np.linspace(-7, 7, 561); w = norm.pdf(a) * (a[1] - a[0]); g = np.array([gain(x, r3) for x in a])
    assert np.all(np.diff(g[a >= 0]) < 1e-9), "the smaller |a| has the larger gain"
    fixed, adaptive = w @ g, w @ np.maximum(g[:, None], g[None]) @ w
    assert (fixed, adaptive, 0.5 - adaptive) == pytest.approx((0.054, 0.085, 0.415), abs=6e-4)
    assert adaptive / fixed - 1 == pytest.approx(0.57, abs=0.005)
    assert 1 - (0.5 - adaptive) / (0.5 - fixed) == pytest.approx(0.07, abs=0.002)


def test_greedy_bound():
    assert 1 - 1 / e == pytest.approx(0.632, abs=5e-4) and 1 - 0.75**4 == pytest.approx(0.684, abs=5e-4)
    rng = np.random.default_rng(3)
    for _ in range(30):                                              # weighted coverage: monotone and submodular
        sets = rng.random((9, 25)) < 0.2; w = rng.random(25)
        g = lambda A: float(w[sets[list(A)].any(0)].sum()) if len(A) else 0.0
        k, A = 3, []
        best = max(g(O) for O in itertools.combinations(range(9), k))
        for l in range(1, 7):
            A.append(max((j for j in range(9) if j not in A), key=lambda j: g(A + [j])))
            assert g(A) >= (1 - (1 - 1 / k) ** l) * best - 1e-12
            assert 1 - (1 - 1 / k) ** l >= 1 - exp(-l / k)


def test_budget_examples():
    assert 1.01 / 10 < 1 - 1 / e and 0.02 / 0.01 == pytest.approx(2) and 10 / 10 == 1 and 0.01 + 10 > 10
    for n in (2, 10, 50):
        assert 1.01 / (2 * n) < 1 / n
        assert (1 / n) / (1 / (2 * n)) == pytest.approx(2) and 1 / (2 * n) + 1 > 1


def test_altitude_table():
    rows = {10: (1, 0.32, 10), 20: (4, 0.72, 7.7), 40: (16, 2.00, 4)}
    for z, (n, s, tot) in rows.items():
        u = z / 10; var = (0.3 * u) ** 2 + (0.1 * u**2) ** 2
        assert u**2 == n and sqrt(var) == pytest.approx(s, abs=0.005) and n / var == pytest.approx(tot, abs=0.05)


def test_p1():
    assert 1 - 0.8**2 / 1.25 == pytest.approx(0.488) and 0.8 / 1.25 == pytest.approx(0.64)
    K = np.array([[1, 0.8], [0.8, 1]])
    P = np.linalg.inv(np.linalg.inv(K) + np.eye(2) / 0.52)
    assert 1 / 0.52 == pytest.approx(1.923, abs=5e-4) and P[0, 0] == pytest.approx(0.274, abs=5e-4)
    a, b = 1 / (1 / 1.8 + 1 / 0.52), 1 / (1 / 0.2 + 1 / 0.52)
    assert (a, b, (a + b) / 2) == pytest.approx((0.403, 0.144, 0.274), abs=6e-4)
    assert 1 - 1 / 1.25 + 0.488 == pytest.approx(0.688) and np.trace(P) == pytest.approx(0.548, abs=5e-4)
    assert 2 / 0.52 == pytest.approx(3.8, abs=0.05) and 1 / 0.25 == 4


def test_p2():
    assert log(0.1) / log(0.8) == pytest.approx(10.3, abs=0.05)
    assert (1 - 0.8**11, 1 - 0.8**10) == pytest.approx((0.914, 0.893), abs=5e-4)


def test_p3_exact_and_by_simulation():
    p = lambda k: 2.0 ** -(k + 1)
    assert sum(k * p(k) for k in range(200)) == pytest.approx(1)
    emax = sum(max(i, j) * p(i) * p(j) for i in range(80) for j in range(80))
    assert emax == pytest.approx(5 / 3)
    assert (1 - 2 / 12, 1 - (1 + emax) / 12) == pytest.approx((0.833, 0.778), abs=5e-4)
    assert 1 / 4 + 1 == 1.25
    rng = np.random.default_rng(4); n = 300_000
    lam = rng.gamma(1, 1, (n, 2)); y = rng.poisson(lam)
    assert y.mean() == pytest.approx(1, abs=0.01)
    pick = np.argmax(y, 1); y3 = rng.poisson(lam[np.arange(n), pick])
    a = 1.0 + y; b = np.full((n, 2), 2.0)
    a[np.arange(n), pick] += y3; b[np.arange(n), pick] += 1
    assert (a / b**2).sum(1).mean() == pytest.approx(0.778, abs=0.006)
    assert ((a / b - lam) ** 2).sum(1).mean() == pytest.approx(0.778, abs=0.03), "the stated variance is the squared error"


def test_p4():
    s = [sqrt(0.10), sqrt(0.52), 2.0]
    errs = [atan(x) / pi for x in s]
    assert errs == pytest.approx([acos(1 / sqrt(1 + x * x)) / pi for x in s])
    assert errs == pytest.approx([0.097, 0.199, 0.352], abs=6e-4)
    assert [0.5 - x for x in errs] == pytest.approx([0.403, 0.301, 0.148], abs=6e-4)
    assert [n * (0.5 - x) for n, x in zip((1, 4, 16), errs)] == pytest.approx([0.40, 1.20, 2.36], abs=0.006)


def test_p5b_small_items():
    """Independent gains, every cost at most eps * T: the rate rule loses at most the fraction eps."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        eps = 0.2; c = rng.uniform(0.02, eps, 12); v = rng.random(12)
        order = np.argsort(-v / c); t = got = 0.0
        for j in order:
            if t + c[j] <= 1:
                t += c[j]; got += v[j]
        t = frac = 0.0                                               # fractional optimum, an upper bound on the best set
        for j in order:
            x = min(c[j], 1 - t); frac += v[j] * x / c[j]; t += x
        assert got >= (1 - eps) * frac - 1e-12


def test_p6_and_cumulative():
    tot = lambda u: 1 / (0.09 + 0.01 * u**2)
    assert tot(0) == pytest.approx(11.1, abs=0.05) and tot(3) == pytest.approx(tot(0) / 2)
    z2 = (norm.ppf(0.975) + norm.ppf(0.8)) ** 2
    assert z2 == pytest.approx(7.85, abs=0.005) and (2.21 / 0.62) ** 2 == pytest.approx(12.7, abs=0.05)
    assert np.ceil(z2 * (2.21 / 0.62) ** 2) == 100
    se = 2.21 / sqrt(6)
    assert se == pytest.approx(0.90, abs=0.005) and norm.cdf(-0.62 / se) == pytest.approx(0.25, abs=0.005)
    assert (sqrt(0.072**2 * 100 / 10 + 0.04), 0.72 / sqrt(10)) == pytest.approx((0.30, 0.23), abs=0.005)
    assert norm.sf(0.8) == pytest.approx(0.21, abs=0.002)
