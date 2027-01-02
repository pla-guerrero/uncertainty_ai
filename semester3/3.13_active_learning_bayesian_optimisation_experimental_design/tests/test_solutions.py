"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.13, recomputed."""
from itertools import combinations
from math import e, exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

h = lambda p: -p * log(p) - (1 - p) * log(1 - p)
Phi, phi = stats.norm.cdf, stats.norm.pdf
LAM2 = 1 / 0.636**2


def test_p1_bald_both_forms():
    assert [round(h(p), 3) for p in (0.5, 0.1, 0.01, 0.05, 0.03)] == [0.693, 0.325, 0.056, 0.199, 0.135]
    pred = lambda a, b: h((a + b) / 2) - (h(a) + h(b)) / 2

    def param(a, b):
        out = log(2)
        for la, lb in ((a, b), (1 - a, 1 - b)):
            out -= (la + lb) / 2 * h(la / (la + lb))
        return out
    for a, b, v in ((0.9, 0.1, 0.368), (0.99, 0.95, 0.0075)):
        assert pred(a, b) == pytest.approx(v, abs=0.0005) and param(a, b) == pytest.approx(pred(a, b), abs=1e-12)
    assert pred(0.5, 0.5) == 0 and (h(0.01) + h(0.05)) / 2 == pytest.approx(0.127, abs=0.0005)


def test_gaussian_bald_by_integration():
    """Form 1 equals form 2 for a Gaussian outcome, by quadrature of E ln p(y|f)/p(y)."""
    v, s2 = 0.9, 0.4
    g = lambda y, f: stats.norm.pdf(f, 0, sqrt(v)) * stats.norm.pdf(y, f, sqrt(s2)) * (
        stats.norm.logpdf(y, f, sqrt(s2)) - stats.norm.logpdf(y, 0, sqrt(v + s2)))
    num = integrate.dblquad(g, -8, 8, -9, 9, epsabs=1e-7)[0]
    assert num == pytest.approx(0.5 * log(1 + v / s2), abs=1e-5)


def test_bias_of_bald_with_few_samples():
    rng = np.random.default_rng(0)
    p = rng.beta(4, 6, (200_000, 20))
    H = lambda q: -q * np.log(q) - (1 - q) * np.log(1 - q)
    bias = H(p.mean(1)).mean() - h(0.4)
    assert bias == pytest.approx(-p.var() / (2 * 20 * 0.4 * 0.6), rel=0.05)


def test_two_candidates():
    (v1, s1), (v2, s2) = (0.010**2, 0.002**2), (0.030**2, 0.025**2)
    assert 1 + v1 / s1 == pytest.approx(26) and 1 + v2 / s2 == pytest.approx(2.44)
    assert 0.5 * log(26) == pytest.approx(1.63, abs=0.005) and 0.5 * log(2.44) == pytest.approx(0.45, abs=0.005)
    assert v1**2 / (v1 + s1) == pytest.approx(0.96e-4, abs=0.005e-4) and v2**2 / (v2 + s2) == pytest.approx(5.3e-4, abs=0.05e-4)
    assert v2 / v1 == pytest.approx(9)


def test_variance_reduction_formula():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((5, 5))
    C = A @ A.T
    s2, j = 0.3, 2
    direct = np.linalg.inv(np.linalg.inv(C) + np.diag([1 / s2 if i == j else 0 for i in range(5)]))
    assert np.trace(C) - np.trace(direct) == pytest.approx(np.sum(C[:, j] ** 2) / (C[j, j] + s2))


def test_p3_expected_improvement():
    ei = lambda m, s, b: (b - m) * Phi((b - m) / s) + s * phi((b - m) / s)
    assert ei(-3.1, 0.05, -3.2) == pytest.approx(0.00042, abs=0.000005) and ei(-2.8, 0.5, -3.2) == pytest.approx(0.0601, abs=0.0001)
    assert (Phi(-2), phi(2), Phi(-0.8), phi(0.8)) == pytest.approx((0.0228, 0.0540, 0.2119, 0.2897), abs=0.00005)
    num = integrate.quad(lambda f: (-3.2 - f) * stats.norm.pdf(f, -2.8, 0.5), -12, -3.2)[0]
    assert num == pytest.approx(ei(-2.8, 0.5, -3.2), abs=1e-8)
    d = 1e-5
    assert (ei(-2.8 + d, 0.5, -3.2) - ei(-2.8 - d, 0.5, -3.2)) / (2 * d) == pytest.approx(-Phi(-0.8), abs=1e-6)
    assert (ei(-2.8, 0.5 + d, -3.2) - ei(-2.8, 0.5 - d, -3.2)) / (2 * d) == pytest.approx(phi(-0.8), abs=1e-6)


def test_p4_information():
    eig = lambda n: 0.5 * log(1 + n * LAM2)
    ds = lambda n: n * LAM2 / (1 + n * LAM2)
    assert LAM2 == pytest.approx(2.47, abs=0.005) and 6 * LAM2 == pytest.approx(14.8, abs=0.05) and 100 * LAM2 == pytest.approx(247, abs=0.5)
    assert (eig(1), eig(6)) == pytest.approx((0.622, 1.381), abs=0.0005)
    assert (eig(1) / log(2), eig(6) / log(2)) == pytest.approx((0.90, 1.99), abs=0.005)
    assert ds(6) == pytest.approx(0.937, abs=0.0005) and ds(1) == pytest.approx(0.712, abs=0.0005)
    assert 0.5 * ds(6) * log(2) == pytest.approx(0.325, abs=0.0005) and eig(12) - eig(6) == pytest.approx(0.331, abs=0.0005)
    assert 1 - exp(-2 * eig(1)) == pytest.approx(ds(1)) and 2 * eig(1) == pytest.approx(1.244, abs=0.001)
    assert (1 + 12 * LAM2, 1 + 6 * LAM2) == pytest.approx((30.7, 15.8), abs=0.05)
    assert 0.5 * log(1 + 100 * LAM2) == pytest.approx(2.76, abs=0.005)


def test_linear_gaussian_identities():
    rng = np.random.default_rng(2)
    K, A, B = rng.standard_normal((4, 3)), rng.standard_normal((3, 3)), rng.standard_normal((4, 4))
    Sa, Se = A @ A.T + np.eye(3), B @ B.T + np.eye(4)
    Sh = np.linalg.inv(K.T @ np.linalg.inv(Se) @ K + np.linalg.inv(Sa))
    ld = lambda M: np.linalg.slogdet(M)[1]
    eig = 0.5 * (ld(Sa) - ld(Sh))
    assert eig == pytest.approx(0.5 * ld(np.eye(4) + np.linalg.inv(Se) @ K @ Sa @ K.T))
    lam2 = np.linalg.eigvals(Sa @ K.T @ np.linalg.inv(Se) @ K).real
    assert eig == pytest.approx(0.5 * np.log(1 + lam2).sum())
    f = lambda n: 0.5 * np.log(1 + n * lam2).sum()
    d = 1e-5
    assert (f(exp(d)) - f(exp(-d))) / (2 * d) == pytest.approx(0.5 * np.sum(lam2 / (1 + lam2)))


def test_submodular_with_shared_state_and_greedy_bound():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((8, 3)) * rng.uniform(0.3, 3, (8, 1))
    g = lambda A: 0.5 * np.linalg.slogdet(np.eye(3) + X[list(A)].T @ X[list(A)])[1] if len(A) else 0.0
    for kA in range(0, 4):
        for A in combinations(range(8), kA):
            for b in set(range(8)) - set(A):
                B = A + (b,)
                for j in set(range(8)) - set(B):
                    assert g(A + (j,)) - g(A) >= g(B + (j,)) - g(B) - 1e-10
    for k in (2, 3, 4):
        S = ()
        for _ in range(k):
            S += (max(set(range(8)) - set(S), key=lambda j: g(S + (j,))),)
        assert g(S) >= (1 - (1 - 1 / k) ** k) * max(g(O) for O in combinations(range(8), k))
        assert 1 - (1 - 1 / k) ** k > 1 - 1 / e


def test_images_with_a_shared_nuisance():
    K = np.array([[480 / pi, 1.0], [1200 / pi, 1.0]])
    Se = np.array([(150 * 62.6155 + 16) / 300**2, (150 * 154.2887 + 16) / 300**2])
    info = lambda rows: 0.5 * log(1 / np.linalg.inv((K[rows].T / Se[rows]) @ K[rows] + np.diag([100.0, 1.0]))[1, 1])
    assert (info([0]), info([1]), info([0, 1])) == pytest.approx((0.002, 0.0003, 0.622), abs=0.0005)
    assert info([0, 1]) > info([0]) + info([1]), "increments grow: not submodular"


def test_p6_nested_bias():
    for lam in (0.7, 1.572):
        b = lam**2 + 1
        inner = lambda y: integrate.quad(lambda t: stats.norm.pdf(t) * stats.norm.pdf(y, lam * t, 1) ** 2, -12, 12, limit=200)[0]
        R = integrate.quad(lambda y: inner(y) / stats.norm.pdf(y, 0, sqrt(b)), -25, 25, limit=200)[0]
        assert R == pytest.approx(b, rel=1e-4)
    assert 2.47 / 32 == pytest.approx(0.077, abs=0.0005)
    assert 2.47 / 0.1 == pytest.approx(25, abs=0.5) and 247 / 0.1 == pytest.approx(2470)
    assert 247 / 4 == pytest.approx(60, abs=2) and 247 / 256 == pytest.approx(1, abs=0.05) and 247 / 10 == pytest.approx(25, abs=0.5)   # lab C1, P6(c)
    assert exp(2 * 0.5 * log(1 + LAM2)) - 1 == pytest.approx(LAM2)


def test_p5_two_groups():
    z = stats.norm.ppf(0.95)
    cov = lambda q: 2 * Phi(q) - 1
    assert cov(z / 10) == pytest.approx(0.131, abs=0.0005)
    assert 0.5 * (cov(z) + cov(10 * z)) == pytest.approx(0.95, abs=0.0005)
    assert 0.5 * (cov(z) + cov(z / 10)) == pytest.approx(0.515, abs=0.0005)


def test_pool_points_in_the_target_box():
    share = (10 / 60) * (0.6 / 7) * (0.4 / 2.0)
    assert 400 * share == pytest.approx(1.1, abs=0.1), 'lab A3: about one pool point in the box'


def test_cumulative():
    a, b = np.array([60.0, 90, 120, 150]), np.array([60.0, 60, 150, 150])
    det = lambda x: np.linalg.det(np.column_stack([np.ones(4), x]).T @ np.column_stack([np.ones(4), x]))
    assert (det(a), det(b)) == pytest.approx((18_000, 32_400)) and 0.5 * log(32_400 / 18_000) == pytest.approx(0.294, abs=0.0005)
    assert (30 / sqrt(4500), 30 / sqrt(8100)) == pytest.approx((0.447, 0.333), abs=0.0005)
    m = -integrate.quad(lambda x: x * 10 * phi(x) * Phi(x) ** 9, -10, 10)[0]
    assert m == pytest.approx(-1.54, abs=0.005) and 1 - exp(0.1 * m) == pytest.approx(0.14, abs=0.005)
