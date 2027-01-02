"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.3, recomputed."""
from itertools import product
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

logit = lambda p: log(p / (1 - p))
sig = lambda l: 1 / (1 + exp(-l))


def pass_lik(k, n, p, c):
    h1, h0 = c + (1 - c) * p, (1 - c) * p
    return p * h1**k * (1 - h1) ** (n - k) + (1 - p) * h0**k * (1 - h0) ** (n - k)


def test_depth_and_detection():
    assert sqrt(2) * 0.1 * 30**2 / (2000 * 0.10) == pytest.approx(0.64, abs=0.005)
    m = 0.3 * 28 + 0.7 * 30
    assert m == pytest.approx(29.4) and 30 - m == pytest.approx(0.6)
    assert sqrt(0.3 * (28 - m) ** 2 + 0.7 * (30 - m) ** 2) == pytest.approx(2 * sqrt(0.21)) == pytest.approx(0.92, abs=0.005)
    risk = lambda a: 0.3 * abs(28 - a) + 0.7 * abs(30 - a)
    assert min(np.linspace(27, 31, 401), key=risk) == pytest.approx(30)
    assert sqrt(1 + 1) == pytest.approx(1.41, abs=0.005)
    assert (log(0.8 / 0.05), log(0.2 / 0.95)) == pytest.approx((2.77, -1.56), abs=0.005)


def test_log_odds_recursion_against_bayes():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p1, p0, prior = rng.uniform(0.05, 0.95, 3); z = rng.integers(0, 2, 7)
        a = prior * np.prod(np.where(z, p1, 1 - p1)); b = (1 - prior) * np.prod(np.where(z, p0, 1 - p0))
        fwd = inv = logit(prior)
        for zt in z:
            l1, l0 = (p1, p0) if zt else (1 - p1, 1 - p0)
            fwd += log(l1 / l0)
            inv += logit(prior * l1 / (prior * l1 + (1 - prior) * l0)) - logit(prior)
        assert sig(fwd) == pytest.approx(a / (a + b)) and sig(inv) == pytest.approx(a / (a + b))


def test_shared_cause():
    for c, p, n in ((0, 0.994, 6), (0.5, 0.921, 2.90), (0.8, 0.799, 1.63), (0.95, 0.725, 1.15), (1, 0.700, 1)):
        r = pass_lik(6, 6, 0.7, c) / pass_lik(6, 6, 0.3, c)
        assert r / (1 + r) == pytest.approx(p, abs=6e-4) and log(r) / log(7 / 3) == pytest.approx(n, abs=0.006)
    for c, p in product((0.3, 0.8), (0.3, 0.7)):                       # two readings: marginal p, correlation c squared
        both = pass_lik(2, 2, p, c)
        assert both + pass_lik(1, 2, p, c) == pytest.approx(p)
        assert (both - p * p) / (p * (1 - p)) == pytest.approx(c * c)
    assert 1 - 0.9938 == pytest.approx(0.006, abs=3e-4) and 1 - 0.799 == pytest.approx(0.20, abs=0.002)


def test_p1():
    a, b, l0 = log(0.8 / 0.1), log(0.2 / 0.9), logit(0.2)
    assert (a, b, l0) == pytest.approx((2.08, -1.50, -1.39), abs=0.005)
    l = l0 + 4 * a + 2 * b
    assert l == pytest.approx(3.92, abs=0.005) and sig(l) == pytest.approx(0.981, abs=5e-4)
    inv = 0.2 * 0.8 / (0.2 * 0.8 + 0.8 * 0.1)
    assert inv == pytest.approx(0.667, abs=5e-4) and logit(inv) == pytest.approx(0.69, abs=0.005) and logit(inv) - l0 == pytest.approx(a)
    assert sig(l0 + logit(inv)) == pytest.approx(0.333, abs=5e-4) and l0 + logit(inv) == pytest.approx(-0.69, abs=0.005)


def test_p2():
    maps = list(product((0, 1), repeat=2)); yes = [m for m in maps if any(m)]
    assert sum(m[0] for m in yes) / len(yes) == pytest.approx(2 / 3)
    assert sig(5 * logit(2 / 3)) == pytest.approx(32 / 33) == pytest.approx(0.970, abs=5e-4)
    given = [m for m in maps if m[0] == 0]
    assert sum(any(m) for m in given) / len(given) == 0.5
    assert (1 - 2 / 3) ** 2 == pytest.approx(1 / 9) and (0, 0) not in yes


def test_p3():
    occ, free = pass_lik(6, 6, 0.7, 0.5), pass_lik(6, 6, 0.3, 0.5)
    assert (0.7 * 0.85**6 + 0.3 * 0.35**6, 0.3 * 0.65**6 + 0.7 * 0.15**6) == pytest.approx((occ, free))
    assert (occ, free) == pytest.approx((0.2646, 0.0226), abs=5e-5) and occ / free == pytest.approx(11.7, abs=0.05)
    assert occ / (occ + free) == pytest.approx(0.921, abs=5e-4)
    assert [0.8 + 0.2 * 0.7, 0.2 * 0.7, 0.8 + 0.2 * 0.3, 0.2 * 0.3] == pytest.approx([0.94, 0.14, 0.86, 0.06])


def gaussian(o, b):
    """Parameters in the order (o, b)."""
    J = np.array([b, o]); H = np.outer(J, J) / 0.03**2 + 4 * np.eye(2); S = np.linalg.inv(H)
    return J, np.array([b - 1, o]), H, S, lambda v: sqrt(v @ S @ v), lambda v: sqrt((v**2 / np.diag(H)).sum())


def test_worked_example():
    J, Jb, H, S, full, diag = gaussian(0.5, 0.6)
    assert H == pytest.approx(np.array([[404, 333.3], [333.3, 281.8]]), abs=0.05)
    assert np.trace(S @ (H - 4 * np.eye(2))) == pytest.approx(0.99, abs=0.005)
    assert (full(J), diag(J)) == pytest.approx((0.0299, 0.0422), abs=5e-5) and diag(J) / full(J) == pytest.approx(sqrt(2), abs=0.005)
    assert full(Jb) == pytest.approx(0.320, abs=5e-4) and diag(Jb) == pytest.approx(0.036, abs=5e-4) and full(Jb) / diag(Jb) == pytest.approx(8.9, abs=0.05)
    lam = np.linalg.eigvalsh(H / np.sqrt(np.outer(np.diag(H), np.diag(H))))
    assert lam == pytest.approx([0.0121, 1.988], abs=5e-4) and np.sqrt(lam) == pytest.approx([0.11, 1.41], abs=0.005)


def test_p4():
    J, Jb, H, S, full, diag = gaussian(0.6, 0.5)
    assert H == pytest.approx(np.array([[281.8, 333.3], [333.3, 404]]), abs=0.05)
    assert 0.61 / (4 + 0.61 / 0.0009) == pytest.approx(full(J) ** 2) and 4 + 0.61 / 0.0009 == pytest.approx(681.8, abs=0.05)
    assert full(J) == pytest.approx(0.0299, abs=5e-5) and full(J) ** 2 == pytest.approx(0.000895, abs=5e-7) and diag(J) ** 2 == pytest.approx(0.00178, abs=5e-6)
    assert J @ Jb == pytest.approx(0.11) and 0.0121 / 0.61 == pytest.approx(0.0198, abs=5e-5)
    assert full(Jb) ** 2 == pytest.approx(0.1476, abs=5e-5) and full(Jb) == pytest.approx(0.384, abs=5e-4)
    assert diag(Jb) == pytest.approx(0.0422, abs=5e-5) and full(Jb) / diag(Jb) == pytest.approx(9.1, abs=0.05)
    gain = lambda v: 0.5 * log(1 + full(v) ** 2 / 0.0009)
    assert (gain(J), gain(Jb)) == pytest.approx((0.35, 2.55), abs=0.006)
    assert 0.5 * diag(J) ** 2 / 0.0009 == pytest.approx(0.5 * diag(Jb) ** 2 / 0.0009) == pytest.approx(0.99, abs=0.005)


def test_result_4_on_random_problems():
    rng = np.random.default_rng(1)
    for _ in range(40):
        A = rng.normal(size=(9, 6)) * rng.lognormal(size=6); H = A.T @ A + np.diag(rng.lognormal(size=6))
        S, d = np.linalg.inv(H), np.diag(H)
        lam = np.linalg.eigvalsh(H / np.sqrt(np.outer(d, d)))
        V = rng.normal(size=(200, 6)); ratio = (V**2 / d).sum(1) / np.einsum("ni,ij,nj->n", V, S, V)
        assert lam[0] - 1e-9 <= ratio.min() and ratio.max() <= lam[-1] + 1e-9 and lam[0] <= 1 <= lam[-1]
        assert np.all(1 / d <= np.diag(S) + 1e-12)
        assert (A**2 / d).sum() >= np.einsum("ni,ij,nj->", A, S, A) - 1e-9


def test_fisher_information_by_simulation():
    """E[s s^T] = J^T J / sigma^2 for a nonlinear mean, here R = (o b, o b + 1 - o)."""
    rng = np.random.default_rng(2); o, b, s = 0.5, 0.6, 0.03
    J = np.array([[b, o], [b - 1, o]])
    score = s * rng.standard_normal((400_000, 2)) @ J / s**2
    assert score.T @ score / len(score) == pytest.approx(J.T @ J / s**2, rel=0.02)


def curves(u, e):
    c = lambda key: (np.cumsum(e[np.argsort(key)]) / np.arange(1, len(e) + 1))[::-1] / e.mean()
    return c(u), c(e), float((c(u) - c(e)).mean())


def test_sparsification():
    area = integrate.quad(lambda q: (1 - exp(-stats.norm.ppf((1 + q) / 2) ** 2 / 2)) / q, 0, 1)[0]
    assert area == pytest.approx(0.430, abs=5e-4) and 1 - area == pytest.approx(0.570, abs=5e-4)
    t = 0.8
    assert integrate.quad(lambda x: 2 * x * stats.norm.pdf(x), 0, t)[0] == pytest.approx(sqrt(2 / np.pi) * (1 - exp(-t * t / 2)))
    e, u = np.array([4.0, 3, 2, 1]), np.array([2.0, 4, 1, 3])
    cu, co, a = curves(u, e)
    assert cu == pytest.approx([1, 0.933, 1.2, 0.8], abs=5e-4) and co == pytest.approx([1, 0.8, 0.6, 0.4]) and a == pytest.approx(0.283, abs=5e-4)
    assert curves(0.01 * u, e)[2] == a
    assert 1.96 * u == pytest.approx([3.92, 7.84, 1.96, 5.88]) and (e < 1.96 * u).sum() == 2 and (e < 0.0196 * u).sum() == 0


def test_cumulative():
    f = (1 + 5 * 0.64) / 6
    assert f == pytest.approx(0.70) and 1 / f == pytest.approx(1.43, abs=0.005) and 3 / f == pytest.approx(4, abs=0.5)
    c = np.array([0.50, 0.62, 0.70, 0.66]); t = stats.t.ppf(0.975, 3); s = c.std(ddof=1); h = t * s * sqrt(1.25)
    assert (c.mean(), s, t) == pytest.approx((0.62, 0.086, 3.18), abs=0.005)
    assert (c.mean() - h, c.mean() + h, t * s / 2) == pytest.approx((0.31, 0.93, 0.14), abs=0.005)
