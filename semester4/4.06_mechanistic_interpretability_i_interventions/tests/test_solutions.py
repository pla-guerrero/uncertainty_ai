"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.6, recomputed."""
from fractions import Fraction as Fr
from itertools import product
from math import cos, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse.simulator import Scene

relu = lambda a: np.maximum(a, 0)


def exact_loss(W, b, I, p):
    """Two features, one unit, by quadrature on a midpoint grid."""
    g = (np.arange(800) + 0.5) / 800
    W, b, I = np.array(W, float), np.array(b, float), np.array(I, float)
    def mean(x1, x2):
        h = W[0] * x1 + W[1] * x2
        return np.mean(I[0] * (x1 - relu(W[0] * h + b[0])) ** 2 + I[1] * (x2 - relu(W[1] * h + b[1])) ** 2)
    z = np.zeros_like(g)
    X1, X2 = np.meshgrid(g, g)
    return (1 - p) ** 2 * mean(z, z) + p * (1 - p) * (mean(g, z) + mean(z, g)) + p**2 * mean(X1, X2)


def phi(W, I):
    G = W.T @ W
    own = np.sum(I * (1 - np.diag(G)) ** 2)
    return own + np.sum(I[:, None] * relu(G - np.diag(np.diag(G))) ** 2)


def test_linear_interference():
    rng = np.random.default_rng(0)
    n, m, p = 5, 2, 0.3
    I = np.array([1, 0.8, 0.6, 0.4, 0.2])
    v = p / 3 - p**2 / 4
    x = (rng.random((400_000, n)) < p) * rng.random((400_000, n))
    assert x.var() == pytest.approx(v, rel=0.01) and x.mean() == pytest.approx(p / 2, rel=0.01)
    W = rng.normal(0, 0.6, (m, n))
    G = W.T @ W
    formula = v * sum(I[i] * ((1 - G[i, i]) ** 2 + sum(G[i, j] ** 2 for j in range(n) if j != i)) for i in range(n))
    err = x - x @ G
    assert np.sum(I * err.var(0)) == pytest.approx(formula, rel=0.01)
    # bound, by numerical minimisation from several starts
    f = lambda w: np.sum(I[:, None] * (np.eye(n) - w.reshape(m, n).T @ w.reshape(m, n)) ** 2)
    best = min((optimize.minimize(f, rng.normal(0, 0.5, m * n)) for _ in range(8)), key=lambda r: r.fun)
    assert best.fun == pytest.approx(I[m:].sum(), abs=1e-5)
    Wb = best.x.reshape(m, n)
    assert Wb.T @ Wb == pytest.approx(np.diag([1, 1, 0, 0, 0]), abs=2e-2)


def test_leading_order():
    I = np.array([1, 0.7])
    for W in ([0.9, -0.8], [1.1, 0.4], [1.0, -1.0]):
        p = 1e-4
        assert exact_loss(W, [0, 0], I, p) / (p / 3) == pytest.approx(phi(np.array([W]), I), abs=2e-3)
    # geometry: same sign costs at least I, opposite signs reach zero only at (1, -1)
    a = np.linspace(-1.5, 1.5, 121)
    vals = np.array([[phi(np.array([[u, w]]), I) for w in a] for u in a])
    same = np.outer(a, a) >= 0
    assert vals[same].min() >= 0.7 - 1e-9
    u, w = np.unravel_index(np.argmin(vals), vals.shape)
    assert vals.min() == pytest.approx(0, abs=1e-9) and a[u] * a[w] == pytest.approx(-1)
    assert np.sum(vals < 1e-9) == 2


def test_two_in_one():
    assert integrate.quad(lambda t: t**2 * 2 * (1 - t), 0, 1)[0] == pytest.approx(1 / 6)
    assert integrate.dblquad(lambda y, x: x * (x - y), 0, 1, 0, lambda x: x)[0] == pytest.approx(1 / 8)
    assert integrate.dblquad(lambda y, x: (x - y) ** 2, 0, 1, 0, lambda x: x)[0] == pytest.approx(1 / 12)
    for p, I in [(0.1, 0.5), (0.5, 1.0), (0.9, 0.3)]:
        assert exact_loss([1, -1], [0, 0], [1, I], p) == pytest.approx(p**2 * (1 + I) / 6, rel=1e-3)
        assert exact_loss([1, 0], [0, p / 2], [1, I], p) == pytest.approx(I * (p / 3 - p**2 / 4), rel=1e-3)
        ps = 4 * I / (2 + 5 * I)
        assert ps**2 * (1 + I) / 6 == pytest.approx(I * (ps / 3 - ps**2 / 4))
    assert 4 / 7 == pytest.approx(0.571, abs=0.0005) and 4 * 0.5 / 4.5 == pytest.approx(0.444, abs=0.0005)
    L = lambda g, p: 2 / 3 * p * (1 - p) * (1 - g) ** 2 + 2 * p**2 * (1 / 3 - g / 4 + g**2 / 12)
    for p in (0.1, 0.5, 0.9):
        g = (8 - 5 * p) / (8 - 6 * p)
        assert optimize.minimize_scalar(lambda x: L(x, p), bounds=(0.5, 2), method="bounded").x == pytest.approx(g, abs=1e-4)
        assert exact_loss([sqrt(g), -sqrt(g)], [0, 0], [1, 1], p) == pytest.approx(L(g, p), rel=1e-3)
    assert (5.5 / 5, L(1, 0.5), L(1.1, 0.5), 0.5 / 3 - 0.0625) == pytest.approx((1.1, 0.0833, 0.0813, 0.1042), abs=6e-5)
    assert (2 / 3 * 0.25 * 0.01, 0.5 * (1 / 3 - 1.1 / 4 + 1.21 / 12)) == pytest.approx((0.00167, 0.07958), abs=5e-6)


def test_p1():
    out = lambda W, x: relu(np.array(W) * np.dot(W, x))
    assert out([1, -1], [0.8, 0]) == pytest.approx([0.8, 0])
    assert out([1, -1], [0.8, 0.5]) == pytest.approx([0.3, 0]) and out([1, 1], [0.8, 0]) == pytest.approx([0.8, 0.8])
    ded, ant = 0.5 * (0.1 / 3 - 0.01 / 4), 0.01 * 1.5 / 6
    assert (ded, ant) == pytest.approx((0.01542, 0.0025), abs=5e-6) and ded / ant == pytest.approx(6, abs=0.2)


def test_packing():
    k = lambda n: 2 * cos(2 * pi / n) ** 2
    assert 5 * k(5) == pytest.approx(0.955, abs=5e-4) and k(5) == pytest.approx(0.191, abs=5e-4) and k(6) == pytest.approx(0.5)
    assert cos(2 * pi / 5) == pytest.approx(0.309, abs=5e-4) and cos(2 * pi / 5) ** 2 == pytest.approx(0.0955, abs=5e-5)
    assert 5 * k(5) / (1 + k(5)) == pytest.approx(0.802, abs=5e-4) and 6 * k(6) / (1 + k(6)) == pytest.approx(2.0)
    for n in (5, 6):
        ang = 2 * pi * np.arange(n) / n
        P = lambda g: phi(sqrt(g) * np.array([np.cos(ang), np.sin(ang)]), np.ones(n))
        assert optimize.minimize_scalar(P, bounds=(0.1, 2), method="bounded").fun == pytest.approx(n * k(n) / (1 + k(n)), abs=1e-6)
    pairs = np.array([[1, -1, 0, 0, 0], [0, 0, 1, -1, 0.0]])
    assert phi(pairs, np.ones(5)) == pytest.approx(1)
    # with a bias: error of the single active feature and of its neighbours (units p/3, five features)
    x = (np.arange(4000) + 0.5) / 4000
    c1, c2 = cos(2 * pi / 5), cos(4 * pi / 5)
    f = lambda v: 15 * np.mean((x - relu(v[0] * x + v[1])) ** 2 + 2 * relu(c1 * v[0] * x + v[1]) ** 2 + 2 * relu(c2 * v[0] * x + v[1]) ** 2)
    r = optimize.minimize(f, (1.3, -0.2), method="Nelder-Mead")
    assert r.fun == pytest.approx(0.238, abs=1e-3) and r.x[1] == pytest.approx(-0.28, abs=5e-3) and sqrt(r.x[0]) == pytest.approx(1.17, abs=5e-3)


def test_at_most_2m_by_search():
    """Random search in the plane never finds five non-zero vectors without positive overlap (an illustration, not the proof)."""
    rng = np.random.default_rng(1)
    ang = np.sort(rng.uniform(0, 2 * pi, (200_000, 5)), 1)
    gaps = np.diff(np.concatenate([ang, ang[:, :1] + 2 * pi], 1), axis=1)
    assert gaps.min(1).max() < pi / 2


def test_probe_pair_and_memorisation():
    for z in (0, 1):
        r = [z, z]
        assert r[0] == r[1]
        patched = [1 - z, z]
        assert patched[0] != z and patched[1] == z
    rng = np.random.default_rng(2)
    d, V = 10, 11
    A = np.column_stack([rng.normal(size=(V, d)), np.ones(V)])
    y = rng.choice([-1, 1], V)
    assert np.sign(A @ np.linalg.solve(A, y)) == pytest.approx(y)


def test_nested_variance_and_ratio():
    rng = np.random.default_rng(3)
    K, n, sb, sw, reps = 5, 20, 0.5, 2.0, 20_000
    T = 1 + sb * rng.standard_normal((reps, K)) + sw / sqrt(n) * rng.standard_normal((reps, K))
    var = sb**2 / K + sw**2 / (K * n)
    assert T.mean(1).var() == pytest.approx(var, rel=0.04) and (T.var(1, ddof=1) / K).mean() == pytest.approx(var, rel=0.02)
    te = rng.normal(30, 9, (reps, 50))
    tau = 0.4 * te + rng.normal(0, 4, te.shape)
    assert (tau.mean(1) / te.mean(1)).var() == pytest.approx(16 / (50 * 900), rel=0.05)


def test_two_patches():
    f11, f00, f10, f01 = 16, -14, 0, 7
    nA, dA, nB, dB, TE = f11 - f01, f10 - f00, f11 - f10, f01 - f00, f11 - f00
    assert (nA, dA, nB, dB, TE) == (9, 14, 16, 21, 30) and dA + nB == TE and nA - dA == f11 - f10 - f01 + f00 == -5
    assert np.array([nA, dA, nB, dB]) / 30 == pytest.approx([0.30, 0.47, 0.53, 0.70], abs=0.005)
    assert (25 / 30, 35 / 30, 11.5 / 30) == pytest.approx((0.83, 1.17, 0.38), abs=0.005)
    for gate, noise, den in ((min, 1, 0), (max, 0, 1)):
        assert gate(1, 1) - gate(0, 1) == noise and gate(1, 0) - gate(0, 0) == den
    e = np.array([0.405, 0.309, 0.193, 0.388, 0.564])
    half = stats.t.ppf(0.975, 4) * e.std(ddof=1) / sqrt(5)
    assert (e.mean(), e.std(ddof=1), half, stats.t.ppf(0.975, 4)) == pytest.approx((0.372, 0.136, 0.169, 2.776), abs=6e-4)
    assert (e.mean() - half, e.mean() + half) == pytest.approx((0.20, 0.54), abs=0.005)
    share = (0.012 / 0.136) ** 2
    assert share == pytest.approx(0.008, abs=5e-4) and 1 - sqrt(1 - 0.9 * share) == pytest.approx(0.004, abs=1e-3)


def test_causal_abstraction():
    cube = list(product((0, 1), repeat=3))
    hid = lambda a, b, c: (Fr(a + b + c), Fr(a + b - c))
    out = lambda h: Fr(3, 2) * h[0] + Fr(1, 2) * h[1]
    assert all(out(hid(*x)) == 2 * (x[0] + x[1]) + x[2] == 2 * x[0] + 2 * x[1] + x[2] for x in cube)
    def iia(patch, target):
        return Fr(sum(out(patch(hid(*b), hid(*s))) == target(b, s) for b in cube for s in cube), 64)
    S_target, c_target = lambda b, s: 2 * (s[0] + s[1]) + b[2], lambda b, s: 2 * (b[0] + b[1]) + s[2]
    rot = lambda hu, hv: ((hu[0] + hu[1]) / 2 + (hv[0] - hv[1]) / 2, (hu[0] + hu[1]) / 2 - (hv[0] - hv[1]) / 2)
    assert iia(lambda h, hs: (hs[0], h[1]), S_target) == Fr(3, 16) and iia(lambda h, hs: rot(hs, h), S_target) == 1
    assert iia(lambda h, hs: (h[0], hs[1]), c_target) == Fr(3, 16) and iia(lambda h, hs: rot(h, hs), c_target) == 1
    assert 3 / 16 == pytest.approx(0.19, abs=0.005)
    X = np.array(cube)
    S, c = X[:, 0] + X[:, 1], X[:, 2]
    assert np.corrcoef(S, S - c)[0, 1] == pytest.approx(0.82, abs=0.005) and np.corrcoef(S, S + c)[0, 1] == pytest.approx(0.82, abs=0.005)
    assert hid(1, 0, 1) == hid(0, 1, 1) and hid(1, 0, 0) == hid(0, 1, 0)


def test_cumulative():
    sc = Scene()
    Ein, Eout, d, F = 480.0, 1200.0, 0.40, 1.5
    L = lambda r: (r * Ein / pi + F, r * Eout / pi + F)
    ret = lambda li, lo: (li - d * lo) / (1 - d)
    (i0, o0), (i1, o1) = L(0.40), L(0.44)
    assert (i0, o0) == pytest.approx((62.6155, 154.2887), abs=1e-3)
    assert (i1, o1, i1 - i0, o1 - o0) == pytest.approx((68.73, 169.57, 6.112, 15.279), abs=0.005)
    assert ret(i1, o1) == pytest.approx(ret(i0, o0)) == pytest.approx(1.5)
    assert ret(i1, o0) - 1.5 == pytest.approx(10.19, abs=0.005) and ret(i0, o1) - 1.5 == pytest.approx(-10.19, abs=0.005)
    assert stats.norm.ppf(1 - 0.05 / 80) == pytest.approx(3.23, abs=0.005)
    pv = 2 * stats.norm.sf(3.1)
    assert (pv, 40 * pv) == pytest.approx((0.0019, 0.077), abs=5e-4)
    assert 0.136**2 / (0.136**2 + 0.012**2) == pytest.approx(0.992, abs=5e-4)
