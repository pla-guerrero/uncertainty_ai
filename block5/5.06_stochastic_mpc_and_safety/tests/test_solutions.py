"""Every analytic number quoted in notes.md, problems and solutions of Week 5.6, recomputed."""
from math import atan, ceil, degrees, exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

Z = stats.norm.ppf
cantelli = lambda d: sqrt((1 - d) / d)


def test_duality_by_quadrature():
    """Free energy, minimiser and gap for S = (v - 2)^2 / 2, prior N(0, 1), lambda = 1; q any normal density."""
    v = np.linspace(-12, 12, 20_001); p = stats.norm.pdf(v); S = 0.5 * (v - 2) ** 2
    I = lambda f: integrate.trapezoid(f, v)
    free = -log(I(p * np.exp(-S)))
    assert free == pytest.approx(0.5 * log(2) + 1, abs=1e-8)
    q_star = p * np.exp(-S + free)
    assert I(v * q_star) == pytest.approx(1.0)
    obj = lambda q: I(q * S) + I(q * np.log(q / p))
    for m, s in ((0, 1), (1, 1), (1.7, 0.4)):
        q = stats.norm.pdf(v, m, s) + 1e-300
        assert obj(q) - free == pytest.approx(I(q * np.log(q / q_star)), abs=1e-6) and obj(q) > free
    assert obj(q_star) == pytest.approx(free, abs=1e-8)
    # section W: without the cross term, an update from 1.5 gives 1.75
    w = np.exp(-S) * stats.norm.pdf(v, 1.5, 1)
    assert I(v * w) / I(w) == pytest.approx(1.75)
    # KL of q_U from p is U^2 / 2
    q = stats.norm.pdf(v, 1.3, 1); assert I(q * np.log(q / p)) == pytest.approx(1.3**2 / 2)


def test_p1():
    eps, S, U = np.array([-1.0, 0, 1]), np.array([4, 2, 2.5]), 0.5
    def update(S):
        c = S + U * eps; w = np.exp(-(c - c.min())); w /= w.sum()
        return c, w, U + w @ eps, 1 / (w**2).sum()
    c, w, u, n = update(S)
    assert c == pytest.approx([3.5, 2, 3.0]) and w == pytest.approx([0.140, 0.629, 0.231], abs=6e-4)
    assert (exp(-1.5), exp(-1), 1 + exp(-1.5) + exp(-1)) == pytest.approx((0.223, 0.368, 1.591), abs=5e-4)
    assert u == pytest.approx(0.591, abs=5e-4) and n == pytest.approx(2.14, abs=5e-3)
    assert update(S + 7)[2] == pytest.approx(u)
    c, w, u, n = update(10 * S)
    assert c == pytest.approx([39.5, 20, 25.5]) and w[1] == pytest.approx(0.996, abs=5e-4)
    assert u == pytest.approx(0.504, abs=5e-4) and n == pytest.approx(1.01, abs=5e-3)


def test_tightening_table():
    for d, g, c, ratio, worst in ((0.10, 1.282, 3.000, 2.3, 0.378), (0.05, 1.645, 4.359, 2.7, 0.270), (0.01, 2.326, 9.950, 4.3, 0.156)):
        assert (Z(1 - d), cantelli(d)) == pytest.approx((g, c), abs=6e-4)
        assert cantelli(d) / Z(1 - d) == pytest.approx(ratio, abs=0.05)
        assert 1 / (1 + Z(1 - d) ** 2) == pytest.approx(worst, abs=6e-4)
        k = cantelli(d); p = 1 / (1 + k**2)
        assert p == pytest.approx(d) and p * k - (1 - p) / k == pytest.approx(0, abs=1e-12) and p * k**2 + (1 - p) / k**2 == pytest.approx(1)
    # other shapes of unit variance
    assert (exp(-(1 + 1.645)), exp(-(1 + 2.326))) == pytest.approx((0.071, 0.036), abs=5e-4)
    assert (stats.t.sf(1.645 * sqrt(3), 3), stats.t.sf(2.326 * sqrt(3), 3)) == pytest.approx((0.032, 0.014), abs=6e-4)
    assert stats.norm.sf(1.645 - 1) == pytest.approx(0.26, abs=0.001) and stats.norm.sf(0.645) / 0.05 == pytest.approx(5, abs=0.3)
    assert (Z(1 - 0.1 / 70), cantelli(0.1 / 70)) == pytest.approx((2.98, 26.4), abs=0.05)


def test_cantelli_minimiser():
    sig, t = 0.7, 1.3
    r = optimize.minimize_scalar(lambda s: (sig**2 + s**2) / (t + s) ** 2, bounds=(0, 10), method="bounded", options=dict(xatol=1e-10))
    assert r.x == pytest.approx(sig**2 / t, rel=1e-4) and r.fun == pytest.approx(sig**2 / (sig**2 + t**2))


def bound(p, v, k1=2.0, k2=2.0, R=1.0):
    p, v = np.array(p, float), np.array(v, float); r = np.linalg.norm(p); n = p / r; h = r - R; hd = n @ v
    return n, h, hd, hd + k1 * h, -(v @ v - hd**2) / r - (k1 + k2) * hd - k1 * k2 * h


def test_worked_example():
    n, h, hd, psi, c = bound((-0.9, 1.2), (2, 0))
    assert n == pytest.approx([-0.6, 0.8]) and (h, hd, psi) == pytest.approx((0.5, -1.2, -0.2))
    assert c == pytest.approx(1.09, abs=5e-3) and c * n == pytest.approx([-0.66, 0.87], abs=6e-3)
    mu = n @ np.array([0, -0.8]); assert mu == pytest.approx(-0.64)
    for kap, b, tilt in ((0, 1.73, 10.0), (Z(0.95), 2.36, 13.5), (cantelli(0.05), 3.39, 19.1)):
        x = c - mu + 0.38 * kap
        assert x == pytest.approx(b, abs=6e-3) and degrees(atan(x / 9.81)) == pytest.approx(tilt, abs=0.05)
    assert 0.5 / 4 == 0.125


def test_radial_acceleration():
    """The expression for the second derivative of h, by finite differences."""
    p, v, a = np.array([-0.9, 1.2]), np.array([2.0, 0.3]), np.array([-0.4, 0.9]); e = 1e-4
    f = lambda t: np.linalg.norm(p + v * t + 0.5 * a * t**2)
    n = p / np.linalg.norm(p); hd = n @ v
    assert (f(e) - 2 * f(0) + f(-e)) / e**2 == pytest.approx((v @ v - hd**2) / np.linalg.norm(p) + n @ a, abs=1e-5)


def test_p3_p4():
    assert 1.09 + 0.64 + 1.645 * 0.38 == pytest.approx(2.36, abs=0.006) and 1.09 + 0.64 + sqrt(19) * 0.38 == pytest.approx(3.39, abs=0.006)
    assert (Z(1 - 0.0025), cantelli(0.0025)) == pytest.approx((2.81, 20.0), abs=0.03)
    n, h, hd, psi, c = bound((0, 1.3), (1.5, -0.8))
    assert (h, hd, psi, c) == pytest.approx((0.3, -0.8, -0.2, 0.269), abs=5e-4)
    u0 = np.array([0.5, -1.0]); u = u0 + max(0, c - n @ u0) * n
    assert u == pytest.approx([0.5, 0.269], abs=5e-4)


def test_invariance_and_error_bound():
    """Integrate d psi = -k2 psi - eps(t), d h = psi - k1 h with 0 <= eps(t) <= 0.5: h >= -eps / (k1 k2)."""
    rng = np.random.default_rng(0); dt, low = 1e-3, []
    for const in (False, True):
        h, psi = 0.1, 0.0; e = 0.5
        for i in range(15_000):
            if i % 200 == 0 and not const: e = 0.5 * rng.random()
            h, psi = h + dt * (psi - 2 * h), psi + dt * (-2 * psi - e); low.append(h)
        if const: assert h == pytest.approx(-0.125, abs=1e-4)
    assert min(low) >= -0.125 - 1e-6


def test_p6_and_cumulative():
    rank = lambda n, a: ceil(round((n + 1) * (1 - a), 9))
    assert (rank(30, 0.1), rank(30, 0.05), rank(30, 0.01)) == (28, 30, 31) and 28 / 31 == pytest.approx(0.903, abs=5e-4)
    assert 1 - 70 * 0.01 == pytest.approx(0.30) and 0.99**70 == pytest.approx(0.49, abs=0.005)
    assert 1 - 0.05 ** (1 / 30) == pytest.approx(0.095, abs=5e-4) and ceil(log(0.05) / log(0.99)) == 299
    assert 1 - 0.05 ** (1 / 300) == pytest.approx(0.010, abs=5e-4) and 1 - 0.025 ** (1 / 300) == pytest.approx(0.012, abs=5e-4)
    k = rank(200, 0.1); b = stats.beta(k, 201 - k)
    assert k == 181 and (b.mean(), b.std()) == pytest.approx((0.900, 0.021), abs=6e-4)
    assert 0.5 * sqrt(0.64 + 0.36 / 70) == pytest.approx(0.40, abs=0.005) and 0.5 / sqrt(70) == pytest.approx(0.060, abs=5e-4)
    C = 0.25 * (0.36 * np.eye(70) + 0.64); assert sqrt(C.mean()) == pytest.approx(0.5 * sqrt(0.64 + 0.36 / 70))
    assert (rank(9, 0.1), rank(19, 0.05)) == (9, 19) and rank(8, 0.1) > 8 and rank(18, 0.05) > 18
