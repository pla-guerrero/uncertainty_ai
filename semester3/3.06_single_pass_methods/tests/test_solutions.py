"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 3.6 that does not come from a
trained network, recomputed without importing the lab. Lab numbers are checked in test_lab.py."""
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from scipy.special import gammaln

Z = np.linspace(-12, 12, 6001)
WZ = stats.norm.pdf(Z) * (Z[1] - Z[0])


def terms(u, a, b):
    return b / (a - 1), b / (u * (a - 1))


def nll(y, g, u, a, b):
    om = 2 * b * (1 + u)
    return 0.5 * np.log(pi / u) - a * np.log(om) + (a + 0.5) * np.log(u * (y - g) ** 2 + om) + gammaln(a) - gammaln(a + 0.5)


def kl_best(a):
    """min over the scale of KL(N(0,1) || Student-t with 2a degrees of freedom)."""
    f = lambda ls: -(WZ * stats.t.logpdf(Z, 2 * a, 0, np.exp(ls))).sum()
    return optimize.minimize_scalar(f, bounds=(-2, 1), method="bounded", options=dict(xatol=1e-9)).fun - 0.5 * log(2 * pi * exp(1))


def alpha_star(lr):
    return optimize.minimize_scalar(lambda a: kl_best(a) + lr * a, bounds=(1, 60), method="bounded").x


def end_point(u0, b0, ca=1.0):
    inv = log(u0) + u0 + log(b0)
    return inv, optimize.brentq(lambda u: log(u) + u + log(ca * u / (1 + u)) - inv, 1e-9, 50)


def test_result1_density_by_double_integration():
    g, u, a, b = 1.0, 0.5, 2.5, 0.3                                       # P1
    for y in (-0.5, 1.0, 2.2):
        inner = lambda s2: integrate.quad(lambda m: stats.norm.pdf(y, m, sqrt(s2)) * stats.norm.pdf(m, g, sqrt(s2 / u)), g - 12 * sqrt(s2 / u), g + 12 * sqrt(s2 / u), points=[g, min(max(y, g - 11 * sqrt(s2 / u)), g + 11 * sqrt(s2 / u))])[0]
        p = integrate.quad(lambda s2: inner(s2) * stats.invgamma.pdf(s2, a, scale=b), 1e-4, 60, limit=300, points=[0.05, 0.3, 2])[0]
        c = b * (1 + u) / (u * a)
        assert p == pytest.approx(stats.t.pdf(y, 2 * a, g, sqrt(c)), rel=2e-3)
        assert exp(-nll(y, g, u, a, b)) == pytest.approx(stats.t.pdf(y, 2 * a, g, sqrt(c)), rel=1e-10)


def test_p1():
    al, ep = terms(0.5, 2.5, 0.3)
    c = 0.3 * 1.5 / (0.5 * 2.5)
    assert (al, ep, al + ep, c, c * 5 / 3) == pytest.approx((0.2, 0.4, 0.6, 0.36, 0.6))
    b2 = 0.9 * 4 / 5
    assert c * 2.5 == pytest.approx(0.9) and b2 == pytest.approx(0.72)
    assert terms(4, 2.5, b2) == pytest.approx((0.48, 0.12))
    assert ep / 0.6 == pytest.approx(2 / 3) and 0.12 / 0.6 == pytest.approx(1 / 5)
    y = np.linspace(-5, 5, 11)
    assert np.allclose(nll(y, 1, 0.5, 2.5, 0.3), nll(y, 1, 4, 2.5, 0.72))


def test_p3_pairs():
    assert 1 / 0.8 - 1 == pytest.approx(0.25)
    u, a, b = 2.0, 6.0, 5.0
    rng = np.random.default_rng(0)
    s2 = stats.invgamma.rvs(a, scale=b, size=400_000, random_state=rng)
    m = np.sqrt(s2 / u) * rng.standard_normal(s2.size)
    y = m + np.sqrt(s2) * rng.standard_normal((2, s2.size))
    assert np.corrcoef(y)[0, 1] == pytest.approx(1 / (1 + u), abs=0.01)
    # variance of mu left after two observations, averaged over the data: E[sigma^2] / (upsilon + 2)
    post_mean = y.sum(0) / (u + 2)
    assert np.mean((m - post_mean) ** 2) == pytest.approx(b / (a - 1) / (u + 2), rel=0.02)


def test_result3_conservation_and_rate():
    # gradients of the loss in log c and the chain rule used in the derivation
    u, a, b, y, h = 0.7, 2.5, 1.3, 0.9, 1e-6
    d_lb = (nll(y, 0, u, a, b * exp(h)) - nll(y, 0, u, a, b * exp(-h))) / (2 * h)
    d_lu = (nll(y, 0, u * exp(h), a, b) - nll(y, 0, u * exp(-h), a, b)) / (2 * h)
    assert d_lu == pytest.approx(-d_lb / (1 + u), rel=1e-6)
    # late stage with the regulariser: (1 + u + 1/(1+u)) dlog u/dt = -2 lr u (1+u)  gives d(1/u)/dt -> lr
    lr = 0.02
    s = integrate.solve_ivp(lambda t, p: [-2 * lr * exp(p[0]) * (1 + exp(p[0])) / (1 + exp(p[0]) + 1 / (1 + exp(p[0])))], (0, 2e5), [log(0.5)], rtol=1e-9, t_eval=[1e5, 2e5])
    inv = np.exp(-s.y[0])
    assert (inv[1] - inv[0]) / 1e5 == pytest.approx(lr, rel=0.01)


def test_worked_example_and_p4():
    inv, u = end_point(0.5, 1)
    assert inv == pytest.approx(-0.193, abs=5e-4) and u == pytest.approx(0.814, abs=5e-4) and 1 / (1 + u) == pytest.approx(0.55, abs=2e-3)
    inv, u = end_point(2, 1)
    assert inv == pytest.approx(2.693, abs=5e-4) and u == pytest.approx(2.250, abs=5e-4) and 1 / (1 + u) == pytest.approx(0.31, abs=3e-3)
    a, b, v = 2 + 50, 1 + 50, 0.1 + 100
    assert (a, b, v) == (52, 51, 100.1)
    al, ep = terms(v, a, b)
    assert al == pytest.approx(1.0) and ep == pytest.approx(0.00999, abs=5e-6) and ep / (al + ep) == pytest.approx(0.01, abs=2e-4)
    inv, u = end_point(1, 2)
    assert inv == pytest.approx(1.693, abs=5e-4) and u == pytest.approx(1.659, abs=5e-4) and 1 / (1 + u) == pytest.approx(0.376, abs=5e-4)
    assert (log(u), log(u / (1 + u))) == pytest.approx((0.506, -0.472), abs=6e-4)
    inv, u = end_point(0.2, 2)
    assert inv == pytest.approx(-0.716, abs=5e-4) and u == pytest.approx(0.649, abs=5e-4) and 1 / (1 + u) == pytest.approx(0.606, abs=1e-3)
    assert (log(0.2), log(2), log(u), log(u / (1 + u))) == pytest.approx((-1.609, 0.693, -0.432, -0.932), abs=8e-4)
    assert end_point(1, 0.5)[1] == pytest.approx(1.0)
    assert 0.01 * 0.16 * 1000 == pytest.approx(1.6)


def test_result4_alpha_star():
    assert 0.2 * sqrt(2 / pi) == pytest.approx(0.160, abs=5e-4)
    assert alpha_star(0.0016) == pytest.approx(5.4, abs=0.05) and alpha_star(0.016) == pytest.approx(2.2, abs=0.05)
    assert (3 / (8 * 0.0016)) ** (1 / 3) == pytest.approx(6.2, abs=0.05)
    assert kl_best(60) * 16 * 60**2 / 3 == pytest.approx(1, abs=0.06), "leading term 3/(16 alpha^2)"
    a = np.linspace(1, 12, 45)
    k = np.array([kl_best(x) for x in a])
    assert (np.diff(k) < 0).all() and (np.diff(k, 2) > 0).all(), "decreasing and convex on the grid: one minimiser"
    slope = -(kl_best(1.001) - kl_best(1)) / 1e-3
    assert slope == pytest.approx(0.104, abs=1e-3)
    assert alpha_star(0.11) < 1.001


def test_result5_expected_loss_sees_only_the_mean():
    rng = np.random.default_rng(1)
    loss = rng.normal(size=(7, 3))                                       # 7 candidate outputs Q, 3 outcomes, arbitrary loss
    P = rng.dirichlet([0.5, 1, 2], size=50)
    full = np.mean([loss @ p for p in P], axis=0)
    assert np.allclose(full, loss @ P.mean(0))


def test_result6_bounds_and_p6():
    assert 0.1**3 == pytest.approx(0.001) and 1.9**3 == pytest.approx(6.859)
    d = 2 * sqrt(log(2 * 1000 / 0.04))
    assert d == pytest.approx(6.6, abs=0.05) and d / 0.1**3 == pytest.approx(6579, abs=1)
    assert 0.5**4 == 0.0625 and 1.5**4 == pytest.approx(5.06, abs=5e-3)
    d = sqrt(log(2 * 400 / 0.01))
    assert 2 * 400 / 0.01 == pytest.approx(80_000) and d == pytest.approx(3.36, abs=5e-3) and d / 0.0625 == pytest.approx(53.8, abs=0.05)
    rng = np.random.default_rng(2)
    X, xs = rng.normal(size=(40, 3)), np.array([[4.0, 1, 0]])
    blocks = []
    for _ in range(3):
        A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        blocks.append((A / np.linalg.norm(A, 2) * sqrt(0.6), rng.normal(size=3), B / np.linalg.norm(B, 2) * sqrt(0.6)))

    def h(x):
        for A, a, B in blocks:
            x = x + np.maximum(x @ A + a, 0) @ B
        return x
    dx, dh = np.linalg.norm(X - xs, axis=1), np.linalg.norm(h(X) - h(xs), axis=1)
    assert (dh >= 0.4**3 * dx).all() and (dh <= 1.6**3 * dx).all()
    k = lambda p, q: np.exp(-((p[:, None] - q[None]) ** 2).sum(-1) / 2)
    s2 = 0.3
    var = 1 - k(h(xs), h(X)) @ np.linalg.solve(k(h(X), h(X)) + s2 * np.eye(40), k(h(X), h(xs)))
    assert 1 >= var[0, 0] >= 1 - (k(h(xs), h(X)) ** 2).sum() / s2 >= 1 - 40 / s2 * exp(-(0.4**6) * dx.min() ** 2)


def test_p5_c1_c2():
    assert 0.2**2 + 0.25**2 == pytest.approx(0.1025)
    assert sqrt(3) == pytest.approx(1.73, abs=5e-3) and 0.153 / sqrt(3) == pytest.approx(0.088, abs=5e-4)
    assert 0.153 * sqrt(2) == pytest.approx(0.216, abs=5e-4) and 0.05 * sqrt(2) == pytest.approx(0.07, abs=1e-3)
    v1, v2 = 1 + 2 / 16, 3 / 11 + 30 / 11 / 16
    assert (v1, sqrt(v1)) == pytest.approx((1.125, 1.06), abs=2e-3)
    assert (3 / 11, 30 / 11, v2, sqrt(v2)) == pytest.approx((0.273, 2.727, 0.443, 0.67), abs=5e-3)


def test_c3_band_depth_error():
    from uqcourse.simulator import fld
    for r, refl, err in ((0.40, 152.79, 1.02), (0.10, 38.20, 0.25), (0.50, 190.99, 1.27)):
        F, E = 1.5, 1200.0
        Lo, Li = r * E / pi + F, r * 0.404 * E / pi + F
        assert Lo - F == pytest.approx(refl, abs=5e-3)
        assert fld(Li, Lo, 0.40 * E, E) - F == pytest.approx(err, abs=6e-3)
        assert 0.004 * (Lo - F) / 0.6 == pytest.approx(fld(Li, Lo, 0.40 * E, E) - F)
    assert 254.6 * 0.004 == pytest.approx(1.02, abs=5e-3) and 0.004 / 0.40 == pytest.approx(0.01)
    assert 0.010 * 191 / 0.6 == pytest.approx(3.2, abs=0.05), "largest correction in the lab's training range"
    mean_shift = 0.004 * 1200 * 0.3 / pi / 0.6                            # r uniform on [0.1, 0.5]
    assert mean_shift == pytest.approx(0.76, abs=5e-3)
    assert mean_shift / 3 == pytest.approx(0.25, abs=6e-3), "P(F + shift > 3) for F uniform on [0, 3]"
