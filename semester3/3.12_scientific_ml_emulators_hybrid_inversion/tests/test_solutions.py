"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.12, recomputed."""
from math import ceil, exp, pi, sqrt

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from uqcourse.simulator import Scene

L_IN, L_OUT = Scene().radiances()
G = np.array([1 / 0.6, -0.4 / 0.6])
SD = np.sqrt(150 * np.array([L_IN, L_OUT]) + 16) / 300 / 10
U_EPS = sqrt(np.sum((G * SD) ** 2))
cover = lambda stated, actual: 2 * norm.cdf(1.96 * stated / actual) - 1


def spd(rng, n, scale=1.0):
    A = rng.standard_normal((n, n))
    return scale * (A @ A.T + 0.1 * np.eye(n))


def test_two_band_worked_example():
    assert SD == pytest.approx([0.0323, 0.0507], abs=0.0001) and U_EPS == pytest.approx(0.0636, abs=0.0001)
    u = lambda s, rho: s * sqrt(G[0] ** 2 + G[1] ** 2 + 2 * rho * G[0] * G[1])
    assert [u(0.05, r) for r in (1, 0, -1)] == pytest.approx([0.050, 0.090, 0.117], abs=0.0005)
    tot = sqrt(U_EPS**2 + u(0.05, 0) ** 2)
    assert u(0.05, 0) == pytest.approx(0.0898, abs=0.0001) and tot == pytest.approx(0.110, abs=0.0005) and cover(U_EPS, tot) == pytest.approx(0.74, abs=0.005)
    assert U_EPS / sqrt(1000) == pytest.approx(0.0020, abs=0.00005) and tot / sqrt(1000) == pytest.approx(0.0035, abs=0.00005)
    assert sqrt(u(0.05, 0) ** 2 + U_EPS**2 / 1000) / (tot / sqrt(1000)) == pytest.approx(26, abs=0.5)
    s = 0.03 / u(1, 0)
    assert s == pytest.approx(0.017, abs=0.0005) and s / L_IN == pytest.approx(0.00027, abs=0.000005)
    assert 0.05 / L_IN == pytest.approx(0.0008, abs=0.00001) and 0.05 / L_OUT == pytest.approx(0.0003, abs=0.00003)
    assert sqrt(1 + 0.2**2) - 1 < 0.02


def test_result1_general_gain_and_naive():
    rng = np.random.default_rng(1)
    for _ in range(20):
        K, Sa, Se, Sem = rng.standard_normal((6, 3)), spd(rng, 3), spd(rng, 6, 0.2), spd(rng, 6, 0.3)
        C, inv = Se + Sem, np.linalg.inv
        P = lambda g, c: (g @ K - np.eye(3)) @ Sa @ (g @ K - np.eye(3)).T + g @ c @ g.T
        S = inv(K.T @ inv(C) @ K + inv(Sa)); g = S @ K.T @ inv(C)
        M = K @ Sa @ K.T + C
        assert np.allclose(g, Sa @ K.T @ inv(M)) and np.allclose(P(g, C), S)
        other = g + 0.3 * rng.standard_normal(g.shape)
        assert np.allclose(P(other, C), (other - g) @ M @ (other - g).T + S)
        assert np.linalg.eigvalsh(P(other, C) - S).min() > -1e-10
        Sn = inv(K.T @ inv(Se) @ K + inv(Sa)); gn = Sn @ K.T @ inv(Se)
        assert np.allclose(P(gn, C), Sn + gn @ Sem @ gn.T)
        # Result 6: J_min = r' M^-1 r, and the ordering of the non-centrality
        r = rng.standard_normal(6); x = g @ r
        assert (r - K @ x) @ inv(C) @ (r - K @ x) + x @ inv(Sa) @ x == pytest.approx(r @ inv(M) @ r)
        assert r @ inv(M) @ r <= r @ inv(K @ Sa @ K.T + Se) @ r


def test_square_case_ignores_the_covariance():
    K = np.array([[0.4 * 1200 / pi, 1], [1200 / pi, 1]])
    for C in (np.eye(2), np.array([[2.0, 0.9], [0.9, 1.0]])):
        g = np.linalg.inv(K.T @ np.linalg.inv(C) @ K) @ K.T @ np.linalg.inv(C)
        assert g[1] == pytest.approx(G, rel=1e-6)


def test_result2_displacement_and_bound():
    rng = np.random.default_rng(2)
    B, Se = rng.standard_normal((4, 6)), spd(rng, 6)
    for _ in range(20):
        v, dlog = np.exp(rng.normal(0, 2, 4)), rng.standard_normal(4)
        C = Se + np.einsum("j,ja,jb->ab", v, B, B)
        t = np.trace(np.linalg.solve(C, np.einsum("j,ja,jb->ab", v * dlog, B, B)))
        assert abs(t) <= np.abs(dlog).sum()
        for vj, b in zip(v, B):
            assert vj * b @ np.linalg.solve(C, b) < 1
    H, t, g = spd(rng, 3), rng.standard_normal(3), rng.standard_normal(3)          # J = x'Hx/... minimiser with and without a linear term
    with_log, without = np.linalg.solve(H, -g - t), np.linalg.solve(H, -g)
    assert without - with_log == pytest.approx(0.5 * np.linalg.inv(H / 2) @ t) and t @ np.linalg.inv(H) @ t > 0


def test_result4_identity_and_p5():
    kappa = lambda z: 2 + 1.5 * np.sin(4 * pi * z)
    tau = lambda z: 2 * z + 1.5 * (1 - np.cos(4 * pi * z)) / (4 * pi)
    assert tau(1.0) == pytest.approx(2.0)
    T = lambda z: np.exp(-tau(z))
    uh = lambda z: T(z) * np.exp(0.3 * z)
    err = uh(1.0) - T(1.0)
    assert err / T(1.0) == pytest.approx(0.35, abs=0.001) and T(1.0) == pytest.approx(0.135, abs=0.0005) and err == pytest.approx(0.0473, abs=0.00005)
    rho = lambda z: (uh(z + 1e-6) - uh(z - 1e-6)) / 2e-6 + kappa(z) * uh(z)
    assert rho(0.37) == pytest.approx(0.3 * uh(0.37), rel=1e-5)
    assert integrate.quad(lambda s: T(1.0) / T(s) * 0.3 * uh(s), 0, 1)[0] == pytest.approx(err, rel=1e-6)
    assert err <= integrate.quad(lambda s: 0.3 * uh(s), 0, 1)[0]
    assert err / 3 == pytest.approx(0.016, abs=0.0005)


def test_result5_operator_is_undetermined():
    rng = np.random.default_rng(3)
    A, Gop = rng.standard_normal((10, 4)), rng.standard_normal((10, 10))              # 4 training inputs on a grid of 10
    Q = np.linalg.qr(A)[0]
    H = rng.standard_normal((10, 10)) @ (np.eye(10) - Q @ Q.T)
    new = rng.standard_normal(10)
    assert np.allclose((Gop + H) @ A, Gop @ A) and not np.allclose((Gop + H) @ new, Gop @ new)
    assert np.allclose(H @ new, H @ (new - Q @ Q.T @ new))


def test_p1():
    em = 0.030 * np.linalg.norm(G)
    tot = sqrt(U_EPS**2 + em**2)
    assert np.linalg.norm(G) == pytest.approx(1.795, abs=0.0005) and em == pytest.approx(0.0539, abs=0.0001) and tot == pytest.approx(0.0834, abs=0.0001)
    assert cover(U_EPS, tot) == pytest.approx(0.865, abs=0.001)
    mean = sqrt((U_EPS / 10) ** 2 + em**2)
    assert mean == pytest.approx(0.0542, abs=0.0001) and tot / 10 == pytest.approx(0.0083, abs=0.00005) and mean / (tot / 10) == pytest.approx(6.5, abs=0.05)
    assert 0.030 * G.sum() == pytest.approx(0.030)


def test_p3():
    n, c = np.array([0.0009, 0.0025]), np.array([0.0045, 0.0025])
    assert 0.03**2 + 0.06**2 == pytest.approx(c[0])
    w = (1 / n) / (1 / n).sum()
    assert 1 / n == pytest.approx([1111, 400], abs=0.5) and w == pytest.approx([0.735, 0.265], abs=0.0005)
    assert (1 / n).sum() ** -0.5 == pytest.approx(0.0257, abs=0.00005) and sqrt(w**2 @ c) == pytest.approx(0.0511, abs=0.00005)
    v = (1 / c) / (1 / c).sum()
    assert v == pytest.approx([0.357, 0.643], abs=0.0005) and (1 / c).sum() == pytest.approx(622, abs=0.5) and (1 / c).sum() ** -0.5 == pytest.approx(0.0401, abs=0.00005)


def test_p4():
    t, s2 = 20 * 2 * 0.5, 0.25 / 20
    assert t == 20 and sqrt(s2) == pytest.approx(0.112, abs=0.0005) and 0.5 * s2 * t == pytest.approx(0.125)
    assert 0.5 * s2 * t / sqrt(s2) == pytest.approx(1.12, abs=0.005)
    assert 0.5 * 0.5**2 / (1 + 2 * 0.5**2 * 0.5**2) == pytest.approx(0.111, abs=0.0005)
    assert 0.5 * 0.11 == pytest.approx(0.055) and 1.12 / 0.055 == pytest.approx(20, abs=0.5)


def test_p6():
    d = lambda c: 0.05 * sqrt(2 * (1 - c))
    assert d(0.99) == pytest.approx(0.0071, abs=0.00005) and d(0.5) == pytest.approx(0.050)
    assert U_EPS * sqrt(2 / 1000) == pytest.approx(0.0028, abs=0.00005)
    rng = np.random.default_rng(4)
    K, C, D = rng.standard_normal((3, 3)), spd(rng, 3), rng.standard_normal(3)
    nc = [D @ np.linalg.solve(s * K @ K.T + C, D) for s in (1, 1e3, 1e6, 1e9)]
    assert nc == sorted(nc, reverse=True) and nc[-1] < 1e-5


def test_cumulative():
    A, B = L_IN / 0.6, 0.4 * L_OUT / 0.6
    assert A - B == pytest.approx(1.5) and (A + B) / 2 == pytest.approx(103.61, abs=0.01)
    assert (A + B) / 2 * 0.001 == pytest.approx(0.104, abs=0.0005) and 0.104 / 1.5 == pytest.approx(0.07, abs=0.001) and 1.5 * 0.001 == pytest.approx(0.0015)
    bias = 0.0092 * 30
    assert bias == pytest.approx(0.28, abs=0.005) and bias / U_EPS == pytest.approx(4.3, abs=0.05)
    assert ceil(20 * 0.9 - 1e-12) == 18 and 18 / 20 == 0.9
