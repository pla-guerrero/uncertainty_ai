"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.9, recomputed."""
from math import ceil, comb, factorial, sqrt

import numpy as np
import pytest

from uqcourse.simulator import Scene

SC = Scene()
L_IN, L_OUT = SC.radiances()
A, B = L_IN / 0.6, 0.4 * L_OUT / 0.6


def coalitions(k):
    return ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(float)


def kernel(k):
    s = coalitions(k).sum(axis=1).astype(int)
    p = np.array([0 if t in (0, k) else 1 / (comb(k, t) * t * (k - t)) for t in range(k + 1)])[s]
    return p / p.sum()


def shapley(v):
    k = int(np.log2(len(v)))
    out = np.zeros(k)
    for i in range(k):
        for m in range(2**k):
            if not m >> i & 1:
                s = bin(m).count("1")
                out[i] += factorial(s) * factorial(k - s - 1) / factorial(k) * (v[m + 2**i] - v[m])
    return out


def harmonic(k):
    return sum(1 / j for j in range(1, k))


def omega(v, paired=False):
    k = int(np.log2(len(v)))
    Z, p = coalitions(k), kernel(k)
    r = v - Z @ shapley(v)
    W = Z - Z.mean(axis=1, keepdims=True)
    if paired:
        return 2 * harmonic(k) ** 2 * np.einsum("m,mi,mj->ij", p * (r - r[::-1]) ** 2, W, W)     # reversal is the complement
    return 4 * harmonic(k) ** 2 * np.einsum("m,mi,mj->ij", p * r**2, W, W)


def shares(J, S):
    return J * (S @ J)


def modes(uc, ud):
    a, c = uc**2 + ud**2 / 4, uc**2 - ud**2 / 4
    return np.array([[a, c], [c, a]])


@pytest.mark.parametrize("k", [2, 3, 5, 7])
def test_result1_kernel_regression_is_shapley(k):
    rng = np.random.default_rng(k)
    v = rng.standard_normal(2**k); v[0] = 0
    Z, p, P = coalitions(k), kernel(k), np.eye(k) - 1 / k
    A_ = Z.T @ (Z * p[:, None])
    assert P @ A_ @ P == pytest.approx(P / (2 * harmonic(k)), abs=1e-12)
    assert 2 * (A_[0, 0] - A_[0, 1]) == pytest.approx(1 / harmonic(k))
    assert v[-1] / k + 2 * harmonic(k) * P @ (Z.T @ (p * v)) == pytest.approx(shapley(v), abs=1e-12)


def test_result2_by_simulation():
    rng = np.random.default_rng(0)
    k, M, reps = 4, 400, 4000
    v = rng.standard_normal(16); v[0] = 0
    Z, W = coalitions(k), coalitions(k) - coalitions(k).mean(axis=1, keepdims=True)
    for paired in (False, True):
        half = rng.choice(16, size=(reps, M // (2 if paired else 1)), p=kernel(k))
        idx = np.concatenate([half, 15 - half], axis=1) if paired else half
        w, y = W[idx], v[idx] - Z[idx].sum(axis=2) * v[-1] / k
        eta = np.einsum("rij,rj->ri", np.linalg.pinv(np.einsum("rmi,rmj->rij", w, w)), np.einsum("rmi,rm->ri", w, y))
        emp = M * np.cov(eta.T)
        assert np.diag(emp) == pytest.approx(np.diag(omega(v, paired)), rel=0.12)


def test_result3_pairs_are_exact_for_pair_interactions():
    rng = np.random.default_rng(1)
    k, Z = 5, coalitions(5)
    Q = np.triu(rng.standard_normal((k, k)))
    v = np.einsum("mi,ij,mj->m", Z, Q, Z)
    r = v - Z @ shapley(v)
    assert r == pytest.approx(r[::-1], abs=1e-12)
    assert np.abs(omega(v, True)).max() < 1e-20 < np.abs(omega(v)).max()
    assert np.abs(omega(Z @ rng.standard_normal(k))).max() < 1e-25


def test_p1():
    v = np.array([0, 0, 0, 1, 0, 0, 0, 1.0])                # bits: player 1 lowest
    assert harmonic(3) == 1.5 and kernel(3)[1:7] == pytest.approx(1 / 6)
    phi = shapley(v)
    assert phi == pytest.approx([0.5, 0.5, 0])
    r = v - coalitions(3) @ phi
    assert [r[1], r[2], r[4], r[3], r[5], r[6]] == pytest.approx([-0.5, -0.5, 0, 0, -0.5, -0.5])
    O = omega(v)
    assert (O[0, 0], O[2, 2]) == pytest.approx((5 / 12, 1 / 6)) and (round(5 / 12, 3), round(1 / 6, 3)) == (0.417, 0.167)
    assert (sqrt(O[0, 0]) / 10, sqrt(O[2, 2]) / 10) == pytest.approx((0.065, 0.041), abs=0.0005)
    Z, p, P = coalitions(3), kernel(3), np.eye(3) - 1 / 3
    zv = Z * v[:, None]
    C = (zv.T * p) @ zv - np.outer(p @ zv, p @ zv)
    known = 9 * P @ C @ P
    assert known[0, 0] == pytest.approx(5 / 36) and known[0, 0] == pytest.approx(0.139, abs=0.0005)
    assert known[0, 0] / O[0, 0] == pytest.approx(1 / 3)
    assert np.abs(omega(v, True)).max() < 1e-20


def test_result4_identities():
    rng = np.random.default_rng(3)
    k = 4
    J, L = rng.standard_normal(k), rng.standard_normal((k, k))
    S = L @ L.T
    on = np.array([J[m] @ S[np.ix_(m, m)] @ J[m] for m in coalitions(k).astype(bool)])
    s = shares(J, S)
    assert s == pytest.approx(shapley(on)) and s.sum() == pytest.approx(J @ S @ J)
    assert np.all(np.sign(s) == np.sign(J) * np.sign(S @ J))
    for i in range(k):
        D = np.ones(k); D[i] = 1 + 1e-6
        up = J @ (S * np.outer(D, D)) @ J
        assert (up - J @ S @ J) / 1e-6 / 2 == pytest.approx(s[i], rel=1e-4, abs=1e-4)


def test_two_radiances():
    assert (A, B) == pytest.approx((104.36, 102.86), abs=0.005)
    J, S = np.array([A, -B]), modes(0.02, 0.0015)
    V = J @ S @ J
    assert sqrt(V) == pytest.approx(0.158, abs=0.0005) and S[0, 1] / S[0, 0] == pytest.approx(0.99719, abs=5e-6)
    assert shares(J, S) / V == pytest.approx([2.98, -1.98], abs=0.006)
    assert 2 * 1.9848 == pytest.approx(3.97, abs=0.005) and B**2 * S[0, 0] / V == pytest.approx(169, abs=0.5)
    g = S @ J
    ex = np.array([0, g[0] ** 2 / S[0, 0], g[1] ** 2 / S[1, 1], V])
    assert shapley(ex) / V == pytest.approx([0.514, 0.486], abs=0.0005)
    c, d = (1.5 * 0.02) ** 2, ((A + B) / 2 * 0.0015) ** 2
    assert np.array([c, d]) / V == pytest.approx([0.036, 0.964], abs=0.0005)


def test_p3():
    J, S = np.array([A, -B]), modes(0.01, 0.005)
    V, s = J @ S @ J, shares(J, S)
    assert (S[0, 0], S[0, 1], S[0, 1] / S[0, 0]) == pytest.approx((1.0625e-4, 0.9375e-4, 0.882), abs=5e-4)
    assert (V, sqrt(V)) == pytest.approx((0.2686, 0.518), abs=0.0005)
    assert s == pytest.approx([0.1508, 0.1178], abs=5e-5) and s / V == pytest.approx([0.561, 0.439], abs=0.0006)
    q = (1 - B / A) / (1 + B / A)
    assert (B / A, q) == pytest.approx((0.9856, 0.00724), abs=5e-5)
    ud = 2 * 0.02 * sqrt(q)
    assert ud == pytest.approx(0.0034, abs=5e-6)
    assert shares(J, modes(0.02, ud))[1] == pytest.approx(0, abs=1e-9)
    diff = ((A + B) / 2 * ud) ** 2
    assert diff / (diff + 0.03**2) == pytest.approx(0.993, abs=0.0005)


def test_p4_and_section7():
    V, d = np.array([[0.04, -0.03], [-0.03, 0.04]]), np.array([1, 0.5])
    K = V * np.outer(d, d)
    assert K == pytest.approx(np.array([[0.04, -0.015], [-0.015, 0.01]]))
    assert np.sqrt(np.diag(K)) == pytest.approx([0.2, 0.1]) and sqrt(K.sum()) == pytest.approx(0.141, abs=0.0005)
    assert K.sum(axis=1) == pytest.approx([0.025, -0.005]) and K.sum(axis=1) / K.sum() == pytest.approx([1.25, -0.25])
    f = lambda t: 0.04 - 0.06 * t + 0.04 * t**2
    assert f(0.5) == pytest.approx(0.02) and f(0.75) == pytest.approx(0.0175) and f(0.75) < min(f(0.7), f(0.8))


def test_p5():
    v = np.zeros(8); v[-1] = 1
    assert shapley(v) == pytest.approx(1 / 3)
    O, Op = omega(v)[0, 0], omega(v, True)[0, 0]
    assert (O, Op, O / Op) == pytest.approx((5 / 9, 1 / 9, 5)) and (round(O, 3), round(Op, 3)) == (0.556, 0.111)


def test_p6():
    a, b, C = 0.0539, 0.164, 65536
    assert sqrt(a**2 / 256 + b**2 / 256) == pytest.approx(0.0108, abs=5e-5)
    assert b**2 / (a**2 + b**2) == pytest.approx(0.90, abs=0.005)
    ratio = (a / b) ** 2
    M = sqrt(ratio * C)
    assert (ratio, M, C / M) == pytest.approx((0.108, 84, 780), rel=0.005)
    best = sqrt(a**2 / M + b**2 * M / C)
    assert best == pytest.approx(0.0083, abs=5e-5) and 1 - best / 0.0108 == pytest.approx(0.23, abs=0.02)


def test_cumulative_and_worked_example():
    G = 0.4 * 480 / np.pi / 0.6
    assert G == pytest.approx(101.86, abs=0.005) and 254.6 * 0.40 == pytest.approx(101.86, abs=0.05)
    assert 0.028 / G == pytest.approx(2.7e-4, abs=5e-6) and 0.00147 * G == pytest.approx(0.15, abs=0.0005)
    assert ceil(20 * 0.9) == 18 and 18 / 20 == 0.9 and ceil(9 * 0.9) == 9
    assert 0.54 * 0.15 == pytest.approx(0.08, abs=0.002) and 0.030 / (0.54 * 0.15) * 60 == pytest.approx(22, abs=0.5)
    # C3: Ishigami, x3
    V1, V2, V13 = 0.5 * (1 + 0.1 * np.pi**4 / 5) ** 2, 49 / 8, 8 * 0.01 * np.pi**8 / 225
    assert V13 / (V1 + V2 + V13) == pytest.approx(0.24, abs=0.005)
