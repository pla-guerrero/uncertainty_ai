"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.1, recomputed."""
from math import cos, exp, log, pi, radians, sqrt, tan

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.linalg import expm, logm

G = 9.81


def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)


def Exp(xi):
    X = np.zeros((4, 4)); X[:3, :3], X[:3, 3] = hat(xi[3:]), xi[:3]
    return expm(X)


def Log(T):
    X = logm(T).real
    return np.array([*X[:3, 3], X[2, 1], X[0, 2], X[1, 0]])


def Ad(T):
    A = np.zeros((6, 6)); R = T[:3, :3]
    A[:3, :3] = A[3:, 3:] = R; A[:3, 3:] = hat(T[:3, 3]) @ R
    return A


def bracket(a, b):
    return np.r_[np.cross(a[3:], b[:3]) + np.cross(a[:3], b[3:]), np.cross(a[3:], b[3:])]


XI = np.array([1.0, -2.0, 0.5, 0.4, 0.3, -0.7])
A_, B_ = np.array([0.3, -0.1, 0.2, 0.05, -0.12, 0.08]), np.array([-0.2, 0.25, 0.1, 0.10, 0.04, -0.09])


def test_group_identities():
    T = Exp(XI)
    inv = np.linalg.inv
    assert T @ Exp(A_) @ inv(T) == pytest.approx(Exp(Ad(T) @ A_), abs=1e-12)
    assert inv(T @ Exp(A_)) == pytest.approx(inv(T) @ Exp(-Ad(T) @ A_), abs=1e-12)
    T1, T2 = Exp(XI), Exp(XI[::-1] / 2)
    A = Ad(inv(T2))
    assert T1 @ Exp(A_) @ T2 @ Exp(B_) == pytest.approx(T1 @ T2 @ Exp(A @ A_) @ Exp(B_), abs=1e-12)
    R2, p2 = T2[:3, :3], T2[:3, 3]
    assert A[:3, 3:] == pytest.approx(-R2.T @ hat(p2), abs=1e-12)
    T12 = inv(T1) @ T2
    assert inv(T1 @ Exp(A_)) @ T2 @ Exp(B_) == pytest.approx(T12 @ Exp(-Ad(inv(T12)) @ A_) @ Exp(B_), abs=1e-11)


def test_bch_order():
    def rest(s, order):
        a, b = s * A_, s * B_
        x = a + b + 0.5 * bracket(a, b)
        if order == 3:
            x = x + (bracket(a, bracket(a, b)) + bracket(b, bracket(b, a))) / 12
        return np.linalg.norm(Log(Exp(a) @ Exp(b)) - x)
    assert rest(1.0, 2) / rest(0.5, 2) == pytest.approx(8, rel=0.2)
    assert rest(1.0, 3) / rest(0.5, 3) == pytest.approx(16, rel=0.3)


def test_right_jacobian_and_reset():
    w, eps = np.array([0.1, -0.2, 0.15]), 1e-6 * np.array([1.0, 2.0, -1.0])
    z = np.zeros(3)
    d = Log(np.linalg.inv(Exp(np.r_[z, w])) @ Exp(np.r_[z, w + eps]))[3:] / 1e-6
    assert d == pytest.approx((np.eye(3) - 0.5 * hat(w)) @ eps / 1e-6, abs=0.03)
    assert radians(8) == pytest.approx(0.1396, abs=5e-5) and radians(8) / 2 == pytest.approx(0.070, abs=5e-4)


def test_attitude_row():
    """One step of the true and the nominal attitude against the linear error equation."""
    z, tau = np.zeros(3), 0.1
    E = lambda w: Exp(np.r_[z, w])[:3, :3]
    R, dth, w_hat, db = E(np.array([0.3, 0.2, -0.5])), 1e-5 * np.array([1, -2, 0.5]), np.array([1.0, -2.0, 1.5]), 1e-5 * np.array([2.0, 1.0, -1.0])
    Jr = np.column_stack([Log(np.linalg.inv(Exp(np.r_[z, w_hat * tau])) @ Exp(np.r_[z, w_hat * tau + 1e-6 * e]))[3:] / 1e-6 for e in np.eye(3)])
    true, nom = R @ E(dth) @ E((w_hat - db) * tau), R @ E(w_hat * tau)
    M = np.eye(4); M[:3, :3] = nom.T @ true
    assert Log(M)[3:] == pytest.approx(E(w_hat * tau).T @ dth - Jr @ db * tau, abs=1e-9)
    acc, l = np.array([0.5, -1.0, 9.0]), np.array([0.1, 0.0, 0.15])
    for v in (acc, l):
        neglected = 0.51 * np.dot(dth, dth) * np.linalg.norm(v)          # size of the second-order term
        assert np.linalg.norm(R @ E(dth) @ v - R @ v + R @ hat(v) @ dth) < neglected


def test_worked_compounding():
    s = radians(1)
    assert s == pytest.approx(0.01745, abs=5e-6) and (10 * s) ** 2 == pytest.approx(0.0305, abs=5e-5)
    assert sqrt(2 * 0.0025 + (10 * s) ** 2) == pytest.approx(0.188, abs=5e-4) and sqrt(0.005) == pytest.approx(0.071, abs=5e-4)
    br = 10 * radians(10) ** 2 / sqrt(2)
    assert radians(10) ** 2 == pytest.approx(0.0305, abs=5e-5) and br == pytest.approx(0.215, abs=5e-4)
    assert sqrt(0.005 + br**2) == pytest.approx(0.227, abs=5e-4) and sqrt(0.005 + br**2) / sqrt(0.005) == pytest.approx(3.2, abs=0.05)
    # the bracket along the lever arm is ell * (sum of two products of angles)
    a = np.r_[np.cross([0.01, 0.02, 0.03], [10, 0, 0]), 0.01, 0.02, 0.03]
    b = np.array([0, 0, 0, 0.02, -0.01, 0.04])
    assert 0.5 * bracket(a, b)[0] == pytest.approx(0.5 * 10 * (0.02 * -0.01 + 0.03 * 0.04))


def test_p1():
    s = radians(0.5)
    assert s == pytest.approx(0.008727, abs=5e-7) and 30 * s == pytest.approx(0.262, abs=5e-4)
    assert np.cross([1, 0, 0], [0, 0, -30]) == pytest.approx([0, 30, 0]) and np.cross([0, 1, 0], [0, 0, -30]) == pytest.approx([-30, 0, 0])
    T2 = np.eye(4); T2[2, 3] = -30
    A = Ad(np.linalg.inv(T2))
    C = A @ np.diag([0.02**2] * 3 + [s**2] * 3) @ A.T
    assert C[0, 0] == pytest.approx(0.0689, abs=5e-5) and (30 * s) ** 2 == pytest.approx(0.0685, abs=5e-5)
    assert sqrt(C[0, 0]) == pytest.approx(0.263, abs=5e-4) and sqrt(C[2, 2]) == pytest.approx(0.02)
    assert C[0, 4] == pytest.approx(-0.00228, abs=5e-6) and C[0, 4] / sqrt(C[0, 0] * C[4, 4]) == pytest.approx(-0.997, abs=5e-4)
    assert sqrt(C[0, 0]) / 0.02 == pytest.approx(13, abs=0.2)


def test_conditioning():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(5, 5)); J = M @ M.T
    P, C, S = J[:3, :3], J[:3, 3:], J[3:, 3:]
    K = C @ np.linalg.inv(S)
    assert P - K @ S @ K.T == pytest.approx(np.linalg.inv(np.linalg.inv(J)[:3, :3]))


def test_p4_consistency():
    lo, hi = stats.chi2.ppf([0.025, 0.975], 150)
    assert (lo, hi) == pytest.approx((118.0, 185.8), abs=0.05) and (lo / 25, hi / 25) == pytest.approx((4.72, 7.43), abs=0.005)
    assert 25 * 8.1 == pytest.approx(202.5) and stats.chi2.sf(202.5, 150) == pytest.approx(0.003, abs=0.0005) and 8.1 / 6 == pytest.approx(1.35)
    assert stats.chi2.ppf([0.025, 0.975], 1500) / 100 == pytest.approx([13.95, 16.09], abs=0.005)
    assert np.trace(np.diag([1.9, 0.1])) == pytest.approx(2.0)


def test_common_scale_leaves_the_gain():
    Phi, H = np.array([[1, 0.5], [0, 1]]), np.array([[1.0, 0.0]])
    def run(c):
        P = np.diag([4.0, 1.0]) / c; Ks = []
        for _ in range(5):
            P = Phi @ P @ Phi.T + np.diag([0.01, 0.02]) / c
            S = H @ P @ H.T + 0.3 / c; K = P @ H.T / S; P = P - K @ S @ K.T; Ks.append(K)
        return np.array(Ks), P
    (K1, P1), (K4, P4) = run(1), run(4)
    assert K1 == pytest.approx(K4) and P1 == pytest.approx(4 * P4)


def test_ground_point():
    R = Exp(np.array([0, 0, 0, 0.05, -0.1, 0.7]))[:3, :3]
    p, r, dp, dth = np.array([3.0, -2.0, 30.0]), np.array([0.35, 0.25, -1.0]), 1e-5 * np.array([1, 2, -1.0]), 1e-6 * np.array([2.0, -1.0, 3.0])
    X = lambda p, R: p - p[2] / (R @ r)[2] * (R @ r)
    d = R @ r; lam = -p[2] / d[2]; Pi = np.eye(3) - np.outer(d, [0, 0, 1]) / d[2]
    num = X(p + dp, R @ Exp(np.r_[0, 0, 0, dth])[:3, :3]) - X(p, R)
    assert num == pytest.approx(Pi @ (dp - lam * R @ hat(r) @ dth), abs=1e-9)
    assert -30 * hat([0, 0, -1]) @ [0.1, 0.2, 0.3] == pytest.approx([-30 * 0.2, 30 * 0.1, 0])
    # tilt and bias in level flight
    bx, by = 0.05, 0.03
    assert -hat([0, 0, G]) @ [-by / G, bx / G, 0] - np.array([bx, by, 0]) == pytest.approx(np.zeros(3), abs=1e-15)


def test_tilt_limit():
    t = 0.05 / G
    assert 1000 * t == pytest.approx(5.10, abs=0.005) and t * 180 / pi == pytest.approx(0.29, abs=0.005)
    assert 30 * t == pytest.approx(0.153, abs=5e-4) and 30 * t * sqrt(2) == pytest.approx(0.216, abs=5e-4)
    assert 30 * t / 0.02 == pytest.approx(7.6, abs=0.1)
    assert 0.221 / 0.015 == pytest.approx(15, abs=0.5) and 0.082 / 0.015 == pytest.approx(5.5, abs=0.05)
    # the prior on the tilt (2 deg) hardly matters
    assert 1 / sqrt(1 + (t / radians(2)) ** 2) > 0.98


def test_unscented_and_modes():
    f = lambda x: 30 * tan(pi / 6 + x)
    s = radians(5); k = sqrt(3) * s
    assert np.degrees(k) == pytest.approx(8.66, abs=0.005)
    assert (f(k), f(-k), f(0)) == pytest.approx((24.00, 11.72, 17.32), abs=0.005)
    m = 2 / 3 * f(0) + (f(k) + f(-k)) / 6
    second = lambda s: 30 * tan(pi / 6) / cos(pi / 6) ** 2 * s**2
    assert m == pytest.approx(17.50, abs=0.005) and m - f(0) == pytest.approx(0.180, abs=5e-4)
    assert second(s) == pytest.approx(0.176, abs=5e-4) and s**2 == pytest.approx(0.00762, abs=5e-6) and second(radians(0.5)) == pytest.approx(0.002, abs=5e-4)
    odds = exp(-(6**2) / 200 + 10**2 / 200)
    p = odds / (1 + odds)
    assert log(odds) == pytest.approx(0.32) and odds == pytest.approx(1.38, abs=0.005) and p == pytest.approx(0.579, abs=5e-4)
    assert 8 * (2 * p - 1) == pytest.approx(1.27, abs=0.005) and 16 * sqrt(p * (1 - p)) == pytest.approx(7.90, abs=0.005)


def test_c1_slow_error():
    frac = integrate.dblquad(lambda a, b: exp(-abs(a - b)), 0, 1, 0, 1)[0]
    assert frac == pytest.approx(2 / exp(1), abs=1e-4) and 2 / exp(1) == pytest.approx(0.736, abs=5e-4)
    var = 0.9 * 0.0004 * frac + 0.1 * 0.0004 / 300
    assert var == pytest.approx(2.65e-4, abs=5e-7) and sqrt(var) == pytest.approx(0.0163, abs=5e-5)
    assert 0.02 / sqrt(300) == pytest.approx(0.0012, abs=5e-5) and sqrt(var) / (0.02 / sqrt(300)) == pytest.approx(14, abs=0.2)
    assert 1 - sqrt(var) / 0.02 == pytest.approx(0.19, abs=0.005)


def test_c2_trigger():
    px = 5 * 0.005 / 0.015
    assert px == pytest.approx(1.67, abs=0.005) and px * 0.05 == pytest.approx(0.083, abs=5e-4)
    gain = 0.40 * 480 / (pi * 0.6)
    assert gain == pytest.approx(101.86, abs=0.005) and gain * px * 0.05 == pytest.approx(8.5, abs=0.05)
    assert gain * px * 0.05 / 1.5 == pytest.approx(5.7, abs=0.1)
    tol = 0.00147 / 0.05
    assert tol == pytest.approx(0.029, abs=5e-4) and 1000 * tol * 0.015 == pytest.approx(0.44, abs=0.005) and 1000 * tol * 0.015 / 5 == pytest.approx(0.09, abs=0.005)


def test_c3_log_score():
    loss = lambda c: 7.5 * (c - 1 - log(c))
    assert loss(4) == pytest.approx(12.1, abs=0.05) and loss(0.25) == pytest.approx(4.8, abs=0.05)
    assert 2 * stats.norm.cdf(0.98) - 1 == pytest.approx(0.67, abs=0.005)
