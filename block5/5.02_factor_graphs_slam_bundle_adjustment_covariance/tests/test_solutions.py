"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.2, recomputed."""
from math import sqrt

import numpy as np
import pytest

SF = 0.3 / 2000


def marg(L, keep):
    drop = np.setdiff1d(np.arange(len(L)), keep)
    return L[np.ix_(keep, keep)] - L[np.ix_(keep, drop)] @ np.linalg.solve(L[np.ix_(drop, drop)], L[np.ix_(drop, keep)])


def test_worked_example():
    L = np.array([[1 / 9 + 1 / 4, -1 / 4], [-1 / 4, 1 / 4]])
    S = np.linalg.inv(L)
    assert L[1, 1] ** -0.5 == 2
    assert marg(L, [1])[0, 0] == pytest.approx(1 / 13) and sqrt(S[1, 1]) == pytest.approx(3.61, abs=0.005)
    assert marg(L, [0])[0, 0] == pytest.approx(1 / 9) and L[0, 0] == pytest.approx(13 / 36)
    free = L - np.diag([1 / 9, 0])
    assert free @ [1, 1] == pytest.approx([0, 0])


def test_p1():
    L = np.array([[1 / 9 + 1 / 2, -1 / 4, -1 / 4], [-1 / 4, 1 / 4, 0], [-1 / 4, 0, 1 / 4]])
    S = np.linalg.inv(L)
    assert L[0, 0] == pytest.approx(0.6111, abs=5e-5) and marg(L, [0])[0, 0] == pytest.approx(1 / 9) and sqrt(S[0, 0]) == pytest.approx(3)
    assert S[1, 1] == pytest.approx(13) and S[1, 2] == pytest.approx(9) and 9 / 13 == pytest.approx(0.69, abs=0.003)
    c = np.array([0, 1, -1])
    assert sqrt(c @ S @ c) == pytest.approx(2.83, abs=0.002) and sqrt(26) == pytest.approx(5.10, abs=0.002)
    assert 4 + 4 * 0.25 * 9 * 0.25 * 4 == 13


def test_p2_schur_identities():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((12, 7)); L = A.T @ A
    U, W, V = L[:3, :3], L[:3, 3:], L[3:, 3:]
    Sa = np.linalg.inv(U - W @ np.linalg.inv(V) @ W.T); full = np.linalg.inv(L); Vi = np.linalg.inv(V)
    assert Sa == pytest.approx(full[:3, :3])
    assert Vi + Vi @ W.T @ Sa @ W @ Vi == pytest.approx(full[3:, 3:]) and -Sa @ W @ Vi == pytest.approx(full[:3, 3:])
    assert np.linalg.eigvalsh(Sa - np.linalg.inv(U)).min() > -1e-12


def test_p3_levelling():
    L = np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1]], float)
    one = np.ones((3, 1))
    assert np.allclose(L @ one, 0)
    S1 = np.zeros((3, 3)); S1[1:, 1:] = np.linalg.inv(L[1:, 1:])
    assert S1 == pytest.approx(np.array([[0, 0, 0], [0, 1, 1], [0, 1, 2.0]])) and np.trace(S1) == pytest.approx(3)
    P = np.eye(3) - one @ one.T / 3; S = P @ S1 @ P.T
    assert np.sqrt(np.diag(S)) == pytest.approx([0.745, 0.471, 0.745], abs=0.0006) and np.trace(S) == pytest.approx(4 / 3)
    assert S == pytest.approx(np.linalg.pinv(L))
    c = np.array([-1, 0, 1.0])
    assert c @ S @ c == pytest.approx(2) and c @ S1 @ c == pytest.approx(2)
    # no other datum has a smaller trace
    rng = np.random.default_rng(1)
    for b in rng.standard_normal((200, 3, 1)):
        Q = np.eye(3) - one @ np.linalg.inv(b.T @ one) @ b.T
        assert np.trace(Q @ S1 @ Q.T) >= np.trace(S) - 1e-9


def exact_height_sd(B, Z=30.0, X=3.0):
    """Two image directions, known vertical cameras, unknowns X, Y, Z."""
    f = 2000.0; rows = []
    for bx, by in B:
        rows += [[f / Z, 0, -f * (X - bx) / Z**2], [0, f / Z, -f * (1.0 - by) / Z**2]]
    J = np.array(rows) / 0.3
    return sqrt(np.linalg.inv(J.T @ J)[2, 2])


def test_p4_base_height():
    f2 = lambda B, Z=30: SF * Z**2 / sqrt(np.sum((np.array(B) - np.mean(B, 0)) ** 2))
    two, five = [(0, 0), (0, 4.5)], [(0, 4.5 * k) for k in range(5)]
    assert exact_height_sd(two) == pytest.approx(f2(two)) and 1000 * f2(two) == pytest.approx(42.4, abs=0.05)
    assert exact_height_sd(five) == pytest.approx(f2(five)) and 1000 * f2(five) == pytest.approx(9.5, abs=0.05)
    grid = [(12 * i, 4.5 * k) for i in range(2) for k in range(3)]
    assert exact_height_sd(grid) == pytest.approx(f2(grid)), "both image directions add"
    assert 10 * 4.5**2 == 202.5 and sqrt(202.5) == pytest.approx(14.23, abs=0.005)
    assert 1000 * f2([(0, 0), (0, 18)]) == pytest.approx(10.6, abs=0.05)
    assert f2([(0, 0), (0, 9)], 60) == pytest.approx(2 * f2(two))


def block_jacobian(tilt, dz, relief=1.0, free_f=True, seed=0):
    """Image equations of a small block, positions known exactly, attitudes, points and f unknown."""
    rng = np.random.default_rng(seed); f = 2000.0
    C = np.array([[12.0 * i, 4.5 * k, 30.0 + dz * rng.standard_normal()] for i in range(3) for k in range(5)])
    X = np.column_stack([rng.uniform(2, 22, 40), rng.uniform(2, 16, 40), relief * rng.uniform(-1, 1, 40)])
    w = np.radians(tilt) * rng.standard_normal((15, 3))

    def rot(v):
        a = np.linalg.norm(v)
        if a == 0: return np.eye(3)
        k = v / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    R0 = [np.diag([1.0, -1, -1]) @ rot(v) for v in w]

    def h(t):
        ff, om, Xp = f * (1 + t[0]), t[1:46].reshape(15, 3), X + t[46:].reshape(40, 3)
        q = np.array([(Xp - C[i]) @ R0[i] @ rot(om[i]) for i in range(15)])
        return (ff * q[..., :2] / q[..., 2:]).ravel()
    n = 46 + 120; J = np.zeros((15 * 40 * 2, n)); e = 1e-5
    for k in range(n):
        d = np.zeros(n); d[k] = e; J[:, k] = (h(d) - h(-d)) / (2 * e)
    null = np.zeros(n); null[0] = 1; null[46:].reshape(40, 3)[:, 2] = -(30.0 - X[:, 2])
    return J, null


def test_p5_eighth_freedom():
    J, null = block_jacobian(0.0, 0.0)
    s = np.linalg.svd(J, compute_uv=False)
    assert np.abs(J @ null).max() < 1e-4 * np.abs(J).max() and s[-1] < 1e-6 * s[0] and s[-2] > 1e-4 * s[0]
    for tilt, dz in ((5.0, 0.0), (0.0, 3.0)):                    # tilt, or different flying heights
        s2 = np.linalg.svd(block_jacobian(tilt, dz)[0], compute_uv=False)
        assert s2[-1] > 100 * s[-1]
    assert 30 * 0.001 * 1000 == pytest.approx(30) and 2.9 / 2000 == pytest.approx(0.0014, abs=6e-5)


def test_p6_rigid_block():
    C = np.array([[12.0 * i, 4.5 * k, 0] for i in range(4) for k in range(7)]); c = C - C.mean(0)
    assert np.sum(c**2) == pytest.approx(7308) and 28 * (180 + 81) == 7308 and sqrt(7308) == pytest.approx(85.5, abs=0.05)
    # full seven-parameter regression against the claim
    J = np.array([np.column_stack([np.eye(3), *[np.cross(np.eye(3)[k], ci) for k in range(3)], ci]) for ci in c]).reshape(-1, 7)
    w = np.tile(1 / np.array([20.0, 20, 30]) ** 2, 28)
    S = np.linalg.inv((J.T * w) @ J)
    tz, lam = sqrt(S[2, 2]), sqrt(S[6, 6])
    assert tz == pytest.approx(30 / sqrt(28)) and tz == pytest.approx(5.7, abs=0.05)
    assert lam / 1 == pytest.approx(20 / sqrt(7308)) and lam * 1e-3 == pytest.approx(2.34e-4, abs=0.005e-4)
    assert lam * 30 == pytest.approx(7.0, abs=0.05)
    g = np.column_stack([np.eye(3), *[np.cross(np.eye(3)[k], [0, 0, -30.0]) for k in range(3)], [0, 0, -30.0]])[2]
    assert sqrt(g @ S @ g) == pytest.approx(9.0, abs=0.05)


def test_cumulative():
    ratio, sd = 3785 / 3401, sqrt(2 / 3401)
    assert ratio == pytest.approx(1.113, abs=0.0005) and sd == pytest.approx(0.0242, abs=0.0001)
    assert (ratio - 1) / sd == pytest.approx(4.7, abs=0.05) and 0.3 * sqrt(ratio) == pytest.approx(0.32, abs=0.005)
    assert 15.5 * sqrt(0.77 + 0.23 / 95) == pytest.approx(13.6, abs=0.05) and 15.5 * sqrt(0.77) == pytest.approx(13.6, abs=0.05)
    k = 2000 * 0.10 / 30**2
    assert k == pytest.approx(0.222, abs=0.0005) and 0.029 / k == pytest.approx(0.13, abs=0.002)


def test_small_numbers():
    assert 0.3 * 30 / 2000 * 1000 == pytest.approx(4.5)
    assert SF == pytest.approx(1.5e-4)
