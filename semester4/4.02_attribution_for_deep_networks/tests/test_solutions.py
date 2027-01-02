"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.2, recomputed."""
from math import exp, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.simulator import Scene, fld_sensitivities

SC = Scene()
D = SC.depth
G = np.array([SC.E_in, SC.E_out]) / np.pi
BETA = np.array([1, -D]) / (1 - D)
X = np.array(SC.radiances())
T_RF = np.column_stack([G, np.ones(2)])


def modes(L):
    return np.array([[L[0], L[0] / 2], [L[1], -L[1] / 2]])


def in_coords(T, g, dx):
    return np.linalg.solve(T, dx) * (T.T @ g)


def ig(grad, x, x0, n=200_001):
    """Integrated gradients with a dense midpoint rule; grad maps (n, k) to (n, k)."""
    a = (np.arange(n) + 0.5) / n
    return (x - x0) * grad(x0 + a[:, None] * (x - x0)).mean(0)


def test_sensitivities_and_geometry():
    assert G == pytest.approx([152.79, 381.97], abs=0.005)
    assert BETA == pytest.approx([1.6667, -0.6667], abs=5e-5)
    assert BETA == pytest.approx(fld_sensitivities(*X, SC.E_in, SC.E_out)[:2])
    assert BETA @ G == pytest.approx(0, abs=1e-10) and BETA.sum() == pytest.approx(1)


def test_worked_example_table():
    rows = ((np.zeros(2), 104.36, -102.86, 138, 0), (0.30 * G, 27.96, -26.46, 36, 0), (0.40 * G, 2.50, -1.00, 2.3, 1))
    for x0, b_in, b_out, canc, d in rows:
        band = BETA * (X - x0)
        assert band == pytest.approx([b_in, b_out], abs=0.0051) and band.sum() == pytest.approx(1.5)
        assert np.abs(band).sum() / 1.5 == pytest.approx(canc, abs=0.5 * 10**-d + 0.04)
        for T in (T_RF, modes(0.30 * G), modes(0.47 * G)):
            assert in_coords(T, BETA, X - x0) == pytest.approx([0, 1.5], abs=1e-9)
    assert X - 0.30 * G == pytest.approx([16.78, 39.70], abs=0.005)
    L = 0.30 * G
    assert L == pytest.approx([45.84, 114.59], abs=0.005) and X / L == pytest.approx([1.366, 1.346], abs=0.0005)
    dc, delta = np.linalg.solve(modes(L), X - L)
    assert (dc, delta) == pytest.approx((0.356, 0.0196), abs=0.0005)
    assert modes(L).T @ BETA == pytest.approx([0, 76.4], abs=0.05) and 45.84 / 0.6 == pytest.approx(76.4)
    assert L[0] / (1 - D) * delta == pytest.approx(1.5), "coefficient r'g_in/(1-d) times displacement is F"


def test_one_percent_error():
    g = BETA * [1.01, 1]
    assert g == pytest.approx([1.6833, -0.6667], abs=5e-5)
    assert g * X == pytest.approx([105.40, -102.86], abs=0.005) and g @ X == pytest.approx(2.54, abs=0.005)
    assert in_coords(T_RF, g, X) == pytest.approx([1.02, 1.525], abs=0.002)
    assert 0.40 * 0.01667 * 152.79 == pytest.approx(1.02, abs=0.002)
    assert in_coords(modes(0.30 * G), g, X) == pytest.approx([1.04, 1.51], abs=0.005)
    # C1
    assert 0.02 * BETA @ X == pytest.approx(0.030) and 0.02 * g @ X == pytest.approx(0.051, abs=0.0005)
    assert g @ X / 1.5 - 1 == pytest.approx(0.70, abs=0.005)


def test_coordinates_for_a_nonlinear_function():
    """The transformation rule against integrated gradients computed directly in the new coordinates."""
    f_grad = lambda x: np.column_stack([np.cos(x[:, 0]) * x[:, 1], np.sin(x[:, 0]) + 2 * x[:, 1]])
    T, x, x0 = np.array([[1.0, 2.0], [-0.5, 1.5]]), np.array([1.2, 0.7]), np.array([0.1, -0.4])
    a_x = ig(f_grad, x, x0)
    a_z = ig(lambda z: f_grad(z @ T.T) @ T, np.linalg.solve(T, x), np.linalg.solve(T, x0))
    assert a_z == pytest.approx(in_coords(T, a_x / (x - x0), x - x0), rel=1e-8)
    f = lambda v: np.sin(v[0]) * v[1] + v[1] ** 2
    assert a_x.sum() == pytest.approx(f(x) - f(x0), rel=1e-8) and a_z.sum() == pytest.approx(a_x.sum())
    assert abs(a_z[0] / a_x[0] - 1) > 0.1, "the shares differ"


def test_saturating_response_and_p6():
    assert 3 * exp(-3) == pytest.approx(0.149, abs=0.0005) and 1 - exp(-3) == pytest.approx(0.950, abs=0.0005)
    mean_g = (1 - exp(-3)) / 3
    assert exp(-3) == pytest.approx(0.0498, abs=5e-5) and mean_g == pytest.approx(0.3167, abs=5e-5)
    u = 0.733
    assert exp(-3) * u == pytest.approx(0.0365, abs=5e-5) and mean_g * u == pytest.approx(0.232, abs=0.0005)
    assert mean_g / exp(-3) == pytest.approx(6.4, abs=0.05)
    m1 = integrate.quad(lambda z: stats.norm.pdf(z) * exp(-3 - u * z), -12, 12)[0]
    m2 = integrate.quad(lambda z: stats.norm.pdf(z) * exp(-3 - u * z) ** 2, -12, 12)[0]
    exact = sqrt(m2 - m1**2)
    assert exact == pytest.approx(exp(-3) * exp(u**2 / 2) * sqrt(exp(u**2) - 1), rel=1e-6)
    assert exact == pytest.approx(0.055, abs=0.0005) and exact / (exp(-3) * u) == pytest.approx(1.5, abs=0.01)
    assert exp(u) == pytest.approx(2.08, abs=0.01)


def test_midpoint_error_bound_for_jumps():
    """|gap| <= V/(2m) for a piecewise constant derivative with total jump V."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        k, m = rng.integers(1, 12), rng.integers(2, 60)
        t, J = np.sort(rng.random(k)), rng.standard_normal(k)
        a = (np.arange(m) + 0.5) / m
        approx = ((a[:, None] > t) * J).sum(1).mean()
        assert abs(approx - (J * (1 - t)).sum()) <= np.abs(J).sum() / (2 * m) + 1e-12


def test_kinks():
    for s in (0.0, 1.0, 0.3):
        step = lambda v, s=s: np.where(v > 0, 1.0, np.where(v < 0, 0.0, s))
        g = lambda x: np.column_stack([1 - step(x[:, 1] - x[:, 0]), step(x[:, 1] - x[:, 0])])      # x1 + relu(x2 - x1)
        a = ig(g, np.array([2.0, 2.0]), np.zeros(2), 101)
        assert a == pytest.approx([2 * (1 - s), 2 * s]) and a.sum() == pytest.approx(2)


def test_p1():
    dx = 0.05 * G + 1.5
    assert dx == pytest.approx([9.139, 20.599], abs=0.0005) and 0.05 * G[0] == pytest.approx(7.639, abs=0.0005)
    assert BETA * dx == pytest.approx([15.232, -13.732], abs=0.0006) and BETA @ dx == pytest.approx(1.5)
    assert in_coords(T_RF, BETA, dx) == pytest.approx([0, 1.5], abs=1e-9)


def test_p3_biases():
    grad = lambda z: (2 * z[:, :1] - z[:, 1:] - 1 > 0) * np.array([[2.0, -1.0]])
    z = np.array([1.0, 0.5])
    gxi = z * grad(z[None])[0]
    assert gxi == pytest.approx([2, -0.5]) and gxi.sum() - 1 == pytest.approx(0.5)
    a = ig(grad, z, np.zeros(2))
    assert a == pytest.approx([0.667, -0.167], abs=0.0005) and a.sum() == pytest.approx(0.5, abs=1e-4)


def test_lrp_gamma_depends_on_the_implementation():
    def rel(a, w, gamma, R=1.0):
        rho = w + gamma * np.maximum(w, 0)
        return a * rho / (a @ rho) * R
    for gamma, one, two in ((0, [2, -1], [2, -1]), (1, [1.333, -0.333], [1.25, -0.25])):
        r1 = rel(np.ones(2), np.array([2.0, -1.0]), gamma)
        r2 = rel(np.ones(3), np.array([3.0, -1.0, -1.0]), gamma)
        assert r1 == pytest.approx(one, abs=0.0005) and [r2[0] + r2[1], r2[2]] == pytest.approx(two)
        assert r1.sum() == pytest.approx(1) and r2.sum() == pytest.approx(1)
        assert r1[0] == pytest.approx((2 + 2 * gamma) / (1 + 2 * gamma))
        assert r2[0] + r2[1] == pytest.approx((2 + 3 * gamma) / (1 + 3 * gamma))


def test_p5_gradcam():
    A = np.array([[1, 0, 0, 3], [0, 2, 0, 1.0]])
    w = np.array([2, -1.0])
    f = w @ A.mean(1) + 0.1
    M = (w / 4) @ A
    assert f == pytest.approx(1.35) and w / 4 == pytest.approx([0.5, -0.25]) and M == pytest.approx([0.5, -0.5, 0, 1.25])
    assert M.sum() == pytest.approx(f - 0.1) == pytest.approx(1.25) and np.maximum(M, 0).sum() == pytest.approx(1.75)


def test_attention_example():
    assert np.array([0.9, 0.1]) * np.array([0, 5]) == pytest.approx([0, 0.5])


def test_c2():
    a = np.array([0.43 * 0.10, 0.584 * 2.0])
    assert a == pytest.approx([0.043, 1.168]) and a.sum() == pytest.approx(1.211) and a[1] / 2 == pytest.approx(0.58, abs=0.005)


def test_c3():
    t = stats.t.ppf(0.975, 34)
    assert t == pytest.approx(2.03, abs=0.005) and t / sqrt(34 + t**2) == pytest.approx(0.33, abs=0.005)
    assert 1 - 0.95**20 == pytest.approx(0.64, abs=0.005)
