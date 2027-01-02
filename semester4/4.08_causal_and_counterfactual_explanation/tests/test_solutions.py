"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.8, recomputed."""
from math import pi, sqrt

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import linprog

from uqcourse.simulator import Scene, fld

C = np.array([0.0, 0.0, 0.40, 1.5])
B = np.array([[0, 0, 0, 0], [0.8, 0, 0, 0], [0, -0.03, 0, 0], [-0.05, -0.15, -2.56, 0]], float)
SD = np.array([1.0, 0.6, 0.02, 0.05])
SC = Scene()


def k(delta, d=0.40, E_in=480.0):
    return -(E_in / pi) * delta / (1 - d * (1 + delta))


def counterfactual(v, i, value):
    u = v - C - B @ v
    out = np.zeros(4)
    for j in range(4):
        out[j] = value if j == i else C[j] + B[j] @ out + u[j]
    return out, u


def test_worked_example_three_rungs():
    M = np.linalg.inv(np.eye(4) - B)
    cov = M @ np.diag(SD**2) @ M.T
    mean = M @ C
    assert cov[1, 1] == pytest.approx(1.0)
    assert M[3, 1] == pytest.approx(-0.0732) and -0.15 + 2.56 * 0.03 == pytest.approx(-0.0732)
    slope = cov[3, 1] / cov[1, 1]
    assert slope == pytest.approx(-0.1132) and mean[3] + slope == pytest.approx(0.3628)
    assert cov[0, 1] == pytest.approx(0.8)
    assert 1.5 - 0.15 - 2.56 * 0.37 == pytest.approx(0.4028) and 1.5 - 2.56 * 0.40 == pytest.approx(0.476)
    v = np.array([1.0, 1.0, 0.36, 0.45])
    cf, u = counterfactual(v, 1, 0.0)
    assert u[2] == pytest.approx(-0.01) and u[3] == pytest.approx(0.0716) and v[3] - u[3] == pytest.approx(0.3784)
    assert cf[2:] == pytest.approx([0.39, 0.5232]) and v[3] - cf[3] == pytest.approx(-0.0732)
    assert v - cf == pytest.approx(M[:, 1])                       # Result 2


def test_rung_two_does_not_fix_rung_three():
    for y in (lambda w, u: u, lambda w, u: w ^ u):
        assert [np.mean([y(w, u) for u in (0, 1)]) for w in (0, 1)] == [0.5, 0.5]
    assert (0 ^ 1, 1 ^ 1) == (1, 0)


def test_back_door_on_a_random_discrete_graph():
    """T -> W, T -> Z, Z -> Y, W -> Y: {Z} satisfies the criterion although Z is not a parent of W."""
    g = np.random.default_rng(1)
    pT, pZ, pW, pY = g.dirichlet([1, 1, 1]), g.dirichlet([1, 1], 3), g.random(3), g.random((2, 2))
    joint = np.einsum("t,tz,tw->tzw", pT, pZ, np.column_stack([1 - pW, pW]))
    for w in (0, 1):
        do = sum(pT[t] * pZ[t, z] * pY[w, z] for t in range(3) for z in range(2))
        pz = joint.sum((0, 2))
        assert sum(pz[z] * pY[w, z] for z in range(2)) == pytest.approx(do)
        pzw = joint[:, :, w].sum(0) / joint[:, :, w].sum()
        assert abs(sum(pzw[z] * pY[w, z] for z in range(2)) - do) > 1e-3


def test_p1():
    cf, u = counterfactual(np.array([0.0, 1.0, 0.38, 0.40]), 1, 0.0)
    assert u[2:] == pytest.approx([0.01, 0.0228]) and cf[2:] == pytest.approx([0.41, 0.4732])
    assert 0.40 - 0.0228 == pytest.approx(0.3772) and 0.40 - cf[3] == pytest.approx(-0.0732)


def test_darmois_gaussian_is_a_rotation():
    s = np.random.default_rng(0).standard_normal((1000, 2))
    x1, x2 = s.sum(1) / sqrt(2), s[:, 1]
    xi = np.column_stack([stats.norm.ppf(stats.norm.cdf(x1)), stats.norm.ppf(stats.norm.cdf(x2, x1 / sqrt(2), sqrt(0.5)))])
    Q = np.array([[1, 1], [-1, 1]]) / sqrt(2)
    assert xi == pytest.approx(s @ Q.T, abs=1e-6) and Q @ Q.T == pytest.approx(np.eye(2))
    assert 1 / sqrt(2) == pytest.approx(0.707, abs=5e-4)
    cov = np.array([[1, 1 / sqrt(2)], [1 / sqrt(2), 1]])
    assert np.linalg.solve(np.linalg.cholesky(cov), np.vstack([x1, x2])).T == pytest.approx(xi, abs=1e-6)      # Cholesky whitening


def test_p3():
    e = 0.45 - 0.4028
    var = 2.56**2 * 0.02**2 + 0.05**2
    m, v = -2.56 * 0.02**2 * e / var, 0.02**2 * 0.05**2 / var
    assert (e, var, m, v) == (pytest.approx(0.0472), pytest.approx(0.005121, abs=5e-7), pytest.approx(-0.00944, abs=5e-6), pytest.approx(1.953e-4, abs=5e-8))
    assert sqrt(v) == pytest.approx(0.0140, abs=5e-5) and 0.37 + m == pytest.approx(0.3606, abs=5e-5)
    assert 0.45 - 2.56 * (0.40 - 0.37 - m) == pytest.approx(0.349, abs=5e-4) and 2.56 * sqrt(v) == pytest.approx(0.036, abs=5e-4)
    assert 0.45 + 0.0732 == pytest.approx(0.5232)


def test_p4():
    pz, pw = np.array([0.6, 0.4]), np.array([0.2, 0.7])
    Y0, Y1 = np.array([1.50, 1.20]), np.array([1.35, 0.95])
    z1, z0 = pz * pw / (pz @ pw), pz * (1 - pw) / (pz @ (1 - pw))
    assert (z1[1], z0[1]) == pytest.approx((0.70, 0.20))
    assert (z1 @ Y1, z0 @ Y0) == pytest.approx((1.07, 1.44)) and z1 @ Y1 - z0 @ Y0 == pytest.approx(-0.37)
    assert pz @ (Y1 - Y0) == pytest.approx(-0.19)
    w = pz * pw * (1 - pw)
    assert w == pytest.approx([0.096, 0.084]) and w / w.sum() == pytest.approx([0.533, 0.467], abs=5e-4)
    assert w @ (Y1 - Y0) / w.sum() == pytest.approx(-0.197, abs=5e-4)
    # the same from weighted least squares on the population table
    X = np.array([[1, a, z] for z in (0, 1) for a in (0, 1)], float)
    y = np.array([1.5, 1.35, 1.2, 0.95]); wt = np.array([pz[z] * (pw[z] if a else 1 - pw[z]) for z in (0, 1) for a in (0, 1)])
    assert np.linalg.solve((X.T * wt) @ X, X.T @ (wt * y))[1] == pytest.approx(w @ (Y1 - Y0) / w.sum())
    assert pw * (1 - pw) == pytest.approx([0.16, 0.21])


def test_nearest_counterfactual_and_recourse():
    w, m, g = np.array([-0.2, 0.6]), np.array([0.15, 0.30]), 0.23
    assert np.abs(w) * m == pytest.approx([0.03, 0.18])
    assert g / 0.6 == pytest.approx(0.383, abs=5e-4) and g / 0.18 == pytest.approx(1.28, abs=5e-3)
    for seed in range(5):                                          # closed form against a linear programme
        r = np.random.default_rng(seed)
        ww, mm = (r.normal(size=4), r.uniform(0.1, 2, 4)) if seed else (w, m)
        n = len(ww)
        lp = linprog(np.r_[1 / mm, 1 / mm], A_eq=[np.r_[ww, -ww]], b_eq=[g])
        assert lp.fun == pytest.approx(g / np.max(np.abs(ww) * mm))
        assert np.flatnonzero(np.abs(lp.x[:n] - lp.x[n:]) > 1e-9).tolist() == [int(np.argmax(np.abs(ww) * mm))]
    assert g / -0.2 == pytest.approx(-1.15) and -0.2 + 0.6 * 1.1 == pytest.approx(0.46) and g / 0.46 == pytest.approx(0.5)
    assert -0.2 * 0.5 == pytest.approx(-0.10)


def test_retrieval_as_a_mechanism():
    assert k(0.01) == pytest.approx(-2.564, abs=5e-4) and k(0.005) == pytest.approx(-1.2775, abs=5e-5)
    assert 480 / pi / 0.6 == pytest.approx(254.6, abs=0.05) and 480 / pi == pytest.approx(152.79, abs=5e-3)
    assert k(1e-6) / 1e-6 == pytest.approx(-254.6, abs=0.05)
    L_in, L_out = 0.40 * 480 / pi + 1.5, 0.40 * 1200 / pi + 1.5
    assert (L_out - 1.5) / 0.6 == pytest.approx(480 / pi / 0.6)               # equal only because r = d
    for delta in (0.01, 0.005, -0.01):
        assert fld(L_in, L_out, 480 * (1 + delta), 1200) == pytest.approx(1.5 + k(delta) * 0.40)
    assert -0.15 + k(0.01) * -0.03 == pytest.approx(-0.073, abs=5e-4) and k(0.01) * -0.03 == pytest.approx(0.077, abs=5e-4)
    assert k(0.01) * -0.03 / 0.15 == pytest.approx(0.51, abs=0.005)
    assert -0.15 + k(-0.01) * -0.03 == pytest.approx(-0.226, abs=5e-4)
    assert -0.15 + k(0.005) * -0.03 == pytest.approx(-0.1117, abs=5e-5) and k(0.005) * -0.03 / 0.15 == pytest.approx(0.255, abs=6e-4)
    delta = 3 / 154.79
    assert delta == pytest.approx(0.0194, abs=5e-5) and k(delta) == pytest.approx(-5, abs=1e-3)
    assert pi * 1.5 / 1200 == pytest.approx(0.004, abs=1e-4)


def test_extra_depth_error_of_stressed_patches():
    r_stressed = 0.40 - 0.03 - 0.015                                # mean class Z = 1
    assert (k(0.011) - k(0.010)) * r_stressed == pytest.approx(-0.092, abs=5e-4)
    assert (k(0.0105) - k(0.010)) * -0.03 == pytest.approx(0.004, abs=5e-4)


def test_cumulative():
    assert 1 / 1.25 == 0.8 and -0.15 + 0.2 * k(0.01) * -0.03 == pytest.approx(-0.135, abs=5e-4)
    c = 480 / pi / 0.6
    assert c * 0.03 == pytest.approx(7.64, abs=5e-3)
    assert 0.015 / (c * 0.03) == pytest.approx(0.00196, abs=5e-6) and 0.15 / (c * 0.40) == pytest.approx(0.00147, abs=5e-6)
    assert 0.03 / 0.40 == pytest.approx(0.075) and (0.015 / (c * 0.03)) / (0.15 / (c * 0.4)) == pytest.approx(4 / 3)


def test_noisy_mediator_formula():
    """C1 by population least squares: W, r, measured r with error variance a quarter of the within-stratum variance."""
    g = np.random.default_rng(3)
    n = 400_000
    W = g.integers(0, 2, n)
    r = 0.4 - 0.03 * W + 0.016 * g.standard_normal(n)
    y = -0.15 * W + k(0.01) * r
    X = np.column_stack([np.ones(n), W, r + 0.008 * g.standard_normal(n)])
    assert np.linalg.lstsq(X, y, rcond=None)[0][1] == pytest.approx(-0.135, abs=1e-3)


def test_same_distribution_two_graphs():
    rho = 0.8
    for Bm in (np.array([[0, 0], [rho, 0]]), np.array([[0, rho], [0, 0]])):
        D = np.diag([1, 1 - rho**2]) if Bm[1, 0] else np.diag([1 - rho**2, 1])
        M = np.linalg.inv(np.eye(2) - Bm)
        assert M @ D @ M.T == pytest.approx(np.array([[1, rho], [rho, 1]]))
        assert M[1, 0] == pytest.approx(rho if Bm[1, 0] else 0)     # effect of do(x1) on f = x2
