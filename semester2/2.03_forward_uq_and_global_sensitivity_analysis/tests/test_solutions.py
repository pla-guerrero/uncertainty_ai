"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.3, recomputed.

Numbers that the notes and solutions quote from the lab (0.224, the slope -1.3, the conditional standard
deviations, the coefficient a = -1.09) are checked in test_lab.py against results.json.
"""
from itertools import permutations
from math import comb, pi, sqrt

import numpy as np
import pytest
from scipy import integrate

from uqcourse.simulator import Scene

S = Scene()
L_IN, L_OUT = S.radiances()
D, F = S.depth, S.F
A, B = L_IN / (1 - D), D * L_OUT / (1 - D)
U_C, U_D = 0.02, 0.0015


def shapley(c, k):
    """Shapley values by brute force over all orders; c maps a frozenset of inputs to the explained fraction."""
    sh = np.zeros(k)
    orders = list(permutations(range(k)))
    for order in orders:
        seen = frozenset()
        for i in order:
            sh[i] += c[seen | {i}] - c[seen]
            seen = seen | {i}
    return sh / len(orders)


def pick_freeze(f, sample, n, rng):
    """First-order (Saltelli 2010) and total (Jansen) indices of f; sample(rng, n) returns an (n, k) input matrix."""
    XA, XB = sample(rng, n), sample(rng, n)
    fA, fB = f(XA), f(XB)
    V = np.var(np.concatenate([fA, fB]))
    S_, T_ = [], []
    for i in range(XA.shape[1]):
        XAB = XA.copy()
        XAB[:, i] = XB[:, i]
        fAB = f(XAB)
        S_.append(np.mean((fB - fB.mean()) * (fAB - fA)) / V)
        T_.append(0.5 * np.mean((fA - fAB) ** 2) / V)
    return np.array(S_), np.array(T_), V


def test_scene_constants():
    assert (A, B) == pytest.approx((104.36, 102.86), abs=0.005)
    assert (A + B) / 2 == pytest.approx(103.61, abs=0.005) and A - B == pytest.approx(F)
    # gain of the shade term, Week 1.8
    assert 0.15 * 0.85 * 0.035 * S.r * S.E_out / (pi * (1 - D)) == pytest.approx(1.136, abs=0.0005)


def test_monte_carlo_runs():
    assert (0.224 / 0.001) ** 2 == pytest.approx(50_176) and round((0.224 / 0.001) ** 2, -4) == 50_000
    assert 8192 * (10 + 2) == 98_304 and 8192 * (2 * 10 + 2) == 180_224
    assert 98_304 * 5 / 60 / 24 == pytest.approx(341, abs=0.5)
    assert 1 / sqrt(1024) == pytest.approx(0.031, abs=0.0005)
    assert (comb(12, 2), comb(13, 3)) == (66, 286)


def test_mean_of_products_of_independent_centred_variables():
    # P3(b): the product-form estimator for an inert input scatters as 1 / sqrt(N)
    rng = np.random.default_rng(0)
    est = [np.mean(rng.standard_normal(1024) * rng.standard_normal(1024)) for _ in range(4000)]
    assert np.std(est) == pytest.approx(1 / sqrt(1024), rel=0.05)


def test_p1_decomposition_by_hand():
    V = 4 + 1 + 1
    assert (4 / V, 1 / V, 5 / V, 2 / V) == pytest.approx((0.667, 0.167, 0.833, 0.333), abs=0.0005)
    assert (5 / V, 7 / V) == pytest.approx((0.833, 1.167), abs=0.0005)
    assert (4 / V + 1 / V / 2, 1 / V + 1 / V / 2) == pytest.approx((0.750, 0.250))
    assert (4 / 9, 1 / 9) == pytest.approx((0.444, 0.111), abs=0.0005)
    f = lambda X: 2 * X[:, 0] + X[:, 1] + X[:, 0] * X[:, 1]
    rng = np.random.default_rng(1)
    S0, T0, V0 = pick_freeze(f, lambda r, n: r.standard_normal((n, 2)), 400_000, rng)
    assert V0 == pytest.approx(6, rel=0.02)
    assert S0 == pytest.approx([4 / 6, 1 / 6], abs=0.01) and T0 == pytest.approx([5 / 6, 2 / 6], abs=0.01)
    shifted = lambda r, n: r.standard_normal((n, 2)) + np.array([1.0, 0.0])
    S1, T1, V1 = pick_freeze(f, shifted, 400_000, rng)
    assert V1 == pytest.approx(9, rel=0.02) and np.mean(f(shifted(rng, 400_000))) == pytest.approx(2.0, abs=0.03)
    assert S1 == pytest.approx([4 / 9, 4 / 9], abs=0.01) and T1 - S1 == pytest.approx([1 / 9, 1 / 9], abs=0.01)


def test_p2_two_input_decomposition_numerically():
    # an arbitrary smooth function of two independent uniform inputs, decomposed on a midpoint grid
    n = 400
    x = (np.arange(n) + 0.5) / n
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    f = np.exp(X1) * np.cos(3 * X2) + X1**2 * X2
    f0 = f.mean()
    f1, f2 = f.mean(axis=1) - f0, f.mean(axis=0) - f0
    f12 = f - f0 - f1[:, None] - f2[None, :]
    assert np.abs(f12.mean(axis=0)).max() < 1e-12 and np.abs(f12.mean(axis=1)).max() < 1e-12
    assert abs(np.mean(f1[:, None] * f12)) < 1e-12 and abs(np.mean(f1[:, None] * f2[None, :])) < 1e-12
    V, V1, V2, V12 = f.var(), np.mean(f1**2), np.mean(f2**2), np.mean(f12**2)
    assert V == pytest.approx(V1 + V2 + V12, rel=1e-12)
    # total index as expected conditional variance, and the freezing identity 2 V T
    assert np.mean(f.var(axis=0)) == pytest.approx(V1 + V12, rel=1e-12)
    rng = np.random.default_rng(2)
    i, j, i2 = rng.integers(0, n, (3, 200_000))
    assert np.mean((f[i, j] - f[i2, j]) ** 2) == pytest.approx(2 * (V1 + V12), rel=0.02)


def test_p4_ishigami():
    a, b = 7.0, 0.1
    assert b * pi**4 / 5 == pytest.approx(1.948, abs=0.0005)
    V1, V2, V13 = 0.5 * (1 + b * pi**4 / 5) ** 2, a**2 / 8, 8 * b**2 * pi**8 / 225
    assert V13 == pytest.approx(b**2 * 0.5 * (pi**8 / 9 - pi**8 / 25))
    V = V1 + V2 + V13
    assert (V1, V2, V13, V) == pytest.approx((4.346, 6.125, 3.374, 13.845), abs=0.0005)
    assert (V1 / V, V2 / V) == pytest.approx((0.314, 0.442), abs=0.0005)
    assert ((V1 + V13) / V, V13 / V) == pytest.approx((0.558, 0.244), abs=0.0005)
    assert ((V1 + V13 / 2) / V, V13 / 2 / V) == pytest.approx((0.436, 0.122), abs=0.0005)
    assert (V1 + V13 / 2 + V2 + V13 / 2) / V == pytest.approx(1.0)
    # the moments given in the problem, and the variance by quadrature
    m = lambda g: integrate.quad(g, -pi, pi)[0] / (2 * pi)
    assert (m(lambda x: np.sin(x) ** 2), m(lambda x: np.sin(x) ** 4)) == pytest.approx((0.5, 0.375))
    assert (m(lambda x: x**4), m(lambda x: x**8)) == pytest.approx((pi**4 / 5, pi**8 / 9))
    f = lambda X: np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])
    rng = np.random.default_rng(3)
    X = rng.uniform(-pi, pi, (1_000_000, 3))
    y = f(X)
    assert y.mean() == pytest.approx(a / 2, abs=0.02) and y.var() == pytest.approx(V, rel=0.01)
    assert abs(np.corrcoef(X[:, 2], y)[0, 1]) < 0.005
    # linearised budget at the origin: only x1 has a non-zero derivative
    assert pi / sqrt(3) == pytest.approx(1.81, abs=0.005) and sqrt(V) == pytest.approx(3.72, abs=0.005)


def test_scaling_factor():
    # notes section 6: Y = g Z (1 + W)
    u_w = (0.6 - 0.2) / sqrt(12) / 0.4
    assert u_w == pytest.approx(0.289, abs=0.0005) and u_w**2 == pytest.approx(1 / 12)
    assert u_w**2 / (1 + u_w**2) == pytest.approx(1 / 13) and 1 / 13 == pytest.approx(0.077, abs=0.0005)
    assert (0.2 / 0.4, 0.6 / 0.4) == pytest.approx((0.5, 1.5))
    rng = np.random.default_rng(4)
    f = lambda X: 3.0 * X[:, 0] * (1 + X[:, 1])
    sample = lambda r, n: np.column_stack([r.standard_normal(n), r.uniform(-0.5, 0.5, n)])
    S_, T_, _ = pick_freeze(f, sample, 400_000, rng)
    assert S_ == pytest.approx([12 / 13, 0.0], abs=0.01) and T_ == pytest.approx([1.0, 1 / 13], abs=0.01)


def test_even_response():
    a, h = -1.09, 0.5
    assert a * h**2 / 3 == pytest.approx(-0.091, abs=0.0005)
    assert abs(a) * h**2 * sqrt(4 / 45) == pytest.approx(0.0815, abs=0.0005)       # notes: 0.082; solutions: 0.081
    m = lambda g, lo, hi: integrate.quad(g, lo, hi)[0] / (hi - lo)
    assert m(lambda t: t**2, -h, h) == pytest.approx(h**2 / 3)
    assert m(lambda t: t**4, -h, h) - m(lambda t: t**2, -h, h) ** 2 == pytest.approx(4 * h**4 / 45)
    # P5 (b): with the scaling factor R
    parts = np.array([4 / 45, 1 / 108, 1 / 135])
    assert parts.sum() == pytest.approx(19 / 180)
    assert parts / parts.sum() == pytest.approx([48 / 57, 5 / 57, 4 / 57])
    assert (48 / 57, 5 / 57, 52 / 57, 9 / 57) == pytest.approx((0.842, 0.088, 0.912, 0.158), abs=0.0005)
    assert abs(a) * h**2 * sqrt(19 / 180) == pytest.approx(0.089, abs=0.0005)
    assert (0.091 / F, 0.089 / F) == pytest.approx((0.06, 0.06), abs=0.002)
    rng = np.random.default_rng(5)
    f = lambda X: a * X[:, 1] * X[:, 0] ** 2
    sample = lambda r, n: np.column_stack([r.uniform(-h, h, n), r.uniform(0.5, 1.5, n)])
    S_, T_, V = pick_freeze(f, sample, 400_000, rng)
    assert S_ == pytest.approx([48 / 57, 5 / 57], abs=0.01) and T_ == pytest.approx([52 / 57, 9 / 57], abs=0.01)
    assert sqrt(V) == pytest.approx(0.089, abs=0.001)
    X = sample(rng, 400_000)
    assert abs(np.corrcoef(X[:, 0], f(X))[0, 1]) < 0.01


def test_off_axis_pixel():
    a = -1.09
    m2, m4 = (2.5**3 - 1.5**3) / 3, (2.5**5 - 1.5**5) / 5
    assert (m2, m4, m4 - m2**2) == pytest.approx((4.083, 18.01, 1.339), abs=0.005)
    exact = abs(a) * sqrt(m4 - m2**2)
    linear = abs(2 * a * 2.0) / sqrt(12)
    assert sqrt(m4 - m2**2) == pytest.approx(1.157, abs=0.0005)
    assert abs(2 * a * 2.0) == pytest.approx(4.36) and 1 / sqrt(12) == pytest.approx(0.2887, abs=0.00005)
    assert (exact, linear) == pytest.approx((1.26, 1.26), abs=0.005)
    assert linear**2 / exact**2 == pytest.approx(0.996, abs=0.0005)
    assert exact / F == pytest.approx(0.84, abs=0.005) and 2 * a * 2.0 == pytest.approx(-4.4, abs=0.05)
    # the general formula: Var(theta^2) = 4/3 m^2 w^2 + 4/45 w^4 for theta uniform on (m - w, m + w)
    for mid, w in ((2.0, 0.5), (0.0, 0.5), (1.0, 0.3)):
        e = lambda n: integrate.quad(lambda t: t**n, mid - w, mid + w)[0] / (2 * w)
        assert e(4) - e(2) ** 2 == pytest.approx(4 / 3 * mid**2 * w**2 + 4 / 45 * w**4)


def test_two_correlated_radiance_errors():
    var, cov = U_C**2 + U_D**2 / 4, U_C**2 - U_D**2 / 4
    rho = cov / var
    assert (var, cov) == pytest.approx((4.0056e-4, 3.9944e-4), rel=1e-4)
    assert sqrt(var) == pytest.approx(0.020014, abs=5e-7) and rho == pytest.approx(0.99719, abs=5e-6)
    V = var * (A**2 + B**2 - 2 * rho * A * B)
    assert V == pytest.approx((A - B) ** 2 * U_C**2 + ((A + B) / 2) ** 2 * U_D**2)
    assert ((A - B) ** 2 * U_C**2, ((A + B) / 2) ** 2 * U_D**2, V) == pytest.approx((0.00090, 0.02415, 0.02505), abs=5e-6)
    assert sqrt(V) == pytest.approx(0.1583, abs=5e-5)
    assert (A - rho * B, B - rho * A) == pytest.approx((1.789, -1.207), abs=0.0005)
    c_in, c_out = var * (A - rho * B) ** 2 / V, var * (B - rho * A) ** 2 / V
    assert (c_in, c_out, c_in + c_out) == pytest.approx((0.051, 0.023, 0.074), abs=0.0006)
    assert (1 - c_out, 1 - c_in, 2 - c_in - c_out) == pytest.approx((0.977, 0.949, 1.926), abs=0.0006)
    sh = shapley({frozenset(): 0.0, frozenset({0}): c_in, frozenset({1}): c_out, frozenset({0, 1}): 1.0}, 2)
    assert sh == pytest.approx([0.514, 0.486], abs=0.0005) and sh[0] == pytest.approx(0.5 * (c_in + 1 - c_out))
    assert 1 - c_in - c_out == pytest.approx(0.93, abs=0.005)                       # gained only when both are known
    assert 1 - V / (var * (A**2 + B**2)) == pytest.approx(0.997, abs=0.0005)        # the cancellation
    # the modes
    assert ((A - B) ** 2 * U_C**2 / V, ((A + B) / 2) ** 2 * U_D**2 / V) == pytest.approx((0.036, 0.964), abs=0.0005)
    # sampled as if independent
    assert sqrt(var * (A**2 + B**2)) == pytest.approx(2.93, abs=0.005)
    assert sqrt(var * (A**2 + B**2)) / sqrt(V) == pytest.approx(18.5, abs=0.05)
    # the closed form of c against simulation: variance of the regression of Y on e_in
    rng = np.random.default_rng(6)
    eps_c, eps_d = U_C * rng.standard_normal(2_000_000), U_D * rng.standard_normal(2_000_000)
    e_in, e_out = eps_c + eps_d / 2, eps_c - eps_d / 2
    y = A * e_in - B * e_out
    assert y.std() == pytest.approx(sqrt(V), rel=0.005)
    assert np.cov(y, e_in)[0, 1] ** 2 / e_in.var() / y.var() == pytest.approx(c_in, abs=0.003)
    assert np.cov(y, e_out)[0, 1] ** 2 / e_out.var() / y.var() == pytest.approx(c_out, abs=0.003)
    # limit rho -> 1
    r1 = 1 - 1e-9
    V1 = A**2 + B**2 - 2 * r1 * A * B
    assert ((A - r1 * B) ** 2 / V1, (B - r1 * A) ** 2 / V1) == pytest.approx((1.0, 1.0), abs=1e-4)


def test_shapley_for_independent_inputs():
    # notes section 8 (ii): Sh_i = sum over u containing i of S_u / |u|, checked by brute force over all orders
    S_u = {frozenset({0}): 0.30, frozenset({1}): 0.10, frozenset({2}): 0.05, frozenset({0, 1}): 0.20,
           frozenset({1, 2}): 0.05, frozenset({0, 1, 2}): 0.30}
    subsets = [frozenset(s) for s in ([], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2])]
    c = {u: sum(v for w, v in S_u.items() if w <= u) for u in subsets}
    sh = shapley(c, 3)
    expected = [sum(v / len(w) for w, v in S_u.items() if i in w) for i in range(3)]
    assert sh == pytest.approx(expected) and sh.sum() == pytest.approx(1.0)
    first = [S_u[frozenset({i})] for i in range(3)]
    total = [sum(v for w, v in S_u.items() if i in w) for i in range(3)]
    assert all(f <= s <= t for f, s, t in zip(first, sh, total))
    # the weights of the definition count the orders: |u|! (k - |u| - 1)! orders have exactly u before i
    k = 4
    orders = list(permutations(range(k)))
    for size in range(k):
        count = sum(1 for o in orders if set(o[: o.index(0)]) == set(range(1, size + 1)))
        assert count == np.prod(range(1, size + 1)) * np.prod(range(1, k - size))


def test_worked_example():
    g, b = (A + B) / 2 * U_D, 0.15 * 0.85 * 0.035 * S.r * S.E_out / (pi * (1 - D))
    sf, fbar = 0.2 / sqrt(12), 0.1
    assert (g, b, sf, b * fbar) == pytest.approx((0.1554, 1.136, 0.0577, 0.1136), abs=0.0005)
    assert b * fbar / F == pytest.approx(0.076, abs=0.0005)
    Ve, Vf, Vr, Ver, Vfr = g**2, (b * sf) ** 2, (b * fbar) ** 2 / 12, g**2 / 12, (b * sf) ** 2 / 12
    assert (Ve, Vf, Vr, Ver, Vfr) == pytest.approx((0.02415, 0.00430, 0.00108, 0.00201, 0.00036), abs=6e-6)
    V = Ve + Vf + Vr + Ver + Vfr
    assert V == pytest.approx(0.03191, abs=6e-6) and sqrt(V) == pytest.approx(0.179, abs=0.0005)
    S_ = np.array([Ve, Vf, Vr]) / V
    T_ = np.array([Ve + Ver, Vf + Vfr, Vr + Ver + Vfr]) / V
    assert S_ == pytest.approx([0.757, 0.135, 0.034], abs=0.0005) and T_ == pytest.approx([0.820, 0.146, 0.108], abs=0.0005)
    assert S_.sum() == pytest.approx(0.926, abs=0.0005) and 1 - S_.sum() == pytest.approx(0.074, abs=0.0005)
    sh = np.array([Ve + Ver / 2, Vf + Vfr / 2, Vr + Ver / 2 + Vfr / 2]) / V
    assert sh == pytest.approx([0.789, 0.141, 0.071], abs=0.0006) and sh.sum() == pytest.approx(1.0)
    # linearised budget at the means
    contrib = np.array([g, b * sf, b * fbar * (0.4 / sqrt(12)) / 0.4])
    assert contrib == pytest.approx([0.1554, 0.0656, 0.0328], abs=0.00005)
    u_lin = sqrt(np.sum(contrib**2))
    assert u_lin == pytest.approx(0.172, abs=0.0005) and u_lin / sqrt(V) == pytest.approx(0.96, abs=0.005)
    assert T_[2] / (contrib[2] ** 2 / u_lin**2) == pytest.approx(3.0, abs=0.1)      # "three times the share the budget gives it"
    # conditional on reflectance
    s_cond = sqrt(Ve + Vf)
    assert (s_cond, 0.5 * s_cond, 1.5 * s_cond) == pytest.approx((0.169, 0.084, 0.253), abs=0.0005)
    # the whole example by simulation
    rng = np.random.default_rng(7)
    f = lambda X: X[:, 2] / 0.4 * ((A + B) / 2 * X[:, 0] + b * X[:, 1])
    sample = lambda r, n: np.column_stack([U_D * r.standard_normal(n), r.uniform(0, 0.2, n), r.uniform(0.2, 0.6, n)])
    S_mc, T_mc, V_mc = pick_freeze(f, sample, 500_000, rng)
    assert sqrt(V_mc) == pytest.approx(sqrt(V), rel=0.01) and np.mean(f(sample(rng, 500_000))) == pytest.approx(0.1136, abs=0.001)
    assert S_mc == pytest.approx(S_, abs=0.01) and T_mc == pytest.approx(T_, abs=0.01)


def test_polynomial_chaos_coefficients_are_the_decomposition():
    # notes section 7 on the worked example: orthonormal Hermite (eps_d) and Legendre (f, r) polynomials of degree <= 1 each
    g, b = (A + B) / 2 * U_D, 0.15 * 0.85 * 0.035 * S.r * S.E_out / (pi * (1 - D))
    rng = np.random.default_rng(8)
    z, f, r = rng.standard_normal(20_000), rng.uniform(0, 0.2, 20_000), rng.uniform(0.2, 0.6, 20_000)
    y = r / 0.4 * (g * z + b * f)
    zf, zr = (f - 0.1) / (0.2 / sqrt(12)), (r - 0.4) / (0.4 / sqrt(12))
    basis = np.column_stack([np.ones_like(z), z, zf, zr, z * zr, zf * zr, z * zf, z * zf * zr])
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    assert np.max(np.abs(basis @ coef - y)) < 1e-10, "the model is exactly multilinear in the standardised inputs"
    assert coef[0] == pytest.approx(b * 0.1) and np.sum(coef[1:] ** 2) == pytest.approx(0.03191, abs=6e-6)
    assert coef[1:6] ** 2 == pytest.approx([0.02415, 0.00430, 0.00108, 0.00201, 0.00036], abs=6e-6)
    assert np.abs(coef[6:]).max() < 1e-10


def test_cumulative():
    # C1: the budget of Week 1.1 read as Sobol indices
    contrib = np.array([0.5218, 0.5143, 0.5093, 0.5093])
    assert contrib**2 == pytest.approx([0.2723, 0.2645, 0.2594, 0.2594], abs=0.00005)
    assert sqrt(np.sum(contrib**2)) == pytest.approx(1.0274, abs=0.0001)
    assert contrib**2 / np.sum(contrib**2) == pytest.approx([0.258, 0.251, 0.246, 0.246], abs=0.0005)
    x = S.inputs()
    Dn = x[3] - x[2]
    c = np.array([x[3] / Dn, -x[2] / Dn, x[3] * (x[0] - x[1]) / Dn**2, x[2] * (x[1] - x[0]) / Dn**2])
    assert np.abs(c) * 0.005 * x == pytest.approx(contrib, abs=0.00005)
    assert abs(np.sum(c * 0.005 * x)) == pytest.approx(0.0075, abs=0.00005)
    # fully correlated: c(u) = 1 for every non-empty u, so each of four inputs gets one quarter
    c_full = {frozenset(u): float(len(u) > 0) for n in range(5) for u in __import__("itertools").combinations(range(4), n)}
    assert shapley(c_full, 4) == pytest.approx([0.25] * 4)
    # C2
    assert 1 - 0.95**10 == pytest.approx(0.40, abs=0.005) and 0.05 / 10 == pytest.approx(0.005)
    # C3
    sd = sqrt(0.95 * 0.05 / 2000)
    assert sd == pytest.approx(0.0049, abs=0.00005) and (0.95 - 0.844) / sd == pytest.approx(22, abs=0.5)
