"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.14, recomputed."""
from math import log, pi, sqrt

import numpy as np
import pytest
from scipy import optimize, stats

U_X, U_Y = 0.15, 0.10                      # stated uncertainties of one comparison
SD_T, SD_REF, SD_PROD, MU = 0.4, 0.20, 0.15, 1.5   # validation example
TC_SD, TC_BETA, TC_SD_T = np.array([0.15, 0.10, 0.25]), np.array([1.0, 0.9, 1.2]), 0.5


def tc(C):
    var = np.array([C[0, 0] - C[0, 1] * C[0, 2] / C[1, 2], C[1, 1] - C[0, 1] * C[1, 2] / C[0, 2], C[2, 2] - C[0, 2] * C[1, 2] / C[0, 1]])
    return var, np.array([1.0, C[1, 2] / C[0, 2], C[1, 2] / C[0, 1]])


def tc_cov(extra=None, beta=TC_BETA, var_t=TC_SD_T**2):
    C = np.outer(beta, beta) * var_t + np.diag(TC_SD**2)
    return C if extra is None else C + extra


def test_compatibility_scores():
    u = sqrt(U_X**2 + U_Y**2)
    assert (U_X**2, U_Y**2, u) == pytest.approx((0.0225, 0.0100, 0.1803), abs=5e-5)
    assert 0.32 / u == pytest.approx(1.78, abs=0.005)
    assert sqrt(0.30**2 + 0.20**2) == pytest.approx(0.3606, abs=5e-5) and 0.32 / 0.3606 == pytest.approx(0.89, abs=0.005)
    p_fail = 2 * stats.norm.sf(2)
    assert 1 - p_fail == pytest.approx(0.9545, abs=5e-5) and p_fail == pytest.approx(0.0455, abs=5e-5)
    assert 30 * p_fail == pytest.approx(1.4, abs=0.05) and (1 - p_fail) ** 30 == pytest.approx(0.247, abs=0.0005)
    # representativeness 0.17, and a shared error of 0.08
    assert sqrt(0.0325 + 0.17**2) == pytest.approx(0.2478, abs=5e-5) and 0.32 / 0.2478 == pytest.approx(1.29, abs=0.005)
    assert sqrt(0.0325 - 2 * 0.08**2) == pytest.approx(0.1404, abs=5e-5) and 0.32 / 0.1404 == pytest.approx(2.28, abs=0.005)


def test_histogram_table():
    u = sqrt(U_X**2 + U_Y**2)
    s_wide = sqrt(U_X**2 + U_Y**2 + 0.20**2) / u
    assert s_wide == pytest.approx(1.49, abs=0.005)
    assert 2 * stats.norm.cdf(2 / s_wide) - 1 == pytest.approx(0.82, abs=0.005)
    s_narrow = sqrt(U_X**2 + U_Y**2 - 2 * 0.08**2) / u
    assert s_narrow == pytest.approx(0.78, abs=0.005)
    assert 2 * stats.norm.cdf(2 / s_narrow) - 1 == pytest.approx(0.99, abs=0.005)
    shift = 0.10 / u
    assert shift == pytest.approx(0.55, abs=0.006)
    assert stats.norm.cdf(2 - shift) - stats.norm.cdf(-2 - shift) == pytest.approx(0.92, abs=0.005)
    assert shift * sqrt(30) == pytest.approx(3.0, abs=0.05)


def test_scores_sharing_an_error():
    n, rho = 12, 0.3
    cov = rho * np.ones((n, n)) + (1 - rho) * np.eye(n)
    assert np.diag(cov) == pytest.approx(1.0)
    centring = np.eye(n) - np.ones((n, n)) / n
    assert np.trace(centring @ cov) / (n - 1) == pytest.approx(1 - rho)          # expectation of the sample variance
    assert np.ones(n) @ cov @ np.ones(n) / n**2 == pytest.approx(rho + (1 - rho) / n)


def test_attenuation():
    kappa = SD_T**2 / (SD_T**2 + SD_REF**2)
    assert kappa == pytest.approx(0.8)
    assert (1 - kappa) * 1.0 * MU == pytest.approx(0.30)
    assert 0.30 + 0.8 * 2.5 == pytest.approx(2.30) and 0.30 + 0.8 * 0.5 == pytest.approx(0.70)
    assert MU + kappa * (2.5 - MU) == pytest.approx(2.3)                          # mean true value given the reading
    reverse = 1 + SD_PROD**2 / SD_T**2
    assert reverse == pytest.approx(1.14, abs=0.005)
    var_x, cov_xy, var_y = SD_T**2 + SD_REF**2, SD_T**2, SD_T**2 + SD_PROD**2
    assert cov_xy / var_x == pytest.approx(kappa) and var_y / cov_xy == pytest.approx(reverse)
    resid = var_y - cov_xy**2 / var_x
    assert resid == pytest.approx(SD_PROD**2 + kappa * SD_REF**2) and resid == pytest.approx(0.0545)
    assert sqrt(resid / var_x) == pytest.approx(0.522, abs=0.0005)
    n_min = (1.96 * sqrt(resid / var_x) / 0.20) ** 2
    assert n_min == pytest.approx(26.2, abs=0.05) and int(np.ceil(n_min)) == 27


def test_attenuation_by_simulation():
    rng = np.random.default_rng(0)
    xi = rng.normal(MU, SD_T, 400_000)
    x, y = xi + SD_REF * rng.standard_normal(xi.size), xi + SD_PROD * rng.standard_normal(xi.size)
    b, a = np.polyfit(x, y, 1)
    assert b == pytest.approx(0.80, abs=0.005) and a == pytest.approx(0.30, abs=0.008)
    assert 1 / np.polyfit(y, x, 1)[0] == pytest.approx(1.1406, abs=0.006)


def deming_population(lam):
    sxx, sxy, syy = SD_T**2 + SD_REF**2, SD_T**2, SD_T**2 + SD_PROD**2
    return (syy - lam * sxx + sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)


def test_deming():
    lam = SD_PROD**2 / SD_REF**2
    assert lam == pytest.approx(0.5625)
    assert deming_population(lam) == pytest.approx(1.0)                           # consistency, P5(d)
    assert deming_population(4 * lam) == pytest.approx(0.88, abs=0.005)
    assert deming_population(lam / 4) == pytest.approx(1.09, abs=0.005)
    assert 0.80 < deming_population(4 * lam) < deming_population(lam / 4) < 1.1406
    # the root solves the quadratic of P5(c), and minimises S(b) for sample moments
    rng = np.random.default_rng(1)
    x, y = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
    y = 0.7 * x + 0.3 * y
    sxx, sxy, syy = np.var(x), np.cov(x, y, bias=True)[0, 1], np.var(y)
    b = (syy - lam * sxx + sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    assert sxy * b**2 + (lam * sxx - syy) * b - lam * sxy == pytest.approx(0, abs=1e-12)
    S = lambda s: (syy - 2 * s * sxy + s**2 * sxx) / (lam + s**2)
    assert optimize.minimize_scalar(S, bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x == pytest.approx(b, abs=1e-6)


def test_effective_variance():
    # the constrained minimum of the Mahalanobis distance, P5(a), by direct minimisation over xi
    sx, sy, r, a, b, x, y = 0.06, 0.03, 0.5, 0.2, 0.9, 1.3, 1.5
    Sinv = np.linalg.inv(np.array([[sx**2, r * sx * sy], [r * sx * sy, sy**2]]))
    f = lambda xi: np.array([x - xi, y - a - b * xi]) @ Sinv @ np.array([x - xi, y - a - b * xi])
    direct = optimize.minimize_scalar(f, tol=1e-14).fun
    assert direct == pytest.approx((y - a - b * x) ** 2 / (sy**2 + b**2 * sx**2 - 2 * b * r * sx * sy), rel=1e-9)
    # P5(b)
    assert sqrt(0.03**2 + 0.06**2) == pytest.approx(0.067, abs=0.0005)
    assert sqrt(0.03**2 + 0.06**2 - 2 * 0.5 * 0.06 * 0.03) == pytest.approx(0.052, abs=0.0005)
    assert (0.03**2 + 0.06**2) / 0.03**2 == pytest.approx(5.0)


def test_york_stationarity_condition():
    # dS/db = -2 sum W beta (V - bU), with a profiled out: notes, section 4
    rng = np.random.default_rng(2)
    n = 9
    x, sx, sy, r = np.linspace(0, 3, n), rng.uniform(0.05, 0.2, n), rng.uniform(0.05, 0.2, n), rng.uniform(-0.5, 0.7, n)
    y = 0.3 + 0.8 * x + rng.normal(0, 0.1, n)
    x = x + rng.normal(0, 0.1, n)

    def parts(b):
        W = 1 / (sy**2 + b**2 * sx**2 - 2 * b * r * sx * sy)
        U, V = x - np.sum(W * x) / W.sum(), y - np.sum(W * y) / W.sum()
        beta = W * (U * sy**2 + b * V * sx**2 - (b * U + V) * r * sx * sy)
        return W, U, V, beta

    def S(b):
        W, U, V, _ = parts(b)
        return np.sum(W * (V - b * U) ** 2)

    b0, h = 0.75, 1e-6
    W, U, V, beta = parts(b0)
    assert (S(b0 + h) - S(b0 - h)) / (2 * h) == pytest.approx(-2 * np.sum(W * beta * (V - b0 * U)), rel=1e-6)
    b = b0
    for _ in range(200):
        W, U, V, beta = parts(b)
        b = np.sum(W * beta * V) / np.sum(W * beta * U)
    assert optimize.minimize_scalar(S, bounds=(0.3, 1.5), method="bounded", options=dict(xatol=1e-12)).x == pytest.approx(b, abs=1e-6)


def test_scale_error_and_slope_budget():
    u = sqrt(0.0078**2 + (0.970 * 0.03) ** 2)
    assert u == pytest.approx(0.030, abs=0.0005)
    assert (0.970 - 1) / u == pytest.approx(-1.0, abs=0.05) and (0.970 - 1) / 0.0078 == pytest.approx(-3.8, abs=0.05)
    assert 0.0078 / u == pytest.approx(0.25, abs=0.02)


def test_triple_collocation_example():
    C = tc_cov()
    assert np.diag(C) == pytest.approx([0.2725, 0.2125, 0.4225])
    assert (C[0, 1], C[0, 2], C[1, 2]) == pytest.approx((0.225, 0.300, 0.270))
    var, scale = tc(C)
    assert var == pytest.approx([0.0225, 0.0100, 0.0625]) and np.sqrt(var) == pytest.approx(TC_SD)
    assert scale == pytest.approx(TC_BETA)
    assert 0.225 * 0.300 / 0.270 == pytest.approx(0.25) and 0.225 * 0.270 / 0.300 == pytest.approx(0.2025)
    assert 0.300 * 0.270 / 0.225 == pytest.approx(0.36)
    assert TC_SD / TC_BETA == pytest.approx([0.15, 0.111, 0.208], abs=0.0005)


def test_triple_collocation_precision():
    s = (TC_SD / TC_BETA) ** 2
    nv = 2 * s[0] ** 2 + s[0] * s[1] + s[0] * s[2] + s[1] * s[2]
    assert nv / s[0] ** 2 == pytest.approx(5.54, abs=0.005) and nv / s[0] ** 2 / 2 == pytest.approx(2.8, abs=0.04)
    assert sqrt(nv / 100) / s[0] == pytest.approx(0.235, abs=0.0005) and sqrt(2 / 100) == pytest.approx(0.141, abs=0.0005)
    assert 2 + 1 + 1 + 1 == 5 and 5 / 2 == 2.5                                    # equal errors: the card's "2.5 to 3"
    s2 = (TC_SD * TC_BETA[1] / TC_BETA) ** 2                                      # in the units of system 2
    nv2 = 2 * s2[1] ** 2 + s2[1] * s2[0] + s2[1] * s2[2] + s2[0] * s2[2]
    assert stats.norm.cdf(-s2[1] / sqrt(nv2 / 30)) == pytest.approx(0.07, abs=0.005)
    # Isserlis: V[pq] for p = e1 - e2, q = e1 - e3
    rng = np.random.default_rng(3)
    e = rng.standard_normal((2_000_000, 3)) * np.sqrt(s)
    assert np.var((e[:, 0] - e[:, 1]) * (e[:, 0] - e[:, 2])) == pytest.approx(nv, rel=0.01)


def test_triple_collocation_violations():
    c = 0.5 * 0.10 * 0.25
    assert c == pytest.approx(0.0125) and TC_BETA[1] * TC_BETA[2] * TC_SD_T**2 == pytest.approx(0.27)
    extra = np.zeros((3, 3)); extra[1, 2] = extra[2, 1] = c
    var, scale = tc(tc_cov(extra))
    assert var == pytest.approx([0.0225 + 0.25 * c / (0.27 + c), 0.01 - c * 0.75, 0.0625 - c * 1.2 / 0.9])
    assert var == pytest.approx([0.0336, 0.000625, 0.0458], abs=5e-5)
    assert np.sqrt(var) == pytest.approx([0.183, 0.025, 0.214], abs=0.0005)
    c_zero = 0.01 * 1.2 / 0.9
    assert c_zero == pytest.approx(0.0133, abs=5e-5) and c_zero / 0.025 == pytest.approx(0.53, abs=0.005)
    # non-linear system 3: the quadratic term of a normal truth is uncorrelated with it and has variance 2 sigma^4
    extra_var = 2 * TC_BETA[2] ** 2 * 0.3**2 * TC_SD_T**4
    assert sqrt(TC_SD[2] ** 2 + extra_var) == pytest.approx(0.281, abs=0.0005)
    assert stats.norm(0, TC_SD_T).moment(4) - TC_SD_T**4 == pytest.approx(2 * TC_SD_T**4)
    # error proportional to the truth: a gain
    beta = TC_BETA + np.array([-0.2, 0, 0])
    var, scale = tc(np.outer(beta, beta) * TC_SD_T**2 + np.diag(TC_SD**2))
    assert var == pytest.approx(TC_SD**2) and scale == pytest.approx([1, 1.125, 1.5])
    # representativeness: systems 1 and 2 see T + s
    s2 = 0.2**2
    extra = np.zeros((3, 3)); extra[:2, :2] = np.outer(TC_BETA[:2], TC_BETA[:2]) * s2
    var, scale = tc(tc_cov(extra))
    assert var[:2] == pytest.approx(TC_SD[:2] ** 2)
    assert var[2] == pytest.approx(TC_SD[2] ** 2 + TC_BETA[2] ** 2 * TC_SD_T**2 * s2 / (TC_SD_T**2 + s2))
    assert sqrt(var[2]) == pytest.approx(0.335, abs=0.0005) and scale[2] == pytest.approx(1.03, abs=0.005)
    assert scale[2] == pytest.approx(1.2 * 0.25 / 0.29)


def test_representativeness():
    assert 0.09 * (1 / 9 - 1 / 225) == pytest.approx(0.0096, abs=5e-5)
    assert 0.3 * sqrt(1 / 9 - 1 / 225) == pytest.approx(0.098, abs=0.0005)
    yy, xx = np.mgrid[0:21, 0:21]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    dist = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    wA, wB = np.zeros((21, 21)), np.zeros((21, 21))
    wA[3:18, 3:18] = 1 / 225
    wB[9:12, 9:12] = 1 / 9
    w = (wA - wB).ravel()
    assert np.sum(w**2) == pytest.approx(1 / 9 - 1 / 225)
    u = {length: sqrt(w @ (0.09 * np.exp(-dist / length)) @ w) for length in (0.5, 5.0, 50.0)}
    assert u[5.0] == pytest.approx(0.174, abs=0.0005) and u[5.0] / 0.3 > 0.5
    assert u[0.5] < u[5.0] > u[50.0] and u[0.5] > 0.098


def test_effective_sample_size():
    K, m, sb, sw = 30, 400, 0.08, 0.73
    rho = sb**2 / (sb**2 + sw**2)
    assert sb**2 + sw**2 == pytest.approx(0.5393) and rho == pytest.approx(0.0119, abs=5e-5) and rho == pytest.approx(0.012, abs=5e-4)
    deff = 1 + (m - 1) * rho
    assert deff == pytest.approx(5.7, abs=0.05) and K * m / deff == pytest.approx(2092, abs=0.5)
    var = sb**2 / K + sw**2 / (K * m)
    assert var == pytest.approx((sb**2 + sw**2) / (K * m) * deff)
    naive = sqrt((sb**2 + sw**2) / (K * m))
    assert sqrt(var) == pytest.approx(0.0161, abs=5e-5) and naive == pytest.approx(0.0067, abs=5e-5)
    assert 1.96 * naive / sqrt(var) == pytest.approx(0.82, abs=0.005)
    assert 2 * stats.norm.sf(1.96 * naive / sqrt(var)) == pytest.approx(0.41, abs=0.005)
    with_pass = sqrt(0.05**2 / 3 + var)
    assert with_pass == pytest.approx(0.033, abs=0.0005)
    assert stats.t.ppf(0.975, 2) == pytest.approx(4.30, abs=0.005) and 4.30 * with_pass == pytest.approx(0.14, abs=0.005)
    assert 4.30 * with_pass / 1.5 == pytest.approx(0.095, abs=0.003)
    assert sb / sqrt(K) == pytest.approx(0.0146, abs=5e-5) and sw / sqrt(m) == pytest.approx(0.0365, abs=5e-5)


def test_led_line_modes():
    d, r, E_out = 0.40, 0.40, 1200.0
    G = r * d * E_out / (pi * (1 - d))
    assert G == pytest.approx(101.86, abs=0.005)
    eps_c, eps_d = 0.02, 0.001
    e_in, e_out = eps_c + eps_d / 2, eps_c - eps_d / 2
    fld = lambda L_in, L_out: (L_in - d * L_out) / (1 - d)
    R = r * E_out / pi
    F_hat = lambda F: fld((d * R + F) * (1 + e_in), (R + F) * (1 + e_out))
    intercept, slope = F_hat(0.0), F_hat(1.0) - F_hat(0.0)
    assert intercept == pytest.approx(G * eps_d) and intercept == pytest.approx(0.102, abs=0.0005)
    assert intercept / 1.5 == pytest.approx(0.068, abs=0.0005)
    assert slope == pytest.approx(1 + eps_c + (1 + d) / (2 * (1 - d)) * eps_d) and slope == pytest.approx(1.0212, abs=5e-5)
    assert (1 + d) / (2 * (1 - d)) == pytest.approx(1.167, abs=0.0005)
    assert 0.0212 / 0.06 == pytest.approx(0.35, abs=0.005) and 0.0212 / 0.03 == pytest.approx(0.71, abs=0.005)
    assert 0.102 / 0.032 == pytest.approx(3.2, abs=0.05)


def test_cumulative():
    p = 2 * stats.norm.sf(2)
    assert 1 - (1 - p) ** 30 == pytest.approx(0.75, abs=0.005)
    assert stats.norm.isf(0.05 / 30 / 2) == pytest.approx(3.14, abs=0.005)
    loss = lambda f: log(f) + 1 / (2 * f**2) - 0.5
    assert (log(2), loss(2.0), loss(0.5)) == pytest.approx((0.693, 0.32, 0.81), abs=0.005)
    assert loss(0.5) / loss(2.0) == pytest.approx(2.5, abs=0.05)
    assert 2 * stats.norm.sf(1) == pytest.approx(0.32, abs=0.005) and p == pytest.approx(0.046, abs=0.0005)
    # the loss formula against a direct expectation
    rng = np.random.default_rng(4)
    D = rng.standard_normal(1_000_000)
    direct = np.mean(stats.norm.logpdf(D, 0, 1) - stats.norm.logpdf(D, 0, 2.0))
    assert direct == pytest.approx(loss(2.0), abs=0.003)
