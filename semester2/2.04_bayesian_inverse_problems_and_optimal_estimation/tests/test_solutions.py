"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 2.4, recomputed.

The analytic numbers use the default scene. The numbers of the teaching model of the oxygen band are
recomputed with the forward model of the lab, copied here so that the test does not depend on the notebook.
"""
from math import log2, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse import spectra
from uqcourse.simulator import Scene

SC = Scene()
E_OUT, D, R, F = SC.E_out, SC.depth, SC.r, SC.F
E_IN = D * E_OUT
L_IN, L_OUT = R * E_IN / pi + F, R * E_OUT / pi + F
K = np.array([[E_IN / pi, 1.0], [E_OUT / pi, 1.0]])
G = np.linalg.inv(K)
GAIN_17 = R * E_IN / (pi * (1 - D))                     # the gain G of Week 1.7


def noise_sd(L, n_avg=1):
    return np.sqrt(150.0 * np.asarray(L, float) + 16.0) / 300.0 / np.sqrt(n_avg)


S_IN, S_OUT = noise_sd(L_IN), noise_sd(L_OUT)
S_EPS = np.diag([S_IN**2, S_OUT**2])
SIGMA = sqrt(G[1] @ S_EPS @ G[1])                       # noise of the FLD for one pixel-frame


# ----------------------------------------------------------------------------------------------
# notes section 2 and 4, P3, C2: the two-band camera as a matrix
# ----------------------------------------------------------------------------------------------
def test_two_band_matrix():
    assert (L_IN, L_OUT) == pytest.approx((62.6, 154.3), abs=0.05)
    assert K[:, 0] == pytest.approx([152.8, 382.0], abs=0.05)
    sv = np.linalg.svd(K, compute_uv=False)
    assert sv[0] == pytest.approx(411.4, abs=0.05) and sv[1] == pytest.approx(0.557, abs=0.0005)
    assert sv[0] / sv[1] == pytest.approx(738, abs=1)
    assert G[1] == pytest.approx([1 / (1 - D), -D / (1 - D)]) and G[1] == pytest.approx([1.667, -0.667], abs=0.0005)
    assert np.linalg.norm(G[1]) == pytest.approx(1.795, abs=0.0005) and 1 / sv[1] == pytest.approx(1.795, abs=0.0005)
    assert np.linalg.norm(G[1]) == pytest.approx(1.8, abs=0.05)
    assert G[0] == pytest.approx(np.array([-1, 1]) * pi / (E_OUT - E_IN)) and pi / (E_OUT - E_IN) == pytest.approx(0.004363, abs=5e-7)
    # differential and common mode (Week 1.6)
    diff = 1.667 * 62.6 / 2 + 0.667 * 154.3 / 2
    assert diff == pytest.approx(103.6, abs=0.05) and G[1] @ np.array([L_IN / 2, -L_OUT / 2]) == pytest.approx(103.6, abs=0.05)
    assert G @ (0.01 * np.array([L_IN, L_OUT])) == pytest.approx(0.01 * np.array([R, F]))
    assert 0.01 * F == pytest.approx(0.015)
    assert 0.01 * diff == pytest.approx(1.04, abs=0.005) and 0.01 * diff / F == pytest.approx(0.69, abs=0.005)
    # C2: the two errors in the singular directions of K
    U, s, Vt = np.linalg.svd(K)
    y = np.array([L_IN, L_OUT])
    common, differential = 0.01 * y, 0.01 * y * np.array([0.5, -0.5])
    assert common == pytest.approx([0.63, 1.54], abs=0.005) and differential == pytest.approx([0.31, -0.77], abs=0.005)
    assert abs(U[:, 1] @ common) == pytest.approx(0.008, abs=0.0005) and abs(U[:, 1] @ differential) == pytest.approx(0.58, abs=0.005)
    assert np.abs(U[:, 1]) == pytest.approx(np.array([1, D]) / sqrt(1 + D**2), abs=1e-4) and U[0, 1] * U[1, 1] < 0
    assert abs(U[:, 1] @ differential) / s[1] == pytest.approx(1.04, abs=0.005)
    assert abs(Vt[1, 1]) > 0.996 and abs(Vt[1, 0]) < 0.004
    U_rel = np.linalg.svd(K / y[:, None])[0]
    assert np.abs(U_rel) == pytest.approx(np.full((2, 2), 1 / sqrt(2)), abs=0.01) and U_rel[0, 1] * U_rel[1, 1] < 0
    # a third unknown (reflectance slope) leaves a null direction
    K3 = np.column_stack([K[:, 0], [0.0, -2.8 * E_OUT / pi], K[:, 1]])
    assert np.linalg.matrix_rank(K3) == 2


def test_exactly_determined_case():
    assert (S_IN, S_OUT) == pytest.approx((0.323, 0.507), abs=0.0005)
    terms = (G[1, 0] * S_IN) ** 2, (G[1, 1] * S_OUT) ** 2
    assert terms == pytest.approx((0.290, 0.114), abs=0.0005)
    assert 1.667**2 * 0.323**2 + 0.667**2 * 0.507**2 == pytest.approx(0.290 + 0.114, abs=0.001)
    S = G @ S_EPS @ G.T
    assert SIGMA == pytest.approx(0.636, abs=0.0005) and SIGMA == pytest.approx(0.64, abs=0.005) and SIGMA**2 == pytest.approx(0.405, abs=0.0005)
    assert SIGMA / F == pytest.approx(0.42, abs=0.005)
    assert sqrt(S[0, 0]) == pytest.approx(0.0026, abs=0.00005)
    assert 0.004363 * sqrt(0.323**2 + 0.507**2) == pytest.approx(0.0026, abs=0.00005)
    assert S[0, 1] == pytest.approx(-0.00151, abs=0.000005)
    assert -0.004363 * (1.667 * 0.323**2 + 0.667 * 0.507**2) == pytest.approx(-0.00151, abs=0.000005)
    assert S[0, 1] / sqrt(S[0, 0] * S[1, 1]) == pytest.approx(-0.90, abs=0.005)
    # the flat-prior limit of the optimal estimate (P3 b)
    S_a = 1e10 * np.diag([0.15**2, 1.0])
    S_hat = np.linalg.inv(K.T @ np.linalg.inv(S_EPS) @ K + np.linalg.inv(S_a))
    G_opt = S_hat @ K.T @ np.linalg.inv(S_EPS)
    assert G_opt == pytest.approx(G, rel=1e-6, abs=1e-9) and G_opt @ K == pytest.approx(np.eye(2), abs=1e-6)
    assert S_hat == pytest.approx(S, rel=1e-6)


# ----------------------------------------------------------------------------------------------
# Results 1 to 3 on random matrices
# ----------------------------------------------------------------------------------------------
def _random_problem(seed=0, m=7, n=4, nb=3):
    rng = np.random.default_rng(seed)
    K_, K_b = rng.normal(size=(m, n)), rng.normal(size=(m, nb))
    spd = lambda k: (lambda M: M @ M.T + k * np.eye(len(M)))(rng.normal(size=(k, k)))
    return rng, K_, K_b, spd(m), spd(n), spd(nb)


def test_result_1_two_forms_and_week_1_9():
    rng, K_, _, S_e, S_a, _ = _random_problem()
    x_a, y = rng.normal(size=4), rng.normal(size=7)
    S_hat = np.linalg.inv(K_.T @ np.linalg.inv(S_e) @ K_ + np.linalg.inv(S_a))
    G_n = S_hat @ K_.T @ np.linalg.inv(S_e)
    G_m = S_a @ K_.T @ np.linalg.inv(K_ @ S_a @ K_.T + S_e)
    assert G_n == pytest.approx(G_m)
    lhs = K_.T @ np.linalg.inv(S_e) @ (K_ @ S_a @ K_.T + S_e)
    assert lhs == pytest.approx((K_.T @ np.linalg.inv(S_e) @ K_ + np.linalg.inv(S_a)) @ S_a @ K_.T)
    m_N = S_hat @ (np.linalg.inv(S_a) @ x_a + K_.T @ np.linalg.inv(S_e) @ y)          # Week 1.9
    assert x_a + G_n @ (y - K_ @ x_a) == pytest.approx(m_N)
    # the minimiser of the regularised cost function is the same point
    J = lambda x: (y - K_ @ x) @ np.linalg.inv(S_e) @ (y - K_ @ x) + (x - x_a) @ np.linalg.inv(S_a) @ (x - x_a)
    for _ in range(20):
        assert J(m_N + 0.1 * rng.normal(size=4)) > J(m_N)


def test_result_2_averaging_kernel_dofs_information():
    _, K_, _, S_e, S_a, _ = _random_problem(1)
    S_hat = np.linalg.inv(K_.T @ np.linalg.inv(S_e) @ K_ + np.linalg.inv(S_a))
    A = S_hat @ K_.T @ np.linalg.inv(S_e) @ K_
    assert A == pytest.approx(np.eye(4) - S_hat @ np.linalg.inv(S_a))
    Kt = np.linalg.inv(np.linalg.cholesky(S_e)) @ K_ @ np.linalg.cholesky(S_a)
    lam = np.linalg.svd(Kt, compute_uv=False)
    assert np.trace(A) == pytest.approx(np.sum(lam**2 / (1 + lam**2)))
    H = 0.5 * (np.linalg.slogdet(S_a)[1] - np.linalg.slogdet(S_hat)[1]) / np.log(2)
    assert H == pytest.approx(0.5 * np.sum(np.log2(1 + lam**2)))


def test_result_3_error_decomposition():
    rng, K_, K_b, S_e, S_a, S_b = _random_problem(2)
    S_hat = np.linalg.inv(K_.T @ np.linalg.inv(S_e) @ K_ + np.linalg.inv(S_a))
    G_ = S_hat @ K_.T @ np.linalg.inv(S_e)
    A = G_ @ K_
    # (i) the identity, for one draw of everything and a forward model that is linear in x and b
    x_a, b_hat = rng.normal(size=4), rng.normal(size=3)
    f = lambda x, b: 0.3 + K_ @ x + K_b @ b
    x, b, eps = rng.normal(size=4), rng.normal(size=3), rng.normal(size=7)
    x_ret = x_a + G_ @ (f(x, b) + eps - f(x_a, b_hat))
    assert x_ret - x == pytest.approx((A - np.eye(4)) @ (x - x_a) + G_ @ eps + G_ @ K_b @ (b - b_hat))
    # it holds for any gain, not only the optimal one
    G_any = rng.normal(size=(4, 7))
    x_ret = x_a + G_any @ (f(x, b) + eps - f(x_a, b_hat))
    assert x_ret - x == pytest.approx((G_any @ K_ - np.eye(4)) @ (x - x_a) + G_any @ eps + G_any @ K_b @ (b - b_hat))
    # (iii) S_s + S_m = S_hat when the ensemble is the prior
    S_s = (A - np.eye(4)) @ S_a @ (A - np.eye(4)).T
    S_m = G_ @ S_e @ G_.T
    assert S_s == pytest.approx(S_hat @ np.linalg.inv(S_a) @ S_hat)
    assert S_s + S_m == pytest.approx(S_hat)
    # (ii) by Monte Carlo, with a narrower ensemble and model-parameter errors
    n = 200_000
    S_ens = S_a / 4
    xs = rng.multivariate_normal(x_a, S_ens, n)
    bs = rng.multivariate_normal(b_hat, S_b, n)
    es = rng.multivariate_normal(np.zeros(7), S_e, n)
    err = (xs - x_a) @ (A - np.eye(4)).T + es @ G_.T + (bs - b_hat) @ (G_ @ K_b).T
    pred = (A - np.eye(4)) @ S_ens @ (A - np.eye(4)).T + S_m + G_ @ K_b @ S_b @ K_b.T @ G_.T
    scale = np.sqrt(np.outer(np.diag(pred), np.diag(pred)))
    assert np.max(np.abs(np.cov(err.T) - pred) / scale) < 0.02
    assert np.all(np.diag(pred) > np.diag(S_hat) * 0) and np.abs(err.mean(axis=0)).max() < 0.02 * np.sqrt(np.diag(pred)).max()


# ----------------------------------------------------------------------------------------------
# notes section 9, P1, C1: optimal estimation of one number
# ----------------------------------------------------------------------------------------------
def test_scalar_retrieval():
    s2 = SIGMA**2
    assert 1 / 0.405 == pytest.approx(2.469, abs=0.0005) and 1 / SIGMA == pytest.approx(1.57, abs=0.005)
    S_hat = 1 / (1 / s2 + 1)
    A = 1 / (1 + s2)
    lam = 1 / SIGMA
    assert A == pytest.approx(lam**2 / (1 + lam**2)) and A == pytest.approx(0.712, abs=0.0005) and 1 / 1.405 == pytest.approx(0.712, abs=0.0005)
    assert S_hat == pytest.approx(0.288, abs=0.0005) and 0.712 * 0.405 == pytest.approx(0.288, abs=0.0005)
    assert sqrt(S_hat) == pytest.approx(0.537, abs=0.0005)
    assert 0.5 * log2(1 + lam**2) == pytest.approx(0.90, abs=0.005)
    assert 1 + A * (1.9 - 1) == pytest.approx(1.641, abs=0.0005)
    bias, meas = (A - 1) * (1.5 - 1), A * SIGMA
    assert bias == pytest.approx(-0.144, abs=0.0005) and meas == pytest.approx(0.453, abs=0.0005)
    assert sqrt(bias**2 + meas**2) == pytest.approx(0.475, abs=0.0005) and sqrt(bias**2 + meas**2) < sqrt(S_hat)
    S_s, S_m = (1 - A) ** 2 * 1.0, meas**2
    assert (S_s, S_m) == pytest.approx((0.083, 0.205), abs=0.0005) and S_s + S_m == pytest.approx(S_hat)
    assert sqrt(S_s) == pytest.approx(0.288, abs=0.0005)
    # pixel-frames for A >= 0.95
    assert 0.405 * 19 == pytest.approx(7.7, abs=0.05) and 1 / (1 + s2 / 8) >= 0.95 > 1 / (1 + s2 / 7)
    # six frames
    s6 = SIGMA / sqrt(6)
    assert s6 == pytest.approx(0.260, abs=0.0005) and 1 / (1 + s6**2) == pytest.approx(0.937, abs=0.0005)
    assert sqrt(s6**2 / (1 + s6**2)) == pytest.approx(0.251, abs=0.0005)
    assert 0.135 / s6 == pytest.approx(0.5, abs=0.03)


def test_fixed_truth_coverage():
    A, post = 1 / (1 + SIGMA**2), sqrt(SIGMA**2 / (1 + SIGMA**2))
    bias, samp = (A - 1) * (3.0 - 1.0), A * SIGMA
    assert bias == pytest.approx(-0.576, abs=0.0005) and 1.96 * post == pytest.approx(1.052, abs=0.0005)
    lo, hi = (-1.96 * post - bias) / samp, (1.96 * post - bias) / samp
    assert (lo, hi) == pytest.approx((-1.05, 3.60), abs=0.005)
    assert stats.norm.cdf(hi) - stats.norm.cdf(lo) == pytest.approx(0.85, abs=0.005)
    # averaged over the prior the coverage is 95 %: by simulation
    rng = np.random.default_rng(0)
    truth = 1 + rng.standard_normal(400_000)
    est = 1 + A * (truth + SIGMA * rng.standard_normal(400_000) - 1)
    assert np.mean(np.abs(est - truth) < 1.959964 * post) == pytest.approx(0.95, abs=0.002)


# ----------------------------------------------------------------------------------------------
# P4: degrees of freedom and information from given singular values
# ----------------------------------------------------------------------------------------------
def test_dofs_and_bits_from_singular_values():
    lam = np.array([278.0, 13.1, 2.36])
    per = lam**2 / (1 + lam**2)
    assert per == pytest.approx([0.99999, 0.99421, 0.84778], abs=0.000005) and per.sum() == pytest.approx(2.842, abs=0.0005)
    assert np.log2(1 + lam**2) == pytest.approx([16.24, 7.43, 2.72], abs=0.005)
    assert 0.5 * np.log2(1 + lam**2).sum() == pytest.approx(13.19, abs=0.005)
    lam100 = 10 * lam
    assert np.sum(lam100**2 / (1 + lam100**2)) == pytest.approx(2.998, abs=0.0005)
    assert 0.5 * np.log2(1 + lam100**2).sum() == pytest.approx(23.04, abs=0.005)
    assert log2(10) == pytest.approx(3.3, abs=0.03)
    lam2 = np.array([133.3, 1.84])
    per2 = lam2**2 / (1 + lam2**2)
    assert per2 == pytest.approx([0.99994, 0.77198], abs=0.000005) and per2.sum() == pytest.approx(1.772, abs=0.0005)


# ----------------------------------------------------------------------------------------------
# notes section 6, P5: the model-parameter error of the two-band camera
# ----------------------------------------------------------------------------------------------
def test_model_parameter_budget():
    K_b = np.array([R * E_OUT / pi, 0.0])
    assert K_b[0] == pytest.approx(152.8, abs=0.05)
    dF_dd = (G @ K_b)[1]
    assert dF_dd == pytest.approx(R * E_OUT / (pi * (1 - D))) and dF_dd == pytest.approx(254.6, abs=0.05)
    assert 152.8 / 0.6 == pytest.approx(254.6, abs=0.1)
    assert (F - L_OUT) / (1 - D) == pytest.approx(-dF_dd)                        # Week 1.7, with respect to the assumed depth
    assert D * dF_dd == pytest.approx(GAIN_17) and GAIN_17 == pytest.approx(101.86, abs=0.005) and GAIN_17 == pytest.approx(102, abs=0.5)
    # a direct check of the sign: the world has d + delta, the retrieval assumes d
    delta = 1e-4
    y_true = np.array([R * (D + delta) * E_OUT / pi + F, L_OUT])
    assert (G @ y_true)[1] - F == pytest.approx(dF_dd * delta, rel=1e-6)
    c = np.array([GAIN_17 * 0.001, GAIN_17 * 0.37 * 0.002, 0.0092 * 5])
    assert c == pytest.approx([0.102, 0.075, 0.046], abs=0.0006)
    total = sqrt(np.sum(c**2))
    assert total == pytest.approx(0.135, abs=0.0005)
    assert (SIGMA / total) ** 2 == pytest.approx(22, abs=0.5) and (0.636 / 0.135) ** 2 == pytest.approx(22, abs=0.5)
    plot = SIGMA / sqrt(6000)
    assert plot == pytest.approx(0.0082, abs=0.00005) and plot == pytest.approx(0.008, abs=0.0005)
    assert sqrt(plot**2 + total**2) == pytest.approx(0.135, abs=0.0005) and total / plot == pytest.approx(16, abs=0.5)
    # the reflectance slope as a model parameter
    K_a = np.array([0.0, -2.8 * E_OUT / pi])
    assert K_a[1] == pytest.approx(-1069.5, abs=0.05)
    assert (G @ K_a)[1] == pytest.approx(713, abs=0.5) and (G @ K_a)[1] * 0.0002 == pytest.approx(0.143, abs=0.0005)
    y_true = np.array([L_IN, (R - 2.8 * 0.0002) * E_OUT / pi + F])
    assert (G @ y_true)[1] - F == pytest.approx(0.143, abs=0.0005)


# ----------------------------------------------------------------------------------------------
# the teaching model of the oxygen band (forward model of the lab)
# ----------------------------------------------------------------------------------------------
WL = spectra.grid(750.0, 778.0)
LAM0 = spectra.IN_CENTRE
TAU_COLUMN = spectra.o2_optical_depth(WL, 1.0, spectra.GAMMA_COLUMN)
TAU_PATH = spectra.o2_optical_depth(WL, 1.0, spectra.GAMMA_SURFACE)
H_F = spectra.fluorescence_shape(WL)
CENTRES = np.array([753.0, 756.0, 757.9, 760.0, 760.7, 761.4, 764.0, 775.0])
IN, OUT = 4, 2
X_TRUE = np.array([0.40, 0.0002, 1.5])
S_A = np.diag([0.15**2, 0.001**2, 1.0**2])


def jacobian(centres, b=(0.0, 30.0, 30.0), fwhm=1.0):
    shift, height, sza = b
    Rsp = np.exp(-0.5 * ((WL[None, :] - (np.asarray(centres, float)[:, None] + shift)) / (fwhm / 2.354820045)) ** 2)
    Rsp /= Rsp.sum(axis=1, keepdims=True)
    T_up = np.exp(-height / spectra.SCALE_HEIGHT_M * TAU_PATH)
    E = 1200.0 * np.exp(-spectra.airmass(sza) * TAU_COLUMN)
    return np.column_stack([Rsp @ (E * T_up) / np.pi, Rsp @ ((WL - LAM0) * E * T_up) / np.pi, Rsp @ (H_F * T_up)])


@pytest.fixture(scope="module")
def K8():
    return jacobian(CENTRES)


def test_teaching_model_two_bands(K8):
    K2 = K8[np.ix_([IN, OUT], [0, 2])]
    G2 = np.linalg.inv(K2)
    d, h_in, h_out = K2[0, 0] / K2[1, 0], K2[0, 1], K2[1, 1]
    assert G2[1] == pytest.approx(np.array([1, -d]) / (h_in - d * h_out)) and G2[1] == pytest.approx([1.83, -0.73], abs=0.005)
    assert np.linalg.norm(G2[1]) == pytest.approx(1.97, abs=0.005) and h_in - d * h_out == pytest.approx(0.546, abs=0.0005)
    y = K8 @ X_TRUE
    assert y[[IN, OUT]] == pytest.approx([62, 154], abs=0.5)
    assert G2[1] @ (y[[IN, OUT]] * np.array([0.5, -0.5])) == pytest.approx(113, abs=0.5)
    # the slope seen as fluorescence: +0.16 here, +0.14 in Week 1.7
    assert (G2 @ K8[[IN, OUT], 1])[1] * 0.0002 == pytest.approx(0.16, abs=0.005)


def test_teaching_model_eight_channels(K8):
    y = K8 @ X_TRUE
    S_e = np.diag(noise_sd(y) ** 2)
    lam = np.linalg.svd((K8 / noise_sd(y)[:, None]) @ np.sqrt(S_A), compute_uv=False)
    assert lam == pytest.approx([278, 13.1, 2.36], rel=0.003)
    S_hat = np.linalg.inv(K8.T @ np.linalg.inv(S_e) @ K8 + np.linalg.inv(S_A))
    A = S_hat @ K8.T @ np.linalg.inv(S_e) @ K8
    assert np.trace(A) == pytest.approx(2.84, abs=0.005) and A[2, 2] == pytest.approx(0.85, abs=0.005)
    assert 1 / (1 + 2.36**2) == pytest.approx(0.15, abs=0.005) and 0.2**2 / (1 + 0.2**2) == pytest.approx(0.04, abs=0.005)


def test_teaching_model_sensitivities():
    wl = spectra.grid()
    E = spectra.irradiance(wl)
    depth = lambda s: spectra.band_depth(wl, E, 760.7 + s, 757.9 + s)
    assert (np.log(depth(1e-3)) - np.log(depth(-1e-3))) / 2e-3 == pytest.approx(0.37, abs=0.005)
    R_in = spectra.gaussian_response(wl, 760.7)
    T = spectra.transmittance_path(wl, 30.0)
    kappa_r = (1 - spectra.band_mean(wl, E * T, R_in) / spectra.band_mean(wl, E, R_in)) / 30.0
    kappa_F = (1 - spectra.band_mean(wl, T, R_in)) / 30.0
    assert GAIN_17 * kappa_r + F * kappa_F / (1 - D) == pytest.approx(0.0092, abs=0.0001)      # Week 1.8, per metre


def test_second_order_error_at_the_depth_minimum():
    c_min = 760.391
    scan = np.arange(760.30, 760.50, 0.001)
    depth = np.array([jacobian([c, 757.9])[0, 0] for c in scan])
    assert scan[np.argmin(depth)] == pytest.approx(c_min, abs=0.0015)
    x = np.array([0.40, 1.5])
    K0 = jacobian([c_min, 757.9])[:, [0, 2]]
    G0 = np.linalg.inv(K0)
    shifts = np.array([-0.06, -0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04, 0.06])
    err = np.array([(G0 @ (jacobian([c_min, 757.9], (s, 30.0, 30.0))[:, [0, 2]] @ x))[1] - 1.5 for s in shifts])
    assert np.all(err > 0), "the error is one-sided"
    c2, c1, _ = np.polyfit(shifts, err, 2)
    assert c2 == pytest.approx(88, abs=1.0) and abs(c1) * 0.03 < 0.1 * c2 * 0.03**2
    s = sqrt(G0[1] @ np.diag(noise_sd(K0 @ x, 100) ** 2) @ G0[1])
    assert s == pytest.approx(0.062, abs=0.0005)
    # first-order sensitivity on the flank, for comparison (lab, A3 and A4)
    Kf = jacobian([760.7, 757.9])[:, [0, 2]]
    e = [(np.linalg.inv(Kf) @ (jacobian([760.7, 757.9], (t, 30.0, 30.0))[:, [0, 2]] @ x))[1] for t in (-0.001, 0.001)]
    assert (e[1] - e[0]) / 0.002 == pytest.approx(41, abs=0.5) and (e[1] - e[0]) / 0.002 * 0.03 == pytest.approx(1.2, abs=0.05)


def test_second_order_moments():
    c, sd, s = 88.0, 0.03, 0.062
    mean = c * sd**2
    var = 2 * c**2 * sd**4 + s**2
    assert mean == pytest.approx(0.0792, abs=0.00005) and mean == pytest.approx(0.079, abs=0.0005)
    assert var == pytest.approx(0.01639, abs=0.000005) and sqrt(var) == pytest.approx(0.128, abs=0.0005)
    assert 2 * 0.0792**2 + 0.062**2 == pytest.approx(0.01639, abs=0.000005)
    assert 8 * c**3 * sd**6 / var**1.5 == pytest.approx(1.89, abs=0.005)
    assert 8 * 0.0792**3 / 0.01639**1.5 == pytest.approx(1.89, abs=0.005)
    assert sqrt(var) / s == pytest.approx(2, abs=0.1)
    # the moments of Z^2, and the three formulas, by simulation
    rng = np.random.default_rng(1)
    z2 = rng.standard_normal(2_000_000) ** 2
    assert (z2.mean(), z2.var(), np.mean((z2 - 1) ** 3)) == pytest.approx((1, 2, 8), rel=0.02)
    e = c * sd**2 * z2 + s * rng.standard_normal(2_000_000)
    assert (e.mean(), e.std(), stats.skew(e)) == pytest.approx((mean, sqrt(var), 1.89), rel=0.02)
    # where the systematic part alone exceeds the reported interval
    assert 1.96 * s == pytest.approx(0.122, abs=0.0005)
    d_lim = sqrt(1.96 * s / c)
    assert d_lim == pytest.approx(0.037, abs=0.0005) and d_lim / sd == pytest.approx(1.24, abs=0.005)
    assert 2 * stats.norm.sf(d_lim / sd) == pytest.approx(0.22, abs=0.005)
    cover = integrate.quad(lambda z: stats.norm.pdf(z) * (stats.norm.cdf(1.96 - c * (sd * z) ** 2 / s)
                                                           - stats.norm.cdf(-1.96 - c * (sd * z) ** 2 / s)), -8, 8)[0]
    assert cover == pytest.approx(0.73, abs=0.005)


# ----------------------------------------------------------------------------------------------
# notes section 8, P6 d: a prior per pixel against a prior on the function
# ----------------------------------------------------------------------------------------------
def test_white_prior_depends_on_the_grid():
    n, sa2, s2 = 200, 0.4**2, 0.26**2
    dofs = lambda k: n * k * sa2 / (sa2 + k * s2)
    assert (0.4**2, 0.26**2, 4 * 0.26**2) == pytest.approx((0.16, 0.0676, 0.2704))
    assert dofs(1) == pytest.approx(140.6, abs=0.05) and dofs(4) == pytest.approx(297.4, abs=0.05)
    assert round(dofs(1)) == 141 and round(dofs(4)) == 297
    assert n * sa2 / s2 == pytest.approx(473, abs=0.5) and dofs(1e9) == pytest.approx(n * sa2 / s2, rel=1e-6)
    assert dofs(4) / dofs(1) > 2


def test_function_prior_does_not():
    def dofs(s, var_e, ell=15.0, sd_a=0.4, sd_0=1.0):
        S_a = sd_0**2 + sd_a**2 * np.exp(-0.5 * (s[:, None] - s[None, :]) ** 2 / ell**2)
        return np.trace(S_a @ np.linalg.inv(S_a + var_e * np.eye(len(s))))
    coarse = dofs(np.arange(200.0), 0.26**2)
    fine = dofs(np.arange(800.0) / 4, 4 * 0.26**2)
    assert coarse == pytest.approx(13.3, abs=0.05) and fine == pytest.approx(13.3, abs=0.05)
    # with a free level the rows of A sum to one: a common error passes through
    s = np.arange(200.0)
    S_a = 1.0 + 0.4**2 * np.exp(-0.5 * (s[:, None] - s[None, :]) ** 2 / 15.0**2)
    A = S_a @ np.linalg.inv(S_a + 0.26**2 * np.eye(200))
    assert A[100].sum() == pytest.approx(1.0, abs=0.002)
