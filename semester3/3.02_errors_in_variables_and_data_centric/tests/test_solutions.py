"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.2, recomputed."""
from math import log, pi, sqrt

import numpy as np
import pytest
from scipy import stats

E_IN, E_OUT, D = 480.0, 1200.0, 0.40
G = np.array([E_IN, E_OUT]) / pi
X0 = 0.40 * G + 1.5
BETA = np.array([1.0, -D]) / (1 - D)
VAR_R, VAR_F = 0.2**2 / 12, 3.0**2 / 12
S_XI = VAR_R * np.outer(G, G) + VAR_F * np.ones((2, 2))
S_DELTA = np.diag((0.005 * X0) ** 2)
SIG2 = float(BETA @ S_DELTA @ BETA)
SIG = sqrt(SIG2)
LAM = VAR_F / (VAR_F + SIG2)
EFFECTS = {"noise": (0.005, 0.005, 0.0), "band": (0.0015, 0.0015, 0.0), "common": (0.02, 0.02, 1.0)}


def cov(x, names):
    S = np.zeros((2, 2))
    for n in names:
        ui, uo, rho = EFFECTS[n]
        a, b = x[0] * ui, x[1] * uo
        S += np.array([[a * a, rho * a * b], [rho * a * b, b * b]])
    return S


def test_case_study_constants():
    assert G == pytest.approx([152.79, 381.97], abs=0.005)
    assert X0 == pytest.approx([62.6155, 154.2887], abs=5e-5)
    assert BETA == pytest.approx([1.6667, -0.6667], abs=5e-5)
    assert np.sqrt(np.diag(S_DELTA)) == pytest.approx([0.313, 0.771], abs=0.0005)
    assert SIG == pytest.approx(0.733, abs=0.0005) and SIG2 == pytest.approx(0.5368, abs=0.00005) and SIG2 == pytest.approx(0.537, abs=0.0005)
    assert sqrt(VAR_F) == pytest.approx(0.866, abs=0.0005) and VAR_R == pytest.approx(0.00333, abs=0.000005)
    assert S_XI[0, 0] == pytest.approx(78.565, abs=0.001) and S_XI[1, 1] == pytest.approx(487.092, abs=0.001) and S_XI[0, 1] == pytest.approx(195.287, abs=0.001)
    assert S_XI[0, 1] / sqrt(S_XI[0, 0] * S_XI[1, 1]) == pytest.approx(0.9983, abs=0.00005)
    ev = np.linalg.eigvalsh(S_XI)
    assert ev[1] / ev[0] == pytest.approx(2435, abs=1)
    assert BETA[0] * X0[0] == pytest.approx(104.36, abs=0.005) and -BETA[1] * X0[1] == pytest.approx(102.86, abs=0.005)


def test_attenuation():
    Lam = np.linalg.solve(S_XI + S_DELTA, S_XI)
    b = Lam @ BETA
    assert b == pytest.approx([0.971, -0.387], abs=0.0005)
    assert 1 - b / BETA == pytest.approx([0.42, 0.42], abs=0.005)
    assert b.sum() == pytest.approx(0.584, abs=0.0005) and b @ G == pytest.approx(0.43, abs=0.005)
    assert LAM == pytest.approx(0.583, abs=0.0005) and sqrt(LAM) == pytest.approx(0.763, abs=0.0005)
    floor, spread = sqrt((b - BETA) @ S_XI @ (b - BETA)), sqrt(b @ S_DELTA @ b)
    assert (floor, spread) == pytest.approx((0.361, 0.426), abs=0.0005)
    assert sqrt(floor**2 + spread**2) == pytest.approx(0.559, abs=0.0005)
    assert (SIG2 - spread**2) / floor**2 == pytest.approx(2.7, abs=0.05)
    assert (0.361**2, 0.426**2) == pytest.approx((0.1306, 0.1816), abs=0.0003) and (0.5368 - 0.1816) / 0.1306 == pytest.approx(2.72, abs=0.005)
    assert sqrt(floor**2 + spread**2 / 3) > SIG / sqrt(3) and sqrt(floor**2 + spread**2 / 2) < SIG / sqrt(2)


def test_attenuation_by_simulation():
    rng = np.random.default_rng(0)
    n = 400_000
    xi = np.outer(rng.uniform(0.30, 0.50, n), G) + rng.uniform(0, 3, n)[:, None]
    F = xi @ BETA
    x = xi + 0.005 * X0 * rng.standard_normal(xi.shape)
    S_xx = np.cov(x.T)
    s_xy = ((x - x.mean(0)) * (F - F.mean())[:, None]).sum(0) / (n - 1)
    assert np.linalg.solve(S_xx, s_xy) == pytest.approx([0.971, -0.387], abs=0.005)
    assert np.linalg.solve(S_xx - S_DELTA, s_xy) == pytest.approx(BETA, abs=0.02)
    # Berkson error: the nominal value is exact, the truth scatters around it; and noise in y alone
    nominal = xi
    truth = nominal + 0.005 * X0 * rng.standard_normal(xi.shape)
    y = truth @ BETA + 0.3 * rng.standard_normal(n)
    s_ny = ((nominal - nominal.mean(0)) * (y - y.mean())[:, None]).sum(0) / (n - 1)
    assert np.linalg.solve(np.cov(nominal.T), s_ny) == pytest.approx(BETA, abs=0.02)


def test_three_variances_and_coverage():
    assert (SIG, sqrt(LAM) * SIG, LAM * SIG) == pytest.approx((0.733, 0.559, 0.427), abs=0.0005)
    assert 1.96 * sqrt(LAM) == pytest.approx(1.496, abs=0.0005)
    assert 2 * stats.norm.cdf(1.96 * sqrt(LAM)) - 1 == pytest.approx(0.865, abs=0.0005)
    assert (1 / VAR_F + 1 / SIG2) ** -0.5 == pytest.approx(0.559, abs=0.0005)


def test_tweedie_uniform_population():
    a = 1.5 / SIG
    assert (a, stats.norm.pdf(a), 2 * stats.norm.cdf(a) - 1) == pytest.approx((2.047, 0.0491, 0.9594), abs=0.0005)
    slope_centre = 1 - 2 * a * stats.norm.pdf(a) / (2 * stats.norm.cdf(a) - 1)
    assert slope_centre == pytest.approx(0.791, abs=0.0005) and 1 - slope_centre == pytest.approx(0.21, abs=0.005)
    post = lambda y: stats.truncnorm((0 - y) / SIG, (3 - y) / SIG, loc=y, scale=SIG)
    assert post(1.5).var() / SIG2 == pytest.approx(slope_centre, abs=1e-6)
    assert post(0.0).var() / SIG2 == pytest.approx(0.36, abs=0.005) and post(3.0).var() / SIG2 == pytest.approx(0.36, abs=0.005)
    assert post(0.0).mean() == pytest.approx(0.58, abs=0.005)
    # Tweedie: the slope of the posterior mean is the posterior variance over the noise variance
    m = lambda y: post(y).mean()
    for y0 in (0.2, 1.5, 2.6):
        assert (m(y0 + 1e-4) - m(y0 - 1e-4)) / 2e-4 == pytest.approx(post(y0).var() / SIG2, rel=1e-4)
    # and the Gaussian case: slope lambda, posterior variance lambda sigma^2
    tau2, s2 = 0.75, SIG2
    assert tau2 * s2 / (tau2 + s2) == pytest.approx(LAM * s2)


def test_beyond_first_order_on_the_sigmoid():
    post = lambda y: stats.truncnorm((0 - y) / SIG, (3 - y) / SIG, loc=y, scale=SIG)
    m = lambda y: post(y).mean()
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    expect = {1.5: (0.791, 0.579, 0.489, 1.18, 0.0, 0.0), 0.2: (0.426, 0.312, 0.341, 0.92, 0.079, 0.090)}
    for y0, (slope_q, first_q, actual_q, ratio_q, shift_q, bias_q) in expect.items():
        vals = np.array([m(y0 + SIG * zz) for zz in z])
        mean, sd = w @ vals, sqrt(w @ (vals - w @ vals) ** 2)
        h = 1e-3
        slope, curv = (m(y0 + h) - m(y0 - h)) / (2 * h), (m(y0 + h) - 2 * m(y0) + m(y0 - h)) / h**2
        assert (slope, slope * SIG, sd) == pytest.approx((slope_q, first_q, actual_q), abs=0.0006)
        assert slope * SIG / sd == pytest.approx(ratio_q, abs=0.005)
        assert mean - m(y0) == pytest.approx(shift_q, abs=0.0006) and 0.5 * curv * SIG2 == pytest.approx(bias_q, abs=0.0006)


def test_budget_through_the_retrieval():
    S = cov(X0, EFFECTS)
    assert S == pytest.approx(np.array([[1.675, 3.864], [3.864, 10.171]]), abs=0.0006)
    assert S[0, 1] / sqrt(S[0, 0] * S[1, 1]) == pytest.approx(0.936, abs=0.0005)
    S_cal = cov(X0, ("band", "common"))
    assert S_cal[0, 1] / sqrt(S_cal[0, 0] * S_cal[1, 1]) == pytest.approx(0.9944, abs=0.00005)
    u = {k: sqrt(BETA @ cov(X0, (k,)) @ BETA) for k in EFFECTS}
    assert (u["noise"], u["band"], u["common"]) == pytest.approx((0.733, 0.220, 0.030), abs=0.0005)
    u_cal, u_all = sqrt(BETA @ S_cal @ BETA), sqrt(BETA @ S @ BETA)
    assert (u_cal, u_all) == pytest.approx((0.222, 0.765), abs=0.0006)
    u_diag = sqrt(BETA**2 @ np.diag(S_cal))
    assert u_diag == pytest.approx(2.94, abs=0.005) and u_diag / u_cal == pytest.approx(13.2, abs=0.06)
    u_field = sqrt(u["noise"] ** 2 / 100 + u["band"] ** 2 + u["common"] ** 2)
    assert u_field == pytest.approx(0.234, abs=0.0006) and u_all / 10 == pytest.approx(0.077, abs=0.0006)
    assert u_field / (u_all / 10) == pytest.approx(3.1, abs=0.06)
    # the explicit 200 x 200 covariance of 100 identical pixels gives the same number
    n = 100
    big = np.zeros((2 * n, 2 * n))
    for name, (ui, uo, rho) in EFFECTS.items():
        s = np.tile(X0 * np.array([ui, uo]), n)
        band = np.array([[1.0, rho], [rho, 1.0]])
        pix = np.eye(n) if name == "noise" else np.ones((n, n))
        big += np.kron(pix, band) * np.outer(s, s)
    j = np.tile(BETA, n) / n
    assert sqrt(j @ big @ j) == pytest.approx(u_field, rel=1e-9)


def test_p3_jacobian_by_hand():
    W, v = np.array([[1.0, -1.0], [0.5, 0.5]]), np.array([2.0, 1.0])
    f = lambda x: v @ np.tanh(W @ x)
    jac = lambda x: (v * (1 - np.tanh(W @ x) ** 2)) @ W
    x = np.array([1.0, 0.8])
    assert W @ x == pytest.approx([0.2, 0.9]) and np.tanh(W @ x) == pytest.approx([0.1974, 0.7163], abs=0.00005)
    assert 1 - np.tanh(W @ x) ** 2 == pytest.approx([0.9610, 0.4869], abs=0.00005)
    J = jac(x)
    assert J == pytest.approx([2.166, -1.679], abs=0.0005)
    numeric = [(f(x + h) - f(x - h)) / 2e-6 for h in (np.array([1e-6, 0]), np.array([0, 1e-6]))]
    assert J == pytest.approx(numeric, abs=1e-6)
    assert (J[0] ** 2, J[1] ** 2) == pytest.approx((4.690, 2.818), abs=0.0005) and J @ J == pytest.approx(7.507, abs=0.0006)
    var = 0.01 * (J @ np.array([[1, 0.95], [0.95, 1]]) @ J)
    assert var / 0.01 == pytest.approx(0.601, abs=0.0006) and sqrt(var) == pytest.approx(0.0775, abs=0.00005)
    assert sqrt(0.01 * J @ J) == pytest.approx(0.274, abs=0.0005) and sqrt(0.01 * J @ J) / sqrt(var) == pytest.approx(3.5, abs=0.05)
    x = np.array([10.0, 8.0])
    Dfar = 1 - np.tanh(W @ x) ** 2
    assert np.tanh(2.0) == pytest.approx(0.9640, abs=0.00005) and Dfar[0] == pytest.approx(0.0707, abs=0.00005) and Dfar[1] == pytest.approx(6e-8, rel=0.03)
    Jfar = jac(x)
    assert Jfar == pytest.approx([0.141, -0.141], abs=0.0005)
    assert sqrt(0.01 * (Jfar @ np.array([[1, 0.95], [0.95, 1]]) @ Jfar)) == pytest.approx(0.0045, abs=0.00005)


def test_p4_invariance():
    J = np.array([1.650, -0.660])
    assert 1.650 / 0.660 == pytest.approx(2.5) and J @ G == pytest.approx(0.0, abs=1e-9) and J.sum() == pytest.approx(0.990)
    assert J @ X0 == pytest.approx(1.485, abs=0.0005) and 0.02 * (J @ X0) == pytest.approx(0.0297, abs=0.00005)
    terms = J * X0
    assert np.abs(terms) == pytest.approx([103.32, 101.83], abs=0.005)
    assert np.hypot(*terms) == pytest.approx(145.06, abs=0.01) and 0.0015 * np.hypot(*terms) == pytest.approx(0.218, abs=0.0005)
    J2 = np.array([1.650, -2 / 3])
    assert (J2[0] * G[0], -J2[1] * G[1]) == pytest.approx((252.10, 254.65), abs=0.005)
    assert J2 @ G == pytest.approx(-2.55, abs=0.005) and 0.1 * (J2 @ G) == pytest.approx(-0.255, abs=0.0005)
    assert 0.255 / 1.5 == pytest.approx(0.17, abs=0.005) and -J2[1] / J2[0] == pytest.approx(0.404, abs=0.0005)
    assert (-J2[1] / J2[0]) / D - 1 == pytest.approx(0.01, abs=0.0005)
    gain_d = 0.40 * E_IN / (pi * (1 - D))                     # Week 1.7: G = r E_in / (pi (1 - d))
    assert gain_d == pytest.approx(101.86, abs=0.005) and 0.01 * gain_d == pytest.approx(1.02, abs=0.005)
    assert 0.01 * gain_d / 4 == pytest.approx(0.255, abs=0.003)


def test_label_noise_and_annotators():
    prior = np.array([0.30, 0.35, 0.35])
    T = np.array([[0.95, 0.05, 0.0], [0.0, 0.65, 0.35], [0.0, 0.05, 0.95]])
    assert T.sum(1) == pytest.approx(1.0)
    assert prior @ np.diag(T) == pytest.approx(0.845) and 1 - prior @ np.diag(T) == pytest.approx(0.155)
    assert 0.30 * 0.05 + 0.35 * 0.35 + 0.35 * 0.05 == pytest.approx(0.155)
    # symmetric binary noise: boundary kept, confidence capped
    p = np.linspace(0, 1, 101)
    p_given = 0.8 * p + 0.2 * (1 - p)
    assert p_given == pytest.approx(0.2 + 0.6 * p) and p_given.max() == pytest.approx(0.8) and p_given[50] == pytest.approx(0.5)
    # asymmetric: class 2 predicted where its true probability exceeds 0.25
    p2 = np.linspace(0, 1, 100_001)
    given2, given1 = 0.35 * (1 - p2) + 0.95 * p2, 0.65 * (1 - p2) + 0.05 * p2
    assert p2[np.argmax(given2 > given1)] == pytest.approx(0.25, abs=1e-4)
    assert (1 - 2 * 0.35) / ((1 - 2 * 0.35) + (1 - 2 * 0.05)) == pytest.approx(0.25)
    q = 0.8
    assert q**3 + 3 * q**2 * (1 - q) == pytest.approx(0.896)
    assert sum(stats.binom.pmf(k, 5, q) for k in (3, 4, 5)) == pytest.approx(0.942, abs=0.0005)


def test_missing_input():
    cond_var = S_XI[0, 0] - S_XI[0, 1] ** 2 / S_XI[1, 1]
    assert 78.565 - 195.287**2 / 487.092 == pytest.approx(0.270, abs=0.0006)
    assert sqrt(cond_var) == pytest.approx(0.519, abs=0.0005) and BETA[0] * sqrt(cond_var) == pytest.approx(0.865, abs=0.0006)
    assert BETA[0] * sqrt(cond_var) == pytest.approx(sqrt(VAR_F - VAR_F**2 / S_XI[1, 1]), rel=1e-9)     # = sd of F given L_out
    x_true, mu = 0.45 * G + 2.5, 0.40 * G + 1.5
    assert BETA @ np.array([mu[0], x_true[1]]) == pytest.approx(-11.9, abs=0.005)
    assert BETA @ x_true == pytest.approx(2.5)


def test_cumulative():
    assert VAR_F / (VAR_F + 0.5368) == pytest.approx(0.583, abs=0.0005)
    assert (1 / 0.75 + 1 / 0.5368) ** -0.5 == pytest.approx(0.559, abs=0.0005)
    nll = lambda s2, v: 0.5 * log(2 * pi * s2) + v / (2 * s2)
    v_post, s_jj = LAM * SIG2, LAM**2 * SIG2
    assert (v_post, s_jj) == pytest.approx((0.3129, 0.1824), abs=0.00006)
    assert (nll(SIG2, SIG2), nll(v_post, v_post), nll(s_jj, v_post)) == pytest.approx((1.108, 0.838, 0.926), abs=0.0006)
    assert (0.5 * log(2 * pi * s_jj), v_post / (2 * s_jj)) == pytest.approx((0.068, 0.858), abs=0.0006)
    # expected negative log score by simulation for forecaster (iii)
    rng = np.random.default_rng(1)
    err = sqrt(v_post) * rng.standard_normal(400_000)
    assert np.mean(-stats.norm.logpdf(err, 0, sqrt(s_jj))) == pytest.approx(0.926, abs=0.006)
    A, B = BETA[0] * X0[0], -BETA[1] * X0[1]
    u_d = sqrt(2) * 0.0015
    assert (A + B) / 2 == pytest.approx(103.6, abs=0.05) and u_d == pytest.approx(0.00212, abs=0.000005)
    assert (A + B) / 2 * u_d == pytest.approx(0.220, abs=0.0005)
    assert 1.5 * D / (1 - D) == pytest.approx(1.0) and 1.0 * u_d == pytest.approx(0.002, abs=0.0002)
