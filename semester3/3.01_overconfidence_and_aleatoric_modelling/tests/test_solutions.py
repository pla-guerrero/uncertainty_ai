"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 3.1, recomputed.

Analytic numbers are recomputed from the formulas. The few numbers the notes quote from the lab are
compared with results.json (and skipped if the lab has not been run).
"""
from math import asinh, exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.simulator import Camera, Scene

WEEK = Path(__file__).resolve().parents[1]
scene, cam = Scene(), Camera()
T_EXP, N_PIX, D = 0.002, 64, scene.depth
C_RAD = 1 / (cam.response * T_EXP)


def photon(r, F, n=N_PIX):
    """Signals, pixel variances, radiance uncertainties and sigma_F of a superpixel of n pixels."""
    L_in, L_out = r * scene.E_in / pi + F, r * scene.E_out / pi + F
    S_in, S_out = cam.response * L_in * T_EXP, cam.response * L_out * T_EXP
    v_in, v_out = cam.gain * S_in + cam.read_noise**2, cam.gain * S_out + cam.read_noise**2
    u_in, u_out = C_RAD * sqrt(v_in / n), C_RAD * sqrt(v_out / n)
    return dict(L_in=L_in, L_out=L_out, S_in=S_in, S_out=S_out, v_in=v_in, v_out=v_out, u_in=u_in, u_out=u_out,
                sigma=sqrt(u_in**2 + D**2 * u_out**2) / (1 - D))


SIG_CAN, SIG_DARK = photon(0.50, 1.5)["sigma"], photon(0.08, 0.2)["sigma"]
sigmoid = lambda x: 1 / (1 + exp(-x))


# ---------------------------------------------------------------- softmax (notes 2, P4)

def test_softmax_scale():
    assert sigmoid(2) == pytest.approx(0.881, abs=0.0005) and sigmoid(6) == pytest.approx(0.9975, abs=0.00005)
    assert log(4) == pytest.approx(1.386, abs=0.0005) and 6 / log(4) == pytest.approx(4.33, abs=0.005)
    assert sigmoid(6 / 4.33) == pytest.approx(0.80, abs=0.001)
    # the derivative of the cross-entropy with respect to the scale, on random separable points
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 4))
    y = z.argmax(axis=1)
    ce = lambda a: np.sum(-a * z[np.arange(200), y] + np.logaddexp.reduce(a * z, axis=1))
    for a in (0.5, 1.0, 3.0):
        p = np.exp(a * z - np.logaddexp.reduce(a * z, axis=1, keepdims=True))
        analytic = -np.sum(p * (z[np.arange(200), y][:, None] - z))
        assert analytic < 0
        assert (ce(a + 1e-5) - ce(a - 1e-5)) / 2e-5 == pytest.approx(analytic, rel=1e-5)
    assert ce(200.0) < 1e-3 * ce(1.0) and ce(3.0) < ce(1.0)


def test_relu_logits_are_affine_along_a_ray():
    rng = np.random.default_rng(1)
    W1, b1, W2, b2, W3, b3 = rng.normal(size=(16, 2)), rng.normal(size=16), rng.normal(size=(16, 16)), rng.normal(size=16), rng.normal(size=(3, 16)), rng.normal(size=3)
    f = lambda x: W3 @ np.maximum(W2 @ np.maximum(W1 @ x + b1, 0) + b2, 0) + b3
    v = np.array([0.6, -0.8])
    z = np.array([f(t * v) for t in (1e4, 2e4, 3e4)])
    assert np.abs(z[0] - 2 * z[1] + z[2]).max() < 1e-6 * np.abs(z).max()          # second difference vanishes
    p = np.exp(z[2] - np.logaddexp.reduce(z[2]))
    assert p.max() > 1 - 1e-9


# ---------------------------------------------------------------- the case study's noise (notes 3, 8)

def test_worked_example_photon_transfer():
    c = photon(0.50, 1.5)
    assert C_RAD == pytest.approx(1 / 300)
    assert (c["L_in"], c["L_out"]) == pytest.approx((77.9, 192.5), abs=0.05)
    assert (c["S_in"], c["S_out"]) == pytest.approx((23_368, 57_746), abs=0.5)
    assert (c["v_in"], c["v_out"]) == pytest.approx((11_700, 28_889), abs=0.5)
    assert (c["u_in"], c["u_out"]) == pytest.approx((0.04507, 0.07082), abs=0.000005)
    assert sqrt(11_700 / 64) / 300 == pytest.approx(0.04507, abs=0.000005)
    assert sqrt(0.04507**2 + 0.16 * 0.07082**2) / 0.6 == pytest.approx(0.0887, abs=0.00005)
    assert SIG_CAN == pytest.approx(0.0887, abs=0.00005) and SIG_DARK == pytest.approx(0.0355, abs=0.00005)
    assert round(SIG_CAN, 3) == 0.089 and round(SIG_DARK, 3) == 0.036
    assert photon(0.4, 1.5, n=1)["sigma"] == pytest.approx(0.64, abs=0.005)
    assert photon(0.4, 1.1, n=1)["sigma"] == pytest.approx(0.64, abs=0.01)
    assert 0.64 * sqrt(2 / 8) == pytest.approx(0.32)


def test_worked_example_settled_variance():
    misfit2 = 0.6**2 / 2
    V = SIG_CAN**2 + misfit2
    assert misfit2 == pytest.approx(0.18) and SIG_CAN**2 == pytest.approx(0.0079, abs=0.00005)
    assert V == pytest.approx(0.188, abs=0.0005) and sqrt(V) == pytest.approx(0.433, abs=0.0005)
    assert sqrt(V) / SIG_CAN == pytest.approx(4.9, abs=0.05)
    assert SIG_CAN**2 / V == pytest.approx(0.042, abs=0.0005)
    assert V / SIG_DARK**2 == pytest.approx(149, abs=1.0) and 0.188 / 0.0355**2 == pytest.approx(149, abs=1.0)
    assert SIG_CAN**2 / SIG_DARK**2 == pytest.approx(6.2, abs=0.05)
    assert sqrt(V) / SIG_DARK == pytest.approx(12, abs=0.5) and 0.433 / 0.0355 == pytest.approx(12, abs=0.5)
    assert 0.5 * log(V / SIG_CAN**2) == pytest.approx(1.59, abs=0.005)
    assert 0.5 * log(0.188 / 0.0079) == pytest.approx(1.59, abs=0.01)
    # Why? prompt of section 4: fifty frames
    assert sqrt(50) == pytest.approx(7.1, abs=0.05)
    dark50, can50 = SIG_DARK / sqrt(50), SIG_CAN / sqrt(50)
    assert dark50 == pytest.approx(0.00503, abs=0.000005) and can50**2 + 0.18 == pytest.approx(0.180, abs=0.0005)
    assert (can50**2 + 0.18) / dark50**2 == pytest.approx(7100, abs=60)


# ---------------------------------------------------------------- the gradients (notes 4, P1, P2, P3)

def nll(mu, s, y):
    return 0.5 * (s + (y - mu) ** 2 * np.exp(-s))


def test_gradients_of_the_nll():
    mu, y, sig = 1.30, 1.90, 0.40
    s = log(sig**2)
    h = 1e-6
    g_mu = (nll(mu + h, s, y) - nll(mu - h, s, y)) / (2 * h)
    g_s = (nll(mu, s + h, y) - nll(mu, s - h, y)) / (2 * h)
    assert g_mu == pytest.approx((mu - y) / sig**2, rel=1e-6) and g_mu == pytest.approx(-3.75)
    assert g_s == pytest.approx(0.5 * (1 - (y - mu) ** 2 / sig**2), rel=1e-6) and g_s == pytest.approx(-0.625)
    assert (sig * g_mu, sig * g_s) == pytest.approx((-1.50, -0.25), rel=1e-6)
    assert (sig**2 * g_mu, sig**2 * g_s) == pytest.approx((-0.60, -0.10), rel=1e-6)
    assert (0.25 - 0.20) / 0.04**2 == pytest.approx(31.25)
    assert (1 / 0.04**2, 1 / 0.16, 0.16 / 0.04**2) == pytest.approx((625, 6.25, 100))
    assert 0.60 / 0.05 == pytest.approx(12) and 31.25 / 3.75 == pytest.approx(8, abs=0.5)
    settled = 0.089**2 + 0.60**2
    assert settled == pytest.approx(0.368, abs=0.0005) and sqrt(settled) == pytest.approx(0.607, abs=0.0005)
    assert settled / 0.04**2 == pytest.approx(230, abs=0.5) and -0.60 / settled == pytest.approx(-1.63, abs=0.005)


def test_expected_gradients_and_profile():
    rng = np.random.default_rng(2)
    sig_t, b = 0.089, 0.25
    y = 1.5 + sig_t * rng.standard_normal(2_000_000)
    mu = 1.5 + b
    for sig2 in (0.01, sig_t**2 + b**2, 0.3):
        s = log(sig2)
        assert np.mean((mu - y) * np.exp(-s)) == pytest.approx(b / sig2, rel=2e-3)
        assert np.mean(0.5 * (1 - (y - mu) ** 2 * np.exp(-s))) == pytest.approx(0.5 * (1 - (sig_t**2 + b**2) / sig2), abs=2e-3)
    # the pull b / (sigma_t^2 + b^2): maximum at b = sigma_t, value 1 / (2 sigma_t); it is the derivative of the Cauchy loss
    bb = np.linspace(1e-4, 2.0, 200_001)
    g0 = bb / (sig_t**2 + bb**2)
    assert bb[np.argmax(g0)] == pytest.approx(sig_t, abs=2e-5) and g0.max() == pytest.approx(1 / (2 * sig_t), rel=1e-6)
    assert 1 / 0.178 == pytest.approx(5.6, abs=0.05) and 2 * sig_t == pytest.approx(0.178)
    assert np.gradient(0.5 * np.log(sig_t**2 + bb**2), bb)[1000:-1000] == pytest.approx(g0[1000:-1000], rel=1e-4)
    assert np.gradient(np.sqrt(sig_t**2 + bb**2), bb)[1000:-1000] == pytest.approx((bb / np.sqrt(sig_t**2 + bb**2))[1000:-1000], rel=1e-4)
    assert g0[-1] * bb[-1] == pytest.approx(1.0, abs=0.003)                       # decays as 1 / b
    for u in (0.5, 1.0, 2.0, 5.0, 10.0):                                          # the lab's table, in units of 1 / sigma_t
        assert u / (1 + u**2) == pytest.approx({0.5: 0.4, 1.0: 0.5, 2.0: 0.4, 5.0: 0.1923, 10.0: 0.0990}[u], abs=5e-5)


def test_beta_nll_is_not_a_gradient_field():
    mu, s, y, h = 1.1, -2.0, 1.4, 1e-5
    A = lambda mu, s, beta: np.exp((beta - 1) * s) * (mu - y)
    B = lambda mu, s, beta: 0.5 * np.exp(beta * s) * (1 - (y - mu) ** 2 * np.exp(-s))
    for beta in (0.0, 0.5, 1.0):
        dA_ds = (A(mu, s + h, beta) - A(mu, s - h, beta)) / (2 * h)
        dB_dmu = (B(mu + h, s, beta) - B(mu - h, s, beta)) / (2 * h)
        assert dA_ds == pytest.approx((beta - 1) * np.exp((beta - 1) * s) * (mu - y), rel=1e-6)
        assert dB_dmu == pytest.approx(-np.exp((beta - 1) * s) * (mu - y), rel=1e-6)
        assert (abs(dA_ds - dB_dmu) < 1e-8) == (beta == 0.0)


def test_time_to_fit():
    T = lambda u0, beta: integrate.quad(lambda u: (1 + u**2) ** (1 - beta) / u, 1.0, u0)[0]
    closed_half = lambda u: sqrt(1 + u**2) - asinh(1 / u)
    for u0 in (5.0, 10.0):
        assert T(u0, 0.0) == pytest.approx(log(u0) + (u0**2 - 1) / 2) and T(u0, 1.0) == pytest.approx(log(u0))
        assert T(u0, 0.5) == pytest.approx(closed_half(u0) - closed_half(1.0))
    assert (T(5, 0), T(10, 0), T(5, 1), T(10, 1), T(10, 0.5)) == pytest.approx((13.6, 51.8, 1.61, 2.30, 9.42), abs=0.01)
    assert (sqrt(101), asinh(0.1), sqrt(2), asinh(1)) == pytest.approx((10.050, 0.100, 1.414, 0.881), abs=0.0005)
    # the flow itself, integrated numerically for beta = 0
    sol = integrate.solve_ivp(lambda t, u: -u / (1 + u**2), (0, 60), [10.0], events=lambda t, u: u[0] - 1.0, rtol=1e-9, atol=1e-12)
    assert sol.t_events[0][0] == pytest.approx(51.8, abs=0.01)


# ---------------------------------------------------------------- weights (notes 5, P5)

def efficiency(sig, beta):
    w = sig ** (2 * beta - 2)
    return (1 / np.sum(sig**-2.0)) / (np.sum(w**2 * sig**2) / np.sum(w) ** 2)


def test_efficiency_of_beta_weights():
    sig = np.array([photon(r, 1.5)["sigma"] for r in np.linspace(0.08, 0.50, 200)])
    assert efficiency(sig, 0.0) == pytest.approx(1.0)
    assert efficiency(sig, 0.5) == pytest.approx(0.94, abs=0.005) and efficiency(sig, 1.0) == pytest.approx(0.80, abs=0.005)
    two = np.array([0.036, 0.089])
    rho = 0.036 / 0.089
    assert rho == pytest.approx(0.404, abs=0.0005) and 1 / rho == pytest.approx(2.5, abs=0.05)
    assert efficiency(two, 0.5) == pytest.approx((1 + rho) ** 2 / (2 * (1 + rho**2))) and efficiency(two, 0.5) == pytest.approx(0.848, abs=0.0005)
    assert efficiency(two, 1.0) == pytest.approx(4 / ((1 + rho**2) * (1 + rho**-2))) and efficiency(two, 1.0) == pytest.approx(0.483, abs=0.0005)
    rng = np.random.default_rng(3)                                                # no weights beat the inverse variance
    for _ in range(200):
        w = rng.uniform(0.01, 1, 200)
        assert np.sum(w**2 * sig**2) / np.sum(w) ** 2 >= 1 / np.sum(sig**-2.0)


# ---------------------------------------------------------------- decomposition (notes 6, P6)

def test_decomposition():
    m = np.array([1.42, 1.50, 1.47, 1.55, 1.46])
    assert m.mean() == pytest.approx(1.480) and m.var() == pytest.approx(0.00188) and sqrt(m.var()) == pytest.approx(0.043, abs=0.0005)
    assert sqrt(0.09**2 + m.var()) == pytest.approx(0.100, abs=0.0005)
    assert sqrt(0.09**2 + 0.30**2) == pytest.approx(0.313, abs=0.0005) and 0.313 / 0.09 == pytest.approx(3.5, abs=0.05)
    # with settled variances: aleatoric = sigma_t^2 + bbar^2 + v, epistemic = v, total = sigma_t^2 + bbar^2 + 2 v
    rng = np.random.default_rng(4)
    sig_t, b = 0.089, rng.normal(0.3, 0.1, 7)
    aleatoric, epistemic = np.mean(sig_t**2 + b**2), np.var(b)
    assert aleatoric == pytest.approx(sig_t**2 + b.mean() ** 2 + b.var()) and aleatoric + epistemic == pytest.approx(sig_t**2 + b.mean() ** 2 + 2 * b.var())
    # law of total variance by simulation
    mu, sd = rng.normal(1.5, 0.2, 5), rng.uniform(0.05, 0.2, 5)
    k = rng.integers(0, 5, 2_000_000)
    y = mu[k] + sd[k] * rng.standard_normal(2_000_000)
    assert y.var() == pytest.approx(np.mean(sd**2) + np.var(mu), rel=0.01)


def test_injection_algebra():
    rng = np.random.default_rng(5)
    for _ in range(20):
        c_in, c_out, d_hat, iota = rng.uniform(0.002, 0.005), rng.uniform(0.002, 0.005), rng.uniform(0.2, 0.6), rng.uniform(0, 3)
        dn_in, dn_out = rng.uniform(5e3, 3e4), rng.uniform(1e4, 6e4)
        F = lambda a, b: (c_in * a - d_hat * c_out * b) / (1 - d_hat)
        assert F(dn_in + iota / c_in, dn_out + iota / c_out) - F(dn_in, dn_out) == pytest.approx(iota, abs=1e-9)
    assert 0.64 * sqrt(1 / 8 + 1 / 8) == pytest.approx(0.32) and 3 / sqrt(12) == pytest.approx(0.866, abs=0.0005)
    n = (0.32 / (3 / sqrt(12) * 0.01)) ** 2
    assert n == pytest.approx(1365, abs=1) and 4 < n / 320 < 5
    # the shifts of the retrieved fluorescence quoted in the lab's pointers (stand-in scene: r = 0.4, F about 1.1)
    L_in, L_out = 0.4 * scene.E_in / pi + 1.12, 0.4 * scene.E_out / pi + 1.12
    assert (1.12 - L_out) / (1 - D) * 0.02 * D == pytest.approx(-2.0, abs=0.1) and 0.05 * L_in / (1 - D) == pytest.approx(5.2, abs=0.1)


# ---------------------------------------------------------------- cumulative

def test_c1_score_gap():
    b, s = 0.42, 0.089
    gap = 0.5 * log(1 + (b / s) ** 2)
    assert b / s == pytest.approx(4.72, abs=0.005) and 2 * b / s == pytest.approx(9.4, abs=0.05) and gap == pytest.approx(1.57, abs=0.005)
    y = np.linspace(-1.5, 1.5, 400_001)
    mix = 0.5 * stats.norm.pdf(y, b, s) + 0.5 * stats.norm.pdf(y, -b, s)
    h_mix = -integrate.trapezoid(mix * np.log(mix + 1e-300), y)
    h_noise = 0.5 * log(2 * pi * exp(1) * s**2)
    cross_A = 0.5 * log(2 * pi * (s**2 + b**2)) + 0.5                             # A's expected log score
    assert h_mix - h_noise == pytest.approx(log(2), abs=1e-4) and log(2) == pytest.approx(0.69, abs=0.005)
    assert cross_A - h_mix == pytest.approx(0.88, abs=0.005) and cross_A - h_noise == pytest.approx(gap, abs=1e-9)
    assert (cross_A - h_mix) > 0.5 * gap
    sd_A = sqrt(s**2 + b**2)
    assert sd_A == pytest.approx(0.429, abs=0.0005) and 1.96 * sd_A == pytest.approx(0.841, abs=0.001)
    assert (1.96 * sd_A - b) / s == pytest.approx(4.7, abs=0.05)
    cover = stats.norm.cdf((1.96 * sd_A - b) / s) - stats.norm.cdf((-1.96 * sd_A - b) / s)
    assert cover > 0.99999


def test_c2_fixed_pattern():
    vt = 0.5 * 30_000 + 16
    assert vt == 15_016 and sqrt(vt) == pytest.approx(122.5, abs=0.05) and 0.01 * 30_000 == 300
    assert sqrt(vt + 300**2) == pytest.approx(324, abs=0.5) and sqrt(vt + 300**2) / sqrt(vt) == pytest.approx(2.6, abs=0.05)
    assert vt / 50 == pytest.approx(300, abs=0.5) and sqrt(vt / 50 + 300**2) == pytest.approx(300.5, abs=0.05)


def test_c3_common_band_depth_error():
    from math import pi
    assert (1.5 - scene.radiances()[1]) / (1 - D) == pytest.approx(-254.6, abs=0.05), "the r = 0.40 value of Week 1.7"
    L_out = 0.50 * 1200 / pi + 1.5                        # the canopy of the worked example, r = 0.50
    sens = (1.5 - L_out) / (1 - D)
    assert L_out == pytest.approx(192.5, abs=0.05) and sens == pytest.approx(-318.3, abs=0.05) and 0.005 * D == pytest.approx(0.002)
    shift = sens * 0.002
    assert shift == pytest.approx(-0.64, abs=0.005) and 1.5 + shift == pytest.approx(0.86, abs=0.005)
    assert abs(shift) / 0.089 == pytest.approx(7.2, abs=0.05)
    assert sqrt(0.089**2 + 0.64**2) == pytest.approx(0.64, abs=0.007) and 0.089**2 / (0.089**2 + 0.64**2) == pytest.approx(0.02, abs=0.002)


# ---------------------------------------------------------------- numbers the notes quote from the lab

@pytest.fixture(scope="module")
def res():
    from uqcourse.labs import load_results
    try:
        return load_results(WEEK)
    except FileNotFoundError:
        pytest.skip("results.json not found: run the lab first")


def test_lab_numbers_quoted_in_the_notes(res):
    # bands reflect the seed-to-seed scatter of the trained networks, not a tolerance on the arithmetic
    b4 = res["b4"]
    assert b4["3000"]["test_acc"] == pytest.approx(0.64, abs=0.04) and b4["3000"]["test_conf"] == pytest.approx(0.92, abs=0.04)
    assert b4["3000"]["ece"] == pytest.approx(0.27, abs=0.06) and b4["ece_after"] == pytest.approx(0.03, abs=0.03)
    assert b4["T"] == pytest.approx(20, abs=10) and b4["conf_far"] == pytest.approx(0.9995, abs=0.0005)
    assert res["a1"]["sigma_dark"] == pytest.approx(0.036, abs=0.0005) and res["a1"]["sigma_canopy"] == pytest.approx(0.089, abs=0.001)
    settled = res["b2"]["settled"]
    assert settled["var_reported"] == pytest.approx(0.143, abs=0.04) and settled["var_noise_plus_misfit"] == pytest.approx(0.148, abs=0.04)
    assert res["b2"]["nll"]["canopy"]["cover95"] == pytest.approx(0.99, abs=0.015)
    assert res["b2"]["nll"]["sd_ratio_canopy"] == pytest.approx(4.0, abs=1.0)       # "four times the known noise" (solutions, W)
