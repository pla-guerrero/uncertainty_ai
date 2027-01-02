"""Every number quoted in notes.md, problems_solutions.md, hints.md and cards.yaml of Week 3.11, recomputed.

Closed forms are checked against independent routes: quadrature, finite differences, integration of the moment equations.
"""
import json
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse import evaluation as ev
from uqcourse.simulator import Scene, fld_sensitivities

WEEK = Path(__file__).resolve().parents[1]
Phi, Z = stats.norm.cdf, stats.norm.ppf(0.975)


def post_var(l):
    return 1 / (1 + l)


def dps_var(l):
    return (1 - exp(-2 * l)) / (2 * l)


def cover(l):
    """Coverage of the DPS 95 % interval averaged over x0 ~ N(0,1) and y."""
    shift = (1 - exp(-l)) - l / (1 + l)
    return 2 * Phi(Z * sqrt(dps_var(l) / (post_var(l) + shift**2 * (1 + 1 / l)))) - 1


def moments(pull, drive, diff=1.0, u0=1e-6):
    """Integrate dx = (-pull(u) x + drive(u)) du + sqrt(diff/u) dW from u0 to 1. In log u, to handle the singular start."""
    f = lambda w, z: [exp(w) * (-pull(exp(w)) * z[0] + drive(exp(w))), exp(w) * (-2 * pull(exp(w)) * z[1]) + diff]
    return integrate.solve_ivp(f, (log(u0), 0), [0.0, 1.0], rtol=1e-9, atol=1e-11, method="LSODA").y[:, -1]


# ------------------------------------------------ section 3: Tweedie, on a population that is not Gaussian

def test_tweedie_on_a_mixture():
    a, s = 0.6, 0.8
    w, m, t = np.array([0.35, 0.65]), np.array([-1.2, 0.6]), np.array([0.3, 0.5])
    prior = lambda x: (w * stats.norm.pdf(x, m, t)).sum()
    def mom(x, k):
        return integrate.quad(lambda x0: x0**k * prior(x0) * stats.norm.pdf(x, a * x0, s), -6, 6, epsabs=1e-13, limit=200)[0]
    for x in (-1.0, 0.3, 1.4):
        h = 1e-3
        lp = [log(mom(x + k * h, 0)) for k in (-1, 0, 1)]
        g, H = (lp[2] - lp[0]) / (2 * h), (lp[2] - 2 * lp[1] + lp[0]) / h**2
        mean = lambda x: mom(x, 1) / mom(x, 0)
        var = mom(x, 2) / mom(x, 0) - mean(x) ** 2
        assert mean(x) == pytest.approx((x + s**2 * g) / a, abs=1e-5)
        assert var == pytest.approx(s**2 / a**2 * (1 + s**2 * H), abs=1e-4)
        assert var == pytest.approx(s**2 / a * (mean(x + h) - mean(x - h)) / (2 * h), abs=1e-5)


def test_velocity_is_affine_in_the_denoiser():
    phi, x0, eps = 0.7, 1.3, -0.4
    a, s = np.cos(phi), np.sin(phi)
    x = a * x0 + s * eps
    assert a * eps - s * x0 == pytest.approx((a * x - x0) / s) and a * x - s * (a * eps - s * x0) == pytest.approx(x0)


# ------------------------------------------------ section 5

def test_claim_a_and_the_gap_at_small_noise():
    s2, y, sig = 0.5, 0.5, 0.1
    exact = integrate.quad(lambda x: stats.norm.pdf(y, x, sig) * stats.norm.pdf(x, 0, sqrt(s2)), -5, 5, points=[y])[0]
    gap = abs(exact - stats.norm.pdf(y, 0, sig))
    assert gap == pytest.approx(0.437, abs=0.0005)
    m1 = sqrt(2 * s2 / pi)
    printed = exp(-1 / (2 * sig**2)) / sqrt(2 * pi * sig**2) * m1
    assert printed < 1e-20 < gap, "a constant with exp(-1/(2 sigma^2)) cannot bound the gap"
    for sg in (0.1, 0.5, 1, 3):
        for yy in np.linspace(-3, 3, 25):
            g = abs(stats.norm.pdf(yy, 0, sqrt(s2 + sg**2)) - stats.norm.pdf(yy, 0, sg))
            assert g <= exp(-0.5) / (sqrt(2 * pi) * sg**2) * m1


def test_slope_of_a_normal_density():
    t = np.linspace(-4, 4, 80001)
    assert np.max(np.abs(np.gradient(stats.norm.pdf(t), t))) == pytest.approx(exp(-0.5) / sqrt(2 * pi), rel=1e-5)


def test_claim_b_vector_case():
    rng = np.random.default_rng(0)
    a, s = 0.6, 0.8
    A = rng.normal(size=(3, 3)); S = A @ A.T + np.eye(3); mu = rng.normal(size=3)
    H, R = rng.normal(size=(2, 3)), np.diag([0.3, 0.7])
    x, y = rng.normal(size=3), rng.normal(size=2)
    # joint normal of (x_t, y): conditional of y given x_t
    Sxx, Syx = a**2 * S + s**2 * np.eye(3), a * H @ S
    K = Syx @ np.linalg.inv(Sxx)
    mean = lambda x: H @ mu + K @ (x - a * mu)
    cov = H @ S @ H.T + R - K @ Syx.T
    J = a * S @ np.linalg.inv(Sxx)
    C = s**2 / a * J
    x0 = mu + J @ (x - a * mu)
    assert np.allclose(mean(x), H @ x0) and np.allclose(cov, R + H @ C @ H.T)
    lp = lambda x: stats.multivariate_normal.logpdf(y, mean(x), cov)
    num = np.array([(lp(x + 1e-5 * d) - lp(x - 1e-5 * d)) / 2e-5 for d in np.eye(3)])
    assert np.allclose(num, J.T @ H.T @ np.linalg.solve(cov, y - H @ x0), atol=1e-6)


# ------------------------------------------------ section 6

@pytest.mark.parametrize("l", [0.25, 1, 4, 16])
def test_law_of_dps(l):
    m, V = moments(lambda u: 1 / (2 * u) + l, lambda u: l / sqrt(u))
    assert m == pytest.approx(1 - exp(-l), abs=2e-3) and V == pytest.approx(dps_var(l), rel=1e-4)
    lu = lambda u: l / (1 + l * (1 - u))                            # P3 (b): exact guidance
    m, V = moments(lambda u: 1 / (2 * u) + lu(u), lambda u: lu(u) / sqrt(u))
    assert m == pytest.approx(l / (1 + l), abs=2e-3) and V == pytest.approx(post_var(l), rel=1e-4)
    _, V = moments(lambda u: l / 2, lambda u: l / (2 * sqrt(u)), diff=0.0)
    assert V == pytest.approx(exp(-l), rel=1e-4)


def test_why_prompt_section_5():
    l = 1e4                                                         # variance (1 + c)/lambda with 1 - u = c/lambda left
    for c in (0.5, 2.0):
        q = 1 + c
        V = (1 / l) * (1 / q - 1 / (1 + l)) * q**2 / (1 - c / l)
        assert V * l == pytest.approx(1 + c, rel=2e-3)


def test_table_section_6():
    table = {0.25: (0.894, 0.887, 0.99, 0.882, 0.948), 1: (0.707, 0.658, 0.93, 0.607, 0.922),
             4: (0.447, 0.353, 0.79, 0.135, 0.842), 16: (0.243, 0.177, 0.73, 0.0003, 0.834)}
    for l, (p, d, r, o, c) in table.items():
        assert sqrt(post_var(l)) == pytest.approx(p, abs=0.0006) and sqrt(dps_var(l)) == pytest.approx(d, abs=0.0006)
        assert sqrt(dps_var(l) / post_var(l)) == pytest.approx(r, abs=0.005)
        assert exp(-l / 2) == pytest.approx(o, abs=0.0006) and cover(l) == pytest.approx(c, abs=0.0005)


def test_coverage_by_simulation():
    rng, l, n = np.random.default_rng(1), 4.0, 400_000
    x0 = rng.standard_normal(n); y = x0 + rng.standard_normal(n) / sqrt(l)
    assert np.mean(np.abs(x0 - (1 - exp(-l)) * y) < Z * sqrt(dps_var(l))) == pytest.approx(cover(l), abs=0.002)


def test_always_narrower_and_the_limits():
    for l in np.logspace(-2, 3, 200):
        assert dps_var(l) < post_var(l)
    assert dps_var(1e4) / post_var(1e4) == pytest.approx(0.5, abs=1e-4)
    assert 2 * Phi(Z / sqrt(2)) - 1 == pytest.approx(0.834, abs=0.0005) and cover(1e5) == pytest.approx(0.834, abs=0.0005)


# ------------------------------------------------ section 7 and P4

def test_constant_weight():
    for l, z in ((1, 0.80), (16, 0.53)):
        assert optimize.brentq(lambda q: dps_var(q * l) - post_var(l), 1e-6, 5) == pytest.approx(z, abs=0.005)
    for l, z in ((1e-4, 1.0), (1e4, 0.5)):
        assert optimize.brentq(lambda q: dps_var(q * l) - post_var(l), 1e-6, 5) == pytest.approx(z, abs=0.001)
    assert sqrt(dps_var(0.5) / post_var(1)) == pytest.approx(1.12, abs=0.005) and sqrt(dps_var(8) / post_var(16)) == pytest.approx(1.03, abs=0.005)
    assert dps_var(12.8) == pytest.approx(0.0391, abs=0.0001) and 1 / 17 == pytest.approx(0.0588, abs=0.0001)
    assert sqrt(dps_var(12.8) * 17) == pytest.approx(0.81, abs=0.006)


# ------------------------------------------------ section 8 and P6

def test_fair_crps():
    for M, c in ((2, 0.378), (10, 0.825), (50, 0.961)):
        q = 1 - 1 / M
        obj = lambda c: sqrt(2 / pi) * sqrt(1 + c * c) - q * c / sqrt(pi)
        best = optimize.minimize_scalar(obj, bounds=(0.01, 3), method="bounded").x
        assert best == pytest.approx(c, abs=0.0006) and q / sqrt(2 - q * q) == pytest.approx(c, abs=0.0006)
        assert obj(1) * sqrt(pi) == pytest.approx(1 + 1 / M)
    rng = np.random.default_rng(3)
    X, M, y = rng.gamma(2.0, size=(200_000, 4)), 4, 1.3                # not normal
    Xbig = rng.gamma(2.0, size=(400_000, 2))
    truth = np.mean(np.abs(Xbig - y)) - 0.5 * np.mean(np.abs(Xbig[:, 0] - Xbig[:, 1]))
    bias = np.mean(ev.crps_ensemble(X, np.full(len(X), y))) - truth
    assert bias == pytest.approx(np.mean(np.abs(Xbig[:, 0] - Xbig[:, 1])) / (2 * M), abs=0.005)


def test_extremes():
    assert (39 - 1) / (39 + 1) == 0.95 and 2 / (19 + 1) == 0.10
    assert 0.62 / 1.1 == pytest.approx(0.564, abs=0.0005) and 0.58 / 1.02 == pytest.approx(0.569, abs=0.0005)
    assert 1 / sqrt(pi) == pytest.approx(0.564, abs=0.0005)


# ------------------------------------------------ section 9

def test_worked_example():
    sc = Scene()
    L_in, L_out = sc.radiances()
    sens = fld_sensitivities(*sc.inputs())
    noise = np.hypot(sens[0] * 0.005 * L_in, sens[1] * 0.005 * L_out)
    assert noise == pytest.approx(0.733, abs=0.0005)
    l1 = (0.5 / 0.733) ** 2
    assert l1 == pytest.approx(0.465, abs=0.0005) and 1 + l1 == pytest.approx(1.47, abs=0.006)
    assert 0.5 * sqrt(post_var(l1)) == pytest.approx(0.413, abs=0.0005) and 0.5 * sqrt(dps_var(l1)) == pytest.approx(0.403, abs=0.0005)
    assert sqrt(dps_var(l1) / post_var(l1)) == pytest.approx(0.98, abs=0.005)
    l25 = 25 * l1
    assert 0.733 / 5 == pytest.approx(0.147, abs=0.0005) and l25 == pytest.approx(11.6, abs=0.05)
    assert 0.5 * sqrt(post_var(l25)) == pytest.approx(0.141, abs=0.0005) and 0.5 * sqrt(dps_var(l25)) == pytest.approx(0.104, abs=0.0005)
    assert sqrt(dps_var(l25) / post_var(l25)) == pytest.approx(0.74, abs=0.005) and cover(l25) == pytest.approx(0.834, abs=0.0005)
    assert 1.5 + l25 / (1 + l25) == pytest.approx(2.42, abs=0.005) and 1.5 + 1 - exp(-l25) == pytest.approx(2.50, abs=0.001)
    se = sqrt(0.834 * 0.166 / 1000)
    assert 100 * se == pytest.approx(1.2, abs=0.03) and (0.95 - 0.834) / se == pytest.approx(10, abs=0.3)
    assert round(20 * 0.834) == 17 and 20 * 0.95 == 19


# ------------------------------------------------ problems

def test_p1():
    a, s, x, y, sg = 0.6, 0.8, 0.8, 1.2, 0.25
    x0 = (x + s * s * (-x)) / a
    assert x0 == pytest.approx(0.48) and s * s == pytest.approx(0.64) and 1 / sg**2 == 16
    gd, ge = a * (y - x0) / sg**2, a * (y - x0) / (sg**2 + s * s)
    assert (gd, ge, gd / ge) == pytest.approx((6.912, 0.6149, 11.24), abs=0.0001) and 1 + 16 * 0.64 == pytest.approx(11.24)
    assert x0 + s * s / a * gd == pytest.approx(7.85, abs=0.005) and x0 + s * s / a * ge == pytest.approx(1.136, abs=0.0005)
    assert s * s / a == pytest.approx(1.0667, abs=0.0001) and a * (y - x0) == pytest.approx(0.432)
    assert (x0 / 0.64 + 16 * y) / (1 / 0.64 + 16) == pytest.approx(1.136, abs=0.0005)
    assert 1 / 0.64 == 1.5625 and 0.48 * 1.5625 == pytest.approx(0.75) and 16 * 1.2 == pytest.approx(19.2)


def test_p5_numbers():
    assert (sqrt(dps_var(4)), exp(-2), sqrt(post_var(4))) == pytest.approx((0.353, 0.135, 0.447), abs=0.0006)


def test_cumulative():
    assert sqrt(post_var(4)) / sqrt(pi) == pytest.approx(0.252, abs=0.0005)
    assert (1 - sqrt(post_var(4))) / sqrt(pi) == pytest.approx(0.312, abs=0.0005)
    sc = Scene()
    L_out = sc.radiances()[1]
    dFdd = (sc.F - L_out) / (1 - 0.4)
    assert dFdd == pytest.approx(-254.6, abs=0.05) and 0.0015 * 0.4 == pytest.approx(0.0006)
    ud = 254.6 * 0.0006
    tot = np.hypot(0.10, ud)
    assert ud == pytest.approx(0.153, abs=0.0005) and tot == pytest.approx(0.183, abs=0.0005)
    full, only = (4 + tot**-2) ** -0.5, (4 + 100) ** -0.5
    assert full == pytest.approx(0.172, abs=0.0006) and only == pytest.approx(0.098, abs=0.0005)
    assert only / full == pytest.approx(0.57, abs=0.005)
    dps = 0.5 * sqrt(dps_var(25))
    assert dps == pytest.approx(0.071, abs=0.0005) and dps / only == pytest.approx(0.72, abs=0.005) and dps / full == pytest.approx(0.41, abs=0.005)
    l = (0.5 / tot) ** 2
    assert l == pytest.approx(7.5, abs=0.05) and 0.5 * sqrt(dps_var(l)) == pytest.approx(0.129, abs=0.0005)
    assert 0.5 * sqrt(dps_var(l)) / full == pytest.approx(0.75, abs=0.005)
    assert (0.53 / 0.027) ** 2 == pytest.approx(385, abs=1) and 0.53 / sqrt(400) == pytest.approx(0.027, abs=0.0006)


def test_lab_constants():
    W, M, S = np.array([0.35, 0.65]), np.array([0.6, 1.8]), np.array([0.2, 0.35])
    m = W @ M
    assert m == pytest.approx(1.38) and sqrt(W @ (S**2 + M**2) - m**2) == pytest.approx(0.649, abs=0.0005)
    assert sqrt(2) * 0.002 * 0.4 / 0.6 == pytest.approx(0.00189, abs=0.00001) and 0.00556 * 0.4 == pytest.approx(0.00222, abs=0.00001)
    F, d, L = 1.2, 0.003, 150.0                                      # the FLD formula with the nominal depth, exact in delta
    L_in = (0.4 + d) * (L - F) + F
    assert (L_in - 0.4 * L) / 0.6 == pytest.approx(F + (L - F) * d / 0.6)


# ------------------------------------------------ lab numbers quoted in the notes

def test_lab_numbers_in_the_notes():
    path = WEEK / "results.json"
    if not path.exists():
        pytest.skip("lab not run")
    r = json.loads(path.read_text())
    cov = r["b3"]["table"]["cov, exact prior"]
    assert cov["q"]["var_ratio"] == pytest.approx(0.98, abs=0.05) and cov["F"]["var_ratio"] == pytest.approx(1.07, abs=0.06)
    x2 = r["b3"]["noise doubled"]["conditional network"]["q"]
    assert x2["var_ratio"] == pytest.approx(0.30, abs=0.03) and x2["coverage"] == pytest.approx(0.71, abs=0.04)
    en = r["a2"]["energy"]
    assert en["shuffled"] / en["right"] == pytest.approx(1.025, abs=0.003) and en["outer"] < 0.05
    dps = r["b3"]["table"]["dps, exact prior"]
    assert dps["F"]["p"] > 0.01 and dps["q"]["p"] < 1e-15
    assert 0.01 < r["b3"]["scores"]["dps, exact prior"]["crps_q"][1] / r["b3"]["scores"]["grid"]["crps_q"][0] < 0.06, "a few per cent"
