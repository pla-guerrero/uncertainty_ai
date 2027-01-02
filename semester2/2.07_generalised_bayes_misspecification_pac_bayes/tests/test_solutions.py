"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.7, recomputed."""
from math import e, exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from uqcourse import spectra
from uqcourse.simulator import Scene

Z = stats.norm.ppf(0.975)
Phi = stats.norm.cdf
S = 0.10


def kl_bernoulli(q, p):
    return special.xlogy(q, q / p) + special.xlogy(1 - q, (1 - q) / (1 - p))


def kl_inverse(q, c):
    return optimize.brentq(lambda p: kl_bernoulli(q, p) - c, q, 1 - 1e-12)


@pytest.fixture(scope="module")
def flight():
    """The flight of notes section 4: heights uniform on 20 to 60 m, path omitted from the retrieval."""
    scene = Scene()
    _, L_out, E_in, _ = scene.inputs()
    wl = spectra.grid()
    E, R = spectra.irradiance(wl), spectra.gaussian_response(wl, spectra.IN_CENTRE)
    h = np.linspace(20.0, 60.0, 81)
    f = np.empty_like(h)
    for k, hk in enumerate(h):
        T = spectra.transmittance_path(wl, hk)
        t_r, t_F = spectra.band_mean(wl, E * T, R) / spectra.band_mean(wl, E, R), spectra.band_mean(wl, T, R)
        f[k] = (scene.r * E_in / pi * t_r + scene.F * t_F - scene.depth * L_out) / (1 - scene.depth)
    f_star = integrate.simpson(f, x=h) / 40.0
    sd_h = sqrt(integrate.simpson((f - f_star) ** 2, x=h) / 40.0)
    return dict(F_star=f_star, bias=f_star - scene.F, sd_h=sd_h, sigma=sqrt(S**2 + sd_h**2), f_at_40=f[40] - scene.F)


# ---------------------------------------------------------------- notes, sections 2 and 3

def test_donsker_varadhan_on_random_discrete_problems():
    rng = np.random.default_rng(0)
    for _ in range(20):
        k = int(rng.integers(2, 9))
        prior, h = rng.dirichlet(np.ones(k)), rng.normal(0, 2, k)
        log_Z = log(np.sum(prior * np.exp(h)))
        gibbs = prior * np.exp(h) / np.sum(prior * np.exp(h))
        value = lambda rho: float(rho @ h - np.sum(rho * np.log(rho / prior)))
        assert value(gibbs) == pytest.approx(log_Z)
        for _ in range(20):
            rho = rng.dirichlet(np.ones(k))
            assert value(rho) == pytest.approx(log_Z - np.sum(rho * np.log(rho / gibbs)))       # the identity of the derivation
            assert value(rho) < log_Z


def test_tempered_normal_by_brute_force():
    rng = np.random.default_rng(1)
    f, eta, m0, s0 = rng.normal(1.2, 0.2, 12), 0.3, 1.0, 1.0
    grid = np.linspace(0.0, 2.5, 50_001)
    log_post = stats.norm.logpdf(grid, m0, s0) + eta * stats.norm.logpdf(f[:, None], grid[None, :], S).sum(0)
    post = np.exp(log_post - log_post.max())
    post /= integrate.trapezoid(post, grid)
    mean = integrate.trapezoid(grid * post, grid)
    v = 1 / (1 / s0**2 + eta * 12 / S**2)
    assert mean == pytest.approx(v * (m0 / s0**2 + eta * f.sum() / S**2), abs=1e-7)
    assert integrate.trapezoid((grid - mean) ** 2 * post, grid) == pytest.approx(v, rel=1e-6)


# ---------------------------------------------------------------- notes, section 4

def test_coverage_formula_and_earlier_weeks():
    cov = lambda eta_star, eta=1.0: 2 * Phi(Z * sqrt(eta_star / eta)) - 1
    assert cov(1 / 2) == pytest.approx(0.834, abs=0.0005)          # Week 1.3, variance twice the model's
    assert cov(1 / 4) == pytest.approx(0.67, abs=0.005)            # Week 1.9, noise twice the assumed one
    assert cov(1 / 4, 1 / 4) == pytest.approx(0.95)
    # the formula against simulation, normal model with a flat prior
    rng = np.random.default_rng(2)
    sigma, n, eta = 0.17, 25, 0.6
    fbar = rng.normal(0.0, sigma / sqrt(n), 400_000)
    assert np.mean(np.abs(fbar) < Z * S / sqrt(eta * n)) == pytest.approx(cov(S**2 / sigma**2, eta), abs=0.003)


def test_flight_table(flight):
    assert flight["F_star"] == pytest.approx(1.135, abs=0.0005)
    assert flight["bias"] == pytest.approx(-0.365, abs=0.0005) and flight["bias"] / 1.5 == pytest.approx(-0.243, abs=0.0005)
    assert flight["sd_h"] == pytest.approx(0.105, abs=0.0005) and flight["sigma"] == pytest.approx(0.145, abs=0.0005)
    eta_star = S**2 / flight["sigma"] ** 2
    assert eta_star == pytest.approx(0.476, abs=0.0005)
    assert 2 * Phi(Z * sqrt(eta_star)) - 1 == pytest.approx(0.824, abs=0.0005)
    b, sigma = abs(flight["bias"]), flight["sigma"]
    assert [b * sqrt(n) / sigma for n in (10, 40, 160)] == pytest.approx([8.0, 15.9, 31.9], abs=0.05)
    n_eff = [(Z * S / (b + 1.645 * sigma / sqrt(n))) ** 2 for n in (10, 40, 160)]
    assert n_eff == pytest.approx([0.198, 0.237, 0.261], abs=0.0006)
    assert (Z * S / b) ** 2 == pytest.approx(0.288, abs=0.0005) and (Z * S / b) ** 2 < 1 / 3
    # the approximation w = |b| + 1.645 sd against the exact coverage of the biased target
    for n, ne in zip((10, 40, 160), n_eff):
        w, sd = Z * S / sqrt(ne), sigma / sqrt(n)
        assert Phi((b + w) / sd) - Phi((b - w) / sd) == pytest.approx(0.95, abs=2e-4)
    assert Phi((b + Z * S / sqrt(10)) / (sigma / sqrt(10))) - Phi((b - Z * S / sqrt(10)) / (sigma / sqrt(10))) < 1e-8


# ---------------------------------------------------------------- notes, section 5

def test_predictive_learning_rate(flight):
    R = flight["sigma"] ** 2 / S**2
    eta_pred, eta_loo = 1 / (40 * (R - 1) + R), 1 / (39 * (R - 1) + R)
    assert eta_pred == pytest.approx(0.0217, abs=0.00006) and eta_loo == pytest.approx(0.0222, abs=0.00006)
    assert sqrt((1 / R) / eta_pred) == pytest.approx(4.7, abs=0.05)
    assert 1 / R < 0.5                                               # "less than half of what is present"
    # the optimum by direct minimisation of the expected score
    n, sigma = 40, flight["sigma"]
    score = lambda eta: 0.5 * log(2 * pi * S**2 * (1 + 1 / (eta * n))) + sigma**2 * (1 + 1 / n) / (2 * S**2 * (1 + 1 / (eta * n)))
    best = optimize.minimize_scalar(score, bounds=(1e-4, 1.0), method="bounded", options=dict(xatol=1e-9))
    assert best.x == pytest.approx(eta_pred, rel=1e-4)
    assert (round(1 / R, 2), round(eta_loo, 3)) == (0.48, 0.022)      # misconception 3


# ---------------------------------------------------------------- notes, sections 6 and 7

def test_hoeffding_moment_bound_exactly_for_bernoulli_losses():
    for n, p, lam in ((20, 0.1, 5.0), (50, 0.5, 30.0), (200, 0.12, 100.0), (30, 0.9, 30.0)):
        k = np.arange(n + 1)
        moment = np.sum(stats.binom.pmf(k, n, p) * np.exp(lam * (p - k / n)))
        assert moment <= exp(lam**2 / (8 * n))


def test_pinsker_for_bernoulli():
    q, p = np.meshgrid(np.linspace(0.01, 0.99, 99), np.linspace(0.01, 0.99, 99))
    assert np.all(kl_bernoulli(q, p) >= 2 * (q - p) ** 2 - 1e-12)


def test_worked_example_bounds():
    n, kl, emp, delta = 1000, 2.7, 0.12, 0.05
    c = kl + log(1 / delta)
    assert log(1 / delta) == pytest.approx(3.00, abs=0.005) and c == pytest.approx(5.70, abs=0.005)
    assert 8 * sqrt(n) == pytest.approx(253, abs=0.5)
    assert emp + 253 / 8000 + c / 253 == pytest.approx(0.174, abs=0.0005)
    assert emp + 1 / 8 + c / n == pytest.approx(0.251, abs=0.0005)
    assert log(2 * sqrt(n) / delta) == pytest.approx(7.14, abs=0.005)
    assert emp + sqrt((kl + 7.14) / 2000) == pytest.approx(0.190, abs=0.0005)
    assert (kl + log(2 * sqrt(n) / delta)) / n == pytest.approx(0.00984, abs=0.000005)
    assert kl_inverse(emp, 0.00984) == pytest.approx(0.170, abs=0.0005)
    lam_best = sqrt(8 * n * c)                                       # the minimiser of Catoni's bound for a given rho
    assert emp + lam_best / (8 * n) + c / lam_best == pytest.approx(emp + sqrt(c / (2 * n)))
    assert emp + lam_best / (8 * n) + c / lam_best < emp + 253 / 8000 + c / 253
    for bound in (0.174, 0.190, 0.170):
        assert 0.04 < bound - 0.127 < 0.065                           # "loose by about 0.05"


# ---------------------------------------------------------------- solutions

def test_p1_tempered_update():
    p0, p1 = 1 / 0.004**2, 1 / 0.0012**2
    prec = p0 + 0.25 * p1
    assert (p0, p1, 0.25 * p1, prec) == pytest.approx((62_500, 694_444, 173_611, 236_111), abs=0.5)
    assert prec**-0.5 == pytest.approx(0.00206, abs=0.000005)
    assert (p0 * 0.400 + 0.25 * p1 * 0.4035) / prec == pytest.approx(0.40257, abs=0.000005)
    assert 0.0012 / sqrt(0.25) == pytest.approx(0.0024)
    assert p0 / prec == pytest.approx(0.265, abs=0.0005) and p0 / (p0 + p1) == pytest.approx(0.083, abs=0.0005)
    assert ((p0 * 0.400 + p1 * 0.4035) / (p0 + p1), (p0 + p1) ** -0.5) == pytest.approx((0.40321, 0.00115), abs=0.000005)


def test_p2_two_point_example():
    w = 0.5 * np.exp(-np.array([1.0, 3.0]))
    assert w == pytest.approx([0.1839, 0.0249], abs=0.00005) and w.sum() == pytest.approx(0.2088, abs=0.00005)
    rho = w / w.sum()
    assert rho == pytest.approx([0.881, 0.119], abs=0.0005)
    J = lambda r: float(r @ np.array([1.0, 3.0]) + np.sum(special.xlogy(r, r / 0.5)))
    assert J(rho) == pytest.approx(-log(w.sum())) and -log(w.sum()) == pytest.approx(1.566, abs=0.0005)
    assert J(np.array([1.0, 0.0])) == pytest.approx(1.693, abs=0.0005) and J(np.array([0.5, 0.5])) == pytest.approx(2.0)
    assert J(np.array([1.0, 0.0])) - J(rho) == pytest.approx(-log(rho[0])) and -log(rho[0]) == pytest.approx(0.127, abs=0.0005)
    for r1 in np.linspace(0.01, 0.99, 99):
        assert J(np.array([r1, 1 - r1])) >= J(rho) - 1e-12


def test_p3_coverage_against_the_learning_rate():
    sigma, b = 0.145, 0.365
    eta_star = S**2 / sigma**2
    assert eta_star == pytest.approx(0.476, abs=0.0005)
    assert (Z * sqrt(eta_star), Z * sqrt(eta_star / 0.25)) == pytest.approx((1.352, 2.703), abs=0.0005)
    assert 2 * Phi(Z * sqrt(eta_star)) - 1 == pytest.approx(0.824, abs=0.0005)
    assert 2 * Phi(Z * sqrt(eta_star / 0.25)) - 1 == pytest.approx(0.993, abs=0.0005)
    assert [b * sqrt(n) / sigma for n in (10, 40, 160)] == pytest.approx([8.0, 15.9, 31.8], abs=0.05)
    sd40 = sigma / sqrt(40)
    w = b + 1.645 * sd40
    assert (sd40, w) == pytest.approx((0.0229, 0.403), abs=0.0005)
    assert (Z * S / w) ** 2 == pytest.approx(0.237, abs=0.0005) and (Z * S / w) ** 2 / 40 == pytest.approx(0.0059, abs=0.00005)
    assert (Z * S / b) ** 2 == pytest.approx(0.288, abs=0.0005)
    assert (1.135 - w, 1.135 + w) == pytest.approx((0.73, 1.54), abs=0.005)
    assert Z * 0.106 / sqrt(40) == pytest.approx(0.033, abs=0.0005)
    assert w / (Z * 0.106 / sqrt(40)) == pytest.approx(12, abs=0.5)
    assert Phi((b + w) / sd40) - Phi((b - w) / sd40) == pytest.approx(0.95, abs=2e-4)


def test_p4_absolute_loss():
    sigma, n = 0.145, 40
    g = stats.norm.pdf(0, 0, sigma)
    A = 2 * g
    assert 2 / sqrt(2 * pi) == pytest.approx(0.798, abs=0.0005) and A == pytest.approx(5.50, abs=0.005)
    assert sqrt(pi / 2) == pytest.approx(1.2533, abs=0.00005)
    assert sqrt(1 / (A * n * A)) == pytest.approx(sqrt(pi / 2) * sigma / sqrt(n)) and sqrt(pi / 2) * sigma / sqrt(n) == pytest.approx(0.0287, abs=0.00005)
    assert sigma / sqrt(n) == pytest.approx(0.0229, abs=0.00005) and 2 / pi == pytest.approx(0.64, abs=0.005)
    assert 1 / sqrt(n * A) == pytest.approx(0.0674, abs=0.00005) and sqrt(A) == pytest.approx(2.35, abs=0.005)
    A_small = 2 * stats.norm.pdf(0, 0, 1000 * sigma)
    assert A_small == pytest.approx(0.0055, abs=0.00005)
    assert 1 / sqrt(n * A_small) == pytest.approx(2.13, abs=0.005) and 1 / sqrt(n * A_small) / 1000 == pytest.approx(0.0021, abs=0.00005)
    assert 0.0287 / (1 / sqrt(n * A_small) / 1000) == pytest.approx(13.5, abs=0.1)
    # curvature of the risk, variance of the sample median, and the Gibbs posterior at eta*, by computation
    risk = lambda t: integrate.quad(lambda y: abs(y - t) * stats.norm.pdf(y, 0, sigma), -2, 2, points=[t])[0]
    assert (risk(1e-3) - 2 * risk(0) + risk(-1e-3)) / 1e-6 == pytest.approx(A, rel=1e-3)
    rng = np.random.default_rng(4)
    y = rng.normal(0.0, sigma, (20_000, 401))
    assert np.median(y, axis=1).std() == pytest.approx(sqrt(pi / 2) * sigma / sqrt(401), rel=0.03)
    # the Gibbs posterior at eta* = A: its width varies from one data set to the next (the loss is piecewise linear),
    # so the claim about its standard deviation is checked on the average over data sets
    grid = np.linspace(-0.07, 0.07, 1401)
    sds = []
    for y1 in y[:100]:
        log_w = -A * np.abs(y1[:, None] - grid[None, :]).sum(0)
        post = np.exp(log_w - log_w.max())
        post /= post.sum()
        sds.append(sqrt(post @ (grid - post @ grid) ** 2))
    assert np.mean(sds) == pytest.approx(sqrt(pi / 2) * sigma / sqrt(401), rel=0.04)


def test_p5_pac_bayes():
    assert log(151 / 0.05) == pytest.approx(8.01, abs=0.005) and sqrt(log(151 / 0.05) / 2000) == pytest.approx(0.063, abs=0.0005)
    c, n = log(151 / 0.05), 1000
    lam = sqrt(8 * n * c)
    assert lam / (8 * n) + c / lam == pytest.approx(sqrt(c / (2 * n)))
    kl, emp = 2.67, 0.1204
    assert (253 / 8000, (kl + log(100)) / 253) == pytest.approx((0.0316, 0.0288), abs=0.00005)
    assert emp + 253 / 8000 + (kl + log(100)) / 253 == pytest.approx(0.181, abs=0.0005)
    assert sqrt((kl + 7.14) / 2000) == pytest.approx(0.0700, abs=0.00005) and emp + sqrt((kl + 7.14) / 2000) == pytest.approx(0.190, abs=0.0005)


def test_p6_learning_rate_for_prediction():
    sigma, n = 0.145, 40
    R = sigma**2 / S**2
    assert R == pytest.approx(2.1025) and n * (R - 1) == pytest.approx(44.1)
    eta_pred, eta_star = 1 / (n * (R - 1) + R), 1 / R
    assert eta_pred == pytest.approx(0.0216, abs=0.00005)
    hw = lambda eta: Z * S / sqrt(eta * n)
    assert (hw(eta_pred), hw(eta_star)) == pytest.approx((0.211, 0.045), abs=0.0005) and hw(eta_pred) / hw(eta_star) == pytest.approx(4.7, abs=0.05)
    mse = sigma**2 * (1 + 1 / n)
    assert mse == pytest.approx(0.02155, abs=0.000005)
    v = lambda eta: S**2 * (1 + 1 / (eta * n))
    score = lambda eta: 0.5 * log(2 * pi * v(eta)) + mse / (2 * v(eta))
    assert (v(1.0), v(eta_star), v(eta_pred)) == pytest.approx((0.01025, 0.010526, 0.02155), abs=0.000005)
    assert (score(1.0), score(eta_star), score(eta_pred)) == pytest.approx((-0.320, -0.334, -0.500), abs=0.0005)
    assert score(eta_pred) == pytest.approx(0.5 * log(2 * pi * e * mse))
    assert 40 * (0.9 - 1) + 0.9 < 0 and 0.9 / (1 - 0.9) < 40          # R < 1: no finite optimum once n > R / (1 - R)


def test_why_prompts():
    assert Z * 0.106 / sqrt(40) == pytest.approx(0.03, abs=0.005)      # half-width of the corrected retrieval
    assert 0.365 + 1.645 * 0.145 / sqrt(40) == pytest.approx(0.4, abs=0.005)


def test_cumulative(flight):
    c = 101.86 * 0.80e-4 + 1.5 * 4.0e-4 / 0.6
    assert (101.86 * 0.80e-4, 1.5 * 4.0e-4 / 0.6, c) == pytest.approx((0.00815, 0.00100, 0.00915), abs=0.000005)
    assert c * 40 == pytest.approx(0.366, abs=0.0005) and c * 40 / 1.5 == pytest.approx(0.25, abs=0.01)
    assert flight["f_at_40"] == pytest.approx(-0.365, abs=0.0005)     # the teaching model without linearising
    assert 40 / sqrt(12) == pytest.approx(11.5, abs=0.05) and c * 40 / sqrt(12) == pytest.approx(0.106, abs=0.0005)
    assert 0.10 * sqrt(12) / c == pytest.approx(38, abs=0.5)
    R, b = 2.1025, 0.365
    assert (R - 1, log(R)) == pytest.approx((1.1025, 0.743), abs=0.0005) and 0.5 * (R - 1 - log(R)) == pytest.approx(0.180, abs=0.0005)
    assert b**2 / (2 * S**2) == pytest.approx(6.66, abs=0.005) and 40 * b**2 / (2 * S**2) == pytest.approx(266, abs=0.5)
    # the normal KL formula of Week 1.11 against quadrature
    kl = integrate.quad(lambda y: stats.norm.pdf(y, 0, 0.145) * (stats.norm.logpdf(y, 0, 0.145) - stats.norm.logpdf(y, b, S)), -2, 2)[0]
    assert kl == pytest.approx(0.5 * (R - 1 - log(R)) + b**2 / (2 * S**2), rel=1e-6)
    assert log(40) / (2 * 0.02**2) == pytest.approx(4611, abs=0.5)
    assert Z**2 * 0.125 * 0.875 / 0.02**2 == pytest.approx(1050, abs=0.5) and 0.125 * 0.875 == pytest.approx(0.109, abs=0.0005)
