"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.6, recomputed.

The claims that are theorems (uniform ranks, what ABC samples from, the limits of the discrepancy model)
are also checked by simulation or by linear algebra on examples.
"""
from math import comb, factorial, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse import spectra
from uqcourse.simulator import Camera, Scene

SCENE = Scene()
E_OUT, D, R_, F_ = SCENE.E_out, SCENE.depth, SCENE.r, SCENE.F
G0 = R_ * E_OUT / pi                       # reflected continuum radiance
L_OUT = G0 + F_
L_IN = R_ * D * E_OUT / pi + F_
CAM = Camera()
K_DN = CAM.response * 0.002                # DN per unit of radiance at the lab's exposure time
Z50, Z90 = stats.norm.ppf(0.75), stats.norm.ppf(0.95)


def rel_var_mean_signal(L, n_pix):
    """Relative variance of a mean signal of n_pix pixels (photon-transfer relation of Week 1.5)."""
    S = K_DN * L
    return (CAM.gain * S + CAM.read_noise**2) / n_pix / S**2


def band_depths():
    wl = spectra.grid()
    E = spectra.irradiance(wl)
    return [spectra.band_depth(wl, E, spectra.IN_CENTRE + s / 1000.0) for s in (-20.0, 0.0, 20.0)]


# ----------------------------------------------------------------------------- the case study (notes 2 and 7, P4)

def test_sensitivities_and_nominal_budget():
    assert L_OUT == pytest.approx(154.29, abs=0.005)
    assert (F_ - L_OUT) / (1 - D) == pytest.approx(-254.6, abs=0.05)
    assert L_OUT / (1 - D) == pytest.approx(257.1, abs=0.05)
    rho = L_IN / L_OUT
    sd_rho = rho * sqrt(rel_var_mean_signal(L_IN, 25) + rel_var_mean_signal(L_OUT, 25))
    assert sd_rho == pytest.approx(0.000497, abs=0.0000005)
    noise = L_OUT / (1 - D) * sd_rho
    assert noise == pytest.approx(0.128, abs=0.0005)
    assert 0.02 * F_ == pytest.approx(0.030)
    assert sqrt(noise**2 + 0.030**2) == pytest.approx(0.131, abs=0.0005)


def test_discrepancy_of_the_band_depth_has_the_shape_of_a_sensitivity():
    # notes, section 2: two summaries (rho, a), two parameters (F, r); c = J^-1 u, and its F-component is -dF/dd
    def summaries(F, r, d):
        L_in, L_out = r * d * E_OUT / pi + F, r * E_OUT / pi + F
        return np.array([L_in / L_out, pi * L_out / E_OUT])
    h = 1e-6
    J = np.column_stack([(summaries(F_ + h, R_, D) - summaries(F_ - h, R_, D)) / (2 * h),
                         (summaries(F_, R_ + h, D) - summaries(F_, R_ - h, D)) / (2 * h)])
    u = (summaries(F_, R_, D + h) - summaries(F_, R_, D - h)) / (2 * h)
    assert abs(np.linalg.det(J)) > 0
    c = np.linalg.solve(J, u)
    assert c[0] == pytest.approx(254.6, abs=0.05) and c[0] == pytest.approx(-(F_ - L_OUT) / (1 - D), rel=1e-6)
    assert c[1] == pytest.approx(-pi * c[0] / E_OUT, rel=1e-6)      # the reflectance gives way so that a stays


def test_a_wrong_band_depth_is_absorbed_exactly():
    d_minus, d0, d_plus = band_depths()
    assert d0 == pytest.approx(0.400, abs=1e-6)
    assert d_plus == pytest.approx(0.40300, abs=0.000005)
    assert d_plus / d0 - 1 == pytest.approx(0.0075, abs=0.00005)
    # notes, section 7, step 2: the 20 pm filter; P4(a): a band depth of exactly 0.403
    for d_true, F_quoted, rho_quoted, shift_quoted in ((d_plus, 2.265, 0.40881, 0.765), (0.403, 2.264, 0.40880, 0.764)):
        rho_obs = (R_ * d_true * E_OUT / pi + F_) / L_OUT
        assert rho_obs == pytest.approx(rho_quoted, abs=0.000005)
        F_sim = L_OUT * (rho_obs - D) / (1 - D)                 # the simulator keeps L_out, which a fixes
        r_sim = pi * (L_OUT - F_sim) / E_OUT
        assert F_sim == pytest.approx(F_quoted, abs=0.0005) and r_sim == pytest.approx(0.3980, abs=0.00005)
        # it reproduces both summaries exactly
        assert (r_sim * D * E_OUT / pi + F_sim) / (r_sim * E_OUT / pi + F_sim) == pytest.approx(rho_obs, abs=1e-12)
        assert pi * (r_sim * E_OUT / pi + F_sim) / E_OUT == pytest.approx(pi * L_OUT / E_OUT, abs=1e-12)
        # and the first-order prediction is exact
        assert F_sim - F_ == pytest.approx((d_true - D) * (L_OUT - F_) / (1 - D), abs=1e-9)
        assert F_sim - F_ == pytest.approx(shift_quoted, abs=0.0005)
    assert 0.003 * 152.79 / 0.6 == pytest.approx(0.764, abs=0.0005) and G0 == pytest.approx(152.79, abs=0.005)
    assert 0.765 / 0.131 == pytest.approx(5.8, abs=0.05)


def test_floor_and_anchor():
    d_minus, d0, d_plus = band_depths()
    tau_d = (d_plus - d_minus) / 2
    assert tau_d == pytest.approx(0.00294, abs=0.000005)
    assert tau_d / d0 == pytest.approx(0.0074, abs=0.00005)
    floor = 254.6 * 0.00294
    assert floor == pytest.approx(0.749, abs=0.0005)
    assert abs((F_ - L_OUT) / (1 - D)) * tau_d == pytest.approx(0.749, abs=0.0005)
    assert sqrt(0.128**2 + 0.030**2 + 0.749**2) == pytest.approx(0.760, abs=0.0005)
    assert sqrt(0.0128**2 + 0.030**2 + 0.749**2) == pytest.approx(0.750, abs=0.0005)
    assert sqrt(0.030**2 + 0.749**2) == pytest.approx(0.750, abs=0.0005)          # the limit of unlimited blocks
    # the reference: 250 pixel-frames of a grey target of reflectance 0.5 (the lab's assumption)
    L_ref = 0.5 * E_OUT / pi
    u_ref = sqrt(rel_var_mean_signal(D * L_ref, 250) + rel_var_mean_signal(L_ref, 250))
    assert u_ref == pytest.approx(0.00035, abs=0.00001)
    assert 254.6 * 0.4 * 0.00035 == pytest.approx(0.036, abs=0.0005)
    assert sqrt(0.131**2 + 0.036**2) == pytest.approx(0.136, abs=0.0005)
    assert 0.760 / 0.136 == pytest.approx(5.6, abs=0.05)
    # the requirement read backwards
    assert 0.15 / 254.6 / D == pytest.approx(0.00147, abs=0.000005)
    assert 20 * 0.15 / 0.749 == pytest.approx(4.0, abs=0.05)


def test_path_is_not_anchored_by_a_dark_reference():
    wl = spectra.grid()
    E = spectra.irradiance(wl)
    resp = spectra.gaussian_response(wl, spectra.IN_CENTRE)
    T = spectra.transmittance_path(wl, 30.0)
    t_r = spectra.band_mean(wl, E * T, resp) / spectra.band_mean(wl, E, resp)
    t_F = spectra.band_mean(wl, T, resp)
    assert t_r == pytest.approx(0.9976, abs=0.00005) and t_F == pytest.approx(0.9881, abs=0.00005)
    assert 1 - t_F == pytest.approx(0.012, abs=0.0005)
    L_in = R_ * D * t_r * E_OUT / pi + F_ * t_F
    F_anchored = (L_in - D * t_r * L_OUT) / (1 - D * t_r)
    assert F_anchored == pytest.approx(F_ * (t_F - D * t_r) / (1 - D * t_r), abs=1e-12)
    assert F_anchored / F_ == pytest.approx(0.980, abs=0.0005)
    assert F_anchored - F_ == pytest.approx(-0.030, abs=0.0005)


# ----------------------------------------------------------------------------- Result 1 and P3

def test_discrepancy_limits_by_linear_algebra():
    rng = np.random.default_rng(0)
    n, p, tau = 7, 2, 0.8
    J = rng.standard_normal((n, p))
    V = lambda Sigma_delta, s2: np.linalg.inv(J.T @ np.linalg.solve(Sigma_delta + s2 * np.eye(n), J))
    # (a) a parameter change and a discrepancy of the same shape are the same data
    theta, theta2, delta = rng.standard_normal(p), rng.standard_normal(p), rng.standard_normal(n)
    assert J @ theta + delta == pytest.approx(J @ theta2 + delta + J @ (theta - theta2))
    # (c) positive definite discrepancy covariance
    A = rng.standard_normal((n, n))
    Sd = A @ A.T + np.eye(n)
    assert V(Sd, 1e-9) == pytest.approx(np.linalg.inv(J.T @ np.linalg.solve(Sd, J)), rel=1e-6)
    # (c) a discrepancy shaped like a sensitivity: exact at every noise level
    c = np.array([0.6, -1.1])
    u = J @ c
    for s2 in (1.0, 0.01, 1e-6):
        assert V(tau**2 * np.outer(u, u), s2) == pytest.approx(s2 * np.linalg.inv(J.T @ J) + tau**2 * np.outer(c, c), rel=1e-5)
    # (c) a shape outside the column space: the variance vanishes with the noise
    u_out = rng.standard_normal(n)
    v_small, v_smaller = V(tau**2 * np.outer(u_out, u_out), 1e-4), V(tau**2 * np.outer(u_out, u_out), 1e-6)
    assert np.trace(v_smaller) == pytest.approx(np.trace(v_small) / 100, rel=0.01)


def test_p3():
    x = np.array([1.0, 2.0, 3.0])
    s2, t2 = 0.1**2, 0.5**2
    assert x.sum() == 6 and (x**2).sum() == 14 and ((x - x.mean()) ** 2).sum() == 2
    assert (x * (2 * x + 0.7)).sum() / 14 == pytest.approx(2.3)
    var = lambda Sd, s2=s2: 1 / (x @ np.linalg.solve(Sd + s2 * np.eye(3), x))
    vb = var(t2 * np.ones((3, 3)))
    assert vb == pytest.approx(s2 * (s2 + 3 * t2) / (14 * s2 + 6 * t2)) and 0.01 * 0.76 / 1.64 == pytest.approx(vb)
    assert (vb, sqrt(vb)) == pytest.approx((0.00463, 0.068), abs=0.0005)
    assert var(t2 * np.ones((3, 3)), 1e-8) == pytest.approx(1e-8 / 2, rel=1e-4)
    vc = var(t2 * np.outer(x, x))
    assert vc == pytest.approx(t2 + s2 / 14) and (vc, sqrt(vc)) == pytest.approx((0.2507, 0.501), abs=0.0005)
    assert sqrt(var(t2 * np.outer(x, x), 1e-10)) == pytest.approx(0.5, abs=1e-6)
    vd = var(t2 * np.eye(3))
    assert vd == pytest.approx((t2 + s2) / 14) and (vd, sqrt(vd)) == pytest.approx((0.01857, 0.136), abs=0.0005)
    assert 0.5 / sqrt(14) == pytest.approx(0.134, abs=0.0005)


# ----------------------------------------------------------------------------- Result 2 and P2

def test_uniform_ball_variance_per_axis():
    rng = np.random.default_rng(1)
    for k in (1, 2, 3):
        z = rng.uniform(-1, 1, size=(400_000, k))
        z = z[(z**2).sum(axis=1) <= 1]
        assert z[:, 0].var() == pytest.approx(1 / (k + 2), rel=0.01)


def test_abc_samples_the_enlarged_model():
    # one summary, flat prior (uniform and wide), x | theta ~ N(theta, sigma^2)
    rng = np.random.default_rng(2)
    sigma, x_o = 1.0, 0.3
    theta = rng.uniform(-12, 12, 4_000_000)
    x = theta + sigma * rng.standard_normal(theta.size)
    rates = []
    for eps in (2.0, 1.0):
        keep = np.abs(x - x_o) <= eps
        rates.append(keep.mean())
        assert theta[keep].var() == pytest.approx(sigma**2 + eps**2 / 3, rel=0.02)
        assert theta[keep].mean() == pytest.approx(x_o, abs=0.02)
    assert rates[0] / rates[1] == pytest.approx(2.0, rel=0.02)
    assert sqrt(3 * (1.05**2 - 1)) == pytest.approx(0.555, abs=0.0005)


def test_p2_lab_prediction():
    added = 257.1 * 0.2 * 0.00528
    assert added == pytest.approx(0.2715, abs=0.0001) and round(added - 1e-9, 3) == 0.271
    assert sqrt(0.131**2 + added**2) == pytest.approx(0.301, abs=0.0005)
    a = pi * L_OUT / E_OUT
    assert 0.2 * 0.0727 == pytest.approx(0.0145, abs=0.00005)
    through_a = F_ / a * 0.2 * 0.0727
    assert through_a == pytest.approx(0.054, abs=0.0005)
    assert sqrt(0.131**2 + added**2 + through_a**2) == pytest.approx(0.306, abs=0.0005)
    assert (0.4 / 0.1) ** 2 == pytest.approx(16)


# ----------------------------------------------------------------------------- Result 3 and P5

def test_npe_minimiser_is_the_posterior():
    sigma = 0.1
    alpha, s = 1 / (1 + sigma**2), sqrt(sigma**2 / (1 + sigma**2))
    assert (alpha, s) == pytest.approx((0.990, 0.0995), abs=0.0005)
    # expected loss in closed form: E(theta - a x - b)^2 / (2 s^2) + log s
    def loss(a, b, s_):
        mse = (1 - a) ** 2 + a**2 * sigma**2 + b**2
        return mse / (2 * s_**2) + np.log(s_)
    best = loss(alpha, 0.0, s)
    for da, db, ds in ((0.01, 0, 0), (-0.01, 0, 0), (0, 0.02, 0), (0, 0, 0.01), (0, 0, -0.01)):
        assert loss(alpha + da, db, s + ds) > best
    # the loss is the average KL divergence to the exact posterior, up to a constant
    kl = lambda a, b, s_: np.log(s_ / s) + (s**2 + ((a - alpha) ** 2 * (1 + sigma**2) + b**2)) / (2 * s_**2) - 0.5
    for a, b, s_ in ((0.9, 0.1, 0.2), (1.0, 0.0, 0.1), (0.95, -0.2, 0.05)):
        assert loss(a, b, s_) - best == pytest.approx(kl(a, b, s_), abs=1e-12)
    # P5(b): an offset the simulator does not know
    c = 0.3
    assert (1 - alpha) ** 2 + alpha**2 * sigma**2 == pytest.approx(s**2)
    shift = alpha * c / s
    assert shift == pytest.approx(2.985, abs=0.0005) and round(shift, 2) == 2.99
    assert stats.norm.cdf(Z90 - shift) - stats.norm.cdf(-Z90 - shift) == pytest.approx(0.090, abs=0.0005)
    # P5(d)
    assert alpha * 25 == pytest.approx(24.75, abs=0.005) and 25 / sqrt(1 + sigma**2) == pytest.approx(24.9, abs=0.05)


def test_ratio_trick():
    # Bayes-optimal classifier of joint pairs against shuffled pairs, on the model of P5
    sigma = 0.1
    theta, x = 0.4, 0.55
    joint = stats.norm.pdf(theta) * stats.norm.pdf(x, theta, sigma)
    shuffled = stats.norm.pdf(theta) * stats.norm.pdf(x, 0, sqrt(1 + sigma**2))
    prob = joint / (joint + shuffled)
    log_odds = np.log(prob / (1 - prob))
    assert log_odds == pytest.approx(stats.norm.logpdf(x, theta, sigma) - stats.norm.logpdf(x, 0, sqrt(1 + sigma**2)))


# ----------------------------------------------------------------------------- Result 4, P1, P6, C2

def test_rank_probability_by_the_beta_integral():
    for L in (1, 3, 99):
        for j in (0, L // 2, L):
            value = integrate.quad(lambda u: comb(L, j) * u**j * (1 - u) ** (L - j), 0, 1)[0]
            assert value == pytest.approx(1 / (L + 1), rel=1e-8)
            assert comb(L, j) * factorial(j) * factorial(L - j) / factorial(L + 1) == pytest.approx(1 / (L + 1))
            assert factorial(L) / factorial(L + 1) == pytest.approx(1 / (L + 1))


def _sbc_normal(rng, N, L, sampler, prior_sd=1.0, noise_sd=0.5, test_quantity=None):
    """SBC in the normal-normal model; `sampler(x, post_mean, post_sd)` returns (N, L) draws."""
    theta = prior_sd * rng.standard_normal(N)
    x = theta + noise_sd * rng.standard_normal(N)
    post_var = 1 / (1 / prior_sd**2 + 1 / noise_sd**2)
    draws = sampler(x, post_var * x / noise_sd**2, sqrt(post_var))
    if test_quantity is not None:
        return (test_quantity(draws, x[:, None]) < test_quantity(theta, x)[:, None]).sum(axis=1)
    return (draws < theta[:, None]).sum(axis=1)


def _chi2_p(ranks, L, n_bins=10):
    counts = np.bincount(ranks * n_bins // (L + 1), minlength=n_bins)
    return stats.chi2.sf(((counts - len(ranks) / n_bins) ** 2 / (len(ranks) / n_bins)).sum(), n_bins - 1)


def _central(ranks, L, level):
    lo, hi = (1 - level) / 2 * (L + 1), (1 + level) / 2 * (L + 1)
    return np.mean((ranks >= lo) & (ranks < hi))


def test_sbc_by_simulation():
    rng = np.random.default_rng(3)
    N, L = 20_000, 99
    exact = lambda x, m, s: m[:, None] + s * rng.standard_normal((len(x), L))
    ranks = _sbc_normal(rng, N, L, exact)
    assert _chi2_p(ranks, L) > 1e-3
    assert np.bincount(ranks, minlength=L + 1).std() < 3 * sqrt(N / (L + 1))      # every rank, not only the deciles
    assert _central(ranks, L, 0.5) == pytest.approx(0.5, abs=0.015)
    # the prior passes
    prior = lambda x, m, s: rng.standard_normal((len(x), L))
    assert _chi2_p(_sbc_normal(rng, N, L, prior), L) > 1e-3
    # wrong width: 2 Phi(s z_c) - 1
    for scale, quoted in ((2.0, 0.823), (1.15, 0.562), (0.8, 0.411)):
        assert 2 * stats.norm.cdf(scale * Z50) - 1 == pytest.approx(quoted, abs=0.0006)
        wide = lambda x, m, s, k=scale: m[:, None] + k * s * rng.standard_normal((len(x), L))
        r = _sbc_normal(rng, N, L, wide)
        assert _central(r, L, 0.5) == pytest.approx(quoted, abs=0.015)
        assert _chi2_p(r, L) < 1e-6
    assert round(100 * (2 * stats.norm.cdf(1.15 * Z50) - 1)) == 56 and round(100 * (2 * stats.norm.cdf(2 * Z50) - 1)) == 82
    # bias of half a posterior standard deviation: coverage of the 90 % interval, and a slope towards low ranks
    assert stats.norm.cdf(Z90 - 0.5) - stats.norm.cdf(-Z90 - 0.5) == pytest.approx(0.858, abs=0.0005)
    biased = lambda x, m, s: m[:, None] + 0.5 * s + s * rng.standard_normal((len(x), L))
    r = _sbc_normal(rng, N, L, biased)
    assert _central(r, L, 0.9) == pytest.approx(0.858, abs=0.012)
    assert np.mean(r < (L + 1) / 2) > 0.6


def test_sbc_with_a_data_dependent_quantity_separates_prior_from_posterior():
    rng = np.random.default_rng(4)
    N, L, noise_sd = 5000, 99, 0.5
    loglik = lambda theta, x: -0.5 * ((x - theta) / noise_sd) ** 2
    exact = lambda x, m, s: m[:, None] + s * rng.standard_normal((len(x), L))
    prior = lambda x, m, s: rng.standard_normal((len(x), L))
    assert _chi2_p(_sbc_normal(rng, N, L, exact, noise_sd=noise_sd, test_quantity=loglik), L) > 1e-3
    r = _sbc_normal(rng, N, L, prior, noise_sd=noise_sd, test_quantity=loglik)
    assert _chi2_p(r, L) < 1e-6 and r.mean() > 0.6 * L, "prior draws explain the data worse than the generating parameter"


def test_autocorrelated_draws_give_a_spurious_u():
    rng = np.random.default_rng(5)
    N, L, phi = 5000, 99, 0.95
    chain = np.empty((N, L))
    chain[:, 0] = rng.standard_normal(N)
    for l in range(1, L):
        chain[:, l] = phi * chain[:, l - 1] + sqrt(1 - phi**2) * rng.standard_normal(N)      # correct marginal, correlated
    ranks = (chain < rng.standard_normal(N)[:, None]).sum(axis=1)
    counts = np.bincount(ranks * 10 // (L + 1), minlength=10)
    assert counts[0] > 1.5 * N / 10 and counts[-1] > 1.5 * N / 10 and counts[4] < 0.8 * N / 10


def test_resolution_of_sbc():
    assert 0.5 / sqrt(1000) == pytest.approx(0.0158, abs=0.00005) and 0.5 / sqrt(200) == pytest.approx(0.035, abs=0.0005)
    assert round(100 * 0.5 / sqrt(1000), 1) == 1.6
    excess = 2 * stats.norm.cdf(1.15 * Z50) - 1 - 0.5
    assert 3.5 < excess / (0.5 / sqrt(1000)) < 4.2 and excess / (0.5 / sqrt(200)) < 2
    # P1(c), (d)
    assert 1000 / 10 == 100 and sqrt(1000 * 0.1 * 0.9) == pytest.approx(9.5, abs=0.05)
    target = 0.5 + 2 * 0.0158
    assert target == pytest.approx(0.5316) and (1 + target) / 2 == pytest.approx(0.7658)
    assert stats.norm.ppf(0.7658) / Z50 == pytest.approx(1.075, abs=0.0005)
    assert Z50 == pytest.approx(0.6745, abs=0.00005) and Z90 == pytest.approx(1.645, abs=0.0005)
    # P6(c)
    shift = 2 * stats.norm.cdf(1.05 * Z50) - 1 - 0.5
    assert shift == pytest.approx(0.0212, abs=0.00005)
    assert (1.5 / shift) ** 2 == pytest.approx(5000, rel=0.01)


def test_c2_two_coverages():
    # Week 1.9: prior N(300, 0.5^2), data sd 0.447, truth 301
    w = 4 / 9
    post, samp = 1 / 3, (1 - w) * 0.4472
    assert (samp, w * 1.0, 1.96 * post) == pytest.approx((0.248, 0.444, 0.653), abs=0.0006)
    lo, hi = (-1.96 * post + w) / samp, (1.96 * post + w) / samp
    assert stats.norm.cdf(hi) - stats.norm.cdf(lo) == pytest.approx(0.80, abs=0.002)
    # the exact posterior of that model has uniform ranks, whatever the weight of the prior
    rng = np.random.default_rng(6)
    L = 99
    exact = lambda x, m, s: m[:, None] + s * rng.standard_normal((len(x), L))
    ranks = _sbc_normal(rng, 20_000, L, exact, prior_sd=0.5, noise_sd=0.4472)
    assert _chi2_p(ranks, L) > 1e-3 and _central(ranks, L, 0.95) == pytest.approx(0.95, abs=0.006)


# ----------------------------------------------------------------------------- C1, C3

def test_c1_effective_sample_size():
    s1, s2, rho = 0.131, 0.0080, 0.19
    root_det = s1 * s2 * sqrt(1 - rho**2)
    assert root_det == pytest.approx(0.00103, abs=0.000005)
    # integral of the squared density of a bivariate normal, by quadrature in standardised coordinates
    dens = lambda y, x: stats.multivariate_normal.pdf([x, y], mean=[0, 0], cov=[[1, rho], [rho, 1]]) ** 2
    integral = integrate.dblquad(dens, -8, 8, -8, 8)[0] / (s1 * s2)
    assert integral == pytest.approx(1 / (4 * pi * root_det), rel=1e-5)
    ratio = 4 * pi * root_det / 1.0
    assert ratio == pytest.approx(0.0129, abs=0.00005)
    assert 300_000 * ratio == pytest.approx(3880, abs=5)
    assert 300_000 * ratio / 210 == pytest.approx(18, abs=0.5)
    # the effective sample size of prior draws weighted by that posterior, by simulation
    rng = np.random.default_rng(7)
    theta = np.column_stack([1.6 + 4 * (rng.random(400_000) - 0.5), 0.40 + 0.25 * (rng.random(400_000) - 0.5)])
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w = stats.multivariate_normal.pdf(theta, mean=[1.6, 0.40], cov=cov)
    assert w.sum() ** 2 / (w**2).sum() / len(w) == pytest.approx(ratio, rel=0.03)


def test_c3_ten_tests():
    assert 1 - 0.95**10 == pytest.approx(0.40, abs=0.002) and 0.05 / 10 == pytest.approx(0.005)
    assert 15 * 0.05 == pytest.approx(0.75)          # lab A4: expected false alarms among fifteen small runs
