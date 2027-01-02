"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.10, recomputed.

Numbers that come from the lab (the table of notes section 8) are checked in test_lab.py.
"""
from math import ceil, exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, sparse, stats

from uqcourse.simulator import Camera, Scene

phi, Phi, ppf = stats.norm.pdf, stats.norm.cdf, stats.norm.ppf
Y5 = np.array([0.8, 1.1, 1.3, 1.6, 2.7])


def pinball(y, q, tau):
    u = np.asarray(y, float) - np.asarray(q, float)
    return np.where(u >= 0, tau * u, (tau - 1) * u)


def qr_lp(Phi_, y, tau):
    n, p = Phi_.shape
    cost = np.concatenate([np.zeros(p), tau * np.ones(n), (1 - tau) * np.ones(n)])
    A = sparse.hstack([sparse.csr_matrix(Phi_), sparse.eye(n), -sparse.eye(n)], format="csr")
    res = optimize.linprog(cost, A_eq=A, b_eq=y, bounds=[(None, None)] * p + [(0, None)] * (2 * n), method="highs")
    return res.x[:p]


# ---------------------------------------------------------------------------------------------
# Result 1 and section 3
# ---------------------------------------------------------------------------------------------

def test_five_retrievals():
    risk = lambda q, tau: float(pinball(Y5, q, tau).mean())
    assert 0.7 * 1.1 == pytest.approx(0.77) and 0.3 * (0.8 + 0.5 + 0.3) == pytest.approx(0.48)
    assert risk(1.6, 0.7) == pytest.approx(0.25) and risk(1.3, 0.7) == pytest.approx(0.28) and risk(2.7, 0.7) == pytest.approx(0.36)
    # slopes G_n - tau between neighbouring sample values
    assert (risk(1.6, 0.7) - risk(1.3, 0.7)) / 0.3 == pytest.approx(0.6 - 0.7)
    assert (risk(2.7, 0.7) - risk(1.6, 0.7)) / 1.1 == pytest.approx(0.8 - 0.7)
    grid = np.round(np.arange(0.5, 3.0005, 0.001), 3)
    r7 = np.array([risk(q, 0.7) for q in grid])
    assert grid[r7.argmin()] == pytest.approx(1.6) and np.sum(r7 <= r7.min() + 1e-12) == 1
    assert Y5[ceil(5 * 0.7) - 1] == 1.6
    r8 = np.array([risk(q, 0.8) for q in grid])
    flat = grid[r8 <= r8.min() + 1e-12]
    assert (flat.min(), flat.max()) == pytest.approx((1.6, 2.7)) and r8.min() == pytest.approx(0.24)
    assert (0.8 * 1.1 + 0.2 * 1.6) / 5 == pytest.approx(0.24)
    assert 4 / 5 == 0.8 and 9 / 10 == 0.9


def test_identity_one_outcome_and_expected():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = np.sort(rng.normal(size=2))
        y, tau = rng.normal(), rng.uniform(0.02, 0.98)
        lhs = float(pinball(y, b, tau) - pinball(y, a, tau))
        rhs = (b - max(a, min(y, b))) * 1.0 - tau * (b - a)          # integral of 1{y <= t} - tau over [a, b]
        assert lhs == pytest.approx(rhs, abs=1e-12)
    # expected version, for a distribution with an atom and a gap (no density)
    vals, probs = np.array([0.0, 1.0, 1.0, 3.0]), np.array([0.2, 0.3, 0.2, 0.3])
    G = lambda t: float(probs[vals <= t].sum())
    R = lambda q, tau: float(np.sum(probs * pinball(vals, q, tau)))
    for tau in (0.1, 0.5, 0.7, 0.9):
        for a, b in ((-1.0, 0.5), (0.5, 2.0), (1.0, 3.5), (-2.0, 4.0)):
            integral = integrate.quad(lambda t: G(t) - tau, a, b, points=[0.0, 1.0, 3.0], limit=200)[0]
            assert R(b, tau) - R(a, tau) == pytest.approx(integral, abs=1e-8)
    # tau = 0.7 is the height of a flat stretch of G between 1 and 3: every point of [1, 3] is a minimiser
    grid = np.linspace(-1, 4, 5001)
    r = np.array([R(q, 0.7) for q in grid])
    flat = grid[r <= r.min() + 1e-12]
    assert (flat.min(), flat.max()) == pytest.approx((1.0, 3.0), abs=1e-3)
    # tau = 0.5 is crossed by the jump at 1: unique minimiser at the jump, which is inf{q: G(q) >= tau}
    r = np.array([R(q, 0.5) for q in grid])
    assert grid[r.argmin()] == pytest.approx(1.0, abs=1e-3) and np.sum(r <= r.min() + 1e-12) == 1


def test_order_statistic_minimises():
    rng = np.random.default_rng(2)
    for n, tau in ((11, 0.3), (50, 0.05), (201, 0.9), (37, 0.5)):
        y = np.sort(rng.standard_t(2, n))                        # heavy tails: no variance needed
        risk = pinball(y[None, :], y[:, None], tau).mean(axis=1)
        assert y[risk.argmin()] == y[ceil(n * tau) - 1]


def test_quantile_precision():
    sd_q = lambda tau: sqrt(tau * (1 - tau)) / phi(ppf(tau))
    assert sd_q(0.5) == pytest.approx(1.253, abs=0.0005) and sd_q(0.95) == pytest.approx(2.113, abs=0.0005)
    plug_in = sqrt(1 + 1.645**2 / 2)
    assert plug_in == pytest.approx(1.534, abs=0.0005)
    assert (sd_q(0.95) / plug_in) ** 2 == pytest.approx(1.90, abs=0.005)
    assert sd_q(0.5) ** 2 == pytest.approx(pi / 2) and pi / 2 == pytest.approx(1.57, abs=0.005)
    # simulation: sample quantile and Gaussian plug-in, n = 400
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6000, 400))
    assert np.quantile(x, 0.95, axis=1).std() * 20 == pytest.approx(2.113, rel=0.05)
    assert (x.mean(axis=1) + 1.645 * x.std(axis=1, ddof=1)).std() * 20 == pytest.approx(1.534, rel=0.05)
    # curvature: R(q) - R(q_tau) ~ g(q_tau) (q - q_tau)^2 / 2
    q0, dq = ppf(0.95), 0.02
    excess = integrate.quad(lambda t: Phi(t) - 0.95, q0, q0 + dq)[0]
    assert excess == pytest.approx(0.5 * phi(q0) * dq**2, rel=0.02)


def test_training_coverage_is_automatic():
    rng = np.random.default_rng(4)
    n, p = 240, 4
    X = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))])       # columns unrelated to y
    y = rng.standard_t(3, n) * (1 + rng.uniform(size=n))
    below = {}
    for tau in (0.05, 0.95, 0.3):
        r = y - X @ qr_lp(X, y, tau)
        n_neg, n_zero = int(np.sum(r < -1e-8)), int(np.sum(np.abs(r) <= 1e-8))
        assert n_zero == p
        assert n_neg <= n * tau + 1e-9 <= n_neg + n_zero + 2e-9
        below[tau] = (n_neg, n_zero)
    between = 1 - below[0.05][0] / n - (n - below[0.95][0] - below[0.95][1]) / n
    assert 0.90 - 1e-9 <= between <= 0.90 + 2 * p / n + 1e-9
    assert 7 / 3072 == pytest.approx(0.0023, abs=0.00005) and 0.90 + 2 * 7 / 3072 == pytest.approx(0.905, abs=0.0005)


def test_rearrangement():
    rng = np.random.default_rng(5)
    for _ in range(300):
        t1, t2 = np.sort(rng.uniform(0.01, 0.99, 2))
        q2, q1 = np.sort(rng.normal(size=2))                      # q1 > q2: crossed
        y = rng.normal(scale=2)
        before = pinball(y, q1, t1) + pinball(y, q2, t2)
        after = pinball(y, q2, t1) + pinball(y, q1, t2)
        assert float(before - after) == pytest.approx((t2 - t1) * (q1 - q2), abs=1e-12)


def test_equivariance_lognormal():
    assert exp(0.0) == 1.0
    assert exp(0.6 * ppf(0.9)) == pytest.approx(2.157, abs=0.0005) and ppf(0.9) == pytest.approx(1.2816, abs=0.00005)
    assert exp(0.6**2 / 2) == pytest.approx(1.197, abs=0.0005)
    assert 1 - 1 / exp(0.18) == pytest.approx(0.16, abs=0.005)
    assert stats.lognorm.ppf(0.9, 0.6) == pytest.approx(exp(0.6 * ppf(0.9))) and stats.lognorm.mean(0.6) == pytest.approx(exp(0.18))


# ---------------------------------------------------------------------------------------------
# Scores as pinball losses
# ---------------------------------------------------------------------------------------------

def test_interval_score_is_two_pinball_losses():
    rng = np.random.default_rng(6)
    for alpha in (0.05, 0.1, 0.32):
        l, w, y = rng.normal(size=400), rng.uniform(0.1, 3, 400), rng.normal(scale=3, size=400)
        u = l + w
        direct = (u - l) + 2 / alpha * np.clip(l - y, 0, None) + 2 / alpha * np.clip(y - u, 0, None)
        assert 2 / alpha * (pinball(y, l, alpha / 2) + pinball(y, u, 1 - alpha / 2)) == pytest.approx(direct)


def test_crps_is_integral_of_pinball_losses():
    mu, sd, y = 1.0, 2.0, 2.5
    z = (y - mu) / sd
    closed = sd * (z * (2 * Phi(z) - 1) + 2 * phi(z) - 1 / sqrt(pi))
    assert closed == pytest.approx(0.896, abs=0.0005)
    by_threshold = integrate.quad(lambda t: (stats.norm.cdf(t, mu, sd) - (y <= t)) ** 2, -30, 30, points=[y], limit=200)[0]
    by_quantile = 2 * integrate.quad(lambda tau: float(pinball(y, stats.norm.ppf(tau, mu, sd), tau)), 0, 1, points=[Phi(z)], limit=200)[0]
    assert by_threshold == pytest.approx(closed, abs=1e-6) and by_quantile == pytest.approx(closed, abs=1e-5)
    # a skewed forecast as well
    G = stats.gamma(2.0)
    a = integrate.quad(lambda t: (G.cdf(t) - (1.7 <= t)) ** 2, 0, 60, points=[1.7], limit=200)[0]
    b = 2 * integrate.quad(lambda tau: float(pinball(1.7, G.ppf(tau), tau)), 0, 1, points=[G.cdf(1.7)], limit=200)[0]
    assert a == pytest.approx(b, abs=1e-5)


def test_ideal_gaussian_scores():
    for tau in (0.05, 0.3, 0.5, 0.95):
        q = ppf(tau)
        expected = integrate.quad(lambda x: float(pinball(x, q, tau)) * phi(x), -12, 12, points=[q])[0]
        assert expected == pytest.approx(phi(q), abs=1e-8)
        assert q * Phi(q) + phi(q) == pytest.approx(integrate.quad(lambda x: (q - x) * phi(x), -12, q)[0], abs=1e-8)
    assert integrate.quad(lambda x: phi(x) ** 2, -12, 12)[0] == pytest.approx(1 / (2 * sqrt(pi)))
    assert 1 / sqrt(pi) == pytest.approx(0.564, abs=0.0005)
    z = ppf(0.95)
    assert z == pytest.approx(1.645, abs=0.0005) and phi(z) == pytest.approx(0.1031, abs=0.00005)
    assert 2 / 0.1 * 2 * phi(z) == pytest.approx(4.125, abs=0.001) and 40 * 0.1031 == pytest.approx(4.125, abs=0.002)
    width, penalty = 2 * z, 2 / 0.1 * 2 * (phi(z) - z * 0.05)
    assert (width, penalty) == pytest.approx((3.290, 0.836), abs=0.0006) and width + penalty == pytest.approx(4.125, abs=0.001)
    # by simulation
    x = np.random.default_rng(7).standard_normal(400_000)
    sim = np.mean(2 * z + 20 * np.clip(-z - x, 0, None) + 20 * np.clip(x - z, 0, None))
    assert sim == pytest.approx(4.125, abs=0.02)
    assert 1.453 / 4.125 == pytest.approx(0.352, abs=0.0005) and 0.790 / 4.125 == pytest.approx(0.192, abs=0.0005)


def test_ten_level_rule():
    levels = (np.arange(10) + 0.5) / 10
    first_five = phi(ppf(levels[:5]))
    assert first_five == pytest.approx([0.1031, 0.2332, 0.3178, 0.3704, 0.3958], abs=0.00006)
    mean_ten = 2 * (0.1031 + 0.2332 + 0.3178 + 0.3704 + 0.3958) / 10
    assert mean_ten == pytest.approx(0.2841, abs=0.00005) and 2 * mean_ten == pytest.approx(0.5681, abs=0.0001)
    assert 1 / sqrt(pi) == pytest.approx(0.5642, abs=0.00005)
    assert 2 * phi(ppf(levels)).mean() * sqrt(pi) - 1 == pytest.approx(0.007, abs=0.0005)
    # concavity of tau -> phi(z_tau): second derivative -1 / phi(z_tau)
    for tau in (0.1, 0.5, 0.8):
        h = 1e-4
        second = (phi(ppf(tau + h)) - 2 * phi(ppf(tau)) + phi(ppf(tau - h))) / h**2
        assert second == pytest.approx(-1 / phi(ppf(tau)), rel=1e-3)


# ---------------------------------------------------------------------------------------------
# Result 2: the heteroscedastic Gaussian likelihood
# ---------------------------------------------------------------------------------------------

def nll(mu, s, y):
    return s + 0.5 * (y - mu) ** 2 * np.exp(-2 * s)


def test_gaussian_nll_gradient_and_hessian():
    mu, s, y, h = 0.3, -0.4, 1.1, 1e-5
    sig2 = exp(2 * s)
    assert (nll(mu + h, s, y) - nll(mu - h, s, y)) / (2 * h) == pytest.approx(-(y - mu) / sig2, rel=1e-6)
    assert (nll(mu, s + h, y) - nll(mu, s - h, y)) / (2 * h) == pytest.approx(1 - (y - mu) ** 2 / sig2, rel=1e-6)
    h = 1e-4
    d_mm = (nll(mu + h, s, y) - 2 * nll(mu, s, y) + nll(mu - h, s, y)) / h**2
    d_ss = (nll(mu, s + h, y) - 2 * nll(mu, s, y) + nll(mu, s - h, y)) / h**2
    d_ms = (nll(mu + h, s + h, y) - nll(mu + h, s - h, y) - nll(mu - h, s + h, y) + nll(mu - h, s - h, y)) / (4 * h**2)
    assert d_mm * d_ss - d_ms**2 == pytest.approx(-2 * (y - mu) ** 2 / sig2**2, rel=1e-4)
    assert d_mm * d_ss - d_ms**2 < 0, "not convex in (mu, log sigma)"


def test_variance_absorbs_misfit():
    v, bias = 0.3**2, 0.2
    expected = lambda s: s + 0.5 * (v + bias**2) * exp(-2 * s)
    best = optimize.minimize_scalar(expected, bounds=(-5, 3), method="bounded", options=dict(xatol=1e-10)).x
    assert exp(2 * best) == pytest.approx(v + bias**2, rel=1e-5)
    assert expected(best) == pytest.approx(0.5 * log(v + bias**2) + 0.5, abs=1e-9)
    # with a skewed, non-Gaussian target: the fitted sigma^2 is still E[(Y - mu)^2] and z^2 averages to one
    y = np.random.default_rng(8).gamma(2.0, 0.5, 200_000)
    mu_wrong = y.mean() + 0.4
    s_hat = optimize.minimize_scalar(lambda s: float(np.mean(nll(mu_wrong, s, y))), bounds=(-5, 3), method="bounded", options=dict(xatol=1e-10)).x
    assert exp(2 * s_hat) == pytest.approx(y.var() + 0.4**2, rel=1e-4)
    assert np.mean((y - mu_wrong) ** 2) / exp(2 * s_hat) == pytest.approx(1.0, abs=1e-4)
    # penalty for a bias of one noise standard deviation
    assert 0.5 * log(2) == pytest.approx(0.347, abs=0.0005)
    assert (0.5 * log(2 * v) + 0.5) - (0.5 * log(v) + 0.5) == pytest.approx(0.5 * log(2))


def test_problem_p3_numbers():
    noise, bias = 0.25, 0.25
    sigma = sqrt(noise**2 + bias**2)
    half = 1.645 * sigma
    assert sigma == pytest.approx(0.354, abs=0.0005) and half == pytest.approx(0.582, abs=0.0005)
    z_up, z_lo = (half - bias) / noise, (-half - bias) / noise
    assert (z_up, z_lo) == pytest.approx((1.326, -3.326), abs=0.001)
    above, below = stats.norm.sf(z_up), Phi(z_lo)
    assert above == pytest.approx(0.092, abs=0.0005) and below == pytest.approx(0.0004, abs=0.00005)
    assert 1 - above - below == pytest.approx(0.907, abs=0.0005)
    claimed, noise_of_mean = sigma / 10, noise / 10
    actual = sqrt(bias**2 + noise_of_mean**2)
    assert (claimed, noise_of_mean, actual) == pytest.approx((0.035, 0.025, 0.251), abs=0.0005)
    assert actual / claimed == pytest.approx(7.1, abs=0.05)


def test_fisher_information_and_natural_gradient():
    sigma = 0.7
    moment = lambda f: integrate.quad(lambda z: f(z) * phi(z), -12, 12)[0]
    assert moment(lambda z: (z / sigma) ** 2) == pytest.approx(1 / sigma**2)
    assert moment(lambda z: (1 - z**2) ** 2) == pytest.approx(2.0)
    assert moment(lambda z: -(z / sigma) * (1 - z**2)) == pytest.approx(0.0, abs=1e-10)
    y, mu = 1.3, 0.4
    z = (y - mu) / sigma
    natural = np.linalg.solve(np.diag([1 / sigma**2, 2.0]), np.array([-(y - mu) / sigma**2, 1 - z**2]))
    assert natural == pytest.approx([-(y - mu), 0.5 * (1 - z**2)])
    # the natural step does not depend on the unit; the ordinary one does
    for c in (1.0, 10.0):
        step_nat = 0.1 * c * (y - mu) / c                     # in the original unit
        step_ord = 0.1 * c * (y - mu) / (c * sigma) ** 2 / c
        assert step_nat == pytest.approx(0.1 * (y - mu))
        assert step_ord == pytest.approx(0.1 * (y - mu) / sigma**2 / c**2)


def test_problem_p4_numbers():
    eta = 0.1
    f_large, f_small = 1 - eta / 19.4, 1 - eta / 0.194
    assert f_large == pytest.approx(0.9948, abs=0.00005) and f_large**80 == pytest.approx(0.66, abs=0.005)
    assert eta / 0.194 == pytest.approx(0.515, abs=0.0005) and f_small == pytest.approx(0.485, abs=0.0005)
    assert 0.9**80 == pytest.approx(2.2e-4, rel=0.01)
    assert eta / 2 == 0.05
    # iterate: converges just above the threshold variance, diverges just below
    for var, diverges in ((0.051, False), (0.049, True)):
        r = 1.0
        for _ in range(3000):
            r *= 1 - eta / var
        assert (abs(r) > 1) == diverges
    assert 1 - f_large**80 == pytest.approx(1 / 3, abs=0.01), "a third of the way"


def test_mixture_gradient_and_variance():
    w, mu, sd, y = np.array([0.5, 0.3, 0.2]), np.array([-1.0, 0.5, 2.0]), np.array([0.4, 0.7, 0.3]), 0.8
    loss = lambda m: -log(np.sum(w * stats.norm.pdf(y, m, sd)))
    gamma = w * stats.norm.pdf(y, mu, sd)
    gamma /= gamma.sum()
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1e-6
        assert (loss(mu + e) - loss(mu - e)) / 2e-6 == pytest.approx(-gamma[k] * (y - mu[k]) / sd[k] ** 2, rel=1e-5)
    mean = np.sum(w * mu)
    total = integrate.quad(lambda t: (t - mean) ** 2 * np.sum(w * stats.norm.pdf(t, mu, sd)), -10, 10, limit=200)[0]
    assert total == pytest.approx(np.sum(w * sd**2) + np.sum(w * (mu - mean) ** 2), abs=1e-7)
    # the likelihood of a mixture is unbounded: one component collapsing on one of two data points
    data = np.array([0.0, 1.0])
    ll = lambda s: np.sum(np.log(0.5 * stats.norm.pdf(data, 0.0, s) + 0.5 * stats.norm.pdf(data, 0.5, 1.0)))
    assert ll(1e-6) > ll(1e-3) > ll(1.0)


# ---------------------------------------------------------------------------------------------
# Result 3: a block that was not in the training set
# ---------------------------------------------------------------------------------------------

Z90 = 1.645
cov_avg = lambda lam: 2 * Phi(Z90 / sqrt(1 + lam)) - 1
cov_block = lambda b: Phi(Z90 - b) - Phi(-Z90 - b)              # b in units of sigma_eps


def test_coverage_in_a_new_block():
    assert cov_avg(0.0) == pytest.approx(0.90, abs=0.0005)
    assert [cov_avg(lam) for lam in (0.5, 1.0, 3.0)] == pytest.approx([0.821, 0.755, 0.589], abs=0.0006)
    assert Z90 / sqrt(2) == pytest.approx(1.163, abs=0.0005)
    assert cov_block(2.0) == pytest.approx(0.361, abs=0.0005)
    assert (Z90 - 2, -Z90 - 2) == pytest.approx((-0.355, -3.645))
    for lam in (0.5, 1.0, 3.0):
        averaged = integrate.quad(lambda t: cov_block(sqrt(lam) * t) * phi(t), -12, 12)[0]
        assert averaged == pytest.approx(cov_avg(lam), abs=1e-8)
    m1 = integrate.quad(lambda t: cov_block(t) * phi(t), -12, 12)[0]
    m2 = integrate.quad(lambda t: cov_block(t) ** 2 * phi(t), -12, 12)[0]
    sd_blocks = sqrt(m2 - m1**2)
    assert sd_blocks == pytest.approx(0.172, abs=0.0005) and sd_blocks / 4 == pytest.approx(0.043, abs=0.0005)
    assert sqrt(m1 * (1 - m1) / 4096) == pytest.approx(0.007, abs=0.0005)


def test_variance_of_a_blocked_coverage_estimate():
    rng = np.random.default_rng(9)
    K, m, reps, lam = 16, 64, 4000, 1.0
    b = rng.normal(0, sqrt(lam), (reps, K, 1))
    eps = rng.standard_normal((reps, K, m))
    est = (np.abs(b + eps) <= Z90).mean(axis=(1, 2))
    c = lambda t: cov_block(t)
    v_between = integrate.quad(lambda t: c(t) ** 2 * phi(t), -12, 12)[0] - cov_avg(lam) ** 2
    e_within = integrate.quad(lambda t: c(t) * (1 - c(t)) * phi(t), -12, 12)[0]
    theory = v_between / K + e_within / (K * m)
    assert est.mean() == pytest.approx(cov_avg(lam), abs=0.004)
    assert est.var() == pytest.approx(theory, rel=0.08)
    assert v_between / K > 10 * e_within / (K * m), "the between-block term dominates"
    # random split in the same model: the block level is known, coverage is nominal
    assert (np.abs(eps) <= Z90).mean() == pytest.approx(0.90, abs=0.002)


def test_problem_p6_numbers():
    lam_of = lambda c: (Z90 / ppf((1 + c) / 2)) ** 2 - 1
    assert ppf(0.923) == pytest.approx(1.426, abs=0.001) and ppf(0.8445) == pytest.approx(1.013, abs=0.001)
    assert lam_of(0.846) == pytest.approx(0.33, abs=0.005) and lam_of(0.689) == pytest.approx(1.64, abs=0.005)
    se = 0.18 / sqrt(16)
    assert se == pytest.approx(0.045) and 0.846 * 0.154 / se**2 == pytest.approx(64, abs=0.5)
    binom = sqrt(0.846 * 0.154 / 4096)
    assert binom == pytest.approx(0.0056, abs=0.00005) and se / binom == pytest.approx(8.0, abs=0.05)


# ---------------------------------------------------------------------------------------------
# Cumulative problems
# ---------------------------------------------------------------------------------------------

def test_cumulative():
    scene, cam = Scene(), Camera()
    L_in, L_out = scene.radiances()
    assert (L_in, L_out) == pytest.approx((62.6155, 154.2887), abs=0.0001)
    assert (cam.response, cam.gain, cam.read_noise) == (1.5e5, 0.5, 4.0)
    # C1
    out = {}
    for name, L, t in (("in", L_in, 3e-3), ("out", L_out, 1.2e-3)):
        signal = cam.response * L * t
        var = cam.gain * signal + cam.read_noise**2
        out[name] = (signal, var, sqrt(var), sqrt(var) / (cam.response * t))
    assert out["in"] == pytest.approx((28_177, 14_104, 118.8, 0.264), rel=2e-3)
    assert out["out"] == pytest.approx((27_772, 13_902, 117.9, 0.655), rel=2e-3)
    assert (cam.response * 3e-3, cam.response * 1.2e-3) == pytest.approx((450, 180))
    u_F = sqrt(out["in"][3] ** 2 + 0.4**2 * out["out"][3] ** 2) / 0.6
    assert u_F == pytest.approx(0.620, abs=0.0005)
    assert (u_F / 0.3) ** 2 == pytest.approx(4.3, abs=0.05) and ceil((u_F / 0.3) ** 2) == 5
    assert out["in"][3] ** 2 == pytest.approx(0.4**2 * out["out"][3] ** 2, rel=0.03), "the two cameras contribute equally"
    # C2
    p_prior, p_meas = 1 / 0.446**2, 1 / 0.338**2
    assert (p_prior, p_meas, p_prior + p_meas) == pytest.approx((5.03, 8.75, 13.78), abs=0.005)
    sd_post = (p_prior + p_meas) ** -0.5
    assert sd_post == pytest.approx(0.269, abs=0.0005) and p_meas / (p_prior + p_meas) == pytest.approx(0.635, abs=0.0005)
    assert 2 * Z90 == pytest.approx(3.29) and (3.29 * 0.269, 3.29 * 0.338) == pytest.approx((0.886, 1.112), abs=0.001)
    # C3
    dF_dd = (scene.F - L_out) / (1 - scene.depth)
    assert dF_dd == pytest.approx(-254.6, abs=0.05)
    dd = 0.0103 * 0.40
    assert dd == pytest.approx(0.00412) and dF_dd * dd == pytest.approx(-1.05, abs=0.005)
    assert abs(dF_dd * dd) / scene.F == pytest.approx(0.70, abs=0.005)
    assert 1.03 / 0.147 == pytest.approx(7.0, abs=0.01)
    # exact: the retrieval with a depth that is too large by dd
    exact = (L_in - (scene.depth + dd) * L_out) / (1 - scene.depth - dd)
    true_edge = (L_in - scene.depth * L_out) / (1 - scene.depth)
    assert exact - true_edge == pytest.approx(dF_dd * dd, rel=0.02)
