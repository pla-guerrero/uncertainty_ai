"""Every number quoted in notes.md, hints.md and solutions/problems_solutions.md of Week 1.14, recomputed.

Nothing here reads results.json or imports the lab: the session data are regenerated from their seed and every
posterior is integrated again, on grids of this file's own.
"""
from math import e, exp, gamma, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

# ---------------------------------------------------------------- the calibration line of Week 1.9
LEVELS, SIGMA, BETA = np.array([60.0, 90.0, 120.0, 150.0]), 30.0, 306.0
X = np.column_stack([np.ones(4), LEVELS])
LAM = np.diag([1 / 50.0**2, 1 / 30.0**2]) + X.T @ X / SIGMA**2
COV = np.linalg.inv(LAM)
RHO = COV[0, 1] / sqrt(COV[0, 0] * COV[1, 1])


def kl_normal(S_q, S_p):
    """KL( N(0, S_q) || N(0, S_p) ) in nats."""
    d = len(S_q)
    return 0.5 * (np.trace(np.linalg.solve(S_p, S_q)) - d + np.linalg.slogdet(S_p)[1] - np.linalg.slogdet(S_q)[1])


def test_worked_example_mean_field_on_the_line():
    assert LAM[0, 0] == pytest.approx(0.004844, abs=5e-7) and LAM[1, 1] == pytest.approx(54.001, abs=5e-4)
    assert np.sqrt(np.diag(COV)) == pytest.approx([35.1, 0.332], abs=0.002) and RHO == pytest.approx(-0.912, abs=0.0005)
    sd_mf = 1 / np.sqrt(np.diag(LAM))
    assert sd_mf[0] == pytest.approx(14.4, abs=0.05) and sd_mf[1] == pytest.approx(0.136, abs=0.0005)
    assert sd_mf / np.sqrt(np.diag(COV)) == pytest.approx(sqrt(1 - RHO**2)) and sqrt(1 - RHO**2) == pytest.approx(0.409, abs=0.0005)
    assert 1 - RHO**2 == pytest.approx(0.1675, abs=0.00005) and sqrt(1 - 0.912**2) == pytest.approx(0.41, abs=0.005)
    assert 1 / sqrt(1 - RHO**2) == pytest.approx(2.4, abs=0.05)
    # radiance near L = 100
    terms = np.array([COV[0, 0], 2 * 100 * COV[0, 1], 100**2 * COV[1, 1]])
    assert terms == pytest.approx([1232, -2130, 1105], abs=1.0)
    u_exact = sqrt(terms.sum()) / BETA
    mf_terms = np.array([1 / LAM[0, 0], 100**2 / LAM[1, 1]])
    assert mf_terms == pytest.approx([206, 185], abs=0.5)
    u_mf = sqrt(mf_terms.sum()) / BETA
    u_marg = sqrt(terms[0] + terms[2]) / BETA
    assert (u_exact, u_mf, u_marg) == pytest.approx((0.047, 0.065, 0.158), abs=0.0005)   # percent of L = 100
    assert u_mf / u_exact == pytest.approx(1.37, abs=0.005)
    # the gap
    gap = 0.5 * log(LAM[0, 0] * LAM[1, 1] / np.linalg.det(LAM))
    assert gap == pytest.approx(-0.5 * log(1 - RHO**2)) and gap == pytest.approx(0.893, abs=0.0005)
    assert gap == pytest.approx(0.89, abs=0.005)


def test_coordinate_ascent_converges_at_rho_squared():
    assert RHO**2 == pytest.approx(0.832, abs=0.0005) and RHO**2 == pytest.approx(0.83, abs=0.005)
    assert log(200) / log(1 / RHO**2) == pytest.approx(28.9, abs=0.05)
    assert log(200) / log(1 / 0.99**2) == pytest.approx(263.6, abs=0.05)      # "264 sweeps"
    mu, sd = np.array([20.0, 306.0]), np.sqrt(np.diag(COV))
    m = mu + 2 * sd
    errors = []
    for _ in range(40):
        m[0] = mu[0] - LAM[0, 1] * (m[1] - mu[1]) / LAM[0, 0]
        m[1] = mu[1] - LAM[1, 0] * (m[0] - mu[0]) / LAM[1, 1]
        errors.append(abs(m[1] - mu[1]) / sd[1])
    assert errors[5] / errors[4] == pytest.approx(RHO**2)
    assert errors[27] > 0.01 > errors[28]                                       # below 1 % after the 29th sweep


def test_two_directions_on_a_product_family():
    """P3(d) and the lab: reverse keeps conditional widths, forward keeps marginal widths, and the two minima are equal."""
    R = np.array([[1.0, RHO], [RHO, 1.0]])
    rev = optimize.minimize(lambda ls: kl_normal(np.diag(np.exp(2 * ls)), R), np.zeros(2), method="BFGS")
    fwd = optimize.minimize(lambda ls: kl_normal(R, np.diag(np.exp(2 * ls))), np.zeros(2), method="BFGS")
    assert np.exp(rev.x) == pytest.approx(sqrt(1 - RHO**2), rel=1e-4) and np.exp(fwd.x) == pytest.approx(1.0, rel=1e-4)
    assert rev.fun == pytest.approx(0.893, abs=0.0005) and fwd.fun == pytest.approx(rev.fun, abs=1e-8)
    # in d dimensions: conditional variance 1/Lambda_ii is the Schur complement and never exceeds the marginal
    rng = np.random.default_rng(3)
    A = rng.standard_normal((5, 5))
    S = A @ A.T + 0.5 * np.eye(5)
    P = np.linalg.inv(S)
    schur = S[0, 0] - S[0, 1:] @ np.linalg.solve(S[1:, 1:], S[1:, 0])
    assert 1 / P[0, 0] == pytest.approx(schur) and np.all(1 / np.diag(P) <= np.diag(S))
    assert kl_normal(np.diag(1 / np.diag(P)), S) == pytest.approx(0.5 * (np.sum(np.log(np.diag(P))) - np.linalg.slogdet(P)[1]))


def test_hierarchy_with_known_tau_and_c1():
    """Notes section 4 and problem C1: mean-field variance of mu is (1 - B) or B times the truth."""
    J, s, tau = 8, 0.20, 0.15
    B = s**2 / (s**2 + tau**2)
    true_var = (s**2 + tau**2) / J
    # centred coordinates (mu, theta_1..theta_J), flat prior on mu
    P = np.zeros((J + 1, J + 1))
    P[0, 0] = J / tau**2
    P[0, 1:] = P[1:, 0] = -1 / tau**2
    P[1:, 1:] = np.eye(J) * (1 / tau**2 + 1 / s**2)
    S = np.linalg.inv(P)
    assert S[0, 0] == pytest.approx(true_var) and 1 / P[0, 0] == pytest.approx(tau**2 / J)
    assert (1 / P[0, 0]) / S[0, 0] == pytest.approx(1 - B)
    # non-centred coordinates (mu, eta_1..eta_J), theta_j = mu + tau eta_j
    Q = np.zeros((J + 1, J + 1))
    Q[0, 0] = J / s**2
    Q[0, 1:] = Q[1:, 0] = tau / s**2
    Q[1:, 1:] = np.eye(J) * (1 + tau**2 / s**2)
    assert np.linalg.inv(Q)[0, 0] == pytest.approx(true_var) and (1 / Q[0, 0]) / true_var == pytest.approx(B)
    # numbers of C1
    assert true_var == pytest.approx(0.0625 / 8) and B == pytest.approx(0.64)
    assert (sqrt(true_var), tau / sqrt(J), s / sqrt(J)) == pytest.approx((0.088, 0.053, 0.071), abs=0.0005)
    assert (sqrt(1 - B), sqrt(B)) == pytest.approx((0.60, 0.80))
    assert 1 / P[1, 1] == pytest.approx((1 - B) * s**2) and (1 - B) * s**2 == pytest.approx(0.0144)
    assert B**2 * true_var == pytest.approx(0.0032) and S[1, 1] == pytest.approx(0.0144 + 0.0032)
    assert sqrt((1 / P[1, 1]) / S[1, 1]) == pytest.approx(0.90, abs=0.005)


# ---------------------------------------------------------------- the eight simulated sessions of the lab
S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])
TAU_SCALE = 0.5
_rng = np.random.default_rng(1310)
Y = 0.15 * _rng.standard_normal(8) + S_J * _rng.standard_normal(8)


def log_lik_tau(tau):
    """log p(y | tau), with mu ~ N(0, 1) and the theta_j integrated out."""
    tau = np.asarray(tau, float)
    v = S_J**2 + tau[..., None] ** 2
    a = np.sum(1 / v, axis=-1)
    quad = np.sum(Y**2 / v, axis=-1) - np.sum(Y / v, axis=-1) ** 2 / (1 + a)
    return -0.5 * (8 * log(2 * pi) + np.sum(np.log(v), axis=-1) + np.log1p(a) + quad)


def ell(phi):
    """log p(y, phi) for phi = log tau, Jacobian included."""
    tau = np.exp(phi)
    return log_lik_tau(tau) + stats.halfnorm.logpdf(tau, scale=TAU_SCALE) + phi


PHI = np.linspace(-30.0, 4.0, 340_001)
_dens = np.exp(ell(PHI))
Z = integrate.trapezoid(_dens, PHI)
LOGZ = log(Z)
POST = _dens / Z                                                   # exact posterior density of phi on the grid
MEAN_PHI = integrate.trapezoid(PHI * POST, PHI)
SD_PHI = sqrt(integrate.trapezoid((PHI - MEAN_PHI) ** 2 * POST, PHI))


def num_d2(f, x, h=1e-4):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h**2


def elbo_normal(m, s):
    q = stats.norm.pdf(PHI, m, s)
    return integrate.trapezoid(q * ell(PHI), PHI) + 0.5 * log(2 * pi * e * s**2)


@pytest.fixture(scope="module")
def sessions():
    tau = np.exp(PHI)
    cdf = integrate.cumulative_trapezoid(POST, PHI, initial=0.0)
    mean = integrate.trapezoid(tau * POST, PHI)
    out = dict(mean=mean, sd=sqrt(integrate.trapezoid((tau - mean) ** 2 * POST, PHI)), q95=exp(np.interp(0.95, cdf, PHI)))
    # Laplace in tau
    f_tau = lambda t: -(log_lik_tau(t) + stats.halfnorm.logpdf(t, scale=TAU_SCALE))
    t_hat = optimize.minimize_scalar(f_tau, bounds=(0.01, 1.0), method="bounded", options=dict(xatol=1e-12)).x
    sd_t = num_d2(f_tau, t_hat) ** -0.5
    out["lap_tau"] = dict(mode=t_hat, sd=sd_t, below=stats.norm.cdf(0, t_hat, sd_t), q95=t_hat + 1.6449 * sd_t,
                          ratio=exp(-f_tau(t_hat) + 0.5 * log(2 * pi) + log(sd_t) - LOGZ))
    # Laplace in log tau
    p_hat = optimize.minimize_scalar(lambda p: -ell(p), bounds=(-5.0, 1.0), method="bounded", options=dict(xatol=1e-12)).x
    sd_p = num_d2(lambda p: -ell(p), p_hat) ** -0.5
    out["lap_log"] = dict(m=p_hat, s=sd_p, mode=exp(p_hat), q95=exp(p_hat + 1.6449 * sd_p),
                          ratio=exp(ell(p_hat) + 0.5 * log(2 * pi) + log(sd_p) - LOGZ))
    # variational normal in log tau
    vi = optimize.minimize(lambda x: -elbo_normal(x[0], exp(x[1])), [log(0.2), log(0.5)], method="Nelder-Mead",
                           options=dict(xatol=1e-9, fatol=1e-13))
    out["vi"] = dict(m=vi.x[0], s=exp(vi.x[1]), gap=LOGZ + vi.fun, q95=exp(vi.x[0] + 1.6449 * exp(vi.x[1])))
    return out


def test_marginal_likelihood_formula_against_the_multivariate_normal():
    for tau in (0.0, 0.05, 0.22, 0.9):
        cov = np.diag(S_J**2 + tau**2) + np.ones((8, 8))
        assert float(log_lik_tau(tau)) == pytest.approx(stats.multivariate_normal(np.zeros(8), cov).logpdf(Y), abs=1e-9)
    z_quad = integrate.quad(lambda t: exp(float(log_lik_tau(t)) + stats.halfnorm.logpdf(t, scale=TAU_SCALE)), 0, 5, epsabs=1e-13, limit=400)[0]
    assert log(z_quad) == pytest.approx(LOGZ, abs=1e-6)


def test_worked_example_exact_and_laplace(sessions):
    s = sessions
    assert (s["mean"], s["sd"], s["q95"]) == pytest.approx((0.221, 0.112, 0.425), abs=0.0005)
    lt = s["lap_tau"]
    assert (lt["mode"], lt["sd"], lt["q95"]) == pytest.approx((0.182, 0.085, 0.322), abs=0.0005)
    assert lt["below"] == pytest.approx(0.016, abs=0.0005) and lt["ratio"] == pytest.approx(0.89, abs=0.005)
    ll = s["lap_log"]
    assert (ll["mode"], ll["s"], ll["q95"]) == pytest.approx((0.221, 0.426, 0.447), abs=0.0005)
    assert ll["ratio"] == pytest.approx(0.90, abs=0.005)
    assert ll["mode"] > lt["mode"] + 0.03, "the mode moves with the coordinates"


def test_worked_example_variational_normal_and_three_widths(sessions):
    vi, ll = sessions["vi"], sessions["lap_log"]
    assert (vi["m"], vi["s"]) == pytest.approx((-1.598, 0.485), abs=0.0005)
    assert vi["gap"] == pytest.approx(0.040, abs=0.0005) and vi["q95"] == pytest.approx(0.449, abs=0.0005)
    assert (MEAN_PHI, SD_PHI) == pytest.approx((-1.668, 0.648), abs=0.0005)
    assert exp(MEAN_PHI + 1.6449 * SD_PHI) == pytest.approx(0.548, abs=0.0005)
    assert (ll["s"], vi["s"], SD_PHI) == pytest.approx((0.43, 0.49, 0.65), abs=0.005)     # notes, section 3
    # Result 2: the normal closest in KL(p || q) has the mean and variance of p
    cross = lambda x: -integrate.trapezoid(POST * stats.norm.logpdf(PHI, x[0], exp(x[1])), PHI)
    fwd = optimize.minimize(cross, [-1.5, log(0.5)], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12))
    assert (fwd.x[0], exp(fwd.x[1])) == pytest.approx((MEAN_PHI, SD_PHI), abs=1e-4)


def test_stationarity_of_the_variational_normal(sessions):
    """Notes section 5: E_q[l'] = 0 and 1/s^2 = -E_q[l''] at the optimum; Laplace takes -l'' at the mode instead."""
    m, s = sessions["vi"]["m"], sessions["vi"]["s"]
    q = stats.norm.pdf(PHI, m, s)
    d1 = np.gradient(ell(PHI), PHI)
    d2 = np.gradient(d1, PHI)
    assert integrate.trapezoid(q * d1, PHI) == pytest.approx(0.0, abs=2e-4)
    assert -integrate.trapezoid(q * d2, PHI) == pytest.approx(1 / s**2, rel=2e-4)
    eps = (PHI - m) / s                                                           # Stein's lemma
    assert integrate.trapezoid(q * eps * d1, PHI) == pytest.approx(s * integrate.trapezoid(q * d2, PHI), rel=1e-4)


def test_three_forms_agree(sessions):
    m, s = sessions["vi"]["m"], sessions["vi"]["s"]
    q, log_q = stats.norm.pdf(PHI, m, s), stats.norm.logpdf(PHI, m, s)
    E = lambda f: integrate.trapezoid(q * f, PHI)
    log_prior = stats.halfnorm.logpdf(np.exp(PHI), scale=TAU_SCALE) + PHI
    log_lik = log_lik_tau(np.exp(PHI))
    a = LOGZ - E(log_q - np.log(np.maximum(POST, 1e-300)))
    b = E(log_lik) - E(log_q - log_prior)
    c = E(log_lik + log_prior) - E(log_q)
    assert a == pytest.approx(b, abs=1e-7) and b == pytest.approx(c, abs=1e-9) and c < LOGZ
    assert LOGZ - c == pytest.approx(sessions["vi"]["gap"], abs=1e-7)


def test_flexible_family_narrows_the_gap(sessions):
    eps = np.linspace(-9.0, 9.0, 36_001)
    w = stats.norm.pdf(eps)

    def neg_elbo(p):
        m, s, a, b = p[0], exp(p[1]), p[2], exp(p[3])
        u = (np.arcsinh(eps) + a) / b
        log_det = log(s) + np.log(np.cosh(u)) - log(b) - 0.5 * np.log1p(eps**2)
        return -(integrate.trapezoid(w * (ell(m + s * np.sinh(u)) + log_det), eps) + 0.5 * log(2 * pi * e))

    start = [sessions["vi"]["m"], log(sessions["vi"]["s"]), 0.0, 0.0]
    assert LOGZ + neg_elbo(start) == pytest.approx(0.040, abs=0.0005), "a = 0, b = 1 is the normal family"
    fit = optimize.minimize(neg_elbo, start, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=20_000))
    assert LOGZ + fit.fun == pytest.approx(0.012, abs=0.0005)


def test_gradient_estimators_at_the_start_of_the_lab():
    """Notes section 5: the reparametrisation estimate of dL/dm has 18 times less variance at m = log 0.5, s = 0.5."""
    m0, s0 = log(0.5), 0.5
    q = stats.norm.pdf(PHI, m0, s0)
    E = lambda f: integrate.trapezoid(q * f, PHI)
    g_rep = np.gradient(ell(PHI), PHI)
    g_score = (ell(PHI) - stats.norm.logpdf(PHI, m0, s0)) * (PHI - m0) / s0**2
    assert E(g_rep) == pytest.approx(E(g_score), rel=1e-3), "both are unbiased for the same derivative"
    var = lambda g: E(g**2) - E(g) ** 2
    assert var(g_score) / var(g_rep) == pytest.approx(18, abs=0.5)


# ---------------------------------------------------------------- all ten unknowns
def exact_full():
    """Exact sd of mu (and of log tau) by integrating the conditional moments over the posterior of tau."""
    tau = np.exp(PHI)
    v = S_J**2 + tau[:, None] ** 2
    var_mu = 1 / (1 + np.sum(1 / v, axis=1))
    mean_mu = var_mu * np.sum(Y / v, axis=1)
    avg = lambda f: integrate.trapezoid(f * POST, PHI)
    mean_tau = avg(tau)
    B = S_J**2 / v
    mean_th, var_th = (1 - B) * Y + B * mean_mu[:, None], (1 - B) * S_J**2 + B**2 * var_mu[:, None]
    avg0 = lambda f: integrate.trapezoid(f * POST[:, None], PHI, axis=0)
    return dict(sd_mu=sqrt(avg(var_mu) + avg(mean_mu**2) - avg(mean_mu) ** 2), sd_tau=sqrt(avg((tau - mean_tau) ** 2)), mean_tau=mean_tau,
                sd_theta=np.sqrt(avg0(var_th) + avg0(mean_th**2) - avg0(mean_th) ** 2))


def mean_field_elbo(p):
    """ELBO of a product of normals on (mu, log tau, theta_1..8), in closed form. p = means (10), log sds (10)."""
    mean, var = p[:10], np.exp(2 * p[10:])
    a, m, t = mean[0], mean[1], mean[2:]
    e_mu = -0.5 * log(2 * pi) - 0.5 * (a**2 + var[0])
    e_tau = log(2 / (TAU_SCALE * sqrt(2 * pi))) - exp(2 * m + 2 * var[1]) / (2 * TAU_SCALE**2) + m
    e_theta = np.sum(-0.5 * log(2 * pi) - m - 0.5 * exp(-2 * m + 2 * var[1]) * ((t - a) ** 2 + var[2:] + var[0]))
    e_y = np.sum(-0.5 * np.log(2 * pi * S_J**2) - ((Y - t) ** 2 + var[2:]) / (2 * S_J**2))
    return e_mu + e_tau + e_theta + e_y + 5 * log(2 * pi * e) + np.sum(p[10:])


def neg_log_joint(x, centred):
    mu, phi, z = x[0], x[1], x[2:]
    tau = exp(phi)
    lp = stats.norm.logpdf(mu) + stats.halfnorm.logpdf(tau, scale=TAU_SCALE) + phi
    if centred:
        lp += np.sum(stats.norm.logpdf(z, mu, tau)) + np.sum(stats.norm.logpdf(Y, z, S_J))
    else:
        lp += np.sum(stats.norm.logpdf(z)) + np.sum(stats.norm.logpdf(Y, mu + tau * z, S_J))
    return -float(lp)


def test_mean_field_elbo_formula_against_monte_carlo():
    rng = np.random.default_rng(5)
    p = np.r_[0.02, -1.4, 0.6 * Y, np.log(np.r_[0.08, 0.25, np.full(8, 0.1)])]
    draws = p[:10] + np.exp(p[10:]) * rng.standard_normal((40_000, 10))
    log_q = np.sum(stats.norm.logpdf(draws, p[:10], np.exp(p[10:])), axis=1)
    values = np.array([-neg_log_joint(x, centred=True) for x in draws]) - log_q
    assert mean_field_elbo(p) == pytest.approx(values.mean(), abs=5 * values.std() / sqrt(len(values)))


def test_worked_example_all_ten_unknowns():
    ex = exact_full()
    assert ex["sd_mu"] == pytest.approx(0.107, abs=0.0005) and SD_PHI == pytest.approx(0.65, abs=0.005)
    # the optimum of the mean-field family, without sampling noise
    best = min((optimize.minimize(lambda p: -mean_field_elbo(p), np.r_[0.0, log(t0), c * Y, np.full(10, log(0.1))], method="BFGS",
                                  options=dict(gtol=1e-7)) for t0, c in ((0.2, 0.5), (0.05, 0.0))), key=lambda r: r.fun)
    m, s = best.x[1], exp(best.x[11])
    sd_tau = exp(m + s**2 / 2) * sqrt(np.expm1(s**2))
    assert sd_tau / ex["sd_tau"] == pytest.approx(0.60, abs=0.005)
    assert exp(best.x[10]) / ex["sd_mu"] == pytest.approx(0.77, abs=0.005)
    assert LOGZ + best.fun == pytest.approx(0.85, abs=0.005)
    # the lab's answers and tests/test_lab.py compare the stochastic fit with these values of the optimum
    assert (sd_tau / ex["sd_tau"], exp(best.x[10]) / ex["sd_mu"]) == pytest.approx((0.597, 0.768), abs=0.001)
    assert np.exp(best.x[12:]) / ex["sd_theta"] == pytest.approx([0.941, 1.026, 0.863, 0.942, 0.942, 0.992, 0.979, 0.969], abs=0.001)
    assert exp(m + s**2 / 2) / ex["mean_tau"] == pytest.approx(1.16, abs=0.005)
    # Laplace on the joint density, non-centred coordinates
    f = lambda x: neg_log_joint(x, centred=False)
    mode = optimize.minimize(f, np.r_[0.0, log(0.2), np.zeros(8)], method="BFGS", options=dict(gtol=1e-8)).x
    h, I = 1e-4, np.eye(10)
    H = np.array([[(f(mode + h * I[i] + h * I[j]) - f(mode + h * I[i] - h * I[j]) - f(mode - h * I[i] + h * I[j]) + f(mode - h * I[i] - h * I[j]))
                   / (4 * h * h) for j in range(10)] for i in range(10)])
    cov = np.linalg.inv(H)
    assert exp(mode[1]) == pytest.approx(0.68, abs=0.005)
    assert (sqrt(cov[1, 1]), sqrt(cov[0, 0])) == pytest.approx((0.44, 0.24), abs=0.005)
    ratio = exp(-f(mode) + 5 * log(2 * pi) - 0.5 * np.linalg.slogdet(H)[1] - LOGZ)
    assert 1 / ratio == pytest.approx(40, abs=1.5), "an evidence forty times too small"
    # centred coordinates: no mode; the density grows like tau^-7 on the line theta_j = mu
    y_bar = np.sum(Y / S_J**2) / np.sum(1 / S_J**2)
    line = [-neg_log_joint(np.r_[y_bar, log(t), np.full(8, y_bar)], centred=True) for t in (1e-2, 1e-3, 1e-4)]
    assert np.diff(line) == pytest.approx(7 * log(10), abs=0.01) and 7 * log(10) == pytest.approx(16.1, abs=0.05)


# ---------------------------------------------------------------- problems
def test_p1_elbo_on_a_conjugate_model():
    y, m, s2 = 2.0, 0.5, 0.5
    log_py = stats.norm.logpdf(y, 0, sqrt(2))
    assert log_py == pytest.approx(-0.5 * log(4 * pi) - 1) and log_py == pytest.approx(-2.2655, abs=5e-5)
    assert -0.5 * log(4 * pi) == pytest.approx(-1.2655, abs=5e-5) and 0.5 * log(2 * pi) == pytest.approx(0.9189, abs=5e-5)
    e_lik = -0.5 * log(2 * pi) - 0.5 * ((y - m) ** 2 + s2)
    kl_prior = 0.5 * (m**2 + s2 - 1 - log(s2))
    elbo = e_lik - kl_prior
    assert (e_lik, kl_prior, elbo) == pytest.approx((-2.2939, 0.2216, -2.5155), abs=5e-5)
    assert log_py - elbo == pytest.approx(0.25) and (0.5 - 1) ** 2 / (2 * 0.5) == 0.25
    # the three pieces by quadrature
    grid = np.linspace(-8, 9, 170_001)
    q = stats.norm.pdf(grid, m, sqrt(s2))
    E = lambda f: integrate.trapezoid(q * f, grid)
    joint = stats.norm.logpdf(grid) + stats.norm.logpdf(y, grid, 1)
    entropy = -E(stats.norm.logpdf(grid, m, sqrt(s2)))
    assert E(joint) == pytest.approx(-3.5879, abs=5e-5) and entropy == pytest.approx(1.0724, abs=5e-5)
    assert E(joint) + entropy == pytest.approx(elbo, abs=1e-7)
    assert E(np.log(q) - stats.norm.logpdf(grid, 1.0, sqrt(0.5))) == pytest.approx(0.25, abs=1e-7)
    # (e) the best s^2 is 1/2 for any m; q = prior
    for mm in (-1.0, 0.5, 3.0):
        best = optimize.minimize_scalar(lambda v: -(-0.5 * log(2 * pi) - 0.5 * ((y - mm) ** 2 + v) - 0.5 * (mm**2 + v - 1 - log(v))),
                                        bounds=(0.01, 5), method="bounded", options=dict(xatol=1e-10)).x
        assert best == pytest.approx(0.5, abs=1e-6)
    elbo_prior = -0.5 * log(2 * pi) - 0.5 * (y**2 + 1)
    assert elbo_prior == pytest.approx(-3.4189, abs=5e-5) and log_py - elbo_prior == pytest.approx(1.15, abs=0.005)


def gamma_laplace(a, b, power):
    """Laplace approximation of Gamma(a, rate b) in the coordinate psi = x^power (power 0 means log x).

    Returns (mode of x, sd in psi, 95 % quantile of x, Laplace evidence / true normalising constant)."""
    if power == 0:
        x_of, log_jac = np.exp, lambda psi: psi
    else:
        x_of, log_jac = (lambda psi: psi ** (1 / power)), (lambda psi: log(1 / power) + (1 / power - 1) * np.log(psi))
    f = lambda psi: -((a - 1) * np.log(x_of(psi)) - b * x_of(psi) + log_jac(psi))
    lo, hi = (-5, 5) if power == 0 else (1e-3, 100)
    psi_hat = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-12)).x
    sd = num_d2(f, psi_hat, 1e-4) ** -0.5
    ratio = exp(-f(psi_hat)) * sqrt(2 * pi) * sd / (gamma(a) / b**a)
    return float(x_of(psi_hat)), sd, float(x_of(psi_hat + 1.6449 * sd)), ratio


def test_p2_stirling_and_p4_coordinates():
    a, b = 4.0, 2.0
    assert stats.gamma(a, scale=1 / b).stats("mv") == pytest.approx((2.0, 1.0))
    q_true = stats.gamma.ppf(0.95, a, scale=1 / b)
    assert q_true == pytest.approx(3.88, abs=0.005)
    # in x: Stirling
    mode, sd, q95, ratio = gamma_laplace(a, b, 1)
    stirling = sqrt(2 * pi * (a - 1)) * ((a - 1) / e) ** (a - 1)
    assert ratio == pytest.approx(stirling / gamma(a), rel=1e-6) and ratio == pytest.approx(0.973, abs=0.0005)
    assert (sqrt(6 * pi), (3 / e) ** 3) == pytest.approx((4.342, 1.344), abs=0.0005)
    assert (mode, sd) == pytest.approx((1.5, sqrt(3) / 2), abs=1e-5) and sd == pytest.approx(0.866, abs=0.0005)
    assert stats.norm.cdf(-1.5 / sd) == pytest.approx(0.042, abs=0.0005) and 1.5 / sd == pytest.approx(1.732, abs=0.0005)
    assert q95 == pytest.approx(2.92, abs=0.005) and q95 / q_true == pytest.approx(0.75, abs=0.005)
    # in log x
    mode, sd, q95, ratio = gamma_laplace(a, b, 0)
    assert (mode, sd) == pytest.approx((2.0, 0.5), abs=1e-5)
    assert q95 == pytest.approx(4.55, abs=0.005) and q95 / q_true == pytest.approx(1.17, abs=0.005)
    assert ratio == pytest.approx(a**a * exp(-a) * sqrt(2 * pi / a) / gamma(a), rel=1e-6) and ratio == pytest.approx(0.979, abs=0.0005)
    assert (exp(-4), sqrt(2 * pi / 4)) == pytest.approx((0.01832, 1.2533), abs=5e-5)
    # cube root
    mode, sd, q95, ratio = gamma_laplace(a, b, 1 / 3)
    assert q95 == pytest.approx(3.90, abs=0.005) and ratio == pytest.approx(1.008, abs=0.0005)
    # the error of the Laplace evidence falls like 1/n (here n ~ a - 1)
    errs = [1 - gamma_laplace(k + 1.0, b, 1)[3] for k in (10, 20, 40)]
    assert errs[0] / errs[1] == pytest.approx(2, rel=0.02) and errs[1] / errs[2] == pytest.approx(2, rel=0.02)


def test_p5_gradient_estimators():
    a, c0, theta0 = 4.0, 3.0, 0.7
    eps = np.linspace(-10, 10, 200_001)
    w = stats.norm.pdf(eps)
    E = lambda f: integrate.trapezoid(w * f, eps)
    ell_q = lambda th: c0 - 0.5 * a * (th - theta0) ** 2
    m, s = 0.2, 0.8                                                               # a general point
    rep = -a * (m + s * eps - theta0)
    assert E(rep) == pytest.approx(-a * (m - theta0)) and E(rep**2) - E(rep) ** 2 == pytest.approx(a**2 * s**2)
    assert E(rep * s * eps) + 1 == pytest.approx(-a * s**2 + 1)
    m, s = theta0, a**-0.5                                                        # the optimum
    th = m + s * eps
    log_z = c0 + 0.5 * log(2 * pi / a)
    score = (ell_q(th) - stats.norm.logpdf(th, m, s)) * (th - m) / s**2
    assert np.allclose(ell_q(th) - stats.norm.logpdf(th, m, s), log_z)
    assert log_z == pytest.approx(3.226, abs=0.0005) and log_z**2 == pytest.approx(10.41, abs=0.005)
    assert E(score) == pytest.approx(0, abs=1e-9) and E(score**2) == pytest.approx(a * log_z**2)
    assert a * log_z**2 == pytest.approx(41.6, abs=0.05) and a**2 * s**2 == pytest.approx(4.0)
    assert 4 * 13.226**2 == pytest.approx(700, abs=0.5)
    baseline = (ell_q(th) - stats.norm.logpdf(th, m, s) - log_z) * (th - m) / s**2
    assert E(baseline**2) == pytest.approx(0, abs=1e-12)


def test_p6_hessian_gauss_newton_fisher():
    y, sig, m0, s0 = 0.40, 0.02, 1.1, 0.05
    f = lambda th: (y - np.exp(-th)) ** 2 / (2 * sig**2) + (th - m0) ** 2 / (2 * s0**2)
    th = optimize.minimize_scalar(f, bounds=(0.8, 1.3), method="bounded", options=dict(xatol=1e-12)).x
    assert th == pytest.approx(1.0149, abs=5e-5)
    fm = exp(-th)
    gn, res, prior = fm**2 / sig**2, -(y - fm) * fm / sig**2, 1 / s0**2
    assert (fm, y - fm) == pytest.approx((0.3624, 0.0376), abs=5e-5) and fm**2 == pytest.approx(0.1314, abs=5e-5)
    assert (gn, res, prior) == pytest.approx((328.4, -34.0, 400.0), abs=0.05)
    assert num_d2(f, th, 1e-4) == pytest.approx(gn + res + prior, rel=1e-5) and gn + res + prior == pytest.approx(694.4, abs=0.05)
    assert gn + prior == pytest.approx(728.4, abs=0.05)
    sd_full, sd_gn = (gn + res + prior) ** -0.5, (gn + prior) ** -0.5
    assert (sd_full, sd_gn) == pytest.approx((0.0379, 0.0371), abs=5e-5) and 1 - sd_gn / sd_full == pytest.approx(0.024, abs=0.0005)
    grid = np.linspace(0.7, 1.4, 70_001)
    post = np.exp(-(f(grid) - f(th)))
    post /= integrate.trapezoid(post, grid)
    mean = integrate.trapezoid(grid * post, grid)
    assert sqrt(integrate.trapezoid((grid - mean) ** 2 * post, grid)) == pytest.approx(0.0380, abs=5e-5)
    # Fisher information = Gauss-Newton term: average the likelihood's second derivative over y ~ N(f, sigma^2)
    ys = fm + sig * np.linspace(-8, 8, 16_001)
    wy = stats.norm.pdf(ys, fm, sig)
    assert integrate.trapezoid(wy * fm * (2 * fm - ys) / sig**2, ys) == pytest.approx(gn, rel=1e-6)
    assert 2 * fm == pytest.approx(0.725, abs=0.0005)
    nll = lambda t, yy: (yy - np.exp(-t)) ** 2 / (2 * sig**2)
    assert num_d2(lambda t: nll(t, 0.80), th, 1e-4) < 0 < num_d2(lambda t: nll(t, 0.70), th, 1e-4)


def test_c2_elbo_as_evidence():
    s, tau, ybar = 1.0, sqrt(3.0), 2.0
    bf = stats.norm.pdf(ybar, 0, sqrt(s**2 + tau**2)) / stats.norm.pdf(ybar, 0, s)
    assert bf == pytest.approx(2.24, abs=0.005)
    gap = -log(0.41) + 0.41**2 / 2 - 0.5
    assert gap == pytest.approx(kl_normal(np.array([[0.41**2]]), np.array([[1.0]]))) and gap == pytest.approx(0.476, abs=0.0005)
    assert exp(-gap) == pytest.approx(0.62, abs=0.005) and 2.24 * exp(-gap) == pytest.approx(1.39, abs=0.005)


def test_c3_fld_with_correlated_radiances():
    d, L_in, L_out, rho = 0.40, 62.6155, 154.2887, 0.95
    assert (L_in - d * L_out) / (1 - d) == pytest.approx(1.5, abs=1e-3)
    c = np.array([1 / (1 - d), -d / (1 - d)])
    u = 0.005 * np.array([L_in, L_out])
    assert c == pytest.approx([1.667, -0.667], abs=0.0005) and u == pytest.approx([0.313, 0.771], abs=0.0005)
    contrib = c * u
    assert contrib == pytest.approx([0.522, -0.514], abs=0.0005) and contrib**2 == pytest.approx([0.2723, 0.2645], abs=5e-5)
    S = np.outer(u, u) * np.array([[1, rho], [rho, 1]])
    full = sqrt(c @ S @ c)
    indep = sqrt(c @ np.diag(np.diag(S)) @ c)
    mf = sqrt(c @ np.diag(1 / np.diag(np.linalg.inv(S))) @ c)
    assert c @ S @ c == pytest.approx(0.0269, abs=5e-5) and np.sum(contrib**2) == pytest.approx(0.5368, abs=5e-5)
    assert (full, indep, mf) == pytest.approx((0.164, 0.733, 0.229), abs=0.0005)
    assert 1 - rho**2 == pytest.approx(0.0975) and sqrt(1 - rho**2) == pytest.approx(0.312, abs=0.0005)
    assert 1 / sqrt(1 - rho**2) == pytest.approx(3.2, abs=0.005) and mf / full == pytest.approx(1.40, abs=0.005)
    assert full < mf < indep
