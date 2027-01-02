"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.12, recomputed."""
from math import e, exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

N = stats.norm

# camera and scene of the course (uqcourse.simulator defaults), written out so that the test is self-contained
RESP, K, READ, DARK, FULL = 1.5e5, 0.5, 4.0, 100.0, 65535.0
L_IN, L_OUT, D = 62.6155, 154.2887, 0.40
L_SAT, SIGMA_B = 2.25, 0.15
T_SAT = (FULL - DARK) / (RESP * L_OUT)


def pinball(f, a, tau):
    return tau * np.clip(f - a, 0, None) + (1 - tau) * np.clip(a - f, 0, None)


# ---------------------------------------------------------------- notes, section 3 and P1, P2(a)
def test_pinball_minimiser_is_the_quantile_by_brute_force():
    post = stats.gamma(2.0, scale=0.7)                      # any skewed posterior
    f = post.ppf((np.arange(200_000) + 0.5) / 200_000)
    for tau in (0.1, 0.5, 0.8):
        res = optimize.minimize_scalar(lambda a: pinball(f, a, tau).mean(), bounds=(0, 10), method="bounded",
                                       options=dict(xatol=1e-7))
        assert res.x == pytest.approx(post.ppf(tau), abs=2e-3)
        # L'(a) = P(a) - tau, by finite differences
        a0, h = 1.3, 1e-3
        slope = (pinball(f, a0 + h, tau).mean() - pinball(f, a0 - h, tau).mean()) / (2 * h)
        assert slope == pytest.approx(post.cdf(a0) - tau, abs=2e-3)
    res = optimize.minimize_scalar(lambda a: np.mean((f - a) ** 2), bounds=(0, 10), method="bounded")
    assert res.x == pytest.approx(post.mean(), abs=1e-3) and res.fun == pytest.approx(post.var(), rel=2e-3)
    assert np.allclose(np.abs(1.1 - f), 2 * pinball(f, 1.1, 0.5))


def test_interval_score_is_two_pinball_losses():
    rng = np.random.default_rng(0)
    y, l, u, alpha = rng.normal(0, 3, 1000), -1.3, 2.1, 0.05
    score = (u - l) + 2 / alpha * np.clip(l - y, 0, None) + 2 / alpha * np.clip(y - u, 0, None)
    assert np.allclose(score, 2 / alpha * (pinball(y, l, alpha / 2) + pinball(y, u, 1 - alpha / 2)))


def test_p1_exponential_posterior():
    m = 0.8
    post = stats.expon(scale=m)
    assert post.var() == pytest.approx(0.64)
    assert (post.median(), m * log(2)) == pytest.approx((0.555, 0.555), abs=0.0005)
    assert 4 / (4 + 1) == 0.8 and (post.ppf(0.8), m * log(5)) == pytest.approx((1.288, 1.288), abs=0.0005)
    abs_loss = lambda a: integrate.quad(lambda f: abs(f - a) * post.pdf(f), 0, 40, points=[a])[0]
    assert abs_loss(m) == pytest.approx(2 * m / e, abs=1e-6) and 2 * m / e == pytest.approx(0.589, abs=0.0005)
    assert abs_loss(m * log(2)) == pytest.approx(m * log(2), abs=1e-6)
    assert (2 * m / e) / (m * log(2)) - 1 == pytest.approx(0.061, abs=0.0005)
    quad_median = integrate.quad(lambda f: (f - m * log(2)) ** 2 * post.pdf(f), 0, 40)[0]
    assert m - m * log(2) == pytest.approx(0.245, abs=0.0005)
    assert quad_median == pytest.approx(m**2 + (m - m * log(2)) ** 2) and quad_median == pytest.approx(0.700, abs=0.0005)
    assert quad_median / m**2 - 1 == pytest.approx(0.094, abs=0.0005)
    assert post.pdf(0) > post.pdf(0.01)                                    # the mode is at zero
    assert integrate.quad(lambda f: f**2 * post.pdf(f), 0, 40)[0] == pytest.approx(1.28, abs=1e-6)


# ---------------------------------------------------------------- notes, section 7 and P2
def g(c, x, alpha):
    return c + np.mean(np.clip(x - c, 0, None)) / (1 - alpha)


def test_rockafellar_uryasev_normal():
    z = N.ppf(0.9)
    assert (z, N.pdf(z), N.pdf(z) / 0.1) == pytest.approx((1.2816, 0.1755, 1.755), abs=0.0005) and z == pytest.approx(1.282, abs=0.0005)
    assert 2 + 0.5 * z == pytest.approx(2.641, abs=0.0005) and 2 + 0.5 * N.pdf(z) / 0.1 == pytest.approx(2.877, abs=0.0005)
    assert N.pdf(z) / 0.1 - z == pytest.approx(0.47, abs=0.005)
    x = N.ppf((np.arange(400_000) + 0.5) / 400_000, 2, 0.5)
    res = optimize.minimize_scalar(lambda c: g(c, x, 0.9), bounds=(0, 5), method="bounded", options=dict(xatol=1e-8))
    assert res.x == pytest.approx(2.641, abs=2e-3) and res.fun == pytest.approx(2.877, abs=1e-3)
    tail_mean = integrate.quad(lambda t: t * N.pdf(t, 2, 0.5), 2 + 0.5 * z, 12)[0] / 0.1
    assert tail_mean == pytest.approx(res.fun, abs=1e-3)
    # the objective is the mean plus the expected pinball loss over (1 - alpha), for any c
    for c in (1.0, 2.5, 3.3):
        assert g(c, x, 0.9) == pytest.approx(x.mean() + pinball(x, c, 0.9).mean() / 0.1)
    # the Why? prompt: CVaR is at least the VaR and at least the mean
    assert res.fun >= 2.641 and all(g(c, x, 0.9) >= x.mean() for c in np.linspace(-1, 6, 50))


def test_rockafellar_uryasev_exponential():
    m = 0.8
    assert m * log(10) == pytest.approx(1.842, abs=0.0005) and m * log(10) + m == pytest.approx(2.642, abs=0.0005)
    x = stats.expon(scale=m).ppf((np.arange(400_000) + 0.5) / 400_000)
    res = optimize.minimize_scalar(lambda c: g(c, x, 0.9), bounds=(0, 10), method="bounded", options=dict(xatol=1e-8))
    assert res.x == pytest.approx(1.842, abs=3e-3) and res.fun == pytest.approx(2.642, abs=2e-3)


def discrete_var_cvar(values, probs, alpha):
    order = np.argsort(values)
    v, p = np.asarray(values, float)[order], np.asarray(probs, float)[order]
    var = v[np.searchsorted(np.cumsum(p), alpha - 1e-12)]
    c = optimize.minimize_scalar(lambda c: c + np.sum(p * np.clip(v - c, 0, None)) / (1 - alpha), bounds=(v[0] - 1, v[-1] + 1),
                                 method="bounded", options=dict(xatol=1e-10)).fun
    return var, c


def test_var_is_not_subadditive_and_cvar_is():
    q = 0.04
    assert 1 - (1 - q) ** 2 == pytest.approx(0.0784) and (1 - q) ** 2 == pytest.approx(0.9216)
    assert 2 * q * (1 - q) == pytest.approx(0.0768) and q * q == pytest.approx(0.0016)
    var_one, cvar_one = discrete_var_cvar([0, 1], [1 - q, q], 0.95)
    var_sum, cvar_sum = discrete_var_cvar([0, 1, 2], [0.9216, 0.0768, 0.0016], 0.95)
    assert var_one == 0 and var_sum == 1 and var_sum > 2 * var_one
    assert cvar_one == pytest.approx(0.8, abs=1e-6) and cvar_sum == pytest.approx(1.032, abs=1e-6)
    assert (2 * 0.0016 + (0.05 - 0.0016) * 1) / 0.05 == pytest.approx(1.032) and 0.05 - 0.0016 == pytest.approx(0.0484)
    assert cvar_sum <= 2 * cvar_one == pytest.approx(1.6)
    # subadditivity on random dependent pairs
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.gamma(2.0, 1.0, 5000)
        y = 0.5 * x * rng.random(5000) + rng.standard_t(4, 5000)
        cv = lambda s: optimize.minimize_scalar(lambda c: g(c, s, 0.9), bounds=(s.min(), s.max()), method="bounded").fun
        assert cv(x + y) <= cv(x) + cv(y) + 1e-6


# ---------------------------------------------------------------- notes, section 4 and P3
def test_p3_abstention():
    c = 0.3
    p = np.linspace(0, 1, 100_001)
    best = np.argmin(np.vstack([1 - p, 3 * p, np.full_like(p, c)]), axis=0)
    band = p[best == 2]
    assert (band.min(), band.max()) == pytest.approx((0.1, 0.7), abs=1e-4)
    no_abstain = np.argmin(np.vstack([1 - p, 3 * p]), axis=0)
    assert p[np.argmax(no_abstain == 0)] == pytest.approx(0.25, abs=1e-4)
    assert not np.any(np.argmin(np.vstack([1 - p, 3 * p, np.full_like(p, 0.7501)]), axis=0) == 2)
    assert np.any(np.argmin(np.vstack([1 - p, 3 * p, np.full_like(p, 0.7499)]), axis=0) == 2)
    assert (N.ppf(0.9), N.ppf(0.7), N.ppf(0.75)) == pytest.approx((1.2816, 0.5244, 0.674), abs=0.0005)
    assert 1.0 + 0.3 * N.ppf(0.9) == pytest.approx(1.384, abs=0.0005)
    assert 1.0 - 0.3 * N.ppf(0.7) == pytest.approx(0.843, abs=0.0005)
    assert N.cdf((1.0 - 1.384) / 0.3) == pytest.approx(0.1, abs=1e-3) and N.cdf((1.0 - 0.843) / 0.3) == pytest.approx(0.7, abs=1e-3)
    assert 1.384 - 1.0 == pytest.approx(0.38, abs=0.005) and 1.0 - 0.843 == pytest.approx(0.16, abs=0.005)
    assert 1.0 + 0.3 * N.ppf(0.75) == pytest.approx(1.202, abs=0.0005)
    # estimate or abstain
    s2 = 0.09 * 0.25 / (0.25 - 0.09)
    assert s2 == pytest.approx(0.1406, abs=0.00005) and sqrt(s2) == pytest.approx(0.375)
    assert s2 * 0.25 / (s2 + 0.25) == pytest.approx(0.09) and sqrt(0.09) == pytest.approx(0.3) and 0.3 / 1.5 == pytest.approx(0.20)
    assert 2 * log(1.25) == pytest.approx(0.446, abs=0.0005) and N.cdf(2 * log(1.25)) == pytest.approx(0.672, abs=0.0005)
    # classify or abstain with equal costs (notes, Result 3): never abstain for c >= 1/2
    assert np.all(np.minimum(p, 1 - p) <= 0.5)


# ---------------------------------------------------------------- notes, section 5 and P4
def binomial_risk(estimator, n, p):
    x = np.arange(n + 1)
    return float(np.sum(stats.binom.pmf(x, n, p) * (estimator(x) - p) ** 2))


def test_p4_minimax_binomial():
    n = 16
    a = b = sqrt(n) / 2
    assert a == 2.0
    mle = lambda x: x / n
    mm = lambda x: (x + a) / (n + a + b)
    grid = np.linspace(0, 1, 201)
    r_mle = np.array([binomial_risk(mle, n, p) for p in grid])
    r_mm = np.array([binomial_risk(mm, n, p) for p in grid])
    assert np.allclose(r_mle, grid * (1 - grid) / n) and r_mle.max() == pytest.approx(1 / 64) and 1 / 64 == pytest.approx(0.0156, abs=0.00005)
    assert np.allclose(r_mm, 1 / (4 * (1 + sqrt(n)) ** 2)) and r_mm[0] == pytest.approx(0.0100)
    # the general risk formula of P4(b), for a prior that is not the equaliser
    a2, b2, p = 1.0, 3.0, 0.3
    formula = (n * p * (1 - p) + (a2 - (a2 + b2) * p) ** 2) / (n + a2 + b2) ** 2
    assert binomial_risk(lambda x: (x + a2) / (n + a2 + b2), n, p) == pytest.approx(formula)
    better = grid[r_mle < r_mm - 1e-12]
    assert better[better < 0.5].max() == pytest.approx(0.2, abs=0.006) and better[better > 0.5].min() == pytest.approx(0.8, abs=0.006)
    assert 0.2 * 0.8 == pytest.approx(0.16) and mm(0) == pytest.approx(0.10) and mle(0) == 0
    assert 0.02 * 0.98 / 16 == pytest.approx(0.0012, abs=0.00005)
    assert 0.0100 / (0.02 * 0.98 / 16) == pytest.approx(8, abs=0.5)
    # no estimator of the form (x + a)/(n + a + b) has a smaller maximum risk
    for aa, bb in ((0, 0), (1, 1), (2, 3), (3, 3), (0.5, 0.5)):
        assert max(binomial_risk(lambda x: (x + aa) / (n + aa + bb), n, p) for p in grid) >= 0.0100 - 1e-12


# ---------------------------------------------------------------- notes, sections 6 and 9, and P5
RATE, U_RATE, TOL, C_BAD, C_FLY = 0.087, 0.03, 0.147, 20.0, 5.0


def p_bad(m, sd):
    return N.sf((TOL - m) / sd) + N.cdf((-TOL - m) / sd)


def evsi_normal(m, sd, s):
    """Preposterior analysis by adaptive quadrature over the look's result."""
    w = sd**2 / (sd**2 + s**2)
    sd_y = sqrt(sd**2 + s**2)
    post = lambda y: min(C_BAD * p_bad(m + w * (y - m), sqrt(1 - w) * sd), C_FLY)
    with_look = integrate.quad(lambda y: post(y) * N.pdf(y, m, sd_y), m - 10 * sd_y, m + 10 * sd_y, limit=400)[0]
    return min(C_BAD * p_bad(m, sd), C_FLY) - with_look


def test_accept_or_fly_again():
    m, sd = RATE * 1.5, U_RATE * 1.5
    assert (m, sd) == pytest.approx((0.1305, 0.045))
    assert (TOL - m) / sd == pytest.approx(0.367, abs=0.0005)
    p = p_bad(m, sd)
    assert p == pytest.approx(0.357, abs=0.0005) and N.sf(0.367) == pytest.approx(0.357, abs=0.0005)
    assert C_BAD * p == pytest.approx(7.1, abs=0.05) and C_BAD * p > C_FLY
    assert C_FLY - p * C_FLY == pytest.approx(3.2, abs=0.05)
    value = evsi_normal(m, sd, 0.556 / sqrt(768))
    assert value == pytest.approx(2.2, abs=0.05) and 0 <= value <= C_FLY - p * C_FLY
    assert 0.147 / 100 * 254.6 * 0.40 / 1.5 == pytest.approx(0.10, abs=0.001)     # 0.147 % of d is 10 % of F (Week 1.7)


def test_p5_value_of_a_look():
    evpi = lambda p: min(C_BAD * p, C_FLY) - C_FLY * p
    assert C_FLY / C_BAD == 0.25 and evpi(0.25) == pytest.approx(3.75)
    assert evpi(0.357) == pytest.approx(3.2, abs=0.02) and evpi(0.357) == pytest.approx(5 * 0.643)
    assert evpi(0.1) == pytest.approx(15 * 0.1) and evpi(0.6) == pytest.approx(5 * 0.4) and evpi(0) == evpi(1) == 0
    assert max(evpi(p) for p in np.linspace(0, 1, 1001)) == pytest.approx(3.75)

    def look(p, hit=0.9, false=0.1):
        p_flag = p * hit + (1 - p) * false
        post_flag, post_none = p * hit / p_flag, p * (1 - hit) / (1 - p_flag)
        cost = p_flag * min(C_BAD * post_flag, C_FLY) + (1 - p_flag) * min(C_BAD * post_none, C_FLY)
        return p_flag, post_flag, post_none, cost, min(C_BAD * p, C_FLY) - cost

    p_flag, post_flag, post_none, cost, evsi = look(0.357)
    assert (0.357 * 0.9, 0.643 * 0.1, 0.357 * 0.1) == pytest.approx((0.321, 0.0643, 0.0357), abs=0.0005)
    assert (p_flag, post_flag, post_none) == pytest.approx((0.386, 0.833, 0.058), abs=0.0006) and 1 - p_flag == pytest.approx(0.614, abs=0.0005)
    assert C_BAD * post_flag > C_FLY and C_BAD * post_none == pytest.approx(1.16, abs=0.005)
    assert cost == pytest.approx(2.64, abs=0.005) and evsi == pytest.approx(2.36, abs=0.005)
    assert evsi / evpi(0.357) == pytest.approx(0.73, abs=0.005) and evsi > 1.0
    p_flag, post_flag, post_none, cost, evsi = look(0.02)
    assert (0.02 * 0.9, 0.98 * 0.1, p_flag, post_flag) == pytest.approx((0.018, 0.098, 0.116, 0.155), abs=0.0005)
    assert C_BAD * post_flag == pytest.approx(3.1, abs=0.01) and C_BAD * post_flag < C_FLY
    assert cost == pytest.approx(0.4) and evsi == pytest.approx(0.0, abs=1e-12)
    # 0 <= EVSI <= EVPI for arbitrary looks and priors
    rng = np.random.default_rng(2)
    for p, hit, false in rng.random((200, 3)):
        v = look(p, hit, false)[4]
        assert -1e-12 <= v <= evpi(p) + 1e-12


# ---------------------------------------------------------------- notes, section 8 and P6
def test_p6_flight_mdp():
    g_, c = 0.95, 0.1
    msq = RATE**2 + U_RATE**2
    r = np.array([1 - msq * (k * k + k + 1 / 3) / TOL**2 for k in range(3)])
    assert r == pytest.approx([0.869, 0.086, -1.482], abs=0.0005)
    V0 = (r[0] - g_ * c) / (1 - g_**2)
    V1 = -c + g_ * V0
    assert (0.1 * g_, 1 - g_**2) == pytest.approx((0.095, 0.0975))
    assert (V0, V1) == pytest.approx((7.942, 7.445), abs=0.0005) and (V0, V1) == pytest.approx((7.94, 7.45), abs=0.006)
    # Bellman check, state by state (V(2) = V(1))
    q0 = [r[0] + g_ * V1, -c + g_ * V0, 0.0]
    q1 = [r[1] + g_ * V1, -c + g_ * V0, 0.0]
    q2 = [r[2] + g_ * V1, -c + g_ * V0, 0.0]
    assert q0 == pytest.approx([7.94, 7.45, 0], abs=0.006) and np.argmax(q0) == 0 and max(q0) == pytest.approx(V0)
    assert q1 == pytest.approx([7.16, 7.45, 0], abs=0.006) and np.argmax(q1) == 1 and max(q1) == pytest.approx(V1)
    assert q2 == pytest.approx([5.59, 7.45, 0], abs=0.006) and np.argmax(q2) == 1
    # value iteration from scratch agrees, and converges at the rate gamma
    nxt = np.array([[1, 2, 2], [0, 0, 0]])
    V, errs = np.zeros(3), []
    first = None
    for _ in range(400):
        Q = np.vstack([r + g_ * V[nxt[0]], -c + g_ * V[nxt[1]], np.zeros(3)])
        if first is None:
            first = Q.argmax(axis=0).tolist()
        V = Q.max(axis=0)
        errs.append(np.max(np.abs(V - np.array([V0, V1, V1]))))
    assert first == [0, 0, 2], "one minute to go: continue, continue, land"
    assert V == pytest.approx([V0, V1, V1], abs=1e-6)
    errs = np.array(errs)
    assert np.all(errs <= 0.95 ** np.arange(1, 401) * V0 + 1e-12)
    assert V0 / 0.01 == pytest.approx(794, abs=0.5) and log(V0 / 0.01) / log(1 / g_) == pytest.approx(130.2, abs=0.05)
    assert int(np.ceil(log(V0 / 0.01) / log(1 / g_))) == 131 and errs[130] < 0.01          # errs[130] is the error after 131 sweeps
    assert r[0] / (1 - g_) == pytest.approx(17.4, abs=0.05) and int(np.ceil(log(17.4 / 0.01) / log(1 / g_))) == 146
    # survival with probability gamma per step gives the discounted sum
    rng = np.random.default_rng(3)
    steps = rng.geometric(1 - g_, 200_000)                   # number of minutes flown, at least one
    cycle = np.array([r[0], -c])
    totals = np.cumsum(np.tile(cycle, 400))[steps.clip(max=800) - 1]
    assert totals.mean() == pytest.approx(V0, abs=0.08)


# ---------------------------------------------------------------- notes, section 9: the shaded pixel
def test_truncated_posterior():
    post = stats.truncnorm(-0.5, np.inf, loc=0.5, scale=1.0)
    assert (N.cdf(0.5), N.cdf(-0.5), N.pdf(0.5)) == pytest.approx((0.691, 0.309, 0.352), abs=0.0006)
    assert 0.5 + N.pdf(0.5) / N.cdf(0.5) == pytest.approx(post.mean()) and post.mean() == pytest.approx(1.009, abs=0.0005)
    for tau, value in ((0.25, 0.453), (0.5, 0.897), (0.9, 1.982)):
        assert 0.5 + N.ppf(N.cdf(-0.5) + tau * N.cdf(0.5)) == pytest.approx(post.ppf(tau))
        assert post.ppf(tau) == pytest.approx(value, abs=0.0005)
    grid = np.linspace(0, 3, 3001)
    assert grid[np.argmax(post.pdf(grid))] == pytest.approx(0.5)
    assert post.std() == pytest.approx(0.697, abs=0.0005)
    assert (post.ppf(0.9) - post.ppf(0.25)) / post.std() > 2


# ---------------------------------------------------------------- notes, section 9: the exposure
def u2_F(t, b):
    s_in, s_out = RESP * b * L_IN * t, RESP * b * L_OUT * t
    return ((K * s_in + READ**2) + D**2 * (K * s_out + READ**2)) / ((1 - D) * RESP * t) ** 2


def exposure_moments(t, alpha):
    """Expected loss, CVaR_alpha and P(saturated) in closed form: the loss is linear in b below saturation."""
    slope = u2_F(t, 1.0) - u2_F(t, 0.0)
    icpt = u2_F(t, 0.0)
    ln_bs = log(T_SAT / t)
    part = lambda lo: (slope * exp(SIGMA_B**2 / 2) * max(N.cdf(ln_bs / SIGMA_B - SIGMA_B) - N.cdf(lo - SIGMA_B), 0)
                       + icpt * max(N.cdf(ln_bs / SIGMA_B) - N.cdf(lo), 0))
    p_sat = N.sf(ln_bs / SIGMA_B)
    z = N.ppf(alpha) if alpha > 0 else -np.inf
    tail = part(z) + L_SAT * min(p_sat, 1 - alpha)
    return part(-np.inf) + L_SAT * p_sat, tail / (1 - alpha), p_sat


def test_exposure_worked_example():
    assert RESP * L_OUT * 0.002 == pytest.approx(46_287, abs=1) and 1e3 * T_SAT == pytest.approx(2.83, abs=0.005)
    assert sqrt(u2_F(0.002, 1.0)) == pytest.approx(0.636, abs=0.0005) and u2_F(0.002, 1.0) == pytest.approx(0.405, abs=0.0005)
    # closed form against a fine quantile sample of the brightness
    b = np.exp(SIGMA_B * N.ppf((np.arange(400_000) + 0.5) / 400_000))
    for t in (0.0015, 0.0020, 0.0024):
        loss = np.sort(np.where(RESP * b * L_OUT * t + DARK > FULL, L_SAT, u2_F(t, b)))
        mean, cvar, p_sat = exposure_moments(t, 0.9)
        assert loss.mean() == pytest.approx(mean, abs=2e-4) and loss[360_000:].mean() == pytest.approx(cvar, abs=5e-4)
    t_e = optimize.minimize_scalar(lambda t: exposure_moments(t, 0.9)[0], bounds=(0.0015, 0.0026), method="bounded", options=dict(xatol=1e-9)).x
    t_c = optimize.minimize_scalar(lambda t: exposure_moments(t, 0.9)[1], bounds=(0.0014, 0.0022), method="bounded", options=dict(xatol=1e-9)).x
    assert 1e3 * t_e == pytest.approx(2.03, abs=0.01) and 1e3 * t_c == pytest.approx(1.82, abs=0.01)
    at_e, at_c = exposure_moments(0.00203, 0.9), exposure_moments(0.00182, 0.9)
    assert at_e == pytest.approx((0.426, 0.746, 0.014), abs=0.001)
    assert at_c == pytest.approx((0.452, 0.605, 0.002), abs=0.001)
    assert at_c[0] / at_e[0] - 1 == pytest.approx(0.06, abs=0.005)
    assert 1 - at_c[1] / at_e[1] == pytest.approx(0.19, abs=0.005)


# ---------------------------------------------------------------- cumulative
def test_c1_interval_score():
    alpha, sigma = 0.05, 2.0
    z = N.ppf(1 - alpha / 2)
    assert z == pytest.approx(1.96, abs=0.0005) and 2 * z * sigma == pytest.approx(7.84, abs=0.005) and N.pdf(z) == pytest.approx(0.0584, abs=0.00005)
    tail = integrate.quad(lambda y: (y - z * sigma) * N.pdf(y, 0, sigma), z * sigma, 40)[0]
    assert tail == pytest.approx(sigma * (N.pdf(z) - z * alpha / 2))
    expected = 2 * z * sigma + 2 * (2 / alpha) * tail
    assert expected == pytest.approx(4 * sigma * N.pdf(z) / alpha) and expected == pytest.approx(9.35, abs=0.005)
    assert expected - 2 * z * sigma == pytest.approx(1.51, abs=0.005)
    # the quantiles minimise the expected score
    y = N.ppf((np.arange(200_000) + 0.5) / 200_000, 0, sigma)
    score = lambda v: np.mean((v[1] - v[0]) + 2 / alpha * np.clip(v[0] - y, 0, None) + 2 / alpha * np.clip(y - v[1], 0, None))
    best = optimize.minimize(score, x0=[-3.0, 3.0], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-9)).x
    assert best == pytest.approx([-z * sigma, z * sigma], abs=0.02)


def test_c2_james_stein_is_minimax_too():
    d = 10
    assert d - (d - 2) ** 2 * stats.chi2(d).expect(lambda x: 1 / x) == pytest.approx(2.0, abs=1e-6)
    rng = np.random.default_rng(4)
    for norm in (0.0, 3.0, 10.0, 40.0):
        theta = np.zeros(d)
        theta[0] = norm
        y = theta + rng.standard_normal((200_000, d))
        js = (1 - (d - 2) / np.sum(y**2, axis=1, keepdims=True)) * y
        risk = np.mean(np.sum((js - theta) ** 2, axis=1))
        assert risk < 10.0
    assert risk > 9.8, "the James-Stein risk tends to d: its supremum is the minimax value"


def test_c3_two_cameras():
    s_in, s_out = RESP * L_IN * 0.002, RESP * L_OUT * 0.002
    assert (s_in, s_out) == pytest.approx((18_785, 46_287), abs=1)
    v_in, v_out = K * s_in + READ**2, K * s_out + READ**2
    assert (v_in, v_out) == pytest.approx((9408, 23_159), abs=1)
    assert (sqrt(v_in), sqrt(v_out)) == pytest.approx((97.0, 152.2), abs=0.05)
    rel_in, rel_out = sqrt(v_in) / s_in, sqrt(v_out) / s_out
    assert (rel_in, rel_out) == pytest.approx((0.00516, 0.00329), abs=0.000005)
    A, B = 104.36, 102.86
    assert (A * rel_in, B * rel_out) == pytest.approx((0.539, 0.338), abs=0.0005)
    u = sqrt((A * rel_in) ** 2 + (B * rel_out) ** 2)
    assert u == pytest.approx(0.636, abs=0.0005) and u == pytest.approx(sqrt(u2_F(0.002, 1.0)), abs=2e-4)
    assert (A * rel_in) ** 2 / u**2 == pytest.approx(0.72, abs=0.005)
    assert (u / 0.15) ** 2 == pytest.approx(18, abs=0.05) and int(np.ceil((u / 0.15) ** 2)) == 18
    assert L_OUT / L_IN == pytest.approx(2.46, abs=0.005)
    rel_in_long = sqrt(K * s_out + READ**2) / s_out            # in-band camera exposed until its signal equals the continuum's
    assert A * rel_in_long == pytest.approx(0.343, abs=0.0005)
    u_long = sqrt((A * rel_in_long) ** 2 + (B * rel_out) ** 2)
    assert u_long == pytest.approx(0.482, abs=0.0005) and 1 - u_long / u == pytest.approx(0.24, abs=0.005)
