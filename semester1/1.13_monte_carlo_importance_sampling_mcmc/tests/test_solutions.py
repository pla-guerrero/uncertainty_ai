"""Every analytic number quoted in notes.md, solutions/problems_solutions.md and the lab's answer cells of Week 1.13, recomputed.

Values that come out of a sampler run are checked against results.json in test_lab.py; the arithmetic done on them in the text is checked here.
"""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

L_IN, L_OUT, D, F = 62.6155, 154.2887, 0.40, 1.5
U = 0.003
C = U * np.array([L_IN, -D * L_OUT]) / (1 - D)
U_F = float(np.linalg.norm(C))
BETA = F / U_F
P = float(stats.norm.cdf(-BETA))


# ---------------------------------------------------------------- Monte Carlo and the rare event

def test_case_study_numbers():
    # the default scene of the course
    G = 0.40 * 1200 / np.pi
    assert (D * G + F, G + F) == pytest.approx((L_IN, L_OUT), abs=1e-4)
    assert C == pytest.approx([0.3131, -0.3086], abs=5e-5) and U / (1 - D) == pytest.approx(0.005)
    assert D * L_OUT == pytest.approx(61.72, abs=0.005)
    assert U_F == pytest.approx(0.4396, abs=5e-5) and U_F == pytest.approx(0.440, abs=5e-4)
    assert U_F == pytest.approx(0.003 * sqrt(62.62**2 + (0.4 * 154.29) ** 2) / 0.6, rel=1e-4)
    assert BETA == pytest.approx(3.412, abs=5e-4) and 1.5 / 0.440 == pytest.approx(3.41, abs=0.005)
    assert P == pytest.approx(3.22e-4, rel=2e-3)
    assert stats.norm.cdf(-0.5 / U_F) == pytest.approx(0.1277, abs=5e-5)          # P(F_hat < 1), lab A1


def test_plain_monte_carlo_error():
    assert (1 - P) / P == pytest.approx(3104, abs=1)
    assert sqrt((1 - P) / (P * 1e4)) == pytest.approx(0.557, abs=5e-4)
    assert (1 - P) ** 1e4 == pytest.approx(0.040, abs=5e-4) and exp(-3.22) == pytest.approx(0.040, abs=5e-4)
    assert (1 - P) / P / 0.01 == pytest.approx(3.1e5, rel=0.005)
    # the formula against a simulation with a less rare event
    rng = np.random.default_rng(0)
    p = stats.norm.cdf(-0.5 / U_F)
    est = np.array([np.mean(F + rng.standard_normal((1600, 2)) @ C < 1.0) for _ in range(2000)])
    assert est.std() / p == pytest.approx(sqrt((1 - p) / (p * 1600)), rel=0.06)


def test_shifted_proposal():
    second_moment = integrate.quad(lambda t: exp(-2 * BETA * t + BETA**2) * stats.norm.pdf(t - BETA), BETA, BETA + 12)[0]
    assert second_moment == pytest.approx(exp(BETA**2) * stats.norm.cdf(-2 * BETA), rel=1e-6)
    assert exp(BETA**2) == pytest.approx(1.14e5, rel=0.005) and stats.norm.cdf(-2 * BETA) == pytest.approx(4.41e-12, rel=0.005)
    assert stats.norm.cdf(-6.825) == pytest.approx(4.41e-12, rel=0.01)
    rel_var = second_moment / P**2 - 1
    assert rel_var == pytest.approx(3.84, abs=0.005)
    assert rel_var / 0.01 == pytest.approx(384, abs=0.5)
    assert sqrt(rel_var / 1e4) == pytest.approx(0.0196, abs=5e-5)
    assert ((1 - P) / P) / rel_var == pytest.approx(807, abs=1) and 3104 / 3.84 == pytest.approx(807, abs=2)
    # Kish effective sample size of the weights: E_q[w^2] = exp(beta^2)
    w2 = integrate.quad(lambda t: exp(-2 * BETA * t + BETA**2) * stats.norm.pdf(t - BETA), -12, BETA + 12)[0]
    assert w2 == pytest.approx(exp(BETA**2), rel=1e-6)
    assert exp(-BETA**2) == pytest.approx(8.8e-6, rel=0.005) and 1e-6 < exp(-BETA**2) < 1e-5 * 1.001
    assert 1e4 * exp(-BETA**2) == pytest.approx(0.09, abs=0.005)                     # lab A1: the limit, in draws out of ten thousand
    # the integrand of E_q[w^2] peaks 2 beta below the proposal's centre (at t = -beta)
    peak = optimize.minimize_scalar(lambda t: 2 * BETA * t - BETA**2 + 0.5 * (t - BETA) ** 2, bounds=(-10, 10), method="bounded").x
    assert peak == pytest.approx(-BETA, abs=1e-4)
    # weight at the origin over weight at the proposal's centre: exp(beta^2)
    w = lambda t: exp(-BETA * t + 0.5 * BETA**2)
    assert w(0.0) / w(BETA) == pytest.approx(exp(BETA**2)) and 0.5e5 < exp(BETA**2) < 2e5
    # the estimator itself
    rng = np.random.default_rng(1)
    z_star = -BETA * C / U_F
    z = z_star + rng.standard_normal((200_000, 2))
    est = np.mean(np.exp(-z @ z_star + 0.5 * BETA**2) * (F + z @ C < 0))
    assert est == pytest.approx(P, rel=5 * sqrt(rel_var / 200_000))


# ---------------------------------------------------------------- importance weights of a Gaussian

def ess_fraction(s, dim=1):
    return (sqrt(2 * s * s - 1) / s**2) ** dim


def test_gaussian_importance_weights():
    ratio = lambda x, s: s / sqrt(2 * np.pi) * exp(-x * x * (1 - 1 / (2 * s * s)))        # pi^2 / q, written out
    assert ratio(1.3, 0.8) == pytest.approx(stats.norm.pdf(1.3) ** 2 / stats.norm.pdf(1.3, 0, 0.8))
    for s in (0.8, 1.2, 2.0):
        second = integrate.quad(ratio, -np.inf, np.inf, args=(s,))[0]
        assert second == pytest.approx(s**2 / sqrt(2 * s**2 - 1), rel=1e-8)
    assert [ess_fraction(1.2, k) for k in (1, 10, 100)] == pytest.approx([0.952, 0.613, 0.0074], abs=5e-4)
    assert sqrt(1.88) / 1.44 == pytest.approx(0.952, abs=5e-4)
    assert ess_fraction(2.0) == pytest.approx(0.661, abs=5e-4) and sqrt(7) / 4 == pytest.approx(0.661, abs=5e-4)
    assert ess_fraction(0.8) == pytest.approx(0.827, abs=5e-4) and sqrt(0.28) / 0.64 == pytest.approx(0.827, abs=5e-4)
    assert ess_fraction(1.2, 100) == pytest.approx(0.007, abs=0.0005)              # "0.7 %" on the card
    # s = 0.6: the integrand of E_q[w^2] grows without bound
    assert 0.6**2 < 0.5
    grow = [integrate.quad(ratio, -a, a, args=(0.6,))[0] for a in (5, 10, 20)]
    assert grow[2] > 100 * grow[1] > 1e4 * grow[0]
    # half the sample in D dimensions
    assert sqrt(2 * log(2)) == pytest.approx(1.18, abs=0.005)
    v = 1 + sqrt(2 * log(2) / 100)
    assert (v, sqrt(v)) == pytest.approx((1.118, 1.057), abs=5e-4)
    assert ess_fraction(sqrt(v), 100) == pytest.approx(0.57, abs=0.005)
    h = 1e-4
    f = lambda v_: 0.5 * log(2 * v_ - 1) - log(v_)
    assert (f(1 + h) - f(1 - h)) / (2 * h) == pytest.approx(0, abs=1e-6)
    assert (f(1 + h) - 2 * f(1) + f(1 - h)) / h**2 == pytest.approx(-1, abs=1e-3)


# ---------------------------------------------------------------- Markov chains

def test_three_state_chain():
    pi = np.array([0.2, 0.3, 0.5])
    K = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i != j:
                K[i, j] = 0.5 * min(1.0, pi[j] / pi[i])
        K[i, i] = 1 - K[i].sum()
    assert K == pytest.approx(np.array([[0, 1 / 2, 1 / 2], [1 / 3, 1 / 6, 1 / 2], [1 / 5, 3 / 10, 1 / 2]]))
    assert pi @ K == pytest.approx(pi)
    flow = pi[:, None] * K
    assert flow == pytest.approx(flow.T) and flow[0, 1] == pytest.approx(0.1)
    assert (pi * K[:, 1]).tolist() == pytest.approx([0.1, 0.05, 0.15]) and (pi * K[:, 2]).tolist() == pytest.approx([0.1, 0.15, 0.25])
    assert K[2, 2] == 0.5
    assert np.sort(np.linalg.eigvals(K).real) == pytest.approx([-1 / 3, 0, 1], abs=1e-12)


def test_metropolis_hastings_detailed_balance_on_a_grid():
    # an asymmetric proposal on 40 states: the MH kernel balances any target
    rng = np.random.default_rng(2)
    pi = rng.random(40); pi /= pi.sum()
    q = rng.random((40, 40)); q /= q.sum(axis=1, keepdims=True)
    K = q * np.minimum(1.0, (pi[None, :] * q.T) / (pi[:, None] * q))
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(K, 1 - K.sum(axis=1))
    flow = pi[:, None] * K
    assert flow == pytest.approx(flow.T, abs=1e-15) and pi @ K == pytest.approx(pi, abs=1e-14)


def test_autocorrelation_and_gibbs():
    rho = 0.7
    assert 1 + 2 * sum(rho**t for t in range(1, 400)) == pytest.approx((1 + rho) / (1 - rho))
    for r, frac in ((-0.892, 0.114), (-0.99, 0.010)):
        assert (1 - r * r) / (1 + r * r) == pytest.approx(frac, abs=5e-4)
    assert 0.892**2 == pytest.approx(0.796, abs=5e-4)
    # Gibbs on a bivariate normal: lag-one autocorrelation of x1 is r^2
    rng = np.random.default_rng(3)
    r, n = -0.892, 200_000
    x1, x2, out = 0.0, 0.0, np.empty(n)
    s = sqrt(1 - r * r)
    xi = rng.standard_normal((n, 2))
    for t in range(n):
        x2 = r * x1 + s * xi[t, 0]
        x1 = r * x2 + s * xi[t, 1]
        out[t] = x1
    assert np.corrcoef(out[:-1], out[1:])[0, 1] == pytest.approx(r * r, abs=0.01)


def test_diagnostics_arithmetic():
    means = np.array([-0.3, 0.1, 0.0, 0.2])
    b_over_n = means.var(ddof=1)
    assert b_over_n == pytest.approx((0.09 + 0.01 + 0 + 0.04) / 3) and b_over_n == pytest.approx(0.0467, abs=5e-5)
    assert sqrt(1 + b_over_n) == pytest.approx(1.023, abs=5e-4)
    assert 1 / b_over_n == pytest.approx(21, abs=0.5) and 4 / b_over_n == pytest.approx(86, abs=0.5)
    # values quoted from the lab's NUTS run (their agreement with results.json is in test_lab.py)
    assert 0.97 / sqrt(447) == pytest.approx(0.046, abs=5e-4)
    assert (1.688 - 1.66) / 0.046 == pytest.approx(0.6, abs=0.05) and 1.688 - 1.66 == pytest.approx(0.028)
    assert (0.97 / 0.01) ** 2 == pytest.approx(9400, abs=50) and 9409 / 447 == pytest.approx(20, abs=1.5)


# ---------------------------------------------------------------- the leapfrog integrator

B_BAN, S_BAN = 1.0, 0.5


def grad_U(x):
    r = (x[1] - B_BAN * (x[0] ** 2 - 1)) / S_BAN**2
    return np.array([x[0] - 2 * B_BAN * x[0] * r, r])


def U_ban(x):
    return 0.5 * x[0] ** 2 + 0.5 * ((x[1] - B_BAN * (x[0] ** 2 - 1)) / S_BAN) ** 2


def leapfrog(x, p, eps, L):
    for _ in range(L):
        p = p - 0.5 * eps * grad_U(x)
        x = x + eps * p
        p = p - 0.5 * eps * grad_U(x)
    return x, p


def test_leapfrog_is_reversible_and_volume_preserving():
    x0, p0 = np.array([0.8, -0.3]), np.array([0.5, 1.2])
    x1, p1 = leapfrog(x0, p0, 0.1, 30)
    xb, pb = leapfrog(x1, -p1, 0.1, 30)
    assert np.concatenate([xb, -pb]) == pytest.approx(np.concatenate([x0, p0]), abs=1e-10)
    h = 1e-5
    z0 = np.concatenate([x0, p0])
    flow = lambda z: np.concatenate(leapfrog(z[:2], z[2:], 0.1, 30))
    J = np.column_stack([(flow(z0 + h * e) - flow(z0 - h * e)) / (2 * h) for e in np.eye(4)])
    assert np.linalg.det(J) == pytest.approx(1.0, abs=1e-6)
    energy = lambda x, p: U_ban(x) + 0.5 * p @ p
    err = [abs(energy(*leapfrog(x0, p0, e, round(1 / e))) - energy(x0, p0)) for e in (0.1, 0.05, 0.025)]
    assert err[0] / err[1] == pytest.approx(4, rel=0.1) and err[1] / err[2] == pytest.approx(4, rel=0.05)


def test_harmonic_stability():
    def step(a):                      # a = (eps * omega)^2, omega = 1
        e = sqrt(a)
        return np.array([[1 - a / 2, e], [-e * (1 - a / 4), 1 - a / 2]])
    for a in (0.5, 3.9, 4.1, 6.0):
        M = step(a)
        x, p = leapfrog_harmonic(1.0, 0.0, sqrt(a))
        assert M @ np.array([1.0, 0.0]) == pytest.approx([x, p])
        assert np.linalg.det(M) == pytest.approx(1.0) and np.trace(M) == pytest.approx(2 - a)
        stable = np.max(np.abs(np.linalg.eigvals(M))) < 1 + 1e-9
        assert stable == (a <= 4)
    # exactly at eps * omega = 2: a double eigenvalue -1 with one eigenvector, and linear growth
    M = step(4.0)
    assert M == pytest.approx(np.array([[-1.0, 2.0], [0.0, -1.0]]))
    assert np.linalg.matrix_power(M, 50) == pytest.approx(np.array([[1.0, -100.0], [0.0, 1.0]]))
    # explicit Euler: determinant and energy growth 1 + (eps * omega)^2, eigenvalue modulus its square root
    eps, om = 0.3, 2.0
    E = np.array([[1, eps], [-eps * om**2, 1]])
    assert np.linalg.det(E) == pytest.approx(1 + eps**2 * om**2)
    assert np.abs(np.linalg.eigvals(E)) == pytest.approx([sqrt(1 + eps**2 * om**2)] * 2)
    x, p = 0.7, -0.4
    x2, p2 = E @ np.array([x, p])
    assert 0.5 * om**2 * x2**2 + 0.5 * p2**2 == pytest.approx((1 + eps**2 * om**2) * (0.5 * om**2 * x**2 + 0.5 * p**2))


def leapfrog_harmonic(x, p, eps):
    p = p - 0.5 * eps * x
    x = x + eps * p
    p = p - 0.5 * eps * x
    return x, p


def ridge_hessian(x1):
    return np.array([[1 + 16 * x1**2, -8 * x1], [-8 * x1, 4.0]])


def test_banana_curvature():
    # the closed form against finite differences of the gradient, on the ridge
    for x1 in (0.0, 2.0, 2.5):
        x = np.array([x1, B_BAN * (x1**2 - 1)])
        h = 1e-6
        H = np.column_stack([(grad_U(x + h * e) - grad_U(x - h * e)) / (2 * h) for e in np.eye(2)])
        assert H == pytest.approx(ridge_hessian(x1), abs=1e-4)
        assert np.linalg.det(ridge_hessian(x1)) == pytest.approx(4.0) and np.trace(ridge_hessian(x1)) == pytest.approx(5 + 16 * x1**2)
    lam = {x1: np.linalg.eigvalsh(ridge_hessian(x1)).max() for x1 in (0.0, 2.0, 2.5)}
    assert lam[0.0] == pytest.approx(4.0) and 2 / sqrt(lam[0.0]) == pytest.approx(1.0)
    assert ridge_hessian(2.0)[0, 0] == 65 and np.trace(ridge_hessian(2.0)) == 69
    assert lam[2.0] == pytest.approx(68.9, abs=0.05) and sqrt(lam[2.0]) == pytest.approx(8.30, abs=0.005)
    assert 2 / sqrt(lam[2.0]) == pytest.approx(0.241, abs=5e-4) and 1.0 / 0.241 == pytest.approx(4, abs=0.2)
    assert ridge_hessian(2.5)[0, 0] == 101
    assert lam[2.5] == pytest.approx(105, abs=0.05) and sqrt(lam[2.5]) == pytest.approx(10, abs=0.3)
    assert 2 / sqrt(lam[2.5]) == pytest.approx(0.195, abs=5e-4) and 2 / sqrt(105) == pytest.approx(0.195, abs=5e-4)
    # where a step of 0.3 is stable
    assert (2 / 0.3) ** 2 == pytest.approx(44, abs=0.5)
    edge = optimize.brentq(lambda x1: np.linalg.eigvalsh(ridge_hessian(x1)).max() - (2 / 0.3) ** 2, 0, 3)
    assert edge == pytest.approx(1.57, abs=0.005)
    assert 2 * stats.norm.sf(edge) == pytest.approx(0.12, abs=0.005)
    # moments of the banana, and the scaling quoted in the lab
    assert S_BAN**2 + 2 * B_BAN**2 == 2.25
    assert 50**0.25 == pytest.approx(2.7, abs=0.05)
    assert 0.10 / 0.075 < 50**0.25                                   # the lab's hand-tuned steps fall by less than D^(-1/4)
    # a chain that jumps to an independent draw with probability a: rho_t = (1 - a)^t, tau = (2 - a) / a  (lab A3, step 8)
    a = 0.015
    assert 1 + 2 * sum((1 - a) ** t for t in range(1, 5000)) == pytest.approx((2 - a) / a, rel=1e-6)
    assert 40_000 * a / (2 - a) == pytest.approx(300, abs=5)


# ---------------------------------------------------------------- the funnel

def test_funnel_curvatures():
    step = lambda curv: 2 / sqrt(curv)
    cen = lambda tau, s: 1 / tau**2 + 1 / s**2
    non = lambda tau, s: 1 + tau**2 / s**2
    assert (cen(0.25, 0.2), cen(0.01, 0.2)) == pytest.approx((41, 10_025))
    assert (step(41), step(10_025)) == pytest.approx((0.312, 0.020), abs=5e-4)
    assert step(41) / step(10_025) == pytest.approx(15.6, abs=0.05)
    assert (non(0.25, 0.2), non(0.01, 0.2)) == pytest.approx((2.5625, 1.0025))
    assert (step(2.5625), step(1.0025)) == pytest.approx((1.25, 2.00), abs=0.005)
    assert step(1.0025) / step(2.5625) == pytest.approx(1.6, abs=0.05)
    assert (cen(0.25, 0.01), cen(0.01, 0.01)) == pytest.approx((16 + 1e4, 2e4))
    assert (step(cen(0.25, 0.01)), step(2e4)) == pytest.approx((0.0200, 0.0141), abs=5e-5)
    assert step(cen(0.25, 0.01)) / step(2e4) == pytest.approx(1.4, abs=0.05)
    assert (non(0.25, 0.01), non(0.01, 0.01)) == pytest.approx((626, 2))
    assert step(626) == pytest.approx(0.080, abs=5e-4) and step(2) == pytest.approx(1.41, abs=0.005)
    assert step(2) / step(626) == pytest.approx(17.7, abs=0.05)


# ---------------------------------------------------------------- the retrieval posterior, by an independent route

SIG_IN, SIG_OUT = U * L_IN, U * L_OUT
D0, SD0 = 0.400, 0.004


def retrieval_moments():
    """Integrate F analytically (a truncated normal for each d) and d by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(600)
    d = D0 + 8 * SD0 * x
    w = 8 * SD0 * w
    sig = np.sqrt(SIG_IN**2 + d**2 * SIG_OUT**2) / (1 - d)
    f_hat = (L_IN - d * L_OUT) / (1 - d)
    a, b = (0 - f_hat) / sig, (10 - f_hat) / sig
    Zd = np.where(a > 0, stats.norm.sf(a) - stats.norm.sf(b), stats.norm.cdf(b) - stats.norm.cdf(a))     # mass of 0 <= F <= 10
    mass = w * Zd / (1 - d) * stats.norm.pdf(d, D0, SD0)
    mass = mass / mass.sum()
    ratio = (stats.norm.pdf(a) - stats.norm.pdf(b)) / Zd
    mean_F = f_hat + sig * ratio                                                                          # truncated normal
    var_F = sig**2 * (1 + (a * stats.norm.pdf(a) - b * stats.norm.pdf(b)) / Zd - ratio**2)
    EF, Ed = mass @ mean_F, mass @ d
    sF, sd = sqrt(mass @ (var_F + mean_F**2) - EF**2), sqrt(mass @ d**2 - Ed**2)

    def cdf_F(f):
        below = np.where(a > 0, stats.norm.sf(a) - stats.norm.sf((f - f_hat) / sig), stats.norm.cdf((f - f_hat) / sig) - stats.norm.cdf(a))
        return float(mass @ (below / Zd))

    def pdf_F(f):
        return float(mass @ (stats.norm.pdf((f - f_hat) / sig) / sig / Zd))

    return dict(F_mean=EF, F_sd=sF, d_mean=Ed, d_sd=sd, corr=(mass @ (d * mean_F) - Ed * EF) / (sd * sF), cdf_F=cdf_F, pdf_F=pdf_F,
                p_above=float(mass[d > L_IN / L_OUT].sum()))


def test_retrieval_posterior():
    dfdd = (F - L_OUT) / (1 - D)
    assert dfdd == pytest.approx(-254.6, abs=0.05)
    lin_sd = sqrt((dfdd * SD0) ** 2 + U_F**2)
    assert dfdd * SD0 == pytest.approx(-1.02, abs=0.005)
    assert lin_sd == pytest.approx(1.11, abs=0.005) and sqrt((254.6 * 0.004) ** 2 + 0.440**2) == pytest.approx(1.11, abs=0.005)
    assert dfdd * SD0 / lin_sd == pytest.approx(-0.918, abs=5e-4)
    assert stats.norm.cdf(-F / lin_sd) == pytest.approx(0.088, abs=5e-4) and F / lin_sd == pytest.approx(1.35, abs=0.005)
    assert L_IN / L_OUT == pytest.approx(0.4058, abs=5e-5)
    assert stats.norm.sf(L_IN / L_OUT, D0, SD0) == pytest.approx(0.072, abs=5e-4)
    m = retrieval_moments()
    assert (m["F_mean"], m["F_sd"]) == pytest.approx((1.69, 0.94), abs=0.005)
    assert m["F_mean"] == pytest.approx(1.688, abs=5e-4)
    assert (m["d_mean"], m["d_sd"]) == pytest.approx((0.3994, 0.0035), abs=5e-5)
    assert m["corr"] == pytest.approx(-0.892, abs=1e-3)
    assert (m["cdf_F"](0.14), m["cdf_F"](3.68)) == pytest.approx((0.025, 0.975), abs=0.001)
    assert m["p_above"] == pytest.approx(0.018, abs=5e-4)
    assert (D0 - m["d_mean"]) / SD0 == pytest.approx(1 / 6, abs=0.02)                       # "a sixth of a prior standard deviation"
    # the mode of F is below its mean (skew from the truncation)
    grid = np.linspace(0.0, 3.0, 301)
    dens = [m["pdf_F"](f) for f in grid]
    assert 0.5 < grid[np.argmax(dens)] < m["F_mean"] - 0.1


# ---------------------------------------------------------------- eight sessions: the exact posterior of tau

S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])
Y_J = np.array([0.08, -0.05, 0.16, -0.12, 0.10, -0.21, 0.35, -0.02])


def tau_summaries(y, s, mu_sd=1.0, tau_scale=0.5):
    def log_p(t):
        cov = np.diag(s**2 + t**2) + mu_sd**2                                 # mu integrated out
        return stats.multivariate_normal(np.zeros(len(y)), cov).logpdf(y) + stats.halfnorm.logpdf(t, scale=tau_scale)
    ref = log_p(0.05)
    dens = lambda t: exp(log_p(t) - ref)
    quad = lambda fn, a, b: integrate.quad(fn, a, b, limit=400)[0]
    Z = quad(dens, 0, 0.3) + quad(dens, 0.3, 5)
    cdf = lambda T: quad(dens, 0, T) / Z
    def mu_moments(t):
        v = s**2 + t**2
        prec = 1 / mu_sd**2 + np.sum(1 / v)
        return np.sum(y / v) / prec, 1 / prec
    E = lambda fn: (quad(lambda t: fn(t) * dens(t), 0, 0.3) + quad(lambda t: fn(t) * dens(t), 0.3, 5)) / Z
    var_mu = E(lambda t: mu_moments(t)[1] + mu_moments(t)[0] ** 2) - E(lambda t: mu_moments(t)[0]) ** 2
    return dict(median=optimize.brentq(lambda T: cdf(T) - 0.5, 1e-3, 2), q95=optimize.brentq(lambda T: cdf(T) - 0.95, 1e-3, 3),
                p_below_001=cdf(0.01), mean=E(lambda t: t), pred_sd=sqrt(E(lambda t: t * t) + var_mu))


def test_eight_sessions_exact():
    t = tau_summaries(Y_J, S_J)
    assert t["median"] == pytest.approx(0.073, abs=0.001) and t["q95"] == pytest.approx(0.240, abs=0.001)
    assert t["p_below_001"] == pytest.approx(0.074, abs=0.001)
    assert t["pred_sd"] == pytest.approx(0.139, abs=0.001) and t["mean"] == pytest.approx(0.092, abs=0.001)


def test_budget_links():
    # differential gain and the requirement of Week 1.6, used in Part B
    gain = (L_IN + D * L_OUT) / (2 * (1 - D))
    assert gain == pytest.approx(103.6, abs=0.05)
    assert 0.1 * F / gain == pytest.approx(0.00145, abs=5e-6)
    assert 0.00158 * gain == pytest.approx(0.164, abs=0.001) and 0.164 / F == pytest.approx(0.11, abs=0.005)
    assert 0.158 / 0.0049 == pytest.approx(32, abs=1)


# ---------------------------------------------------------------- cumulative problems

def test_c1_quantile_error():
    const = sqrt(0.025 * 0.975) / stats.norm.pdf(1.96)
    assert stats.norm.pdf(1.96) == pytest.approx(0.0584, abs=5e-5)
    assert const == pytest.approx(2.67, abs=0.005)
    assert (const / 0.01) ** 2 == pytest.approx(71_000, rel=0.01) and 267**2 == pytest.approx(71_000, rel=0.01)
    assert (const / 0.01) ** 2 / 1e4 == pytest.approx(7, abs=0.2)
    rng = np.random.default_rng(4)
    q = np.quantile(rng.standard_normal((4000, 2000)), 0.975, axis=1)
    assert q.std() == pytest.approx(const / sqrt(2000), rel=0.06)


def test_c3_leave_one_out_weights():
    B = S_J**2 / (S_J**2 + 0.15**2)
    assert B == pytest.approx([0.31, 0.31, 0.50, 0.50, 0.64, 0.64, 0.80, 0.80], abs=0.005)
    assert (B > 0.5 + 1e-9).tolist() == [False, False, False, False, True, True, True, True]
    # E[w^2] for a normal posterior of variance v: finite iff v < s^2 / 2
    s = 0.2
    def second_moment(v, half_width):
        dens = lambda th: exp(th**2 / s**2 - th**2 / (2 * v)) / sqrt(2 * np.pi * v)          # w^2 times the normal density
        return integrate.quad(dens, -half_width, half_width, limit=400)[0]
    v_ok = 0.3 * s**2
    assert second_moment(v_ok, 2) == pytest.approx(1 / sqrt(1 - 2 * v_ok / s**2), rel=1e-6)
    v_bad = 0.7 * s**2
    assert second_moment(v_bad, 4) > 100 * second_moment(v_bad, 2) > 1e4 * second_moment(v_bad, 1)
    # the identity p(y_j | y_-j) = 1 / E_post[1 / p(y_j | theta)] for a normal mean with a flat prior
    y = np.array([0.3, -0.1, 0.5, 0.2])
    post = stats.norm(y.mean(), s / 2)
    harmonic = 1 / integrate.quad(lambda th: post.pdf(th) / stats.norm.pdf(y[0], th, s), -3, 3)[0]
    direct = stats.norm.pdf(y[0], y[1:].mean(), sqrt(s**2 + s**2 / 3))
    assert harmonic == pytest.approx(direct, rel=1e-6)
