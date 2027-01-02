"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 3.3, recomputed.

Analytic numbers are recomputed from the formulas, and the five results of the notes are each checked
numerically on a case that is not the one used in the text. The numbers that the notes and the solution
cells of the lab quote from the lab are compared with results.json (and skipped if the lab has not been run).
Those last tests pin the prose to the reference run. If your own notebook passes tests/test_lab.py and
fails only there, your random numbers took a different path; that is not an error in your implementation.
"""
from itertools import product
from math import exp, factorial, log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse.labs import load_results
from uqcourse.simulator import Scene, fld

WEEK = Path(__file__).resolve().parents[1]

# the calibration line of Week 1.9
LEVELS = np.array([60.0, 90.0, 120.0, 150.0])
X_LINE = np.column_stack([np.ones(4), LEVELS])
LAM_LINE = np.diag([1 / 50**2, 1 / 30**2]) + X_LINE.T @ X_LINE / 30**2
V_LINE = np.linalg.inv(LAM_LINE)


# ---------------------------------------------------------------- section 2: priors

def test_prior_over_functions():
    etanh2 = lambda sd: integrate.quad(lambda z: np.tanh(z) ** 2 * stats.norm.pdf(z, 0, sd), -np.inf, np.inf)[0]
    sd_f = lambda x: sqrt(1.0 * etanh2(2 * sqrt(1 + x * x)) + 1.0)
    assert sd_f(0.0) == pytest.approx(1.28, abs=0.005) and sd_f(2.0) == pytest.approx(1.35, abs=0.005)
    # the formula against a direct simulation, and its independence of the width
    rng = np.random.default_rng(0)
    for H in (5, 80):
        a, b = 2 * rng.standard_normal((2, 40_000, H))
        v, c = rng.standard_normal((40_000, H)) / sqrt(H), rng.standard_normal(40_000)
        f = np.sum(v * np.tanh(a * 0.8 + b), axis=1) + c
        assert f.std() == pytest.approx(sd_f(0.8), rel=0.02)
    assert factorial(20) * 2**20 == pytest.approx(2.6e24, rel=0.02)
    # the symmetry itself
    a, b, v = rng.standard_normal((3, 6))
    x = np.linspace(-2, 2, 7)
    net = lambda a, b, v: np.tanh(np.outer(x, a) + b) @ v
    perm, sign = rng.permutation(6), np.array([1, -1, 1, -1, -1, 1])
    assert net(a[perm], b[perm], v[perm]) == pytest.approx(net(a, b, v)) and net(sign * a, sign * b, sign * v) == pytest.approx(net(a, b, v))


# ---------------------------------------------------------------- section 3: Result 1

def softplus(r):
    return np.logaddexp(0.0, r)


def test_result1_gradient_against_finite_differences():
    """A non-linear model with two weights, f = v tanh(a x): pathwise gradient against finite differences with common random numbers."""
    rng = np.random.default_rng(1)
    x = np.array([-1.5, -0.5, 0.7, 1.8])
    y = np.array([-0.9, -0.4, 0.5, 1.1])
    sig, s0 = 0.3, np.array([2.0, 1.5])
    eps = rng.standard_normal((200_000, 2))

    def parts(mu, rho):
        s = softplus(rho)
        th = mu + s * eps
        a, v = th[:, 0], th[:, 1]
        t = np.tanh(np.outer(a, x))
        resid = v[:, None] * t - y
        nll = np.sum(resid**2, axis=1) / (2 * sig**2)
        g = np.column_stack([np.sum(resid * v[:, None] * (1 - t**2) * x, axis=1), np.sum(resid * t, axis=1)]) / sig**2
        return s, th, nll, g

    def F_hat(mu, rho):
        s, th, nll, _ = parts(mu, rho)
        kl = np.sum(np.log(s0 / s) + (s**2 + mu**2) / (2 * s0**2) - 0.5)
        return nll.mean() + kl

    mu, rho = np.array([0.6, 0.9]), np.array([-1.0, -0.5])
    s, th, _, g = parts(mu, rho)
    d_mu = g.mean(0) + mu / s0**2
    d_s = (g * eps).mean(0) + s / s0**2 - 1 / s
    d_rho = d_s / (1 + np.exp(-rho))
    h = 1e-5
    for i in range(2):
        e = np.eye(2)[i] * h
        assert (F_hat(mu + e, rho) - F_hat(mu - e, rho)) / (2 * h) == pytest.approx(d_mu[i], rel=1e-5, abs=1e-6)
        assert (F_hat(mu, rho + e) - F_hat(mu, rho - e)) / (2 * h) == pytest.approx(d_rho[i], rel=1e-5, abs=1e-6)
    # the form of Blundell et al. with sampled log q and log prior has the same expectation
    dphi_dtheta = g + th / s0**2 - eps / s
    blundell_mu = dphi_dtheta + eps / s
    blundell_s = dphi_dtheta * eps + (-1 / s + eps**2 / s)
    se = lambda arr: arr.std(0) / sqrt(len(arr))
    assert np.all(np.abs(blundell_mu.mean(0) - d_mu) < 4 * se(blundell_mu))
    assert np.all(np.abs(blundell_s.mean(0) - d_s) < 4 * se(blundell_s))
    # entropy terms: exact cancellation for mu, exactly -1/s for s, draw by draw
    assert np.allclose(-eps / s + eps / s, 0.0)
    assert np.allclose((-eps / s) * eps + (-1 / s + eps**2 / s), -1 / s)


def test_result1_stationarity_by_steins_lemma():
    """One weight, non-quadratic loss: at the optimum E_q[g] + mu / s0^2 = 0 and 1 / s^2 = E_q[H] + 1 / s0^2."""
    z, wq = np.polynomial.hermite_e.hermegauss(80)
    wq = wq / wq.sum()
    s0 = 1.5
    nll = lambda w: 3.0 * np.log(np.cosh(1.4 * (w - 0.8))) + 0.2 * w**4
    g = lambda w: 3.0 * 1.4 * np.tanh(1.4 * (w - 0.8)) + 0.8 * w**3
    hess = lambda w: 3.0 * 1.4**2 / np.cosh(1.4 * (w - 0.8)) ** 2 + 2.4 * w**2
    F = lambda p: np.sum(wq * nll(p[0] + exp(p[1]) * z)) + log(s0) - p[1] + (exp(2 * p[1]) + p[0] ** 2) / (2 * s0**2) - 0.5
    opt = optimize.minimize(F, [0.0, -1.0], tol=1e-12)
    mu, s = opt.x[0], exp(opt.x[1])
    assert np.sum(wq * g(mu + s * z)) + mu / s0**2 == pytest.approx(0.0, abs=1e-5)
    assert 1 / s**2 == pytest.approx(np.sum(wq * hess(mu + s * z)) + 1 / s0**2, rel=1e-4)
    assert np.sum(wq * z * g(mu + s * z)) == pytest.approx(s * np.sum(wq * hess(mu + s * z)), rel=1e-8)      # Stein's lemma


def test_score_function_against_reparametrised():
    # P3 (b)-(d): exact moments by Gauss-Hermite quadrature
    z, wq = np.polynomial.hermite_e.hermegauss(40)
    wq = wq / wq.sum()
    lam, s, c = 400.0, 0.05, 20.0
    a = lam * s**2 / 2
    assert a == pytest.approx(0.5)
    var = lambda h: np.sum(wq * h**2) - np.sum(wq * h) ** 2
    reparam = var(lam * s * z)
    score = lambda b: var((c - b + a * z**2) * z / s)
    assert reparam == pytest.approx(lam**2 * s**2) and reparam == pytest.approx(400)
    assert score(0.0) == pytest.approx((c**2 + 6 * a * c + 15 * a**2) / s**2) and score(0.0) == pytest.approx(185_500)
    assert (c**2, 6 * a * c, 15 * a**2) == pytest.approx((400, 60, 3.75))
    assert score(0.0) / reparam == pytest.approx(464, abs=0.5)
    assert score(c) == pytest.approx(1500) and score(c) / reparam == pytest.approx(3.75)
    best = optimize.minimize_scalar(score, bounds=(c - 5, c + 5), method="bounded", options=dict(xatol=1e-10))
    assert best.x == pytest.approx(c + 3 * a, abs=1e-4) and best.fun == pytest.approx(600, rel=1e-6) and best.fun / reparam == pytest.approx(1.5, rel=1e-6)
    # P3 (e): D dimensions, by simulation
    rng = np.random.default_rng(3)
    for D in (1, 5, 61):
        e = rng.standard_normal((400_000, D))
        loss = a * np.sum(e**2, axis=1)
        b = a * (D - 1) + 3 * a
        ratio = np.var((loss - b) * e[:, 0] / s) / (lam**2 * s**2)
        assert ratio == pytest.approx((D + 2) / 2, rel=0.04)
    assert (61 + 2) / 2 == 31.5 and (1_000_000 + 2) / 2 == pytest.approx(5e5, rel=1e-5)


def test_p1_one_weight():
    mu, s, eps = 0.5, 0.1, 1.2
    w = mu + s * eps
    g = 400 * w - 320
    assert (w, g) == pytest.approx((0.62, -72.0))
    assert g + mu == pytest.approx(-71.5)
    assert (g * eps, g * eps + s - 1 / s) == pytest.approx((-86.4, -96.3))
    rho = log(exp(s) - 1)
    assert rho == pytest.approx(-2.252, abs=0.0005) and softplus(rho) == pytest.approx(s)
    assert 1 / (1 + exp(-rho)) == pytest.approx(1 - exp(-s)) and 1 - exp(-s) == pytest.approx(0.0952, abs=0.00005)
    assert -96.3 * 0.0952 == pytest.approx(-9.16, abs=0.01)
    assert (401 * mu - 320, 401 * s - 1 / s) == pytest.approx((-119.5, 30.1))
    assert (320 / 401, 401**-0.5) == pytest.approx((0.798, 0.0499), abs=0.0005)
    assert s / 401**-0.5 == pytest.approx(2.0, abs=0.01)


# ---------------------------------------------------------------- section 4: Result 2

def test_result2_function_space_ratios():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((30, 6))
    Lam = A.T @ A + np.diag(rng.uniform(0.1, 1.0, 6))
    D = np.diag(np.diag(Lam))
    C = np.linalg.inv(np.sqrt(D)) @ Lam @ np.linalg.inv(np.sqrt(D))
    c, U = np.linalg.eigh(C)
    assert c.mean() == pytest.approx(1.0) and c.min() < 1 < c.max()
    for k in range(6):
        b = np.sqrt(D) @ U[:, k]
        assert (b @ np.linalg.inv(D) @ b) / (b @ np.linalg.inv(Lam) @ b) == pytest.approx(c[k])
    # the optimum of F for a quadratic potential, numerically
    F = lambda log_s: 0.5 * np.sum(np.diag(Lam) * np.exp(2 * log_s)) - np.sum(log_s)
    s_opt = np.exp(optimize.minimize(F, np.zeros(6), tol=1e-12).x)
    assert s_opt == pytest.approx(np.diag(Lam) ** -0.5, rel=1e-4)
    assert np.all(1 / np.diag(Lam) <= np.diag(np.linalg.inv(Lam)) + 1e-12), "conditional variance never exceeds the marginal"


def test_calibration_line_mean_field():
    assert (LAM_LINE[0, 0], LAM_LINE[1, 1], LAM_LINE[0, 1]) == pytest.approx((0.004844, 54.001, 0.4667), rel=2e-4)
    sd = np.sqrt(np.diag(V_LINE))
    rho = V_LINE[0, 1] / (sd[0] * sd[1])
    assert sd[0] == pytest.approx(35.1, abs=0.05) and sd[1] == pytest.approx(0.332, abs=0.0005) and rho == pytest.approx(-0.912, abs=0.0005)
    s = np.diag(LAM_LINE) ** -0.5
    assert s == pytest.approx([14.37, 0.1361], rel=2e-4) and s[0] == pytest.approx(14.4, abs=0.05) and s[1] == pytest.approx(0.136, abs=0.0005)
    assert s / sd == pytest.approx(sqrt(1 - 0.912**2), abs=0.001) and sqrt(1 - 0.912**2) == pytest.approx(0.41, abs=0.005)
    off = LAM_LINE[0, 1] / sqrt(LAM_LINE[0, 0] * LAM_LINE[1, 1])
    assert off == pytest.approx(0.912, abs=0.0005)
    c = np.linalg.eigvalsh(np.array([[1, off], [off, 1]]))
    assert c == pytest.approx([0.088, 1.912], abs=0.0005)
    exact = lambda L: sqrt(np.array([1, L]) @ V_LINE @ np.array([1, L]))
    mf = lambda L: sqrt(s[0] ** 2 + L**2 * s[1] ** 2)
    assert (mf(105), exact(105)) == pytest.approx((20.3, 14.7), abs=0.05)
    assert mf(105) / exact(105) == pytest.approx(1.38, abs=0.005) and sqrt(1.912) == pytest.approx(1.38, abs=0.005)
    assert (mf(0), exact(0)) == pytest.approx((14.4, 35.1), abs=0.05) and exact(0) / mf(0) == pytest.approx(2.4, abs=0.05)
    assert (mf(300), exact(300)) == pytest.approx((43.3, 69.2), abs=0.05)
    # the pieces quoted in the solution of P2 (d)
    assert (s[0] ** 2, 105**2 * s[1] ** 2) == pytest.approx((206, 204), abs=0.6)
    assert -0.912 * 35.1 * 0.332 == pytest.approx(-10.65, abs=0.03) and V_LINE[0, 1] == pytest.approx(-10.65, abs=0.01)
    assert (V_LINE[0, 0], 2 * 105 * V_LINE[0, 1], 105**2 * V_LINE[1, 1]) == pytest.approx((1232, -2236, 1219), abs=0.6)


# ---------------------------------------------------------------- section 5: Result 3

def langevin_variance(lam, eps, k, c=0.0, T=1.0):
    return (T + eps * c / 4) / (lam * (1 - eps * lam / 4)) * (1 - (1 - eps * lam / 2) ** (2 * k))


def test_result3_langevin_by_simulation():
    rng = np.random.default_rng(5)
    lam, eps, c, T = 3.0, 0.4, 7.0, 0.5
    x = np.zeros(200_000)
    for k in range(1, 13):
        x = (1 - eps * lam / 2) * x - eps / 2 * sqrt(c) * rng.standard_normal(x.size) + sqrt(eps * T) * rng.standard_normal(x.size)
        if k in (2, 5, 12):
            assert x.var() == pytest.approx(langevin_variance(lam, eps, k, c, T), rel=0.02)
    assert langevin_variance(lam, eps, 10_000, c, T) == pytest.approx((T + eps * c / 4) / (lam * (1 - eps * lam / 4)))
    assert 1 - (1 - eps * lam / 2) ** 2 == pytest.approx(eps * lam * (1 - eps * lam / 4))


def test_langevin_numbers():
    assert 1 / (1 - 2 / 4) == 2.0 and 1 / (1 - 0.1 / 4) == pytest.approx(1.026, abs=0.0005)
    # the calibration line: condition numbers and steps
    ev = np.linalg.eigvalsh(LAM_LINE)
    assert ev == pytest.approx([8.1e-4, 54.0], rel=0.005) and ev[1] / ev[0] == pytest.approx(67_000, rel=0.01)
    assert 1 / (0.1 / ev[1] * ev[0]) == pytest.approx(670_000, rel=0.01)
    Xc = np.column_stack([np.ones(4), LEVELS - 105])
    evc = np.linalg.eigvalsh(np.diag([1 / 50**2, 1 / 30**2]) + Xc.T @ Xc / 30**2)
    assert evc == pytest.approx([0.0048, 5.0], rel=0.01) and evc[1] / evc[0] == pytest.approx(1000, rel=0.04)
    assert 1 / (0.1 / evc[1] * evc[0]) == pytest.approx(10_000, rel=0.04)
    # P4
    lmin, lmax = 4.0, 16_000.0
    eps = 2 / lmax
    assert langevin_variance(lmax, eps, 10**6) * lmax == pytest.approx(2.0)
    assert eps * lmin == pytest.approx(0.0005) and (1 - eps * lmin / 2) ** 4000 == pytest.approx(0.368, abs=0.0005)
    assert langevin_variance(lmin, eps, 2000) * lmin == pytest.approx(0.63, abs=0.005)
    assert 1 / (eps * lmin) == pytest.approx(2000) and lmax / lmin / 2 == 2000
    el = 4 * (1 - 1 / 1.05)
    eps_c = el / lmax
    assert el == pytest.approx(0.190, abs=0.0005) and eps_c == pytest.approx(1.19e-5, rel=0.002)
    assert eps_c * lmin == pytest.approx(4.76e-5, rel=0.002) and log(20) == pytest.approx(3.0, abs=0.005)
    steps = log(20) / (eps_c * lmin)
    assert steps == pytest.approx(62_900, rel=0.001)
    assert log(0.05) / (2 * log(1 - eps_c * lmin / 2)) == pytest.approx(steps, rel=1e-4)
    assert steps / (log(20) / (eps * lmin)) == pytest.approx(10, abs=0.6), "ten times longer than with the step of (b)"
    assert (1 + el * 4 / 4, (1 + el * 4 / 4) * 1.05) == pytest.approx((1.190, 1.25), abs=0.001)
    assert (el * 4 / 4) / 0.05 == pytest.approx(4, abs=0.25)
    assert 4 * 0.01 / 100 == pytest.approx(4e-4)


def test_p4_minibatch_noise_by_simulation():
    """Scalar mean model, batches drawn with replacement: stationary variance against (1 + eps lam N / 4B) / (lam (1 - eps lam / 4))."""
    rng = np.random.default_rng(6)
    N, B, sig = 40, 10, 0.5
    y = sig * rng.standard_normal(N)
    y = (y - y.mean()) / y.std() * sig                     # empirical variance exactly sigma^2, so that c = lam N / B exactly
    lam = N / sig**2
    eps = 0.19 / lam
    w = np.full(20_000, y.mean())
    for _ in range(150):
        idx = rng.integers(0, N, (w.size, B))
        grad = (N / B) * np.sum(w[:, None] - y[idx], axis=1) / sig**2
        w = w - eps / 2 * grad + sqrt(eps) * rng.standard_normal(w.size)
    predicted = (1 + eps * lam * N / (4 * B)) / (lam * (1 - eps * lam / 4))
    assert w.var() == pytest.approx(predicted, rel=0.04)
    assert predicted * lam == pytest.approx(1.25, abs=0.005)


# ---------------------------------------------------------------- section 6: Result 4

def test_result4_dropout_by_enumeration():
    rng = np.random.default_rng(7)
    n, M, p = 12, 4, 0.3
    Phi, y, w = rng.standard_normal((n, M)), rng.standard_normal(n), rng.standard_normal(M)
    phi_new = rng.standard_normal(M)
    exp_loss, mean_f, mean_f2 = 0.0, 0.0, 0.0
    for z in product([0, 1], repeat=M):
        z = np.array(z)
        pr = np.prod(np.where(z == 1, 1 - p, p))
        exp_loss += pr * np.sum((y - Phi @ (z * w)) ** 2)
        mean_f += pr * phi_new @ (z * w)
        mean_f2 += pr * (phi_new @ (z * w)) ** 2
    assert exp_loss == pytest.approx(np.sum((y - (1 - p) * Phi @ w) ** 2) + p * (1 - p) * np.sum(w**2 * np.sum(Phi**2, axis=0)))
    assert mean_f == pytest.approx((1 - p) * phi_new @ w)
    assert mean_f2 - mean_f**2 == pytest.approx(p * (1 - p) * np.sum(w**2 * phi_new**2))


def test_p5_dropout_on_one_feature():
    rng = np.random.default_rng(8)
    for N in (20, 2000):
        x = rng.uniform(-1, 1, N)
        y = 0.8 * x + 0.1 * rng.standard_normal(N)
        ols = np.sum(x * y) / np.sum(x * x)
        for p in (0.1, 0.5):
            loss = lambda w: (1 - p) * np.sum((y - w * x) ** 2) + p * np.sum(y**2)
            assert optimize.minimize_scalar(loss).x == pytest.approx(ols, rel=1e-6), "the minimiser is the least-squares estimate, at every N"
    assert (sqrt(0.1 / 0.9), sqrt(0.5 / 0.5)) == pytest.approx((0.33, 1.00), abs=0.005)
    assert 0.1**2 / 4 == pytest.approx(0.0025) and sqrt(0.0025) == pytest.approx(0.05)
    target = 0.0025 / 0.8**2
    assert target == pytest.approx(0.0039, abs=0.00005)
    p_of = lambda t: (1 - sqrt(1 - 4 * t)) / 2
    assert p_of(target) == pytest.approx(0.0039, abs=0.00005) and p_of(target / 10) == pytest.approx(0.00039, abs=0.000005)
    # worked example 3: the gain term of the calibration line
    assert sqrt(0.1 * 0.9) * 306 * 105 == pytest.approx(9600, rel=0.005)
    assert sqrt(np.array([1, 105]) @ V_LINE @ np.array([1, 105])) == pytest.approx(15, abs=0.5)
    assert p_of((15 / (306 * 105)) ** 2) == pytest.approx(2e-7, rel=0.1)


# ---------------------------------------------------------------- section 8: Result 5

def scalar_temperature(tau0, tau_a, sig, K):
    Va = 1 / (1 / tau_a**2 + 1 / sig**2)
    E = Va**2 * (tau0**2 / tau_a**4 + 1 / (K * sig**2))
    return Va, E, E / Va


def test_result5_temperature():
    assert scalar_temperature(1, 1, 1, 4) == pytest.approx((0.5, 0.3125, 0.625))
    Va, E, T = scalar_temperature(1, 3, 1, 1)
    assert (Va, E) == pytest.approx((0.9, 0.82)) and T == pytest.approx(0.91, abs=0.005)
    assert 0.81 * (1 / 81 + 1) == pytest.approx(0.82) and 0.25 * (1 + 0.25) == 0.3125
    assert scalar_temperature(1, 1, 1, 1)[2] == pytest.approx(1.0) and scalar_temperature(2.3, 2.3, 0.7, 1)[2] == pytest.approx(1.0)
    assert scalar_temperature(1, 1, 1e-4, 4)[2] == pytest.approx(0.25, abs=1e-4)
    assert scalar_temperature(1, 3, 1e4, 1)[2] == pytest.approx(1 / 9, abs=1e-4)
    # simulation of the scalar case, and the optimum of the expected log score
    rng = np.random.default_rng(9)
    theta = rng.standard_normal(400_000)
    ybar = theta + rng.standard_normal(400_000) / sqrt(4)
    Va, E, T = scalar_temperature(1, 1, 1, 4)
    err = theta - Va * ybar
    assert err.var() == pytest.approx(E, rel=0.01)
    score = lambda t: 0.5 * log(2 * np.pi * t * Va) + np.mean(err**2) / (2 * t * Va)
    assert optimize.minimize_scalar(score, bounds=(0.05, 3), method="bounded").x == pytest.approx(T, abs=0.01)
    # matrix form: E = V_a if well specified; the identity used in the derivation
    Phi = rng.standard_normal((15, 4))
    V0 = np.diag(rng.uniform(0.5, 2, 4))
    sig = 0.4
    for V0a, K in ((V0, 1), (4 * V0, 1), (V0, 3)):
        P0a = np.linalg.inv(V0a)
        Va_m = np.linalg.inv(P0a + Phi.T @ Phi / sig**2)
        assert np.eye(4) - Va_m @ Phi.T @ Phi / sig**2 == pytest.approx(Va_m @ P0a)
        E_m = Va_m @ (P0a @ V0 @ P0a + Phi.T @ Phi / (K * sig**2)) @ Va_m
        w = rng.standard_normal((100_000, 4)) * np.sqrt(np.diag(V0))
        yb = w @ Phi.T + sig / sqrt(K) * rng.standard_normal((100_000, 15))
        emp = np.cov((w - yb @ Phi @ Va_m / sig**2).T)
        assert emp == pytest.approx(E_m, abs=0.03 * np.abs(E_m).max())
        if K == 1 and V0a is V0:
            assert E_m == pytest.approx(Va_m)


# ---------------------------------------------------------------- cumulative problems

def test_c1_two_forecasts():
    s_wide, s_narrow = 0.36, 0.22
    gap = 1 / s_narrow**2 - 1 / s_wide**2
    assert gap == pytest.approx(12.94, abs=0.01) and log(s_wide / s_narrow) == pytest.approx(0.4925, abs=0.0005)
    e2 = 2 * log(s_wide / s_narrow) / gap
    assert e2 == pytest.approx(0.0761, abs=0.0001) and sqrt(e2) == pytest.approx(0.276, abs=0.0005)
    assert sqrt(e2) / s_wide == pytest.approx(0.75, abs=0.03)
    for e in (0.2, 0.35):
        assert (stats.norm.logpdf(e, 0, s_narrow) > stats.norm.logpdf(e, 0, s_wide)) == (e < sqrt(e2))
    kl = log(s_narrow / s_wide) + s_wide**2 / (2 * s_narrow**2) - 0.5
    assert (log(s_narrow / s_wide), s_wide**2 / (2 * s_narrow**2)) == pytest.approx((-0.492, 1.339), abs=0.001)
    assert kl == pytest.approx(0.35, abs=0.005)
    diff = log(s_narrow / s_wide) + 0.5 * 0.13**2 * gap
    assert 0.13**2 == pytest.approx(0.0169) and diff == pytest.approx(-0.38, abs=0.005)


def test_c2_fixed_width():
    cov = lambda N: 2 * stats.norm.cdf(1.96 * sqrt(N / 40)) - 1
    assert (cov(10), cov(40)) == pytest.approx((0.67, 0.95), abs=0.005) and cov(400) > 0.9999
    assert sqrt(10) == pytest.approx(3.2, abs=0.05)


def test_c3_factorised_budget():
    sc = Scene()
    x0 = np.array(sc.inputs(), dtype=float)                   # L_in, L_out, E_in, E_out
    grad = np.array([(fld(*(x0 + h)) - fld(*(x0 - h))) / 2e-4 for h in np.eye(4) * 1e-4])
    contrib = grad * x0 * 0.005
    rho = 0.95
    C = np.eye(4)
    C[0, 1] = C[1, 0] = C[2, 3] = C[3, 2] = rho                # the structure of Week 1.1: radiances together, irradiances together
    assert sqrt(np.sum(contrib**2)) == pytest.approx(1.03, abs=0.005) and sqrt(contrib @ C @ contrib) == pytest.approx(0.23, abs=0.005)
    factor = np.sqrt(1 / np.diag(np.linalg.inv(C)))
    assert factor == pytest.approx(sqrt(1 - rho**2)) and 1 - rho**2 == pytest.approx(0.0975)
    assert factor[0] == pytest.approx(0.312, abs=0.0005) and 1 / factor[0] == pytest.approx(3.2, abs=0.05)
    u_mf = sqrt(np.sum((contrib * factor) ** 2))
    assert u_mf == pytest.approx(0.32, abs=0.005) and 1.03 * 0.312 == pytest.approx(0.32, abs=0.005)
    assert u_mf / sqrt(contrib @ C @ contrib) == pytest.approx(1.40, abs=0.01)
    a = np.array([0.5, 0.5, 0.0, 0.0]) * 0.5                 # mean of the relative errors of L_in and L_out, in per cent
    exact, mf = sqrt(a @ C @ a), sqrt(np.sum((a * factor) ** 2))
    assert (exact, mf) == pytest.approx((0.494, 0.110), abs=0.0005) and exact == pytest.approx(0.5 * sqrt(1.95 / 2))
    assert exact / mf == pytest.approx(4.5, abs=0.05)
    # the factorised optimum for this normal target, numerically: variances 1 / Lambda_ii
    Lam = np.linalg.inv(C)
    F = lambda log_s: 0.5 * np.sum(np.diag(Lam) * np.exp(2 * log_s)) - np.sum(log_s)
    assert np.exp(optimize.minimize(F, np.zeros(4), tol=1e-12).x) == pytest.approx(factor, rel=1e-4)


# ---------------------------------------------------------------- numbers quoted from the lab

@pytest.fixture(scope="module")
def res():
    try:
        return load_results(WEEK)
    except FileNotFoundError:
        pytest.skip("results.json not found: run the lab first")


def test_lab_numbers_quoted_in_section_3_and_4(res):
    assert res["a2"]["var_ratio"] == pytest.approx(93_000, rel=0.01)
    a1 = res["a1"]
    assert (1 / a1["weight_sd_ratio_max"], 1 / a1["weight_sd_ratio_min"]) == pytest.approx((8, 29), abs=0.5)
    assert (a1["sd_data_mf"], a1["sd_data_exact"]) == pytest.approx((0.047, 0.028), abs=0.0005)
    assert (a1["sd_gap_mf"], a1["sd_gap_exact"]) == pytest.approx((0.043, 0.219), abs=0.0006)
    assert res["r1"]["sd_data_bbb_over_hmc"] == pytest.approx(2.3, abs=0.05) and res["r1"]["sd_gap_bbb_over_hmc"] == pytest.approx(0.58, abs=0.006)
    assert res["a6"]["units_off"] == 14
    # C1 uses the predictive standard deviations in the gap, noise included
    assert sqrt(res["a5"]["sd_gap"] ** 2 + 0.01) == pytest.approx(0.36, abs=0.005) and sqrt(res["a6"]["sd_gap"] ** 2 + 0.01) == pytest.approx(0.22, abs=0.005)
    assert res["a9"]["HMC"]["rmse_gap"] == pytest.approx(0.13, abs=0.005)


def test_lab_numbers_quoted_in_section_5_and_6(res):
    assert res["a3"]["var_ratio_to_exact"][-1] == pytest.approx(1.97, abs=0.005)
    assert res["a1"]["cond"] == pytest.approx(5000, rel=0.01)
    a4 = res["a4"]
    assert a4["exact_shrink_data"] == pytest.approx(2.9, abs=0.05)
    assert (a4["0.1"]["shrink_data"], a4["0.5"]["shrink_data"]) == pytest.approx((0.90, 1.00), abs=0.005)
    ratios = [a4["0.1"]["ratio"], a4["0.5"]["ratio"], res["a7"]["0.1"]["ratio"], res["a7"]["0.5"]["ratio"]]
    assert 1.05 < min(ratios) and max(ratios) < 1.25 and res["a5"]["ratio"] == pytest.approx(9.0, abs=0.05)
    assert (res["a1"]["rms_resid"], a4["0.1"]["rms_resid"]) == pytest.approx((0.11, 0.29), abs=0.005)


def test_lab_numbers_quoted_in_section_7_and_8(res):
    a5, a9 = res["a5"], res["a9"]
    assert a5["rhat_w_max"] == pytest.approx(1.20, abs=0.005) and a5["rhat_f_max"] == pytest.approx(1.011, abs=0.0005)
    assert a5["chain_sd_gap"] == pytest.approx([0.345, 0.347], abs=0.0006)
    assert a9["kl_between_chains"] == pytest.approx(0.007, abs=0.0005)
    assert [a9[k]["kl"] for k in ("SGLD", "BBB", "dropout 0.1", "dropout 0.5")] == pytest.approx([0.04, 0.21, 0.68, 1.50], abs=0.005)
    assert (a9["BBB"]["diff_gap"], a9["BBB"]["diff_gap_se"]) == pytest.approx((-0.25, 0.03), abs=0.005)
    assert a9["n_test_gap"] == 73 and a9["HMC"]["coverage_gap"] == 1.0
    assert a9["sanity_avg_excess_gap"] == pytest.approx(1.29, abs=0.005)
    r2 = res["r2"]
    k4, wide = r2["K = 4 averaged copies"], r2["prior 3x too wide"]
    assert (k4["T_data"], k4["T_gap"], wide["T_data"], wide["T_gap"]) == pytest.approx((0.33, 0.93, 0.93, 0.22), abs=0.006)
    assert (k4["T_best"], wide["T_best"]) == pytest.approx((0.88, 0.23), abs=0.005)
    assert (k4["gain"], wide["gain"]) == pytest.approx((0.0007, 0.074), abs=0.0005)
    assert (r2["scan"]["0.3"]["log_score"], r2["scan"]["1.0"]["log_score"]) == pytest.approx((-0.721, -0.723), abs=0.0006)
    chain_range = max(r2["scan"][T]["chain_worst"] - r2["scan"][T]["chain_best"] for T in ("0.1", "0.3", "1.0", "3.0"))
    assert chain_range > abs(r2["scan"]["0.1"]["log_score"] - r2["scan"]["1.0"]["log_score"])


def test_lab_numbers_quoted_in_the_solution_cells_a3_to_a8(res):
    """The prose of the solved notebook against the reference run (see the note at the top of this file)."""
    a1, a3, a4, a5, a8 = (res[k] for k in ("a1", "a3", "a4", "a5", "a8"))
    assert a3["variance_time_softest"] == pytest.approx(2512, abs=1) and 1 - exp(-2000 / 2512) == pytest.approx(0.55, abs=0.005)
    assert a3["var_ratio_to_exact"][0] == pytest.approx(0.55, abs=0.03)
    assert (a3["sd_data"], a1["sd_data_exact"], a3["sd_gap"], a1["sd_gap_exact"]) == pytest.approx((0.035, 0.028, 0.210, 0.219), abs=0.0006)
    assert a4["exact_shrink_data"] == pytest.approx(2.89, abs=0.005) and sqrt(10) == pytest.approx(3.16, abs=0.005)
    assert (a4["0.1"]["ratio"], a4["0.5"]["ratio"]) == pytest.approx((1.1, 1.1), abs=0.05) and a1["sd_gap_exact"] / a1["sd_data_exact"] == pytest.approx(7.7, abs=0.05)
    assert a4["0.1"]["sd_data"] > a4["0.5"]["sd_data"], "the spread is larger at the smaller rate here"
    assert (a4["0.1"]["rms_resid"], a4["0.5"]["rms_resid"], a1["rms_resid"]) == pytest.approx((0.29, 0.42, 0.11), abs=0.005)
    ref = a5["sd_data"]
    assert (a8["sd_data_short"] / ref, a8["sd_data"] / ref) == pytest.approx((1.12, 1.14), abs=0.005)
    assert (a8["rhat_f_data"], a8["rhat_f_gap"]) == pytest.approx((1.01, 1.3), abs=0.01)
    assert (a8["sd_gap_short"] / a5["sd_gap"], a8["sd_gap"] / a5["sd_gap"]) == pytest.approx((0.66, 0.70), abs=0.01)
    short = np.array(a8["chain_sd_gap_short"])
    assert (short.min(), short.max(), a5["sd_gap"]) == pytest.approx((0.12, 0.25, 0.35), abs=0.005)
    assert (short.min() / a5["sd_gap"], short.max() / a5["sd_gap"]) == pytest.approx((0.35, 0.70), abs=0.005) and short.max() / short.min() == pytest.approx(2.0, abs=0.05)
    assert (short.mean(), np.mean(a8["chain_sd_gap"])) == pytest.approx((0.18, 0.19), abs=0.005)
    assert a8["sd_gap"] > np.sort(a8["chain_sd_gap"])[-2], "the pooled value exceeds most single-chain values"


def test_lab_numbers_quoted_in_the_solution_cells_a9_to_r2(res):
    a5, a6, a7, a8, a9, r1, r2 = (res[k] for k in ("a5", "a6", "a7", "a8", "a9", "r1", "r2"))
    assert (a6["first_layer_sd_off"], a6["first_layer_sd_on"], a6["rms_resid"]) == pytest.approx((0.92, 0.19, 0.097), abs=0.005)
    assert (a6["data_mean"], a6["data_spread"]) == pytest.approx((18.8, 15.0), abs=0.15)
    assert (a7["0.1"]["ratio"], a7["0.5"]["ratio"]) == pytest.approx((1.14, 1.20), abs=0.005)
    assert (a7["0.1"]["rms_resid"], a7["0.5"]["rms_resid"], a5["rms_resid"]) == pytest.approx((0.124, 0.237, 0.088), abs=0.0006)
    assert a8["sd_data"] / a5["sd_data"] == pytest.approx(1.14, abs=0.005)
    assert (a9["SGLD"]["diff_gap"], a9["SGLD"]["diff_gap_se"]) == pytest.approx((-0.10, 0.02), abs=0.005)
    assert a9["BBB"]["crps_gap"] < a9["SGLD"]["crps_gap"] < a9["HMC"]["crps_gap"], "the CRPS agrees with the log score in the gap"
    assert min(a9["BBB"]["log_score_gap"], a9["SGLD"]["log_score_gap"]) == a9["BBB"]["log_score_gap"] < a9["HMC"]["log_score_gap"]
    for k in ("HMC", "BBB", "SGLD"):
        assert 0.115 < a9[k]["rmse_gap"] < 0.135
    assert a9["HMC"]["coverage_gap_ci"] == pytest.approx([0.95, 1.0], abs=0.005)
    assert a5["prior_sd_gap"] == pytest.approx(1.3, abs=0.05) and a9["sanity_avg_excess_data"] == pytest.approx(0.004, abs=0.0005)
    assert (r1["ratio_hmc"], r1["ratio_bbb"], r1["ratio_bbb_seed2"]) == pytest.approx((9.0, 2.3, 2.4), abs=0.05)
    assert abs(r1["neg_elbo"] - r1["neg_elbo_seed2"]) == pytest.approx(1.0, abs=0.1) and r1["rmse_between_seeds"] == pytest.approx(0.033, abs=0.0005)
    assert r1["units_off_seed2"] == a6["units_off"] == 14
    k4, wide, scan = r2["K = 4 averaged copies"], r2["prior 3x too wide"], r2["scan"]
    assert wide["gain"] == pytest.approx(0.07, abs=0.005) and 1 / 4 == 0.25
    assert (scan["1.0"]["log_score"], scan["0.3"]["log_score"]) == pytest.approx((-0.723, -0.721), abs=0.0006)
    for T in ("0.3", "1.0"):
        assert abs(scan[T]["diff_hmc"]) <= scan[T]["diff_hmc_se"], "within one standard error of the reference"
    assert (scan["0.1"]["diff_hmc"], scan["0.1"]["diff_hmc_se"]) == pytest.approx((0.18, 0.07), abs=0.005)
    assert (scan["3.0"]["diff_hmc"], scan["3.0"]["diff_hmc_se"]) == pytest.approx((0.105, 0.010), abs=0.0006)
    ranges = [scan[T]["chain_worst"] - scan[T]["chain_best"] for T in ("0.1", "0.3", "1.0", "3.0")]
    assert (min(ranges), max(ranges)) == pytest.approx((0.26, 0.48), abs=0.005)
    assert scan["0.1"]["log_score"] - scan["1.0"]["log_score"] == pytest.approx(0.19, abs=0.005)
    best = min(scan, key=lambda T: scan[T]["chain_best"])
    assert best == "0.3" and scan[best]["chain_best"] == pytest.approx(-0.89, abs=0.005)
    assert (scan["1.0"]["sd_gap"], scan["3.0"]["kl"], scan["1.0"]["kl"]) == pytest.approx((0.23, 0.03, 0.05), abs=0.005)
