"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 3.4, recomputed.

Nothing here imports the lab or torch. The lab's data are regenerated from their seed and the kernels are
re-implemented in numpy, so the closed forms are checked against quadrature and Monte Carlo, not against
themselves. The numbers that only the trained networks can give are compared with results.json in the last
tests (skipped if the lab has not been run), with tolerances that cover a change of seed.
"""
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from scipy.special import erf

WEEK = Path(__file__).resolve().parents[1]
S_W, S_B, S_V, SIGMA = 3.0, 1.0, 2.0, 0.2


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------
def k_pre(x, xp):
    return S_B**2 + S_W**2 * np.multiply.outer(x, xp)


def e_phi_phi(k11, k22, k12, act):
    if act == "erf":
        return 2 / pi * np.arcsin(2 * k12 / np.sqrt((1 + 2 * k11) * (1 + 2 * k22)))
    cos = np.clip(k12 / np.sqrt(k11 * k22), -1, 1)
    th = np.arccos(cos)
    return np.sqrt(k11 * k22) * (np.sin(th) + (pi - th) * cos) / (2 * pi)


def e_dphi_dphi(k11, k22, k12, act):
    if act == "erf":
        return 4 / pi / np.sqrt((1 + 2 * k11) * (1 + 2 * k22) - 4 * k12**2)
    return (pi - np.arccos(np.clip(k12 / np.sqrt(k11 * k22), -1, 1))) / (2 * pi)


def nngp(x, xp, act="erf"):
    k11, k22 = (S_B**2 + S_W**2 * x**2)[:, None], (S_B**2 + S_W**2 * xp**2)[None, :]
    return S_V**2 * e_phi_phi(k11, k22, k_pre(x, xp), act)


def ntk(x, xp, act="erf"):
    k11, k22 = (S_B**2 + S_W**2 * x**2)[:, None], (S_B**2 + S_W**2 * xp**2)[None, :]
    return nngp(x, xp, act) + S_V**2 * k_pre(x, xp) * e_dphi_dphi(k11, k22, k_pre(x, xp), act)


def expect_2d(g, k11, k22, k12, n=1601, lim=8.5):
    """E[g(z, z')] for a bivariate normal by the trapezoid rule on a grid of standard normal coordinates."""
    u = np.linspace(-lim, lim, n)
    U1, U2 = np.meshgrid(u, u, indexing="ij")
    a = sqrt(k11)
    b, c = k12 / a, sqrt(k22 - k12**2 / k11)
    w = np.exp(-(U1**2 + U2**2) / 2) / (2 * pi)
    return float(integrate.trapezoid(integrate.trapezoid(g(a * U1, b * U1 + c * U2) * w, u, axis=1), u))


def product_network(y, sigma):
    """MAP, Gauss-Newton covariance and exact posterior moments of f = w v at x = 1, prior N(0, I)."""
    t2 = y - sigma**2
    J = np.full((1, 2), sqrt(t2))
    Sigma = np.linalg.inv(np.eye(2) + J.T @ J / sigma**2)
    g = np.linspace(-9, 9, 3001)
    W, V = np.meshgrid(g, g, indexing="ij")
    logp = -(y - W * V) ** 2 / (2 * sigma**2) - (W**2 + V**2) / 2
    p = np.exp(logp - logp.max())
    p /= p.sum()
    mean = float((p * W * V).sum())
    return t2, J, Sigma, mean, sqrt(float((p * (W * V) ** 2).sum()) - mean**2)


def lab_data():
    rng = np.random.default_rng(34)
    x = np.sort(np.concatenate([rng.uniform(-1.0, -0.3, 10), rng.uniform(0.4, 1.0, 10)]))
    y = np.sin(3 * x) + SIGMA * rng.standard_normal(20)
    return x, y, np.linspace(-2.0, 2.0, 81)


def results():
    from uqcourse.labs import load_results
    try:
        return load_results(WEEK)
    except FileNotFoundError:
        pytest.skip("results.json not found: run the lab first")


# ---------------------------------------------------------------------------------------------------------
# notes section 10 (worked example), problems P1 and P3
# ---------------------------------------------------------------------------------------------------------
def test_worked_example_product_network():
    t2, J, Sigma, mean_exact, sd_exact = product_network(1.25, 0.5)
    assert t2 == pytest.approx(1.0)
    assert Sigma * 9 == pytest.approx(np.array([[5, -4], [-4, 5]]))
    assert np.linalg.eigvalsh(Sigma) == pytest.approx([1 / 9, 1.0])
    assert Sigma @ np.array([1, -1]) == pytest.approx([1, -1]), "the undetermined direction keeps the prior variance"
    assert 2 - np.trace(Sigma) == pytest.approx(8 / 9) and 8 / 9 == pytest.approx(0.89, abs=0.005)
    var_glm = (J @ Sigma @ J.T).item()
    assert var_glm == pytest.approx(2 / 9) and sqrt(var_glm) == pytest.approx(0.47, abs=0.005)
    C = (J @ J.T).item()
    assert C == pytest.approx(2) and C - C**2 / (C + 0.25) == pytest.approx(2 / 9), "function space"
    mean_s = 1 + Sigma[0, 1]
    var_s = 2 / 9 + Sigma[0, 0] * Sigma[1, 1] + Sigma[0, 1] ** 2
    assert mean_s == pytest.approx(5 / 9) and 5 / 9 == pytest.approx(0.56, abs=0.005)
    assert var_s == pytest.approx(2 / 9 + 41 / 81) and var_s == pytest.approx(0.728, abs=0.0005) and sqrt(var_s) == pytest.approx(0.85, abs=0.005)
    d = np.random.default_rng(0).multivariate_normal([0, 0], Sigma, 1_000_000)
    fs = (1 + d[:, 0]) * (1 + d[:, 1])
    assert fs.mean() == pytest.approx(mean_s, abs=0.004) and fs.std() == pytest.approx(sqrt(var_s), abs=0.004)
    assert (mean_exact, sd_exact) == pytest.approx((0.87, 0.51), abs=0.005)
    assert abs(1.0 - mean_exact) < 0.3 * sd_exact and abs(sqrt(var_glm) - sd_exact) < 0.05, "the GLM predictive is close"
    assert sqrt(var_s) / sd_exact == pytest.approx(5 / 3, abs=0.03), "two-thirds wider than the exact posterior"
    assert mean_s / 1.25 == pytest.approx(0.44, abs=0.006), "less than half the observed value"


def test_worked_example_full_hessian_by_finite_differences():
    y, s = 1.25, 0.5
    nlp = lambda th: (y - th[0] * th[1]) ** 2 / (2 * s**2) + th @ th / 2
    th, h = np.array([1.0, 1.0]), 1e-4
    assert optimize.approx_fprime(th, nlp, 1e-7) == pytest.approx([0, 0], abs=1e-5), "(1, 1) is stationary"
    H = np.array([[(nlp(th + h * (ei + ej)) - nlp(th + h * ei) - nlp(th + h * ej) + nlp(th)) / h**2 for ej in np.eye(2)] for ei in np.eye(2)])
    assert H == pytest.approx(np.array([[5, 3], [3, 5]]), abs=1e-3)
    assert np.linalg.eigvalsh(H) == pytest.approx([2, 8], abs=1e-3)
    assert np.linalg.eigvalsh(np.eye(2) + 4 * np.ones((2, 2))) == pytest.approx([1, 9])


def test_p1_and_p3():
    y, s = 3.25, 0.5
    t2, J, Sigma, mean_exact, sd_exact = product_network(y, s)
    assert t2 == pytest.approx(3.0) and sqrt(t2) == pytest.approx(1.732, abs=0.0005)
    assert y**2 / (2 * s**2) == pytest.approx(21.1, abs=0.05) and (y - 3) ** 2 / (2 * s**2) + 3 == pytest.approx(3.1, abs=0.05)
    assert (J.T @ J / s**2) == pytest.approx(12 * np.ones((2, 2)))
    assert Sigma == pytest.approx(np.array([[0.52, -0.48], [-0.48, 0.52]])) and 12 / 25 == 0.48
    assert np.linalg.eigvalsh(Sigma) == pytest.approx([0.04, 1.0])
    assert (J @ Sigma @ J.T).item() == pytest.approx(0.24) and 6 - 36 / 6.25 == pytest.approx(0.24)
    assert 2 - np.trace(Sigma) == pytest.approx(0.96) and sqrt(0.24 + 0.25) == pytest.approx(0.70)
    assert sqrt(0.24) == pytest.approx(0.49, abs=0.005)
    mean_s = 3 + Sigma[0, 1]
    var_s = 3 * (0.52 + 0.52 - 0.96) + 0.52**2 + 0.48**2
    assert mean_s == pytest.approx(2.52) and 0.52**2 + 0.48**2 == pytest.approx(0.5008)
    assert var_s == pytest.approx(0.7408) and sqrt(var_s) == pytest.approx(0.86, abs=0.005)
    d = np.random.default_rng(1).multivariate_normal([0, 0], Sigma, 1_000_000)
    fs = (sqrt(3) + d[:, 0]) * (sqrt(3) + d[:, 1])
    assert fs.mean() == pytest.approx(2.52, abs=0.005) and fs.std() == pytest.approx(0.8607, abs=0.005)
    assert (mean_exact, sd_exact) == pytest.approx((2.96, 0.50), abs=0.005)
    assert (mean_exact - mean_s) / sd_exact == pytest.approx(0.87, abs=0.03), "almost one exact standard deviation"
    assert sqrt(var_s) / sd_exact == pytest.approx(1.7, abs=0.03), "70 % too wide"
    # P3(c): half the trace of Hessian times Sigma
    assert 0.5 * np.trace(np.array([[0, 1], [1, 0]]) @ Sigma) == pytest.approx(-0.48)


# ---------------------------------------------------------------------------------------------------------
# Results 1 and 2 on a small network that is not linear in its weights
# ---------------------------------------------------------------------------------------------------------
def _small_net(theta, x):
    w, b, v = theta[:3], theta[3:6], theta[6:]
    h = np.tanh(np.outer(x, w) + b)
    f = h @ v
    J = np.concatenate([(1 - h**2) * v * x[:, None], (1 - h**2) * v, h], axis=1)
    return f, J


def test_gauss_newton_laplace_is_the_posterior_of_the_linearised_network():
    rng = np.random.default_rng(3)
    x, xs = np.linspace(-1, 1, 8), np.array([-1.6, 0.1, 1.9])
    y = np.sin(2 * x) + 0.1 * rng.standard_normal(8)
    sigma, a, mu0 = 0.1, 2.5, 0.3 * rng.standard_normal(9)
    nlp = lambda th: np.sum((y - _small_net(th, x)[0]) ** 2) / (2 * sigma**2) + a * np.sum((th - mu0) ** 2) / 2
    grad = lambda th: -_small_net(th, x)[1].T @ (y - _small_net(th, x)[0]) / sigma**2 + a * (th - mu0)
    fit = optimize.minimize(nlp, rng.standard_normal(9), jac=grad, method="BFGS", options=dict(gtol=1e-10, maxiter=5000))
    th = fit.x
    assert np.abs(grad(th)).max() < 1e-6
    f_hat, J = _small_net(th, x)
    f_star, Js = _small_net(th, xs)
    Sigma = np.linalg.inv(a * np.eye(9) + J.T @ J / sigma**2)
    # Result 1: Bayesian linear regression with X = J and targets y - f_hat + J theta_hat returns theta_hat
    m_lin = Sigma @ (a * mu0 + J.T @ (y - f_hat + J @ th) / sigma**2)
    assert m_lin == pytest.approx(th, abs=1e-6)
    # Result 2(b): weight space = function space
    C, Cs, Css = J @ J.T / a, Js @ J.T / a, Js @ Js.T / a
    D = C + sigma**2 * np.eye(8)
    assert Sigma == pytest.approx(np.eye(9) / a - J.T @ np.linalg.solve(D, J) / a**2, abs=1e-10)
    assert Js @ Sigma @ Js.T == pytest.approx(Css - Cs @ np.linalg.solve(D, Cs.T), abs=1e-10)
    assert Sigma @ J.T / sigma**2 == pytest.approx(J.T @ np.linalg.inv(D) / a, abs=1e-9)
    # Result 2(c): the GP with prior mean m0 has posterior mean f(x*; theta_hat)
    m0, m0s = f_hat - J @ (th - mu0), f_star - Js @ (th - mu0)
    assert m0s + Cs @ np.linalg.solve(D, y - m0) == pytest.approx(f_star, abs=1e-7)
    # the variance at a training input is below the noise variance; at least P - N directions keep the prior variance
    assert np.all(np.diag(J @ Sigma @ J.T) < sigma**2)
    assert np.sum(np.linalg.eigvalsh(Sigma) > (1 - 1e-9) / a) >= 9 - 8
    assert np.trace(J.T @ J @ Sigma) / sigma**2 == pytest.approx(9 - a * np.trace(Sigma))
    # away from a stationary point the mean of the linearised model is theta - Sigma g
    th2 = th + 0.05 * rng.standard_normal(9)
    f2, J2 = _small_net(th2, x)
    S2 = np.linalg.inv(a * np.eye(9) + J2.T @ J2 / sigma**2)
    assert S2 @ (a * mu0 + J2.T @ (y - f2 + J2 @ th2) / sigma**2) == pytest.approx(th2 - S2 @ grad(th2), abs=1e-9)


# ---------------------------------------------------------------------------------------------------------
# Result 3: NNGP
# ---------------------------------------------------------------------------------------------------------
def test_arc_cosine_and_erf_kernels_against_quadrature():
    relu = lambda z: np.maximum(z, 0.0)
    for x, xp in ((-0.5, 1.0), (0.3, 0.8), (1.2, -1.4)):
        k11, k22, k12 = S_B**2 + S_W**2 * x * x, S_B**2 + S_W**2 * xp * xp, S_B**2 + S_W**2 * x * xp
        assert e_phi_phi(k11, k22, k12, "relu") == pytest.approx(expect_2d(lambda a, b: relu(a) * relu(b), k11, k22, k12), rel=2e-4)
        assert e_phi_phi(k11, k22, k12, "erf") == pytest.approx(expect_2d(lambda a, b: erf(a) * erf(b), k11, k22, k12), abs=2e-5)
        d_erf = lambda z: 2 / sqrt(pi) * np.exp(-z**2)
        assert e_dphi_dphi(k11, k22, k12, "erf") == pytest.approx(expect_2d(lambda a, b: d_erf(a) * d_erf(b), k11, k22, k12), rel=2e-4)
        both_positive = stats.multivariate_normal([0, 0], [[k11, k12], [k12, k22]]).cdf([0, 0])        # P(z < 0, z' < 0) = P(both > 0)
        assert e_dphi_dphi(k11, k22, k12, "relu") == pytest.approx(both_positive, abs=1e-5)
        rho = k12 / sqrt(k11 * k22)
        assert e_dphi_dphi(k11, k22, k12, "relu") == pytest.approx(0.25 + np.arcsin(rho) / (2 * pi))
    # limits quoted in the notes: equal inputs, and uncorrelated pre-activations
    assert e_phi_phi(7.0, 7.0, 7.0, "relu") == pytest.approx(3.5)
    assert e_phi_phi(2.0, 5.0, 0.0, "relu") == pytest.approx(sqrt(10) / (2 * pi)) and sqrt(2 / (2 * pi)) * sqrt(5 / (2 * pi)) == pytest.approx(sqrt(10) / (2 * pi))
    assert e_phi_phi(2.0, 5.0, 0.0, "relu") / sqrt(1.0 * 2.5) == pytest.approx(1 / pi) and 1 / pi == pytest.approx(0.318, abs=0.0005)
    assert e_phi_phi(2.0, 5.0, 0.0, "erf") == 0.0, "an odd activation gives zero"


def test_prior_covariance_is_exact_at_small_width_and_kurtosis():
    rng = np.random.default_rng(5)
    xx = np.array([-0.5, 1.0])
    for act, fn in (("relu", lambda z: np.maximum(z, 0)), ("erf", erf)):
        m, n = 2, 400_000
        w, b, v = rng.standard_normal((3, n, m))
        f = S_V / sqrt(m) * np.einsum("nim,nm->ni", fn(S_W * w[:, None, :] * xx[None, :, None] + S_B * b[:, None, :]), v)
        assert np.cov(f.T) == pytest.approx(nngp(xx, xx, act), rel=0.03, abs=0.03), "two hidden units already have the kernel as covariance"
    assert nngp(np.array([1.0]), np.array([1.0]), "relu").item() == pytest.approx(20.0)
    assert nngp(np.array([-0.5]), np.array([-0.5]), "relu").item() == pytest.approx(6.5)
    # moments of a rectified normal variable, and the excess kurtosis 15 / m
    k = 3.7
    m2 = integrate.quad(lambda z: z**2 * stats.norm.pdf(z, 0, sqrt(k)), 0, np.inf)[0]
    m4 = integrate.quad(lambda z: z**4 * stats.norm.pdf(z, 0, sqrt(k)), 0, np.inf)[0]
    assert (m2, m4) == pytest.approx((k / 2, 3 * k**2 / 2), rel=1e-7)
    assert 3 * m4 / m2**2 - 3 == pytest.approx(15.0, rel=1e-7) and m4 / m2**2 == pytest.approx(6.0)
    assert 15 / 0.1 == pytest.approx(150)
    z, vv = sqrt(k) * rng.standard_normal((2_000_000, 4)), rng.standard_normal((2_000_000, 4))
    f4 = (np.maximum(z, 0) * vv).sum(1) / 2
    assert np.mean(f4**4) / np.mean(f4**2) ** 2 - 3 == pytest.approx(15 / 4, abs=0.25)


# ---------------------------------------------------------------------------------------------------------
# Result 4: NTK
# ---------------------------------------------------------------------------------------------------------
def test_tangent_kernel():
    one = np.array([1.0])
    assert k_pre(one, one).item() == 10 and ntk(one, one, "relu").item() == pytest.approx(40.0)
    xx = np.linspace(-1.5, 1.5, 9)
    assert np.diag(ntk(xx, xx, "relu")) == pytest.approx(2 * np.diag(nngp(xx, xx, "relu")))
    assert np.diag(ntk(xx, xx, "relu")) == pytest.approx(S_V**2 * np.diag(k_pre(xx, xx)))
    for act in ("relu", "erf"):
        assert np.linalg.eigvalsh(ntk(xx, xx, act) - nngp(xx, xx, act)).min() > -1e-9, "Theta - K is positive semi-definite"
    # the expectation of the empirical kernel is Theta at a width of four
    rng = np.random.default_rng(6)
    m, n = 4, 200_000
    for act, fn, dfn in (("relu", lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.0), ("erf", erf, lambda z: 2 / sqrt(pi) * np.exp(-z**2))):
        w, b, v = rng.standard_normal((3, n, m))
        xa, xb = -0.5, 1.0
        za, zb = S_W * w * xa + S_B * b, S_W * w * xb + S_B * b
        emp = S_V**2 / m * (fn(za) * fn(zb) + v**2 * dfn(za) * dfn(zb) * (S_W**2 * xa * xb + S_B**2)).sum(1)
        assert emp.mean() == pytest.approx(ntk(np.array([xa]), np.array([xb]), act).item(), abs=4 * emp.std() / sqrt(n))
        assert emp.std() > 0.3 * abs(emp.mean()), "one network of width four is far from the limit"


# ---------------------------------------------------------------------------------------------------------
# Results 5 and 6 on a random linear model
# ---------------------------------------------------------------------------------------------------------
def test_linearised_training_closed_forms():
    rng = np.random.default_rng(7)
    N, P, sigma = 6, 30, 0.3
    J0, Js = rng.standard_normal((N, P)) / sqrt(P) * 3, rng.standard_normal((4, P)) / sqrt(P) * 3
    y, th0, f0, f0s = rng.standard_normal(N), rng.standard_normal(P), rng.standard_normal(N), rng.standard_normal(4)
    T, Ts = J0 @ J0.T, Js @ J0.T
    # (a) the minimiser of the loss with a pull towards theta_0
    th_star = th0 + np.linalg.solve(np.eye(P) + J0.T @ J0 / sigma**2, J0.T @ (y - f0) / sigma**2)
    loss = lambda th: np.sum((y - f0 - J0 @ (th - th0)) ** 2) / (2 * sigma**2) + np.sum((th - th0) ** 2) / 2
    assert optimize.approx_fprime(th_star, loss, 1e-7) == pytest.approx(np.zeros(P), abs=1e-4)
    assert f0s + Js @ (th_star - th0) == pytest.approx(f0s + Ts @ np.linalg.solve(T + sigma**2 * np.eye(N), y - f0))
    assert y - f0 - J0 @ (th_star - th0) == pytest.approx(sigma**2 * np.linalg.solve(T + sigma**2 * np.eye(N), y - f0))
    # (b) gradient flow
    t_end = 0.7
    sol = integrate.solve_ivp(lambda t, th: J0.T @ (y - f0 - J0 @ (th - th0)), (0, t_end), th0, rtol=1e-10, atol=1e-12)
    lam, U = np.linalg.eigh(T)
    filt = U @ np.diag((1 - np.exp(-lam * t_end)) / lam) @ U.T                   # Theta^-1 (I - exp(-Theta t))
    assert f0s + Js @ (sol.y[:, -1] - th0) == pytest.approx(f0s + Ts @ filt @ (y - f0), abs=1e-7)
    assert y - f0 - J0 @ (sol.y[:, -1] - th0) == pytest.approx(U @ np.diag(np.exp(-lam * t_end)) @ U.T @ (y - f0), abs=1e-7)
    big = U @ np.diag((1 - np.exp(-lam * 1e6)) / lam) @ U.T
    assert Ts @ big @ (y - f0) == pytest.approx(Ts @ np.linalg.solve(T, y - f0)), "t -> infinity is sigma -> 0"
    # P5(c)
    t = log(100) / 10
    assert t == pytest.approx(0.46, abs=0.005) and exp(-0.1 * t) == pytest.approx(0.955, abs=0.0005)


def test_ensemble_covariance_formula_and_sample_then_optimise():
    rng = np.random.default_rng(8)
    # (c) of Result 5 is the covariance of a linear map of f0
    x, y, grid = lab_data()
    xa = np.concatenate([grid[[40, 80, 27]], x])
    K_all, A = nngp(xa, xa), ntk(grid[[40, 80, 27]], x) @ np.linalg.inv(ntk(x, x) + SIGMA**2 * np.eye(20))
    M = np.hstack([np.eye(3), -A])
    Kss, Ks, K = K_all[:3, :3], K_all[:3, 3:], K_all[3:, 3:]
    assert M @ K_all @ M.T == pytest.approx(Kss - A @ Ks.T - Ks @ A.T + A @ K @ A.T)
    # Result 6
    N, P, sigma, a = 5, 4, 0.7, 2.5
    Phi, yy = rng.standard_normal((N, P)), rng.standard_normal(N)
    VN = np.linalg.inv(a * np.eye(P) + Phi.T @ Phi / sigma**2)
    mN = VN @ Phi.T @ yy / sigma**2
    assert VN @ (Phi.T @ Phi / sigma**2 + a * np.eye(P)) @ VN == pytest.approx(VN)
    assert VN - a * VN @ VN == pytest.approx(VN @ (Phi.T @ Phi / sigma**2) @ VN) and np.linalg.eigvalsh(VN - a * VN @ VN).min() > -1e-12
    n = 400_000
    th0, eps = rng.standard_normal((n, P)) / sqrt(a), sigma * rng.standard_normal((n, N))
    members = ((yy + eps) @ Phi / sigma**2 + a * th0) @ VN
    assert members.mean(0) == pytest.approx(mN, abs=0.004) and np.cov(members.T) == pytest.approx(VN, abs=0.003)
    plain = (yy @ Phi / sigma**2 + a * th0) @ VN
    assert plain.mean(0) == pytest.approx(mN, abs=0.004) and np.cov(plain.T) == pytest.approx(a * VN @ VN, abs=0.002)
    # function-space form: a prior draw corrected by the GP update on its own simulated data
    C = Phi @ Phi.T / a
    f_fs = th0[:5] @ Phi.T + (yy + eps[:5] - th0[:5] @ Phi.T) @ np.linalg.solve(C + sigma**2 * np.eye(N), C)
    assert f_fs == pytest.approx(members[:5] @ Phi.T)


def test_p6_scalar_ensemble():
    s2 = 0.2**2
    assert sqrt(s2 / (1 + s2)) == pytest.approx(0.196, abs=0.0005)
    assert s2 / (1 + s2) == pytest.approx(0.038, abs=0.0005)
    assert (s2 / (1 + s2)) / sqrt(s2 / (1 + s2)) == pytest.approx(0.2 / sqrt(1 + s2)) == pytest.approx(0.196, abs=0.0005)
    assert (s2 + s2**2) / (1 + s2) ** 2 == pytest.approx(s2 / (1 + s2))
    rng = np.random.default_rng(9)
    y, th0, eps = 0.8, rng.standard_normal(500_000), 0.2 * rng.standard_normal(500_000)
    members = (y + eps + s2 * th0) / (1 + s2)
    assert members.mean() == pytest.approx(y / (1 + s2), abs=0.002) and members.std() == pytest.approx(0.196, abs=0.002)


# ---------------------------------------------------------------------------------------------------------
# The lab's data: table of notes section 8, and the numbers in the lab's answers
# ---------------------------------------------------------------------------------------------------------
def test_table_of_standard_deviations_on_the_lab_data():
    x, y, grid = lab_data()
    assert (x[0], x[9], x[10], x[-1]) == pytest.approx((-1.00, -0.33, 0.47, 1.00), abs=0.006)
    assert sqrt(np.mean((y - np.sin(3 * x)) ** 2)) == pytest.approx(0.137, abs=0.0005)
    idx = [40, 80]
    inside = [27, 54]
    assert grid[idx + inside] == pytest.approx([0.0, 2.0, -0.65, 0.70])
    T, Tg, Tgg = ntk(x, x), ntk(grid, x), ntk(grid, grid)
    K, Kg, Kgg = nngp(x, x), nngp(grid, x), nngp(grid, grid)
    A = Tg @ np.linalg.inv(T + SIGMA**2 * np.eye(20))
    rows = {
        "ntk": np.sqrt(np.diag(Tgg - A @ Tg.T)),
        "nngp": np.sqrt(np.diag(Kgg - Kg @ np.linalg.solve(K + SIGMA**2 * np.eye(20), Kg.T))),
        "plain": np.sqrt(np.diag(Kgg - A @ Kg.T - Kg @ A.T + A @ K @ A.T)),
        "noise_only": np.sqrt(np.diag(Kgg - A @ Kg.T - Kg @ A.T + A @ K @ A.T + SIGMA**2 * A @ A.T)),
        "function_only": np.sqrt(np.diag(Tgg - A @ Tg.T - Tg @ A.T + A @ T @ A.T)),
    }
    summary = {k: [v[40], v[80], v[inside].mean()] for k, v in rows.items()}
    assert summary["ntk"] == pytest.approx([1.075, 2.251, 0.125], abs=0.0006)
    assert summary["nngp"] == pytest.approx([0.526, 0.410, 0.090], abs=0.0006)
    assert summary["plain"] == pytest.approx([0.481, 0.298, 0.010], abs=0.0006)
    assert (summary["noise_only"][2], summary["noise_only"][1]) == pytest.approx((0.117, 0.72), abs=0.005)
    assert summary["function_only"] == pytest.approx([1.01, 2.15, 0.045], abs=0.005)
    # both changes together give the NTK-GP posterior covariance exactly
    both = Tgg - A @ Tg.T - Tg @ A.T + A @ T @ A.T + SIGMA**2 * A @ A.T
    assert both == pytest.approx(Tgg - A @ Tg.T, abs=1e-9)
    # "twelve times too narrow at the data, more than seven times outside"
    assert summary["ntk"][2] / summary["plain"][2] == pytest.approx(12.3, abs=0.2) and 7 < summary["ntk"][1] / summary["plain"][1] < 8
    # at the training inputs a member deviates by sigma^2 (Theta + sigma^2 I)^-1 f0
    Ax = T @ np.linalg.inv(T + SIGMA**2 * np.eye(20))
    assert np.eye(20) - Ax == pytest.approx(SIGMA**2 * np.linalg.inv(T + SIGMA**2 * np.eye(20)), abs=1e-9)
    # prior sd at the training inputs, and the posterior sds for f(0) quoted as 0.53 and 1.08
    assert np.sqrt(np.diag(K)).mean() == pytest.approx(1.69, abs=0.005)
    assert (summary["nngp"][0], summary["ntk"][0]) == pytest.approx((0.53, 1.08), abs=0.005)


def test_cumulative_problems():
    assert sqrt(0.125**2 + 0.010**2 / 50) == pytest.approx(0.125, abs=0.0005)
    assert sqrt(0.125**2 + 0.010**2) == pytest.approx(0.1254, abs=0.00005)
    rss = 20 * 0.156**2
    assert rss == pytest.approx(0.487, abs=0.0005) and 20 - 3.9 == pytest.approx(16.1)
    assert sqrt(rss / 16.1) == pytest.approx(0.174, abs=0.0005)
    assert rss / 0.04 == pytest.approx(12.2, abs=0.05)
    assert stats.chi2.cdf(rss / 0.04, 16.1) == pytest.approx(0.26, abs=0.005)


# ---------------------------------------------------------------------------------------------------------
# Numbers that only the trained networks give, as quoted in the notes and solutions
# ---------------------------------------------------------------------------------------------------------
def test_quoted_laplace_numbers():
    r = results()
    a1, a2 = r["a1"], r["a2"]
    assert a1["gamma"] == pytest.approx(3.9, abs=0.1) and a1["n_prior_directions"] == 144 and a1["P"] == 150
    assert a1["sd_train"] == pytest.approx(0.087, abs=0.003) and a1["rmse_map"] == pytest.approx(0.156, abs=0.002)
    assert a1["norm2_map"] == pytest.approx(20, abs=1.5)
    assert a1["sd_gap"] == pytest.approx(0.23, abs=0.02)
    assert a2["sd_train_sampled"] == pytest.approx(1.65, abs=0.05) and a2["rmse_train_sampled"] == pytest.approx(0.41, abs=0.03)
    assert a2["sd_train_prior"] == pytest.approx(1.69, abs=0.06)
    assert a2["log_score_glm"] == pytest.approx(0.07, abs=0.02) and a2["log_score_oracle"] == pytest.approx(0.25, abs=0.005)


def test_quoted_wide_network_numbers():
    r = results()
    a5, a6 = r["a5"], r["a6"]
    assert a5["64"]["lin_err"] == pytest.approx(0.20, abs=0.07), "about 20 % at width 64"
    assert a5["4096"]["lin_err"] == pytest.approx(0.01, abs=0.01), "about 1 % at width 4096"
    plain = [a6[k]["plain"] for k in ("sd_gap", "sd_out", "sd_data")]
    randomised = [a6[k]["randomised"] for k in ("sd_gap", "sd_out", "sd_data")]
    assert plain == pytest.approx([0.55, 0.30, 0.011], rel=0.3)
    assert randomised == pytest.approx([0.98, 2.26, 0.115], rel=0.3)
