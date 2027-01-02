"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.1, recomputed,
and every identity derived there checked on random matrices."""
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize

S, ELL, SIG = 0.30, 30.0, 0.05          # worked example: exponential kernel, assumed values


def k_ou(dt, s=S, ell=ELL):
    return s**2 * np.exp(-np.abs(dt) / ell)


def k_se(a, b, s=1.0, ell=1.0):
    return s**2 * np.exp(-0.5 * (np.subtract.outer(a, b) / ell) ** 2)


def random_problem(n=7, m=3, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    x, xs = np.sort(rng.uniform(0, 5, n)), rng.uniform(0, 5, m)
    return x, xs, rng.standard_normal(n), noise


# ---------------------------------------------------------------- notes, section 2

def test_weight_space_equals_function_space():
    rng = np.random.default_rng(1)
    N, M, sig = 9, 4, 0.4
    Phi, Phi_s, y = rng.standard_normal((N, M)), rng.standard_normal((3, M)), rng.standard_normal(N)
    A = rng.standard_normal((M, M))
    V0 = A @ A.T + np.eye(M)
    VN = np.linalg.inv(np.linalg.inv(V0) + Phi.T @ Phi / sig**2)
    mN = VN @ Phi.T @ y / sig**2
    Ky = Phi @ V0 @ Phi.T + sig**2 * np.eye(N)
    ks = Phi_s @ V0 @ Phi.T
    assert VN @ Phi.T / sig**2 == pytest.approx(V0 @ Phi.T @ np.linalg.inv(Ky))           # the push-through identity
    assert VN == pytest.approx(V0 - VN @ Phi.T @ Phi @ V0 / sig**2)
    assert VN == pytest.approx(V0 - V0 @ Phi.T @ np.linalg.inv(Ky) @ Phi @ V0)
    assert Phi_s @ mN == pytest.approx(ks @ np.linalg.solve(Ky, y))
    assert np.einsum("ij,jk,ik->i", Phi_s, VN, Phi_s) == pytest.approx(
        np.einsum("ij,jk,ik->i", Phi_s, V0, Phi_s) - np.einsum("ij,ji->i", ks, np.linalg.solve(Ky, ks.T)))


def test_bumps_give_the_squared_exponential():
    s, ell = 3.5, 1.6
    for x, xp in ((0.3, 0.3), (0.0, 1.0), (-1.2, 2.5)):
        val, _ = integrate.quad(lambda c: exp(-((x - c) ** 2 + (xp - c) ** 2) / ell**2), -40, 40)
        assert s**2 / (ell * sqrt(pi / 2)) * val == pytest.approx(s**2 * exp(-((x - xp) ** 2) / (2 * ell**2)), rel=1e-8)
    assert integrate.quad(lambda u: exp(-2 * u**2 / ell**2), -40, 40)[0] == pytest.approx(ell * sqrt(pi / 2))


# ---------------------------------------------------------------- notes, section 3

def test_conditioning_lemma_by_sampling():
    rng = np.random.default_rng(2)
    A_ = rng.standard_normal((3, 3))
    cov = A_ @ A_.T + 0.5 * np.eye(3)
    mu = np.array([1.0, -2.0, 0.5])
    A, C, B = cov[:1, :1], cov[:1, 1:], cov[1:, 1:]
    x = rng.multivariate_normal(mu, cov, 400_000)
    z = x[:, 0] - x[:, 1:] @ np.linalg.solve(B, C.T).ravel()
    assert np.cov(z, x[:, 1])[0, 1] == pytest.approx(0, abs=0.01) and np.cov(z, x[:, 2])[0, 1] == pytest.approx(0, abs=0.01)
    assert z.var() == pytest.approx((A - C @ np.linalg.solve(B, C.T))[0, 0], rel=0.01)
    assert z.mean() == pytest.approx(mu[0] - (C @ np.linalg.solve(B, mu[1:]))[0], abs=0.01)


# ---------------------------------------------------------------- notes, section 4

def test_kernels_near_the_origin():
    r = 1e-3
    matern52 = (1 + sqrt(5) * r + 5 * r**2 / 3) * exp(-sqrt(5) * r)
    assert (1 - matern52) / r**2 == pytest.approx(5 / 6, rel=1e-3)
    assert (1 - exp(-r**2 / 2)) / r**2 == pytest.approx(1 / 2, rel=1e-3)
    assert (1 - exp(-r)) / r == pytest.approx(1, rel=1e-3)
    # derivative variance -k''(0) for the squared exponential, and the divergence for the exponential kernel
    s, ell, h = 3.5, 1.6, 1e-4
    assert 2 * s**2 * (1 - exp(-(h**2) / (2 * ell**2))) / h**2 == pytest.approx(s**2 / ell**2, rel=1e-4)
    assert s / ell == pytest.approx(2.19, abs=0.005)
    assert 2 * s**2 * (1 - exp(-h / ell)) / h**2 == pytest.approx(2 * s**2 / (ell * h), rel=1e-3)


def test_representer():
    x, _, y, sig = random_problem()
    K = k_se(x, x)
    J = lambda c: np.sum((y - K @ c) ** 2) / sig**2 + c @ K @ c
    alpha = np.linalg.solve(K + sig**2 * np.eye(len(x)), y)
    res = optimize.minimize(J, np.zeros(len(x)), method="BFGS", options=dict(gtol=1e-10))
    assert K @ res.x == pytest.approx(K @ alpha, abs=1e-5) and J(alpha) <= res.fun + 1e-9
    grad = 2 * K @ ((K + sig**2 * np.eye(len(x))) @ alpha - y) / sig**2
    assert grad == pytest.approx(0, abs=1e-9)


# ---------------------------------------------------------------- notes, section 5

def test_marginal_likelihood_gradient_and_stationarity():
    x, _, y, _ = random_problem(n=10, seed=3)
    y = 2.0 * np.sin(x) + 0.3 * np.random.default_rng(4).standard_normal(len(x))

    def lml(p):
        s, ell, sn = np.exp(p)
        Ky = k_se(x, x, s, ell) + sn**2 * np.eye(len(x))
        return -0.5 * y @ np.linalg.solve(Ky, y) - 0.5 * np.linalg.slogdet(Ky)[1] - 0.5 * len(x) * log(2 * pi)

    p = np.log([1.3, 0.8, 0.4])
    s, ell, sn = np.exp(p)
    K = k_se(x, x, s, ell)
    Ky = K + sn**2 * np.eye(len(x))
    alpha = np.linalg.solve(Ky, y)
    W = np.outer(alpha, alpha) - np.linalg.inv(Ky)
    R2 = (np.subtract.outer(x, x) / ell) ** 2
    analytic = 0.5 * np.array([np.sum(W * 2 * K), np.sum(W * K * R2), 2 * sn**2 * np.trace(W)])
    numeric = [(lml(p + h) - lml(p - h)) / 2e-6 for h in 1e-6 * np.eye(3)]
    assert analytic == pytest.approx(numeric, rel=1e-5)

    res = optimize.minimize(lambda q: -lml(q), p, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000))
    s, ell, sn = np.exp(res.x)
    K = k_se(x, x, s, ell)
    Ky = K + sn**2 * np.eye(len(x))
    alpha = np.linalg.solve(Ky, y)
    gamma = np.trace(K @ np.linalg.inv(Ky))
    assert y @ alpha == pytest.approx(len(x), rel=1e-4)                                   # free overall scale
    assert np.sum((y - K @ alpha) ** 2) / (len(x) - gamma) == pytest.approx(sn**2, rel=1e-4)  # free noise
    assert y - K @ alpha == pytest.approx(sn**2 * alpha) and len(x) - gamma == pytest.approx(sn**2 * np.trace(np.linalg.inv(Ky)))
    assert gamma == pytest.approx(np.sum(np.linalg.eigvalsh(K) / (np.linalg.eigvalsh(K) + sn**2)))


def test_link_to_week_1_9_scale_condition():
    rng = np.random.default_rng(5)
    N, M, a, sig = 8, 3, 2.5, 0.6
    Phi, y = rng.standard_normal((N, M)), rng.standard_normal(N)
    K = Phi @ Phi.T / a
    alpha = np.linalg.solve(K + sig**2 * np.eye(N), y)
    mN = np.linalg.solve(a * np.eye(M) + Phi.T @ Phi / sig**2, Phi.T @ y / sig**2)
    assert alpha @ K @ alpha == pytest.approx(a * mN @ mN)
    lam = np.linalg.eigvalsh(Phi.T @ Phi / sig**2)
    assert np.sum(lam / (lam + a)) == pytest.approx(np.trace(K @ np.linalg.inv(K + sig**2 * np.eye(N))))


# ---------------------------------------------------------------- notes, section 6

def test_kriging():
    x, xs, y, sig = random_problem(seed=6)
    K = np.exp(-np.abs(np.subtract.outer(x, x)) / 1.5)
    Ky = K + sig**2 * np.eye(len(x))
    ks = np.exp(-np.abs(xs[0] - x) / 1.5)
    # (a) the GP weights minimise the mean squared error of a linear predictor
    mse = lambda w: 1.0 - 2 * w @ ks + w @ Ky @ w
    w_gp = np.linalg.solve(Ky, ks)
    res = optimize.minimize(mse, np.zeros(len(x)), method="BFGS", options=dict(gtol=1e-12))
    assert res.x == pytest.approx(w_gp, abs=1e-5) and mse(w_gp) == pytest.approx(1.0 - ks @ w_gp)
    # (b) ordinary kriging: bordered system, closed form, and the limit of the kernel k + b^2
    n = len(x)
    sol = np.linalg.solve(np.block([[Ky, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]]), np.append(ks, 1.0))
    w_ok, lam = sol[:n], sol[n]
    u = np.linalg.solve(Ky, np.ones(n))
    assert w_ok.sum() == pytest.approx(1.0)
    assert w_ok == pytest.approx(w_gp + u * (1 - u @ ks) / u.sum())
    assert mse(w_ok) == pytest.approx(1.0 - w_ok @ ks - lam)
    b2 = 50.0                                                    # the two formulas are exact for any b^2
    assert np.linalg.inv(Ky + b2) == pytest.approx(np.linalg.inv(Ky) - b2 * np.outer(u, u) / (1 + b2 * u.sum()), abs=1e-10)
    assert np.linalg.solve(Ky + b2, ks + b2) == pytest.approx(w_gp + u * b2 * (1 - u @ ks) / (1 + b2 * u.sum()), abs=1e-10)
    assert np.linalg.solve(Ky + 1e6, ks + 1e6) == pytest.approx(w_ok, abs=1e-5)     # and the limit is ordinary kriging


def test_markov_recursion_has_the_exponential_covariance():
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0, 100, 6))
    a = np.exp(-np.diff(t) / ELL)
    # covariance of the recursion, built from its linear map of the independent innovations
    n = len(t)
    T = np.zeros((n, n))
    T[0, 0] = S
    for k in range(1, n):
        T[k] = a[k - 1] * T[k - 1]
        T[k, k] = S * sqrt(1 - a[k - 1] ** 2)
    K = k_ou(np.subtract.outer(t, t))
    assert T @ T.T == pytest.approx(K)
    P = np.linalg.inv(K)
    assert np.max(np.abs(np.triu(P, 2))) < 1e-9 * np.max(np.abs(P)), "the precision matrix is tridiagonal"
    assert K[0, 5] == pytest.approx(K[0, 2] * K[2, 5] / S**2)


# ---------------------------------------------------------------- notes, section 8 (worked example)

def test_worked_example():
    Ky = np.array([[S**2 + SIG**2, k_ou(20)], [k_ou(20), S**2 + SIG**2]])
    y = np.array([0.20, -0.10])
    assert k_ou(20) == pytest.approx(0.09 * exp(-2 / 3)) and k_ou(20) == pytest.approx(0.04621, abs=5e-6)
    assert Ky[0, 0] == pytest.approx(0.0925) and np.linalg.det(Ky) == pytest.approx(0.006421, abs=5e-7)
    alpha = np.linalg.solve(Ky, y)
    assert alpha == pytest.approx([3.601, -2.880], abs=5e-4)
    k10 = np.array([k_ou(10), k_ou(10)])
    assert k10[0] == pytest.approx(0.09 * exp(-1 / 3)) and k10[0] == pytest.approx(0.06449, abs=5e-6)
    assert np.linalg.inv(Ky).sum() == pytest.approx(14.42, abs=0.005)
    assert k10 @ alpha == pytest.approx(0.046, abs=0.0005) and 0.06449 * (3.601 - 2.880) == pytest.approx(0.046, abs=0.0005)
    v10 = S**2 - k10 @ np.linalg.solve(Ky, k10)
    assert v10 == pytest.approx(0.0300, abs=5e-5) and 0.09 - 0.06449**2 * 14.42 == pytest.approx(0.0300, abs=5e-5)
    assert sqrt(v10) == pytest.approx(0.173, abs=0.0005) and sqrt(v10) > 0.147
    k40 = np.array([k_ou(40), k_ou(20)])
    assert k40 == pytest.approx([0.02372, 0.04621], abs=5e-6)
    assert k40 @ alpha == pytest.approx(-0.048, abs=0.0005)
    assert sqrt(S**2 - k40 @ np.linalg.solve(Ky, k40)) == pytest.approx(0.259, abs=0.0005)

    def mid_sd(delta):
        K2 = np.array([[S**2 + SIG**2, k_ou(delta)], [k_ou(delta), S**2 + SIG**2]])
        ks = np.array([k_ou(delta / 2)] * 2)
        return sqrt(S**2 - ks @ np.linalg.solve(K2, ks))

    assert optimize.brentq(lambda d: mid_sd(d) - 0.147, 1, 60) == pytest.approx(13.9, abs=0.05)
    after = lambda d: sqrt(S**2 - k_ou(d) ** 2 / (S**2 + SIG**2))
    assert optimize.brentq(lambda d: after(d) - 0.147, 0.1, 60) == pytest.approx(3.7, abs=0.05)

    fit, comp, const = -0.5 * y @ alpha, -0.5 * log(np.linalg.det(Ky)), -log(2 * pi)
    assert (fit, comp, const) == pytest.approx((-0.504, 2.524, -1.838), abs=0.0005)
    assert fit + comp + const == pytest.approx(0.182, abs=0.0005)
    Ki = np.diag(np.diag(Ky))
    indep = -0.5 * y @ np.linalg.solve(Ki, y) - 0.5 * log(np.linalg.det(Ki)) + const
    assert indep == pytest.approx(0.272, abs=0.0005) and indep - (fit + comp + const) == pytest.approx(0.09, abs=0.001)
    assert np.trace((Ky - SIG**2 * np.eye(2)) @ np.linalg.inv(Ky)) == pytest.approx(1.93, abs=0.005)


# ---------------------------------------------------------------- solutions

def test_p1():
    ks = exp(-0.5)
    assert ks == pytest.approx(0.6065, abs=5e-5) and ks / 1.25 == pytest.approx(0.4852, abs=5e-5)
    assert ks / 1.25 * 1.2 == pytest.approx(0.582, abs=0.0005)
    assert ks**2 / 1.25 == pytest.approx(0.2943, abs=5e-5) and 1 - ks**2 / 1.25 == pytest.approx(0.7057, abs=5e-5)
    assert sqrt(1 - ks**2 / 1.25) == pytest.approx(0.840, abs=0.0005)
    Ky = np.array([[1.25, exp(-2)], [exp(-2), 1.25]])
    y = np.array([1.2, 0.4])
    kk = np.array([ks, ks])
    w = np.linalg.solve(Ky, kk)
    assert exp(-2) == pytest.approx(0.1353, abs=5e-5) and 1.25 + exp(-2) == pytest.approx(1.3853, abs=5e-5)
    assert w == pytest.approx([0.4378, 0.4378], abs=5e-5) and w.sum() == pytest.approx(0.876, abs=0.0005)
    assert 1 - w.sum() == pytest.approx(0.124, abs=0.0005)
    assert w @ y == pytest.approx(0.7005, abs=5e-5)
    var = 1 - kk @ w
    assert var == pytest.approx(0.4689, abs=5e-5) and sqrt(var) == pytest.approx(0.685, abs=0.0005)
    assert sqrt(var + 0.25) == pytest.approx(0.848, abs=0.0005)
    assert w @ y < y.mean() == pytest.approx(0.8)


def test_p3c_two_limits():
    y = np.array([0.8, 1.0, 1.2])
    const = -1.5 * log(2 * pi)
    out = {}
    for name, K in (("short", np.eye(3)), ("long", np.ones((3, 3)))):
        Ky = K + 0.04 * np.eye(3)
        out[name] = (-0.5 * y @ np.linalg.solve(Ky, y), -0.5 * np.linalg.slogdet(Ky)[1])
    assert np.sum(y**2) == pytest.approx(3.08) and np.sum((y - 1) ** 2) == pytest.approx(0.08)
    assert out["short"] == pytest.approx((-1.481, -0.059), abs=0.0005) and const == pytest.approx(-2.757, abs=0.0005)
    assert sum(out["short"]) + const == pytest.approx(-4.296, abs=0.0005)
    assert sorted(np.linalg.eigvalsh(np.ones((3, 3)) + 0.04 * np.eye(3))) == pytest.approx([0.04, 0.04, 3.04])
    assert out["long"] == pytest.approx((-1.493, 2.663), abs=0.0005)
    assert -0.5 * (0.08 / 0.04 + 3 / 3.04) == pytest.approx(-1.493, abs=0.0005)
    assert sum(out["long"]) + const == pytest.approx(-1.587, abs=0.0005)
    diff = sum(out["long"]) - sum(out["short"])
    assert diff == pytest.approx(2.709, abs=0.0005) and exp(diff) == pytest.approx(15, abs=0.05)
    assert out["short"][0] > out["long"][0], "the short length-scale fits slightly better"


def test_p4():
    a = exp(-1 / 3)
    assert (a, a**2) == pytest.approx((0.7165, 0.5134), abs=5e-5)
    K = S**2 * np.array([[1, a**2], [a**2, 1]])
    ks = S**2 * a * np.ones(2)
    y = np.array([0.20, -0.10])
    w = np.linalg.solve(K, ks)
    assert w == pytest.approx([a / (1 + a**2)] * 2) and a / (1 + a**2) == pytest.approx(0.4735, abs=5e-5)
    assert w @ y == pytest.approx(0.047, abs=0.0005) and w.sum() == pytest.approx(0.947, abs=0.0005)
    var = S**2 - ks @ w
    assert var == pytest.approx(S**2 * (1 - a**2) / (1 + a**2)) and var == pytest.approx(0.02894, abs=5e-6)
    assert (1 - a**2, 1 + a**2) == pytest.approx((0.4866, 1.5134), abs=5e-5) and sqrt(var) == pytest.approx(0.170, abs=0.0005)
    # conditional independence given the middle point
    t = np.array([0.0, 13.0, 41.0])
    Kt = k_ou(np.subtract.outer(t, t))
    assert Kt[0, 2] - Kt[0, 1] * Kt[1, 2] / Kt[1, 1] == pytest.approx(0, abs=1e-15)
    # ordinary kriging at the mid-point and far away
    sol = np.linalg.solve(np.block([[K, np.ones((2, 1))], [np.ones((1, 2)), np.zeros((1, 1))]]), np.append(ks, 1.0))
    assert sol[:2] == pytest.approx([0.5, 0.5]) and sol[:2] @ y == pytest.approx(0.050)
    assert sol[2] == pytest.approx(-S**2 * (1 - a) ** 2 / 2) and sol[2] == pytest.approx(-0.0036, abs=5e-5)
    var_ok = S**2 - sol[:2] @ ks - sol[2]
    assert var_ok == pytest.approx(S**2 * (1 - a) * (3 - a) / 2) and var_ok == pytest.approx(0.02913, abs=5e-6)
    assert sqrt(var_ok) == pytest.approx(0.171, abs=0.0005)
    far = np.linalg.solve(np.block([[K, np.ones((2, 1))], [np.ones((1, 2)), np.zeros((1, 1))]]), np.array([0.0, 0.0, 1.0]))
    var_far = S**2 - far[2]
    assert -far[2] == pytest.approx(S**2 * (1 + a**2) / 2) and -far[2] == pytest.approx(0.0681, abs=5e-5)
    assert var_far == pytest.approx(0.1581, abs=5e-5) and sqrt(var_far) == pytest.approx(0.398, abs=0.0005)
    # state-space parameters for a step of 20 min
    ak = exp(-20 / 30)
    assert ak == pytest.approx(0.513, abs=0.0005) and 1 - ak**2 == pytest.approx(0.7364, abs=5e-5)
    assert S**2 * (1 - ak**2) == pytest.approx(0.0663, abs=5e-5) and S * sqrt(1 - ak**2) == pytest.approx(0.257, abs=0.0005)


def test_p5_leave_one_out():
    Ky = np.array([[1.25, exp(-2)], [exp(-2), 1.25]])
    y = np.array([1.2, 0.4])
    P = np.linalg.inv(Ky)
    alpha = P @ y
    assert np.linalg.det(Ky) == pytest.approx(1.5442, abs=5e-5) and P[0, 0] == pytest.approx(0.8095, abs=5e-5)
    assert alpha[0] == pytest.approx(0.9363, abs=5e-5)
    assert alpha[0] / P[0, 0] == pytest.approx(1.157, abs=0.0005) and 1 / P[0, 0] == pytest.approx(1.235, abs=0.0005)
    mu = exp(-2) / 1.25 * 0.4
    assert mu == pytest.approx(0.0433, abs=5e-5) and 1.2 - mu == pytest.approx(alpha[0] / P[0, 0])
    assert 1.25 - exp(-4) / 1.25 == pytest.approx(1 / P[0, 0])
    assert (alpha[0] / P[0, 0]) / sqrt(1 / P[0, 0]) == pytest.approx(1.04, abs=0.005)
    # the identities in general, against refitting without each point
    x, _, yv, sig = random_problem(n=8, seed=8)
    Kfull = k_se(x, x) + sig**2 * np.eye(8)
    Pf = np.linalg.inv(Kfull)
    for i in range(8):
        keep = np.arange(8) != i
        mu_i = Kfull[i, keep] @ np.linalg.solve(Kfull[np.ix_(keep, keep)], yv[keep])
        var_i = Kfull[i, i] - Kfull[i, keep] @ np.linalg.solve(Kfull[np.ix_(keep, keep)], Kfull[keep, i])
        assert yv[i] - mu_i == pytest.approx((Pf @ yv)[i] / Pf[i, i]) and var_i == pytest.approx(1 / Pf[i, i])
    # chain rule: the marginal likelihood is the sum of sequential predictive log densities
    seq = 0.0
    for i in range(8):
        mu_i = Kfull[i, :i] @ np.linalg.solve(Kfull[:i, :i], yv[:i]) if i else 0.0
        var_i = Kfull[i, i] - (Kfull[i, :i] @ np.linalg.solve(Kfull[:i, :i], Kfull[:i, i]) if i else 0.0)
        seq += -0.5 * (log(2 * pi * var_i) + (yv[i] - mu_i) ** 2 / var_i)
    assert seq == pytest.approx(-0.5 * yv @ Pf @ yv - 0.5 * np.linalg.slogdet(Kfull)[1] - 4 * log(2 * pi))


def test_p6():
    x = np.linspace(-2, 2, 9)
    d = np.abs(np.subtract.outer(x, x))
    k1, k2 = np.exp(-0.5 * d**2), np.exp(-d)
    eig = lambda K: np.linalg.eigvalsh(K).min()
    assert eig(k1 + k2) > -1e-12 and eig(k1 * k2) > -1e-12 and eig(np.cos(np.subtract.outer(x, x))) > -1e-9
    assert eig(k1 - k2) < -0.01 and np.allclose(np.diag(k1 - k2), 0)
    assert np.linalg.matrix_rank(np.cos(np.subtract.outer(x, x))) == 2
    kap = np.array([40, 8, 1.5, 0.2, 0.02])
    assert kap / (kap + 0.03) == pytest.approx([0.999, 0.996, 0.980, 0.870, 0.400], abs=0.0005)
    assert np.sum(kap / (kap + 0.03)) == pytest.approx(4.25, abs=0.005)
    assert kap / (kap + 3) == pytest.approx([0.930, 0.727, 0.333, 0.063, 0.007], abs=0.0006)
    assert np.sum(kap / (kap + 3)) == pytest.approx(2.06, abs=0.005)


def test_cumulative():
    dFdd, d, F = 254.6, 0.40, 1.5
    assert dFdd * d == pytest.approx(101.8, abs=0.05)
    u = dFdd * d * np.array([0.00015, 0.00044, 0.0015])
    assert u == pytest.approx([0.015, 0.045, 0.153], abs=0.0005)
    assert 100 * u / F == pytest.approx([1.0, 3.0, 10.0], abs=0.25)
    assert 100 * u[2] / F / sqrt(100) == pytest.approx(1.0, abs=0.05), "raw map, plot of 100 independent pixels"
    assert 0.77 * 100 * u[0] / F == pytest.approx(0.8, abs=0.05), "GP map, with the factor 0.77 of the lab"
    assert 0.0015 / 0.00015 == pytest.approx(10)
    sd = sqrt(0.95 * 0.05 / 400)
    assert sd == pytest.approx(0.011, abs=0.0005) and 195 / 400 == pytest.approx(0.4875)
    assert (0.95 - 195 / 400) / sd == pytest.approx(42, abs=0.5)
    assert 0.95**400 == pytest.approx(1.2e-9, rel=0.03)
