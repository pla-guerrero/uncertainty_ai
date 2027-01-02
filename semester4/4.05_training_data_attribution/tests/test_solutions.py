"""Every analytic number and identity of notes.md and solutions/problems_solutions.md of Week 4.5, recomputed.

Numbers quoted there from the lab are checked in test_lab.py.
"""
import numpy as np
import pytest
from scipy import optimize, stats


def sig(t):
    return 1 / (1 + np.exp(-t))


def fit_logistic(X, y, lam, w):
    th = np.zeros(X.shape[1])
    for _ in range(60):
        q = sig(-y * (X @ th))
        th = th - np.linalg.solve((X * (w * q * (1 - q))[:, None]).T @ X + lam * np.eye(len(th)), -X.T @ (w * q * y) + lam * th)
    return th


def test_result1_derivative_and_newton_step():
    g = np.random.default_rng(0)
    X = g.standard_normal((40, 3))
    y = np.where(g.random(40) < sig(X @ [1, -1, 0.5]), 1.0, -1.0)
    lam, one = 0.7, np.ones(40)
    th = fit_logistic(X, y, lam, one)
    q = sig(-y * (X @ th))
    H = (X * (q * (1 - q))[:, None]).T @ X + lam * np.eye(3)
    G = -(q * y)[:, None] * X
    for i in (0, 7):
        d = 1e-4 * np.eye(40)[i]
        num = (fit_logistic(X, y, lam, one + d) - fit_logistic(X, y, lam, one - d)) / 2e-4
        assert -np.linalg.solve(H, G[i]) == pytest.approx(num, abs=1e-7)
    i, s = 7, q[7] * (1 - q[7])
    step = np.linalg.solve(H - s * np.outer(X[i], X[i]), G[i])
    assert step == pytest.approx(np.linalg.solve(H, G[i]) / (1 - s * X[i] @ np.linalg.solve(H, X[i])))


def test_result1_population_form():
    """IF(z_i) = n U_i, for the mean, by mixing in a point mass."""
    y, eps = np.array([2.0, 4.0, 9.0]), 1e-6
    assert (((1 - eps) * y.mean() + eps * 9.0) - y.mean()) / eps == pytest.approx(3 * (9 - 5) / 3)


def test_result2_sandwich():
    g = np.random.default_rng(1)
    X = np.column_stack([np.ones(30), g.standard_normal(30)])
    y = X @ [1, 2] + g.standard_normal(30) * (1 + np.abs(X[:, 1]))
    K = X.T @ X
    e = y - X @ np.linalg.solve(K, X.T @ y)
    U = (X * e[:, None]) @ np.linalg.inv(K)
    assert U.sum(0) == pytest.approx([0, 0], abs=1e-12)
    A, B = K / 30, (X * e[:, None] ** 2).T @ X / 30
    assert U.T @ U == pytest.approx(np.linalg.inv(A) @ B @ np.linalg.inv(A) / 30)
    W = g.multinomial(30, np.full(30, 1 / 30), size=200_000)
    assert np.cov(W[:, :2].T) == pytest.approx(np.array([[1 - 1 / 30, -1 / 30], [-1 / 30, 1 - 1 / 30]]), abs=0.012)
    Kl = K + 3 * np.eye(2)                                     # with a penalty: sum U = H^-1 grad Omega
    th = np.linalg.solve(Kl, X.T @ y)
    assert ((X * (y - X @ th)[:, None]) @ np.linalg.inv(Kl)).sum(0) == pytest.approx(np.linalg.solve(Kl, 3 * th))


def test_result3_groups_and_gp():
    g = np.random.default_rng(2)
    X, lam, y = g.standard_normal((12, 4)), 0.8, g.standard_normal(12)
    K = X.T @ X + lam * np.eye(4)
    th = np.linalg.solve(K, X.T @ y)
    S, keep = [1, 5, 6], [i for i in range(12) if i not in (1, 5, 6)]
    th_S = np.linalg.solve(X[keep].T @ X[keep] + lam * np.eye(4), X[keep].T @ y[keep])
    H, e = X @ np.linalg.solve(K, X.T), y - X @ th
    assert th - th_S == pytest.approx(np.linalg.solve(K, X[S].T @ np.linalg.solve(np.eye(3) - H[np.ix_(S, S)], e[S])))
    Ky = np.linalg.inv(X @ X.T + lam * np.eye(12))
    assert np.eye(12) - H == pytest.approx(lam * Ky)
    assert Ky @ y / np.diag(Ky) == pytest.approx(e / (1 - np.diag(H)))
    assert (np.diag(H) >= 0).all() and (np.diag(H) < 1).all()


def test_result4_limit_and_sum():
    """(b) the metagradient tends to the influence function; (c) the remainder is of first order in eta at fixed eta*T."""
    g = np.random.default_rng(3)
    X = g.standard_normal((20, 3))
    y = np.where(X[:, 0] + 0.5 * g.standard_normal(20) > 0, 1.0, -1.0)
    lam = 0.5
    hess = lambda th: (X * (sig(-y * (X @ th)) * sig(y * (X @ th)))[:, None]).T @ X + lam * np.eye(3)
    grads = lambda th: -(sig(-y * (X @ th)) * y)[:, None] * X
    th, U = np.zeros(3), np.zeros((20, 3))
    for _ in range(3000):
        G = grads(th)
        U, th = U - 0.1 * (U @ hess(th) + G), th - 0.1 * (G.sum(0) + lam * th)
    assert 0.1 < 2 / np.linalg.eigvalsh(hess(th))[-1]
    assert U == pytest.approx(-grads(th) @ np.linalg.inv(hess(th)), abs=1e-9)

    def remainder(eta, T):
        th, s = np.zeros(3), 0.0
        for _ in range(T):
            step = -eta * (grads(th).sum(0) + lam * th)
            s, th = s + 2 * th @ step, th + step
        return th @ th - s
    assert remainder(0.005, 400) / remainder(0.01, 200) == pytest.approx(0.5, abs=0.03)


def test_p1():
    y = np.array([2.0, 4.0, 9.0])
    U = (y - 5) / 3
    assert U == pytest.approx([-1, -1 / 3, 4 / 3])
    means = np.array([np.delete(y, i).mean() for i in range(3)])
    assert means == pytest.approx([6.5, 5.5, 3]) and 5 - means == pytest.approx([-1.5, -0.5, 2]) and 5 - means == pytest.approx(U / (1 - 1 / 3))
    assert np.sum(U ** 2) == pytest.approx(2.889, abs=5e-4) and y.var(ddof=1) / 3 == pytest.approx(4.333, abs=5e-4)
    assert np.sum(U ** 2) / (y.var(ddof=1) / 3) == pytest.approx(2 / 3)


def test_p3_copies():
    h, e = 0.4, 1.0
    assert (h * e, h * e / (1 - h)) == pytest.approx((0.4, 0.667), abs=4e-4)
    both = h * np.ones(2) @ np.linalg.solve(np.eye(2) - h * np.ones((2, 2)), e * np.ones(2))
    assert (2 * h * e, 2 * h * e / (1 - h), both) == pytest.approx((0.8, 1.333, 4.0), abs=4e-4)
    assert both / (h * e / (1 - h)) == pytest.approx(6) and both / (2 * h * e / (1 - h)) == pytest.approx(3)
    X = np.array([[1.0, 0.3], [1.0, 0.3], [0.2, 1.0], [0.5, -1.0]])          # an actual data set with two copies
    y, Lam = np.array([1.0, 1.0, 0.2, 0.1]), 0.3 * np.eye(2)
    K = X.T @ X + Lam
    th = np.linalg.solve(K, X.T @ y)
    th2 = np.linalg.solve(X[2:].T @ X[2:] + Lam, X[2:].T @ y[2:])
    hh, ee = X[0] @ np.linalg.solve(K, X[0]), 1 - X[0] @ th
    assert X[0] @ (th - th2) == pytest.approx(2 * hh * ee / (1 - 2 * hh))


def test_p4_descent():
    y, eta, T, n = np.array([2.0, 4.0, 9.0]), 1 / 6, 3, 3

    def gd(w):
        th, tr = 0.0, np.zeros(3)
        for _ in range(T):
            tr += eta * (y - th)
            th -= eta * np.sum(w * (th - y))
        return th, tr
    th, tr = gd(np.ones(3))
    num = np.array([(gd(1 + 1e-5 * v)[0] - gd(1 - 1e-5 * v)[0]) / 2e-5 for v in np.eye(3)])
    rho = 1 - eta * n
    exact = (1 - rho ** T) * (y - 5) / n + eta * T * rho ** (T - 1) * 5
    assert exact == pytest.approx(num, abs=1e-8) and th == pytest.approx((1 - rho ** T) * 5) and th == pytest.approx(4.375)
    assert exact == pytest.approx([-0.250, 0.333, 1.792], abs=5e-4) and exact.sum() == pytest.approx(1.875)
    assert tr == pytest.approx(eta * T * (y - 5) + (1 - rho ** T) * 5 / n)
    assert tr == pytest.approx([-0.042, 0.958, 3.458], abs=5e-4) and tr.sum() == pytest.approx(th)
    assert (y - 5) / n == pytest.approx([-1, -0.333, 1.333], abs=5e-4)
    assert eta * T * rho ** (T - 1) * 5 == pytest.approx(0.625)


def test_p5_trak():
    f, l = np.log(0.9 / 0.1), lambda f: np.log1p(np.exp(-f))
    assert l(f) == pytest.approx(-np.log(0.9))
    assert (l(f + 1e-4) - l(f - 1e-4)) / 2e-4 == pytest.approx(-0.1, abs=1e-6)
    assert (l(f + 1e-3) - 2 * l(f) + l(f - 1e-3)) / 1e-6 == pytest.approx(0.09, abs=1e-5)
    g = np.random.default_rng(4)
    Phi = g.standard_normal((6, 6))
    assert Phi @ np.linalg.inv(Phi.T @ Phi) @ Phi.T == pytest.approx(np.eye(6), abs=1e-6)
    rel = lambda c, k=60: np.sqrt((1 + c ** 2) / (k * c ** 2))
    assert (rel(1.0), rel(0.2)) == pytest.approx((0.18, 0.66), abs=0.005)
    a, b = np.array([1.0, 0.0]), np.array([0.2, np.sqrt(0.96)])
    P = g.standard_normal((20_000, 2, 60))
    prod = np.sum(np.einsum("j,rjk->rk", a, P) * np.einsum("j,rjk->rk", b, P), axis=1) / 60
    assert prod.mean() == pytest.approx(0.2, abs=0.005) and prod.std() / 0.2 == pytest.approx(rel(0.2), rel=0.03)


def test_p6_scores():
    rho = np.array([1 / (1 + 2.15 / r) for r in (1, 5, 20)])
    assert rho == pytest.approx([0.317, 0.699, 0.903], abs=6e-4)
    assert np.sqrt(rho) == pytest.approx([0.563, 0.836, 0.950], abs=6e-4)
    assert 0.50 / np.sqrt(rho[1]) == pytest.approx(0.598, abs=5e-4) and 0.598 * np.sqrt(rho[0]) == pytest.approx(0.337, abs=5e-4)
    assert 1 / 0.02 ** 2 + 1 == pytest.approx(2501)
    assert np.sqrt(2) * 0.01 == pytest.approx(0.014, abs=2e-4) and 0.02 / (np.sqrt(2) * 0.01) == pytest.approx(1.4, abs=0.02)
    g = np.random.default_rng(5)
    r = np.array([stats.spearmanr(g.random(100), g.random(100))[0] for _ in range(3000)])
    assert r.std() == pytest.approx(1 / np.sqrt(99), rel=0.05) and 1 / np.sqrt(99) == pytest.approx(0.10, abs=0.001)


def test_section8_ceiling_and_datamodel():
    g = np.random.default_rng(6)
    mu = g.standard_normal(400_000)
    pred, Y = mu + 0.8 * g.standard_normal(mu.size), mu + np.sqrt(2.15 / 5) * g.standard_normal(mu.size)
    assert np.corrcoef(pred, Y)[0, 1] == pytest.approx(np.corrcoef(pred, mu)[0, 1] * np.sqrt(1 / 1.43), abs=0.004)
    masks = np.array([[i >> j & 1 for j in range(4)] for i in range(16)], float)      # exact population, alpha = 0.3
    out = masks @ [1, 2, 0, -1] + 3 * masks[:, 0] * masks[:, 1]
    p = np.prod(np.where(masks == 1, 0.3, 0.7), axis=1)
    X = np.column_stack([np.ones(16), masks])
    beta = np.linalg.solve((X * p[:, None]).T @ X, X.T @ (p * out))[1:]
    cond = lambda j, v: np.average(out[masks[:, j] == v], weights=p[masks[:, j] == v])
    assert beta == pytest.approx([cond(j, 1) - cond(j, 0) for j in range(4)])


def test_section9_self_influence():
    """d(own loss)/d(own weight) = -h e^2 for ridge regression."""
    g = np.random.default_rng(7)
    X, y = g.standard_normal((10, 2)), g.standard_normal(10)

    def own(w0):
        w = np.ones(10)
        w[0] = w0
        th = np.linalg.solve((X * w[:, None]).T @ X + np.eye(2), X.T @ (w * y))
        return 0.5 * (y[0] - X[0] @ th) ** 2, th
    e, h = y[0] - X[0] @ own(1.0)[1], X[0] @ np.linalg.solve(X.T @ X + np.eye(2), X[0])
    assert (own(1 + 1e-5)[0] - own(1 - 1e-5)[0]) / 2e-5 == pytest.approx(-h * e ** 2, abs=1e-8)


def test_worked_example():
    L = np.array([60.0, 90, 120, 150])
    X = np.column_stack([np.ones(4), L])
    y = 306 * L + np.array([0, 0, 0, 10.0])
    K = np.linalg.inv(X.T @ X)
    e = y - X @ K @ X.T @ y
    h = 0.25 + (L - 105) ** 2 / 4500
    assert h == pytest.approx([0.7, 0.3, 0.3, 0.7]) and np.einsum("ij,jk,ik->i", X, K, X) == pytest.approx(h)
    assert e == pytest.approx([2, -1, -4, 3], abs=1e-6)
    infl = (X @ K @ X[3]) * e
    assert infl == pytest.approx([-0.4, -0.1, -1.6, 2.1], abs=1e-6)
    exact = infl / (1 - h)
    assert exact == pytest.approx([-1.33, -0.14, -2.29, 7.0], abs=0.005)
    refit = [X[3] @ (K @ X.T @ y - np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0]) for i in range(4)]
    assert exact == pytest.approx(refit, abs=1e-5)
    assert e / (1 - h) == pytest.approx([6.67, -1.43, -5.71, 10.0], abs=0.005)
    assert np.sqrt(np.sum(infl ** 2)) == pytest.approx(2.67, abs=0.005)
    assert np.sqrt(0.75 * np.sum((exact - exact.mean()) ** 2)) == pytest.approx(6.33, abs=0.005)
    assert np.sqrt(e @ e / 2 * h[3]) == pytest.approx(3.24, abs=0.005)


def test_c1_common_error():
    g = np.random.default_rng(8)
    X, y = np.column_stack([np.ones(15), g.standard_normal((15, 2))]), g.standard_normal(15)
    res = lambda y, P: y - X @ np.linalg.solve(X.T @ X + P, X.T @ y)
    P = np.diag([0, 2.0, 2.0])
    assert res(y + 0.7, P) == pytest.approx(res(y, P)), "offset, intercept unpenalised"
    assert res(1.03 * y, 0 * P) == pytest.approx(1.03 * res(y, 0 * P))


def test_c2_camera():
    g = np.random.default_rng(9)
    y = 2 * g.poisson(50, 20_000).astype(float)
    th = optimize.brentq(lambda t: np.sum(1 - y / t), 50, 200)
    assert th == pytest.approx(y.mean())
    U = -(1 - y / th) / np.sum(y / th ** 2)
    assert U == pytest.approx((y - y.mean()) / len(y))
    assert np.sum(U ** 2) / (y.mean() / len(y)) == pytest.approx(2, abs=0.08)
    assert 2 * stats.norm.cdf(1.96 / np.sqrt(2)) - 1 == pytest.approx(0.834, abs=5e-4)


def test_c3_gp():
    Kinv = np.linalg.inv(np.array([[1.1, 0.9], [0.9, 1.1]]))
    alpha = Kinv @ [1, 0]
    assert alpha == pytest.approx([2.75, -2.25]) and np.diag(Kinv) == pytest.approx([2.75, 2.75])
    assert alpha / np.diag(Kinv) == pytest.approx([1, -0.818], abs=4e-4) and 0.9 / 1.1 == pytest.approx(0.818, abs=4e-4)
    assert 1 - 0.1 * 2.75 == pytest.approx(0.725)
