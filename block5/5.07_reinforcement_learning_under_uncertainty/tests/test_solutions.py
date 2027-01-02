"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.7, recomputed."""
from math import ceil, log, sqrt

import numpy as np
import pytest
from scipy import integrate, stats


def w1(x, wx, y, wy):
    return stats.wasserstein_distance(x, y, wx, wy)


def test_coin_attains_the_bound():
    # exact law after k backups: 2^k equally spaced atoms; W_1 to U[0, 2] from the quantile functions
    x = np.array([0.0])
    for k in range(8):
        assert np.allclose(np.sort(x), np.arange(2**k) * 2.0 ** (1 - k))
        cell = 2.0 ** (1 - k)
        d = np.mean([integrate.quad(lambda u: abs(u - a), a, a + cell)[0] / cell for a in np.sort(x)])
        assert d == pytest.approx(2.0**-k)
        x = np.concatenate([0.5 * x, 1 + 0.5 * x])
    assert 0.25 / (1 - 0.25) == pytest.approx(1 / 3) == pytest.approx(stats.uniform(0, 2).var())


def test_contraction_on_random_processes():
    rng = np.random.default_rng(0)
    for _ in range(50):
        g, n = rng.uniform(0.1, 0.95), 3
        P, R = rng.dirichlet(np.ones(n), size=n), rng.normal(size=(n, n))
        eta, nu = [[(rng.normal(size=4) * 3, rng.dirichlet(np.ones(4))) for _ in range(n)] for _ in range(2)]
        T = lambda e: [(np.concatenate([R[s, t] + g * e[t][0] for t in range(n)]), np.concatenate([P[s, t] * e[t][1] for t in range(n)])) for s in range(n)]
        before = max(w1(*a, *b) for a, b in zip(eta, nu))
        after = max(w1(*a, *b) for a, b in zip(T(eta), T(nu)))
        assert after <= g * before + 1e-12


def test_control_counterexample():
    g, h = 0.9, [0.5, 0.5]
    for eps in (0.5, 0.1, 0.01):
        assert w1([eps - 1, eps + 1], h, [-eps - 1, -eps + 1], h) == pytest.approx(2 * eps)
        assert w1([g * (eps - 1), g * (eps + 1)], h, [0], [1]) == pytest.approx(g)


def test_variance_recursion_by_simulation():
    rng = np.random.default_rng(1)
    P, R, g = np.array([[0.3, 0.7], [0.6, 0.4]]), np.array([[1.0, -1.0], [0.0, 2.0]]), 0.7
    V = np.linalg.solve(np.eye(2) - g * P, (P * R).sum(1))
    target = R + g * V
    jump = (P * target**2).sum(1) - (P * target).sum(1) ** 2
    var = np.linalg.solve(np.eye(2) - g**2 * P, jump)
    s, G = np.zeros(200_000, int), np.zeros(200_000)
    for t in range(40):
        n = (rng.random(len(s)) > P[s, 0]).astype(int)
        G += g**t * R[s, n]; s = n
    assert (G.mean(), G.var()) == (pytest.approx(V[0], abs=0.02), pytest.approx(var[0], rel=0.02))


def test_common_cause_notes():
    p = stats.beta(9, 3); tot = 0.75 * 0.25
    assert p.mean() == 0.75 and tot == 0.1875
    assert p.var() == pytest.approx(0.0144, abs=5e-5) and tot - p.var() == pytest.approx(0.1731, abs=5e-5)
    assert sqrt((tot - p.var()) / 100 + p.var()) == pytest.approx(0.127, abs=5e-4)
    assert sqrt(tot / 100) == pytest.approx(0.043, abs=5e-4)


def test_trajectory_sampling_notes():
    t, s, H = 0.1, 0.3, 20
    a, b = sqrt(H**2 * t**2 + H * s**2), sqrt(H * t**2 + H * s**2)
    assert (a, b) == (pytest.approx(2.41, abs=0.005), pytest.approx(1.41, abs=0.005))
    assert 2 * stats.norm.cdf(stats.norm.ppf(0.95) * b / a) - 1 == pytest.approx(0.67, abs=0.005)
    assert s**2 / t**2 == pytest.approx(9)


def random_mdp(rng, S=4, A=3):
    return rng.dirichlet(np.ones(S), size=(S, A)), rng.random((S, A))


def value(P, r, pi, g):
    Pp, rp = np.einsum("sa,sat->st", pi, P), (pi * r).sum(1)
    return np.linalg.solve(np.eye(len(r)) - g * Pp, rp), Pp


def test_simulation_identity_and_both_bounds():
    rng, g = np.random.default_rng(2), 0.9
    lam = g / (1 - g)
    for _ in range(30):
        P, r = random_mdp(rng); Ph = np.array([[rng.multinomial(15, P[s, a]) / 15 for a in range(3)] for s in range(4)])
        u, rho = 0.5 * np.abs(P - Ph).sum(-1), rng.dirichlet(np.ones(4))
        allpi = [np.eye(3)[list(c)] for c in np.ndindex(3, 3, 3, 3)]
        J, Jh, E = [], [], []
        for pi in allpi:
            V, _ = value(P, r, pi, g); Vh, Pp = value(Ph, r, pi, g)
            occ = (1 - g) * np.linalg.solve(np.eye(4) - g * Pp.T, rho)
            d = occ[:, None] * pi
            assert rho @ (Vh - V) == pytest.approx(g / (1 - g) * np.sum(d * ((Ph - P) @ V)), abs=1e-9)
            J.append(rho @ V); Jh.append(rho @ Vh); E.append(np.sum(d * u) / (1 - g))
        J, Jh, E = map(np.array, (J, Jh, E))
        assert np.all(np.abs(Jh - J) <= lam * E + 1e-9)
        k = np.argmax(Jh - lam * E); assert np.all(J[k] >= J - 2 * lam * E - 1e-9)
        k = np.argmax(Jh + lam * E); assert J.max() - J[k] <= 2 * lam * E[k] + 1e-9


def test_pessimism_numbers():
    assert 0.95 / 0.05 == pytest.approx(19) and 19 * 0.02 * 20 == pytest.approx(7.6)
    assert 2 * 9 * 0.02 / 0.1 == pytest.approx(3.6) and 2 * 9 * 0.10 / 0.1 == pytest.approx(18)
    u = lambda n: min(1, sqrt(log(10 * (2**5 - 2) / 0.05) / (2 * n)))
    assert u(200) == pytest.approx(0.15, abs=0.005) and u(2) == 1


def test_tv_bound_holds():
    rng = np.random.default_rng(3); p = np.array([0.4, 0.3, 0.2, 0.1]); n, delta = 50, 0.05
    tv = 0.5 * np.abs(rng.multinomial(n, p, 20_000) / n - p).sum(1)
    assert np.mean(tv > sqrt(log((2**4 - 2) / delta) / (2 * n))) <= delta


def test_chain():
    assert 2**9 == 512 and 2 * 9 == 18


def test_cql_fixed_point():
    rng, g, alpha = np.random.default_rng(4), 0.9, 0.7
    for _ in range(20):
        P, r = random_mdp(rng); beta, pi = rng.dirichlet(np.ones(3) * 2, size=4), rng.dirichlet(np.ones(3), size=4)
        V, Pp = value(P, r, pi, g)
        Q = np.zeros((4, 3))
        for _ in range(600):
            Q = r + g * P @ (pi * Q).sum(1) - alpha * (pi / beta - 1)
        chi2 = ((pi - beta) ** 2 / beta).sum(1)
        Vh = (pi * Q).sum(1)
        assert Vh == pytest.approx(V - alpha * np.linalg.solve(np.eye(4) - g * Pp, chi2)) and np.all(Vh <= V + 1e-9)
        # stationarity of the objective of K3
        y = r + g * P @ Vh
        assert np.allclose(alpha * (pi - beta) + beta * (Q - y), 0, atol=1e-8)
    assert 1 - 0.60 / 0.96 == pytest.approx(0.375) and 0.375 / 0.05 == pytest.approx(7.5)


def test_p1():
    assert 0.5 / 0.2 == pytest.approx(2.5)
    v = 0.25 / (1 - 0.64)
    assert v == pytest.approx(0.694, abs=5e-4) and sqrt(v) == pytest.approx(0.833, abs=5e-4)
    k = log(250) / log(1.25)
    assert k == pytest.approx(24.7, abs=0.05) and ceil(k) == 25


def test_p3():
    p = stats.beta(46, 6); m = p.mean(); tot = m * (1 - m)
    assert m == pytest.approx(0.885, abs=5e-4) and tot == pytest.approx(0.1021, abs=5e-5)
    assert p.var() == pytest.approx(0.0019, abs=5e-5) and tot - p.var() == pytest.approx(0.1002, abs=1e-4)
    assert tot / 53 == pytest.approx(p.var())
    assert sqrt((tot - p.var()) / 100 + p.var()) == pytest.approx(0.054, abs=5e-4) and sqrt(tot / 100) == pytest.approx(0.032, abs=5e-4)
    assert (0.2 / 0.05) ** 2 == pytest.approx(16)
    assert sqrt(40**2 * 0.05**2 + 40 * 0.2**2) == pytest.approx(2.37, abs=0.005) and sqrt(40 * 0.05**2 + 40 * 0.2**2) == pytest.approx(1.30, abs=0.005)


def test_p5_p6():
    b, m = np.array([0.9, 0.1]), np.array([0.6, 0.4])
    t = -(m / b - 1)
    assert t == pytest.approx([1 / 3, -3]) and m @ t == pytest.approx(-1) and ((m - b) ** 2 / b).sum() == pytest.approx(1)
    assert t[0] / 0.05 == pytest.approx(6.67, abs=0.005)
    assert (2 / 0.1) ** 2 == pytest.approx(400) and 400 * 0.1 == pytest.approx(40)


def test_cumulative():
    se = 3.79 / stats.t.ppf(0.975, 4)
    assert stats.t.ppf(0.975, 4) == pytest.approx(2.776, abs=5e-4) and se == pytest.approx(1.365, abs=5e-4)
    s = se * sqrt(5); assert s == pytest.approx(3.05, abs=0.005)
    assert 7.85 * s**2 / 4 == pytest.approx(18.3, abs=0.05) and ceil(7.85 * s**2 / 4) == 19
    loss = integrate.quad(lambda y: stats.norm.pdf(y) * (stats.norm.logpdf(y) - stats.norm.logpdf(y, 0, 3)), -12, 12)[0]
    assert loss == pytest.approx(0.654, abs=5e-4) and loss == pytest.approx(log(3) + 1 / 18 - 0.5)
    assert 3 * stats.norm.ppf(0.95) == pytest.approx(4.93, abs=0.005) and 2 * stats.norm.cdf(4.93) - 1 > 0.99999
    assert sqrt(0.0556**2 + 1) == pytest.approx(1.0015, abs=5e-5)
    w = sqrt(0.556**2 + 1) / 10
    assert w == pytest.approx(0.114, abs=5e-4) and 1.0015 / w == pytest.approx(9, abs=0.3)
