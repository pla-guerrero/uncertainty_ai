"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.5, recomputed.

Inputs that are themselves lab results (b2 = 0.00060 and so on) are checked against results.json in test_lab.py.
"""
from math import asin, log, pi, sqrt

import numpy as np
import pytest
from scipy import stats

F = np.array([1.42, 1.60, 1.48])
Y, SIGMA = 1.60, 0.1
B2, VD, VI = 0.00060, 0.00289, 0.00076
cover = lambda ratio: 2 * stats.norm.cdf(1.96 * ratio) - 1


def log_score(m, var):
    return 0.5 * log(2 * pi * var) + (Y - m) ** 2 / (2 * var)


def test_worked_pixel():
    fbar = F.mean()
    amb = np.mean((F - fbar) ** 2)
    assert fbar == pytest.approx(1.50) and np.mean((F - Y) ** 2) == pytest.approx(0.0156)
    assert (F - Y) ** 2 == pytest.approx([0.0324, 0, 0.0144]) and (F - fbar) ** 2 == pytest.approx([0.0064, 0.0100, 0.0004])
    assert amb == pytest.approx(0.0056) and (fbar - Y) ** 2 == pytest.approx(0.0100)
    assert np.mean((F - Y) ** 2) - amb == pytest.approx((fbar - Y) ** 2)
    members = np.mean([log_score(f, SIGMA**2) for f in F])
    assert members == pytest.approx(-0.604, abs=5e-4) and log_score(fbar, SIGMA**2) == pytest.approx(-0.884, abs=5e-4)
    assert members - log_score(fbar, SIGMA**2) == pytest.approx(amb / (2 * SIGMA**2)) and amb / 0.02 == pytest.approx(0.28)
    s2 = F.var(ddof=1)
    assert s2 == pytest.approx(0.0084) and sqrt(0.01 + s2) == pytest.approx(0.136, abs=5e-4)
    assert log_score(fbar, 0.01 + s2) == pytest.approx(-0.807, abs=5e-4)


def test_moment_matched_forecast_is_not_covered_by_jensen():
    assert 0.5 * log(1 + 2) - 1 / 2 == pytest.approx(0.05, abs=0.005)     # 0.049; s2 = 2 sigma^2, ambiguity = sigma^2


def test_ambiguity_identity_and_jensen_for_random_members():
    rng = np.random.default_rng(0)
    for _ in range(50):
        f, w, y = rng.normal(size=6), rng.dirichlet(np.ones(6)), rng.normal()
        fbar = w @ f
        assert (fbar - y) ** 2 == pytest.approx(w @ (f - y) ** 2 - w @ (f - fbar) ** 2)
        p = stats.norm.pdf(y, f, 0.5)
        assert -log(w @ p) <= -(w @ np.log(p)) + 1e-12


def test_bias_variance_covariance_by_simulation():
    rng = np.random.default_rng(1)
    b, sd, si, M, n = 0.3, 0.7, 0.5, 4, 400_000
    f = b + sd * rng.standard_normal((n, 1)) + si * rng.standard_normal((n, M))
    assert np.mean(f.mean(1) ** 2) == pytest.approx(b**2 + sd**2 + si**2 / M, rel=0.01)
    assert np.mean(f.var(1, ddof=1)) == pytest.approx(si**2, rel=0.01)
    vbar, cbar = sd**2 + si**2, sd**2
    assert b**2 + vbar / M + (1 - 1 / M) * cbar == pytest.approx(b**2 + sd**2 + si**2 / M)


def test_numbers_of_the_lab_task():
    mse = lambda M: B2 + VD + VI / M
    assert (mse(1), mse(5), mse(1e12)) == pytest.approx((0.00425, 0.00364, 0.00349), abs=5e-6)
    assert [sqrt(mse(M)) for M in (1, 5, 1e12)] == pytest.approx([0.065, 0.060, 0.059], abs=5e-4)
    assert (sqrt(mse(5)), sqrt(mse(50)), mse(50)) == pytest.approx((0.0603, 0.0592, 0.00351), abs=6e-5)
    assert 1 - sqrt(mse(50) / mse(5)) == pytest.approx(0.02, abs=0.003)
    assert sqrt(VI) == pytest.approx(0.028, abs=5e-4) and sqrt(VI) < 0.5 * sqrt(mse(5))
    need, stated = 0.01 + mse(5), 0.01 + VI
    assert (sqrt(need), sqrt(stated)) == pytest.approx((0.1168, 0.1037), abs=5e-5)
    assert cover(sqrt(stated / need)) == pytest.approx(0.918, abs=5e-4)
    assert 0.5 * log(stated / need) + need / (2 * stated) - 0.5 == pytest.approx(0.015, abs=5e-4)


def test_pool_of_calibrated_forecasts():
    v = asin(1 / 3) / (2 * pi)                       # variance of Phi(A / sqrt 2)
    assert v == pytest.approx(0.0541, abs=5e-5) and v / 2 == pytest.approx(0.0270, abs=5e-5)
    z, w = np.polynomial.hermite_e.hermegauss(80)
    assert (w @ stats.norm.cdf(z / sqrt(2)) ** 2) / w.sum() - 0.25 == pytest.approx(v, abs=1e-6)
    assert 1 + (v / 2) / (v / 2) == 2
    rng = np.random.default_rng(2)                   # M = 3, regression version: Y = sum of three parts, each member knows one
    P = rng.standard_normal((500_000, 3))
    y, pbar = P.sum(1) + rng.standard_normal(500_000), P.mean(1)
    assert np.cov(y, pbar)[0, 1] / pbar.var() == pytest.approx(3, rel=0.01)


def test_sgd_stationary_variance():
    eta, B, N, s2 = 0.05, 25, 150, 0.01
    V = lambda h, c: eta * c / (h * (2 - eta * h))
    rng = np.random.default_rng(3)
    x, h, c = np.zeros(200_000), 5.0, 0.3
    for _ in range(60):
        x = (1 - eta * h) * x - eta * sqrt(c) * rng.standard_normal(x.size)
    assert x.var() == pytest.approx(V(h, c), rel=0.02)
    hs = 2 * B / (eta * (N + B))
    assert hs == pytest.approx(5.7, abs=0.05) and eta * (N + B) == pytest.approx(8.75)
    assert V(hs, hs * s2 / B) == pytest.approx(s2 / (N * hs))
    ratio = {h: V(h, h * s2 / B) / (s2 / (N * h)) for h in (5, 0.05)}
    assert ratio[5] == pytest.approx(0.857, abs=5e-4) and ratio[0.05] == pytest.approx(0.0075, abs=5e-5)
    assert sqrt(ratio[5]) == pytest.approx(0.93, abs=0.005) and sqrt(ratio[0.05]) == pytest.approx(0.087, abs=5e-4)
    eta2 = 2 * B / (0.05 * (N + B))
    assert eta2 == pytest.approx(5.7, abs=0.05) and eta2 * 5 == pytest.approx(29, abs=0.5)


def test_swag_covariance():
    rng = np.random.default_rng(4)
    th = rng.standard_normal((12, 5)) @ rng.standard_normal((5, 5))
    T, D, S = 12, (th - th.mean(0)).T, np.cov(th.T)
    C = 0.5 * np.diag(th.var(0)) + D @ D.T / (2 * (T - 1))
    assert C == pytest.approx(0.5 * (T - 1) / T * np.diag(np.diag(S)) + 0.5 * S)
    assert np.diag(C) == pytest.approx(np.diag(S) * (1 - 1 / (2 * T)))
    C2 = 0.5 * np.eye(2) + 0.5 * np.array([[1, -1], [-1, 1]])
    j, k = np.array([1, 1]), np.array([1, -1])
    assert C2 == pytest.approx(np.array([[1, -0.5], [-0.5, 1]])) and (j @ C2 @ j, k @ C2 @ k) == pytest.approx((1, 3))


def test_last_layer():
    V = 1 / (1 + 150 * 0.5 / 0.01)
    assert 1 / V == pytest.approx(7501) and V == pytest.approx(1.33e-4, abs=5e-7) and sqrt(V) == pytest.approx(0.0115, abs=5e-5)
    assert sqrt(V + 0.16) == pytest.approx(0.40, abs=0.005) and sqrt(V + 0.16) / sqrt(V) == pytest.approx(35, abs=0.5)
    rng = np.random.default_rng(5)                   # Result 6(b) for random features
    for _ in range(20):
        J, j, p1, a = rng.standard_normal((15, 9)), rng.standard_normal(9), 4, rng.uniform(0.1, 5)
        post = lambda A, b: b @ np.linalg.solve(a * np.eye(len(b)) + A.T @ A / 0.04, b)
        assert post(J[:, :p1], j[:p1]) <= post(J, j) + 1e-12 and post(J[:, :p1], j[:p1]) <= j[:p1] @ j[:p1] / a


def test_kronecker_block():
    assert (51 * 50) ** 2 == 6_502_500 and 51 * 50 == 2550 and 51**2 + 50**2 == 5101
    rng = np.random.default_rng(6)
    H, G = rng.standard_normal((30, 4)), np.diag([2.0, 3.0])
    exact = sum(np.kron(np.outer(h, h), G) for h in H)
    assert exact == pytest.approx(30 * np.kron(H.T @ H / 30, G))
    al, ga = np.linalg.eigvalsh(H.T @ H / 30), np.diag(G)
    assert np.linalg.eigvalsh(exact + 0.7 * np.eye(8)) == pytest.approx(np.sort((30 * np.outer(al, ga) + 0.7).ravel()))


def test_cumulative():
    assert 0.02 * 1.5 == pytest.approx(0.03) and sqrt(0.03**2 + 0.028**2) == pytest.approx(0.041, abs=5e-4)
    assert VD / (VD + VI) == pytest.approx(0.79, abs=0.005) and 0.21 / 0.079 == pytest.approx(2.66, abs=0.005)
    sd_in, sd_out = sqrt(0.01 + 0.0666**2), sqrt(0.01 + 0.426**2)
    assert sd_in == pytest.approx(0.120, abs=5e-4) and sd_out == pytest.approx(0.438, abs=5e-4)
    assert cover(0.1 / sd_in) == pytest.approx(0.90, abs=0.005)
    assert cover(0.1 / sd_out) == pytest.approx(0.35, abs=0.005) and cover(sd_in / sd_out) == pytest.approx(0.41, abs=0.005)
