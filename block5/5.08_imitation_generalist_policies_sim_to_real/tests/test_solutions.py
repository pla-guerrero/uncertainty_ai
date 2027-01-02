"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.8, recomputed."""
from math import ceil, exp, floor, log, log1p, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

G = 9.81
off_track = lambda T, e: T - (1 - e) * (1 - (1 - e) ** T) / e


def test_two_state_example():
    for T, e in ((100, 0.001), (100, 0.002), (30, 0.03)):
        brute = sum(1 - (1 - e) ** t for t in range(1, T + 1))
        assert off_track(T, e) == pytest.approx(brute)
        bound = e * T * (T + 1) / 2
        assert bound * (1 - e * (T - 1) / 3) <= brute <= bound
    assert sum(t * (t - 1) / 2 for t in range(1, 101)) == 99 * 100 * 101 / 6
    assert off_track(100, 0.001) == pytest.approx(4.89, abs=0.005) and 0.001 * 5050 == pytest.approx(5.05)
    assert off_track(100, 0.002) == pytest.approx(9.46, abs=0.005) and 0.002 * 5050 == pytest.approx(10.1) and 100**2 * 0.002 == pytest.approx(20)
    assert 0.998**100 == pytest.approx(0.8186, abs=5e-5) and 0.998 * 0.1814 / 0.002 == pytest.approx(90.54, abs=0.03)
    assert 1 - 0.999**100 == pytest.approx(0.095, abs=0.0005)


def test_recovering_learner_and_cliff():
    e, T, p, total = 0.002, 100, 0.0, 0.0
    for _ in range(T):
        p = (1 - p) * e + p * e
        assert p == pytest.approx(e)
        total += p
    assert total == pytest.approx(0.2)
    # cliff: performance difference with the learner's own states and Q* - V* = T - t + 1
    pdl = sum((1 - e) ** (t - 1) * e * (T - t + 1) for t in range(1, T + 1))
    assert pdl == pytest.approx(off_track(T, e))


def test_continuous_deviation():
    for rho in (0.9, 1.1):
        e = 0.0
        for _ in range(50):
            e = rho * e + 0.01
        assert e == pytest.approx(0.01 * (1 - rho**50) / (1 - rho))


def test_two_modes():
    p, m = 0.7, 0.24
    mean = p * m - (1 - p) * m
    assert mean == pytest.approx(0.096) and p * (m - mean) ** 2 + (1 - p) * (m + mean) ** 2 == pytest.approx(4 * p * (1 - p) * m**2)
    assert 4 * p * (1 - p) * m**2 == pytest.approx(0.0484, abs=5e-5) and sqrt(0.0484) == pytest.approx(0.22, abs=0.001)
    for t, a_t, mm in ((0.3, 0.4, 1.0), (0.7, -0.2, 0.5)):
        w = stats.norm.pdf(a_t, t * np.array([mm, -mm]), 1 - t)
        assert mm * (w[0] - w[1]) / w.sum() == pytest.approx(mm * np.tanh(t * mm * a_t / (1 - t) ** 2))
    t1, t2 = (3 - sqrt(5)) / 2, (2.25 - sqrt(2.25**2 - 4)) / 2
    assert t1 == pytest.approx(0.382, abs=5e-4) and t1 == pytest.approx((1 - t1) ** 2)
    assert t2 == pytest.approx(0.610, abs=5e-4) and t2 * 0.25 == pytest.approx((1 - t2) ** 2)
    assert 3 * 0.24 == pytest.approx(0.72) and 9 * 0.24 == pytest.approx(2.16)


def test_exact_flow_ends_in_the_modes():
    for eps in (-1.5, -0.1, 0.1, 0.7):
        sol = integrate.solve_ivp(lambda t, a: (np.tanh(t * a / (1 - t) ** 2) - a) / (1 - t), (0, 0.995), [eps], rtol=1e-8, atol=1e-10)
        assert sol.y[0, -1] == pytest.approx(np.sign(eps), abs=0.02)


def test_alarm_arithmetic():
    assert ceil(200 * 0.9 - 1e-9) == 180 and ceil(20 * 0.9 - 1e-9) == 18 and 1 - 18 / 20 == pytest.approx(0.1)
    assert 0.1 - 1 / 20 == pytest.approx(0.05) and ceil(100 * 0.99 - 1e-9) == 99
    assert 1 - 0.9**8 == pytest.approx(0.57, abs=0.005)
    f, d, fa = 0.072, 0.056, 0.107
    alarm = f * d / (f * d + (1 - f) * fa)
    assert alarm == pytest.approx(0.039, abs=5e-4) and alarm < f * (1 - d) / (f * (1 - d) + (1 - f) * (1 - fa)), "section 6: less often than without alarm"
    assert 0.2 * 0.6 + 0.8 * 0.1 == pytest.approx(0.20) and 0.12 / 0.20 == pytest.approx(0.6) and 0.08 / 0.80 == pytest.approx(0.1)
    assert floor(0.1 * 10 + 1e-9) == 1
    rng = np.random.default_rng(0)
    S = rng.exponential(size=(40_000, 20))
    assert np.mean(S[:, 19] > np.sort(S[:, :19], axis=1)[:, 17]) == pytest.approx(0.1, abs=0.006)
    F = rng.exponential(size=(40_000, 10))
    assert np.mean(F[:, 9] < F[:, :9].min(axis=1)) == pytest.approx(0.1, abs=0.006)


def test_push_from_a_cloud():
    rng = np.random.default_rng(1)
    Q = rng.gamma(4, size=200_000)
    v, D = Q.std() / Q.mean(), 1.0
    y = D * Q.mean() / np.mean(Q**2)
    assert sqrt(np.mean((Q * y - D) ** 2)) == pytest.approx(v / sqrt(1 + v**2)) and np.mean(Q * y) == pytest.approx(D / (1 + v**2))
    assert np.mean((Q * y * 1.02 - D) ** 2) > np.mean((Q * y - D) ** 2) < np.mean((Q * y * 0.98 - D) ** 2)
    assert 0.645 / sqrt(1 + 0.645**2) == pytest.approx(0.54, abs=0.005) and 0.067 / sqrt(1 + 0.067**2) == pytest.approx(0.067, abs=5e-4)
    assert 0.645**2 + 1 == pytest.approx(1.416, abs=5e-4)
    # the uniform prior of the lab, analytically: kappa on (0.7, 1.2), mu on (0.1, 0.6), 5 % floor variation
    k2, k4 = (1.2**3 - 0.7**3) / 1.5, (1.2**5 - 0.7**5) / 2.5
    i1, i2 = log(6) / 0.5, (10 - 1 / 0.6) / 0.5
    r = (k2 * i1) ** 2 / (k4 * i2) * exp(0.0025 - 0.005)
    assert sqrt(1 - r) == pytest.approx(0.54, abs=0.005) and sqrt(1 / r - 1) == pytest.approx(0.645, abs=0.001)
    a, b, c = 0.042, 0.064, 0.84
    assert 4 * a**2 + b**2 - 4 * c * a * b == pytest.approx(0.00212, abs=1e-5) and sqrt(0.00212) == pytest.approx(0.046, abs=1e-4)
    assert 4 * a**2 + b**2 == pytest.approx(0.01115, abs=1e-5) and sqrt(0.01115) == pytest.approx(0.106, abs=5e-4)


def dist(v, mu, c): z = c * v / (mu * G); return v**2 / (mu * G) * (z - log1p(z)) / z**2
def mu_eff(v, mu, c): return v**2 / (2 * G * dist(v, mu, c))


def test_drag():
    for v in (0.4, 0.8, 2.63):
        num = integrate.quad(lambda w: w / (0.3 * G + w), 0, v)[0]
        assert dist(v, 0.3, 1.0) == pytest.approx(num)
    assert mu_eff(0.01, 0.3, 1.0) / 0.3 - 1 == pytest.approx(2 / 3 * 0.01 / (0.3 * G), rel=0.01)
    assert (0.4 / (0.3 * G), 0.8 / (0.3 * G)) == pytest.approx((0.136, 0.272), abs=5e-4)
    assert (mu_eff(0.4, 0.3, 1), mu_eff(0.8, 0.3, 1)) == pytest.approx((0.327, 0.353), abs=5e-4)
    assert mu_eff(0.8, 0.3, 1) / mu_eff(0.4, 0.3, 1) - 1 == pytest.approx(0.08, abs=0.002)
    assert dist(0.8, 0.3, 1) == pytest.approx(0.092, abs=5e-4) and 0.8**2 / (2 * 0.3 * G) == pytest.approx(0.109, abs=5e-4)
    v = sqrt(2 * mu_eff(0.8, 0.3, 1) * G)
    assert v == pytest.approx(2.63, abs=0.005) and v / (0.3 * G) == pytest.approx(0.895, abs=5e-4) and dist(v, 0.3, 1) == pytest.approx(0.75, abs=0.005)


def test_cumulative():
    e = 1 - 0.05 ** (1 / 3000)
    assert e == pytest.approx(0.0010, abs=5e-6) and e * 5050 == pytest.approx(5.0, abs=0.05)
    assert 1 - 0.05 ** (1 / 30) == pytest.approx(0.095, abs=5e-4)
    assert stats.binom.sf(8, 40, 0.1) == pytest.approx(0.015, abs=0.001)
    assert stats.betabinom.sf(8, 40, 10, 90) == pytest.approx(0.036, abs=5e-4)
