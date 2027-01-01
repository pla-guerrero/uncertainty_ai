"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.10, recomputed."""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])


def test_partial_pooling_numbers():
    for s, B, mean, sd in ((0.10, 0.31, 0.223, 0.083), (0.30, 0.80, 0.10, 0.134)):
        b = s**2 / (s**2 + 0.15**2)
        assert b == pytest.approx(B, abs=0.005)
        assert (1 - b) * 0.30 + b * 0.05 == pytest.approx(mean, abs=0.0005)
        assert sqrt((1 - b) * s**2) == pytest.approx(sd, abs=0.0005)
    assert sqrt(np.mean(S_J**2)) == pytest.approx(0.20, abs=0.002)
    assert sqrt(np.mean(S_J**2 * 0.0225 / (S_J**2 + 0.0225))) == pytest.approx(0.112, abs=0.001)


def test_next_flight():
    pred = sqrt(0.0225 + 0.0625 / 8)
    assert 0.0625 / 8 == pytest.approx(0.0078, abs=0.00005)
    assert pred == pytest.approx(0.174, abs=0.0005)
    assert 103.6 * pred / 100 == pytest.approx(0.18, abs=0.002) and 103.6 * pred / 100 / 1.5 == pytest.approx(0.12, abs=0.001)
    plug = sqrt(0.04 / 8)
    assert plug == pytest.approx(0.071, abs=0.0005)
    assert 103.6 * plug / 100 == pytest.approx(0.073, abs=0.0005) and 103.6 * plug / 100 / 1.5 == pytest.approx(0.049, abs=0.0005)
    assert pred / plug == pytest.approx(2.5, abs=0.05)
    assert stats.chi2.cdf(7 * 0.04 / 0.0625, 7) == pytest.approx(0.28, abs=0.005) and 7 * 0.64 == pytest.approx(4.48)


def test_boundary_by_simulation():
    rng = np.random.default_rng(0)
    y = 0.15 * rng.standard_normal((100_000, 8)) + 0.20 * rng.standard_normal((100_000, 8))
    assert np.mean(y.var(axis=1, ddof=1) < 0.04) == pytest.approx(0.277, abs=0.006)


def test_stein_lemma_and_risk():
    rng = np.random.default_rng(1)
    x = 0.7 + rng.standard_normal(2_000_000)
    assert np.mean((x - 0.7) * np.tanh(x)) == pytest.approx(np.mean(1 - np.tanh(x) ** 2), abs=0.003)
    for p in (3, 10, 50):
        val, _ = integrate.quad(lambda t: stats.chi2.pdf(t, p) / t, 0, np.inf)
        assert val == pytest.approx(1 / (p - 2), rel=1e-6)
        assert p - (p - 2) ** 2 / (p - 2) == 2


def test_james_stein_as_empirical_bayes():
    p, tau2 = 10, 1.0
    B = 1 / (1 + tau2)
    assert p * tau2 / (1 + tau2) == 5 and p - (p - 2) * B == 6 and 2 * B == 1
    rng = np.random.default_rng(2)
    theta = rng.standard_normal((400_000, p))
    x = theta + rng.standard_normal((400_000, p))
    assert np.mean((p - 2) / np.sum(x**2, axis=1)) == pytest.approx(B, abs=0.002)
    js = (1 - (p - 2) / np.sum(x**2, axis=1, keepdims=True)) * x
    assert np.mean(np.sum((js - theta) ** 2, axis=1)) == pytest.approx(6.0, abs=0.03)
    assert np.mean(np.sum(((1 - B) * x - theta) ** 2, axis=1)) == pytest.approx(5.0, abs=0.03)


def test_evidence_and_loo():
    tau2, y1, y2 = 100.0, 1.0, 1.4
    t1 = stats.norm.logpdf(y1, 0, sqrt(1 + tau2))
    v = tau2 / (1 + tau2)
    t2 = stats.norm.logpdf(y2, v * y1, sqrt(1 + v))
    assert (v, 1 + v) == pytest.approx((0.990, 1.990), abs=0.0005)
    assert (t1, t2, t1 + t2) == pytest.approx((-3.231, -1.305, -4.537), abs=0.001)
    joint = stats.multivariate_normal([0, 0], np.eye(2) + tau2).logpdf([y1, y2])
    assert joint == pytest.approx(t1 + t2, abs=1e-9)
    t3 = stats.norm.logpdf(y1, v * y2, sqrt(1 + v))
    assert v * y2 == pytest.approx(1.386, abs=0.0005)
    assert t3 == pytest.approx(-1.300, abs=0.001) and t2 + t3 == pytest.approx(-2.606, abs=0.001)
    assert stats.norm.logpdf(y1, 0, sqrt(1 + 1e4)) == pytest.approx(-5.5, abs=0.05)
    assert stats.norm.logpdf(y1, 0, sqrt(1 + 1e8)) == pytest.approx(-10.1, abs=0.05)
    limit = 2 * stats.norm.logpdf(0.4, 0, sqrt(2))
    big = 1e12 / (1 + 1e12)
    assert stats.norm.logpdf(y2, big * y1, sqrt(1 + big)) + stats.norm.logpdf(y1, big * y2, sqrt(1 + big)) == pytest.approx(limit, abs=1e-6)


def test_stacking_toy():
    p1, p2 = np.array([0.40, 0.40, 0.05, 0.05]), np.array([0.05, 0.05, 0.30, 0.30])
    assert (np.mean(np.log(p1)), np.mean(np.log(p2))) == pytest.approx((-1.956, -2.100), abs=0.0005)
    assert (np.sum(np.log(p1)), np.sum(np.log(p2))) == pytest.approx((-7.824, -8.399), abs=0.0005)
    d = np.sum(np.log(p1)) - np.sum(np.log(p2))
    assert d == pytest.approx(0.575, abs=0.0005)
    assert 1 / (1 + exp(-d)) == pytest.approx(0.64, abs=0.0005) and 1 / (1 + exp(-10 * d)) == pytest.approx(0.997, abs=0.0005)
    best = optimize.minimize_scalar(lambda w: -np.mean(np.log(w * p1 + (1 - w) * p2)), bounds=(0, 1), method="bounded")
    assert best.x == pytest.approx(0.0925 / 0.175, abs=1e-4) and 0.0925 / 0.175 == pytest.approx(0.529, abs=0.0005)
    assert -best.fun == pytest.approx(-1.616, abs=0.0005)


def test_cumulative():
    B = 0.67**2 / (0.67**2 + 0.98**2)
    assert B == pytest.approx(0.32, abs=0.002)
    rem = sqrt(1 - B) * 0.67
    assert rem == pytest.approx(0.55, abs=0.005)
    assert 103.6 * sqrt(2) * 0.0055 == pytest.approx(0.81, abs=0.005)
    assert 103.6 * sqrt(2) * 0.0067 == pytest.approx(0.98, abs=0.005)
    assert 103.6 * sqrt(2) * 0.0098 == pytest.approx(1.44, abs=0.005)
    assert 0.81 / 1.5 == pytest.approx(0.5, abs=0.05)
