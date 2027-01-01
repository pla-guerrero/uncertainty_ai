"""Every number quoted in solutions/problems_solutions.md and in notes.md, recomputed.

These tests need no lab results. If one fails, the written solution is wrong: fix it and log it
in ERRATA.md.
"""
from math import factorial, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.simulator import Scene, fld_sensitivities

x = Scene().inputs()
c = fld_sensitivities(*x)


def test_notes_table_of_contributions():
    assert np.abs(c) * 0.005 * x == pytest.approx([0.5218, 0.5143, 0.5093, 0.5093], abs=5e-5)
    assert c * x == pytest.approx([104.36, -102.86, -101.86, 101.86], abs=5e-3)


def test_why_prompt_unequal_relative_uncertainties():
    u = abs(c[0] * 0.005 * x[0] + c[1] * 0.006 * x[1])
    assert u == pytest.approx(0.0954, abs=5e-5)
    assert u / 1.5 == pytest.approx(0.064, abs=5e-4)
    assert round(u / 0.0075) == 13


def test_p1_second_order_when_r_is_minus_one():
    rng = np.random.default_rng(0)
    w, z = 0.05, rng.standard_normal(2_000_000)
    y = (1 + w * z) * (1 - w * z)          # x1 = x2 = 1
    assert y.mean() - 1 == pytest.approx(-w**2, rel=0.01)
    assert y.std() == pytest.approx(sqrt(2) * w**2, rel=0.01)


def test_p2():
    ug, ua = 0.02, 0.001
    assert sqrt(ug**2 + ua**2) == pytest.approx(0.020025, abs=1e-6)
    assert ug**2 / (ug**2 + ua**2) == pytest.approx(0.9975, abs=5e-5)
    assert sqrt(2) * ua == pytest.approx(0.00141, abs=5e-6)
    wrong = sqrt(2 * (ug**2 + ua**2))
    assert wrong == pytest.approx(0.0283, abs=5e-5)
    assert wrong / (sqrt(2) * ua) == pytest.approx(20, abs=0.1)


def test_p3_one_over_x():
    rng = np.random.default_rng(1)
    mu, u = 1.0, 0.05
    y = 1 / rng.normal(mu, u, 4_000_000)
    assert y.mean() - 1 / mu == pytest.approx(u**2 / mu**3, rel=0.05)
    # factor 8 = 2 (variance of the quadratic term) + 6 (covariance of linear and cubic terms)
    assert y.var() / (u**2 / mu**4) == pytest.approx(1 + 8 * (u / mu) ** 2, abs=0.002)
    assert abs(y.var() / (u**2 / mu**4) - (1 + 2 * (u / mu) ** 2)) > 0.01
    assert stats.norm.cdf(-10) < 1e-22


def test_p4():
    assert c[1] * x[1] == pytest.approx(-102.86, abs=5e-3)
    u = 0.005 * abs(1.5 + 0.2 * c[1] * x[1])
    assert u == pytest.approx(0.0954, abs=5e-5)
    assert abs(c[1] * x[1]) / 1.5 == pytest.approx(69, abs=0.5)


def test_p5():
    net = 44_900
    uA = 180 / sqrt(20)
    assert uA == pytest.approx(40.2, abs=0.05)
    assert uA / net == pytest.approx(0.000896, abs=5e-7)
    assert 0.5 / sqrt(3) / sqrt(20) == pytest.approx(0.065, abs=5e-4)
    own2 = (uA / net) ** 2 + (1 / net) ** 2
    assert sqrt(0.02**2 + own2) == pytest.approx(0.02002, abs=5e-6)
    assert 0.02**2 / (0.02**2 + own2) == pytest.approx(0.998, abs=5e-4)


def test_p6_polya_urn():
    assert (1 / 2) * (1 / 3) == pytest.approx(1 / 6)
    for n, s in [(2, 1), (5, 2), (7, 7)]:
        integral, _ = integrate.quad(lambda t: t**s * (1 - t) ** (n - s), 0, 1)
        assert integral == pytest.approx(factorial(s) * factorial(n - s) / factorial(n + 1))


def test_p7():
    assert 1 / 2 - 1 / 3 == pytest.approx(1 / 6)
    assert stats.beta(1, 1).var() == pytest.approx(1 / 12)


def test_p8():
    assert 0.95 * sqrt(3) == pytest.approx(1.645, abs=5e-4)
    t = 1 - sqrt(0.05)
    assert t == pytest.approx(0.7764, abs=5e-5)
    assert t * sqrt(6) == pytest.approx(1.902, abs=5e-4)
    assert 1 - (1 - 2 / sqrt(6)) ** 2 == pytest.approx(0.966, abs=5e-4)
    assert 2 / sqrt(3) > 1
