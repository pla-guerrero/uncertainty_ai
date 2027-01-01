"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.5, recomputed."""
from math import sqrt

import numpy as np
import pytest
from scipy import stats

from uqcourse.simulator import Sensor

K, READ, P, FW = 0.5, 4.0, 0.01, 65535.0


def test_notes_worked_example():
    assert READ / K == 8
    assert FW / K == pytest.approx(131_000, rel=0.001)
    assert READ**2 / K == 32
    assert K / P**2 == pytest.approx(5000)
    assert sqrt(FW / K) == pytest.approx(362, abs=0.5)
    assert 1 / sqrt(K / 65_000 + P**2) == pytest.approx(96, abs=0.5)


def test_photon_transfer_relation_by_simulation():
    rng = np.random.default_rng(0)
    nu = 4000.0
    dn = 100 + K * rng.poisson(nu, 1_000_000) + READ * rng.standard_normal(1_000_000)
    S = dn.mean() - 100
    assert S == pytest.approx(K * nu, rel=0.002)
    assert dn.var() == pytest.approx(K * S + READ**2, rel=0.01)


def test_pair_difference_removes_fixed_pattern():
    sensor = Sensor(nonlinearity=0.0, dark_rate=0.0)
    rng = np.random.default_rng(1)
    a, b = sensor.expose(100.0, 0.002, rng, 2)
    S = 1.5e5 * 100 * 0.002
    temporal = K * S + READ**2 + 1 / 12
    assert (a - b).var() / 2 == pytest.approx(temporal, rel=0.05)
    assert a.var() == pytest.approx(temporal + (P * S) ** 2 + 2.0**2, rel=0.08)
    fixed = ((a + b) / 2).var() - (a - b).var() / 4
    assert fixed == pytest.approx((P * S) ** 2 + 2.0**2, rel=0.08)


def test_variance_of_a_variance():
    rng = np.random.default_rng(2)
    n = 200
    v = rng.standard_normal((50_000, n)).var(axis=1, ddof=1)
    assert v.std() == pytest.approx(sqrt(2 / (n - 1)), rel=0.02)


def test_p3():
    v = K * 30_000 + READ**2
    assert v == 15_016
    assert sqrt(v / 1000) == pytest.approx(3.9, abs=0.05)
    assert sqrt(v / 1000) / 30_000 == pytest.approx(0.00013, abs=5e-6)
    assert P * 30_000 == 300
    assert (P * 30_000) / sqrt(v / 1000) == pytest.approx(77, abs=1)


def test_p4():
    u1, u2 = 1000 * sqrt(2 / 999), 10_000 * sqrt(2 / 999)
    assert (u1, u2) == pytest.approx((44.7, 447), rel=0.002)
    assert sqrt(u1**2 + u2**2) / 18_000 == pytest.approx(0.025, abs=5e-4)
    assert sqrt(u1**2 + u2**2) / 18_000 / 0.5 == pytest.approx(0.05, abs=1e-3)
    assert (0.002 * 0.01 * 20_000) ** 2 == pytest.approx(0.16)
    assert 40**2 / 2 == 800 and 800 / 10_000 == 0.08


def test_p5():
    rate = (104.0 - 100.4) / (0.020 - 0.002)
    assert rate == pytest.approx(200)
    assert 100.4 - rate * 0.002 == pytest.approx(100.0)
    assert 100.0 + rate * 0.010 == pytest.approx(102.0)
    assert K * rate * 0.020 == pytest.approx(2.0)
    assert sqrt(18) == pytest.approx(4.2, abs=0.05)


def test_p6():
    m = (16 / 1e-4) ** (1 / 3)
    assert m == pytest.approx(54, abs=0.5)
    av = 16 / m + 0.5 * (0.01 * m) ** 2
    assert av == pytest.approx(0.442, abs=1e-3)
    assert sqrt(av) == pytest.approx(0.66, abs=5e-3)
    assert sqrt(16 / 2000 + 0.5 * (0.01 * 2000) ** 2) == pytest.approx(14, abs=0.2)


def test_c1_c2_c3():
    assert 1e6 / (FW / K) == pytest.approx(7.6, abs=0.05)
    r_in, r_out = sqrt(K / 18_800), sqrt(K / 44_700)
    assert (r_in, r_out) == pytest.approx((0.00516, 0.00334), abs=5e-6)
    uF = sqrt((104.4 * r_in) ** 2 + (102.9 * r_out) ** 2)
    assert uF == pytest.approx(0.64, abs=5e-3)
    assert uF / 1.5 == pytest.approx(0.43, abs=5e-3)
    assert (uF / 0.15) ** 2 == pytest.approx(18.2, abs=0.2)
    assert (104.4 * r_in) ** 2 / uF**2 == pytest.approx(0.71, abs=5e-3)
    assert 5120 * stats.norm.sf(3) == pytest.approx(6.9, abs=0.05)
    assert stats.norm.isf(0.05 / 5120) == pytest.approx(4.27, abs=5e-3)
