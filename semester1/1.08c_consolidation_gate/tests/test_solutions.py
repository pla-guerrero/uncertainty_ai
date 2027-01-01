"""Every number in solutions/sample_gate_solutions.md and the diagnostic answers, recomputed."""
from math import pi, sqrt

import pytest
from scipy import stats

E_OUT, D, R, F = 1000.0, 0.50, 0.30, 2.0
E_IN = D * E_OUT
L_IN, L_OUT = R * E_IN / pi + F, R * E_OUT / pi + F
A, B = E_OUT / (E_OUT - E_IN) * L_IN, E_IN / (E_OUT - E_IN) * L_OUT
G = R * E_IN / pi / (1 - D)


def test_scene():
    assert (L_IN, L_OUT) == pytest.approx((49.75, 97.49), abs=0.005)
    assert (E_OUT / (E_OUT - E_IN), -E_IN / (E_OUT - E_IN)) == (2.0, -1.0)
    assert (A, B) == pytest.approx((99.49, 97.49), abs=0.005) and A - B == pytest.approx(F)


def test_q1():
    assert sqrt(A * A + B * B) == pytest.approx(139.3, abs=0.05)
    assert sqrt(A * A + B * B) * 0.004 == pytest.approx(0.557, abs=0.0005)
    assert 0.557 / F == pytest.approx(0.28, abs=0.002) and (A - B) * 0.004 == pytest.approx(0.008)
    u = sqrt(A * A + B * B - 2 * 0.98 * A * B) * 0.004
    assert u == pytest.approx(0.079, abs=0.0005) and u / F == pytest.approx(0.040, abs=0.0005)


def test_q2():
    se = sqrt(0.95 * 0.05 / 400)
    assert se == pytest.approx(0.0109, abs=0.00005)
    z = (368 / 400 - 0.95) / se
    assert z == pytest.approx(-2.75, abs=0.005) and 2 * stats.norm.sf(abs(z)) == pytest.approx(0.006, abs=0.0005)
    assert stats.binom.cdf(368, 400, 0.95) == pytest.approx(0.007, abs=0.0005)
    assert 0.08 / 0.05 == pytest.approx(1.6)


def test_q3():
    assert 2000 * stats.norm.sf(3) == pytest.approx(2.7, abs=0.005) and stats.norm.sf(3) == pytest.approx(0.00135, abs=0.000005)
    assert stats.norm.isf(0.05 / 2000) == pytest.approx(4.06, abs=0.005)


def test_q4():
    K = (4016 - 816) / (10_000 - 2000)
    assert K == pytest.approx(0.40) and 816 - K * 2000 == pytest.approx(16) and 4 / K == pytest.approx(10)
    assert 60_000 / K == pytest.approx(150_000) and sqrt(150_000) == pytest.approx(387, abs=0.5)
    assert 1 / sqrt(1 / 150_000 + 0.008**2) == pytest.approx(119, abs=0.5)


def test_q5():
    assert 2.25 / 2.26 == pytest.approx(0.9956, abs=0.00005)
    u_c, u_d = sqrt(1.5**2 + 0.1**2 / 2) / 100, sqrt(2) * 0.001
    assert (100 * u_c, 100 * u_d) == pytest.approx((1.502, 0.141), abs=0.0005)
    g = (A + B) / 2
    assert g == pytest.approx(98.49, abs=0.005)
    assert (F * u_c, g * u_d) == pytest.approx((0.030, 0.139), abs=0.0005)
    tot = sqrt((F * u_c) ** 2 + (g * u_d) ** 2)
    assert tot == pytest.approx(0.142, abs=0.0006) and tot / F == pytest.approx(0.071, abs=0.0005)
    assert 100 * 0.2 / g == pytest.approx(0.203, abs=0.0005)
    assert sqrt(0.015**2 + (g * u_d) ** 2) == pytest.approx(0.140, abs=0.0006)
    assert g * u_d / 2 == pytest.approx(0.070, abs=0.0005)
    assert sqrt((F * sqrt(1.5**2 + 0.05**2 / 2) / 100) ** 2 + (g * u_d / 2) ** 2) == pytest.approx(0.076, abs=0.0006)


def test_q6():
    dFdd = (F - L_OUT) / (1 - D)
    assert dFdd == pytest.approx(-191.0, abs=0.05) and 0.005 * dFdd == pytest.approx(-0.955, abs=0.0005)
    assert 0.955 / F == pytest.approx(0.48, abs=0.003)
    assert G == pytest.approx(95.49, abs=0.005) and D * dFdd == pytest.approx(-G)
    assert (-G * 0.004, -F * 0.020 / (1 - D)) == pytest.approx((-0.382, -0.080), abs=0.0005)
    assert (-G * 0.004 - F * 0.020 / (1 - D)) / F == pytest.approx(-0.23, abs=0.002)
    est = F * (0.980 - D * 0.996) / (1 - D * 0.996)
    assert est == pytest.approx(1.920, abs=0.0005) and est / F - 1 == pytest.approx(-0.040, abs=0.0005)
    assert F * D / (1 - D) == pytest.approx(2.0) and (A + B) / 2 == pytest.approx(98.5, abs=0.05)
    # exact check of the path formulas by direct substitution
    L_s = R * E_IN * 0.996 / pi + F * 0.980
    assert (L_s - D * L_OUT) / (1 - D) - F == pytest.approx(-0.462, abs=0.0005)
    assert (L_s - D * 0.996 * L_OUT) / (0.980 - D * 0.996) == pytest.approx(F)


def test_diagnostic():
    assert 0.01 * 0.95 / (0.01 * 0.95 + 0.99 * 0.05) == pytest.approx(0.161, abs=0.0005)
    assert 1 / (1 / 4 + 1) == pytest.approx(0.8) and (10 / 4 + 12) / 1.25 == pytest.approx(11.6)
    assert 9 / 14 == pytest.approx(0.643, abs=0.0005)
