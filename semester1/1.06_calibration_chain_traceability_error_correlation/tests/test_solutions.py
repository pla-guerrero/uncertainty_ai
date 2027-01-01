"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.6, recomputed."""
from math import atan, hypot, pi, sqrt

import numpy as np
import pytest
from scipy import stats

from uqcourse.simulator import Scene

S = Scene()
L_IN, L_OUT, E_IN, E_OUT = S.inputs()
D = E_OUT - E_IN
A = E_OUT / D * L_IN
B = E_IN / D * L_OUT
G = (A + B) / 2
F = S.F


def test_constants():
    assert A == pytest.approx(104.36, abs=0.005) and B == pytest.approx(102.86, abs=0.005)
    assert A - B == pytest.approx(F)
    assert G == pytest.approx(103.61, abs=0.005)
    assert G / F == pytest.approx(69, abs=0.1)
    assert G * 0.001 == pytest.approx(0.10, abs=0.005) and G * 0.001 / F == pytest.approx(0.07, abs=0.002)


def test_mode_identity_by_simulation():
    rng = np.random.default_rng(1)
    C = np.array([[0.0206**2, 0.9 * 0.0206 * 0.015], [0.9 * 0.0206 * 0.015, 0.015**2]])
    e = rng.multivariate_normal([0, 0], C, 400_000)
    dF = A * e[:, 0] - B * e[:, 1]
    ec, ed = e.mean(axis=1), e[:, 0] - e[:, 1]
    assert np.allclose(dF, F * ec + G * ed)
    assert np.cov(ec, ed)[0, 1] == pytest.approx((C[0, 0] - C[1, 1]) / 2, rel=0.03)


def test_notes_worked_example():
    assert sqrt(0.5**2 + 0.15**2 + 2**2) == pytest.approx(2.07, abs=0.005)
    assert 4 / 4.2725 == pytest.approx(0.936, abs=0.0005) and 4 / 4.0225 == pytest.approx(0.9944, abs=0.00005)
    u_c, u_d = sqrt(4 + 0.0225 / 2) / 100, sqrt(2) * 0.0015
    assert 100 * u_c == pytest.approx(2.003, abs=0.0005) and 100 * u_d == pytest.approx(0.212, abs=0.0005)
    assert F * u_c == pytest.approx(0.0300, abs=0.0001) and G * u_d == pytest.approx(0.2198, abs=0.0001)
    assert hypot(F * u_c, G * u_d) == pytest.approx(0.222, abs=0.0005)
    for ub, r, rel in ((0.0, 1.0, 0.020), (0.05, 0.9994, 0.053), (0.15, 0.9944, 0.148), (0.5, 0.9412, 0.489)):
        var = 4 + ub**2
        assert 4 / var == pytest.approx(r, abs=0.00005)
        assert hypot(F * sqrt(4 + ub**2 / 2), G * sqrt(2) * ub) / 100 / F == pytest.approx(rel, abs=0.0005)
    assert 100 * 0.15 / G == pytest.approx(0.145, abs=0.0005) and 100 * 0.15 / G / sqrt(2) == pytest.approx(0.10, abs=0.005)
    n, b, c = hypot(A, B) * 0.005, hypot(A, B) * 0.0015, F * 0.02
    assert (n, b, c) == pytest.approx((0.733, 0.220, 0.030), abs=0.0005)
    assert (n / b) ** 2 == pytest.approx(11, abs=0.2)
    assert hypot(b, c) == pytest.approx(0.222, abs=0.0005)
    assert 0.3 * 0.1 == pytest.approx(0.03)


def test_attenuation_claim_by_simulation():
    rng = np.random.default_rng(2)
    xi = rng.uniform(60, 150, 200_000)
    x = xi + 3.0 * rng.standard_normal(xi.size)
    y = 300 * xi + rng.standard_normal(xi.size)
    slope = np.cov(x, y)[0, 1] / x.var()
    assert slope / 300 == pytest.approx(xi.var() / (xi.var() + 9.0), abs=0.002)


def test_p1():
    var = 2.0**2 + 0.15**2 + 0.05**2
    assert var == pytest.approx(4.025) and sqrt(var) == pytest.approx(2.006, abs=0.0005)
    assert 4 / var == pytest.approx(0.9938, abs=0.00005)
    u_c, u_d = sqrt(4 + 0.025 / 2), sqrt(2 * 0.025)
    assert u_c == pytest.approx(2.003, abs=0.0005) and u_d == pytest.approx(0.2236, abs=0.00005)
    com, dif = F * u_c / 100, G * u_d / 100
    assert com == pytest.approx(0.0300, abs=0.0001) and dif == pytest.approx(0.2317, abs=0.0001)
    assert hypot(com, dif) == pytest.approx(0.2336, abs=0.0001) and hypot(com, dif) / F == pytest.approx(0.156, abs=0.0005)
    u = sqrt(var) / 100
    assert hypot(A, B) == pytest.approx(146.5, abs=0.05)
    assert hypot(A, B) * u == pytest.approx(2.94, abs=0.005) and hypot(A, B) * u / F == pytest.approx(1.96, abs=0.005)
    assert (A - B) * u == pytest.approx(0.030, abs=0.0005)
    assert 0.2336 / 0.0301 == pytest.approx(8, abs=0.3) and 2.94 / 0.2336 == pytest.approx(12, abs=0.6)
    # the general formula with r reproduces the mode result
    assert sqrt(A * A + B * B - 2 * (4 / var) * A * B) * u == pytest.approx(hypot(com, dif), rel=1e-9)


def test_p2():
    u_c2, u_d2, cov = (0.36 + 0.16) / 4, 0.52, (0.36 - 0.16) / 2
    assert sqrt(u_c2) == pytest.approx(0.361, abs=0.0005) and sqrt(u_d2) == pytest.approx(0.721, abs=0.0005)
    t = np.array([F**2 * u_c2, G**2 * u_d2, 2 * F * G * cov]) * 1e-4
    assert t == pytest.approx([0.00003, 0.5582, 0.0031], abs=0.00005)
    assert sqrt(t.sum()) == pytest.approx(0.749, abs=0.0005)
    assert sqrt(t.sum()) == pytest.approx(sqrt(A**2 * 0.006**2 + B**2 * 0.004**2), rel=1e-12)
    assert t[2] / t.sum() == pytest.approx(0.006, abs=0.0005)


def test_p3():
    assert 100 * 0.10 * F / G == pytest.approx(0.145, abs=0.0005)
    assert 100 * 0.10 * F / G / sqrt(2) == pytest.approx(0.102, abs=0.0005)
    e_in, e_out = 0.30 * 0.05, 0.002 * 0.05
    assert (e_in, e_out) == pytest.approx((0.015, 0.0001))
    assert G * (e_in - e_out) == pytest.approx(1.54, abs=0.005) and G * (e_in - e_out) / F == pytest.approx(1.03, abs=0.005)
    assert (e_in + e_out) / 2 == pytest.approx(0.00755) and F * (e_in + e_out) / 2 == pytest.approx(0.011, abs=0.0005)
    assert 0.003 * 0.05 == pytest.approx(0.00015)


def test_p4():
    lv = np.array([60.0, 90.0, 120.0, 150.0])
    assert lv.var() == 1125 and np.mean(lv**2) == 12150
    sd2 = 0.03**2 * 12150
    assert sd2 == pytest.approx(10.9, abs=0.05)
    att = 1125 / (1125 + sd2)
    assert att == pytest.approx(0.9904, abs=0.00005)
    assert 1 - att == pytest.approx(0.0096, abs=0.0001) and 1 / att - 1 == pytest.approx(0.0097, abs=0.0001)
    att0 = 12150 / (12150 + sd2)
    assert att0 == pytest.approx(0.9991, abs=0.00005)
    assert (1 - att) / (1 - att0) == pytest.approx(11, abs=0.5)
    # Deming limits
    rng = np.random.default_rng(3)
    x = rng.normal(100, 20, 50); y = 3 * x + rng.normal(0, 5, 50)
    sxx, syy, sxy = x.var(), y.var(), np.mean((x - x.mean()) * (y - y.mean()))
    dem = lambda lam: (syy - lam * sxx + sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    assert dem(1e9) == pytest.approx(sxy / sxx, rel=1e-4)
    assert dem(0.0) == pytest.approx(syy / sxy, rel=1e-12)


def test_p5():
    u = lambda n: sqrt(0.733**2 / n + 0.220**2 + 0.030**2)
    assert (u(1), u(10), u(100)) == pytest.approx((0.766, 0.321, 0.234), abs=0.0005)
    assert hypot(0.220, 0.030) == pytest.approx(0.222, abs=0.0005)
    l_in, l_out = 0.5 * E_IN / pi + F, 0.5 * E_OUT / pi + F
    assert (l_in, l_out) == pytest.approx((77.89, 192.49), abs=0.005)
    a2, b2 = E_OUT / D * l_in, E_IN / D * l_out
    assert (a2, b2, (a2 + b2) / 2) == pytest.approx((129.82, 128.32, 129.07), abs=0.005)
    g2 = (a2 + b2) / 2
    assert (g2 - G) * 0.00212 == pytest.approx(0.054, abs=0.0005)
    assert G * 0.00212 == pytest.approx(0.220, abs=0.0005) and g2 * 0.00212 == pytest.approx(0.274, abs=0.0005)
    assert (g2 - G) * 0.00212 / F == pytest.approx(0.036, abs=0.0005)
    assert 1 - (g2 - G) / g2 == pytest.approx(0.8, abs=0.01)


def test_p6():
    u_d = sqrt(2 * 0.025)
    com1 = F * sqrt(1 + 0.0125) / 100
    assert sqrt(1 + 0.0125) == pytest.approx(1.006, abs=0.0005) and com1 == pytest.approx(0.0151, abs=0.00005)
    assert hypot(com1, G * u_d / 100) == pytest.approx(0.2322, abs=0.0001)
    u_d2 = sqrt(2 * (0.075**2 + 0.05**2))
    assert u_d2 == pytest.approx(0.1275, abs=0.00005) and G * u_d2 / 100 == pytest.approx(0.1321, abs=0.0001)
    tot2 = hypot(F * sqrt(4 + 0.0125) / 100, G * u_d2 / 100)
    assert tot2 == pytest.approx(0.1355, abs=0.0001) and tot2 / F == pytest.approx(0.090, abs=0.0005)


def test_cumulative():
    assert G * sqrt(2) * 0.01 == pytest.approx(1.47, abs=0.005) and G * sqrt(2) * 0.01 / F == pytest.approx(0.98, abs=0.005)
    assert G * sqrt(2) * 0.001 == pytest.approx(0.147, abs=0.0005)
    assert 1 / sqrt(1000) == pytest.approx(0.03, abs=0.002)
    q = stats.chi2.ppf([0.025, 0.975], 2)
    assert q == pytest.approx([0.0506, 7.378], abs=0.0005)
    assert (sqrt(2 / q[1]), sqrt(2 / q[0])) == pytest.approx((0.52, 6.3), abs=0.02)
    assert sqrt(2 / q[0]) / sqrt(2 / q[1]) == pytest.approx(12, abs=0.1)
    assert 2 * stats.t.sf(1.0, 1) == pytest.approx(0.5) and 1 - 2 / pi * atan(1) == pytest.approx(0.5)
    assert 0.05 / 6 == pytest.approx(0.0083, abs=0.00005)
    assert stats.t.ppf(1 - 0.05 / 12, 1) == pytest.approx(76, abs=0.5)
