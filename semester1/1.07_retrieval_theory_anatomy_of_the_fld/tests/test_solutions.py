"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.7, recomputed."""
from math import log, log10, pi, radians, sin, sqrt

import numpy as np
import pytest

from uqcourse import spectra as sp
from uqcourse.simulator import Scene, fld

S = Scene()
L_IN, L_OUT, E_IN, E_OUT = S.inputs()
F, D = S.F, S.depth
G = S.r * E_IN / pi / (1 - D)
CONT = S.r * E_OUT / pi
A, B = L_IN / (1 - D), D * L_OUT / (1 - D)


def depth_form(L_in, L_out, d):
    return (L_in - d * L_out) / (1 - d)


def test_depth_form_and_sensitivity():
    assert depth_form(L_IN, L_OUT, D) == pytest.approx(fld(L_IN, L_OUT, E_IN, E_OUT))
    dFdd = (F - L_OUT) / (1 - D)
    assert dFdd == pytest.approx(-254.6, abs=0.05)
    h = 1e-6
    assert (depth_form(L_IN, L_OUT, D + h) - depth_form(L_IN, L_OUT, D - h)) / (2 * h) == pytest.approx(dFdd, rel=1e-6)
    assert D * dFdd == pytest.approx(-G) and G == pytest.approx(101.86, abs=0.005)
    assert 0.01 * G == pytest.approx(1.02, abs=0.005) and 0.01 * G / F == pytest.approx(0.68, abs=0.005)
    assert 100 * 0.15 / G == pytest.approx(0.147, abs=0.0005)
    assert CONT == pytest.approx(152.79, abs=0.005) and L_OUT - F == pytest.approx(CONT)
    g_dark = 0.20 * E_IN / pi / (1 - D)
    assert g_dark == pytest.approx(50.93, abs=0.005) and 100 * 0.15 / g_dark == pytest.approx(0.29, abs=0.005)


def test_why_gains_differ():
    assert A == pytest.approx(G + F / (1 - D)) and B == pytest.approx(G + F * D / (1 - D))
    assert (F / (1 - D), F * D / (1 - D)) == pytest.approx((2.5, 1.0))
    assert (A + B) / 2 == pytest.approx(G + 1.75) and (A + B) / 2 == pytest.approx(103.61, abs=0.005)
    assert 1.75 / G < 0.02


def test_band_model_numbers():
    wl = sp.grid()
    E = sp.irradiance(wl)
    R_in = sp.gaussian_response(wl, sp.IN_CENTRE)
    assert np.sum(R_in * (E < 12)) / np.sum(R_in) == pytest.approx(0.18, abs=0.01)
    slope = (sp.band_depth(wl, E, sp.IN_CENTRE + 0.05) - sp.band_depth(wl, E, sp.IN_CENTRE - 0.05)) / 0.1
    assert slope / 0.40 == pytest.approx(0.37, abs=0.01)
    assert 1000 * 0.00147 / (slope / 0.40) == pytest.approx(4.0, abs=0.1)
    assert sp.band_depth(wl, E, fwhm=3.0) == pytest.approx(0.632, abs=0.001)


def test_assumption_bias():
    bias = lambda ar, af: F * (1 - D * af) / (1 - D) + (1 - ar) * G - F
    assert bias(1, 1) == pytest.approx(0)
    assert bias(1, 1.108) == pytest.approx(-0.108, abs=0.0005) and bias(1, 1.108) / F == pytest.approx(-0.07, abs=0.003)
    assert bias(0.9986, 1) == pytest.approx(0.143, abs=0.0005) and bias(0.9986, 1) / F == pytest.approx(0.095, abs=0.0005)
    assert 0.0005 * (760.7 - 757.9) == pytest.approx(0.0014)
    # P2
    assert bias(1, 1.11) == pytest.approx(-0.110, abs=0.0005) and bias(1, 1.11) / F == pytest.approx(-0.073, abs=0.0005)
    assert bias(0.9986, 1.11) == pytest.approx(0.033, abs=0.0005)
    assert 2 * bias(0.9986, 1) == pytest.approx(0.285, abs=0.0005)
    assert 2 * bias(0.9986, 1) + bias(1, 1.11) == pytest.approx(0.175, abs=0.0005)
    # by direct simulation with unequal reflectance and fluorescence
    r_in, r_out, f_in, f_out = 0.40, 0.40 * 0.9986, 1.5, 1.5 * 1.11
    sim = depth_form(r_in * E_IN / pi + f_in, r_out * E_OUT / pi + f_out, D) - f_in
    assert sim == pytest.approx(bias(0.9986, 1.11), abs=1e-9)


def test_filter_shift():
    exact = lambda th, n: 760.7 * (1 - sqrt(1 - (sin(radians(th)) / n) ** 2))
    approx = lambda th, n: 760.7 * radians(th) ** 2 / (2 * n * n)
    assert (exact(1, 2), exact(2, 2), exact(5, 2)) == pytest.approx((0.029, 0.116, 0.723), abs=0.0005)
    assert (approx(1, 2), approx(2, 2), approx(5, 2)) == pytest.approx((0.029, 0.116, 0.724), abs=0.0005)
    assert approx(2, 1.5) == pytest.approx(0.206, abs=0.0005)
    assert 0.37 * 0.029 == pytest.approx(0.0107, abs=0.00005) and -G * 0.0107 == pytest.approx(-1.09, abs=0.005)
    assert 1.09 / F == pytest.approx(0.73, abs=0.005)
    assert 0.147 / 37 == pytest.approx(0.0040, abs=0.00005)
    theta = sqrt(8 * 0.0040 / 760.7)
    assert theta == pytest.approx(0.0065, abs=0.00005) and np.degrees(theta) == pytest.approx(0.37, abs=0.005)


def test_leakage():
    w = sqrt(pi / (4 * log(2)))
    assert w == pytest.approx(1.064, abs=0.0005)
    leak = 1e-4 * 600 / w
    assert leak == pytest.approx(0.0564, abs=0.00005)
    assert leak * 0.5 * CONT == pytest.approx(4.3, abs=0.05) and 4.3 / F == pytest.approx(2.9, abs=0.05)
    assert 1e-3 * CONT == pytest.approx(0.15, abs=0.005) and 1e-3 * 0.5 * CONT / F == pytest.approx(0.05, abs=0.002)
    lmax = 0.15 / (0.5 * CONT)
    assert lmax == pytest.approx(0.0020, abs=0.00005)
    assert lmax * w / 600 == pytest.approx(3.5e-6, rel=0.01) and -log10(lmax * w / 600) == pytest.approx(5.5, abs=0.05)
    # the algebra of P4(b), numerically
    for l, k in ((0.0564, 0.5), (0.01, 0.3), (0.001, 1.7)):
        rho = (D + l) / (1 + l)
        est = depth_form(CONT * (D + l * k) + F, CONT * (1 + l * k) + F, rho)
        assert est - F == pytest.approx(l * (k - 1) * CONT, rel=1e-9)
        assert depth_form(CONT * (D + l * k) + F, CONT * (1 + l * k) + F, D) - F == pytest.approx(l * k * CONT, rel=1e-9)


def test_reference_theorem_with_arbitrary_instrument():
    rng = np.random.default_rng(0)
    wl = sp.grid(755, 766, 0.002)
    E = sp.irradiance(wl)
    for _ in range(5):
        # arbitrary, even ugly, response functions and gains
        R_in = sp.gaussian_response(wl, 760.7 + rng.normal(0, 0.3), rng.uniform(0.5, 2)) + rng.uniform(0, 0.01)
        R_out = sp.gaussian_response(wl, 757.9 + rng.normal(0, 0.3), rng.uniform(0.5, 2)) + rng.uniform(0, 0.01)
        g_in, g_out = rng.uniform(0.5, 2, 2)
        sig = lambda R, g, r, f: g * np.sum(R * (r * E / pi + f))
        rho = sig(R_in, g_in, 0.5, 0.0) / sig(R_out, g_out, 0.5, 0.0)
        c_in, c_out = 1 / (g_in * R_in.sum()), 1 / (g_out * R_out.sum())
        est = c_in * (sig(R_in, g_in, 0.4, 1.5) - rho * sig(R_out, g_out, 0.4, 1.5)) / (1 - rho * c_in / c_out)
        assert est == pytest.approx(1.5, rel=1e-9)


def test_reference_numbers():
    s_in, s_out = 0.5 * E_IN / pi * 1.5e5 * 0.002, 0.5 * E_OUT / pi * 1.45e5 * 0.002
    assert (s_in, s_out) == pytest.approx((22918, 55386), abs=1)
    e_in, e_out = sqrt(0.5 * s_in + 16) / s_in, sqrt(0.5 * s_out + 16) / s_out
    assert (100 * e_in, 100 * e_out) == pytest.approx((0.47, 0.30), abs=0.005)
    e = sqrt(e_in**2 + e_out**2)
    assert 100 * e == pytest.approx(0.556, abs=0.001) and 100 * e / sqrt(10) == pytest.approx(0.176, abs=0.001)
    assert G * e / sqrt(10) == pytest.approx(0.18, abs=0.005) and G * e / sqrt(10) / F == pytest.approx(0.12, abs=0.005)
    assert sqrt(5120 / 28) == pytest.approx(13.5, abs=0.05)
    assert 100 * e / sqrt(10) / 13.5 == pytest.approx(0.013, abs=0.0005) and G * e / sqrt(10) / 13.5 == pytest.approx(0.013, abs=0.0005)
    assert (e / 0.00147) ** 2 == pytest.approx(14.3, abs=0.1)
    # differential gain error of 0.2 %
    assert F * D / (1 - D) == pytest.approx(1.0)
    assert F * D / (1 - D) * 0.002 + F * 0.002 == pytest.approx(0.005)
    assert A * 0.002 == pytest.approx(0.209, abs=0.0005) and A * 0.002 / F == pytest.approx(0.14, abs=0.002)
    assert A * 0.002 / 0.005 == pytest.approx(42, abs=0.5)


def test_p6_wide_filter():
    d3 = 0.632
    l_in = 0.4 * d3 * 1200 / pi + F
    a3, b3 = l_in / (1 - d3), d3 * L_OUT / (1 - d3)
    assert (d3 * 1200, l_in, a3, b3) == pytest.approx((758.4, 98.06, 266.5, 265.0), abs=0.05)
    n1 = A**2 / L_IN + B**2 / L_OUT
    n3 = a3**2 / (3 * l_in) + b3**2 / (3 * L_OUT)
    assert (n1, n3) == pytest.approx((242.5, 393.1), abs=0.1)
    assert sqrt(n3 / n1) == pytest.approx(1.27, abs=0.005)
    assert (a3 + b3) / 2 == pytest.approx(265.7, abs=0.05) and (a3 + b3) / (A + B) == pytest.approx(2.6, abs=0.05)
    assert (1 / (1 - d3)) / (1 / (1 - D)) == pytest.approx(1.6, abs=0.05)


def test_cumulative():
    u_c, u_d = sqrt(4 + 0.0125) / 100, sqrt(0.05) / 100
    assert sqrt((F * u_c) ** 2 + ((A + B) / 2 * u_d) ** 2) == pytest.approx(0.234, abs=0.0005)
    with_ref = sqrt((F * sqrt(4.025) / 100) ** 2 + (F * D / (1 - D) * u_d) ** 2)
    assert F * D / (1 - D) * u_d == pytest.approx(0.0022, abs=0.00005)
    assert with_ref == pytest.approx(0.030, abs=0.0005) and with_ref / F == pytest.approx(0.020, abs=0.0005)
    assert 9 / 7 == pytest.approx(1.29, abs=0.005)
    rng = np.random.default_rng(1)
    s2 = rng.standard_normal((200_000, 10)).var(axis=1, ddof=1)
    assert np.mean(1 / s2) == pytest.approx(9 / 7, rel=0.02)
    sd = sqrt(2 / 5092)
    assert sd == pytest.approx(0.0198, abs=0.00005)
    assert (1.10 - 1) / sd == pytest.approx(5.0, abs=0.1) and (0.98 - 1) / sd == pytest.approx(-1.0, abs=0.05)
