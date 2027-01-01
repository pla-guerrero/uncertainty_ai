"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.8, recomputed."""
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse import spectra as sp
from uqcourse.simulator import Scene

S = Scene()
F, D = S.F, S.depth
G = S.r * S.E_in / pi / (1 - D)
CONT = S.r * S.E_out / pi
WL = sp.grid()
E = sp.irradiance(WL)
R_IN, R_OUT = sp.gaussian_response(WL, sp.IN_CENTRE), sp.gaussian_response(WL, sp.OUT_CENTRE)


def terms(h, p=sp.P0):
    T = sp.transmittance_path(WL, h, p)
    return sp.band_mean(WL, E * T, R_IN) / sp.band_mean(WL, E, R_IN), sp.band_mean(WL, T, R_IN)


def test_path_table():
    for h, a_r, a_F, ign, dep in ((10, 0.0008, 0.0040, -0.06, -0.007), (30, 0.0024, 0.0119, -0.18, -0.020),
                                  (100, 0.0080, 0.0379, -0.60, -0.063)):
        t_r, t_F = terms(h)
        assert (1 - t_r, 1 - t_F) == pytest.approx((a_r, a_F), abs=0.00006)
        L = S.r * S.E_in * t_r / pi + F * t_F
        L_out = CONT + F
        assert ((L - D * L_out) / (1 - D) - F) / F == pytest.approx(ign, abs=0.006)
        assert ((L - D * t_r * L_out) / (1 - D * t_r) - F) / F == pytest.approx(dep, abs=0.0006)
        assert (L - D * t_r * L_out) / (t_F - D * t_r) == pytest.approx(F, rel=1e-9)
    T = sp.transmittance_path(WL, 100.0)
    assert 1 - sp.band_mean(WL, E * T, R_OUT) / sp.band_mean(WL, E, R_OUT) < 2e-5
    assert G * 0.0080 == pytest.approx(0.81, abs=0.005)


def test_band_is_not_beer_lambert():
    a10, a500 = 1 - terms(10)[1], 1 - terms(500)[1]
    assert a500 == pytest.approx(0.150, abs=0.001)
    assert 1 - exp(log(1 - a10) * 50) == pytest.approx(0.183, abs=0.001)
    assert (1 - terms(10)[0]) / 10 == pytest.approx(0.80e-4, rel=0.01) and a10 / 10 == pytest.approx(4.0e-4, rel=0.02)
    s = lambda h1, h2: log((1 - terms(h2)[1]) / (1 - terms(h1)[1])) / log(h2 / h1)
    assert s(5, 10) == pytest.approx(0.99, abs=0.006) and s(1000, 2000) == pytest.approx(0.56, abs=0.01)
    # pressure scaling of the two coefficients
    r_ratio = (1 - terms(100, 950)[0]) / (1 - terms(100)[0])
    f_ratio = (1 - terms(100, 950)[1]) / (1 - terms(100)[1])
    assert r_ratio == pytest.approx((950 / sp.P0) ** 2, abs=0.01) and f_ratio == pytest.approx(950 / sp.P0, abs=0.01)
    assert G * ((1 - terms(100)[0]) - (1 - terms(100, 950)[0])) / (sp.P0 - 950) == pytest.approx(0.0015, abs=0.0002)


def test_saturated_line():
    val, _ = integrate.quad(lambda z: 1 - exp(-1 / z**2) if z > 0 else 1.0, 0, np.inf)
    assert 2 * val == pytest.approx(2 * sqrt(pi), rel=1e-6)
    W = lambda a: 2 * integrate.quad(lambda x: 1 - exp(-a / x**2) if x > 0 else 1.0, 0, np.inf)[0]
    assert W(4.0) / W(1.0) == pytest.approx(2.0, rel=1e-6)
    # P3(b)
    kappa = -log(0.996) / 10
    assert kappa == pytest.approx(4.0e-4, rel=0.005) and 1 - exp(-kappa * 500) == pytest.approx(0.182, abs=0.0005)
    assert 0.40 * sqrt(50) == pytest.approx(2.8, abs=0.05)
    assert (0.182 - 0.150) / 0.150 == pytest.approx(0.2, abs=0.02)


def test_height_sensitivity():
    per_m = G * 0.80e-4 + F * 4.0e-4 / (1 - D)
    assert (G * 0.80e-4, F * 4.0e-4 / (1 - D)) == pytest.approx((0.0081, 0.0010), abs=0.00005)
    assert per_m == pytest.approx(0.0092, abs=0.00006)
    assert 0.15 / per_m == pytest.approx(16, abs=0.5)
    assert 5 * per_m == pytest.approx(0.046, abs=0.0005) and 5 * per_m / F == pytest.approx(0.03, abs=0.002)
    assert 0.047 / F == pytest.approx(0.03, abs=0.002)
    # P1 and P2 with the rounded inputs given in the problem sheet
    assert (-G * 0.0024, -2.5 * 0.0119) == pytest.approx((-0.244, -0.030), abs=0.0005)
    assert -G * 0.0024 - 2.5 * 0.0119 == pytest.approx(-0.274, abs=0.0005) and 0.274 / F == pytest.approx(0.18, abs=0.005)
    assert (-G * 0.0080, -2.5 * 0.0379) == pytest.approx((-0.815, -0.095), abs=0.0005)
    assert (0.815 + 0.095) / F == pytest.approx(0.60, abs=0.01)
    assert D * 0.992 == pytest.approx(0.3968) and (0.9621 - 0.3968) / 0.6032 == pytest.approx(0.937, abs=0.0005)
    # P6
    assert (0.1 * 0.274, 0.1 * 0.906) == pytest.approx((0.027, 0.091), abs=0.0005)
    assert (0.027 / F, 0.091 / F) == pytest.approx((0.018, 0.060), abs=0.001)
    assert (sqrt(0.027**2 + 0.046**2), sqrt(0.091**2 + 0.046**2)) == pytest.approx((0.053, 0.102), abs=0.0006)
    assert (0.053 / F, 0.102 / F) == pytest.approx((0.036, 0.068), abs=0.001)
    assert (0.1 * 0.030, 0.1 * 0.095, 5 * 0.0010) == pytest.approx((0.003, 0.0095, 0.005), abs=0.0001)
    assert sqrt(0.0095**2 + 0.005**2) / F < 0.01


def test_sun_and_pressure():
    depth = lambda z, p=sp.P0: sp.band_depth(WL, sp.irradiance(WL, z, p))
    sz = np.arange(0, 71, 5.0)
    d = np.array([depth(z) for z in sz])
    m = 1 / np.cos(np.radians(sz))
    b, ln_a = np.polyfit(np.log(m), np.log(-np.log(d)), 1)
    assert (exp(ln_a), b) == pytest.approx((0.843, 0.576), abs=0.002)
    assert np.max(np.abs(np.exp(-exp(ln_a) * m**b) / d - 1)) < 0.0025
    rel_deg = (depth(31) - depth(29)) / 2 / depth(30)
    assert 100 * rel_deg == pytest.approx(-0.54, abs=0.005)
    assert 0.147 / 0.54 == pytest.approx(0.27, abs=0.005) and 0.27 / 0.15 == pytest.approx(1.8, abs=0.01)
    assert 0.27 / 0.25 > 1.0 and 0.27 / 0.1 < 3.0
    rel_hpa = (depth(30, sp.P0 + 5) - depth(30, sp.P0 - 5)) / 10 / depth(30)
    assert 100 * rel_hpa == pytest.approx(-0.103, abs=0.001)
    assert 0.147 / 0.103 == pytest.approx(1.4, abs=0.05)
    assert 1.4 / (sp.P0 / sp.SCALE_HEIGHT_M) == pytest.approx(12, abs=0.5)
    assert 3 * 0.54 == pytest.approx(1.6, abs=0.03) and G * 0.0162 == pytest.approx(1.65, abs=0.005)
    assert 1.65 / F == pytest.approx(1.10, abs=0.005)
    assert np.ceil(20 / 3.6) == 6


def test_shade_identity():
    q, delta = 0.15, 0.035
    d_dir = D - q * delta
    d_dif = d_dir + delta
    coef = CONT * q * (1 - q) * delta / (1 - D)
    assert coef == pytest.approx(1.14, abs=0.005) and 0.5 * coef == pytest.approx(0.57, abs=0.005)
    assert 0.15 / coef == pytest.approx(0.13, abs=0.003)
    for s in (0.0, 0.3, 0.5, 1.0):
        w = s * (1 - q) + q
        d_eff = (s * (1 - q) * d_dir + q * d_dif) / w
        err = (CONT * w * d_eff + F - D * (CONT * w + F)) / (1 - D) - F
        assert err == pytest.approx((1 - s) * coef, abs=1e-9)
    assert CONT * 0.25 * delta / (1 - D) == pytest.approx(2.2, abs=0.03)
    assert delta / D == pytest.approx(0.0875) and 0.00147 * D / delta == pytest.approx(0.017, abs=0.0005)
    assert max(np.linspace(0, 1, 101), key=lambda x: x * (1 - x)) == pytest.approx(0.5)


def test_cumulative():
    t = np.arange(0, 21, 2.0)
    assert np.sum((t - t.mean()) ** 2) == 440
    assert 0.020 / sqrt(440) == pytest.approx(0.00095, abs=0.00001)
    assert 0.00095 / 0.087 == pytest.approx(0.01, abs=0.002)
    assert 0.79 * 9 == pytest.approx(7.1, abs=0.02)
    assert stats.chi2.cdf(7.11, 9) == pytest.approx(0.37, abs=0.005)
    assert sqrt(2 / 9) == pytest.approx(0.47, abs=0.005)
