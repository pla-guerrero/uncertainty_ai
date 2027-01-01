"""Checkpoints for Lab 1.6. They mark the numbers in results.json.

Effects table: noise 0.50 %, band-specific calibration 0.15 %, common calibration 2.00 % of each radiance.
"""
from math import hypot, sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results
from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
SCENE = Scene()
L_IN, L_OUT, E_IN, E_OUT = SCENE.inputs()
A = E_OUT / (E_OUT - E_IN) * L_IN
B = E_IN / (E_OUT - E_IN) * L_OUT
G = (A + B) / 2


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_correlation_from_the_effects_table(res):
    assert res["r_all"] == pytest.approx(4 / 4.2725, abs=1e-6)
    assert res["r_cal"] == pytest.approx(4 / 4.0225, abs=1e-6)


def test_a2_modes(res):
    m = res["modes_cal"]
    assert m["u_c"] == pytest.approx(sqrt(0.02**2 + 0.0015**2 / 2), rel=1e-6)
    assert m["u_d"] == pytest.approx(sqrt(2) * 0.0015, rel=1e-6)
    assert m["u_F_direct"] == pytest.approx(m["u_F_modes"], rel=1e-9), "the two routes are the same identity"
    assert m["u_F_direct"] == pytest.approx(hypot(SCENE.F * m["u_c"], G * m["u_d"]), rel=1e-6)
    assert 0.14 < m["u_F_direct"] / SCENE.F < 0.155


def test_a2_correlation_hides_the_differential_mode(res):
    t = res["r_versus_uF"]
    assert t["0.0"]["r"] == pytest.approx(1.0) and t["0.0"]["rel_uF"] == pytest.approx(0.02, rel=1e-6)
    assert t["0.15"]["r"] > 0.99 and t["0.15"]["rel_uF"] > 7 * t["0.0"]["rel_uF"]
    assert t["0.5"]["rel_uF"] == pytest.approx(0.489, abs=0.002)
    assert res["u_d_requirement"] == pytest.approx(0.15 / G, rel=1e-6)


def test_a3_punpy_components(res):
    c = res["components"]
    assert c["random"] == pytest.approx(hypot(A, B) * 0.005, rel=0.03), "noise: random in both dimensions"
    assert c["structured"] == pytest.approx(hypot(A, B) * 0.0015, rel=0.03), "band-specific: random in band, common in pixel"
    assert c["systematic"] == pytest.approx(SCENE.F * 0.02, rel=0.03), "common calibration"


def test_a3_mean_over_pixels(res):
    u = res["u_mean"]
    assert u["from_components"] == pytest.approx(u["from_covariance"], rel=0.02)
    assert u["floor"] == pytest.approx(hypot(hypot(A, B) * 0.0015, SCENE.F * 0.02), rel=0.03)
    assert u["from_components"] < 1.15 * u["floor"], "with 50 pixels the mean is already near its floor"


def test_a4_attenuation_with_many_levels(res):
    e = res["eiv"]["40"]
    assert e["ols"]["bias"] == pytest.approx(-0.0145, abs=0.003), "least squares with intercept is attenuated by about 1.4 %"
    assert abs(e["deming"]["bias"]) < 0.003
    assert abs(e["origin"]["bias"]) < 0.003 and abs(e["ratio"]["bias"]) < 0.001
    assert e["ols"]["spread"] > 3 * e["ratio"]["spread"]


def test_a4_few_levels(res):
    e = res["eiv"]["4"]
    assert e["ols"]["spread"] == pytest.approx(0.05, abs=0.006)
    assert e["ratio"]["spread"] == pytest.approx(0.0155, abs=0.002)
    assert abs(e["ols"]["bias"]) < 0.006, "with four levels the attenuation is hidden by finite-sample effects"


def test_a4_common_scale_error_is_not_removed(res):
    r = res["eiv"]["ratio_with_common"]
    assert r["spread"] == pytest.approx(hypot(0.02, 0.0155), abs=0.002)
    assert abs(r["bias"]) < 0.002


def test_b_own_calibration(res):
    own = res["own"]
    assert own["n_levels"] >= 1
    if "u_d_emp" in own:
        assert own["u_d_emp"] >= 0 and own["u_F_cal"] > 0
        if own["standin"]:
            assert own["u_d_emp"] < 2e-4, "the stand-in's spectrometer error is one common factor: the ratio is nearly constant"
            assert own["u_common"] == pytest.approx(0.02, rel=1e-6)
            assert own["u_F_cal"] == pytest.approx(SCENE.F * 0.02, rel=0.05)
