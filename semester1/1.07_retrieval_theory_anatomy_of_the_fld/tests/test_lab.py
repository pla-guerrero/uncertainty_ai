"""Checkpoints for Lab 1.7. They mark the numbers in results.json."""
from math import pi
from pathlib import Path

import pytest

from uqcourse.labs import load_results
from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
S = Scene()
L_IN, L_OUT, E_IN, E_OUT = S.inputs()
G = S.r * E_IN / pi / (1 - S.depth)
CONT = S.r * E_OUT / pi


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_depth_form(res):
    a = res["a1"]
    assert a["F"] == pytest.approx(S.F, abs=1e-9)
    assert a["dF_dd"] == pytest.approx((S.F - L_OUT) / (1 - S.depth), rel=1e-9)
    assert a["dF_dd"] == pytest.approx(a["numeric"], rel=1e-5)
    assert a["dF_for_1pct"] == pytest.approx(-0.01 * G, rel=1e-6)


def test_a2_what_the_filter_sees(res):
    a = res["a2"]
    assert a["d0"] == pytest.approx(0.40, abs=0.001)
    assert 0.30 < a["rel_slope"] < 0.45, "on the flank the depth changes by roughly 37 % per nm"
    assert a["depth_by_fwhm"]["3.0"] > a["depth_by_fwhm"]["2.0"] > a["depth_by_fwhm"]["1.0"], "a wider filter sees a shallower band"
    assert a["depth_by_fwhm"]["3.0"] == pytest.approx(0.632, abs=0.005)
    assert 0.003 < a["shift_for_10pct_nm"] < 0.005
    assert 760.3 < a["c_min"] < 760.5 and a["d_min"] < a["d0"]
    assert a["tolerance_at_min_nm"] > 5 * a["shift_for_10pct_nm"], "at the depth minimum the tolerance is far wider"


def test_a3_angle_of_incidence(res):
    a = res["a3"]
    assert a["shift_2deg"] == pytest.approx(0.116, abs=0.001)
    assert a["d_2deg"] == pytest.approx(0.385, abs=0.002)
    assert a["err_2deg"] == pytest.approx(-3.75, abs=0.1)
    assert 0.3 <= a["theta_max_10pct"] <= 0.5
    assert a["theta_max_at_min"] > 2 * a["theta_max_10pct"]
    assert a["d_6deg"] > 0.55, "at 6 degrees the in-band filter is leaving the absorption feature"


def test_a4_assumptions(res):
    a = res["a4"]
    assert a["alpha_F"] == pytest.approx(1.1076, abs=0.0005) and a["alpha_r"] == pytest.approx(0.9986, abs=1e-6)
    assert a["bias_F_only"] == pytest.approx(-S.F * S.depth * (a["alpha_F"] - 1) / (1 - S.depth), rel=1e-6)
    assert a["bias_r_only"] == pytest.approx((1 - a["alpha_r"]) * G, rel=1e-6)
    assert a["bias_formula"] == pytest.approx(a["bias_F_only"] + a["bias_r_only"], rel=1e-6)
    assert a["bias_simulated"] == pytest.approx(a["bias_formula"], abs=0.006), "the formula and the spectral simulation agree"
    assert abs(a["bias_3fld"]) < 0.015 and abs(a["bias_3fld"]) < abs(a["bias_r_only"]) / 5


def test_a5_leakage(res):
    a = res["a5"]
    for leak in (1e-4, 1e-3, 1e-2):
        for kappa in (1.0, 0.5):
            e = a[f"{leak:g}_{kappa:g}"]
            assert e["known"] == pytest.approx(leak * kappa * CONT, rel=1e-6)
            assert e["reference"] == pytest.approx(leak * (kappa - 1) * CONT, abs=1e-9)


def test_a5_reference_removes_the_differential_gain_error(res):
    g = res["a5"]["gain_error"]
    assert g["known"] == pytest.approx(0.2087, abs=0.001)
    assert g["reference"] == pytest.approx(0.005, abs=0.0005)
    assert g["known"] / g["reference"] > 30


def test_b_band_depth_map(res):
    own = res["own"]
    if not own["has_reference"]:
        pytest.skip("no reference frames listed in the manifest")
    assert own["u_rho_rel"] > 0 and own["rho_max"] > own["rho_min"]
    assert own["chi2_by_degree"][str(own["degree"])] < 1.06
    if own["standin"]:
        assert own["degree"] == 6, "degree 4 leaves a residual five standard deviations above the noise"
        assert own["chi2_by_degree"]["2"] > 5 and 1.05 < own["chi2_by_degree"]["4"] < 1.2
        assert own["u_rho_rel"] == pytest.approx(0.00176, abs=0.0002)
        r = own["retrievals"]
        assert abs(r["one depth for the frame"]["bias"]) > 2, "one depth for the frame is badly biased off-axis"
        assert abs(r["fitted map"]["bias"]) < 0.03 and abs(r["raw per-pixel map"]["bias"]) < 0.03
        assert r["fitted map"]["rmse"] < r["raw per-pixel map"]["rmse"] < r["one depth for the frame"]["rmse"]
        assert own["pattern_from_raw_map"] == pytest.approx(0.17, abs=0.04)
