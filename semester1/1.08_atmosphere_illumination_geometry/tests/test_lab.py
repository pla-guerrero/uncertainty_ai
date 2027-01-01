"""Checkpoints for Lab 1.8. They mark the numbers in results.json."""
from math import pi
from pathlib import Path

import pytest

from uqcourse.labs import load_results
from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
S = Scene()
F, D = S.F, S.depth
G = S.r * S.E_in / pi / (1 - D)
CONT = S.r * S.E_out / pi


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_path(res):
    for h, ignore in (("10", 1.408), ("30", 1.226), ("100", 0.594)):
        e = res["a1"][h]
        assert e["t_F"] < e["t_r"] < 1, "fluorescence is absorbed more than reflected sunlight"
        assert e["ignore"] == pytest.approx(ignore, abs=0.003)
        assert e["ignore"] == pytest.approx(F - G * (1 - e["t_r"]) - F * (1 - e["t_F"]) / (1 - D), abs=1e-6)
        assert e["depth_at_height"] == pytest.approx(F * (e["t_F"] - D * e["t_r"]) / (1 - D * e["t_r"]), abs=1e-9)
        assert e["full"] == pytest.approx(F, abs=1e-9)
    assert (1 - res["a1"]["100"]["t_F"]) / (1 - res["a1"]["100"]["t_r"]) == pytest.approx(4.8, abs=0.3)


def test_a2_not_beer_lambert(res):
    a = res["a2"]
    assert a["kappa_F"] == pytest.approx(4.04e-4, rel=0.02) and a["kappa_r"] == pytest.approx(0.80e-4, rel=0.02)
    assert a["slope_first"] > 0.97 and 0.5 < a["slope_last"] < 0.65, "the log-log slope falls from 1 towards 1/2"
    assert a["extrap_500"] == pytest.approx(0.183, abs=0.003) and a["true_500"] == pytest.approx(0.150, abs=0.003)


def test_a3_height(res):
    a = res["a3"]
    assert a["sensitivity_per_m"] == pytest.approx(0.0093, abs=0.0004)
    assert a["first_order_per_m"] == pytest.approx(G * 0.80e-4 + F * 4.04e-4 / (1 - D), rel=0.03)
    assert a["u_F_mc"] == pytest.approx(a["u_F_linear"], rel=0.03)
    assert a["h_tolerance_10pct"] == pytest.approx(16, abs=1.0)


def test_a4_sun(res):
    a = res["a4"]
    assert 0.5 < a["b"] < 0.65, "between saturated lines (1/2) and Beer-Lambert (1)"
    assert a["fit_residual"] < 0.004
    assert a["rel_per_deg"] == pytest.approx(-0.00536, abs=0.0002)
    assert a["rel_per_hpa"] == pytest.approx(-0.00103, abs=0.00005)
    assert a["deg_tolerance"] == pytest.approx(0.27, abs=0.01) and a["hpa_tolerance"] == pytest.approx(1.4, abs=0.1)
    assert a["err_after_20min"] == pytest.approx(1.72, abs=0.05)
    assert 1.4 < a["minutes_to_10pct"] < 2.0
    assert a["max_err_interp"] < 0.04, "two looks at the reference with linear interpolation"


def test_a5_shade(res):
    a = res["a5"]
    coef = CONT * 0.15 * 0.85 * 0.035 / (1 - D)
    assert a["d_dir"] == pytest.approx(0.39475, abs=1e-6)
    assert abs(a["err_sunlit"]) < 1e-9
    assert a["err_half"] == pytest.approx(0.5 * coef, rel=1e-6) and a["err_shade"] == pytest.approx(coef, rel=1e-6)
    assert a["err_thin_cloud"] == pytest.approx(CONT * 0.25 * 0.035 / (1 - D), rel=1e-6)


def test_b_reference_series(res):
    own = res["own"]
    if own["n_obs"] == 0:
        pytest.skip("no reference series listed in the manifest")
    assert own["u_rho_rel"] > 0
    if own["standin"]:
        assert own["n_obs"] == 15 and own["h_main"] == 30.0
        assert own["drift_rel_per_min"] == pytest.approx(0.00087, abs=0.00008)
        assert abs(own["drift_rel_per_min"]) > 20 * own["u_drift_rel_per_min"], "the drift is highly significant"
        assert 0.2 < own["chi2_time"] < 2.5, "a straight line describes 20 minutes"
        assert 1.4 < own["minutes_valid"] < 2.0
        assert own["kappa_r"] == pytest.approx(res["a2"]["kappa_r"], abs=4 * own["u_kappa_r"] + 2e-6)
