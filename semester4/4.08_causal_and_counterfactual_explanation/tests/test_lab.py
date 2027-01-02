"""Checkpoints for Lab 4.8. They mark the numbers in results.json."""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of quoted digits")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_three_rungs(res):
    a = res["a1"]
    assert a["naive_slope"] == pytest.approx(-0.1132, abs=0.001) and a["assoc_at_1"] == pytest.approx(0.3628, abs=0.002)
    assert a["do_at_1"] == pytest.approx(0.4028, abs=0.001) and a["do_at_0"] == pytest.approx(0.476, abs=0.001)
    assert a["effect"] == pytest.approx(-0.0732, abs=1e-6)
    assert (a["cf_R"], a["cf_F"], a["unit_effect"]) == pytest.approx((0.39, 0.5232, -0.0732), abs=1e-6)


def test_a1_rung_two_does_not_fix_rung_three(res):
    x = res["a1"]["xor"]
    for m in ("M1", "M2"):
        assert x[m]["p_do"] == pytest.approx([0.5, 0.5], abs=0.01)
    assert x["M1"]["p_cf"] == 1 and x["M2"]["p_cf"] == 0


def test_a2_darmois_is_independent_and_wrong(res):
    a = res["a2"]
    assert a["jac_check"] < 1e-9 and min(a["ks"]) > 0.001
    assert a["observed x"]["mi"] > 0.5
    for name in ("Darmois, known density", "Darmois, from the sample"):
        assert a[name]["mi"] < 0.005, "the outputs are independent"
        c = np.abs(a[name]["spearman"])
        assert np.all((c > 0.55) & (c < 0.80)), "and each is a mixture of both sources"
    assert a["Darmois, known density"]["spearman"] == pytest.approx(np.array([[0.75, 0.60], [-0.63, 0.76]]), abs=0.02)
    assert np.sum(np.array(a["p_rep"]) < 0.05) <= 2
    assert a["n_rot_pass"] >= 5


def test_a2_environment_and_linear_case(res):
    a = res["a2"]
    assert a["env"]["true unmixing"]["mi"] < 0.005
    assert a["env"]["Darmois map of environment 1"]["mi"] == pytest.approx(0.26, abs=0.02)
    assert min(a["fastica"]["linear mixture"]["match"]) > 0.99
    assert max(a["fastica"]["non-linear mixture"]["match"]) < 0.9


def test_a3_effects(res):
    a = res["a3"]
    assert a["k"] == pytest.approx(-2.5636, abs=1e-4) and a["artefact"] == pytest.approx(0.0769, abs=1e-4)
    assert a["truth_Fhat"] == pytest.approx(a["total"], abs=5e-4) and a["truth_F"] == pytest.approx(-0.15, abs=1e-6)
    assert a["statsmodels_gap"] < 1e-9


def test_a3_coverage(res):
    c = res["a3"]["cases"]["graph holds"]
    assert c["naive"]["mean"] == pytest.approx(-0.186, abs=0.003) and c["naive"]["cover_Fhat"][0] < 0.01
    assert c["naive"]["cover_F"][0] == pytest.approx(0.60, abs=0.05)
    assert c["adjust Z"]["cover_Fhat"][0] == pytest.approx(0.95, abs=0.02) and c["adjust Z"]["cover_F"][0] == pytest.approx(0.043, abs=0.02)
    assert c["adjust Z, r"]["cover_F"][0] == pytest.approx(0.945, abs=0.02) and c["adjust Z, r"]["cover_Fhat"][0] == pytest.approx(0.16, abs=0.04)
    assert c["reference, Z"]["cover_F"][0] == pytest.approx(0.945, abs=0.02) and c["reference, Z"]["cover_Fhat"][0] < 0.07
    assert c["adjust Z"]["mean"] == pytest.approx(-0.073, abs=0.003)
    for lab in ("adjust Z, r", "reference, Z"):
        assert c[lab]["mean"] == pytest.approx(-0.149, abs=0.003)
    assert res["a3"]["delta_from_slope"] == pytest.approx(0.0098, abs=0.0005)


def test_a3_broken_assumptions(res):
    c = res["a3"]["cases"]
    assert c["U"]["adjust Z, r"]["mean"] == pytest.approx(-0.045, abs=0.004) and c["U"]["adjust Z, r"]["cover_F"][0] < 0.05
    assert c["U"]["slope_r"] > 0 and c["U"]["reference, Z"]["cover_F"][0] > 0.92
    assert c["S to F"]["adjust Z, r"]["mean"] == pytest.approx(-0.155, abs=0.004) and c["S to F"]["effect_F"] == pytest.approx(-0.21, abs=1e-3)
    assert res["a3"]["delta_from_slope_bad"] == pytest.approx(0.0028, abs=0.0005)
    for lab in ("naive", "adjust Z", "adjust Z, r", "reference, Z"):
        assert -0.105 < c["delta(W)"][lab]["mean"] - c["graph holds"][lab]["mean"] < -0.085


def test_b1_nearest_counterfactual(res):
    b = res["b1"]
    d = np.array(b["delta_linear"])
    assert np.count_nonzero(d) == 1 and d[1] == pytest.approx(0.2 / b["coef"][1]) and d[1] == pytest.approx(23.4, abs=1.0)
    assert int(np.argmax(np.abs(b["coef"]) * np.array(b["mad"]))) == 1
    assert b["rmse"]["mlp"] < b["sd_F"] and b["rmse"]["linear"] < b["sd_F"]
    assert b["mlp_reached"] == pytest.approx(0.2, abs=0.01) and b["n_cells"] == 200


def test_b2_recourse(res):
    b = res["b2"]
    assert b["linear, without graph"]["found"] == 0
    assert b["linear, with graph"]["found"] > 180 and b["linear, with graph"]["negative"] == 0
    for m in ("linear", "mlp"):
        g = b[f"{m}, with graph"]
        assert g["rise"] == pytest.approx(0.2, abs=0.03) and g["success"] / g["found"] > 0.7 and g["rise_F"] > 0.1
    assert b["mlp, without graph"]["found"] < 100
    assert b["reflectance"]["rise"] == pytest.approx(0.244, abs=0.03) and b["reflectance"]["rise_F"] < 1e-9


def test_b3_attribution_is_not_causation(res):
    b = res["b3"]
    assert b["causal_F"] == pytest.approx(1.315, abs=0.01)
    assert b["linear"]["fixed"] == pytest.approx(0.207, abs=0.02) and b["linear"]["scm"] == pytest.approx(1.241, abs=0.03)
    assert b["mlp"]["fixed"] < b["mlp"]["scm"] - 1 and b["mlp"]["scm"] == pytest.approx(1.31, abs=0.2)


@strict
def test_quoted_digits(res):
    m, c, b = res["b2"], res["a3"]["cases"], res["b3"]
    w, g = m["mlp, without graph"], m["mlp, with graph"]
    assert (w["found"], w["negative"], w["success"], g["found"], g["success"]) == (43, 24, 17, 194, 166)
    assert (m["linear, with graph"]["found"], m["linear, with graph"]["success"]) == (198, 155)
    assert b["mlp"]["fixed"] == pytest.approx(-0.42, abs=0.005) and b["mlp"]["scm"] == pytest.approx(1.36, abs=0.006)
    q = {"naive": (0.001, 0.598), "adjust Z": (0.950, 0.043), "adjust Z, r": (0.160, 0.940), "reference, Z": (0.035, 0.947)}
    for lab, v in q.items():
        r = c["graph holds"][lab]
        assert (r["cover_Fhat"][0], r["cover_F"][0]) == pytest.approx(v, abs=6e-4)
    assert c["graph holds"]["adjust Z"]["mean"] == pytest.approx(-0.072, abs=5e-4)
    assert c["graph holds"]["reference, Z"]["se"] == pytest.approx(0.020, abs=5e-4)
    assert c["U"]["adjust Z, r"]["cover_F"][0] == pytest.approx(0.01, abs=0.005)
    a = res["a2"]
    assert a["Darmois, known density"]["p"] == pytest.approx(0.009, abs=5e-4) and min(a["p_rep"]) > 0.07
    assert a["fastica"]["non-linear mixture"]["match"] == pytest.approx([0.77, 0.80], abs=5e-3) and a["n_rot_pass"] == 6
