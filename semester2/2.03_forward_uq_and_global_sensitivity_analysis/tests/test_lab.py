"""Checkpoints for Lab 2.3. They mark the numbers in results.json.

Tolerances are set by the Monte Carlo scatter of the estimators (the half-widths the lab prints),
not by the digits of one run: a correct implementation that consumes random numbers in another
order passes.
"""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
TERMS = ["common calibration", "differential calibration", "filter centre", "angle of incidence", "sun angle (timing)",
         "height", "shade", "reflectance", "noise"]
MIDDLE = {"angle of incidence", "shade", "noise", "filter centre"}       # four terms tied within 0.02
# indices of the ten inputs quoted in the lab's solution cells and in predictions.md
S_REF = np.array([0.019, 0.417, 0.097, 0.111, 0.038, 0.037, 0.101, 0.001, 0.057, 0.055])
T_REF = np.array([0.019, 0.453, 0.104, 0.121, 0.042, 0.039, 0.112, 0.067, 0.056, 0.055])


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


# ---------------------------------------------------------------- A1: the first checkpoint of the sprint week
def test_a1_estimators_against_closed_form(res):
    a = res["a1"]
    S_true, T_true = np.array([0.31391, 0.44241, 0.0]), np.array([0.55759, 0.44241, 0.24368])
    assert a["V"] == pytest.approx(13.8446, abs=1e-3)
    assert a["S_true"] == pytest.approx(S_true, abs=1e-4) and a["T_true"] == pytest.approx(T_true, abs=1e-4)
    assert a["n_runs"] == 2**13 * (3 + 2)
    assert np.max(np.abs(np.array(a["S_random"]) - S_true)) < 0.05, "random design, N = 8192: within about two half-widths"
    assert np.max(np.abs(np.array(a["T_random"]) - T_true)) < 0.06
    assert np.max(np.abs(np.array(a["S_qmc"]) - S_true)) < 0.01, "a Sobol' design is far more accurate at the same N"
    assert np.max(np.abs(np.array(a["T_qmc"]) - T_true)) < 0.01
    assert np.max(np.abs(np.array(a["S_binning"]) - S_true)) < 0.02
    assert all(0.005 < h < 0.06 for h in a["hw_S"] + a["hw_T"])
    assert a["var_sampled"] == pytest.approx(13.8446, rel=0.03)


def test_a1_input_without_effect(res):
    a = res["a1"]
    assert a["sd_saltelli"][3] < 1e-12, "differences of runs that share all active inputs are exactly zero"
    assert a["sd_original"][3] == pytest.approx(1 / np.sqrt(1024), abs=0.008), "the product form scatters as 1 / sqrt(N)"
    assert a["sd_saltelli"][0] == pytest.approx(a["sd_original"][0], abs=0.01), "for an influential input the two are alike"


def test_a2_salib(res):
    a = res["a2"]
    assert a["n_runs"] == 2**12 * (2 * 3 + 2)
    assert a["S1"] == pytest.approx([0.3139, 0.4424, 0.0], abs=0.02)
    assert a["ST"] == pytest.approx([0.5576, 0.4424, 0.2437], abs=0.02)
    assert a["S2_13"] == pytest.approx(a["S2_13_true"], abs=0.03) and a["S2_13_true"] == pytest.approx(0.2437, abs=1e-4)
    assert abs(a["S2_12"]) < 0.03
    assert max(abs(s - t) for s, t in zip(a["S1"], [0.3139, 0.4424, 0.0])) < min(a["S1_conf"]) / 3, \
        "the bootstrap half-width overstates the error of a Sobol' design"


# ---------------------------------------------------------------- A3: the retrieval
def test_a3_model_reproduces_earlier_weeks(res):
    a = res["a3"]
    assert a["slope_per_nm"] == pytest.approx(0.368, abs=0.002), "Week 1.7: about 37 % per nm on the flank"
    assert a["sun_sens_per_deg"] == pytest.approx(-0.0054, abs=0.0001), "Week 1.8: -0.54 % per degree"
    assert a["drift_per_min"] == pytest.approx(0.000804, abs=0.00001)
    assert a["kappa_r"] == pytest.approx(0.80e-4, rel=0.01) and a["kappa_F"] == pytest.approx(4.0e-4, rel=0.01)
    assert abs(a["error_at_nominal"]) < 1e-9
    c, c0 = np.array(a["c_nominal"]), np.array(a["c_earlier"])
    assert c0 == pytest.approx([1.5, 103.609, 0.03745, 0, 0.08185, -0.00916, 1.1364, 0, 1.6667, -0.6667], rel=2e-3, abs=1e-9)
    nz = c0 != 0
    assert np.all(np.abs(c[nz] / c0[nz] - 1) < 0.02), "within 2 % of the closed forms of Weeks 1.6 to 1.8"
    assert np.all(np.abs(c[~nz]) < 1e-6), "zero sensitivity to the angle and to the reflectance at the nominal point"
    curve = a["angle_curve"]
    assert curve["0.5"] == pytest.approx(-0.273, abs=0.002) and curve["-0.5"] == pytest.approx(curve["0.5"], abs=1e-9)
    assert curve["0.5"] / curve["0.25"] == pytest.approx(4.0, rel=0.02), "the error goes as the square of the angle"
    assert curve["0.5"] / 0.25 == pytest.approx(-1.09, abs=0.005), "the coefficient a quoted in the notes and in P5"


def test_a3_linear_budget_and_regression(res):
    a = res["a3"]
    assert a["mean"] == pytest.approx(0.032, abs=0.002) and a["sd"] == pytest.approx(0.224, abs=0.002)
    assert a["contrib_lin"] == pytest.approx([0.0323, 0.1448, 0.0696, 0.0, 0.0439, 0.0430, 0.0667, 0.0333, 0.0532, 0.0523], abs=5e-4)
    assert a["u_lin"] == pytest.approx(0.2043, abs=5e-4)
    assert a["lin_fraction"] == pytest.approx(0.833, abs=0.015), "the linearised budget accounts for 83 % of the variance"
    assert a["r2"] == pytest.approx(0.82, abs=0.015)
    assert abs(a["c_lin"][3]) < 1e-6 and a["share_lin"][3] < 1e-10 and a["src2"][3] < 1e-3 and abs(a["corr_theta"]) < 0.01
    assert a["rank_linear"][-1] == "angle of incidence"


def test_a3_sobol_indices(res):
    a = res["a3"]
    assert a["n_runs"] == 2**13 * (10 + 2)
    assert np.max(np.abs(np.array(a["S1"]) - S_REF)) < 0.02 and np.max(np.abs(np.array(a["ST"]) - T_REF)) < 0.01
    assert np.max(np.abs(np.array(a["S_own"]) - S_REF)) < 0.025 and np.max(np.abs(np.array(a["T_own"]) - T_REF)) < 0.01
    assert 0.90 < a["sum_S1"] < 0.96 and 1.04 < a["sum_ST"] < 1.09
    assert a["S1"][3] > 0.09, "the angle has a tenth of the variance, and none in the linearised budget"
    assert a["S_theta_binned"] == pytest.approx(0.111, abs=0.01)
    assert abs(a["ST"][3] - a["S1"][3]) < 0.03, "an even response is not an interaction"
    assert a["S1"][7] < 0.02 and 0.055 < a["ST"][7] < 0.08, "reflectance: no main effect, a total effect of 7 %"


def test_a3_rankings(res):
    a = res["a3"]
    for key in ("rank_S1", "rank_ST", "rank_linear"):
        assert sorted(a[key]) == sorted(TERMS)
    assert a["rank_ST"][0] == a["rank_S1"][0] == a["rank_linear"][0] == "differential calibration"
    assert set(a["rank_ST"][1:5]) == MIDDLE and a["rank_ST"][5] == "reflectance" and a["rank_ST"][-1] == "common calibration"
    assert a["rank_S1"][-1] == "reflectance"
    middle = [a["terms_ST"][t] for t in MIDDLE]
    assert max(middle) - min(middle) < 0.025, "the four middle terms are tied within the resolution of an emulator"


def test_a3_conditional_on_reflectance_and_bias(res):
    a = res["a3"]
    assert [a["sd_given_r"][k] for k in ("0.2", "0.4", "0.6")] == pytest.approx([0.130, 0.216, 0.310], abs=0.004)
    assert a["sd_given_r"]["0.6"] / a["sd"] == pytest.approx(1.4, abs=0.05) and a["sd"] / a["sd_given_r"]["0.2"] == pytest.approx(1.7, abs=0.05)
    assert a["mean_no_angle"] == pytest.approx(0.116, abs=0.003) and a["mean_no_shade"] == pytest.approx(-0.091, abs=0.003)
    assert abs(a["mean"]) < 0.5 * min(a["mean_no_angle"], -a["mean_no_shade"]), "two biases that nearly cancel"


# ---------------------------------------------------------------- A4: surrogates
def test_a4_gaussian_process(res):
    curve = res["a4"]["curve"]
    q = [curve[n]["one_minus_q2"] for n in ("32", "64", "128", "256")]
    assert q[0] > q[1] > q[2] > q[3], "the emulator keeps improving"
    assert q[0] > 5e-3 and q[3] < 1e-4
    assert curve["32"]["max_dST"] > 0.01 > curve["64"]["max_dST"] > curve["256"]["max_dST"]
    assert curve["256"]["max_dST"] < 0.002 and curve["256"]["same_ranking"]
    for n in curve:
        assert curve[n]["rank_ST"][0] == "differential calibration" and curve[n]["rank_ST"][-1] == "common calibration"
        assert 0.7 < curve[n]["coverage"] <= 1.0
    assert curve["256"]["mean"] == pytest.approx(res["a3"]["mean"], abs=0.002) and curve["256"]["sd"] == pytest.approx(res["a3"]["sd"], abs=0.002)


def test_a4_polynomial_chaos(res):
    p2, p3 = res["a4"]["pce"]["2"], res["a4"]["pce"]["3"]
    assert (p2["n_terms"], p3["n_terms"]) == (66, 286)
    assert 3e-3 < p2["one_minus_q2"] < 3e-2, "degree 2 is truncated: about 1 % of the variance is missing"
    assert p3["one_minus_q2"] < 5e-4 and p3["max_dST"] < 0.003 and p3["same_ranking"]
    assert p2["max_dST"] > 0.005
    assert p2["S1"][8] == pytest.approx(0.043, abs=0.004) and p3["S1"][8] == pytest.approx(0.056, abs=0.003)
    assert p3["mean"] == pytest.approx(res["a3"]["mean"], abs=0.001) and p3["sd"] == pytest.approx(res["a3"]["sd"], abs=0.001)
    assert p3["sum_S1"] == pytest.approx(0.933, abs=0.01)
    names3, names2 = [g for g, _ in p3["interactions"]], [g for g, _ in p2["interactions"]]
    assert names3[0] == "eps_d x r" and p3["interactions"][0][1] == pytest.approx(0.034, abs=0.004)
    assert all(g.endswith("x r") for g in names3), "every large interaction is with the reflectance"
    assert "theta_deg x r" in names3 and not any("theta" in g for g in names2), "degree 2 cannot hold r times the square of the angle"


# ---------------------------------------------------------------- A5: sampling
def test_a5_quasi_monte_carlo(res):
    a = res["a5"]
    assert a["mean_ref"] == pytest.approx(0.0320, abs=0.0005) and a["sd_ref"] == pytest.approx(0.2238, abs=0.0005)
    assert -0.62 < a["slopes"]["mc_mean"] < -0.38 and -0.62 < a["slopes"]["mc_var"] < -0.38
    assert a["slopes"]["qmc_mean"] == pytest.approx(-1.3, abs=0.2) and a["slopes"]["qmc_var"] < -0.85
    assert a["rmse"]["mc_mean"][6] == pytest.approx(a["mc_mean_theory_4096"], rel=0.4), "plain Monte Carlo: sigma / sqrt(N)"
    assert a["mc_mean_theory_4096"] == pytest.approx(0.0035, abs=0.0001)
    assert a["gain_mean_4096"] > 50 and a["gain_var_4096"] > 5
    assert a["runs_mc_for_qmc_4096"] > 1e7


# ---------------------------------------------------------------- A6: dependence
def test_a6_shapley_on_ishigami(res):
    a = res["a6"]["ishigami"]
    assert a["shapley_true"] == pytest.approx([0.4357, 0.4424, 0.1218], abs=1e-4)
    assert a["shapley"] == pytest.approx(a["shapley_true"], abs=0.015)
    assert a["sum"] == pytest.approx(1.0, abs=1e-9)
    assert a["S_full"] == pytest.approx([0.3139, 0.4424, 0.0], abs=0.02) and a["T"] == pytest.approx([0.5576, 0.4424, 0.2437], abs=0.02)


def test_a6_two_radiances_closed_form(res):
    a = res["a6"]["linear"]
    assert a["rho"] == pytest.approx(0.99719, abs=1e-5)
    assert a["sd_true"] == pytest.approx(0.15828, abs=1e-4) and a["sd_as_if_independent"] == pytest.approx(2.9326, abs=1e-3)
    assert a["S_as_if_independent"] == pytest.approx([0.5072, 0.4928], abs=1e-4)
    assert a["S_full"] == pytest.approx([0.05116, 0.02329], abs=1e-4) and a["T"] == pytest.approx([0.97671, 0.94884], abs=1e-4)
    assert a["shapley"] == pytest.approx([0.51394, 0.48606], abs=1e-4) and sum(a["shapley"]) == pytest.approx(1.0)
    assert a["S_modes"] == pytest.approx([0.03592, 0.96408], abs=1e-4) and a["shapley_modes"] == pytest.approx(a["S_modes"], abs=1e-9)


def test_a6_retrieval_in_two_parametrisations(res):
    a, a3 = res["a6"]["retrieval"], res["a3"]
    S_ind, T_ind, sh_ind = (np.array(a[k]) for k in ("S_ind", "T_ind", "shapley_ind"))
    S_dep, T_dep, sh_dep = (np.array(a[k]) for k in ("S_dep", "T_dep", "shapley_dep"))
    assert a["sum_shapley_ind"] == pytest.approx(1.0, abs=1e-9) and a["sum_shapley_dep"] == pytest.approx(1.0, abs=1e-9)
    # independent inputs: the table of explained fractions reproduces A3, and S <= Shapley <= T
    assert np.max(np.abs(S_ind - np.array(a3["S1"]))) < 0.02 and np.max(np.abs(T_ind - np.array(a3["ST"]))) < 0.015
    assert np.all(S_ind - 0.01 < sh_ind) and np.all(sh_ind < T_ind + 0.01)
    assert sh_ind[7] == pytest.approx(0.034, abs=0.008), "reflectance: half-way between 0.00 and 0.07"
    # radiance errors: small full first-order indices, totals of 0.45 each, Shapley splits the calibration share
    assert np.all(S_dep[:2] < 0.05) and T_dep[:2] == pytest.approx([0.45, 0.45], abs=0.03)
    assert sh_dep[:2] == pytest.approx([0.23, 0.22], abs=0.02)
    assert a["sum_S_dep"] == pytest.approx(0.53, abs=0.04) and a["sum_T_dep"] == pytest.approx(1.48, abs=0.05)
    assert a["calibration_dep"] == pytest.approx(a["calibration_ind"], abs=0.02)
    assert a["c_pair_dep"] == pytest.approx(a["c_pair_ind"], abs=0.03), "knowing both radiance errors is knowing both modes"
    assert sh_dep[2:] == pytest.approx(sh_ind[2:], abs=0.012), "the other inputs are unaffected by the reparametrisation"
    assert a["sd_as_if_independent"] == pytest.approx(2.9, abs=0.15) and a["sd_as_if_independent"] > 10 * a3["sd"]


# ---------------------------------------------------------------- Part B
def test_b_own_data(res):
    own = res["own"]
    assert isinstance(own["standin"], bool)
    assert sorted(own["terms_ST"]) == sorted(TERMS) and sorted(own["rank_ST"]) == sorted(TERMS)
    assert all(-0.02 < v < 1.02 for v in own["terms_ST"].values()) and own["sd"] > 0
    assert set(own["estimated"]) <= {"differential calibration", "noise", "drift of the band depth"}
    if "u_d_upper" in own:
        assert own["u_d_upper"] > own["u_d_emp"] > 0
        assert sorted(own["rank_ST_upper"]) == sorted(TERMS) and own["sd_upper"] >= own["sd"] - 1e-3
    if own["standin"]:
        assert own["n_levels"] == 3 and own["u_common_manifest"] == pytest.approx(0.02)
        assert own["u_d_emp"] < 2e-4, "the stand-in has no differential calibration error beyond frame noise"
        assert own["u_d_upper"] / own["u_d_emp"] == pytest.approx(4.415, abs=0.001), "chi-square limit with two degrees of freedom"
        assert own["gain_in"] == pytest.approx(0.5, abs=0.05) and own["gain_out"] == pytest.approx(0.5, abs=0.05)
        assert own["noise_pixel_in"] == pytest.approx(0.0052, abs=0.0004) and own["noise_pixel_out"] == pytest.approx(0.0034, abs=0.0004)
        assert own["drift_per_min"] == pytest.approx(0.00087, abs=0.00003)
        assert own["rank_ST"][-1] == "differential calibration" and own["rank_ST_upper"][-1] == "differential calibration"
        assert set(own["rank_ST"][:3]) == {"angle of incidence", "shade", "filter centre"}
        assert own["sd"] == pytest.approx(0.163, abs=0.004) and own["sd"] < res["a3"]["sd"]
        assert own["rank_change"]["differential calibration"] == -8
