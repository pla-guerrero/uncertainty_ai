"""Checkpoints for Lab 2.6. They mark the numbers in results.json.

Tolerances reflect Monte Carlo noise: the size of the samples, the number of SBC replicates, and the
variation of a small neural network from one training run to the next.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_simulator_moments(res):
    a = res["a1"]
    assert a["d0"] == pytest.approx(0.400, abs=1e-5)
    assert a["mean_formula"] == pytest.approx([0.405833, 0.403927], abs=2e-6)
    assert a["sd_formula"] == pytest.approx([0.000497, 0.008083], rel=2e-3)
    assert a["mean_sim"][0] == pytest.approx(a["mean_formula"][0], abs=1e-5)
    assert a["mean_sim"][1] == pytest.approx(a["mean_formula"][1], abs=1.5e-4)
    assert a["sd_sim"] == pytest.approx(a["sd_formula"], rel=0.02)
    assert a["corr_sim"] == pytest.approx(a["corr_formula"], abs=0.015) and -0.05 < a["corr_formula"] < 0
    assert abs(a["x_o"][0] - 0.40583) < 4 * 0.0005 and abs(a["x_o"][1] - 0.4039) < 4 * 0.0081


def test_a2_reference_posterior(res):
    a = res["a2"]
    assert a["budget"] == pytest.approx([0.1278, 0.030, 0.1312], abs=0.0005)
    assert a["sd"][0] == pytest.approx(a["budget"][2], rel=0.03), "the grid posterior agrees with the two-line budget"
    assert a["sd"][1] == pytest.approx(0.0080, rel=0.04)
    assert abs(a["mean"][0] - 1.5) < 4 * a["sd"][0] and abs(a["mean"][1] - 0.40) < 4 * a["sd"][1]
    assert 0.05 < a["corr"] < 0.35


def test_a3_rejection_abc(res):
    a, ref_sd = res["a3"], res["a2"]["sd"][0]
    eps = ("0.4", "0.2", "0.1", "0.05")
    for big, small in zip(eps[:-1], eps[1:]):
        assert 3.2 < a[big]["rate"] / a[small]["rate"] < 5.0, "halving the tolerance divides the acceptance rate by four"
        assert a[big]["sd"] > a[small]["sd"]
    assert a["0.1"]["rate"] == pytest.approx(0.0029, rel=0.12)
    for e in eps[:3]:
        assert a[e]["sd"] == pytest.approx(a[e]["predicted"], rel=0.06), "the tolerance adds to the noise in quadrature"
    assert a["0.05"]["sd"] == pytest.approx(a["0.05"]["predicted"], rel=0.18)
    assert a["0.4"]["predicted"] == pytest.approx(0.301, abs=0.003) and a["0.4"]["sd"] == pytest.approx(0.305, abs=0.012)
    assert a["0.4"]["sd"] > 2 * ref_sd
    # the choice of summaries
    assert a["sd_nearest_ratio"] < 1.25 * ref_sd
    assert a["sd_nearest_radiances"] > 1.5 * a["sd_nearest_ratio"]
    assert a["rho_spread_ratio"] < 0.6 and a["rho_spread_radiances"] > 3 * a["rho_spread_ratio"]
    assert a["noise_scaled"] == pytest.approx([0.094, 0.111], abs=0.004), "noise: about a tenth of the prior-predictive spread"
    assert a["noise_scaled_radiance"] == pytest.approx(0.0069, abs=0.0003), "in radiances: 0.7 % of the spread of L_in"
    # the spread of the accepted simulations explains the width
    noise = res["a2"]["budget"][0]
    assert a["sd_nearest_radiances"] == pytest.approx(sqrt(ref_sd**2 + (a["rho_spread_radiances"] * noise) ** 2), rel=0.1)


def test_a4_sbc_from_scratch(res):
    a = res["a4"]
    se = a["se_central"]
    assert se == pytest.approx(0.0158, abs=0.0001)
    # correct algorithms: the grid posterior, ABC with the largest bank, and the prior
    for key in ("grid", "300000", "prior"):
        assert a[key]["p_F"] > 1e-3 and a[key]["p_r"] > 1e-3, f"{key}: uniform ranks expected"
        assert a[key]["central_F"] == pytest.approx(0.5, abs=4 * se)
        assert a[key]["rejected_small"] <= 2
        assert sum(a[key]["counts"]) == 1000
    assert a["prior"]["mean_sd_F"] == pytest.approx(4 / sqrt(12), rel=0.02), "the prior passes and says nothing"
    assert a["prior"]["mean_sd_F"] > 7 * a["grid"]["mean_sd_F"]
    assert a["300000"]["mean_sd_F"] == pytest.approx(a["grid"]["mean_sd_F"], rel=0.05)
    # the smallest bank: twice too wide, a hump
    small = a["3000"]
    assert small["p_F"] < 1e-10 and small["rejected_small"] == 5
    assert small["central_F"] == pytest.approx(0.82, abs=0.05)
    assert 1.8 < small["mean_sd_F"] / a["grid"]["mean_sd_F"] < 2.3
    assert small["counts"][4] + small["counts"][5] > 3 * (small["counts"][0] + small["counts"][9])
    # the middle bank: 15 % too wide; seen with a thousand replicates, not reliably with two hundred
    mid = a["30000"]
    assert 1.08 < mid["mean_sd_F"] / a["grid"]["mean_sd_F"] < 1.25
    assert 0.52 < mid["central_F"] < 0.62 and mid["p_F"] < 0.2
    assert mid["rejected_small"] <= 4
    # quantile tolerance: the radius goes as the inverse square root of the bank
    assert a["3000"]["eps"] / a["30000"]["eps"] == pytest.approx(sqrt(10), rel=0.1)
    assert a["30000"]["eps"] / a["300000"]["eps"] == pytest.approx(sqrt(10), rel=0.1)


def test_b1_neural_posterior(res):
    b, ref = res["b1"], res["a2"]
    assert b["n_train"] == 24_000
    assert abs(b["mean"][0] - ref["mean"][0]) < 0.5 * ref["sd"][0] and abs(b["mean"][1] - ref["mean"][1]) < 0.5 * ref["sd"][1]
    assert 0.85 < b["sd_ratio_F"] < 1.2, "within a small network's local error of the reference width"
    assert 0.8 < b["sd"][1] / ref["sd"][1] < 1.25
    assert b["abc_n"] > 100 and b["abc_sd"][0] == pytest.approx(ref["sd"][0], rel=0.2)


def test_b2_sbc_of_the_neural_posterior(res):
    b = res["b2"]
    assert b["se50"] == pytest.approx(0.0158, abs=0.0001) and b["se90"] == pytest.approx(0.0095, abs=0.0001)
    assert b["p_F"] > 1e-4 and b["p_r"] > 1e-4
    for j in range(2):
        assert b["cover50"][j] == pytest.approx(0.5, abs=0.06)
        assert b["cover90"][j] == pytest.approx(0.9, abs=0.04)
        assert 0.9 < b["z_sd"][j] < 1.1 and abs(b["z_mean"][j]) < 0.15
        assert 0.4 < b["c2st_dap"][j] < 0.6 and 0 <= b["ks_lib"][j] <= 1
    assert sum(b["counts_F"]) == 1000
    assert b["mean_sd_F"] == pytest.approx(res["a4"]["grid"]["mean_sd_F"], rel=0.12)


def test_b3_a_wrong_simulator_is_silent(res):
    b = res["b3"]
    rows = b["realities"]
    assert b["d_shift"] == pytest.approx(0.40300, abs=2e-5)
    assert b["t_r"] == pytest.approx(0.9976, abs=1e-4) and b["t_F"] == pytest.approx(0.9881, abs=1e-4)
    assert b["predicted_bias_shift"] == pytest.approx(0.765, abs=0.002)
    assert b["predicted_bias_path"] == pytest.approx(-0.274, abs=0.002)
    assert rows["nominal"]["coverage90"] > 0.8 and abs(rows["nominal"]["bias_in_sd"]) < 0.5
    # confident and wrong
    assert rows["filter +20 pm"]["coverage90"] < 0.05 and rows["filter +20 pm"]["bias_in_sd"] > 4
    assert 0.1 < rows["path 30 m"]["coverage90"] < 0.75 and rows["path 30 m"]["bias_in_sd"] < -1.2
    assert rows["both"]["coverage90"] < 0.25 and rows["both"]["bias_in_sd"] > 2.5
    for name, row in rows.items():
        assert row["sd"] == pytest.approx(rows["nominal"]["sd"], rel=0.1), "the same width, somewhere else"
        assert row["flagged"] < 0.05, "no observation looks unusual to the simulator"
    # the shifts are the sensitivities of Weeks 1.7 and 1.8
    obs = b["observed_shift"]
    assert obs["filter +20 pm"] == pytest.approx(b["predicted_bias_shift"], abs=0.06)
    assert obs["path 30 m"] == pytest.approx(b["predicted_bias_path"], abs=0.06)
    assert obs["both"] == pytest.approx(b["predicted_bias_shift"] + b["predicted_bias_path"], abs=0.06)
    # and SBC cannot know
    assert b["sbc_p_F"] == res["b2"]["p_F"]


def test_b4_discrepancy_and_anchor(res):
    b = res["b4"]
    assert b["tau_d"] == pytest.approx(0.00294, abs=1e-5)
    assert b["floor"] == pytest.approx(0.749, abs=0.002) and b["predicted_sd_delta"] == pytest.approx(0.760, abs=0.003)
    assert b["reference_delta"][1] == pytest.approx(0.707, abs=0.03) and b["reference_delta"][1] < b["predicted_sd_delta"]
    assert b["u_ref_rel"] == pytest.approx(0.00035, abs=0.00002)
    assert b["anchored_path_factor"] == pytest.approx(0.980, abs=0.0005)
    sd = b["sd_at_xo"]
    assert sd["discrepancy"] == pytest.approx(b["reference_delta"][1], rel=0.1), "the network against the grid"
    assert sd["discrepancy"] > 4 * sd["nominal"], "the floor, not the noise"
    assert sd["anchored"] == pytest.approx(sd["nominal"], rel=0.2)
    t = b["table"]
    assert set(t) == {"nominal", "filter +20 pm", "path 30 m", "filter +60 pm"}
    assert t["filter +20 pm"]["nominal"]["coverage90"] < 0.05 and t["filter +60 pm"]["nominal"]["coverage90"] < 0.05
    # a discrepancy prior: honest inside the tolerance, wrong outside it
    for name in ("nominal", "filter +20 pm", "path 30 m"):
        assert t[name]["discrepancy"]["coverage90"] > 0.95 and t[name]["discrepancy"]["sd"] > 0.5
    assert t["filter +60 pm"]["discrepancy"]["coverage90"] < 0.1
    # the anchor: the nominal width, and coverage in every row
    for name, row in t.items():
        assert row["anchored"]["coverage90"] > 0.72, name
        assert abs(row["anchored"]["mean"] - 1.5) < 0.12 and row["anchored"]["sd"] < 0.18, name
    # each network against its own simulator
    assert b["sbc_p_F"]["discrepancy"] > 1e-4 and b["sbc_p_F"]["anchored"] > 1e-4
    assert b["cover90_sbc_discrepancy"] == pytest.approx(0.9, abs=0.04)
    assert b["cover90_sbc_anchored"] == pytest.approx(0.9, abs=0.04)


def test_c_own_reference(res):
    own = res["own"]
    assert own["block"] == 5
    if not own["has_reference"]:
        pytest.skip("no reference frames in the manifest: Part C was skipped")
    assert own["n_blocks"] > 0 and own["n_ref_frames"] >= 1 and own["n_flight_frames"] >= 1
    assert 0 < own["d_sim"] < 1 and own["delta_min"] <= own["delta_max"] and own["delta_rms"] >= 0
    assert 0 <= own["share_impossible"] <= 1
    if own["n_ref_frames"] > 1:
        assert own["u_delta"] > 0 and own["chi2_zero"] >= 0 and own["chi2_const"] >= 0
    if own["standin"]:
        assert own["d_source"] == "manifest" and own["d_sim"] == pytest.approx(0.4)
        assert own["n_ref_frames"] == 10 and own["n_flight_frames"] == 6 and own["n_blocks"] == 192
        # the discrepancy: near zero on the axis, several per cent in the corners, far from a constant
        assert abs(own["delta_centre"]) < 0.003 and own["delta_min"] == pytest.approx(-0.064, abs=0.004)
        assert own["u_delta"] == pytest.approx(0.00036, abs=0.00004)
        assert own["chi2_zero"] > 1000 and own["chi2_const"] > 100
        # what it does to the flight
        assert own["share_impossible"] == pytest.approx(0.85, abs=0.05)
        assert own["share_silent"] == pytest.approx(0.135, abs=0.05), "not rejected by any check, and wrong"
        assert own["rmse_nominal"] > 3 and own["coverage90_nominal"] < 0.05
        assert own["u_nominal"] == pytest.approx(0.080, abs=0.006)
        # what the anchor repairs
        assert own["u_anchored"] == pytest.approx(0.066, abs=0.006)
        assert own["rmse_anchored"] < 0.09 and abs(own["bias_anchored"]) < 0.03
        assert 0.85 < own["coverage90_anchored"] < 0.99 and 0.75 < own["z_sd_anchored"] < 1.1
        # the amortised posterior on the flight, after mapping with the reference
        npe = own["npe"]
        assert npe["n_blocks"] == 192 and npe["share_inside"] > 0.95
        assert npe["closed_form_sd"] == pytest.approx(0.131, abs=0.004)
        assert npe["mean_sd"] == pytest.approx(npe["closed_form_sd"], rel=0.15)
        assert npe["rmse"] < 0.18 and 0.78 < npe["coverage90"] < 0.98
