"""Checkpoints for Lab 3.1. They mark the numbers in results.json.

The numpy parts are checked tightly. The networks are trained with fixed seeds on one thread, but their
trajectories can differ between machines and library versions, so those checks are bands around the
behaviour, not around the digits.
"""
from math import log, sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_first_checkpoint_the_noise_is_known(res):
    a = res["a1"]
    assert a["z_sd"] == pytest.approx(1.0, abs=0.03), "sigma_F must reproduce the scatter of the simulated labels"
    assert abs(a["z_mean"]) < 0.06
    assert a["sigma_dark"] == pytest.approx(0.0362, abs=0.0003) and a["sigma_canopy"] == pytest.approx(0.0884, abs=0.0005)
    assert a["sigma_min"] == pytest.approx(0.0358, abs=0.0003) and a["sigma_max"] == pytest.approx(0.0890, abs=0.0003)
    assert a["sd_one_draw"] == pytest.approx(a["sd_pixels"], rel=0.08) and a["sd_pixels"] == pytest.approx(sqrt((0.5 * 30_000 + 16) / 64), rel=0.06)


def test_a2_gradients_by_hand(res):
    a = res["a2"]
    assert a["fd_error"] < 1e-5 and a["beta_error"] < 1e-5
    for u, row in a["profile"].items():
        u = float(u)
        assert row["settled_sd"] == pytest.approx(sqrt(1 + u**2), rel=0.01), "the variance output settles at noise plus squared misfit"
        assert abs(row["grad_s"]) < 1e-9
        assert row["formula_0.0"] == pytest.approx(u / (1 + u**2), rel=1e-9)
        assert row["formula_0.5"] == pytest.approx(u / sqrt(1 + u**2), rel=1e-9) and row["formula_1.0"] == pytest.approx(u, rel=1e-9)
        for beta in ("0.0", "0.5", "1.0"):
            assert row[f"mc_{beta}"] == pytest.approx(row[f"formula_{beta}"], abs=0.01)
    assert a["profile"]["1.0"]["formula_0.0"] > a["profile"]["10.0"]["formula_0.0"] * 5, "the NLL's pull redescends"
    assert a["time"]["0.0"] == pytest.approx(log(10) + 49.5, rel=1e-6) and a["time"]["1.0"] == pytest.approx(log(10), rel=1e-6)
    assert a["time"]["0.5"] == pytest.approx(9.417, abs=0.001)


def test_a3_inverse_variance_weights(res):
    a = res["a3"]
    assert a["sigma_ratio"] == pytest.approx(2.39, abs=0.01)
    for beta in ("0.0", "0.5", "1.0"):
        assert a[beta]["sd_sim"] == pytest.approx(a[beta]["sd_formula"], rel=0.05) and a[beta]["mean"] == pytest.approx(1.5, abs=0.001)
    assert a["0.5"]["efficiency"] == pytest.approx(0.940, abs=0.002) and a["1.0"]["efficiency"] == pytest.approx(0.803, abs=0.002)
    assert a["0.0"]["sd_sim"] < a["0.5"]["sd_sim"] < a["1.0"]["sd_sim"]


def test_b1_loss_against_the_library(res):
    assert res["b1"]["vs_library"] < 1e-5 and res["b1"]["vs_hand"] < 1e-4


def test_b2_the_failure_and_the_fix(res):
    b = res["b2"]
    oracle, nll, half, one = b["oracle"], b["nll"], b["beta_half"], b["beta_one"]
    assert nll["rmse_canopy"] > 0.2, "the NLL network has not fitted the rows"
    assert half["rmse_canopy"] < 0.06 and one["rmse_canopy"] < 0.08, "beta-NLL fits them in the same number of steps"
    assert nll["sd_ratio_canopy"] > 2.5, "the misfit is reported as noise"
    for net in (half, one):
        assert net["sd_ratio_canopy"] == pytest.approx(1.0, abs=0.15) and net["sd_ratio_dark"] == pytest.approx(1.0, abs=0.2)
    assert nll["sd_ratio_dark"] == pytest.approx(1.0, abs=0.2) and nll["rmse_dark"] < 0.03
    assert nll["history"][0] == pytest.approx(0.42, abs=0.03) and half["history"][-1] < 0.15 * half["history"][0]
    # calibration passes the failed network; the proper scores do not
    assert oracle["canopy"]["cover95"] == pytest.approx(0.95, abs=0.02) and oracle["all"]["ks"] < 0.03
    assert nll["canopy"]["cover95"] > 0.96 and nll["canopy"]["z2"] == pytest.approx(1.0, abs=0.3)
    assert nll["canopy"]["log"] - oracle["canopy"]["log"] > 0.8 and nll["canopy"]["crps"] > 2.5 * oracle["canopy"]["crps"]
    assert half["canopy"]["log"] - oracle["canopy"]["log"] < 0.15 and half["canopy"]["crps"] < 1.15 * oracle["canopy"]["crps"]
    assert half["canopy"]["cover95"] == pytest.approx(0.95, abs=0.04)
    assert oracle["all"]["log"] < half["all"]["log"] < nll["all"]["log"], "nothing beats the truth; the fix beats the failure"


def test_b2_settled_variance(res):
    s = res["b2"]["settled"]
    assert s["var_reported"] == pytest.approx(s["var_noise_plus_misfit"], rel=0.35), "assumption E: reported variance = noise + squared misfit"
    assert s["z2_train"] == pytest.approx(1.0, abs=0.1), "stationarity of the variance head"
    assert s["noise_share"] < 0.2
    assert s["weight_ratio_true"] == pytest.approx(0.18, abs=0.01) and s["weight_ratio"] < 0.5 * s["weight_ratio_true"]


def test_b3_seeds_and_decomposition(res):
    b = res["b3"]
    assert len(b["rmse_canopy_by_seed"]["nll"]) == 3 and len(b["rmse_canopy_by_seed"]["beta_half"]) == 5
    assert min(b["rmse_canopy_by_seed"]["nll"]) > 0.2 and max(b["rmse_canopy_by_seed"]["beta_half"]) < 0.06
    n, h, out = b["nll_canopy"], b["beta_half_canopy"], b["beta_half_beyond"]
    assert n["epistemic_sd"] < 0.5 * n["rmse"], "members that agree and are wrong: the error is not in the epistemic term"
    assert n["aleatoric_sd"] > 2.5 * n["true_noise"]
    predicted = n["true_noise"] ** 2 + n["rmse"] ** 2 + n["epistemic_sd"] ** 2
    assert n["aleatoric_sd"] ** 2 == pytest.approx(predicted, rel=0.35), "aleatoric = noise + shared misfit^2 + disagreement"
    assert h["aleatoric_sd"] == pytest.approx(h["true_noise"], rel=0.1) and h["epistemic_sd"] < 0.3 * h["true_noise"]
    assert h["cover95"] == pytest.approx(0.95, abs=0.04)
    assert out["epistemic_sd"] > 5 * h["epistemic_sd"], "disagreement grows beyond the data"
    assert out["rmse"] > 2 * out["epistemic_sd"] and out["cover95"] < 0.8, "and is not a calibrated width there"


def test_b4_softmax(res):
    b = res["b4"]
    early, late = b["300"], b["3000"]
    assert b["threshold_accuracy"] == pytest.approx(0.75, abs=0.03)
    assert late["train_loss"] < early["train_loss"] and late["train_acc"] > early["train_acc"]
    assert late["test_conf"] > early["test_conf"] and late["test_acc"] < b["threshold_accuracy"]
    assert late["test_conf"] - late["test_acc"] > 0.15, "confidence is not accuracy"
    assert late["ece"] > 0.15 and b["ece_after"] < 0.08 and b["T"] > 3
    assert b["conf_after"] == pytest.approx(late["test_acc"], abs=0.08)
    assert b["conf_far"] > 0.99


def test_c_injection_on_own_frames(res):
    own = res["own"]
    inj, null = own["injected"], own["null"]
    assert own["n_blocks"] > 0 and own["n_frames"] >= 1 and own["noise_assumed"] is True
    for block in (inj, null, own["learned"], own["photon_same_blocks"]):
        assert 0 <= block["cover95"] <= 1 and block["crps"] > 0
    if own["saturated"] < 1e-3:
        # algebra, true on any frames: the test cannot see the band depth or the calibration
        for row in own["wrong"].values():
            assert row["slope"] == pytest.approx(inj["slope"], abs=0.02) and row["cover95"] == pytest.approx(inj["cover95"], abs=0.02)
            assert abs(row["F_mean"] - own["F_mean"]) > 0.2
    if own["standin"]:
        assert own["n_blocks"] == 1920 and own["d"] == pytest.approx(0.40) and own["d_assumed"] is False
        assert inj["slope"] == pytest.approx(1.0, abs=0.035) and abs(null["intercept"]) < 0.03
        for block in (inj, null):
            assert block["cover95"] == pytest.approx(0.95, abs=0.025) and block["z2"] == pytest.approx(1.0, abs=0.1) and block["ks"] < 0.05
        assert inj["mean_s"] == pytest.approx(0.32, abs=0.01) and inj["sd_error"] == pytest.approx(inj["mean_s"], rel=0.06)
        assert own["F_mean"] == pytest.approx(own["F_truth_mean"], abs=0.1)
        assert own["wrong"]["band depth + 2 %"]["F_mean"] - own["F_mean"] == pytest.approx(-2.07, abs=0.15)
        assert own["wrong"]["in-band coefficient + 5 %"]["F_mean"] - own["F_mean"] == pytest.approx(5.2, abs=0.3)
        learned, photon = own["learned"], own["photon_same_blocks"]
        assert learned["sd_ratio"] == pytest.approx(1.0, abs=0.12) and abs(learned["mean_offset"]) < 0.05
        assert learned["cover95"] == pytest.approx(0.95, abs=0.04) and learned["log"] == pytest.approx(photon["log"], abs=0.05)
