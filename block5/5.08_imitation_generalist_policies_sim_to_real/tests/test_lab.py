"""Checkpoints for Lab 5.8. They mark the numbers in results.json.

Tests marked `strict` compare with the digits quoted in the notes, which belong to one reference run of the trained networks; they run only if UQCOURSE_STRICT=1."""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="reference digits of one training run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_compounding(res):
    a = res["a1"]
    for T, clone, back, bound in zip(a["T"], a["clone"], a["recover"], a["bound"]):
        assert clone == pytest.approx(T - 0.999 * (1 - 0.999**T) / 0.001, rel=1e-6)
        assert back == pytest.approx(0.001 * T, rel=1e-6) and clone <= bound
    assert a["clone"][a["T"].index(100)] == pytest.approx(4.89, abs=0.005)


def test_a2_bound_and_identity(res):
    a = res["a2"]
    assert a["n"] == 300 and a["max_ratio"] <= 1 and a["pdl_err"] < 1e-10, "the identity is exact: check the states (learner) and the values (expert)"
    assert a["max_ratio"] == pytest.approx(0.21, abs=0.005)


def test_a3_dagger(res):
    c, d = res["a3"]["clone"], res["a3"]["dagger"]
    assert res["a3"]["J_expert"] == 0 and max(d["J"]) < 0.5
    assert c["J"][2] == pytest.approx(21, abs=3) and c["left_by_100"] == pytest.approx(0.5, abs=0.08)
    assert c["rmse_own"] > 10 * d["rmse_own"]
    assert (c["rmse_expert"], d["rmse_expert"]) == pytest.approx((0.033, 0.052), abs=0.006), "the clone is better where it was trained"


def test_b2_modes(res):
    b = res["b2"]
    assert b["flow_8"]["success"] > 0.85 and b["mse_8"]["success"] < 0.4, "averaged modes lead into the disc"
    assert b["mse_1"]["success"] > b["mse_4"]["success"] > b["mse_8"]["success"]
    assert abs(b["chunk"]["mse"]) < 0.08 and b["chunk"]["flow_abs"] == pytest.approx(b["chunk"]["demo_abs"], abs=0.03)
    assert 0.3 < b["chunk"]["flow_left"] < 0.7 and b["between_hit"] > 0.7 > 0.2 > b["between_ok"]


def test_b3_signals(res):
    start, path, far = (res["b3"][k] for k in ("start, x = 0 (two modes)", "beside the disc, on a path", "far outside the data"))
    assert start["spread"] > 5 * path["spread"] and start["spread"] > 5 * far["spread"]
    assert far["disagreement"] > 5 * start["disagreement"] and far["disagreement"] > 5 * path["disagreement"]


def test_b4_guarantee(res):
    for key in ("disagreement", "spread"):
        b = res["b4"][key]
        assert b["false_alarm"] == pytest.approx(0.10, abs=0.01), "the episode is the unit"
        assert b["fa_5"] < 0.1 < b["fa_95"] and b["naive"] > 0.3, "pooled decisions: several chances per episode"


def test_b5_perturbations(res):
    b = res["b5"]
    assert b["nominal"]["disagreement"]["false_alarm"] < 0.16
    assert b["start"]["disagreement"]["false_alarm"] > 0.7 and b["start"]["success"] > 0.9, "novelty is not failure"
    assert b["headwind"]["disagreement"]["detected"] > 0.7 and b["headwind"]["success"] < 0.1
    assert b["hidden"]["success"] < b["nominal"]["success"] - 0.03 and b["hidden"]["disagreement"]["detected"] < 0.3


def test_c1_c2_posterior(res):
    a, b = res["c1"], res["c2"]
    assert (a["rel_mu"], a["rel_kappa"], a["rel_q"]) == pytest.approx((0.064, 0.042, 0.045), abs=0.001) and a["corr"] == pytest.approx(0.84, abs=0.005)
    assert b["mean"] == pytest.approx(a["mean"], abs=0.02) and b["sd"] == pytest.approx(a["sd"], rel=0.35)
    for k in ("mu", "kappa", "q"):
        assert b[k]["cover90"] == pytest.approx(0.90, abs=0.05), "the posterior is far from calibrated on the simulator: check the ranks, then the training"
        assert b[k]["p"] > 0.001 or os.environ.get("UQCOURSE_STRICT") != "1", "ranks of the reference run are uniform"


def test_c3_wrong_simulator(res):
    c = res["c3"]
    assert c["mu"]["cover90"] < 0.8 and c["q"]["cover90"] < 0.45 and c["mu"]["bias"] > 0.03 and c["q"]["bias"] < -0.08
    assert c["ppc_reject"] < 0.35


def test_c4_actions(res):
    c = res["c4"]
    assert c["sim_known"] == pytest.approx(0.05, abs=0.006) and c["sim_prior"] == pytest.approx(0.54, abs=0.03)
    assert c["sim_known"] < c["sim_posterior"] < 0.12
    assert c["real_posterior_mean"] < -0.2 and c["real_extended"] < 0.75 * c["real_posterior"] and c["real_near"] < 0.75 * c["real_posterior"]
    assert c["cover90_mu_near"] < 0.3 < 0.85 < c["cover90_mu_extended"]


@strict
def test_quoted_digits(res):
    b2, b3, b4, b5, c2, c3, c4 = (res[k] for k in ("b2", "b3", "b4", "b5", "c2", "c3", "c4"))
    assert res["a3"]["clone"]["J"][2] == pytest.approx(21.1, abs=0.05) and max(res["a3"]["dagger"]["J"]) == 0
    assert [b2[k]["success"] for k in ("flow_8", "mse_8", "mse_4", "mse_1")] == pytest.approx([0.94, 0.14, 0.78, 0.97], abs=0.006)
    assert b2["mse_1"]["success"] > b2["flow_1"]["success"] and b2["chunk"]["flow_gap"] == pytest.approx(0.05, abs=0.005) and b2["between_hit"] == pytest.approx(0.98, abs=0.005)
    assert b2["between_ok"] == pytest.approx(0.08, abs=0.006) and 0.18 / b2["chunk"]["demo_abs"] == pytest.approx(0.75, abs=0.02)
    assert b2["chunk"]["demo_abs"] == pytest.approx(0.24, abs=0.005)
    s, f = b3["start, x = 0 (two modes)"], b3["far outside the data"]
    assert (s["spread"], s["disagreement"], f["spread"], f["disagreement"]) == pytest.approx((0.26, 0.013, 0.009, 0.28), rel=0.05)
    assert b4["disagreement"]["naive"] == pytest.approx(0.60, abs=0.006) and b4["mean_decisions"] == pytest.approx(8.4, abs=0.05)
    n, h = b5["nominal"], b5["hidden"]
    assert 1 - n["success"] == pytest.approx(0.072, abs=6e-4) and 1 - h["success"] == pytest.approx(0.17, abs=0.005)
    assert (n["disagreement"]["detected"], n["disagreement"]["false_alarm"], h["disagreement"]["detected"]) == pytest.approx((0.056, 0.107, 0.04), abs=0.002)
    assert b5["start"]["disagreement"]["false_alarm"] == pytest.approx(0.97, abs=0.006) and b5["start"]["success"] == 1
    assert (b5["wind"]["disagreement"]["detected"], b5["headwind"]["disagreement"]["detected"]) == pytest.approx((0.67, 0.95), abs=0.006)
    assert n["disagreement"]["auc"] < 0.5 and (b4["disagreement"]["fa_5"], b4["disagreement"]["fa_95"]) == pytest.approx((0.07, 0.14), abs=0.006)
    assert (c2["mu"]["cover90"], c2["q"]["cover90"], c3["mu"]["cover90"], c3["q"]["cover90"]) == pytest.approx((0.90, 0.91, 0.69, 0.29), abs=0.006)
    assert c3["ppc_reject"] == pytest.approx(0.15, abs=0.006)
    assert (c4["sim_prior"], c4["sim_posterior"], c4["real_posterior"], c4["real_posterior_mean"]) == pytest.approx((0.54, 0.075, 0.27, -0.27), abs=0.006)
    assert (c4["real_extended"], c4["real_near"], c4["cover90_mu_extended"], c4["cover90_mu_near"]) == pytest.approx((0.13, 0.13, 0.92, 0.09), abs=0.006)
