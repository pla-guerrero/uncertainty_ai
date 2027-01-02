"""Checkpoints for Lab 4.9. They mark the numbers in results.json.

Tests named `author` compare digits quoted in the prose with the reference run; they skip unless UQCOURSE_STRICT=1.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_exact_values(res):
    a = res["a1"]
    assert sum(a["phi"]) == pytest.approx(a["total"]) and a["total"] == pytest.approx(0.3702, abs=1e-3)
    assert a["population_gap"] < 1e-10, "the constrained regression over all coalitions is the Shapley value"
    assert a["phi"][1] == pytest.approx(0.1676, abs=1e-3) and a["runs_exact"] == 1024 * 256


def test_a1_sampling_error(res):
    M = res["a1"]["M"]
    for m in ("128", "256", "1024"):
        assert M[m]["rms"] == pytest.approx(M[m]["theory"], rel=0.06), "formula (2)"
        sd = np.array(M[m]["sd_per_input"])
        assert sd == pytest.approx(np.array(res["a1"]["se_M1"]) / np.sqrt(int(m)), rel=0.12)
    assert M["64"]["rms"] == pytest.approx(M["64"]["theory"], rel=0.12)
    assert M["256"]["known"] / M["256"]["rms"] > 8, "the known matrix leaves the additive part in the noise"
    assert M["256"]["paired"] < M["256"]["rms"] / 20, "complements cancel the pair interactions"
    assert all(e["bias_max"] < 1e-3 for e in M.values())


def test_a1_intervals(res):
    M = res["a1"]["M"]
    assert M["1024"]["cov_sandwich"] == pytest.approx(0.95, abs=0.01)
    assert min(M["1024"]["cov_sandwich_per"]) > 0.93
    for m in M:
        assert int(np.argmin(M[m]["cov_homo_per"])) == 7 and M[m]["cov_homo_per"][7] < 0.86, "one residual variance fails for reflectance"


def test_a2_sources(res):
    a = res["a2"]
    assert a["main"] == "eps_d" and a["se_background_256"] > 2 * a["se_coalitions_256"]
    assert a["se_background_32"] == pytest.approx(a["se_background_256"] * np.sqrt(8))
    assert np.array(a["sd_posterior_mean"]) == pytest.approx(np.array(a["sd_between_datasets"]), rel=0.15)
    assert min(a["coverage"]) > 0.87 and max(a["coverage"]) < 0.98
    c = a["conformal"]
    assert c["coverage_splits"] == pytest.approx(0.90, abs=0.01)
    assert abs(c["coverage"] - 0.9) < 0.09 and c["coverage_196_all"] < c["coverage_bonferroni_all"] < 0.89


def test_a3_two_radiances(res):
    a = res["a3"]
    assert a["u"] == pytest.approx(0.1583, abs=1e-4)
    assert a["shares"] == pytest.approx([2.985, -1.985], abs=1e-3) and a["shapley_on"] == pytest.approx(a["shares"])
    assert a["shapley_ex"] == pytest.approx([0.5139, 0.4861], abs=1e-4) and a["modes"] == pytest.approx([0.0359, 0.9641], abs=1e-4)
    assert a["change_when_u_out_falls"] == pytest.approx(0.00414, abs=5e-5)


def test_a3_against_sobol(res):
    a = res["a3"]
    S, T, sh, se = (np.array(a[k]) for k in ("S1", "ST", "cov_shap", "cov_shap_se"))
    assert a["gum_fraction"] == pytest.approx(0.833, abs=0.01) and sh.sum() == pytest.approx(1, abs=0.015)
    assert np.all(sh > S - 4 * se - 0.008) and np.all(sh < T + 4 * se + 0.008), "S_i <= Sh_i <= T_i for independent inputs"
    assert sh == pytest.approx((S + T) / 2, abs=0.012)
    i, r = a["names"].index("theta_deg"), a["names"].index("r")
    assert a["gum"][i] < 1e-6 and sh[i] > 0.1, "the gradient misses an even response"
    assert S[r] < 0.015 and sh[r] > 0.025 and T[r] > 0.05


def test_a4(res):
    a = res["a4"]
    assert a["identity_gap"] < 1e-9 and sum(a["shares"]) == pytest.approx(1)
    e = a["ensemble"]
    assert e["5"]["top_right"] < 0.65 and np.mean(e["5"]["sd"]) > 0.1
    assert np.mean(e["5"]["sd"]) / np.mean(e["500"]["sd"]) == pytest.approx(np.sqrt(499 / 4), rel=0.15), "covariance with m - 1 degrees of freedom"
    assert int(np.argmax(a["size_aleatoric"])) == 1 and int(np.argmax(a["size_measurement"])) == 2
    assert max(a["size_epistemic"]) < 0.45 and min(a["size_epistemic"]) > 0.08
    assert sum(a["size_aleatoric_true"][2:]) < 1e-9 and min(a["aleatoric_corr"]) > 0.6


def test_a5(res):
    a = res["a5"]
    n = len(a["methods"])
    off = ~np.eye(n, dtype=bool)
    s120, s3000 = np.array(a["spearman"]), np.array(a["spearman_3000"])
    assert 0.55 < a["off_diagonal_mean"] < 0.9 and s120[off].min() < 0.7
    assert min(a["refit_3000"]) > 0.88 and max(a["refit"]) < 0.95, "self-agreement improves with data"
    assert s3000[off].min() < 0.7 and a["off_diagonal_mean_3000"] < 0.88, "disagreement of definitions stays"
    assert min(a["conveyance"]) > 0.9 and a["gap_variance_ratio"] > 2


def test_b_own_data(res):
    o = res["own"]
    assert sum(o["median_share"].values()) == pytest.approx(1, abs=0.15)
    assert sum(o["dominant_fraction"].values()) == pytest.approx(1)
    assert o["radiance_coordinates"]["total_gap"] < 0.1
    b = [o["blocks"][k] for k in sorted(o["blocks"], key=int)]
    assert all(x["median_u"] > y["median_u"] and x["scale_share"] < y["scale_share"] for x, y in zip(b, b[1:]))
    if o["standin"]:
        assert o["photon_transfer"]["in"] == pytest.approx([0.5, 16.1], rel=0.05)
        assert o["median_u"] == pytest.approx(0.301, abs=0.003) and o["split_ratio"] == pytest.approx(1, abs=0.05)
        assert o["rms_error_over_u"] == pytest.approx(1, abs=0.05)
        assert o["dominant_fraction"]["flight, in"] == 1.0 and o["label_agreement"] == pytest.approx(0.73, abs=0.02)
        assert o["blocks"]["16"]["dominant"]["scale"] == 1.0 and o["blocks"]["8"]["dominant"]["scale"] == pytest.approx(0.15, abs=0.02)
        assert o["blocks"]["16"]["scale_share"] == pytest.approx(0.56, abs=0.01)
        assert o["blocks"]["16"]["delta_star_percent"] == pytest.approx(0.030, abs=0.0005)
        assert o["blocks"]["16"]["median_u"] == pytest.approx(0.028, abs=0.0005)
        s = o["median_share"]
        assert [s[k] for k in ("flight, in", "reference, in", "flight, out", "reference, out", "scale")] == pytest.approx([0.49, 0.23, 0.19, 0.09, 0.005], abs=0.006)
        assert o["radiance_coordinates"]["median_share"] == pytest.approx([51.3, -50.5, 0.14], abs=0.1) and o["radiance_coordinates"]["negative_L_out"] == 1.0


@strict
def test_author_digits(res):
    a1, a2, a3, a4, a5 = (res[k] for k in ("a1", "a2", "a3", "a4", "a5"))
    M = a1["M"]
    assert [M["256"][k] for k in ("rms", "known", "paired")] == pytest.approx([0.0031, 0.0306, 0.00008], rel=0.03)
    assert M["64"]["rms"] / M["64"]["theory"] == pytest.approx(1.05, abs=0.006)
    assert (M["64"]["cov_sandwich"], M["256"]["cov_sandwich"]) == pytest.approx((0.93, 0.95), abs=0.005)
    assert all(0.795 < M[m]["cov_homo_per"][7] < 0.825 for m in M)
    assert max(e["bias_max"] for e in M.values()) < 3e-4
    assert a1["se_M1"][1] == pytest.approx(0.0539, abs=5e-5) and a2["s_background"][1] == pytest.approx(0.164, abs=5e-4)
    assert [a2[k] for k in ("se_coalitions_256", "se_background_32", "se_background_256")] == pytest.approx([0.0034, 0.029, 0.010], abs=5e-4)
    assert 0.025 < min(a2["sd_posterior_case"]) and max(a2["sd_posterior_case"]) < 0.05 and 0.095 < max(np.abs(a2["phi_true"])) < 0.10
    c = a2["conformal"]
    assert [c[k] for k in ("z_bonferroni", "coverage_bonferroni_all", "coverage_splits", "sd_splits")] == pytest.approx([2.58, 0.84, 0.90, 0.026], abs=5e-3)
    n = a3["names"]
    for name, row in (("eps_d", (0.502, 0.418, 0.435, 0.454)), ("theta_deg", (0.0, 0.111, 0.116, 0.121)), ("r", (0.027, 0.002, 0.035, 0.067))):
        assert [a3[k][n.index(name)] for k in ("gum", "S1", "cov_shap", "ST")] == pytest.approx(row, abs=6e-4)
    assert a4["ensemble"]["5"]["top_right"] == pytest.approx(0.36, abs=0.005) and sum(a4["size_aleatoric"][2:]) == pytest.approx(0.41, abs=0.005)
    assert a4["shares"][1] - a4["shares"][0] == pytest.approx(0.013, abs=0.0006) and a4["ensemble"]["500"]["top_right"] < 0.75
    off = ~np.eye(6, dtype=bool)
    s, b = np.array(a5["spearman"]), np.array(a5["spearman_3000"])
    assert (s[off].mean(), s[off].min(), s[off].max()) == pytest.approx((0.73, 0.53, 0.97), abs=0.006)
    assert (b[off].mean(), b[off].min(), b[off].max()) == pytest.approx((0.77, 0.50, 0.97), abs=0.006)
    assert (min(a5["refit"]), max(a5["refit"]), min(a5["refit_3000"])) == pytest.approx((0.62, 0.87, 0.94), abs=0.006)
    assert (b[2, 3], b[2, 0], a5["centre_over_mean"]) == pytest.approx((0.90, 0.73, 0.24), abs=0.006)
