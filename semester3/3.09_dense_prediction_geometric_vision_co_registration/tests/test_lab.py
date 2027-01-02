"""Checkpoints for Lab 3.9. They mark the numbers in results.json."""
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_orders_and_signs(res):
    a = res["a1"]
    assert a["0.1"]["rms_in"] == pytest.approx(0.51, abs=0.03)
    for size in ("0.1", "0.3", "1.0"):
        q = a[size]
        assert q["resid2"] < q["resid1"] < q["rms_in"], "each order must improve the prediction"
        assert q["closure"] < 1e-10, "first-order errors of the two bands must add up to grad F . delta"
        assert q["corr_in_out"] < -0.99
        assert q["rms_out"] == pytest.approx(q["rms_in"], rel=0.02)
    assert a["0.3"]["resid1"] / a["0.1"]["resid1"] == pytest.approx(9, rel=0.03), "the remainder of the first order is quadratic"
    assert a["0.3"]["resid2"] / a["0.1"]["resid2"] == pytest.approx(27, rel=0.05), "the remainder of the second order is cubic"


def test_a2_scene_selection_plots(res):
    a = res["a2"]
    for q in a["fixed"].values():
        assert q["observed"] == pytest.approx(q["variogram"], rel=0.04)
        assert abs(q["mean_all"]) < 1e-6
        assert q["mean_bright"] == pytest.approx(q["pred_bright"], rel=0.10)
    assert a["fixed"]["3.0"]["linear"] > 1.1 * a["fixed"]["3.0"]["observed"], "the linear form overshoots at the correlation length"
    assert a["fixed"]["0.3"]["mean_bright"] == pytest.approx(-0.11, abs=0.01)
    assert a["fixed"]["1.0"]["mean_bright"] == pytest.approx(-1.2, abs=0.06)
    assert a["random"]["observed"] == pytest.approx(a["random"]["predicted"], rel=0.04)
    for w, q in a["plots"].items():
        assert q["sd"] == pytest.approx(q["theory"], rel=0.17 if w == "256" else 0.12)
    assert a["plots"]["32"]["sd"] / a["plots"]["32"]["naive"] == pytest.approx(2.0, abs=0.15)
    assert a["plots"]["8"]["sd"] > a["plots"]["8"]["naive"] and a["plots"]["256"]["sd"] < a["plots"]["256"]["naive"]


def test_a3_triangulation_and_parallax(res):
    a = res["a3"]
    for z in ("10", "20", "30", "60"):
        assert a[z]["sdZ_mc"] == pytest.approx(a[z]["sdZ"], rel=0.015)
        assert a[z]["sdX_mc"] == pytest.approx(a[z]["sdX"], rel=0.01)
    assert a["30"]["sdZ"] == pytest.approx(0.636, abs=0.001) and a["30"]["sdX"] == pytest.approx(1.06e-3, abs=1e-5)
    assert a["60"]["bias"] == pytest.approx(a["60"]["bias2"], abs=0.02), "four standard errors of the Monte Carlo mean are 0.016"
    assert a["exponent"] == pytest.approx(4, abs=1e-6)
    assert a["parallax_03"] == pytest.approx(0.067, abs=5e-4) and a["parallax_10"] == pytest.approx(0.230, abs=5e-4)
    assert a["sd_par"] == pytest.approx(0.07, abs=0.005)
    assert a["rms_dF"] == pytest.approx(a["rms_dF_pred"], rel=0.05)
    assert 4 < 2 * 0.1**2 / a["sd_par"] ** 2 < 5, "five or more matches per patch before a depth correction pays"


def test_a4_registration(res):
    a = res["a4"]
    assert a["coarse"] == [7.0, -4.0]
    assert a["sd_actual"] == pytest.approx(a["bound"], rel=0.12) and a["sd_reported"] == pytest.approx(a["bound"], rel=0.05)
    assert a["sd_actual"] == pytest.approx(0.004, abs=0.0005)
    assert a["mean_z2"] == pytest.approx(2, abs=0.35) and a["cover95"] == pytest.approx(0.95, abs=0.04)
    assert a["dF_ratio"] == pytest.approx(2 / 1024, rel=0.2)


def test_a5_transform_covariance(res):
    flat, rel = res["a5"]["flat"], res["a5"]["relief"]
    assert flat["n"] == rel["n"] == 121
    assert flat["chi2"] == pytest.approx(1.3, abs=0.3) and 150 < rel["chi2"] < 300
    assert flat["dF"] == pytest.approx(flat["dF_transform"], rel=0.6) and flat["dF"] < 0.01
    assert rel["dF_transform"] == pytest.approx(0.04, abs=0.006)
    assert rel["dF_scatter"] == pytest.approx(0.25, abs=0.03)
    assert rel["dF"] == pytest.approx(0.34, abs=0.03)
    assert rel["dF"] / rel["dF_transform"] == pytest.approx(8, abs=1.2)
    assert rel["sd_left"][0] / rel["sd_transform"] == pytest.approx(11.6, abs=2)
    assert rel["sd_transform"] == pytest.approx(0.006, abs=0.001)
    assert 1 - rel["dF_scatter"] / rel["dF"] == pytest.approx(0.25, abs=0.07)
    assert flat["noise"] == pytest.approx(0.258, abs=0.002)
    assert rel["corner"] > 2 * rel["centre"]


def test_a6_pixels(res):
    a = res["a6"]
    assert a["rmse_exact"] < a["rmse"] < 0.6 * a["rmse_input"]
    assert a["mean_sd_exact"] == pytest.approx(a["rmse_exact"], rel=0.12)
    assert a["z2"] == pytest.approx(1.0, abs=0.25) and a["cover"] == pytest.approx(0.95, abs=0.03)
    assert a["corr_sd"] > 0.55
    assert a["err_corr"]["16"] > 0.4, "errors are shared across the tile"


def test_a7_plots(res):
    a = res["a7"]
    assert a["independent"]["cover"] == pytest.approx(0.15, abs=0.06) and a["independent"]["sd"] == pytest.approx(0.013, abs=0.002)
    assert a["independent"]["rmse"] == pytest.approx(0.19, abs=0.02)
    assert a["exact"]["sd"] == pytest.approx(0.174, abs=0.003) and 0.88 < a["exact"]["cover"] <= 1
    assert a["prob_unet"]["cover"] == pytest.approx(0.90, abs=0.04) and a["prob_unet"]["sd"] == pytest.approx(0.16, abs=0.015)
    assert a["prob_unet"]["sd"] > 8 * a["independent"]["sd"]
    assert a["shuffled_sd"] < 1.2 * a["independent"]["sd"], "shuffling destroys the coherence and keeps the marginals"
    assert a["held_out"]["cover"] == pytest.approx(0.95, abs=0.07)


def test_b1_own_registration(res):
    own = res["own"]
    if "skipped" in own:
        pytest.skip(own["skipped"])
    assert own["pair"]["uF_total"] >= own["pair"]["uF_transform"] > 0
    if own["standin"]:
        assert own["rel_gradient"] == pytest.approx(0.0102, abs=0.002)
        assert own["noise_free"]["uniform_F"] == pytest.approx([0, 0], abs=1e-6)
        assert own["noise_free"]["hot_spot"] == pytest.approx([0.014, -0.073], abs=0.003)
        assert abs(own["global_shift"][1]) > 5 * own["global_sd"][1], "significant against its own covariance, and wrong"
        p = own["pair"]
        assert p["ratio"] > 20 and p["uF_transform"] < 0.3 * p["uF_total"]
        assert p["uF_total"] / p["actual"] == pytest.approx(0.5, abs=0.1)
        assert p["s"][0] == pytest.approx(0.040, abs=0.006) and p["s16"][0] == pytest.approx(0.063, abs=0.008)
        assert p["sd_match"] == pytest.approx(0.0044, abs=0.0006) and p["sd_match16"] == pytest.approx(0.0097, abs=0.0015)


def test_b2_mosaic(res):
    own = res["own"]
    if "ortho_vs_frames" in own and own["standin"]:
        assert own["ortho_vs_frames"] < 0.01
    if "b2" not in own:
        pytest.skip("no reference that fills the frame")
    b = own["b2"]
    for blend in ("average", "feathered"):
        q = b[blend]
        assert q["cov_check"] < 1e-9, "the covariance term is exact"
        assert abs(q["per_frame"]["bias"]) < 0.01
        assert q["ortho_blended"]["bias"] == pytest.approx(q["cov_term"], abs=0.01)
    if own["standin"]:
        assert (b["d_centre"], b["d_mean"]) == pytest.approx((0.4004, 0.3844), abs=3e-4)
        assert b["average"]["ortho_centre"]["bias"] == pytest.approx(-4.0, abs=0.1)
        assert b["feathered"]["ortho_centre"]["bias"] == pytest.approx(-2.0, abs=0.1)
        assert b["feathered"]["ortho_mean"]["bias"] == pytest.approx(2.0, abs=0.1)
        assert abs(b["average"]["ortho_mean"]["bias"]) < 0.03
        assert b["average"]["cov_term"] == pytest.approx(0.011, abs=0.001)
        assert b["feathered"]["cov_term"] == pytest.approx(0.005, abs=0.001)
