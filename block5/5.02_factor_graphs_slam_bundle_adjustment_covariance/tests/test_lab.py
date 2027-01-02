"""Checkpoints for Lab 5.2. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_block(res):
    b = res["block"]
    assert (b["n_cam"], b["n_pts"], b["n_obs"]) == (28, 286, 2164) and b["mean_rays"] == pytest.approx(7.6, abs=0.05)


def test_a1_jacobian(res):
    assert res["a1"]["jac_rel_err"] < 1e-7, "compare your Jacobian with finite differences, block by block"


def test_a2_adjustment(res):
    a = res["a2"]
    assert a["iterations"] <= 7, "Gauss-Newton should converge quadratically here; slow convergence means a wrong Jacobian"
    assert a["ratio"] == pytest.approx(1.002, abs=0.002) and a["dof"] == 3401
    assert (a["n_reduced"], a["n_full"]) == (168, 1026)


def test_a3_marginals_against_monte_carlo(res):
    a = res["a3"]
    assert a["ratio_marg"] == pytest.approx([1, 1, 1], abs=0.03), "the marginal must match the scatter"
    assert a["ratio_cond"][0] == pytest.approx(3.0, abs=0.2) and a["ratio_cond"][2] == pytest.approx(1.62, abs=0.06)
    assert a["sd_marg_mm"][2] == pytest.approx(7.7, abs=0.05) and a["sd_cond_mm"][2] == pytest.approx(4.1, abs=0.05)
    assert a["cover_z"] == pytest.approx(0.95, abs=0.012) and a["cover_z_cond"] == pytest.approx(0.79, abs=0.02)
    assert abs(a["nees_mean"] - 168) < 4 * sqrt(2 * 168 / a["n_mc"]), "the whole camera covariance must be consistent"
    assert a["chi2_ratio"] == pytest.approx(1, abs=0.01)
    assert max(abs(r - 1) for r in a["ratio_marg"]) < 0.01, "notes, section 3: 'to within 1 %'"


def test_a3_pairs(res):
    near, far = res["a3pair"]["near"], res["a3pair"]["far"]
    assert near["corr"] == pytest.approx(0.71, abs=0.01) and far["corr"] == pytest.approx(0.38, abs=0.01)
    assert near["sd_mm"] == pytest.approx(6.1, abs=0.05) and near["sd_ind_mm"] == pytest.approx(11.0, abs=0.05)
    for p in (near, far):
        assert p["mc_mm"] == pytest.approx(p["sd_mm"], rel=0.04)


def test_a4_gauge(res):
    a = res["a4"]
    assert a["n_zero"] == 7 and a["null_err"] < 1e-12 and a["ev8"] > 1e6 * a["ev7"]
    assert a["s_transform_err"] < 1e-8
    d = a["datums"]
    assert [d[k]["z_med_mm"] for k in ("first", "middle", "inner")] == pytest.approx([27.8, 35.6, 6.5], abs=0.06)
    for k in ("u_ratio", "u_relief"):
        assert d["first"][k] == pytest.approx(d["middle"][k], rel=1e-5) and d["first"][k] == pytest.approx(d["inner"][k], rel=1e-5)
    assert d["inner"]["u_ratio"] == pytest.approx(1.24e-4, abs=0.005e-4)
    assert d["first"]["u_length_mm"] > 5 * d["inner"]["u_length_mm"], "a length in metres is not estimable"
    assert d["inner"]["mean_var"] < min(d["first"]["mean_var"], d["middle"]["mean_var"])
    # the explanation: scale dominates, tilt is second
    assert d["first"]["u_scale"] == pytest.approx(0.94e-3, abs=0.01e-3) and d["middle"]["u_scale"] == pytest.approx(1.15e-3, abs=0.01e-3)
    assert (d["first"]["z_scale_mm"], d["middle"]["z_scale_mm"]) == pytest.approx((28.4, 34.7), abs=0.1)
    assert (d["first"]["z_rot_mm"], d["middle"]["z_rot_mm"]) == pytest.approx((14, 4), abs=0.5)


def test_a5_control_and_gnss(res):
    a = res["a5"]
    z = {k: (v["known"]["z"], v["est"]["z"]) for k, v in a.items()}
    assert z["GNSS"] == pytest.approx((15.5, 44.3), abs=0.1)
    assert z["5 GCP"] == pytest.approx((10.9, 11.0), abs=0.06)
    assert z["GNSS + 1 GCP"] == pytest.approx((11.6, 15.7), abs=0.06)
    assert z["GNSS + 5 GCP"] == pytest.approx((7.7, 8.8), abs=0.06)
    assert a["GNSS"]["est"]["sd_f"] == pytest.approx(2.9, abs=0.02)
    for v in a.values():
        assert v["est"]["z"] >= v["known"]["z"], "one more unknown cannot reduce a marginal"


def test_a5_mean_of_check_points(res):
    a = res["a5_mean"]
    assert a["n"] == 95 and a["sd_mean_mm"] == pytest.approx(13.6, abs=0.05) and a["sd_one_mm"] == pytest.approx(15.5, abs=0.05)
    assert a["corr"] == pytest.approx(0.77, abs=0.005) and a["centre_mm"] == pytest.approx(14.9, abs=0.06)
    assert a["sd_one_mm"] / sqrt(95) == pytest.approx(1.6, abs=0.02)


def test_a5_errors_outside_the_model(res):
    a = res["a5b"]
    ok, bias, foc = a["nothing wrong"], a["GNSS 50 mm too high"], a["f 0.1 % too long"]
    assert bias["mean_mm"] - ok["mean_mm"] == pytest.approx(50, abs=0.01) and bias["chi2"] == pytest.approx(ok["chi2"], abs=1e-3)
    assert (ok["mean_mm"], foc["mean_mm"]) == pytest.approx((-16.1, -44.7), abs=0.06)
    assert foc["mean_mm"] - ok["mean_mm"] == pytest.approx(-28.6, abs=0.1)
    assert foc["chi2"] - ok["chi2"] == pytest.approx(1.0, abs=0.3), "a focal length error is almost invisible"
    dis = a["unmodelled distortion"]
    assert dis["mean_mm"] == pytest.approx(-43.3, abs=0.1) and dis["stated_mm"] == pytest.approx(7.7, abs=0.06)
    assert dis["chi2"] == pytest.approx(3785, abs=1) and dis["dof"] == 3401
    assert 0.3 * sqrt(dis["ratio"]) == pytest.approx(0.32, abs=0.005)
    assert abs(a["same, f estimated"]["mean_mm"]) < 0.5 * abs(dis["mean_mm"])
    assert abs(a["no distortion, 5 GCP"]["mean_mm"]) < 2 * 7.7


def test_a6_base_height(res):
    a = res["a6"]
    for v in a["two"].values():
        assert v["mc_mm"] == pytest.approx(v["formula_mm"], rel=0.04)
    assert a["two"]["4.5"]["formula_mm"] == pytest.approx(42.4, abs=0.05)
    assert a["block_ratio_median"] == pytest.approx(1.0, abs=0.02)
    assert min(a["block_ratio_range"]) > 0.94 and max(a["block_ratio_range"]) < 1.06
    o = a["overlap"]
    assert [o[k]["n_img"] for k in ("0.6", "0.9")] == [16, 52]
    assert (o["0.6"]["z_cond_mm"], o["0.9"]["z_cond_mm"]) == pytest.approx((5.3, 3.0), abs=0.06)
    assert (o["0.6"]["z_mm"], o["0.9"]["z_mm"]) == pytest.approx((21.2, 11.0), abs=0.06)
    assert np.all(np.diff([o[k]["z_mm"] for k in ("0.6", "0.7", "0.8", "0.9")]) < 0)


def test_b1_gtsam(res):
    b = res["b1"]
    if not b["available"]:
        pytest.skip("GTSAM is not installed")
    assert b["n_factors"] == 2164 + 28 + 5
    assert b["dX_um"] < 10 and b["rel_points"] < 1e-4
    assert b["rel_cams"] < 1e-4, "did you rotate the translation part from the camera frame to the world frame?"
    assert b["chi2"] == pytest.approx(res["a2"]["chi2"], abs=1e-2)


def test_b2_incremental(res):
    if not res["b1"]["available"]:
        pytest.skip("GTSAM is not installed")
    b = res["b2"]
    new, end, closed = (np.array(b[k]) for k in ("sd_new", "sd_end", "sd_closed"))
    assert b["diff_mm"] < 0.1 and end == pytest.approx(np.array(b["sd_batch"]), rel=1e-3)
    assert (new[1:7].min(), new[6]) == pytest.approx((22, 53), abs=0.6) and new[13] == pytest.approx(30, abs=0.6)
    assert new.max() == pytest.approx(81, abs=0.6) and new.argmax() == 21
    assert (end[21], closed[21]) == pytest.approx((80, 54), abs=0.6)
    assert np.all(end <= new + 1e-6), "smoothing: later images cannot increase a marginal"
    assert np.all(closed <= end + 1e-6)


def test_c_own_block(res):
    o = res["own"]
    assert o["check"]["orthonormal"] < 1e-6 and o["check"]["det_min"] > 0.999
    assert o["transposed_best"] == "transposed"
    if "variance_factor" in o:
        assert o["moved_m"] < 0.5 and o["half_att"] >= 1, "fewer tie points cannot improve a camera"
    if o["example"]:
        assert o["check"]["best"] == "as given" and o["moved_m"] < 1e-4
        assert abs(o["variance_factor"] - 1) < 4 * sqrt(2 / o["dof"])
        assert o["half_att"] < 1.6
    if o["example"] and o["standin"]:
        assert o["frame"] == [64, 80] and (o["n_img"], o["n_pts"]) == (15, 140)
        assert o["check"]["rms"]["as given"] < 0.3 and o["check"]["rms"]["transposed"] > 5
        assert o["half_att"] == pytest.approx(1.15, abs=0.01)
