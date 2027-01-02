"""Checkpoints for Lab 2.1. They mark the numbers in results.json."""
from math import exp, sqrt

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = __import__("pathlib").Path(__file__).resolve().parents[1]
REQ = 0.00147          # requirement on the band depth, relative (Week 1.7)


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_kernels_and_prior_samples(res):
    a = res["a1"]
    assert a["k_at_r1"] == pytest.approx([exp(-0.5), (1 + sqrt(5) + 5 / 3) * exp(-sqrt(5)), (1 + sqrt(3)) * exp(-sqrt(3)), exp(-1)], rel=1e-9)
    theory = {"squared exponential": 2 * (1 - exp(-0.005)), "Matern 5/2": None, "Matern 1/2": 2 * (1 - exp(-0.1))}
    for name, inc in a["increments"].items():
        assert inc["sampled"] == pytest.approx(inc["theory"], rel=0.06), "2000 samples: the increments follow 2 (k(0) - k(h))"
        if theory[name] is not None:
            assert inc["theory"] == pytest.approx(theory[name], rel=1e-4)
    ratio = a["increments"]["Matern 1/2"]["theory"] / a["increments"]["squared exponential"]["theory"]
    assert ratio == pytest.approx(19, abs=0.5), "the exponential kernel is about twenty times rougher over h = 0.1"
    assert a["increments"]["Matern 5/2"]["theory"] / a["increments"]["squared exponential"]["theory"] == pytest.approx(5 / 3, rel=0.02)


def test_a2_posterior(res):
    a = res["a2"]
    assert a["worked_mean"] == pytest.approx([0.0465, -0.0476], abs=1e-4)
    assert a["worked_sd"] == pytest.approx([0.1733, 0.2587], abs=1e-4)
    short, right, long_ = a["by_ell"]["0.1"], a["by_ell"]["1.5"], a["by_ell"]["10.0"]
    assert short["coverage"] > 0.97 and short["sd_mid"] > 3.0, "a short length-scale: honest and useless"
    assert right["rmse"] < 0.25 and right["coverage"] > 0.85 and right["rmse"] < short["rmse"] / 4
    assert long_["coverage"] < 0.35 and long_["rmse"] > 2 * right["rmse"], "a long length-scale: narrow and wrong"
    assert long_["sd_mid"] < right["sd_mid"]


def test_a2_weight_space(res):
    w = res["a2"]["weight_space"]
    for M in ("8", "15", "29", "57"):
        assert w[M]["mean_diff"] < 1e-8 and w[M]["var_diff"] < 1e-8, "weight space and function space are one model"
    assert w["8"]["kernel_error"] == pytest.approx(0.12, abs=0.02)
    assert w["15"]["kernel_error"] < 1e-4 and w["29"]["kernel_error"] < 1e-9
    assert (w["8"]["spacing"], w["15"]["spacing"], w["29"]["spacing"], w["57"]["spacing"]) == pytest.approx((2.0, 1.0, 0.5, 0.25))


def test_a3_marginal_likelihood(res):
    a = res["a3"]
    ells = ("0.1", "0.3", "1.0", "1.5", "3.0", "10.0")
    fit = [a["by_ell"][e]["fit"] for e in ells]
    comp = [a["by_ell"][e]["complexity"] for e in ells]
    total = [a["by_ell"][e]["total"] for e in ells]
    assert ells[int(np.argmax(fit))] == "0.3" and ells[int(np.argmax(total))] == "1.5"
    assert all(np.diff(comp) > 0), "the complexity term favours long length-scales"
    assert fit[1] == pytest.approx(-3.0, abs=0.1) and comp[0] == pytest.approx(-16.6, abs=0.1) and comp[-1] == pytest.approx(15.7, abs=0.1)
    assert fit[-1] == pytest.approx(-111, abs=1) and total[3] == pytest.approx(-9.5, abs=0.05)
    assert a["grad_error"] < 1e-5
    assert (a["s"], a["ell"], a["noise"]) == pytest.approx((3.48, 1.60, 0.180), rel=0.02)
    assert a["lml"] == pytest.approx(-8.99, abs=0.01) and max(a["optima"]) - min(a["optima"]) < 0.01
    assert a["lml"] > total[3]
    assert a["yKy"] == pytest.approx(12.0, abs=1e-3), "free overall scale: y' Ky^-1 y = N"
    assert a["noise_from_rss"] == pytest.approx(a["noise"], rel=1e-3), "free noise: sigma^2 = RSS / (N - gamma)"
    assert a["gamma"] == pytest.approx(4.8, abs=0.05)
    assert a["coverage"] > 0.85 and a["rmse"] < 0.25


def test_a3_plug_in(res):
    p = res["a3"]["plug_in"]
    for key in ("6_3.6", "12_3.6", "48_3.6", "48_14.4"):
        assert p[key]["coverage_true"] == pytest.approx(0.95, abs=0.025), "with the true hyperparameters the coverage is exact on average"
        assert p[key]["coverage_fitted"] < p[key]["coverage_true"] + 0.005
    assert p["6_3.6"]["coverage_fitted"] == pytest.approx(0.58, abs=0.10), "three hyperparameters from six points"
    assert p["12_3.6"]["coverage_fitted"] == pytest.approx(0.90, abs=0.04)
    assert p["48_3.6"]["coverage_fitted"] == pytest.approx(0.93, abs=0.03)
    assert p["48_14.4"]["coverage_fitted"] == pytest.approx(0.93, abs=0.03)
    assert p["6_3.6"]["coverage_fitted"] < p["12_3.6"]["coverage_fitted"] < p["48_3.6"]["coverage_fitted"] + 0.02
    assert (3.6 / 1.6, 14.4 / 1.6) == pytest.approx((2.25, 9.0)), "length-scales spanned by the two intervals"
    width = lambda k: p[k]["ell_q90"] - p[k]["ell_q10"]
    assert width("48_3.6") > 0.7 * width("12_3.6"), "more points on the same interval hardly help the length-scale"
    assert width("48_14.4") < 0.6 * width("48_3.6"), "more length-scales do"
    assert (p["12_3.6"]["ell_q10"], p["12_3.6"]["ell_q90"]) == pytest.approx((1.21, 2.44), abs=0.2)
    assert (p["48_3.6"]["ell_q10"], p["48_3.6"]["ell_q90"]) == pytest.approx((1.26, 2.38), abs=0.2)
    assert (p["48_14.4"]["ell_q10"], p["48_14.4"]["ell_q90"]) == pytest.approx((1.41, 1.85), abs=0.1)


def test_a4_kriging(res):
    near, far = res["a4"]["kriging"]["near"], res["a4"]["kriging"]["far"]
    for k in (near, far):
        assert k["sum_w_ordinary"] == pytest.approx(1.0, abs=1e-9)
        assert k["mean_gp_flat"] == pytest.approx(k["mean_ordinary"], abs=1e-3), "k + b^2 is ordinary kriging"
        assert k["sd_gp_flat"] == pytest.approx(k["sd_ordinary"], abs=1e-3)
        assert k["sd_ordinary"] >= k["sd_simple"] - 1e-12
    assert near["sum_w_simple"] == pytest.approx(0.961, abs=0.005)
    assert far["sum_w_simple"] == pytest.approx(0.0, abs=1e-4) and far["mean_simple"] == pytest.approx(0.0, abs=1e-4)
    assert far["sd_simple"] == pytest.approx(0.30, abs=1e-4)
    assert far["mean_ordinary"] == pytest.approx(0.858, abs=0.005) and far["sd_ordinary"] == pytest.approx(0.373, abs=0.002)


def test_a4_kalman(res):
    k = res["a4"]["kalman"]
    assert k["mean_diff"] < 1e-9 and k["var_diff"] < 1e-10, "the smoother returns the GP posterior"
    assert k["lml_kalman"] == pytest.approx(k["lml_gp"], abs=1e-7)
    assert k["mean_diff_2000"] < 1e-8
    assert k["seconds_cholesky"] > 0 and k["seconds_kalman"] > 0


def test_a5_gpytorch(res, ):
    a, a3 = res["a5"], res["a3"]
    assert a["lml_library"] == pytest.approx(a["lml_own"], abs=1e-4)
    assert a["lml_own"] == pytest.approx(a3["by_ell"]["1.5"]["total"], abs=1e-9)
    assert a["mean_diff"] < 1e-5 and a["var_diff"] < 1e-5
    assert a["adam_3000"]["theta"] == pytest.approx([a3["s"], a3["ell"], a3["noise"]], rel=0.002), "3000 steps agree to about 0.1 %"
    assert a["adam_3000"]["lml"] == pytest.approx(a3["lml"], abs=0.005)
    assert a["adam_300"]["lml"] <= a["adam_3000"]["lml"] <= a3["lml"] + 1e-4
    # the run quoted in the solution: 300 steps are not a maximum
    assert a["adam_300"]["lml"] == pytest.approx(a3["lml"] - 0.30, abs=0.1)
    assert a["adam_300"]["theta"][0] == pytest.approx(2.60, abs=0.15)
    assert a["adam_300"]["theta"][1] == pytest.approx(a3["ell"], rel=0.09) and a["adam_300"]["theta"][2] == pytest.approx(a3["noise"], rel=0.02)


def test_a6_emulator_accuracy(res):
    se, ma = res["a6"]["se"], res["a6"]["matern52"]
    for emu in (se, ma):
        rmse = [emu[n]["rmse_rel"] for n in ("10", "20", "40", "80")]
        assert all(np.diff(rmse) < 0), "more runs, smaller error"
        assert emu["10"]["max_rel"] > 10 * REQ and emu["20"]["max_rel"] > REQ
    assert se["40"]["max_rel"] < REQ / 2 and ma["40"]["max_rel"] > REQ and ma["80"]["max_rel"] < REQ
    assert se["20"]["max_rel"] == pytest.approx(0.0072, rel=0.15) and ma["80"]["max_rel"] == pytest.approx(0.0006, rel=0.25)
    d = res["a6"]["designs"]
    assert len(d["se"]["max_rel"]) == 6
    assert max(d["se"]["max_rel"]) < REQ and min(d["matern52"]["max_rel"]) > REQ, "the verdict at 40 runs does not depend on the design"
    assert min(d["se"]["max_rel"]) == pytest.approx(0.0002, abs=0.0001) and max(d["se"]["max_rel"]) == pytest.approx(0.0008, abs=0.0002)
    assert min(d["matern52"]["max_rel"]) == pytest.approx(0.0018, abs=0.0003) and max(d["matern52"]["max_rel"]) == pytest.approx(0.0042, abs=0.0005)
    assert d["se"]["max_rel"][0] == pytest.approx(se["40"]["max_rel"], rel=1e-6)


def test_a6_emulator_intervals(res):
    se, ma, chk = res["a6"]["se"], res["a6"]["matern52"], res["a6"]["checks"]
    assert se["10"]["coverage"] == pytest.approx(0.40, abs=0.12) and se["20"]["coverage"] == pytest.approx(0.49, abs=0.12)
    assert se["10"]["sd_z"] == pytest.approx(3.0, abs=0.5) and se["20"]["sd_z"] == pytest.approx(2.4, abs=0.4)
    assert se["10"]["loo_sd_z"] == pytest.approx(1.2, abs=0.25) and se["20"]["loo_sd_z"] == pytest.approx(0.8, abs=0.25), \
        "leave-one-out does not see the overconfidence at small n"
    assert se["40"]["coverage"] > 0.90 and se["80"]["coverage"] > 0.97 and se["80"]["sd_z"] == pytest.approx(0.5, abs=0.15)
    for n in ("20", "40", "80"):
        assert ma[n]["coverage"] > 0.97 and 0.25 < ma[n]["sd_z"] < 0.6, "Matern 5/2 is conservative from 20 runs on"
    for n in ("40", "80"):
        assert se[n]["log_score"] < ma[n]["log_score"] and se[n]["crps"] < ma[n]["crps"], "the proper scores prefer the squared exponential"
    d = res["a6"]["designs"]
    assert min(d["se"]["coverage"]) > 0.88 and sum(c > 0.98 for c in d["se"]["coverage"][1:]) == 5, "conservative for the other five designs"
    assert chk["sd_rel_median"] == pytest.approx(0.000018, rel=0.3) and REQ / chk["sd_rel_median"] == pytest.approx(82, rel=0.3)
    assert chk["s"] == pytest.approx(47, rel=0.25) and ma["40"]["s"] == pytest.approx(exp(5), rel=0.02)
    assert chk["condition"] > 1e10
    # the 80-run error has reached the level of the nugget floor
    assert chk["nugget_floor_rel"] == pytest.approx(1.1e-5, rel=0.1) and REQ / chk["nugget_floor_rel"] > 100
    assert se["80"]["rmse_rel"] == pytest.approx(chk["nugget_floor_rel"], rel=0.3)


def test_a6_checks(res):
    chk, se = res["a6"]["checks"], res["a6"]["se"]
    assert chk["loo_first"] == pytest.approx(chk["loo_first_brute"], abs=1e-8), "leave-one-out in closed form equals refitting"
    assert sum(chk["pit_counts"]) == 400 and len(chk["pit_counts"]) == 10
    assert chk["doubling"]["20_40"] == pytest.approx(se["20"]["max_rel"], rel=0.25), "successive emulators reveal the error of the smaller one"
    assert chk["doubling"]["40_80"] == pytest.approx(se["40"]["max_rel"], rel=0.35)
    assert chk["doubling"]["20_40"] == pytest.approx(0.0073, rel=0.15) and chk["doubling"]["40_80"] == pytest.approx(0.0005, rel=0.3)
    out = chk["outside"]
    assert abs(out["rel_error"]) > 3 * REQ and abs(out["rel_error"]) == pytest.approx(0.005, abs=0.002)
    assert abs(out["z"]) == pytest.approx(4.4, abs=1.0) and out["sd_ratio"] == pytest.approx(38, rel=0.35), \
        "outside the design the error is several stated standard deviations"


def test_b_own_flat_field(res):
    own = res["own"]
    if not own["has_reference"]:
        pytest.skip("no reference frames in the manifest")
    assert own["cameras"], "reference frames were found but no camera was analysed"
    for cam, c in own["cameras"].items():
        assert c["gp_amplitude"] >= 0 and c["white_pixel"] > 0 and c["gp_lengthscale_px"] > 0
        assert c["delta_lml"] > -1.0, "adding the smooth residual cannot lower the maximised marginal likelihood"
        assert c["white_pixel"] <= c["white_pixel_without_gp"] * 1.05
        assert -1 <= c["lag1"] <= 1 and len(c["coef"]) == 3
    if own["standin"]:
        cin, cout = own["cameras"]["in"], own["cameras"]["out"]
        # the in-band camera: a smooth residual that the parametric model misses
        assert cin["delta_lml"] == pytest.approx(112, abs=15) and cin["gp_lengthscale_px"] == pytest.approx(28, abs=5)
        assert cin["white_pixel"] == pytest.approx(cin["temporal_pixel"], rel=0.10)
        assert cin["white_pixel"] == pytest.approx(0.00156, abs=0.00006) and cin["white_pixel_se"] == pytest.approx(0.00006, abs=0.00001)
        assert cin["temporal_pixel"] == pytest.approx(0.00151, abs=0.00002) and cin["white_pixel_without_gp"] == pytest.approx(0.0028, abs=0.0002)
        assert cin["plot10_corr5"] == pytest.approx(0.63, abs=0.08) and cin["plot10_ratio"] == pytest.approx(0.77, abs=0.06), \
            "the errors of the smooth part are correlated: a plot mean keeps most of a pixel's uncertainty"
        assert cin["coef_sd"][1] / cin["coef_sd_without_gp"][1] == pytest.approx(8, abs=1.5)
        assert cin["coef_sd"][2] / cin["coef_sd_without_gp"][2] == pytest.approx(4.5, abs=1.0)
        t = cin["against_truth"]
        assert t["raw frame"]["rms"] == pytest.approx(0.0015, abs=0.0001)
        assert t["vignetting model alone"]["rms"] == pytest.approx(0.0006, abs=0.0001) and t["vignetting model alone"]["max"] == pytest.approx(0.005, abs=0.0005)
        assert t["vignetting model alone"]["max"] > 3 * REQ
        assert t["vignetting model + GP"]["rms"] == pytest.approx(0.00017, abs=0.00005) and t["vignetting model + GP"]["max"] == pytest.approx(0.0017, abs=0.0005)
        assert t["polynomial of degree 6"]["rms"] == pytest.approx(0.00013, abs=0.00003) and t["polynomial of degree 6"]["max"] == pytest.approx(0.00085, abs=0.0002)
        assert t["coverage"] == pytest.approx(0.95, abs=0.05) and t["max_abs_z"] == pytest.approx(4.4, abs=1.0) and t["max_abs_z_radius"] > 0.8
        # the continuum camera: a control with nothing to find
        assert abs(cout["delta_lml"]) < 2 and cout["gp_rms"] < 1e-4 and cout["gp_amplitude"] < 2e-5
        assert (6 + 1) * (6 + 2) // 2 == 28, "coefficients of a polynomial surface of degree 6"
        assert abs(cout["coef"][1]) < 2 * cout["coef_sd"][1] and abs(cout["coef"][2]) < 2 * cout["coef_sd"][2]
        for c in (cin, cout):
            assert c["chi2_pixel"] == pytest.approx(1.0, abs=0.06), "no pixel non-uniformity in the stand-in's reference frames"
            assert abs(c["lag1"]) < c["lag1_se"], "the pixel residual is white"
        assert (cin["chi2_pixel"], cout["chi2_pixel"]) == pytest.approx((1.00, 1.02), abs=0.01)
        assert own["u_ratio_median"] == pytest.approx(0.00015, abs=0.00003) and own["u_ratio_max"] == pytest.approx(0.00044, abs=0.0001)
        assert own["u_ratio_max"] < REQ
