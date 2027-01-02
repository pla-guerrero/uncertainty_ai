"""Checkpoints for Project 1. They mark the numbers in results.json.

Structural checks apply to any data. Checks against known values apply to the synthetic stand-in
and are conditional on results["standin"]. Tolerances of Monte Carlo quantities are set from the
number of draws.
"""
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
FORMS = {"independent", "structured", "common", "differential"}
NAMES = ["frame noise", "calibration line", "spectrometer scale", "reference ratio map", "flat-field residual",
         "session differential", "time since reference", "band depth from a model", "path height"]

# default scene of the stand-in's flights (uqcourse.simulator.Scene), for first-principles estimates of budget rows
E_OUT, D, R = 1200.0, 0.40, 0.40
KAPPA_R, KAPPA_F = 0.8e-4, 4.0e-4


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def need(res, *keys):
    """Skip a test when the data set did not have the product it marks."""
    node = res
    for k in keys:
        if not isinstance(node, dict) or k not in node or node[k] in (None, {}, []):
            pytest.skip(f"results have no {'/'.join(keys)} for this data set")
        node = node[k]
    return node


def test_m0_inventory(res):
    d = res["data"]
    assert isinstance(res["standin"], bool)
    assert d["n_levels"] >= 1 and d["plot_size"] >= 1 and 0 < d["u_scale"] < 0.2
    for name, q in d["exposure_ratio"].items():
        assert q > 0, f"exposure ratio of {name}"
    for name, (ny, nx) in d["window"].items():
        assert ny * nx <= 96 * 128, "the window limits the size of the dense Jacobian"
    if res["standin"]:
        assert (d["flight_reference"], d["flight_irradiance"]) == ("flight_fov", "flight_demo")
        assert d["n_levels"] == 3 and d["has_dark"] and d["u_scale"] == pytest.approx(0.02)
        assert d["window"] == {"flight_fov": [64, 80], "flight_demo": [64, 80]}
        assert all(q == 1.0 for q in d["exposure_ratio"].values())


def test_m1_noise_model(res):
    for cam in ("in", "out"):
        n = res["noise"][cam]
        assert n["K"] > 0 and n["u_K"] > 0 and n["read_noise"] >= 0
        if res["standin"]:
            assert n["K"] == pytest.approx(0.5, abs=4 * n["u_K"]), "gain of the stand-in's cameras"
            assert n["u_K"] < 0.003
            assert n["read_noise"] == pytest.approx(4.0, abs=0.15)
            checks = [v for k, v in n.items() if k.startswith("check_")]
            assert len(checks) == 2
            for ratio in checks:       # 6 frames, 5120 pixels: the variance ratio is good to about 1 %
                assert ratio == pytest.approx(1.0, abs=0.05), "the noise model must predict the flight frames' variance"


@pytest.mark.parametrize("variant", ["exercised", "full"])
def test_m2_calibration_posterior(res, variant):
    c = res["calibration"][variant]
    V, m = np.array(c["cov"]), np.array(c["mean"])
    assert V.shape == (4, 4) and np.allclose(V, V.T, rtol=1e-9, atol=1e-12)
    # positive definite: judged on the correlation matrix, because the covariance mixes DN^2 with (DN per radiance)^2
    sd = np.sqrt(np.diag(V))
    assert np.linalg.eigvalsh(V / np.outer(sd, sd)).min() > 0
    assert sd == pytest.approx(c["sd"], rel=1e-9)
    assert np.all(np.array(c["sd_line"]) <= sd * (1 + 1e-9)), "the scale term can only add variance"
    assert m[1] > 0 and m[3] > 0
    for cam in ("in", "out"):
        assert -1 <= c["corr_offset_gain"][cam] <= 1
    assert -1 <= c["corr_gains"] <= 1 and c["u_common"] > 0 and c["u_differential"] > 0
    assert c["ratio"] == pytest.approx(m[1] / m[3])
    # the modes, recomputed from the covariance (Week 1.6, Result 2)
    T = np.array([[0, 0.5 / m[1], 0, 0.5 / m[3]], [0, 1 / m[1], 0, -1 / m[3]]])
    M = T @ V @ T.T
    assert (c["u_common"], c["u_differential"]) == pytest.approx((sqrt(M[0, 0]), sqrt(M[1, 1])), rel=1e-4)
    prior = res["calibration"]["prior"]
    assert sd[0] <= prior["offset_sd"] * (1 + 1e-9) and sd[2] <= prior["offset_sd"] * (1 + 1e-9)


def test_m2_calibration_standin(res):
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    ex, full = res["calibration"]["exercised"], res["calibration"]["full"]
    for c in (ex, full):
        m, sd = np.array(c["mean"]), np.array(c["sd"])
        # true gains 300 and 290 DN per radiance unit; the spectrometer's scale error is one draw of 2 %
        assert abs(m[1] - 300.0) < 4 * sd[1] and abs(m[3] - 290.0) < 4 * sd[3]
        assert abs(m[0]) < 4 * sd[0] and abs(m[2]) < 4 * sd[2], "the true offsets are zero after dark subtraction"
        assert abs(c["ratio"] / (300.0 / 290.0) - 1) < 4 * c["u_differential"], "the ratio of the gains is free of the scale"
        assert c["u_common"] == pytest.approx(0.02, rel=0.01)
        assert 3e-5 < c["u_differential"] < 1e-4
        assert c["corr_gains"] > 0.9999
        assert sd[1] / m[1] == pytest.approx(0.02, rel=0.01)
    # without the level-to-level term: offset and gain anti-correlated as for a flat prior, -mean(L)/rms(L)
    L = np.array(res["calibration"]["points"]["in"]["radiance"])
    flat = -L.mean() / sqrt(np.mean(L**2))
    assert flat == pytest.approx(-0.944, abs=0.001)
    for cam in ("in", "out"):
        assert ex["corr_offset_gain"][cam] == pytest.approx(flat, abs=0.02)
        assert abs(full["corr_offset_gain"][cam]) < 0.3, "with the assumed term the offset is set by the prior"
    # with it: three levels, each off by 0.2 %, offset held by the prior -> 0.2 % / sqrt(3) per gain
    for i in (1, 3):
        assert full["sd_line"][i] / full["mean"][i] == pytest.approx(0.002 / sqrt(3), rel=0.03)
        assert ex["sd_line"][i] / ex["mean"][i] < 1e-4
    assert all(1.0 < f < 2.0 for f in res["calibration"]["prior_to_posterior_offset"])
    assert res["calibration"]["attenuation"] < 1e-4


def test_m3_reference_map(res):
    r = need(res, "reference")
    assert r["degree"] in (2, 4, 6, 8) and r["n_terms"] == (r["degree"] + 1) * (r["degree"] + 2) // 2
    assert 0 < r["u_rho_fit_rel"] < r["u_rho_raw_rel"]
    if res["standin"]:
        assert r["n_frames"] == 10 and r["degree"] == 6 and r["degree_week17_rule"] == 6
        chi2 = r["chi2_by_degree"]
        nu = 64 * 80 - 28
        assert chi2["6"] == pytest.approx(1.0, abs=4 * sqrt(2 / nu)), "degree 6 leaves residuals consistent with noise"
        assert chi2["2"] > 5 and chi2["4"] > 1 + 3 * sqrt(2 / nu)
        assert r["u_rho_raw_rel"] == pytest.approx(0.00178, abs=0.00008), "Week 1.7, worked example: 0.176 % per pixel"
        assert r["u_rho_raw_rel"] / r["u_rho_fit_rel"] > 10
        assert (r["rho_min"], r["rho_max"]) == pytest.approx((0.387, 0.414), abs=0.002)
        assert r["dev_max"] < 0.00147, "the fitted map meets the requirement of Week 1.7 everywhere"
        assert r["dev_rms"] < 3e-4 and abs(r["dev_mean"]) < 3e-4


def test_m4_effects_table(res):
    effects = {e["name"]: e for e in res["effects"]}
    assert set(NAMES) <= set(effects), "rows may be added, not dropped"
    for e in effects.values():
        for dim in ("band", "pixel", "frame", "flight"):
            assert e[dim] in FORMS, f"{e['name']}: structure along {dim} is not filled in"
        assert e["routes"] and e["evaluation"] and e["distribution"] and e["size"]
    assert [effects["frame noise"][d] for d in ("band", "pixel", "frame", "flight")] == ["independent"] * 4
    assert [effects["spectrometer scale"][d] for d in ("band", "pixel", "frame", "flight")] == ["common"] * 4
    assert effects["reference ratio map"]["pixel"] == "structured", "a fitted surface correlates its pixels"
    assert (effects["flat-field residual"]["pixel"], effects["flat-field residual"]["frame"]) == ("independent", "common")
    assert effects["time since reference"]["band"] == "differential" and effects["time since reference"]["pixel"] == "common"
    assert "reference" not in effects["band depth from a model"]["routes"]
    assert "irradiance" not in effects["reference ratio map"]["routes"]


def test_m4_law_of_propagation_against_monte_carlo(res):
    prop = need(res, "propagation")
    se = prop["se_ratio"]
    routes = [k for k in prop if k in ("reference", "irradiance")]
    if not routes:
        pytest.skip("no flight could be processed for this data set")
    for route in routes:
        for variant in ("exercised", "full"):
            p = prop[route][variant]
            assert p["n_draws"] >= 4000 and se == pytest.approx(1 / sqrt(2 * p["n_draws"]))
            # per pixel the median over thousands of pixels; per plot every single ratio: the brief's 5 %, over four standard errors
            assert p["ratio_pixel"] == pytest.approx(1.0, abs=0.03)
            assert 0.95 < p["ratio_plot_min"] <= p["ratio_plot_max"] < 1.05
            assert abs(p["mean_shift_plot"]) < 4 * p["se_shift"] + 1e-3, "a shift of the mean beyond Monte Carlo noise needs an explanation"


def test_m4_second_order_term(res):
    p = need(res, "propagation", "irradiance")
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    # F'' with respect to the relative depth error is -2 d^2 (L_out - F) / (1 - d)^2; times u^2 / 2
    expected = -(R * E_OUT / pi) * D**2 / (1 - D) ** 2 * 0.01**2
    assert expected == pytest.approx(-0.0068, abs=0.0001)
    assert p["second_order_shift"] == pytest.approx(expected, rel=0.05)
    assert abs(p["second_order_shift"]) < p["full"]["se_shift"], "4000 draws cannot resolve the curvature"
    assert p["draws_to_resolve"] > 1e5


def test_m4_library_cross_check(res):
    pu = need(res, "punpy")
    lib, own = pu["library"], pu["scratch"]
    assert pu["n_pixels"] == res["data"]["plot_size"] ** 2
    # punpy's components come from 20 000 draws: about 0.5 % each
    assert lib["ran"] == pytest.approx(own["ran"], rel=0.03)
    assert lib["str"] == pytest.approx(own["str"], rel=0.03)
    assert lib["sys"] == pytest.approx(own["sys"], rel=0.05)
    assert lib["plot_mean"] == pytest.approx(own["plot_mean"], rel=0.01)


def test_m5_budget_structure(res):
    budget = need(res, "budget")
    for route, variants in budget.items():
        for variant, b in variants.items():
            eff = b["effects"]
            assert sum(e["share_pixel"] for e in eff.values()) == pytest.approx(1.0, abs=1e-6)
            assert sum(e["share_plot"] for e in eff.values()) == pytest.approx(1.0, abs=1e-6)
            assert 0 < b["total_plot"] <= b["total_pixel"]
            assert b["total_plot_4_flights"] <= b["total_plot"] * (1 + 1e-9)
            assert b["top3_pixel"][0] == max(eff, key=lambda n: eff[n]["share_pixel"])
            assert b["top3_plot"][0] == max(eff, key=lambda n: eff[n]["share_plot"])
            for name in ("frame noise", "flat-field residual"):
                assert eff[name]["u_plot"] <= eff[name]["u_pixel"], "averaging pixels reduces what is independent between them"
    for route, h in res["headline"].items():
        f = budget[route]["full"]
        assert (h["u_pixel"], h["u_plot"]) == (f["total_pixel"], f["total_plot"])
        assert h["rel_plot"] == pytest.approx(f["total_plot"] / f["F_median"])


def test_m5_budget_standin_reference_route(res):
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    ex, full = res["budget"]["reference"]["exercised"], res["budget"]["reference"]["full"]
    e, F = full["effects"], full["F_median"]
    a = res["assumed"]
    assert F == pytest.approx(1.10, abs=0.03)
    assert full["top3_pixel"] == ["frame noise", "flat-field residual", "time since reference"]
    assert full["top3_plot"] == ["time since reference", "spectrometer scale", "frame noise"]
    assert ex["top3_plot"][0] == "spectrometer scale" and ex["top3_pixel"][0] == "frame noise"
    # first-principles sizes of the rows
    assert e["spectrometer scale"]["u_pixel"] == pytest.approx(0.02 * F, rel=0.03), "common mode: 2 % of F"
    assert e["frame noise"]["u_plot"] == pytest.approx(e["frame noise"]["u_pixel"] / 16, rel=0.03), "256 independent pixels"
    assert e["flat-field residual"]["u_plot"] == pytest.approx(e["flat-field residual"]["u_pixel"] / 16, rel=0.03)
    half_width = a["drift_rel_per_min"] * a["dt_max_min"]
    G = R * D * E_OUT / pi / (1 - D)                       # 101.86 on the optical axis; smaller off axis, where d is smaller
    assert e["time since reference"]["u_pixel"] == pytest.approx(G * half_width / sqrt(3), rel=0.10)
    assert e["time since reference"]["u_plot"] == pytest.approx(e["time since reference"]["u_pixel"], rel=0.03), "common between pixels"
    u_session = a["tau_session"] * sqrt(2)
    assert e["session differential"]["u_pixel"] == pytest.approx(F * u_session * (D / (1 - D) + 0.5), rel=0.10), "Week 1.7: gain of order 1, not 104"
    assert e["path height"]["u_pixel"] == pytest.approx(F * KAPPA_F * a["u_height_m"] / (1 - D), rel=0.10)
    assert full["total_pixel"] == pytest.approx(0.275, abs=0.01) and full["total_plot"] == pytest.approx(0.056, abs=0.003)
    assert ex["total_plot"] == pytest.approx(0.0275, abs=0.002)
    assert full["total_plot_4_flights"] < 0.7 * full["total_plot"], "the leading term is new in every flight"


def test_m5_budget_standin_irradiance_route(res):
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    full = res["budget"]["irradiance"]["full"]
    e, F, a = full["effects"], full["F_median"], res["assumed"]
    L_in, L_out = R * D * E_OUT / pi + F, R * E_OUT / pi + F
    A, B = L_in / (1 - D), D * L_out / (1 - D)
    assert full["top3_pixel"][0] == full["top3_plot"][0] == "band depth from a model"
    assert e["band depth from a model"]["u_pixel"] == pytest.approx((L_out - F) / (1 - D) * D * a["u_depth_model"], rel=0.03)
    assert e["session differential"]["u_pixel"] == pytest.approx((A + B) / 2 * a["tau_session"] * sqrt(2), rel=0.03), "Week 1.6: differential mode"
    assert e["spectrometer scale"]["u_pixel"] == pytest.approx(0.02 * F, rel=0.03)
    assert e["flat-field residual"]["u_pixel"] == pytest.approx(sqrt(A * A + B * B) * a["u_flat"], rel=0.05)
    G = R * D * E_OUT / pi / (1 - D)
    assert e["path height"]["u_pixel"] == pytest.approx((G * KAPPA_R + F * KAPPA_F / (1 - D)) * a["u_height_m"], rel=0.05), "Week 1.8, section 4"
    assert full["total_plot"] / F > 0.8, "without a reference the uncertainty is as large as F"
    assert full["total_plot_4_flights"] > 0.9 * full["total_plot"]
    ratio = res["budget"]["irradiance"]["full"]["total_plot"] / res["budget"]["reference"]["full"]["total_plot"]
    assert ratio > 10, "what the reference buys"


def test_m6_validation_fields(res):
    v = res["validation"]
    assert v["budget_tested"] == ("exercised" if res["standin"] else "full")
    tests = list(v["truth"].values()) + [t for k, t in v["null"].items() if k in ("chi2", "nested")]
    for t in tests:
        assert 0 <= t["coverage_pixel"] <= 1 and 0 <= t["p_value"] <= 1 and t["chi2_plot"] >= 0
        assert t["plots_covered"] <= t["n_plots"]
        lo, hi = t["coverage_plot_interval"]
        assert lo <= t["coverage_plot"] <= hi


def test_m6_truth_map_standin(res):
    if not res["standin"]:
        pytest.skip("the truth map exists for the stand-in only")
    for route in ("reference", "irradiance"):
        t = res["validation"]["truth"][route]
        # 5120 pixels: binomial sd 0.3 %; the common terms move all pixels together, hence the wider band of the brief
        assert 0.93 <= t["coverage_pixel"] <= 0.97
        assert t["z_sd_pixel"] == pytest.approx(1.0, abs=0.06)
        assert t["p_value"] > 0.01 and t["plots_covered"] >= 17 and t["n_plots"] == 20
        assert abs(t["bias"]) < 3 * res["budget"][route]["exercised"]["total_plot"]
        # the full budget overstates: visible per pixel, invisible in the plot-level chi-square
        f = res["validation"]["truth_full_budget"][route]
        assert f["z_sd_pixel"] < t["z_sd_pixel"] and f["coverage_pixel"] > t["coverage_pixel"]
        assert f["p_value"] > 0.01
    assert res["validation"]["truth_full_budget"]["irradiance"]["z_sd_pixel"] < 0.4


def test_m6_null_test_standin(res):
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    null = res["validation"]["null"]
    good, bad, mf = null["nested"], null["chi2"], null["misfit"]
    assert good["degree"] == 6 and 0.93 <= good["coverage_pixel"] <= 0.97 and good["p_value"] > 0.01 and good["plots_covered"] >= 17
    assert abs(good["bias"]) < 3 * good["u_plot"], "F = 0 on the reference"
    assert good["drop_to_next_degree"] < good["drop_threshold"]
    # the rule of Week 1.7 accepts degree 4 with five frames; pixels hide the misfit, plots show it
    assert bad["degree"] == 4 and bad["chi2_of_fit"] < 1 + 3 * sqrt(2 / (5120 - 15))
    assert bad["coverage_pixel"] > 0.93, "per pixel the misfit is buried in noise"
    assert bad["p_value"] < 1e-3 and bad["plots_covered"] <= 16
    assert bad["drop_to_next_degree"] > 3 * bad["drop_threshold"]
    assert mf["rms_pixel"] < 0.5 * mf["noise_pixel"] and mf["rms_plot"] > mf["noise_pixel"] / 16


def test_m6_other_route_standin(res):
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    o = res["validation"]["other_route"]
    assert o["depth"] == pytest.approx(0.40)
    assert o["diff_min"] < -5 and -0.2 < o["diff_max"] < 0.2, "the two routes agree on the optical axis only"
    assert o["truth"]["bias"] < -2 and o["truth"]["coverage_pixel"] < 0.2 and o["truth"]["plots_covered"] == 0
    assert o["u_plot"] < 0.2, "the stated uncertainty does not know about the missing effect"


def test_m7_sensitivity(res):
    s = need(res, "sensitivity")
    cases = s["cases"]
    assert set(cases) == {"0.333", "1.000", "3.000"}
    lo, mid, hi = (cases[k] for k in ("0.333", "1.000", "3.000"))
    assert lo["total_plot"] <= mid["total_plot"] <= hi["total_plot"]
    assert lo["share_plot"] <= mid["share_plot"] <= hi["share_plot"]
    assert mid["total_plot"] == pytest.approx(res["budget"][s["route"]]["full"]["total_plot"], rel=1e-6)
    if res["standin"]:
        assert (s["route"], s["effect"], s["parameter"]) == ("reference", "time since reference", "dt_max_min")
        u_t = res["budget"]["reference"]["full"]["effects"]["time since reference"]["u_plot"]
        # the term scales with the factor and adds in quadrature to the rest
        assert hi["total_plot"] == pytest.approx(sqrt(mid["total_plot"] ** 2 + 8 * u_t**2), rel=0.03)
        assert lo["total_plot"] == pytest.approx(sqrt(mid["total_plot"] ** 2 - 8 / 9 * u_t**2), rel=0.03)
        assert lo["top3_plot"][0] == "spectrometer scale" and hi["top3_plot"][0] == "time since reference"
        assert hi["total_pixel"] < 1.2 * lo["total_pixel"], "per pixel the budget is noise-limited"
