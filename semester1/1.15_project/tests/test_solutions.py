"""Every number in solutions/reference_report.md and in the answers of the solved notebook, checked against the
executed notebook (results.json) and, where a first-principles value exists, recomputed. Also the arithmetic of the
brief, the rubric, the report template and the talk outline.

The reference report is about the synthetic stand-in: its checks are skipped when results.json comes from own data.
"""
import re
from math import pi, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
REPORT = (WEEK / "solutions" / "reference_report.md").read_text()
MASTER = (WEEK / "project_master.py").read_text()


@pytest.fixture(scope="module")
def res():
    r = load_results(WEEK)
    if not r["standin"]:
        pytest.skip("the reference report and the notebook's answers describe the stand-in")
    return r


# ----------------------------------------------------------------------------------------------------------------
# The reference report: a registry of every numeric token and the value behind it
# ----------------------------------------------------------------------------------------------------------------
def tokens(text):
    """Numeric tokens of the report, without week numbers, exponents, unit superscripts and section numbers."""
    text = re.sub(r"Week \d\.\d+", " ", text)
    text = re.sub(r"\^\{?-?\d+\}?", " ", text)
    text = re.sub(r"[⁻²¹]+", " ", text)
    text = re.sub(r"^#+ \d+\.", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])", text)


def claims(r):
    """(token as printed, value it must equal to the printed precision). A token may have several meanings."""
    cal, ref, a, prop, val = r["calibration"], r["reference"], r["assumed"], r["propagation"], r["validation"]
    full, ex = cal["full"], cal["exercised"]
    RF, RE = r["budget"]["reference"]["full"], r["budget"]["reference"]["exercised"]
    IF, IE = r["budget"]["irradiance"]["full"], r["budget"]["irradiance"]["exercised"]
    rf, iff = RF["effects"], IF["effects"]
    truth, tfull, null, other = val["truth"], val["truth_full_budget"], val["null"], val["other_route"]
    sens = r["sensitivity"]["cases"]
    runs = [prop[route][k] for route in ("reference", "irradiance") for k in ("exercised", "full")]
    checks = [v for cam in ("in", "out") for k, v in r["noise"][cam].items() if k.startswith("check_")]
    E_OUT, D, R_, F0 = 1200.0, 0.40, 0.40, 1.5                     # default scene, for the requirement of Week 1.7
    requirement = 0.1 * F0 / (R_ * D * E_OUT / pi / (1 - D))
    c = [
        # abstract and headline
        ("0.28", RF["total_pixel"]), ("25", 100 * r["headline"]["reference"]["rel_pixel"]), ("1.10", RF["F_median"]),
        ("0.056", RF["total_plot"]), ("16", r["data"]["plot_size"]), ("5.1", 100 * r["headline"]["reference"]["rel_plot"]),
        ("1", 100 * a["u_depth_model"]), ("1.09", IF["total_pixel"]), ("1.05", IF["total_plot"]),
        # data
        ("20", r["data"]["frames_per_level"]), ("10", r["data"]["dark_frames"]), ("6", r["headline"]["reference"]["n_frames"]),
        ("6", r["headline"]["irradiance"]["n_frames"]), ("10", ref["n_frames"]), ("64", r["data"]["window"]["flight_fov"][0]),
        ("80", r["data"]["window"]["flight_fov"][1]), ("20", truth["reference"]["n_plots"]),
        # noise
        ("0.500", r["noise"]["in"]["K"]), ("0.500", r["noise"]["out"]["K"]), ("0.001", r["noise"]["in"]["u_K"]),
        ("4.0", r["noise"]["in"]["read_noise"]), ("4.0", r["noise"]["out"]["read_noise"]),
        ("1.1", 100 * max(abs(x - 1) for x in checks)),
        # calibration
        ("5", cal["prior"]["offset_sd"]), ("10", 100 * cal["prior"]["gain_rel"]), ("0.2", 100 * a["u_level"]), ("2", 100 * r["data"]["u_scale"]),
        ("-1.1", full["mean"][0]), ("298.8", full["mean"][1]), ("+1.1", full["mean"][2]), ("288.8", full["mean"][3]),
        ("3.7", full["sd_line"][0]), ("3.5", full["sd_line"][2]), ("3.7", full["sd"][0]), ("3.5", full["sd"][2]),
        ("0.116", 100 * full["sd_line"][1] / full["mean"][1]), ("0.116", 100 * full["sd_line"][3] / full["mean"][3]),
        ("2.00", 100 * full["sd"][1] / full["mean"][1]), ("2.00", 100 * full["sd"][3] / full["mean"][3]),
        ("-0.12", full["corr_offset_gain"]["in"]), ("-0.12", full["corr_offset_gain"]["out"]),
        ("-0.93", ex["corr_offset_gain"]["in"]), ("-0.94", ex["corr_offset_gain"]["out"]),
        ("1.36", cal["prior_to_posterior_offset"][0]), ("1.41", cal["prior_to_posterior_offset"][1]),
        ("0.999996", full["corr_gains"]), ("2.00", 100 * full["u_common"]), ("0.0056", 100 * full["u_differential"]),
        ("0.003", 100 * cal["attenuation"]),
        # reference map
        ("6", ref["degree"]), ("28", ref["n_terms"]), ("5120", 64 * 80), ("0.387", ref["rho_min"]), ("0.414", ref["rho_max"]),
        ("0.178", 100 * ref["u_rho_raw_rel"]), ("0.011", 100 * ref["u_rho_fit_rel"]), ("0.050", 100 * ref["u_rho_fit_rel_max"]),
        ("0.017", 100 * ref["dev_rms"]), ("0.093", 100 * ref["dev_max"]), ("0.147", 100 * requirement), ("10", 10.0),
        # effects table
        ("0.079", 100 * a["u_flat"]), ("0.212", 100 * a["tau_session"] * sqrt(1 + 1 / a["n_sessions"])), ("0.15", 100 * a["tau_session"]),
        ("0.086", 100 * a["drift_rel_per_min"] * a["dt_max_min"]), ("0.086", 100 * a["drift_rel_per_min"]), ("5", a["u_height_m"]),
        # propagation
        ("4000", runs[0]["n_draws"]), ("1.000", min(p["ratio_pixel"] for p in runs)), ("1.001", max(p["ratio_pixel"] for p in runs)),
        ("0.98", min(p["ratio_plot_min"] for p in runs)), ("1.02", max(p["ratio_plot_max"] for p in runs)),
        ("1.1", 100 * prop["se_ratio"]), ("+0.017", prop["irradiance"]["full"]["mean_shift_plot"]),
        ("0.017", prop["irradiance"]["full"]["se_shift"]), ("-0.007", prop["irradiance"]["second_order_shift"]),
        ("0.2271", r["punpy"]["library"]["plot_mean"]), ("0.2271", r["punpy"]["scratch"]["plot_mean"]),
        # budget, reference route
        ("0.247", rf["frame noise"]["u_pixel"]), ("80.8", 100 * rf["frame noise"]["share_pixel"]),
        ("0.015", rf["frame noise"]["u_plot"]), ("7.6", 100 * rf["frame noise"]["share_plot"]),
        ("0.107", rf["flat-field residual"]["u_pixel"]), ("15.3", 100 * rf["flat-field residual"]["share_pixel"]),
        ("0.0067", rf["flat-field residual"]["u_plot"]), ("1.4", 100 * rf["flat-field residual"]["share_plot"]),
        ("0.048", rf["time since reference"]["u_pixel"]), ("3.0", 100 * rf["time since reference"]["share_pixel"]),
        ("0.047", rf["time since reference"]["u_plot"]), ("71.8", 100 * rf["time since reference"]["share_plot"]),
        ("0.022", rf["spectrometer scale"]["u_pixel"]), ("0.7", 100 * rf["spectrometer scale"]["share_pixel"]),
        ("0.021", rf["spectrometer scale"]["u_plot"]), ("16.1", 100 * rf["spectrometer scale"]["share_plot"]),
        ("0.010", rf["reference ratio map"]["u_pixel"]), ("0.2", 100 * rf["reference ratio map"]["share_pixel"]),
        ("0.0082", rf["reference ratio map"]["u_plot"]), ("2.2", 100 * rf["reference ratio map"]["share_plot"]),
        ("0.0026", rf["session differential"]["u_pixel"]), ("0.0025", rf["session differential"]["u_plot"]),
        ("0.2", 100 * rf["session differential"]["share_plot"]),
        ("0.0036", rf["path height"]["u_pixel"]), ("0.0034", rf["path height"]["u_plot"]), ("0.4", 100 * rf["path height"]["share_plot"]),
        ("0.0029", rf["calibration line"]["u_pixel"]), ("0.0028", rf["calibration line"]["u_plot"]),
        ("0.3", 100 * rf["calibration line"]["share_plot"]),
        ("0.275", RF["total_pixel"]),
        # budget, irradiance route
        ("0.261", iff["frame noise"]["u_pixel"]), ("5.8", 100 * iff["frame noise"]["share_pixel"]), ("0.016", iff["frame noise"]["u_plot"]),
        ("0.115", iff["flat-field residual"]["u_pixel"]), ("1.1", 100 * iff["flat-field residual"]["share_pixel"]),
        ("0.0072", iff["flat-field residual"]["u_plot"]),
        ("0.022", iff["spectrometer scale"]["u_pixel"]), ("0.021", iff["spectrometer scale"]["u_plot"]),
        ("1.023", iff["band depth from a model"]["u_pixel"]), ("88.7", 100 * iff["band depth from a model"]["share_pixel"]),
        ("1.023", iff["band depth from a model"]["u_plot"]), ("95.3", 100 * iff["band depth from a model"]["share_plot"]),
        ("0.220", iff["session differential"]["u_pixel"]), ("4.1", 100 * iff["session differential"]["share_pixel"]),
        ("0.220", iff["session differential"]["u_plot"]), ("4.4", 100 * iff["session differential"]["share_plot"]),
        ("0.045", iff["path height"]["u_pixel"]), ("0.044", iff["path height"]["u_plot"]),
        ("0.012", iff["calibration line"]["u_pixel"]), ("0.012", iff["calibration line"]["u_plot"]),
        ("1.086", IF["total_pixel"]), ("1.048", IF["total_plot"]),
        # text under the budget
        ("0.2", 0.2), ("256", r["data"]["plot_size"] ** 2), ("16", sqrt(r["data"]["plot_size"] ** 2)),
        ("0.249", RE["total_pixel"]), ("0.0275", RE["total_plot"]), ("0.262", IE["total_pixel"]), ("0.0267", IE["total_plot"]),
        ("0.034", RF["total_plot_4_flights"]), ("1.047", IF["total_plot_4_flights"]),
        # validation table
        ("95.2", 100 * truth["reference"]["coverage_pixel"]), ("0.99", truth["reference"]["z_sd_pixel"]),
        ("20", truth["reference"]["plots_covered"]), ("21.3", truth["reference"]["chi2_plot"]), ("0.38", truth["reference"]["p_value"]),
        ("95.4", 100 * truth["irradiance"]["coverage_pixel"]), ("0.98", truth["irradiance"]["z_sd_pixel"]),
        ("20", truth["irradiance"]["plots_covered"]), ("21.4", truth["irradiance"]["chi2_plot"]), ("0.37", truth["irradiance"]["p_value"]),
        ("6", null["nested"]["degree"]), ("95.3", 100 * null["nested"]["coverage_pixel"]), ("0.99", null["nested"]["z_sd_pixel"]),
        ("20", null["nested"]["plots_covered"]), ("23.5", null["nested"]["chi2_plot"]), ("0.26", null["nested"]["p_value"]),
        ("4", null["chi2"]["degree"]), ("94.2", 100 * null["chi2"]["coverage_pixel"]), ("1.02", null["chi2"]["z_sd_pixel"]),
        ("13", null["chi2"]["plots_covered"]), ("63.0", null["chi2"]["chi2_plot"]), ("2", 1e6 * null["chi2"]["p_value"]),
        ("97.1", 100 * tfull["reference"]["coverage_pixel"]), ("0.90", tfull["reference"]["z_sd_pixel"]),
        ("20", tfull["reference"]["plots_covered"]), ("18.3", tfull["reference"]["chi2_plot"]), ("0.57", tfull["reference"]["p_value"]),
        ("100", 100 * tfull["irradiance"]["coverage_pixel"]), ("0.24", tfull["irradiance"]["z_sd_pixel"]),
        ("20", tfull["irradiance"]["plots_covered"]), ("17.7", tfull["irradiance"]["chi2_plot"]), ("0.61", tfull["irradiance"]["p_value"]),
        # validation text
        ("5", ref["n_frames"] // 2), ("1.046", null["chi2"]["chi2_of_fit"]),
        ("0.062", 100 * null["misfit"]["rms_pixel"]), ("0.25", 100 * null["misfit"]["noise_pixel"]),
        ("0.030", 100 * null["misfit"]["rms_plot"]), ("0.016", 100 * null["misfit"]["noise_pixel"] / r["data"]["plot_size"]),
        ("306", null["chi2"]["drop_to_next_degree"]), ("34.5", null["chi2"]["drop_threshold"]),
        ("0.400", other["depth"]), ("4.0", -other["truth"]["bias"]), ("5", 100 * other["truth"]["coverage_pixel"]),
        ("0.069", other["u_plot"]), ("6", 100 * (1 - ref["rho_min"] / ref["rho_max"])),
        # sensitivity
        ("20", 60 * sens["0.333"]["value"]), ("0.033", sens["0.333"]["total_plot"]), ("0.145", sens["3.000"]["total_plot"]),
        ("13", 100 * sens["3.000"]["total_plot"] / RF["F_median"]), ("96", 100 * sens["3.000"]["share_plot"]),
    ]
    return c


STRUCTURAL = {"0": "mean of the offsets' prior", "2": "also the mantissa of a p-value and the 2 % of the scale"}


def test_reference_report_numbers_equal_the_executed_values(res):
    printed = set(tokens(REPORT))
    for token, value in claims(res):
        assert token in printed, f"claim {token} is not in the report any more: update the registry"
        decimals = len(token.split(".")[1]) if "." in token else 0
        assert abs(float(token) - value) <= 0.6 * 10**-decimals, f"report prints {token}, the notebook gives {value:.6g}"


def test_every_number_in_the_reference_report_is_registered(res):
    registered = {t for t, _ in claims(res)} | set(STRUCTURAL)
    missing = sorted(set(tokens(REPORT)) - registered, key=float)
    assert not missing, f"numbers in reference_report.md without a check: {missing}"


def test_reference_report_statements(res):
    """Statements of the report that are comparisons, not single numbers."""
    RF, IF = res["budget"]["reference"]["full"], res["budget"]["irradiance"]["full"]
    assert RF["top3_pixel"] == ["frame noise", "flat-field residual", "time since reference"]
    assert RF["top3_plot"] == ["time since reference", "spectrometer scale", "frame noise"]
    assert 0.9 < IF["total_plot"] / IF["F_median"] < 1.1, "'as large as F'"
    assumed = [e["name"] for e in res["effects"] if e["exercised"] is False]
    assert len(assumed) == 5 and len(res["effects"]) == 9, "'five of nine rows rest on assumptions'"
    assert "time since reference" in assumed, "'the leading row per plot is one of them'"
    # shares under 0.2 % are not printed: the unprinted ones are indeed below
    printed = {("reference", "session differential", "share_pixel"): False, ("reference", "path height", "share_pixel"): False,
               ("reference", "calibration line", "share_pixel"): False, ("irradiance", "frame noise", "share_plot"): False,
               ("irradiance", "flat-field residual", "share_plot"): False, ("irradiance", "spectrometer scale", "share_pixel"): False,
               ("irradiance", "spectrometer scale", "share_plot"): False, ("irradiance", "path height", "share_pixel"): False,
               ("irradiance", "path height", "share_plot"): False, ("irradiance", "calibration line", "share_pixel"): False,
               ("irradiance", "calibration line", "share_plot"): False}
    for (route, name, key) in printed:
        assert res["budget"][route]["full"]["effects"][name][key] < 0.002
    mf = res["validation"]["null"]["misfit"]
    assert mf["rms_pixel"] / mf["noise_pixel"] == pytest.approx(0.25, abs=0.03), "'a quarter of the per-pixel noise'"
    assert mf["rms_plot"] / (mf["noise_pixel"] / 16) == pytest.approx(2.0, abs=0.2), "'twice the per-plot noise'"
    s = res["sensitivity"]["cases"]
    assert s["0.333"]["top3_plot"][0] == "spectrometer scale", "'the spectrometer scale leads'"
    sd = res["budget"]["reference"]["full"]["effects"]["session differential"]["u_pixel"]
    assert res["budget"]["irradiance"]["full"]["effects"]["session differential"]["u_pixel"] / sd > 50, "'from 0.220 into 0.0026'"


# ----------------------------------------------------------------------------------------------------------------
# The answers in the solved notebook (markdown cells of project_master.py)
# ----------------------------------------------------------------------------------------------------------------
def quoted(*fragments):
    for f in fragments:
        assert f in MASTER, f"the notebook no longer contains: {f!r}"


def test_answer_m2_calibration(res):
    ex, full = res["calibration"]["exercised"], res["calibration"]["full"]
    quoted("widens each gain's own uncertainty thirty-fold", "uncertain by about 0.12 %", "stays at 0.006 %", "2.8 nm apart",
           "3.7 and 3.5 DN against a prior of 5 DN", "from $-0.93$ to $-0.12$", "correlated at 0.999996")
    for i in (1, 3):
        assert 25 < full["sd_line"][i] / ex["sd_line"][i] < 35
        assert 100 * full["sd_line"][i] / full["mean"][i] == pytest.approx(0.12, abs=0.005)
    assert 100 * full["u_differential"] == pytest.approx(0.006, abs=0.0005) and 100 * ex["u_differential"] == pytest.approx(0.006, abs=0.0005)
    assert 760.7 - 757.9 == pytest.approx(2.8)
    assert (full["sd"][0], full["sd"][2]) == pytest.approx((3.7, 3.5), abs=0.05)
    assert ex["corr_offset_gain"]["in"] == pytest.approx(-0.93, abs=0.005) and full["corr_offset_gain"]["in"] == pytest.approx(-0.12, abs=0.005)
    assert full["corr_gains"] == pytest.approx(0.999996, abs=5e-7)


def test_answer_m4_monte_carlo(res):
    p, IF = res["propagation"], res["budget"]["irradiance"]["full"]
    quoted("carries 95 % of the variance of every plot mean", "$1/\\sqrt{2M} = 1.1\\,\\%$", "between 0.98 and 1.02",
           "$u/\\sqrt M = 1.05/63 = 0.017$", "$\\tfrac12 f''u^2 = -0.007$", "about 200 000 draws", "at 0.7 % of the standard uncertainty")
    assert 100 * IF["effects"]["band depth from a model"]["share_plot"] == pytest.approx(95, abs=0.5)
    assert 100 / sqrt(2 * 4000) == pytest.approx(1.1, abs=0.05) and sqrt(4000) == pytest.approx(63, abs=0.5)
    runs = [p[route][k] for route in ("reference", "irradiance") for k in ("exercised", "full")]
    assert min(x["ratio_plot_min"] for x in runs) > 0.975 and max(x["ratio_plot_max"] for x in runs) < 1.025
    f = p["irradiance"]["full"]
    assert f["ratio_plot_max"] - f["ratio_plot_min"] < 0.003, "'the same for every plot to three digits'"
    assert all(x["ratio_plot_max"] - x["ratio_plot_min"] > 0.01 for x in runs if x is not f), "'scatters by a percent or two'"
    assert IF["total_plot"] / 63 == pytest.approx(0.017, abs=0.0005) and f["se_shift"] == pytest.approx(0.017, abs=0.0005)
    assert f["mean_shift_plot"] / f["se_shift"] == pytest.approx(1.0, abs=0.2), "'the observed shift is one such standard error'"
    assert p["irradiance"]["second_order_shift"] == pytest.approx(-0.007, abs=0.0005)
    assert abs(p["irradiance"]["second_order_shift"]) < 0.5 * f["se_shift"], "'less than half a standard error'"
    assert p["irradiance"]["draws_to_resolve"] == pytest.approx(200_000, rel=0.1)
    assert 100 * abs(p["irradiance"]["second_order_shift"]) / IF["total_plot"] == pytest.approx(0.7, abs=0.06)


def test_answer_m5_ranking(res):
    e = res["budget"]["reference"]["full"]["effects"]
    quoted("(here 256)", "about four fifths of the variance")
    assert res["data"]["plot_size"] ** 2 == 256
    assert e["frame noise"]["share_pixel"] == pytest.approx(0.8, abs=0.03), "'about four fifths'"
    assert e["flat-field residual"]["share_pixel"] > 0.75 * (1 - e["frame noise"]["share_pixel"]), "'most of the rest'"
    assert e["frame noise"]["share_plot"] < 0.1 and e["flat-field residual"]["share_plot"] < 0.1, "'a few percent'"
    assert res["budget"]["reference"]["full"]["top3_plot"][:2] == ["time since reference", "spectrometer scale"]


def test_answer_m6_null_test(res):
    null = res["validation"]["null"]
    bad, good, mf = null["chi2"], null["nested"], null["misfit"]
    quoted("degree-4 surface is 1.046", "$1 + 3\\sqrt{2/\\nu} = 1.06$", "coverage of the null test is 94 %", "13 of 20 plots covered and $\\chi^2 = 63$",
           "$2 \\times 10^{-6}$", "0.06 % of $\\rho$", "a quarter of the noise of the raw ratio (0.25 %)", "by only 5 %", "to 0.016 %",
           "only to 0.03 %", "which is 306", "34.5 at the 99.9 % level", "the drop is 9 against a threshold of 41", "$\\chi^2 = 23.5$")
    nu = 5120 - 15
    assert bad["chi2_of_fit"] == pytest.approx(1.046, abs=0.0005) and 1 + 3 * sqrt(2 / nu) == pytest.approx(1.06, abs=0.005)
    assert 100 * bad["coverage_pixel"] == pytest.approx(94, abs=0.5) and bad["plots_covered"] == 13 and bad["n_plots"] == 20
    assert bad["chi2_plot"] == pytest.approx(63, abs=0.5) and bad["p_value"] == pytest.approx(2e-6, rel=0.3)
    assert bad["p_value"] == pytest.approx(stats.chi2.sf(bad["chi2_plot"], 20), rel=1e-6)
    assert 100 * mf["rms_pixel"] == pytest.approx(0.06, abs=0.005) and 100 * mf["noise_pixel"] == pytest.approx(0.25, abs=0.005)
    assert 100 * (bad["chi2_of_fit"] - 1) == pytest.approx(5, abs=0.5)
    assert 100 * mf["noise_pixel"] / 16 == pytest.approx(0.016, abs=0.0005) and 100 * mf["rms_plot"] == pytest.approx(0.03, abs=0.005)
    assert bad["drop_to_next_degree"] == pytest.approx(306, abs=0.5)
    assert stats.chi2.ppf(0.999, 28 - 15) == pytest.approx(34.5, abs=0.05) == pytest.approx(bad["drop_threshold"], abs=0.05)
    assert good["drop_to_next_degree"] == pytest.approx(9, abs=0.5)
    assert stats.chi2.ppf(0.999, 45 - 28) == pytest.approx(41, abs=0.5) == pytest.approx(good["drop_threshold"], abs=0.5)
    assert good["plots_covered"] == 20 and good["chi2_plot"] == pytest.approx(23.5, abs=0.05)


def test_answer_m6_full_budget_and_other_route(res):
    tf, o, ref = res["validation"]["truth_full_budget"], res["validation"]["other_route"], res["reference"]
    quoted("0.90 on the reference route and 0.24 on the irradiance route", "the pixel coverage is 97 % and 100 %", "is 18.3 and 17.7 on 20",
           "manifest's 0.400", "agree to 0.03", "up to 6 % lower", "low by up to 7.2, with a median of 4.3", "bias $-4.0$, 5 % of the pixels covered, no plot",
           "one relative error of 1 %")
    assert (tf["reference"]["z_sd_pixel"], tf["irradiance"]["z_sd_pixel"]) == pytest.approx((0.90, 0.24), abs=0.005)
    assert (100 * tf["reference"]["coverage_pixel"], 100 * tf["irradiance"]["coverage_pixel"]) == pytest.approx((97, 100), abs=0.5)
    assert (tf["reference"]["chi2_plot"], tf["irradiance"]["chi2_plot"]) == pytest.approx((18.3, 17.7), abs=0.05)
    assert o["depth"] == pytest.approx(0.400) and abs(o["diff_max"]) == pytest.approx(0.03, abs=0.005)
    assert 100 * (1 - ref["rho_min"] / ref["rho_max"]) == pytest.approx(6, abs=0.5)
    assert (-o["diff_min"], -o["diff_median"]) == pytest.approx((7.2, 4.3), abs=0.05)
    assert o["truth"]["bias"] == pytest.approx(-4.0, abs=0.05) and 100 * o["truth"]["coverage_pixel"] == pytest.approx(5, abs=0.5)
    assert o["truth"]["plots_covered"] == 0 and 0.02 < o["u_plot"] < 0.1, "'an uncertainty of a few hundredths'"
    assert res["assumed"]["u_depth_model"] == 0.01


def test_answer_m7_sensitivity(res):
    s, a = res["sensitivity"]["cases"], res["assumed"]
    quoted("0.086 % per minute", "falls from 0.056 to 0.033", "rises to 0.145, thirteen percent of $F$", "carries 96 % of the variance", "(0.27 to 0.31)")
    assert 100 * a["drift_rel_per_min"] == pytest.approx(0.086, abs=0.0005) and 60 * s["0.333"]["value"] == pytest.approx(20)
    assert (s["1.000"]["total_plot"], s["0.333"]["total_plot"], s["3.000"]["total_plot"]) == pytest.approx((0.056, 0.033, 0.145), abs=0.0005)
    assert 100 * s["3.000"]["total_plot"] / res["budget"]["reference"]["full"]["F_median"] == pytest.approx(13, abs=0.5)
    assert 100 * s["3.000"]["share_plot"] == pytest.approx(96, abs=0.5)
    assert (s["0.333"]["total_pixel"], s["3.000"]["total_pixel"]) == pytest.approx((0.27, 0.31), abs=0.005)


def test_answer_pointers(res):
    quoted("four rows are measured", "five are assumed")
    kinds = [e["exercised"] for e in res["effects"]]
    assert kinds.count(False) == 5 and kinds.count(True) + kinds.count("partly") == 4


# ----------------------------------------------------------------------------------------------------------------
# Arithmetic of the brief, the rubric, the report template and the talk outline (no results needed)
# ----------------------------------------------------------------------------------------------------------------
def rows(path, header_start):
    """Cells of the markdown table whose header line starts with `header_start`."""
    lines = (WEEK / path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(header_start))
    out = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def test_brief_plan_adds_up_to_twenty_hours():
    plan = rows("brief.md", "| Day | Milestone")
    assert len(plan) == 10 and sum(float(r[-1]) for r in plan) == 20
    analysis = sum(float(r[-1]) for r in plan if r[1].startswith("M"))
    report = sum(float(r[-1]) for r in plan if r[1] == "Report")
    text = (WEEK / "brief.md").read_text()
    assert (analysis, report, 20 - analysis - report) == (14, 4, 2) and "Analysis 14 h, report 4 h, talk and review 2 h" in text
    assert "Pass.** 70 of 100" in text
    # fallbacks quoted in section 6: Week 1.8's drift, 0.54 % per degree at 0.15 degrees per minute
    assert 0.54 * 0.15 == pytest.approx(0.081) and "0.081 % per minute" in text
    assert "ASSUMED = dict(" in MASTER and "drift_rel_per_min=0.00081" in MASTER and "u_flat=0.00078" in MASTER and "(0.078 %)" in text
    assert "MAX_WINDOW = (96, 128)" in MASTER and "96 by 128" in text and "N_DRAWS = 4000" in MASTER and "at least 4000 draws" in text
    assert "else 1000.0" in MASTER and "to 1000 DN" in text


def test_rubric_adds_up_to_one_hundred():
    text = (WEEK / "solutions" / "rubric.md").read_text()
    crit = {}
    for line in text.splitlines():
        m = re.match(r"\| ([AVRT]\d) \| [^|]+ \| (\d+) \|", line)
        if m:
            crit[m.group(1)] = int(m.group(2))
    cats = {c: sum(v for k, v in crit.items() if k[0] == c) for c in "AVRT"}
    assert cats == {"A": 40, "V": 20, "R": 28, "T": 12} and sum(cats.values()) == 100
    assert "analysis 40, validation 20, report 28, talk 12" in text
    assert "analysis 20, validation 10, report 14, talk 6" in text and [v // 2 for v in cats.values()] == [20, 10, 14, 6]
    assert "70 of 100" in text
    assert sorted(crit) == ["A1", "A2", "A3", "A4", "A5", "R1", "R2", "R3", "R4", "R5", "T1", "T2", "T3", "V1", "V2", "V3"]
    brief = (WEEK / "brief.md").read_text()
    assert "criteria A1 to A5" in brief and "criteria R1 to R5" in brief and "criteria T1 to T3" in brief


def test_report_template_has_six_pages():
    pages = rows("report_template.md", "| Section | Pages")
    assert sum(float(r[1]) for r in pages) == 6.0 and len(pages) == 8
    text = (WEEK / "report_template.md").read_text()
    for section in (r[0] for r in pages[1:]):
        assert f"## {section}" in text, f"section {section} of the page budget has no skeleton"
    for n in (1, 2, 3, 4):
        assert f"**Table {n}:**" in text or f"**Table {n}**" in text


def test_report_template_example_is_the_executed_one(res):
    text = (WEEK / "report_template.md").read_text()
    full = res["calibration"]["full"]
    assert "gain $298.8 \\pm 6.0$, offset $-1.1 \\pm 3.7$" in text
    assert (full["mean"][1], full["sd"][1], full["mean"][0], full["sd"][0]) == pytest.approx((298.8, 6.0, -1.1, 3.7), abs=0.05)


def test_talk_outline_has_fifteen_minutes():
    slides = rows("talk_outline.md", "| # | Slide")
    assert len(slides) == 10 and sum(float(r[-1]) for r in slides) == 15
    # slide 2: F against the radiances of the default scene
    F, L_in, L_out = 1.5, 0.4 * 480 / pi + 1.5, 0.4 * 1200 / pi + 1.5
    assert F / L_in == pytest.approx(0.02, abs=0.005) and F / L_out == pytest.approx(0.01, abs=0.001), "'about 2 % in the band and 1 % on the continuum'"
    assert "about 2 % of the radiance in the band and 1 % of it on the continuum" in (WEEK / "talk_outline.md").read_text()
    assert (L_in / 0.6 + 0.4 * L_out / 0.6) / 2 == pytest.approx(103.6, abs=0.05), "'amplified by about 100'"
