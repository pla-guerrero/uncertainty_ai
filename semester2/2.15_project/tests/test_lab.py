"""Checkpoints for Project 2. They mark the numbers in results.json.

Structural checks apply to any data. Checks against known values of the stand-in are conditional on
results["standin"]. Checks of the simulated campaigns apply to any run, with bounds that follow from the
theory; where they depend on the sizes of Project 1's budget they are conditional on results["input"]["project1_standin"].
Tolerances of simulated coverages are at least four standard errors, or state the theory's own bounds.
"""
from math import ceil, pi, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results
from uqcourse.metrics import clopper_pearson

WEEK = Path(__file__).resolve().parents[1]
LEVEL = 0.90
METHODS = ["gum_full", "gum_missing", "bayes_conditional", "bayes_with_b", "conformal_one_flight", "conformal_flights"]        # "conformal_repair" may be cut, brief section 4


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


def standin_sizes(res):
    if not res["input"]["project1_standin"]:
        pytest.skip("values that depend on the sizes in the stand-in's Project 1 budget")


def test_m0_inputs(res):
    s, i = res["settings"], res["input"]
    assert s["alpha"] == pytest.approx(0.10) and s["n_draws"] >= 4000
    assert s["coverage_factor"] == pytest.approx(stats.norm.ppf(0.95))
    assert i["project1_standin"] == res["standin"], "Project 1 must have been run on the same data"
    for k in ("u_scale", "u_session", "half_time", "u_flat", "u_height_m"):
        assert i[k] > 0


@pytest.mark.parametrize("kind", ["exercised", "full"])
def test_m1_gum_agrees_with_project_1(res, kind):
    g = need(res, "gum", kind)
    assert g["ratio_to_project1_pixel"] == pytest.approx(1, abs=0.02) and g["ratio_to_project1_plot"] == pytest.approx(1, abs=0.02)
    assert g["u_plot"] < g["u_pixel"]
    assert 0.9 < g["mc_over_normal"] < 1.1
    assert g["coverage_factor_mc"] == pytest.approx(g["mc_over_normal"] * stats.norm.ppf(0.95), rel=1e-6)


def test_m1_gum_standin(res):
    ex, full = need(res, "gum", "exercised"), need(res, "gum", "full")
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    c = ex["truth_pixel"]
    assert c["n"] == 64 * 80 and c["coverage"] == pytest.approx(LEVEL, abs=4 * sqrt(0.09 / c["n"])), "the exercised budget is complete for the stand-in"
    assert full["truth_pixel"]["coverage"] > c["coverage"], "the full budget contains variance that the frames do not"
    lo, hi = clopper_pearson(ex["truth_plot"]["k"], ex["truth_plot"]["n"], 0.001)
    assert ex["truth_plot"]["n"] == 20 and lo <= LEVEL <= hi


@pytest.mark.parametrize("kind", ["exercised", "full"])
def test_m2_posterior(res, kind):
    b, g = need(res, "bayes", kind), need(res, "gum", kind)
    sa = res["settings"]["prior_F"][1]
    # scalar optimal estimation: S_hat = (1 - A) sigma_a^2
    assert b["sd_pixel_conditional"] ** 2 == pytest.approx((1 - b["A_pixel"]) * sa**2, rel=0.02)
    assert b["sd_plot_conditional"] ** 2 == pytest.approx((1 - b["A_plot"]) * sa**2, rel=0.05)
    assert b["A_pixel"] < b["A_plot"] < 1
    assert b["sd_plot_conditional"] < b["sd_plot_marginal"] <= b["sd_plot_with_Sf"] * (1 + 1e-9), "integrating b out before the update is optimal"
    assert b["sd_plot_with_Sf"] == pytest.approx(g["u_plot"], rel=0.02), "weak prior: budget and posterior coincide per plot"
    assert b["sd_pixel"] < g["u_pixel"]


def test_m2_matrix_form(res):
    m = need(res, "bayes", "matrix_check")
    for q in ("mean", "sd", "A"):
        assert m[f"{q}_matrix"] == pytest.approx(m[f"{q}_scalar"], rel=1e-4)


def test_m2_posterior_standin(res):
    b = need(res, "bayes", "exercised")
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    assert b["truth_pixel"]["coverage"] == pytest.approx(LEVEL, abs=0.02)
    t = b["truth_plot"]
    assert t["conditional"]["k"] <= t["with_Sf"]["k"] and t["conditional"]["z_sd"] > t["with_Sf"]["z_sd"]
    assert b["averaged_posteriors_shift_max"] > res["gum"]["exercised"]["u_plot"], "shrinkage does not average out"


def test_m2_scene_based_posterior_is_narrow_and_wrong(res):
    s = need(res, "scene_posterior")
    assert s["sd_plot_median"] < s["sd_prior_route"], "the scene adds information under the model"
    assert s["frame"]["sd"] < s["sd_plot_median"], "more pixels, narrower posterior"
    if not res["standin"]:
        pytest.skip("known values of the stand-in")
    n = s["n_when_model_holds"]
    assert s["coverage_when_model_holds"] == pytest.approx(LEVEL, abs=4 * sqrt(0.09 / n)), "the inference is right when its assumption holds"
    lo, hi = clopper_pearson(s["covered"], s["n_plots"], 0.01)
    assert hi < LEVEL, "and under-covers when F varies with the reflectance"
    assert abs(s["frame_z"]) > 4
    # the error of F is the error of d times the sensitivity (F - L_out)/(1 - d) at reflectance 0.40
    assert s["frame_error"] == pytest.approx(-(0.4 * 1200 / pi) / 0.6 * (s["frame"]["d_mean"] - s["d0"]), rel=0.05)
    assert s["n_chi2_rejected"] + s["n_passed"] == s["n_plots"] and s["covered_passed"] < s["n_passed"] - 3, "passing the residual test is not enough"


def test_m3_labels_on_one_flight(res):
    c = need(res, "conformal_one_flight")
    n = c["n_calibration"]
    assert c["coverage_same_frames"] == pytest.approx(LEVEL, abs=4 * sqrt(0.09 * 2 / n)), "a random split is exchangeable"
    if res["standin"]:
        assert c["q_injected"] == pytest.approx(stats.norm.ppf(0.95), abs=0.1) and c["q_zero"] == pytest.approx(stats.norm.ppf(0.95), abs=0.1)
        assert c["coverage_field_pixels"] == pytest.approx(LEVEL, abs=0.03)


def test_m3_central_panel(res):
    o = need(res, "conformal_one_flight", "one_depth")
    if not res["standin"]:
        pytest.skip("the size of the filter shift is that of the stand-in")
    assert o["coverage_random_split"] == pytest.approx(LEVEL, abs=0.03)
    assert o["coverage_panel_to_rest"] < 0.1 and o["gum_coverage"] < 0.1
    assert o["q_random"] > 3 * o["q_panel"] > 3 * stats.norm.ppf(0.95)
    assert o["n_panel"] == 24**2


def test_m3_own_flights(res):
    o = need(res, "own_flights")
    assert o["flights_needed"] == 9 == ceil(1 / 0.10) - 1
    assert (o["q"] == "infinite") == (o["n_flights"] < 9)


def test_m4_campaign_matches_its_budget(res):
    c = res["campaign"]
    assert sum(c["shares"].values()) == pytest.approx(1)
    assert c["z_sd"] == pytest.approx(1, abs=0.05), "the budget is right in the simulation, by construction"
    assert abs(c["mean_error"]) < 4 * c["u_plot_median"] / sqrt(4000)
    standin_sizes(res)
    assert max(c["shares"], key=c["shares"].get) == "time since reference"


def test_m5_three_ways(res):
    t = res["three_ways"]
    assert set(METHODS) <= set(t)
    K, m = res["settings"]["K"], res["settings"]["m"]
    assert K + 1 >= 10
    for key in [k for k in ("conformal_flights", "conformal_repair") if k in t]:
        # the theorem's lower bound, and no more conservative than treating the new flight's scores as infinite
        assert LEVEL - 4 * t[key]["se"] <= t[key]["coverage"] < LEVEL + 1 / (K + 1) + 1 / (K * m) + 4 * t[key]["se"]
    assert t["bayes_with_b"]["coverage"] == pytest.approx(t["gum_full"]["coverage"], abs=0.005)
    assert t["bayes_with_b"]["width"] == pytest.approx(t["gum_full"]["width"], rel=0.005)
    assert t["bayes_conditional"]["coverage"] < t["gum_missing"]["coverage"] < t["gum_full"]["coverage"]
    if "conformal_repair" in t:
        assert t["conformal_repair"]["q_median"] > t["conformal_flights"]["q_median"], "the labels show that the budget is short"
    standin_sizes(res)
    assert t["gum_full"]["coverage"] == pytest.approx(LEVEL, abs=0.02)
    assert t["gum_missing"]["coverage"] < 0.7 and t["bayes_conditional"]["coverage"] < 0.4
    assert t["conformal_one_flight"]["coverage"] < 0.8 and t["conformal_one_flight"]["sd_between"] > 3 * t["conformal_flights"]["sd_between"]
    for bad in ("gum_missing", "bayes_conditional", "conformal_one_flight"):
        assert t[bad]["score"] > max(t["gum_full"]["score"], t["conformal_flights"]["score"]), "the interval score ranks the failures last"


def test_m5_calibration_units(res):
    u = res["calibration_units"]
    for v in u.values():
        if v["K"] < 9:
            assert v["coverage_flights"] == 1.0, "fewer than nine flights: the interval is the whole line"
        else:
            assert LEVEL - 4 * v["sd_pooled"] / sqrt(v["n_sets"]) <= v["coverage_flights"] < LEVEL + 1 / (v["K"] + 1) + 0.02
        assert v["n_eff"] == pytest.approx(0.09 / v["sd_pooled"] ** 2 - 2, rel=0.01)
    standin_sizes(res)
    assert u["20x60"]["n_eff"] < 2 * u["20x6"]["n_eff"], "ten times the plots do not double the information"
    assert u["60x6"]["n_eff"] > 2 * u["20x60"]["n_eff"], "three times the flights do"
    assert u["1x200"]["coverage_pooled"] < 0.8
    rho = res["miss_correlation"]
    assert 0 < rho < 1
    # design effect of Week 2.14, accurate to first order, hence for many flights
    assert u["60x6"]["n_eff"] == pytest.approx(360 / (1 + 5 * rho), rel=0.15)


def test_m6_labels(res):
    standin_sizes(res)
    L = res["labels"]
    se = 0.01                       # 1500 campaigns with a spread of the coverage of less than 0.3
    a, s, v = L["as stated"], L["scale x3"], L["slope"]
    for lab in ("zero", "injected"):
        assert s[lab]["q"] == pytest.approx(a[lab]["q"], abs=0.03), "these labels cannot see the scale"
        assert s[lab]["coverage"] < 0.75
    assert a["injected"]["coverage"] < LEVEL - se < a["zero"]["coverage"]
    assert a["optical"]["coverage"] > LEVEL + se, "the intervals also cover the error of the source"
    assert s["optical"]["q"] > 1.1 * a["optical"]["q"] and s["optical"]["coverage"] > 0.87
    assert all(v[lab]["coverage"] < 0.5 for lab in ("zero", "injected", "optical"))
    # bias from a reflectance slope: d * slope * 2.8 nm * E_out / pi / (1 - d)
    assert v["bias"] == pytest.approx(0.4 * 2e-4 * 2.8 * 1200 / pi / 0.6, abs=0.01)


def test_m6_shift(res):
    standin_sizes(res)
    s = res["shift"]
    assert s["absolute"] < 0.6 and s["normalised_old_time"] < 0.6
    assert s["normalised_actual_time"] > 0.88 and s["gum_actual_time"] > 0.88


def test_m7_validation(res):
    v = res["validation"]["zero_targets"]
    assert v["n_flights"] * v["n_panels"] == 30
    f = v["full"]
    assert f["zeta_sd"] == pytest.approx(1, abs=0.03)
    assert f["by_flight"] == pytest.approx(0.05, abs=0.02)
    assert f["n_eff"] < 30
    standin_sizes(res)
    assert f["naive"] > 0.2 and 6 <= f["n_eff"] < 8
    assert v["missing"]["zeta_sd"] > 2 and v["missing"]["En_pass"] < 0.5 < f["En_pass"]


def test_m7_null_test(res):
    n = need(res, "validation", "null_plots")
    assert n["covered"] <= n["n"] and n["En_pass"] <= n["n"]
    if res["standin"]:
        # 20 plots, scores nearly independent: rms of zeta within its 99.9 % range
        lo, hi = (sqrt(stats.chi2.ppf(q, 20) / 20) for q in (0.0005, 0.9995))
        assert n["n"] == 20 and lo < n["sd"] < hi


def test_m7_sensitivity(res):
    s = need(res, "sensitivity")                    # may be cut, brief section 4
    assert s["0.333"]["u_plot"] < s["1.000"]["u_plot"] < s["3.000"]["u_plot"]
    assert s["0.333"]["coverage"] < s["1.000"]["coverage"] <= s["3.000"]["coverage"]


def test_m7_statement_table(res):
    S = res["statements"]
    assert len(S) >= 3
    for method, row in S.items():
        for col in ("conditions_on", "covers_if", "averages_over", "broken_by", "demonstrated"):
            assert len(row.get(col, "").strip()) > 10, f"{method}: the cell '{col}' is empty"
        assert any(ch.isdigit() for ch in row["demonstrated"]), f"{method}: the demonstrated failure needs a number"
