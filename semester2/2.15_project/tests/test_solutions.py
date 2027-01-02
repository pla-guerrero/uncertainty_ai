"""Every number in solutions/reference_report.md and in the answers of the solved notebook, checked against the
executed notebook (results.json) and recomputed where a first-principles value exists. Also the arithmetic of the
brief, the rubric, the report template and the talk outline.

The reference report is about the synthetic stand-in: its checks are skipped when results.json comes from own data.
"""
import re
from math import ceil, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
REPORT = (WEEK / "solutions" / "reference_report.md").read_text()
MASTER = (WEEK / "project_master.py").read_text()
BRIEF = (WEEK / "brief.md").read_text()


@pytest.fixture(scope="module")
def res():
    r = load_results(WEEK)
    if not (r["standin"] and r["input"]["project1_standin"]):
        pytest.skip("the reference report and the notebook's answers describe the stand-in")
    return r


# ---------------------------------------------------------------------------------------------------------------
# The reference report: a registry of every numeric token and the value behind it
# ---------------------------------------------------------------------------------------------------------------
def tokens(text):
    """Numeric tokens of the report, without project numbers, exponents, unit superscripts and section numbers."""
    text = re.sub(r"(Week \d\.\d+|Project \d)", " ", text)
    text = re.sub(r"\^\{?-?\d+\}?", " ", text)
    text = re.sub(r"[⁻²¹]+", " ", text)
    text = re.sub(r"^#+ \d+\.", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])", text)


def claims(r):
    """(token as printed, value it must equal to the printed precision). A token may have several meanings."""
    s, g, b, sc, cf, t = r["settings"], r["gum"], r["bayes"], r["scene_posterior"], r["conformal_one_flight"], r["three_ways"]
    one, u, lab, val, shift = cf["one_depth"], r["calibration_units"], r["labels"], r["validation"], r["shift"]
    ex, full, bx, bf, z = g["exercised"], g["full"], b["exercised"], b["full"], val["zero_targets"]
    pct = lambda x: 100 * x
    c = [
        ("90", pct(1 - s["alpha"])), ("0.90", 1 - s["alpha"]), ("16", s["plot_size"]), ("0.056", full["u_plot"]), ("90.5", pct(t["gum_full"]["coverage"])),
        ("60", pct(t["gum_missing"]["coverage"])), ("32", pct(t["bayes_conditional"]["coverage"])), ("11", sc["covered"]), ("20", sc["n_plots"]),
        ("73", pct(t["conformal_one_flight"]["coverage"])), ("20", s["m_one_flight"]), ("20", s["K"]), ("93", pct(t["conformal_flights"]["coverage"])),
        ("9", ceil(1 / s["alpha"]) - 1), ("9", r["own_flights"]["flights_needed"]), ("1", r["own_flights"]["n_flights"]),
        # evidence
        ("65", pct(r["campaign"]["shares"]["time since reference"])), ("24", pct(r["campaign"]["shares"]["spectrometer scale"])), ("0.064", r["campaign"]["u_plot_median"]),
        # table of section 3
        ("0.249", ex["u_pixel"]), ("0.0275", ex["u_plot"]), ("0.0557", full["u_plot"]), ("0.240", bx["sd_pixel_conditional"]), ("0.0154", bx["sd_plot_conditional"]),
        ("0.0168", bf["sd_plot_conditional"]), ("0.241", bx["sd_pixel"]), ("0.0275", bx["sd_plot_with_Sf"]), ("0.0557", bf["sd_plot_with_Sf"]),
        ("0.0274", bx["sd_plot_marginal"]), ("0.0543", bf["sd_plot_marginal"]), ("90.4", pct(ex["truth_pixel"]["coverage"])), ("19", ex["truth_plot"]["k"]),
        ("20", full["truth_plot"]["k"]), ("91.0", pct(bx["truth_pixel"]["coverage"])), ("19", bx["truth_plot"]["with_Sf"]["k"]), ("20", bf["truth_plot"]["with_Sf"]["k"]),
        ("1.645", s["coverage_factor"]), ("1.63", full["coverage_factor_mc"]), ("1", s["prior_F"][0]), ("0.94", bx["A_pixel"]), ("0.9998", bx["A_plot"]),
        ("0.042", bx["averaged_posteriors_shift_max"]), ("1.61", cf["q_injected"]), ("89.7", pct(cf["coverage_same_frames"])), ("89.8", pct(cf["coverage_field_pixels"])),
        # statement table
        ("4", pct(one["gum_coverage"])), ("1.7", pct(one["coverage_panel_to_rest"])),
        # table of section 5
        ("2000", s["n_campaigns"]), ("6", s["m"]),
        *[(tok, t[key][col]) for key, row in {
            "gum_full": ("0.905", "0.077", "0.209", "0.248"), "gum_missing": ("0.595", "0.077", "0.118", "0.376"), "bayes_conditional": ("0.319", "0.044", "0.059", "0.619"),
            "bayes_with_b": ("0.905", "0.077", "0.209", "0.248"), "conformal_one_flight": ("0.734", "0.200", "0.164", "0.322"),
            "conformal_flights": ("0.933", "0.040", "0.224", "0.243"), "conformal_repair": ("0.937", "0.035", "0.251", "0.272")}.items()
          for tok, col in zip(row, ("coverage", "sd_between", "width", "score"))],
        ("0.74", t["gum_full"]["p05"]),
        # learned band depth
        ("1.02", sc["sd_prior_route"]), ("0.36", sc["sd_plot_median"]), ("3.2", sc["err_max"]), ("15", sc["n_passed"]), ("9", sc["covered_passed"]),
        ("0.70", sc["frame"]["mean"]), ("0.06", sc["frame"]["sd"]), ("1.12", sc["frame_truth"]), ("0.905", sc["coverage_when_model_holds"]),
        # central panel
        ("0.400", one["depth"]), ("576", one["n_panel"]), ("4.5", one["q_panel"]), ("-5.5", one["bias_outside"]), ("88.9", pct(one["coverage_random_split"])), ("23.5", one["q_random"]),
        # units
        ("45", u["20x6"]["n_eff"]), ("57", u["20x60"]["n_eff"]), ("60", u["20x60"]["m"]), ("154", u["60x6"]["n_eff"]), ("60", u["60x6"]["K"]), ("6", u["60x6"]["m"]),
        # validation
        ("20", val["null_plots"]["n"]), ("1.03", val["null_plots"]["sd"]), ("6", z["n_flights"]), ("5", z["n_panels"]), ("30", z["n_flights"] * z["n_panels"]),
        ("37", pct(z["full"]["naive"])), ("6.2", pct(z["full"]["by_flight"])), ("6.6", z["full"]["n_eff"]),
        *[(tok, lab[w][name]["coverage"]) for name, row in {"zero": ("0.92", "0.70", "0.33"), "injected": ("0.88", "0.66", "0.28"), "optical": ("0.95", "0.90", "0.41")}.items()
          for tok, w in zip(row, ("as stated", "scale x3", "slope"))],
        ("0.44", shift["absolute"]), ("0.93", shift["normalised_actual_time"]), ("0.93", shift["gum_actual_time"]), ("0.68", r["sensitivity"]["0.333"]["coverage"]),
    ]
    return c


# tokens that are definitions or settings, each checked in test_settings_quoted_in_the_report
SETTINGS = {"0.1": "agreement with Project 1", "0.3": "plots' reflectance, and the share of the calibration line", "0.5": "reflectance and F of the plots", "2.5": "F of the plots",
            "10": "reference frames", "6": "target frames", "0.0002": "slope", "3": "scale of the source; minutes", "1": "minutes, |E_n|", "5": "nominal rejection rate"}


def test_reference_report_numbers_equal_the_executed_values(res):
    printed = set(tokens(REPORT))
    for token, value in claims(res):
        assert token in printed, f"claim {token} is not in the report any more: update the registry"
        decimals = len(token.split(".")[1]) if "." in token else 0
        assert abs(float(token) - value) <= 0.55 * 10**-decimals, f"report prints {token}, the notebook gives {value:.6g}"


def test_every_number_in_the_reference_report_is_registered(res):
    missing = sorted(set(tokens(REPORT)) - {t for t, _ in claims(res)} - set(SETTINGS), key=float)
    assert not missing, f"numbers in reference_report.md without a check: {missing}"


def test_settings_quoted_in_the_report(res):
    for kind in ("exercised", "full"):
        for scale in ("pixel", "plot"):
            assert abs(res["gum"][kind][f"ratio_to_project1_{scale}"] - 1) < 0.001
    assert "rng.uniform(0.3, 0.5, (n_camp" in MASTER and "rng.uniform(0.5, 2.5, (n_camp" in MASTER
    assert "LED_SCALE = 0.03" in MASTER and 'dict(slope=2e-4)' in MASTER and 'dict(scale=3.0)' in MASTER and "minutes=3.0 * A1" in MASTER
    assert res["settings"]["prior_F"] == [1.0, 1.0]
    p1 = load_results(WEEK.parents[1] / "semester1" / "1.15_project")
    assert p1["reference"]["n_frames"] == 10 and p1["headline"]["reference"]["n_frames"] == 6 and p1["assumed"]["dt_max_min"] == 1.0
    assert 100 * p1["budget"]["reference"]["full"]["effects"]["calibration line"]["share_plot"] == pytest.approx(0.3, abs=0.05)
    assert sum(e["exercised"] is False for e in p1["effects"]) == 5 and len(p1["effects"]) == 9, "'five of its nine rows are assumed'"
    assert res["validation"]["null_plots"]["En_pass"] == 20, "'|E_n| <= 1 in all'"


# ---------------------------------------------------------------------------------------------------------------
# The answers in the solved notebook
# ---------------------------------------------------------------------------------------------------------------
def quoted(*fragments):
    for f in fragments:
        assert f in MASTER, f"the notebook no longer contains: {f!r}"


def test_answer_m1(res):
    g = res["gum"]
    quoted("$0.9\\sqrt 3 = 1.56$", "with 72 % of the variance", "a coverage factor of 1.61", "the Monte Carlo run gives 1.63", "about 1 %", "1.71 for the rectangular", "2.58 for the normal",
           "2.28 for the sum", "covers 90.4 % of the pixels and 19 of 20 plots", "full budget covers 93.3 %")
    assert 0.9 * sqrt(3) == pytest.approx(1.56, abs=0.005) and 0.99 * sqrt(3) == pytest.approx(1.71, abs=0.006) and stats.norm.ppf(0.995) == pytest.approx(2.58, abs=0.005)
    p1 = load_results(WEEK.parents[1] / "semester1" / "1.15_project")
    w = p1["budget"]["reference"]["full"]["effects"]["time since reference"]["share_plot"]
    assert 100 * w == pytest.approx(72, abs=0.5)
    x = np.linspace(-1, 1, 20001) * sqrt(3 * w)                       # rectangular term of variance w plus a normal one of variance 1 - w
    k = [optimize.brentq(lambda k: np.mean(stats.norm.sf((k - x) / sqrt(1 - w))) - a / 2, 0, 5) for a in (0.10, 0.01)]
    assert k == pytest.approx([1.61, 2.28], abs=0.006)
    assert g["full"]["coverage_factor_mc"] == pytest.approx(1.63, abs=0.006) and g["full"]["coverage_factor_mc"] == pytest.approx(k[0], rel=0.03)
    assert 100 * g["full"]["truth_pixel"]["coverage"] == pytest.approx(93.3, abs=0.05)


def test_answer_m2(res):
    b, sc, g = res["bayes"], res["scene_posterior"], res["gum"]
    quoted("($A = 0.9998$)", "0.0275 in both for the exercised effects, 0.0557 for all", "$A = 0.94$, the standard deviation falls from 0.249 to 0.241", "by up to 0.042",
           "0.015 (0.017 with the flat field), about a third of the full budget", "16 of 20 plots are covered", "ratio 0.0154/0.0275 lets one expect 64 %", "0.0543 instead of 0.0557", "known a priori to 0.22",
           "from 1.02 (depth prior alone) to 0.36 per plot, and to 0.06", "0.40168 instead of 0.40000", "about 254.6", "into $-0.43$ in $F$: nearly seven",
           "11 of 20 intervals", "largest error of 3.2", "covers 90.5 %", "rejects the model in 5 plots; of the 15 that pass, 9 are covered")
    assert b["full"]["sd_plot_conditional"] == pytest.approx(0.017, abs=0.0005) and b["full"]["sd_plot_conditional"] / g["full"]["u_plot"] == pytest.approx(1 / 3, abs=0.05)
    assert b["exercised"]["truth_plot"]["conditional"]["k"] == 16
    k = stats.norm.ppf(0.95) * 0.0154 / 0.0275
    assert 100 * (2 * stats.norm.cdf(k) - 1) == pytest.approx(64, abs=0.5)
    assert 1 / sqrt(20) == pytest.approx(0.22, abs=0.005)
    f = sc["frame"]
    assert f["d_mean"] == pytest.approx(0.40168, abs=5e-6) and sc["d0"] == pytest.approx(0.4)
    assert 0.4 * 1200 / pi / 0.6 == pytest.approx(254.6, abs=0.05)
    assert -254.6 * (f["d_mean"] - 0.4) == pytest.approx(-0.43, abs=0.005) and sc["frame_error"] == pytest.approx(-0.43, abs=0.006)
    assert sc["frame_z"] == pytest.approx(-6.9, abs=0.1) and sc["n_chi2_rejected"] == 5


def test_answer_m3(res):
    o = res["conformal_one_flight"]["one_depth"]
    quoted("To reach 89 %", "had to be 23.5 and the half-width 7.6, five times the mean injected $F$", "up to 6 % lower in the corners", "from the panel is 4.5", "is 1.7 %", "576 pixels")
    assert o["half_width_random"] == pytest.approx(7.6, abs=0.05) and o["half_width_random"] / 1.5 == pytest.approx(5, abs=0.15)
    p1 = load_results(WEEK.parents[1] / "semester1" / "1.15_project")
    assert 100 * (1 - p1["reference"]["rho_min"] / p1["reference"]["rho_max"]) == pytest.approx(6, abs=0.5)


def test_answer_m5(res):
    t, u = res["three_ways"], res["calibration_units"]
    quoted("Coverage is 0.60 and 0.32", "average coverage is 0.73", "standard deviation of 0.20", "covers 0.905 on average over campaigns and below 0.74 in one campaign of twenty",
           "varies half as much", "becomes 3.4 and the interval 12 % wider", "0.272 against 0.243", "from 0.044 to 0.039", "rises from 45 to 57", "360 scores from 60 flights reach 0.024", "of a miss 0.24)")
    assert t["conformal_flights"]["sd_between"] / t["gum_full"]["sd_between"] == pytest.approx(0.5, abs=0.05)
    assert t["conformal_repair"]["q_median"] == pytest.approx(3.4, abs=0.05) and t["conformal_repair"]["width"] / t["conformal_flights"]["width"] == pytest.approx(1.12, abs=0.005)
    assert (u["20x6"]["sd_pooled"], u["20x60"]["sd_pooled"], u["60x6"]["sd_pooled"]) == pytest.approx((0.044, 0.039, 0.024), abs=0.0006)
    assert res["miss_correlation"] == pytest.approx(0.24, abs=0.005) and u["1x20"]["n_eff"] < 1 and u["8x6"]["coverage_flights"] == 1.0
    for a, b in (("gum_full", "bayes_with_b"),):
        for col in ("coverage", "width", "score"):
            assert round(t[a][col], 3) == round(t[b][col], 3), "'the same to three digits'"


def test_answer_m6(res):
    L, s = res["labels"], res["shift"]
    quoted("rises from 1.88 to 2.30 and the coverage stays at 0.90, with 0.83 for plots with $F > 2$", "falls to 0.70 and 0.66", "give 0.88 and not 0.90", "give 0.95 there, against 0.93 for true labels", "the 3 % of the source",
           "by $+0.143$, more than twice", "between 0.28 and 0.41", "(0.93 for both)", "0.42 to 0.44")
    assert (L["as stated"]["optical"]["q"], L["scale x3"]["optical"]["q"]) == pytest.approx((1.88, 2.30), abs=0.005)
    assert L["scale x3"]["optical"]["coverage_high_F"] == pytest.approx(0.83, abs=0.005)
    assert L["slope"]["bias"] == pytest.approx(0.143, abs=0.0006) and L["slope"]["bias"] / res["campaign"]["u_plot_median"] > 2
    assert (s["normalised_old_time"], s["absolute"], s["gum_actual_time"]) == pytest.approx((0.42, 0.44, 0.93), abs=0.0055)


def test_answer_end():
    quoted("Five flights allow a level of $5/6 = 83\\,\\%$", "nine labelled flights are the minimum")
    assert 100 * 5 / 6 == pytest.approx(83, abs=0.5)


# ---------------------------------------------------------------------------------------------------------------
# The theorem of the brief, section 5C, by simulation with strongly dependent plots
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("K, m", [(9, 4), (20, 6), (19, 1)])
def test_flight_rank_rule_covers(K, m):
    rng = np.random.default_rng(K)
    n = 40_000
    s = np.abs(rng.standard_normal((n, K + 1, 1)) + 0.3 * rng.standard_normal((n, K + 1, m)))
    k = ceil(0.9 * (K + 1) * m - 1e-9)
    assert k <= K * m
    q = np.sort(s[:, :K].reshape(n, K * m), axis=1)[:, k - 1]
    cov = np.mean(s[:, K] <= q[:, None], axis=1)
    assert cov.mean() >= 0.9 - 4 * cov.std() / sqrt(n)
    if m == 1:
        assert cov.mean() == pytest.approx(k / (K + 1), abs=4 * cov.std() / sqrt(n)), "the lemma of Week 2.11"


def test_brief_numbers_of_flights():
    assert ceil(1 / 0.10) - 1 == 9 and ceil(1 / 0.05 - 1e-9) - 1 == 19
    assert "nine flights with labels at 90 %, nineteen at 95 %" in BRIEF and "$K/(K + 1)$" in BRIEF


# ---------------------------------------------------------------------------------------------------------------
# Arithmetic of the brief, the rubric, the report template and the talk outline (no results needed)
# ---------------------------------------------------------------------------------------------------------------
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
    assert (analysis, report, 20 - analysis - report) == (14, 4, 2) and "Analysis 14 h, report 4 h, talk and review 2 h" in BRIEF
    assert "Pass.** 70 of 100" in BRIEF and "at least 4000 draws" in BRIEF and "N_DRAWS = 4000" in MASTER
    assert "The seven intervals of M5" in BRIEF and MASTER.count("three[key] = judge") + MASTER.count('three["') >= 5


def test_rubric_adds_up_to_one_hundred():
    text = (WEEK / "solutions" / "rubric.md").read_text()
    crit = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| ([ASRT]\d) \| [^|]+ \| (\d+) \|", text, flags=re.M)}
    cats = {c: sum(v for k, v in crit.items() if k[0] == c) for c in "ASRT"}
    assert cats == {"A": 40, "S": 20, "R": 28, "T": 12} and "analysis 40, statements 20, report 28, talk 12" in text
    assert "analysis 20, statements 10, report 14, talk 6" in text and "70 of 100" in text
    assert sorted(crit) == ["A1", "A2", "A3", "A4", "A5", "R1", "R2", "R3", "R4", "R5", "S1", "S2", "S3", "T1", "T2", "T3"]
    assert "criteria A1 to A5" in BRIEF and "criteria R1 to R5" in BRIEF and "criteria T1 to T3" in BRIEF


def test_report_template_has_six_pages():
    pages = rows("report_template.md", "| Section | Pages")
    assert sum(float(r[1]) for r in pages) == 6.0 and len(pages) == 8
    text = (WEEK / "report_template.md").read_text()
    for section in (r[0] for r in pages[1:]):
        assert f"## {section}" in text, f"section {section} of the page budget has no skeleton"
    for n in (1, 2, 3, 4):
        assert f"**Table {n}**" in text or f"**Table {n}:**" in text


def test_talk_outline_has_fifteen_minutes():
    slides = rows("talk_outline.md", "| # | Slide")
    assert len(slides) == 9 and sum(float(r[-1]) for r in slides) == 15
    assert "wrong by 6 %" in (WEEK / "talk_outline.md").read_text()      # three times the stated 2 %


def test_parallel_weeks_are_cited_by_title_only():
    for path in ("brief.md", "report_template.md", "talk_outline.md", "review_form.md", "project_master.py", "solutions/reference_report.md", "solutions/rubric.md"):
        assert not re.search(r"Weeks? 2\.(9|12|13)\b", (WEEK / path).read_text()), path
