"""Every number in solutions/reference_report.md and in the answers of the solved notebook, checked against the executed
notebook (results.json) and recomputed where a first-principles value exists. Also the claims and the arithmetic of the
brief, the rubric, the report template and the talk outline.

Numbers of M7 describe the stand-in: the registry is skipped when results.json comes from own data.
"""
import os
import re
from math import ceil
from pathlib import Path

import numpy as np
import pytest

from uqcourse import spectra
from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
REPORT = (WEEK / "solutions" / "reference_report.md").read_text()
MASTER = (WEEK / "project_master.py").read_text()
BRIEF = (WEEK / "brief.md").read_text()
ROWS = ("spread", "learned noise", "propagated budget", "spread + noise", "spread + noise + hidden rows", "counted twice")
SETS = ("within", "new flights, panels", "new flights, field")


@pytest.fixture(scope="module")
def res():
    r = load_results(WEEK)
    if not r["standin"]:
        pytest.skip("the reference report and the notebook's answers describe the stand-in")
    return r


def tokens(text):
    """Numeric tokens without week, project, claim, milestone and section numbers, exponents and subscripts."""
    text = text.replace("−", "-")
    text = re.sub(r"(Weeks? \d\.\d+|Projects? \d|Result \d|Claim \d|section \d|\bM\d\b|\b1/21\b|c_\d)", " ", text)
    text = re.sub(r"[⁻²¹]+", " ", text)
    text = re.sub(r"^#+ \d+\.", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.])(?:(?<![\w)\]}])[-+])?\d+(?:\.\d+)?(?![\w])", text)


def agree(token, value):
    decimals = len(token.split(".")[1]) if "." in token else 0
    tolerance = 0.505 * 10**-decimals
    if os.environ.get("UQCOURSE_STRICT") != "1":  # retrained networks differ between processors; digits are an author check
        tolerance = max(2 * tolerance, 0.08 * abs(value))
    return abs(float(token) - value) <= tolerance


def check(text, claims, settings):
    """Every claim is printed and right; every printed token is a claim or a named setting."""
    printed = tokens(text)
    for token, value in claims:
        assert token in printed, f"{token} is not in the text any more: update the registry"
        assert agree(token, value), f"the text prints {token}, the notebook gives {value:.6g}"
    missing = sorted(set(printed) - {t for t, _ in claims} - set(settings))
    assert not missing, f"numbers without a check: {missing}"


def pct(x):
    return 100 * x


# ---------------------------------------------------------------------------------------------------------------
# The reference report
# ---------------------------------------------------------------------------------------------------------------
def report_claims(r):
    s, b, c, sh, lc, sp = r["settings"], r["baseline"], r["comparison"], r["shift"], r["learning_curve"], r["split"]
    ab, comp, al, own, k60, ba = r["ablation"], r["component_sd"], r["alarms"], r["own"], r["correction_at_60"], r["abstention"]
    d, e = r["verdict"]["against FLD"]["difference"], r["verdict"]["against repair"]["difference"]
    out = [("8", s["n_pix"] ** 0.5), ("6", s["n_frames"]), ("90", pct(1 - s["alpha"])), ("24", s["K_train"]), ("20", s["K_cal"]), ("12", s["n_campaigns"]), ("12", s["m"]), ("100", s["n_new"]),
           ("-0.118", d["mean"]), ("-0.144", d["lower"]), ("-0.091", d["upper"]), ("0.043", e["mean"]), ("0.016", e["lower"]), ("0.070", e["upper"]),
           ("54", pct(b["shares"]["sun drift"])), ("1.02", b["z_rms"]), ("0.001", s["decay"]),
           ("-1.68", r["weight_decay"]["0.0001"]["patches"]), ("+1.46", r["weight_decay"]["0.0001"]["flights"]), ("-1.32", r["weight_decay"]["0.001"]["flights"]),
           ("-0.19", k60["hybrid"]), ("-0.44", k60["true"]), ("-0.28", k60["repair"]), ("0.55", sh["haze"]["repair, calibrated"]["coverage"]), ("0.77", sh["low sun"]["repair, calibrated"]["coverage"]),
           ("0.005", comp[SETS[2]]["spread"]), ("0.084", comp[SETS[2]]["rmse"]), ("0.996", ab[SETS[0]]["counted twice"]["coverage"]),
           ("0.58", r["flight_mean"]["learned noise as independent"]["coverage"]), ("0.81", r["flight_mean"]["rows with their correlation"]["coverage"]),
           ("2.62", r["q_median"]["hybrid"]), ("1.645", 1.644854), ("1.74", sp["q_patches"]), ("0.80", sp["coverage_patches"]), ("0.94", sp["coverage_flights"]),
           ("0.321", lc["48"]["hybrid"]["score"]), ("0.300", lc["48"]["repair"]["score"]), ("47", pct(al["haze"]["null_test"])), ("5", pct(al["same season"]["null_test"])),
           ("2.96", r["recalibrated"]["late"]["q"]), ("0.93", r["recalibrated"]["late"]["coverage"]),
           ("87", pct(ba["learned noise"]["low_sun_kept"])), ("0.097", ba["all"]), ("0.101", ba["learned noise"]["rmse_kept"]), ("0.084", ba["distance from the training range"]["rmse_kept"]),
           ("0.53", r["blind"]["slope"]["fld_true"]), ("0.71", r["blind"]["scale x3"]["fld_true"])]
    for toks, name in zip(("0.107 0.056 0.051 0.083", "0.104 0.061 0.068 0.114", "0.119 0.076 0.084 0.112"), SETS):
        out += list(zip(toks.split(), r["rmse"][name].values()))
    table = {"spread": "0.11 0.659 0.13 0.843 0.11 1.104", "learned noise": "0.88 0.196 0.76 0.312 0.68 0.448", "propagated budget": "0.96 0.222 0.90 0.272 0.84 0.341",
             "spread + noise": "0.88 0.195 0.77 0.308 0.69 0.442", "spread + noise + hidden rows": "0.95 0.210 0.86 0.291 0.79 0.377", "counted twice": "1.00 0.261 0.96 0.283 0.92 0.337"}
    for row, toks in table.items():
        out += list(zip(toks.split(), [ab[n][row][k] for n in SETS for k in ("coverage", "score")]))
    table = {"FLD, budget": "0.89 0.463 0.89 0.697 0.52 0.865 0.67 1.144", "repair, calibrated": "0.92 0.303 0.92 0.390 0.77 0.287 0.55 1.430",
             "hybrid, calibrated": "0.93 0.346 0.90 0.444 0.65 0.644 0.61 1.369", "direct, calibrated": "0.98 0.559 0.96 0.602 0.93 7.721 0.81 1.071"}
    for row, toks in table.items():
        out += list(zip(toks.split(), [w[row][k] for w in (c, sh["late"], sh["low sun"], sh["haze"]) for k in ("coverage", "score")]))
    for world, toks in {"as stated": "0.96 0.93", "path x10": "0.96 0.86", "slope": "0.96 0.45", "scale x3": "0.96 0.72", "haze x4": "0.64 0.62"}.items():
        out += list(zip(toks.split(), (r["blind"][world]["apparent"], r["blind"][world]["true"])))
    for key, toks in {"within": "2.39 0.02 0.065 0.97 0.076 0.97", "field": "1.93 0.03 0.070 0.90 0.076 0.85"}.items():
        out += list(zip(toks.split(), [own[key][m][k] for m in ("one depth", "ratio map", "hybrid") for k in ("rmse", "coverage")]))
    o = own["other flight"]
    return out + [("0.067", o["one depth"]["rmse"]), ("0.92", o["one depth"]["coverage"]), ("2.08", o["hybrid"]["rmse"]), ("0.03", o["hybrid"]["coverage"])]


# definitions and settings of the report; those that the code sets are checked in test_settings_quoted
REPORT_SETTINGS = {"0.85": "rule", "95": "level of the t interval", "1": "formulas", "32.5": "centre of the sun angles", "0": "minutes", "3": "minutes", "2": "minutes", "45": "season", "0.0003": "haze",
                   "4": "pilot campaigns; 4 by 4 pixels", "60": "angle", "55": "low sun", "65": "low sun", "0.0002": "slope", "48": "training flights", "0.0001": "weight decay"}


def test_reference_report(res):
    check(REPORT, report_claims(res), REPORT_SETTINGS)


def test_settings_quoted(res):
    for code in ("TRAIN_SZA, TRAIN_MIN = (20.0, 45.0), (0.0, 3.0)", "U_HAZE = 3e-4", "pilot = campaign_errors(4, 99)", "minutes=(2.0, 3.0)", "sza=(55.0, 65.0)", "dict(haze=4.0)", "dict(slope=2e-4)",
                 "dict(height=10.0)", "scale=3.0", "(6, 12, 24, 48)", "PATCH_OWN, MAX_WINDOW, DEGREE = 4, (96, 128), 6", 'new["coverage"] >= 0.85', "x[..., TH] - 32.5", "N_FRAMES, N_PIX = 6, 64", "(1e-4, 1e-3, 1e-2)"):
        assert code in MASTER, code
    lc, sh = res["learning_curve"], res["shift"]
    # "not distinguishable from the FLD with 6 or 12, passes with 24; the repair passes with 6"
    for K in ("6", "12"):
        assert lc[K]["hybrid"]["against FLD"]["lower"] < 0 < lc[K]["hybrid"]["against FLD"]["upper"]
    assert lc["24"]["hybrid"]["against FLD"]["upper"] < 0 and lc["6"]["repair"]["against FLD"]["upper"] < 0 and lc["6"]["repair"]["coverage"] >= 0.85
    # verdict row of the table: yes, yes, no: coverage, no: both
    v = [(w["better"], w["covers"]) for w in (res["verdict"]["against FLD"], *(sh[k]["verdict"] for k in ("late", "low sun", "haze")))]
    assert v == [(True, True), (True, True), (True, False), (False, False)]
    # abstract: calibrated FLD, repair and hybrid cover 0.55 to 0.77 at low sun and under haze
    cov = [sh[w][f"{m}, calibrated"]["coverage"] for w in ("low sun", "haze") for m in ("FLD", "repair", "hybrid")]
    assert (round(min(cov), 2), round(max(cov), 2)) == (0.55, 0.77)
    o = res["own"]
    assert o["n_reference_flights"] == 1 and o["flights_needed"] == ceil(1 / 0.10) - 1 == 9 and "nine are needed besides those used for training" in REPORT
    assert res["settings"]["K_train"] + res["settings"]["K_cal"] == 44 and "Forty-four flights" in REPORT and "each of 44 flights has 12 labelled" in BRIEF


def test_sizes_are_those_of_project_1(res):
    """Runs only where Project 1 has been executed on the stand-in; nothing in this project depends on it."""
    folder = WEEK.parents[1] / "semester1" / "1.15_project"
    if not (folder / "results.json").exists():
        pytest.skip("Project 1 has no results here")
    p = load_results(folder)
    if not p["standin"]:
        pytest.skip("Project 1 was run on own data")
    a, s = p["assumed"], res["settings"]
    assert (s["u_scale"], s["u_flat"], s["u_height"], s["kappa_F"]) == pytest.approx((p["data"]["u_scale"], a["u_flat"], a["u_height_m"], a["kappa_F"]), rel=1e-3)
    assert s["u_session"] == pytest.approx(a["tau_session"] * (1 + 1 / a["n_sessions"]) ** 0.5) and s["sun_30"] == pytest.approx(a["drift_rel_per_min"], rel=1e-3)
    assert s["gain"] == pytest.approx([p["calibration"]["exercised"]["mean"][i] for i in (1, 3)], rel=1e-3)
    e = p["budget"]["reference"]["full"]["effects"]
    assert s["u_map"] == pytest.approx(e["reference ratio map"]["u_plot"] / e["time since reference"]["u_plot"] * a["drift_rel_per_min"] * a["dt_max_min"] / 3**0.5, rel=0.01)


def test_sun_drift_row(res):
    """Drift row of the season: largest rate times the rms slope of ln d between 20 and 45 degrees."""
    wl, a = spectra.grid(), np.arange(19.0, 47.0)
    ld = np.log([spectra.band_depth(wl, spectra.irradiance(wl, x)) for x in a])
    sq = (np.gradient(ld, a)[1:-1]) ** 2                                        # 20 ... 45 degrees
    rms = np.sqrt((sq.sum() - (sq[0] + sq[-1]) / 2) / 25)                       # trapezoidal mean
    assert res["settings"]["sun"] == pytest.approx(res["settings"]["rate"] * rms, rel=0.01)


# ---------------------------------------------------------------------------------------------------------------
# The answers in the solved notebook
# ---------------------------------------------------------------------------------------------------------------
def answers():
    cells = re.findall(r"^# %% \[markdown\] solution\n(.*?)(?=^# %%)", MASTER, flags=re.S | re.M)
    return [c for c in cells if "**Answer.**" in c]


def answer_claims(r):
    """One entry per answer cell, M1 to M7: (claims, settings)."""
    b, w, m, ab, comp, fm = r["baseline"], r["weight_decay"], r["rmse"], r["ablation"], r["component_sd"], r["flight_mean"]
    c, lc, sh, al, rec, ba, bl, own = r["comparison"], r["learning_curve"], r["shift"], r["alarms"], r["recalibrated"], r["abstention"], r["blind"], r["own"]
    d, e = r["verdict"]["against FLD"]["difference"], r["verdict"]["against repair"]["difference"]
    W, P, F = SETS
    mean, rows = fm["learned noise as independent"], fm["rows with their correlation"]
    low, other, within, field = sh["low sun"], own["other flight"], own["within"], own["field"]
    return [
        ([("54", pct(b["shares"]["sun drift"]))], ()),
        ([("-1.68", w["0.0001"]["patches"]), ("+1.46", w["0.0001"]["flights"]), ("-1.32", w["0.001"]["flights"]), ("0.001", r["settings"]["decay"]), ("-1.29", w["0.01"]["flights"]), ("24", r["settings"]["K_train"]),
          ("0.051", m[W]["hybrid"]), ("0.068", m[P]["hybrid"]), ("0.056", m[W]["repair"]), ("0.061", m[P]["repair"]), ("0.107", m[W]["FLD"]), ("0.104", m[P]["FLD"]), ("94", b["G_median"]),
          ("0.09", b["G_median"] * 1e-3), ("0.11", m[F]["direct"]), ("0.11", m[P]["direct"]), ("1.7", low["direct, calibrated"]["rmse"])], ("0.01", "0.1")),
        ([("0.003", comp[W]["spread"]), ("0.005", comp[F]["spread"]), ("0.05", comp[W]["rmse"]), ("0.08", comp[F]["rmse"]), ("0.042", comp[W]["learned noise"]),
          ("88", pct(ab[W]["learned noise"]["coverage"])), ("76", pct(ab[P]["learned noise"]["coverage"])), ("68", pct(ab[F]["learned noise"]["coverage"])),
          ("96", pct(ab[W]["propagated budget"]["coverage"])), ("90", pct(ab[P]["propagated budget"]["coverage"])), ("84", pct(ab[F]["propagated budget"]["coverage"])),
          ("92", pct(ab[F]["counted twice"]["coverage"])), ("99.6", pct(ab[W]["counted twice"]["coverage"])), ("0.337", ab[F]["counted twice"]["score"]), ("0.377", ab[F]["spread + noise + hidden rows"]["score"]),
          ("79", pct(ab[F]["spread + noise + hidden rows"]["coverage"])), ("12", r["settings"]["m"]), ("0.034", mean["u"]), ("0.068", fm["rmse"]), ("58", pct(mean["coverage"])), ("81", pct(rows["coverage"]))], ()),
        ([("24", r["settings"]["K_train"]), ("20", r["settings"]["K_cal"]), ("0.346", c["hybrid, calibrated"]["score"]), ("0.463", c["FLD, budget"]["score"]), ("-0.118", d["mean"]), ("-0.144", d["lower"]), ("-0.091", d["upper"]),
          ("93", pct(c["hybrid, calibrated"]["coverage"])), ("0.303", c["repair, calibrated"]["score"]), ("+0.043", e["mean"]), ("0.016", e["lower"]), ("0.070", e["upper"]),
          ("-0.133", lc["6"]["repair"]["against FLD"]["mean"]), ("0.321", lc["48"]["hybrid"]["score"]), ("0.300", lc["48"]["repair"]["score"]), ("2.09", r["q_median"]["FLD"]),
          ("19", pct(c["FLD, calibrated"]["width"] / c["FLD, budget"]["width"] - 1)), ("89", pct(c["FLD, budget"]["coverage"])), ("93", pct(c["FLD, calibrated"]["coverage"])),
          ("0.032", c["FLD, calibrated"]["score"] - c["FLD, budget"]["score"]), ("2.62", r["q_median"]["hybrid"]), ("1.645", 1.644854), ("1.02", b["z_rms"])], ("95", "6", "12", "48", "0")),
        ([("90", pct(sh["late"]["hybrid, calibrated"]["coverage"])), ("2.96", rec["late"]["q"]), ("93", pct(rec["late"]["coverage"])), ("92", pct(rec["late_panels"]["before"])), ("95", pct(rec["late_panels"]["after"])),
          ("61", pct(sh["haze"]["hybrid, calibrated"]["coverage"])), ("47", pct(al["haze"]["null_test"])), ("5", pct(al["same season"]["null_test"])), ("-0.19", r["correction_at_60"]["hybrid"]), ("-0.44", r["correction_at_60"]["true"]),
          ("87", pct(ba["learned noise"]["low_sun_kept"])), ("0.101", ba["learned noise"]["rmse_kept"]), ("0.097", ba["all"]), ("26", pct(ba["spread"]["low_sun_kept"])), ("0.083", ba["spread"]["rmse_kept"]),
          ("0.084", ba["distance from the training range"]["rmse_kept"]), ("-0.221", low["verdict"]["difference"]["mean"]), ("65", pct(low["hybrid, calibrated"]["coverage"])),
          ("52", pct(low["FLD, budget"]["coverage"])), ("0.067", low["repair, calibrated"]["rmse"]), ("77", pct(low["repair, calibrated"]["coverage"]))], ("2", "60", "85")),
        ([("0.959", bl["as stated"]["apparent"]), ("0.927", bl["as stated"]["true"]), ("0.862", bl["path x10"]["true"]), ("0.452", bl["slope"]["true"]), ("2.74", bl["scale x3"]["q"]), ("2.62", bl["as stated"]["q"]),
          ("0.720", bl["scale x3"]["true"]), ("0.97", bl["increment_response"]["direct"]["mean"]), ("0.05", bl["increment_response"]["direct"]["sd"])], ("0.9", "1")),
        ([("2.5", pct(other["hybrid"]["coverage"])), ("0.08", other["hybrid"]["u_median"]), ("2.1", other["hybrid"]["rmse"]), ("0.067", other["one depth"]["rmse"]),
          ("92", pct(other["one depth"]["coverage"])), ("2.4", within["one depth"]["rmse"]), ("0.076", within["hybrid"]["rmse"]), ("28", 7 * 8 / 2), ("0.065", within["ratio map"]["rmse"]),
          ("0.076", field["hybrid"]["rmse"]), ("0.070", field["ratio map"]["rmse"]), ("85", pct(field["hybrid"]["coverage"])), ("90", pct(field["ratio map"]["coverage"]))], ()),
    ]


@pytest.mark.parametrize("i", range(7), ids=[f"M{k}" for k in range(1, 8)])
def test_answers(res, i):
    cells = answers()
    assert len(cells) == 7
    check(cells[i], *answer_claims(res)[i])


def test_ranking_statements_of_the_answers(res):
    m, ab = res["rmse"], res["ablation"]
    for k in ("FLD", "repair", "hybrid"):
        assert m[SETS[2]][k] > m[SETS[1]][k], "M2 (ii): larger error on the field than on panels"
    assert min((t["rmse"], k) for k, t in res["shift"]["low sun"].items() if k != "verdict")[1] == "repair, calibrated", "M5 (iii)"
    field = ab[SETS[2]]
    assert min(ROWS, key=lambda k: abs(field[k]["coverage"] - 0.9)) == "counted twice", "best coverage of the ablation in new flights, on vegetation"
    assert "gives the best coverage on vegetation in new flights" in REPORT
    assert field["counted twice"]["score"] < field["spread + noise + hidden rows"]["score"]


# ---------------------------------------------------------------------------------------------------------------
# The claims of the brief, sections 5D and 5E
# ---------------------------------------------------------------------------------------------------------------
def test_claim_2_identity():
    rng = np.random.default_rng(0)
    L_in, L_out, d, iota = rng.uniform(20, 80, 1000), rng.uniform(60, 200, 1000), rng.uniform(0.2, 0.6, 1000), rng.uniform(0, 3, 1000)
    F = lambda a, b: (a - d * b) / (1 - d)
    np.testing.assert_allclose(F(L_in + iota, L_out + iota) - iota, F(L_in, L_out), atol=1e-10)


@pytest.mark.parametrize("e, s", [(0.06, 0.0), (0.0, 0.002), (0.02, -0.004)])
def test_hidden_rows_act_on_F_only(e, s):
    """Scale and session errors leave a zero target at zero; on vegetation their error is proportional to F."""
    d, R, F = 0.4, 150.0, 1.5
    g_in, g_out = 1 / (1 + e + s / 2), 1 / (1 + e - s / 2)
    d_hat = d * g_in / g_out
    assert (d * R * g_in - d_hat * R * g_out) / (1 - d_hat) == pytest.approx(0, abs=1e-12)
    assert ((d * R + F) * g_in - d_hat * (R + F) * g_out) / (1 - d_hat) == pytest.approx(F * (1 - e - s * (1 + d) / (2 * (1 - d))), abs=0.01 * F)


def test_rank_rule_on_a_stratum():
    """Brief, 5D: calibrate on the 4 late patches of 20 flights, apply to new flights whose 12 patches are all late."""
    rng = np.random.default_rng(1)
    n, K, m = 20_000, 20, 4
    late = lambda K, m: np.abs(rng.standard_normal((n, K, 1)) * rng.uniform(2, 3, (n, K, m)) + 0.5 * rng.standard_normal((n, K, m)))
    k = ceil(0.9 * (K + 1) * m - 1e-9)
    q = np.sort(late(K, m).reshape(n, K * m), axis=1)[:, k - 1]
    cov = np.mean(late(1, 12)[:, 0] <= q[:, None], axis=1)
    assert 0.9 - 4 * cov.std() / n**0.5 <= cov.mean() < 0.96


# ---------------------------------------------------------------------------------------------------------------
# Arithmetic of the brief, the rubric, the report template and the talk outline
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


def test_brief():
    plan = rows("brief.md", "| Day | Milestone")
    assert len(plan) == 10 and sum(float(r[-1]) for r in plan) == 20
    analysis = sum(float(r[-1]) for r in plan if r[1].startswith("M"))
    report = sum(float(r[-1]) for r in plan if r[1] == "Report")
    assert (analysis, report, 20 - analysis - report) == (14, 4, 2) and "Analysis 14 h, report 4 h, talk and review 2 h" in BRIEF
    assert "Pass.** 70 of 100" in BRIEF and "its coverage is at least 0.85" in BRIEF
    for n in (1, 2, 3, 4):
        assert f"| Table {n} |" in BRIEF and f"| Figure {n} |" in BRIEF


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
        assert f"## {section}" in REPORT, f"the reference report lacks section {section}"
    for n in (1, 2, 3, 4):
        assert f"**Table {n}**" in text and f"**Figure {n}**" in text


def test_talk_outline(res):
    slides = rows("talk_outline.md", "| # | Slide")
    assert len(slides) == 9 and sum(float(r[-1]) for r in slides) == 15
    assert slides[0][1] == "A test error of 0.05" and agree("0.05", res["rmse"]["within"]["hybrid"])


def test_nothing_depends_on_untracked_files():
    assert "load_results" not in MASTER and "1.15_project" not in MASTER
