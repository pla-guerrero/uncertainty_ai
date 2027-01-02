"""Numbers of the reference report and of the notebook's answers against the executed notebook; the functions of the
solution on cases with known answers; the claims of the brief, section 5B; the arithmetic of brief, rubric and templates.

Digits of one reference run (report, answers) are checked only with UQCOURSE_STRICT=1: another version of torch or your own
campaign changes them.
"""
import ast
import json
import os
import re
import sys
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK))
import campaign as cp  # noqa: E402
import pipeline as pl  # noqa: E402

REPORT = (WEEK / "solutions" / "reference_report.md").read_text()
MASTER = (WEEK / "project_master.py").read_text()
BRIEF = (WEEK / "brief.md").read_text()
ROWS = ("signal noise", "reference noise", "haze drift", "correction", "scale", "session", "path height")
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: digits of the reference run")


@pytest.fixture(scope="module")
def res():
    r = load_results(WEEK)
    if not r["campaign"]["standin"]:
        pytest.skip("the reference describes the stand-in")
    return r


# --------------------------------------------------------------------------------------------------------------- digits
def tokens(text):
    text = text.replace("−", "-")
    text = re.sub(r"(Weeks? \d\.\d+|Projects? \d|Result \d|sections? \d+[A-G]?|\bM\d\b|\b1/16\b|c_\d)", " ", text)
    text = re.sub(r"[⁻²¹]+", " ", text)
    text = re.sub(r"^#+ .*$", " ", text, flags=re.M)
    return re.findall(r"(?<![\w.])(?:(?<![\w)\]}])[-+])?\d+(?:\.\d+)?(?![\w])", text)


def agree(token, value):
    decimals = len(token.split(".")[1]) if "." in token else 0
    return abs(float(token) - value) <= 0.505 * 10**-decimals


def check(text, claims, settings):
    printed = tokens(text)
    for token, value in claims:
        assert token in printed, f"{token} is not in the text any more"
        assert agree(token, value), f"the text prints {token}, the notebook gives {value:.6g}"
    missing = sorted(set(printed) - {t for t, _ in claims} - set(settings))
    assert not missing, f"numbers without a check: {missing}"


def z(toks, values):
    toks, values = toks.split(), list(values)
    assert len(toks) == len(values)
    return list(zip(toks, values))


SIDE_RUN = (7, 40, 10, -0.1014, 0.0149, -0.1213, 0.0164, -0.0198, 0.006)        # seed, days, training days; mean and half-width of the three differences


def report_claims(r):
    t, f, a, g, gs, d, u, e, iv, s = (r[k] for k in ("test", "family", "audit", "gates", "gates_sim", "drivers", "units", "error_bar", "interventions", "supports"))
    mv, sp, ds = r["minimum_viable"]["flights"]["flight_fov"], r["spread_check"], r["campaign"]["days"]
    mh = lambda x: (x["mean"], x["half"])
    out = z("12 15 15", (ds["training"], ds["calibration"], ds["test"])) + z("-0.122 0.050 0.122", (*mh(f["repair - FLD"]), -f["repair - FLD"]["mean"])) + z("+0.027 0.052 0.027", (*mh(f["network - repair"]), f["network - repair"]["mean"]))
    out += z("-0.095 0.024", mh(f["network - FLD"])) + z("0.95 0.06", mh(t["repair"]["coverage"]))
    out += z("0.197 76 0.50", (mv["u_median"], 100 * mv["shares"]["correction"], r["minimum_viable"]["largest_level"])) + z("0.1", (r["decay"],)) + z("0.99 0.27", mh(r["baseline"]["z2"]))
    out += z("12.8 1.68 2.21 1.20 1.70", (sp[k]["ratio"] for k in ("network, init", "repair, pass", "network, pass", "repair, day", "network, day")))
    out += z("1.81 1.98 1.86", (r["factors"][m] for m in ("FLD", "repair", "network"))) + [("40", 40)]
    for m, toks in {"FLD": "0.400 0.133 0.93 0.07 0.164 0.101", "repair": "0.278 0.083 0.95 0.06 0.115 0.065", "network": "0.305 0.134 0.92 0.08 0.111 0.071"}.items():
        out += z(toks, (*mh(t[m]["score"]), *mh(t[m]["coverage"]), t[m]["half"]["mean"], sqrt(t[m]["mse"]["mean"])))
    out += z("0.0003 0.071", (f["repair - FLD"]["holm"], f["repair - FLD"]["detectable"])) + z("0.034", (f["network - FLD"]["detectable"],)) + z("0.29 0.073", (f["network - repair"]["holm"], f["network - repair"]["detectable"]))
    out += z("0.89 0.12 0.92 0.10 0.89 0.12", [x for m in ("FLD", "repair", "network") for x in mh(a[m]["coverage"])])
    four = ("reported", "support", "null test", "requirement")
    for row, toks in ((g["test"], "0.72 0.10 0.10 0.08"), (g["low sun"], "0.00 1.00 0.00 0.00"), (g["haze"], "0.42 0.00 0.50 0.08"), (gs["test"], "0.81 0.05 0.04 0.10"), (gs["haze"], "0.38 0.05 0.53 0.04")):
        out += z(toks, (row[k] for k in four))
    out += z("0.04 0.089 0.145 0.56 0.60 0.93", (gs["test"]["days_alarmed"], g["low sun"]["half_median"], g["test"]["half_median"], gs["haze"]["days_alarmed"], gs["haze"]["coverage_all"], gs["haze"]["coverage_reported"]))
    for k, toks in {"patch": "0.079 23 12 43 5 16 0.2 0.4", "flight": "0.065 5 3 62 8 21 0.3 0.5", "day": "0.060 3 2 66 5 24 0.3 0.3", "campaign": "0.032 1 0.4 16 0.1 82 1 0.1"}.items():
        out += z(toks, (d[k]["u"], *(100 * d[k][r_] for r_ in ROWS)))
    out += z("0.006 0.035 0.033", (s["campaign"]["divided_by_root_n"], s["campaign"]["rms_error"], s["campaign"]["stated"]))
    w, b = iv["as stated"]["rows"], iv["haze x3"]
    out += [x for k, toks in {"haze drift": "44 7 45", "signal noise": "23 3 22", "scale": "14 9 17"}.items() for x in z(toks, (100 * w[k][c] for c in ("found", "half", "stated")))]
    out += z("45 88 9 4.4", (100 * b["rows"]["haze drift"]["stated"], 100 * b["rows"]["haze drift"]["found"], 100 * b["rows"]["haze drift"]["half"], b["mse"]["mean"] / b["stated_variance"]))
    for m, toks in {"repair": "0.90 0.01 0.91 0.01 0.93 0.01 0.96 0.01", "repair in haze x3": "0.66 0.02 0.90 0.02 0.92 0.02 0.95 0.01"}.items():
        out += z(toks, [x for c in ("budget, k = 1.645", "patch", "flight", "day") for x in mh(u[f"{m}, {c}"])])
    c, q = e["repair - FLD"], r["campaigns"]["panels"]["family"]
    out += z("88 65", (100 * e["network - repair"][k] for k in ("covers_own", "covers")))
    out += z("2.04 98 68 0.029 0.016", (u["repair, day"]["q"], 100 * c["covers_own"], 100 * c["covers"], c["sd_between_campaigns"], c["rms_se_over_days"]))
    out += z("-0.135 0.009", mh(q["repair - FLD"])) + z("+0.022 0.005", mh(q["network - repair"])) + z("39", (r["adopted"]["repair"],))
    # side runs of the author, recorded by hand: campaign.write_campaign with other seeds and sizes; not in results.json
    out += z("7 40 10 -0.101 0.015 -0.121 0.016 -0.020 0.006", SIDE_RUN) + [("7", 100 * (1 - 0.05 ** (1 / 40)))]
    out += z("18 10 +0.005 +0.045 14 9 +0.031 0.014 26 14", (18, 10, 0.005, 0.045, 14, 9, 0.031, 0.014, 26, 14))
    return out + z("0.043 0.055 0.091 9", (r["planning"]["15"]["detectable"], c["sd_days"], r["planning"]["5"]["detectable"], r["settings"]["units_needed"]))


REPORT_SETTINGS = {"95": "level of t intervals", "90": "level", "1.645": "k", "3": "minutes", "0.85": "rule", "5": "Holm level in %, days", "42": "days", "8": "challenge days; pixels", "6": "patches", "0": "c = 0", "1": "formula",
                   "32.5": "centre", "15": "days", "80": "power", "0.0001": "bound", "0.20": "h_max", "4": "challenge days", "150": "further days"}


@strict
def test_reference_report(res):
    check(REPORT, report_claims(res), REPORT_SETTINGS)
    assert res["family"]["network - FLD"]["holm"] < 1e-4
    assert res["adopted"] == {"FLD": 1, "repair": 39, "network": 0} and "the FLD in one, the network in none" in REPORT
    assert res["product"] == "repair" and res["settings"]["h_max"] == 0.20 and res["settings"]["units_needed"] == 9


def answers():
    return [re.sub(r"^# ?", "", c, flags=re.M) for c in re.findall(r"^# %% \[markdown\] solution\n(.*?)(?=^# %%)", MASTER, flags=re.S | re.M) if "**Answer.**" in c]


def answer_claims(r):
    sp, g, gs, d, u, e, iv, s = (r[k] for k in ("spread_check", "gates", "gates_sim", "drivers", "units", "error_bar", "interventions", "supports"))
    b, q = r["baseline"]["z2"], r["campaigns"]["panels"]["family"]["network - repair"]
    c, hz = e["repair - FLD"], iv["haze x3"]
    return [
        (z("0.99 0.27 76", (b["mean"], b["half"], 100 * r["minimum_viable"]["flights"]["flight_fov"]["shares"]["correction"])) + [("432", 12 * 36), ("12", 12)], ("1", "3", "0")),
        (z("1.20 1.68 12.8 1.70 0.92", (sp["repair, day"]["ratio"], sp["repair, pass"]["ratio"], sp["network, init"]["ratio"], sp["network, day"]["ratio"], sqrt(11 / 13))) + [("12", 12)], ("11", "13")),
        (z("10 8 0.089 0.145 92 98 15", (100 * g["test"]["support"], 100 * g["test"]["requirement"], g["low sun"]["half_median"], g["test"]["half_median"], 100 * g["test"]["coverage_all"], 100 * g["test"]["coverage_reported"], g["test"]["days"])), ()),
        (z("43 23 82", (100 * d["patch"]["haze drift"], 100 * d["patch"]["signal noise"], 100 * d["campaign"]["scale"])), ()),
        (z("0.901 0.009 0.962 24 0.964 0.905 0.662 0.896 0.952", (u["repair, budget, k = 1.645"]["mean"], u["repair, budget, k = 1.645"]["half"], u["repair, day"]["mean"], 100 * (u["repair, day"]["q"] / 1.644854 - 1), 0.9 + (1 + 1 / 36) / 16,
            u["repair, patch"]["mean"], u["repair in haze x3, budget, k = 1.645"]["mean"], u["repair in haze x3, patch"]["mean"], u["repair in haze x3, day"]["mean"]))
         + z("0.029 0.016 98 68 +0.022 0.005", (c["sd_between_campaigns"], c["rms_se_over_days"], 100 * c["covers_own"], 100 * c["covers"], q["mean"], q["half"]))
         + z("0.006 0.035 45 88 4.4", (s["campaign"]["divided_by_root_n"], s["campaign"]["rms_error"], 100 * hz["rows"]["haze drift"]["stated"], 100 * hz["rows"]["haze drift"]["found"], hz["mse"]["mean"] / hz["stated_variance"])), ("15", "95", "40")),
    ]


@strict
@pytest.mark.parametrize("i", range(5), ids=["M1", "M2", "M5", "M6", "M7"])
def test_answers(res, i):
    cells = answers()
    assert len(cells) == 5
    check(cells[i], *answer_claims(res)[i])


@strict
def test_statements_without_digits(res):
    g, iv = res["gates"], res["interventions"]["as stated"]["rows"]
    assert g["haze"]["days"] == 4 and g["haze"]["days_alarmed"] == 2 and g["test"]["days_alarmed"] == 2, "two of the four hazy days; two of fifteen"
    assert all(abs(v["found"] - v["stated"]) <= v["half"] for v in iv.values()), "every intervention agrees within its 95 % interval"
    assert all(abs((v["rms_error"] / v["stated"]) ** 2 - 1) <= v["half_of_squares"] for v in res["supports"].values())
    assert res["datasheet"] == (WEEK / "solutions" / "reference_datasheet.md").read_text()
    assert g["low sun"]["above_requirement"] == 0, "the requirement alone would report every low-sun patch"
    low = [k for k in res["units"] if k.endswith(", patch")]
    assert all(res["units"][k]["mean"] + res["units"][k]["half"] >= 0.9 for k in low), "calibration by patches was not clearly worse than 0.90"


# --------------------------------------------------------------------------------------------- the solution's functions
@pytest.fixture(scope="module")
def sol():
    """Functions of the solved notebook, without running it."""
    nb = json.loads((WEEK / "solutions" / "project_solution.ipynb").read_text())
    src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CHOICES", "SCOPE", "METHODS", "VISIBLE"))
            or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and [getattr(e, "id", "") for e in n.targets[0].elts] in (["VISIBLE", "HIDDEN"], ["ALPHA", "KP"]))]
    import hashlib
    g = dict(np=np, stats=stats, pl=pl, cp=cp, json=json, hashlib=hashlib, ceil=ceil, U_SCALE=0.02)
    exec(compile(ast.Module(keep, []), "solution", "exec"), g)
    return g


def test_budget_against_finite_differences(sol):
    x = np.zeros((1, 9))
    x[0] = (52.0, 128.0, 0.39, 30, 0.1, 2.0, 4e-4, 9e-4, 2e-7)
    c, vc, h = -1e-3, 4e-8, 1e-6
    F, G, rows = sol["retrieve"](x, c, vc)
    f = lambda y, c_=c: sol["retrieve"](y, c_, 0.0)[0][0]

    def dd(col, step):
        y = x.copy(); y[0, col] += step
        return (f(y) - f(x)) / step
    d_d = dd(pl.D, h) * x[0, pl.D]
    assert abs(d_d) == pytest.approx(G[0], rel=1e-4)
    assert rows["signal noise"][0] == pytest.approx(dd(0, 1e-4) ** 2 * 4e-4 + dd(1, 1e-4) ** 2 * 9e-4, rel=1e-4)
    assert rows["reference noise"][0] == pytest.approx(d_d**2 * 2e-7, rel=1e-3)
    assert rows["haze drift"][0] == pytest.approx(d_d**2 * (3e-4 * 2) ** 2, rel=1e-3)
    assert rows["correction"][0] == pytest.approx(((f(x, c + h) - f(x, c)) / h) ** 2 * vc, rel=3e-3)
    d = x[0, pl.D] * (1 + c)
    y = x.copy(); y[0, 0] *= 1.0005; y[0, 1] *= 0.9995; y[0, 2] *= 1.001                # a session error acts on both bands and on the ratio of the reference
    assert rows["session"][0] ** 0.5 / sol["CHOICES"]["u_session"] == pytest.approx(abs(F[0]) * (1 + d) / (2 * (1 - d)), rel=1e-6)
    assert f(y) == pytest.approx(F[0] * (1 + 0.0005 * (1 + d) / (1 - d)), rel=2e-3)


def test_needed_correction_returns_the_label(sol):
    t = cp.simulate(cp.campaign_errors(2, 0), 3, 1)["panel"]
    t = pl.inject(t, 2)
    x, i = t["x"], t["label"]
    c = (x[..., pl.IN] - i) / ((x[..., pl.OUT] - i) * x[..., pl.D]) - 1
    np.testing.assert_allclose(sol["retrieve"](x, c, 0.0)[0], i, atol=1e-9)
    a, cp_, v, day = pl.needed_correction(t, 3e-4)
    assert a.shape == (2, 18, 3) and cp_.shape == v.shape == (2, 18) and list(day) == [0] * 6 + [1] * 6 + [2] * 6


def test_member_weights(sol):
    day = np.repeat(np.arange(12), 6)
    w = sol["member_weights"]("day", day, 200, 50, 0)
    assert w.shape == (200, 50, 72) and (w.reshape(200, 50, 12, 6).std(axis=-1) < 1e-12).all()
    np.testing.assert_allclose(w.mean(axis=-1), 1)
    y = np.random.default_rng(1).normal(size=12)                                    # Week 3.14, Result 1: variance s_n^2 / (n + 1)
    m = (w[..., ::6] * y).mean(axis=-1)
    assert m.var() == pytest.approx(y.var() / 13, rel=0.06)
    assert sqrt((y.var() / 13) / (y.var(ddof=1) / 12)) == pytest.approx(sqrt(11 / 13))


def test_unit_quantile_and_claim_5b(sol):
    q = sol["unit_quantile"]
    assert np.isinf(q(np.ones((1, 8)), np.arange(8))).all() and np.isfinite(q(np.ones((1, 9)), np.arange(9))).all()
    s = np.random.default_rng(0).uniform(size=(1, 15 * 36))
    assert q(s, np.repeat(np.arange(15), 36))[0, 0] == np.sort(s[0])[ceil(0.9 * 16 * 36) - 1], "equal sizes: the rank rule of Project 2"
    # days of unequal size with a shared scale: both bounds of the claim
    rng, n, K = np.random.default_rng(1), 4000, 15
    sizes = rng.choice([4, 12, 40], size=K + 1)
    unit, share = np.repeat(np.arange(K + 1), sizes), []
    for _ in range(n):
        perm = rng.permutation(K + 1)                                                 # the sizes are exchangeable too
        m = sizes[perm]
        v = [abs(rng.normal(size=k) + rng.normal()) * np.exp(0.5 * rng.normal()) for k in m]
        qh = q(np.concatenate(v[:K])[None], np.repeat(np.arange(K), m[:K]))[0, 0]
        share.append(np.mean(v[K] <= qh))
    half = 3 * np.std(share) / sqrt(n)
    assert 0.9 - half <= np.mean(share) <= 0.9 + (1 + 1 / 4) / (K + 1) + half


def test_holm_and_seal(sol, tmp_path):
    np.testing.assert_allclose(sol["holm"]([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    f = tmp_path / "p.json"
    h = sol["seal"](dict(a=1), f)
    assert sol["seal"](dict(a=1), f) == h
    with pytest.raises(AssertionError):
        sol["seal"](dict(a=2), f)


def test_shares_of_a_simple_case(sol):
    """Two days of two flights: shared rows add linearly inside their scope, the scale does not average at all."""
    t = cp.simulate(cp.campaign_errors(1, 3), 2, 4, noise=False)["field"]
    f = {"repair": lambda x: np.repeat([[[1e-4], [-1e-4]]], x.shape[1], axis=2)}        # two members, constant corrections +-1e-4
    F, G, rows = sol["learned"]("repair", f, t["x"])
    w = {s: sol["support_shares"](t, f, "repair", s) for s in ("patch", "flight", "day", "campaign")}
    a = {r: np.sqrt(rows[r][0]) for r in rows}
    assert w["patch"]["signal noise"] == pytest.approx(rows["signal noise"].mean()) and w["campaign"]["signal noise"] == pytest.approx(rows["signal noise"].mean() / 24)
    assert w["campaign"]["scale"] == pytest.approx(a["scale"].mean() ** 2)
    assert w["campaign"]["haze drift"] == pytest.approx((a["haze drift"].reshape(2, 12).mean(axis=1) ** 2).mean() / 2)
    assert w["day"]["path height"] == pytest.approx((a["path height"].reshape(4, 6).mean(axis=1) ** 2).mean() / 2)
    assert w["campaign"]["correction"] == pytest.approx(np.var([1e-4, -1e-4], ddof=1) * G.mean() ** 2)


def test_files_and_arrays_agree(tmp_path):
    """The .tif route reads back the truth of the generator, and its noise has the stated size."""
    from uqcourse import data
    root = cp.write_campaign(tmp_path / "c", [("d", 3, None, {})], seed=5)
    m = data.load_manifest(root)
    cal, u, t_cal = pl.read_calibration(m)
    fl = [pl.read_flight(f, m, cal, t_cal, cp.PATCH, cp.GRID, 3.0) for f in m["flights"]]
    t, tr = pl.assemble(fl, "panel"), cp.draw(1, 3, 105)
    assert t["x"].shape == (1, 108, 9) and len(t["names"]) == 3 and u == 0.02
    session = float(cp.campaign_errors(1, 5)["session"].squeeze())
    L = tr["panel"]["L_in"].ravel() * cp.RESPONSE["in"] * (1 - session / 2) / cal["in"]["gain"]
    z_ = (t["x"][0, :, pl.IN] - L) / np.sqrt(t["x"][0, :, pl.VIN])
    assert abs(z_.mean()) < 0.5 and z_.std() == pytest.approx(1, abs=0.25)
    np.testing.assert_allclose(pl.assemble(fl, "field")["truth"][0], tr["F"].ravel(), rtol=1e-6)
    # without panel passes the reference is split, and the panel stands at t = 0
    e = {k: v for k, v in m["flights"][0].items() if k not in ("panel_passes", "geometry", "field_minutes")}
    r = pl.read_flight(e, m, cal, t_cal, cp.PATCH, cp.GRID, 3.0)
    assert r["halves"] and r["minutes_assumed"] and r["panel"].shape == (1, 6, 9) and (r["panel"][..., pl.T] == 0).all() and (r["field"][:, pl.T] == 3).all()


# --------------------------------------------------------------------------------------------------------- the documents
def table(path, start):
    lines = (WEEK / path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(start))
    out = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def test_brief_arithmetic():
    plan = table("brief.md", "| Day | Milestone")
    h = lambda f: sum(float(r[-1]) for r in plan if f(r[1]))
    assert len(plan) == 10 and h(lambda _: True) == 20 and h(lambda m: m.startswith("M")) == 14 and h(lambda m: m == "Report") == 4
    assert "Analysis 14 h, report 4 h, talk and review 2 h" in BRIEF and {f"M{k}" for k in range(9)} <= set(re.findall(r"M\d", " ".join(r[1] for r in plan)))
    mvp = BRIEF.split("### Minimum viable version (about 10 h)")[1].split("## 5.")[0]
    assert sum(int(k) for k in re.findall(r"\((\d) h\)", mvp)) == 10
    assert ceil(0.9 / 0.1 - 1e-9) == 9 and ceil(0.8 / 0.2 - 1e-9) == 4 and "9 for 90 %, 4 for 80 %" in BRIEF
    assert 4 + 4 + 6 == 14 and 9 + 5 + 6 == 20 and 15 + 15 + 6 == 36
    for code in ("calibration=15, test=15, min_training=6", '("day", 42, None, {})', "min_coverage=0.85", "alarm_p=0.10", "sza_margin=1.0", "h_max=0.20", "members=10", "C_SIM = 40", "haze=3.0", "haze=4.0", "sza=(55.0, 65.0)", "ERR, 150, 421"):
        assert code in MASTER, code


def test_rubric_arithmetic():
    text = (WEEK / "solutions" / "rubric.md").read_text()
    c = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| ([ADRT]\d) \| [^|]+ \| (\d+) \|", text, flags=re.M)}
    cat = {k: sum(v for n, v in c.items() if n[0] == k) for k in "ADRT"}
    assert cat == {"A": 44, "D": 12, "R": 32, "T": 12} and sum(cat.values()) == 100 and "analysis 44, datasheet 12, report 32, talk 12" in text
    assert 100 - c["A2"] - c["A5"] - c["T1"] - c["T2"] == 70


def test_templates():
    pages = table("report_template.md", "| Section | Pages")
    assert sum(float(r[1]) for r in pages) == 8.0
    for r in pages[1:]:
        assert f"## {r[0]}" in (WEEK / "report_template.md").read_text()
        assert f"## {r[0]}" in REPORT, r[0]
    slides = table("talk_outline.md", "| # | Slide")
    assert sum(float(r[-1]) for r in slides) == 15
    a, b = table("preregistration_template.md", "| | Field"), table("solutions/reference_preregistration.md", "| | Field")
    assert [re.sub(r"\*\*(.+?)\.?\*\*.*", r"\1", r[1]) for r in a] == [r[1] for r in b] and all(r[2] for r in b)
