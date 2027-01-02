"""Checkpoints for Lab 5.3. They mark the numbers in results.json.

Tests marked `author` compare digits quoted in the prose with the reference run; they depend on library
versions and run only with UQCOURSE_STRICT=1.
"""
import json
import os
from math import log
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
author = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="digits of the reference run; set UQCOURSE_STRICT=1")
REGIONS, FISHER = ("between", "far side"), ("Fisher, full", "Fisher, diagonal")
REC, ONE, EXACT, IND = "sticky errors, recursion", "sticky errors, one frame per pass", "sticky errors, exact likelihood", "independent errors, recursion"


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_one_cell(res):
    a = res["a1"]
    assert a["step"] == pytest.approx(log(7 / 3)) and a["six_indep"] == pytest.approx(a["brute"], rel=1e-9)
    assert a["sticky"]["0.0"]["p"] == pytest.approx(a["brute"], rel=1e-9), "c = 0 must give the recursion"
    assert a["sticky"]["1.0"]["n_eff"] == pytest.approx(1.0), "c = 1: one pass, one reading"
    for c, p, n in (("0.5", 0.921, 2.90), ("0.8", 0.799, 1.63), ("0.95", 0.725, 1.15)):
        assert a["sticky"][c]["p"] == pytest.approx(p, abs=6e-4) and a["sticky"][c]["n_eff"] == pytest.approx(n, abs=0.006)


def test_a2_map(res):
    a = res["a2"]
    ind, rec, one, exact = (a[k] for k in (IND, REC, ONE, EXACT))
    assert a["base_log_score"] == pytest.approx(0.611, abs=0.001)
    assert ind["ece"] < 0.012 and ind["error"] == pytest.approx(ind["stated_error"], abs=0.008), "independent errors: the recursion is exact"
    assert rec["error"] > 4 * rec["stated_error"] and rec["sure_wrong"] > 0.05, "shared errors: overconfident"
    assert rec["log_score"] > a["base_log_score"], "worse than the prior alone"
    assert exact["log_score"] < one["log_score"] < a["base_log_score"]
    assert exact["ece"] < 0.02 and one["ece"] < 0.02 and exact["error"] < rec["error"] < one["error"]
    # digits quoted in the prose (numpy only, seeds fixed)
    assert (rec["log_score"], one["log_score"], exact["log_score"]) == pytest.approx((0.87, 0.43, 0.36), abs=0.006)
    assert (rec["stated_error"], rec["error"], one["error"], exact["error"]) == pytest.approx((0.03, 0.19, 0.21, 0.15), abs=0.006)
    assert (rec["sure"], rec["sure_wrong"], ind["sure_wrong"]) == pytest.approx((0.67, 0.08, 0.001), abs=0.006)


def test_a3_corridor(res):
    a = res["a3"]
    assert a["1"]["log_grid"] == pytest.approx(a["1"]["log_exact"], rel=1e-9), "one reading: the inverse model is exact"
    assert a["10"]["ece_grid"] > 0.05 and a["10"]["ece_exact"] < 0.01
    assert a["10"]["log_grid"] > a["3"]["log_grid"], "more readings make the grid worse"
    assert a["10"]["log_exact"] < a["3"]["log_exact"]
    assert (a["10"]["log_grid"], a["10"]["log_exact"]) == pytest.approx((0.52, 0.41), abs=0.006)
    assert (a["one_false"]["grid"], a["one_false"]["exact"]) == pytest.approx((0.78, 0.30), abs=0.005)
    b = a["beam"]
    assert (b["marginal"], b["grid5"], b["product_free"], b["exact_free"]) == pytest.approx((2 / 3, 32 / 33, 1 / 9, 0.0))


def test_b1_renderer(res):
    b = res["b1"]
    assert b["jacobian_error"] < 1e-5 * b["jacobian_size"]
    assert b["opaque_depth"] == pytest.approx(3.7, abs=0.03), "an opaque Gaussian is seen at its own depth"


def test_b3_right_model(res):
    b = res["b3"]
    assert b["eig_min"] < 1 < b["eig_max"]
    for reg in REGIONS:
        for q in ("colour", "depth"):
            assert b[f"{reg}|full|{q}"][0] == pytest.approx(0.95, abs=0.03)
        assert b[f"{reg}|diagonal|depth"][0] < 0.85
    assert b["far side|diagonal|colour"][0] < b["between|diagonal|colour"][0]


def test_b4_ause(res):
    b = res["b4"]
    assert b["calibrated_constant"] == pytest.approx(0.570, abs=0.005)
    assert b["calibrated_varying"] == pytest.approx(0.109, abs=0.003)
    assert b["hundredth"] == pytest.approx(b["calibrated_varying"], abs=1e-12), "AUSE does not see the scale"
    assert b["coverage_calibrated"] == pytest.approx(0.95, abs=0.003) and b["coverage_hundredth"] == pytest.approx(0.016, abs=0.002)
    assert b["random"] > 6 * b["calibrated_varying"]


def test_b5_wrong_model(res):
    b, t = res["b5"], res["b5"]["table"]
    assert b["misfit"] > 1.3 * 0.03 and 0 < b["gamma"] < b["n_par"] == 144
    for reg in REGIONS:
        for q in ("colour", "depth"):
            for m in FISHER:
                r = t[f"{reg}|{m}|{q}"]
                assert r["coverage"] < 0.6, "the width follows the assumed noise, not the misfit"
                assert r["ause"] < 0.5 * r["ause_random"]
                assert t[f"{reg}|ensemble|{q}"]["coverage"] > r["coverage"]
            assert t[f"{reg}|ensemble|{q}"]["coverage"] < 0.93


def test_b5_one_factor(res):
    for k, r in res["b5_scaled"].items():
        assert r["factor"] > 1 and r["after"] > r["before"], k
        assert r["ause_after"] == pytest.approx(r["ause_before"], abs=1e-9), "a factor cannot change the order"


def test_c_views(res):
    for q in ("colour", "depth"):
        c = res["c"][q]
        assert set(c["mean5"]) == {"random", "farthest", "diagonal", "full"}
        for k, (d, se) in c["diff"].items():
            a, b = k.split("-")
            assert d == pytest.approx(c["mean5"][a] - c["mean5"][b], abs=1e-9) and se > 0 and 0 <= c["wins"][k] <= 12


def test_c_quoted_author_run():
    """Digits of the 60-scene run, quoted in the lab and the notes; the notebook does not repeat that run."""
    r = json.loads((WEEK / "solutions" / "author_run_c.json").read_text())
    c, d = r["colour"], r["depth"]
    assert (c["mean5"]["random"], c["mean5"]["diagonal"]) == pytest.approx((0.175, 0.163), abs=6e-4)
    for k, v, s in (("diagonal-random", -0.0116, 0.0035), ("full-random", -0.0108, 0.0034), ("farthest-random", -0.0127, 0.0031), ("diagonal-farthest", 0.0011, 0.0037)):
        assert c["diff"][k] == pytest.approx([v, s], abs=6e-5)
    assert c["wins"]["diagonal-random"] == 40
    assert -c["diff"]["diagonal-random"][0] / c["mean5"]["random"] == pytest.approx(0.07, abs=0.005)
    assert d["diff"]["diagonal-random"] == pytest.approx([-0.018, 0.023], abs=6e-4)


@author
def test_author_digits(res):
    b3, t, s = res["b3"], res["b5"]["table"], res["b5_scaled"]
    assert (b3["not_stationary"], b3["far_from_stationary"]) == (16, 11)
    assert (b3["eig_min"], b3["eig_max"]) == pytest.approx((0.004, 5.8), rel=0.1)
    full = [b3[f"{r}|full|{q}"][0] for r in REGIONS for q in ("colour", "depth")]
    assert (round(min(full), 2), round(max(full), 2)) == (0.95, 0.96)
    assert b3["far side|diagonal|depth"][0] == pytest.approx(0.66, abs=0.006)
    assert res["b5"]["misfit"] / 0.03 == pytest.approx(2.0, abs=0.06)
    span = lambda v: (round(min(v), 2), round(max(v), 2))
    cov = lambda m: [t[f"{r}|{m}|{q}"]["coverage"] for r in REGIONS for q in ("colour", "depth")]
    assert span(cov("Fisher, full")) == (0.12, 0.33) and span(cov("ensemble")) == (0.61, 0.81)
    share = []
    for r in REGIONS:
        for q in ("colour", "depth"):
            f, e, c = (t[f"{r}|{m}|{q}"] for m in ("Fisher, full", "ensemble", "control"))
            assert max(f["ause"], t[f"{r}|Fisher, diagonal|{q}"]["ause"]) < e["ause"] and e["rmse"] < f["rmse"]
            share.append((f["ause_random"] - c["ause"]) / (f["ause_random"] - f["ause"]))
    assert span(share) == (0.65, 0.88)
    f, e = t["between|Fisher, full|depth"], t["between|ensemble|depth"]
    assert (e["rmse"], f["rmse"], e["ause"], f["ause"]) == pytest.approx((0.25, 0.41, 0.17, 0.07), abs=0.006)
    fac = lambda m: [v["factor"] for k, v in s.items() if m in k]
    assert [round(x) for x in (min(fac("Fisher")), max(fac("Fisher")), min(fac("ensemble")), max(fac("ensemble")))] == [7, 15, 2, 3]
    assert span([v["after"] for k, v in s.items() if "far" in k]) == (0.83, 0.97)
    assert min(v["after"] for k, v in s.items() if "between" in k) > 0.93
    c = res["c"]["colour"]["diff"]
    assert all(-1.2 * c[f"{k}-random"][1] < c[f"{k}-random"][0] < 0 for k in ("diagonal", "full", "farthest"))
    assert 60 < (2.8 * c["diagonal-random"][1] * 12**0.5 / 0.01) ** 2 < 130, "scenes needed for 80 % power"
