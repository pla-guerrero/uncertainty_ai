"""Checkpoints for Lab 4.10. They mark the numbers in results.json.

The transformer's results depend on the training run; the bands below are wide on purpose. The digits quoted in
the prose are compared with the reference run only if UQCOURSE_STRICT=1.
"""
import os
from math import log
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of quoted digits")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def au(res, method, metric="semantic"):
    return res["c2"]["auroc"][method][metric]["value"]


def test_a1_pushforward(res):
    a = res["a1"]
    assert a["P_C"] == pytest.approx([0.7, 0.2, 0.1])
    assert (a["H_S"], a["H_C"], a["H_cond"]) == pytest.approx((1.5833, 0.8018, 0.7815), abs=1e-4)


def test_a2_bias(res):
    for name, K in (("four", 4), ("uniform40", 40)):
        for M in (5, 10, 20, 50, 200):
            r = res["a2"][name][str(M)]
            assert r["bias"] == pytest.approx(r["minus_kl"], abs=0.005), "the bias is minus the expected divergence"
            assert r["bound"] - 1e-9 <= r["bias"] <= 0
            assert r["leading"] == pytest.approx(-(K - 1) / (2 * M))
    f, u = res["a2"]["four"]["10"], res["a2"]["uniform40"]["10"]
    assert (f["bias"], f["bias_mm"]) == pytest.approx((-0.165, -0.057), abs=0.004)
    assert (u["bias"], u["bias_mm"]) == pytest.approx((-1.537, -1.139), abs=0.005)
    assert u["leading"] < u["bound"] < u["bias"], "the leading term overshoots even the bound"


def test_b3_model_learnt_the_corpus(res):
    b = res["b3"]
    assert b["acc"]["known"] > 0.95 and b["acc"]["misconception"] < 0.05 and b["misconception_repeats_corpus"] > 0.95
    assert b["acc"]["absent"] < 0.15 and b["off_grammar"] < 0.05 and b["n_test"] == 540


def test_b4_entropies(res):
    b = res["b4"]
    assert b["order_violations"] == 0, "semantic entropy cannot exceed the string entropy of the same sample"
    assert b["n_levels"] <= 42, "ten samples have 42 partitions"
    k = b["mean_by_kind"]
    for kind in ("rare", "absent", "ambiguous"):
        assert k[kind]["semantic entropy"] > k["known"]["semantic entropy"] + 0.3
    assert abs(k["known"]["semantic entropy"] - k["misconception"]["semantic entropy"]) < 0.12
    assert k["absent"]["semantic entropy"] < log(10)


def test_b4_exact(res):
    e = res["b4"]["exact"]
    assert e["max_excess"] < 1e-9 and e["H_C"] < e["H_S"]
    last = -99
    for m in ("5", "10", "20", "50"):
        r = e["by_M"][m]
        assert last < r["plug"] < r["mm"] < 0 and r["formula"] < 3 * r["plug"]
        last = r["plug"]
    assert e["rho_expected"] > 0.95 and e["rho_expected"] > e["rho"] + 0.05


def test_b5_stated_confidence(res):
    b = res["b5"]
    assert b["share_certain"] > 0.95
    assert b["stated word"]["mean"] > res["b3"]["accuracy"] + 0.2
    assert abs(b["stated word, expected"]["mean_right"] - b["stated word, expected"]["mean_wrong"]) < 0.05


def test_c2_ranking_depends_on_the_metric(res):
    assert abs(au(res, "length") - 0.5) < 0.08 and au(res, "length", "lexical") > 0.70
    assert au(res, "length", "lexical, sentence") < 0.3
    assert au(res, "semantic entropy") > au(res, "length") + 0.04
    assert au(res, "semantic entropy", "lexical") < au(res, "length", "lexical") - 0.08
    d = res["c2"]["diff"]
    assert d["length | semantic"]["lo"] > 0 and d["length | lexical"]["hi"] < 0
    for m in res["c2"]["auroc"].values():
        for r in m.values():
            assert r["lo"] <= r["value"] <= r["hi"]


def test_c3_blind_spot(res):
    c = res["c3"]
    for name, v in c["blind"].items():
        assert abs(v - 0.5) < 3.5 * c["sd0"], name
    assert c["arbitrary"]["semantic entropy"] > 0.70 and c["ambiguous_vs_known_SE"] > 0.85


@strict
def test_quoted_digits(res):
    b, c1, c2, c3 = res["b3"], res["c1"]["metrics"], res["c2"], res["c3"]
    assert b["accuracy"] == pytest.approx(0.598, abs=0.0006) and b["acc"]["ambiguous"] == pytest.approx(0.84, abs=0.005)
    assert b["n_par"] == pytest.approx(180_000, rel=0.02)
    table = {"length": (0.53, 0.81, 0.53), "answer log-prob (sum)": (0.67, 0.74, 0.57), "sequence entropy": (0.63, 0.65, 0.51),
             "semantic entropy": (0.67, 0.58, 0.49), "semantic entropy, weighted": (0.69, 0.58, 0.51), "P(True)": (0.66, 0.61, 0.53),
             "stated word": (0.5, 0.5, 0.5), "probe": (0.56, 0.52, 0.51)}
    for n, (s, l, m) in table.items():
        assert (au(res, n), au(res, n, "lexical"), c3["blind"][n]) == pytest.approx((s, l, m), abs=0.00501), n
    half = [(r["semantic"]["hi"] - r["semantic"]["lo"]) / 2 for n, r in c2["auroc"].items() if n != "stated word"]
    assert 0.04 < min(half) and max(half) < 0.06
    top = [c2["auroc"][n]["semantic"] for n in ("semantic entropy, weighted", "semantic entropy", "answer log-prob (sum)", "P(True)")]
    assert max(t["lo"] for t in top) < min(t["hi"] for t in top)
    d = c2["diff"]
    assert [d["length | semantic"][k] for k in ("value", "lo", "hi")] == pytest.approx([0.14, 0.08, 0.20], abs=0.0051)
    assert [d["length | lexical"][k] for k in ("value", "lo", "hi")] == pytest.approx([-0.23, -0.29, -0.17], abs=0.0051)
    a, q = b["accuracy"], c1["lexical"]["recall"]
    assert (a, q) == pytest.approx((0.60, 0.66), abs=0.005)
    assert 0.5 + (1 - q) / (2 * (1 - a * q)) == pytest.approx(0.78, abs=0.005)
    assert ((1 - a) * au(res, "semantic entropy") + 0.5 * a * (1 - q)) / (1 - a * q) == pytest.approx(0.61, abs=0.005)
    assert c1["lexical"]["precision"] == 1 and c1["lexical, sentence"]["precision"] == pytest.approx(0.757, abs=0.001)
    assert (au(res, "probe, lexical labels", "lexical"), au(res, "probe, lexical labels")) == pytest.approx((0.79, 0.52), abs=0.005)
    assert au(res, "length", "lexical, sentence") == pytest.approx(0.08, abs=0.005)
    assert max(c2["auroc"].items(), key=lambda t: t[1]["lexical"]["value"])[0] == "length"
    e = res["b4"]["exact"]
    assert (e["by_M"]["10"]["plug"], e["rho_expected"], e["rho"]) == pytest.approx((-0.25, 0.997, 0.79), abs=0.004)
    assert res["b5"]["share_certain"] == 1.0
    gap = {n: abs(r["mean"] - a) for n, r in res["b5"].items() if isinstance(r, dict)}
    assert min(gap, key=gap.get) == "probe"
    assert au(res, "semantic entropy") == pytest.approx(0.666, abs=0.0006) and c3["share_misconceptions"] == pytest.approx(0.355, abs=0.0006)
    assert c3["arbitrary"]["semantic entropy"] == pytest.approx(0.798, abs=0.0006)
    assert c3["ambiguous_vs_known_SE"] == pytest.approx(0.97, abs=0.005)
