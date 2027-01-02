"""Checkpoints for Lab 4.4. They mark the numbers in results.json.

Identities are tested tightly. Results that depend on trained networks are tested as statements, with room for
differences between machines. The digits quoted in the prose are those of the reference run; the tests that
compare them run only with UQCOURSE_STRICT=1 (author's check).
"""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: digits of the reference run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a0_network(res):
    assert res["a0"]["accuracy"] > 0.97


def test_a1_directional_derivative(res):
    assert res["a1"]["fd_error"] < 1e-4, "grad_h(A) @ v must agree with the finite difference"
    assert res["a1"]["rows"]["pattern"] > 0.9 and res["a1"]["rows"]["effect"] > 5


def test_a1_pattern_does_not_depend_on_units(res):
    for c, row in res["a1"]["units"].items():
        assert row["pattern"][0] == pytest.approx(row["pattern"][1], abs=0.01), c


def test_captum_agrees(res):
    if "captum" not in res:
        pytest.skip("captum not installed")
    for c, v in res["captum"]["mine"].items():
        assert res["captum"]["filter"][c] == pytest.approx(v, abs=0.011)


def test_a2_naive_test_rejects_true_nulls(res):
    a = res["a2"]
    assert a["mean"] == pytest.approx(0.5, abs=0.12), "expected score of a random set is 0.5"
    assert 0.1 < a["rho"] < 0.9
    assert a["rejection"]["5"] < a["rejection"]["20"] < a["rejection"]["50"]
    assert a["rejection"]["20"] > 0.3
    assert abs(a["rejection"]["50"] - a["predicted"]["50"]) < 0.15


def test_a2_rank_test(res):
    a = res["a2"]
    assert a["rank_rejection"]["magnitude"] < 0.11, "nominal 0.05, 300 repetitions, a finite reference"
    assert a["rank_rejection"]["score"] < 0.11
    assert a["rows"]["rank_magnitude"] < 0.01


def test_a3_closed_form(res):
    for lam, r in res["a3"].items():
        assert r["numeric"] == pytest.approx(r["formula"], abs=0.05), lam
    assert res["a3"]["10"]["r2c"] == pytest.approx(0.990, abs=0.001)
    assert res["a3"]["10"]["r2y"] == pytest.approx(0.598, abs=0.001)


def test_a4_bottlenecks(res):
    a = res["a4"]
    assert a["incomplete"]["ceiling"] == pytest.approx(0.72, abs=0.03)
    assert a["control"]["ceiling"] == pytest.approx(0.96, abs=0.02)
    assert a["incomplete"]["joint 1"]["label"] > a["incomplete"]["independent"]["label"] + 0.01
    for w in a:
        assert np.allclose(a[w]["independent"]["concept"], a[w]["sequential"]["concept"]), "same concept network"


def test_a5_leakage_and_control(res):
    a = res["a5"]
    for m in ("independent", "joint 1", "joint 0.1"):
        assert min(a["incomplete"][m]["increment"]) > 0.01 and max(a["incomplete"][m]["p"]) < 0.02
        assert max(a["control"][m]["increment"]) < 0.01 and np.median(a["control"][m]["p"]) > 0.02
    assert np.mean(a["incomplete"]["joint 1"]["increment"]) > 2 * np.mean(a["incomplete"]["independent"]["increment"])


def test_a6_interventions(res):
    a = res["a6"]
    ind, j = a["incomplete"]["independent"], a["incomplete"]["joint 0.1"]
    assert ind["naive"][5] < ind["naive"][0] - 0.05
    assert j["naive"][5] > j["naive"][0] + 0.05, "true concepts are wrong inputs for a leaking head"
    c = a["control"]["independent"]
    assert c["naive"][5] == pytest.approx(0.30, abs=0.02), "only the label noise remains"
    assert c["single_naive"][0] > c["single_propagated"][0]
    assert all(p <= n + 0.005 for p, n in zip(c["propagated"], c["naive"]))
    for w in a:
        for m in ("independent", "sequential", "joint 1", "joint 0.1"):
            for i in (0, 5):
                assert a[w][m]["naive"][i] == pytest.approx(a[w][m]["propagated"][i], abs=1e-9)


def test_a7_fld(res):
    a = res["a7"]
    assert [a["0.95"][k] for k in ("none", "naive", "propagated")] == pytest.approx([0.1640, 0.5143, 0.1606], abs=0.004)
    assert [a["1.0"][k] for k in ("none", "naive", "propagated")] == pytest.approx([0.0075, 0.5143, 0.0], abs=0.004)


def test_a8_projection_bound(res):
    a = res["a8"]
    assert a["lipschitz"] == pytest.approx(2.620, abs=0.002)
    assert a["dist_change"] <= a["move_max"] + 1e-4 and a["logit_change"] <= a["bound"] + 1e-3
    assert a["acc_after"] > 0.9


@strict
def test_digits_tcav(res):
    a, b = res["a1"], res["a2"]
    assert a["rows"]["effect"] == pytest.approx(31.8, abs=0.05) and a["align"] == pytest.approx(0.994, abs=6e-4)
    assert [a["dry"][k] for k in ("effect", "filter", "pattern", "hit")] == pytest.approx([-3.3, 1.00, 0.24, 0.95], abs=0.05)
    assert a["dry"]["filter"] > 0.995 and a["dry"]["pattern"] == pytest.approx(0.24, abs=0.005)
    assert a["shade"]["effect"] == pytest.approx(-2.1, abs=0.05) and a["shade"]["effect_sd"] > 2
    assert a["units"]["dry"]["filter"] == pytest.approx([0, 1], abs=0.005)
    assert res["captum"]["logistic"]["dry"] == 1.0
    assert b["extreme"] == pytest.approx(0.88, abs=0.005) and b["rho"] == pytest.approx(0.40, abs=0.005)
    assert [b["rejection"][r] for r in ("5", "20", "50")] == pytest.approx([0.38, 0.66, 0.75], abs=0.0051)
    assert [b["predicted"][r] for r in ("5", "20")] == pytest.approx([0.25, 0.59], abs=0.0051)
    assert b["p_floor_score"] == pytest.approx(0.09, abs=0.001)
    assert round((b["p_floor_score"] * 301 - 1) / 300, 2) == 0.09
    assert [b[c]["rank_magnitude"] for c in ("rows", "dry", "shade")] == pytest.approx([0.003, 0.14, 0.94], abs=0.005)


@strict
def test_digits_bottleneck(res):
    a, b, c = res["a4"], res["a5"], res["a6"]
    lab = lambda w, m: a[w][m]["label"]
    assert [lab("incomplete", m) for m in ("independent", "sequential", "joint 1", "joint 0.1")] == pytest.approx([0.63, 0.63, 0.68, 0.66], abs=0.0055)
    assert all(lab("incomplete", m) < a["incomplete"]["ceiling"] for m in ("independent", "sequential", "joint 1", "joint 0.1"))
    assert all(0.745 <= lab("control", m) < 0.765 for m in ("independent", "sequential", "joint 1", "joint 0.1"))
    assert np.max(np.abs(np.subtract(a["incomplete"]["independent"]["concept"], a["incomplete"]["joint 1"]["concept"]))) < 0.025
    inc = {m: np.mean(b["incomplete"][m]["increment"]) for m in b["incomplete"]}
    assert [inc[m] for m in ("independent", "joint 1", "joint 0.1")] == pytest.approx([0.040, 0.17, 0.17], abs=0.0051)
    assert all(max(v["p"]) == pytest.approx(0.005) for v in b["incomplete"].values())
    assert min(min(v["p"]) for v in b["control"].values()) == pytest.approx(0.09, abs=0.001)
    assert max(max(v["increment"]) for v in b["control"].values()) < 0.001
    q = lambda w, m, i: c[w][m]["naive"][i]
    assert [q("incomplete", "independent", 0), q("incomplete", "independent", 5)] == pytest.approx([0.90, 0.79], abs=0.0051)
    j = c["incomplete"]["joint 0.1"]["naive"]
    assert [j[0], j[5]] == pytest.approx([0.87, 1.09], abs=0.0051) and j[1] < j[0] and j[1] < j[2] < j[3] < j[4] < j[5]
    k = c["incomplete"]["joint 1"]["naive"]
    assert min(k) < k[0] - 0.03 and abs(k[5] - k[0]) < 0.011
    assert [q("control", "independent", 0), q("control", "independent", 5)] == pytest.approx([0.715, 0.30], abs=0.0051)
    assert [q("control", "joint 0.1", 0), q("control", "joint 0.1", 5)] == pytest.approx([0.74, 0.57], abs=0.0051)
    assert c["control"]["independent"]["single_naive"][0] == pytest.approx(0.734, abs=6e-4)
    assert c["control"]["independent"]["single_propagated"][0] == pytest.approx(0.715, abs=6e-4)
    ic = c["incomplete"]["independent"]
    assert max(abs(x - y) for x, y in zip(ic["naive"], ic["propagated"])) < 0.01
    assert c["control"]["error_corr_ndvi_ndre"] > 0.3


@strict
def test_digits_prototypes(res):
    a = res["a8"]
    assert a["move_max"] == pytest.approx(0.83, abs=0.005) and a["logit_change"] == pytest.approx(1.23, abs=0.0051)
    assert a["bound"] == pytest.approx(2.19, abs=0.005) and a["acc_before"] == a["acc_after"] == 1.0
