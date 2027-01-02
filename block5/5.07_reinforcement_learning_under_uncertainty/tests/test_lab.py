"""Checkpoints for Lab 5.7. They mark the numbers in results.json.

Tests named *_author compare digits quoted in the prose with the reference run. Trained networks differ between
machines and library versions, so these are skipped unless UQCOURSE_STRICT=1."""
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of quoted digits")
KINDS = ("wide", "mixed", "narrow")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_contraction(res):
    a = res["a1"]
    assert a["scipy_err"] < 1e-9
    for p in ("1", "2"):
        assert max(a["ratios"][p]) <= a["gamma"] + 1e-9, "the operator is a gamma-contraction"
    assert a["mean_gap"] < 1.0
    assert a["coin"] == pytest.approx([2.0**-k for k in range(6)], rel=1e-3)


def test_a1_control(res):
    for eps, c in res["a1"]["control"].items():
        assert c["before"] == pytest.approx(2 * float(eps)) and c["after"] == pytest.approx(0.9)


def test_a2_persistence(res):
    a = res["a2"]
    assert a["TSinf"]["sd"] == pytest.approx(2.408, rel=0.04) and a["TS1"]["sd"] == pytest.approx(1.414, rel=0.03)
    assert a["TSinf"]["cover"] == pytest.approx(0.90, abs=0.02) and a["TS1"]["cover"] == pytest.approx(0.666, abs=0.02)


def test_a3_optimism(res):
    for N, r in res["a3"].items():
        N = int(N)
        assert r["optimistic_max"] <= 2 * (N - 1)
        assert r["neutral"] == pytest.approx(2 ** (N - 1), rel=0.25)
    assert res["a3"]["10"]["optimistic"] == pytest.approx(9.2, abs=1.2)


def test_a4_pessimism(res):
    a = res["a4"]
    for c in ("best", "worst"):
        assert a[c]["oracle"]["violated"] == 0 and a[c]["count"]["violated"] <= 0.05
        assert a[c]["naive"]["violated"] > 0.9 and a[c]["naive"]["surprise"] > 0
        assert a[c]["count"]["surprise"] < -10
    assert a["best"]["oracle"]["regret"] < a["best"]["naive"]["regret"], "coverage of a good policy: pessimism helps"
    assert a["worst"]["oracle"]["regret"] > 10 * a["worst"]["naive"]["regret"], "coverage of a bad policy: pessimism hurts"
    assert a["best"]["naive"]["regret"] == pytest.approx(0.054, abs=0.02) and a["best"]["oracle"]["regret"] < 0.01
    assert a["worst"]["naive"]["regret"] == pytest.approx(0.166, abs=0.05) and a["worst"]["oracle"]["regret"] == pytest.approx(3.50, abs=0.3)


def test_b1_environment(res):
    b = res["b1"]
    assert b["eom_gap"] < 2e-3, "MuJoCo integrates the pendulum equation"
    assert b["sd_omega"] == pytest.approx(b["sd_omega_theory"], rel=0.06) and b["sd_omega_theory"] == pytest.approx(0.097, abs=5e-4)
    assert b["scripted"] == pytest.approx(20, abs=1.5)
    assert 5 / b["torque_ratio"] == pytest.approx(10.3, abs=0.05)


def test_b3_pets_learns(res):
    v = np.array(res["b3"]["PETS"])
    assert 0.95**80 == pytest.approx(0.017, abs=6e-4)
    assert v[:, 0].max() < 3, "the random trial does not swing up"
    assert np.all(v.max(1) > 10) and v[:, 4:].mean() > 8


def test_b4_calibration(res):
    b = res["b4"]
    assert b["in"]["ratio"][0] == pytest.approx(1, abs=0.12) and b["in"]["cover90"][0] == pytest.approx(0.9, abs=0.05)
    assert b["in"]["aleatoric"][0] == pytest.approx(res["b1"]["sd_omega_theory"], rel=0.15)
    assert b["out"]["epistemic"][0] > 3 * b["in"]["epistemic"][0], "the members disagree away from their data"
    assert b["out"]["rmse"][0] > b["in"]["rmse"][0]
    assert b["after_pets"]["rmse"][0] < b["out"]["rmse"][0]


def test_c1_value_of_coverage(res):
    G = {k: np.array(v["true"]).mean((1, 2)) for k, v in res["c1"]["table"].items()}
    assert G["cloning"][0] < 1.5 and G["cloning"][2] > 5, "cloning is as good as the behaviour"
    assert G["naive"][0] > 5 and max(G["naive"][1:]) < 4, "naive Q-learning needs coverage"
    assert G["model + penalty"].min() > 4.5


def test_c2_reporting(res):
    rows = res["c2"]["rows"]
    assert len(rows) == 12
    p = np.array([r["p"] for r in rows]); order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((12 - np.arange(12)) * p[order]))
    assert np.array([r["holm"] for r in rows])[order] == pytest.approx(adj), "Holm"


def test_c3_reproduction(res):
    c = res["c3"]
    for k in ("mixed", "narrow"):
        assert c["naive"][k]["over"] >= 11, "naive Q-learning overestimates"
        assert c["conservative, softmax policy"][k]["over"] <= 2, "the bound for the policy of the penalty"
        assert c["conservative"][k]["over"] >= 9, "greedy CQL is not covered by the bound"
    assert res["c3_push"]["wide"]["median"] < 0 < res["c3_push"]["narrow"]["median"]


@strict
def test_author_pets(res):
    v, d = np.array(res["b3"]["PETS"]), res["b3_diff"]
    first = [int(np.argmax(r >= 19)) if r.max() >= 19 else None for r in v.round(1)]
    assert sorted(x for x in first if x is not None) == [3, 3, 4, 5] and first.count(None) == 1
    assert v[first.index(None)].max() == pytest.approx(16, abs=0.5)
    assert (d["mean"], d["half"], d["mdd"]) == (pytest.approx(-1.75, abs=0.005), pytest.approx(3.79, abs=0.005), pytest.approx(5, abs=0.1))


@strict
def test_author_calibration(res):
    b, m = res["b4"], res["b4_multi"]
    assert b["in"]["ratio"] == pytest.approx([0.99, 0.03], abs=0.005) and b["in"]["cover90"][0] == pytest.approx(0.89, abs=0.005)
    assert b["in"]["aleatoric"][0] == pytest.approx(0.092, abs=5e-4)
    assert b["out"]["ratio"] == pytest.approx([3.0, 0.4], abs=0.05)
    assert b["upright"]["aleatoric"][0] == pytest.approx(0.49, abs=0.005) and 0.49 / 0.097 == pytest.approx(5, abs=0.1)
    assert b["out"]["aleatoric"][0] > b["out"]["epistemic"][0] and b["upright"]["aleatoric"][0] > b["upright"]["epistemic"][0]
    assert abs(b["out_slope"]) < 0.15
    assert m["out_diff"] == pytest.approx([0.08, 0.05], abs=0.005)


@strict
def test_author_offline(res):
    r = {(x["other"], x["kind"]): x for x in res["c2"]["rows"]}
    quoted = {("naive", "mixed"): (4.8, 0.6), ("naive", "narrow"): (4.9, 0.9), ("conservative", "wide"): (2.9, 1.2),
              ("conservative", "mixed"): (1.4, 0.4), ("conservative", "narrow"): (1.0, 0.7), ("cloning", "wide"): (6.1, 0.7)}
    for k, (m, h) in quoted.items():
        assert (r[k]["mean"], r[k]["half"]) == (pytest.approx(m, abs=0.051), pytest.approx(h, abs=0.051)), k
    assert max(r[("naive", k)]["holm"] for k in ("mixed", "narrow")) < 0.001
    resolved = {k for k, x in r.items() if x["holm"] < 0.05}
    assert resolved == {("naive", "mixed"), ("naive", "narrow"), ("conservative", "wide"), ("conservative", "mixed"), ("cloning", "wide")}
    assert r[("conservative", "narrow")]["holm"] == pytest.approx(0.14, abs=0.005)
    comp = res["c2"]["components"]
    for k in KINDS:
        assert comp[k]["v_init"] > comp[k]["v_data"]
    for k in ("mixed", "narrow"):
        assert comp[k]["worst"]["model + penalty"] > comp[k]["worst"]["model"]
    G = {k: np.array(v["true"]).mean((1, 2)) for k, v in res["c1"]["table"].items()}
    assert max(G, key=lambda k: G[k][2]) == "cloning"


@strict
def test_author_reproduction(res):
    c = res["c3"]
    assert c["naive"]["mixed"]["stated"] == pytest.approx(116, abs=0.5) and c["naive"]["mixed"]["true"] == pytest.approx(2.3, abs=0.051)
    assert c["naive"]["narrow"]["stated"] > 20 and c["naive"]["wide"]["over"] < 6
    assert c["conservative"]["mixed"]["over"] + c["conservative"]["narrow"]["over"] == 24
    for k in KINDS:
        assert c["conservative, softmax policy"][k]["true"] < c["conservative"][k]["true"]
    p = res["c3_push"]["narrow"]
    assert (p["mu"], p["beta"]) == (pytest.approx(0.60, abs=0.006), pytest.approx(0.96))
