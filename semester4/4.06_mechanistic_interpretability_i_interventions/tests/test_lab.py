"""Checkpoints for Lab 4.6. They mark the numbers in results.json.

Identities are tested tightly, results of the trained networks as statements with room for differences between
machines. Tests that compare the digits quoted in the prose run only with UQCOURSE_STRICT=1 (author's check).
"""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: digits of the reference run")
BOTH, H0, H1 = "layer 0, both heads, at B and D", "layer 0, head 0, at B and D", "layer 0, head 1, at B and D"


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_formulas(res):
    for r in res["a1"]:
        assert r["ded"] == pytest.approx(r["ded_exact"], rel=0.01)
        assert r["ant"] == pytest.approx(r["ant_exact"], rel=0.06)
    exact = [(0.01604, 0.00083), (0.0775, 0.03), (0.03875, 0.0225), (0.10667, 0.21333), (0.10667, 0.2)]
    assert [(r["ded_exact"], r["ant_exact"]) for r in res["a1"]] == [pytest.approx(e, abs=1e-5) for e in exact]


def test_a2_phase_diagram(res):
    a = res["a2"]
    sup, p, I = np.array(a["superposed"]), np.array(a["p"]), np.array(a["I"])
    pstar = 4 * I / (2 + 5 * I)
    for r in range(len(I)):
        assert sup[r, p < 0.9 * pstar[r]].all(), "below the formula's boundary two features share the unit"
        assert not sup[r, p > 1.5 * pstar[r]].any()
    assert a["worst_excess"] < 1.05, "training should be at least as good as the better of the two named solutions"
    assert a["loss_ratio_min"] > 0.75


def test_a3_geometry(res):
    dense, mid, sparse = (res["a3"][k] for k in ("1.0", "0.25", "0.01"))
    assert (dense["n_kept"], mid["n_kept"], sparse["n_kept"]) == (2, 4, 5)
    assert dense["gaps"][0] == pytest.approx(90, abs=5) and dense["D"] == pytest.approx([1, 1], abs=0.05)
    assert min(dense["norms"][:2]) > 0.9, "the two most important features"
    assert mid["gaps"] == pytest.approx([90] * 4, abs=8) and mid["D"] == pytest.approx([0.5] * 4, abs=0.05)
    assert sparse["gaps"] == pytest.approx([72] * 5, abs=8) and sparse["D"] == pytest.approx([0.4] * 5, abs=0.04)


def test_b1_training(res):
    assert min(res["b1"]["acc"]) > 0.98 and res["b1"]["acc_one_layer"] < 0.5
    assert res["b1"]["acc_one_layer"] > 0.1


def test_b2_hooks(res):
    b = res["b2"]
    assert b["self_patch"] < 1e-4 and b["after"] == 0 and b["linear"] < 1e-4, "patching with the run's own values changes nothing; hooks removed"
    assert b["zeroed"] > 1


def test_b3_prompts(res):
    for r in res["b3"]:
        assert r["acc_clean"] > 0.97 and r["acc_corrupt"] > 0.85
        assert r["M_clean"] > 5 and r["M_corrupt"] < -5 and min(r["ind"]) > 0.5


def test_b4_patching(res):
    b = res["b4"]
    assert b[BOTH]["noise_mean"] > 0.95 and b[BOTH]["den_mean"] > 0.95
    assert abs(b["layer 0, both heads, at the query"]["noise_mean"]) < 0.03
    l1 = [b[f"layer 1, head {h}, at the query"]["noise_mean"] for h in (0, 1)]
    assert b["layer 1, both heads, at the query"]["noise_mean"] == pytest.approx(1, abs=1e-3)
    assert sum(l1) == pytest.approx(1, abs=1e-3), "the last layer enters the logits linearly"
    for h in (0, 1):
        r = b[f"layer 1, head {h}, at the query"]
        assert r["noise_mean"] == pytest.approx(r["den_mean"], abs=1e-3), "no interaction in a linear read-out"


def test_b4_interaction_and_uncertainty(res):
    for r in res["b4x"]:
        assert r["d0"] + r["n1"] == pytest.approx(r["joint"], abs=0.05)
        assert r["interaction"] == pytest.approx(r["d0"] - r["n0"], abs=0.05)
    u = res["b4u"]
    assert u[H0]["sd_between"] > 3 * u[H0]["se_within"], "the seed is the unit of replication"
    assert u[BOTH]["sd_between"] < 0.03
    for v in res["b4"][H0]["noise"]:
        assert v["lo"] < v["est"] < v["hi"]


def test_b5_presence(res):
    b = res["b5"]
    for var in ("value | previous token", "query | current token", "query | position"):
        assert min(b[var]["task"]) > 0.95 and b[var]["selectivity"] > 0.4
    assert b["query | current token"]["untrained_task"] > 0.95 and b["value | previous token"]["untrained_task"] < 0.4
    assert res["b5x"]["token_control"] > 0.97, "few types: any labelling can be memorised"
    assert res["b5x"]["mlp_control"] > 2 * np.mean(b["value | previous token"]["control"])


def test_b5_use(res):
    c = res["b5c"]
    assert c["query | current token"]["mean"] > 0.9 and abs(c["query | position"]["mean"]) < 0.1
    assert abs(c["query | previous token"]["mean"]) < 0.05 and 0.3 < c["value | previous token"]["mean"] < 0.7
    assert np.mean(c["query | position"]["acc"]) > 0.9 and np.mean(c["value | previous token"]["acc"]) < 0.25


def test_b6_ablation(res):
    b = res["b6"]
    for layer in (0, 1):
        both = np.mean(b[f"{layer}[0, 1]zero"]["acc"])
        assert both < 0.25 and min(np.mean(b[f"{layer}[{h}]zero"]["acc"]) for h in (0, 1)) > both + 0.3


def test_b7_abstraction(res):
    assert res["b7_linear"] == {"neuron": 3 / 16, "direction": 1.0}
    b = res["b7"]
    right, off, none = b["layer 0, both heads, at j"], b["layer 0, both heads, at j - 1"], b["no intervention"]
    assert right["mean"] > 0.93 and np.mean(right["changed"]) > 0.9
    assert 0.4 < none["mean"] < 0.6 and max(none["changed"]) < 0.05 and np.mean(off["changed"]) < 0.1
    for h in (0, 1):
        assert none["mean"] - 0.02 < b[f"layer 0, head {h}, at j"]["mean"] < right["mean"]


def test_b8_steering(res):
    b = res["b8"]
    at = b["alphas"].index(1.0)
    cur, pos, rnd = (np.mean(b[k], axis=0) for k in ("current token", "position", "random"))
    assert cur[0][0] > 0.95 and cur[at][1] > 0.8 and rnd[at][1] < 0.1 and pos[at][0] > 0.8
    assert cur[-1][1] < cur[at][1], "far outside the data the effect degrades"


@strict
def test_quoted_digits(res):
    a = lambda x, d=0.0006: pytest.approx(x, abs=d)
    assert res["a2"]["boundary"]["1.0"]["last"] == 0.7 and res["a2"]["loss_ratio_min"] == a(0.88, 0.005)
    for k in ("0.1", "0.2", "0.4", "0.7"):
        q = res["a2"]["boundary"][k]
        assert q["last"] <= q["p_star"] + 1e-9 < q["last"] + 0.1
    s = res["a3"]["0.01"]
    assert np.mean(s["b"]) == a(-0.27, 0.005) and np.mean(s["norms"]) == a(1.16, 0.006)
    assert min(res["b1"]["acc"]) > 0.999 and res["b1"]["acc_one_layer"] == a(0.27, 0.005)
    assert np.mean([r["prev"] for r in res["b3"]]) == a(0.33, 0.01)
    u = res["b4u"]
    assert (u[BOTH]["mean"], u[BOTH]["lo"], u[BOTH]["hi"]) == a((0.994, 0.989, 1.000))
    assert (u[H0]["mean"], u[H0]["lo"], u[H0]["hi"], u[H0]["sd_between"], u[H0]["se_within"]) == a((0.372, 0.203, 0.541, 0.136, 0.012))
    assert [v["est"] for v in res["b4"][H0]["noise"]] == a([0.405, 0.309, 0.193, 0.388, 0.564])
    sums = [r["n0"] + r["n1"] for r in res["b4x"]]
    assert (min(sums), max(sums)) == a((0.89, 0.97), 0.005)
    b, c = res["b5"], res["b5c"]
    controls = [np.mean(v["control"]) for v in b.values()]
    assert (min(controls), max(controls)) == a((0.15, 0.33), 0.006) and b["query | position"]["selectivity"] == a(0.67, 0.005)
    assert np.mean(b["query | current token"]["task"]) > 0.9995 and np.mean(b["query | position"]["task"]) > 0.9995
    assert res["b5x"]["mlp_control"] == a(0.996) and res["b5x"]["token_control"] == a(1.0)
    cur, pos = c["query | current token"]["mean"], c["query | position"]["mean"]
    assert (cur, pos) == a((0.992, 0.015)) and cur / pos > 50
    assert np.mean(c["query | position"]["acc"]) == a(0.98, 0.005) and np.mean(c["value | previous token"]["acc"]) == a(0.075)
    assert c["value | previous token"]["mean"] == a(0.5, 0.005)
    assert min(res["b6"]["1[0]zero"]["acc"] + res["b6"]["1[1]zero"]["acc"]) > 0.98 and np.mean(res["b6"]["1[0, 1]zero"]["acc"]) == a(0.04, 0.005)
    for layer in (0, 1):
        for h in (0, 1):
            assert np.mean(res["b6"][f"{layer}[{h}]resample"]["acc"]) < np.mean(res["b6"][f"{layer}[{h}]zero"]["acc"])
    r, o = res["b7"]["layer 0, both heads, at j"], res["b7"]["layer 0, both heads, at j - 1"]
    assert (r["mean"], np.mean(r["changed"]), np.mean(o["changed"])) == a((0.994, 0.987, 0.0)) and o["mean"] == a(0.51, 0.005)
