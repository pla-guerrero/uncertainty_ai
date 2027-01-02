"""Checkpoints for Lab 4.12. They mark the numbers in results.json.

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
A, B, C, D, E = "A home", "B neighbour", "C dry", "D orchard", "E home look"


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def near(x, abs=0.0006):
    return pytest.approx(x, abs=abs)


def test_a1_pretraining(res):
    a = res["a1"]
    assert a["split_ok"], "visible and hidden patches must together be a permutation of all patches"
    assert a["loss"][-1] < a["loss"][0] and a["parameters"] == 19_232


def test_a2_last_layer_is_a_distance(res):
    a = res["a2"]
    assert a["identity_error"] < 1e-8 and a["rank_corr"] > 0.999999
    assert 0.2 < a["sigma"] < 0.8 and a["a"] > 0


def test_a3_conformal_holds_at_home_only(res):
    for name, row in res["a3"].items():
        reg = row["regions"]
        for r in (A, E):
            assert reg[r]["conformal"]["coverage"] == pytest.approx(0.90, abs=0.06), (name, r)
        assert reg[C]["conformal"]["score"] > reg[A]["conformal"]["score"], name
    assert res["a3"]["frozen"]["regions"][C]["conformal"]["coverage"] < 0.8
    assert res["a3"]["from scratch"]["factor"] > 2 * res["a3"]["frozen"]["factor"], "features fitted to the same labels: sigma too small"


def test_a3_runs(res):
    runs = res["a3_runs"]
    assert all(len(v) == 3 for table in runs.values() for v in table.values())
    assert np.mean([c for _, c in runs["frozen"][C]]) < 0.8


def test_a4_laplace_moves_confidence_not_answers(res):
    for name, row in res["a4"].items():
        for r, e in row["regions"].items():
            assert e["mode"]["accuracy"] == e["laplace"]["accuracy"]
            assert e["laplace"]["confidence"] <= e["mode"]["confidence"] + 1e-12
            assert e["probit_error"] < 0.06
    f = res["a4"]["frozen"]["regions"]
    assert f[C]["v"] > f[A]["v"] and f[D]["v"] > f[A]["v"]
    for r in (C, D):
        assert f[r]["laplace"]["ece"] < f[r]["mode"]["ece"] and f[r]["laplace"]["ece"] > f[A]["laplace"]["ece"]


def test_a5_embedding_scores(res):
    a = res["a5"]
    for s in ("mahalanobis", "knn"):
        assert a[D][s] > 0.85 and a[C][s] > 0.85
        assert a[E][s] == pytest.approx(0.5, abs=0.06), "region E differs in F only"
    assert a[E]["input"] == pytest.approx(0.701, abs=0.03)          # no network involved


def test_a6_toy(res):
    t = res["a6"]["toy"]
    assert t["retained"] == near(0.99971, 1e-5) and t["r2_F"] == near(0.0016, 5e-5)
    assert t["direction"] == pytest.approx([0.928, 0.372], abs=0.0005)
    assert (t["sd_kept"], t["sd_dropped"]) == pytest.approx((16.47, 0.278), abs=0.005)


def test_a6_collapse(res):
    h = res["a6"]["heads"]
    assert h["frozen"]["r2"] < 0.2 and h["band statistics"]["r2"] == pytest.approx(0.93, abs=0.01)
    assert h["contrast"]["r2"] > 0.6, "the same pretraining keeps F if its channel has unit variance"
    assert h["frozen"]["cov_home"] > 0.84 and h["frozen"]["cov_E"] < 0.6
    assert h["frozen"]["bias_E"] > 0.7 and abs(h["band statistics"]["bias_E"]) < 0.1
    assert h["frozen"]["auroc"] == pytest.approx(0.5, abs=0.06)


def test_a7_encoder_variance(res):
    a = res["a7"]
    assert all(r["between"] > 0 and r["within"] > 0 for r in a.values())
    assert a[C]["needed"] ** 2 > a[C]["between"] ** 2 + a[C]["within"] ** 2, "a common bias is in neither term"


def test_a8_abstention(res):
    s = res["a8"]["signals"]
    assert s["confidence"]["err25"] < s["mode"]["err25"], "the last-layer variance improves the ranking"
    assert s["confidence"]["err50"] < res["a8"]["all"] and s["embedding"]["err50"] < res["a8"]["all"]
    assert s["embedding"]["kept_from"][A] > s["mode"]["kept_from"][A]


def test_b1_library(res):
    b = res["b1"]
    assert b["a_ratio"] == pytest.approx(1, abs=0.02) and b["sigma_ratio"] == pytest.approx(1, abs=0.005)
    assert b["coef_diff"] < 0.01 and b["cov_err"] < 1e-6


def test_b2_reproduction(res):
    b = res["b2"]
    for name, e in b["encoders"].items():
        assert e["accuracy"][0] > 0.75 and e["accuracy"][-1] < 0.6 and e["ece"][-1] > e["ece"][0], name
    p = b["probes"]
    assert max(abs(x - y) for x, y in zip(p["mode"]["ece"][3:], p["temperature"]["ece"][3:])) < 0.06
    assert p["mode"]["ece"][-1] > 0.2


@strict
def test_reference_digits_a(res):
    a3 = res["a3"]
    assert res["a2"]["sigma"] == near(0.440) and a3["from scratch"]["sigma"] == near(0.116)
    assert a3["from scratch"]["regions"][A]["rmse"] == near(0.46, 0.005)
    assert [a3[k]["factor"] for k in ("frozen", "fine-tuned", "from scratch")] == pytest.approx([1.69, 2.02, 6.45], abs=0.005)
    c = a3["frozen"]["regions"][C]
    assert (c["conformal"]["coverage"], c["bias"], c["conformal"]["width"] / 2) == pytest.approx((0.346, 1.239, 0.947), abs=0.001)
    assert np.sqrt(c["rmse"] ** 2 - c["bias"] ** 2) == near(0.763)
    assert a3["frozen"]["regions"][B]["conformal"]["coverage"] == near(0.824)
    span = lambda k, r: [round(f([x[1] for x in res["a3_runs"][k][r]]) + 1e-9, 2) for f in (min, max)]
    assert [span("frozen", r) for r in (A, C, D)] == [[0.90, 0.93], [0.19, 0.35], [0.23, 0.65]]
    assert [span("fine-tuned", r) for r in (A, C, D)] == [[0.91, 0.93], [0.45, 0.59], [0.40, 0.66]]
    assert [span("from scratch", r) for r in (A, C, D)] == [[0.91, 0.92], [0.52, 0.86], [0.64, 0.87]]
    for r in (C, D):
        for i in range(3):
            e = {k: v[r][i][0] for k, v in res["a3_runs"].items()}
            assert e["frozen"] == max(e.values()) and e["from scratch"] < e["frozen"]
    others = [x[1] for t in res["a3_runs"].values() for r in (C, D) for x in t[r]]
    assert sorted(others)[-3] == near(0.741, 0.002) and min(others) == near(0.186, 0.001)


@strict
def test_reference_digits_classification(res):
    f, s = res["a4"]["frozen"]["regions"], res["a4"]["from scratch"]["regions"]
    assert (f[C]["mode"]["accuracy"], f[C]["mode"]["confidence"], f[C]["mode"]["ece"], f[C]["laplace"]["ece"]) == near((0.610, 0.935, 0.325, 0.257))
    assert (f[D]["mode"]["ece"], f[D]["laplace"]["ece"]) == near((0.214, 0.128))
    assert f[C]["mode"]["ece"] == pytest.approx(f[C]["mode"]["confidence"] - f[C]["mode"]["accuracy"], abs=1e-9), "one sign in all bins"
    assert f[C]["mode"]["called_stressed"] == near(0.89, 0.005) and f[A]["v"] == near(0.7, 0.05) and min(f[C]["v"], f[D]["v"]) > 6
    assert (s[A]["mode"]["ece"], s[A]["laplace"]["ece"]) == near((0.093, 0.150)) and min(e["v"] for e in s.values()) > 200
    assert max(e["probit_error"] for k in res["a4"].values() for e in k["regions"].values()) == near(0.039)
    a5 = res["a5"]
    assert (a5[C]["mahalanobis"], a5[D]["mahalanobis"], a5[E]["mahalanobis"], a5[E]["input"]) == near((0.964, 0.990, 0.509, 0.701))
    assert max(abs(v["mahalanobis"] - v["knn"]) for v in a5.values()) < 0.02
    assert a5[C]["rmse_ratio"] > a5[D]["rmse_ratio"]


@strict
def test_reference_digits_collapse_to_abstention(res):
    h = res["a6"]["heads"]
    assert (h["frozen"]["r2"], h["frozen"]["r2_3000"], h["contrast"]["r2"], h["band statistics"]["r2"]) == near((0.0, 0.08, 0.88, 0.93), 0.006)
    assert (h["frozen"]["sigma"], h["band statistics"]["sigma"]) == near((0.52, 0.13), 0.005)
    assert (0.5 / 15.5) ** 2 == near(0.001, 0.0001)
    c = res["a7"][C]
    assert (c["between"], c["within"], c["needed"]) == near((0.40, 0.32, 1.53), 0.005)
    assert np.hypot(c["between"], c["within"]) / c["needed"] == near(1 / 3, 0.01)
    assert (c["cov_one"], c["cov_pool"]) == near((0.26, 0.33), 0.005)
    a = res["a8"]
    assert a["all"] == near(0.263)
    quote = dict(mode=(0.225, 0.208, 0.60), confidence=(0.083, 0.153, 0.48), embedding=(0.159, 0.163, 0.11), fused=(0.084, 0.153, 0.12))
    for k, (q25, q50, share) in quote.items():
        s = a["signals"][k]
        assert (s["err25"], s["err50"]) == near((q25, q50)), k
        assert s["kept_from"][C] + s["kept_from"][D] == near(share, 0.0051), k
    e80 = [s["err80"] for s in a["signals"].values()]
    assert max(e80) - min(e80) < 0.01


@strict
def test_reference_digits_reproduction(res):
    b = res["b2"]; p = b["probes"]
    for e in b["encoders"].values():
        assert all(x > y for x, y in zip(e["accuracy"][:4], e["accuracy"][1:5])) and abs(e["accuracy"][4] - 0.5) < 0.02
    assert b["encoders"]["frozen"]["ece"][:2] == near([0.027, 0.023]) and b["temperature"] == near(1.07, 0.005)
    assert max(abs(x - y) for x, y in zip(p["mode"]["ece"], p["temperature"]["ece"])) < 0.0101
    assert p["gp"]["ece"][0] / p["mode"]["ece"][0] == near(1.6, 0.05)
    assert (p["gp"]["ece"][4], p["mode"]["ece"][4]) == near((0.363, 0.493))
    assert all(0 < p["mode"]["ece"][i] - p["gp"]["ece"][i] < 0.03 for i in (2, 3))
    assert p["gp"]["ece"][-1] < 0.05 and p["gp"]["confidence"][-1] < 0.55
    assert b["halves"][4] == near([0.511, 0.632], 0.001) and b["halves"][5][1] > b["halves"][5][0]
    assert all(h < a for a, h in b["halves"][:4])
