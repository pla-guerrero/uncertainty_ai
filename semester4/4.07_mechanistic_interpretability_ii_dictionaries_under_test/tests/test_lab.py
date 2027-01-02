"""Checkpoints for Lab 4.7. They mark the numbers in results.json.

Identities are tested tightly. Results that depend on training are tested as statements with room for
differences between machines. Digits quoted in the prose belong to the reference run; they are compared
only if UQCOURSE_STRICT=1 is set.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of the reference run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def ci(v):
    v = np.asarray(v, float)
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def av(table, name, col):
    return float(np.mean(table[name][col]))


def test_a1(res):
    a = res["a1"]
    for k, r in a["table"].items():
        assert r["map"] == pytest.approx(max(float(k) - 1, 0))
        assert r["mean"] == pytest.approx(r["grid"], abs=1e-3), "closed form against the grid"
    assert a["table"]["1.0"]["sd"] == pytest.approx(0.603, abs=0.002)
    for z, b in a["bias"].items():
        u = float(z) - 1
        assert b == pytest.approx(u * stats.norm.cdf(u) + stats.norm.pdf(u) - float(z), abs=0.01)
    assert a["map_zero"] == pytest.approx(0.538, abs=0.005) and a["energy_top5"] == pytest.approx(0.42, abs=0.01)
    assert a["rmse_map"] == pytest.approx(0.82, abs=0.01) and a["rmse_mean"] == pytest.approx(0.64, abs=0.01)


def test_a2(res):
    a = res["a2"]
    assert abs(a["obj_gap"]) < 1e-6 and a["max_diff"] < 1e-4, "FISTA and scikit-learn solve the same problem"
    assert a["kkt"] < 1e-5, "shrinkage formula on the active set"
    assert a["bias"] == pytest.approx(-0.21, abs=0.02) and a["bias_refit"] == pytest.approx(-0.003, abs=0.002)
    assert a["l0"] == pytest.approx(3.2, abs=0.1) and a["found"] == 1.0
    assert a["mu"] == pytest.approx(0.55, abs=0.005) and a["guarantee"] == pytest.approx(1.4, abs=0.01)


def test_a3_scale(res):
    u, f = res["a3"]["unit"], res["a3"]["free"]
    assert u["norm_D"] == pytest.approx(1, abs=1e-4) and f["norm_D"] > 2
    assert f["l1"] < u["l1"] and f["l0"] > u["l0"] and f["weighted_l1"] > u["weighted_l1"]


def test_a4_recovery_and_controls(res):
    a = res["a4"]
    for k in ("l1", "topk"):
        assert av(a, f"{k} trained", "l0") == pytest.approx(3, abs=0.4), "matched sparsity"
        assert av(a, f"{k} trained", "recovery") > 0.6 and av(a, f"{k} frozen", "recovery") < 0.02
        assert av(a, f"{k} frozen", "mmcs") == pytest.approx(0.404, abs=0.02), "chance level of the notes"
        assert av(a, f"{k} trained", "ev") > av(a, f"{k} frozen", "ev") + 0.2
    assert av(a, "topk frozen", "ev") > av(a, "PCA", "ev"), "choosing per sample beats fixed directions here"
    assert av(a, "l1 trained", "ev_refit") - av(a, "l1 trained", "ev") > 0.1 > av(a, "topk trained", "ev_refit") - av(a, "topk trained", "ev")
    assert av(a, "topk trained", "probe") > av(a, "neurons", "probe") > av(a, "topk frozen", "probe")


def test_a4_shrinkage(res):
    s = res["a4_shrink"]
    assert np.mean(s["l1 trained"]) == pytest.approx(-np.mean(s["lam"]), rel=0.35)
    assert abs(np.mean(s["topk trained"])) < 0.3 * np.mean(s["lam"])
    assert all(e > o for e, o in zip(s["objective_encoder"], s["objective_exact"])), "amortisation gap"


def test_a5_reconstruction_is_not_recovery(res):
    a = res["a5"]
    assert av(a, "batch trained", "ev") > 0.6 and av(a, "batch trained", "recovery") < 0.45
    assert av(a, "topk trained", "recovery") > av(a, "batch trained", "recovery") > av(a, "topk frozen", "recovery")
    assert av(a, "topk soft", "ev") > 0.6 and av(a, "topk soft", "recovery") < 0.25
    low, _, high = res["a5_thirds"]["topk trained"]
    assert low < 0.2 and high > 0.8
    for k in ("batch", "l1"):
        assert res["a5_length"][k]["4800"]["recovery"] > res["a5_length"][k]["1200"]["recovery"]


def test_b_controls(res):
    b = res["b"]
    assert min(res["b_net"]["accuracy"]) > 0.85
    for k in ("topk", "l1"):
        assert res["b_paired"][f"{k} trained - {k} frozen"]["ev"][0] > 0.1, "only a learned dictionary reconstructs"
    assert abs(av(b, "topk trained", "probe") - av(b, "topk frozen", "probe")) < 0.08
    assert av(b, "neurons", "probe") > av(b, "topk frozen", "probe")
    assert av(b, "topk frozen", "per_latent") < 0.6 * av(b, "neurons", "per_latent"), "specificity comes with sparsity"
    assert av(b, "PCA", "ev") > av(b, "topk frozen", "ev"), "concentrated spectrum: PCA beats random atoms"


@strict
def test_quoted_digits_part_a(res):
    u, f, a, s = res["a3"]["unit"], res["a3"]["free"], res["a4"], res["a4_shrink"]
    assert (f["norm_D"], f["l1"], u["l1"]) == pytest.approx((3.5, 1.3, 2.2), abs=0.05)
    assert (f["l0"], u["l0"], f["mse"], u["mse"]) == pytest.approx((19.3, 5.7, 0.37, 0.84), abs=0.05)
    want = {("l1 trained", "recovery"): 0.83, ("topk trained", "recovery"): 0.86, ("l1 trained", "ev"): 0.58, ("l1 trained", "ev_refit"): 0.83,
            ("topk trained", "ev"): 0.83, ("topk trained", "ev_refit"): 0.86, ("topk frozen", "ev"): 0.34, ("PCA", "ev"): 0.22, ("topk trained", "probe"): 0.858,
            ("topk frozen", "probe"): 0.65, ("neurons", "probe"): 0.80, ("PCA", "probe"): 0.80, ("topk frozen", "mmcs"): 0.41, ("neurons", "mmcs"): 0.42}
    for (k, c), v in want.items():
        assert av(a, k, c) == pytest.approx(v, abs=0.006), (k, c)
    d = lambda x, y, c: ci(np.subtract(a[x][c], a[y][c]))
    assert d("topk trained", "neurons", "probe") == pytest.approx((0.057, 0.009), abs=0.0006)
    assert d("l1 trained", "neurons", "probe") == pytest.approx((0.031, 0.028), abs=0.0006)
    assert d("topk trained", "l1 trained", "recovery") == pytest.approx((0.031, 0.043), abs=0.0006)
    assert d("topk trained", "l1 trained", "ev_refit")[0] == pytest.approx(0.025, abs=0.0006)
    assert d("topk trained", "l1 trained", "ev")[0] == pytest.approx(0.26, abs=0.005)
    assert [np.mean(s[k]) for k in ("l1 trained", "topk trained", "lam")] == pytest.approx([-0.82, -0.10, 0.74], abs=0.006)
    assert [np.mean(s[k]) for k in ("objective_encoder", "objective_exact")] == pytest.approx([1.841, 1.795], abs=0.0006)
    assert np.mean(s["l0_exact"]) == pytest.approx(2.0, abs=0.05) and av(a, "l1 trained", "l0") == pytest.approx(2.9, abs=0.05)


@strict
def test_quoted_digits_a5(res):
    a, n = res["a5"], res["a5_length"]
    want = {("batch trained", "ev"): 0.74, ("batch trained", "recovery"): 0.13, ("l1 trained", "recovery"): 0.035, ("l1 trained", "ev"): 0.21,
            ("l1 trained", "ev_refit"): 0.65, ("topk trained", "recovery"): 0.49, ("topk trained", "recovery_weighted"): 0.89, ("topk soft", "ev"): 0.74, ("topk soft", "recovery"): 0.11}
    for (k, c), v in want.items():
        assert av(a, k, c) == pytest.approx(v, abs=0.006), (k, c)
    assert res["a5_thirds"]["topk trained"][::2] == pytest.approx([0.02, 0.99], abs=0.006)
    assert [n[k][s]["recovery"] for k in ("batch", "l1") for s in ("1200", "4800")] == pytest.approx([0.17, 0.33, 0.02, 0.43], abs=0.006)
    assert [n["batch"][s]["ev"] for s in ("1200", "4800")] == pytest.approx([0.75, 0.78], abs=0.006)
    assert res["a5_p"][1] / res["a5_p"][0] == pytest.approx(100, rel=0.15), "two orders of magnitude"


@strict
def test_quoted_digits_b(res):
    b, p = res["b"], res["b_paired"]
    f = p["topk trained - topk frozen"]
    assert f["probe"] == pytest.approx([0.015, 0.035], abs=0.0006) and f["per_latent"] == pytest.approx([-0.50, 0.56], abs=0.006)
    assert f["accuracy"] == pytest.approx([0.053, 0.056], abs=0.0006) and f["r2"] == pytest.approx([0.085, 0.051], abs=0.0006)
    assert p["l1 trained - l1 frozen"]["probe"] == pytest.approx([0.056, 0.021], abs=0.0006)
    assert p["topk trained - neurons"]["probe"] == pytest.approx([-0.040, 0.022], abs=0.0006)
    for c in ("accuracy", "probe"):
        m, h = p["topk trained - topk soft"][c]
        assert abs(m) < h
    m, h = p["topk trained - PCA"]["probe"]
    assert abs(m) < h
    want = {("topk trained", "ev"): 0.993, ("topk soft", "ev"): 0.983, ("PCA", "ev"): 0.987, ("neurons", "probe"): 0.837, ("topk trained", "probe"): 0.797}
    for (k, c), v in want.items():
        assert av(b, k, c) == pytest.approx(v, abs=0.0006), (k, c)
    assert av(b, "topk frozen", "ev") == pytest.approx(0.71, abs=0.005)
    assert [1 - av(b, k, "ev") for k in ("topk trained", "PCA", "topk frozen")] == pytest.approx([0.007, 0.013, 0.29], abs=0.005)
    assert 1 - av(b, "topk trained", "ev") == pytest.approx(0.007, abs=0.0005) and 1 - av(b, "PCA", "ev") == pytest.approx(0.013, abs=0.0005)
    assert [av(b, k, "per_latent") for k in ("topk trained", "neurons", "topk frozen")] == pytest.approx([0.9, 5.0, 1.4], abs=0.05)
    assert res["b_ratio"]["topk"] == pytest.approx(43, abs=1)
    concept = lambda k, i: np.mean(b[k]["concepts"], 0)[i]
    assert [concept(k, 5) for k in ("topk trained", "neurons", "topk frozen")] == pytest.approx([0.69, 0.74, 0.68], abs=0.006)
    assert [concept(k, 6) for k in ("topk trained", "PCA", "neurons")] == pytest.approx([0.79, 0.92, 0.94], abs=0.006)
    assert np.mean(res["b_net"]["pc6"]) == pytest.approx(0.987, abs=0.002)
    gaps = np.mean(b["neurons"]["concepts"], 0) - np.mean(b["topk trained"]["concepts"], 0)
    assert gaps.argmax() == 6, "haze is the largest gap"


@strict
def test_runtime(res):
    assert res["runtime"] < 180
