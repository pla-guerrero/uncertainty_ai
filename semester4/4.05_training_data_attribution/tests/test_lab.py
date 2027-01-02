"""Checkpoints for Lab 4.5. They mark the numbers in results.json.

Identities and the convex model are tested tightly. Results that depend on trained networks are tested as
statements, with room for differences between machines. The digits quoted in the prose are those of the reference
run; `test_strict_*` compares them and runs only with UQCOURSE_STRICT=1 (author's check).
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


def test_a1_ridge(res):
    a = res["a1"]
    assert a["exact_error"] < 1e-10 and a["gp_error"] < 1e-10, "the formula is exact, and the GP form is the same number"
    assert a["first_error"] > 1e-3, "the influence function is not"
    assert 0 < a["h_max"] < 1 and a["h_sum"] < 8
    assert a["cal_h"] == pytest.approx([0.7, 0.3, 0.3, 0.7]) and a["cal_resid"] == pytest.approx([2, -1, -4, 3], abs=1e-6)
    assert a["cal_first"] == pytest.approx(2.1, abs=1e-6) and a["cal_exact"] == pytest.approx(7.0, abs=1e-6)


def test_a2_influence(res):
    a, lams = res["a2"], ("0.1", "1", "10")
    assert [a[k]["first"]["slope"] for k in lams] == pytest.approx([2.71, 1.50, 1.14], abs=0.02)
    assert [a[k]["corrected"]["slope"] for k in lams] == pytest.approx([0.93, 1.01, 1.00], abs=0.01)
    assert [a[k]["lev_mean"] for k in lams] == pytest.approx([0.17, 0.13, 0.08], abs=0.006)
    for k in lams:
        assert a[k]["first"]["corr"] > 0.9 and a[k]["corrected"]["corr"] > a[k]["first"]["corr"]
        assert a[k]["groups"]["150"]["corr"] < a[k]["groups"]["3"]["corr"]
    assert a["0.1"]["groups"]["150"]["corr"] == pytest.approx(0.72, abs=0.03)
    assert a["10"]["groups"]["150"]["corr"] == pytest.approx(0.94, abs=0.02)
    assert a["10"]["groups"]["150"]["slope"] == pytest.approx(1.45, abs=0.05)


def test_a2_infinitesimal_jackknife(res):
    a = res["a2"]["ij"]
    assert a["ij_ratio"] == pytest.approx(0.98, abs=0.04) and a["jackknife_ratio"] == pytest.approx(1.11, abs=0.05)
    assert a["model_ratio"] == pytest.approx(2.2, abs=0.1)


def test_a3_unconverged(res):
    a = res["a3"]
    get = lambda m, c: [a[t][m][c] for t in ("30", "300", "3000")]
    assert a["30"]["distance"] > 0.5 and a["3000"]["distance"] < 0.02
    assert get("influence", "corr") == pytest.approx([0.72, 0.945, 0.99], abs=0.01)
    assert get("tracin", "corr") == pytest.approx([0.76, 0.54, 0.46], abs=0.01)
    assert get("meta", "corr") == pytest.approx([1.0, 0.997, 0.99], abs=0.004)
    assert get("meta", "slope") == pytest.approx([1.06, 1.23, 1.49], abs=0.02)
    assert a["3000"]["influence"]["slope"] == pytest.approx(a["3000"]["meta"]["slope"], abs=0.02), "the metagradient tends to the influence function"
    assert a["3000"]["tracin"]["slope"] == pytest.approx(0.003, abs=0.001)


def test_a4_networks(res):
    a = res["a4"]
    assert a["n_params"] == 1539 and a["train_accuracy"] > 0.98
    assert 0.75 < a["accuracy_half"] < a["accuracy_full"] < 0.95


def test_a5_scores(res):
    a, t = res["a5"], res["a5"]["table"]
    s = {k: v["lds"] for k, v in t.items()}
    assert 0.5 < a["reliability"] < 0.85 and a["ceiling"] == pytest.approx(np.sqrt(a["reliability"]), abs=0.02)
    assert abs(s["random"]) < 0.05
    assert s["TRAK, 1 network"] < s["TRAK, 5 networks"] < s["TRAK, 20 networks"] < a["ceiling"], "the ensembling claim"
    assert s["same class and flight"] > s["same class"] > 0.1
    assert s["influence, 1 network"] > s["TRAK, 1 network"] + 0.1
    assert s["influence, 20 networks"] > s["influence, 1 network"]
    assert a["trak20_minus_tracin"]["diff"] > 4 * a["trak20_minus_tracin"]["se"]
    assert 0.005 < t["TRAK, 20 networks"]["se_subsets"] < 0.025
    assert np.std(a["blocks_of_20"], ddof=1) < 0.06


def test_a5_ablations(res):
    b = res["a5"]["ablation"]
    assert all(np.diff(b["M"]) > 0)
    k = dict(zip(b["ks"], b["k"]))
    assert max(k.values()) in (k[30], k[60], k[100]) and k[280] < 0.7 * max(k.values()) and k[5] < max(k.values())
    assert b["joint"] < k[60]
    assert max(b["curvature"]) > max(b["curvature_off"]) + 0.02, "here dropping the curvature costs something"
    top = res["a5"]["top10"]
    assert top["same_class"] > 1.5 * top["base_class"] and top["both"] > 2.5 * top["base_both"]


def test_a6_dattri(res):
    a = res["a6"]
    if not a["dattri"]:
        pytest.skip("dattri not installed")
    assert a["rel_difference"] < 1e-3, "library and own formula agree with the same projection"
    assert a["lds"] == pytest.approx(a["lds_own_projection"], abs=0.04)
    assert a["lds_512"] is None or a["lds_512"] < 0.15, "k > n: singular matrix, no information"


def test_a7_metagradient(res):
    a, r = res["a7"], res["a7"]["removed"]
    assert a["fd_error"] < 0.01
    m = [r[k]["metagradient"] for k in ("1", "15", "60", "150")]
    assert m[0] > 0.85 and m[0] > m[1] > m[2] > m[3], "first order: exact derivative, finite step"
    for k in ("1", "15", "60"):
        assert r[k]["metagradient"] > r[k]["influence, this network"] + 0.1 > r[k]["TRAK, 20 networks"]
        assert r[k]["metagradient, other run"] < 0.5
    assert a["corr_runs"] < 0.5


def test_a8_convex(res):
    c, d = res["a8"]["convex"], res["a8"]["convex_self_minus_loss"]
    assert c["self-influence"]["auroc"] == pytest.approx(0.936, abs=0.005) and c["final loss"]["auroc"] == pytest.approx(0.936, abs=0.005)
    assert abs(d["auroc"]) < 0.005 and abs(d["precision"]) < 0.04, "no advantage of self-influence over the loss"
    assert c["leverage alone"]["auroc"] == pytest.approx(0.36, abs=0.02)
    assert res["a8"]["corr_leverage_absf"] == pytest.approx(0.66, abs=0.03)


def test_a8_network(res):
    n, acc = res["a8"]["network"], res["a8"]["accuracy"]
    for k in ("self-influence", "TracIn self-influence", "final loss", "mean loss", "out-of-fold"):
        assert n[k]["auroc"] > 0.9 and n[k]["precision"] > 0.55
    assert n["leverage alone"]["auroc"] < 0.65
    assert n["self-influence"]["auroc"] > n["final loss"]["auroc"] - 0.01
    assert abs(n["self-influence"]["auroc"] - n["mean loss"]["auroc"]) < 0.02
    assert acc["the 30 wrong labels removed"]["mean"] > acc["30 by self-influence"]["mean"] > acc["nothing removed"]["mean"] + 0.03
    assert abs(acc["30 random removed"]["mean"] - acc["nothing removed"]["mean"]) < 0.02
    f = res["a8"]["false_flags"]
    assert f["rare"] / f["total"] > 1.5 * f["rare_share"], "rare correct tiles are over-represented among the false alarms"


@strict
def test_strict_a5(res):
    a = res["a5"]
    q = {"same class and flight": 0.296, "gradient product, 20 networks": 0.314, "TracIn, 5 networks": 0.359, "influence, 1 network": 0.410,
         "influence, 20 networks": 0.557, "TRAK, 1 network": 0.190, "TRAK, 5 networks": 0.383, "TRAK, 20 networks": 0.499}
    for k, v in q.items():
        assert a["table"][k]["lds"] == pytest.approx(v, abs=6e-4)
        assert a["table"][k]["se_subsets"] == pytest.approx(0.01, abs=0.0065)
    assert (a["reliability"], a["ceiling"]) == pytest.approx((0.699, 0.835), abs=6e-4)
    assert 0.499 / 0.835 == pytest.approx(0.60, abs=0.003)
    assert [a["trak20_minus_tracin"][k] for k in ("diff", "se")] == pytest.approx([0.140, 0.014], abs=6e-4)
    assert [a["trak5_minus_tracin"][k] for k in ("diff", "se")] == pytest.approx([0.024, 0.014], abs=6e-4)
    b = a["ablation"]
    assert b["k"][-1] == pytest.approx(0.22, abs=0.005) and max(b["k"]) == b["k"][b["ks"].index(60)]
    assert (b["M"][0], b["M"][-1]) == pytest.approx((0.19, 0.50), abs=0.005)
    assert (b["curvature"][2], b["curvature_off"][2]) == pytest.approx((0.57, 0.51), abs=0.005)
    assert res["a6"]["lds_512"] == pytest.approx(0.0, abs=0.03)


@strict
def test_strict_a7(res):
    a, r = res["a7"], res["a7"]["removed"]
    assert [r[k]["metagradient"] for k in ("1", "15", "60", "150")] == pytest.approx([0.94, 0.84, 0.74, 0.57], abs=0.0055)
    assert r["1"]["slope"] == pytest.approx(1.27, abs=0.005) and a["corr_runs"] == pytest.approx(0.23, abs=0.005)
    assert a["fd_error"] == pytest.approx(2e-4, abs=5e-5)
    assert [r[k]["influence, this network"] for k in ("1", "15")] == pytest.approx([0.48, 0.55], abs=0.0055)
    assert [r[k]["TRAK, 20 networks"] for k in ("1", "15")] == pytest.approx([0.28, 0.34], abs=0.0055)


@strict
def test_strict_a8(res):
    a = res["a8"]
    d = a["convex_self_minus_loss"]
    assert [d[k] for k in ("auroc", "auroc_se", "precision", "precision_se")] == pytest.approx([0.0003, 0.0005, -0.012, 0.008], abs=5e-4)
    s, m = a["network_minus_loss"]["self-influence"], a["network_minus_loss"]["mean loss"]
    assert [s[k] for k in ("auroc", "auroc_se", "precision", "se")] == pytest.approx([0.011, 0.002, 0.042, 0.023], abs=6e-4)
    assert [m[k] for k in ("auroc", "auroc_se", "precision", "se")] == pytest.approx([0.010, 0.003, 0.075, 0.022], abs=6e-4)
    assert [a["network"][k]["auroc"] for k in ("self-influence", "final loss", "mean loss")] == pytest.approx([0.967, 0.955, 0.966], abs=6e-4)
    assert 30 * a["network"]["self-influence"]["precision"] == pytest.approx(22, abs=0.5)
    f = a["false_flags"]
    assert (f["rare"], f["total"]) == (19, 66) and 19 / 66 == pytest.approx(0.29, abs=0.005) and f["rare_share"] == pytest.approx(0.10, abs=0.005)
    acc = a["accuracy"]
    assert [acc[k]["mean"] for k in ("nothing removed", "30 by self-influence", "the 30 wrong labels removed")] == pytest.approx([0.80, 0.87, 0.91], abs=0.005)
