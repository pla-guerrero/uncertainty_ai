"""Checkpoints for Lab 2.9. They mark the numbers in results.json."""
import os
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_calibrated_on_average_only(res):
    a = res["a1"]
    assert a["err"]["all"] < 1e-3, "the forecaster is calibrated over the survey"
    assert a["base_rate"] == pytest.approx(0.2158, abs=5e-4)
    assert a["err"]["shaded"] == pytest.approx(0.240, abs=0.002) and a["bias_shaded"] == pytest.approx(0.240, abs=0.002)
    assert max(a["err"], key=a["err"].get) == "maize+shaded" and a["err"]["maize+shaded"] == pytest.approx(0.379, abs=0.002)
    assert a["n_above"] == 22 and len(a["err"]) == 37
    assert a["excess"] == pytest.approx(0.0159, abs=1e-4) and a["brier"] == pytest.approx(0.1074, abs=2e-4)
    assert min(a["mass"].values()) == pytest.approx(0.01)


def test_a2_global_against_group_test(res):
    a = res["a2"]
    assert a["p_q"] > 0.05 and a["p_q"] == pytest.approx(0.19, abs=0.04)
    assert a["null_q_mean"] == pytest.approx(10, abs=0.5), "E[Q] = B under H0"
    assert a["n_sets"] == 174
    assert a["z_max"] == pytest.approx(7.4, abs=0.05) and a["argmax"].startswith("shaded")
    assert a["crit_max"] == pytest.approx(3.69, abs=0.12)
    assert a["p_max"] == pytest.approx(1 / 2000), "the smallest p-value 1999 replicates can give"


def test_a2_power(res):
    p = res["a2"]["power"]
    for B, n80 in (("1", 1534), ("5", 770), ("10", 917), ("20", 1157), ("50", 1651)):
        assert p[B]["n80"] == pytest.approx(n80, rel=0.01)
        assert p[B]["size"] == pytest.approx(0.05, abs=0.025)
    for B in ("1", "5", "10"):
        assert p[B]["sim"] == pytest.approx(p[B]["power"], abs=0.05)
    assert p["50"]["sim"] > p["50"]["power"] + 0.1 and p["20"]["sim"] > p["20"]["power"] + 0.03, "the formula fails for sparse bins"
    assert p["5"]["sim"] == max(v["sim"] for v in p.values())
    assert p["5"]["lam1"] > 0.9 * p["50"]["lam1"] and p["1"]["lam1"] < 0.4 * p["5"]["lam1"]


def test_a3_corp(res):
    a = res["a3"]
    for name in ("f0", "full information", "base rate", "f0, shaded"):
        for key in ("brier", "log"):
            s, mcb, dsc, unc = a[name][key]
            assert s == pytest.approx(mcb - dsc + unc) and mcb > -1e-9 and dsc > -1e-9
    f0, full, sh = a["f0"], a["full information"], a["f0, shaded"]
    assert (f0["brier"][1], f0["mcb_null"]) == pytest.approx((0.0038, 0.0028), abs=3e-4)
    assert (full["brier"][1], full["mcb_null"]) == pytest.approx((0.0042, 0.0027), abs=3e-4)
    assert (f0["brier"][2], full["brier"][2]) == pytest.approx((0.063, 0.077), abs=6e-4)
    assert (sh["brier"][1], sh["mcb_null"]) == pytest.approx((0.0735, 0.0130), abs=1e-3)
    assert sh["brier"][1] > 5 * sh["mcb_null"]
    lo, hi = a["ece_range_all"]
    assert hi > 2 * lo and (lo, hi) == pytest.approx((0.015, 0.041), abs=1e-3)
    assert a["ece_range_shaded"] == pytest.approx([0.223, 0.239], abs=1e-3)


def test_a4_on_the_population(res):
    p = res["a4"]["pop"]
    for eps, rounds, bound, exc, worst in (("1e-03", 2, 16, 0.0120, 0.282), ("1e-04", 28, 159, 0.0047, 0.079), ("1e-05", 67, 1593, 0.0034, 0.034)):
        r = p[eps]
        assert r["rounds"] == pytest.approx(rounds, abs=2) and r["rounds"] < r["bound"] == pytest.approx(bound, rel=0.01)
        assert r["excess"] == pytest.approx(exc, abs=3e-4) and r["worst"] == pytest.approx(worst, abs=0.004)
        assert r["promise_ok"], "err(g) <= sqrt(m eps / mu_g)"
        assert r["slack"] > -1e-12, "each round lowers the potential by at least mu Delta^2"


def test_a4_on_data(res):
    r = res["a4"]["data"]
    assert r["rounds"] == pytest.approx(36, abs=2) and r["rounds"] < r["bound"] == pytest.approx(1056, abs=2)
    assert r["first_update"][0] == "shaded"
    assert r["held"] == pytest.approx([0.1100, 0.0998], abs=3e-4)
    assert r["excess"] == pytest.approx([0.0159, 0.0057], abs=3e-4)
    assert r["worst"] == pytest.approx([0.379, 0.099], abs=0.01) and r["n_above"][1] == pytest.approx(5, abs=1)
    assert r["shaded"]["exact"] == pytest.approx(0.036, abs=0.004)
    assert r["all"][0] < 1e-3 < r["all"][1] == pytest.approx(0.006, abs=0.002), "the exact property is given up"
    before, exact, own, held = r["mean_err"]
    assert own < exact < held < before, "own data optimistic, held-out estimate biased upwards"
    assert r["test_before"][1] <= 0.001 and r["test_after"][0] < 0.5 * r["test_before"][0]


def test_a5_small_samples(res):
    a = res["a5"]
    e0, s = a["excess0"], a["sizes"]
    d = {n: s[n]["plain"]["excess"] - e0 for n in s}
    assert d["500"] == pytest.approx(0.033, abs=0.002) and s["500"]["plain"]["train"] == pytest.approx(-0.054, abs=0.002)
    assert d["500"] > d["2000"] > 0 > d["8000"] > d["32000"]
    assert s["8000"]["plain"]["train"] < 0
    assert abs(s["500"]["guard"]["excess"] - e0) < 0.002 and s["2000"]["guard"]["excess"] < e0
    assert s["32000"]["guard"] == pytest.approx(s["32000"]["plain"]), "the stopping rule implies |Z| >= 3 here"
    g = a["by_ng"]
    assert g["0-30"]["worse"] == pytest.approx(0.69, abs=0.01 if os.environ.get("UQCOURSE_STRICT") else 0.04) and g["0-30"]["change"] > 0
    worse = [g[k]["worse"] for k in ("0-30", "30-100", "100-300", "300-1000", "1000-30000")]
    assert worse == sorted(worse, reverse=True)
    assert all(v["own"] < 0.04 for v in g.values()), "on its own data every group looks repaired"


def test_a6_decisions(res):
    a = res["a6"]
    f0, lev, dec, full = a["f0"], a["ten levels"], a["four regions"], a["full information"]
    assert f0["refly_all"][0] == pytest.approx(f0["refly_all"][1], abs=0.005), "honest over the survey"
    assert f0["refly_shaded"] == pytest.approx([6.05, 2.83], abs=0.01)
    assert f0["refly_shaded"][0] > a["always"] == 5.0
    assert a["never"] == pytest.approx(4.32, abs=0.01)
    assert lev["refly_shaded"] == pytest.approx([4.79, 4.52], abs=0.03)
    assert dec["refly_shaded"] == pytest.approx([4.62, 4.60], abs=0.03)
    assert abs(lev["refly_shaded"][0] - lev["refly_shaded"][1]) < 0.3
    assert full["refly_all"][0] < dec["refly_all"][0] < lev["refly_all"][0] < f0["refly_all"][0]
    assert dec["worst_gap"] < 0.6 and lev["worst_gap"] < 0.6 and f0["worst_gap"] > 4
    s = a["small"]
    assert s["four regions"][0] < f0["excess"] < s["ten levels"][0]
    assert s["four regions"][1] < f0["refly_all"][0]
