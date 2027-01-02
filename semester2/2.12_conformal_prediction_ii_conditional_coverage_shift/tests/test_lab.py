"""Checkpoints for Lab 2.12. They mark the numbers in results.json."""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_scene(res):
    s = res["scene"]
    assert s["sigma_at"] == pytest.approx([0.412, 0.260, 0.184], abs=0.001)
    assert s["flight 2"]["sd"] > s["flight 1"]["sd"] and s["flight 2"]["mean_e"] < 0.5 < s["flight 1"]["mean_e"]


def test_a1_groups(res):
    a = res["a1"]
    assert a["share"][0] == pytest.approx(0.146, abs=0.003) and 500 * a["share"][0] == pytest.approx(73, abs=1.5)
    assert a["common_all"] == pytest.approx(0.90, abs=0.004)
    assert a["common"][0] == pytest.approx(0.77, abs=0.01) and a["common"][2] == pytest.approx(0.94, abs=0.006)
    for c in a["mondrian"]:
        assert 0.895 < c < 0.915, "each group is covered"
    assert a["q_common"] == pytest.approx(0.37, abs=0.007)
    assert a["q_group"][0] == pytest.approx(0.53, abs=0.012) and a["q_group"][2] == pytest.approx(0.32, abs=0.008)


def test_a1_bins(res):
    b = res["a1"]["bins"]
    assert all(v["coverage"] > 0.895 for v in b.values()), "valid for every number of bins"
    assert b["30"]["infinite"] == pytest.approx(0.13, abs=0.01) and b["100"]["infinite"] == pytest.approx(0.64, abs=0.015)
    assert b["3"]["infinite"] == 0 and b["10"]["infinite"] < 0.01


def test_a2_known_ratio(res):
    a = res["a2"]["n"]
    for n, r in a.items():
        assert r["weighted"] >= 0.90 - 3 * r["se"], "weighted coverage is at least nominal"
        assert r["weighted"] <= 0.90 + r["max_p"] + 3 * r["se"]
        assert r["unweighted"] < 0.82
    assert a["20"]["infinite"] == pytest.approx(0.62, abs=0.015) and a["20"]["weighted"] == pytest.approx(0.966, abs=0.004)
    assert a["1000"]["weighted"] == pytest.approx(0.901, abs=0.004) and a["1000"]["unweighted"] == pytest.approx(0.791, abs=0.004)
    assert a["1000"]["half_width_w"] > 1.25 * a["1000"]["half_width"]


def test_a2_effective_sample_size(res):
    t = res["a2"]["tilt"]
    assert [t[k]["ess_theory"] for k in "01234"] == pytest.approx([1, 0.816, 0.487, 0.248, 0.117], abs=0.001)
    for k, r in t.items():
        assert r["ess_obs"] == pytest.approx(r["ess_theory"], abs=0.006)
        assert r["weighted"] > 0.895
    assert 500 * t["3"]["ess_theory"] == pytest.approx(124, abs=0.5)
    ratio = {k: t[k]["sd"] / t[k]["sd_ess"] for k in "01234"}
    assert ratio["0"] == pytest.approx(1, abs=0.07)
    assert all(1.03 < ratio[k] < 1.2 for k in "234"), "the rule of thumb is somewhat too small"
    assert max(ratio.values()) == pytest.approx(1.15, abs=0.03) and min(ratio[k] for k in "234") == pytest.approx(1.07, abs=0.03)
    assert [t[k]["plain"] for k in "01234"] == sorted((t[k]["plain"] for k in "01234"), reverse=True)


def test_a3_estimated_ratio(res):
    a = res["a3"]
    for k in ("known", "estimated, m = 50", "estimated, m = 200", "estimated, m = 2000"):
        assert a[k]["coverage"] == pytest.approx(0.905, abs=0.008)
    assert a["estimated, m = 2000"]["slope"] == pytest.approx(-6, abs=0.05)
    assert a["estimated, m = 50"]["tv"] > a["estimated, m = 200"]["tv"] > a["estimated, m = 2000"]["tv"]
    bad = a["reflectance, m = 2000"]
    assert bad["coverage"] == pytest.approx(0.79, abs=0.008) and bad["ess"] > 0.99 and bad["tv"] == pytest.approx(0.54, abs=0.01)


def test_a4_concept_shift(res):
    a = res["a4"]
    assert a["0.3"]["bias"] == pytest.approx(0.306, abs=0.001)
    known = [a[k]["known"] for k in ("0.0", "0.1", "0.2", "0.3", "0.5")]
    assert known == sorted(known, reverse=True) and known[0] == pytest.approx(0.905, abs=0.01)
    assert a["0.3"]["known"] == pytest.approx(0.74, abs=0.012) and a["0.3"]["full"] == pytest.approx(0.77, abs=0.015)
    for r in a.values():
        assert r["new"] == pytest.approx(0.90, abs=0.007), "labels from the new flight repair it"
        assert r["known"] >= 0.9 - r["tv"] - 0.005


def test_a5_aci(res):
    a = res["a5"]
    assert a["static"]["coverage"] < 0.4 and a["gamma=0.0"]["coverage"] == pytest.approx(0.887, abs=0.005)
    for g in ("0.005", "0.02", "0.1"):
        r = a[f"gamma={g}"]
        assert r["gap"] <= r["bound"] and -float(g) <= r["level_min"] and r["level_max"] <= 1 + float(g)
        assert r["coverage"] == pytest.approx(0.90, abs=0.004)
    assert a["gamma=0.0"]["worst"] == pytest.approx(0.79, abs=0.011) and a["gamma=0.02"]["worst"] == pytest.approx(0.87, abs=0.011)
    assert a["gamma=0.1"]["worst"] == pytest.approx(0.89, abs=0.011)
    adv = a["adversary"]
    assert adv["gap"] <= adv["bound"] and adv["infinite"] == pytest.approx(0.90, abs=0.005) and adv["coverage_window"] == 0
    s = a["stationary"]
    assert [s[g]["rel_sd_width"] for g in ("0.0", "0.02", "0.1")] == pytest.approx([0.06, 0.12, 0.22], abs=0.01)
    assert s["0.1"]["infinite"] == pytest.approx(0.07, abs=0.01)


def test_b_own_data(res):
    o = res["own"]
    d, p = o["designed"], o["pair"]
    assert 0 < d["ess_known"] <= 1 and 0 < d["ess_est"] <= 1
    for k in ("plain", "known", "estimated", "mondrian"):
        assert 0 <= d[k] <= 1
    if o["standin"]:
        assert d["plain"] == pytest.approx(0.79, abs=0.015)
        assert d["known"] == pytest.approx(0.90, abs=0.02) and d["estimated"] == pytest.approx(0.90, abs=0.02)
        assert d["mondrian"] == pytest.approx(0.88, abs=0.015) and d["ess_known"] == pytest.approx(0.25, abs=0.015)
        assert p["plain"] == pytest.approx(0.90, abs=0.01)
        assert abs(p["plain_wrong_depth"] - p["plain"]) < 0.01 and p["F_change"] == pytest.approx(-1.06, abs=0.03)
        t = o["truth"]
        assert t["flight_demo"]["coverage"] == pytest.approx(0.98, abs=0.01) and abs(t["flight_demo"]["bias"]) < 0.05
        assert t["flight_fov"]["coverage"] == pytest.approx(0.05, abs=0.015) and t["flight_fov"]["bias"] == pytest.approx(-3.98, abs=0.1)
