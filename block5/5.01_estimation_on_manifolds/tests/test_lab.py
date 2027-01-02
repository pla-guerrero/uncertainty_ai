"""Checkpoints for Lab 5.1. They mark the numbers in results.json."""
from math import radians, sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_lie_functions(res):
    a = res["a1"]
    assert a["exp_vs_expm"] < 1e-12, "closed form against the matrix exponential"
    assert a["roundtrip"] < 1e-10 and a["adjoint"] < 1e-12 and a["small_angle"] < 1e-15
    assert a["jr"] < 1e-5, "Log(Exp(w)^-1 Exp(w + eps)) = Jr(w) eps"


def test_a2_compounding(res):
    a = res["a2"]
    assert a["1"]["first"] < 0.03 and a["3"]["first"] == pytest.approx(0.07, abs=0.02)
    assert a["10"]["first"] == pytest.approx(0.90, abs=0.01)
    for deg in ("1", "3", "10", "15"):
        assert a[deg]["fourth"] < 0.03
        assert a[deg]["naive"] > 0.8, "the lever arm is a first-order effect"
        s = radians(float(deg))
        assert a[deg]["along_first"] == pytest.approx(sqrt(2) * 0.05, rel=1e-9)
        assert a[deg]["across_first"] == pytest.approx(sqrt(2 * 0.05**2 + (10 * s) ** 2), rel=1e-9)
        assert a[deg]["across_mc"] == pytest.approx(a[deg]["across_first"], rel=0.02)
        assert a[deg]["along_mc"] == pytest.approx(sqrt(0.005 + (10 * s**2) ** 2 / 2), rel=0.02), "bracket along the baseline"


def test_chain(res):
    lo, hi = res["chain"]["0.01"], res["chain"]["0.03"]
    assert lo["q_twist"] == pytest.approx(6.6, abs=0.3) and lo["q_coord"] == pytest.approx(10.0, abs=0.6)
    assert lo["cover_twist"] == pytest.approx(0.914, abs=0.01) and lo["cover_coord"] == pytest.approx(0.797, abs=0.015)
    assert hi["cover_twist"] == pytest.approx(0.487, abs=0.02) and hi["cover_coord"] == pytest.approx(0.217, abs=0.02)
    assert hi["q_coord"] > 4 * hi["q_twist"] > 20
    for c, s in ((lo, 0.01), (hi, 0.03)):
        assert c["mean_x"] == pytest.approx(sum(np.exp(-k * (s**2 + 0.003**2) / 2) for k in range(100)), abs=0.06)
        assert c["sd"][0] == pytest.approx(0.20, abs=0.001) and c["sd"][5] == pytest.approx(10 * s)
    assert hi["sd"][1] == pytest.approx(17.19, abs=0.01)
    assert 100 - hi["mean_x"] == pytest.approx(2.2, abs=0.1)


def test_a3_consistent_filter(res):
    e = res["eskf"]
    assert e["nees_band"] == pytest.approx([13.95, 16.09], abs=0.01)
    assert e["nis_band"] == pytest.approx([2.972, 3.028], abs=0.001) and e["n_fix"] == 300
    g = e["as stated"]
    assert 13.0 < g["nees_final"] < 17.0 and g["nis"] == pytest.approx(3.0, abs=0.06)
    assert e["inside"] > 0.75 and abs(g["lag1"]) < 0.03
    for key in ("east", "tilt", "yaw"):
        assert g["sd_" + key] == pytest.approx(g["rms_" + key], rel=0.15)


def test_a3_wrong_noise(res):
    e = res["eskf"]
    half, double, imu, mem, tuned = (e[k] for k in ("GNSS sd told 1/2", "GNSS sd told x 2", "IMU noise told 1/5", "GNSS error with memory", "memory, tuned on NIS"))
    assert half["nis"] == pytest.approx(10.8, abs=0.3) and half["nees_pos"] > 8
    assert double["nis"] == pytest.approx(0.92, abs=0.04) and double["sd_east"] > 1.4 * double["rms_east"] and double["nees_pos"] < 2
    assert double["lag1"] == pytest.approx(0.16, abs=0.03)
    assert double["sd_east"] == pytest.approx(0.023, abs=0.001) and double["rms_east"] == pytest.approx(0.014, abs=0.0015)
    assert imu["nees_final"] == pytest.approx(145, abs=20) and imu["nees_att"] / 3 > 1.5 * imu["nees_pos"] / 3
    assert mem["nis"] == pytest.approx(0.59, abs=0.04), "a slow error makes NIS small"
    assert mem["nees_pos"] == pytest.approx(9.3, abs=2) and mem["lag1"] == pytest.approx(0.43, abs=0.04)
    assert mem["rms_east"] == pytest.approx(0.021, abs=0.004) and mem["sd_east"] == pytest.approx(0.013, abs=0.001)
    assert tuned["nis"] == pytest.approx(3.0, abs=0.2) and abs(tuned["lag1"]) < 0.06, "the innovations look fine"
    assert tuned["nees_pos"] == pytest.approx(50, abs=12) and tuned["rms_east"] / tuned["sd_east"] == pytest.approx(4.0, abs=0.7)


def test_a4_ground(res):
    g = res["ground"]
    for b in g.values():
        assert b["actual"] == pytest.approx(b["stated"], rel=0.2) and b["cover95"] > 0.87
        assert b["from_attitude"] > 3 * b["from_position"]
    assert g["as stated|51|centre"]["stated"] == pytest.approx(0.082, abs=0.002)
    assert g["fixed heading|51|centre"]["stated"] == pytest.approx(0.221, abs=0.003)
    assert g["fixed heading|51|centre"]["stated"] > 30 * 0.05 / 9.81 * sqrt(2), "limit u(b_a)/g for both axes"
    assert g["as stated|12|centre"]["stated"] == pytest.approx(g["fixed heading|12|centre"]["stated"], abs=0.01), "same before the first turn"


def test_a4_unscented(res):
    u = res["ut"]
    assert u["5.0"]["mean_ut"] == pytest.approx(17.500, abs=0.001) and u["5.0"]["mean_lin"] == pytest.approx(17.3205, abs=1e-4)
    for row in u.values():
        assert row["mean_ut"] == pytest.approx(row["mean_mc"], abs=0.015) and row["sd_ut"] == pytest.approx(row["sd_mc"], rel=0.005)


def test_a5_two_modes(res):
    p = res["pf"]
    for k in ("pass", "end"):
        assert p[k]["pf_cover"] == pytest.approx(0.95, abs=0.045)
        assert p[k]["ekf_cover"] < 0.65
        assert p[k]["ekf_wrong_side"] == pytest.approx(0.40, abs=0.08)
        assert p[k]["ekf_median_sd"] < 0.5
    assert p["pass"]["pf_width"] > 5 * p["end"]["pf_width"]
    assert p["p_north"] == pytest.approx(p["p_ref"], abs=0.05)
    n = p["by_N"]
    assert n["50"]["lost"] == pytest.approx(0.70, abs=0.12) and n["2000"]["lost"] < 0.08
    assert n["50"]["scatter"] > n["200"]["scatter"] > n["2000"]["scatter"] > n["20000"]["scatter"]
