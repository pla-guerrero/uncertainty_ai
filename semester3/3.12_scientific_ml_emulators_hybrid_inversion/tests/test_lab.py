"""Checkpoints for Lab 3.12. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SEEDS = ("1", "2", "3")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_given(res):
    g = res["given"]
    assert g["table_error"] < 1e-7
    assert g["y_ref"][4] == pytest.approx(58.67, abs=0.05) and g["sd_e"][4] == pytest.approx(0.0313, abs=0.0001)


def test_a1_emulator_validation(res):
    a = res["a1"]
    rmse_in = {n: [r["rmse"][4] for r in a[n]] for n in ("20", "30", "60")}
    assert min(rmse_in["20"]) > max(rmse_in["30"]) > min(rmse_in["30"]) > max(rmse_in["60"])
    assert min(rmse_in["30"]) == pytest.approx(0.034, abs=0.002) and max(rmse_in["30"]) == pytest.approx(0.046, abs=0.002)
    assert all(r["chi2"] > 9 for r in a["20"]), "sparse designs: the stated covariance is too optimistic"
    for n in ("30", "60"):
        assert all(r["chi2"] == pytest.approx(8, abs=0.7) for r in a[n])
    t = a["truncated"]
    assert t["chi2"] == pytest.approx(21, abs=1.5) and t["unexplained"] == pytest.approx(2e-6, abs=0.3e-6)


def test_a2_linear_optimal_estimation(res):
    a = res["a2"]
    assert a["naive_stated"] < a["opt_stated"] < a["naive_true"]
    assert a["opt_true"] == pytest.approx(a["opt_stated"], rel=1e-9) and a["opt_mc"] == pytest.approx(a["opt_stated"], rel=0.01)
    assert a["diag_true"] >= a["opt_true"]
    g, gn = np.array(a["g_opt"]), np.array(a["g_naive"])
    assert a["naive_true"] ** 2 > a["naive_stated"] ** 2 and not np.allclose(g, gn, atol=0.01), "S_em re-weights the channels"
    assert a["noise_part"] > np.sqrt(np.sum((gn * np.array(res["given"]["sd_e"])) ** 2)), "the optimal gain passes more noise"


def test_a3_coverage_with_and_without(res):
    a, s = res["a3"], res["a3"]["summary"]
    assert a["true"]["cover"] == pytest.approx(0.95, abs=0.025) and a["true"]["rmse"] == pytest.approx(0.035, abs=0.002)
    table = {"20": ((0.179, 0.38), (0.179, 0.84), (0.081, 0.89)), "30": ((0.062, 0.74), (0.062, 0.94), (0.053, 0.93)),
             "60": ((0.035, 0.94), (0.035, 0.95), (0.035, 0.95))}
    for n, rows in table.items():
        for k, (rmse, cov) in zip(("naive", "report", "full"), rows):
            assert s[n][k]["rmse"] == pytest.approx(rmse, abs=0.004 if n == "20" else 0.002)
            assert s[n][k]["cover"] == pytest.approx(cov, abs=0.02)
    for n in ("20", "30"):
        for d in SEEDS:
            r = a[f"{n}_{d}"]
            assert r["full"]["rmse"] < r["naive"]["rmse"] and r["full"]["cover"] > r["naive"]["cover"]
    gain = lambda n, k: s[n]["naive"]["rmse"] - s[n][k]["rmse"]
    assert gain("20", "diagonal") < 0.5 * gain("20", "full"), "the diagonal alone loses most of the gain"


def test_a4_log_determinant(res):
    a = res["a4"]
    for mc, se, exact in zip(a["grad_mc"], a["grad_se"], a["minus_trace"]):
        assert abs(mc - exact) < 4 * se and abs(mc) > 20 * se, "the misfit gradient does not vanish at the truth"
    for n, ratio in (("20", 0.094), ("30", 0.035)):
        assert a[n]["corr"] > 0.99 and a[n]["slope"] == pytest.approx(1, abs=0.06)
        assert a[n]["ratio_to_sd"] == pytest.approx(ratio, abs=0.01)
    t = a["toy"]
    assert t["predicted"] == pytest.approx(1 / 9) and t["shift_misfit"] == pytest.approx(0.13, abs=0.01) and abs(t["shift_full"]) < 0.015
    assert t["shift_misfit"] > t["sd"] and t["cover_misfit"] == pytest.approx(0.80, abs=0.02) and t["cover_full"] == pytest.approx(0.95, abs=0.015)
    assert a["start"]["lost"] == pytest.approx(0.71, abs=0.05) and a["start"]["lost_worse"] == 1.0 and a["start"]["lost_outside"] == 1.0


def test_a5_plot_mean(res):
    a = res["a5"]
    assert a["u_independent"] == pytest.approx(a["u_pixel"] / 8, rel=0.01)
    assert a["rms_error"] == pytest.approx(0.023, abs=0.002) and a["rms_error"] > 3.5 * a["u_independent"]
    assert a["cover_independent"] == pytest.approx(0.42, abs=0.06) and a["cover_full"] > 0.88
    assert a["u_full"] == pytest.approx(0.025, abs=0.002) and a["u_emulator"] > 4 * a["u_noise"]
    g = a["groups"]
    assert g["a plot"]["actual"] == pytest.approx(g["same state"]["actual"], rel=0.05)
    assert g["prior states, all sun angles"]["actual"] < 0.3 * g["a plot"]["actual"]


def test_a6_physics_residual(res):
    a = res["a6"]
    for k in ("base", "loose", "sparse"):
        assert a[k]["inside_bound"]
    assert not a["wrong"]["inside_bound"]
    assert a["sparse"]["res_coll"] < 1e-6 and a["sparse"]["res_max"] == pytest.approx(1.2, abs=0.1) and a["sparse"]["err_max"] == pytest.approx(0.14, abs=0.01)
    assert a["wrong"]["res_max"] == pytest.approx(a["base"]["res_max"], rel=0.05), "the residual does not show the wrong equation"
    assert a["wrong"]["err_end"] == pytest.approx(0.048, abs=0.001) and a["wrong"]["sd_end"] == pytest.approx(0.002, abs=0.0003) and a["wrong"]["cover"] < 0.1
    assert a["loose"]["sd_end"] > 10 * a["base"]["sd_end"] and a["loose"]["err_end"] < 2 * a["base"]["err_end"], "width from the assumed sigma_f"


def test_b1_library_and_guard(res):
    b = res["b1"]
    assert b["mean_diff"] < 1e-6 and b["sd_ratio"] == pytest.approx(1, abs=1e-4) and b["lml_mine"] == pytest.approx(b["lml_sk"], abs=1e-3)
    assert b["lml_free"] >= b["lml_sk"] - 1e-3
    assert b["rmse_nn_in"] / b["rmse_gp_in"] == pytest.approx(16, abs=3) and b["sdz_nn_in"] == pytest.approx(0.85, abs=0.1)
    o = b["outside"]
    assert o["55"]["box"] == o["55"]["var"] == 1.0
    assert o["65"]["box"] == o["70"]["box"] == 0.0 and o["65"]["var"] == pytest.approx(0.05, abs=0.02) and o["70"]["var"] == 0.0
    assert o["70"]["err_F"] / o["70"]["u_F"] == pytest.approx(1.8, abs=0.2) and o["70"]["sdz"] == pytest.approx(2, abs=0.2)
    assert o["65"]["nn_in"] / o["65"]["nn_sd"] == pytest.approx(1.4, abs=0.15) and o["70"]["nn_in"] / o["70"]["nn_sd"] == pytest.approx(2.0, abs=0.2)


def test_b3_structured_design(res):
    s, b = res["b3"]["structured"], res["b3"]["black_box"]
    assert (min(b), max(b)) == pytest.approx((0.044, 0.058), abs=0.001)
    assert (min(s), max(s)) == pytest.approx((0.003, 0.006), abs=0.0006)
    assert all(x < y / 5 for x, y in zip(s, b))


def test_c1_missing_effect(res):
    c = res["c1"]
    assert c["30"]["true_code"]["bias"] == pytest.approx(-0.19, abs=0.01) and c["30"]["true_code"]["cover"] == pytest.approx(0.01, abs=0.01)
    assert c["linear_bias"] == pytest.approx(c["30"]["true_code"]["bias"], abs=0.01)
    for h in ("0", "10"):
        assert c[h]["flag_true"] < 0.13
    assert c["10"]["flag_true"] == pytest.approx(0.10, abs=0.015)
    assert abs(c["10"]["true_code"]["bias"]) / c["10"]["true_code"]["sd"] == pytest.approx(1.8, abs=0.06)
    flags = [c["30"][k] for k in ("flag_true", "flag_em", "flag_em20")]
    assert flags == pytest.approx([0.52, 0.44, 0.15], abs=0.02) and flags == sorted(flags, reverse=True)
    lin = [c["linear"][k]["power"] for k in ("simulator code", "30-run emulator", "20-run emulator")]
    assert lin == pytest.approx([0.51, 0.48, 0.11], abs=0.01)
    for k in c["linear"].values():
        assert k["power"] == pytest.approx(stats.ncx2.sf(stats.chi2.ppf(0.95, 8), 8, k["nc"]), abs=1e-9)


def test_c2_networks(res):
    c = res["c2"]
    p, r, i = c["plain"], c["randomised"], c["informed"]
    assert p["0"]["cover"] == pytest.approx(0.94, abs=0.03) and p["30"]["cover"] == pytest.approx(0.10, abs=0.05)
    assert p["0"]["sd"] == pytest.approx(0.039, abs=0.002) and p["30"]["sd"] == pytest.approx(p["0"]["sd"], rel=0.05)
    assert p["80"]["bias"] == pytest.approx(-0.43, abs=0.03) and p["80"]["sd"] == pytest.approx(0.041, abs=0.002)
    assert r["30"]["sd"] == pytest.approx(0.066, abs=0.003) and np.mean([r[h]["cover"] for h in ("0", "10", "30", "50")]) == pytest.approx(0.94, abs=0.025)
    assert r["0"]["bias"] == pytest.approx(0.040, abs=0.01) and r["50"]["bias"] == pytest.approx(-0.020, abs=0.01)
    assert r["80"]["bias"] == pytest.approx(-0.055, abs=0.01) and r["80"]["cover"] == pytest.approx(0.88, abs=0.03)
    assert i["30"]["sd"] == pytest.approx(0.040, abs=0.002) and i["30"]["rmse"] == pytest.approx(0.041, abs=0.003) and i["80"]["cover"] == pytest.approx(0.93, abs=0.03)
