"""Checkpoints for Lab 3.14. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
TASKS = ("smooth", "noisy", "step")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_urn_is_the_bayesian_bootstrap(res):
    a = res["a1"]
    assert a["sd_urn"] == pytest.approx(a["sd_N"], rel=0.05)
    assert a["sd_bb"] == pytest.approx(a["sd_limit"], rel=0.025)
    assert a["sd_boot"] == pytest.approx(a["sd_boot_exact"], rel=0.025)
    assert a["sd_limit"] / a["sd_boot_exact"] == pytest.approx(sqrt(25 / 26))
    assert a["ks_means"] < 0.035 and a["ks_weight"] < 0.035
    assert a["mean_urn"] == pytest.approx(a["ybar"], abs=0.007)
    for N, r in a["sd_after"].items():
        assert r == pytest.approx(sqrt((int(N) - 25) / int(N)), abs=0.035)
    assert not a["new_values"], "only observed values can occur"


def test_a2_conjugate(res):
    a = res["a2"]
    assert a["mean"] == pytest.approx(a["m_n"], abs=0.006)
    assert a["sd"] == pytest.approx(a["sd_exact"], rel=0.025) and a["ks"] < 0.02
    assert a["s_n"] == pytest.approx(0.1774, abs=0.0001)
    assert a["plugin_sd"] == pytest.approx(a["plugin_exact"], rel=0.025)
    assert 0.95 < a["plugin_exact"] / a["flat_sd"] < 1 and abs(a["plugin_shift"]) < 0.007


def test_a3_drift(res):
    a = res["a3"]
    for name, tol in (("0.8", 0.03), ("1.0", 0.03), ("1.2", 0.06), ("martingale", 0.03)):
        for N in ("100", "2000"):
            assert a[name]["sim"][N] == pytest.approx(a[name]["exact"][N], rel=tol)
    assert a["0.8"]["exact"]["2000"] == pytest.approx(0.141, abs=0.001) and a["1.2"]["exact"]["2000"] > 8
    assert a["martingale"]["exact"]["2000"] == pytest.approx(1.0)


def test_b1_exact_predictive(res):
    assert res["b1"]["z_sd"] == pytest.approx(1.0, abs=0.03) and res["b1"]["cover90"] == pytest.approx(0.90, abs=0.015)


def test_b2_training_approaches_the_predictive(res):
    c = res["b2"]["curve"]
    for k in ("5", "20", "40"):
        seq = [c[s][k] for s in ("50", "150", "500", "1500")]
        assert all(x > y > 0 for x, y in zip(seq, seq[1:]))
        assert seq[-1] < 0.07
    assert res["b2"]["datasets"] == 48_000 and res["b2"]["n_parameters"] == 104_578


def test_b2_excess_loss_is_the_kl(res):
    for k, c in res["b2"]["check"].items():
        assert abs(c["loss_gap"] - c["kl"]) < 3.5 * c["se"]
        assert c["rms_mean"] < 0.3 and c["sd_ratio"] == pytest.approx(1.0, abs=0.15)
        assert c["cover90"] == pytest.approx(0.90, abs=0.04)
    c20 = res["b2"]["check"]["20"]
    assert c20["kl"] == pytest.approx(0.018, abs=0.012), "quoted in the notes"
    assert c20["rms_mean"] == pytest.approx(0.18, abs=0.06)
    assert c20["cover90"] == pytest.approx(0.908, abs=0.02)


def test_b2_broad(res):
    b = res["b2"]["broad"]
    assert 0 < b["loss_gap"] < 0.2 and abs(b["family_gap"]) < 0.01, "the Gaussian output is a small part of the gap"
    assert b["loss_gap"] > res["b2"]["check"]["40"]["loss_gap"]
    assert b["cover90"] == pytest.approx(0.91, abs=0.04)


def test_b3_coherence(res):
    e, p, r = res["b3"]["exact"], res["b3"]["pfn"], res["b3"]["resampling"]
    assert e["rms_mean"] < 1e-3 and e["var_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert 0.005 < p["rms_mean"] < 0.08 and p["rms_mean"] < res["b2"]["check"]["20"]["rms_mean"]
    assert p["var_ratio"] == pytest.approx(1.0, abs=0.04)
    assert r["ratio_median"] == pytest.approx(1.09, abs=0.15) and r["rank_corr"] > 0.8
    assert r["drift_rms"] == pytest.approx(0.46, abs=0.2) and r["drift_rms"] > 1.5 * r["drift_noise"]


def test_c1_table_of_the_notes(res):
    table = dict(
        pfn=[(0.905, 0.60), (0.510, 4.09), (0.862, 0.89)], exact=[(0.877, 0.60), (0.462, 4.45), (0.829, 0.92)],
        broad=[(0.929, 0.65), (0.888, 2.40), (0.948, 0.95)], gp=[(0.882, 0.58), (0.860, 2.40), (0.879, 0.91)],
        cp_gp=[(0.901, 0.68), (0.886, 2.62), (0.898, 1.07)], cp_pfn=[(0.899, 0.69), (0.896, 2.59), (0.906, 1.02)])
    for m, rows in table.items():
        for task, (cov, score) in zip(TASKS, rows):
            r = res["c1"][task][m]
            assert r["cov"] == pytest.approx(cov, abs=0.04 if m in ("pfn", "broad") else 0.02)
            assert r["iscore"] == pytest.approx(score, rel=0.12)


def test_c1_readings(res):
    c = res["c1"]
    assert c["noisy"]["pfn"]["cov"] < 0.65 and c["noisy"]["exact"]["cov"] < 0.55, "the prior fails, not the network"
    assert c["noisy"]["broad"]["cov"] > 0.84
    for task in TASKS:
        for m in ("cp_gp", "cp_pfn"):
            assert abs(c[task][m]["cov"] - 19 / 21) < 0.02 + 1.5 * c[task][m]["cov_se"]
    ratio = c["smooth"]["broad"]["iscore"] / c["smooth"]["pfn"]["iscore"]
    assert 1.0 < ratio < 1.25
    assert 1.05 < c["smooth"]["broad"]["width"] / c["smooth"]["pfn"]["width"] < 1.4
    assert c["smooth"]["cp_gp"]["iscore"] > c["smooth"]["gp"]["iscore"], "half of the plots were spent on calibration"
    assert c["smooth"]["noise_standardised"] == pytest.approx(0.31, abs=0.02)
    assert c["noisy"]["noise_standardised"] == pytest.approx(0.81, abs=0.03)


def test_c2_sweep(res):
    n, e, b = (res["c2"][k] for k in ("narrow", "exact", "broad"))
    assert all(x > y for x, y in zip(n, n[1:])) and e[2] == pytest.approx(0.90, abs=0.02)
    assert n[5] < 0.5 and n[0] > 0.97
    assert all(abs(c - 0.90) < 0.10 for c in b[:6]), "inside the range of the broad prior"
    assert b[6] < 0.84, "outside it"
