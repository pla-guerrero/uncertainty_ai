"""Checkpoints for Lab 4.11. They mark the numbers in results.json.

The tests without `strict` hold for any reasonably trained verifier. The strict ones compare the digits quoted in the
prose with the reference run and need UQCOURSE_STRICT=1."""
import os
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check of quoted digits")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_verifier(res):
    a, i = res["a1"]["agronomy"], res["a1"]["instruments"]
    assert a["auc_archive"] > 0.93 and a["auc_archive"] > i["auc_archive"] > 0.7
    for t in (a, i):
        assert t["auc_truth"] < t["auc_archive"] - 0.03


def test_a2_guarantee_and_beta_law(res):
    a = res["a2"]
    assert a["k"] == 451 and a["beta_mean"] == pytest.approx(451 / 501)
    assert a["cov_mean"] == pytest.approx(a["beta_mean"], abs=0.002)
    assert a["cov_sd"] == pytest.approx(a["beta_sd"], abs=0.0015)
    assert 0.38 < a["below"] < 0.60


def test_a2_usefulness(res):
    a = res["a2"]
    good, noise = a["conformal, alpha = 0.10"], a["noise as verifier, 0.10"]
    assert good["error"] == pytest.approx(0.10, abs=0.006) and noise["error"] == pytest.approx(0.10, abs=0.01)
    assert good["kept_true"] > 0.6 > 0.25 > noise["kept_true"]
    assert noise["empty"] > 0.3 and noise["error_nonempty"] > 0.14
    assert noise["error_nonempty"] == pytest.approx(noise["error"] / (1 - noise["empty"]), abs=1e-9)
    c = a["crc"]
    assert c["emitted"] <= 0.0215 and c["kept"] > c["emitted"] and c["fdp_nonmonotone"] > 0.05


def test_a3_shift(res):
    a = res["a3"]
    assert a["no shift"] == pytest.approx(0.0998, abs=0.004)
    assert a["mix, as calibrated"] > 0.14 and a["update"] > 0.14
    assert a["mix, weighted"] == pytest.approx(0.096, abs=0.008) and a["mix, per topic"] == pytest.approx(0.096, abs=0.008)
    assert a["n_eff"] == pytest.approx(195, abs=4)
    assert a["topic_plain"][0] < 0.09 < 0.15 < a["topic_plain"][1] and max(a["topic_own"]) < 0.105
    assert a["update"] <= 0.10 + a["update_tv"]


def test_a4_annotators(res):
    a = res["a4"]
    for n in ("careful", "tired", "archive first"):
        assert a[n]["by_annotation"] == pytest.approx(0.0998, abs=0.004)
    assert a["careful"]["by_truth"] == pytest.approx(a["careful"]["by_annotation"])
    assert 0.115 < a["tired"]["by_truth"] <= a["bound"] + 0.003 and a["bound"] == pytest.approx(1 / 7)
    assert a["archive first"]["by_truth"] > 0.12 and a["archive first"]["miss"] < a["tired"]["miss"]
    assert a["archive first"]["miss_sure"] > 0.6 and a["tired"]["miss_sure"] == pytest.approx(0.3, abs=0.05)


def test_b1_selective(res):
    b = res["b1"]
    assert b["joint"]["joint_error"] == pytest.approx(0.10, abs=0.02)
    assert b["joint"]["selective_error"] > 0.15 > b["sel_err_mean"]
    assert b["violations"] <= 0.10 + 0.03
    assert b["mapie"] is None or b["mapie"] >= b["selective"]["lam"] - 1e-9


def test_b2_compounding(res):
    b = res["b2"]
    assert b["prod_hazard"] == pytest.approx(b["success"], abs=1e-9)
    assert b["success"] == pytest.approx(0.651, abs=0.005) and b["bench"] == pytest.approx(0.555, abs=0.01)
    assert b["prod_marginal"] == pytest.approx(0.276, abs=0.01)
    assert b["frechet"][0] == 0 and b["frechet"][1] == pytest.approx(0.863, abs=0.004)
    assert b["h_first"] == pytest.approx(0.048, abs=0.002) and b["h_last"] == pytest.approx(0.028, abs=0.0015)
    assert b["p_last"] == pytest.approx(0.137, abs=0.003)
    assert b["neg"] == pytest.approx(0.40, abs=0.004) and b["neg_indep"] == pytest.approx(0.540, abs=5e-4)


def test_b3_trajectories(res):
    b = res["b3"]
    assert b["trajectories, n=100"]["harm"] == pytest.approx(0.099, abs=0.008)
    assert b["trajectories, n=500"]["harm"] == pytest.approx(0.0998, abs=0.005)
    assert b["steps, n=100"]["completed"] == 0
    assert b["steps, n=500"]["harm"] < 0.05 and b["steps, n=500"]["completed"] == pytest.approx(0.29, abs=0.03)
    assert b["trajectories, n=500"]["completed"] == pytest.approx(0.61, abs=0.02)
    assert b["no monitor"]["harm"] == pytest.approx(0.345, abs=0.01)
    assert b["retry"]["stop"] == pytest.approx(0.10, abs=0.01) and b["retry"]["retry"] == pytest.approx(0.155, abs=0.012)


def test_b4_repeated_checks(res):
    p, e = res["b4"]["peeking"], res["b4"]["e-process"]
    assert p["false, independent checks"]["accepted"] == pytest.approx(0.175, abs=0.012)
    assert e["false, independent checks"]["accepted"] == pytest.approx(0.032, abs=0.006)
    assert e["false, claim-specific bias"]["accepted"] == pytest.approx(0.263, abs=0.015)
    assert p["false, claim-specific bias"]["accepted"] == pytest.approx(0.352, abs=0.015)
    assert min(p["true"]["accepted"], e["true"]["accepted"]) > 0.995


@strict
def test_quoted_digits(res):
    a = res["a2"]
    r = lambda x, y, d: assert_close(x, y, d)
    def assert_close(x, y, d):
        assert abs(x - y) <= 0.5001 * 10 ** (-d), (x, y)
    good, noise = a["conformal, alpha = 0.10"], a["noise as verifier, 0.10"]
    r(1 - a["unfiltered"], 0.47, 2); r(good["kept_true"], 0.83, 2); r(good["empty"], 0.01, 2)
    r(noise["kept_true"], 0.14, 2); r(noise["empty"], 0.45, 2); r(noise["error_nonempty"], 0.18, 2); r(noise["error"], 0.10, 2)
    r(a["crc"]["kept"], 0.030, 3)
    s = res["a3"]
    r(s["topic_plain"][0], 0.06, 2); r(s["topic_plain"][1], 0.24, 2); r(s["mix, as calibrated"], 0.19, 2)
    r(s["mix, weighted"], 0.095, 3); r(s["update"], 0.18, 2); r(s["n_eff"], 196, 0)
    n = res["a4"]
    r(n["tired"]["by_truth"], 0.135, 3); r(n["archive first"]["by_truth"], 0.149, 3); r(n["archive first"]["miss"], 0.13, 2)
    r(n["archive first"]["miss_sure"], 0.92, 2); r(n["archive first"]["miss_kept"], 0.36, 2); r(n["tired"]["miss"], 0.30, 2)
    b = res["b1"]
    r(b["base_wrong"], 0.47, 2); r(b["joint"]["given"], 0.40, 2); r(b["joint"]["selective_error"], 0.24, 2)
    r(b["given_mean"], 0.3, 1); r(b["sel_err_mean"], 0.11, 2)
    t = res["b3"]
    r(t["trajectories, n=500"]["completed"], 0.61, 2); r(t["steps, n=500"]["completed"], 0.29, 2)
    r(t["retry"]["retry"], 0.15, 2); r(res["b2"]["bench"], 0.56, 2); r(res["b2"]["prod_marginal"], 0.28, 2); r(res["b2"]["success"], 0.65, 2)
    c = res["b4"]
    r(c["peeking"]["false, independent checks"]["accepted"], 0.18, 2); r(c["e-process"]["false, independent checks"]["accepted"], 0.03, 2)
    r(c["e-process"]["false, claim-specific bias"]["accepted"], 0.26, 2)
