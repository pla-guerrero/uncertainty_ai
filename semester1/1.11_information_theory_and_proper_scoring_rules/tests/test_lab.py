"""Checkpoints for Lab 1.11. They mark the numbers in results.json."""
from math import e, log, pi, sqrt
from pathlib import Path

import pytest

from uqcourse import metrics
from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_entropy_and_divergence(res):
    a = res["a1"]
    assert a["entropy_fair"] == pytest.approx(log(2)) and a["entropy_sure"] == 0
    assert a["kl_check"] == pytest.approx(0.5108, abs=1e-4)
    assert a["kl_normal_closed"] == pytest.approx(a["kl_normal_numeric"], abs=1e-5)
    assert a["truth_to_over"] == pytest.approx(0.807, abs=1e-3) and a["truth_to_under"] == pytest.approx(0.318, abs=1e-3)
    assert a["over_to_truth"] == pytest.approx(a["truth_to_under"]) and a["under_to_truth"] == pytest.approx(a["truth_to_over"])


def test_a2_scores(res):
    a = res["a2"]
    assert a["log"] == pytest.approx(1.8933, abs=1e-4)
    assert a["crps"] == pytest.approx(float(metrics.crps_gaussian(1.0, 2.0, 2.5)), abs=1e-9)
    assert a["crps_def"] == pytest.approx(a["crps"], abs=2e-4), "the closed form equals the integral of Brier scores"
    assert a["interval_in"] == pytest.approx(7.84, abs=0.001) and a["interval_out"] == pytest.approx(91.04, abs=0.01)
    assert a["pit"] == pytest.approx(0.7734, abs=1e-4) and a["brier"] == pytest.approx(0.04)


def test_a3_propriety(res):
    b = res["a3"]["best_s"]
    assert b["log"] == 1.0 and b["crps"] == 1.0 and b["interval"] == 1.0, "proper scores are best at the honest report"
    assert b["linear"] <= 0.3, "the linear score rewards overconfidence"
    assert b["miss rate"] >= 2.0, "the miss rate rewards underconfidence"
    assert res["a3"]["log_at_1"] == pytest.approx(0.5 * log(2 * pi * e), abs=0.01)
    assert res["a3"]["crps_at_1"] == pytest.approx(1 / sqrt(pi), abs=0.005)


def test_a4_calibration_and_sharpness(res):
    a = res["a4"]
    assert a["ideal"]["ks"] < 0.012 and a["climatology"]["ks"] < 0.012, "both are calibrated"
    assert a["ideal"]["coverage"] == pytest.approx(0.95, abs=0.005) and a["climatology"]["coverage"] == pytest.approx(0.95, abs=0.005)
    assert a["climatology"]["width"] > 2 * a["ideal"]["width"]
    assert a["overconfident"]["coverage"] == pytest.approx(0.76, abs=0.01) and a["overconfident"]["ks"] > 0.1
    assert a["biased"]["ks"] > 0.2
    assert a["ideal"]["crps"] < a["overconfident"]["crps"] < a["biased"]["crps"] < a["climatology"]["crps"]
    assert a["climatology"]["log"] - a["ideal"]["log"] == pytest.approx(0.5 * log(5), abs=0.02), "the gap is the mutual information"
    assert max(a[k]["log"] for k in a) == a["climatology"]["log"]


def test_a5_decomposition(res):
    a = res["a5"]
    for case in a.values():
        assert case["total"] == pytest.approx(case["aleatoric"] + case["epistemic"], abs=1e-12)
        assert case["epistemic"] == pytest.approx(case["kl_form"], abs=1e-12) and case["epistemic"] >= -1e-12
    assert a["members agree, both sure"]["epistemic"] == pytest.approx(0, abs=1e-12)
    assert a["members disagree, each sure"]["epistemic"] == pytest.approx(log(2) - 0.0560, abs=1e-3)
    assert a["members disagree mildly"]["epistemic"] == pytest.approx(0.0462, abs=1e-4)


def test_b_own_fluorescence(res):
    own = res["own"]
    assert own["n_frames"] >= 2
    if "split" in own:
        s = own["split"]
        assert s["coverage_t"] > s["coverage_normal"], "with few frames the normal predictive is too narrow"
        if own["standin"]:
            assert s["coverage_t"] == pytest.approx(0.95, abs=0.02) and s["coverage_normal"] == pytest.approx(0.81, abs=0.03)
            assert s["ks_t"] < s["ks_normal"]
    if own["standin"]:
        t = own["truth"]
        assert t["coverage_normal"] == pytest.approx(0.893, abs=0.02) and t["coverage_t"] == pytest.approx(0.95, abs=0.02)
        assert t["log_t"] < t["log_normal"]
