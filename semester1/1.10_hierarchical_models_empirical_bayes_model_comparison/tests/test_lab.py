"""Checkpoints for Lab 1.10. They mark the numbers in results.json."""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_three_estimators(res):
    a = res["a1"]
    assert a["none"] == pytest.approx(np.sqrt(np.mean(S_J**2)), rel=0.02)
    assert a["partial"] < a["complete"] < a["none"]
    assert a["partial"] == pytest.approx(0.122, abs=0.004)
    assert a["shrinkage"] == pytest.approx(S_J**2 / (S_J**2 + 0.15**2))


def test_a2_hyperparameters(res):
    a = res["a2"]
    assert 0.2 < a["frac_zero"] < 0.4, "with eight sessions tau-hat is often exactly zero"
    assert res["a1"]["partial"] < a["rmse_eb"] < res["a1"]["complete"], "plug-in shrinkage costs little for the session means"
    assert a["tau_95"] > a["tau_median"] > 0
    assert a["pred_sd_full"] > a["pred_sd_eb"]
    if a["tau_eb_first"] == 0:
        assert a["pred_sd_eb"] == pytest.approx(np.sum(1 / S_J**2) ** -0.5, rel=1e-6)
        assert a["pred_sd_full"] > 1.5 * a["pred_sd_eb"], "the plug-in predictive ignores what is not known about tau"


def test_a3_james_stein(res):
    a = res["a3"]
    for norm in ("0.0", "2.0", "5.0", "20.0"):
        assert a[norm]["mle"] == pytest.approx(10, abs=0.1)
        assert a[norm]["js"] == pytest.approx(a[norm]["formula"], abs=0.06)
        assert a[norm]["js_plus"] <= a[norm]["js"] + 0.02 < 10
    assert a["0.0"]["js"] == pytest.approx(2.0, abs=0.06)
    assert a["20.0"]["js"] > 9.7


def test_a4_evidence_and_stacking(res):
    a = res["a4"]
    assert np.argmax(a["log_evidence"]) == 1 and max(a["w_bma"]) > 0.999, "evidence weights collapse onto one model"
    w = np.array(a["w_stack"])
    assert w.sum() == pytest.approx(1.0, abs=1e-6) and w[0] < 0.02
    assert 0.5 < w[1] < 0.85 and 0.15 < w[2] < 0.5, "stacking keeps the two complementary models"
    assert a["test_stack"] > max(a["test_single"]) + 0.05
    assert a["test_bma"] == pytest.approx(a["test_single"][1], abs=1e-3)


def test_b_pixels(res):
    own = res["own"]
    for cam, c in own["cameras"].items():
        for label in ("all", "three"):
            assert 0 <= c[label]["B_median"] <= 1 and c[label]["sd_pooled"] <= c[label]["sd_raw"] + 1e-12
        assert c["three"]["s_median"] > c["all"]["s_median"]
        if own["standin"]:
            assert c["all"]["tau"] == pytest.approx(0.0099, abs=0.0006) and c["three"]["tau"] == pytest.approx(0.0099, abs=0.0008)
            assert c["all"]["B_median"] < 0.03 and 0.2 < c["three"]["B_median"] < 0.45
