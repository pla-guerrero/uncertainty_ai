"""Checkpoints for Lab 3.7. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
KINDS = ("covariate", "nuisance", "label", "concept")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_chow(res):
    a = res["a1"]
    assert a["true"]["error"] == pytest.approx(0.0179, abs=0.0006) and a["true"]["reject"] == pytest.approx(0.5214, abs=0.002)
    assert a["true"]["cost"] == pytest.approx(0.0701, abs=0.0007) and a["over"]["cost"] == pytest.approx(0.0872, abs=0.0008)
    assert a["true"]["cost"] < a["over"]["cost"] < a["no_reject"]
    assert 1 - a["over"]["reject"] == pytest.approx(0.73, abs=0.006) and 1 - a["true"]["reject"] == pytest.approx(0.48, abs=0.006)
    assert a["best_threshold"] == pytest.approx(0.10, abs=0.016), "the cheapest threshold is the price of abstaining"


def test_a2_risk_coverage(res):
    a = res["a2"]
    assert a["realised loss"]["aurc"] < a["conditional risk"]["aurc"] < a["random"]["aurc"] < a["noise variance"]["aurc"]
    assert a["noise variance"]["r20"] == pytest.approx(0.270, abs=0.006) and a["random"]["r20"] == pytest.approx(0.153, abs=0.006)
    assert a["conditional risk"]["cost"] == pytest.approx(0.0806, abs=0.001) and a["noise variance"]["cost"] == pytest.approx(0.1167, abs=0.0015)
    assert a["conditional risk"]["accepted"] == pytest.approx(0.3, abs=0.005) and a["full_risk"] == pytest.approx(0.1533, abs=0.002)


def test_a3_label_tilt(res):
    a = res["a3"]
    assert abs(a["z_mean_tilted"]) < 0.02 and a["z_sd_tilted"] == pytest.approx(1, abs=0.015), "the tilt moves the mean by lambda sigma^2 and keeps the variance"
    assert a["z_mean_old"] == pytest.approx(0.60, abs=0.02)
    assert a["v_given_y"][0] == pytest.approx(a["v_given_y"][1], abs=0.002) and a["v_mean"][1] - a["v_mean"][0] > 0.05
    assert a["mean_shift"] == pytest.approx(0.091, abs=0.002) and a["rms_shift"] == pytest.approx(0.095, abs=0.002)
    assert a["closed_share"] == pytest.approx(0.014, abs=0.002)


def test_a4_degradation(res):
    a = res["a4"]
    none = a["none 0"]
    assert none["cov_1"] == pytest.approx(0.89, abs=0.015) and none["cov_e"] == pytest.approx(0.89, abs=0.015)
    assert none["rmse_e"] == pytest.approx(0.113, abs=0.003)
    c, n, l, k = (a[f"{x} 1"] for x in KINDS)
    assert c["cov_1"] == pytest.approx(0.84, abs=0.03) and c["cov_e"] == pytest.approx(0.87, abs=0.03) and c["cov_e"] > c["cov_1"]
    assert c["cov_1_range"] == pytest.approx([0.80, 0.89], abs=0.04)
    assert n["cov_1"] == pytest.approx(0.85, abs=0.03) and n["cov_e"] == pytest.approx(0.87, abs=0.03) and n["rmse_e"] == pytest.approx(0.121, abs=0.005)
    assert l["cov_e"] == pytest.approx(0.77, abs=0.02) and l["cov_1"] == pytest.approx(0.77, abs=0.02) and l["excess_e"] == pytest.approx(0.118, abs=0.008)
    assert k["cov_1"] == pytest.approx(0.07, abs=0.015) and k["cov_e"] == pytest.approx(0.07, abs=0.015)
    assert c["rmse_e"] == pytest.approx(0.196, abs=0.012) and c["rmse_1"] == pytest.approx(0.197, abs=0.012)
    for x in KINDS:
        cov = [a[f"{x} {s}"]["cov_e"] for s in ("0.25", "0.5", "0.75", "1")]
        assert max(cov) < none["cov_e"] + 0.02
    grades = [a[f"concept {s}"]["cov_e"] for s in ("0.25", "0.5", "0.75", "1")]
    assert grades == sorted(grades, reverse=True)


def test_a5_detection(res):
    a = res["a5"]
    for s in ("0.25", "0.5", "0.75", "1"):
        for k in ("plain sd", "ensemble sd", "epistemic sd", "distance"):
            assert a[f"concept {s}"][k] == pytest.approx(0.5, abs=0.012), "no score of the input sees a pure concept shift"
            for x in ("covariate", "nuisance"):
                assert a[f"{x} {s}"][k] <= a[f"{x} {s}"]["best"] + 0.01
    for x in ("covariate", "nuisance"):
        assert a[f"{x} 1"]["distance"] == pytest.approx(0.99, abs=0.006)
        assert a[f"{x} 0.25"]["best"] == pytest.approx(0.760, abs=0.001)
    assert a["label 1"]["distance"] == pytest.approx(0.66, abs=0.03)


def test_a6_abstention(res):
    a = res["a6"]
    for x in KINDS:
        r = a[x]
        names = ("plain sd", "ensemble sd", "epistemic sd", "distance")
        assert all(r["true conditional risk"]["aurc"] < r[k]["aurc"] for k in names), "the conditional risk ranks best"
        assert max(names, key=lambda k: r[k]["aurc"]) == "distance"
        assert r["chow"]["paid"] > r["chow"]["believed"] and r["chow"]["paid"] >= r["chow"]["best"] - 1e-4
    ratio = {x: a[x]["chow"]["paid"] / a[x]["chow"]["believed"] for x in KINDS}
    assert ratio["covariate"] == pytest.approx(1.06, abs=0.04) and ratio["nuisance"] == pytest.approx(1.10, abs=0.04)
    assert ratio["label"] == pytest.approx(1.58, abs=0.08) and ratio["concept"] == pytest.approx(7.2, abs=0.4)
    assert a["covariate"]["chow"]["kept"] == pytest.approx(0.755, abs=0.02) and a["concept"]["chow"]["kept"] > 0.99
    assert a["covariate"]["gate"]["distance"]["passed"] == pytest.approx(0.04, abs=0.02)
    for g in a["concept"]["gate"].values():
        assert g["passed"] == pytest.approx(0.95, abs=0.01)


def test_a7_false_alarms(res):
    f = res["a7"]["false"]
    assert f["independent"]["KS, repeated"] == pytest.approx(0.37, abs=0.05)
    assert f["independent"]["KS, corrected"] < 0.05 + 3 * sqrt(0.05 * 0.95 / 1000)
    assert f["independent"]["martingale"] <= 0.05 and f["independent"]["martingale"] == pytest.approx(0.023, abs=0.015)
    assert f["dependent"]["martingale"] == pytest.approx(0.44, abs=0.09) and f["dependent"]["KS, repeated"] > 0.98 and f["dependent"]["KS, corrected"] > 0.98
    assert f["training reference"]["martingale"] == pytest.approx(0.24, abs=0.08)
    assert f["training reference"]["KS, corrected"] < 0.10


def test_a7_detection(res):
    d = res["a7"]["detect"]
    for x in ("covariate", "nuisance"):
        for s in ("0.25", "0.5", "1"):
            assert all(v["detected"] == 1.0 for v in d[f"{x} {s}"].values())
        assert d[f"{x} 0.25"]["KS, corrected"]["delay"] == 100
        assert d[f"{x} 1"]["martingale"]["delay"] == pytest.approx(13.5, abs=3)
    assert d["label 1"]["martingale"]["delay"] == pytest.approx(103, abs=20)
    assert d["label 0.25"]["martingale"]["detected"] < 0.15 < 0.8 < d["label 0.25"]["KS, corrected"]["detected"]
    for s in ("0.25", "0.5", "1"):
        assert d[f"concept {s}"]["martingale"]["detected"] <= 0.05 and d[f"concept {s}"]["KS, corrected"]["detected"] <= 0.12


def test_b_classifier(res):
    b = res["b"]
    assert b["own_minus_library"] < 1e-10
    assert np.mean(b["accuracy"]) == pytest.approx(0.986, abs=0.006) and np.ptp(b["accuracy"]) < 0.01
    assert np.mean(b["msp"]["sparse crop"]) == pytest.approx(0.80, abs=0.04)
    snow = b["msp"]["snow"]
    assert sum(v < 0.005 for v in snow) == 3 and sorted(snow)[3:] == pytest.approx([0.71, 0.90], abs=0.02), "the MSP on a far class depends on the seed"
    assert min(b["confidence_snow"]) > 0.9
    assert b["mahalanobis"]["snow"] > 0.999 and b["mahalanobis"]["sparse crop"] == pytest.approx(0.66, abs=0.03)


def test_c_own_flights(res):
    o = res["own"]
    assert o["gain_assumed"] is True and {"random blocks", "another crop"} <= set(o["tests"])
    for r in o["tests"].values():
        assert 0 <= r["cov_e"] <= 1 and r["rmse"] > 0 and r["n"] > 0
    if not o["standin"]:
        return
    t = o["tests"]
    home, crop, away, fixed = t["random blocks"], t["another crop"], t["another flight"], t["flight, harmonised"]
    assert home["rmse"] == pytest.approx(0.24, abs=0.02) and home["stated"] == pytest.approx(0.24, abs=0.02) and home["cov_e"] == pytest.approx(0.92, abs=0.03)
    assert crop["bias"] == pytest.approx(0.16, abs=0.04) and crop["cov_e"] == pytest.approx(0.74, abs=0.05) and crop["auroc"]["distance"] == pytest.approx(0.61, abs=0.06)
    assert away["rmse"] == pytest.approx(1.67, abs=0.08) and away["cov_e"] == pytest.approx(0.09, abs=0.03) and away["stated"] == pytest.approx(0.17, abs=0.02)
    assert away["rmse80"]["ensemble sd"] > away["rmse"], "abstaining by the stated uncertainty keeps the worst blocks"
    assert o["mean_prediction"] == pytest.approx([1.50, 0.09], abs=0.06)
    assert o["inside"]["share"] == pytest.approx(0.18, abs=0.04) and o["inside"]["bias"] == pytest.approx(-0.81, abs=0.12)
    assert fixed["rmse"] == pytest.approx(0.24, abs=0.02) and fixed["cov_e"] == pytest.approx(0.91, abs=0.03)
    assert o["panel_depth"][2] <= 0.4005 and o["panel_depth"][1] == pytest.approx(0.3844, abs=0.001)
    assert o["monitor"]["same flight"] <= 0.05 and o["monitor"]["another flight"] == 1.0 and o["monitor"]["flight, harmonised"] < 0.1
    assert o["natural_change"]["-1"] == pytest.approx(-0.82, abs=0.06)
    assert o["true_F_mean"][0] == pytest.approx(o["true_F_mean"][1]), "the two stand-in flights have the same true fluorescence"
