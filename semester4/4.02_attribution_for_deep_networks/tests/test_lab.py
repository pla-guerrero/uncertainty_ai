"""Checkpoints for Lab 4.2. They mark the numbers in results.json.

Results of trained networks vary a little with the torch version and the CPU, so those tolerances are wide.
The last test compares the executed values with the numbers quoted in the lab's solution text; it is for the
author's machine only (UQCOURSE_AUTHOR_CHECK=1).
"""
import os
from math import exp
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
NETS = ("cnn", "vit")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_bands_and_modes(res):
    a = res["a1"]
    assert a["zero radiance"]["band"] == pytest.approx([104.359, -102.859], abs=0.001)
    assert a["r = 0.30, F = 0"]["band"] == pytest.approx([27.965, -26.465], abs=0.001)
    assert a["same r, F = 0"]["band"] == pytest.approx([2.5, -1.0], abs=1e-6)
    for k in ("zero radiance", "r = 0.30, F = 0", "same r, F = 0"):
        for c in ("rf", "cd"):
            assert a[k][c] == pytest.approx([0.0, 1.5], abs=1e-9), "the blind direction gets nothing, the other all of F"
    assert a["zero radiance"]["cancel_band"] == pytest.approx(138.1, abs=0.1)
    assert a["one_percent"]["total"] == pytest.approx(2.544, abs=0.001)


def test_a2_integrated_gradients(res):
    a = res["a2"]
    assert a["gxi"] == pytest.approx(3 * exp(-3), abs=1e-6) and a["ig"] == pytest.approx(1 - exp(-3), abs=1e-4)
    assert a["softplus_order"] == pytest.approx(2.0, abs=0.1), "smooth gradient along the path: m^-2"
    assert a["relu_order"] == pytest.approx(1.0, abs=0.25), "jumps of the gradient along the path: m^-1"
    shares = list(a["kink"].values())
    assert all(sum(s) == pytest.approx(1.0) for s in shares), "complete in every implementation"
    assert shares[0] == pytest.approx([0, 1]) and shares[1] == pytest.approx([1, 0]) and shares[2] == pytest.approx([0.5, 0.5])


def test_a3_networks_learned_the_task(res):
    assert res["a3"]["band_corr"] == pytest.approx(0.999, abs=0.0005)
    assert res["a3"]["white"][0][1] / res["a3"]["white"][0][0] == pytest.approx(-0.40, abs=0.002)
    for n in NETS:
        assert res["a3"][n]["r2"][0] > 0.985 and res["a3"][n]["r2"][1] > 0.95


def test_a4_against_the_truth(res):
    a = res["a4"]
    assert a["truth"]["total"] == pytest.approx(0.309, abs=0.001)
    for n in NETS:
        r = a[n]
        assert r["gap"] < 2e-3
        assert r["IG, same r"]["corr"] > 0.8 and r["IG, grey"]["corr"] > 0.7
        assert r["IG, same r"]["total"] == pytest.approx(a["truth"]["total"], abs=0.04)
        assert r["|gradient|"]["corr"] < -0.2, "largest where the response is steep, not where the contribution is"
        assert r["gradient x (x - same r)"]["total"] < r["IG, same r"]["total"], "saturation"
        assert r["gradient x (x - same r)"]["corr"] < r["IG, same r"]["corr"]
        for b in ("zero", "mean", "grey", "same r"):
            assert r["IG, " + b]["total"] == pytest.approx(r["outputs"]["x"] - r["outputs"][b], abs=5e-3), "completeness"
        assert abs(r["outputs"]["grey"]) < 0.06 and abs(r["outputs"]["same r"]) < 0.06


def test_a5_bands_and_modes_of_a_network(res):
    for n in NETS:
        r = res["a5"][n]
        assert r["ratio"] == pytest.approx(-0.40, abs=0.003)
        assert abs(r["Jg"]) < 0.5 and r["J1"] == pytest.approx(res["a5"]["J1_true"], abs=0.1)
        assert r["bands"]["cancellation"] > 15 and r["(r, F)"]["cancellation"] < 6
        assert min(np.abs(r["bands"]["corr_r"])) > 0.85 and max(np.abs(r["bands"]["corr"])) < 0.2
        assert abs(r["(r, F)"]["total"][0]) < 0.03 and r["(r, F)"]["corr"][1] > 0.75
        sums = [sum(r[k]["total"]) for k in ("bands", "(r, F)", "common, differential")]
        assert sums[1:] == pytest.approx([sums[0]] * 2, abs=1e-9), "the total does not depend on the coordinates"


def test_a6_homogeneity_lrp_gradcam(res):
    a = res["a6"]
    assert a["homogeneity"] < 1e-12 and a["euler_no_bias"] < 1e-12 and a["size_no_bias"] > 1e-3
    assert a["input_part"] + a["bias_part"] == pytest.approx(a["f"], abs=1e-10)
    assert a["lrp0_vs_gxi"] < 1e-10 and a["conservation0"] < 1e-10 and a["conservationG"] < 1e-10
    assert a["LRP-0"]["absorbed"] > 0.5 * a["y"], "much of the output goes to the biases"
    assert abs(a["LRP-gamma"]["total"] - a["LRP-0"]["total"]) > 0.03, "the split depends on the rule"
    assert a["cam_vs_dense"] < 1e-10 and a["cam_sum"] < 1e-10
    assert a["Grad-CAM for y"]["before"]["corr"] > 0.9
    q = a["Grad-CAM for q"]
    assert q["removed"] > 0.2 and q["after"]["corr"] < q["before"]["corr"] - 0.03


def test_a7_pixel_and_mean(res):
    a = res["a7"]
    assert a["outside7"] == 0.0, "nothing outside the receptive field"
    assert 0.03 < a["own"] < 0.45 and a["own"] < a["in3"] < 0.95
    assert a["total"] == pytest.approx(a["psi_centre"], abs=0.15)
    assert a["linearity"] < 1e-10 < a["scale"]


def test_a8_attention(res):
    a = res["a8"]
    assert a["flip_att"] == 0.0 and a["flip_ig"] < 1e-10, "attention has no sign"
    assert a["IG for y"][0] > 0.8 and a["IG for q"][2] > 0.8
    assert abs(a["IG for y"][2]) < 0.4 and abs(a["IG for q"][0]) < 0.4, "attributions distinguish the two outputs"
    assert 0.9 < a["att_mass"] <= 1.0
    b = a["second"]
    assert b["r2"][0] > 0.985 and b["ig_ig"] > 0.7 and b["ig_truth"] > 0.7
    assert b["att_att"] < b["ig_ig"] - 0.2, "the attributions of two networks agree better than their attention"


def test_b_library(res):
    b = res["b"]
    assert b["cam"] < 1e-8 and b["lrp"] < 1e-2 and b["ig"] < 0.15 and b["ig_corr"] > 0.99 and b["ig_delta"] < 5e-3


def test_c_own_data(res):
    c = res["c"]
    assert abs(c["gap"]) < 0.02 * max(1.0, abs(c["change"]))
    assert sum(c["bands"]) == pytest.approx(sum(c["modes"]), abs=1e-6)
    if c["standin"]:
        assert c["inside"] > 0.95 and c["change"] == pytest.approx(0.68, abs=0.1)
        assert c["cancel_bands"] > 4 and c["cancel_modes"] < 1.5
        assert c["corr_fld"] > 0.6 and min(c["repeat"]) > 0.7
        assert c["null"]["fld"] == pytest.approx(-4.98, abs=0.05)
        assert c["null"]["modes"][1] < -0.2, "the null test fails: the band depth varies over that frame"


@pytest.mark.skipif(not os.environ.get("UQCOURSE_AUTHOR_CHECK"), reason="author's check of quoted numbers")
def test_numbers_quoted_in_the_solution_text(res):
    a2, a3, a4, a5, a6, a7, a8, b, c = (res[k] for k in ("a2", "a3", "a4", "a5", "a6", "a7", "a8", "b", "c"))
    near = lambda v, q, d=2: assert_round(v, q, d)
    def assert_round(v, q, d):
        assert v == pytest.approx(q, abs=0.5001 * 10**-d)
    near(a3["band_corr"], 0.9991, 4)
    near(a2["softplus_order"], 2.00); near(a2["relu_order"], 1.03)
    cn, vi = a4["cnn"], a4["vit"]
    near(cn["outputs"]["zero"], 0.312, 3); near(cn["outputs"]["x"], 0.310, 3); near(vi["outputs"]["zero"], 0.170, 3)
    near(cn["IG, zero"]["total"], -0.002, 3); near(vi["IG, zero"]["total"], 0.138, 3)
    near(cn["IG, same r"]["total"], 0.292, 3); near(vi["IG, same r"]["total"], 0.298, 3)
    near(cn["IG, same r"]["corr"], 0.97); near(vi["IG, same r"]["corr"], 0.91)
    near(cn["IG, grey"]["corr"], 0.94); near(vi["IG, grey"]["corr"], 0.84)
    near(cn["gradient x (x - same r)"]["total"], 0.264, 3); near(vi["gradient x (x - same r)"]["total"], 0.235, 3)
    near(vi["gradient x (x - same r)"]["corr"], -0.13)
    near(cn["|gradient|"]["corr"], -0.61); near(vi["|gradient|"]["corr"], -0.51)
    for n, canc, jg, j1, corr in (("cnn", 34, 0.08, 0.74, 0.96), ("vit", 42, -0.06, 0.70, 0.91)):
        r = a5[n]
        near(r["bands"]["cancellation"], canc, 0); near(r["Jg"], jg); near(r["J1"], j1); near(r["(r, F)"]["corr"][1], corr)
        near(r["(r, F)"]["total"][1], 0.313, 3); assert 0 < r["(r, F)"]["total"][0] < 0.01
        near(r["common, differential"]["total"][1], 0.313, 3)
        assert min(np.abs(r["bands"]["corr_r"])) > 0.975 and max(np.abs(r["bands"]["corr"])) < 0.035
        assert 177 < r["J"][0] * 152.79 < 190
    near(a5["J1_true"], 0.69)
    near(a6["LRP-0"]["total"], -0.085, 3); near(a6["LRP-0"]["absorbed"], 0.395, 3); near(a6["y"], 0.310, 3)
    near(a6["LRP-gamma"]["total"], 0.081, 3); near(a6["LRP-gamma"]["absorbed"], 0.229, 3); near(a6["LRP-0"]["corr"], 0.91)
    near(a6["Grad-CAM for y"]["before"]["corr"], 0.97)
    q = a6["Grad-CAM for q"]
    near(q["removed"], 0.56); near(q["before"]["corr"], 1.00); near(q["after"]["corr"], 0.89)
    near(a7["own"], 0.14); near(a7["in3"], 0.51)
    near(a8["att_range"][0], 0.71); near(a8["att_range"][2], 1.25)
    near(a8["attention, last block"][0], -0.12); near(a8["attention, last block"][2], -0.36)
    near(a8["second"]["att_truth"], -0.25); near(a8["second"]["att_q"], 0.61)
    near(a8["second"]["att_att"], -0.09); near(a8["second"]["ig_ig"], 0.85)
    assert abs(a8["second"]["r2"][0] - a3["vit"]["r2"][0]) < 0.002
    assert b["ig"] < 0.0305 and b["ig_delta"] < 1e-3 and b["lrp"] < 1e-5
    near(c["repeat"][0], 0.92); near(c["repeat"][1], 0.95); near(c["corr_fld"], 0.81)
    near(c["null"]["modes"][1], -0.62); near(c["null"]["fld"], -4.98)
    assert res["runtime_s"] < 180
