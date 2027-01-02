"""Checkpoints for Lab 3.13. They mark the numbers in results.json.

Optimiser paths (GP hyperparameters, acquisition ties) differ slightly between library versions, so quantities that
depend on them are checked with tolerances of the size of their seed-to-seed scatter.
"""
from math import log
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_two_forms(res):
    a = res["a1"]
    assert a["max_diff"] < 1e-9, "the two forms of BALD are the same number"
    assert a["H_mix"] == pytest.approx(0.691, abs=0.003) and a["bald_mix"] < 0.006
    assert a["bald_max"] == pytest.approx(0.294, abs=0.02) and a["x_bald"] > 1, "BALD points to the unlabelled side"
    assert a["H_at_bald"] > 0.67
    f = a["few_samples"]
    assert f["5"] < f["20"] < f["100"] < a["bald_max"] + 0.003, "few posterior samples understate BALD"
    assert f["5"] == pytest.approx(0.241, abs=0.02)


def test_a2_learning_curves(res):
    a = res["a2"]
    mean = lambda nm, n: a[nm][n]["mean"]
    table = {"30": (0.039, 0.032, 0.033, 0.057, 0.030), "50": (0.030, 0.027, 0.028, 0.036, 0.022), "72": (0.026, 0.024, 0.023, 0.026, 0.020)}
    for n, row in table.items():                      # the table in notes.md, section 3
        for nm, v in zip(("random", "total", "epistemic", "bald", "ivr"), row):
            assert mean(nm, n) == pytest.approx(v, abs=0.0006 if n != "30" else 0.001), (nm, n)
    assert a["bald"]["30"]["wins"] == 0 and a["total"]["72"]["wins"] == 8 and a["ivr"]["72"]["wins"] == 12
    for n in ("30", "50", "72"):
        assert a["ivr"][n]["diff"] < -3 * a["ivr"][n]["se_diff"], "IVR beats random in paired comparison"
    assert a["bald"]["30"]["diff"] > 3 * a["bald"]["30"]["se_diff"]
    assert abs(a["bald"]["72"]["diff"]) < 2 * a["bald"]["72"]["se_diff"]
    assert res["a2_runs_to_match"]["ivr"] == pytest.approx(38, abs=4)
    assert res["a2_runs_to_match"]["total"] > res["a2_runs_to_match"]["ivr"]


def test_a2_what_is_chosen(res):
    c = res["a2_noise_of_chosen"]
    assert c["bald"] < 0.7 * c["random"] < c["random"] < c["total"]
    lo, mid, hi = res["a2_noise_range"]
    assert lo == pytest.approx(0.002, abs=0.0003) and mid == pytest.approx(0.023, abs=0.001) and hi < 0.03
    assert mid / lo > 10, "text: noise ten times smaller on the continuum"
    assert res["a2_same_order_constant_noise"] is True


def test_a3_target_box(res):
    a = res["a3_target"]
    assert res["a3_target_sd"] == pytest.approx(0.027, abs=0.001)
    assert a["total"]["72"]["mean"] == pytest.approx(0.029, abs=0.004) and a["total"]["72"]["wins"] < 6
    assert a["total"]["72"]["diff"] > 0
    assert a["random in box"]["72"]["mean"] == pytest.approx(0.0055, abs=0.001)
    assert a["random in box"]["72"]["mean"] < a["ivr"]["72"]["mean"] < 0.5 * a["random"]["72"]["mean"] + 0.001
    assert abs(a["ivr"]["30"]["mean"] - a["random in box"]["30"]["mean"]) < 0.002, "text: as good at 30 runs"
    e = res["a3_edge"]
    assert (e["random"], e["total"]) == pytest.approx((0.50, 0.87), abs=0.03)


def test_a3_error_estimates(res):
    q = res["a3_loo"]
    assert q["total"]["30"]["ratio"] == pytest.approx(1.55, abs=0.08) and q["total"]["30"]["n_below"] == 0
    assert q["ivr"]["30"]["ratio"] == pytest.approx(1.36, abs=0.08)
    assert q["epistemic"]["30"]["ratio"] == pytest.approx(1.45, abs=0.08)
    assert q["random"]["30"]["ratio"] == pytest.approx(0.98, abs=0.08)
    c = res["a3_conformal"]
    for nm in ("total", "epistemic", "bald", "ivr"):
        assert 0.925 < c[nm]["abs_chosen"]["mean"] < 0.955, "text: 93 to 95 %"
        assert c[nm]["abs_chosen"]["mean"] > c[nm]["abs_fresh"]["mean"]
        assert c[nm]["std_chosen"]["mean"] == pytest.approx(0.90, abs=0.02)
    at_random = [c["random"]["abs_chosen"]["mean"]] + [c[nm]["abs_fresh"]["mean"] for nm in c]
    assert 0.875 < min(at_random) and max(at_random) < 0.93, "text: 88 to 92 %"
    first, later, target = c["bald"]["quiet_share"]
    assert first == pytest.approx(0.85, abs=0.03) and later < 0.5 and target == pytest.approx(0.21, abs=0.02)


def test_b1_expected_improvement(res):
    assert res["b1_ei"]["closed"] == pytest.approx(0.1152, abs=0.0001)
    assert res["b1_ei"]["mc"] == pytest.approx(res["b1_ei"]["closed"], abs=0.001)


def test_b1_optimisation(res):
    t, b = res["b1_truth"], res["b1_bo"]
    assert t["u"] == pytest.approx(0.0290, abs=0.0003) and t["u_default"] == pytest.approx(0.75, abs=0.005)
    assert t["u_default_noshift"] == pytest.approx(0.032, abs=0.0005)
    assert t["share_within_2x"] == pytest.approx(0.008, abs=0.001) and t["share_noshift"] > 0.4
    assert b["bo"]["median"][-1] == pytest.approx(0.033, abs=0.006)
    assert b["random"]["median"][-1] == pytest.approx(0.106, abs=0.001)
    assert b["wins"] >= 7
    assert b["bo"]["best"] >= t["u"] - 1e-6, "nothing is better than the reference optimum"


def test_c1_nested_monte_carlo(res):
    one, hundred = res["c1"]["one pixel-frame"], res["c1"]["100 pixel-frames"]
    assert one["exact"] == pytest.approx(0.622, abs=0.001) and hundred["exact"] == pytest.approx(2.757, abs=0.001)
    for M in ("16", "64", "256"):
        r = one["rows"][M]
        assert r["nmc"] - one["exact"] == pytest.approx(r["pred_bias"], abs=4 * r["se"] + 0.1 * r["pred_bias"])
    for block in (one, hundred):
        for M, r in block["rows"].items():
            assert r["nmc"] > block["exact"] - 3 * r["se"], "biased upwards"
            assert r["with_outer"] < block["exact"] + 3 * r["se_outer"], "lower bound in expectation"
            assert r["with_outer"] < log(int(M) + 1)
    assert hundred["rows"]["16"]["nmc"] == pytest.approx(10.1, abs=1.0)
    assert one["rows"]["16"]["nmc"] - one["exact"] == pytest.approx(0.071, abs=0.025)


def test_c2_panel_looks(res):
    a = res["c2"]
    assert a["1"]["greedy"] == [20] and a["1"]["info"] == pytest.approx(3.44, abs=0.01) and a["1"]["var_set"] == [12]
    assert [a[k]["max_usable"] for k in "12345"] == [5, 19, 18, 17, 16] and a["2"]["usable_set"] == [4, 18]
    assert (a["4"]["info"], a["4"]["best_info"]) == pytest.approx((8.26, 8.37), abs=0.01)
    for k in "1234":
        assert (1 - 1 / np.e) * a[k]["best_info"] <= a[k]["info"] <= a[k]["best_info"] + 1e-9
    assert np.all(np.diff(res["c2_marginal"]) <= 1e-9), "diminishing returns"
    assert res["c2_sens"]["10"] == [3, 9, 15, 17, 16] and res["c2_sens"]["100"] == [1, 3, 5, 7, 9]


def test_c2_images_are_complementary(res):
    b = res["c2_bands"]
    assert (b["inband"], b["out"], b["both"]) == pytest.approx((0.002, 0.0003, 0.622), abs=0.0005)


def test_c3_next_level(res):
    c = res["c3"]
    assert np.all(np.array(c["uF_dark"]) <= np.array(c["uF_now"])) and np.all(np.array(c["uF_sunlevel"]) <= np.array(c["uF_now"]))
    if c["standin"]:
        assert c["best_all"] == 0 and c["best_sun"] == pytest.approx(86, abs=1) and c["best_shade"] == pytest.approx(5, abs=0.1)
        assert c["gain_nats"][:2] == pytest.approx([4.2, 0.14], abs=0.05)
        assert c["levels"] == pytest.approx([60, 106, 151], abs=0.6)
        assert (c["uF_now"][0], c["uF_dark"][0], c["uF_sunlevel"][0]) == pytest.approx((0.170, 0.169, 0.147), abs=0.0006)
        assert (c["uF_now"][1], c["uF_dark"][1]) == pytest.approx((0.042, 0.034), abs=0.0006)
