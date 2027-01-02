"""Checkpoints for Lab 3.10. They mark the numbers in results.json."""
from math import exp
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_closed_form_posterior(res):
    a = res["a1"]
    assert (a["kappa"], a["e_eff"]) == pytest.approx((1.4205, 0.57128), abs=1e-4)
    assert a["w"] == pytest.approx([0.554, 0.446], abs=0.001)
    assert a["m"][0] == pytest.approx([1.500, 0.2517], abs=0.0006) and a["m"][1] == pytest.approx([0.925, 0.4325], abs=0.0006)
    assert a["sd"][0] == pytest.approx([0.126, 0.0079], abs=0.0005) and a["sd"][1] == pytest.approx([0.127, 0.0136], abs=0.0005)
    assert a["mean"] == pytest.approx([1.244, 0.332], abs=0.004) and a["sd_total"] == pytest.approx([0.313, 0.0905], abs=0.003)
    # the simulator, conditioned by rejection, agrees with the formula
    se = 0.5 / np.sqrt(a["abc_n"])
    assert a["abc_n"] > 2000 and abs(a["abc_w0"] - a["w"][0]) < 4 * se + 0.01


def test_a2_denoising_equals_explicit_plus_constant(res):
    a = res["a2"]
    diffs = [jd - je for je, jd in a["rows"].values()]
    assert a["rows"]["exact score"][0] == pytest.approx(0, abs=1e-12)
    assert max(diffs) - min(diffs) < 0.02, "the difference must not depend on the candidate"
    assert a["const"] == pytest.approx(4.34, abs=0.03) and diffs == pytest.approx([a["const"]] * 4, abs=0.02)
    assert a["rows"]["zero"][1] == pytest.approx(1 / 0.3**2, rel=0.01), "zero score: half the trace of 1/sigma^2 in two dimensions"


def test_a3_samplers(res):
    ex, sc = res["a3"]["exact"], res["a3"]["scaled"]
    for key in ("400_0", "400_1"):
        assert ex[key]["w_lit"] == pytest.approx(0.554, abs=0.016)
        assert ex[key]["sd_ratio"] == pytest.approx(1.0, abs=0.05)
        assert ex[key]["ks_F"] < 0.016
    assert ex["25_1"]["sd_ratio"] > 1.8 and ex["25_0"]["sd_ratio"] < 0.88, "coarse steps: too wide for the SDE, too narrow for the ODE"
    assert sc["400_0"]["sd_ratio"] == pytest.approx(3.6, abs=0.25) and sc["400_1"]["sd_ratio"] == pytest.approx(1.3, abs=0.06)
    assert sc["400_0"]["ks_F"] > 3 * sc["400_1"]["ks_F"] > 3 * res["a3"]["ks_crit"]


def test_a4_loss_floor(res):
    for name in ("small", "large"):
        a = res["a4"][name]
        assert a["floor"] == pytest.approx(2.162, abs=0.005)
        assert a["cfm"] - a["fm"] == pytest.approx(a["floor"], abs=0.003)
    assert res["a4"]["large"]["fm"] < 0.01 and 0.05 < res["a4"]["small"]["fm"] < 0.15
    assert res["a4"]["small"]["cfm"] / res["a4"]["large"]["cfm"] < 1.08


def test_a4_prose_numbers(res):
    s, l = res["a4"]["small"], res["a4"]["large"]
    assert (s["cfm"], l["cfm"]) == pytest.approx((2.258, 2.166), abs=0.04)
    assert (s["fm"], l["fm"]) == pytest.approx((0.096, 0.004), abs=0.04)
    assert 0.08 < s["kl"] < 0.35 and l["kl"] == pytest.approx(0.010, abs=0.01)
    assert 10 < s["fm"] / l["fm"] < 60


def test_a4_density(res):
    integ = res["a4"]["integrator"]
    assert integ["40"]["rms"] < 0.001 < integ["10"]["rms"], "test the integrator on the exact velocity"
    for name in ("small", "large"):
        assert res["a4"][name]["integral"] == pytest.approx(1.0, abs=0.005)
    assert res["a4"]["large"]["kl"] < 0.03 < 0.1 < res["a4"]["small"]["kl"]


def test_a5_leak_and_bound(res):
    a = res["a5"]
    assert a["width"] == pytest.approx(0.995, abs=0.002) and a["gap_exact"] == pytest.approx(2.66e-5, rel=0.02)
    assert a["lip_needed"] == pytest.approx(14775, rel=0.02)
    assert a["stray_exact"] < a["stray_bound"] + 5 * np.sqrt(a["stray_bound"] / 200_000)
    for name in ("small", "large"):
        r = a[name]
        assert r["bound"] == pytest.approx(stats.norm.cdf(stats.norm.ppf(r["q_A"]) + a["width"] / r["lip"]) - r["q_A"], rel=1e-6)
        assert r["bound"] < r["gap"], "the leak respects the lower bound"
        assert r["gap_mc"] == pytest.approx(r["gap"], abs=0.006), "samples and density must describe the same model"
        assert r["gap"] > 10 * a["gap_exact"]
    assert 0.02 < a["small"]["gap"] < 0.08 and 8 < a["small"]["lip"] < 40, "ranges cover the spread between training runs"
    assert a["large"]["gap"] < 0.006 and a["large"]["lip"] > 200
    assert a["large"]["tail_ratio"] == pytest.approx(1.0, abs=0.25)


def test_a5_training_runs(res):
    rep = res["a5"]["repeat"]
    assert len(rep["gap"]) == len(rep["tail_ratio"]) == 5
    assert min(rep["gap"]) > 0.02 and max(rep["gap"]) < 0.08, "every small network leaks"
    assert max(rep["tail_ratio"]) > 1.3 * min(rep["tail_ratio"]), "the tail depends on the training run"


def test_a5_statements_and_repair(res):
    t = res["a5"]["statements"]
    for name in ("small", "large"):
        assert t[name]["mean_F"] == pytest.approx(t["exact"]["mean_F"], rel=0.02) and t[name]["sd_F"] == pytest.approx(t["exact"]["sd_F"], rel=0.03)
        assert t[f"{name}, reweighted"]["gap"] < 3e-4
        assert t[f"{name}, reweighted"]["lit"] == pytest.approx(t["exact"]["lit"], abs=0.02)
    assert abs(t["small"]["lit"] - t["exact"]["lit"]) < 0.04
    assert t["small, reweighted"]["ess"] == pytest.approx(0.72, abs=0.17) and t["large, reweighted"]["ess"] > 0.93


def test_a6_sbc(res):
    a = res["a6"]
    for q in ("F", "r", "logp"):
        assert a["exact"][q]["p"] > 0.001 and a["long"][q]["p"] > 0.001
        assert sum(a["exact"][q]["counts"]) == 1000
    assert a["crude"]["logp"]["p"] < 1e-6 and a["crude"]["r"]["p"] < 0.05, "SBC rejects the crude network"
    assert a["crude"]["F"]["p"] > 0.01, "the ranks of F alone do not"
    assert min(a["short"][q]["p"] for q in ("F", "r", "logp")) > 0.01, "SBC does not see a leak of one per cent"
    assert a["short"]["stray"] == pytest.approx(0.010, abs=0.005) and a["crude"]["stray"] > 0.3
    assert a["long"]["stray"] < a["short"]["stray"]


def test_a6_at_the_observation(res):
    a = res["a6"]["at_y_o"]
    assert a["crude"]["ess"] < 0.2 < a["short"]["ess"] < a["long"]["ess"]
    assert (a["crude"]["ess"], a["short"]["ess"], a["long"]["ess"]) == pytest.approx((0.06, 0.84, 0.97), abs=0.06)
    assert a["short"]["stray"] == pytest.approx(0.043, abs=0.02) and a["short"]["gap"] > 100 * a["exact"]["gap"]
    assert a["crude"]["gap"] == pytest.approx(0.63, abs=0.15)
    assert exp(-8) == pytest.approx(3.4e-4, abs=1e-5)
