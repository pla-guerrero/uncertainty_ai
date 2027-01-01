"""Checkpoints for Lab 1.9. They mark the numbers in results.json."""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_normal_update(res):
    a = res["a1"]
    for n in ("1", "4", "15", "100"):
        s = 0.00556 / sqrt(int(n))
        assert a[n]["s_data"] == pytest.approx(s, rel=1e-6)
        assert a[n]["s_post"] == pytest.approx((1 / 0.00992063**2 + 1 / s**2) ** -0.5, rel=2e-3)
        assert a[n]["s_post"] < a[n]["s_data"]
    assert a["15"]["w_prior"] == pytest.approx(0.021, abs=0.001)
    assert a["n_needed"] == 14


def test_a2_posterior_of_the_line(res):
    a = res["a2"]
    assert a["sd"] == pytest.approx([35.10, 0.3325], rel=1e-3)
    assert a["corr"] == pytest.approx(-0.9124, abs=1e-3)
    assert abs(a["m"][1] - 306.0) < 4 * a["sd"][1] and abs(a["m"][0] - 20.0) < 4 * a["sd"][0]
    assert abs(a["corr_centred"]) < 0.01, "centring the levels removes the correlation"
    assert a["sd_centred"][0] == pytest.approx(15.0, rel=0.01)


def test_a2_backwards(res):
    a = res["a2"]
    assert a["u_L_full"] == pytest.approx(0.00047, abs=0.00002)
    assert a["u_L_indep"] == pytest.approx(0.00158, abs=0.00004)
    assert a["u_L_indep"] > 3 * a["u_L_full"]


def test_a3_two_coverages(res):
    a = res["a3"]
    assert a["4"]["strong_fixed"] == pytest.approx(0.80, abs=0.025), "a truth two prior sd from the prior mean is under-covered"
    assert a["4"]["strong_fixed"] < a["16"]["strong_fixed"] < a["64"]["strong_fixed"] < 0.94
    assert a["256"]["strong_fixed"] > 0.93, "Bernstein-von Mises: the data overwhelm the prior"
    for n in ("4", "16", "64", "256"):
        assert a[n]["strong_prior"] == pytest.approx(0.95, abs=0.012), "averaged over the prior, coverage is exact"
        assert a[n]["weak_fixed"] == pytest.approx(0.95, abs=0.012)


def test_a4_misspecification(res):
    noise, mean = res["a4"]["noise"], res["a4"]["mean"]
    assert noise["1024"]["coverage"] == pytest.approx(0.673, abs=0.03)
    assert noise["1024"]["samp_sd"] == pytest.approx(2 * noise["1024"]["post_sd"], rel=0.06)
    assert abs(noise["1024"]["bias"]) < 0.01
    assert mean["1024"]["bias"] == pytest.approx(-8.55, abs=0.1)
    assert mean["1024"]["coverage"] == 0.0 and mean["4"]["coverage"] < 0.01
    assert mean["1024"]["post_sd"] < mean["4"]["post_sd"] / 8, "the interval shrinks around the biased value"


def test_a5_evidence(res):
    a = res["a5"]
    assert a["4"]["mean_log_bf"] < -0.5 and a["4"]["quadratic_wins"] < 0.4, "four levels: the line is preferred"
    assert a["400"]["mean_log_bf"] > 2 and a["400"]["quadratic_wins"] > 0.8, "four hundred levels: the curvature pays"
    assert np.argmax(a["4"]["first"]) in (1, 2) and a["4"]["first"][0] < -1000
    assert a["sigma_hat"] == pytest.approx(a["sigma_residual"], abs=0.6), "evidence maximisation divides by n - p"
    assert 22 < a["sigma_hat"] < 40


def test_b_own_calibration(res):
    own = res["own"]
    assert own["cameras"], "no calibration levels found"
    for cam, c in own["cameras"].items():
        assert c["sd_offset"] <= 5.0 + 1e-9 and c["sd_gain"] > 0 and -1 <= c["corr"] <= 1
        assert 0 <= c["p_offset_gt_2"] <= 1
        if own["standin"]:
            assert c["prior_to_posterior_offset"] < 1.05, "three high levels say nothing about the offset"
            assert c["rel_sd_gain"] == pytest.approx(0.00117, abs=0.0001)
