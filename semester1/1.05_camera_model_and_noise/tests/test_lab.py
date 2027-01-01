"""Checkpoints for Lab 1.5. They mark the numbers in results.json.

The simulated sensor's truth: gain 0.5 DN/e-, read noise 4 DN, PRNU 1 %, dark current 200 DN/s,
offset 100 DN, 2 % compression at full well.
"""
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a2_gain_from_the_linear_range(res):
    ptc = res["ptc"]
    assert ptc["K_low"] == pytest.approx(0.5, abs=0.03)
    assert 0.008 < ptc["u_K_low"] / ptc["K_low"] < 0.025, "the weighted fit's uncertainty should be about 1.4 %"
    assert abs(ptc["K_low"] - 0.5) < 4 * ptc["u_K_low"], "estimate and stated uncertainty are inconsistent"


def test_a2_full_range_is_biased_low(res):
    ptc = res["ptc"]
    assert ptc["K_full"] < ptc["K_low"], "compression towards full well bends the curve downwards"
    assert 0.45 < ptc["K_full"] < 0.495


def test_a2_read_noise_from_dark_frames(res):
    assert res["read_noise"] == pytest.approx(4.0, abs=0.2)
    assert res["ptc"]["u_intercept_low"] > 5, "the intercept of the fit is a poor estimate of the read-noise variance"


def test_a3_fixed_pattern(res):
    fp = res["fixed_pattern"]
    assert fp["K_single_frame"] > 1.5, "a single frame's spatial variance counts the fixed pattern as noise"
    assert fp["prnu"] == pytest.approx(0.01, abs=0.002)


def test_a4_dark_and_linearity(res):
    assert res["dark"]["rate"] == pytest.approx(200, abs=60)
    assert res["dark"]["offset"] == pytest.approx(100, abs=0.3)
    assert -0.025 < res["nonlinearity_at_max"] < -0.008


def test_a5_allan(res):
    allan = res["allan"]
    assert allan["av_1"] == pytest.approx(16.0, rel=0.12)
    assert allan["m_best"] in (32, 64), "the optimum is near (sigma^2 / r^2)^(1/3) = 54 frames"
    assert allan["m_theory"] == pytest.approx(54.3, abs=0.1)


def test_b_own_data(res):
    own = res["own"]
    assert isinstance(own["raw_check"]["integer_valued"], bool)
    for cam, (K, u) in {**own["K_levels"], **own["K_series"]}.items():
        assert K > 0 and u > 0
    if own["standin"]:
        assert own["raw_check"]["integer_valued"] is True
        for cam in ("in", "out"):
            assert own["K_series"][cam][0] == pytest.approx(0.5, abs=0.03)
            assert own["K_levels"][cam][0] == pytest.approx(0.5, abs=0.07)
