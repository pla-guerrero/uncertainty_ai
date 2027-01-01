"""Checkpoints for Lab 1.2. They mark the numbers in results.json."""
from math import ceil, log, sqrt
from pathlib import Path

import pytest
from scipy import stats

from uqcourse.labs import load_results
from uqcourse.metrics import clopper_pearson

WEEK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_intervals(res):
    hw = res["half_width_4000"]
    assert hw["wald"] == pytest.approx(1.959964 * sqrt(0.95 * 0.05 / 4000), rel=1e-4)
    lo, hi = clopper_pearson(3800, 4000)
    assert hw["clopper_pearson"] == pytest.approx((hi - lo) / 2, rel=1e-6)
    assert hw["hoeffding"] == pytest.approx(sqrt(log(40) / 8000), rel=1e-6)
    assert hw["wald"] < hw["clopper_pearson"] < hw["hoeffding"]
    assert res["cp_zero_of_ten"] == pytest.approx(1 - 0.025 ** 0.1, rel=1e-6)


def test_a2_exact_coverage(res):
    c100, c4000 = res["exact_coverage"]["100"], res["exact_coverage"]["4000"]
    assert c100["wald"] == pytest.approx(0.8775, abs=2e-4), "the Wald interval under-covers at n = 100, p = 0.95"
    assert c100["clopper_pearson"] == pytest.approx(0.9826, abs=2e-4)
    assert c100["clopper_pearson"] >= 0.95 and c4000["clopper_pearson"] >= 0.95
    assert c100["hoeffding"] > 0.9999
    assert c4000["wald"] == pytest.approx(0.9489, abs=5e-4)


def test_a3_sample_size_and_power(res):
    assert res["n_required"] == 1031
    assert res["power_exact"] == pytest.approx(0.753, abs=0.005)
    assert res["size_exact"] <= 0.05, "the exact test must not exceed its level"
    assert res["power_exact"] < 0.80
    assert res["n_hoeffding_001"] == ceil(log(40) / (2 * 0.01**2))


def test_a4_dkw(res):
    eps = res["dkw_eps"]
    assert eps == pytest.approx(sqrt(log(40) / 4000), rel=1e-6)
    assert res["dkw_deviation"]["honest"] <= eps, "a calibrated forecaster should stay inside the band"
    assert res["dkw_deviation"]["overconfident"] > eps, "the overconfident forecaster should leave the band"


def test_a5_tolerance(res):
    assert res["consistent_3799"] is True
    assert res["consistent_3700"] is False
    s = res["suite_false_alarm"]
    assert s["0.05"]["exact"] == pytest.approx(1 - 0.95**50, rel=1e-6)
    assert s["0.001"]["exact"] == pytest.approx(1 - 0.999**50, rel=1e-6)
    assert s["0.001"]["union"] == pytest.approx(0.05, rel=1e-6)
    d = res["detectable_shortfall"]
    assert d["0.001"] > d["0.05"], "a stricter level can only see larger defects at the same n"


def test_a6_dependence(res):
    dep = res["dependence"]
    k, n = dep["naive"]
    assert k / n < 0.60, "the naive interval should fail badly under block dependence"
    k, n = dep["block"]
    assert 0.85 < k / n <= 1.0, "block-level analysis should restore most of the coverage"
    assert dep["design_effect"] == pytest.approx(11.0, rel=0.15)
    # theory: indicator correlation from a latent correlation of 0.5 at the 95 % quantile
    q = stats.norm.ppf(0.95)
    p11 = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.5], [0.5, 1]]).cdf([q, q])
    rho_ind = (p11 - 0.95**2) / (0.95 * 0.05)
    assert 1 + 49 * rho_ind == pytest.approx(11.0, abs=0.1)
