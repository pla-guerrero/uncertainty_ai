"""Checkpoints for Lab 1.1. They mark the numbers in results.json, written by the lab's last cell.

Tolerances are statistical where the quantity is a Monte Carlo estimate: with 10^6 draws the
relative standard error of a sample standard deviation is 1/sqrt(2n) = 0.07 %, so 1 % is far
outside chance.
"""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results
from uqcourse.metrics import clopper_pearson
from uqcourse.propagate import lpu
from uqcourse.simulator import Scene, fld, fld_sensitivities

WEEK = Path(__file__).resolve().parents[1]
S1, S2, S3 = "S1 independent", "S2 fully correlated", "S3 correlation 0.95"


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def reference(rho_L, rho_E, u=None):
    x = Scene().inputs()
    R = np.eye(4)
    R[0, 1] = R[1, 0] = rho_L
    R[2, 3] = R[3, 2] = rho_E
    return lpu(fld, x, 0.005 * x if u is None else u, R, jacobian=fld_sensitivities(*x))[1]


def test_a1_retrieval(res):
    assert res["F"] == pytest.approx(1.5, abs=1e-9)


def test_a2_sensitivities(res):
    assert res["c"] == pytest.approx(fld_sensitivities(*Scene().inputs()), rel=1e-6)


def test_a2_homogeneity_identities(res):
    assert res["euler_L"] == pytest.approx(1.5, abs=1e-8)
    assert res["euler_E"] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("name, rho", [(S1, 0.0), (S2, 1.0), (S3, 0.95)])
def test_a3_law_of_propagation(res, name, rho):
    assert res["u_F_lpu"][name] == pytest.approx(reference(rho, rho), rel=1e-6)


@pytest.mark.parametrize("name", [S1, S2, S3])
def test_a4_monte_carlo_matches_first_order_in_the_linear_regime(res, name):
    assert res["u_F_mc"][name] == pytest.approx(res["u_F_lpu"][name], rel=0.01)
    lo, hi = res["interval_mc"][name]
    assert (hi - lo) / 2 == pytest.approx(1.96 * res["u_F_lpu"][name], rel=0.02)
    assert lo < 1.5 < hi


def test_a4_first_order_fails_for_poorly_known_irradiance(res):
    nl = res["nonlinear"]
    x = Scene().inputs()
    assert nl["u_lpu"] == pytest.approx(reference(0, 0, u=np.array([0, 0, 0.08 * x[2], 0.08 * x[3]])), rel=1e-6)
    # second-order bias, from the Hessian
    D = x[3] - x[2]
    bias = 0.5 * (2 * x[3] * (x[0] - x[1]) / D**3 * (0.08 * x[2]) ** 2
                  + 2 * x[2] * (x[0] - x[1]) / D**3 * (0.08 * x[3]) ** 2)
    assert nl["bias_second_order"] == pytest.approx(bias, rel=1e-6)
    # Monte Carlo sees a shift of the same sign and similar size, and a wider distribution
    assert nl["mean_shift_mc"] < 0
    assert nl["mean_shift_mc"] == pytest.approx(bias, rel=0.25)
    assert nl["std_mc"] > nl["u_lpu"]
    lo, hi = nl["interval_mc"]
    assert (1.5 - lo) > (hi - 1.5), "the distribution should be skewed to the left"


def test_a5_library_agrees(res):
    assert res["u_F_punpy"]["lpu"] == pytest.approx(res["u_F_lpu"][S3], rel=1e-3)
    assert res["u_F_punpy"]["mc"] == pytest.approx(res["u_F_lpu"][S3], rel=0.02)


def test_a6_coverage(res):
    k, n = res["coverage"][S3]
    lo, hi = clopper_pearson(k, n, alpha=0.001)
    assert lo <= 0.95 <= hi, f"matched assumption should give 95 % coverage, got {k / n:.3f}"
    k, n = res["coverage"][S1]
    assert k / n > 0.999, "assuming independence should over-cover"
    k, n = res["coverage"][S2]
    assert k / n < 0.10, "assuming full correlation should badly under-cover"


def test_b_own_data_is_consistent(res):
    own = res["own"]
    assert 0.0 < own["r_c"] <= 1.0
    assert 0.0 < own["u_F"] < own["u_F_indep"], "recognising the shared error must reduce u(F)"
    if own["standin"]:
        assert own["r_c"] > 0.99
        assert own["u_rel_c_in"] == pytest.approx(0.02, rel=0.01)
