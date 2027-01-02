"""Checkpoints for Lab 3.4. They mark the numbers in results.json.

Identities (Jacobian, weight space against function space, the kernels evaluated on the fixed data) are checked
tightly. Everything that depends on random draws or on a training run is checked with bands: the seeds are
fixed, but optimiser trajectories and random streams can differ between machines and library versions, and the
bands were set from runs with other seeds. Fifty networks determine a standard deviation to about 10 %.
"""
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SIGMA = 0.2
WIDTHS = ("16", "64", "256", "1024", "4096")
LAZY = ("64", "256", "1024", "4096")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_first_checkpoint_jacobian_and_glm(res):
    a = res["a1"]
    assert a["P"] == 150
    assert a["jac_err"] < 1e-10, "the Jacobian by hand must equal automatic differentiation"
    assert a["grad_max"] < 1e-5, "the MAP must be a stationary point"
    assert a["mean_shift"] < 1e-4, "the linearised model's posterior mean is theta_hat"
    assert a["ws_fs_diff"] < 1e-9, "weight space and function space give the same variance"
    assert a["rmse_map"] == pytest.approx(0.156, abs=0.004)
    assert a["gamma"] == pytest.approx(3.9, abs=0.15)
    assert 140 <= a["n_prior_directions"] <= 146, "at least P - N directions keep the prior variance; here all but about six"
    assert a["sd_train"] == pytest.approx(0.087, abs=0.004) and a["sd_train"] < SIGMA
    assert 0.18 < a["sd_gap"] < 0.28 and 0.55 < a["sd_out"] < 0.80
    assert a["sd_train"] < a["sd_gap"] < a["sd_out"], "the band widens in the gap and more outside the data"
    assert 15 < a["norm2_map"] < 25


def test_a2_linearised_against_sampled(res):
    a, a1 = res["a2"], res["a1"]
    assert a["rmse_train_glm"] == pytest.approx(a["rmse_train_map"], abs=0.005)
    assert a["sd_train_glm"] == pytest.approx(a1["sd_train"], rel=0.05), "4000 draws reproduce the analytic GLM sd"
    assert 0.33 < a["rmse_train_sampled"] < 0.50 and a["rmse_train_sampled"] > 2 * a["rmse_train_map"], "the sampled predictive under-fits"
    assert a["sd_train_sampled"] == pytest.approx(1.65, abs=0.10)
    assert a["sd_train_sampled"] == pytest.approx(a["sd_train_prior"], rel=0.15), "it has nearly the width of the prior"
    assert a["sd_train_prior"] == pytest.approx(1.690, abs=0.06)
    assert a["sd_train_sampled"] > 10 * a["sd_train_glm"]
    assert a["sd_gap_sampled"] > 3 * a1["sd_gap"] and a["sd_out_sampled"] > 2 * a1["sd_out"]
    assert a["log_score_oracle"] == pytest.approx(0.2473, abs=0.001)
    assert a["log_score_sampled"] < a["log_score_glm"] - 1.0 and a["log_score_glm"] < a["log_score_oracle"]
    assert -0.05 < a["log_score_glm"] < 0.15


def test_a2_shrunk_draws(res):
    a, a1 = res["a2"], res["a1"]
    s = a["shrunk"]
    errs = [s[t]["lin_err"] for t in ("1.0", "0.5", "0.25", "0.125", "0.0625")]
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:]))
    assert errs[0] == pytest.approx(1.69, abs=0.12) and errs[0] > 10 * a1["sd_train"]
    assert 1.5 < a["exponent_small_t"] < 2.1, "second order only for very small draws"
    assert errs[0] / errs[1] < 3, "far from second order at the posterior's own width"
    assert 0.004 < a["t_equal"] < 0.02
    assert s["0.0625"]["rmse_train"] == pytest.approx(a["rmse_train_map"], abs=0.03), "shrunk sixteen-fold, the mean fits again"
    assert s["0.0625"]["sd_out"] < 0.15 * a1["sd_out"], "and the spread outside the data is gone"


def test_a3_nngp_prior(res):
    a = res["a3"]
    assert a["cov_rel_err"]["erf"] < 0.03 and a["cov_rel_err"]["relu"] < 0.03, "three hidden units already have the kernel as covariance"
    for m, tol in (("1", 2.5), ("4", 0.6), ("16", 0.15), ("64", 0.06)):
        assert a["kurtosis"][m] == pytest.approx(15 / int(m), abs=tol), "excess kurtosis 15 / m"
    assert a["prior_sd_train"] == pytest.approx(1.6903, abs=0.001)


def test_a4_tangent_kernel_against_width(res):
    a = res["a4"]
    for act in ("relu", "erf"):
        e = a["err"][act]
        assert e["16"] > e["256"] > e["4096"]
        assert e["16"] > 0.25 and e["4096"] < 0.08
        assert -0.65 < a["slope"][act] < -0.38, "fluctuations of order m^(-1/2)"
        assert a["err_of_mean_16"][act] < 0.06 and a["err_of_mean_16"][act] < e["16"] / 5, "the expectation is exact at every width"


def test_a5_lazy_training(res):
    a = res["a5"]
    for m in LAZY:
        assert 1.5 < a[m]["moved2"] < 4.5, "the weights move by a distance that does not grow with the width"
        assert a[m]["grad_max"] < 2e-4
    for key in ("kernel_change", "lin_err", "glm_sd_dev"):
        assert a["64"][key] > a["1024"][key] > a["4096"][key]
        assert a["slope_" + key] < -0.3
    assert 0.10 < a["64"]["lin_err"] < 0.30 and a["4096"]["lin_err"] < 0.03
    assert a["64"]["kernel_change"] > 0.1 and a["4096"]["kernel_change"] < 0.01
    assert a["4096"]["glm_sd_dev"] < 0.05, "the GLM band of a wide trained network is the NTK-GP band"


def test_a6_kernels_on_the_data(res):
    a = res["a6"]
    for key, ntk, nngp, plain in (("sd_gap", 1.0754, 0.5262, 0.4809), ("sd_out", 2.2509, 0.4096, 0.2980), ("sd_data", 0.1254, 0.0899, 0.01018)):
        assert a[key]["ntk"] == pytest.approx(ntk, abs=1e-3) and a[key]["nngp"] == pytest.approx(nngp, abs=1e-3)
        assert a[key]["plain_theory"] == pytest.approx(plain, abs=1e-3)
    assert a["partial_theory"]["noise_only"] == pytest.approx([0.6074, 0.7241, 0.1173], abs=1e-3)
    assert a["partial_theory"]["function_only"] == pytest.approx([1.0094, 2.1520, 0.0450], abs=1e-3)
    assert a["mean_gap"]["ntk"] == pytest.approx(-0.178, abs=1e-3) and a["mean_gap"]["nngp"] == pytest.approx(0.294, abs=1e-3)
    assert a["log_score"]["ntk"] == pytest.approx(-0.163, abs=2e-3) and a["log_score"]["nngp"] == pytest.approx(-0.024, abs=2e-3)


def test_a6_ensembles(res):
    a = res["a6"]
    assert a["grad_max"] < 2e-4
    for key in ("sd_gap", "sd_out", "sd_data"):
        assert a[key]["plain"] == pytest.approx(a[key]["plain_theory"], rel=0.35), "the plain ensemble follows Result 5(c)"
        assert a[key]["randomised"] == pytest.approx(a[key]["ntk"], rel=0.35), "the randomised-prior ensemble follows the NTK-GP posterior"
        assert a[key]["plain"] < 0.7 * a[key]["ntk"]
    assert a["sd_data"]["plain"] < 0.2 * a["sd_data"]["ntk"], "members agree at the data far better than the function is known"
    assert 0.75 < a["ratio_plain_to_theory"] < 1.30
    assert a["ratio_plain_to_ntk"] < 0.30
    assert 0.80 < a["ratio_randomised_to_ntk"] < 1.20
    assert a["z_mean_plain"] < 2.5 and a["z_mean_randomised"] < 2.5, "both ensemble means are the NTK-GP posterior mean"
    assert abs(a["mean_gap"]["plain"] - a["mean_gap"]["ntk"]) < 0.35 and abs(a["mean_gap"]["randomised"] - a["mean_gap"]["ntk"]) < 0.6
    assert -1.0 < a["log_score"]["plain"] < 0.25 and -1.0 < a["log_score"]["randomised"] < 0.25


def test_b_torch_func(res):
    b = res["b"]
    assert b["jac_err_small"] < 1e-10 and b["P"] == 1153
    assert 0.10 < b["rmse_map"] < 0.17 and 3 < b["gamma"] < 8
    assert b["shift_over_sd"] < 0.3, "Adam stopped close enough to a stationary point"
    assert 0.07 < b["sd_train_glm"] < 0.13 and b["sd_train_glm"] < SIGMA
    assert b["sd_train_glm_from_draws"] == pytest.approx(b["sd_train_glm"], rel=0.06), "weight draws without a P x P matrix have the right covariance"
    assert b["sd_train_glm"] < b["sd_gap"] < b["sd_out"]
    assert b["sd_train_sampled"] > 2.0 and b["rmse_train_sampled"] > 2 * b["rmse_map"]
    assert b["log_score_sampled"] < b["log_score_glm"] - 1.0
    assert b["mean_square_weight"] < 0.1, "the trained weights are far smaller than the prior variance of 1"


def test_runtime(res):
    assert res["runtime_s"] < 180
