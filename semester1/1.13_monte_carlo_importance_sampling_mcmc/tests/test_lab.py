"""Checkpoints for Lab 1.13. They mark the numbers in results.json.

Two kinds of check.

* The ordinary checkpoints have tolerances that cover the run-to-run scatter of a correct implementation
  (they were set from runs of the solved notebook with other seeds), so they hold whichever order your code
  draws its random numbers in. Chains with a few dozen effective draws scatter a great deal, and the bounds
  on them are wide on purpose.
* The tests named ``*_reference_run`` compare the values quoted in the notes, the solutions and the lab's
  answer cells with the run that produced them (the solved notebook as distributed). They are skipped when
  results.json comes from a different random stream.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
L_IN, L_OUT, D, F = 62.6155, 154.2887, 0.40, 1.5
Y_J = np.array([0.08, -0.05, 0.16, -0.12, 0.10, -0.21, 0.35, -0.02])
GAIN = (L_IN + D * L_OUT) / (2 * (1 - D))                      # differential gain of Week 1.6, 103.6


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def reference_numpy(res):
    """True if the numpy parts of results.json are those of the distributed solved notebook."""
    return (res["a1"]["sd_by_n"][0] == pytest.approx(0.031666385964, rel=1e-8)
            and res["a5"]["rwm_shaped"]["ess_F"] == pytest.approx(5262.6777, rel=1e-6))


def reference_samplers(res):
    """True if the NumPyro runs of results.json are those of the distributed solved notebook."""
    return (res["a5"]["nuts"]["F_mean"] == pytest.approx(1.66031927, rel=1e-6)
            and res["a6"]["centred"]["n_divergent"] == 176 and res["a6"]["noncentred"]["n_divergent"] == 1)


# ---------------------------------------------------------------- A1

def test_a1_plain_monte_carlo(res):
    a = res["a1"]
    assert a["u_F"] == pytest.approx(0.4396, abs=5e-5) and a["beta"] == pytest.approx(3.412, abs=5e-4)
    assert a["p_rare"] == pytest.approx(3.221e-4, rel=1e-3) and a["p_common"] == pytest.approx(0.1277, abs=5e-5)
    assert a["sd_by_n"] == pytest.approx(a["sd_theory"], rel=0.15), "sd of the estimate is sqrt(p(1-p)/N)"
    assert a["slope"] == pytest.approx(-0.5, abs=0.04), "the error falls as N^(-1/2)"
    assert a["mc_rel_sd_theory"] == pytest.approx(0.557, abs=5e-4) and a["mc_frac_zero_theory"] == pytest.approx(0.040, abs=5e-4)
    assert a["mc_rel_sd"] == pytest.approx(a["mc_rel_sd_theory"], rel=0.08)
    assert a["mc_frac_zero"] == pytest.approx(a["mc_frac_zero_theory"], abs=0.015)


def test_a1_importance_sampling(res):
    a = res["a1"]
    assert a["is_mean_over_exact"] == pytest.approx(1.0, abs=0.003), "the weighted estimate is unbiased"
    assert a["is_rel_sd_theory"] == pytest.approx(0.0196, abs=5e-5)
    assert a["is_rel_sd"] == pytest.approx(a["is_rel_sd_theory"], rel=0.08)
    assert a["is_se_reported"] == pytest.approx(a["is_rel_sd_theory"], rel=0.02), "one run reports its own error correctly"
    assert 650 < a["var_reduction"] < 1000, "theory: 807"
    assert a["is_ess_over_n_theory"] == pytest.approx(8.8e-6, rel=0.005)
    assert 14 < a["is_ess_median"] < 28, "Kish ESS of the weights: about twenty of ten thousand"
    assert a["is_ess_median"] > 100 * 1e4 * a["is_ess_over_n_theory"], "and even that is far above its limit"


# ---------------------------------------------------------------- A2

def test_a2_light_tails(res):
    t = res["a2"]["tails"]
    assert t["2.0"]["ess_median"] == pytest.approx(661, rel=0.01) and t["2.0"]["within10"] > 0.98
    assert t["2.0"]["mean"] == pytest.approx(1.0, abs=0.01) and t["2.0"]["sd"] == pytest.approx(0.035, abs=0.004)
    assert t["0.8"]["ess_median"] == pytest.approx(861, rel=0.015) and t["0.8"]["within10"] == pytest.approx(0.735, abs=0.04)
    assert t["0.6"]["ess_median"] == pytest.approx(397, abs=20), "the ESS does not see the infinite variance"
    assert t["0.6"]["within10"] < 0.33 and t["0.6"]["below_truth"] > 0.70, "most runs miss the tails and come out low"
    assert 0.90 < t["0.6"]["mean"] < 0.99
    assert t["0.6"]["sd"] > 2 * t["0.8"]["sd"] > 4 * t["2.0"]["sd"]


def test_a2_dimension(res):
    d = res["a2"]["dimension"]
    assert [d[k]["theory"] for k in ("1", "10", "100")] == pytest.approx([0.9522, 0.6126, 0.00744], rel=1e-3)
    assert d["1"]["ess_frac"] == pytest.approx(d["1"]["theory"], rel=0.005)
    assert d["10"]["ess_frac"] == pytest.approx(d["10"]["theory"], rel=0.02)
    assert 0.001 < d["100"]["ess_frac"] < 0.02, "a proposal 20 % too wide in 100 dimensions keeps about 1 % of the sample"


# ---------------------------------------------------------------- A3

def test_a3_diagnostics_agree_with_arviz(res):
    for step, row in res["a3"].items():
        assert row["rhat"] == pytest.approx(row["rhat_arviz"], abs=1e-8), f"split R-hat, step {step}"
        assert row["ess_x2"] == pytest.approx(row["ess_x2_arviz"], rel=2e-3), f"effective sample size, step {step}"
        assert row["mcse_x2"] == pytest.approx(sqrt(row["var_x2"] / row["ess_x2"]), rel=1e-6)


def test_a3_step_sizes(res):
    a = res["a3"]
    assert a["0.1"]["accept"] == pytest.approx(0.88, abs=0.05) and a["1.1"]["accept"] == pytest.approx(0.28, abs=0.03)
    assert a["8.0"]["accept"] == pytest.approx(0.015, abs=0.004)
    assert max(a["0.1"]["ess_x1"], a["0.1"]["ess_x2"]) < 250, "step 0.1: high acceptance, almost no independent draws"
    assert a["0.1"]["rhat"] > 1.01 and a["0.1"]["rhat_first_500"] > 1.1
    for step in ("1.1", "8.0"):
        assert 50 < a[step]["ess_x2"] < 1200 and 100 < a[step]["ess_x1"] < 1500
        assert a[step]["rhat"] < 1.08
        assert abs(a[step]["mean_x2"]) < 5 * a[step]["mcse_x2"]
    n = 40_000
    assert a["8.0"]["ess_x1"] == pytest.approx(n * a["8.0"]["accept"] / (2 - a["8.0"]["accept"]), rel=0.6), "each acceptance is nearly an independent draw"
    assert max(row[k] for row in a.values() for k in ("ess_x1", "ess_x2")) < 0.03 * n, "no step gives more than a few effective draws per hundred"


# ---------------------------------------------------------------- A4

def test_a4_integrator(res):
    a = res["a4"]
    assert a["reverse_error"] < 1e-10, "leapfrog is reversible under a momentum flip"
    assert a["det_leapfrog"] == pytest.approx(1.0, abs=1e-6), "leapfrog preserves volume"
    assert a["det_euler"] > 100, "explicit Euler does not"
    assert a["dH_ratio"] == pytest.approx([4.14, 4.03], abs=0.03), "second order: halving the step divides the energy error by four"
    assert a["dH"]["0.1"] == pytest.approx(1.06e-3, rel=0.01)
    assert a["dH_euler"] > 100 * a["dH"]["0.025"]


def test_a4_hmc_and_divergences(res):
    good, coarse = res["a4"]["d2"]["good"], res["a4"]["d2"]["coarse"]
    assert good["accept"] > 0.97 and good["n_divergent"] <= 5 and good["rhat_x2"] < 1.03
    assert min(good["ess_x1"], good["ess_x2"]) > 250
    assert good["var_x1"] == pytest.approx(1.0, abs=0.15) and 1.6 < good["var_x2"] < 4.0, "truth 1 and 2.25"
    assert 300 < coarse["n_divergent"] < 1000, "a step of 0.3 is unstable in the arms"
    assert 0.55 < coarse["accept"] < 0.75
    assert coarse["median_abs_x1_divergent"] > 1.5 * coarse["median_abs_x1_all"], "divergent trajectories start in the arms"
    assert coarse["var_x2"] < 2.25 and coarse["var_x1"] < 1.1, "the arms are missing from the sample"
    assert good["ess_per_grad"] == pytest.approx(min(good["ess_x1"], good["ess_x2"]) / 120_000, rel=1e-6)


def test_a4_scaling_with_dimension(res):
    s = res["a4"]["scan"]
    for D_ in ("2", "20", "100"):
        assert 0.15 < s[D_]["rwm_accept"] < 0.33 and s[D_]["hmc_accept"] > 0.85 and s[D_]["hmc_rhat_max"] < 1.05
        assert s[D_]["hmc_divergent"] <= 25
    assert s["2"]["rwm_rhat_max"] < 1.25 and s["20"]["rwm_rhat_max"] > 1.15 and s["100"]["rwm_rhat_max"] > 3, "the random walk stops converging"
    assert s["100"]["rwm_ess_per_eval"] < 3e-4, "its effective sample size is at the floor of a few draws"
    ratio = {D_: s[D_]["hmc_ess_per_grad"] / s[D_]["rwm_ess_per_eval"] for D_ in s}
    assert 0.2 < ratio["2"] < 20 and ratio["20"] > 6 and ratio["100"] > 8
    assert 1.2 < s["2"]["hmc_ess_per_grad"] / s["100"]["hmc_ess_per_grad"] < 5, "HMC loses a modest factor (D^(1/4) would be 2.7)"
    assert s["100"]["hmc_var_x2"] == pytest.approx(2.25, abs=0.25) and s["20"]["hmc_var_x2"] == pytest.approx(2.25, abs=0.45)


# ---------------------------------------------------------------- A5

def test_a5_grid_reference(res):
    g = res["a5"]["grid"]
    assert (g["F_mean"], g["F_sd"]) == pytest.approx((1.688, 0.941), abs=0.002)
    assert (g["d_mean"], g["d_sd"]) == pytest.approx((0.39936, 0.00351), abs=2e-5)
    assert g["corr"] == pytest.approx(-0.892, abs=0.001)
    assert (g["F_q025"], g["F_q50"], g["F_q975"]) == pytest.approx((0.144, 1.621, 3.684), abs=0.003)
    assert g["p_d_above"] == pytest.approx(0.018, abs=5e-4) and g["p_F_below_half"] == pytest.approx(0.105, abs=0.001)
    assert res["a5"]["dFdd"] == pytest.approx(-254.65, abs=0.01) and res["a5"]["d_bound"] == pytest.approx(0.4058, abs=5e-5)
    assert g["d_sd"] / 0.004 == pytest.approx(0.877, abs=0.002), "positivity of F narrows the prior of d"


def test_a5_importance_sampling_and_metropolis(res):
    a, g = res["a5"], res["a5"]["grid"]
    assert a["is_prior"]["ess"] == pytest.approx(2780, rel=0.06) and a["is_prior"]["F_mean"] == pytest.approx(g["F_mean"], abs=0.06)
    assert a["is_linear"]["ess"] == pytest.approx(18_250, rel=0.01) and a["is_linear"]["F_mean"] == pytest.approx(g["F_mean"], abs=0.025)
    assert a["is_linear"]["frac_zero_weight"] == pytest.approx(0.088, abs=0.008), "the linearised Gaussian puts 8.8 % at F < 0"
    iso, shaped = a["rwm_isotropic"], a["rwm_shaped"]
    assert iso["rhat_F"] > 2 and iso["ess_F"] < 20, "an isotropic step cannot travel along the ridge"
    assert shaped["rhat_F"] < 1.01 and 4000 < shaped["ess_F"] < 7000
    assert shaped["accept"] == pytest.approx(0.32, abs=0.03)
    assert shaped["F_mean"] == pytest.approx(g["F_mean"], abs=0.06) and shaped["F_sd"] == pytest.approx(g["F_sd"], abs=0.05)


def test_a5_nuts(res):
    n, g = res["a5"]["nuts"], res["a5"]["grid"]
    assert n["mcse_F"] == pytest.approx(n["F_sd"] / sqrt(n["ess_mean_F"]), rel=1e-6)
    assert abs(n["F_mean"] - g["F_mean"]) < 4 * n["mcse_F"], "NUTS agrees with the grid within its Monte Carlo error"
    assert n["F_sd"] == pytest.approx(g["F_sd"], abs=0.08)
    assert n["d_mean"] == pytest.approx(g["d_mean"], abs=4e-4) and n["d_sd"] == pytest.approx(g["d_sd"], abs=3e-4)
    assert n["corr"] == pytest.approx(g["corr"], abs=0.025) and n["p_F_below_half"] == pytest.approx(g["p_F_below_half"], abs=0.04)
    assert n["rhat_F"] < 1.02 and abs(n["rhat_split_F"] - n["rhat_F"]) < 0.01
    assert 250 < n["ess_mean_F"] < 1500 and 0.5 < n["ess_bulk_F"] / n["ess_mean_F"] < 2
    assert n["n_divergent"] <= 20 and 8 < n["mean_steps"] < 40


# ---------------------------------------------------------------- A6

def test_a6_grid_reference(res):
    g = res["a6"]["grid"]
    assert (g["tau_median"], g["tau_mean"], g["tau_q95"]) == pytest.approx((0.0730, 0.0916, 0.2399), abs=3e-4)
    assert (g["p_tau_below_001"], g["p_tau_below_002"]) == pytest.approx((0.0739, 0.1471), abs=5e-4)
    assert (g["pred_sd"], g["mu_sd"]) == pytest.approx((0.1391, 0.0705), abs=3e-4)


def test_a6_funnel(res):
    g, cen, non = res["a6"]["grid"], res["a6"]["centred"], res["a6"]["noncentred"]
    assert cen["n_divergent"] > 30 and non["n_divergent"] < 0.25 * cen["n_divergent"]
    assert cen["p_tau_below_001"] < 0.02, "the centred run does not reach the neck of the funnel"
    assert cen["min_log_tau"] > -6 and non["min_log_tau"] < -7
    assert non["p_tau_below_001"] == pytest.approx(g["p_tau_below_001"], abs=0.035)
    assert non["tau_median"] == pytest.approx(g["tau_median"], abs=0.012) and non["tau_q95"] == pytest.approx(g["tau_q95"], abs=0.03)
    assert non["pred_sd"] == pytest.approx(g["pred_sd"], rel=0.1)
    assert non["rhat_log_tau"] < 1.015 and non["ess_log_tau"] > 2 * cen["ess_log_tau"]
    assert len(non["theta_mean"]) == 8 and np.max(np.abs(non["theta_mean"])) < 0.15 < np.max(np.abs(Y_J)), "the session values are shrunk"
    assert non["theta_sd"][0] < non["theta_sd"][6]


# ---------------------------------------------------------------- Part B

def test_b_own_sessions(res):
    own = res["own"]
    assert own["u_ratio"] > 0 and own["n_sessions"] >= 0
    if "skipped" in own:
        assert own["n_sessions"] < 2
        return
    g = own["grid"]
    assert len(own["y"]) == len(own["s"]) == own["n_sessions"] and min(own["s"]) >= own["u_ratio"]
    assert abs(sum(own["y"])) < 1e-6 * max(1.0, max(map(abs, own["y"]))) * len(own["y"]) + 1e-9, "deviations are taken from the mean over entries"
    assert 0 < g["tau_median"] < g["tau_q95"] and g["pred_sd"] > 0
    for label in ("marginal", "noncentred"):
        r = own[label]
        assert 0 < r["tau_median"] < r["tau_q95"] and 0 <= r["p_tau_below_001"] <= r["p_tau_below_002"] <= 1
        assert len(r["theta_mean"]) == own["n_sessions"] and r["n_divergent"] >= 0
    assert own["pred_sd_of_F"] == pytest.approx(own["marginal"]["pred_sd"] / 100 * GAIN, rel=1e-6)
    if own["standin"]:
        m, non = own["marginal"], own["noncentred"]
        assert own["n_sessions"] == 3 and own["scatter"] == pytest.approx(0.0049, abs=0.0003)
        assert own["s"] == pytest.approx([0.0502, 0.0501, 0.0501], abs=1e-4)
        assert (g["tau_median"], g["tau_q95"], g["pred_sd"]) == pytest.approx((0.0446, 0.2892, 0.1582), abs=5e-4)
        assert g["pred_sd"] > 0.145 and g["pred_sd"] / own["scatter"] == pytest.approx(32, abs=2), "three agreeing entries do not bound tau"
        assert m["tau_q95"] == pytest.approx(g["tau_q95"], rel=0.15) and m["pred_sd"] == pytest.approx(g["pred_sd"], rel=0.12)
        assert m["tau_median"] == pytest.approx(g["tau_median"], abs=0.006)
        assert m["n_divergent"] <= 40 and m["rhat_log_tau"] < 1.02
        assert non["pred_sd"] < g["pred_sd"], "the non-centred form is short in the upper tail of tau"
        assert np.max(np.abs(m["theta_mean"])) < np.max(np.abs(own["y"])) and m["theta_sd"] == pytest.approx([0.040] * 3, abs=0.004)


# ---------------------------------------------------------------- the values quoted in the text

def test_quoted_values_numpy_reference_run(res):
    """Numbers quoted in the lab's answer cells, the notes and the solutions, from the numpy parts."""
    if not reference_numpy(res):
        pytest.skip("results.json is not from the reference random stream; the quoted values are those of the distributed solution")
    a1, a2, a3, a4, a5 = (res[k] for k in ("a1", "a2", "a3", "a4", "a5"))
    # A1: "some 800 times better", "about twenty", "too favourable by a factor of two hundred"
    assert a1["var_reduction"] == pytest.approx(858, abs=1) and a1["is_ess_median"] == pytest.approx(19.4, abs=0.1)
    assert a1["is_ess_median"] / (1e4 * a1["is_ess_over_n_theory"]) == pytest.approx(220, abs=5)
    assert a1["mc_rel_sd"] == pytest.approx(0.563, abs=5e-4) and a1["mc_frac_zero"] == pytest.approx(0.0395, abs=1e-4)
    # A2: "around 400 of 1000", "three runs in four", "about 6 % low", "loses 99 %"
    t = a2["tails"]["0.6"]
    assert t["ess_median"] == pytest.approx(392, abs=1) and t["within10"] == pytest.approx(0.26, abs=0.005)
    assert t["below_truth"] == pytest.approx(0.75, abs=0.005) and 1 - t["mean"] == pytest.approx(0.06, abs=0.005)
    assert a2["dimension"]["100"]["ess_frac"] == pytest.approx(0.008, abs=5e-4)
    # A3
    s01, s11, s8 = a3["0.1"], a3["1.1"], a3["8.0"]
    assert s01["accept"] == pytest.approx(0.89, abs=0.005) and s01["rhat"] == pytest.approx(1.02, abs=0.005)
    assert s01["var_x2"] / 2.25 == pytest.approx(1 / 3, abs=0.01) and s01["ess_x1"] == pytest.approx(44, abs=0.5)
    assert sorted(round(r["rhat_first_500"], 1) for r in a3.values()) == [1.3, 1.4, 1.8]
    assert s11["accept"] == pytest.approx(0.28, abs=0.005) and (s11["ess_x2"], s11["ess_x1"]) == pytest.approx((186, 357), abs=1)
    assert 40_000 * s8["accept"] / (2 - s8["accept"]) == pytest.approx(300, abs=2)
    assert (s8["ess_x2"], s8["ess_x1"]) == pytest.approx((239, 325), abs=1)
    assert min(s8["ess_x1"], s8["ess_x2"]) > min(s11["ess_x1"], s11["ess_x2"]), "step 8 is no worse than step 1.1 in this run"
    assert max(r[k] for r in a3.values() for k in ("ess_x1", "ess_x2")) < 400, "below one effective draw per hundred"
    assert (s11["var_x2"], s11["mean_x2"], s11["mcse_x2"]) == pytest.approx((2.77, 0.054, 0.122), abs=0.005)
    # A4: divergences
    good, coarse = a4["d2"]["good"], a4["d2"]["coarse"]
    assert good["n_divergent"] == 0 and coarse["n_divergent"] == 515
    assert coarse["rhat_x2"] == pytest.approx(1.007, abs=5e-4) and (coarse["ess_x1"], coarse["ess_x2"]) == pytest.approx((552, 513), abs=1)
    assert (coarse["var_x1"], coarse["var_x2"]) == pytest.approx((0.77, 1.00), abs=0.005)
    assert coarse["median_abs_x1_divergent"] / coarse["median_abs_x1_all"] == pytest.approx(2.0, abs=0.05)
    # A4: dimension
    s = a4["scan"]
    assert s["2"]["hmc_ess_per_grad"] / s["2"]["rwm_ess_per_eval"] == pytest.approx(1.4, abs=0.05)
    assert s["20"]["rwm_rhat_max"] == pytest.approx(1.3, abs=0.05) and s["100"]["rwm_rhat_max"] == pytest.approx(5.5, abs=0.05)
    assert s["100"]["rwm_ess_per_eval"] * 20_000 == pytest.approx(4.2, abs=0.1)
    assert s["2"]["hmc_ess_per_grad"] / s["100"]["hmc_ess_per_grad"] == pytest.approx(2.4, abs=0.05)
    assert s["2"]["hmc_accept"] == pytest.approx(0.99, abs=0.005)
    # A5: "nine draws in ten effective", "one in eight", "9 % of draws beyond the boundary"
    assert a5["is_prior"]["ess"] == pytest.approx(2783, abs=1) and a5["is_linear"]["ess"] / 20_000 == pytest.approx(0.91, abs=0.005)
    assert a5["is_linear"]["frac_zero_weight"] == pytest.approx(0.088, abs=5e-4)
    assert a5["rwm_shaped"]["ess_F"] / 40_000 == pytest.approx(1 / 8, abs=0.01) and a5["rwm_isotropic"]["rhat_F"] == pytest.approx(6.3, abs=0.05)


def test_quoted_values_samplers_reference_run(res):
    """Numbers quoted from the NumPyro runs: notes section 8, problem P5(c), and the answer cells of A5, A6 and Part B."""
    if not reference_samplers(res):
        pytest.skip("results.json is not from the reference sampler runs; the quoted values are those of the distributed solution")
    n, g = res["a5"]["nuts"], res["a5"]["grid"]
    assert (n["F_mean"], n["F_sd"]) == pytest.approx((1.66, 0.97), abs=0.005) and n["ess_mean_F"] == pytest.approx(447, abs=0.5)
    assert n["mcse_F"] == pytest.approx(0.046, abs=5e-4) and (g["F_mean"] - n["F_mean"]) / n["mcse_F"] == pytest.approx(0.6, abs=0.05)
    assert n["ess_bulk_F"] == pytest.approx(508, abs=1) and n["mean_steps"] == pytest.approx(15.5, abs=0.05) and n["n_divergent"] == 2
    assert n["rhat_F"] == pytest.approx(1.007, abs=5e-4) and n["rhat_split_F"] == pytest.approx(1.007, abs=5e-4)
    cen, non, g8 = res["a6"]["centred"], res["a6"]["noncentred"], res["a6"]["grid"]
    assert cen["n_divergent"] == 176 and cen["p_tau_below_001"] == 0.0 and g8["p_tau_below_001"] == pytest.approx(0.074, abs=5e-4)
    assert cen["min_log_tau"] == pytest.approx(-4.5, abs=0.05) and cen["rhat_log_tau"] == pytest.approx(1.05, abs=0.005)
    assert cen["ess_log_tau"] == pytest.approx(92, abs=0.5)
    assert non["n_divergent"] == 1 and non["min_log_tau"] < -8 and non["ess_log_tau"] == pytest.approx(1585, abs=1)
    assert np.mean(np.abs(cen["theta_mean"])) > np.mean(np.abs(non["theta_mean"])), "the centred run shrinks the sessions too little"
    own = res["own"]
    if own["standin"]:
        m, nc, go = own["marginal"], own["noncentred"], own["grid"]
        assert m["n_divergent"] == 0 and nc["n_divergent"] == 42
        assert (nc["tau_q95"], go["tau_q95"]) == pytest.approx((0.24, 0.29), abs=0.005)
        assert (nc["pred_sd"], go["pred_sd"], m["pred_sd"]) == pytest.approx((0.13, 0.16, 0.16), abs=0.005)
        assert own["pred_sd_of_F"] == pytest.approx(0.164, abs=5e-4) and own["pred_sd_of_F"] / F == pytest.approx(0.11, abs=0.005)
        assert m["tau_q95"] == pytest.approx(0.3, abs=0.01)
