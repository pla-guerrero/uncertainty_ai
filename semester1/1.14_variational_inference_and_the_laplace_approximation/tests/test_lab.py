"""Checkpoints for Lab 1.14. They mark the numbers in results.json.

Deterministic results (grids, quadrature, optimisers) are held to tight tolerances. Results of stochastic fits
(SVI, NUTS, draws from a fitted approximation) are held to tolerances of several Monte Carlo standard errors.
The reference values of the mean-field optimum are derived without sampling noise in test_solutions.py.
"""
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
RHO = -0.912396                                              # correlation of offset and gain, Week 1.9
LOGZ = -3.458087                                             # exact log evidence of the eight simulated sessions
MF_OPT = dict(tau=0.597, mu=0.768, theta=[0.941, 1.026, 0.863, 0.942, 0.942, 0.992, 0.979, 0.969], gap=0.845)


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_mean_field_on_the_line(res):
    a = res["a1"]
    assert a["rho"] == pytest.approx(RHO, abs=1e-5)
    assert a["var_ratio"] == pytest.approx([1 - RHO**2] * 2, rel=1e-5), "conditional over marginal variance is 1 - rho^2"
    assert a["sd_ratio"] == pytest.approx([0.409] * 2, abs=0.001)
    assert a["var_mf"] == pytest.approx([206.4, 0.01852], rel=1e-3)
    assert a["mean_error_final"] < 1e-6, "the means converge to the true means"
    assert a["contraction"] == pytest.approx(RHO**2, abs=1e-3) and a["sweeps_to_1pct"] == 29


def test_a1_two_directions(res):
    a = res["a1"]
    assert a["sd_reverse"] == pytest.approx([sqrt(1 - RHO**2)] * 2, rel=1e-3), "KL(q||p): conditional widths"
    assert a["sd_forward"] == pytest.approx([1.0, 1.0], rel=1e-3), "KL(p||q): marginal widths"
    assert a["kl_reverse"] == pytest.approx(-0.5 * log(1 - RHO**2), abs=1e-5)
    assert a["kl_forward"] == pytest.approx(a["kl_reverse"], abs=1e-5) and a["kl_reverse"] == pytest.approx(0.893, abs=0.001)


def test_a1_derived_quantity(res):
    a = res["a1"]
    assert a["u_L_exact"] == pytest.approx(0.000471, abs=2e-6)
    assert a["u_L_mf"] == pytest.approx(0.000647, abs=2e-6)
    assert a["u_L_marginals"] == pytest.approx(0.00158, abs=1e-5)
    assert a["u_L_exact"] < a["u_L_mf"] < a["u_L_marginals"], "too narrow in each parameter, too wide in the radiance"
    assert a["u_L_mf"] / a["u_L_exact"] == pytest.approx(1.37, abs=0.01)
    assert a["var_ratio_centred"] == pytest.approx([0.961] * 2, abs=0.001), "centring the levels nearly removes the error"


def test_a2_laplace(res):
    a = res["a2"]
    assert a["check_corr"] == pytest.approx(RHO, abs=1e-4) and abs(a["check_logz"]) < 1e-4, "Laplace is exact on a normal target"
    ex, lt, ll = a["exact"], a["laplace_tau"], a["laplace_log"]
    assert (ex["mean"], ex["sd"], ex["q95"]) == pytest.approx((0.2207, 0.1123, 0.4254), abs=3e-4)
    assert ex["logz"] == pytest.approx(LOGZ, abs=1e-4)
    assert (lt["mode"], lt["sd"], lt["q95"]) == pytest.approx((0.1819, 0.0851, 0.3219), abs=3e-4)
    assert lt["mode"] == pytest.approx(ex["mode"], abs=1e-3)
    assert lt["mass_below_zero"] == pytest.approx(0.0163, abs=0.0005)
    assert np.exp(lt["logz"] - ex["logz"]) == pytest.approx(0.893, abs=0.002)
    assert (ll["mode"], ll["sd_phi"], ll["q95"]) == pytest.approx((0.2215, 0.4264, 0.4466), abs=3e-4)
    assert np.exp(ll["logz"] - ex["logz"]) == pytest.approx(0.901, abs=0.002)
    assert ll["mode"] > lt["mode"] + 0.03, "the mode depends on the coordinates"
    assert lt["q95"] < ex["q95"] < ll["q95"]
    assert abs(ll["q95"] - ex["q95"]) < abs(lt["q95"] - ex["q95"]) / 4


def test_a3_reparametrisation_fit(res):
    a = res["a3"]
    assert (a["m"], a["s"]) == pytest.approx((-1.5984, 0.4853), abs=5e-4)
    assert a["m_sgd"] == pytest.approx(a["m"], abs=0.03) and a["s_sgd"] == pytest.approx(a["s"], rel=0.06), "the stochastic run finds the optimum"
    assert a["gap"] == pytest.approx(0.0403, abs=5e-4) and a["elbo"] == pytest.approx(LOGZ - a["gap"], abs=1e-4)
    assert a["tau"]["q95"] == pytest.approx(0.4493, abs=5e-4)
    assert (a["exact_mean_phi"], a["exact_sd_phi"]) == pytest.approx((-1.6676, 0.6482), abs=5e-4)
    assert a["sd_ratio_phi"] == pytest.approx(0.749, abs=0.002)


def test_a3_three_forms(res):
    a = res["a3"]
    assert a["form1"] == pytest.approx(a["form2"], abs=1e-6) and a["form2"] == pytest.approx(a["form3"], abs=1e-6)
    assert a["form3"] == pytest.approx(a["elbo"], abs=1e-5), "grid and Gauss-Hermite quadrature agree"
    assert a["kl_post"] == pytest.approx(a["gap"], abs=1e-5) and a["kl_post"] > 0
    assert a["expected_log_lik"] - a["kl_prior"] == pytest.approx(a["form2"], abs=1e-9)
    assert (a["expected_log_lik"], a["kl_prior"]) == pytest.approx((-2.9324, 0.5660), abs=5e-4)


def test_a3_three_normals(res):
    t = res["a3"]["three_normals"]
    assert t["laplace"]["s"] < t["reverse"]["s"] < t["forward"]["s"]
    assert (t["laplace"]["s"], t["reverse"]["s"], t["forward"]["s"]) == pytest.approx((0.426, 0.485, 0.648), abs=0.001)
    assert t["reverse"]["kl_reverse"] < min(t["laplace"]["kl_reverse"], t["forward"]["kl_reverse"]), "each optimum wins on its own divergence"
    assert t["forward"]["kl_forward"] < min(t["laplace"]["kl_forward"], t["reverse"]["kl_forward"])
    assert (t["laplace"]["kl_forward"], t["reverse"]["kl_forward"], t["forward"]["kl_forward"]) == pytest.approx((0.468, 0.273, 0.160), abs=0.002)
    assert (t["laplace"]["kl_reverse"], t["reverse"]["kl_reverse"], t["forward"]["kl_reverse"]) == pytest.approx((0.0634, 0.0403, 0.1160), abs=0.001)
    assert (t["laplace"]["q95"], t["reverse"]["q95"], t["forward"]["q95"]) == pytest.approx((0.447, 0.449, 0.548), abs=0.001)
    exact_q95 = res["a2"]["exact"]["q95"]
    assert abs(t["forward"]["q95"] - exact_q95) > 4 * abs(t["reverse"]["q95"] - exact_q95), "the right variance of log tau, the worst upper quantile of tau"


def test_a3_flexible_family_and_gradients(res):
    a = res["a3"]
    f = a["flow"]
    assert f["gap"] == pytest.approx(0.0118, abs=5e-4) and 0 < f["gap"] < a["gap"] / 3
    assert f["tau"]["q95"] == pytest.approx(0.4219, abs=1e-3)
    assert abs(f["tau"]["q95"] - 0.4254) < abs(a["tau"]["q95"] - 0.4254) / 4
    assert f["a"] < 0 and f["b"] < 1, "skewed towards small tau, heavier tails"
    # 200 000 draws: the standard error of the score-function mean is 15.2 / sqrt(200 000) = 0.034
    assert a["grad_rep_mean"] == pytest.approx(-5.02, abs=0.04) and a["grad_score_mean"] == pytest.approx(a["grad_rep_mean"], abs=0.15)
    assert a["grad_rep_sd"] == pytest.approx(3.56, rel=0.03) and a["grad_score_sd"] == pytest.approx(15.2, rel=0.03)
    assert a["grad_var_ratio"] == pytest.approx(18.0, rel=0.06)


def test_a4_exact_and_nuts(res):
    a = res["a4"]
    ex, nuts = a["exact"], a["nuts"]
    assert (ex["sd_mu"], ex["sd_tau"], ex["mean_tau"], ex["q95_tau"], ex["sd_new"]) == pytest.approx((0.1066, 0.1123, 0.2207, 0.4254, 0.2696), abs=3e-4)
    assert ex["logz"] == pytest.approx(LOGZ, abs=1e-4)
    assert ex["sd_theta"] == pytest.approx([0.0976, 0.0895, 0.1461, 0.1338, 0.1609, 0.1527, 0.1876, 0.1895], abs=3e-4)
    assert not nuts["centred"] and nuts["divergences"] <= 5, "noisy sessions: non-centred coordinates, no trouble in the funnel"
    # one chain of 4000 correlated draws: a few percent on a standard deviation
    for key, tol in (("mu", 0.10), ("tau", 0.10), ("theta", 0.04), ("new", 0.05), ("mean_tau", 0.06), ("q95_tau", 0.06)):
        assert nuts["ratio"][key] == pytest.approx(1.0, abs=tol), f"NUTS against the exact value: {key}"


def test_a4_variational_families(res):
    a = res["a4"]
    ex, mf, mvn = a["exact"], a["normal"], a["mvn"]
    # mean-field: the stochastic fit against the exact optimum of the family
    assert mf["ratio"]["tau"] == pytest.approx(MF_OPT["tau"], abs=0.03), "about 0.60 of the spread of tau"
    assert mf["ratio"]["mu"] == pytest.approx(MF_OPT["mu"], abs=0.03)
    assert np.array(mf["sd_theta"]) / np.array(ex["sd_theta"]) == pytest.approx(MF_OPT["theta"], abs=0.03)
    assert mf["ratio"]["theta"] == pytest.approx(0.96, abs=0.02) and mf["ratio"]["theta_min"] == pytest.approx(0.87, abs=0.03)
    assert mf["ratio"]["theta_max"] == pytest.approx(1.03, abs=0.03)
    assert MF_OPT["gap"] - 0.03 < ex["logz"] - mf["elbo"] < MF_OPT["gap"] + 0.12, "the fitted ELBO cannot beat the optimum of the family"
    # full covariance: repairs mu, not tau
    assert mvn["ratio"]["mu"] == pytest.approx(0.90, abs=0.03) and mvn["ratio"]["tau"] == pytest.approx(0.66, abs=0.03)
    assert mvn["ratio"]["mu"] > mf["ratio"]["mu"] + 0.08 and mvn["ratio"]["tau"] < 0.72
    assert mf["elbo"] < mvn["elbo"] < ex["logz"] and 0.39 < ex["logz"] - mvn["elbo"] < 0.56
    # compensation of errors in the predictive standard deviation of the next session
    for g in (mf, mvn):
        assert g["ratio"]["new"] == pytest.approx(1.0, abs=0.04) and g["ratio"]["q95_tau"] == pytest.approx(0.89, abs=0.03)
    assert mf["ratio"]["mean_tau"] == pytest.approx(1.16, abs=0.03) and mvn["ratio"]["mean_tau"] == pytest.approx(1.08, abs=0.03)


def test_a4_laplace_on_the_joint(res):
    a = res["a4"]
    lap = a["laplace_full"]
    assert lap["mode_tau"] == pytest.approx(0.677, abs=0.002) and lap["mode_eta_rms"] == pytest.approx(0.32, abs=0.01)
    assert lap["evidence_ratio"] == pytest.approx(0.0246, rel=0.02), "forty times too small"
    # 20 000 draws from the fitted normal
    assert lap["ratio"]["tau"] == pytest.approx(3.1, rel=0.05) and lap["ratio"]["mu"] == pytest.approx(2.26, rel=0.03)
    assert lap["ratio"]["mean_tau"] == pytest.approx(3.4, rel=0.04)
    assert a["ridge_step"] == pytest.approx(7 * log(10), abs=0.01), "centred joint density grows like tau^-7: no mode"
    assert a["centred_ridge"][0] < a["centred_ridge"][1] < a["centred_ridge"][2]
    assert a["laplace_marginal_evidence_ratio"] == pytest.approx(0.901, abs=0.002)


def test_b_own_camera(res):
    own = res["own"]
    if not own["available"]:
        pytest.skip("no exposure series or calibration levels with two points and two frames each")
    assert own["configs"], "no regime was fitted"
    for label, c in own["configs"].items():
        fits, b = c["fits"], c["budget"]
        assert 0 <= c["B"] <= 1 and c["s"] > 0 and c["tau_mom"] >= 0
        assert c["predicted"]["centred"] ** 2 + c["predicted"]["noncentred"] ** 2 == pytest.approx(1.0)
        assert set(fits) == {"exact", "nuts", "normal", "normal_nc"}
        assert fits["exact"]["sd_mu"] > 0 and fits["exact"]["sd_tau"] > 0 and min(fits["exact"]["sd_theta"]) > 0
        for name in ("normal", "normal_nc"):
            assert fits[name]["elbo"] < fits["exact"]["logz"] + 0.5, "an ELBO is below the log evidence (up to its Monte Carlo error)"
        assert b["u_d"] == pytest.approx(sqrt(2) * b["u_flat"]) and b["u_F"] == pytest.approx(103.61 * b["u_d"] / 100)
        assert b["meets_requirement"] == (b["u_d"] <= 0.145)
    if own["standin"]:
        assert set(own["configs"]) == {"all", "three", "two"}
        c_all, c3, c2 = (own["configs"][k] for k in ("all", "three", "two"))
        assert (c_all["B"], c3["B"], c2["B"]) == pytest.approx((0.005, 0.283, 0.725), abs=0.003)
        for c in (c_all, c3, c2):
            for key, tol in (("mu", 0.08), ("tau", 0.08), ("theta", 0.03), ("new", 0.04)):
                assert c["fits"]["nuts"]["ratio"][key] == pytest.approx(1.0, abs=tol), "NUTS agrees with the exact column"
        ratio = lambda c, guide, key="mu": c["fits"][guide]["ratio"][key]
        # B near 0: the model's own coordinates are nearly a product; the non-centred product fails as predicted
        assert ratio(c_all, "normal") == pytest.approx(0.956, abs=0.03) and ratio(c_all, "normal", "theta") == pytest.approx(1.0, abs=0.02)
        assert ratio(c_all, "normal_nc") == pytest.approx(c_all["predicted"]["noncentred"], abs=0.03)
        assert c_all["fits"]["normal"]["elbo"] - c_all["fits"]["normal_nc"]["elbo"] == pytest.approx(7.1, abs=0.5)
        # B = 0.28: both predictions are met
        assert ratio(c3, "normal") == pytest.approx(c3["predicted"]["centred"], abs=0.03)
        assert ratio(c3, "normal_nc") == pytest.approx(c3["predicted"]["noncentred"], abs=0.04)
        assert (ratio(c3, "normal", "tau"), ratio(c3, "normal_nc", "tau")) == pytest.approx((0.72, 0.58), abs=0.04)
        assert ratio(c3, "normal", "theta") == pytest.approx(0.985, abs=0.02)
        # B = 0.73: the order reverses
        assert ratio(c2, "normal_nc") == pytest.approx(c2["predicted"]["noncentred"], abs=0.04)
        assert ratio(c2, "normal") == pytest.approx(0.61, abs=0.04) and ratio(c2, "normal_nc") > ratio(c2, "normal") + 0.15
        assert c2["fits"]["normal_nc"]["elbo"] - c2["fits"]["normal"]["elbo"] == pytest.approx(1.1, abs=0.3)
        assert (ratio(c2, "normal", "tau"), ratio(c2, "normal_nc", "tau")) == pytest.approx((0.34, 0.61), abs=0.04)
        assert ratio(c2, "normal", "theta") == pytest.approx(1.03, abs=0.02) and ratio(c2, "normal", "theta_min") == pytest.approx(0.77, abs=0.04)
        assert c2["fits"]["exact"]["sd_tau"] > 0.5 * c2["fits"]["exact"]["mean_tau"]
        # the budget
        assert (c_all["budget"]["u_d"], c3["budget"]["u_d"], c2["budget"]["u_d"]) == pytest.approx((0.109, 0.820, 1.240), rel=0.01)
        assert (c_all["budget"]["u_F_rel"], c3["budget"]["u_F_rel"], c2["budget"]["u_F_rel"]) == pytest.approx((0.076, 0.566, 0.857), abs=0.002)
        assert c_all["budget"]["meets_requirement"] and not c3["budget"]["meets_requirement"] and not c2["budget"]["meets_requirement"]
