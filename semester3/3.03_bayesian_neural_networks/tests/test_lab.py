"""Checkpoints for Lab 3.3. They mark the numbers in results.json.

The sanity case (frozen first layer) is recomputed here from the training data and the frozen units stored
in results.json, so those checks are tight. The network parts (HMC, Bayes by Backprop, MC dropout, SGLD)
run with fixed seeds on one thread, but their trajectories can differ between machines, library versions
and equivalent implementations, so those checks are bands around the behaviour, not around the digits.
"""
from math import exp, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SIGMA, H, M = 0.1, 20, 8
GRID = np.linspace(-2.0, 2.0, 81)
IN_GAP = np.abs(GRID) < 0.35
AT_DATA = (np.abs(GRID) > 0.9) & (np.abs(GRID) < 1.8)
V0 = np.diag(np.concatenate([np.full(M, 1.0 / M), [1.0]]))


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


@pytest.fixture(scope="module")
def sanity(res):
    """The frozen-feature model, rebuilt from the stored data: features, exact posterior, function sd on the grid."""
    d = res["data"]
    x, y, a, b = (np.array(d[k]) for k in ("x", "y", "a_frozen", "b_frozen"))
    feat = lambda t: np.column_stack([np.tanh(np.outer(t, a) + b), np.ones_like(t)])
    Phi, Phi_g = feat(x), feat(GRID)
    Lam = np.linalg.inv(V0) + Phi.T @ Phi / SIGMA**2
    V = np.linalg.inv(Lam)
    fsd = lambda cov: np.sqrt(np.einsum("ij,jk,ik->i", Phi_g, cov, Phi_g))
    return dict(x=x, y=y, Phi=Phi, Phi_g=Phi_g, Lam=Lam, V=V, m=V @ Phi.T @ y / SIGMA**2, fsd=fsd)


def test_data_and_design(res):
    x = np.array(res["data"]["x"])
    assert len(x) == 40 and np.all(np.abs(x) >= 0.7) and np.all(np.abs(x) <= 2.0), "two clusters with a gap"
    assert np.sum(x < 0) == 20 and len(res["data"]["a_frozen"]) == M


def test_a1_first_checkpoint_exact_posterior_and_mean_field(res, sanity):
    a = res["a1"]
    sd_exact = sanity["fsd"](sanity["V"])
    sd_mf = sanity["fsd"](np.diag(1 / np.diag(sanity["Lam"])))
    assert a["sd_data_exact"] == pytest.approx(sd_exact[AT_DATA].mean(), rel=1e-6)
    assert a["sd_gap_exact"] == pytest.approx(sd_exact[IN_GAP].mean(), rel=1e-6)
    assert a["sd_data_mf"] == pytest.approx(sd_mf[AT_DATA].mean(), rel=1e-6), "mean-field variances are 1 / Lambda_ii"
    assert a["sd_gap_mf"] == pytest.approx(sd_mf[IN_GAP].mean(), rel=1e-6)
    assert a["cond"] == pytest.approx(np.linalg.cond(sanity["Lam"]), rel=1e-6)
    ratio = 1 / np.sqrt(np.diag(sanity["Lam"]) * np.diag(sanity["V"]))
    assert (a["weight_sd_ratio_min"], a["weight_sd_ratio_max"]) == pytest.approx((ratio.min(), ratio.max()), rel=1e-6)
    assert a["weight_sd_ratio_max"] < 0.2, "every weight is far too narrow"
    assert a["sd_data_mf"] > 1.3 * a["sd_data_exact"], "and yet the function is too uncertain at the data"
    assert a["sd_gap_mf"] < 0.4 * a["sd_gap_exact"], "and too certain in the gap"
    assert a["rms_resid"] == pytest.approx(np.sqrt(np.mean((sanity["y"] - sanity["Phi"] @ sanity["m"]) ** 2)), rel=1e-6)


def test_a2_first_checkpoint_reparametrised_gradient(res, sanity):
    a = res["a2"]
    loss_at_check = np.sum((sanity["y"] - sanity["Phi"] @ np.full(M + 1, 0.3)) ** 2) / (2 * SIGMA**2)
    assert 1e3 < loss_at_check < 1e4, "the loss that the score-function estimate multiplies by noise is of the order of thousands"
    assert a["z_mu_max"] < 4.0 and a["z_s_max"] < 4.0, "the single-sample gradients must be unbiased (40 000 draws, nine components)"
    assert a["var_ratio"] > 1e3, "the score-function estimate is noisier by orders of magnitude"
    assert a["mean_err"] < 0.01, "Adam on your gradient reaches the exact posterior mean"
    assert 0.9 < a["s_ratio_min"] <= a["s_ratio_max"] < 1.1, "and the closed-form mean-field widths"
    assert a["sd_data"] == pytest.approx(res["a1"]["sd_data_mf"], rel=0.05) and a["sd_gap"] == pytest.approx(res["a1"]["sd_gap_mf"], rel=0.05)


def test_a3_langevin_against_the_formula(res, sanity):
    a = res["a3"]
    lam = np.linalg.eigvalsh(sanity["Lam"])
    eps, k = 2.0 / lam.max(), 2000
    assert a["eps_lam_max"] == pytest.approx(2.0)
    predicted = (1 - (1 - eps * lam / 2) ** (2 * k)) / (1 - eps * lam / 4)          # variance over exact variance
    # 2000 chains: the relative standard error of a variance is sqrt(2 / 2000) = 3.2 %
    assert np.array(a["var_ratio_to_formula"]) == pytest.approx(1.0, abs=0.13)
    assert np.array(a["var_ratio_to_exact"]) == pytest.approx(predicted, rel=0.13)
    assert a["var_ratio_to_exact"][-1] == pytest.approx(2.0, abs=0.25), "stiffest direction: twice the variance at eps * lambda = 2"
    assert predicted[0] == pytest.approx(1 - exp(-k * eps * lam.min()), abs=0.01) and a["var_ratio_to_exact"][0] < 0.7, "softest direction: not mixed"
    assert a["variance_time_softest"] == pytest.approx(lam.max() / lam.min() / 2, rel=1e-6)
    assert a["sd_data"] > 1.1 * res["a1"]["sd_data_exact"], "too wide at the data"
    assert a["sd_gap_pred"] < res["a1"]["sd_gap_exact"] and a["sd_gap"] == pytest.approx(a["sd_gap_pred"], rel=0.07), "too narrow in the gap"
    assert a["sd_data"] == pytest.approx(a["sd_data_pred"], rel=0.07)


def dropout_optimum(Phi, y, p):
    keep = np.concatenate([np.full(M, 1 - p), [1.0]])
    drop = np.concatenate([np.full(M, p * (1 - p)), [0.0]])
    G = Phi.T @ Phi
    A = (keep[:, None] * G * keep[None, :] + np.diag(drop * np.diag(G))) / SIGMA**2 + np.diag(keep / np.diag(V0))
    return np.linalg.solve(A, keep * (Phi.T @ y) / SIGMA**2)


def test_a4_dropout_on_the_sanity_case(res, sanity):
    a = res["a4"]
    for p in (0.1, 0.5):
        r = a[str(p)]
        w = dropout_optimum(sanity["Phi"], sanity["y"], p)
        sd = np.sqrt(p * (1 - p) * (sanity["Phi_g"][:, :M] ** 2) @ (w[:M] ** 2))
        assert r["sd_data"] == pytest.approx(sd[AT_DATA].mean(), rel=1e-6) and r["sd_gap"] == pytest.approx(sd[IN_GAP].mean(), rel=1e-6)
        assert r["mc_check"] < 0.05, "sampled masks must reproduce p (1 - p) sum w^2 phi^2"
        assert r["ratio"] < 1.5, "no in-between uncertainty"
        assert 0.7 < r["shrink_data"] < 1.3, "ten times the data do not shrink the spread"
        assert r["rms_resid"] > 2 * res["a1"]["rms_resid"], "the dropout penalty damages the fit of this linear model"
    energy = np.diag(sanity["Phi"].T @ sanity["Phi"])[:M]
    ridge_over_prior = (0.1 * 0.9 * energy / SIGMA**2) / (0.9 * M)
    assert 20 < ridge_over_prior.min() and ridge_over_prior.max() < 55, "at p = 0.1 the dropout ridge is twenty to fifty times the prior precision"
    assert 2.4 < a["exact_shrink_data"] < 3.3, "the exact posterior contracts by nearly sqrt(10)"
    assert res["a1"]["sd_gap_exact"] / res["a1"]["sd_data_exact"] > 5


def test_a5_hmc_reference(res):
    a = res["a5"]
    # prior sd of f: sqrt(E tanh^2(z) + 1) with z ~ N(0, 4 (1 + x^2))
    etanh2 = lambda sd: integrate.quad(lambda z: np.tanh(z) ** 2 * stats.norm.pdf(z, 0, sd), -np.inf, np.inf)[0]
    prior_sd = np.array([sqrt(etanh2(2 * sqrt(1 + x * x)) + 1) for x in GRID])
    assert a["prior_sd_gap"] == pytest.approx(prior_sd[IN_GAP].mean(), rel=0.05) and a["prior_sd_data"] == pytest.approx(prior_sd[AT_DATA].mean(), rel=0.05)
    assert a["divergences"] <= 5
    assert a["rhat_f_max"] < 1.05, "the chains must agree in function space"
    assert a["rhat_w_max"] > a["rhat_f_max"], "and agree less well in weight space"
    assert 0.27 < a["sd_gap"] < 0.43 and 0.03 < a["sd_data"] < 0.05
    assert a["ratio"] > 6, "the reference opens up in the gap"
    assert max(a["chain_sd_gap"]) / min(a["chain_sd_gap"]) < 1.2
    assert a["sd_gap"] < 0.4 * a["prior_sd_gap"] and 0.07 < a["rms_resid"] < 0.12


def test_a6_bayes_by_backprop(res):
    a, ref = res["a6"], res["a5"]
    assert 1.6 < a["sd_data"] / ref["sd_data"] < 3.2, "too wide at the data"
    assert 0.35 < a["sd_gap"] / ref["sd_gap"] < 0.8, "too narrow in the gap"
    assert a["neg_elbo"] == pytest.approx(a["data_mean"] + a["data_spread"] + a["kl"], rel=1e-9)
    assert 14 < a["data_mean"] < 27 and a["rms_resid"] < 0.12, "the mean fits at the noise level"
    assert a["data_spread"] > 8, "the excess of the data term is the spread at the data"
    assert a["units_off"] >= 8, "over-pruning"
    assert a["first_layer_sd_off"] > 2 * a["first_layer_sd_on"] and a["first_layer_sd_off"] > 0.6, "switched-off units return to the prior"
    assert a["output_sd_over_prior"] < 0.3


def test_a7_mc_dropout(res):
    a, ref = res["a7"], res["a5"]
    for p in ("0.1", "0.5"):
        assert a[p]["ratio"] < 1.6, "almost the same spread at the data and in the gap"
        assert a[p]["sd_data"] > 2 * ref["sd_data"]
    assert a["0.5"]["rms_resid"] > a["0.1"]["rms_resid"] > ref["rms_resid"], "the fit pays for the rate"


def test_a8_sgld(res):
    a, ref = res["a8"], res["a5"]
    assert a["n_kept"] == 7000 and 0.07 < a["map_rms_resid"] < 0.11
    for key in ("sd_data", "sd_data_short"):
        assert 1.0 < a[key] / ref["sd_data"] < 1.4, "a little too wide at the data: step and minibatch bias"
    assert a["sd_gap"] < 0.9 * ref["sd_gap"] and a["sd_gap_short"] < 0.9 * ref["sd_gap"], "too narrow in the gap"
    assert np.mean(a["chain_sd_gap_short"]) < 0.75 * ref["sd_gap"] and max(a["chain_sd_gap_short"]) < ref["sd_gap"]
    assert a["sd_gap"] >= 0.98 * max(np.mean(a["chain_sd_gap"]), 1e-9), "pooling adds the between-chain variance"
    assert a["rhat_f_gap"] > 1.05, "the chains have not converged in the gap"
    assert a["rhat_f_data"] < 1.05 < a["rhat_f_max"]


def test_a9_function_space_and_held_out(res, sanity):
    a = res["a9"]
    kl = {k: a[k]["kl"] for k in ("SGLD", "BBB", "dropout 0.1", "dropout 0.5")}
    assert a["kl_between_chains"] < 0.03
    assert kl["SGLD"] < kl["BBB"] < kl["dropout 0.1"] < kl["dropout 0.5"], "order of the distances from the reference"
    assert min(kl.values()) > 2 * a["kl_between_chains"], "all distances are above the resolution of the reference"
    assert a["HMC"]["kl"] == 0.0 and a["HMC"]["rmse_mean"] == 0.0
    assert 50 < a["n_test_gap"] < 95
    assert a["HMC"]["coverage_gap"] >= 0.95 and a["HMC"]["coverage_data"] >= 0.9
    assert a["dropout 0.5"]["coverage_gap"] < 0.8 and a["dropout 0.5"]["log_score"] > a["HMC"]["log_score"] + 0.5
    assert a["dropout 0.1"]["rmse_gap"] > a["HMC"]["rmse_gap"]
    bbb = a["BBB"]
    assert bbb["diff_gap"] < -2 * bbb["diff_gap_se"], "on this truth the narrower band of Bayes by Backprop scores better in the gap than the reference"
    assert bbb["diff_gap"] == pytest.approx(bbb["log_score_gap"] - a["HMC"]["log_score_gap"], abs=1e-9)
    assert bbb["crps_gap"] < a["HMC"]["crps_gap"]
    assert abs(bbb["rmse_gap"] - a["HMC"]["rmse_gap"]) < 0.04, "with a mean that is no better"
    # the average over truths drawn from the prior, closed form on the sanity case
    v_true = SIGMA**2 + sanity["fsd"](sanity["V"]) ** 2
    v_mf = SIGMA**2 + sanity["fsd"](np.diag(1 / np.diag(sanity["Lam"]))) ** 2
    excess = 0.5 * np.log(v_mf / v_true) + v_true / (2 * v_mf) - 0.5
    assert a["sanity_avg_excess_gap"] == pytest.approx(excess[IN_GAP].mean(), rel=1e-6)
    assert a["sanity_avg_excess_data"] == pytest.approx(excess[AT_DATA].mean(), rel=1e-6)
    assert a["sanity_avg_excess_gap"] > 0.5 > 0.05 > a["sanity_avg_excess_data"] >= 0, "on average the narrow band loses in the gap"


def test_r1_in_between_uncertainty(res):
    r = res["r1"]
    assert r["ratio_hmc"] > 2.5 * max(r["ratio_bbb"], r["ratio_bbb_seed2"]), "the claim of Foong et al., for the factorised Gaussian"
    assert r["ratio_hmc"] > 5 * max(r["ratio_mcd_01"], r["ratio_mcd_05"]), "and for MC dropout"
    assert 1.3 < r["ratio_bbb"] < 4.5 and 1.3 < r["ratio_bbb_seed2"] < 4.5
    assert r["sd_gap_bbb_over_hmc"] < 0.8 and r["sd_data_bbb_over_hmc"] > 1.6
    assert abs(r["neg_elbo"] - r["neg_elbo_seed2"]) < 15 and r["units_off_seed2"] >= 8
    assert r["ratio_sgld"] < r["ratio_hmc"]


def test_r2_temperature_exact(res, sanity):
    r = res["r2"]
    Phi, Phi_g = sanity["Phi"], sanity["Phi_g"]

    def t_star(V0a, K):
        P0a = np.linalg.inv(V0a)
        Va = np.linalg.inv(P0a + Phi.T @ Phi / SIGMA**2)
        E = Va @ (P0a @ V0 @ P0a + Phi.T @ Phi / (K * SIGMA**2)) @ Va
        return np.einsum("ij,jk,ik->i", Phi_g, E, Phi_g) / np.einsum("ij,jk,ik->i", Phi_g, Va, Phi_g)

    for name, (V0a, K) in {"well specified": (V0, 1), "K = 4 averaged copies": (V0, 4), "prior 3x too wide": (9 * V0, 1)}.items():
        T = t_star(V0a, K)
        assert r[name]["T_data"] == pytest.approx(T[AT_DATA].mean(), rel=1e-6) and r[name]["T_gap"] == pytest.approx(T[IN_GAP].mean(), rel=1e-6)
        assert T.min() - 1e-9 <= r[name]["T_best"] <= T.max() + 1e-3, "the best single temperature lies between the local optima"
    assert r["well specified"]["T_min"] == pytest.approx(1.0, abs=1e-9) and r["well specified"]["T_max"] == pytest.approx(1.0, abs=1e-9)
    assert r["well specified"]["T_best"] == pytest.approx(1.0, abs=1e-3) and abs(r["well specified"]["gain"]) < 1e-6
    k4, wide = r["K = 4 averaged copies"], r["prior 3x too wide"]
    assert 0.25 < k4["T_data"] < 0.45 and k4["T_gap"] > 0.8, "undercounting likelihood: cool at the data, not in the gap"
    assert wide["T_data"] > 0.85 and 1 / 9 < wide["T_gap"] < 0.35, "prior too wide: cool in the gap, not at the data"
    assert 0 < k4["gain"] < 0.01 < wide["gain"] < 0.3
    assert r["mc_check"] < 0.06, "simulation of the error covariance (20 000 draws)"


def test_r2_temperature_scan(res):
    s, ref = res["r2"]["scan"], res["a5"]
    assert s["0.1"]["sd_gap"] < s["0.3"]["sd_gap"] < s["1.0"]["sd_gap"] < s["3.0"]["sd_gap"], "temperature sets the dispersion"
    assert s["0.1"]["sd_data"] < ref["sd_data"] < s["3.0"]["sd_data"]
    assert s["0.1"]["kl"] > 0.3 > s["1.0"]["kl"], "a cold chain is far from the posterior"
    assert s["3.0"]["diff_hmc"] > 2 * s["3.0"]["diff_hmc_se"], "the warm run is worse than the reference on held-out data"
    assert s["0.1"]["diff_hmc"] > -2 * s["0.1"]["diff_hmc_se"], "no cold-posterior effect: the coldest run does not beat the reference"
    for T in ("0.1", "0.3", "1.0", "3.0"):
        assert s[T]["chain_best"] <= s[T]["log_score"] + 0.05 and s[T]["chain_best"] <= s[T]["chain_worst"]
    spread = [s[T]["chain_worst"] - s[T]["chain_best"] for T in ("0.1", "0.3", "1.0", "3.0")]
    assert min(spread) > 0.1 and max(spread) > abs(s["0.1"]["log_score"] - s["1.0"]["log_score"]), "single chains differ by more than the temperatures do"
