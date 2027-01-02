"""Checkpoints for Lab 2.7. They mark the numbers in results.json."""
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from uqcourse import spectra
from uqcourse.labs import load_results
from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
Z = stats.norm.ppf(0.975)
S, M0, S0, F0 = 0.10, 1.0, 1.0, 1.5
DELTA = 0.05


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


@pytest.fixture(scope="module")
def flight():
    """Pseudo-true value and scatter of the flight of A3, recomputed from the teaching model without the lab's table."""
    scene = Scene()
    L_in, L_out, E_in, _ = scene.inputs()
    wl = spectra.grid()
    E, R = spectra.irradiance(wl), spectra.gaussian_response(wl, spectra.IN_CENTRE)
    h = np.linspace(20.0, 60.0, 81)
    f = np.empty_like(h)
    for k, hk in enumerate(h):
        T = spectra.transmittance_path(wl, hk)
        t_r, t_F = spectra.band_mean(wl, E * T, R) / spectra.band_mean(wl, E, R), spectra.band_mean(wl, T, R)
        f[k] = (scene.r * E_in / np.pi * t_r + F0 * t_F - scene.depth * L_out) / (1 - scene.depth)
    f_star = integrate.simpson(f, x=h) / 40.0
    sd_h = sqrt(integrate.simpson((f - f_star) ** 2, x=h) / 40.0)
    return dict(F_star=f_star, sd_h=sd_h, sigma=sqrt(S**2 + sd_h**2))


def coverage_exact(eta, n, sigma, centre, target):
    """Coverage of the tempered 95 % interval when the mean of the frames is N(centre, sigma^2 / n); prior N(M0, S0^2)."""
    prec = 1 / S0**2 + eta * n / S**2
    w, sd_post, sd_mean = (1 / S0**2) / prec, prec**-0.5, (1 - (1 / S0**2) / prec) * sigma / sqrt(n)
    offset = w * M0 + (1 - w) * centre - target
    return stats.norm.cdf((Z * sd_post - offset) / sd_mean) - stats.norm.cdf((-Z * sd_post - offset) / sd_mean)


def kl_inverse(q, c):
    kl = lambda p: special.xlogy(q, q / p) + special.xlogy(1 - q, (1 - q) / (1 - p)) - c
    return optimize.brentq(kl, q, 1 - 1e-12)


def test_a1_gibbs_posterior_and_its_variational_problem(res):
    a = res["a1"]
    assert a["sd"] == pytest.approx((1 / S0**2 + 0.25 * 40 / S**2) ** -0.5, rel=1e-9)
    assert (a["mean_grid"], a["sd_grid"]) == pytest.approx((a["mean"], a["sd"]), abs=1e-6), "grid and closed form agree"
    assert a["J_gibbs"] == pytest.approx(a["minus_log_Z_over_eta"], abs=1e-5), "the minimum of J is -log Z / eta"
    for name, gap in a["gaps"].items():
        assert gap > 0, f"{name} must be worse than the Gibbs posterior"
        assert gap == pytest.approx(a["kl_over_eta"][name], rel=1e-4, abs=1e-5), "the excess is KL(rho || Gibbs) / eta"
    assert a["gaps"]["Gibbs, shifted by one sd"] == pytest.approx(0.5 / 0.25, abs=1e-4)
    assert a["gaps"]["Gibbs, twice as wide"] == pytest.approx(0.5 * (4 - 1 - log(4)) / 0.25, abs=1e-4)
    assert a["log_Z1"] == pytest.approx(a["log_evidence"], abs=1e-5), "at eta = 1 the optimal value is minus the log evidence"


def test_a2_wrong_noise(res):
    a = res["a2"]
    for eta, cov in a["coverage"].items():
        assert cov == pytest.approx(coverage_exact(float(eta), 40, 2 * S, F0, F0), abs=0.012)
        assert a["formula"][eta] == pytest.approx(2 * stats.norm.cdf(Z * sqrt(0.25 / float(eta))) - 1, abs=1e-9)
    assert a["coverage"]["1.0"] == pytest.approx(0.673, abs=0.012), "Week 1.9: 67 % when the noise is twice the assumed one"
    assert a["coverage"]["0.25"] == pytest.approx(0.95, abs=0.006), "eta* = 1/4 restores the coverage"
    assert a["coverage"]["0.0625"] > 0.999
    assert a["eta_hat_median"] == pytest.approx(0.25 * 39 / stats.chi2.ppf(0.5, 39), abs=0.006)
    assert a["eta_hat_p05"] < 0.25 < a["eta_hat_p95"]
    assert a["t_prediction"] == pytest.approx(2 * stats.t.cdf(Z, 39) - 1)
    assert a["coverage_eta_hat"] == pytest.approx(a["t_prediction"], abs=0.008), "a plug-in learning rate gives the z-interval with estimated sd"


def test_a3_pseudo_true_value_and_sandwich(res, flight):
    a = res["a3"]
    assert a["F_star"] == pytest.approx(flight["F_star"], abs=3e-4)
    assert a["bias"] == pytest.approx(-0.365, abs=0.001)
    assert a["sd_height"] == pytest.approx(flight["sd_h"], abs=3e-4)
    assert a["sigma_true"] == pytest.approx(flight["sigma"], abs=3e-4)
    assert a["eta_star"] == pytest.approx(S**2 / flight["sigma"] ** 2, abs=0.002)
    assert a["formula_star_eta1"] == pytest.approx(2 * stats.norm.cdf(Z * sqrt(a["eta_star"])) - 1)


def test_a3_coverage_against_the_learning_rate(res, flight):
    a = res["a3"]
    sigma, f_star = flight["sigma"], flight["F_star"]
    n_eff = []
    for n in (10, 40, 160):
        row = a["by_n"][str(n)]
        assert row["star_eta1"] == pytest.approx(coverage_exact(1.0, n, sigma, f_star, f_star), abs=0.015)
        assert row["star_eta_star"] == pytest.approx(0.95, abs=0.009), "eta* = A / B restores coverage of the pseudo-true value"
        assert row["eta_95_star"] == pytest.approx(a["eta_star"], rel=0.08)
        assert row["true_eta1"] < 0.002 and row["true_eta_star"] < 0.002, "no coverage of the true F at any sensible eta"
        assert row["bias_in_sd"] == pytest.approx((f_star - F0) * sqrt(n) / sigma, rel=1e-3)
        exact = optimize.brentq(lambda le: coverage_exact(exp(le), n, sigma, f_star, F0) - 0.95, log(1e-5), log(1.0))
        assert row["eta_95_true"] == pytest.approx(exp(exact), rel=0.06)
        assert row["n_eff_true"] == pytest.approx(row["eta_95_true"] * n)
        assert 0.35 < row["halfwidth_95_true"] < 0.47, "the interval has to reach across the bias"
        n_eff.append(row["n_eff_true"])
    assert 0.15 < n_eff[0] < n_eff[1] < n_eff[2] < 0.29, "the whole flight counts as a fraction of one frame"
    eta = np.array(a["eta_grid"])
    star, true = np.array(a["curve_star_40"]), {n: np.array(c) for n, c in a["curves_true"].items()}
    assert np.all(np.diff(star) < 0.004), "coverage falls as the learning rate rises"
    assert star[0] > 0.999 and star[-1] < 0.65
    for n, curve in true.items():
        assert curve[0] > 0.999 and curve[eta > 0.1].max() < 0.002
    drop = {n: eta[np.argmax(curve < 0.5)] for n, curve in true.items()}
    assert drop["10"] > 3 * drop["40"] > 9 * drop["160"], "the learning rate needed falls as 1 / n"


def test_a4_three_ways_to_choose_the_learning_rate(res, flight):
    a = res["a4"]
    sigma, f_star = flight["sigma"], flight["F_star"]
    R = sigma**2 / S**2
    assert a["R"] == pytest.approx(R, abs=0.005)
    assert a["eta_pred_formula"] == pytest.approx(1 / (39 * (R - 1) + R), rel=0.005)
    m = a["methods"]
    bayes, info, boot, loo = (m[k] for k in ("Bayes (eta = 1)", "information matching", "bootstrap calibration", "leave-one-out prediction"))
    assert info["eta_median"] == pytest.approx(1 / R, abs=0.025)
    assert boot["eta_median"] == pytest.approx(info["eta_median"], abs=0.03), "the two coverage-based methods agree"
    assert loo["eta_median"] == pytest.approx(a["eta_pred_formula"], rel=0.15), "prediction asks for a learning rate of order 1 / n"
    assert info["eta_median"] > 15 * loo["eta_median"]
    assert bayes["cov_star"] == pytest.approx(coverage_exact(1.0, 40, sigma, f_star, f_star), abs=0.02)
    assert info["cov_star"] == pytest.approx(2 * stats.t.cdf(Z, 39) - 1, abs=0.015)
    assert boot["cov_star"] == pytest.approx(0.94, abs=0.02)
    assert loo["cov_star"] > 0.99, "the predictive learning rate over-covers the parameter"
    for row in m.values():
        assert row["cov_true"] < 0.005, "no method sees the bias"
    assert bayes["halfwidth"] == pytest.approx(Z * (1 / S0**2 + 40 / S**2) ** -0.5, rel=1e-6)
    assert 4.0 < loo["halfwidth"] / info["halfwidth"] < 5.5
    mse = sigma**2 * (1 + 1 / 40)
    v_bayes = S**2 + 1 / (1 / S0**2 + 40 / S**2)
    assert bayes["log_density"] == pytest.approx(-0.5 * log(2 * np.pi * v_bayes) - mse / (2 * v_bayes), abs=0.07)
    assert a["log_density_ideal"] == pytest.approx(-0.5 * log(2 * np.pi * np.e * mse), abs=1e-3)
    assert bayes["log_density"] < info["log_density"] < loo["log_density"] < a["log_density_ideal"] + 0.03
    assert loo["log_density"] > info["log_density"] + 0.08, "and it predicts the next frame better"


def test_a5_repaired_model(res):
    a = res["a5"]
    assert a["s_noise"] == pytest.approx(0.1025, abs=0.0005)
    assert abs(a["c_height"]) == pytest.approx(101.86 * 0.80e-4 + 1.5 * 4.0e-4 / 0.6, rel=0.03), "Week 1.8: 0.0092 per metre"
    assert a["s_corr"] == pytest.approx(np.hypot(a["s_noise"], 3.0 * a["c_height"]), rel=1e-9)
    for n in ("10", "40", "160"):
        row = a["by_n"][n]
        assert row["coverage"] == pytest.approx(0.95, abs=0.012), "with the path in the model plain Bayes covers the true F"
        assert row["mean"] == pytest.approx(F0, abs=0.003)
    assert a["by_n"]["160"]["eta_hat_median"] == pytest.approx(1.0, abs=0.05), "a right model returns a learning rate of 1"
    assert 0.9 < a["by_n"]["10"]["eta_hat_median"] < 1.3


def test_a6_pac_bayes_bounds(res):
    a = res["a6"]
    theta = np.linspace(0.0, 1.5, 151)
    risk = 0.7 * stats.norm.cdf((theta - 1.0) / 0.25) + 0.3 * stats.norm.sf((theta - 0.5) / 0.20)
    assert a["best_threshold"] == pytest.approx(theta[np.argmin(risk)]) and a["best_risk"] == pytest.approx(risk.min())
    assert a["prior_risk"] == pytest.approx(risk.mean())
    previous = 1.0
    for n in (100, 1000, 10_000):
        row = a["by_n"][str(n)]
        assert row["lam"] == pytest.approx(row["c"] * sqrt(n)) and 0 < row["kl"] < log(151)
        assert row["catoni"] == pytest.approx(row["emp"] + row["lam"] / (8 * n) + (row["kl"] + log(5 / DELTA)) / row["lam"], abs=1e-9)
        assert row["mcallester"] == pytest.approx(row["emp"] + sqrt((row["kl"] + log(2 * sqrt(n) / DELTA)) / (2 * n)), abs=1e-9)
        assert row["maurer_seeger"] == pytest.approx(kl_inverse(row["emp"], (row["kl"] + log(2 * sqrt(n) / DELTA)) / n), abs=1e-6)
        assert a["best_risk"] <= row["true"] < row["maurer_seeger"] < row["mcallester"], "the kl form is the tightest; all hold here"
        assert row["true"] < row["catoni"] and row["true_lam_n"] < row["catoni_lam_n"]
        assert row["gibbs_minimises_bound"], "for fixed lambda the Gibbs posterior minimises Catoni's bound (Result 1)"
        assert row["maurer_seeger"] < previous, "the bound tightens with n"
        assert row["erm_union"] > row["true"]
        previous = row["maurer_seeger"]
    assert a["by_n"]["100"]["maurer_seeger"] - a["by_n"]["100"]["true"] > 0.1, "loose for a hundred pixels"
    assert a["by_n"]["10000"]["maurer_seeger"] - a["by_n"]["10000"]["true"] < 0.025, "and within 0.02 for ten thousand"
    for n in ("1000", "10000"):
        r_min = a["by_n"][n]["erm_union"] - sqrt(log(151 / DELTA) / (2 * int(n)))        # smallest empirical risk on the grid
        assert a["by_n"][n]["catoni_lam_n"] > 0.125 + r_min, "lambda = n leaves a term 1/8 that never shrinks"
        assert a["by_n"][n]["catoni_lam_n"] > a["by_n"][n]["catoni"] + 0.05


def test_a6_how_often_the_bound_fails(res):
    r = res["a6"]["repeat"]
    assert r["frac_true_above_emp"] > 0.6, "the empirical risk of a fitted posterior is optimistic"
    assert r["violations_catoni"] <= 20 and r["violations_ms"] <= 20, "far fewer than the 100 the guarantee allows"
    assert r["slack_ms_median"] == pytest.approx(0.15, abs=0.03) and r["slack_ms_min"] > -0.03


def test_numbers_quoted_in_the_notes_and_solutions(res):
    """notes.md sections 4 and 7 and solution P5(c) quote these lab values."""
    a3, row = res["a3"]["by_n"], res["a6"]["by_n"]["1000"]
    assert [round(a3[n]["n_eff_true"], 2) for n in ("10", "40", "160")] == [0.19, 0.22, 0.24]
    assert row["true"] == pytest.approx(0.127, abs=0.0006)
    assert (row["kl"], row["emp"]) == pytest.approx((2.67, 0.1204), abs=0.005)
    assert row["catoni"] == pytest.approx(0.181, abs=0.0006) and row["mcallester"] == pytest.approx(0.190, abs=0.0006)


def test_b_own_reference_series(res):
    own = res["own"]
    if own["n_obs"] == 0 or own.get("n_used", 0) < 4:
        pytest.skip("the data set has no reference series with four observations at one height")
    assert own["eta_hat"] > 0 and own["eta_line"] > 0
    assert own["birge"] == pytest.approx(own["eta_hat"] ** -0.5)
    assert own["sd_tempered_rel"] == pytest.approx(own["sd_model_rel"] * own["birge"], rel=1e-6)
    assert own["last_over_tolerance"] == pytest.approx(abs(own["last_minus_mean_rel"]) / 0.00147, rel=1e-6)
    if own["standin"]:
        assert own["n_used"] == 11
        assert own["eta_hat"] < 0.01, "a constant band depth is far from the stand-in's series: the sun moves"
        assert own["birge"] > 10
        assert 0.4 < own["eta_line"] < 3.0, "a line in time needs no tempering"
        assert own["drift_total_rel"] == pytest.approx(0.017, abs=0.003)
        assert own["sd_tempered_rel"] == pytest.approx(0.0017, abs=0.0004)
        assert own["last_in_tempered_sd"] > 3.5 and own["last_over_tolerance"] > 4
