"""Checkpoints for Lab 1.12. They mark the numbers in results.json against independent calculations."""
from functools import lru_cache
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
N = stats.norm

# the camera and scene defaults of uqcourse.simulator, and the lab's illustrative constants
RESP, K, READ, DARK, FULL = 1.5e5, 0.5, 4.0, 100.0, 65535.0
L_IN, L_OUT, D = 62.6155, 154.2887, 0.40
L_SAT, SIGMA_B = 2.25, 0.15
T_SAT = (FULL - DARK) / (RESP * L_OUT)
RATE, U_RATE, TOL, C_BAD, C_FLY, C_LOOK = 0.087, 0.03, 0.147, 20.0, 5.0, 1.0
GAMMA, C_REVISIT = 0.95, 0.1


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


# ---------------------------------------------------------------- A1
def test_a1_bayes_estimators(res):
    a = res["a1"]
    post = stats.truncnorm(-0.5, np.inf, loc=0.5, scale=1.0)
    assert a["mean"] == pytest.approx(post.mean()) and a["median"] == pytest.approx(post.median())
    assert [a["q25"], a["q75"], a["q90"]] == pytest.approx(post.ppf([0.25, 0.75, 0.9])) and a["variance"] == pytest.approx(post.var())
    # 200 000 posterior samples: the mean is good to 0.002, the quantiles to about 0.004
    assert a["a_quadratic"] == pytest.approx(post.mean(), abs=0.008), "quadratic loss: the posterior mean"
    assert a["a_absolute"] == pytest.approx(post.median(), abs=0.012), "absolute loss: the posterior median"
    assert a["a_pinball90"] == pytest.approx(post.ppf(0.9), abs=0.02), "pinball loss at 0.9: the 0.9 quantile"
    assert a["a_pinball75"] == pytest.approx(post.ppf(0.75), abs=0.015)
    assert a["a_pinball25"] == pytest.approx(post.ppf(0.25), abs=0.012)
    assert a["a_window"] == pytest.approx(0.5, abs=0.002), "a narrow 0-1 window: the mode"
    assert a["a_pinball25"] < a["a_window"] < a["a_absolute"] < a["a_quadratic"] < a["a_pinball90"]
    assert a["min_quadratic"] == pytest.approx(post.var(), rel=0.02), "the minimal quadratic loss is the posterior variance"
    pin = lambda r: integrate.quad(lambda f: (0.9 * max(f - r, 0) + 0.1 * max(r - f, 0)) * post.pdf(f), 0, 12, points=[r])[0]
    assert a["min_pinball90"] == pytest.approx(pin(post.ppf(0.9)), rel=0.02)
    assert a["pinball90_of_mean"] == pytest.approx(pin(post.mean()), rel=0.02)
    assert a["pinball90_of_mean"] / a["min_pinball90"] == pytest.approx(1.99, abs=0.05)
    abs_loss = lambda r: integrate.quad(lambda f: abs(f - r) * post.pdf(f), 0, 12, points=[r])[0]
    assert a["min_absolute"] == pytest.approx(abs_loss(post.median()), rel=0.015)
    assert a["abs_loss_of_mean"] == pytest.approx(abs_loss(post.mean()), rel=0.015) and a["min_absolute"] < a["abs_loss_of_mean"]


# ---------------------------------------------------------------- A2
@lru_cache(maxsize=None)
def a2_reference(factor):
    """The lab's A2 quantities by quadrature, for an analyst who states `factor` times the true noise."""
    mu, tau, F0, c, c_a = 1.5, 0.5, 1.0, 0.09, 0.2
    s = 0.3 * np.exp(0.5 * N.ppf((np.arange(1500) + 0.5) / 1500))
    B, Ba = s**2 / (s**2 + tau**2), (factor * s) ** 2 / ((factor * s) ** 2 + tau**2)
    sd, sda = np.sqrt((1 - B) * s**2), np.sqrt((1 - Ba) * (factor * s) ** 2)
    mse = sd**2 + (B - Ba) ** 2 * (s**2 + tau**2)              # true mean squared error of the analyst's posterior mean
    rep = sda < sqrt(c)
    out = dict(frac_reported=rep.mean(), rmse_reported=sqrt(mse[rep].mean()), rmse_claimed=sqrt((sda**2)[rep].mean()),
               cost_rule=np.where(rep, mse, c).mean(), cost_report_all=mse.mean(), sd_best=float(np.interp(c, mse, sda)))
    u = np.sqrt(s**2 + tau**2)[:, None] * N.ppf((np.arange(1500) + 0.5) / 1500)[None, :]       # y - mu
    m, ma = mu + (1 - B)[:, None] * u, mu + (1 - Ba)[:, None] * u
    pa = N.cdf((ma - F0) / sda[:, None])
    claimed = np.minimum(pa, 1 - pa)
    p_true = N.cdf((m - F0) / sd[:, None])
    err = np.where(ma > F0, 1 - p_true, p_true)                 # true probability that the analyst's answer is wrong
    ans = claimed < c_a
    out.update(frac_answered=ans.mean(), error_answered=err[ans].mean(), error_claimed=claimed[ans].mean(),
               cost_classify_rule=np.where(ans, err, c_a).mean(), cost_answer_all=err.mean())
    return out


# tolerances for 400 000 simulated pixels: fractions to 0.004, error rates and costs to 0.0015, RMSE to 1.5 %
A2_ABS = dict(frac_reported=0.004, frac_answered=0.004, error_answered=0.0015, error_claimed=0.0005, cost_rule=0.0015,
              cost_report_all=0.0015, cost_classify_rule=0.0015, cost_answer_all=0.0015)


@pytest.mark.parametrize("case, factor", [("calibrated", 1.0), ("overconfident", 0.5)])
def test_a2_against_quadrature(res, case, factor):
    got, ref = res["a2"][case], a2_reference(factor)
    for key, tol in A2_ABS.items():
        assert got[key] == pytest.approx(ref[key], abs=tol), key
    assert got["rmse_reported"] == pytest.approx(ref["rmse_reported"], rel=0.015)
    assert got["rmse_claimed"] == pytest.approx(ref["rmse_claimed"], rel=0.015)
    assert got["sd_best"] == pytest.approx(ref["sd_best"], abs=0.02), "the cost curve is flat at its minimum: two grid steps"


def test_a2_abstention_with_a_calibrated_posterior(res):
    c = res["a2"]["calibrated"]
    assert c["sd_best"] == pytest.approx(0.30, abs=0.02), "the best threshold is the square root of the price of an empty pixel"
    assert c["p_best"] == pytest.approx(0.20, abs=0.03), "the best threshold is the price of 'don't know'"
    assert c["frac_reported"] == pytest.approx(N.cdf(2 * log(1.25)), abs=0.004)
    assert c["cost_rule"] < c["cost_report_all"]
    assert c["rmse_reported"] == pytest.approx(c["rmse_claimed"], rel=0.02), "among reported pixels the error is the claimed one"
    assert c["error_answered"] == pytest.approx(c["error_claimed"], abs=0.003)
    assert c["cost_classify_rule"] < c["cost_answer_all"] and c["error_answered"] < 0.5 * c["cost_answer_all"]


def test_a2_abstention_with_an_overconfident_posterior(res):
    c, o = res["a2"]["calibrated"], res["a2"]["overconfident"]
    assert o["frac_reported"] == pytest.approx(N.cdf(2 * log(2.5)), abs=0.004) and o["frac_reported"] > c["frac_reported"] + 0.2
    assert o["rmse_reported"] > 1.7 * o["rmse_claimed"], "the reported pixels are much worse than they claim"
    assert o["cost_rule"] > c["cost_report_all"] > c["cost_rule"], "the rule now does worse than no rule with honest uncertainties"
    assert o["sd_best"] < 0.2, "the threshold that repairs it is far below the derived 0.3"
    assert o["p_best"] < 0.12, "and so is the threshold on the stated error probability"
    assert o["error_answered"] > 3 * o["error_claimed"] and o["frac_answered"] > c["frac_answered"]


# ---------------------------------------------------------------- A3
def u2_F(t, b):
    s_in, s_out = RESP * b * L_IN * t, RESP * b * L_OUT * t
    return ((K * s_in + READ**2) + D**2 * (K * s_out + READ**2)) / ((1 - D) * RESP * t) ** 2


def exposure_moments(t, alpha):
    """Expected loss, CVaR_alpha and P(saturated) in closed form: below saturation the loss is linear in b."""
    slope, icpt = u2_F(t, 1.0) - u2_F(t, 0.0), u2_F(t, 0.0)
    ln_bs = log(T_SAT / t)
    part = lambda lo: (slope * exp(SIGMA_B**2 / 2) * max(N.cdf(ln_bs / SIGMA_B - SIGMA_B) - N.cdf(lo - SIGMA_B), 0)
                       + icpt * max(N.cdf(ln_bs / SIGMA_B) - N.cdf(lo), 0))
    p_sat = N.sf(ln_bs / SIGMA_B)
    z = N.ppf(alpha) if alpha > 0 else -np.inf
    return part(-np.inf) + L_SAT * p_sat, (part(z) + L_SAT * min(p_sat, 1 - alpha)) / (1 - alpha), p_sat


def best_exposure_ms(alpha):
    grid = np.linspace(1.0e-3, 2.8e-3, 1801)
    return 1e3 * grid[np.argmin([exposure_moments(t, alpha)[1] for t in grid])]


def test_a3_noise_model_and_saturation(res):
    a = res["a3"]
    assert a["u_F_formula"] == pytest.approx(sqrt(u2_F(0.002, 1.0))) and a["u_F_formula"] == pytest.approx(0.636, abs=0.001)
    assert a["u_F_sim"] == pytest.approx(a["u_F_formula"], rel=0.015), "the formula agrees with the simulated camera"
    assert a["t_sat_ms"] == pytest.approx(1e3 * T_SAT) and a["t_sat_ms"] == pytest.approx(2.83, abs=0.005)
    clipped = ((1.5 * L_IN) - D * (FULL - DARK) / (RESP * 0.002)) / (1 - D)
    assert a["F_saturated"] == pytest.approx(clipped, abs=0.05), "a clipped continuum signal gives a confident, wrong F"
    assert a["F_saturated_truth"] == pytest.approx(2.25) and a["F_saturated"] > 4 * a["F_saturated_truth"]


def test_a3_cvar_two_ways(res):
    a = res["a3"]
    assert a["cvar_normal_exact"] == pytest.approx(2 + 0.5 * N.pdf(N.ppf(0.9)) / 0.1)
    assert a["cvar_normal_sort"] == pytest.approx(a["cvar_normal_ru"], abs=1e-3), "sorting and the minimisation agree"
    assert a["cvar_normal_ru"] == pytest.approx(a["cvar_normal_exact"], abs=0.01)
    assert a["var_normal_ru"] == pytest.approx(a["var_normal_exact"], abs=0.01), "the minimiser is the value-at-risk"


def test_a3_exposure(res):
    a = res["a3"]
    assert a["t_expected_ms"] == pytest.approx(best_exposure_ms(0.0), abs=0.015)
    assert a["t_cvar_ms"] == pytest.approx(best_exposure_ms(0.9), abs=0.015)
    assert a["t_cvar_ms"] < a["t_expected_ms"] - 0.1, "protecting the bad days shortens the exposure"
    for key, t_ms in (("at_expected", a["t_expected_ms"]), ("at_cvar", a["t_cvar_ms"])):
        mean, cvar, p_sat = exposure_moments(1e-3 * t_ms, 0.9)
        assert a[key]["expected"] == pytest.approx(mean, abs=1e-3)
        assert a[key]["cvar"] == pytest.approx(cvar, abs=2e-3)
        assert a[key]["p_sat"] == pytest.approx(p_sat, abs=3e-5)
    assert a["at_cvar"]["expected"] > a["at_expected"]["expected"] and a["at_cvar"]["cvar"] < a["at_expected"]["cvar"]
    by = a["t_by_alpha"]
    assert by["0.0"] == pytest.approx(a["t_expected_ms"]) and by["0.9"] == pytest.approx(a["t_cvar_ms"])
    assert by["0.0"] > by["0.5"] > by["0.9"] > by["0.99"], "the higher the level, the shorter the exposure"
    for alpha in (0.5, 0.99):
        assert by[str(alpha)] == pytest.approx(best_exposure_ms(alpha), abs=0.015)
    for b_max, t in a["t_minimax"].items():
        limit = 1e3 * T_SAT / float(b_max)
        assert limit - 0.011 < t <= limit, "minimax sits just below saturation at the assumed upper bound"


def test_a3_coherence_and_joint_minimisation(res):
    a = res["a3"]
    two, t_e = a["two_days"], 1e-3 * a["t_expected_ms"]
    p_sat = exposure_moments(t_e, 0.98)[2]
    assert p_sat < 0.02 < 1 - (1 - p_sat) ** 2, "the level 0.98 lies between one day's and two days' chance of saturation"
    assert two["p_any_sat"] == pytest.approx(1 - (1 - p_sat) ** 2, abs=0.001)
    assert two["var_one"] == pytest.approx(u2_F(t_e, exp(SIGMA_B * N.ppf(0.98))), abs=2e-3)
    assert two["var_two"] > 2 * two["var_one"], "value-at-risk: the two-day average looks riskier than one day"
    assert two["var_two"] == pytest.approx(0.5 * (L_SAT + u2_F(t_e, 1.0)), abs=0.1)
    assert two["cvar_one"] == pytest.approx(exposure_moments(t_e, 0.98)[1], abs=5e-3)
    assert two["cvar_two"] < two["cvar_one"] - 0.2, "CVaR: averaging two independent days lowers the risk"
    b = np.exp(SIGMA_B * N.ppf((np.arange(400_000) + 0.5) / 400_000))
    x = np.where(RESP * b * L_OUT * t_e + DARK > FULL, L_SAT, u2_F(t_e, b))
    pair = np.sort(0.5 * (x + np.random.default_rng(7).permutation(x)))          # an independent pairing of days
    assert two["var_two"] == pytest.approx(pair[int(0.98 * len(pair))], abs=0.03)
    assert two["cvar_two"] == pytest.approx(pair[int(0.98 * len(pair)):].mean(), abs=0.02)
    assert two["cvar_two"] >= two["var_two"] and two["cvar_one"] >= two["var_one"]
    assert a["t_joint_ms"] == pytest.approx(a["t_cvar_ms"], abs=0.03), "one optimisation over (t, c) finds the same exposure"
    assert a["cvar_joint"] == pytest.approx(a["at_cvar"]["cvar"], abs=3e-3)
    assert a["c_joint"] == pytest.approx(u2_F(1e-3 * a["t_joint_ms"], exp(SIGMA_B * N.ppf(0.9))), abs=5e-3), "c is the value-at-risk"


# ---------------------------------------------------------------- A4
def p_bad(m, sd):
    return N.sf((TOL - m) / sd) + N.cdf((-TOL - m) / sd)


def evsi_quad(T, s):
    m, sd = RATE * T, U_RATE * T
    w, sd_y = sd**2 / (sd**2 + s**2), sqrt(sd**2 + s**2)
    post = lambda y: min(C_BAD * p_bad(m + w * (y - m), sqrt(1 - w) * sd), C_FLY)
    with_look = integrate.quad(lambda y: post(y) * N.pdf(y, m, sd_y), m - 10 * sd_y, m + 10 * sd_y, limit=400)[0]
    return min(C_BAD * p_bad(m, sd), C_FLY) - with_look


def test_a4_value_of_information(res):
    a = res["a4"]
    s_panel = 0.556 / sqrt(768)
    for T, row in a["by_T"].items():
        p = p_bad(RATE * float(T), U_RATE * float(T))
        assert row["p_bad"] == pytest.approx(p, abs=1e-6)
        assert row["action"] == ("accept" if C_BAD * p < C_FLY else "fly again")
        assert row["evpi"] == pytest.approx(min(C_BAD * p, C_FLY) - C_FLY * p, abs=1e-6)
        assert row["evsi"] == pytest.approx(evsi_quad(float(T), s_panel), abs=0.01)
        assert -1e-9 <= row["evsi"] <= row["evpi"] + 1e-9, "0 <= EVSI <= EVPI"
    assert a["by_T"]["1.5"]["p_bad"] == pytest.approx(0.357, abs=0.001)
    assert a["by_T"]["1.5"]["evsi"] > C_LOOK > max(a["by_T"]["0.5"]["evsi"], a["by_T"]["3.0"]["evsi"])
    n = a["by_n"]
    assert n["1"] < 1e-3, "one pixel-frame cannot change the decision"
    assert n["1"] < n["15"] < n["100"] < n["768"] < a["by_T"]["1.5"]["evpi"]
    assert n["100"] == pytest.approx(evsi_quad(1.5, 0.0556), abs=0.01) and n["768"] == pytest.approx(a["by_T"]["1.5"]["evsi"])
    assert a["evsi_mc"] == pytest.approx(n["768"], abs=0.06), "simulation agrees with the integral"
    tie = optimize.brentq(lambda T: p_bad(RATE * T, U_RATE * T) - C_FLY / C_BAD, 0.5, 3.0)
    assert a["T_tie"] == pytest.approx(tie, abs=0.006) and a["evpi_max"] == pytest.approx(3.75)
    lo = optimize.brentq(lambda T: evsi_quad(T, s_panel) - C_LOOK, 0.9, tie)
    hi = optimize.brentq(lambda T: evsi_quad(T, s_panel) - C_LOOK, tie, 3.5)
    assert a["T_window"] == pytest.approx([lo, hi], abs=0.015)
    wp = a["T_window_perfect"]
    evpi_minus_look = lambda T: min(C_BAD * p_bad(RATE * T, U_RATE * T), C_FLY) - C_FLY * p_bad(RATE * T, U_RATE * T) - C_LOOK
    assert wp == pytest.approx([optimize.brentq(evpi_minus_look, 0.9, tie), optimize.brentq(evpi_minus_look, tie, 3.5)], abs=0.006)
    assert wp[0] < a["T_window"][0] < a["T_tie"] < a["T_window"][1] < wp[1], "a noisy look pays on a narrower range than a perfect one"


# ---------------------------------------------------------------- A5
def cycle_value(r, n_lines):
    """Value from a fresh start of: fly n_lines lines, revisit, repeat."""
    return (sum(GAMMA**k * r[k] for k in range(n_lines)) - GAMMA**n_lines * C_REVISIT) / (1 - GAMMA ** (n_lines + 1))


def test_a5_flight_mdp(res):
    a = res["a5"]
    r = [1 - (RATE**2 + U_RATE**2) * (k * k + k + 1 / 3) / TOL**2 for k in range(3)]
    assert a["r_line"] == pytest.approx(r)
    assert a["policy"] == ["continue", "revisit", "revisit"]
    assert a["V"][0] == pytest.approx(cycle_value(r, 1), abs=1e-6) and a["V"][1] == pytest.approx(-C_REVISIT + GAMMA * a["V"][0], abs=1e-6)
    assert a["V"][2] == pytest.approx(a["V"][1], abs=1e-6), "two stale states with the same action have the same value"
    assert 430 < a["sweeps"] < 450, "about log(1e10) / log(1 / gamma) sweeps"
    assert 0.02 < a["v_mc_se"] < 0.03
    assert a["contraction"] == pytest.approx(GAMMA, abs=1e-3), "value iteration converges at the rate gamma"
    assert a["greedy_n"]["1"] == ["continue", "continue", "land"], "with one minute left nothing is invested"
    assert a["greedy_n"]["2"] == a["greedy_n"]["4"] == a["policy"]
    v = a["v_fixed"]
    assert v["optimal"] == pytest.approx(a["V"][0], abs=1e-6)
    assert v["never revisit, land when stale"] == pytest.approx(r[0] + GAMMA * r[1], abs=1e-6)
    assert v["revisit only when stale"] == pytest.approx(cycle_value(r, 2), abs=1e-6)
    assert v["optimal"] > v["revisit only when stale"] > v["never revisit, land when stale"]
    assert abs(a["v_mc"] - a["V"][0]) < 4 * a["v_mc_se"] + 0.01, "the undiscounted simulation with random end agrees"
    c = a["corrected"]
    rc = [1 - U_RATE**2 * (k * k + k + 1 / 3) / TOL**2 for k in range(6)]
    assert c["r_line"] == pytest.approx(rc)
    values = [cycle_value(rc, n) for n in range(1, 6)]
    assert c["revisit_at"] == 1 + int(np.argmax(values)) == 3
    assert c["V0"] == pytest.approx(max(values), abs=1e-6) and c["V0"] > 1.5 * a["V"][0]
    assert c["share_on_reference"] == pytest.approx(0.25)


# ---------------------------------------------------------------- Part B
def test_b_abstention_on_a_flight(res):
    own = res["own"]
    assert "standin" in own
    if "n_frames" not in own:
        pytest.skip("no flight with a calibration in the data set; Part B did not run")
    for name in ("pixel", "smooth"):
        assert 0 <= own[name]["frac_abstained"] <= 1
    assert 0 <= own["hot"]["frac_abstained"] <= 1
    assert own["se_smooth_range"][0] <= own["se_smooth_range"][1]
    if own["standin"]:
        assert own["n_frames"] == 6 and own["has_truth"] and not own["irradiance_assumed"]
        px, sm, hot = own["pixel"], own["smooth"], own["hot"]
        assert 0.3 < px["frac_abstained"] < 0.7
        assert px["claimed"] < 0.85 * px["rmse_reported"], "selecting on a noisy standard error keeps the underestimated ones"
        assert px["rmse_reported"] == pytest.approx(px["rmse_abstained"], rel=0.08), "the per-pixel rule selected nothing real"
        assert sm["claimed"] == pytest.approx(sm["rmse_reported"], rel=0.12), "the pooled standard error is honest"
        assert sm["frac_abstained"] > 0.85, "with six frames the tolerance of 0.25 is met almost nowhere"
        assert own["rmse_all"] == pytest.approx(own["rms_se"], rel=0.1)
        assert hot["error_answered"] < 0.5 * hot["error_all"] and hot["cost_rule"] < hot["error_all"]
        assert 0.1 < hot["frac_abstained"] < 0.4 and hot["error_claimed"] > hot["error_answered"]
        # the stand-in is generated with a fixed seed and Part B draws no random numbers: the values are reproducible
        assert own["tolerance"] == 0.25
        assert own["rmse_all"] == pytest.approx(0.636 / sqrt(6), rel=0.03), "u(F) of one pixel-frame over the square root of six frames"
        assert own["rms_se"] == pytest.approx(0.261, abs=0.004) and own["se_smooth_range"] == pytest.approx([0.246, 0.276], abs=0.004)
        assert [px["frac_abstained"], px["claimed"], px["rmse_reported"], px["rmse_abstained"]] == pytest.approx([0.470, 0.193, 0.261, 0.254], abs=0.004)
        assert [sm["frac_abstained"], sm["claimed"], sm["rmse_reported"], sm["rmse_abstained"]] == pytest.approx([0.933, 0.248, 0.255, 0.258], abs=0.004)
        assert [hot["frac_abstained"], hot["error_all"], hot["error_claimed"], hot["cost_rule"]] == pytest.approx([0.225, 0.075, 0.049, 0.059], abs=0.002)
        assert hot["error_answered"] == pytest.approx(0.0177, abs=0.0005)
