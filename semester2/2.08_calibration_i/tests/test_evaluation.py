"""Unit tests of evaluation.py (Week 2.8), the evaluation module reused in later weeks.

Each function is checked against an independent computation: a closed form, a brute-force loop,
scipy, scikit-learn, or the function of the same name in uqcourse.metrics.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from uqcourse import metrics

WEEK = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluation_week_2_08", WEEK / "evaluation.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


@pytest.fixture(scope="module")
def binary():
    rng = np.random.default_rng(0)
    q = rng.beta(0.8, 1.2, 4000)                        # true probabilities
    y = (rng.random(4000) < q).astype(float)
    p = special.expit(2.0 * special.logit(q))           # overconfident forecasts
    return q, p, y


def test_only_numpy_and_scipy_are_imported():
    import ast
    tree = ast.parse((WEEK / "evaluation.py").read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots.add(node.module.split(".")[0])
    assert roots <= {"numpy", "scipy", "__future__"}
    assert all(callable(getattr(ev, name)) for name in ev.__all__)


# ------------------------------------------------------------------ reliability and ECE

def test_top_label():
    probs = np.array([[0.2, 0.5, 0.3], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    conf, correct = ev.top_label(probs, np.array([1, 2, 2]))
    assert conf == pytest.approx([0.5, 0.7, 0.8]) and correct.tolist() == [1.0, 0.0, 1.0]


@pytest.mark.parametrize("strategy, sk", [("width", "uniform"), ("mass", "quantile")])
@pytest.mark.parametrize("n_bins", [1, 5, 15, 40])
def test_reliability_curve_against_sklearn(binary, strategy, sk, n_bins):
    from sklearn.calibration import calibration_curve
    _, p, y = binary
    r = ev.reliability_curve(p, y, n_bins, strategy)
    freq, mean_p = calibration_curve(y, p, n_bins=n_bins, strategy=sk)
    assert r["freq"] == pytest.approx(freq) and r["mean_p"] == pytest.approx(mean_p)
    assert r["count"].sum() == len(p)
    if strategy == "mass":
        assert r["count"].max() - r["count"].min() <= 1


def test_reliability_curve_by_brute_force_and_edges():
    p = np.array([0.0, 0.1, 0.1, 0.25, 0.5, 0.5, 0.75, 1.0])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1.0])
    r = ev.reliability_curve(p, y, 4, "width")             # bins [0, .25], (.25, .5], (.5, .75], (.75, 1]
    assert r["count"].tolist() == [4, 2, 1, 1]
    assert r["mean_p"] == pytest.approx([0.1125, 0.5, 0.75, 1.0]) and r["freq"] == pytest.approx([0.25, 0.5, 1.0, 1.0])
    e = (y - p)[:4]
    assert r["stderr"][0] == pytest.approx(e.std(ddof=1) / 2) and np.isnan(r["stderr"][2])
    assert ev.ece(p, y, 4, "width") == pytest.approx((4 * 0.1375 + 2 * 0 + 0.25 + 0) / 8)
    assert ev.ece(p, y, 4, "width", norm=2) == pytest.approx(np.sqrt((4 * 0.1375**2 + 0.25**2) / 8))
    with pytest.raises(ValueError):
        ev.bin_edges(p, 4, "other")


def test_ece_one_bin_is_calibration_in_the_large(binary):
    _, p, y = binary
    assert ev.ece(p, y, 1) == pytest.approx(abs(y.mean() - p.mean()))
    assert ev.ece(p, y, 1, "mass", norm=2) == pytest.approx(abs(y.mean() - p.mean()))


def test_ece_of_confidence_with_top_label():
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 2, (3000, 4))
    probs = special.softmax(logits, axis=1)
    labels = np.array([rng.choice(4, p=row) for row in special.softmax(logits / 2, axis=1)])   # truth is softer
    conf, correct = ev.top_label(probs, labels)
    assert conf.mean() - correct.mean() > 0.1                       # overconfident
    assert ev.ece(conf, correct, 15) >= abs(conf.mean() - correct.mean()) - 1e-12


def test_ece_of_a_calibrated_forecaster_is_not_zero_and_follows_the_formula():
    rng = np.random.default_rng(2)
    n, n_bins, reps = 1000, 20, 400
    vals, sq = [], []
    for _ in range(reps):
        p = rng.random(n)
        y = (rng.random(n) < p).astype(float)
        vals.append(ev.ece(p, y, n_bins, "mass"))
        sq.append(ev.ece_debiased(p, y, n_bins, "width", squared=True))
    formula = ev.ece_if_calibrated(rng.random(n), n_bins, "mass")["formula"]
    assert np.mean(vals) == pytest.approx(formula, rel=0.04)        # sqrt(2 B / (pi n)) * mean sigma_b
    assert formula == pytest.approx(np.sqrt(2 * n_bins / (np.pi * n)) * 0.39, rel=0.05)
    assert abs(np.mean(sq)) < 4 * np.std(sq) / np.sqrt(reps)        # the debiased square is centred on zero
    assert np.mean(vals) > 0.03


def test_ece_if_calibrated_simulation(binary):
    q, _, _ = binary
    out = ev.ece_if_calibrated(q, 10, "mass", n_sim=300, rng=5)
    assert out["mean"] == pytest.approx(out["formula"], rel=0.06)
    assert out["quantiles"][0] < out["mean"] < out["quantiles"][1]
    assert ev.ece_if_calibrated(q, 10, "mass")["mean"] is None
    assert ev.ece_if_calibrated(q, 10, "mass", n_sim=20, rng=5) == ev.ece_if_calibrated(q, 10, "mass", n_sim=20, rng=5)


def test_debiased_square_is_unbiased_for_fixed_bins():
    # forecasts take three values; truth differs from them by known amounts
    rng = np.random.default_rng(3)
    levels, truth, n = np.array([0.2, 0.5, 0.8]), np.array([0.3, 0.5, 0.65]), 300
    target = np.mean((truth - levels) ** 2)
    plug, deb = [], []
    for _ in range(3000):
        k = rng.integers(0, 3, n)
        y = (rng.random(n) < truth[k]).astype(float)
        plug.append(ev.ece(levels[k], y, 3, "width", norm=2) ** 2)
        deb.append(ev.ece_debiased(levels[k], y, 3, "width", squared=True))
    se = np.std(deb) / np.sqrt(len(deb))
    assert abs(np.mean(deb) - target) < 4 * se
    assert np.mean(plug) - target > 6 * se                          # the plug-in square is biased upwards
    assert np.mean(plug) - target == pytest.approx(np.sum(truth * (1 - truth)) / n, rel=0.15)
    v = deb[0]
    y = (rng.random(n) < truth[k]).astype(float)
    assert ev.ece_debiased(levels[k], y, 3) == pytest.approx(np.sign(ev.ece_debiased(levels[k], y, 3, squared=True))
                                                            * np.sqrt(abs(ev.ece_debiased(levels[k], y, 3, squared=True))))
    assert np.isfinite(v)


def test_binary_scores(binary):
    _, p, y = binary
    assert ev.brier_score(p, y) == pytest.approx(np.mean((p - y) ** 2))
    ls = ev.log_score_binary(p, y)
    assert ls == pytest.approx(-np.log(np.where(y == 1, p, 1 - p)))
    assert ev.log_score_binary(np.array([0.0, 1.0, 0.0]), np.array([0, 1, 1])).tolist() == [0.0, 0.0, np.inf]
    probs = np.column_stack([1 - p, p])
    assert ev.log_score_categorical(probs, y.astype(int)) == pytest.approx(ls)


# ------------------------------------------------------------------ regression

def test_functions_shared_with_uqcourse_metrics_agree():
    rng = np.random.default_rng(4)
    mu, sigma, y = rng.normal(0, 1, 50), rng.uniform(0.5, 2, 50), rng.normal(0, 2, 50)
    assert ev.pit_gaussian(mu, sigma, y) == pytest.approx(metrics.pit_gaussian(mu, sigma, y))
    assert ev.crps_gaussian(mu, sigma, y) == pytest.approx(metrics.crps_gaussian(mu, sigma, y))
    lo, hi = mu - 1.5 * sigma, mu + 1.5 * sigma
    assert ev.interval_score(lo, hi, y, 0.1) == pytest.approx(metrics.interval_score(lo, hi, y, 0.1))
    for k, n, a in ((0, 10, 0.05), (10, 10, 0.05), (37, 50, 0.1), (1, 400, 0.001)):
        assert ev.clopper_pearson(k, n, a) == pytest.approx(metrics.clopper_pearson(k, n, a))
    c = ev.coverage(lo, hi, y, alpha=0.1)
    assert c["coverage"] == pytest.approx(metrics.empirical_coverage(lo, hi, y)) and c["n"] == 50
    assert tuple(c["ci"]) == pytest.approx(metrics.clopper_pearson(c["k"], 50, 0.1))
    ens = rng.normal(0, 1, 40)
    assert ev.crps_ensemble(ens, 0.3) == pytest.approx(metrics.crps_ensemble(ens, 0.3))
    assert isinstance(ev.crps_ensemble(ens, 0.3), float)
    many = rng.normal(0, 1, (6, 40))
    out = ev.crps_ensemble(many, y[:6])
    assert out == pytest.approx([metrics.crps_ensemble(many[i], y[i]) for i in range(6)])


def test_clopper_pearson_is_exact():
    lo, hi = ev.clopper_pearson(37, 50, 0.1)
    assert stats.binom.sf(36, 50, lo) == pytest.approx(0.05) and stats.binom.cdf(37, 50, hi) == pytest.approx(0.05)


def test_scores_against_definitions():
    mu, sigma, y = 1.0, 2.0, 2.5
    assert float(ev.log_score_gaussian(mu, sigma, y)) == pytest.approx(-stats.norm.logpdf(y, mu, sigma))
    assert float(ev.log_score_gaussian(mu, sigma, y)) == pytest.approx(1.893, abs=0.0005)          # Week 1.11, worked example
    brute = integrate.quad(lambda t: (stats.norm.cdf(t, mu, sigma) - (t >= y)) ** 2, -30, 30, points=[y])[0]
    assert float(ev.crps_gaussian(mu, sigma, y)) == pytest.approx(brute, abs=1e-6)
    assert ev.interval_score(1 - 3.92, 1 + 3.92, 7.0) == pytest.approx(7.84 + 40 * (7.0 - 4.92))
    big = np.random.default_rng(5).normal(mu, sigma, 20000)
    assert ev.crps_ensemble(big, y) == pytest.approx(brute, abs=0.02)


def test_pit_uniformity():
    rng = np.random.default_rng(6)
    z = rng.standard_normal(5000)
    good = ev.pit_uniformity(stats.norm.cdf(z))
    narrow = ev.pit_uniformity(stats.norm.cdf(z / 0.6))              # forecast sd 0.6 of the truth
    wide = ev.pit_uniformity(stats.norm.cdf(z / 1.6))
    assert good["p_value"] > 0.001 and good["var"] == pytest.approx(1 / 12, abs=0.004) and good["area"] < 0.02
    assert narrow["var"] > 1 / 12 + 0.02 and wide["var"] < 1 / 12 - 0.02
    assert narrow["p_value"] < 1e-6 and wide["p_value"] < 1e-6
    assert narrow["ks"] == pytest.approx(stats.kstest(stats.norm.cdf(z / 0.6), "uniform").statistic)
    t = np.arange(1, 100) / 100                                       # population value of the area for sd ratio 0.6
    area = np.mean(np.abs(stats.norm.cdf(0.6 * stats.norm.ppf(t)) - t))
    assert narrow["area"] == pytest.approx(area, abs=0.01)
    assert narrow["cal_sq"] == pytest.approx(np.mean((stats.norm.cdf(0.6 * stats.norm.ppf(t)) - t) ** 2), abs=0.002)


def test_pit_ensemble_and_rank_histogram():
    rng = np.random.default_rng(7)
    n, m = 20_000, 9
    ens = rng.standard_normal((n, m))
    y = rng.standard_normal(n)
    counts = ev.rank_histogram(ens, y)
    assert counts.shape == (m + 1,) and counts.sum() == n
    assert stats.chisquare(counts).pvalue > 0.001                     # exchangeable: flat
    assert counts.tolist() == [int(np.sum(np.sum(ens < y[:, None], axis=1) == k)) for k in range(m + 1)]
    narrow = ev.rank_histogram(0.5 * ens, y)
    assert narrow[0] > 1.5 * n / (m + 1) and narrow[-1] > 1.5 * n / (m + 1) and narrow[m // 2] < n / (m + 1)
    biased = ev.rank_histogram(ens + 1.0, y)
    assert biased[0] > 3 * biased[-1]
    u = ev.pit_ensemble(ens, y, rng=0)
    assert ev.pit_uniformity(u)["p_value"] > 0.001 and 0 <= u.min() and u.max() <= 1
    # ties are broken at random: a constant ensemble equal to the outcome spreads over all ranks
    ties = ev.rank_histogram(np.zeros((6000, 3)), np.zeros(6000), rng=1)
    assert ties.min() > 1300 and ties.sum() == 6000


def test_spread_skill():
    rng = np.random.default_rng(8)
    n = 40_000
    sigma = rng.uniform(0.2, 1.0, n)
    err = sigma * rng.standard_normal(n)
    good = ev.spread_skill(sigma, err, 10)
    assert good["count"].sum() == n and np.all(np.diff(good["spread"]) > 0)
    assert good["rmse"] == pytest.approx(good["spread"], rel=0.06)
    assert good["ratio"] == pytest.approx(1.0, abs=0.02) and good["slope"] == pytest.approx(1.0, abs=0.05)
    narrow = ev.spread_skill(sigma / 1.5, err, 10)
    assert narrow["ratio"] == pytest.approx(1 / 1.5, abs=0.02) and narrow["slope"] == pytest.approx(1.0, abs=0.05)
    blind = ev.spread_skill(sigma, rng.permutation(err), 10)           # spread unrelated to the error
    assert blind["ratio"] == pytest.approx(1.0, abs=0.02) and abs(blind["slope"]) < 0.08
    g0 = np.argsort(sigma, kind="stable")[: n // 10]
    assert good["spread"][0] == pytest.approx(np.sqrt(np.mean(sigma[g0] ** 2)))
    assert good["rmse"][0] == pytest.approx(np.sqrt(np.mean(err[g0] ** 2)))


# ------------------------------------------------------------------ recalibration

def test_temperature_binary(binary):
    _, p, y = binary
    z = special.logit(p)
    T = ev.fit_temperature(z, y)
    nll = lambda t: np.mean(ev.log_score_binary(special.expit(z / t), y))
    T_ref = optimize.minimize_scalar(nll, bounds=(0.05, 20), method="bounded", options=dict(xatol=1e-10)).x
    assert T == pytest.approx(T_ref, rel=1e-5)
    assert T == pytest.approx(2.0, rel=0.08)                           # the forecasts were made with logits doubled
    q = ev.apply_temperature(z, T)
    assert np.sum(z * (y - q)) == pytest.approx(0, abs=1e-6 * len(z))  # the likelihood equation
    assert np.array_equal(q > 0.5, p > 0.5)                            # decisions are unchanged
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=1000).fit(z[:, None], y)
    assert 1 / lr.coef_[0, 0] == pytest.approx(T, rel=1e-4)


def test_temperature_multiclass_against_scipy_and_sklearn():
    rng = np.random.default_rng(9)
    n, k = 3000, 5
    Z = rng.normal(0, 3, (n, k))
    labels = np.array([rng.choice(k, p=row) for row in special.softmax(Z / 2.5, axis=1)])
    T = ev.fit_temperature(Z, labels)
    nll = lambda t: np.mean(ev.log_score_categorical(special.softmax(Z / t, axis=1), labels))
    T_ref = optimize.minimize_scalar(nll, bounds=(0.05, 20), method="bounded", options=dict(xatol=1e-10)).x
    assert T == pytest.approx(T_ref, rel=1e-5) and T == pytest.approx(2.5, rel=0.08)
    P = ev.apply_temperature(Z, T)
    assert P.sum(axis=1) == pytest.approx(np.ones(n))
    assert np.mean(np.sum(P * Z, axis=1)) == pytest.approx(np.mean(Z[np.arange(n), labels]), abs=1e-7)
    assert np.array_equal(P.argmax(axis=1), Z.argmax(axis=1))
    # a binary problem written with two columns gives the same temperature as its log-odds
    z = rng.normal(0, 2, 500); yb = (rng.random(500) < special.expit(z / 1.7)).astype(int)
    assert ev.fit_temperature(np.column_stack([np.zeros(500), z]), yb) == pytest.approx(ev.fit_temperature(z, yb))
    try:
        from sklearn.calibration import _TemperatureScaling
    except ImportError:
        return
    ts = _TemperatureScaling().fit(Z, labels)
    assert 1 / ts.beta_ == pytest.approx(T, rel=2e-3)


def test_temperature_degenerate_cases():
    z = np.array([-2.0, -1.0, 1.0, 3.0])
    assert ev.fit_temperature(z, np.array([0, 0, 1, 1])) == 0.0         # all correct: no finite maximum
    assert ev.fit_temperature(z, np.array([1, 1, 0, 0])) == float("inf")  # worse than chance
    assert 0 < ev.fit_temperature(z, np.array([0, 1, 1, 1])) < np.inf


def test_pav_and_isotonic_against_sklearn():
    from sklearn.isotonic import IsotonicRegression, isotonic_regression
    rng = np.random.default_rng(10)
    assert ev.pav([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4]
    assert ev.pav([3, 2, 1]).tolist() == [2, 2, 2]
    assert ev.pav([1, 0], [3, 1]).tolist() == [0.75, 0.75]
    for n in (7, 200, 3000):
        y = rng.normal(np.linspace(0, 1, n), 0.5)
        w = rng.uniform(0.2, 2, n)
        fit = ev.pav(y, w)
        assert fit == pytest.approx(isotonic_regression(y, sample_weight=w), abs=1e-12)
        assert np.all(np.diff(fit) >= 0)
    x = np.round(rng.random(2000), 2)                                    # many tied scores
    y = (rng.random(2000) < x**2).astype(float)
    model = ev.fit_isotonic(x, y)
    sk = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)
    grid = np.concatenate([rng.random(500), [-0.5, 0, 1, 1.5]])
    assert ev.apply_isotonic(model, grid) == pytest.approx(sk.predict(grid), abs=1e-12)
    # calibrated on its own data: on every block the fitted value is the observed frequency
    g = ev.apply_isotonic(model, x)
    for v in np.unique(g):
        assert y[g == v].mean() == pytest.approx(v)
    # brute force: PAV minimises the squared error among non-decreasing sequences
    y5 = np.array([0.3, 0.1, 0.6, 0.5, 0.4])
    cons = [dict(type="ineq", fun=lambda g, i=i: g[i + 1] - g[i]) for i in range(4)]
    ref = optimize.minimize(lambda g: np.sum((g - y5) ** 2), np.full(5, 0.4), constraints=cons).x
    assert ev.pav(y5) == pytest.approx(ref, abs=1e-5)


def test_sigma_scale_is_the_maximum_likelihood_value():
    rng = np.random.default_rng(11)
    sigma = rng.uniform(0.5, 2, 4000)
    y = 1.4 * sigma * rng.standard_normal(4000)
    s = ev.fit_sigma_scale(0.0, sigma, y)
    ref = optimize.minimize_scalar(lambda t: np.mean(ev.log_score_gaussian(0.0, t * sigma, y)), bounds=(0.2, 5), method="bounded",
                                   options=dict(xatol=1e-10)).x
    assert s == pytest.approx(ref, rel=1e-5) and s == pytest.approx(1.4, rel=0.04)


def test_pit_recalibration():
    rng = np.random.default_rng(12)
    z_cal, z_test = 1.5 * rng.standard_t(5, 3000), 1.5 * rng.standard_t(5, 20_000)
    model = ev.fit_pit_recalibration(stats.norm.cdf(z_cal))
    before = ev.pit_uniformity(stats.norm.cdf(z_test))
    after = ev.pit_uniformity(ev.apply_pit_recalibration(model, stats.norm.cdf(z_test)))
    assert before["area"] > 0.05 and after["area"] < 0.015
    assert ev.apply_pit_recalibration(model, [0.0, 1.0]).tolist() == [0.0, 1.0]
    levels = np.array([0.05, 0.5, 0.95])
    asked = ev.recalibrated_quantile(model, levels)
    assert ev.apply_pit_recalibration(model, asked) == pytest.approx(levels, abs=1e-12)     # inverse of the map
    assert asked[0] < 0.05 and asked[2] > 0.95                                               # too-narrow forecasts: ask further out
    lo, hi = stats.norm.ppf(asked[0]), stats.norm.ppf(asked[2])
    cov = ev.coverage(lo, hi, z_test, alpha=0.001)
    assert cov["ci"][0] < 0.90 < cov["ci"][1]
    assert np.mean(np.abs(z_test) < 1.645) < 0.80                                            # before: far from 90 %
    with pytest.raises(ValueError):
        ev.fit_pit_recalibration([0.3])
