"""Evaluation of probabilistic predictions: calibration, sharpness, scores and recalibration.

Written in Week 2.8 and reused for the rest of the course. The file is self-contained and
imports only numpy and scipy.

Conventions
-----------
* Scores are **negatively oriented**: smaller is better (as in ``uqcourse.metrics`` and Week 1.11).
* ``p`` is a forecast probability of the event ``y = 1``; ``y`` is 0 or 1. For a multi-class
  classifier, :func:`top_label` turns ``(probabilities, labels)`` into ``(confidence, correct)``,
  which every binary function below accepts as ``(p, y)``.
* Bins are ``(lower, upper]`` with the first bin closed at its lower edge, as in
  ``sklearn.calibration.calibration_curve``. ``strategy="width"`` gives equal-width bins on
  [0, 1]; ``strategy="mass"`` gives bins with equal numbers of cases (edges at empirical quantiles).
* Functions with the same name as a function in ``uqcourse.metrics`` return the same values.

Contents
--------
classification   top_label, bin_edges, reliability_curve, ece, ece_debiased, ece_if_calibrated,
                 brier_score, log_score_binary, log_score_categorical
regression       pit_gaussian, pit_ensemble, pit_uniformity, spread_skill, rank_histogram,
                 clopper_pearson, coverage, interval_score, crps_gaussian, crps_ensemble,
                 log_score_gaussian
recalibration    fit_temperature, apply_temperature, pav, fit_isotonic, apply_isotonic,
                 fit_sigma_scale, fit_pit_recalibration, apply_pit_recalibration,
                 recalibrated_quantile
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats

__all__ = [
    "top_label", "bin_edges", "reliability_curve", "ece", "ece_debiased", "ece_if_calibrated",
    "brier_score", "log_score_binary", "log_score_categorical",
    "pit_gaussian", "pit_ensemble", "pit_uniformity", "spread_skill", "rank_histogram",
    "clopper_pearson", "coverage", "interval_score", "crps_gaussian", "crps_ensemble",
    "log_score_gaussian",
    "fit_temperature", "apply_temperature", "pav", "fit_isotonic", "apply_isotonic",
    "fit_sigma_scale", "fit_pit_recalibration", "apply_pit_recalibration", "recalibrated_quantile",
]


# ----------------------------------------------------------------------------------------------
# Classification: reliability and calibration error
# ----------------------------------------------------------------------------------------------

def top_label(probs, labels):
    """Confidence and correctness of the most probable class.

    Parameters
    ----------
    probs : array (n, K) of class probabilities.
    labels : array (n,) of integer class labels in 0..K-1.

    Returns
    -------
    confidence : array (n,), the largest probability of each row.
    correct : array (n,) of 0.0 or 1.0, whether the most probable class is the label.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    pred = probs.argmax(axis=1)
    return probs[np.arange(len(probs)), pred], (pred == labels).astype(float)


def bin_edges(p, n_bins: int = 15, strategy: str = "width") -> np.ndarray:
    """Edges of ``n_bins`` bins: equal width on [0, 1] ("width") or equal counts ("mass")."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if strategy == "width":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "mass":
        return np.percentile(np.asarray(p, dtype=float), np.linspace(0.0, 1.0, n_bins + 1) * 100)   # as scikit-learn
    raise ValueError("strategy must be 'width' or 'mass'")


def _bin_index(p, edges):
    """Bin index of each forecast for bins (lower, upper]; values at or below edges[1] go to bin 0."""
    return np.searchsorted(edges[1:-1], p, side="left")


def reliability_curve(p, y, n_bins: int = 15, strategy: str = "width") -> dict:
    """Binned reliability curve.

    Returns a dict of arrays over the **non-empty** bins:

    ``mean_p``   mean forecast probability in the bin,
    ``freq``     observed frequency of ``y = 1`` in the bin,
    ``count``    number of cases,
    ``stderr``   standard error of ``freq - mean_p`` from the sample variance of ``y - p`` in the
                 bin (``nan`` for a bin with one case),
    ``lower``, ``upper``   the bin's edges.

    A calibrated forecaster has ``freq`` equal to ``mean_p`` up to sampling error.
    """
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if p.shape != y.shape:
        raise ValueError("p and y must have the same length")
    edges = bin_edges(p, n_bins, strategy)
    idx = _bin_index(p, edges)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    e = y - p
    sum_e = np.bincount(idx, weights=e, minlength=n_bins)
    sum_e2 = np.bincount(idx, weights=e * e, minlength=n_bins)
    keep = count > 0
    c = count[keep].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_e = (sum_e2[keep] - sum_e[keep] ** 2 / c) / (c - 1)      # sample variance of y - p
        stderr = np.sqrt(np.clip(var_e, 0, None) / c)
    stderr = np.where(c > 1, stderr, np.nan)
    return dict(mean_p=sum_p[keep] / c, freq=sum_y[keep] / c, count=count[keep], stderr=stderr,
                lower=edges[:-1][keep], upper=edges[1:][keep])


def ece(p, y, n_bins: int = 15, strategy: str = "width", norm: int = 1) -> float:
    """Plug-in binned calibration error.

    ``norm=1``: the expected calibration error, sum over bins of (count / n) * |freq - mean_p|.
    ``norm=2``: the root of sum over bins of (count / n) * (freq - mean_p)**2.

    The estimator is biased. Within-bin averaging hides miscalibration of opposite signs
    (downwards, does not vanish with n); sampling noise of ``freq`` adds a positive term of order
    sqrt(n_bins / n) (upwards). A calibrated forecaster does not score zero:
    see :func:`ece_if_calibrated` and :func:`ece_debiased`.
    """
    r = reliability_curve(p, y, n_bins, strategy)
    w = r["count"] / r["count"].sum()
    gap = r["freq"] - r["mean_p"]
    if norm == 1:
        return float(np.sum(w * np.abs(gap)))
    if norm == 2:
        return float(np.sqrt(np.sum(w * gap**2)))
    raise ValueError("norm must be 1 or 2")


def ece_debiased(p, y, n_bins: int = 15, strategy: str = "width", squared: bool = False) -> float:
    """Debiased estimate of the binned squared calibration error, or its signed root.

    In each bin with at least two cases the squared gap is reduced by the estimated variance of
    the gap, s_b**2 / n_b, where s_b**2 is the sample variance of ``y - p`` in the bin. For fixed
    bin edges and independent cases this makes the estimate of
    sum_b P(bin b) * (E[y - p | bin b])**2 exactly unbiased, up to bins holding a single case.

    ``squared=True`` returns that estimate, which can be negative. Otherwise the return value is
    ``sign(v) * sqrt(|v|)``: comparable with ``ece(..., norm=2)``, and negative when the plug-in
    value is smaller than its own noise. Do not clip before averaging over repetitions.
    """
    r = reliability_curve(p, y, n_bins, strategy)
    w = r["count"] / r["count"].sum()
    var_gap = np.where(r["count"] > 1, np.nan_to_num(r["stderr"]) ** 2, 0.0)
    v = float(np.sum(w * ((r["freq"] - r["mean_p"]) ** 2 - var_gap)))
    return v if squared else float(np.sign(v) * np.sqrt(abs(v)))


def ece_if_calibrated(p, n_bins: int = 15, strategy: str = "width", n_sim: int = 0, rng=None,
                      quantiles=(0.05, 0.95)) -> dict:
    """What the plug-in ECE (norm 1) of these forecasts would be if they were perfectly calibrated.

    ``formula``   the large-sample expectation sqrt(2 / (pi n)) * sum_b sqrt(w_b) * sigma_b, with
                  w_b the fraction of cases in bin b and sigma_b**2 the mean of p (1 - p) in it
                  (Week 2.8, Result 1). For equal-mass bins it is sqrt(2 n_bins / (pi n)) times the
                  mean of sigma_b.
    ``mean``, ``quantiles``   if ``n_sim > 0``: mean and quantiles of the ECE over ``n_sim`` sets of
                  outcomes drawn as Bernoulli(p) (consistency resampling), otherwise ``None``.

    An observed ECE inside the simulated range is what a calibrated forecaster produces.
    """
    p = np.asarray(p, dtype=float).ravel()
    n = len(p)
    edges = bin_edges(p, n_bins, strategy)
    idx = _bin_index(p, edges)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    sum_v = np.bincount(idx, weights=p * (1 - p), minlength=n_bins)
    keep = count > 0
    sigma_b = np.sqrt(sum_v[keep] / count[keep])
    formula = float(np.sqrt(2 / (np.pi * n)) * np.sum(np.sqrt(count[keep] / n) * sigma_b))
    out = dict(formula=formula, mean=None, quantiles=None)
    if n_sim > 0:
        rng = np.random.default_rng(rng)
        sum_p = np.bincount(idx, weights=p, minlength=n_bins)
        sims = np.empty(n_sim)
        for k in range(n_sim):
            sum_y = np.bincount(idx, weights=(rng.random(n) < p).astype(float), minlength=n_bins)
            sims[k] = np.sum(np.abs(sum_y - sum_p)) / n
        out["mean"] = float(sims.mean())
        out["quantiles"] = [float(q) for q in np.quantile(sims, quantiles)]
    return out


def brier_score(p, y) -> float:
    """Mean Brier score (p - y)**2 of binary forecasts. Lower is better."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_score_binary(p, y) -> np.ndarray:
    """Logarithmic score -log(probability given to the outcome) of each binary forecast, in nats.

    Infinite where the forecast gave probability zero to what happened. Nothing is clipped.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return -(special.xlogy(y, p) + special.xlog1py(1 - y, -p))


def log_score_categorical(probs, labels) -> np.ndarray:
    """Logarithmic score -log(probability of the true class) of each row of ``probs``, in nats."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    with np.errstate(divide="ignore"):
        return -np.log(probs[np.arange(len(probs)), labels])


# ----------------------------------------------------------------------------------------------
# Regression: PIT, spread and skill, ranks, coverage, scores
# ----------------------------------------------------------------------------------------------

def pit_gaussian(mu, sigma, y) -> np.ndarray:
    """Probability integral transform values of Gaussian forecasts; uniform if calibrated."""
    return stats.norm.cdf((np.asarray(y) - np.asarray(mu)) / np.asarray(sigma))


def pit_ensemble(samples, y, rng=None) -> np.ndarray:
    """Randomised PIT values of ensemble forecasts.

    ``samples`` has shape (n, M), one row of M members per case; ``y`` has shape (n,). The PIT is
    drawn uniformly between rank / (M + 1) and (rank + 1) / (M + 1), where rank is the number of
    members below the outcome (ties broken at random). It is uniform on (0, 1) if the outcome is
    exchangeable with the members.
    """
    rng = np.random.default_rng(rng)
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    rank = _ranks(samples, np.asarray(y, dtype=float), rng)
    return (rank + rng.random(len(rank))) / (samples.shape[1] + 1)


def pit_uniformity(u, n_levels: int = 99) -> dict:
    """How far a set of PIT values is from uniform.

    ``ks``        Kolmogorov–Smirnov distance sup |G(t) - t| of the empirical distribution G,
    ``p_value``   its p-value for independent cases (dependent cases make it too small),
    ``area``      mean of |G(t) - t| over ``n_levels`` evenly spaced levels: the average gap between
                  nominal and observed coverage of one-sided intervals,
    ``cal_sq``    mean of (G(t) - t)**2 over the same levels (the calibration error of
                  Kuleshov, Fenner & Ermon, with equal weights),
    ``mean``, ``var``   of the PIT values; 1/2 and 1/12 if uniform. A variance above 1/12 means
                  forecasts that are too narrow, below 1/12 too wide.
    """
    u = np.sort(np.asarray(u, dtype=float).ravel())
    ks = stats.kstest(u, "uniform")
    levels = np.arange(1, n_levels + 1) / (n_levels + 1)
    G = np.searchsorted(u, levels, side="right") / len(u)
    return dict(ks=float(ks.statistic), p_value=float(ks.pvalue), area=float(np.mean(np.abs(G - levels))),
                cal_sq=float(np.mean((G - levels) ** 2)), mean=float(u.mean()), var=float(u.var()))


def spread_skill(sigma, error, n_bins: int = 10, by=None) -> dict:
    """Spread against skill in bins of equal count, ordered by predicted standard deviation.

    With ``by`` given (one value per case, for example a covariate), the cases are ordered by it
    instead: this is how a forecast with constant spread is examined.

    ``sigma`` is the predictive standard deviation of each case and ``error`` the difference
    between outcome and predictive mean. Returns arrays over the bins

    ``spread``   root of the mean predicted variance,
    ``rmse``     root of the mean squared error,
    ``count``,

    and the scalars ``ratio`` = overall spread / overall RMSE (1 if the variances are right on
    average, below 1 if the forecasts are too narrow) and ``slope``, the least-squares slope of
    log rmse on log spread over the bins (1 if the predicted spread orders the errors correctly
    and proportionally, 0 if it carries no information, ``nan`` if the spread is the same in
    every bin).

    For an ensemble of M members whose mean is the point forecast, multiply the ensemble standard
    deviation by sqrt((M + 1) / M) first: the outcome and the ensemble mean both scatter.
    """
    sigma = np.asarray(sigma, dtype=float).ravel()
    error = np.asarray(error, dtype=float).ravel()
    order = np.argsort(sigma if by is None else np.asarray(by, dtype=float).ravel(), kind="stable")
    groups = np.array_split(order, n_bins)
    spread = np.array([np.sqrt(np.mean(sigma[g] ** 2)) for g in groups])
    rmse = np.array([np.sqrt(np.mean(error[g] ** 2)) for g in groups])
    count = np.array([len(g) for g in groups])
    varies = n_bins > 1 and np.ptp(spread) > 1e-12 * spread.mean()
    slope = float(np.polyfit(np.log(spread), np.log(rmse), 1)[0]) if varies else float("nan")
    return dict(spread=spread, rmse=rmse, count=count,
                ratio=float(np.sqrt(np.mean(sigma**2)) / np.sqrt(np.mean(error**2))), slope=slope)


def _ranks(samples, y, rng):
    below = np.sum(samples < y[:, None], axis=1)
    ties = np.sum(samples == y[:, None], axis=1)
    return below + (rng.integers(0, ties + 1) if np.any(ties) else 0)


def rank_histogram(samples, y, rng=None) -> np.ndarray:
    """Counts of the rank of each outcome among its M ensemble members.

    ``samples`` has shape (n, M), ``y`` shape (n,). Returns M + 1 counts: entry k is the number of
    cases with exactly k members below the outcome (ties broken at random). Flat if outcome and
    members are exchangeable; U-shaped for an ensemble that is too narrow, hump-shaped for one
    that is too wide, sloped for a biased one.
    """
    rng = np.random.default_rng(rng)
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    rank = _ranks(samples, np.asarray(y, dtype=float), rng)
    return np.bincount(rank, minlength=samples.shape[1] + 1)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) confidence interval for a binomial proportion."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def coverage(lower, upper, y, alpha: float = 0.05) -> dict:
    """Empirical coverage of intervals [lower, upper] with its exact binomial interval.

    Returns ``coverage`` (fraction of outcomes inside), the counts ``k`` and ``n``, and ``ci``, the
    Clopper–Pearson (1 - alpha) interval for the coverage probability. The interval assumes
    independent cases.
    """
    lower, upper, y = np.broadcast_arrays(lower, upper, y)
    inside = (lower <= y) & (y <= upper)
    k, n = int(inside.sum()), int(inside.size)
    return dict(coverage=k / n, k=k, n=n, ci=list(clopper_pearson(k, n, alpha)))


def interval_score(lower, upper, y, alpha: float = 0.05) -> float:
    """Mean interval (Winkler) score of central (1 - alpha) intervals. Lower is better."""
    lower, upper, y = map(np.asarray, (lower, upper, y))
    return float(np.mean((upper - lower) + 2.0 / alpha * np.clip(lower - y, 0, None)
                         + 2.0 / alpha * np.clip(y - upper, 0, None)))


def crps_gaussian(mu, sigma, y) -> np.ndarray:
    """Closed-form CRPS of each Gaussian forecast. Lower is better."""
    mu, sigma, y = map(np.asarray, (mu, sigma, y))
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_ensemble(samples, y):
    """CRPS of ensemble forecasts, E|X - y| - 0.5 E|X - X'|, in O(M log M) per case.

    One-dimensional ``samples`` with a scalar ``y`` returns a float (as
    ``uqcourse.metrics.crps_ensemble``). ``samples`` of shape (n, M) with ``y`` of shape (n,)
    returns an array of n values.
    """
    s = np.sort(np.atleast_2d(np.asarray(samples, dtype=float)), axis=1)
    yy = np.atleast_1d(np.asarray(y, dtype=float))
    m = s.shape[1]
    term1 = np.mean(np.abs(s - yy[:, None]), axis=1)
    term2 = np.sum((2 * np.arange(1, m + 1) - m - 1) * s, axis=1) / m**2
    out = term1 - term2
    return float(out[0]) if np.ndim(samples) == 1 else out


def log_score_gaussian(mu, sigma, y) -> np.ndarray:
    """Logarithmic score -log N(y; mu, sigma**2) of each Gaussian forecast, in nats."""
    mu, sigma, y = map(np.asarray, (mu, sigma, y))
    return 0.5 * np.log(2 * np.pi * sigma**2) + (y - mu) ** 2 / (2 * sigma**2)


# ----------------------------------------------------------------------------------------------
# Recalibration
# ----------------------------------------------------------------------------------------------

def _as_logit_matrix(logits):
    z = np.asarray(logits, dtype=float)
    return np.column_stack([np.zeros_like(z), z]) if z.ndim == 1 else z


def apply_temperature(logits, T: float) -> np.ndarray:
    """Probabilities after dividing the logits by the temperature ``T``.

    ``logits`` of shape (n,) are binary log-odds and the result is the probability of ``y = 1``;
    ``logits`` of shape (n, K) give softmax probabilities of shape (n, K).
    """
    z = np.asarray(logits, dtype=float)
    if z.ndim == 1:
        return special.expit(z / T)
    return special.softmax(z / T, axis=1)


def fit_temperature(logits, labels, tol: float = 1e-10, max_iter: int = 100) -> float:
    """Maximum-likelihood temperature.

    Minimises the mean logarithmic score of softmax(logits / T) over T by Newton's method in
    beta = 1 / T, in which the objective is convex (Week 2.8, Result 2). ``logits`` of shape (n,)
    are binary log-odds with ``labels`` in {0, 1}; shape (n, K) with integer labels otherwise.

    Returns ``inf`` if the data ask for beta <= 0 (the logits are no better than chance on this
    set) and 0.0 if they ask for beta -> infinity (every case is classified correctly: the
    likelihood has no finite maximum).
    """
    Z = _as_logit_matrix(logits)
    labels = np.asarray(labels).astype(int)
    n = len(Z)
    z_true = Z[np.arange(n), labels]
    if np.all(z_true >= Z.max(axis=1)) and np.any(z_true > Z.min(axis=1)):
        return 0.0                                            # separable: beta -> infinity

    def grad_hess(beta):
        P = special.softmax(beta * Z, axis=1)
        m = np.sum(P * Z, axis=1)                             # model mean of the logit
        return np.mean(m - z_true), np.mean(np.sum(P * Z**2, axis=1) - m**2)

    def loss(beta):
        return np.mean(special.logsumexp(beta * Z, axis=1) - beta * z_true)

    if grad_hess(0.0)[0] >= 0:
        return float("inf")                                   # the minimum is at beta <= 0
    beta = 1.0
    for _ in range(max_iter):
        g, h = grad_hess(beta)
        if h <= 0:
            break
        step = -g / h
        while beta + step <= 0 or loss(beta + step) > loss(beta) + 1e-15:      # keep beta positive and the loss decreasing
            step /= 2
            if abs(step) < 1e-16:
                break
        beta += step
        if abs(step) < tol * max(1.0, beta):
            break
    return float(1.0 / beta)


def pav(y, w=None) -> np.ndarray:
    """Pool-adjacent-violators: the non-decreasing sequence closest to ``y`` in weighted least squares.

    ``y`` is in the order of the scores. Returns the fitted values, one per element: each is the
    weighted mean of the block of neighbours it was pooled with.
    """
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    means, weights, sizes = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        means.append(yi); weights.append(wi); sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:       # a violation: pool the last two blocks
            wt = weights[-2] + weights[-1]
            means[-2] = (means[-2] * weights[-2] + means[-1] * weights[-1]) / wt
            weights[-2] = wt
            sizes[-2] += sizes[-1]
            means.pop(); weights.pop(); sizes.pop()
    return np.repeat(means, sizes)


def fit_isotonic(x, y, w=None) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic regression of ``y`` on the score ``x`` (non-decreasing).

    Cases with equal scores are merged first. Returns ``(knots_x, knots_y)``: the distinct scores
    in increasing order and the fitted value at each. Use with :func:`apply_isotonic`.

    For binary ``y`` the fitted values are calibrated on the data they were fitted to: on every
    block the fitted value equals the observed frequency.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float).ravel()
    xs, inverse = np.unique(x, return_inverse=True)
    ws = np.bincount(inverse, weights=w)
    ys = np.bincount(inverse, weights=w * y) / ws
    return xs, pav(ys, ws)


def apply_isotonic(model, x) -> np.ndarray:
    """Evaluate a fitted isotonic map: linear interpolation between knots, constant outside them."""
    knots_x, knots_y = model
    return np.interp(np.asarray(x, dtype=float), knots_x, knots_y)


def fit_sigma_scale(mu, sigma, y) -> float:
    """Maximum-likelihood factor s for Gaussian forecasts N(mu, (s sigma)**2): root mean square of z."""
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / np.asarray(sigma, dtype=float)
    return float(np.sqrt(np.mean(z**2)))


def fit_pit_recalibration(u) -> np.ndarray:
    """Recalibration map for predictive distributions from PIT values of a calibration set.

    The map is the empirical distribution function of the PIT values,
    R(t) = (number of PIT values <= t) / (n + 1), made continuous by linear interpolation
    (Kuleshov, Fenner & Ermon: the isotonic fit to a function that is already monotone). The
    recalibrated distribution function of a forecast F is R(F(y)). Returns the sorted PIT values;
    use with :func:`apply_pit_recalibration` and :func:`recalibrated_quantile`.
    """
    u = np.sort(np.asarray(u, dtype=float).ravel())
    if len(u) < 2:
        raise ValueError("at least two PIT values are needed")
    return u


def _pit_map(model):
    n = len(model)
    return np.concatenate([[0.0], model, [1.0]]), np.arange(n + 2) / (n + 1)


def apply_pit_recalibration(model, u) -> np.ndarray:
    """Recalibrated PIT values R(u)."""
    xs, ys = _pit_map(model)
    return np.interp(np.asarray(u, dtype=float), xs, ys)


def recalibrated_quantile(model, level) -> np.ndarray:
    """Level to ask of the original forecast to obtain the recalibrated quantile at ``level``.

    The recalibrated quantile at level p of a forecast with distribution function F is
    F^{-1}(R^{-1}(p)); this function returns R^{-1}(p).
    """
    xs, ys = _pit_map(model)
    return np.interp(np.asarray(level, dtype=float), ys, xs)
