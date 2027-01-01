"""Coverage checks and scoring rules used across the course."""
from __future__ import annotations

import numpy as np
from scipy import stats


def empirical_coverage(lower, upper, truth) -> float:
    """Fraction of intervals [lower, upper] that contain the truth."""
    lower, upper, truth = np.broadcast_arrays(lower, upper, truth)
    return float(np.mean((lower <= truth) & (truth <= upper)))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) confidence interval for a binomial proportion."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def coverage_consistent(k: int, n: int, nominal: float, alpha: float = 0.001) -> bool:
    """True if the nominal coverage lies inside the exact interval for the observed count.

    The default alpha is small on purpose: this is used as a test tolerance, and a test that
    fails one run in twenty by chance is a bad test.
    """
    lo, hi = clopper_pearson(k, n, alpha)
    return lo <= nominal <= hi


def interval_score(lower, upper, truth, alpha: float = 0.05) -> float:
    """Mean interval (Winkler) score of central (1 - alpha) intervals. Lower is better."""
    lower, upper, truth = map(np.asarray, (lower, upper, truth))
    width = upper - lower
    below = 2.0 / alpha * np.clip(lower - truth, 0, None)
    above = 2.0 / alpha * np.clip(truth - upper, 0, None)
    return float(np.mean(width + below + above))


def crps_gaussian(mu, sigma, y) -> np.ndarray:
    """Closed-form CRPS of a Gaussian forecast."""
    mu, sigma, y = map(np.asarray, (mu, sigma, y))
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_ensemble(samples: np.ndarray, y: float) -> float:
    """CRPS of an ensemble forecast: E|X - y| - 0.5 E|X - X'|, computed in O(n log n)."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    term1 = np.mean(np.abs(s - y))
    term2 = np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n**2
    return float(term1 - term2)


def pit_gaussian(mu, sigma, y) -> np.ndarray:
    """Probability integral transform values of Gaussian forecasts; uniform if calibrated."""
    return stats.norm.cdf((np.asarray(y) - np.asarray(mu)) / np.asarray(sigma))
