"""Propagation of uncertainty: first-order (GUM) and Monte Carlo (GUM Supplement 1).

These are the reference implementations. In the labs you write your own first and compare.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def covariance(u: Sequence[float], corr: np.ndarray | None = None) -> np.ndarray:
    """Covariance matrix from standard uncertainties and a correlation matrix."""
    u = np.asarray(u, dtype=float)
    R = np.eye(len(u)) if corr is None else np.asarray(corr, dtype=float)
    if R.shape != (len(u), len(u)):
        raise ValueError("correlation matrix has the wrong shape")
    if not np.allclose(R, R.T):
        raise ValueError("correlation matrix must be symmetric")
    return np.outer(u, u) * R


def numerical_jacobian(f: Callable, x: Sequence[float], rel_step: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of a scalar function f(*x)."""
    x = np.asarray(x, dtype=float)
    grad = np.empty_like(x)
    for i in range(len(x)):
        h = rel_step * max(abs(x[i]), 1.0)
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        grad[i] = (f(*xp) - f(*xm)) / (2 * h)
    return grad


def lpu(f: Callable, x: Sequence[float], u: Sequence[float], corr: np.ndarray | None = None,
        jacobian: np.ndarray | None = None):
    """Law of propagation of uncertainty, first order.

    Returns (y, u_y, c) with c the sensitivity coefficients.
    """
    x = np.asarray(x, dtype=float)
    c = numerical_jacobian(f, x) if jacobian is None else np.asarray(jacobian, dtype=float)
    var = float(c @ covariance(u, corr) @ c)
    return f(*x), np.sqrt(max(var, 0.0)), c


def budget(c: Sequence[float], u: Sequence[float], names: Sequence[str]) -> list[dict]:
    """Per-input contributions |c_i| u_i, the rows of an uncertainty budget."""
    return [dict(input=n, sensitivity=float(ci), u=float(ui), contribution=float(abs(ci) * ui))
            for n, ci, ui in zip(names, c, u)]


def monte_carlo(f: Callable, x: Sequence[float], u: Sequence[float], corr: np.ndarray | None = None,
                n: int = 200_000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw inputs from a multivariate normal and push them through f. Returns the output samples."""
    rng = np.random.default_rng() if rng is None else rng
    cov = covariance(u, corr)
    # eigen-decomposition copes with singular covariances (perfect correlation)
    w, V = np.linalg.eigh(cov)
    A = V * np.sqrt(np.clip(w, 0.0, None))
    z = rng.standard_normal((n, len(u)))
    samples = np.asarray(x, dtype=float) + z @ A.T
    return f(*samples.T)


def shortest_interval(samples: np.ndarray, p: float = 0.95) -> tuple[float, float]:
    """Shortest interval containing a fraction p of the samples (JCGM 101, 7.7)."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    k = int(np.ceil(p * n))
    if k >= n:
        return float(s[0]), float(s[-1])
    widths = s[k:] - s[: n - k]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k])
