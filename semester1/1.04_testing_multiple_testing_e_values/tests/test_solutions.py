"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 1.4, recomputed.

Simulated numbers quoted in the notes (image study, monitoring) are reproduced by the lab and
checked with tolerances in test_lab.py.
"""
from math import log, sqrt

import numpy as np
import pytest
from scipy import special, stats

from uqcourse.metrics import clopper_pearson


def test_notes_thresholds():
    assert stats.norm.isf(0.05 / 5120) == pytest.approx(4.27, abs=5e-3)
    assert sum(1 / k for k in range(1, 5121)) == pytest.approx(9.1, abs=0.05)
    # unadjusted tests: about half of the flags are false
    false = (5120 - 253) * 0.05
    true = 253 * stats.norm.sf(1.645 - 4)
    assert false / (false + true) == pytest.approx(0.5, abs=0.02)


def test_notes_two_looks():
    r = 1 / sqrt(2)
    mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    a = 1.96
    inside = mvn.cdf([a, a]) - mvn.cdf([-a, a]) - mvn.cdf([a, -a]) + mvn.cdf([-a, -a])
    assert 1 - inside == pytest.approx(0.083, abs=1e-3)
    assert stats.norm.isf(0.0125) == pytest.approx(2.24, abs=5e-3)
    # Pocock's common boundary for two equally spaced looks
    b = 2.178
    inside = mvn.cdf([b, b]) - mvn.cdf([-b, b]) - mvn.cdf([b, -b]) + mvn.cdf([-b, -b])
    assert 1 - inside == pytest.approx(0.05, abs=1e-3)


def log_m(s, n, p):
    return special.betaln(1 + s, 1 + n - s) - s * np.log(p) - (n - s) * np.log1p(-p)


def cs(s, n, alpha=0.05):
    grid = np.linspace(0.5, 0.9999, 200_000)
    ok = grid[log_m(s, n, grid) < log(1 / alpha)]
    return ok.min(), ok.max()


def test_notes_confidence_sequence():
    assert clopper_pearson(1900, 2000) == pytest.approx((0.940, 0.959), abs=1e-3)
    assert cs(1900, 2000) == pytest.approx((0.929, 0.967), abs=1e-3)


def test_mixture_is_a_martingale_under_the_null():
    # E[M_n(p)] = 1 exactly: sum over s of Binomial pmf times M_n
    n, p = 40, 0.95
    s = np.arange(n + 1)
    assert float(stats.binom.pmf(s, n, p) @ np.exp(log_m(s, n, p))) == pytest.approx(1.0, abs=1e-9)


def test_p2_p4():
    assert stats.norm.sf(stats.norm.isf(0.05 / 5120) - 4) == pytest.approx(0.39, abs=5e-3)
    z_a, z_b = stats.norm.isf(0.05), stats.norm.ppf(0.80)
    assert ((z_a + z_b) / 1.2) ** 2 == pytest.approx(4.29, abs=5e-3)
    assert stats.norm.cdf(1.2 * sqrt(5) - z_a) == pytest.approx(0.85, abs=5e-3)


def test_p3_by_hand():
    p = np.array([0.001, 0.008, 0.012, 0.030, 0.040, 0.200, 0.500, 0.900])
    thr = 0.05 * np.arange(1, 9) / 8
    assert thr == pytest.approx([0.00625, 0.0125, 0.01875, 0.025, 0.03125, 0.0375, 0.04375, 0.05])
    assert np.nonzero(p <= thr)[0].max() + 1 == 3
    p[3] = 0.024
    assert np.nonzero(p <= thr)[0].max() + 1 == 4
    p[4] = 0.031
    assert np.nonzero(p <= thr)[0].max() + 1 == 5


def test_p5():
    assert 0.5 * 0.05**-0.5 == pytest.approx(2.24, abs=5e-3)
    assert 0.5 * 0.01**-0.5 == pytest.approx(5.0)
    assert (1 / 40) ** 2 == pytest.approx(0.000625)
    rng = np.random.default_rng(0)
    U = rng.random(2_000_000)
    assert np.mean(0.5 * U**-0.5) == pytest.approx(1.0, abs=0.02)
    # averaging p-values: the construction in the solution gives P(mean <= u) = 2u
    u = 0.05
    P2 = np.where(U <= 2 * u, 2 * u - U, U)
    assert np.mean(P2 <= 0.3) == pytest.approx(0.3, abs=2e-3)
    assert np.mean((U + P2) / 2 <= u + 1e-12) == pytest.approx(2 * u, abs=2e-3)
    V = rng.random(U.size)
    assert np.mean((U + V) / 2 <= 0.75) == pytest.approx(1 - 2 * 0.25**2, abs=2e-3)


def test_c1_c2_c3():
    assert clopper_pearson(368, 400) == pytest.approx((0.889, 0.945), abs=1e-3)
    assert cs(368, 400) == pytest.approx((0.863, 0.960), abs=1e-3)
    assert 5120 * 0.05 == 256
    assert stats.norm.sf(1.645 / 1.25) == pytest.approx(0.094, abs=1e-3)
    assert stats.norm.sf(stats.norm.isf(0.001) / 1.25) == pytest.approx(0.0067, abs=1e-4)
