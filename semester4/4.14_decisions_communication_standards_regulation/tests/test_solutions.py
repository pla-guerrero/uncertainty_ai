"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.14, recomputed.

Figures from the literature (numbers of participants) and legal dates are not recomputed: they are quoted from the
sources named in the notes. One test below checks that the dates are the same wherever they occur in this folder."""
from datetime import date
from math import exp, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import multivariate_normal, norm

from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
FN, FP, CD = 100.0, 30.0, 8.0


def costs(eta, fn=FN, fp=FP, cd=CD, a=0.0, b=0.0):
    return np.array([(1 - eta) * fp, eta * fn, cd + eta * b * fn + (1 - eta) * a * fp])


def interval(fn=FN, fp=FP, cd=CD, a=0.0, b=0.0):
    return (cd + a * fp) / ((1 - b) * fn + a * fp), 1 - (cd + b * fn) / ((1 - a) * fp + b * fn)


def psi(u):
    return norm.pdf(u) - u * norm.sf(u)


def evsi_table(m, f0, sd, st):
    """EVSI for the cost table through the bivariate normal of Result 3(c)."""
    k = f0 - sqrt(sd**2 - st**2) * norm.ppf(FP / (FP + FN))
    a, b, r = (f0 - m) / sd, (k - m) / st, st / sd
    both = multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([a, b])
    e = norm.cdf(a)
    return min(e * FN, (1 - e) * FP) - (FP * (norm.cdf(b) - both) + FN * (e - both))


def test_intervals():
    assert FP / (FP + FN) == pytest.approx(0.231, abs=5e-4)
    assert interval() == pytest.approx((0.08, 0.733), abs=5e-4)
    assert FN * FP / (FN + FP) == pytest.approx(23.1, abs=0.05)
    assert interval(a=0.1, b=0.1) == pytest.approx((0.118, 0.514), abs=5e-4)
    assert interval(a=0.1, b=0.1) == pytest.approx((11 / 93, 1 - 18 / 37))


@pytest.mark.parametrize("seed", range(5))
def test_interval_by_brute_force(seed):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 20_001)
    for _ in range(20):
        fn, fp, cd = rng.uniform(1, 100, 2).tolist() + [rng.uniform(0, 20)]
        a, b = rng.uniform(0, 0.4, 2)
        lo, hi = interval(fn, fp, cd, a, b)
        best = np.argmin(costs(grid, fn, fp, cd, a, b), axis=0)
        inside = (grid > lo + 1e-4) & (grid < hi - 1e-4)
        outside = (grid < lo - 1e-4) | (grid > hi + 1e-4)
        assert np.all(best[inside] == 2) and not np.any(best[outside] == 2)
        if lo > hi:
            t = fp / (fp + fn)
            assert np.all(best[grid > t + 1e-4] == 0) and np.all(best[grid < t - 1e-4] == 1)


def test_p1_other_user():
    assert interval(60, 40, 10) == pytest.approx((0.167, 0.75), abs=5e-4)
    assert 60 * 40 / 100 == 24
    assert interval(60, 40, 10, 0.05, 0.05) == pytest.approx((0.203, 0.683), abs=5e-4)
    assert interval(60, 40, 10, 0.05, 0.05) == pytest.approx((12 / 59, 1 - 13 / 41))
    acts = [int(np.argmin(c)) for c in (costs(0.7, 60, 40, 10), costs(0.7, 60, 40, 10, 0.05, 0.05), costs(0.7))]
    assert acts == [2, 0, 2]


def test_interval_in_units_of_F():
    sd = sqrt(0.12**2 + 0.24**2)
    lo, hi = interval()
    assert sd == pytest.approx(0.268, abs=5e-4)
    assert (1.1 - sd * norm.ppf(hi), 1.1 - sd * norm.ppf(lo)) == pytest.approx((0.93, 1.48), abs=0.005)
    assert 1.1 - sd * norm.ppf(30 / 130) == pytest.approx(1.30, abs=0.005)


def test_regression_threshold():
    c, s = 0.09, 0.3
    root = sqrt(c**2 + 4 * c * s**2)
    v = 0.5 * (c + root)
    assert (root, v, sqrt(v)) == pytest.approx((0.201, 0.146, 0.38), abs=0.002)
    assert v**2 / (v + s**2) == pytest.approx(c)
    assert 0.5 * (c + sqrt(c**2 + 4 * c * 1e-12)) == pytest.approx(c)


def test_regret_examples():
    at = lambda p, eta: costs(eta)[np.argmin(costs(p))] - costs(eta).min()
    assert costs(0.05) == pytest.approx([28.5, 5, 8]) and costs(0.20) == pytest.approx([24, 20, 8])
    assert at(0.05, 0.20) == pytest.approx(12) and 130 * 0.15 == pytest.approx(19.5) and 100 * 0.15 == pytest.approx(15)
    assert at(0.85, 0.95) == 0 and 130 * 0.10 == pytest.approx(13)
    assert costs(0.3) == pytest.approx([21, 30, 8])
    # notes, worked example 4
    sd = sqrt(0.12**2 + 0.24**2)
    eta, p = norm.cdf(-0.3 / sd), norm.cdf(-0.6 / sd)
    assert (0.3 / sd, eta, p) == pytest.approx((1.118, 0.132, 0.013), abs=5e-4)
    assert at(p, eta) == pytest.approx(5.2, abs=0.05) and 100 * eta == pytest.approx(13.2, abs=0.05)
    assert 130 * (eta - p) == pytest.approx(15.5, abs=0.05)
    assert eta - p == pytest.approx(0.119, abs=5e-4)


def test_regret_bound_and_integral():
    rng = np.random.default_rng(0)
    for _ in range(300):
        p, e = rng.uniform(size=2)
        for kw in ({}, dict(a=0.1, b=0.2), dict(cd=50.0)):
            r = costs(e, **kw)[np.argmin(costs(p, **kw))] - costs(e, **kw).min()
            assert -1e-12 <= r <= 130 * abs(p - e) + 1e-9
    t = (np.arange(200_000) + 0.5) / 200_000
    p, e = 0.05, 0.20
    paid = np.where(p > t, (1 - e) * t, e * (1 - t))
    assert np.mean(paid - np.minimum((1 - e) * t, e * (1 - t))) == pytest.approx(0.01125, rel=1e-3)


def test_unit_loss_function():
    assert [psi(u) for u in (0, 1, 2)] == pytest.approx([0.399, 0.083, 0.0085], abs=5e-4)
    for u in (0.0, 0.7, 2.0):
        assert integrate.quad(lambda z: (z - u) * norm.pdf(z), u, np.inf)[0] == pytest.approx(psi(u), abs=1e-9)


def test_value_of_a_repeat():
    sr, sc, sd = 0.12, 0.24, sqrt(0.12**2 + 0.24**2)
    drops = sd / sqrt(2), sr / sqrt(2), sc**2 / sqrt(sc**2 + 0.06**2)
    assert drops == pytest.approx((0.190, 0.085, 0.233), abs=5e-4)
    assert [evsi_table(1.4, 1.1, sd, s) for s in drops] == pytest.approx([5.1, 0.62, 8.1], abs=0.05)
    assert 0.3 / drops[1] == pytest.approx(3.5, abs=0.05)
    m_t = 1.1 - sqrt(sd**2 - drops[1] ** 2) * norm.ppf(30 / 130)
    assert m_t == pytest.approx(1.29, abs=0.005) and (1.4 - m_t) / drops[1] == pytest.approx(1.3, abs=0.05)
    assert sr**2 == pytest.approx(0.0144) and sd**2 == pytest.approx(0.072)
    assert 7.5 < evsi_table(1.4, 1.1, sd, drops[0]) / evsi_table(1.4, 1.1, sd, drops[1]) < 8.5


def test_shared_error_posterior_by_linear_algebra():
    """Result 3(d) with a very wide prior in place of the flat one."""
    for n in (1, 2, 5):
        H = np.ones((n, 2))                                              # unknowns F, C; precision form avoids cancellation
        post = np.linalg.inv(np.diag([1e-6, 1 / 0.0576]) + H.T @ H / 0.0144)
        assert post[0, 0] == pytest.approx(0.0576 + 0.0144 / n, rel=1e-4)


def test_p4():
    one, belief, inf = 0.2 / sqrt(2), sqrt(0.05 / 2), 0.2
    assert (one, belief) == pytest.approx((0.1414, 0.158), abs=5e-4)
    assert [0.1 / s for s in (one, belief, inf)] == pytest.approx([0.707, 0.632, 0.5], abs=5e-4)
    assert [psi(0.1 / s) for s in (one, belief, inf)] == pytest.approx([0.1412, 0.1599, 0.1978], abs=5e-5)
    assert [100 * s * psi(0.1 / s) for s in (one, belief, inf)] == pytest.approx([2.00, 2.53, 3.96], abs=0.005)
    assert 100 * inf * psi(0.1 / inf) < 2 * 3


def test_p5_field():
    e = norm.cdf(-1.0)
    assert 0.27 / sqrt(80) == pytest.approx(0.030, abs=5e-4) and 0.25 / (0.27 / sqrt(80)) == pytest.approx(8.3, abs=0.05)
    assert e == pytest.approx(0.159, abs=5e-4) and np.argmin(costs(e)) == 2 and np.argmin(costs(1e-16)) == 1
    assert 100 * e == pytest.approx(15.9, abs=0.05) and 100 * e - 8 == pytest.approx(7.9, abs=0.05)


def test_p6_sample_size():
    n = 2 * (norm.ppf(0.975) + norm.ppf(0.8)) ** 2 / 0.25
    assert n == pytest.approx(62.8, abs=0.05) and np.ceil(n) == 63


def test_salting_cost_ratio():
    assert 1000 / (1000 + (5000 - 1000)) == 0.20


def test_cumulative():
    s = Scene()
    Li, Lo = s.radiances()
    A, B = Li / (1 - s.depth), s.depth * Lo / (1 - s.depth)
    assert (A, B) == pytest.approx((104.36, 102.86), abs=0.005)
    q = sqrt(A**2 + B**2)
    assert q == pytest.approx(146.5, abs=0.05) and q * 0.0015 == pytest.approx(0.220, abs=5e-4)
    assert 100 * 0.12 / q == pytest.approx(0.082, abs=5e-4)
    assert (0.1 * 31 - 1) / 30 == pytest.approx(0.07) and (30 * 0.07 + 1) / 31 == pytest.approx(0.1)
    sd = sqrt(100 * 900 * 0.09)
    assert sd == pytest.approx(90) and 3000 * sqrt(0.09) == pytest.approx(900)
    k = norm.pdf(norm.ppf(0.9)) / 0.1
    assert k == pytest.approx(1.755, abs=5e-4) and 300 + k * sd == pytest.approx(458, abs=0.5)


def test_why_prompt():
    assert interval(1, 1, 0.4) == pytest.approx((0.4, 0.6))
    assert costs(0.39)[1:] == pytest.approx([39, 8])


def test_legal_dates_are_consistent_and_not_yet_reached_at_consultation():
    notes, cards, sol = ((WEEK / f).read_text() for f in ("notes.md", "cards.yaml", "solutions/problems_solutions.md"))
    for text in (notes, cards, sol):
        assert "2 December 2027" in text and "2 August 2028" in text
    assert date(2027, 1, 2) < date(2027, 12, 2)
    assert "not legal advice" in notes
