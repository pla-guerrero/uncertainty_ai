"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.12, recomputed."""
from itertools import permutations, product
from math import ceil, sqrt

import numpy as np
import pytest
from scipy import integrate, optimize, stats

Phi = stats.norm.cdf
INF = float("inf")


def weighted_q(s, w, w_test, alpha):
    o = np.argsort(s)
    s, W = np.asarray(s, float)[o], np.cumsum(np.asarray(w, float)[o])
    k = np.searchsorted(W, (1 - alpha) * (W[-1] + w_test) * (1 - 1e-12))
    return s[k] if k < len(s) else INF


def rank(n, alpha):
    return ceil(round((n + 1) * (1 - alpha), 9))


def ess(w):
    w = np.asarray(w, float)
    return w.sum() ** 2 / np.sum(w**2)


def test_worked_example():
    s = [0.05, 0.08, 0.10, 0.12, 0.17, 0.27, 0.22, 0.31, 0.45]
    w = [0.5] * 6 + [2.0] * 3
    assert (1 / 3) / (2 / 3) == pytest.approx(0.5) and sum(w) == 9 and ess(w) == pytest.approx(6)
    assert np.cumsum(np.array(w)[np.argsort(s)]).tolist() == [0.5, 1, 1.5, 2, 2.5, 4.5, 5, 7, 9]
    assert (0.8 * 9.5, 0.8 * 11, 0.9 * 9.5, 0.9 * 11) == pytest.approx((7.6, 8.8, 8.55, 9.9))
    assert [weighted_q(s, w, v, 0.2) for v in (0.5, 2)] == [0.45, 0.45]
    assert rank(9, 0.2) == 8 and weighted_q(s, np.ones(9), 1, 0.2) == 0.31 == sorted(s)[7]
    assert [weighted_q(s, w, v, 0.1) for v in (0.5, 2)] == [0.45, INF]
    assert 2 / 11 == pytest.approx(0.18, abs=0.005)
    assert rank(6, 0.2) == 6 and max(s[:6]) == 0.27 and rank(3, 0.2) == 4
    # wrong weights: believed shares 0.4 / 0.6
    assert (0.4 / (2 / 3), 0.6 / (1 / 3)) == pytest.approx((0.6, 1.8))
    tv = 0.5 * (2 / 3 * abs(0.6 - 0.5) + 1 / 3 * abs(1.8 - 2))
    assert tv == pytest.approx(0.067, abs=0.0005) and tv == pytest.approx(2 / 3 - 0.6)
    assert 0.92 / (3500 * 0.02) == pytest.approx(0.013, abs=0.0005) and 3500 * 0.02 == pytest.approx(70)


def test_concept_shift_numbers():
    b = 0.40 * 1200 * 0.4 * 0.003 / (np.pi * 0.6)
    assert b == pytest.approx(0.306, abs=0.0005) and 1.645 * 0.26 == pytest.approx(0.428, abs=0.0005)
    cov = Phi((0.428 - b) / 0.26) - Phi(-(0.428 + b) / 0.26)
    assert cov == pytest.approx(0.68, abs=0.005) and 0.9 - cov == pytest.approx(0.22, abs=0.005)
    assert (0.122 / 0.26, 0.734 / 0.26, 0.306 / 0.52) == pytest.approx((0.47, 2.82, 0.588), abs=0.005)
    tv = 2 * Phi(b / 0.52) - 1
    assert tv == pytest.approx(0.44, abs=0.005)
    num = 0.5 * integrate.quad(lambda x: abs(stats.norm.pdf(x, 0, 0.26) - stats.norm.pdf(x, b, 0.26)), -3, 3, points=[b / 2])[0]
    assert num == pytest.approx(tv, abs=1e-6)
    # the bias formula against the retrieval itself, at two reflectances and two fluorescences
    for r, F in product((0.2, 0.4), (0.5, 2.5)):
        for dl in (0.003, -0.0108):
            L_in, L_out = r * 1200 * 0.4 * (1 + dl) / np.pi + F, r * 1200 / np.pi + F
            assert (L_in - 0.4 * L_out) / 0.6 - F == pytest.approx(r * 1200 * 0.4 * dl / (np.pi * 0.6), rel=1e-9)


def test_ess_of_the_tilts():
    I = lambda c: integrate.quad(lambda e: np.exp(c * e), 0.2, 1)[0]
    frac = I(-3) ** 2 / (I(3) * I(-9))
    assert frac == pytest.approx(0.248, abs=0.0005) and 500 * frac == pytest.approx(124, abs=0.5)


def test_weighted_exchangeability_by_enumeration():
    """Discrete P and P~ on five distinct values: p_i, coverage and both bounds, exactly."""
    P = np.array([0.35, 0.25, 0.2, 0.15, 0.05]); Pt = np.array([0.05, 0.1, 0.2, 0.25, 0.4]); w = Pt / P
    n, alpha = 4, 0.3
    cov = bag_cov = 0.0
    bag_mass, bag_last = {}, {}
    for z in product(range(5), repeat=n + 1):
        pr = np.prod(P[list(z[:n])]) * Pt[z[n]]
        wz = w[list(z)]
        cov += pr * (z[n] <= weighted_q(z[:n], wz[:n], wz[n], alpha))
        bag_cov += pr * (z[n] <= weighted_q(z, wz, 0.0, alpha))      # quantile with the test score itself
        if len(set(z)) == n + 1:
            bag_mass[tuple(sorted(z))] = bag_mass.get(tuple(sorted(z)), 0) + pr
            bag_last.setdefault(tuple(sorted(z)), np.zeros(5))[z[n]] += pr
    assert cov >= 1 - alpha and cov == pytest.approx(bag_cov, abs=1e-12), "+infinity and the test score give the same event"
    for bag, mass in bag_mass.items():
        assert bag_last[bag] / mass == pytest.approx(w / w.sum()), "the test point is value i with probability p_i"
    # general weights: p_i from its definition over permutations reduces to the likelihood-ratio form
    vals = w[:4]
    num = [sum(vals[s[3]] for s in permutations(range(4)) if s[3] == i) for i in range(4)]
    assert np.array(num) / sum(num) == pytest.approx(vals / vals.sum())


def test_weighted_bounds_without_ties():
    rng = np.random.default_rng(1)
    n, reps, hit, mp = 15, 40_000, 0, 0.0
    for _ in range(reps):
        x = np.append(rng.random(n), rng.beta(2, 1))             # density ratio w(x) = 2x
        s = np.abs(rng.standard_normal(n + 1)) * (0.5 + x)
        w = 2 * x
        hit += s[n] <= weighted_q(s[:n], w[:n], w[n], 0.2); mp += w.max() / w.sum()
    se = sqrt(0.16 / reps)
    assert 0.8 - 3 * se <= hit / reps <= 0.8 + mp / reps + 3 * se


def test_p1():
    s, w = [0.1, 0.2, 0.3, 0.4, 0.6], [1, 1, 1, 3, 3]
    assert np.cumsum(w).tolist() == [1, 2, 3, 6, 9] and ess(w) == pytest.approx(3.86, abs=0.005)
    assert (0.6 * 10, 0.6 * 12, 0.8 * 12) == pytest.approx((6, 7.2, 9.6))
    assert [weighted_q(s, w, 1, 0.4), weighted_q(s, w, 3, 0.4), weighted_q(s, w, 3, 0.2)] == [0.4, 0.6, INF]
    assert 3 / 12 == 0.25


def test_p3():
    f = lambda q: 0.8 * (2 * Phi(q) - 1) + 0.2 * (2 * Phi(q / 2) - 1)
    q = optimize.brentq(lambda t: f(t) - 0.9, 1, 5)
    assert q == pytest.approx(1.999, abs=0.0005)
    a, b = 2 * Phi(q) - 1, 2 * Phi(q / 2) - 1
    assert (a, b, (a + b) / 2) == pytest.approx((0.954, 0.682, 0.818), abs=0.0006)
    assert (rank(400, 0.1), rank(100, 0.1), rank(8, 0.1)) == (361, 91, 9)
    assert (0.5 / 0.8, 0.5 / 0.2) == (0.625, 2.5)
    assert 400 * 0.625**2 + 100 * 2.5**2 == pytest.approx(781.25) and ess([0.625] * 400 + [2.5] * 100) == pytest.approx(320)


def test_p4_and_p5():
    assert 1 - (1 - 1e-4) ** 500 <= 500e-4 == pytest.approx(0.05) and 0.9 - 0.05 == pytest.approx(0.85) and 0.9 * 5 == 4.5
    assert (0.91 / (0.01 * 0.01), 0.95 / (0.05 * 0.01)) == pytest.approx((9100, 1900))


def test_aci_bound_for_arbitrary_sequences():
    """The deterministic bound and the range of the level, for random, constant and adversarial errors."""
    rng = np.random.default_rng(2)
    for gamma, a1, mode in product((0.005, 0.05, 0.5), (0.0, 0.1, 1.0), ("random", "hit", "miss", "blocks")):
        a, tot, alpha = a1, 0, 0.1
        for t in range(1, 2001):
            err = {"random": rng.random() < 0.5, "hit": False, "miss": True, "blocks": (t // 300) % 2 == 0}[mode]
            err = 0 if a <= 0 else 1 if a >= 1 else int(err)
            a += gamma * (alpha - err); tot += err
            assert -gamma <= a <= 1 + gamma
            assert abs(tot / t - alpha) <= (max(a1, 1 - a1) + gamma) / (t * gamma) + 1e-12


def test_cumulative():
    gain = lambda r: r * 1200 * 0.4 / (np.pi * 0.6)
    assert gain(0.4) == pytest.approx(101.86, abs=0.005) and 2 * 0.54 == pytest.approx(1.08)
    assert (gain(0.4) * -0.0108, gain(0.2) * -0.0108) == pytest.approx((-1.10, -0.55), abs=0.005)
    sd = 0.30 / 1.645
    cov = [Phi((0.3 - gain(r) * 0.0108) / sd) - Phi((-0.3 - gain(r) * 0.0108) / sd) for r in (0.2, 0.4)]
    assert cov[0] == pytest.approx(0.09, abs=0.005) and cov[1] < 1e-4
    assert 354 / 400 == 0.885 and sqrt(0.09 * (1 / 400 + 1 / 124)) == pytest.approx(0.031, abs=0.0005)
    assert 0.015 / 0.0308 == pytest.approx(0.5, abs=0.02) and sqrt(0.09 / 400) == pytest.approx(0.015)
    assert gain(0.4) * 0.01 == pytest.approx(1.02, abs=0.002)        # integrative card
    assert 0.3 / 0.54 == pytest.approx(0.56, abs=0.005)              # lab A4: sun angle worth 0.3 %


def test_problem_zero_shadow_share():
    f = lambda e: np.exp(3 * e)
    share = integrate.quad(f, 0.2, 0.5)[0] / integrate.quad(f, 0.2, 1)[0]
    assert share == pytest.approx(0.146, abs=0.001) and 75 / 500 == 0.15
