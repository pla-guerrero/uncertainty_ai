"""Every number quoted in notes.md and solutions/*.md of Week 2.13, recomputed, and the derived results checked:
the swap bound, Result 2 and the risk-control guarantee by enumeration, the uniformity of the predictive
distribution exactly, the variances of Results 6 and 7 by simulation and by enumeration.
"""
from fractions import Fraction as Fr
from itertools import combinations, permutations, product
from math import ceil, exp, inf, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]


def rank(n, alpha):
    return ceil(Fr(n + 1) * (1 - Fr(str(alpha))))


# ------------------------------------------------------------------ Result 1: swap bound

@pytest.mark.parametrize("seed", range(5))
def test_swap_bound_on_random_discrete_laws(seed):
    rng = np.random.default_rng(seed)
    n, alpha = 3, 0.5
    k = rank(n, alpha)
    states = list(product(range(4), repeat=n + 1))
    law = dict(zip(states, rng.dirichlet(np.full(len(states), 0.05))))      # arbitrary, not exchangeable

    def swap(s, i):
        s = list(s)
        s[i], s[n] = s[n], s[i]
        return tuple(s)

    cov = sum(p for s, p in law.items() if s[n] <= sorted(s[:n])[k - 1])
    tv = sum(0.5 * sum(abs(law[s] - law[swap(s, i)]) for s in states) for i in range(n))
    assert cov >= 1 - alpha - tv / (n + 1) - 1e-12


# ------------------------------------------------------------------ Result 2: plots as units

def weighted_quantile(scores, K, m, alpha):
    need = ceil(Fr(K + 1) * m * (1 - Fr(str(alpha))))
    flat = sorted(scores)
    return flat[need - 1] if need <= len(flat) else inf


@pytest.mark.parametrize("seed", range(4))
def test_weighted_rule_by_enumeration(seed):
    """Four plots of three pixels with fixed scores, in every order: an exchangeable law; the test pixel is random."""
    rng = np.random.default_rng(seed)
    K, m, alpha = 3, 3, 0.4
    plots = [tuple(3 * rng.standard_normal() + rng.standard_normal(m)) for _ in range(K + 1)]
    hits = [np.mean([s <= weighted_quantile(sum(o[:K], ()), K, m, alpha) for s in o[K]]) for o in permutations(plots)]
    assert np.mean(hits) >= 1 - alpha - 1e-12


def test_plot_numbers():
    assert rank(20, 0.1) == 19 and 19 / 21 == pytest.approx(0.905, abs=5e-4)
    assert Fr(9, 10) * 21 * 100 == 1890 and ceil(Fr(9, 10) * 2001) == 1801
    assert rank(12, 0.1) == 12 and 12 / 13 == pytest.approx(0.923, abs=5e-4)
    assert Fr(9, 10) * 13 * 400 == 4680 and ceil(Fr(9, 10) * 4801) == 4321
    for alpha, K in ((0.1, 9), (0.05, 19)):
        assert rank(K, alpha) <= K and rank(K - 1, alpha) > K - 1


# ------------------------------------------------------------------ Result 3: risk control

def crc_index(losses, alpha, B=1):
    n = len(losses)
    for j in range(len(losses[0])):
        if Fr(sum(L[j] for L in losses) + B) / (n + 1) <= alpha:
            return j
    return len(losses[0]) - 1


@pytest.mark.parametrize("seed", range(20))
def test_crc_guarantee_by_enumeration(seed):
    """Fixed monotone losses in every order; the expected test loss is at most alpha, in exact arithmetic."""
    rng = np.random.default_rng(seed)
    n, alpha = 5, Fr(3, 10)
    L = [sorted((Fr(int(v), 20) for v in rng.integers(0, 21, 6)), reverse=True) + [Fr(0)] for _ in range(n + 1)]
    orders = list(permutations(range(n + 1)))
    risk = sum(L[o[n]][crc_index([L[i] for i in o[:n]], alpha)] for o in orders)
    assert risk / len(orders) <= alpha


def test_crc_fails_without_monotonicity():
    assert (9 + 1) / 101 <= 0.1 < (10 + 1) / 101
    p = stats.binom.cdf(9, 100, 0.15)                               # one bad setting is accepted
    assert 0.15 * (1 - (1 - p) ** 100) > 0.149                       # the rule's risk in the lab's example


def test_crc_reduces_to_split_conformal():
    rng = np.random.default_rng(0)
    for n in (9, 19, 20, 33):
        S = np.sort(rng.random(n))
        lam = np.r_[S, 2.0]
        losses = [[int(s > t) for t in lam] for s in S]
        assert lam[crc_index(losses, Fr(1, 10))] == S[rank(n, 0.1) - 1]


def test_p1_and_worked_mask():
    lam, tot = (0.4, 0.5, 0.6, 0.7, 1.0), (Fr(26, 10), Fr(17, 10), Fr(1), Fr(1, 2), Fr(0))

    def first(ok):
        return next(l for l, s in zip(lam, tot) if ok(s))

    assert first(lambda s: (s + 1) / 20 <= Fr(1, 10)) == 0.6 and 20 * Fr(1, 10) - 1 == 1
    assert first(lambda s: s / 19 <= Fr(1, 10)) == 0.5 and 19 * Fr(1, 10) == Fr(19, 10)
    assert 1.7 / 19 == pytest.approx(0.089, abs=5e-4)
    assert first(lambda s: (s + 1) / 20 <= Fr(1, 20)) == 1.0
    assert Fr(1, 19 + 1) <= Fr(1, 20) < Fr(1, 18 + 1)                # n >= 19 at alpha = 0.05
    assert Fr(1, 9 + 1) <= Fr(1, 10) < Fr(1, 8 + 1)                  # n >= 9 at alpha = 0.1
    v = [(s + 1) / 21 for s in (2.40, 1.50, 1.05, 0.60)]
    assert v == pytest.approx([0.162, 0.119, 0.098, 0.076], abs=5e-4)
    assert [x <= 0.1 for x in v] == [False, False, True, True]
    assert 2.40 / 20 > 0.1 >= 1.50 / 20
    assert exp(-2 * 20 * 0.01) == pytest.approx(0.67, abs=5e-3)


def test_monotone_envelope():
    rng = np.random.default_rng(1)
    L = rng.random((50, 12))
    L[:, -1] = 0
    env = np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1]
    assert np.all(env >= L) and np.all(np.diff(env, axis=1) <= 0) and np.all(env[:, -1] == L[:, -1]) and env.max() <= 1


# ------------------------------------------------------------------ Result 4: learn-then-test

def test_hoeffding_p_value_is_valid():
    n, alpha = 200, 0.1
    c = np.arange(n + 1)
    p = np.exp(-2 * n * np.clip(alpha - c / n, 0, None) ** 2)
    for R in (0.1, 0.12, 0.2):
        pmf = stats.binom.pmf(c, n, R)
        for v in (0.01, 0.05, 0.1, 0.5):
            assert pmf[p <= v].sum() <= v


def test_p4():
    r = np.array([0, 0.005, 0.02, 0.03, 0.05])
    p = np.exp(-400 * (0.1 - r) ** 2)
    assert p == pytest.approx([0.018, 0.027, 0.077, 0.141, 0.368], abs=5e-4)
    assert list(p <= 0.1 / 5) == [True, False, False, False, False]
    assert list(p <= 0.1) == [True, True, True, False, False]
    assert (200 * 0.05 + 1) / 201 == pytest.approx(0.055, abs=5e-4)
    assert log(10) / 0.02 == pytest.approx(115.1, abs=0.05) and ceil(log(10) / 0.02) == 116
    assert ceil(log(201 / 0.1) / 0.02) == 381


def test_c2():
    p = stats.binom.cdf(9, 100, 0.15)
    assert p == pytest.approx(0.055, abs=5e-4) and 1 - (1 - p) ** 50 == pytest.approx(0.94, abs=5e-3)
    c2, c3 = stats.binom.cdf([2, 3], 100, 0.1)
    assert (c2, c3) == pytest.approx((0.0019, 0.0078), abs=5e-5)
    assert c2 <= 0.1 / 50 < c3


# ------------------------------------------------------------------ Result 5: predictive distributions

def q_interval(cal, s):
    """(Q at tau = 0, Q at tau = 1)."""
    below, ties = sum(c < s for c in cal), sum(c == s for c in cal)
    return Fr(below, len(cal) + 1), Fr(below + 1 + ties, len(cal) + 1)


@pytest.mark.parametrize("bag", [(1, 2, 3, 4), (1, 1, 2, 3), (0, 0, 0, 5, 5), (2, 2, 2)])
def test_q_is_exactly_uniform(bag):
    """P(Q <= t) = t on a grid of t, over the choice of the test score from the bag and over tau."""
    for t in (Fr(j, 60) for j in range(61)):
        prob = Fr(0)
        for j in range(len(bag)):
            lo, hi = q_interval(bag[:j] + bag[j + 1:], bag[j])
            prob += min(max((t - lo) / (hi - lo), Fr(0)), Fr(1)) / len(bag)
        assert prob == t


def test_worked_distribution_and_p5():
    res = (-31, -17, -12, -5, 3, 8, 10, 22, 45)                      # hundredths; F < 1.45 is a residual below 0.05
    assert q_interval(res, 5) == (Fr(5, 10), Fr(6, 10))
    assert (1.40 - 0.31, 1.40 + 0.45) == pytest.approx((1.09, 1.85))
    between = sum(1 for r in range(1, 11) if 2 <= r <= 9)            # ranks of the outcome that fall between the extremes
    assert between == 8
    cal = (-2, -1, -1, 1, 3)
    assert q_interval(cal, -1) == (Fr(1, 6), Fr(4, 6)) and q_interval(cal, 0) == (Fr(3, 6), Fr(4, 6))
    assert q_interval(cal, 10) == (Fr(5, 6), Fr(1))


def test_c3():
    assert 0.7 / sqrt(pi) == pytest.approx(0.395, abs=5e-4) and 0.2 / sqrt(pi) == pytest.approx(0.113, abs=5e-4)


# ------------------------------------------------------------------ Results 6 and 7: prediction-powered inference

def ppi_var(omega, sy, sf, c, n, N):
    return omega**2 * sf**2 / N + (sy**2 - 2 * omega * c + omega**2 * sf**2) / n


def test_ppi_formulas():
    rng = np.random.default_rng(3)
    for _ in range(200):
        (sy, sf), rho = rng.uniform(0.1, 2, 2), rng.uniform(-0.99, 0.99)
        n, N = int(rng.integers(5, 100)), int(rng.integers(5, 5000))
        c = rho * sy * sf
        w = c / (sf**2 * (1 + n / N))
        best = ppi_var(w, sy, sf, c, n, N)
        assert best == pytest.approx(sy**2 / n * (1 - rho**2 / (1 + n / N)))
        assert all(ppi_var(w + d, sy, sf, c, n, N) >= best for d in (-0.1, 0.1))
        assert (ppi_var(1, sy, sf, c, n, N) < sy**2 / n) == (c / sf**2 > 0.5 * (1 + n / N))


def test_ppi_variance_by_simulation():
    rng = np.random.default_rng(4)
    n, N, reps, w = 20, 60, 40_000, 0.7
    x, xt = rng.standard_normal((reps, n)), rng.standard_normal((reps, N))
    y = 0.5 * x + 0.4 * rng.standard_normal(x.shape) + 1
    est = w * (0.8 * xt + 0.3).mean(1) + (y - w * (0.8 * x + 0.3)).mean(1)      # a biased, over-contrasted prediction
    v = ppi_var(w, sqrt(0.41), 0.8, 0.4, n, N)
    assert est.mean() == pytest.approx(1.0, abs=4 * sqrt(v / reps))
    assert est.var() == pytest.approx(v, rel=4 * sqrt(2 / reps))


def test_worked_field_mean():
    n, N, sy, sf, c = 30, 1600, sqrt(0.1225), sqrt(0.1725), 0.1225
    lab, one = 0.1225 / n, ppi_var(1, sy, sf, c, n, N)
    assert 0.35**2 == pytest.approx(0.1225) and 0.2**2 + 0.1**2 == pytest.approx(0.05)
    assert one == pytest.approx(0.1725 / 1600 + 0.05 / 30)
    assert (sqrt(lab), sqrt(one)) == pytest.approx((0.0639, 0.0421), abs=5e-5)
    assert n * lab / one == pytest.approx(69, abs=0.5)
    assert c / sf**2 == pytest.approx(0.710, abs=5e-4) and 0.5 * (1 + n / N) == pytest.approx(0.509, abs=5e-4)
    w = c / (sf**2 * (1 + n / N))
    tuned = ppi_var(w, sy, sf, c, n, N)
    assert w == pytest.approx(0.697, abs=5e-4) and sqrt(tuned) == pytest.approx(0.0352, abs=5e-5)
    assert n * lab / tuned == pytest.approx(99, abs=0.5)


@pytest.mark.parametrize("rho, c, vd, slope, se1, w, se2", [(0.8, 0.16, 0.09, 0.64, 0.061, 0.634, 0.048),
                                                            (0.5, 0.10, 0.21, 0.40, 0.092, 0.396, 0.069)])
def test_p6(rho, c, vd, slope, se1, w, se2):
    sy, sf, n, N = 0.4, 0.5, 25, 2500
    assert sy / sqrt(n) == pytest.approx(0.080) and 0.5 * (1 + n / N) == pytest.approx(0.505)
    assert rho * sy * sf == pytest.approx(c) and sy**2 + sf**2 - 2 * c == pytest.approx(vd) and c / sf**2 == pytest.approx(slope)
    assert sqrt(ppi_var(1, sy, sf, c, n, N)) == pytest.approx(se1, abs=5e-4)
    assert slope / 1.01 == pytest.approx(w, abs=5e-4)
    assert sqrt(ppi_var(slope / 1.01, sy, sf, c, n, N)) == pytest.approx(se2, abs=5e-4)


def test_simple_random_sampling_variance_by_enumeration():
    e = np.array([0.3, -1.2, 0.8, 2.0, 0.1, 0.4, -0.7])
    for n in (2, 3, 5):
        means = [np.mean(e[list(i)]) for i in combinations(range(len(e)), n)]
        assert np.mean(means) == pytest.approx(e.mean())
        assert np.var(means) == pytest.approx((1 - n / len(e)) * e.var(ddof=1) / n)


def test_area_bias_and_stratified_form():
    rng = np.random.default_rng(5)
    y, f = rng.random(1000) < 0.2, rng.random(1000) < 0.3
    assert f.mean() - y.mean() == pytest.approx((f & ~y).mean() - (y & ~f).mean())
    assert sum((f == h).mean() * y[f == h].mean() for h in (True, False)) == pytest.approx(y.mean())


def test_c1():
    mean_r = sum(w * exp(-h / 5) for h, w in ((1, 4), (2, 3), (3, 2), (4, 1))) / 10
    rho = 0.04 * mean_r / 0.05
    deff = 1 + 4 * rho
    assert mean_r == pytest.approx(0.683, abs=5e-4) and rho == pytest.approx(0.547, abs=5e-4) and deff == pytest.approx(3.19, abs=5e-3)
    assert 30 / deff == pytest.approx(9.4, abs=0.05) and sqrt(deff) == pytest.approx(1.79, abs=5e-3)
    assert sqrt(0.05 * deff / 30) == pytest.approx(0.073, abs=5e-4) and sqrt(0.05 / 30) == pytest.approx(0.041, abs=5e-4)
    C = 0.04 * np.exp(-np.abs(np.subtract.outer(range(5), range(5))) / 5) + 0.01 * np.eye(5)
    assert C.mean() / 6 == pytest.approx(0.05 * deff / 30)


# ------------------------------------------------------------------ lab figures quoted in the notes

def test_quoted_lab_figures_match_the_notes():
    r, notes = load_results(WEEK), (WEEK / "notes.md").read_text()
    f, s = r["a4"]["field"], r["a3"]["scores"]
    for value, text, tol in ((r["a1"]["time"]["0.9"], "0.89", 0.006), (r["a1"]["time"]["0.99"], "0.84", 0.006),
                             (r["a1"]["flight"]["other"], "0.84", 0.006), (r["a2"]["n"]["10"]["plug-in"]["risk"], "0.112", 0.0006),
                             (r["a2"]["nonmonotone"]["crc_rule"], "0.15", 0.005), (s["conformal, budget"]["crps"], "0.110", 0.0006),
                             (s["conformal, constant"]["crps"], "0.113", 0.0006)):
        assert text in notes and value == pytest.approx(float(text), abs=tol)
    for value, pct in ((f["corner"]["cover"], "31 %"), (f["clusters_naive"]["cover"], "73 %"), (f["clusters"]["cover"], "95 %"),
                       (f["random"]["cover"], "95 %"), (r["a4"]["good"]["tuned"]["cover"], "94.2 %")):
        assert pct in notes and 100 * value == pytest.approx(float(pct[:-2]), abs=0.6)
