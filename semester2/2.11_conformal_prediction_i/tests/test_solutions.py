"""Every number quoted in notes.md and solutions/*.md of Week 2.11, recomputed, and the claims of the derivations
checked numerically where that is possible: the quantile lemma (by enumeration of all orders), the coverage bounds
1 - alpha and 1 - alpha + 1/(n + 1), and the Beta distribution of the coverage given the calibration set.

Monte Carlo checks use fixed seeds and tolerances of about four standard errors.
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import ceil, comb, inf, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse.labs import load_results
from uqcourse.metrics import clopper_pearson, interval_score
from uqcourse.simulator import Camera, Scene

WEEK = Path(__file__).resolve().parents[1]
Z90 = stats.norm.ppf(0.95)


def rank(n, alpha):
    """k = ceil((n + 1)(1 - alpha)), exactly (alpha is a decimal fraction)."""
    return ceil(Fraction(n + 1) * (1 - Fraction(str(alpha))))


def conformal_quantile(scores, alpha):
    """k-th smallest along the last axis, +inf if k > n."""
    scores = np.asarray(scores, dtype=float)
    n, k = scores.shape[-1], rank(scores.shape[-1], alpha)
    if k > n:
        return np.full(scores.shape[:-1], inf) if scores.ndim > 1 else inf
    return np.sort(scores, axis=-1)[..., k - 1]


def se(p, reps):
    return sqrt(p * (1 - p) / reps)


# ---------------------------------------------------------------- the lemma (notes section 3, P2)

def lemma_by_enumeration(values):
    """For every order of `values` (an exchangeable law): P(S_last <= S_(k)), and the two facts the proof uses."""
    n = len(values) - 1
    hits, total = Counter(), 0
    for order in set(permutations(values)):
        total += 1
        cal, last, everything = sorted(order[:n]), order[n], sorted(order)
        for k in range(1, n + 1):
            event = last <= cal[k - 1]
            assert event == (last <= everything[k - 1]), "step 1: the comparison with S_(k) is the comparison with T_(k)"
            assert sum(s <= everything[k - 1] for s in order) >= k, "step 3: at least k scores are at or below T_(k)"
            hits[k] += event
    return {k: Fraction(hits[k], total) for k in range(1, n + 1)}, n


def test_quantile_lemma_exact_without_ties():
    for values in ((0.3, 1.1, 2.0, 2.7, 5.0), (1, 2, 3, 4, 5, 6)):
        prob, n = lemma_by_enumeration(values)
        assert all(prob[k] == Fraction(k, n + 1) for k in prob), "distinct scores: equality for every k"


def test_quantile_lemma_with_ties_is_an_inequality():
    prob, n = lemma_by_enumeration((1, 1, 2, 3, 3, 3))
    assert all(prob[k] >= Fraction(k, n + 1) for k in prob)
    assert any(prob[k] > Fraction(k, n + 1) for k in prob), "with ties the coverage can exceed k/(n + 1)"


def test_lemma_needs_exchangeability_not_independence():
    rng = np.random.default_rng(21101)
    reps, n, k = 200_000, 19, 18
    z = rng.lognormal(0.0, 1.0, (reps, n + 1))
    shared = z * rng.lognormal(0.0, 1.0, (reps, 1))              # AW_i: exchangeable, strongly dependent
    assert np.corrcoef(np.log(shared[:, 0]), np.log(shared[:, 1]))[0, 1] == pytest.approx(0.5, abs=0.01)
    cov = np.mean(shared[:, n] <= conformal_quantile(shared[:, :n], 0.1))
    assert cov == pytest.approx(k / (n + 1), abs=4 * se(0.9, reps))
    # test score 1.5 times too large: the rank is no longer uniform (notes section 10, "about 82 %")
    exact = integrate.quad(lambda u: stats.norm.cdf(stats.norm.ppf(u) - np.log(1.5)) * stats.beta.pdf(u, k, n + 1 - k), 0, 1)[0]
    assert exact == pytest.approx(0.8169, abs=5e-5) and round(exact, 2) == 0.82
    z[:, n] *= 1.5
    assert np.mean(z[:, n] <= conformal_quantile(z[:, :n], 0.1)) == pytest.approx(exact, abs=4 * se(0.82, reps))
    assert load_results(WEEK)["a1"]["shifted"] == pytest.approx(exact, abs=4 * se(0.82, 200_000))


# ---------------------------------------------------------------- split conformal (notes section 4, P1, P2)

def test_rank_and_both_coverage_bounds():
    for alpha in (0.01, 0.05, 0.1, 0.2, 0.25):
        a = Fraction(str(alpha))
        for n in range(1, 400):
            k = rank(n, alpha)
            assert (k <= n) == (n + 1 >= 1 / a), "a finite set needs n + 1 >= 1/alpha"
            if k <= n:
                assert 1 - a <= Fraction(k, n + 1) < 1 - a + Fraction(1, n + 1)
    assert [min(n for n in range(1, 200) if rank(n, a) <= n) for a in (0.1, 0.05, 0.01)] == [9, 19, 99]
    # the empirical (1 - alpha) quantile of n scores, rank ceil(n (1 - alpha)): short by about 1/(n + 1)
    for n in (20, 100, 1000):
        short = Fraction(9, 10) - Fraction(ceil(Fraction(9 * n, 10)), n + 1)
        assert short * (n + 1) == Fraction(9, 10)


def test_split_conformal_coverage_for_any_model():
    """Coverage is k/(n + 1) whatever the model; checked with a model that ignores x and with heteroscedastic noise."""
    rng = np.random.default_rng(21102)
    reps = 200_000
    for n, alpha in ((9, 0.1), (20, 0.1), (100, 0.1), (19, 0.2), (8, 0.1)):
        x = rng.uniform(0, 3, (reps, n + 1))
        y = np.sin(2 * x) + (0.2 + x) * rng.standard_t(3, (reps, n + 1))
        for mu in (np.zeros_like(x), 5.0 - 3.0 * x):             # two fixed, bad predictors
            s = np.abs(y - mu)
            cov = np.mean(s[:, n] <= conformal_quantile(s[:, :n], alpha))
            k = rank(n, alpha)
            theory = min(k / (n + 1), 1.0)
            assert cov == pytest.approx(theory, abs=4 * se(1 - alpha, reps) + 1e-12)
            assert 1 - alpha - 4 * se(1 - alpha, reps) <= cov
            if k <= n:
                assert cov < 1 - alpha + 1 / (n + 1)
    assert rank(8, 0.1) == 9, "eight points at 90 %: the set is everything"


def test_ties_keep_the_lower_bound_and_break_the_upper():
    n, k = 19, rank(19, 0.1)
    cdf_q = np.array([stats.binom.sf(k - 1, n, j / 5) for j in range(6)])      # P(S_(k) <= j), scores uniform on {1..5}
    coverage = float(np.sum(np.diff(cdf_q) * np.arange(1, 6) / 5))             # P(S_{n+1} <= S_(k))
    assert coverage >= 0.9 and coverage > 0.9 + 1 / (n + 1)
    assert coverage == pytest.approx(0.983, abs=0.0005)


def test_training_residuals_are_not_exchangeable_with_a_fresh_one():
    """S2: a line with an intercept and two slopes fitted on 10 points, q_hat from those 10 residuals."""
    rng = np.random.default_rng(21103)
    reps, n, p = 20_000, 10, 3
    X = np.concatenate([np.ones((reps, n + 1, 1)), rng.standard_normal((reps, n + 1, p - 1))], axis=2)
    y = rng.standard_normal((reps, n + 1))
    w = np.linalg.solve(np.einsum("rij,rik->rjk", X[:, :n], X[:, :n]), np.einsum("rij,ri->rj", X[:, :n], y[:, :n])[..., None])[..., 0]
    resid = np.abs(y - np.einsum("rij,rj->ri", X, w))
    cov = np.mean(resid[:, n] <= conformal_quantile(resid[:, :n], 0.1))
    assert cov < 0.82, "far below k/(n + 1) = 10/11"


# ---------------------------------------------------------------- marginal, not conditional (notes section 5, P4, C2)

def two_group_quantile(sd_bright):
    return optimize.brentq(lambda q: 0.5 * (2 * stats.norm.cdf(q) - 1) + 0.5 * (2 * stats.norm.cdf(q / sd_bright) - 1) - 0.9, 0.5, 20)


def test_two_groups():
    q = two_group_quantile(3.0)
    cover = lambda h, sd: 2 * stats.norm.cdf(h / sd) - 1
    assert q == pytest.approx(3.85, abs=0.005) and stats.norm.cdf(q) + stats.norm.cdf(q / 3) == pytest.approx(1.9)
    assert cover(q, 1) == pytest.approx(0.9999, abs=5e-5) and cover(q, 3) == pytest.approx(0.80, abs=0.001)
    assert q / 3 == pytest.approx(1.28, abs=0.005) and 2 * stats.norm.cdf(1.28) - 1 == pytest.approx(0.80, abs=0.001)
    assert 0.5 * cover(q, 1) + 0.5 * cover(q, 3) == pytest.approx(0.90)
    # P4 (b), (c)
    assert Z90 == pytest.approx(1.645, abs=0.0005)
    assert (2 * Z90, 6 * Z90) == pytest.approx((3.29, 9.87), abs=0.005)
    assert (2 * q, 4 * Z90) == pytest.approx((7.69, 6.58), abs=0.005)
    assert 1 - 4 * Z90 / (2 * q) == pytest.approx(0.14, abs=0.005)
    # P4 (d): normaliser 1 and 2, true scale 1 and 3
    q2 = two_group_quantile(1.5)
    assert q2 == pytest.approx(2.09, abs=0.005)
    assert (cover(q2, 1), cover(q2, 1.5)) == pytest.approx((0.963, 0.837), abs=0.0005)
    assert 0.5 * cover(q2, 1) + 0.5 * cover(q2, 1.5) == pytest.approx(0.90)


def test_two_groups_by_simulation():
    rng = np.random.default_rng(21104)
    n = 400_000
    sd = np.where(rng.random(n) < 0.5, 1.0, 3.0)
    e = sd * rng.standard_normal(n)
    assert conformal_quantile(np.abs(e), 0.1) == pytest.approx(3.85, abs=0.03)
    assert conformal_quantile(np.abs(e) / sd, 0.1) == pytest.approx(Z90, abs=0.01), "a complete Gaussian budget gives 1.645"
    assert conformal_quantile(np.abs(e) / np.where(sd == 1.0, 1.0, 2.0), 0.1) == pytest.approx(2.09, abs=0.02)


def test_c2_interval_score():
    expected = lambda h, sd: 2 * h + 4 * sd / 0.1 * (stats.norm.pdf(h / sd) - h / sd * stats.norm.sf(h / sd))
    q = two_group_quantile(3.0)
    dark, bright = expected(q, 1), expected(q, 3)
    assert (dark - 2 * q, bright - 2 * q) == pytest.approx((0.00, 5.68), abs=0.005)
    assert (bright, (dark + bright) / 2) == pytest.approx((13.37, 10.53), abs=0.005)
    assert expected(Z90, 1) == pytest.approx(40 * stats.norm.pdf(Z90)) and 40 * stats.norm.pdf(Z90) == pytest.approx(4.125, abs=0.0005)
    assert (expected(Z90, 1), expected(3 * Z90, 3)) == pytest.approx((4.13, 12.38), abs=0.005)
    normalised = (expected(Z90, 1) + expected(3 * Z90, 3)) / 2
    assert normalised == pytest.approx(8.25, abs=0.005) and 1 - normalised / ((dark + bright) / 2) == pytest.approx(0.22, abs=0.005)
    # the formula against the interval score of Week 1.11 on a sample
    rng = np.random.default_rng(21105)
    y = 3.0 * rng.standard_normal(2_000_000)
    assert interval_score(np.full_like(y, -q), np.full_like(y, q), y, 0.1) == pytest.approx(bright, abs=0.04)
    # properness: for one group the expected score is smallest at the true quantile
    h = np.linspace(0.5, 4.0, 3501)
    assert h[np.argmin(expected(h, 1.0))] == pytest.approx(Z90, abs=0.002)


# ---------------------------------------------------------------- coverage given the calibration set (notes section 6, P3)

def test_order_statistic_density_is_beta():
    u = np.linspace(0.01, 0.99, 99)
    for n, k in ((9, 9), (20, 19), (100, 91), (30, 7)):
        density = n * comb(n - 1, k - 1) * u ** (k - 1) * (1 - u) ** (n - k)
        assert density == pytest.approx(stats.beta.pdf(u, k, n + 1 - k), rel=1e-9)
        b = stats.beta(k, n + 1 - k)
        assert b.mean() == pytest.approx(k / (n + 1)) and b.var() == pytest.approx(k * (n + 1 - k) / ((n + 1) ** 2 * (n + 2)))


def test_coverage_given_calibration_is_beta_for_any_score_distribution():
    rng = np.random.default_rng(21106)
    draws = 20_000
    for n, dist in ((20, stats.lognorm(1.0)), (100, stats.expon()), (100, stats.halfcauchy())):
        k = rank(n, 0.1)
        coverage = dist.cdf(conformal_quantile(dist.rvs((draws, n), random_state=rng), 0.1))        # G(q_hat)
        beta = stats.beta(k, n + 1 - k)
        assert stats.kstest(coverage, beta.cdf).statistic < 1.95 / sqrt(draws), "0.1 % point of Kolmogorov-Smirnov"
        assert coverage.mean() == pytest.approx(k / (n + 1), abs=4 * beta.std() / sqrt(draws)), "law of total expectation: Result 2"
        assert coverage.std() == pytest.approx(beta.std(), rel=0.04)


def test_beta_table():
    table = {20: (19, 0.9048, 0.063, 0.784, 0.982), 100: (91, 0.9010, 0.030, 0.848, 0.945),
             1000: (901, 0.9001, 0.0095, 0.884, 0.915), 10_000: (9001, 0.9000, 0.0030, 0.895, 0.905)}
    for n, (k, mean, sd, lo, hi) in table.items():
        b = stats.beta(k, n + 1 - k)
        assert rank(n, 0.1) == k
        assert b.mean() == pytest.approx(mean, abs=5e-5)
        assert b.std() == pytest.approx(sd, abs=0.0005 if n <= 100 else 5e-5)
        assert (b.ppf(0.05), b.ppf(0.95)) == pytest.approx((lo, hi), abs=0.0005)
        assert b.std() == pytest.approx(sqrt(0.09 / (n + 2)), rel=0.03), "variance close to alpha (1 - alpha)/(n + 2)"
    # P3 (b) and the cards
    assert stats.beta(91, 10).std() == pytest.approx(0.0296, abs=5e-5) and sqrt(91 * 10 / (101**2 * 102)) == pytest.approx(0.0296, abs=5e-5)
    assert 0.09 / 0.005**2 == pytest.approx(3600) and stats.beta(rank(3600, 0.1), 3601 - rank(3600, 0.1)).std() == pytest.approx(0.005, abs=2e-5)
    # P3 (d)
    assert stats.beta.cdf(0.88, 901, 100) == pytest.approx(0.021, abs=0.0005)


def test_validation_on_m_test_points():
    n, m, k = 1000, 2000, 901
    sd_cal, sd_test = stats.beta(k, n + 1 - k).std(), sqrt(0.09 / m)
    sd_both = stats.betabinom.std(m, k, n + 1 - k) / m
    assert (sd_cal, sd_test, sd_both) == pytest.approx((0.0095, 0.0067, 0.0116), abs=5e-5)
    assert sd_both == pytest.approx(sqrt(0.09 * (1 / m + 1 / (n + 2))), rel=0.002)
    assert sqrt(sd_cal**2 + sd_test**2) == pytest.approx(0.0116, abs=5e-5)
    assert sd_cal > sd_test, "the calibration's own scatter is the larger part"
    # the colleague's 0.885 (notes sections 6 and 9, solutions W and P3 c)
    assert (0.885 - k / (n + 1)) / 0.0116 == pytest.approx(-1.3, abs=0.05) and (0.885 - 0.90) / 0.0067 == pytest.approx(-2.2, abs=0.05)
    assert 0.885 * m == pytest.approx(1770)
    lo, hi = clopper_pearson(1770, m, 0.05)
    assert (lo, hi) == pytest.approx((0.870, 0.899), abs=0.0005) and hi < 0.90
    assert stats.betabinom.cdf(1770, m, k, n + 1 - k) == pytest.approx(0.10, abs=0.005)
    # how often the exact binomial interval excludes 0.90 (lab A3, card 7: "far more often than its level")
    counts = np.arange(m + 1)
    excluded = np.array([not (a <= 0.90 <= b) for a, b in (clopper_pearson(int(c), m, 0.05) for c in counts)])
    p_reject = stats.betabinom.pmf(counts, m, k, n + 1 - k)[excluded].sum()
    assert p_reject == pytest.approx(0.245, abs=0.0005) and stats.binom.pmf(counts, m, 0.9)[excluded].sum() <= 0.05


def test_covered_count_is_beta_binomial_under_exchangeability_alone():
    """Notes section 6, 'Without independence': the count depends on ranks only. Exact, over all orders of n + m scores."""
    for n, m, k in ((4, 3, 3), (4, 3, 4), (3, 4, 2)):
        count, total = Counter(), 0
        for order in permutations(range(n + m)):
            total += 1
            q = sorted(order[:n])[k - 1]
            count[sum(t <= q for t in order[n:])] += 1
        for c in range(m + 1):
            assert count[c] / total == pytest.approx(stats.betabinom.pmf(c, m, k, n + 1 - k), abs=1e-12)
    # a common random scale, by simulation
    rng = np.random.default_rng(21107)
    reps, n, m, k = 200_000, 19, 5, 18
    s = rng.lognormal(0.0, 1.0, (reps, n + m)) * rng.lognormal(0.0, 1.0, (reps, 1))
    covered = np.sum(s[:, n:] <= conformal_quantile(s[:, :n], 0.1)[:, None], axis=1)
    freq = np.bincount(covered, minlength=m + 1) / reps
    assert freq == pytest.approx(stats.betabinom.pmf(np.arange(m + 1), m, k, n + 1 - k), abs=0.0045)


def test_common_scale_coverage_given_the_calibration_set_alone_is_less_dispersed():
    """Scores A W_i with W exponential and A equal to 1 or 1.5 with probability one half (a model small enough to integrate)."""
    rng = np.random.default_rng(21108)
    reps, n, k, scales = 200_000, 9, 9, np.array([1.0, 1.5])
    which = rng.integers(0, 2, reps)
    s = rng.exponential(1.0, (reps, n)) * scales[which][:, None]
    q = s.max(axis=1)                                                           # k = n = 9
    log_lik = -n * np.log(scales)[None, :] - s.sum(axis=1)[:, None] / scales[None, :]
    post = np.exp(log_lik - log_lik.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)                                     # P(A | calibration set)
    G = 1 - np.exp(-q[:, None] / scales[None, :])
    given_scale = G[np.arange(reps), which]                                     # coverage for points sharing the scale
    given_set = np.sum(post * G, axis=1)                                        # P(S_{n+1} <= q_hat | calibration set)
    beta = stats.beta(k, n + 1 - k)
    assert stats.kstest(given_scale, beta.cdf).statistic < 1.95 / sqrt(reps)
    assert given_set.mean() == pytest.approx(0.9, abs=4 * beta.std() / sqrt(reps)), "the marginal guarantee stands"
    assert given_set.std() < 0.95 * beta.std()


def test_tolerance_rank():
    n, alpha, delta = 1000, 0.1, 0.05
    below = lambda k: stats.beta.cdf(1 - alpha, k, n + 1 - k)            # P(coverage of this calibration < 1 - alpha)
    k_pac = next(k for k in range(1, n + 1) if below(k) <= delta)
    assert k_pac == 916 and below(916) <= delta < below(915)
    assert 1 - below(916) == pytest.approx(0.95, abs=0.005) and 1 - below(901) == pytest.approx(0.515, abs=0.0005)
    res = load_results(WEEK)["a3"]["pac"]
    assert (res["k"], res["k_pac"]) == (901, 916)


# ---------------------------------------------------------------- full conformal (notes section 7, P6)

def full_conformal_member(data, y, alpha):
    z = np.append(data, y)
    s = np.abs(z - z.mean())
    k = rank(len(data), alpha)
    return k > len(data) or s[-1] <= np.sort(s[:-1])[k - 1] + 1e-12


def test_p6_full_conformal_set():
    data = np.array([1.0, 2.0, 4.0])
    for y in (-2.5, 0.3, 3.0, 6.1):                                       # the four scores of part (a)
        s = np.abs(np.append(data, y) - (7 + y) / 4)
        assert s == pytest.approx(np.abs([y + 3, y - 1, 9 - y, 3 * y - 7]) / 4)
    assert rank(3, 0.25) == 3
    grid = np.round(np.arange(-4.0, 8.0001, 0.001), 3)
    inside = grid[[full_conformal_member(data, y, 0.25) for y in grid]]
    assert (inside.min(), inside.max()) == (-1.0, 5.0) and len(inside) == 6001, "the set is the interval [-1, 5]"


def test_p6_exact_coverage_and_the_loss_of_symmetry():
    rng = np.random.default_rng(21109)
    reps = 400_000
    y = rng.standard_normal((reps, 4))
    s = np.abs(y - y.mean(axis=1, keepdims=True))                           # the candidate takes part in the fit
    full = np.mean(s[:, 3] <= s[:, :3].max(axis=1))
    assert full == pytest.approx(0.75, abs=4 * se(0.75, reps))
    shared = y * rng.lognormal(0.0, 1.0, (reps, 1)) + rng.standard_normal((reps, 1))     # exchangeable, not independent
    s = np.abs(shared - shared.mean(axis=1, keepdims=True))
    assert np.mean(s[:, 3] <= s[:, :3].max(axis=1)) == pytest.approx(0.75, abs=4 * se(0.75, reps))
    s = np.abs(y - y[:, :3].mean(axis=1, keepdims=True))                    # mean of the first three only: part (c)
    assert np.mean(s[:, 3] <= s[:, :3].max(axis=1)) < 0.60, "in-sample scores against an out-of-sample one: under-coverage"


# ---------------------------------------------------------------- scores (notes section 8, P5)

def test_pinball_loss_is_minimised_by_the_quantile():
    rng = np.random.default_rng(21110)
    y = rng.gamma(2.0, 1.0, 200_000)
    grid = np.linspace(0.0, 8.0, 1601)
    for tau in (0.05, 0.5, 0.95):
        loss = [np.mean(np.maximum(tau * (y - q), (tau - 1) * (y - q))) for q in grid]
        assert grid[int(np.argmin(loss))] == pytest.approx(np.quantile(y, tau), abs=0.01)


def test_cqr_set_is_the_score_condition_and_p5a():
    rng = np.random.default_rng(21111)
    lo, width, y, q = rng.normal(size=2000), rng.uniform(0.1, 2, 2000), rng.normal(size=2000) * 2, rng.normal(size=2000) * 0.5
    hi = lo + width
    assert np.array_equal((lo - q <= y) & (y <= hi + q), np.maximum(lo - y, y - hi) <= q)
    band = np.array([(0.8, 1.6, 1.10), (1.0, 2.0, 1.78), (0.5, 1.1, 0.68), (1.2, 2.2, 2.05), (0.9, 1.7, 1.02),
                     (1.1, 1.9, 1.82), (0.6, 1.4, 0.65), (1.3, 2.3, 2.28), (0.7, 1.5, 1.60)])
    s = np.maximum(band[:, 0] - band[:, 2], band[:, 2] - band[:, 1])
    assert s == pytest.approx([-0.30, -0.22, -0.18, -0.15, -0.12, -0.08, -0.05, -0.02, 0.10]), "already in increasing order"
    assert (rank(9, 0.2), rank(9, 0.1)) == (8, 9)
    q80, q90 = conformal_quantile(s, 0.2), conformal_quantile(s, 0.1)
    assert (q80, q90) == pytest.approx((-0.02, 0.10))
    assert (1.10 - q80, 1.90 + q80) == pytest.approx((1.12, 1.88)) and (1.10 - q90, 1.90 + q90) == pytest.approx((1.00, 2.00))
    assert np.sum(s <= 0) == 8, "the raw band contained 8 of the 9 outcomes"


def test_cqr_two_one_sided_corrections():
    """Each bound calibrated at the rank ceil((n + 1)(1 - alpha/2)) fails with probability 1 - k/(n + 1) <= alpha/2."""
    rng = np.random.default_rng(21112)
    reps, n, alpha = 200_000, 50, 0.1
    y = rng.standard_t(4, (reps, n + 1))
    lo, hi = -1.0, 2.5                                                    # a fixed, poor band
    k = rank(n, alpha / 2)
    q_lo, q_hi = conformal_quantile(lo - y[:, :n], alpha / 2), conformal_quantile(y[:, :n] - hi, alpha / 2)
    miss_lo, miss_hi = np.mean(y[:, n] < lo - q_lo), np.mean(y[:, n] > hi + q_hi)
    for miss in (miss_lo, miss_hi):
        assert miss == pytest.approx(1 - k / (n + 1), abs=4 * se(0.05, reps)) and 1 - k / (n + 1) <= alpha / 2
    assert 1 - miss_lo - miss_hi >= 1 - alpha - 4 * se(0.1, reps)


def aps_scores(p, u):
    order = np.argsort(-p)
    s = np.empty_like(p)
    s[order] = np.cumsum(p[order]) - p[order] + u * p[order]
    return s


def test_p5_sets():
    p = np.array([0.05, 0.35, 0.60])                                      # soil, stressed, healthy
    assert 1 - 0.655 == pytest.approx(0.345) and list(p >= 1 - 0.655) == [False, True, True]
    s = aps_scores(p, 0.5)
    assert s == pytest.approx([0.975, 0.775, 0.30]) and list(s <= 0.91) == [False, True, True]
    assert (0.91 - 0.60) / 0.35 == pytest.approx(0.886, abs=0.0005) and 1 - (0.91 - 0.60) / 0.35 == pytest.approx(0.114, abs=0.0005)
    u = np.random.default_rng(21113).random(200_000)
    assert np.mean([aps_scores(p, v)[1] > 0.91 for v in u[:50_000]]) == pytest.approx(0.114, abs=4 * se(0.114, 50_000))
    # second patch
    p2 = np.array([0.001, 0.004, 0.995])
    assert list(p2 >= 1 - 0.655) == [False, False, True]
    assert 1 - 0.91 / 0.995 == pytest.approx(0.085, abs=0.0005)
    assert aps_scores(p2, 0.0)[1] == pytest.approx(0.995) and aps_scores(p2, 0.0)[0] >= 0.995, "the other labels are never included"
    empty = np.mean(0.995 * u > 0.91)
    assert empty == pytest.approx(0.085, abs=4 * se(0.085, len(u)))
    assert 1 - empty == pytest.approx(0.91 / 0.995, abs=4 * se(0.085, len(u))), "coverage at this x is q_hat / pi_top when the top label is true"


def test_aps_score_is_uniform_for_true_probabilities():
    rng = np.random.default_rng(21114)
    for p in (np.array([0.05, 0.35, 0.60]), np.array([0.001, 0.004, 0.995]), np.array([0.25, 0.25, 0.3, 0.2])):
        reps = 50_000
        labels, u = rng.choice(len(p), reps, p=p), rng.random(reps)
        order = np.argsort(-p)
        before = np.empty_like(p)
        before[order] = np.cumsum(p[order]) - p[order]
        score = before[labels] + u * p[labels]
        assert stats.kstest(score, "uniform").statistic < 1.95 / sqrt(reps)
        assert np.mean(score <= 0.9) == pytest.approx(0.9, abs=4 * se(0.9, reps)), "coverage 1 - alpha at this x"


# ---------------------------------------------------------------- worked example (notes section 9) and P1

def test_worked_example_ranks():
    r = np.array([0.05, 0.31, 0.12, 0.22, 0.08, 0.45, 0.17, 0.27, 0.10])
    assert (rank(9, 0.1), conformal_quantile(r, 0.1)) == (9, 0.45) and r.max() == 0.45
    assert (rank(9, 0.2), conformal_quantile(r, 0.2)) == (8, 0.31) and Fraction(8, 10) == Fraction(4, 5)
    assert rank(8, 0.1) == 9 and conformal_quantile(r[:8], 0.1) == inf
    b = stats.beta(9, 1)
    assert (b.mean(), b.std()) == pytest.approx((0.90, 0.090), abs=0.0005)
    assert b.cdf(0.8) == pytest.approx(0.8**9) and 0.8**9 == pytest.approx(0.134, abs=0.0005)


def test_p1():
    s = np.array([0.02, 0.04, 0.05, 0.07, 0.09, 0.11, 0.12, 0.14, 0.15, 0.18, 0.19, 0.21, 0.24, 0.26, 0.29, 0.33, 0.38, 0.47, 0.62])
    assert len(s) == 19 and np.all(np.diff(s) > 0)
    assert (rank(19, 0.1), conformal_quantile(s, 0.1)) == (18, 0.47)
    assert (1.40 - 0.47, 1.40 + 0.47) == pytest.approx((0.93, 1.87))
    assert Fraction(18, 20) == Fraction(9, 10)
    assert rank(20, 0.1) == 19 and 19 / 21 == pytest.approx(0.905, abs=0.0005) and 0.9 + 1 / 21 == pytest.approx(0.948, abs=0.0005)
    assert (20 * 0.9, 21 * 0.9, 20 * 0.95, 20 * 0.99) == pytest.approx((18, 18.9, 19, 19.8))
    assert (rank(19, 0.05), conformal_quantile(s, 0.05)) == (19, 0.62)
    assert rank(19, 0.01) == 20 and conformal_quantile(s, 0.01) == inf
    assert min(n for n in range(1, 200) if rank(n, 0.01) <= n) == 99


# ---------------------------------------------------------------- the budget as normaliser (notes section 9, C3) and C1

def budget():
    scene, cam = Scene(), Camera()
    k_rad, n_pix = cam.response * 1.5e-3, 16
    L = np.array([scene.r * scene.depth * scene.E_out / pi + scene.F, scene.r * scene.E_out / pi + scene.F])
    var_pixel = cam.gain * k_rad * L + cam.read_noise**2                    # DN^2, shot and read noise
    u_L = np.sqrt(var_pixel / n_pix) / k_rad
    u_F = sqrt(u_L[0] ** 2 + scene.depth**2 * u_L[1] ** 2) / (1 - scene.depth)
    dF_dd = (scene.F - L[1]) / (1 - scene.depth)
    return k_rad, L, var_pixel, u_L, u_F, dF_dd


def test_budget_of_the_default_scene():
    k_rad, L, var_pixel, u_L, u_F, dF_dd = budget()
    assert k_rad == pytest.approx(225) and (Camera().response, Camera().gain, Camera().read_noise) == (1.5e5, 0.5, 4.0)
    assert L == pytest.approx([62.6155, 154.2887], abs=5e-5) and L == pytest.approx([62.62, 154.29], abs=0.005)
    assert k_rad * L == pytest.approx([14_088, 34_715], abs=0.5)
    assert var_pixel == pytest.approx([7060, 17_373], abs=0.5)
    assert np.sqrt(var_pixel / 16) == pytest.approx([21.0, 33.0], abs=0.05)
    assert u_L == pytest.approx([0.0934, 0.1465], abs=5e-5)
    assert u_F == pytest.approx(0.184, abs=0.0005) and sqrt(0.0934**2 + 0.16 * 0.1465**2) / 0.6 == pytest.approx(0.184, abs=0.0005)
    assert u_F / 1.5 == pytest.approx(0.12, abs=0.005)
    assert dF_dd == pytest.approx(-254.6, abs=0.05)
    # notes section 9, item 5: a band depth scattering by 0.15 %
    missing = 254.6 * 0.0015 * 0.40
    assert 0.0015 * 0.40 == pytest.approx(0.0006) and missing == pytest.approx(0.153, abs=0.0005)
    assert sqrt(u_F**2 + missing**2) == pytest.approx(0.239, abs=0.0005)
    assert sqrt(u_F**2 + missing**2) / u_F == pytest.approx(1.30, abs=0.005)


def test_c3_missing_term():
    *_, u_F, dF_dd = budget()
    q_lab = load_results(WEEK)["a4"]["normalised"]["q_hat"]
    assert q_lab == pytest.approx(2.04, abs=0.005) and round(q_lab, 1) == 2.0, "the value the problem and section W quote"
    ratio = 2.04 / Z90
    assert ratio == pytest.approx(1.24, abs=0.005)
    missing = u_F * sqrt(ratio**2 - 1)
    assert missing == pytest.approx(0.135, abs=0.0005)
    assert missing / abs(dF_dd) == pytest.approx(0.00053, abs=5e-6)
    assert missing / abs(dF_dd) / 0.40 == pytest.approx(0.0013, abs=5e-5) and 0.0013 < 0.00147
    assert ratio - 1 == pytest.approx(0.25, abs=0.015), "raises the coverage factor by a quarter"


def test_c1():
    lo, hi = clopper_pearson(340, 400, 0.05)
    assert (lo, hi) == pytest.approx((0.811, 0.884), abs=0.0005) and hi < 0.90
    b = stats.beta(91, 10)
    assert (b.mean(), b.std()) == pytest.approx((0.901, 0.030), abs=0.0005)
    sd = sqrt(0.09 * (1 / 400 + 1 / 102))
    assert sd == pytest.approx(0.033, abs=0.0005) and sqrt(0.09 / 400) == pytest.approx(0.015)
    assert sd == pytest.approx(stats.betabinom.std(400, 91, 10) / 400, rel=0.01)
    assert (340 / 400 - 91 / 101) / sd == pytest.approx(-1.5, abs=0.05)
    assert stats.betabinom.cdf(340, 400, 91, 10) == pytest.approx(0.078, abs=0.0005)
