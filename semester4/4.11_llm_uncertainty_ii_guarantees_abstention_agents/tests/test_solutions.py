"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.11, recomputed."""
from math import ceil, exp, log, sqrt

import numpy as np
import pytest
from scipy import stats
from scipy.special import betaln

from uqcourse.evaluation import clopper_pearson


def threshold(s, alpha):
    k = ceil((len(s) + 1) * (1 - alpha) - 1e-9)
    return np.inf if k > len(s) else np.sort(s)[k - 1]


def test_quantile_rule_is_exact_by_enumeration():
    """All orders of n + 1 distinct scores are equally likely: coverage k/(n + 1); also with units without a false claim."""
    for n, alpha in ((9, 0.1), (19, 0.1), (29, 0.1), (12, 0.25)):
        k = ceil((n + 1) * (1 - alpha) - 1e-9)
        s = np.arange(n + 1.0)
        cov = np.mean([s[j] <= threshold(np.delete(s, j), alpha) for j in range(n + 1)])
        assert cov == pytest.approx(k / (n + 1)) and cov >= 1 - alpha
        s[: (n + 1) // 2] = -np.inf
        assert np.mean([s[j] <= threshold(np.delete(s, j), alpha) for j in range(n + 1)]) >= 1 - alpha


def test_risk_control_gives_the_same_threshold():
    g = np.random.default_rng(0)
    for _ in range(20):
        s = g.normal(size=29)
        ok = [l for l in np.sort(s) if (np.sum(s > l) + 1) / 30 <= 0.1 + 1e-12]
        assert min(ok) == threshold(s, 0.1)


def test_worked_example_filter_shift_selective():
    s = np.array([-np.inf] * 10 + [-2.1, -0.8, 0.3, 0.9, 1.4, 1.7, 2.2, 2.6, 3.5])
    assert len(s) == 19 and threshold(s, 0.1) == 2.6
    assert np.sum(np.array([4.1, 3.0, 1.2, -0.5]) > 2.6) == 2
    w = np.array([0.3 / 0.8, 0.7 / 0.2])
    assert w == pytest.approx([0.375, 3.5])
    tot = 15 * w[0] + 4 * w[1] + w[1]
    assert tot == pytest.approx(23.125) and w[1] / tot == pytest.approx(0.151, abs=5e-4)
    assert 500 * (0.8 * w[0] + 0.2 * w[1]) ** 2 / (0.8 * w[0] ** 2 + 0.2 * w[1] ** 2) == pytest.approx(195, abs=0.5)
    assert stats.binom.cdf(14, 150, 0.15) == pytest.approx(0.028, abs=5e-4)
    assert stats.binom.cdf(16, 150, 0.15) <= 0.1 < stats.binom.cdf(17, 150, 0.15)
    assert stats.beta(451, 50).ppf([0.05, 0.95]) == pytest.approx([0.877, 0.921], abs=5e-4)
    assert 0.1 / (1 - 0.446) == pytest.approx(0.18, abs=0.005)


def test_binomial_p_value_is_valid():
    for M in (40, 150):
        for R in (0.15, 0.2, 0.3):
            k = np.arange(M + 1)
            p = stats.binom.cdf(k, M, 0.15)
            for u in (0.01, 0.1, 0.3):
                assert stats.binom.pmf(k, M, R)[p <= u].sum() <= u + 1e-12


def test_trajectory_numbers():
    assert 0.95**20 == pytest.approx(0.358, abs=5e-4) and max(0, 1 - 20 * 0.05) == pytest.approx(0)
    assert stats.beta(3.8, 0.2).mean() == pytest.approx(0.95)
    assert exp(betaln(23.8, 0.2) - betaln(3.8, 0.2)) == pytest.approx(0.68, abs=5e-3)
    assert 100 * (1 - 0.9 ** (1 / 20)) == pytest.approx(0.53, abs=5e-3)
    assert 0.98**20 == pytest.approx(0.668, abs=5e-4) and 1 - 20 * 0.02 == pytest.approx(0.60)
    assert 0.8 * 0.005 + 0.2 * 0.08 == pytest.approx(0.02)
    assert 0.995**20 == pytest.approx(0.905, abs=5e-4) and 0.92**20 == pytest.approx(0.189, abs=5e-4)
    assert 0.8 * 0.995**20 + 0.2 * 0.92**20 == pytest.approx(0.761, abs=5e-4)
    a, b = 0.8 * 0.995**19, 0.2 * 0.92**19
    assert (a * 0.005 + b * 0.08) / (a + b) == pytest.approx(0.0090, abs=5e-5)
    se = sqrt(0.02 * 0.98 / 1000)
    assert 100 * se == pytest.approx(0.44, abs=5e-3) and 0.98**20 * sqrt(20) * se / 0.98 == pytest.approx(0.013, abs=6e-4)


def test_frechet_bounds_attained_and_association_inequality():
    g = np.random.default_rng(1)
    u = (np.arange(100_000) + 0.5) / 100_000
    for p in (np.array([0.05, 0.1, 0.2]), np.array([0.5, 0.6, 0.4])):
        assert np.mean(~(u[:, None] < p).any(1)) == pytest.approx(1 - p.max(), abs=1e-4)
        start = np.r_[0, np.cumsum(p)[:-1]]
        hit = np.zeros(len(u), bool)
        for s_, q in zip(start, p):
            s_ = min(s_, 1 - q)                       # overlap so that the intervals stay inside (0, 1)
            hit |= (u >= s_) & (u < s_ + q)
        assert np.mean(~hit) == pytest.approx(max(0, 1 - p.sum()), abs=1e-4)
    for _ in range(50):                               # claim (c), on random monotone hazards
        w = g.dirichlet(np.ones(6)); f = np.sort(g.random((5, 6)), 1)[:, ::-1]
        assert w @ f.prod(0) >= np.prod(f @ w) - 1e-12


def test_selection_of_sample_sizes():
    need = lambda a: next(n for n in range(1, 5000) if ceil((n + 1) * (1 - a) - 1e-9) <= n)
    assert (need(0.1), need(0.1 / 12), need(0.05), need(0.05 / 25), need(0.02)) == (9, 119, 19, 499, 49)


def test_p1_p3():
    assert ceil(30 * 0.9 - 1e-9) == 27 and 0.10 / 0.88 == pytest.approx(0.114, abs=5e-4)
    assert threshold(np.r_[np.full(25, -1.0), 1.2, 1.9, 2.4, 3.1], 0.1) == 1.9
    assert 0.05 / 0.75 == pytest.approx(0.067, abs=5e-4) and 0.05 * 0.75 == pytest.approx(0.0375)
    assert 0.1 / 0.7 == pytest.approx(0.143, abs=5e-4)


def test_annotator_bound_by_exact_computation():
    """N false claims kept, each overlooked independently with probability eta: P(A) = E[1 - eta^N] >= (1 - eta) P(N >= 1)."""
    g = np.random.default_rng(2)
    for _ in range(50):
        pn, eta = g.dirichlet(np.ones(5)), g.random()
        assert np.sum(pn * (1 - eta ** np.arange(5))) >= (1 - eta) * (1 - pn[0]) - 1e-12


def test_p5():
    def score(v, wrong):
        return min(v[: min(wrong)]) if wrong else -np.inf
    s = [score((3.0, 1.2, 2.5, 0.4), [3]), score((0.7, 2.0, 1.5), [1]), score((1.0, 2.0), []), score((2.0, 2.8, -1.0, 3.0), [2, 4])]
    assert s == [1.2, 0.7, -np.inf, 2.0] and [x > 1.0 for x in s] == [True, False, False, True]
    assert 0.1 * 0.3 == pytest.approx(0.030) and 0.03 + 0.9 * 0.9 == pytest.approx(0.84)
    assert 0.03 / 0.84 == pytest.approx(0.036, abs=5e-4)


def test_e_process_numbers():
    f = lambda p: 7 / 3 * p + 3 / 7 * (1 - p)
    assert f(0.3) == pytest.approx(1) and f(0.2) < 1 and f(1) - f(0) == pytest.approx(40 / 21)
    assert (7 / 3) ** 5 == pytest.approx(69, abs=0.5) and (7 / 3) ** 3 == pytest.approx(12.7, abs=0.05)
    assert ceil(log(20) / log(7 / 3)) == 4
    assert 5.6 / 7 == pytest.approx(0.80) and 0.6 / 2 == pytest.approx(0.3)
    k = np.linspace(0, 10, 100_001)[:-1]
    growth = 0.18 * np.log1p(k * 0.9) + 0.82 * np.log1p(-k * 0.1)
    assert k[growth.argmax()] == pytest.approx(0.89, abs=5e-3) and growth.max() == pytest.approx(0.0295, abs=5e-5)
    assert log(20) / growth.max() == pytest.approx(100, abs=3)


def test_reveal_rate():
    lo, hi = clopper_pearson(12, 60)
    assert 0.2 / (1 - 0.06 / 0.30) == pytest.approx(0.25)
    assert (lo / 0.8, hi / 0.8) == pytest.approx((0.13, 0.40), abs=6e-3)


def test_cumulative():
    sd = sqrt(0.09 * (1 / 200 + 1 / 502))
    assert sd == pytest.approx(0.025, abs=5e-4) and 0.05 / sd == pytest.approx(2.0, abs=0.05)
    assert stats.betabinom(200, 50, 451).sf(29) == pytest.approx(0.036, abs=5e-4)
    assert stats.binom(200, 0.1).sf(29) == pytest.approx(0.016, abs=5e-4)
    assert sqrt(0.64 + 1.44 / 9) == pytest.approx(0.89, abs=5e-3) and 1.2 / 3 == pytest.approx(0.4)


def test_false_share_is_not_monotone():
    v, false = np.array([2.0, 1.0]), np.array([True, False])
    share = [np.sum(false & (v > l)) / np.sum(v > l) for l in (0.0, 1.0)]
    assert share == [0.5, 1.0]
