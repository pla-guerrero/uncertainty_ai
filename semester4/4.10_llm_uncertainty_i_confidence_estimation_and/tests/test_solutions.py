"""Every analytic number quoted in notes.md, problems.md and solutions/ of Week 4.10, recomputed."""
from math import log, sqrt

import numpy as np
import pytest
from scipy import stats


def H(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def auroc(err, right):
    """Exact AUROC of two discrete score distributions given as dicts score -> mass."""
    ne, nr = sum(err.values()), sum(right.values())
    return sum(a * b * (1.0 if x > y else 0.5 if x == y else 0.0) for x, a in err.items() for y, b in right.items()) / ne / nr


def compositions(M, K):
    if K == 1:
        yield (M,)
        return
    for i in range(M + 1):
        for rest in compositions(M - i, K - 1):
            yield (i,) + rest


def exact_bias(P, M):
    pmf = stats.multinomial(M, P)
    return sum(pmf.pmf(n) * H(np.array(n) / M) for n in compositions(M, len(P))) - H(P)


def exact_kl(P, M):
    pmf, out = stats.multinomial(M, P), 0.0
    for n in compositions(M, len(P)):
        q = np.array(n) / M
        out += pmf.pmf(n) * sum(a * log(a / b) for a, b in zip(q, P) if a > 0)
    return out


def test_worked_example():
    p = [0.40, 0.20, 0.10, 0.15, 0.05, 0.10]
    assert (H(p), H([0.7, 0.2, 0.1])) == pytest.approx((1.583, 0.802), abs=0.0005)
    within = H([4 / 7, 2 / 7, 1 / 7]), H([0.75, 0.25])
    assert within == pytest.approx((0.956, 0.562), abs=0.0005)
    assert 0.7 * within[0] + 0.2 * within[1] == pytest.approx(0.781, abs=0.0005)
    assert H(p) == pytest.approx(H([0.7, 0.2, 0.1]) + 0.7 * within[0] + 0.2 * within[1])
    assert log(1.2) == pytest.approx(0.18, abs=0.003)
    rise = 0.7 * H([1 / 7, 6 / 7])
    assert rise == pytest.approx(0.287, abs=0.0005) and H([0.6, 0.1, 0.2, 0.1]) == pytest.approx(1.089, abs=0.0005)
    assert H([0.6, 0.1, 0.2, 0.1]) - H([0.7, 0.2, 0.1]) == pytest.approx(rise)


def test_rounding_map():
    for w, value in ((0.1, 2.12), (0.2, 1.46)):
        edges = np.arange(-10, 30) * w + w / 2
        assert H(np.diff(stats.norm.cdf(edges, 1.5, 0.2))) == pytest.approx(value, abs=0.005)


def test_bias_identity_bound_and_leading_term():
    P = [0.5, 0.3, 0.15, 0.05]
    for M in (1, 3, 10, 30):
        b = exact_bias(P, M)
        assert b == pytest.approx(-exact_kl(P, M), abs=1e-10)
        assert -log(1 + 3 / M) <= b <= 0
    assert exact_bias(P, 10) == pytest.approx(-0.165, abs=0.0006)
    rest = [M**2 * abs(exact_bias([0.6, 0.4], M) + 1 / (2 * M)) for M in (50, 100, 200, 400)]
    assert max(rest) / min(rest) < 1.2, "the remainder is of order 1/M^2"


def test_bias_of_the_uniform_case():
    # exact: K cells, each count binomial(10, 1/40)
    k = np.arange(1, 11)
    eh = -40 * np.sum(stats.binom.pmf(k, 10, 1 / 40) * k / 10 * np.log(k / 10))
    bias = eh - log(40)
    seen = 40 * (1 - 0.975**10)
    assert bias == pytest.approx(-1.54, abs=0.005) and 39 / 20 == 1.95
    assert ((seen - 1) / 20) / -bias == pytest.approx(0.26, abs=0.005)
    assert -log(1 + 39 / 10) < bias


def test_p1():
    p = [0.30, 0.20, 0.10, 0.25, 0.15]
    assert (H([0.6, 0.4]), H(p), H(p) - H([0.6, 0.4])) == pytest.approx((0.673, 1.544, 0.871), abs=0.0006)
    parts = H([1 / 2, 1 / 3, 1 / 6]), H([0.625, 0.375])
    assert parts == pytest.approx((1.011, 0.662), abs=0.0006) and 0.6 * parts[0] + 0.4 * parts[1] == pytest.approx(0.871, abs=0.0006)
    assert H([0.8, 0.2]) == pytest.approx(0.500, abs=0.0005) and H([0.8, 0.2]) + 1 / 20 == pytest.approx(0.550, abs=0.0005)
    assert exact_bias([0.6, 0.4], 10) == pytest.approx(-0.053, abs=0.0005)
    assert log(1.1) == pytest.approx(0.095, abs=0.0005) and H([0.8, 0.2]) - H([0.6, 0.4]) == pytest.approx(-0.17, abs=0.003)


def test_p3():
    assert (log(40), log(10)) == pytest.approx((3.69, 2.30), abs=0.005)
    assert 40 * (1 - 0.975**10) == pytest.approx(8.9, abs=0.05)
    assert np.prod([1 - i / 40 for i in range(10)]) == pytest.approx(0.29, abs=0.005)
    mm = log(10) + 9 / 20
    assert mm == pytest.approx(2.75, abs=0.005) and log(40) - mm == pytest.approx(0.94, abs=0.005)
    assert 3 / (2 * 30) == pytest.approx(0.05)


def test_p4_noisy_judge():
    E, R, al, be = {0: 0.2, 1: 0.3, 2: 0.5}, {0: 0.5, 1: 0.3, 2: 0.2}, 0.10, 0.05
    A = auroc(E, R)
    mix = lambda w, F, G: {k: (1 - w) * F[k] + w * G[k] for k in F}
    assert auroc(mix(al, E, R), mix(be, R, E)) - 0.5 == pytest.approx((1 - al - be) * (A - 0.5))
    m = [0.5 + 0.85 * (a - 0.5) for a in (0.67, 0.60)]
    assert m == pytest.approx([0.6445, 0.585]) and m[0] - m[1] == pytest.approx(0.06, abs=0.001)


def metric_form(a, q, E, R):
    """Exact AUROCs of length and of a score under 'right and short', from the joint distribution."""
    err_len = {1: 1 - q, 0: (1 - a) * q}
    err_u = {k: (1 - a) * E[k] + a * (1 - q) * R[k] for k in E}
    return auroc(err_len, {0: a * q}), auroc(err_u, R)


def test_p5_length():
    E, R = {0: 0.2, 1: 0.3, 2: 0.5}, {0: 0.5, 1: 0.3, 2: 0.2}
    for a, q in ((0.7, 0.5), (0.598, 0.663)):
        L, U = metric_form(a, q, E, R)
        assert L == pytest.approx(0.5 + (1 - q) / (2 * (1 - a * q)))
        assert U == pytest.approx(((1 - a) * auroc(E, R) + 0.5 * a * (1 - q)) / (1 - a * q))
    assert 0.5 + 0.5 / (2 * 0.65) == pytest.approx(0.885, abs=0.0005)
    assert (0.3 * 0.80 + 0.35 * 0.5) / 0.65 == pytest.approx(0.638, abs=0.0005)
    assert 0.35 / 0.65 > 0.5
    assert [n for n in range(2, 20) if 4 / (n + 2) > 0.5] == [2, 3, 4, 5]
    assert 14 / 18 == pytest.approx(0.78, abs=0.005) and 4 / 11 == pytest.approx(0.36, abs=0.005)


def test_p6_blind_spot():
    assert 1 - 0.355 / 2 == pytest.approx(0.82, abs=0.005)
    assert (0.666 - 0.645 * 0.798) / 0.355 == pytest.approx(0.43, abs=0.005)
    # Result 3 by enumeration: all placements of two labels on five facts with tied scores
    from itertools import combinations
    u, vals = [0.1, 0.4, 0.4, 0.7, 0.9], []
    for z in combinations(range(5), 2):
        o = [i for i in range(5) if i not in z]
        vals.append(np.mean([1.0 if u[i] > u[j] else 0.5 if u[i] == u[j] else 0.0 for i in z for j in o]))
    assert np.mean(vals) == pytest.approx(0.5)
    u = [1, 2, 3, 4, 5]
    vals = [np.mean([u[i] > u[j] for i in z for j in range(5) if j not in z]) for z in combinations(range(5), 2)]
    assert np.std(vals) == pytest.approx(sqrt(6 / (12 * 2 * 3)))


def test_cumulative():
    assert (log(2), H([0.9, 0.1]), log(2) - H([0.9, 0.1]), H([0.95, 0.05])) == pytest.approx((0.693, 0.325, 0.368, 0.199), abs=0.0006)
    assert 1 - 0.598 == pytest.approx(0.402)
    assert (2 / sqrt(10), sqrt(4 / 10 + 1)) == pytest.approx((0.63, 1.18), abs=0.005)
