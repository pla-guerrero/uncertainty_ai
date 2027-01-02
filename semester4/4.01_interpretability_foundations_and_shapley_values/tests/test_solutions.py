"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.1, recomputed."""
from itertools import combinations, permutations
from math import comb, factorial, pi, sqrt

import numpy as np
import pytest

A, B, UC, UD = 104.36, 102.86, 0.02, 0.0015
S2 = UC**2 + UD**2 / 4
RHO = (UC**2 - UD**2 / 4) / S2


def subsets(players):
    return [frozenset(c) for r in range(len(players) + 1) for c in combinations(players, r)]


def shapley(v, k):
    """Average over orders; v maps frozensets to values."""
    phi = np.zeros(k)
    for order in permutations(range(k)):
        S = frozenset()
        for i in order:
            phi[i] += v[S | {i}] - v[S]
            S = S | {i}
    return phi / factorial(k)


def dividend(v, T):
    return sum((-1) ** (len(T) - len(S)) * v[S] for S in subsets(sorted(T)))


@pytest.fixture(scope="module")
def game():
    rng = np.random.default_rng(1)
    v = {S: float(rng.normal()) for S in subsets(range(4))}
    v[frozenset()] = 0.0
    return v


def test_result_1(game):
    k, sets = 4, [S for S in subsets(range(4)) if S]
    U = np.array([[float(T <= S) for T in sets] for S in sets])
    assert np.linalg.matrix_rank(U) == 2**k - 1, "the unanimity games are a basis"
    c = np.linalg.solve(U, [game[S] for S in sets])
    assert c == pytest.approx([dividend(game, T) for T in sets])
    by_div = [sum(ci / len(T) for ci, T in zip(c, sets) if i in T) for i in range(k)]
    weights = [sum(factorial(len(S)) * factorial(k - len(S) - 1) / factorial(k) * (game[S | {i}] - game[S])
                   for S in subsets(range(k)) if i not in S) for i in range(k)]
    assert by_div == pytest.approx(shapley(game, k)) and weights == pytest.approx(shapley(game, k))
    R, i = frozenset({0, 2}), 3
    assert dividend(game, R | {i}) == pytest.approx(sum((-1) ** (2 - len(S)) * (game[S | {i}] - game[S]) for S in subsets([0, 2])))


def test_why_rules_are_inefficient(game):
    last = [sum(dividend(game, T) for T in subsets(range(4)) if i in T) for i in range(4)]
    full = frozenset(range(4))
    assert last == pytest.approx([game[full] - game[full - {i}] for i in range(4)])
    assert abs(sum(last) - game[full]) > 1e-3


def test_kernel_shap_regression(game):
    """Section 8: constrained weighted least squares returns the Shapley values."""
    k, sets = 4, [S for S in subsets(range(4)) if 0 < len(S) < 4]
    Z = np.array([[float(i in S) for i in range(k)] for S in sets])
    W = np.diag([(k - 1) / (comb(k, len(S)) * len(S) * (k - len(S))) for S in sets])
    y = np.array([game[S] for S in sets])
    KKT = np.block([[Z.T @ W @ Z, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    sol = np.linalg.solve(KKT, np.append(Z.T @ W @ y, game[frozenset(range(k))]))
    assert sol[:k] == pytest.approx(shapley(game, k))


def test_worked_case():
    assert RHO == pytest.approx(0.99719, abs=5e-6)
    assert (A - RHO * B, RHO * A - B) == pytest.approx((1.789, 1.207), abs=0.0006)
    table = {(UC, UC): (0.030, 2.087, -2.057, 0.021, 0.009), (UD / 2, -UD / 2): (0.155, 0.078, 0.077, 0.079, 0.077)}
    for (ei, eo), (f0, mi, mo, ci, co) in table.items():
        f = A * ei - B * eo
        a, b = (A - RHO * B) * ei, (RHO * A - B) * eo
        assert (f, A * ei, -B * eo, (a + f - b) / 2, (b + f - a) / 2) == pytest.approx((f0, mi, mo, ci, co), abs=0.00051)
    assert 1 / (1 - RHO**2) == pytest.approx(178, abs=0.5)
    from scipy.stats import norm
    assert 2 * norm.sf(3 * UD / sqrt(2 * S2)) == pytest.approx(0.87, abs=0.005)


def test_p1():
    f = frozenset
    v = {f(): 0, f({0}): .3, f({1}): .2, f({2}): .1, f({0, 1}): .6, f({0, 2}): .4, f({1, 2}): .3, f({0, 1, 2}): 1.0}
    assert [dividend(v, T) for T in (f({0, 1}), f({0, 2}), f({1, 2}), f({0, 1, 2}))] == pytest.approx([.1, 0, 0, .3])
    assert shapley(v, 3) == pytest.approx([.45, .35, .20])
    assert 1 - v[f({1, 2})] == pytest.approx(0.7)


def test_p3():
    c, s = 0.10 * 0.40 * 1200 / pi, 0.3
    assert c / 0.10 == pytest.approx(152.789, abs=0.001) and c == pytest.approx(15.279, abs=0.0005)
    vi, vo = 0.16 * c**2 + s**2, c**2 + s**2
    assert (sqrt(vi), sqrt(vo), (0.4 * c**2 + s**2) / sqrt(vi * vo)) == pytest.approx((6.119, 15.282, 0.9996), abs=0.0005)
    expected = {(c, 0.0): (10.19, -10.19, 0.0147, 0.0059, 0.0044, -0.0044), (0.0, s): (0.50, -0.20, 0.0007, 0.0001, 0.150, 0.150)}
    for (dc, dF), ref in expected.items():
        di, do = 0.4 * dc + dF, dc + dF
        mi, mo = s**2 * di / vi, s**2 * do / vo
        got = (di / 0.6, -0.4 * do / 0.6, mi, mo, (mi + dF - mo) / 2, (mo + dF - mi) / 2)
        assert got[:2] == pytest.approx(ref[:2], abs=0.005) and got[2:4] == pytest.approx(ref[2:4], abs=5e-5) and got[4:] == pytest.approx(ref[4:], abs=0.0005)
    assert 0.4 * c == pytest.approx(6.112, abs=0.0005)


def test_p4():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 1_000_000))
    f, p1, p2 = x[0] + x[0] * x[1], x[0] + x[0] * x[1] / 2, x[0] * x[1] / 2
    assert f == pytest.approx(p1 + p2)
    V = f.var()
    assert V == pytest.approx(2, abs=0.03)
    assert [p1.var() / V, p2.var() / V] == pytest.approx([0.625, 0.125], abs=0.005)
    assert [np.cov(p1, f)[0, 1] / V, np.cov(p2, f)[0, 1] / V] == pytest.approx([0.75, 0.25], abs=0.005)
    assert (2 + 2 * -1, 2 + 2 * -1 / 2, 2 * -1 / 2) == (0, 1, -1)


def test_p5():
    V = S2 * (A**2 + B**2 - 2 * RHO * A * B)
    assert sqrt(V) == pytest.approx(0.1583, abs=5e-5) and V == pytest.approx(0.0251, abs=5e-5)
    assert S2 == pytest.approx(4.0056e-4, abs=1e-8)
    assert 2 * A**2 * S2 == pytest.approx(8.73, abs=0.006) and 2 * A**2 * S2 / V == pytest.approx(348, abs=0.6)
    cond = 2 * A**2 * S2 * (1 - RHO**2)
    assert cond == pytest.approx(0.0489, abs=5e-5) and cond / (2 * V) == pytest.approx(0.977, abs=0.0005)
    x = np.random.default_rng(0).multivariate_normal([0, 0], [[1, .8], [.8, 1]], 1_000_000)
    xp = np.random.default_rng(1).permutation(x[:, 0])
    assert np.mean((x[:, 0] - xp) ** 2 * x[:, 1] ** 2) == pytest.approx(3.28, abs=0.04)
    assert (x[:, 0] * x[:, 1]).var() == pytest.approx(1.64, abs=0.02)


def test_p6():
    Sigma = np.array([[1, 1, 0], [1, 2, 1], [0, 1, 1.0]])     # X1 = Z, X2 = X3 + Z, X3 = Y
    g = Sigma[:, 2]
    v = {S: float(g[list(S)] @ np.linalg.pinv(Sigma[np.ix_(list(S), list(S))]) @ g[list(S)]) if S else 0.0 for S in subsets(range(3))}
    assert v[frozenset({0})] == 0 and v[frozenset({1})] == pytest.approx(0.5) and v[frozenset({0, 1})] == pytest.approx(1)
    assert 1 - v[frozenset({1, 2})] == pytest.approx(0)
    assert shapley(v, 3) == pytest.approx([1 / 12, 1 / 3, 7 / 12])


def test_cumulative():
    assert 100 * (0.0189 / 0.002) ** 2 == pytest.approx(8900, abs=50)
    assert 256 * (0.0123 / 0.002) ** 2 == pytest.approx(9700, abs=50)
    assert 0.446**2 / (0.446**2 + 0.34**2) == pytest.approx(0.63, abs=0.005)
