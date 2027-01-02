"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 5.5, recomputed."""
from itertools import product
from math import log, sqrt

import numpy as np
import pytest
from scipy.stats import norm


def V0(b, c_fn=30.0, c_fp=10.0):
    return max(-c_fn * b, -c_fp * (1 - b))


def post(b, acc):
    """[(posterior, probability)] for the readings 'healthy', 'stressed'."""
    out = []
    for l1, l0 in ((1 - acc, acc), (acc, 1 - acc)):
        p = b * l1 + (1 - b) * l0
        out.append((b * l1 / p, p))
    return out


def V(b, n, acc, look=1.0, hover=0.5, **c):
    best = V0(b, **c)
    if n:
        best = max(best, -look + sum(p * V(x, n - 1, acc, look, hover, **c) for x, p in post(b, acc)), -hover + V(b, n - 1, acc, look, hover, **c))
    return best


def gross(b, acc, **c):
    return sum(p * V0(x, **c) for x, p in post(b, acc)) - V0(b, **c)


def qmdp(b, n, acc, hover=0.5):
    q = {"leave": -30 * b, "treat": -10 * (1 - b)}
    if n:
        q["look"] = -1.0
        if hover is not None:
            q["hover"] = -hover
    a = max(q, key=q.get)
    if a == "look":
        return -1 + sum(p * qmdp(x, n - 1, acc, hover) for x, p in post(b, acc))
    return -hover + qmdp(b, n - 1, acc, hover) if a == "hover" else q[a]


def test_worked_example():
    (bh, ph), (bs, ps) = post(0.25, 0.8)
    assert (ps, bs, ph, bh) == pytest.approx((0.35, 0.571, 0.65, 0.077), abs=0.0005)
    assert ps * bs + ph * bh == pytest.approx(0.25)
    assert V0(0.25) == -7.5 and -30 * 0.25 == -10 * 0.75
    assert (-1 - 0.2 * 10, -1 - 0.2 * 30) == pytest.approx((-3, -7))
    # eight vectors at stage 1, three of them maximal somewhere
    G0 = [(0, -30), (-10, 0)]
    G1 = [*G0, *[(-0.5 + h, -0.5 + s) for h, s in G0]]
    G1 += [(-1 + 0.8 * a[0] + 0.2 * c[0], -1 + 0.2 * a[1] + 0.8 * c[1]) for a, c in product(G0, G0)]
    assert len(G1) == 8
    g = np.array(G1); b = np.linspace(0, 1, 2001)
    vals = g[:, [0]] * (1 - b) + g[:, [1]] * b
    best = {tuple(np.round(g[i], 9)) for i in np.unique(vals.argmax(0))}
    assert best == {(0, -30), (-10, 0), (-3, -7)}
    assert 3 / 26 == pytest.approx(0.115, abs=0.0005)
    for edge, other in ((3 / 26, lambda x: 30 * x), (0.5, lambda x: 10 * (1 - x))):
        assert 3 + 4 * edge == pytest.approx(other(edge))
    assert V(0.25, 1, 0.8) == pytest.approx(-4) and gross(0.25, 0.8) == pytest.approx(4.5)
    assert [qmdp(0.25, n, 0.8) for n in (1, 2)] == pytest.approx([-8, -8.5])
    assert V(0.25, 2, 0.8) == pytest.approx(-4)
    assert 14**2 + 14 + 2 == 212


def test_p1():
    (bh, ph), (bs, ps) = post(0.25, 0.9)
    assert (ps, bs, ph, bh) == pytest.approx((0.30, 0.75, 0.70, 0.036), abs=0.0005)
    lo, hi = 2 / 28, 8 / 12
    assert (lo, hi) == pytest.approx((0.071, 0.667), abs=0.0005)
    assert 2 + 2 * lo == pytest.approx(30 * lo) and 2 + 2 * hi == pytest.approx(10 * (1 - hi))
    assert V(0.25, 1, 0.9) == pytest.approx(-2.5)
    assert qmdp(0.25, 1, 0.9) == qmdp(0.25, 1, 0.8) == -8


def test_p3():
    lo, hi = 1 / 13, 4 / 7
    assert (lo, hi) == pytest.approx((0.077, 0.571), abs=0.0005)
    for b in np.linspace(0.005, 0.995, 199):
        assert gross(b, 0.8) >= -1e-12
        if abs(b - lo) > 1e-3 and abs(b - hi) > 1e-3:
            assert (gross(b, 0.8) > 1e-9) == (lo < b < hi)


def test_p4():
    assert qmdp(0.25, 1, 0.8, hover=None) == pytest.approx(-4)
    (bh, _), (bs, _) = post(0.25, 0.8)
    assert (-10 * (1 - bs), -30 * bh) == pytest.approx((-4.29, -2.31), abs=0.005)
    assert gross(bs, 0.8) == pytest.approx(0, abs=1e-12) and gross(bh, 0.8) == pytest.approx(0, abs=1e-12)
    assert qmdp(0.25, 2, 0.8, hover=None) == pytest.approx(-5)
    s, h = 0.25 * np.array([0.64, 0.32, 0.04]), 0.75 * np.array([0.04, 0.32, 0.64])
    assert np.r_[s, h] == pytest.approx([0.16, 0.08, 0.01, 0.03, 0.24, 0.48])
    cost = np.minimum(30 * s, 10 * h)
    assert cost == pytest.approx([0.3, 2.4, 0.3]) and cost.sum() == pytest.approx(3.0)


def test_p5():
    c = dict(c_fn=10.0, c_fp=10.0)
    (bh, ph), (bs, ps) = post(0.1, 0.8)
    assert (ps, bs) == pytest.approx((0.26, 0.308), abs=0.0005) and gross(0.1, 0.8, **c) == pytest.approx(0)
    assert post(bs, 0.8)[1][0] == pytest.approx(0.64) and post(bh, 0.8)[1][0] == pytest.approx(0.1)
    two = V(0.1, 2, 0.8, look=0.0, hover=9.0, **c) - V0(0.1, **c)
    assert two == pytest.approx(0.28) and 10 * (0.064 - 0.036) == pytest.approx(0.28)
    p_max = 0.28 / 1.26
    assert p_max == pytest.approx(0.222, abs=0.0005)
    assert V(0.1, 2, 0.8, look=p_max - 1e-3, hover=9.0, **c) > -1 + 1e-6
    assert V(0.1, 2, 0.8, look=p_max + 1e-3, hover=9.0, **c) == pytest.approx(-1)


def test_p6_range():
    assert 1 / 100 == 0.01 and 1 - 1 / 30 == pytest.approx(0.967, abs=0.0005)


def test_cumulative():
    D = 0.25 / np.array([0.0625 / 3, 0.04 + 0.0625 / 3, 0.04])
    assert D == pytest.approx([12, 4.11, 6.25], abs=0.005)
    assert norm.cdf(-np.sqrt(D) / 2) == pytest.approx([0.042, 0.155, 0.106], abs=0.0005)
    assert sqrt(D[1]) / 2 == pytest.approx(1.014, abs=0.0005)
    evpi = -V0(0.25)
    assert evpi == 7.5 and V0(0.25) + evpi - 1 == -1 and gross(0.25, 0.8) / evpi == pytest.approx(0.6)
    ratio = (1.54 / 0.80) ** 2
    assert ratio == pytest.approx(3.7, abs=0.01) and (ratio - 1) / 24 == pytest.approx(0.11, abs=0.005) and 2000 / 3.7 == pytest.approx(540, abs=1)


def test_theorems_on_random_pomdps():
    """Alpha-vectors equal history recursion; convexity; Jensen; QMDP bound; on POMDPs whose state moves."""
    rng = np.random.default_rng(5)
    nS, nA, nO, gam = 3, 2, 2, 0.9
    for _ in range(5):
        T = rng.dirichlet(np.ones(nS), (nA, nS)); O = rng.dirichlet(np.ones(nO), (nA, nS)); r = rng.normal(size=(nS, nA))
        G, VM = np.zeros((1, nS)), np.zeros(nS)
        gammas, vm = [G], [VM]
        for _n in range(3):
            new = []
            for a in range(nA):
                g = [(T[a] * O[a][:, o]) @ G.T for o in range(nO)]            # states x vectors
                for kappa in product(range(len(G)), repeat=nO):
                    new.append(r[:, a] + gam * sum(g[o][:, k] for o, k in enumerate(kappa)))
            assert len(new) == nA * len(G) ** nO
            G = np.array(new); gammas.append(G)
            VM = (r + gam * np.einsum("ast,t->sa", T, VM)).max(1); vm.append(VM)

        def rec(b, n):
            if n == 0:
                return 0.0
            best = -np.inf
            for a in range(nA):
                pred, tot = b @ T[a], b @ r[:, a]
                for o in range(nO):
                    j = pred * O[a][:, o]
                    tot += gam * j.sum() * rec(j / j.sum(), n - 1)
                best = max(best, tot)
            return best

        for _b in range(10):
            b, c, w = rng.dirichlet(np.ones(nS)), rng.dirichlet(np.ones(nS)), rng.random()
            val = lambda x, n: (gammas[n] @ x).max()
            assert rec(b, 3) == pytest.approx(val(b, 3))
            assert val(w * b + (1 - w) * c, 3) <= w * val(b, 3) + (1 - w) * val(c, 3) + 1e-12
            Q = r + gam * np.einsum("ast,t->sa", T, vm[2])
            assert val(b, 3) <= (b @ Q).max() + 1e-12 <= b @ vm[3] + 2e-12
            for a in range(nA):
                pred = b @ T[a]
                js = [pred * O[a][:, o] for o in range(nO)]
                assert sum(js) == pytest.approx(pred)
                assert sum(j.sum() * val(j / j.sum(), 2) for j in js) >= val(pred, 2) - 1e-12


def test_one_look_of_the_descend_problem():
    """Closed form for one look and a decision: 1.72 at 40 m and 5.83 at 20 m (lab A3)."""
    L, t = log(0.3 / 0.7), log(30 / 100)
    for sigma, want in ((1.0, 1.72), (0.5, 5.83)):
        D = (0.5 / sigma) ** 2
        miss = norm.cdf((t - L - D / 2) / sqrt(D)); false = norm.sf((t - L + D / 2) / sqrt(D))
        assert 21.0 - (0.3 * 100 * miss + 0.7 * 30 * false) == pytest.approx(want, abs=0.01)
    assert min(0.3 * 100, 0.7 * 30) == pytest.approx(21.0)
    assert (0.5 / 1.0) ** 2 / 2 == 0.125
