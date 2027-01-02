"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.3, recomputed."""
from itertools import product
from math import factorial, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

E_OUT, D, R, F = 1200.0, 0.40, 0.40, 1.5
L_OUT = R * E_OUT / np.pi + F
L_IN = R * D * E_OUT / np.pi + F


def ig(grad, x, b, n=20_000):
    """Integrated gradients by the midpoint rule; grad maps (n, p) -> (n, p)."""
    x, b = np.asarray(x, float), np.asarray(b, float)
    a = ((np.arange(n) + 0.5) / n)[:, None]
    return (x - b) * grad(b + a * (x - b)).mean(0)


def shapley(v, p):
    """Exact Shapley values of a set function given on frozensets."""
    phi = np.zeros(p)
    for j in range(p):
        for bits in product([0, 1], repeat=p):
            if not bits[j]:
                S = frozenset(i for i in range(p) if bits[i])
                phi[j] += factorial(len(S)) * factorial(p - len(S) - 1) / factorial(p) * (v(S | {j}) - v(S))
    return phi


def test_fld_baselines():
    assert (L_IN, L_OUT) == pytest.approx((62.6155, 154.2887), abs=5e-5)
    grad = lambda z: np.column_stack([1 / (1 - z[:, 2]), -z[:, 2] / (1 - z[:, 2]), (z[:, 0] - z[:, 1]) / (1 - z[:, 2]) ** 2])
    x = [L_IN, L_OUT, D]
    assert ig(grad, x, [0, 0, D]) == pytest.approx([104.36, -102.86, 0], abs=0.005)
    assert ig(grad, x, [L_IN / 2, L_OUT / 2, D]) == pytest.approx([52.18, -51.43, 0], abs=0.005)
    assert D * L_OUT == pytest.approx(61.72, abs=0.005)
    assert ig(grad, x, [D * L_OUT, L_OUT, D]) == pytest.approx([1.5, 0, 0], abs=1e-9)
    assert 104.36 / 1.5 == pytest.approx(70, abs=1), "problem zero: a factor of about seventy"
    # a baseline that differs in d as well: completeness for a non-linear case
    b = np.array([30.0, 100.0, 0.2])
    assert ig(grad, x, b).sum() == pytest.approx(F - (b[0] - b[2] * b[1]) / (1 - b[2]), abs=1e-5)


def test_baseline_derivative():
    """Result 1(b) against finite differences for a smooth non-additive function."""
    f = lambda z: np.sin(z[..., 0]) * z[..., 1] ** 2 + z[..., 0] * z[..., 1]
    g = lambda z: np.column_stack([np.cos(z[:, 0]) * z[:, 1] ** 2 + z[:, 1], 2 * np.sin(z[:, 0]) * z[:, 1] + z[:, 0]])
    H = lambda z: np.array([[-np.sin(z[:, 0]) * z[:, 1] ** 2, 2 * np.cos(z[:, 0]) * z[:, 1] + 1],
                            [2 * np.cos(z[:, 0]) * z[:, 1] + 1, 2 * np.sin(z[:, 0])]])
    x, b, n, h = np.array([0.9, 1.4]), np.array([0.2, -0.3]), 20_000, 1e-4
    a = (np.arange(n) + 0.5) / n
    z = b + a[:, None] * (x - b)
    J = (x - b)[:, None] * (H(z) * (1 - a)).mean(-1) - np.diag(g(z).mean(0))
    num = np.column_stack([(ig(g, x, b + h * e) - ig(g, x, b - h * e)) / (2 * h) for e in np.eye(2)])
    assert J == pytest.approx(num, abs=1e-5)
    assert J.sum(0) == pytest.approx(-g(b[None])[0], abs=1e-5)
    assert ig(g, x, b).sum() == pytest.approx(f(x) - f(b), abs=1e-6)


def test_linear_model_any_attribution():
    w, x, want = np.array([2.0, -0.5, 1.0]), np.array([0.3, 0.7, 0.1]), np.array([-5.0, 40.0, 0.25])
    assert ig(lambda z: np.tile(w, (len(z), 1)), x, x - want / w) == pytest.approx(want)


def test_p1():
    g = lambda z: z[:, ::-1]
    assert ig(g, [2, 3], [0, 0]) == pytest.approx([3, 3]) and ig(g, [2, 3], [1, 0]) == pytest.approx([1.5, 4.5])


def test_removal_agreement_and_conditional():
    rng = np.random.default_rng(0)
    bg, x = rng.normal(size=(500, 3)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 1]]), np.array([0.4, -1.0, 0.8])
    fs = [np.sin, np.exp, np.square]
    v = lambda S: np.mean(sum(fs[j](np.full(500, x[j]) if j in S else bg[:, j]) for j in range(3)))
    want = [fs[j](x[j]) - fs[j](bg[:, j]).mean() for j in range(3)]
    assert shapley(v, 3) == pytest.approx(want)
    assert [v({0, 1, 2}) - v({0, 1, 2} - {j}) for j in range(3)] == pytest.approx(want)
    rho, x1, x2 = 0.95, 0.5, 1.5
    vals = {frozenset(): 0.0, frozenset({0}): x1, frozenset({1}): rho * x2, frozenset({0, 1}): x1}
    assert shapley(vals.__getitem__, 2) == pytest.approx([-0.2125, 0.7125])
    assert rho * x2 == pytest.approx(1.425) and 0.5 * rho * x2 == pytest.approx(0.7125)


def test_off_manifold_distance():
    rho = 0.95
    d2 = lambda a, b: (a**2 - 2 * rho * a * b + b**2) / (1 - rho**2)
    assert 2 / (1 - rho**2) == pytest.approx(20.5, abs=0.05) and 1 - rho**2 == pytest.approx(0.0975)
    assert d2(0.5, -1.5) == pytest.approx(40.3, abs=0.05) and -2 * rho * 0.5 * -1.5 == pytest.approx(1.425)
    z = np.random.default_rng(1).normal(size=(400_000, 2))
    assert d2(z[:, 0], z[:, 1]).mean() == pytest.approx(20.5, rel=0.01)
    assert d2(z[:, 0], rho * z[:, 0] + sqrt(1 - rho**2) * z[:, 1]).mean() == pytest.approx(2, rel=0.01)


def test_impossibility_construction():
    """P2, and Claim A for an arbitrary g, a baseline distribution and mass on the right."""
    for a, s in ((1, 0.2), (-1, 0.6)):
        h = lambda t: np.where(t >= 0.5, 0.5 + a * (t - 0.6), 0.5 - 0.1 * a + s * (t - 0.5))
        assert h(0.6) - h(0.0) == pytest.approx(0.2) and 0.1 * a + 0.5 * s == pytest.approx(0.2)
    rng = np.random.default_rng(2)
    base, x, d, target = rng.normal(0.5, 1.0, 1000), 0.6, 0.1, -3.7
    for g in (np.sin, lambda t: 5 - 40 * t):
        def h(t, s):
            inner = g(np.clip(t, x - d, x + d))                      # constant tail on the left, constant part on the right
            return inner + s * np.clip(t - x - d, 0, None)
        m = np.clip(base - x - d, 0, None).mean()
        s = (g(x) - h(base, 0).mean() - target) / m
        assert h(np.array(x), s) - h(base, s).mean() == pytest.approx(target)
        t = np.linspace(x - d, x + d, 11)
        assert h(t, s) == pytest.approx(g(t))


def test_sign_disagreement():
    m = 0.6
    assert 1 / (1 - m) == pytest.approx(2.5)
    assert stats.norm.cdf(2.5) == pytest.approx(0.9938, abs=5e-5) and stats.norm.cdf(0.5) == pytest.approx(0.6915, abs=5e-5)
    p = stats.norm.cdf(2.5) - stats.norm.cdf(0.5)
    assert p == pytest.approx(0.302, abs=5e-4)
    a = np.random.default_rng(3).normal(size=400_000)
    assert np.mean(np.sign(a * (1 - m) - 1) != np.sign(2 * a - 1)) == pytest.approx(p, abs=0.004)


def test_fooling_shap():
    rng = np.random.default_rng(4)
    p = 5
    v_psi = {frozenset(i for i in range(p) if b[i]): rng.normal() for b in product([0, 1], repeat=p)}
    dN, d0 = 1.7, -0.4
    v_e = dict(v_psi)
    v_e[frozenset(range(p))] += dN
    v_e[frozenset()] += d0
    assert shapley(v_e.__getitem__, p) - shapley(v_psi.__getitem__, p) == pytest.approx(np.full(p, (dN - d0) / p))
    full = frozenset(range(6))
    e = lambda S: 1.0 if S == full else (0.5 if not S else (0.0 if 5 in S else 0.5))      # decoy is feature 5
    phi = shapley(e, 6)
    assert phi == pytest.approx([1 / 6] * 5 + [-0.5 + 1 / 6])
    assert (phi[0], phi[5], phi.sum()) == pytest.approx((0.17, -0.33, 0.5), abs=0.005)


def test_deletion_matches_fill():
    w, x = np.array([1.0, -2.0]), np.array([0.8, 0.1])
    assert w @ x == pytest.approx(0.6)
    table = {}
    for base in (0.0, 0.45):
        phi = w * (x - base)
        first = int(np.argmax(phi))
        for fill in (0.0, 0.45):
            z = x.copy()
            z[first] = fill
            table[base, fill] = w @ z
        assert phi == pytest.approx([0.8, -0.2] if base == 0 else [0.35, 0.70])
    assert [table[k] for k in ((0, 0), (0, 0.45), (0.45, 0), (0.45, 0.45))] == pytest.approx([-0.20, 0.25, 0.80, -0.10])


def test_ranking_numbers():
    z = 0.02 * sqrt(120) / 0.15
    assert z == pytest.approx(1.461, abs=5e-4) and stats.norm.cdf(-z) == pytest.approx(0.072, abs=5e-4)
    n = (stats.norm.ppf(0.95) * 0.15 / 0.02) ** 2
    assert n == pytest.approx(152.2, abs=0.05) and int(np.ceil(n)) == 153
    assert 7 * 6 // 2 == 21 and 21 * 0.05 == pytest.approx(1.05)
    assert 64 / 576 == pytest.approx(0.11, abs=0.005)


def test_cumulative():
    paired, unpaired = 0.04 + 0.04 - 2 * 0.9 * 0.04, 0.08
    assert paired == pytest.approx(0.008) and sqrt(paired) == pytest.approx(0.089, abs=5e-4) and sqrt(unpaired) == pytest.approx(0.283, abs=5e-4)
    assert unpaired / paired == pytest.approx(10)
    assert (104.36 * 0.005, 102.86 * 0.005) == pytest.approx((0.522, 0.514), abs=5e-4) and 1.5 * 0.005 == pytest.approx(0.0075)
    p, m = np.r_[0.0004, 0.0021, 0.0030, 0.011, 0.04, np.full(16, 0.061)], 21
    assert (p <= 0.05 / m).sum() == 2 and 0.05 / m == pytest.approx(0.00238, abs=5e-6)
    holm = p <= 0.05 / (m - np.arange(m))
    assert int(np.argmin(holm)) == 2 and 0.05 / 19 == pytest.approx(0.00263, abs=5e-6)
    bh = p <= 0.05 * np.arange(1, m + 1) / m
    assert np.flatnonzero(bh).max() + 1 == 3
    assert 0.05 * np.arange(1, 6) / m == pytest.approx([0.0024, 0.0048, 0.0071, 0.0095, 0.0119], abs=5e-5)
