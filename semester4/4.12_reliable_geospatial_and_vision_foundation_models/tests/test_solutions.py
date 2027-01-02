"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.12, recomputed."""
from math import ceil, pi, sqrt

import numpy as np
import pytest
from scipy import optimize, special, stats

Phi, sig = stats.norm.cdf, special.expit


def quad(m, v):
    x, w = np.polynomial.hermite_e.hermegauss(80)
    return sig(m + sqrt(v) * x) @ w / sqrt(2 * pi)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((60, 5)) @ rng.standard_normal((5, 5))
    Z = (Z - Z.mean(0)) / Z.std(0)
    return Z, 2 + Z @ rng.standard_normal(5) + 0.5 * rng.standard_normal(60), rng.standard_normal((7, 5)) * 3


def test_result_1_by_brute_force(data):
    Z, y, zs = data
    n, p = Z.shape
    a, s2 = 0.7, 0.25
    g = lambda q: np.sum((y - q[0] - Z @ q[1:]) ** 2) / (2 * s2) + a / 2 * q[1:] @ q[1:]
    V = np.linalg.inv(a * np.eye(p) + Z.T @ Z / s2)
    m = V @ Z.T @ y / s2
    opt = optimize.minimize(g, np.zeros(p + 1), tol=1e-12)
    assert opt.x == pytest.approx(np.r_[y.mean(), m], abs=1e-4)
    X = np.column_stack([np.ones(n), Z])
    C = np.linalg.inv(X.T @ X / s2 + np.diag(np.r_[0, np.full(p, a)]))            # posterior of (b, w) with flat prior on b
    assert C[0, 1:] == pytest.approx(np.zeros(p), abs=1e-12) and C[0, 0] == pytest.approx(s2 / n)
    u2 = np.einsum("ij,jk,ik->i", np.column_stack([np.ones(7), zs]), C, np.column_stack([np.ones(7), zs]))
    S = Z.T @ Z / n
    D2 = np.einsum("ij,jk,ik->i", zs, np.linalg.inv(S + a * s2 / n * np.eye(p)), zs)
    assert u2 == pytest.approx(s2 / n * (1 + D2), rel=1e-10)
    d = np.linspace(-1, 1, p + 1)                                                 # no remainder in the expansion
    h = np.linalg.inv(C)
    assert g(np.r_[y.mean(), m] + d) - g(np.r_[y.mean(), m]) == pytest.approx(d @ h @ d / 2, rel=1e-9)
    assert np.mean(np.einsum("ij,jk,ik->i", Z, np.linalg.inv(S), Z)) == pytest.approx(p)


def test_p1_scale():
    u = lambda D2, n=400: 0.44 * sqrt((1 + D2) / n)
    assert (u(32), u(250), u(250, 4000)) == pytest.approx((0.126, 0.349, 0.110), abs=0.0005)
    assert sqrt(0.44**2 + u(32) ** 2) == pytest.approx(0.458, abs=0.0005)
    assert sqrt(0.44**2 + u(250) ** 2) == pytest.approx(0.561, abs=0.0005)
    assert u(399) == pytest.approx(0.44)
    assert stats.chi2.ppf(0.99, 32) == pytest.approx(53.5, abs=0.05)
    assert sqrt(1 + 54.5 / 400) == pytest.approx(1.066, abs=0.0005)
    assert 0.15**2 / 0.44**2 == pytest.approx(0.12, abs=0.005) and 0.44**2 == pytest.approx(0.1936)


def test_result_2_and_p3():
    assert sqrt(1 + 3 * pi / 8) == pytest.approx(1.476, abs=0.0005) and 2 / sqrt(1 + 3 * pi / 8) == pytest.approx(1.355, abs=0.0005)
    assert sig(2 / sqrt(1 + 3 * pi / 8)) == pytest.approx(0.795, abs=0.0005)
    assert quad(2, 3) == pytest.approx(0.794, abs=0.0006) and sig(2) == pytest.approx(0.881, abs=0.0005)
    assert 2 * sqrt(8 / (3 * pi)) == pytest.approx(1.843, abs=0.0005)
    assert sig(2 * sqrt(8 / (3 * pi))) == pytest.approx(0.863, abs=0.0005)
    far = sig(20 / sqrt(1 + 300 * pi / 8))
    assert 0.86 < far < 0.8633 and sig(20) == pytest.approx(1, abs=1e-6)
    f = np.linspace(-10, 10, 100_001)
    assert np.max(np.abs(sig(f) - Phi(sqrt(pi / 8) * f))) == pytest.approx(0.018, abs=0.0005)
    lam, m, v = 0.6, 1.3, 2.1
    g = np.linspace(-14, 16, 200_001)
    assert np.trapezoid(Phi(lam * g) * stats.norm.pdf(g, m, sqrt(v)), g) == pytest.approx(Phi(lam * m / sqrt(1 + lam**2 * v)), abs=1e-8)


def test_result_3_variance_decomposition():
    rng = np.random.default_rng(1)                       # X = (code, lost) on a grid, Y = code + 2 lost + noise with sd 0.3
    code, lost = rng.integers(0, 3, 400_000), rng.integers(0, 2, 400_000)
    y = code + 2 * lost + 0.3 * rng.standard_normal(400_000)
    within = np.mean([y[code == c].var() for c in range(3)])
    assert within == pytest.approx(0.09 + 4 * 0.25, abs=0.01)


def test_result_4_linear_encoder():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((6, 6)); C = A @ A.T
    val = np.sort(np.linalg.eigvalsh(C))[::-1]
    err = lambda U: np.trace(C) - np.trace(U.T @ C @ U)
    random = [err(np.linalg.qr(rng.standard_normal((6, 2)))[0]) for _ in range(2000)]
    vec = np.linalg.eigh(C)[1][:, ::-1][:, :2]
    assert err(vec) == pytest.approx(val[2:].sum()) and min(random) >= err(vec)


def test_p4_two_bands():
    k = 1200 / pi * 0.04
    assert 1200 / pi == pytest.approx(381.97, abs=0.005) and (k, 0.4 * k) == pytest.approx((15.28, 6.11), abs=0.005)
    C = np.array([[k**2 + 0.25, 0.4 * k**2 + 0.25], [0.4 * k**2 + 0.25, 0.16 * k**2 + 0.25]])
    assert C.ravel() == pytest.approx([233.69, 93.63, 93.63, 37.60], abs=0.005)
    assert np.trace(C) == pytest.approx(271.30, abs=0.005) and np.linalg.det(C) == pytest.approx(21.01, abs=0.005)
    assert np.linalg.det(C) == pytest.approx((0.5 * 0.6 * k) ** 2)
    val, vec = np.linalg.eigh(C)
    e = np.abs(vec[:, 1])
    assert val == pytest.approx([0.0775, 271.22], abs=0.005) and e == pytest.approx([0.928, 0.372], abs=0.0005)
    assert np.sqrt(val) == pytest.approx([0.278, 16.47], abs=0.005)
    assert val[1] / val.sum() == pytest.approx(0.9997, abs=0.00005)
    cov = 0.25 * e.sum()
    assert cov == pytest.approx(0.325, abs=0.0005) and cov**2 / (val[1] * 0.25) == pytest.approx(0.0016, abs=0.00005)
    r, F = 0.37, 1.9                                     # both bands determine F
    Lo, Li = 1200 * r / pi + F, 480 * r / pi + F
    assert (Li - 0.4 * Lo) / 0.6 == pytest.approx(F)
    assert 1.645 * 0.5 == pytest.approx(0.822, abs=0.001)
    assert Phi(3.645) - Phi(0.355) == pytest.approx(0.361, abs=0.0005)


def test_p5_regions():
    assert (0.947 - 1.239) / 0.763 == pytest.approx(-0.383, abs=0.0005) and (-0.947 - 1.239) / 0.763 == pytest.approx(-2.865, abs=0.0005)
    assert Phi(-0.383) - Phi(-2.865) == pytest.approx(0.349, abs=0.0005)
    first = lambda alpha: next(n for n in range(1, 100) if ceil((n + 1) * (1 - alpha) - 1e-9) <= n)
    assert (first(0.10), first(0.05)) == (9, 19)
    assert ceil(13 * 0.9) == 12 and ceil(13 * 0.95) == 13


def test_regions_as_units():
    """One tile from each of 12 regions calibrates a new region at 90 %; 12 x 50 tiles treated as independent do not guarantee it."""
    rng = np.random.default_rng(3)
    R = 20_000
    shift = rng.standard_normal((R, 13)) * 2
    scores = np.abs(shift + rng.standard_normal((R, 13)))
    assert np.mean(scores[:, 12] <= scores[:, :12].max(1)) == pytest.approx(12 / 13, abs=0.008)


def test_p6_encoder_hides_part_of_a_shift():
    assert sqrt(0.5**2 + 1.2**2) == pytest.approx(1.3)
    auc, auc_h = Phi(1.3 / sqrt(2)), Phi(0.5 / sqrt(2))
    d, d_h = 2 * Phi(0.65) - 1, 2 * Phi(0.25) - 1
    assert (auc, auc_h, d, d_h) == pytest.approx((0.821, 0.638, 0.484, 0.197), abs=0.0005)
    top = lambda t: 0.5 + t - t * t / 2
    assert (top(d), top(d_h)) == pytest.approx((0.867, 0.678), abs=0.0005)
    assert auc < top(d) and auc_h < top(d_h)
    assert 1.2 / sqrt(2) == pytest.approx(0.85, abs=0.005)


def test_cumulative():
    b = stats.beta(361, 40)
    assert ceil(401 * 0.9) == 361 and b.mean() == pytest.approx(0.900, abs=0.0005) and b.std() == pytest.approx(0.015, abs=0.0005)
    s = sqrt(0.09 / 1000)
    assert s == pytest.approx(0.0095, abs=0.00005) and sqrt(s**2 + b.var()) == pytest.approx(0.018, abs=0.0005)
    assert (b.mean() - 0.824) / sqrt(s**2 + b.var()) == pytest.approx(4.3, abs=0.05)
    assert 1200 * 0.4 / pi + 1.5 == pytest.approx(154.29, abs=0.005)
    assert 0.004 * 154.29 == pytest.approx(0.617, abs=0.0005) and 0.617 / 0.6 == pytest.approx(1.03, abs=0.005)
    assert (1.5 - 154.29) / 0.6 == pytest.approx(-254.6, abs=0.06) and 254.6 * 0.004 == pytest.approx(1.02, abs=0.005)
    assert 0.5 / 62.6155 == pytest.approx(0.01, abs=0.0025)                      # problem zero, question 4
    assert 0.004 * 15.28 == pytest.approx(0.061, abs=0.0005)


def test_ece_is_at_least_the_mean_gap():
    from uqcourse import evaluation as ev
    rng = np.random.default_rng(4)
    for _ in range(20):
        p = rng.uniform(0.5, 1, 500); y = (rng.random(500) < rng.uniform(0.3, 1)).astype(float)
        assert ev.ece(p, y, 10) >= abs(y.mean() - p.mean()) - 1e-12
