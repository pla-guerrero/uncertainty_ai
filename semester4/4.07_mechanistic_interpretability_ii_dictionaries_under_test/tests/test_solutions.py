"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.7, recomputed."""
from math import comb, exp, log, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

N = stats.norm
E_IN, E_OUT, D_BAND = 480.0, 1200.0, 0.40


def moments(a, lam, sigma):
    h = (a - lam) / sigma
    r = N.pdf(h) / N.cdf(h)
    return sigma * (h + r), sigma * sqrt(1 - r * (h + r))


def test_soft_threshold_is_the_minimiser():
    z = np.linspace(-6, 6, 1_200_001)
    for a in (-2.3, -0.4, 0.1, 0.7, 3.0):
        want = np.sign(a) * max(abs(a) - 0.7, 0)
        assert z[np.argmin(0.5 * (a - z) ** 2 + 0.7 * np.abs(z))] == pytest.approx(want, abs=2e-5)


def test_shrinkage_formula_and_examples():
    for rho, loss in ((0.6, 0.625), (-0.6, 2.5)):
        G = np.array([[1, rho], [rho, 1]])
        assert np.linalg.solve(G, np.ones(2)) == pytest.approx([loss, loss])
        assert 0.2 * loss == pytest.approx(0.125 if rho > 0 else 0.5)
        D = np.linalg.cholesky(G).T
        x = D @ np.array([3.0, 2.0])
        z = np.zeros(2)
        for _ in range(3000):
            z = np.maximum(z - 0.5 * D.T @ (D @ z - x) - 0.5 * 0.2, 0)
        assert z == pytest.approx(np.array([3.0, 2.0]) - 0.2 * loss, abs=1e-8)


def test_scalar_posterior():
    mean, sd = moments(1.0, 1.0, 1.0)
    assert (mean, sd) == pytest.approx((0.80, 0.60), abs=0.005)
    grid = np.linspace(0, 20, 200_001)
    w = np.exp(-0.5 * (1 - grid) ** 2 - grid)
    assert (grid * w).sum() / w.sum() == pytest.approx(mean, abs=1e-4)
    assert N.cdf(1) - exp(-0.5) * 0.5 == pytest.approx(0.54, abs=0.005)
    a = np.linspace(-8, 40, 400_001)
    pa, h = np.exp(0.5 - a) * N.cdf(a - 1), a - 1
    r = np.exp(N.logpdf(h) - N.logcdf(h))
    var = 1 - r * (h + r)
    assert sqrt(integrate.trapezoid(pa * var, a)) == pytest.approx(0.64, abs=0.005)
    assert sqrt(integrate.trapezoid(pa * (var + (h + r - np.maximum(h, 0)) ** 2), a)) == pytest.approx(0.82, abs=0.005)
    assert 0.05 * (log(0.05) ** 2 - 2 * log(0.05) + 2) / 2 == pytest.approx(0.42, abs=0.005)


def test_scale_degeneracy_and_weight_decay():
    lam, A, om = 0.3, 2.0, 0.7
    c = np.linspace(0.05, 10, 2_000_001)
    f = lam * A / c + 0.5 * om * c**2
    assert c[f.argmin()] == pytest.approx((lam * A / om) ** (1 / 3), abs=1e-4)
    assert f.min() == pytest.approx(1.5 * om ** (1 / 3) * (lam * A) ** (2 / 3), rel=1e-8)
    assert 2 ** (2 / 3) == pytest.approx(1.59, abs=0.005)


def test_covariance_of_the_model():
    rng = np.random.default_rng(0)
    D, b = rng.standard_normal((3, 5)), 0.7
    X = rng.laplace(scale=b, size=(400_000, 5)) @ D.T + 0.5 * rng.standard_normal((400_000, 3))
    want = 2 * b**2 * D @ D.T + 0.25 * np.eye(3)
    assert np.abs(np.cov(X.T) - want).max() < 0.02 * np.abs(want).max()


def welch(n, m):
    return sqrt((m - n) / (n * (m - 1)))


def test_identifiability_numbers():
    assert welch(100, 3200) == pytest.approx(0.098, abs=0.0005)
    assert int(0.5 * (1 + 1 / welch(100, 3200))) == 5
    assert welch(64, 512) == pytest.approx(0.117, abs=0.0005)
    assert 0.5 * (1 + 1 / welch(64, 512)) == pytest.approx(4.77, abs=0.005)
    assert 4 * comb(64, 3) == 166_656
    assert sqrt(2) == pytest.approx(1.41, abs=0.005) and sqrt(2) - 1 == pytest.approx(0.414, abs=0.0005)


def F(t, n):
    return 0.5 + 0.5 * stats.beta.cdf(t, 0.5, (n - 1) / 2)


def test_random_dictionary():
    ev = lambda n, m: integrate.quad(lambda t: 1 - F(t, n) ** m, 0, 1, limit=300)[0]
    cos = lambda n, m: integrate.quad(lambda c: 1 - F(c * c, n) ** m, 0, 1, limit=300)[0]
    assert ev(32, 64) == pytest.approx(0.168, abs=0.0005) and ev(32, 256) == pytest.approx(0.232, abs=0.0005)
    assert 1 / 32 == pytest.approx(0.031, abs=0.0005)
    assert cos(32, 64) == pytest.approx(0.40, abs=0.005) and cos(32, 256) == pytest.approx(0.48, abs=0.005)
    assert 1 - F(0.81, 32) ** 256 < 1e-8
    rng = np.random.default_rng(1)
    c = rng.standard_normal((3000, 64, 32))
    c = c[..., 0] / np.linalg.norm(c, axis=-1)
    assert (np.maximum(c, 0).max(1) ** 2).mean() == pytest.approx(0.168, abs=0.006)


def test_p1():
    assert 0.6**2 / 0.9 == pytest.approx(0.4)
    assert moments(0.3, 0.4, 0.6) == pytest.approx((0.44, 0.34), abs=0.005)


def test_p5_budget():
    k, P = np.arange(65), stats.binom(64, 3 / 64)
    over, under = (np.maximum(k - 3, 0) * P.pmf(k)).sum(), (np.maximum(3 - k, 0) * P.pmf(k)).sum()
    assert P.sf(3) == pytest.approx(0.353, abs=0.0005)
    assert over == pytest.approx(0.656, abs=0.0005) and under == pytest.approx(over)
    assert over / 3 == pytest.approx(0.219, abs=0.0005) and under / 61 == pytest.approx(0.011, abs=0.0005)
    assert 0.5 * (1 + 1 - over / 3 - under / 61) == pytest.approx(0.885, abs=0.0005)


def test_c2_best_of_many():
    big = integrate.quad(lambda t: 1 - (2 * N.cdf(t) - 1) ** 128, 0, 12)[0]
    assert big == pytest.approx(2.83, abs=0.005)
    assert sqrt(101 / 30_000) == pytest.approx(0.058, abs=0.0005)
    assert 0.5 + big * sqrt(101 / 30_000) == pytest.approx(0.66, abs=0.005)


def test_fld_one_atom():
    g = np.array([E_IN, E_OUT]) / np.pi
    assert g == pytest.approx([152.8, 382.0], abs=0.05)
    w, V = np.linalg.eigh(0.05**2 * np.outer(g, g) + 0.25 * np.ones((2, 2)))
    assert w == pytest.approx([0.078, 423.5], abs=0.05)
    assert w[1] / w.sum() == pytest.approx(0.9998, abs=0.00005)
    beta = np.array([1, -D_BAND]) / (1 - D_BAND)
    assert beta @ np.ones(2) == pytest.approx(1)
    assert beta @ np.outer(V[:, 1], V[:, 1]) @ np.ones(2) == pytest.approx(0.0010, abs=0.00005)
