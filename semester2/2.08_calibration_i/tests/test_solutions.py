"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.8, recomputed.

The scene of notes section 8 (two bands, naive Bayes) is integrated on a grid in the evidence
e = z* - b, which is N(+d'^2/2, d'^2) for shaded and N(-d'^2/2, d'^2) for sunlit pixels. The same
integrals give the constants used as references in tests/test_lab.py.
"""
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
RHO, DELTA, VAR = 0.9, 1.2, 0.40
D2 = 2 * DELTA**2 / (VAR * (1 + RHO))                       # d'^2
E = np.linspace(-30.0, 30.0, 600_001)                       # grid in the evidence


def I(g):
    return float(integrate.trapezoid(g, E))


def scene(shaded):
    """Prior log-odds and the joint densities of (evidence, class 1) and (evidence, class 0)."""
    b = log(shaded / (1 - shaded))
    return b, shaded * stats.norm.pdf(E, D2 / 2, sqrt(D2)), (1 - shaded) * stats.norm.pdf(E, -D2 / 2, sqrt(D2))


@pytest.fixture(scope="module")
def nb():
    b, f1, f0 = scene(0.3)
    z = b + (1 + RHO) * E                                   # naive Bayes with exact parameters
    return dict(b=b, f1=f1, f0=f0, m=f1 + f0, z=z, p=special.expit(z), p_star=special.expit(b + E))


def pseudo_true_temperature(s):
    nll = lambda T: I(np.logaddexp(0, s["z"] / T) * s["m"] - s["z"] / T * s["f1"])
    return optimize.minimize_scalar(nll, bounds=(1.0, 3.0), method="bounded", options=dict(xatol=1e-10)).x


# ------------------------------------------------------------------ notes 2: decomposition

def test_brier_decomposition(nb):
    m, p, p_star = nb["m"], nb["p"], nb["p_star"]
    assert np.max(np.abs(p_star - nb["f1"] / m)[np.abs(E) < 15]) < 1e-12     # sigmoid(b + e) is the posterior
    brier = I((p - 1) ** 2 * nb["f1"] + p**2 * nb["f0"])
    ce2_sq, refinement = I((p - p_star) ** 2 * m), I(p_star * (1 - p_star) * m)
    assert brier == pytest.approx(ce2_sq + refinement, abs=1e-9)
    resolution = I((p_star - 0.3) ** 2 * m)
    assert refinement == pytest.approx(0.3 * 0.7 - resolution, abs=1e-9)
    assert (brier, refinement, sqrt(ce2_sq)) == pytest.approx((0.112, 0.103, 0.095), abs=0.0005)
    assert 0.103 + 0.095**2 == pytest.approx(0.112, abs=0.0005)


# ------------------------------------------------------------------ notes 3, P1, P2: the ECE

def test_folded_normal_bias():
    mean_abs = lambda a: 2 * stats.norm.pdf(a) + a * (1 - 2 * stats.norm.cdf(-a))      # tau = 1
    for a in (0.0, 0.7, 1.0, 2.0):
        brute = integrate.quad(lambda x: abs(x) * stats.norm.pdf(x, a, 1), -12, 12, points=[0])[0]
        assert mean_abs(a) == pytest.approx(brute, abs=1e-8)
        assert 2 * stats.norm.pdf(a) == pytest.approx(sqrt(2 / pi) * exp(-a * a / 2))
    assert sqrt(2 / pi) == pytest.approx(0.798, abs=0.0005) and stats.norm.cdf(1.645) == pytest.approx(0.95, abs=0.0001)
    assert [mean_abs(a) - a for a in (0, 1, 2)] == pytest.approx([0.798, 0.167, 0.017], abs=0.0005)
    assert [mean_abs(a) - a for a in (0, 1, 2)] == pytest.approx([0.80, 0.17, 0.017], abs=0.005)


def test_ece_of_a_calibrated_uniform_forecaster():
    assert integrate.quad(lambda p: sqrt(p * (1 - p)), 0, 1)[0] == pytest.approx(pi / 8)
    assert integrate.quad(lambda p: p * (1 - p), 0, 1)[0] == pytest.approx(1 / 6)
    assert sqrt(2 * 15 / (pi * 1000)) * pi / 8 == pytest.approx(sqrt(pi * 15 / (32 * 1000)))
    assert sqrt(pi * 15 / (32 * 1000)) == pytest.approx(0.038, abs=0.0005)
    n_needed = pi * 15 / (32 * 0.01**2)
    assert n_needed == pytest.approx(14_726, abs=1) and round(n_needed, -3) == 15_000
    assert 15 / (6 * 1000) == 0.0025 and sqrt(0.0025) == pytest.approx(0.05)
    # Monte Carlo: 15 fixed equal bins, 1000 cases, forecasts uniform and calibrated
    rng = np.random.default_rng(0)
    ece, square = [], []
    for _ in range(2000):
        p = rng.random(1000)
        y = rng.random(1000) < p
        idx = np.minimum((p * 15).astype(int), 14)
        count = np.bincount(idx, minlength=15)
        gap = np.bincount(idx, weights=y - p, minlength=15) / count
        ece.append(np.sum(count / 1000 * np.abs(gap)))
        square.append(np.sum(count / 1000 * gap**2))
    assert np.mean(ece) == pytest.approx(0.038, abs=0.001)
    assert np.mean(square) == pytest.approx(0.0025, abs=0.0001)


def test_why_prompt_of_section_3(nb):
    factor = sqrt(2 * 15 / (pi * 2000))
    assert factor == pytest.approx(0.069, abs=0.0005)
    assert factor * 0.29 == pytest.approx(0.020, abs=0.0005) and factor * pi / 8 == pytest.approx(0.027, abs=0.0005)
    assert 1 - 0.020 / 0.065 == pytest.approx(2 / 3, abs=0.03)           # the colleague's arithmetic


def test_p1_ece_by_hand():
    p = np.array([0.10, 0.30, 0.60, 0.90])
    f = np.array([0.13, 0.27, 0.66, 0.84])
    gap = f - p
    assert gap == pytest.approx([0.03, -0.03, 0.06, -0.06]) and np.mean(np.abs(gap)) == pytest.approx(0.045)
    assert (p.mean(), f.mean()) == pytest.approx((0.475, 0.475)) and abs(f.mean() - p.mean()) < 1e-12
    sd = np.sqrt(p * (1 - p) / 100)
    assert sd == pytest.approx([0.030, 0.046, 0.049, 0.030], abs=0.0005) and sd.sum() == pytest.approx(0.155, abs=0.0005)
    assert 0.798 * 0.25 * 0.155 == pytest.approx(0.031, abs=0.0005)
    assert gap**2 == pytest.approx([0.0009, 0.0009, 0.0036, 0.0036]) and np.mean(gap**2) == pytest.approx(0.00225)
    assert sd**2 == pytest.approx([0.0009, 0.0021, 0.0024, 0.0009]) and np.mean(sd**2) == pytest.approx(0.001575)
    assert np.mean(gap**2) - np.mean(sd**2) == pytest.approx(0.000675)
    assert (sqrt(0.000675), sqrt(0.00225)) == pytest.approx((0.026, 0.047), abs=0.0005)
    assert np.abs(gap) / sd == pytest.approx([1.0, 0.65, 1.2, 2.0], abs=0.03)
    assert 0.045 / 0.031 == pytest.approx(1.5, abs=0.06)
    alt = np.mean(f * (1 - f) / 100)                                      # variances from the observed frequencies
    assert alt == pytest.approx(0.00167, abs=0.000005) and sqrt(0.00225 - alt) == pytest.approx(0.024, abs=0.0005)


def test_plug_in_square_has_bias_sum_of_variances_over_n():
    rng = np.random.default_rng(1)
    levels, truth, n = np.array([0.2, 0.5, 0.8]), np.array([0.3, 0.5, 0.65]), 240      # 80 cases per bin, fixed
    k = np.repeat(np.arange(3), n // 3)
    plug = []
    for _ in range(20_000):
        y = rng.random(n) < truth[k]
        gap = np.bincount(k, weights=y - levels[k]) / (n // 3)
        plug.append(np.mean(gap**2))
    target, bias = np.mean((truth - levels) ** 2), np.sum(truth * (1 - truth)) / n
    assert np.mean(plug) - target == pytest.approx(bias, rel=0.03)


# ------------------------------------------------------------------ notes 4, P3: temperature scaling

def test_temperature_derivatives_and_convexity():
    rng = np.random.default_rng(2)
    Z = rng.normal(0, 2, (200, 4))
    y = np.array([rng.choice(4, p=row) for row in special.softmax(Z / 2, axis=1)])
    z_true = Z[np.arange(200), y]
    L = lambda b: np.mean(special.logsumexp(b * Z, axis=1) - b * z_true)

    def derivs(b):
        P = special.softmax(b * Z, axis=1)
        mean = np.sum(P * Z, axis=1)
        return np.mean(mean - z_true), np.mean(np.sum(P * Z**2, axis=1) - mean**2)

    for b in (0.2, 0.5, 1.0, 2.0):
        g, h = derivs(b)
        assert g == pytest.approx((L(b + 1e-5) - L(b - 1e-5)) / 2e-5, abs=1e-7)
        assert h == pytest.approx((L(b + 1e-4) - 2 * L(b) + L(b - 1e-4)) / 1e-8, rel=1e-4) and h > 0
    assert derivs(0.0)[0] < 0                                            # the true class has the larger logit on average
    assert np.mean(Z.max(axis=1) - z_true) > 0                            # some case is misclassified: L'(infinity) > 0
    beta = optimize.brentq(lambda b: derivs(b)[0], 1e-3, 50)
    P = special.softmax(beta * Z, axis=1)
    assert np.mean(np.sum(P * Z, axis=1)) == pytest.approx(np.mean(z_true))      # the moment equation
    assert beta == pytest.approx(optimize.minimize_scalar(L, bounds=(1e-3, 50), method="bounded", options=dict(xatol=1e-10)).x, rel=1e-5)
    assert np.array_equal(P.argmax(axis=1), Z.argmax(axis=1))                    # P3 (e)


def test_temperature_binary_form_and_p3():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 3, 500)
    y = (rng.random(500) < special.expit(z / 1.6)).astype(float)
    beta = optimize.brentq(lambda b: np.sum(z * (y - special.expit(b * z))), 1e-3, 20)
    two_column = optimize.minimize_scalar(lambda b: np.mean(special.logsumexp(b * np.column_stack([0 * z, z]), axis=1) - b * z * y),
                                          bounds=(1e-3, 20), method="bounded", options=dict(xatol=1e-12)).x
    assert beta == pytest.approx(two_column, rel=1e-6)
    # P3 (c): log-odds of +2 or -2, right 75 % of the time for both signs
    z = np.repeat([2.0, 2.0, -2.0, -2.0], [75, 25, 75, 25])
    y = np.repeat([1.0, 0.0, 0.0, 1.0], [75, 25, 75, 25])
    beta = optimize.brentq(lambda b: np.sum(z * (y - special.expit(b * z))), 1e-3, 20)
    assert 1 / beta == pytest.approx(2 / log(3)) and 2 / log(3) == pytest.approx(1.82, abs=0.005)
    assert special.expit(2.0) == pytest.approx(0.88, abs=0.005) and special.expit(2 * beta) == pytest.approx(0.75)
    # P3 (d): all correct, the derivative is negative at every beta; half correct, the root is beta = 0
    y_all = (z > 0).astype(float)
    assert all(np.mean(z * (special.expit(b * z) - y_all)) < 0 for b in (0.1, 1, 5, 15))
    y_half = np.tile([1.0, 0.0], 100)
    assert np.mean(z * (special.expit(0.0 * z) - y_half)) == pytest.approx(0, abs=1e-12)
    assert np.mean(z * (special.expit(0.1 * z) - y_half)) > 0


def test_sigma_scale_is_the_likelihood_equation():
    rng = np.random.default_rng(4)
    zs = 1.39 * rng.standard_normal(3000)
    score = lambda s: np.mean(np.log(s) + zs**2 / (2 * s**2))
    s_hat = optimize.minimize_scalar(score, bounds=(0.3, 5), method="bounded", options=dict(xatol=1e-10)).x
    assert s_hat == pytest.approx(sqrt(np.mean(zs**2)), rel=1e-6)


# ------------------------------------------------------------------ notes 8, P4: two bands and naive Bayes

def test_naive_bayes_counts_the_evidence_twice():
    rng = np.random.default_rng(5)
    b = log(0.3 / 0.7)
    for K, factor in ((2, 1.9), (4, 3.7)):
        cov = VAR * ((1 - RHO) * np.eye(K) + RHO * np.ones((K, K)))
        m0 = rng.normal(4, 1, K)
        m1 = m0 - DELTA
        x = rng.normal(4, 1, (50, K))
        z_star = b + stats.multivariate_normal.logpdf(x, m1, cov) - stats.multivariate_normal.logpdf(x, m0, cov)
        z = b + np.sum(stats.norm.logpdf(x, m1, sqrt(VAR)) - stats.norm.logpdf(x, m0, sqrt(VAR)), axis=1)
        assert z - b == pytest.approx(factor * (z_star - b))
        assert np.linalg.eigvalsh(cov).max() == pytest.approx(VAR * (1 + (K - 1) * RHO))
        assert factor == pytest.approx(1 + (K - 1) * RHO)
    assert 0.6**2 + 0.2**2 == pytest.approx(VAR) and 0.6**2 / VAR == pytest.approx(RHO)      # the lab's scene
    assert exp(-1.2) == pytest.approx(0.30, abs=0.005)


def test_true_map_of_the_worked_example(nb):
    b = nb["b"]
    slope, intercept = 1 / (1 + RHO), b * RHO / (1 + RHO)
    assert (b, slope, intercept) == pytest.approx((-0.847, 0.526, -0.401), abs=0.0005)
    z95, z02 = special.logit(0.95), special.logit(0.02)
    assert (z95, z02) == pytest.approx((2.944, -3.892), abs=0.0005)
    assert (slope * z95 + intercept, slope * z02 + intercept) == pytest.approx((1.148, -2.450), abs=0.0005)
    assert special.expit(slope * z95 + intercept) == pytest.approx(0.76, abs=0.005)
    assert special.expit(slope * z02 + intercept) == pytest.approx(0.08, abs=0.005)
    assert slope * b + intercept == pytest.approx(b) and special.expit(b) == pytest.approx(0.30)     # right at the base rate only
    assert special.expit(intercept) == pytest.approx(0.40, abs=0.005)                                 # the truth at z = 0
    assert D2 == pytest.approx(3.79, abs=0.005) and sqrt(D2) == pytest.approx(1.947, abs=0.0005)


def test_size_of_the_miscalibration(nb):
    m, p, p_star, z, b = nb["m"], nb["p"], nb["p_star"], nb["z"], nb["b"]
    ce1, ce2 = I(np.abs(p_star - p) * m), sqrt(I((p_star - p) ** 2 * m))
    assert (ce1, ce2) == pytest.approx((0.0692, 0.0947), abs=0.00005)         # CE1, CE2 of tests/test_lab.py
    assert (ce1, ce2) == pytest.approx((0.069, 0.095), abs=0.0005)
    assert (I(p * m), I(p_star * m)) == pytest.approx((0.322, 0.300), abs=0.0005)
    assert I(p * m) - 0.3 == pytest.approx(0.0223, abs=0.0002)                # the one-bin ECE of test_lab.py
    accuracy = I(nb["f1"] * (z > 0) + nb["f0"] * (z <= 0))
    bayes = I(nb["f1"] * (b + E > 0) + nb["f0"] * (b + E <= 0))
    assert (accuracy, bayes) == pytest.approx((0.851, 0.856), abs=0.0005) and bayes == pytest.approx(0.8558, abs=0.0001)


def test_temperature_on_the_worked_example(nb):
    m, p_star, z, b = nb["m"], nb["p_star"], nb["z"], nb["b"]
    T = pseudo_true_temperature(nb)
    assert T == pytest.approx(1.82, abs=0.005) and T == pytest.approx(1.818, abs=0.0005)
    q = special.expit(z / T)
    assert I(z * (nb["f1"] - q * m)) == pytest.approx(0, abs=1e-6)            # the likelihood equation in the population
    assert abs(I(nb["f1"] - q * m)) > 0.03                                    # and not the equation of an intercept
    assert I(np.abs(p_star - q) * m) == pytest.approx(0.041, abs=0.0005)
    assert sqrt(I((p_star - q) ** 2 * m)) == pytest.approx(0.054, abs=0.0005)  # the floor quoted in test_lab.py
    assert I(q * m) == pytest.approx(0.341, abs=0.0005) and I(q * m) > I(nb["p"] * m) > 0.3
    assert special.expit(b / 1.82) == pytest.approx(0.39, abs=0.005) and b / 1.82 == pytest.approx(-0.466, abs=0.0005)
    # a scene that is half shaded: the family contains the truth and T = 1 + rho calibrates exactly
    bh, g1, g0 = scene(0.5)
    half = dict(z=(1 + RHO) * E, f1=g1, m=g1 + g0)
    assert bh == 0 and pseudo_true_temperature(half) == pytest.approx(1 + RHO, abs=1e-5)
    assert I(np.abs(special.expit(E) - special.expit(half["z"] / 1.9)) * half["m"]) < 1e-12
    assert I(np.abs(special.expit(E) - special.expit(half["z"])) * half["m"]) == pytest.approx(0.0733, abs=0.0001)
    # Platt scaling contains the true map for any base rate
    assert np.max(np.abs(special.expit(z / (1 + RHO) + b * RHO / (1 + RHO)) - p_star)) < 1e-12


def test_measuring_it(nb):
    m, p_star = nb["m"], nb["p_star"]
    cdf = integrate.cumulative_trapezoid(m, E, initial=0)
    edges = np.interp(np.linspace(0, 1, 16), cdf, E)                          # 15 bins of equal mass
    sigma_b = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (E >= lo) & (E <= hi)
        sigma_b.append(sqrt(integrate.trapezoid((p_star * (1 - p_star) * m)[k], E[k]) / integrate.trapezoid(m[k], E[k])))
    sigma_bar = float(np.mean(sigma_b))
    assert sigma_bar == pytest.approx(0.2865, abs=0.0005) and sigma_bar == pytest.approx(0.29, abs=0.005) and max(sigma_b) <= 0.5
    expected = sqrt(30 / (1000 * pi)) * 0.29
    assert expected == pytest.approx(0.028, abs=0.0005)
    assert expected / 0.069 == pytest.approx(2 / 5, abs=0.02) and expected / 0.041 == pytest.approx(2 / 3, abs=0.03)
    assert sqrt(30 / (2000 * pi)) * sigma_bar == pytest.approx(0.02, abs=0.0005)          # misconception 1


# ------------------------------------------------------------------ notes 5, P5: isotonic regression

def _pav(y):
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (a, na), (c, nc) = blocks[-2], blocks[-1]
            blocks[-2:] = [[(a * na + c * nc) / (na + nc), na + nc]]
    return np.concatenate([[v] * k for v, k in blocks]), [k for _, k in blocks]


def test_p5_pool_adjacent_violators():
    y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1.0])
    fit, sizes = _pav(y)
    assert fit == pytest.approx([0, 1 / 3, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3, 1, 1])
    assert sizes == [1, 3, 3, 1, 1]                                            # the two last blocks are equal and stay apart
    for v in np.unique(fit):
        assert y[fit == v].mean() == pytest.approx(v)                          # calibrated on its own data
    cons = [dict(type="ineq", fun=lambda g, i=i: g[i + 1] - g[i]) for i in range(8)]
    ref = optimize.minimize(lambda g: np.sum((g - y) ** 2), np.linspace(0.1, 0.9, 9), constraints=cons).x
    assert fit == pytest.approx(ref, abs=1e-4)
    from sklearn.isotonic import isotonic_regression
    assert fit == pytest.approx(isotonic_regression(y))
    assert ((2 + 1) / (2 + 2), (0 + 1) / (1 + 2)) == pytest.approx((3 / 4, 1 / 3))      # Beta(1, 1) on the end blocks
    # the pooling step, with weights (notes, section 5)
    y1, y2, w1, w2 = 0.9, 0.2, 3.0, 1.0
    res = optimize.minimize(lambda g: w1 * (y1 - g[0]) ** 2 + w2 * (y2 - g[1]) ** 2, [0.0, 1.0],
                            constraints=[dict(type="ineq", fun=lambda g: g[1] - g[0])])
    assert res.x == pytest.approx([(w1 * y1 + w2 * y2) / (w1 + w2)] * 2, abs=1e-5)


# ------------------------------------------------------------------ notes 6 and 7, P6: regression

def test_p6_coverages():
    cover = lambda ratio: 2 * stats.norm.cdf(1.645 * ratio) - 1
    assert 1.645 / 1.39 == pytest.approx(1.18, abs=0.005)
    assert cover(1 / 1.39) == pytest.approx(0.76, abs=0.005)
    assert (cover(1.26), cover(0.88)) == pytest.approx((0.96, 0.85), abs=0.005)


def test_ranks_and_ensemble_mean():
    outside = lambda s: 2 * integrate.quad(lambda y: stats.norm.pdf(y) * stats.norm.sf(s * y) ** 19, -10, 10)[0]
    assert outside(1.0) == pytest.approx(2 / 20) and outside(1.39) == pytest.approx(0.21, abs=0.005)
    assert (sqrt(20 / 19), sqrt(6 / 5)) == pytest.approx((1.026, 1.10), abs=0.005)
    rng = np.random.default_rng(6)
    M, n = 5, 400_000
    x, y = 0.7 * rng.standard_normal((n, M)), 0.7 * rng.standard_normal(n)
    assert np.mean((y - x.mean(axis=1)) ** 2) == pytest.approx(0.49 * (1 + 1 / M), rel=0.01)
    ranks = np.bincount(np.sum(x < y[:, None], axis=1), minlength=M + 1) / n
    assert ranks == pytest.approx(np.full(M + 1, 1 / (M + 1)), abs=0.003)
    assert ranks[0] + ranks[-1] == pytest.approx(2 / (M + 1), abs=0.004)


def test_numbers_taken_from_the_lab():
    """Notes section 7 and P6 quote the executed lab: scale factor, spread over RMSE by tenth, ensemble."""
    res = load_results(WEEK)
    rec = res["a6"]["recalibrated"]
    assert rec["s"] == pytest.approx(1.39, abs=0.02)
    assert rec["ratio_by_tenth"][0] == pytest.approx(1.26, abs=0.02) and rec["ratio_by_tenth"][-1] == pytest.approx(0.88, abs=0.02)
    assert rec["scaled"]["ci"][0] <= 0.90 <= rec["scaled"]["ci"][1]
    assert res["a7"]["with_noise"]["outside"] == pytest.approx(0.21, abs=0.02)


def test_the_regressor_of_the_lab():
    k_shot = (0.30**2 - 0.10**2) / 154.29
    u = lambda L: sqrt(0.10**2 + k_shot * L)
    assert u(154.29) == pytest.approx(0.30) and (u(30), u(250)) == pytest.approx((0.16, 0.37), abs=0.005)
    assert 0.40 * 1200 / pi + 1.5 == pytest.approx(154.29, abs=0.005)                       # median sunlit pixel = default scene
    assert 0.003 * 103.61 == pytest.approx(0.31, abs=0.005)


# ------------------------------------------------------------------ cumulative

def test_c1_base_rate_forecaster(nb):
    m, p_star = nb["m"], nb["p_star"]
    entropy = -0.3 * log(0.3) - 0.7 * log(0.7)
    assert 0.3 * 0.7 == pytest.approx(0.21) and entropy == pytest.approx(0.611, abs=0.0005)
    log_truth = I(-(np.log(p_star) * nb["f1"] + np.log1p(-p_star) * nb["f0"]))
    brier_truth = I(p_star * (1 - p_star) * m)
    assert (brier_truth, log_truth) == pytest.approx((0.103, 0.330), abs=0.0005) and brier_truth == pytest.approx(0.1030, abs=0.0001)
    assert entropy - log_truth == pytest.approx(0.281, abs=0.0005) and 0.611 - 0.330 == pytest.approx(0.281)
    assert 0.21 - brier_truth == pytest.approx(0.107, abs=0.0005)
    assert I((p_star - 0.3) ** 2 * m) == pytest.approx(0.21 - brier_truth, abs=1e-9)           # the resolution
    # mutual information between the evidence and the class, directly
    f1, f0 = nb["f1"], nb["f0"]
    mi = I(special.xlogy(f1, f1 / (0.3 * m)) + special.xlogy(f0, f0 / (0.7 * m)))
    assert mi == pytest.approx(entropy - log_truth, abs=1e-6)


def test_c2_fifteen_intervals():
    none, one = 0.95**15, 15 * 0.05 * 0.95**14
    assert 1 - none == pytest.approx(0.54, abs=0.005) and 1 - none - one == pytest.approx(0.17, abs=0.005)
    assert stats.binom.sf(1, 15, 0.05) == pytest.approx(1 - none - one)
    assert 1 / (1 - none - one) == pytest.approx(6, abs=0.2)
    assert 100 * (1 - 0.05 / 15) == pytest.approx(99.67, abs=0.005)


def test_c3_differential_gain():
    half_sum = (104.36 + 102.86) / 2
    assert half_sum == pytest.approx(103.61)
    dF = half_sum * 0.003
    assert dF == pytest.approx(0.311, abs=0.0005)
    assert sqrt(0.30**2 + dF**2) == pytest.approx(0.432, abs=0.0005) and sqrt(0.30**2 + dF**2) / 0.30 == pytest.approx(1.44, abs=0.005)
    x = 0.30 * sqrt(1.05**2 - 1)
    assert x == pytest.approx(0.096, abs=0.0005) and 100 * x / half_sum == pytest.approx(0.093, abs=0.0005)
    assert 0.1 * 1.5 / half_sum * 100 == pytest.approx(0.145, abs=0.0005)                      # the requirement of Week 1.6
    assert sqrt(1 + (0.00145 * half_sum / 0.30) ** 2) == pytest.approx(1.12, abs=0.005)
    # the factor across the lab's scene
    c_field, k_shot = 0.003 * half_sum / 154.29, (0.30**2 - 0.10**2) / 154.29
    factor = lambda L: sqrt(1 + (c_field * L) ** 2 / (0.10**2 + k_shot * L))
    shaded = 0.30 * 0.40 * 1200 / pi + 1.5 * sqrt(0.30)                                        # median shaded pixel of the lab
    assert shaded == pytest.approx(47, abs=0.5)
    assert (factor(shaded), factor(154.29), factor(250)) == pytest.approx((1.12, 1.44, 1.68), abs=0.005)
