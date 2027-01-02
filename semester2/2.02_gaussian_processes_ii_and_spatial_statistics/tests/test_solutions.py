"""Every number quoted in notes.md and solutions/problems_solutions.md of Week 2.2, recomputed.

Analytic numbers are recomputed from the formulas. The few figures that the notes quote from the lab's
random fields (inducing-point gaps, the spread of variogram fits, the own-data part) are read from results.json.
"""
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SN, SS, A_RANGE, SC = 0.30, 0.15, 6.0, 0.03
F, A_RAD, B_RAD = 1.5, 104.36, 102.86
U_PIXEL = sqrt(SN**2 + SS**2 + SC**2)
PHI = exp(-1 / 6)


def rho_bar(n, a=A_RANGE):
    """Mean of exp(-h/a) over all ordered pairs of pixels of an n x n plot, by counting lags."""
    d = np.arange(-(n - 1), n)
    count = n - np.abs(d)
    return float((count[:, None] * count[None, :] * np.exp(-np.hypot(d[:, None], d[None, :]) / a)).sum() / n**4)


def plot_cov(n, common=True):
    yy, xx = np.mgrid[0:n, 0:n]
    X = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    h = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return X, h, SN**2 * np.eye(n * n) + SS**2 * np.exp(-h / A_RANGE) + (SC**2 if common else 0.0)


def u_mean(n):
    return sqrt(SN**2 / n**2 + SS**2 * rho_bar(n) + SC**2)


def test_error_model_and_its_origin():
    assert 0.733 / sqrt(6) == pytest.approx(0.30, abs=0.005)
    assert 0.001 * sqrt(A_RAD**2 + B_RAD**2) == pytest.approx(0.147, abs=0.0006)
    assert 0.02 * F == pytest.approx(SC)
    assert U_PIXEL**2 == pytest.approx(0.1134) and U_PIXEL == pytest.approx(0.3367, abs=0.00005)
    assert SC / F == pytest.approx(0.02)


def test_result_1_double_sum_against_the_three_terms():
    for n in (5, 10):
        _, h, C = plot_cov(n)
        assert C.mean() == pytest.approx(SN**2 / n**2 + SS**2 * rho_bar(n) + SC**2, rel=1e-12)
        assert np.exp(-h / A_RANGE).mean() == pytest.approx(rho_bar(n), rel=1e-12)
    # arbitrary weights: w' C w, and the plain mean as the special case
    rng = np.random.default_rng(0)
    L = rng.standard_normal((6, 6))
    C = L @ L.T
    e = rng.multivariate_normal(np.zeros(6), C, 400_000)
    assert e.mean(axis=1).var() == pytest.approx(C.sum() / 36, rel=0.01)


def test_correlation_area_and_limits():
    assert 2 * pi * A_RANGE**2 == pytest.approx(226, abs=0.5)
    assert 2500 / (2 * pi * A_RANGE**2) == pytest.approx(11, abs=0.1)
    assert 1 / rho_bar(50) == pytest.approx(15, abs=0.5)
    # the discrete sum over all lag vectors is close to the integral, and rho_bar approaches A_c / N from below
    d = np.arange(-200, 201)
    a_c = np.exp(-np.hypot(d[:, None], d[None, :]) / A_RANGE).sum()
    assert a_c == pytest.approx(2 * pi * A_RANGE**2, rel=0.01)
    assert rho_bar(200) < a_c / 200**2 and rho_bar(200) == pytest.approx(a_c / 200**2, rel=0.08)
    assert 1 - exp(-3) == pytest.approx(0.95, abs=0.001)


def test_effective_sample_size():
    r = SC**2 / U_PIXEL**2
    assert r == pytest.approx(0.0079, abs=0.00005) and 100 * r == pytest.approx(0.79, abs=0.005)
    assert 1 / r == pytest.approx(126, abs=0.5)
    n_eff = lambda N: N / (1 + (N - 1) * r)
    assert n_eff(400) == pytest.approx(96, abs=0.5) and n_eff(2500) == pytest.approx(120, abs=0.5)
    assert sqrt(r) * U_PIXEL == pytest.approx(SC)
    assert 1 / 0.01 == 100
    # equicorrelated matrix: formula against the double sum, and the lower bound on r
    N, rr, s2 = 12, 0.3, 2.0
    C = s2 * (rr * np.ones((N, N)) + (1 - rr) * np.eye(N))
    assert C.mean() == pytest.approx(s2 / N * (1 + (N - 1) * rr))
    assert np.linalg.eigvalsh(s2 * ((-1 / (N - 1)) * np.ones((N, N)) + (1 + 1 / (N - 1)) * np.eye(N))).min() == pytest.approx(0, abs=1e-12)


def test_worked_example_and_p1():
    rb10, rb20, rb50 = rho_bar(10), rho_bar(20), rho_bar(50)
    assert (rb10, rb20, rb50) == pytest.approx((0.4573, 0.2411, 0.0654), abs=0.00005)
    # P1
    terms = np.array([SN**2 / 100, SS**2 * 0.4573, SC**2])
    assert terms == pytest.approx([0.00090, 0.01029, 0.00090], abs=0.000005)
    assert terms.sum() == pytest.approx(0.01209, abs=0.000005) and sqrt(terms.sum()) == pytest.approx(0.1100, abs=0.00005)
    assert U_PIXEL / 10 == pytest.approx(0.0337, abs=0.00005) and sqrt(terms.sum()) / (U_PIXEL / 10) == pytest.approx(3.27, abs=0.005)
    assert 1 / 0.4573 == pytest.approx(2.19, abs=0.005) and U_PIXEL**2 / terms.sum() == pytest.approx(9.4, abs=0.05)
    t50 = np.array([SN**2 / 2500, SS**2 * 0.0654, SC**2])
    assert t50 == pytest.approx([0.000036, 0.001471, 0.0009], abs=0.000001)
    assert t50.sum() == pytest.approx(0.002407, abs=0.000001) and sqrt(t50.sum()) == pytest.approx(0.0491, abs=0.00005)
    assert t50[2] / t50.sum() == pytest.approx(0.37, abs=0.005)
    # worked example, 20 x 20
    assert (SN / 20, SS * sqrt(rb20)) == pytest.approx((0.0150, 0.0737), abs=0.00005)
    assert (SN**2 / 400, SS**2 * rb20) == pytest.approx((0.000225, 0.005425), abs=0.0000005)
    assert u_mean(20) == pytest.approx(0.0809, abs=0.00005) and u_mean(20) / F == pytest.approx(0.054, abs=0.0005)
    assert U_PIXEL / 20 == pytest.approx(0.0168, abs=0.00005)
    assert u_mean(20) / (U_PIXEL / 20) == pytest.approx(4.8, abs=0.05)
    assert 2 * stats.norm.cdf(1.96 * (U_PIXEL / 20) / u_mean(20)) - 1 == pytest.approx(0.32, abs=0.005)
    assert 1 / rb20 == pytest.approx(4.1, abs=0.05) and (U_PIXEL / u_mean(20)) ** 2 == pytest.approx(17, abs=0.5)
    assert (SN / 50, SS * sqrt(rb50), u_mean(50)) == pytest.approx((0.0060, 0.0384, 0.0491), abs=0.00005)
    cross = next(n for n in range(2, 300) if SS**2 * rho_bar(n) < SC**2)
    assert cross == 67 and SN / 67 < SC
    assert sqrt(2) * sqrt(0.0150**2 + 0.0737**2) == pytest.approx(0.106, abs=0.0005)


def test_p3_transect():
    def bracket(phi, N):
        return (1 + phi) / (1 - phi) - 2 * phi * (1 - phi**N) / (N * (1 - phi) ** 2)
    for phi, N in ((PHI, 100), (0.3, 7), (0.95, 40)):
        C = phi ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
        assert C.sum() / N == pytest.approx(bracket(phi, N), rel=1e-12)
    assert PHI == pytest.approx(0.8465, abs=0.00005)
    assert (1 + PHI) / (1 - PHI) == pytest.approx(12.03, abs=0.005)
    assert 2 * 0.8465 / (100 * 0.02357) == pytest.approx(0.72, abs=0.005) and (1 - PHI) ** 2 == pytest.approx(0.02357, abs=0.00001)
    assert bracket(PHI, 100) == pytest.approx(11.31, abs=0.005) and 100 / bracket(PHI, 100) == pytest.approx(8.8, abs=0.05)
    assert 100 / bracket(PHI, 100) == pytest.approx(8.84, abs=0.005)
    assert 100 * (1 - PHI) / (1 + PHI) == pytest.approx(8.3, abs=0.05) and 100 * 0.1535 / 1.8465 == pytest.approx(8.3, abs=0.05)
    phi2 = PHI**2
    assert phi2 == pytest.approx(0.7165, abs=0.00005)
    assert (1 + phi2) / (1 - phi2) == pytest.approx(6.055, abs=0.001)
    assert 2 * phi2 * (1 - phi2**50) / (50 * (1 - phi2) ** 2) == pytest.approx(0.357, abs=0.001)
    assert bracket(phi2, 50) == pytest.approx(5.70, abs=0.005) and 50 / bracket(phi2, 50) == pytest.approx(8.77, abs=0.005)
    assert 1 - (50 / bracket(phi2, 50)) / (100 / bracket(PHI, 100)) < 0.01
    assert 100 / 6 == pytest.approx(17, abs=0.5)


def test_p4_variogram():
    gamma = lambda h: SN**2 + SS**2 * (1 - exp(-h / A_RANGE))
    assert (gamma(1), gamma(6)) == pytest.approx((0.0935, 0.1042), abs=0.00005)
    assert SN**2 + SS**2 == pytest.approx(0.1125) and U_PIXEL**2 - (SN**2 + SS**2) == pytest.approx(0.0009)
    # gamma = C(0) - C(h), and a common term cancels: simulate a small field
    rng = np.random.default_rng(1)
    X, h, C = plot_cov(6, common=False)
    z = rng.multivariate_normal(np.zeros(36), C, 200_000)
    i, j = 0, 3                                    # pixels (0,0) and (0,3): lag 3
    assert 0.5 * np.mean((z[:, i] - z[:, j]) ** 2) == pytest.approx(gamma(3), rel=0.02)
    zc = z + SC * rng.standard_normal((len(z), 1))
    assert np.mean((zc[:, i] - zc[:, j]) ** 2) == pytest.approx(np.mean((z[:, i] - z[:, j]) ** 2), rel=1e-12)
    # (c)
    rb = rho_bar(20, 5.53)
    assert rb == pytest.approx(0.2191, abs=0.00005)
    parts = (0.0920 / 400, 0.0197 * 0.2191)
    assert parts == pytest.approx((0.000230, 0.004316), abs=0.0000005)
    assert sqrt(sum(parts)) == pytest.approx(0.067, abs=0.0005) and sum(parts) == pytest.approx(0.004546, abs=0.0000005)
    assert sqrt(sum(parts) + SC**2) == pytest.approx(0.074, abs=0.0005)
    assert 1 - sqrt(sum(parts)) / sqrt(sum(parts) + SC**2) == pytest.approx(0.09, abs=0.005)
    assert u_mean(20) == pytest.approx(0.081, abs=0.0005)
    # (d): E[S^2] = C(0) - C-bar, by simulation on a small plot and by the numbers for 50 x 50
    _, _, Cfull = plot_cov(6, common=True)
    zf = rng.multivariate_normal(np.zeros(36), Cfull, 200_000)
    assert zf.var(axis=1).mean() == pytest.approx(Cfull[0, 0] - Cfull.mean(), rel=0.01)
    c_bar = SN**2 / 2500 + SS**2 * rho_bar(50) + SC**2
    assert c_bar == pytest.approx(0.002407, abs=0.000001) and U_PIXEL**2 - c_bar == pytest.approx(0.1110, abs=0.00005)
    assert sqrt(c_bar) == pytest.approx(0.0491, abs=0.00005)


def test_p5_block_kriging_by_hand():
    C = np.array([[1, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 1]])
    a = np.ones(3) / 3
    err_var = lambda w: (np.array([w[0], w[1], 0.0]) - a) @ C @ (np.array([w[0], w[1], 0.0]) - a)
    assert err_var([0.5, 0.5]) == pytest.approx(1 / 9) and 1 / 9 == pytest.approx(0.111, abs=0.0005)
    k_bar = C[:2] @ a
    assert k_bar == pytest.approx([1.75 / 3, 2 / 3])
    w = np.linalg.solve(C[:2, :2], k_bar)
    assert w == pytest.approx([1 / 3, 1 / 2]) and w.sum() == pytest.approx(5 / 6)
    k_bb = a @ C @ a
    assert k_bb == pytest.approx(5.5 / 9) and w @ k_bar == pytest.approx(0.528, abs=0.0005)
    assert k_bb - w @ k_bar == pytest.approx(1 / 12) and err_var(w) == pytest.approx(1 / 12) and 1 / 12 == pytest.approx(0.083, abs=0.0005)
    assert 1 - 0.5**2 == 0.75 and 0.75 / 9 == pytest.approx(1 / 12)
    # ordinary kriging: minimise over weights that sum to one
    grid = np.linspace(0, 1, 120_001)
    v = np.array([err_var([1 - x, x]) for x in grid[::40]])
    assert grid[::40][np.argmin(v)] == pytest.approx(7 / 12, abs=1e-3)
    assert err_var([5 / 12, 7 / 12]) == pytest.approx(15 / 144) and 15 / 144 == pytest.approx(0.104, abs=0.0005)
    assert 1 / 12 < 15 / 144 < 1 / 9
    # the limit of a wide prior on the mean gives the same weights
    b2 = 1e6
    w_ok = np.linalg.solve(C[:2, :2] + b2, (C[:2] + b2) @ a)
    assert w_ok == pytest.approx([5 / 12, 7 / 12], abs=1e-5)


def test_result_4_and_6_and_p6_chain():
    N = 25
    C = PHI ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    P = np.linalg.inv(C)
    T = np.zeros((N, N))
    np.fill_diagonal(T, 1 + PHI**2)
    T[0, 0] = T[-1, -1] = 1.0
    T[np.arange(N - 1), np.arange(1, N)] = T[np.arange(1, N), np.arange(N - 1)] = -PHI
    assert P == pytest.approx(T / (1 - PHI**2), abs=1e-9), "tridiagonal precision of the exponential covariance on a line"
    # the recursion reproduces the covariance
    rng = np.random.default_rng(2)
    x = np.empty((200_000, 4))
    x[:, 0] = rng.standard_normal(len(x))
    for i in range(3):
        x[:, i + 1] = PHI * x[:, i] + sqrt(1 - PHI**2) * rng.standard_normal(len(x))
    assert np.cov(x.T) == pytest.approx(C[:4, :4], abs=0.01)
    # Result 4 against direct conditioning, for a generic covariance
    L = rng.standard_normal((7, 7))
    K = L @ L.T + np.eye(7)
    y = rng.standard_normal(7)
    Pk = np.linalg.inv(K)
    i, rest = 3, [0, 1, 2, 4, 5, 6]
    mean_direct = K[i, rest] @ np.linalg.solve(K[np.ix_(rest, rest)], y[rest])
    var_direct = K[i, i] - K[i, rest] @ np.linalg.solve(K[np.ix_(rest, rest)], K[rest, i])
    assert y[i] - (Pk @ y)[i] / Pk[i, i] == pytest.approx(mean_direct) and 1 / Pk[i, i] == pytest.approx(var_direct)
    # P6
    assert PHI / (1 + PHI**2) == pytest.approx(0.493, abs=0.0005)
    assert (1 - PHI**2, 1 + PHI**2) == pytest.approx((0.2835, 1.7165), abs=0.00005)
    assert 1 / P[12, 12] == pytest.approx((1 - PHI**2) / (1 + PHI**2)) and 1 / P[12, 12] == pytest.approx(0.165, abs=0.0005)
    assert sqrt(1 / P[12, 12]) == pytest.approx(0.41, abs=0.005)
    bridge = lambda k: (1 - PHI ** (2 * k)) / (1 + PHI ** (2 * k))
    for k in (1, 3, 6):
        idx = [12 - k, 12 + k]
        direct = 1 - C[12, idx] @ np.linalg.solve(C[np.ix_(idx, idx)], C[idx, 12])
        far = [j for j in range(N) if abs(j - 12) >= k]
        direct_all = 1 - C[12, far] @ np.linalg.solve(C[np.ix_(far, far)], C[far, 12])
        assert direct == pytest.approx(bridge(k)) and direct_all == pytest.approx(bridge(k)), "only the nearest retained pixels matter"
    assert (PHI**12, PHI**24) == pytest.approx((0.135, 0.018), abs=0.0005)
    assert (bridge(6), sqrt(bridge(6))) == pytest.approx((0.762, 0.87), abs=0.005)
    assert (bridge(12), sqrt(bridge(12))) == pytest.approx((0.964, 0.98), abs=0.005)
    assert bridge(3) == pytest.approx(0.462, abs=0.0005) and bridge(3) / (2 * 4) == pytest.approx(0.058, abs=0.0005)
    assert SN**2 / SS**2 == pytest.approx(4)
    # the diagonal of K_ff - Q_ff is that conditional variance
    u = [6, 12, 18]
    Q = C[:, u] @ np.linalg.solve(C[np.ix_(u, u)], C[u, :])
    assert (C - Q)[9, 9] == pytest.approx(bridge(3)) and (C - Q)[12, 12] == pytest.approx(0, abs=1e-12)


def test_result_5_bound_by_brute_force():
    """Titsias's bound is below the exact log marginal likelihood and reaches it when the inducing points are the data."""
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 10, 30))
    K = np.exp(-0.5 * np.subtract.outer(x, x) ** 2 / 1.5**2)
    noise = rng.uniform(0.05, 0.3, 30)                      # heteroscedastic, known
    y = rng.multivariate_normal(np.zeros(30), K + np.diag(noise))
    exact = stats.multivariate_normal(np.zeros(30), K + np.diag(noise)).logpdf(y)
    previous = -np.inf
    for m in (3, 6, 12):
        xu = np.linspace(0, 10, m)
        Kuu = np.exp(-0.5 * np.subtract.outer(xu, xu) ** 2 / 1.5**2) + 1e-10 * np.eye(m)
        Kuf = np.exp(-0.5 * np.subtract.outer(xu, x) ** 2 / 1.5**2)
        Q = Kuf.T @ np.linalg.solve(Kuu, Kuf)
        bound = stats.multivariate_normal(np.zeros(30), Q + np.diag(noise), allow_singular=True).logpdf(y) - 0.5 * np.sum(np.diag(K - Q) / noise)
        assert previous < bound <= exact + 1e-6
        previous = bound
    assert exact - previous < 0.5


def test_two_bands_and_c1():
    sd = lambda r: 0.001 * sqrt(A_RAD**2 + B_RAD**2 - 2 * r * A_RAD * B_RAD)
    assert (sd(0), sd(0.95), sd(1)) == pytest.approx((0.147, 0.033, 0.0015), abs=0.0006)
    assert sd(1) == pytest.approx(0.001 * F)
    for r in (0.0, 0.95, 1.0):
        common_diff = 0.001 * sqrt(F**2 * (1 + r) / 2 + ((A_RAD + B_RAD) / 2) ** 2 * 2 * (1 - r))
        assert common_diff == pytest.approx(sd(r), rel=1e-9)
    assert (A_RAD + B_RAD) / 2 == pytest.approx(103.61) and A_RAD - B_RAD == pytest.approx(F)


def test_c2_coverage_and_log_score():
    ratio = u_mean(20) / (U_PIXEL / 20)
    assert ratio == pytest.approx(4.81, abs=0.005) and 1.96 / ratio == pytest.approx(0.408, abs=0.0005)
    assert 2 * stats.norm.cdf(1.96 / ratio) - 1 == pytest.approx(0.32, abs=0.005)
    parts = (ratio**2 / 2, log(ratio))
    assert parts == pytest.approx((11.55, 1.57), abs=0.005)
    loss = ratio**2 / 2 - 0.5 - log(ratio)
    assert loss == pytest.approx(9.5, abs=0.05)
    s, sig = U_PIXEL / 20, u_mean(20)
    expected = lambda scale: stats.norm.expect(lambda v: stats.norm.logpdf(v, 0, scale), scale=sig)
    assert expected(sig) - expected(s) == pytest.approx(loss, rel=1e-4)


def test_c3_bootstrap():
    s2 = SN**2 + SS**2 * (1 - rho_bar(20)) * 400 / 399
    assert s2 == pytest.approx(0.1071, abs=0.00005) and sqrt(s2) / 20 == pytest.approx(0.0164, abs=0.00005)
    assert sqrt(s2) / 20 < U_PIXEL / 20 < u_mean(20)
    # by simulation: resampling the pixels of one plot reproduces s / sqrt(N), not the error of the plot mean
    rng = np.random.default_rng(4)
    _, _, C = plot_cov(20)
    e = np.linalg.cholesky(C + 1e-12 * np.eye(400)) @ rng.standard_normal(400)
    boot = np.array([e[rng.integers(0, 400, 400)].mean() for _ in range(4000)])
    assert boot.std() == pytest.approx(e.std() / 20, rel=0.05)
    assert 1 / rho_bar(20) == pytest.approx(4, abs=0.2)


def test_leave_one_out_numbers_of_the_notes():
    """Section 7: 0.09, 0.13 and 0.15; and 0.13 against 0.08 for the truth when the structure is error."""
    X, h, _ = plot_cov(20)
    Ky = SS**2 * np.exp(-h / A_RANGE) + 100.0 + SN**2 * np.eye(400)
    P = np.linalg.inv(Ky)
    assert sqrt(np.mean(1 / np.diag(P)) - SN**2) == pytest.approx(0.09, abs=0.005)
    i0 = 10 * 20 + 10
    far = h[i0] > 6.0
    v6 = Ky[i0, i0] - Ky[i0, far] @ np.linalg.solve(Ky[np.ix_(far, far)], Ky[far, i0])
    assert sqrt(v6 - SN**2) == pytest.approx(0.13, abs=0.005) and SS == 0.15
    # leave-one-out predictions are linear in the readings: H y. Error against the truth mu when g, noise and c are errors:
    Ce = SS**2 * np.exp(-h / A_RANGE) + SN**2 * np.eye(400) + SC**2
    H_krig = np.eye(400) - P / np.diag(P)[:, None]
    H_mean = (np.ones((400, 400)) - np.eye(400)) / 399
    rms = lambda H: sqrt(np.mean(np.einsum("ij,jk,ik->i", H, Ce, H) + (F * (H.sum(axis=1) - 1)) ** 2))
    assert rms(H_krig) == pytest.approx(0.13, abs=0.005) and rms(H_mean) == pytest.approx(0.08, abs=0.005)
    assert rms(H_mean) == pytest.approx(u_mean(20), rel=0.01)


def test_numbers_the_notes_quote_from_the_lab():
    res = load_results(WEEK)
    a6 = res["a6"]
    assert a6["squared exponential"]["M"]["100"]["gap"] == pytest.approx(1.5, abs=0.1)
    assert a6["exponential"]["M"]["100"]["gap"] == pytest.approx(119, abs=1.0)
    p20 = res["a3"]["plot20"]
    assert (p20["q05"], p20["q95"], p20["true_without_common"]) == pytest.approx((0.043, 0.129, 0.075), abs=0.0006)
    own = res["own"]
    assert own["resampled"]["sd_pixel_ratio"] == pytest.approx(0.5, abs=0.02)
    if own["standin"]:
        assert own["band_depth"]["truth"]["plot_z_rms"] == pytest.approx(1.2, abs=0.05), "stated uncertainties a fifth too small"
        assert own["resampled"]["sd_error"] == pytest.approx(own["truth"]["sd_error"], rel=0.1), "plot-mean error almost unchanged by resampling"
