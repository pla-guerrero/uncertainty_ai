"""Every number quoted in notes.md, problems_solutions.md and hints.md of Week 3.8, recomputed.

Results are checked against independent calculations. Lab numbers quoted in the notes are compared with results.json.
"""
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from uqcourse.simulator import Scene

WEEK = Path(__file__).resolve().parents[1]
Phi_ = stats.norm.cdf
sc = Scene()
DEP = sc.E_in / sc.E_out
A = (sc.r * sc.E_in / pi + sc.F) / (1 - DEP)
B = A - sc.F
a, a_c, s = sqrt(3) * 0.0015, sqrt(3) * 0.02, 0.0733
B_MAX = (A + B) * a + sc.F * a_c


def cover(h, b, s):
    return Phi_((h - b) / s) - Phi_((-h - b) / s)


def half_width(b, s):
    return optimize.brentq(lambda h: cover(h, b, s) - 0.95, 0, 5)


# ------------------------------------------------ section 2

def test_labels_see_only_the_mean_of_Q():
    rng = np.random.default_rng(0)
    L = rng.normal(size=2)                                     # any loss values L(Q, k) for a given Q
    for al in (0.3, 3.0, 300.0):                               # three Beta distributions with the same mean
        t = stats.beta(al, 2 * al)
        loss = integrate.quad(lambda u: (u * L[1] + (1 - u) * L[0]) * t.pdf(u), 0, 1)[0] if al > 1 else t.mean() * L[1] + (1 - t.mean()) * L[0]
        assert loss == pytest.approx(L[1] / 3 + 2 * L[0] / 3, abs=1e-6)
    m2 = [stats.beta(al, 2 * al).moment(2) for al in (0.3, 3.0)]
    assert abs(m2[0] - m2[1]) > 0.05                           # two labels at the same x do tell them apart


def test_rectangular_is_not_ignorance():
    tri = stats.triang(0.5, loc=-2, scale=4)
    assert tri.cdf(1) - tri.cdf(-1) == pytest.approx(0.75)
    assert stats.uniform(-1, 2).cdf(0.5) - stats.uniform(-1, 2).cdf(-0.5) == pytest.approx(0.5)


# ------------------------------------------------ section 3

def test_claim_A_by_simulation():
    rng = np.random.default_rng(1)
    b, v_g, v_D, s2, R, M = 0.4, 0.05, 0.10, 0.09, 200_000, 5
    mu = b + sqrt(v_D) * rng.standard_normal((R, 1)) + sqrt(v_g) * rng.standard_normal((R, M))      # m = 0
    assert np.mean(s2 + mu**2) == pytest.approx(s2 + b**2 + v_g + v_D, abs=0.003)
    assert mu.var(axis=1, ddof=1).mean() == pytest.approx(v_g, abs=0.001)
    assert np.mean(mu.mean(1) ** 2) == pytest.approx(b**2 + v_D + v_g / M, abs=0.003)


def test_claim_B_monotone_in_the_class():
    rng = np.random.default_rng(2)
    X, m = rng.normal(size=(40, 9)), rng.normal(size=40)
    x0 = rng.normal(size=(50, 9))
    old_v, old_b = np.zeros(50), np.inf
    for p in range(1, 10):
        P = X[:, :p]
        v = np.einsum("ij,jk,ik->i", x0[:, :p], np.linalg.inv(P.T @ P), x0[:, :p])
        b = np.linalg.norm(m - P @ np.linalg.lstsq(P, m, rcond=None)[0])
        assert np.all(v >= old_v - 1e-12) and b <= old_b + 1e-12
        old_v, old_b = v, b
    R = m + 0.5 * rng.standard_normal((40_000, 40))            # expectation of RSS/(N - p), p = 3
    P = X[:, :3]
    res = R - R @ (P @ np.linalg.solve(P.T @ P, P.T))
    miss = np.sum((m - P @ np.linalg.lstsq(P, m, rcond=None)[0]) ** 2)
    assert np.mean(np.sum(res**2, 1)) / 37 == pytest.approx(0.25 + miss / 37, rel=0.005)
    assert np.mean(np.sum(res**2, 1)) / 40 == pytest.approx(0.25 * (1 - 3 / 40) + miss / 40, rel=0.005)


def test_ridge_trades_variance_for_bias():
    rng = np.random.default_rng(3)
    X, w = rng.normal(size=(30, 5)), rng.normal(size=5)
    sk, U = np.linalg.eigh(X.T @ X)
    x0 = rng.normal(size=5)
    old = (np.inf, -1)
    for lam in (0.0, 1.0, 10.0, 100.0):
        R = np.linalg.solve(X.T @ X + lam * np.eye(5), X.T)
        v, b2 = np.sum((x0 @ R) ** 2), np.sum((X @ R @ X @ w - X @ w) ** 2)
        assert v == pytest.approx(np.sum((U.T @ x0) ** 2 * sk / (sk + lam) ** 2))
        assert b2 == pytest.approx(np.sum(sk * (U.T @ w) ** 2 * lam**2 / (sk + lam) ** 2), abs=1e-12)
        assert v < old[0] and b2 > old[1]
        old = (v, b2)


def test_worked_example():
    N, s2 = 64, 0.09
    x = np.arange(N) / N
    m = 1.5 + 0.6 * np.sin(4 * pi * x)
    for K, alea, rep in ((1, 0.279, 0.0042), (2, 0.090, 0.0070), (8, 0.090, 0.0239)):
        C = np.column_stack([np.ones(N)] + [sqrt(2) * f(2 * pi * k * x) for k in range(1, K + 1) for f in (np.cos, np.sin)])
        p = 2 * K + 1
        assert np.allclose(C.T @ C / N, np.eye(p))
        miss = np.mean((m - C @ (C.T @ m) / N) ** 2)
        assert miss == pytest.approx(0.18 if K == 1 else 0, abs=1e-12)
        assert s2 + N * miss / (N - p) == pytest.approx(alea, abs=0.0005)
        assert s2 * p / N == pytest.approx(rep, abs=0.00005)
    sig = 0.09 + 64 * 0.18 / 61
    assert sig / 0.09 == pytest.approx(3.1, abs=0.05) and sig * 3 / 64 == pytest.approx(0.0131, abs=0.00005)
    assert 0.18 + 0.0042 == pytest.approx(0.184, abs=0.0005)
    assert 0.27 * 3 / 64 == pytest.approx(0.0127, abs=0.00005)
    assert 0.184 / 0.0131 == pytest.approx(14, abs=0.5) and 0.184 / 0.0127 == pytest.approx(14, abs=0.6) and 0.18 / 0.0131 == pytest.approx(14, abs=0.5)
    # the large-N formula of the pairs bootstrap for this case
    C = np.column_stack([np.ones(N), sqrt(2) * np.cos(2 * pi * x), sqrt(2) * np.sin(2 * pi * x)])
    mid = (C.T * (s2 + (m - 1.5) ** 2)) @ C / N
    assert np.allclose(np.einsum("ij,jk,ik->i", C, mid, C) / N, 0.27 * 3 / 64)
    assert np.max((m - 1.5) ** 2) == pytest.approx(0.36)


# ------------------------------------------------ section 4

def test_entanglement_formula():
    e = np.array([-1.5, -0.5, 0.2, 1.8])
    sg = lambda z: 1 / (1 + np.exp(-z))
    H = lambda p: -p * np.log(p) - (1 - p) * np.log(1 - p)
    for ell in (-4.0, -1.0, 0.0, 2.5):
        errs = []
        for t in (0.1, 0.05):
            p = sg(ell + t * e)
            I = H(p.mean()) - H(p).mean()
            approx = 0.5 * sg(ell) * (1 - sg(ell)) * t**2 * np.mean(e**2)
            errs.append(abs(I - approx))
            assert I == pytest.approx(approx, rel=0.15)
        assert errs[1] < errs[0] / 7                          # third order or smaller in the spread
    q = np.linspace(0.001, 0.5, 400)
    assert np.all(np.diff(H(q)) > 0) and np.all(np.diff(q * (1 - q)) > 0)


# ------------------------------------------------ section 5, P3

def test_expected_range():
    for M, d2 in ((5, 2.33), (10, 3.08), (20, 3.73)):
        val = integrate.quad(lambda z: 1 - Phi_(z) ** M - (1 - Phi_(z)) ** M, -10, 10)[0]
        assert val == pytest.approx(d2, abs=0.006)


def test_p3():
    K = np.array([[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.6, 0.1, 0.3]])
    assert K.min(0) == pytest.approx([0.5, 0.1, 0.1]) and K.max(0) == pytest.approx([0.7, 0.4, 0.3])
    assert (4 * K[:, 1]).min() == pytest.approx(0.4) and (4 * K[:, 1]).max() == pytest.approx(1.6)
    w = np.linalg.solve(K.T, [0.7, 0.1, 0.2])
    assert w.sum() == pytest.approx(1) and w[1] == pytest.approx(-0.25) and w[2] == pytest.approx(0.5)


# ------------------------------------------------ section 6, P4

def test_p4_dempster():
    assert (0.6 * 0.7 + 0.6 * 0.3, 0.4 * 0.7, 0.4 * 0.3) == pytest.approx((0.6, 0.28, 0.12))
    assert 0.28 + 0.12 == pytest.approx(0.40)
    kappa = 0.99 * 0.99 + 2 * 0.99 * 0.01
    assert kappa == pytest.approx(0.9999) and 1e-4 / (1 - kappa) == pytest.approx(1)
    like = np.array([0.99, 0, 0.01]) * np.array([0, 0.99, 0.01])
    assert like / like.sum() == pytest.approx([0, 0, 1])
    # discounted by 10 %: masses 0.891, 0.009, and 0.1 on the frame
    h, d, o = 0.9 * 0.99, 0.9 * 0.01, 0.1
    norm = 1 - (h * h + 2 * h * d)
    assert h * o / norm == pytest.approx(0.47, abs=0.005)
    assert (d * d + 2 * d * o + o * o) / norm == pytest.approx(0.06, abs=0.005)


# ------------------------------------------------ section 7, P6

def test_contour():
    z = (1.0 - 1.5) / 0.234
    assert z == pytest.approx(-2.14, abs=0.005)
    assert 2 * Phi_(z) == pytest.approx(0.033, abs=0.0005) and Phi_(z) == pytest.approx(0.016, abs=0.0005)


def test_dilation():
    for q in (0.0, 0.3, 1.0):
        joint = {(y, x): 0.5 * (q if x else 1 - q) for y in (0, 1) for x in (0, 1)}
        pz = joint[1, 1] + joint[0, 0]
        assert pz == pytest.approx(0.5) and joint[1, 1] / pz == pytest.approx(q)
        assert joint[1, 0] / (1 - pz) == pytest.approx(1 - q)


# ------------------------------------------------ section 8, P5

def test_budget():
    assert A + B == pytest.approx(207.22, abs=0.01) and a == pytest.approx(0.002598, abs=1e-6) and a_c == pytest.approx(0.03464, abs=1e-5)
    parts = (s, sqrt(A**2 + B**2) * a / sqrt(3), 1.5 * a_c / sqrt(3))
    assert parts == pytest.approx((0.0733, 0.2198, 0.0300), abs=0.00005)
    u = sqrt(sum(p * p for p in parts))
    assert u == pytest.approx(0.234, abs=0.0005) and 1.96 * u == pytest.approx(0.458, abs=0.0005)
    assert ((A + B) * a, 1.5 * a_c, B_MAX) == pytest.approx((0.538, 0.052, 0.590), abs=0.0005)
    h = half_width(B_MAX, s)
    assert h == pytest.approx(0.711, abs=0.0005) and h == pytest.approx(B_MAX + 1.645 * s, abs=1e-4)
    assert B_MAX + 1.96 * s == pytest.approx(0.734, abs=0.0005)
    grid = [cover(h, b, s) for b in np.linspace(0, B_MAX, 60)]
    assert np.all(np.diff(grid) <= 1e-15)
    assert Phi_(0.5 / u) == pytest.approx(0.984, abs=0.0005) and Phi_((0.5 - B_MAX) / s) == pytest.approx(0.109, abs=0.0005)
    assert Phi_((0.5 + B_MAX) / s) > 0.9995
    assert 1.96 * sqrt(parts[1] ** 2 + parts[2] ** 2) == pytest.approx(0.435, abs=0.0005)
    assert sqrt(6) / 1.96 == pytest.approx(1.25, abs=0.005) and sqrt(90) / 1.96 == pytest.approx(4.8, abs=0.05)


def test_p5():
    s9 = 0.733 / 30
    assert s9 == pytest.approx(0.0244, abs=0.00005)
    u = sqrt(s9**2 + 0.2198**2 + 0.03**2)
    assert u == pytest.approx(0.223, abs=0.0005) and 1.96 * u == pytest.approx(0.437, abs=0.0005)
    assert half_width(B_MAX, s9) == pytest.approx(0.631, abs=0.0006)
    assert 100 * (0.15 - 1.5 * a_c) / (A + B) == pytest.approx(0.047, abs=0.0005)


# ------------------------------------------------ P1 and cumulative

def test_p1():
    b = np.array([1.10, 1.20, 1.05, 1.25]) - 1.5
    assert b.mean() == pytest.approx(-0.35) and np.mean(b**2) == pytest.approx(0.12875)
    alea, ep = 0.0079 + np.mean(b**2), b.var()
    assert (alea, ep, alea + ep) == pytest.approx((0.13665, 0.00625, 0.1429))
    assert ep / (alea + ep) == pytest.approx(0.044, abs=0.0005)
    err = b.mean() ** 2 + 0.0079
    assert err == pytest.approx(0.1304) and alea + ep - err == pytest.approx(2 * ep)
    assert b.mean() ** 2 / err == pytest.approx(0.94, abs=0.005)


def test_cumulative():
    k = 1 / sqrt(0.05)
    assert k == pytest.approx(4.47, abs=0.005) and 0.234 * k == pytest.approx(1.05, abs=0.005) and 0.234 * 1.96 == pytest.approx(0.459, abs=0.0005)
    w = 0.004**-2 / (0.004**-2 + 0.0012**-2)
    assert w == pytest.approx(0.0826, abs=0.0001) and 0.0012**-2 + 62_500 == pytest.approx(756_944, abs=1)
    lo, hi = (w * m0 + (1 - w) * 0.4035 for m0 in (0.396, 0.404))
    assert (lo, hi) == pytest.approx((0.40288, 0.40354), abs=0.000005)
    assert (hi - lo) == pytest.approx(0.00066, abs=0.000005) and 100 * (hi - lo) / 0.4 == pytest.approx(0.165, abs=0.0005)
    sd = (0.004**-2 + 0.0012**-2) ** -0.5
    assert sd == pytest.approx(0.00115, abs=0.000005) and 100 * sd / 0.4 == pytest.approx(0.29, abs=0.005)


# ------------------------------------------------ lab numbers quoted in the notes

def test_lab_numbers_in_the_notes():
    path = WEEK / "results.json"
    if not path.exists():
        pytest.skip("lab not run")
    import json
    r = json.loads(path.read_text())
    strip = r["a2"]["population"]["strip"]
    assert strip["excess_se"] == pytest.approx(0.036, abs=0.0005) and strip["excess_nll"] == pytest.approx(0.043, abs=0.0005)
    assert r["a2"]["1"]["ep_pairs"] == pytest.approx(0.0140, abs=0.001)
    w = r["a4"]["worlds"]
    assert (w["a"][0], w["c"][0], w["d"][0]) == pytest.approx((0.957, 0.84, 0.036), abs=0.004)
    assert min(v[1] for v in w.values()) > 0.948
    assert min(r["b2"][f"clean {n}"]["estimates"] for n in (100, 400, 2000)) > 0.955
    assert r["b2"]["noisy 2000"]["estimates"] == pytest.approx(0.09, abs=0.06)
    assert r["b1"]["x < 0.4"]["captured"] == pytest.approx(0.25, abs=0.08)
