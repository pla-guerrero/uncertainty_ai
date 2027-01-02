"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.10, recomputed."""
import os
from math import exp, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.labs import load_results

Phi, Phinv, phi = stats.norm.cdf, stats.norm.ppf, stats.norm.pdf
WEEK = Path(__file__).resolve().parents[1]


def path(t, s):
    """Variance and velocity slope of x_t = t z + (1 - t) eps for z ~ N(m, s^2)."""
    V = t**2 * s**2 + (1 - t) ** 2
    return V, (t * s**2 - (1 - t)) / V


def scene():
    """Posterior of (F, r) at y = (1.50, 0.25), from the formulae of the lab; weights, means, covariances."""
    E, d, q, D, s = 1200.0, 0.4, 0.15, 0.035, np.array([1.0, 0.5])
    kap = (1 - s) * q * (1 - q) * D * E / (pi * (1 - d))
    e = s * (1 - q) + q - pi * kap / E
    xa, Sa, Se = np.array([1.5, 0.35]), np.diag([0.25, 0.0036]), np.diag([0.0169, 6.4e-5])
    w, m, C = [], [], []
    for k, ee, P in zip(kap, e, (0.6, 0.4)):
        K = np.array([[1, k], [0, ee]])
        S = K @ Sa @ K.T + Se
        G = Sa @ K.T @ np.linalg.inv(S)
        r = np.array([1.5, 0.25]) - K @ xa
        w.append(P * stats.multivariate_normal(np.zeros(2), S).pdf(r)); m.append(xa + G @ r); C.append(Sa - G @ K @ Sa)
    return np.array(w) / sum(w), np.array(m), np.array(C)


def test_p1_and_closed_form_flow():
    V, slope = path(0.5, 0.4)
    assert V == pytest.approx(0.29) and slope == pytest.approx(-1.448, abs=0.0005)
    assert 0.8 + slope * 0.5 == pytest.approx(0.076, abs=0.0005)
    assert log(0.4) == pytest.approx(-0.916, abs=0.0005)
    for s in (0.4, 0.402, 1.7):
        assert integrate.quad(lambda t: path(t, s)[1], 0, 1)[0] == pytest.approx(log(s))
        assert integrate.quad(lambda t: s**2 / path(t, s)[0], 0, 1)[0] == pytest.approx(pi * s / 2)
        for t in (0.2, 0.7):
            cov = t * s**2 - (1 - t)
            assert s**2 + 1 - cov**2 / path(t, s)[0] == pytest.approx(s**2 / path(t, s)[0])
    assert pi * 0.4 / 2 == pytest.approx(0.628, abs=0.0005)
    assert sqrt(0.70 - pi * 0.4 / 2) == pytest.approx(0.27, abs=0.005) and 0.70 - 0.628 == pytest.approx(0.072)


def test_closed_form_flow_by_simulation():
    """Integrating the velocity carries N(0, 1) draws to N(m, s^2), with the density of Result 2."""
    u = np.linspace(-2, 2, 9)
    sol = integrate.solve_ivp(lambda t, x: 0.8 + path(t, 0.4)[1] * (x - 0.8 * t), (0, 1), u, rtol=1e-9, atol=1e-11).y[:, -1]
    assert sol == pytest.approx(0.8 + 0.4 * u, abs=1e-6)
    assert phi(sol, 0.8, 0.4) == pytest.approx(phi(u) * 2.5, rel=1e-5)


def test_worked_example():
    w, m, C = scene()
    mu = w @ m
    sd = np.sqrt(w @ (np.array([np.diag(c) for c in C]) + m**2) - mu**2)
    assert w == pytest.approx([0.554, 0.446], abs=0.0005)
    assert mu == pytest.approx([1.244, 0.332], abs=0.0005) and sd[0] == pytest.approx(0.313, abs=0.0005)
    ms, s = (m[0, 0] - mu[0]) / sd[0], sqrt(C[0, 0, 0]) / sd[0]
    assert (ms, s, s**2) == pytest.approx((0.820, 0.402, 0.162), abs=0.0005)
    V, slope = path(0.5, s)
    assert (ms / 2, V, slope) == pytest.approx((0.410, 0.290, -1.44), abs=0.005)
    assert log(s) == pytest.approx(-0.910, abs=0.0005) and 1 / s == pytest.approx(2.49, abs=0.006)
    assert pi * s / 2 == pytest.approx(0.632, abs=0.0005) and sqrt(0.642 - 0.632) == pytest.approx(0.10)
    assert 0.5 * s**2 / (0.09 * (s**2 + 0.09)) == pytest.approx(3.57, abs=0.005)


def test_p2_constant():
    sz2, s2 = 0.16, 0.09
    C = 0.5 * (1 / s2 - 1 / (sz2 + s2))
    assert C == pytest.approx(3.556, abs=0.0005) and C == pytest.approx(0.5 * sz2 / (s2 * (sz2 + s2)))
    assert 1 / s2 == pytest.approx(11.111, abs=0.0005) and 1 / (sz2 + s2) == pytest.approx(4)
    assert 0.5 / (sz2 + s2) == pytest.approx(2) and 0.5 / s2 == pytest.approx(5.556, abs=0.0005)
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(1_000_000)
    x = 0.4 * rng.standard_normal(1_000_000) + 0.3 * eps
    for score in (lambda x: -4 * x, lambda x: 0 * x, np.sin):
        diff = 0.5 * np.mean((score(x) + eps / 0.3) ** 2) - 0.5 * np.mean((score(x) + 4 * x) ** 2)
        assert diff == pytest.approx(C, abs=0.02)


def test_p3_implicit_score_matching():
    V, v = 2.3, np.linspace(0.5, 6, 5501)
    assert v[np.argmin(0.5 * V / v**2 - 1 / v)] == pytest.approx(V, abs=0.002)
    a = np.linspace(0, 6, 6001)
    f = a**2 / 6 - a
    assert a[np.argmin(f)] == pytest.approx(3) and f.min() == pytest.approx(-1.5)


def test_p4_leak():
    bound = lambda L: Phi(1 / L) - 0.5
    assert bound(14) == pytest.approx(0.0285, abs=0.00005) and bound(500) == pytest.approx(0.00080, abs=0.000005)
    assert Phinv(0.501) == pytest.approx(0.00251, abs=0.000005) and 1 / Phinv(0.501) == pytest.approx(399, abs=0.5)
    assert phi(0) / 1e-4 == pytest.approx(3989, abs=0.5) and phi(0) == pytest.approx(0.399, abs=0.0005)


def test_leak_bound_is_attained():
    """An increasing map with slope 8 at the split and modes beyond +-0.5 meets the bound almost with equality."""
    L, w = 8.0, 1.0
    rng = np.random.default_rng(1)
    u = rng.standard_normal(1_000_000)
    x = np.sign(u) * np.minimum(L * np.abs(u), 0.5 + 0.2 * np.abs(u))      # slope at most L, modes beyond +-0.5
    qA, gap = np.mean(x <= -0.5), np.mean(np.abs(x) < 0.5)
    assert gap == pytest.approx(Phi(Phinv(qA) + w / L) - qA, abs=0.002)


def test_p5_scaled_score():
    B = 0.1 + 19.9 / 2
    assert B == pytest.approx(10.05)
    ode = lambda g: exp((1 - g) * B / 2)
    vinf = lambda g: 1 / (2 * g - 1)
    sde = lambda g: sqrt(vinf(g) + (1 - vinf(g)) * exp(-(2 * g - 1) * B))
    assert (ode(0.8), sde(0.8)) == pytest.approx((2.73, 1.29), abs=0.005)
    assert (ode(1.1), sde(1.1)) == pytest.approx((0.605, 0.913), abs=0.001)
    assert sde(0.8) ** 2 == pytest.approx(1.665, abs=0.0005) and sde(1.1) ** 2 == pytest.approx(0.833, abs=0.0005)
    for lam, g, target in ((0, 0.8, ode(0.8)), (1, 0.8, sde(0.8)), (1, 1.1, sde(1.1))):
        V = integrate.solve_ivp(lambda b, V: (1 - (1 + lam**2) * g) * V + lam**2, (0, B), [1.0], rtol=1e-9).y[0, -1]
        assert sqrt(V) == pytest.approx(target, rel=1e-5)
    assert 1e8 / ((1 + 1e8) * 0.8 - 1) == pytest.approx(1 / 0.8, rel=1e-6)


def test_p6_score_to_velocity():
    f = lambda t: (1 - t) ** 2 / t + (1 - t)
    assert [f(t) for t in (0.1, 0.5, 0.9)] == pytest.approx([9, 1, 0.111], abs=0.0005)
    # straight path, normal data: x/t + (1-t)/t * score equals the regression velocity
    for t in (0.2, 0.6):
        V, slope = path(t, 0.4)
        x = 0.9
        assert x / t + f(t) * (-(x - 0.8 * t) / V) == pytest.approx(0.8 + slope * (x - 0.8 * t))
    # variance-preserving path at constant beta
    beta, a2 = 3.0, exp(-3.0 * 0.4)
    adot_over_a, s_sdot = -beta / 2, beta * a2 / 2
    assert adot_over_a * (1 - a2) - s_sdot == pytest.approx(-beta / 2)


def test_fokker_planck_family():
    """One normal example, data N(0, 4): every lambda reproduces the forward variance, integrated backwards."""
    B, S0 = 3.0, 4.0
    var = lambda b_from_noise: 1 + (S0 - 1) * exp(-(B - b_from_noise))
    for lam in (0.0, 1.0, 2.0):
        rhs = lambda b, V: (1 - (1 + lam**2) / var(b)) * V + lam**2
        V = integrate.solve_ivp(rhs, (0, B), [var(0)], rtol=1e-9, atol=1e-11).y[0, -1]
        assert V == pytest.approx(S0, rel=1e-5)


def test_cumulative():
    d = 0.05
    assert ((1 - d) * 1 / (1 - d)) ** 2 / ((1 - d) / (1 - d) ** 2) == pytest.approx(0.95)
    share = (0.1 - 0.01) / 0.99
    assert share == pytest.approx(0.0909, abs=0.00005) and 0.1 - share == pytest.approx(0.0091, abs=0.00005)
    assert (0.9 / (0.1 - share)) ** 2 == pytest.approx(9800, abs=10)
    assert 0.3 / sqrt(1000) == pytest.approx(0.0095, abs=0.00005)
    w, m, C = scene()
    mu = w @ m
    S = sum(w[c] * (C[c] + np.outer(m[c] - mu, m[c] - mu)) for c in range(2))
    H = lambda S: 0.5 * np.log(np.linalg.det(2 * pi * np.e * S))
    # the modes do not overlap, so the entropy of the mixture is the class entropy plus the mean entropy of the modes
    kl = H(S) - (-(w * np.log(w)).sum() + sum(w[c] * H(C[c]) for c in range(2)))
    assert kl == pytest.approx(1.526, abs=0.0006)
    rng = np.random.default_rng(3)
    c = (rng.random(200_000) > w[0]).astype(int)
    x = m[c] + np.einsum("nij,nj->ni", np.linalg.cholesky(C)[c], rng.standard_normal((200_000, 2)))
    logp = np.log(sum(w[k] * stats.multivariate_normal(m[k], C[k]).pdf(x) for k in range(2)))
    assert np.mean(logp - stats.multivariate_normal(mu, S).logpdf(x)) == pytest.approx(kl, abs=0.01)
    dens = lambda p: sum(w[k] * stats.multivariate_normal(m[k], C[k]).pdf(p) for k in range(2))
    assert dens(mu) < 1e-9 * dens(m[0])


@pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author's check: needs results.json of the reference run")
def test_lab_numbers_quoted_in_the_notes_and_solutions():
    """Digits quoted in the prose against the reference run. Your own training run differs in the last digits; test_lab.py marks it."""
    r = load_results(WEEK)
    s, l, a5, a6 = r["a4"]["small"], r["a4"]["large"], r["a5"], r["a6"]
    assert (s["cfm"], l["cfm"], s["floor"]) == pytest.approx((2.258, 2.166, 2.162), abs=0.001)
    assert (s["fm"], l["fm"]) == pytest.approx((0.096, 0.004), abs=0.0006)
    assert s["fm"] / l["fm"] == pytest.approx(25, abs=1) and s["cfm"] / l["cfm"] == pytest.approx(1.04, abs=0.005)
    assert (s["kl"], l["kl"]) == pytest.approx((0.235, 0.010), abs=0.0006)
    assert 1.526 / s["kl"] == pytest.approx(6.5, abs=0.05) and 1.526 / l["kl"] == pytest.approx(150, abs=5)
    assert r["a2"]["const"] == pytest.approx(4.34, abs=0.005)
    assert (a5["small"]["gap"], a5["small"]["bound"], a5["large"]["gap"]) == pytest.approx((0.049, 0.029, 0.0017), abs=0.0006)
    assert a5["small"]["lip"] == pytest.approx(13.8, abs=0.05) and a5["large"]["lip"] > 800
    assert a5["lip_needed"] == pytest.approx(14775, abs=1) and a5["gap_exact"] == pytest.approx(2.7e-5, abs=5e-7)
    assert a5["small"]["tail_ratio"] == pytest.approx(0.69, abs=0.005)
    rep = a5["repeat"]
    assert (min(rep["gap"]), max(rep["gap"])) == pytest.approx((0.032, 0.052), abs=0.0006)
    assert (min(rep["tail_ratio"]), max(rep["tail_ratio"])) == pytest.approx((0.4, 3.0), abs=0.05)
    t = a5["statements"]
    assert (t["small, reweighted"]["ess"], t["large, reweighted"]["ess"]) == pytest.approx((0.67, 0.99), abs=0.006)
    for n in ("small", "large"):
        assert 1e-5 < t[f"{n}, reweighted"]["gap"] < 1e-4
        assert t[n]["sd_F"] == pytest.approx(t["exact"]["sd_F"], rel=0.0205) and t[n]["mean_F"] == pytest.approx(t["exact"]["mean_F"], rel=0.005)
    assert a5["large"]["gap"] / a5["gap_exact"] == pytest.approx(60, abs=5)
    assert abs(t["small"]["lit"] - t["exact"]["lit"]) == pytest.approx(0.02, abs=0.005)
    assert (a6["short"]["stray"], a6["at_y_o"]["short"]["stray"]) == pytest.approx((0.010, 0.043), abs=0.0006)
    assert a6["crude"]["stray"] == pytest.approx(0.45, abs=0.006) and a6["crude"]["F"]["p"] == pytest.approx(0.46, abs=0.01)
    assert a6["crude"]["r"]["p"] == pytest.approx(5e-4, abs=1e-4)
    sc = r["a3"]["scaled"]
    assert (sc["400_0"]["sd_ratio"], sc["400_1"]["sd_ratio"]) == pytest.approx((3.6, 1.3), abs=0.05)
