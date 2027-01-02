"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 4.4, recomputed."""
import numpy as np
import pytest
from scipy import optimize, stats

E_OUT, D, R, F = 1200.0, 0.40, 0.40, 1.5
L_OUT, L_IN = R * E_OUT / np.pi + F, R * D * E_OUT / np.pi + F
A, B = L_IN / (1 - D), D * L_OUT / (1 - D)
rng = np.random.default_rng(0)


def size(rho, runs):
    k = 1 + runs * rho / (1 - rho)
    return k, 2 * stats.t.sf(stats.t.ppf(.975, runs - 1) / k**.5, runs - 1)


def theta(beta, gamma, lam):
    g2, phi = beta**2 + gamma**2, np.arctan2(gamma, beta)
    return .5 * np.arctan2(g2 * np.sin(2 * phi), g2 * np.cos(2 * phi) + lam)


# --- concept vectors ---------------------------------------------------------------------------------------------

def test_filter_and_pattern():
    S, delta = np.array([[1.25, 1], [1, 1.25]]), np.array([1., 0])
    w = np.linalg.solve(S, delta)
    assert w / w[0] * 1.25 == pytest.approx([1.25, -1])
    u = w / np.linalg.norm(w)
    assert u == pytest.approx([0.781, -0.625], abs=6e-4)
    for eta in (.5, 1.2, 1.3, 2):
        assert np.sign(np.array([1, eta]) @ w) == np.sign(1.25 - eta) and np.array([1, eta]) @ delta == 1


def test_units():
    M, g, d = rng.normal(size=(3, 3)), rng.normal(size=3), rng.normal(size=3)
    S = (lambda a: a @ a.T)(rng.normal(size=(3, 5)))
    g2, d2, S2 = np.linalg.inv(M).T @ g, M @ d, M @ S @ M.T
    assert g2 @ d2 == pytest.approx(g @ d)
    assert g2 @ np.linalg.solve(S2, d2) == pytest.approx(g @ np.linalg.inv(M.T @ M) @ np.linalg.solve(S, d))
    flipped = 0                                                          # the sign can differ
    for _ in range(200):
        T = np.diag(np.exp(rng.normal(size=3)))
        flipped += (g @ np.linalg.inv(T @ T) @ np.linalg.solve(S, d)) * (g @ np.linalg.solve(S, d)) < 0
    assert flipped > 0


# --- the test ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rho,runs,kappa,rej", [(.01, 500, 6.1, .42), (.1, 500, 56.6, .79), (.4, 20, 14.3, .59), (.4, 500, 334, .91)])
def test_table_of_sizes(rho, runs, kappa, rej):
    k, s = size(rho, runs)
    assert k == pytest.approx(kappa, rel=.01) and s == pytest.approx(rej, abs=.0052)


def test_size_by_simulation():
    n, runs, rho = 20_000, 20, .4
    T = rho**.5 * rng.standard_normal((n, 1)) + (1 - rho)**.5 * rng.standard_normal((n, runs))
    t = runs**.5 * T.mean(1) / T.std(1, ddof=1)
    assert (np.abs(t) > stats.t.ppf(.975, runs - 1)).mean() == pytest.approx(size(rho, runs)[1], abs=.015)


def test_rank_test_is_valid_with_ties():
    s = rng.integers(0, 4, (20_000, 40))
    p = (1 + (s[:, 1:] >= s[:, :1]).sum(1)) / 40
    for a in (.05, .1, .3):
        assert (p <= a).mean() <= a + .008


def test_p1():
    t = .08 / (.08 / 20**.5)
    assert t == pytest.approx(4.47, abs=.005) and 2 * stats.t.sf(t, 19) == pytest.approx(2.6e-4, abs=.05e-4)
    k = 1 + 20 * .4 / .6
    assert k == pytest.approx(14.3, abs=.05) and t / k**.5 == pytest.approx(1.18, abs=.005)
    assert 2 * stats.t.sf(t / k**.5, 19) == pytest.approx(.25, abs=.005)


def test_c1_c2():
    assert .05 / 60 == pytest.approx(8.3e-4, abs=.05e-4) and 1 / 1200 <= .05 / 60 + 1e-15 < 1 / 1199
    assert .05 * 10 / 60 == pytest.approx(.0083, abs=5e-5) and 1 / 121 <= .05 * 10 / 60 and 1 / 121 == pytest.approx(.0083, abs=5e-5)
    assert stats.beta.ppf(.025, 200, 1) == pytest.approx(.982, abs=5e-4)


# --- leakage -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("b,g,lam", [(1, 1, 2), (1, 1, 10), (2, 1, 5), (1, 3, .5)])
def test_joint_optimum(b, g, lam):
    L = lambda p: (b - p[2] * p[0])**2 + (g - p[2] * p[1])**2 + lam * ((p[0] - 1)**2 + p[1]**2)
    o = min((optimize.minimize(L, x0, tol=1e-12) for x0 in ([1, .1, 1], [.1, 1, 1], [1, -.5, 1])), key=lambda o: o.fun)
    th = theta(b, g, lam)
    assert np.arctan2(o.x[1], o.x[0]) == pytest.approx(th, abs=1e-4)
    assert o.fun == pytest.approx((b * b + g * g) * np.sin(th - np.arctan2(g, b))**2 + lam * np.sin(th)**2, abs=1e-8)


def test_joint_numbers():
    t = theta(1, 1, 2)
    assert np.degrees(t) == pytest.approx(22.5) and np.cos(t)**2 == pytest.approx(.854, abs=5e-4) == np.cos(np.pi / 4 - t)**2
    t = theta(1, 1, 10)
    assert np.degrees(t) == pytest.approx(5.65, abs=.01) and np.cos(t)**2 == pytest.approx(.990, abs=5e-4)
    assert np.cos(np.pi / 4 - t)**2 == pytest.approx(.598, abs=5e-4) and np.cos(np.pi / 4 - t)**2 / .5 == pytest.approx(1.2, abs=.01)
    assert theta(1, 2, 1000) == pytest.approx(2 / 1000, rel=.01)                       # beta gamma / lambda
    t, phi = theta(2, 1, 5), np.arctan2(1, 2)                                            # P4
    assert np.degrees(t) == pytest.approx(13.3, abs=.05) and np.degrees(phi) == pytest.approx(26.6, abs=.05)
    assert np.cos(t)**2 == pytest.approx(.947, abs=5e-4) == np.cos(phi - t)**2
    assert np.degrees(theta(0, 1, .9)) == pytest.approx(90) and theta(0, 1, 1.1) == pytest.approx(0, abs=1e-12)


def test_staged_leakage():
    assert .6**2 / .5 == pytest.approx(.72) and .6**2 == pytest.approx(.36)
    # (a) c = (x1 + x2)/2 + noise of variance 1/2, standardised; y a unit linear function of x
    w, Sx = np.array([.5, .5]), np.eye(2)
    Rc2 = w @ Sx @ w
    y = np.array([.6 + .28**.5, .6 - .28**.5]); y = y / np.linalg.norm(y)
    rho = w @ y
    chat_y = w @ y
    assert Rc2 == .5 and chat_y**2 / Rc2 == pytest.approx(rho**2 / Rc2)
    # Monte Carlo of both cases
    n = 400_000
    x = rng.standard_normal((n, 2)); chat = x @ w; c = chat + .5**.5 * rng.standard_normal(n)
    ya, yb = x @ y, .6 * c + .8 * rng.standard_normal(n)
    r2 = lambda p, q: np.corrcoef(p, q)[0, 1]**2
    assert r2(ya, chat) == pytest.approx(rho**2 / .5, abs=.005)
    assert r2(yb, chat) == pytest.approx(.36 * .5, abs=.005)
    cc = lambda y: np.cov(y, chat)[0, 1] - np.cov(y, c)[0, 1] * np.cov(c, chat)[0, 1]
    assert cc(ya) == pytest.approx(rho * .5, abs=.006) and cc(yb) == pytest.approx(0, abs=.006)


def test_quantised_concept():
    s = rng.standard_normal(400_000)
    assert 2 / np.pi == pytest.approx(.64, abs=.004)
    assert np.corrcoef(s, s > 0)[0, 1]**2 == pytest.approx(2 / np.pi, abs=.005)


# --- interventions -------------------------------------------------------------------------------------------------

def mse(beta, P, S=()):
    O = [j for j in range(len(beta)) if j not in S]
    S, b = list(S), np.asarray(beta, float)
    none, naive = b @ P @ b, b[O] @ P[np.ix_(O, O)] @ b[O]
    C = P[np.ix_(O, O)] - P[np.ix_(O, S)] @ np.linalg.solve(P[np.ix_(S, S)], P[np.ix_(S, O)])
    return none, naive, b[O] @ C @ b[O]


def test_intervention_numbers():
    assert mse([1, -1], np.array([[1, .9], [.9, 1]]), (0,)) == pytest.approx((.2, 1, .19))
    P = np.array([[.04, .03], [.03, .05]])
    assert mse([1, -1], P, (0,)) == pytest.approx((.03, .05, .0275))
    assert mse([1, -1], P, (1,)) == pytest.approx((.03, .04, .022))


def test_intervention_claims():
    for _ in range(300):
        G = rng.normal(size=(4, 4)); P, b = G @ G.T, rng.normal(size=4)
        for S in ((0,), (1, 2)):
            none, naive, prop = mse(b, P, S)
            assert prop <= min(none, naive) + 1e-9
        none, naive, prop = mse(b, P, (0,))
        assert none - prop == pytest.approx((P @ b)[0]**2 / P[0, 0])
        assert (naive > none) == (b[0]**2 * P[0, 0] + 2 * b[0] * (b[1:] @ P[0, 1:]) < 0)


# --- the retrieval -------------------------------------------------------------------------------------------------

def test_fld_interventions():
    assert (A, B) == pytest.approx((104.36, 102.86), abs=.005)
    u = lambda r: (.005 * (A * A + B * B - 2 * r * A * B)**.5, .005 * B, .005 * B * (1 - r * r)**.5)
    assert u(.95) == pytest.approx((.164, .514, .161), abs=5e-4)
    assert u(.90) == pytest.approx((.232, .514, .224), abs=5e-4)
    assert u(1.) == pytest.approx((.0075, .514, 0), abs=5e-4)


def test_fld_band_depth_and_slope():
    Fh = (L_IN - .404 * L_OUT) / (1 - .404)
    assert Fh == pytest.approx(.475, abs=5e-4) and Fh - F == pytest.approx(-1.03, abs=.006) and (F - Fh) / F == pytest.approx(.68, abs=.005)
    lin = (F - L_OUT) / (1 - D) * .004
    assert (F - L_OUT) / (1 - D) == pytest.approx(-254.6, abs=.05) and lin == pytest.approx(-1.02, abs=.005) and abs(lin / (Fh - F) - 1) < .01
    rh = np.pi * (L_OUT - Fh) / E_OUT
    assert rh == pytest.approx(.4027, abs=5e-5) and rh / .4 - 1 == pytest.approx(.007, abs=5e-4)
    d = .001 * 480 / (np.pi * .6)
    L_in2 = (R + .001) * 480 / np.pi + F
    assert (L_in2 - D * L_OUT) / (1 - D) - F == pytest.approx(d) and d == pytest.approx(.255, abs=5e-4) and d / F == pytest.approx(.17, abs=.001)


def test_prototype_slope():
    u = np.linspace(0, 5, 500_001)
    assert np.max(2 * u * (1 / (u * u + .1) - 1 / (u * u + 1))) == pytest.approx(2.62, abs=.002)
