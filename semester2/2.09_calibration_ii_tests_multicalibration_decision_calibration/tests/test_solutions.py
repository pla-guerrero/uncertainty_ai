"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.9, recomputed.
Lab numbers quoted there are checked in test_lab.py."""
import itertools
from math import log, sqrt

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from uqcourse.evaluation import pav

PHI = stats.norm.cdf


def run_cells(w, ps, f0, attrs, eps):
    """Multicalibration on cells with exact-value level sets. Returns f, gains, excess after each round, labels."""
    w, ps, f = map(lambda a: np.array(a, float), (w, ps, f0))
    gains, exc, done = [], [float(w @ (f - ps) ** 2)], []
    while True:
        best = (0, None, None, None)
        for name, g in attrs.items():
            for v in np.unique(np.round(f[g], 12)):
                s = g & np.isclose(f, v)
                d = float(w[s] @ (ps - f)[s] / w[s].sum())
                if w[s].sum() * d**2 > best[0] + 1e-15:
                    best = (w[s].sum() * d**2, name, s, d)
        if best[1] is None or best[0] < eps:
            return f, gains, exc, done
        f[best[2]] += best[3]
        gains.append(best[0]); done.append((best[1], best[3])); exc.append(float(w @ (f - ps) ** 2))


A = {"first": np.array([1, 1, 0, 0], bool), "second": np.array([0, 0, 1, 1], bool),
     "odd": np.array([1, 0, 1, 0], bool), "even": np.array([0, 1, 0, 1], bool)}


def test_worked_example_four_cells():
    w, ps, f0 = np.array([.5, .2, .2, .1]), np.array([.2, .4, .3, .6]), np.full(4, .3)
    assert w @ ps == pytest.approx(0.30)
    assert list(w * (f0 - ps) ** 2) == pytest.approx([0.005, 0.002, 0, 0.009])
    gain = {k: w[g].sum() * (w[g] @ ps[g] / w[g].sum() - 0.3) ** 2 for k, g in A.items()}
    assert [gain[k] for k in ("first", "second", "odd", "even")] == pytest.approx([0.0013, 0.0030, 0.0036, 0.0083], abs=5e-5)
    f, gains, exc, done = run_cells(w, ps, f0, A, 1e-9)
    assert [d[0] for d in done] == ["even", "first", "second", "first"]
    assert [d[1] for d in done] == pytest.approx([0.1667, -0.10, 0.133, -0.067], abs=5e-4)
    assert gains == pytest.approx([0.0083, 0.0050, 0.0018, 0.0009], abs=5e-5)
    assert exc[:4] == pytest.approx([0.0160, 0.0077, 0.0027, 0.0009], abs=5e-5)
    assert 0.3 + 1 / 6 == pytest.approx(0.467, abs=5e-4)
    assert sum(gains) == pytest.approx(0.016) and f == pytest.approx(ps)
    assert len(run_cells(w, ps, f0, A, 1e-3)[1]) == 3 and 0.016 / 1e-3 == pytest.approx(16)


def test_p1():
    w, ps, f0 = np.array([.4, .2, .3, .1]), np.array([.4, .6, .5, .7]), np.full(4, .5)
    assert list(w * ps) == pytest.approx([.16, .12, .15, .07]) and w @ ps == pytest.approx(.5)
    d = [w[g] @ ps[g] / w[g].sum() - .5 for g in (A["first"], A["second"], A["odd"], A["even"])]
    m = [.6, .4, .7, .3]
    assert d == pytest.approx([-.0333, .05, -.0571, .1333], abs=5e-5)
    assert [a * b * b for a, b in zip(m, d)] == pytest.approx([.00067, .00100, .00229, .00533], abs=5e-6)
    _, gains, exc, done = run_cells(w, ps, f0, A, 1e-3)
    assert [x[0] for x in done] == ["even", "first"] and gains[1] == pytest.approx(.004)
    assert exc == pytest.approx([.010, .00467, .00067], abs=5e-6)


def test_shift_identity_and_final_bound():
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(50)); ps, f = rng.random(50), rng.random(50)
    s = rng.random(50) < 0.4
    mu, delta = w[s].sum(), w[s] @ (ps - f)[s] / w[s].sum()
    for c in (delta, 0.1, -0.3):
        g = f + c * s
        fall = w @ (f - ps) ** 2 - w @ (g - ps) ** 2
        assert fall == pytest.approx(mu * (delta**2 - (c - delta) ** 2))
        assert w @ (np.clip(g, 0, 1) - ps) ** 2 <= w @ (g - ps) ** 2 + 1e-15


def test_noisy_update():
    need = lambda s2, d: int(np.floor(s2 / d**2 + 1e-9)) + 1
    assert (need(.17, .10), need(.17, .03)) == (18, 189)
    assert 9 * .17 / .1**2 == pytest.approx(153)
    assert 17 / .0025 == pytest.approx(6800) and 153 / .0025 == pytest.approx(61_200)
    rng = np.random.default_rng(1)
    p0, f, n = .4, .3, 40                                       # Delta = 0.1, s^2 = 0.24
    c = rng.binomial(n, p0, 400_000) / n - f
    assert np.mean(2 * c * .1 - c**2) == pytest.approx(.01 - .24 / n, abs=1e-4)


def test_uniform_bound():
    a, T, n = 37 * 10 * 17, 21, 16_000
    assert sqrt(2 / n * ((T + 1) * log(a) + log(2 / .05))) == pytest.approx(.157, abs=5e-4)
    assert sum(a**t for t in range(4)) * a / 17 <= a**4
    assert 4 * 32_000 * 1e-4 == pytest.approx(12.8)
    assert (37 * 4, 37 * 10) == (148, 370)


def test_required_noncentrality():
    for B, lam in ((1, 7.8), (5, 12.8), (10, 16.2), (50, 30.2)):
        crit = stats.chi2.ppf(.95, B)
        assert brentq(lambda l: stats.ncx2.sf(crit, B, l) - .8, .01, 100) == pytest.approx(lam, abs=.05)


def test_resampling_pvalue_is_valid():
    rng = np.random.default_rng(2)
    p = rng.random(30)
    stat = lambda Y: np.abs((Y - p).sum(-1))
    T = stat((rng.random((20_000, 30)) < p))
    null = stat(rng.random((20_000, 19, 30)) < p)
    ph = (1 + (null >= T[:, None]).sum(1)) / 20
    for alpha in (.05, .2, .5):
        assert np.mean(ph <= alpha) <= alpha + .01


def test_p4():
    p, y, n = np.array([.1, .3, .7]), np.array([.14, .27, .76]), 200
    v = p * (1 - p)
    z2 = n * (y - p) ** 2 / v
    assert z2 == pytest.approx([3.56, .86, 3.43], abs=5e-3)
    assert z2.sum() == pytest.approx(7.84, abs=5e-3) and z2.sum() > stats.chi2.ppf(.95, 3) == pytest.approx(7.81, abs=5e-3)
    assert stats.chi2.sf(z2.sum(), 3) == pytest.approx(.049, abs=5e-4)
    q1 = (n * (y - p).sum()) ** 2 / (n * v.sum())
    assert n * (y - p).sum() == pytest.approx(14) and n * v.sum() == pytest.approx(102)
    assert q1 == pytest.approx(1.92, abs=5e-3) and stats.chi2.sf(q1, 1) == pytest.approx(.17, abs=5e-3)
    assert 2 * z2.sum() == pytest.approx(15.69, abs=.01) and stats.chi2.sf(2 * z2.sum(), 3) == pytest.approx(.0013, abs=5e-5)
    assert stats.norm.ppf((1 + .95 ** (1 / 174)) / 2) == pytest.approx(3.62, abs=5e-3)


def test_p5():
    p, y = np.array([.1, .2, .3, .5, .6, .9]), np.array([0, 1, 0, 0, 1, 1.])
    g = pav(y)
    assert g == pytest.approx([0, 1 / 3, 1 / 3, 1 / 3, 1, 1])
    s, sg, s0 = np.mean((p - y) ** 2), np.mean((g - y) ** 2), np.mean((.5 - y) ** 2)
    assert list((p - y) ** 2) == pytest.approx([.01, .64, .09, .25, .16, .01])
    assert (s, sg, s0, s - sg, s0 - sg) == pytest.approx((.1933, .1111, .25, .0822, .1389), abs=5e-5)
    mcb = 0.0
    for o in itertools.product([0., 1.], repeat=6):
        o = np.array(o)
        mcb += np.prod(np.where(o == 1, p, 1 - p)) * (np.mean((p - o) ** 2) - np.mean((pav(o) - o) ** 2))
    assert mcb == pytest.approx(.11, abs=5e-3) and s - sg < mcb


def test_isotonic_beats_monotone_competitors_for_other_scores():
    rng = np.random.default_rng(3)
    p = np.sort(rng.uniform(.02, .98, 60)); y = (rng.random(60) < p**2).astype(float)
    g = pav(y)
    log_s = lambda q: -np.mean(np.where(y == 1, np.log(np.maximum(q, 1e-300)), np.log(np.maximum(1 - q, 1e-300))))
    sph = lambda q: -np.mean((q * y + (1 - q) * (1 - y)) / np.sqrt(q**2 + (1 - q) ** 2))
    for score in (log_s, sph):
        for q in (p, np.full(60, y.mean()), p**2, p**.5):
            assert score(g) <= score(q) + 1e-12
    assert np.sum((y - g) * np.exp(g)) == pytest.approx(0, abs=1e-9) and np.sum((y - g) * p) <= 1e-12


def test_p6():
    ann, real = .7 * 20 * .10 + .3 * 5, .7 * 20 * .35 + .3 * 5
    assert (.7 * 20 * .10, .7 * 20 * .35) == pytest.approx((1.4, 4.9)) and (ann, real) == pytest.approx((2.9, 6.4)) and real > 5
    assert .3 * (.70 - .45) + .7 * 0 == pytest.approx(.075) and .35 - .10 == pytest.approx(.25)
    assert 5 / 20 == .25


def test_cumulative():
    assert 37 * .05 == pytest.approx(1.85) and .05 / 37 == pytest.approx(.00135, abs=5e-6)
    t2, v = .1**2, .17 / 17
    b = t2 / (t2 + v)
    assert b == pytest.approx(.5) and 2 * b * t2 - b * b * (t2 + v) == pytest.approx(.005) == t2**2 / (t2 + v)
    assert t2 - v == pytest.approx(0)
    dF = -254.6 * .0004
    wgt = .35**2 / (.35**2 + .25**2); sd = .35 * .25 / sqrt(.185)
    assert dF == pytest.approx(-.10, abs=.002) and wgt == pytest.approx(.662, abs=5e-4) and sd == pytest.approx(.203, abs=5e-4)
    shift = wgt * -dF
    assert shift == pytest.approx(.067, abs=5e-4) and .399 * shift / sd == pytest.approx(.13, abs=5e-3)
    assert shift / sd == pytest.approx(.331, abs=1e-3) and PHI(shift / sd) == pytest.approx(.63, abs=5e-3)
    d, E, r, F = .40, 1200., .40, 1.5                          # the sensitivity at the default scene
    assert (F - (r * E / np.pi + F)) / (1 - d) == pytest.approx(-254.6, abs=.1)


def test_sum_of_group_errors_is_not_a_potential():
    """The example of solution W, section 4."""
    w, ps = np.full(4, .25), np.array([.1, .8, .9, .2])

    def errors(f):
        out = []
        for g in A.values():
            sets = [g & np.isclose(f, v) for v in np.unique(np.round(f[g], 12))]
            out.append(sum(abs(w[s] @ (ps - f)[s]) for s in sets) / w[g].sum())
        return out
    f = np.full(4, .5)
    h = f + .05 * A["second"]
    assert errors(f) == pytest.approx([.05, .05, 0, 0]) and errors(h) == pytest.approx([.05, 0, .375, .325])
    assert (sum(errors(f)), sum(errors(h))) == pytest.approx((.10, .75))
    assert w @ (h - ps) ** 2 < w @ (f - ps) ** 2
