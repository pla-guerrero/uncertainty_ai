"""Every number in solutions/sample_gate_solutions.md and the diagnostic answers, recomputed."""
import re
from itertools import permutations
from math import ceil, exp, hypot, log, pi, sqrt, tanh
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import integrate, optimize, stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
Phi = stats.norm.cdf
E_OUT, D, R, F = 1100.0, 0.30, 0.35, 1.8
E_IN = D * E_OUT
L_IN, L_OUT = R * E_IN / pi + F, R * E_OUT / pi + F
A, B = L_IN / (1 - D), D * L_OUT / (1 - D)
G = (A + B) / 2


def near(x, text_value, digits):
    """x rounds to the value printed in the text (half a unit in the last digit)."""
    assert x == pytest.approx(text_value, abs=0.5001 * 10**-digits)


def shapley(v, k):
    """Average of marginal contributions over all orders; v takes a frozenset."""
    phi = np.zeros(k)
    orders = list(permutations(range(k)))
    for order in orders:
        seen = frozenset()
        for i in order:
            phi[i] += v(seen | {i}) - v(seen)
            seen = seen | {i}
    return phi / len(orders)


def integrated_gradients(grad, x, b):
    x, b = np.array(x, float), np.array(b, float)
    alpha = (np.arange(60_000) + 0.5) / 60_000
    return (x - b) * grad(b + alpha[:, None] * (x - b)).mean(0)


def test_scene():
    assert E_IN == pytest.approx(330)
    near(L_IN, 38.565, 3)
    near(L_OUT, 124.349, 3)
    near(A, 55.09, 2)
    near(B, 53.29, 2)
    assert A - B == pytest.approx(F) == (L_IN - D * L_OUT) / (1 - D)


def test_q1_attributions_and_indices():
    x = (1, -1, 2)

    def f(z):
        return 2 * z[0] + z[1] + 3 * z[1] * z[2]

    # the other inputs have mean zero and are independent, and f is linear in each of them
    phi = shapley(lambda S: f([x[i] if i in S else 0 for i in range(3)]), 3)
    assert phi == pytest.approx([2, -4, -3]) and phi.sum() == pytest.approx(-5) == f(x)
    parts = {(0,): 4, (1,): 1, (1, 2): 9}
    V = sum(parts.values())
    assert V == 14

    def explained(S):
        return sum(p for u, p in parts.items() if set(u) <= S) / V

    sh = shapley(explained, 3)
    near(explained({1}), 0.071, 3)
    near(sh[1], 0.393, 3)
    near(1 - explained({0, 2}), 0.714, 3)
    assert explained({2}) == 0 and sh[1] == pytest.approx(5.5 / 14)
    near(sh[2], 0.321, 3)
    near(1 - explained({0, 1}), 0.643, 3)
    X = np.random.default_rng(0).normal(size=(400_000, 3))
    Y = f(X.T)
    assert Y.var() == pytest.approx(14, rel=0.03)
    X[:, 2] = 0  # the colleague's model
    assert 1 - f(X.T).var() / Y.var() == pytest.approx(0.64, abs=0.01)


def test_q1_two_value_functions():
    rho, x = 0.9, (1.5, 1.0)
    full = frozenset({0, 1})
    marginal = {frozenset(): 0, frozenset({0}): x[0], frozenset({1}): -x[1], full: x[0] - x[1]}
    cond = {**marginal, frozenset({0}): x[0] - rho * x[0], frozenset({1}): rho * x[1] - x[1]}
    assert (cond[frozenset({0})], cond[frozenset({1})]) == pytest.approx((0.15, -0.10))
    assert shapley(marginal.get, 2) == pytest.approx([1.5, -1.0])
    assert shapley(cond.get, 2) == pytest.approx([0.375, 0.125])


def test_q2_two_point_population():
    a, s, xt, y, sig = 0.8, 0.6, 0.3, -0.6, 0.5

    def logp(x):
        return log(0.5 * stats.norm.pdf(x, a, s) + 0.5 * stats.norm.pdf(x, -a, s))

    h = 1e-5
    tweedie = (xt + s**2 * (logp(xt + h) - logp(xt - h)) / (2 * h)) / a
    x0 = tanh(a * xt / s**2)
    assert tweedie == pytest.approx(x0, abs=1e-6)
    near(a * xt / s**2, 0.667, 3)
    near(x0, 0.583, 3)
    C = 1 - x0**2
    near(C, 0.660, 3)
    # C_t = (s^2/a) d x0 / d x_t
    J = (tanh(a * (xt + h) / s**2) - tanh(a * (xt - h) / s**2)) / (2 * h)
    assert C == pytest.approx(s**2 / a * J, abs=1e-6)
    w = np.array([stats.norm.pdf(xt, a * m, s) * stats.norm.pdf(y, m, sig) for m in (1, -1)])
    exact = (w[0] - w[1]) / w.sum()
    assert 2 * y / sig**2 == pytest.approx(-4.8)
    near(2 * a * xt / s**2, 1.333, 3)
    assert exact == pytest.approx(tanh((2 * a * xt / s**2 - 4.8) / 2))
    near((2 * a * xt / s**2 - 4.8) / 2, -1.733, 3)
    near(exact, -0.94, 2)
    near(y - x0, -1.183, 3)
    dps = x0 + C * (y - x0) / sig**2
    near(dps, -2.54, 2)
    assert dps < -1


def test_q2_dps_law_and_scores():
    lam = (0.6 / 0.2) ** 2
    assert lam == pytest.approx(9)
    post, V = 1 / (1 + lam), (1 - exp(-2 * lam)) / (2 * lam)
    near(0.6 * sqrt(post), 0.190, 3)
    near(0.6 * sqrt(V), 0.141, 3)
    near(0.6 * sqrt(V), 0.1414, 4)
    k = 1 - exp(-lam)
    err = sqrt((1 - k) ** 2 + k**2 / lam)  # of the sample mean, over prior and noise
    assert 0.6 * err == pytest.approx(0.2, abs=2e-4)
    near(2 * Phi(1.96 * sqrt(V) / err) - 1, 0.83, 2)
    near(2 * Phi(1.96 * 0.1414 / 0.2) - 1, 0.83, 2)

    q = 1 - 1 / 10

    def ordinary(c, off=0.0):  # members N(0, c^2), outcome variance 1 + off, posterior sd as unit
        return sqrt(2 / pi) * sqrt(1 + off + c**2) - q * c / sqrt(pi)

    best = optimize.minimize_scalar(ordinary, bounds=(0.1, 2), method="bounded").x
    near(best, 0.825, 3)
    c = sqrt(V / post)
    off = (k - lam * post) ** 2 * (1 + 1 / lam) / post
    near(k - lam * post, 0.1, 3)
    near(ordinary(c), 0.617, 3)
    near(ordinary(1), 0.621, 3)
    near(ordinary(c, off), 0.652, 3)


def test_q3_integrated_gradients():
    def grad(z):
        on = (z.sum(1) > 1)[:, None]
        return np.repeat(on, 2, axis=1).astype(float)

    assert integrated_gradients(grad, (1.5, 0.5), (0, 0)) == pytest.approx([0.75, 0.25], abs=1e-4)
    assert integrated_gradients(grad, (1.5, 0.5), (0, 0.5)) == pytest.approx([1, 0], abs=1e-4)
    c = 0.6 / 0.7
    near(c, 0.857, 3)
    added = integrated_gradients(lambda z: -c * (z < 0.7), (0.8,), (0,))[0]
    assert 0.50 + added == pytest.approx(-0.10, abs=1e-4)
    window = np.linspace(0.7, 0.9, 50)
    assert np.all(c * np.maximum(0.7 - window, 0) == 0)


def test_q3_bound_and_ranking():
    # the premise of (c) for one feature at 0.8, baseline 0, window half-width 0.1: opposite slopes, one attribution
    def net(slope, target):  # linear inside the window and, with another slope, to the left of it
        left = (target - 0.1 * slope) / 0.7
        return lambda t: np.where(t >= 0.7, slope * (t - 0.7), left * (t - 0.7))

    up, down = net(1, 0.5), net(-1, 0.5)
    assert up(0.8) - up(0.0) == pytest.approx(0.5) == down(0.8) - down(0.0)  # completeness gives the attribution
    assert up(0.85) > up(0.75) and down(0.85) < down(0.75)
    near(0.20 / sqrt(100), 0.02, 3)
    near(Phi(-0.03 / 0.02), 0.067, 3)
    n = (1.96 * 0.20 / 0.03) ** 2
    near(n, 170.7, 1)
    assert ceil(n) == 171
    sd = hypot(0.02, 0.04)
    near(sd, 0.045, 3)
    near(0.03 / sd, 0.67, 2)
    near(Phi(-0.03 / sd), 0.25, 2)
    near(Phi(-0.03 / 0.04), 0.23, 2)


def test_q4_retrieval_coefficient():
    delta, dh = 0.02, D * 1.02

    def retrieved(r, f):
        lin, lout = r * E_IN / pi + f, r * E_OUT / pi + f
        return (lin - dh * lout) / (1 - dh)

    k = retrieved(1, 0)
    assert retrieved(0.35, 1.8) == pytest.approx(1.8 + 0.35 * k)
    assert k == pytest.approx(-E_IN / pi * delta / (1 - D * (1 + delta)))
    near(E_IN / pi, 105.04, 2)
    assert 1 - dh == pytest.approx(0.694)
    near(k, -3.03, 2)


def test_q4_table():
    k = -3.0
    pz, pw = {0: 0.6, 1: 0.4}, {0: 0.25, 1: 0.75}
    fh = {(0, 0): 0.75, (0, 1): 0.61, (1, 0): 0.64, (1, 1): 0.43}
    r = {(0, 0): 0.35, (0, 1): 0.33, (1, 0): 0.32, (1, 1): 0.29}
    text = (HERE / "sample_gate.md").read_text()
    rows = re.findall(r"^\| ([01]) \| ([01]) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M)
    assert {(int(z), int(w)): (float(a), float(b)) for z, w, a, b in rows} == {c: (fh[c], r[c]) for c in fh}
    p = {(z, w): pz[z] * (pw[z] if w else 1 - pw[z]) for z in pz for w in (0, 1)}
    assert [p[c] for c in ((0, 0), (0, 1), (1, 0), (1, 1))] == pytest.approx([0.45, 0.15, 0.10, 0.30])

    def seen(w):
        return sum(p[z, w] * fh[z, w] for z in pz) / sum(p[z, w] for z in pz)

    def effect(t):
        return sum(pz[z] * (t[z, 1] - t[z, 0]) for z in pz)

    assert (seen(1), seen(0)) == pytest.approx((0.49, 0.73))
    naive = seen(1) - seen(0)
    assert naive == pytest.approx(-0.24)
    assert effect(fh) == pytest.approx(-0.168) and effect(r) == pytest.approx(-0.024)
    true = {c: fh[c] - k * r[c] for c in fh}
    assert effect(true) == pytest.approx(-0.24) and all(1 < v < 2 for v in true.values())
    assert naive - effect(fh) == pytest.approx(-0.072) and effect(fh) - effect(true) == pytest.approx(0.072)
    rbar = sum(p[c] * r[c] for c in p)
    assert rbar == pytest.approx(0.326) and k * (0.29 - rbar) == pytest.approx(0.108)


def test_q5():
    x, y = np.array([1.0, 2.0, 4.0]), np.array([2.0, 3.5, 3.0])

    def fit(w):
        return np.sum(w * x * y) / np.sum(w * x**2)

    one = np.ones(3)
    e, h = y - fit(one) * x, x**2 / 21
    assert fit(one) == pytest.approx(1) and e == pytest.approx([1, 1.5, -1])
    for got, want in zip(h, (0.048, 0.190, 0.762)):
        near(got, want, 3)
    first = x * e / 21
    exact = np.array([fit(one) - fit(one - np.eye(3)[i]) for i in range(3)])
    assert exact == pytest.approx(first / (1 - h))
    step = 1e-5
    slope = [(fit(one + step * np.eye(3)[i]) - fit(one - step * np.eye(3)[i])) / (2 * step) for i in range(3)]
    assert slope == pytest.approx(first, abs=1e-8)
    for got, want in zip(np.r_[first, exact], (0.048, 0.143, -0.190, 0.050, 0.176, -0.800)):
        near(got, want, 3)
    assert fit(np.array([1, 1, 0])) == pytest.approx(1.8)
    sd = sqrt(np.sum(first**2))
    near(sd, 0.24, 2)
    near(1 - h[2], 0.24, 2)
    near(0.8 / sd, 3.3, 1)


UC, UD, J = 0.015, 0.003, np.array([1, -D]) / (1 - D)
X = np.array([L_IN, L_OUT])
MODES = np.array([[1, 0.5], [1, -0.5]])


def sigma_cal(ud=UD):
    return np.outer(X, X) * (MODES @ np.diag([UC**2, ud**2]) @ MODES.T)


def test_q6_shares():
    S = sigma_cal()
    V = J @ S @ J
    near(G, 54.19, 2)
    near(F * UC, 0.027, 3)
    near(G * UD, 0.163, 3)
    near(sqrt(V), 0.165, 3)
    share = J * (S @ J) / V
    near(share[0], 1.32, 2)
    near(share[1], -0.32, 2)
    assert share.sum() == pytest.approx(1)
    assert share[0] * V == pytest.approx(A * (F * UC**2 + G * UD**2 / 2))
    near((F * UC) ** 2 / V, 0.027, 3)
    near((G * UD) ** 2 / V, 0.973, 3)

    def on(T):
        idx = sorted(T)
        return J[idx] @ S[np.ix_(idx, idx)] @ J[idx]

    assert shapley(on, 2) == pytest.approx(share * V)
    eps = 1e-6
    scale = np.diag([1, 1 - eps])
    near((J @ scale @ S @ scale @ J / V - 1) / eps, 0.63, 2)


def budget(n_pix, noise=0.50, ud=UD, em=0.030):
    return sqrt(noise**2 / n_pix + J @ sigma_cal(ud) @ J + em**2 * (J @ J))


def test_q6_support_and_choice():
    near(J[0], 1.429, 3)
    near(-J[1], 0.429, 3)
    near(0.030 * hypot(*J), 0.045, 3)
    pixel, plot = budget(1), budget(400)
    near(pixel, 0.528, 3)
    near(plot, 0.173, 3)
    near(pixel / 20, 0.026, 3)
    near(plot / (pixel / 20), 6.5, 1)
    near(0.25 / pixel**2, 0.90, 2)
    near(J @ sigma_cal() @ J / plot**2, 0.91, 2)
    text = (HERE / "solutions/sample_gate_solutions.md").read_text()
    table = [float(v) for row in re.findall(r"^\| [a-z][^|]*\| ([\d.]+) \| ([\d.]+) \|$", text, re.M) for v in row]
    options = [{}, {"noise": 0.25}, {"ud": 0.001}, {"em": 0.015}]
    got = [budget(n, **o) for o in options for n in (400, 1)]
    assert len(table) == 8
    for g, t in zip(got, table):
        near(g, t, 3)
    assert min(got[2::2]) == got[4] and min(got[3::2]) == got[3]  # reference for the plot, frames for the pixel


def test_q6_two_bands_show_no_residual():
    K = np.array([[E_IN / pi, 1], [E_OUT / pi, 1]])
    y = X + np.array([0.3, -0.1])  # any effect the simulator lacks
    assert K @ np.linalg.solve(K, y) == pytest.approx(y)
    assert np.linalg.inv(K)[1] == pytest.approx(J)


def test_diagnostic():
    near(stats.entropy([0.4, 0.3, 0.2, 0.1]), 1.280, 3)
    near(stats.entropy([0.7, 0.2, 0.1]), 0.802, 3)
    near(0.9**5 + 0.1**5, 0.59, 2)
    near(stats.entropy([0.9, 0.1]), 0.325, 3)
    k = np.arange(6)
    near(np.sum(stats.binom.pmf(k, 5, 0.9) * [stats.entropy([j, 5 - j]) for j in k]), 0.219, 3)
    good, bad = [0.9, 0.7, 0.6], [0.8, 0.3]
    wins = [sum(g > b for b in bad) for g in good]
    assert wins == [2, 1, 1]
    near(sum(wins) / 6, 0.67, 2)
    assert ceil(round(100 * 0.9, 9)) == 90
    near(0.95**8, 0.66, 2)
    assert 1 - 8 * 0.05 == pytest.approx(0.60)
    near(1 / 17, 0.059, 3)
    post = integrate.quad(lambda w: w**2 * exp(-w**2 / 2 - (2 * w) ** 2 / 0.5), -5, 5)[0]
    post /= integrate.quad(lambda w: exp(-w**2 / 2 - (2 * w) ** 2 / 0.5), -5, 5)[0]
    assert post == pytest.approx(1 / 17)
    near(0.25 + 9 * post, 0.78, 2)
    naive = 0.5 / sqrt(500)
    near(naive, 0.022, 3)
    block = 0.25 * (0.2 * np.ones((10, 10)) + 0.8 * np.eye(10))
    assert block.sum() / 100 / 50 == pytest.approx(naive**2 * 2.8)
    near(naive * sqrt(2.8), 0.037, 3)
    sd = 0.4 * sqrt(2 * (1 - 0.8))
    near(sd, 0.253, 3)
    near(sd / 20, 0.013, 3)
    near(0.4 * sqrt(2) / 20, 0.028, 3)
    assert 1 - 0.15 == pytest.approx(0.85)
    assert 20 * 0.05 == pytest.approx(1) and 0.05 / 20 == pytest.approx(0.0025)
    near(1 - 0.95**20, 0.64, 2)


def parts_i_j():
    course = yaml.safe_load((ROOT / "course.yaml").read_text())
    semesters = course["semesters"] if "semesters" in course else course
    parts = [p for s in semesters for p in s["parts"]]
    weeks = {p["name"][:6]: [str(w["id"]) for w in p["weeks"]] for p in parts if p["name"]}
    return weeks["Part I"] + weeks["Part J"], weeks["Part K"]


def test_paper_rubric_and_pool_are_consistent():
    weeks, part_k = parts_i_j()
    assert weeks == [f"3.{k}" for k in range(10, 15)] + [f"4.{k}" for k in range(1, 10)] and part_k[0] == "4.10"
    paper_text = (HERE / "sample_gate.md").read_text()
    paper = [int(p) for p in re.findall(r"^\*\*\d\. \((\d+) points\)", paper_text, re.M)]
    rubric = re.findall(r"^\| (\d) \| (\d+) \| (.*) \|$", (HERE / "solutions/rubric.md").read_text(), re.M)[:6]
    brief = (HERE / "brief.md").read_text()
    spec = [int(p) for p in re.findall(r"^\| \d \| (?:always|one of).*\| (\d+) \|$", brief, re.M)]
    assert paper == [8, 8, 7, 8, 7, 12] == spec == [int(r[1]) for r in rubric] and sum(paper) == 50
    for _, total, text in rubric:
        assert sum(int(k) for k in re.findall(r"\((\d)\)", text)) == int(total)
    pool = re.findall(r"^(\d+)\. (?:\[([\d.]+)\])?", brief, re.M)
    assert [int(n) for n, _ in pool] == list(range(1, 26)) and pool[-1][1] == ""
    assert {w for _, w in pool[:-1]} == set(weeks)


def test_rotation_covers_every_week():
    weeks, _ = parts_i_j()
    brief = (HERE / "brief.md").read_text()
    table = brief.split("**Rotation.**")[1].split("After a failed paper")[0]
    rows = re.findall(r"^\| ([1-4])(?: \(sample\))? \| (.*?) \| (.*?) \| (.*?) \| (.*?) \|$", table, re.M)
    rows = [r[1:] for r in rows]
    assert len(rows) == 4
    named = [c for r in rows for c in r if re.fullmatch(r"\d\.\d+", c)]
    core = {"4.1", "4.8", "4.9"}
    assert len(named) == 11 and set(named) | core == set(weeks) and not set(named) & core
    header = (HERE / "sample_gate.md").read_text().split("Weeks ")[1].split(". Write")[0]
    assert set(re.findall(r"\d\.\d+", header)) == set(rows[0]) | core


def test_repair_table_points_to_things_that_exist():
    weeks, _ = parts_i_j()
    brief = (HERE / "brief.md").read_text()
    rows = re.findall(r"^\| (\d\.\d+) \| (Derive .*) \|$", brief, re.M)
    assert [w for w, _ in rows] == weeks
    for week, text in rows:
        s, k = week.split(".")
        folder = next((ROOT / f"semester{s}").glob(f"{s}.{int(k):02d}_*"))
        notes, problems, lab = ((folder / n).read_text() for n in ("notes.md", "problems.md", "lab_master.py"))
        for n in re.findall(r"\d", text.split(";")[0]):
            assert re.search(rf"^## .*Result {n}:", notes, re.M), (week, n)
        for p in re.findall(r"P\d", text):
            assert re.search(rf"^### {p}\.", problems, re.M), (week, p)
        for a in re.findall(r"[AB]\d", text):
            assert re.search(rf"^# #+ {a}\.", lab, re.M), (week, a)
