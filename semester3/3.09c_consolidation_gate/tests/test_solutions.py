"""Every number in solutions/sample_gate_solutions.md and the diagnostic answers, recomputed."""
import re
from math import ceil, e, exp, hypot, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import optimize, stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
Phi = stats.norm.cdf
E_OUT, D, R, F = 1000.0, 0.35, 0.45, 1.2
REFL = R * D * E_OUT / pi
L_IN, L_OUT = REFL + F, R * E_OUT / pi + F


def near(x, text_value, digits):
    """x rounds to the value printed in the text (half a unit in the last digit)."""
    assert x == pytest.approx(text_value, abs=0.5001 * 10**-digits)


def test_scene():
    near(L_IN, 51.33, 2)
    near(L_OUT, 144.44, 2)
    near(REFL, 50.13, 2)
    assert (L_IN - D * L_OUT) / (1 - D) == pytest.approx(F)


def test_q1():
    top = [0.47, 0.52, 0.58, 0.66, 0.81]  # ranks 35 to 39
    k = ceil(round(40 * 0.9, 9))
    assert k == 36 and top[k - 35] == 0.52
    assert (1.40 - 0.52, 1.40 + 0.52) == pytest.approx((0.88, 1.92))
    assert 40 * 0.98 == pytest.approx(39.2) and ceil(39.2) == 40 > 39
    finite = [n for n in range(1, 200) if ceil(round((n + 1) * 0.98, 9)) <= n]
    assert finite[0] == 49
    cov = stats.beta(36, 4)
    assert cov.mean() == pytest.approx(0.90)
    assert cov.std() == pytest.approx(sqrt(36 * 4 / (40**2 * 41)))
    near(cov.std(), 0.047, 3)
    near(cov.cdf(0.90), 0.44, 2)
    q = optimize.brentq(lambda t: Phi(t / 0.2) + Phi(t / 0.4) - 1.9, 0.1, 2)
    near(q, 0.523, 3)
    sun, shade = 2 * Phi(0.523 / 0.2) - 1, 2 * Phi(0.523 / 0.4) - 1
    near(sun, 0.991, 3)
    near(shade, 0.809, 3)
    near((sun + shade) / 2, 0.90, 3)


def test_q1_coverage_by_simulation():
    rng = np.random.default_rng(0)
    u = np.sort(rng.uniform(size=(100_000, 39)), axis=1)[:, 35]  # coverage given the calibration set
    assert u.mean() == pytest.approx(0.90, abs=5 * 0.047 / sqrt(1e5))
    assert u.std() == pytest.approx(0.0469, abs=0.001)


def test_q2():
    p, n, k = np.array([0.2, 0.5, 0.8]), np.array([160, 80, 160]), np.array([40, 44, 112])
    f, w = k / n, n / n.sum()
    assert n.sum() == 400 and f == pytest.approx([0.25, 0.55, 0.70]) and w == pytest.approx([0.4, 0.2, 0.4])
    ece = np.sum(w * abs(f - p))
    assert ece == pytest.approx(0.070)

    def level(q):
        return sqrt(2 / (pi * 400)) * np.sum(np.sqrt(w * q * (1 - q)))

    near(sqrt(2 / (pi * 400)), 0.0399, 4)
    near(level(p), 0.029, 3)
    # exact expectation from the binomial distribution agrees with the normal approximation
    exact = sum(
        wi * np.sum(stats.binom.pmf(np.arange(ni + 1), ni, pi_) * abs(np.arange(ni + 1) / ni - pi_))
        for wi, ni, pi_ in zip(w, n, p)
    )
    near(exact, 0.029, 3)
    near(-0.10 / sqrt(0.16 / 160), -3.2, 1)
    near(ece / level(p), 2.4, 1)
    z = np.log(p / (1 - p))
    assert z == pytest.approx([-log(4), 0, log(4)])

    def loss(beta):
        return np.sum(n * np.logaddexp(0, beta * z) - beta * z * k)

    beta = optimize.minimize_scalar(loss, bounds=(0.01, 5), method="bounded", options={"xatol": 1e-9}).x
    assert beta == pytest.approx(log(0.725 / 0.275) / log(4), abs=1e-5)
    near(beta, 0.699, 3)
    near(1 / beta, 1.43, 2)
    q = 1 / (1 + np.exp(-beta * z))
    assert q == pytest.approx([0.275, 0.5, 0.725], abs=1e-5)
    assert np.sum(z * (k - n * q)) == pytest.approx(0, abs=1e-2)
    near(np.sum(w * abs(f - q)), 0.030, 3)
    assert level(q) == pytest.approx(0.030, abs=0.002)  # "about what a calibrated classifier would score"


def test_q3():
    sun = [0.04, 0.06, 0.09, 0.11, 0.13, 0.16, 0.20, 0.24, 0.35]
    shade = [0.18, 0.42, 0.55]
    w_sun, w_shade = 0.5 / 0.75, 0.5 / 0.25
    assert (w_sun, w_shade) == pytest.approx((2 / 3, 2))
    s = np.array(sun + shade)
    w = np.array([w_sun] * 9 + [w_shade] * 3)
    order = np.argsort(s)
    s, w = s[order], w[order]
    assert w.sum() == pytest.approx(12) and w.sum() ** 2 / np.sum(w**2) == pytest.approx(9)
    k = ceil(13 * 0.75)
    assert k == 10 and s[k - 1] == 0.35
    cum = dict(zip(s, np.cumsum(w)))
    assert (cum[0.35], cum[0.42], cum[0.55]) == pytest.approx((8, 10, 12))

    def quantile(w_test, alpha):
        need = (1 - alpha) * (w.sum() + w_test)
        hit = np.nonzero(np.cumsum(w) >= need - 1e-12)[0]
        return need, (s[hit[0]] if hit.size else np.inf)

    assert quantile(w_sun, 0.25) == pytest.approx((9.5, 0.42))
    assert quantile(w_shade, 0.25) == pytest.approx((10.5, 0.55))
    need, q = quantile(w_shade, 0.1)
    assert need == pytest.approx(12.6) and np.isinf(q)
    near(2 / 14, 0.14, 2)
    a, b = Phi((0.411 - 0.23) / 0.25), Phi(-(0.411 + 0.23) / 0.25)
    near(a, 0.765, 3)
    near(b, 0.005, 3)
    near(a - b, 0.76, 2)
    near(2 * Phi(0.411 / 0.25) - 1, 0.90, 2)


def test_q4():
    f, g = np.array([1.10, 1.22, 1.34, 1.46]), 1.50
    sq = (f - g) ** 2
    assert sq == pytest.approx([0.1600, 0.0784, 0.0256, 0.0016])
    amb = np.mean((f - f.mean()) ** 2)
    assert f.mean() == pytest.approx(1.28) and sq.mean() == pytest.approx(0.0664) and amb == pytest.approx(0.0180)
    assert (f.mean() - g) ** 2 == pytest.approx(0.0484) == sq.mean() - amb
    b2, vd, vi = 0.0016, 0.0049, 0.0020

    def rmse(m):
        return sqrt(b2 + vd + vi / m)

    assert [rmse(1) ** 2, rmse(4) ** 2, b2 + vd] == pytest.approx([0.0085, 0.0070, 0.0065])
    near(rmse(1), 0.092, 3)
    near(rmse(4), 0.084, 3)
    near(sqrt(b2 + vd), 0.081, 3)
    near(sqrt(vi), 0.045, 3)
    near(sqrt(vi) / rmse(4), 0.53, 2)
    near(rmse(40), 0.081, 3)
    near(1 - rmse(40) / rmse(4), 0.03, 2)
    # the decomposition by simulation
    rng = np.random.default_rng(1)
    n = 200_000
    members = g + sqrt(b2) + sqrt(vd) * rng.normal(size=(n, 1)) + sqrt(vi) * rng.normal(size=(n, 4))
    assert np.mean((members.mean(1) - g) ** 2) == pytest.approx(0.0070, rel=0.02)
    assert np.mean(members.var(1, ddof=1)) == pytest.approx(vi, rel=0.02)


def test_q5():
    st, b = 0.10, 0.30

    def expected_loss(mu, s):  # truth m = 0
        return 0.5 * s + 0.5 * (st**2 + mu**2) * exp(-s)

    s_eq = log(st**2 + b**2)
    assert exp(s_eq) == pytest.approx(0.10)
    h = 1e-5
    assert (expected_loss(b, s_eq + h) - expected_loss(b, s_eq - h)) / (2 * h) == pytest.approx(0, abs=1e-8)
    for misfit, nll, beta1 in [(0.30, 3.0, 0.30), (0.10, 5.0, 0.10)]:
        s = log(st**2 + misfit**2)
        pull = (expected_loss(misfit + h, s) - expected_loss(misfit - h, s)) / (2 * h)
        assert pull == pytest.approx(nll) and pull * exp(s) == pytest.approx(beta1)
    assert st**2 + 0.10**2 == pytest.approx(0.02)
    d = 0.02 * np.array([1, 1, 0, -1, -1]) * sqrt(5 / 4)
    bm = 0.30 + d
    assert d.mean() == pytest.approx(0) and bm.var() == pytest.approx(0.0004)
    aleatoric = np.mean(st**2 + bm**2)
    assert aleatoric == pytest.approx(0.1004)
    near(st**2 / aleatoric, 0.10, 2)


def q6_budget():
    J = np.array([1, -D]) / (1 - D)
    x = np.array([L_IN, L_OUT])
    noise, band = np.diag((0.004 * x) ** 2), np.diag((0.001 * x) ** 2)
    common = 0.015**2 * np.outer(x, x)
    return J, x, noise, band, common


def test_q6_propagation():
    J, x, noise, band, common = q6_budget()
    near(J[0] * x[0], 78.98, 2)
    near(J[1] * x[1], -77.78, 2)
    assert J @ x == pytest.approx(F)
    near(hypot(*(J * x)), 110.84, 2)

    def u(S):
        return sqrt(J @ S @ J)

    near(u(noise), 0.443, 3)
    near(u(band), 0.111, 3)
    near(u(common), 0.018, 3)
    near(u(noise + band + common), 0.457, 3)
    near(u(np.diag(np.diag(common))), 1.663, 3)
    wrong, right = u(band + np.diag(np.diag(common))), u(band + common)
    near(wrong, 1.67, 2)
    near(right, 0.112, 3)
    near(wrong / right, 15, 0)
    plot, naive = u(noise / 400 + band + common), u(noise + band + common) / 20
    near(plot, 0.114, 3)
    near(naive, 0.023, 3)
    near(plot / naive, 5.0, 1)


def test_q6_displacement_and_choice():
    J, _, noise, band, common = q6_budget()
    grad = 0.04 * REFL
    near(grad, 2.01, 2)
    shift = grad * 0.06 / (1 - D)
    near(shift, 0.185, 3)
    assert J[0] ** 2 * (grad * 0.06) ** 2 == pytest.approx(shift**2)  # as a term of Sigma_11

    def u(S, extra):
        return sqrt(J @ S @ J + extra**2)

    def totals(n_pix, extra):
        S = noise / n_pix
        return (u(S + band + common, extra), u(S / 4 + band + common, extra),
                u(S + band + common, 0), u(S + 0.3**2 * band + common, extra))

    plot, pixel = totals(400, 0.05), totals(1, shift)
    for got, want in zip(plot + pixel, (0.125, 0.123, 0.114, 0.066, 0.493, 0.310, 0.457, 0.482)):
        near(got, want, 3)
    assert min(plot) == plot[3] and min(pixel) == pixel[1]
    text = (HERE / "solutions/sample_gate_solutions.md").read_text()
    table = [float(v) for row in re.findall(r"^\| [a-z][^|]*\| ([\d.]+) \| ([\d.]+) \|$", text, re.M) for v in row]
    assert table == [0.125, 0.493, 0.123, 0.310, 0.114, 0.457, 0.066, 0.482]


def test_q6_derivation_on_a_network():
    rng = np.random.default_rng(2)
    W, c, v = rng.normal(size=(3, 2)), rng.normal(size=3), rng.normal(size=3)
    x = np.array([0.3, -0.2])
    S = 1e-4 * np.array([[1.0, 0.8], [0.8, 1.0]])
    J = v @ np.diag(1 - np.tanh(W @ x + c) ** 2) @ W
    X = rng.multivariate_normal(x, S, size=200_000)
    sampled = np.var(np.tanh(X @ W.T + c) @ v)
    assert sampled == pytest.approx(J @ S @ J, rel=0.03)


def test_diagnostic():
    near(stats.lognorm(s=0.5).pdf(1.0), 0.798, 3)
    h = 1e-5
    score = (stats.norm(2, 0.5).logpdf(3 + h) - stats.norm(2, 0.5).logpdf(3 - h)) / (2 * h)
    assert score == pytest.approx(-4, abs=1e-5)
    assert 1 + 0.36 / (0.36 + 0.64) * (2 - 1) == pytest.approx(1.36) == 2 + 0.64 * -1
    near(2 / e, 0.736, 3)
    assert 0.6**2 / 2 == pytest.approx(0.18)
    near(0.18 * (1 - exp(-2)), 0.156, 3)
    sd = sqrt(1000 * 0.1 * 0.9)
    near(sd, 9.5, 1)
    near(60 / sd, 6.3, 1)
    assert hypot(0.03, 0.04) / 2 == pytest.approx(0.025)
    near(hypot(0.03 / 10, 0.04) / 2, 0.020, 3)
    assert 1 - 0.8**2 / 1.25 == pytest.approx(0.488)
    H = stats.entropy([0.9, 0.1])
    near(log(2), 0.693, 3)
    near(H, 0.325, 3)
    near(log(2) - H, 0.368, 3)
    near(0.5 * log(1 + 0.04 / 0.01), 0.80, 2)
    y = np.array([1, 2, 2, 4, 6])
    assert y.mean() == 3 and y.var() == pytest.approx(3.2) and sqrt(y.var() / 5) == pytest.approx(0.80)
    near(sqrt(y.var() / 6), 0.73, 2)
    w = np.random.default_rng(3).dirichlet(np.ones(5), size=200_000)
    assert np.std(w @ y) == pytest.approx(0.7303, rel=0.01)


def test_ornstein_uhlenbeck():
    rng = np.random.default_rng(4)
    x, dt = np.full(50_000, 2.0), 0.002
    for _ in range(500):
        x = x - x * dt + 0.6 * sqrt(dt) * rng.normal(size=x.size)
    assert x.mean() == pytest.approx(2 / e, abs=0.01) and x.var() == pytest.approx(0.1556, rel=0.03)


def parts_g_h():
    course = yaml.safe_load((ROOT / "course.yaml").read_text())
    semesters = course["semesters"] if "semesters" in course else course
    parts = [p for s in semesters for p in s["parts"]]
    weeks = {p["name"][:6]: [str(w["id"]) for w in p["weeks"]] for p in parts if p["name"]}
    return weeks["Part G"] + weeks["Part H"], weeks["Part I"]


def test_paper_rubric_and_pool_are_consistent():
    weeks, part_i = parts_g_h()
    assert weeks == [f"2.{k}" for k in range(8, 15)] + [f"3.{k}" for k in range(1, 10)] and part_i[0] == "3.10"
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
    weeks, _ = parts_g_h()
    brief = (HERE / "brief.md").read_text()
    table = brief.split("**Rotation.**")[1].split("After a failed paper")[0]
    rows = re.findall(r"^\| ([1-4])(?: \(sample\))? \| (.*?) \| (.*?) \| (.*?) \| (.*?) \|$", table, re.M)
    rows = [r[1:] for r in rows]
    assert len(rows) == 4
    named = [c for r in rows for c in r if re.fullmatch(r"\d\.\d+", c)]
    core = {"2.11", "3.2", "3.5"}
    assert len(named) == 13 and set(named) | core == set(weeks) and not set(named) & core
    header = (HERE / "sample_gate.md").read_text().split("Weeks ")[1].split(". Write")[0]
    assert set(re.findall(r"\d\.\d+", header)) == set(rows[0]) | core


def test_repair_table_points_to_things_that_exist():
    weeks, _ = parts_g_h()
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
