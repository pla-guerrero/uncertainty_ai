"""Every number in solutions/sample_gate_solutions.md and the diagnostic answers, recomputed."""
import re
from math import acos, ceil, floor, hypot, pi, radians, sqrt
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import integrate, optimize, stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
Phi, phi, z = stats.norm.cdf, stats.norm.pdf, stats.norm.ppf
SOLUTIONS = (HERE / "solutions/sample_gate_solutions.md").read_text()


def near(x, text_value, digits):
    """x rounds to the value printed in the text (half a unit in the last digit)."""
    assert x == pytest.approx(text_value, abs=0.5001 * 10**-digits)


def rank(n, alpha):
    return ceil(round((n + 1) * (1 - alpha), 9))


# ---------------------------------------------------------------- Question 1

def hat(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def exp_se3(xi):
    """Closed form of notes 5.1, section 3; twist (rho, theta)."""
    rho, th = np.array(xi[:3]), np.array(xi[3:])
    t, K = np.linalg.norm(th), hat(th)
    R = np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t**2 * K @ K
    Jl = np.eye(3) + (1 - np.cos(t)) / t**2 * K + (t - np.sin(t)) / t**3 * K @ K
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, Jl @ rho
    return T


def adjoint(T):
    A = np.zeros((6, 6))
    A[:3, :3] = A[3:, 3:] = T[:3, :3]
    A[:3, 3:] = hat(T[:3, 3]) @ T[:3, :3]
    return A


def test_q1_compounding():
    T1, T2 = exp_se3([1, 2, 3, 0.2, -0.4, 0.7]), exp_se3([-2, 0.5, 1, 0.9, 0.1, -0.3])
    x1, x2 = np.array([2, -1, 3, 1, 2, -2]) * 1e-4, np.array([-1, 2, 1, -2, 1, 1]) * 1e-4
    A = adjoint(np.linalg.inv(T2))
    assert np.linalg.inv(T2) @ exp_se3(x1) @ T2 == pytest.approx(exp_se3(A @ x1), abs=1e-12)  # exact step
    true = T1 @ exp_se3(x1) @ T2 @ exp_se3(x2)
    gap = np.abs(true - T1 @ T2 @ exp_se3(A @ x1 + x2)).max()
    assert gap < 1e-2 * np.abs(true - T1 @ T2).max()  # errors of 1e-4: only second order is lost


def ground(dp, th, r=(15 / 40, 0, -1), h=40.0):
    """Exact intersection of the perturbed ray with the ground, R = I."""
    R = exp_se3(np.r_[0, 0, 0, th])[:3, :3]
    p, d = np.array([0, 0, h]) + dp, R @ np.array(r, float)
    return (p - p[2] / d[2] * d)[:2]


def ground_jacobian(r):
    e, J = 1e-6, np.zeros((2, 6))
    for k in range(6):
        d = np.full(6, 1e-12)
        d[k] = e
        J[:, k] = (ground(d[:3], d[3:], r) - ground(-d[:3], -d[3:], r)) / (2 * e)
    return J


def test_q1_ground_point():
    J = ground_jacobian((15 / 40, 0, -1))
    f = 15 / 40
    assert J == pytest.approx(np.array([[1, 0, f, 0, -40 * (1 + f**2), 0], [0, 1, 0, 40, 0, 15]]), abs=1e-4)
    near(1000 * radians(0.4), 6.98, 2)
    near(1000 * radians(1.0), 17.5, 1)
    s = np.array([0.03] * 3 + [radians(0.4)] * 2 + [radians(1.0)])
    along, across = np.sqrt((J**2) @ s**2)
    near(along, 0.320, 3)
    near(across, 0.384, 3)
    near(hypot(0.03, f * 0.03), 0.032, 3)
    near(40 * (1 + f**2) * s[3], 0.319, 3)
    near(40 * s[3], 0.279, 3)
    near(15 * s[5], 0.262, 3)
    tilt = 0.06 / 9.81
    near(1000 * tilt, 6.1, 1)
    near(np.degrees(tilt), 0.35, 2)
    near(40 * tilt, 0.245, 3)


def test_q1_offset_in_nees_and_nis():
    assert 3 + (0.05 / 0.02) ** 2 == pytest.approx(9.25)

    def run(offset):  # one axis, constant position plus random walk, started at the first fix
        g = np.random.default_rng(0)
        x = np.cumsum(g.normal(0, 0.01, 200))
        y = x + offset + g.normal(0, 0.03, 200)
        m, P, nis = y[0], 0.03**2, []
        for k in range(1, 200):
            P += 0.01**2
            S = P + 0.03**2
            nis.append((y[k] - m) ** 2 / S)
            m, P = m + P / S * (y[k] - m), P - P**2 / S
        return m - x[-1], np.array(nis)

    (e0, n0), (e1, n1) = run(0.0), run(0.05)
    assert n1 == pytest.approx(n0) and e1 - e0 == pytest.approx(0.05)


# ---------------------------------------------------------------- Question 2

def test_q2_filter():
    k = rank(39, 0.10)
    assert k == 36
    largest = [3.4, 2.8, 2.5, 1.9, 1.6]
    lam = largest[39 - k]
    assert lam == 1.9 and [v for v in (4.2, 2.5, 1.9, 1.7, -0.6) if v > lam] == [4.2, 2.5]
    assert 0.10 / (1 - 1 / 5) == pytest.approx(0.125)
    assert min(n for n in range(1, 100) if rank(n, 0.04) <= n) == 24
    near(0.10 / 0.75, 0.133, 3)
    S = np.random.default_rng(1).normal(size=(40_000, 40))
    hit = S[:, -1] <= np.sort(S[:, :39], axis=1)[:, k - 1]
    assert hit.mean() == pytest.approx(0.9, abs=0.006)


def test_q2_fifteen_steps():
    near(0.97**15, 0.633, 3)
    assert 1 - 15 * 0.03 == pytest.approx(0.55)
    assert 0.8 * 0.01 + 0.2 * 0.11 == pytest.approx(0.03)
    mixed = 0.8 * 0.99**15 + 0.2 * 0.89**15
    near(mixed, 0.723, 3)
    assert 0.55 < 0.97**15 < mixed < 0.97


# ---------------------------------------------------------------- Question 3

LAM = np.array([[1 / 16 + 1 / 9, 0, -1 / 9], [0, 1 / 16 + 1 / 9, -1 / 9], [-1 / 9, -1 / 9, 2 / 9]])


def test_q3_two_cameras():
    J = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -1], [0, 1, -1]], float)
    Wt = np.diag([1 / 16, 1 / 16, 1 / 9, 1 / 9])
    assert J.T @ Wt @ J == pytest.approx(LAM)
    S = LAM[:2, :2] - np.outer(LAM[:2, 2], LAM[:2, 2]) / LAM[2, 2]
    assert S * 144 == pytest.approx(np.array([[17, -8], [-8, 17]]))
    assert S[0, 1] == pytest.approx(-1 / 18) and S[0, 0] == pytest.approx(1 / 16 + 1 / 18)
    C = np.linalg.inv(LAM)
    assert np.linalg.inv(S) == pytest.approx(C[:2, :2])
    assert C[0, 0] == pytest.approx(144 * 17 / 225)
    near(sqrt(C[0, 0]), 3.30, 2)
    assert C[2, 2] == pytest.approx(25 / 2)
    near(sqrt(C[2, 2]), 3.54, 2)
    near(1 / sqrt(LAM[2, 2]), 2.12, 2)
    near(sqrt(C[2, 2] * LAM[2, 2]), 1.67, 2)
    shift = C @ J.T @ Wt @ np.array([5, 5, 0, 0])  # both GNSS heights 5 cm too high
    assert shift == pytest.approx([5, 5, 5])
    assert np.array([5, 5, 0, 0]) - J @ shift == pytest.approx(np.zeros(4))


def test_q3_base_and_height():
    B = 5.0 * np.arange(4)
    ss = np.sum((B - B.mean()) ** 2)
    assert ss == pytest.approx(125) == 2 * (7.5**2 + 2.5**2)
    near(0.3 / 2000 * 40**2 / sqrt(ss), 0.0215, 4)
    # the same from the Jacobian of x = f(X - B)/Z and y = f Y / Z at X = 6, Y = 2
    J = np.array([[2000 / 40, 0, -2000 * (6 - b) / 1600] for b in B] + [[0, 2000 / 40, -2000 * 2 / 1600]] * 4)
    near(0.3 * sqrt(np.linalg.inv(J.T @ J)[2, 2]), 0.0215, 4)


# ---------------------------------------------------------------- Question 4

def test_q4_clusters():
    sb, sw, m, G = 0.03, 0.15, 50, 8
    s2 = sb**2 + sw**2
    rho = sb**2 / s2
    assert s2 == pytest.approx(0.0234) and sw**2 == pytest.approx(0.0225)
    near(rho, 0.038, 3)
    near(rho, 0.0385, 4)
    de = 1 + (m - 1) * rho
    near(de, 2.88, 2)
    naive, se = sqrt(s2 / (G * m)), sqrt(s2 / (G * m) * de)
    near(naive, 0.0076, 4)
    near(se, 0.0130, 4)
    assert se**2 == pytest.approx((sb**2 + sw**2 / m) / G)
    cov = s2 * ((1 - rho) * np.eye(m) + rho)
    assert cov.sum() / m**2 / G == pytest.approx(se**2)  # covariance of one cluster, summed
    tq = stats.t.ppf(0.975, G - 1)
    near(tq, 2.365, 3)
    near(tq * se, 0.031, 3)
    near(0.03 / naive, 3.9, 1)
    near(0.03 / se, 2.31, 2)
    near(2 * stats.t.sf(0.03 / se, G - 1), 0.054, 3)
    assert -0.061 < -0.03 - tq * se < -0.060 and 0 < -0.03 + tq * se < 0.001
    factor = (z(0.975) + z(0.80)) ** 2
    near(factor, 7.85, 2)
    flights = factor * (sb**2 + sw**2 / m) / 0.03**2
    near(flights, 11.8, 1)
    assert ceil(flights) == 12 and ceil(factor * sb**2 / 0.03**2) == 8

    def power(g):
        nc, c = 0.03 / sqrt((sb**2 + sw**2 / m) / g), stats.t.ppf(0.975, g - 1)
        return stats.nct.sf(c, g - 1, nc) + stats.nct.cdf(-c, g - 1, nc)

    assert next(g for g in range(3, 40) if power(g) >= 0.8) == 14


def test_q4_nees():
    assert stats.chi2.var(6) == 12
    naive = sqrt(12 / 2400)
    near(naive, 0.071, 3)
    near(0.9 / naive, 12.7, 1)
    de = 1 + 299 * 0.4
    assert de == pytest.approx(120.6)
    near(2400 / de, 20, 0)
    se = naive * sqrt(de)
    near(se, 0.78, 2)
    near(0.9 / se, 1.16, 2)
    near(6 - 1.96 * se, 4.5, 1)
    near(6 + 1.96 * se, 7.5, 1)
    assert 6 / 0.75 == pytest.approx(8.0)
    near(se * 8 / 6, 1.0, 1)
    assert (8 - 6.9) / (se * 8 / 6) < 1.96


# ---------------------------------------------------------------- Question 5

def test_q5_margins():
    sig = 0.25
    near(z(0.98), 2.054, 3)
    near(z(0.998), 2.878, 3)
    near(z(0.98) * sig, 0.51, 2)
    assert sqrt(0.98 / 0.02) == pytest.approx(7) and 7 * sig == 1.75
    near(z(0.998) * sig, 0.72, 2)
    wide = sqrt(0.998 / 0.002)
    near(wide, 22.3, 1)
    near(wide * sig, 5.58, 2)
    t = 1.75
    best = optimize.minimize_scalar(lambda s: (sig**2 + s**2) / (t + s) ** 2, bounds=(0, 5), method="bounded")
    assert best.x == pytest.approx(sig**2 / t, abs=1e-4) and best.fun == pytest.approx(0.02)
    assert 0.20 / sig == pytest.approx(0.8)
    near(1 - Phi(z(0.98) - 0.8), 0.105, 3)
    worst = 1 / (1 + 6.2**2)
    near(worst, 0.025, 3)
    assert worst > 0.02
    # the two-point distribution attains it
    k = 6.2
    p = 1 / (1 + k**2)
    assert p * k - (1 - p) / k == pytest.approx(0) and p * k**2 + (1 - p) / k**2 == pytest.approx(1)


def test_q5_flights():
    assert rank(49, 0.10) == 45
    near(1 - 0.05 ** (1 / 120), 0.025, 3)


# ---------------------------------------------------------------- Question 6

CFN, CFP, CD, ERR = 80.0, 20.0, 2.0, 0.15
VECTORS = {"leave": (0, -CFN), "irrigate": (-CFP, 0), "look": (-CD - ERR * CFP, -CD - ERR * CFN)}


def value(name, eta):
    return (1 - eta) * VECTORS[name][0] + eta * VECTORS[name][1]


def decide(eta):
    return max(value("leave", eta), value("irrigate", eta))


def after_look(eta, err=ERR):
    """Mean value of the best decision after the reading, from the belief update."""
    p = (1 - err) * eta + err * (1 - eta)
    return p * decide((1 - err) * eta / p) + (1 - p) * decide(err * eta / (1 - p))


def test_q6_range_and_vectors():
    lo = (CD + ERR * CFP) / ((1 - ERR) * CFN + ERR * CFP)
    hi = 1 - (CD + ERR * CFN) / ((1 - ERR) * CFP + ERR * CFN)
    assert lo == pytest.approx(5 / 71) and hi == pytest.approx(1 - 14 / 29)
    near(lo, 0.070, 3)
    near(hi, 0.517, 3)
    assert VECTORS["look"] == pytest.approx((-5, -14))
    grid = np.linspace(0.001, 0.999, 1999)
    best = [max(VECTORS, key=lambda a: value(a, e)) == "look" for e in grid]
    assert best == list((grid >= lo) & (grid <= hi))
    assert [value(a, 0.3) for a in ("leave", "irrigate", "look")] == pytest.approx([-24, -14, -7.7])
    assert after_look(0.3) - CD == pytest.approx(-7.7)
    assert after_look(0.3) - decide(0.3) == pytest.approx(8.3) and -7.7 + 14 == pytest.approx(6.3)
    ratio = 0.85 / 0.15
    near(ratio, 5.67, 2)
    near(0.25 / ratio, 0.044, 3)
    near(0.25 * ratio, 1.417, 3)
    a, b = [o / (1 + o) for o in (0.25 / ratio, 0.25 * ratio)]
    near(a, 0.042, 3)
    near(b, 0.586, 3)
    gross = np.array([after_look(e) - decide(e) for e in grid])
    assert np.array_equal(gross > 1e-9, (grid > a) & (grid < b))


def test_q6_qmdp():
    eta = 0.3
    known = 0.0  # with the state known the right decision costs nothing
    rated = {"hover": -1 + known, "look": -CD + known, "leave": value("leave", eta), "irrigate": value("irrigate", eta)}
    assert max(rated, key=rated.get) == "hover" and list(rated.values()) == pytest.approx([-1, -2, -24, -14])
    assert -1 + decide(eta) == pytest.approx(-15)
    assert -15 < decide(eta) < after_look(eta) - CD < after_look(eta, 0.0) - CD


def evsi(s, m=1.2, F0=1.1, b=100.0):
    u = abs(m - F0) / s
    return b * s * (phi(u) - u * Phi(-u))


def test_q6_what_to_buy():
    sr, sc, up = 0.15, 0.20, 0.05
    total = hypot(sr, sc)
    assert total == pytest.approx(0.25)
    # drops in variance from the joint precision of (F, C), flat prior on F
    def var_f(n, panel):
        L = np.array([[n / sr**2, n / sr**2], [n / sr**2, n / sr**2 + 1 / sc**2 + (1 / up**2 if panel else 0)]])
        return np.linalg.inv(L)[0, 0]

    flight, panel = sqrt(total**2 - var_f(2, False)), sqrt(total**2 - var_f(1, True))
    assert var_f(1, False) == pytest.approx(total**2)
    assert flight == pytest.approx(sr / sqrt(2)) and panel == pytest.approx(0.04 / sqrt(0.0425))
    believed = total / sqrt(2)
    rows = re.findall(r"^\| (?:second flight|panel).*= ([\d.]+)\$ \| ([\d.]+) \| \$([-+]\d+)\$ \|$", SOLUTIONS, re.M)
    assert len(rows) == 3
    price = [lambda n: 2 * n, lambda n: 2 * n, lambda n: 90]
    for (s_text, v_text, net), s, cost in zip(rows, (flight, believed, panel), price):
        near(s, float(s_text), 3)
        near(evsi(s), float(v_text), 2)
        near(60 * evsi(s) - cost(60), float(net), 0)
        quad = integrate.quad(lambda m1: 100 * (1.1 - m1) * phi((m1 - 1.2) / s) / s, 1.2 - 12 * s, 1.1)[0]
        assert quad == pytest.approx(evsi(s), rel=1e-6)
    assert evsi(flight) < 2 < evsi(believed) and evsi(panel) < 90
    assert floor(90 / evsi(panel)) + 1 == 25


# ---------------------------------------------------------------- Diagnostic

def test_diagnostic():
    near(1 / (1 + 1 / 0.64), 0.39, 2)
    K = np.array([[1, 0.6], [0.6, 1]])
    assert np.linalg.inv(np.linalg.inv(K) + np.diag([2, 0]))[1, 1] == pytest.approx(0.76)
    assert 1 / 0.25 == 4 and 4 / 1.25 == pytest.approx(3.2)
    assert 1 - 0.25 / 1.25 == pytest.approx(0.80)
    near(4 * (1 - 1.25 / 2.25), 1.78, 2)
    near(Phi(-0.3 / sqrt(0.04)), 0.067, 3)
    assert acos(sqrt(0.5)) / pi == pytest.approx(0.25)
    near(1 - 0.8**3, 0.488, 3)
    near(sqrt(0.25 / 25 + 0.15**2), 0.18, 2)
    se = 2.4 / sqrt(40)
    near(se, 0.38, 2)
    near(0.8 / se, 2.1, 1)
    near(7.85 * (2.4 / 0.5) ** 2, 180.9, 1)
    fields = 0.10 / sqrt(40)
    near(fields, 0.016, 3)
    near(0.06 / fields, 3.8, 1)
    binom = sqrt(0.9 * 0.1 / 4000)
    near(binom, 0.0047, 4)
    near(fields / binom, 3.3, 1)
    assert min(n for n in range(1, 99) if rank(n, 0.1) <= n) == 9 and rank(40, 0.1) == 37


# ---------------------------------------------------------------- Consistency of the documents

CORE = {"5.1", "4.13", "4.14"}


def parts_k_l():
    course = yaml.safe_load((ROOT / "course.yaml").read_text())
    parts = [p for s in course["semesters"] for p in s["parts"]]
    weeks = {p["name"][:6]: [str(w["id"]) for w in p["weeks"]] for p in parts if p["name"]}
    return weeks["Part K"] + weeks["Part L"]


def test_paper_rubric_and_pool_are_consistent():
    weeks = parts_k_l()
    assert weeks == [f"4.{k}" for k in range(10, 15)] + [f"5.{k}" for k in range(1, 9)]
    paper_text = (HERE / "sample_gate.md").read_text()
    paper = [int(p) for p in re.findall(r"^\*\*\d\. \((\d+) points\)", paper_text, re.M)]
    rubric = re.findall(r"^\| (\d) \| (\d+) \| (.*) \|$", (HERE / "solutions/rubric.md").read_text(), re.M)[:6]
    brief = (HERE / "brief.md").read_text()
    spec = [int(p) for p in re.findall(r"^\| \d \| (?:always|one of).*\| (\d+) \|$", brief, re.M)]
    assert paper == [8, 8, 7, 8, 7, 12] == spec == [int(r[1]) for r in rubric] and sum(paper) == 50
    for _, total, text in rubric:
        assert sum(int(k) for k in re.findall(r"\((\d)\)", text)) == int(total)
    pool = re.findall(r"^(\d+)\. (?:\[([\d.]+)\])?", brief.split("**Pool.**")[1].split("## 4.")[0], re.M)
    assert [int(n) for n, _ in pool] == list(range(1, 28)) and pool[-1][1] == ""
    assert sorted(w for _, w in pool[:-1]) == sorted(2 * weeks)


def test_rotation_covers_every_week():
    weeks = parts_k_l()
    brief = (HERE / "brief.md").read_text()
    table = brief.split("**Rotation.**")[1].split("After a failed paper")[0]
    rows = re.findall(r"^\| ([1-4])(?: \(sample\))? \| (.*?) \| (.*?) \| (.*?) \| (.*?) \|$", table, re.M)
    rows = [r[1:] for r in rows]
    assert len(rows) == 4
    named = [c for r in rows for c in r if re.fullmatch(r"\d\.\d+", c)]
    assert len(set(named)) == len(named) == 10 and set(named) | CORE == set(weeks) and not set(named) & CORE
    header = (HERE / "sample_gate.md").read_text().split("Weeks ")[1].split(". Write")[0]
    assert set(re.findall(r"\d\.\d+", header)) == set(rows[0]) | CORE


def test_repair_table_points_to_things_that_exist():
    brief = (HERE / "brief.md").read_text()
    rows = re.findall(r"^\| (\d\.\d+) \| (Derive .*) \|$", brief, re.M)
    assert [w for w, _ in rows] == parts_k_l()
    for week, text in rows:
        s, k = week.split(".")
        base = ROOT / ("block5" if s == "5" else f"semester{s}")
        folder = next(base.glob(f"{s}.{int(k):02d}_*"))
        notes, problems, lab = ((folder / n).read_text() for n in ("notes.md", "problems.md", "lab_master.py"))
        for n in re.findall(r"\d", text.split(";")[0]):
            assert re.search(rf"^## .*Result {n}:", notes, re.M), (week, n)
        for p in re.findall(r"P\d", text):
            assert re.search(rf"^### {p}\.", problems, re.M), (week, p)
        for a in re.findall(r"[AB]\d", text):
            assert re.search(rf"^# #+ {a}\.", lab, re.M), (week, a)


def test_sub_parts_are_separate_lines():
    """In Markdown a sub-part starts a new line only after a blank line or two trailing spaces."""
    for name in ("sample_gate.md", "solutions/sample_gate_solutions.md"):
        lines = (HERE / name).read_text().splitlines()
        for line in range(1, len(lines)):
            if re.match(r"\([b-d]\) ", lines[line]):
                assert lines[line - 1] == "" or lines[line - 1].endswith("  "), (name, line + 1)


def test_no_solutions_outside_the_solutions_folder():
    for path in HERE.glob("*.md"):
        text = path.read_text()
        assert "blacksquare" not in text, path.name
        for leaked in ("0.384", "9.25", "0.723", "3.54", "0.0215", "120.6", "0.105", "0.517", "0.586"):
            assert leaked not in text, (path.name, leaked)
