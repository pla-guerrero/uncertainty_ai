"""Every number in solutions/sample_gate_solutions.md and the diagnostic answers, recomputed."""
import re
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
Phi, q = stats.norm.cdf, stats.norm.ppf
E_OUT, D, R, F = 1100.0, 0.45, 0.35, 1.8
L_IN, L_OUT = R * D * E_OUT / pi + F, R * E_OUT / pi + F


def near(x, text_value, digits):
    """x rounds to the value printed in the text (half a unit in the last digit)."""
    assert x == pytest.approx(text_value, abs=0.5001 * 10**-digits)


def test_scene():
    near(L_IN, 56.95, 2)
    near(L_OUT, 124.35, 2)
    assert (L_IN - D * L_OUT) / (1 - D) == pytest.approx(F)


def test_q1():
    L, s = np.array([50.0, 110.0, 170.0]), 48.0
    X = np.column_stack([np.ones(3), L - 110])
    V = np.linalg.inv(X.T @ X / s**2 + np.diag([0, 1 / 0.4**2]))  # full two-parameter posterior
    assert V[0, 1] == pytest.approx(0) and np.sum((L - 110) ** 2) == 7200
    assert 7200 / s**2 == pytest.approx(3.125) and 1 / V[1, 1] == pytest.approx(9.375)
    near(1 / sqrt(3.125), 0.566, 3)
    near(sqrt(V[1, 1]), 0.327, 3)

    def mean(slope):
        y = 5000 + slope * (L - 110)
        return (V @ (X.T @ y / s**2 + np.array([0, 310 / 0.16])))[1]

    assert mean(311.5) == pytest.approx(310.5) and mean(313.0) == pytest.approx(311.0)
    assert 6.25 / 9.375 == pytest.approx(2 / 3)
    x = np.array([1.0, 90.0])
    assert (s**2, V[0, 0], 90**2 * V[1, 1]) == pytest.approx((2304, 768, 864))
    assert s**2 + x @ V @ x == pytest.approx(3936)
    near(sqrt(3936), 62.7, 1)
    assert 0.16 + 1 / 3.125 == pytest.approx(0.48)
    near(sqrt(0.48), 0.693, 3)
    near(3.0 / sqrt(0.48), 4.3, 1)


def test_q2():
    p = Phi((1.2 - 1.4) / 0.5)
    near(p, 0.345, 3)
    near(1 - p, 0.655, 3)
    near(4 * p, 1.378, 3)
    assert p < 0.5 and 4 * 0.2 == pytest.approx(1 - 0.2)
    evpi = min(1 - p, 4 * p)
    assert 0.3 < evpi < 0.7
    near(-q(0.25), 0.674, 3)
    near(1.4 + 0.5 * q(0.25), 1.06, 2)
    # brute force: the asymmetric loss is smallest at the quartile
    f = stats.norm(1.4, 0.5).ppf((np.arange(20_000) + 0.5) / 20_000)
    a = np.linspace(0.8, 1.6, 801)
    loss = [np.mean(np.where(f > t, f - t, 3 * (t - f))) for t in a]
    assert a[int(np.argmin(loss))] == pytest.approx(1.063, abs=0.003)


def test_q3():
    P = 0.002
    assert P * 20_000 == pytest.approx(40)
    near(sqrt((1 - P) / (P * 20_000)), 0.158, 3)
    assert (1 - P) / (P * 0.05**2) == pytest.approx(199_600)
    assert 4 * 1500 / 30 == 200
    near(0.60 / sqrt(200), 0.042, 3)
    assert (0.60 / 0.01) ** 2 == pytest.approx(3600) and 3600 * 30 == 108_000
    # detailed balance on a small discrete target with an asymmetric proposal
    rng = np.random.default_rng(0)
    target, prop = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5), size=5)
    flow = target[:, None] * prop
    kernel_flow = flow * np.minimum(1, flow.T / flow)
    assert np.allclose(kernel_flow, kernel_flow.T)
    assert np.allclose(kernel_flow, np.minimum(flow, flow.T))


def test_q4():
    def parts(side, rho, c=0.04):
        return np.array([0.45 / side, 0.20 * sqrt(rho), c])

    def total(p):
        return float(np.sqrt(np.sum(p**2)))

    a = parts(30, 0.090)
    assert a == pytest.approx([0.0150, 0.0600, 0.0400])
    near(total(a), 0.0737, 4)
    pixel = sqrt(0.45**2 + 0.20**2 + 0.04**2)
    near(pixel, 0.494, 3)
    near(pixel / 30, 0.0165, 4)
    near(total(a) / (pixel / 30), 4.5, 1)
    b = parts(60, 0.025)
    near(b[0], 0.0075, 4)
    near(b[1], 0.0316, 4)
    near(total(b), 0.0515, 4)
    near(total(parts(30, 0.090, 0.02)), 0.0650, 4)
    assert total(b) < total(parts(30, 0.090, 0.02)) and a[1] == max(a)
    near(sqrt(2) * sqrt(a[0] ** 2 + a[1] ** 2), 0.0875, 4)


def test_q5():
    a, b, c = 0.24, 0.10, 0.16
    V1, V2, V23 = a * a, b * b, c * c
    V = V1 + V2 + V23
    assert (V1, V2, V23, V) == pytest.approx((0.0576, 0.0100, 0.0256, 0.0932))
    S, T = (V1 / V, V2 / V, 0), (V1 / V, (V2 + V23) / V, V23 / V)
    for got, want in zip(S + T, (0.618, 0.107, 0, 0.618, 0.382, 0.275)):
        near(got, want, 3)
    # exact second moment by Gauss-Hermite quadrature, independent of the decomposition
    x, w = np.polynomial.hermite_e.hermegauss(5)
    w = w / w.sum()
    z1, z2, z3 = np.meshgrid(x, x, x, indexing="ij")
    W = w[:, None, None] * w[None, :, None] * w[None, None, :]
    y = a * z1 + b * z2 + c * z2 * z3
    assert np.sum(W * y) == pytest.approx(0, abs=1e-12) and np.sum(W * y**2) == pytest.approx(V)
    assert V1 + V2 == pytest.approx(0.0676)
    near(sqrt(V1 + V2), 0.260, 3)
    near(sqrt(V), 0.305, 3)
    near(V23 / V, 0.27, 2)

    def given(z):
        return V1 + (b + c * z) ** 2

    assert np.sum(w * given(x)) == pytest.approx(V)
    near(sqrt(given(1)), 0.354, 3)
    near(sqrt(given(-1)), 0.247, 3)
    assert 0.75 * V1 == pytest.approx(0.0432)
    near(0.75 * V1 / V, 0.46, 2)
    near(sqrt(V - 0.75 * V1), 0.224, 3)


def test_q6():
    Sa = 0.8**2

    def oe(n, rel_u_d):
        s2 = 0.40**2 / n
        A = Sa / (Sa + s2)
        return A, sqrt(A * s2), A * abs(F - L_OUT) / (1 - D) * rel_u_d * D

    A, sd, model = oe(1, 0.003)
    assert A == pytest.approx(0.80) and sd**2 == pytest.approx(0.128)
    near(sd, 0.358, 3)
    assert (A - 1) * (F - 1.2) == pytest.approx(-0.12) and A * 0.40 == pytest.approx(0.32)
    assert (0.2 * 0.8) ** 2 + 0.32**2 == pytest.approx(sd**2)  # S_s + S_m = S_hat over the prior
    near((F - L_OUT) / (1 - D), -222.8, 1)
    assert 0.003 * D == pytest.approx(0.00135)
    near(model / A, 0.301, 3)
    near(model, 0.241, 3)
    A16, sd16, m16 = oe(16, 0.003)
    near(A16, 0.985, 3)
    near(sd16, 0.099, 3)
    near(m16, 0.296, 3)
    near(sqrt(sd16**2 + m16**2), 0.312, 3)
    _, sd64, m64 = oe(64, 0.003)
    near(sd64, 0.050, 3)
    near(m64, 0.300, 3)
    near(sqrt(sd64**2 + m64**2), 0.304, 3)
    _, sdr, mr = oe(16, 0.001)
    near(mr, 0.099, 3)
    near(sqrt(sdr**2 + mr**2), 0.140, 3)
    # the sensitivity by finite difference at fixed radiances, and the exact fit with a wrong depth
    h = 1e-6
    fd = ((L_IN - (D + h) * L_OUT) / (1 - D - h) - F) / h
    assert fd == pytest.approx((F - L_OUT) / (1 - D), rel=1e-4)
    d2 = D * 1.003
    F2 = (L_IN - d2 * L_OUT) / (1 - d2)
    r2 = pi * (L_OUT - F2) / E_OUT
    assert r2 * d2 * E_OUT / pi + F2 == pytest.approx(L_IN) and abs(F2 - F) > 0.29


def test_diagnostic():
    sd = sqrt(300 * 0.7 * 0.3)
    near(sd, 7.94, 2)
    near((186 - 210) / sd, -3.02, 2)
    assert 186 / 300 == pytest.approx(0.62)
    pit = stats.norm.cdf(2 * stats.norm.ppf((np.arange(10_000) + 0.5) / 10_000))
    h = np.histogram(pit, bins=10, range=(0, 1))[0]
    assert h[0] > 1000 < h[-1] and np.all(np.diff(h[:5]) <= 0)
    near(q(0.9), 1.282, 3)
    near(2 + 0.5 * q(0.9), 2.64, 2)
    beta = stats.beta(90, 10)
    assert beta.mean() == pytest.approx(0.90) and beta.std() == pytest.approx(sqrt(0.9 * 0.1 / 101))
    near(beta.std(), 0.030, 3)
    near(sqrt(2 / pi) * sqrt(0.25 / 100), 0.040, 3)
    w = (0.5 / 0.8, 0.5 / 0.2)
    assert w == pytest.approx((0.625, 2.5))
    assert 0.8 * 0.05 + 0.2 * 0.20 == pytest.approx(0.08)
    assert 0.8 * w[0] * 0.05 + 0.2 * w[1] * 0.20 == pytest.approx(0.125)
    assert 9 / (9 + 1) == pytest.approx(0.9)


def test_rank_of_tenth_score():
    z = np.random.default_rng(1).normal(size=(200_000, 10))
    hit = np.mean(z[:, 9] <= np.sort(z[:, :9], axis=1)[:, 7])
    assert hit == pytest.approx(0.8, abs=5 * sqrt(0.16 / 200_000))


def test_paper_rubric_and_pool_are_consistent():
    paper = [int(p) for p in re.findall(r"^\*\*\d\. \((\d+) points\)", (HERE / "sample_gate.md").read_text(), re.M)]
    rubric = re.findall(r"^\| (\d) \| (\d+) \| (.*) \|$", (HERE / "solutions/rubric.md").read_text(), re.M)[:6]
    brief = (HERE / "brief.md").read_text()
    spec = [int(p) for p in re.findall(r"^\| \d \| (?:always|one of).*\| (\d+) \|$", brief, re.M)]
    assert paper == [8, 8, 7, 8, 7, 12] == spec == [int(r[1]) for r in rubric] and sum(paper) == 50
    for _, total, text in rubric:
        assert sum(int(k) for k in re.findall(r"\((\d)\)", text)) == int(total)
    pool = re.findall(r"^(\d+)\. (?:\[([\d.]+)\])?", brief, re.M)
    assert [int(n) for n, _ in pool] == list(range(1, 26)) and pool[-1][1] == ""
    weeks = {f"1.{k}" for k in range(9, 15)} | {f"2.{k}" for k in range(1, 8)}
    assert {w for _, w in pool[:-1]} == weeks
