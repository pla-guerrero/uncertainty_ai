"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 2.5, recomputed."""
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy import optimize, stats

DT, QC, S_LOOK, REQ, RATE = 1.0 / 6.0, 4e-4, 0.05, 0.147, 0.09
K_STEPS, LOOKS = 121, np.arange(0, 121, 30)
H = np.array([[1.0, 0.0]])
P_INIT = np.diag([1.0, 0.05**2])


def trend(dt, qc=QC):
    return np.array([[1.0, dt], [0.0, 1.0]]), qc * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])


def covariances(qc=QC):
    """Predicted, filtered and smoothed covariances of the teaching flight (they do not depend on the data)."""
    F, Q = trend(DT, qc)
    P, Pp, Pf = P_INIT.copy(), [], []
    for k in range(K_STEPS):
        if k > 0:
            P = F @ P @ F.T + Q
        Pp.append(P)
        if k in LOOKS:
            gain = P @ H.T / (H @ P @ H.T + S_LOOK**2)
            P = P - gain @ H @ P
        Pf.append(P)
    Pp, Pf = np.array(Pp), np.array(Pf)
    Ps = Pf.copy()
    for k in range(K_STEPS - 2, -1, -1):
        G = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return Pp, Pf, Ps


def ess_fraction(P, s, v=0.0):
    return s * sqrt(2 * P + s**2) / (P + s**2) * exp(-v**2 * P / ((P + s**2) * (2 * P + s**2)))


def test_setting():
    assert REQ / RATE < 2, "one look expires within two minutes"
    assert sqrt(QC * 5) == pytest.approx(0.045, abs=0.0005)
    assert RATE * 5 == pytest.approx(0.45) and 0.45 / REQ == pytest.approx(3.06, abs=0.01)
    assert 0.556 / sqrt(120) == pytest.approx(0.05, abs=0.001)
    # Q of the local linear trend over a time tau is the integral of the white noise on the rate
    tau, n = 5.0, 5000
    F_small, Q_small = np.array([[1.0, tau / n], [0.0, 1.0]]), np.diag([0.0, QC * tau / n])
    Q = np.zeros((2, 2))
    for _ in range(n):
        Q = F_small @ Q @ F_small.T + Q_small
    assert Q == pytest.approx(trend(tau)[1], rel=2e-3)


def test_gain_form_equals_information_form():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    P_minus, m_minus = A @ A.T + np.eye(4), rng.standard_normal(4)
    Hm, B = rng.standard_normal((2, 4)), rng.standard_normal((2, 2))
    R, y = B @ B.T + 0.1 * np.eye(2), rng.standard_normal(2)
    S = Hm @ P_minus @ Hm.T + R
    gain = P_minus @ Hm.T @ np.linalg.inv(S)
    P_gain, m_gain = (np.eye(4) - gain @ Hm) @ P_minus, m_minus + gain @ (y - Hm @ m_minus)
    P_info = np.linalg.inv(np.linalg.inv(P_minus) + Hm.T @ np.linalg.inv(R) @ Hm)
    m_info = P_info @ (np.linalg.inv(P_minus) @ m_minus + Hm.T @ np.linalg.inv(R) @ y)
    assert P_gain == pytest.approx(P_info) and m_gain == pytest.approx(m_info)
    assert P_info @ Hm.T @ np.linalg.inv(R) == pytest.approx(gain), "K = P H' R^-1"
    joseph = (np.eye(4) - gain @ Hm) @ P_minus @ (np.eye(4) - gain @ Hm).T + gain @ R @ gain.T
    assert joseph == pytest.approx(P_info)


def test_recursive_regression_is_batch_regression():
    rng = np.random.default_rng(1)
    t = 2.0 * np.arange(11)
    X = np.column_stack([np.ones(11), t])
    y = 0.3 + RATE * t + S_LOOK * rng.standard_normal(11)
    m, P = np.zeros(2), np.diag([1.0, 0.2**2])
    V0_inv = np.linalg.inv(P)
    for x_row, y_k in zip(X, y):
        gain = P @ x_row / (x_row @ P @ x_row + S_LOOK**2)
        m, P = m + gain * (y_k - x_row @ m), P - np.outer(gain, x_row @ P)
    V = np.linalg.inv(V0_inv + X.T @ X / S_LOOK**2)
    assert P == pytest.approx(V, rel=1e-9) and m == pytest.approx(V @ (X.T @ y) / S_LOOK**2, rel=1e-9)


def test_worked_example():
    Pp, Pf, Ps = covariances()
    P = Pf[90]                                           # after the fourth look, at 15 minutes
    assert np.sqrt(np.diag(P)) == pytest.approx([0.0487, 0.0293], abs=0.00005)
    assert P[0, 1] / sqrt(P[0, 0] * P[1, 1]) == pytest.approx(0.357, abs=0.0005)
    assert (P[0, 0], P[0, 1], P[1, 1]) == pytest.approx((0.00237, 0.00051, 0.00086), abs=0.000005)
    tau = 5.0
    terms = np.array([P[0, 0], 2 * tau * P[0, 1], tau**2 * P[1, 1], QC * tau**3 / 3])
    assert terms == pytest.approx([0.00237, 0.00510, 0.02152, 0.01667], abs=0.000005)
    assert terms.sum() == pytest.approx(0.04565, abs=0.000005) and terms.sum() == pytest.approx(Pp[120, 0, 0])
    assert sqrt(terms.sum()) == pytest.approx(0.214, abs=0.0005)
    shares = 100 * np.array([terms[0], terms[1] + terms[2], terms[3]]) / terms.sum()
    assert shares == pytest.approx([5, 58, 37], abs=0.5)
    within = optimize.brentq(lambda t: P[0, 0] + 2 * t * P[0, 1] + t**2 * P[1, 1] + QC * t**3 / 3 - REQ**2, 0.1, 5.0)
    assert within == pytest.approx(3.45, abs=0.005)
    S = Pp[120, 0, 0] + S_LOOK**2
    assert (S, sqrt(S)) == pytest.approx((0.04815, 0.219), abs=0.0005)
    gain = Pp[120][:, 0] / S
    assert gain == pytest.approx([0.948, 0.204], abs=0.0005)
    assert 0.1 * gain == pytest.approx([0.095, 0.020], abs=0.0005)
    assert np.sqrt(np.diag(Pf[120])) == pytest.approx([0.0487, 0.0293], abs=0.00005)
    sd_s = np.sqrt(Ps[:, 0, 0])
    assert sd_s[75] == pytest.approx(0.046, abs=0.0005) and sd_s.max() < 0.05
    assert np.all(Ps[:, 0, 0] <= Pf[:, 0, 0] + 1e-15) and Ps[-1] == pytest.approx(Pf[-1])
    to_F = lambda u_percent: 254.6 * 0.40 * u_percent / 100
    assert (to_F(0.214), 100 * to_F(0.214) / 1.5) == pytest.approx((0.218, 14.5), abs=0.05)
    assert (to_F(0.048), 100 * to_F(0.048) / 1.5) == pytest.approx((0.049, 3.3), abs=0.05)
    assert 100 * to_F(REQ) / 1.5 == pytest.approx(10, abs=0.05)


def test_smoother_is_the_posterior_of_the_path():
    """RTS covariances against conditioning the joint normal of all states on the five looks."""
    F, Q = trend(DT)
    n = K_STEPS
    C = np.zeros((n, 2, n, 2))
    C[0, :, 0, :] = P_INIT
    for k in range(1, n):
        C[k, :, k, :] = F @ C[k - 1, :, k - 1, :] @ F.T + Q
    for j in range(n):
        for k in range(j + 1, n):
            C[j, :, k, :] = C[j, :, k - 1, :] @ F.T
            C[k, :, j, :] = C[j, :, k, :].T
    C = C.reshape(2 * n, 2 * n)
    A = np.zeros((len(LOOKS), 2 * n))
    A[np.arange(len(LOOKS)), 2 * LOOKS] = 1.0
    post = C - C @ A.T @ np.linalg.inv(A @ C @ A.T + S_LOOK**2 * np.eye(len(LOOKS))) @ A @ C
    Ps = covariances()[2]
    for k in (0, 15, 60, 75, 119, 120):
        assert post[2 * k:2 * k + 2, 2 * k:2 * k + 2] == pytest.approx(Ps[k], abs=1e-10)


def test_wrong_process_noise_by_simulation():
    """Notes section 10 and C1: the filter with Q = 0 on flights drawn from the model."""
    rng = np.random.default_rng(2)
    n_flights = 4000
    F, Q = trend(DT)
    x = np.array([0.0, RATE]) + rng.standard_normal((n_flights, 2)) * np.sqrt(np.diag(P_INIT))
    m, P = np.tile([0.0, RATE], (n_flights, 1)), P_INIT.copy()
    Lq = np.linalg.cholesky(Q)
    covered, nis, err_before, sd_before = [], [], None, None
    for k in range(K_STEPS):
        if k > 0:
            x = x @ F.T + rng.standard_normal((n_flights, 2)) @ Lq.T
            m, P = m @ F.T, F @ P @ F.T                  # the filter believes Q = 0
        if k == 119:
            err_before, sd_before = m[:, 0] - x[:, 0], sqrt(P[0, 0])
        if k in LOOKS:
            y = x[:, 0] + S_LOOK * rng.standard_normal(n_flights)
            S = P[0, 0] + S_LOOK**2
            v = y - m[:, 0]
            if k > 0:
                nis.append(v**2 / S)
            m, P = m + np.outer(v, P[:, 0] / S), P - np.outer(P[:, 0], P[0]) / S
        covered.append(np.abs(m[:, 0] - x[:, 0]) < 1.959964 * sqrt(P[0, 0]))
    assert np.mean(covered) == pytest.approx(0.70, abs=0.02)
    assert np.mean(nis) == pytest.approx(7.6, abs=0.5)
    assert sd_before == pytest.approx(0.060, abs=0.0005)
    assert sqrt(np.mean(err_before**2)) == pytest.approx(0.32, abs=0.015)
    k_ratio = 0.32 / 0.060
    assert k_ratio == pytest.approx(5.3, abs=0.05)
    assert 2 * stats.norm.cdf(1.96 / k_ratio) - 1 == pytest.approx(0.29, abs=0.005)


def test_p1_one_cycle():
    P_minus = 0.05**2 + 0.04
    S = P_minus + 0.05**2
    gain = P_minus / S
    assert (P_minus, sqrt(P_minus), S, gain) == pytest.approx((0.0425, 0.206, 0.0450, 0.944), abs=0.0005)
    assert 0.30 + gain * 0.50 == pytest.approx(0.772, abs=0.0005)
    P = (1 - gain) * P_minus
    assert (P, sqrt(P)) == pytest.approx((0.00236, 0.0486), abs=0.00005)
    assert (1 / P_minus, 1 / 0.0025, 1 / P_minus + 400) == pytest.approx((23.53, 400, 423.5), abs=0.05)
    assert 1 / 423.5 == pytest.approx(P, rel=1e-3)
    nis = 0.50**2 / S
    assert (nis, sqrt(nis), stats.chi2.sf(nis, 1)) == pytest.approx((5.56, 2.36, 0.018), abs=0.005)


def test_p2_static_gain():
    P0, s2 = 1.0, 0.05**2
    P, gains = P0, []
    for n in range(1, 6):
        gains.append(P / (P + s2))
        P = P * s2 / (P + s2)
        assert gains[-1] == pytest.approx(1 / (n + s2 / P0))
    assert (gains[0], gains[4]) == pytest.approx((0.9975, 0.1999), abs=0.00005)
    assert (1 / 1.0025, 1 / 5.0025) == pytest.approx((gains[0], gains[4]))


def test_p3_steady_state():
    q, r = 0.04, 0.05**2
    P_minus = 0.5 * (q + sqrt(q**2 + 4 * q * r))
    assert sqrt(q**2 + 4 * q * r) == pytest.approx(sqrt(0.0016 + 0.0004))
    it = 1.0
    for _ in range(200):
        it = it * r / (it + r) + q
    assert it == pytest.approx(P_minus, rel=1e-12)
    gain, P = P_minus / (P_minus + r), P_minus * r / (P_minus + r)
    assert (P_minus, sqrt(P_minus), P_minus + r, gain) == pytest.approx((0.04236, 0.206, 0.04486, 0.944), abs=0.0005)
    assert (P, sqrt(P)) == pytest.approx((0.00236, 0.0486), abs=0.00005)
    target = REQ**2
    q_gap = target**2 / (target + r)
    assert (target, target + r, q_gap, q_gap / 0.008) == pytest.approx((0.02161, 0.02411, 0.01937, 2.42), abs=0.005)
    assert 0.5 * (q_gap + sqrt(q_gap**2 + 4 * q_gap * r)) == pytest.approx(target)
    # (d) a ramp of c per gap seen by the random-walk filter with gain K
    c, m, truth, pred_err = 0.45, 0.0, 0.0, []
    for _ in range(60):
        truth += c
        pred_err.append(truth - m)
        m += gain * (truth - m)
    assert pred_err[-1] == pytest.approx(c / gain) and c / gain == pytest.approx(0.477, abs=0.0005)
    sd_innovation = sqrt(P_minus + r)
    assert sd_innovation == pytest.approx(0.212, abs=0.0005)
    assert (c / gain) / sd_innovation == pytest.approx(2.25, abs=0.005)
    assert ((c / gain) / sd_innovation) ** 2 == pytest.approx(5.1, abs=0.05)


def test_p4_bridge_and_dark_level():
    q_b, T = 0.2, 20.0
    bridge = lambda t: 1 / (1 / (q_b * t) + 1 / (q_b * (T - t)))
    for t in (5.0, 10.0):
        assert bridge(t) == pytest.approx(q_b * t * (T - t) / T)
    assert (sqrt(q_b * 10), sqrt(bridge(10.0)), sqrt(q_b * 5), sqrt(bridge(5.0))) == pytest.approx((1.41, 1.00, 1.00, 0.87), abs=0.005)
    assert bridge(10.0) == pytest.approx(q_b * T / 4) and bridge(10.0) / (q_b * 10) == pytest.approx(0.5)
    # the bridge by brute force: condition a discretised random walk on both ends
    n = 201
    t = np.linspace(0, T, n)
    C = q_b * np.minimum.outer(t, t) + 25.0               # prior variance 25 at t = 0
    A = np.zeros((2, n)); A[0, 0] = A[1, -1] = 1.0
    post = C - C @ A.T @ np.linalg.inv(A @ C @ A.T + 1e-12 * np.eye(2)) @ A @ C
    assert sqrt(post[100, 100]) == pytest.approx(1.00, abs=1e-4) and sqrt(post[50, 50]) == pytest.approx(sqrt(0.75), abs=1e-4)
    dL = 1.00 / 300
    assert (dL, dL / 0.6, 100 * dL / 0.6 / 1.5) == pytest.approx((0.0033, 0.0056, 0.37), abs=0.005)
    assert 1 / (300 * 0.6) == pytest.approx(0.0056, abs=0.00005)
    assert sqrt(q_b * 10) / sqrt(bridge(10.0)) == pytest.approx(sqrt(2))


def test_p5_effective_sample_size():
    assert sqrt(2) / 20 == pytest.approx(0.07, abs=0.001)
    first, later = ess_fraction(1.0, 0.05), ess_fraction(0.214**2, 0.05)
    assert (first, later) == pytest.approx((0.0706, 0.318), abs=0.0005)
    assert (2 * 1.0 + 0.0025, 1.0025) == pytest.approx((2.0025, 1.0025))
    assert (2 * 0.214**2 + 0.0025, 0.214**2 + 0.0025) == pytest.approx((0.0941, 0.0483), abs=0.00005)
    assert (2000 * first, 2000 * later) == pytest.approx((141, 635), abs=0.5)
    assert 2000 * ess_fraction(covariances()[0][120, 0, 0], 0.05) == pytest.approx(636, abs=0.5), "the lab's value, unrounded variance"
    assert first == pytest.approx(sqrt(2) * 0.05, rel=0.01), "sqrt(2) s / sqrt(P) for P >> s^2"
    assert 0.318**5 == pytest.approx(0.0033, abs=0.00005) and 2000 * 0.318**5 == pytest.approx(6.5, abs=0.05)
    assert 1e-50 < 0.318**100 < 3e-50
    # the formula against weighted samples, also away from y = m
    rng = np.random.default_rng(3)
    x = rng.standard_normal(2_000_000)
    for v in (0.0, 1.0):
        w = np.exp(-0.5 * ((v - x) / 0.05) ** 2)
        assert w.sum() ** 2 / np.sum(w**2) / len(x) == pytest.approx(ess_fraction(1.0, 0.05, v), rel=0.02)
    # the two moments used in the derivation
    y, m, P, s = 0.3, 0.1, 0.5, 0.2
    grid = np.linspace(-12, 12, 400_001)
    prior, w = stats.norm.pdf(grid, m, sqrt(P)), stats.norm.pdf(y, grid, s)
    dx = grid[1] - grid[0]
    assert np.sum(w * prior) * dx == pytest.approx(stats.norm.pdf(y, m, sqrt(P + s**2)), rel=1e-6)
    assert np.sum(w**2 * prior) * dx == pytest.approx(stats.norm.pdf(y, m, sqrt(P + s**2 / 2)) / (2 * s * sqrt(pi)), rel=1e-6)


def test_p6_product_of_two_unknowns():
    noise = 0.05 / sqrt(2)
    assert noise == pytest.approx(0.0354, abs=0.00005)
    for sigma_e, err, in_sd in ((1.0, -0.01, 0.2), (30.0, -0.30, 6.0)):
        delta, e = 1.0, -sigma_e
        y_in, y_out = delta + e + delta * e / 100, e
        assert (y_in - y_out) - delta == pytest.approx(err) and abs(err) / 0.05 == pytest.approx(in_sd)
        assert y_in - y_out == pytest.approx(delta * (1 + e / 100))
    assert (1 * 1 / 100, 1 * 30 / 100, 0.30 / noise) == pytest.approx((0.01, 0.30, 8.5), abs=0.05)
    assert 0.01 < noise < 0.30
    # sigma points of a diagonal covariance lie on the axes: the product term is zero at each
    c, sigma_e = sqrt(3.0), 30.0
    points = np.array([[0, 0], [c, 0], [-c, 0], [0, c * sigma_e], [0, -c * sigma_e]])
    assert np.all(points[:, 0] * points[:, 1] == 0)
    d_in = 1 / 0.7
    d_out = -1 / 0.7 - 0.7 / (0.49 * 100)
    assert (d_in, d_out) == pytest.approx((1.429, -1.443), abs=0.0005)
    f = lambda a, b: (a - b) / (1 + b / 100)
    y_in, y_out, h = 1.0 - 30.0 - 0.30, -30.0, 1e-5
    assert (f(y_in + h, y_out) - f(y_in - h, y_out)) / (2 * h) == pytest.approx(d_in, rel=1e-6)
    assert (f(y_in, y_out + h) - f(y_in, y_out - h)) / (2 * h) == pytest.approx(d_out, rel=1e-6)
    assert noise * sqrt(d_in**2 + d_out**2) == pytest.approx(0.072, abs=0.0005)


def test_cumulative():
    a, b = stats.norm.logpdf(0.30, 0, 0.219), stats.norm.logpdf(0.30, 0, 0.079)
    assert (a, b, a - b) == pytest.approx((-0.34, -5.59, 5.3), abs=0.05)
    Pp = covariances()[0]
    assert sqrt(Pp[120, 0, 0] + S_LOOK**2) == pytest.approx(0.219, abs=0.0005)
    F0, _ = trend(5.0, 0.0)
    assert sqrt(covariances(0.0)[0][120, 0, 0] + S_LOOK**2) == pytest.approx(0.079, abs=0.0005)
    assert 254.6 * 0.40 * 0.00214 == pytest.approx(0.218, abs=0.0005)
    assert 254.6 * 0.40 * 0.00048 == pytest.approx(0.049, abs=0.0005)
    assert (100 * 0.218 / 1.5, 100 * 0.049 / 1.5) == pytest.approx((14.5, 3.3), abs=0.05)
    assert sqrt(2) == pytest.approx(1.41, abs=0.005)


def test_library_iteration_counts_the_look_once_per_pass():
    """Notes section 8 and lab A6: `num_iter` of dynamax's extended filter is not a Gauss-Newton iteration."""
    pytest.importorskip("dynamax")
    import jax.numpy as jnp
    from dynamax.nonlinear_gaussian_ssm import ParamsNLGSSM, extended_kalman_filter
    params = ParamsNLGSSM(initial_mean=jnp.zeros(1), initial_covariance=jnp.eye(1), dynamics_function=lambda z: z,
                          dynamics_covariance=jnp.eye(1), emission_function=lambda z: z, emission_covariance=jnp.eye(1))
    y = jnp.ones((1, 1))
    once, twice = extended_kalman_filter(params, y, num_iter=1), extended_kalman_filter(params, y, num_iter=2)
    # linear model, prior N(0, 1), one look y = 1 of unit variance: the posterior is N(1/2, 1/2)
    assert float(once.filtered_means[0, 0]) == pytest.approx(0.5, abs=1e-5) and float(once.filtered_covariances[0, 0, 0]) == pytest.approx(0.5, abs=1e-5)
    # two passes return N(2/3, 1/3): the posterior after two independent looks of the same value
    assert float(twice.filtered_means[0, 0]) == pytest.approx(2 / 3, abs=1e-5) and float(twice.filtered_covariances[0, 0, 0]) == pytest.approx(1 / 3, abs=1e-5)
