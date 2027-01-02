"""Every analytic number quoted in notes.md and solutions/problems_solutions.md of Week 3.9, recomputed."""
from math import ceil, exp, pi, sqrt

import numpy as np
import pytest
from scipy import integrate, stats

from uqcourse.simulator import Scene, fld

SC = Scene()
D = SC.depth
REFL_IN, REFL_OUT = SC.r * SC.E_in / pi, SC.r * SC.E_out / pi
G = REFL_IN / (1 - D)
SIG_L, ELL = 0.15 * REFL_IN, 3.0
F_PIX, BASE, Z0 = 2000.0, 0.10, 30.0


def test_scene_constants():
    assert (REFL_IN, REFL_OUT, G, SIG_L) == pytest.approx((61.1, 152.8, 101.86, 9.17), abs=0.05)
    assert SIG_L / REFL_IN / ELL == pytest.approx(0.05)


def test_tolerances():
    assert 0.15 / G == pytest.approx(0.00147, abs=5e-6)
    assert 0.15 / (G * 0.05) == pytest.approx(0.029, abs=5e-4)
    assert G * 0.05 == pytest.approx(5.09, abs=0.005) and G * 0.05 * 0.1 == pytest.approx(0.51, abs=0.005)
    assert 0.51 / 1.5 == pytest.approx(1 / 3, abs=0.01)


def test_p1():
    gin, gout = 0.03 * REFL_IN, 0.03 * REFL_OUT
    assert (gin, gout) == pytest.approx((1.83, 4.58), abs=0.005)
    assert gin * 0.05 / (1 - D) == pytest.approx(0.153, abs=5e-4)
    assert -D * gout * 0.05 / (1 - D) == pytest.approx(-0.153, abs=5e-4)
    assert 0.15 / (G * 0.03) == pytest.approx(0.049, abs=5e-4)
    # the signs, through the retrieval itself, with a linear reflectance and a gradient of F
    for dF in (0.0, 0.1):
        Lin = lambda x: REFL_IN * (1 + 0.03 * x) + 1.5 + dF * x
        Lout = lambda x: REFL_OUT * (1 + 0.03 * x) + 1.5 + dF * x
        ret = lambda a, b: fld(Lin(a), Lout(b), SC.E_in, SC.E_out) - 1.5
        assert ret(0.05, 0) == pytest.approx((gin + dF) * 0.05 / (1 - D))
        assert ret(0, 0.05) == pytest.approx(-(gin + dF) * 0.05 / (1 - D) + dF * 0.05)
        assert ret(0.05, 0.05) == pytest.approx(dF * 0.05, abs=1e-9)


def test_depth_gradient_term():
    # in-band image displaced while the depth map is not: + G grad(ln d) . delta for uniform r
    gd, dx = 0.001, 0.1
    Lin = REFL_OUT * (D * (1 + gd * dx)) + 1.5
    assert (Lin - D * (REFL_OUT + 1.5)) / (1 - D) - 1.5 == pytest.approx(G * gd * dx)


def test_p2_gradient_covariance():
    C = lambda hx, hy: SIG_L**2 * exp(-(hx**2 + hy**2) / (2 * ELL**2))
    e = 1e-3
    gxx = -(C(e, 0) - 2 * C(0, 0) + C(-e, 0)) / e**2
    gxy = -(C(e, e) - C(e, -e) - C(-e, e) + C(-e, -e)) / (4 * e**2)
    assert gxx == pytest.approx((SIG_L / ELL) ** 2, rel=1e-4) and gxy == pytest.approx(0, abs=1e-4)
    assert SIG_L / ELL == pytest.approx(3.06, abs=0.005)
    assert SIG_L / ELL * 0.05 * sqrt(2) / (1 - D) == pytest.approx(0.36, abs=0.005)


def test_mean_second_order_term():
    rng = np.random.default_rng(0)
    H, S = np.array([[2.0, 0.5], [0.5, -1.0]]), np.array([[0.04, 0.01], [0.01, 0.02]])
    dl = rng.multivariate_normal([0, 0], S, 400_000)
    q = 0.5 * np.einsum("ni,ij,nj->n", dl, H, dl)
    assert q.mean() == pytest.approx(0.5 * np.trace(H @ S), abs=4 * q.std() / sqrt(len(q)))


def test_plot_mean_scaling():
    def ratio(w):        # sd of the plot mean over the per-pixel rms, continuous square plot
        edge = lambda sep: 2 * integrate.quad(lambda t: (1 - t) * exp(-((w * t) ** 2 + sep**2) / (2 * ELL**2)), 0, 1, points=[min(1, 10 / w)])[0]
        return sqrt(2 * (edge(0) - edge(w))) * ELL / w
    asym = lambda w: ELL * w**-1.5 * sqrt(2 * sqrt(2 * pi) * ELL)
    assert ratio(300) == pytest.approx(asym(300), rel=0.02)
    assert 2 * sqrt(2 * pi) * ELL**3 == pytest.approx(135, abs=0.5) and asym(135.4) * 135.4 == pytest.approx(1, abs=0.01)
    assert ratio(135) * 135 == pytest.approx(1, abs=0.03)
    assert ratio(32) * 32 == pytest.approx(2, abs=0.05) and ratio(32) == pytest.approx(0.062, abs=0.0005)


def test_divergence_theorem_on_a_plot():
    L = lambda x, y: np.sin(0.7 * x + 0.2) * np.cos(0.4 * y) + 0.3 * x * y
    gx = lambda x, y: 0.7 * np.cos(0.7 * x + 0.2) * np.cos(0.4 * y) + 0.3 * y
    area = integrate.dblquad(lambda y, x: gx(x, y), 0, 3, 0, 2)[0]
    edge = integrate.quad(lambda y: L(3, y) - L(0, y), 0, 2)[0]
    assert area == pytest.approx(edge)


def test_triangulation():
    s = 0.1
    uZ = lambda b, Z=Z0: sqrt(2) * s * Z**2 / (F_PIX * b)
    assert uZ(0.1) == pytest.approx(0.64, abs=0.005) and uZ(0.5) == pytest.approx(0.127, abs=5e-4)
    assert F_PIX * BASE / Z0 == pytest.approx(6.67, abs=0.005)
    uX = Z0 * s / (sqrt(2) * F_PIX)
    assert uX == pytest.approx(1.06e-3, abs=5e-6) and uZ(0.1) / uX == pytest.approx(2 * Z0 / BASE) == pytest.approx(600)
    assert (uZ(0.1, 60) / uZ(0.1, 30)) ** 2 == pytest.approx(16)
    # the full covariance against a numerical Jacobian, off-axis
    X, Z = 1.3, 30.0
    x1 = F_PIX * X / Z; p = F_PIX * BASE / Z; x2 = x1 - p
    g = lambda a, b: np.array([BASE * a / (a - b), F_PIX * BASE / (a - b)])
    h = 1e-4
    J = np.column_stack([(g(x1 + h, x2) - g(x1 - h, x2)) / (2 * h), (g(x1, x2 + h) - g(x1, x2 - h)) / (2 * h)])
    C = s**2 * BASE**2 / p**4 * np.array([[x1**2 + x2**2, F_PIX * (x1 + x2)], [F_PIX * (x1 + x2), 2 * F_PIX**2]])
    assert s**2 * J @ J.T == pytest.approx(C, rel=1e-5)


def test_parallax():
    par = lambda h, b=BASE: F_PIX * b * h / (Z0 * (Z0 - h))
    assert par(1.0) == pytest.approx(0.23, abs=0.001) and par(0.3) == pytest.approx(0.067, abs=5e-4) and par(0.3, 0.5) == pytest.approx(0.337, abs=5e-4)
    assert par(0.3) == pytest.approx(F_PIX * BASE * (1 / (Z0 - 0.3) - 1 / Z0))
    assert F_PIX * BASE / Z0**2 == pytest.approx(0.22, abs=0.003)
    assert 5.09 * 0.067 == pytest.approx(0.34, abs=0.002) and 0.34 / 0.15 > 2
    assert sqrt(2) * 0.1 == pytest.approx(0.14, abs=0.002)
    assert 0.02 / 0.067**2 == pytest.approx(4.5, abs=0.05)
    assert (sqrt(2) * 0.1 * Z0**2 / (F_PIX * BASE)) * (F_PIX * BASE / Z0**2) == pytest.approx(sqrt(2) * 0.1)
    # lab pointer: 5 m/s, 1 ms, 1.5 cm pixels (Z / f at 30 m)
    assert 5e-3 / (Z0 / F_PIX) == pytest.approx(1 / 3) and Z0 / F_PIX == pytest.approx(0.015)


def test_bundle_block_inverse():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(40, 4)), np.zeros((40, 10))
    for k in range(5):
        B[8 * k:8 * k + 8, 2 * k:2 * k + 2] = rng.normal(size=(8, 2))
    U, V, W = A.T @ A, B.T @ B, A.T @ B
    full = np.linalg.inv(np.block([[U, W], [W.T, V]]))
    Vi = np.linalg.inv(V)
    Sa = np.linalg.inv(U - W @ Vi @ W.T)
    assert full[:4, :4] == pytest.approx(Sa) and full[4:, 4:] == pytest.approx(Vi + Vi @ W.T @ Sa @ W @ Vi)
    assert abs(Vi[0, 2]) < 1e-12 and abs(full[4, 6]) > 1e-4       # only the camera term couples two points


def test_registration_penalty():
    rng = np.random.default_rng(2)
    for m in (2, 6):
        g = rng.normal(size=(500, m)) * rng.uniform(0.1, 5, m)
        cov = np.linalg.inv(g.T @ g)
        assert np.mean(np.einsum("ij,jk,ik->i", g, cov, g)) == pytest.approx(m / 500)
    assert 0.63 * sqrt(6 / 10_000) == pytest.approx(0.0154, abs=5e-5)


def test_dense_prediction():
    ind = sqrt(0.22**2 - 0.17**2)
    assert ind == pytest.approx(0.140, abs=5e-4)
    true = sqrt(0.17**2 + ind**2 / 400)
    assert true == pytest.approx(0.170, abs=5e-4) and 0.22 / 20 == pytest.approx(0.011)
    assert 1.96 * 0.011 == pytest.approx(0.0216, abs=5e-5)
    assert 1.96 * 0.011 / true == pytest.approx(0.127, abs=5e-4)
    assert 2 * stats.norm.cdf(1.96 * 0.011 / true) - 1 == pytest.approx(0.10, abs=0.005)
    assert sqrt(400 * 0.25) == 10 and sqrt(0.5 * 400**2 - 200**2) == 200


def test_product_loss_is_blind_to_correlation():
    # expected loss of a product model under two joints with the same marginals; excess = mutual information
    joint = np.array([[0.45, 0.05], [0.05, 0.45]])
    indep = np.full((2, 2), 0.25)
    q = np.array([0.5, 0.5])
    loss = lambda P: -sum(P[i, j] * np.log(q[i] * q[j]) for i in range(2) for j in range(2))
    assert loss(joint) == pytest.approx(loss(indep)) == pytest.approx(2 * np.log(2))
    assert loss(joint) + np.sum(joint * np.log(joint)) > 0.3


def test_mosaic():
    assert 150 * (0.390 - 0.400) / 0.6 == pytest.approx(-2.5)
    d, R, F, w = np.array([0.400, 0.380]), np.array([150.0, 144.0]), 1.5, np.array([0.5, 0.5])
    Lin, Lout = w @ (d * R + F), w @ (R + F)
    dm = w @ d
    err = (Lin - dm * Lout) / (1 - dm) - F
    assert 0.25 * 0.020 * 6 == pytest.approx(0.030) and err == pytest.approx(0.030 / 0.61) == pytest.approx(0.049, abs=5e-4)
    assert err / F == pytest.approx(0.03, abs=0.004)
    assert REFL_OUT / (1 - 0.4004) == pytest.approx(255, abs=0.5)
    # general form with F and weights that vary between the frames
    rng = np.random.default_rng(3)
    w = rng.dirichlet(np.ones(6)); d = rng.uniform(0.37, 0.41, 6); R = rng.uniform(100, 180, 6); Fk = rng.uniform(1, 2, 6)
    dm = w @ d
    lhs = (w @ (d * R + Fk) - dm * (w @ (R + Fk))) / (1 - dm)
    assert lhs == pytest.approx(w @ Fk + (w @ (d * R) - dm * (w @ R)) / (1 - dm))


def test_worked_example():
    assert sqrt(6 / 1e4) * 0.258 == pytest.approx(0.006, abs=5e-4)
    assert 101.86 * 0.05 * 0.067 == pytest.approx(0.34, abs=0.002)
    tot = sqrt(0.258**2 + 0.34**2)
    assert tot == pytest.approx(0.43, abs=0.005) and tot / 1.5 == pytest.approx(0.29, abs=0.01)
    assert 0.34 / 5 == pytest.approx(0.07, abs=0.003)
    px = lambda Z: F_PIX * BASE * 0.3 / Z**2
    assert px(60) / px(30) == pytest.approx(0.25) and px(60) * 60 / (px(30) * 30) == pytest.approx(0.5)


def test_cumulative():
    rho = exp(-0.3**2 / (2 * ELL**2))
    assert rho == pytest.approx(0.9950, abs=5e-5) and 1 - rho == pytest.approx(0.00499, abs=5e-6)
    assert -101.86 * (rho - 1) == pytest.approx(0.51, abs=0.005)
    n, r, c = 0.258 / 32, 0.34 * 0.062, 0.03
    assert (n, r) == pytest.approx((0.0081, 0.021), abs=2e-4)
    tot, naive = sqrt(n**2 + r**2 + c**2), sqrt(0.258**2 + 0.34**2 + 0.03**2) / 32
    assert tot == pytest.approx(0.038, abs=5e-4) and naive == pytest.approx(0.013, abs=5e-4) and 2.7 < tot / naive < 3
    assert ceil(201 * 0.95) == 191 and 200 * 256 == 51_200
