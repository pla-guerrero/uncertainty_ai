# %% [markdown]
# # Lab 3.9 — Dense prediction, geometric vision, co-registration
#
# **Practice, 6.5 h.** Part A, from scratch: the error of a misregistered band pair (A1), its variance over a scene and over a plot (A2), triangulation and parallax (A3), registration with a covariance (A4), a transform from matches and what its covariance leaves out (A5). Then dense prediction: a convolutional mean–variance network (A6) and coherent samples against independent pixels for a plot mean (A7). Part B, on your own frames or the stand-in: registration between the two bands (B1), retrieval per frame against retrieval on the orthomosaic (B2).
#
# 1. Commit `predictions.md` first.
# 2. Write every part marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.9` marks it.
#
# All canopies in Part A are synthetic. The texture (reflectance contrast 15 %, correlation length 3 pixels), the stereo geometry and the error sizes are **illustrative values**, not properties of an instrument.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from torch import nn

from uqcourse import data
from uqcourse import evaluation as ev
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

torch.set_num_threads(1)
T_START = time.time()
rng = np.random.default_rng(39)
np.set_printoptions(precision=4, suppress=True)
results = {}

SC = Scene()
D, E_OUT = SC.depth, SC.E_out
CONTRAST, ELL = 0.15, 3.0                          # relative reflectance contrast, correlation length in pixels
R_IN = SC.r * SC.E_in / np.pi                      # reflected radiance in the in-band
GAIN = R_IN / (1 - D)                              # G of Week 1.7
SIG_L = CONTRAST * R_IN                            # standard deviation of L_in over the scene
print(f"reflected in-band radiance {R_IN:.2f}, G = {GAIN:.2f}, sd of L_in over the canopy {SIG_L:.2f}")

def grf(shape, ell, rng, n=1):
    """n periodic Gaussian random fields with unit variance and covariance exp(-h^2 / (2 ell^2))."""
    ky = 2 * np.pi * np.fft.fftfreq(shape[0])[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(shape[1])[None, :]
    amp = np.sqrt(2 * np.pi * ell**2) * np.exp(-0.25 * ell**2 * (kx**2 + ky**2))
    return np.fft.irfft2(amp * np.fft.rfft2(rng.standard_normal((n, *shape))), s=shape)

def sample_at(img, dx, dy):
    """Periodic image evaluated at x + (dx, dy): returns img(x + delta), exact for band-limited images."""
    ky = 2 * np.pi * np.fft.fftfreq(img.shape[-2])[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(img.shape[-1])[None, :]
    dx, dy = np.asarray(dx)[..., None, None], np.asarray(dy)[..., None, None]
    return np.fft.irfft2(np.fft.rfft2(img) * np.exp(1j * (kx * dx + ky * dy)), s=img.shape[-2:])

def derivatives(img):
    """Exact spectral derivatives (d/dx, d/dy, d2/dx2, d2/dxdy, d2/dy2) of a periodic image."""
    ky = 2 * np.pi * np.fft.fftfreq(img.shape[-2])[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(img.shape[-1])[None, :]
    F = np.fft.rfft2(img)
    inv = lambda Z: np.fft.irfft2(Z, s=img.shape[-2:])
    return inv(1j * kx * F), inv(1j * ky * F), inv(-kx**2 * F), inv(-kx * ky * F), inv(-ky**2 * F)

def retrieve(L_in, L_out, d=D):
    return (L_in - d * L_out) / (1 - d)

# %% [markdown]
# ## A1. One displaced band
#
# Convention of the notes: a band misregistered by $\boldsymbol\delta = (\delta_x, \delta_y)$ records $\tilde L(\mathbf x) = L(\mathbf x + \boldsymbol\delta)$. `sample_at` does exactly that.
#
# The canopy has textured reflectance and a fluorescence that varies with its own, smoother pattern. Implement the first- and second-order predictions of $\delta F = \hat F - F$ when the **in-band** image is displaced, and the first-order prediction when the **out-of-band** image is displaced by the same $\boldsymbol\delta$. Compare with the exact error for $|\boldsymbol\delta| = 0.1, 0.3, 1$ pixel.

# %%
SHAPE = (512, 512)
tex = grf(SHAPE, ELL, rng)[0]
r_map = SC.r * (1 + CONTRAST * tex)
F_map = 1.5 + 0.3 * grf(SHAPE, 10.0, rng)[0]
L_in, L_out = r_map * SC.E_in / np.pi + F_map, r_map * E_OUT / np.pi + F_map

def dF_in_first(delta):
    """First-order error of F when the in-band image is displaced by delta = (dx, dy)."""
    # >>> SOLUTION
    gx, gy = derivatives(L_in)[:2]
    return (gx * delta[0] + gy * delta[1]) / (1 - D)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dF_in_second(delta):
    """The same to second order."""
    # >>> SOLUTION
    gx, gy, hxx, hxy, hyy = derivatives(L_in)
    return (gx * delta[0] + gy * delta[1] + 0.5 * (hxx * delta[0]**2 + 2 * hxy * delta[0] * delta[1] + hyy * delta[1]**2)) / (1 - D)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dF_out_first(delta):
    """First-order error of F when the out-of-band image is displaced by delta."""
    # >>> SOLUTION
    gx, gy = derivatives(L_out)[:2]
    return -D * (gx * delta[0] + gy * delta[1]) / (1 - D)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rms = lambda a: float(np.sqrt(np.mean(a**2)))
results["a1"] = {}
print(f"{'|delta|':>8s} {'rms dF (in)':>12s} {'resid 1st':>10s} {'resid 2nd':>10s} {'rms dF (out)':>13s} {'resid 1st':>10s} {'in+out - gradF.delta':>21s}")
direction = np.array([0.8, 0.6])
Fx, Fy = derivatives(F_map)[:2]
for size in (0.1, 0.3, 1.0):
    delta = size * direction
    e_in = retrieve(sample_at(L_in, *delta), L_out) - F_map
    e_out = retrieve(L_in, sample_at(L_out, *delta)) - F_map
    first, second, out1 = dF_in_first(delta), dF_in_second(delta), dF_out_first(delta)
    closure = rms(first + out1 - (Fx * delta[0] + Fy * delta[1]))
    results["a1"][str(size)] = dict(rms_in=rms(e_in), resid1=rms(e_in - first), resid2=rms(e_in - second),
                                    rms_out=rms(e_out), resid_out1=rms(e_out - out1), closure=closure,
                                    corr_in_out=float(np.corrcoef(e_in.ravel(), e_out.ravel())[0, 1]))
    print(f"{size:8.1f} {rms(e_in):12.3f} {rms(e_in - first):10.4f} {rms(e_in - second):10.4f} {rms(e_out):13.3f} {rms(e_out - out1):10.4f} {closure:21.1e}")

# %% [markdown]
# **Stop and explain.** The two errors have almost the same size and correlation close to $-1$. What is the small difference between them, and what does a displacement common to both bands do?

# %% [markdown] solution
# **Answer.** Since $L_\text{in} = d\,L_\text{out} + (1 - d)F$, the two first-order errors are $+\nabla L_\text{in}\cdot\boldsymbol\delta/(1-d)$ and $-d\,\nabla L_\text{out}\cdot\boldsymbol\delta/(1-d)$, and their sum is $\nabla F\cdot\boldsymbol\delta$. Displacing both bands together moves the map of $F$ by $\boldsymbol\delta$ and nothing else: a georeferencing error, multiplied by the gradient of $F$, not by that of the radiance. Only the **relative** displacement is amplified by $1/(1-d)$ and by the contrast of the reflected light. The factor $d$ in front of the out-of-band term does not make that band more tolerant, because its gradient is larger by $1/d$.

# %% [markdown]
# ## A2. Over the scene, over bright pixels, over a plot
#
# **(a)** For a stationary scene the notes give the exact mean squared error for a fixed $\boldsymbol\delta$, $2\gamma(\boldsymbol\delta)/(1-d)^2$ with $\gamma$ the semivariogram of $L_\text{in}$, and for a random $\boldsymbol\delta$ with zero mean and covariance $\Sigma_\delta$ the small-displacement form $\mathrm{tr}(\Gamma\Sigma_\delta)/(1-d)^2$. For the Gaussian covariance, $\Gamma = (\sigma_L/\ell)^2 I$. Implement both.
#
# **(b)** Select the bright pixels, more than one standard deviation above the mean reflectance, as one would to keep sunlit leaves. What is the **mean** error of $F$ over the selection?
#
# **(c)** The mean error of a square plot of side $w$: compare the actual standard deviation over plots with "per-pixel rms divided by $w$".
#
# $F$ is constant here (1.5) so that only the reflected light acts.

# %%
L_in0, L_out0 = r_map * SC.E_in / np.pi + 1.5, r_map * E_OUT / np.pi + 1.5

def rms_fixed(size):
    """Exact rms error over the scene for a fixed displacement of length `size` (Gaussian covariance)."""
    # >>> SOLUTION
    return np.sqrt(2 * SIG_L**2 * (1 - np.exp(-size**2 / (2 * ELL**2)))) / (1 - D)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def rms_random(Sigma):
    """Small-displacement rms error for a random displacement with covariance Sigma (2 x 2)."""
    # >>> SOLUTION
    Gamma = (SIG_L / ELL) ** 2 * np.eye(2)
    return float(np.sqrt(np.trace(Gamma @ Sigma)) / (1 - D))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

bright = tex > 1.0
a2 = results["a2"] = dict(fixed={}, bright_fraction=float(bright.mean()))
mean_excess = float(tex[bright].mean())                       # mean standardised brightness of the selection
print(f"{'|delta|':>8s} {'rms observed':>13s} {'variogram':>10s} {'linear':>8s} {'mean, all':>10s} {'mean, bright':>13s} {'predicted':>10s}")
for size in (0.1, 0.3, 0.5, 1.0, 3.0):
    e = retrieve(sample_at(L_in0, *(size * direction)), L_out0) - 1.5
    pred_bright = -(1 - np.exp(-size**2 / (2 * ELL**2))) * mean_excess * SIG_L / (1 - D)
    row = a2["fixed"][str(size)] = dict(observed=rms(e), variogram=float(rms_fixed(size)), linear=SIG_L * size / ELL / (1 - D),
                                        mean_all=float(e.mean()), mean_bright=float(e[bright].mean()), pred_bright=float(pred_bright))
    print(f"{size:8.1f} {row['observed']:13.3f} {row['variogram']:10.3f} {row['linear']:8.3f} {row['mean_all']:10.1e} {row['mean_bright']:13.4f} {pred_bright:10.4f}")

Sigma_d = np.array([[0.10**2, 0.5 * 0.10 * 0.05], [0.5 * 0.10 * 0.05, 0.05**2]])
draws = rng.standard_normal((100, 2))
draws = (draws - draws.mean(0)) @ np.linalg.inv(np.linalg.cholesky(np.cov(draws.T, bias=True))).T
draws = draws @ np.linalg.cholesky(Sigma_d).T                 # sample moments equal to the prescribed ones
ms = [np.mean((retrieve(sample_at(L_in0, *dl), L_out0) - 1.5) ** 2) for dl in draws]
a2["random"] = dict(observed=float(np.sqrt(np.mean(ms))), predicted=rms_random(Sigma_d))
print(f"random displacement, sd (0.10, 0.05) pixel: observed rms {a2['random']['observed']:.3f}, predicted {a2['random']['predicted']:.3f}")

def plot_ratio_theory(w):
    """sd of the plot-mean error over the per-pixel rms, for a displacement along x (continuous plot of side w)."""
    u = np.arange(w) + 0.5
    lag = u[:, None] - u[None, :]
    edge = lambda sep: np.mean(np.exp(-(lag**2 + sep**2) / (2 * ELL**2)))
    return float(np.sqrt(2 * (edge(0) - edge(w))) / w * ELL)

big = grf((2048, 2048), ELL, rng)[0]
e_big = SIG_L * derivatives(big)[0] * 0.1 / (1 - D)           # first-order error for 0.1 pixel along x
a2["plots"] = {}
print(f"{'side w':>7s} {'sd of plot mean':>16s} {'rms / w':>9s} {'theory':>8s}")
for w in (8, 32, 128, 256):
    n = 2048 // w
    means = e_big.reshape(n, w, n, w).mean(axis=(1, 3))
    row = a2["plots"][str(w)] = dict(sd=float(means.std()), naive=rms(e_big) / w, theory=plot_ratio_theory(w) * rms(e_big))
    print(f"{w:7d} {row['sd']:16.4f} {row['naive']:9.4f} {row['theory']:8.4f}")

# %% [markdown]
# **Stop and explain.** (i) The mean error over all pixels is zero and over bright pixels it is not. Which result of Week 1.6 is this? (ii) Why does the plot mean fall faster than $1/w$ for large plots, although the error is correlated between neighbouring pixels?

# %% [markdown] solution
# **Answer.** (i) Regression to the mean. The pixels were selected by their brightness in one band, and the other band looks at a neighbour that is on average less extreme, by the correlation at lag $\boldsymbol\delta$. Bright pixels get too little in-band radiance and $F$ is biased low; dark pixels get too much and $F$ is biased high. It is of second order in $|\boldsymbol\delta|$, for this isotropic scene it does not depend on the direction, and neither more pixels nor more frames remove it. (ii) The first-order error is a directional derivative. Its mean over a plot is the difference between the mean radiances along two opposite edges, divided by the width: the interior cancels exactly. The positive correlation at short range is paid back by negative correlation further along $\boldsymbol\delta$. At small $w$ the edges still hold few independent patches and the naive rule is too optimistic; the two curves cross near $w = 135$ pixels here. The statement is about plots placed without regard to the radiance. A plot that ends at a field border has different radiances on its two sides, and its error is systematic.

# %% [markdown]
# ## A3. Triangulation and parallax
#
# A rectified pair with focal length $f = 2000$ pixels and baseline $b = 0.10$ m (assumed). A point has image coordinates $(x_1, y)$ and $(x_2, y)$, disparity $p = x_1 - x_2$, and $Z = fb/p$, $X = b\,x_1/p$. Both $x$ coordinates carry independent noise of 0.1 pixel.
#
# Implement the Jacobian of $(X, Z)$ with respect to $(x_1, x_2)$ and the propagated covariance. Check it against a Monte Carlo calculation at four ranges. Then compute the residual displacement between the bands for a canopy of height $h$ above the plane to which the pair was aligned.

# %%
FOC, BASE, SIG_X = 2000.0, 0.10, 0.10

def triangulate(x1, x2):
    p = x1 - x2
    return BASE * x1 / p, FOC * BASE / p

def cov_triangulated(X, Z, sig=SIG_X):
    """Covariance (2 x 2) of (X, Z) from independent noise `sig` on x1 and x2."""
    # >>> SOLUTION
    p = FOC * BASE / Z
    x1 = X * p / BASE
    x2 = x1 - p
    J = np.array([[-BASE * x2 / p**2, BASE * x1 / p**2],
                  [-FOC * BASE / p**2, FOC * BASE / p**2]])
    return sig**2 * J @ J.T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def parallax(h, Z0):
    """Residual displacement in pixels of a point at height h above the alignment plane at range Z0."""
    # >>> SOLUTION
    return FOC * BASE * (1 / (Z0 - h) - 1 / Z0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

a3 = results["a3"] = {}
print(f"{'Z (m)':>6s} {'disparity':>10s} {'sd Z, MC':>9s} {'sd Z':>8s} {'sd X (mm), MC':>14s} {'sd X (mm)':>10s} {'mean Z - Z':>11s} {'2nd order':>10s}")
for Z in (10.0, 20.0, 30.0, 60.0):
    X = BASE / 2                                     # a point midway between the cameras
    p = FOC * BASE / Z
    x1, x2 = X * FOC / Z, X * FOC / Z - p
    Xs, Zs = triangulate(x1 + SIG_X * rng.standard_normal(400_000), x2 + SIG_X * rng.standard_normal(400_000))
    C = cov_triangulated(X, Z)
    a3[str(int(Z))] = dict(sdZ_mc=float(Zs.std()), sdZ=float(np.sqrt(C[1, 1])), sdX_mc=float(Xs.std()), sdX=float(np.sqrt(C[0, 0])),
                           bias=float(Zs.mean() - Z), bias2=float(Z * 2 * SIG_X**2 / p**2))
    q = a3[str(int(Z))]
    print(f"{Z:6.0f} {p:10.2f} {q['sdZ_mc']:9.4f} {q['sdZ']:8.4f} {1000 * q['sdX_mc']:14.3f} {1000 * q['sdX']:10.3f} {q['bias']:11.4f} {q['bias2']:10.4f}")

slope = float(np.polyfit(np.log([10, 20, 30, 60]), np.log([a3[k]["sdZ"] ** 2 for k in ("10", "20", "30", "60")]), 1)[0])
SD_H = 0.30
px = [float(parallax(h, 30.0)) for h in (0.3, 1.0)]
h_field = SD_H * grf(SHAPE, 12.0, rng)[0]
dx_par = parallax(h_field, 30.0)
yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
L_par = ndimage.map_coordinates(L_in0, [yy, xx + dx_par], order=5, mode="grid-wrap")
e_par = retrieve(L_par, L_out0) - 1.5
a3.update(exponent=slope, parallax_03=px[0], parallax_10=px[1], sd_par=float(dx_par.std()), rms_dF=rms(e_par),
          rms_dF_pred=float(GAIN * CONTRAST / ELL * np.sqrt(np.mean(dx_par**2))))
print(f"variance of Z grows as Z^{slope:.3f}")
print(f"parallax at 30 m: {px[0]:.3f} pixel for 0.3 m of height, {px[1]:.3f} pixel for 1 m")
print(f"canopy relief with sd {SD_H} m: displacement sd {a3['sd_par']:.3f} pixel, rms error of F {a3['rms_dF']:.3f} (first order {a3['rms_dF_pred']:.3f})")

# %% [markdown]
# **Stop and explain.** The pair measures depth at 30 m to 0.64 m and position across the line of sight to 1 mm. Could the heights it measures be used to remove the parallax error from $F$?

# %% [markdown] solution
# **Answer.** Converting to metres hides the answer. What the correction needs is the displacement in pixels at each point, and that is the disparity itself, measured to $\sqrt2 \times 0.1 = 0.14$ pixel for one match. The displacement to be removed has a standard deviation of 0.07 pixel, so a correction from single matches of this quality adds more error than it removes. Averaging about five or more independent matches per patch, over which the height is constant, breaks even. A short baseline is bad for heights and good for registration, and both follow from the same factor $fb/Z^2$: the displacement per metre of height is the reciprocal of the depth uncertainty per pixel of disparity noise. Occlusion is a separate matter: ground that only one camera sees has no correct displacement at all.

# %% [markdown]
# ## A4. Registration from scratch, with a covariance
#
# Two steps.
#
# 1. **Phase correlation** for the whole-pixel part: the inverse transform of the normalised cross-power spectrum peaks at the displacement.
# 2. **Gauss–Newton** for the rest. Undo the current estimate, $W(\mathbf x) = \tilde L_\text{in}(\mathbf x - \hat{\boldsymbol\delta})$, and regress $W$ on $\big(\partial_xT, \partial_yT, 1, T\big)$ with $T = L_\text{out}$. The coefficients are $(g\Delta_x, g\Delta_y, a, g)$: the remaining displacement and the radiometric relation between the bands. Add $\Delta$ and repeat.
#
# The covariance of $\hat{\boldsymbol\delta}$ comes with the regression: $s^2(X^\top X)^{-1}$ for the two displacement coefficients, divided by $g^2$, with $s^2$ the residual variance.

# %%
def phase_correlation(moved, fixed):
    """Whole-pixel displacement (dx, dy) such that moved(x) = fixed(x + delta), up to gain and offset."""
    # >>> SOLUTION
    win = np.hanning(fixed.shape[0])[:, None] * np.hanning(fixed.shape[1])[None, :]
    A, B = (np.fft.fft2(win * (im - im.mean())) for im in (moved, fixed))
    cross = A * np.conj(B)
    corr = np.fft.ifft2(cross / (np.abs(cross) + 1e-3 * np.abs(cross).max())).real
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)          # peak at -delta
    wrap = lambda i, n: i - n if i > n // 2 else i
    return -float(wrap(ix, corr.shape[1])), -float(wrap(iy, corr.shape[0]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def register(moved, fixed, start=None, n_iter=8, margin=6):
    """Displacement of `moved` against `fixed` and its covariance from the residuals."""
    delta = np.array(phase_correlation(moved, fixed) if start is None else start, float)
    m = margin + int(np.ceil(np.abs(delta).max()))
    crop = (slice(m, -m), slice(m, -m))
    Ty, Tx = np.gradient(fixed)
    X = np.column_stack([Tx[crop].ravel(), Ty[crop].ravel(), np.ones(Tx[crop].size), fixed[crop].ravel()])
    XtX_inv = np.linalg.inv(X.T @ X)
    for _ in range(n_iter):
        # >>> SOLUTION
        W = ndimage.shift(moved, (delta[1], delta[0]), order=3, mode="nearest")     # W(x) = moved(x - delta)
        coef = XtX_inv @ (X.T @ W[crop].ravel())
        step = coef[:2] / coef[3]
        delta = delta + step
        # === STUB
        #| raise NotImplementedError("TODO")   # warp, regress, update delta; keep W, coef and step
        # <<< END
        if np.abs(step).max() < 1e-5:
            break
    resid = W[crop].ravel() - X @ coef
    s2 = resid @ resid / (resid.size - 4)
    return delta, s2 * XtX_inv[:2, :2] / coef[3] ** 2, dict(s=float(np.sqrt(s2)), gain=float(coef[3]), n=int(resid.size))

SD_IN, SD_OUT = 0.323, 0.500            # single-frame noise of the stand-in camera at the two radiances (Week 1.5)
big_in, big_out = L_in0, L_out0
errs, z2, sds, dF_extra = [], [], [], []
SIZE = 44                               # 32 x 32 pixels remain after the margin
for k in range(300):
    iy, ix = rng.integers(0, SHAPE[0] - SIZE, 2)
    true = rng.uniform(-0.5, 0.5, 2)
    block = (slice(iy, iy + SIZE), slice(ix, ix + SIZE))
    sub = ndimage.map_coordinates(big_in, [yy[block] + true[1], xx[block] + true[0]], order=5, mode="grid-wrap")
    moved = sub + SD_IN * rng.standard_normal(sub.shape)
    fixed = big_out[block] + SD_OUT * rng.standard_normal(sub.shape)
    est, C, info = register(moved, fixed, start=(0.0, 0.0))
    err = est - true
    errs.append(err); z2.append(err @ np.linalg.solve(C, err)); sds.append(np.sqrt(np.trace(C) / 2))
    gx, gy = (np.gradient(big_in[block])[i][6:-6, 6:-6] for i in (1, 0))
    dF_extra.append(np.mean((gx * err[0] + gy * err[1]) ** 2) / (1 - D) ** 2)
errs = np.array(errs)
sd_D = np.sqrt(SD_IN**2 + D**2 * SD_OUT**2)
bound = sd_D / (SIG_L / ELL * 32)
noise_F2 = sd_D**2 / (1 - D) ** 2
a4 = results["a4"] = dict(sd_actual=float(errs.std()), bias=errs.mean(0).tolist(), sd_reported=float(np.mean(sds)), bound=float(bound),
                          mean_z2=float(np.mean(z2)), cover95=float(np.mean(np.array(z2) < 5.991)), noise_F=float(np.sqrt(noise_F2)),
                          dF_rms=float(np.sqrt(np.mean(dF_extra))), dF_ratio=float(np.mean(dF_extra) / noise_F2), dF_ratio_theory=2 / 32**2)
coarse = phase_correlation(sample_at(L_in0, 7.0, -4.0)[100:228, 100:228], L_out0[100:228, 100:228])
a4["coarse"] = list(coarse)
print(f"phase correlation for a true displacement of (7, -4): {coarse}")
print(f"sd of the registration error: actual {a4['sd_actual']:.4f}, reported {a4['sd_reported']:.4f}, bound {bound:.4f} pixel")
print(f"mean squared Mahalanobis distance {a4['mean_z2']:.2f} (expected 2), 95 % ellipse covers {a4['cover95']:.3f}")
print(f"error of F it causes: rms {a4['dF_rms']:.4f} against noise {a4['noise_F']:.3f}; variance ratio {a4['dF_ratio']:.5f}, theory 2/N = {2 / 32**2:.5f}")

# %% [markdown]
# **Stop and explain.** A strongly textured canopy amplifies misregistration. Why is the error of $F$ caused by noise-limited registration nevertheless independent of the texture? What has to be true for the covariance to be honest?

# %% [markdown] solution
# **Answer.** The information about the displacement is the sum of squared gradients divided by the noise variance; the sensitivity of $F$ to the displacement is the gradient. Averaged over the pixels used, the two cancel, and what remains is the number of fitted parameters over the number of pixels: $2/N$ of the noise variance of $F$. For a thousand pixels that is nothing. The result needs the two bands to differ by a translation, a gain, an offset and white noise, and by nothing else. Parallax, lens distortion, leaves that moved between two exposures and real differences between the bands are not in that list. They are what A5 adds.

# %% [markdown]
# ## A5. A transform from matches, and what its covariance leaves out
#
# The cameras differ by a translation, a small rotation and a scale. Split the frame into patches, register each patch: that gives matches $(\mathbf x_i, \hat{\boldsymbol\delta}_i)$. Fit an affine displacement field $\boldsymbol\delta(\mathbf x) = A\,\boldsymbol\phi(\mathbf x)$, $\boldsymbol\phi = (1, x, y)$, by least squares. From the residuals of the fit: a match variance per axis, the covariance of the coefficients, and the standard uncertainty of the fitted displacement at each pixel.
#
# Do it twice: for a flat target, and for a canopy with relief (height sd 0.3 m, range 30 m), where parallax displaces $x$ by an amount that the affine field cannot follow. Then register the in-band image with the fitted field and compare the actual error of $F$ with the one predicted from (i) the covariance of the transform and (ii) the scatter of the matches.

# %%
def fit_affine(pts, disp):
    """Least-squares affine displacement field. Returns coefficients (3 x 2), residual sd per axis, (X^T X)^-1."""
    # >>> SOLUTION
    X = np.column_stack([np.ones(len(pts)), pts])
    Q = np.linalg.inv(X.T @ X)
    coef = Q @ X.T @ disp
    res = disp - X @ coef
    return coef, np.sqrt((res**2).sum(0) / (len(pts) - 3)), Q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sd_field(pts, s, Q):
    """Standard uncertainty (one column per axis) of the fitted displacement at the points."""
    # >>> SOLUTION
    X = np.column_stack([np.ones(len(pts)), pts])
    lev = np.einsum("ij,jk,ik->i", X, Q, X)
    return np.sqrt(lev)[:, None] * s[None, :]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

NF, PATCH = 384, 32
c0 = (NF - 1) / 2
ys, xs = np.mgrid[0:NF, 0:NF]
u, v = (xs - c0) / c0, (ys - c0) / c0                         # normalised coordinates
theta, scale = np.radians(0.02), 1.0002
off = 60
def affine_true(xs, ys):
    X, Y = xs - c0, ys - c0
    return 1.3 + (scale * np.cos(theta) - 1) * X - scale * np.sin(theta) * Y, -0.7 + scale * np.sin(theta) * X + (scale * np.cos(theta) - 1) * Y

SQ = 1 / np.sqrt(6)                                           # the mean of six frames
a5 = results["a5"] = {}
pix = np.column_stack([u.ravel(), v.ravel()])
for label, relief in (("flat", 0.0), ("relief", 1.0)):
    tx, ty = affine_true(xs, ys)
    tx = tx + relief * dx_par[off:off + NF, off:off + NF]
    moved = ndimage.map_coordinates(L_in0, [ys + off + ty, xs + off + tx], order=5, mode="grid-wrap") + SQ * SD_IN * rng.standard_normal((NF, NF))
    fixed = L_out0[off:off + NF, off:off + NF] + SQ * SD_OUT * rng.standard_normal((NF, NF))
    pts, disp, sd_match = [], [], []
    for iy in range(8, NF - PATCH - 8 + 1, PATCH):
        for ix in range(8, NF - PATCH - 8 + 1, PATCH):
            b = (slice(iy - 6, iy + PATCH + 6), slice(ix - 6, ix + PATCH + 6))
            dlt, C, _ = register(moved[b], fixed[b])
            pts.append((u[0, ix + PATCH // 2], v[iy + PATCH // 2, 0])); disp.append(dlt); sd_match.append(np.sqrt(np.trace(C) / 2))
    pts, disp = np.array(pts), np.array(disp)
    coef, s, Q = fit_affine(pts, disp)
    field = (np.column_stack([np.ones(pix.shape[0]), pix]) @ coef).reshape(NF, NF, 2)
    sdf = sd_field(pix, s, Q)
    left = np.stack([tx - field[..., 0], ty - field[..., 1]], -1)[20:-20, 20:-20]      # actual remaining displacement
    # a pixel of the fixed grid at x is found in the moved image at y with y + delta(y) = x
    yq, xq = ys.astype(float), xs.astype(float)
    Phi = lambda x, y: np.stack([np.ones_like(x), (x - c0) / c0, (y - c0) / c0], -1) @ coef
    for _ in range(4):
        d_ = Phi(xq, yq); xq, yq = xs - d_[..., 0], ys - d_[..., 1]
    reg = ndimage.map_coordinates(moved, [yq, xq], order=3, mode="nearest")
    clean_moved = ndimage.map_coordinates(L_in0, [ys + off + ty, xs + off + tx], order=5, mode="grid-wrap")
    reg_clean = ndimage.map_coordinates(clean_moved, [yq, xq], order=5, mode="nearest")
    eF = (retrieve(reg_clean, L_out0[off:off + NF, off:off + NF]) - 1.5)[20:-20, 20:-20]
    k = GAIN * CONTRAST / ELL
    row = a5[label] = dict(n=len(pts), s=s.tolist(), sd_match=float(np.mean(sd_match)), chi2=float(np.mean(s**2) / np.mean(np.square(sd_match))),
                           sd_transform=float(np.sqrt(np.mean(sdf**2))), sd_left=left.std((0, 1)).tolist(), rms_left=float(np.sqrt(np.mean(left**2))),
                           dF=rms(eF), dF_transform=float(k * np.sqrt(np.mean((sdf**2).sum(1)))), dF_scatter=float(k * np.sqrt(np.sum(s**2))),
                           dF_raw=rms(retrieve(clean_moved, L_out0[off:off + NF, off:off + NF])[20:-20, 20:-20] - 1.5),
                           noise=float(SQ * sd_D / (1 - D)), corner=float(np.sqrt(np.mean(sdf[0] ** 2))), centre=float(np.sqrt(np.mean(sdf[(NF // 2) * NF + NF // 2] ** 2))))
    print(f"{label:>7s}: {len(pts)} matches, residual sd (x, y) = {s.round(4)}, sd of one match from its own regression {row['sd_match']:.4f}, ratio of variances {row['chi2']:.1f}")
    print(f"         fitted displacement known to {row['sd_transform']:.4f} pixel (centre {row['centre']:.4f}, corner {row['corner']:.4f}); actually left over {left.std((0, 1)).round(4)}, mean {left.mean((0, 1)).round(4)}")
    print(f"         rms error of F: before {row['dF_raw']:.2f}, after {row['dF']:.4f}; predicted from the transform {row['dF_transform']:.4f}, from the match scatter {row['dF_scatter']:.4f}; noise {row['noise']:.3f}")

# %% [markdown]
# **Stop and explain.** For the canopy with relief, which of the two predictions is relevant for $F$, and which single number in the output tells you, without knowing the truth, that the transform is not the whole story?

# %% [markdown] solution
# **Answer.** The covariance of the transform states how well the *average* displacement field is known. It shrinks with the number of matches and says nothing about a pixel's departure from that field. With relief the departures dominate: along the baseline the displacement left at a pixel is about ten times the uncertainty of the transform, and the error of $F$ predicted from the transform is too small by a factor of eight. The scatter of the matches is the better proxy. It is still too small, by a quarter here: a patch averages the displacement over its own area and hides variation at a smaller scale, and only the small noise of the match is added on top. The warning sign is the ratio of the residual variance to the variance each match claims for itself. It would be one if the affine field and the noise were all there is; the flat target comes close (1.3, the excess being the rotation inside a patch and the smoothing of the noise by the interpolation), the canopy gives about 200. The uncertainty to carry into $F$ at pixel level is the covariance of the transform **plus** the structural variance, and the second part is correlated over the canopy's own height pattern.

# %% [markdown]
# ## A6. A dense mean–variance regression
#
# The task: from a retrieved map $\hat F$ and the canopy's reflectance contrast, predict the true map $F$ and its uncertainty. Each synthetic tile of $32 \times 32$ pixels has
#
# - $F = 1.5 + 0.3\,m + 0.3\,g(\mathbf x)$: a tile mean and a smooth pattern (correlation length 6 pixels);
# - independent noise of 0.26 per pixel (six frames);
# - one differential calibration error per tile, 0.2 % of the radiance or 0.207 in $F$;
# - one misregistration per tile, 0.04 pixel per axis, applied as an exact sub-pixel displacement.
#
# Given the input, the last two are errors **shared by the whole tile**. Everything is Gaussian, and to first order linear, so the exact posterior of $F$ can be computed and used as a yardstick.
#
# The README names Lightning-UQ-Box. It is not installed here; the network below is a small U-Net in plain torch with the same objective. Write the loss.

# %%
TILE = 32
S_N, S_D = 0.26, 0.04
S_C = 0.002 * 103.61                          # differential gain of Week 1.6
S_M, S_G, ELL_F = 0.3, 0.3, 6.0

def make_tiles(n, rng):
    """Return inputs (n, 2, T, T) and targets (n, T, T)."""
    full = (64, 64)
    t = grf(full, ELL, rng, n)
    F = 1.5 + S_M * rng.standard_normal((n, 1, 1)) + S_G * grf(full, ELL_F, rng, n)
    Li = R_IN * (1 + CONTRAST * t) + F
    dl = S_D * rng.standard_normal((2, n))
    F_hat = F + (sample_at(Li, dl[0], dl[1]) - Li) / (1 - D) + S_C * rng.standard_normal((n, 1, 1)) + S_N * rng.standard_normal((n, *full))
    c = (slice(None), slice(16, 48), slice(16, 48))
    return np.stack([F_hat[c] - 1.5, t[c]], 1).astype(np.float32), (F[c] - 1.5).astype(np.float32)

data_rng = np.random.default_rng(390)
X_tr, Y_tr = (torch.from_numpy(a) for a in make_tiles(3072, data_rng))
X_te_np, Y_te = make_tiles(400, data_rng)
X_te = torch.from_numpy(X_te_np)
X_tr = X_tr.to(memory_format=torch.channels_last)      # faster convolutions on a CPU

def gaussian_nll(mu, s, y):
    """Mean over pixels of the negative log density of N(mu, exp(s)), without the constant."""
    # >>> SOLUTION
    return 0.5 * (s + (y - mu) ** 2 * torch.exp(-s)).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.SiLU())

class UNet(nn.Module):
    """Two levels, one skip connection each. Returns a feature map of `ch` channels at full resolution."""
    def __init__(self, c_in, ch=16):
        super().__init__()
        self.e1, self.e2, self.e3 = block(c_in, ch), block(ch, 2 * ch), block(2 * ch, 2 * ch)
        self.d2, self.d1 = block(4 * ch, ch), block(2 * ch, ch)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
    def forward(self, x):
        pool = nn.functional.avg_pool2d
        a = self.e1(x); b = self.e2(pool(a, 2)); c = self.e3(pool(b, 2))
        return self.d1(torch.cat([a, self.up(self.d2(torch.cat([b, self.up(c)], 1)))], 1))

class MeanVariance(nn.Module):
    def __init__(self):
        super().__init__()
        self.body, self.head = UNet(2), nn.Conv2d(16, 2, 1)
    def forward(self, x):
        out = self.head(self.body(x))
        return out[:, 0], out[:, 1] - 2.0           # log-variance starts near exp(-2)

def train(model, loss_fn, steps, lr=3e-3, batch=16, seed=0):
    model = model.to(memory_format=torch.channels_last)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for k in range(steps):
        idx = torch.randint(0, len(X_tr), (batch,), generator=g)
        loss = loss_fn(model, X_tr[idx], Y_tr[idx], k / steps)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model

t0 = time.time()
torch.manual_seed(1)
mv = train(MeanVariance(), lambda m, x, y, _: gaussian_nll(*m(x), y), 900)
with torch.no_grad():
    mu_mv, s_mv = (a.numpy() for a in mv(X_te))
sd_mv = np.exp(0.5 * s_mv)
print(f"trained in {time.time() - t0:.0f} s")

# %% [markdown]
# The yardstick. For one tile with contrast gradients $\mathbf g_x, \mathbf g_y$ (stacked over pixels), the prior covariance of $F$ is $K = s_m^2\mathbf 1\mathbf 1^\top + s_g^2R$ and the error covariance is $N = s_n^2I + s_c^2\mathbf 1\mathbf 1^\top + s_\delta^2(Gc)^2(\mathbf g_x\mathbf g_x^\top + \mathbf g_y\mathbf g_y^\top)$, with $c$ the contrast. Write the posterior mean and covariance of the whole map.

# %%
jj, ii = np.mgrid[0:TILE, 0:TILE]
pos = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
dist2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
K_F = S_M**2 + S_G**2 * np.exp(-dist2 / (2 * ELL_F**2))

def exact_posterior(f_hat, t):
    """Posterior mean (vector) and covariance (matrix) of F - 1.5 for one tile, first order in the displacement."""
    gy, gx = np.gradient(t)
    gx, gy = gx.ravel() * GAIN * CONTRAST, gy.ravel() * GAIN * CONTRAST
    # >>> SOLUTION
    N = S_N**2 * np.eye(TILE**2) + S_C**2 + S_D**2 * (np.outer(gx, gx) + np.outer(gy, gy))
    A = np.linalg.solve(K_F + N, K_F).T
    return A @ f_hat.ravel(), K_F - A @ K_F
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

PLOT = np.zeros((TILE, TILE), bool); PLOT[8:24, 8:24] = True
w_plot = PLOT.ravel() / PLOT.sum()
N_EX = 80
ex_mu, ex_sd, ex_plot = np.empty((N_EX, TILE, TILE)), np.empty((N_EX, TILE, TILE)), np.empty(N_EX)
for k in range(N_EX):
    m_, S_ = exact_posterior(X_te_np[k, 0].astype(float), X_te_np[k, 1].astype(float))
    ex_mu[k], ex_sd[k], ex_plot[k] = m_.reshape(TILE, TILE), np.sqrt(np.diag(S_)).reshape(TILE, TILE), np.sqrt(w_plot @ S_ @ w_plot)

Z95 = 1.959964
err_mv = mu_mv - Y_te
cov_px = float(np.mean(np.abs(err_mv) < Z95 * sd_mv))
a6 = results["a6"] = dict(rmse_input=rms(X_te_np[:, 0] - Y_te), rmse=rms(err_mv), rmse_exact=rms(ex_mu - Y_te[:N_EX]),
                          mean_sd=float(np.sqrt(np.mean(sd_mv**2))), mean_sd_exact=float(np.sqrt(np.mean(ex_sd**2))), z2=float(np.mean((err_mv / sd_mv) ** 2)),
                          cover=cov_px, corr_sd=float(np.corrcoef(sd_mv[:N_EX].ravel(), ex_sd.ravel())[0, 1]),
                          crps=float(np.mean(ev.crps_gaussian(mu_mv, sd_mv, Y_te))))
flat = err_mv - err_mv.mean(0)
a6["err_corr"] = {str(h): float(np.mean(flat[:, :, h:] * flat[:, :, :-h]) / np.mean(flat**2)) for h in (1, 4, 16)}
print(f"rms error: input map {a6['rmse_input']:.3f}, network {a6['rmse']:.3f}, exact posterior {a6['rmse_exact']:.3f}")
print(f"stated sd (rms): network {a6['mean_sd']:.3f}, exact {a6['mean_sd_exact']:.3f}; correlation of the two sd maps {a6['corr_sd']:.2f}")
print(f"per pixel: mean squared standardised error {a6['z2']:.3f}, 95 % interval covers {a6['cover']:.3f}")
print("correlation of the network's errors at lag 1, 4, 16 pixels:", {k: round(v, 2) for k, v in a6["err_corr"].items()})

# %% [markdown]
# ## A7. Coherent samples
#
# A user wants the mean of $F$ over the central $16 \times 16$ plot. Three ways:
#
# 1. **Independent pixels**: the map of $\sigma$ from A6 and $\sigma_{\bar F}^2 = \sum\sigma_i^2/N^2$.
# 2. **A conditional variational autoencoder in the manner of the probabilistic U-Net**: a latent vector $\mathbf z$ is drawn **once per map** and broadcast to all pixels. A prior network gives $p(\mathbf z \mid x)$, a posterior network $q(\mathbf z \mid x, y)$ is used in training only, and the loss is the negative evidence lower bound: reconstruction (sum over pixels) plus $\mathrm{KL}(q\,\Vert\,p)$.
# 3. **The exact posterior**.
#
# Write the KL divergence of two diagonal normal distributions and the function that draws maps.

# %%
def kl_diag(m1, s1, m0, s0):
    """KL( N(m1, exp(s1)) || N(m0, exp(s0)) ), summed over the last axis; s are log-variances."""
    # >>> SOLUTION
    return 0.5 * (s0 - s1 + (torch.exp(s1) + (m1 - m0) ** 2) * torch.exp(-s0) - 1).sum(-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

Z_DIM = 4

class Encoder(nn.Module):
    """Map to mean and log-variance of the latent vector."""
    def __init__(self, c_in, ch=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, ch, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.out = nn.Linear(2 * ch, 2 * Z_DIM)
    def forward(self, x):
        h = self.net(x)
        h = self.out(torch.cat([h.mean((2, 3)), h.std((2, 3))], 1))
        return h[:, :Z_DIM], h[:, Z_DIM:].clamp(-8, 4)

class ProbUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = UNet(2)
        self.prior, self.post = Encoder(2), Encoder(5)
        self.comb = nn.Sequential(nn.Conv2d(16 + Z_DIM, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 2, 1))
    def decode(self, feat, z):
        out = self.comb(torch.cat([feat, z[:, :, None, None].expand(-1, -1, *feat.shape[2:])], 1))
        return out[:, 0], out[:, 1] - 2.0
    def loss(self, x, y, frac):
        m0, s0 = self.prior(x)
        resid = (y - x[:, 0])[:, None]                         # what the latent has to explain
        gx = nn.functional.pad(x[:, 1:, :, 2:] - x[:, 1:, :, :-2], (1, 1, 0, 0))
        gy = nn.functional.pad(x[:, 1:, 2:, :] - x[:, 1:, :-2, :], (0, 0, 1, 1))
        m1, s1 = self.post(torch.cat([resid, resid * gx, resid * gy, x[:, 1:], x[:, :1]], 1))
        z = m1 + torch.exp(0.5 * s1) * torch.randn_like(m1)
        mu, s = self.decode(self.body(x), z)
        n_pix = y[0].numel()
        beta = min(1.0, 4 * frac)                              # the KL term is switched on during the first quarter
        return gaussian_nll(mu, s, y) + beta * kl_diag(m1, s1, m0, s0).mean() / n_pix

def draw_maps(model, x, n_draws, gen):
    """Draws (n_draws, n_tiles, T, T) of the decoder mean, one latent vector per map, and the decoder's pixel variances."""
    with torch.no_grad():
        feat = model.body(x)
        m0, s0 = model.prior(x)
        mus, vs = [], []
        for _ in range(n_draws):
            # >>> SOLUTION
            z = m0 + torch.exp(0.5 * s0) * torch.randn(m0.shape, generator=gen)
            mu, s = model.decode(feat, z)
            # === STUB
            #| raise NotImplementedError("TODO")   # one z per tile from the prior network, then decode
            # <<< END
            mus.append(mu.numpy()); vs.append(np.exp(s.numpy()))
    return np.stack(mus), np.stack(vs)

t0 = time.time()
torch.manual_seed(2)
pu = train(ProbUNet(), lambda m, x, y, frac: m.loss(x, y, frac), 1200, seed=1)
print(f"trained in {time.time() - t0:.0f} s")
mus, vs = draw_maps(pu, X_te, 60, torch.Generator().manual_seed(3))

# %%
truth_plot = Y_te[:, PLOT].mean(1)
n_plot = int(PLOT.sum())
px_noise = np.sqrt(vs) * np.random.default_rng(4).standard_normal(vs.shape)
# >>> SOLUTION
plot_mv, sd_ind = mu_mv[:, PLOT].mean(1), np.sqrt((sd_mv[:, PLOT] ** 2).sum(1)) / n_plot
plot_draws = (mus + px_noise)[:, :, PLOT].mean(-1)           # (draws, tiles): the plot mean of each drawn map
# === STUB
#| plot_mv, sd_ind = ..., ...   # TODO: plot mean of the A6 network and its sd under independent pixels
#| plot_draws = ...             # TODO: plot mean of every drawn map, pixel noise included
# <<< END
plot_pu, sd_pu = plot_draws.mean(0), plot_draws.std(0, ddof=1)
draw_sd_px = (mus + px_noise).std(0, ddof=1)
shuffled = np.random.default_rng(5).permuted((mus + px_noise)[:, :100, PLOT], axis=0).mean(-1)      # each pixel shuffled over the draws
def report(est, sd, truth):
    e = est - truth
    return dict(rmse=rms(e), sd=float(np.sqrt(np.mean(sd**2))), z2=float(np.mean((e / sd) ** 2)), cover=float(np.mean(np.abs(e) < Z95 * sd)))
ex_plot_mu = ex_mu[:, PLOT].mean(1)
a7 = results["a7"] = dict(independent=report(plot_mv, sd_ind, truth_plot), prob_unet=report(plot_pu, sd_pu, truth_plot),
                          exact=report(ex_plot_mu, ex_plot, truth_plot[:N_EX]), px_z2=float(np.mean(((mus.mean(0) - Y_te) / draw_sd_px) ** 2)),
                          px_cover=float(np.mean(np.abs(mus.mean(0) - Y_te) < Z95 * draw_sd_px)), px_sd=float(np.sqrt(np.mean(draw_sd_px**2))),
                          shuffled_sd=float(np.sqrt(np.mean(shuffled.std(0, ddof=1) ** 2))),
                          rmse_px=rms(mus.mean(0) - Y_te), coherent_share=float(np.mean(mus.var(0)) / np.mean(mus.var(0) + vs.mean(0))))
# calibrating at the level of use: the plot errors of 200 held-out tiles, applied to the other 200
half = np.arange(len(truth_plot)) < 200
sd_emp = np.full(200, rms((plot_mv - truth_plot)[half]))
a7["held_out"] = report(plot_mv[~half], sd_emp, truth_plot[~half])
print(f"{'plot mean from':>22s} {'rms error':>10s} {'stated sd':>10s} {'mean z^2':>9s} {'95 % covers':>12s}")
for key in ("independent", "prob_unet", "exact", "held_out"):
    q = a7[key]
    print(f"{key:>22s} {q['rmse']:10.3f} {q['sd']:10.4f} {q['z2']:9.2f} {q['cover']:12.3f}")
print(f"probabilistic U-Net per pixel: rms error {a7['rmse_px']:.3f}, sd {a7['px_sd']:.3f}, mean z^2 {a7['px_z2']:.2f}, coverage {a7['px_cover']:.3f}")
print(f"the same draws with every pixel shuffled over the draws: sd of the plot mean {a7['shuffled_sd']:.4f}")

fig, ax = plt.subplots(2, 4, figsize=(12, 5.6))
vmin, vmax = -1, 1
for a, im, title in zip(ax[0], (X_te_np[0, 0], Y_te[0], mu_mv[0], sd_mv[0]), ("retrieved map", "truth", "network mean", "network sd")):
    a.imshow(im, cmap="viridis", vmin=None if "sd" in title else vmin, vmax=None if "sd" in title else vmax); a.set_title(title); a.axis("off")
for k in range(3):
    ax[1, k].imshow(mus[k, 0] - mus[:, 0].mean(0), cmap="RdBu_r", vmin=-0.5, vmax=0.5); ax[1, k].set_title(f"coherent draw {k + 1} minus mean"); ax[1, k].axis("off")
ax[1, 3].imshow(px_noise[0, 0], cmap="RdBu_r", vmin=-0.5, vmax=0.5); ax[1, 3].set_title("independent pixels"); ax[1, 3].axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The mean–variance network is close to calibrated pixel by pixel. Why does nothing in its training loss tell it, or you, that the plot-level statement is wrong? What does shuffling the draws show?

# %% [markdown] solution
# **Answer.** Its loss is a sum of one-pixel scores. Among all product distributions the one with the correct marginals minimises it, whatever the joint distribution is, so a network with perfectly honest pixels has reached the optimum with errors that are shared by the whole tile. Correlation never enters the loss, and no per-pixel reliability diagram can show it. Shuffling the draws pixel by pixel keeps every marginal distribution and destroys the joint one; the standard deviation of the plot mean then collapses to the independent-pixel value. The information about the plot is in which values occur **together**. The network of the second row is not perfect: its stated 0.16 is below its actual error of 0.19, and its interval covers about 90 %. That is a far smaller failure than 15 %, and it has to be measured like any other. Two remedies were used: a model whose latent vector is common to the map, and the plain one of measuring the error at the level at which the result is used, on held-out plots. The second needs no generative model. It does need held-out plots with truth, and it holds only for plots of that size.

# %% [markdown]
# # Part B — Your own frames
#
# ## B1. Registration between the two bands
#
# The cells use your flight frames if `UQCOURSE_DATA` is set, otherwise the synthetic stand-in. First question, before any registration: is there a displacement, and is there texture to measure it with? The texture is judged by the gradient variance of the out-of-band image in excess of its noise, and by the standard uncertainty that the regression of A4 reports for patches of the frame.

# %%
standin = data.using_standin()
own = results["own"] = dict(standin=standin)
print("synthetic stand-in" if standin else "your data")
coeff = {}
for lev in data.load_calibration():
    coeff.setdefault(lev.camera, []).append((lev.roi_means().mean() - lev.dark_level(), lev.radiance_ref))
coeff = {cam: float(np.sum([s_ * L_ for s_, L_ in v_]) / np.sum([s_**2 for s_, _ in v_])) for cam, v_ in coeff.items()}
dark = {lev.camera: lev.dark_level() for lev in data.load_calibration()}
manifest = data.load_manifest()
flight = manifest["flights"][0]
frames = data.load_flight_frames(flight["name"], limit=12)
rad = {cam: coeff[cam] * (frames[cam] - dark[cam]) for cam in frames}

def matches_on_grid(moved, fixed, patch):
    """Register patch by patch. Returns centres in pixels, displacements and reported sds."""
    pts, disp, sd_ = [], [], []
    stride = max(patch, min(moved.shape) // 12)                     # at most about a dozen patches along the short side
    for iy in range(6, moved.shape[0] - patch - 5, stride):
        for ix in range(6, moved.shape[1] - patch - 5, stride):
            b = (slice(iy - 6, iy + patch + 6), slice(ix - 6, ix + patch + 6))
            try:
                dlt, C, _ = register(moved[b], fixed[b], start=start_global)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if np.all(np.isfinite(dlt)) and np.abs(dlt - np.array(start_global)).max() < 3:
                pts.append((ix + patch / 2, iy + patch / 2)); disp.append(dlt); sd_.append(np.sqrt(np.trace(C) / 2))
    return np.array(pts), np.array(disp), np.array(sd_)

if rad["in"].shape[1:] == rad["out"].shape[1:]:
    mean_in, mean_out = rad["in"].mean(0), rad["out"].mean(0)
    if not standin:
        mean_in, mean_out = rad["in"][0], rad["out"][0]            # a moving platform: one simultaneous pair
        cy, cx = (max(0, n_ // 2 - 512) for n_ in mean_in.shape)   # the central 1024 x 1024 pixels at most
        mean_in, mean_out = (im[cy:cy + 1024, cx:cx + 1024] for im in (mean_in, mean_out))
    sm = ndimage.gaussian_filter(mean_out, 1.0)
    grad_rel = np.hypot(*np.gradient(sm)) / sm.mean()
    start_global = phase_correlation(mean_in, mean_out)
    gl, gC, ginfo = register(mean_in, mean_out, start=start_global)
    patch = 20 if min(mean_in.shape) < 200 else 64
    pts, disp, sdm = matches_on_grid(mean_in, mean_out, patch)
    own.update(rel_gradient=float(np.sqrt(np.mean(grad_rel**2))), global_shift=gl.tolist(), global_sd=np.sqrt(np.diag(gC)).tolist(),
               n_matches=len(pts), patch_sd=float(np.median(sdm)) if len(pts) else None,
               patch_scatter=disp.std(0, ddof=1).tolist() if len(pts) > 2 else None)
    print(f"relative gradient of L_out: {100 * own['rel_gradient']:.2f} % per pixel (the canopy of Part A: {100 * CONTRAST / ELL * np.sqrt(2):.1f} %)")
    print(f"displacement of the whole frame (x, y): {gl.round(4)} +- {np.sqrt(np.diag(gC)).round(4)} pixel")
    print(f"{len(pts)} patches of {patch} pixels: median reported sd {own['patch_sd']:.3f} pixel, scatter {disp.std(0, ddof=1).round(3)}")
    if standin:                                                        # the same scene without noise, with and without the fluorescence hot spot
        vy, vx = np.mgrid[0:64, 0:80]
        rr = 0.40 + 0.05 * np.sin(vx / 11.0) * np.cos(vy / 7.0)
        hot = 1.0 + np.exp(-((vx - 50) ** 2 + (vy - 30) ** 2) / 200.0)
        own["noise_free"] = {k: register(rr * SC.E_in / np.pi + f_, rr * E_OUT / np.pi + f_, start=(0, 0))[0].tolist() for k, f_ in (("hot_spot", hot), ("uniform_F", 1.0))}
        print("noise-free, no displacement: with the hot spot", np.round(own["noise_free"]["hot_spot"], 3), " with uniform F", np.round(own["noise_free"]["uniform_F"], 3))
else:
    own["skipped"] = "the frames of the two cameras differ in shape"
    print(own["skipped"], "- crop both to a common region first")

# %% [markdown] solution
# **What the stand-in contains.** Its two cameras and all its frames look at the same ground on the same grid: there is no displacement to find. Its reflectance is a smooth wave with a period of about 70 pixels, so that a patch of 20 pixels has hardly any structure in one direction or the other, and the displacement of the whole frame is significant against its own reported uncertainty although the truth is zero. The cause is the fluorescence hot spot: it is a difference between the bands that is neither gain nor offset, and the regression explains part of it as a displacement. The noise-free check shows it: with uniform fluorescence the displacement is zero, with the hot spot it is not. The covariance does not know about that.

# %% [markdown]
# **A textured and displaced copy, in memory.** With the stand-in, the next cell makes its own pair: a scene with the stand-in's calibration and noise, the canopy texture of Part A, and an in-band camera displaced by a translation, a rotation and the parallax of a canopy with relief. Nothing is written to the data folder. **With your own data the cell uses your frames as they are.**
#
# Use your functions from A4 and A5: match, fit the affine field, form the registration covariance, and propagate it to $F$ per pixel with the local gradients: $u^2(\delta F) = \mathbf g^\top\Sigma_\delta\,\mathbf g/(1-d)^2$.

# %%
if standin:
    NB = 256
    tx, ty = affine_true(xs, ys)
    tx = tx + dx_par[off:off + NF, off:off + NF]
    moved_true = ndimage.map_coordinates(L_in0, [ys + off + ty, xs + off + tx], order=5, mode="grid-wrap")[:NB, :NB]
    pair_out_true = L_out0[off:off + NB, off:off + NB]
    K_DN = 0.5
    shot = lambda L, cam: L + coeff[cam] * np.sqrt(K_DN * L / coeff[cam] + 16.0) * rng.standard_normal(L.shape)
    pair_in, pair_out, pair_source = shot(moved_true, "in"), shot(pair_out_true, "out"), "displaced and textured copy in memory (synthetic)"
elif "skipped" not in own:
    pair_in, pair_out, pair_source = mean_in, mean_out, "your first frame pair"
else:
    pair_in = None
if pair_in is not None:
    start_global = phase_correlation(pair_in, pair_out)
    patch = 32 if min(pair_in.shape) >= 128 else 20
    pts, disp, sdm = matches_on_grid(pair_in, pair_out, patch)
    good = np.all(np.abs(disp - np.median(disp, 0)) < 6 * 1.4826 * np.median(np.abs(disp - np.median(disp, 0)), 0) + 0.5, axis=1)
    pts, disp, sdm = pts[good], disp[good], sdm[good]
    assert len(pts) >= 6, "fewer than six usable matches: too little texture for an affine fit"
    ny, nx = pair_in.shape
    norm = lambda q: (q - np.array([nx / 2, ny / 2])) / np.array([nx / 2, ny / 2])
    # >>> SOLUTION
    coef, s, Q = fit_affine(norm(pts), disp)
    yy_, xx_ = np.mgrid[0:ny, 0:nx]
    px_all = norm(np.column_stack([xx_.ravel(), yy_.ravel()]).astype(float))
    var_transform = sd_field(px_all, s, Q) ** 2                             # per axis
    var_structure = np.clip(s**2 - np.median(sdm) ** 2, 0, None)            # scatter beyond what each match claims
    # === STUB
    #| coef, s, Q = ...         # TODO: affine fit of the matches, in normalised coordinates norm(pts)
    #| px_all = ...             # TODO: normalised coordinates of all pixels, (ny * nx, 2), x first
    #| var_transform = ...      # TODO: variance of the fitted displacement per pixel and axis
    #| var_structure = ...      # TODO: variance of the residuals beyond the matches' own variance, per axis (not below 0)
    # <<< END
    smo = ndimage.gaussian_filter(pair_out, 1.0)
    gyo, gxo = np.gradient(smo)
    d_use = float(flight["irradiance"]["E_in"] / flight["irradiance"]["E_out"]) if flight.get("irradiance") else D
    g2 = np.column_stack([gxo.ravel() ** 2, gyo.ravel() ** 2]) * (d_use / (1 - d_use)) ** 2
    uF_t, uF_s = np.sqrt((g2 * var_transform).sum(1)), np.sqrt((g2 * (var_transform + var_structure)).sum(1))
    own["pair"] = dict(source=pair_source, n=len(pts), s=s.tolist(), sd_match=float(np.median(sdm)), sd_transform=float(np.sqrt(var_transform.mean())),
                       ratio=float(np.mean(s**2) / np.median(sdm) ** 2), uF_transform=rms(uF_t), uF_total=rms(uF_s))
    print(pair_source)
    print(f"{len(pts)} matches; translation at the centre {coef[0].round(3)}; residual sd (x, y) {s.round(3)}; median sd of one match {np.median(sdm):.4f}")
    print(f"uncertainty of F from registration, rms over pixels: {rms(uF_t):.3f} (transform only), {rms(uF_s):.3f} (with the structural part)")
    if standin:
        yq, xq = yy_.astype(float), xx_.astype(float)
        for _ in range(4):
            d_ = np.column_stack([np.ones(ny * nx), norm(np.column_stack([xq.ravel(), yq.ravel()]))]) @ coef
            xq, yq = xx_ - d_[:, 0].reshape(ny, nx), yy_ - d_[:, 1].reshape(ny, nx)
        regd = ndimage.map_coordinates(moved_true, [yq, xq], order=5, mode="nearest")
        own["pair"]["actual"] = rms((retrieve(regd, pair_out_true) - 1.5)[16:-16, 16:-16])
        print(f"actual rms error of F from what registration left over: {own['pair']['actual']:.3f}")
        p16, d16, s16 = matches_on_grid(pair_in, pair_out, 16)
        own["pair"].update(s16=fit_affine(norm(p16), d16)[1].tolist(), sd_match16=float(np.median(s16)))
        print(f"with patches of 16 pixels: residual sd {np.round(own['pair']['s16'], 3)}, median sd of one match {own['pair']['sd_match16']:.4f}")

# %% [markdown] solution
# **Reading the result.** The structural part dominates, and it still falls short of the actual error by about a half: patches of 32 pixels average over the canopy's height pattern (correlation length 12 pixels), and the smoothing used for the gradients lowers them. The registration covariance from matches is therefore a lower estimate for a canopy with relief finer than the patches. Patches of 16 pixels resolve more of the relief (residual sd along the baseline 0.063 against 0.040 pixel; the truth is 0.07) and make each match twice as noisy (0.010 against 0.004).

# %% [markdown]
# ## B2. Per frame, or on the orthomosaic?
#
# The filters shift with the angle of incidence, so a ground point has a different band depth in every frame that saw it (Week 1.7). A mosaic blends those frames, and the blended pixel has no single view angle.
#
# First the manifest's own orthomosaic, if its grid matches the frames. Then a flight simulated **in memory** over a textured field: the depth map is measured on the reference frames of the manifest, as in Week 1.7, and the frame noise is the stand-in camera's. The reflectance of every ground point falls by 3 % from the centre to the corner of the view (an assumed directional or vignetting residual, the same in both bands). Each ground point is seen by up to 16 frames.
#
# Write four retrievals: per frame with the depth of each pixel, then blended; from the blended radiances with the centre's depth; with the mean depth of the frame; and with the blended depth of each ground point, $\langle d\rangle = \sum_k w_kd_k$.

# %%
ortho = data.load_orthomosaic(flight["name"])
if ortho and ortho["in"][0].shape == rad["in"].shape[1:] and flight.get("irradiance"):
    Lo = {cam: coeff[cam] * (ortho[cam][0] - dark[cam]) for cam in ortho}
    dd = flight["irradiance"]["E_in"] / flight["irradiance"]["E_out"]
    diff = retrieve(Lo["in"], Lo["out"], dd) - retrieve(rad["in"], rad["out"], dd).mean(0)
    own["ortho_vs_frames"] = float(np.abs(diff).max())
    print(f"manifest orthomosaic against the mean of the per-frame maps: largest difference {own['ortho_vs_frames']:.1e} (rounding of the frames to whole DN)")
else:
    print("no orthomosaic on the grid of the frames: the direct comparison needs the camera positions of your flight")

ref = data.load_reference_frames(manifest=manifest)
d_map = None
if ref and ref["roi"] == (slice(None), slice(None)):
    ratio = (coeff["in"] * (ref["frames"]["in"].mean(0) - dark["in"])) / (coeff["out"] * (ref["frames"]["out"].mean(0) - dark["out"]))
    ny, nx = ratio.shape
    vv, uu = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    P = np.column_stack([np.ones(ny * nx), uu.ravel()**2, vv.ravel()**2, uu.ravel()**4, (uu * vv).ravel()**2, vv.ravel()**4])
    d_map = (P @ np.linalg.lstsq(P, ratio.ravel(), rcond=None)[0]).reshape(ny, nx)
    print(f"band depth from the reference: centre {d_map[ny // 2, nx // 2]:.4f}, corners {d_map[[0, 0, -1, -1], [0, -1, 0, -1]].mean():.4f}, mean {d_map.mean():.4f}")
if d_map is None or d_map.size > 2e5:
    d_map = None
    print("no reference that fills the (small) frame: B2's simulation is skipped")

# %%
if d_map is not None:
    KAPPA = 0.03
    sy, sx = ny // 4, nx // 4
    GY, GX = ny + 7 * sy, nx + 7 * sx
    ground_r = SC.r * (1 + CONTRAST * grf((GY, GX), ELL, rng)[0])
    ground_F = 1.5 + 0.3 * grf((GY, GX), 15.0, rng)[0]
    falloff = 1 - KAPPA * (uu**2 + vv**2) / 2
    feather = np.outer(np.hanning(ny + 2)[1:-1], np.hanning(nx + 2)[1:-1])
    out_b2 = own["b2"] = dict(kappa=KAPPA, d_centre=float(d_map[ny // 2, nx // 2]), d_corner=float(d_map[[0, 0, -1, -1], [0, -1, 0, -1]].mean()), d_mean=float(d_map.mean()))
    for blend, wt in (("average", np.ones((ny, nx))), ("feathered", feather)):
        rb = np.random.default_rng(77)
        acc = {k: np.zeros((GY, GX)) for k in ("w", "in", "out", "d", "F", "R", "dR", "in0", "out0", "F0")}
        for a_ in range(8):
            for b_ in range(8):
                win = (slice(a_ * sy, a_ * sy + ny), slice(b_ * sx, b_ * sx + nx))
                R_ = ground_r[win] * falloff * E_OUT / np.pi
                Lin, Lout = d_map * R_ + ground_F[win], R_ + ground_F[win]
                nin, nout = Lin + SD_IN * rb.standard_normal(Lin.shape), Lout + SD_OUT * rb.standard_normal(Lin.shape)
                for key, val in (("w", 1.0), ("in", nin), ("out", nout), ("d", d_map), ("F", retrieve(nin, nout, d_map)),
                                 ("R", R_), ("dR", d_map * R_), ("in0", Lin), ("out0", Lout), ("F0", retrieve(Lin, Lout, d_map))):
                    acc[key][win] += wt * val
        mos = {k: v_ / np.maximum(acc["w"], 1e-12) for k, v_ in acc.items() if k != "w"}
        inner = (slice(ny - sy, GY - ny + sy), slice(nx - sx, GX - nx + sx))          # seen by 16 frames
        # >>> SOLUTION
        maps = dict(per_frame=mos["F"], ortho_centre=retrieve(mos["in"], mos["out"], out_b2["d_centre"]),
                    ortho_mean=retrieve(mos["in"], mos["out"], out_b2["d_mean"]), ortho_blended=retrieve(mos["in"], mos["out"], mos["d"]))
        cov_term = (mos["dR"] - mos["d"] * mos["R"]) / (1 - mos["d"])                    # Cov_w(d, R) / (1 - <d>)
        # === STUB
        #| maps = dict(per_frame=..., ortho_centre=..., ortho_mean=..., ortho_blended=...)   # TODO
        #| cov_term = ...     # TODO: the predicted error of ortho_blended, from mos["dR"], mos["d"], mos["R"]
        # <<< END
        row = out_b2[blend] = {k: dict(bias=float((m_ - ground_F)[inner].mean()), sd=float((m_ - ground_F)[inner].std())) for k, m_ in maps.items()}
        clean = retrieve(mos["in0"], mos["out0"], mos["d"]) - ground_F
        row.update(cov_term=float(cov_term[inner].mean()), clean_blended=float(clean[inner].mean()), cov_check=float(np.abs(clean - cov_term)[inner].max()),
                   d_blend=[float(mos["d"][inner].min()), float(mos["d"][inner].max())])
        print(f"\n{blend}: blended depth between {row['d_blend'][0]:.4f} and {row['d_blend'][1]:.4f}")
        for k in maps:
            print(f"   {k:>14s}: bias {row[k]['bias']:+.3f}, sd {row[k]['sd']:.3f}")
        print(f"   covariance term {row['cov_term']:+.4f}, error of the noise-free blended retrieval {row['clean_blended']:+.4f}")

# %% [markdown]
# **Stop and explain.** Which information about the mosaic would make retrieval on it as good as retrieval per frame, and what is left even then?

# %% [markdown] solution
# **Answer.** The blending weights, or equivalently the blended band depth of each ground point. The retrieval is linear in the radiances, and if the reflected light of a point were the same in all frames, $\langle L_\text{in}\rangle - \langle d\rangle\langle L_\text{out}\rangle = (1 - \langle d\rangle)F$ exactly. If the mosaicking software does not export the weights, using the depth of the frame's centre costs more than the signal (bias $-4.0$ with plain averaging, $-2.0$ with feathering). The mean depth of the frame happens to be right for a plain average over regularly spaced views, and is wrong by $+2.0$ as soon as the software weights the centre of each frame more. What is left with the correct blended depth is the covariance, over the frames that saw a point, of the band depth and the reflected radiance. Here both change with the distance from the centre of the view, and the product is small. Per frame it does not arise. Retrieving per frame and mosaicking the map of $F$ costs nothing but the order of the two steps.

# %% [markdown]
# **For your notes on your own instrument**
#
# 1. What are the baseline, the focal length in pixels and the flight height? Compute the parallax per metre of canopy height, in pixels, and compare it with the displacement that costs 10 % of $F$ for the gradient printed in B1.
# 2. Are the two cameras triggered at the same instant? A delay of $\tau$ at a ground speed $v$ is a displacement of $v\tau$ along track.
# 3. Plot the residuals of your matches as arrows over the frame. Do they follow the lens (radial), the canopy (height), or nothing?
# 4. Which depth does your present processing use on the orthomosaic, and can the software export the frames' footprints or weights?
# 5. Do you select sunlit pixels by a threshold in one band? Then the bias of A2 applies with your own $|\boldsymbol\delta|$.

# %% [markdown] solution
# **Pointers.** (1) Parallax per metre is $fb/Z^2$; with the assumed geometry 0.22 pixel. (2) At 5 m/s and a pixel of 1.5 cm on the ground, 1 ms is a third of a pixel: synchronisation is a registration problem. (3) A radial pattern is calibration of the lenses and can be removed once for all flights; a pattern that follows the canopy cannot. (4) If the weights cannot be exported, retrieve per frame. (5) Select on a smoothed image or on the sum of both registered bands, and test the choice by displacing one band on purpose by a known amount.

# %%
results["runtime_s"] = time.time() - T_START
print(f"{results['runtime_s']:.0f} s")
save_results(results)
