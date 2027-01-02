# %% [markdown]
# # Lab 5.2 — The covariance of a bundle adjustment
#
# **Practice, 6 h.** Part A, from scratch: the collinearity equations and their Jacobian, a sparse Gauss–Newton adjustment with the Schur complement, marginals against Monte Carlo, the seven gauge freedoms, ground control against camera positions, and the base–height relation. Part B, with the library: the same block in GTSAM, and incremental smoothing along the flight. Part C: an exchange format for a real block, tried on a synthetic example.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.2` marks it.
#
# **All flights in this lab are simulated.** Focal length, noise levels and GNSS quality are assumed values, chosen to be plausible for a small aircraft; they are not properties of your system.
#
# **Conventions, used everywhere below.**
#
# - World frame $W$: $X$ east, $Y$ north, $Z$ up, in metres. Camera frame $C$: $x$ to the right of the image, $y$ down the image, $z$ along the viewing direction.
# - A pose is $(R, \mathbf C)$ with $\mathbf X_W = R\,\mathbf X_C + \mathbf C$. $R$ takes camera coordinates to world coordinates and $\mathbf C$ is the projection centre in the world frame.
# - A perturbation of a pose is $R \leftarrow R\exp([\boldsymbol\omega]_\times)$ with $\boldsymbol\omega$ in the **camera** frame, in radians, and $\mathbf C \leftarrow \mathbf C + \delta\mathbf C$ in the **world** frame. Order of the six parameters: $(\boldsymbol\omega, \delta\mathbf C)$.
# - Pixel coordinates $(u, v)$ are counted from the principal point, and the lens has no distortion, unless a part says otherwise.

# %%
import csv
import os
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation

from uqcourse import data
from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}

F_PX = 2000.0                    # focal length, pixels (assumed)
WIDTH, LENGTH = 2000, 1500       # image size across and along the flight direction, pixels
HEIGHT = 30.0                    # flying height above the mean ground, metres
SIG_PX = 0.3                     # noise of one image coordinate, pixels (assumed)
SIG_GCP = np.array([0.010, 0.010, 0.015])    # surveyed control points, metres (assumed)
SIG_GNSS = np.array([0.020, 0.020, 0.030])   # camera positions, metres, independent between images (assumed)

# %% [markdown]
# ## The simulated block (given)
#
# Four parallel strips of seven images, flown north at 30 m above ground. The footprint is 30 m by 22.5 m; the base between images is 4.5 m (80 % forward overlap) and the strips are 12 m apart (60 % side overlap). The attitude scatters by 2° about nadir. The ground has gentle relief. The first five points are marked as possible control points: four near the corners and one in the centre.

# %%
NADIR = np.diag([1.0, -1.0, -1.0])           # camera x = east, camera y = south, camera z = down

def make_block(seed=52, n_strips=4, n_images=7, base=4.5, spacing=12.0, n_points=300, tilt_deg=2.0, height=HEIGHT, f=F_PX,
               width=WIDTH, length=LENGTH):
    """Simulate camera poses, ground points and the list of which camera sees which point."""
    rng = np.random.default_rng(seed)
    C = np.array([[s * spacing, i * base, height] for s in range(n_strips) for i in range(n_images)], float)
    C += rng.normal(0, [0.3, 0.3, 0.3], C.shape)
    R = np.array([NADIR @ Rotation.from_rotvec(np.radians(tilt_deg) * rng.standard_normal(3)).as_matrix() for _ in C])
    x1, y1 = (n_strips - 1) * spacing, (n_images - 1) * base
    gcp = np.array([[1, 1], [x1 - 1, 1], [1, y1 - 1], [x1 - 1, y1 - 1], [x1 / 2, y1 / 2]], float)
    mx, my = 0.33 * width * height / f, 0.33 * length * height / f
    xy = np.vstack([gcp, np.column_stack([rng.uniform(-mx, x1 + mx, n_points - 5), rng.uniform(-my, y1 + my, n_points - 5)])])
    z = 0.5 * np.sin(xy[:, 0] / 7) * np.cos(xy[:, 1] / 6) + rng.normal(0, 0.2, len(xy))
    X = np.column_stack([xy, z])
    cam, pt = [], []
    for i in range(len(C)):
        q = (X - C[i]) @ R[i]
        uv = f * q[:, :2] / q[:, 2:]
        vis = np.flatnonzero((np.abs(uv[:, 0]) < width / 2) & (np.abs(uv[:, 1]) < length / 2))
        cam += [i] * len(vis); pt += list(vis)
    cam, pt = np.array(cam), np.array(pt)
    keep = np.flatnonzero(np.bincount(pt, minlength=len(X)) >= 3)        # at least three rays per point
    new = -np.ones(len(X), int); new[keep] = np.arange(len(keep))
    sel = new[pt] >= 0
    return dict(R=R, C=C, X=X[keep], f=f, cam=cam[sel], pt=new[pt[sel]], n_strips=n_strips, n_images=n_images)

block = make_block()
nc, npt, nobs = len(block["C"]), len(block["X"]), len(block["cam"])
centre = np.argmin(np.linalg.norm(block["X"][:, :2] - block["C"][:, :2].mean(0), axis=1))   # a point in the middle of the block
results["block"] = dict(n_cam=nc, n_pts=npt, n_obs=nobs, mean_rays=float(nobs / npt))
print(f"{nc} images, {npt} points, {nobs} image points, {nobs / npt:.1f} rays per point; unknowns {6 * nc + 3 * npt}, equations {2 * nobs}")

# %% [markdown]
# ## A1. Projection and Jacobian
#
# A point has camera coordinates $\mathbf q = R^\top(\mathbf X - \mathbf C)$ and image coordinates $(u, v) = f\,(q_x/q_z,\ q_y/q_z)$. Derive, and implement for arrays of observations, the derivatives with respect to the camera's six parameters, the focal length and the point:
#
# $$\frac{\partial\mathbf q}{\partial\boldsymbol\omega} = [\mathbf q]_\times,\qquad \frac{\partial\mathbf q}{\partial\mathbf C} = -R^\top,\qquad \frac{\partial\mathbf q}{\partial\mathbf X} = R^\top .$$
#
# The sign of the first follows from the right perturbation: $(R\exp[\boldsymbol\omega]_\times)^\top = \exp(-[\boldsymbol\omega]_\times)R^\top$. Check it against finite differences before going on: with the wrong sign the adjustment of A2 diverges, and smaller mistakes give a plausible solution with a wrong covariance.

# %%
def skew(a):
    """Cross-product matrices of the rows of a, shape (n, 3, 3)."""
    O = np.zeros(len(a))
    return np.stack([np.stack([O, -a[:, 2], a[:, 1]], 1), np.stack([a[:, 2], O, -a[:, 0]], 1), np.stack([-a[:, 1], a[:, 0], O], 1)], 1)

def project(R, C, X, f):
    """Image coordinates (n, 2) of points X (n, 3) in cameras (R (n, 3, 3), C (n, 3)); also the camera coordinates q."""
    q = np.einsum("nji,nj->ni", R, X - C)
    return f * q[:, :2] / q[:, 2:], q

def jacobians(R, C, X, f):
    """Return uv (n,2), J_cam (n,2,6), J_f (n,2,1), J_pt (n,2,3)."""
    uv, q = project(R, C, X, f)
    # >>> SOLUTION
    n = len(q)
    P = np.zeros((n, 2, 3))                          # d(u, v) / d q
    P[:, 0, 0] = P[:, 1, 1] = f / q[:, 2]
    P[:, 0, 2], P[:, 1, 2] = -uv[:, 0] / q[:, 2], -uv[:, 1] / q[:, 2]
    Rt = np.swapaxes(R, 1, 2)
    J_cam = np.concatenate([P @ skew(q), -P @ Rt], axis=2)
    return uv, J_cam, (uv / f)[:, :, None], P @ Rt
    # === STUB
    #| raise NotImplementedError("TODO: chain rule through q")
    # <<< END

def retract(R, C, da):
    """Apply updates da (n_cam, 6) in the order (omega, dC)."""
    return R @ Rotation.from_rotvec(da[:, :3]).as_matrix(), C + da[:, 3:]

_c, _p = block["cam"][:50], block["pt"][:50]
args = (block["R"][_c], block["C"][_c], block["X"][_p], F_PX)
uv0, Jc, Jf, Jp = jacobians(*args)
num = np.zeros((50, 2, 10)); eps = 1e-6
for k in range(10):
    for s in (1, -1):
        da = np.zeros((50, 6)); dX = np.zeros((50, 3)); df = 0.0
        if k < 6: da[:, k] = s * eps
        elif k == 6: df = s * eps
        else: dX[:, k - 7] = s * eps
        R_, C_ = retract(args[0], args[1], da)
        num[:, :, k] += s * project(R_, C_, args[2] + dX, F_PX + df)[0] / (2 * eps)
err = np.abs(num - np.concatenate([Jc, Jf, Jp], axis=2)).max() / np.abs(num).max()
results["a1"] = dict(jac_rel_err=float(err))
print(f"largest difference from finite differences, relative to the largest entry: {err:.1e}")

# %% [markdown]
# ## A2. Gauss–Newton with the Schur complement
#
# Collect camera parameters (and, if it is estimated, the focal length) in $\mathbf a$ and the points in $\mathbf q$. The normal equations have the form
#
# $$\begin{pmatrix} U & W \\ W^\top & V \end{pmatrix}\begin{pmatrix} \delta\mathbf a \\ \delta\mathbf q \end{pmatrix} = \begin{pmatrix} \mathbf g_a \\ \mathbf g_q \end{pmatrix},$$
#
# with $V$ block-diagonal, one $3 \times 3$ block per point. The function `normal_blocks` (given) assembles them from the image points and from any prior information: control points (a prior on the coordinates of a point) and GNSS (a prior on a projection centre). Write
#
# 1. `schur(U, W, Vinv)`: the reduced matrix $S = U - WV^{-1}W^\top$;
# 2. `solve_step`: $\delta\mathbf a$ from the reduced system and $\delta\mathbf q$ by back-substitution, where the parameters listed in `fixed` are held at their current values.
#
# Never form the full matrix here. For this small block $W$ is stored dense; a real block needs sparse storage.

# %%
def normal_blocks(par, obs, prior):
    """Blocks of the normal equations. par: R, C, X, f. obs: cam, pt, uv, sig. prior: gcp=(idx, xyz, sd), gnss=(idx, xyz, sd), f=(value, sd)."""
    n_c, n_p = len(par["C"]), len(par["X"]); na = 6 * n_c + 1
    cam, pt = obs["cam"], obs["pt"]
    uv, Jc, Jf, Jp = jacobians(par["R"][cam], par["C"][cam], par["X"][pt], par["f"])
    w = 1 / np.broadcast_to(obs["sig"], len(cam)) ** 2
    r = obs["uv"] - uv
    chi2 = float(np.sum(w[:, None] * r**2))
    U, W = np.zeros((na, na)), np.zeros((na, n_p, 3))
    V, gp, ga = np.zeros((n_p, 3, 3)), np.zeros((n_p, 3)), np.zeros(na)
    ic = 6 * cam[:, None] + np.arange(6)
    np.add.at(U, (ic[:, :, None], ic[:, None, :]), np.einsum("n,nki,nkj->nij", w, Jc, Jc))
    ucf = np.einsum("n,nki,nk->ni", w, Jc, Jf[:, :, 0])
    np.add.at(U[:, -1], ic, ucf); U[-1, :-1] = U[:-1, -1]; U[-1, -1] = np.sum(w[:, None] * Jf[:, :, 0] ** 2)
    np.add.at(W, (ic, pt[:, None]), np.einsum("n,nki,nkj->nij", w, Jc, Jp))
    np.add.at(W[-1], pt, np.einsum("n,nk,nkj->nj", w, Jf[:, :, 0], Jp))
    np.add.at(V, pt, np.einsum("n,nki,nkj->nij", w, Jp, Jp))
    np.add.at(ga, ic, np.einsum("n,nki,nk->ni", w, Jc, r)); ga[-1] = np.sum(w[:, None] * Jf[:, :, 0] * r)
    np.add.at(gp, pt, np.einsum("n,nki,nk->ni", w, Jp, r))
    if "gcp" in prior:
        idx, xyz, sd = prior["gcp"]
        sd = np.broadcast_to(sd, xyz.shape)                       # one row of standard deviations, or one per point
        V[idx] += np.eye(3) / sd[:, None, :] ** 2; gp[idx] += (xyz - par["X"][idx]) / sd**2
        chi2 += float(np.sum(((xyz - par["X"][idx]) / sd) ** 2))
    if "gnss" in prior:
        idx, xyz, sd = prior["gnss"]
        sd = np.broadcast_to(sd, xyz.shape)
        for i, c in enumerate(idx):
            k = 6 * c + 3 + np.arange(3)
            U[k, k] += 1 / sd[i] ** 2; ga[k] += (xyz[i] - par["C"][c]) / sd[i] ** 2
        chi2 += float(np.sum(((xyz - par["C"][idx]) / sd) ** 2))
    if "f" in prior:                                              # (value, sd): knowledge of the focal length from a calibration
        U[-1, -1] += 1 / prior["f"][1] ** 2; ga[-1] += (prior["f"][0] - par["f"]) / prior["f"][1] ** 2
        chi2 += float(((prior["f"][0] - par["f"]) / prior["f"][1]) ** 2)
    return U, W, V, ga, gp, chi2

def schur(U, W, Vinv):
    """Reduced normal matrix of the camera parameters, after the points have been eliminated. W has shape (na, n_points, 3)."""
    # >>> SOLUTION
    WVi = np.einsum("apj,pjk->apk", W, Vinv)
    return U - np.tensordot(WVi, W, axes=([1, 2], [1, 2]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def solve_step(U, W, V, ga, gp, fixed):
    """One Gauss-Newton step. fixed: indices of camera parameters that are held (their update is zero)."""
    Vinv = np.linalg.inv(V)
    free = np.setdiff1d(np.arange(len(ga)), fixed)
    da = np.zeros(len(ga))
    # >>> SOLUTION
    S = schur(U[np.ix_(free, free)], W[free], Vinv)
    rhs = ga[free] - np.einsum("apj,pjk,pk->a", W[free], Vinv, gp, optimize=True)
    da[free] = np.linalg.solve(S, rhs)
    dq = np.einsum("pjk,pk->pj", Vinv, gp - np.tensordot(da, W, axes=(0, 0)))
    # === STUB
    #| da[free] = ...   # TODO: reduced system
    #| dq = ...         # TODO: back-substitution, shape (n_points, 3)
    # <<< END
    return da, dq

def adjust(par, obs, prior=None, fixed=(), fix_f=True, n_iter=10, tol=1e-6):
    """Gauss-Newton until the largest step of a point is below tol metres. Returns the estimate, chi-square and iterations."""
    par, prior = dict(par), prior or {}
    na = 6 * len(par["C"]) + 1
    fixed = np.concatenate([np.asarray(fixed, int), [na - 1] if fix_f else []]).astype(int)
    for it in range(1, n_iter + 1):
        U, W, V, ga, gp, _ = normal_blocks(par, obs, prior)
        da, dq = solve_step(U, W, V, ga, gp, fixed)
        par["R"], par["C"] = retract(par["R"], par["C"], da[:-1].reshape(-1, 6))
        par["f"] = par["f"] + da[-1]; par["X"] = par["X"] + dq
        if np.abs(dq).max() < tol:
            break
    return par, normal_blocks(par, obs, prior)[-1], it

TRUTH = {k: block[k] for k in ("R", "C", "X", "f")}
GCP5 = np.arange(5)

def simulate(rng, truth=TRUTH, gcp=None, gnss=True, gnss_bias=0.0, uv_extra=0.0):
    """Noisy image points and noisy control / GNSS observations of the block."""
    uv = project(truth["R"][block["cam"]], truth["C"][block["cam"]], truth["X"][block["pt"]], truth["f"])[0]
    obs = dict(cam=block["cam"], pt=block["pt"], uv=uv + uv_extra + rng.normal(0, SIG_PX, uv.shape), sig=SIG_PX)
    prior = {}
    if gcp is not None:
        prior["gcp"] = (gcp, truth["X"][gcp] + rng.normal(0, SIG_GCP, (len(gcp), 3)), SIG_GCP)
    if gnss:
        prior["gnss"] = (np.arange(nc), truth["C"] + gnss_bias + rng.normal(0, SIG_GNSS, (nc, 3)), SIG_GNSS)
    return obs, prior

rng = np.random.default_rng(1)
obs, prior = simulate(rng, gcp=GCP5)
start = dict(R=TRUTH["R"] @ Rotation.from_rotvec(rng.normal(0, 0.01, (nc, 3))).as_matrix(), C=TRUTH["C"] + rng.normal(0, 0.5, (nc, 3)),
             X=TRUTH["X"] + rng.normal(0, 0.5, (npt, 3)), f=F_PX)
t0 = time.time()
est, chi2, it = adjust(start, obs, prior)
dof = 2 * nobs + 3 * nc + 3 * 5 - 6 * nc - 3 * npt
results["a2"] = dict(iterations=it, chi2=chi2, dof=int(dof), ratio=chi2 / dof, rms_z=float(np.sqrt(np.mean((est["X"] - TRUTH["X"])[:, 2] ** 2))),
                     n_reduced=6 * nc, n_full=6 * nc + 3 * npt)
print(f"{it} iterations from a start 0.5 m and 0.6 deg off; chi-square {chi2:.0f} on {dof} degrees of freedom (ratio {chi2 / dof:.3f})")
print(f"rms height error of the points {1000 * results['a2']['rms_z']:.1f} mm; linear system solved: {6 * nc} unknowns instead of {6 * nc + 3 * npt}")

# %% [markdown]
# **Stop and explain.** The points are unknowns too. Why does a system in the camera parameters alone give the same solution, and what made its construction cheap?

# %% [markdown] solution
# **Answer.** Block elimination is exact: solving the second row for $\delta\mathbf q$ and inserting it into the first leaves an equation in $\delta\mathbf a$ only. It is cheap because no image point involves two ground points, so $V$ is block-diagonal and its inverse is one $3 \times 3$ inverse per point. Eliminating the cameras first would also be exact, and would leave a large, dense system in the points.

# %% [markdown]
# ## A3. Marginals, conditionals, and Monte Carlo
#
# At the solution, the Gaussian approximation of the posterior has precision matrix $\Lambda = \begin{pmatrix} U & W \\ W^\top & V \end{pmatrix}$. Implement the marginal covariance of the camera parameters and of every point,
#
# $$\Sigma_a = S^{-1},\qquad \Sigma_{q,p} = V_p^{-1} + V_p^{-1}W_p^\top\,\Sigma_a\,W_p\,V_p^{-1} .$$
#
# Then repeat the whole experiment 300 times (new image noise, new GNSS and control errors, non-linear adjustment) and compare the scatter with three statements: the marginal, the conditional $V_p^{-1}$ (cameras taken as known), and $\chi^2$ of the complete camera vector.

# %%
def marginals(par, obs, prior=None, fixed=(), fix_f=True):
    """Sigma_a (na, na) with zero rows for fixed parameters; Sigma_q (n_points, 3, 3); conditional V^-1."""
    U, W, V, *_ = normal_blocks(par, obs, prior or {})
    na = len(U); Vinv = np.linalg.inv(V)
    free = np.setdiff1d(np.arange(na), np.concatenate([np.asarray(fixed, int), [na - 1] if fix_f else []]))
    Sa = np.zeros((na, na))
    # >>> SOLUTION
    Sa[np.ix_(free, free)] = np.linalg.inv(schur(U[np.ix_(free, free)], W[free], Vinv))
    WVi = np.einsum("apj,pjk->apk", W, Vinv)                                     # (na, n_points, 3)
    Sq = Vinv + np.einsum("apj,apk->pjk", WVi, np.tensordot(Sa, WVi, axes=(1, 0)))
    # === STUB
    #| Sa[np.ix_(free, free)] = ...   # TODO
    #| Sq = ...                       # TODO: shape (n_points, 3, 3)
    # <<< END
    return Sa, Sq, Vinv

sd_pts = lambda S: np.sqrt(np.einsum("pii->pi", S))

Sa, Sq, Vinv = marginals(est, obs, prior)
N_MC = 300
rng = np.random.default_rng(2)
Xs, das, chis = [], [], []
t0 = time.time()
for _ in range(N_MC):
    o, pr = simulate(rng, gcp=GCP5)
    e, c2, _ = adjust(TRUTH, o, pr)
    dR = Rotation.from_matrix(np.swapaxes(TRUTH["R"], 1, 2) @ e["R"]).as_rotvec()
    Xs.append(e["X"] - TRUTH["X"]); das.append(np.hstack([dR, e["C"] - TRUTH["C"]]).ravel()); chis.append(c2)
Xs, das = np.array(Xs), np.array(das)
mc_sd = np.sqrt(np.mean(Xs**2, axis=0))
nees = np.einsum("ni,ij,nj->n", das, np.linalg.inv(Sa[:-1, :-1]), das)
inner = ((TRUTH["X"][:, 0] > 2) & (TRUTH["X"][:, 0] < 34) & (TRUTH["X"][:, 1] > 2) & (TRUTH["X"][:, 1] < 25))
ratio_m, ratio_c = mc_sd / sd_pts(Sq), mc_sd / sd_pts(Vinv)
cover = float(np.mean(np.abs(Xs[:, :, 2]) < 1.96 * sd_pts(Sq)[:, 2]))
cover_c = float(np.mean(np.abs(Xs[:, :, 2]) < 1.96 * sd_pts(Vinv)[:, 2]))
results["a3"] = dict(n_mc=N_MC, sd_marg_mm=(1000 * np.median(sd_pts(Sq)[inner], 0)).tolist(), sd_cond_mm=(1000 * np.median(sd_pts(Vinv)[inner], 0)).tolist(),
                     ratio_marg=np.sqrt(np.mean(ratio_m**2, 0)).tolist(), ratio_cond=np.sqrt(np.mean(ratio_c**2, 0)).tolist(),
                     nees_mean=float(nees.mean()), nees_dim=6 * nc, cover_z=cover, cover_z_cond=cover_c, chi2_ratio=float(np.mean(chis) / dof))
print(f"{N_MC} adjustments in {time.time() - t0:.0f} s")
print("median sd of the inner points, mm (X, Y, Z): marginal", 1000 * np.median(sd_pts(Sq)[inner], 0), " cameras known", 1000 * np.median(sd_pts(Vinv)[inner], 0))
print("Monte Carlo sd / stated sd (rms over points): marginal", np.array(results["a3"]["ratio_marg"]), " cameras known", np.array(results["a3"]["ratio_cond"]))
print(f"95 % interval of the height covers {100 * cover:.1f} % (marginal), {100 * cover_c:.1f} % (cameras known)")
print(f"camera vector: mean normalised squared error {nees.mean():.1f}, expected {6 * nc}")

# %% [markdown]
# **Two points.** The marginal of a point is not enough for a difference. Compute, for the height difference of pairs of inner points, the standard deviation from the joint covariance, $\Sigma_{pq} = V_p^{-1}W_p^\top\Sigma_aW_qV_q^{-1}$ for $p \ne q$, and compare it with the value obtained by treating the two points as independent, for near pairs (under 3 m) and far pairs (over 25 m).

# %%
U, W, V, *_ = normal_blocks(est, obs, prior)
WVi = np.einsum("apj,pjk->apk", W, Vinv)
Z_cam = WVi[:, :, 2]                                            # how the camera parameters move each height
# >>> SOLUTION
Czz = Z_cam.T @ Sa @ Z_cam + np.diag(Vinv[:, 2, 2])
# === STUB
#| Czz = ...   # TODO: covariance matrix of all point heights, (n_points, n_points)
# <<< END
ii, jj = np.triu_indices(npt, 1)
ok = inner[ii] & inner[jj]; ii, jj = ii[ok], jj[ok]
dist = np.linalg.norm(TRUTH["X"][ii, :2] - TRUTH["X"][jj, :2], axis=1)
var_true = Czz[ii, ii] + Czz[jj, jj] - 2 * Czz[ii, jj]
var_ind = Czz[ii, ii] + Czz[jj, jj]
results["a3pair"] = {}
for name, m in (("near", dist < 3), ("far", dist > 25)):
    corr = Czz[ii, jj][m] / np.sqrt(Czz[ii, ii][m] * Czz[jj, jj][m])
    mc = np.sqrt(np.mean((Xs[:, ii[m], 2] - Xs[:, jj[m], 2]) ** 2))
    results["a3pair"][name] = dict(n=int(m.sum()), corr=float(corr.mean()), sd_mm=float(1000 * np.sqrt(var_true[m].mean())),
                                   sd_ind_mm=float(1000 * np.sqrt(var_ind[m].mean())), mc_mm=float(1000 * mc))
    print(name, {k: round(v, 3) for k, v in results["a3pair"][name].items()})

# %% [markdown]
# **Stop and explain.** Holding the cameras at their best estimates and triangulating is a common shortcut. Which distribution does it describe, and which error does it leave out?

# %% [markdown] solution
# **Answer.** It describes the conditional distribution of the points given that the cameras are exactly where they were estimated. Its covariance is $V^{-1}$, the inverse of a *block* of the precision matrix. The marginal is a block of the *inverse*, and it contains in addition the camera uncertainty passed on through $W$. The omitted part is shared: every point seen by the same images moves with them. That is why neighbouring heights are positively correlated, and why the conditional covariance fails for a single absolute height much more than for a difference of neighbours.

# %% [markdown]
# ## A4. Seven gauge freedoms
#
# Remove control points and GNSS. The image points then do not change if the whole scene and all cameras are shifted, rotated or scaled together.
#
# 1. Write the seven tangent vectors of this similarity transformation in the parameters of this lab (`gauge_basis`), one column each, in the order shifts, rotations, scale. Check $\Lambda G = 0$ and count the eigenvalues that vanish.
# 2. Write the S-transformation, which turns a covariance in any minimal datum into the one for the datum $B^\top\delta\boldsymbol\theta = 0$: $\ \Sigma_B = P\,\Sigma\,P^\top$ with $P = I - G(B^\top G)^{-1}B^\top$.

# %%
def full_precision(par, obs, prior=None):
    """Dense precision matrix over (cameras, points), focal length excluded."""
    U, W, V, *_ = normal_blocks(par, obs, prior or {})
    na, n_p = len(U) - 1, len(V)
    L = np.zeros((na + 3 * n_p,) * 2)
    L[:na, :na] = U[:-1, :-1]; L[:na, na:] = W[:-1].reshape(na, -1); L[na:, :na] = L[:na, na:].T
    for p in range(n_p):
        k = na + 3 * p; L[k:k + 3, k:k + 3] = V[p]
    return L

def gauge_basis(par):
    """Columns: 3 shifts, 3 rotations about the centroid of the points, 1 scale about the centroid. Rows: cameras (omega, dC), points."""
    m = par["X"].mean(0); n_c, n_p = len(par["C"]), len(par["X"])
    G = np.zeros((6 * n_c + 3 * n_p, 7))
    for k in range(3):
        e = np.eye(3)[k]
        # >>> SOLUTION
        G[:, k] = np.concatenate([np.hstack([np.zeros((n_c, 3)), np.tile(e, (n_c, 1))]).ravel(), np.tile(e, n_p)])
        dw = np.einsum("nji,j->ni", par["R"], e)                                  # R^T e: a world rotation seen from the camera
        G[:, 3 + k] = np.concatenate([np.hstack([dw, np.cross(e, par["C"] - m)]).ravel(), np.cross(e, par["X"] - m).ravel()])
    G[:, 6] = np.concatenate([np.hstack([np.zeros((n_c, 3)), par["C"] - m]).ravel(), (par["X"] - m).ravel()])
    # === STUB
    #|     raise NotImplementedError("TODO: shift k and rotation k")
    #| G[:, 6] = ...   # TODO: scale
    # <<< END
    return G

def s_transform(Sigma, G, B):
    """Covariance in the datum B^T dtheta = 0."""
    # >>> SOLUTION
    P = np.eye(len(Sigma)) - G @ np.linalg.solve(B.T @ G, B.T)
    return P @ Sigma @ P.T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

L0 = full_precision(TRUTH, obs)
G = gauge_basis(TRUTH)
scale = 1 / np.sqrt(np.diag(L0))                                                  # unit diagonal, so that radians and metres can be compared
ev = np.linalg.eigvalsh(L0 * np.outer(scale, scale))
results["a4"] = dict(n_zero=int(np.sum(ev < 1e-10 * ev[-1])), ev7=float(ev[6]), ev8=float(ev[7]),
                     null_err=float(np.abs(L0 @ G).max() / (np.abs(L0) @ np.abs(G)).max()))
print(f"eigenvalues below 1e-10 of the largest: {results['a4']['n_zero']};  7th {ev[6]:.1e}, 8th {ev[7]:.1e};  |Lambda G| relative {results['a4']['null_err']:.1e}")

# %% [markdown]
# **Three minimal datums.** All use the same images.
#
# - **first camera**: the six parameters of image 0 and the northing of image 6 (the far end of the first strip) are held;
# - **centre of the block**: the same with image 10 and the northing of image 13, in the second strip;
# - **inner constraints on the points**: no shift, rotation or scale of the point cloud as a whole, $B = G$ with the camera rows set to zero.
#
# Compare the standard deviations of the point heights. Then compare two quantities that do not depend on shift, rotation or scale: the ratio of two distances on the ground, and the height of a point above the plane through three others divided by a distance.

# %%
na = 6 * nc
idx_first = np.r_[np.arange(6), 6 * 6 + 4]                                        # image 0: all; image 6: northing of C
idx_mid = np.r_[6 * 10 + np.arange(6), 6 * 13 + 4]

def datum_fixed(idx):
    free = np.setdiff1d(np.arange(len(L0)), idx)
    S = np.zeros_like(L0); S[np.ix_(free, free)] = np.linalg.inv(L0[np.ix_(free, free)])
    return S

B_in = G.copy(); B_in[:na] = 0
S_first, S_mid = datum_fixed(idx_first), datum_fixed(idx_mid)
S_inner = s_transform(S_first, G, B_in)
S_mid_check = s_transform(S_first, G, np.eye(len(L0))[:, idx_mid])
results["a4"]["s_transform_err"] = float(np.abs(S_mid_check - S_mid).max() / np.abs(S_mid).max())

def grad_num(fun, X, idx, eps=1e-5):
    g = np.zeros(len(L0))
    for p in idx:
        for k in range(3):
            Xp, Xm = X.copy(), X.copy(); Xp[p, k] += eps; Xm[p, k] -= eps
            g[na + 3 * p + k] = (fun(Xp) - fun(Xm)) / (2 * eps)
    return g

def ratio_fun(X): return np.linalg.norm(X[0] - X[3]) / np.linalg.norm(X[1] - X[2])
def relief_fun(X):
    n = np.cross(X[1] - X[0], X[2] - X[0]); n /= np.linalg.norm(n)
    return n @ (X[4] - X[0]) / np.linalg.norm(X[1] - X[0])
def length_fun(X): return np.linalg.norm(X[0] - X[3])
grads = {k: grad_num(f, TRUTH["X"], range(5)) for k, f in (("ratio", ratio_fun), ("relief", relief_fun), ("length", length_fun))}
results["a4"]["datums"] = {}
print(f"S-transformation against direct computation, second datum: relative difference {results['a4']['s_transform_err']:.1e}\n")
print(f"{'datum':>10s} {'sd Z median mm':>15s} {'sd Z max mm':>12s} {'mean var XYZ mm2':>17s} {'u(ratio)':>10s} {'u(relief)':>10s} {'u(length) mm':>13s}")
for name, S in (("first", S_first), ("middle", S_mid), ("inner", S_inner)):
    v = np.diag(S)[na:].reshape(-1, 3)
    u = {k: float(np.sqrt(g @ S @ g)) for k, g in grads.items()}
    results["a4"]["datums"][name] = dict(z_med_mm=float(1000 * np.sqrt(np.median(v[:, 2]))), z_max_mm=float(1000 * np.sqrt(v[:, 2].max())),
                                         mean_var=float(1e6 * v.sum(1).mean()), u_ratio=u["ratio"], u_relief=u["relief"], u_length_mm=1000 * u["length"])
    d = results["a4"]["datums"][name]
    print(f"{name:>10s} {d['z_med_mm']:15.1f} {d['z_max_mm']:12.1f} {d['mean_var']:17.1f} {u['ratio']:10.3e} {u['relief']:10.3e} {1000 * u['length']:13.2f}")

# Where the two camera datums get their height uncertainty from: the gauge motion between them and the inner constraints,
# written as a rotation and a scale about the held camera (given).
for name, S_, cam0, idx in (("first", S_first, 0, idx_first), ("middle", S_mid, 10, idx_mid)):
    shift = TRUTH["C"][cam0] - TRUTH["X"].mean(0)
    Gc = G.copy(); Gc[:, 3:6] -= np.column_stack([G[:, :3] @ np.cross(np.eye(3)[k], shift) for k in range(3)]); Gc[:, 6] -= G[:, :3] @ shift
    Bc = np.eye(len(L0))[:, idx]
    M = np.linalg.solve(Bc.T @ Gc, Bc.T); lam = M @ S_inner @ M.T             # covariance of the seven gauge parameters
    Zr = Gc[na + 2::3]                                                       # their effect on the heights of the points
    part = lambda c: float(1000 * np.sqrt(np.median(np.einsum("ij,jk,ik->i", Zr[:, c], lam[np.ix_(c, c)], Zr[:, c]))))
    results["a4"]["datums"][name].update(u_scale=float(np.sqrt(lam[6, 6])), z_scale_mm=part([6]), z_rot_mm=part([3, 4, 5]))
    d = results["a4"]["datums"][name]
    print(f"{name:>10s}: u(scale) {d['u_scale']:.2e}; median height effect of scale {d['z_scale_mm']:.1f} mm, of rotation {d['z_rot_mm']:.1f} mm")

fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, constrained_layout=True)
for ax, (name, S) in zip(axs, (("image 0 held", S_first), ("image 10 held", S_mid), ("inner constraints", S_inner))):
    sc = ax.scatter(*TRUTH["X"][:, :2].T, c=1000 * np.sqrt(np.diag(S)[na + 2::3]), s=14, vmin=0, vmax=45, cmap="viridis")
    ax.plot(*TRUTH["C"][:, :2].T, "k+", ms=5); ax.set(title=name, xlabel="X, m", aspect="equal")
axs[0].set_ylabel("Y, m"); fig.colorbar(sc, ax=axs, label="sd of height, mm (same images)"); plt.show()

# %% [markdown]
# **Stop and explain.** A report says "the heights in this block have a standard deviation of 28 mm". Which information is missing from the sentence? Why are both datums that hold one image so much worse than the inner constraints, even when that image is in the middle of the block?

# %% [markdown] solution
# **Answer.** With respect to what. Without external information a height has no variance of its own; only its difference from whatever defines the datum has one. In both camera datums the scale of the whole block hangs on one component of one base, between two projection centres whose relative position the images know to about one part in a thousand. Carried over the 30 m from the cameras down to the ground, this is about 30 mm, and it dominates. The attitude of the held image adds a tilt of the block, which matters more at the corner than in the middle. The middle datum has the better lever for the tilt and the worse one for the scale, because its base is half as long. The inner constraints take position, orientation and scale from all points together. The images are the same in all three, and quantities that the images determine, such as ratios of distances, have the same uncertainty in every minimal datum. A distance in metres does not belong to them, because its unit comes from the datum.

# %% [markdown]
# ## A5. Ground control against direct georeferencing
#
# Now the datum comes from outside. Compute the marginals of the inner points for the cases below, with the focal length known and with the focal length estimated in the adjustment. No new theory is needed: `marginals` takes a `prior` and `fix_f`.

# %%
def prior_exact(gcp=None, gnss=False):
    p = {}
    if gcp is not None: p["gcp"] = (np.asarray(gcp), TRUTH["X"][gcp], SIG_GCP)
    if gnss: p["gnss"] = (np.arange(nc), TRUTH["C"], SIG_GNSS)
    return p

CASES = {"GNSS": prior_exact(gnss=True), "5 GCP": prior_exact(GCP5), "GNSS + 1 GCP": prior_exact([4], True), "GNSS + 5 GCP": prior_exact(GCP5, True)}
check = inner.copy(); check[:5] = False
results["a5"] = {}
print("median standard deviation of inner check points, mm")
print(f"{'':>14s} {'f known: XY':>12s} {'Z':>7s} {'f estimated: XY':>16s} {'Z':>7s} {'sd f, px':>9s}")
for name, pr in CASES.items():
    row = {}
    for key, fix in (("known", True), ("est", False)):
        # >>> SOLUTION
        Sa_, Sq_, _ = marginals(TRUTH, obs, pr, fix_f=fix)
        # === STUB
        #| Sa_, Sq_ = ...   # TODO
        # <<< END
        s = 1000 * np.median(sd_pts(Sq_)[check], 0)
        row[key] = dict(xy=float(np.hypot(s[0], s[1]) / np.sqrt(2)), z=float(s[2]), sd_f=float(np.sqrt(Sa_[-1, -1])))
    results["a5"][name] = row
    print(f"{name:>14s} {row['known']['xy']:12.1f} {row['known']['z']:7.1f} {row['est']['xy']:16.1f} {row['est']['z']:7.1f} {row['est']['sd_f']:9.2f}")

# %% [markdown]
# **The mean of many check points.** With GNSS only and $f$ known, compute the standard deviation of the mean height error of the check points from the joint covariance of the heights, and their mean correlation. Compare with the standard deviation of one point.

# %%
U, W, V, *_ = normal_blocks(TRUTH, obs, CASES["GNSS"])
Sa_g, Sq_g, Vi_g = marginals(TRUTH, obs, CASES["GNSS"])
Zc = np.einsum("apj,pjk->apk", W, Vi_g)[:, check, 2]
# >>> SOLUTION
C_chk = Zc.T @ Sa_g @ Zc + np.diag(Vi_g[check, 2, 2])
sd_mean = np.sqrt(C_chk.mean())
# === STUB
#| C_chk = ...     # TODO: covariance matrix of the heights of the check points
#| sd_mean = ...   # TODO: standard deviation of their mean
# <<< END
d_ = np.sqrt(np.diag(C_chk)); n_chk = int(check.sum())
results["a5_mean"] = dict(n=n_chk, sd_one_mm=float(1000 * np.median(d_)), sd_mean_mm=float(1000 * sd_mean), centre_mm=float(1000 * sd_pts(Sq_g)[centre, 2]),
                          corr=float(((C_chk / np.outer(d_, d_)).sum() - n_chk) / (n_chk * (n_chk - 1))))
print(f"{n_chk} check points: one {1000 * np.median(d_):.1f} mm, their mean {1000 * sd_mean:.1f} mm (independent: {1000 * np.median(d_) / np.sqrt(n_chk):.1f} mm), mean correlation {results['a5_mean']['corr']:.2f}")

# %% [markdown]
# **Errors that the model does not contain.** Simulate the situations below, all with the same random numbers, and compare the actual height error of the check points with the stated standard deviation and with $\chi^2/\text{dof}$.
#
# 1. All GNSS positions are 50 mm too high (an error of the base station), GNSS only.
# 2. The focal length used is wrong by 0.1 % (2 pixels) and held fixed, GNSS only.
# 3. The lens has a radial distortion of one pixel at a radius of 1000 pixels, $\delta\mathbf u = \kappa\,r^2\,\mathbf u$, that the adjustment does not model, GNSS and five control points.
# 4. The same distortion, with the focal length estimated.

# %%
results["a5b"] = {}
def report(name, e, c2, dof, pr, o, fix=True):
    dz = 1000 * (e["X"] - TRUTH["X"])[check, 2]
    s = 1000 * np.median(sd_pts(marginals(e, o, pr, fix_f=fix)[1])[check, 2])
    results["a5b"][name] = dict(mean_mm=float(dz.mean()), rms_mm=float(np.sqrt(np.mean(dz**2))), stated_mm=float(s), ratio=c2 / dof, chi2=c2, dof=int(dof))
    print(f"{name:>22s}: mean height error {dz.mean():7.1f} mm, rms {np.sqrt(np.mean(dz**2)):5.1f} mm, stated {s:5.1f} mm, chi2 {c2:.1f} on {dof}")

dof_gnss = 2 * nobs + 3 * nc - 6 * nc - 3 * npt
rng = np.random.default_rng(5)
o, pr = simulate(rng);                                    e, c2, _ = adjust(TRUTH, o, pr); report("nothing wrong", e, c2, dof_gnss, pr, o)
rng = np.random.default_rng(5)
o, pr = simulate(rng, gnss_bias=np.array([0, 0, 0.05]));  e, c2, _ = adjust(TRUTH, o, pr); report("GNSS 50 mm too high", e, c2, dof_gnss, pr, o)
rng = np.random.default_rng(5)
o, pr = simulate(rng);                                    e, c2, _ = adjust(dict(TRUTH, f=F_PX * 1.001), o, pr); report("f 0.1 % too long", e, c2, dof_gnss, pr, o)
uv_t = project(TRUTH["R"][block["cam"]], TRUTH["C"][block["cam"]], TRUTH["X"][block["pt"]], F_PX)[0]
dist_px = 1e-9 * np.sum(uv_t**2, axis=1, keepdims=True) * uv_t       # 1 pixel at r = 1000
rng = np.random.default_rng(5)
o, pr = simulate(rng, gcp=GCP5, uv_extra=dist_px);        e, c2, _ = adjust(TRUTH, o, pr); report("unmodelled distortion", e, c2, dof_gnss + 15, pr, o)
e, c2, _ = adjust(TRUTH, o, pr, fix_f=False); report("same, f estimated", e, c2, dof_gnss + 14, pr, o, fix=False)
results["a5b"]["same, f estimated"]["f_shift"] = float(e["f"] - F_PX)
rng = np.random.default_rng(5)
o, pr = simulate(rng, gcp=GCP5);                          e, c2, _ = adjust(TRUTH, o, pr); report("no distortion, 5 GCP", e, c2, dof_gnss + 15, pr, o)

# %% [markdown]
# **Stop and explain.** Why can the adjustment not see the first two errors, and what would? The distortion raises $\chi^2$: is that a reliable alarm?

# %% [markdown] solution
# **Answer.** A common shift of all camera positions is one of the seven gauge directions: the images fit equally well after the whole block has moved, and the GNSS residuals are unchanged because all positions moved together. $\chi^2$ is the same up to rounding. A wrong focal length in a near-vertical block at one height is almost the same thing: stretching all distances below the cameras by the same factor as $f$ leaves the image points nearly unchanged, so 0.1 % of $f$ becomes about 0.1 % of 30 m. The residuals contain no usable trace of either, and the stated standard deviation is that of the noise. Independent points on the ground see both at once, as check points or as control.
#
# The distortion raises $\chi^2/\text{dof}$ by about a tenth. That is significant only because the noise level is known exactly here. In practice the noise is estimated from the same residuals, and the excess would be read as an image noise of 0.32 pixel instead of 0.30. Note also that even the run with nothing wrong has a mean height error of the size of the stated standard deviation: the height errors of the check points are strongly correlated, and averaging over many of them does not reduce the common part.

# %% [markdown]
# ## A6. The base–height relation
#
# For vertical images with known poses, a point seen by $n$ cameras at horizontal offsets $\mathbf B_i$ has
#
# $$u(Z) = \frac{\sigma}{f}\,\frac{Z^2}{\sqrt{\sum_i|\mathbf B_i - \bar{\mathbf B}|^2}},\qquad\text{for two images}\quad u(Z) = \frac{\sqrt2\,\sigma}{f}\,\frac{Z^2}{B} .$$
#
# 1. Two images, heights of 30 m: simulate the triangulation by Gauss–Newton for bases from 1 to 15 m and compare with the formula.
# 2. In the block, compare $V_p^{-1}$ with the many-image formula.
# 3. Increase the forward overlap from 60 % to 90 % with the same strips, with GNSS only. What does the marginal height uncertainty do, and how many images does it cost?

# %%
def triangulate(C, uv, f, X0, n_iter=6):
    """Least-squares intersection for vertical cameras (R = NADIR), one point, many noise realisations: uv (n_mc, n_cam, 2)."""
    X = np.tile(X0, (len(uv), 1)).astype(float); n = len(C)
    for _ in range(n_iter):
        Rk = np.tile(NADIR, (len(X) * n, 1, 1))
        p, _, _, J = jacobians(Rk, np.tile(C, (len(X), 1)), np.repeat(X, n, 0), f)
        J, r = J.reshape(len(X), -1, 3), (uv - p.reshape(len(X), n, 2)).reshape(len(X), -1)
        X += np.linalg.solve(np.swapaxes(J, 1, 2) @ J, np.einsum("nki,nk->ni", J, r)[:, :, None])[:, :, 0]
    return X

rng = np.random.default_rng(6)
results["a6"] = dict(two={})
for b in (1.0, 2.0, 4.5, 9.0, 15.0):
    C2 = np.array([[-b / 2, 0, HEIGHT], [b / 2, 0, HEIGHT]]); X0 = np.zeros(3)
    uv2 = project(np.tile(NADIR, (2, 1, 1)), C2, np.tile(X0, (2, 1)), F_PX)[0]
    Xh = triangulate(C2, uv2 + rng.normal(0, SIG_PX, (4000, 2, 2)), F_PX, X0)
    formula = np.sqrt(2) * SIG_PX / F_PX * HEIGHT**2 / b
    results["a6"]["two"][str(b)] = dict(b_over_h=b / HEIGHT, mc_mm=float(1000 * Xh[:, 2].std()), formula_mm=float(1000 * formula))
    print(f"base {b:4.1f} m, B/H {b / HEIGHT:.3f}: u(Z) Monte Carlo {1000 * Xh[:, 2].std():6.1f} mm, formula {1000 * formula:6.1f} mm")

# >>> SOLUTION
pred = np.array([SIG_PX / F_PX * (HEIGHT - TRUTH["X"][p, 2]) ** 2 / np.sqrt(np.sum((B - B.mean(0)) ** 2))
                 for p in range(npt) for B in [TRUTH["C"][block["cam"][block["pt"] == p], :2]]])
# === STUB
#| pred = ...   # TODO: the many-image formula for every point of the block, metres
# <<< END
vin = marginals(TRUTH, obs, prior_exact(gnss=True))[2]
rat = sd_pts(vin)[:, 2] / pred
results["a6"]["block_ratio_median"] = float(np.median(rat)); results["a6"]["block_ratio_range"] = [float(rat.min()), float(rat.max())]
print(f"block: sd from V^-1 over the formula, median {np.median(rat):.3f}, range {rat.min():.2f} to {rat.max():.2f}")

results["a6"]["overlap"] = {}
for ov in (0.6, 0.7, 0.8, 0.9):
    base = (1 - ov) * LENGTH / F_PX * HEIGHT
    b_ = make_block(base=base, n_images=int(round(27.0 / base)) + 1)
    t_ = {k: b_[k] for k in ("R", "C", "X", "f")}
    o_ = dict(cam=b_["cam"], pt=b_["pt"], uv=np.zeros((len(b_["cam"]), 2)), sig=SIG_PX)
    _, Sq_, Vi_ = marginals(t_, o_, dict(gnss=(np.arange(len(b_["C"])), b_["C"], SIG_GNSS)))
    in_ = (b_["X"][:, 0] > 2) & (b_["X"][:, 0] < 34) & (b_["X"][:, 1] > 2) & (b_["X"][:, 1] < 25)
    row = dict(base=base, n_img=len(b_["C"]), z_mm=float(1000 * np.median(sd_pts(Sq_)[in_, 2])), z_cond_mm=float(1000 * np.median(sd_pts(Vi_)[in_, 2])))
    results["a6"]["overlap"][str(ov)] = row
    print(f"overlap {100 * ov:.0f} %: {row['n_img']:3d} images, base {base:4.2f} m, sd Z marginal {row['z_mm']:.1f} mm, cameras known {row['z_cond_mm']:.1f} mm")

# %% [markdown]
# **Stop and explain.** With more overlap, the base of neighbouring images shrinks. Why does the height nevertheless improve, and why only by a factor of about two for three times as many images?

# %% [markdown] solution
# **Answer.** What counts is the spread of all projection centres that see the point, and this is set by the footprint, not by the base between neighbours. More overlap puts more rays in the same opening angle, so with known cameras the standard deviation falls roughly as one over the square root of the number of rays. The marginal falls by about the same factor here, because every new image also brings a new position. The formula assumes independent measurement errors of the rays. Near-identical neighbouring images share matching errors, so a real block gains less than this simulation.

# %% [markdown]
# # Part B — The library
#
# ## B1. The same adjustment in GTSAM
#
# GTSAM writes the problem as a **factor graph**: variables (poses, points) and factors (image points, GNSS, control). Build the graph for the data of A2 (`obs`, `prior`), optimise, and ask for the marginals. Two conventions differ from this lab and must be translated:
#
# - `gtsam.Pose3(R, C)` is the same pose as here (camera to world), but the translation part of its tangent vector is in the **camera** frame: $\mathbf C \leftarrow \mathbf C + R\,\mathbf v$. The order is (rotation, translation), as here.
# - The covariance in this lab's parameters is therefore $T\,\Sigma_\text{gtsam}\,T^\top$ with $T = \mathrm{diag}(I, R)$.
#
# If the package is missing, `pip install gtsam`; without it, Part B is skipped.

# %%
try:
    import gtsam
    from gtsam.symbol_shorthand import C as Kc, X as Kx          # Kc(i): camera i, Kx(p): point p
    HAVE_GTSAM = True
except ImportError:
    HAVE_GTSAM = False
    print("GTSAM is not installed; Part B is skipped.")
results["b1"] = dict(available=HAVE_GTSAM)

def build_graph(obs, prior, f):
    K = gtsam.Cal3_S2(f, f, 0.0, 0.0, 0.0)
    graph = gtsam.NonlinearFactorGraph()
    noise = gtsam.noiseModel.Isotropic.Sigma(2, SIG_PX)
    # >>> SOLUTION
    for c, p, z in zip(obs["cam"], obs["pt"], obs["uv"]):
        graph.add(gtsam.GenericProjectionFactorCal3_S2(z, noise, Kc(int(c)), Kx(int(p)), K))
    if "gnss" in prior:
        for c, xyz in zip(prior["gnss"][0], prior["gnss"][1]):
            graph.add(gtsam.GPSFactor(Kc(int(c)), xyz, gtsam.noiseModel.Diagonal.Sigmas(prior["gnss"][2])))
    if "gcp" in prior:
        for p, xyz in zip(prior["gcp"][0], prior["gcp"][1]):
            graph.add(gtsam.PriorFactorPoint3(Kx(int(p)), xyz, gtsam.noiseModel.Diagonal.Sigmas(prior["gcp"][2])))
    # === STUB
    #| raise NotImplementedError("TODO: one projection factor per image point, a GPSFactor per position, a PriorFactorPoint3 per control point")
    # <<< END
    return graph

if HAVE_GTSAM:
    graph = build_graph(obs, prior, F_PX)
    init = gtsam.Values()
    for i in range(nc): init.insert(Kc(i), gtsam.Pose3(gtsam.Rot3(start["R"][i]), start["C"][i]))
    for p in range(npt): init.insert(Kx(p), start["X"][p])
    sol = gtsam.LevenbergMarquardtOptimizer(graph, init).optimize()
    marg = gtsam.Marginals(graph, sol)
    dX = max(np.abs(sol.atPoint3(Kx(p)) - est["X"][p]).max() for p in range(npt))
    rel_p = max(np.abs(marg.marginalCovariance(Kx(p)) - Sq[p]).max() / np.abs(Sq[p]).max() for p in range(npt))
    rel_c = 0.0
    for i in range(nc):
        # >>> SOLUTION
        T = np.eye(6); T[3:, 3:] = est["R"][i]
        cov_i = T @ marg.marginalCovariance(Kc(i)) @ T.T
        # === STUB
        #| cov_i = ...   # TODO: marginal of camera i in this lab's parameters
        # <<< END
        D = np.sqrt(np.diag(Sa)[6 * i:6 * i + 6])
        rel_c = max(rel_c, np.abs((cov_i - Sa[6 * i:6 * i + 6, 6 * i:6 * i + 6]) / np.outer(D, D)).max())
    raw = marg.marginalCovariance(Kc(0))[3:, 3:]; mine = Sa[3:6, 3:6]
    results["b1"].update(n_factors=graph.size(), dX_um=float(1e6 * dX), rel_points=float(rel_p), rel_cams=float(rel_c),
                         chi2=float(2 * graph.error(sol)))
    print(f"{graph.size()} factors; largest difference of a coordinate {1e6 * dX:.3f} micrometre; chi-square {2 * graph.error(sol):.2f} against {chi2:.2f}")
    print(f"largest relative difference of the marginals: points {rel_p:.1e}, cameras {rel_c:.1e}")

# %% [markdown]
# ## B2. Incremental smoothing along the flight
#
# A filter keeps only the current pose and pays for it with linearisation errors that it cannot undo. A **smoother** keeps all poses and points. Adding an image changes the factorised system only for the variables it touches and their ancestors in the elimination order; iSAM2 updates that part and re-linearises where the estimate has moved.
#
# The flight is replayed image by image: strip 1 north, strip 2 back south, and so on. Only the **first two images** have a position prior (20 and 30 mm), and the first has in addition a prior on its attitude (0.1°); there is no other outside information. Record after each image the standard deviation of the height of the newest camera, and at the end that of all cameras. Then one more position, of the last image, is added. A point enters the graph with its second image. The code is given; predict the shape of the curve first.

# %%
if HAVE_GTSAM:
    order = [s * 7 + (i if s % 2 == 0 else 6 - i) for s in range(4) for i in range(7)]
    K = gtsam.Cal3_S2(F_PX, F_PX, 0.0, 0.0, 0.0); px = gtsam.noiseModel.Isotropic.Sigma(2, SIG_PX)
    att = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, np.radians(0.1)), np.full(3, 10.0)])
    uv_of = {}
    for c, p, z in zip(obs["cam"], obs["pt"], obs["uv"]): uv_of.setdefault(int(c), []).append((int(p), z))
    params = gtsam.ISAM2Params(); params.setRelinearizeThreshold(1e-4); params.relinearizeSkip = 1
    isam, batch = gtsam.ISAM2(params), gtsam.NonlinearFactorGraph()
    waiting, inside, sd_new, t_step = {}, set(), [], []
    for step, c in enumerate(order):
        new, val = gtsam.NonlinearFactorGraph(), gtsam.Values()
        val.insert(Kc(c), gtsam.Pose3(gtsam.Rot3(start["R"][c]), start["C"][c]))
        if step < 2:
            new.add(gtsam.GPSFactor(Kc(c), TRUTH["C"][c], gtsam.noiseModel.Diagonal.Sigmas(SIG_GNSS)))
        if step == 0:
            new.add(gtsam.PriorFactorPose3(Kc(c), gtsam.Pose3(gtsam.Rot3(TRUTH["R"][c]), TRUTH["C"][c]), att))
        for p, z in uv_of[c]:
            fac = gtsam.GenericProjectionFactorCal3_S2(z, px, Kc(c), Kx(p), K)
            if p in inside: new.add(fac)
            elif p in waiting:
                new.add(waiting.pop(p)); new.add(fac); val.insert(Kx(p), start["X"][p]); inside.add(p)
            else: waiting[p] = fac
        t1 = time.time(); isam.update(new, val)
        for _ in range(4): isam.update()
        t_step.append(time.time() - t1)
        batch.push_back(new)
        cov = isam.marginalCovariance(Kc(c)); Rc = isam.calculateEstimate().atPose3(Kc(c)).rotation().matrix()
        sd_new.append(1000 * np.sqrt((Rc @ cov[3:, 3:] @ Rc.T)[2, 2]))
    final = isam.calculateEstimate()
    last = gtsam.NonlinearFactorGraph()                           # one more position, for the last image
    last.add(gtsam.GPSFactor(Kc(order[-1]), TRUTH["C"][order[-1]], gtsam.noiseModel.Diagonal.Sigmas(SIG_GNSS)))
    sol_b = gtsam.LevenbergMarquardtOptimizer(batch, final).optimize(); mb = gtsam.Marginals(batch, sol_b)
    def sd_z(get, val, c):
        Rc = val.atPose3(Kc(c)).rotation().matrix(); return 1000 * np.sqrt((Rc @ get(Kc(c))[3:, 3:] @ Rc.T)[2, 2])
    sd_end = [sd_z(isam.marginalCovariance, final, c) for c in order]
    sd_batch = [sd_z(mb.marginalCovariance, sol_b, c) for c in order]
    isam.update(last, gtsam.Values()); isam.update()
    closed = isam.calculateEstimate(); sd_closed = [sd_z(isam.marginalCovariance, closed, c) for c in order]
    diff = max(np.linalg.norm(final.atPose3(Kc(c)).translation() - sol_b.atPose3(Kc(c)).translation()) for c in range(nc))
    results["b2"] = dict(sd_new=sd_new, sd_end=sd_end, sd_batch=sd_batch, sd_closed=sd_closed, diff_mm=float(1000 * diff))
    print("sd of the height of the newest camera, mm, strip by strip"); print(np.array(sd_new).reshape(4, 7).round(0))
    print("after the last image, same order"); print(np.array(sd_end).reshape(4, 7).round(0))
    print("after one more position, for the last image"); print(np.array(sd_closed).reshape(4, 7).round(0))
    print(f"iSAM2 against batch: largest position difference {1000 * diff:.3f} mm, largest relative difference of an sd {np.max(np.abs(np.array(sd_end) / sd_batch - 1)):.1e}")
    plt.figure(figsize=(7, 3)); plt.plot(range(1, 29), sd_new, "o-", label="when the image is added"); plt.plot(range(1, 29), sd_end, "s--", label="after the last image"); plt.plot(range(1, 29), sd_closed, "^:", label="position of the last image added")
    for k in (7.5, 14.5, 21.5): plt.axvline(k, color="0.8", lw=1)
    plt.xlabel("image in flight order"); plt.ylabel("sd of camera height, mm"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** The curve rises, falls and rises again. What makes it fall during the second strip, and what does the last position change for images that were taken long before it?

# %% [markdown] solution
# **Answer.** The uncertainty of a camera grows with the chain of images between it and the datum. Strip 2 flies back towards the first images and shares points with strip 1, so its later images are close to the datum again. This is a loop closure: new images see old points. The second pair of curves shows the difference between a filter and a smoother. Without outside information the later images tell the earlier ones almost nothing about the datum, and the two curves nearly coincide. A position at the far end does: it reduces the uncertainty of every camera that hangs on the same chain, including those taken long before. A filter would have corrected only the current pose.

# %% [markdown]
# # Part C — Your own block
#
# ## C1. What to export
#
# Photogrammetry software reports an adjusted block, often without the joint covariance. To compute it you need the quantities that define the normal equations at the solution. This course reads them from a folder of plain CSV files with a header line. **This is a format of this course, not of any software**: export what your program offers, and write a small converter.
#
# | File | Columns | Meaning |
# |---|---|---|
# | `camera.csv` | `f_px, f_prior_px, sigma_f_px, cx_px, cy_px, width_px, height_px` | one row: adjusted focal length, its value before the adjustment and the standard uncertainty of that value; `sigma_f_px = 0` holds the focal length, a large value leaves it free |
# | `images.csv` | `image, X, Y, Z, r11, …, r33` | projection centre (m, a local or projected metric frame) and the **camera-to-world** rotation, row by row, in this lab's axes |
# | `points.csv` | `point, X, Y, Z` | adjusted tie points and control points |
# | `observations.csv` | `image, point, u, v, sigma_px` | **undistorted** image coordinates, $u$ right and $v$ down from the top left corner |
# | `control.csv` | `point, X, Y, Z, sX, sY, sZ` | optional: surveyed values and standard uncertainties |
# | `gnss.csv` | `image, X, Y, Z, sX, sY, sZ` | optional: measured positions of the **projection centres** |
#
# Set `UQCOURSE_BLOCK` to such a folder to use your own. Otherwise a synthetic example is written to a temporary folder, with images of the size of your flight frames (or of the stand-in's) and an assumed focal length equal to the image width. The frames themselves carry no poses; that is the reason for the export.

# %%
COLS_R = [f"r{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]

def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)

def read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, skipinitialspace=True))
    return rows

def write_example(folder, width, length, seed=77, wrong_rotation=False):
    """A synthetic block of 3 strips x 5 images in the exchange format. Every value is simulated."""
    f = float(width); rng = np.random.default_rng(seed)
    base, spacing = 0.2 * length / f * 30.0, 0.4 * 30.0
    b = make_block(seed=seed, n_strips=3, n_images=5, base=base, spacing=spacing, n_points=160, f=f, width=width, length=length)
    sig = 0.3
    uv = project(b["R"][b["cam"]], b["C"][b["cam"]], b["X"][b["pt"]], f)[0] + rng.normal(0, sig, (len(b["cam"]), 2))
    o = dict(cam=b["cam"], pt=b["pt"], uv=uv, sig=sig)
    gnss = b["C"] + rng.normal(0, SIG_GNSS, b["C"].shape); gcp = b["X"][:3] + rng.normal(0, SIG_GCP, (3, 3))
    pr = dict(gnss=(np.arange(15), gnss, SIG_GNSS), gcp=(np.arange(3), gcp, SIG_GCP), f=(f, 1e-3 * f))
    e, _, _ = adjust({k: b[k] for k in ("R", "C", "X", "f")}, o, pr, fix_f=False)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    off = np.array([300000.0, 5600000.0, 100.0])                     # like projected coordinates, to exercise the loader
    write_csv(folder / "camera.csv", ["f_px", "f_prior_px", "sigma_f_px", "cx_px", "cy_px", "width_px", "height_px"],
              [[e["f"], f, 1e-3 * f, width / 2, length / 2, width, length]])
    Rw = np.swapaxes(e["R"], 1, 2) if wrong_rotation else e["R"]
    write_csv(folder / "images.csv", ["image", "X", "Y", "Z"] + COLS_R, [[f"img{i:03d}", *(e["C"][i] + off), *Rw[i].ravel()] for i in range(15)])
    write_csv(folder / "points.csv", ["point", "X", "Y", "Z"], [[f"p{p}", *(x + off)] for p, x in enumerate(e["X"])])
    write_csv(folder / "observations.csv", ["image", "point", "u", "v", "sigma_px"],
              [[f"img{c:03d}", f"p{p}", z[0] + width / 2, z[1] + length / 2, sig] for c, p, z in zip(o["cam"], o["pt"], uv)])
    write_csv(folder / "control.csv", ["point", "X", "Y", "Z", "sX", "sY", "sZ"], [[f"p{p}", *(gcp[p] + off), *SIG_GCP] for p in range(3)])
    write_csv(folder / "gnss.csv", ["image", "X", "Y", "Z", "sX", "sY", "sZ"], [[f"img{i:03d}", *(gnss[i] + off), *SIG_GNSS] for i in range(15)])
    return folder

def load_block(folder):
    """Read the exchange format. Returns par, obs, prior and names; coordinates are reduced by the mean camera position."""
    folder = Path(folder); num = lambda rows, cols: np.array([[float(r[c]) for c in cols] for r in rows])
    cam = read_csv(folder / "camera.csv")[0]; im, po = read_csv(folder / "images.csv"), read_csv(folder / "points.csv")
    ob = read_csv(folder / "observations.csv")
    xyz = ["X", "Y", "Z"]; i_of = {r["image"]: k for k, r in enumerate(im)}; p_of = {r["point"]: k for k, r in enumerate(po)}
    C = num(im, xyz); origin = np.round(C.mean(0)); f = float(cam["f_px"])
    par = dict(R=num(im, COLS_R).reshape(-1, 3, 3), C=C - origin, X=num(po, xyz) - origin, f=f)
    obs_ = dict(cam=np.array([i_of[r["image"]] for r in ob]), pt=np.array([p_of[r["point"]] for r in ob]),
                uv=num(ob, ["u", "v"]) - [float(cam["cx_px"]), float(cam["cy_px"])], sig=num(ob, ["sigma_px"])[:, 0])
    prior_ = {}
    sd_cols = ["sX", "sY", "sZ"]
    for key, name, idx, col in (("gcp", "control.csv", p_of, "point"), ("gnss", "gnss.csv", i_of, "image")):
        if (folder / name).exists():
            rows = read_csv(folder / name)
            if rows:
                prior_[key] = (np.array([idx[r[col]] for r in rows]), num(rows, xyz) - origin, num(rows, sd_cols))
    sf = float(cam["sigma_f_px"])
    if sf > 0: prior_["f"] = (float(cam["f_prior_px"]), sf)
    return par, obs_, prior_, dict(images=list(i_of), points=list(p_of), origin=origin, fix_f=sf == 0)

# %% [markdown]
# ## C2. Check the conventions before the covariance
#
# A wrong convention is the most frequent error in such an export. Compute the reprojection rms for four readings of the rotation: as given; transposed (world-to-camera); with camera axes $y$ up and $z$ backwards, $R\,\mathrm{diag}(1, -1, -1)$; and transposed with those axes. The right reading gives an rms close to the stated noise and positive depths; the others are far off. Implement `check_block`; the test then feeds it a block whose rotations were exported transposed.

# %%
FLIP = np.diag([1.0, -1.0, -1.0])
READINGS = {"as given": lambda R: R, "transposed": lambda R: np.swapaxes(R, 1, 2),
            "y up, z back": lambda R: R @ FLIP, "transposed, y up, z back": lambda R: np.swapaxes(R, 1, 2) @ FLIP}

def check_block(par, obs, prior):
    """Reprojection rms (pixels) and fraction of positive depths for each reading, and basic sanity of the block."""
    R = par["R"]
    out = dict(orthonormal=float(np.abs(np.einsum("nij,nik->njk", R, R) - np.eye(3)).max()), det_min=float(np.linalg.det(R).min()),
               min_rays=int(np.bincount(obs["pt"], minlength=len(par["X"])).min()), has_datum=("gnss" in prior or "gcp" in prior), rms={}, front={})
    for name, fun in READINGS.items():
        # >>> SOLUTION
        uv, q = project(fun(R)[obs["cam"]], par["C"][obs["cam"]], par["X"][obs["pt"]], par["f"])
        out["rms"][name] = float(np.sqrt(np.mean((obs["uv"] - uv) ** 2))); out["front"][name] = float(np.mean(q[:, 2] > 0))
        # === STUB
        #| raise NotImplementedError("TODO: out['rms'][name] and out['front'][name]")
        # <<< END
    ok = {k: v for k, v in out["rms"].items() if out["front"][k] > 0.99}
    out["best"] = min(ok, key=ok.get) if ok else "none"
    return out

standin = data.using_standin()
frames = data.load_flight_frames(data.load_manifest()["flights"][0]["name"], limit=1)
n_rows, n_cols = next(iter(frames.values())).shape[-2:]
own_folder = os.environ.get("UQCOURSE_BLOCK")
tmp = Path(tempfile.mkdtemp(prefix="uqcourse_block_"))
folder = Path(own_folder) if own_folder else write_example(tmp / "example", n_cols, n_rows)
par_o, obs_o, prior_o, names = load_block(folder)
chk = check_block(par_o, obs_o, prior_o)
bad = check_block(*load_block(write_example(tmp / "transposed", n_cols, n_rows, wrong_rotation=True))[:3])
results["own"] = dict(standin=standin, example=own_folder is None, frame=[int(n_rows), int(n_cols)], n_img=len(par_o["C"]), n_pts=len(par_o["X"]),
                      n_obs=len(obs_o["cam"]), check=chk, transposed_best=bad["best"])
print("synthetic example block" if own_folder is None else "your block", f"| frames {n_rows} x {n_cols} ({'stand-in' if standin else 'your data'})")
print(f"{len(par_o['C'])} images, {len(par_o['X'])} points, {len(obs_o['cam'])} image points, fewest rays {chk['min_rays']}, datum {chk['has_datum']}")
print("reprojection rms, pixels:", {k: round(v, 2) for k, v in chk["rms"].items()}, "-> best:", chk["best"])
print("block exported with transposed rotations -> best:", bad["best"])

# %% [markdown]
# ## C3. Marginals of the block
#
# Re-adjust from the exported solution: it should barely move. Estimate the **variance factor** $\hat\sigma_0^2 = \chi^2/\text{dof}$, which tells whether the stated image noise fits the residuals, then print marginals of cameras and points. Finally repeat with a random half of the tie points, to see what a thinned export does.

# %%
par_o = dict(par_o, R=READINGS[chk["best"]](par_o["R"])) if chk["best"] != "none" else par_o
if chk["min_rays"] < 2 or not chk["has_datum"]:
    print("Points with fewer than two rays, or no control and no GNSS: remove the points, and choose a datum (A4) before asking for a covariance.")
else:
    est_o, c2_o, it_o = adjust(par_o, obs_o, prior_o, fix_f=names["fix_f"])
    n_prior = sum(3 * len(prior_o[k][0]) for k in ("gcp", "gnss") if k in prior_o) + ("f" in prior_o)
    # >>> SOLUTION
    dof_o = 2 * len(obs_o["cam"]) + n_prior - 6 * len(par_o["C"]) - 3 * len(par_o["X"]) - (not names["fix_f"])
    # === STUB
    #| dof_o = ...   # TODO: observations (image coordinates and n_prior) minus unknowns
    # <<< END
    Sa_o, Sq_o, _ = marginals(est_o, obs_o, prior_o, fix_f=names["fix_f"])
    sdc = np.sqrt(np.diag(Sa_o)[:-1]).reshape(-1, 6); sdp = sd_pts(Sq_o)
    keep = np.sort(np.random.default_rng(3).permutation(len(par_o["X"]))[: len(par_o["X"]) // 2])
    if "gcp" in prior_o: keep = np.union1d(keep, prior_o["gcp"][0])
    m = np.isin(obs_o["pt"], keep); new = -np.ones(len(par_o["X"]), int); new[keep] = np.arange(len(keep))
    obs_h = dict(cam=obs_o["cam"][m], pt=new[obs_o["pt"][m]], uv=obs_o["uv"][m], sig=obs_o["sig"][m])
    prior_h = dict(prior_o)
    if "gcp" in prior_o: prior_h["gcp"] = (new[prior_o["gcp"][0]], *prior_o["gcp"][1:])
    Sa_h = marginals(dict(est_o, X=est_o["X"][keep]), obs_h, prior_h, fix_f=names["fix_f"])[0]
    ratio_h = np.sqrt(np.diag(Sa_h)[:-1]).reshape(-1, 6) / sdc
    results["own"].update(variance_factor=c2_o / dof_o, dof=int(dof_o), moved_m=float(np.abs(est_o["X"] - par_o["X"]).max()),
                          sd_att_deg=float(np.degrees(np.median(sdc[:, :3]))), sd_C_mm=(1000 * np.median(sdc[:, 3:], 0)).tolist(),
                          sd_X_mm=(1000 * np.median(sdp, 0)).tolist(), sd_f=float(np.sqrt(Sa_o[-1, -1])), half_att=float(np.median(ratio_h[:, :3])))
    print(f"re-adjustment moved the points by at most {1000 * results['own']['moved_m']:.3f} mm; variance factor {c2_o / dof_o:.3f} on {dof_o} degrees of freedom")
    print(f"median sd: attitude {results['own']['sd_att_deg']:.3f} deg, camera position", 1000 * np.median(sdc[:, 3:], 0), "mm, points", 1000 * np.median(sdp, 0), "mm")
    print(f"half of the tie points: attitude sd larger by a factor {results['own']['half_att']:.2f}")

# %% [markdown]
# **For your notes on your own instrument.**
#
# 1. Which of the six files can your software export directly, which need a converter, and which quantity does it not give at all? Is the exported rotation camera-to-world, and which way do its camera axes point?
# 2. Are the exported image coordinates distorted or undistorted? What did you do about it?
# 3. Is the antenna of your GNSS at the projection centre? If not, where is the lever arm applied?
# 4. Which ground points are independent of the adjustment, so that they can test it?
# 5. Your two bands are registered through a surface. Is the absolute height of that surface, or its relative height, the relevant uncertainty?

# %% [markdown] solution
# **Pointers.**
#
# - Convert and test with C2 before anything else. A block that reprojects at a few tenths of a pixel under one reading has the right convention.
# - Distorted coordinates with an undistorted model show up as a variance factor above one and a residual pattern that grows with the radius. Undistort with the software's own parameters, at the export.
# - A lever arm that is ignored is a shift in the camera frame. Flown in one heading it is a shift of the block; flown in two headings it partly averages in the horizontal, while the vertical part stays as long as the camera looks down.
# - The variance factor is a noise estimate conditional on the model. If it is not one, scale the image noise and keep the stated GNSS and control uncertainties, unless their own residuals say otherwise.
# - A thinned export overstates the camera covariance, because the software used all tie points. Export all of them, or state the thinning.
# - For the registration of two bands by a surface (Week 3.9), a common shift of cameras and surface changes nothing. What counts is the height relative to the cameras, and its error at the scale of the canopy, which the tie-point covariance does not contain: between tie points the surface is interpolated.

# %%
save_results(results)
