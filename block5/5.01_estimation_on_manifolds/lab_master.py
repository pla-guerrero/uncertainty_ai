# %% [markdown]
# # Lab 5.1 — Estimation on manifolds
#
# **Practice, 6 h.** A1 (1 h): SO(3) and SE(3) from scratch. A2 (1 h): compounded covariance against Monte Carlo. A3 (2.5 h): an error-state Kalman filter for IMU and GNSS on a UAV, tested with NEES and NIS. A4 (0.5 h): what the pose error does to the ground position of a pixel. A5 (1 h): a particle filter on a posterior with two modes.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.1` marks it.
#
# **Everything here is simulated.** The flight, the sensor noise and the geometry are teaching values, not the specification of an instrument.
#
# **Conventions** (notes, section 2): a pose $T = (R, \mathbf p)$ takes body coordinates to world coordinates; world axes are east, north, up. Errors are on the **right**: $T = \bar T\,\mathrm{Exp}(\boldsymbol\xi)$. A twist is ordered **translation first**, $\boldsymbol\xi = (\boldsymbol\rho, \boldsymbol\theta)$. Rotations are matrices.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import expm

from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}
DEG = np.pi / 180

# %% [markdown]
# ## A1. SO(3) and SE(3) from scratch
#
# All functions take arrays with any number of leading dimensions, so that thousands of samples go through one call: a rotation vector has shape `(..., 3)`, a rotation matrix `(..., 3, 3)`, a pose `(..., 4, 4)`.
#
# With $\theta = |\boldsymbol\theta|$ and $[\cdot]_\times$ the cross-product matrix:
#
# $$\mathrm{Exp}(\boldsymbol\theta) = I + \tfrac{\sin\theta}{\theta}[\boldsymbol\theta]_\times + \tfrac{1 - \cos\theta}{\theta^2}[\boldsymbol\theta]_\times^2, \qquad J_l(\boldsymbol\theta) = I + \tfrac{1 - \cos\theta}{\theta^2}[\boldsymbol\theta]_\times + \tfrac{\theta - \sin\theta}{\theta^3}[\boldsymbol\theta]_\times^2 .$$
#
# The coefficients are 0/0 at $\theta = 0$: use their series below $\theta = 10^{-4}$. The pose exponential is $\mathrm{Exp}(\boldsymbol\rho, \boldsymbol\theta) = (\mathrm{Exp}(\boldsymbol\theta),\ J_l(\boldsymbol\theta)\boldsymbol\rho)$.

# %%
def hat(w):
    """Cross-product matrix of w, shape (..., 3) -> (..., 3, 3)."""
    w = np.asarray(w, float)
    o = np.zeros(w.shape[:-1])
    return np.stack([np.stack([o, -w[..., 2], w[..., 1]], -1),
                     np.stack([w[..., 2], o, -w[..., 0]], -1),
                     np.stack([-w[..., 1], w[..., 0], o], -1)], -2)

def coefficients(theta):
    """sin(t)/t, (1-cos t)/t^2, (t-sin t)/t^3, with the series for small t."""
    small = theta < 1e-4
    t = np.where(small, 1.0, theta)
    a = np.where(small, 1 - theta**2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - theta**2 / 24, 2 * np.sin(t / 2) ** 2 / t**2)
    c = np.where(small, 1 / 6 - theta**2 / 120, (t - np.sin(t)) / t**3)
    return a[..., None, None], b[..., None, None], c[..., None, None]

def exp_so3(w):
    """Rotation matrix of the rotation vector w."""
    # >>> SOLUTION
    a, b, _ = coefficients(np.linalg.norm(w, axis=-1))
    W = hat(w)
    return np.eye(3) + a * W + b * W @ W
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def log_so3(R):
    """Rotation vector of R, for angles below pi - 1e-3 (the axis is ill-determined at pi)."""
    # >>> SOLUTION
    s = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    sin = np.linalg.norm(s, axis=-1)
    theta = np.arctan2(sin, 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1))
    assert np.all(theta < np.pi - 1e-3), "rotation too close to pi for this logarithm"
    scale = np.where(theta < 1e-4, 1 + theta**2 / 6, theta / np.where(sin == 0, 1.0, sin))
    return scale[..., None] * s
    # === STUB
    #| raise NotImplementedError("TODO")   # s = axis * sin(theta) from R - R^T, theta from arctan2
    # <<< END

def Jl(w):
    """Left Jacobian of SO(3). The right Jacobian is Jr(w) = Jl(-w)."""
    # >>> SOLUTION
    _, b, c = coefficients(np.linalg.norm(w, axis=-1))
    W = hat(w)
    return np.eye(3) + b * W + c * W @ W
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pose(R, p):
    T = np.zeros(np.broadcast_shapes(R.shape[:-2], np.shape(p)[:-1]) + (4, 4))
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, p, 1.0
    return T

def inv_pose(T):
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    return pose(Rt, -(Rt @ T[..., :3, 3:])[..., 0])

def exp_se3(xi):
    """Pose of the twist xi = (rho, theta)."""
    # >>> SOLUTION
    rho, w = xi[..., :3], xi[..., 3:]
    return pose(exp_so3(w), (Jl(w) @ rho[..., None])[..., 0])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def log_se3(T):
    """Twist (rho, theta) of the pose T."""
    # >>> SOLUTION
    w = log_so3(T[..., :3, :3])
    return np.concatenate([np.linalg.solve(Jl(w), T[..., :3, 3:])[..., 0], w], -1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def Ad(T):
    """Adjoint: T Exp(xi) T^-1 = Exp(Ad(T) xi), for xi = (rho, theta)."""
    # >>> SOLUTION
    R, p = T[..., :3, :3], T[..., :3, 3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3], A[..., 3:, 3:], A[..., :3, 3:] = R, R, hat(p) @ R
    return A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(511)
xi_test = rng.normal(size=(200, 6)) * np.array([2, 2, 2, 0.7, 0.7, 0.7])
xi_test = xi_test[np.linalg.norm(xi_test[:, 3:], axis=1) < 3.0]
T_test = exp_se3(xi_test)

def wedge(xi):
    M = np.zeros((4, 4))
    M[:3, :3], M[:3, 3] = hat(xi[3:]), xi[:3]
    return M

eta = np.array([0.3, -0.2, 0.5, 0.2, -0.4, 0.1])
T0 = T_test[0]
eps = 1e-6 * np.array([1.0, -2.0, 0.5])
w0 = np.array([0.8, -0.5, 1.1])
results["a1"] = dict(
    exp_vs_expm=float(max(np.abs(expm(wedge(x)) - T).max() for x, T in zip(xi_test, T_test))),
    roundtrip=float(np.abs(log_se3(T_test) - xi_test).max()),
    adjoint=float(np.abs(T0 @ exp_se3(eta) @ inv_pose(T0) - exp_se3(Ad(T0) @ eta)).max()),
    small_angle=float(np.abs(log_so3(exp_so3(np.array([1e-9, -2e-9, 3e-9]))) - np.array([1e-9, -2e-9, 3e-9])).max()),
    jr=float(np.abs(log_so3(exp_so3(-w0) @ exp_so3(w0 + eps)) - Jl(-w0) @ eps).max() / np.abs(eps).max()),
)
for k, v in results["a1"].items():
    print(f"{k:12s} {v:.2e}")

# %% [markdown]
# ## A2. The covariance of a compounded pose
#
# $T_1 = \bar T_1\mathrm{Exp}(\boldsymbol\xi_1)$ and $T_2 = \bar T_2\mathrm{Exp}(\boldsymbol\xi_2)$ with independent Gaussian errors. Example: $T_1$ is the pose of the UAV, $T_2$ the pose of something 10 m in front of it, seen from it. The notes derive, to first order,
#
# $$\Sigma \approx A\,\Sigma_1A^\top + \Sigma_2, \qquad A = \mathrm{Ad}_{\bar T_2^{-1}} .$$
#
# Implement it, and compare with Monte Carlo for three sizes of the rotation error. Two comparisons are given: the **naive** sum $\Sigma_1 + \Sigma_2$, and the **fourth-order** formula of the notes (section 4), which adds the terms of the Baker–Campbell–Hausdorff series.

# %%
def compound_cov(T2, S1, S2):
    """First-order covariance of the right error of T1 T2; independent errors."""
    # >>> SOLUTION
    A = Ad(inv_pose(T2))
    return A @ S1 @ A.T + S2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ad(xi):
    """Matrix of the Lie bracket: ad(a) b = [a, b], for twists (rho, theta)."""
    A = np.zeros((6, 6))
    A[:3, :3] = A[3:, 3:] = hat(xi[3:])
    A[:3, 3:] = hat(xi[:3])
    return A

GEN = np.stack([ad(e) for e in np.eye(6)])

def compound_cov_4(T2, S1, S2):
    """Covariance with all terms up to fourth order in the errors (independent, zero-mean errors)."""
    A = Ad(inv_pose(T2))
    Sa = A @ S1 @ A.T
    A1 = np.einsum("ij,iab,jbc->ac", Sa, GEN, GEN)            # E[ad(a) ad(a)]
    A2 = np.einsum("ij,iab,jbc->ac", S2, GEN, GEN)            # E[ad(b) ad(b)]
    B = np.einsum("ij,iab,bc,jdc->ad", Sa, GEN, S2, GEN)      # E[ad(a) b b' ad(a)']
    return Sa + S2 + B / 4 + (A1 @ S2 + S2 @ A1.T + A2 @ Sa + Sa @ A2.T) / 12

def discrepancy(S, S_ref):
    """Largest relative error of a variance along any direction: |eig(S_ref^-1 S) - 1|."""
    return float(np.abs(np.linalg.eigvals(np.linalg.solve(S_ref, S)).real - 1).max())

T1_BAR = pose(exp_so3(np.array([0.0, 0.0, 0.6])), np.array([5.0, -3.0, 30.0]))
T2_BAR = pose(exp_so3(np.array([0.2, -0.3, 1.0])), np.array([10.0, 0.0, 0.0]))
results["a2"] = {}
N_MC = 300_000
rng = np.random.default_rng(512)
print(f"{'rotation sd':>12s} {'first order':>12s} {'fourth order':>13s} {'naive sum':>10s}   largest relative error of a variance")
LEVER_DIR = T2_BAR[:3, :3].T @ np.array([1.0, 0.0, 0.0])        # the 10 m baseline, seen from the second body frame
for deg in (1, 3, 10, 15):
    S = np.diag(np.r_[np.full(3, 0.05**2), np.full(3, (deg * DEG) ** 2)])
    L = np.sqrt(np.diag(S))
    x1, x2 = L * rng.standard_normal((N_MC, 6)), L * rng.standard_normal((N_MC, 6))
    err = log_se3(inv_pose(T1_BAR @ T2_BAR) @ (T1_BAR @ exp_se3(x1)) @ (T2_BAR @ exp_se3(x2)))
    S_mc = err.T @ err / N_MC
    S_1 = compound_cov(T2_BAR, S, S)
    row = dict(first=discrepancy(S_1, S_mc), fourth=discrepancy(compound_cov_4(T2_BAR, S, S), S_mc), naive=discrepancy(S + S, S_mc),
               along_mc=float(np.sqrt(LEVER_DIR @ S_mc[:3, :3] @ LEVER_DIR)), along_first=float(np.sqrt(LEVER_DIR @ S_1[:3, :3] @ LEVER_DIR)),
               across_mc=float(np.sqrt((np.trace(S_mc[:3, :3]) - LEVER_DIR @ S_mc[:3, :3] @ LEVER_DIR) / 2)),
               across_first=float(np.sqrt((np.trace(S_1[:3, :3]) - LEVER_DIR @ S_1[:3, :3] @ LEVER_DIR) / 2)))
    results["a2"][str(deg)] = row
    print(f"{deg:9d} deg {row['first']:12.3f} {row['fourth']:13.3f} {row['naive']:10.3f}   position sd, MC / first order: along the baseline {row['along_mc']:.3f}/{row['along_first']:.3f} m, across {row['across_mc']:.3f}/{row['across_first']:.3f} m")

# %% [markdown]
# **A chain of poses.** Dead reckoning: 100 steps of 1 m forward, with an independent heading error per step (and small errors on the other axes). Propagate the covariance by your formula. The mean rotation is the identity, so to first order the same $6 \times 6$ matrix $\Sigma$ is claimed for two descriptions of the error:
#
# 1. the **twist** $\mathrm{Log}(\bar T^{-1}T)$;
# 2. the **coordinates**: the difference of the positions in the world, together with the rotation vector.
#
# For which of the two is $\mathcal N(0, \Sigma)$ a good description of the samples? The normalised squared error $\mathbf e^\top\Sigma^{-1}\mathbf e$ should average 6.

# %%
N_STEP, N_CH = 100, 20_000
STEP = pose(np.eye(3), np.array([1.0, 0.0, 0.0]))
rng = np.random.default_rng(513)
results["chain"] = {}
for sd_heading in (0.01, 0.03):
    sd_step = np.array([0.02, 0.02, 0.02, 0.003, 0.003, sd_heading])
    T_s, T_m, S_c = np.broadcast_to(np.eye(4), (N_CH, 4, 4)), np.eye(4), np.zeros((6, 6))
    for k in range(N_STEP):
        T_s = T_s @ STEP @ exp_se3(sd_step * rng.standard_normal((N_CH, 6)))
        # >>> SOLUTION
        S_c = compound_cov(STEP, S_c, np.diag(sd_step**2))
        T_m = T_m @ STEP
        # === STUB
        #| S_c = ...   # TODO: covariance after one more step
        #| T_m = ...   # TODO: mean pose after one more step
        # <<< END
    e_tw = log_se3(inv_pose(T_m) @ T_s)
    e_co = np.concatenate([T_s[:, :3, 3] - T_m[:3, 3], e_tw[:, 3:]], 1)
    q_tw, q_co = (np.einsum("ni,ij,nj->n", e, np.linalg.inv(S_c), e) for e in (e_tw, e_co))
    c95 = stats.chi2.ppf(0.95, 6)
    c = dict(q_twist=float(q_tw.mean()), cover_twist=float(np.mean(q_tw < c95)), q_coord=float(q_co.mean()), cover_coord=float(np.mean(q_co < c95)),
             mean_x=float(T_s[:, 0, 3].mean()), sd=np.sqrt(np.diag(S_c)).tolist())
    results["chain"][str(sd_heading)] = c
    print(f"heading error {sd_heading} rad per step: stated sd after {N_STEP} m: x {c['sd'][0]:.2f} m, y {c['sd'][1]:.2f} m, heading {c['sd'][5]:.2f} rad; mean x {c['mean_x']:.2f} m")
    print(f"    twist:       mean squared error {c['q_twist']:6.1f}, 95 % region covers {c['cover_twist']:.3f}")
    print(f"    coordinates: mean squared error {c['q_coord']:6.1f}, 95 % region covers {c['cover_coord']:.3f}")

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.plot(T_s[:3000, 0, 3], T_s[:3000, 1, 3], ".", ms=2, alpha=0.4, label="samples")
phi = np.linspace(0, 2 * np.pi, 200)
w_, V_ = np.linalg.eigh(S_c[:2, :2])
el = (V_ * np.sqrt(w_ * stats.chi2.ppf(0.95, 2))) @ np.stack([np.cos(phi), np.sin(phi)])
ax.plot(100 + el[0], el[1], "k", lw=1, label="95 % ellipse in coordinates")
ax.set(xlabel="x [m]", ylabel="y [m]", title="End points, 0.03 rad per step"); ax.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** (i) Why does the naive sum fail in A2 even at 1 degree? (ii) At 10 degrees the first-order formula is right across the baseline and far too small along it. Why? (iii) In the chain, one matrix describes the samples better in one set of coordinates than in the other. What does the twist get right, and what does it still miss at 0.03 rad per step?

# %% [markdown] solution
# **Answer.** (i) The two errors are expressed in different body frames, 10 m apart. A rotation error of the first pose moves the second sideways by lever arm times angle, $10\ \text{m} \times 1° = 0.17$ m, against a translation error of 0.05 m. The adjoint contains this coupling in the block $[\mathbf p]_\times R$; the plain sum knows nothing of the lever arm. This is a first-order effect, so it does not go away for small errors. (ii) Along the baseline a rotation has no first-order effect, so the formula states only the two translation errors, 0.071 m. The second-order term of the series, $\tfrac12[\boldsymbol\xi_1', \boldsymbol\xi_2]$, contains $10\ \text{m}\times$ a product of two angles, with standard deviation $10\,\sigma_\theta^2/\sqrt2 = 0.215$ m at 10 degrees. It is small against the error *across* the baseline and large against the error *along* it. What decides is the curvature compared with the stated uncertainty in the same direction. (iii) The end points lie on an arc. In world coordinates the first-order law replaces the arc by its tangent: the stated standard deviation along $x$ is 0.20 m, while the mean end point has moved back by 2.2 m at 0.03 rad per step. The exponential map contains the turning, so the twist follows an arc of constant curvature. It does not follow a path whose heading wandered in between, and that remainder is again large compared with 0.20 m. The twist extends the range in which the linear propagation is usable; it does not remove the limit.

# %% [markdown]
# ## A3. An error-state Kalman filter for IMU and GNSS
#
# **The flight (teaching model).** A multirotor flies four survey lines of about 50 m at 5 m/s and 30 m height, after 4 s of hovering. The IMU gives specific force and angular rate at 50 Hz, with white noise and with biases that wander slowly; GNSS gives the antenna position at 5 Hz with 2 cm (horizontal) and 4 cm (vertical) noise, as from a carrier-phase solution. The true trajectory obeys the discrete kinematics of the filter exactly: integration error is excluded on purpose, so that every failure below has the cause we give it.
#
# **Nominal state**: $\mathbf p, \mathbf v, R, \mathbf b_a, \mathbf b_g$. **Error state**, 15 numbers in this order: $\delta\mathbf p, \delta\mathbf v, \delta\boldsymbol\theta, \delta\mathbf b_a, \delta\mathbf b_g$, with $R_\text{true} = R\,\mathrm{Exp}(\delta\boldsymbol\theta)$ and the others additive (true minus estimate).

# %%
DT, GNSS_EVERY = 0.02, 10
G_W = np.array([0.0, 0.0, -9.81])
LEVER = np.array([0.10, 0.0, 0.15])                  # antenna in the body frame [m], known
NOISE = dict(acc=0.02, gyro=1.0e-3, acc_walk=1.0e-3, gyro_walk=5.0e-5)      # per sqrt(Hz); walks per sqrt(s)
SD_GNSS = np.array([0.02, 0.02, 0.04])
SD_INIT = np.r_[np.full(3, 0.05), np.full(3, 0.05), np.array([2.0, 2.0, 8.0]) * DEG, np.full(3, 0.05), np.full(3, 0.2 * DEG)]
P_, V_, TH_, BA_, BG_ = (slice(i, i + 3) for i in range(0, 15, 3))

def make_flight(turn_heading):
    """True states and noise-free IMU signals. turn_heading: the nose follows the line (True) or keeps pointing east (False)."""
    t = np.arange(0, 60.0 + DT / 2, DT)
    vc, yaw = np.zeros((len(t), 3)), np.zeros(len(t))
    for i in range(4):
        t0 = 4.0 + 14.0 * i
        vc[(t >= t0) & (t < t0 + 10), 0] = 5.0 * (-1) ** i
        vc[(t >= t0 + 10) & (t < t0 + 14), 1] = 2.5
        if turn_heading:
            yaw += np.pi * np.clip((t - t0 - 10) / 4, 0, 1)
    def smooth(x, n=51):
        k = np.convolve(np.ones(n) / n, np.ones(n) / n)
        return np.convolve(np.pad(x, (n - 1, n - 1), mode="edge"), k, mode="valid")
    v = np.stack([smooth(vc[:, j]) for j in range(3)], -1)
    yaw = smooth(yaw)
    acc = np.diff(v, axis=0, append=v[-1:]) / DT
    p = np.zeros_like(v); p[0] = (0.0, 0.0, 30.0)
    for k in range(len(t) - 1):
        p[k + 1] = p[k] + v[k] * DT + 0.5 * acc[k] * DT**2
    f = acc - G_W                                       # specific force, world axes; a multirotor pushes along its own z axis
    zb = f / np.linalg.norm(f, axis=1, keepdims=True)
    xh = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], -1)
    yb = np.cross(zb, xh); yb /= np.linalg.norm(yb, axis=1, keepdims=True)
    R = np.stack([np.cross(yb, zb), yb, zb], -1)
    gyro = np.zeros_like(v); gyro[:-1] = log_so3(np.swapaxes(R[:-1], -1, -2) @ R[1:]) / DT
    return dict(t=t, p=p, v=v, R=R, f_b=(np.swapaxes(R, -1, -2) @ f[..., None])[..., 0], w_b=gyro)

FLIGHT = make_flight(turn_heading=True)
print(f"{len(FLIGHT['t'])} IMU samples, largest acceleration {np.abs(np.diff(FLIGHT['v'], axis=0)).max() / DT:.1f} m/s^2,"
      f" largest tilt {np.degrees(np.arccos(FLIGHT['R'][:, 2, 2])).max():.0f} deg")

# %% [markdown]
# **Write the filter.** All arrays carry a leading dimension for the runs, so that the Monte Carlo over repeated flights is one call.
#
# Prediction, with corrected signals $\hat{\mathbf a} = \mathbf a_m - \mathbf b_a$ and $\hat{\boldsymbol\omega} = \boldsymbol\omega_m - \mathbf b_g$ and the step $\tau$: $\mathbf p \leftarrow \mathbf p + \mathbf v\tau + \tfrac12(R\hat{\mathbf a} + \mathbf g)\tau^2$, $\mathbf v \leftarrow \mathbf v + (R\hat{\mathbf a} + \mathbf g)\tau$, $R \leftarrow R\,\mathrm{Exp}(\hat{\boldsymbol\omega}\tau)$. The transition matrix $\Phi$ of the error state is derived in the notes (section 6): fill in its blocks. The matrix $\Gamma$ that maps the IMU noise into the error state uses the same blocks as the biases.
#
# Update with a position fix $\mathbf z = \mathbf p + R\,\mathbf l + \text{noise}$: fill in the Jacobian with respect to the error state, the gain, the injection and the reset.

# %%
def transition(R, a_hat, w_hat):
    """Error-state transition matrix, shape (runs, 15, 15)."""
    Phi = np.broadcast_to(np.eye(15), (len(R), 15, 15)).copy()
    # >>> SOLUTION
    RA = R @ hat(a_hat)
    Phi[:, P_, V_] = np.eye(3) * DT
    Phi[:, V_, TH_], Phi[:, P_, TH_] = -RA * DT, -0.5 * RA * DT**2
    Phi[:, V_, BA_], Phi[:, P_, BA_] = -R * DT, -0.5 * R * DT**2
    Phi[:, TH_, TH_] = np.swapaxes(exp_so3(w_hat * DT), -1, -2)
    Phi[:, TH_, BG_] = -Jl(-w_hat * DT) * DT
    # === STUB
    #| ...   # TODO: blocks (p,v), (v,th), (p,th), (v,ba), (p,ba), (th,th), (th,bg)
    # <<< END
    return Phi

def predict(x, P, a_m, w_m, noise):
    a_hat, w_hat = a_m - x["ba"], w_m - x["bg"]
    Phi = transition(x["R"], a_hat, w_hat)
    G = Phi[:, :, 9:15].copy(); G[:, 9:, :] = 0.0                   # white IMU noise enters like a bias lasting one step
    w = np.r_[np.full(3, noise["acc"] ** 2), np.full(3, noise["gyro"] ** 2)] / DT
    P = Phi @ P @ np.swapaxes(Phi, -1, -2) + (G * w) @ np.swapaxes(G, -1, -2)
    P[:, range(9, 15), range(9, 15)] += np.r_[np.full(3, noise["acc_walk"] ** 2), np.full(3, noise["gyro_walk"] ** 2)] * DT
    acc = (x["R"] @ a_hat[..., None])[..., 0] + G_W
    return dict(p=x["p"] + x["v"] * DT + 0.5 * acc * DT**2, v=x["v"] + acc * DT, R=x["R"] @ exp_so3(w_hat * DT), ba=x["ba"], bg=x["bg"]), P

def gnss_update(x, P, z, sd_gnss):
    """Returns the state, the covariance, the NIS of this fix and the innovation."""
    M = len(P)
    H = np.zeros((M, 3, 15))
    # >>> SOLUTION
    H[:, :, P_] = np.eye(3)
    H[:, :, TH_] = -x["R"] @ hat(LEVER)
    innov = z - x["p"] - x["R"] @ LEVER
    PHt = P @ np.swapaxes(H, -1, -2)
    S = H @ PHt + np.diag(sd_gnss**2)
    K = np.swapaxes(np.linalg.solve(S, np.swapaxes(PHt, -1, -2)), -1, -2)
    dx = (K @ innov[..., None])[..., 0]
    nis = np.einsum("ni,ni->n", innov, np.linalg.solve(S, innov[..., None])[..., 0])
    A = np.eye(15) - K @ H                                            # Joseph form: symmetric and positive for any gain
    P = A @ P @ np.swapaxes(A, -1, -2) + (K * sd_gnss**2) @ np.swapaxes(K, -1, -2)
    x = dict(p=x["p"] + dx[:, P_], v=x["v"] + dx[:, V_], R=x["R"] @ exp_so3(dx[:, TH_]), ba=x["ba"] + dx[:, BA_], bg=x["bg"] + dx[:, BG_])
    J = np.broadcast_to(np.eye(15), (M, 15, 15)).copy()               # reset: the error is now measured from the new estimate
    J[:, TH_, TH_] = Jl(-dx[:, TH_])
    P = J @ P @ np.swapaxes(J, -1, -2)
    # === STUB
    #| ...   # TODO: H, innovation, S, K, dx, nis, covariance (Joseph form), injection into x, reset of the covariance
    # <<< END
    return x, P, nis, innov

def error_state(flight, k, x):
    """True minus estimate, in the coordinates of the error state."""
    dR = log_so3(np.swapaxes(x["R"], -1, -2) @ flight["R"][k])
    return np.concatenate([flight["p"][k] - x["p"], flight["v"][k] - x["v"], dR, x["ba_true"] - x["ba"], x["bg_true"] - x["bg"]], -1)

# %% [markdown]
# **Simulate and test.** `run` draws for every run its own initial error (from the stated initial covariance), its own biases and its own noise, and runs the filter. The filter can be told a noise that differs from the true one. NEES is $\mathbf e^\top P^{-1}\mathbf e$ with the 15-component error; NIS is computed from the innovations, without the truth.

# %%
def run(flight, M, seed, told_noise=NOISE, told_gnss=SD_GNSS, gnss_memory=None):
    """gnss_memory: correlation time [s] of 90 % of the GNSS error variance (None: white)."""
    rng = np.random.default_rng(seed)
    n = len(flight["t"])
    e0 = SD_INIT * rng.standard_normal((M, 15))
    ba_true, bg_true = e0[:, BA_].copy(), e0[:, BG_].copy()           # the filter starts with zero biases
    x = dict(p=flight["p"][0] - e0[:, P_], v=flight["v"][0] - e0[:, V_], R=flight["R"][0] @ exp_so3(-e0[:, TH_]),
             ba=np.zeros((M, 3)), bg=np.zeros((M, 3)))
    P = np.broadcast_to(np.diag(SD_INIT**2), (M, 15, 15)).copy()
    slow = rng.standard_normal((M, 3))
    out = dict(t=[], nees=[], nis=[], err=[], P=[], k=[], R=[], p=[], innov=[])
    for k in range(n - 1):
        a_m = flight["f_b"][k] + ba_true + NOISE["acc"] / np.sqrt(DT) * rng.standard_normal((M, 3))
        w_m = flight["w_b"][k] + bg_true + NOISE["gyro"] / np.sqrt(DT) * rng.standard_normal((M, 3))
        ba_true = ba_true + NOISE["acc_walk"] * np.sqrt(DT) * rng.standard_normal((M, 3))
        bg_true = bg_true + NOISE["gyro_walk"] * np.sqrt(DT) * rng.standard_normal((M, 3))
        x, P = predict(x, P, a_m, w_m, told_noise)
        if (k + 1) % GNSS_EVERY == 0:
            e_z = rng.standard_normal((M, 3))
            if gnss_memory is not None:
                phi = np.exp(-GNSS_EVERY * DT / gnss_memory)
                slow = phi * slow + np.sqrt(1 - phi**2) * rng.standard_normal((M, 3))
                e_z = np.sqrt(0.1) * e_z + np.sqrt(0.9) * slow
            z = flight["p"][k + 1] + flight["R"][k + 1] @ LEVER + SD_GNSS * e_z
            x, P, nis, innov = gnss_update(x, P, z, told_gnss)
            e = error_state(flight, k + 1, dict(x, ba_true=ba_true, bg_true=bg_true))
            out["nees"].append(np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0]))
            for key, val in dict(t=flight["t"][k + 1], nis=nis, err=e, P=P, k=k + 1, R=x["R"], p=x["p"], innov=innov).items():
                out[key].append(val)
    return {key: np.array(val) for key, val in out.items()}

M_RUNS = 100
scen = {}
scen["as stated"] = run(FLIGHT, M_RUNS, 100)
LO, HI = stats.chi2.ppf([0.025, 0.975], 15 * M_RUNS) / M_RUNS
g = scen["as stated"]
late = g["t"] > 30
K_late, n_fix = int(late.sum()), len(g["t"])
NLO, NHI = stats.chi2.ppf([0.025, 0.975], 3 * n_fix * M_RUNS) / (n_fix * M_RUNS)
inside = float(np.mean((g["nees"].mean(1) > LO) & (g["nees"].mean(1) < HI)))
results["eskf"] = dict(M=M_RUNS, n_fix=n_fix, nees_band=[LO, HI], nis_band=[NLO, NHI], inside=inside)
print(f"95 % band of the run-averaged NEES ({M_RUNS} runs, 15 states): {LO:.2f} to {HI:.2f};  of the mean NIS ({n_fix} fixes x {M_RUNS} runs): {NLO:.3f} to {NHI:.3f}")
print(f"share of the {n_fix} epochs with the run-averaged NEES inside the band: {inside:.2f}")

def describe(name):
    s = scen[name]
    pos = np.einsum("kni,kni->kn", s["err"][..., P_], np.linalg.solve(s["P"][..., P_, P_], s["err"][..., P_, None])[..., 0])
    att = np.einsum("kni,kni->kn", s["err"][..., TH_], np.linalg.solve(s["P"][..., TH_, TH_], s["err"][..., TH_, None])[..., 0])
    sd = np.sqrt(np.einsum("knii->kni", s["P"]))[late].mean((0, 1))
    rms = np.sqrt((s["err"][late] ** 2).mean((0, 1)))
    row = dict(nees_final=float(s["nees"][-1].mean()), nees_late=float(s["nees"][late].mean()), nis=float(s["nis"].mean()), nis_late=float(s["nis"][late].mean()),
               lag1=float((s["innov"][1:] * s["innov"][:-1])[late[1:]].mean() / (s["innov"][late] ** 2).mean()),
               nees_pos=float(pos[late].mean()), nees_att=float(att[late].mean()),
               sd_east=float(sd[0]), rms_east=float(rms[0]), sd_tilt=float(sd[6] / DEG), rms_tilt=float(rms[6] / DEG),
               sd_yaw=float(sd[8] / DEG), rms_yaw=float(rms[8] / DEG))
    print(f"{name:26s} NEES end {row['nees_final']:7.1f}  after 30 s {row['nees_late']:7.1f}  (position {row['nees_pos']:5.1f}, attitude {row['nees_att']:5.1f})"
          f"  NIS {row['nis']:6.3f} lag-1 corr. {row['lag1']:+.2f} | east {1000 * row['sd_east']:4.1f}/{1000 * row['rms_east']:4.1f} mm"
          f"  tilt {row['sd_tilt']:.3f}/{row['rms_tilt']:.3f}  heading {row['sd_yaw']:.3f}/{row['rms_yaw']:.3f} deg (stated/actual)")
    return row

results["eskf"]["as stated"] = describe("as stated")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(g["t"], g["nees"].mean(1)); ax[0].axhspan(LO, HI, alpha=0.2); ax[0].set(xlabel="t [s]", ylabel="NEES, mean of runs")
for j, lab in ((6, "roll"), (7, "pitch"), (8, "heading")):
    ax[1].semilogy(g["t"], np.sqrt(g["P"][:, :, j, j]).mean(1) / DEG, label=lab)
ax[1].set(xlabel="t [s]", ylabel="stated sd [deg]"); ax[1].legend(); plt.show()

# %% [markdown]
# **A wrong statement about the noise.** Five cases. The data-generating process is the same in the first three; only what the filter is told changes. In the fourth, the filter is told the correct standard deviation of the GNSS error, but 90 % of its variance has a correlation time of 60 s (multipath, residual atmosphere), which the filter does not know.
#
# A fifth case repairs the fourth in the way a practitioner might: the GNSS noise told to the filter is reduced until the mean NIS is close to 3.
#
# Commit a guess before running: in which cases does NIS, the only one of the two that you can compute in the field, point in the wrong direction?

# %%
CASES = {
    "GNSS sd told 1/2": dict(told_gnss=SD_GNSS / 2),
    "GNSS sd told x 2": dict(told_gnss=SD_GNSS * 2),
    "IMU noise told 1/5": dict(told_noise=dict(NOISE, acc=NOISE["acc"] / 5, gyro=NOISE["gyro"] / 5)),
    "GNSS error with memory": dict(gnss_memory=60.0),
    "memory, tuned on NIS": dict(gnss_memory=60.0, told_gnss=0.33 * SD_GNSS),
}
for i, (name, kw) in enumerate(CASES.items()):
    scen[name] = run(FLIGHT, M_RUNS, 101 + i, **kw)
    results["eskf"][name] = describe(name)

# %% [markdown]
# **Stop and explain.** (i) "GNSS sd told x 2" and "GNSS error with memory" both give a mean NIS far below 3. What is the state of the position estimate in each? (ii) What did tuning on NIS do in the last case, and why? (iii) Which observation would reveal the truth?

# %% [markdown] solution
# **Answer.** (i) In the first case the filter is too cautious: the estimate has an rms error of 14 mm in east and claims 23 mm. In the second it is overconfident: 21 mm against a claim of 13 mm, with a position NEES of 9.3 instead of 3. The slow part of the GNSS error looks like motion. The filter follows it, the next fix agrees with the prediction, and the innovations contain only the part of the error that is new. A low NIS says "the sensors agree with each other better than I expected"; it does not say "I am right". (ii) Tuning brought the mean NIS to about 3 and made the position NEES worse, 50 instead of 9: the reader of the innovations concluded that the GNSS is better than specified. NIS tests the model only as far as the error shows in the innovations; an error that the state can absorb does not show. (iii) An independent reference for the state: check points on the ground, a second receiver with its own errors, or a later flight over the same targets. Two remedies exist: put the slow error into the state as a Gauss–Markov process, or state its variance as a term that averaging does not reduce (the fixed patterns of Week 1.5). The innovations also have to be uncorrelated in time. That test separates the untuned case (correlation 0.43 between successive fixes) from the merely cautious filter (0.16) only by degree, and after the tuning it is silent (0.03): both tests that need no truth can be passed by a filter whose position error is four times what it states.

# %% [markdown]
# ## A4. From the pose to the ground position of a pixel
#
# A pixel looks along the body-frame ray $\mathbf r = (x, y, -1)$ (a camera looking straight down, $x$ and $y$ the tangents of the field angles; mounting angles taken as known). On flat ground at height 0 it sees
#
# $$\mathbf X = \mathbf p + \lambda\,R\mathbf r, \qquad \lambda = -p_z/(R\mathbf r)_z .$$
#
# Implement the point and its Jacobian with respect to $(\delta\mathbf p, \delta\boldsymbol\theta)$ (notes, section 9).

# %%
def ground_point(p, R, r):
    d = (R @ r[..., None])[..., 0]
    return (p - (p[..., 2:] / d[..., 2:]) * d)[..., :2]

def ground_jacobian(p, R, r):
    """2 x 6 Jacobian of the ground point with respect to (dp, dtheta), batched over runs."""
    # >>> SOLUTION
    d = (R @ r[..., None])[..., 0]
    lam = -p[..., 2] / d[..., 2]
    Pi = np.broadcast_to(np.eye(3), R.shape).copy()
    Pi[..., :, 2] -= d / d[..., 2:]
    return np.concatenate([Pi, -lam[..., None, None] * Pi @ R @ hat(r)], -1)[..., :2, :]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

RAYS = {"centre": np.array([0.0, 0.0, -1.0]), "corner": np.array([0.35, 0.25, -1.0])}
idx = [0, 1, 2, 6, 7, 8]                             # position and attitude within the error state

def ground_budget(s, flight, t_at, ray):
    """Stated and actual ground error at the epoch nearest t_at."""
    j = int(np.argmin(np.abs(s["t"] - t_at)))
    k = s["k"][j]
    J = ground_jacobian(s["p"][j], s["R"][j], ray)
    S = s["P"][j][np.ix_(range(M_RUNS), idx, idx)]
    C = J @ S @ np.swapaxes(J, -1, -2)
    e = ground_point(flight["p"][k][None], flight["R"][k][None], ray) - ground_point(s["p"][j], s["R"][j], ray)
    q = np.einsum("ni,ni->n", e, np.linalg.solve(C, e[..., None])[..., 0])
    Cp = J[..., :3] @ S[:, :3, :3] @ np.swapaxes(J[..., :3], -1, -2)
    Ca = J[..., 3:] @ S[:, 3:, 3:] @ np.swapaxes(J[..., 3:], -1, -2)
    tr = lambda A: float(np.sqrt(np.einsum("nii->n", A).mean()))
    return dict(stated=tr(C), actual=float(np.sqrt((e**2).sum(1).mean())), from_position=tr(Cp), from_attitude=tr(Ca),
                mean_q=float(q.mean()), cover95=float(np.mean(q < stats.chi2.ppf(0.95, 2))))

scen["fixed heading"] = run(make_flight(turn_heading=False), M_RUNS, 110)
FLIGHTS = {"as stated": FLIGHT, "fixed heading": make_flight(False)}
results["ground"] = {}
print("root-sum-square horizontal error of a pixel on the ground, in metres")
for name, fl in FLIGHTS.items():
    for t_at in (12.0, 51.0):
        for rname, ray in RAYS.items():
            b = ground_budget(scen[name], fl, t_at, ray)
            results["ground"][f"{name}|{t_at:.0f}|{rname}"] = b
            print(f"{'nose follows line' if name == 'as stated' else 'nose fixed east':18s} t = {t_at:.0f} s  {rname:7s} stated {b['stated']:.3f}  actual {b['actual']:.3f}"
                  f"  (from position {b['from_position']:.3f}, from attitude {b['from_attitude']:.3f})  95 % region covers {b['cover95']:.2f}")
results["eskf"]["fixed heading"] = describe("fixed heading")

# %% [markdown]
# **The unscented transform on the same function.** One axis, one pixel: $X = h\tan(\alpha + \theta)$ with $h = 30$ m, $\alpha = 30°$ and $\theta \sim \mathcal N(0, \sigma^2)$. Implement the transform with $2n + 1$ points and $\kappa = 2$ (so $n + \kappa = 3$) and compare mean and standard deviation with the first-order result and with Monte Carlo.

# %%
def unscented(fun, m, P, kappa):
    """Mean and covariance of fun(x), x ~ N(m, P), from 2n + 1 sigma points. fun maps (points, n) to (points, outputs)."""
    # >>> SOLUTION
    n = len(m)
    L = np.linalg.cholesky((n + kappa) * P)
    X = np.vstack([m, m + L.T, m - L.T])
    w = np.r_[kappa / (n + kappa), np.full(2 * n, 0.5 / (n + kappa))]
    Y = fun(X)
    mean = w @ Y
    return mean, (Y - mean).T @ ((Y - mean) * w[:, None])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

H_FLY, ALPHA = 30.0, 30 * DEG
fun = lambda x: H_FLY * np.tan(ALPHA + x)
rng = np.random.default_rng(514)
z = rng.standard_normal(1_000_000)
results["ut"] = {}
for deg in (0.5, 5.0):
    s = deg * DEG
    X = fun(s * z)
    m_ut, C_ut = unscented(fun, np.zeros(1), np.array([[s**2]]), 2.0)
    row = dict(mean_lin=float(fun(0.0)), sd_lin=float(H_FLY / np.cos(ALPHA) ** 2 * s), mean_ut=float(m_ut[0]), sd_ut=float(C_ut[0, 0] ** 0.5),
               mean_mc=float(X.mean()), sd_mc=float(X.std()))
    results["ut"][str(deg)] = row
    print(f"attitude sd {deg:3.1f} deg   mean: first order {row['mean_lin']:.3f}, unscented {row['mean_ut']:.3f}, MC {row['mean_mc']:.3f} m"
          f"   sd: {row['sd_lin']:.3f}, {row['sd_ut']:.3f}, {row['sd_mc']:.3f} m")

# %% [markdown]
# **Stop and explain.** (i) The GNSS is good to 2 cm. Why is the pixel on the ground known only to a multiple of that? (ii) Two flight plans with the same sensors give different ground errors at the end. What does turning the nose do? (iii) Both cameras of a stereo pair sit on the same rigid mount. What does this pose error do to the fluorescence retrieval, and what would it do if the two cameras were triggered at different times?

# %% [markdown] solution
# **Answer.** (i) The attitude acts with the flying height as lever arm: 30 m × 0.1° = 5 cm, and the heading acts with the distance of the pixel from the nadir point. The position part of the pose is the small part of the budget. (ii) In straight, level flight a tilt error and a constant accelerometer bias produce the same signal: the filter cannot separate $g\,\delta\theta$ from $\delta b_a$. The attitude error stays fixed in the world, the bias turns with the body. After a half turn of the nose the two no longer cancel, the velocity error grows, and GNSS sees it. With a fixed nose the tilt stays at about $u(b_a)/g = 0.05/9.81 = 0.29°$ for the whole flight. The covariance does not depend on the data except through the linearisation points, so flight plans can be compared in this way before flying. (iii) It moves both bands together. By Week 3.9 a common displacement shifts the map of $F$ by $\nabla F\cdot\boldsymbol\delta$ and is not amplified; it matters when the map is compared with something at a known place, such as a plot, a ground fluorometer or another flight. With unequal trigger times the pose changes between the exposures, and that *relative* motion is a misregistration between the bands, with its tolerance of hundredths of a pixel.

# %% [markdown]
# ## A5. Two modes: a particle filter
#
# GNSS has failed. The UAV knows its displacements from odometry, and measures its horizontal range to one beacon at the origin once per second with a noise of 0.5 m. It flies east, passing the beacon at a lateral distance $y$ that it knows only as $\mathcal N(2, 10^2)$ m. A range says nothing about the *side* on which the beacon is passed: after the pass the posterior of $y$ has two modes. After 12 s the UAV turns north, and the ranges begin to tell the sides apart.
#
# Implement the log-weight update, the effective sample size $N_\text{eff} = 1/\sum_i w_i^2$ and systematic resampling when $N_\text{eff} < N/2$. An extended Kalman filter for the same problem is given for comparison.

# %%
SD_RANGE, SD_ODO, M0_XY, S0_XY = 0.5, 0.10, np.array([-30.0, 2.0]), np.array([1.0, 10.0])
U = np.vstack([np.tile([5.0, 0.0], (12, 1)), np.tile([0.0, 5.0], (8, 1))])         # displacements per second

def simulate_ranges(M, rng):
    x = M0_XY + S0_XY * rng.standard_normal((M, 2))
    xs, zs = [], []
    for u in U:
        x = x + u + SD_ODO * rng.standard_normal((M, 2))
        xs.append(x); zs.append(np.linalg.norm(x, axis=1) + SD_RANGE * rng.standard_normal(M))
    return np.array(xs), np.array(zs)

def ess(w):
    # >>> SOLUTION
    return 1 / np.sum(w**2, axis=-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def systematic(w, rng):
    """Indices of systematic resampling for one weight vector."""
    # >>> SOLUTION
    n = len(w)
    return np.minimum(np.searchsorted(np.cumsum(w), (np.arange(n) + rng.random()) / n), n - 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def particle_filter(zs, N, rng, keep):
    """Runs M filters side by side; returns particles, weights and effective sizes at the steps in `keep`."""
    M = zs.shape[1]
    X = M0_XY + S0_XY * rng.standard_normal((M, N, 2))
    logw = np.zeros((M, N))
    rec = {}
    for k, (u, z) in enumerate(zip(U, zs)):
        X = X + u + SD_ODO * rng.standard_normal(X.shape)
        # >>> SOLUTION
        logw = logw - 0.5 * ((z[:, None] - np.linalg.norm(X, axis=-1)) / SD_RANGE) ** 2
        logw = logw - logw.max(1, keepdims=True)
        w = np.exp(logw); w /= w.sum(1, keepdims=True)
        # === STUB
        #| w = ...   # TODO: accumulate the log-likelihood in logw, subtract the maximum, normalise
        # <<< END
        n_eff = ess(w)
        if k in keep:
            rec[k] = dict(X=X.copy(), w=w.copy(), ess=n_eff)
        for m in np.flatnonzero(n_eff < N / 2):
            X[m] = X[m][systematic(w[m], rng)]; logw[m] = 0.0
    return rec

def ekf_range(zs):
    M = zs.shape[1]
    m, P = np.tile(M0_XY, (M, 1)), np.tile(np.diag(S0_XY**2), (M, 1, 1))
    rec = []
    for u, z in zip(U, zs):
        m, P = m + u, P + SD_ODO**2 * np.eye(2)
        r = np.linalg.norm(m, axis=1)
        H = m / r[:, None]
        PH = np.einsum("nij,nj->ni", P, H)
        S = np.einsum("ni,ni->n", H, PH) + SD_RANGE**2
        m = m + PH * ((z - r) / S)[:, None]
        P = P - PH[:, :, None] * PH[:, None, :] / S[:, None, None]
        rec.append((m, P))
    return rec

rng = np.random.default_rng(515)
M_PF, N_PF = 300, 2000
xs, zs = simulate_ranges(M_PF, rng)
T_PASS, T_END = 11, len(U) - 1
pf = particle_filter(zs, N_PF, rng, keep=(0, T_PASS, T_END))
ek = ekf_range(zs)
results["pf"] = dict(ess_first=float(np.median(pf[0]["ess"]) / N_PF))
p_north = (pf[T_PASS]["w"] * (pf[T_PASS]["X"][..., 1] > 0)).sum(1)
north = xs[T_PASS][:, 1] > 0
far = np.abs(xs[T_PASS][:, 1]) > 5
# the ranges cannot tell a path from its mirror image, so the odds of the two sides are the ratio of the prior densities at +|y| and -|y|
p_ref = 1 / (1 + np.exp(-2 * 2.0 * np.abs(xs[T_PASS][:, 1]) / 10**2))
results["pf"].update(n_far=int(far.sum()), p_north=float(p_north[far].mean()), freq_north=float(north[far].mean()), p_ref=float(p_ref[far].mean()))
for name, kt in (("pass", T_PASS), ("end", T_END)):
    m, P = ek[kt]
    e = xs[kt] - m
    q = np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])
    X, w = pf[kt]["X"], pf[kt]["w"]
    order = np.argsort(X[..., 1], axis=1)
    cw = np.take_along_axis(w, order, 1).cumsum(1)
    ys = np.take_along_axis(X[..., 1], order, 1)
    lo = ys[np.arange(M_PF), (cw > 0.025).argmax(1)]; hi = ys[np.arange(M_PF), (cw > 0.975).argmax(1)]
    yt = xs[kt][:, 1]
    sd_ek = np.sqrt(P[:, 1, 1])
    results["pf"][name] = dict(ekf_median_sd=float(np.median(sd_ek)), ekf_cover=float(np.mean(np.abs(e[:, 1]) < 1.96 * sd_ek)),
                               ekf_wrong_side=float(np.mean((np.sign(m[:, 1]) != np.sign(yt))[far] if name == "pass" else np.abs(e[:, 1])[far] > 3)),
                               pf_cover=float(np.mean((yt >= lo) & (yt <= hi))), pf_width=float(np.median(hi - lo)), ekf_nees_mean=float(q.mean()), ekf_nees_median=float(np.median(q)))
    r_ = results["pf"][name]
    print(f"{name:5s} EKF: median sd of y {r_['ekf_median_sd']:.2f} m, 95 % interval covers {r_['ekf_cover']:.2f}, NEES median {r_['ekf_nees_median']:.2f}, mean {r_['ekf_nees_mean']:.0f};"
          f"  PF: covers {r_['pf_cover']:.2f}, median width {r_['pf_width']:.1f} m")
print(f"runs that pass at more than 5 m: {int(far.sum())}; on the north side {north[far].mean():.2f}; PF probability of north, mean {p_north[far].mean():.2f} (from the prior odds {p_ref[far].mean():.2f})")
print(f"EKF on the wrong side after the pass: {results['pf']['pass']['ekf_wrong_side']:.2f} of these runs; more than 3 m off at the end: {results['pf']['end']['ekf_wrong_side']:.2f}")
print(f"median effective share of the particles at the first range: {results['pf']['ess_first']:.2f}")

results["pf"]["by_N"] = {}
for N in (50, 200, 2000, 20_000):
    r_ = pf[T_PASS] if N == N_PF else particle_filter(zs, N, rng, keep=(T_PASS,))[T_PASS]
    side = r_["X"][..., 1] > 0
    p_N, share = (r_["w"] * side).sum(1), side.mean(1)
    row = dict(lost=float(np.mean(((share == 0) | (share == 1))[far])), scatter=float(np.sqrt(np.mean((p_N - p_ref)[far] ** 2))))
    results["pf"]["by_N"][str(N)] = row
    print(f"{N:6d} particles: one side empty after the pass in {row['lost']:.2f} of these runs; rms error of the probability of north {row['scatter']:.3f}")

i = int(np.flatnonzero(far & ~north)[0])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, kt, ttl in ((ax[0], T_PASS, "after the pass (12 s)"), (ax[1], T_END, "after the turn (20 s)")):
    a.scatter(pf[kt]["X"][i, :, 0], pf[kt]["X"][i, :, 1], s=3, alpha=0.3, label="particles")
    a.plot(*xs[kt][i], "r*", ms=12, label="truth"); a.plot(*ek[kt][0][i], "kx", ms=9, label="EKF mean")
    a.set(title=ttl, xlabel="x [m]"); a.legend()
ax[0].set_ylabel("y [m]"); plt.show()

# %% [markdown]
# **Stop and explain.** (i) The EKF states a standard deviation well under a metre after the pass. Where did the other mode go? (ii) With 50 particles one of the modes is often lost although nothing in the data speaks against it. What removed it? (iii) What should be reported as "the position" at 12 s?

# %% [markdown] solution
# **Answer.** (i) The filter linearises the range at its mean, which starts at $y = 2$. There the range increases with $y$, so a range longer than expected is read as "further north". The tangent does not know that it would also increase towards the south. Every later linearisation is made on the chosen side and confirms it. The covariance measures the width of the one mode that is left. (ii) Resampling. It is unbiased on average, but the weight of each mode performs a random walk from one resampling to the next, and zero is absorbing: a mode without particles cannot come back. With more particles the walk has smaller steps. (iii) Not a mean and a standard deviation: the mean lies between the modes, where the UAV certainly is not. Report the two positions with their probabilities, or a region made of two parts. If a decision needs one number, the loss function decides which (Week 1.12).

# %% [markdown]
# ## For your notes on your own flights (write in `attempt.md`)
#
# - Which of the numbers of `SD_INIT`, `NOISE` and `SD_GNSS` can you look up or measure for your platform, and which did you never think about?
# - Does the pose file of your flights contain a covariance? If so, has anyone checked it against ground control?
# - How are the two cameras triggered, and what is the motion between the two exposures at your flying speed?

# %% [markdown]
# ## Save the results

# %%
save_results(results)
