# %% [markdown]
# # Lab 1.1 — An uncertainty budget three ways
#
# **Practice, 4.5 h.** Part A (synthetic, known truth): by hand, by Monte Carlo, by library. Part B: the first budget on your own calibration data.
#
# Rules of the lab:
# 1. Commit `predictions.md` before you start.
# 2. Write every function marked `TODO` yourself. `uqcourse` is used here only to *check* you and to load data.
# 3. The last cell writes `results.json`. Run `make check WEEK=1.1` to have it marked.

# %%
import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.metrics import clopper_pearson
from uqcourse.propagate import numerical_jacobian
from uqcourse.simulator import Scene

rng = np.random.default_rng(11)
np.set_printoptions(precision=5, suppress=True)

scene = Scene()
x_true = scene.inputs()                    # (L_in, L_out, E_in, E_out)
NAMES = ["L_in", "L_out", "E_in", "E_out"]
results = {}
print(dict(zip(NAMES, x_true.round(4))), " true F =", scene.F)

# %% [markdown]
# ## A1. The measurement function
#
# $$F = \frac{E_\text{out} L_\text{in} - E_\text{in} L_\text{out}}{E_\text{out} - E_\text{in}}$$
#
# Write it so that it works on scalars and on NumPy arrays alike (you will call it on a million samples).

# %%
def fld(L_in, L_out, E_in, E_out):
    # >>> SOLUTION
    return (E_out * L_in - E_in * L_out) / (E_out - E_in)
    # === STUB
    #| raise NotImplementedError("TODO: the FLD retrieval")
    # <<< END

F0 = fld(*x_true)
assert abs(F0 - scene.F) < 1e-9, "the retrieval must return the true F for the true inputs"
results["F"] = F0
print("F =", F0)

# %% [markdown]
# ## A2. Sensitivity coefficients
#
# Implement the four partial derivatives **from your own derivation** (problem P4a), in the order of `NAMES`. The cell then checks them against finite differences.

# %%
def sensitivities(L_in, L_out, E_in, E_out):
    """Return the array (dF/dL_in, dF/dL_out, dF/dE_in, dF/dE_out). Must broadcast over arrays."""
    # >>> SOLUTION
    D = E_out - E_in
    return np.array([
        E_out / D + 0 * L_in,
        -E_in / D + 0 * L_in,
        E_out * (L_in - L_out) / D**2,
        E_in * (L_out - L_in) / D**2,
    ])
    # === STUB
    #| raise NotImplementedError("TODO: the four partial derivatives")
    # <<< END

c = sensitivities(*x_true)
c_fd = numerical_jacobian(fld, x_true)
print("analytic          ", c)
print("finite differences", c_fd)
assert np.allclose(c, c_fd, rtol=1e-5), "analytic and numerical derivatives disagree"
results["c"] = c

# %% [markdown]
# **Check the structure.** Compute $\sum_i c_i x_i$ over the two radiances and over the two irradiances. Compare with problem P4(b).

# %%
# >>> SOLUTION
euler_L = float(c[:2] @ x_true[:2])
euler_E = float(c[2:] @ x_true[2:])
# === STUB
#| euler_L = ...   # TODO: c_Lin * L_in + c_Lout * L_out
#| euler_E = ...   # TODO: c_Ein * E_in + c_Eout * E_out
# <<< END
print(f"sum over radiances   = {euler_L:.6f}   (F = {F0:.6f})")
print(f"sum over irradiances = {euler_E:.2e}")
print("individual terms c_i x_i:", (c * x_true).round(2))
results["euler_L"], results["euler_E"] = euler_L, euler_E

# %% [markdown]
# ## A3. The law of propagation, with correlation
#
# Every input has a relative standard uncertainty of 0.5 %. The correlation matrix has $\rho_L$ between the two radiances and $\rho_E$ between the two irradiances.
#
# Implement $u_c = \sqrt{\mathbf{c}^\top \Sigma\, \mathbf{c}}$ with $\Sigma_{ij} = u_i u_j R_{ij}$.

# %%
def correlation(rho_L, rho_E):
    R = np.eye(4)
    R[0, 1] = R[1, 0] = rho_L
    R[2, 3] = R[3, 2] = rho_E
    return R

def lpu(c, u, R):
    """Combined standard uncertainty from sensitivities c, standard uncertainties u, correlation R."""
    # >>> SOLUTION
    c, u = np.asarray(c, float), np.asarray(u, float)
    return float(np.sqrt(c @ (np.outer(u, u) * R) @ c))
    # === STUB
    #| raise NotImplementedError("TODO: sqrt(c^T Sigma c)")
    # <<< END

u = 0.005 * x_true
SCENARIOS = {"S1 independent": (0.0, 0.0), "S2 fully correlated": (1.0, 1.0), "S3 correlation 0.95": (0.95, 0.95)}

print(f"{'input':7s} {'c_i':>10s} {'u_i':>9s} {'|c_i| u_i':>10s}")
for name, ci, ui in zip(NAMES, c, u):
    print(f"{name:7s} {ci:10.5f} {ui:9.4f} {abs(ci) * ui:10.4f}")

results["u_F_lpu"] = {}
print()
for name, rho in SCENARIOS.items():
    u_F = lpu(c, u, correlation(*rho))
    results["u_F_lpu"][name] = u_F
    print(f"{name:22s} u(F) = {u_F:7.4f}   = {100 * u_F / F0:5.1f} % of F")

# %% [markdown]
# **Stop and explain** (two sentences each, in `attempt.md` or here):
# - The budget table is identical in all three scenarios. What, then, is the budget table *not* telling you?
# - Why is S2 exactly 0.5 % of $F$?

# %% [markdown] solution
# **Answers.** The budget table lists $|c_i| u_i$, which is complete only for independent inputs; the correlation matrix is a second, equally necessary part of the budget. In S2 the radiances share one relative error $\varepsilon$, so $F \to (1+\varepsilon)F$ by homogeneity of degree one, and the irradiances share one relative error, which cancels by homogeneity of degree zero.

# %% [markdown]
# ## A4. Monte Carlo propagation (GUM Supplement 1)
#
# Draw the inputs from a multivariate normal with the covariance of each scenario, push them through `fld`, and summarise.
#
# Two things to get right:
# - In S2 the covariance matrix is singular. A Cholesky factorisation fails; an eigendecomposition does not.
# - The 95 % interval to report is the **shortest** interval containing 95 % of the draws (for a symmetric distribution it coincides with the central one).

# %%
def monte_carlo(f, x, u, R, n, rng):
    """Return n samples of f(X) for X ~ N(x, Sigma), Sigma_ij = u_i u_j R_ij."""
    # >>> SOLUTION
    cov = np.outer(u, u) * R
    w, V = np.linalg.eigh(cov)
    A = V * np.sqrt(np.clip(w, 0.0, None))      # cov = A A^T, valid for singular cov too
    X = np.asarray(x) + rng.standard_normal((n, len(x))) @ A.T
    return f(*X.T)
    # === STUB
    #| raise NotImplementedError("TODO: sample correlated inputs and evaluate f")
    # <<< END

def shortest_interval(samples, p=0.95):
    """Shortest interval containing a fraction p of the samples."""
    # >>> SOLUTION
    s = np.sort(samples)
    k = int(np.ceil(p * len(s)))
    widths = s[k:] - s[: len(s) - k]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k])
    # === STUB
    #| raise NotImplementedError("TODO: sort, slide a window of ceil(p n) samples, take the narrowest")
    # <<< END

N = 1_000_000
results["u_F_mc"], results["mean_mc"], results["interval_mc"] = {}, {}, {}
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, (name, rho) in zip(axes, SCENARIOS.items()):
    samples = monte_carlo(fld, x_true, u, correlation(*rho), N, rng)
    lo, hi = shortest_interval(samples)
    results["u_F_mc"][name] = samples.std()
    results["mean_mc"][name] = samples.mean()
    results["interval_mc"][name] = [lo, hi]
    print(f"{name:22s} MC: mean {samples.mean():7.4f}  std {samples.std():7.4f}  95 % [{lo:7.4f}, {hi:7.4f}]"
          f"   LPU std {results['u_F_lpu'][name]:7.4f}")
    ax.hist(samples, bins=120, density=True)
    ax.axvline(scene.F, color="k", lw=1)
    ax.set_title(name); ax.set_xlabel("F")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Where first order fails
#
# Now let the irradiances be poorly known: 8 % each, independent, with the radiances exact. Compare the first-order law with Monte Carlo, and compute the second-order bias $\tfrac12 \operatorname{tr}(H\Sigma)$ from your own second derivatives:
#
# $$\frac{\partial^2 F}{\partial E_\text{in}^2} = \frac{2 E_\text{out} (L_\text{in} - L_\text{out})}{D^3}, \qquad \frac{\partial^2 F}{\partial E_\text{out}^2} = \frac{2 E_\text{in} (L_\text{in} - L_\text{out})}{D^3}.$$
#
# (Derive these before using them. The mixed derivative is not needed here because the two irradiances are independent.)

# %%
u_nl = np.array([0.0, 0.0, 0.08 * x_true[2], 0.08 * x_true[3]])
R_nl = correlation(0.0, 0.0)
u_F_nl = lpu(c, u_nl, R_nl)
samples_nl = monte_carlo(fld, x_true, u_nl, R_nl, N, rng)

# >>> SOLUTION
L_in, L_out, E_in, E_out = x_true
D = E_out - E_in
H_in = 2 * E_out * (L_in - L_out) / D**3
H_out = 2 * E_in * (L_in - L_out) / D**3
bias2 = 0.5 * (H_in * u_nl[2] ** 2 + H_out * u_nl[3] ** 2)
# === STUB
#| bias2 = ...   # TODO: 0.5 * (H_in * u_Ein**2 + H_out * u_Eout**2)
# <<< END

lo, hi = shortest_interval(samples_nl)
print(f"first-order u(F)          = {u_F_nl:8.3f}")
print(f"Monte Carlo std           = {samples_nl.std():8.3f}")
print(f"Monte Carlo mean - F      = {samples_nl.mean() - scene.F:8.3f}")
print(f"second-order bias formula = {bias2:8.3f}")
print(f"shortest 95 % interval    = [{lo:.2f}, {hi:.2f}]  (first order would say [{F0 - 1.96 * u_F_nl:.2f}, {F0 + 1.96 * u_F_nl:.2f}])")
results["nonlinear"] = dict(u_lpu=u_F_nl, std_mc=samples_nl.std(), mean_shift_mc=samples_nl.mean() - scene.F,
                            bias_second_order=bias2, interval_mc=[lo, hi])
plt.figure(figsize=(5, 3))
plt.hist(samples_nl, bins=200, density=True, range=(-60, 40)); plt.axvline(scene.F, color="k", lw=1)
plt.xlabel("F"); plt.title("irradiances known to 8 %"); plt.show()

# %% [markdown] solution
# **Reading the result.** The distribution is skewed to the left, and its mean is shifted by about minus the size of the signal: with irradiances known to 8 %, the first-order estimate is biased by roughly 100 % of $F$, and the symmetric interval is wrong on both sides. The second-order formula captures most of the shift; the remainder comes from higher-order terms, which matter because the relative spread of the denominator $D$ is 14 %.

# %% [markdown]
# ## A5. The same with a library
#
# `punpy` implements both methods. Inputs are arrays, so wrap each scalar in a one-element array. `corr_between` is the correlation matrix between the four input quantities.

# %%
import punpy

xs = [np.array([v]) for v in x_true]
us = [np.array([v]) for v in u]
R3 = correlation(0.95, 0.95)

# >>> SOLUTION
u_punpy_lpu = float(punpy.LPUPropagation().propagate_standard(fld, xs, us, ["rand"] * 4, corr_between=R3)[0])
u_punpy_mc = float(punpy.MCPropagation(200_000).propagate_standard(fld, xs, us, ["rand"] * 4, corr_between=R3)[0])
# === STUB
#| u_punpy_lpu = ...   # TODO: punpy.LPUPropagation().propagate_standard(fld, xs, us, ["rand"] * 4, corr_between=R3)
#| u_punpy_mc = ...    # TODO: punpy.MCPropagation(200_000).propagate_standard(...)
# <<< END
print(f"punpy LPU {u_punpy_lpu:.4f}   punpy MC {u_punpy_mc:.4f}   yours {results['u_F_lpu']['S3 correlation 0.95']:.4f}")
results["u_F_punpy"] = dict(lpu=u_punpy_lpu, mc=u_punpy_mc)

# %% [markdown]
# ## A6. Testing an uncertainty statement
#
# An uncertainty is a claim about how often an interval contains the truth, and with a simulator the claim can be tested.
#
# Simulate `n_rep` measurements whose errors follow the correlation matrix `R_true`. For each, an analyst computes $\hat F$ and $u(\hat F)$ **from the measured values** using the correlation matrix `R_assumed`, and reports $\hat F \pm 1.96\,u$. Count how often the interval contains the true $F$.
#
# Write it vectorised: `sensitivities(*X.T)` returns an array of shape `(4, n_rep)`.

# %%
def coverage_experiment(R_true, R_assumed, n_rep, rng):
    """Return (number of intervals containing the truth, n_rep)."""
    # >>> SOLUTION
    cov = np.outer(u, u) * R_true
    w, V = np.linalg.eigh(cov)
    X = x_true + rng.standard_normal((n_rep, 4)) @ (V * np.sqrt(np.clip(w, 0, None))).T
    F_hat = fld(*X.T)
    contrib = sensitivities(*X.T) * (0.005 * X.T)          # c_i u_i, shape (4, n_rep)
    u_hat = np.sqrt(np.einsum("in,ij,jn->n", contrib, R_assumed, contrib))
    return int(np.sum(np.abs(F_hat - scene.F) <= 1.96 * u_hat)), n_rep
    # === STUB
    #| raise NotImplementedError("TODO: simulate, compute F_hat and u_hat per repetition, count hits")
    # <<< END

R_true = correlation(0.95, 0.95)
results["coverage"] = {}
for name, rho in SCENARIOS.items():
    k, n = coverage_experiment(R_true, correlation(*rho), 4000, rng)
    lo, hi = clopper_pearson(k, n)
    results["coverage"][name] = [k, n]
    print(f"analyst assumes {name:22s} coverage {k / n:.3f}   exact 95 % interval [{lo:.3f}, {hi:.3f}]")

# %% [markdown]
# **Stop and explain.** The truth is S3. One wrong assumption gives intervals that always cover, the other gives intervals that almost never do. Which of the two would you rather publish, and what would each cost a user who wants to detect a 20 % change in fluorescence?

# %% [markdown] solution
# **Answer.** Assuming independence inflates $u$ by a factor of about 4.5, so every interval covers, but a 20 % change (0.3) is far below the stated uncertainty of 1.03 and would be declared undetectable although the instrument can resolve it ($u = 0.23$). Assuming full correlation understates $u$ by a factor of about 30, so noise is reported as signal. The first wastes the instrument; the second produces false findings. Neither is "safe": the only defensible statement is the one that matches the error structure.

# %% [markdown]
# ## Part B — Your own calibration data
#
# **Own data, about 1 h.** The loader reads `.tif` frames and the spectrometer spectrum through the manifest (`uqcourse/data/README.md`). Without `UQCOURSE_DATA` it uses the synthetic stand-in.
#
# For one calibration level and both cameras:
# 1. **Type A.** From the repeated frames, the standard uncertainty of the mean dark-corrected signal in a region of interest.
# 2. **Type B.** The relative standard uncertainty of the spectrometer radiance, from the manifest.
# 3. The radiometric coefficient $c = L_\text{ref} / (\overline{\mathrm{DN}} - \mathrm{dark})$ and its relative combined uncertainty.
# 4. The correlation between $c_\text{in}$ and $c_\text{out}$, **assuming** the spectrometer error is one relative factor common to both bands (problem P5d). Week 1.6 tests that assumption.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
levels = data.load_calibration()
level_name = levels[-1].level                       # pick one level; change it to look at others
by_cam = {lv.camera: lv for lv in levels if lv.level == level_name}
print("level:", level_name, {cam: lv.frames.shape for cam, lv in by_cam.items()})

def coefficient_budget(lv):
    """Return (c, relative Type A uncertainty, relative Type B uncertainty) for one CalibrationLevel.

    lv.roi_means() gives the mean DN of each frame in the region of interest,
    lv.dark_level() the dark level, lv.radiance_ref the band radiance from the spectrometer,
    lv.u_rel_radiance_ref its relative standard uncertainty.
    """
    # >>> SOLUTION
    means = lv.roi_means()
    net = means.mean() - lv.dark_level()
    u_A = means.std(ddof=1) / np.sqrt(len(means))
    return lv.radiance_ref / net, u_A / net, lv.u_rel_radiance_ref
    # === STUB
    #| raise NotImplementedError("TODO: coefficient, Type A and Type B relative uncertainties")
    # <<< END

own = {}
for cam, lv in by_cam.items():
    coef, uA, uB = coefficient_budget(lv)
    own[cam] = dict(c=coef, u_rel_A=uA, u_rel_B=uB, u_rel_c=float(np.hypot(uA, uB)))
    print(f"{cam:4s} c = {coef:.5e}   Type A {100 * uA:.4f} %   Type B {100 * uB:.2f} %   combined {100 * np.hypot(uA, uB):.3f} %")

# >>> SOLUTION
uB = own["in"]["u_rel_B"]
r_c = uB**2 / (own["in"]["u_rel_c"] * own["out"]["u_rel_c"])
# === STUB
#| r_c = ...   # TODO: correlation between c_in and c_out from the common Type B term
# <<< END
print(f"correlation between the two coefficients: {r_c:.5f}")

# %% [markdown]
# **What this does to the retrieval.** Take the relative uncertainty of each coefficient as the relative uncertainty of the corresponding radiance, with the correlation you just found, and the irradiances as in S3. Compute $u(F)$ for the scene, then again pretending the two coefficients are independent.

# %%
u_own = np.array([own["in"]["u_rel_c"] * x_true[0], own["out"]["u_rel_c"] * x_true[1], u[2], u[3]])
# >>> SOLUTION
u_F_own = lpu(c, u_own, correlation(r_c, 0.95))
u_F_own_indep = lpu(c, u_own, correlation(0.0, 0.95))
# === STUB
#| u_F_own = ...         # TODO: with correlation r_c between the radiances
#| u_F_own_indep = ...   # TODO: with the radiances treated as independent
# <<< END
print(f"u(F) with the shared calibration error recognised: {u_F_own:.3f}  ({100 * u_F_own / F0:.0f} % of F)")
print(f"u(F) treating the two calibrations as independent: {u_F_own_indep:.3f}  ({100 * u_F_own_indep / F0:.0f} % of F)")
results["own"] = dict(standin=data.using_standin(), level=level_name, r_c=r_c, u_F=u_F_own, u_F_indep=u_F_own_indep,
                      u_rel_c_in=own["in"]["u_rel_c"], u_rel_c_out=own["out"]["u_rel_c"])

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`):
# - Which terms of the spectrometer's error would *not* be common to the two bands? (Think of its wavelength calibration, its spectral resolution relative to your filters, stray light.)
# - Did the spectrometer and the camera see the same area at the same time? If not, what term does that add, and is it common to both cameras?
# - Is the Type A term computed from a region of interest, or per pixel? What changes?

# %% [markdown] solution
# **Pointers.** Band-dependent spectrometer errors (wavelength shift across a steep part of the spectrum, resolution mismatch with a 1 nm filter, stray light that differs inside and outside an absorption feature) are not common and are amplified by about 70 in $F$. Footprint and timing mismatch is common to both cameras if they image the same area at the same time as each other, even if not the same as the spectrometer's; it then behaves like the shared factor. A region-of-interest mean hides per-pixel noise and response non-uniformity; per pixel, the Type A term is larger by about the square root of the number of pixels, and non-uniformity becomes its own (structured) term, which is Week 1.5.

# %% [markdown]
# ## Save the results
#
# Then run `make check WEEK=1.1`, fill in the third column of `predictions.md`, and log your hours.

# %%
save_results(results)
