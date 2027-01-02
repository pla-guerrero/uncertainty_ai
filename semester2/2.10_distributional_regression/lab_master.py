# %% [markdown]
# # Lab 2.10 — Distributional regression on a field, and what a test split measures
#
# **Practice, 5.5 h.** Part A (from scratch): the pinball loss; a synthetic field with known truth; linear quantile regression as a linear programme and by majorisation; the heteroscedastic Gaussian likelihood and what its variance absorbs. Part B (libraries): a quantile regression forest on scikit-learn, natural-gradient boosting on scikit-learn trees, a Gaussian network and a mixture density network in torch; all five methods on a random and on a spatially blocked split; block size; the area of applicability.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.10` marks it.
#
# **Everything here is synthetic.** The field, its fluorescence and the camera are a teaching model built on `uqcourse.simulator`; no number below was verified on real data.
#
# **NGBoost is not used.** The `ngboost` package is not installed in the course environment. Part B2 implements natural-gradient boosting of a Gaussian in about fifteen lines on scikit-learn trees (fixed learning rate, no line search, no subsampling). It is called **NG boosting** below. Its numbers say how that minimal version behaves on this field; they are not a benchmark of the package.
#
# Scores: coverage, interval score and CRPS as in Week 1.11 (`uqcourse.metrics`); the exact binomial interval for a coverage comes from `uqcourse.evaluation` (Week 2.8).

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # the machine is shared: one thread

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.ndimage import gaussian_filter
from scipy.optimize import linprog, minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
import torch

from uqcourse import spectra
from uqcourse.evaluation import coverage as coverage_exact
from uqcourse.labs import save_results
from uqcourse.metrics import crps_gaussian, empirical_coverage, interval_score
from uqcourse.simulator import Camera, Scene, fld

torch.set_num_threads(1)
rng = np.random.default_rng(210)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. The pinball loss and the quantile
#
# $\rho_\tau(u) = u\,(\tau - \mathbb 1\{u < 0\})$: an underestimate $u = y - q > 0$ costs $\tau$ per unit, an overestimate costs $1 - \tau$ per unit. The notes derive (Result 1) that $q \mapsto \mathbb E\,\rho_\tau(Y - q)$ is convex with slope $G(q) - \tau$, so its minimisers are the $\tau$ quantiles.
#
# 1. Implement `pinball`.
# 2. Five retrievals $0.8, 1.1, 1.3, 1.6, 2.7$: evaluate the mean pinball loss on a fine grid of $q$ for $\tau = 0.7$ and for $\tau = 0.8$. Find the minimiser, or the set of minimisers.
# 3. A skewed sample of 2001 values: find the minimiser among the sample values for $\tau = 0.1, 0.5, 0.9$ and compare with the order statistic of rank $\lceil n\tau\rceil$.
# 4. The CRPS as an integral of pinball losses, $\mathrm{CRPS}(G, y) = 2\int_0^1\rho_\tau\big(y - G^{-1}(\tau)\big)\,d\tau$: check it for the forecast $\mathcal N(1, 2^2)$ and the outcome 2.5 of Week 1.11 (CRPS 0.896), with 2000 levels and with the ten levels $0.05, 0.15, \dots, 0.95$ used in the rest of the lab.

# %%
def pinball(y, q, tau):
    """Pinball loss rho_tau(y - q), elementwise; the arguments broadcast."""
    # >>> SOLUTION
    u = np.asarray(y, float) - np.asarray(q, float)
    return np.where(u >= 0, tau * u, (tau - 1) * u)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

y5 = np.array([0.8, 1.1, 1.3, 1.6, 2.7])
grid = np.round(np.arange(0.5, 3.0005, 0.001), 3)
results["a1"] = {}
for tau in (0.7, 0.8):
    risk = pinball(y5[None, :], grid[:, None], tau).mean(axis=1)
    argmin = grid[risk <= risk.min() + 1e-12]
    results["a1"][f"five_{tau}"] = dict(min_risk=float(risk.min()), lo=float(argmin.min()), hi=float(argmin.max()))
    print(f"tau = {tau}: minimal mean loss {risk.min():.3f}, attained for q in [{argmin.min():.3f}, {argmin.max():.3f}]")

skewed = np.sort(rng.lognormal(0.0, 0.6, 2001))
results["a1"]["skewed"] = {}
for tau in (0.1, 0.5, 0.9):
    # >>> SOLUTION
    risk = pinball(skewed[None, :], skewed[:, None], tau).mean(axis=1)      # the loss is piecewise linear: a minimum sits on a sample value
    q_hat = float(skewed[np.argmin(risk)])
    # === STUB
    #| q_hat = ...   # TODO: the sample value that minimises the mean pinball loss
    # <<< END
    q_order = float(skewed[int(np.ceil(2001 * tau)) - 1])
    results["a1"]["skewed"][str(tau)] = dict(minimiser=q_hat, order_statistic=q_order, mean=float(skewed.mean()))
    print(f"tau = {tau}: minimiser {q_hat:.4f}, order statistic of rank ceil(n tau) {q_order:.4f}")
print(f"mean of the sample {skewed.mean():.4f}, median {np.median(skewed):.4f}")

LEVELS = (np.arange(10) + 0.5) / 10          # 0.05, 0.15, ..., 0.95: the first and the last bound the central 90 % interval
ALPHA = 0.10
Z_LEVELS = stats.norm.ppf(LEVELS)

def crps_from_quantiles(y, Q, levels):
    """Midpoint-rule CRPS, 2 * mean over the levels of the pinball loss; Q has one column per level."""
    # >>> SOLUTION
    return 2 * pinball(np.asarray(y, float)[..., None], Q, levels).mean(axis=-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

fine = (np.arange(2000) + 0.5) / 2000
exact = float(crps_gaussian(1.0, 2.0, 2.5))
crps_fine = float(crps_from_quantiles(2.5, stats.norm.ppf(fine, 1.0, 2.0), fine))
crps_ten = float(crps_from_quantiles(2.5, stats.norm.ppf(LEVELS, 1.0, 2.0), LEVELS))
z = rng.standard_normal(20_000)
ratio_ten = float(crps_from_quantiles(z, Z_LEVELS[None, :], LEVELS).mean() / crps_gaussian(0.0, 1.0, z).mean())
results["a1"].update(crps_exact=exact, crps_fine=crps_fine, crps_ten=crps_ten, ratio_ten=ratio_ten)
print(f"CRPS of N(1, 4) at 2.5: closed form {exact:.4f}, 2000 levels {crps_fine:.4f}, ten levels {crps_ten:.4f}")
print(f"ten levels against the closed form, averaged over outcomes from the forecast itself: ratio {ratio_ten:.4f}")

# %% [markdown]
# **Stop and explain.** For $\tau = 0.8$ the five-point loss has a flat minimum, for $\tau = 0.7$ a sharp one. Why? And what does the ratio in the last line tell you about comparing a ten-level CRPS between methods?

# %% [markdown] solution
# **Answer.** The slope of the mean loss at $q$ is $G_n(q) - \tau$, with $G_n$ the empirical distribution function, which takes the values $0, 0.2, \dots, 1$. For $\tau = 0.8$ the slope is exactly zero on the whole stretch between the fourth and the fifth value, where $G_n = 0.8$: every point of $[1.6, 2.7]$ is a 0.8 quantile of the sample. For $\tau = 0.7$ the slope jumps from $-0.1$ to $+0.1$ at 1.6 and never vanishes: the minimiser is the point of the jump. In general the minimiser is the order statistic of rank $\lceil n\tau\rceil$, and it is unique unless $n\tau$ is an integer. The loss never asked for a density or for symmetry: the skewed sample is handled like any other, and its 0.5 minimiser is the median, below the mean.
#
# Ten levels over-estimate the CRPS of a calibrated Gaussian by about 0.7 %. Averaged over outcomes drawn from the forecast, the integrand is $\sigma\,\phi(\Phi^{-1}(\tau))$ (notes, section 3), which is concave in $\tau$, and the midpoint rule over-estimates the integral of a concave function. The same rule is applied to every method, so differences of several per cent between methods are meaningful, and differences below one per cent are not. What ten levels cannot see is the shape of a predictive distribution beyond its 5 % and 95 % quantiles.

# %% [markdown]
# ## A2. A field with known truth
#
# A field of $64 \times 64$ ground cells, flown in four strips of 16 cells. Per cell (all **assumed, for teaching**):
#
# - reflectance $r$, sunlit fraction $s$ and a fluorescence yield, three smooth random fields. The yield has the longest correlation length and is **not observed**;
# - fluorescence $F = 1.5 \times \text{yield} \times \big(s(1 - q) + q\big)$, with diffuse share $q = 0.15$: emission follows the light received;
# - shade as in Week 1.8: the cell's band depth is $d_\text{eff}(s)$ with $\Delta = d_\text{dif} - d_\text{dir} = 0.035$;
# - the filter shift with the field angle $\theta$ (Week 1.7), $|\theta| \le 1°$, a sawtooth across each strip; the depth falls by about 1 % at the edge;
# - one **sparse patch** of 137 cells with lower reflectance, less shade and a third of the yield;
# - the camera of Week 1.5 (`uqcourse.simulator.Camera`: gain 0.5 DN/e⁻, read noise 4 DN), one pixel per cell, averaged over `n_frames` = 1 to 4 frames. Fixed-pattern terms are taken as corrected.
#
# The table a learner sees has the two measured radiances and three auxiliary variables: an estimate of the sunlit fraction (standard uncertainty 0.05), the field angle and the number of frames. The target is the true $F$, which only a simulator provides; a real training set has a reference measurement with its own error (Week 2.14).
#
# The simulator below is given. Read it, then write the two functions that follow it.

# %%
N_SIDE, STRIP = 64, 16
Q_DIFF, DELTA, THETA_MAX = 0.15, 0.035, 1.0
SCENE, CAM = Scene(), Camera()
D_REF = SCENE.depth                                  # depth seen by a sunlit horizontal reference on the optical axis
D_DIR = D_REF - Q_DIFF * DELTA
D_DIF = D_DIR + DELTA
T_IN, T_OUT = 3.0e-3, 1.2e-3                         # exposure times of the two cameras, s

def smooth_field(rng, ell):
    """Standardised Gaussian random field with correlation length of about `ell` cells."""
    pad = int(4 * ell)
    f = gaussian_filter(rng.standard_normal((N_SIDE + 2 * pad,) * 2), ell)[pad:-pad, pad:-pad]
    return (f - f.mean()) / f.std()

def depth_ratio(theta_deg):
    """Band depth at field angle theta relative to the axis, from the synthetic O2-A band of uqcourse.spectra."""
    wl = spectra.grid()
    E = spectra.irradiance(wl, 30.0)
    nodes = np.linspace(0.0, THETA_MAX, 9)
    d = np.array([spectra.band_depth(wl, E, spectra.shifted_centre(spectra.IN_CENTRE, t), spectra.shifted_centre(spectra.OUT_CENTRE, t))
                  for t in nodes])
    return np.interp(np.abs(theta_deg), nodes, d / d[0])

def make_field(seed=210):
    g = np.random.default_rng(seed)
    ii, jj = np.mgrid[0:N_SIDE, 0:N_SIDE]
    g_r, g_s, g_y = smooth_field(g, 5.0), smooth_field(g, 4.0), smooth_field(g, 8.0)
    r = 0.40 * (1 + 0.10 * g_r)
    s = np.clip(0.70 + 0.20 * g_s, 0.10, 1.0)
    yield_ = np.exp(0.25 * g_y + 0.08 * g_r)
    patch = np.hypot(ii - 40, jj - 24) < 6.5
    r, s, yield_ = np.where(patch, 0.65 * r, r), np.where(patch, np.clip(s + 0.3, 0, 1), s), np.where(patch, 0.35 * yield_, yield_)
    theta = THETA_MAX * (2 * ((jj % STRIP) + 0.5) / STRIP - 1)
    light = s * (1 - Q_DIFF) + Q_DIFF                               # irradiance relative to a sunlit horizontal surface
    F = SCENE.F * yield_ * light
    d_eff = depth_ratio(theta) * (s * (1 - Q_DIFF) * D_DIR + Q_DIFF * D_DIF) / light
    c = r * SCENE.E_out / np.pi * light                             # reflected continuum radiance
    L_in, L_out = c * d_eff + F, c + F
    n_frames = 1 + g.binomial(3, 0.5, size=F.shape)

    def measure(L, t_exp):
        dn = CAM.expose(np.repeat(L.ravel()[:, None], 4, axis=1), t_exp, g)
        used = np.arange(4)[None, :] < n_frames.ravel()[:, None]
        return ((dn * used).sum(axis=1) / n_frames.ravel() - CAM.dark) / (CAM.response * t_exp)

    table = pd.DataFrame(dict(i=ii.ravel(), j=jj.ravel(), L_in=measure(L_in, T_IN), L_out=measure(L_out, T_OUT),
                              sunlit=np.clip(s + 0.05 * g.standard_normal(s.shape), 0, 1).ravel(), theta=theta.ravel(),
                              n_frames=n_frames.ravel().astype(float), F=F.ravel()))
    hidden = dict(d_eff=d_eff.ravel(), patch=patch.ravel(), s=s.ravel(), r=r.ravel(), yield_=yield_.ravel())
    return table, hidden

tab, hidden = make_field()
y = tab["F"].to_numpy()
print(tab.head(3).round(3).to_string())

# %% [markdown]
# **Two physical quantities per cell.**
#
# - `fld_reference_depth`: the FLD retrieval $F_0$ with the reference's depth `D_REF` for every cell (use `fld` with $E_\text{in} = d\,E_\text{out}$). It ignores shade and the filter shift.
# - `fld_noise_sd`: the standard uncertainty of $F_0$ from camera noise alone. Per frame, the photon-transfer relation gives $\mathbb V[\mathrm{DN}] = K\,S + \sigma_r^2$ with $S = R\,L\,t$ the signal above dark ($R$ = `CAM.response`, $K$ = `CAM.gain`); divide by $(R\,t)^2$ for radiance units and by the number of frames; then propagate through $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$.
#
# Then compare three things with the truth: $F_0$; $F_0 \pm 1.645\,u$; and the **physical reference**, the FLD retrieval with each cell's true depth $d_\text{eff}$ (known only here) $\pm\,1.645\,u$.

# %%
def fld_reference_depth(L_in, L_out):
    # >>> SOLUTION
    return fld(L_in, L_out, D_REF * SCENE.E_out, SCENE.E_out)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fld_noise_sd(L_in, L_out, n_frames):
    # >>> SOLUTION
    var = lambda L, t: (CAM.gain * CAM.response * L * t + CAM.read_noise**2) / (CAM.response * t) ** 2 / n_frames
    return np.sqrt(var(L_in, T_IN) + D_REF**2 * var(L_out, T_OUT)) / (1 - D_REF)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

tab["F0"] = fld_reference_depth(tab["L_in"], tab["L_out"])
tab["u"] = fld_noise_sd(tab["L_in"], tab["L_out"], tab["n_frames"])
u = tab["u"].to_numpy()
F_phys = (tab["L_in"] - hidden["d_eff"] * tab["L_out"]).to_numpy() / (1 - hidden["d_eff"])
err0 = (tab["F0"] - tab["F"]).to_numpy()
phys = dict(coverage=empirical_coverage(F_phys - 1.645 * u, F_phys + 1.645 * u, y),
            interval=interval_score(F_phys - 1.645 * u, F_phys + 1.645 * u, y, ALPHA), width=float(np.mean(2 * 1.645 * u)),
            crps=float(crps_gaussian(F_phys, u, y).mean()))
results["a2"] = dict(F_mean=float(y.mean()), F_sd=float(y.std()), u_min=float(u.min()), u_median=float(np.median(u)), u_max=float(u.max()),
                     F0_bias=float(err0.mean()), F0_rmse=float(np.sqrt(np.mean(err0**2))),
                     F0_coverage=empirical_coverage(tab["F0"] - 1.645 * u, tab["F0"] + 1.645 * u, y),
                     z_sd_physical=float(np.std((F_phys - y) / u)), physical=phys, n_patch=int(hidden["patch"].sum()),
                     corr_err0_theta2=float(np.corrcoef(err0, tab["theta"] ** 2)[0, 1]))
print(f"true F: mean {y.mean():.3f}, sd {y.std():.3f}")
print(f"noise sd of F0 per cell: min {u.min():.3f}, median {np.median(u):.3f}, max {u.max():.3f}")
print(f"F0 (reference depth): bias {err0.mean():+.3f}, rmse {results['a2']['F0_rmse']:.3f}, coverage of F0 +- 1.645 u: {results['a2']['F0_coverage']:.3f}")
print(f"physical reference (true depth per cell): coverage {phys['coverage']:.3f}, mean width {phys['width']:.3f}, interval score {phys['interval']:.3f},"
      f" sd of standardised error {results['a2']['z_sd_physical']:.3f}")

# Where the error of F0 comes from: least squares on the hidden truth (available only in a simulation)
A_err = np.column_stack([np.ones(len(y)), 1 - hidden["s"], tab["L_out"] / 100 * tab["theta"] ** 2])
coef_err = np.linalg.lstsq(A_err, err0, rcond=None)[0]
results["a2"].update(shade_slope=float(coef_err[1]), angle_slope=float(coef_err[2]), depth_ratio_edge=float(depth_ratio(THETA_MAX)),
                     L_out_mean=float(tab["L_out"].mean()))
print(f"error of F0 = {coef_err[0]:+.3f} {coef_err[1]:+.3f} x (shaded fraction) {coef_err[2]:+.3f} x (L_out / 100) theta^2;"
      f"   depth at 1 degree relative to the axis: {depth_ratio(THETA_MAX):.4f};   mean L_out {tab['L_out'].mean():.1f}")

fig, ax = plt.subplots(1, 4, figsize=(13, 3))
for a, (img, title) in zip(ax, ((y, "true F"), (tab["sunlit"].to_numpy(), "sunlit fraction (estimate)"), (err0, "F0 - F"), (u, "noise sd of F0"))):
    im = a.imshow(img.reshape(N_SIDE, N_SIDE), cmap="viridis"); a.set_title(title); a.set_xticks([]); a.set_yticks([]); plt.colorbar(im, ax=a, shrink=0.8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The noise standard deviation varies by a factor of four over the field. Name its two drivers. The interval $F_0 \pm 1.645\,u$ uses the right noise and still covers far less than 90 %: why? And what would a learned model need in order to do better than the physical reference, which uses the true depth of every cell?

# %% [markdown] solution
# **Answer.** The photon-transfer relation makes the variance proportional to the signal, so bright (sunlit, reflective) cells are noisier in absolute terms; and the variance falls as one over the number of frames averaged. Both are known for every cell, which is what makes the noise *heteroscedastic with known drivers*.
#
# $F_0$ is biased cell by cell. The depth of a partly shaded cell is larger than the reference's (Week 1.8): the fit above gives a positive error of about 1.1 per unit of shaded fraction. The depth at the strip edge is about 1 % smaller than on the axis (Week 1.7), and the error of the depth is multiplied by $\partial F/\partial d \approx -L_\text{out}/(1 - d)$: a negative error of about 0.7 at one degree for a cell of radiance 100, as the fit above finds. Both errors are larger than the noise in many cells, and an interval built from noise alone contains no allowance for either.
#
# The physical reference is honest and wide (its 90 % interval is wider than twice the standard deviation of $F$ over the field). A learned model can be narrower only by using something else: the relation between fluorescence and the other variables *in this field*, which acts as a prior. Cells with this brightness and this sunlit fraction had such-and-such a fluorescence in the training data. That is information, and it is information about the training population. The rest of the lab measures what it is worth inside that population and outside it.

# %% [markdown]
# ## A3. Linear quantile regression from scratch
#
# Model: $q_\tau(x) = \boldsymbol\phi(x)^\top\boldsymbol\beta_\tau$, fitted by minimising $\sum_i\rho_\tau\big(y_i - \boldsymbol\phi_i^\top\boldsymbol\beta\big)$. Two ways to compute it:
#
# - **Linear programme.** Write each residual as $u_i - v_i$ with $u_i, v_i \ge 0$: minimise $\tau\,\mathbf 1^\top\mathbf u + (1 - \tau)\,\mathbf 1^\top\mathbf v$ subject to $\Phi\boldsymbol\beta + \mathbf u - \mathbf v = \mathbf y$. Exact; at a vertex $p$ residuals are zero.
# - **Majorisation (MM).** $\rho_\tau(r) = \tfrac12|r| + (\tau - \tfrac12)r$ and $|r| \le r^2/(2|r_k|) + |r_k|/2$, so each step is a weighted least-squares problem with weights $w_i = 1/(|r_i| + \epsilon)$: $\boldsymbol\beta \leftarrow (\Phi^\top W\Phi)^{-1}\big(\Phi^\top W\mathbf y + (2\tau - 1)\,\Phi^\top\mathbf 1\big)$. Fast, approximate.
#
# Implement both. On 300 cells, check that the linear programme leaves exactly $p$ zero residuals and a share of negative residuals between $\tau - p/n$ and $\tau$, and that MM reaches the same loss.
#
# **Features.** Trees and networks get the five columns `F0, L_out, sunlit, theta, n_frames`: a tree cannot build the small difference of two large radiances, so it is given $F_0$. The linear model gets physically chosen columns: $F_0$, $L_\text{out}$, the sunlit fraction, $L_\text{out}\theta^2$ (the filter shift acts on the reflected light), $L_\text{out} \times$ sunlit, and the noise $u$ of A2, so that its quantile lines can fan out with the noise.

# %%
def qr_lp(Phi, y, tau):
    """Linear quantile regression by linear programming (HiGHS). Returns beta."""
    # >>> SOLUTION
    n, p = Phi.shape
    cost = np.concatenate([np.zeros(p), tau * np.ones(n), (1 - tau) * np.ones(n)])
    A = sparse.hstack([sparse.csr_matrix(Phi), sparse.eye(n), -sparse.eye(n)], format="csr")
    res = linprog(cost, A_eq=A, b_eq=y, bounds=[(None, None)] * p + [(0, None)] * (2 * n), method="highs")
    return res.x[:p]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def qr_mm(Phi, y, tau, iters=100, eps=1e-5):
    """Linear quantile regression by majorisation-minimisation, started at least squares. Returns beta."""
    beta = np.linalg.lstsq(Phi, y, rcond=None)[0]
    col_sums = Phi.sum(axis=0)
    for _ in range(iters):
        # >>> SOLUTION
        w = 1.0 / (np.abs(y - Phi @ beta) + eps)
        beta = np.linalg.solve((Phi.T * w) @ Phi, Phi.T @ (w * y) + (2 * tau - 1) * col_sums)
        # === STUB
        #| beta = ...   # TODO: one MM step
        # <<< END
    return beta

FEATURES = ["F0", "L_out", "sunlit", "theta", "n_frames"]
X = tab[FEATURES].to_numpy()
XL = np.column_stack([X, u])                       # the linear model also gets the noise of A2

def linear_columns(XL):
    F0, L_out, sunlit, theta, _, u_ = XL.T
    return np.column_stack([F0, L_out / 100, sunlit, L_out / 100 * theta**2, L_out / 100 * sunlit, u_])

def standardiser(A):
    """Returns a function that standardises with the mean and sd of A and prepends a column of ones."""
    mu, sd = A.mean(axis=0), A.std(axis=0)
    return lambda B: np.column_stack([np.ones(len(B)), (B - mu) / sd])

sub = rng.choice(len(y), 300, replace=False)
Phi_sub = standardiser(linear_columns(XL[sub]))(linear_columns(XL[sub]))
p_lin = Phi_sub.shape[1]
results["a3"] = {"lp": {}}
print(f"300 cells, p = {p_lin}:   tau   zero residuals   share negative   loss LP   loss MM")
for tau in (0.05, 0.5, 0.95):
    b_lp, b_mm = qr_lp(Phi_sub, y[sub], tau), qr_mm(Phi_sub, y[sub], tau, iters=300)
    r = y[sub] - Phi_sub @ b_lp
    loss_lp, loss_mm = float(pinball(y[sub], Phi_sub @ b_lp, tau).mean()), float(pinball(y[sub], Phi_sub @ b_mm, tau).mean())
    results["a3"]["lp"][str(tau)] = dict(n_zero=int(np.sum(np.abs(r) < 1e-7)), share_negative=float(np.mean(r < -1e-7)), loss_lp=loss_lp, loss_mm=loss_mm)
    print(f"                     {tau:5.2f} {np.sum(np.abs(r) < 1e-7):10d} {np.mean(r < -1e-7):17.4f} {loss_lp:12.5f} {loss_mm:9.5f}")

# %% [markdown]
# **A first split, and a baseline.** Hold out a random quarter of the cells. Fit the ten levels by MM. As a baseline fit ordinary least squares on the same columns with one residual standard deviation for all cells (a *homoscedastic* Gaussian). Write `score_quantiles`, which every method of this lab is marked with: coverage and interval score of the central 90 % interval (`uqcourse.metrics`, Week 1.11), the ten-level CRPS, and the mean width. Then compare the coverage of the two models in the quietest and in the noisiest third of the test cells.

# %%
def score_quantiles(Q, y):
    """Scores of predictive quantiles Q (one column per level of LEVELS) against outcomes y. Rows are sorted first."""
    # >>> SOLUTION
    Q = np.sort(Q, axis=1)
    lo, hi = Q[:, 0], Q[:, -1]
    return dict(coverage=empirical_coverage(lo, hi, y), interval=interval_score(lo, hi, y, ALPHA),
                crps=float(crps_from_quantiles(y, Q, LEVELS).mean()), width=float(np.mean(hi - lo)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_linear_qr(XL_tr, y_tr, XL_te):
    std = standardiser(linear_columns(XL_tr))
    Phi_tr, Phi_te = std(linear_columns(XL_tr)), std(linear_columns(XL_te))
    return np.column_stack([Phi_te @ qr_mm(Phi_tr, y_tr, tau) for tau in LEVELS])

def fit_homoscedastic(XL_tr, y_tr, XL_te):
    std = standardiser(linear_columns(XL_tr))
    Phi_tr, Phi_te = std(linear_columns(XL_tr)), std(linear_columns(XL_te))
    beta = np.linalg.lstsq(Phi_tr, y_tr, rcond=None)[0]
    sigma = np.sqrt(np.sum((y_tr - Phi_tr @ beta) ** 2) / (len(y_tr) - Phi_tr.shape[1]))
    return (Phi_te @ beta)[:, None] + sigma * Z_LEVELS[None, :]

fold_random = rng.permutation(len(y)) % 4
bi, bj = tab["i"].to_numpy() // 16, tab["j"].to_numpy() // 16
fold_blocked = (bi + 2 * bj) % 4                      # sixteen blocks of 16 x 16 cells, four to a fold, no two adjacent
tr, te = fold_random != 0, fold_random == 0

Q_lin, Q_hom = fit_linear_qr(XL[tr], y[tr], XL[te]), fit_homoscedastic(XL[tr], y[tr], XL[te])
crossing = float(np.mean(np.diff(Q_lin, axis=1) < 0))
third = np.digitize(u[te], np.quantile(u[te], [1 / 3, 2 / 3]))
results["a3"]["split0"] = {}
for name, Q in (("homoscedastic", Q_hom), ("linear_qr", Q_lin)):
    sc = score_quantiles(Q, y[te])
    sc["coverage_by_noise_third"] = [empirical_coverage(Q[third == k, 0], Q[third == k, -1], y[te][third == k]) for k in range(3)]
    sc["width_by_noise_third"] = [float(np.mean(Q[third == k, -1] - Q[third == k, 0])) for k in range(3)]
    results["a3"]["split0"][name] = sc
    print(f"{name:14s} coverage {sc['coverage']:.3f}  width {sc['width']:.3f}  interval score {sc['interval']:.3f}  CRPS {sc['crps']:.4f}"
          f"   coverage by noise third {np.round(sc['coverage_by_noise_third'], 3)}  width {np.round(sc['width_by_noise_third'], 2)}")
results["a3"]["crossing"] = crossing
print(f"share of neighbouring quantile pairs that cross, linear model: {crossing:.4f}")

# %% [markdown]
# **Stop and explain.** Both models cover about 90 % of the test cells. What is wrong with the homoscedastic one, which number shows it, and which score rewards the difference? Why can separately fitted quantile lines cross, and is sorting them a legitimate repair?

# %% [markdown] solution
# **Answer.** The homoscedastic model has one width for all cells. Its 90 % is an average of too much coverage where the noise is small and too little where it is large: marginal coverage is right, conditional coverage is wrong. The coverage by noise third shows it; the quantile model is level across the thirds because its width follows the noise. Coverage alone cannot separate the two models. The interval score and the CRPS can, because they charge for width and for misses together (Week 1.11): the quantile model has the lower scores.
#
# Each level is a separate minimisation, and nothing ties the ten solutions together. Two lines with different slopes must intersect somewhere; if that is inside the range of the features, the "5 % quantile" lies above the "15 % quantile" there. It happens where data are thin, here for well under 1 % of the pairs. Sorting the ten values per cell (rearrangement) is legitimate: it never increases the pinball loss summed over the levels, and it returns a valid quantile function. It is a repair of a symptom; frequent crossing says the model is too flexible for the data in that region.

# %% [markdown]
# ## A4. The heteroscedastic Gaussian likelihood, from scratch
#
# Model: $Y \mid x \sim \mathcal N\big(\mu(x), \sigma^2(x)\big)$ with $\mu = \boldsymbol\phi^\top\mathbf w$ and $\log\sigma = \boldsymbol\psi^\top\mathbf v$. Negative log-likelihood per observation, without the constant:
#
# $$\ell = \log\sigma + \frac{(y - \mu)^2}{2\sigma^2}, \qquad \frac{\partial\ell}{\partial\mu} = -\frac{y - \mu}{\sigma^2}, \qquad \frac{\partial\ell}{\partial\log\sigma} = 1 - \frac{(y - \mu)^2}{\sigma^2} .$$
#
# 1. Implement the mean loss and its gradient with respect to $(\mathbf w, \mathbf v)$; check the gradient by finite differences.
# 2. Fit three models that differ **only in the mean**: the full columns of A3 (without $u$); the same without the angle term $L_\text{out}\theta^2$; brightness only ($L_\text{out}$). The variance model is the same for all: $\log u$, $\theta^2$ and the sunlit fraction.
# 3. For each: the root-mean-square error of the mean, the mean predicted $\sigma$, the coverage, and the mean of $z^2 = (y - \mu)^2/\sigma^2$ on the training data.
# 4. For the model without the angle term, in the outer quarter of each strip ($|\theta| > 0.75°$): compare its predicted variance with the full model's variance plus the squared difference of the two means, and count misses above and below the interval.

# %%
def gaussian_nll(params, Phi, Psi, y):
    """Mean of log sigma + (y - mu)^2 / (2 sigma^2), and its gradient with respect to params = (w, v)."""
    # >>> SOLUTION
    p = Phi.shape[1]
    r, log_s = y - Phi @ params[:p], Psi @ params[p:]
    z2 = r**2 * np.exp(-2 * log_s)
    grad = np.concatenate([-Phi.T @ (r * np.exp(-2 * log_s)), Psi.T @ (1 - z2)]) / len(y)
    return float(np.mean(log_s + 0.5 * z2)), grad
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_gaussian(Phi, Psi, y):
    w0 = np.linalg.lstsq(Phi, y, rcond=None)[0]
    start = np.concatenate([w0, [np.log(np.std(y - Phi @ w0))], np.zeros(Psi.shape[1] - 1)])
    return minimize(gaussian_nll, start, args=(Phi, Psi, y), jac=True, method="L-BFGS-B").x

mean_columns = {"full": lambda XL: linear_columns(XL)[:, :5],
                "no angle term": lambda XL: linear_columns(XL)[:, [0, 1, 2, 4]],
                "brightness only": lambda XL: linear_columns(XL)[:, [1]]}
var_columns = lambda XL: np.column_stack([np.log(XL[:, 5]), XL[:, 3] ** 2, XL[:, 2]])

std_v = standardiser(var_columns(XL[tr]))
Psi_tr, Psi_te = std_v(var_columns(XL[tr])), std_v(var_columns(XL[te]))
results["a4"] = {}
gauss = {}
print(f"{'mean model':16s} {'rmse of mean':>13s} {'mean sigma':>11s} {'coverage':>9s} {'mean z^2 (train)':>17s}")
for name, cols in mean_columns.items():
    std_m = standardiser(cols(XL[tr]))
    Phi_tr, Phi_te = std_m(cols(XL[tr])), std_m(cols(XL[te]))
    par = fit_gaussian(Phi_tr, Psi_tr, y[tr])
    pm = Phi_tr.shape[1]
    if name == "full":
        f0, g0 = gaussian_nll(par * 1.1 + 0.01, Phi_tr, Psi_tr, y[tr])
        num = np.array([(gaussian_nll(par * 1.1 + 0.01 + 1e-6 * e, Phi_tr, Psi_tr, y[tr])[0] - f0) / 1e-6 for e in np.eye(len(par))])
        results["a4"]["gradient_error"] = float(np.max(np.abs(num - g0)))
    mu, sd = Phi_te @ par[:pm], np.exp(Psi_te @ par[pm:])
    z2_train = float(np.mean((y[tr] - Phi_tr @ par[:pm]) ** 2 * np.exp(-2 * Psi_tr @ par[pm:])))
    gauss[name] = (mu, sd)
    results["a4"][name] = dict(rmse=float(np.sqrt(np.mean((mu - y[te]) ** 2))), mean_sigma=float(sd.mean()),
                               coverage=empirical_coverage(mu - 1.645 * sd, mu + 1.645 * sd, y[te]), z2_train=z2_train)
    print(f"{name:16s} {results['a4'][name]['rmse']:13.3f} {sd.mean():11.3f} {results['a4'][name]['coverage']:9.3f} {z2_train:17.4f}")
print(f"largest error of the analytic gradient against finite differences: {results['a4']['gradient_error']:.1e}")

edge = np.abs(XL[te, 3]) > 0.75
(mu_f, sd_f), (mu_n, sd_n) = gauss["full"], gauss["no angle term"]
# >>> SOLUTION
var_deficient = float(np.mean(sd_n[edge] ** 2))
var_full_plus_bias = float(np.mean(sd_f[edge] ** 2) + np.mean((mu_n[edge] - mu_f[edge]) ** 2))
# === STUB
#| var_deficient = ...        # TODO: mean predicted variance of the model without the angle term, at the strip edge
#| var_full_plus_bias = ...   # TODO: mean variance of the full model there, plus the mean squared difference of the two means
# <<< END
above = float(np.mean(y[te][edge] > mu_n[edge] + 1.645 * sd_n[edge]))
below = float(np.mean(y[te][edge] < mu_n[edge] - 1.645 * sd_n[edge]))
results["a4"]["edge"] = dict(var_deficient=var_deficient, var_full=float(np.mean(sd_f[edge] ** 2)), var_full_plus_bias=var_full_plus_bias,
                             miss_above=above, miss_below=below, mean_shift=float(np.mean(mu_n[edge] - mu_f[edge])), n=int(edge.sum()))
print(f"strip edge, {edge.sum()} test cells: variance without the angle term {var_deficient:.4f};"
      f" full model {np.mean(sd_f[edge] ** 2):.4f} + squared difference of means = {var_full_plus_bias:.4f}")
print(f"   misses of the 90 % interval without the angle term: {above:.3f} above, {below:.3f} below (nominal 0.05 each)")

# %% [markdown]
# **Stop and explain.** All three models cover about 90 % and have a mean $z^2$ of exactly one on the training data. What does the predicted $\sigma$ of the brightness-only model consist of? What do the one-sided misses at the strip edge reveal, and why would it be wrong to divide such a $\sigma$ by $\sqrt n$ when averaging $n$ cells?

# %% [markdown] solution
# **Answer.** For a given mean function the likelihood is maximised by $\sigma^2(x) = \mathbb E[(Y - \mu(x))^2 \mid x]$: the spread of the target around *the model's own mean*. That is the variance the data really have around their conditional mean, plus the square of the mean's error (notes, Result 2). The first-order condition for the constant in $\log\sigma$ is $\sum(1 - z_i^2) = 0$, so the mean of $z^2$ is one whatever the mean model is. The brightness-only model has thrown away $F_0$, the only column that carries the fluorescence signal of the cell itself; its mean is worse, its $\sigma$ is larger by just the amount needed, and its coverage is as good as the full model's. A calibrated $\sigma$ says nothing about whether the mean used the information available.
#
# Without the angle term, the mean is too low at the strip edge, where the reference depth is most wrong. The variance model has a $\theta^2$ column, so it widens the interval there: the predicted variance matches the full model's variance plus the squared shift of the mean. The interval is centred in the wrong place and wide enough to cover anyway, so nearly all of its misses are on one side. Total coverage does not show this; misses counted above and below do.
#
# The absorbed part is a systematic error: the same for every cell at the same field angle. It does not average out over cells, just as a fixed pattern does not average out over frames (Week 1.5). Dividing the reported $\sigma$ by $\sqrt n$ treats it as independent noise and claims a precision for a plot mean that the mean does not have.

# %% [markdown]
# # Part B — Four library-based methods, and the split
#
# ## B1. A quantile regression forest on scikit-learn
#
# A random forest predicts a weighted mean of the training targets, $\hat\mu(x) = \sum_i w_i(x)\,y_i$, with
#
# $$w_i(x) = \frac1T\sum_{t=1}^{T}\frac{\mathbb 1\{x_i \text{ falls in the leaf of tree } t \text{ that contains } x\}}{\text{number of training points in that leaf}} .$$
#
# A quantile regression forest keeps the weights and replaces the mean by the weighted empirical distribution, $\hat G(y \mid x) = \sum_i w_i(x)\,\mathbb 1\{y_i \le y\}$. scikit-learn has no such estimator; `apply` returns the leaf of every tree for every point, which is all that is needed.
#
# Implement the weights and the weighted quantiles. Checks on the first random split: each row of weights sums to one; the weighted mean reproduces `predict` (the forest is grown without bootstrap so that this is exact); no predicted quantile lies outside the range of the training targets.

# %%
def leaf_indicator(leaves, offsets, n_nodes):
    """Sparse 0/1 matrix, one row per point and one column per (tree, node): which leaf each point falls into."""
    n, T = leaves.shape
    return sparse.csr_matrix((np.ones(n * T), (np.repeat(np.arange(n), T), (leaves + offsets).ravel())), shape=(n, n_nodes))

def forest_weights(forest, X_tr, X_te):
    """Matrix W of shape (n_test, n_train) of forest weights w_i(x)."""
    offsets = np.cumsum([0] + [est.tree_.node_count for est in forest.estimators_])
    A = leaf_indicator(forest.apply(X_tr), offsets[:-1], offsets[-1])        # training points
    B = leaf_indicator(forest.apply(X_te), offsets[:-1], offsets[-1])        # query points
    # >>> SOLUTION
    size = np.asarray(A.sum(axis=0)).ravel()
    size[size == 0] = 1.0                                                      # internal nodes hold no points
    return (B @ sparse.diags(1.0 / size) @ A.T).toarray() / len(forest.estimators_)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def weighted_quantiles(W, y_tr, levels):
    """Quantiles of the weighted empirical distributions: one row per row of W, one column per level."""
    # >>> SOLUTION
    order = np.argsort(y_tr)
    cum = np.cumsum(W[:, order], axis=1)
    idx = np.stack([(cum >= t - 1e-12).argmax(axis=1) for t in levels], axis=1)
    return y_tr[order][idx]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def grow_forest(X_tr, y_tr, n_trees=40):
    return RandomForestRegressor(n_trees, min_samples_leaf=15, max_features=0.6, bootstrap=False, random_state=0, n_jobs=1).fit(X_tr, y_tr)

def fit_qrf(X_tr, y_tr, X_te):
    return weighted_quantiles(forest_weights(grow_forest(X_tr, y_tr), X_tr, X_te), y_tr, LEVELS)

forest0 = grow_forest(X[tr], y[tr])
W0 = forest_weights(forest0, X[tr], X[te])
Q_qrf0 = weighted_quantiles(W0, y[tr], LEVELS)
results["b1"] = dict(row_sum_error=float(np.max(np.abs(W0.sum(axis=1) - 1))), mean_error=float(np.max(np.abs(W0 @ y[tr] - forest0.predict(X[te])))),
                     effective_neighbours=float(np.mean(1 / np.sum(W0**2, axis=1))), max_upper=float(Q_qrf0.max()), max_train=float(y[tr].max()),
                     importances=forest0.feature_importances_.tolist(), **score_quantiles(Q_qrf0, y[te]))
print(f"weights: rows sum to one within {results['b1']['row_sum_error']:.1e}; weighted mean equals predict within {results['b1']['mean_error']:.1e}")
print(f"effective number of neighbours 1 / sum w^2: {results['b1']['effective_neighbours']:.0f} of {tr.sum()} training cells")
print(f"largest predicted 95 % quantile {Q_qrf0.max():.3f}; largest training target {y[tr].max():.3f}")
print(f"coverage {results['b1']['coverage']:.3f}, width {results['b1']['width']:.3f}, interval score {results['b1']['interval']:.3f}")
print("impurity importances", dict(zip(FEATURES, np.round(forest0.feature_importances_, 3).tolist())))

# Where do the weights live on the ground? The forest was given no coordinates.
ij = tab[["i", "j"]].to_numpy(float)
dist = np.hypot(ij[te][:, None, 0] - ij[tr][None, :, 0], ij[te][:, None, 1] - ij[tr][None, :, 1])
results["b1"]["weight_within"], results["b1"]["cells_within"] = {}, {}
for radius in (4, 8):
    results["b1"]["weight_within"][str(radius)] = float((W0 * (dist <= radius)).sum(axis=1).mean())
    results["b1"]["cells_within"][str(radius)] = float((dist <= radius).mean())
    print(f"within {radius} cells of the test cell: {results['b1']['weight_within'][str(radius)]:.3f} of the forest weight,"
          f" {results['b1']['cells_within'][str(radius)]:.3f} of the training cells")
del dist

# %% [markdown]
# **Stop and explain.** The forest has no coordinates among its features, and yet its weights concentrate near the test cell. How? What can a quantile forest never predict, and when does that matter?

# %% [markdown] solution
# **Answer.** The features are smooth on the ground: brightness and sunlit fraction change slowly from cell to cell. A leaf is a box in feature space, and the training cells that share a box with the test cell are disproportionately its neighbours on the ground: the weight within four cells is more than ten times the share of training cells that lie there. The forest's conditional distribution is therefore in part a *local* distribution, and it inherits whatever is locally constant and hidden, here the fluorescence yield. Under a random split this is an advantage that the test rewards. It is also the reason why the test then measures interpolation (B4).
#
# Every predicted quantile is one of the training targets, so the forest cannot predict a value outside their range, and it cannot extrapolate a trend. For a field with a higher yield than any training field, its upper quantiles stop at the largest fluorescence it has seen.

# %% [markdown]
# ## B2. Natural-gradient boosting, minimal
#
# NGBoost (Duan et al. 2020) boosts the parameters of a distribution, here $(\mu, s = \log\sigma)$ of a Gaussian. The package is not installed; the function below is a minimal version of the idea, written on scikit-learn trees, and is not the package. At each stage one regression tree is fitted to each component of the gradient of the negative log-likelihood, and the parameters move a step $\eta$ against the fitted gradient. The *ordinary* gradient is $\big({-(y - \mu)/\sigma^2},\ 1 - z^2\big)$. The *natural* gradient multiplies by the inverse Fisher information, $\mathrm{diag}(1/\sigma^2, 2)^{-1}$:
#
# $$\tilde\nabla\ell = \big({-(y - \mu)},\ \tfrac12(1 - z^2)\big) .$$
#
# Implement the two gradients in `fit_ngboost` (80 stages, $\eta = 0.1$, trees of depth 3). Then run four fits on the first random split: natural and ordinary gradient, with the fluorescence in its own unit and in a unit ten times smaller (numbers ten times larger). Report everything in the original unit.

# %%
def fit_ngboost(X_tr, y_tr, X_te, stages=80, eta=0.1, natural=True, unit=1.0):
    """Gaussian boosting of (mu, log sigma). Returns the predictive mean and sd at X_te, in the original unit."""
    t = y_tr * unit
    mu, s = np.full(len(t), t.mean()), np.full(len(t), np.log(t.std()))
    mu_te, s_te = np.full(len(X_te), t.mean()), np.full(len(X_te), np.log(t.std()))
    for m in range(stages):
        r, var = t - mu, np.exp(2 * s)
        # >>> SOLUTION
        g_mu, g_s = (-r, 0.5 * (1 - r**2 / var)) if natural else (-r / var, 1 - r**2 / var)
        # === STUB
        #| g_mu, g_s = ...   # TODO: the natural gradient if `natural`, else the ordinary gradient
        # <<< END
        tree_mu = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=m).fit(X_tr, g_mu)
        tree_s = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=m).fit(X_tr, g_s)
        mu, mu_te = mu - eta * tree_mu.predict(X_tr), mu_te - eta * tree_mu.predict(X_te)
        s, s_te = s - eta * tree_s.predict(X_tr), s_te - eta * tree_s.predict(X_te)
    return mu_te / unit, np.exp(s_te) / unit

results["b2"] = {}
print(f"{'gradient':9s} {'unit':>5s} {'rmse of mean':>13s} {'mean sigma':>11s} {'coverage':>9s} {'z^2 (test)':>12s}   (sd of the target: {y[tr].std():.3f})")
for natural in (True, False):
    for unit in (1.0, 10.0):
        mu, sd = fit_ngboost(X[tr], y[tr], X[te], natural=natural, unit=unit)
        key = f"{'natural' if natural else 'ordinary'}_{int(unit)}"
        results["b2"][key] = dict(rmse=float(np.sqrt(np.mean((mu - y[te]) ** 2))), mean_sigma=float(sd.mean()),
                                  coverage=empirical_coverage(mu - 1.645 * sd, mu + 1.645 * sd, y[te]), z2_test=float(np.mean((y[te] - mu) ** 2 / sd**2)))
        print(f"{'natural' if natural else 'ordinary':9s} {unit:5.0f} {results['b2'][key]['rmse']:13.3f} {sd.mean():11.3f} {results['b2'][key]['coverage']:9.3f}"
              f" {results['b2'][key]['z2_test']:12.2f}")
results["b2"]["sd_target"] = float(y[tr].std())

# %% [markdown]
# **Stop and explain.** The natural-gradient fit does not care about the unit; the ordinary-gradient fit does, and in both units it is much worse. Explain each of its two failures from the factor $1/\sigma^2$. The fit in the large-number unit has a poor mean and a coverage close to 90 %: how do the two go together? Why does the natural-gradient fit, with the best mean, cover less than 90 %?

# %% [markdown] solution
# **Answer.** The ordinary gradient for the mean is the residual divided by the current variance. With a fixed step, the effective step for the mean is $\eta/\sigma^2$, which depends on the unit of $y$ and on where the fit currently stands.
#
# In the large-number unit the variance starts near 19, so the mean moves by half a per cent of the residual per stage. After 80 stages its error has fallen from 0.44, the standard deviation of the target, to 0.38; the natural gradient reaches 0.22. The variance parameter has a gradient of order one in any unit and adapts quickly, to the spread of the data around that poor mean. The result is a model whose mean has learned little and whose $\sigma$ reports the remaining error as noise, correctly: coverage is near 90 %. This is A4 again, reached through the optimiser instead of through a restricted mean.
#
# In the original unit the variance starts near 0.2, so the step for the mean is half the residual and the first stages are fast. As the fit improves the variance shrinks. A well-fitted model has $\sigma \approx 0.18$ here (the natural-gradient fit), a variance near 0.03: the factor $1/\sigma^2$ has grown from 5 to 30 and the effective step for the mean from 0.5 to 3. Beyond a step of 2 each stage over-corrects by more than the residual, and the fit diverges instead of converging. It ends with an error larger than the standard deviation of the target. Where the variance is small the mean is pushed hardest; where it is large the mean is hardly corrected at all.
#
# The natural gradient measures the step in the geometry of the distribution instead of the parameters. For the Gaussian it removes the factor exactly: the mean moves by a fraction $\eta$ of the residual in any unit, and the log-variance has a fixed scale. Its coverage of 86 % has a different cause: eighty stages of trees fitted to the training residuals make those residuals smaller than the errors on new cells, and the variance is fitted to the training residuals: the mean of $z^2$ on the test cells is well above one. A variance estimated on the data the mean was fitted to is too small (Week 2.11 removes this with a held-out calibration set).
#
# Networks trained on the Gaussian likelihood with plain gradient methods have the same weighting of each point by $1/\sigma^2(x_i)$; a common remedy is to fit the mean by least squares first (B3). Week 3.1, *Overconfidence and aleatoric modelling*, treats the failure and its remedies in depth.

# %% [markdown]
# ## B3. A Gaussian network and a mixture density network in torch
#
# Two small networks (two hidden layers of 32 units, $\tanh$) on standardised features and targets, full batch, Adam.
#
# - **Gaussian network:** outputs $(\mu, \log\sigma)$. Trained for 100 steps on the squared error of $\mu$ alone, then 200 steps on the negative log-likelihood.
# - **Mixture density network:** outputs weights, means and log standard deviations of $K = 3$ Gaussian components; trained on $-\log\sum_k\pi_k\,\mathcal N(y; \mu_k, \sigma_k^2)$, computed with `logsumexp`. Log standard deviations are clamped to $[-5, 3]$, which bounds the likelihood.
#
# Implement the two losses. Quantiles of the mixture are found by bisection on its distribution function (given).

# %%
def gaussian_nll_torch(out, y):
    """Mean negative log-likelihood; out[:, 0] is mu and out[:, 1] is log sigma."""
    # >>> SOLUTION
    log_s = out[:, 1].clamp(-5, 3)
    return (log_s + 0.5 * (y - out[:, 0]) ** 2 * torch.exp(-2 * log_s)).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

K_MIX = 3

def mixture_nll_torch(out, y):
    """Mean negative log-likelihood of a K-component mixture; columns of out: K logits, K means, K log sigmas."""
    # >>> SOLUTION
    logit, mu, log_s = out[:, :K_MIX], out[:, K_MIX:2 * K_MIX], out[:, 2 * K_MIX:].clamp(-5, 3)
    log_comp = torch.log_softmax(logit, dim=1) - log_s - 0.5 * (y[:, None] - mu) ** 2 * torch.exp(-2 * log_s)
    return -torch.logsumexp(log_comp, dim=1).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def train_network(X_tr, y_tr, n_out, loss, steps, warm_up=0, seed=0):
    """Returns a function X -> raw outputs (numpy), and the mean and sd used to standardise the target."""
    torch.manual_seed(seed)
    mx, sx, my, sy = X_tr.mean(axis=0), X_tr.std(axis=0), y_tr.mean(), y_tr.std()
    x_t = torch.tensor((X_tr - mx) / sx, dtype=torch.float32)
    y_t = torch.tensor((y_tr - my) / sy, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X_tr.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, n_out))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    for step in range(steps):
        opt.zero_grad()
        out = net(x_t)
        value = ((out[:, 0] - y_t) ** 2).mean() if step < warm_up else loss(out, y_t)
        value.backward()
        opt.step()
    def predict(X_new):
        with torch.no_grad():
            return net(torch.tensor((X_new - mx) / sx, dtype=torch.float32)).numpy().astype(float)
    return predict, my, sy

def fit_gaussian_network(X_tr, y_tr, X_te):
    predict, my, sy = train_network(X_tr, y_tr, 2, gaussian_nll_torch, steps=300, warm_up=100)
    out = predict(X_te)
    return (my + sy * out[:, 0])[:, None] + (sy * np.exp(np.clip(out[:, 1], -5, 3)))[:, None] * Z_LEVELS[None, :]

def mixture_quantiles(weights, mu, sd, levels):
    """Quantiles of Gaussian mixtures by bisection; one row per mixture, one column per level."""
    lo = np.repeat((mu - 8 * sd).min(axis=1)[:, None], len(levels), axis=1)
    hi = np.repeat((mu + 8 * sd).max(axis=1)[:, None], len(levels), axis=1)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cdf = (weights[:, None, :] * stats.norm.cdf((mid[:, :, None] - mu[:, None, :]) / sd[:, None, :])).sum(axis=2)
        lo, hi = np.where(cdf < levels[None, :], mid, lo), np.where(cdf < levels[None, :], hi, mid)
    return 0.5 * (lo + hi)

def mixture_parameters(out, my, sy):
    w = np.exp(out[:, :K_MIX] - out[:, :K_MIX].max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True), my + sy * out[:, K_MIX:2 * K_MIX], sy * np.exp(np.clip(out[:, 2 * K_MIX:], -5, 3))

def fit_mdn(X_tr, y_tr, X_te):
    predict, my, sy = train_network(X_tr, y_tr, 3 * K_MIX, mixture_nll_torch, steps=300)
    return mixture_quantiles(*mixture_parameters(predict(X_te), my, sy), LEVELS)

predict0, my0, sy0 = train_network(X[tr], y[tr], 3 * K_MIX, mixture_nll_torch, steps=300)
w_m, mu_m, sd_m = mixture_parameters(predict0(X[te]), my0, sy0)
mean_m = (w_m * mu_m).sum(axis=1)
var_within, var_between = (w_m * sd_m**2).sum(axis=1), (w_m * (mu_m - mean_m[:, None]) ** 2).sum(axis=1)
Q_mdn0 = mixture_quantiles(w_m, mu_m, sd_m, LEVELS)
skew = (Q_mdn0[:, -1] - mean_m) / (mean_m - Q_mdn0[:, 0])
results["b3"] = dict(share_between=float(np.mean(var_between / (var_within + var_between))), skew_ratio_median=float(np.median(skew)),
                     mean_largest_weight=float(w_m.max(axis=1).mean()), **score_quantiles(Q_mdn0, y[te]))
print(f"mixture on the first random split: coverage {results['b3']['coverage']:.3f}, width {results['b3']['width']:.3f}, interval score {results['b3']['interval']:.3f}")
print(f"mean share of the predictive variance that lies between components: {results['b3']['share_between']:.2f};"
      f" mean largest weight {results['b3']['mean_largest_weight']:.2f}")
print(f"median of (95 % quantile - mean) / (mean - 5 % quantile): {results['b3']['skew_ratio_median']:.2f}")

# %% [markdown]
# ## B4. Five methods, two splits
#
# Four-fold cross-validation, twice: folds drawn **at random**, and **blocked** folds (sixteen blocks of $16 \times 16$ cells, four blocks to a fold, no two of a fold adjacent). Every cell is predicted once under each scheme by a model that did not see it. The only difference is *which* other cells the model saw: under the random scheme, three of its four neighbours on average.
#
# Run the five methods, the homoscedastic baseline, and score them. The physical reference of A2 needs no training and is the same under both schemes.
#
# Then ask how well each coverage is known. `uqcourse.evaluation.coverage` (Week 2.8) returns the exact binomial interval, which assumes independent cases. Compare its half-width with a standard error computed from the sixteen block coverages, $\mathrm{sd}/\sqrt{16}$, and turn the latter into an effective number of independent cells, $n_\text{eff} = \hat c(1 - \hat c)/\mathrm{se}^2$.

# %%
METHODS = {"linear QR": (fit_linear_qr, XL), "quantile forest": (fit_qrf, X),
           "NG boosting": (lambda a, b, c: (lambda mu, sd: mu[:, None] + sd[:, None] * Z_LEVELS[None, :])(*fit_ngboost(a, b, c)), X),
           "Gaussian network": (fit_gaussian_network, X), "mixture network": (fit_mdn, X), "homoscedastic": (fit_homoscedastic, XL)}
SPLITS = {"random": fold_random, "blocked": fold_blocked}

def cross_validate(fit, features, fold):
    Q = np.zeros((len(y), len(LEVELS)))
    for k in range(4):
        # >>> SOLUTION
        Q[fold == k] = fit(features[fold != k], y[fold != k], features[fold == k])
        # === STUB
        #| Q[fold == k] = ...   # TODO: fit on the other folds, predict fold k
        # <<< END
    return np.sort(Q, axis=1)

pred, results["b4"] = {}, {}
print(f"{'method':17s} {'coverage':>17s} {'width':>14s} {'interval score':>17s} {'CRPS':>16s} {'ratio':>6s}")
print(f"{'':17s} {'random  blocked':>17s} {'random blocked':>14s} {'random  blocked':>17s} {'random blocked':>16s} {'of IS':>6s}")
for name, (fit, features) in METHODS.items():
    pred[name] = {split: cross_validate(fit, features, fold) for split, fold in SPLITS.items()}
    sc = {split: score_quantiles(pred[name][split], y) for split in SPLITS}
    sc["optimism"] = sc["blocked"]["interval"] / sc["random"]["interval"]
    results["b4"][name] = sc
    print(f"{name:17s} {sc['random']['coverage']:8.3f} {sc['blocked']['coverage']:8.3f} {sc['random']['width']:7.3f} {sc['blocked']['width']:6.3f}"
          f" {sc['random']['interval']:8.3f} {sc['blocked']['interval']:8.3f} {sc['random']['crps']:8.4f} {sc['blocked']['crps']:7.4f} {sc['optimism']:6.2f}")
ph = results["a2"]["physical"]
print(f"{'physical ref.':17s} {ph['coverage']:8.3f} {ph['coverage']:8.3f} {ph['width']:7.3f} {ph['width']:6.3f} {ph['interval']:8.3f} {ph['interval']:8.3f}"
      f" {ph['crps']:8.4f} {ph['crps']:7.4f} {1.0:6.2f}")

FIVE = list(METHODS)[:5]
results["b4"]["best_random"] = min(FIVE, key=lambda m: results["b4"][m]["random"]["interval"])
results["b4"]["best_blocked"] = min(FIVE, key=lambda m: results["b4"][m]["blocked"]["interval"])
block_id = 4 * bi + bj
for name in FIVE:
    Qb = pred[name]["blocked"]
    cov_blocks = np.array([empirical_coverage(Qb[block_id == b, 0], Qb[block_id == b, -1], y[block_id == b]) for b in range(16)])
    results["b4"][name]["block_coverage_min"] = float(cov_blocks.min())
    results["b4"][name]["block_coverage_sd"] = float(cov_blocks.std(ddof=1))
    results["b4"][name]["width_change"] = results["b4"][name]["blocked"]["width"] / results["b4"][name]["random"]["width"]
    results["b4"][name]["worst_block"] = int(cov_blocks.argmin())
    exact = coverage_exact(Qb[:, 0], Qb[:, -1], y)                                  # Clopper-Pearson, assumes independent cells
    # >>> SOLUTION
    se_blocks = float(cov_blocks.std(ddof=1) / np.sqrt(16))
    n_eff = float(exact["coverage"] * (1 - exact["coverage"]) / se_blocks**2)
    # === STUB
    #| se_blocks = ...   # TODO: standard error of the mean of the sixteen block coverages
    #| n_eff = ...       # TODO: the number of independent cells that would give this standard error
    # <<< END
    results["b4"][name].update(ci_half_width=float((exact["ci"][1] - exact["ci"][0]) / 2), se_blocks=se_blocks, n_eff=n_eff)
print(f"best interval score under the random scheme: {results['b4']['best_random']}; under the blocked scheme: {results['b4']['best_blocked']}")
yield_block = np.array([hidden["yield_"][(block_id == b) & ~hidden["patch"]].mean() for b in range(16)])
results["b4"]["yield_block"] = yield_block.tolist()
results["b4"]["patch_block"] = int(np.bincount(block_id[hidden["patch"]], minlength=16).argmax())
print(f"hidden yield, mean per block: smallest {yield_block.min():.2f}, largest {yield_block.max():.2f} (block {yield_block.argmax()}); the sparse patch is in block {results['b4']['patch_block']}")
print("blocked scheme, coverage:   worst block (its number)   sd over blocks   binomial half-width   se from blocks   effective n")
for name in FIVE:
    b = results["b4"][name]
    print(f"   {name:17s} {b['block_coverage_min']:10.2f} ({b['worst_block']:2d}) {b['block_coverage_sd']:16.2f} {b['ci_half_width']:18.3f} {b['se_blocks']:17.3f} {b['n_eff']:13.0f}")

# %% [markdown]
# **Stop and explain.** (1) Every learned method beats the physical reference under the random scheme, by a wide margin. Where does the gain come from? (2) Under the blocked scheme the intervals are about as wide as before and miss far more often. What does that say about the models' knowledge of their own error? (3) The ranking of the methods changes between the schemes. Which property decides the ranking in each?

# %% [markdown] solution
# **Answer.** (1) From the population. Given a cell's brightness, sunlit fraction and a noisy $F_0$, the model predicts mostly what cells *like this one, in this field* had: it shrinks the noisy retrieval towards a local expectation, exactly as partial pooling does (Week 1.10). The hidden yield varies smoothly, and brightness and sunlit fraction are smooth too, so "cells like this one" are disproportionately cells *near* this one (B1). The width of the learned intervals is well below the width that camera noise alone allows.
#
# (2) The widths hardly change because a model's width is a function of the features, and the features of a held-out block look much like those of the training blocks. What changed is the relation between features and target: the held-out block has its own level of the hidden yield. The models have no input that could tell them so. Their predictive distributions describe the scatter of the training population around the fit; they contain no term for "this place may differ from the places I was trained on". Distributional regression estimates the noise it has seen, not its own transfer error.
#
# (3) Under the random scheme, flexibility wins: the methods that can follow local structure through the features are sharpest and are tested on cells whose neighbours they were trained on. Under the blocked scheme that same flexibility is a liability, and the most constrained model, a linear one whose columns were chosen from the physics, loses least. Three of the five learned methods now score worse than the physical reference, which was trained on nothing. Neither ranking is "the" ranking. The random scheme answers "how well do I fill gaps inside this flight"; the blocked scheme is closer to "how well do I do on the next field".
#
# The coverage per block shows what a field-wide average hides: whole blocks in which the intervals fail most of the time. The worst block for every method is the one with the highest hidden yield, not the one with the sparse patch: most of its predictors are ordinary (B6) and its fluorescence is not. The binomial interval claims that a coverage is known to about one percentage point. The scatter between blocks says five, which is what about sixty independent cells would give, not four thousand. Errors within a block are alike, so the number of test cases is closer to the number of blocks than to the number of cells. The estimate is rough (sixteen blocks, predicted by four models), and its order of magnitude is the point.

# %% [markdown]
# ## B5. How large must a block be?
#
# Repeat the comparison for block sizes of 1 (the random scheme), 4, 8, 16 and 32 cells, for two methods: the linear quantile regression, and gradient-boosted quantile regression from scikit-learn (`HistGradientBoostingRegressor(loss="quantile")`, one model per level; only the 5 % and 95 % levels are fitted here). Folds: blocks assigned by `(row + 2 * column) % 4`; for a size of 32, the four quadrants.
#
# The size to choose can be read from the data before any blocked fit: compute the autocorrelation of the residuals of the random scheme (outcome minus the middle of the predictive distribution) between cells $h$ apart along a row, for $h = 1, 4, 8, 16$. Roberts et al. (2017) advise blocks larger than the range over which residuals are correlated.

# %%
def folds_of_size(size):
    if size == 1:
        return fold_random
    a, b = tab["i"].to_numpy() // size, tab["j"].to_numpy() // size
    return 2 * a + b if size == 32 else (a + 2 * b) % 4

def fit_gbm_interval(X_tr, y_tr, X_te):
    out = np.zeros((len(X_te), len(LEVELS)))
    for col, tau in ((0, LEVELS[0]), (-1, LEVELS[-1])):
        # >>> SOLUTION
        model = HistGradientBoostingRegressor(loss="quantile", quantile=tau, max_iter=60, learning_rate=0.1, max_depth=3, min_samples_leaf=20, random_state=0)
        out[:, col] = model.fit(X_tr, y_tr).predict(X_te)
        # === STUB
        #| out[:, col] = ...   # TODO: gradient-boosted quantile regression at level tau
        # <<< END
    out[:, 1:-1] = 0.5 * (out[:, [0]] + out[:, [-1]])        # placeholder for the inner levels, not scored
    return out

BLOCK_SIZES = (1, 4, 8, 16, 32)
results["b5"] = {"sizes": list(BLOCK_SIZES), "linear QR": {"coverage": [], "interval": []}, "boosted quantiles": {"coverage": [], "interval": []}}
print(f"{'block size':>10s} {'linear QR':>22s} {'boosted quantiles':>24s}")
for size in BLOCK_SIZES:
    fold = folds_of_size(size)
    row = []
    for name, fit, features in (("linear QR", fit_linear_qr, XL), ("boosted quantiles", fit_gbm_interval, X)):
        Q = pred["linear QR"]["random" if size == 1 else "blocked"] if name == "linear QR" and size in (1, 16) else cross_validate(fit, features, fold)
        cov, isc = empirical_coverage(Q[:, 0], Q[:, -1], y), interval_score(Q[:, 0], Q[:, -1], y, ALPHA)
        results["b5"][name]["coverage"].append(cov); results["b5"][name]["interval"].append(isc)
        row.append(f"coverage {cov:.3f}  IS {isc:.3f}")
    print(f"{size:10d}   {row[0]}   {row[1]}")

def lag_correlation(field, lag):
    """Correlation between the values of a 2-D field at cells `lag` apart along a row."""
    # >>> SOLUTION
    return float(np.corrcoef(field[:, :-lag].ravel(), field[:, lag:].ravel())[0, 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

LAGS = (1, 4, 8, 16)
results["b5"]["lags"] = list(LAGS)
results["b5"]["residual_autocorrelation"] = {}
for name in ("linear QR", "quantile forest"):
    Qr = pred[name]["random"]
    residual = (y - 0.5 * (Qr[:, 4] + Qr[:, 5])).reshape(N_SIDE, N_SIDE)
    results["b5"]["residual_autocorrelation"][name] = [lag_correlation(residual, lag) for lag in LAGS]
    print(f"residuals of the random scheme, {name:16s}: correlation at lags {LAGS}: {np.round(results['b5']['residual_autocorrelation'][name], 2)}")
log_yield = np.log(hidden["yield_"]).reshape(N_SIDE, N_SIDE)
results["b5"]["yield_autocorrelation"] = [lag_correlation(log_yield, lag) for lag in LAGS]
print(f"hidden log yield (known only here), correlation at the same lags: {np.round(results['b5']['yield_autocorrelation'], 2)}")

plt.figure(figsize=(5, 3))
for name in ("linear QR", "boosted quantiles"):
    plt.plot(BLOCK_SIZES, results["b5"][name]["coverage"], "o-", label=name)
plt.axhline(0.9, color="k", lw=0.6); plt.xscale("log", base=2); plt.xlabel("block size (cells)"); plt.ylabel("coverage of the 90 % interval"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** Blocks of four cells change nothing; blocks of sixteen change a great deal. Relate this to the residual autocorrelation. Why is the residual autocorrelation the quantity to look at, and not the autocorrelation of the target or of the predictors?

# %% [markdown] solution
# **Answer.** A cell in a block of four is at most two cells from a training cell, and at that distance the hidden yield is almost the same: the model has in effect seen it. A cell in the middle of a block of sixteen is eight cells from the nearest training cell, where the correlation of the hidden field has fallen markedly; in a quadrant of thirty-two most cells are further from any training cell than the field is correlated. The residuals of the random scheme are still correlated at a lag of eight cells and much less at sixteen, so blocks have to be at least of that order before held-out cells stop being predictable from their neighbours.
#
# A test is optimistic when the *errors* of held-out cases are dependent on the errors of training cases. Structure in the target that the predictors explain is not a problem: the model is supposed to use it, and it transfers. Structure in the predictors alone is not a problem either. What does not transfer is the part of the target that is smooth on the ground and absent from the predictors, and that part is what the residuals contain. Residual autocorrelation near zero at lag one would mean that a random split is adequate. The converse check has a caveat: a flexible model absorbs part of the hidden structure through smooth predictors, so its residuals look less correlated than the hidden field is (compare the forest with the linear model).

# %% [markdown]
# ## B6. The area of applicability
#
# Meyer & Pebesma (2021) ask, for every prediction location, whether the model has seen anything like it. In the space of the standardised predictors, each weighted by its importance in the model:
#
# - $d_k$: distance of the new point $k$ to its nearest training point;
# - $\bar d$: mean distance between pairs of training points;
# - **dissimilarity index** $\mathrm{DI}_k = d_k/\bar d$;
# - **threshold**: compute the DI of every training point with respect to the training points *in other cross-validation folds*; take the largest of these values that is not an outlier;
# - the **area of applicability** is where $\mathrm{DI} \le$ threshold.
#
# Implement the index. Then, for the blocked scheme: the share of cells outside the area, how much of the sparse patch is flagged, and coverage and interval score of each method inside and outside.
#
# **Choices made here, to be stated with any result.** (1) "Not an outlier" is taken as: not above the upper quartile plus 1.5 interquartile ranges of the training DI. The 0.95 quantile of the training DI, an alternative threshold, is reported beside it. (2) The weights are the impurity importances of a forest fitted on the training folds, scaled to a maximum of one, and the same area is used for all five methods. The area belongs to a model: strictly, each method needs its own importances.

# %%
def dissimilarity(X_tr, X_te, inner_fold, weights):
    """Returns (DI of the test points, threshold from the training points)."""
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    A, B = (X_tr - mu) / sd * weights, (X_te - mu) / sd * weights
    d_bar = pdist(A[np.random.default_rng(0).choice(len(A), 800, replace=False)]).mean()
    # >>> SOLUTION
    di_train = np.zeros(len(A))
    for k in np.unique(inner_fold):
        inside = inner_fold == k
        di_train[inside] = cKDTree(A[~inside]).query(A[inside])[0] / d_bar
    q1, q3 = np.quantile(di_train, [0.25, 0.75])
    threshold = di_train[di_train <= q3 + 1.5 * (q3 - q1)].max()
    di_test = cKDTree(A).query(B)[0] / d_bar
    # === STUB
    #| di_train = ...    # TODO: DI of each training point with respect to training points in other inner folds
    #| threshold = ...   # TODO: the largest DI of the training data that is not an outlier
    #| di_test = ...     # TODO: DI of the test points with respect to all training points
    # <<< END
    return di_test, float(threshold), float(np.quantile(di_train, 0.95))

def area_of_applicability(fold):
    """DI of every cell when its fold is held out; masks 'outside the area' for the two thresholds; the thresholds."""
    di, outside, outside_q95, thresholds = np.zeros(len(y)), np.zeros(len(y), bool), np.zeros(len(y), bool), []
    for k in range(4):
        a, b = fold != k, fold == k
        importances = grow_forest(X[a], y[a]).feature_importances_
        di[b], thr, thr_q95 = dissimilarity(X[a], X[b], fold[a], importances / importances.max())
        outside[b], outside_q95[b] = di[b] > thr, di[b] > thr_q95
        thresholds.append(thr)
    return di, outside, outside_q95, thresholds

patch = hidden["patch"]
results["b6"], aoa = {}, {}
for split, fold in SPLITS.items():
    aoa[split] = area_of_applicability(fold)
    _, out_s, out_q95, thresholds = aoa[split]
    results["b6"][split] = dict(threshold=float(np.mean(thresholds)), share_outside=float(out_s.mean()), patch_flagged=float(out_s[patch].mean()),
                                rest_flagged=float(out_s[~patch].mean()), share_outside_q95=float(out_q95.mean()),
                                patch_flagged_q95=float(out_q95[patch].mean()))
    print(f"{split:8s} mean threshold {np.mean(thresholds):.3f}; outside the area {out_s.mean():.3f} of all cells,"
          f" {out_s[patch].mean():.2f} of the patch, {out_s[~patch].mean():.3f} of the rest"
          f"   (0.95-quantile threshold: {out_q95.mean():.3f} of all cells, {out_q95[patch].mean():.2f} of the patch)")
di, outside = aoa["blocked"][0], aoa["blocked"][1]            # the rest of this part is about the blocked scheme
worst = results["b4"]["mixture network"]["worst_block"]
results["b6"]["worst_block_flagged"] = float(outside[block_id == worst].mean())
print(f"block {worst}, the worst-covered block of B4: {results['b6']['worst_block_flagged']:.3f} of its cells are outside the area")
results["b6"]["methods"] = {}
print(f"blocked scheme     {'inside: coverage   IS':>24s} {'outside: coverage   IS':>25s}")
for name in FIVE:
    Qb = pred[name]["blocked"]
    part = lambda m: (empirical_coverage(Qb[m, 0], Qb[m, -1], y[m]), interval_score(Qb[m, 0], Qb[m, -1], y[m], ALPHA))
    (ci, si), (co, so) = part(~outside), part(outside)
    results["b6"]["methods"][name] = dict(coverage_inside=ci, interval_inside=si, coverage_outside=co, interval_outside=so)
    print(f"   {name:17s} {ci:12.3f} {si:8.3f} {co:17.3f} {so:8.3f}")

fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
im = ax[0].imshow(di.reshape(N_SIDE, N_SIDE), cmap="magma"); ax[0].set_title("dissimilarity index, blocked scheme"); plt.colorbar(im, ax=ax[0], shrink=0.8)
miss = (y < pred["mixture network"]["blocked"][:, 0]) | (y > pred["mixture network"]["blocked"][:, -1])
ax[1].imshow(miss.reshape(N_SIDE, N_SIDE), cmap="gray_r"); ax[1].contour(outside.reshape(N_SIDE, N_SIDE), levels=[0.5], colors="C1", linewidths=1)
ax[1].set_title("misses of the mixture network; outline: outside the area")
for a in ax:
    a.set_xticks(np.arange(-0.5, N_SIDE, 16)); a.set_yticks(np.arange(-0.5, N_SIDE, 16)); a.set_xticklabels([]); a.set_yticklabels([]); a.grid(color="w", lw=0.4)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** What did the area of applicability catch, and what did it miss? Why can no index built from the predictors alone catch the second kind of failure? For your own flights: what are the "blocks", and which held-out unit would answer the question you will be asked about a learned retrieval?

# %% [markdown] solution
# **Answer.** It caught the sparse patch when the patch's block was held out: those cells have a combination of brightness, sunlit fraction and $F_0$ that no training cell has, the nearest training point is far, and the methods fail there almost completely. Under the random scheme the same cells are inside the area, because their neighbours are in the training data. The area is a property of a model *and* its training set, not of a place.
#
# It missed the rest. Inside the area, coverage under the blocked scheme is between 0.71 and 0.87, against 0.87 to 0.91 for all cells under the random scheme. Those cells have ordinary predictors; what differs is the hidden yield, which changes the target without changing the predictors. The worst-covered block of B4 is the example: 85 % of its cells are inside the area. A distance in predictor space measures how unusual the inputs are (*covariate shift*). A change of the relation between inputs and target (*concept shift*) leaves every such distance unchanged. Only held-out data from the new situation, with reference values, can reveal it. The index is a necessary check and not a sufficient one.
#
# On real flights the correlated units are nested: neighbouring pixels in a frame, frames in a strip, strips in a flight, flights on a day, days in a season, fields with one crop. A model validated on random pixels of one flight has been tested on its ability to interpolate within that flight: same illumination, same atmosphere, same calibration state, same canopy. The question usually asked is whether the retrieval works on the next flight, so the held-out unit is the flight (or the field, or the day), and the number of independent test cases is the number of such units, not the number of pixels. With four flights there are four.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
