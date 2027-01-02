# %% [markdown]
# # Lab 2.2 — From pixel uncertainty to plot uncertainty
#
# **Practice, 5 h.** Part A (about 3.5 h): an error field for $F$ with an independent, a spatially structured and a common component (A1); the variance of a plot mean, naive against correct (A2); the variogram from scratch (A3); block kriging of a plot mean (A4); why leave-one-out leaks on a map (A5); inducing points (A6); a check against scikit-learn (A7). Part B (about 1.5 h): plot-level uncertainty on your own orthomosaic, from the residual variogram plus the common calibration term (B1), and the band-depth map of your reference frames, kriged (B2).
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.2` marks it.
#
# All error sizes in Part A are **illustrative values**, chosen to connect with the budget of Week 1.6. They are not properties of your instrument. The fields are synthetic.

# %%
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, ndimage, optimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene, fld

rng = np.random.default_rng(22)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. An error field with three components
#
# The map $\hat F(s)$ of a mosaic differs from the truth by an error $e(s)$. In the vocabulary of Week 1.6, along the dimension "between pixels":
#
# | Component | Structure between pixels | Size per pixel | Where it comes from (illustrative) |
# |---|---|---|---|
# | $\varepsilon$ | independent | $\sigma_n = 0.30$ | shot and read noise: 0.73 per frame (Week 1.6), six frames per ground pixel |
# | $g$ | structured: $\sigma_s^2\,e^{-h/a}$, $a = 6$ pixels | $\sigma_s = 0.15$ | a band-specific error of 0.10 % per band that varies smoothly over the mosaic (flat-field residual, band-depth map): $0.001 \times \sqrt{A^2 + B^2} = 0.147$ |
# | $c$ | common | $\sigma_c = 0.03$ | the 2 % calibration scale, $0.02 \times F$ |
#
# $e(s) = \varepsilon(s) + g(s) + c$, the three parts independent of one another. The exponential covariance is the Matérn covariance with $\nu = 1/2$.
#
# Implement the covariance function and a sampler for the structured component on a $50 \times 50$ grid: build the covariance matrix of all 2500 pixels, take its Cholesky factor $L$ once, and use $g = Lz$ with $z$ standard normal (Week 2.1). Then assemble the total error.

# %%
SIG_N, SIG_S, RANGE_A, SIG_C = 0.30, 0.15, 6.0, 0.03
F_TRUE = 1.5
NG = 50                                           # the simulated mosaic is NG x NG pixels
U_PIXEL = float(np.sqrt(SIG_N**2 + SIG_S**2 + SIG_C**2))

def grid_coords(ny, nx):
    """Pixel-centre coordinates (row, column) of an ny x nx grid, as an (ny*nx, 2) array in row-major order."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.column_stack([yy.ravel(), xx.ravel()]).astype(float)

def distances(X, Y):
    """Euclidean distances between the rows of X and the rows of Y."""
    return np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=-1))

def cov_exponential(h, sill, a):
    """Exponential covariance: sill * exp(-h / a)."""
    # >>> SOLUTION
    return sill * np.exp(-np.asarray(h, float) / a)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cholesky_of_field(n, sill, a):
    """Lower Cholesky factor of the covariance matrix of the structured component on an n x n grid."""
    # >>> SOLUTION
    X = grid_coords(n, n)
    C = cov_exponential(distances(X, X), sill, a)
    return np.linalg.cholesky(C + 1e-10 * np.eye(n * n))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def simulate_errors(chol, n_fields, rng):
    """Return (total error, structured part), each of shape (n_fields, n, n)."""
    # >>> SOLUTION
    n = int(round(np.sqrt(chol.shape[0])))
    g = (chol @ rng.standard_normal((chol.shape[0], n_fields))).T.reshape(n_fields, n, n)
    eps = SIG_N * rng.standard_normal(g.shape)
    c = SIG_C * rng.standard_normal((n_fields, 1, 1))
    return eps + g + c, g
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

CHOL = cholesky_of_field(NG, SIG_S**2, RANGE_A)
N_FIELDS = 2000
E_FIELDS, G_FIELDS = simulate_errors(CHOL, N_FIELDS, rng)

def empirical_corr(fields, lag):
    """Correlation, over realisations and rows, between the pixels of column 10 and those `lag` columns to the right."""
    return float(np.corrcoef(fields[:, :, 10].ravel(), fields[:, :, 10 + lag].ravel())[0, 1])

results["a1"] = dict(u_pixel=U_PIXEL, sd_pixel=float(E_FIELDS.std()), sd_structured=float(G_FIELDS.std()), corr={})
print(f"per-pixel standard deviation: simulated {E_FIELDS.std():.4f}, expected {U_PIXEL:.4f} ({100 * U_PIXEL / F_TRUE:.0f} % of F)")
print(f"{'lag':>4s} {'corr of g':>10s} {'theory':>8s} {'corr of e':>10s} {'theory':>8s}")
for lag in (1, 6, 30):
    th_g = np.exp(-lag / RANGE_A)
    th_e = (SIG_S**2 * th_g + SIG_C**2) / U_PIXEL**2
    results["a1"]["corr"][str(lag)] = dict(g=empirical_corr(G_FIELDS, lag), g_theory=float(th_g), e=empirical_corr(E_FIELDS, lag), e_theory=float(th_e))
    print(f"{lag:4d} {empirical_corr(G_FIELDS, lag):10.3f} {th_g:8.3f} {empirical_corr(E_FIELDS, lag):10.3f} {th_e:8.3f}")

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, img, title in zip(axes, (E_FIELDS[0] - G_FIELDS[0], G_FIELDS[0], E_FIELDS[0]), ("noise + common", "structured", "total error")):
    ax.imshow(img, vmin=-0.8, vmax=0.8, cmap="RdBu_r"); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
plt.show()

# %% [markdown]
# **Stop and explain.** In the picture of the total error the structured component is hard to see, and the common component cannot be seen at all. The correlation between two neighbouring pixels of the total error is below 0.2. Why is that no reason to treat the pixels as independent when averaging?

# %% [markdown] solution
# **Answer.** The correlation between two pixels measures the shared part of the variance of *one pixel*, and there the independent noise dominates: $0.09$ of $0.113$. Averaging changes the proportions. The noise variance is divided by the number of pixels, the structured variance by a much smaller number, the common variance by one. A component that is 20 % of the variance of a pixel (structured) or 0.8 % (common) is therefore most of the variance of a mean over a few hundred pixels. Weak correlation between pairs and strong correlation of the aggregate are the same fact seen at two scales: there are $N(N - 1)$ pairs and only $N$ variances.

# %% [markdown]
# ## A2. The variance of a plot mean
#
# The notes derive, for any errors with covariance matrix $C$,
#
# $$\mathbb V[\bar e] = \frac{1}{N^2}\sum_i\sum_j C_{ij},$$
#
# and for the three components
#
# $$\mathbb V[\bar e] = \frac{\sigma_n^2}{N} + \sigma_s^2\,\bar\rho + \sigma_c^2, \qquad \bar\rho = \frac{1}{N^2}\sum_i\sum_j \rho(h_{ij}) .$$
#
# $1/\bar\rho$ is the effective number of independent samples of the structured component in the plot.
#
# Implement:
# 1. `var_of_mean(C)`: the double sum, for any covariance matrix;
# 2. `mean_correlation(n, a)`: $\bar\rho$ for an $n \times n$ plot and the exponential correlation. Do it without building the $n^2 \times n^2$ matrix: the lag $(\Delta y, \Delta x)$ occurs $(n - |\Delta y|)(n - |\Delta x|)$ times among the ordered pairs;
# 3. `plot_budget(n)`: the three contributions, the correct standard uncertainty of the plot mean and the naive one, $u_\text{pixel}/\sqrt N$.
#
# Then verify the result against the simulated fields, for plots of $5 \times 5$ to $50 \times 50$ pixels: cut every field into non-overlapping plots and take the root mean square of the plot-mean errors.

# %%
def var_of_mean(C):
    """Variance of the plain mean of variables with covariance matrix C."""
    # >>> SOLUTION
    return float(np.mean(C))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mean_correlation(n, a):
    """Mean of exp(-h/a) over all ordered pairs of pixels (i = j included) of an n x n plot."""
    # >>> SOLUTION
    d = np.arange(-(n - 1), n)
    count = n - np.abs(d)
    h = np.hypot(d[:, None], d[None, :])
    return float((count[:, None] * count[None, :] * np.exp(-h / a)).sum() / n**4)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def plot_budget(n, sig_n=SIG_N, sig_s=SIG_S, a=RANGE_A, sig_c=SIG_C):
    """Standard uncertainty of the mean of an n x n plot, by component, correct and naive."""
    # >>> SOLUTION
    N = n * n
    rho_bar = mean_correlation(n, a)
    u_ind, u_str, u_com = sig_n / n, sig_s * np.sqrt(rho_bar), sig_c
    correct = np.sqrt(u_ind**2 + u_str**2 + u_com**2)
    naive = np.sqrt(sig_n**2 + sig_s**2 + sig_c**2) / n
    # === STUB
    #| N = n * n
    #| rho_bar = ...   # TODO
    #| u_ind, u_str, u_com = ...   # TODO: the three contributions to the standard uncertainty of the mean
    #| correct = ...   # TODO
    #| naive = ...     # TODO: per-pixel standard uncertainty over sqrt(N)
    # <<< END
    return dict(N=N, rho_bar=float(rho_bar), n_eff_structured=float(1 / rho_bar), independent=float(u_ind), structured=float(u_str),
                common=float(u_com), correct=float(correct), naive=float(naive), ratio=float(correct / naive),
                n_eff_total=float((naive / correct) ** 2 * N))

def block_means(fields, n):
    """Means over the non-overlapping n x n plots of each field: shape (n_fields, k, k)."""
    k = fields.shape[-1] // n
    return fields[:, :k * n, :k * n].reshape(len(fields), k, n, k, n).mean(axis=(2, 4))

# the two routes to the same number, on a plot small enough for the full matrix
X10 = grid_coords(10, 10)
C10 = SIG_N**2 * np.eye(100) + cov_exponential(distances(X10, X10), SIG_S**2, RANGE_A) + SIG_C**2
results["a2"] = dict(double_sum_10=var_of_mean(C10), budget_10=plot_budget(10)["correct"] ** 2, plots={})
print(f"10 x 10 plot: double sum over the 100 x 100 matrix {var_of_mean(C10):.6f}, three-term formula {plot_budget(10)['correct'] ** 2:.6f}")

print(f"\n{'plot':>7s} {'N':>5s} {'rho_bar':>8s} {'1/rho_bar':>9s} {'indep.':>7s} {'struct.':>8s} {'common':>7s} {'correct':>8s} {'simulated':>9s} {'naive':>7s} {'ratio':>6s}")
for n in (5, 10, 20, 30, 50):
    b = plot_budget(n)
    b["simulated"] = float(np.sqrt(np.mean(block_means(E_FIELDS, n) ** 2)))
    results["a2"]["plots"][str(n)] = b
    print(f"{n:3d}x{n:<3d} {b['N']:5d} {b['rho_bar']:8.3f} {b['n_eff_structured']:9.1f} {b['independent']:7.4f} {b['structured']:8.4f} {b['common']:7.3f}"
          f" {b['correct']:8.4f} {b['simulated']:9.4f} {b['naive']:7.4f} {b['ratio']:6.2f}")

# >>> SOLUTION
n_cross = next(n for n in range(2, 400) if SIG_S**2 * mean_correlation(n, RANGE_A) < SIG_C**2)
# === STUB
#| n_cross = ...   # TODO: smallest n for which the common term exceeds the structured term of the plot mean
# <<< END
results["a2"]["n_cross"] = int(n_cross)
results["a2"]["corr_area"] = float(2 * np.pi * RANGE_A**2)
print(f"\nthe common term is the largest contribution from {n_cross} x {n_cross} pixels upwards")
print(f"correlation area 2 pi a^2 = {2 * np.pi * RANGE_A**2:.0f} pixels; N / (2 pi a^2) for the 50 x 50 plot = {2500 / (2 * np.pi * RANGE_A**2):.1f}"
      f" against 1/rho_bar = {1 / mean_correlation(50, RANGE_A):.1f}")

# %% [markdown]
# **Stop and explain.** The naive rule is wrong by a factor of 2 for the smallest plot and 7 for the largest. Why does it get worse as the plot grows? For each of the three components, name one thing that would reduce its contribution to a plot mean.

# %% [markdown] solution
# **Answer.** The naive rule divides all of the per-pixel variance by $N$. Only the independent part deserves that. The structured part is divided by $1/\bar\rho$, which is 1.5 for a $5 \times 5$ plot (the plot is smaller than the correlation length, so the whole plot shares nearly one draw) and 15 for $50 \times 50$, roughly the number of correlation areas $2\pi a^2$ that fit into the plot. The common part is not divided at all. As $N$ grows the naive figure keeps falling as $1/\sqrt N$ while the true one approaches the floor $\sigma_c = 0.03$, so their ratio grows without limit.
#
# What reduces each: independent noise, more pixels or more frames; the structured component, a plot that is large compared with its range, or several passes in which the pattern falls differently on the ground, or removing its cause (a better flat field or band-depth map); the common component, nothing that is done within the flight. It is reduced by a better calibration chain or cancelled by a design in which it drops out, such as a ratio of two plots of the same flight or a reference in the scene (Week 1.7).

# %% [markdown]
# ## A3. The variogram, from scratch
#
# From one map the covariance function is not available directly: the mean is unknown. The **semivariogram**
#
# $$\gamma(h) = \tfrac12\,\mathbb E\big[(Z(s + h) - Z(s))^2\big]$$
#
# uses differences only. For a stationary field $\gamma(h) = C(0) - C(h)$ (notes, Result 2). For the error model of A1, for $h > 0$: $\gamma(h) = \sigma_n^2 + \sigma_s^2\,(1 - e^{-h/a})$: **nugget** $\sigma_n^2$, **partial sill** $\sigma_s^2$, range parameter $a$.
#
# Implement:
# 1. `empirical_variogram(z, max_lag)`: Matheron's estimator on a regular grid. For every lag vector $(\Delta y, \Delta x)$ with $\Delta x \ge 0$ (and $\Delta y > 0$ when $\Delta x = 0$, so that each pair is counted once), form the squared differences of all pixel pairs separated by it. Pool lag vectors into distance bins of width one pixel, bin $k$ holding the lags with $|h|$ rounded to $k$, for $k = 1 \dots$ `max_lag`. Return the mean distance of each bin, $\hat\gamma$, and the number of pairs;
# 2. `variogram_model(h, nugget, psill, a)`;
# 3. `fit_variogram(h, gamma, npairs, a_max)`: weighted least squares with standard deviations proportional to $\gamma/\sqrt{N(h)}$, all parameters non-negative and $0.3 \le a \le a_\text{max}$.

# %%
def empirical_variogram(z, max_lag):
    """Matheron estimator on a grid: returns (mean lag distance, semivariance, number of pairs) for bins 1..max_lag."""
    # >>> SOLUTION
    ny, nx = z.shape
    num, cnt, dist_sum = np.zeros(max_lag + 1), np.zeros(max_lag + 1), np.zeros(max_lag + 1)
    for dy in range(-max_lag, max_lag + 1):
        for dx in range(0, max_lag + 1):
            if dx == 0 and dy <= 0:
                continue
            h = np.hypot(dx, dy)
            k = int(round(h))
            if k > max_lag:
                continue
            a = z[max(dy, 0):ny + min(dy, 0), dx:]
            b = z[max(-dy, 0):ny + min(-dy, 0), :nx - dx]
            d2 = (a - b) ** 2
            num[k] += d2.sum(); cnt[k] += d2.size; dist_sum[k] += h * d2.size
    return dist_sum[1:] / cnt[1:], 0.5 * num[1:] / cnt[1:], cnt[1:]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def variogram_model(h, nugget, psill, a):
    # >>> SOLUTION
    return nugget + psill * (1 - np.exp(-np.asarray(h, float) / a))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_variogram(h, gamma, npairs, a_max=100.0):
    """Weighted least-squares fit of the nugget-plus-exponential model. Returns (nugget, psill, a)."""
    # >>> SOLUTION
    p0 = [0.8 * gamma[0], max(gamma[-1] - gamma[0], 1e-3 * gamma[-1]), min(5.0, 0.5 * a_max)]
    p, _ = optimize.curve_fit(variogram_model, h, gamma, p0=p0, sigma=gamma / np.sqrt(npairs),
                              bounds=([0.0, 0.0, 0.3], [np.inf, np.inf, a_max]))
    return p
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

MAX_LAG = 20
N_VARIO = 200
gammas, fits = [], []
for k in range(N_VARIO):
    h_emp, g_emp, n_emp = empirical_variogram(E_FIELDS[k], MAX_LAG)
    gammas.append(g_emp)
    fits.append(fit_variogram(h_emp, g_emp, n_emp))
gammas, fits = np.array(gammas), np.array(fits)
gamma_theory = variogram_model(h_emp, SIG_N**2, SIG_S**2, RANGE_A)
shifted = empirical_variogram(E_FIELDS[0] + 10.0, MAX_LAG)[1]
sample_var = E_FIELDS[:N_VARIO].reshape(N_VARIO, -1).var(axis=1, ddof=1)
expected_sample_var = SIG_N**2 + SIG_S**2 * (1 - mean_correlation(NG, RANGE_A)) * NG**2 / (NG**2 - 1)

results["a3"] = dict(
    h=h_emp.tolist(), gamma_mean=gammas.mean(axis=0).tolist(), gamma_theory=gamma_theory.tolist(),
    max_dev=float(np.max(np.abs(gammas.mean(axis=0) - gamma_theory))),
    shift_invariance=float(np.max(np.abs(shifted - gammas[0]))),
    first_fit=fits[0].tolist(), median_fit=np.median(fits, axis=0).tolist(),
    q25_fit=np.quantile(fits, 0.25, axis=0).tolist(), q75_fit=np.quantile(fits, 0.75, axis=0).tolist(),
    sill_true=SIG_N**2 + SIG_S**2, point_variance_true=U_PIXEL**2,
    sample_var_mean=float(sample_var.mean()), sample_var_expected=float(expected_sample_var))
a = results["a3"]
print(f"variogram averaged over {N_VARIO} fields against nugget + sill (1 - exp(-h/a)): largest deviation {a['max_dev']:.5f}")
print(f"adding 10 to a field changes its variogram by at most {a['shift_invariance']:.1e}")
print(f"{'':22s} {'nugget':>8s} {'psill':>8s} {'a':>6s}")
print(f"{'truth':22s} {SIG_N**2:8.4f} {SIG_S**2:8.4f} {RANGE_A:6.2f}")
print(f"{'fit to field 0':22s} {fits[0][0]:8.4f} {fits[0][1]:8.4f} {fits[0][2]:6.2f}")
print(f"{'median of 200 fits':22s} {a['median_fit'][0]:8.4f} {a['median_fit'][1]:8.4f} {a['median_fit'][2]:6.2f}")
print(f"{'quartiles':22s} {a['q25_fit'][0]:8.4f} {a['q25_fit'][1]:8.4f} {a['q25_fit'][2]:6.2f}")
print(f"{'':22s} {a['q75_fit'][0]:8.4f} {a['q75_fit'][1]:8.4f} {a['q75_fit'][2]:6.2f}")
print(f"variance of one pixel {U_PIXEL**2:.4f}; sill of the variogram {a['sill_true']:.4f}; mean sample variance of a field {a['sample_var_mean']:.4f}"
      f" (expected {a['sample_var_expected']:.4f})")

plt.figure(figsize=(5.5, 3.2))
plt.plot(h_emp, gammas[0], "o", ms=3, label="field 0")
plt.plot(h_emp, gammas.mean(axis=0), "k.", label="mean of 200 fields")
plt.plot(h_emp, gamma_theory, "k-", lw=0.8, label="theory")
plt.plot(h_emp, variogram_model(h_emp, *fits[0]), "C0--", lw=0.8, label="fit to field 0")
plt.axhline(U_PIXEL**2, color="C3", lw=0.6); plt.ylim(0.08, 0.125)
plt.xlabel("lag (pixels)"); plt.ylabel("semivariance"); plt.legend(fontsize=7); plt.show()

# %% [markdown]
# **From the variogram to the plot.** Use the model fitted to *one* field to compute the standard uncertainty of the mean of a $20 \times 20$ plot, first from the variogram alone, then with the common term added from the calibration budget. Do it for each of the 200 fields to see how much the answer depends on which field you happened to get.

# %%
def u_plot_from_variogram(n, nugget, psill, a, u_common=0.0):
    """Standard uncertainty of the mean of an n x n plot from a fitted variogram, plus a common term."""
    # >>> SOLUTION
    return float(np.sqrt(nugget / n**2 + psill * mean_correlation(n, a) + u_common**2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

u20 = np.array([u_plot_from_variogram(20, *p) for p in fits])
u20_c = np.array([u_plot_from_variogram(20, *p, u_common=SIG_C) for p in fits])
b20 = plot_budget(20)
results["a3"]["plot20"] = dict(true_without_common=float(np.hypot(b20["independent"], b20["structured"])), true_with_common=b20["correct"],
                               first=float(u20[0]), first_with_common=float(u20_c[0]), median=float(np.median(u20)),
                               q05=float(np.quantile(u20, 0.05)), q95=float(np.quantile(u20, 0.95)), naive=b20["naive"])
p = results["a3"]["plot20"]
print(f"20 x 20 plot, variogram only: field 0 gives {p['first']:.4f}; median over fields {p['median']:.4f}, 5 % to 95 % range {p['q05']:.4f} to {p['q95']:.4f};"
      f" truth {p['true_without_common']:.4f}")
print(f"with the common term: field 0 gives {p['first_with_common']:.4f}; truth {p['true_with_common']:.4f}; naive {p['naive']:.4f}")

# %% [markdown]
# **Stop and explain.** (a) The common component is present in every field. Where is it in the variogram? (b) The sample variance of a field is below the sill, on average. Why, and what does the difference equal? (c) One field gives the plot-level uncertainty only to within a wide factor. What limits it?

# %% [markdown] solution
# **Answer.** (a) Nowhere. Within one field the common error is a constant, and a constant cancels in every difference $Z(s + h) - Z(s)$: adding 10 to the field leaves the variogram unchanged to rounding. The sill is $\sigma_n^2 + \sigma_s^2 = 0.1125$, not the variance of a pixel, $0.1134$. No analysis of one map can detect an error that all its pixels share. It has to be added from the calibration budget.
#
# (b) The sample variance measures scatter about the field's own mean, and that mean has absorbed the common error and the field-average of the structured component. Its expectation is the average of $\gamma$ over all pairs of pixels in the field, $C(0) - \bar C$: the point variance minus the variance of the field mean. The difference is exactly the quantity this lab is after, at the scale of the whole field.
#
# (c) The number of independent patches of the structured component in the field: $2500/(2\pi a^2) \approx 11$. The partial sill is a variance estimated from about that many values, and the range is estimated from the curvature of a variogram whose structured part is a quarter of its nugget. More pixels at the same extent do not help; a larger extent does.

# %% [markdown]
# ## A4. The plot mean when the plot is not fully observed
#
# **A change of role.** In A1 to A3 the correlated field was an *error* and the plot was fully observed. Now take the correlated field to be *signal*: the fluorescence of the canopy varies within the plot, $Z(s) = \mu + g(s)$ with the same covariance as before, and each usable pixel gives $y = Z(s) + \varepsilon$ with independent noise $\sigma_n$. The target is the mean of $Z$ over **all** 400 pixels of a $20 \times 20$ plot, but only some pixels are usable. The mathematics is the same; the meaning is opposite. A map cannot tell you which of the two a correlated pattern is. Only the effects table can.
#
# The GP posterior of the plot mean $T = \frac{1}{|B|}\sum_{b \in B} Z(s_b)$ (notes, Result 3; "block kriging") is normal with
#
# $$\mathbb E[T \mid \mathbf y] = \mathbf w^\top\mathbf y, \quad \mathbf w = (K_{oo} + \sigma_n^2 I)^{-1}\bar{\mathbf k}, \qquad \mathbb V[T \mid \mathbf y] = \bar k_{BB} - \bar{\mathbf k}^\top(K_{oo} + \sigma_n^2I)^{-1}\bar{\mathbf k},$$
#
# where $\bar{\mathbf k}$ is the covariance of each observation with the block mean (the row mean of $K_{oB}$) and $\bar k_{BB}$ the mean of $K_{BB}$. The unknown mean $\mu$ gets a prior $\mathcal N(0, b^2)$ with $b = 10$, which adds $b^2$ to every covariance; for large $b$ this is ordinary kriging and the weights sum to one.
#
# Any other linear estimator $\mathbf w^\top\mathbf y$ with $\sum w_i = 1$ has error variance
#
# $$\mathbb V[\mathbf w^\top\mathbf y - T] = \mathbf w^\top(K_{oo} + \sigma_n^2I)\mathbf w - 2\,\mathbf w^\top\bar{\mathbf k} + \bar k_{BB},$$
#
# in which $b^2$ cancels. Implement both, then compare the simple average of the usable pixels with block kriging for two masks: a random 40 % of the pixels, and a plot whose first 8 of 20 columns are missing (shadow of a neighbouring row).

# %%
MEAN_VAR = 10.0**2       # prior variance of the unknown plot mean level; large = ordinary kriging

def block_kriging(Xo, Xb, noise_var, sill=SIG_S**2, a=RANGE_A, mean_var=MEAN_VAR):
    """Weights and posterior variance of the mean of the field over the block Xb, from noisy observations at Xo."""
    # >>> SOLUTION
    Koo = cov_exponential(distances(Xo, Xo), sill, a) + mean_var + noise_var * np.eye(len(Xo))
    k_bar = (cov_exponential(distances(Xo, Xb), sill, a) + mean_var).mean(axis=1)
    k_bb = float((cov_exponential(distances(Xb, Xb), sill, a) + mean_var).mean())
    w = np.linalg.solve(Koo, k_bar)
    return w, float(k_bb - w @ k_bar)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def error_variance(w, Xo, Xb, noise_var, sill=SIG_S**2, a=RANGE_A):
    """Variance of w @ y minus the block mean, for weights that sum to one."""
    # >>> SOLUTION
    Koo = cov_exponential(distances(Xo, Xo), sill, a) + noise_var * np.eye(len(Xo))
    k_bar = cov_exponential(distances(Xo, Xb), sill, a).mean(axis=1)
    k_bb = cov_exponential(distances(Xb, Xb), sill, a).mean()
    return float(w @ Koo @ w - 2 * w @ k_bar + k_bb)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

NP = 20
XB = grid_coords(NP, NP)
CHOL_P = cholesky_of_field(NP, SIG_S**2, RANGE_A)
N_REP = 4000
Z_REP = F_TRUE + (CHOL_P @ rng.standard_normal((NP * NP, N_REP))).T          # (N_REP, 400): the true field of each replicate plot
Y_REP = Z_REP + SIG_N * rng.standard_normal(Z_REP.shape)
T_REP = Z_REP.mean(axis=1)                                                   # the target: the mean of the field over the whole plot
masks = {"random 40 %": rng.random(NP * NP) < 0.4, "8 of 20 columns missing": XB[:, 1] >= 8, "all pixels": np.ones(NP * NP, bool)}

results["a4"] = {}
print(f"{'':25s} {'n':>4s} {'simple: rmse':>13s} {'formula':>8s} {'naive se':>9s} {'cover':>6s} {'kriging: rmse':>14s} {'post. sd':>9s} {'cover':>6s}")
for name, mask in masks.items():
    Xo, Y = XB[mask], Y_REP[:, mask]
    n_obs = int(mask.sum())
    # >>> SOLUTION
    w_k, v_k = block_kriging(Xo, XB, SIG_N**2)
    w_s = np.full(n_obs, 1 / n_obs)
    est_s, est_k = Y @ w_s, Y @ w_k
    se_naive = Y.std(axis=1, ddof=1) / np.sqrt(n_obs)
    sd_simple_formula = np.sqrt(error_variance(w_s, Xo, XB, SIG_N**2))
    # === STUB
    #| w_k, v_k = ...             # TODO: kriging weights and posterior variance
    #| w_s = ...                  # TODO: weights of the simple average
    #| est_s, est_k = ...         # TODO: both estimates for every replicate (rows of Y)
    #| se_naive = ...             # TODO: sample standard deviation of the usable pixels over sqrt(n), per replicate
    #| sd_simple_formula = ...    # TODO: the true standard deviation of the simple average's error, from error_variance
    # <<< END
    row = dict(n_obs=n_obs, sum_w=float(w_k.sum()),
               rmse_simple=float(np.sqrt(np.mean((est_s - T_REP) ** 2))), sd_simple_formula=float(sd_simple_formula),
               se_naive=float(np.mean(se_naive)), cover_naive=float(np.mean(np.abs(est_s - T_REP) < 1.959964 * se_naive)),
               rmse_kriging=float(np.sqrt(np.mean((est_k - T_REP) ** 2))), sd_kriging=float(np.sqrt(v_k)),
               cover_kriging=float(np.mean(np.abs(est_k - T_REP) < 1.959964 * np.sqrt(v_k))))
    results["a4"][name] = row
    print(f"{name:25s} {n_obs:4d} {row['rmse_simple']:13.4f} {row['sd_simple_formula']:8.4f} {row['se_naive']:9.4f} {row['cover_naive']:6.3f}"
          f" {row['rmse_kriging']:14.4f} {row['sd_kriging']:9.4f} {row['cover_kriging']:6.3f}")

w_strip = block_kriging(XB[masks["8 of 20 columns missing"]], XB, SIG_N**2)[0].reshape(NP, 12)
results["a4"]["weight_ratio_edge_to_far"] = float(w_strip[:, 0].mean() / w_strip[:, -1].mean())
print(f"strip mask: kriging weight of a pixel next to the gap is {results['a4']['weight_ratio_edge_to_far']:.1f} times that of a pixel at the far edge")

# %% [markdown]
# **Stop and explain.** With a random 40 % of the pixels the naive standard error $s/\sqrt n$ is about right, although the field is correlated. With a strip missing it is wrong by a factor of two. In A2 correlation made the naive figure wrong by a factor of five. Reconcile the three.

# %% [markdown] solution
# **Answer.** The question is always: what is the error of the estimate, and how is *that* correlated? In A2 the correlated field was the error itself, every pixel carried it, and its plot mean went straight into the result. Here the correlated field is the thing being measured. The simple average of the usable pixels errs by the mean noise, plus the difference between the field's mean over the usable pixels and its mean over the plot. For a random subset that difference is the sampling error of a random sample from a fixed population: averaged over the draw of the subset its variance is $S^2(1/n - 1/N)$ whatever the spatial correlation, so $s/\sqrt n$ is about right. For a clustered subset it is not: the missing strip is a region the sample says little about, the difference between the two means has a standard deviation of 0.035, and $s$, computed inside the observed region, knows nothing of it.
#
# Kriging gives more weight to the pixels next to the gap, because they are the ones informative about it, and its posterior variance contains the part of the gap that nothing observed can predict. The gain in accuracy is modest (12 %). The gain in honesty is the point: its interval covers 95 %, the naive one 69 %. With all pixels usable the two estimators coincide, nothing of the field is left unsampled, and the error is the mean noise alone, $0.30/20 = 0.015$; $s/\sqrt n$ is then slightly too large, because $s$ contains the field's real variation, which is no error of this plot's mean.
#
# None of this touches errors of $\hat F$ that are correlated between pixels: those are added afterwards, as in A2.

# %% [markdown]
# ## A5. Why leave-one-out leaks
#
# Week 1.10 used leave-one-out to score models and warned that it assumes independent observations. Here is what goes wrong on a map.
#
# One data set, two readings. Every pixel of the $20 \times 20$ plot is measured: $y(s) = \mu + g(s) + \varepsilon(s) + c$, with $g$, $\varepsilon$ and $c$ as in A1.
#
# - **Reading S** (A4): $g$ is the canopy. The truth at a pixel is $\mu + g(s)$.
# - **Reading E** (A1 to A3): $g$ is an error of the instrument. The truth is $\mu$ at every pixel.
#
# Two predictors of a pixel from the other 399: their plain mean, and kriging with the covariance of $g$. Three scores for each: the leave-one-out error against the held-out *reading*, which is all that real data offer, and the error against the truth under each reading, which only a simulation can show.
#
# For a Gaussian model with data covariance $K_y$ and precision $P = K_y^{-1}$, all $N$ leave-one-out predictions follow from one inverse (notes, Result 4):
#
# $$\mathbb E[y_i \mid \mathbf y_{-i}] = y_i - \frac{[P\mathbf y]_i}{P_{ii}}, \qquad \mathbb V[y_i \mid \mathbf y_{-i}] = \frac{1}{P_{ii}} .$$
#
# Implement it. Then implement the **buffered** version for one pixel: predict $y_i$ from the pixels farther than a radius $r$ from it.

# %%
KY = cov_exponential(distances(XB, XB), SIG_S**2, RANGE_A) + MEAN_VAR + SIG_N**2 * np.eye(NP * NP)

def loo_gp(Ky, Y):
    """Leave-one-out predictive means (one row per replicate, as Y) and variances (one per pixel) under the data covariance Ky."""
    # >>> SOLUTION
    P = np.linalg.inv(Ky)
    var = 1 / np.diag(P)
    return Y - (Y @ P) * var, var
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def buffered_variance(i, radius, X, Ky):
    """Predictive variance of the reading at pixel i from the pixels farther than `radius` from it, and their number."""
    # >>> SOLUTION
    far = distances(X[i:i + 1], X)[0] > radius
    k = Ky[i, far]
    return float(Ky[i, i] - k @ np.linalg.solve(Ky[np.ix_(far, far)], k)), int(far.sum())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng_a5 = np.random.default_rng(225)
Y5 = Y_REP + SIG_C * rng_a5.standard_normal((N_REP, 1))          # the readings: canopy or error g, noise, and the common error
pred_mean = (Y5.sum(axis=1, keepdims=True) - Y5) / (NP * NP - 1)  # plain mean of the other 399 pixels
pred_krig, loo_var = loo_gp(KY, Y5)
rms = lambda d: float(np.sqrt(np.mean(d**2)))

results["a5"] = {}
print(f"{'predictor':22s} {'LOO (held-out reading)':>23s} {'truth, reading S':>17s} {'truth, reading E':>17s}")
for name, pred in (("mean of the others", pred_mean), ("kriging", pred_krig)):
    row = dict(loo=rms(pred - Y5), truth_signal=rms(pred - Z_REP), truth_error=rms(pred - F_TRUE))
    results["a5"][name] = row
    print(f"{name:22s} {row['loo']:23.4f} {row['truth_signal']:17.4f} {row['truth_error']:17.4f}")
results["a5"]["loo_sd_formula"] = float(np.sqrt(loo_var.mean()))
results["a5"]["loo_apparent_map_error"] = float(np.sqrt(loo_var.mean() - SIG_N**2))
print(f"kriging: root mean 1/P_ii = {results['a5']['loo_sd_formula']:.4f}; after subtracting the noise, sqrt(LOO^2 - sigma_n^2) ="
      f" {results['a5']['loo_apparent_map_error']:.4f}")

I0 = (NP // 2) * NP + NP // 2                                     # the pixel at (10, 10)
results["a5"]["buffer"] = {}
print(f"\npixel (10, 10) predicted from the pixels farther than r:")
print(f"{'r':>5s} {'pixels used':>12s} {'sd of the prediction error':>27s} {'excess over the noise':>22s}")
for radius in (0.0, 1.5, 3.0, 6.0, 9.0, 12.0):
    v, n_used = buffered_variance(I0, radius, XB, KY)
    results["a5"]["buffer"][str(radius)] = dict(n=n_used, sd=float(np.sqrt(v)), excess=float(np.sqrt(v - SIG_N**2)))
    print(f"{radius:5.1f} {n_used:12d} {np.sqrt(v):27.4f} {np.sqrt(v - SIG_N**2):22.4f}")
results["a5"]["loo_var_centre"] = float(loo_var[I0])
print(f"r = 0 is leave-one-out: 1/P_ii at that pixel gives {np.sqrt(loo_var[I0]):.4f}. A pixel of another plot: sqrt(sigma_n^2 + sigma_s^2) ="
      f" {np.hypot(SIG_N, SIG_S):.4f}, excess {SIG_S:.2f}, if the mean is known")

# %% [markdown]
# **Stop and explain.** (a) Leave-one-out prefers kriging to the plain mean. Under which reading is that the right choice, and what does it cost under the other? (b) The leave-one-out error of kriging, after subtracting the noise, suggests that the map is good to 0.09. Which question does that number answer, and which two does it not? (c) What would you leave out instead?

# %% [markdown] solution
# **Answer.** (a) Under reading S kriging is right: it follows the canopy, and its error against the truth is 0.09 where the plain mean's is 0.14. Under reading E the same kriged map follows the *error*: it reproduces much of $g$ at every pixel and is off by 0.13 against the truth, while the plain mean, which averages $g$ away as far as the plot allows, is off by 0.08. That figure is the plot-mean uncertainty of A2. The leave-one-out scores are the same numbers in both readings, because they are computed from the readings alone. Leave-one-out ranks predictors by how well they reproduce a held-out reading, and a held-out reading shares the structured error with its neighbours and the common error with everything. The better a predictor tracks the structure, the better its score, whether the structure is signal or error.
#
# (b) It answers: how well is a pixel predicted when every neighbour at one pixel's distance is available, for a map made with the same instrument in the same flight. It does not answer how good the map is against the truth if the structure is error (0.13, half as much again), and it does not answer how well the model predicts where there are no data nearby: with a buffer of one range parameter (6 pixels) the excess over the noise is 0.13, and with two it is 0.16, more than the 0.15 of the field itself, because the plot mean now has to be estimated from 25 distant pixels. Most of the skill that leave-one-out reports is interpolation between neighbours. The common error is invisible to every one of these schemes.
#
# (c) What is left out must match what the prediction will be used for. To fill single gaps in this map: leave-one-out is the right test. To predict a plot that was not measured: leave out whole plots, with a buffer of a few range parameters. To claim accuracy against the truth: hold out nothing of the map at all, and compare with an independent reference (another instrument, another flight), because every pixel of the map shares its errors. A quick diagnostic: repeat the validation with a buffer around the held-out pixel. If the error grows with the buffer, the neighbours were carrying the prediction.

# %% [markdown]
# ## A6. Inducing points: a GP for more pixels than a Cholesky can take
#
# Exact GP regression costs $N^3$ operations. The $50 \times 50$ mosaic ($N = 2500$) is near the comfortable limit; one frame of a camera is far beyond it. An **inducing-point** approximation (notes, Result 5) summarises the field by its values $\mathbf u$ at $M \ll N$ chosen locations. With $Q_{ff} = K_{fu}K_{uu}^{-1}K_{uf}$, the variational posterior of Titsias gives a lower bound on the log marginal likelihood,
#
# $$\mathcal L = \log\mathcal N\big(\mathbf y \mid 0,\ Q_{ff} + \Sigma\big) - \tfrac12\,\mathrm{tr}\big(\Sigma^{-1}(K_{ff} - Q_{ff})\big) \ \le\ \log p(\mathbf y),$$
#
# and a predictive distribution at new points. Here $\Sigma = \mathrm{diag}(\sigma_i^2)$ is the noise covariance: one value for all pixels, or one per pixel if the noise is known to differ (the heteroscedastic case). The cost is $NM^2$.
#
# A numerically stable recipe, with $K_{uu} = LL^\top$:
#
# - $V = L^{-1}K_{uf}$ (so $Q_{ff} = V^\top V$), $A = V\Sigma^{-1/2}$, $B = I + AA^\top = L_BL_B^\top$, $\mathbf c = L_B^{-1}A\,\Sigma^{-1/2}\mathbf y$;
# - $\mathcal L = -\tfrac N2\log 2\pi - \tfrac12\sum_i\log\sigma_i^2 - \sum_j\log (L_B)_{jj} - \tfrac12\,\mathbf y^\top\Sigma^{-1}\mathbf y + \tfrac12\,\mathbf c^\top\mathbf c - \tfrac12\sum_i (k_{ii} - \lVert V_{\cdot i}\rVert^2)/\sigma_i^2$;
# - at new points, with $V_\ast = L^{-1}K_{u\ast}$ and $W_\ast = L_B^{-1}V_\ast$: mean $W_\ast^\top\mathbf c$, covariance $K_{\ast\ast} - V_\ast^\top V_\ast + W_\ast^\top W_\ast$.
#
# Implement `sgpr_fit` and `sgpr_predict`. Then compare with the exact GP on two fields of $50 \times 50$ noisy pixels that have the same variance and range parameter: the exponential covariance of A1 and a squared-exponential covariance, $\sigma_s^2\exp(-h^2/2\ell^2)$ with $\ell = 6$. The target is the mean of the field over the central $20 \times 20$ pixels.

# %%
def cov_sqexp(h, sill, ell):
    """Squared-exponential covariance: sill * exp(-h^2 / (2 ell^2))."""
    return sill * np.exp(-0.5 * (np.asarray(h, float) / ell) ** 2)

def sgpr_fit(kern, kdiag, Xu, X, y, noise_var, jitter=1e-6):
    """Collapsed variational inducing-point GP. kern(Xa, Xb) is the covariance matrix; kdiag holds k(x_i, x_i) for the rows of X.

    noise_var is a scalar or one variance per observation. Returns a dict with the Cholesky factors L and LB, the vector c and the bound.
    """
    N, M = len(X), len(Xu)
    s = np.sqrt(np.broadcast_to(np.asarray(noise_var, float), (N,)))
    L = np.linalg.cholesky(kern(Xu, Xu) + jitter * np.mean(s**2) * np.eye(M))      # jitter far below the noise variance
    # >>> SOLUTION
    V = linalg.solve_triangular(L, kern(Xu, X), lower=True)
    A = V / s
    LB = np.linalg.cholesky(np.eye(M) + A @ A.T)
    c = linalg.solve_triangular(LB, A @ (y / s), lower=True)
    bound = (-0.5 * N * np.log(2 * np.pi) - np.log(s).sum() - np.log(np.diag(LB)).sum() - 0.5 * np.sum((y / s) ** 2) + 0.5 * c @ c
             - 0.5 * np.sum((kdiag - np.sum(V**2, axis=0)) / s**2))
    # === STUB
    #| V = ...       # TODO
    #| A = ...       # TODO
    #| LB = ...      # TODO
    #| c = ...       # TODO
    #| bound = ...   # TODO
    # <<< END
    return dict(L=L, LB=LB, c=c, bound=float(bound))

def sgpr_predict(fit, kern, Xu, Xs):
    """Posterior mean and covariance matrix of the field at the rows of Xs."""
    # >>> SOLUTION
    Vs = linalg.solve_triangular(fit["L"], kern(Xu, Xs), lower=True)
    Ws = linalg.solve_triangular(fit["LB"], Vs, lower=True)
    return Ws.T @ fit["c"], kern(Xs, Xs) - Vs.T @ Vs + Ws.T @ Ws
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def exact_gp(kern, X, y, noise_var, Xs):
    """Exact GP: log marginal likelihood, posterior mean and covariance at Xs (Week 2.1)."""
    Lc = np.linalg.cholesky(kern(X, X) + noise_var * np.eye(len(X)))
    alpha = linalg.cho_solve((Lc, True), y)
    W = linalg.solve_triangular(Lc, kern(X, Xs), lower=True)
    return (float(-0.5 * y @ alpha - np.log(np.diag(Lc)).sum() - 0.5 * len(X) * np.log(2 * np.pi)),
            kern(X, Xs).T @ alpha, kern(Xs, Xs) - W.T @ W)

def inducing_grid(ny, nx, my, mx):
    """my x mx inducing points at the centres of an even partition of an ny x nx grid."""
    cy, cx = (np.arange(my) + 0.5) * ny / my - 0.5, (np.arange(mx) + 0.5) * nx / mx - 0.5
    return np.array([[a, b] for a in cy for b in cx])

rng_a6 = np.random.default_rng(226)
XG = grid_coords(NG, NG)
CENTRE = (XG[:, 0] >= 15) & (XG[:, 0] < 35) & (XG[:, 1] >= 15) & (XG[:, 1] < 35)
ELL = 6.0
FILTER_SD = ELL / np.sqrt(2)          # white noise smoothed with a Gaussian of this width has the squared-exponential covariance
smooth = ndimage.gaussian_filter(rng_a6.standard_normal((NG + 80, NG + 80)), FILTER_SD, mode="wrap")[40:-40, 40:-40]
fields = {"exponential": CHOL @ rng_a6.standard_normal(NG * NG),
          "squared exponential": SIG_S * np.sqrt(4 * np.pi * FILTER_SD**2) * smooth.ravel()}
kernels = {"exponential": lambda Xa, Xb: cov_exponential(distances(Xa, Xb), SIG_S**2, RANGE_A) + MEAN_VAR,
           "squared exponential": lambda Xa, Xb: cov_sqexp(distances(Xa, Xb), SIG_S**2, ELL) + MEAN_VAR}

results["a6"] = {}
for name in fields:
    kern = kernels[name]
    y6 = F_TRUE + fields[name] + SIG_N * rng_a6.standard_normal(NG * NG)
    t0 = time.perf_counter()
    lml, mu_e, cov_e = exact_gp(kern, XG, y6, SIG_N**2, XG[CENTRE])
    t_exact = time.perf_counter() - t0
    entry = dict(lml=lml, mean=float(mu_e.mean()), sd=float(np.sqrt(cov_e.mean())), truth=float(F_TRUE + fields[name][CENTRE].mean()), M={})
    print(f"\n{name} covariance. exact GP, N = {NG * NG}: log marginal likelihood {lml:.1f}; central plot mean {entry['mean']:.4f} +- {entry['sd']:.4f}"
          f" (truth {entry['truth']:.4f}); {t_exact:.2f} s")
    print(f"{'M':>5s} {'spacing':>8s} {'bound':>9s} {'gap':>7s} {'plot mean':>10s} {'its sd':>8s} {'rms change of the map':>22s} {'time (s)':>9s}")
    for m in (5, 10, 20):
        Xu = inducing_grid(NG, NG, m, m)
        t0 = time.perf_counter()
        fit = sgpr_fit(kern, SIG_S**2 + MEAN_VAR, Xu, XG, y6, SIG_N**2)
        mu_s, cov_s = sgpr_predict(fit, kern, Xu, XG[CENTRE])
        t_sparse = time.perf_counter() - t0
        entry["M"][str(m * m)] = dict(bound=fit["bound"], gap=lml - fit["bound"], mean=float(mu_s.mean()), sd=float(np.sqrt(cov_s.mean())),
                                      rms_diff=float(np.sqrt(np.mean((mu_s - mu_e) ** 2))))
        e = entry["M"][str(m * m)]
        print(f"{m * m:5d} {NG / m:8.1f} {e['bound']:9.1f} {e['gap']:7.1f} {e['mean']:10.4f} {e['sd']:8.4f} {e['rms_diff']:22.4f} {t_sparse:9.2f}")
    results["a6"][name] = entry

# %% [markdown]
# **Stop and explain.** One hundred inducing points reproduce the exact GP for the squared-exponential field and fall far short for the exponential field, although both have the same variance and the same range parameter. Why? In which direction does the approximation err in the uncertainty of the plot mean? What does that say about which of this week's two jobs inducing points suit?

# %% [markdown] solution
# **Answer.** The inducing values can represent only what $M$ numbers can carry: the part of the field that is predictable from its values on a grid of spacing 5 pixels. A squared-exponential field is so smooth that its values on that grid determine it between the grid points almost exactly: $K_{ff} - Q_{ff}$ is negligible and the bound is within 2 nats of the exact value. An exponential field is continuous but nowhere differentiable; it has variance at every scale, and the part below the grid spacing, which is a large share, cannot be represented. The bound charges for it through the trace term, and it is still 58 nats short with 400 points (119 with 100).
#
# The approximation errs on the cautious side here: what the inducing points cannot represent is treated as unexplained, so the posterior is wider than the exact one (0.020 against 0.014 for the plot mean at $M = 100$, converging from above). The plot mean converges faster than the map, because averaging removes the fine scales that were missing.
#
# So inducing points suit smooth, long-range fields observed at many more points than they have degrees of freedom: a vignetting residual, a band-depth map (Part B2). They do not suit rough fields with short ranges, which is what error fields of mosaics look like. For those the tools are a sparse precision matrix (the Matérn–SPDE link of the notes, Result 6), local kriging neighbourhoods, or, when only the variance of a plot mean under a stationary covariance is wanted, no GP at all: the lag-count sum of A2.

# %% [markdown]
# ## A7. Library check with scikit-learn
#
# `GaussianProcessRegressor` is an exact GP, cubic in the number of observations. (GPyTorch and GPflow implement the inducing-point methods of A6, including the stochastic version of Hensman, Fusi and Lawrence for data that do not fit in memory. They are not required here.)
#
# 1. **Same numbers.** With the hyperparameters fixed at their true values, reproduce the block-kriging mean and variance of A4 for one replicate plot with the strip mask. `predict(..., return_cov=True)` returns the joint posterior of the field at the block's pixels: the block mean is the mean of the posterior means, and its variance is the mean of **all** entries of the posterior covariance matrix.
# 2. **Hyperparameters by marginal likelihood** (Week 2.1) from 600 random pixels of field 0, against the variogram fit of A3.

# %%
mask = masks["8 of 20 columns missing"]
Xo, y0 = XB[mask], Y_REP[0, mask]
w_k, v_k = block_kriging(Xo, XB, SIG_N**2)
kernel_fixed = (ConstantKernel(SIG_S**2, "fixed") * Matern(length_scale=RANGE_A, length_scale_bounds="fixed", nu=0.5)
                + ConstantKernel(MEAN_VAR, "fixed"))
# >>> SOLUTION
gp = GaussianProcessRegressor(kernel_fixed, alpha=SIG_N**2, optimizer=None).fit(Xo, y0)
mu_b, cov_b = gp.predict(XB, return_cov=True)
lib_mean, lib_var = float(mu_b.mean()), float(cov_b.mean())
pointwise_only = float(np.mean(np.diag(cov_b)) / len(XB))
gp_white = GaussianProcessRegressor(kernel_fixed + WhiteKernel(SIG_N**2, "fixed"), alpha=0.0, optimizer=None).fit(Xo, y0)
lib_var_white = float(gp_white.predict(XB, return_cov=True)[1].mean())
# === STUB
#| gp = ...              # TODO: GaussianProcessRegressor with kernel_fixed, the noise variance as `alpha`, optimizer=None, fitted to (Xo, y0)
#| mu_b, cov_b = ...     # TODO: posterior mean and covariance at the 400 pixels of the block
#| lib_mean, lib_var = ...   # TODO: mean and variance of the block mean
#| pointwise_only = ...  # TODO: the wrong answer: mean of the pointwise posterior variances, divided by the number of pixels
#| gp_white = ...        # TODO: the same model with the noise as a WhiteKernel in the kernel and alpha=0
#| lib_var_white = ...   # TODO: its variance of the block mean
# <<< END
results["a7"] = dict(scratch_mean=float(w_k @ y0), scratch_var=v_k, lib_mean=lib_mean, lib_var=lib_var,
                     sd_pointwise_only=float(np.sqrt(pointwise_only)), lib_var_white=lib_var_white, truth=float(T_REP[0]))
print(f"block mean: from scratch {w_k @ y0:.6f}, scikit-learn {lib_mean:.6f}; truth of this replicate {T_REP[0]:.4f}")
print(f"its standard deviation: from scratch {np.sqrt(v_k):.6f}, scikit-learn {np.sqrt(lib_var):.6f};"
      f" from the pointwise variances alone {np.sqrt(pointwise_only):.6f}")
print(f"with the noise as a WhiteKernel the variance of the block mean grows by {lib_var_white - lib_var:.6f}; sigma_n^2 / 400 = {SIG_N**2 / 400:.6f}")

idx = rng.choice(NG * NG, 600, replace=False)
z0 = E_FIELDS[0].ravel()[idx]
kernel_free = (ConstantKernel(0.02, (1e-4, 1.0)) * Matern(length_scale=5.0, length_scale_bounds=(0.5, 100.0), nu=0.5)
               + WhiteKernel(0.1, (1e-3, 1.0)))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    # >>> SOLUTION
    gp_ml = GaussianProcessRegressor(kernel_free).fit(XG[idx], z0 - z0.mean())
    # === STUB
    #| gp_ml = ...   # TODO: fit kernel_free to the 600 pixels (subtract their mean first)
    # <<< END
ml = dict(psill=float(gp_ml.kernel_.k1.k1.constant_value), a=float(gp_ml.kernel_.k1.k2.length_scale), nugget=float(gp_ml.kernel_.k2.noise_level))
results["a7"]["ml"] = ml
results["a7"]["u20_ml"] = u_plot_from_variogram(20, ml["nugget"], ml["psill"], ml["a"])
print(f"\nfield 0, marginal likelihood on 600 pixels: nugget {ml['nugget']:.4f}, partial sill {ml['psill']:.4f}, a {ml['a']:.2f}")
print(f"field 0, variogram fit on all pixels:       nugget {fits[0][0]:.4f}, partial sill {fits[0][1]:.4f}, a {fits[0][2]:.2f}")
print(f"20 x 20 plot mean from the two: {results['a7']['u20_ml']:.4f} and {u20[0]:.4f}; truth {results['a3']['plot20']['true_without_common']:.4f}")

# %% [markdown]
# **Stop and explain.** Three numbers were offered for the standard deviation of the block mean: from the full posterior covariance, from the pointwise variances alone, and with the noise inside the kernel. Which question does each answer?

# %% [markdown] solution
# **Answer.** The mean of all entries of the posterior covariance is the variance of the plot mean of the field: Result 1 applied to the posterior. The pointwise variances divided by $N$ treat the posterior errors at the 400 pixels as independent. They are not (neighbouring predictions lean on the same observations, and all share the unknown mean), so this is the naive $u/\sqrt N$ again, now committed on the output of a GP, and it is several times too small. A per-pixel uncertainty map is not enough to aggregate; the covariance, or a model of it, has to travel with the product. With a `WhiteKernel` inside the kernel, scikit-learn's predictive covariance is that of *new noisy observations* at the block's pixels, so the variance of their mean carries an extra $\sigma_n^2/N$. That answers "what would the average of 400 new pixel readings be", not "what is the plot mean".
#
# The marginal likelihood and the variogram fit give different triples of nugget, sill and range for the same field, and plot-level figures within a few percent of each other (0.070 and 0.068), both below the truth (0.075). The three parameters trade off against one another, and what limits the answer is the one realisation, not the estimator.

# %% [markdown]
# ## Part B — Your own data
#
# ## B1. Plot-level uncertainty on your orthomosaic
#
# **Own data, about 55 min.** The recipe:
#
# 1. the map of $F$ from the orthomosaic of the two bands (or from the mean of the flight frames if there is no orthomosaic);
# 2. a smooth trend (Gaussian filter of width `TREND_SIGMA`), and the residual against it;
# 3. the variogram of the residual: nugget, partial sill, range. The range parameter is bounded by `A_MAX`, a third of the largest lag: the model must reach its sill within the lags that were fitted. A structure with a longer range was absorbed by the trend, and a fit that puts one there is extrapolating;
# 4. for plots of `PLOT` $\times$ `PLOT` pixels: $u^2(\bar F) = \text{nugget}/N + \text{psill}\cdot\bar\rho + (u_\text{cal}\bar F)^2$, the last term being the common calibration error (2 % of $F$ in Week 1.6; replace `U_CAL` with the figure of your own chain).
#
# Three honest limits. The split into trend and residual is a choice: whatever the smoother absorbs is declared signal, so correlation on scales beyond `TREND_SIGMA` is not in the variogram. The variogram cannot tell structured error from real small-scale variation of the canopy; to the extent that it is real variation, the structured term is not an error of the plot mean at all, and the value computed here is an upper bound. And the residual variogram is blind to anything common to the whole map.
#
# The stand-in's "orthomosaic" is the plain mean of six frames on the sensor grid, so its pixels are independent. A real orthomosaic has been resampled and blended. The last cell shows what resampling alone does.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
TREND_SIGMA = 4.0          # pixels
PLOT = 8                   # plot side in pixels: set it to your plots
WINDOW = None              # (y0, y1, x0, x1) to crop a large mosaic to a region without no-data pixels
B_MAX_LAG = 12
A_MAX = B_MAX_LAG / 3      # the fitted variogram must reach its sill within the fitted lags

manifest = data.load_manifest()
flight = manifest["flights"][0]
cal_levels = data.load_calibration()
cal = {lv.camera: lv for lv in cal_levels if lv.level == cal_levels[-1].level}
coef = {c: cal[c].radiance_ref / (cal[c].roi_means().mean() - cal[c].dark_level()) for c in ("in", "out")}
irr = flight.get("irradiance")
if irr is None:
    irr = {"E_in": 480.0, "E_out": 1200.0}
    print("no irradiance in the manifest: the default scene's values (band depth 0.40) are ASSUMED; replace them with your own")
U_CAL = cal["in"].u_rel_radiance_ref if np.isfinite(cal["in"].u_rel_radiance_ref) else 0.02

try:
    ortho = data.load_orthomosaic(flight["name"])
    dn = {c: np.squeeze(ortho[c][0]) for c in ("in", "out")}
    source = "orthomosaic"
except (KeyError, FileNotFoundError, OSError, ValueError):
    frames = data.load_flight_frames(flight["name"])
    dn = {c: frames[c].mean(axis=0) for c in ("in", "out")}
    source = "mean of the flight frames"
F_map = fld(coef["in"] * (dn["in"] - cal["in"].dark_level()), coef["out"] * (dn["out"] - cal["out"].dark_level()), irr["E_in"], irr["E_out"])
truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
F_truth = np.load(truth_path) if truth_path.exists() else None
if WINDOW is not None:
    F_map = F_map[WINDOW[0]:WINDOW[1], WINDOW[2]:WINDOW[3]]
    F_truth = None if F_truth is None else F_truth[WINDOW[0]:WINDOW[1], WINDOW[2]:WINDOW[3]]
print(f"map of F from the {source}: {F_map.shape[0]} x {F_map.shape[1]} pixels, mean {F_map.mean():.3f}; common calibration term {100 * U_CAL:.1f} % of F")

def plot_means(img, p):
    """Means over non-overlapping p x p plots (incomplete plots at the edges are dropped)."""
    ny, nx = img.shape[0] // p * p, img.shape[1] // p * p
    return img[:ny, :nx].reshape(ny // p, p, nx // p, p).mean(axis=(1, 3))

def analyse_map(F_img, plot):
    """Residual variogram of a map of F and the plot-level standard uncertainties that follow from it."""
    # >>> SOLUTION
    resid = F_img - ndimage.gaussian_filter(F_img, TREND_SIGMA, mode="nearest")
    h, g, n = empirical_variogram(resid, B_MAX_LAG)
    nugget, psill, a = fit_variogram(h, g, n, a_max=A_MAX)
    F_plot = plot_means(F_img, plot)
    u_var = u_plot_from_variogram(plot, nugget, psill, a)
    u_with = np.sqrt(u_var**2 + (U_CAL * F_plot) ** 2)
    # === STUB
    #| resid = ...                 # TODO: map minus its Gaussian-filtered version (mode="nearest")
    #| h, g, n = ...               # TODO: empirical variogram of the residual up to B_MAX_LAG
    #| nugget, psill, a = ...      # TODO: fitted model, with a_max=A_MAX
    #| F_plot = plot_means(F_img, plot)
    #| u_var = ...                 # TODO: plot-level standard uncertainty from the variogram alone (a scalar)
    #| u_with = ...                # TODO: the same with the common term added, per plot
    # <<< END
    within = F_img[:F_plot.shape[0] * plot, :F_plot.shape[1] * plot].reshape(F_plot.shape[0], plot, F_plot.shape[1], plot)
    within_sd = within.transpose(0, 2, 1, 3).reshape(F_plot.size, -1).std(axis=1, ddof=1)
    return dict(resid=resid, h=h, gamma=g, nugget=float(nugget), psill=float(psill), a=float(a), F_plot=F_plot,
                u_variogram=float(u_var), u_with_common=u_with, sd_pixel=float(resid.std(ddof=1)),
                u_naive=float(np.median(within_sd) / plot),
                structured_fraction=float(psill / (nugget + psill)), gamma_first=float(g[0]), gamma_plateau=float(np.mean(g[-4:])))

def validate(F_img, truth, res, plot):
    """Plot means against the truth: errors in units of the variogram-only uncertainty, and coverage with and without the common term."""
    err = res["F_plot"] - plot_means(truth, plot)
    z = err / res["u_variogram"]
    sd_of = lambda v: float(v.std(ddof=1)) if v.size > 1 else 0.0
    return dict(n_plots=int(err.size), z_mean=float(z.mean()), z_sd=sd_of(z), sd_error=sd_of(err),
                cover_without=float(np.mean(np.abs(z) < 1.959964)),
                cover_with=float(np.mean(np.abs(err) < 1.959964 * res["u_with_common"])))

own = dict(standin=data.using_standin(), source=source, shape=list(F_map.shape), plot=PLOT, u_cal=float(U_CAL), trend_sigma=TREND_SIGMA)
res = analyse_map(F_map, PLOT)
own.update({k: res[k] for k in ("nugget", "psill", "a", "structured_fraction", "sd_pixel", "u_variogram", "gamma_first", "gamma_plateau")})
own["u_with_common_median"] = float(np.median(res["u_with_common"]))
own["u_naive"] = res["u_naive"]
own["n_cross"] = float(res["nugget"] / (U_CAL * F_map.mean()) ** 2)
print(f"residual: standard deviation {res['sd_pixel']:.4f} per pixel; variogram nugget {res['nugget']:.4f}, partial sill {res['psill']:.4f}, a = {res['a']:.1f} pixels;"
      f" structured share of the residual variance {100 * res['structured_fraction']:.1f} %")
print(f"{PLOT} x {PLOT} plots: u from the variogram alone {res['u_variogram']:.4f}; with the common term {own['u_with_common_median']:.4f} (median plot)")
print(f"  for comparison, the naive figure (standard deviation within the plot)/sqrt(N) = {own['u_naive']:.4f} (median plot)")
print(f"if the residual were all noise, the common term would equal the noise term for plots of {own['n_cross']:.0f} pixels")

if F_truth is not None:
    v = validate(F_map, F_truth, res, PLOT)
    common_hat = float((F_map - F_truth).sum() / F_truth.sum())
    common_se = float(np.sqrt(res["nugget"] / F_map.size) / F_truth.mean())
    own["truth"] = dict(v, common_error=common_hat, common_error_se=common_se)
    print(f"\nagainst the truth, {v['n_plots']} plots: errors / u(variogram) have mean {v['z_mean']:+.2f} and standard deviation {v['z_sd']:.2f};"
          f" coverage of 95 % intervals {v['cover_without']:.3f} without and {v['cover_with']:.3f} with the common term")
    print(f"mean error of the whole map: {100 * common_hat:+.2f} % of F (+- {100 * common_se:.2f} from the noise), against a stated standard uncertainty of {100 * U_CAL:.0f} %"
          f" for the calibration")
    # what if this flight had drawn a calibration error of one stated standard uncertainty?
    own["whatif"] = {}
    print(f"what if the calibration error had been +{100 * U_CAL:.0f} % (one standard uncertainty):")
    F_shift = F_map * (1 + U_CAL) / (1 + common_hat)
    for p_ in (4, 8, 16, 32, 64):
        if min(F_map.shape) // p_ < 1:
            continue
        r_ = analyse_map(F_shift, p_)
        v_ = validate(F_shift, F_truth, r_, p_)
        own["whatif"][str(p_)] = dict(n_plots=v_["n_plots"], cover_without=v_["cover_without"], cover_with=v_["cover_with"], z_mean=v_["z_mean"])
        print(f"  {p_:2d} x {p_:<2d} plots ({v_['n_plots']:3d}): mean error / u(variogram) {v_['z_mean']:+5.2f}; coverage without the common term {v_['cover_without']:.3f},"
              f" with it {v_['cover_with']:.3f}")
else:
    print("\nno truth map for this flight: the validation step is skipped")

# %% [markdown]
# **Resampling.** Orthorectification interpolates. As the simplest stand-in for it, shift the map by half a pixel in both directions with bilinear interpolation, so that every new pixel is the mean of four old ones, and repeat the analysis.

# %%
def half_pixel_shift(img):
    """Bilinear resampling at a shift of (0.5, 0.5) pixels: each output pixel is the mean of a 2 x 2 neighbourhood."""
    return 0.25 * (img[:-1, :-1] + img[1:, :-1] + img[:-1, 1:] + img[1:, 1:])

F_res = half_pixel_shift(F_map)
res_r = analyse_map(F_res, PLOT)
naive_r = res_r["u_naive"]
own["resampled"] = dict(nugget=res_r["nugget"], psill=res_r["psill"], a=res_r["a"], sd_pixel=res_r["sd_pixel"],
                        sd_pixel_ratio=res_r["sd_pixel"] / res["sd_pixel"], gamma_first_over_plateau=res_r["gamma_first"] / res_r["gamma_plateau"],
                        u_naive=float(naive_r), u_variogram=res_r["u_variogram"], ratio_variogram_to_naive=float(res_r["u_variogram"] / naive_r))
r = own["resampled"]
print(f"after resampling: residual standard deviation per pixel {r['sd_pixel']:.4f} ({r['sd_pixel_ratio']:.2f} of the original);"
      f" variogram at the first lag is {r['gamma_first_over_plateau']:.2f} of its plateau")
print(f"{PLOT} x {PLOT} plots: naive (sd within the plot)/sqrt(N) = {r['u_naive']:.4f}; from the variogram {r['u_variogram']:.4f} (ratio {r['ratio_variogram_to_naive']:.2f})")
if F_truth is not None:
    err_r = plot_means(F_res, PLOT) - plot_means(half_pixel_shift(F_truth), PLOT)
    r["sd_error"] = float(err_r.std(ddof=1))
    r["ratio_actual_to_naive"] = float(r["sd_error"] / naive_r)
    print(f"  actual scatter of the plot-mean errors {r['sd_error']:.4f} (ratio to naive {r['ratio_actual_to_naive']:.2f});"
          f" before resampling it was {own['truth']['sd_error']:.4f}")
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].imshow(F_map, cmap="viridis"); axes[0].set_title("F"); axes[0].set_xticks([]); axes[0].set_yticks([])
axes[1].plot(res["h"], res["gamma"], "o-", ms=3, label="as delivered"); axes[1].plot(res_r["h"], res_r["gamma"], "s-", ms=3, label="resampled")
axes[1].set_ylim(0, None); axes[1].set_xlabel("lag (pixels)"); axes[1].set_ylabel("semivariance of the residual"); axes[1].legend(fontsize=7)
plt.show()

# %% [markdown]
# ## B2. Kriging the band-depth map of the reference frames
#
# **Own data, about 35 min.** Week 1.7 mapped the signal ratio $\rho = S_\text{in}/S_\text{out}$ of a non-fluorescent reference per pixel and smoothed it with a polynomial whose degree had to be chosen. Here the map is kriged: a quadratic trend with unknown coefficients (the filter shift is quadratic in the field angle to first order) plus a squared-exponential GP for what the quadratic leaves. The prior on the trend coefficients enters as one more term of the kernel, $b^2\,\boldsymbol\phi(s)^\top\boldsymbol\phi(s')$ with $\boldsymbol\phi = (1, x, y, x^2, xy, y^2)$: the weight-space view of Week 2.1. A frame has thousands of pixels, so the GP is the inducing-point approximation of A6. Length scale and sill are the best of a coarse grid by the bound.
#
# The requirement from Week 1.7 is 0.147 % of $\rho$ per pixel. Two questions: does the kriged map meet it, and what is the uncertainty of the **mean of $\rho$ over a plot** of `PLOT` $\times$ `PLOT` pixels, from the full posterior covariance against the per-pixel standard deviations divided by $\sqrt N$?
#
# Maps with more than `N_MAX` pixels are binned first. The noise is pooled over pixels, as in Week 1.7; `sgpr_fit` also accepts one variance per pixel if you have a noise model. The dark level is that of the calibration: if your reference frames were taken at another exposure, subtract their own dark frames instead. The conversion to $F$ uses the gain $G = rE_\text{in}/(\pi(1 - d)) = 101.86$ of the **default scene**, an assumed value.

# %%
N_MAX = 6000
ref = data.load_reference_frames()
bd = dict(has_reference=bool(ref) and min(len(v) for v in ref["frames"].values()) >= 2)
if bd["has_reference"]:
    roi = ref["roi"]
    S_ref = {c: ref["frames"][c][(slice(None),) + roi].astype(float) - cal[c].dark_level() for c in ("in", "out")}
    m_ref = {c: S_ref[c].mean(axis=0) for c in ("in", "out")}
    rho = m_ref["in"] / m_ref["out"]
    u_rho = rho * np.sqrt(sum(S_ref[c].var(axis=0, ddof=1) / len(S_ref[c]) / m_ref[c] ** 2 for c in ("in", "out")))
    u_pool = float(np.sqrt(np.mean(u_rho**2)))
    BIN = int(np.ceil(np.sqrt(rho.size / N_MAX)))
    if BIN > 1:
        rho, u_pool = plot_means(rho, BIN), u_pool / BIN
    ny, nx = rho.shape
    XR = grid_coords(ny, nx)
    y_r = rho.ravel() - rho.mean()

    def trend_features(X):
        """Quadratic trend in coordinates normalised to [-1, 1]."""
        v, u = 2 * X[:, 0] / (ny - 1) - 1, 2 * X[:, 1] / (nx - 1) - 1
        return np.column_stack([np.ones(len(X)), u, v, u * u, u * v, v * v])

    B2_TREND = (10 * y_r.std()) ** 2          # prior variance of each trend coefficient: wide compared with the map's variation
    PHI_R = trend_features(XR)

    def make_kernel(ell, sill):
        """Covariance function and its diagonal on the map: squared-exponential GP plus the prior on the quadratic trend."""
        # >>> SOLUTION
        kern = lambda Xa, Xb: cov_sqexp(distances(Xa, Xb), sill, ell) + B2_TREND * trend_features(Xa) @ trend_features(Xb).T
        return kern, sill + B2_TREND * (PHI_R**2).sum(axis=1)
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END

    XU = inducing_grid(ny, nx, int(np.clip(round(ny / 8), 4, 12)), int(np.clip(round(nx / 8), 4, 12)))
    resid_q = y_r - PHI_R @ np.linalg.lstsq(PHI_R, y_r, rcond=None)[0]
    s0 = max(float(resid_q.var()) - u_pool**2, (0.1 * u_pool) ** 2)      # what the quadratic leaves, less the noise

    def bound_of(ell, sill):
        try:
            return sgpr_fit(*make_kernel(ell, sill), XU, XR, y_r, u_pool**2)["bound"]
        except np.linalg.LinAlgError:
            return -np.inf

    ELLS = np.array([0.1875, 0.25, 0.375, 0.5, 0.75]) * min(ny, nx)
    SILLS = s0 * 4.0 ** np.arange(6)
    table = np.array([[bound_of(ell, sill) for sill in SILLS] for ell in ELLS])
    i_ell, i_sill = np.unravel_index(np.argmax(table), table.shape)
    ell_r, sill_r = float(ELLS[i_ell]), float(SILLS[i_sill])
    kern_r, kdiag_r = make_kernel(ell_r, sill_r)
    fit_r = sgpr_fit(kern_r, kdiag_r, XU, XR, y_r, u_pool**2)

    rho_hat, sd_hat = np.empty(len(XR)), np.empty(len(XR))
    for k in range(0, len(XR), 1024):
        m_, c_ = sgpr_predict(fit_r, kern_r, XU, XR[k:k + 1024])
        rho_hat[k:k + 1024], sd_hat[k:k + 1024] = rho.mean() + m_, np.sqrt(np.diag(c_))

    sd_full, sd_pointwise, inside_of = [], [], []
    for y0 in range(0, ny - PLOT + 1, PLOT):
        for x0 in range(0, nx - PLOT + 1, PLOT):
            inside = (XR[:, 0] >= y0) & (XR[:, 0] < y0 + PLOT) & (XR[:, 1] >= x0) & (XR[:, 1] < x0 + PLOT)
            c_ = sgpr_predict(fit_r, kern_r, XU, XR[inside])[1]
            # >>> SOLUTION
            sd_full.append(np.sqrt(c_.mean()))
            sd_pointwise.append(np.sqrt(np.trace(c_)) / inside.sum())
            # === STUB
            #| sd_full.append(...)        # TODO: standard deviation of the plot mean from the full posterior covariance c_
            #| sd_pointwise.append(...)   # TODO: the same from the diagonal of c_ alone, as if the pixels were independent
            # <<< END
            inside_of.append(inside)
    sd_full, sd_pointwise = np.array(sd_full), np.array(sd_pointwise)

    scene = Scene()
    G_REL = scene.r * scene.E_in / np.pi / (1 - scene.depth)          # error of F per unit relative error of the band depth: assumed scene
    rel = lambda v: float(v / rho.mean())
    bd.update(flight=ref["flight"], shape=[int(ny), int(nx)], bin=BIN, n_inducing=int(len(XU)), ell=ell_r, sd_gp_rel=rel(np.sqrt(sill_r)),
              ell_at_edge=bool(i_ell in (0, len(ELLS) - 1)), sill_at_edge=bool(i_sill in (0, len(SILLS) - 1)),
              u_raw_rel=rel(u_pool), sd_kriged_rel=rel(np.median(sd_hat)), sd_kriged_rel_max=rel(sd_hat.max()),
              frac_meeting_kriged=float(np.mean(sd_hat / rho_hat < 0.00147)),
              plot_sd_full_rel=rel(np.median(sd_full)), plot_sd_pointwise_rel=rel(np.median(sd_pointwise)),
              plot_sd_raw_rel=rel(u_pool / PLOT), ratio_full_to_pointwise=float(np.median(sd_full / sd_pointwise)),
              u_F_pixel_raw=float(G_REL * rel(u_pool)), u_F_pixel_kriged=float(G_REL * rel(np.median(sd_hat))),
              u_F_plot_kriged=float(G_REL * rel(np.median(sd_full))))
    print(f"reference of flight {ref['flight']}: {ny} x {nx} pixels" + (f" after binning by {BIN}" if BIN > 1 else "") + f", {len(XU)} inducing points")
    print(f"kernel: length scale {ell_r:.0f} pixels, GP standard deviation {100 * bd['sd_gp_rel']:.1f} % of rho"
          + (" (at the edge of the grid)" if bd["ell_at_edge"] or bd["sill_at_edge"] else ""))
    print(f"per pixel: raw map {100 * bd['u_raw_rel']:.3f} % of rho; kriged map {100 * bd['sd_kriged_rel']:.4f} % (median), {100 * bd['sd_kriged_rel_max']:.4f} % (worst pixel);"
          f" requirement 0.147 %")
    print(f"{PLOT} x {PLOT} plot mean of the kriged map: {100 * bd['plot_sd_full_rel']:.4f} % from the full covariance, {100 * bd['plot_sd_pointwise_rel']:.4f} % from the"
          f" pixel standard deviations over sqrt(N) (ratio {bd['ratio_full_to_pointwise']:.1f}); plain mean of the raw map {100 * bd['plot_sd_raw_rel']:.4f} %")
    print(f"in F (default scene, G = {G_REL:.1f}): {bd['u_F_pixel_raw']:.3f} per pixel with the raw map, {bd['u_F_pixel_kriged']:.4f} with the kriged map,"
          f" {bd['u_F_plot_kriged']:.4f} for the plot mean")

    depth_path = data.data_root() / ref["flight"] / "truth_band_depth.npy"
    if depth_path.exists() and BIN == 1:
        d_true = np.load(depth_path)[roi]
        rho_true = (d_true * np.median(rho / d_true)).ravel()          # the scale between depth and signal ratio is fitted as one number
        err = rho_hat - rho_true
        plot_err = np.array([err[m].mean() for m in inside_of])
        bd["truth"] = dict(rmse_rel=rel(np.sqrt(np.mean(err**2))), z_rms=float(np.sqrt(np.mean((err / sd_hat) ** 2))),
                           raw_rmse_rel=rel(np.sqrt(np.mean((rho.ravel() - rho_true) ** 2))),
                           plot_rmse_rel=rel(np.sqrt(np.mean(plot_err**2))), plot_z_rms=float(np.sqrt(np.mean((plot_err / sd_full) ** 2))),
                           plot_z_rms_pointwise=float(np.sqrt(np.mean((plot_err / sd_pointwise) ** 2))))
        t_ = bd["truth"]
        print(f"against the truth: error of the kriged map {100 * t_['rmse_rel']:.4f} % rms (raw map {100 * t_['raw_rmse_rel']:.3f} %);"
              f" errors over stated standard deviations have rms {t_['z_rms']:.2f} per pixel")
        print(f"  plot means: rms error {100 * t_['plot_rmse_rel']:.4f} %; over the stated standard deviation: {t_['plot_z_rms']:.2f} with the full covariance,"
              f" {t_['plot_z_rms_pointwise']:.1f} with the pointwise figure")
else:
    print("no reference frames (or fewer than two per camera) in this data set: B2 is skipped")
own["band_depth"] = bd
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - What are the nugget, partial sill and range of your residual, in ground units? Is the range nearer the resampling kernel, the frame footprint, or the row spacing of the crop? Each points to a different cause.
# - Change `TREND_SIGMA` by a factor of 2 in each direction. Which numbers survive?
# - Beyond which plot size does the common calibration term dominate your plot means? For a comparison of two plots in the same mosaic, does that term matter?
# - Which of your products delivers a per-pixel uncertainty, and does anything deliver the covariance needed to aggregate it?
# - The kriged band-depth map is applied to every frame of a flight. Is its error independent, structured or common along each of: pixels of one frame, frames of one flight, flights?

# %% [markdown] solution
# **Pointers.** *B1.* On the stand-in the residual is white: the variogram is flat from the first lag, the structured share is below 1 % with the range at its bound (a range at its bound means "no structure found", not "structure with that range"), and the plot-level uncertainty from the variogram is the noise over $\sqrt N$, the same as the naive figure. Against the truth, the errors of the plot means have a standard deviation of 1.05 in units of that uncertainty, which validates the noise part. Their mean is slightly positive: the mean error of this stand-in map is $+0.35\,\%$ of $F$, a sixth of the stated standard uncertainty of the calibration, so the intervals cover 95 % without the common term and 100 % with it. That is one draw. It does not license leaving the term out: had the draw been one standard uncertainty, intervals without the term would still cover 94 % of the $8 \times 8$ plots, but 80 % of the $16 \times 16$ plots, two of the four $32 \times 32$ plots, and not the $64 \times 64$ plot, whose mean would be off by more than four of its stated standard uncertainties. The larger the plot, the more the common term matters, because it is the only one that does not shrink; the cross-over is near 130 pixels here. Note also what "100 % with the term" means: the plots of one flight share one calibration error, so together they are one test of the common term, not eighty, and coverage within a flight is either too high or too low by construction.
#
# After the half-pixel resampling the per-pixel scatter is halved, the variogram at the first lag is 0.63 of its plateau, and the naive figure is half the actual scatter of the plot-mean errors, which has hardly changed (0.033 against 0.036): interpolation moves variance from the diagonal of the covariance matrix to its neighbours and leaves the sum nearly as it was. The variogram-based figure (0.035) recovers it. A per-pixel noise estimate taken from a resampled product, divided by $\sqrt N$, is too small by a factor that depends only on the interpolation kernel; for a real mosaic add blending across frames, which correlates over the overlap. On real data expect a structured share well above zero, and remember the second limit above: part of it is the canopy.
#
# *B2.* On the stand-in, kriging takes the per-pixel uncertainty of the ratio from 0.178 % (above the requirement) to 0.013 % (a tenth of it); in $F$, from 0.18 to 0.013 per pixel. Nothing was created: 5120 noisy pixels determine a smooth surface with a few dozen degrees of freedom, and the noise of each pixel was replaced by a share of the uncertainty of the surface. That uncertainty is almost fully correlated within a plot: the plot mean is known to 0.012 %, hardly better than one pixel, and dividing the pixel figure by $\sqrt N$ understates it more than seven-fold. Against the truth the plot means are off by 0.014 % rms, which is 1.2 times the stated figure and almost 9 times the pointwise one. The stated uncertainty is therefore about a fifth too small on the stand-in. The model is stationary and the true map is not (flat in the centre, steep towards the corners), and length scale and sill lie on a ridge of the likelihood, along which the fit barely changes and the stated uncertainty does; the grid's best point is one point of that ridge. A per-pixel hold-out would not have shown this: the test pixel's own noise, 0.18 %, is ten times the error of the kriged map (A5 again).
#
# The last prompt: the map's error is structured between the pixels of a frame, on the scale of the length scale; common to all frames of the flight, and to all flights until the reference is measured again; and in a mosaic it lands on the ground wherever each frame does, so it averages over overlapping frames only as far as their footprints are displaced by more than the length scale. That is one physical origin of the structured component $g$ of A1, with a covariance that is known from the posterior, not guessed.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
