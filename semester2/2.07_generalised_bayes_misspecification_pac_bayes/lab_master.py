# %% [markdown]
# # Lab 2.7 — Tempered posteriors on a wrong atmosphere model, and a PAC-Bayes bound
#
# **Practice, 5.5 h.** Part A: the Gibbs posterior from scratch and the variational problem it solves; coverage against the learning rate when the noise is wrong; a retrieval of fluorescence whose forward model omits the air between canopy and sensor; three documented ways to choose the learning rate, each checked by coverage; the repaired model; a PAC-Bayes bound evaluated on a small classifier. Part B (optional, own data): the learning rate of a "constant band depth" model on your reference series.
#
# The oxygen band is the synthetic teaching model of `uqcourse.spectra` (Labs 1.7 and 1.8). The noise levels, the height range of the flight, the prior and the pixel classes of A6 are **assumed values**, chosen so that the effects can be followed by hand.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.7` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, optimize, special, stats

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

rng = np.random.default_rng(27)
np.set_printoptions(precision=4, suppress=True)
results = {}

Z95 = float(stats.norm.ppf(0.975))
scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
D0, F0 = scene.depth, scene.F
REFL = scene.r * E_IN / np.pi          # reflected in-band radiance at the ground, 61.12

S_FRAME = 0.10                         # assumed: noise of the plot-mean retrieval of one frame, from the camera model
SIGMA_L = S_FRAME * (1 - D0)           # the same as a noise of the in-band radiance
M0, S0 = 1.0, 1.0                      # assumed prior for the fluorescence of the plot: 1.0 +- 1.0

# %% [markdown]
# ## A1. The Gibbs posterior from scratch, and the problem it solves
#
# One plot is seen in $n$ frames. Each frame gives a retrieval $f_i$ of the plot's fluorescence $F$. The analyst's model is $f_i \sim \mathcal N(F, s^2)$ with $s = 0.10$ from the camera noise model, and the prior is $F \sim \mathcal N(1.0, 1.0^2)$.
#
# With the loss $\ell(F, f_i) = -\log \mathcal N(f_i; F, s^2)$ and a learning rate $\eta > 0$, the **Gibbs posterior** is
#
# $$\rho_\eta(F) = \frac{\pi(F)\,e^{-\eta\sum_i \ell(F, f_i)}}{Z_\eta}, \qquad Z_\eta = \int \pi(F)\,e^{-\eta\sum_i\ell(F, f_i)}\,dF .$$
#
# For $\eta = 1$ it is the Bayes posterior; for other $\eta$ it is the **tempered** or power-likelihood posterior. The notes (Result 1) show that it is the unique minimiser over all distributions $\rho$ of
#
# $$J_\eta(\rho) = \mathbb E_\rho\Big[\sum_i \ell(F, f_i)\Big] + \frac{1}{\eta}\,\mathrm{KL}(\rho\,\|\,\pi), \qquad \min_\rho J_\eta = -\frac1\eta\log Z_\eta, \qquad J_\eta(\rho) - J_\eta(\rho_\eta) = \frac1\eta\,\mathrm{KL}(\rho\,\|\,\rho_\eta).$$
#
# Implement:
# 1. `tempered_posterior`: mean and standard deviation in closed form (the normal–normal update of Week 1.9 with the data precision multiplied by $\eta$). It must accept `f` of shape `(..., n)`.
# 2. `gibbs_on_grid`: the same density by brute force on a grid, for any loss, together with $\log Z_\eta$.
# 3. `objective`: $J_\eta(\rho)$ by quadrature for a density given on the grid.
#
# Then check the three statements above for $\eta = 0.25$ against four other candidates, and check that $-\log Z_1$ is minus the log evidence of Week 1.9.

# %%
def tempered_posterior(f, eta, s=S_FRAME, m0=M0, s0=S0):
    """Mean and sd of the posterior proportional to prior x likelihood^eta, for f_i ~ N(F, s^2). f has shape (..., n)."""
    # >>> SOLUTION
    f = np.asarray(f, float)
    prec = 1 / s0**2 + eta * f.shape[-1] / s**2
    return (m0 / s0**2 + eta * f.sum(-1) / s**2) / prec, prec**-0.5
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def total_loss(F_grid, f, s=S_FRAME):
    """Sum over the frames of the negative log likelihood, at every point of the grid."""
    return -stats.norm.logpdf(f[:, None], F_grid[None, :], s).sum(0)

def gibbs_on_grid(loss, log_prior, eta, grid):
    """Density of the Gibbs posterior on a uniform grid, and log Z_eta."""
    # >>> SOLUTION
    log_w = log_prior - eta * loss
    log_Z = special.logsumexp(log_w) + np.log(grid[1] - grid[0])
    return np.exp(log_w - log_Z), float(log_Z)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_on_grid(rho, log_ref, grid):
    """KL(rho || ref) by quadrature; ref is given by its log density."""
    keep = rho > 0
    return float(np.sum(rho[keep] * (np.log(rho[keep]) - log_ref[keep])) * (grid[1] - grid[0]))

def objective(rho, loss, log_prior, eta, grid):
    """J_eta(rho) = E_rho[loss] + KL(rho || prior) / eta."""
    # >>> SOLUTION
    return float(np.sum(rho * loss) * (grid[1] - grid[0])) + kl_on_grid(rho, log_prior, grid) / eta
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_DEMO, ETA_DEMO = 40, 0.25
f_demo = F0 + 2 * S_FRAME * rng.standard_normal(N_DEMO)          # one data set; its true scatter is twice the assumed one (A2)
GRID = np.linspace(-5.0, 7.0, 24_001)
LOG_PRIOR = stats.norm.logpdf(GRID, M0, S0)
LOSS = total_loss(GRID, f_demo)

m_cf, sd_cf = tempered_posterior(f_demo, ETA_DEMO)
rho_gibbs, log_Z = gibbs_on_grid(LOSS, LOG_PRIOR, ETA_DEMO, GRID)
log_rho_gibbs = LOG_PRIOR - ETA_DEMO * LOSS - log_Z               # the same density in logarithms, safe in the far tails
dx = GRID[1] - GRID[0]
m_grid = float(np.sum(GRID * rho_gibbs) * dx)
sd_grid = float(np.sqrt(np.sum((GRID - m_grid) ** 2 * rho_gibbs) * dx))
J_gibbs = objective(rho_gibbs, LOSS, LOG_PRIOR, ETA_DEMO, GRID)
print(f"eta = {ETA_DEMO}: closed form {m_cf:.5f} +- {sd_cf:.5f}; grid {m_grid:.5f} +- {sd_grid:.5f}")
print(f"J(Gibbs) = {J_gibbs:.6f};  -log Z / eta = {-log_Z / ETA_DEMO:.6f}")

m_bayes, sd_bayes = tempered_posterior(f_demo, 1.0)
candidates = {
    "Bayes posterior (eta = 1)": stats.norm.pdf(GRID, m_bayes, sd_bayes),
    "Gibbs, shifted by one sd": stats.norm.pdf(GRID, m_cf + sd_cf, sd_cf),
    "Gibbs, twice as wide": stats.norm.pdf(GRID, m_cf, 2 * sd_cf),
    "the prior": np.exp(LOG_PRIOR),
}
results["a1"] = dict(mean=float(m_cf), sd=float(sd_cf), mean_grid=m_grid, sd_grid=sd_grid, J_gibbs=J_gibbs,
                     minus_log_Z_over_eta=float(-log_Z / ETA_DEMO), gaps={}, kl_over_eta={})
print(f"{'candidate':28s} {'J - J(Gibbs)':>14s} {'KL(rho || Gibbs) / eta':>24s}")
for name, rho in candidates.items():
    gap = objective(rho, LOSS, LOG_PRIOR, ETA_DEMO, GRID) - J_gibbs
    kl = kl_on_grid(rho, log_rho_gibbs, GRID) / ETA_DEMO
    results["a1"]["gaps"][name] = gap
    results["a1"]["kl_over_eta"][name] = kl
    print(f"{name:28s} {gap:14.5f} {kl:24.5f}")

log_evidence = float(stats.multivariate_normal(np.full(N_DEMO, M0), S_FRAME**2 * np.eye(N_DEMO) + S0**2).logpdf(f_demo))
_, log_Z1 = gibbs_on_grid(LOSS, LOG_PRIOR, 1.0, GRID)
results["a1"].update(log_Z1=log_Z1, log_evidence=log_evidence)
print(f"eta = 1: log Z = {log_Z1:.5f}; log evidence of Week 1.9 = {log_evidence:.5f}")

# %% [markdown]
# **Stop and explain.** The Bayes posterior ($\eta = 1$) is a candidate in the table and it loses. In what sense is it still optimal? What do the two terms of $J_\eta$ pull towards, and what does $\eta$ set?

# %% [markdown] solution
# **Answer.** Each $\eta$ defines its own problem, and each Gibbs posterior wins its own: the Bayes posterior minimises $J_1$, where the loss is weighed against the prior at the exchange rate of one nat per nat. The first term of $J_\eta$ alone is minimised by a point mass at the best-fitting $F$; the second alone by the prior. The compromise is a distribution, and $\eta$ is the exchange rate between fit and divergence from the prior: small $\eta$ makes leaving the prior expensive, so the posterior stays wider and closer to it. The gap of any other candidate is exactly its Kullback–Leibler divergence to the Gibbs posterior, divided by $\eta$: the minimiser is unique. At $\eta = 1$ with the log loss the minimum value is minus the log evidence, so the evidence of Week 1.9 is the optimal value of a variational problem. Nothing in the derivation used that the loss was a log likelihood or that the model was right.

# %% [markdown]
# ## A2. The noise is wrong: coverage against the learning rate
#
# The data of A1 came from $f_i \sim \mathcal N(F, (2s)^2)$: the plot is not homogeneous and the frames scatter twice as much as the camera model says. Week 1.9 found 67 % coverage for this case at every $n$.
#
# 1. Implement `coverage`: the fraction of repetitions in which the central 95 % interval of the tempered posterior contains a target.
# 2. Estimate it for $n = 40$ and $\eta = 1, 1/2, 1/4, 1/8, 1/16$ and compare with the prediction $2\Phi\big(1.96\sqrt{\eta^\ast/\eta}\big) - 1$, $\eta^\ast = s^2/\sigma_\text{true}^2 = 1/4$.
# 3. **Information matching.** The learning rate that makes the posterior variance equal to the sampling variance of the estimate can be estimated from the data set itself: $\hat\eta = s^2/\hat\sigma^2$ with the sample variance $\hat\sigma^2$ (notes, Result 3). Implement `eta_information` and find the coverage when every data set uses its own $\hat\eta$.

# %%
def coverage(f, eta, target, s=S_FRAME):
    """Coverage of the central 95 % interval of the tempered posterior. f: (reps, n); eta: scalar or one value per repetition."""
    # >>> SOLUTION
    m, sd = tempered_posterior(f, eta, s)
    return float(np.mean(np.abs(m - target) < Z95 * sd))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def eta_information(f, s=S_FRAME):
    """Learning rate that matches the posterior variance to the estimated sampling variance. f: (..., n)."""
    # >>> SOLUTION
    return s**2 / np.var(f, axis=-1, ddof=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

REPS_A2 = 20_000
f_a2 = F0 + 2 * S_FRAME * rng.standard_normal((REPS_A2, N_DEMO))
results["a2"] = {"coverage": {}, "formula": {}}
print(f"{'eta':>7s} {'coverage':>9s} {'formula':>8s} {'interval half-width':>20s}")
for eta in (1.0, 0.5, 0.25, 0.125, 0.0625):
    cov = coverage(f_a2, eta, F0)
    formula = float(2 * stats.norm.cdf(Z95 * np.sqrt(0.25 / eta)) - 1)
    results["a2"]["coverage"][str(eta)] = cov
    results["a2"]["formula"][str(eta)] = formula
    print(f"{eta:7.4f} {cov:9.3f} {formula:8.3f} {Z95 * tempered_posterior(f_a2[:1], eta)[1]:20.4f}")
eta_hat_a2 = eta_information(f_a2)
results["a2"].update(eta_hat_median=float(np.median(eta_hat_a2)), eta_hat_p05=float(np.quantile(eta_hat_a2, 0.05)),
                     eta_hat_p95=float(np.quantile(eta_hat_a2, 0.95)), coverage_eta_hat=coverage(f_a2, eta_hat_a2, F0),
                     t_prediction=float(2 * stats.t.cdf(Z95, N_DEMO - 1) - 1))
print(f"information matching: median eta-hat {results['a2']['eta_hat_median']:.3f}"
      f" (5 % to 95 %: {results['a2']['eta_hat_p05']:.3f} to {results['a2']['eta_hat_p95']:.3f}),"
      f" coverage {results['a2']['coverage_eta_hat']:.3f}; P(|t_39| < 1.96) = {results['a2']['t_prediction']:.3f}")

# %% [markdown]
# **Stop and explain.** What is the tempered posterior with $\hat\eta$, in the language of Week 1.3? Why does its coverage fall slightly short of 95 %? And why is $\eta = 1/16$ not a "safe" choice?

# %% [markdown] solution
# **Answer.** With a flat prior the tempered posterior is $\mathcal N\big(\bar f, s^2/(\eta n)\big)$. Putting $\hat\eta = s^2/\hat\sigma^2$ gives $\mathcal N(\bar f, \hat\sigma^2/n)$: the estimate with its robust (sandwich) standard error, which in this model is the sample standard error. The assumed $s$ has dropped out. The interval is the $z$-interval with an estimated standard deviation, so its coverage is $P(|t_{39}| < 1.96) = 94.3\,\%$: the learning rate was estimated and its uncertainty was not propagated, the same plug-in effect as for empirical Bayes in Week 1.10. Over-tempering is not safe in any useful sense: at $\eta = 1/16$ the interval is twice as wide as needed and covers 99.99 %, which is as much a wrong statement of uncertainty as 67 % and costs sharpness (Week 1.11). A 95 % interval that covers 99.99 % will be ignored by whoever has to act on it.

# %% [markdown]
# ## A3. The atmosphere is wrong: a flight over sloping ground
#
# **Set-up (teaching model and assumed values).** The UAV holds its altitude above the take-off point while the field slopes, so the height of the sensor above the canopy differs from frame to frame: $h_i \sim U(20\,\text{m}, 60\,\text{m})$. On the way up the light crosses $h_i$ metres of oxygen (Week 1.8):
#
# $$L^\text{s}_{\text{in},i} = \frac{rE_\text{in}}{\pi}\,t_r(h_i) + F\,t_F(h_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal N(0, \sigma_L^2).$$
#
# **The analyst's forward model omits the path:** $L_{\text{in},i} = d\,L_\text{out} + (1 - d)F + \varepsilon_i$ with the ground depth $d = 0.40$, which is the model of A1 for the per-frame retrievals $f_i = (L^\text{s}_{\text{in},i} - d\,L_\text{out})/(1 - d)$. The continuum radiance is taken as known; its noise is part of $s$.
#
# The misspecification now has two parts. The omitted absorption lowers every $f_i$ (a wrong mean), and because the height varies it also adds scatter that the noise model does not contain (a wrong variance).
#
# 1. Complete `simulate_flights`.
# 2. Compute by quadrature over the height: the **pseudo-true** value $F^\ast = \mathbb E[f_i]$ on which the posterior concentrates, the true per-frame scatter $\sigma_\text{true}$, the curvature $A = 1/s^2$ and the score variance $B = \sigma_\text{true}^2/s^4$ of Week 1.3, and $\eta^\ast = A/B$.
# 3. For $n = 10, 40, 160$ frames, estimate the coverage of $F^\ast$ and of the true $F = 1.5$ over a grid of learning rates.
# 4. For each $n$, find the learning rate at which the coverage of the true $F$ reaches 95 %, and the effective number of frames $\eta n$ it corresponds to.

# %%
wl = spectra.grid()
_E = spectra.irradiance(wl)                                   # at the ground, solar zenith angle 30 degrees
_R = spectra.gaussian_response(wl, spectra.IN_CENTRE)
_TAU = spectra.o2_optical_depth(wl, column=1.0, gamma=spectra.GAMMA_SURFACE)
H_TABLE = np.linspace(0.0, 120.0, 61)
_T = np.exp(-np.outer(H_TABLE / spectra.SCALE_HEIGHT_M, _TAU))
TR_TABLE = (_T * (_E * _R)).sum(1) / (_E * _R).sum()
TF_TABLE = (_T * _R).sum(1) / _R.sum()
del _T

def path_terms(h):
    """(t_r, t_F) of Week 1.8 for a path of h metres: in-band transmittance for reflected sunlight and for fluorescence."""
    return np.interp(h, H_TABLE, TR_TABLE), np.interp(h, H_TABLE, TF_TABLE)

H_LO, H_HI = 20.0, 60.0

def simulate_flights(n, reps):
    """In-band radiances at the sensor, shape (reps, n), and the true heights of the frames."""
    h = rng.uniform(H_LO, H_HI, (reps, n))
    # >>> SOLUTION
    t_r, t_F = path_terms(h)
    y = REFL * t_r + F0 * t_F + SIGMA_L * rng.standard_normal((reps, n))
    # === STUB
    #| y = ...   # TODO: the true forward model above, with noise
    # <<< END
    return y, h

def retrieve_no_path(y):
    """The analyst's retrieval: ground depth, no path."""
    return (y - D0 * L_OUT) / (1 - D0)

h_q = np.linspace(H_LO, H_HI, 4001)
f_q = retrieve_no_path(REFL * path_terms(h_q)[0] + F0 * path_terms(h_q)[1])       # noise-free retrieval at each height
# >>> SOLUTION
F_STAR = float(integrate.trapezoid(f_q, h_q) / (H_HI - H_LO))
SD_HEIGHT = float(np.sqrt(integrate.trapezoid((f_q - F_STAR) ** 2, h_q) / (H_HI - H_LO)))
SIGMA_TRUE = float(np.hypot(S_FRAME, SD_HEIGHT))
A_CURV, B_SCORE = 1 / S_FRAME**2, SIGMA_TRUE**2 / S_FRAME**4
ETA_STAR = A_CURV / B_SCORE
# === STUB
#| F_STAR = ...       # TODO: mean of f_q over the height distribution
#| SD_HEIGHT = ...    # TODO: standard deviation of f_q over the height distribution
#| SIGMA_TRUE = ...   # TODO: true scatter of one frame's retrieval
#| A_CURV, B_SCORE = ..., ...   # TODO: curvature of the loss and variance of the score at F_STAR
#| ETA_STAR = ...     # TODO
# <<< END
results["a3"] = dict(F_star=F_STAR, bias=F_STAR - F0, sd_height=SD_HEIGHT, sigma_true=SIGMA_TRUE, eta_star=float(ETA_STAR), by_n={})
print(f"pseudo-true F* = {F_STAR:.4f} (bias {F_STAR - F0:+.4f}, {100 * (F_STAR - F0) / F0:+.1f} % of F)")
print(f"scatter from the height {SD_HEIGHT:.4f}, from the noise {S_FRAME:.2f}: sigma_true = {SIGMA_TRUE:.4f};"
      f" A = {A_CURV:.1f}, B = {B_SCORE:.1f}, eta* = A / B = {ETA_STAR:.3f}")

def eta_for_coverage(f, target, level=0.95, s=S_FRAME):
    """The learning rate at which the simulated coverage of `target` equals `level`."""
    # >>> SOLUTION
    g = lambda log_eta: coverage(f, np.exp(log_eta), target, s) - level
    return float(np.exp(optimize.brentq(g, np.log(1e-5), np.log(10.0), xtol=1e-4)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ETA_GRID = np.logspace(-3.5, 0.5, 41)
REPS_A3 = 10_000
curves = {}
results["a3"]["formula_star_eta1"] = float(2 * stats.norm.cdf(Z95 * np.sqrt(ETA_STAR)) - 1)
print(f"prediction for the coverage of F* at eta = 1: 2 Phi(1.96 sqrt(eta*)) - 1 = {results['a3']['formula_star_eta1']:.3f}")
print(f"\n{'n':>4s} | {'coverage of F*':^32s} | {'coverage of F':^21s} | {'for 95 % of F':^20s}")
print(f"{'':>4s} | {'eta = 1':>9s} {'eta = eta*':>11s} {'95 % at':>10s} | {'eta = 1':>9s} {'eta = eta*':>11s} | {'eta':>9s} {'eta n':>9s}")
for n in (10, 40, 160):
    f = retrieve_no_path(simulate_flights(n, REPS_A3)[0])
    curves[n] = (np.array([coverage(f, e, F_STAR) for e in ETA_GRID]), np.array([coverage(f, e, F0) for e in ETA_GRID]))
    row = dict(star_eta1=coverage(f, 1.0, F_STAR), star_eta_star=coverage(f, ETA_STAR, F_STAR), eta_95_star=eta_for_coverage(f, F_STAR),
               true_eta1=coverage(f, 1.0, F0), true_eta_star=coverage(f, ETA_STAR, F0), eta_95_true=eta_for_coverage(f, F0),
               bias_in_sd=float((F_STAR - F0) / (SIGMA_TRUE / np.sqrt(n))))
    row["n_eff_true"] = row["eta_95_true"] * n
    row["halfwidth_95_true"] = float(Z95 * tempered_posterior(f[:1], row["eta_95_true"])[1])
    results["a3"]["by_n"][str(n)] = row
    print(f"{n:4d} | {row['star_eta1']:9.3f} {row['star_eta_star']:11.3f} {row['eta_95_star']:10.3f} |"
          f" {row['true_eta1']:9.3f} {row['true_eta_star']:11.3f} | {row['eta_95_true']:9.5f} {row['n_eff_true']:9.3f}")
results["a3"]["eta_grid"] = ETA_GRID.tolist()
results["a3"]["curve_star_40"] = curves[40][0].tolist()
results["a3"]["curves_true"] = {str(n): curves[n][1].tolist() for n in curves}

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.axhline(0.95, color="#666666", lw=1, ls=":")
ax.plot(ETA_GRID, curves[40][0], color="#f47230", lw=2, label="of the pseudo-true F* (the same for every n)")
for n, colour in zip((10, 40, 160), ("#84b9f3", "#257de0", "#0e3d7e")):
    ax.plot(ETA_GRID, curves[n][1], color=colour, lw=2, label=f"of the true F, n = {n}")
ax.axvline(ETA_STAR, color="#666666", lw=1)
ax.text(ETA_STAR * 0.93, 0.04, "eta* = A / B", color="#191919", fontsize=9, ha="right")
ax.text(ETA_GRID[-1], 0.96, "nominal 95 %", color="#666666", fontsize=9, va="bottom", ha="right")
ax.set_xscale("log"); ax.set_ylim(0, 1.04)
ax.set_xlabel("learning rate eta"); ax.set_ylabel("coverage of the 95 % interval")
ax.set_title("Simulated flights, path omitted from the forward model", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** One curve passes through 95 % at $\eta^\ast$ for every $n$; the other three do not come near it there. What has tempering repaired, and what not? What does the last column of the table say about the flight of 160 frames?

# %% [markdown] solution
# **Answer.** The posterior concentrates on $F^\ast = 1.135$, the value that the wrong forward model fits best, 24 % below the truth. Around that value the model posterior is too narrow, because the frames scatter by 0.145 and the model says 0.10; the learning rate $\eta^\ast = A/B = 0.48$ widens it by the right factor, and the coverage of $F^\ast$ is 95 % at every $n$. That is the whole of what tempering can do: it corrects the statement of **precision**, how far a repetition of this flight would land from this one. It does nothing for **trueness**. The bias of $-0.365$ is 8, 16 and 32 standard deviations of the mean for the three sample sizes, and the coverage of $F$ is zero at $\eta = 1$ and at $\eta^\ast$.
#
# Coverage of the true $F$ can be forced by tempering harder, but the learning rate needed falls as $1/n$: the product $\eta n$ stays between 0.18 and 0.25. The interval must reach across the bias, and the bias does not shrink with $n$. A flight of 160 frames then counts as a quarter of one frame, the half-width is about 0.4 at every $n$ (at these learning rates the prior carries 4 to 5 % of the weight and is no longer negligible), and the interval is centred in the wrong place, so nearly all of its width on the low side is wasted. No one would choose such an $\eta$ without knowing the bias, and whoever knows the bias should correct it.

# %% [markdown]
# ## A4. Choosing the learning rate from the data: three documented methods
#
# In practice $\eta$ has to come from the data set at hand. Three methods from the literature, each for $n = 40$ frames of the flight of A3:
#
# 1. **Information matching** (Holmes & Walker 2017; Lyddon, Holmes & Walker 2019): `eta_information` of A2.
# 2. **Bootstrap calibration of the coverage** (the criterion of Syring & Martin 2019): choose $\eta$ such that, over bootstrap resamples of the data, the 95 % interval of the tempered posterior contains the estimate from the original data in 95 % of the resamples. Syring and Martin solve for $\eta$ by stochastic approximation; here a bisection on $\log\eta$ does the same job, because the bootstrap coverage falls monotonically with $\eta$.
# 3. **Prediction** (in the spirit of the SafeBayes proposal of Grünwald & van Ommen 2017, which chooses $\eta$ by the log loss of sequential predictions): choose $\eta$ to maximise the leave-one-out log predictive density (Week 1.10; it is minus the logarithmic score of Week 1.11, so larger is better) of the tempered posterior predictive, $f_i \mid f_{-i} \sim \mathcal N\big(m_{-i}(\eta),\ s^2 + v_{-i}(\eta)\big)$.
#
# Implement methods 2 and 3 for one data set. Then, over 4000 simulated flights, report for each method and for plain Bayes: the median $\hat\eta$, the coverage of $F^\ast$ and of $F$, the mean half-width of the interval, and the mean log predictive density of one further frame of the same flight.

# %%
def eta_bootstrap(f, B=200, level=0.95, s=S_FRAME):
    """Bootstrap calibration: eta at which `level` of the resamples' intervals contain the original estimate."""
    n = len(f)
    f_boot = f[rng.integers(0, n, (B, n))]
    centre = f.mean()
    # >>> SOLUTION
    lo, hi = np.log(1e-4), np.log(100.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if coverage(f_boot, np.exp(mid), centre, s) > level:
            lo = mid                    # intervals wider than needed: raise eta
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ETA_LOO_GRID = np.logspace(-4, 1, 101)

def eta_loo(f, grid=ETA_LOO_GRID, s=S_FRAME, m0=M0, s0=S0):
    """Learning rate on `grid` that maximises the leave-one-out log density of the tempered posterior predictive."""
    # >>> SOLUTION
    n = len(f)
    prec = 1 / s0**2 + grid * (n - 1) / s**2                                           # one value per eta
    m = (m0 / s0**2 + grid[None, :] * (f.sum() - f[:, None]) / s**2) / prec             # (n, len(grid))
    score = stats.norm.logpdf(f[:, None], m, np.sqrt(s**2 + 1 / prec)).sum(0)
    return float(grid[np.argmax(score)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_A4, REPS_A4 = 40, 4000
y_a4, _ = simulate_flights(N_A4 + 1, REPS_A4)
f_all = retrieve_no_path(y_a4)
f_a4, f_new = f_all[:, :N_A4], f_all[:, N_A4]                                           # the last frame is kept for scoring
etas = {
    "Bayes (eta = 1)": np.ones(REPS_A4),
    "information matching": eta_information(f_a4),
    "bootstrap calibration": np.array([eta_bootstrap(f) for f in f_a4]),
    "leave-one-out prediction": np.array([eta_loo(f) for f in f_a4]),
}
R_VAR = SIGMA_TRUE**2 / S_FRAME**2
ETA_PRED = 1 / ((N_A4 - 1) * (R_VAR - 1) + R_VAR)
results["a4"] = dict(R=float(R_VAR), eta_pred_formula=float(ETA_PRED), methods={})
print(f"variance ratio R = {R_VAR:.3f}; eta* = 1 / R = {1 / R_VAR:.3f}; predictive optimum 1 / ((n - 1)(R - 1) + R) = {ETA_PRED:.4f}\n")
print(f"{'method':26s} {'median eta':>11s} {'cov. of F*':>11s} {'cov. of F':>10s} {'half-width':>11s} {'log dens.':>10s}")
for name, eta in etas.items():
    m, sd = tempered_posterior(f_a4, eta)
    row = dict(eta_median=float(np.median(eta)), cov_star=coverage(f_a4, eta, F_STAR), cov_true=coverage(f_a4, eta, F0),
               halfwidth=float(np.mean(Z95 * sd)), log_density=float(np.mean(stats.norm.logpdf(f_new, m, np.sqrt(S_FRAME**2 + sd**2)))))
    results["a4"]["methods"][name] = row
    print(f"{name:26s} {row['eta_median']:11.4f} {row['cov_star']:11.3f} {row['cov_true']:10.3f} {row['halfwidth']:11.4f} {row['log_density']:10.3f}")
results["a4"]["log_density_ideal"] = float(-0.5 * np.log(2 * np.pi * np.e * SIGMA_TRUE**2 * (1 + 1 / N_A4)))
print(f"expected log density of a normal predictive with the true variance of a new frame about the flight mean: {results['a4']['log_density_ideal']:.3f}")

# %% [markdown]
# **Stop and explain.** Two methods agree and the third gives a learning rate twenty times smaller. None of them is in error. Explain what each has calibrated. Then: which method noticed that the atmosphere was wrong?

# %% [markdown] solution
# **Answer.** Information matching and bootstrap calibration both ask for an interval for the *parameter* that repetitions of the data would reproduce. They agree near $\eta^\ast = 0.48$ and give 94 % coverage of $F^\ast$ (the shortfall from 95 % is the plug-in effect of A2). The leave-one-out criterion asks for a good forecast of the *next frame*. The model's predictive has variance $s^2 + s^2/(\eta n)$, and the noise term $s^2$ is fixed at half the true variance; the only way $\eta$ can supply the missing variance is by inflating the parameter term until $s^2/(\eta n) \approx \sigma^2_\text{true} - s^2$, which gives $\eta \approx 1/\big((n-1)(R-1) + R\big) = 0.022$. The forecast is then nearly as good as a normal forecast can be (a mean log density of 0.49 against 0.50, and 0.32 for plain Bayes), and the interval for $F$ has become an interval for a frame: four to five times wider than needed, it covers $F^\ast$ in 99.9 % of flights and says nothing about how well the plot mean is known. One number cannot repair both widths. The learning rate is defined only relative to a purpose, and the purpose must be stated with it. The better repair is to put a scale parameter into the model, which fixes both.
#
# None of the three noticed the atmosphere. All of them see only the frames, and the frames contain the scatter caused by the omitted path and no trace of the shift it causes: the coverage of the true $F$ is zero in every row. A bias common to all the data is invisible to any method that calibrates on the same data (Week 1.3 said this of the bootstrap). It takes outside information: the physics of the path, or a reference.

# %% [markdown]
# ## A5. The repaired model
#
# The logged height of each frame is $h_i^\text{rec} = h_i + e_i$, with $e_i \sim \mathcal N(0, u_h^2)$ independent from frame to frame and $u_h = 3$ m (**assumed**). The repaired forward model includes the path (Week 1.8, exact form):
#
# $$f_i^\text{c} = \frac{L^\text{s}_{\text{in},i} - d\,t_r(h_i^\text{rec})\,L_\text{out}}{t_F(h_i^\text{rec}) - d\,t_r(h_i^\text{rec})} .$$
#
# 1. Implement it.
# 2. State the noise of $f_i^\text{c}$ as a budget of two terms evaluated at 40 m: the radiance noise through the retrieval, and the height error through the sensitivity $\partial f^\text{c}/\partial h^\text{rec}$ (numerical derivative).
# 3. Coverage of the true $F$ at $\eta = 1$ for $n = 10, 40, 160$, and the median of the information-matched $\hat\eta$.

# %%
U_H = 3.0

def retrieve_with_path(y, h_rec):
    # >>> SOLUTION
    t_r, t_F = path_terms(h_rec)
    return (y - D0 * t_r * L_OUT) / (t_F - D0 * t_r)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

H_MID = 0.5 * (H_LO + H_HI)
y_mid = REFL * path_terms(H_MID)[0] + F0 * path_terms(H_MID)[1]
# >>> SOLUTION
t_r_mid, t_F_mid = path_terms(H_MID)
s_noise = SIGMA_L / (t_F_mid - D0 * t_r_mid)
c_height = (retrieve_with_path(y_mid, H_MID + 1.0) - retrieve_with_path(y_mid, H_MID - 1.0)) / 2.0
S_CORR = float(np.hypot(s_noise, c_height * U_H))
# === STUB
#| s_noise = ...    # TODO: radiance noise SIGMA_L through the repaired retrieval at H_MID
#| c_height = ...   # TODO: sensitivity of the repaired retrieval to the recorded height, per metre
#| S_CORR = ...     # TODO: combined standard deviation of one repaired retrieval
# <<< END
results["a5"] = dict(s_noise=float(s_noise), c_height=float(c_height), s_corr=S_CORR, by_n={})
print(f"noise term {s_noise:.4f}; height term {abs(c_height):.5f} per metre x {U_H:.0f} m = {abs(c_height) * U_H:.4f}; combined s_c = {S_CORR:.4f}")
print(f"{'n':>4s} {'coverage of F, eta = 1':>23s} {'mean of the estimates':>22s} {'median eta-hat':>15s}")
for n in (10, 40, 160):
    y, h = simulate_flights(n, 4000)
    f_c = retrieve_with_path(y, h + U_H * rng.standard_normal(h.shape))
    row = dict(coverage=coverage(f_c, 1.0, F0, S_CORR), mean=float(tempered_posterior(f_c, 1.0, S_CORR)[0].mean()),
               eta_hat_median=float(np.median(eta_information(f_c, S_CORR))))
    results["a5"]["by_n"][str(n)] = row
    print(f"{n:4d} {row['coverage']:23.3f} {row['mean']:22.4f} {row['eta_hat_median']:15.3f}")

# %% [markdown]
# **Stop and explain.** What does the learning rate estimated from the data say about the repaired model? What would happen if the height error were the same for all frames (a wrong terrain model) instead of independent?

# %% [markdown] solution
# **Answer.** With the path in the forward model and the height error in the noise budget, plain Bayes covers the true $F$ in 95 % of flights at every $n$, and the information-matched learning rate comes out at 1: the curvature and the score variance agree, which is what a correctly specified model looks like (Bernstein–von Mises, Week 1.9). A learning rate near 1 is necessary for a right model, and it is not sufficient: it would also be 1 for a model with a pure bias and the right scatter.
#
# A height error common to all frames would be such a case. Three metres give a shift of $0.0093 \times 3 = 0.028$ in every frame, and no extra scatter. For ten frames that is well inside the interval; for 160 frames the standard deviation of the mean is 0.008 and the shift is more than three of them. The problem of A3 returns on a smaller scale: a common error does not average down, and it must enter as its own term (Weeks 1.1 and 1.6), in Bayesian terms as a parameter with a prior or as a discrepancy term (Week 2.6).

# %% [markdown]
# ## A6. A PAC-Bayes bound, evaluated
#
# A guarantee of a different kind: it holds for any distribution of the data, and it is about the **risk** of a randomised predictor, not about coverage of a parameter.
#
# **Small problem (assumed class distributions).** Pixels are sunlit or shaded (Week 1.8). A pixel is classified as sunlit if its continuum radiance, relative to the sunlit mean, exceeds a threshold $\theta$. Sunlit pixels (70 %) have $x \sim \mathcal N(1.0, 0.25^2)$, shaded ones $x \sim \mathcal N(0.5, 0.20^2)$. The loss is the 0–1 loss; $r_n(\theta)$ is the error rate on $n$ labelled pixels and $R(\theta)$ the true error rate. The prior $\pi$ is uniform on 151 thresholds between 0 and 1.5, and the Gibbs posterior is $\rho_\lambda(\theta) \propto \pi(\theta)\,e^{-\lambda r_n(\theta)}$ (in the notation of A1, $\lambda = \eta n$).
#
# With probability at least $1 - \delta$ over the sample, simultaneously for all distributions $\rho$ on the thresholds (notes, Result 4 and section 7):
#
# - **Catoni**, for one $\lambda$ fixed before the data: $\ \mathbb E_\rho R \le \mathbb E_\rho r_n + \dfrac{\lambda}{8n} + \dfrac{\mathrm{KL}(\rho\,\|\,\pi) + \log(1/\delta)}{\lambda}$;
# - **McAllester**: $\ \mathbb E_\rho R \le \mathbb E_\rho r_n + \sqrt{\dfrac{\mathrm{KL}(\rho\,\|\,\pi) + \log(2\sqrt n/\delta)}{2n}}$;
# - **Maurer–Seeger**: $\ \mathrm{kl}\big(\mathbb E_\rho r_n\,\big\|\,\mathbb E_\rho R\big) \le \dfrac{\mathrm{KL}(\rho\,\|\,\pi) + \log(2\sqrt n/\delta)}{n}$, with $\mathrm{kl}(q\,\|\,p) = q\log\frac qp + (1 - q)\log\frac{1 - q}{1 - p}$.
#
# Implement the Gibbs weights, the discrete KL divergence, the three bounds (the third needs the inverse of $\mathrm{kl}$ in its second argument, by bisection). Use $\delta = 0.05$.
#
# For $n = 100, 1000, 10\,000$: take $\lambda \in \{1, 2, 4, 8, 16\} \times \sqrt n$, pay for choosing among the five by replacing $\delta$ with $\delta/5$ in Catoni's bound, and report the best Catoni bound, the other two bounds for the same $\rho_\lambda$, the true risk of $\rho_\lambda$, and Catoni's bound for $\lambda = n$.

# %%
P_SUN, MU_SUN, SD_SUN, MU_SHADE, SD_SHADE = 0.7, 1.0, 0.25, 0.5, 0.20
THETAS = np.linspace(0.0, 1.5, 151)
PRIOR = np.full(THETAS.size, 1 / THETAS.size)
DELTA = 0.05

def true_risk(theta):
    return P_SUN * stats.norm.cdf((theta - MU_SUN) / SD_SUN) + (1 - P_SUN) * stats.norm.sf((theta - MU_SHADE) / SD_SHADE)

def sample_pixels(n):
    sun = rng.random(n) < P_SUN
    return np.where(sun, MU_SUN + SD_SUN * rng.standard_normal(n), MU_SHADE + SD_SHADE * rng.standard_normal(n)), sun

def empirical_risk(x, sun):
    """Error rate of every threshold on the sample."""
    return np.mean((x[None, :] > THETAS[:, None]) != sun[None, :], axis=1)

def gibbs_weights(r, lam, prior=PRIOR):
    # >>> SOLUTION
    log_w = np.log(prior) - lam * r
    return np.exp(log_w - special.logsumexp(log_w))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_discrete(rho, prior=PRIOR):
    # >>> SOLUTION
    keep = rho > 0
    return float(np.sum(rho[keep] * np.log(rho[keep] / prior[keep])))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def catoni(rho, r, lam, n, delta=DELTA):
    # >>> SOLUTION
    return float(rho @ r + lam / (8 * n) + (kl_discrete(rho) + np.log(1 / delta)) / lam)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mcallester(rho, r, n, delta=DELTA):
    # >>> SOLUTION
    return float(rho @ r + np.sqrt((kl_discrete(rho) + np.log(2 * np.sqrt(n) / delta)) / (2 * n)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_bernoulli(q, p):
    return special.xlogy(q, q / p) + special.xlogy(1 - q, (1 - q) / (1 - p))

def kl_inverse(q, c):
    """Largest p in [q, 1) with kl(q || p) <= c."""
    # >>> SOLUTION
    lo, hi = q, 1.0 - 1e-12
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kl_bernoulli(q, mid) <= c else (lo, mid)
    return float(lo)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def maurer_seeger(rho, r, n, delta=DELTA):
    # >>> SOLUTION
    return kl_inverse(float(rho @ r), (kl_discrete(rho) + np.log(2 * np.sqrt(n) / delta)) / n)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

R_TRUE = true_risk(THETAS)
C_GRID = (1, 2, 4, 8, 16)
results["a6"] = dict(best_threshold=float(THETAS[np.argmin(R_TRUE)]), best_risk=float(R_TRUE.min()), prior_risk=float(PRIOR @ R_TRUE), by_n={})
print(f"best threshold {results['a6']['best_threshold']:.2f} with risk {R_TRUE.min():.4f}; risk of a threshold drawn from the prior {PRIOR @ R_TRUE:.3f}\n")
print(f"{'n':>6s} {'lambda':>7s} {'KL':>6s} {'emp. risk':>10s} {'true risk':>10s} {'Catoni':>8s} {'McAllester':>11s} {'Maurer-Seeger':>14s} {'Catoni, lambda = n':>19s}")
for n in (100, 1000, 10_000):
    x, sun = sample_pixels(n)
    r = empirical_risk(x, sun)
    bounds = [catoni(gibbs_weights(r, c * np.sqrt(n)), r, c * np.sqrt(n), n, DELTA / len(C_GRID)) for c in C_GRID]
    lam = C_GRID[int(np.argmin(bounds))] * np.sqrt(n)
    rho = gibbs_weights(r, lam)
    row = dict(lam=float(lam), c=int(C_GRID[int(np.argmin(bounds))]), kl=kl_discrete(rho), emp=float(rho @ r), true=float(rho @ R_TRUE),
               catoni=float(min(bounds)), mcallester=mcallester(rho, r, n), maurer_seeger=maurer_seeger(rho, r, n),
               catoni_lam_n=catoni(gibbs_weights(r, n), r, n, n), true_lam_n=float(gibbs_weights(r, n) @ R_TRUE),
               erm_union=float(r.min() + np.sqrt(np.log(THETAS.size / DELTA) / (2 * n))))
    # Result 1 again: for fixed lambda, the Gibbs posterior minimises Catoni's bound over rho
    others = [gibbs_weights(r, 0.5 * lam), gibbs_weights(r, 2 * lam), PRIOR, np.eye(THETAS.size)[np.argmin(r)]]
    row["gibbs_minimises_bound"] = bool(all(catoni(o, r, lam, n) > catoni(rho, r, lam, n) for o in others))
    results["a6"]["by_n"][str(n)] = row
    print(f"{n:6d} {lam:7.0f} {row['kl']:6.2f} {row['emp']:10.4f} {row['true']:10.4f} {row['catoni']:8.4f} {row['mcallester']:11.4f}"
          f" {row['maurer_seeger']:14.4f} {row['catoni_lam_n']:19.4f}")

# %% [markdown]
# **How often does it fail?** The bound claims to hold in at least 95 % of samples. Draw 2000 samples of $n = 100$ pixels with $\lambda = 8\sqrt n = 80$ fixed in advance and count how often the true risk of the Gibbs posterior exceeds (a) its empirical risk, (b) Catoni's bound, (c) the Maurer–Seeger bound.

# %%
N_REP, LAM_REP, REPS_A6 = 100, 80.0, 2000
above_emp = above_catoni = above_ms = 0
slack = np.empty(REPS_A6)
for k in range(REPS_A6):
    x, sun = sample_pixels(N_REP)
    r = empirical_risk(x, sun)
    rho = gibbs_weights(r, LAM_REP)
    # >>> SOLUTION
    true = float(rho @ R_TRUE)
    above_emp += true > rho @ r
    above_catoni += true > catoni(rho, r, LAM_REP, N_REP)
    ms = maurer_seeger(rho, r, N_REP)
    above_ms += true > ms
    slack[k] = ms - true
    # === STUB
    #| ...   # TODO: update the three counters, and store the Maurer–Seeger bound minus the true risk in slack[k]
    # <<< END
results["a6"]["repeat"] = dict(frac_true_above_emp=float(above_emp / REPS_A6), violations_catoni=int(above_catoni), violations_ms=int(above_ms),
                               slack_ms_min=float(slack.min()), slack_ms_median=float(np.median(slack)))
print(f"true risk above the empirical risk in {100 * above_emp / REPS_A6:.0f} % of samples")
print(f"violations in {REPS_A6} samples: Catoni {above_catoni}, Maurer-Seeger {above_ms}; allowed by the guarantee: up to {int(DELTA * REPS_A6)}")
print(f"Maurer-Seeger bound minus true risk: smallest {slack.min():.3f}, median {np.median(slack):.3f}")

# %% [markdown]
# **Stop and explain.** How loose are the bounds, and where does the looseness come from? Why is the Catoni bound with $\lambda = n$, the analogue of plain Bayes, so poor? What does a PAC-Bayes bound guarantee that A2 to A5 did not, and what does it leave out that they addressed?

# %% [markdown] solution
# **Answer.** The bounds are valid and not vacuous, and they are loose: for 100 pixels the true risk of 0.14 is bounded by 0.31 to 0.34; for 10 000 pixels the Maurer–Seeger bound is within 0.02 of the truth. In 2000 repetitions Catoni's bound was never violated and the Maurer–Seeger bound once, where a hundred violations were allowed; the median slack of the latter is 0.15 at a risk of 0.14. The looseness has three sources: the bound must hold for every data distribution with losses in $[0, 1]$, while this one has a small variance (Hoeffding's lemma uses the range only; the $\mathrm{kl}$ form uses the variance of a Bernoulli variable and is tighter when the risk is small); it holds for all $\rho$ at once; and Markov's inequality is used once. The price of complexity, $\mathrm{KL}(\rho\,\|\,\pi)$, is a few nats here because the prior was spread over 151 thresholds of which a fair share are good.
#
# With $\lambda = n$ the term $\lambda/(8n)$ is $1/8$ at every sample size, so the bound stays near 0.25 however many pixels are labelled. (For 100 pixels $\lambda = n$ is $10\sqrt n$, inside the range of the grid, and does as well as the rest.) In the worst case over distributions a bounded loss justifies a learning rate $\eta = \lambda/n$ of order $1/\sqrt n$ only: the bound is minimised near $\lambda = \sqrt{8n(\mathrm{KL} + \log(1/\delta))}$. The Gibbs posterior at $\lambda = n$ is not worse in truth; the worst-case guarantee is what becomes weak.
#
# What it gives: a frequentist statement about a posterior that needs no assumption that the model, or the prior, is right. The prior only sets the price. What it leaves out: it bounds the expected loss of predictions drawn from $\rho$; it says nothing about whether an interval for a parameter covers, and nothing about a quantity for which no loss can be evaluated on the sample. For the flight of A3 the loss is evaluated on frames that all carry the same bias, and a bound on the risk of predicting the next biased frame is of no help for $F$.

# %% [markdown]
# ## Part B (optional) — The learning rate of a constant band depth on your reference series
#
# **Own data, about 30 min.** Week 1.8 looked at repeated observations of a non-fluorescent reference (`reference_series:` in the manifest). Take the observations at the most common height and fit the simplest atmosphere model: **the band depth is constant**, $\rho_k \sim \mathcal N(d, u_k^2)$ with $u_k$ from the scatter of the pixels. In the stand-in this model is deliberately wrong: the sun moves during the series.
#
# 1. The flat-prior posterior of $d$: the weighted mean and its model standard deviation.
# 2. The information-matched learning rate. For a weighted mean it is $\hat\eta = (K - 1)/\chi^2$: one over the squared **Birge ratio**, the factor by which metrologists enlarge the uncertainty of an inconsistent set of results.
# 3. The same for a straight line in time.
# 4. How far is the last observation from the constant-depth estimate, in units of the tempered standard deviation, and as a fraction of the tolerance of 0.147 %?

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
series = data.load_reference_series()
own = dict(standin=data.using_standin(), n_obs=len(series))

def ratio_and_uncertainty(frames_in, frames_out, dark_in, dark_out):
    """Signal ratio of the panel and its standard uncertainty from the scatter over pixels and frames (Lab 1.8)."""
    a, b = frames_in.astype(float) - dark_in, frames_out.astype(float) - dark_out
    rho = a.mean() / b.mean()
    return rho, rho * np.sqrt(a.var(ddof=1) / a.size / a.mean() ** 2 + b.var(ddof=1) / b.size / b.mean() ** 2)

if series:
    levels = data.load_calibration()
    dark = {lv.camera: lv.dark_level() for lv in levels if lv.level == levels[-1].level}
    t_all = np.array([e["time_s"] for e in series]) / 60.0
    h_all = np.array([e["height_m"] for e in series])
    rho_all, u_all = np.array([ratio_and_uncertainty(e["frames"]["in"], e["frames"]["out"], dark.get("in", 0.0), dark.get("out", 0.0))
                               for e in series]).T
    values, counts = np.unique(h_all, return_counts=True)
    same = h_all == values[np.argmax(counts)] if np.all(np.isfinite(h_all)) else np.ones(len(series), bool)
    t, rho, u = t_all[same], rho_all[same], u_all[same]
    own["n_used"] = int(same.sum())
    if same.sum() >= 4:
        # >>> SOLUTION
        w = 1 / u**2
        d_hat = float(np.sum(w * rho) / np.sum(w))
        sd_model = float(np.sum(w) ** -0.5)
        chi2_const = float(np.sum(w * (rho - d_hat) ** 2))
        eta_hat = (len(rho) - 1) / chi2_const
        sd_tempered = sd_model / np.sqrt(eta_hat)
        (slope, intercept), _ = np.polyfit(t, rho, 1, w=1 / u, cov="unscaled")
        chi2_line = float(np.sum(w * (rho - (slope * t + intercept)) ** 2))
        eta_line = (len(rho) - 2) / chi2_line
        # === STUB
        #| d_hat, sd_model = ...     # TODO: weighted mean of rho and its model standard deviation
        #| chi2_const = ...          # TODO: chi-square of the constant model
        #| eta_hat = ...             # TODO: information-matched learning rate of the constant model
        #| sd_tempered = ...         # TODO: standard deviation of the tempered posterior
        #| slope, intercept = ...    # TODO: weighted straight line in time
        #| chi2_line, eta_line = ...   # TODO: its chi-square and learning rate
        # <<< END
        own.update(d_hat=d_hat, sd_model_rel=sd_model / d_hat, eta_hat=float(eta_hat), birge=float(eta_hat**-0.5),
                   sd_tempered_rel=float(sd_tempered / d_hat), eta_line=float(eta_line),
                   drift_total_rel=float(slope * (t[-1] - t[0]) / d_hat), last_minus_mean_rel=float((rho[-1] - d_hat) / d_hat), last_in_tempered_sd=float((rho[-1] - d_hat) / sd_tempered),
                   last_over_tolerance=float(abs(rho[-1] - d_hat) / d_hat / 0.00147))
        print(f"{same.sum()} observations; constant depth {d_hat:.5f}, model sd {100 * sd_model / d_hat:.4f} %")
        print(f"constant model: chi-square {chi2_const:.0f} on {len(rho) - 1} degrees of freedom; eta-hat = {eta_hat:.4f};"
              f" Birge ratio {eta_hat**-0.5:.1f}; tempered sd {100 * sd_tempered / d_hat:.3f} %")
        print(f"line in time:   chi-square {chi2_line:.1f} on {len(rho) - 2} degrees of freedom; eta-hat = {eta_line:.2f};"
              f" fitted drift over the series {100 * own['drift_total_rel']:+.2f} %")
        print(f"last observation minus the constant estimate: {100 * own['last_minus_mean_rel']:+.3f} % of the depth ="
              f" {own['last_in_tempered_sd']:+.1f} tempered sd = {own['last_over_tolerance']:.1f} times the tolerance of 0.147 %")
    else:
        print("fewer than four observations at one height: nothing to fit")
else:
    print("the manifest lists no reference series: Part B is skipped")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Which of your processing steps assume a constant where the physics says a function of time, height or position? For each: is there a set of repeated observations from which a learning rate, or a Birge ratio, could be computed?
# - Where do you already inflate uncertainties by a factor chosen to make a consistency check pass? What does that factor repair, and what not?
# - For the quantity you report, which error would be common to all frames of a flight, and which outside information bounds it?

# %% [markdown] solution
# **Pointers.** On the stand-in the constant-depth model has a learning rate of 0.0012: the observations disagree with it by a Birge ratio of 29, because the sun rises by three degrees during the series and the depth drifts by 1.7 %. The tempered posterior is an honest statement about the *average* depth of these twenty minutes, to 0.17 %. It is not a statement about the depth at any particular time: the last observation lies five tempered standard deviations and almost six tolerances away. The line in time has a learning rate near 1 (1.26 from nine degrees of freedom) and needs no tempering. A learning rate far below 1 is a diagnosis that the model is wrong, and the residuals say how; an inflated interval is the repair only when the average is what is wanted. On real data the series also contains changes of illumination that no smooth function of time describes, and the choice between modelling and inflating has to be made term by term.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
