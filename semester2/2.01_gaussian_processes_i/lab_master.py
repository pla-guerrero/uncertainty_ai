# %% [markdown]
# # Lab 2.1 — Gaussian processes from scratch
#
# **Practice, 5 h.** Part A: kernels and priors over functions; the posterior by conditioning, and the same posterior in weight space; the marginal likelihood, its gradient and what it selects; kriging and Kalman smoothing as the same calculation; GPyTorch; an emulator of a toy radiative-transfer function whose intervals are validated. Part B: the flat field of your own cameras as a parametric vignetting model plus a GP.
#
# The oxygen band in `uqcourse.spectra` is a **teaching model** (Week 1.7). The emulator of Part A6 learns that model; nothing here says how a real radiative-transfer code behaves.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.1` marks it.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, optimize, stats
from scipy.stats import qmc

from uqcourse import data, metrics, spectra
from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}

def scaled_sqdist(A, B, ell):
    """Squared distance between every row of A and every row of B, each input divided by its length-scale.

    A, B: (n, D) and (m, D), or 1-D arrays for D = 1. ell: a scalar, or one length-scale per input (D values).
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    A = A[:, None] if A.ndim == 1 else A
    B = B[:, None] if B.ndim == 1 else B
    return (((A[:, None, :] - B[None, :, :]) / ell) ** 2).sum(axis=-1)

# %% [markdown]
# ## A1. Kernels, and priors over functions
#
# A Gaussian process is a distribution over functions such that the values at any finite set of inputs are jointly normal. It is fixed by a mean function (zero here) and a kernel $k(x, x') = \mathrm{Cov}\big(f(x), f(x')\big)$. With $r^2 = \sum_j (x_j - x'_j)^2/\ell_j^2$:
#
# | Kernel | $k/s^2$ | Sample paths |
# |---|---|---|
# | squared exponential | $e^{-r^2/2}$ | infinitely differentiable |
# | Matérn $\nu = 5/2$ | $(1 + \sqrt5 r + \tfrac53 r^2)\,e^{-\sqrt5 r}$ | twice differentiable |
# | Matérn $\nu = 3/2$ | $(1 + \sqrt3 r)\,e^{-\sqrt3 r}$ | once differentiable |
# | Matérn $\nu = 1/2$ (exponential, Ornstein–Uhlenbeck) | $e^{-r}$ | continuous, nowhere differentiable |
#
# 1. Implement the two kernel functions.
# 2. Implement sampling from the prior at a grid of inputs: if $K = LL^\top$ and $\mathbf z \sim \mathcal N(0, I)$ then $L\mathbf z \sim \mathcal N(0, K)$. A small multiple of the identity ("jitter") is added before the factorisation, because a smooth kernel on a dense grid is numerically singular.
# 3. Check the samples: the mean squared increment over a lag $h$ must equal $2\big(k(0) - k(h)\big)$.

# %%
def k_se(A, B, s, ell):
    """Squared-exponential kernel matrix with amplitude s (a standard deviation) and length-scale(s) ell."""
    # >>> SOLUTION
    return s**2 * np.exp(-0.5 * scaled_sqdist(A, B, ell))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def k_matern(A, B, s, ell, nu=2.5):
    """Matérn kernel matrix for nu = 0.5, 1.5 or 2.5."""
    # >>> SOLUTION
    r = np.sqrt(scaled_sqdist(A, B, ell))
    if nu == 0.5:
        return s**2 * np.exp(-r)
    if nu == 1.5:
        return s**2 * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    if nu == 2.5:
        return s**2 * (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)
    raise ValueError("nu must be 0.5, 1.5 or 2.5")
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sample_prior(K, n_samples, rng, jitter=1e-8):
    """n_samples draws from N(0, K), one per row."""
    # >>> SOLUTION
    L = np.linalg.cholesky(K + jitter * np.eye(len(K)))
    return (L @ rng.standard_normal((len(K), n_samples))).T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng_a1 = np.random.default_rng(211)
xg = np.linspace(0.0, 4.0, 201)
LAG = 5                                           # grid steps: h = 0.1
KERNELS = {"squared exponential": lambda A, B: k_se(A, B, 1.0, 1.0),
           "Matern 5/2": lambda A, B: k_matern(A, B, 1.0, 1.0, 2.5),
           "Matern 1/2": lambda A, B: k_matern(A, B, 1.0, 1.0, 0.5)}
results["a1"] = dict(k_at_r1=[float(k_se([0.0], [1.0], 1.0, 1.0)[0, 0])] + [float(k_matern([0.0], [1.0], 1.0, 1.0, nu)[0, 0]) for nu in (2.5, 1.5, 0.5)],
                     increments={})
print("kernel value at r = 1 (SE, Matern 5/2, 3/2, 1/2):", np.round(results["a1"]["k_at_r1"], 4))
fig, ax = plt.subplots(1, 3, figsize=(12, 2.8), sharey=True)
for a, (name, kern) in zip(ax, KERNELS.items()):
    K = kern(xg, xg)
    f = sample_prior(K, 2000, rng_a1)
    msi = float(np.mean((f[:, LAG:] - f[:, :-LAG]) ** 2))
    theory = float(2 * (K[0, 0] - K[0, LAG]))
    results["a1"]["increments"][name] = dict(sampled=msi, theory=theory)
    print(f"{name:20s} mean squared increment over h = 0.1: sampled {msi:.5f}, theory {theory:.5f}")
    a.plot(xg, f[:4].T, lw=0.9); a.set_title(name); a.set_xlabel("x")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The three priors have the same variance and the same length-scale, yet the increments over $h = 0.1$ differ by a factor of about twenty. Which property of the kernel decides the roughness of the samples? What would each prior say about the derivative of the function?

# %% [markdown] solution
# **Answer.** The behaviour of $k$ at the origin. The mean squared increment is $2(k(0) - k(h))$. For the squared exponential and the Matérn 5/2 kernel $k$ is quadratic at the origin, so the increment is of order $h^2$ and the ratio increment over $h$ has a finite variance, $-k''(0)$: the samples have a derivative, with standard deviation $s/\ell$ for the squared exponential and $\sqrt{5/3}\,s/\ell$ for Matérn 5/2. For the exponential kernel $k$ has a kink at the origin, the increment is of order $h$, and the variance of the difference quotient, $2s^2/(\ell h)$, diverges as $h \to 0$: the samples are continuous and nowhere differentiable. The length-scale sets how far correlations reach; the smoothness at the origin sets how the function behaves between neighbouring points. Choosing a kernel is therefore a statement about derivatives, and an emulator of a smooth simulator should not be given a prior that rules derivatives out (nor a flat field with dust specks one that demands infinitely many).

# %% [markdown]
# ## A2. The posterior by conditioning, and the same posterior in weight space
#
# Observations $y_i = f(x_i) + \varepsilon_i$ with $\varepsilon_i \sim \mathcal N(0, \sigma^2)$. The notes derive, from the conditioning of a joint normal distribution,
#
# $$\mathbb E[f_\ast \mid \mathbf y] = \mathbf k_\ast^\top K_y^{-1}\mathbf y, \qquad \mathbb V[f_\ast \mid \mathbf y] = k_{\ast\ast} - \mathbf k_\ast^\top K_y^{-1}\mathbf k_\ast, \qquad K_y = K + \sigma^2 I .$$
#
# Never form $K_y^{-1}$. Factorise $K_y = LL^\top$ once; then $\boldsymbol\alpha = K_y^{-1}\mathbf y$ by two triangular solves (`scipy.linalg.cho_solve`), and with $V = L^{-1}K_\ast^\top$ (`solve_triangular`) the variance is $k_{\ast\ast}$ minus the column sums of $V^2$.
#
# 1. Implement `gp_posterior`.
# 2. Check it on the worked example of the notes: the band depth, as a deviation from its trend in percent, read on a panel at $t = 0$ and $t = 20$ min as $+0.20$ and $-0.10$, with an exponential kernel ($s = 0.30$, $\ell = 30$ min) and noise 0.05. Predict at $t = 10$ and $t = 40$ min. **These hyperparameters are assumed values for illustration.**

# %%
def gp_posterior(K, y, noise, Ks, kss_diag):
    """Posterior mean and variance of the latent function at test inputs.

    K: (n, n) kernel matrix of the training inputs, without noise. noise: standard deviation sigma.
    Ks: (m, n) kernel between test and training inputs. kss_diag: (m,) prior variances at the test inputs.
    """
    # >>> SOLUTION
    L = np.linalg.cholesky(K + noise**2 * np.eye(len(y)))
    alpha = linalg.cho_solve((L, True), y)
    V = linalg.solve_triangular(L, Ks.T, lower=True)
    return Ks @ alpha, kss_diag - (V**2).sum(axis=0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

S_OU, ELL_OU, NOISE_OU = 0.30, 30.0, 0.05
t_obs, y_obs, t_new = np.array([0.0, 20.0]), np.array([0.20, -0.10]), np.array([10.0, 40.0])
m_we, v_we = gp_posterior(k_matern(t_obs, t_obs, S_OU, ELL_OU, 0.5), y_obs, NOISE_OU,
                          k_matern(t_new, t_obs, S_OU, ELL_OU, 0.5), np.full(2, S_OU**2))
results["a2"] = dict(worked_mean=m_we.tolist(), worked_sd=np.sqrt(v_we).tolist())
print(f"t = 10 min: {m_we[0]:+.4f} +- {np.sqrt(v_we[0]):.4f} %     t = 40 min: {m_we[1]:+.4f} +- {np.sqrt(v_we[1]):.4f} %   (requirement 0.147 %)")

# %% [markdown]
# **A data set for the rest of Part A.** The band depth seen through the filter as a function of the angle of incidence $\theta$ (Week 1.7), as a deviation from the on-axis value in percent, measured at 12 angles with noise 0.15 (one pixel of a reference averaged over ten frames, as in the stand-in). The truth comes from the teaching model of the oxygen band.
#
# Predict on a fine grid with the squared-exponential kernel, $s = 4$, $\sigma = 0.15$ and three length-scales. For each, report the root-mean-square error against the truth and the fraction of the grid where the truth lies inside the 95 % band.

# %%
wl = spectra.grid()
E_SUN = spectra.irradiance(wl)                     # solar zenith angle 30 degrees

def depth_deviation(theta_deg):
    """Band depth at angle of incidence theta, as a deviation from the on-axis depth in percent (teaching model)."""
    d = [spectra.band_depth(wl, E_SUN, spectra.shifted_centre(spectra.IN_CENTRE, t), spectra.shifted_centre(spectra.OUT_CENTRE, t))
         for t in np.atleast_1d(theta_deg)]
    return 100 * (np.array(d) / spectra.band_depth(wl, E_SUN) - 1)

rng_a2 = np.random.default_rng(212)
TH = np.linspace(0.2, 3.8, 12)
NOISE = 0.15
y_th = depth_deviation(TH) + NOISE * rng_a2.standard_normal(len(TH))
th_grid = np.linspace(0.0, 4.0, 161)
truth_grid = depth_deviation(th_grid)
S_FIX = 4.0

results["a2"]["by_ell"] = {}
fig, ax = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for a, ell in zip(ax, (0.1, 1.5, 10.0)):
    # >>> SOLUTION
    m, v = gp_posterior(k_se(TH, TH, S_FIX, ell), y_th, NOISE, k_se(th_grid, TH, S_FIX, ell), np.full(len(th_grid), S_FIX**2))
    # === STUB
    #| m, v = ...   # TODO: posterior mean and variance on th_grid
    # <<< END
    sd = np.sqrt(v)
    row = dict(rmse=float(np.sqrt(np.mean((m - truth_grid) ** 2))), coverage=float(np.mean(np.abs(m - truth_grid) < 1.96 * sd)),
               sd_mid=float(sd[80]))
    results["a2"]["by_ell"][str(ell)] = row
    print(f"ell = {ell:5.1f} deg: rmse {row['rmse']:.3f}, truth inside the 95 % band on {100 * row['coverage']:.0f} % of the grid, sd at 2 deg {row['sd_mid']:.3f}")
    a.fill_between(th_grid, m - 1.96 * sd, m + 1.96 * sd, alpha=0.3); a.plot(th_grid, m); a.plot(th_grid, truth_grid, "k", lw=0.6)
    a.plot(TH, y_th, "k.", ms=4); a.set_title(f"length-scale {ell} deg"); a.set_xlabel("angle of incidence (deg)")
ax[0].set_ylabel("depth deviation (%)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **The same model in weight space.** Week 1.9: $f(x) = \boldsymbol\phi(x)^\top\mathbf w$, $\mathbf w \sim \mathcal N(0, V_0)$, with posterior $V_N = (V_0^{-1} + \Phi^\top\Phi/\sigma^2)^{-1}$, $\mathbf m_N = V_N\Phi^\top\mathbf y/\sigma^2$ and predictive mean $\boldsymbol\phi_\ast^\top\mathbf m_N$, variance $\boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast$ for the function. The notes show that this is a GP with kernel $k(x, x') = \boldsymbol\phi(x)^\top V_0\,\boldsymbol\phi(x')$.
#
# Take $M$ Gaussian bumps of width $\ell/\sqrt2$ at centres $c_j$ with spacing $\Delta$, and $V_0 = \dfrac{s^2\Delta}{\sqrt\pi\,\ell/\sqrt2}\,I$.
#
# 1. Implement the weight-space prediction, and confirm that it agrees with `gp_posterior` fed with the kernel $\Phi V_0\Phi^\top$.
# 2. Compare that kernel with the squared-exponential kernel ($s = 4$, $\ell = 1.5$) as $M$ grows.

# %%
def bump_features(x, M, ell, lo=-5.0, hi=9.0):
    """M Gaussian bumps of width ell / sqrt(2) on an even grid from lo to hi. Returns the features and the spacing."""
    centres = np.linspace(lo, hi, M)
    return np.exp(-0.5 * ((np.asarray(x)[:, None] - centres[None, :]) / (ell / np.sqrt(2))) ** 2), centres[1] - centres[0]

def blr_predict(Phi, y, noise, Phi_s, V0):
    """Weight-space posterior mean and variance of the function at the rows of Phi_s (zero prior mean)."""
    # >>> SOLUTION
    VN = np.linalg.inv(np.linalg.inv(V0) + Phi.T @ Phi / noise**2)
    mN = VN @ Phi.T @ y / noise**2
    return Phi_s @ mN, np.einsum("ij,jk,ik->i", Phi_s, VN, Phi_s)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ELL_W = 1.5
results["a2"]["weight_space"] = {}
K_target = k_se(th_grid, TH, S_FIX, ELL_W)
for M in (8, 15, 29, 57):
    Phi, delta = bump_features(TH, M, ELL_W)
    Phi_s, _ = bump_features(th_grid, M, ELL_W)
    V0 = S_FIX**2 * delta / (np.sqrt(np.pi) * ELL_W / np.sqrt(2)) * np.eye(M)
    m_w, v_w = blr_predict(Phi, y_th, NOISE, Phi_s, V0)
    # >>> SOLUTION
    m_f, v_f = gp_posterior(Phi @ V0 @ Phi.T, y_th, NOISE, Phi_s @ V0 @ Phi.T, np.einsum("ij,jk,ik->i", Phi_s, V0, Phi_s))
    # === STUB
    #| m_f, v_f = ...   # TODO: the same prediction from gp_posterior with the kernel Phi V0 Phi^T
    # <<< END
    row = dict(spacing=float(delta), mean_diff=float(np.max(np.abs(m_w - m_f))), var_diff=float(np.max(np.abs(v_w - v_f))),
               kernel_error=float(np.max(np.abs(Phi_s @ V0 @ Phi.T - K_target)) / S_FIX**2))
    results["a2"]["weight_space"][str(M)] = row
    print(f"M = {M:2d} bumps (spacing {delta:.2f}): weight space against function space, largest difference of mean {row['mean_diff']:.1e},"
          f" of variance {row['var_diff']:.1e}; kernel against squared exponential {row['kernel_error']:.1e} of s^2")

# %% [markdown]
# **Stop and explain.** (a) With $\ell = 0.1$ the band is honest but useless, with $\ell = 10$ it is narrow and wrong. Nothing in the posterior formulas warns about either. What is missing? (b) The weight-space and function-space predictions agree to rounding for every $M$. What, then, is gained by the function-space view?

# %% [markdown] solution
# **Answer.** (a) The posterior is conditional on the kernel, as the posterior of Week 1.9 was conditional on the model. With $\ell = 0.1$ the prior says that points 0.3° apart are unrelated: the data inform only their immediate neighbourhood, and between them the band returns to the prior's $\pm 1.96 \times 4$. With $\ell = 10$ the prior says the function is almost a straight line over the field, twelve points determine such a function very well, and the band is narrow around a curve that cannot bend enough. That is the misspecification of Week 1.9 again: a confident statement about the best member of a family that does not contain the truth. What is missing is a judgement of the kernel against the data, which is the marginal likelihood of A3.
#
# (b) Nothing for a fixed finite basis: the two are the same model, and the cheaper one is the one with the smaller matrix ($M \times M$ in weight space, $N \times N$ in function space). The gain is that the function-space formulas need only $k(x, x')$, never the features. The squared-exponential kernel is the limit of infinitely many bumps, and the limit is reached in practice once the spacing is below the bump width: the kernel error is 12 % of $s^2$ with 8 bumps (spacing 2.0, bump width 1.06), $3 \times 10^{-5}$ with 15 and at rounding level from 29 on. In function space that limit costs nothing, the number and placement of basis functions are no longer choices, and priors whose feature space is infinite-dimensional (every Matérn kernel) are as easy as any other.

# %% [markdown]
# ## A3. The marginal likelihood
#
# $$\log p(\mathbf y \mid \theta) = \underbrace{-\tfrac12\mathbf y^\top K_y^{-1}\mathbf y}_{\text{fit}}\ \underbrace{-\,\tfrac12\log\lvert K_y\rvert}_{\text{complexity}}\ -\ \tfrac N2\log 2\pi ,$$
#
# with $\tfrac12\log\lvert K_y\rvert = \sum_i\log L_{ii}$. It is the evidence of Week 1.9 with $XV_0X^\top$ replaced by $K$.
#
# 1. Implement the three terms and tabulate them against the length-scale ($s = 4$, $\sigma = 0.15$ fixed).
# 2. Implement the negative log marginal likelihood of the squared-exponential model and its gradient with respect to $(\log s, \log\ell, \log\sigma)$. The notes derive $\partial_j\log p = \tfrac12\mathrm{tr}\big[(\boldsymbol\alpha\boldsymbol\alpha^\top - K_y^{-1})\,\partial_jK_y\big]$, and here $\partial K_y/\partial\log s = 2K$, $\partial K_y/\partial\log\ell = K \circ R^2$ (element-wise, $R^2$ the scaled squared distances), $\partial K_y/\partial\log\sigma = 2\sigma^2 I$. The cell checks your gradient by finite differences.
# 3. Maximise from three starting points.
# 4. At the maximum, verify the two identities of the notes: $\mathbf y^\top K_y^{-1}\mathbf y = N$, and $\sigma^2 = \lVert\mathbf y - \mathbf m\rVert^2/(N - \gamma)$ with $\gamma = \mathrm{tr}(KK_y^{-1})$.

# %%
def lml_terms(K, y, noise):
    """(fit, complexity, constant): the three terms of the log marginal likelihood."""
    # >>> SOLUTION
    L = np.linalg.cholesky(K + noise**2 * np.eye(len(y)))
    alpha = linalg.cho_solve((L, True), y)
    return float(-0.5 * y @ alpha), float(-np.log(np.diag(L)).sum()), float(-0.5 * len(y) * np.log(2 * np.pi))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def se_nlml_and_grad(logp, X, y):
    """Negative log marginal likelihood of the squared-exponential GP and its gradient; logp = log(s, ell, sigma)."""
    # >>> SOLUTION
    s, ell, sn = np.exp(logp)
    n = len(y)
    R2 = scaled_sqdist(X, X, ell)
    K = s**2 * np.exp(-0.5 * R2)
    L = np.linalg.cholesky(K + sn**2 * np.eye(n))
    alpha = linalg.cho_solve((L, True), y)
    W = np.outer(alpha, alpha) - linalg.cho_solve((L, True), np.eye(n))
    grad = -0.5 * np.array([np.sum(W * 2 * K), np.sum(W * K * R2), 2 * sn**2 * np.trace(W)])
    return float(0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)), grad
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a3"] = dict(by_ell={})
print(f"{'ell':>6s} {'fit':>9s} {'complexity':>11s} {'log p(y)':>9s}")
for ell in (0.1, 0.3, 1.0, 1.5, 3.0, 10.0):
    fit, comp, const = lml_terms(k_se(TH, TH, S_FIX, ell), y_th, NOISE)
    results["a3"]["by_ell"][str(ell)] = dict(fit=fit, complexity=comp, total=fit + comp + const)
    print(f"{ell:6.1f} {fit:9.2f} {comp:11.2f} {fit + comp + const:9.2f}")

p_test = np.log([2.0, 0.7, 0.3])
_, g_analytic = se_nlml_and_grad(p_test, TH, y_th)
g_numeric = np.array([(se_nlml_and_grad(p_test + h, TH, y_th)[0] - se_nlml_and_grad(p_test - h, TH, y_th)[0]) / 2e-6 for h in 1e-6 * np.eye(3)])
results["a3"]["grad_error"] = float(np.max(np.abs(g_analytic - g_numeric) / np.abs(g_numeric)))
print(f"gradient: analytic {g_analytic}, finite differences {g_numeric}")

BOUNDS_SE = [(np.log(0.05), np.log(100.0)), (np.log(0.05), np.log(50.0)), (np.log(1e-3), np.log(10.0))]
# >>> SOLUTION
fits = [optimize.minimize(se_nlml_and_grad, np.log(p0), args=(TH, y_th), jac=True, method="L-BFGS-B", bounds=BOUNDS_SE)
        for p0 in ([4.0, 1.0, 0.15], [1.0, 0.2, 0.02], [2.0, 5.0, 1.5])]
# === STUB
#| fits = ...    # TODO: a list of three scipy.optimize.minimize results (jac=True, method "L-BFGS-B", bounds BOUNDS_SE), one per starting point
# <<< END
best = min(fits, key=lambda r: r.fun)
S_HAT, ELL_HAT, NOISE_HAT = (float(v) for v in np.exp(best.x))
K_hat = k_se(TH, TH, S_HAT, ELL_HAT)
Ky_hat = K_hat + NOISE_HAT**2 * np.eye(len(TH))
alpha_hat = np.linalg.solve(Ky_hat, y_th)
# >>> SOLUTION
gamma = float(np.trace(K_hat @ np.linalg.inv(Ky_hat)))
rss = float(np.sum((y_th - K_hat @ alpha_hat) ** 2))
# === STUB
#| gamma = ...   # TODO: tr(K K_y^{-1}) at the optimum
#| rss = ...     # TODO: squared residuals of the posterior mean at the training inputs
# <<< END
m_hat, v_hat = gp_posterior(K_hat, y_th, NOISE_HAT, k_se(th_grid, TH, S_HAT, ELL_HAT), np.full(len(th_grid), S_HAT**2))
results["a3"].update(s=S_HAT, ell=ELL_HAT, noise=NOISE_HAT, lml=float(-best.fun), optima=[float(-r.fun) for r in fits],
                     yKy=float(y_th @ alpha_hat), gamma=gamma, noise_from_rss=float(np.sqrt(rss / (len(TH) - gamma))),
                     rmse=float(np.sqrt(np.mean((m_hat - truth_grid) ** 2))),
                     coverage=float(np.mean(np.abs(m_hat - truth_grid) < 1.96 * np.sqrt(v_hat))))
print(f"maximum: s = {S_HAT:.3f}, ell = {ELL_HAT:.3f} deg, sigma = {NOISE_HAT:.4f}; log p(y) = {-best.fun:.3f} (three starts: {np.round(results['a3']['optima'], 3)})")
print(f"y' Ky^-1 y = {results['a3']['yKy']:.4f} for N = {len(TH)};  gamma = {gamma:.2f};  sqrt(RSS / (N - gamma)) = {results['a3']['noise_from_rss']:.4f}")
print(f"with these hyperparameters: rmse {results['a3']['rmse']:.3f}, truth inside the 95 % band on {100 * results['a3']['coverage']:.0f} % of the grid")

# %% [markdown]
# **How good are the fitted hyperparameters, and the intervals built on them?** Fitting $\theta$ by maximum marginal likelihood and then using the posterior as if $\theta$ were known is empirical Bayes (Week 1.10). Simulate it: draw a function from a squared-exponential prior with known $\theta_0 = (3.5, 1.6, 0.17)$, observe it at $n$ evenly spaced inputs on an interval of length `span`, fit $\theta$ from a start at $\theta_0$, and predict the function at 25 interior points. Over 300 repetitions record
#
# - the coverage of the 95 % interval for $f$ with the fitted $\theta$, and with $\theta_0$;
# - the 10 % and 90 % quantiles of the fitted length-scale.
#
# Four designs: 6, 12 and 48 points on an interval of 3.6 (2.25 length-scales), and 48 points on an interval four times as long.

# %%
THETA0 = (3.5, 1.6, 0.17)

def plug_in_study(n, span, reps, rng):
    """Return (coverage with fitted theta, coverage with theta0, 10 % and 90 % quantiles of the fitted ell)."""
    # >>> SOLUTION
    s0, ell0, sn0 = THETA0
    x = np.linspace(0.0, span, n)
    xs = np.linspace(0.03 * span, 0.97 * span, 25)
    xa = np.concatenate([x, xs])
    La = np.linalg.cholesky(k_se(xa, xa, s0, ell0) + 1e-8 * np.eye(len(xa)))
    hit_fit, hit_true, ells = [], [], []
    for _ in range(reps):
        f = La @ rng.standard_normal(len(xa))
        y = f[:n] + sn0 * rng.standard_normal(n)
        res = optimize.minimize(se_nlml_and_grad, np.log(THETA0), args=(x, y), jac=True, method="L-BFGS-B", bounds=BOUNDS_SE)
        for theta, hits in ((np.exp(res.x), hit_fit), (THETA0, hit_true)):
            m, v = gp_posterior(k_se(x, x, theta[0], theta[1]), y, theta[2], k_se(xs, x, theta[0], theta[1]), np.full(len(xs), theta[0] ** 2))
            hits.append(np.abs(m - f[n:]) < 1.959964 * np.sqrt(np.maximum(v, 1e-300)))
        ells.append(np.exp(res.x[1]))
    q10, q90 = np.quantile(ells, [0.1, 0.9])
    return float(np.mean(hit_fit)), float(np.mean(hit_true)), float(q10), float(q90)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng_a3 = np.random.default_rng(213)
results["a3"]["plug_in"] = {}
print(f"{'n':>4s} {'span':>5s} {'fitted theta':>13s} {'true theta':>11s} {'fitted ell, 10 % to 90 %':>26s}")
for n, span in ((6, 3.6), (12, 3.6), (48, 3.6), (48, 14.4)):
    c_fit, c_true, q10, q90 = plug_in_study(n, span, 300, rng_a3)
    results["a3"]["plug_in"][f"{n}_{span}"] = dict(coverage_fitted=c_fit, coverage_true=c_true, ell_q10=q10, ell_q90=q90)
    print(f"{n:4d} {span:5.1f} {c_fit:13.3f} {c_true:11.3f} {q10:15.2f} to {q90:5.2f}")

# %% [markdown]
# **Stop and explain.** (a) In the table of terms, which length-scale fits best and which does the marginal likelihood choose? Why are they not the same? (b) With the true hyperparameters the coverage is 95 % for every $n$; with fitted ones it is lower for small $n$. Which guarantee of Week 1.9 is at work in the first column, and what is lost in the second?

# %% [markdown] solution
# **Answer.** (a) The fit term is largest at $\ell = 0.3$ ($-3.0$): a wiggly prior can pass through twelve noisy points whatever they are. The complexity term, $-\tfrac12\log\lvert K_y\rvert$, is minus the log volume of the region of data space to which the model gives probability. A short length-scale makes the twelve values nearly independent with variance 16 each: a large volume, in which any one data set receives little density ($-16.6$ at $\ell = 0.1$). A long length-scale concentrates the probability on nearly linear data sets: the volume is small and the term favourable ($+15.7$ at $\ell = 10$), but the actual data lie outside it and the fit term collapses ($-111$). The sum peaks in between: $-9.5$ at $\ell = 1.5$ in the table, and $-8.99$ at the maximum over all three hyperparameters, $\ell = 1.60$. This is the Occam factor of Week 1.9 with the length-scale in the role of the polynomial degree, and no held-out data were needed. At a maximum over the overall scale the fit term is exactly $-N/2$ for any kernel, so comparing fit terms at the optimum is meaningless: the information is in the determinant.
#
# (b) The column for the true $\theta$ is the statement of Week 1.9 that a credible interval covers exactly when averaged over the prior: the functions are drawn from the prior that the analysis uses, so the coverage is 95 % for any $n$. The other column uses a kernel estimated from the same data and then treated as known. Three hyperparameters from six points is hopeless: the fit often explains the data without noise or with a long length-scale, and the coverage is 58 %. With twelve points it is 90 %, with 48 points 93 %, and it is still 93 % when the 48 points span four times the interval: the loss shrinks slowly. The scatter of the fitted length-scale shows why. Quadrupling the number of points on the same interval hardly narrows it (1.21 to 2.44 against 1.26 to 2.38), while spreading the 48 points over four times the length does (1.41 to 1.85): a quantity that describes variation over a length-scale is learned from the number of length-scales the data span, here 2.25 and 9, not from the number of points. Remedies are those of Week 1.10: integrate over the hyperparameters (the samplers of Week 1.13), or check the intervals on data that were not used for the fit, as A6 does.

# %% [markdown]
# For the parts that follow, a small general-purpose fitter: it minimises any negative log marginal likelihood over log-hyperparameters from several starts, with central-difference gradients. (The default forward differences of `scipy` are too noisy for this objective. GPyTorch, in A5, differentiates automatically.)

# %%
def fit_hyper(nlml, starts, bounds, step=1e-4):
    """Minimise nlml(logp) by L-BFGS-B from each start; returns the best scipy result."""
    def safe(p):
        try:
            return nlml(p)
        except np.linalg.LinAlgError:
            return 1e10
    def jac(p):
        return np.array([(safe(p + h) - safe(p - h)) / (2 * step) for h in step * np.eye(len(p))])
    runs = [optimize.minimize(safe, np.asarray(p0, float), jac=jac, method="L-BFGS-B", bounds=bounds) for p0 in starts]
    return min(runs, key=lambda r: r.fun)

# %% [markdown]
# ## A4. Two other names for the same calculation
#
# **Kriging.** Geostatistics asks for the linear predictor $\hat f_\ast = \mathbf w^\top\mathbf y$ with the smallest mean squared error. With a known (zero) mean the answer is $\mathbf w = K_y^{-1}\mathbf k_\ast$, the GP posterior mean (*simple kriging*). With an unknown constant mean the predictor is required to be unbiased, $\mathbf 1^\top\mathbf w = 1$ (*ordinary kriging*):
#
# $$\begin{pmatrix} K_y & \mathbf 1 \\ \mathbf 1^\top & 0 \end{pmatrix}\begin{pmatrix} \mathbf w \\ \lambda \end{pmatrix} = \begin{pmatrix} \mathbf k_\ast \\ 1 \end{pmatrix}, \qquad \text{variance } k_{\ast\ast} - \mathbf w^\top\mathbf k_\ast - \lambda .$$
#
# The notes show that this is the GP with a flat prior on a constant, that is with the kernel $k + b^2$ as $b \to \infty$.
#
# Six panel readings with a common offset of $+0.5$ %. Implement ordinary kriging, and compare with simple kriging and with the GP whose kernel is $k + b^2$, $b^2 = 10^4$, near the data and far from them.

# %%
def ordinary_kriging(K, y, noise, ks, kss):
    """Weights, prediction and variance of ordinary kriging at one point. ks: (n,) kernel to the training inputs."""
    # >>> SOLUTION
    n = len(y)
    A = np.block([[K + noise**2 * np.eye(n), np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    sol = np.linalg.solve(A, np.append(ks, 1.0))
    w, lam = sol[:n], sol[n]
    return w, float(w @ y), float(kss - w @ ks - lam)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng_a4 = np.random.default_rng(214)
t_k = np.array([0.0, 7.0, 15.0, 31.0, 40.0, 52.0])
K_k = k_matern(t_k, t_k, S_OU, ELL_OU, 0.5)
y_k = 0.5 + np.linalg.cholesky(K_k) @ rng_a4.standard_normal(6) + NOISE_OU * rng_a4.standard_normal(6)
B2 = 1e4
results["a4"] = dict(kriging={})
for label, t_star in (("near", 24.0), ("far", 400.0)):
    ks = k_matern([t_star], t_k, S_OU, ELL_OU, 0.5)[0]
    w_ok, m_ok, v_ok = ordinary_kriging(K_k, y_k, NOISE_OU, ks, S_OU**2)
    w_sk = np.linalg.solve(K_k + NOISE_OU**2 * np.eye(6), ks)
    m_sk, v_sk = gp_posterior(K_k, y_k, NOISE_OU, ks[None, :], np.array([S_OU**2]))
    m_gp, v_gp = gp_posterior(K_k + B2, y_k, NOISE_OU, ks[None, :] + B2, np.array([S_OU**2 + B2]))
    results["a4"]["kriging"][label] = dict(sum_w_simple=float(w_sk.sum()), sum_w_ordinary=float(w_ok.sum()), mean_simple=float(m_sk[0]),
                                           mean_ordinary=m_ok, sd_simple=float(np.sqrt(v_sk[0])), sd_ordinary=float(np.sqrt(v_ok)),
                                           mean_gp_flat=float(m_gp[0]), sd_gp_flat=float(np.sqrt(v_gp[0])))
    print(f"{label:4s} (t = {t_star:5.0f} min): simple {m_sk[0]:+.4f} +- {np.sqrt(v_sk[0]):.4f} (weights sum to {w_sk.sum():.3f});"
          f" ordinary {m_ok:+.4f} +- {np.sqrt(v_ok):.4f} (sum {w_ok.sum():.3f}); GP with k + b^2: {m_gp[0]:+.4f} +- {np.sqrt(v_gp[0]):.4f}")
print(f"mean of the six readings: {y_k.mean():+.4f}")

# %% [markdown]
# **Kalman smoothing.** For the exponential kernel in one dimension the notes show that the process is Markov: at sorted times $t_1 < \dots < t_n$,
#
# $$f_1 \sim \mathcal N(0, s^2), \qquad f_k = a_kf_{k-1} + q_k, \quad a_k = e^{-(t_k - t_{k-1})/\ell}, \quad q_k \sim \mathcal N\big(0,\ s^2(1 - a_k^2)\big),$$
#
# has exactly the covariance $s^2e^{-\lvert t_i - t_j\rvert/\ell}$. The posterior given $y_k = f_k + \varepsilon_k$ can then be computed by one forward and one backward pass (the filter and smoother themselves are derived in Week 2.5; here they are a recipe):
#
# - predict: $m_k^- = a_km_{k-1}$, $P_k^- = a_k^2P_{k-1} + Q_k$ (for $k = 1$: $m_1^- = 0$, $P_1^- = s^2$);
# - update: $S_k = P_k^- + \sigma^2$, $G_k = P_k^-/S_k$, $m_k = m_k^- + G_k(y_k - m_k^-)$, $P_k = (1 - G_k)P_k^-$; the log marginal likelihood is $\sum_k -\tfrac12\big[\log(2\pi S_k) + (y_k - m_k^-)^2/S_k\big]$;
# - backward, from $k = n - 1$ down: $C_k = P_ka_{k+1}/P_{k+1}^-$, $m_k^s = m_k + C_k(m_{k+1}^s - m_{k+1}^-)$, $P_k^s = P_k + C_k^2(P_{k+1}^s - P_{k+1}^-)$.
#
# Implement it and compare with `gp_posterior` and `lml_terms` on 60 irregular times. Then time both on 2000 points.

# %%
def kalman_smoother_ou(t, y, s, ell, noise):
    """Posterior mean and variance of an exponential-kernel GP at sorted times t, and the log marginal likelihood, in O(n)."""
    # >>> SOLUTION
    n = len(t)
    a = np.concatenate([[0.0], np.exp(-np.diff(t) / ell)])
    Q = s**2 * (1 - a**2)
    mp, Pp, m, P = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    lml = 0.0
    for k in range(n):
        mp[k] = a[k] * m[k - 1] if k else 0.0
        Pp[k] = a[k] ** 2 * P[k - 1] + Q[k] if k else s**2
        S = Pp[k] + noise**2
        G = Pp[k] / S
        m[k] = mp[k] + G * (y[k] - mp[k])
        P[k] = (1 - G) * Pp[k]
        lml += -0.5 * (np.log(2 * np.pi * S) + (y[k] - mp[k]) ** 2 / S)
    ms, Ps = m.copy(), P.copy()
    for k in range(n - 2, -1, -1):
        C = P[k] * a[k + 1] / Pp[k + 1]
        ms[k] = m[k] + C * (ms[k + 1] - mp[k + 1])
        Ps[k] = P[k] + C**2 * (Ps[k + 1] - Pp[k + 1])
    return ms, Ps, float(lml)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ou_series(n, t_max, rng):
    """Irregular times and noisy readings of an exponential-kernel GP, simulated through its Markov form."""
    t = np.sort(rng.uniform(0.0, t_max, n))
    f = np.empty(n)
    f[0] = S_OU * rng.standard_normal()
    for k in range(1, n):
        a = np.exp(-(t[k] - t[k - 1]) / ELL_OU)
        f[k] = a * f[k - 1] + S_OU * np.sqrt(1 - a**2) * rng.standard_normal()
    return t, f + NOISE_OU * rng.standard_normal(n)

t60, y60 = ou_series(60, 120.0, rng_a4)
K60 = k_matern(t60, t60, S_OU, ELL_OU, 0.5)
m_gp60, v_gp60 = gp_posterior(K60, y60, NOISE_OU, K60, np.full(60, S_OU**2))
m_ks, v_ks, lml_ks = kalman_smoother_ou(t60, y60, S_OU, ELL_OU, NOISE_OU)
results["a4"]["kalman"] = dict(mean_diff=float(np.max(np.abs(m_gp60 - m_ks))), var_diff=float(np.max(np.abs(v_gp60 - v_ks))),
                               lml_gp=float(sum(lml_terms(K60, y60, NOISE_OU))), lml_kalman=lml_ks)
print(f"60 points: largest difference of the means {results['a4']['kalman']['mean_diff']:.1e}, of the variances {results['a4']['kalman']['var_diff']:.1e};"
      f" log p(y) {results['a4']['kalman']['lml_gp']:.6f} (Cholesky) and {lml_ks:.6f} (filter)")

t2k, y2k = ou_series(2000, 4000.0, rng_a4)
tic = time.perf_counter()
K2k = k_matern(t2k, t2k, S_OU, ELL_OU, 0.5)
m_gp2k, _ = gp_posterior(K2k, y2k, NOISE_OU, K2k, np.full(2000, S_OU**2))
t_chol = time.perf_counter() - tic
tic = time.perf_counter()
m_ks2k, _, _ = kalman_smoother_ou(t2k, y2k, S_OU, ELL_OU, NOISE_OU)
t_kalman = time.perf_counter() - tic
results["a4"]["kalman"].update(mean_diff_2000=float(np.max(np.abs(m_gp2k - m_ks2k))), seconds_cholesky=t_chol, seconds_kalman=t_kalman)
print(f"2000 points: Cholesky {t_chol:.2f} s, filter and smoother {t_kalman:.3f} s (an interpreted loop), largest difference of the means {results['a4']['kalman']['mean_diff_2000']:.1e}")
del K2k

# %% [markdown]
# **Stop and explain.** (a) Far from the data the simple-kriging prediction is 0 and the ordinary-kriging prediction is not. Where does the ordinary-kriging value come from, and why is its uncertainty larger than $s$? (b) The filter never builds an $n \times n$ matrix and still returns the same posterior. Which property of the exponential kernel makes that possible, and would it work for the squared exponential?

# %% [markdown] solution
# **Answer.** (a) Simple kriging knows the mean is zero, so where the data say nothing it returns zero with the prior's standard deviation $s = 0.30$. Ordinary kriging does not know the mean: far away its weights still sum to one, and the prediction is the generalised-least-squares estimate of the constant from the six readings (close to, and not equal to, their arithmetic mean, because clustered readings share information). Its variance is $s^2$ plus the variance of that estimate: the unknown mean is one more source of uncertainty, and it does not decay with distance. Adding $b^2$ to the kernel says the same thing in GP language: a constant with prior variance $b^2$. The three columns differ by terms of order $1/b^2$.
#
# (b) The Markov property: given the value at $t_k$, the future is independent of the past, because $k(t_i, t_j) = k(t_i, t_k)\,k(t_k, t_j)/s^2$ for $t_i < t_k < t_j$. The inverse of $K$ is then tridiagonal and all the information in the past is carried by two numbers, a mean and a variance. Every Matérn kernel with half-integer $\nu$ has the same property for a state of $\nu + \tfrac12$ components (the function and its derivatives), so Matérn 5/2 needs a three-component state. The squared exponential is not Markov for any finite state: it is the limit $\nu \to \infty$, and can only be approximated. In one dimension, time series of any length are therefore cheap; the $O(n^3)$ cost of GPs is a property of scattered inputs in two or more dimensions, which is where Week 2.2 starts.

# %% [markdown]
# ## A5. The same model in GPyTorch
#
# `gpytorch.models.ExactGP` with a zero mean, `ScaleKernel(RBFKernel())` and a `GaussianLikelihood` is the model of A3. Its parameters are `covar_module.outputscale` $= s^2$, `covar_module.base_kernel.lengthscale` $= \ell$ and `likelihood.noise` $= \sigma^2$; `ExactMarginalLogLikelihood` returns $\log p(\mathbf y)$ **divided by $N$**.
#
# 1. Build the model in double precision, set the three hyperparameters to $(4, 1.5, 0.15)$, and compare the marginal likelihood and the posterior on the grid with your own.
# 2. Maximise the marginal likelihood with Adam (learning rate 0.1) from GPyTorch's defaults. Record the hyperparameters and $\log p(\mathbf y)$ after 300 steps, a common choice in tutorials, and after 3000, and compare with the maximum of A3.

# %%
import torch
import gpytorch

torch.set_num_threads(1)
torch.manual_seed(215)

# >>> SOLUTION
class ExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

x_t, y_t = torch.tensor(TH[:, None]), torch.tensor(y_th)
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExactGP(x_t, y_t, likelihood).double()
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

model.covar_module.outputscale, model.covar_module.base_kernel.lengthscale, likelihood.noise = S_FIX**2, 1.5, NOISE**2
model.train(); likelihood.train()
lml_lib = float(mll(model(x_t), y_t).detach()) * len(TH)
model.eval(); likelihood.eval()
with torch.no_grad():
    post = model(torch.tensor(th_grid[:, None]))
    m_lib, v_lib = post.mean.numpy(), post.variance.numpy()

torch.manual_seed(215)
likelihood2 = gpytorch.likelihoods.GaussianLikelihood()
model2 = ExactGP(x_t, y_t, likelihood2).double()
mll2 = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood2, model2)
model2.train(); likelihood2.train()
optimiser = torch.optim.Adam(model2.parameters(), lr=0.1)
adam = {}
for step in range(1, 3001):
    optimiser.zero_grad()
    loss = -mll2(model2(x_t), y_t)
    loss.backward()
    optimiser.step()
    if step in (300, 3000):
        adam[step] = dict(theta=[float(model2.covar_module.outputscale.detach()) ** 0.5, float(model2.covar_module.base_kernel.lengthscale.detach()),
                                 float(likelihood2.noise.detach()) ** 0.5], lml=-float(loss.detach()) * len(TH))
# === STUB
#| lml_lib = ...                # TODO: log p(y) from GPyTorch at (4, 1.5, 0.15)
#| m_lib, v_lib = ...           # TODO: posterior mean and variance of f on th_grid (numpy arrays)
#| adam = ...                   # TODO: {300: dict(theta=[s, ell, sigma], lml=log p(y)), 3000: the same} along one Adam run
# <<< END
m_own, v_own = gp_posterior(k_se(TH, TH, S_FIX, 1.5), y_th, NOISE, k_se(th_grid, TH, S_FIX, 1.5), np.full(len(th_grid), S_FIX**2))
results["a5"] = dict(lml_library=lml_lib, lml_own=float(sum(lml_terms(k_se(TH, TH, S_FIX, 1.5), y_th, NOISE))),
                     mean_diff=float(np.max(np.abs(m_lib - m_own))), var_diff=float(np.max(np.abs(v_lib - v_own))),
                     adam_300=adam[300], adam_3000=adam[3000], version=gpytorch.__version__)
print(f"GPyTorch {gpytorch.__version__}: log p(y) {lml_lib:.5f} against {results['a5']['lml_own']:.5f}; largest difference of mean {results['a5']['mean_diff']:.1e}, of variance {results['a5']['var_diff']:.1e}")
for step in (300, 3000):
    th = adam[step]["theta"]
    print(f"after {step:4d} Adam steps: s = {th[0]:.3f}, ell = {th[1]:.3f}, sigma = {th[2]:.4f}, log p(y) = {adam[step]['lml']:.3f}")
print(f"maximum found in A3:     s = {S_HAT:.3f}, ell = {ELL_HAT:.3f}, sigma = {NOISE_HAT:.4f}, log p(y) = {results['a3']['lml']:.3f}")

# %% [markdown]
# **Stop and explain.** At fixed hyperparameters the library reproduces your numbers to rounding. What does the optimisation run show? List three more things the library does differently or by default that would change a result if you did not know about them.

# %% [markdown] solution
# **Answer.** First, what the run itself shows: after 300 Adam steps the length-scale and the noise are within 8 % of the maximum, but $s$ is 2.60 against 3.48 and $\log p(\mathbf y)$ is 0.30 lower. The marginal likelihood is almost flat along a ridge on which $s$ and $\ell$ grow together, a first-order method crawls along it, and it takes 3000 steps to agree to 0.1 %. A loss curve that has stopped falling visibly is not a maximum. Then: (1) it parametrises variances, not standard deviations (`outputscale` $= s^2$, `noise` $= \sigma^2$), and optimises unconstrained "raw" parameters passed through a softplus; the noise variance is bounded below by $10^{-4}$ by default, which is too high for a deterministic simulator whose outputs have been standardised (A6 uses $10^{-8}$) and must be changed there. (2) The objective is divided by $N$; comparing it with a hand-computed log marginal likelihood, or between data sets of different size, needs the factor back. (3) The default precision is single, in which a smooth kernel matrix with small noise is numerically singular; the factorisation then fails or is rescued by added jitter ($10^{-6}$ in single precision), which acts as noise you did not ask for. `.double()` is not optional for exact GPs with small noise. Further: the default mean in most examples is a learned constant, not zero; predictions from `model(x)` are for the latent $f$, and `likelihood(model(x))` adds the noise; above 800 points the library switches by default from Cholesky to conjugate gradients with a stochastic estimate of the log determinant, so the marginal likelihood becomes approximate.

# %% [markdown]
# ## A6. An emulator of a toy radiative-transfer function, with validated intervals
#
# The band depth seen by a pixel depends on the sun and on the pixel's angle of incidence: $d(\theta_s, \theta)$ with the solar zenith angle $\theta_s \in [20°, 60°]$ and $\theta \in [0°, 4°]$. Here it is computed by the teaching model in a few milliseconds. Treat it as if each run took an hour: the aim is a surrogate that returns $d$ with an uncertainty, from as few runs as possible, and the requirement is the one of Week 1.7, $d$ to 0.147 %.
#
# **Design.** A Latin hypercube of $n$ runs. **Standardise**: inputs to the unit square, outputs to zero mean and unit standard deviation; the fitted length-scales then read as fractions of the input range. **Kernel.** One length-scale per input. The simulator is deterministic, so the noise term is a small *nugget*, fitted with a floor of $10^{-4}$ of the output's standard deviation (about 0.001 % of $d$, a hundred times below the requirement). The floor keeps $K_y$ factorisable: a smooth kernel on 80 points has a condition number beyond $10^{13}$ even with it.
#
# 1. Implement the negative log marginal likelihood for a given kernel function, and the leave-one-out predictions in closed form: with $\boldsymbol\alpha = K_y^{-1}\mathbf y$, $y_i - \mu_{-i} = \alpha_i/[K_y^{-1}]_{ii}$ and $\sigma_{-i}^2 = 1/[K_y^{-1}]_{ii}$ (problem P5).
# 2. For $n = 10, 20, 40, 80$ and the squared-exponential and Matérn 5/2 kernels, fit the hyperparameters and validate on 400 held-out runs: root-mean-square and largest relative error, coverage of the 95 % interval, standard deviation of the standardised errors $z$, mean log score and CRPS (Week 1.11). Next to them, the standard deviation of the leave-one-out standardised errors, which needs no held-out runs.
# 3. Repeat the 40-run emulators for six different designs: how much do coverage and largest error depend on where the runs happened to fall?
# 4. Compare successive squared-exponential emulators with each other (20 against 40 runs, 40 against 80): a check that needs no held-out truth.
# 5. For the squared-exponential emulator with 40 runs: the PIT histogram, and one prediction outside the design, at $\theta_s = 70°$.

# %%
LO, HI = np.array([20.0, 0.0]), np.array([60.0, 4.0])
NUGGET_FLOOR = 1e-4            # in units of the output's standard deviation

def toy_rt(X):
    """Band depth for each row (solar zenith angle, angle of incidence on the filter), both in degrees. Teaching model."""
    out = []
    for sza, theta in np.atleast_2d(X):
        E = spectra.irradiance(wl, sza)
        out.append(spectra.band_depth(wl, E, spectra.shifted_centre(spectra.IN_CENTRE, theta), spectra.shifted_centre(spectra.OUT_CENTRE, theta)))
    return np.array(out)

def latin_hypercube(n, seed):
    return qmc.scale(qmc.LatinHypercube(d=2, seed=seed).random(n), LO, HI)

def nlml_generic(logp, kern, U, z):
    """Negative log marginal likelihood; logp = log(s, ell_1, ell_2, nugget), kern(A, B, s, ell) a kernel function."""
    # >>> SOLUTION
    s, nugget = np.exp(logp[0]), np.exp(logp[-1])
    return -sum(lml_terms(kern(U, U, s, np.exp(logp[1:-1])), z, nugget))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def loo_standardised(Ky, y):
    """Leave-one-out standardised errors (y_i - mu_-i) / sigma_-i from one inverse."""
    # >>> SOLUTION
    Kinv = np.linalg.inv(Ky)
    return (Kinv @ y) / np.sqrt(np.diag(Kinv))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

class Emulator:
    """A GP emulator with standardised inputs and outputs. Hyperparameters by maximum marginal likelihood."""

    BOUNDS = [(-3.0, 5.0), (-3.0, 4.0), (-3.0, 4.0), (np.log(NUGGET_FLOOR), 0.0)]       # log of s, ell_1, ell_2, nugget

    def __init__(self, X, y, kern, seed=0):
        self.kern, self.mu, self.sd = kern, y.mean(), y.std()
        self.U, self.z = (X - LO) / (HI - LO), (y - y.mean()) / y.std()
        rng = np.random.default_rng(seed)
        starts = [np.log([1.0, 0.5, 0.5, 1e-3])] + [np.log([1.0, 0.5, 0.5, 1e-3]) + rng.normal(0, 0.7, 4) for _ in range(3)]
        res = fit_hyper(lambda p: nlml_generic(p, kern, self.U, self.z), starts, self.BOUNDS)
        self.logp, self.lml = res.x, -res.fun
        self.s, self.ell, self.nugget = np.exp(res.x[0]), np.exp(res.x[1:-1]), np.exp(res.x[-1])
        self.K = kern(self.U, self.U, self.s, self.ell)

    def predict(self, X):
        """Mean and standard deviation of the simulator output at the rows of X (original units)."""
        Us = (np.atleast_2d(X) - LO) / (HI - LO)
        m, v = gp_posterior(self.K, self.z, self.nugget, self.kern(Us, self.U, self.s, self.ell), np.full(len(Us), self.s**2))
        return self.mu + self.sd * m, self.sd * np.sqrt(np.maximum(v, 0.0) + self.nugget**2)

    def loo(self):
        return loo_standardised(self.K + self.nugget**2 * np.eye(len(self.z)), self.z)

EMU_KERNELS = {"se": k_se, "matern52": lambda A, B, s, ell: k_matern(A, B, s, ell, 2.5)}
X_test = latin_hypercube(400, seed=2160)
y_test = toy_rt(X_test)
results["a6"] = {name: {} for name in EMU_KERNELS}
emulators = {}
print(f"{'kernel':>9s} {'n':>3s} {'rmse %':>8s} {'max %':>7s} {'coverage':>9s} {'sd of z':>8s} {'loo sd':>7s} {'log score':>10s} {'crps':>9s}   length-scales, nugget")
for name, kern in EMU_KERNELS.items():
    for n in (10, 20, 40, 80):
        X_train = latin_hypercube(n, seed=216)
        emu = Emulator(X_train, toy_rt(X_train), kern)
        emulators[name, n] = emu
        # >>> SOLUTION
        m, sd = emu.predict(X_test)
        zscore = (y_test - m) / sd
        row = dict(rmse_rel=float(np.sqrt(np.mean(((m - y_test) / y_test) ** 2))), max_rel=float(np.max(np.abs((m - y_test) / y_test))),
                   coverage=metrics.empirical_coverage(m - 1.96 * sd, m + 1.96 * sd, y_test), sd_z=float(zscore.std()),
                   log_score=float(np.mean(-stats.norm.logpdf(y_test, m, sd))), crps=float(np.mean(metrics.crps_gaussian(m, sd, y_test))))
        # === STUB
        #| row = dict(rmse_rel=..., max_rel=..., coverage=..., sd_z=..., log_score=..., crps=...)   # TODO: validation on (X_test, y_test)
        # <<< END
        row.update(ell=emu.ell.tolist(), nugget=float(emu.nugget), s=float(emu.s), loo_sd_z=float(emu.loo().std()))
        results["a6"][name][str(n)] = row
        print(f"{name:>9s} {n:3d} {100 * row['rmse_rel']:8.4f} {100 * row['max_rel']:7.3f} {row['coverage']:9.3f} {row['sd_z']:8.2f} {row['loo_sd_z']:7.2f}"
              f" {row['log_score']:10.2f} {row['crps']:9.2e}   {np.round(emu.ell, 2)}, {emu.nugget:.1e}")

results["a6"]["designs"] = {name: dict(coverage=[], max_rel=[]) for name in EMU_KERNELS}
for seed in range(216, 222):                       # six designs of 40 runs; the first is the one above
    X_train = latin_hypercube(40, seed=seed)
    y_train = toy_rt(X_train)
    for name, kern in EMU_KERNELS.items():
        m, sd = Emulator(X_train, y_train, kern).predict(X_test)
        results["a6"]["designs"][name]["coverage"].append(metrics.empirical_coverage(m - 1.96 * sd, m + 1.96 * sd, y_test))
        results["a6"]["designs"][name]["max_rel"].append(float(np.max(np.abs((m - y_test) / y_test))))
for name in EMU_KERNELS:
    dsg = results["a6"]["designs"][name]
    print(f"{name:>9s}, six designs of 40 runs: coverage {np.round(dsg['coverage'], 2)}, largest error in % {np.round(100 * np.array(dsg['max_rel']), 3)}")

z_loo = loo_standardised(Ky_hat, y_th)             # the closed form against refitting, on the well-conditioned data of A3
keep = np.arange(len(TH)) != 0
m0, v0 = gp_posterior(K_hat[np.ix_(keep, keep)], y_th[keep], NOISE_HAT, K_hat[:1, keep], np.array([S_HAT**2]))
brute = float((y_th[0] - m0[0]) / np.sqrt(v0[0] + NOISE_HAT**2))
doubling = {}
for n_small, n_large in ((20, 40), (40, 80)):      # a check that needs no held-out truth: successive emulators against each other
    diff = emulators["se", n_small].predict(X_test)[0] / emulators["se", n_large].predict(X_test)[0] - 1
    doubling[f"{n_small}_{n_large}"] = float(np.max(np.abs(diff)))
    print(f"squared exponential: largest difference between the {n_small}- and the {n_large}-run emulator {100 * doubling[f'{n_small}_{n_large}']:.3f} %"
          f" (true largest error of the {n_small}-run emulator: {100 * results['a6']['se'][str(n_small)]['max_rel']:.3f} %)")
emu = emulators["se", 40]
m40, sd40 = emu.predict(X_test)
pit = metrics.pit_gaussian(m40, sd40, y_test)
x_out = np.array([[70.0, 2.0]])
m_out, sd_out = emu.predict(x_out)
truth_out = float(toy_rt(x_out)[0])
results["a6"]["checks"] = dict(loo_first=float(z_loo[0]), loo_first_brute=brute,
                               pit_counts=np.histogram(pit, bins=10, range=(0, 1))[0].tolist(),
                               sd_rel_median=float(np.median(sd40 / m40)), s=float(emu.s), doubling=doubling,
                               nugget_floor_rel=float(NUGGET_FLOOR * emulators["se", 80].sd / y_test.mean()),
                               condition=float(np.linalg.cond(emu.K + emu.nugget**2 * np.eye(40))),
                               outside=dict(truth=truth_out, mean=float(m_out[0]), sd=float(sd_out[0]), rel_error=float(m_out[0] / truth_out - 1),
                                            z=float((truth_out - m_out[0]) / sd_out[0]), sd_ratio=float(sd_out[0] / np.median(sd40))))
print(f"leave-one-out check on the 12 angles of A3: first standardised error {z_loo[0]:+.6f} in closed form, {brute:+.6f} by refitting without that point")
print(f"squared exponential, 40 runs: median stated sd {100 * np.median(sd40 / m40):.4f} % of d; fitted amplitude {emu.s:.0f} output sd;"
      f" condition number of Ky {results['a6']['checks']['condition']:.1e}")
print(f"the nugget floor corresponds to {100 * results['a6']['checks']['nugget_floor_rel']:.4f} % of d")
print(f"PIT counts in ten bins (40 expected in each): {results['a6']['checks']['pit_counts']}")
o = results["a6"]["checks"]["outside"]
print(f"outside the design, at 70 degrees: truth {o['truth']:.4f}, emulator {o['mean']:.4f} +- {o['sd']:.4f}"
      f" (error {100 * o['rel_error']:+.2f} % of d, {o['z']:+.1f} sd; the sd is {o['sd_ratio']:.0f} times the median inside)")
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].hist(pit, bins=10, range=(0, 1)); ax[0].axhline(40, color="k", lw=0.6); ax[0].set_xlabel("PIT, squared exponential, 40 runs")
for name in EMU_KERNELS:
    ax[1].semilogy([10, 20, 40, 80], [100 * results["a6"][name][str(n)]["max_rel"] for n in (10, 20, 40, 80)], "o-", label=name)
ax[1].axhline(0.147, color="k", lw=0.6); ax[1].set_xlabel("runs"); ax[1].set_ylabel("largest error (% of d)"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) Which emulator would you use, from how many runs, and on what evidence? (b) The squared-exponential emulator is the more accurate at every $n$ and yet its intervals are the worse calibrated, in opposite directions at small and at large $n$. Explain both directions. (c) What do the held-out runs cost, and what can replace them?

# %% [markdown] solution
# **Answer.** (a) The requirement is on the largest error in the design region, not on the average: 0.147 % of $d$. The squared-exponential emulator meets it from 40 runs, in all six designs (largest errors 0.02 % to 0.08 %); the Matérn emulator misses it with 40 runs in all six (0.18 % to 0.42 %) and meets it with 80 (0.06 %). Among emulators that meet the requirement the proper scores of Week 1.11 decide, and both the log score and the CRPS prefer the squared exponential at 40 and at 80 runs. So: squared exponential, 40 runs. Its stated standard deviation, 0.002 % of $d$ in the median, is eighty times below the requirement, so the emulator's own uncertainty can be dropped from the budget of $F$, which is the purpose of an emulator. With 10 or 20 runs neither kernel is usable, and only the held-out runs say so.
#
# (b) The toy function is analytic, which is what the squared-exponential prior assumes, so its mean converges fast. Its variance is another matter. With 10 or 20 runs the design cannot show the structure between the runs; the marginal likelihood settles on length-scales of the order of the whole input range, the prior then regards the function between the runs as almost determined, and the band is too narrow by a factor of 2.4 to 3: coverage 40 % and 49 %. With 40 runs the intervals happen to be about right for the first design and are conservative for the other five; with 80 the error has reached the level of the nugget floor (0.001 % of $d$) and the band is twice too wide. The Matérn 5/2 prior allows functions that are only twice differentiable, expects more variation between the runs than an analytic function has, and is conservative from 20 runs on (standardised errors with a standard deviation of 0.35 to 0.5); for the same reason its mean converges more slowly. Calibration and sharpness are different properties (Week 1.11), and the variance of a GP is a statement about the prior family as much as about the data. Note also where the fitted amplitudes are: 47 output standard deviations for the squared exponential, and the upper bound of the search for Matérn. The marginal likelihood is pushing both priors towards the limit of very long length-scales and very large amplitudes, in which only a combination of the two is determined.
#
# (c) 400 held-out runs are ten times the design, which defeats the purpose when a run is expensive. The leave-one-out errors cost one matrix inverse and no runs, but look at their column: 1.2 and 0.8 at 10 and 20 runs, where the held-out errors have a standard deviation of 3.0 and 2.4. They did not detect the overconfidence. The hyperparameters were chosen to make exactly these runs look typical (at the optimum $\mathbf y^\top K_y^{-1}\mathbf y = N$), and a design too sparse to show the function's structure is too sparse to show it to its own leave-one-out predictions. Leave-one-out is a necessary check, not a sufficient one. A check that did work here without any truth is the comparison of successive emulators: the 20- and the 40-run emulators differ by up to 0.73 %, which reveals the error of the former (0.72 %), and the 40- and 80-run emulators by 0.05 % (0.06 %). A modest held-out set placed by a second space-filling design remains the honest test. None of this says anything outside the design: at 70° the emulator is wrong by 0.5 % of $d$, more than three times the requirement and 4.4 of its stated standard deviations, although that standard deviation has grown 38-fold. Growing uncertainty away from the data is the right qualitative behaviour and no guarantee: an emulator is to be used inside the hull of its design, and the design must cover the conditions of the flights.

# %% [markdown]
# ## Part B — A flat field in three parts
#
# **Own data, about 1 h.** Frames of a uniform target that fills the field of view (the in-flight reference of Week 1.7, a flat-field panel, an integrating sphere) show, for each camera, a product of three things: a fall-off towards the edge that follows from the optics and has a known form (vignetting); smooth structure that the form does not capture (decentring, the filter's shift with angle, dust out of focus); and pixel-to-pixel response differences, which are white and cannot be predicted from the neighbours.
#
# The model for the normalised mean frame $z(\mathbf x)$ is one GP with a kernel of three parts:
#
# $$k(\mathbf x, \mathbf x') = \underbrace{\boldsymbol\phi(\mathbf x)^\top V_0\,\boldsymbol\phi(\mathbf x')}_{\text{vignetting, } \boldsymbol\phi = (1,\ r^2,\ r^4)} + \underbrace{k_\text{Matérn 5/2}(\mathbf x, \mathbf x';\ s, \ell)}_{\text{smooth residual}} + \underbrace{\sigma_w^2\,\delta_{\mathbf x\mathbf x'}}_{\text{white}},$$
#
# with $r$ the distance from the centre of the full frame divided by its half-diagonal (the optical axis of a real camera is not exactly there; a decentring lands in the smooth residual). The first part is the parametric model in the weight-space form of A2, with a vague prior $V_0 = I$ on its coefficients (an assumption: it says the coefficients of the normalised frame are of order one or smaller). The white part collects the temporal noise of the mean frame and the pixel non-uniformity; only their sum is identifiable from one mean frame, and the temporal part is known from the scatter between frames.
#
# An exact GP on every pixel is out of reach ($N^3$). Because the first two parts are smooth, the frame is averaged in blocks of `BIN` × `BIN` pixels first, which divides the white part by `BIN` and leaves the rest almost unchanged; the features of the parametric part are averaged in the same way, so that it is not biased by the binning. (Sparse approximations that avoid binning are in Week 2.2.) Predictions are then made for every pixel.
#
# 1. Implement the radial features and the two `TODO`s inside `fit_flat_field`.
# 2. For each camera: the fitted amplitude and length-scale of the smooth residual; the gain in log marginal likelihood over the model without it; the white level against the temporal noise; whether the pixel-level residual is white.
# 3. With the stand-in: compare the smooth part with the true band-depth pattern, against the parametric model alone, the raw frame and a polynomial surface.
#
# **About the stand-in.** Its cameras have no optical vignetting and no pixel non-uniformity in these frames. The fall-off in its in-band camera is the filter shift of Week 1.7, which a flat field cannot tell from vignetting: both multiply the signal by a smooth function of position. Its continuum camera is flat, and serves as a control in which there is nothing to find.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
BIN = 4                 # block size in pixels; increased automatically if the frame would give more than MAX_BLOCKS blocks
MAX_BLOCKS = 1200
ref = data.load_reference_frames()
own = dict(standin=data.using_standin(), has_reference=bool(ref), cameras={})

def block_mean(a, b):
    """Mean over blocks of b x b pixels of the leading two axes (incomplete blocks at the far edges are dropped)."""
    ny, nx = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:ny, :nx].reshape(ny // b, b, nx // b, b, *a.shape[2:]).mean(axis=(1, 3))

def radial_features(yy, xx, shape):
    """Features (1, r^2, r^4) of the vignetting model at pixel coordinates (yy, xx) of a frame of the given shape.

    r is the distance from the centre of the full frame divided by its half-diagonal.
    """
    # >>> SOLUTION
    yc, xc = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    r2 = ((yy - yc) ** 2 + (xx - xc) ** 2) / (yc**2 + xc**2)
    return np.stack([np.ones_like(r2), r2, r2**2], axis=-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_flat_field(z, b, with_gp=True, origin=(0, 0), full_shape=None):
    """Fit the three-part model to a normalised frame z. Returns a dict with hyperparameters, components and diagnostics.

    origin and full_shape place z inside the full frame when it is a region of interest, so that r is measured from the frame centre.
    """
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    F_pix = radial_features(yy + origin[0], xx + origin[1], z.shape if full_shape is None else full_shape)
    Xb = np.column_stack([block_mean(yy, b).ravel(), block_mean(xx, b).ravel()])
    Pb = block_mean(F_pix, b).reshape(-1, 3)
    zb = block_mean(z, b).ravel()
    n = len(zb)
    Kp = Pb @ Pb.T                                           # V0 = I

    def nlml(logp):
        s, ell, sw = np.exp(logp)
        # >>> SOLUTION
        K = Kp + (k_matern(Xb, Xb, s, ell, 2.5) if with_gp else 0.0)
        # === STUB
        #| K = ...   # TODO: the kernel matrix of the blocks without the white part (drop the Matérn part if with_gp is False)
        # <<< END
        return -sum(lml_terms(K, zb, sw))

    white0 = np.log(max(np.std(zb - Pb @ np.linalg.lstsq(Pb, zb, rcond=None)[0]), 1e-6))
    bounds = [(np.log(1e-6), np.log(1.0)), (np.log(2.0 * b), np.log(4.0 * max(ny, nx))), (np.log(1e-7), np.log(1.0))]
    if with_gp:
        starts = [[np.log(1e-3), np.log(3.0 * b), white0 - 0.5], [np.log(3e-3), np.log(0.5 * max(ny, nx)), white0 - 0.5], [np.log(1e-4), np.log(6.0 * b), white0]]
        res = fit_hyper(nlml, starts, bounds)
    else:
        res1 = fit_hyper(lambda q: nlml(np.array([0.0, 0.0, q[0]])), [[white0]], bounds[2:])
        res = optimize.OptimizeResult(x=np.array([-np.inf, 0.0, res1.x[0]]), fun=res1.fun)
    s, ell, sw = np.exp(res.x)
    Kg = k_matern(Xb, Xb, s, ell, 2.5) if with_gp else np.zeros((n, n))
    L = np.linalg.cholesky(Kp + Kg + sw**2 * np.eye(n))
    alpha = linalg.cho_solve((L, True), zb)
    m_param, m_gp, sd = np.empty(ny * nx), np.empty(ny * nx), np.empty(ny * nx)
    Xq, Fq = np.column_stack([yy.ravel(), xx.ravel()]), F_pix.reshape(-1, 3)
    want_sd = ny * nx <= 50_000                              # the variance at every pixel is affordable for small frames only
    for i in range(0, ny * nx, 10_000):                      # in chunks, to bound the memory
        sl = slice(i, i + 10_000)
        # >>> SOLUTION
        Kq_p = Fq[sl] @ Pb.T
        Kq_g = k_matern(Xq[sl], Xb, s, ell, 2.5) if with_gp else np.zeros((len(Fq[sl]), n))
        m_param[sl], m_gp[sl] = Kq_p @ alpha, Kq_g @ alpha
        # === STUB
        #| Kq_p = ...   # TODO: kernel of the parametric part between these pixels and the blocks
        #| Kq_g = ...   # TODO: kernel of the smooth part between these pixels and the blocks (zeros if with_gp is False)
        #| m_param[sl], m_gp[sl] = ...   # TODO: posterior means of the two components
        # <<< END
        if want_sd:
            V = linalg.solve_triangular(L, (Kq_p + Kq_g).T, lower=True)
            sd[sl] = np.sqrt(np.maximum((Fq[sl] ** 2).sum(axis=1) + (s**2 if with_gp else 0.0) - (V**2).sum(axis=0), 0.0))
    plot = {}
    if min(ny, nx) >= 10:                                    # posterior covariance of the smooth part inside a central plot of 10 x 10 pixels
        py, px = np.mgrid[ny // 2 - 5:ny // 2 + 5, nx // 2 - 5:nx // 2 + 5]
        idx = (py * nx + px).ravel()
        Kq = Fq[idx] @ Pb.T + (k_matern(Xq[idx], Xb, s, ell, 2.5) if with_gp else 0.0)
        V = linalg.solve_triangular(L, Kq.T, lower=True)
        C = Fq[idx] @ Fq[idx].T + (k_matern(Xq[idx], Xq[idx], s, ell, 2.5) if with_gp else 0.0) - V.T @ V
        plot = dict(plot10_ratio=float(np.sqrt(C.mean() / np.mean(np.diag(C)))), plot10_corr5=float(C[0, 5] / np.sqrt(C[0, 0] * C[5, 5])))
    coef = Pb.T @ alpha                                      # posterior mean of the weights, V0 Pb' alpha
    coef_sd = np.sqrt(np.maximum(1.0 - (linalg.solve_triangular(L, Pb, lower=True) ** 2).sum(axis=0), 0.0))   # from V0 - V0 Pb' Ky^-1 Pb V0
    return dict(s=float(s), ell=float(ell), white_block=float(sw), lml=float(-res.fun), coef=coef, coef_sd=coef_sd, plot=plot,
                param=m_param.reshape(ny, nx), gp=m_gp.reshape(ny, nx), sd=sd.reshape(ny, nx) if want_sd else None)

def shape_error(est, truth):
    """Relative error of a map against a truth known up to one factor: the factor is fitted by least squares."""
    k = np.sum(est * truth) / np.sum(truth**2)
    return est / k / truth - 1, k

if ref:
    try:
        dark = {lv.camera: lv.dark_level() for lv in data.load_calibration()}
    except Exception:
        dark = {}
    smooth, rel_sd = {}, {}
    for cam in sorted(ref["frames"]):
        S = ref["frames"][cam][(slice(None),) + ref["roi"]].astype(float) - dark.get(cam, 0.0)
        n_frames, ny, nx = S.shape
        scale = float(np.median(S.mean(axis=0)))
        z = S.mean(axis=0) / scale
        u_pix = float(np.sqrt(np.mean(S.var(axis=0, ddof=1)) / n_frames) / scale) if n_frames > 1 else None
        b = max(BIN if min(ny, nx) >= 8 * BIN else 1, int(np.ceil(np.sqrt(ny * nx / MAX_BLOCKS))))
        where = dict(origin=(ref["roi"][0].start or 0, ref["roi"][1].start or 0), full_shape=ref["frames"][cam].shape[1:])
        fit = fit_flat_field(z, b, **where)
        fit0 = fit_flat_field(z, b, with_gp=False, **where)
        smooth[cam] = fit["param"] + fit["gp"]
        resid = z - smooth[cam]
        lag1 = 0.5 * (np.corrcoef(resid[:, :-1].ravel(), resid[:, 1:].ravel())[0, 1] + np.corrcoef(resid[:-1].ravel(), resid[1:].ravel())[0, 1])
        c = dict(n_frames=int(n_frames), shape=[int(ny), int(nx)], block=int(b), n_blocks=int((ny // b) * (nx // b)),
                 coef=fit["coef"].tolist(), coef_sd=fit["coef_sd"].tolist(), coef_without_gp=fit0["coef"].tolist(), coef_sd_without_gp=fit0["coef_sd"].tolist(),
                 gp_amplitude=fit["s"], gp_lengthscale_px=fit["ell"], gp_rms=float(fit["gp"].std()), gp_max=float(np.abs(fit["gp"]).max()),
                 delta_lml=fit["lml"] - fit0["lml"], white_pixel=fit["white_block"] * b, white_pixel_without_gp=fit0["white_block"] * b,
                 white_pixel_se=fit["white_block"] * b / np.sqrt(2 * (ny // b) * (nx // b)),
                 temporal_pixel=u_pix, resid_rms=float(resid.std()), lag1=float(lag1), lag1_se=float(1 / np.sqrt(resid.size)))
        if u_pix is not None:
            c["chi2_pixel"] = float(np.mean(resid**2) / u_pix**2)
            c["excess_white"] = float(np.sqrt(max((fit["white_block"] * b) ** 2 - u_pix**2, 0.0)))
        c.update(fit["plot"])
        if fit["sd"] is not None:
            rel_sd[cam] = fit["sd"] / smooth[cam]
            c.update(sd_smooth_median=float(np.median(rel_sd[cam])), sd_smooth_max=float(rel_sd[cam].max()))
        print(f"camera {cam}: {n_frames} frames of {ny} x {nx}, blocks of {b} ({c['n_blocks']} blocks)")
        for label, key in (("with the GP", ""), ("without it ", "_without_gp")):
            cf, cs = c["coef" + key], c["coef_sd" + key]
            print(f"   vignetting part {label}: {cf[0]:.4f} ({cs[0]:.4f})  {cf[1]:+.4f} ({cs[1]:.4f}) r^2  {cf[2]:+.4f} ({cs[2]:.4f}) r^4")
        print(f"   smooth residual: amplitude {100 * fit['s']:.4f} %, length-scale {fit['ell']:.1f} px, rms {100 * c['gp_rms']:.4f} %, largest {100 * c['gp_max']:.3f} %;"
              f" gain in log marginal likelihood {c['delta_lml']:+.1f}")
        print(f"   white part per pixel: {100 * c['white_pixel']:.4f} % (+- {100 * c['white_pixel_se']:.4f}) with the GP, {100 * c['white_pixel_without_gp']:.4f} % without"
              + (f"; temporal noise of the mean frame {100 * u_pix:.4f} %" if u_pix is not None else ""))
        print(f"   pixel residual: rms {100 * c['resid_rms']:.4f} %" + (f", reduced chi-square against the temporal noise {c['chi2_pixel']:.3f}" if u_pix is not None else "")
              + f", lag-1 correlation {lag1:+.4f} (standard error {c['lag1_se']:.4f})")

        if fit["plot"]:
            print(f"   errors of the smooth part: correlation {c['plot10_corr5']:.2f} between pixels 5 apart; the mean over a central plot of 10 x 10 pixels"
                  f" keeps {c['plot10_ratio']:.2f} of a pixel's standard uncertainty (independent errors: 0.10)")
        truth_path = data.data_root() / ref["flight"] / "truth_band_depth.npy"
        if cam == "in" and truth_path.exists():
            truth = np.load(truth_path)[ref["roi"]]
            yn, xn = np.mgrid[-1:1:ny * 1j, -1:1:nx * 1j]
            A6 = np.stack([xn**i * yn**j for i in range(7) for j in range(7 - i)], axis=-1).reshape(ny * nx, -1)
            poly6 = (A6 @ np.linalg.lstsq(A6, z.ravel(), rcond=None)[0]).reshape(ny, nx)
            c["against_truth"] = {}
            for label, est in (("raw frame", z), ("vignetting model alone", fit0["param"]), ("vignetting model + GP", smooth[cam]), ("polynomial of degree 6", poly6)):
                err, k = shape_error(est, truth)
                c["against_truth"][label] = dict(rms=float(np.sqrt(np.mean(err**2))), max=float(np.abs(err).max()))
                print(f"   against the true pattern, {label:24s}: rms {100 * c['against_truth'][label]['rms']:.4f} %, largest {100 * c['against_truth'][label]['max']:.3f} %")
            if fit["sd"] is not None:
                err, k = shape_error(smooth[cam], truth)
                zs = err / rel_sd[cam]
                c["against_truth"]["coverage"] = float(np.mean(np.abs(zs) < 1.96))
                iy, ix = np.unravel_index(np.argmax(np.abs(zs)), zs.shape)
                r_worst = float(np.hypot(iy - (ny - 1) / 2, ix - (nx - 1) / 2) / np.hypot((ny - 1) / 2, (nx - 1) / 2))
                c["against_truth"].update(sd_z=float(zs.std()), max_abs_z=float(np.abs(zs).max()), max_abs_z_radius=r_worst)
                print(f"   the 95 % band of the smooth part contains the truth at {100 * c['against_truth']['coverage']:.1f} % of the pixels"
                      f" (standardised error: sd {zs.std():.2f}, largest {np.abs(zs).max():.1f} at {r_worst:.2f} of the half-diagonal)")
        own["cameras"][cam] = c
        if cam == sorted(ref["frames"])[0]:
            fig, ax = plt.subplots(1, 4, figsize=(14, 2.8))
            for a, img, title in zip(ax, (z, fit["param"], fit["gp"], resid), ("normalised frame", "vignetting part", "smooth residual (GP)", "pixel residual")):
                im = a.imshow(img); a.set_title(f"{cam}: {title}"); plt.colorbar(im, ax=a, fraction=0.04)
            plt.tight_layout(); plt.show()
    if {"in", "out"} <= set(rel_sd):
        u_rho = np.sqrt(rel_sd["in"] ** 2 + rel_sd["out"] ** 2)
        own.update(u_ratio_median=float(np.median(u_rho)), u_ratio_max=float(u_rho.max()), requirement=0.00147)
        print(f"smooth part of the ratio map in/out: relative standard uncertainty {100 * own['u_ratio_median']:.4f} % (median),"
              f" {100 * own['u_ratio_max']:.4f} % (largest); requirement on the band depth 0.147 %")
else:
    print("no reference frames in the manifest: list frames of a uniform target under `reference:` (uqcourse/data/README.md)")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - For each camera: is there a smooth residual beyond the vignetting model (gain in log marginal likelihood, amplitude against the white level)? Where in the frame is it, and what could it be?
# - How does the white part compare with the temporal noise, given its standard error? An excess is your estimate of the pixel non-uniformity; compare it with the value from Week 1.5.
# - Is the pixel residual white (lag-1 correlation within two standard errors of zero)? If not, the length-scale's lower bound or the block size is hiding structure: halve `BIN`.
# - What is the uncertainty of the smooth part in the corners, and is it below 0.147 % for the ratio of the two cameras? How much of it survives averaging over one of your plots?
# - Was your target uniform to the level you are now interpreting? Anything the target contributes is in the "smooth residual".

# %% [markdown] solution
# **Pointers.** With the stand-in, the in-band camera: the parametric model alone leaves a pattern of 0.06 % rms that reaches 0.5 % in the corners, more than three times the requirement and invisible in any single pixel, whose noise is 0.15 %. The GP finds it. The log marginal likelihood rises by 112 for two extra hyperparameters; the white level drops from 0.28 % to $0.156 \pm 0.006$ %, the temporal noise being 0.151 %; and the smooth part agrees with the true pattern to 0.017 % rms and 0.17 % at worst. Its 95 % band contains the truth at 95 % of the pixels, but the largest standardised error is 4.4, towards a corner: the kernel is stationary, with one amplitude for the whole frame, while this residual lives at the edge. The pixels are also strongly correlated, so 95 % of 5120 pixels is worth far fewer than 5120 independent checks. Note what happened to the vignetting coefficients: with the GP in the model the standard uncertainties of the two shape coefficients are four to eight times larger than without. A smooth residual with a length-scale of 28 pixels and the $r^2$, $r^4$ terms can explain the same pattern, so only their sum is well determined; do not interpret the coefficients of a semi-parametric fit as lens properties.
#
# The continuum camera is the control: the amplitude of the smooth residual goes to 0.0005 %, the log marginal likelihood does not move, and the two vignetting coefficients are within two standard uncertainties of zero. In both cameras the pixel residual is white (lag-1 correlation within one standard error of zero) with a reduced chi-square of 1.00 and 1.02 against the temporal noise: no pixel non-uniformity, as the stand-in was built.
#
# The polynomial of degree 6 of Week 1.7 does slightly better than the GP here (0.013 % rms, 0.085 % at worst) with 28 coefficients, because the stand-in's pattern is a low-order polynomial in the field angle by construction. The GP's advantages are elsewhere: no degree to choose, an uncertainty for the smooth part at every pixel (0.015 % in the median for the ratio of the two cameras, 0.044 % at worst, against the requirement of 0.147 %), a test of whether there is anything beyond the parametric form at all, and a length-scale that adapts to structure no global polynomial follows (a dust shadow, a decentred fall-off). That uncertainty is not independent from pixel to pixel: errors of the smooth part at pixels 5 apart have a correlation of 0.63, and the mean over $10 \times 10$ pixels keeps 0.77 of a single pixel's uncertainty where independent errors would keep 0.10. A smoothed map has already spent its neighbours; averaging it over a plot does not spend them again (Week 2.2 takes this up).
#
# On a real camera expect the white part to exceed the temporal noise: the excess is the pixel non-uniformity, of the order of 1 % (Week 1.5). It is left per pixel because no neighbour predicts it; the flat field to apply is the smooth part times the per-pixel factor, and the per-pixel factor needs enough frames for its own noise to be small (Week 1.5: averaging removes temporal noise, not pattern). The uniformity of the target limits everything: a gradient across a panel, or shading, lands in the smooth residual and is then "corrected" into every image. Rotate the camera by 90° or 180° between two sets of frames: what rotates with the camera is the camera.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
