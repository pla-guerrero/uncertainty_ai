# %% [markdown]
# # Lab 1.14 — Variational inference and the Laplace approximation
#
# **Practice, 5 h.** Part A: mean-field variational inference on a correlated Gaussian, where everything can be derived (A1); the Laplace approximation from scratch on a skewed posterior, in two parametrisations (A2); variational inference from scratch with reparametrisation gradients on the same posterior, the two directions of the divergence and a more flexible family (A3); mean-field, full-covariance and Laplace approximations against NUTS and against the exact answer on the hierarchical model of Week 1.10 (A4). Part B: the per-pixel response of your own camera by variational inference and by NUTS, and what it means for the flat field in the budget of $F$.
#
# Every posterior in this lab has an exact reference, computed on a grid. That is what makes the errors of the approximations measurable; on a real problem there is no such column.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.14` marks it.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, optimize, stats

import jax
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import reparam
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoMultivariateNormal, AutoNormal
from numpyro.infer.reparam import LocScaleReparam

from uqcourse import data
from uqcourse.labs import save_results

numpyro.enable_x64()
warnings.filterwarnings("ignore")
rng = np.random.default_rng(114)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Mean-field variational inference on a correlated Gaussian
#
# The target is the posterior of offset and gain of the calibration line of Week 1.9 (levels 60 to 150, noise 30 DN, prior offset $0 \pm 50$ DN, prior gain $300 \pm 30$): a bivariate normal with standard deviations 35.1 DN and 0.332 and correlation $-0.9124$. Its precision matrix is $\Lambda = V_0^{-1} + X^\top X/\sigma^2$.
#
# The mean-field family is $q(\alpha, \beta) = q_1(\alpha)\,q_2(\beta)$. The notes derive the coordinate update that maximises the ELBO over one factor with the other fixed: $q_i$ is normal with
#
# $$\text{variance } \frac{1}{\Lambda_{ii}}, \qquad \text{mean } m_i = \mu_i - \frac{1}{\Lambda_{ii}}\sum_{j \ne i}\Lambda_{ij}\,(m_j - \mu_j).$$
#
# 1. Implement coordinate ascent (one sweep updates $m_1$, then $m_2$). Start two posterior standard deviations away from the true mean in each coordinate. Record the error of the mean after every sweep.
# 2. Compare the variances with the true marginal variances $\Sigma_{ii}$. The derivation predicts the ratio $1 - \rho^2$.

# %%
LEVELS, SIGMA = np.array([60.0, 90.0, 120.0, 150.0]), 30.0
X_CAL = np.column_stack([np.ones(4), LEVELS])
LAM = np.diag([1 / 50.0**2, 1 / 30.0**2]) + X_CAL.T @ X_CAL / SIGMA**2      # precision matrix of (offset, gain)
COV = np.linalg.inv(LAM)
MU_W = np.array([20.0, 306.0])                                               # centre of the target; only the covariance matters here
SD_W = np.sqrt(np.diag(COV))
RHO = COV[0, 1] / SD_W[0] / SD_W[1]
print(f"target: sd(offset) {SD_W[0]:.2f} DN, sd(gain) {SD_W[1]:.4f}, correlation {RHO:+.4f}, 1 - rho^2 = {1 - RHO**2:.4f}")

def cavi_gaussian(mu, lam, m_init, sweeps):
    """Coordinate-ascent mean-field VI for a normal target N(mu, lam^{-1}).

    Returns (means after every sweep, shape (sweeps + 1, d); variances of the factors, shape (d,)).
    """
    # >>> SOLUTION
    m = np.array(m_init, float)
    history = [m.copy()]
    for _ in range(sweeps):
        for i in range(len(m)):
            others = np.arange(len(m)) != i
            m[i] = mu[i] - lam[i, others] @ (m[others] - mu[others]) / lam[i, i]
        history.append(m.copy())
    return np.array(history), 1 / np.diag(lam)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

hist, var_mf = cavi_gaussian(MU_W, LAM, MU_W + 2 * SD_W, sweeps=120)
err = np.abs(hist[:, 1] - MU_W[1]) / SD_W[1]                                 # error of the gain's mean, in posterior sd
contraction = float(np.exp(np.mean(np.diff(np.log(err[2:40])))))
results["a1"] = dict(rho=float(RHO), var_true=np.diag(COV).tolist(), var_mf=var_mf.tolist(),
                     var_ratio=(var_mf / np.diag(COV)).tolist(), sd_ratio=np.sqrt(var_mf / np.diag(COV)).tolist(),
                     mean_error_final=float(np.max(np.abs(hist[-1] - MU_W) / SD_W)), contraction=contraction,
                     sweeps_to_1pct=int(np.argmax(err < 0.01)))
print(f"mean-field sd: offset {np.sqrt(var_mf[0]):.2f} DN, gain {np.sqrt(var_mf[1]):.4f}")
print(f"variance ratio to the true marginals: {var_mf / np.diag(COV)}   (sd ratio {np.sqrt(var_mf[0] / COV[0, 0]):.4f})")
print(f"error of the mean shrinks by a factor {contraction:.4f} per sweep (rho^2 = {RHO**2:.4f});"
      f" below 1 % of a standard deviation after {results['a1']['sweeps_to_1pct']} sweeps")

# %% [markdown]
# **The two directions of the divergence.** Coordinate ascent maximises the ELBO, which is the same as minimising $\mathrm{KL}(q \,\|\, p)$. Week 1.11 showed that the divergence is not symmetric. Check both directions by brute force, in standardised coordinates (each parameter divided by its posterior standard deviation, so the target has unit variances and correlation $\rho$):
#
# 1. implement the Kullback–Leibler divergence between two multivariate normals;
# 2. minimise $\mathrm{KL}(q \,\|\, p)$ and $\mathrm{KL}(p \,\|\, q)$ over the two standard deviations of a factorised normal $q$ with the right mean.

# %%
def kl_normal(m_q, S_q, m_p, S_p):
    """KL( N(m_q, S_q) || N(m_p, S_p) ) in nats."""
    # >>> SOLUTION
    d = len(m_q)
    P = np.linalg.inv(S_p)
    dm = np.asarray(m_p) - np.asarray(m_q)
    return float(0.5 * (np.trace(P @ S_q) + dm @ P @ dm - d + np.linalg.slogdet(S_p)[1] - np.linalg.slogdet(S_q)[1]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

R = np.array([[1.0, RHO], [RHO, 1.0]])                                       # target in standardised coordinates
zero = np.zeros(2)
# >>> SOLUTION
reverse = optimize.minimize(lambda ls: kl_normal(zero, np.diag(np.exp(2 * ls)), zero, R), np.zeros(2), method="BFGS")
forward = optimize.minimize(lambda ls: kl_normal(zero, R, zero, np.diag(np.exp(2 * ls))), np.zeros(2), method="BFGS")
sd_reverse, sd_forward = np.exp(reverse.x), np.exp(forward.x)
kl_reverse, kl_forward = float(reverse.fun), float(forward.fun)
# === STUB
#| sd_reverse = ...   # TODO: the two standard deviations of the factorised q that minimise KL(q || p)
#| kl_reverse = ...   # TODO: the minimum
#| sd_forward = ...   # TODO: the same for KL(p || q)
#| kl_forward = ...
# <<< END
results["a1"].update(sd_reverse=sd_reverse.tolist(), sd_forward=sd_forward.tolist(), kl_reverse=kl_reverse, kl_forward=kl_forward)
print(f"KL(q||p) is minimal at sd {sd_reverse} (sqrt(1 - rho^2) = {np.sqrt(1 - RHO**2):.4f}); minimum {kl_reverse:.4f} nats")
print(f"KL(p||q) is minimal at sd {sd_forward} (the true marginals);              minimum {kl_forward:.4f} nats")
print(f"-0.5 log(1 - rho^2) = {-0.5 * np.log(1 - RHO**2):.4f} nats")

# %% [markdown]
# **What it does to a derived quantity.** In flight the line is used backwards, $L = (S_\ast - \alpha)/\beta$. Near $L = 100$ the calibration contributes $u^2(L) = \big(V_{\alpha\alpha} + 2L\,V_{\alpha\beta} + L^2 V_{\beta\beta}\big)/\beta^2$ (Week 1.9). Compute the relative uncertainty of $L$ with
#
# - the exact covariance;
# - the mean-field approximation (its variances, no covariance);
# - the true marginal variances without the covariance (the "gain ± and offset ±" certificate of Week 1.9).
#
# Then repeat the mean-field calculation in the centred parametrisation, $S = \alpha' + \beta(L - \bar L)$: transform the precision matrix and compare the mean-field variances with the true ones.

# %%
L_STAR, BETA = 100.0, 306.0
c = np.array([1.0, L_STAR]) / BETA                                           # sensitivity of L to (offset, gain), up to sign
# >>> SOLUTION
u_exact = float(np.sqrt(c @ COV @ c) / L_STAR)
u_mf = float(np.sqrt(c @ np.diag(var_mf) @ c) / L_STAR)
u_marg = float(np.sqrt(c @ np.diag(np.diag(COV)) @ c) / L_STAR)
T = np.array([[1.0, LEVELS.mean()], [0.0, 1.0]])                            # (alpha', beta) = T (alpha, beta)
COV_C = T @ COV @ T.T
LAM_C = np.linalg.inv(COV_C)
var_ratio_centred = (1 / np.diag(LAM_C)) / np.diag(COV_C)
# === STUB
#| u_exact = ...             # TODO: relative standard uncertainty of L, exact covariance
#| u_mf = ...                # TODO: with the mean-field variances
#| u_marg = ...              # TODO: with the true marginal variances and no covariance
#| var_ratio_centred = ...   # TODO: mean-field variance over true variance, for (alpha', beta)
# <<< END
results["a1"].update(u_L_exact=u_exact, u_L_mf=u_mf, u_L_marginals=u_marg, var_ratio_centred=np.asarray(var_ratio_centred).tolist())
print(f"relative uncertainty of L from the calibration: exact {100 * u_exact:.4f} %, mean-field {100 * u_mf:.4f} %,"
      f" marginals without covariance {100 * u_marg:.4f} %")
print(f"centred parametrisation: mean-field variance / true variance = {np.asarray(var_ratio_centred)}")

# %% [markdown]
# **Stop and explain.** Mean-field returned standard deviations 0.41 times the true ones, yet the uncertainty of the radiance came out *larger* than the exact value. How can an approximation that "underestimates variance" overestimate this one? And why does centring the levels repair it?

# %% [markdown] solution
# **Answer.** The mean-field optimum keeps the diagonal of the precision matrix and drops the off-diagonal: each factor has the *conditional* variance $1/\Lambda_{ii}$ of its parameter given the other, which is smaller than the marginal variance by $1 - \rho^2$. So every marginal is too narrow. But the product of the two factors is a round distribution (in standardised units) placed inside a long thin ellipse: it is too narrow along the ellipse and too wide across it. The radiance near the middle of the calibrated range depends on the combination of offset and gain that the data determine best, the short axis of the ellipse; there the exact variance is tiny because the errors cancel, and the factorised approximation, having lost the cancellation, is too wide (0.065 % against 0.047 %). "Variational inference underestimates variance" is a statement about marginals; for a function of several parameters the error can go either way, and a ratio of 0.41 and a ratio of 1.37 come from the same approximation. Centring removes the correlation, so the factorised family contains the target (up to the small correlation the prior leaves) and nothing is lost: mean-field is not invariant under a linear change of parameters, and the cheapest improvement to a variational fit is often a better parametrisation.

# %% [markdown]
# ## A2. The Laplace approximation from scratch
#
# The Laplace approximation replaces a posterior by the normal distribution that matches its mode and the curvature of its logarithm there. With $f(\theta) = -\log p(y, \theta)$, mode $\hat\theta$ and Hessian $H = \nabla^2 f(\hat\theta)$:
#
# $$p(\theta \mid y) \approx \mathcal N(\hat\theta, H^{-1}), \qquad \log p(y) \approx -f(\hat\theta) + \tfrac d2\log 2\pi - \tfrac12\log\lvert H\rvert .$$
#
# Implement a central-difference Hessian and the approximation (an optimiser from `scipy.optimize` for the mode; `method` is passed on to it). Check it on the target of A1 in standardised coordinates: for a normal density the approximation is exact, so it must return the correlation and a log evidence of zero.

# %%
def num_hessian(f, x, h=1e-4):
    """Hessian of the scalar function f at x by central differences; x is a 1-d array."""
    # >>> SOLUTION
    x = np.asarray(x, float)
    d = x.size
    H = np.empty((d, d))
    for i in range(d):
        for j in range(i, d):
            ei, ej = np.eye(d)[i] * h, np.eye(d)[j] * h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def laplace(neg_log_joint, x0, method="Nelder-Mead"):
    """Laplace approximation. Returns (mode, covariance, estimate of the log evidence)."""
    # >>> SOLUTION
    x0 = np.atleast_1d(np.asarray(x0, float))
    options = dict(xatol=1e-9, fatol=1e-12, maxiter=20_000) if method == "Nelder-Mead" else dict(gtol=1e-8)
    mode = optimize.minimize(neg_log_joint, x0, method=method, options=options).x
    H = num_hessian(neg_log_joint, mode)
    log_z = -neg_log_joint(mode) + 0.5 * mode.size * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(H)[1]
    return mode, np.linalg.inv(H), float(log_z)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

mode_g, cov_g, logz_g = laplace(lambda z: -stats.multivariate_normal(zero, R).logpdf(z), np.array([0.5, -0.3]))
results["a2"] = dict(check_corr=float(cov_g[0, 1] / np.sqrt(cov_g[0, 0] * cov_g[1, 1])), check_logz=logz_g)
print(f"check on a normal target: correlation {results['a2']['check_corr']:+.4f}, log evidence {logz_g:+.5f}")

# %% [markdown]
# **A skewed posterior.** Eight calibration sessions, as in Week 1.10, in percent deviation of the coefficient ratio $c_\text{in}/c_\text{out}$ from its nominal value. The data are **simulated** (true $\tau = 0.15\,\%$, the session uncertainties $s_j$ of Week 1.10). The model, with its priors, is
#
# $$\mu \sim \mathcal N(0, 1), \qquad \tau \sim \text{HalfNormal}(0.5), \qquad \theta_j \sim \mathcal N(\mu, \tau^2), \qquad y_j \sim \mathcal N(\theta_j, s_j^2).$$
#
# Given $\tau$ everything is normal, so $\mu$ and the $\theta_j$ can be integrated out exactly: $\mathbf y \mid \tau \sim \mathcal N\big(0,\ \mathrm{diag}(s_j^2 + \tau^2) + \mathbf 1\mathbf 1^\top\big)$. That leaves a one-dimensional posterior for $\tau$, which a grid handles to any accuracy. The grid is the reference for the rest of the lab. `log_joint_tau` returns $\log p(\mathbf y, \tau)$.
#
# Apply your `laplace` twice: in $\tau$, and in $\phi = \log\tau$ (remember the Jacobian: the density of $\phi$ is $p(\tau)\,\tau$). For each, report the implied mean, standard deviation and 95 % quantile of $\tau$ and the estimate of the log evidence, next to the exact values.

# %%
DATA_RNG = np.random.default_rng(1310)
S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])            # percent
TAU_SCALE = 0.5                                                              # scale of the half-normal prior on tau, percent
THETA_TRUE = 0.15 * DATA_RNG.standard_normal(8)
Y = THETA_TRUE + S_J * DATA_RNG.standard_normal(8)
print("y =", Y)

def log_lik_tau(tau, y=Y, s=S_J):
    """log p(y | tau) with mu ~ N(0, 1) and the theta_j integrated out; tau scalar or array."""
    tau = np.asarray(tau, float)
    v = s**2 + tau[..., None] ** 2
    a = np.sum(1 / v, axis=-1)
    quad = np.sum(y**2 / v, axis=-1) - np.sum(y / v, axis=-1) ** 2 / (1 + a)
    return -0.5 * (len(y) * np.log(2 * np.pi) + np.sum(np.log(v), axis=-1) + np.log1p(a) + quad)

def log_joint_tau(tau, y=Y, s=S_J, tau_scale=TAU_SCALE):
    """log p(y, tau); minus infinity for tau < 0."""
    tau = np.asarray(tau, float)
    return np.where(tau >= 0, log_lik_tau(np.abs(tau), y, s) + stats.halfnorm.logpdf(np.abs(tau), scale=tau_scale), -np.inf)

def exact_tau(y=Y, s=S_J, tau_scale=TAU_SCALE, n=20_001):
    """Grid (linear up to six prior scales, refined logarithmically towards zero), normalised posterior density of tau, exact log evidence."""
    grid = np.unique(np.concatenate([np.linspace(0.0, 6 * tau_scale, n), np.geomspace(1e-7 * tau_scale, 6 * tau_scale, n)]))
    lj = log_joint_tau(grid, y, s, tau_scale)
    dens = np.exp(lj - lj.max())
    z = integrate.trapezoid(dens, grid)
    return grid, dens / z, float(np.log(z) + lj.max())

def summary_on_grid(grid, dens):
    cdf = integrate.cumulative_trapezoid(dens, grid, initial=0.0)
    mean = integrate.trapezoid(grid * dens, grid)
    return dict(mean=float(mean), sd=float(np.sqrt(integrate.trapezoid((grid - mean) ** 2 * dens, grid))),
                q95=float(np.interp(0.95, cdf, grid)), mode=float(grid[np.argmax(dens)]))

def lognormal_summary(m, s):
    """Mean, standard deviation and 95 % quantile of tau when log tau ~ N(m, s^2)."""
    mean = np.exp(m + s**2 / 2)
    return dict(mean=float(mean), sd=float(mean * np.sqrt(np.expm1(s**2))), q95=float(np.exp(m + 1.6449 * s)))

TAU_GRID, TAU_POST, LOGZ_EXACT = exact_tau()
exact = summary_on_grid(TAU_GRID, TAU_POST)
# >>> SOLUTION
mode_t, cov_t, logz_t = laplace(lambda t: -float(log_joint_tau(t[0])), [0.2])
sd_t = float(np.sqrt(cov_t[0, 0]))
lap_tau = dict(mode=float(mode_t[0]), sd=sd_t, logz=logz_t, mean=float(mode_t[0]), q95=float(mode_t[0] + 1.6449 * sd_t),
               mass_below_zero=float(stats.norm.cdf(0.0, mode_t[0], sd_t)))
mode_p, cov_p, logz_p = laplace(lambda p: -float(log_joint_tau(np.exp(p[0])) + p[0]), [np.log(0.2)])
sd_p = float(np.sqrt(cov_p[0, 0]))
lap_log = dict(mode_phi=float(mode_p[0]), sd_phi=sd_p, logz=logz_p, mode=float(np.exp(mode_p[0])), **lognormal_summary(mode_p[0], sd_p))
# === STUB
#| lap_tau = dict(mode=..., sd=..., logz=..., mean=..., q95=..., mass_below_zero=...)   # TODO: Laplace in tau
#| lap_log = dict(mode_phi=..., sd_phi=..., logz=..., mode=..., mean=..., sd=..., q95=...)   # TODO: Laplace in log tau; mode, mean, sd, q95 are those of tau (lognormal_summary helps)
# <<< END
results["a2"].update(exact=dict(exact, logz=LOGZ_EXACT), laplace_tau=lap_tau, laplace_log=lap_log)
print(f"{'':22s} {'mode':>7s} {'mean':>7s} {'sd':>7s} {'95 %':>7s} {'log evidence':>13s} {'evidence ratio':>15s}")
for name, r, lz in (("exact (grid)", exact, LOGZ_EXACT), ("Laplace in tau", lap_tau, lap_tau["logz"]), ("Laplace in log tau", lap_log, lap_log["logz"])):
    print(f"{name:22s} {r['mode']:7.4f} {r['mean']:7.4f} {r['sd']:7.4f} {r['q95']:7.4f} {lz:13.4f} {np.exp(lz - LOGZ_EXACT):15.4f}")
print(f"Laplace in tau puts {100 * lap_tau['mass_below_zero']:.1f} % of its mass at tau < 0")

phi = np.linspace(-5, 0.5, 400)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(TAU_GRID, TAU_POST, "k", label="exact")
ax[0].plot(TAU_GRID, stats.norm.pdf(TAU_GRID, lap_tau["mode"], lap_tau["sd"]), label="Laplace in tau")
ax[0].plot(TAU_GRID[1:], stats.lognorm.pdf(TAU_GRID[1:], lap_log["sd_phi"], scale=np.exp(lap_log["mode_phi"])), label="Laplace in log tau")
ax[0].set_xlim(0, 0.8); ax[0].set_xlabel("tau (percent)"); ax[0].set_ylabel("density"); ax[0].legend(frameon=False)
ax[1].plot(phi, np.exp(log_joint_tau(np.exp(phi)) + phi - LOGZ_EXACT), "k")
ax[1].plot(phi, stats.norm.pdf(phi, lap_log["mode_phi"], lap_log["sd_phi"]), "C1")
ax[1].set_xlabel("log tau"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The two Laplace approximations are built from the same posterior, yet they disagree about the mode, the upper quantile and the evidence. Why? Which would you report for the budget, and what is wrong with each?

# %% [markdown] solution
# **Answer.** The mode of a density is not a property of the distribution: changing the variable multiplies the density by a Jacobian, here $\tau$, which moves the maximum (0.18 in $\tau$, 0.22 in $\log\tau$) and changes the curvature there. The Laplace approximation is a normal distribution *in the coordinates in which it was made*, so two coordinate systems give two different distributions and two different evidence estimates; here both evidences are about 10 % low. In $\tau$ the approximation is symmetric about the mode, although the posterior is cut off at zero and has a long upper tail: it puts 1.6 % of its mass at negative $\tau$, and its 95 % quantile is 0.32 against the exact 0.43. In $\log\tau$ the approximation respects the boundary and has an upper tail; its 95 % quantile is 0.45, five percent high. What it misses is on the other side: the true density of $\log\tau$ has a long *lower* tail (a posterior that is finite at $\tau = 0$ decays only like $e^{\phi}$ as $\phi \to -\infty$), and a normal whose curvature is measured at the mode knows nothing of it. Neither is "the" Laplace approximation. The rule is to choose coordinates in which the posterior looks as normal as possible, and to check against a reference: the upper quantile of $\tau$ is what a budget needs, and the version in $\log\tau$ is the one to report of the two.

# %% [markdown]
# ## A3. Variational inference from scratch: reparametrisation gradients
#
# Now fit $q(\phi) = \mathcal N(m, s^2)$ to the same posterior of $\phi = \log\tau$ by maximising the ELBO,
#
# $$\mathcal L(m, s) = \mathbb E_q\big[\ell(\phi)\big] + \tfrac12\log(2\pi e\,s^2), \qquad \ell(\phi) = \log p(\mathbf y, \phi) = \log p(\mathbf y, \tau) + \phi .$$
#
# The expectation depends on the parameters through the distribution. The **reparametrisation** $\phi = m + s\,\varepsilon$, $\varepsilon \sim \mathcal N(0, 1)$, moves them inside:
#
# $$\frac{\partial\mathcal L}{\partial m} = \mathbb E_\varepsilon\big[\ell'(m + s\varepsilon)\big], \qquad \frac{\partial\mathcal L}{\partial\log s} = \mathbb E_\varepsilon\big[\ell'(m + s\varepsilon)\,s\,\varepsilon\big] + 1 .$$
#
# 1. Implement the one-batch estimate of the ELBO and of its gradient ($\ell'$ by a central difference, given).
# 2. Run stochastic gradient ascent (the loop, with the Adam step rule, is given) and average the last 500 iterates.
# 3. Find the same optimum without noise, by Gauss–Hermite quadrature and `scipy.optimize`, to see what the stochastic run should have found.
#
# In one dimension there is nothing to factorise; the family is restricted only by being normal. The restriction to a product returns in A4.

# %%
def ell(phi):
    """log p(y, phi) for phi = log tau, including the Jacobian."""
    return log_joint_tau(np.exp(phi)) + phi

def d_ell(phi, h=1e-5):
    return (ell(phi + h) - ell(phi - h)) / (2 * h)

def elbo_and_grad(m, log_s, eps):
    """One-batch estimates of the ELBO and of its gradient with respect to (m, log s); eps is an array of standard normal draws."""
    # >>> SOLUTION
    s = np.exp(log_s)
    phi = m + s * eps
    g = d_ell(phi)
    elbo = np.mean(ell(phi)) + 0.5 * np.log(2 * np.pi * np.e) + log_s
    return float(elbo), np.array([np.mean(g), np.mean(g * s * eps) + 1.0])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_vi(steps=3000, batch=16, lr=0.03, start=(np.log(0.5), np.log(0.5))):
    """Adam ascent on the ELBO. Returns the trajectory of (m, log s) and of the ELBO estimates."""
    x, m1, m2 = np.array(start, float), np.zeros(2), np.zeros(2)
    path, elbos = [], []
    for t in range(1, steps + 1):
        elbo, g = elbo_and_grad(x[0], x[1], rng.standard_normal(batch))
        m1, m2 = 0.9 * m1 + 0.1 * g, 0.999 * m2 + 0.001 * g**2
        x = x + lr * (m1 / (1 - 0.9**t)) / (np.sqrt(m2 / (1 - 0.999**t)) + 1e-8)
        path.append(x.copy()); elbos.append(elbo)
    return np.array(path), np.array(elbos)

path, elbos = fit_vi()
m_vi, s_vi = float(path[-500:, 0].mean()), float(np.exp(path[-500:, 1].mean()))

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()

def elbo_quadrature(m, s):
    return float(GH_W @ ell(m + s * GH_X) + 0.5 * np.log(2 * np.pi * np.e * s**2))

# >>> SOLUTION
det = optimize.minimize(lambda x: -elbo_quadrature(x[0], np.exp(x[1])), [np.log(0.2), np.log(0.5)], method="Nelder-Mead",
                        options=dict(xatol=1e-9, fatol=1e-13))
m_det, s_det = float(det.x[0]), float(np.exp(det.x[1]))
# === STUB
#| m_det = s_det = ...   # TODO: maximise elbo_quadrature over (m, log s)
# <<< END
elbo_vi = elbo_quadrature(m_det, s_det)
vi_tau = lognormal_summary(m_det, s_det)
phi_grid = np.log(TAU_GRID[1:])
post_phi = TAU_POST[1:] * TAU_GRID[1:]                                       # exact density of phi = log tau
mean_phi = float(integrate.trapezoid(phi_grid * post_phi, phi_grid))
sd_phi = float(np.sqrt(integrate.trapezoid((phi_grid - mean_phi) ** 2 * post_phi, phi_grid)))
results["a3"] = dict(m_sgd=m_vi, s_sgd=s_vi, m=m_det, s=s_det, elbo=elbo_vi, gap=LOGZ_EXACT - elbo_vi, tau=vi_tau,
                     exact_mean_phi=mean_phi, exact_sd_phi=sd_phi, sd_ratio_phi=s_det / sd_phi)
print(f"stochastic run : m = {m_vi:.4f}, s = {s_vi:.4f}")
print(f"quadrature     : m = {m_det:.4f}, s = {s_det:.4f}, ELBO = {elbo_vi:.4f}; exact log evidence {LOGZ_EXACT:.4f}; gap {LOGZ_EXACT - elbo_vi:.4f} nats")
print(f"implied tau    : mean {vi_tau['mean']:.4f}, sd {vi_tau['sd']:.4f}, 95 % quantile {vi_tau['q95']:.4f}   (exact {exact['mean']:.4f}, {exact['sd']:.4f}, {exact['q95']:.4f})")
plt.figure(figsize=(5, 3)); plt.plot(elbos, lw=0.4); plt.axhline(LOGZ_EXACT, color="k", lw=0.6); plt.ylim(LOGZ_EXACT - 1.5, LOGZ_EXACT + 0.3)
plt.xlabel("step"); plt.ylabel("ELBO estimate"); plt.show()

# %% [markdown]
# **The three forms of the ELBO.** For the fitted $q$, compute by quadrature on a grid of $\phi$:
#
# 1. $\log p(\mathbf y) - \mathrm{KL}\big(q \,\|\, p(\phi \mid \mathbf y)\big)$;
# 2. $\mathbb E_q[\log p(\mathbf y \mid \phi)] - \mathrm{KL}\big(q \,\|\, p(\phi)\big)$, with $p(\phi)$ the prior of $\log\tau$;
# 3. $\mathbb E_q[\log p(\mathbf y, \phi)] + \mathbb H[q]$.
#
# They must agree to the accuracy of the quadrature.

# %%
PHI = np.linspace(m_det - 12 * s_det, m_det + 12 * s_det, 40_001)
q_phi = stats.norm.pdf(PHI, m_det, s_det)
log_q = stats.norm.logpdf(PHI, m_det, s_det)
log_prior_phi = stats.halfnorm.logpdf(np.exp(PHI), scale=TAU_SCALE) + PHI
log_lik_phi = log_lik_tau(np.exp(PHI))

def E_q(f):
    """Expectation under the fitted q of a function tabulated on PHI."""
    return float(integrate.trapezoid(q_phi * f, PHI))

# >>> SOLUTION
log_post_phi = log_lik_phi + log_prior_phi - LOGZ_EXACT
kl_post = E_q(log_q - log_post_phi)
form1 = LOGZ_EXACT - kl_post
form2 = E_q(log_lik_phi) - E_q(log_q - log_prior_phi)
form3 = E_q(log_lik_phi + log_prior_phi) - E_q(log_q)
# === STUB
#| kl_post = ...   # TODO: KL(q || posterior of phi)
#| form1 = ...
#| form2 = ...
#| form3 = ...
# <<< END
results["a3"].update(form1=form1, form2=form2, form3=form3, kl_post=kl_post, expected_log_lik=E_q(log_lik_phi),
                     kl_prior=E_q(log_q - log_prior_phi))
print(f"ELBO in its three forms: {form1:.5f}, {form2:.5f}, {form3:.5f};  KL(q || posterior) = {kl_post:.4f} nats")
print(f"second form: expected log likelihood {E_q(log_lik_phi):.4f} minus KL(q || prior) {E_q(log_q - log_prior_phi):.4f}")

# %% [markdown]
# **Three normals for one posterior.** There are now three normal approximations of the posterior of $\phi = \log\tau$:
#
# - the Laplace approximation of A2 (curvature at the mode);
# - the variational optimum, which minimises $\mathrm{KL}(q \,\|\, p)$;
# - the normal that minimises the other direction, $\mathrm{KL}(p \,\|\, q)$. The notes show that this is the normal with the **mean and variance of the posterior** (moment matching).
#
# Compute both divergences for all three by quadrature, and the 95 % quantile of $\tau$ each implies.

# %%
def kl_both(m, s):
    """(KL(p || q), KL(q || p)) in nats, for q = N(m, s^2) and p the exact posterior of phi."""
    # >>> SOLUTION
    forward = integrate.trapezoid(post_phi * (np.log(post_phi) - stats.norm.logpdf(phi_grid, m, s)), phi_grid)
    return float(forward), float(LOGZ_EXACT - elbo_quadrature(m, s))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

three = dict(laplace=(lap_log["mode_phi"], lap_log["sd_phi"]), reverse=(m_det, s_det), forward=(mean_phi, sd_phi))
results["a3"]["three_normals"] = {}
print(f"{'':28s} {'m':>8s} {'s':>7s} {'KL(p||q)':>9s} {'KL(q||p)':>9s} {'95 % of tau':>12s}")
for name, label in (("laplace", "Laplace"), ("reverse", "min KL(q||p), variational"), ("forward", "min KL(p||q), moments")):
    m_, s_ = three[name]
    kf, kr = kl_both(m_, s_)
    results["a3"]["three_normals"][name] = dict(m=float(m_), s=float(s_), kl_forward=kf, kl_reverse=kr, q95=lognormal_summary(m_, s_)["q95"],
                                                sd_tau=lognormal_summary(m_, s_)["sd"])
    print(f"{label:28s} {m_:8.4f} {s_:7.4f} {kf:9.4f} {kr:9.4f} {lognormal_summary(m_, s_)['q95']:12.4f}")
print(f"{'exact':28s} {mean_phi:8.4f} {sd_phi:7.4f} {'':9s} {'':9s} {exact['q95']:12.4f}")

# %% [markdown]
# **A more flexible family.** A normal in $\phi$ cannot be skewed. Push the standard normal draw through a monotone map with two more parameters, skewness $a$ and tail weight $b$:
#
# $$\phi = T(\varepsilon) = m + s\,\sinh\!\Big(\frac{\operatorname{arcsinh}\varepsilon + a}{b}\Big) .$$
#
# For $a = 0$, $b = 1$ this is the normal family. The density of $\phi$ follows from the change of variables, so the entropy is $\mathbb H[q] = \tfrac12\log(2\pi e) + \mathbb E_\varepsilon[\log T'(\varepsilon)]$, and the ELBO can be computed with the same quadrature. This is the smallest example of a normalising flow.
#
# Implement the map with its log-derivative, maximise the ELBO over $(m, \log s, a, \log b)$ starting from the normal optimum, and compare the gap to the log evidence.

# %%
def sas(eps, m, s, a, b):
    """The map T and log T'(eps)."""
    # >>> SOLUTION
    u = (np.arcsinh(eps) + a) / b
    return m + s * np.sinh(u), np.log(s) + np.log(np.cosh(u)) - np.log(b) - 0.5 * np.log1p(eps**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def elbo_flow(p):
    phi_, log_det = sas(GH_X, p[0], np.exp(p[1]), p[2], np.exp(p[3]))
    return float(GH_W @ (ell(phi_) + log_det) + 0.5 * np.log(2 * np.pi * np.e))

# >>> SOLUTION
flow = optimize.minimize(lambda p: -elbo_flow(p), [m_det, np.log(s_det), 0.0, 0.0], method="Nelder-Mead",
                         options=dict(xatol=1e-9, fatol=1e-13, maxiter=20_000))
p_flow = flow.x
# === STUB
#| p_flow = ...   # TODO: the maximiser of elbo_flow, started at [m_det, log s_det, 0, 0]
# <<< END
eps_fine = np.linspace(-9, 9, 100_001)
tau_flow = np.exp(sas(eps_fine, p_flow[0], np.exp(p_flow[1]), p_flow[2], np.exp(p_flow[3]))[0])
w_fine = stats.norm.pdf(eps_fine)
mean_flow = float(integrate.trapezoid(w_fine * tau_flow, eps_fine))
flow_tau = dict(mean=mean_flow, sd=float(np.sqrt(integrate.trapezoid(w_fine * (tau_flow - mean_flow) ** 2, eps_fine))),
                q95=float(np.exp(sas(np.array([1.6449]), p_flow[0], np.exp(p_flow[1]), p_flow[2], np.exp(p_flow[3]))[0][0])))
results["a3"]["flow"] = dict(a=float(p_flow[2]), b=float(np.exp(p_flow[3])), elbo=elbo_flow(p_flow), gap=LOGZ_EXACT - elbo_flow(p_flow), tau=flow_tau)
print(f"normal family  : ELBO {elbo_vi:.4f}, gap {LOGZ_EXACT - elbo_vi:.4f} nats")
print(f"flexible family: ELBO {elbo_flow(p_flow):.4f}, gap {LOGZ_EXACT - elbo_flow(p_flow):.4f} nats   (a = {p_flow[2]:.3f}, b = {np.exp(p_flow[3]):.3f})")
print(f"implied tau    : mean {flow_tau['mean']:.4f}, sd {flow_tau['sd']:.4f}, 95 % quantile {flow_tau['q95']:.4f}   (exact {exact['mean']:.4f}, {exact['sd']:.4f}, {exact['q95']:.4f})")

# %% [markdown]
# **Two estimators of the same gradient.** The score-function estimator needs no derivative of $\ell$: $\partial\mathcal L/\partial m = \mathbb E_q\big[(\ell(\phi) - \log q(\phi))\,(\phi - m)/s^2\big]$. Compare the variance of its single-draw estimates with that of the reparametrisation estimator, at the starting point of the optimisation, $m = \log 0.5$, $s = 0.5$.

# %%
m0, s0 = np.log(0.5), 0.5
eps = rng.standard_normal(200_000)
phi0 = m0 + s0 * eps
# >>> SOLUTION
g_rep = d_ell(phi0)
g_score = (ell(phi0) - stats.norm.logpdf(phi0, m0, s0)) * (phi0 - m0) / s0**2
# === STUB
#| g_rep = ...     # TODO: single-draw reparametrisation estimates of dL/dm
#| g_score = ...   # TODO: single-draw score-function estimates of dL/dm
# <<< END
results["a3"].update(grad_rep_mean=float(g_rep.mean()), grad_score_mean=float(g_score.mean()),
                     grad_rep_sd=float(g_rep.std()), grad_score_sd=float(g_score.std()),
                     grad_var_ratio=float(g_score.var() / g_rep.var()))
print(f"dL/dm at the start: reparametrisation {g_rep.mean():+.3f} (sd of one draw {g_rep.std():.2f}),"
      f" score function {g_score.mean():+.3f} (sd {g_score.std():.2f}); variance ratio {g_score.var() / g_rep.var():.0f}")

# %% [markdown]
# **Stop and explain.**
# 1. The ELBO of the fitted normal is below the log evidence. What is the gap, in words, and what did the flexible family do to it?
# 2. Order the three normals by their width $s$ and explain the order. Which gives the best 95 % quantile of $\tau$, and is that the one with the right variance of $\log\tau$?

# %% [markdown] solution
# **Answer.** 1. The gap is $\mathrm{KL}(q \,\|\, p(\phi \mid \mathbf y))$: the number of nats by which the best member of the family still differs from the posterior, 0.040 for the normal. It would be zero only if the posterior of $\log\tau$ were normal. The three forms are the same number read three ways: evidence minus what the approximation loses; fit to the data minus the cost of moving away from the prior; expected log joint plus entropy. Two more parameters cut the gap to 0.012. Since the evidence does not depend on $q$, a higher ELBO *is* a smaller divergence: the ELBO ranks families on the same model and data without any reference solution, which is the one diagnostic variational inference carries with it. It does not say how small the remaining divergence is.
#
# 2. Laplace 0.43, variational 0.49, moment-matched 0.65. The posterior of $\log\tau$ has a long lower tail. Minimising $\mathrm{KL}(p \,\|\, q)$ averages $\log(p/q)$ *under $p$*: every region where $p$ has mass must be covered, tail included, so $q$ takes the full variance. Minimising $\mathrm{KL}(q \,\|\, p)$ averages under $q$: $q$ is punished for placing mass where $p$ is small and not at all for missing a region it does not reach. Covering the thin lower tail would push mass into the steep upper side as well; the optimum leaves the tail out. The Laplace approximation does not average: it reads the curvature at one point, where the density is most peaked. Each optimum wins on its own divergence, as the table shows.
#
# The Laplace and the variational normal both give 0.45 for the 95 % quantile of $\tau$, against the exact 0.43. The moment-matched normal has exactly the right mean and variance of $\log\tau$ and the worst upper quantile: 0.55. Its symmetric shape turns the variance of the lower tail into an upper tail that is not there. "Underestimates the variance" is a statement about a second moment in one parametrisation; whether that matters depends on the quantity wanted, and here the budget wants the upper side of $\tau$.

# %% [markdown]
# ## A4. Mean-field, full covariance, Laplace and NUTS on one posterior
#
# The full model has ten unknowns: $\mu$, $\tau$ and eight $\theta_j$. NumPyro builds a variational family ("guide") automatically in unconstrained coordinates ($\log\tau$ for $\tau$):
#
# - `AutoNormal`: a product of independent normals, the mean-field family;
# - `AutoMultivariateNormal`: one normal with a full covariance matrix.
#
# Two references. NUTS is an adaptive Hamiltonian Monte Carlo sampler (the subject of Week 1.13); it is used here as a library routine. It is run in the coordinates $\theta_j = \mu + \tau\eta_j$ ("non-centred") when the sessions are noisy compared with their spread, and in the coordinates of the model as written ("centred") otherwise; `prefer_centred` applies that rule. Because the model is conditionally normal there is also an **exact** reference: every moment is a one-dimensional integral over $\tau$ (`exact_moments`, given). The exact column is the referee, for the sampler as well.
#
# 1. Write the model.
# 2. Write `fit_guide`: run SVI (Adam with a decaying step, four particles per step), draw from the fitted guide, and estimate the final ELBO from the last 500 values of the loss, where the step is already small.
# 3. Read the table of posterior standard deviations and of their ratios to the exact values for $\mu$, $\tau$, the $\theta_j$, and the true deviation of the **next** session, $\theta_\text{new} = \mu + \tau\varepsilon$.

# %%
def model(y, s, tau_scale=TAU_SCALE):
    """mu ~ N(0, 1); tau ~ HalfNormal(tau_scale); theta_j ~ N(mu, tau); y_j ~ N(theta_j, s_j)."""
    # >>> SOLUTION
    mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
    tau = numpyro.sample("tau", dist.HalfNormal(tau_scale))
    with numpyro.plate("sessions", len(s)):
        theta = numpyro.sample("theta", dist.Normal(mu, tau))
        numpyro.sample("y", dist.Normal(theta, s), obs=y)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

model_nc = reparam(model, config={"theta": LocScaleReparam(0)})              # the same model in non-centred coordinates

def exact_moments(y, s, tau_scale=TAU_SCALE):
    """Exact posterior summaries by integrating over tau on a grid."""
    grid, dens, logz = exact_tau(y, s, tau_scale)
    v = s**2 + grid[:, None] ** 2
    var_mu = 1 / (1 + np.sum(1 / v, axis=1))
    mean_mu = var_mu * np.sum(y / v, axis=1)
    B = s**2 / v
    mean_th = (1 - B) * y + B * mean_mu[:, None]
    var_th = (1 - B) * s**2 + B**2 * var_mu[:, None]
    avg = lambda f: integrate.trapezoid(f * (dens if np.ndim(f) == 1 else dens[:, None]), grid, axis=0)
    total_sd = lambda mean, var: np.sqrt(avg(var) + avg(mean**2) - avg(mean) ** 2)
    tau_summary = summary_on_grid(grid, dens)
    return dict(sd_mu=float(total_sd(mean_mu, var_mu)), sd_tau=tau_summary["sd"], mean_tau=tau_summary["mean"], q95_tau=tau_summary["q95"],
                sd_theta=total_sd(mean_th, var_th).tolist(), sd_new=float(total_sd(mean_mu, var_mu + grid**2)), logz=logz)

def summarise(mu, tau, theta, key=7):
    """Posterior summaries from draws, including the next session's true deviation."""
    mu, tau, theta = np.asarray(mu), np.asarray(tau), np.asarray(theta)
    new = mu + tau * np.random.default_rng(key).standard_normal(mu.size)
    return dict(sd_mu=float(mu.std()), sd_tau=float(tau.std()), mean_tau=float(tau.mean()), q95_tau=float(np.quantile(tau, 0.95)),
                sd_theta=theta.std(axis=0).tolist(), sd_new=float(new.std()))

def prefer_centred(y, s):
    """Centred coordinates when the groups are measured better than they differ (moment estimate of tau above the median s)."""
    return bool(max(np.var(y, ddof=1) - np.mean(s**2), 0.0) > np.median(s**2))

def run_nuts(y, s, tau_scale=TAU_SCALE, seed=0, warmup=500, samples=4000):
    """One chain of NUTS. (Several chains and their diagnostics belong to Week 1.13; here the exact column does the checking.)"""
    centred = prefer_centred(y, s)
    mcmc = MCMC(NUTS(model if centred else model_nc, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), y, s, tau_scale, extra_fields=("diverging",))
    d = mcmc.get_samples()
    theta = d["theta"] if centred else d["mu"][:, None] + d["tau"][:, None] * d["theta_decentered"]
    return dict(summarise(d["mu"], d["tau"], theta), divergences=int(mcmc.get_extra_fields()["diverging"].sum()), centred=centred)

def fit_guide(guide_class, y, s, tau_scale=TAU_SCALE, mdl=None, steps=3000, seed=1, draws=20_000):
    """Fit a guide by SVI. Returns the summary of its draws; 'elbo' is minus the mean of the last 500 loss values."""
    mdl = model if mdl is None else mdl
    # >>> SOLUTION
    guide = guide_class(mdl)
    schedule = jax.example_libraries.optimizers.exponential_decay(0.03, steps // 3, 0.3)
    svi = SVI(mdl, guide, numpyro.optim.Adam(schedule), Trace_ELBO(num_particles=4))
    fit = svi.run(jax.random.PRNGKey(seed), steps, y, s, tau_scale, progress_bar=False)
    d = guide.sample_posterior(jax.random.PRNGKey(seed + 1), fit.params, sample_shape=(draws,))
    theta = d["theta"] if "theta" in d else d["mu"][:, None] + d["tau"][:, None] * d["theta_decentered"]
    out = summarise(d["mu"], d["tau"], theta)
    out["elbo"] = -float(np.mean(np.asarray(fit.losses)[-500:]))
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def add_ratios(r, ref):
    """Ratios of the summaries of r to those of the reference."""
    r["ratio"] = dict(mu=r["sd_mu"] / ref["sd_mu"], tau=r["sd_tau"] / ref["sd_tau"], mean_tau=r["mean_tau"] / ref["mean_tau"],
                      q95_tau=r["q95_tau"] / ref["q95_tau"], theta=float(np.mean(np.array(r["sd_theta"]) / np.array(ref["sd_theta"]))),
                      theta_min=float(np.min(np.array(r["sd_theta"]) / np.array(ref["sd_theta"]))),
                      theta_max=float(np.max(np.array(r["sd_theta"]) / np.array(ref["sd_theta"]))),
                      new=r["sd_new"] / ref["sd_new"])
    return r

def compare(y, s, guides, tau_scale=TAU_SCALE, steps=3000):
    """Exact, NUTS and each guide, with the ratios to the exact values."""
    out = dict(exact=exact_moments(y, s, tau_scale), nuts=run_nuts(y, s, tau_scale))
    for name, (cls, mdl) in guides.items():
        out[name] = fit_guide(cls, y, s, tau_scale, mdl, steps=steps)
    for name in out:
        add_ratios(out[name], out["exact"])
    return out

def print_table(out, max_theta=8):
    names = list(out)
    print(f"{'posterior sd':16s}" + "".join(f"{n:>12s}" for n in names))
    rows = [("mu", lambda r: r["sd_mu"]), ("tau", lambda r: r["sd_tau"])]
    rows += [(f"theta_{j + 1}", lambda r, j=j: r["sd_theta"][j]) for j in range(min(max_theta, len(out["exact"]["sd_theta"])))]
    rows += [("next", lambda r: r["sd_new"]), ("mean of tau", lambda r: r["mean_tau"]), ("95 % of tau", lambda r: r["q95_tau"])]
    for label, get in rows:
        print(f"{label:16s}" + "".join(f"{get(out[n]):12.4f}" for n in names))
    print(f"\n{'ratio to exact':16s}" + "".join(f"{n:>12s}" for n in names))
    for label, key in (("sd mu", "mu"), ("sd tau", "tau"), ("sd theta (mean)", "theta"), ("sd theta (min)", "theta_min"), ("sd theta (max)", "theta_max"),
                       ("sd next", "new"), ("mean of tau", "mean_tau"), ("95 % of tau", "q95_tau")):
        print(f"{label:16s}" + "".join(f"{out[n]['ratio'][key]:12.3f}" for n in names))

a4 = compare(Y, S_J, dict(normal=(AutoNormal, None), mvn=(AutoMultivariateNormal, None)))
print_table(a4)
print(f"\nNUTS: {'centred' if a4['nuts']['centred'] else 'non-centred'} coordinates, {a4['nuts']['divergences']} divergent transitions")
print(f"exact log evidence {a4['exact']['logz']:.3f};  ELBO: AutoNormal {a4['normal']['elbo']:.3f}, AutoMultivariateNormal {a4['mvn']['elbo']:.3f}")
results["a4"] = a4

# %% [markdown]
# **Laplace on the full posterior.** A2 took the mode *after* integrating $\mu$ and the $\theta_j$ out. The usual recipe takes the mode of the joint density of all ten unknowns. `neg_log_joint_full` (given) is that density in unconstrained coordinates, $\mathbf x = (\mu, \log\tau, \eta_1, \dots, \eta_8)$ for the non-centred form and $(\mu, \log\tau, \theta_1, \dots, \theta_8)$ for the centred one.
#
# 1. Apply your `laplace` (with `method="BFGS"`) to the non-centred form. Draw from the resulting normal, transform the draws to $\mu$, $\tau$, $\theta$, and summarise them as before.
# 2. For the centred form, evaluate the log joint density on the line $\theta_j = \mu = \bar y$ for $\tau = 0.1, 0.01, 0.001$. Where is its mode?

# %%
def neg_log_joint_full(x, centred, y=Y, s=S_J, tau_scale=TAU_SCALE):
    """-log p(y, mu, log tau, theta or eta), with the Jacobian of tau -> log tau."""
    mu, phi_, z = x[0], x[1], np.asarray(x[2:])
    tau = np.exp(phi_)
    lp = stats.norm.logpdf(mu) + stats.halfnorm.logpdf(tau, scale=tau_scale) + phi_
    if centred:
        lp += np.sum(stats.norm.logpdf(z, mu, tau)) + np.sum(stats.norm.logpdf(y, z, s))
    else:
        lp += np.sum(stats.norm.logpdf(z)) + np.sum(stats.norm.logpdf(y, mu + tau * z, s))
    return -float(lp)

# >>> SOLUTION
mode_f, cov_f, logz_f = laplace(lambda x: neg_log_joint_full(x, centred=False), np.r_[0.0, np.log(0.2), np.zeros(8)], method="BFGS")
draws = rng.multivariate_normal(mode_f, cov_f, 20_000)
lap_full = summarise(draws[:, 0], np.exp(draws[:, 1]), draws[:, :1] + np.exp(draws[:, 1:2]) * draws[:, 2:])
y_bar = float(np.sum(Y / S_J**2) / np.sum(1 / S_J**2))
ridge = [-neg_log_joint_full(np.r_[y_bar, np.log(t), np.full(8, y_bar)], centred=True) for t in (0.1, 0.01, 0.001)]
# === STUB
#| mode_f, cov_f, logz_f = ...   # TODO: laplace on the non-centred joint
#| lap_full = ...                # TODO: summarise(mu, tau, theta) from 20 000 draws of N(mode_f, cov_f)
#| y_bar = float(np.sum(Y / S_J**2) / np.sum(1 / S_J**2))
#| ridge = ...                   # TODO: log joint of the centred form at theta_j = mu = y_bar, for tau = 0.1, 0.01, 0.001
# <<< END
add_ratios(lap_full, a4["exact"])
lap_full.update(mode_tau=float(np.exp(mode_f[1])), mode_eta_rms=float(np.sqrt(np.mean(mode_f[2:] ** 2))), logz=logz_f,
                evidence_ratio=float(np.exp(logz_f - a4["exact"]["logz"])))
results["a4"].update(laplace_full=lap_full, centred_ridge=[float(v) for v in ridge],
                     ridge_step=float(ridge[2] - ridge[1]), laplace_marginal_evidence_ratio=float(np.exp(lap_log["logz"] - LOGZ_EXACT)))
print(f"Laplace on the non-centred joint: mode at tau = {lap_full['mode_tau']:.3f}, rms of the eta_j at the mode {lap_full['mode_eta_rms']:.2f}")
print(f"{'':30s} {'mean tau':>9s} {'sd tau':>8s} {'sd mu':>8s} {'sd next':>8s} {'evidence / exact':>17s}")
print(f"{'exact':30s} {a4['exact']['mean_tau']:9.4f} {a4['exact']['sd_tau']:8.4f} {a4['exact']['sd_mu']:8.4f} {a4['exact']['sd_new']:8.4f} {1.0:17.3f}")
print(f"{'Laplace, joint (non-centred)':30s} {lap_full['mean_tau']:9.4f} {lap_full['sd_tau']:8.4f} {lap_full['sd_mu']:8.4f} {lap_full['sd_new']:8.4f} {lap_full['evidence_ratio']:17.3f}")
print(f"{'Laplace, marginal (A2, log)':30s} {lap_log['mean']:9.4f} {lap_log['sd']:8.4f} {'':8s} {'':8s} {np.exp(lap_log['logz'] - LOGZ_EXACT):17.3f}")
print(f"centred joint on the line theta_j = mu = y_bar: log density {ridge[0]:.2f}, {ridge[1]:.2f}, {ridge[2]:.2f} at tau = 0.1, 0.01, 0.001"
      f"   (7 log 10 = {7 * np.log(10):.2f} per decade)")

# %% [markdown]
# **Stop and explain.**
# 1. Which quantity does the mean-field guide get most wrong, and which does the full-covariance guide still get wrong? Why can a full covariance matrix not repair it? The predictive standard deviation of the next session comes out almost right with both guides: is that reassuring?
# 2. The Laplace approximation of the joint density returns a $\tau$ three times too large in one set of coordinates and has no mode at all in the other. Why is neither near the posterior mean, when the Laplace approximation of A2 was adequate?

# %% [markdown] solution
# **Answer.** 1. The standard deviation of $\tau$: the mean-field guide gives 0.60 of the exact value (a third of the variance) and the full-covariance guide 0.66. For $\mu$ the product family gives 0.77, because it has lost the positive correlation of $\mu$ with the $\theta_j$ (the notes derive the factor $\sqrt{1 - B}$ for known $\tau$), and the full covariance restores most of it (0.90). The $\theta_j$ are 4 % too narrow on average with either guide, and individually between 13 % too narrow and 4 % too wide. The spread of $\tau$ is different in kind: the width of the $\theta_j$ around $\mu$ *is* $\tau$, so the posterior is a funnel, wide in $\theta$ where $\tau$ is large and narrow where it is small. A multivariate normal has one covariance matrix for all values of $\log\tau$; it cannot be a funnel. Both guides settle on the part they can fit and leave out the neck, which is the lower tail of $\log\tau$ seen in A3. The ELBO says so, in its way: the full-covariance guide is about 0.5 nats below the log evidence and the mean-field guide 0.9, against 0.04 for the normal fitted to the marginal of $\log\tau$ alone. (The exact optimum of the mean-field family, found without sampling noise in `tests/test_solutions.py`, lies 0.85 nats below the log evidence; the stochastic fit stops a few hundredths of a nat short of it, and its standard deviations agree with those of the optimum to 2 %.)
#
# The predictive standard deviation is within 3 % of the exact value, but not because the guides are right: $\mathbb V[\theta_\text{new}] = (\mathbb E\tau)^2 + \mathbb V[\tau] + \mathbb V[\mu]$, and a mean of $\tau$ that is 16 % too high compensates a spread that is 40 % too low. The 95 % quantile of $\tau$ is 10 % too low with both. Two errors that cancel in one summary do not cancel in the next one, and nothing inside the variational fit says which summaries can be trusted.
#
# 2. In the centred coordinates the joint density contains $\prod_j \mathcal N(\theta_j; \mu, \tau^2)$, which is $\tau^{-8}$ when all $\theta_j = \mu$; with the Jacobian $\tau$ the density grows like $\tau^{-7}$ as $\tau \to 0$, by 16 nats per decade without bound. There is no mode, only a ridge running into the neck of the funnel; an optimiser walks along it for as long as it is allowed to and ends at complete pooling with zero width. In the non-centred coordinates the density is bounded and has a mode, but at $\tau = 0.68$ with all $\eta_j$ small: with $\eta$ near zero the likelihood hardly constrains $\tau$, so the mode sits near the maximum of the prior density of $\log\tau$, and the curvature there gives standard deviations two to three times too large (3.1 for $\tau$, 2.3 for $\mu$) and an evidence forty times too small. A mode in ten dimensions is the highest point of a density; the mass is where density times volume is large, and in a funnel the two are far apart. The Laplace approximation of A2 worked because $\mu$ and the $\theta_j$ had been integrated out exactly first and only then was a mode taken, in one dimension. That order (integrate what is normal, approximate what is left) is the principle behind the nested Laplace approximations used for latent Gaussian models.

# %% [markdown]
# ## Part B — The per-pixel response of your camera
#
# **Own data, about 1 h.** The hierarchical calibration model of Week 1.10, Part B: each pixel has its own response $\theta_p$ (percent deviation from the mean response), the pixels come from a population $\mathcal N(\mu, \tau^2)$, where $\tau$ is the response non-uniformity, and each pixel's response is estimated from a few exposures with standard uncertainty $s_p$. The cell below fits a straight line of signal against exposure time (exposure series) or reference radiance (calibration levels) for every pixel, as in Week 1.10, and returns $y_p$ and $s_p$ for a seeded sample of `N_PIX` pixels from the central quarter of the frame.
#
# Three regimes from the same camera: all points of the series, only the three shortest exposures (or lowest levels), and only the two shortest. Each pixel is noisier from one to the next, so the shrinkage factor $B$ rises.
#
# **Assumptions to replace with your own.** The target is uniform over the sampled pixels (otherwise $\tau$ contains the scene and the vignetting). The prior of $\tau$ is half-normal with scale `TAU_SCALE_PIX` = 2 %, of the order of a data-sheet non-uniformity. The noise is pooled over pixels, one variance per exposure.
#
# For known $\tau$ the notes derive how wrong mean-field is for $\mu$: the ratio of its standard deviation to the true one is $\sqrt{1 - B}$ in centred coordinates and $\sqrt{B}$ in non-centred coordinates, with $B = s^2/(s^2 + \tau^2)$ the shrinkage factor of Week 1.10.
#
# 1. Compute $B$ from the moment estimate of $\tau$ and write down the two predicted ratios.
# 2. Run `compare` with two guides: `AutoNormal` on the model as written (`normal`) and `AutoNormal` on the non-centred model (`normal_nc`).
# 3. The number for the budget: the flat-field correction of one pixel is uncertain by the posterior standard deviation of $\theta_p$; for two cameras the differential error is $\sqrt2$ times that (assuming the second camera behaves like the first), to be held against the requirement of 0.145 % from Week 1.6.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
N_PIX, TAU_SCALE_PIX, GAIN_DIFF, F_REF, U_D_REQUIRED = 24, 2.0, 103.61, 1.5, 0.145

def pixel_responses(cam, n_points=None, n_pixels=N_PIX, seed=114):
    """(y, s) in percent for a seeded sample of pixels, and the number of points used; None if the data do not allow it."""
    try:
        series = [e for e in data.load_exposure_series() if e["camera"] == cam]
    except Exception as err:
        print("exposure series could not be loaded:", err); series = []
    if len(series) >= 2:
        x = np.array([e["exposure_s"] for e in series])
        stacks = [e["frames"] - (e["dark"].mean(axis=0) if e["dark"] is not None else 0.0) for e in series]
    else:
        try:
            lv = [l for l in data.load_calibration() if l.camera == cam]
        except Exception as err:
            print("calibration could not be loaded:", err); lv = []
        x = np.array([l.radiance_ref for l in lv])
        stacks = [l.frames - l.dark_level() for l in lv]
    if len(stacks) < 2 or min(len(f) for f in stacks) < 2 or len({f.shape[1:] for f in stacks}) != 1:
        return None
    order = np.argsort(x)[:n_points]
    x = x[order]
    S = np.stack([stacks[i].mean(axis=0) for i in order])
    s2 = np.array([max(stacks[i].var(axis=0, ddof=1).mean() / len(stacks[i]), 1e-12) for i in order])   # pooled over pixels
    w = 1 / s2
    xm = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xm) ** 2)
    slope = np.tensordot(w * (x - xm), S, axes=(0, 0)) / sxx
    ny, nx = slope.shape
    central = slope[ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4].ravel()
    pick = np.random.default_rng(seed).choice(central.size, min(n_pixels, central.size), replace=False)
    g = central[pick]
    return 100 * (g / g.mean() - 1), np.full(g.size, 100 * np.sqrt(1 / sxx) / g.mean()), len(x)

own = dict(standin=data.using_standin(), available=False, tau_scale=TAU_SCALE_PIX, n_pixels=N_PIX, configs={})
try:
    cams = sorted(data.load_manifest().get("cameras", {}))
except Exception as err:
    print("manifest could not be read:", err); cams = []
cam = "in" if "in" in cams else (cams[0] if cams else None)
full = pixel_responses(cam) if cam else None
if full is None:
    print("no exposure series or calibration levels with at least two points and two frames each: Part B is skipped")
else:
    own.update(available=True, camera=cam)
    todo = [("all", full)] + [(label, pixel_responses(cam, k)) for label, k in (("three", 3), ("two", 2)) if full[2] > k]
    for label, (y_pix, s_pix, n_pts) in todo:
        # >>> SOLUTION
        tau_mom = float(np.sqrt(max(np.var(y_pix, ddof=1) - np.mean(s_pix**2), 0.0)))
        B = float(np.median(s_pix**2 / (s_pix**2 + tau_mom**2))) if tau_mom > 0 else 1.0
        predicted = dict(centred=float(np.sqrt(1 - B)), noncentred=float(np.sqrt(B)))
        fits = compare(y_pix, s_pix, dict(normal=(AutoNormal, None), normal_nc=(AutoNormal, model_nc)), tau_scale=TAU_SCALE_PIX, steps=2000)
        # === STUB
        #| tau_mom = ...     # TODO: moment estimate of tau (Week 1.10): variance of y minus mean s^2, floored at zero
        #| B = ...           # TODO: median shrinkage factor
        #| predicted = dict(centred=..., noncentred=...)   # TODO: predicted ratio of the mean-field sd of mu to the true one
        #| fits = ...        # TODO: compare(...) with the two guides, tau_scale=TAU_SCALE_PIX, steps=2000
        # <<< END
        print(f"\n--- {label}: {n_pts} points, {len(y_pix)} pixels; s = {s_pix[0]:.3f} %, scatter of y {y_pix.std(ddof=1):.3f} %, moment tau {tau_mom:.3f} %, B = {B:.3f}")
        print_table(fits, max_theta=2)
        print(f"NUTS: {'centred' if fits['nuts']['centred'] else 'non-centred'}, {fits['nuts']['divergences']} divergent transitions;"
              f"  log evidence {fits['exact']['logz']:.2f}, ELBO {fits['normal']['elbo']:.2f} (centred), {fits['normal_nc']['elbo']:.2f} (non-centred)")
        print(f"mean-field sd of mu over exact: centred {fits['normal']['ratio']['mu']:.3f} (predicted {predicted['centred']:.3f}),"
              f" non-centred {fits['normal_nc']['ratio']['mu']:.3f} (predicted {predicted['noncentred']:.3f})")
        u_flat = float(np.mean(fits["exact"]["sd_theta"]))
        u_d = float(np.sqrt(2) * u_flat)
        budget = dict(u_flat=u_flat, u_d=u_d, u_F=GAIN_DIFF * u_d / 100, u_F_rel=GAIN_DIFF * u_d / 100 / F_REF, meets_requirement=bool(u_d <= U_D_REQUIRED),
                      u_d_uncorrected=float(np.sqrt(2) * fits["exact"]["sd_new"]))
        print(f"flat field of one pixel: {u_flat:.3f} %; differential, two cameras: {u_d:.3f} % (requirement {U_D_REQUIRED} %);"
              f" contribution to u(F): {budget['u_F']:.3f} = {100 * budget['u_F_rel']:.1f} % of F = 1.5")
        own["configs"][label] = dict(n_points=int(n_pts), s=float(s_pix[0]), sd_y=float(y_pix.std(ddof=1)), tau_mom=tau_mom, B=B,
                                     predicted=predicted, fits=fits, budget=budget)
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - In which regime is your flat field: $B$ near 0 (the data determine each pixel) or near 1 (the pooling does)? Did the measured mean-field ratios follow the two predictions?
# - Which of the two fits would you accept for the flat-field uncertainty of a pixel, and which for $\tau$? Add `mvn=(AutoMultivariateNormal, None)` to the guides: what does the full covariance repair?
# - The non-centred form is the one recommended for sampling when $B$ is large. What did it do to the mean-field fit when $B$ is small, and why?
# - Is the hierarchical normal model adequate for your pixels? Look at a histogram of the $y_p$: hot or dead pixels and a vignetting gradient are not draws from one normal population.

# %% [markdown] solution
# **Pointers.** On the stand-in, with all eleven exposures each pixel is known to 0.08 % against a non-uniformity of 1.1 %: $B = 0.005$. In the coordinates of the model the posterior is almost a product already, and mean-field agrees with the exact values to 1 % for the $\theta_p$ and to about 5 % for $\mu$ and $\tau$ (24 pixels determine $\tau$ well, so its posterior is nearly normal in $\log\tau$; the prediction $\sqrt{1 - B}$ assumed $\tau$ known, and the remaining few percent are the dependence of the width of $\mu$ on $\tau$, which a product also drops). The same family in the non-centred coordinates is wrong by the predicted factor for $\mu$, 0.08 against $\sqrt B = 0.07$: there every $\eta_p = (\theta_p - \mu)/\tau$ is tied to $\mu$ by a sharply determined $\theta_p$, the posterior is a thin ridge, and the product family takes its conditional width. Its ELBO is seven nats below the centred one, which is the warning available without a reference. With three exposures $B = 0.28$, and the predictions $\sqrt{1 - B} = 0.85$ and $\sqrt B = 0.53$ are met by the measured 0.85 and 0.52: neither set of coordinates makes the posterior a product any more, and $\tau$ comes out at 0.72 and 0.58 of its true spread. With two exposures $B = 0.73$ and the order reverses, as predicted: the non-centred product gives 0.86 for $\mu$ (predicted 0.85) and the centred one 0.61 (predicted 0.52; the prediction assumed $\tau$ known, and these data leave $\tau$ uncertain by more than half its value). The non-centred ELBO is now the higher one, by 1.1 nats. Both fits lose much of the spread of $\tau$: they return 0.61 (non-centred) and 0.34 (centred) of it. The flat-field uncertainty of a pixel is right to 2 % on average in the centred coordinates in the first two regimes, so for the map itself mean-field is adequate there; in the third the average is within 3 % but single pixels are off by up to 23 %. The hyperparameters are where mean-field fails, in proportion to how badly the data determine them (A4, with eight groups, is the hard case). The full covariance was not run in this part. In a separate run on the stand-in it raised the ratio for $\mu$ in the second regime from 0.85 to 0.95 and for $\tau$ from 0.72 to 0.87; these two numbers are not produced by this notebook and the checkpoints do not mark them.
#
# For the budget: with all exposures the differential flat-field term is 0.11 %, inside the 0.145 % of Week 1.6 (7.6 % of $F$); with three exposures it is 0.82 %, more than half of $F$, and with two 1.24 %, 86 % of $F$. On your own data the model check matters more than the inference method: a vignetting gradient or a structured target makes the "population" non-normal and puts scene structure into $\tau$; fit and remove a smooth surface first (Week 1.7), or sample pixels from a small patch. The scale of 2 % in the prior of $\tau$ is an assumption; with 24 pixels the data dominate it, which you can confirm by halving and doubling it. NUTS and the exact column agree to its Monte Carlo error (a few percent on a standard deviation from 4000 draws of one chain), so either can serve as the reference; on a model without an exact column the sampler is the reference, and Week 1.13 supplies its diagnostics.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
