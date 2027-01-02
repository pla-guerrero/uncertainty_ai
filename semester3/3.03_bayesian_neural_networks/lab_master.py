# %% [markdown]
# # Lab 3.3 — Bayesian neural networks
#
# **Practice, 6.5 h.** Part A (from scratch, about 4.5 h): three approximate posteriors, each first on a model whose exact posterior is known (Week 1.9), then on a small network against a Hamiltonian Monte Carlo reference. Part R (reproduction, about 2 h): the missing in-between uncertainty of Foong et al., and the logic of the cold-posterior effect of Wenzel et al. and Izmailov et al.
#
# **First checkpoint:** A1 and A2 (the exact posterior of the sanity case, and your hand-derived gradient against it).
#
# Everything here is **synthetic**: a teaching function, a known noise level and a prior chosen for the exercise. Nothing is verified on real data, and there is no own-data part this week.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.3` marks it.
#
# The networks are small and everything runs on one CPU thread. The solved notebook takes one to two minutes.

# %%
import math
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
import torch

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from uqcourse import evaluation
from uqcourse.labs import save_results

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(33)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## The data and the model
#
# One input, one output, and a **gap** in the inputs: 20 points in $[-2, -0.7]$ and 20 in $[0.7, 2]$. The noise is Gaussian with known $\sigma = 0.1$. The truth is a fixed smooth function (a teaching choice; the model below does not contain it exactly).
#
# The network has one hidden layer of $H = 20$ tanh units, $f(x; \theta) = \sum_j v_j\tanh(a_jx + b_j) + c$, and the prior is
# $a_j, b_j \sim \mathcal N(0, 2^2)$, $v_j \sim \mathcal N(0, 1/H)$, $c \sim \mathcal N(0, 1)$: 61 weights, packed into one vector $\theta = (a, b, v, c)$.
#
# Methods are compared **in function space**: the mean and standard deviation of $f(x)$ on a grid, summarised at the data ($0.9 < |x| < 1.8$) and in the gap ($|x| < 0.35$).

# %%
N, SIGMA, H = 40, 0.1, 20
S1, S2, SC = 2.0, 1.0, 1.0                       # prior scales: first layer, output weights (times 1/sqrt(width)), output bias
P = 3 * H + 1

def truth(x):
    return 0.6 * np.sin(2.5 * x) + 0.25 * x**2 - 0.3

def draw_inputs(n):
    return np.concatenate([rng.uniform(-2.0, -0.7, n // 2), rng.uniform(0.7, 2.0, n // 2)])

x_train = draw_inputs(N)
y_train = truth(x_train) + SIGMA * rng.standard_normal(N)
x_test = rng.uniform(-2.0, 2.0, 200)             # held-out points, including the gap
y_test = truth(x_test) + SIGMA * rng.standard_normal(200)

GRID = np.linspace(-2.0, 2.0, 81)
IN_GAP = np.abs(GRID) < 0.35
AT_DATA = (np.abs(GRID) > 0.9) & (np.abs(GRID) < 1.8)
X_EVAL = np.concatenate([GRID, x_test])          # every method is evaluated here: grid first, then test points
PRIOR_SD = np.concatenate([np.full(2 * H, S1), np.full(H, S2 / np.sqrt(H)), [SC]])

def net_np(theta, x):
    """Network output for a stack of weight vectors theta (S, P) at inputs x (n,): array (S, n)."""
    theta = np.atleast_2d(theta)
    a, b, v, c = theta[:, :H], theta[:, H:2 * H], theta[:, 2 * H:3 * H], theta[:, 3 * H]
    return np.einsum("snh,sh->sn", np.tanh(x[None, :, None] * a[:, None, :] + b[:, None, :]), v) + c[:, None]

def net_t(theta, x):
    """The same in torch: theta (P,) or (S, P), x (n,)."""
    a, b, v, c = theta[..., :H], theta[..., H:2 * H], theta[..., 2 * H:3 * H], theta[..., 3 * H]
    hidden = torch.tanh(x[:, None] * a[..., None, :] + b[..., None, :])
    return (hidden * v[..., None, :]).sum(-1) + c[..., None]

def summary(f_samples):
    """Function-space summary of samples of f on X_EVAL: mean and sd on the grid, mean sd in the gap and at the data."""
    f_grid = f_samples[:, :len(GRID)]
    mean, sd = f_grid.mean(0), f_grid.std(0)
    return dict(mean=mean, sd=sd, sd_gap=float(sd[IN_GAP].mean()), sd_data=float(sd[AT_DATA].mean()),
                ratio=float(sd[IN_GAP].mean() / sd[AT_DATA].mean()))

xt, yt = torch.tensor(x_train), torch.tensor(y_train)
x_eval_t = torch.tensor(X_EVAL)
prior_sd_t = torch.tensor(PRIOR_SD)

def f_eval(theta):
    """f on X_EVAL for weight vectors theta (..., P), numpy or torch: array (..., n_eval). Evaluated in chunks to keep the memory small."""
    theta = theta.detach() if torch.is_tensor(theta) else torch.as_tensor(np.asarray(theta, dtype=np.float64))
    with torch.no_grad():
        out = torch.cat([net_t(chunk, x_eval_t) for chunk in theta.reshape(-1, P).split(200)])
    return out.reshape(*theta.shape[:-1], len(X_EVAL)).numpy()

# %% [markdown]
# ## A1. The sanity case: freeze the first layer
#
# Draw $M = 8$ hidden units from the prior and **freeze** them. What remains, $f(x) = \boldsymbol\phi(x)^\top\mathbf w$ with $\boldsymbol\phi(x) = \big(\tanh(a_1x + b_1), \dots, \tanh(a_Mx + b_M), 1\big)$, is Bayesian linear regression, and Week 1.9 gives its posterior exactly: $\mathcal N(\mathbf m_N, V_N)$ with precision $\Lambda = V_0^{-1} + \Phi^\top\Phi/\sigma^2$.
#
# Every approximate method of this week is run on this model first, where its error can be computed instead of guessed.
#
# 1. Implement the standard deviation of $f$ at the rows of a feature matrix for a given weight covariance.
# 2. Week 1.14 (restated in the notes, section 4): the factorised Gaussian that minimises $\mathrm{KL}(q\,\|\,p)$ for a Gaussian target has the exact mean and variances $1/\Lambda_{ii}$. Implement it, and compare weight space with function space.

# %%
M = 8
A_FROZEN, B_FROZEN = S1 * rng.standard_normal(M), S1 * rng.standard_normal(M)
V0 = np.diag(np.concatenate([np.full(M, S2**2 / M), [SC**2]]))

def features(x):
    return np.column_stack([np.tanh(np.outer(x, A_FROZEN) + B_FROZEN), np.ones_like(x)])

def blr_posterior(Phi, y, V0=V0, sigma=SIGMA):
    """Exact posterior of the weights for a zero-mean prior (Week 1.9): mean, covariance, precision."""
    Lam = np.linalg.inv(V0) + Phi.T @ Phi / sigma**2
    V = np.linalg.inv(Lam)
    return V @ Phi.T @ y / sigma**2, V, Lam

def function_sd(Phi_new, cov):
    """Standard deviation of f = phi^T w at each row of Phi_new when w has covariance cov."""
    # >>> SOLUTION
    return np.sqrt(np.einsum("ij,jk,ik->i", Phi_new, cov, Phi_new))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def meanfield_sd(Lam):
    """Standard deviations of the optimal factorised Gaussian for a Gaussian target with precision Lam."""
    # >>> SOLUTION
    return 1 / np.sqrt(np.diag(Lam))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

PHI, PHI_GRID = features(x_train), features(GRID)
mN, VN, LAM = blr_posterior(PHI, y_train)
sd_exact = function_sd(PHI_GRID, VN)
s_mf = meanfield_sd(LAM)
sd_mf = function_sd(PHI_GRID, np.diag(s_mf**2))
weight_ratio = s_mf / np.sqrt(np.diag(VN))
results["data"] = dict(x=x_train.tolist(), y=y_train.tolist(), a_frozen=A_FROZEN.tolist(), b_frozen=B_FROZEN.tolist())
results["a1"] = dict(
    cond=float(np.linalg.cond(LAM)), rms_resid=float(np.sqrt(np.mean((y_train - PHI @ mN) ** 2))), weight_sd_ratio_min=float(weight_ratio.min()), weight_sd_ratio_max=float(weight_ratio.max()),
    sd_gap_exact=float(sd_exact[IN_GAP].mean()), sd_data_exact=float(sd_exact[AT_DATA].mean()),
    sd_gap_mf=float(sd_mf[IN_GAP].mean()), sd_data_mf=float(sd_mf[AT_DATA].mean()))
a1 = results["a1"]
print(f"condition number of the posterior precision: {a1['cond']:.0f}; rms residual of the exact posterior mean {a1['rms_resid']:.3f} (noise {SIGMA})")
print(f"mean-field sd / exact sd of the weights: between {a1['weight_sd_ratio_min']:.3f} and {a1['weight_sd_ratio_max']:.3f}")
print(f"sd of f   at the data: exact {a1['sd_data_exact']:.4f}, mean-field {a1['sd_data_mf']:.4f}")
print(f"          in the gap:  exact {a1['sd_gap_exact']:.4f}, mean-field {a1['sd_gap_mf']:.4f}")

# %% [markdown]
# **Stop and explain.** Every weight's standard deviation is too small under the factorised approximation, by factors of 8 to 29. Is the uncertainty of the function therefore too small everywhere? Explain what you see at the data and in the gap.

# %% [markdown] solution
# **Answer.** No. The weights are strongly correlated under the exact posterior: the data fix a few combinations of them tightly (the values of the function where the data are) and leave other combinations almost at their prior width. The factorised Gaussian matches the conditional width of each weight, $1/\sqrt{\Lambda_{ii}}$, which is small whenever a weight takes part in any well-determined combination. Dropping the correlations then has two opposite effects in function space. At the data, the exact posterior relies on cancellation between weights to keep $f$ tight; without the correlations the errors add, and the function is *more* uncertain than it should be (0.047 against 0.028), although each weight is *less* uncertain. In the gap, the exact uncertainty comes from the poorly determined combinations, whose width the factorised approximation has thrown away, and the function is too certain (0.043 against 0.219). The factorised band has almost the same width everywhere. A statement about weight-space variance does not translate into a statement about predictions. This is the calibration line of Week 1.9 again (offset and gain), with nine weights in place of two.

# %% [markdown]
# ## A2. Bayes by Backprop from scratch
#
# Variational family $q(\mathbf w) = \mathcal N\big(\boldsymbol\mu, \mathrm{diag}(\mathbf s^2)\big)$ with $\mathbf s = \log(1 + e^{\boldsymbol\rho})$. The objective to **minimise** is the negative ELBO
#
# $$\mathcal F(\boldsymbol\mu, \boldsymbol\rho) = \mathbb E_q\Big[\frac{\lVert\mathbf y - \Phi\mathbf w\rVert^2}{2\sigma^2}\Big] + \mathrm{KL}\big(q\,\|\,\mathcal N(0, V_0)\big) .$$
#
# With $\mathbf w = \boldsymbol\mu + \mathbf s\odot\boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, I)$, and $\mathbf g(\mathbf w) = \Phi^\top(\Phi\mathbf w - \mathbf y)/\sigma^2$ the gradient of the first term with respect to $\mathbf w$, the notes derive the single-sample estimates
#
# $$\hat\nabla_{\mu} = \mathbf g + \boldsymbol\mu/\mathbf s_0^2, \qquad \hat\nabla_{s} = \mathbf g\odot\boldsymbol\varepsilon + \mathbf s/\mathbf s_0^2 - 1/\mathbf s, \qquad \hat\nabla_\rho = \hat\nabla_s\odot\frac{1}{1 + e^{-\rho}} .$$
#
# 1. Implement them. Check that their mean over many draws of $\boldsymbol\varepsilon$ equals the exact gradient, $\Lambda\boldsymbol\mu - \Phi^\top\mathbf y/\sigma^2$ and $\Lambda_{ii}s_i - 1/s_i$.
# 2. Implement the score-function estimate of the gradient of the data term with respect to $\boldsymbol\mu$, $\ell(\mathbf w)\,\boldsymbol\varepsilon/\mathbf s$ with $\ell = \lVert\mathbf y - \Phi\mathbf w\rVert^2/2\sigma^2$, and compare its variance with that of $\mathbf g$.
# 3. Run Adam on the single-sample gradients and compare with the closed-form optimum of A1.

# %%
S0 = np.sqrt(np.diag(V0))

def softplus(r):
    return np.logaddexp(0.0, r)

def bbb_grad(mu, rho, eps, Phi=PHI, y=y_train):
    """Reparametrised estimates of the gradient of the negative ELBO; eps has shape (..., D).

    Returns (d/dmu, d/drho), each of the shape of eps."""
    # >>> SOLUTION
    s = softplus(rho)
    w = mu + s * eps
    g = (w @ Phi.T - y) @ Phi / SIGMA**2
    d_mu = g + mu / S0**2
    d_s = g * eps + s / S0**2 - 1 / s
    return d_mu, d_s / (1 + np.exp(-rho))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def score_grad_mu(mu, rho, eps, Phi=PHI, y=y_train):
    """Score-function estimate of the gradient of E_q[data term] with respect to mu."""
    # >>> SOLUTION
    s = softplus(rho)
    w = mu + s * eps
    loss = np.sum((w @ Phi.T - y) ** 2, axis=-1) / (2 * SIGMA**2)
    return loss[..., None] * eps / s
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

D = M + 1
mu_chk, rho_chk = 0.3 * np.ones(D), np.log(np.expm1(0.05)) * np.ones(D)       # a fixed point of evaluation: s = 0.05
eps_chk = rng.standard_normal((40_000, D))
g_mu, g_rho = bbb_grad(mu_chk, rho_chk, eps_chk)
exact_mu = LAM @ mu_chk - PHI.T @ y_train / SIGMA**2
exact_s = np.diag(LAM) * 0.05 - 1 / 0.05
z_mu = (g_mu.mean(0) - exact_mu) / (g_mu.std(0) / np.sqrt(len(eps_chk)))
z_s = (g_rho.mean(0) / (1 - np.exp(-0.05)) - exact_s) / (g_rho.std(0) / (1 - np.exp(-0.05)) / np.sqrt(len(eps_chk)))
data_term_reparam = g_mu - mu_chk / S0**2
var_ratio = float(score_grad_mu(mu_chk, rho_chk, eps_chk).var(0).sum() / data_term_reparam.var(0).sum())
print(f"largest |z| of the mean gradient against the exact one: mu {np.abs(z_mu).max():.2f}, s {np.abs(z_s).max():.2f}")
print(f"variance of the score-function estimate / variance of the reparametrised estimate: {var_ratio:.0f}")

def adam(grad, params, steps, lr):
    """Minimal Adam with a learning rate that decays to 1 % over the run."""
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for k in range(1, steps + 1):
        g = grad(*params)
        step = lr * 0.01 ** (k / steps)
        for i in range(len(params)):
            m[i] = 0.9 * m[i] + 0.1 * g[i]
            v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
            params[i] = params[i] - step * (m[i] / (1 - 0.9**k)) / (np.sqrt(v[i] / (1 - 0.999**k)) + 1e-8)
    return params

mu_bbb, rho_bbb = adam(lambda mu, rho: bbb_grad(mu, rho, rng.standard_normal(D)),
                       [np.zeros(D), np.log(np.expm1(0.05)) * np.ones(D)], steps=30_000, lr=0.05)
s_bbb = softplus(rho_bbb)
sd_bbb_lin = function_sd(PHI_GRID, np.diag(s_bbb**2))
results["a2"] = dict(
    z_mu_max=float(np.abs(z_mu).max()), z_s_max=float(np.abs(z_s).max()), var_ratio=var_ratio,
    mean_err=float(np.abs(PHI_GRID @ (mu_bbb - mN)).max()),
    s_ratio_min=float((s_bbb / s_mf).min()), s_ratio_max=float((s_bbb / s_mf).max()),
    sd_gap=float(sd_bbb_lin[IN_GAP].mean()), sd_data=float(sd_bbb_lin[AT_DATA].mean()))
a2 = results["a2"]
print(f"after Adam: largest difference of the mean function from the exact posterior mean {a2['mean_err']:.4f}")
print(f"            fitted s / closed-form mean-field s between {a2['s_ratio_min']:.3f} and {a2['s_ratio_max']:.3f}")
print(f"            sd of f at the data {a2['sd_data']:.4f}, in the gap {a2['sd_gap']:.4f}")

# %% [markdown]
# **Stop and explain.** Both estimators are unbiased. Why is the variance of the score-function estimate larger by orders of magnitude? And what did the optimisation find, compared with the closed form of A1?

# %% [markdown] solution
# **Answer.** The score-function estimate multiplies the *value* of the loss by $\boldsymbol\varepsilon/\mathbf s$. The loss is of the order of thousands at this point, and most of it is the same whatever the direction in which $\mathbf w$ was perturbed, so the product is a large number times noise of mean zero: the signal is the small correlation between the loss and $\boldsymbol\varepsilon$. The reparametrised estimate differentiates the loss and so uses the direction in which it changes; for a quadratic loss its noise is the curvature matrix times the perturbation, which vanishes as $\mathbf s \to 0$, whereas the score-function noise grows as $1/s$. The price is that the loss must be differentiable in $\mathbf w$ and the sampling must be expressible as a smooth transformation of parameter-free noise.
#
# The optimisation reproduces the closed form: the mean function agrees with the exact posterior mean to about a thousandth and the standard deviations with $1/\sqrt{\Lambda_{ii}}$ to a few per cent (the residual is the noise of single-sample gradients). Bayes by Backprop is therefore not "approximately the posterior"; it is, to good accuracy, the best factorised Gaussian, with the function-space errors of A1: too wide at the data, too narrow in the gap.

# %% [markdown]
# ## A3. Langevin dynamics on the sanity case
#
# Stochastic-gradient Langevin dynamics with step $\epsilon$ and potential $U(\mathbf w) = -\log p(\mathbf y \mid \mathbf w) - \log p(\mathbf w)$:
#
# $$\mathbf w_{k+1} = \mathbf w_k - \tfrac{\epsilon}{2}\nabla U(\mathbf w_k) + \sqrt{\epsilon}\,\boldsymbol\xi_k, \qquad \boldsymbol\xi_k \sim \mathcal N(0, I) .$$
#
# Here the gradient is exact (full batch), $\nabla U = \Lambda(\mathbf w - \mathbf m_N)$, so every error is due to the discretisation and to the finite run. The notes derive, for an eigen-direction of $\Lambda$ with eigenvalue $\lambda$, a chain started at the posterior mean:
#
# $$\mathbb V_k = \frac{1}{\lambda\,(1 - \epsilon\lambda/4)}\Big(1 - (1 - \epsilon\lambda/2)^{2k}\Big) .$$
#
# 1. Implement the update for many chains at once, and the formula.
# 2. Run 2000 chains for 2000 steps from $\mathbf m_N$ with $\epsilon\lambda_\text{max} = 2$. Compare the variance along each eigen-direction with the formula, and look at the result in function space.

# %%
def langevin(w0, eps, steps, Lam=LAM, m=mN):
    """Run unadjusted Langevin dynamics from the rows of w0 (chains, D); return the final states."""
    # >>> SOLUTION
    w = w0.copy()
    for _ in range(steps):
        w = w - 0.5 * eps * (w - m) @ Lam + np.sqrt(eps) * rng.standard_normal(w.shape)
    return w
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def langevin_variance(lam, eps, k):
    """Variance along an eigen-direction with eigenvalue lam after k steps from the mean."""
    # >>> SOLUTION
    return (1 - (1 - eps * lam / 2) ** (2 * k)) / (lam * (1 - eps * lam / 4))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

lam, U_eig = np.linalg.eigh(LAM)
EPS_LIN, K_LIN = 2.0 / lam.max(), 2000
w_end = langevin(np.tile(mN, (2000, 1)), EPS_LIN, K_LIN)
var_emp = ((w_end - mN) @ U_eig).var(0)
var_pred = langevin_variance(lam, EPS_LIN, K_LIN)
sd_lang = function_sd(PHI_GRID, np.cov(w_end.T))
sd_lang_pred = function_sd(PHI_GRID, (U_eig * var_pred) @ U_eig.T)
results["a3"] = dict(
    eps_lam_max=float(EPS_LIN * lam.max()), var_ratio_to_formula=(var_emp / var_pred).tolist(), var_ratio_to_exact=(var_emp * lam).tolist(),
    variance_time_softest=float(1 / (EPS_LIN * lam.min())),
    sd_gap=float(sd_lang[IN_GAP].mean()), sd_data=float(sd_lang[AT_DATA].mean()),
    sd_gap_pred=float(sd_lang_pred[IN_GAP].mean()), sd_data_pred=float(sd_lang_pred[AT_DATA].mean()))
a3 = results["a3"]
print(f"{'eigenvalue':>12s} {'variance / exact':>17s} {'variance / formula':>19s}")
for l_, r_e, r_f in zip(lam, a3["var_ratio_to_exact"], a3["var_ratio_to_formula"]):
    print(f"{l_:12.1f} {r_e:17.3f} {r_f:19.3f}")
print(f"time constant of the variance along the softest direction, 1/(eps lambda): {a3['variance_time_softest']:.0f} steps (the run had {K_LIN})")
print(f"sd of f at the data: Langevin {a3['sd_data']:.4f}, formula {a3['sd_data_pred']:.4f}, exact {a1['sd_data_exact']:.4f}")
print(f"        in the gap:  Langevin {a3['sd_gap']:.4f}, formula {a3['sd_gap_pred']:.4f}, exact {a1['sd_gap_exact']:.4f}")

# %% [markdown]
# **Stop and explain.** The stiffest direction has twice the right variance; the softest has about half of it. Name the two errors, say which of them a smaller step would cure and which it would make worse, and relate the number of steps needed to the condition number of $\Lambda$.

# %% [markdown] solution
# **Answer.** The first is **discretisation bias**: without a Metropolis correction the chain samples the stationary distribution of the discretised dynamics, whose variance along an eigen-direction is the exact one divided by $1 - \epsilon\lambda/4$. With $\epsilon\lambda_\text{max} = 2$ that is a factor of two in the stiffest direction, and it disappears in proportion to the step. The second is **lack of mixing**: the variance along a direction grows towards its stationary value with a time constant of $1/(\epsilon\lambda)$ steps (the state itself forgets its start over $2/(\epsilon\lambda)$ steps), so a soft direction started at the mode stays near the mode. Here the softest direction needs 2512 steps and had 2000: $1 - e^{-2000/2512} = 0.55$ of its variance. A smaller step cures the first and worsens the second. Since the step is bounded by the stiffest direction, $\epsilon \lesssim 1/\lambda_\text{max}$, and the softest needs about $1/(\epsilon\lambda_\text{min})$ steps, the cost of one independent sample is of the order of the condition number, here 5000 steps. In function space the two errors again have opposite signs: the stiff directions are the function at the data (0.035 against 0.028: too wide), the soft ones the function in the gap (0.210 against 0.219: too narrow after a short run, and by more the shorter the run). Stochastic gradients add a third error, extra noise with a variance proportional to $\epsilon^2$ per step, which widens everything a little more (notes, section 5, and problem P4).

# %% [markdown]
# ## A4. MC dropout on the sanity case
#
# Each feature is multiplied by an independent mask $z_j \sim \text{Bernoulli}(1 - p)$ (the constant feature is never dropped), in training and in prediction. The penalty is the one of Gal & Ghahramani's construction, $(1 - p)\,w_j^2/2s_{0,j}^2$ for a dropped feature and $w^2/2s_0^2$ for the constant. For a linear model the expected dropout loss is quadratic (notes, section 6, claim (i)), so the optimum is available in closed form: with keep vector $\mathbf k = (1 - p, \dots, 1 - p, 1)$,
#
# $$\mathbf w_\text{drop} = A^{-1}K\Phi^\top\mathbf y/\sigma^2, \qquad A = \frac{K\Phi^\top\Phi K + p(1 - p)\,\mathrm{diag}^\prime(\Phi^\top\Phi)}{\sigma^2} + K V_0^{-1},$$
#
# where $K = \mathrm{diag}(\mathbf k)$ and $\mathrm{diag}^\prime$ keeps the diagonal entries of the dropped features only. The MC-dropout distribution of $f(x)$ has mean $\boldsymbol\phi^\top K\mathbf w_\text{drop}$ and variance $p(1 - p)\sum_{j \le M} w_j^2\phi_j(x)^2$.
#
# 1. Implement the optimum and the standard deviation.
# 2. Compare with the exact posterior for $p = 0.1$ and $p = 0.5$.
# 3. Repeat everything with **ten times the data** (same design, same truth).

# %%
def dropout_optimum(Phi, y, p):
    """Minimiser of the expected dropout loss with the prior penalty, for the frozen-feature model."""
    # >>> SOLUTION
    keep = np.concatenate([np.full(M, 1 - p), [1.0]])
    drop_var = np.concatenate([np.full(M, p * (1 - p)), [0.0]])
    G = Phi.T @ Phi
    A = (keep[:, None] * G * keep[None, :] + np.diag(drop_var * np.diag(G))) / SIGMA**2 + np.diag(keep / np.diag(V0))
    return np.linalg.solve(A, keep * (Phi.T @ y) / SIGMA**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dropout_sd(Phi_new, w, p):
    """Standard deviation of f under random masks at the rows of Phi_new."""
    # >>> SOLUTION
    return np.sqrt(p * (1 - p) * (Phi_new[:, :M] ** 2) @ (w[:M] ** 2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

x_big = draw_inputs(10 * N)
y_big = truth(x_big) + SIGMA * rng.standard_normal(10 * N)
PHI_BIG = features(x_big)
_, VN_big, _ = blr_posterior(PHI_BIG, y_big)
sd_exact_big = function_sd(PHI_GRID, VN_big)
results["a4"] = dict(exact_shrink_data=float(sd_exact[AT_DATA].mean() / sd_exact_big[AT_DATA].mean()))
print(f"{'':>10s} {'sd at data':>11s} {'sd in gap':>10s} {'ratio':>6s} {'sd at data, 10N':>16s} {'shrink factor':>14s}")
print(f"{'exact':>10s} {a1['sd_data_exact']:11.4f} {a1['sd_gap_exact']:10.4f} {a1['sd_gap_exact'] / a1['sd_data_exact']:6.1f}"
      f" {sd_exact_big[AT_DATA].mean():16.4f} {results['a4']['exact_shrink_data']:14.2f}")
for p in (0.1, 0.5):
    w_d, w_d_big = dropout_optimum(PHI, y_train, p), dropout_optimum(PHI_BIG, y_big, p)
    sd_d, sd_d_big = dropout_sd(PHI_GRID, w_d, p), dropout_sd(PHI_GRID, w_d_big, p)
    masks = np.column_stack([rng.random((20_000, M)) > p, np.ones(20_000)])
    sd_mc = ((masks * w_d) @ PHI_GRID.T).std(0)
    results["a4"][str(p)] = dict(
        sd_data=float(sd_d[AT_DATA].mean()), sd_gap=float(sd_d[IN_GAP].mean()), ratio=float(sd_d[IN_GAP].mean() / sd_d[AT_DATA].mean()),
        sd_data_big=float(sd_d_big[AT_DATA].mean()), shrink_data=float(sd_d[AT_DATA].mean() / sd_d_big[AT_DATA].mean()),
        mc_check=float(np.abs(sd_mc / sd_d - 1).max()),
        rms_resid=float(np.sqrt(np.mean((y_train - PHI @ (np.concatenate([np.full(M, 1 - p), [1.0]]) * w_d)) ** 2))))
    r = results["a4"][str(p)]
    print(f"{'p = ' + str(p):>10s} {r['sd_data']:11.4f} {r['sd_gap']:10.4f} {r['ratio']:6.1f} {r['sd_data_big']:16.4f} {r['shrink_data']:14.2f}"
          f"   (masks sampled: within {100 * r['mc_check']:.1f} %; rms residual of the mean {r['rms_resid']:.3f})")

# %% [markdown]
# **Stop and explain.** Ten times the data shrink the exact posterior at the data by about $\sqrt{10}$. What happens to the MC-dropout spread, and why? What sets its size, and what sets its shape along $x$?

# %% [markdown] solution
# **Answer.** The spread does not shrink: the factor is 0.90 at $p = 0.1$ (it grows) and 1.00 at $p = 0.5$, against 2.89 for the exact posterior ($\sqrt{10} = 3.16$ where the prior no longer matters). The MC-dropout variance is $p(1 - p)\sum_j w_j^2\phi_j(x)^2$: a function of the fitted weights and of the dropout rate, and of nothing else. More data move the fitted weights towards their limit; they do not reduce a variance whose source is the mask. With a fixed $p$ the "posterior" does not concentrate, which a posterior must do (Bernstein–von Mises, Week 1.9). This is the objection of Osband (2016): the spread measures the sensitivity of the fitted function to dropping units, which is closer to a risk under a perturbation than to an uncertainty about the weights.
#
# The size is set by $p$, which the analyst chose, and by the weights, which $p$ also changes: the spread is larger at $p = 0.1$ than at $p = 0.5$ here, because the stronger penalty of $p = 0.5$ shrinks the weights. The shape along $x$ follows $\phi_j(x)^2$: where the hidden units are active, not where the data are. The ratio of gap to data is 1.1 at both rates, against 7.7 for the exact posterior. The reply of the method's authors is that $p$ should be tuned or learned (Concrete Dropout), in which case $p$ falls as the data grow; that repairs the size, not the shape.
#
# Note the cost to the fit. For a linear model the expected dropout loss is a ridge penalty weighted by $\sum_n\phi_j(x_n)^2$, here twenty to fifty times stronger than the prior at $p = 0.1$, and this model needs large cancelling weights to fit: the root-mean-square residual of the mean is 0.29 at $p = 0.1$ and 0.42 at $p = 0.5$, against 0.11 for the exact posterior mean. The network of A7 has free first-layer weights and suffers less.

# %% [markdown]
# ## A5. The reference: Hamiltonian Monte Carlo on the network
#
# Now unfreeze the first layer: 61 weights, no closed form. NUTS (Week 1.13) is asymptotically exact, and a network this small is within its reach.
#
# 1. Write the NumPyro model (sites `a`, `b`, `v`, `c`).
# 2. Two chains are run, each with 200 warm-up and 250 kept iterations: **short** chains. Compute split-$\hat R$ for every weight and for the value of the function at every grid point.
#
# For scale, the cell first draws 4000 weight vectors from the prior and prints the prior standard deviation of $f$.

# %%
def bnn_model(x, y=None):
    # >>> SOLUTION
    a = numpyro.sample("a", dist.Normal(0.0, S1).expand([H]).to_event(1))
    b = numpyro.sample("b", dist.Normal(0.0, S1).expand([H]).to_event(1))
    v = numpyro.sample("v", dist.Normal(0.0, S2 / np.sqrt(H)).expand([H]).to_event(1))
    c = numpyro.sample("c", dist.Normal(0.0, SC))
    f = jnp.tanh(x[:, None] * a + b) @ v + c
    numpyro.sample("y", dist.Normal(f, SIGMA), obs=y)
    # === STUB
    #| raise NotImplementedError("TODO: priors on a, b, v, c and the Gaussian likelihood")
    # <<< END

def split_rhat(chains):
    """Split-R-hat (Week 1.13) for an array (chains, draws, ...) along the first two axes."""
    half = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    W = parts.var(axis=1, ddof=1).mean(axis=0)
    B_over_n = parts.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) / half * W + B_over_n) / W)

prior_fn = summary(f_eval(PRIOR_SD * rng.standard_normal((4000, P))))

N_CHAINS, N_WARM, N_KEEP = 2, 200, 250
mcmc = MCMC(NUTS(bnn_model, max_tree_depth=8), num_warmup=N_WARM, num_samples=N_KEEP, num_chains=N_CHAINS,
            chain_method="sequential", progress_bar=False)
mcmc.run(jax.random.PRNGKey(0), jnp.array(x_train), jnp.array(y_train), extra_fields=("diverging",))
post = {k: np.asarray(val) for k, val in mcmc.get_samples(group_by_chain=True).items()}
theta_hmc = np.concatenate([post["a"], post["b"], post["v"], post["c"][..., None]], axis=-1)      # (chains, draws, P)
f_hmc_chains = f_eval(theta_hmc)                                                                   # (chains, draws, n_eval)
f_hmc = f_hmc_chains.reshape(-1, len(X_EVAL))
hmc = summary(f_hmc)
rhat_w = split_rhat(theta_hmc)
rhat_f = split_rhat(f_hmc_chains[:, :, :len(GRID)])
chain_sd_gap = [summary(f_hmc_chains[c])["sd_gap"] for c in range(N_CHAINS)]
results["a5"] = dict(
    prior_sd_gap=prior_fn["sd_gap"], prior_sd_data=prior_fn["sd_data"],
    divergences=int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
    rhat_w_max=float(rhat_w.max()), rhat_w_median=float(np.median(rhat_w)), rhat_f_max=float(rhat_f.max()), rhat_f_median=float(np.median(rhat_f)),
    sd_gap=hmc["sd_gap"], sd_data=hmc["sd_data"], ratio=hmc["ratio"], chain_sd_gap=chain_sd_gap,
    rms_resid=float(np.sqrt(np.mean((y_train - net_np(theta_hmc.reshape(-1, P), x_train).mean(0)) ** 2))))
a5 = results["a5"]
print(f"prior sd of f: at the data {a5['prior_sd_data']:.2f}, in the gap {a5['prior_sd_gap']:.2f}")
print(f"divergent transitions: {a5['divergences']}")
print(f"split R-hat of the weights:          median {a5['rhat_w_median']:.3f}, largest {a5['rhat_w_max']:.3f}")
print(f"split R-hat of f on the grid:        median {a5['rhat_f_median']:.3f}, largest {a5['rhat_f_max']:.3f}")
print(f"sd of f at the data {a5['sd_data']:.4f}, in the gap {a5['sd_gap']:.4f} (chain by chain: {np.round(chain_sd_gap, 3)}), ratio {a5['ratio']:.1f}")
print(f"rms residual of the posterior mean at the training points: {a5['rms_resid']:.3f} (noise {SIGMA})")

# %% [markdown]
# **Stop and explain.** Permuting the hidden units, or flipping the signs of $(a_j, b_j, v_j)$ of one unit, leaves the function unchanged, so every weight vector has $H!\,2^H \approx 2.6 \times 10^{24}$ equivalent copies. Two chains of 250 draws cannot have visited them. What, then, do these chains establish, and what do they not?

# %% [markdown] solution
# **Answer.** They do not establish a sample of the weight posterior. The split-$\hat R$ of some weights is well above the 1.01 of Week 1.13, which is the honest sign of that. (Most weights look better than the symmetry argument suggests: with this prior many hidden units are barely constrained by 40 points and their marginals stay close to the prior in every chain. That is no proof of mixing either.) The symmetric copies do not matter for prediction: each copy gives the same distribution of functions, so a chain that explores one copy thoroughly has the right predictive distribution. What matters is whether the chains have explored the **functionally different** regions in the right proportions. The evidence for that: the function values on the grid have $\hat R$ close to 1, and the two chains give the same band in the gap. That is necessary, not sufficient: $\hat R$ compares chains with one another, and two short chains can agree and both miss a region (Week 1.13). The defensible use of this run is as a reference whose resolution is the disagreement between its own chains: differences between methods much larger than that are real; smaller ones are not resolved. (In a separate run, four chains of 1500 draws after 1000 warm-up iterations gave 0.0385 at the data and 0.337 in the gap, with single chains between 0.32 and 0.35. Those numbers are not produced by this notebook and the checkpoints do not mark them; they say that the short reference is good to about 5 % in the gap.) Izmailov et al. (2021) report the same pattern at scale: their HMC chains mix better in function space than in weight space.

# %% [markdown]
# ## A6. Bayes by Backprop on the network
#
# The same objective as in A2, with the network in place of the linear model and automatic differentiation in place of the hand-written gradient. Implement the single-sample negative ELBO with the closed-form Kullback–Leibler term
#
# $$\mathrm{KL}\big(\mathcal N(\mu, s^2)\,\|\,\mathcal N(0, s_0^2)\big) = \log\frac{s_0}{s} + \frac{s^2 + \mu^2}{2s_0^2} - \frac12$$
#
# summed over the weights.
#
# The report splits the expected data term, $\mathbb E_q\big[\sum_n (y_n - f_n)^2\big]/2\sigma^2$, into the part of the mean function, $\sum_n (y_n - \mathbb E_q f_n)^2/2\sigma^2$, and the part of the spread, $\sum_n\mathbb V_q[f_n]/2\sigma^2$. A fit at the noise level has a first part of about $N/2 = 20$.

# %%
def neg_elbo(mu, rho, eps):
    """Single-sample negative ELBO for the network; eps is one standard normal vector of length P."""
    # >>> SOLUTION
    s = torch.nn.functional.softplus(rho)
    f = net_t(mu + s * eps, xt)
    data_term = ((yt - f) ** 2).sum() / (2 * SIGMA**2)
    kl = (torch.log(prior_sd_t / s) + (s**2 + mu**2) / (2 * prior_sd_t**2) - 0.5).sum()
    return data_term + kl
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_bbb(steps=8000, lr=0.02, seed=0):
    torch.manual_seed(seed)
    mu = (0.5 * prior_sd_t * torch.randn(P)).requires_grad_()
    rho = torch.full((P,), math.log(math.expm1(0.05))).requires_grad_()
    opt = torch.optim.Adam([mu, rho], lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, steps // 3, 0.3)
    for _ in range(steps):
        loss = neg_elbo(mu, rho, torch.randn(P))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return mu.detach(), torch.nn.functional.softplus(rho).detach()

def bbb_report(mu_q, s_q, seed):
    """Samples of f on X_EVAL under q, and the diagnostics of the fit."""
    torch.manual_seed(seed)
    theta = mu_q + s_q * torch.randn(2000, P)
    f_train = net_t(theta, xt).numpy()
    kl = float((torch.log(prior_sd_t / s_q) + (s_q**2 + mu_q**2) / (2 * prior_sd_t**2) - 0.5).sum())
    data_mean = float(np.sum((y_train - f_train.mean(0)) ** 2) / (2 * SIGMA**2))
    data_spread = float(np.sum(f_train.var(0)) / (2 * SIGMA**2))
    off = ((mu_q.abs() / s_q)[2 * H:3 * H] < 1.0).numpy()                     # units whose output weight is zero within its width
    first_layer = (s_q / prior_sd_t)[:2 * H].reshape(2, H).mean(0).numpy()      # sd / prior sd of (a_j, b_j), averaged per unit
    f_s = f_eval(theta)
    s_ = summary(f_s)
    return f_s, dict(sd_gap=s_["sd_gap"], sd_data=s_["sd_data"], ratio=s_["ratio"], kl=kl, data_mean=data_mean, data_spread=data_spread,
                     neg_elbo=data_mean + data_spread + kl, units_off=int(off.sum()),
                     first_layer_sd_off=float(first_layer[off].mean()), first_layer_sd_on=float(first_layer[~off].mean()),
                     output_sd_over_prior=float((s_q / prior_sd_t)[2 * H:3 * H].mean()),
                     rms_resid=float(np.sqrt(np.mean((y_train - f_train.mean(0)) ** 2))))

mu_q, s_q = fit_bbb()
f_bbb, results["a6"] = bbb_report(mu_q, s_q, seed=1)
bbb = summary(f_bbb)
a6 = results["a6"]
print(f"negative ELBO {a6['neg_elbo']:.1f} = data term of the mean {a6['data_mean']:.1f} + data term of the spread {a6['data_spread']:.1f} + KL {a6['kl']:.1f}")
print(f"rms residual of the mean at the training points: {a6['rms_resid']:.3f}")
print(f"hidden units whose output weight has |mu|/s < 1: {a6['units_off']} of {H}")
print(f"sd / prior sd of the first-layer weights: {a6['first_layer_sd_off']:.2f} for those units, {a6['first_layer_sd_on']:.2f} for the others;"
      f" of the output weights {a6['output_sd_over_prior']:.2f}")
print(f"sd of f at the data {a6['sd_data']:.4f}, in the gap {a6['sd_gap']:.4f}, ratio {a6['ratio']:.1f}   (HMC: {a5['sd_data']:.4f}, {a5['sd_gap']:.4f}, {a5['ratio']:.1f})")

# %% [markdown]
# ## A7. MC dropout on the network
#
# A mask on the hidden units, $p \in \{0.1, 0.5\}$, in training and in prediction. The loss is the data term plus the $L_2$ penalty that corresponds to the prior in the construction of Gal & Ghahramani: $\theta_i^2/2s_{0,i}^2$ for the weights before the mask and $(1 - p)\,v_j^2/2s_{0}^2$ for those after it. Implement the loss for one draw of masks (one mask per training point). In prediction one mask is drawn per forward pass and applied at every $x$: one pass is one function.

# %%
def dropout_forward(theta, x, mask):
    """Network output with the hidden units multiplied by mask (n, H) or (1, H)."""
    return (torch.tanh(x[:, None] * theta[:H] + theta[H:2 * H]) * mask) @ theta[2 * H:3 * H] + theta[3 * H]

def dropout_loss(theta, mask, p):
    # >>> SOLUTION
    data_term = ((yt - dropout_forward(theta, xt, mask)) ** 2).sum() / (2 * SIGMA**2)
    scale = torch.cat([torch.ones(2 * H), torch.full((H,), 1 - p), torch.ones(1)])
    return data_term + (scale * theta**2 / (2 * prior_sd_t**2)).sum()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_dropout(p, steps=4000, lr=0.01, seed=0, passes=1000):
    torch.manual_seed(seed)
    theta = (0.5 * prior_sd_t * torch.randn(P)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, steps // 3, 0.3)
    for _ in range(steps):
        loss = dropout_loss(theta, (torch.rand(N, H) > p).double(), p)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return torch.stack([dropout_forward(theta, x_eval_t, (torch.rand(1, H) > p).double()) for _ in range(passes)]).numpy()

f_mcd = {p: fit_dropout(p) for p in (0.1, 0.5)}
results["a7"] = {}
for p, f_s in f_mcd.items():
    s_ = summary(f_s)
    results["a7"][str(p)] = dict(sd_gap=s_["sd_gap"], sd_data=s_["sd_data"], ratio=s_["ratio"],
                                 rms_resid=float(np.sqrt(np.mean((y_train - np.interp(x_train, GRID, s_["mean"])) ** 2))))
    print(f"p = {p}: sd of f at the data {s_['sd_data']:.4f}, in the gap {s_['sd_gap']:.4f}, ratio {s_['ratio']:.2f};"
          f" rms residual of the mean at the training points {results['a7'][str(p)]['rms_resid']:.3f}")

# %% [markdown]
# ## A8. Stochastic-gradient Langevin dynamics on the network
#
# The update of A3 with a minibatch estimate of the gradient, $\nabla\hat U = \tfrac{N}{B}\sum_{n \in \text{batch}}\nabla\big(-\log p(y_n \mid \theta)\big) - \nabla\log p(\theta)$, and a temperature $T$ that multiplies the injected noise variance ($T = 1$ targets the posterior; Part R uses other values).
#
# Four chains are advanced together (one row of `theta` per chain, each with its own minibatches). All start at the same posterior mode found by Adam, run 40 000 steps with $\epsilon = 3 \times 10^{-5}$ and batches of 10, and keep every 20th state after 5000 steps. Implement one update for all chains.
#
# The report compares the **first 20 000 steps** with the **whole run**, chain by chain and pooled, and gives $\hat R$ of the function values between the four chains.

# %%
def potential(theta, idx):
    """Minibatch estimate of U = -log likelihood - log prior (up to constants), one value per chain: theta (C, P), idx (C, B)."""
    a, b, v, c = theta[:, :H], theta[:, H:2 * H], theta[:, 2 * H:3 * H], theta[:, 3 * H]
    f = (torch.tanh(xt[idx][..., None] * a[:, None, :] + b[:, None, :]) * v[:, None, :]).sum(-1) + c[:, None]
    return (N / idx.shape[1]) * ((yt[idx] - f) ** 2).sum(-1) / (2 * SIGMA**2) + (theta**2 / (2 * prior_sd_t**2)).sum(-1)

def sgld_step(theta, eps, T, batch):
    """One SGLD update of every chain: theta (C, P) with requires_grad, T a tensor (C, 1) of temperatures. Returns the new (C, P), detached."""
    # >>> SOLUTION
    idx = torch.randint(0, N, (theta.shape[0], batch))
    grad, = torch.autograd.grad(potential(theta, idx).sum(), theta)
    return (theta - 0.5 * eps * grad + torch.sqrt(eps * T) * torch.randn_like(theta)).detach()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def find_mode(steps=1500, seed=0):
    torch.manual_seed(seed)
    theta = (0.5 * prior_sd_t * torch.randn(1, P)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.02)
    for _ in range(steps):
        loss = potential(theta, torch.arange(N)[None]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return theta.detach()[0]

def run_sgld(theta0, temperatures, eps=3e-5, steps=40_000, burn=5000, thin=20, batch=10, seed=0):
    """SGLD chains from theta0, one per entry of temperatures. Returns f on X_EVAL, shape (chains, kept, n_eval), and the step of each kept state."""
    torch.manual_seed(seed)
    T = torch.tensor(temperatures)[:, None]
    theta, kept, at = theta0.repeat(len(temperatures), 1), [], []
    for k in range(steps):
        theta = sgld_step(theta.requires_grad_(), eps, T, batch)
        if k >= burn and (k - burn) % thin == 0:
            kept.append(theta)
            at.append(k)
    return f_eval(torch.stack(kept, dim=1)), np.array(at)

theta_map = find_mode()
f_sgld_chains, step_at = run_sgld(theta_map, [1.0] * 4)
SHORT = step_at < 20_000
f_sgld = f_sgld_chains.reshape(-1, len(X_EVAL))
f_sgld_short = f_sgld_chains[:, SHORT].reshape(-1, len(X_EVAL))
sgld, sgld_short = summary(f_sgld), summary(f_sgld_short)
rhat_sgld = split_rhat(f_sgld_chains[:, :, :len(GRID)])
results["a8"] = dict(
    sd_gap=sgld["sd_gap"], sd_data=sgld["sd_data"], ratio=sgld["ratio"], n_kept=int(f_sgld.shape[0]),
    sd_gap_short=sgld_short["sd_gap"], sd_data_short=sgld_short["sd_data"],
    chain_sd_gap=[summary(f_c)["sd_gap"] for f_c in f_sgld_chains], chain_sd_gap_short=[summary(f_c[SHORT])["sd_gap"] for f_c in f_sgld_chains],
    rhat_f_max=float(rhat_sgld.max()), rhat_f_gap=float(rhat_sgld[IN_GAP].mean()), rhat_f_data=float(rhat_sgld[AT_DATA].mean()),
    map_rms_resid=float(np.sqrt(np.mean((y_train - net_np(theta_map.numpy(), x_train)[0]) ** 2))))
a8 = results["a8"]
print(f"mode: rms residual {a8['map_rms_resid']:.3f}")
print(f"{'':>22s} {'sd at data':>11s} {'sd in gap':>10s}   chain by chain, in the gap")
print(f"{'first 20 000 steps':>22s} {a8['sd_data_short']:11.4f} {a8['sd_gap_short']:10.4f}   {np.round(a8['chain_sd_gap_short'], 3)}")
print(f"{'all 40 000 steps':>22s} {a8['sd_data']:11.4f} {a8['sd_gap']:10.4f}   {np.round(a8['chain_sd_gap'], 3)}")
print(f"{'HMC':>22s} {a5['sd_data']:11.4f} {a5['sd_gap']:10.4f}")
print(f"split R-hat of f between the four chains: at the data {a8['rhat_f_data']:.2f}, in the gap {a8['rhat_f_gap']:.2f}, largest {a8['rhat_f_max']:.2f}")

# %% [markdown]
# **Stop and explain.** Compare the two rows with the reference, and the chains with one another. Which of the two errors of A3 does each column show? What would you report as the uncertainty in the gap from a single chain of 20 000 steps, and how would you know it was wrong without the HMC run?

# %% [markdown] solution
# **Answer.** At the data the spread is 12 to 14 % above the reference for both run lengths, and $\hat R$ is 1.01: the stiff directions have mixed, and what is left is the bias of the fixed step and of the minibatch noise (the factor $(1 + \epsilon c/4)/(1 - \epsilon\lambda/4)$ of the notes). In the gap the pooled spread is about two thirds of the reference, single chains give between 0.35 and 0.70 of it and differ from one another by a factor of two after 20 000 steps: the soft directions have not mixed. All chains started at the same mode, so the function in the gap begins with zero spread and diffuses away slowly, as the softest eigen-direction of A3 did. The pooled value is larger than most single-chain values because the chains have drifted to different places; that between-chain part of the variance is what $\hat R = 1.3$ measures. Doubling the run changes little (the mean of the single-chain values goes from 0.18 to 0.19): the relaxation time is much longer than either run.
#
# From a single chain of 20 000 steps you would have reported anything between 0.12 and 0.25, against 0.35. Without the reference the warning signs are the ones printed here: the chains disagree, and $\hat R$ of the function values is far above 1.01 in the gap while it is acceptable at the data. A chain that has not converged cannot be repaired by reading it more carefully; it needs a longer run, a better-conditioned sampler (preconditioning, momentum), or several starting points. Note the asymmetry of the evidence: a bad $\hat R$ proves non-convergence, a good one would not prove convergence. (In a separate run a single chain of 240 000 steps reached 0.26 in the gap; that number is not produced by this notebook and the checkpoints do not mark it.)

# %% [markdown]
# ## A9. All methods in function space, and against held-out data
#
# Two kinds of comparison.
#
# - **Against the reference.** For each grid point, approximate the predictive distribution of a new observation by a normal distribution with the method's mean and variance (variance of $f$ plus $\sigma^2$) and compute $\mathrm{KL}(\text{reference}\,\|\,\text{method})$: by Week 1.11, the expected excess of the logarithmic score, in nats per observation, if the reference were the truth. Average over the grid. The same number between the two chains of the reference is the resolution of the comparison.
# - **Against 200 held-out observations** (one realisation of a teaching function): the logarithmic score of the predictive mixture, $-\log\tfrac1S\sum_s\mathcal N\big(y \mid f_s(x), \sigma^2\big)$, the CRPS, and the coverage of the central 95 % interval with its Clopper–Pearson interval (`uqcourse.evaluation`, Week 2.8), separately for test points in the gap ($|x| < 0.7$) and outside it. The last column is the paired difference of the logarithmic score from the reference in the gap, with a standard error that reflects the test noise only.
# - **On average over truths**, which one realisation cannot give. For the sanity case of A1 it has a closed form: if the truth is drawn from the prior, the expected excess logarithmic score of a forecast with the right mean and variance $v_\text{pred}$ in place of $v_\text{true}$ is $\mathrm{KL}\big(\mathcal N(0, v_\text{true})\,\|\,\mathcal N(0, v_\text{pred})\big)$.
#
# Implement the Kullback–Leibler divergence between two normal distributions.

# %%
def kl_normal(m_p, v_p, m_q, v_q):
    """KL( N(m_p, v_p) || N(m_q, v_q) ) for arrays of means and variances."""
    # >>> SOLUTION
    return 0.5 * np.log(v_q / v_p) + (v_p + (m_p - m_q) ** 2) / (2 * v_q) - 0.5
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_to_reference(f_samples, ref=None):
    ref = f_hmc if ref is None else ref
    g = len(GRID)
    return float(kl_normal(ref[:, :g].mean(0), ref[:, :g].var(0) + SIGMA**2,
                           f_samples[:, :g].mean(0), f_samples[:, :g].var(0) + SIGMA**2).mean())

TEST_GAP = np.abs(x_test) < 0.7

def point_scores(f_samples):
    """Logarithmic score of the predictive mixture at each of the 200 test points."""
    log_dens = -0.5 * np.log(2 * np.pi * SIGMA**2) - (y_test - f_samples[:, len(GRID):]) ** 2 / (2 * SIGMA**2)
    top = log_dens.max(0)
    return -(top + np.log(np.mean(np.exp(log_dens - top), axis=0)))

def paired_difference(score, ref_score, mask):
    """Mean of score - ref_score over the test points in mask, and its standard error (test noise only)."""
    d = (score - ref_score)[mask]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

def held_out(f_samples):
    f_t = f_samples[:, len(GRID):]
    score = point_scores(f_samples)
    y_rep = f_t + SIGMA * np.random.default_rng(0).standard_normal(f_t.shape)
    lo, hi = np.percentile(y_rep, [2.5, 97.5], axis=0)
    crps = evaluation.crps_ensemble(y_rep.T, y_test)
    cov_gap = evaluation.coverage(lo[TEST_GAP], hi[TEST_GAP], y_test[TEST_GAP])
    cov_data = evaluation.coverage(lo[~TEST_GAP], hi[~TEST_GAP], y_test[~TEST_GAP])
    return dict(log_score=float(score.mean()), log_score_gap=float(score[TEST_GAP].mean()), log_score_data=float(score[~TEST_GAP].mean()),
                crps_gap=float(crps[TEST_GAP].mean()), crps_data=float(crps[~TEST_GAP].mean()),
                rmse_gap=float(np.sqrt(np.mean((y_test - f_t.mean(0))[TEST_GAP] ** 2))),
                coverage_gap=cov_gap["coverage"], coverage_gap_ci=[float(c) for c in cov_gap["ci"]],
                coverage_data=cov_data["coverage"], coverage_data_ci=[float(c) for c in cov_data["ci"]])

methods = {"HMC": f_hmc, "BBB": f_bbb, "dropout 0.1": f_mcd[0.1], "dropout 0.5": f_mcd[0.5], "SGLD": f_sgld}
ref_score = point_scores(f_hmc)
results["a9"] = {"kl_between_chains": kl_to_reference(f_hmc_chains[1], ref=f_hmc_chains[0]), "n_test_gap": int(TEST_GAP.sum())}
print(f"{'':>12s} {'rmse mean':>10s} {'sd data':>8s} {'sd gap':>7s} {'ratio':>6s} {'KL':>7s} | {'log score':>9s} {'gap':>7s} {'data':>7s} {'CRPS gap':>9s} {'rmse gap':>9s} {'cov gap':>8s} {'cov data':>9s} | {'gap, minus HMC':>16s}")
for name, f_s in methods.items():
    s_ = summary(f_s)
    d_gap, d_gap_se = paired_difference(point_scores(f_s), ref_score, TEST_GAP)
    row = dict(rmse_mean=float(np.sqrt(np.mean((s_["mean"] - hmc["mean"]) ** 2))), sd_data=s_["sd_data"], sd_gap=s_["sd_gap"], ratio=s_["ratio"],
               kl=kl_to_reference(f_s), diff_gap=d_gap, diff_gap_se=d_gap_se, **held_out(f_s))
    results["a9"][name] = row
    print(f"{name:>12s} {row['rmse_mean']:10.3f} {row['sd_data']:8.3f} {row['sd_gap']:7.3f} {row['ratio']:6.1f} {row['kl']:7.3f} |"
          f" {row['log_score']:9.3f} {row['log_score_gap']:7.3f} {row['log_score_data']:7.3f} {row['crps_gap']:9.3f} {row['rmse_gap']:9.3f} {row['coverage_gap']:8.2f} {row['coverage_data']:9.2f} |"
          f" {d_gap:+8.3f} +- {d_gap_se:.3f}")
print(f"KL between the two chains of the reference: {results['a9']['kl_between_chains']:.4f}")
print(f"test points in the gap: {results['a9']['n_test_gap']}; Clopper-Pearson interval of the HMC coverage there: {np.round(results['a9']['HMC']['coverage_gap_ci'], 2)}")

# The same question on average instead of on one truth, where it has a closed form: the sanity case of A1 with the truth drawn from its prior.
# Exact posterior and mean-field share the mean, so the expected excess score of the mean-field band is a KL divergence between two centred normals.
results["a9"]["sanity_avg_excess_gap"] = float(kl_normal(0.0, SIGMA**2 + sd_exact**2, 0.0, SIGMA**2 + sd_mf**2)[IN_GAP].mean())
results["a9"]["sanity_avg_excess_data"] = float(kl_normal(0.0, SIGMA**2 + sd_exact**2, 0.0, SIGMA**2 + sd_mf**2)[AT_DATA].mean())
print(f"sanity case, truth drawn from the prior: expected excess log score of the mean-field band, per observation:"
      f" {results['a9']['sanity_avg_excess_gap']:.2f} nats in the gap, {results['a9']['sanity_avg_excess_data']:.3f} at the data")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.2), sharey=True)
for ax, (name, f_s) in zip(axes, [(k, methods[k]) for k in ("HMC", "BBB", "dropout 0.1", "SGLD")]):
    s_ = summary(f_s)
    band = 1.96 * np.sqrt(s_["sd"] ** 2 + SIGMA**2)
    ax.fill_between(GRID, s_["mean"] - band, s_["mean"] + band, alpha=0.3)
    ax.plot(GRID, s_["mean"])
    ax.plot(GRID, truth(GRID), "k:", lw=0.8)
    ax.plot(x_train, y_train, "k.", ms=3)
    ax.set_title(name)
    ax.set_xlabel("x")
axes[0].set_ylabel("y (95 % predictive band)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Stop and explain.** Rank the methods by their distance from the reference. For each of the three approximations, say where its band is wrong and connect the error to what the sanity case showed. Then look at the held-out scores: do they give the same ranking, and how much weight can one realisation carry?

# %% [markdown] solution
# **Answer.** Against the reference the order is SGLD (0.04 nats per observation, for four chains pooled), Bayes by Backprop (0.21), MC dropout (0.68 and 1.50). The resolution is 0.007, so all of these differences are real.
#
# - **Bayes by Backprop**: 2.3 times too wide at the data and 0.58 of the reference in the gap, the two errors of A1 and A2 with the same signs. The network adds a mechanism that the linear case could not show: 14 of the 20 hidden units are switched off. Their output weight is zero within its width, and their first-layer weights have returned to the prior (0.92 of the prior standard deviation, against 0.19 for the active units). The Kullback–Leibler term is paid per weight, and for these units the optimiser has chosen to save it and give up the unit. The mean still fits at the noise level (root-mean-square residual 0.097, data term 18.8 against $N/2 = 20$); the excess of the data term, 15 nats, is the spread of $f$ at the data.
# - **MC dropout**: nearly the same spread at the data as in the gap, at either rate (ratios 1.14 and 1.20), as in A4: the spread follows the active units, not the data. The rate sets the size, and the fit pays: the residual of the mean is 0.124 and 0.237 against 0.088 for the reference.
# - **SGLD**: 14 % too wide at the data (step and minibatch bias) and 70 % of the reference in the gap for four chains pooled, less for each chain alone (A8).
#
# The held-out scores do **not** give the same ranking. In the gap Bayes by Backprop has the best logarithmic score, better than the reference by $0.25 \pm 0.03$ nats per observation, and SGLD is better by $0.10 \pm 0.02$; the CRPS agrees. The table shows why: the mean functions of the three miss the held-out points in the gap by about the same amount (0.12 to 0.13, which includes the noise of 0.1), while the reference states a standard deviation of 0.35 there. Its 95 % interval covers all 73 points (Clopper–Pearson interval 0.95 to 1). For this truth the band of the reference is wider than it needed to be, and a narrower band around the same centre scores better. MC dropout scores worse than the reference because its mean is further off.
#
# This does not make the narrow bands right, for two reasons.
#
# 1. The truth is one smooth function that crosses the gap almost in a straight line. The prior, with a standard deviation of 1.3 for $f$, allows far wilder behaviour there, and the posterior in the gap inherits it. On truths that the prior considers typical the result reverses: in the sanity case, averaged over truths drawn from its prior, the mean-field band costs 1.29 nats per observation in the gap (and 0.004 at the data). A proper score ranks forecasts in expectation (Week 1.11), and one realisation is one draw; the standard errors printed cover the test noise, not the choice of truth.
# 2. The distance from the reference measures how well a method approximates the posterior. The held-out score measures how good the forecast is. The two differ whenever the model is not the truth: a better approximation of a posterior under a prior that is too diffuse for the problem can be a worse forecast. That is a statement about the prior, and the remedy is to change the prior, not to prefer an approximation whose error happens to compensate it. Which error an approximation makes is not under your control on the next problem.

# %% [markdown]
# ## Part R — Reproductions
#
# ### R1. In-between uncertainty (Foong et al., 2019)
#
# Foong, Li, Hernández-Lobato & Turner ("'In-between' uncertainty in Bayesian neural networks", 2019) report that mean-field variational inference and MC dropout fail to increase their uncertainty between two clusters of data where HMC does, and Foong et al. (2020) prove bounds of this kind for networks with one hidden layer of ReLU units. The claim to reproduce is qualitative: **the ratio of the standard deviation of $f$ in the gap to that at the data is far smaller for the two approximations than for the reference.** Your network uses tanh units, so this is a reproduction of the phenomenon, not a check of the theorem.
#
# Collect the ratios, and repeat Bayes by Backprop with a second seed to see whether the result depends on the optimisation.

# %%
f_bbb2, bbb2 = bbb_report(*fit_bbb(seed=1), seed=2)
results["r1"] = dict(ratio_hmc=hmc["ratio"], ratio_bbb=bbb["ratio"], ratio_bbb_seed2=bbb2["ratio"], ratio_mcd_01=results["a7"]["0.1"]["ratio"],
                     ratio_mcd_05=results["a7"]["0.5"]["ratio"], ratio_sgld=sgld["ratio"],
                     sd_gap_bbb_over_hmc=bbb["sd_gap"] / hmc["sd_gap"], sd_data_bbb_over_hmc=bbb["sd_data"] / hmc["sd_data"],
                     neg_elbo=a6["neg_elbo"], neg_elbo_seed2=bbb2["neg_elbo"], units_off_seed2=bbb2["units_off"],
                     rmse_between_seeds=float(np.sqrt(np.mean((summary(f_bbb2)["mean"] - bbb["mean"]) ** 2))))
r1 = results["r1"]
print("sd of f in the gap / at the data")
print(f"  HMC {r1['ratio_hmc']:.1f}   BBB {r1['ratio_bbb']:.1f} (second seed {r1['ratio_bbb_seed2']:.1f})   dropout {r1['ratio_mcd_01']:.2f}, {r1['ratio_mcd_05']:.2f}   SGLD {r1['ratio_sgld']:.1f}")
print(f"BBB against HMC: sd in the gap x{r1['sd_gap_bbb_over_hmc']:.2f}, at the data x{r1['sd_data_bbb_over_hmc']:.2f}")
print(f"negative ELBO of the two seeds: {r1['neg_elbo']:.1f} and {r1['neg_elbo_seed2']:.1f}; units switched off {a6['units_off']} and {r1['units_off_seed2']};"
      f" rms difference of their mean functions {r1['rmse_between_seeds']:.3f}")

# %% [markdown]
# **Stop and explain.** State what you reproduced, what differs from the published setting, and what your run cannot say.

# %% [markdown] solution
# **Answer.** Reproduced: with one hidden layer, the ratio of the in-between to the at-data standard deviation is 9.0 for HMC, 2.3 and 2.4 for the factorised Gaussian (two seeds) and 1.14 and 1.20 for MC dropout, which shows essentially no in-between uncertainty. The two seeds of Bayes by Backprop end in different local optima (their ELBOs differ by 1 nat and their mean functions by 0.033 in the root mean square) and agree on the ratio and on the number of units switched off. Different from the published setting: tanh units in place of ReLU, a different data set and prior, known noise, and a reference made of two short chains. Not established: anything about deep networks (the theorem is for one hidden layer, and for deeper networks the authors' evidence is empirical), about other priors, or about whether the gap uncertainty of the reference is itself desirable. That depends on the prior over functions, which was chosen here for the exercise, and A9 showed that this particular truth did not need it.

# %% [markdown]
# ### R2. The cold-posterior effect: the logic, then one scan
#
# Wenzel et al. (2020) sampled $p_T(\theta) \propto \exp\big(-U(\theta)/T\big)$ with stochastic-gradient MCMC for deep networks and found that $T < 1$ predicts markedly better than the Bayes posterior $T = 1$. Izmailov et al. (2021), with full-batch HMC, found no such effect when data augmentation was switched off. The original setting (deep convolutional networks, image data, augmentation) is outside this lab. What can be reproduced is the **logic**, exactly, on the sanity case, followed by one temperature scan on the network.
#
# **(a) Exact.** For the frozen-feature model, tempering gives $\mathcal N(\mathbf m, T\,V_a)$: the mean stays, the covariance is multiplied by $T$. Two ways of being wrong are built in, both **teaching models**:
#
# - *A likelihood that undercounts.* Each training point is observed $K$ times with independent noise and the $K$ values are averaged before they enter a likelihood that still assumes noise $\sigma$. The data carry $K$ times the information the model credits them with. This has the structure of the curation argument of Aitchison (2021), in which a label agreed on by several annotators is counted as one; whether augmented copies of one image may be counted in this way is disputed, since they are not independent observations.
# - *A prior that is too wide.* The weights are drawn from $\mathcal N(0, V_0)$ and the analyst assumes $\mathcal N(0, V_{0a})$ with $V_{0a} = 9V_0$.
#
# The error of the analyst's posterior mean then has covariance
#
# $$E = V_a\Big[V_{0a}^{-1}V_0V_{0a}^{-1} + \frac{\Phi^\top\Phi}{K\sigma^2}\Big]V_a, \qquad V_a = \Big(V_{0a}^{-1} + \frac{\Phi^\top\Phi}{\sigma^2}\Big)^{-1},$$
#
# and the expected logarithmic score at $x$ is optimised by the temperature $T^\ast(x) = \boldsymbol\phi^\top E\boldsymbol\phi\,/\,\boldsymbol\phi^\top V_a\boldsymbol\phi$ (notes, section 8). Implement $E$ and $T^\ast$, and find the single temperature that is best on average over the grid, for three cases: well specified; $K = 4$; prior three times too wide. The cell also checks $E$ by simulation for the case $K = 4$.

# %%
def error_cov(Phi, V0_true, V0_assumed, K):
    """Covariance of (true weights - posterior mean) and the analyst's posterior covariance V_a."""
    # >>> SOLUTION
    P0a = np.linalg.inv(V0_assumed)
    Va = np.linalg.inv(P0a + Phi.T @ Phi / SIGMA**2)
    return Va @ (P0a @ V0_true @ P0a + Phi.T @ Phi / (K * SIGMA**2)) @ Va, Va
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def optimal_temperature(Phi_new, E, Va):
    # >>> SOLUTION
    return np.einsum("ij,jk,ik->i", Phi_new, E, Phi_new) / np.einsum("ij,jk,ik->i", Phi_new, Va, Phi_new)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def expected_log_score(T, Phi_new, E, Va):
    """Expected logarithmic score (smaller is better), averaged over the rows of Phi_new, of the predictive N(phi^T m, sigma^2 + T phi^T Va phi)."""
    v_pred = SIGMA**2 + T * np.einsum("ij,jk,ik->i", Phi_new, Va, Phi_new)
    v_true = SIGMA**2 + np.einsum("ij,jk,ik->i", Phi_new, E, Phi_new)
    return float(np.mean(0.5 * np.log(2 * np.pi * v_pred) + v_true / (2 * v_pred)))

results["r2"] = {}
cases = {"well specified": (V0, 1), "K = 4 averaged copies": (V0, 4), "prior 3x too wide": (9 * V0, 1)}
print(f"{'':>24s} {'T* at data':>11s} {'T* in gap':>10s} {'best single T':>14s} {'gain over T = 1 (nats)':>23s}")
for name, (V0a, K) in cases.items():
    E, Va = error_cov(PHI, V0, V0a, K)
    T_star = optimal_temperature(PHI_GRID, E, Va)
    best = optimize.minimize_scalar(lambda t: expected_log_score(t, PHI_GRID, E, Va), bounds=(1e-3, 5.0), method="bounded")
    gain = expected_log_score(1.0, PHI_GRID, E, Va) - best.fun
    results["r2"][name] = dict(T_data=float(T_star[AT_DATA].mean()), T_gap=float(T_star[IN_GAP].mean()), T_min=float(T_star.min()),
                               T_max=float(T_star.max()), T_best=float(best.x), gain=float(gain))
    print(f"{name:>24s} {T_star[AT_DATA].mean():11.3f} {T_star[IN_GAP].mean():10.3f} {best.x:14.3f} {gain:23.4f}")

# simulation check of E for K = 4: draw weights and data as described, compute the analyst's posterior mean, compare the error variance of f
E4, Va4 = error_cov(PHI, V0, V0, 4)
w_true = rng.standard_normal((20_000, D)) * np.sqrt(np.diag(V0))
y_bar = w_true @ PHI.T + SIGMA / np.sqrt(4) * rng.standard_normal((20_000, N))
f_err = (w_true - y_bar @ PHI @ Va4 / SIGMA**2) @ PHI_GRID.T
results["r2"]["mc_check"] = float(np.abs(f_err.var(0) / np.einsum("ij,jk,ik->i", PHI_GRID, E4, PHI_GRID) - 1).max())
print(f"simulated error variance of f against the formula, K = 4: within {100 * results['r2']['mc_check']:.1f} % on the whole grid")

# %% [markdown]
# **(b) One scan on the network.** Run four SGLD chains each at $T = 0.1$, $0.3$ and $3$ from the same mode for 20 000 steps, and compare with the four chains of A8 at $T = 1$ over their first 20 000 steps: distance from the HMC reference, and the held-out logarithmic score, pooled over the four chains and for the best and the worst single chain.

# %%
SCAN_T = [0.1, 0.3, 3.0]
f_scan, _ = run_sgld(theta_map, [T for T in SCAN_T for _ in range(4)], steps=20_000, seed=1)
f_T = {T: f_scan[4 * i:4 * i + 4] for i, T in enumerate(SCAN_T)}
f_T[1.0] = f_sgld_chains[:, SHORT]
ALL_TEST = np.ones(len(x_test), dtype=bool)
results["r2"]["scan"] = {}
print(f"{'T':>5s} {'sd data':>8s} {'sd gap':>7s} {'KL to HMC':>10s} {'log score':>10s} {'single chains':>18s} {'minus HMC':>17s}")
for T in sorted(f_T):
    pooled = f_T[T].reshape(-1, len(X_EVAL))
    s_, sc = summary(pooled), point_scores(pooled)
    chain_scores = [float(point_scores(f_c).mean()) for f_c in f_T[T]]
    d_all, d_all_se = paired_difference(sc, ref_score, ALL_TEST)
    results["r2"]["scan"][str(T)] = dict(sd_data=s_["sd_data"], sd_gap=s_["sd_gap"], kl=kl_to_reference(pooled), log_score=float(sc.mean()),
                                         log_score_gap=float(sc[TEST_GAP].mean()), log_score_data=float(sc[~TEST_GAP].mean()),
                                         chain_best=min(chain_scores), chain_worst=max(chain_scores), diff_hmc=d_all, diff_hmc_se=d_all_se)
    r_ = results["r2"]["scan"][str(T)]
    print(f"{T:5.1f} {r_['sd_data']:8.3f} {r_['sd_gap']:7.3f} {r_['kl']:10.3f} {r_['log_score']:10.3f}   {r_['chain_best']:7.3f} to {r_['chain_worst']:6.3f} {d_all:+9.3f} +- {d_all_se:.3f}")
print(f"  HMC {a5['sd_data']:8.3f} {a5['sd_gap']:7.3f} {0.0:10.3f} {results['a9']['HMC']['log_score']:10.3f}")

# %% [markdown]
# **Stop and explain.** (i) In the well-specified case the optimal temperature is 1 everywhere. Why must that be so, without calculation? (ii) In the other two cases a colder posterior is better. Where along $x$, and what does that say about using one temperature? (iii) What does the scan on the network show, what does it not show, and how does SGLD itself confuse the question?

# %% [markdown] solution
# **Answer.** (i) If weights and data are drawn as the model says, the posterior predictive at $T = 1$ *is* the conditional distribution of the new observation given the data. The logarithmic score is strictly proper (Week 1.11), so on average no other forecast, tempered or not, can beat it. A cold-posterior effect is therefore evidence that something is misspecified (prior, likelihood) or that the sampler is not sampling the posterior. It does not say which.
#
# (ii) With the undercounting likelihood the posterior is too wide where the data dominate, by the factor $K$ in variance in the limit: $T^\ast = 0.33$ at the data, on its way to $1/K = 0.25$. In the gap the width comes from the prior, which was right, and $T^\ast = 0.93$: cooling there throws away correct uncertainty. With the prior that is too wide it is the other way round: $T^\ast = 0.93$ at the data and 0.22 in the gap. One temperature is a compromise between regions that need different corrections (0.88 and 0.23 here). It can improve the average score while making the predictive worse where the uncertainty mattered. The gain is also small when the parameter uncertainty is small compared with the noise: 0.0007 nats per observation in the first case, 0.07 in the second. Repairing the likelihood or the prior is the targeted fix; whether tempering is a legitimate shorthand for such a repair is one of the disputed points in the literature.
#
# (iii) Pooled over four chains, $T = 1$ and $T = 0.3$ cannot be told apart on the held-out data ($-0.723$ and $-0.721$; both within one standard error of the reference), $T = 0.1$ is worse than the reference by $0.18 \pm 0.07$ and $T = 3$ by $0.105 \pm 0.010$. No cold-posterior effect is resolved on this network, with a likelihood that is right and no augmentation. That is in line with what Izmailov et al. report for the case without augmentation, and it is no more than that: one hidden layer and one synthetic data set say nothing about deep networks on images.
#
# What the scan does show is how fragile such a scan is. Single chains at one temperature differ by 0.26 to 0.48 nats per observation, more than the pooled results differ between $T = 0.1$ and $T = 1$ (0.19); the best single chain of the whole scan is a cold one ($T = 0.3$, $-0.89$), and a scan with one chain per temperature could have put the optimum anywhere in the scanned range. A cold chain is close to a point estimate, and its score says where it happens to sit. And the nominal temperature is not the dispersion the sampler delivers: at $T = 1$ the pooled short run has 0.23 in the gap against 0.35, and the run at $T = 3$ is at least as close to the reference in function space (0.03 against 0.05 nats) while it is worse on the held-out data, for the reason of A9. At the data, the fixed step and the minibatch noise act as extra temperature. The best nominal $T$ of a stochastic-gradient sampler need not be the best $T$ of the distribution it is meant to sample. This is why Wenzel et al. spend much of their paper on ruling out inference error, and why a full-batch HMC study was needed.

# %% [markdown]
# ## Where this leaves your own pipeline
#
# There is no own-data part this week. For your notes: every method here returned a band, and only the comparison with a trusted reference showed which bands were wrong and where. On a retrieval network trained on simulations there is no HMC reference; the checks that remain are the sanity case (freeze everything but the last layer and compare with the exact posterior), held-out scores split by region of input space, the behaviour with more data (a posterior must contract; a spread that does not is not a posterior), and, for any sampler, the dependence of the answer on the run length and on the chain. The linearised Laplace approximation of Week 3.4 and the last-layer Laplace approximation of Week 3.5 are exact on the sanity case by construction.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
