# %% [markdown]
# # Lab 3.4 — The function-space view: linearised Laplace, NNGP, NTK and ensembles
#
# **Practice, 6.5 h.** Part A (from scratch: a one-hidden-layer network on torch tensors, its Jacobian by hand): the Gauss–Newton Laplace posterior and the linearised (GLM) predictive; the same posterior pushed through the non-linear network, which under-fits; the prior over functions and the NNGP kernel; the empirical tangent kernel against the analytic one as the width grows; wide networks trained from their initialisation against their own linearisation; a deep ensemble against the NTK-GP posterior, before and after the two modifications that make its members posterior samples. Part B (library: `torch.func`): the same quantities for an arbitrary `torch.nn.Module`, without a matrix of the size of the weights.
#
# The data are **synthetic**: a teaching function with known noise. Read $x$ as a rescaled signal level and $y$ as the residual of a calibration in per cent, taken in two groups of levels, with flight signals falling between and outside them. Nothing here is a model of a camera.
#
# All statements of the form "as the width tends to infinity" are checked at finite widths between 16 and 4096. Agreement at those widths is an observation about this network and these data, not a proof.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.4` marks it.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import stats

from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
np.set_printoptions(precision=4, suppress=True)
results = {}
T_START = time.time()

# %% [markdown]
# ## The network, the prior and the data
#
# One hidden layer of $m$ units, scalar input and output, in the **NTK parametrisation**: every weight is a standard normal variable under the prior, and the scales are written into the function,
#
# $$f(x;\theta) = \frac{s_v}{\sqrt m}\sum_{j=1}^m v_j\,\phi\big(s_w w_j x + s_b b_j\big), \qquad \theta = (w_1..w_m,\ b_1..b_m,\ v_1..v_m) \sim \mathcal N(0, I_{3m}) .$$
#
# This is the same model as a network with weights of variance $s_w^2$, $s_b^2$ and $s_v^2/m$; writing it this way makes the prior precision the identity. The scales are $s_w = 3$, $s_b = 1$, $s_v = 2$ throughout. The activation is $\phi = \mathrm{erf}$ wherever a network is trained (it is smooth, so a minimum is a stationary point) and ReLU or erf where only the initialisation matters.
#
# Data: $N = 20$ inputs in two groups, $[-1, -0.3]$ and $[0.4, 1]$, $y = \sin 3x + \varepsilon$ with known $\sigma = 0.2$. A grid on $[-2, 2]$ shows the gap and the extrapolation; 400 test points on $[-1, 1]$ score the predictive distributions.

# %%
S_W, S_B, S_V = 3.0, 1.0, 2.0
SIGMA = 0.2
PHI = {"erf": (torch.erf, lambda z: 2 / np.sqrt(np.pi) * torch.exp(-z**2)),          # activation and its derivative
       "relu": (torch.relu, lambda z: (z > 0).to(z.dtype))}


def unpack(theta):
    """Split theta (..., 3m) into w, b, v, each (..., 1, m), ready to broadcast against inputs (N, 1)."""
    m = theta.shape[-1] // 3
    return theta[..., None, :m], theta[..., None, m:2 * m], theta[..., None, 2 * m:]


def forward(theta, x, act="erf"):
    """f(x; theta). x: (N,). theta: (3m,) gives (N,); a stack (S, 3m) gives (S, N)."""
    w, b, v = unpack(theta)
    return S_V / np.sqrt(w.shape[-1]) * (PHI[act][0](S_W * w * x[:, None] + S_B * b) * v).sum(-1)


def forward_stack(thetas, x, chunk=100):
    """forward for a large stack of weight vectors, in chunks: the intermediate array has S x N x m entries."""
    return torch.cat([forward(part, x) for part in thetas.split(chunk)])


def true_f(x):
    return np.sin(3 * x)


rng = np.random.default_rng(34)
N = 20
x_np = np.sort(np.concatenate([rng.uniform(-1.0, -0.3, N // 2), rng.uniform(0.4, 1.0, N // 2)]))
y_np = true_f(x_np) + SIGMA * rng.standard_normal(N)
grid_np = np.linspace(-2.0, 2.0, 81)
I_GAP, I_OUT = 40, 80                               # grid points x = 0 (middle of the gap) and x = 2 (extrapolation)
xte_np = rng.uniform(-1.0, 1.0, 400)
yte_np = true_f(xte_np) + SIGMA * rng.standard_normal(400)
x_t, y_t, grid_t, xte_t = (torch.tensor(a) for a in (x_np, y_np, grid_np, xte_np))
EYE_N = torch.eye(N)


def train(theta_start, anchor, targets, extra=0.0, tol=1e-4, max_iter=1000, history=50):
    """Minimise |targets - f(x_train; theta) - extra|^2 / (2 sigma^2) + |theta - anchor|^2 / 2 with L-BFGS.

    anchor = 0 is the MAP problem under the prior N(0, I). anchor = the initial weights is used in A5 and A6.
    Returns the weights and the largest component of the gradient there.
    """
    theta = theta_start.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter, max_eval=3 * max_iter, tolerance_grad=tol,
                            tolerance_change=1e-16, history_size=history, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = ((targets - forward(theta, x_t) - extra) ** 2).sum() / (2 * SIGMA**2) + 0.5 * ((theta - anchor) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    closure()
    return theta.detach(), float(theta.grad.abs().max())


def rms(a):
    return float(torch.sqrt(torch.mean(torch.as_tensor(a) ** 2)))


def log_score_normal(mean, var, y):
    """Mean log density of y under N(mean, var): the log score of Week 1.11, larger is better."""
    return float(np.mean(stats.norm.logpdf(y, np.asarray(mean), np.sqrt(np.asarray(var)))))


print(f"{N} training inputs in [{x_np[0]:.2f}, {x_np[9]:.2f}] and [{x_np[10]:.2f}, {x_np[-1]:.2f}]; rms of the noise drawn: {np.sqrt(np.mean((y_np - true_f(x_np))**2)):.3f}")

# %% [markdown]
# ## A1. The Jacobian, the Gauss–Newton posterior and the GLM predictive
#
# **First checkpoint.** A network of $m = 50$ units ($P = 150$ weights) is trained to the MAP estimate $\hat\theta$: the minimum of $\lVert\mathbf y - \mathbf f(\theta)\rVert^2/2\sigma^2 + \lVert\theta\rVert^2/2$.
#
# 1. Write `jacobian`: the matrix $J_{ip} = \partial f(x_i;\theta)/\partial\theta_p$, by hand. Per hidden unit, with $z_{ij} = s_w w_j x_i + s_b b_j$ and $c = s_v/\sqrt m$:
#    $\partial f/\partial w_j = c\,v_j\,\phi'(z_{ij})\,s_w x_i$, $\ \partial f/\partial b_j = c\,v_j\,\phi'(z_{ij})\,s_b$, $\ \partial f/\partial v_j = c\,\phi(z_{ij})$.
#    It must accept a stack of weight vectors, like `forward`. It is checked against automatic differentiation.
# 2. Write `laplace_ggn`: the covariance $\Sigma = \big(aI + J^\top J/\sigma^2\big)^{-1}$ of the Gauss–Newton Laplace approximation, with prior precision $a = 1$ here.
# 3. Write the GLM predictive variance of $f(x_\ast)$ twice: in weight space, $J_\ast\Sigma J_\ast^\top$ (a $P \times P$ matrix), and in function space, $k_{\ast\ast} - \mathbf k_\ast^\top(K + \sigma^2 I)^{-1}\mathbf k_\ast$ with the kernel $k(x, x') = a^{-1}J(x)J(x')^\top$ (an $N \times N$ matrix). They must agree to rounding.
# 4. Check the claim of the notes: the posterior mean of Bayesian linear regression (Week 1.9) with design matrix $J$ and targets $\mathbf y - \hat{\mathbf f} + J\hat\theta$ is $\hat\theta$ itself.

# %%
def jacobian(theta, x, act="erf"):
    """J[..., i, p] = d f(x_i; theta) / d theta_p, in the order (w, b, v). theta (3m,) gives (N, 3m); (S, 3m) gives (S, N, 3m)."""
    # >>> SOLUTION
    w, b, v = unpack(theta)
    z = S_W * w * x[:, None] + S_B * b
    c = S_V / np.sqrt(w.shape[-1])
    dv = PHI[act][1](z) * v
    return torch.cat([c * S_W * x[:, None] * dv, c * S_B * dv, c * PHI[act][0](z)], dim=-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def laplace_ggn(J, sigma, a=1.0):
    """Covariance of the Gauss-Newton Laplace approximation, (a I + J^T J / sigma^2)^-1."""
    # >>> SOLUTION
    return torch.linalg.inv(a * torch.eye(J.shape[1]) + J.T @ J / sigma**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def glm_variance_weight_space(J_star, Sigma):
    """Variance of the linearised f at each row of J_star: diag(J* Sigma J*^T)."""
    # >>> SOLUTION
    return torch.einsum("ip,pq,iq->i", J_star, Sigma, J_star)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def glm_variance_function_space(J, J_star, sigma, a=1.0):
    """The same variance from the N x N kernel matrix K = J J^T / a: k** - k*^T (K + sigma^2 I)^-1 k*."""
    # >>> SOLUTION
    K_star = J_star @ J.T / a
    Ky = J @ J.T / a + sigma**2 * torch.eye(J.shape[0])
    return (J_star**2).sum(1) / a - torch.einsum("in,ni->i", K_star, torch.linalg.solve(Ky, K_star.T))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


M_SMALL = 50
P_SMALL = 3 * M_SMALL
torch.manual_seed(0)
theta_hat, grad_max = train(torch.randn(P_SMALL), torch.zeros(P_SMALL), y_t, tol=1e-10, max_iter=20000, history=100)
f_hat = forward(theta_hat, x_t)

J = jacobian(theta_hat, x_t)
J_auto = torch.autograd.functional.jacobian(lambda th: forward(th, x_t), theta_hat)
J_grid, J_te = jacobian(theta_hat, grid_t), jacobian(theta_hat, xte_t)
Sigma = laplace_ggn(J, SIGMA)
var_ws = glm_variance_weight_space(J_grid, Sigma)
var_fs = glm_variance_function_space(J, J_grid, SIGMA)
# >>> SOLUTION
m_lin = Sigma @ (J.T @ (y_t - f_hat + J @ theta_hat)) / SIGMA**2
gamma = float(P_SMALL - torch.trace(Sigma))
# === STUB
#| m_lin = ...    # TODO: posterior mean of the linearised model: Week 1.9 with X = J, targets y - f_hat + J theta_hat, prior N(0, I)
#| gamma = ...    # TODO: effective number of parameters, tr(J^T J / sigma^2 Sigma) = P - tr(Sigma) for a = 1
# <<< END
eig_Sigma = torch.linalg.eigvalsh(Sigma)
sd_glm_grid = var_fs.sqrt().numpy()
sd_glm_train = glm_variance_weight_space(J, Sigma).sqrt().numpy()
results["a1"] = dict(
    P=P_SMALL, grad_max=grad_max, jac_err=float((J - J_auto).abs().max()), rmse_map=rms(f_hat - y_t),
    mean_shift=float((m_lin - theta_hat).abs().max()), gamma=gamma, ws_fs_diff=float((var_ws - var_fs).abs().max()),
    sd_train=float(sd_glm_train.mean()), sd_gap=float(sd_glm_grid[I_GAP]), sd_out=float(sd_glm_grid[I_OUT]),
    n_prior_directions=int((eig_Sigma > 0.999).sum()), norm2_map=float(theta_hat @ theta_hat))
a1 = results["a1"]
print(f"MAP: largest gradient component {grad_max:.1e}; rmse on the training data {a1['rmse_map']:.4f} (noise {SIGMA}); |theta|^2 = {a1['norm2_map']:.1f} (prior mean {P_SMALL})")
print(f"Jacobian by hand against autograd: largest difference {a1['jac_err']:.1e}")
print(f"posterior mean of the linearised model minus theta_hat: largest component {a1['mean_shift']:.1e}")
print(f"effective number of parameters gamma = {gamma:.2f} of {P_SMALL}; directions that keep the prior variance: {a1['n_prior_directions']}")
print(f"GLM sd of f: mean over training inputs {a1['sd_train']:.4f}; at x = 0 {a1['sd_gap']:.4f}; at x = 2 {a1['sd_out']:.4f}")
print(f"weight space against function space: largest difference of the variances {a1['ws_fs_diff']:.1e}")

# %% [markdown]
# **Stop and explain.** (a) The posterior mean of the linearised model came out equal to the linearisation point. Which property of $\hat\theta$ made that happen, and what would the check show for a network whose training was stopped early? (b) The two variance formulas agree. Which is cheaper here, and which would be cheaper for a network with $10^7$ weights and $10^5$ observations? (c) 150 weights, about 4 effective parameters. What does the Laplace posterior say about the other directions?

# %% [markdown] solution
# **Answer.** (a) Stationarity: at the MAP, $J^\top(\mathbf y - \hat{\mathbf f})/\sigma^2 = a\hat\theta$. The linearised model's normal equations then return $\hat\theta$. With early stopping the gradient $\mathbf g$ is not zero and the mean moves to $\hat\theta - \Sigma\mathbf g$: the Gaussian $\mathcal N(\hat\theta, \Sigma)$ is then not the posterior of any model, only a convention (Part B measures the shift). (b) Here $N = 20$ against $P = 150$, so function space. For the large network neither: $10^5 \times 10^5$ and $10^7 \times 10^7$ are both too large, which is why Week 3.5 uses last-layer, diagonal and Kronecker-factored approximations of $J^\top J$. (c) The rows of $J$ span at most 20 directions, and the data determine about 4 of them. In the other directions the Gauss–Newton curvature is exactly the prior's, so the posterior there *is* the prior, $\mathcal N(0, 1)$ per direction. The linearised model does not mind: those directions change nothing at the training inputs to first order. A2 asks the network the same question.

# %% [markdown]
# ## A2. Linearised against sampled Laplace
#
# The Laplace posterior $\mathcal N(\hat\theta, \Sigma)$ can be turned into a predictive distribution in two ways:
#
# - **linearised (GLM)**: $f_\text{lin}(x;\theta) = f(x;\hat\theta) + J(x)(\theta - \hat\theta)$, which is normal with the variance of A1;
# - **sampled (BNN)**: draw $\theta_s \sim \mathcal N(\hat\theta, \Sigma)$ and evaluate the network itself, $f(x;\theta_s)$.
#
# Draw 4000 weight vectors and push them through both. Report, at the training inputs: the root-mean-square difference between the predictive mean and the data, and the mean predictive standard deviation of $f$; at $x = 0$ and $x = 2$ the standard deviation; on the test set the log score (for the samples: the log of the average of $\mathcal N(y; f(x;\theta_s), \sigma^2)$ over $s$). For comparison, the standard deviation of $f$ at the training inputs under the **prior**, from 4000 prior draws.
#
# Then shrink the draws towards $\hat\theta$: $\theta = \hat\theta + t\,\delta_s$ for $t = 1, \tfrac12, \dots, \tfrac1{16}$, which is sampling from $\mathcal N(\hat\theta, t^2\Sigma)$. For each $t$ the cell reports the rms difference between the network and its linearisation at the training inputs, the fit of the sampled predictive mean, and the sampled standard deviation at $x = 2$.

# %%
S_DRAWS = 4000
torch.manual_seed(1)
# >>> SOLUTION
delta = torch.randn(S_DRAWS, P_SMALL) @ torch.linalg.cholesky(Sigma).T          # rows ~ N(0, Sigma)
f_lin_train = f_hat + delta @ J.T
f_nl_train = forward_stack(theta_hat + delta, x_t)
f_nl_grid = forward_stack(theta_hat + delta, grid_t)
f_nl_test = forward_stack(theta_hat + delta, xte_t)
# === STUB
#| delta = ...          # TODO: (S_DRAWS, P) draws from N(0, Sigma)
#| f_lin_train = ...    # TODO: the linearised network at the training inputs, (S_DRAWS, N)
#| f_nl_train = ...     # TODO: the network itself at the training inputs, the grid and the test inputs (use forward_stack)
#| f_nl_grid = ...
#| f_nl_test = ...
# <<< END
f_prior_train = forward_stack(torch.randn(S_DRAWS, P_SMALL), x_t)
var_glm_test = glm_variance_weight_space(J_te, Sigma).numpy()
# >>> SOLUTION
ls_glm = log_score_normal(forward(theta_hat, xte_t).numpy(), var_glm_test + SIGMA**2, yte_np)
ls_sampled = float(np.mean(np.log(np.mean(stats.norm.pdf(yte_np[None, :], f_nl_test.numpy(), SIGMA), axis=0))))
# === STUB
#| ls_glm = ...       # TODO: log score of N(f(x; theta_hat), GLM variance + sigma^2) on the test set
#| ls_sampled = ...   # TODO: log score of the equal-weight mixture of N(f(x; theta_s), sigma^2)
# <<< END
shrunk = {}
for t in (1.0, 0.5, 0.25, 0.125, 0.0625):
    f_t = forward_stack(theta_hat + t * delta, x_t)
    shrunk[str(t)] = dict(lin_err=rms(f_t - f_hat - t * delta @ J.T), rmse_train=rms(f_t.mean(0) - y_t),
                          sd_out=float(forward_stack(theta_hat + t * delta, grid_t[I_OUT:]).std()))
lin_err = {t: row["lin_err"] for t, row in shrunk.items()}
results["a2"] = dict(
    rmse_train_map=rms(f_hat - y_t), rmse_train_glm=rms(f_lin_train.mean(0) - y_t), rmse_train_sampled=rms(f_nl_train.mean(0) - y_t),
    sd_train_glm=float(f_lin_train.std(0).mean()), sd_train_sampled=float(f_nl_train.std(0).mean()), sd_train_prior=float(f_prior_train.std(0).mean()),
    sd_gap_sampled=float(f_nl_grid[:, I_GAP].std()), sd_out_sampled=float(f_nl_grid[:, I_OUT].std()),
    log_score_glm=ls_glm, log_score_sampled=ls_sampled, log_score_oracle=log_score_normal(true_f(xte_np), SIGMA**2, yte_np),
    shrunk=shrunk, exponent_small_t=float(np.log2(lin_err["0.125"] / lin_err["0.0625"])),
    t_equal=float(0.0625 * f_lin_train.std(0).mean() * 0.0625 / lin_err["0.0625"]))
a2 = results["a2"]
print(f"{'':28s}{'MAP':>9s}{'GLM':>9s}{'sampled':>9s}{'prior':>9s}")
print(f"{'rmse of the mean, training':28s}{a2['rmse_train_map']:9.3f}{a2['rmse_train_glm']:9.3f}{a2['rmse_train_sampled']:9.3f}")
print(f"{'sd of f, training inputs':28s}{'':9s}{a2['sd_train_glm']:9.3f}{a2['sd_train_sampled']:9.3f}{a2['sd_train_prior']:9.3f}")
print(f"{'sd of f at x = 0':28s}{'':9s}{a1['sd_gap']:9.3f}{a2['sd_gap_sampled']:9.3f}")
print(f"{'sd of f at x = 2':28s}{'':9s}{a1['sd_out']:9.3f}{a2['sd_out_sampled']:9.3f}")
print(f"{'log score, test set':28s}{'':9s}{ls_glm:9.3f}{ls_sampled:9.3f}   (true function and noise: {a2['log_score_oracle']:.3f})")
print("draws shrunk towards the MAP, theta_hat + t delta:")
print(f"{'t':>8s}{'network - linearisation':>25s}{'rmse of the mean':>18s}{'sd at x = 2':>13s}")
for t, row in shrunk.items():
    print(f"{t:>8s}{row['lin_err']:25.4f}{row['rmse_train']:18.3f}{row['sd_out']:13.3f}")
print(f"   exponent between the two smallest t: {a2['exponent_small_t']:.2f}; error equals the linearised spread near t = {a2['t_equal']:.4f}; GLM sd at x = 2: {a1['sd_out']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, (mean, sd, title) in zip(axes, ((forward(theta_hat, grid_t).numpy(), sd_glm_grid, "linearised (GLM)"),
                                        (f_nl_grid.mean(0).numpy(), f_nl_grid.std(0).numpy(), "sampled weights, network itself"))):
    ax.fill_between(grid_np, mean - 2 * sd, mean + 2 * sd, alpha=0.3)
    ax.plot(grid_np, mean)
    ax.plot(grid_np, true_f(grid_np), "k:", lw=0.8)
    ax.plot(x_np, y_np, "k.", ms=4)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x")
axes[0].set_ylim(-4, 4)
axes[0].set_ylabel("f, mean and 2 sd")
plt.show()

# %% [markdown]
# **Stop and explain.** The same Gaussian over the weights gives a predictive that fits the data in one column and has forgotten them in the other. (a) Which directions of weight space are responsible, and why does the linearised model not see them? (b) The error of the linearisation does not fall like $t^2$ until $t$ is very small. What does that say about the size of the region in which the Gauss–Newton posterior describes the network? (c) Would a narrower posterior repair the sampled predictive, and what would that do to the uncertainty far from the data?

# %% [markdown] solution
# **Answer.** (a) The directions the data do not determine: all but a handful of the 150, each with its prior variance of 1. To first order they do nothing at the training inputs; that is the definition of the null space of $J$, and it is why the Gauss–Newton curvature is zero there. The network is not linear in them. A unit's contribution is $v_j\,\phi(s_ww_jx + s_bb_j)$, a product: moving $v_j$ and $(w_j, b_j)$ together by amounts of order one changes the function by an amount of order $s_v/\sqrt m$ per unit, and over $m$ units by an amount of order $s_v$. The sampled predictive at the training inputs therefore has about the width of the prior, and its mean is no longer the fit. The approximation is inconsistent: $\Sigma$ is the posterior of the linearised model, and it was used with another model.
#
# (b) A second-order error would fall by 4 per halving of $t$. Here it falls by about 2 per halving down to $t = 1/4$, by 2.8 at the next step and by 3.5 at the last; extrapolated from there, the error drops below the linearised spread only for draws shrunk by a factor of more than a hundred. In the undetermined directions the Gauss–Newton posterior is wider by that factor than the region in which the linearisation holds. Nothing in the Laplace approximation checks this.
#
# (c) It repairs the fit and breaks the rest. The last column of the table is that experiment: with the covariance scaled by $t^2 = 1/256$ the mean of the sampled predictive fits again (0.169 against the MAP's 0.156), and the standard deviation at $x = 2$ is 0.055 where the linearised predictive says 0.69. Damping the curvature or raising the prior precision until the samples behave is the usual way of making sampled Laplace work, and it removes the variance the predictive needs away from the data. The linearised predictive needs no repair: it uses the posterior with the model the posterior belongs to.

# %% [markdown]
# ## A3. The prior over functions: the NNGP kernel
#
# Under the prior the network output has mean zero and covariance
#
# $$K(x, x') = s_v^2\,\mathbb E\big[\phi(z)\phi(z')\big], \qquad (z, z') \sim \mathcal N\left(0, \begin{pmatrix}k_{11} & k_{12}\\ k_{12} & k_{22}\end{pmatrix}\right), \quad k_{12} = s_b^2 + s_w^2\,xx',$$
#
# **at every width**; the width is needed only for the distribution to become normal. The expectation has a closed form for two activations. With $\cos\vartheta = k_{12}/\sqrt{k_{11}k_{22}}$:
#
# - ReLU (arc-cosine kernel of order 1): $\mathbb E[\phi\phi'] = \dfrac{\sqrt{k_{11}k_{22}}}{2\pi}\big(\sin\vartheta + (\pi - \vartheta)\cos\vartheta\big)$;
# - erf: $\mathbb E[\phi\phi'] = \dfrac2\pi\arcsin\dfrac{2k_{12}}{\sqrt{(1 + 2k_{11})(1 + 2k_{22})}}$.
#
# 1. Write `kernel_nngp`.
# 2. Check it against the sample covariance of 200 000 prior draws of a network with **three** hidden units.
# 3. For ReLU networks of width 1, 4, 16 and 64, estimate the excess kurtosis of $f(0.5)$ over the prior. The notes give $15/m$.

# %%
def kernel_inputs(x, xp):
    """k11 (n, 1), k22 (1, n') and k12 (n, n') for numpy inputs x (n,), xp (n',)."""
    return (S_B**2 + S_W**2 * x**2)[:, None], (S_B**2 + S_W**2 * xp**2)[None, :], S_B**2 + S_W**2 * np.multiply.outer(x, xp)


def kernel_nngp(x, xp, act="erf"):
    """K(x, x') = s_v^2 E[phi(z) phi(z')] for act in {"erf", "relu"}; numpy arrays in, (n, n') out."""
    k11, k22, k12 = kernel_inputs(x, xp)
    # >>> SOLUTION
    if act == "erf":
        return S_V**2 * 2 / np.pi * np.arcsin(2 * k12 / np.sqrt((1 + 2 * k11) * (1 + 2 * k22)))
    cos = np.clip(k12 / np.sqrt(k11 * k22), -1.0, 1.0)
    angle = np.arccos(cos)
    return S_V**2 * np.sqrt(k11 * k22) * (np.sin(angle) + (np.pi - angle) * cos) / (2 * np.pi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


torch.manual_seed(2)
x_pair = np.array([-0.5, 1.0])
results["a3"] = {"cov_rel_err": {}, "kurtosis": {}}
for act in ("erf", "relu"):
    f3 = forward(torch.randn(200_000, 9), torch.tensor(x_pair), act).numpy()                 # three hidden units
    cov_mc, cov_an = np.cov(f3.T), kernel_nngp(x_pair, x_pair, act)
    results["a3"]["cov_rel_err"][act] = float(np.abs(cov_mc - cov_an).max() / np.abs(cov_an).max())
    print(f"{act:>4s}, three hidden units: covariance from draws {cov_mc[0, 0]:.3f} {cov_mc[0, 1]:.3f} {cov_mc[1, 1]:.3f};"
          f" kernel {cov_an[0, 0]:.3f} {cov_an[0, 1]:.3f} {cov_an[1, 1]:.3f}")
print("ReLU, excess kurtosis of f(0.5) over the prior:")
for m in (1, 4, 16, 64):
    fm = torch.cat([forward(torch.randn(50_000, 3 * m), torch.tensor([0.5]), "relu")[:, 0] for _ in range(8)]).numpy()
    # >>> SOLUTION
    kurt = float(np.mean(fm**4) / np.mean(fm**2) ** 2 - 3)
    # === STUB
    #| kurt = ...   # TODO: excess kurtosis of the draws fm (their mean is zero)
    # <<< END
    results["a3"]["kurtosis"][str(m)] = kurt
    print(f"   m = {m:3d}: {kurt:6.2f}   (15 / m = {15 / m:.2f})")
results["a3"]["prior_sd_train"] = float(np.sqrt(np.diag(kernel_nngp(x_np, x_np))).mean())
print(f"erf: prior sd of f, mean over the training inputs, from the kernel: {results['a3']['prior_sd_train']:.3f} (A2 by sampling: {a2['sd_train_prior']:.3f})")

# %% [markdown]
# **Stop and explain.** The covariance of a three-unit network already equals the kernel. What, then, does the infinite-width limit add, and why does the answer matter for a Bayesian who wants the posterior? Where did a prior of this width show up in A2?

# %% [markdown] solution
# **Answer.** The covariance is a second moment of a sum of independent, identically distributed, zero-mean terms, and the factor $1/m$ in the variance of each cancels the number of terms: no limit is needed. What the limit adds is normality, by the central limit theorem; at width $m$ the excess kurtosis is still $15/m$ for ReLU. Normality is what makes the prior a Gaussian process, and only for a Gaussian process is the posterior available by the conditioning formula of Week 2.1. A three-unit network has the same prior covariance and a posterior that no formula gives. The prior standard deviation at the training inputs, about 1.7, is the width the sampled Laplace predictive of A2 returned to.

# %% [markdown]
# ## A4. The tangent kernel, empirical and analytic
#
# The **empirical neural tangent kernel** of a network at weights $\theta$ is the Gram matrix of its Jacobian, $\hat\Theta_\theta(x, x') = J(x;\theta)J(x';\theta)^\top$. At a random initialisation its expectation is, at every width,
#
# $$\Theta(x, x') = K(x, x') + s_v^2\,k_{12}\,\mathbb E\big[\phi'(z)\phi'(z')\big],$$
#
# the first term from the output weights and the second from the hidden weights and biases. Closed forms: ReLU, $\mathbb E[\phi'\phi'] = (\pi - \vartheta)/2\pi$; erf, $\mathbb E[\phi'\phi'] = \dfrac4\pi\big((1 + 2k_{11})(1 + 2k_{22}) - 4k_{12}^2\big)^{-1/2}$.
#
# 1. Write `kernel_ntk` and `empirical_ntk`.
# 2. On nine inputs between $-1.5$ and $1.5$, for widths 16 to 4096 and 20 initialisations each, compute the relative error $\lVert\hat\Theta - \Theta\rVert_F/\lVert\Theta\rVert_F$ (root mean square over the initialisations), and the slope of its logarithm against $\log m$.
# 3. At width 16, average $\hat\Theta$ over 2000 initialisations and compare the average with $\Theta$.

# %%
def kernel_ntk(x, xp, act="erf"):
    """Analytic tangent kernel of the one-hidden-layer network; numpy arrays in, (n, n') out."""
    k11, k22, k12 = kernel_inputs(x, xp)
    # >>> SOLUTION
    if act == "erf":
        dd = 4 / np.pi / np.sqrt((1 + 2 * k11) * (1 + 2 * k22) - 4 * k12**2)
    else:
        dd = (np.pi - np.arccos(np.clip(k12 / np.sqrt(k11 * k22), -1.0, 1.0))) / (2 * np.pi)
    return kernel_nngp(x, xp, act) + S_V**2 * k12 * dd
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def empirical_ntk(theta, x, xp, act="erf"):
    """J(x; theta) J(x'; theta)^T for torch inputs; a stack of weight vectors gives a stack of kernel matrices."""
    # >>> SOLUTION
    return jacobian(theta, x, act) @ jacobian(theta, xp, act).transpose(-1, -2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


WIDTHS = (16, 64, 256, 1024, 4096)
xk_np = np.linspace(-1.5, 1.5, 9)
xk_t = torch.tensor(xk_np)
torch.manual_seed(3)
results["a4"] = {"err": {}, "slope": {}, "err_of_mean_16": {}}
for act in ("relu", "erf"):
    Theta_an = kernel_ntk(xk_np, xk_np, act)
    errs = []
    for m in WIDTHS:
        Theta_emp = empirical_ntk(torch.randn(20, 3 * m), xk_t, xk_t, act).numpy()
        rel = np.sqrt(((Theta_emp - Theta_an) ** 2).sum((1, 2))) / np.linalg.norm(Theta_an)
        errs.append(float(np.sqrt(np.mean(rel**2))))
    # >>> SOLUTION
    slope = float(np.polyfit(np.log(WIDTHS), np.log(errs), 1)[0])
    # === STUB
    #| slope = ...   # TODO: slope of log(error) against log(width)
    # <<< END
    mean_16 = np.mean([empirical_ntk(torch.randn(200, 48), xk_t, xk_t, act).numpy().mean(0) for _ in range(10)], axis=0)
    results["a4"]["err"][act] = {str(m): e for m, e in zip(WIDTHS, errs)}
    results["a4"]["slope"][act] = slope
    results["a4"]["err_of_mean_16"][act] = float(np.linalg.norm(mean_16 - Theta_an) / np.linalg.norm(Theta_an))
    print(f"{act:>4s}: relative error of the empirical NTK at widths {WIDTHS}: " + " ".join(f"{e:.3f}" for e in errs) + f"; slope {slope:.2f}")
    print(f"      width 16, average of 2000 initialisations: relative error {results['a4']['err_of_mean_16'][act]:.3f}")

plt.figure(figsize=(4.5, 3))
for act in ("relu", "erf"):
    plt.loglog(WIDTHS, list(results["a4"]["err"][act].values()), "o-", label=act)
plt.loglog(WIDTHS, 2 / np.sqrt(WIDTHS), "k:", label="slope -1/2")
plt.xlabel("width m"); plt.ylabel("relative error of the empirical NTK"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** Which statement about the tangent kernel at initialisation is exact at every width, and which needs the width? A3 and A4 use different limit theorems: name them. Why is neither a statement about a trained network?

# %% [markdown] solution
# **Answer.** The expectation of the empirical kernel over the initialisation equals $\Theta$ at every width: the average over 2000 networks of width 16 is within about one per cent, while a single such network is off by 40 % (ReLU) or 80 % (erf). What the width buys is concentration: $\hat\Theta$ is an average of $m$ independent terms, one per hidden unit, so its fluctuation falls like $m^{-1/2}$ (the fitted slopes are close to $-0.5$). That is the law of large numbers, applied to a kernel. A3 was the central limit theorem, applied to the function. Both are statements about random weights. A trained network's weights are not random draws from the prior, and its Jacobian is evaluated where training left them; the claim that the kernel there is still $\Theta$ is a third statement, about training, and A5 looks at it.

# %% [markdown]
# ## A5. Training a wide network: how linear is it?
#
# Each network now starts at its own draw $\theta_0 \sim \mathcal N(0, I)$ and is trained on the loss with a pull towards its **initial** weights,
#
# $$\mathcal L(\theta) = \frac{\lVert\mathbf y - \mathbf f(\theta)\rVert^2}{2\sigma^2} + \frac{\lVert\theta - \theta_0\rVert^2}{2} .$$
#
# In the linearised regime this penalty plays the part that stopping early plays for gradient descent: directions the data do not determine stay where the initialisation put them. If the network were its linearisation at $\theta_0$, the minimum would be available in closed form (Week 1.9 with $X = J_0$):
#
# $$f_\text{lin}(x) = f(x;\theta_0) + \hat\Theta_0(x, X)\big(\hat\Theta_0(X, X) + \sigma^2 I\big)^{-1}\big(\mathbf y - \mathbf f(\theta_0)\big) .$$
#
# 1. Write `linearised_fit`.
# 2. For widths 64 to 4096, six networks each: train, then report (i) the squared distance the weights moved, against $\lVert\theta_0\rVert^2 \approx 3m$; (ii) the relative change of the empirical tangent kernel on the training inputs; (iii) the rms difference on the grid between the trained network and `linearised_fit`, relative to the rms change of the function during training; (iv) the GLM standard deviation of A1 computed at the **trained** weights, against the standard deviation of the NTK-GP posterior (kernel $\Theta$, noise $\sigma^2$): rms relative difference over the grid.

# %%
def gp_posterior(K, K_star, K_star_star, y, sigma):
    """Mean and covariance matrix of f at the test inputs for a zero-mean GP (Week 2.1). numpy arrays."""
    # >>> SOLUTION
    A = K_star @ np.linalg.inv(K + sigma**2 * np.eye(len(y)))
    return A @ y, K_star_star - A @ K_star.T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def linearised_fit(theta0, x_star):
    """Minimum of the loss above for the network linearised at theta0, evaluated at x_star (torch)."""
    # >>> SOLUTION
    resid = y_t - forward(theta0, x_t)
    return forward(theta0, x_star) + empirical_ntk(theta0, x_star, x_t) @ torch.linalg.solve(empirical_ntk(theta0, x_t, x_t) + SIGMA**2 * EYE_N, resid)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


Theta_xx, Theta_gx, Theta_gg = kernel_ntk(x_np, x_np), kernel_ntk(grid_np, x_np), kernel_ntk(grid_np, grid_np)
mean_ntk, cov_ntk = gp_posterior(Theta_xx, Theta_gx, Theta_gg, y_np, SIGMA)
sd_ntk = np.sqrt(np.diag(cov_ntk))

LAZY_WIDTHS = (64, 256, 1024, 4096)
torch.manual_seed(4)
results["a5"] = {}
print(f"{'width':>6s}{'moved^2':>9s}{'kernel change':>15s}{'lin. error':>12s}{'GLM sd vs NTK-GP':>18s}{'max gradient':>14s}")
for m in LAZY_WIDTHS:
    rows = []
    for _ in range(6):
        theta0 = torch.randn(3 * m)
        theta_T, g = train(theta0, theta0, y_t)
        T0, TT = empirical_ntk(theta0, x_t, x_t), empirical_ntk(theta_T, x_t, x_t)
        f_T = forward(theta_T, grid_t)
        sd_glm_T = glm_variance_function_space(jacobian(theta_T, x_t), jacobian(theta_T, grid_t), SIGMA).sqrt().numpy()
        rows.append([float(((theta_T - theta0) ** 2).sum()), float(torch.linalg.matrix_norm(TT - T0) / torch.linalg.matrix_norm(T0)),
                     rms(f_T - linearised_fit(theta0, grid_t)) / rms(f_T - forward(theta0, grid_t)),
                     float(np.sqrt(np.mean((sd_glm_T / sd_ntk - 1) ** 2))), g])
    r = np.array(rows)
    results["a5"][str(m)] = dict(moved2=float(r[:, 0].mean()), kernel_change=float(r[:, 1].mean()), lin_err=float(r[:, 2].mean()),
                                 glm_sd_dev=float(r[:, 3].mean()), grad_max=float(r[:, 4].max()))
    print(f"{m:6d}{r[:, 0].mean():9.2f}{r[:, 1].mean():15.4f}{r[:, 2].mean():12.4f}{r[:, 3].mean():18.4f}{r[:, 4].max():14.1e}")
for key in ("kernel_change", "lin_err", "glm_sd_dev"):
    results["a5"]["slope_" + key] = float(np.polyfit(np.log(LAZY_WIDTHS), np.log([results["a5"][str(m)][key] for m in LAZY_WIDTHS]), 1)[0])
print("slopes against log width: kernel change {slope_kernel_change:.2f}, linearisation error {slope_lin_err:.2f}, GLM sd {slope_glm_sd_dev:.2f}".format(**results["a5"]))

# %% [markdown]
# **Stop and explain.** The weights move by a squared distance of a few units while $\lVert\theta_0\rVert^2$ grows like $3m$. Why is a *fixed* movement enough to fit the data at any width, and why does the same movement change the kernel less and less? A1's network moved far from a prior draw ($\lVert\hat\theta\rVert^2$ was about 20 against 150). Which of the two is the regime of the NTK theorems?

# %% [markdown] solution
# **Answer.** The change of the function is $J_0(\theta - \theta_0)$ to first order, and $J_0J_0^\top = \hat\Theta_0$ has entries of order one at every width: $m$ gradients of size $1/\sqrt m$ add up in quadrature to one. A movement of order one in weight norm, spread over all the weights, therefore moves the function by order one. Each single weight moves by order $1/\sqrt m$, each hidden unit's pre-activation changes by as little, and the Jacobian, which depends on the weights through those pre-activations, changes by a relative amount that vanishes with the width. The kernel stays put, the linearised fit becomes the trained network, and the Gauss–Newton posterior at the trained weights becomes the NTK-GP posterior variance. This is the **lazy** regime, and it is the regime of the theorems. The theorems for gradient descent bound these differences by a multiple of $m^{-1/2}$; the slopes observed here, between $-0.5$ and $-0.9$, are numbers for this network and these 20 points, from six networks per width.
#
# The MAP network of A1 is outside it. A penalty towards zero, not towards the initialisation, moves every weight by order one: the units reorganise (features are learned), the tangent kernel at $\hat\theta$ has little to do with $\Theta$, and its GLM band in the gap (0.23) is nearly five times narrower than the NTK-GP's (1.08). The GLM predictive of A1 is still the exact posterior of *its* linearised model. It is not the infinite-width kernel's posterior, and no theorem of this week says it should be.

# %% [markdown]
# ## A6. A deep ensemble against the NTK-GP posterior
#
# Fifty networks of width 1024, independent initialisations, each trained as in A5. In the linearised regime the members are $f_0 + \hat\Theta_0(\cdot, X)(\hat\Theta_0 + \sigma^2I)^{-1}(\mathbf y - \mathbf f_0)$ with $f_0 \sim \mathcal{GP}(0, K)$, so with $A = \Theta_\ast(\Theta + \sigma^2I)^{-1}$ the ensemble should have
#
# $$\text{mean } A\mathbf y, \qquad \text{covariance } K_{\ast\ast} - AK_\ast^\top - K_\ast A^\top + AKA^\top .$$
#
# The mean is the NTK-GP posterior mean. The covariance is not the NTK-GP posterior covariance $\Theta_{\ast\ast} - A\Theta_\ast^\top$.
#
# 1. Compute both covariances on the grid, and the NNGP posterior for reference.
# 2. **Plain ensemble.** Train the 50 members; compare mean and standard deviation with both predictions.
# 3. **Randomised-prior ensemble.** Two changes make each member a sample of the posterior of the linearised model (notes, Result 6). (i) Add to the network a fixed random function that gives the initial function the covariance $\Theta$ instead of $K$: $\delta(x) = J_{w,b}(x;\theta_0)\,\mathbf u$ with $\mathbf u \sim \mathcal N(0, I_{2m})$, the Jacobian with respect to the hidden weights and biases only. (ii) Give each member its own noisy copy of the targets, $\mathbf y + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \sigma^2I)$. Build both and train.
# 4. Score all predictive distributions on the test set: $\mathcal N(\text{mean}, \text{variance} + \sigma^2)$.

# %%
M_WIDE, N_MEMBERS = 1024, 50
K_xx, K_gx, K_gg = kernel_nngp(x_np, x_np), kernel_nngp(grid_np, x_np), kernel_nngp(grid_np, grid_np)
# >>> SOLUTION
A_ntk = Theta_gx @ np.linalg.inv(Theta_xx + SIGMA**2 * np.eye(N))
cov_plain_theory = K_gg - A_ntk @ K_gx.T - K_gx @ A_ntk.T + A_ntk @ K_xx @ A_ntk.T
# === STUB
#| cov_plain_theory = ...   # TODO: covariance of the plain ensemble on the grid in the linearised regime (formula above)
# <<< END
sd_plain_theory = np.sqrt(np.diag(cov_plain_theory))
sd_noise_only = np.sqrt(np.diag(cov_plain_theory + SIGMA**2 * A_ntk @ A_ntk.T))                                     # noisy targets, no added function
sd_function_only = np.sqrt(np.diag(Theta_gg - A_ntk @ Theta_gx.T - Theta_gx @ A_ntk.T + A_ntk @ Theta_xx @ A_ntk.T))  # added function, same targets
mean_nngp, cov_nngp = gp_posterior(K_xx, K_gx, K_gg, y_np, SIGMA)
sd_nngp = np.sqrt(np.diag(cov_nngp))

both_t = torch.cat([grid_t, xte_t])                       # evaluate members on the grid and on the test inputs at once
torch.manual_seed(5)
plain, randomised, grads = [], [], []
t0 = time.time()
for k in range(N_MEMBERS):
    theta0 = torch.randn(3 * M_WIDE)
    theta_T, g1 = train(theta0, theta0, y_t)
    plain.append(forward(theta_T, both_t))
    # >>> SOLUTION
    u = torch.randn(2 * M_WIDE)
    delta_train = jacobian(theta0, x_t)[:, :2 * M_WIDE] @ u
    delta_both = jacobian(theta0, both_t)[:, :2 * M_WIDE] @ u
    targets = y_t + SIGMA * torch.randn(N)
    # === STUB
    #| u = ...             # TODO: N(0, I) of length 2m
    #| delta_train = ...   # TODO: the fixed random function delta at the training inputs
    #| delta_both = ...    # TODO: the same at both_t
    #| targets = ...       # TODO: this member's noisy copy of the targets
    # <<< END
    theta_R, g2 = train(theta0, theta0, targets, extra=delta_train)
    randomised.append(forward(theta_R, both_t) + delta_both)
    grads.append(max(g1, g2))
plain, randomised = torch.stack(plain).numpy(), torch.stack(randomised).numpy()
print(f"trained {2 * N_MEMBERS} networks of width {M_WIDE} in {time.time() - t0:.0f} s; largest gradient component left: {max(grads):.1e}")

n_g = len(grid_np)
i_data = [int(np.argmin(np.abs(grid_np - v))) for v in (-0.65, 0.7)]          # two grid points inside the two groups of data
mean_p, sd_p = plain[:, :n_g].mean(0), plain[:, :n_g].std(0, ddof=1)
mean_r, sd_r = randomised[:, :n_g].mean(0), randomised[:, :n_g].std(0, ddof=1)
Theta_tx = kernel_ntk(xte_np, x_np)
mean_ntk_te, cov_ntk_te = gp_posterior(Theta_xx, Theta_tx, kernel_ntk(xte_np, xte_np), y_np, SIGMA)
K_tx = kernel_nngp(xte_np, x_np)
mean_nngp_te, cov_nngp_te = gp_posterior(K_xx, K_tx, kernel_nngp(xte_np, xte_np), y_np, SIGMA)
results["a6"] = dict(
    grad_max=max(grads),
    sd_gap=dict(ntk=float(sd_ntk[I_GAP]), nngp=float(sd_nngp[I_GAP]), plain_theory=float(sd_plain_theory[I_GAP]), plain=float(sd_p[I_GAP]), randomised=float(sd_r[I_GAP])),
    sd_out=dict(ntk=float(sd_ntk[I_OUT]), nngp=float(sd_nngp[I_OUT]), plain_theory=float(sd_plain_theory[I_OUT]), plain=float(sd_p[I_OUT]), randomised=float(sd_r[I_OUT])),
    sd_data=dict(ntk=float(sd_ntk[i_data].mean()), nngp=float(sd_nngp[i_data].mean()), plain_theory=float(sd_plain_theory[i_data].mean()),
                 plain=float(sd_p[i_data].mean()), randomised=float(sd_r[i_data].mean())),
    mean_gap=dict(ntk=float(mean_ntk[I_GAP]), nngp=float(mean_nngp[I_GAP]), plain=float(mean_p[I_GAP]), randomised=float(mean_r[I_GAP]), truth=float(true_f(0.0))),
    ratio_plain_to_theory=float(np.mean(sd_p / sd_plain_theory)), ratio_plain_to_ntk=float(np.mean(sd_p / sd_ntk)),
    ratio_randomised_to_ntk=float(np.mean(sd_r / sd_ntk)),
    partial_theory=dict(noise_only=[float(sd_noise_only[I_GAP]), float(sd_noise_only[I_OUT]), float(sd_noise_only[i_data].mean())],
                        function_only=[float(sd_function_only[I_GAP]), float(sd_function_only[I_OUT]), float(sd_function_only[i_data].mean())]),
    z_mean_plain=float(np.sqrt(np.mean(((mean_p - mean_ntk) / (sd_plain_theory / np.sqrt(N_MEMBERS))) ** 2))),
    z_mean_randomised=float(np.sqrt(np.mean(((mean_r - mean_ntk) / (sd_ntk / np.sqrt(N_MEMBERS))) ** 2))),
    log_score=dict(ntk=log_score_normal(mean_ntk_te, np.diag(cov_ntk_te) + SIGMA**2, yte_np),
                   nngp=log_score_normal(mean_nngp_te, np.diag(cov_nngp_te) + SIGMA**2, yte_np),
                   plain=log_score_normal(plain[:, n_g:].mean(0), plain[:, n_g:].var(0, ddof=1) + SIGMA**2, yte_np),
                   randomised=log_score_normal(randomised[:, n_g:].mean(0), randomised[:, n_g:].var(0, ddof=1) + SIGMA**2, yte_np),
                   glm_small=a2["log_score_glm"]))
a6 = results["a6"]
print(f"{'sd of f':22s}{'NTK-GP':>9s}{'NNGP':>9s}{'plain, theory':>15s}{'plain':>9s}{'randomised':>12s}")
for label, key in (("x = 0 (gap)", "sd_gap"), ("x = 2 (outside)", "sd_out"), ("inside the data", "sd_data")):
    d = a6[key]
    print(f"{label:22s}{d['ntk']:9.3f}{d['nngp']:9.3f}{d['plain_theory']:15.3f}{d['plain']:9.3f}{d['randomised']:12.3f}")
print("theory for one change at a time (gap, outside, inside the data): noisy targets only " + " ".join(f"{v:.3f}" for v in a6["partial_theory"]["noise_only"])
      + "; added function only " + " ".join(f"{v:.3f}" for v in a6["partial_theory"]["function_only"]))
print(f"mean at x = 0: NTK-GP {a6['mean_gap']['ntk']:+.3f}, plain {a6['mean_gap']['plain']:+.3f}, randomised {a6['mean_gap']['randomised']:+.3f}, NNGP {a6['mean_gap']['nngp']:+.3f}; truth {a6['mean_gap']['truth']:+.3f}")
print(f"sd ratios averaged over the grid: plain / its theory {a6['ratio_plain_to_theory']:.3f}; plain / NTK-GP {a6['ratio_plain_to_ntk']:.3f}; randomised / NTK-GP {a6['ratio_randomised_to_ntk']:.3f}")
print(f"ensemble mean minus NTK-GP mean in standard errors (rms over the grid): plain {a6['z_mean_plain']:.2f}, randomised {a6['z_mean_randomised']:.2f}")
print("log score on the test set: " + ", ".join(f"{k} {v:.3f}" for k, v in a6["log_score"].items()))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, (mean, sd, title) in zip(axes, ((mean_p, sd_p, "plain ensemble"), (mean_r, sd_r, "randomised-prior ensemble"))):
    ax.fill_between(grid_np, mean_ntk - 2 * sd_ntk, mean_ntk + 2 * sd_ntk, alpha=0.2, color="k", label="NTK-GP, 2 sd")
    ax.fill_between(grid_np, mean - 2 * sd, mean + 2 * sd, alpha=0.4, label="ensemble, 2 sd")
    ax.plot(grid_np, mean)
    ax.plot(x_np, y_np, "k.", ms=4)
    ax.set_title(title, fontsize=10); ax.set_xlabel("x"); ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylim(-6, 6)
plt.show()

# %% [markdown]
# **Stop and explain.** (a) The plain ensemble's members agree with each other inside the data far better than the noise of 0.2 allows anyone to know the function there. Why do they agree, and what does their spread measure? (b) Which of the two changes repairs the spread inside the data, and which the spread in the gap? (c) Four distributions were offered for $f(0)$: NNGP, NTK-GP, the plain ensemble, and the GLM band of the small network in A1. Their widths differ by a factor of nearly five. Which is right?

# %% [markdown] solution
# **Answer.** (a) Every member was given the same twenty numbers, noise included, and fitted them. At the training inputs a member is $\mathbf y$-dependent part plus $\sigma^2(\Theta + \sigma^2I)^{-1}\mathbf f_0$: the initial function, damped by the factor by which the data dominate the penalty. The spread measures how much of the initialisation survives training. It does not measure how well twenty noisy points determine the function: the members share the noise realisation, so the noise's contribution to the error is common to all of them and invisible in their disagreement (the common and differential errors of Week 1.6, again).
#
# (b) The noisy copies of the targets repair the spread inside the data: each member now fits a different realisation of what the data could have been. With that change alone the formulas give 0.117 inside the data (NTK-GP: 0.125) and still only 0.72 at $x = 2$ (2.25). The added function repairs the gap and the extrapolation: the plain network's initial function has covariance $K$, the output-layer part of $\Theta$ only, while training moves all layers and the posterior of the linearised model has prior covariance $\Theta$. With that change alone: 1.01 in the gap and 2.15 outside, and 0.045 inside the data.
#
# (c) Each is right for its own prior, and the priors differ. NNGP is the posterior of the infinitely wide network under the prior on the weights. NTK-GP is the posterior of the infinitely wide *linearised* network, a linear model in the tangent features, which has a different and wider prior, $\Theta \succeq K$. The plain ensemble is the posterior of no model. The GLM band of A1 is the posterior of a linear model in the tangent features of one trained 50-unit network, which have adapted to the data. "The epistemic uncertainty at $x = 0$" is not a property of the data; it is a property of data and prior, and every method of Part H carries a prior, stated or not. The test-set scores favour the small network's GLM band here because its learned features suit this function, not because its derivation is more Bayesian.

# %% [markdown]
# ## Part B — The same with `torch.func`, for any network
#
# **Library, about 1 h.** The hand-written Jacobian does not scale beyond one layer. `torch.func` gives per-example Jacobians of any module: `functional_call(model, params, x)` evaluates the module with the weights passed as an argument, `jacrev` differentiates with respect to them, and `vmap` maps over the inputs.
#
# 1. Check `torch.func.jacrev` on the network of Part A against your `jacobian`.
# 2. Write `jacobian_func` for a `torch.nn.Module` with a scalar output: an $(N, P)$ matrix, the weights flattened in the order of `named_parameters()`.
# 3. A two-hidden-layer tanh network in PyTorch's **standard** parametrisation, 32 units per layer, prior $\mathcal N(0, a^{-1}I)$ with $a = 1$ on all weights and biases, trained as such networks are in practice: Adam, 2000 steps. Compute the GLM predictive in function space (nothing of size $P \times P$ is formed), and draw weights from the Gauss–Newton posterior without forming $\Sigma$ (the function `sample_weights` below uses the identity of Result 6 of the notes). Repeat the comparison of A2.
# 4. Adam does not stop at a stationary point. Compute the function-space shift $J_\ast(\mathbf m_\text{lin} - \hat\theta) = -J_\ast\Sigma\,\mathbf g$ of the linearised model's posterior mean, relative to the GLM standard deviation.

# %%
from torch.func import functional_call, jacrev, vmap

jac_func_small = jacrev(lambda th: forward(th, x_t))(theta_hat)
print(f"torch.func.jacrev against the Jacobian by hand, Part A network: largest difference {float((jac_func_small - J).abs().max()):.1e}")


def jacobian_func(model, params, x):
    """(N, P) Jacobian of a scalar-output module with respect to the dict `params`, for inputs x of shape (N,)."""
    # >>> SOLUTION
    def f_single(p, xi):
        return functional_call(model, p, (xi.reshape(1, 1),)).squeeze()

    per_parameter = vmap(jacrev(f_single), in_dims=(None, 0))(params, x)
    return torch.cat([per_parameter[name].reshape(len(x), -1) for name in params], dim=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def sample_weights(J, a, sigma, n_draws):
    """Draws from N(0, (a I + J^T J / sigma^2)^-1) with N x N algebra only.

    Draw delta0 from the prior and noise eps, then correct: delta = delta0 - J^T (K + sigma^2 I)^-1 (J delta0 + eps) / a.
    """
    delta0 = torch.randn(n_draws, J.shape[1]) / np.sqrt(a)
    eps = sigma * torch.randn(n_draws, J.shape[0])
    Ky = J @ J.T / a + sigma**2 * torch.eye(J.shape[0])
    return delta0 - torch.linalg.solve(Ky, (delta0 @ J.T + eps).T).T @ J / a


A_PRIOR = 1.0
torch.manual_seed(6)
model = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))


def neg_log_posterior(net):
    return ((y_t - net(x_t[:, None]).squeeze(-1)) ** 2).sum() / (2 * SIGMA**2) + 0.5 * A_PRIOR * sum((p**2).sum() for p in net.parameters())


opt = torch.optim.Adam(model.parameters(), lr=0.01)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000)
for step in range(2000):
    opt.zero_grad()
    neg_log_posterior(model).backward()
    opt.step()
    schedule.step()
opt.zero_grad()
neg_log_posterior(model).backward()
grad_b = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
params = {name: p.detach() for name, p in model.named_parameters()}
theta_b = torch.cat([p.reshape(-1) for p in params.values()])
P_B = theta_b.numel()


def call_flat(vec, x):
    """The module evaluated with a flat weight vector."""
    out, i = {}, 0
    for name, p in params.items():
        out[name] = vec[i:i + p.numel()].reshape(p.shape)
        i += p.numel()
    return functional_call(model, out, (x[:, None],)).squeeze(-1)


Jb, Jb_grid, Jb_te = jacobian_func(model, params, x_t), jacobian_func(model, params, grid_t), jacobian_func(model, params, xte_t)
with torch.no_grad():
    fb_hat, fb_te = call_flat(theta_b, x_t), call_flat(theta_b, xte_t)
# >>> SOLUTION
var_b_grid = glm_variance_function_space(Jb, Jb_grid, SIGMA, A_PRIOR)
var_b_te = glm_variance_function_space(Jb, Jb_te, SIGMA, A_PRIOR)
var_b_train = glm_variance_function_space(Jb, Jb, SIGMA, A_PRIOR)
Ky_b = Jb @ Jb.T / A_PRIOR + SIGMA**2 * EYE_N
Sigma_g = grad_b / A_PRIOR - Jb.T @ torch.linalg.solve(Ky_b, Jb @ grad_b) / A_PRIOR**2        # Sigma g by the Woodbury identity
shift_over_sd = float(((Jb_grid @ Sigma_g).abs() / var_b_grid.sqrt()).max())
# === STUB
#| var_b_grid = ...      # TODO: GLM variance of f on the grid, at the test inputs and at the training inputs (function space, prior precision A_PRIOR)
#| var_b_te = ...
#| var_b_train = ...
#| shift_over_sd = ...   # TODO: largest |J* Sigma g| / GLM sd over the grid; Sigma g = g/a - J^T (K + sigma^2 I)^-1 J g / a^2 with K = J J^T / a
# <<< END
torch.manual_seed(7)
delta_b = sample_weights(Jb, A_PRIOR, SIGMA, 1000)
sd_lin_check = float((delta_b @ Jb.T).std(0).mean())
with torch.no_grad():
    f_b_nl_train = torch.stack([call_flat(theta_b + d, x_t) for d in delta_b])
    f_b_nl_te = torch.stack([call_flat(theta_b + d, xte_t) for d in delta_b])
results["b"] = dict(
    jac_err_small=float((jac_func_small - J).abs().max()), P=P_B, mean_square_weight=float((theta_b**2).mean()), grad_norm=float(grad_b.norm()), rmse_map=rms(fb_hat - y_t),
    gamma=float(torch.trace(Jb @ Jb.T / A_PRIOR @ torch.linalg.inv(Ky_b))), shift_over_sd=shift_over_sd,
    sd_train_glm=float(var_b_train.sqrt().mean()), sd_train_glm_from_draws=sd_lin_check, sd_train_sampled=float(f_b_nl_train.std(0).mean()),
    rmse_train_sampled=rms(f_b_nl_train.mean(0) - y_t), sd_gap=float(var_b_grid[I_GAP].sqrt()), sd_out=float(var_b_grid[I_OUT].sqrt()),
    log_score_glm=log_score_normal(fb_te.numpy(), var_b_te.numpy() + SIGMA**2, yte_np),
    log_score_sampled=float(np.mean(np.log(np.mean(stats.norm.pdf(yte_np[None, :], f_b_nl_te.numpy(), SIGMA), axis=0)))))
b = results["b"]
print(f"two hidden layers, P = {P_B}: gradient norm after Adam {b['grad_norm']:.2e}; rmse of the fit {b['rmse_map']:.3f}; gamma = {b['gamma']:.2f}; mean square of the trained weights {b['mean_square_weight']:.4f}")
print(f"shift of the linearised posterior mean, largest over the grid, in GLM standard deviations: {b['shift_over_sd']:.3f}")
print(f"GLM sd of f: training inputs {b['sd_train_glm']:.3f} (from the weight draws: {b['sd_train_glm_from_draws']:.3f}); x = 0: {b['sd_gap']:.3f}; x = 2: {b['sd_out']:.3f}")
print(f"sampled weights through the network: sd at the training inputs {b['sd_train_sampled']:.2f}; rmse of the mean {b['rmse_train_sampled']:.3f}")
print(f"log score on the test set: GLM {b['log_score_glm']:.3f}, sampled {b['log_score_sampled']:.3f}")

# %% [markdown]
# **Stop and explain.** (a) The network has over a thousand weights and the calculation never formed a matrix larger than $20 \times 20$. Which identity made that possible, and when does it stop helping? (b) The sampled predictive is worse here than in A2, although prior precision and data are the same. Why? (c) What does the shift tell you, and what would you do if it were of order one?

# %% [markdown] solution
# **Answer.** (a) The identity of Week 2.1, Result 1: a linear model with a normal prior on its weights is a Gaussian process with kernel $\boldsymbol\phi^\top V_0\boldsymbol\phi'$; here $\boldsymbol\phi = J(x)^\top$ and $V_0 = a^{-1}I$. The cost moves from $P^3$ to $N^3$ (times the number of outputs cubed for a network with several outputs). It stops helping when $N$ is large; then the weight-space form with a structured approximation of $J^\top J$, or a subset of the data, is used.
#
# (b) In the standard parametrisation a prior variance of 1 per weight is far wider than the weights of a trained network of this size: their mean square is 0.014, and the output is a sum of 32 terms without a factor $1/\sqrt m$. Draws with unit variance in over a thousand undetermined directions put the network in a different part of weight space altogether. The linearised predictive only uses the prior variance through the kernel at $\hat\theta$ and stays sensible. The parametrisation decides what "$a = 1$" means; in Part A it meant the NNGP prior.
#
# (c) It measures how far $\hat\theta$ is from a stationary point, in the units that matter: the predictive's own width. Here it is a few per cent of a standard deviation, so the convention "mean $f(x;\hat\theta)$, covariance from the Gauss–Newton matrix" costs nothing. Of order one it would mean that the reported mean and the reported covariance belong to different models: train longer, or report the linearised model's own mean $f(x;\hat\theta) - J_\ast\Sigma\mathbf g$.

# %% [markdown]
# ## Save the results

# %%
results["runtime_s"] = float(time.time() - T_START)
print(f"runtime {results['runtime_s']:.0f} s")
save_results(results)
