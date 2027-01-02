# %% [markdown]
# # Lab 3.10 — A flow-matching model whose density can be checked
#
# **Practice, 6 h.** Everything is written from scratch in torch. A1: the target, a two-mode posterior of fluorescence and reflectance that is known in closed form. A2: denoising against explicit score matching, as numbers. A3: the reverse SDE and the probability-flow ODE with an exact score. A4: a flow-matching model, its loss floor, and its density from the ODE against the known density. A5: the failure, mass between the modes, its lower bound, and a repair. A6: the conditional model and simulation-based calibration (SBC).
#
# **What is assumed here.** The data are synthetic. The scene is a linear-Gaussian teaching model built from the shade formula of Week 1.8 with its illustrative values. It was chosen because its posterior is exact, so that every learned object can be marked. Nothing in this lab is a statement about a real instrument.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.10` marks it.

# %%
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.manual_seed(310)
rng = np.random.default_rng(310)
np.set_printoptions(precision=4, suppress=True)
results = {}
T_START = time.process_time()
F64 = torch.float64

# %% [markdown]
# ## A1. The target: a block that is sunlit or half shaded
#
# The unknown is $x = (F, r)$, fluorescence and reflectance of a block of pixels. The measurement is $y = (\hat F, \hat a)$: the FLD retrieval made with the band depth $d$ of the reference, and the apparent reflectance $\hat a = \pi(L_\text{out} - \hat F)/E_\text{out}$. A latent class $c$, which nobody records, says whether the block is fully sunlit ($c = 0$) or half shaded ($c = 1$, sunlit fraction $s = 0.5$).
#
# With diffuse share $q = 0.15$ and depth difference $\Delta = 0.035$ (the illustrative values of Week 1.8), a block with sunlit fraction $s$ receives the fraction $e = s(1 - q) + q$ of the irradiance, and the retrieval is biased by $\kappa r$ with $\kappa = (1 - s)\,q(1 - q)\,\Delta\,E_\text{out}/(\pi(1 - d))$. Hence, exactly,
#
# $$\hat F = F + \kappa_c\,r + \text{noise}, \qquad \hat a = e'_c\,r + \text{noise}, \qquad e'_c = e_c - \pi\kappa_c/E_\text{out},$$
#
# so $y = K_cx + \epsilon$ with $\epsilon \sim \mathcal N(0, S_\epsilon)$. Assumed: $u(\hat F) = 0.13$, $u(\hat a) = 0.008$, prior $F \sim \mathcal N(1.5, 0.5^2)$, $r \sim \mathcal N(0.35, 0.06^2)$, $P(c = 1) = 0.4$.
#
# Given the class, the posterior is the linear-Gaussian one of Week 2.4. Without it, the posterior is a mixture of two normals whose weights are $P(c \mid y) \propto P(c)\,p(y \mid c)$.
#
# Write `posterior`. It must accept a batch of measurements, shape `(n, 2)`.

# %%
E_OUT, D_BAND, Q_DIF, DELTA = 1200.0, 0.40, 0.15, 0.035
S_LIT = np.array([1.0, 0.5])
P_CLASS = np.array([0.6, 0.4])
KAPPA = (1 - S_LIT) * Q_DIF * (1 - Q_DIF) * DELTA * E_OUT / (np.pi * (1 - D_BAND))
E_EFF = S_LIT * (1 - Q_DIF) + Q_DIF - np.pi * KAPPA / E_OUT
K = np.stack([np.array([[1.0, k], [0.0, e]]) for k, e in zip(KAPPA, E_EFF)])
X_A, S_A = np.array([1.5, 0.35]), np.diag([0.5**2, 0.06**2])
S_EPS = np.diag([0.13**2, 0.008**2])


def simulate(n, rng):
    """n draws from the joint distribution: x = (F, r), y = (F_hat, a_hat), class."""
    c = (rng.random(n) < P_CLASS[1]).astype(int)
    x = X_A + rng.standard_normal((n, 2)) * np.sqrt(np.diag(S_A))
    y = np.einsum("nij,nj->ni", K[c], x) + rng.standard_normal((n, 2)) * np.sqrt(np.diag(S_EPS))
    return x, y, c


def posterior(y):
    """Weights (n, 2), means (n, 2, 2) [n, class, component] and covariances (2, 2, 2) of p(x | y)."""
    # >>> SOLUTION
    y = np.atleast_2d(y)
    logw, means, covs = [], [], []
    for c in range(2):
        S_y = K[c] @ S_A @ K[c].T + S_EPS
        G = S_A @ K[c].T @ np.linalg.inv(S_y)
        innov = y - K[c] @ X_A
        means.append(X_A + innov @ G.T)
        covs.append(S_A - G @ K[c] @ S_A)
        logw.append(np.log(P_CLASS[c]) + stats.multivariate_normal(np.zeros(2), S_y).logpdf(innov).reshape(-1))
    logw = np.stack(logw, axis=1)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True), np.stack(means, axis=1), np.stack(covs)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def sample_posterior(y, n, rng):
    """n exact draws for each row of y: shape (len(y), n, 2)."""
    w, m, C = posterior(y)
    chol = np.linalg.cholesky(C)
    c = (rng.random((len(w), n)) > w[:, :1]).astype(int)
    return np.take_along_axis(m, c[..., None], axis=1) + np.einsum("...ij,...j->...i", chol[c], rng.standard_normal((len(w), n, 2)))


Y_O = np.array([1.50, 0.25])                         # the observation used throughout
w_o, m_o, C_o = (a[0] if i < 2 else a for i, a in enumerate(posterior(Y_O)))
x_o = sample_posterior(Y_O, 200_000, rng)[0]
# check of the closed form against the simulator: runs that land close to the observation (rejection ABC, Week 2.6)
xs, ys, cs = simulate(4_000_000, rng)
near = np.all(np.abs(ys - Y_O) < np.array([0.05, 0.003]), axis=1)
results["a1"] = dict(kappa=float(KAPPA[1]), e_eff=float(E_EFF[1]), w=w_o.tolist(), m=m_o.tolist(),
                     sd=[np.sqrt(np.diag(c)).tolist() for c in C_o], mean=x_o.mean(0).tolist(), sd_total=x_o.std(0).tolist(),
                     abc_n=int(near.sum()), abc_w0=float((cs[near] == 0).mean()), abc_mean=xs[near].mean(0).tolist())
del xs, ys, cs
for c, name in enumerate(("sunlit", "half shaded")):
    print(f"{name:>12s}: weight {w_o[c]:.3f}, F = {m_o[c, 0]:.3f} +- {np.sqrt(C_o[c, 0, 0]):.3f}, r = {m_o[c, 1]:.4f} +- {np.sqrt(C_o[c, 1, 1]):.4f}")
print(f"whole posterior: F = {x_o[:, 0].mean():.3f} +- {x_o[:, 0].std():.3f}, r = {x_o[:, 1].mean():.3f} +- {x_o[:, 1].std():.3f}")
print(f"simulator check ({near.sum()} runs near y_o): weight of sunlit {results['a1']['abc_w0']:.3f}, mean {np.round(results['a1']['abc_mean'], 4)}")

# %% [markdown]
# **Working units.** All learning happens in the standardised coordinates $(x - \mu)/\varsigma$, with $\mu$ and $\varsigma$ the mean and standard deviations of the target. A density in physical units is the standardised one divided by $\varsigma_F\varsigma_r$ (change of variables for a linear map).
#
# The next cell is given. `Mixture` holds a Gaussian mixture and returns, for the path $x = \alpha z + \sigma\varepsilon$ with $z$ from the mixture, the exact density, score and conditional expectations. The path of a Gaussian mixture is a Gaussian mixture, which is why everything here has a closed form.

# %%
class Mixture:
    """Gaussian mixture in torch (double precision) with the exact marginals of x = alpha z + sigma eps."""

    def __init__(self, w, m, C):
        self.w, self.m, self.C = (torch.as_tensor(np.asarray(a), dtype=F64) for a in (w, m, C))

    def sample(self, n, gen=None):
        c = torch.multinomial(self.w, n, replacement=True, generator=gen)
        eps = torch.randn(n, 2, dtype=F64, generator=gen)
        return self.m[c] + torch.einsum("nij,nj->ni", torch.linalg.cholesky(self.C)[c], eps)

    def _parts(self, x, alpha, sigma):
        V = alpha**2 * self.C + sigma**2 * torch.eye(2, dtype=F64)
        Vinv = torch.linalg.inv(V)
        diff = x[:, None, :] - alpha * self.m                       # (n, class, 2)
        sol = torch.einsum("cij,ncj->nci", Vinv, diff)              # V^-1 (x - alpha m)
        logp = torch.log(self.w) - 0.5 * (diff * sol).sum(-1) - 0.5 * torch.logdet(V) - np.log(2 * np.pi)
        return logp, sol

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        return torch.logsumexp(self._parts(x, alpha, sigma)[0], dim=1)

    def score(self, x, alpha=1.0, sigma=0.0):
        logp, sol = self._parts(x, alpha, sigma)
        return -(torch.softmax(logp, 1)[..., None] * sol).sum(1)

    def mean_data_and_noise(self, x, alpha, sigma):
        """E[z | x] and E[eps | x] on the path x = alpha z + sigma eps."""
        logp, sol = self._parts(x, alpha, sigma)
        resp = torch.softmax(logp, 1)[..., None]
        z = self.m + alpha * torch.einsum("cij,ncj->nci", self.C, sol)
        return (resp * z).sum(1), (resp * sigma * sol).sum(1)


MU, SCL = (w_o @ m_o), np.sqrt(w_o @ (np.stack([np.diag(c) for c in C_o]) + m_o**2) - (w_o @ m_o) ** 2)
target = Mixture(w_o, (m_o - MU) / SCL, C_o / np.outer(SCL, SCL))
to_phys = lambda x: np.asarray(x) * SCL + MU
print(f"standardisation: mean {MU}, scale {SCL}")
print("within-mode standard deviations in working units:", torch.sqrt(torch.diagonal(target.C, dim1=1, dim2=2)).numpy().round(3).tolist())

# %% [markdown]
# ## A2. Explicit and denoising score matching
#
# Blur the target: $\tilde x = z + \sigma\varepsilon$ with $\sigma = 0.3$. For any candidate score $s(\tilde x)$,
#
# $$J_\text{E}(s) = \tfrac12\mathbb E\lVert s(\tilde x) - \nabla\log p_\sigma(\tilde x)\rVert^2, \qquad J_\text{D}(s) = \tfrac12\mathbb E\lVert s(\tilde x) + \varepsilon/\sigma\rVert^2 .$$
#
# $J_\text{E}$ needs the unknown density; $J_\text{D}$ needs only the noise you added. Write both, as averages over the same draws, and evaluate them for four candidates. What should $J_\text{D} - J_\text{E}$ do?

# %%
SIG = 0.3
gen = torch.Generator().manual_seed(1)
z = target.sample(400_000, gen)
eps = torch.randn(z.shape, dtype=F64, generator=gen)
xt = z + SIG * eps


def esm_dsm(score_fn):
    """Explicit and denoising score-matching losses of score_fn on the draws xt = z + SIG eps."""
    # >>> SOLUTION
    s = score_fn(xt)
    return (0.5 * ((s - target.score(xt, 1.0, SIG)) ** 2).sum(1).mean().item(),
            0.5 * ((s + eps / SIG) ** 2).sum(1).mean().item())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


one_normal = Mixture([1.0], [[0.0, 0.0]], [np.cov(target.sample(200_000, gen).numpy().T)])
candidates = {"exact score": lambda x: target.score(x, 1.0, SIG), "0.8 x exact": lambda x: 0.8 * target.score(x, 1.0, SIG),
              "single normal": lambda x: one_normal.score(x, 1.0, SIG), "zero": lambda x: torch.zeros_like(x)}
# the constant predicted by the notes: half the mean conditional variance of the regression target -eps/sigma
const = 0.5 * ((eps / SIG + target.score(xt, 1.0, SIG)) ** 2).sum(1).mean().item()
results["a2"] = dict(const=const, rows={})
print(f"{'candidate':>14s} {'explicit':>9s} {'denoising':>10s} {'difference':>11s}")
for name, fn in candidates.items():
    je, jd = esm_dsm(fn)
    results["a2"]["rows"][name] = [je, jd]
    print(f"{name:>14s} {je:9.4f} {jd:10.4f} {jd - je:11.4f}")

# %% [markdown]
# **Stop and explain.** (1) The best possible denoising loss is not zero. What is it, and what would a loss curve that flattens at that value tell you? (2) The differences agree to about two decimals and not exactly. Why?

# %% [markdown] solution
# **Answer.** (1) It is the constant of the derivation, $\tfrac12\mathbb E\operatorname{tr}\mathrm{Cov}[\varepsilon/\sigma \mid \tilde x]$: many pairs $(z, \varepsilon)$ lead to the same $\tilde x$, and no function of $\tilde x$ can tell them apart. A loss that flattens there is at the optimum; the raw value of the loss says nothing about the quality of the score unless the constant is known. In real problems it is not known. (2) The cross term $\mathbb E\langle s, \nabla\log p_\sigma\rangle = -\mathbb E\langle s, \varepsilon/\sigma\rangle$ is an identity of expectations; here both are averages over the same 400 000 draws, and the residual is Monte Carlo error.

# %% [markdown]
# ## A3. Forward SDE, reverse SDE, probability-flow ODE
#
# Diffusion time $\tau$ runs from data ($\tau = 0$) to noise ($\tau = 1$). The variance-preserving SDE is
#
# $$dx = -\tfrac12\beta(\tau)x\,d\tau + \sqrt{\beta(\tau)}\,dw, \qquad \beta(\tau) = 0.1 + 19.9\,\tau,$$
#
# with $\alpha_\tau = \exp(-\tfrac12\int_0^\tau\beta)$, $\sigma_\tau^2 = 1 - \alpha_\tau^2$. The notes derive a family of samplers that go backwards, one for each $\lambda \ge 0$: for a step $h$ from $\tau$ to $\tau - h$,
#
# $$x \leftarrow x - h\Big[f(x, \tau) - \tfrac{1 + \lambda^2}{2}\beta\,s(x, \tau)\Big] + \lambda\sqrt{\beta h}\;\xi, \qquad \xi \sim \mathcal N(0, I).$$
#
# $\lambda = 1$ is the reverse SDE, $\lambda = 0$ the probability-flow ODE (here with an Euler step). Write one step. The score is exact in this part, so every error is the sampler's. Then the score is made 20 % too small, to see what the theorem was protecting.

# %%
beta = lambda tau: 0.1 + 19.9 * tau
alpha_vp = lambda tau: float(np.exp(-0.5 * (0.1 * tau + 9.95 * tau**2)))
SPLIT_R = 0.335                                        # between the modes: below it the block is called sunlit


def reverse_step(x, tau, h, score, lam, gen):
    """One step of the sampler of strength lam from tau to tau - h; score is the value s(x, tau)."""
    # >>> SOLUTION
    b = beta(tau)
    drift = -0.5 * b * x - 0.5 * (1 + lam**2) * b * score
    noise = lam * np.sqrt(b * h) * torch.randn(x.shape, dtype=F64, generator=gen)
    return x - h * drift + noise
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def sample_reverse(n, steps, lam, factor=1.0, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x, h = torch.randn(n, 2, dtype=F64, generator=gen), 1.0 / steps
    for i in range(steps):
        tau = 1.0 - i * h
        a = alpha_vp(tau)
        x = reverse_step(x, tau, h, factor * target.score(x, a, np.sqrt(1 - a**2)), lam, gen)
    return to_phys(x.numpy())


def mixture_cdf_F(v):
    return sum(w_o[c] * stats.norm.cdf(v, m_o[c, 0], np.sqrt(C_o[c, 0, 0])) for c in range(2))


def summary(x):
    """Weight of the sunlit mode, sd of r inside it relative to the exact one, KS distance of F from the exact marginal."""
    lit = x[:, 1] < SPLIT_R
    return dict(w_lit=float(lit.mean()), sd_ratio=float(x[lit, 1].std() / np.sqrt(C_o[0, 1, 1])), ks_F=float(stats.kstest(x[:, 0], mixture_cdf_F).statistic))


N_A3 = 20_000
results["a3"] = dict(exact={}, scaled={}, ks_crit=float(1.358 / np.sqrt(N_A3)))
print(f"exact: weight {w_o[0]:.3f}, sd ratio 1; 5 % critical value of the KS distance with {N_A3} draws: {results['a3']['ks_crit']:.4f}")
for factor, key, grid in ((1.0, "exact", (25, 100, 400)), (0.8, "scaled", (400,))):
    for steps in grid:
        for lam in (0.0, 1.0):
            row = summary(sample_reverse(N_A3, steps, lam, factor, seed=steps + int(lam)))
            results["a3"][key][f"{steps}_{lam:.0f}"] = row
            print(f"score x {factor:.1f}, {steps:4d} steps, {'SDE' if lam else 'ODE'}: weight {row['w_lit']:.3f}, sd ratio {row['sd_ratio']:.3f}, KS {row['ks_F']:.4f}")

# %% [markdown]
# **Stop and explain.** (1) With the exact score and enough steps the two samplers agree, although one is random and the other is not. Agree in what? (2) With the score 20 % too small they no longer agree with each other. Which step of the derivation fails?

# %% [markdown] solution
# **Answer.** (1) In the distribution at each time. A single path of the ODE is smooth and fixed by its starting point; a path of the SDE is rough, and its end point is nearly independent of its start. The Fokker–Planck equation sees only the marginal densities, and the two share it. Coarse steps break the agreement, and the two samplers have different discretisation errors. (2) The equivalence replaces $\tfrac12\beta\nabla^2p$ by the divergence of $\tfrac12\beta\,p\,\nabla\log p$, which needs $s$ to be the gradient of the log of *the density the sampler currently has*. With a wrong score each $\lambda$ solves a different Fokker–Planck equation. Here the ODE widens the narrow mode by a factor of 3.6 and the SDE by 1.3. Problem P5 computes the same effect in closed form for normal data: the error of the ODE accumulates along the whole path, while the SDE relaxes towards a fixed point. Agreement of the two samplers is a cheap test of a learned score, necessary and not sufficient.

# %% [markdown]
# ## A4. Flow matching from scratch
#
# Flow time $t$ runs the other way: noise at $t = 0$, data at $t = 1$. With $x_t = tz + (1 - t)\varepsilon$ the conditional velocity is $z - \varepsilon$, and the loss is
#
# $$\mathcal L_\text{CFM}(\phi) = \mathbb E_{t, z, \varepsilon}\big\lVert v_\phi(x_t, t) - (z - \varepsilon)\big\rVert^2 .$$
#
# Write `cfm_loss`. `cond` is an optional batch of conditioning values, passed to the network unchanged; it is used in A6. Training pairs are drawn afresh at every step, so there is no overfitting and every error is one of capacity or of training length. Two networks are trained: a *small* one, stopped early, and a *large* one.

# %%
class Velocity(torch.nn.Module):
    """Multilayer perceptron v(x, t, cond); time enters through a few sinusoids."""

    def __init__(self, width, n_cond=0):
        super().__init__()
        layers, n_in = [], 2 + 5 + n_cond
        for _ in range(3):
            layers += [torch.nn.Linear(n_in, width), torch.nn.SiLU()]
            n_in = width
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 2))

    def forward(self, x, t, cond=None):
        t = t.expand(len(x), 1)
        feats = [x, t, torch.sin(np.pi * t), torch.cos(np.pi * t), torch.sin(2 * np.pi * t), torch.cos(2 * np.pi * t)]
        return self.net(torch.cat(feats + ([] if cond is None else [cond]), dim=1))


def cfm_loss(net, z, cond=None):
    """Conditional flow-matching loss on one batch of data z (fresh t and eps)."""
    # >>> SOLUTION
    t, eps = torch.rand(len(z), 1), torch.randn_like(z)
    return ((net(t * z + (1 - t) * eps, t, cond) - (z - eps)) ** 2).sum(1).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def train(net, batch_fn, steps, lr=2e-3):
    """Adam with a cosine schedule; returns an exponential moving average of the weights. batch_fn() -> (z, cond)."""
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    avg = copy.deepcopy(net)
    for i in range(steps):
        loss = cfm_loss(net, *batch_fn())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        decay = min(0.995, (i + 1) / (i + 10))
        with torch.no_grad():
            for p, q in zip(avg.parameters(), net.parameters()):
                p.lerp_(q, 1 - decay)
    return avg.requires_grad_(False)


def batch_target(n=1024):
    return target.sample(n).float(), None


models = {}
for name, width, steps in (("small", 32, 600), ("large", 128, 4000)):
    torch.manual_seed(310)
    models[name] = train(Velocity(width), batch_target, steps)
    print(f"{name}: {sum(p.numel() for p in models[name].parameters())} weights, {steps} steps")

# %% [markdown]
# **The loss floor.** The notes show $\mathcal L_\text{CFM}(\phi) = \mathcal L_\text{FM}(\phi) + C$ with $\mathcal L_\text{FM} = \mathbb E\lVert v_\phi(x_t, t) - u_t(x_t)\rVert^2$ and $C = \mathbb E\operatorname{tr}\mathrm{Cov}[z - \varepsilon \mid x_t]$. Here the marginal velocity $u_t(x) = \mathbb E[z - \varepsilon \mid x_t = x]$ is available from `Mixture`. Write it, then measure all three quantities on common draws.

# %%
def exact_velocity(x, t):
    """Marginal velocity of the straight path for the two-mode target; x of shape (n, 2), scalar t."""
    # >>> SOLUTION
    zbar, ebar = target.mean_data_and_noise(x, t, 1 - t)
    return zbar - ebar
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def losses(net, n=4000, n_t=100):
    gen = torch.Generator().manual_seed(5)
    cfm = fm = floor = 0.0
    for t in (np.arange(n_t) + 0.5) / n_t:
        z = target.sample(n, gen)
        eps = torch.randn(z.shape, dtype=F64, generator=gen)
        x = t * z + (1 - t) * eps
        u, v = exact_velocity(x, t), net(x.float(), torch.tensor([[t]], dtype=torch.float32)).double()
        cfm += ((v - (z - eps)) ** 2).sum(1).mean().item() / n_t
        fm += ((v - u) ** 2).sum(1).mean().item() / n_t
        floor += ((u - (z - eps)) ** 2).sum(1).mean().item() / n_t
    return cfm, fm, floor


results["a4"] = {}
for name, net in models.items():
    cfm, fm, floor = losses(net)
    results["a4"][name] = dict(cfm=cfm, fm=fm, floor=floor)
    print(f"{name}: conditional loss {cfm:.4f}, marginal loss {fm:.4f}, difference {cfm - fm:.4f}, floor computed directly {floor:.4f}")

# %% [markdown]
# **The density from the ODE.** To evaluate $\log q(x)$ for a given $x$: start at $x$ at $t = 1$, integrate $\dot x = v(x, t)$ back to $t = 0$, accumulate $\int_0^1\nabla\cdot v\,dt$ on the way, and use
#
# $$\log q(x) = \log\mathcal N(x_0; 0, I) - \int_0^1\nabla\cdot v(x_t, t)\,dt .$$
#
# In two dimensions the divergence is computed exactly, with two backward passes. Write `velocity_and_divergence` and `ode_log_density` (classical Runge–Kutta of order 4, fixed steps). The integrator is tested first on the exact velocity, where the answer is known; only then is it used on the networks.

# %%
def velocity_and_divergence(field, x, t):
    """field(x, t) and its divergence with respect to x, for a batch x of shape (n, 2)."""
    # >>> SOLUTION
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v = field(x, t)
        div = sum(torch.autograd.grad(v[:, j].sum(), x, retain_graph=True)[0][:, j] for j in range(2))
    return v.detach(), div.detach()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def rk4(rhs, state, t0, t1, steps):
    """Classical Runge-Kutta for a tuple of tensors; rhs(state, t) returns a tuple."""
    h, t = (t1 - t0) / steps, t0
    add = lambda s, k, c: tuple(a + c * b for a, b in zip(s, k))
    for _ in range(steps):
        k1 = rhs(state, t)
        k2 = rhs(add(state, k1, h / 2), t + h / 2)
        k3 = rhs(add(state, k2, h / 2), t + h / 2)
        k4 = rhs(add(state, k3, h), t + h)
        state = tuple(s + h / 6 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(state, k1, k2, k3, k4))
        t += h
    return state


def ode_log_density(field, x, steps=40):
    """log q(x) of the flow that starts from N(0, I) at t = 0 and follows `field` to t = 1."""
    # >>> SOLUTION
    x0, integral = rk4(lambda s, t: velocity_and_divergence(field, s[0], t), (x, torch.zeros(len(x), dtype=x.dtype)), 1.0, 0.0, steps)
    # integrating from 1 to 0 has produced minus the integral from 0 to 1
    return -0.5 * (x0**2).sum(1) - np.log(2 * np.pi) + integral
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def as_field(net, cond=None):
    return lambda x, t: net(x, torch.tensor([[t]], dtype=x.dtype), cond)


def ode_sample(field, n, steps=16, seed=0, dtype=torch.float32):
    x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(seed), dtype=dtype)
    with torch.no_grad():
        return rk4(lambda s, t: (field(s[0], t),), (x0,), 0.0, 1.0, steps)[0]


x_test = target.sample(5000, torch.Generator().manual_seed(7))
logp = target.log_prob(x_test).numpy()
results["a4"]["integrator"] = {}
for steps in (10, 20, 40):
    err = ode_log_density(exact_velocity, x_test, steps).numpy() - logp
    results["a4"]["integrator"][str(steps)] = dict(rms=float(np.sqrt(np.mean(err**2))), max=float(np.abs(err).max()))
    print(f"exact velocity, {steps:3d} steps: rms error of log density {np.sqrt(np.mean(err**2)):.5f}, largest {np.abs(err).max():.4f}")

# %% [markdown]
# **The networks against the known density.** On draws from the target: the mean of $\log p - \log q$, which estimates $\mathrm{KL}(p\,\|\,q)$ in nats, and the root mean square difference. On a grid: the integral of $q$ (it must be 1, whatever the network has learned).

# %%
G1, G2 = np.linspace(-3.2, 3.2, 97), np.linspace(-2.6, 2.6, 261)
grid = torch.as_tensor(np.stack(np.meshgrid(G1, G2, indexing="ij"), -1).reshape(-1, 2))
CELL = (G1[1] - G1[0]) * (G2[1] - G2[0])
R_GRID, F_GRID = to_phys(grid.numpy())[:, 1], to_phys(grid.numpy())[:, 0]
p_grid = torch.exp(target.log_prob(grid)).numpy()
q_grid = {}
for name, net in models.items():
    diff = logp - ode_log_density(as_field(net), x_test.float()).double().numpy()
    q_grid[name] = torch.exp(ode_log_density(as_field(net), grid.float(), 20)).double().numpy()
    results["a4"][name].update(kl=float(diff.mean()), kl_se=float(diff.std() / np.sqrt(len(diff))), rms=float(np.sqrt(np.mean(diff**2))),
                               integral=float(q_grid[name].sum() * CELL))
    print(f"{name}: KL(p||q) = {diff.mean():.4f} +- {diff.std() / np.sqrt(len(diff)):.4f} nats, rms log error {np.sqrt(np.mean(diff**2)):.3f}, integral of q {q_grid[name].sum() * CELL:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a_, (title, dens) in zip(ax, {"exact": p_grid, "small, short training": q_grid["small"], "large": q_grid["large"]}.items()):
    im = a_.pcolormesh(to_phys(np.stack([G1, G1], -1))[:, 0], to_phys(np.stack([G2, G2], -1))[:, 1],
                       np.log10(np.maximum(dens, 1e-6)).reshape(len(G1), len(G2)).T, vmin=-5, vmax=1, cmap="viridis", shading="nearest")
    a_.set_title(title); a_.set_xlabel("F")
ax[0].set_ylabel("r"); fig.colorbar(im, ax=ax, label="log10 density (working units)"); plt.show()

# %% [markdown]
# **Stop and explain.** (1) The conditional loss of the large network is dominated by a number that training cannot reduce. What fraction of it is real error? (2) Both networks integrate to one. Why does that hold for any network, and what does it *not* say?

# %% [markdown] solution
# **Answer.** (1) The floor is 2.162. The large network's loss is 2.166, of which 0.004, about 0.2 %, is error. The small network's loss is 2.258: 4 % higher in the number one would watch during training, and 25 times higher in the part that matters (0.096 against 0.004). In KL the two are at 0.23 and 0.010 nats. (2) The ODE map is invertible with a tracked Jacobian, so $q$ is the density of a transported normal distribution and has total mass one by the change of variables. Normalisation is built in; it says nothing about where the mass is.

# %% [markdown]
# ## A5. The failure: mass between the modes
#
# The exact posterior excludes reflectances between 0.29 and 0.38: no illumination class puts the block there. The base density $\mathcal N(0, I)$ is connected, and a continuous map cannot tear it. The notes derive a lower bound: with $L$ the Lipschitz constant of the flow map, $w$ the width of the gap in working units, and $q_A$ the mass below the gap,
#
# $$q_\text{gap} \ge \Phi\big(\Phi^{-1}(q_A) + w/L\big) - q_A .$$
#
# 1. Compute the mass of each density in the gap from the grid, and the probability of a *stray* value: one that is more than four Mahalanobis units from both modes. Under the exact posterior a draw is stray with probability at most $e^{-8} = 3.4 \times 10^{-4}$.
# 2. Write `leak_bound`, and estimate $L$ for each network as the largest stretching of the flow map over draws of the base.
# 3. Ask what $L$ the exact posterior would need.

# %%
GAP = (0.29, 0.38)
W_GAP = (GAP[1] - GAP[0]) / SCL[1]
in_gap = (R_GRID > GAP[0]) & (R_GRID < GAP[1])


def mahalanobis_min(x, m, C):
    """Smallest Mahalanobis distance of each x (..., 2) from the modes m (..., 2, 2) with covariances C (2, 2, 2)."""
    d = x[..., None, :] - m
    return np.sqrt(np.einsum("...ci,cij,...cj->...c", d, np.linalg.inv(C), d).min(-1))


def leak_bound(q_A, w, lip):
    """Least mass in a gap of width w under a flow map with Lipschitz constant lip and mass q_A on one side."""
    # >>> SOLUTION
    return stats.norm.cdf(stats.norm.ppf(q_A) + w / lip) - q_A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def largest_stretch(net, n=10_000, steps=20):
    """Largest singular value of the Jacobian J of the flow map over n draws of the base, from dJ/dt = (dv/dx) J."""
    def rhs(state, t):
        with torch.enable_grad():
            x = state[0].detach().requires_grad_(True)
            v = as_field(net)(x, t)
            A = torch.stack([torch.autograd.grad(v[:, j].sum(), x, retain_graph=True)[0] for j in range(2)], 1)
        return v.detach(), A @ state[1]

    x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(11))
    J = rk4(rhs, (x0, torch.eye(2).expand(n, 2, 2)), 0.0, 1.0, steps)[1]
    return torch.linalg.matrix_norm(J, ord=2).max().item()


gap_exact = sum(w_o[c] * np.diff(stats.norm.cdf(GAP, m_o[c, 1], np.sqrt(C_o[c, 1, 1])))[0] for c in range(2))
qA_exact = sum(w_o[c] * stats.norm.cdf(GAP[0], m_o[c, 1], np.sqrt(C_o[c, 1, 1])) for c in range(2))
lip_needed = W_GAP / (stats.norm.ppf(qA_exact + gap_exact) - stats.norm.ppf(qA_exact))
results["a5"] = dict(width=float(W_GAP), gap_exact=float(gap_exact), lip_needed=float(lip_needed), stray_bound=float(np.exp(-8)))
print(f"gap width {W_GAP:.3f} working units; exact mass in the gap {gap_exact:.2e}; Lipschitz constant needed for it: at least {lip_needed:.0f}")
x_model = {}
for name, net in models.items():
    x_model[name] = to_phys(ode_sample(as_field(net), 60_000, seed=3).numpy())
    gap = float(q_grid[name][in_gap].sum() * CELL)
    gap_mc = float(np.mean((x_model[name][:, 1] > GAP[0]) & (x_model[name][:, 1] < GAP[1])))
    q_A = float(q_grid[name][R_GRID <= GAP[0]].sum() * CELL)
    lip = largest_stretch(net)
    stray = float(np.mean(mahalanobis_min(x_model[name], m_o, C_o) > 4))
    results["a5"][name] = dict(gap=gap, gap_mc=gap_mc, q_A=q_A, lip=lip, bound=float(leak_bound(q_A, W_GAP, lip)), stray=stray)
    print(f"{name}: mass in the gap {gap:.4f} (samples {gap_mc:.4f}), stray {stray:.4f}; mass below the gap {q_A:.3f}; stretching {lip:.1f}, so a leak of at least {leak_bound(q_A, W_GAP, lip):.4f}")
stray_exact = float(np.mean(mahalanobis_min(x_o, m_o, C_o) > 4))
results["a5"]["stray_exact"] = stray_exact
print(f"exact draws: stray {stray_exact:.5f}")

# %% [markdown]
# **What it does to an uncertainty statement.** Three statements a user might take from the samples: the probability that the block is in the excluded range of $r$; the probability that the block is sunlit; and a tail probability, $P(F > 1.9)$, more than three standard deviations above the upper mode. Compare each with the exact value, which the next cell computes, and compare a summary that hides the fault: the mean and standard deviation of $F$.
#
# **The repair.** The flow has a density, and the target is known here (in an inverse problem: known up to a constant, as prior times likelihood). Use the samples as an importance-sampling proposal (Week 1.13) with weights $p/q$. Write the self-normalised weights from log densities and report the effective sample size.

# %%
def importance_weights(log_target, log_proposal):
    """Self-normalised importance weights; log_target may lack its constant."""
    # >>> SOLUTION
    lw = log_target - log_proposal
    w = np.exp(lw - lw.max())
    return w / w.sum()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


F_HIGH = 1.9
tail_exact = sum(w_o[c] * stats.norm.sf(F_HIGH, m_o[c, 0], np.sqrt(C_o[c, 0, 0])) for c in range(2))
lit_exact = sum(w_o[c] * stats.norm.cdf(SPLIT_R, m_o[c, 1], np.sqrt(C_o[c, 1, 1])) for c in range(2))


def statements(x, w=None):
    w = np.full(len(x), 1 / len(x)) if w is None else w
    mean = float(w @ x[:, 0])
    return dict(gap=float(w @ ((x[:, 1] > GAP[0]) & (x[:, 1] < GAP[1]))), lit=float(w @ (x[:, 1] < SPLIT_R)), tail=float(w @ (x[:, 0] > F_HIGH)),
                mean_F=mean, sd_F=float(np.sqrt(w @ (x[:, 0] - mean) ** 2)))


exact_row = dict(gap=float(gap_exact), lit=float(lit_exact), tail=float(tail_exact), mean_F=float(MU[0]), sd_F=float(SCL[0]))
table = {"exact": exact_row}
for name, net in models.items():
    x_w = ode_sample(as_field(net), 15_000, seed=4)
    lq = ode_log_density(as_field(net), x_w, 20).double().numpy()
    w = importance_weights(target.log_prob(x_w.double()).numpy(), lq)
    table[name] = statements(x_model[name])
    table[f"{name}, reweighted"] = statements(to_phys(x_w.numpy()), w)
    table[f"{name}, reweighted"]["ess"] = float(1 / np.sum(w**2) / len(w))
    in_tail = F_GRID > F_HIGH
    results["a5"][name]["tail_ratio"] = float(q_grid[name][in_tail].sum() / p_grid[in_tail].sum())
results["a5"]["statements"] = table
print(f"{'':>20s} {'P(gap)':>9s} {'P(sunlit)':>10s} {'P(F>1.9)':>9s} {'mean F':>7s} {'sd F':>6s} {'ESS share':>10s}")
for name, r_ in table.items():
    print(f"{name:>20s} {r_['gap']:9.5f} {r_['lit']:10.3f} {r_['tail']:9.5f} {r_['mean_F']:7.3f} {r_['sd_F']:6.3f} {r_.get('ess', float('nan')):10.3f}")
print("P(F > 1.9) from the two densities on the grid, model over exact:", {n: round(results["a5"][n]["tail_ratio"], 2) for n in models})

# %% [markdown]
# **Is this one network, or all of them?** One training run is one draw. Train the small network four more times with other seeds and look at the two quantities again (given code).

# %%
in_tail, repeat = F_GRID > F_HIGH, dict(gap=[results["a5"]["small"]["gap"]], tail_ratio=[results["a5"]["small"]["tail_ratio"]])
for seed in range(1, 5):
    torch.manual_seed(seed)
    net = train(Velocity(32), batch_target, 600)
    q_rep = torch.exp(ode_log_density(as_field(net), grid.float(), 20)).double().numpy()
    repeat["gap"].append(float(q_rep[in_gap].sum() * CELL))
    repeat["tail_ratio"].append(float(q_rep[in_tail].sum() / p_grid[in_tail].sum()))
results["a5"]["repeat"] = repeat
print("five small networks: mass in the gap", np.round(repeat["gap"], 4), "  tail P(F > 1.9), model over exact", np.round(repeat["tail_ratio"], 2))

# %% [markdown]
# **Stop and explain.** (1) The mean and the standard deviation of $F$ are nearly right for a model that puts mass where the posterior excludes it. Which statements can a user trust? (2) Is the leak an error of the *training*, or of the *model class*? Use the bound. (3) When does the repair by reweighting fail?

# %% [markdown] solution
# **Answer.** (1) For the small network the mean and the standard deviation of $F$ are right to 2 %, and the probability of the sunlit class is off by 0.02. The probability of an excluded reflectance is 4.8 % instead of 0.003 %, and $P(F > 1.9)$ is about 0.7 of its true value. Over five training runs the leak lies between 3.2 % and 5.2 %, while the tail probability is between 0.4 and 3.0 times the true value: the leak is systematic, the tail error is not even constant in sign. Summaries that average over the whole posterior survive; statements about regions of low probability do not. Anyone who reads the samples physically would conclude that an intermediate illumination is possible at the 5 % level; it is an artefact. The large network leaks 0.17 %, some sixty times the exact value, and its tail is right within the accuracy of this check.
#
# (2) Both. The bound says that a flow map with stretching 14 must leave at least 2.9 % in the gap, whatever the training; the small network is at 4.8 %. Reducing the leak needs a steeper map, and the large network has one (stretching above 800). The exact density needs a Lipschitz constant of about 15 000, which neither network comes near. The printed $L$ is the largest value found over 10 000 draws, a lower estimate of the true constant, so the printed bounds are approximate and err on the high side.
#
# (3) The weights remove the leak because $q > 0$ wherever $p$ is: the effective sample size is 67 % for the small and 99 % for the large network. Reweighting fails in the opposite case. Where $q$ is much smaller than $p$ (a missed mode, tails that are too light) the weights have a large or infinite variance, and the effective sample size computed from the samples does not show it, because no sample lands there. Leaking is the benign direction of error; missing is not.

# %% [markdown]
# ## A6. The conditional model, and simulation-based calibration
#
# Now one network for every measurement: $v_\phi(x, t, y)$, trained on pairs $(x, y)$ from the simulator. This is the amortised posterior of Week 2.6 with a flow in place of `sbi`'s estimator. The same loss function applies, with `cond` set to the standardised $y$.
#
# Three versions of the same network: trained for 100, 800 and 4 000 steps. Then SBC with the conventions of Week 2.6: $N = 1000$ replicates, $L = 99$ draws each, chi-square test on ten bins of the ranks.
#
# Three test quantities: $F$, $r$, and $\log p(y \mid x) + \log p(x)$, the log joint density at the replicate's own $y$. The last depends on the data as well as on the parameters, which the theorem allows: given $y^\ast$ it is a scalar function of $x$. Here it is computed from the exact mixture, which differs from it by a constant for each $y$ and so gives the same ranks.

# %%
N_SBC, L_SBC = 1000, 99
x_ref, y_ref, _ = simulate(200_000, rng)
MU_X, SCL_X, MU_Y, SCL_Y = x_ref.mean(0), x_ref.std(0), y_ref.mean(0), y_ref.std(0)
std = lambda a, mu, s: torch.as_tensor((a - mu) / s, dtype=torch.float32)


def batch_joint(n=1024):
    x, y, _ = simulate(n, rng_train)
    return std(x, MU_X, SCL_X), std(y, MU_Y, SCL_Y)


cond_models = {}
for name, steps in (("crude", 100), ("short", 800), ("long", 4000)):
    torch.manual_seed(311)
    rng_train = np.random.default_rng(311)
    cond_models[name] = train(Velocity(128, n_cond=2), batch_joint, steps)


def flow_posterior(net, y, n, seed):
    """n draws from the conditional flow for each row of y: shape (len(y), n, 2), physical units."""
    # >>> SOLUTION
    cond = std(y, MU_Y, SCL_Y).repeat_interleave(n, dim=0)
    return (ode_sample(as_field(net, cond), len(y) * n, seed=seed).numpy() * SCL_X + MU_X).reshape(len(y), n, 2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def sbc_ranks(value_true, value_samples):
    """Rank of each true value among its posterior samples: (N,) and (N, L)  (Week 2.6)."""
    return (value_samples < value_true[:, None]).sum(axis=1)


def rank_uniformity(ranks, L, n_bins=10):
    """Counts per bin and the p-value of the chi-square test of uniform ranks (Week 2.6)."""
    counts = np.bincount(ranks * n_bins // (L + 1), minlength=n_bins)
    expected = len(ranks) / n_bins
    return counts, float(stats.chi2.sf(((counts - expected) ** 2 / expected).sum(), n_bins - 1))


def log_posterior(x, y):
    """Exact log p(x | y) for x of shape (N, L, 2) and y of shape (N, 2)."""
    w, m, C = posterior(y)
    d = x[:, :, None, :] - m[:, None]
    quad = np.einsum("nlci,cij,nlcj->nlc", d, np.linalg.inv(C), d)
    logc = np.log(np.maximum(w, 1e-300))[:, None] - 0.5 * np.linalg.slogdet(C)[1] - np.log(2 * np.pi)
    return np.logaddexp.reduce(logc - 0.5 * quad, axis=2)


rng_sbc = np.random.default_rng(264)
x_true, y_sbc, _ = simulate(N_SBC, rng_sbc)
draws = {"exact": sample_posterior(y_sbc, L_SBC, rng_sbc)}
for i, (name, net) in enumerate(cond_models.items()):
    draws[name] = flow_posterior(net, y_sbc, L_SBC, 21 + i)
results["a6"] = {}
fig, ax = plt.subplots(4, 3, figsize=(10, 8), sharex=True, sharey=True)
m_sbc = posterior(y_sbc)[1]
print(f"{'':>6s} {'p (F)':>9s} {'p (r)':>9s} {'p (log dens.)':>14s} {'central 50 %: F':>16s} {'r':>6s} {'stray share':>12s}")
for i, (name, post) in enumerate(draws.items()):
    row = dict(stray=float(np.mean(mahalanobis_min(post, m_sbc[:, None], C_o) > 4)))
    values = {"F": (x_true[:, 0], post[:, :, 0]), "r": (x_true[:, 1], post[:, :, 1]),
              "logp": (log_posterior(x_true[:, None], y_sbc)[:, 0], log_posterior(post, y_sbc))}
    for j, (q_, (true, samp)) in enumerate(values.items()):
        ranks = sbc_ranks(true, samp)
        counts, pval = rank_uniformity(ranks, L_SBC)
        row[q_] = dict(p=pval, counts=counts.tolist(), central=float(np.mean((ranks >= 25) & (ranks < 75))))
        ax[i, j].bar(np.arange(10), counts); ax[i, j].axhline(100, color="k", lw=0.6); ax[i, j].set_title(f"{name}: {q_}", fontsize=9)
    results["a6"][name] = row
    print(f"{name:>6s} {row['F']['p']:9.2g} {row['r']['p']:9.2g} {row['logp']['p']:14.2g} {row['F']['central']:16.3f} {row['r']['central']:6.3f} {row['stray']:12.5f}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **At one observation.** SBC averages over the prior predictive. Look at $y_o$, where the exact answer is known, and compare the three conditional networks with it.
#
# The last column is a check that needs no exact posterior. At a given $y_o$ the flow's density $q(x \mid y_o)$ comes from the ODE, and the log joint $\log p(y_o \mid x) + \log p(x)$ comes from the model. Write `log_joint`; the importance weights of A5 then give an effective sample size at this $y_o$.

# %%
def log_joint(x, y):
    """log p(y | x) + log p(x) for x of shape (n, 2) and one y, with the class summed out."""
    # >>> SOLUTION
    lik = [np.log(P_CLASS[c]) + stats.multivariate_normal(np.zeros(2), S_EPS).logpdf(y - x @ K[c].T) for c in range(2)]
    return np.logaddexp(*lik) + stats.multivariate_normal(X_A, S_A).logpdf(x)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


print(f"{'':>6s} {'P(sunlit)':>10s} {'P(gap)':>8s} {'mean F':>7s} {'sd F':>6s} {'stray':>7s} {'ESS share':>10s}")
results["a6"]["at_y_o"] = {"exact": exact_row}
for name, net in cond_models.items():
    x = flow_posterior(net, Y_O[None], 20_000, 23)[0]
    row = statements(x) | dict(stray=float(np.mean(mahalanobis_min(x, m_o, C_o) > 4)))
    xw = x[:8_000]
    lq = ode_log_density(as_field(net, std(Y_O[None], MU_Y, SCL_Y).expand(len(xw), 2)), std(xw, MU_X, SCL_X), 20).double().numpy()
    w = importance_weights(log_joint(xw, Y_O), lq)
    row.update(ess=float(1 / np.sum(w**2) / len(w)), gap_reweighted=float(w @ ((xw[:, 1] > GAP[0]) & (xw[:, 1] < GAP[1]))))
    results["a6"]["at_y_o"][name] = row
    print(f"{name:>6s} {row['lit']:10.3f} {row['gap']:8.4f} {row['mean_F']:7.3f} {row['sd_F']:6.3f} {row['stray']:7.4f} {row['ess']:10.3f}")
print(f"{'exact':>6s} {lit_exact:10.3f} {gap_exact:8.5f} {MU[0]:7.3f} {SCL[0]:6.3f}")

# %% [markdown]
# **Stop and explain.** (1) Which networks does SBC reject, and with which test quantity? (2) Which of them would you have had without the exact posterior? (3) Write the sentence you would put in a methods section about the long-trained network.

# %% [markdown] solution
# **Answer.** (1) The crude network is rejected through $r$ ($p = 5 \times 10^{-4}$) and overwhelmingly through the log density. The ranks of $F$ do not reject it ($p = 0.46$), although 45 % of its draws are stray and its probability of the gap at $y_o$ is 0.63. The short-trained network passes with all three quantities, and yet 1 % of its draws are stray on average and 4.3 % at $y_o$. The reason is resolution: among 99 draws one stray value moves a rank by about one step in a hundred, so the lowest tenth of the log-density ranks loses about one point of its ten, and with 1 000 replicates the standard error of that share is 0.95 points. SBC with this many replicates cannot see a leak of a per cent, and it averages over $y$.
#
# (2) The ranks of $F$ and $r$ need the simulator only. The log joint needs a likelihood that can be evaluated, as here with the class summed out; for a pure simulator it is not available. The stray share needs the exact posterior. The effective sample size at $y_o$ needs the evaluable joint and the flow's density, no exact posterior, and is local: 0.06, 0.84 and 0.97 rank the three networks correctly at the observation that matters. It shares the blind spot of A5: a missed mode leaves it high.
#
# (3) For example: "The amortised posterior (conditional flow matching) was checked by SBC with 1 000 replicates and 99 draws for $F$, $r$ and the log joint density, without rejection; at the reported observation the importance-sampling efficiency against prior times likelihood was 97 %. These checks concern the inversion of the assumed linear-Gaussian scene model, not its agreement with the field (Week 2.6)."

# %%
results["runtime_cpu_s"] = time.process_time() - T_START
print(f"processor time {results['runtime_cpu_s']:.0f} s")
save_results(results)
