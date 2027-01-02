# %% [markdown]
# # Lab 3.11 — Generative models as posterior samplers
#
# **Practice, 6 h.** Part A, from scratch in numpy: three ways of guiding a diffusion sampler where the posterior is known in closed form; scores for finite ensembles. Part B, with torch and numpyro: a conditional diffusion model as a posterior sampler for the retrieval, checked against a grid posterior and Hamiltonian Monte Carlo, then over 1000 observations; guidance of an unconditional prior against the conditional model; a reproduction, in small, of the claim of Chung et al. about the error of their approximation.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.11` marks it.
#
# All data here are simulated from a teaching model with assumed numbers. Nothing in this lab is a statement about your own instrument.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import stats

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A1. Guidance where everything is known (1.25 h)
#
# Prior $x_0 \sim \mathcal N(0, 1)$, observation $y = x_0 + n$ with $n \sim \mathcal N(0, 1/\lambda)$. The posterior is $\mathcal N\big(\lambda y/(1 + \lambda),\ 1/(1 + \lambda)\big)$. Forward process $x_t = a\,x_0 + s\,\varepsilon$ with $a = \cos\varphi$, $s = \sin\varphi$; $\varphi$ runs from $\pi/2$ (noise) to 0 (data).
#
# Write
#
# 1. `guided_x0`: Tweedie's estimate after adding the guidance $g$ to the prior score, $\hat x_0^{(y)} = \hat x_0 + (s^2/a)\,g$, for three guidances: `"exact"` ($p(y \mid x_t)$ with its true variance), `"dps"` ($p(y \mid \hat x_0)$), and `"half"` (DPS multiplied by ½);
# 2. `sde_step`: one ancestral step from $\varphi$ to $\varphi' < \varphi$. Given $\hat x_0$, the new point is a draw from $p(x_{t'} \mid x_t, x_0 = \hat x_0)$: with $\rho = a/a'$ and $v = s^2 - \rho^2s'^2$, its mean is $(\rho\,s'^2x_t + a'v\,\hat x_0)/s^2$ and its variance $v\,s'^2/s^2$;
# 3. `ode_step`: the deterministic step that keeps $\hat x_0$ and $\hat\varepsilon = (x_t - a\hat x_0)/s$ and recombines them at $\varphi'$;
# 4. `dps_law`: the closed-form mean and variance that the notes derive for the stochastic sampler with DPS guidance.

# %%
def guided_x0(x, y, lam, a, s, mode):
    # >>> SOLUTION
    x0 = a * x                                             # Tweedie with the prior score -x
    resid = y - x0
    if mode == "exact":
        g = a * resid / (1 / lam + s**2)                   # V[x0 | xt] = s^2
    else:
        g = a * resid * lam * (0.5 if mode == "half" else 1.0)
    return x0 + s**2 / a * g
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sde_step(x, x0, a, s, a2, s2, noise):
    # >>> SOLUTION
    rho = a / a2
    v = s**2 - rho**2 * s2**2
    return (rho * s2**2 * x + a2 * v * x0) / s**2 + np.sqrt(v) * s2 / s * noise
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ode_step(x, x0, a, s, a2, s2):
    # >>> SOLUTION
    return a2 * x0 + s2 * (x - a * x0) / s
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dps_law(y, lam):
    """Mean and variance of the stochastic sampler with DPS guidance, in the limit of small steps."""
    # >>> SOLUTION
    return y * (1 - np.exp(-lam)), (1 - np.exp(-2 * lam)) / (2 * lam)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def phi_grid(n):
    return np.linspace(np.pi / 2 - 0.005, 0.0, n + 1)

def sample_linear(y, lam, mode, sampler, n_steps=800, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    P = phi_grid(n_steps)
    for p, q in zip(P[:-1], P[1:]):
        a, s, a2, s2 = np.cos(p), np.sin(p), np.cos(q), np.sin(q)
        x0 = guided_x0(x, y, lam, a, s, mode)
        x = sde_step(x, x0, a, s, a2, s2, rng.standard_normal(n)) if sampler == "sde" else ode_step(x, x0, a, s, a2, s2)
    return x

def coverage_closed(mean_slope, var, lam, z=stats.norm.ppf(0.975)):
    """Coverage of a central 95 % interval N(mean_slope * y, var), averaged over x0 and y."""
    shift = (mean_slope - lam / (1 + lam))
    return float(2 * stats.norm.cdf(z * np.sqrt(var / (1 / (1 + lam) + shift**2 * (1 + 1 / lam)))) - 1)

Y0 = 1.0
results["a1"] = {}
print("  lam  sampler  guidance   mean    sd  | exact posterior mean, sd | sd ratio | DPS closed form mean, sd | coverage of 95 %")
for lam in (0.25, 1.0, 4.0, 16.0):
    m_ex, sd_ex = lam / (1 + lam) * Y0, (1 + lam) ** -0.5
    m_dps, v_dps = dps_law(Y0, lam)
    row = dict(exact=[m_ex, sd_ex], dps_law=[m_dps, float(np.sqrt(v_dps))], cover_law=coverage_closed(1 - np.exp(-lam), v_dps, lam))
    for sampler, mode in (("sde", "exact"), ("ode", "exact"), ("sde", "dps"), ("ode", "dps"), ("sde", "half")):
        xs = sample_linear(Y0, lam, mode, sampler)
        row[f"{sampler} {mode}"] = [float(xs.mean()), float(xs.std())]
        extra = f"{m_dps:6.3f} {np.sqrt(v_dps):6.3f} | {row['cover_law']:.3f}" if (sampler, mode) == ("sde", "dps") else ""
        print(f"{lam:5.2f}  {sampler:7s}  {mode:7s} {xs.mean():6.3f} {xs.std():6.3f} | {m_ex:6.3f} {sd_ex:6.3f}            | {xs.std() / sd_ex:5.2f}    | {extra}")
    results["a1"][str(lam)] = row

# %% [markdown]
# **Stop and explain.** With the exact guidance the stochastic and the deterministic sampler agree. With DPS guidance they do not. What does that prove about the DPS score, without knowing the posterior? And can a constant factor in front of the guidance repair it?

# %% [markdown] solution
# **Answer.** The reverse SDE and the probability-flow ODE share their marginal distributions *if the score they are given is the score of the marginals of the forward process*. Two samplers that disagree therefore prove that the guided score is the score of no diffused distribution: there is no "DPS posterior" that the method samples; its output depends on the sampler. At $\lambda = 16$ the stochastic version has 0.73 of the correct standard deviation (closed form; the simulation gives 0.72), and the deterministic one has collapsed to less than 0.01 of it. This test needs no reference posterior and can be run on a problem where none is available.
#
# The factor ½ gives the right spread for large $\lambda$ (ratio 1.03 at 16 in closed form) and too much for small and moderate $\lambda$ (1.12 at 1). The exact factor is $1/(1 + \lambda s^2)$: it changes along the trajectory, from $1/(1 + \lambda)$ at the noise end to 1 at the data end.

# %% [markdown]
# ## A2. Scoring a finite ensemble (0.75 h)
#
# A sampler returns $M$ members, not a distribution. Write
#
# 1. `fair_crps(samples, y)` for samples of shape $(n, M)$: the estimator whose expectation does not depend on $M$. `ev.crps_ensemble` is the ordinary one (pairs divided by $M^2$);
# 2. `energy_score(samples, y)` for samples of shape $(n, M, k)$, in the fair version.
#
# Then let the outcome and the members be $Y \sim \mathcal N(0, 1)$ and $X_i \sim \mathcal N(0, c^2)$, and find the spread $c$ that each score prefers for $M = 10$.

# %%
def mean_pair_distance(samples):
    """Mean of |x_i - x_j| over the M(M-1) ordered pairs i != j, per row."""
    M = samples.shape[1]
    srt = np.sort(samples, axis=1)
    return 2 * np.sum((2 * np.arange(1, M + 1) - M - 1) * srt, axis=1) / (M * (M - 1))

def fair_crps(samples, y):
    # >>> SOLUTION
    return np.mean(np.abs(samples - y[:, None]), axis=1) - 0.5 * mean_pair_distance(samples)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def energy_score(samples, y):
    # >>> SOLUTION
    M = samples.shape[1]
    term1 = np.linalg.norm(samples - y[:, None], axis=2).mean(1)
    total = np.zeros(len(samples))
    for shift in range(1, M):                                # all ordered pairs i != j, one cyclic shift at a time
        total += np.linalg.norm(samples - np.roll(samples, shift, axis=1), axis=2).sum(1)
    return term1 - 0.5 * total / (M * (M - 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(311)
results["a2"] = {"by_M": {}, "spread": {}}
print("perfect ensemble: M, ordinary CRPS, fair CRPS, CRPS of the distribution")
for M in (2, 5, 10, 50):
    y_, X_ = rng.standard_normal(100_000), rng.standard_normal((100_000, M))
    results["a2"]["by_M"][str(M)] = [float(ev.crps_ensemble(X_, y_).mean()), float(fair_crps(X_, y_).mean())]
    print(f"{M:4d}  {results['a2']['by_M'][str(M)][0]:.4f}  {results['a2']['by_M'][str(M)][1]:.4f}  {1 / np.sqrt(np.pi):.4f}")

M = 10
y_, X_ = rng.standard_normal(100_000), rng.standard_normal((100_000, M))
c_grid = np.arange(0.5, 1.51, 0.025)
ordinary = [ev.crps_ensemble(c * X_, y_).mean() for c in c_grid]
fair = [fair_crps(c * X_, y_).mean() for c in c_grid]
results["a2"]["spread"] = dict(ordinary=float(c_grid[np.argmin(ordinary)]), fair=float(c_grid[np.argmin(fair)]),
                               theory=float(0.9 / np.sqrt(2 - 0.81)))
print("preferred spread of ten members:", results["a2"]["spread"])

# Two-dimensional outcome with correlation -0.75; one ensemble has it, the other has the same marginals without it
C = np.linalg.cholesky(np.array([[1, -0.75], [-0.75, 1]]))
y2 = rng.standard_normal((20_000, 2)) @ C.T
Xc = rng.standard_normal((20_000, 39, 2)) @ C.T
Xi = np.stack([Xc[:, :, 0], np.roll(Xc[:, :, 1], 1, axis=1)], axis=2)
es_c, es_i = energy_score(Xc, y2), energy_score(Xi, y2)
crps_gap = float(np.max(np.abs(fair_crps(Xc[:, :, 1], y2[:, 1]) - fair_crps(Xi[:, :, 1], y2[:, 1]))))
q_rank = ev.rank_histogram(Xi.sum(2), y2.sum(1), rng=0)
results["a2"]["energy"] = dict(right=float(es_c.mean()), shuffled=float(es_i.mean()), se=float((es_i - es_c).std() / np.sqrt(len(y2))),
                               crps_gap=crps_gap, outer=float((q_rank[:5].sum() + q_rank[-5:].sum()) / q_rank.sum()))
print("energy score, right and shuffled dependence:", results["a2"]["energy"])

# %% [markdown]
# **Stop and explain.** Which score would you use (a) to compare a 10-member with a 50-member ensemble as sampling algorithms, (b) to decide which of the two *ensembles as issued* serves a user better? What does the energy score see that the marginal CRPS does not, and how well does it see it?

# %% [markdown] solution
# **Answer.** (a) The fair one: the ordinary CRPS charges a perfect ensemble the factor $1 + 1/M$, 10 % for ten members and 2 % for fifty, which says nothing about the distribution sampled. (b) The ordinary one is the CRPS of the empirical distribution, which is what a user who treats the members as the forecast receives, and the larger ensemble serves that user better. The danger is in tuning: with $M = 10$ the ordinary score prefers members with 0.825 of the correct spread, so a sampler selected by it is rewarded for being overconfident.
#
# The marginal CRPS is identical for both ensembles, because the marginal members are the same numbers. The energy score separates them, by 2.5 %: it is proper for the joint distribution but not sensitive to dependence. The rank histogram of the *sum* of the components sees it at once: the outer ten of its forty bins hold 3 % of the cases instead of 25 %. A functional that matters for the application, with its own rank histogram, is the sharper test.

# %% [markdown]
# ## B1. A conditional diffusion model for the retrieval (1.75 h)
#
# **The teaching retrieval.** Unknowns: the fluorescence $F$ and the error $\delta = d - 0.4$ of the band depth. Given the continuum radiance $L_\text{out}$, the FLD formula evaluated with the nominal depth returns exactly
#
# $$y_1 = F + \frac{L_\text{out} - F}{1 - 0.4}\,\delta + n_1, \qquad y_2 = \delta + n_2,$$
#
# where $y_2$ is one pixel-frame on a reference panel. Assumed numbers: radiance noise 0.2 % per band, so $\sigma_1 = 0.00189\,L_\text{out}$; $\sigma_2 = 0.00222$ (0.556 % of $d$, Week 1.7); prior $\delta \sim \mathcal N(0, 0.004^2)$; a population of stressed and healthy canopies, $F \sim 0.35\,\mathcal N(0.6, 0.2^2) + 0.65\,\mathcal N(1.8, 0.35^2)$; $L_\text{out}$ uniform on 80 to 230 and treated as known.
#
# Work in standardised unknowns $\mathbf x_0 = \big((F - 1.38)/0.649,\ \delta/0.004\big)$. Write
#
# 1. the training target of the network, the velocity $\mathbf v = d\mathbf x_\varphi/d\varphi = a\,\boldsymbol\varepsilon - s\,\mathbf x_0$ of the path $\mathbf x_\varphi = a\mathbf x_0 + s\boldsymbol\varepsilon$, and the loss. The network sees $(\mathbf x_\varphi, \varphi, \mathbf y, L_\text{out})$;
# 2. `to_x0`: $\hat{\mathbf x}_0$ from $\mathbf x_\varphi$ and $\mathbf v$;
# 3. `flow_sample`: integrate $d\mathbf x/d\varphi = \mathbf v_\phi$ from $\pi/2$ to 0 with Heun's method.
#
# The simulator, the grid posterior and the network are given.

# %%
W, MU, SIG = np.array([0.35, 0.65]), np.array([0.6, 1.8]), np.array([0.2, 0.35])
D0, SD_D, SD_P = 0.4, 0.004, 0.00556 * 0.4
K1 = np.sqrt(2) * 0.002 * D0 / (1 - D0)                       # sigma_1 = K1 * L_out
MF = float(W @ MU)
SF = float(np.sqrt(W @ (SIG**2 + MU**2) - MF**2))

def simulate(n, rng, noise=1.0):
    """Unknowns (F, delta) and data (y1, y2, L_out); `noise` multiplies both noise levels."""
    k = (rng.random(n) > W[0]).astype(int)
    F = MU[k] + SIG[k] * rng.standard_normal(n)
    d = SD_D * rng.standard_normal(n)
    L = rng.uniform(80, 230, n)
    y1 = F + (L - F) * d / (1 - D0) + noise * K1 * L * rng.standard_normal(n)
    y2 = d + noise * SD_P * rng.standard_normal(n)
    return np.column_stack([F, d]), np.column_stack([y1, y2, L])

def standard(theta):
    return (theta - [MF, 0]) / [SF, SD_D]

def physical(x):
    return x * [SF, SD_D] + [MF, 0]

def context(Y):
    return np.column_stack([(Y[:, 0] - MF) / 1.2, Y[:, 1] / SD_D, (Y[:, 2] - 155) / 43.3])

def apparent(theta, L):
    """The combination of F and delta that the camera measures: y1 without noise."""
    return theta[..., 0] + (L - theta[..., 0]) * theta[..., 1] / (1 - D0)

Fg, dg = np.linspace(-0.8, 3.8, 231), np.linspace(-5, 5, 101) * SD_D
FF, DD = np.meshgrid(Fg, dg, indexing="ij")
LOG_PRIOR = np.log((W * stats.norm.pdf(FF[..., None], MU, SIG)).sum(-1)) - 0.5 * (DD / SD_D) ** 2

def grid_posterior(y, noise=1.0):
    y1, y2, L = y
    lp = LOG_PRIOR - 0.5 * ((y1 - apparent(np.stack([FF, DD], -1), L)) / (noise * K1 * L)) ** 2 - 0.5 * ((y2 - DD) / (noise * SD_P)) ** 2
    p = np.exp(lp - lp.max())
    return p / p.sum()

def grid_moments(Y, noise=1.0):
    """Posterior means (n, 3) and standard deviations (n, 3) of F, delta and the apparent signal."""
    out = []
    for y in Y:
        p = grid_posterior(y, noise)
        f = np.stack([FF, DD, apparent(np.stack([FF, DD], -1), y[2])])
        m = (f * p).sum((1, 2))
        out.append([m, np.sqrt(((f - m[:, None, None]) ** 2 * p).sum((1, 2)))])
    out = np.array(out)
    return out[:, 0], out[:, 1]

T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)

class Velocity(torch.nn.Module):
    def __init__(self, n_context, width):
        super().__init__()
        layers, k = [], 4 + n_context
        for _ in range(3):
            layers += [torch.nn.Linear(k, width), torch.nn.SiLU()]
            k = width
        self.body = torch.nn.Sequential(*layers, torch.nn.Linear(width, 2))

    def forward(self, x, phi, c=None):
        phi = phi if torch.is_tensor(phi) else torch.full((len(x), 1), float(phi))
        h = [x, torch.cos(phi), torch.sin(phi)] + ([c] if c is not None else [])
        return self.body(torch.cat(h, 1))

def loss_fn(net, x0, c, phi, eps):
    # >>> SOLUTION
    a, s = torch.cos(phi), torch.sin(phi)
    return ((net(a * x0 + s * eps, phi, c) - (a * eps - s * x0)) ** 2).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def to_x0(x, v, phi):
    # >>> SOLUTION
    return np.cos(phi) * x - np.sin(phi) * v
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def flow_sample(net, c, generator, n_steps=20):
    """One draw per row of the context c."""
    x = torch.randn(len(c), 2, generator=generator)
    P = np.linspace(np.pi / 2, 0, n_steps + 1)
    with torch.no_grad():
        for p, q in zip(P[:-1], P[1:]):
            # >>> SOLUTION
            v = net(x, p, c)
            x_e = x + (q - p) * v
            x = x + 0.5 * (q - p) * (v + net(x_e, q, c))
            # === STUB
            #| raise NotImplementedError("TODO")
            # <<< END
    return x.numpy()

def train(conditional, width, steps, seed, batch=1024, lr=3e-3):
    torch.manual_seed(seed)
    net = Velocity(3 if conditional else 0, width)
    theta, Y = simulate(400_000, np.random.default_rng(seed))
    X, C = T(standard(theta)), T(context(Y))
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    mean_net = [p.detach().clone() for p in net.parameters()]
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        j = torch.randint(0, len(X), (batch,), generator=g)
        phi = torch.rand(batch, 1, generator=g) * np.pi / 2
        loss = loss_fn(net, X[j], C[j] if conditional else None, phi, torch.randn(batch, 2, generator=g))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for m, p in zip(mean_net, net.parameters()):
                m.lerp_(p, 0.005)                             # running average of the weights
    with torch.no_grad():
        for m, p in zip(mean_net, net.parameters()):
            p.copy_(m)
    return net

cond = train(True, 96, 4000, seed=1)

# %% [markdown]
# Three observations, and three routes to their posterior: the grid (exact up to the cell size), NUTS in `numpyro`, and 4000 draws from the network. The distance between two sets of draws of $F$ is the Wasserstein-1 distance $\int\lvert F_1 - F_2\rvert$ between distribution functions, in units of $F$.

# %%
import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

def retrieval(y1, y2, L):
    F = numpyro.sample("F", dist.MixtureSameFamily(dist.Categorical(probs=W), dist.Normal(MU, SIG)))
    z = numpyro.sample("z", dist.Normal(0, 1))                # delta = 0.004 z
    d = SD_D * z
    # >>> SOLUTION
    numpyro.sample("y1", dist.Normal(F + (L - F) * d / (1 - D0), K1 * L), obs=y1)
    numpyro.sample("y2", dist.Normal(d / SD_P, 1.0), obs=y2 / SD_P)
    # === STUB
    #| raise NotImplementedError("TODO: the two likelihood terms")
    # <<< END

CASES = {"healthy": (2.2, -0.002, 220.0), "ambiguous": (1.2, 0.0, 155.0), "dark target": (0.6, 0.002, 100.0)}
mcmc = MCMC(NUTS(retrieval), num_warmup=500, num_samples=4000, num_chains=2, chain_method="sequential", progress_bar=False)
results["b1"] = {}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for k, (name, y) in enumerate(CASES.items()):
    p = grid_posterior(y)
    pF = p.sum(1)
    cdf = np.cumsum(pF)
    w1 = lambda s: float(np.abs(np.searchsorted(np.sort(s), Fg, side="right") / len(s) - cdf).sum() * (Fg[1] - Fg[0]))
    mcmc.run(jax.random.PRNGKey(k), *y)
    S = mcmc.get_samples(group_by_chain=True)
    rhat = float(numpyro.diagnostics.split_gelman_rubin(np.asarray(S["F"])))
    ess = float(numpyro.diagnostics.effective_sample_size(np.asarray(S["F"])))
    hmc = np.column_stack([np.asarray(S["F"]).ravel(), SD_D * np.asarray(S["z"]).ravel()])
    net = physical(flow_sample(cond, T(context(np.array([y]))).repeat(4000, 1), torch.Generator().manual_seed(k)))
    m = grid_moments(np.array([y]))
    row = dict(grid=[float(m[0][0, 0]), float(m[1][0, 0])], hmc=[float(hmc[:, 0].mean()), float(hmc[:, 0].std())], net=[float(net[:, 0].mean()), float(net[:, 0].std())],
               low=[float(pF[Fg < 1.05].sum()), float((hmc[:, 0] < 1.05).mean()), float((net[:, 0] < 1.05).mean())],
               corr=[float(np.corrcoef(hmc.T)[0, 1]), float(np.corrcoef(net.T)[0, 1])], w1=[w1(hmc[:, 0]), w1(net[:, 0])], rhat=rhat, ess=ess)
    results["b1"][name] = row
    print(f"{name:12s} mean, sd of F: grid {row['grid'][0]:.3f} {row['grid'][1]:.3f} | HMC {row['hmc'][0]:.3f} {row['hmc'][1]:.3f} | network {row['net'][0]:.3f} {row['net'][1]:.3f}"
          f" | P(F < 1.05) {row['low'][0]:.3f} {row['low'][1]:.3f} {row['low'][2]:.3f} | W1 to grid: HMC {row['w1'][0]:.3f}, network {row['w1'][1]:.3f} | split R-hat {rhat:.3f}, ESS {ess:.0f}")
    ax = axes[k]
    ax.hist(net[:, 0], 50, density=True, color="0.8", label="network")
    ax.hist(hmc[:, 0], 50, density=True, histtype="step", color="C1", label="HMC")
    ax.plot(Fg, pF / (Fg[1] - Fg[0]), "k", lw=1.5, label="grid")
    ax.set(title=name, xlabel="$F$", ylabel="density" if k == 0 else "")
axes[0].legend(frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** What did the network need that the sampler did not, and what does it offer in return? What does agreement in these three cases not show?

# %% [markdown] solution
# **Answer.** All three routes agree within Monte Carlo error. The largest difference, for the ambiguous case, is 0.027 between the HMC and the grid mean of $F$; the 8000 draws of the chains move between two humps and are worth about 800 independent ones, so the chain's own standard error is 0.019 and the difference is 1.4 of them. A reference is not exact because it is called a reference; here the grid is the best of the three.
#
# The network needed draws from the joint distribution, 400 000 of them, and a training run, but never a likelihood value. HMC needed the likelihood and its gradient, and starts afresh for every observation. Once trained, the network returns draws for any observation in its range at the cost of 40 evaluations per draw. Three hand-picked observations show that the network can represent a unimodal and a skewed or two-component posterior; they say nothing about the other observations, in particular at the edges of the range where training pairs are few. That is a question about the average over observations, which the next part addresses, and which amortisation makes affordable.

# %% [markdown]
# ## B2. A thousand observations (0.75 h)
#
# Draw 1000 pairs $(\theta^\ast, y^\ast)$ from the simulator and 39 members per observation from the network. Report, for $F$, $\delta$ and the **apparent signal** $q = F + (L_\text{out} - F)\,\delta/0.6$ (the combination the camera measures):
#
# 1. the rank histogram of the truth among the members (simulation-based calibration, Week 2.6) in 8 bins of five ranks, with its chi-square p-value;
# 2. the coverage of the interval from the smallest to the largest member. What is its nominal value?
# 3. the ratio of the mean ensemble variance to the mean grid variance.

# %%
N, MM = 1000, 39
theta_star, Y_star = simulate(N, np.random.default_rng(2024))

def three(theta, L):
    return np.stack([theta[..., 0], theta[..., 1], apparent(theta, L)], axis=-1)

def assess(theta_ens, theta_true, Y, sd_grid):
    """theta_ens (n, M, 2) in physical units. Ranks, coverage of [min, max], variance ratio for F, delta, q."""
    M = theta_ens.shape[1]
    ens, tru = three(theta_ens, Y[:, None, 2]), three(theta_true, Y[:, 2])
    out = {}
    for j, name in enumerate(("F", "delta", "q")):
        # >>> SOLUTION
        h = ev.rank_histogram(ens[..., j], tru[:, j], rng=0)
        bins = h.reshape(-1, 5).sum(1)
        cov = ev.coverage(ens[..., j].min(1), ens[..., j].max(1), tru[:, j])
        ratio = ens[..., j].var(1, ddof=1).mean() / np.mean(sd_grid[:, j] ** 2)
        # === STUB
        #| bins = ...           # TODO: counts of the ranks in groups of five
        #| cov = ...            # TODO: ev.coverage of [smallest, largest member]
        #| ratio = ...          # TODO
        # <<< END
        out[name] = dict(bins=bins.tolist(), p=float(stats.chisquare(bins).pvalue), coverage=cov["coverage"], ci=cov["ci"], var_ratio=float(ratio))
    return out

def show(label, a):
    for name, r in a.items():
        print(f"{label:22s} {name:6s} ranks {str(r['bins']):46s} p = {r['p']:.1e}  coverage {r['coverage']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  variance ratio {r['var_ratio']:.3f}")

mean_grid, sd_grid = grid_moments(Y_star)
ens_cond = physical(flow_sample(cond, T(np.repeat(context(Y_star), MM, 0)), torch.Generator().manual_seed(5))).reshape(N, MM, 2)
results["b2"] = assess(ens_cond, theta_star, Y_star, sd_grid)
show("conditional network", results["b2"])
results["b2"]["sd_F"] = float(np.sqrt(np.mean(sd_grid[:, 0] ** 2)))
results["b2"]["sd_q"] = float(np.sqrt(np.mean(sd_grid[:, 2] ** 2)))
results["b2"]["rmse_mean_F"] = float(np.sqrt(np.mean((ens_cond[..., 0].mean(1) - mean_grid[:, 0]) ** 2)))
results["b2"]["mc_floor"] = results["b2"]["sd_F"] / np.sqrt(MM)
print("ensemble mean of F against the grid mean: rms difference", round(results["b2"]["rmse_mean_F"], 4), "; expected from 39 exact draws", round(results["b2"]["mc_floor"], 4))

# %% [markdown]
# **Stop and explain.** What is established by this, and what is not?

# %% [markdown] solution
# **Answer.** Outcome and members are exchangeable if the members are posterior draws, so the truth lies outside all 39 with probability $2/40$: the nominal value is 95 %, exactly, without any estimate of a quantile. Ranks and coverage agree with it within the sampling error of 1000 cases, and the ensemble mean differs from the grid mean by no more than 39 exact draws would.
#
# Established: on average over the simulator's prior, at a resolution of a few per cent in width, the network samples the simulator's posterior. Not established: that it does so for each observation; that it would outside the training range; and, as in Week 2.6, anything about the instrument.

# %% [markdown]
# ## B3. Guiding an unconditional prior (1.25 h)
#
# Now train a network on the **prior alone**: it never sees data. At sampling time the likelihood enters as guidance. With $\hat{\mathbf x}_0(\mathbf x_t)$ and its Jacobian $J_t = \partial\hat{\mathbf x}_0/\partial\mathbf x_t$, the whitened residual $\mathbf r = R^{-1/2}\big(\mathbf y - f(\hat{\mathbf x}_0)\big)$ and the whitened sensitivity $H = R^{-1/2}\,\partial f/\partial\mathbf x_0$:
#
# - `"dps"`: $\mathbf g = J_t^\top H^\top\mathbf r$;
# - `"cov"`: $\mathbf g = J_t^\top H^\top(I + HC_tH^\top)^{-1}\mathbf r$ with $C_t = (s^2/a)\,J_t$, the covariance of $\mathbf x_0$ given $\mathbf x_t$ (second-order Tweedie).
#
# Write `guidance`. To keep two errors apart, run both with the **exact** prior denoiser (available because the prior is a Gaussian mixture) and with the learned one.

# %%
def exact_prior(x, phi):
    """Posterior mean x0(x_t) and Jacobian for the known prior: mixture in F, normal in delta."""
    a, s = np.cos(phi), np.sin(phi)
    mk, sk, V = T((MU - MF) / SF), T(SIG / SF), a**2 * T(SIG / SF) ** 2 + s**2
    z = x[:, :1] - a * mk
    w = torch.softmax(T(np.log(W)) - 0.5 * torch.log(V) - 0.5 * z**2 / V, 1)
    slope, sc = a * sk**2 / V, -z / V
    mm = mk + slope * z
    jF = (w * slope).sum(1) + (w * mm * (sc - (w * sc).sum(1, keepdim=True))).sum(1)
    x0 = torch.stack([(w * mm).sum(1), a * x[:, 1]], 1)
    return x0, torch.diag_embed(torch.stack([jF, torch.full_like(jF, a)], 1))

def learned_prior(net):
    def f(x, phi):
        x = x.detach().requires_grad_(True)
        x0 = to_x0(x, net(x, phi), phi)
        J = torch.stack([torch.autograd.grad(x0[:, k].sum(), x, retain_graph=(k == 0))[0] for k in (0, 1)], 1)
        return x0.detach(), J
    return f

def guidance(x0, J, r, H, a, s, mode):
    """Shapes: x0 (n, 2), J and H (n, 2, 2), r (n, 2). Returns the guidance (n, 2)."""
    # >>> SOLUTION
    if mode == "cov":
        C = s**2 / a * 0.5 * (J + J.transpose(1, 2))
        r = torch.linalg.solve(torch.eye(2) + H @ C @ H.transpose(1, 2), r)
    return (J.transpose(1, 2) @ (H.transpose(1, 2) @ r[:, :, None]))[:, :, 0]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def guided_sample(prior, Y, M, mode, noise=1.0, n_steps=400, seed=7):
    """Ancestral sampler with guidance. Returns an array (n, M, 2) in physical units."""
    y1, y2, L = (T(np.repeat(Y[:, k], M)) for k in range(3))
    s1, s2 = noise * K1 * L, noise * SD_P
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(y1), 2, generator=g)
    P = np.linspace(np.pi / 2 - 0.01, 0, n_steps + 1)
    for p, q in zip(P[:-1], P[1:]):
        a, s, a2, s2_ = np.cos(p), np.sin(p), np.cos(q), np.sin(q)
        x0, J = prior(x, p)
        F, d = MF + SF * x0[:, 0], SD_D * x0[:, 1]
        r = torch.stack([(y1 - F - (L - F) * d / (1 - D0)) / s1, (y2 - d) / s2], 1)
        H = torch.zeros(len(x), 2, 2)
        H[:, 0, 0], H[:, 0, 1], H[:, 1, 1] = SF * (1 - d / (1 - D0)) / s1, SD_D * (L - F) / (1 - D0) / s1, SD_D / s2
        x0 = x0 + s**2 / a * guidance(x0, J, r, H, a, s, mode)
        rho = a / a2
        v = s**2 - rho**2 * s2_**2
        x = (rho * s2_**2 * x + a2 * v * x0) / s**2 + np.sqrt(v) * s2_ / s * torch.randn(x.shape, generator=g)
    return physical(x.detach().numpy().astype(float)).reshape(len(Y), M, 2)

def grid_draws(Y, M, rng):
    """Draws from the grid posterior, uniform within a cell: the reference ensemble."""
    out = np.empty((len(Y), M, 2))
    for i, y in enumerate(Y):
        k = rng.choice(FF.size, M, p=grid_posterior(y).ravel())
        out[i] = np.column_stack([FF.ravel()[k], DD.ravel()[k]])
    return out + (rng.random(out.shape) - 0.5) * [Fg[1] - Fg[0], dg[1] - dg[0]]

uncond = train(False, 64, 2500, seed=2)
ens = {"grid": grid_draws(Y_star, MM, np.random.default_rng(8)), "conditional network": ens_cond}
for mode in ("dps", "cov"):
    ens[f"{mode}, exact prior"] = guided_sample(exact_prior, Y_star, MM, mode)
SUB = 150                                                     # the learned prior needs back-propagation: fewer cases
results["b3"] = {"table": {}, "learned": {}}
for name, e in ens.items():
    results["b3"]["table"][name] = assess(e, theta_star, Y_star, sd_grid)
    show(name, results["b3"]["table"][name])
print(f"first {SUB} observations, exact against learned prior")
for mode in ("dps", "cov"):
    a_ex = assess(guided_sample(exact_prior, Y_star[:SUB], MM, mode), theta_star[:SUB], Y_star[:SUB], sd_grid[:SUB])
    a_le = assess(guided_sample(learned_prior(uncond), Y_star[:SUB], MM, mode), theta_star[:SUB], Y_star[:SUB], sd_grid[:SUB])
    results["b3"]["learned"][mode] = {j: [a_ex[j]["var_ratio"], a_le[j]["var_ratio"]] for j in ("F", "delta", "q")}
    print(mode, {j: np.round(v, 3).tolist() for j, v in results["b3"]["learned"][mode].items()})

# %% [markdown]
# The same four ensembles under the scores, each compared with the draws from the grid on the same observations. The energy score uses the standardised unknowns.

# %%
def scores(e):
    f, t = three(e, Y_star[:, None, 2]), three(theta_star, Y_star[:, 2])
    return dict(crps_F=fair_crps(f[..., 0], t[:, 0]), ordinary_F=ev.crps_ensemble(f[..., 0], t[:, 0]), crps_q=fair_crps(f[..., 2], t[:, 2]),
                energy=energy_score(standard(e), standard(theta_star)))

ref = scores(ens["grid"])
results["b3"]["scores"] = {}
for name, e in ens.items():
    sc = scores(e)
    row = {k: [float(v.mean()), float((v - ref[k]).mean()), float((v - ref[k]).std() / np.sqrt(N))] for k, v in sc.items()}
    results["b3"]["scores"][name] = row
    print(f"{name:22s}", "  ".join(f"{k} {v[0]:.4f} ({v[1]:+.4f} +- {v[2]:.4f})" for k, v in row.items()))

# A change of instrument: both noise levels doubled. The guidance is told; the conditional network was trained at the old level.
theta2, Y2 = simulate(N, np.random.default_rng(2025), noise=2.0)
_, sd2 = grid_moments(Y2, noise=2.0)
shifted = {"conditional network": physical(flow_sample(cond, T(np.repeat(context(Y2), MM, 0)), torch.Generator().manual_seed(6))).reshape(N, MM, 2),
           "cov, exact prior": guided_sample(exact_prior, Y2, MM, "cov", noise=2.0)}
results["b3"]["noise doubled"] = {k: assess(e, theta2, Y2, sd2) for k, e in shifted.items()}
for k, a in results["b3"]["noise doubled"].items():
    show(k + " x2", a)

# %% [markdown]
# **Stop and explain.** Where is the error of DPS visible and where does it hide? How much of it is due to the learned prior? When would you choose guidance over the conditional network?

# %% [markdown] solution
# **Answer.** In the apparent signal $q$, the direction the camera measures: the DPS ensemble has 0.51 of the correct variance, the interval from the smallest to the largest member covers 84 % instead of 95 %, and the rank histogram is U-shaped with a p-value of order $10^{-28}$. In $F$ alone the same ensemble has 0.87 of the variance and passes the chi-square test ($p = 0.35$), because much of the posterior variance of $F$ lies along the direction the data do not resolve, where the prior decides and DPS makes little error. Anyone who checks the ranks of the variable of interest alone would have passed this sampler. The fair CRPS of $F$ does not separate it from the reference on 1000 observations ($+0.0001 \pm 0.0023$); the CRPS of $q$ does ($+0.0056 \pm 0.0018$). Near the optimum a proper score changes only in second order with the spread, and a rank histogram in first order.
#
# The learned prior is not the cause: with the exact prior the variance ratios are the same to about 0.01. The covariance correction repairs $q$ (0.98) and leaves a small excess in $F$ (1.07). It is exact for a Gaussian $p(\mathbf x_0 \mid \mathbf x_t)$, and the population here is a mixture.
#
# Guidance needs no retraining when the instrument changes. With both noise levels doubled, the corrected sampler is told the new level and stays calibrated, while the conditional network answers for the old instrument: 0.30 of the variance of $q$ and 71 % coverage. The alternative is to train the conditional network with the noise level as an input. The conditional network wins where the likelihood cannot be evaluated, where the observation model is fixed, and in the cost per draw (40 evaluations without derivatives against 400 with them).

# %% [markdown]
# ## B4. Reproduction in small: the error against the noise (0.25 h)
#
# Chung et al. bound the error of replacing $p(y \mid x_t)$ by $p(y \mid \hat x_0)$ and remark that it can approach zero as the measurement noise grows. The claim is about the likelihood at one $x_t$. Test its consequence for the samples: multiply both noise levels by ½, 1, 2, 4 and 8 and record the variance ratios of the DPS ensemble, with the exact prior so that no network error enters. 300 observations each. The last column applies the closed form of A1 to $q$, with $1 + \lambda$ the ratio of its prior to its mean posterior variance.

# %%
STEPS = {0.5: 1600, 1.0: 400, 2.0: 200, 4.0: 200, 8.0: 200}          # guidance stiffness grows as 1 / noise^2
results["b4"] = {}
print("noise factor | DPS variance ratio F, delta, q | corrected: F, delta, q | DPS coverage of q | lambda of q, variance ratio from the closed form of A1")
for c in (0.5, 1.0, 2.0, 4.0, 8.0):
    th, Yc = simulate(300, np.random.default_rng(int(10 * c)), noise=c)
    _, sdc = grid_moments(Yc, noise=c)
    row = {}
    for mode in ("dps", "cov"):
        # >>> SOLUTION
        a = assess(guided_sample(exact_prior, Yc, MM, mode, noise=c, n_steps=STEPS[c]), th, Yc, sdc)
        # === STUB
        #| a = ...                 # TODO: guided samples with the exact prior, STEPS[c] steps, assessed against the grid
        # <<< END
        row[mode] = [a[j]["var_ratio"] for j in ("F", "delta", "q")]
        row[mode + "_cover_q"] = a["q"]["coverage"]
    var_q = SF**2 + SD_D**2 * np.mean((Yc[:, 2] - MF) ** 2 + SF**2) / (1 - D0) ** 2     # prior variance of q, averaged over L_out
    lam = float(var_q / np.mean(sdc[:, 2] ** 2) - 1)                                   # information ratio, as lambda in A1
    row["lam"], row["law"] = lam, float((1 + lam) * dps_law(0.0, lam)[1])
    results["b4"][str(c)] = row
    print(f"{c:12.1f} | {np.round(row['dps'], 3)} | {np.round(row['cov'], 3)} | {row['dps_cover_q']:.3f} | {lam:6.2f} {row['law']:.3f}")

# %% [markdown]
# **Stop and explain.** Does the claim reproduce? What does it imply for the use of the method with a good instrument?

# %% [markdown] solution
# **Answer.** It does, for the samples as well: the variance ratio of $q$ rises from 0.51 to 0.97, and its coverage from between 0.81 and 0.85 at the two smallest noise levels to 0.95 at the largest. The closed form of A1, which knows nothing of mixtures or of the product $F\,\delta$, predicts all five ratios to within 0.03 from the single number $\lambda$. The corrected guidance stays within 0.03 of 1 for $q$ at every noise level; its excess in $F$ is largest (1.16) at the smallest noise.
#
# Read from the other end, the result is a warning. Large noise means that the data hardly change the prior, and then any guidance does little harm. The better the instrument, the closer DPS comes to reporting half the correct variance in the measured directions. For a Gaussian prior the error of the variance is on the overconfident side at every noise level (notes, section 5).
#
# This is a two-dimensional problem with a stochastic sampler and the guidance weight of the derivation. The published method normalises its step by the norm of the residual and tunes a constant; this lab does not test that heuristic, nor images.

# %%
save_results(results)
