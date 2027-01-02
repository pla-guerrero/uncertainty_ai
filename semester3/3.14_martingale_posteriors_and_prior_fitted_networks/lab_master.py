# %% [markdown]
# # Lab 3.14 — Martingale posteriors and prior-fitted networks
#
# **Practice, 6 h.** Part A (from scratch, about 2 h): predictive resampling with the empirical predictive, with a conjugate model, and with a predictive that is not a martingale. Part B (torch, about 2.5 h): train a small prior-fitted network on a prior whose posterior predictive is known, and measure the gap. Part C (scikit-learn and your networks, about 1.5 h): small tabular regressions, inside and outside the training prior, against a Gaussian process and split conformal.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.14` marks it.
#
# **What is synthetic here.** Everything. The values of Part A, the prior of Part B and the scene of Part C are teaching models generated in this notebook. **TabPFN is not run**: its weights could not be downloaded where this lab was written. The networks trained here have the same training principle and are far smaller; no number below is a statement about TabPFN.

# %%
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from torch import nn

from uqcourse.evaluation import interval_score, log_score_gaussian
from uqcourse.labs import save_results

T_START = time.time()
torch.set_num_threads(1)
rng = np.random.default_rng(314)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Predictive resampling with the empirical predictive
#
# Twenty-five plots have retrieved fluorescence values $y_1, \dots, y_n$ (synthetic, skewed). The quantity of interest is a functional of the population, such as its mean.
#
# **Predictive resampling**: draw $y_{n+1}$ from the predictive given $y_{1:n}$, append it, draw $y_{n+2}$ from the predictive given $y_{1:n+1}$, and so on up to $y_N$; compute the functional of the completed population; repeat for many paths.
#
# With the empirical predictive, the next value is a copy of a uniformly chosen earlier value (original or already resampled): a Pólya urn.
#
# 1. Implement `urn_paths`: for each path, the indices $0, \dots, n-1$ of the original values that the $N$ entries copy.
# 2. Implement `bayesian_bootstrap_weights`: rows of Dirichlet$(1, \dots, 1)$ weights, from normalised exponential variables.
# 3. Compare the two distributions of the mean with each other, with the ordinary bootstrap, and with the exact standard deviations of the notes: $s_n/\sqrt{n+1}$ for the limit, $s_n\sqrt{(N-n)/((n+1)N)}$ after $N$ values, $s_n/\sqrt n$ for the ordinary bootstrap ($s_n^2$ with divisor $n$).

# %%
def urn_paths(n, N, paths, rng):
    """Integer array (paths, N): entry i < n is i; every later entry copies a uniformly chosen earlier entry."""
    # >>> SOLUTION
    h = np.empty((paths, N), dtype=np.int16)
    h[:, :n] = np.arange(n)
    rows = np.arange(paths)
    for i in range(n, N):
        h[:, i] = h[rows, rng.integers(0, i, paths)]
    return h
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def bayesian_bootstrap_weights(n, draws, rng):
    """(draws, n) weights, each row Dirichlet(1, ..., 1)."""
    # >>> SOLUTION
    e = rng.exponential(size=(draws, n))
    return e / e.sum(1, keepdims=True)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

n, PATHS, N_END = 25, 4000, 2000
y = 1.5 * np.exp(0.5 * rng.standard_normal(n) - 0.125)
s_n = y.std()                                                       # divisor n
H = urn_paths(n, N_END, PATHS, rng)
W = bayesian_bootstrap_weights(n, 20_000, rng)
mean_urn, mean_bb = y[H].mean(1), W @ y
mean_boot = y[rng.integers(0, n, (20_000, n))].mean(1)
w_first = (H == 0).mean(1)                                          # final share of the first value
results["a1"] = dict(
    ybar=float(y.mean()), s_n=float(s_n), sd_urn=float(mean_urn.std()), sd_bb=float(mean_bb.std()), sd_boot=float(mean_boot.std()),
    sd_limit=float(s_n / np.sqrt(n + 1)), sd_N=float(s_n * np.sqrt((N_END - n) / ((n + 1) * N_END))), sd_boot_exact=float(s_n / np.sqrt(n)),
    mean_urn=float(mean_urn.mean()), mean_bb=float(mean_bb.mean()),
    ks_means=float(stats.ks_2samp(mean_urn, mean_bb).statistic), ks_weight=float(stats.kstest(w_first, stats.beta(1, n - 1).cdf).statistic),
    sd_after={str(N): float(y[H[:, :N]].mean(1).std() / (s_n / np.sqrt(n + 1))) for N in (30, 50, 100, 2000)},
    new_values=bool(len(np.unique(H)) > n))
a = results["a1"]
print(f"mean of the sample {a['ybar']:.3f}, s_n {a['s_n']:.3f}")
print(f"sd of the mean: urn {a['sd_urn']:.4f} (exact {a['sd_N']:.4f})   Bayesian bootstrap {a['sd_bb']:.4f} (exact {a['sd_limit']:.4f})"
      f"   ordinary bootstrap {a['sd_boot']:.4f} (exact {a['sd_boot_exact']:.4f})")
print(f"KS distance urn against Bayesian bootstrap {a['ks_means']:.3f}; share of value 1 against Beta(1, {n - 1}) {a['ks_weight']:.3f}")
print("sd after N values, as a fraction of the limit:", {k: round(v, 3) for k, v in a["sd_after"].items()})

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(np.arange(n, N_END + 1), (np.cumsum(y[H[:30]], 1) / np.arange(1, N_END + 1))[:, n - 1:].T, lw=0.7, color="tab:blue", alpha=0.6)
ax[0].set(xscale="log", xlabel="N", ylabel="mean of the first N values", title="30 paths of predictive resampling")
b = np.linspace(mean_bb.min(), mean_bb.max(), 50)
ax[1].hist(mean_urn, b, density=True, alpha=0.5, label="urn"); ax[1].hist(mean_bb, b, density=True, histtype="step", color="k", label="Dirichlet weights")
ax[1].set(xlabel="mean fluorescence", title="posterior of the mean"); ax[1].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** No prior and no likelihood were written down. Where does the spread of the left-hand figure come from, and why does each path settle? What can this posterior never say about the population?

# %% [markdown] solution
# **Answer.** The spread is the uncertainty about the values not yet seen: each path is one completion of the population, and the functional is a fixed number once the population is complete. A path settles because its next step is a draw from its own current average: the running mean is a martingale with steps of order $1/N$, whose variances sum to a finite total. Early draws matter most: after 50 values half of the limiting variance has been generated. The posterior puts all its mass on the observed values, since a copy of a copy is still one of the original 25. It gives probability zero to any new value, so it has nothing to say about the maximum of the population or about tails beyond the sample.

# %% [markdown]
# ## A2. Predictive resampling with a conjugate predictive
#
# Model: $y_i \sim \mathcal N(\theta, \sigma^2)$ with $\sigma = 0.6$ known, prior $\theta \sim \mathcal N(1.5, 0.5^2)$, $n = 10$. The posterior is $\mathcal N(m_n, s_n^2)$ (Week 1.9) and the predictive $\mathcal N(m_n, \sigma^2 + s_n^2)$.
#
# 1. Implement `resample_conjugate`: run the chain of posterior predictives to $N$ values and return the final $m_N$ of each path. Nowhere in the function may you draw a $\theta$.
# 2. Compare mean and spread of $m_N$ with the posterior; the exact variance after $N$ values is $s_n^2 - s_N^2$.
# 3. Do the same with the **plug-in** predictive $\mathcal N(\bar y_i, \sigma^2)$, which ignores the uncertainty of the mean, and compare with the flat-prior posterior sd $\sigma/\sqrt n$.

# %%
SIG, M0, S0, n2 = 0.6, 1.5, 0.5, 10

def resample_conjugate(m_n, s2_n, n, N, paths, rng, sigma=SIG):
    """Final posterior means m_N after drawing y_{n+1..N} from successive posterior predictives."""
    # >>> SOLUTION
    m, s2 = np.full(paths, m_n), s2_n
    for _ in range(n, N):
        y_new = m + np.sqrt(sigma**2 + s2) * rng.standard_normal(paths)
        gain = s2 / (s2 + sigma**2)
        m, s2 = m + gain * (y_new - m), s2 * (1 - gain)
    return m
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def resample_plugin(ybar, n, N, paths, rng, sigma=SIG):
    """Final running means when y_{i+1} is drawn from N(running mean, sigma^2)."""
    # >>> SOLUTION
    m = np.full(paths, ybar)
    for i in range(n, N):
        m = m + sigma * rng.standard_normal(paths) / (i + 1)
    return m
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

y2 = 1.9 + SIG * rng.standard_normal(n2)
post_var = lambda k: 1 / (1 / S0**2 + k / SIG**2)
m_n = post_var(n2) * (M0 / S0**2 + y2.sum() / SIG**2)
mN = resample_conjugate(m_n, post_var(n2), n2, N_END, 20_000, rng)
mP = resample_plugin(y2.mean(), n2, N_END, 20_000, rng)
results["a2"] = dict(m_n=float(m_n), s_n=float(np.sqrt(post_var(n2))), mean=float(mN.mean()), sd=float(mN.std()),
                     sd_exact=float(np.sqrt(post_var(n2) - post_var(N_END))), ks=float(stats.kstest(mN, stats.norm(m_n, np.sqrt(post_var(n2))).cdf).statistic),
                     plugin_sd=float(mP.std()), plugin_exact=float(SIG * np.sqrt(np.sum(1 / np.arange(n2 + 1, N_END + 1) ** 2.0))),
                     flat_sd=float(SIG / np.sqrt(n2)), plugin_shift=float(mP.mean() - y2.mean()))
a = results["a2"]
print(f"posterior N({a['m_n']:.3f}, {a['s_n']:.4f}^2); predictive resampling: mean {a['mean']:.3f}, sd {a['sd']:.4f} (exact at N: {a['sd_exact']:.4f}), KS {a['ks']:.3f}")
print(f"plug-in predictive: sd {a['plugin_sd']:.4f} (exact {a['plugin_exact']:.4f}) against {a['flat_sd']:.4f} for the flat-prior posterior")

# %% [markdown]
# **Stop and explain.** The plug-in predictive pretends that the mean is known. Why does the resulting posterior of the mean nevertheless have almost the right width?

# %% [markdown] solution
# **Answer.** The uncertainty of the mean is produced by the resampling, not by the predictive's width. Each drawn value moves the running mean by $\sigma Z/(i + 1)$, and these moves accumulate a variance $\sigma^2\sum_{i \ge n}(i + 1)^{-2} \approx \sigma^2/(n + \tfrac12)$, close to $\sigma^2/n$. The difference is the part the plug-in leaves out: the true predictive at step $i$ has variance $\sigma^2(1 + 1/i)$. The running mean is a martingale here. The predictive distribution as a whole is not (notes, section 5).

# %% [markdown]
# ## A3. A predictive that is not a martingale
#
# Now the variance is unknown too. Use the running mean $\bar y_i$ and the running variance $\hat\sigma_i^2$ (divisor $i$), and draw $y_{i+1} \sim \mathcal N(\bar y_i,\ \kappa^2\hat\sigma_i^2)$. The notes derive
#
# $$\mathbb E\big[\hat\sigma_{i+1}^2 \mid y_{1:i}\big] = \hat\sigma_i^2\,\frac{i}{i+1}\Big(1 + \frac{\kappa^2}{i+1}\Big) .$$
#
# Implement the resampling for $\kappa = 0.8, 1, 1.2$ and for the choice $\kappa_i^2 = (i+1)/i$, starting from $n = 10$ and $\hat\sigma_n^2 = 1$. Report the average of $\hat\sigma_N^2$ over paths at $N = 100$ and $N = 2000$ against the exact product.

# %%
def resample_variance(kappa2, n, marks, paths, rng):
    """Mean over paths of the running variance at each N in `marks`; kappa2 is a function of i."""
    # >>> SOLUTION
    m, v, out = np.zeros(paths), np.ones(paths), {}
    for i in range(n, max(marks)):
        d = np.sqrt(kappa2(i) * v) * rng.standard_normal(paths)
        m, v = m + d / (i + 1), i / (i + 1) * (v + d**2 / (i + 1))
        if i + 1 in marks:
            out[i + 1] = float(v.mean())
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def exact_growth(kappa2, n, N):
    i = np.arange(n, N, dtype=float)
    return float(np.prod(i / (i + 1) * (1 + kappa2(i) / (i + 1))))

results["a3"] = {}
for name, k2 in {"0.8": lambda i: 0.64 + 0 * i, "1.0": lambda i: 1.0 + 0 * i, "1.2": lambda i: 1.44 + 0 * i, "martingale": lambda i: (i + 1) / i}.items():
    sim = resample_variance(k2, 10, (100, 2000), 20_000, rng)
    results["a3"][name] = dict(sim={str(k): v for k, v in sim.items()}, exact={str(N): exact_growth(k2, 10, N) for N in (100, 2000)})
    print(f"kappa {name:>10s}: " + "   ".join(f"N = {N}: {sim[N]:.3f} (exact {exact_growth(k2, 10, N):.3f})" for N in (100, 2000)))

# %% [markdown]
# **Stop and explain.** A predictive whose standard deviation is 20 % too small is a modest error for one forecast. What happens when it is iterated, and what does that imply for resampling with a network's predictive?

# %% [markdown] solution
# **Answer.** The error compounds: the expected variance changes by a factor of about $1 + (\kappa^2 - 1)/i$ per step, so it follows a power law $N^{\kappa^2 - 1}$ and, for $\kappa \ne 1$, has no positive finite limit. The answer then depends on where the resampling is stopped. With $\kappa = 1$ the loss is finite, a factor $n/(n+1)$ in total, and with $\kappa_i^2 = (i+1)/i$ there is none. A network's predictive is only approximately coherent, so its defect must be measured (B3) before its predictive is iterated.

# %% [markdown]
# ## B1. A prior, and its exact posterior predictive
#
# The training prior of the first network: two features $\mathbf x \sim \mathcal N(0, I_2)$, $f \sim \mathcal{GP}(0, k)$ with $k(\mathbf x, \mathbf x') = e^{-\lVert\mathbf x - \mathbf x'\rVert^2/2\ell^2}$, $\ell = 1.5$, and $y = f(\mathbf x) + \varepsilon$, $\varepsilon \sim \mathcal N(0, 0.3^2)$. The second ("broad") network has $\ell$ log-uniform on $[0.5, 3]$ and $\sigma$ log-uniform on $[0.1, 1]$, drawn anew for each dataset.
#
# 1. `sample_prior` is given. Read it.
# 2. Implement `gp_predictive` (Week 2.1) for a batch of datasets: predictive mean and standard deviation of a new **observation**.
# 3. Implement `gaussian_kl`, the divergence $\mathrm{KL}\big(\mathcal N(m, s^2)\,\Vert\,\mathcal N(\mu, v^2)\big)$, which is the gap the derivation predicts.

# %%
JIT = 1e-4                                                # a small extra variance of f, for a stable Cholesky factor

def rbf(a, b, ell):
    return torch.exp(-((a[:, :, None] - b[:, None]) ** 2).sum(-1) / (2 * ell**2))

def sample_prior(B, n_tot, g, broad=False):
    """B datasets of n_tot points: X (B, n_tot, 2) and y (B, n_tot)."""
    X = torch.randn(B, n_tot, 2, generator=g)
    if broad:
        u = torch.rand(B, 2, generator=g)
        ell, sig = 0.5 * 6.0 ** u[:, :1, None], 0.1 * 10.0 ** u[:, 1:]
    else:
        ell, sig = 1.5, 0.3
    L = torch.linalg.cholesky(rbf(X, X, ell) + JIT * torch.eye(n_tot))
    f = (L @ torch.randn(B, n_tot, 1, generator=g))[..., 0]
    return X, f + sig * torch.randn(B, n_tot, generator=g)

def gp_predictive(X, y, Xq, ell=1.5, sig=0.3, evidence=False):
    """Mean and sd of a new observation at Xq (B, q, 2) given X (B, n, 2), y (B, n); optionally log p(y | X)."""
    # >>> SOLUTION
    n = X.shape[1]
    L = torch.linalg.cholesky(rbf(X, X, ell) + (sig**2 + JIT) * torch.eye(n))
    a = torch.linalg.solve_triangular(L, y[..., None], upper=False)
    v = torch.linalg.solve_triangular(L, rbf(X, Xq, ell), upper=False)
    mean, sd = (v * a).sum(1), torch.sqrt(1 + JIT + sig**2 - (v**2).sum(1))
    if evidence:
        logev = -0.5 * (a**2).sum((1, 2)) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1) - 0.5 * n * math.log(2 * math.pi)
        return mean, sd, logev
    return mean, sd
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def gaussian_kl(m, s, mu, v):
    """KL( N(m, s^2) || N(mu, v^2) ), elementwise."""
    # >>> SOLUTION
    return torch.log(v / s) + (s**2 + (m - mu) ** 2) / (2 * v**2) - 0.5
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

GRID = [(0.5 * 6 ** ((i + 0.5) / 7), 0.1 * 10 ** ((j + 0.5) / 7)) for i in range(7) for j in range(7)]

def broad_predictive(X, y, Xq, yq=None):
    """Exact (up to a 7 x 7 midpoint grid) predictive under the broad prior: mean, sd, and log density of yq."""
    parts = [gp_predictive(X, y, Xq, e, s, evidence=True) for e, s in GRID]
    M, S, E = (torch.stack([p[k] for p in parts]) for k in range(3))
    w = torch.softmax(E, 0)[..., None]
    mean = (w * M).sum(0)
    sd = torch.sqrt((w * (S**2 + M**2)).sum(0) - mean**2)
    logp = None if yq is None else torch.logsumexp(torch.log(w) + torch.distributions.Normal(M, S).log_prob(yq), 0)
    return mean, sd, logp

g_eval = torch.Generator().manual_seed(2)
EVAL = {k: sample_prior(400, k + 20, g_eval) for k in (5, 20, 40)}        # context sizes; 20 query points each
with torch.no_grad():
    X, yy = EVAL[20]
    m, s = gp_predictive(X[:, :20], yy[:, :20], X[:, 20:])
    z = (yy[:, 20:] - m) / s
results["b1"] = dict(z_sd=float(z.std()), cover90=float((z.abs() < 1.6449).float().mean()))
print(f"exact predictive on its own prior: sd of z {z.std():.3f}, coverage of 90 % intervals {results['b1']['cover90']:.3f}")

# %% [markdown]
# ## B2. The prior-fitted network
#
# A small transformer. Each context point is one token, embedding $(\mathbf x_i, y_i)$; each query point is one token, embedding $\mathbf x_\ast$. Every token attends to the **context tokens only**, so queries do not see each other. There is no positional encoding, so the output does not depend on the order of the context. The output is a mean and a standard deviation. The module is given.
#
# Implement `train`: in every step draw a context size $n \in \{3, \dots, 40\}$ and a fresh batch of datasets from the prior, predict the 24 query points of each from its $n$ context points, and take a gradient step on the average negative log density of the query outcomes. No dataset is ever used twice. Nothing in the loss refers to the exact predictive.

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.o = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, t, n):
        B, N, d = t.shape
        z = self.n1(t)
        split = lambda a: a.reshape(B, -1, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(z[:, :n]).chunk(2, -1)                       # keys and values: context tokens only
        a = nn.functional.scaled_dot_product_attention(split(self.q(z)), split(k), split(v))
        t = t + self.o(a.transpose(1, 2).reshape(B, N, d))
        return t + self.ff(self.n2(t))

class PFN(nn.Module):
    def __init__(self, d=64, heads=4, layers=3):
        super().__init__()
        self.ex, self.ey = nn.Linear(2, d), nn.Linear(1, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, X, y, Xq):
        n = X.shape[1]
        t = torch.cat([self.ex(X) + self.ey(y[..., None]), self.ex(Xq)], 1)
        for b in self.blocks:
            t = b(t, n)
        o = self.out(t[:, n:])
        return o[..., 0], torch.exp(o[..., 1].clamp(-5, 3))

def mean_gap(net):
    """Average KL from the exact predictive to the network, per context size (narrow prior)."""
    with torch.no_grad():
        return {str(k): float(gaussian_kl(*gp_predictive(X[:, :k], y[:, :k], X[:, k:]), *net(X[:, :k], y[:, :k], X[:, k:])).mean())
                for k, (X, y) in EVAL.items()}

def train(steps, broad, seed, batch=32, lr=2e-3, marks=()):
    """Train a PFN; returns the network and the gap at the steps in `marks`."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    net, log = PFN(), {}
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for step in range(1, steps + 1):
        # >>> SOLUTION
        n = int(torch.randint(3, 41, (1,), generator=g))
        X, y = sample_prior(batch, n + 24, g, broad)
        mu, sd = net(X[:, :n], y[:, :n], X[:, n:])
        loss = (torch.log(sd) + 0.5 * ((y[:, n:] - mu) / sd) ** 2).mean()
        # === STUB
        #| loss = ...   # TODO: context size, batch from the prior, prediction, average negative log density
        # <<< END
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step in marks:
            log[str(step)] = mean_gap(net)
    return net.eval(), log

STEPS = 1500
t0 = time.time()
pfn, curve = train(STEPS, broad=False, seed=0, marks=(50, 150, 500, 1500))
t1 = time.time()
pfn_broad, _ = train(STEPS, broad=True, seed=1)
print(f"training: {t1 - t0:.0f} s and {time.time() - t1:.0f} s; {sum(p.numel() for p in pfn.parameters())} parameters")
results["b2"] = dict(curve=curve, n_parameters=sum(p.numel() for p in pfn.parameters()), datasets=STEPS * 32)
EVAL_KEYS = [str(k) for k in EVAL]
print(f"{'step':>6s} " + " ".join(f"{'KL, n = ' + k:>12s}" for k in EVAL_KEYS))
for s_, row in curve.items():
    print(f"{s_:>6s} " + " ".join(f"{row[k]:12.4f}" for k in EVAL_KEYS))

# %% [markdown]
# **Checking the derivation.** The notes show: expected loss of the network minus expected loss of the exact predictive equals the expected KL divergence. Compute both sides on the evaluation datasets: the left from the query outcomes alone, the right from the closed form. Then look at the interval coverage of the network on its own prior, and at how far its means and standard deviations are from the exact ones. For the broad network, whose exact predictive is a mixture, compute the left-hand side only.

# %%
def normal_logpdf(y, m, s):
    return -0.5 * math.log(2 * math.pi) - torch.log(s) - 0.5 * ((y - m) / s) ** 2

results["b2"]["check"] = {}
with torch.no_grad():
    for k, (X, yy) in EVAL.items():
        m, s = gp_predictive(X[:, :k], yy[:, :k], X[:, k:])
        mu, sd = pfn(X[:, :k], yy[:, :k], X[:, k:])
        yq = yy[:, k:]
        # >>> SOLUTION
        diff = (normal_logpdf(yq, m, s) - normal_logpdf(yq, mu, sd)).mean(1)          # one value per dataset
        kl = gaussian_kl(m, s, mu, sd).mean(1)
        # === STUB
        #| diff = ...   # TODO: per dataset, mean over queries of log p_exact(yq) - log q_network(yq)
        #| kl = ...     # TODO: per dataset, mean over queries of the closed-form divergence
        # <<< END
        results["b2"]["check"][str(k)] = dict(
            loss_gap=float(diff.mean()), se=float((diff - kl).std() / math.sqrt(len(diff))), kl=float(kl.mean()),
            rms_mean=float((((mu - m) / s) ** 2).mean().sqrt()), sd_ratio=float((sd / s).mean()), sd_ratio_spread=float((sd / s).std()),
            cover90=float((((yq - mu) / sd).abs() < 1.6449).float().mean()), nll_exact=float(-normal_logpdf(yq, m, s).mean()))
        c = results["b2"]["check"][str(k)]
        print(f"n = {k:2d}: loss gap {c['loss_gap']:.4f}, mean KL {c['kl']:.4f} (se of the difference {c['se']:.4f}); rms error of the mean {c['rms_mean']:.3f} s,"
              f" sd ratio {c['sd_ratio']:.3f} +- {c['sd_ratio_spread']:.3f}; coverage {c['cover90']:.3f}")
    X, yy = sample_prior(300, 60, torch.Generator().manual_seed(3), broad=True)
    k = 40
    mb, sb, logp = broad_predictive(X[:, :k], yy[:, :k], X[:, k:], yy[:, k:])
    mu, sd = pfn_broad(X[:, :k], yy[:, :k], X[:, k:])
    d = (logp - normal_logpdf(yy[:, k:], mu, sd)).mean(1)
    d_fam = (logp - normal_logpdf(yy[:, k:], mb, sb)).mean(1)
results["b2"]["broad"] = dict(loss_gap=float(d.mean()), se=float(d.std() / math.sqrt(300)), family_gap=float(d_fam.mean()), family_se=float(d_fam.std() / math.sqrt(300)),
                              cover90=float((((yy[:, k:] - mu) / sd).abs() < 1.6449).float().mean()))
b = results["b2"]["broad"]
print(f"broad network, n = 40: loss gap {b['loss_gap']:.4f} +- {b['se']:.4f}, of which the Gaussian output costs {b['family_gap']:.4f} +- {b['family_se']:.4f}; coverage {b['cover90']:.3f}")

# %% [markdown]
# **Stop and explain.** The network never saw a posterior. Why does its output approach one? And which two sources can the remaining gap have, for the narrow and for the broad network?

# %% [markdown] solution
# **Answer.** The loss is the log score of a forecast of $y_\ast$ given $(\mathbf x_\ast, \mathcal D)$, where dataset and outcome are drawn jointly from the prior. The log score is strictly proper, so its minimiser is the conditional distribution of $y_\ast$ given $(\mathbf x_\ast, \mathcal D)$ under that joint distribution, and this conditional distribution is the posterior predictive. The gap is the expected KL divergence. For the narrow prior the exact predictive is Gaussian, so the output family contains it and the whole gap is finite capacity and finite training. For the broad prior the exact predictive is a mixture over length scales and noise levels, so a Gaussian output leaves a gap even with perfect training; the printed split shows how small that part is here.

# %% [markdown]
# ## B3. Is the network's predictive coherent?
#
# A Bayesian predictive is a martingale: averaged over the next observation $y'$ at any $\mathbf x'$, drawn from the current predictive, tomorrow's predictive equals today's. For the first two moments at a query $\mathbf x_\ast$,
#
# $$\mathbb E[m'] = m, \qquad \mathbb E[s'^2] + \mathbb V[m'] = s^2 .$$
#
# 1. Compute both sides for the exact predictive and for the network with $n = 20$ context points, integrating over $y'$ with a 15-point Gauss–Hermite rule. Report the root mean square of $(\mathbb E[m'] - m)/s$ and the mean and spread of the ratio of variances.
# 2. Then use the network as in Part A: append 20 successive draws at $\mathbf x_\ast$ itself, and take the spread over paths of the final mean. For the exact predictive this spread is known from the latent variance $v = s^2 - \sigma^2$: $\sqrt{v^2/(v + \sigma^2/20)}$.

# %%
Z_GH, W_GH = np.polynomial.hermite_e.hermegauss(15)
Z_GH, W_GH = torch.tensor(Z_GH, dtype=torch.float32), torch.tensor(W_GH / W_GH.sum(), dtype=torch.float32)

def martingale_defect(predict, X, y, x_next, xq):
    """Per dataset: (E[m'] - m)/s and (E[s'^2] + V[m'])/s^2 at xq after one observation at x_next."""
    # >>> SOLUTION
    m, s = (a[:, 0] for a in predict(X, y, xq))
    mn, sn = (a[:, 0] for a in predict(X, y, x_next))
    X1 = torch.cat([X, x_next], 1)
    Ms, Ss = [], []
    for z in Z_GH:
        a, b = predict(X1, torch.cat([y, (mn + sn * z)[:, None]], 1), xq)
        Ms.append(a[:, 0]); Ss.append(b[:, 0])
    M, S, w = torch.stack(Ms), torch.stack(Ss), W_GH[:, None]
    Em = (w * M).sum(0)
    return (Em - m) / s, ((w * (S**2 + M**2)).sum(0) - Em**2) / s**2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b3"] = {}
with torch.no_grad():
    X, yy = EVAL[20]
    for name, pred in (("exact", gp_predictive), ("pfn", pfn)):
        dm, rv = martingale_defect(pred, X[:, :20], yy[:, :20], X[:, 20:21], X[:, 21:22])
        results["b3"][name] = dict(rms_mean=float((dm**2).mean().sqrt()), var_ratio=float(rv.mean()), var_spread=float(rv.std()))
        print(f"{name:>6s}: rms of (E[m'] - m)/s {results['b3'][name]['rms_mean']:.5f}; variance ratio {rv.mean():.4f} +- {rv.std():.4f}")

    K, P, T = 60, 50, 20                                        # datasets, paths, forward draws
    g3 = torch.Generator().manual_seed(33)
    Xc, yc, xq = X[:K, :20], yy[:K, :20], X[:K, 20:21]
    m0, s0 = gp_predictive(Xc, yc, xq)
    v = s0[:, 0] ** 2 - 0.3**2
    sd_exact = torch.sqrt(v**2 / (v + 0.3**2 / T))
    XX, YY, xx = (a.repeat_interleave(P, 0) for a in (Xc, yc, xq))
    for _ in range(T):
        mu, sd = pfn(XX, YY, xx)
        y_new = mu + sd * torch.randn(mu.shape, generator=g3)
        XX, YY = torch.cat([XX, xx], 1), torch.cat([YY, y_new], 1)
    final = pfn(XX, YY, xx)[0][:, 0].reshape(K, P)
    ratio = final.std(1) / sd_exact
    start = pfn(Xc, yc, xq)[0][:, 0]
    drift = (final.mean(1) - start) / sd_exact
results["b3"]["resampling"] = dict(ratio_median=float(ratio.median()), ratio_q10=float(ratio.quantile(0.1)), ratio_q90=float(ratio.quantile(0.9)),
                                   drift_rms=float((drift**2).mean().sqrt()), drift_noise=1 / math.sqrt(P), rank_corr=float(stats.spearmanr(final.std(1), sd_exact).statistic))
r = results["b3"]["resampling"]
print(f"20 forward draws: sd of the final mean over the exact value, median {r['ratio_median']:.2f} (10-90 %: {r['ratio_q10']:.2f} to {r['ratio_q90']:.2f}),"
      f" rank correlation {r['rank_corr']:.2f}; drift of the mean {r['drift_rms']:.2f} exact sd (path noise alone gives about {r['drift_noise']:.2f})")

# %% [markdown]
# **Stop and explain.** Permuting the context does not change the network's output. Why does that not make its predictives coherent?

# %% [markdown] solution
# **Answer.** Permutation invariance is a symmetry of one conditional distribution in its conditioning set. Coherence relates *different* conditional distributions: the one with $n$ points must be the average of the ones with $n + 1$ points over the next outcome. Only the minimiser of the loss satisfies this, because it consists of conditionals of one joint distribution; the architecture does not impose it. The trained network violates it by about 0.03 predictive standard deviations in one step, which is less than its distance from the exact predictive (about 0.18). Iterated 20 times, the spread of the final mean is still about right, but its centre has drifted by almost half a posterior standard deviation: the one-step errors do not cancel.

# %% [markdown]
# ## C1. Small tabular regressions of an Earth-observation kind
#
# A **teaching scene**, not a canopy model. Forty reference plots have a light index $p \in [0.3, 1]$, a leaf area index $g \in [0.5, 5]$ and a reference value of fluorescence,
#
# $$F = 3\,p\,(1 - 0.35\,p)\,(1 - e^{-g/2}) + \varepsilon .$$
#
# Three tasks: **smooth** ($\varepsilon$ with sd 0.12), **noisy** (the same with sd 0.50: a poor reference), **step** (sd 0.12, and $F$ is multiplied by 0.4 where $p > 0.65$ and $g < 2.75$: a stand-in for stressed plots with a sharp boundary). Features and target are standardised with the mean and standard deviation of the 40 training plots. After standardisation the smooth task has a noise of about 0.3 and long length scales: close to the training prior of the narrow network, not a draw from it.
#
# Six predictors, all with 90 % intervals for a new **reference value**:
#
# | name | what |
# |---|---|
# | `pfn` | narrow network, 40 context plots, no fitting |
# | `exact` | exact posterior predictive of the narrow prior |
# | `broad` | broad network, 40 context plots, no fitting |
# | `gp` | scikit-learn GP, hyperparameters by marginal likelihood on the 40 plots |
# | `cp_gp` | split conformal: GP mean from 20 plots, absolute residuals of the other 20 |
# | `cp_pfn` | split conformal: narrow network with 20 context plots, score $\lvert y - \mu\rvert/s$ on the other 20 |
#
# Implement the two conformal predictors (Week 2.11). Repeat over 100 datasets with 50 test plots each.

# %%
def scene(task, n, rng):
    p, g = rng.uniform(0.3, 1.0, n), rng.uniform(0.5, 5.0, n)
    F = 3 * p * (1 - 0.35 * p) * (1 - np.exp(-g / 2))
    if task == "step":
        F = np.where((p > 0.65) & (g < 2.75), 0.4 * F, F)
    return np.column_stack([p, g]), F + {"smooth": 0.12, "noisy": 0.50, "step": 0.12}[task] * rng.standard_normal(n)

def fit_gp(X, y):
    kernel = ConstantKernel(1.0, (0.05, 20)) * RBF(1.5, (0.2, 20)) + WhiteKernel(0.1, (1e-3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianProcessRegressor(kernel).fit(X, y)

def use_net(net, X, y, Xq):
    """Mean and sd from a network or from gp_predictive, for one dataset of numpy arrays."""
    with torch.no_grad():
        mu, sd = net(*(torch.tensor(a[None], dtype=torch.float32) for a in (X, y, Xq)))
    return mu[0].numpy().astype(float), sd[0].numpy().astype(float)

def conformal_quantile(scores, alpha=0.1):
    # >>> SOLUTION
    k = int(np.ceil(np.round((len(scores) + 1) * (1 - alpha), 9)))
    return np.inf if k > len(scores) else float(np.sort(scores)[k - 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conformal_intervals(X, y, Xq, kind):
    """Centre and half-width at Xq; the first half of the data trains, the second half calibrates."""
    h = len(y) // 2
    # >>> SOLUTION
    if kind == "cp_gp":
        model = fit_gp(X[:h], y[:h])
        q = conformal_quantile(np.abs(y[h:] - model.predict(X[h:])))
        return model.predict(Xq), np.full(len(Xq), q)
    mu, sd = use_net(pfn, X[:h], y[:h], np.vstack([X[h:], Xq]))
    q = conformal_quantile(np.abs(y[h:] - mu[:h]) / sd[:h])
    return mu[h:], q * sd[h:]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

REPS, N_TR, N_TE, Z90 = 100, 40, 50, 1.6449
METHODS = ("pfn", "exact", "broad", "gp", "cp_gp", "cp_pfn")
results["c1"] = {}
rng_c = np.random.default_rng(3141)
for task in ("smooth", "noisy", "step"):
    rec = {k: dict(cov=[], width=[], iscore=[], ls=[]) for k in METHODS}
    hyp, noise_std = [], []
    for _ in range(REPS):
        X, yy = scene(task, N_TR, rng_c)
        Xt, yt = scene(task, N_TE, rng_c)
        mx, sx, my, sy = X.mean(0), X.std(0), yy.mean(), yy.std()
        noise_std.append({"smooth": 0.12, "noisy": 0.50, "step": 0.12}[task] / sy)
        X, Xt, yy = (X - mx) / sx, (Xt - mx) / sx, (yy - my) / sy
        for k in METHODS:
            sd = None
            if k == "gp":
                model = fit_gp(X, yy)
                mu, sd = model.predict(Xt, return_std=True)
                hyp.append([model.kernel_.k1.k2.length_scale, math.sqrt(model.kernel_.k2.noise_level / model.kernel_.k1.k1.constant_value)])
            elif k.startswith("cp"):
                mu, half = conformal_intervals(X, yy, Xt, k)
            else:
                mu, sd = use_net({"pfn": pfn, "exact": gp_predictive, "broad": pfn_broad}[k], X, yy, Xt)
            if sd is not None:
                half = Z90 * sd
                rec[k]["ls"].append(float(np.mean(log_score_gaussian(my + sy * mu, sy * sd, yt))))
            lo, hi = my + sy * (mu - half), my + sy * (mu + half)
            rec[k]["cov"].append(float(np.mean((yt >= lo) & (yt <= hi))))
            rec[k]["width"].append(float(np.mean(hi - lo)))
            rec[k]["iscore"].append(float(interval_score(lo, hi, yt, 0.1)))
    results["c1"][task] = {k: dict(cov=float(np.mean(r["cov"])), cov_se=float(np.std(r["cov"]) / math.sqrt(REPS)), width=float(np.mean(r["width"])),
                                   iscore=float(np.mean(r["iscore"])), log_score=float(np.mean(r["ls"])) if r["ls"] else None) for k, r in rec.items()}
    results["c1"][task]["gp_hyper"] = dict(ell=float(np.median([h[0] for h in hyp])), noise_to_signal=float(np.median([h[1] for h in hyp])))
    results["c1"][task]["noise_standardised"] = float(np.median(noise_std))
    print(f"\n{task}: true noise in standardised units {np.median(noise_std):.2f}; GP length scale {results['c1'][task]['gp_hyper']['ell']:.2f}, noise over signal {results['c1'][task]['gp_hyper']['noise_to_signal']:.2f} (medians)")
    print("(scores: lower is better)")
    print(f"{'':8s} {'coverage':>9s} {'se':>6s} {'width':>7s} {'int. score':>11s} {'log score':>10s}")
    for k in METHODS:
        r = results["c1"][task][k]
        print(f"{k:8s} {r['cov']:9.3f} {r['cov_se']:6.3f} {r['width']:7.3f} {r['iscore']:11.3f} " + (f"{r['log_score']:10.3f}" if r["log_score"] is not None else f"{'-':>10s}"))

# %% [markdown]
# **Stop and explain.** (i) In the noisy task, is the failure of `pfn` a failure of the network? Which row decides? (ii) Why does more data from the noisy task not help `pfn`? (iii) What does `cp_pfn` repair, and what does it not? (iv) What did widening the prior cost on the smooth task, and what did it buy?

# %% [markdown] solution
# **Answer.** (i) No: `exact`, the perfect posterior predictive of the same prior, fails in the same way. The network has done its job, and the prior is wrong: it says that the noise is 0.3, in every dataset it was ever shown. (ii) The noise level is not something that this prior is uncertain about, so no context can move it. More context narrows the function part of the predictive and leaves the noise part at 0.3. (iii) Split conformal restores marginal coverage for a new plot of the same kind. It does not repair the centre, and it does not make the coverage equal near and away from the step. It pays by using half of the plots for calibration. (iv) On the smooth task the broad network's intervals are wider (by about a fifth) and its interval score is worse by about a tenth: it has to infer a noise level that the narrow prior simply assumes, correctly, and it is less well trained. On the noisy task it recovers nearly all of the coverage, because its prior contains such noise levels and the context identifies them. The step lies outside both priors: no draw of either has a jump. There the narrow network under-covers, the broad one over-covers, and their interval scores are close: neither coverage is a guarantee.

# %% [markdown]
# ## C2. How far outside? A sweep in the noise level
#
# Draw datasets from the GP prior of B1 with $\ell = 1.5$ but with a noise of $\sigma = 0.1, 0.2, 0.3, 0.45, 0.6, 1, 1.5$, 200 datasets each, $n = 40$. Record the coverage of 90 % intervals for both networks. The last value lies outside the range of the broad prior as well.

# %%
SWEEP = (0.1, 0.2, 0.3, 0.45, 0.6, 1.0, 1.5)
g_s = torch.Generator().manual_seed(5)
results["c2"] = dict(narrow=[], broad=[], exact=[])
with torch.no_grad():
    for sig in SWEEP:
        X = torch.randn(200, 60, 2, generator=g_s)
        L = torch.linalg.cholesky(rbf(X, X, 1.5) + JIT * torch.eye(60))
        yy = (L @ torch.randn(200, 60, 1, generator=g_s))[..., 0] + sig * torch.randn(200, 60, generator=g_s)
        for name, net in (("narrow", pfn), ("broad", pfn_broad), ("exact", gp_predictive)):
            mu, sd = net(X[:, :40], yy[:, :40], X[:, 40:])
            results["c2"][name].append(float((((yy[:, 40:] - mu) / sd).abs() < Z90).float().mean()))
print("sigma   " + " ".join(f"{s:6.2f}" for s in SWEEP))
for name in ("narrow", "exact", "broad"):
    print(f"{name:8s}" + " ".join(f"{c:6.3f}" for c in results["c2"][name]))
plt.figure(figsize=(5.5, 3.2))
for name in ("narrow", "broad"):
    plt.plot(SWEEP, results["c2"][name], "o-", label=f"{name} network")
plt.axhline(0.9, color="k", lw=0.8); plt.axvline(0.3, color="tab:blue", ls=":", lw=1); plt.axvspan(0.1, 1.0, color="tab:orange", alpha=0.08)
plt.xscale("log"); plt.xlabel("noise of the task"); plt.ylabel("coverage of 90 % intervals"); plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** A tabular foundation model is offered for your reference plots. What does this sweep tell you to ask before trusting its intervals, and what would you do with twenty plots to spare?

# %% [markdown] solution
# **Answer.** Ask what datasets it was trained on: which noise levels, which smoothness, which dependence between rows. Its intervals are posterior statements under that prior, and outside it they can fail without any sign in the output. A prior that covers many noise levels reads the level from the context: across its range the broad network's coverage stays within a few hundredths to a tenth of the nominal 0.90, where the narrow one falls to less than half. Beyond the edge of its range it fails too. With twenty plots to spare, calibrate: compute the scores of the model on plots it did not see, take the conformal quantile, and check that its factor relative to the model's own interval is near one. The calibration plots must be exchangeable with the plots to be predicted (Weeks 2.11–2.13); neighbouring plots of one flight are not a sample of other flights.

# %% [markdown]
# ## C3. On your own machine: TabPFN itself (optional, untested here)
#
# The package is `tabpfn` (project PriorLabs/TabPFN on GitHub). Its weights are downloaded at first use, after accepting a licence; read the licence, which differs between versions. The calls below follow the project's source as read on 2 January 2027. **They were not executed.**
#
# ```python
# # UNTESTED: pip install tabpfn
# from tabpfn import TabPFNRegressor
# reg = TabPFNRegressor()
# reg.fit(X, y)                                                                # stores the context
# lo, med, hi = reg.predict(X_test, output_type="quantiles", quantiles=[0.05, 0.5, 0.95])
# ```
#
# Add it as a seventh row of C1 (on fewer repetitions), and wrap it in split conformal with the score $\max(q_{0.05} - y,\ y - q_{0.95})$ of Week 2.11. Write down your expectation for the three tasks first.

# %% [markdown]
# ## Save the results

# %%
results["runtime_s"], results["cpu_s"] = time.time() - T_START, time.process_time()
print(f"{results['runtime_s']:.0f} s elapsed, {results['cpu_s']:.0f} s of processor time")
save_results(results)
