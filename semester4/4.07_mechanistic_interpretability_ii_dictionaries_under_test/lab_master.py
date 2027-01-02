# %% [markdown]
# # Lab 4.7 — Dictionaries under test
#
# **Practice, 6.5 h.** Part A, from scratch, where the truth is known: the scalar MAP code and its posterior (A1), sparse coding with a known dictionary against a library solver (A2), the scale degeneracy (A3), sparse autoencoders (SAEs) against controls on synthetic activations (A4), and a harder generator on which a published claim is tested (A5, reproduction). Part B: embeddings of small networks trained here on synthetic Earth-observation (EO) tiles, where the concepts are known and the "true features" of the network are not.
#
# 1. Commit `predictions.md` first.
# 2. Write every part marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.7` marks it.
#
# The activations of part A, the tiles and the networks of part B are **teaching models**. No pretrained weights and no real satellite data are used. The rule of the week: no dictionary is scored without the same score for its controls.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import Lasso
from torch import nn

from uqcourse.labs import save_results

T_START = time.time()
torch.set_num_threads(1)
torch.manual_seed(47)
rng = np.random.default_rng(47)
results = {}

def mean_ci(v):
    """Mean and half-width of a 95 % t interval over independent repetitions."""
    v = np.asarray(v, float)
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))

# %% [markdown]
# ## A1. One code, one atom: the MAP and what it leaves out
#
# $a = z + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma^2)$, prior $z \sim \mathrm{Exponential}$ with mean $b$ (the one-sided Laplace, for codes that cannot be negative). With $\lambda = \sigma^2/b$ the MAP is $(a - \lambda)_+$, and the posterior is $\mathcal N(a - \lambda, \sigma^2)$ cut off at zero.
#
# Implement the two-sided and one-sided soft threshold, and the mean and standard deviation of the posterior in closed form. Check the posterior mean on a grid. Then compute by simulation, for $\sigma = b = 1$: the bias of the MAP for fixed true codes, and the root mean square error of MAP and posterior mean when $z$ is drawn from the prior.

# %%
def soft(a, lam, nonneg=False):
    """Soft threshold: argmin_z (a - z)^2/2 + lam |z|, over z >= 0 if nonneg."""
    # >>> SOLUTION
    return np.maximum(a - lam, 0) if nonneg else np.sign(a) * np.maximum(np.abs(a) - lam, 0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def posterior_moments(a, sigma, b):
    """Mean and sd of z given a, exponential prior of mean b."""
    # >>> SOLUTION
    h = (a - sigma**2 / b) / sigma
    ratio = np.exp(stats.norm.logpdf(h) - stats.norm.logcdf(h))
    return sigma * (h + ratio), sigma * np.sqrt(1 - ratio * (h + ratio))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a1"] = dict(table={}, bias={})
grid = np.linspace(0, 20, 200_001)
print("   a    MAP   post. mean   grid   post. sd")
for a in (0.0, 1.0, 2.0, 4.0):
    dens = np.exp(-0.5 * (a - grid) ** 2 - grid)
    m, s = posterior_moments(a, 1.0, 1.0)
    g = float((grid * dens).sum() / dens.sum())
    results["a1"]["table"][str(a)] = dict(map=float(soft(a, 1.0, True)), mean=float(m), sd=float(s), grid=g)
    print(f"{a:4.1f} {soft(a, 1.0, True):6.2f} {m:10.3f} {g:8.3f} {s:9.3f}")
eps = rng.standard_normal(400_000)
for z in (0.0, 1.0, 3.0, 6.0):
    results["a1"]["bias"][str(z)] = float((soft(z + eps, 1.0, True) - z).mean())
print("bias of the MAP at fixed z:", {k: round(v, 3) for k, v in results["a1"]["bias"].items()})
z = rng.exponential(1.0, eps.size)
a = z + eps
rmse = lambda est: float(np.sqrt(((est - z) ** 2).mean()))
results["a1"].update(rmse_map=rmse(soft(a, 1.0, True)), rmse_mean=rmse(posterior_moments(a, 1.0, 1.0)[0]), map_zero=float((a <= 1).mean()),
                     energy_top5=float((np.sort(z)[-len(z) // 20:] ** 2).sum() / (z**2).sum()))
print(f"rmse MAP {results['a1']['rmse_map']:.3f}, posterior mean {results['a1']['rmse_mean']:.3f}; MAP is exactly zero in {results['a1']['map_zero']:.2f} of the draws, z never")
print(f"share of the energy of exponential draws in their largest 5 %: {results['a1']['energy_top5']:.2f}")

# %% [markdown]
# **Stop and explain.** The MAP says "this feature is off" for a large share of the draws. What does the model that produced this MAP say about the probability that a feature is off?

# %% [markdown] solution
# **Answer.** It says zero. The exponential prior is a density; it gives no mass to the point $z = 0$, so neither does the posterior, for any data. The MAP is exactly zero in 54 % of the draws because the mode of a cut-off normal sits at the edge, not because the model believes in zeros. At $a = 1$ the MAP is 0 and the posterior has mean 0.80 and standard deviation 0.60. "Active" and "inactive" latents are a property of the point estimate. A statement such as "off with probability 0.9" needs a prior with an atom at zero (spike and slab).
#
# The MAP also loses on the loss for which it is used: root mean square error 0.82 against 0.64 for the posterior mean, averaged over the prior. And the prior does not describe features that are rarely on: draws from it carry only 42 % of their energy in the largest 5 %.

# %% [markdown]
# ## A2. Many atoms, known dictionary: sparse coding, shrinkage and refitting
#
# Minimise $\tfrac12\lVert\mathbf x - D\mathbf z\rVert^2 + \lambda\sum_jz_j$ over $\mathbf z \ge 0$ with unit-norm atoms. Implement the accelerated proximal gradient method (FISTA): a gradient step of length $1/L$, $L = \lVert D\rVert_2^2$, then the one-sided soft threshold with $\lambda/L$, then the momentum extrapolation. **Library check:** `sklearn.linear_model.Lasso` with `positive=True` minimises the same objective divided by the number of rows, so `alpha = lam / n`.
#
# On the active set $S$ of the solution, verify $\mathbf z_S = \mathbf z_S^\text{LS} - \lambda\,G_S^{-1}\mathbf 1$ with $G_S = D_S^\top D_S$. Then refit by least squares on $S$ and compare the errors of the active codes.

# %%
def fista(X, D, lam, iters=500):
    """Codes Z (N, m) >= 0 for data X (N, n) and dictionary D (n, m)."""
    L = np.linalg.norm(D, 2) ** 2
    Z = np.zeros((len(X), D.shape[1]))
    Y, t = Z, 1.0
    for _ in range(iters):
        # >>> SOLUTION
        Z_new = soft(Y - (Y @ D.T - X) @ D / L, lam / L, True)
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        Y = Z_new + (t - 1) / t_new * (Z_new - Z)
        Z, t = Z_new, t_new
        # === STUB
        #| raise NotImplementedError("TODO: gradient step, soft threshold, momentum")
        # <<< END
    return Z

objective = lambda X, D, Z, lam: float((0.5 * ((X - Z @ D.T) ** 2).sum(1) + lam * np.abs(Z).sum(1)).mean())

n, m, lam2 = 32, 64, 0.2
D2 = rng.standard_normal((n, m))
D2 /= np.linalg.norm(D2, axis=0)
Z2 = np.zeros((300, m))
for row in Z2:
    row[rng.choice(m, 3, replace=False)] = rng.uniform(1, 2, 3)
X2 = Z2 @ D2.T + 0.05 * rng.standard_normal((300, n))
Zh = fista(X2, D2, lam2)
lib = Lasso(alpha=lam2 / n, positive=True, fit_intercept=False, tol=1e-10, max_iter=100_000).fit(D2, X2.T).coef_
worst, Zr = 0.0, np.zeros_like(Zh)
for i, x in enumerate(X2):
    S = np.flatnonzero(Zh[i] > 1e-8)
    DS = D2[:, S]
    ls = np.linalg.lstsq(DS, x, rcond=None)[0]
    worst = max(worst, np.abs(Zh[i, S] - (ls - lam2 * np.linalg.solve(DS.T @ DS, np.ones(len(S))))).max())
    Zr[i, S] = ls
on = Z2 > 0
off_diag = np.abs(D2.T @ D2 - np.eye(m))
results["a2"] = dict(obj_gap=objective(X2, D2, Zh, lam2) - objective(X2, D2, lib, lam2), max_diff=float(np.abs(Zh - lib).max()), kkt=float(worst),
                     bias=float((Zh - Z2)[on].mean()), bias_refit=float((Zr - Z2)[on].mean()), l0=float((Zh > 1e-8).sum(1).mean()),
                     found=float((Zh[on] > 1e-8).mean()), mu=float(off_diag.max()))
results["a2"]["guarantee"] = float(0.5 * (1 + 1 / results["a2"]["mu"]))
print({k: (f"{v:.2e}" if abs(v) < 1e-3 else round(v, 3)) for k, v in results["a2"].items()})

# %% [markdown]
# **Stop and explain.** (1) The bias of the active codes is not exactly $-\lambda$. Why? (2) Refitting removes most of the bias. Why not train that way? (3) The coherence guarantee covers how many active atoms here, and how many were used?

# %% [markdown] solution
# **Answer.** (1) $-\lambda$ is the bias for orthogonal active atoms. In general it is $-\lambda G_S^{-1}\mathbf 1$ plus the effect of selecting $S$. Here the average is $-0.21$ for $\lambda = 0.2$, close to $-\lambda$ because random atoms in 32 dimensions are nearly orthogonal on average; single samples deviate more. The solution has 3.2 active atoms where the truth has 3. After the refit the bias is $-0.003$.
#
# (2) With the penalty present, the shrunken codes *are* the optimum of the objective. A refit is a second estimator applied afterwards. TopK and gated or thresholded encoders build the separation of "which" and "how much" into the model.
#
# (3) The coherence is 0.55, and the guarantee $\lVert\mathbf z\rVert_0 < \tfrac12(1 + 1/\mu) = 1.4$ covers one active atom. Three were used and all were found. The guarantee is sufficient, not necessary, and for dictionaries of practical size it is silent.

# %% [markdown]
# ## A3. The scale degeneracy
#
# Replace $(D, \mathbf z)$ by $(cD, \mathbf z/c)$: the reconstruction is unchanged and the penalty falls by $c$. Write a sparse autoencoder with encoder $\mathbf z = \mathrm{relu}(W_e(\mathbf x - \mathbf b_d) + \mathbf b_e)$ and decoder $\hat{\mathbf x} = \mathbf b_d + D\mathbf z$. The training function must handle
#
# - `kind`: `"l1"`; `"topk"`, which keeps the $K$ largest pre-activations of each sample; `"batch"`, which keeps the $K B$ largest of a batch of $B$ samples;
# - `dec`: `"trained"`; `"frozen"`, random unit atoms that never move, **with a trained encoder**; `"soft"`, atoms that may move but must keep cosine similarity 0.8 or more with their random start (the soft-frozen control of Korznikov et al.);
# - `norm`: whether the atoms are rescaled to unit length after every step.
#
# For the L1 models $\lambda$ is adjusted slowly during the first 80 % of training until the average number of active latents, $L_0$, equals $K$: models are compared at equal sparsity. All seeds are trained at once, as a batch of independent models.

# %%
unit = lambda D: D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)      # (seeds, n, m), atoms are columns

def activation(u, kind, K):
    """Sparse codes from pre-activations u (seeds, batch, m)."""
    u = torch.relu(u)
    # >>> SOLUTION
    if kind == "topk":
        v, i = u.topk(K, dim=-1)
        return torch.zeros_like(u).scatter(-1, i, v)
    if kind == "batch":
        t = u.flatten(1).topk(K * u.shape[1], dim=-1).values[:, -1]
        return u * (u >= t[:, None, None])
    return u
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def encode(M, X):
    return activation((X - M["bd"]) @ M["W"].transpose(1, 2) + M["be"], M["kind"], M["K"])

def decode(M, Z):
    return M["bd"] + Z @ M["D"].transpose(1, 2)

def train_sae(X, m, kind, K, dec="trained", lam=0.3, adapt=True, norm=True, steps=1200, batch=256, lr=3e-3, seed=0):
    """X: (seeds, N, n). Returns a dict of batched parameters."""
    S, N, n = X.shape
    g, rows = torch.Generator().manual_seed(seed), torch.arange(S)[:, None]
    D0 = unit(torch.randn(S, n, m, generator=g))
    M = dict(D=D0.clone(), W=D0.transpose(1, 2).clone(), be=torch.zeros(S, 1, m), bd=X.mean(1, keepdim=True).clone(), kind=kind, K=K)
    pars = [M[k].requires_grad_() for k in (("W", "be", "bd") if dec == "frozen" else ("D", "W", "be", "bd"))]
    opt = torch.optim.Adam(pars, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, 3 * (1 - s / steps)))
    lam, l0 = torch.full((S,), float(lam)), None
    for s in range(steps):
        x = X[rows, torch.randint(N, (S, batch), generator=g)]
        # >>> SOLUTION
        z = encode(M, x)
        loss = 0.5 * (x - decode(M, z)).pow(2).sum(-1).mean(1)
        if kind == "l1":
            loss = loss + lam * z.sum(-1).mean(1)
        # === STUB
        #| z = ...       # TODO: codes (S, batch, m)
        #| loss = ...    # TODO: one value per seed; half the squared error per sample, plus the penalty for "l1"
        # <<< END
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            if kind == "l1" and adapt and s < 0.8 * steps:
                now = (z > 0).float().sum(-1).mean(1)
                l0 = now if l0 is None else 0.9 * l0 + 0.1 * now
                if s > 50:
                    lam = lam * torch.exp(0.02 * (l0 / K).log().clamp(-1, 1))
            if dec != "frozen" and norm:
                M["D"].copy_(unit(M["D"]))
            if dec == "soft":
                c = (M["D"] * D0).sum(1, keepdim=True)
                M["D"].copy_(torch.where(c < 0.8, 0.8 * D0 + 0.6 * unit(M["D"] - c * D0), M["D"]))
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in M.items()} | dict(lam=lam, loss=loss.detach())

def make_activations(n, m, k, N, sigma, p_min, seed):
    """x = D z + noise. Feature j is on with probability p_j (all equal, or log-uniform over [p_min, 1] and rescaled), lognormal size."""
    g = np.random.default_rng(seed)
    D = g.standard_normal((n, m))
    D /= np.linalg.norm(D, axis=0)
    p = np.full(m, k / m)
    if p_min:
        p = np.exp(g.uniform(np.log(p_min), 0, m))
        for _ in range(100):
            p = np.minimum(p * k / p.sum(), 0.3)
    Z = (g.random((N, m)) < p) * np.exp(0.5 * g.standard_normal((N, m)))
    return dict(D=D, p=p, Z=Z, X=Z @ D.T + sigma * g.standard_normal((N, n)))

as32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
easy = [make_activations(32, 64, 3, 26_000, 0.05, None, s) for s in range(5)]
X_easy = as32(np.stack([e["X"] for e in easy]))
X_tr, X_te = X_easy[:, :20_000], X_easy[:, 20_000:]

results["a3"] = {}
for norm in (True, False):
    M = train_sae(X_tr[:3], 64, "l1", 3, lam=0.3, adapt=False, norm=norm)
    Z = encode(M, X_te[:3])
    r = dict(norm_D=float(M["D"].norm(dim=1).mean()), l1=float(Z.sum(-1).mean()), l0=float((Z > 0).float().sum(-1).mean()),
             mse=float((X_te[:3] - decode(M, Z)).pow(2).sum(-1).mean()), loss=float(M["loss"].mean()))
    r["weighted_l1"] = float((Z * M["D"].norm(dim=1)[:, None]).sum(-1).mean())
    results["a3"]["unit" if norm else "free"] = r
    print("unit atoms" if norm else "free atoms", {k: round(v, 3) for k, v in r.items()})

# %% [markdown]
# **Stop and explain.** What has the free model learned to do with the penalty, and what would happen with longer training?

# %% [markdown] solution
# **Answer.** It has made the atoms long and the codes small. The mean atom length is 3.5 after 1200 steps, the penalty per unit of $\lambda$ is 1.3 instead of 2.2, and the average number of active latents is 19 instead of 5.7: the constraint on sparsity is being dismantled. The objective has no minimum in this direction (its infimum is the unpenalised reconstruction error), so the result depends on when training stops. Its better squared error (0.37 against 0.84) is the effect of a weaker constraint, not of a better dictionary. The quantity that means something is $\sum_j\lVert\mathbf d_j\rVert z_j$, which the rescaling leaves alone. Unit atoms, or that weighted penalty, remove the degeneracy.
#
# In the probabilistic reading it is a symptom of maximising over the codes. If they are integrated out with a fixed prior scale, long atoms mean large predicted variance, and the data determine their length.

# %% [markdown]
# ## A4. Dictionaries against controls, where the features are known
#
# Five generators with different true dictionaries ($n = 32$, 64 features, 3 on average active, all equally frequent). For each: L1 and TopK SAEs with 64 latents, trained and with a frozen random decoder; the first $K$ principal components (PCA); the raw neurons. Scores on held-out samples:
#
# - **EV**, explained variance, and **EV refit**, after least squares on the chosen active set (this removes the shrinkage from the comparison);
# - **recovery**, the share of true features whose best cosine similarity with an atom exceeds 0.9, and the mean best cosine (**MMCS**);
# - **probe**: for the 20 most frequent true features, the area under the ROC curve (AUROC) of the *single best latent* for "is this feature on?". The latent is chosen on training samples, the score is computed on test samples.
#
# Implement the recovery score. Error bars are 95 % $t$ intervals over the five generators.

# %%
def recovery(D_true, D_hat):
    """Best cosine similarity of each true feature (columns, unit length) with any atom."""
    # >>> SOLUTION
    return (D_true.T @ (D_hat / np.linalg.norm(D_hat, axis=0))).max(1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def auroc(S, Y):
    """AUROC of every score column of S (N, m) for every label column of Y (N, c), ties counted half: (m, c)."""
    R = stats.rankdata(S, axis=0)
    n1 = Y.sum(0)
    return (R.T @ Y - n1 * (n1 + 1) / 2) / (n1 * (len(Y) - n1))

def best_latent_probe(S_tr, Y_tr, S_te, Y_te):
    """Test AUROC per concept of the latent (and sign) chosen on training data."""
    A = auroc(S_tr, Y_tr) - 0.5
    j = np.abs(A).argmax(0)
    c = np.arange(Y_tr.shape[1])
    return 0.5 + np.sign(A[j, c]) * (auroc(S_te[:, j], Y_te)[c, c] - 0.5)

def explained(X, R):
    """1 - residual over total variance, per seed."""
    return (1 - (X - R).pow(2).sum((1, 2)) / (X - X.mean(1, keepdim=True)).pow(2).sum((1, 2))).tolist()

def refit(M, X, Z):
    """Least squares on the active set of every sample."""
    S, N, m = Z.shape
    k = int((Z > 0).sum(-1).max())
    idx = Z.topk(k, dim=-1).indices
    mask = Z.gather(-1, idx) > 0
    out = torch.zeros_like(X)
    for s in range(S):
        A = M["D"][s].T[idx[s]] * mask[s][..., None]                    # (N, k, n)
        G = A @ A.transpose(1, 2) + 1e-5 * torch.eye(k) + torch.diag_embed((~mask[s]).float())
        out[s] = M["bd"][s] + (torch.linalg.solve(G, A @ (X[s] - M["bd"][s])[..., None]).transpose(1, 2) @ A)[:, 0]
    return out

def principal_axes(X):
    return [torch.linalg.eigh(torch.cov(x.T))[1].flip(1) for x in X]

def score_synthetic(gens, Xtr, Xte, n_tr, variants, K, m, top=20):
    out, models = {}, {}
    conc = [np.argsort(-g["p"], kind="stable")[:top] for g in gens]
    lab = lambda s, a, b: gens[s]["Z"][a:b][:, conc[s]] > 0
    P, mu = principal_axes(Xtr), Xtr.mean(1, keepdim=True)
    probe = lambda f: [float(best_latent_probe(f(s, Xtr)[:6000], lab(s, 0, 6000), f(s, Xte), lab(s, n_tr, None)).mean()) for s in range(len(gens))]
    for kind, dec in variants:
        M = train_sae(Xtr, m, kind, K, dec)
        Ztr, Zte = encode(M, Xtr[:, :6000]), encode(M, Xte)
        C = np.stack([recovery(g["D"], M["D"][s].numpy()) for s, g in enumerate(gens)])
        hit = C > 0.9
        out[f"{kind} {dec}"] = dict(l0=(Zte > 0).float().sum(-1).mean(1).tolist(), ev=explained(Xte, decode(M, Zte)),
                                    ev_refit=explained(Xte[:, :2000], refit(M, Xte[:, :2000], Zte[:, :2000])),
                                    recovery=hit.mean(1).tolist(), mmcs=C.mean(1).tolist(),
                                    recovery_weighted=[float(h @ g["p"] / g["p"].sum()) for h, g in zip(hit, gens)],
                                    probe=probe(lambda s, X: (Ztr if X is Xtr else Zte)[s].numpy()), lam=M["lam"].tolist())
        models[f"{kind} {dec}"] = (M, Zte, C)
    nan = [float("nan")] * len(gens)
    pca = torch.stack([(x - c) @ V[:, :K] @ V[:, :K].T + c for x, c, V in zip(Xte, mu, P)])
    out["PCA"] = dict(l0=[K] * len(gens), ev=explained(Xte, pca), probe=probe(lambda s, X: ((X[s] - mu[s]) @ P[s]).numpy()),
                      mmcs=[float(recovery(g["D"], np.hstack([V.numpy(), -V.numpy()])).mean()) for g, V in zip(gens, P)],
                      recovery=[float((recovery(g["D"], np.hstack([V.numpy(), -V.numpy()])) > 0.9).mean()) for g, V in zip(gens, P)])
    out["neurons"] = dict(l0=[Xte.shape[-1]] * len(gens), ev=[1.0] * len(gens), probe=probe(lambda s, X: X[s].numpy()),
                          mmcs=[float(np.abs(g["D"]).max(0).mean()) for g in gens], recovery=[float((np.abs(g["D"]).max(0) > 0.9).mean()) for g in gens])
    return out, models

def show(table, cols):
    print(f"{'':16s}" + "".join(f"{c:>19s}" for c in cols))
    for name, r in table.items():
        print(f"{name:16s}" + "".join(f"{mean_ci(r[c])[0]:12.3f} ±{mean_ci(r[c])[1]:5.3f}" if c in r else f"{'-':>19s}" for c in cols))

VARIANTS = [("l1", "trained"), ("l1", "frozen"), ("topk", "trained"), ("topk", "frozen")]
results["a4"], models = score_synthetic(easy, X_tr, X_te, 20_000, VARIANTS, K=3, m=64)
show(results["a4"], ("l0", "ev", "ev_refit", "recovery", "mmcs", "probe"))

# %% [markdown]
# **Shrinkage in the trained models.** For every recovered feature, take the samples where both the feature and its latent are on, and average $\hat z - z$. Compare with $-\lambda$. Then replace the encoder of the trained L1 model by the exact minimiser over the codes (`fista` with the trained dictionary and the same $\lambda$): the difference of the objectives is the **amortisation gap**.

# %%
shrink = {}
for name in ("l1 trained", "topk trained"):
    M, Zte, C = models[name]
    shrink[name] = []
    for s, g in enumerate(easy):
        j_hat = (g["D"].T @ M["D"][s].numpy()).argmax(1)
        zt, zh = g["Z"][20_000:], Zte[s].numpy()[:, j_hat]
        keep = (C[s] > 0.9) & np.ones(64, bool)
        both = (zt[:, keep] > 0) & (zh[:, keep] > 0)
        shrink[name].append(float((zh[:, keep] - zt[:, keep])[both].mean()))
M, Zte, _ = models["l1 trained"]
gap = []
for s in range(5):
    Xc, Ds, lam = (X_te[s, :1000] - M["bd"][s]).double().numpy(), M["D"][s].double().numpy(), float(M["lam"][s])
    Z_opt = fista(Xc, Ds, lam, 300)
    gap.append([objective(Xc, Ds, Zte[s, :1000].double().numpy(), lam), objective(Xc, Ds, Z_opt, lam), float((Z_opt > 1e-8).sum(1).mean())])
results["a4_shrink"] = dict(shrink, lam=M["lam"].tolist(), objective_encoder=[g[0] for g in gap], objective_exact=[g[1] for g in gap], l0_exact=[g[2] for g in gap])
for k, v in results["a4_shrink"].items():
    print(f"{k:20s} {mean_ci(v)[0]:7.3f} ± {mean_ci(v)[1]:.3f}")

# %% [markdown]
# **Stop and explain.** (1) Which scores separate the trained dictionary from the frozen one, and which does so least? (2) Compare L1 and TopK on EV, EV refit and recovery. What does the L1 model get wrong? (3) PCA reconstructs better than the frozen dictionary or worse? What does each of them pay?

# %% [markdown] solution
# **Answer.** (1) Recovery separates them completely: 0.83 (L1) and 0.86 (TopK) against 0.00. MMCS does so less than it seems, because its chance level is not zero: random atoms reach 0.41, and the raw axes 0.42. Explained variance separates (0.83 against 0.34 for TopK). The probe separates too (0.86 against 0.65), but there the frozen SAE is the wrong control to stop at: a single raw neuron reaches 0.80 and a principal component 0.80. The gain of the trained TopK dictionary over the best neuron is $0.057 \pm 0.009$, of the L1 dictionary $0.031 \pm 0.028$. The true features are there, recovered, and a probe alone would have called them a modest improvement.
#
# (2) The amplitudes. L1 explains 0.58 of the variance as trained and 0.83 after the refit; TopK 0.83 and 0.86. The recovery of the two does not differ detectably ($0.031 \pm 0.043$, paired). In the L1 model the codes of recovered features are too small by 0.82 with $\lambda = 0.74$; in TopK by 0.10. The L1 encoder is also not the MAP of its own model: the exact minimiser has a lower objective (1.795 against 1.841) and fewer active latents (2.0 against 2.9).
#
# (3) PCA explains less, 0.22 against 0.34 for the frozen TopK SAE, at the same three numbers per sample. The random dictionary chooses 3 out of 64 atoms for every sample; PCA uses the same 3 directions always. What the frozen SAE pays is the identity of the chosen atoms, which $L_0$ does not count.
#
# TopK's probe score has a ceiling. When more than three features are on, at least one must be left out (problem P5).

# %% [markdown]
# ## A5. Reproduction: good reconstruction without recovery
#
# The claim to test is from the abstract of Korznikov et al. (arXiv:2602.14111): on synthetic activations with known features, SAEs reached 71 % explained variance and recovered 9 % of the true features. According to their synthetic section the features there are long-tailed in frequency, 3200 in 100 dimensions, about 20 active at a time.
#
# Here: 256 features in 32 dimensions, 5 active on average, frequencies spread over two orders of magnitude; three generators. This is a **small setting, not their experiment**. Score TopK (trained, soft-frozen, frozen), BatchTopK and L1. Besides recovery, compute recovery weighted by frequency, and recovery in the rarest and the most frequent third.

# %%
hard = [make_activations(32, 256, 5, 26_000, 0.05, 0.01, 100 + s) for s in range(3)]
X_hard = as32(np.stack([h["X"] for h in hard]))
VAR_HARD = [("topk", "trained"), ("topk", "soft"), ("topk", "frozen"), ("batch", "trained"), ("l1", "trained")]
results["a5"], models_hard = score_synthetic(hard, X_hard[:, :20_000], X_hard[:, 20_000:], 20_000, VAR_HARD, K=5, m=256)
show(results["a5"], ("l0", "ev", "ev_refit", "recovery", "recovery_weighted", "mmcs", "probe"))
results["a5_thirds"] = {}
for name, (_, _, C) in models_hard.items():
    thirds = np.array([[(c[i] > 0.9).mean() for i in np.array_split(np.argsort(h["p"]), 3)] for c, h in zip(C, hard)]).mean(0)
    results["a5_thirds"][name] = thirds.tolist()
    print(f"{name:16s} recovery in the rarest, middle, most frequent third: {thirds.round(2)}")
results["a5_p"] = [float(min(h["p"].min() for h in hard)), float(max(h["p"].max() for h in hard))]
print("range of feature probabilities", np.round(results["a5_p"], 4))

# %% [markdown]
# **Is 1200 steps enough?** A low recovery can be a property of the objective or of stopping early. Train BatchTopK and L1 for 4800 steps on the first generator and compare.

# %%
results["a5_length"] = {}
for kind in ("batch", "l1"):
    row = {}
    for steps in (1200, 4800):
        M = models_hard[f"{kind} trained"][0] if steps == 1200 else train_sae(X_hard[:1, :20_000], 256, kind, 5, steps=steps)
        M1 = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in M.items()}
        Xt = X_hard[:1, 20_000:]
        row[str(steps)] = dict(ev=explained(Xt, decode(M1, encode(M1, Xt)))[0], recovery=float((recovery(hard[0]["D"], M1["D"][0].numpy()) > 0.9).mean()))
    results["a5_length"][kind] = row
    print(kind, {k: {a: round(b, 3) for a, b in v.items()} for k, v in row.items()})

# %% [markdown]
# **Stop and explain.** Does the claim reproduce? Say for which architecture, and what you may not conclude about the paper.

# %% [markdown] solution
# **Answer.** The pattern, good reconstruction with low recovery, reproduces for BatchTopK and not for TopK, in this setting and at this training length. BatchTopK explains 0.74 of the variance and recovers 13 % of the features. L1 recovers 3.5 %, but reconstructs badly as trained (0.21, and 0.65 after the refit), so for L1 both fail. TopK recovers 49 %, and 89 % when features are weighted by how often they occur. In all three the rare third is the part that is missed (TopK 2 %, against 99 % for the most frequent third).
#
# The soft-frozen control makes the sharper point. It explains as much variance as BatchTopK (0.74) with atoms that had to stay near their random start, and recovers 11 %. Explained variance does not tell these two situations apart.
#
# Training length matters as much as the objective. On the first generator, 4800 steps instead of 1200 raise recovery from 0.17 to 0.33 for BatchTopK and from 0.02 to 0.43 for L1. Part of the low recovery is unfinished optimisation. For BatchTopK the explained variance moves from 0.75 to 0.78 meanwhile: a curve of explained variance would have suggested that training was nearly done. (One generator, no interval.)
#
# What may not be concluded: that the paper's number is right or wrong. Its setting has 100 dimensions, 3200 features and its own training schedule. The section on synthetic data in its full text reports higher recovery for TopK than for the other architectures, which the summary number of the abstract does not show; the same ordering appears here.

# %% [markdown]
# ## B. Embeddings of networks trained on EO tiles
#
# Synthetic tiles ($16\times16$ pixels, 6 bands): fields of five covers, and over them wetness, shade, haze (20 % of tiles) and a fluorescence level $F$ that fills in one band slightly. A small CNN maps each pixel to a 32-dimensional embedding (a linear layer, like the embedding products of EO foundation models); a small head predicts from it the cover, $F$ and the $3\times3$ neighbourhood in all bands. Ten binary concepts are known per pixel. Shade, haze, wetness and field edges were never training labels.
#
# Nothing to implement in this cell. The author's first version trained on cover and $F$ only; six principal components then held 99.7 % of the embedding's variance, so there was nothing for an overcomplete dictionary to find. The neighbourhood output was added for that reason, before the comparison below was made final.

# %%
PIX = 16
SPEC = np.array([[.04, .08, .05, .30, .42, .22], [.05, .11, .07, .24, .34, .27], [.02, .05, .03, .18, .25, .11],
                 [.10, .14, .19, .24, .28, .36], [.05, .05, .03, .02, .01, .005]])       # illustrative reflectances
CONCEPTS = ["crop A", "crop B", "forest", "soil", "water", "shade", "haze", "wet", "high F", "edge"]

def make_tiles(n, g):
    yy, xx = np.mgrid[:PIX, :PIX]
    c, cov = g.uniform(0, PIX, (n, 4, 2)), g.integers(0, 5, (n, 4))
    own = ((yy - c[:, :, 0, None, None]) ** 2 + (xx - c[:, :, 1, None, None]) ** 2).argmin(1)
    cover = np.take_along_axis(cov, own.reshape(n, -1), 1).reshape(n, PIX, PIX)
    def field(s):
        f = gaussian_filter(g.standard_normal((n, PIX, PIX)), (0, s, s), mode="wrap")
        return f / f.std()
    wet, shade, haze = field(3), field(1.5) > 0.9, g.random(n) < 0.2
    F = np.where(cover < 3, np.clip(1.2 + 0.6 * field(3), 0, None), 0.0)
    r = SPEC[cover] * np.exp(0.08 * field(1))[..., None]
    r = r * (1 - 0.18 * (wet * (cover < 4))[..., None] * np.array([.2, .3, .5, .3, .7, 1.]))
    r[..., 4] += 0.02 * F
    r = r * np.where(shade, 0.45, 1.0)[..., None] + haze[:, None, None, None] * np.array([.10, .07, .05, .03, .02, .01])
    r += 0.004 * g.standard_normal(r.shape)
    edge = np.zeros(cover.shape, bool)
    d1, d2 = cover[:, 1:] != cover[:, :-1], cover[:, :, 1:] != cover[:, :, :-1]
    edge[:, 1:] |= d1; edge[:, :-1] |= d1; edge[:, :, 1:] |= d2; edge[:, :, :-1] |= d2
    y = np.stack([cover == i for i in range(5)] + [shade, np.broadcast_to(haze[:, None, None], shade.shape), wet > 0.8, F > 1.6, edge], -1)
    return dict(x=as32((r.transpose(0, 3, 1, 2) - 0.15) / 0.12), cover=torch.tensor(cover), F=as32(F), y=y)

class EmbeddingNet(nn.Module):
    def __init__(self, n=32, c=32):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(6, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, n, 1))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 60))

    def forward(self, x):
        return self.head(self.body(x).permute(0, 2, 3, 1))

def fit_net(t, seed, epochs=5):
    torch.manual_seed(seed)
    net = EmbeddingNet()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    near = nn.functional.unfold(nn.functional.pad(t["x"], (1, 1, 1, 1), mode="replicate"), 3).transpose(1, 2).reshape(-1, PIX, PIX, 54)
    for _ in range(epochs):
        for i in torch.randperm(len(near)).split(48):
            o = net(t["x"][i])
            loss = (nn.functional.cross_entropy(o[..., :5].reshape(-1, 5), t["cover"][i].reshape(-1)) + (o[..., 5] - t["F"][i]).pow(2).mean()
                    + 3 * (o[..., 6:] - near[i]).pow(2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
    return net

def pixels(net, t, per, g):
    """Embeddings and labels of `per` random pixels of every tile."""
    with torch.no_grad():
        h = net.body(t["x"]).permute(0, 2, 3, 1).flatten(1, 2)
    q, rows = torch.randint(PIX**2, (len(h), per), generator=g), torch.arange(len(h))[:, None]
    take = lambda a: a.flatten(1, 2)[rows, q].flatten(0, 1)
    return h[rows, q].flatten(0, 1), take(torch.tensor(t["y"])).numpy(), take(t["cover"]), take(t["F"])

N_NET = 4
tiles_tr, tiles_te = make_tiles(1200, rng), make_tiles(600, rng)
nets = [fit_net(tiles_tr, s) for s in range(N_NET)]
tr = [pixels(net, tiles_tr, 15, torch.Generator().manual_seed(1)) for net in nets]
te = [pixels(net, tiles_te, 10, torch.Generator().manual_seed(2)) for net in nets]
H_tr, H_te = torch.stack([a[0] for a in tr]), torch.stack([a[0] for a in te])
MU = H_tr.mean(1, keepdim=True)
SCALE = (H_tr - MU).pow(2).sum(-1).mean(1).sqrt()[:, None, None] / 3                    # one number per network
E_tr, E_te = (H_tr - MU) / SCALE, (H_te - MU) / SCALE

def task(R):
    """Cover accuracy and R^2 of F when the head reads R instead of the embedding, per network."""
    acc, r2 = [], []
    for s, net in enumerate(nets):
        with torch.no_grad():
            o = net.head(R[s] * SCALE[s] + MU[s])
        acc.append(float((o[:, :5].argmax(1) == te[s][2]).float().mean()))
        r2.append(float(1 - (o[:, 5] - te[s][3]).pow(2).mean() / te[s][3].var()))
    return acc, r2

spec = [torch.linalg.eigvalsh(torch.cov(x.T)).flip(0) for x in E_tr]
results["b_net"] = dict(accuracy=task(E_te)[0], r2=task(E_te)[1], pc6=[float(v[:6].sum() / v.sum()) for v in spec], prevalence=te[0][1].mean(0).tolist())
print({k: np.round(v, 3).tolist() for k, v in results["b_net"].items()})

# %% [markdown]
# ## B2. Score them all, controls included
#
# 128 latents, $K = 6$. Compare L1 and TopK, each trained, soft-frozen and frozen, with PCA (first 6 components) and raw neurons (the 6 largest in absolute value for the reconstruction; all 32 for the probe). Scores: EV; task accuracy and $R^2$ of $F$ with the reconstruction **spliced** into the network; the single-latent probe averaged over the ten concepts; and the number of concepts per live latent with AUROC $\ge 0.65$ or $\le 0.35$ (**concepts per latent**). Error bars are over four networks; each has its own SAE.
#
# Write the splice-and-score loop. Then give the **paired** difference trained minus frozen with its interval.

# %%
def score_embeddings(Z_tr, Z_te, R):
    """Scores of codes Z (lists of arrays, one per network) and reconstructions R (networks, N, n)."""
    out = dict(l0=[float((z != 0).sum(1).mean()) for z in Z_te], ev=explained(E_te, R))
    out["accuracy"], out["r2"] = task(R)
    out["probe"], out["per_latent"], out["concepts"] = [], [], []
    for s in range(N_NET):
        # >>> SOLUTION
        p = best_latent_probe(Z_tr[s][:6000], tr[s][1][:6000], Z_te[s], te[s][1])
        live = (Z_te[s] != 0).mean(0) > 1e-3
        aligned = np.abs(auroc(Z_te[s][:, live], te[s][1]) - 0.5) >= 0.15
        # === STUB
        #| p = ...         # TODO: test AUROC of the best latent for each of the ten concepts
        #| live = ...      # TODO: latents active on more than 0.1 % of the test pixels
        #| aligned = ...   # TODO: (live latents, concepts), True if the AUROC is >= 0.65 or <= 0.35
        # <<< END
        out["probe"].append(float(p.mean())); out["concepts"].append(p.tolist()); out["per_latent"].append(float(aligned.sum(1).mean()))
    return out

K_EO, table = 6, {}
for kind in ("topk", "l1"):
    for dec in ("trained", "soft", "frozen"):
        M = train_sae(E_tr, 128, kind, K_EO, dec)
        Z = encode(M, E_te)
        table[f"{kind} {dec}"] = score_embeddings(list(encode(M, E_tr[:, :6000]).numpy()), list(Z.numpy()), decode(M, Z))
        table[f"{kind} {dec}"]["ev_refit"] = explained(E_te, refit(M, E_te, Z))
V = torch.stack(principal_axes(E_tr))[:, :, :K_EO]
table["PCA"] = score_embeddings(list((E_tr @ V).numpy()), list((E_te @ V).numpy()), E_te @ V @ V.transpose(1, 2))
idx = E_te.abs().topk(K_EO, dim=-1).indices
table["neurons"] = score_embeddings(list(E_tr.numpy()), list(E_te.numpy()), torch.zeros_like(E_te).scatter(-1, idx, E_te.gather(-1, idx)))
results["b"] = table
show(table, ("l0", "ev", "ev_refit", "accuracy", "r2", "probe", "per_latent"))

results["b_paired"] = {}
print("\ntrained minus control, paired over networks")
for a, b in (("topk trained", "topk frozen"), ("topk trained", "topk soft"), ("l1 trained", "l1 frozen"), ("topk trained", "PCA"), ("topk trained", "neurons"), ("topk frozen", "neurons")):
    results["b_paired"][f"{a} - {b}"] = {c: mean_ci(np.subtract(table[a][c], table[b][c])) for c in ("ev", "accuracy", "r2", "probe", "per_latent")}
    print(f"{a + ' - ' + b:28s}" + "".join(f"  {c} {v[0]:+.3f} ±{v[1]:.3f}" for c, v in results["b_paired"][f"{a} - {b}"].items()))
unexpl = lambda k: np.mean([1 - v for v in table[k]["ev"]])
results["b_ratio"] = {k: float(unexpl(f"{k} frozen") / unexpl(f"{k} trained")) for k in ("topk", "l1")}
print("unexplained variance, frozen over trained:", {k: round(v, 1) for k, v in results["b_ratio"].items()})
print(f"\n{'':10s}" + "".join(f"{k:>15s}" for k in ("topk trained", "topk frozen", "PCA", "neurons")))
for i, c in enumerate(CONCEPTS):
    print(f"{c:10s}" + "".join(f"{np.mean(table[k]['concepts'], 0)[i]:15.2f}" for k in ("topk trained", "topk frozen", "PCA", "neurons")))

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (src, col, title) in zip(ax, ((results["a4"], "recovery", "A4: recovery of true features"), (table, "ev", "B: explained variance"), (table, "probe", "B: single-latent probe (AUROC)"))):
    names = [k for k in src if col in src[k]]
    ci = np.array([mean_ci(src[k][col]) for k in names])
    a.errorbar(ci[:, 0], range(len(names)), xerr=ci[:, 1], fmt="o", color="k", capsize=3)
    a.set_yticks(range(len(names)), names)
    a.invert_yaxis()
    a.set_title(title, fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Stop and explain.** (1) On which scores does the frozen random decoder match the trained one, and on which does it not? (2) Who wins the probe, and what does that say about "the SAE found a shade feature"? (3) Write the one-sentence claim that these tables support for the TopK dictionary of this network.

# %% [markdown] solution
# **Answer.** (1) For TopK, the frozen dictionary is not detectably worse on the probe (difference $0.015 \pm 0.035$), on concepts per live latent ($-0.50 \pm 0.56$) and, just, on cover accuracy ($0.053 \pm 0.056$). With four networks these intervals are wide: this is absence of evidence, not equality. It is clearly worse on explained variance (0.71 against 0.99: about 43 times as much variance unexplained) and on $R^2$ of $F$ ($0.085 \pm 0.051$). For L1 the trained dictionary wins on the probe as well ($0.056 \pm 0.021$), and by a large margin on everything that uses the reconstruction. Fewer concepts per latent than per neuron (0.9 against 5.0) is shared by the random dictionary (1.4), so it is a property of sparse codes, not evidence of a learned feature.
#
# The soft-frozen control is the strongest: 0.983 explained variance, and the same accuracy and probe score as the trained model within the intervals. Atoms held within cosine 0.8 of random directions are enough for these scores.
#
# (2) The raw neurons: 0.837, against 0.797 for trained TopK (difference $-0.040 \pm 0.022$). PCA with six components ties with the SAE on the probe and explains 0.987. "The SAE found a shade feature" is true in the sense that some latent has AUROC 0.69 for shade. A neuron has 0.74 and a latent of a random dictionary 0.68. Haze is the largest gap among concepts: 0.79 for trained TopK, 0.92 for one principal component, 0.94 for one neuron.
#
# (3) For example: "On four small networks trained on synthetic tiles, a TopK SAE with six active latents reconstructs the 32-dimensional embedding with 0.7 % of the variance unexplained, against 1.3 % for six principal components and 29 % for a frozen random dictionary; its single latents identify the ten known concepts no better than those of the random dictionary and worse than raw neurons." Six comparisons with five scores each were made without correction for multiplicity, so intervals that just exclude zero deserve no weight.

# %% [markdown]
# **For your own embeddings** (untested pointer). Compute embeddings of your tiles with a pretrained model on your machine and pass them as `X` with shape `(1, N, n)` to `train_sae`. Split train and test by flight or by block, not by pixel: neighbouring pixels are not independent (Week 2.2). Keep the frozen-decoder row in the table. For language models, the `sae_lens` package loads published SAEs; it was not installed or run here.

# %%
results["runtime"] = time.time() - T_START
print(f"runtime {results['runtime']:.0f} s")
save_results(results)
