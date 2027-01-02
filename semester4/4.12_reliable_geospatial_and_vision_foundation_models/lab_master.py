# %% [markdown]
# # Lab 4.12 — A frozen encoder, a Bayesian last layer, and five regions
#
# **Practice, 6.5 h.** Part A (from scratch): pretrain a small masked autoencoder on unlabelled canopy tiles; fit a last layer with its Laplace posterior and split conformal on one region; look at reliability, coverage and interval score region by region, with a fine-tuned and a from-scratch control; find a quantity the encoder has thrown away; measure what freezing leaves out; abstain. Part B (library and reproduction): check the last layer against scikit-learn, then test four claims from the abstract of Lehmann et al. in this small setting.
#
# **What this is not.** No pretrained geospatial model can be downloaded here, so the "foundation model" is a transformer with about 19 000 parameters that you pretrain yourself on synthetic tiles. The scene, the regions and the labels are teaching constructions. The mechanisms carry over to large encoders; the numbers do not. The last cell but one shows how you would plug in a real model on your own machine.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.12` marks it. The digits in the answers are those of one reference run; yours can differ slightly after training.

# %%
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage, special, stats
from torch import nn

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)
results = {}
t_start = time.time()

# %% [markdown]
# ## A0. Tiles from five regions (given)
#
# A tile has $16 \times 16$ pixels and three bands, as radiances: red, the continuum band $L_\text{out}$ and the in-band radiance $L_\text{in}$ of the course, with $L_\text{in} = d\,E_\text{out}r/\pi + F$ and $d = 0.40$. Canopy blobs or rows cover a fraction $c$ of a soil background. Labels:
#
# - **LAI** (regression), $5c\,(0.6 + 0.8\,\text{density})$ plus reference noise of 0.15; density raises the near-infrared reflectance of the leaves;
# - **stress** (two classes), which raises the red and lowers the near-infrared reflectance of the leaves;
# - **F**, the fluorescence of the canopy, which adds the same small radiance to both near-infrared bands.
#
# | Region | Differs from home by | In the unlabelled pretraining set? |
# |---|---|---|
# | A home | – | yes |
# | B neighbour | slightly brighter soil, larger blobs | yes |
# | C dry | bright soil, sparser canopy | yes |
# | D orchard | rows, brighter soil | **no** |
# | E home look | nothing but the mean of $F$: 0.5 instead of 1.5 | (as home) |
#
# The relation from scene to labels is the same everywhere: these are covariate shifts. Labels exist for region A only.

# %%
SIZE, PATCH, E_OUT, D_BAND = 16, 4, 1200.0, 0.40
REGIONS = {
    "A home":      dict(cover=(0.55, 0.13), blob=1.6, soil=(0.16, 0.02), rows=False, F=(1.5, 0.5)),
    "B neighbour": dict(cover=(0.50, 0.13), blob=1.9, soil=(0.20, 0.02), rows=False, F=(1.5, 0.5)),
    "C dry":       dict(cover=(0.42, 0.12), blob=1.6, soil=(0.25, 0.03), rows=False, F=(1.5, 0.5)),
    "D orchard":   dict(cover=(0.45, 0.12), blob=1.0, soil=(0.24, 0.03), rows=True,  F=(1.5, 0.5)),
    "E home look": dict(cover=(0.55, 0.13), blob=1.6, soil=(0.16, 0.02), rows=False, F=(0.5, 0.5)),
}

def tiles(region, n, seed, haze=0.0):
    """n tiles of a region: radiances X (n, 3, 16, 16) in the order red, L_out, L_in, and the three labels."""
    q, rng = REGIONS[region], np.random.default_rng(seed)
    c = np.clip(q["cover"][0] + q["cover"][1] * rng.standard_normal(n), 0.08, 0.92)
    density, stress = rng.random(n), (rng.random(n) < 0.5).astype(float)
    soil = q["soil"][0] + q["soil"][1] * rng.standard_normal(n)
    F = np.clip(q["F"][0] + q["F"][1] * rng.standard_normal(n), 0, None)
    g = ndimage.gaussian_filter(rng.standard_normal((n, SIZE, SIZE)), (0, q["blob"], q["blob"]), mode="wrap")
    g /= g.std((1, 2), keepdims=True)
    if q["rows"]:
        g = 0.5 * g + 1.3 * np.cos(2 * np.pi * (np.arange(SIZE)[None, None, :] + 8 * rng.random(n)[:, None, None]) / 8)
    cut = np.array([np.quantile(a, 1 - b) for a, b in zip(g, c)])
    w = lambda a: a[:, None, None]
    m = special.expit((g - w(cut)) / 0.15)                                   # canopy mask with soft edges
    leaf_red = 0.05 + 0.030 * stress + 0.012 * rng.standard_normal(n)
    leaf_nir = 0.36 + 0.12 * density - 0.05 * stress + 0.015 * rng.standard_normal(n)
    texture = 0.02 + 0.03 * stress + 0.008 * rng.standard_normal(n)
    red = m * w(leaf_red) + (1 - m) * w(soil)
    nir = m * (w(leaf_nir) + w(texture) * rng.standard_normal(m.shape)) + (1 - m) * 1.25 * w(soil)
    if haze:                                                                 # thin cloud: mixes in a white veil
        h = ndimage.gaussian_filter(rng.standard_normal(m.shape), (0, 5, 5), mode="wrap")
        h = (h - h.min((1, 2), keepdims=True)) / np.ptp(h, axis=(1, 2), keepdims=True)
        t = 1 - haze * (0.3 + 0.7 * h)
        red, nir = red * t + 0.35 * (1 - t), nir * t + 0.35 * (1 - t)
    L_out = E_OUT * nir / np.pi + m * w(F)
    L_in = D_BAND * E_OUT * nir / np.pi + m * w(F)
    X = np.stack([E_OUT * red / np.pi, L_out, L_in], 1)
    X = X * (1 + np.array([0.01, 0.005, 0.005])[None, :, None, None] * rng.standard_normal(X.shape))
    lai = 5 * c * (0.6 + 0.8 * density) + 0.15 * rng.standard_normal(n)
    return dict(X=X, lai=lai, stress=stress, F=F)

N_FIT, N_CAL, N_TEST, ALPHA = 400, 400, 1000, 0.10
fit, cal = tiles("A home", N_FIT, 11), tiles("A home", N_CAL, 12)
test = {r: tiles(r, N_TEST, 100 + i) for i, r in enumerate(REGIONS)}
unlabelled = np.concatenate([tiles("A home", 3000, 1)["X"], tiles("B neighbour", 1000, 2)["X"], tiles("C dry", 1000, 3)["X"]])
CH_MEAN, CH_SD = unlabelled[:3000].mean((0, 2, 3)), unlabelled[:3000].std((0, 2, 3))

def to_net(X):
    """Radiances to standardised network input (home mean and standard deviation per band)."""
    return torch.tensor((X - CH_MEAN[None, :, None, None]) / CH_SD[None, :, None, None], dtype=torch.float32)

fig, ax = plt.subplots(1, 5, figsize=(11, 2.5))
for a, (r, d) in zip(ax, test.items()):
    a.imshow(d["X"][0, 1], cmap="viridis", vmin=50, vmax=200); a.set_title(r, fontsize=9); a.axis("off")
plt.suptitle("One tile of each region, continuum band", fontsize=10); plt.show()
print("band sd at home (red, L_out, L_in):", CH_SD, "   sd of F: 0.5")

# %% [markdown]
# ## A1. Pretraining: a masked autoencoder
#
# Each tile is cut into 16 patches. The encoder sees 6 of them; a small decoder must reconstruct the 10 hidden ones. No label is used. Afterwards the decoder is thrown away and the **embedding** of a tile is the mean of the encoder's output tokens over all 16 patches: 32 numbers.
#
# Write the two functions that make it a *masked* autoencoder: the random split into visible and hidden patches, and the loss on the hidden patches only. The rest is given.

# %%
DIM, TOKENS = 32, (SIZE // PATCH) ** 2

def random_split(n, n_keep):
    """Two index arrays (n, n_keep) and (n, TOKENS - n_keep): a random subset of patches for each tile, and the rest."""
    # >>> SOLUTION
    order = torch.rand(n, TOKENS).argsort(1)
    return order[:, :n_keep], order[:, n_keep:]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def masked_loss(prediction, target, hidden):
    """Mean squared error over the hidden patches only; prediction and target are (n, TOKENS, values per patch)."""
    # >>> SOLUTION
    per_patch = ((prediction - target) ** 2).mean(2)
    return torch.gather(per_patch, 1, hidden).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def patchify(X):
    n, c = X.shape[:2]
    return X.reshape(n, c, SIZE // PATCH, PATCH, SIZE // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(n, TOKENS, -1)

class Block(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.n1, self.n2, self.heads = nn.LayerNorm(dim), nn.LayerNorm(dim), heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        x = x + self.out(a)
        return x + self.mlp(self.n2(x))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.pos = nn.Linear(3 * PATCH**2, DIM), nn.Parameter(0.02 * torch.randn(1, TOKENS, DIM))
        self.blocks, self.norm = nn.Sequential(Block(DIM), Block(DIM)), nn.LayerNorm(DIM)
    def tokens(self, x, keep=None):
        h = self.embed(patchify(x)) + self.pos
        if keep is not None:
            h = torch.gather(h, 1, keep[:, :, None].expand(-1, -1, DIM))
        return self.norm(self.blocks(h))
    def forward(self, x):
        return self.tokens(x).mean(1)

def pretrain(X, seed, epochs=6, batch=128, lr=2e-3):
    """Masked-autoencoder training on standardised tiles; returns the encoder and the loss per epoch."""
    torch.manual_seed(seed)
    enc, dec = Encoder(), nn.Sequential(Block(DIM), nn.Linear(DIM, 3 * PATCH**2))
    mask_token, dec_pos = nn.Parameter(torch.zeros(1, 1, DIM)), nn.Parameter(0.02 * torch.randn(1, TOKENS, DIM))
    params = list(enc.parameters()) + list(dec.parameters()) + [mask_token, dec_pos]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = len(X) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps)
    history = []
    for _ in range(epochs):
        order, total = torch.randperm(len(X)), 0.0
        for i in range(steps):
            x = X[order[i * batch:(i + 1) * batch]]
            keep, hidden = random_split(batch, 6)
            full = mask_token.expand(batch, TOKENS, DIM).scatter(1, keep[:, :, None].expand(-1, -1, DIM), enc.tokens(x, keep))
            loss = masked_loss(dec(full + dec_pos), patchify(x), hidden)
            opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
            total += loss.item()
        history.append(total / steps)
    return enc.eval(), history

encoders = []
for seed in range(3):                                        # three pretraining runs; A7 compares them
    enc, history = pretrain(to_net(unlabelled), seed)
    encoders.append(enc)
    if seed == 0:
        results["a1"] = dict(loss=history, parameters=sum(p.numel() for p in enc.parameters()))
frozen = encoders[0]
k_, h_ = random_split(5, 6)
results["a1"]["split_ok"] = bool((torch.cat([k_, h_], 1).sort(1).values == torch.arange(TOKENS)).all())
print(f"encoder parameters {results['a1']['parameters']}, loss per epoch", np.round(results["a1"]["loss"], 3), f"  [{time.time() - t_start:.0f} s]")

# %% [markdown]
# ## A2. The last layer: regression, exactly
#
# Standardise the embeddings with the mean and standard deviation of the 400 fitting tiles, $\mathbf z_i$, and centre the labels. With $\mathbf w \sim \mathcal N(0, a^{-1}I)$, a flat prior on the intercept and noise $\sigma$, the notes give
#
# $$V = \Big(aI + \frac{Z^\top Z}{\sigma^2}\Big)^{-1}, \quad \mathbf m = \frac{V Z^\top \mathbf y}{\sigma^2}, \quad u^2_\text{ep}(\mathbf z_\ast) = \frac{\sigma^2}{n} + \mathbf z_\ast^\top V \mathbf z_\ast ,$$
#
# and $a = \gamma/\mathbf m^\top\mathbf m$, $\sigma^2 = \lVert\mathbf y - Z\mathbf m\rVert^2/(n - 1 - \gamma)$ at the maximum of the evidence (one degree of freedom goes to the intercept).
#
# 1. Write `fit_last_layer` (iterate the two equations) and `predict`.
# 2. Write `distance2`, the squared distance $D_a^2 = \mathbf z_\ast^\top(S + \tfrac{a\sigma^2}{n}I)^{-1}\mathbf z_\ast$ with $S = Z^\top Z/n$, and check Result 2 of the notes: $u_\text{ep}^2 = \tfrac{\sigma^2}{n}(1 + D_a^2)$.

# %%
def embed(f, X):
    with torch.no_grad():
        return f(to_net(X)).numpy().astype(float)

def fit_last_layer(H, y, iterations=200):
    """Bayesian last layer on embeddings H (n, p), labels y (n,). Returns a dict with h_mean, h_sd, y_mean, a, s2, m, V, S, n."""
    # >>> SOLUTION
    h_mean, h_sd, y_mean, n = H.mean(0), H.std(0) + 1e-9, y.mean(), len(y)
    Z, r = (H - h_mean) / h_sd, y - y_mean
    G, a, s2 = Z.T @ Z, 1.0, r.var() / 2
    eig = np.linalg.eigvalsh(G)
    for _ in range(iterations):
        V = np.linalg.inv(a * np.eye(Z.shape[1]) + G / s2)
        m = V @ (Z.T @ r) / s2
        gamma = np.sum(eig / s2 / (eig / s2 + a))
        a, s2 = gamma / (m @ m), np.sum((r - Z @ m) ** 2) / (n - 1 - gamma)
    V = np.linalg.inv(a * np.eye(Z.shape[1]) + G / s2)
    return dict(h_mean=h_mean, h_sd=h_sd, y_mean=y_mean, a=a, s2=s2, m=V @ (Z.T @ r) / s2, V=V, S=G / n, n=n)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def predict(q, H):
    """Predictive mean and epistemic variance (without the noise s2) at embeddings H."""
    # >>> SOLUTION
    Z = (H - q["h_mean"]) / q["h_sd"]
    return q["y_mean"] + Z @ q["m"], q["s2"] / q["n"] + np.einsum("ij,jk,ik->i", Z, q["V"], Z)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def distance2(q, H):
    """Regularised squared Mahalanobis distance of embeddings H from the mean of the fitting tiles."""
    # >>> SOLUTION
    Z = (H - q["h_mean"]) / q["h_sd"]
    M = np.linalg.inv(q["S"] + q["a"] * q["s2"] / q["n"] * np.eye(Z.shape[1]))
    return np.einsum("ij,jk,ik->i", Z, M, Z)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

head = fit_last_layer(embed(frozen, fit["X"]), fit["lai"])
H_all = np.concatenate([embed(frozen, d["X"]) for d in test.values()])
u2, D2 = predict(head, H_all)[1], distance2(head, H_all)
results["a2"] = dict(a=head["a"], sigma=head["s2"] ** 0.5, identity_error=float(np.max(np.abs(u2 / (head["s2"] / head["n"] * (1 + D2)) - 1))),
                     rank_corr=float(stats.spearmanr(u2, D2).statistic))
print(f"a = {head['a']:.2f}, sigma = {head['s2'] ** .5:.3f} (the label's own noise is 0.15)")
print(f"largest relative difference between u2 and s2/n (1 + D2): {results['a2']['identity_error']:.1e}; rank correlation {results['a2']['rank_corr']:.4f}")

# %% [markdown]
# **Stop and explain.** (1) What is the fitted $\sigma$ an estimate of, if the reference noise is 0.15? (2) Someone runs last-layer Laplace and a Mahalanobis detector on the same embeddings and reports that "two independent methods flag the same tiles". Comment.

# %% [markdown] solution
# **Answer.** (1) Of everything in the label that the last layer cannot express with these 32 numbers: reference noise, plus the part of the LAI that the encoder has discarded or stored non-linearly. At home it is an honest description of the residuals. It is not noise of the measurement, and nothing says it keeps its size elsewhere. (2) They are one method. The epistemic variance of a linear-Gaussian last layer *is* the (regularised) squared distance, up to the constant $\sigma^2/n$ and an offset; the ranking is identical.

# %% [markdown]
# ## A3. Coverage and interval score by region, with two controls
#
# Three feature extractors get the same last layer and the same conformal step:
#
# - **frozen**: the pretrained encoder;
# - **fine-tuned**: the same encoder, trained further on the 400 labelled home tiles;
# - **from scratch**: the same architecture, trained on these 400 tiles only.
#
# Write split conformal with the normalised score $|y - \hat y|/s(x)$, $s^2 = \sigma^2 + u_\text{ep}^2$, calibrated on the 400 tiles of `cal` (region A). Nominal level 90 %.

# %%
def conformal_factor(y, mu, s, alpha):
    """Factor q such that mu +- q s is the split-conformal interval at level 1 - alpha."""
    # >>> SOLUTION
    n = len(y)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(np.abs(y - mu) / s)[k - 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def supervised(start, epochs, lr, seed=0):
    """Train an encoder (a copy of `start`, or a new one) with two linear heads on the 400 labelled home tiles (given)."""
    torch.manual_seed(seed)
    f = Encoder() if start is None else copy.deepcopy(start)
    f.train(); heads = nn.Linear(DIM, 2)
    opt = torch.optim.AdamW([dict(params=f.parameters(), lr=lr), dict(params=heads.parameters(), lr=3e-3)], weight_decay=0.01)
    X = to_net(fit["X"])
    y = torch.tensor((fit["lai"] - fit["lai"].mean()) / fit["lai"].std(), dtype=torch.float32)
    s = torch.tensor(fit["stress"], dtype=torch.float32)
    for _ in range(epochs):
        for b in torch.randperm(N_FIT).split(50):
            out = heads(f(X[b]))
            loss = ((out[:, 0] - y[b]) ** 2).mean() + nn.functional.binary_cross_entropy_with_logits(out[:, 1], s[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return f.eval()

RUNS = {"frozen": encoders, "fine-tuned": [supervised(encoders[i], 30, 3e-4, i) for i in range(3)],
        "from scratch": [supervised(None, 60, 1e-3, i) for i in range(3)]}
extractors = {k: v[0] for k, v in RUNS.items()}              # the tables use the first run of each kind
Z90 = stats.norm.ppf(1 - ALPHA / 2)
results["a3"] = {}
print(f"{'':13s} {'region':12s} {'rmse':>6s} {'bias':>7s} | {'Laplace: cov':>12s} {'width':>6s} {'score':>6s} | {'conformal: cov':>14s} {'width':>6s} {'score':>6s}")
for name, f in extractors.items():
    q = fit_last_layer(embed(f, fit["X"]), fit["lai"])
    mu, v = predict(q, embed(f, cal["X"]))
    factor = conformal_factor(cal["lai"], mu, np.sqrt(q["s2"] + v), ALPHA)
    row = dict(sigma=q["s2"] ** 0.5, factor=factor, regions={})
    for r, d in test.items():
        mu, v = predict(q, embed(f, d["X"])); s, y = np.sqrt(q["s2"] + v), d["lai"]
        e = dict(rmse=float(np.sqrt(np.mean((y - mu) ** 2))), bias=float(np.mean(mu - y)))
        for kind, c in (("laplace", Z90), ("conformal", factor)):
            e[kind] = dict(coverage=ev.coverage(mu - c * s, mu + c * s, y)["coverage"], width=float(np.mean(2 * c * s)),
                           score=ev.interval_score(mu - c * s, mu + c * s, y, ALPHA))
        row["regions"][r] = e
        L, C = e["laplace"], e["conformal"]
        print(f"{name:13s} {r:12s} {e['rmse']:6.3f} {e['bias']:+7.3f} | {L['coverage']:12.3f} {L['width']:6.2f} {L['score']:6.2f} | {C['coverage']:14.3f} {C['width']:6.2f} {C['score']:6.2f}")
    results["a3"][name] = row
    print(f"{'':13s} sigma {row['sigma']:.3f}, conformal factor {factor:.2f} (a correct normal predictive would need {Z90:.2f})")

print("\nthree runs of each (pretraining and training seeds): rmse and conformal coverage")
results["a3_runs"] = {}
for name, runs in RUNS.items():
    table = {r: [] for r in test}
    for f in runs:
        q = fit_last_layer(embed(f, fit["X"]), fit["lai"])
        mu, v = predict(q, embed(f, cal["X"])); factor = conformal_factor(cal["lai"], mu, np.sqrt(q["s2"] + v), ALPHA)
        for r, d in test.items():
            mu, v = predict(q, embed(f, d["X"])); s = factor * np.sqrt(q["s2"] + v)
            table[r].append([float(np.sqrt(np.mean((d["lai"] - mu) ** 2))), ev.coverage(mu - s, mu + s, d["lai"])["coverage"]])
    results["a3_runs"][name] = table
    print(f"{name:13s}" + "  ".join(f"{r[0]}: " + " ".join(f"{a:.2f}/{b:.2f}" for a, b in t) for r, t in table.items()))

# %% [markdown]
# **Stop and explain.** (1) Region C was in the pretraining set. Why does that not protect its coverage? (2) The from-scratch network needs a conformal factor far above 1.64, the frozen encoder does not. Why? (3) Which of the three would you take to region D, and is its interval there usable?

# %% [markdown] solution
# **Answer.** (1) Pretraining saw the tiles of C without labels. It makes the encoder describe them; it says nothing about how the description relates to the LAI there. The last layer saw labels from A only and extrapolates along directions in which A hardly varied (soil brightness); conformal calibration certifies scores drawn like those of A. (2) The supervised encoder has adapted its features to the 400 labels, so the residuals of the last layer on those same tiles are small: the fitted $\sigma$ is 0.116 where the error is 0.46, and the Laplace variance inherits it. The frozen features were fixed without these labels, as the derivation assumes, and the head states a $\sigma$ (0.44) that is right at home. The conformal factor of 6.45 repairs the scale for home and nothing else. (3) In this setting the frozen encoder has the largest error in C and in D in each of the three runs, and the network trained from scratch a smaller one. So this pretraining did not buy robustness here. Even the best of the nine runs covers 86 % in C and 87 % in D, and the others 19 to 74 %: none of these intervals can be relied on in a region without labels.

# %% [markdown]
# ## A4. Classification: a Gaussian around the mode, and the probit correction
#
# For the stress class, $P(y = 1 \mid \mathbf x) = s(\boldsymbol\phi^\top\mathbf w)$ with the logistic function $s$ and $\boldsymbol\phi = (1, \mathbf z)$. Prior precision $A = \mathrm{diag}(0.01, a, \dots, a)$.
#
# 1. Write `fit_logistic`: Newton steps to the mode, the Hessian $H = A + \sum_i p_i(1 - p_i)\boldsymbol\phi_i\boldsymbol\phi_i^\top$, and the Laplace log evidence; the given line chooses $a$ on a grid.
# 2. Write `probit_predictive`: $s\big(m/\sqrt{1 + \pi v/8}\big)$ with $m = \boldsymbol\phi_\ast^\top\hat{\mathbf w}$, $v = \boldsymbol\phi_\ast^\top H^{-1}\boldsymbol\phi_\ast$. The next lines compare it with numerical integration.

# %%
def fit_logistic(Phi, y, a):
    """Mode, inverse Hessian and Laplace log evidence of Bayesian logistic regression; Phi has a leading column of ones."""
    # >>> SOLUTION
    A = np.diag(np.r_[0.01, np.full(Phi.shape[1] - 1, a)])
    w = np.zeros(Phi.shape[1])
    for _ in range(50):
        p = special.expit(Phi @ w)
        H = A + (Phi.T * (p * (1 - p))) @ Phi
        step = np.linalg.solve(H, Phi.T @ (y - p) - A @ w)
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = special.expit(Phi @ w)
    H = A + (Phi.T * (p * (1 - p))) @ Phi
    f = Phi @ w
    log_joint = np.sum(y * f - np.logaddexp(0, f)) - 0.5 * w @ A @ w + 0.5 * np.linalg.slogdet(A)[1]
    return w, np.linalg.inv(H), float(log_joint - 0.5 * np.linalg.slogdet(H)[1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def probit_predictive(m, v):
    """Approximate mean of the logistic function under N(m, v)."""
    # >>> SOLUTION
    return special.expit(m / np.sqrt(1 + np.pi * v / 8))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def exact_predictive(m, v, nodes=64):
    """Mean of the logistic function under N(m, v) by Gauss-Hermite quadrature (given)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    return special.expit(np.asarray(m)[:, None] + np.sqrt(np.asarray(v))[:, None] * x) @ w / np.sqrt(2 * np.pi)

def stress_head(f):
    """Standardisation, chosen prior precision, mode and covariance of the stress classifier on extractor f (given)."""
    H = embed(f, fit["X"]); mean, sd = H.mean(0), H.std(0) + 1e-9
    phi = lambda X: np.column_stack([np.ones(len(X)), (embed(f, X) - mean) / sd])
    P = phi(fit["X"])
    a = max(np.logspace(-2, 2, 17), key=lambda a: fit_logistic(P, fit["stress"], a)[2])
    w, V, _ = fit_logistic(P, fit["stress"], a)
    return dict(phi=phi, a=a, w=w, V=V)

def logit_moments(c, X):
    P = c["phi"](X)
    return P @ c["w"], np.einsum("ij,jk,ik->i", P, c["V"], P)

def top(p):
    """Confidence in the answered class."""
    return np.maximum(p, 1 - p)

def calibration(p, y):
    correct = ((p > 0.5) == (y > 0.5)).astype(float)
    return dict(called_stressed=float(np.mean(p > 0.5)), accuracy=float(correct.mean()), confidence=float(top(p).mean()), ece=ev.ece(top(p), correct, 10))

results["a4"] = {}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
for ax, (name, f) in zip(axes, extractors.items()):
    c = stress_head(f); row = dict(a=float(c["a"]), regions={})
    print(f"{name}: prior precision a = {c['a']:.3g}, training accuracy {np.mean((c['phi'](fit['X']) @ c['w'] > 0) == fit['stress']):.3f}")
    for r, d in test.items():
        m, v = logit_moments(c, d["X"])
        plug, lap = special.expit(m), probit_predictive(m, v)
        row["regions"][r] = dict(mode=calibration(plug, d["stress"]), laplace=calibration(lap, d["stress"]),
                                 v=float(np.median(v)), probit_error=float(np.max(np.abs(lap - exact_predictive(m, v)))))
        e = row["regions"][r]
        print(f"{name:13s} {r:12s} accuracy {e['mode']['accuracy']:.3f} | mode: confidence {e['mode']['confidence']:.3f} ECE {e['mode']['ece']:.3f} | Laplace: confidence {e['laplace']['confidence']:.3f} ECE {e['laplace']['ece']:.3f} | median v {e['v']:.2f}, probit error {e['probit_error']:.3f} | called stressed {e['mode']['called_stressed']:.2f}")
        if r != "E home look":
            curve = ev.reliability_curve(lap, d["stress"], 8, "mass")
            ax.plot(curve["mean_p"], curve["freq"], "o-", ms=3, lw=1, label=r)
    ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_title(name, fontsize=10); ax.set_xlabel("stated probability of stress")
    results["a4"][name] = row
axes[0].set_ylabel("observed frequency"); axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (1) Accuracy is the same for the mode and for Laplace, in every region. Why must it be? (2) Describe the reliability curves of region C: is this overconfidence, a shift of the whole curve, or both? Which of the two can the variance $v$ repair? (3) How large is the variance $v$ in the frozen model, and what follows for the size of the correction?

# %% [markdown] solution
# **Answer.** (1) $m/\sqrt{1 + \pi v/8}$ has the sign of $m$: the decision at 0.5 cannot change. Laplace can lower a confidence; it cannot correct an answer. (2) For the frozen encoder mainly a shift: bright soil looks like the raised red of stressed leaves, 89 % of the tiles in C are called stressed (half of them are), and the curve lies below the diagonal. A variance moves every prediction towards 0.5. It lowers the confidence, and it cannot remove the bias. (3) The median of $v$ is 0.7 at home and above 6 in C and D: the head does notice. The ECE falls from 0.325 to 0.257 in C and from 0.214 to 0.128 in D. The remainder is error the head does not know of. The from-scratch network is the opposite case. Its features separate the 400 training tiles perfectly, the chosen prior is weak, $v$ is in the hundreds, and the Laplace predictive is under-confident at home (ECE 0.150 against 0.093): a log likelihood without a finite maximum is not close to a parabola, and the Gaussian approximation is poor.

# %% [markdown]
# ## A5. Out-of-distribution scores in embedding space
#
# Scores (large = unusual), all fitted on the 400 home tiles:
#
# - `mahalanobis`: `distance2` of A2;
# - `knn`: distance to the 10th nearest fitting tile in standardised embeddings;
# - `input`: squared Mahalanobis distance of six numbers taken from the radiances, without any network: $\ln$ of the mean of each band, and $\ln$ of the ratios of standard deviation to mean (given).
#
# Write `auroc` and `knn`, and compare the scores region by region with the growth of the error.

# %%
def auroc(negative, positive):
    """P(score of a positive > score of a negative) + half the ties."""
    # >>> SOLUTION
    ranks = stats.rankdata(np.r_[negative, positive])
    n, m = len(negative), len(positive)
    return float((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def knn(reference, Z, k=10):
    """Distance of every row of Z to its k-th nearest row of reference."""
    # >>> SOLUTION
    d2 = (Z**2).sum(1)[:, None] + (reference**2).sum(1)[None] - 2 * Z @ reference.T
    return np.sqrt(np.clip(np.partition(d2, k - 1, axis=1)[:, k - 1], 0, None))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def band_statistics(X):
    m, s = X.mean((2, 3)), X.std((2, 3))
    return np.column_stack([np.log(m), np.log(s / m)])

B_fit = band_statistics(fit["X"]); B_mean, B_prec = B_fit.mean(0), np.linalg.inv(np.cov(B_fit.T))
H_fit = embed(frozen, fit["X"]); Z_fit = (H_fit - head["h_mean"]) / head["h_sd"]
SCORES = {
    "mahalanobis": lambda X: distance2(head, embed(frozen, X)),
    "knn": lambda X: knn(Z_fit, (embed(frozen, X) - head["h_mean"]) / head["h_sd"]),
    "input": lambda X: np.einsum("ij,jk,ik->i", band_statistics(X) - B_mean, B_prec, band_statistics(X) - B_mean),
}
score_values = {s: {r: fn(d["X"]) for r, d in test.items()} for s, fn in SCORES.items()}
results["a5"] = {}
print(f"{'region':12s}" + "".join(f"{s:>13s}" for s in SCORES) + f"{'rmse LAI / home':>18s}")
base = results["a3"]["frozen"]["regions"]["A home"]["rmse"]
for r in list(REGIONS)[1:]:
    row = {s: auroc(score_values[s]["A home"], score_values[s][r]) for s in SCORES}
    row["rmse_ratio"] = results["a3"]["frozen"]["regions"][r]["rmse"] / base
    results["a5"][r] = row
    print(f"{r:12s}" + "".join(f"{row[s]:13.3f}" for s in SCORES) + f"{row['rmse_ratio']:18.2f}")

# %% [markdown]
# **Stop and explain.** Region C and region D: which has the higher detection rate, and which the larger error? What does an AUROC near 1 entitle you to conclude?

# %% [markdown] solution
# **Answer.** The distance detects D slightly better (0.990 against 0.964), and the error is larger in C, which the encoder met in pretraining. An AUROC near 1 says that the tiles differ from the 400 home tiles in the embedding. It does not say that the prediction is wrong, or by how much (Week 3.7). Detection in embedding space here measures the distance from the *labelled* set, which is what matters for the last layer; being inside the *pretraining* set is no protection. Region E is invisible to both embedding scores, and partly visible (0.70) to the band statistics.

# %% [markdown]
# ## A6. What the encoder has collapsed
#
# Region E looks like home, except that the fluorescence is lower by 1. Fit the same last layer to predict $F$, with four descriptions of the tile:
#
# - the frozen embedding;
# - the fine-tuned one (trained for LAI and stress, not for $F$);
# - `contrast`: an encoder pretrained in the same way after the third channel has been replaced by $L_\text{in} - d\,L_\text{out}$, which is standardised like the others (given; it takes another pretraining run);
# - the six band statistics of A5, as a linear regression without network.
#
# **First, by hand and with numpy:** two bands, $L_\text{out} = E_\text{out}r/\pi + F$, $L_\text{in} = d\,E_\text{out}r/\pi + F$, independent $r$ with standard deviation 0.04 and $F$ with 0.5. Write `collapse_2d`: the covariance matrix, its leading eigenvector (the best linear encoder with one output), the share of the variance it retains, and the share of the variance of $F$ that can be recovered linearly from it.

# %%
def collapse_2d(sd_r=0.04, sd_F=0.5, d=D_BAND):
    """Dict with share of variance retained by the first principal component and R2 of F given that component."""
    # >>> SOLUTION
    B = np.array([[E_OUT / np.pi * sd_r, sd_F], [d * E_OUT / np.pi * sd_r, sd_F]])        # (L_out, L_in) = B (standard normals)
    C = B @ B.T
    val, vec = np.linalg.eigh(C)
    e = vec[:, 1] * np.sign(vec[0, 1])
    cov_F = e @ B[:, 1] * sd_F
    return dict(direction=e.tolist(), retained=float(val[1] / val.sum()), sd_kept=float(val[1] ** 0.5), sd_dropped=float(val[0] ** 0.5),
                r2_F=float(cov_F**2 / (val[1] * sd_F**2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

toy = collapse_2d()
print(f"kept direction (L_out, L_in) = {np.round(toy['direction'], 3)}, retained variance {toy['retained']:.5f}, sd kept {toy['sd_kept']:.2f}, dropped {toy['sd_dropped']:.3f}; R2 of F from the code: {toy['r2_F']:.4f}")

def to_contrast(X):
    return np.stack([X[:, 0], X[:, 1], X[:, 2] - D_BAND * X[:, 1]], 1)

C_MEAN, C_SD = to_contrast(unlabelled[:3000]).mean((0, 2, 3)), to_contrast(unlabelled[:3000]).std((0, 2, 3))
net_contrast = lambda X: torch.tensor((to_contrast(X) - C_MEAN[None, :, None, None]) / C_SD[None, :, None, None], dtype=torch.float32)
contrast_encoder, _ = pretrain(net_contrast(unlabelled), 0)

def embed_contrast(X):
    with torch.no_grad():
        return contrast_encoder(net_contrast(X)).numpy().astype(float)

descriptions = {"frozen": lambda X: embed(frozen, X), "fine-tuned": lambda X: embed(extractors["fine-tuned"], X),
                "contrast": embed_contrast, "band statistics": band_statistics}
results["a6"] = dict(toy=toy, heads={})
print(f"\n{'':16s} {'sigma':>6s} {'R2 home':>8s} {'(3000 labels)':>13s} | {'cov home':>8s} {'cov E':>6s} {'bias E':>7s} {'sd of mean E/home':>18s} {'AUROC home|E':>13s}")
for name, g in descriptions.items():
    q = fit_last_layer(g(fit["X"]), fit["F"])
    q_sigma = q["s2"] ** 0.5
    mu, v = predict(q, g(cal["X"])); factor = conformal_factor(cal["F"], mu, np.sqrt(q["s2"] + v), ALPHA)
    out = {}
    for r in ("A home", "E home look"):
        mu, v = predict(q, g(test[r]["X"])); s, y = np.sqrt(q["s2"] + v), test[r]["F"]
        out[r] = dict(coverage=ev.coverage(mu - factor * s, mu + factor * s, y)["coverage"], bias=float(np.mean(mu - y)),
                      r2=float(1 - np.mean((y - mu) ** 2) / np.var(y)), u_ep=float(np.sqrt(np.mean(v))), D2=distance2(q, g(test[r]["X"])))
    many = tiles("A home", 3000, 13); q = fit_last_layer(g(many["X"]), many["F"]); mu, _ = predict(q, g(test["A home"]["X"]))
    r2_many = float(1 - np.mean((test["A home"]["F"] - mu) ** 2) / np.var(test["A home"]["F"]))
    row = dict(sigma=q_sigma, r2_3000=r2_many, r2=out["A home"]["r2"], cov_home=out["A home"]["coverage"], cov_E=out["E home look"]["coverage"],
               bias_E=out["E home look"]["bias"], u_ratio=out["E home look"]["u_ep"] / out["A home"]["u_ep"],
               auroc=auroc(out["A home"]["D2"], out["E home look"]["D2"]))
    results["a6"]["heads"][name] = row
    print(f"{name:16s} {row['sigma']:6.3f} {row['r2']:8.3f} {row['r2_3000']:13.3f} | {row['cov_home']:8.3f} {row['cov_E']:6.3f} {row['bias_E']:+7.3f} {row['u_ratio']:18.3f} {row['auroc']:13.3f}")

# %% [markdown]
# **Stop and explain.** (1) On home data the frozen head for $F$ has conformal coverage of 90 %. What does it predict, and how would you have noticed the collapse *without* region E? (2) Every uncertainty signal built on the embedding is silent in E. Which result of the notes says it has to be? (3) Why does the contrast channel help, if the encoder could have computed the contrast itself?

# %% [markdown] solution
# **Answer.** (1) It predicts the home mean for every tile, with $\sigma$ equal to the spread of $F$ at home (0.52 in the sample): $R^2 \approx 0$. That is the sign to look for: compare the head's $\sigma$ with the known uncertainty of the labels and with a simple physical baseline on the input, which reaches 0.13. Coverage alone does not show it. More labels hardly help: with 3000 the head reaches $R^2 = 0.08$, so the encoder has kept a trace, not nothing. (2) Result 3: tiles with (nearly) the same embedding get the same prediction, the same variance and the same score, for every prior and every head. The change of $F$ lies along a direction that the encoder maps almost to a point. (3) Reconstruction error is paid in units of variance. In the standardised in-band channel the fluorescence has at most $(0.5/15.5)^2 = 0.1\,\%$ of the variance, and leaving it out costs the pretraining almost nothing. Nothing in the architecture prevents the encoder from computing it; the objective gives no reason. The contrast channel is standardised to unit variance, and ignoring it is now expensive. The choice of channels and their scaling is a decision about what the embedding may forget.

# %% [markdown]
# ## A7. What the frozen encoder leaves out: three pretraining runs
#
# Repeat the LAI head on the three encoders of A1 (same tiles, other seeds). By the law of total variance, the epistemic variance is the *mean* of the last-layer variances plus the *variance* of the means between encoders. Write `between_within` (divisor $M - 1$ for the between part), and compare both with the squared error that exceeds the head's $\sigma^2$.

# %%
def between_within(means, variances):
    """means, variances: arrays (encoders, tiles). Returns the tile averages of the between- and the within-encoder variance."""
    # >>> SOLUTION
    return float(np.mean(np.var(means, axis=0, ddof=1))), float(np.mean(variances))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

lai_heads = [fit_last_layer(embed(f, fit["X"]), fit["lai"]) for f in encoders]
results["a7"] = {}
print(f"{'region':12s} {'last layer':>11s} {'encoders':>9s} {'needed':>7s} | {'90 % coverage: one encoder':>27s} {'three pooled':>13s}   (standard deviations)")
for r, d in test.items():
    mv = [predict(q, embed(f, d["X"])) for q, f in zip(lai_heads, encoders)]
    means, variances = np.array([m for m, _ in mv]), np.array([v for _, v in mv])
    between, within = between_within(means, variances)
    s2 = np.mean([q["s2"] for q in lai_heads]); pooled = means.mean(0); y = d["lai"]
    needed = max(np.mean((y - pooled) ** 2) - s2, 0.0)
    s_pool = np.sqrt(s2 + variances.mean(0) + means.var(0, ddof=1))
    row = dict(within=within**0.5, between=between**0.5, needed=float(needed**0.5), bias=float(np.mean(pooled - y)),
               cov_one=float(np.mean([ev.coverage(m - Z90 * np.sqrt(q["s2"] + v), m + Z90 * np.sqrt(q["s2"] + v), y)["coverage"] for q, (m, v) in zip(lai_heads, mv)])),
               cov_pool=ev.coverage(pooled - Z90 * s_pool, pooled + Z90 * s_pool, y)["coverage"])
    results["a7"][r] = row
    print(f"{r:12s} {row['within']:11.3f} {row['between']:9.3f} {row['needed']:7.3f} | {row['cov_one']:27.3f} {row['cov_pool']:13.3f}")

# %% [markdown]
# **Stop and explain.** The variance between encoders is part of what a frozen encoder omits. Does adding it close the gap in regions C and D? What is still missing?

# %% [markdown] solution
# **Answer.** It helps a little and does not close it. In C the spread between encoders (0.40) is larger than the last-layer term (0.32), and both together are a third of what is needed (1.53); pooling raises the coverage from 0.26 to 0.33. Between-encoder variance measures how much the answer depends on the seed of the pretraining. All three encoders were trained on the same tiles with the same objective, and all three heads learnt the relation from region A only, so they share a bias; what is common to all is absent from their spread (Week 3.5, Result 2). In practice even this part is usually not available: publishers of foundation models tend to release one encoder per configuration.

# %% [markdown]
# ## A8. Abstention
#
# A map mixes 1000 tiles from each of regions A to D; the task is the stress class with the frozen encoder. Compare as rankings: the confidence of the `mode` ($1 - \max p$ without Laplace), the **confidence** of the Laplace predictive, the **embedding** distance, the **input** distance, and a **fused** score: the largest of the three after each has been converted to its rank among the home tiles of `cal`, $\hat F_\text{home}(s)$. (SHRUG-FM combines the same three kinds of signal with a shallow decision tree; the maximum of ranks is a stand-in that needs no labelled failures.)
#
# Write `home_rank` and `selective_error`. Then look at the kept half of the tiles.

# %%
def home_rank(reference, values):
    """Share of the reference scores that are not larger than each value."""
    # >>> SOLUTION
    return np.searchsorted(np.sort(reference), values, side="right") / len(reference)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def selective_error(score, wrong, coverage):
    """Error rate among the `coverage` share of cases with the smallest score."""
    # >>> SOLUTION
    k = int(round(coverage * len(score)))
    return float(np.mean(wrong[np.argsort(score, kind="stable")[:k]]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

c = stress_head(frozen)
def signals(X):
    m, v = logit_moments(c, X)
    return dict(mode=1 - top(special.expit(m)), confidence=1 - top(probit_predictive(m, v)), embedding=SCORES["mahalanobis"](X), input=SCORES["input"](X))

home_ref, mix = signals(cal["X"]), {}
for r in list(REGIONS)[:4]:
    d = test[r]; m, _ = logit_moments(c, d["X"])
    mix[r] = dict(signals(d["X"]), wrong=((m > 0) != (d["stress"] > 0.5)).astype(float))
stack = lambda key: np.concatenate([mix[r][key] for r in mix])
wrong = stack("wrong"); where = np.repeat(list(mix), N_TEST)
rank_signals = {s: stack(s) for s in ("mode", "confidence", "embedding", "input")}
rank_signals["fused"] = np.max([home_rank(home_ref[s], stack(s)) + 1e-9 * stats.rankdata(stack(s)) for s in ("confidence", "embedding", "input")], axis=0)
results["a8"] = dict(all=float(wrong.mean()), signals={})
print(f"error on all tiles {wrong.mean():.3f}")
for s, val in rank_signals.items():
    order = np.argsort(val, kind="stable")[: len(val) // 2]
    row = dict(err80=selective_error(val, wrong, 0.8), err50=selective_error(val, wrong, 0.5), err25=selective_error(val, wrong, 0.25),
               kept_from={r: float(np.mean(where[order] == r)) for r in mix},
               kept_error={r: float(np.mean(wrong[order][where[order] == r])) for r in mix})
    results["a8"]["signals"][s] = row
    print(f"{s:11s} error at coverage 0.8 / 0.5 / 0.25: {row['err80']:.3f} {row['err50']:.3f} {row['err25']:.3f}   regions of the kept half:", {k[0]: round(x, 2) for k, x in row["kept_from"].items()}, "their error:", {k[0]: round(x, 2) for k, x in row["kept_error"].items()})

# %% [markdown]
# **Stop and explain.** (1) What does each signal remove? (2) At which coverage would you want which signal? (3) None of these curves would change if the stress relation were different in region B. Why not?

# %% [markdown] solution
# **Answer.** (1) Confidence removes tiles near the decision boundary, from every region. The `mode` keeps the confident tiles of C and D, where errors are systematic: among its most confident quarter the error is 0.225, hardly below the 0.263 of all tiles. The distances remove regions C and D and keep ambiguous home tiles. (2) The Laplace predictive does both, because its variance $v$ grows with the distance from the labelled tiles and lowers the confidence there: error 0.083 in the best quarter, the largest gain that the Bayesian last layer brings in this lab. The fused score gives the same numbers as the Laplace confidence, not better ones; at coverage 0.8 all signals are within 0.01 of each other. This differs from the SHRUG-FM abstract, where fusion beats single signals such as the predictive entropy; the tasks, the models and the way of fusing are different. (3) A different relation at the same inputs is a concept shift. All signals are functions of the input (Week 3.7, Result 4b).

# %% [markdown]
# ## B1. The library check
#
# scikit-learn's `BayesianRidge` maximises the same evidence, except that it treats the intercept by centring without the lost degree of freedom ($n - \gamma$ instead of $n - 1 - \gamma$). Compare the prior precision, the noise and the covariance. On your own machine the package `laplace-torch` (Daxberger et al.) offers a last-layer option with the same formulas for a torch model; it is not installed here.

# %%
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import BayesianRidge

br = BayesianRidge(max_iter=2000, tol=1e-10, alpha_1=0, alpha_2=0, lambda_1=0, lambda_2=0).fit(Z_fit, fit["lai"])
V_at = np.linalg.inv(br.lambda_ * np.eye(DIM) + br.alpha_ * Z_fit.T @ Z_fit)
results["b1"] = dict(a_ratio=float(head["a"] / br.lambda_), sigma_ratio=float(head["s2"] ** 0.5 * br.alpha_**0.5),
                     coef_diff=float(np.max(np.abs(br.coef_ - head["m"]))), cov_err=float(np.max(np.abs(br.sigma_ - V_at)) / np.max(np.abs(V_at))))
print({k: round(v, 5) for k, v in results["b1"].items()})

# %% [markdown]
# ## B2. Reproduction in a small setting
#
# Lehmann et al. (arXiv:2608.16614) evaluate 16 frozen encoders under corruption. Four statements of their abstract can be asked of this lab's encoder:
#
# - **R1** Every encoder degrades as the corruption becomes more severe.
# - **R2** Temperature scaling does not counteract the degradation.
# - **R3** A Gaussian-process probe about halves the calibration error under severe cloud, at the price of about three times the error on clean data.
# - **R4** Abstention by confidence does not find the confidently wrong predictions.
#
# The corruption here is the haze of the tile generator, severity 0 to 0.8, on home tiles. Encoders: pretrained, fine-tuned, from scratch. Probes on the pretrained encoder: the logistic mode, the same with a temperature fitted on `cal` (`ev.fit_temperature`), last-layer Laplace, and scikit-learn's `GaussianProcessClassifier` with an RBF kernel (itself a Laplace approximation, in function space). Deep ensembles, the other method named in R2, are not tried.

# %%
SEVERITY = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
hazy = {h: tiles("A home", N_TEST, 300, haze=h) for h in SEVERITY}
results["b2"] = dict(encoders={}, probes={})
print("R1  " + "".join(f"{h:>15.2f}" for h in SEVERITY) + "     accuracy / ECE of the logistic mode")
for name, f in extractors.items():
    ch = stress_head(f)
    rows = [calibration(special.expit(logit_moments(ch, d["X"])[0]), d["stress"]) for d in hazy.values()]
    results["b2"]["encoders"][name] = dict(accuracy=[x["accuracy"] for x in rows], ece=[x["ece"] for x in rows])
    print(f"{name:13s}" + "".join(f"{x['accuracy']:9.3f}/{x['ece']:.3f}" for x in rows))

m_cal, _ = logit_moments(c, cal["X"])
T = ev.fit_temperature(m_cal, cal["stress"].astype(int))
gp = GaussianProcessClassifier(ConstantKernel(10.0, (1e-1, 1e4)) * RBF(5.0, (0.5, 100.0)), random_state=0).fit(Z_fit, fit["stress"])
def probe(kind, X):
    m, v = logit_moments(c, X)
    if kind == "gp":
        return gp.predict_proba((embed(frozen, X) - head["h_mean"]) / head["h_sd"])[:, 1]
    return {"mode": special.expit(m), "temperature": special.expit(m / T), "laplace": probit_predictive(m, v)}[kind]
print(f"\nR2, R3   ECE by severity (temperature {T:.2f}, GP kernel {gp.kernel_})")
for kind in ("mode", "temperature", "laplace", "gp"):
    rows = [calibration(probe(kind, d["X"]), d["stress"]) for d in hazy.values()]
    results["b2"]["probes"][kind] = dict(accuracy=[x["accuracy"] for x in rows], ece=[x["ece"] for x in rows], confidence=[x["confidence"] for x in rows])
    print(f"{kind:13s}" + "".join(f"{x['ece']:9.3f}" for x in rows) + "   accuracy" + "".join(f"{x['accuracy']:7.3f}" for x in rows))
halves = []
for d in hazy.values():                                     # R4: error of all tiles, and of the more confident half
    p = probe("temperature", d["X"]); bad = ((p > 0.5) != (d["stress"] > 0.5)).astype(float)
    halves.append([float(bad.mean()), selective_error(1 - top(p), bad, 0.5)])
results["b2"]["halves"] = halves
print("R4   error of all / of the confident half:", "  ".join(f"{a:.3f}/{b:.3f}" for a, b in halves))
results["b2"]["temperature"], results["b2"]["length_scale"] = float(T), float(gp.kernel_.k2.length_scale)

# %% [markdown]
# **Stop and explain.** State for R1, R2 and R3 whether it reproduced here, and what a failure or a success in this setting is worth.

# %% [markdown] solution
# **Answer.** **R1** reproduces for accuracy: it falls for all three encoders until it reaches chance at severity 0.4. The ECE does not rise at the first step for the pretrained encoder (0.027 to 0.023) and rises from then on. **R2** reproduces for temperature scaling: $T = 1.07$ was right on clean tiles and changes the ECE by 0.01 or less under haze. **R3** reproduces in part: the Gaussian-process probe has the larger ECE on clean tiles (1.6 times, not 3) and the smaller one under severe haze (0.363 against 0.493 at severity 0.4); at severities 0.1 and 0.2 it gains less than 0.03. At 0.8 it is calibrated because it says "one half" and is right half of the time: calibration without information. **R4** reproduces under severe haze: from severity 0.4 the confident half is *worse* than all tiles (0.63 against 0.51). Under mild haze confidence still sorts. One toy encoder with one corruption is an illustration that the mechanism can occur, not evidence about the sixteen encoders of the paper, and a failure to reproduce here would not have been evidence against them.

# %% [markdown]
# ## B3. A real encoder on your own machine (untested)
#
# Nothing of the following was run for this course. The labelled part of your pipeline stays as it is: only `embed` changes.
#
# ```python
# # UNTESTED. pip install torchgeo. Names of models and weights depend on the version: see the TorchGeo documentation.
# from torchgeo.models import ResNet50_Weights, resnet50
# net = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO)
# net.fc = torch.nn.Identity(); net.eval()
# def embed(X):          # X: tensor of tiles, with the bands, order, units and scaling that the weights were trained on
#     with torch.no_grad():
#         return net(X).numpy()
# ```
#
# Before trusting any number: (i) band order, units and ground sampling distance must match the pretraining; (ii) the two bands of your stereo system, one of them inside the O2-A feature, are not among the bands of a Sentinel-2 encoder, and $F$ in particular is a candidate for A6; (iii) split by flight or field, never by pixel; (iv) repeat A6 first: compare the head's $\sigma$ with the uncertainty of the labels and with a regression on band statistics.

# %%
results["runtime_s"] = time.time() - t_start
print(f"runtime {results['runtime_s']:.0f} s")
save_results(results)
