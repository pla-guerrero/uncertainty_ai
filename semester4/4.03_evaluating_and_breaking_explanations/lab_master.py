# %% [markdown]
# # Lab 4.3 — Evaluating and breaking explanations
#
# **Practice, 6.5 h (P2 + P4).** Suggested split: A1–A2 1.5 h, A3 (metrics from scratch, then Quantus) 1.5 h, A4 (ranking as an estimate) 1 h, A5 (parameter randomisation) 1 h, A6 (fooling SHAP) 1.5 h.
#
# Everything here is synthetic. The tiles are drawn by a generator whose class-defining object is known, so that "where should the attribution be?" has an answer for the *generator*. Whether the trained *model* uses the same pixels is a separate question, and the lab keeps the two apart. No pretrained ResNet or ViT is used: a small CNN and a small vision transformer are trained from scratch in about a minute.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.3` marks it.
#
# The library comparison needs `pip install quantus` (tested with 0.6.0). Without it, that one cell is skipped.

# %%
import itertools
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy import ndimage, stats
from sklearn.ensemble import RandomForestClassifier

from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.manual_seed(43)
rng = np.random.default_rng(43)
np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A0. Tiles, a CNN and a small ViT (given)
#
# A tile is $3 \times 24 \times 24$, values in $[0, 1]$. Background: smooth field around 0.45 plus noise. Every tile carries a bright disc that says nothing about the class. The class is set by one $8 \times 8$ patch at a random place:
#
# | Class | Patch |
# |---|---|
# | 0 | horizontal stripes |
# | 1 | vertical stripes |
# | 2 | uniformly **dark** (0.03) |
# | 3 | no patch |
#
# Class 3 is there so that class 2 cannot be recognised as "no stripes": the darkness itself is informative.

# %%
SIDE, PATCH = 24, 8

def make_tiles(n, rng):
    """Tiles (n, 3, 24, 24), labels and the mask of the class-defining patch."""
    X = np.zeros((n, 3, SIDE, SIDE), dtype=np.float32)
    y = rng.integers(0, 4, n)
    M = np.zeros((n, SIDE, SIDE), dtype=bool)
    rr, cc = np.mgrid[:SIDE, :SIDE]
    for i in range(n):
        field = ndimage.gaussian_filter(rng.standard_normal((SIDE, SIDE)), 4, mode="wrap")
        tile = 0.45 + 0.05 * field / field.std() * np.array([1.0, 0.8, 1.2])[:, None, None]
        r, c = rng.integers(0, SIDE - PATCH + 1, 2)
        while True:                                            # the disc never touches the patch
            a, b = rng.integers(3, SIDE - 3, 2)
            if not (r - 4 <= a < r + PATCH + 4 and c - 4 <= b < c + PATCH + 4):
                break
        tile = np.where((rr - a) ** 2 + (cc - b) ** 2 <= 9, 0.85, tile)
        s = slice(r, r + PATCH), slice(c, c + PATCH)
        wave = 0.2 * np.where(np.arange(PATCH) % 4 < 2, 1.0, -1.0)
        if y[i] == 0:
            tile[(slice(None), *s)] += wave[None, :, None]
        elif y[i] == 1:
            tile[(slice(None), *s)] += wave[None, None, :]
        elif y[i] == 2:
            tile[(slice(None), *s)] = 0.03
        if y[i] < 3:
            M[(i, *s)] = True
        X[i] = np.clip(tile + 0.02 * rng.standard_normal(tile.shape), 0, 1)
    return X, y, M

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(3, 16, 3, padding=1), nn.Conv2d(16, 24, 3, padding=1, stride=2), nn.Conv2d(24, 32, 3, padding=1)
        self.head = nn.Linear(32, 4)

    def forward(self, x, relu=Fn.relu):
        h = relu(self.c3(relu(self.c2(relu(self.c1(x))))))
        return self.head(h.mean((2, 3)))

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.heads = nn.LayerNorm(d), nn.LayerNorm(d), heads
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2) / math.sqrt(D // self.heads)).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))

class SmallViT(nn.Module):
    """4 x 4 patches, 36 tokens, two transformer blocks, mean pooling."""
    def __init__(self, d=48):
        super().__init__()
        self.embed = nn.Conv2d(3, d, 4, stride=4)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 36, d))
        self.blocks = nn.Sequential(Block(d, 4), Block(d, 4))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 4)

    def forward(self, x):
        h = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(h)).mean(1))

def train(model, X, y, epochs, seed, lr=3e-3):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(X) // 64))
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for k in range(len(X) // 64):
            b = perm[64 * k: 64 * (k + 1)]
            opt.zero_grad()
            Fn.cross_entropy(model(X[b]), y[b]).backward()
            opt.step()
            sched.step()
    return model.eval().requires_grad_(False)

Xtr, ytr, _ = make_tiles(3000, rng)
Xte, yte, Mte = make_tiles(800, rng)
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
Xtr_t, ytr_t = T(Xtr), torch.as_tensor(ytr)

def build(kind, seed, epochs):
    torch.manual_seed(seed)
    return train(SmallCNN() if kind == "cnn" else SmallViT(), Xtr_t, ytr_t, epochs, seed)

models = {"cnn": build("cnn", 0, 10), "vit": build("vit", 0, 14)}
results["a0"] = {}
for name, m in models.items():
    acc = float((m(T(Xte)).argmax(1).numpy() == yte).mean())
    results["a0"][name] = dict(accuracy=acc, n_params=sum(p.numel() for p in m.parameters()))
    print(f"{name}: test accuracy {acc:.3f}, {results['a0'][name]['n_params']} parameters")

ok = (yte < 3) & np.all([m(T(Xte)).argmax(1).numpy() == yte for m in models.values()], axis=0)
idx = np.concatenate([np.flatnonzero(ok & (yte == c))[:40] for c in range(3)])
Xev, yev, Mev = Xte[idx], yte[idx], Mte[idx]
print(f"evaluation set: {len(idx)} tiles of classes 0-2 that both models classify correctly")

# %% [markdown]
# ## A1. Baselines of integrated gradients
#
# For a baseline $\mathbf b$, $\ \phi_i = (x_i - b_i)\int_0^1 \partial_i f\big(\mathbf b + \alpha(\mathbf x - \mathbf b)\big)\,d\alpha$. Use the midpoint rule.
#
# 1. Implement `integrated_gradients` for a batch and a scalar output per tile (the logit of class `y`).
# 2. Check it on the FLD retrieval $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with two baselines: zero radiance, and a non-fluorescent reference with the same $d$ and $L_\text{out}$.
# 3. Apply it to both networks with three baselines: zero, the mean spectrum of the training tiles, and a blurred copy of the tile. Record the completeness error and the share of the absolute attribution inside the patch, for the dark class separately.

# %%
def integrated_gradients(f, x, b, steps=32):
    """Attributions of f (batch -> one scalar per element) at x relative to b. Same shape as x."""
    # >>> SOLUTION
    total = torch.zeros_like(x)
    for a in (torch.arange(steps) + 0.5) / steps:
        z = (b + a * (x - b)).detach().requires_grad_(True)
        total += torch.autograd.grad(f(z).sum(), z)[0]
    return (x - b) * total / steps
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fld(z):                                                     # columns L_in, L_out, d
    return (z[:, 0] - z[:, 2] * z[:, 1]) / (1 - z[:, 2])

x_fld = torch.tensor([[62.6155, 154.2887, 0.40]], dtype=torch.float64)
# >>> SOLUTION
b_zero = torch.tensor([[0.0, 0.0, 0.40]], dtype=torch.float64)
b_ref = torch.tensor([[0.40 * 154.2887, 154.2887, 0.40]], dtype=torch.float64)
# === STUB
#| b_zero = ...   # TODO: zero radiance in both bands, same d
#| b_ref = ...    # TODO: the non-fluorescent reference with the same L_out and d
# <<< END
results["a1"] = {"fld_zero": integrated_gradients(fld, x_fld, b_zero)[0].tolist(),
                 "fld_ref": integrated_gradients(fld, x_fld, b_ref)[0].tolist(), "fld_F": float(fld(x_fld))}
print("FLD, zero baseline      (L_in, L_out, d):", np.round(results["a1"]["fld_zero"], 2))
print("FLD, reference baseline (L_in, L_out, d):", np.round(results["a1"]["fld_ref"], 2))

MEAN = Xtr.mean((0, 2, 3))
def fills(X):
    """The three replacement images used all through the lab."""
    X = np.asarray(X)
    return {"zero": np.zeros_like(X), "mean": np.broadcast_to(MEAN[None, :, None, None], X.shape).astype(np.float32),
            "blur": ndimage.gaussian_filter(X, (0, 0, 3, 3)).astype(np.float32)}

def logit_fn(model, y):
    y = torch.as_tensor(y)
    return lambda z: model(z).gather(1, y[:, None])[:, 0]

def patch_share(a, M):
    """Share of the absolute attribution (bands summed first) that lies in the mask, per tile."""
    a = np.abs(a)
    return (a * M).sum((1, 2)) / a.sum((1, 2))

ig_maps = {m: {} for m in models}
print(f"\n{'model':5s} {'baseline':8s} {'completeness error':>19s} {'share in patch: stripes':>24s} {'dark':>6s}   class the model gives the baseline image")
for m, model in models.items():
    f = logit_fn(model, yev)
    for b, B in fills(Xev).items():
        a = integrated_gradients(f, T(Xev), T(B))
        gap = f(T(Xev)) - f(T(B))
        err = float(((a.sum((1, 2, 3)) - gap).abs() / gap.abs().clamp_min(1)).median())
        ig_maps[m][b] = a.sum(1).numpy()
        share = patch_share(ig_maps[m][b], Mev)
        base_class = np.bincount(model(T(B)).argmax(1).numpy(), minlength=4) / len(B)
        results["a1"][f"{m}_{b}"] = dict(completeness=err, stripes=float(share[yev < 2].mean()), dark=float(share[yev == 2].mean()),
                                         base_class=base_class.tolist())
        r = results["a1"][f"{m}_{b}"]
        print(f"{m:5s} {b:8s} {err:19.4f} {r['stripes']:24.2f} {r['dark']:6.2f}   {np.round(base_class, 2)}")
print("area share of the patch:", round(PATCH**2 / SIDE**2, 3))

agree = {}
for m in models:
    for p, q in itertools.combinations(("zero", "mean", "blur"), 2):
        agree[f"{m}_{p}_{q}"] = float(np.mean([stats.spearmanr(u.ravel(), v.ravel())[0] for u, v in zip(ig_maps[m][p], ig_maps[m][q])]))
results["a1"]["agreement"] = agree
print("mean rank correlation of IG maps between baselines:", {k: round(v, 2) for k, v in agree.items()})

# %%
show = [int(np.flatnonzero(yev == c)[0]) for c in range(3)]
fig, ax = plt.subplots(3, 4, figsize=(9, 6.6))
for r, i in enumerate(show):
    ax[r, 0].imshow(Xev[i].transpose(1, 2, 0), vmin=0, vmax=1)
    ax[r, 0].set_ylabel(f"class {yev[i]}")
    for c, b in enumerate(("zero", "mean", "blur")):
        v = np.abs(ig_maps["cnn"][b][i]).max()
        ax[r, c + 1].imshow(ig_maps["cnn"][b][i], cmap="RdBu_r", vmin=-v, vmax=v)
        ax[0, c + 1].set_title(f"IG, {b} baseline")
for a in ax.ravel():
    a.set_xticks([]), a.set_yticks([])
fig.suptitle("CNN: one tile per class, three baselines")
plt.show()

# %% [markdown]
# **Stop and explain.** The three maps of a tile belong to one model and one prediction. In what sense are they all correct? What does the zero baseline do to the dark patch, and why does completeness not protect you from it?

# %% [markdown] solution
# **Answer.** Each map decomposes a different difference, $f(\mathbf x) - f(\mathbf b)$ for its own $\mathbf b$. They are correct answers to three questions. A pixel whose value is close to the baseline has a factor $x_i - b_i$ close to zero, so with the zero baseline the dark patch of the CNN receives 2 % of the absolute attribution although it covers 11 % of the tile and its darkness defines the class. With the mean baseline it receives 87 %. Completeness still holds: the total is right, and what the patch cannot receive is found elsewhere. There is a second problem: both networks assign the all-zero image to the dark class. For a dark tile, the zero baseline asks "why dark class rather than a darker example of the dark class?". A sum rule constrains the total and says nothing about the distribution. The FLD check shows it in two numbers: with zero radiance as baseline the two bands receive $+104.4$ and $-102.9$; with the non-fluorescent reference they receive 1.5 and 0.

# %% [markdown]
# ## A2. The impossibility theorem, built by hand
#
# The notes prove: for a complete and linear method, and a baseline that puts mass outside the window $|x'_j - x_j| \le \delta$, a model can have **any** attribution for feature $j$ together with **any** behaviour inside the window.
#
# 1. Write `tail_slope`: with $g$ inside the window and a linear tail on the left, find the slope that gives feature $j$ the attribution `target`. Baseline: a sample of values of feature $j$ (a one-element sample is a fixed baseline).
# 2. Build two ReLU networks with local slopes $+1$ and $-1$ and the same attribution. Check with integrated gradients and with the Shapley value of a one-dimensional function.
# 3. Repaint the attribution map of the trained CNN without changing the network's output anywhere in the box $\lVert\mathbf x' - \mathbf x\rVert_\infty \le \delta$.

# %%
X0, DELTA = 0.6, 0.1
def piecewise(t, slope_in, s):
    """g(t) = 0.5 + slope_in (t - X0) for t >= X0 - DELTA; continued to the left of the window with slope s. ReLU form."""
    edge = X0 - DELTA
    return 0.5 + slope_in * (t - X0) + (slope_in - s) * torch.relu(edge - t)

def tail_slope(target, slope_in, base):
    """The slope s for which f(X0) - mean f(base) equals target. base: 1-d array of baseline values, none right of the window."""
    # >>> SOLUTION
    edge = X0 - DELTA
    inside = np.mean(slope_in * (X0 - base))                     # attribution if the inner line were continued everywhere
    reach = np.mean(np.clip(edge - base, 0, None))               # > 0 if the baseline has mass left of the window
    return slope_in - (inside - target) / reach
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

background = rng.uniform(0.0, 0.7, 400)
results["a2"] = {}
print(f"{'baseline':>10s} {'local slope':>12s} {'tail slope':>11s} {'IG':>8s} {'SHAP':>8s} {'f(x+d)-f(x-d)':>14s}")
for label, base in (("zero", np.zeros(1)), ("sample", background)):
    for slope_in in (1.0, -1.0):
        s = tail_slope(0.2, slope_in, base)
        f1 = lambda z: piecewise(z[:, 0], slope_in, s)
        xs = torch.full((len(base), 1), X0, dtype=torch.float64)
        ig = float(integrated_gradients(f1, xs, torch.as_tensor(base)[:, None], steps=2000).mean())
        shap = float(f1(xs).mean() - f1(torch.as_tensor(base)[:, None]).mean())
        q = torch.tensor([[X0 + DELTA], [X0 - DELTA]], dtype=torch.float64)
        query = float(f1(q)[0] - f1(q)[1])
        results["a2"][f"{label}_{int(slope_in)}"] = dict(tail=float(s), ig=ig, shap=shap, query=query)
        print(f"{label:>10s} {slope_in:12.0f} {s:11.3f} {ig:8.4f} {shap:8.4f} {query:14.3f}")

# %%
i0 = show[0]
x0, y0 = T(Xev[i0:i0 + 1]), yev[i0:i0 + 1]
f0 = logit_fn(models["cnn"], y0)
phi0 = integrated_gradients(f0, x0, torch.zeros_like(x0))
target = torch.zeros(1, 3, SIDE, SIDE)                          # the map we want: a cross, far from anything the class depends on
for k in range(SIDE):
    target[0, :, k, k] = target[0, :, k, SIDE - 1 - k] = float(phi0.sum()) / (3 * 2 * SIDE)
EPS = 0.05
# >>> SOLUTION
coef = (phi0 - target) / (x0 - EPS).clamp_min(1e-6)              # one coefficient per pixel and band
# === STUB
#| coef = ...   # TODO: so that adding sum_j coef_j relu(x_j - EPS - x'_j) moves the attribution of j from phi0_j to target_j
# <<< END
f_painted = lambda z: f0(z) + (coef * torch.relu(x0 - EPS - z)).sum((1, 2, 3))
phi1 = integrated_gradients(f_painted, x0, torch.zeros_like(x0), steps=2000)
inside = x0 + EPS * (2 * torch.rand(200, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(1)) - 1)
f0_many = logit_fn(models["cnn"], np.repeat(y0, 200))
d_inside = float(((coef * torch.relu(x0 - EPS - inside)).sum((1, 2, 3))).abs().max())
results["a2"]["paint"] = dict(min_pixel=float(x0.min()), corr_to_target=float(np.corrcoef(phi1.sum(1).ravel(), target.sum(1).ravel())[0, 1]),
                              corr_to_original=float(np.corrcoef(phi1.sum(1).ravel(), phi0.sum(1).ravel())[0, 1]),
                              max_change_inside=d_inside, spread_inside=float(f0_many(inside).std()), logit=float(f0(x0)[0]))
print({k: round(v, 4) for k, v in results["a2"]["paint"].items()})
fig, ax = plt.subplots(1, 3, figsize=(8, 2.8))
for a, (im, t) in zip(ax, ((phi0, "IG of the CNN"), (phi1, "IG of the modified CNN"))):
    v = float(im.sum(1).abs().max())
    a.imshow(im.sum(1)[0], cmap="RdBu_r", vmin=-v, vmax=v), a.set_title(t)
ax[2].imshow(Xev[i0].transpose(1, 2, 0), vmin=0, vmax=1), ax[2].set_title("the tile")
plt.show()

# %% [markdown]
# **Stop and explain.** What can a user who sees only the attribution say about the sign of the local slope? What does the last column of the table cost, compared with an attribution? Does this show that the attribution of the *unmodified* CNN is misleading?

# %% [markdown] solution
# **Answer.** Nothing that holds for every model of the class: a rule that reads 0.2 and answers "increasing" is right for one of the two networks and wrong for the other, and randomising the rule only trades one error for the other. Two evaluations of the model, at the edges of the window, settle whether the output is higher on the right or on the left. The result is a statement about what can be *guaranteed* from the attribution. It does not say that the attribution of the unmodified CNN is wrong, or that IG correlates poorly with local behaviour in networks as they are usually trained. It says that the agreement, where it exists, comes from a property of those networks that has to be checked, not from completeness and linearity.

# %% [markdown]
# ## A3. Faithfulness metrics from scratch, then Quantus
#
# Order the pixels by attribution, largest first, and replace them in steps.
#
# - **Deletion**: start from the tile, replace the top pixels by a fill. Score: mean probability of the class over the curve. Lower is better.
# - **Insertion**: start from the fill, insert the top pixels. Higher is better.
# - **Localisation** (available only because the generator is known): the share of the top 64 pixels that lie in the patch (64 is the area of the patch).
#
# The fill is itself a baseline. Use the same three. Methods: random, a Sobel edge detector (uses no model at all), absolute gradient, IG with three baselines, and occlusion with the mean fill.

# %%
STEPS = 9                                                       # 9 steps of 64 pixels: one step is the area of the patch
def perturbation_curve(model, X, y, maps, fill, insert=False):
    """Probability of class y after 0..STEPS steps; pixels ordered by maps (n, H, W), largest first. Shape (n, STEPS + 1)."""
    # >>> SOLUTION
    n = len(X)
    rank = np.argsort(np.argsort(-maps.reshape(n, -1), axis=1, kind="stable"), axis=1).reshape(n, 1, SIDE, SIDE)
    per_step = SIDE**2 // STEPS
    out = []
    for k in range(STEPS + 1):
        taken = rank < k * per_step
        Z = np.where(taken, X, fill) if insert else np.where(taken, fill, X)
        out.append(model(T(Z)).softmax(1).numpy()[np.arange(n), y])
    return np.stack(out, 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def occlusion(model, X, y, w=4, stride=2):
    """Mean drop of the logit when a w x w window is set to the mean spectrum, averaged over the windows covering a pixel."""
    f, n = logit_fn(model, y), len(X)
    base, acc, cnt = f(T(X)).numpy(), np.zeros((n, SIDE, SIDE)), np.zeros((SIDE, SIDE))
    for r in range(0, SIDE - w + 1, stride):
        for c in range(0, SIDE - w + 1, stride):
            Z = X.copy()
            Z[:, :, r:r + w, c:c + w] = MEAN[None, :, None, None]
            acc[:, r:r + w, c:c + w] += (base - f(T(Z)).numpy())[:, None, None]
            cnt[r:r + w, c:c + w] += 1
    return acc / cnt

def abs_gradient(model, X, y):
    z = T(X).requires_grad_(True)
    return torch.autograd.grad(logit_fn(model, y)(z).sum(), z)[0].abs().sum(1).numpy()

def sobel(X):
    g = X.mean(1)
    return np.hypot(ndimage.sobel(g, 1), ndimage.sobel(g, 2))

METHODS = ["random", "edges", "gradient", "IG zero", "IG mean", "IG blur", "occlusion"]
METRICS = [f"{k} {b}" for k in ("deletion", "insertion") for b in ("zero", "mean", "blur")] + ["localisation"]

def all_maps(model, X, y, seed=0):
    f, B = logit_fn(model, y), fills(X)
    ig = {b: integrated_gradients(f, T(X), T(B[b])).sum(1).numpy() for b in B}
    return {"random": np.random.default_rng(seed).random((len(X), SIDE, SIDE)), "edges": sobel(X), "gradient": abs_gradient(model, X, y),
            "IG zero": ig["zero"], "IG mean": ig["mean"], "IG blur": ig["blur"], "occlusion": occlusion(model, X, y)}

def localisation(maps, M):
    top = np.argsort(np.argsort(-maps.reshape(len(maps), -1), axis=1, kind="stable"), axis=1) < 64
    return (top & M.reshape(len(M), -1)).sum(1) / 64

def score_all(model, X, y, M, maps):
    """Scores (tiles, methods, metrics), oriented so that larger is better."""
    S, B = np.zeros((len(X), len(METHODS), len(METRICS))), fills(X)
    for j, name in enumerate(METHODS):
        for k, b in enumerate(("zero", "mean", "blur")):
            S[:, j, k] = -perturbation_curve(model, X, y, maps[name], B[b]).mean(1)
            S[:, j, 3 + k] = perturbation_curve(model, X, y, maps[name], B[b], insert=True).mean(1)
        S[:, j, 6] = localisation(maps[name], M)
    return S

maps = {m: all_maps(model, Xev, yev) for m, model in models.items()}
S = {m: score_all(model, Xev, yev, Mev, maps[m]) for m, model in models.items()}
results["a3"] = {m: {"scores": S[m].mean(0).tolist()} for m in S}
results["a3"].update(methods=METHODS, metrics=METRICS)
ranks_of = lambda s: stats.rankdata(-s, axis=0)                  # rank 1 = best, per column
for m in S:
    R = ranks_of(S[m].mean(0))
    results["a3"][m]["ranks"] = R.tolist()
    print(f"\n{m}: rank of each method under each metric (1 = best)\n{'':10s}" + " ".join(f"{k.replace('deletion', 'del').replace('insertion', 'ins')[:9]:>9s}" for k in METRICS))
    for j, name in enumerate(METHODS):
        print(f"{name:10s}" + " ".join(f"{int(v):9d}" for v in R[j]))

# %% [markdown]
# **How much do the metrics agree?** Kendall's $\tau$ between the rankings that two metrics give to the seven methods: 1 for the same order, 0 for unrelated orders.

# %%
def tau_matrix(s):
    """Kendall tau between the columns of a (methods, metrics) score matrix."""
    K = s.shape[1]
    return np.array([[stats.kendalltau(s[:, a], s[:, b])[0] for b in range(K)] for a in range(K)])

for m in S:
    tau = tau_matrix(S[m].mean(0))
    off = tau[np.triu_indices(7, 1)]
    results["a3"][m].update(tau=tau.tolist(), tau_mean=float(off.mean()), tau_min=float(off.min()), n_winners=len(set(ranks_of(S[m].mean(0)).argmin(0))),
                            winners=[METHODS[j] for j in ranks_of(S[m].mean(0)).argmin(0)])
    print(f"{m}: mean tau {off.mean():.2f}, smallest {off.min():.2f}; winners by metric: {results['a3'][m]['winners']}")

# %% [markdown]
# **What the fill does on its own.** Delete in *random* order. After one step (a ninth of the pixels, scattered over the tile), how probable is the class still?

# %%
results["a3"]["random_step1"] = {}
for m, model in models.items():
    row = {}
    for b, B in fills(Xev).items():
        c = perturbation_curve(model, Xev, yev, maps[m]["random"], B)
        row[b] = dict(stripes=float(c[yev < 2, 1].mean()), dark=float(c[yev == 2, 1].mean()), dark_end=float(c[yev == 2, -1].mean()))
    results["a3"]["random_step1"][m] = row
    print(m, {b: {k: round(v, 2) for k, v in r.items()} for b, r in row.items()})

# %% [markdown]
# ### The library
#
# Quantus implements the same idea as `PixelFlipping`. Its features are the single values (band and pixel), not the pixels, so the comparison uses IG maps per band. Predict first: does `perturb_baseline="black"` mean zero?

# %%
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import quantus
    HAVE_QUANTUS = True
except ImportError:
    HAVE_QUANTUS = False
results["a3"]["quantus"] = HAVE_QUANTUS

def flipping_curve(model, X, y, A, value, per_step=96):
    """From scratch: per-value flipping, one fill value per tile; probabilities after 1, 2, ... steps."""
    # >>> SOLUTION
    n, order, Z, out = len(X), np.argsort(-A.reshape(len(X), -1), axis=1), X.reshape(len(X), -1).copy(), []
    for k in range(0, order.shape[1], per_step):
        np.put_along_axis(Z, order[:, k:k + per_step], np.broadcast_to(np.asarray(value, np.float32).reshape(-1, 1), (n, 1)), 1)
        out.append(model(T(Z.reshape(X.shape))).softmax(1).numpy()[np.arange(n), y])
    return np.stack(out, 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if HAVE_QUANTUS:
    n_q, cnn = 30, models["cnn"]
    sel = np.arange(0, len(Xev), len(Xev) // n_q)[:n_q]
    Aq = integrated_gradients(logit_fn(cnn, yev[sel]), T(Xev[sel]), torch.zeros(n_q, 3, SIDE, SIDE)).numpy()
    def quantus_curve(baseline):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metric = quantus.PixelFlipping(features_in_step=96, perturb_baseline=baseline, normalise=False, abs=False,
                                           return_auc_per_sample=False, disable_warnings=True)
            return np.array(metric(model=cnn, x_batch=Xev[sel].copy(), y_batch=yev[sel], a_batch=Aq.copy(), channel_first=True,
                                   softmax=True, device="cpu"))
    q_zero, q_black = quantus_curve(0.0), quantus_curve("black")
    own_zero = flipping_curve(cnn, Xev[sel], yev[sel], Aq, np.zeros(n_q))
    own_min = flipping_curve(cnn, Xev[sel], yev[sel], Aq, Xev[sel].min((1, 2, 3)))
    results["a3"]["quantus_check"] = dict(version=quantus.__version__, zero_diff=float(np.abs(q_zero - own_zero).max()),
                                          black_vs_zero=float(np.abs(q_black - own_zero).max()), black_vs_min=float(np.abs(q_black - own_min).max()),
                                          mean_zero=float(q_zero.mean()), mean_black=float(q_black.mean()),
                                          median_min=float(np.median(Xev[sel].min((1, 2, 3))[yev[sel] < 2])))
    print({k: (v if isinstance(v, str) else round(v, 5)) for k, v in results["a3"]["quantus_check"].items()})
else:
    print("quantus is not installed: skipped")

# %% [markdown]
# **Stop and explain.** Look for the pairs "IG with baseline $b$" and "metric with fill $b$". Is a metric with a given fill a neutral judge of methods? What did Quantus mean by "black"?

# %% [markdown] solution
# **Answer.** For an additive model, IG with baseline $\mathbf b$ lists exactly the output changes that replacing a pixel by $b_i$ produces, so no ordering has a better deletion curve for that fill (notes, section 7). A network is not additive and the guarantee is gone, but the pattern is visible here: in both networks, deletion with each of the three fills puts the IG map with the *same* baseline first. IG with the zero baseline is first under one fill and sixth or seventh under the other two. Method and metric share an assumption about what "removed" means; a high score confirms that they share it, not that it is the right one.
#
# The fill also acts on its own. Zeroing a random ninth of the pixels leaves the stripe classes a mean probability of 0.02 in the CNN; with the mean fill it is 0.87. In the other direction, a dark tile replaced entirely by zeros is still classified as dark with probability 1.00: this fill cannot remove the dark class at all. Under the zero fill the CNN's scores are nearly the same for all methods, and a random map wins the insertion score.
#
# Quantus takes "black" to be the **smallest value in the tile**, not zero: its curves equal the from-scratch version with the tile minimum. On reflectance tiles without a dark object the minimum is well above zero, and single tiles differ by up to nearly the full probability range. Report the fill value, not its name.

# %% [markdown]
# ## A4. A ranking is an estimate
#
# The scores are means over 120 tiles. Another 120 tiles would give other means, and possibly another order.
#
# 1. Bootstrap the tiles (Week 1.3). Resample **tiles**, not tile–method pairs: the methods are compared on the same tiles.
# 2. For each metric: the probability that the winner stays the winner, and the 95 % interval of each rank.
# 3. Compare all 21 pairs of methods with paired tests and Holm's correction (Week 1.4).
# 4. Repeat with evaluation sets of 10 and 30 tiles.

# %%
def bootstrap_means(s, B, rng, n=None):
    """Bootstrap replicates of the mean over tiles: s (tiles, methods, metrics) -> (B, methods, metrics)."""
    # >>> SOLUTION
    n = n or len(s)
    return np.stack([s[rng.integers(0, len(s), n)].mean(0) for _ in range(B)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def holm_reject(p, alpha=0.05):
    """Boolean array of rejections by Holm's step-down procedure."""
    # >>> SOLUTION
    p, order = np.asarray(p), np.argsort(p)
    passed = p[order] <= alpha / (len(p) - np.arange(len(p)))
    k = len(p) if passed.all() else int(np.argmin(passed))
    out = np.zeros(len(p), bool)
    out[order[:k]] = True
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

PAIRS = list(itertools.combinations(range(len(METHODS)), 2))
brng = np.random.default_rng(4)
results["a4"] = {}
for m in S:
    out = {}
    for n in (10, 30, 120):
        boot = bootstrap_means(S[m], 1000, brng, n)
        rk = stats.rankdata(-boot, axis=1)
        win = S[m].mean(0).argmax(0)
        p_win = np.array([(rk[:, win[k], k] == 1).mean() for k in range(7)])
        same_order = np.array([(rk[:, :, k] == ranks_of(S[m].mean(0))[:, k]).all(1).mean() for k in range(7)])
        out[str(n)] = dict(p_win=p_win.tolist(), same_order=same_order.tolist())
        if n == 120:
            width = np.quantile(rk, 0.975, axis=0) - np.quantile(rk, 0.025, axis=0)
            taus = np.array([tau_matrix(b)[np.triu_indices(7, 1)].mean() for b in boot[:200]])
            out.update(rank_width=width.mean(0).tolist(), tau_mean_ci=np.quantile(taus, [0.025, 0.975]).tolist())
    n_raw, n_holm = [], []
    for k in range(7):
        p = [stats.ttest_rel(S[m][:, a, k], S[m][:, b, k]).pvalue for a, b in PAIRS]
        n_raw.append(int((np.array(p) < 0.05).sum())), n_holm.append(int(holm_reject(np.nan_to_num(p, nan=1.0)).sum()))
    out.update(pairs_raw=n_raw, pairs_holm=n_holm)
    results["a4"][m] = out
    print(f"\n{m}{'':17s}" + " ".join(f"{k.replace('deletion', 'del').replace('insertion', 'ins')[:9]:>9s}" for k in METRICS))
    for n in ("10", "30", "120"):
        print(f"P(winner), n={n:>4s}    " + " ".join(f"{v:9.2f}" for v in out[n]["p_win"]))
    print("P(whole order), n=120" + " ".join(f"{v:9.2f}" for v in out["120"]["same_order"])[1:])
    print("pairs of 21, raw    " + " ".join(f"{v:9d}" for v in n_raw))
    print("pairs of 21, Holm   " + " ".join(f"{v:9d}" for v in n_holm))
    print(f"mean tau between metrics: {results['a3'][m]['tau_mean']:.2f}, 95 % interval [{out['tau_mean_ci'][0]:.2f}, {out['tau_mean_ci'][1]:.2f}]")

# %% [markdown]
# **What the bootstrap does not see.** The tiles were resampled, the network was not. Train two more CNNs that differ only in the seed, and compare their winners with the bootstrap's confidence.

# %%
S_seed = [S["cnn"]]
for seed in (1, 2):
    other = build("cnn", seed, 10)
    S_seed.append(score_all(other, Xev, yev, Mev, all_maps(other, Xev, yev)))
wins = [[METHODS[j] for j in s.mean(0).argmax(0)] for s in S_seed]
changed = [k for k in range(7) if len({w[k] for w in wins}) > 1]
confident = [k for k in range(7) if results["a4"]["cnn"]["120"]["p_win"][k] > 0.95]
tile_sd = np.median([S["cnn"][:, j, k].std(ddof=1) / np.sqrt(120) for j in range(1, 7) for k in range(7)])
seed_sd = np.median(np.std([s.mean(0) for s in S_seed], axis=0, ddof=1)[1:])
results["a4"]["seeds"] = dict(winners=wins, n_changed=len(changed), n_confident=len(confident), n_confident_changed=len(set(changed) & set(confident)),
                              tile_se=float(tile_sd), seed_sd=float(seed_sd))
for k in range(7):
    print(f"{METRICS[k]:15s} winners for seeds 0, 1, 2: {[w[k] for w in wins]}")
print({k: v for k, v in results["a4"]["seeds"].items() if k != "winners"})

# %% [markdown]
# **Stop and explain.** You are asked which method is best for this CNN. Name the sources of variation that a statement "method A is better than method B" must survive, and say which of them your interval covers.

# %% [markdown] solution
# **Answer.** (i) The evaluation tiles: covered by the bootstrap (median standard error of a mean score 0.015). (ii) The number of comparisons: 21 pairs for each metric, handled by Holm within a metric. (iii) The trained network: not covered. The scatter between three seeds is about twice as large (0.029), and the two winners in which the bootstrap had full confidence both change with the seed. Three seeds are enough to see this and too few to estimate it well. (iv) The metric and its fill: not sampling error at all. More tiles make the disagreement between metrics more certain, they do not remove it, because the metrics have different estimands. The defensible statement names the metric and the fill, gives the paired interval over tiles, and shows the result for several trained networks.

# %% [markdown]
# ## A5. Parameter randomisation (Adebayo et al.)
#
# An attribution that is meant to explain the trained model should change when the model's parameters are replaced by random ones. Re-initialise the CNN from the output layer downwards (cascading) and compare each map with the original by rank correlation of absolute values. Methods: gradient, IG with the zero baseline, guided backpropagation and the edge detector.
#
# Guided backpropagation is the gradient, except that at every ReLU the backward signal is also clipped at zero. Implement the ReLU.
#
# **Claim to reproduce (qualitative):** gradient maps are sensitive to the parameters; guided backpropagation is much less sensitive to those of the higher layers.

# %%
class GuidedReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp_min(0)

    @staticmethod
    def backward(ctx, g):
        # >>> SOLUTION
        (x,) = ctx.saved_tensors
        return g * (x > 0) * (g > 0)
        # === STUB
        #| raise NotImplementedError("TODO: pass g only where the input and g are positive")
        # <<< END

def guided_backprop(model, X, y):
    z = T(X).requires_grad_(True)
    out = model(z, relu=GuidedReLU.apply).gather(1, torch.as_tensor(y)[:, None]).sum()
    return torch.autograd.grad(out, z)[0]

def raw_maps(model, X, y):
    z = T(X).requires_grad_(True)
    g = torch.autograd.grad(logit_fn(model, y)(z).sum(), z)[0]
    return {"gradient": g, "IG zero": integrated_gradients(logit_fn(model, y), T(X), torch.zeros_like(T(X))), "guided": guided_backprop(model, X, y)}

def rank_corr(a, b, absolute=True):
    """Mean over tiles of the Spearman correlation; channels summed (after the absolute value if absolute)."""
    a, b = [(v.abs() if absolute else v).sum(1).reshape(len(v), -1).numpy() for v in (a, b)]
    return float(np.mean([stats.spearmanr(u, v)[0] for u, v in zip(a, b)]))

LAYERS = ["head", "c3", "c2", "c1"]
n_rep = 4
sel_r = np.arange(0, 120, 3)                                  # 40 tiles
orig = raw_maps(models["cnn"], Xev[sel_r], yev[sel_r])
curve = {k: np.zeros((n_rep, 4)) for k in orig}
curve_signed = {k: np.zeros((n_rep, 4)) for k in orig}
for rep in range(n_rep):
    torch.manual_seed(100 + rep)
    rand = SmallCNN().eval().requires_grad_(False)
    rand.load_state_dict(models["cnn"].state_dict())
    for l, layer in enumerate(LAYERS):
        getattr(rand, layer).reset_parameters()                 # cascading: the earlier ones stay random
        new = raw_maps(rand, Xev[sel_r], yev[sel_r])
        for k in orig:
            curve[k][rep, l] = rank_corr(orig[k], new[k])
            curve_signed[k][rep, l] = rank_corr(orig[k], new[k], absolute=False)
edge_t = T(sobel(Xev[sel_r]))[:, None]
results["a5"] = {"layers": LAYERS, "abs": {k: v.mean(0).tolist() for k, v in curve.items()}, "abs_sd": {k: v.std(0, ddof=1).tolist() for k, v in curve.items()},
                 "signed": {k: v.mean(0).tolist() for k, v in curve_signed.items()},
                 "signed_sd": {k: v.std(0, ddof=1).tolist() for k, v in curve_signed.items()},
                 "edge_vs": {k: rank_corr(edge_t, v) for k, v in orig.items()}}
print(f"{'rank correlation with the original, |map|':42s}" + " ".join(f"{'+' + l:>7s}" for l in LAYERS))
for k in orig:
    print(f"{k:42s}" + " ".join(f"{v:7.2f}" for v in results["a5"]["abs"][k]) + "   (sd over re-initialisations " + " ".join(f"{v:.2f}" for v in results["a5"]["abs_sd"][k]) + ")")
print("signed maps:")
for k in orig:
    print(f"{k:42s}" + " ".join(f"{v:7.2f}" for v in results["a5"]["signed"][k]) + "   (sd " + " ".join(f"{v:.2f}" for v in results["a5"]["signed_sd"][k]) + ")")
print("edge detector (uses no model: 1.00 throughout) against each original map:", {k: round(v, 2) for k, v in results["a5"]["edge_vs"].items()})

# %% [markdown]
# **Stop and explain.** Does the claim reproduce here? What would it mean, and what not, if a method passed this test?

# %% [markdown] solution
# **Answer.** In part. With signed maps it reproduces clearly: after the head and the last convolution have been replaced, the guided map still has a rank correlation of about 0.8 with the original, the gradient 0.00 on average over four re-initialisations, but with a standard deviation of 0.28 between them. With absolute values, guided backpropagation is less sensitive to the head (0.96 against 0.70), but after the last convolution both stand at about 0.5, and after all layers both are near 0.2. This network has three convolutions; the paper studied much deeper ones, and the lab says nothing about those.
#
# Passing is necessary, not sufficient: it shows that the map depends on the parameters, not that it reports the right thing about them. A map of pseudo-random numbers seeded by the parameters would pass. Failing means that the map is determined largely by the input and the architecture. The absolute rank correlation of IG stays near 0.4 to the end for a simple reason: the factor $x_i - b_i$ is common to both maps.

# %% [markdown]
# ## A6. A model that fools SHAP (Slack et al.)
#
# A synthetic "stress classifier" for canopy tiles. Six features: red, red-edge and NIR reflectance (one latent variable, strongly correlated), shade fraction and sun elevation (a second latent variable), and a sensor jitter that is independent of everything.
#
# The model $f$ is useless for its purpose: it only reads the **sun elevation**, so it recognises the time of the flight. Its owner hides this. A detector recognises the composite points that marginal SHAP evaluates, and the model answers them with $\psi$, which reads only the jitter.
#
# 1. Exact Shapley values by enumerating the $2^6$ coalitions.
# 2. Train the detector, build $e$, and compare which feature comes first.
# 3. Explain $e$ again with a value function that queries only **real** points: the mean of $e$ over the nearest neighbours in the features of $S$.

# %%
NAMES = ["red", "red edge", "NIR", "shade", "sun elevation", "jitter"]
P, SUN, JIT = 6, 4, 5
def make_table(n, rng):
    v, s, e = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal((n, 5))
    Z = np.column_stack([-v, v, v, -s, s]) + 0.15 * e
    return np.column_stack([Z / np.sqrt(1 + 0.15**2), rng.standard_normal(n)])    # all features have mean 0 and variance 1

trng = np.random.default_rng(6)
Ztr, Zte, Zbg = make_table(4000, trng), make_table(100, trng), make_table(60, trng)
f_biased = lambda Z: (Z[:, SUN] > 0).astype(float)
psi = lambda Z: (Z[:, JIT] > 0).astype(float)

COAL = np.array(list(itertools.product([False, True], repeat=P)))          # 64 x 6
def shapley_from_values(V):
    """Shapley values from V of shape (points, 64), ordered as COAL."""
    # >>> SOLUTION
    size, code = COAL.sum(1), COAL @ (1 << np.arange(P))
    where = np.empty(2**P, int)
    where[code] = np.arange(2**P)
    phi = np.zeros((len(V), P))
    for j in range(P):
        out = np.flatnonzero(~COAL[:, j])
        w = np.array([math.factorial(k) * math.factorial(P - k - 1) / math.factorial(P) for k in size[out]])
        phi[:, j] = (V[:, where[code[out] + (1 << j)]] - V[:, out]) @ w
    return phi
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def marginal_values(model, Z, bg):
    """v(S) = mean over the background of model(x_S, X_rest); shape (points, 64)."""
    # >>> SOLUTION
    V = np.zeros((len(Z), len(COAL)))
    for c, keep in enumerate(COAL):
        hybrid = np.where(keep, Z[:, None, :], bg[None])
        V[:, c] = model(hybrid.reshape(-1, P)).reshape(len(Z), len(bg)).mean(1)
    return V
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def hybrids(Z, n, rng):
    """Composite points as marginal SHAP makes them: a random non-trivial subset of features comes from another row."""
    keep = COAL[1:-1][rng.integers(0, 62, n)]
    return np.where(keep, Z[rng.integers(0, len(Z), n)], Z[rng.integers(0, len(Z), n)])

forest = RandomForestClassifier(100, min_samples_leaf=2, random_state=0)
H = hybrids(Ztr, 4000, trng)
forest.fit(np.vstack([Ztr, H]), np.r_[np.ones(4000), np.zeros(4000)])
is_real = lambda Z: forest.predict(Z) == 1
# >>> SOLUTION
e_fool = lambda Z: np.where(is_real(Z), f_biased(Z), psi(Z))
# === STUB
#| e_fool = ...   # TODO: f_biased where the detector says "real", psi elsewhere
# <<< END
# an idealised detector, for the result of the notes: every composite point is recognised
def marginal_values_oracle(Z, bg):
    V = marginal_values(psi, Z, bg)
    full, empty = COAL.all(1), ~COAL.any(1)
    V[:, full], V[:, empty] = f_biased(Z)[:, None], f_biased(bg).mean()
    return V

Zbig = make_table(4000, trng)
top = lambda phi: np.abs(phi).argmax(1)
share = lambda phi, j: float((top(phi) == j).mean())
phi = {"honest": shapley_from_values(marginal_values(f_biased, Zte, Zbg)), "psi": shapley_from_values(marginal_values(psi, Zte, Zbg)),
       "fooled": shapley_from_values(marginal_values(e_fool, Zte, Zbg)), "fooled, ideal detector": shapley_from_values(marginal_values_oracle(Zte, Zbg))}

# %%
def neighbour_values(model, Z, pool, k=30):
    """On-manifold v(S): mean of the model over the k rows of pool nearest to x in the features of S. Only real rows are queried."""
    # >>> SOLUTION
    out = model(pool)
    V = np.zeros((len(Z), len(COAL)))
    for c, keep in enumerate(COAL):
        if not keep.any():
            V[:, c] = out.mean()
        elif keep.all():
            V[:, c] = model(Z)
        else:
            d = ((Z[:, None, keep] - pool[None][:, :, keep]) ** 2).sum(2)
            V[:, c] = out[np.argpartition(d, k, axis=1)[:, :k]].mean(1)
    return V
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

phi["honest, real points"] = shapley_from_values(neighbour_values(f_biased, Zte, Zbig[:2000]))
phi["fooled, real points"] = shapley_from_values(neighbour_values(e_fool, Zte, Zbig[:2000]))

hyb_te = hybrids(Zbig, 4000, trng)
blocks = np.array([all(len({keep[i] for i in b}) == 1 for b in ((0, 1, 2), (3, 4), (5,))) for keep in COAL])
rep = np.repeat(Zbig[:60], 60, 0), np.tile(Zbg, (60, 1))
flagged = np.array([1 - is_real(np.where(keep, *rep)).mean() for keep in COAL])
results["a6"] = dict(names=NAMES, fidelity=float((e_fool(Zbig) == f_biased(Zbig)).mean()), real_kept=float(is_real(Zbig).mean()),
                     hybrid_flagged=float(1 - is_real(hyb_te).mean()), flagged_blocks=float(flagged[blocks].mean()), flagged_rest=float(flagged[~blocks].mean()),
                     n_blocks=int(blocks.sum()), efficiency=float(np.abs(phi["fooled"].sum(1) - (e_fool(Zte) - e_fool(Zbg).mean())).max()))
for k, v in phi.items():
    results["a6"][k] = dict(mean_abs=np.abs(v).mean(0).tolist(), sun_first=share(v, SUN), jitter_first=share(v, JIT),
                            time_first=share(v, SUN) + share(v, 3))
d_share = phi["fooled, ideal detector"] - phi["psi"]
results["a6"]["ideal_spread"] = float(np.abs(d_share - d_share[:, :1]).max())
print(f"fidelity of e to f on real points {results['a6']['fidelity']:.3f}; real points kept {results['a6']['real_kept']:.3f}; composite points flagged {results['a6']['hybrid_flagged']:.3f}")
print(f"flagged, coalitions that respect the independent blocks ({blocks.sum()} of 64): {flagged[blocks].mean():.3f}; the others: {flagged[~blocks].mean():.3f}")
print(f"\n{'mean |phi|':24s}" + " ".join(f"{n[:9]:>9s}" for n in NAMES) + "   sun first  jitter first")
for k, v in phi.items():
    print(f"{k:24s}" + " ".join(f"{a:9.3f}" for a in np.abs(v).mean(0)) + f"   {share(v, SUN):9.2f}  {share(v, JIT):12.2f}")

# %% [markdown]
# **Stop and explain.** The attributions of the fooled model satisfy efficiency exactly. Which queries were answered by $\psi$, and would the user ever meet such inputs? Why are some coalitions immune to the detector? What does the explanation on real points reveal, and what does it give up?

# %% [markdown] solution
# **Answer.** Every coalition that mixes features of two rows and breaks a correlation produces a point no real tile looks like; the detector flags it and $\psi$ answers. The user's tiles are real, so in use the model behaves like $f$: the explanation describes a part of the input space that the model never meets in service. Coalitions that replace an entire independent block (all reflectances, or shade and sun together, or the jitter) give points that *are* draws from the joint distribution. No detector can recognise them one at a time, and there the true model shows through; this is one reason why the sun elevation does not vanish. Asking only real points removes the hiding place: honest and fooled model then get nearly the same attributions, and a feature of the sun group comes first for every point. The price: shade fraction, which $f$ does not read, receives a large attribution, because it predicts the sun elevation. Attribution on the manifold is about the information in a feature, off the manifold about the function's use of it.

# %%
save_results(results)
