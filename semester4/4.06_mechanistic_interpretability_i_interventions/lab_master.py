# %% [markdown]
# # Lab 4.6 — Superposition, and interventions on a transformer you trained
#
# **Practice, 6.5 h.** Part A (reproduction, about 2 h): the toy model of superposition, against the exact results of the notes. Part B (about 4 h): a two-layer attention-only transformer, trained here on repeated sequences, whose mechanism can be checked; then hooks, patching, probing with a control task, ablation, interchange interventions and steering, each effect with an uncertainty. Part C (0.5 h): what to do with a pretrained model on your own machine.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.6` marks it.
#
# **What is synthetic.** Everything. The README names the ARENA exercises with TransformerLens, which use downloaded language-model weights. This lab uses no downloaded weights: it trains its own small model and writes the hooks in plain PyTorch. Part C says which ARENA sections to do next.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnF
from scipy import stats

from uqcourse.labs import save_results

torch.set_num_threads(1)
results = {}
t_start = time.time()

# %% [markdown]
# # Part A. The toy model of superposition
#
# $n$ features, independent, each active with probability $p$ and then uniform on $[0, 1]$. A hidden layer $\mathbf h = W\mathbf x$ with $m < n$ units, and the reconstruction $\hat{\mathbf x} = \mathrm{ReLU}(W^\top W\mathbf x + \mathbf b)$. The loss is $\mathbb E\sum_iI_i(x_i - \hat x_i)^2$.
#
# ## A1. Two features in one dimension: the formula against simulation
#
# The notes derive, for $I_1 = 1$, $I_2 = I$:
#
# - **dedicated**, $W = (1, 0)$ with the best bias: $L_\text{ded} = I\,(p/3 - p^2/4)$;
# - **antipodal**, $W = (\sqrt g, -\sqrt g)$ with $\mathbf b = 0$ and $I = 1$: $L_\text{ant} = \tfrac23p(1-p)(1-g)^2 + 2p^2\big(\tfrac13 - \tfrac g4 + \tfrac{g^2}{12}\big)$;
# - antipodal with $g = 1$, any $I$: $p^2(1 + I)/6$.
#
# Write the loss by simulation and check all three.

# %%
def sample_features(size, n, p, gen):
    """Independent sparse features: zero with probability 1 - p, else uniform on [0, 1]."""
    return (torch.rand(size, n, generator=gen) < p) * torch.rand(size, n, generator=gen)

def toy_loss(W, b, I, x):
    """Importance-weighted reconstruction loss of xhat = ReLU(W^T W x + b), averaged over the rows of x.

    W: (m, n); b: (n,); I: (n,); x: (N, n).
    """
    # >>> SOLUTION
    xhat = torch.relu(x @ W.T @ W + b)
    return (I * (x - xhat) ** 2).sum(-1).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def l_dedicated(p, I):
    return I * (p / 3 - p**2 / 4)

def l_antipodal(p, g=1.0):
    """Exact loss for I = 1."""
    # >>> SOLUTION
    return 2 / 3 * p * (1 - p) * (1 - g) ** 2 + 2 * p**2 * (1 / 3 - g / 4 + g**2 / 12)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

gen = torch.Generator().manual_seed(46)
results["a1"] = []
print("   p     I    g | dedicated: simulated, exact | antipodal: simulated, exact")
for p, I, g in [(0.05, 1.0, 1.0), (0.3, 1.0, 1.0), (0.3, 0.5, 1.0), (0.8, 1.0, 1.0), (0.8, 1.0, 1.25)]:
    x = sample_features(2_000_000, 2, p, gen)
    Iv = torch.tensor([1.0, I])
    ded = toy_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([0.0, p / 2]), Iv, x).item()
    s = g**0.5
    ant = toy_loss(torch.tensor([[s, -s]]), torch.zeros(2), Iv, x).item()
    ex_d, ex_a = l_dedicated(p, I), (l_antipodal(p, g) if I == 1 else p**2 * (1 + I) / 6)
    results["a1"].append(dict(p=p, I=I, g=g, ded=ded, ded_exact=ex_d, ant=ant, ant_exact=ex_a))
    print(f"{p:5.2f} {I:5.2f} {g:5.2f}|   {ded:.5f}  {ex_d:.5f}       |   {ant:.5f}  {ex_a:.5f}")

# %% [markdown]
# ## A2. The phase diagram, learned
#
# Equating the dedicated loss with the antipodal loss at $g = 1$, $\mathbf b = 0$ gives the boundary $p^\ast = 4I/(2 + 5I)$: below it, two features share one dimension. Training is free to improve the antipodal solution (by $g$ and $\mathbf b$), while the dedicated loss already has its best bias. Expect the learned boundary at or above $p^\ast$.
#
# The trainer below fits many toy models at once (a batch axis over settings and restarts). Rows with no active feature carry little information, so it draws rows conditional on at least one active feature and adds the contribution of the empty row, $(1-p)^n\sum_iI_i\,\mathrm{ReLU}(b_i)^2$, exactly. Read it, then write the classification: a model is in superposition if both weights exceed 0.5 in magnitude and have opposite signs.

# %%
def sample_nonempty(size, n, p, gen):
    """Rows of sample_features conditional on at least one active feature. p: (R,) -> (R, size, n)."""
    k = torch.arange(1, n + 1, dtype=torch.float64)
    logc = torch.lgamma(torch.tensor(n + 1.0, dtype=torch.float64)) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
    pd = p.double()[:, None].clamp(max=1 - 1e-9)
    w = torch.exp(logc + k * pd.log() + (n - k) * (1 - pd).log())
    K = 1 + torch.multinomial(w, size, replacement=True, generator=gen)                   # number of active features
    rank = torch.rand(len(p), size, n, generator=gen).argsort(-1).argsort(-1)
    return (rank < K[..., None]) * torch.rand(len(p), size, n, generator=gen)

def batched_loss(W, b, I, p, x):
    """W: (R, m, n); b, I: (R, n); p: (R,); x: (R, N, n) non-empty rows."""
    n = W.shape[-1]
    empty = (1 - p) ** n
    xhat = torch.relu(x @ W.transpose(1, 2) @ W + b[:, None])
    return empty * (I * torch.relu(b) ** 2).sum(-1) + (1 - empty) * (I[:, None] * (x - xhat) ** 2).sum(-1).mean(-1)

def stratified_loss(W, b, I, p, size, gen):
    """The same loss with the number of active features taken as strata, so that rare coincidences are not left to chance."""
    n = W.shape[-1]
    pd, k = p.double()[:, None], torch.arange(1, n + 1, dtype=torch.float64)
    logc = torch.lgamma(torch.tensor(n + 1.0, dtype=torch.float64)) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
    w = (torch.exp(logc) * pd**k * (1 - pd) ** (n - k)).float()                            # P(K = k)
    loss = (1 - p) ** n * (I * torch.relu(b) ** 2).sum(-1)
    for j in range(n):
        rank = torch.rand(len(p), size, n, generator=gen).argsort(-1)
        x = (rank <= j) * torch.rand(len(p), size, n, generator=gen)
        xhat = torch.relu(x @ W.transpose(1, 2) @ W + b[:, None])
        loss = loss + w[:, j] * (I[:, None] * (x - xhat) ** 2).sum(-1).mean(-1)
    return loss

def train_toys(p, I, m, restarts, steps, batch=256, lr=0.02, seed=0):
    """Best of several restarts for each setting. p: (S,), I: (S, n). Returns W (S, m, n), b (S, n), loss (S,)."""
    gen = torch.Generator().manual_seed(seed)
    S, n = I.shape
    P, II = p.repeat_interleave(restarts), I.repeat_interleave(restarts, 0)
    W = (torch.randn(S * restarts, m, n, generator=gen) * 0.5).requires_grad_()
    b = torch.zeros(S * restarts, n, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for i in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * i / steps)) + 1e-4
        loss = (batched_loss(W, b, II, P, sample_nonempty(batch, n, P, gen)) / P).sum()    # dividing by p equalises step sizes
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        final = stratified_loss(W, b, II, P, 8000, gen)
        best = final.view(S, restarts).argmin(1) + torch.arange(S) * restarts
    return W.detach()[best], b.detach()[best], final[best]

def is_superposed(W):
    """W: (S, 1, 2) -> boolean (S,)."""
    # >>> SOLUTION
    w = W[:, 0]
    return (w.abs().min(-1).values > 0.5) & (w[:, 0] * w[:, 1] < 0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ps = np.array([0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
Is = np.array([0.1, 0.2, 0.4, 0.7, 1.0])
grid = [(p, I) for I in Is for p in ps]
W, b, L = train_toys(torch.tensor([g[0] for g in grid], dtype=torch.float32),
                     torch.tensor([[1.0, g[1]] for g in grid], dtype=torch.float32), m=1, restarts=6, steps=900)
sup = is_superposed(W).numpy().reshape(len(Is), len(ps))
best_formula = np.array([min(l_dedicated(p, I), p**2 * (1 + I) / 6) for p, I in grid])
results["a2"] = dict(p=ps.tolist(), I=Is.tolist(), superposed=sup.astype(int).tolist(), boundary={},
                     below_formula_all=bool(np.all(sup[ps[None] < (4 * Is / (2 + 5 * Is))[:, None] - 1e-9])),
                     worst_excess=float(np.max(L.numpy() / best_formula)), loss_ratio_min=float(np.min(L.numpy() / best_formula)))
print("rows: importance I of feature 2; X = learned superposition; boundary p* = 4I/(2 + 5I)")
print("        p =" + "".join(f"{p:6.2f}" for p in ps) + "     p*   last learned p in superposition")
for r, I in enumerate(Is):
    last = ps[sup[r]].max() if sup[r].any() else 0.0
    results["a2"]["boundary"][f"{I}"] = dict(p_star=float(4 * I / (2 + 5 * I)), last=float(last))
    print(f"I = {I:4.1f}   " + "".join(f"{'X' if v else '.':>6s}" for v in sup[r]) + f"   {4 * I / (2 + 5 * I):.3f}   {last:.2f}")
print(f"learned loss / best of the two formulas: between {results['a2']['loss_ratio_min']:.3f} and {results['a2']['worst_excess']:.3f}")

# %% [markdown]
# **Stop and explain.** The weights of an important feature 1 and a less important feature 2 end up opposed, not orthogonal (there is no room) and not parallel. Which term of the loss makes the sign matter, and what would a linear autoencoder do with the same data?

# %% [markdown] solution
# **Answer.** With one active feature $x_1$, the other output receives $\mathrm{ReLU}(w_1w_2x_1)$. A negative product is cut to zero, a positive one is an error. The linear autoencoder has no such asymmetry: its loss is $v\lVert D(\mathbb 1 - W^\top W)\rVert_F^2$, minimised by keeping the most important feature and dropping the other, at every sparsity. Sparsity enters because the cut works only while the other feature is silent; when both are active, the antipodal pair loses the smaller of the two values in both outputs, at a cost proportional to $p^2$, against a cost proportional to $p$ for never representing feature 2. On this grid the learned boundary follows $p^\ast$ for $I \le 0.7$. At $I = 1$ it reaches 0.7 against $p^\ast = 0.571$: training also uses the bias and the norm, which the formula fixes, and over the grid it gets up to about 12 % below the better of the two formulas.

# %% [markdown]
# ## A3. Reproduction: geometry of five features in two dimensions
#
# **Claim reproduced** (Elhage et al., 2022): with dense features the model keeps the two most important features on orthogonal axes; as features get sparser it stores four, as two antipodal pairs, and then all five, as a pentagon. Importances here are $0.9^i$; the sparsities are this lab's choice.
#
# For each model report the number of represented features ($\lVert\mathbf w_i\rVert > 0.5$) and their dimensionality $D_i = \lVert\mathbf w_i\rVert^2/\sum_j(\hat{\mathbf w}_i\cdot\mathbf w_j)^2$. Write $D_i$.

# %%
def dimensionality(W):
    """W: (m, n) -> D (n,), the share of a hidden dimension that each feature has to itself."""
    # >>> SOLUTION
    norm2 = (W**2).sum(0)
    unit = W / norm2.sqrt().clamp(min=1e-9)
    return norm2 / ((unit.T @ W) ** 2).sum(1).clamp(min=1e-12)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

p5 = [1.0, 0.25, 0.01]
imp = torch.tensor(0.9 ** np.arange(5), dtype=torch.float32)
W5, b5, L5 = train_toys(torch.tensor(p5), imp.repeat(len(p5), 1), m=2, restarts=12, steps=2500, seed=1)
results["a3"] = {}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, p, Wi, bi in zip(axes, p5, W5, b5):
    norms = Wi.norm(dim=0)
    kept = norms > 0.5
    D = dimensionality(Wi)
    ang = np.sort(np.degrees(np.arctan2(Wi[1, kept].numpy(), Wi[0, kept].numpy())) % 360)
    gaps = np.sort(np.diff(np.append(ang, ang[0] + 360)))
    results["a3"][f"{p}"] = dict(n_kept=int(kept.sum()), norms=norms.tolist(), D=D[kept].tolist(), gaps=gaps.tolist(), b=bi.tolist())
    print(f"p = {p:5.2f}: {int(kept.sum())} features kept, norms {np.round(norms.numpy(), 2)}, D {np.round(D[kept].numpy(), 2)}, angles between neighbours {np.round(gaps)}, bias {np.round(bi.numpy(), 2)}")
    for i in range(5):
        ax.plot([0, Wi[0, i]], [0, Wi[1, i]], marker="o", lw=2, color="#2a78d6")
        ax.annotate(str(i), (Wi[0, i], Wi[1, i]), textcoords="offset points", xytext=(5, 5))
    ax.set(title=f"active with p = {p}", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal", xlabel="hidden unit 1")
axes[0].set_ylabel("hidden unit 2")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** At most $2m = 4$ features fit in two dimensions without positive overlap (problem P5). Why does the model accept positive overlap for a fifth?

# %% [markdown] solution
# **Answer.** At leading order in $p$ and with $\mathbf b = 0$ and unit norms, four features in antipodal pairs cost the fifth feature outright: 1 in units of $p/3$ for equal importances. The pentagon has $2 \times 5$ positive overlaps of $\cos 72° = 0.309$, costing $10 \times 0.0955 = 0.955$, and $0.80$ after shrinking the norms. The trained model does better than that with a negative bias (about $-0.27$) and longer vectors (norm about 1.16): the bias cuts small interference to zero and the longer vectors make up for it. The choice changes with importances and sparsity: the geometry is the solution of a packing problem, not a property of the features.

# %%
print(f"elapsed after A: {time.time() - t_start:.0f} s")

# %% [markdown]
# # Part B. Interventions on a transformer whose mechanism can be checked
#
# ## B1. Task and training
#
# A sequence is a start token followed by a random block of 5 to 12 distinct tokens, repeated to length 24. From the second block on, the next token is determined: **find the earlier occurrence of the current token and copy what followed it**. The block length varies, so a fixed offset does not work. The known mechanism for this (Olsson et al., 2022) uses two layers:
#
# 1. a **previous-token head** in layer 0 writes, at each position, which token came before;
# 2. an **induction head** in layer 1 looks for the position whose previous token equals the current token, and copies the token found there.
#
# The model has two attention layers with two heads each, no MLP and no layer norm, so the logits are a linear function of the final residual stream. The class below has identity modules (`hook points`) at the places where you will read and write activations. Read it. Five models are trained with different seeds, and one with a single layer as a control.

# %%
V, T, LMIN, LMAX = 24, 24, 5, 12
D, H = 48, 2
BOS = V

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("W_Q", "W_K", "W_V", "W_O"):
            setattr(self, name, nn.Linear(D, D, bias=False))
        self.hook_pattern, self.hook_z = nn.Identity(), nn.Identity()

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = (f(x).view(B, N, H, D // H).transpose(1, 2) for f in (self.W_Q, self.W_K, self.W_V))
        score = q @ k.transpose(-1, -2) / (D // H) ** 0.5
        mask = torch.triu(torch.ones(N, N, dtype=torch.bool), 1)
        pattern = self.hook_pattern(score.masked_fill(mask, -1e9).softmax(-1))      # (batch, head, to, from)
        z = self.hook_z((pattern @ v).transpose(1, 2))                              # (batch, position, head, D // H)
        return self.W_O(z.reshape(B, N, D))                                         # sum of the two heads' outputs

class AttentionOnly(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.embed, self.pos = nn.Embedding(V + 1, D), nn.Embedding(T + 1, D)
        self.layers = nn.ModuleList([Attention() for _ in range(n_layers)])
        self.hook_resid = nn.ModuleList([nn.Identity() for _ in range(n_layers + 1)])   # before layer 0, after 0, after 1
        self.unembed = nn.Linear(D, V, bias=False)
        for w in self.parameters():
            nn.init.normal_(w, std=0.5 / D**0.5)

    def forward(self, tokens):
        x = self.hook_resid[0](self.embed(tokens) + self.pos(torch.arange(tokens.shape[1])))
        for layer, hook in zip(self.layers, self.hook_resid[1:]):
            x = hook(x + layer(x))
        return self.unembed(x)

def repeated_batch(B, gen):
    block = torch.rand(B, V, generator=gen).argsort(1)
    length = torch.randint(LMIN, LMAX + 1, (B, 1), generator=gen)
    tokens = block.gather(1, torch.arange(T)[None] % length)
    return torch.cat([torch.full((B, 1), BOS), tokens], 1), torch.arange(T)[None] >= length      # tokens; which targets are determined

def train_model(seed, n_layers=2, steps=500, lr=4e-3):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = AttentionOnly(n_layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    curve = []
    for i in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1, (i + 1) / 50) * (1 if i < 0.6 * steps else 0.02 + 0.49 * (1 + np.cos(np.pi * (i / steps - 0.6) / 0.4)))
        tokens, known = repeated_batch(64, gen)
        logits = model(tokens[:, :-1])
        ce = nnF.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")
        loss = (ce * known).sum() / known.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(loss.item())
    for w in model.parameters():
        w.requires_grad_(False)
    return model.eval(), curve

def accuracy(model, seed=77, B=1000):
    tokens, known = repeated_batch(B, torch.Generator().manual_seed(seed))
    hit = model(tokens[:, :-1]).argmax(-1) == tokens[:, 1:]
    return (hit & known).sum().item() / known.sum().item()

SEEDS = range(5)
t0 = time.time()
trained = [train_model(s) for s in SEEDS]
models, curves = [m for m, _ in trained], [c for _, c in trained]
one_layer, _ = train_model(0, n_layers=1, steps=400)
results["b1"] = dict(acc=[accuracy(m) for m in models], acc_one_layer=accuracy(one_layer),
                     loss_start=[float(np.mean(c[:10])) for c in curves], loss_end=[float(np.mean(c[-20:])) for c in curves])
print("accuracy on determined tokens, two layers:", np.round(results["b1"]["acc"], 4))
print(f"one layer: {results['b1']['acc_one_layer']:.3f}   (guessing among 24 tokens: {1 / V:.3f})")
print(f"training time {time.time() - t0:.0f} s")
fig, ax = plt.subplots(figsize=(6, 3))
for s, c in zip(SEEDS, curves):
    ax.plot(np.convolve(c, np.ones(10) / 10, "valid"), lw=1.5, label=f"seed {s}")
ax.set(xlabel="training step", ylabel="cross-entropy (nats)", title="Two-layer models"); ax.legend(frameon=False); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** What does the one-layer model do, if it cannot do the task but beats guessing?

# %% [markdown] solution
# **Answer.** One layer can move information about earlier tokens to the current position, but the key of an attention head is then a function of the token and position there, not of what preceded it. The current token cannot find "the token after my earlier occurrence". It can still learn, for instance, that the next token is one that has already appeared, which is a better guess than one in 24. Composition of two heads is needed, and the one-layer control is evidence for the mechanism before any intervention is made.

# %% [markdown]
# ## B2. Hooks
#
# PyTorch calls a function registered with `module.register_forward_hook(fn)` as `fn(module, inputs, output)` after the module runs; if it returns a tensor, that replaces the output. Write the two functions that the rest of the lab is built on. Always remove the hooks, also when an error occurs (`try`/`finally`): a forgotten hook silently changes every later result.
#
# Hook points: `("resid", 0..2)`, `("z", layer)`, `("pattern", layer)`.

# %%
def hook_point(model, name):
    kind, i = name
    return model.hook_resid[i] if kind == "resid" else getattr(model.layers[i], f"hook_{kind}")

ALL_HOOKS = [("resid", 0), ("resid", 1), ("resid", 2), ("z", 0), ("z", 1), ("pattern", 0), ("pattern", 1)]

def run_with_cache(model, tokens):
    """Logits, and a dict hook name -> activation (a copy)."""
    # >>> SOLUTION
    cache, handles = {}, []
    try:
        for name in ALL_HOOKS:
            handles.append(hook_point(model, name).register_forward_hook(
                lambda mod, inp, out, name=name: cache.__setitem__(name, out.detach().clone())))
        logits = model(tokens)
    finally:
        for h in handles:
            h.remove()
    return logits, cache
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def run_with_edits(model, tokens, edits):
    """Logits when each hook point in `edits` (dict name -> function(activation copy) -> activation) is overwritten."""
    # >>> SOLUTION
    handles = []
    try:
        for name, fn in edits.items():
            handles.append(hook_point(model, name).register_forward_hook(lambda mod, inp, out, fn=fn: fn(out.clone())))
        return model(tokens)
    finally:
        for h in handles:
            h.remove()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def patch_z(source, heads, positions):
    """Edit: overwrite the outputs of `heads` at `positions` (list of index vectors, one per row) with those of `source`."""
    def fn(z):
        i = torch.arange(len(z))
        for h in heads:
            for pos in positions:
                z[i, pos, h] = source[i, pos, h]
        return z
    return fn

def patch_resid(source, positions):
    def fn(x):
        i = torch.arange(len(x))
        for pos in positions:
            x[i, pos] = source[i, pos]
        return x
    return fn

tokens, _ = repeated_batch(64, torch.Generator().manual_seed(5))
logits, cache = run_with_cache(models[0], tokens)
same = run_with_edits(models[0], tokens, {("z", 0): lambda z: cache[("z", 0)], ("resid", 1): lambda x: cache[("resid", 1)]})
changed = run_with_edits(models[0], tokens, {("z", 0): lambda z: z * 0})
results["b2"] = dict(self_patch=float((same - logits).abs().max()), zeroed=float((changed - logits).abs().max()),
                     after=float((models[0](tokens) - logits).abs().max()),
                     linear=float((models[0].unembed(cache[("resid", 2)]) - logits).abs().max()))
print({k: round(v, 6) for k, v in results["b2"].items()})

# %% [markdown]
# ## B3. Prompts, the metric, and who does what
#
# A prompt has a block $r_0 \dots r_9$ repeated, read at a position where the current token is $A = r_k$. The right answer is $B = r_{k+1}$. Choose another token $C = r_m$ of the block, followed by $D = r_{m+1}$. The **corrupted** prompt swaps $A$ and $C$ in the *first* block only: now $A$ is followed by $D$, and a model that uses the mechanism above answers $D$. Everything else, including the current token, is unchanged.
#
# Metric: $M = \text{logit}(B) - \text{logit}(D)$, positive for the clean answer and negative for the corrupted one.
#
# The heads of a layer have no fixed order between seeds. They are therefore described by attention scores on a separate set of prompts.

# %%
BLOCK = 10

def make_prompts(n, seed):
    """Clean and corrupted tokens with the positions needed later. k and m index the block; positions include the start token."""
    gen = torch.Generator().manual_seed(seed)
    r = torch.rand(n, V, generator=gen).argsort(1)
    block, spare = r[:, :BLOCK], r[:, BLOCK]
    k = torch.randint(1, BLOCK - 1, (n,), generator=gen)
    m = torch.randint(0, BLOCK - 1, (n,), generator=gen)
    while ((m - k).abs() < 2).any():
        m = torch.where((m - k).abs() < 2, torch.randint(0, BLOCK - 1, (n,), generator=gen), m)
    i = torch.arange(n)
    clean = torch.cat([torch.full((n, 1), BOS), block.repeat(1, 3)], 1)[:, :T]
    corrupt = clean.clone()
    corrupt[i, 1 + k], corrupt[i, 1 + m] = block[i, m], block[i, k]
    return dict(clean=clean, corrupt=corrupt, k=k, m=m, i=i, block=block, spare=spare, q=1 + BLOCK + k,
                pos_B=k + 2, pos_D=m + 2, pos_A=k + 1, pos_C=m + 1, B=block[i, k + 1], D=block[i, m + 1])

def metric(logits, pr):
    """logit(B) - logit(D) at the query position, one value per prompt."""
    # >>> SOLUTION
    at_q = logits[pr["i"], pr["q"]]
    return at_q[pr["i"], pr["B"]] - at_q[pr["i"], pr["D"]]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b3"] = []
print("seed | accuracy clean -> B, corrupted -> D |   M clean   M corrupted | attention to previous token (layer 0) | attention q -> B (layer 1)")
for s, model in enumerate(models):
    pr = make_prompts(1000, 100 + s)
    lc, ca = run_with_cache(model, pr["clean"])
    lk, _ = run_with_cache(model, pr["corrupt"])
    prev = torch.diagonal(ca[("pattern", 0)], -1, 2, 3)[:, :, 1:].mean((0, 2))
    ind = ca[("pattern", 1)][pr["i"], :, pr["q"], pr["pos_B"]].mean(0)
    row = dict(acc_clean=(lc[pr["i"], pr["q"]].argmax(-1) == pr["B"]).float().mean().item(),
               acc_corrupt=(lk[pr["i"], pr["q"]].argmax(-1) == pr["D"]).float().mean().item(),
               M_clean=metric(lc, pr).mean().item(), M_corrupt=metric(lk, pr).mean().item(), prev=prev.tolist(), ind=ind.tolist())
    results["b3"].append(row)
    print(f"  {s}  |       {row['acc_clean']:.3f}         {row['acc_corrupt']:.3f}        |  {row['M_clean']:7.2f}   {row['M_corrupt']:7.2f}   |"
          f"        {np.round(row['prev'], 2)}          |   {np.round(row['ind'], 2)}")

# %% [markdown]
# **Stop and explain.** The attention patterns show what the heads look at. Why is that not yet evidence of what the model computes with?

# %% [markdown] solution
# **Answer.** An attention weight says how much of a position's value vector is moved. It does not say what the value vector contains, whether the result is read downstream, or whether another path carries the same information. Here the layer-0 weights on the previous token average about 0.3 (the heads spread over several earlier tokens), which would suggest a weak mechanism; the interventions of B4 show that layer 0 at two positions carries nearly the whole effect.

# %% [markdown]
# ## B4. Activation patching
#
# Run the clean prompt, but overwrite one component with its value from the corrupted prompt (**noising**), or the reverse (**denoising**). For prompt $i$, with total effect $\mathrm{TE}_i = M(\text{clean}_i) - M(\text{corrupted}_i)$:
#
# $$\tau_i^\text{noise} = M(\text{clean}_i) - M(\text{clean}_i; c \leftarrow \text{corrupted}_i), \qquad \tau_i^\text{den} = M(\text{corrupted}_i; c \leftarrow \text{clean}_i) - M(\text{corrupted}_i) .$$
#
# Report the normalised effect $R = \overline{\tau}/\overline{\mathrm{TE}}$, a ratio of means, with a bootstrap over prompts. Write the two functions.

# %%
def patch_effects(model, pr, name, make_edit):
    """Per-prompt noising and denoising effects and total effects.

    make_edit(source_activation) returns the edit function for hook point `name`.
    """
    # >>> SOLUTION
    lc, ca = run_with_cache(model, pr["clean"])
    lk, ck = run_with_cache(model, pr["corrupt"])
    Mc, Mk = metric(lc, pr), metric(lk, pr)
    noise = Mc - metric(run_with_edits(model, pr["clean"], {name: make_edit(ck[name])}), pr)
    den = metric(run_with_edits(model, pr["corrupt"], {name: make_edit(ca[name])}), pr) - Mk
    return noise.numpy(), den.numpy(), (Mc - Mk).numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def bootstrap_ratio(tau, te, reps=1000, seed=0):
    """Ratio of means with its bootstrap standard error and 95 % percentile interval (resample prompts)."""
    # >>> SOLUTION
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tau), (reps, len(tau)))
    boot = tau[idx].mean(1) / te[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(est=float(tau.mean() / te.mean()), se=float(boot.std(ddof=1)), lo=float(lo), hi=float(hi))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

components = {
    "layer 0, both heads, at B and D": (("z", 0), lambda pr: lambda src: patch_z(src, [0, 1], [pr["pos_B"], pr["pos_D"]])),
    "layer 0, head 0, at B and D": (("z", 0), lambda pr: lambda src: patch_z(src, [0], [pr["pos_B"], pr["pos_D"]])),
    "layer 0, head 1, at B and D": (("z", 0), lambda pr: lambda src: patch_z(src, [1], [pr["pos_B"], pr["pos_D"]])),
    "layer 0, both heads, at A and C": (("z", 0), lambda pr: lambda src: patch_z(src, [0, 1], [pr["pos_A"], pr["pos_C"]])),
    "layer 0, both heads, at the query": (("z", 0), lambda pr: lambda src: patch_z(src, [0, 1], [pr["q"]])),
    "layer 1, both heads, at the query": (("z", 1), lambda pr: lambda src: patch_z(src, [0, 1], [pr["q"]])),
    "layer 1, head 0, at the query": (("z", 1), lambda pr: lambda src: patch_z(src, [0], [pr["q"]])),
    "layer 1, head 1, at the query": (("z", 1), lambda pr: lambda src: patch_z(src, [1], [pr["q"]])),
}
N_PROMPTS = 400
per_prompt = {c: [] for c in components}
results["b4"] = {c: dict(noise=[], den=[]) for c in components}
for s, model in enumerate(models):
    pr = make_prompts(N_PROMPTS, 200 + s)                      # different prompts for each seed: a nested design
    for c, (name, edit) in components.items():
        noise, den, te = patch_effects(model, pr, name, edit(pr))
        per_prompt[c].append((noise, den, te))
        results["b4"][c]["noise"].append(bootstrap_ratio(noise, te))
        results["b4"][c]["den"].append(bootstrap_ratio(den, te))
print("normalised effect R, mean over 5 seeds (range over seeds); bootstrap standard error within a seed")
for c, r in results["b4"].items():
    for kind in ("noise", "den"):
        e = np.array([v["est"] for v in r[kind]])
        r[f"{kind}_mean"], r[f"{kind}_sd"] = float(e.mean()), float(e.std(ddof=1))
    n_, d_ = ([v["est"] for v in r[k]] for k in ("noise", "den"))
    print(f"{c:36s} noising {r['noise_mean']:6.3f} ({min(n_):6.3f} to {max(n_):6.3f})   denoising {r['den_mean']:6.3f} ({min(d_):6.3f} to {max(d_):6.3f})"
          f"   se {np.mean([v['se'] for v in r['noise']]):.3f}")

# %% [markdown]
# **The interaction.** For the two heads of layer 0, noising one head and denoising it give different numbers whenever the heads interact. The notes show: total effect = denoising(head 0) + noising(head 1) exactly, when the two heads at B and D carry everything. Check the identity with the joint effect of layer 0 in place of the total, and compute the interaction.

# %%
results["b4x"] = []
both, h0, h1 = ("layer 0, both heads, at B and D", "layer 0, head 0, at B and D", "layer 0, head 1, at B and D")
for s in SEEDS:
    (nb, db, te), (n0, d0, _), (n1, d1, _) = per_prompt[both][s], per_prompt[h0][s], per_prompt[h1][s]
    row = dict(n0=float(n0.mean() / te.mean()), n1=float(n1.mean() / te.mean()), d0=float(d0.mean() / te.mean()), d1=float(d1.mean() / te.mean()),
               joint=float(nb.mean() / te.mean()), nb=int(len(te)))
    row["interaction"] = row["joint"] - row["n0"] - row["n1"]
    results["b4x"].append(row)
    print(f"seed {s}: noising {row['n0']:.3f} + {row['n1']:.3f} = {row['n0'] + row['n1']:.3f}   joint {row['joint']:.3f}   interaction {row['interaction']:+.3f}   "
          f"denoising(0) + noising(1) = {row['d0'] + row['n1']:.3f}")

# %% [markdown]
# **Where the uncertainty is.** For the effect of layer 0, head 0: (a) compare the standard error of the paired estimate $\overline{\tau}$ with that of a difference of two independent groups of prompts; (b) split the variance of the mean over seeds into a between-seed and a within-seed part, and give a 95 % interval for the population of training runs.

# %%
def nested_interval(est_by_seed, se_by_seed):
    """Mean over seeds, its 95 % t-interval, and the between-seed sd with the within-seed variance removed (not below 0)."""
    # >>> SOLUTION
    e, w = np.asarray(est_by_seed), np.asarray(se_by_seed)
    K, sd = len(e), np.std(e, ddof=1)
    half = stats.t.ppf(0.975, K - 1) * sd / np.sqrt(K)
    return dict(mean=float(e.mean()), lo=float(e.mean() - half), hi=float(e.mean() + half), sd_seeds=float(sd),
                sd_between=float(np.sqrt(max(sd**2 - np.mean(w**2), 0))), se_within=float(np.sqrt(np.mean(w**2))))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b4u"] = dict(paired=[], unpaired=[])
for s, model in enumerate(models):
    pr = make_prompts(N_PROMPTS, 200 + s)
    Mc = metric(model(pr["clean"]), pr).numpy()
    tau = per_prompt[h0][s][0]
    Mp = Mc - tau
    results["b4u"]["paired"].append(float(tau.std(ddof=1) / np.sqrt(N_PROMPTS)))
    results["b4u"]["unpaired"].append(float(np.sqrt((Mc.var(ddof=1) + Mp.var(ddof=1)) / N_PROMPTS)))
print("standard error of the mean effect (logits), paired:  ", np.round(results["b4u"]["paired"], 3))
print("                                            unpaired:", np.round(results["b4u"]["unpaired"], 3))
for c in (h0, both, "layer 0, both heads, at the query"):
    r = nested_interval([v["est"] for v in results["b4"][c]["noise"]], [v["se"] for v in results["b4"][c]["noise"]])
    results["b4u"][c] = r
    print(f"{c:36s} {r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] over training runs; between seeds sd {r['sd_between']:.3f}, within one seed {r['se_within']:.4f}")

# %% [markdown]
# **Stop and explain.** (1) What does "layer 0 at B and D has an effect near 1, layer 0 at the query near 0" establish? (2) Which interval would you put in a paper for the effect of "head 0", and for the effect of the layer?

# %% [markdown] solution
# **Answer.** (1) Under this corruption, the difference between the two answers passes through the layer-0 outputs at the two positions that follow the swapped tokens. That is the previous-token step of the mechanism, at the place where the mechanism predicts it. The zero at the query is *guaranteed* to be small here for a trivial reason as well: the two prompts are identical from the second block on, so layer 0 writes nearly the same at the query in both. Patching tests only differences that the corruption creates. B5 uses a corruption that does change the query position.
#
# (2) "Head 0" is an arbitrary label: its share differs between training runs by far more than the bootstrap error within one run, so a bootstrap over prompts answers a question about one trained model. For a statement about models trained this way, the seed is the unit of replication, and five seeds give an interval with four degrees of freedom. The layer's effect is stable across runs and can be stated for the population.

# %%
print(f"elapsed after B1-B4: {time.time() - t_start:.0f} s")

# %% [markdown]
# ## B5. Probing: present, or used?
#
# Look at the residual stream after layer 0 at two sites: the **value site**, a position in the first block, and the **query site**, a position in the second block. Four variables could be encoded there:
#
# | site | variable | role in the hypothesis |
# |---|---|---|
# | value | previous token | the key that layer 1 searches |
# | query | current token | what layer 1 searches for |
# | query | position in the sequence | none |
# | query | previous token | none |
#
# Train a linear probe (ridge regression onto one-hot labels) for each. Beside it, a **control task** (Hewitt & Liang, 2019): every *pair* (variable, other token) gets a random label out of 24, fixed once; the other token is the current one, or the previous one if the variable is the current token. The control can be solved only by memorising pairs. **Selectivity** is the accuracy on the task minus the accuracy on the control. Add two more baselines: the same probe on an untrained model, and a second, too easy control that gives a random label to each *current* token. For one case, repeat with a wide MLP probe.

# %%
def probe_data(model, site, n, seed):
    """Residual stream after layer 0 at random positions of a site; previous token, current token, position index within the site."""
    pr = make_prompts(n, seed)
    _, cache = run_with_cache(model, pr["clean"])
    lo, hi = (2, BLOCK) if site == "value" else (BLOCK + 2, 2 * BLOCK)
    pos = torch.randint(lo, hi + 1, (n,), generator=torch.Generator().manual_seed(seed + 1))
    i = torch.arange(n)
    return cache[("resid", 1)][i, pos], pr["clean"][i, pos - 1], pr["clean"][i, pos], pos - lo

def linear_probe_accuracy(Xtr, ytr, Xte, yte, lam=1e-3):
    """Ridge regression onto one-hot labels, with intercept; accuracy of the arg max on the test set."""
    # >>> SOLUTION
    A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], 1).double()
    Y = nnF.one_hot(ytr, V).double()
    coef = torch.linalg.solve(A.T @ A + lam * len(A) * torch.eye(A.shape[1], dtype=torch.float64), A.T @ Y)
    pred = (torch.cat([Xte, torch.ones(len(Xte), 1)], 1).double() @ coef).argmax(1)
    return (pred == yte).double().mean().item()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mlp_probe_accuracy(Xtr, ytr, Xte, yte, width=1024, steps=600, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    net = nn.Sequential(nn.Linear(D, width), nn.ReLU(), nn.Linear(width, V))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(Xtr), (256,))
        loss = nnF.cross_entropy(net((Xtr[idx] - mu) / sd), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net((Xte - mu) / sd).argmax(1) == yte).float().mean().item()

gen = torch.Generator().manual_seed(9)
PAIR_LABEL, TOKEN_LABEL = torch.randint(0, V, (V, V), generator=gen), torch.randint(0, V, (V,), generator=gen)
VARIABLES = {"value | previous token": ("value", lambda prev, cur, pos: prev, lambda prev, cur, pos: PAIR_LABEL[prev, cur]),
             "query | current token": ("query", lambda prev, cur, pos: cur, lambda prev, cur, pos: PAIR_LABEL[cur, prev]),
             "query | position": ("query", lambda prev, cur, pos: pos, lambda prev, cur, pos: PAIR_LABEL[pos, cur]),
             "query | previous token": ("query", lambda prev, cur, pos: prev, lambda prev, cur, pos: PAIR_LABEL[prev, cur])}
torch.manual_seed(123)
untrained = AttentionOnly(2).eval()
for w in untrained.parameters():
    w.requires_grad_(False)

sets = {(s, site): (probe_data(m, site, 8000, 300 + s), probe_data(m, site, 3000, 400 + s))
        for s, m in enumerate(models + [untrained]) for site in ("value", "query")}
results["b5"] = {}
print(f"{'':24s}   task: mean (range over seeds)   control on pairs   selectivity | untrained model: task, control")
for var, (site, task, control) in VARIABLES.items():
    acc = {"task": [], "control": []}
    for s in range(len(models) + 1):
        (Xa, *la), (Xb, *lb) = sets[s, site]
        for name, f in (("task", task), ("control", control)):
            acc[name].append(linear_probe_accuracy(Xa, f(*la), Xb, f(*lb)))
    t_, c_ = np.array(acc["task"][:5]), np.array(acc["control"][:5])
    results["b5"][var] = dict(task=t_.tolist(), control=c_.tolist(), selectivity=float((t_ - c_).mean()), untrained_task=acc["task"][5], untrained_control=acc["control"][5])
    print(f"{var:24s}   {t_.mean():.3f} ({t_.min():.3f} to {t_.max():.3f})         {c_.mean():.3f}              {(t_ - c_).mean():.3f}     |   {acc['task'][5]:.3f}   {acc['control'][5]:.3f}")
(Xa, pa, ca_, _), (Xb, pb, cb, _) = sets[0, "value"]
results["b5x"] = dict(token_control=linear_probe_accuracy(Xa, TOKEN_LABEL[ca_], Xb, TOKEN_LABEL[cb]),
                      mlp_task=mlp_probe_accuracy(Xa, pa, Xb, pb), mlp_control=mlp_probe_accuracy(Xa, PAIR_LABEL[pa, ca_], Xb, PAIR_LABEL[pb, cb]))
print("value site, seed 0:", {k: round(v, 3) for k, v in results["b5x"].items()})

# %% [markdown]
# **Now intervene on the same four variables.** For each, make a source run in which only that variable differs, take the residual stream after layer 0 *at that site*, and write it into the clean run:
#
# - previous token at the value site: replace the first occurrence of $A$ by a token that is not in the sequence; the site is the position of $B$;
# - current token at the query: replace it by $C$;
# - position at the query: replace the positional embedding by that of another position of the second block;
# - previous token at the query: replace the token before the query by one that is not in the sequence.
#
# Predict the four effects before you run it.

# %%
def other_position(q):
    """Another position of the second block, one per prompt."""
    return (q - (BLOCK + 2) + 1 + torch.arange(len(q)) % (BLOCK - 2)) % (BLOCK - 1) + BLOCK + 2

def variable_source(model, pr, var):
    """Residual stream after layer 0 of the source run, and the position to patch."""
    i, q, tokens = pr["i"], pr["q"], pr["clean"].clone()
    if var == "query | position":
        x = model.embed(tokens) + model.pos(torch.arange(T))
        x[i, q] += model.pos(other_position(q)) - model.pos(q)
        return x + model.layers[0](x), q
    # >>> SOLUTION
    if var == "value | previous token":
        tokens[i, pr["pos_A"]], site = pr["spare"], pr["pos_B"]
    elif var == "query | current token":
        tokens[i, q], site = pr["block"][i, pr["m"]], q
    else:
        tokens[i, q - 1], site = pr["spare"], q
    return run_with_cache(model, tokens)[1][("resid", 1)], site
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b5c"] = {}
for var in VARIABLES:
    boots, accs = [], []
    for s, model in enumerate(models):
        pr = make_prompts(N_PROMPTS, 500 + s)
        src, site = variable_source(model, pr, var)
        Mc, Mk = metric(model(pr["clean"]), pr), metric(model(pr["corrupt"]), pr)
        patched = run_with_edits(model, pr["clean"], {("resid", 1): patch_resid(src, [site])})
        boots.append(bootstrap_ratio((Mc - metric(patched, pr)).numpy(), (Mc - Mk).numpy()))
        accs.append((patched[pr["i"], pr["q"]].argmax(-1) == pr["B"]).float().mean().item())
    r = nested_interval([v["est"] for v in boots], [v["se"] for v in boots])
    results["b5c"][var] = dict(**r, by_seed=[v["est"] for v in boots], acc=accs)
    print(f"{var:24s} probe accuracy {np.mean(results['b5'][var]['task']):.3f}   effect {r['mean']:6.3f} [{r['lo']:.3f}, {r['hi']:.3f}] of the total effect;"
          f"   accuracy after the intervention {np.mean(accs):.3f}")

# %% [markdown]
# **Stop and explain.** (1) Two variables at the query site can be read perfectly. What do the interventions add? (2) What does the selectivity of the linear probe rule out, and what does it leave open? (3) Why is the control on single tokens useless?

# %% [markdown] solution
# **Answer.** (1) At the query site the current token and the position are both readable with accuracy 1.000. Changing the current token moves the metric by the whole total effect (0.99 of it); changing the position moves it by about 0.015, and the answer survives in about 98 % of the prompts. Equal probe accuracy, effects that differ by a factor of more than fifty. The position is there because the input layer adds it, and because nothing removes it. A probe sees the joint distribution of activation and label; whether anything downstream reads the activation is not in that distribution. The third query variable, the previous token, is hardly readable and not used: after the first block the layer-0 heads no longer mark the preceding token clearly, and the mechanism does not need them to. At the value site the effect is 0.5, not 1, by the definition of the metric: removing the key of $B$ takes the evidence for $B$ away but gives none to $D$. The accuracy, 0.075, shows that the answer is lost.
#
# (2) Selectivity rules out that the probe succeeded by memorising pairs: the same probe on arbitrary pair labels reaches 0.15 to 0.33. So the variable itself is laid out linearly. It leaves open whether the model uses it: the position has a selectivity of 0.67 and almost no effect. The wide MLP memorises the pairs (control 0.996), so its perfect score on the task says nothing about the layout. The untrained model is a separate baseline: current token and position are readable there too, since they come with the input; the previous token at the value site is something training put there.
#
# (3) With 24 types in a 48-dimensional space that encodes the current token, every labelling of the types can be fitted by a linear map. The control accuracy is at the ceiling for any representation that keeps the tokens linearly independent, and the selectivity is then zero or negative whatever the representation does.

# %%
print(f"elapsed after B5: {time.time() - t_start:.0f} s")

# %% [markdown]
# ## B6. Ablation: three ways to remove a head
#
# Replace a head's output at all positions by (a) zero, (b) its mean over prompts at each position, (c) its value on an unrelated prompt (**resampling**). Measure accuracy on the clean prompts. Do it for single heads and for both heads of a layer.

# %%
def ablation_edit(z_ref, heads, how, perm):
    """Edit for hook point ('z', layer). z_ref: reference activations of this head layer on other prompts; perm: row indices for resampling."""
    # >>> SOLUTION
    def fn(z):
        for h in heads:
            if how == "zero":
                z[:, :, h] = 0
            elif how == "mean":
                z[:, :, h] = z_ref[:, :, h].mean(0)
            else:
                z[:, :, h] = z_ref[perm][:, :, h]
        return z
    return fn
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b6"] = {}
print("accuracy, mean over 5 seeds (lowest to highest seed)")
for layer in (0, 1):
    for heads in ([0], [1], [0, 1]):
        for how in ("zero", "mean", "resample"):
            accs, Ms = [], []
            for s, model in enumerate(models):
                pr, ref = make_prompts(N_PROMPTS, 600 + s), make_prompts(N_PROMPTS, 700 + s)
                _, cr = run_with_cache(model, ref["clean"])
                perm = torch.randperm(N_PROMPTS, generator=torch.Generator().manual_seed(s))
                lo_ = run_with_edits(model, pr["clean"], {("z", layer): ablation_edit(cr[("z", layer)], heads, how, perm)})
                accs.append((lo_[pr["i"], pr["q"]].argmax(-1) == pr["B"]).float().mean().item())
                Ms.append(metric(lo_, pr).mean().item())
            results["b6"][f"{layer}{heads}{how}"] = dict(acc=accs, M=Ms)
        line = "   ".join(f"{how} {np.mean(results['b6'][f'{layer}{heads}{how}']['acc']):.3f} ({min(results['b6'][f'{layer}{heads}{how}']['acc']):.3f} to {max(results['b6'][f'{layer}{heads}{how}']['acc']):.3f})"
                          for how in ("zero", "mean", "resample"))
        print(f"layer {layer}, heads {str(heads):7s} {line}")

# %% [markdown]
# **Stop and explain.** Does the accuracy after ablating one head measure the importance of that head? Which of the three replacements would you report, and why?

# %% [markdown] solution
# **Answer.** It measures what the model does without that head *given that the other is there*. In layer 1 each head carries about half of the effect on the logit difference (B4), yet setting either one to zero leaves the accuracy above 0.98 in every seed: the other still puts $B$ first, and the arg max does not register the lost margin. Setting both to zero leaves 0.04. Single ablations with a saturating metric can therefore call every member of a redundant group unimportant.
#
# The three replacements ask different questions. Zero removes the head's contribution including its average, and the network need never have met that state. The mean keeps the average but is a blurred state that no prompt produces. A resampled value is a state the head does produce, for an unrelated prompt, and it votes for a wrong token: for single heads it does more damage than zero. None is "removal" without qualification, the same point as the choice of a baseline in Weeks 4.1 and 4.3. Report which was used; for a claim about information, resampling is closest to the intervention that the next section defines.

# %%
print(f"elapsed after B6: {time.time() - t_start:.0f} s")

# %% [markdown]
# ## B7. Causal abstraction: testing the whole hypothesis
#
# **First a case by hand.** A linear network: inputs $a, b, c \in \{0, 1\}$; hidden $h_1 = a + b + c$, $h_2 = a + b - c$; output $y = 1.5\,h_1 + 0.5\,h_2$. High-level model: $S = a + b$, $y = 2S + c$. Compute by enumeration over all 64 (base, source) pairs the **interchange-intervention accuracy** (IIA) of two alignments of $S$: with the neuron $h_1$, and with the direction $(h_1 + h_2)/2$ (coordinates $u = (h_1 + h_2)/2$, $v = (h_1 - h_2)/2$).

# %%
from itertools import product

def iia_linear(alignment):
    """Share of (base, source) pairs for which the patched network returns what the high-level model returns with S taken from the source."""
    # >>> SOLUTION
    hits = 0
    for (a, b_, c), (a2, b2, c2) in product(product((0, 1), repeat=3), repeat=2):
        h, hs = np.array([a + b_ + c, a + b_ - c], float), np.array([a2 + b2 + c2, a2 + b2 - c2], float)
        if alignment == "neuron":
            h[0] = hs[0]
        else:
            u, v = (hs[0] + hs[1]) / 2, (h[0] - h[1]) / 2
            h = np.array([u + v, u - v])
        hits += abs(1.5 * h[0] + 0.5 * h[1] - (2 * (a2 + b2) + c)) < 1e-9
    return hits / 64
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b7_linear"] = {al: float(iia_linear(al)) for al in ("neuron", "direction")}
print(results["b7_linear"])

# %% [markdown]
# **Now the transformer.** High-level model: for each position $j$ of the first block a variable $K_j$ = the token before position $j$; output = the token at the position with $K_j$ = current token. Base: a clean prompt. Source: the same prompt with two tokens of the first block swapped, at block positions $i_1, i_2$. Interchange the variables $K$ of the two positions that follow the swapped tokens. The high-level model predicts: answer $D$ if $A$ was one of the swapped tokens, and still $B$ if not. Half the pairs are of each kind, so an alignment that does nothing scores about 0.5.
#
# Candidate alignments of the $K_j$: layer-0 output at position $j$ (both heads; either head); the same outputs one position too early, at $j - 1$ (a wrong place).

# %%
def iia_pairs(n, seed):
    """Base and source prompts; the answer that the high-level model gives after the interchange."""
    pr = make_prompts(n, seed)
    gen = torch.Generator().manual_seed(seed + 7)
    i1, i2 = pr["k"].clone(), pr["m"].clone()
    other = torch.rand(n, generator=gen) < 0.5                                 # these rows swap two tokens that are not A
    for row in torch.where(other)[0].tolist():
        k = pr["k"][row].item()
        options = [(x, y) for x in range(BLOCK - 1) for y in range(x + 2, BLOCK - 1) if k not in (x, y)]
        i1[row], i2[row] = options[torch.randint(0, len(options), (1,), generator=gen).item()]
    source = pr["clean"].clone()
    source[pr["i"], 1 + i1], source[pr["i"], 1 + i2] = pr["block"][pr["i"], i2], pr["block"][pr["i"], i1]
    answer = torch.where(other, pr["B"], pr["D"])
    return pr, source, answer, [i1 + 2, i2 + 2], other

def iia(model, pr, source, answer, edit_of, name):
    """Per-pair agreement (0 or 1) between the patched model and the high-level model. edit_of(source activation) -> edit."""
    # >>> SOLUTION
    _, cs = run_with_cache(model, source)
    logits = run_with_edits(model, pr["clean"], {name: edit_of(cs[name])})
    return (logits[pr["i"], pr["q"]].argmax(-1) == answer).double().numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b7"] = {}
for label in ("layer 0, both heads, at j", "layer 0, head 0, at j", "layer 0, head 1, at j", "layer 0, both heads, at j - 1", "no intervention"):
    per_seed, changed_only = [], []
    for s, model in enumerate(models):
        pr, source, answer, pos, other = iia_pairs(N_PROMPTS, 800 + s)
        heads = {"layer 0, head 0, at j": [0], "layer 0, head 1, at j": [1]}.get(label, [0, 1])
        if label == "no intervention":
            agree = iia(model, pr, source, answer, lambda src: (lambda x: x), ("z", 0))
        elif label == "layer 0, both heads, at j - 1":
            agree = iia(model, pr, source, answer, lambda src: patch_z(src, heads, [x - 1 for x in pos]), ("z", 0))
        else:
            agree = iia(model, pr, source, answer, lambda src: patch_z(src, heads, pos), ("z", 0))
        per_seed.append(float(agree.mean())); changed_only.append(float(agree[~other.numpy()].mean()))
    r = nested_interval(per_seed, [np.sqrt(a * (1 - a) / N_PROMPTS) for a in per_seed])
    results["b7"][label] = dict(**r, by_seed=per_seed, changed=changed_only)
    print(f"{label:30s} IIA {r['mean']:.3f} (seeds {min(per_seed):.3f} to {max(per_seed):.3f}); on pairs whose answer should change {np.mean(changed_only):.3f}")

# %% [markdown]
# **Stop and explain.** (1) What does an IIA near 1 for both heads say that the patching of B4 did not? (2) Why report the score on the pairs whose answer should change? (3) Name one thing an IIA near 1 does not establish.

# %% [markdown] solution
# **Answer.** (1) B4 measured how far one number moves. The IIA compares the *output* of the patched network with the output that the hypothesis predicts for the same intervention, including the cases in which it predicts no change. It tests a model of the mechanism, not the importance of a component. (2) Doing nothing already agrees on the pairs that should not change. An overall score of 0.5 is the floor of this design, and a reader who is not told will take it for half a success. (3) It does not establish that the hypothesis holds off this distribution (longer blocks, repeated tokens), that the alignment is the only one, or that the layer output at $j$ contains nothing else that matters. And it was tested for a fixed, simple alignment; if the alignment map itself is trained and very flexible, high scores become uninformative.

# %%
print(f"elapsed after B7: {time.time() - t_start:.0f} s")

# %% [markdown]
# ## B8. Steering
#
# Estimate for every token $t$ the mean residual stream after layer 0 at the query position when the current token is $t$, $\boldsymbol\mu_t$, from separate prompts. Add $\alpha(\boldsymbol\mu_C - \boldsymbol\mu_A)$ at the query. If the direction stands for "the current token", the model at $\alpha = 1$ should answer as if the current token were $C$: $D$. Compare with (a) a random direction of the same length, and (b) the analogous vector for the *position*, which the probe of B5 reads perfectly at the same site.

# %%
def steer(vec, alpha, pr):
    """Edit for ('resid', 1): add alpha * vec (one row per prompt) at the query position."""
    # >>> SOLUTION
    def fn(x):
        x[pr["i"], pr["q"]] += alpha * vec
        return x
    return fn
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def group_means(X, labels):
    return torch.stack([X[labels == t].mean(0) for t in range(int(labels.max()) + 1)])

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
steer_out = {kind: np.zeros((len(models), len(ALPHAS), 3)) for kind in ("current token", "position", "random")}
for s, model in enumerate(models):
    X, _, cur, where = probe_data(model, "query", 8000, 900 + s)
    mu, nu = group_means(X, cur), group_means(X, where)
    pr = make_prompts(N_PROMPTS, 1000 + s)
    C, A = pr["block"][pr["i"], pr["m"]], pr["block"][pr["i"], pr["k"]]
    vecs = {"current token": mu[C] - mu[A], "position": nu[other_position(pr["q"]) - (BLOCK + 2)] - nu[pr["q"] - (BLOCK + 2)]}
    noise = torch.randn(N_PROMPTS, D, generator=torch.Generator().manual_seed(s))
    vecs["random"] = noise / noise.norm(dim=1, keepdim=True) * vecs["current token"].norm(dim=1, keepdim=True)
    for kind, v in vecs.items():
        for j, al in enumerate(ALPHAS):
            prob = run_with_edits(model, pr["clean"], {("resid", 1): steer(v, al, pr)})[pr["i"], pr["q"]].softmax(-1)
            pB, pD = prob[pr["i"], pr["B"]].mean().item(), prob[pr["i"], pr["D"]].mean().item()
            steer_out[kind][s, j] = pB, pD, 1 - pB - pD
results["b8"] = dict(alphas=ALPHAS, **{k: v.tolist() for k, v in steer_out.items()})
print("mean over 5 seeds: probability of B, of D, of anything else")
print("alpha  " + "".join(f"{k:>26s}" for k in steer_out))
for j, al in enumerate(ALPHAS):
    print(f"{al:5.2f}  " + "".join("      " + "  ".join(f"{x:5.3f}" for x in steer_out[k][:, j].mean(0)) + " " for k in steer_out))
fig, ax = plt.subplots(figsize=(6, 3.2))
for c_, (idx, lab) in zip(("#2a78d6", "#eb6834", "#1baf7a"), enumerate(("B (clean answer)", "D (answer for token C)", "anything else"))):
    y = steer_out["current token"][:, :, idx]
    ax.plot(ALPHAS, y.mean(0), color=c_, lw=2, label=lab)
    ax.fill_between(ALPHAS, y.min(0), y.max(0), color=c_, alpha=0.15, lw=0)
ax.set(xlabel="steering strength $\\alpha$", ylabel="probability", title="Steering the current token (band: range over seeds)")
ax.legend(frameon=False); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** What has been shown when steering at $\alpha = 1$ works, and what does a success at $\alpha = 8$ show?

# %% [markdown] solution
# **Answer.** At $\alpha = 1$ the vector replaces the mean state for "$A$ is the current token" by the mean state for "$C$ is", an intervention close to states that the network produces, and the output follows the high-level prediction. That is causal evidence that layer 1 reads the current token along this direction. The random direction is the control for "any large push changes the output". At $\alpha = 8$ the activation is far outside anything the network has met. Behaviour there says what the later layers do with extreme input; it can look like confirmation or like breakdown, and in neither case does it describe the ordinary computation. The position vector is the intervention partner of the probe in B5: a direction that can be read perfectly and, at $\alpha = 1$, hardly steers.

# %%
results["runtime_s"] = round(time.time() - t_start, 1)
print(f"total {results['runtime_s']} s")

# %% [markdown]
# # Part C. With a pretrained model, on your own machine
#
# The ARENA curriculum (GitHub, `callummcdougall/ARENA_3.0`, chapter 1, Transformer Interpretability) does the same steps on language models with downloaded weights. For this week, in this order:
#
# 1. **Intro to Mech Interp** (section 1.2): hooks and caches, induction heads, ablation. You have written all of it above for your own model.
# 2. **Linear Probes** (1.3.1) and **Function Vectors and Model Steering** (1.3.2).
# 3. **Indirect Object Identification** (1.4.1): activation and path patching on GPT-2 small. Add what this lab insists on: a bootstrap over prompts, and both noising and denoising.
# 4. **Toy Models of Superposition and SAEs** (1.5.4): the superposition half only; dictionaries are Week 4.7.
#
# A version note, checked in the package files of TransformerLens 4.5.0 but not run: the class `HookedTransformer` of older tutorials was removed in version 4.0; `TransformerBridge.boot_transformers(name)` takes its place, and `run_with_cache` and `run_with_hooks` keep their names. Use the versions in ARENA's own `requirements.txt`.
#
# For your notes: which claim about a model of your own (the segmentation or retrieval networks of Semester 3) would you test with a probe, and which intervention would have to accompany it?

# %% [markdown] solution
# **Pointers.** A natural candidate is "the network corrects for illumination": a probe may read the sun angle or the shade fraction from a hidden layer. That shows presence, and presence is cheap, since illumination dominates the radiances. The partner is an interchange: take the layer's activation for a patch in shade and write it into the run on the same patch in sun (simulated pairs make this possible, since the simulator of this course can change one input at a time), and compare the change of the output with what the physical model predicts. The uncertainty then needs several trained networks, not only many patches.

# %%
save_results(results)
