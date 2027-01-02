# %% [markdown]
# # Lab 4.2 — Attribution for deep networks
#
# **Practice, 6.5 h.** Part A, from scratch: attribution of the retrieval itself and a change of coordinates (A1), integrated gradients and its regularity condition (A2), two small networks on canopy tiles whose causes are known (A3), attributions against that truth and the choice of baseline (A4), bands against modes for a trained network (A5), homogeneity, LRP and Grad-CAM (A6), a plot mean against a pixel (A7), attention in a vision transformer (A8). Part B: the same methods from Captum. Part C: your own frames, or the stand-in, where there is no ground truth.
#
# 1. Commit `predictions.md` first.
# 2. Write every part marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.2` marks it.
#
# Part B needs `captum` (`pip install captum`; this lab was run with version 0.9.0). The tiles, the saturating response and both networks are **teaching models**. No pretrained weights are used. The README's "Semester 3 EO model" is replaced by networks trained here, because attributions can be checked only where the causes are known.

# %%
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene, fld_sensitivities

T_START = time.time()
torch.set_num_threads(1)
torch.manual_seed(42)
rng = np.random.default_rng(42)
np.set_printoptions(precision=4, suppress=True)
results = {}

SC = Scene()
D, E_OUT = SC.depth, SC.E_out
G_VEC = np.array([D * E_OUT, E_OUT]) / np.pi        # change of (L_in, L_out) per unit of reflectance
ONE = np.ones(2)                                    # change of (L_in, L_out) per unit of fluorescence
L0 = np.array(SC.radiances())
print("default radiances", L0, "  reflectance direction g", G_VEC)

# %% [markdown]
# ## A1. The retrieval, attributed by band and by mode
#
# The FLD is linear in the two radiances, $F = \boldsymbol\beta^\top\mathbf x$ with $\boldsymbol\beta = (1, -d)/(1-d)$, so its attribution against a baseline $\mathbf x'$ is $a_i = \beta_i(x_i - x_i')$ without any integral.
#
# Implement the attribution in a linear change of coordinates $\mathbf x = T\mathbf z$: given the (path-averaged) gradient `g` with respect to $\mathbf x$, the displacement `dx` and the matrix `T`, return $a_{z,k} = \Delta z_k\,(T^\top\mathbf g)_k$.
#
# Use it for three baselines: zero radiance; a non-fluorescent target of the same reflectance; a non-fluorescent target of reflectance 0.30. For each, compare three coordinate systems: bands; $(r, F)$ with $T = (\mathbf g, \mathbf 1)$; common and differential mode relative to a non-fluorescent reference pixel $\mathbf L'$, with $x_\text{in} = L'_\text{in}(c + \delta/2)$ and $x_\text{out} = L'_\text{out}(c - \delta/2)$.

# %%
def attribute_in(T, g, dx):
    """Attributions of the coordinates z, x = T z. g: gradient in x (..., 2); dx: displacement in x (..., 2)."""
    # >>> SOLUTION
    dz = dx @ np.linalg.inv(T).T
    return dz * (g @ T)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mode_matrix(L_ref):
    """T for (common, differential) relative modes of a reference pixel L_ref = (L_in', L_out')."""
    # >>> SOLUTION
    return np.array([[L_ref[0], L_ref[0] / 2], [L_ref[1], -L_ref[1] / 2]])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

beta = fld_sensitivities(*L0, SC.E_in, SC.E_out)[:2]
T_RF = np.column_stack([G_VEC, ONE])
T_CD = mode_matrix(0.30 * G_VEC)
cancel = lambda a: float(np.abs(a).sum() / abs(a.sum()))       # 1 = no cancellation
results["a1"] = dict(beta=beta.tolist())
print(f"{'baseline':28s} {'L_in':>9s} {'L_out':>9s} | {'r':>8s} {'F':>8s} | {'common':>8s} {'diff.':>8s} | {'sum':>6s} {'cancellation':>12s}")
for name, x0 in (("zero radiance", np.zeros(2)), ("same r, F = 0", SC.r * G_VEC), ("r = 0.30, F = 0", 0.30 * G_VEC)):
    dx = L0 - x0
    band, rf, cd = beta * dx, attribute_in(T_RF, beta, dx), attribute_in(T_CD, beta, dx)
    results["a1"][name] = dict(band=band.tolist(), rf=rf.tolist(), cd=cd.tolist(), cancel_band=cancel(band), cancel_rf=cancel(rf))
    print(f"{name:28s} {band[0]:9.3f} {band[1]:9.3f} | {rf[0]:8.3f} {rf[1]:8.3f} | {cd[0]:8.3f} {cd[1]:8.3f} | {band.sum():6.3f} {cancel(band):12.1f}")
off = beta * np.array([1.01, 1.0]) * L0                       # a network whose first gradient entry is 1 % too large
results["a1"]["one_percent"] = dict(band=off.tolist(), total=float(off.sum()))
print(f"first gradient entry 1 % too large, zero baseline: bands {off.round(2)}, sum {off.sum():.3f}")

# %% [markdown]
# **Stop and explain.** Against zero radiance the two bands receive $+104.36$ and $-102.86$. Is that attribution wrong? What does the last line say about using it as an explanation of a *learned* model?

# %% [markdown] solution
# **Answer.** It is not wrong. It adds up to 1.5 and each entry is what the formula says. It is unreadable: the sizes of the two numbers describe the reflected light, which has no effect on the result, and the answer is their difference. The ratio of summed magnitudes to the sum is 138. A question about fluorescence has been asked in coordinates in which fluorescence is not a coordinate. In $(r, F)$ or in common and differential mode the same gradient and the same displacement give 0 and 1.5.
#
# For a learned model the band attribution is also fragile: an error of 1 % in one gradient entry changes one large number by 1 %, which nobody would notice, and the sum from 1.50 to 2.54. In mode coordinates the same error appears as a common-mode attribution of 1.04 that should be zero, in plain sight.
#
# The change of coordinates uses knowledge of the instrument: the ratio of the two bands for a non-fluorescent target. That knowledge is the explanation; the gradient alone does not contain it.

# %% [markdown]
# ## A2. Integrated gradients, and what completeness needs
#
# $$a_i = (x_i - x_i')\int_0^1\partial_if\big(\mathbf x' + \alpha(\mathbf x - \mathbf x')\big)\,d\alpha, \qquad \sum_ia_i = f(\mathbf x) - f(\mathbf x') .$$
#
# Implement it with the midpoint rule for a batch of inputs of any shape. `f` maps a batch to one scalar per example. Then:
# 1. a saturating response $\psi(F) = 1 - e^{-F}$ at $F = 3$ with baseline 0: gradient times displacement against integrated gradients;
# 2. the completeness gap against the number of steps for a random network with ReLU and the same network with softplus units;
# 3. three implementations of $\max(x_1, x_2)$ at $\mathbf x = (1, 1)$ with baseline 0: the whole path lies on the kink.

# %%
def gradient(f, x):
    """Gradient of each example's scalar output with respect to that example's input."""
    z = x.detach().clone().requires_grad_()
    return torch.autograd.grad(f(z).sum(), z)[0]

def mean_gradient(f, x, x0, steps=64):
    """Gradient averaged along the straight path from x0 to x, midpoint rule."""
    # >>> SOLUTION
    total = torch.zeros_like(x)
    for a in (np.arange(steps) + 0.5) / steps:
        total += gradient(f, x0 + a * (x - x0))
    return total / steps
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def integrated_gradients(f, x, x0, steps=64):
    # >>> SOLUTION
    return (x - x0) * mean_gradient(f, x, x0, steps)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def completeness_gap(f, a, x, x0):
    """Sum of attributions minus the change of the output, one value per example."""
    with torch.no_grad():
        return a.flatten(1).sum(1) - (f(x) - f(x0))

psi_t = lambda z: 1 - torch.exp(-z[:, 0])
x3, x0 = torch.tensor([[3.0]], dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64)
gxi, ig = float(gradient(psi_t, x3) * 3), float(integrated_gradients(psi_t, x3, x0, 256))
results["a2"] = dict(gxi=gxi, ig=ig, change=float(1 - np.exp(-3)))
print(f"saturating response at F = 3: gradient x displacement {gxi:.3f}, integrated gradients {ig:.3f}, change of output {1 - np.exp(-3):.3f}")

torch.manual_seed(0)
lin1, lin2, lin3 = nn.Linear(20, 64).double(), nn.Linear(64, 64).double(), nn.Linear(64, 1).double()
def mlp(act):
    return lambda z: lin3(act(lin2(act(lin1(z)))))[:, 0]
X_toy, X0_toy = 2 * torch.randn(64, 20, dtype=torch.float64), torch.zeros(64, 20, dtype=torch.float64)
STEPS = (4, 8, 16, 32, 64, 128, 256)
print(f"{'steps':>6s} {'ReLU gap':>12s} {'softplus gap':>13s}   (rms over 64 inputs)")
for kind, act in (("relu", torch.relu), ("softplus", nn.functional.softplus)):
    results["a2"][kind] = [float(completeness_gap(mlp(act), integrated_gradients(mlp(act), X_toy, X0_toy, m), X_toy, X0_toy).pow(2).mean().sqrt()) for m in STEPS]
for m, a, b in zip(STEPS, results["a2"]["relu"], results["a2"]["softplus"]):
    print(f"{m:6d} {a:12.2e} {b:13.2e}")
for kind in ("relu", "softplus"):
    results["a2"][kind + "_order"] = float(-np.polyfit(np.log(STEPS), np.log(results["a2"][kind]), 1)[0])
    print(f"{kind}: gap falls as steps^-{results['a2'][kind + '_order']:.2f}")

relu = torch.relu
maxes = {"x2 + relu(x1 - x2)": lambda z: z[:, 1] + relu(z[:, 0] - z[:, 1]),
         "x1 + relu(x2 - x1)": lambda z: z[:, 0] + relu(z[:, 1] - z[:, 0]),
         "(x1 + x2 + |x1 - x2|) / 2": lambda z: (z[:, 0] + z[:, 1] + (z[:, 0] - z[:, 1]).abs()) / 2}
p, p0 = torch.ones(1, 2, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64)
results["a2"]["kink"] = {k: integrated_gradients(f, p, p0)[0].tolist() for k, f in maxes.items()}
for k, v in results["a2"]["kink"].items():
    print(f"max as {k:27s} attributions {v}  sum {sum(v):.3f}")

# %% [markdown]
# **Stop and explain.** (1) Why do the two networks converge at different rates? (2) The three implementations compute the same function. All three attributions are complete and all three differ. Which assumption failed, and which conclusion survives?

# %% [markdown] solution
# **Answer.** (1) The gradient of the softplus network is a smooth function of $\alpha$, for which the midpoint rule converges as $m^{-2}$. The gradient of the ReLU network is piecewise constant along the path, with a jump wherever a unit switches; the error comes from the cells that contain a jump and falls as $m^{-1}$ (fitted exponents 2.00 and 1.03). Completeness of the formula is exact in both cases. The gap measures the quadrature only, and it should be reported with every attribution.
#
# (2) The network is not differentiable at any point of the path $x_1 = x_2$. "Differentiable almost everywhere in the input space" does not help, because the path is itself a set of measure zero. Completeness survives: the sum is the integral of the derivative *along the path*, and the unit on its kink does not change along the path, so whatever slope the library assigns to it is multiplied by zero. The split between the two inputs does not survive. It depends on a convention of the implementation, here $\mathrm{relu}'(0) = 0$. Implementation invariance holds only where the gradients along the path exist. Equal inputs with an equal baseline are not exotic: saturated or masked pixels are equal.

# %% [markdown]
# ## A3. Canopy tiles with known causes, and two networks
#
# A tile has $24\times24$ pixels and two channels, $L_\text{in}$ and $L_\text{out}$. Reflectance: a smooth texture plus one **bright patch**. Fluorescence: a uniform background plus one **fluorescent patch** of random strength, at least 9 pixels from the bright patch. Two outputs are defined by construction:
#
# - $y = \overline{\psi(F)}$, $\psi(F) = 1 - e^{-F}$: the tile mean of a saturating response. Only fluorescence causes it, pixel by pixel. Against a tile with the same reflectance and no fluorescence, pixel $p$ contributes exactly $\psi(F_p)/N$, and the bright patch contributes only through the fluorescence of its own pixels.
# - $q = 10\,(\bar r - 0.4)$: a reflectance index. Only reflectance causes it.
#
# The bands are correlated to 0.9991, so the first layer of both networks is a **fixed whitening** of the two bands. It belongs to the model: attributions are taken with respect to the radiances.
#
# Nothing to implement in this cell: read the generator, and say what each network can and cannot use.

# %%
N_PIX = 24
NOISE = 0.001                                                 # relative pixel noise, per band (illustrative: an average of many frames)
yy, xx = np.mgrid[:N_PIX, :N_PIX]

def grf(n, ell):
    """n periodic Gaussian random fields of unit variance and correlation length ell."""
    ky, kx = 2 * np.pi * np.fft.fftfreq(N_PIX)[:, None], 2 * np.pi * np.fft.rfftfreq(N_PIX)[None, :]
    amp = np.sqrt(2 * np.pi * ell**2) * np.exp(-0.25 * ell**2 * (kx**2 + ky**2))
    return np.fft.irfft2(amp * np.fft.rfft2(rng.standard_normal((n, N_PIX, N_PIX))), s=(N_PIX, N_PIX))

def patch(c, s=2.0):
    return np.exp(-((yy - c[:, 0, None, None]) ** 2 + (xx - c[:, 1, None, None]) ** 2) / (2 * s**2))

def make_tiles(n, strong=False):
    """Tiles with known causes. strong=True: background 0.3 and a fluorescent patch of strength 2 to 3 in every tile."""
    c_f, c_r = rng.uniform(4, N_PIX - 5, (n, 2)), rng.uniform(4, N_PIX - 5, (n, 2))
    while (bad := np.hypot(*(c_f - c_r).T) < 9).any():
        c_r[bad] = rng.uniform(4, N_PIX - 5, (bad.sum(), 2))
    r = 0.38 + 0.03 * grf(n, 3.0) + 0.15 * patch(c_r)
    if strong:
        F = 0.3 + rng.uniform(2, 3, (n, 1, 1)) * patch(c_f)
    else:
        F = rng.uniform(0, 1, (n, 1, 1)) + rng.uniform(0, 3, (n, 1, 1)) * patch(c_f)
        F *= np.where(rng.random(n) < 0.3, rng.random(n), 1.0)[:, None, None]      # some tiles with little or no fluorescence
    x = np.stack([r * G_VEC[0] + F, r * G_VEC[1] + F], 1)
    x += NOISE * L0[None, :, None, None] * rng.standard_normal(x.shape)
    return dict(x=x, r=r, F=F, c_f=c_f, c_r=c_r)

psi = lambda F: 1 - np.exp(-F)
train_set, test_set, show = make_tiles(4000), make_tiles(400), make_tiles(60, strong=True)
as32 = lambda a: torch.tensor(a, dtype=torch.float32)
targets = lambda t: as32(np.stack([psi(t["F"]), 10 * (t["r"] - 0.4)], 1))

flat = train_set["x"].transpose(0, 2, 3, 1).reshape(-1, 2)
MU = flat.mean(0)
lam, vec = np.linalg.eigh(np.cov(flat.T))
vec = vec * np.sign(vec[0])                                   # both components increase with L_in
WHITE = (vec / np.sqrt(lam)).T
results["a3"] = dict(band_corr=float(np.corrcoef(flat.T)[0, 1]), sd_modes=np.sqrt(lam).tolist(), white=WHITE.tolist())
print(f"band correlation {results['a3']['band_corr']:.5f}; sd along the two principal directions {np.sqrt(lam).round(3)}")
print("whitening rows (the first is proportional to the retrieval):", WHITE.round(4).tolist())

def whitening():
    layer = nn.Conv2d(2, 2, 1)
    layer.weight.data, layer.bias.data = as32(WHITE)[:, :, None, None], as32(-WHITE @ MU)
    return layer.requires_grad_(False)

class CanopyCNN(nn.Module):
    """Three 3x3 convolutions, a 1x1 head with two output maps, and their tile means."""
    def __init__(self, c=16):
        super().__init__()
        self.white = whitening()
        self.body = nn.Sequential(nn.Conv2d(2, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, 2, 1), nn.AdaptiveAvgPool2d(1))
    def dense(self, x):
        return self.body[:7](self.white(x))
    def forward(self, x):
        return self.body(self.white(x)).flatten(1)

class Block(nn.Module):
    """Pre-norm transformer block that keeps its attention weights."""
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.n1, self.n2 = heads, nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
    def forward(self, z):
        B, n, dim = z.shape
        q, k, v = self.qkv(self.n1(z)).reshape(B, n, 3, self.h, dim // self.h).permute(2, 0, 3, 1, 4)
        self.attention = (q @ k.transpose(-1, -2) / (dim // self.h) ** 0.5).softmax(-1)      # (B, heads, to, from)
        z = z + self.out((self.attention @ v).transpose(1, 2).reshape(B, n, dim))
        return z + self.mlp(self.n2(z))

class CanopyViT(nn.Module):
    """4x4-pixel patches, a class token, two blocks with four heads; both outputs are read from the class token."""
    def __init__(self, dim=48, depth=2, heads=4, p=4):
        super().__init__()
        self.white, self.embed = whitening(), nn.Conv2d(2, dim, p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(0.02 * torch.randn(1, 1 + (N_PIX // p) ** 2, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 2)
    def forward(self, x):
        z = self.embed(self.white(x)).flatten(2).transpose(1, 2)
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z)[:, 0])

def train(net, loss, epochs, lr, batch=64):
    X, Y = as32(train_set["x"]), targets(train_set)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr)
    steps = len(X) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs * steps)
    gen = torch.Generator().manual_seed(1)
    for _ in range(epochs):
        for i in torch.randperm(len(X), generator=gen)[: steps * batch].split(batch):
            l = loss(net, X[i], Y[i])
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
    return net.eval()

torch.manual_seed(1)
t0 = time.time()
cnn = train(CanopyCNN(), lambda m, x, y: ((m.dense(x) - y) ** 2).mean() + 5 * ((m(x) - y.mean((2, 3))) ** 2).mean(), 6, 4e-3)
t1 = time.time()
vit = train(CanopyViT(), lambda m, x, y: ((m(x) - y.mean((2, 3))) ** 2).mean(), 10, 2e-3)
print(f"training: CNN {t1 - t0:.0f} s, ViT {time.time() - t1:.0f} s")
Y_test = targets(test_set).mean((2, 3))
for name, net in (("cnn", cnn), ("vit", vit)):
    with torch.no_grad():
        err = net(as32(test_set["x"])) - Y_test
    r2 = (1 - (err**2).mean(0) / Y_test.var(0)).tolist()
    results["a3"][name] = dict(r2=r2, rmse=(err**2).mean(0).sqrt().tolist())
    print(f"{name}: R2 on held-out tiles  y {r2[0]:.4f}   q {r2[1]:.4f}")
cnn.double(), vit.double()                                    # attributions subtract large numbers: use double precision
X = torch.tensor(show["x"])
f_of = lambda net, k=0: (lambda z: net(z)[:, k])

# %% [markdown]
# ## A4. Attributions against the truth, and the choice of baseline
#
# For the 60 tiles of `show` the truth for output $y$ is the map $\psi(F_p)/N$. Implement four baselines: `zero` radiance; `mean` (every pixel at the mean training radiance `MU`); `grey` (a uniform non-fluorescent tile with the tile's mean reflectance); `same r` (the tile without its fluorescence, available only in a simulation).
#
# Scores, on maps summed over the two bands and then over $4\times4$-pixel patches (36 values per tile): the mean correlation with the truth; the sum of the map, to be compared with $\bar y$; the share of the absolute attribution in the 2 patches nearest to the centre of the bright patch.

# %%
truth = psi(show["F"]) / N_PIX**2                             # (tiles, 24, 24)
r_mean = show["r"].mean((1, 2))

def baselines(x):
    # >>> SOLUTION
    like = lambda v: x.new_tensor(v)[:, :, None, None].expand_as(x)
    return {"zero": torch.zeros_like(x),
            "mean": like(np.tile(MU, (len(x), 1))),
            "grey": like(r_mean[:, None] * G_VEC[None, :]),
            "same r": x - x.new_tensor(show["F"])[:, None]}
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def to_patches(m):
    """(n, 24, 24) -> (n, 36): sums over 4x4 pixels."""
    m = np.asarray(m)
    return m.reshape(len(m), 6, 4, 6, 4).sum((2, 4)).reshape(len(m), 36)

cy, cx = np.meshgrid(np.arange(6) * 4 + 1.5, np.arange(6) * 4 + 1.5, indexing="ij")
dist_r = np.hypot(cy.ravel()[None] - show["c_r"][:, :1], cx.ravel()[None] - show["c_r"][:, 1:])
near_r = np.argsort(dist_r, 1)[:, :2]

def score(patches, ref):
    corr = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(patches, ref)])
    share = np.mean(np.take_along_axis(np.abs(patches), near_r, 1).sum(1) / np.abs(patches).sum(1))
    return dict(corr=float(corr), total=float(patches.sum(1).mean()), bright=float(share))

T_pat = to_patches(truth)
B = baselines(X)
MG = {}                                                       # path-averaged gradients, reused below
results["a4"] = dict(truth=score(T_pat, T_pat))
print(f"{'':30s} {'corr':>6s} {'sum':>8s} {'near bright patch':>18s}")
print(f"{'truth':30s} {1:6.2f} {results['a4']['truth']['total']:8.3f} {results['a4']['truth']['bright']:18.3f}")
for name, net in (("cnn", cnn), ("vit", vit)):
    f, steps = f_of(net), 48 if name == "cnn" else 24
    g = gradient(f, X)
    maps = {"|gradient|": g.abs().sum(1), "gradient x (x - same r)": (g * (X - B["same r"])).sum(1)}
    for b in ("zero", "mean", "grey", "same r"):
        MG[name, b] = mean_gradient(f, X, B[b], steps)
        maps["IG, " + b] = ((X - B[b]) * MG[name, b]).sum(1)
    results["a4"][name] = {k: score(to_patches(m.numpy()), T_pat) for k, m in maps.items()}
    gap = completeness_gap(f, (X - B["same r"]) * MG[name, "same r"], X, B["same r"]).abs().max()
    with torch.no_grad():
        out = {b: float(f(B[b]).mean()) for b in B}
        out["x"] = float(f(X).mean())
    results["a4"][name].update(gap=float(gap), outputs=out)
    print(f"--- {name}: output {out['x']:.3f} on the tiles; on the baselines", {k: round(v, 3) for k, v in out.items() if k != 'x'}, f"; largest completeness gap ('same r') {gap:.1e}")
    for k in maps:
        s = results["a4"][name][k]
        print(f"{k:30s} {s['corr']:6.2f} {s['total']:8.3f} {s['bright']:18.3f}")

i = 0
fig, ax = plt.subplots(1, 6, figsize=(15, 2.9))
igm = {k: ((X - B[k]) * MG["cnn", k]).sum(1)[i].numpy() for k in ("zero", "grey", "same r")}
for a, (title, m, cmap) in zip(ax, [("reflectance", show["r"][i], "gray"), ("fluorescence", show["F"][i], "viridis"), ("truth", truth[i], None),
                                    ("IG, same r", igm["same r"], None), ("IG, grey", igm["grey"], None), ("IG, zero", igm["zero"], None)]):
    lim = {} if cmap else dict(vmin=-np.abs(m).max(), vmax=np.abs(m).max())
    fig.colorbar(a.imshow(m, cmap=cmap or "RdBu_r", **lim), ax=a, shrink=0.7)
    a.set_title(title); a.axis("off")
fig.suptitle("One tile, CNN, output y (attributions in units of y per pixel; each map has its own scale)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (1) The attributions against `zero` are as complete as the others, yet they sum to a different value in each network, far from $\bar y$. Why? (2) Why does gradient times displacement fall short of integrated gradients, and where in the tile? (3) The absolute gradient is the most widely shown "saliency map". What does it show on these tiles?

# %% [markdown] solution
# **Answer.** (1) The CNN's output at zero radiance is 0.312, the same as on the tiles (0.310). The attributions against `zero` therefore sum to $-0.002$, and they do so correctly. The ViT's output there is 0.170, and its attributions sum to 0.138. Zero radiance is far outside the training data, nothing constrained the networks there, and they disagree. Completeness shares out $f(\mathbf x) - f(\mathbf x')$; if $f(\mathbf x')$ means nothing, neither does the total. Against the non-fluorescent tile of the same reflectance the sums are 0.292 and 0.298, to be compared with $\bar y = 0.309$, and the correlations with the truth are 0.97 and 0.91. The uniform grey tile, which can be built without knowing the fluorescence, does nearly as well for the CNN (0.94) and somewhat worse for the ViT (0.84).
#
# (2) The response saturates. At the centre of the fluorescent patch $F$ reaches 2.3 to 3.3, where the slope $e^{-F}$ is 0.1 or less: the gradient at the tile reports that a little more fluorescence there would change little, which is true and is not the question. Multiplied by the displacement it gives 0.264 (CNN) and 0.235 (ViT), and the missing part is missing where the signal is strongest. For the ViT the correlation with the truth drops to $-0.13$.
#
# (3) The absolute gradient is anti-correlated with the contributions ($-0.61$ and $-0.51$): it is largest where the response is steepest, in the faint background. It is a sensitivity map. It answers "where would a small change matter", and it is the right input to $\mathbf J\Sigma\mathbf J^\top$.

# %% [markdown]
# ## A5. Bands against modes, for the trained networks
#
# Use the `grey` baseline, which needs no knowledge of the fluorescence. Write the attribution of each pixel in the bands, in $(r, F)$ and in the common and differential modes of the grey reference (use `attribute_in`). Report the tile sums, and the cancellation: summed absolute attribution over all pixels and coordinates, divided by the absolute sum.
#
# The sensitivity vector of Weeks 1.1 and 3.2 is the gradient at the tile itself. Report its sum over pixels, $(J_\text{in}, J_\text{out})$, its ratio, and its response $\mathbf J\mathbf g$ to reflectance and $\mathbf J\mathbf 1$ to fluorescence.

# %%
last = lambda t: np.moveaxis(t.numpy(), 1, -1)                # (n, 2, 24, 24) -> (n, 24, 24, 2)
results["a5"] = dict(J1_true=float(np.exp(-show["F"]).mean()))
dr_pat = to_patches(show["r"] - r_mean[:, None, None])
print(f"true response of y to one unit of F in every pixel, mean of exp(-F): {results['a5']['J1_true']:.3f}")
for name, net in (("cnn", cnn), ("vit", vit)):
    g, dx = last(MG[name, "grey"]), last(X - B["grey"])
    # >>> SOLUTION
    a = {"bands": g * dx, "(r, F)": attribute_in(T_RF, g, dx), "common, differential": attribute_in(T_CD, g, dx)}
    J = last(gradient(f_of(net), X)).sum((1, 2)).mean(0)
    # === STUB
    #| a = ...   # TODO: dict of attributions, each (tiles, 24, 24, 2), for "bands", "(r, F)", "common, differential"
    #| J = ...   # TODO: gradient at the tile, summed over pixels, averaged over tiles: (J_in, J_out)
    # <<< END
    res = results["a5"][name] = dict(J=J.tolist(), ratio=float(J[1] / J[0]), Jg=float(J @ G_VEC), J1=float(J.sum()))
    print(f"--- {name}: J = {J.round(4)}, J_out/J_in = {J[1] / J[0]:.5f} (retrieval: {-D:.5f}); J.g = {J @ G_VEC:+.3f} per unit r, J.1 = {J.sum():.3f} per unit F")
    for k, v in a.items():
        tot = v.sum((1, 2)).mean(0)
        canc = float(np.mean(np.abs(v).sum((1, 2, 3)) / np.abs(v.sum((1, 2, 3)))))
        maps = [float(np.mean([np.corrcoef(u, w)[0, 1] for u, w in zip(to_patches(v[..., j]), T_pat)])) for j in (0, 1)]
        maps_r = [float(np.mean([np.corrcoef(u, w)[0, 1] for u, w in zip(to_patches(v[..., j]), dr_pat)])) for j in (0, 1)]
        bright = score(to_patches(v[..., 0]), T_pat)["bright"]
        res[k] = dict(total=tot.tolist(), cancellation=canc, corr=maps, corr_r=maps_r, bright=bright)
        print(f"{k:22s} tile sums {tot[0]:+8.3f} {tot[1]:+8.3f}   cancellation {canc:7.1f}   corr. with truth {maps[0]:+.2f} {maps[1]:+.2f}, with reflectance {maps_r[0]:+.2f} {maps_r[1]:+.2f}   first map near bright patch {bright:.2f}")

# %% [markdown]
# **Stop and explain.** The two band maps are large and opposite. Whose structure do they show? And why is a reflectance attribution that is small, but not zero, a useful number?

# %% [markdown] solution
# **Answer.** Each band map correlates with the reflectance at $\pm0.98$ or more and with the truth at about 0.03 or less. Taken alone, each says that the network looks at bright leaves. Their pixel-wise sum says that it does not. The absolute contributions add to 34 (CNN) and 42 (ViT) times the net result. In $(r, F)$ the same gradients give a total of 0.313 for fluorescence and less than 0.01 for reflectance in both networks, with a fluorescence map that follows the truth at 0.96 and 0.91. The common and differential modes agree with $(r, F)$ to the printed digits in the totals: both put the direction in which the retrieval is blind on one axis.
#
# The reflectance entry is a test of the network. It is the response to a change that should have no effect: $\mathbf J\mathbf g = +0.08$ and $-0.06$ per unit of reflectance, against $\mathbf J\mathbf 1 \approx 0.74$ and 0.70 per unit of fluorescence (the true mean slope is 0.69). A cancellation between two products of size 180 to 190 has been learned to within 0.1. In band coordinates a failure of that cancellation would be hidden in the fourth digit of two large numbers.

# %% [markdown]
# ## A6. Homogeneity, LRP and Grad-CAM
#
# Work on the part of the CNN after the whitening, $f(\mathbf z)$ with $\mathbf z$ the whitened tile.
#
# 1. **Homogeneity.** With all biases at zero, a ReLU network satisfies $f(\lambda\mathbf z) = \lambda f(\mathbf z)$ and $f = \mathbf z\cdot\nabla f$. With biases, $f = \mathbf z\cdot\nabla_{\mathbf z}f + \sum_l\mathbf b_l\cdot\nabla_{\mathbf b_l}f$. Check both.
# 2. **LRP.** Implement one layer of the rule $R_j = \sum_k\dfrac{a_j\,\rho(w_{jk})}{\sum_{j'}a_{j'}\rho(w_{j'k}) + \rho(b_k)}R_k$ with $\rho(w) = w + \gamma\max(w, 0)$, as `a * grad(sum(out * (R / out)))`. Propagate $y$ from the output to $\mathbf z$ with $\gamma = 0$ everywhere, then with $\gamma = 0.25$ in the second and third convolution. Keep count of the relevance that the biases absorb.
# 3. **Grad-CAM** on the last ReLU layer: $\alpha_k = \frac1N\sum_p\partial y/\partial A_{kp}$ and the map $\sum_k\alpha_kA_{kp}$, before and after the final ReLU.

# %%
body = cnn.body
Z = cnn.white(X).detach()
y_of = lambda z: body(z).flatten(1)[:, 0]

body0 = copy.deepcopy(body)
for m_ in body0:
    if isinstance(m_, nn.Conv2d):
        m_.bias.data.zero_()
with torch.no_grad():
    homog = float((body0(3.0 * Z)[:, 0] - 3.0 * body0(Z)[:, 0]).abs().max())
    size0 = float(body0(Z)[:, 0].abs().mean())
euler0 = float(((Z * gradient(lambda z: body0(z)[:, 0], Z)).sum((1, 2, 3)) - body0(Z).detach()[:, 0, 0, 0]).abs().max())
# with biases, tile 0
convs = [m_ for m_ in body if isinstance(m_, nn.Conv2d)]
for c_ in convs:
    c_.requires_grad_(True)
z0 = Z[:1].clone().requires_grad_()
grads = torch.autograd.grad(y_of(z0)[0], [z0] + [c_.bias for c_ in convs])
input_part = float((z0.detach() * grads[0]).sum())
bias_part = float(sum((c_.bias.detach() * g_).sum() for c_, g_ in zip(convs, grads[1:])))
results["a6"] = dict(homogeneity=homog, euler_no_bias=euler0, f=float(y_of(z0).detach()[0]), size_no_bias=size0, input_part=input_part, bias_part=bias_part)
print(f"no biases: |f(3z) - 3f(z)| <= {homog:.1e}, |z.grad f - f| <= {euler0:.1e}, mean |f| = {size0:.3f}")
print(f"with biases, tile 0: f = {results['a6']['f']:.4f} = input part {input_part:+.4f} + bias part {bias_part:+.4f}")

def lrp_layer(conv, a, R, gamma=0.0):
    """Relevance at the input a of a convolution, and the relevance absorbed by its bias, per example."""
    # >>> SOLUTION
    rho = lambda w: w + gamma * w.clamp(min=0)
    w, b = rho(conv.weight.detach()), rho(conv.bias.detach())
    a = a.detach().clone().requires_grad_()
    out = nn.functional.conv2d(a, w, b, padding=conv.padding)
    s = torch.where(R != 0, R / torch.where(R != 0, out, 1.0), 0.0).detach()
    return (a * torch.autograd.grad((out * s).sum(), a)[0]).detach(), (b[None, :, None, None] * s).sum((1, 2, 3))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def lrp(z, gammas=(0.0, 0.0, 0.0, 0.0)):
    """LRP from output y to the whitened tile z. gammas: one per convolution, first to last."""
    acts, h = [], z
    with torch.no_grad():
        for m_ in body[:7]:
            if isinstance(m_, nn.Conv2d):
                acts.append(h)
            h = m_(h)
    R = torch.zeros_like(h)
    R[:, 0] = h[:, 0] / N_PIX**2                              # the mean passes each pixel its own share
    absorbed = 0.0
    for conv, a, gam in zip(convs[::-1], acts[::-1], gammas[::-1]):
        R, lost = lrp_layer(conv, a, R, gam)
        absorbed = absorbed + lost
    return R, absorbed

A_last = body[:6](Z).detach()
def grad_cam(A, k=0):
    """Grad-CAM map for output k before the final ReLU, (tiles, 24, 24)."""
    # >>> SOLUTION
    g = gradient(lambda a: body[6:](a)[:, k], A)
    return (g.mean((2, 3), keepdim=True) * A).sum(1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

R0, lost0 = lrp(Z)
RG, lostG = lrp(Z, (0.0, 0.25, 0.25, 0.0))
with torch.no_grad():
    y = y_of(Z)
zg = Z * gradient(y_of, Z)
cam = {k: grad_cam(A_last, k) for k in (0, 1)}
dense = body[:7](Z).detach()
b_head = convs[-1].bias.detach()
a6 = results["a6"]
a6["lrp0_vs_gxi"] = float((R0 - zg).abs().max())
a6["conservation0"] = float((R0.sum((1, 2, 3)) + lost0 - y).abs().max())
a6["conservationG"] = float((RG.sum((1, 2, 3)) + lostG - y).abs().max())
a6["y"] = float(y.mean())
a6["cam_sum"] = float((cam[0].sum((1, 2)) * 1.0 + b_head[0] - y).abs().max())
a6["cam_vs_dense"] = float((cam[0] * N_PIX**2 + b_head[0] - dense[:, 0]).abs().max())
print(f"LRP-0 equals z x gradient: max difference {a6['lrp0_vs_gxi']:.1e}; conservation including biases: LRP-0 {a6['conservation0']:.1e}, LRP-gamma {a6['conservationG']:.1e}")
print(f"{'':16s} {'on the tile':>12s} {'on the biases':>14s} {'sum':>7s} {'corr with truth':>16s} {'near bright patch':>18s}")
for k, R, lost in (("LRP-0", R0, lost0), ("LRP-gamma", RG, lostG)):
    s = score(to_patches(R.sum(1).numpy()), T_pat)
    a6[k] = dict(s, absorbed=float(lost.mean()))
    print(f"{k:16s} {s['total']:12.3f} {float(lost.mean()):14.3f} {s['total'] + float(lost.mean()):7.3f} {s['corr']:16.2f} {s['bright']:18.3f}")
q_dense = 10 * (show["r"] - 0.4) / N_PIX**2
for k, ref, label in ((0, truth, "Grad-CAM for y"), (1, q_dense, "Grad-CAM for q")):
    s, s_plus = (score(to_patches(m.numpy()), to_patches(ref)) for m in (cam[k], cam[k].clamp(min=0)))
    a6[label] = dict(before=s, after=s_plus, removed=float((cam[k].clamp(max=0).abs().sum() / cam[k].abs().sum())))
    print(f"{label}: correlation with the output's own causes {s['corr']:.2f} before the ReLU, {s_plus['corr']:.2f} after; share of |map| removed by the ReLU {a6[label]['removed']:.2f}")
print(f"Grad-CAM map x N + head bias = dense output map, max difference {a6['cam_vs_dense']:.1e}; its sum + bias = y to {a6['cam_sum']:.1e}")

# %% [markdown]
# **Stop and explain.** (1) LRP-0, gradient times input and integrated gradients with baseline $\mathbf z = 0$: which two are equal for this network, and what would be needed for the third? (2) Conservation holds. Is the relevance on the tile therefore a decomposition of $y$? (3) Why does Grad-CAM do so well here, and why should that not be generalised?

# %% [markdown] solution
# **Answer.** (1) LRP-0 and gradient times input are equal for a ReLU network, to rounding. Integrated gradients with baseline $\mathbf z = 0$ would equal them if all biases were zero, because the gradient is then constant along the ray from the origin. With biases the units switch along the path and the results differ.
#
# (2) No. Conservation holds only when the relevance absorbed by the biases is counted: $-0.085$ on the tile and $+0.395$ on the biases add up to 0.310. More than the whole output has gone to parameters that belong to no pixel. The map is still informative about *differences* between pixels (correlation 0.91), and its level is not interpretable. With $\gamma = 0.25$ the split moves to 0.081 and 0.229 for the same network and the same tile: the amount assigned to the input depends on the rule.
#
# (3) For a head that is linear in spatially averaged features, Grad-CAM before its final ReLU is the dense output map up to the head bias, to rounding. Here the dense output was *trained* to be $\psi(F)$ in each pixel, so a high correlation (0.97) is built in. With a head that mixes positions, or features of low resolution, neither the identity nor the localisation holds. The final ReLU is a choice for classification, where negative evidence belongs to other classes. For the signed reflectance output it removes 56 % of the map and the correlation falls from 1.00 to 0.89.

# %% [markdown]
# ## A7. A plot mean against a single pixel
#
# The CNN has a dense output: one value of $\psi(F)$ per pixel. Its tile mean is the plot value. Attribute, with the `same r` baseline:
# 1. the output at the centre pixel of the fluorescent patch;
# 2. the plot mean.
#
# For the pixel, report the share of the absolute attribution on the pixel itself, inside the $3\times3$ neighbourhood, and outside the $7\times7$ receptive field. Check on one tile that the average of the attributions of all 576 pixels is the attribution of the mean.

# %%
SHOW_N = 20
ci = np.round(show["c_f"][:SHOW_N]).astype(int)
rows = torch.arange(SHOW_N)
f_pix = lambda z: cnn.dense(z)[rows, 0, ci[:, 0], ci[:, 1]]
# >>> SOLUTION
a_pix = integrated_gradients(f_pix, X[:SHOW_N], B["same r"][:SHOW_N], 48).sum(1).numpy()
# === STUB
#| a_pix = ...   # TODO: (SHOW_N, 24, 24) attributions of the pixel output, summed over the bands
# <<< END
dist = np.maximum(np.abs(yy[None] - ci[:, 0, None, None]), np.abs(xx[None] - ci[:, 1, None, None]))
share = lambda mask: float(np.mean((np.abs(a_pix) * mask).sum((1, 2)) / np.abs(a_pix).sum((1, 2))))
F_c = show["F"][np.arange(SHOW_N), ci[:, 0], ci[:, 1]]
results["a7"] = dict(own=share(dist == 0), in3=share(dist <= 1), outside7=share(dist > 3),
                     total=float(a_pix.sum((1, 2)).mean()), psi_centre=float(psi(F_c).mean()),
                     own_signed=float(np.mean(a_pix[np.arange(SHOW_N), ci[:, 0], ci[:, 1]])))
print(f"pixel output: sum of attributions {results['a7']['total']:.3f} (psi(F) there: {results['a7']['psi_centre']:.3f}); share on the pixel itself {results['a7']['own']:.2f}, "
      f"in 3x3 {results['a7']['in3']:.2f}, outside 7x7 {results['a7']['outside7']:.1e}")

# all pixels of one tile: f has 576 examples, the same tile with a different output pixel each
idx = torch.arange(N_PIX**2)
x_rep, b_rep = X[:1].expand(N_PIX**2, -1, -1, -1), B["same r"][:1].expand(N_PIX**2, -1, -1, -1)
all_pix = integrated_gradients(lambda z: cnn.dense(z)[idx, 0, idx // N_PIX, idx % N_PIX], x_rep, b_rep, 8)
of_mean = integrated_gradients(f_of(cnn), X[:1], B["same r"][:1], 8)
results["a7"]["linearity"] = float((all_pix.mean(0) - of_mean[0]).abs().max())
results["a7"]["scale"] = float(of_mean.abs().max())
own_all = np.array([np.abs(all_pix[j].sum(0).numpy()).ravel()[j] / np.abs(all_pix[j].sum(0).numpy()).sum() for j in range(N_PIX**2)])
results["a7"]["own_all"] = float(own_all.mean())
print(f"mean of the 576 pixel attributions minus attribution of the mean: {results['a7']['linearity']:.1e} (largest entry {results['a7']['scale']:.1e}); "
      f"mean own share over the tile {own_all.mean():.2f}")

# %% [markdown]
# **Stop and explain.** The label of a pixel is caused by the fluorescence of that pixel alone. The attribution of the pixel's output is spread over its neighbours. Which of the two is right?

# %% [markdown] solution
# **Answer.** Both, about different things. The physics generates the label from one pixel. The network *computes* its output from a $7\times7$ neighbourhood: only 14 % of the absolute attribution lies on the pixel itself and 51 % in the $3\times3$ neighbourhood. That is sensible, because the fluorescence varies slowly and the pixel noise does not: the network has learned a smoothing kernel. An attribution describes the function that was learned, not the process that made the labels.
#
# The attribution of a dense map has to name its output. For a pixel the map shows the smoothing footprint, and exactly zero outside the receptive field. For the plot mean the footprints overlap and the map is the average of the 576 pixel maps, by linearity: it shows which ground contributed to the plot value. A map produced for the plot value says nothing about the resolution of the product, and the pixel map says nothing about the plot.

# %% [markdown]
# ## A8. Attention in the vision transformer
#
# Compute for each tile (a) the attention of the class token to the 36 patches in the last block, averaged over heads; (b) attention rollout: $\tilde A_2\tilde A_1$ with $\tilde A_l = \tfrac12(\bar A_l + I)$, row of the class token. Compare with integrated gradients (`same r` baseline for $y$; for the reflectance output $q$ use `grey`) and with **occlusion**: the change of the output when one patch is replaced by its baseline.
#
# Then negate the output layer: $y \to -y$. What happens to the attention and to the attributions?

# %%
def attention_maps(x, net):
    """(last-block class-token attention, rollout), each (tiles, 36)."""
    # >>> SOLUTION
    with torch.no_grad():
        net(x)
    A = [b.attention.mean(1) for b in net.blocks]
    mix = [0.5 * (a + torch.eye(a.shape[-1], dtype=a.dtype)) for a in A]
    return A[-1][:, 0, 1:].numpy(), (mix[1] @ mix[0])[:, 0, 1:].numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def occlusion(k, x, x0):
    """f(x) - f(x with patch j taken from x0), (tiles, 36)."""
    out = []
    with torch.no_grad():
        full = vit(x)[:, k]
        for j in range(36):
            z, (a, b) = x.clone(), divmod(j, 6)
            z[:, :, 4 * a:4 * a + 4, 4 * b:4 * b + 4] = x0[:, :, 4 * a:4 * a + 4, 4 * b:4 * b + 4]
            out.append((full - vit(z)[:, k]).numpy())
    return np.array(out).T

att, roll = attention_maps(X, vit)
ig_y = to_patches(((X - B["same r"]) * MG["vit", "same r"]).sum(1).numpy())
ig_q = to_patches(integrated_gradients(f_of(vit, 1), X, B["grey"], 24).sum(1).numpy())
occ_y, occ_q = occlusion(0, X, B["same r"]), occlusion(1, X, B["grey"])
q_true = to_patches(10 * (show["r"] - r_mean[:, None, None]) / N_PIX**2)
mcorr = lambda a, b: float(np.mean([np.corrcoef(u, v)[0, 1] for u, v in zip(a, b)]))
results["a8"] = {}
print(f"{'correlation over 36 patches':28s} {'truth y':>8s} {'occl. y':>8s} {'truth q':>8s} {'occl. q':>8s}")
for k, m in (("attention, last block", att), ("attention rollout", roll), ("IG for y", ig_y), ("IG for q", ig_q), ("occlusion for y", occ_y), ("occlusion for q", occ_q)):
    results["a8"][k] = [mcorr(m, t) for t in (T_pat, occ_y, q_true, occ_q)]
    print(f"{k:28s} " + " ".join(f"{v:8.2f}" for v in results["a8"][k]))
results["a8"]["att_range"] = [float(att.min() * 36), float(np.median(att) * 36), float(att.max() * 36)]
results["a8"]["att_mass"] = float(att.sum(1).mean())

ig_before = integrated_gradients(f_of(vit), X[:8], B["same r"][:8], 8)
att_before = attention_maps(X[:8], vit)[0]
vit.head.weight.data.neg_(), vit.head.bias.data.neg_()
ig_after = integrated_gradients(f_of(vit), X[:8], B["same r"][:8], 8)
att_after = attention_maps(X[:8], vit)[0]
vit.head.weight.data.neg_(), vit.head.bias.data.neg_()
results["a8"]["flip_att"] = float(np.abs(att_after - att_before).max())
results["a8"]["flip_ig"] = float((ig_after + ig_before).abs().max())
print(f"attention to the 36 patches sums to {results['a8']['att_mass']:.2f}; times 36 it ranges from {results['a8']['att_range'][0]:.2f} to {results['a8']['att_range'][2]:.2f} (median {results['a8']['att_range'][1]:.2f})")
print(f"output negated: attention changes by {results['a8']['flip_att']:.1e}; IG changes sign (sum of old and new {results['a8']['flip_ig']:.1e})")

# %% [markdown]
# **A second network.** Train the same architecture on the same tiles from another initial state, and compare attention and integrated gradients of the two networks.

# %%
torch.manual_seed(1)
vit_b = train(CanopyViT(), lambda m, x, y: ((m(x) - y.mean((2, 3))) ** 2).mean(), 10, 2e-3)
with torch.no_grad():
    err = vit_b(as32(test_set["x"])) - Y_test
vit_b.double()
att_b = attention_maps(X, vit_b)[0]
ig_b = to_patches(integrated_gradients(f_of(vit_b), X, B["same r"], 24).sum(1).numpy())
results["a8"]["second"] = dict(r2=(1 - (err**2).mean(0) / Y_test.var(0)).tolist(), att_truth=mcorr(att_b, T_pat), att_q=mcorr(att_b, q_true),
                               att_att=mcorr(att_b, att), ig_ig=mcorr(ig_b, ig_y), ig_truth=mcorr(ig_b, T_pat))
b2 = results["a8"]["second"]
print(f"second ViT: R2 {b2['r2'][0]:.4f}, {b2['r2'][1]:.4f}; attention with truth y {b2['att_truth']:+.2f}, with truth q {b2['att_q']:+.2f}")
print(f"between the two networks: attention maps {b2['att_att']:+.2f}, IG maps for y {b2['ig_ig']:+.2f}")

# %% [markdown]
# **Stop and explain.** List what the attention map of this network does not show, and give the reason for each item. Which of them follow from the architecture and hold for any such network, and which are only observations on this one?

# %% [markdown] solution
# **Answer.** From the architecture, for any network of this type:
#
# - *Which output.* The class token is read by two heads. There is one attention map for two outputs with different causes, so it cannot be an explanation of both.
# - *The sign.* Negating the output layer leaves the attention unchanged and reverses every attribution.
# - *The contribution.* A weight says how much of a patch's value vector is mixed in, not what that vector does to the output. A patch whose value lies in a direction the head ignores can have a large weight and no effect. The residual stream and the MLPs act after the mixing.
# - *A reference.* Weights sum to one; there is no baseline and no quantity in units of $y$.
#
# Observed on these networks: the 36 weights lie between 0.71 and 1.25 of the uniform value, which suits an output that is a tile mean. Their correlation is $-0.12$ with the truth for $y$ and $-0.36$ with the truth for $q$. The second network, as accurate in $y$, has $-0.25$ and $+0.61$: the same picture would be read as "looks at shaded pixels" in one and "looks at bright pixels" in the other. The author tried five initial states besides the first; the correlation with $q$ ranged from $-0.36$ to $+0.61$, and the lab shows the most extreme one. The attention maps of the two networks correlate at $-0.09$ with each other, their integrated gradients for $y$ at 0.85. In other networks attention may well track the relevant region; that has to be tested, not assumed.

# %% [markdown]
# ## Part B — Captum
#
# The same quantities from the library. Use `IntegratedGradients` on the CNN with the `same r` baseline (48 steps), `LRP` on the network after the whitening with its default rules, and `LayerGradCam` on the last ReLU. Compare with your own maps.
#
# Before running: Captum's integrated gradients uses Gauss–Legendre nodes by default, and its LRP uses the $\epsilon$-rule with a small $\epsilon$. Which of the three should agree to rounding, and which only to the discretisation?

# %%
import captum
from captum.attr import LRP, IntegratedGradients, LayerGradCam

# >>> SOLUTION
ig_cap, delta = IntegratedGradients(cnn).attribute(X, baselines=B["same r"], target=0, n_steps=48,
                                                       internal_batch_size=600, return_convergence_delta=True)
lrp_cap = LRP(body).attribute(Z.clone().requires_grad_(), target=(0, 0, 0)).detach()          # the body's output has shape (n, 2, 1, 1)
cam_cap = LayerGradCam(body, body[5]).attribute(Z.clone(), target=(0, 0, 0)).detach()[:, 0]
# === STUB
#| ig_cap, delta = ...   # TODO
#| lrp_cap = ...         # TODO: relevance at the whitened tile
#| cam_cap = ...         # TODO: (tiles, 24, 24)
# <<< END
ig_own = (X - B["same r"]) * MG["cnn", "same r"]
results["b"] = dict(version=captum.__version__,
                    ig=float((ig_cap - ig_own).abs().max() / ig_own.abs().max()), ig_delta=float(delta.abs().max()),
                    ig_corr=mcorr(ig_cap.detach().sum(1).reshape(60, -1).numpy(), ig_own.sum(1).reshape(60, -1).numpy()),
                    lrp=float((lrp_cap - R0).abs().max() / R0.abs().max()),
                    cam=float((cam_cap - cam[0]).abs().max() / cam[0].abs().max()))
print(f"captum {captum.__version__}: largest difference relative to the largest entry")
print(f"  integrated gradients {results['b']['ig']:.1e} (convergence delta {results['b']['ig_delta']:.1e}), LRP {results['b']['lrp']:.1e}, Grad-CAM {results['b']['cam']:.1e}")

# %% [markdown]
# **Stop and explain.** Agreement with a library is a check of the implementation. What does it not check?

# %% [markdown] solution
# **Answer.** Grad-CAM agrees exactly and LRP to $10^{-5}$ (the $\epsilon$ of Captum's rule). Integrated gradients differ by up to 3 % in single entries: 48 midpoints against 48 Gauss–Legendre nodes, both with an error of order $1/m$ for a ReLU network. The sums agree with the change of the output to better than $10^{-3}$.
#
# Agreement shows that two programs compute the same formula. It does not check that the baseline makes sense, that the coordinates are readable, that the network is right, or that the formula answers the question that was asked. None of the differences between the methods in A4 to A6 is a programming error.

# %% [markdown]
# ## Part C — Your own frames
#
# The CNN is applied to radiances from your frames (or the stand-in). **There is no ground truth here**: nobody knows the contribution of each pixel, and the network was trained on synthetic tiles. What can be checked is listed in the cell: whether the inputs lie in the training range, completeness, whether the common mode stays small, whether two halves of the frames give the same map, and a null test on a non-fluorescent reference if one was flown.
#
# The pixel noise of a few averaged frames is larger than in the training tiles, so the images are averaged over $2\times2$ pixels first. If your irradiances differ from the default scene, the linear map `ADAPT` expresses the radiances as the same $(r, F)$ under the default irradiances; it is part of the model, and the attributions still refer to your radiances.

# %%
standin = data.using_standin()
print("SYNTHETIC STAND-IN" if standin else "your data", "|", data.data_root())
manifest = data.load_manifest()
levels = data.load_calibration(manifest)

coef, dark = {}, {}
for cam_ in ("in", "out"):
    lv = [l for l in levels if l.camera == cam_]
    dark[cam_] = float(np.mean([l.dark_level() for l in lv]))
    num = np.array([l.roi_means().mean() - l.dark_level() for l in lv])
    ref = np.array([l.radiance_ref for l in lv])
    coef[cam_] = float(num @ ref / (ref @ ref))               # DN per unit radiance, line through the dark level

def crop(a, size=(64, 80)):
    """Central window with even sides, at most `size`: keeps the run short on large frames."""
    h, w = (min(s, n) // 2 * 2 for s, n in zip(size, a.shape[-2:]))
    i, j = (a.shape[-2] - h) // 2, (a.shape[-1] - w) // 2
    return a[..., i:i + h, j:j + w]

def radiance(frames):
    """Mean of the frames, averaged over 2x2 pixels, in radiance: (1, 2, ny, nx)."""
    out = []
    for cam_ in ("in", "out"):
        m = crop(frames[cam_].astype(float)).mean(0)
        m = m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).mean((1, 3))
        out.append((m - dark[cam_]) / coef[cam_])
    return torch.tensor(np.stack(out))[None]

flight = manifest["flights"][0]
irr = flight.get("irradiance") or {}
E_in_f, E_out_f = irr.get("E_in", SC.E_in), irr.get("E_out", SC.E_out)
if not irr:
    print("no irradiance in the manifest: default scene assumed, the fluorescence scale is not yours")
T_flight = np.column_stack([np.array([E_in_f, E_out_f]) / np.pi, ONE])
ADAPT = torch.tensor(T_RF @ np.linalg.inv(T_flight))
model = lambda z: cnn.dense(torch.einsum("ij,bjhw->bihw", ADAPT, z))[:, 0].mean((1, 2))      # mean of the whole window

def explain(x):
    """Attributions in (r, F) against a uniform non-fluorescent target of the window's mean reflectance."""
    v = last(x)
    rF = v @ np.linalg.inv(T_flight).T
    x0 = x.new_tensor(rF[..., 0].mean() * T_flight[:, 0])[None, :, None, None].expand_as(x)
    g, dx = mean_gradient(model, x, x0, 48), x - x0
    gap = float(completeness_gap(model, g * dx, x, x0)[0])
    with torch.no_grad():
        change = float(model(x)[0] - model(x0)[0])
    return dict(bands=last(g * dx)[0], modes=attribute_in(T_flight, last(g), last(dx))[0], gap=gap,
                change=change, fld=rF[0, ..., 1], r=rF[0, ..., 0])

frames = data.load_flight_frames(manifest=manifest)
n_f = len(frames["in"])
x_all = radiance(frames)
res_all = explain(x_all)
halves = [explain(radiance({c: v[h::2] for c, v in frames.items()})) for h in (0, 1)] if n_f > 1 else []

def coarse(m, b=4):
    h, w = (s // b * b for s in m.shape)
    return m[:h, :w].reshape(h // b, b, w // b, b).sum((1, 3)).ravel()

z_f = cnn.white(torch.einsum("ij,bjhw->bihw", ADAPT, x_all)).detach().numpy()[0]
z_tr = (flat - MU) @ WHITE.T
lo, hi = np.quantile(z_tr, [0.001, 0.999], axis=0)
inside = float(np.mean(np.all([(z_f[j] >= lo[j]) & (z_f[j] <= hi[j]) for j in (0, 1)], axis=0)))
c = results["c"] = dict(standin=standin, n_frames=n_f, inside=inside, gap=res_all["gap"], change=res_all["change"],
                        bands=res_all["bands"].sum((0, 1)).tolist(), modes=res_all["modes"].sum((0, 1)).tolist(),
                        cancel_bands=float(np.abs(res_all["bands"]).sum() / abs(res_all["change"])),
                        cancel_modes=float(np.abs(res_all["modes"]).sum() / abs(res_all["change"])),
                        corr_fld=float(np.corrcoef(coarse(res_all["modes"][..., 1]), coarse(res_all["fld"]))[0, 1]),
                        fld_sd_pixel=float(res_all["fld"].std()))
if halves:
    c["repeat"] = [float(np.corrcoef(*(coarse(h["modes"][..., j]) for h in halves))[0, 1]) for j in (0, 1)]
print(f"{n_f} frames; share of pixels inside the central 99.8 % training range of both whitened inputs: {inside:.2f}")
print(f"change of the window mean against the grey target {c['change']:.3f}, completeness gap {c['gap']:.1e}")
print(f"bands {np.round(c['bands'], 2)} (cancellation {c['cancel_bands']:.0f});  (r, F) {np.round(c['modes'], 3)} (cancellation {c['cancel_modes']:.1f})")
print(f"correlation of the F attribution with the FLD map, 4x4 blocks: {c['corr_fld']:.2f};  between two halves of the frames (r, F): {np.round(c.get('repeat', [np.nan] * 2), 2)}")

ref = data.load_reference_frames(manifest=manifest)
if ref:
    sl = ref["roi"]
    x_ref = radiance({k: v[:, sl[0], sl[1]] for k, v in ref["frames"].items()})
    e_ref = explain(x_ref)
    c["null"] = dict(change=e_ref["change"], modes=e_ref["modes"].sum((0, 1)).tolist(), fld=float(e_ref["fld"].mean()),
                     fld_range=[float(v) for v in np.quantile(e_ref["fld"], [0.05, 0.95])], r=float(e_ref["r"].mean()))
    print(f"null test, non-fluorescent reference ({ref['flight']}): change {e_ref['change']:+.3f}, (r, F) attributions {np.round(c['null']['modes'], 3)}; "
          f"FLD there {c['null']['fld']:+.2f} (5-95 %: {c['null']['fld_range'][0]:+.2f} to {c['null']['fld_range'][1]:+.2f}); all should be zero")

fig, ax = plt.subplots(1, 4, figsize=(15, 3))
for a, (t, m) in zip(ax, [("L_in attribution", res_all["bands"][..., 0]), ("L_out attribution", res_all["bands"][..., 1]),
                          ("reflectance attribution", res_all["modes"][..., 0]), ("fluorescence attribution", res_all["modes"][..., 1])]):
    v = np.abs(m).max()
    fig.colorbar(a.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v), ax=a, shrink=0.8)
    a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# **For your notes on your own instrument.**
#
# 1. Which baseline would you defend in a paper for your scenes, and where do you get its radiances from?
# 2. Which of the checks above would fail if the network were wrong but self-consistent? Which would not?
# 3. What does the null test say about the band depth your network assumes?
# 4. Your plot value is a mean over pixels of an orthomosaic. To which quantity do you attribute it: pixels of the mosaic, or frames?

# %% [markdown] solution
# **Pointers.**
#
# 1. The one defensible in flight is a target that should give zero: a non-fluorescent reference in the same light, scaled to the reflectance of the plot. Zero radiance is a dark frame, which no network for canopies has seen. The choice belongs in the caption.
# 2. Completeness, repeatability and agreement between halves of the frames test precision and arithmetic. A network that is wrong in the same way every time can pass all of them. Only the null test compares with something known. On the stand-in the two halves agree at 0.92 and 0.95 and the fluorescence attribution follows the FLD map at 0.81. Both use the same band depth, so they would share an error of it.
# 3. On the stand-in the null test **fails**: the fluorescence attribution of the non-fluorescent reference is $-0.62$ instead of 0. That flight was generated with a band depth that varies with the angle of incidence (Week 1.7), and the network assumes 0.40 everywhere. The FLD with the same assumption gives $-4.98$ there, far below any training value, where the network's output is an extrapolation. The attribution is complete and in the right coordinates, and it credits fluorescence with an error of the band depth. An attribution inherits the model's assumptions and cannot reveal them.
# 4. Pixels of a mosaic are resampled from several frames. An attribution to mosaic pixels stops there; to reach frames the stitching has to be part of the differentiated model. For a linear resampling that is one more matrix product.
#
# There is no ground truth for the field itself. Nothing in this part shows that the attribution map is correct.

# %% [markdown]
# ## Save the results

# %%
results["runtime_s"] = float(time.time() - T_START)
print(f"runtime {results['runtime_s']:.0f} s")
save_results(results)
