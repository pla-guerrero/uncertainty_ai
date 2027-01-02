# %% [markdown]
# # Lab 5.3 — A map and a scene that state their uncertainty
#
# **Practice, 6 h.** Part A: occupancy grids with independent and with correlated errors (A1 to A3). Part B: a differentiable splatting scene with Fisher-information and ensemble uncertainty (B1 to B5). Part C: one claim of *FisherRF*, reproduced in small.
#
# 1. Commit `predictions.md` first.
# 2. Write every block marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.3` marks it.
#
# **What this is and is not.** Every scene and every reading is synthetic. The splatting scene lives in flatland: a 2-D world of Gaussians, seen by cameras whose images are one row of pixels. It has what matters here (projection, depth order, alpha compositing, gradients with respect to the scene) and runs on a CPU in plain PyTorch. It does not use the CUDA rasteriser of a real 3-D splatting code, and nothing was downloaded.

# %%
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from torch.func import jacfwd

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
results = {}

def logit(p): return np.log(p) - np.log1p(-np.asarray(p))
def sigmoid(l): return 1 / (1 + np.exp(-np.asarray(l)))

# %% [markdown]
# ## A1. One cell
#
# A reading $z \in \{0, 1\}$ says "occupied" with probability $p_1 = 0.7$ over an occupied cell and $p_0 = 0.3$ over a free one; the prior is $0.5$. Write:
#
# - `log_odds_update(l, z, p1, p0)`: the recursion, one reading;
# - `loglik_sticky(k, n, p, c)`: the log-probability that a pass of $n$ readings contains a *given* pattern with $k$ ones when the readings share a cause. The pass draws one hidden value $b \sim \mathrm{Bernoulli}(p)$; each reading copies $b$ with probability $c$ and is otherwise a fresh $\mathrm{Bernoulli}(p)$ draw. For $c = 0$ the readings are independent given the cell.

# %%
P1, P0 = 0.7, 0.3

def log_odds_update(l, z, p1, p0):
    # >>> SOLUTION
    return l + np.where(z == 1, np.log(p1 / p0), np.log((1 - p1) / (1 - p0)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def loglik_sticky(k, n, p, c):
    # >>> SOLUTION
    hit1, hit0 = c + (1 - c) * p, (1 - c) * p                 # P(z = 1) given b = 1 and given b = 0
    return np.log(p * hit1**k * (1 - hit1) ** (n - k) + (1 - p) * hit0**k * (1 - hit0) ** (n - k))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

l = 0.0
for _ in range(6):
    l = log_odds_update(l, 1, P1, P0)
brute = 0.5 * P1**6 / (0.5 * P1**6 + 0.5 * P0**6)
results["a1"] = dict(step=float(np.log(P1 / P0)), six_indep=float(sigmoid(l)), brute=float(brute), sticky={})
print(f"six hits, independent readings: {sigmoid(l):.4f} (Bayes directly: {brute:.4f})")
for c in (0.0, 0.5, 0.8, 0.95, 1.0):
    lr = float(loglik_sticky(6, 6, P1, c) - loglik_sticky(6, 6, P0, c))
    results["a1"]["sticky"][str(c)] = dict(log_odds=lr, p=float(sigmoid(lr)), n_eff=lr / float(np.log(P1 / P0)))
    print(f"copy probability {c:4.2f}: correlation of two readings {c**2:.2f}, log-odds {lr:5.2f}, probability {sigmoid(lr):.3f}, worth {lr / np.log(P1 / P0):.2f} readings")

# %% [markdown]
# ## A2. A map from three passes
#
# A $96 \times 96$ grid of cells, 30 % occupied in patches. A nadir camera passes over it three times and labels every cell in six frames per pass: 18 readings per cell, with $p_1 = 0.7$ and $p_0 = 0.3$. In one experiment all readings are independent given the cell. In the other they are sticky within a pass ($c = 0.8$): the same shadow, seen from the same angle, is mislabelled the same way in most frames. Each single reading is equally good in both.
#
# Write `grid_map`, which applies the recursion to all readings, and `sticky_map`, which uses the exact likelihood of a pass.

# %%
rng = np.random.default_rng(53)
SIZE, PASSES, FRAMES, C, PRIOR = 96, 3, 6, 0.8, 0.3
field = ndimage.gaussian_filter(rng.standard_normal((SIZE, SIZE)), 3, mode="wrap")
occ = field > np.quantile(field, 1 - PRIOR)

def readings(occ, c, rng):
    """(passes, frames, size, size) array of 0/1 readings."""
    p = np.where(occ, P1, P0)
    b = rng.random((PASSES, 1) + occ.shape) < p
    fresh = rng.random((PASSES, FRAMES) + occ.shape) < p
    copy = rng.random((PASSES, FRAMES) + occ.shape) < c
    return np.where(copy, b, fresh).astype(int)

def grid_map(z):
    """Occupancy probability of each cell, all readings treated as independent given the cell."""
    # >>> SOLUTION
    l = np.full(z.shape[2:], logit(PRIOR))
    for zt in z.reshape((-1,) + z.shape[2:]):
        l = log_odds_update(l, zt, P1, P0)
    return sigmoid(l)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sticky_map(z, c):
    """Occupancy probability with the exact likelihood of each pass; passes are independent."""
    # >>> SOLUTION
    k = z.sum(axis=1)
    return sigmoid(logit(PRIOR) + (loglik_sticky(k, FRAMES, P1, c) - loglik_sticky(k, FRAMES, P0, c)).sum(axis=0))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def report(p, occ):
    p, y = np.clip(p.ravel(), 1e-12, 1 - 1e-12), occ.ravel().astype(float)
    decided = np.maximum(p, 1 - p)
    return dict(log_score=float(ev.log_score_binary(p, y).mean()), brier=ev.brier_score(p, y), ece=ev.ece(p, y), error=float(((p > 0.5) != y).mean()),
                stated_error=float((1 - decided).mean()), sure=float((decided > 0.99).mean()), sure_wrong=float(((p > 0.5) != y)[decided > 0.99].mean()) if (decided > 0.99).any() else 0.0)

z_ind, z_sticky = readings(occ, 0.0, rng), readings(occ, C, rng)
maps = {"independent errors, recursion": grid_map(z_ind), "sticky errors, recursion": grid_map(z_sticky),
        "sticky errors, one frame per pass": grid_map(z_sticky[:, :1]), "sticky errors, exact likelihood": sticky_map(z_sticky, C)}
base = -(PRIOR * np.log(PRIOR) + (1 - PRIOR) * np.log(1 - PRIOR))
results["a2"] = dict(base_log_score=float(base), **{k: report(p, occ) for k, p in maps.items()})
print(f"log score of the prior alone {base:.3f}")
print(f"{'':36s}{'log score':>10s}{'Brier':>8s}{'ECE':>8s}{'error':>8s}{'stated':>8s}{'>99 % sure':>12s}{'of these wrong':>16s}")
for k in maps:
    r = results["a2"][k]
    print(f"{k:36s}{r['log_score']:10.3f}{r['brier']:8.3f}{r['ece']:8.3f}{r['error']:8.3f}{r['stated_error']:8.3f}{r['sure']:12.3f}{r['sure_wrong']:16.3f}")
fig, ax = plt.subplots(1, 5, figsize=(15, 3))
for a, (t, im) in zip(ax, [("truth", occ), *maps.items()]):
    a.imshow(im, vmin=0, vmax=1, cmap="gray_r"); a.set_title(t, fontsize=8); a.axis("off")
plt.show()

# %% [markdown]
# **Stop and explain.** (i) The recursion is exact Bayes in the first row and wrong in the second. What changed: the quality of a reading, or something else? (ii) Keeping one frame in six loses data. Compare its log score with that of the recursion on all frames, and say what the comparison means.

# %% [markdown] solution
# **Answer.** (i) Each reading has the same hit rate in both experiments. What changed is what a *second* reading of the same pass adds. The recursion adds the full increment each time, so its log-odds grow as if 18 opinions had been heard where the average of the readings is worth about four. It states an error of 3 % and makes one of 19 %; of the two thirds of the cells it is more than 99 % sure of, 8 % are wrong, against 0.1 % with independent errors. (ii) With one frame per pass the readings are independent given the cell, O2 holds, and the map is calibrated. Its log score (0.43) is far better than that of the recursion on all frames (0.87), which is worse than the prior alone (0.61). Its *decisions* are slightly worse (error 21 % against 19 %), because it has less data: the discarded frames did contain information, and the exact likelihood recovers it (log score 0.36, error 15 %). Discarding data is the repair for someone who cannot model the dependence. In practice the copy probability is unknown and has to be estimated from cells with a known state.

# %% [markdown]
# ## A3. Readings that are independent given the map, and not given the cell
#
# A corridor of 10 cells, each occupied with prior probability 0.3, independently. A range sensor at the left end returns the index of the first occupied cell (or "none") with probability 0.9 and any other of the 11 outcomes with equal probability otherwise. It reads $T$ times. **Given the whole map** the readings are independent. The exact posterior over the $2^{10}$ maps can be enumerated; the grid keeps ten numbers and adds the log-odds of the exact *inverse sensor model* $p(m_i \mid z)$.
#
# Write `inverse_model` and `corridor`.

# %%
N_C, PRIOR_C, GOOD = 10, 0.3, 0.9
all_maps = (np.arange(2**N_C)[:, None] >> np.arange(N_C)) & 1                       # (1024, 10)
prior_maps = np.prod(np.where(all_maps == 1, PRIOR_C, 1 - PRIOR_C), axis=1)
first = np.where(all_maps.any(axis=1), all_maps.argmax(axis=1), N_C)
lik = np.where(np.arange(N_C + 1)[:, None] == first, GOOD, (1 - GOOD) / N_C)        # p(z | map), (11, 1024)

def inverse_model():
    """p(m_i = 1 | z) for a single reading, (11, 10), by enumeration of the maps."""
    # >>> SOLUTION
    w = lik * prior_maps
    return (w @ all_maps) / w.sum(axis=1, keepdims=True)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def corridor(counts):
    """counts (S, 11): how often each outcome was read. Returns the grid's and the exact marginals, both (S, 10)."""
    # >>> SOLUTION
    l0 = logit(PRIOR_C)
    grid = sigmoid(l0 + counts @ (logit(inverse_model()) - l0))
    lp = counts @ np.log(lik) + np.log(prior_maps)
    post = np.exp(lp - lp.max(axis=1, keepdims=True)); post /= post.sum(axis=1, keepdims=True)
    return grid, post @ all_maps
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(530)
S = 20_000
true = rng.choice(2**N_C, size=S, p=prior_maps / prior_maps.sum())
results["a3"] = {}
print(f"{'T':>3s}{'ECE grid':>10s}{'ECE exact':>11s}{'log grid':>10s}{'log exact':>11s}")
for T in (1, 3, 10):
    cdf = np.cumsum(lik[:, true], axis=0)
    counts = np.zeros((S, N_C + 1))
    for _ in range(T):
        counts[np.arange(S), np.minimum((rng.random(S) > cdf).sum(axis=0), N_C)] += 1
    grid, exact = corridor(counts)
    y = all_maps[true].astype(float).ravel()
    score = lambda p: float(ev.log_score_binary(np.clip(p, 1e-15, 1 - 1e-15).ravel(), y).mean())
    r = results["a3"][str(T)] = dict(ece_grid=ev.ece(grid.ravel(), y), ece_exact=ev.ece(exact.ravel(), y), log_grid=score(grid), log_exact=score(exact))
    print(f"{T:3d}{r['ece_grid']:10.4f}{r['ece_exact']:11.4f}{r['log_grid']:10.4f}{r['log_exact']:11.4f}")

one_false = np.zeros((1, N_C + 1)); one_false[0, 3], one_false[0, 7] = 9, 1               # nine readings "cell 3", one "cell 7"
grid, exact = corridor(one_false)
results["a3"]["one_false"] = dict(grid=float(grid[0, 7]), exact=float(exact[0, 7]))
print(f"nine readings 'cell 3' and one 'cell 7': probability that cell 7 is occupied: grid {grid[0, 7]:.3f}, exact {exact[0, 7]:.3f}")

# two cells, prior 0.5 each, and an error-free reading "something is in the beam", repeated
maps2 = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); hit = maps2.any(axis=1)
post = hit / hit.sum(); marg = post @ maps2
step = logit(marg[0]) - logit(0.5)
results["a3"]["beam"] = dict(marginal=float(marg[0]), grid5=float(sigmoid(5 * step)), product_free=float(np.prod(1 - marg)), exact_free=float(post[0]))
b = results["a3"]["beam"]
print(f"two cells, one reading: each occupied with {b['marginal']:.3f}; after five identical readings the grid says {b['grid5']:.3f}, the exact posterior still {b['marginal']:.3f}")
print(f"probability that both are free: product of the exact marginals {b['product_free']:.3f}, exact {b['exact_free']:.3f}")

# %% [markdown]
# **Stop and explain.** (i) With one reading the grid is exact. Why does it lose calibration with more readings, although the sensor's errors are independent? Use the line with one false reading. (ii) In the two-cell example the marginals of one reading are exact. What is lost when they are multiplied?

# %% [markdown] solution
# **Answer.** (i) Given the map the readings are independent, given one cell they are not (notes, section 5). The line with the false reading shows one consequence. Nine readings say that the first obstacle is cell 3; one says cell 7. The joint posterior concludes that the one was a sensor error, and cell 7 returns to about its prior. The grid treats cell 7 alone: one reading speaks strongly for it, and the other nine, whose inverse model for a cell behind the obstacle is nearly the prior, hardly speak at all. So a false obstacle stays. With more readings there are more false ones, and the log score of the grid gets worse from 3 to 10 readings while the exact one still improves. (ii) The dependence between the cells. The reading excluded the map in which both are free. The marginals do not contain this, and their product gives that map a probability of 1/9. A planner that multiplies cell probabilities along a path makes this error at every wall that was seen but not located exactly.

# %% [markdown]
# ## B1. A differentiable renderer
#
# The scene is a set of $K$ Gaussians. Each has nine raw parameters: centre (2), log standard deviations (2), angle (1), opacity logit (1), colour logits (3). A camera at angle $\varphi$ on a circle of radius 4 looks at the origin. `project` is given: it returns, for every Gaussian, the image position $u_k$, the image variance (projected with the Jacobian of the perspective map, as in 3-D splatting), the opacity and the depth, **sorted from near to far**.
#
# Write `composite`: with $\alpha_k(u) = o_k\exp\big(-(u - u_k)^2/2s_k^2\big)$ and $T_k = \prod_{j < k}(1 - \alpha_j)$ the weight of Gaussian $k$ is $w_k = T_k\alpha_k$; the colour of a pixel is $\sum_k w_k\mathbf c_k$ over a black background, and its depth is $\sum_k w_kz_k + T_\text{end}z_\text{far}$.

# %%
RAD, HALF, NPIX, FAR, SIG = 4.0, 0.36, 48, 5.5, 0.03          # ASSUMED: geometry and image noise of the teaching scene
PX = (torch.arange(NPIX) + 0.5) / NPIX * 2 * HALF - HALF
BLUR = (2 * HALF / NPIX) ** 2 / 12
M0 = torch.tensor([0, 0, math.log(0.2), math.log(0.2), 0, 1.0, 0, 0, 0])       # prior mean and sd of the raw parameters
S0 = torch.tensor([0.6, 0.6, 0.5, 0.5, 1.0, 1.5, 1.5, 1.5, 1.5])

def project(raw, phi):
    c, s = torch.cos(phi)[..., None], torch.sin(phi)[..., None]
    cam, fwd, right = (torch.stack(a, -1) for a in ((RAD * c, RAD * s), (-c, -s), (-s, c)))      # (..., V, 1, 2)
    rel = raw[..., None, :, :2] - cam
    z, lat = (rel * fwd).sum(-1).clamp(min=0.3), (rel * right).sum(-1)
    a = right / z[..., None] - (lat / z**2)[..., None] * fwd                     # derivative of u = lat / z
    ca, sa = torch.cos(raw[..., 4])[..., None, :], torch.sin(raw[..., 4])[..., None, :]
    s2 = torch.exp(2 * raw[..., 2:4])[..., None, :, :]
    var = s2[..., 0] * (a[..., 0] * ca + a[..., 1] * sa) ** 2 + s2[..., 1] * (a[..., 1] * ca - a[..., 0] * sa) ** 2 + BLUR
    order = torch.argsort(z.detach(), -1)
    near = lambda t: torch.gather(t.expand(z.shape), -1, order)
    col = torch.sigmoid(raw[..., 6:9])[..., None, :, :].expand(z.shape + (3,))
    return near(lat / z), near(var), near(torch.sigmoid(raw[..., 5])[..., None, :]), near(z), torch.gather(col, -2, order[..., None].expand(col.shape))

def composite(u, var, o, z, col):
    """u, var, o, z: (..., V, K); col: (..., V, K, 3). Returns (..., V, NPIX, 4): three colours and depth."""
    # >>> SOLUTION
    alpha = o[..., None, :] * torch.exp(-0.5 * (PX[:, None] - u[..., None, :]) ** 2 / var[..., None, :])
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1 - alpha], -1), -1)
    w = T[..., :-1] * alpha
    depth = (w * z[..., None, :]).sum(-1) + T[..., -1] * FAR
    return torch.cat([w @ col, depth[..., None]], -1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def render(raw, phi):
    """raw (..., K, 9), phi (..., V) -> (..., V, NPIX, 4)."""
    return composite(*project(raw, phi))

def jacobian(raw, phi):
    """Derivatives of all rendered values with respect to all raw parameters, (V, NPIX, 4, 9K)."""
    K = raw.shape[0]
    return jacfwd(lambda t: render(t.reshape(K, 9), phi))(raw.reshape(-1)).detach()

torch.manual_seed(53)
raw = M0 + S0 * torch.randn(5, 9); phi = torch.tensor([0.0, 1.0])
J = jacobian(raw, phi)
h = 1e-5; fd = torch.zeros_like(J)
for p in range(45):
    d = torch.zeros(45); d[p] = h
    fd[..., p] = (render(raw + d.reshape(5, 9), phi) - render(raw - d.reshape(5, 9), phi)) / (2 * h)
one = torch.tensor([[0.3, 0.0, math.log(0.2), math.log(0.2), 0.0, 20.0, 1.0, 0.0, -1.0]])
centre = float(render(one, torch.tensor([0.0]))[0, NPIX // 2, 3])
results["b1"] = dict(jacobian_error=float((J - fd).abs().max()), jacobian_size=float(J.abs().max()), opaque_depth=centre)
print(f"automatic against finite differences: largest difference {results['b1']['jacobian_error']:.1e}, largest entry {results['b1']['jacobian_size']:.2f}")
print(f"an opaque Gaussian at distance {RAD - 0.3:.1f}: rendered depth {centre:.3f}")

# %% [markdown]
# ## B2. Fitting, and the Fisher information
#
# The fit minimises the negative log posterior: squared colour residuals over $2\sigma^2$ plus the normal prior `M0`, `S0` on the raw parameters. `fit` (Adam, many scenes at once) and `polish` (Levenberg–Marquardt, one scene) are given. `polish` also returns the **Newton decrement** $\mathbf g^\top H^{-1}\mathbf g$: the squared distance, in posterior standard deviations, from a stationary point. The prediction needs it to be small (Week 3.4, L3).
#
# Write:
#
# - `information(J)`: the Fisher information $J^\top J/\sigma^2$ of the colours of a set of views (not of the depth, which is not observed);
# - `variances(H, J)`: the variance of every rendered value, $J_\ast H^{-1}J_\ast^\top$ on the diagonal, once with the full matrix $H$ and once with the off-diagonal entries of $H$ set to zero.

# %%
def prior_precision(K): return (1 / S0**2).repeat(K)

def nlp(raw, Y, phi):
    r = render(raw, phi)[..., :3] - Y
    return 0.5 * (r**2).sum((-1, -2, -3)) / SIG**2 + 0.5 * (((raw - M0) / S0) ** 2).sum((-1, -2))

def fit(raw, Y, phi, steps, lr=0.05):
    raw = raw.clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.02 ** (i / steps))
    for _ in range(steps):
        opt.zero_grad(); loss = nlp(raw, Y, phi); loss.sum().backward(); opt.step(); sched.step()
    return raw.detach(), loss.detach()

def information(J):
    """J (V, NPIX, 4, P) -> (P, P)."""
    # >>> SOLUTION
    Jc = J[..., :3, :].reshape(-1, J.shape[-1])
    return Jc.T @ Jc / SIG**2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def variances(H, J):
    """Posterior precision H (P, P), Jacobian J (..., P). Returns (full, diagonal), each of shape (...)."""
    # >>> SOLUTION
    full = ((J @ torch.linalg.inv(H)) * J).sum(-1)
    return full, (J**2 / torch.diagonal(H)).sum(-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def polish(raw, Y, phi, iters=80, tol=1e-2):
    lam, P0_, L = 1e-3, prior_precision(raw.shape[0]), nlp(raw, Y, phi)
    for _ in range(iters):
        J = jacobian(raw, phi)
        r = (Y - render(raw, phi)[..., :3]).reshape(-1)
        g = J[..., :3, :].reshape(-1, raw.numel()).T @ r / SIG**2 - P0_ * (raw - M0).reshape(-1)
        H = information(J) + torch.diag(P0_)
        dec = float(g @ torch.linalg.solve(H, g))
        if dec < tol: break
        for _ in range(12):
            new = raw + torch.linalg.solve(H + lam * torch.diag(torch.diagonal(H)), g).reshape(raw.shape)
            Ln = nlp(new, Y, phi)
            if Ln < L: break
            lam *= 4
        else: break
        raw, L, lam = new, Ln, max(lam / 4, 1e-9)
    return raw, H, dec

# %% [markdown]
# ## B3. When the model is right
#
# Forty scenes of 6 Gaussians drawn from the prior, seen in 4 training views over a 115° arc, with noise $\sigma = 0.03$. The fit starts at the truth, which isolates the question "is the local Gaussian approximation right?" from "did the optimiser find the right mode?". Held-out views lie *between* the training views or on the *far side*. Coverage of nominal 95 % intervals for the noise-free rendered colour and depth.

# %%
def coverage95(err, var, floor=2e-3):
    ok = var.sqrt() > floor                                   # leave out pixels that are black in every plausible scene
    return float((err.abs() < 1.96 * var.sqrt())[ok].double().mean())

torch.manual_seed(531)
tr3 = torch.linspace(-1.0, 1.0, 4)
regions3 = {"between": torch.linspace(-0.8, 0.8, 6), "far side": torch.linspace(1.5, 2 * math.pi - 1.5, 8)}
rows, decs, ratio = [], [], []
for s in range(40):
    truth = M0 + S0 * torch.randn(6, 9)
    Y = render(truth, tr3)[..., :3]; Y = Y + SIG * torch.randn(Y.shape)
    m, H, dec = polish(truth, Y, tr3)
    decs.append(dec); row = []
    for views in regions3.values():
        full, diag = variances(H, jacobian(m, views))
        e = render(m, views) - render(truth, views)
        row += [coverage95(e[..., q], v[..., q]) for v in (full, diag) for q in (slice(0, 3), 3)]
    rows.append(row)
    Dm = torch.diagonal(H) ** -0.5
    lam = torch.linalg.eigvalsh(Dm[:, None] * H * Dm); ratio.append([float(lam[0]), float(lam[-1])])
rows = np.array(rows)
results["b3"] = dict(not_stationary=int((np.array(decs) > 1e-2).sum()), far_from_stationary=int((np.array(decs) > 1).sum()), eig_min=float(np.median([r[0] for r in ratio])), eig_max=float(np.median([r[1] for r in ratio])))
print(f"{results['b3']['not_stationary']} of 40 fits stopped with a Newton decrement above 0.01, {results['b3']['far_from_stationary']} above 1; eigenvalues of the scaled precision, median: smallest {results['b3']['eig_min']:.4f}, largest {results['b3']['eig_max']:.2f}")
k = 0
for reg in regions3:
    for name in ("full", "diagonal"):
        for q in ("colour", "depth"):
            v, se = rows[:, k].mean(), rows[:, k].std(ddof=1) / np.sqrt(len(rows)); k += 1
            results["b3"][f"{reg}|{name}|{q}"] = [float(v), float(se)]
            print(f"{reg:10s}{name:10s}{q:8s} coverage {v:.3f} ± {se:.3f}")

# %% [markdown]
# **Stop and explain.** (i) Why is the standard error computed over scenes and not over pixels? (ii) The diagonal approximation is nearly right for colour between the training views and poor elsewhere. Use the identity of the notes (section 6) to say why.

# %% [markdown] solution
# **Answer.** (i) All pixels of a scene depend on the same fitted parameters, so their errors are not independent. The scene is the independent unit (Week 4.13). (ii) By Result 4 the diagonal variance lies between about 0.004 and 5.8 times the full one (median eigenvalues over the scenes), and which end applies depends on the direction. Colour between the training views depends on nearly the same combinations of parameters that the training images fixed: there the sum over pixels is not understated and the coverage is close to nominal. Depth, and colour from the far side, depend on combinations that the images left open, such as opacity against colour, or position along the line of sight against size. The full matrix knows this; the diagonal treats each parameter as well determined because each one, alone, would be. Sixteen of the forty fits stop above the tolerance, eleven of them with a decrement above 1, because the image jumps when two Gaussians change their depth order, or because the iterations ran out. The coverage of the full matrix is close to nominal all the same, for fits that started at the truth.

# %% [markdown]
# ## B4. Sparsification
#
# Write `sparsification(u, e)`: the mean absolute error of the pixels that remain when the fraction $x = j/n$ with the largest $u$ has been removed ($j = 0, \dots, n - 1$), divided by the mean absolute error of all; and `ause(u, e)`: the mean over $j$ of this curve minus the oracle curve, which removes by $|e|$ itself. The check is a calibrated forecaster with one standard deviation for all cases.

# %%
def sparsification(u, e):
    # >>> SOLUTION
    u, e = np.ravel(u), np.abs(np.ravel(e))
    kept = e[np.argsort(u, kind="stable")]                    # most certain first
    return (np.cumsum(kept) / np.arange(1, len(e) + 1))[::-1] / e.mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ause(u, e):
    # >>> SOLUTION
    return float(np.mean(sparsification(u, e) - sparsification(np.abs(np.ravel(e)), e)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(534)
n = 200_000
sd = np.exp(rng.normal(0, 1.0, n)); e = sd * rng.standard_normal(n); e0 = rng.standard_normal(n)
results["b4"] = dict(calibrated_constant=ause(rng.random(n), e0), calibrated_varying=ause(sd, e), hundredth=ause(sd / 100, e),
                     coverage_calibrated=float((np.abs(e) < 1.96 * sd).mean()), coverage_hundredth=float((np.abs(e) < 1.96 * sd / 100).mean()), random=ause(rng.random(n), e))
r = results["b4"]
print(f"calibrated, same sd everywhere: AUSE {r['calibrated_constant']:.3f}")
print(f"calibrated, sd varies (log-normal, 1.0): AUSE {r['calibrated_varying']:.3f}, coverage {r['coverage_calibrated']:.3f}; random order {r['random']:.3f}")
print(f"the same sd divided by 100: AUSE {r['hundredth']:.3f}, coverage {r['coverage_hundredth']:.3f}")

# %% [markdown]
# ## B5. When the model is wrong
#
# Now the scene is five solid discs with painted surfaces, ray-cast exactly. No set of 16 Gaussians can reproduce them: the model is misspecified, as every splatting model of a real scene is. Nine training views over a 138° arc, $\sigma = 0.03$. Held-out views *between* and on the *far side*. Four scenes; for each:
#
# - an **ensemble** of 10 fits from different random initialisations, standard deviation over members, prediction by the ensemble mean;
# - **Fisher** uncertainty, full and diagonal, around the best of the ten fits after polishing;
# - a **control** that uses no uncertainty at all: pixels are ranked by their rendered brightness. Most of the image is black background, which every method renders correctly, and a dark pixel is probably background.
#
# Errors are against the noise-free truth, so the intervals contain the parameter uncertainty only.

# %%
def solid_scene(rng, n=5):
    c = []
    while len(c) < n:
        r, p = rng.uniform(0.14, 0.32), rng.uniform(-1, 1, 2)
        if np.hypot(*p) + r < 1.15 and all(np.hypot(*(p - q[:2])) > r + q[2] + 0.05 for q in c): c.append(np.array([*p, r]))
    return dict(c=np.array(c), a=rng.uniform(0.15, 0.95, (n, 3)), b=rng.uniform(0.15, 0.95, (n, 3)), ph=rng.uniform(0, 2 * np.pi, n))

def raycast(sc, phi, sub=6):
    """Exact image (V, NPIX, 4) of opaque discs; every pixel is the mean of `sub` rays."""
    out, uu = np.zeros((len(phi), NPIX, 4)), (np.arange(NPIX * sub) + 0.5) / (NPIX * sub) * 2 * HALF - HALF
    for v, p in enumerate(np.asarray(phi)):
        f = -np.array([np.cos(p), np.sin(p)]); cam = -RAD * f
        d = f + uu[:, None] * np.array([-np.sin(p), np.cos(p)])
        A, best, col = (d**2).sum(1), np.full(len(uu), FAR), np.zeros((len(uu), 3))
        for k, (x, y, R) in enumerate(sc["c"]):
            q = cam - [x, y]; B = d @ q; disc = B**2 - A * (q @ q - R * R)
            t = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / A, np.inf); hit = t < best
            nrm = q + t[hit, None] * d[hit]
            m = 0.5 + 0.5 * np.sin(2 * np.arctan2(nrm[:, 1], nrm[:, 0]) + sc["ph"][k])
            best[hit] = t[hit]; col[hit] = sc["a"][k] * m[:, None] + sc["b"][k] * (1 - m[:, None])
        out[v, :, :3] = col.reshape(NPIX, sub, 3).mean(1); out[v, :, 3] = best.reshape(NPIX, sub).mean(1)
    return torch.tensor(out)

torch.manual_seed(535)
K5, MEMBERS = 16, 10
tr5 = torch.linspace(-1.2, 1.2, 9)
regions5 = {"between": torch.linspace(-1.05, 1.05, 8), "far side": torch.linspace(1.6, 2 * math.pi - 1.6, 10)}
store, misfit, decs5, gammas = [], [], [], []
for s in range(4):
    sc = solid_scene(np.random.default_rng(5350 + s))
    Y = raycast(sc, tr5)[..., :3]; Y = Y + SIG * torch.randn(Y.shape)
    members, loss = fit(M0 + S0 * torch.randn(MEMBERS, K5, 9), Y, tr5, 1000)
    m, H, dec = polish(members[int(loss.argmin())], Y, tr5)
    misfit.append(float(((render(m, tr5)[..., :3] - Y) ** 2).mean() ** 0.5)); decs5.append(dec)
    gammas.append(float(torch.trace(information(jacobian(m, tr5)) @ torch.linalg.inv(H))))
    for reg, views in regions5.items():
        Yt, best, ens = raycast(sc, views), render(m, views), render(members, views)
        full, diag = variances(H, jacobian(m, views))
        pick = {"Fisher, full": (best, full), "Fisher, diagonal": (best, diag), "ensemble": (ens.mean(0), ens.var(0, correction=1)),
                "control": (best, best[..., :3].mean(-1, keepdim=True).expand(best.shape) ** 2)}
        for name, (pred, var) in pick.items():
            store.append(dict(scene=s, region=reg, method=name, err=(pred - Yt).numpy(), sd=var.clamp(min=0).sqrt().numpy()))

def table(store, scale=None):
    """Mean over scenes of rmse, mean sd, coverage and AUSE, per region, method and quantity."""
    out = {}
    for reg in regions5:
        for name in ("Fisher, full", "Fisher, diagonal", "ensemble", "control"):
            for q, sl in (("colour", slice(0, 3)), ("depth", slice(3, 4))):
                per = []
                for r in store:
                    if r["region"] == reg and r["method"] == name:
                        e, sd = r["err"][..., sl], r["sd"][..., sl] * (1 if scale is None else scale[(r["scene"], name, q)])
                        ok = sd > 2e-3
                        per.append([np.sqrt((e**2).mean()), np.sqrt((sd**2).mean()), (np.abs(e) < 1.96 * sd)[ok].mean(), ause(sd, e), ause(np.random.default_rng(0).random(e.shape), e)])
                out[f"{reg}|{name}|{q}"] = dict(zip(("rmse", "sd", "coverage", "ause", "ause_random"), map(float, np.mean(per, axis=0))))
    return out

tab = table(store)
results["b5"] = dict(misfit=float(np.mean(misfit)), decrements=decs5, gamma=float(np.mean(gammas)), n_par=K5 * 9, table=tab)
print(f"rms residual at the training pixels {np.mean(misfit):.3f} against a noise of {SIG}; determined parameters {np.mean(gammas):.0f} of {K5 * 9}; Newton decrements {np.round(decs5, 2)}")
print(f"{'':36s}{'rmse':>8s}{'mean sd':>9s}{'coverage':>10s}{'AUSE':>8s}{'AUSE random':>13s}")
for k, r in tab.items():
    hide = k.split("|")[1] == "control"
    print(f"{k:36s}{r['rmse']:8.3f}" + (f"{'–':>9s}{'–':>10s}" if hide else f"{r['sd']:9.3f}{r['coverage']:10.2f}") + f"{r['ause']:8.3f}{r['ause_random']:13.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a, reg in zip(ax, regions5):
    for name, c in (("Fisher, full", "C0"), ("Fisher, diagonal", "C1"), ("ensemble", "C2"), ("control", "0.6")):
        curves = [sparsification(r["sd"][..., 3], r["err"][..., 3]) for r in store if r["region"] == reg and r["method"] == name]
        a.plot(np.linspace(0, 1, len(curves[0])), np.mean(curves, axis=0), color=c, label=name)
    curves = [sparsification(np.abs(r["err"][..., 3]), r["err"][..., 3]) for r in store if r["region"] == reg and r["method"] == "Fisher, full"]
    a.plot(np.linspace(0, 1, len(curves[0])), np.mean(curves, axis=0), "k:", label="oracle (Fisher's errors)")
    a.axhline(1, color="0.85", lw=1); a.set_title(f"depth, views {reg}"); a.set_xlabel("fraction of pixels removed")
ax[0].set_ylabel("remaining error / full error"); ax[0].legend(fontsize=8)
plt.show()

# %% [markdown]
# **Repair one number.** Fit a single factor per scene, method and quantity on the views *between* (`ev.fit_sigma_scale`, even-numbered views) and apply it to the odd-numbered views between and to the far side.

# %%
cal, held, scale = {}, [], {}
for r in store:
    if r["method"] == "control": held.append(r); continue
    if r["region"] == "between":
        for q, sl in (("colour", slice(0, 3)), ("depth", slice(3, 4))):
            e, sd = r["err"][::2, :, sl], r["sd"][::2, :, sl]; ok = sd > 2e-3
            scale[(r["scene"], r["method"], q)] = ev.fit_sigma_scale(np.zeros(ok.sum()), sd[ok], e[ok])
        held.append({**r, "err": r["err"][1::2], "sd": r["sd"][1::2]})
    else: held.append(r)
for r in store:
    if r["method"] == "control": scale[(r["scene"], "control", "colour")] = scale[(r["scene"], "control", "depth")] = 1.0
before, after = table(held), table(held, scale)
results["b5_scaled"] = {k: dict(before=before[k]["coverage"], after=after[k]["coverage"], ause_before=before[k]["ause"], ause_after=after[k]["ause"],
                                factor=float(np.mean([scale[(s, *k.split("|")[1:])] for s in range(4)]))) for k in after if "control" not in k}
print(f"{'':36s}{'factor':>8s}{'before':>8s}{'after':>8s}{'AUSE before':>13s}{'after':>8s}")
for k, r in results["b5_scaled"].items():
    print(f"{k:36s}{r['factor']:8.1f}{r['before']:8.2f}{r['after']:8.2f}{r['ause_before']:13.3f}{r['ause_after']:8.3f}")

# %% [markdown]
# **Stop and explain.** (i) Which method would you choose from the AUSE column, and which from the coverage column? (ii) Why are the Fisher intervals so narrow here when they were right in B3? (iii) What did the single factor repair, and what not?

# %% [markdown] solution
# **Answer.** (i) By AUSE, Fisher: it orders the pixels better than the ensemble in every row. By coverage, the ensemble, and it is not good either (0.61 to 0.81). AUSE is normalised by each method's own error, so it also does not show that the ensemble mean has the smaller error in every row. Part of every low AUSE is the black background: ranking by brightness, with no uncertainty at all, covers 65 % to 88 % of the distance from random to Fisher. (ii) In B3 the renderer was right, so the residuals were noise, and noise averages out over the pixels. Here the rms residual is twice the noise, and the excess is misfit. It does not average out, and it is not in $H$, which contains the assumed $\sigma$ and no residual. The Fisher width also describes one mode, while the ten fits end in different ones. (iii) The factor (7 to 15 for Fisher, 2 to 3 for the ensemble) brings the average coverage near or above the nominal value between the views, and most of the way on the far side (0.83 to 0.97). It leaves the order, hence AUSE, exactly as it was. It is one number for all pixels, so it cannot tell where the misfit is. And it was fitted with the noise-free truth in hand; on a real scene it needs held-out images, and for depth a reference.

# %% [markdown]
# ## C. Reproduction: choosing views by Fisher information
#
# Jiang, Lei & Daniilidis (*FisherRF*) choose the next view by the expected information gain of its pixels about the scene parameters, computed from the Fisher information, and report better held-out images than with randomly chosen views. **The claim tested here:** with the same number of views, views chosen by Fisher information give a lower held-out colour error than random ones.
#
# Small setting: 12 new solid scenes, 24 candidate views on the full circle, start from two neighbouring views, add three, refitting after each. Strategies: random (two independent draws, averaged), **diagonal** (the trace criterion $\tfrac12\mathrm{tr}(H_\text{new}H^{-1})$ with the diagonal of $H$, close to the paper's), **full** ($\tfrac12\ln\lvert I + H^{-1}H_\text{new}\rvert$), and **farthest**, a control added here: the candidate with the largest angular distance to the views already chosen, which needs no model. Primary outcome, fixed before the run: colour error over 24 other views with five views, as a difference from random, paired by scene.
#
# Write the two gains.

# %%
def gain_diagonal(H, Hnew):
    """H (P, P) posterior precision, Hnew (M, P, P) information of M candidate views -> (M,)."""
    # >>> SOLUTION
    return 0.5 * (torch.diagonal(Hnew, dim1=1, dim2=2) / torch.diagonal(H)).sum(-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def gain_full(H, Hnew):
    # >>> SOLUTION
    return 0.5 * (torch.linalg.slogdet(H + Hnew)[1] - torch.linalg.slogdet(H)[1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

torch.manual_seed(536); rng = np.random.default_rng(536)
NS, NV, SEED_C = 12, 24, 5360
STRAT = ["random", "random", "farthest", "diagonal", "full"]; R = len(STRAT)
cand = torch.arange(NV) * 2 * math.pi / NV; dense = cand + math.pi / NV
scenes = [solid_scene(np.random.default_rng(SEED_C + s)) for s in range(NS)]
Yc = torch.stack([raycast(s, cand)[..., :3] for s in scenes]); Yc = Yc + SIG * torch.randn(Yc.shape)
Yd = torch.stack([raycast(s, dense) for s in scenes]).repeat_interleave(R, 0)
apart = lambda i, j: min((i - j) % NV, (j - i) % NV)

raw, _ = fit(M0 + S0 * torch.randn(NS, K5, 9), Yc[:, [0, 2]], cand[[0, 2]], 800)
raw, chosen, err = raw.repeat_interleave(R, 0), [[0, 2] for _ in range(NS * R)], []
def errors(raw):
    e = render(raw, dense) - Yd
    return np.stack([(e[..., :3] ** 2).mean((-1, -2, -3)).sqrt().numpy(), (e[..., 3] ** 2).mean((-1, -2)).sqrt().numpy()])
err.append(errors(raw))
for _ in range(3):
    for i in range(NS * R):
        free = [j for j in range(NV) if j not in chosen[i]]
        if STRAT[i % R] == "random": j = rng.choice(free)
        elif STRAT[i % R] == "farthest":
            d = [min(apart(j, u) for u in chosen[i]) for j in free]; j = rng.choice([j for j, x in zip(free, d) if x == max(d)])
        else:
            Jc = jacobian(raw[i], cand)[..., :3, :].flatten(1, 2)
            Hv = Jc.transpose(1, 2) @ Jc / SIG**2
            H = Hv[chosen[i]].sum(0) + torch.diag(prior_precision(K5))
            j = free[int((gain_diagonal if STRAT[i % R] == "diagonal" else gain_full)(H, Hv[free]).argmax())]
        chosen[i].append(int(j))
    ix = torch.tensor(chosen)
    raw, _ = fit(raw, Yc[torch.arange(NS).repeat_interleave(R)[:, None], ix], cand[ix], 400, lr=0.03)
    err.append(errors(raw))
err = np.stack(err).reshape(4, 2, NS, R)
err = {"random": err[..., :2].mean(-1), "farthest": err[..., 2], "diagonal": err[..., 3], "full": err[..., 4]}       # each (views, quantity, scene)
results["c"] = {}
for q, name in enumerate(("colour", "depth")):
    print(f"\n{name} error over 24 held-out views, mean of {NS} scenes\n{'views':>6s}" + "".join(f"{k:>10s}" for k in err))
    for v in range(4): print(f"{v + 2:6d}" + "".join(f"{err[k][v, q].mean():10.3f}" for k in err))
    res = dict(mean5={k: float(err[k][3, q].mean()) for k in err}, diff={}, wins={})
    for a, b in (("farthest", "random"), ("diagonal", "random"), ("full", "random"), ("diagonal", "farthest"), ("full", "farthest")):
        d = err[a][3, q] - err[b][3, q]
        res["diff"][f"{a}-{b}"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(NS))]; res["wins"][f"{a}-{b}"] = int((d < 0).sum())
        print(f"   five views, {a} minus {b}: {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(NS):.4f} (standard error over scenes), lower in {(d < 0).sum()} of {NS}")
    results["c"][name] = res

# %% [markdown]
# **Stop and explain.** (i) Is the claim reproduced? Write the sentence you would defend. (ii) What does the control *farthest* add to the reading? (iii) Name two ways in which this setting differs from the paper's that could change the answer.

# %% [markdown] solution
# **Answer.** (i) Not from these 12 scenes. The differences from random have the claimed sign for colour and are no larger than about one standard error. The experiment is too small: with this scatter an effect of 0.01 needs roughly a hundred scenes for a power of 80 %. The author therefore ran the same code once with 60 other scenes (`solutions/author_run_c.json`; several minutes). The number of scenes and the outcome were fixed beforehand. A pilot on 12 further scenes, used to choose the design, had shown the same sign and is not counted. There the diagonal criterion lowers the colour error from 0.175 to 0.163, a difference of $-0.0116 \pm 0.0035$, lower in 40 of 60 scenes, and the full criterion gives $-0.0108 \pm 0.0034$. For depth the differences are not resolved ($-0.018 \pm 0.023$). The sentence to defend: "in this flatland setting, five views chosen by Fisher information give a colour error about 7 % lower than five random ones, averaged over scenes." (ii) The control, which looks at no image and no model, does as well: $-0.0127 \pm 0.0031$ against random, and the diagonal criterion differs from it by $+0.0011 \pm 0.0037$. So what is reproduced is that spreading the views is better than drawing them at random. That the *Fisher information* is what helps is not shown here. Against objects on a full circle of candidates, spreading out is a strong strategy; the information criterion should have its advantage where geometry alone is a poor guide (occlusion, uneven detail, restricted poses). (iii) For example: a flat world with one-row images and 24 candidates on a circle; 144 parameters and not millions; refitting for 400 steps from the last state; 16 Gaussians that cannot represent the scene, so that misfit and not noise limits the error; the paper's measures (PSNR, SSIM, LPIPS) against an rms error.

# %% [markdown]
# ## Outside this lab
#
# In three dimensions the same quantities come from a splatting library with a GPU rasteriser (for example `gsplat` or the code released with *FisherRF*). The Jacobian is then never formed: the diagonal of $J^\top J$ is accumulated from per-pixel gradients, and $\mathbf v^\top H^{-1}\mathbf v$ with the full matrix is out of reach. Nothing of that kind was run here, and no code for it is given because none was tested.

# %%
save_results(results)
