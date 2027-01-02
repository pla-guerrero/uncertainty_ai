# %% [markdown]
# # Lab 4.4 — Concept-based and interpretable-by-design models
#
# **Practice, 6.5 h (P1 + P2).** Suggested split: A1 (concept vectors, TCAV, Captum) 1.5 h, A2 (the significance test) 1.25 h, A3 (leakage in closed form) 0.5 h, A4–A5 (bottleneck, leakage test) 1.5 h, A6 (intervention curve) 1 h, A7 (the retrieval as a bottleneck) 0.25 h, A8 (prototypes) 0.5 h.
#
# Everything here is synthetic. The tiles and the canopy spectra come from teaching generators with assumed coefficients, not from a radiative-transfer model. Because the generator is known, "does this concept matter to the network?" can be answered by changing the concept in the scene, and the explanation can be compared with that answer.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.4` marks it.
#
# The library comparison needs `pip install captum`. Without it, that one cell is skipped.

# %%
import itertools
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage, optimize, stats
from sklearn.linear_model import LinearRegression

from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.manual_seed(44)
rng = np.random.default_rng(44)
np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A0. Tiles with three concepts, and a small CNN (given)
#
# A tile is $3 \times 16 \times 16$ (red, green, NIR). The class is *row crop* (1) or *meadow* (0).
#
# | Concept | In the scene | Relation to the class |
# |---|---|---|
# | `rows` | vertical stripes | defines the class |
# | `dry` | the whole tile is redder and darker in the NIR | 20 % of row crops, 80 % of meadows: correlated, not defining |
# | `shade` | a dark $6 \times 6$ patch | independent of the class |
#
# The random pool for the concept classifiers contains every concept in half of the tiles.

# %%
SIDE = 16

def latents(n, rng, y=None, p_same=0.8):
    """Scene parameters. `dry` differs from `rows` with probability p_same."""
    y = rng.integers(0, 2, n) if y is None else np.full(n, y)
    dry = np.where(rng.random(n) < p_same, 1 - y, y)
    return dict(rows=y.copy(), dry=dry, shade=rng.integers(0, 2, n), phase=rng.integers(0, 4, n), amp=rng.uniform(.05, .12, n),
                pos=rng.integers(0, SIDE - 6, (n, 2)), seed=rng.integers(0, 2**31, n)), y

def render(z):
    n = len(z["rows"])
    X = np.zeros((n, 3, SIDE, SIDE), np.float32)
    for i in range(n):
        r = np.random.default_rng(z["seed"][i])
        f = ndimage.gaussian_filter(r.standard_normal((SIDE, SIDE)), 2, mode="wrap")
        t = np.array([.12, .25, .50])[:, None, None] + .03 * f / f.std() * np.array([.5, .7, 1.5])[:, None, None]
        if z["dry"][i]:
            t = t + np.array([.06, .03, -.05])[:, None, None]
        if z["rows"][i]:
            wave = np.where((np.arange(SIDE) + z["phase"][i]) % 4 < 2, 1, -1)
            t = t + z["amp"][i] * wave[None, None, :] * np.array([-.5, .2, 1.])[:, None, None]
        if z["shade"][i]:
            a, b = z["pos"][i]
            t[:, a:a + 6, b:b + 6] *= .35
        X[i] = t + .02 * r.standard_normal((3, SIDE, SIDE))
    return X

class Net(nn.Module):
    """features: tile -> 64 activations (the layer we explain); head: activations -> two logits."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64, 24), nn.Softplus(beta=5), nn.Linear(24, 2))

    def forward(self, x):
        return self.head(self.features((x - .3) * 5))

z, y = latents(3000, rng)
Xt, yt = torch.tensor(render(z)), torch.tensor(y)
net = Net()
opt = torch.optim.Adam(net.parameters(), 3e-3)
for epoch in range(12):
    for b in torch.randperm(3000).split(64):
        opt.zero_grad()
        nn.functional.cross_entropy(net(Xt[b]), yt[b]).backward()
        opt.step()

def act(X):
    with torch.no_grad():
        return net.features((torch.tensor(X) - .3) * 5).numpy().astype(float)

def head_logit(A):
    """Logit difference h = row crop minus meadow, from activations (n, 64)."""
    with torch.no_grad():
        l = net.head(torch.tensor(A, dtype=torch.float32)).numpy()
    return (l[:, 1] - l[:, 0]).astype(float)

z_te, y_te = latents(1000, rng)
acc = float(((head_logit(act(render(z_te))) > 0) == y_te).mean())
pool = act(render(latents(4000, rng, p_same=.5)[0]))          # random tiles
z_row = latents(200, rng, y=1)[0]                             # the class-1 tiles to explain
A_row = act(render(z_row))

def concept_set(name, n, rng):
    z = latents(n, rng, p_same=.5)[0]
    z[name][:] = 1
    return act(render(z))

CONCEPTS = ("rows", "dry", "shade")
results["a0"] = dict(accuracy=acc, logit_mean=float(head_logit(A_row).mean()), logit_sd=float(head_logit(A_row).std()))
print(f"test accuracy {acc:.3f}; logit difference of the row-crop tiles {results['a0']['logit_mean']:.1f} +- {results['a0']['logit_sd']:.1f}")
fig, axs = plt.subplots(1, 4, figsize=(8, 2.2))
for ax, (title, on) in zip(axs, (("none", ()), ("rows", ("rows",)), ("dry", ("dry",)), ("shade", ("shade",)))):
    zz = {k: v[:1].copy() for k, v in z_row.items()}
    for c in CONCEPTS:
        zz[c][:] = c in on
    ax.imshow(np.clip(render(zz)[0][[2, 0, 1]].transpose(1, 2, 0) * 1.5, 0, 1))
    ax.set_title(title)
    ax.axis("off")
plt.show()

# %% [markdown]
# ## A1. Concept vectors and the directional derivative
#
# Write three functions.
#
# - `grad_h(A)`: the gradient of the logit difference with respect to the activations, one row per tile (use `torch.autograd.grad`).
# - `cav_filter(P, N)`: unit normal of a linear classifier between concept activations `P` and random activations `N`. Use the closed form of regularised linear discriminant analysis, $\mathbf w \propto (\hat\Sigma + \kappa\,\tfrac{\mathrm{tr}\hat\Sigma}{m}I)^{-1}(\bar{\mathbf a}_P - \bar{\mathbf a}_N)$ with the pooled within-set covariance $\hat\Sigma$.
# - `cav_pattern(P, N)`: the unit vector along $\bar{\mathbf a}_P - \bar{\mathbf a}_N$.
#
# Then check the directional derivative against a finite difference, and compare three quantities for each concept: the TCAV score with each vector, and the **generator effect**: the mean change of the logit when the concept is switched from absent to present in the same 200 scenes.

# %%
def grad_h(A):
    # >>> SOLUTION
    A = torch.tensor(A, dtype=torch.float32, requires_grad=True)
    l = net.head(A)
    return torch.autograd.grad((l[:, 1] - l[:, 0]).sum(), A)[0].numpy().astype(float)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cav_filter(P, N, kappa=.1):
    # >>> SOLUTION
    Z = np.concatenate([P - P.mean(0), N - N.mean(0)])
    C = Z.T @ Z / len(Z)
    w = np.linalg.solve(C + kappa * np.trace(C) / len(C) * np.eye(len(C)), P.mean(0) - N.mean(0))
    return w / np.linalg.norm(w)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cav_pattern(P, N):
    # >>> SOLUTION
    w = P.mean(0) - N.mean(0)
    return w / np.linalg.norm(w)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def tcav(G, v):
    """Fraction of tiles whose directional derivative along v is positive."""
    # >>> SOLUTION
    return float((G @ v > 0).mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def generator_effect(name):
    out = []
    for value in (1, 0):
        zz = {k: v.copy() for k, v in z_row.items()}
        zz[name][:] = value
        out.append(head_logit(act(render(zz))))
    return out[0] - out[1]

def draw(n, rng):
    return pool[rng.choice(len(pool), n, replace=False)]

G = grad_h(A_row)
SET = 100
P_con = {c: concept_set(c, SET, rng) for c in CONCEPTS}
v = cav_filter(P_con["rows"], draw(SET, rng))
with torch.no_grad():
    hd = net.head.double()
    hh = lambda A: (lambda l: (l[:, 1] - l[:, 0]).numpy())(hd(torch.tensor(A)))
    fd = (hh(A_row + 1e-5 * v) - hh(A_row - 1e-5 * v)) / 2e-5
    net.head.float()
results["a1"] = dict(fd_error=float(np.abs(fd - G @ v).max()), align=float(np.linalg.norm(G.mean(0)) / np.linalg.norm(G, axis=1).mean()))
print(f"largest |finite difference - gradient . v| = {results['a1']['fd_error']:.1e}; |mean gradient| / mean |gradient| = {results['a1']['align']:.3f}\n")
print("concept   accuracy of CAV   TCAV filter   TCAV pattern   generator effect on the logit (mean, sd over tiles)")
for c in CONCEPTS:
    Ps, Ns = [concept_set(c, SET, rng) for _ in range(20)], [draw(SET, rng) for _ in range(20)]
    tf = [tcav(G, cav_filter(p, n)) for p, n in zip(Ps, Ns)]
    tp = [tcav(G, cav_pattern(p, n)) for p, n in zip(Ps, Ns)]
    w = cav_filter(Ps[0], Ns[0])
    thr = (Ps[0].mean(0) + Ns[0].mean(0)) @ w / 2
    acc_c = ((Ps[1] @ w > thr).mean() + (concept_set(c, 400, rng) @ w > thr).mean()) / 2
    spec = float((draw(400, rng) @ w < thr).mean())
    e = generator_effect(c)
    results["a1"][c] = dict(filter=float(np.mean(tf)), pattern=float(np.mean(tp)), effect=float(e.mean()), effect_sd=float(e.std()),
                            hit=float(acc_c), spec=spec)
    print(f"{c:8s}  {acc_c:.2f} / {spec:.2f}       {np.mean(tf):.2f}          {np.mean(tp):.2f}           {e.mean():+.1f}  {e.std():.1f}")

# %% [markdown]
# The two numbers in the accuracy column are the hit rate on new concept tiles and the rejection rate on random tiles. Half of the random tiles contain the concept, so an ideal classifier would reject half of them.
#
# **Does the score survive a change of units?** Rescale the activations, $\mathbf a' = T\mathbf a$ with a diagonal $T$, and let the head undo it, $h'(\mathbf a') = h(T^{-1}\mathbf a')$. The network computes the same function. Predict what happens to both directional derivatives (notes, section 3), then run the cell. It uses `kappa=1e-6` and large sets so that the regulariser plays no role.

# %%
T = np.exp(rng.standard_normal(64))
results["a1"]["units"] = {}
for c in CONCEPTS:
    P, N = concept_set(c, 800, rng), draw(800, rng)
    row = {}
    for name, f in (("filter", lambda P, N: cav_filter(P, N, 1e-6)), ("pattern", cav_pattern)):
        # >>> SOLUTION
        row[name] = [tcav(G, f(P, N)), tcav(G / T, f(P * T, N * T))]      # the gradient transforms with the inverse
        # === STUB
        #| row[name] = None  # TODO: [score in the old units, score in the new units]
        # <<< END
    results["a1"]["units"][c] = row
    print(f"{c:6s} filter {row['filter'][0]:.2f} -> {row['filter'][1]:.2f}    pattern {row['pattern'][0]:.2f} -> {row['pattern'][1]:.2f}")

# %% [markdown]
# **Library.** The same with Captum. `captum.concept.TCAV` takes a classifier object; here it receives the closed-form filter, so the numbers must agree with yours, and then a logistic regression, which is closer to what practitioners use.

# %%
try:
    from captum.concept import TCAV, Classifier, Concept
    HAVE = True
except ImportError:
    HAVE = False
    print("captum not installed: cell skipped")

if HAVE:
    from sklearn.linear_model import LogisticRegression

    class Wrapped(Classifier):
        def __init__(self, kind):
            self.kind = kind

        def train_and_eval(self, dataloader, **kw):
            A, L = [], []
            for a, l in dataloader:
                A.append(a)
                L.append(l)
            A, L = torch.cat(A).numpy().astype(float), torch.cat(L).numpy()
            self.c = [int(k) for k in np.unique(L)]
            P, N = A[L == self.c[0]], A[L == self.c[1]]
            if self.kind == "filter":
                w = cav_filter(P, N)
            else:
                w = LogisticRegression(max_iter=1000).fit(A, L == self.c[0]).coef_[0]
            self.w = torch.tensor(np.stack([w, -w]), dtype=torch.float32)
            return {"accs": torch.tensor(0.)}

        def weights(self):
            return self.w

        def classes(self):
            return self.c

    class Diff(nn.Module):
        """One output: the logit difference."""
        def __init__(self):
            super().__init__()
            self.features, self.head = net.features, net.head

        def forward(self, x):
            l = self.head(self.features((x - .3) * 5))
            return l[:, 1:] - l[:, :1]

    def tiles_of(name, n, rng):
        zz = latents(n, rng, p_same=.5)[0]
        if name != "random":
            zz[name][:] = 1
        return render(zz)

    crng = np.random.default_rng(7)
    tiles = {c: tiles_of(c, SET, crng) for c in (*CONCEPTS, "random")}
    concepts = {c: Concept(i, c, torch.utils.data.DataLoader(torch.tensor(t), batch_size=SET)) for i, (c, t) in enumerate(tiles.items())}
    results["captum"] = {}
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
        warnings.simplefilter("ignore")
        for kind in ("filter", "logistic"):
            lib = TCAV(Diff(), ["features"], classifier=Wrapped(kind), save_path=f"{tmp}/{kind}")
            out = lib.interpret(torch.tensor(render(z_row)), [[concepts[c], concepts["random"]] for c in CONCEPTS], target=0)
            results["captum"][kind] = {c: float(o["features"]["sign_count"][0]) for c, o in zip(CONCEPTS, out.values())}
    mine = {c: tcav(G, cav_filter(act(tiles[c]), act(tiles["random"]))) for c in CONCEPTS}
    results["captum"]["mine"] = mine
    print("yours            ", mine)
    print("captum, filter   ", results["captum"]["filter"])
    print("captum, logistic ", results["captum"]["logistic"])

# %% [markdown]
# **Stop and explain.** For `dry`, compare the sign that the filter score suggests with the generator effect. What does the filter respond to that the pattern does not? Which of the two would you report, and what would you report besides it?

# %% [markdown] solution
# **Answer.** The network lowers the row-crop logit when a tile becomes dry ($-3.3$ on average; it learned the correlation with meadow), but the filter score is 1.00, "dryness raises the row-crop logit for every tile", and a logistic regression in Captum gives the same. The pattern score is 0.24 on average over the sets: for most of them the sign is right. The filter is built to *separate* concept tiles from random tiles. It can put weight on activations that carry no information about dryness but help to cancel other variation, such as rows and shade, and the head's gradient has components along those activations. The pattern is the average displacement of the activations when dryness is present, which is the question that was meant. The change of units makes the same point: the network is unchanged, the pattern score is unchanged, and the filter score for `dry` goes from 0.00 to 1.00 (it was 0.00 in the old units because this cell uses almost no regularisation, which is one more choice the filter depends on). Report the pattern-based derivative with its size in logit units, and, whenever the concept can be switched in the input, the measured effect.

# %% [markdown]
# ## A2. The significance test, on concepts that mean nothing
#
# The usual procedure: keep the concept set, draw $R$ random counter-sets, compute $R$ scores, and test their mean against 0.5 with a one-sample $t$-test.
#
# 1. Write `scores(P, R, rng)`: $R$ filter scores of the fixed set `P`.
# 2. Take 300 "concepts" that are random draws of 100 tiles from the pool. None means anything. How often is $p < 0.05$, for $R = 5, 20, 50$?
# 3. Estimate the intraclass correlation $\rho$ of the scores (one-way random effects: between-set variance over total), and compare the rejection rate with the prediction of notes section 5, $2P(t_{R-1} > t_\text{crit}/\sqrt\kappa)$ with $\kappa = 1 + R\rho/(1 - \rho)$.

# %%
def scores(P, R, rng):
    # >>> SOLUTION
    return np.array([tcav(G, cav_filter(P, draw(len(P), rng))) for _ in range(R)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def naive_p(T):
    """Two-sided one-sample t-test against 0.5; identical scores count as p = 0 unless they equal 0.5."""
    s = T.std(ddof=1)
    if s < 1e-12:
        return float(T[0] == .5)
    return float(2 * stats.t.sf(abs(T.mean() - .5) / (s / len(T)**.5), len(T) - 1))

def intraclass(Ts):
    """Ts: (sets, runs). Returns rho."""
    # >>> SOLUTION
    within = Ts.var(1, ddof=1).mean()
    between = Ts.mean(1).var(ddof=1) - within / Ts.shape[1]
    return float(between / (between + within))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def predicted_size(rho, R, alpha=.05):
    # >>> SOLUTION
    kappa = 1 + R * rho / (1 - rho)
    return float(2 * stats.t.sf(stats.t.ppf(1 - alpha / 2, R - 1) / kappa**.5, R - 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

nrng = np.random.default_rng(100)
null_sets = [draw(SET, nrng) for _ in range(300)]
Ts = np.array([scores(P, 50, nrng) for P in null_sets])
rho = intraclass(Ts)
results["a2"] = dict(rho=rho, mean=float(Ts.mean()), sd=float(Ts.std()), extreme=float(((Ts == 0) | (Ts == 1)).mean()), rejection={}, predicted={})
print(f"scores of meaningless concepts: mean {Ts.mean():.3f}, sd {Ts.std():.3f}, exactly 0 or 1 in {results['a2']['extreme']:.2f} of runs; rho = {rho:.3f}")
for R in (5, 20, 50):
    results["a2"]["rejection"][str(R)] = float(np.mean([naive_p(T[:R]) < .05 for T in Ts]))
    results["a2"]["predicted"][str(R)] = predicted_size(rho, R)
    print(f"R = {R:2d}: declared significant {results['a2']['rejection'][str(R)]:.2f}   predicted {results['a2']['predicted'][str(R)]:.2f}   nominal 0.05")

# %% [markdown]
# **A test with the right reference.** Treat the concept as one draw. Compute a statistic for the concept, averaged over $R$ counter-sets; compute the *same* statistic for $B$ random sets of the same size; the p-value is $(1 + \#\{b: s_b \ge s_C\})/(B + 1)$.
#
# Use two statistics: $|\bar T - 0.5|$, and the magnitude $|\bar M|$, where $M = \frac1n\sum_i\nabla h(\mathbf a_i)^\top(\bar{\mathbf a}_P - \bar{\mathbf a}_N)$ is the mean first-order change of the logit along the concept displacement. Check the false-positive rate on 300 fresh random sets, then test the three concepts.

# %%
def magnitude(P, N):
    # >>> SOLUTION
    return float(G.mean(0) @ (P.mean(0) - N.mean(0)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def rank_p(s, ref):
    # >>> SOLUTION
    return float((1 + np.sum(np.asarray(ref) >= s)) / (len(ref) + 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def both(P, rng, R=20):
    T, M = [], []
    for _ in range(R):
        N = draw(len(P), rng)
        T.append(tcav(G, cav_filter(P, N)))
        M.append(magnitude(P, N))
    return abs(np.mean(T) - .5), abs(np.mean(M)), np.mean(M)

ref = np.array([both(P, nrng) for P in null_sets])
fresh = np.array([both(draw(SET, nrng), nrng) for _ in range(300)])
results["a2"]["rank_rejection"] = {k: float(np.mean([rank_p(s, ref[:, j]) < .05 for s in fresh[:, j]])) for j, k in enumerate(("score", "magnitude"))}
results["a2"]["p_floor_score"] = rank_p(.5, ref[:, 0])
results["a2"]["null_magnitude_sd"] = float(ref[:, 2].std())
print(f"rank test on fresh random sets: {results['a2']['rank_rejection']}; smallest p the score can reach: {results['a2']['p_floor_score']:.3f}")
print(f"standard deviation of the magnitude over random sets: {results['a2']['null_magnitude_sd']:.2f}")
print("\nconcept   naive p     rank p, score   rank p, magnitude   magnitude   generator effect")
for c in CONCEPTS:
    T = scores(P_con[c], 20, nrng)
    s = both(P_con[c], nrng)
    results["a2"][c] = dict(naive=naive_p(T), rank_score=rank_p(s[0], ref[:, 0]), rank_magnitude=rank_p(s[1], ref[:, 1]), magnitude=float(s[2]))
    r = results["a2"][c]
    print(f"{c:8s}  {r['naive']:.1e}     {r['rank_score']:.3f}           {r['rank_magnitude']:.3f}              {r['magnitude']:+6.2f}      {results['a1'][c]['effect']:+6.1f}")

# %% [markdown]
# **Stop and explain.** Why does raising $R$ make the false-positive rate worse? Why can the TCAV score not reach a small p-value in the rank test, even for the concept that defines the class? What does a small rank p-value still not show?

# %% [markdown] solution
# **Answer.** The $R$ scores share the concept set. Averaging removes the scatter from the counter-sets and leaves the displacement of this particular set, whose expected score is not 0.5; with more runs the standard error shrinks around the wrong centre, and the rejection rate rises with $R$. The prediction assumes normal scores. Here 88 % of them are exactly 0 or 1, and the agreement is rough at $R = 5$ (0.38 against 0.25) and good at $R = 50$.
#
# The head is close to linear on these tiles (the gradients are nearly parallel), so almost any direction, meaningful or not, has the same sign of derivative for all tiles. A concept cannot be more extreme than 1, and 9 % of the random sets are there too: with this layer the score can never be significant at 5 % in a valid test. The magnitude keeps the size, and the defining concept stands out ($p = 0.003$, the smallest value 300 reference sets allow).
#
# `dry` has a real effect in the generator and $p = 0.14$; `shade` has one of $-2.1$ with a large scatter between tiles and $p = 0.94$. Absence of significance is not absence of effect: a set of 100 tiles is a noisy estimate of the displacement, and a first-order average misses effects that differ in sign between tiles. (The magnitude is measured against a pool that contains the concept in half of its tiles, so about half of the generator effect is expected, not all of it.) A small rank p-value says that this set of examples differs from random sets in a way the head's gradient responds to. It does not say that the property you named is the one that makes the set different, that the network needs it, or that another layer or another training run would give the same.

# %% [markdown]
# ## A3. Leakage in closed form
#
# One concept $c$ and one hidden variable $z$, independent and standard normal; label $y = \beta c + \gamma z$; the input shows both. A joint bottleneck of width one learns $\hat c = s(\cos\theta\,c + \sin\theta\,z)$ and a head $k\hat c$, with loss $\mathbb E(y - k\hat c)^2 + \lambda\,\mathbb E(\hat c - c)^2$.
#
# Write the population loss as a function of $(b, a, k)$ with $\hat c = bc + az$, minimise it numerically, and compare the angle with $\tan2\theta = G^2\sin2\varphi/(G^2\cos2\varphi + \lambda)$, $G^2 = \beta^2 + \gamma^2$, $\tan\varphi = \gamma/\beta$.

# %%
def joint_loss(p, beta, gamma, lam):
    b, a, k = p
    # >>> SOLUTION
    return (beta - k * b)**2 + (gamma - k * a)**2 + lam * ((b - 1)**2 + a**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def theta_formula(beta, gamma, lam):
    # >>> SOLUTION
    g2, phi = beta**2 + gamma**2, np.arctan2(gamma, beta)
    return float(.5 * np.arctan2(g2 * np.sin(2 * phi), g2 * np.cos(2 * phi) + lam))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a3"] = {}
print("lambda   theta numeric   formula   R2 of the concept   R2 of the label   (honest ceiling 0.5)")
for lam in (.1, 1, 2, 10, 100):
    o = optimize.minimize(joint_loss, [1, .1, 1], args=(1, 1, lam), tol=1e-12)
    th = float(np.degrees(np.arctan2(o.x[1], o.x[0])))
    tf = float(np.degrees(theta_formula(1, 1, lam)))
    results["a3"][str(lam)] = dict(numeric=th, formula=tf, r2c=float(np.cos(np.radians(tf))**2), r2y=float(np.cos(np.radians(45 - tf))**2))
    r = results["a3"][str(lam)]
    print(f"{lam:6}   {th:8.2f}       {tf:8.2f}      {r['r2c']:.3f}               {r['r2y']:.3f}")

# %% [markdown]
# ## A4. A concept bottleneck on canopy spectra
#
# Given: a teaching model of a canopy pixel in six bands. Five concepts: NDVI, a red-edge index (NDRE), a water index (NDWI), and two land-cover concepts, *shaded* (more than 35 % shade) and *tree* (against crop). The concepts are computed from the noise-free sunlit spectrum; the network sees the noisy, partly shaded one. All concepts are standardised.
#
# The label is a stress score with assumed coefficients, $y = \boldsymbol\beta^\top\mathbf c + \gamma h + \varepsilon$, $\mathrm{sd}(\varepsilon) = 0.3$. The hidden variable $h$ is the standardised fraction of brown leaves. It is visible in the spectrum and is not in the concept list. Two worlds: **incomplete** ($\gamma = 1$) and the **control** ($\gamma = 0$), where the concepts say all there is to say.

# %%
NAMES = ["NDVI", "NDRE", "NDWI", "shaded", "tree"]
BETA = np.array([1., -1., .6, -.6, .5])

def canopy(n, rng):
    """Six-band spectra (blue, green, red, red edge, NIR, SWIR), concepts, standardised brown fraction."""
    lai, chl, wat = rng.uniform(.5, 5, n), rng.uniform(15, 70, n), rng.uniform(.3, 1.5, n)
    brown_frac, q, tree = rng.uniform(0, .5, n), rng.uniform(0, .7, n), rng.integers(0, 2, n)
    one = np.ones(n)
    leaf = np.stack([.04 * one, .05 + .20 * np.exp(-chl / 30), .03 + .20 * np.exp(-chl / 12), .08 + .40 * np.exp(-chl / 35),
                     .50 * one, .08 + .35 * np.exp(-wat / .8)], 1)
    brown, soil = np.array([.08, .14, .20, .26, .36, .34]), np.array([.08, .11, .15, .18, .24, .32])
    leaf = (1 - brown_frac[:, None]) * leaf + brown_frac[:, None] * brown
    leaf = leaf * np.where(tree[:, None] == 1, np.array([.9, .8, .9, .85, .75, .65]), 1)
    cover = (1 - np.exp(-.6 * lai))[:, None]
    R = cover * leaf + (1 - cover) * soil
    nd = lambda a, b: (R[:, a] - R[:, b]) / (R[:, a] + R[:, b])
    c = np.stack([nd(4, 2), nd(4, 3), nd(4, 5), (q > .35) * 1., tree * 1.], 1)
    seen = R * (1 - q[:, None] * np.array([.55, .65, .75, .78, .80, .85]))
    X = seen * (1 + .03 * rng.standard_normal(R.shape)) + .003 * rng.standard_normal(R.shape)
    return np.log(np.maximum(X, 1e-3)), c, (brown_frac - .25) / (.5 / 12**.5)

_X, _c, _ = canopy(20000, np.random.default_rng(1))
X_MU, X_SD, C_MU, C_SD = _X.mean(0), _X.std(0), _c.mean(0), _c.std(0)

def world(n, gamma, rng):
    X, c, h = canopy(n, rng)
    C = (c - C_MU) / C_SD
    return (X - X_MU) / X_SD, C, C @ BETA + gamma * h + .3 * rng.standard_normal(n)

class CBM(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 5))
        self.f = nn.Linear(5, 1)

def descend(params, loss, steps=800):
    o = torch.optim.Adam(params, 1e-2)
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for _ in range(steps):
        o.zero_grad()
        loss().backward()
        o.step()
        s.step()

# %% [markdown]
# Write the three training schemes. Concept loss: squared error summed over the five concepts. Label loss: squared error. The linear head of the independent and the sequential model is an ordinary least-squares fit; only its *input* differs.

# %%
def train_cbm(mode, X, C, Y, lam=None, seed=0, g_from=None):
    """mode: 'independent', 'sequential' or 'joint'. g_from: reuse the concept network of another model."""
    torch.manual_seed(seed)
    m = CBM()
    X, C, Y = (torch.tensor(a, dtype=torch.float32) for a in (X, C, Y))
    concept_loss = lambda: ((m.g(X) - C)**2).sum(1).mean()
    # >>> SOLUTION
    if mode == "joint":
        descend(m.parameters(), lambda: ((m.f(m.g(X))[:, 0] - Y)**2).mean() + lam * concept_loss())
        return m
    if g_from is not None:
        m.g.load_state_dict(g_from.g.state_dict())
    else:
        descend(m.g.parameters(), concept_loss)
    H = C if mode == "independent" else m.g(X).detach()
    # === STUB
    #| raise NotImplementedError("TODO: train m.g and, for 'joint', m.f; return m for 'joint'; set H, the input on which the head is fitted")
    # <<< END
    ols = LinearRegression().fit(H.numpy(), Y.numpy())
    m.f.weight.data[:] = torch.tensor(ols.coef_)
    m.f.bias.data[:] = float(ols.intercept_)
    return m

def concepts_of(m, X):
    with torch.no_grad():
        return m.g(torch.tensor(X, dtype=torch.float32)).numpy().astype(float)

def head_of(m, H):
    return H @ m.f.weight.data.numpy()[0].astype(float) + m.f.bias.item()

r2 = lambda pred, t: float(1 - ((pred - t)**2).mean() / t.var())
SEEDS, MODELS = (0, 1, 2), ("independent", "sequential", "joint 1", "joint 0.1")
runs, data, results["a4"] = {}, {}, {}
for wname, gamma in (("incomplete", 1.), ("control", 0.)):
    wr = np.random.default_rng(5)
    tr, va, te = world(1500, gamma, wr), world(1500, gamma, wr), world(4000, gamma, wr)
    data[wname] = (tr, va, te)
    ceiling = LinearRegression().fit(*tr[1:]).score(*te[1:])
    results["a4"][wname] = dict(ceiling=float(ceiling))
    print(f"{wname}: R2 of the label from the true concepts {ceiling:.3f}")
    for s in SEEDS:
        ind = train_cbm("independent", *tr, seed=s)
        runs[wname, "independent", s] = ind
        runs[wname, "sequential", s] = train_cbm("sequential", *tr, seed=s, g_from=ind)
        runs[wname, "joint 1", s] = train_cbm("joint", *tr, lam=1., seed=s)
        runs[wname, "joint 0.1", s] = train_cbm("joint", *tr, lam=.1, seed=s)
    for name in MODELS:
        ly, lc = [], []
        for s in SEEDS:
            m = runs[wname, name, s]
            H = concepts_of(m, te[0])
            ly.append(r2(head_of(m, H), te[2]))
            lc.append([r2(H[:, j], te[1][:, j]) for j in range(5)])
        results["a4"][wname][name] = dict(label=float(np.mean(ly)), label_sd=float(np.std(ly, ddof=1)), concept=np.mean(lc, 0).tolist())
        print(f"  {name:12s} R2 label {np.mean(ly):.3f} +- {np.std(ly, ddof=1):.3f}   R2 concepts {np.mean(lc, 0).round(2)}")

# %% [markdown]
# ## A5. A leakage test, with its control
#
# No leakage means that the predicted concepts say nothing about the label once the true concepts are known: $y \perp \hat{\mathbf c} \mid \mathbf c$. Test the linear version.
#
# 1. On the validation set, regress $y$ on $\mathbf c$, and each $\hat c_j$ on $\mathbf c$. Form residuals on validation and test sets.
# 2. Regress the residual of $y$ on the residuals of $\hat{\mathbf c}$ (validation), and report the $R^2$ on the test set: the **increment**.
# 3. Null distribution: permute the rows of the validation residuals of $\hat{\mathbf c}$, refit, and score again (199 permutations).
#
# Run it in both worlds. In the control world $y$ depends on the concepts alone, so the test has to stay silent whatever the model.

# %%
def leakage_test(Hva, Cva, Yva, Hte, Cte, Yte, rng, B=199):
    """Returns (increment, p-value)."""
    # >>> SOLUTION
    fy, fh = LinearRegression().fit(Cva, Yva), LinearRegression().fit(Cva, Hva)
    ryv, ryt = Yva - fy.predict(Cva), Yte - fy.predict(Cte)
    rhv, rht = Hva - fh.predict(Cva), Hte - fh.predict(Cte)
    stat = lambda R: r2(rht @ np.linalg.lstsq(R, ryv, rcond=None)[0], ryt)
    obs = stat(rhv)
    null = [stat(rhv[rng.permutation(len(rhv))]) for _ in range(B)]
    return obs, float((1 + np.sum(np.array(null) >= obs)) / (B + 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

prng = np.random.default_rng(9)
results["a5"] = {}
print("the independent and the sequential model share the concept network, hence one row ('staged')")
for wname in data:
    tr, va, te = data[wname]
    results["a5"][wname] = {}
    for name in ("independent", "joint 1", "joint 0.1"):
        out = [leakage_test(concepts_of(runs[wname, name, s], va[0]), va[1], va[2], concepts_of(runs[wname, name, s], te[0]), te[1], te[2], prng) for s in SEEDS]
        results["a5"][wname][name] = dict(increment=[o[0] for o in out], p=[o[1] for o in out])
        print(f"{wname:10s} {name.replace('independent', 'staged'):10s} increment " + " ".join(f"{o[0]:+.3f}" for o in out) + "   p " + " ".join(f"{o[1]:.3f}" for o in out))

# %% [markdown]
# **Stop and explain.** The staged concept network never saw the label. Does it leak in the incomplete world, and how can it? The joint model with $\lambda = 1$ has nearly the same concept accuracy as the staged one: what does that say about concept accuracy as evidence against leakage?

# %% [markdown] solution
# **Answer.** It leaks a little: the increment is about 0.04 and significant for every seed. The network returns an estimate of the concept given the spectrum, and the spectrum also shows the brown fraction; wherever that fraction influences the estimate, the estimate's *error* carries information about it, hence about the label. Training on concept labels alone does not prevent this. The joint models leak about four times more, because the label loss pays for it. Their concept accuracies differ from the staged network's by about two hundredths at $\lambda = 1$: concept accuracy is a statement about the size of the error, leakage about its direction. Nor does the label accuracy give it away: every model stays below the ceiling of 0.72 set by the true concepts, because the predicted concepts are imperfect. Only the conditional test sees it. In the control world no p-value is below 0.05 for the same models, code and concepts: nothing is found when there is nothing to leak.

# %% [markdown]
# ## A6. Interventions: one concept is corrected, the others are left or updated
#
# An expert supplies the true value of a set $S$ of concepts.
#
# - **Naive**: replace $\hat{\mathbf c}_S$ by $\mathbf c_S$, leave the rest.
# - **Propagated**: also move the rest, $\hat{\mathbf c}_O \leftarrow \hat{\mathbf c}_O + P_{OS}P_{SS}^{-1}(\mathbf c_S - \hat{\mathbf c}_S)$, where $P$ is the covariance of the *errors* $\mathbf c - \hat{\mathbf c}$ on the validation set.
#
# The curve shows the label RMSE against the number of corrected concepts, averaged over all subsets of that size and the three seeds. Treating the two binary concepts as normal variables is an approximation.

# %%
def intervene(H, C, S, P=None):
    """Concept values after an intervention on the list S. P: error covariance, or None for the naive version."""
    S, O = list(S), [j for j in range(H.shape[1]) if j not in S]
    out = H.copy()
    # >>> SOLUTION
    out[:, S] = C[:, S]
    if P is not None and S and O:
        out[:, O] += (C - H)[:, S] @ np.linalg.solve(P[np.ix_(S, S)], P[np.ix_(S, O)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END
    return out

rmse = lambda a, b: float(((a - b)**2).mean()**.5)
results["a6"] = {}
for wname in data:
    tr, va, te = data[wname]
    results["a6"][wname] = {}
    for name in MODELS:
        curves, single = {"naive": [], "propagated": []}, {"naive": [], "propagated": []}
        for s in SEEDS:
            m = runs[wname, name, s]
            H, P = concepts_of(m, te[0]), np.cov((va[1] - concepts_of(m, va[0])).T)
            for kind, PP in (("naive", None), ("propagated", P)):
                curves[kind].append([np.mean([rmse(head_of(m, intervene(H, te[1], S, PP)), te[2]) for S in itertools.combinations(range(5), k)]) for k in range(6)])
                single[kind].append([rmse(head_of(m, intervene(H, te[1], [j], PP)), te[2]) for j in range(5)])
            if name == "independent" and s == 0:
                e = np.corrcoef((va[1] - concepts_of(m, va[0])).T)
                results["a6"][wname]["error_corr_ndvi_ndre"] = float(e[0, 1])
                results["a6"][wname]["error_corr"] = e.tolist()
        results["a6"][wname][name] = {k: np.mean(c, 0).tolist() for k, c in curves.items()} | {f"single_{k}": np.mean(c, 0).tolist() for k, c in single.items()}
        print(f"{wname:10s} {name:12s} naive {np.mean(curves['naive'], 0).round(2)}   propagated {np.mean(curves['propagated'], 0).round(2)}")
print("\none corrected concept, independent head, control world:", NAMES)
for k in ("single_naive", "single_propagated"):
    print(f"  {k[7:]:11s}", np.round(results["a6"]["control"]["independent"][k], 3), " without intervention", round(results["a6"]["control"]["independent"]["naive"][0], 3))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, wname in zip(axs, data):
    for name, col in zip(MODELS, ("#2a78d6", "#1baf7a", "#eda100", "#e34948")):
        ax.plot(range(6), results["a6"][wname][name]["naive"], color=col, label=name)
        ax.plot(range(6), results["a6"][wname][name]["propagated"], color=col, ls="--")
    ax.set(title=f"{wname} (dashed: propagated)", xlabel="corrected concepts")
axs[0].set_ylabel("label RMSE")
axs[0].legend(frameon=False)
plt.show()

# %% [markdown]
# **Stop and explain.** Which curves rise, and why does correcting concepts make those models worse? Is every rising curve evidence of leakage? (Compare with A5 in the control world.) When does propagation help, and when does it hurt?

# %% [markdown] solution
# **Answer.** In the incomplete world the joint model with $\lambda = 0.1$ gets worse from the second corrected concept on and ends at 1.09, above its starting value of 0.87; with $\lambda = 1$ the curve falls, turns and ends where it began. Their heads expect values that are labelled "NDVI" and carry brown-leaf information as well; the true NDVI is not such a value, so a correct concept is a wrong input. The independent and the sequential model improve throughout.
#
# In the control world all curves fall, but the joint model with $\lambda = 0.1$ stops at 0.57 where the others reach 0.30, the label noise. The leakage test is silent there. The channels hold recoded mixtures of the concepts, which the weak concept loss tolerates. A poor end point shows that the head does not use the concepts with their stated meaning. Leakage is one cause, recoding another, and only the two tests together tell them apart.
#
# Propagation. Correcting NDVI alone makes the independent model *worse* in the control world (0.734 against 0.715): the errors of NDVI and NDRE are positively correlated, the head subtracts one from the other, and the naive intervention removes half of a cancelling pair. Moving the other concepts along repairs this (0.715), and it lowers the whole curve slightly. In the incomplete world it gains nothing visible for the independent model: the errors are correlated with the hidden variable, which the derivation excludes. For the joint models it makes more channels truthful at once and so reaches the bad end of the curve earlier.

# %% [markdown]
# ## A7. The FLD as a bottleneck
#
# The retrieval is a chain of named quantities: $L_\text{in}, L_\text{out}, d \to F \to r = \pi(L_\text{out} - F)/E_\text{out}$. Give both radiances a relative error of 0.5 % with correlation 0.95, leave $d$ exact, and "correct" $L_\text{in}$ alone: naively, and with the conditional update of $L_\text{out}$. Repeat with correlation 1.

# %%
L_in0, L_out0, d0 = 62.6155, 154.2887, .40          # the default scene of the course
F_of = lambda Li, Lo: (Li - d0 * Lo) / (1 - d0)
frng = np.random.default_rng(3)
results["a7"] = {}
for corr in (.95, 1.):
    e1, e2 = frng.standard_normal((2, 200_000))
    e_in, e_out = .005 * e1, .005 * (corr * e1 + (1 - corr**2)**.5 * e2)
    Li, Lo = L_in0 * (1 + e_in), L_out0 * (1 + e_out)
    # >>> SOLUTION
    none = F_of(Li, Lo).std()
    naive = F_of(L_in0, Lo).std()
    prop = F_of(L_in0, Lo - corr * (L_out0 / L_in0) * (Li - L_in0)).std()
    # === STUB
    #| none = naive = prop = None  # TODO: standard deviation of F without correction, naive, propagated
    # <<< END
    results["a7"][str(corr)] = dict(none=float(none), naive=float(naive), propagated=float(prop))
    print(f"correlation {corr}: u(F) without correction {none:.4f}, L_in corrected alone {naive:.4f}, L_in corrected and L_out updated {prop:.4f}")

# %% [markdown]
# ## A8. A small prototype network (if time allows)
#
# Given the architecture, write the similarity and the projection. The image becomes a $4 \times 4$ grid of 8-dimensional patch vectors $\mathbf z_p$. Each of four prototypes (two per class) scores $\max_p\varphi(\lVert\mathbf z_p - \mathbf p_j\rVert^2)$ with $\varphi(t) = \log\frac{t + 1}{t + \epsilon}$, and the class logit is the sum over its own prototypes minus half the sum over the others. After training, each prototype is replaced by the nearest patch vector of a training tile of its class, so that it can be shown.

# %%
EPS = .1

def phi(t):
    return torch.log((t + 1) / (t + EPS))

class ProtoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(),
                                  nn.MaxPool2d(2), nn.Conv2d(16, 8, 1), nn.Sigmoid())
        self.proto = nn.Parameter(torch.rand(4, 8))
        self.register_buffer("W", torch.tensor([[1., 1., -.5, -.5], [-.5, -.5, 1., 1.]]))

    def patches(self, x):
        return self.conv((x - .3) * 5).flatten(2).transpose(1, 2)            # (n, 16, 8)

    def min_dist2(self, x):
        """Squared distance of each prototype to its nearest patch, (n, 4)."""
        # >>> SOLUTION
        return ((self.patches(x)[:, :, None] - self.proto)**2).sum(-1).min(1).values
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END

    def forward(self, x):
        return phi(self.min_dist2(x)) @ self.W.T

torch.manual_seed(44)
pn = ProtoNet()
o = torch.optim.Adam(pn.parameters(), 1e-2)
own = torch.tensor([0, 0, 1, 1])
for epoch in range(6):
    for b in torch.randperm(3000).split(64):
        d2 = pn.min_dist2(Xt[b])
        mine_ = d2.masked_fill(own != yt[b][:, None], 9.).min(1).values.mean()       # cluster cost
        loss = nn.functional.cross_entropy(phi(d2) @ pn.W.T, yt[b]) + .2 * mine_
        o.zero_grad()
        loss.backward()
        o.step()

Xe, ye = torch.tensor(render(z_te)), torch.tensor(y_te)
with torch.no_grad():
    before, d_before, old = pn(Xe), pn.min_dist2(Xe).sqrt(), pn.proto.clone()
    Z, source = pn.patches(Xt), []
    for j in range(4):
        # >>> SOLUTION
        idx = torch.where(yt == own[j])[0]
        dist = ((Z[idx] - pn.proto[j])**2).sum(-1)
        k = int(dist.argmin())
        pn.proto[j] = Z[idx[k // 16], k % 16]
        source.append((int(idx[k // 16]), k % 16))
        # === STUB
        #| raise NotImplementedError("TODO: replace prototype j by the nearest patch of its class; append (tile, patch)")
        # <<< END
    after, d_after, move = pn(Xe), pn.min_dist2(Xe).sqrt(), (pn.proto - old).norm(dim=1)
t = np.linspace(0, 3, 20001)
LIP = float(np.max(2 * t * (1 / (t**2 + EPS) - 1 / (t**2 + 1))))              # largest slope of phi(r^2) in r
bound = (pn.W.abs() @ move).max().item() * LIP
results["a8"] = dict(acc_before=float((before.argmax(1) == ye).float().mean()), acc_after=float((after.argmax(1) == ye).float().mean()),
                     move=move.tolist(), dist_change=float((d_after - d_before).abs().max()), move_max=float(move.max()),
                     logit_change=float((after - before).abs().max()), bound=bound, lipschitz=LIP)
r = results["a8"]
print(f"accuracy before projection {r['acc_before']:.3f}, after {r['acc_after']:.3f}; prototypes moved by {np.round(r['move'], 3)}")
print(f"largest change of a distance {r['dist_change']:.3f} (bound {r['move_max']:.3f}); of a logit {r['logit_change']:.3f} (bound {bound:.3f})")
fig, axs = plt.subplots(1, 4, figsize=(8, 2.2))
for j, (ax, (i, p)) in enumerate(zip(axs, source)):
    ax.imshow(np.clip(Xt[i].numpy()[[2, 0, 1]].transpose(1, 2, 0) * 1.5, 0, 1))
    ax.add_patch(plt.Rectangle((p % 4 * 4 - .5, p // 4 * 4 - .5), 4, 4, fill=False, color="w", lw=2))
    ax.set_title(f"class {int(own[j])}")
    ax.axis("off")
plt.show()

# %% [markdown]
# **Stop and explain.** The prototype is now a real training patch. In what sense is the explanation "this looks like that" exact, and which part of it is still an unexplained network?

# %% [markdown] solution
# **Answer.** Exact: the logit *is* the weighted sum of four similarities, and the prototype *is* the embedding of a patch that can be shown; nothing was approximated afterwards. Unexplained: the distance is measured in an embedding computed by convolutions, so "looks like" means "looks like to this network". The white square marks the position in the grid; the patch vector also sees pixels outside it. What the two patches have in common (rows, colour, shade) is not stated by the model, and a reader supplies it. To find out, change one property of the tile at a time and watch the similarity, as in A1.

# %%
save_results(results)
