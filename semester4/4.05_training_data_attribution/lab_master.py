# %% [markdown]
# # Lab 4.5 — Training-data attribution
#
# **Practice, 6.5 h (P2 + P4).** Suggested split: A1–A2 1.25 h, A3 0.75 h, A4 0.5 h (read, run), A5 1.5 h, A6 0.5 h, A7 1 h, A8 1 h.
#
# Everything here is synthetic: spectra and image tiles drawn by generators written for this lab. They stand for an Earth-observation task and are not one. No pretrained network and no public data set is used. What is real is the ground truth: every attribution is compared with **retraining**, which is possible because the models are small.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.5` marks it.
#
# The library cell needs `pip install dattri` (tested with 0.3.0). Without it, that one cell is skipped.
#
# **P4, reproduction.** Three claims from the reading list are tested in small: that averaging over independently trained models raises the linear datamodelling score of TRAK (Park et al., A5); that metagradients predict the effect of removing data almost perfectly where earlier methods correlate weakly (Ilyas & Engstrom, A7); and that self-influence finds wrong labels sooner than the training loss does (Koh & Liang, A8). The lab reports whichever way each one comes out.

# %%
import math
import os

os.environ["TQDM_DISABLE"] = "1"                              # no progress bars from the library of A6

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy import ndimage, stats
from sklearn.metrics import roc_auc_score
from torch.func import functional_call, grad, vmap

from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A1. Ridge regression: leave-one-out without leaving anything out
#
# For $\hat\theta = K^{-1}X^\top\mathbf y$, $K = X^\top X + \Lambda$, leverage $h_i = \mathbf x_i^\top K^{-1}\mathbf x_i$ and residual $e_i$:
#
# $$\hat\theta - \hat\theta_{-i} = \frac{K^{-1}\mathbf x_ie_i}{1 - h_i} \quad\text{(exact)}, \qquad \hat\theta - \hat\theta_{-i} \approx K^{-1}\mathbf x_ie_i \quad\text{(influence function)} .$$
#
# 1. Write both, and check the exact one against refitting.
# 2. Check the Gaussian-process form of Week 2.1: with $K_y = XX^\top + \lambda I$, the leave-one-out residual is $[K_y^{-1}\mathbf y]_i/[K_y^{-1}]_{ii}$.
# 3. Apply it to the calibration line of Week 1.9 (levels 60, 90, 120, 150) with the reading at 150 misread by 10 DN.

# %%
def ridge_fit(X, y, Lam):
    return np.linalg.solve(X.T @ X + Lam, X.T @ y)

def ridge_removal(X, y, Lam):
    """(influence, exact, leverage): rows i of the first two are theta_hat - theta_hat without example i."""
    # >>> SOLUTION
    Kinv = np.linalg.inv(X.T @ X + Lam)
    e = y - X @ (Kinv @ X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, Kinv, X)
    first = (X @ Kinv) * e[:, None]
    return first, first / (1 - h)[:, None], h
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(45)
Xr = rng.standard_normal((40, 8)) * np.linspace(2, 0.3, 8)
yr = Xr @ rng.standard_normal(8) + 0.5 * rng.standard_normal(40)
lam_r = 2.0
first, exact, h = ridge_removal(Xr, yr, lam_r * np.eye(8))
refit = np.array([ridge_fit(Xr, yr, lam_r * np.eye(8)) - ridge_fit(np.delete(Xr, i, 0), np.delete(yr, i), lam_r * np.eye(8)) for i in range(40)])
Ky_inv = np.linalg.inv(Xr @ Xr.T + lam_r * np.eye(40))
loo_gp = Ky_inv @ yr / np.diag(Ky_inv)
loo_ridge = np.array([yr[i] - Xr[i] @ (ridge_fit(Xr, yr, lam_r * np.eye(8)) - exact[i]) for i in range(40)])

levels = np.array([60.0, 90.0, 120.0, 150.0])
Xc = np.column_stack([np.ones(4), levels])
yc = 306.0 * levels + np.array([0, 0, 0, 10.0])
f_c, x_c, h_c = ridge_removal(Xc, yc, np.zeros((2, 2)))
e_c = yc - Xc @ ridge_fit(Xc, yc, np.zeros((2, 2)))
results["a1"] = dict(exact_error=float(np.abs(exact - refit).max()), first_error=float(np.abs(first - refit).max()),
                     gp_error=float(np.abs(loo_gp - loo_ridge).max()), h_max=float(h.max()), h_sum=float(h.sum()),
                     cal_h=h_c.tolist(), cal_resid=e_c.tolist(), cal_first=(Xc[3] @ f_c[3]).item(), cal_exact=(Xc[3] @ x_c[3]).item())
print(f"ridge, largest error against refitting: exact {results['a1']['exact_error']:.1e}, influence {results['a1']['first_error']:.3f}")
print(f"Gaussian-process form against ridge form: {results['a1']['gp_error']:.1e}")
print("calibration line: leverages", h_c, " residuals", e_c)
print(f"change of the fitted signal at 150 when that level is removed: influence {results['a1']['cal_first']:.2f} DN, exact {results['a1']['cal_exact']:.2f} DN")

# %% [markdown]
# **Stop and explain.** The misread level has a residual of 3 DN, and another level has one of about the same size. Which number in the output reveals the misreading, and why does the influence function understate it?

# %% [markdown] solution
# **Answer.** The line has two parameters and four points, and the end point has leverage 0.7: it pulls the line towards itself and keeps only 30 % of its own error as residual. Removing it moves the fitted signal at that level by 7.00 DN; the influence function says 2.10 DN, smaller by the factor $1 - h = 0.3$. The leave-one-out residual $3/0.3 = 10$ DN is the misreading itself. The influence function is a derivative at the present weights, and at a high-leverage point the curvature $K$ contains a large contribution from the very point whose removal is asked about.

# %% [markdown]
# ## A2. Influence on a convex classifier, against exact retraining
#
# Synthetic spectra of 60 bands, two classes that differ by a shallow absorption feature, 300 training spectra. Model: logistic regression with an $L_2$ penalty, total loss $\sum_iw_i\log(1 + e^{-y_if_i}) + \tfrac\lambda2\lVert\theta\rVert^2$, $y_i = \pm1$. Newton's method fits it to machine precision (given).
#
# 1. `influence_removal`: first-order change of $\theta$ when example $i$ is removed, $+H^{-1}\mathbf g_i$, and the **leverage-corrected** version, divided by $1 - \tilde h_i$ with $\tilde h_i = p_i(1 - p_i)\,\mathbf x_i^\top H^{-1}\mathbf x_i$.
# 2. Compare both with 300 exact retrainings, on the logits of 50 test spectra, for $\lambda = 0.1, 1, 10$.
# 3. Remove random **groups** of 3, 30 and 150 and compare the sum of influences with retraining.

# %%
def spectra(n, rng, p=60):
    """Smooth synthetic spectra, labels +1 / -1."""
    y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    b = np.linspace(0, 1, p)
    smooth = ndimage.gaussian_filter1d(rng.standard_normal((n, p)), 6, axis=1, mode="nearest")
    X = 0.1 + 0.35 / (1 + np.exp(-(b - 0.6) / 0.05)) + 0.03 * smooth / smooth.std()
    X += -0.015 * y[:, None] * np.exp(-((b - 0.55) / 0.06) ** 2) + 0.01 * rng.standard_normal((n, p))
    return X, y

def design(X, ref):
    return np.column_stack([np.ones(len(X)), (X - ref.mean(0)) / ref.std(0)])

def sigmoid(t):
    return 0.5 * (1 + np.tanh(t / 2))

def total_loss(theta, X, y, lam, w):
    return w @ np.logaddexp(0, -y * (X @ theta)) + 0.5 * lam * theta @ theta

def logistic_fit(X, y, lam, w=None, theta=None):
    """Weighted penalised logistic regression by Newton's method with step halving."""
    w = np.ones(len(y)) if w is None else w
    theta = np.zeros(X.shape[1]) if theta is None else theta.copy()
    for _ in range(100):
        q = sigmoid(-y * (X @ theta))                       # q_i = 1 - p_i, p_i = probability of the given label
        g = -X.T @ (w * q * y) + lam * theta
        H = (X * (w * q * (1 - q))[:, None]).T @ X + lam * np.eye(len(theta))
        s, a, now = np.linalg.solve(H, g), 1.0, total_loss(theta, X, y, lam, w)
        while total_loss(theta - a * s, X, y, lam, w) > now + 1e-12 and a > 1e-6:
            a /= 2
        theta = theta - a * s
        if np.abs(s).max() < 1e-11:
            break
    return theta

def influence_removal(X, y, lam, theta):
    """(first, corrected, leverage): rows i approximate theta(without i) - theta."""
    # >>> SOLUTION
    q = sigmoid(-y * (X @ theta))
    H = (X * (q * (1 - q))[:, None]).T @ X + lam * np.eye(len(theta))
    Hinv = np.linalg.inv(H)
    G = -(q * y)[:, None] * X                               # gradient of each example's loss
    lev = q * (1 - q) * np.einsum("ij,jk,ik->i", X, Hinv, X)
    first = G @ Hinv
    return first, first / (1 - lev)[:, None], lev
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def agreement(actual, predicted):
    """Correlation (mean over test spectra, the columns), and slope of actual on predicted through the origin (pooled)."""
    c = [np.corrcoef(actual[:, j], predicted[:, j])[0, 1] for j in range(actual.shape[1])]
    return dict(corr=float(np.mean(c)), slope=float((actual * predicted).sum() / (predicted ** 2).sum()))

rng = np.random.default_rng(45)
n_s = 300
Xs_raw, ys = spectra(n_s, rng)
Xq_raw, yq = spectra(500, rng)
Xs, Xq = design(Xs_raw, Xs_raw), design(Xq_raw, Xs_raw)
Z = Xq[:50].T                                              # the attributions explain the logits of 50 test spectra
results["a2"], keep = {}, {}
for lam in (0.1, 1.0, 10.0):
    th = logistic_fit(Xs, ys, lam)
    first, corr, lev = influence_removal(Xs, ys, lam, th)
    exact = np.array([logistic_fit(Xs, ys, lam, np.where(np.arange(n_s) == i, 0.0, 1.0), th) - th for i in range(n_s)])
    row = dict(accuracy=float(np.mean(np.sign(Xq @ th) == yq)), lev_mean=float(lev.mean()), lev_max=float(lev.max()),
               first=agreement(exact @ Z, first @ Z), corrected=agreement(exact @ Z, corr @ Z), groups={})
    for k in (3, 30, 150):
        act, pred = [], []
        for _ in range(40):
            s = rng.permutation(n_s)[:k]
            w = np.ones(n_s); w[s] = 0
            act.append((logistic_fit(Xs, ys, lam, w, th) - th) @ Z)
            pred.append(first[s].sum(0) @ Z)
        row["groups"][str(k)] = agreement(np.array(act), np.array(pred))
    results["a2"][f"{lam:g}"] = row
    keep[lam] = (th, first, exact)
    print(f"lambda {lam:5g}: accuracy {row['accuracy']:.3f}, leverage mean {row['lev_mean']:.3f} max {row['lev_max']:.3f}")
    print(f"   one removed: influence corr {row['first']['corr']:.4f} slope {row['first']['slope']:.2f};  corrected corr {row['corrected']['corr']:.4f} slope {row['corrected']['slope']:.3f}")
    print("   groups:", {k: (round(v["corr"], 3), round(v["slope"], 2)) for k, v in row["groups"].items()})

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, lam in zip(ax, keep):
    th, first, exact = keep[lam]
    a.plot((first @ Z).ravel()[::10], (exact @ Z).ravel()[::10], ".", ms=3)
    lim = np.abs(first @ Z).max() * np.array([-1, 1])
    a.plot(lim, lim, "k-", lw=0.8)
    a.set(title=f"$\lambda$ = {lam:g}", xlabel="influence, change of logit", ylabel="exact retraining")
fig.tight_layout(); plt.show()

# %% [markdown]
# **The infinitesimal jackknife.** The same vectors give a covariance. With $U_i = -H^{-1}\mathbf g_i$ (the derivative with respect to the weight of example $i$), $V_\text{IJ} = \sum_iU_iU_i^\top - \tfrac1n(\sum_iU_i)(\sum_iU_i)^\top$. For the logits of the 50 test spectra at $\lambda = 10$ compare four standard deviations: infinitesimal jackknife, jackknife from the exact retrainings, bootstrap with 400 resamples, and the model-based $\sqrt{\mathbf z^\top H^{-1}\mathbf z}$.

# %%
lam = 10.0
th, first, exact = keep[lam]
# >>> SOLUTION
Uz = -first @ Z                                              # influence values, one column per test logit
sd_ij = np.sqrt(np.sum((Uz - Uz.mean(0)) ** 2, axis=0))
Lz = exact @ Z
sd_jack = np.sqrt((n_s - 1) / n_s * np.sum((Lz - Lz.mean(0)) ** 2, axis=0))
# === STUB
#| Uz = ...       # TODO: influence values of the logits, derivative with respect to each weight
#| sd_ij = ...    # TODO: one standard deviation per test logit
#| sd_jack = ...  # TODO: jackknife of Week 1.3 from the exact leave-one-out changes
# <<< END
boot = np.array([logistic_fit(Xs, ys, lam, rng.multinomial(n_s, np.full(n_s, 1 / n_s)).astype(float), th) @ Z for _ in range(400)])
q = sigmoid(-ys * (Xs @ th))
H = (Xs * (q * (1 - q))[:, None]).T @ Xs + lam * np.eye(len(th))
sd_boot, sd_model = boot.std(0, ddof=1), np.sqrt(np.sum(Z * np.linalg.solve(H, Z), axis=0))
results["a2"]["ij"] = dict(bootstrap=float(sd_boot.mean()), ij_ratio=float(np.mean(sd_ij / sd_boot)),
                           jackknife_ratio=float(np.mean(sd_jack / sd_boot)), model_ratio=float(np.mean(sd_model / sd_boot)))
print("mean bootstrap sd and mean ratios to it:", {k: round(v, 3) for k, v in results["a2"]["ij"].items()})

# %% [markdown]
# **Stop and explain.** (a) The correlation with retraining is above 0.9 for every $\lambda$, the slope is not 1. Which of the two matters for finding influential spectra, and which for saying what would happen without them? (b) Why does the correction by $1 - \tilde h_i$ work for one example and not for a group of 150? (c) The model-based standard deviation is larger than the other three. What does it contain that they do not?

# %% [markdown] solution
# **Answer.** (a) Ranking needs the correlation; the size of an effect needs the slope. At $\lambda = 0.1$ the actual change is on average 2.7 times the predicted one (slope 1.50 at $\lambda = 1$, 1.14 at $\lambda = 10$). With 61 coefficients and 300 spectra the mean leverages are 0.17, 0.13 and 0.08; the leverage correction brings the slopes to 0.93, 1.01 and 1.00.
# (b) The correction accounts for the removed example's own share of the curvature. A group removes half of $H$, and the examples of a group share directions; its exact correction for the quadratic model is a matrix, $(I - H_{SS})^{-1}$, not a product of scalars. The optimum also moves so far that the curvature itself changes. For 150 of 300 the correlation falls to 0.72 at $\lambda = 0.1$ and is still 0.94 at $\lambda = 10$, with a slope of 1.45.
# (c) The model-based value is on average 2.2 times the bootstrap one; the infinitesimal jackknife is 2 % below the bootstrap, the jackknife 11 % above it. $H^{-1}$ with the penalty included is a posterior covariance: it treats the penalty as a prior that could have been otherwise, and includes the uncertainty of directions the data do not determine. The other three describe the scatter of the penalised estimate over resampled data. The penalty is fixed there, and the bias it causes is in none of them.

# %% [markdown]
# ## A3. Stopping before the optimum
#
# The influence function differentiates the **optimum**. Gradient descent stopped after $T$ steps returns something else, and the derivative of what it returns obeys its own recursion. With $u_{i,t} = \partial\theta_t/\partial w_i$, $u_{i,0} = 0$:
#
# $$u_{i,t+1} = (I - \eta H_t)\,u_{i,t} - \eta\,\mathbf g_i(\theta_t) .$$
#
# This is the **metagradient**. TracIn drops the factors $(I - \eta H_t)$ and evaluates the test gradient along the way: $-\eta\sum_t\nabla\varphi(\theta_t)^\top\mathbf g_i(\theta_t)$.
#
# For $\lambda = 1$ and $T = 30, 300, 3000$ compare, for the 50 test logits: influence evaluated at $\theta_T$; the metagradient; TracIn. Ground truth: gradient descent of the same length with example $i$ removed.

# %%
lam = 1.0
eta = 1.0 / (0.25 * np.linalg.eigvalsh(Xs.T @ Xs)[-1] + lam)
Ts = (30, 300, 3000)

def gd_with_derivative(X, y, lam, eta, T, Z):
    """theta_T; metagradient and TracIn of the logits Z^T theta_T, one row per training example."""
    n, p = X.shape
    theta, U, trac = np.zeros(p), np.zeros((n, p)), np.zeros((n, Z.shape[1]))
    for _ in range(T):
        # >>> SOLUTION
        q = sigmoid(-y * (X @ theta))
        G = -(q * y)[:, None] * X
        HU = ((U @ X.T) * (q * (1 - q))) @ X + lam * U
        U = U - eta * (HU + G)
        trac -= eta * (G @ Z)
        theta = theta - eta * (G.sum(0) + lam * theta)
        # === STUB
        #| raise NotImplementedError("TODO: one step for U, trac and theta")
        # <<< END
    return theta, U @ Z, trac

def gd_removed(X, y, lam, eta, T):
    """Rows i: theta_T of gradient descent without example i (all at once)."""
    Th = np.zeros_like(X)
    for _ in range(T):
        Q = sigmoid(-(Th @ X.T) * y)
        np.fill_diagonal(Q, 0.0)
        Th = Th + eta * ((Q * y) @ X - lam * Th)
    return Th

opt = logistic_fit(Xs, ys, lam)
results["a3"] = {"eta_lambda": eta * lam}
for T in Ts:
    th_T, meta, trac = gd_with_derivative(Xs, ys, lam, eta, T, Z)
    actual = -(gd_removed(Xs, ys, lam, eta, T) @ Z - th_T @ Z)         # effect of having the example
    infl = -influence_removal(Xs, ys, lam, th_T)[0] @ Z
    row = dict(distance=float(np.linalg.norm(th_T - opt) / np.linalg.norm(opt)), influence=agreement(actual, infl),
               meta=agreement(actual, meta), tracin=agreement(actual, trac), spread_actual=float(actual.std()), spread_tracin=float(trac.std()))
    results["a3"][str(T)] = row
    print(f"T = {T:5d}: distance to optimum {row['distance']:.3f};  corr (slope): influence {row['influence']['corr']:.3f} ({row['influence']['slope']:.2f}), "
          f"metagradient {row['meta']['corr']:.3f} ({row['meta']['slope']:.2f}), TracIn {row['tracin']['corr']:.3f} ({row['tracin']['slope']:.3f})")

# %% [markdown]
# **Stop and explain.** (a) At $T = 30$ the influence function, evaluated at the parameters the algorithm actually returned, is a poor guide. Which assumption of its derivation fails? (b) The correlation of TracIn with the truth *falls* as training goes on. Why does a sum over more steps become worse?

# %% [markdown] solution
# **Answer.** (a) The gradient is not zero at $\theta_{30}$, so the implicit-function theorem says nothing about it: the formula gives the movement of an optimum that was not reached. Directions of small curvature have hardly been explored, and $H^{-1}$ assigns them the largest response. The metagradient differentiates the algorithm and correlates at 1.000; its slope (1.06, later 1.49) still shows the first-order error, because removing a whole example is not an infinitesimal change. At $T = 3000$ the optimum is reached and the two coincide.
# (b) Near the optimum the individual gradients $\mathbf g_i(\theta_t)$ do not vanish; only their sum with the penalty does. TracIn adds the same terms at every step, so it grows in proportion to $T$ while the true effect saturates: the later steps forget the earlier ones through the factors $(I - \eta H)$ that TracIn leaves out. It approaches $-\eta T\,\mathbf z^\top\mathbf g_i(\hat\theta)$, a gradient product without the inverse Hessian (correlation 0.76, then 0.54, then 0.46; slope down to 0.003).

# %% [markdown]
# ## A4. Tiles, a small network, and the ground truth (given)
#
# Tiles of $3 \times 12 \times 12$ pixels, three classes: crop rows, orchard lattice, closed canopy. Each tile comes from one of four **flights** of unequal size (40, 30, 20, 10 %), which differ in colour cast and, for the crop, in row direction. So each test tile has natural "relatives" in the training set. 300 training tiles.
#
# The network is a small convolutional one: $5 \times 5$ patches with stride 2, 16 filters, a second layer of 16 channels that acts on each position alone, mean pooling, a linear head; 1539 parameters. `train` trains many such networks at once (first tensor axis $M$), with momentum and a cosine learning rate.
#
# The quantity explained is the **margin** of the true class, $f = \log\frac{p}{1 - p}$.
#
# **Ground truth.** 100 random halves of the training set; on each half, 5 networks with different initialisations and batch orders; the margins of 150 test tiles.

# %%
SIDE, N_TR, STEPS, BATCH = 12, 300, 200, 30
TINT = np.array([[0, 0, 0], [0.10, -0.05, 0.05], [-0.10, 0.08, 0.0], [0.05, 0.10, -0.12]])

def make_tiles(n, rng, noise=0.12):
    """Patches (n, 16, 75) of normalised tiles, class, flight."""
    y, flight = rng.integers(0, 3, n), rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])
    rr, cc = np.mgrid[:SIDE, :SIDE]
    X = np.zeros((n, 3, SIDE, SIDE), np.float32)
    for i in range(n):
        phase = rng.uniform(0, 2 * np.pi)
        if y[i] == 0:                                        # crop rows, direction set by the flight
            a = flight[i] * np.pi / 4 + rng.normal(0, 0.1)
            t = np.sin(np.pi / 2 * (rr * np.cos(a) + cc * np.sin(a)) + phase)
        elif y[i] == 1:                                      # orchard lattice
            t = 1.4 * np.sin(np.pi / 2 * rr + phase) * np.sin(np.pi / 2 * cc + rng.uniform(0, 2 * np.pi))
        else:                                                # closed canopy: random texture
            t = ndimage.gaussian_filter(rng.standard_normal((SIDE, SIDE)), 0.8, mode="wrap")
            t = t / t.std()
        amp = rng.uniform(0.04, 0.12) * np.array([1, 0.8, 1.3])
        X[i] = TINT[flight[i]][:, None, None] + amp[:, None, None] * t + noise * rng.standard_normal((3, SIDE, SIDE))
    return Fn.unfold(torch.as_tensor(X / 0.15), 5, stride=2).transpose(1, 2), torch.as_tensor(y), flight

SHAPES = [(75, 16), (16,), (16, 16), (16,), (16, 3), (3,)]

def init(M, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.zeros(M, *s) if len(s) == 1 else torch.randn(M, *s, generator=g) / math.sqrt(s[0]) for s in SHAPES]

def forward(P, x):
    """Logits (M, B, 3) of M networks for patches x of shape (M, B, 16, 75)."""
    M, B, L, D = x.shape
    h = Fn.silu(torch.baddbmm(P[1][:, None], x.reshape(M, B * L, D), P[0]))
    h = Fn.silu(torch.baddbmm(P[3][:, None], h, P[2])).view(M, B, L, -1).mean(2)
    return torch.baddbmm(P[5][:, None], h, P[4])

def margin(logits, y):
    """log p / (1 - p) of class y."""
    lp = logits.log_softmax(-1)
    rest = lp.scatter(-1, y[..., None], -1e9).logsumexp(-1)
    return lp.gather(-1, y[..., None])[..., 0] - rest

def lr_at(t, T=STEPS, lr=0.1):
    return lr * min(1, (t + 1) / 20) * 0.5 * (1 + math.cos(math.pi * t / T))

def sgd_step(P, V, x, y, w, t, mom=0.9, wd=1e-3, create_graph=False):
    """One step of SGD with momentum on the weighted batch loss sum(w * loss) / B, for M networks."""
    loss = Fn.cross_entropy(forward(P, x).transpose(1, 2), y, reduction="none")
    G = torch.autograd.grad((w * loss).sum() / x.shape[1], P, create_graph=create_graph)
    V = [mom * v + g + wd * p for v, g, p in zip(V, G, P)]
    return [p - lr_at(t) * v for p, v in zip(P, V)], V

def batches(pool, seed, T=STEPS, B=BATCH):
    """T batches of indices: random passes through the pool."""
    g, out = np.random.default_rng(seed), []
    while len(out) < T:
        p = g.permutation(pool)
        out += [p[k:k + B] for k in range(0, len(p) - B + 1, B)]
    return np.stack(out[:T])

def train(X, Y, idx, P, weights=None, keep=()):
    """idx: (T, M, B) indices. P: initial parameters. Returns final parameters and the kept (theta, velocity) states."""
    V, states = [torch.zeros_like(p) for p in P], {}
    for t in range(len(idx)):
        if t in keep:
            states[t] = (P, V)
        i = idx[t]
        w = torch.ones(i.shape) if weights is None else weights.gather(1, i)
        P, V = sgd_step([p.detach().requires_grad_(True) for p in P], V, X[i], Y[i], w, t)
        P, V = [p.detach() for p in P], [v.detach() for v in V]
    return P, states

def train_pools(X, Y, pools, seeds, chunk=20):
    """One network per (pool, seed), trained in chunks; returns the parameters."""
    parts = []
    for c in range(0, len(pools), chunk):
        idx = torch.as_tensor(np.stack([batches(p, s) for p, s in zip(pools[c:c + chunk], seeds[c:c + chunk])], 1))
        P0 = [torch.cat(q) for q in zip(*[init(1, 10_000 + s) for s in seeds[c:c + chunk]])]
        parts.append(train(X, Y, idx, P0)[0])
    return [torch.cat(q) for q in zip(*parts)]

def margins(P, X, Y):
    """Margins (M, n) of M networks."""
    M = P[0].shape[0]
    with torch.no_grad():
        return torch.cat([margin(forward([p[c:c + 20] for p in P], X[None].expand(min(20, M - c), *X.shape)), Y.expand(min(20, M - c), -1))
                          for c in range(0, M, 20)]).double().numpy()

rng = np.random.default_rng(45)
Xtr, Ytr, fl_tr = make_tiles(N_TR, rng)
Xte, Yte, fl_te = make_tiles(150, rng)
m_sub, reps = 100, 5
subsets = [np.sort(rng.permutation(N_TR)[:N_TR // 2]) for _ in range(m_sub)]
MASK = np.zeros((m_sub, N_TR))
for j, s in enumerate(subsets):
    MASK[j, s] = 1
OUT = np.array([margins(train_pools(Xtr, Ytr, subsets, [1000 * r + j for j in range(m_sub)]), Xte, Yte) for r in range(reps)])
FULL = train_pools(Xtr, Ytr, [np.arange(N_TR)] * 20, list(range(20_000, 20_020)))
results["a4"] = dict(accuracy_half=float((OUT > 0).mean()), accuracy_full=float((margins(FULL, Xte, Yte) > 0).mean()),
                     train_accuracy=float((margins(FULL, Xtr, Ytr) > 0).mean()), n_params=sum(int(np.prod(s)) for s in SHAPES))
print(results["a4"])

# %% [markdown]
# ## A5. TRAK from scratch and the linear datamodelling score
#
# **The score.** An attribution $\tau$ (training tiles × test tiles) predicts the margin after training on subset $S$ as $\sum_{i \in S}\tau_i$, up to a constant. The LDS of a test tile is Spearman's correlation, over subsets, between that prediction and the retrained margin (here the mean of 5 networks). The reported LDS is the mean over test tiles.
#
# 1. `lds`: as defined.
# 2. `reliability`: for each test tile, the share of the variance of the 5-network mean that is due to the subset and not to the training seed, $1 - \frac{\widehat{\mathbb V}_\text{seed}/5}{\widehat{\mathbb V}_\text{mean}}$. Its square root is the ceiling for any attribution that does not know the seeds.
# 3. `trak`: for each network $m$, features $\boldsymbol\phi_i = P^\top\nabla_\theta f(z_i)$ with a fresh Gaussian $P$ of $k$ columns, $\ A_m = \Phi_\text{test}(\Phi^\top\Phi)^{-1}\Phi^\top$, $\ Q_m = 1 - p_i$; then $\tau = \overline{A}^\top$ times $\overline Q$, the two averaged **separately** over the networks.

# %%
def margin_one(P, x, y):
    """Margin of one network for one tile: the function whose gradient TRAK uses."""
    return margin(forward([p[None] for p in P], x[None, None])[0], y[None])[0]

def features(P, m, X, Y):
    """Gradients of the margin with respect to all parameters, one row per tile, for network m."""
    G = vmap(grad(margin_one), (None, 0, 0))([p[m] for p in P], X, Y)
    return torch.cat([(g.transpose(1, 2) if g.ndim == 3 else g).reshape(len(X), -1) for g in G], 1).double().numpy()

def spearman_columns(A, B):
    a, b = stats.rankdata(A, axis=0), stats.rankdata(B, axis=0)
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))

def lds(tau, truth, mask):
    """Spearman correlation over subsets for every test tile. tau: (train, test); truth: (subsets, test); mask: (subsets, train)."""
    # >>> SOLUTION
    return spearman_columns(mask @ tau, truth)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def reliability(out):
    """out: (seeds, subsets, test). Share of the variance of the seed mean that is due to the subset."""
    # >>> SOLUTION
    return 1 - out.var(0, ddof=1).mean(0) / len(out) / out.mean(0).var(0, ddof=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

GRADS = []                                                    # (train features, test features, 1 - p) of the 20 full-data networks
for m in range(20):
    GRADS.append((features(FULL, m, Xtr, Ytr), features(FULL, m, Xte, Yte), sigmoid(-margins([p[m:m + 1] for p in FULL], Xtr, Ytr)[0])))

def trak(grads, k=60, ridge=0.0, seed=0, joint=False, curvature=False):
    """TRAK scores (train, test). k = 0: no projection, ridge relative to the mean eigenvalue instead.
    joint: average the product A*Q instead of the factors; curvature: keep the diagonal p(1-p) in the Hessian."""
    A_sum, Q_sum, AQ_sum = 0.0, 0.0, 0.0
    for m, (G, G_test, q) in enumerate(grads):
        # >>> SOLUTION
        if k:
            P = np.random.default_rng(1000 * seed + m).standard_normal((G.shape[1], k))
            G, G_test = G @ P, G_test @ P
        H = (G * (q * (1 - q))[:, None]).T @ G if curvature else G.T @ G
        H[np.diag_indices(len(H))] += ridge * np.trace(H) / len(H)
        A = G_test @ np.linalg.solve(H, G.T)
        # === STUB
        #| raise NotImplementedError("TODO: A (test, train) from the projected features")
        # <<< END
        A_sum, Q_sum, AQ_sum = A_sum + A, Q_sum + q, AQ_sum + A * q
    n = len(grads)
    return (AQ_sum / n).T if joint else (A_sum / n * Q_sum / n).T

TRUTH = OUT.mean(0)
rel = reliability(OUT)
score = lambda tau: float(lds(tau, TRUTH, MASK).mean())
TAU = trak(GRADS)
results["a5"] = dict(reliability=float(rel.mean()), ceiling=float(np.sqrt(np.clip(rel, 0, 1)).mean()), trak=score(TAU))
print(f"reliability {results['a5']['reliability']:.3f}, ceiling {results['a5']['ceiling']:.3f}, TRAK (20 networks, k = 60) {results['a5']['trak']:.3f}")

# %% [markdown]
# **Competitors.** The product of gradients without the inverse; TracIn with checkpoints every 20 steps (given: it retrains 5 networks and keeps their states); the influence function of a **single** network (no projection, ridge instead, curvature kept); and two attributions that use no network at all: "same class", and "same class and same flight".

# %%
idx5 = torch.as_tensor(np.stack([batches(np.arange(N_TR), 20_000 + s) for s in range(5)], 1))
P0 = [torch.cat(q) for q in zip(*[init(1, 30_000 + s) for s in range(5)])]
_, CKPT = train(Xtr, Ytr, idx5, P0, keep=tuple(range(20, STEPS, 20)))
tracin = np.zeros((N_TR, 150))
for t, (P, _) in CKPT.items():
    for m in range(5):
        # >>> SOLUTION
        G, G_test = features(P, m, Xtr, Ytr), features(P, m, Xte, Yte)
        tracin += lr_at(t) * sigmoid(-margins([p[m:m + 1] for p in P], Xtr, Ytr)[0])[:, None] * (G @ G_test.T)
        # === STUB
        #| raise NotImplementedError("TODO: add this checkpoint's learning rate times (1 - p_i) times the product of gradients")
        # <<< END

same_class = (Ytr[:, None] == Yte[None]).double().numpy()
same_flight = (fl_tr[:, None] == fl_te[None]).astype(float)
table = {"random": np.random.default_rng(1).standard_normal((N_TR, 150)),
         "same class": same_class, "same class and flight": same_class * same_flight,
         "gradient product, 20 networks": sum(q[:, None] * (G @ Gt.T) for G, Gt, q in GRADS),
         "TracIn, 5 networks": tracin,
         "influence, 1 network": trak(GRADS[:1], k=0, ridge=0.1, curvature=True),
         "influence, 20 networks": trak(GRADS, k=0, ridge=0.1, curvature=True),
         "TRAK, 1 network": trak(GRADS[:1]), "TRAK, 5 networks": trak(GRADS[:5]), "TRAK, 20 networks": TAU}

def bootstrap_lds(taus, truth, mask, n_boot=200, seed=0):
    """Mean LDS of each attribution under resampling of the subsets (the same resamples for all)."""
    g, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        b = g.integers(0, len(mask), len(mask))
        out.append([lds(t, truth[b], mask[b]).mean() for t in taus])
    return np.array(out)

BOOT = bootstrap_lds(list(table.values()), TRUTH, MASK)
results["a5"]["table"] = {k: dict(lds=score(t), se_subsets=float(BOOT[:, j].std(ddof=1)), se_tiles=float(lds(t, TRUTH, MASK).std(ddof=1) / math.sqrt(150)))
                          for j, (k, t) in enumerate(table.items())}
for k, v in results["a5"]["table"].items():
    print(f"{k:32s} LDS {v['lds']:6.3f}   se over subsets {v['se_subsets']:.3f}, over test tiles {v['se_tiles']:.3f}")
names = list(table)
def paired(a, b):
    """Difference of two scores and its standard error over subsets; the same resamples serve both."""
    t = results["a5"]["table"]
    return dict(diff=t[a]["lds"] - t[b]["lds"], se=float((BOOT[:, names.index(a)] - BOOT[:, names.index(b)]).std(ddof=1)))
results["a5"]["trak20_minus_tracin"] = paired("TRAK, 20 networks", "TracIn, 5 networks")
results["a5"]["trak5_minus_tracin"] = paired("TRAK, 5 networks", "TracIn, 5 networks")
blocks = [lds(TAU, TRUTH[20 * b:20 * b + 20], MASK[20 * b:20 * b + 20]).mean() for b in range(5)]
results["a5"]["blocks_of_20"] = blocks
print("minus TracIn (5 networks), with se over subsets: TRAK 20", {k: round(v, 3) for k, v in results["a5"]["trak20_minus_tracin"].items()},
      " TRAK 5", {k: round(v, 3) for k, v in results["a5"]["trak5_minus_tracin"].items()})
print("TRAK, LDS from five separate groups of 20 subsets:", np.round(blocks, 3), " sd", round(float(np.std(blocks, ddof=1)), 3))

# %% [markdown]
# **Ablations (the TRAK claim of P4).** The score against the number of networks and the projection dimension; the separate average against the joint one; the curvature kept.

# %%
Ms, ks, ridges = (1, 2, 5, 10, 20), (5, 15, 30, 60, 100, 150, 200, 280), (0.001, 0.01, 0.1, 1.0, 10.0)
abl = dict(M=[float(np.mean([score(trak(GRADS[s:s + M])) for s in range(0, 20, M)])) for M in Ms],
           k=[score(trak(GRADS, k=k)) for k in ks], joint=score(trak(GRADS, joint=True)),
           curvature=[score(trak(GRADS, curvature=True, ridge=a)) for a in ridges], curvature_off=[score(trak(GRADS, ridge=a)) for a in ridges])
results["a5"]["ablation"] = dict(Ms=list(Ms), ks=list(ks), ridges=list(ridges), **abl)
print("networks", Ms, np.round(abl["M"], 3))
print("projection k", ks, np.round(abl["k"], 3))
print(f"factors averaged separately {score(TAU):.3f}, jointly {abl['joint']:.3f}")
print("ridge", ridges, " curvature p(1-p) kept", np.round(abl["curvature"], 3), " dropped", np.round(abl["curvature_off"], 3))
top = np.argsort(-TAU, axis=0)[:10]
results["a5"]["top10"] = dict(same_class=float(np.take_along_axis(same_class, top, 0).mean()), both=float(np.take_along_axis(same_class * same_flight, top, 0).mean()),
                              base_class=float(same_class.mean()), base_both=float((same_class * same_flight).mean()))
print("ten most helpful training tiles:", {k: round(v, 3) for k, v in results["a5"]["top10"].items()})

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
ax[0].plot(Ms, abl["M"], "o-"); ax[0].set(xlabel="networks averaged (k = 60)", ylabel="LDS", xscale="log")
ax[1].plot(ks, abl["k"], "o-"); ax[1].set(xlabel="projection dimension k (20 networks)")
for a in ax:
    a.axhline(results["a5"]["ceiling"], color="k", lw=0.8, ls="--")
ax[0].text(1, results["a5"]["ceiling"] - 0.05, "ceiling from seed noise")
fig.tight_layout(); plt.show()

# %% [markdown]
# ## A6. The library: `dattri`
#
# `dattri` needs the model as an `nn.Module`, a loss function, a target function, and a function that returns the probability of the correct class. For TRAK, loss and target are both the margin. The library draws its own projection; to compare number by number, the same projection matrix is read out of the library (by projecting the identity) and given to the formula of A5.
#
# The default projection dimension of the library is 512. Predict what that does with 300 training tiles before running the last line. Always pass `projector_kwargs` in full: in version 0.3.0 the constructor writes your values into a module-level dictionary, and the next attributor inherits them.

# %%
try:
    from dattri.algorithm.trak import TRAKAttributor
    from dattri.func.projection import random_project
    from dattri.task import AttributionTask
    HAVE_DATTRI = True
except ImportError:
    HAVE_DATTRI = False

class TileNet(nn.Module):
    """The same network as `forward`, for one model and patches (B, 16, 75)."""
    def __init__(self, P, m):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(75, 16), nn.Linear(16, 16), nn.Linear(16, 3)
        with torch.no_grad():
            for layer, W, b in zip((self.a, self.b, self.c), P[::2], P[1::2]):
                layer.weight.copy_(W[m].T); layer.bias.copy_(b[m])

    def forward(self, x):
        return self.c(Fn.silu(self.b(Fn.silu(self.a(x)))).mean(1))

results["a6"] = {"dattri": HAVE_DATTRI}
if HAVE_DATTRI:
    # The library loads each checkpoint INTO `shell`. A state_dict shares memory with its model, so the shell must
    # not be one of the networks: otherwise loading the second checkpoint silently overwrites the first.
    nets, shell = [TileNet(FULL, m) for m in range(5)], TileNet(FULL, 0)

    def f_margin(params, data):
        x, y = data
        return margin(functional_call(shell, params, x[None])[0], y)

    def p_correct(params, data):
        return torch.sigmoid(f_margin(params, data))

    task = AttributionTask(loss_func=f_margin, model=shell, checkpoints=[n.state_dict() for n in nets])
    loader = lambda X, Y: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=100, shuffle=False)

    def dattri_trak(k):
        kw = dict(proj_dim=k, proj_max_batch_size=32, proj_seed=0, device="cpu", proj_type="normal")
        att = TRAKAttributor(task=task, correct_probability_func=p_correct, device="cpu", projector_kwargs=kw)
        att.cache(loader(Xtr, Ytr))
        with torch.no_grad():
            return att.attribute(loader(Xte, Yte)).double().numpy(), kw

    tau_lib, kw = dattri_trak(60)
    A_sum, Q_sum = 0.0, 0.0
    for m, (G, G_test, q) in enumerate(GRADS[:5]):
        eye = torch.eye(G.shape[1])
        P = random_project(eye, len(eye), **kw)(eye, ensemble_id=m).double().numpy()
        B, B_test = G @ P, G_test @ P
        A_sum, Q_sum = A_sum + B_test @ np.linalg.solve(B.T @ B, B.T) / 5, Q_sum + q / 5
    own = (A_sum * Q_sum).T
    results["a6"].update(rel_difference=float(np.abs(own - tau_lib).max() / np.abs(own).max()), lds=score(tau_lib), lds_own_projection=results["a5"]["table"]["TRAK, 5 networks"]["lds"])
    print(f"largest difference between library and own formula, same projection: {results['a6']['rel_difference']:.1e} of the largest score")
    print(f"LDS, 5 networks, k = 60: dattri {results['a6']['lds']:.3f}, own projection {results['a6']['lds_own_projection']:.3f}")
    try:
        tau_512 = dattri_trak(512)[0]
        results["a6"]["lds_512"] = score(tau_512) if np.isfinite(tau_512).all() else None
        print("dattri with its default k = 512:", results["a6"]["lds_512"])
    except RuntimeError as err:
        results["a6"]["lds_512"] = None
        print("dattri with its default k = 512 fails:", type(err).__name__)

# %% [markdown]
# **Stop and explain.** (a) TRAK explains about half of the rank variation the score can see. What limits it from above, and how far is it from that limit? (b) Why does the score fall again for $k > 100$? (c) Two standard errors are printed for every score. Which one belongs to the statement "TRAK beats TracIn on this task", and what does neither of them contain? (d) Which statements of the TRAK paper are supported by A5, and which is not?

# %% [markdown] solution
# **Answer.** (a) The networks of the same subset differ because of their seeds. With 5 networks per subset the reliability is 0.70, so that even an attribution that knew the mean effect of every subset exactly would score about 0.84. TRAK reaches 0.50, which is 60 % of that.
# (b) With $k$ close to the number of tiles the projected features can fit any pattern on the training set: the matrix $\Phi(\Phi^\top\Phi)^{-1}\Phi^\top$ tends to the identity, and what is left is an interpolator with unstable coefficients. The projection to $k = 60$ acts as a regulariser. At the library's default of 512 the matrix is singular and the score is that of random numbers, without an error message.
# (c) The comparison needs the standard error of the paired *difference* over subsets: 0.140 ± 0.014. But that compares 20 networks with 5. At equal numbers of networks the lead is 0.024 ± 0.014, which is not established. Neither standard error contains the choice of the training set, the choice of the networks behind TRAK, or the fact that $k = 60$ is the best value on the same subsets that are used for scoring.
# (d) Supported: averaging over independently trained networks raises the score, from 0.19 to 0.50, and it is still rising at 20. Not supported in this small setting: that the curvature $p(1 - p)$ can be dropped at little cost. Keeping it gives 0.57 against 0.51 at ridge 0.1, and the influence function of a single network, with its curvature and without projection, scores 0.41 against 0.38 for TRAK with five. With 1539 parameters that computation is affordable; the projection exists for networks where it is not.

# %% [markdown]
# ## A7. Metagradients: differentiating one training run
#
# Fix everything about a training run: initialisation, batch order, learning rates. Its result is then a deterministic function of the 300 example weights $w$, and $\partial f(z;\theta_T(w))/\partial w_i$ is an ordinary derivative. Reverse mode computes it for all $i$ at once. With $s_t = (\theta_t, v_t)$ the state and $s_{t+1} = \Psi_t(s_t, w)$ the step:
#
# $$\mathbf a_T = \nabla_sf, \qquad \mathbf a_t = \Big(\frac{\partial\Psi_t}{\partial s}\Big)^\top\mathbf a_{t+1}, \qquad \frac{df}{dw} = \sum_t\Big(\frac{\partial\Psi_t}{\partial w}\Big)^\top\mathbf a_{t+1} .$$
#
# Because the forward pass is short, all states are kept in memory; storing few of them and replaying the rest is what makes the idea work at scale.
#
# 1. Write the backward recursion for 30 test tiles at once (30 copies of the same run).
# 2. Check one weight by a central difference.
# 3. Remove 1, 15, 60 and 150 random tiles (80 draws each, weight zero, **same** initialisation and batch order) and score four attributions against the actual change: the metagradient of this run; the influence function of this run's network (Gauss–Newton Hessian $+\,n\cdot$weight decay); TRAK averaged over the 20 other networks; the metagradient of a **different** run.

# %%
Q_T = 30                                                      # test tiles explained

def start(seed, M=1):
    return [p.expand(M, *p.shape[1:]).clone() for p in init(1, seed)]

def metagradient(seed_init, seed_batch):
    """df/dw (test tiles, training tiles) and the final parameters of one run."""
    idx = torch.as_tensor(batches(np.arange(N_TR), seed_batch))[:, None]
    P_end, states = train(Xtr, Ytr, idx, start(seed_init), keep=range(STEPS))
    copies = lambda S: [s.expand(Q_T, *s.shape[1:]).clone().requires_grad_(True) for s in S]
    P = copies(P_end)
    f = margin(forward(P, Xte[:Q_T, None]), Yte[:Q_T, None]).sum()
    adj = list(torch.autograd.grad(f, P)) + [torch.zeros_like(p) for p in P]      # adjoint of (theta, velocity)
    dw = torch.zeros(Q_T, N_TR)
    for t in reversed(range(STEPS)):
        # >>> SOLUTION
        P, V = copies(states[t][0]), copies(states[t][1])
        i = idx[t].expand(Q_T, -1)
        w = torch.ones(i.shape, requires_grad=True)
        P_next, V_next = sgd_step(P, V, Xtr[i], Ytr[i], w, t, create_graph=True)
        g = torch.autograd.grad(P_next + V_next, P + V + [w], grad_outputs=adj)
        adj = list(g[:-1])
        dw.scatter_add_(1, i, g[-1])
        # === STUB
        #| raise NotImplementedError("TODO: one backward step: new adj, and the contribution to dw")
        # <<< END
    return dw.double().numpy(), P_end

def rerun(W, seed_init, seed_batch):
    """Margins (runs, test tiles) of the same run with the example weights W (runs, training tiles)."""
    out = []
    for c in range(0, len(W), 20):
        w = torch.as_tensor(W[c:c + 20], dtype=torch.float32)
        idx = torch.as_tensor(batches(np.arange(N_TR), seed_batch))[:, None].expand(-1, len(w), -1)
        out.append(margins(train(Xtr, Ytr, idx, start(seed_init, len(w)), weights=w)[0], Xte[:Q_T], Yte[:Q_T]))
    return np.concatenate(out)

RUN, OTHER = (3, 7), (4, 8)
meta, P_run = metagradient(*RUN)
meta_other, _ = metagradient(*OTHER)
base = rerun(np.ones((1, N_TR)), *RUN)
W = np.ones((2, N_TR)); W[0, 5] += 0.05; W[1, 5] -= 0.05
fd = np.subtract(*rerun(W, *RUN)) / 0.1
G, G_test = features(P_run, 0, Xtr, Ytr), features(P_run, 0, Xte[:Q_T], Yte[:Q_T])
q = sigmoid(-margins(P_run, Xtr, Ytr)[0])
H = (G * (q * (1 - q))[:, None]).T @ G + N_TR * 1e-3 * np.eye(G.shape[1])
infl_run = G_test @ np.linalg.solve(H, G.T * q)
attributions = {"metagradient": meta, "influence, this network": infl_run, "TRAK, 20 networks": TAU[:, :Q_T].T, "metagradient, other run": meta_other}
results["a7"] = dict(fd_error=float(np.abs(fd - meta[:, 5]).max() / np.abs(fd).max()), removed={},
                     corr_runs=float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(meta, meta_other)])))
print(f"central difference against metagradient, tile 5: largest error {results['a7']['fd_error']:.1e} of the largest value")
print(f"correlation between the metagradients of two runs: {results['a7']['corr_runs']:.2f}")
g7 = np.random.default_rng(7)
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for a, k in zip(ax, (1, 15, 60, 150)):
    W = np.ones((80, N_TR))
    for j in range(80):
        W[j, g7.permutation(N_TR)[:k]] = 0
    change = rerun(W, *RUN) - base
    row = {name: float(spearman_columns(-(1 - W) @ t.T, change).mean()) for name, t in attributions.items()}
    pred = -(1 - W) @ meta.T
    row["slope"] = float((change * pred).sum() / (pred ** 2).sum())
    row["spread"] = float(change.std(0).mean())
    results["a7"]["removed"][str(k)] = row
    print(f"{k:4d} removed: LDS", {n: round(v, 3) for n, v in row.items() if n not in ("slope", "spread")}, f" slope of the metagradient {row['slope']:.2f}, sd of the change {row['spread']:.2f}")
    a.plot(pred[:, :6].ravel(), change[:, :6].ravel(), ".", ms=3); a.set(title=f"{k} removed", xlabel="metagradient prediction")
ax[0].set_ylabel("actual change of margin"); fig.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) The metagradient is exact. Why is its score below 1 even for a single removed tile? (b) The metagradient of another run, equally exact for that run, predicts this one badly. What does that say about the sentence "this training tile made the network predict orchard"? (c) Does the claim of the MAGIC paper reproduce here, and within which limits?

# %% [markdown] solution
# **Answer.** (a) It is the exact derivative at weight 1, and removing a tile is a step of length 1. The central difference agrees to 2 parts in 10 000; the removal of a whole tile scores 0.94 with a slope of 1.27, and the error grows with the number removed: 0.84 for 15 tiles, 0.74 for 60, 0.57 for 150. This is the limit of every first-order method, now without the other approximations.
# (b) The correlation between the metagradients of two runs is 0.23. Most of the effect of one tile on one margin belongs to this initialisation and this order of batches. The sentence is true of a run. If it is meant as a statement about the data and the training recipe, the quantity to attribute is the margin averaged over runs, and the uncertainty of the attribution includes the spread over runs.
# (c) For removals of up to 5 % of the tiles, and with the randomness of training fixed, the metagradient scores 0.84 to 0.94 where the influence function of the same network scores 0.48 to 0.55 and averaged TRAK 0.28 to 0.34. The direction of the claim reproduces. "Near-optimal" holds for a few tiles and not for half the training set, and not at all for a run with another seed.

# %% [markdown]
# ## A8. Planted label noise
#
# 10 % of the training labels are replaced by another class. Five detectors rank the training examples by suspicion:
#
# | Detector | Score |
# |---|---|
# | self-influence | effect of an example on its own margin: $\overline{\boldsymbol\phi_i^\top(\Phi^\top\Phi)^{-1}\boldsymbol\phi_i}\;\overline{(1 - p_i)}$ for the network, $q_i^2\,\mathbf x_i^\top H^{-1}\mathbf x_i$ for the convex model |
# | TracIn self-influence | $\sum_t\eta_t(1 - p_i)^2\lVert\nabla f(z_i)\rVert^2$ over checkpoints |
# | final loss | of the trained model |
# | mean loss | over checkpoints of training |
# | out-of-fold | margin from networks that did not see the tile (5 folds): the ingredient of confident learning, Week 3.2 |
#
# Two scores: area under the ROC curve (1 = perfect, 0.5 = chance), and the precision among the 10 % most suspicious examples (chance: 0.10). First the convex model of A2, 20 draws; then the tile network, 8 draws with 5 networks each.

# %%
def detector_scores(flipped, suspicion):
    k = int(flipped.sum())
    return roc_auc_score(flipped, suspicion), flipped[np.argsort(-suspicion)[:k]].mean()

def summary(rows):
    """rows: (draws, detectors, 2) -> means, standard errors."""
    rows = np.array(rows)
    return rows.mean(0), rows.std(0, ddof=1) / math.sqrt(len(rows))

def convex_detectors(X, y, lam, fold):
    theta = logistic_fit(X, y, lam)
    f = y * (X @ theta)
    q = sigmoid(-f)
    Hinv = np.linalg.inv((X * (q * (1 - q))[:, None]).T @ X + lam * np.eye(X.shape[1]))
    # >>> SOLUTION
    self_influence = q ** 2 * np.einsum("ij,jk,ik->i", X, Hinv, X)
    # === STUB
    #| self_influence = ...   # TODO: g_i^T H^-1 g_i
    # <<< END
    oof = np.zeros(len(y))
    for k in range(5):
        oof[fold == k] = (y * (X @ logistic_fit(X, y, lam, (fold != k).astype(float))))[fold == k]
    return {"self-influence": self_influence, "final loss": -f, "out-of-fold": -oof, "leverage alone": self_influence / q ** 2}

rows, lev_f = [], []
for r in range(20):
    g = np.random.default_rng(100 + r)
    X, y = spectra(N_TR, g)
    flipped = np.zeros(N_TR, bool); flipped[g.permutation(N_TR)[:30]] = True
    det = convex_detectors(design(X, X), np.where(flipped, -y, y), 1.0, g.permutation(N_TR) % 5)
    rows.append([detector_scores(flipped, s) for s in det.values()])
    lev_f.append(stats.spearmanr(det["leverage alone"], np.abs(det["final loss"]))[0])
mean, se = summary(rows)
diff = np.array(rows)[:, 0] - np.array(rows)[:, 1]
results["a8"] = {"corr_leverage_absf": float(np.mean(lev_f)), "convex": {k: dict(auroc=mean[j, 0], precision=mean[j, 1], auroc_se=se[j, 0], precision_se=se[j, 1]) for j, k in enumerate(det)},
                 "convex_self_minus_loss": dict(auroc=diff[:, 0].mean(), auroc_se=diff[:, 0].std(ddof=1) / math.sqrt(20), precision=diff[:, 1].mean(), precision_se=diff[:, 1].std(ddof=1) / math.sqrt(20))}
print(f"convex   rank correlation of leverage with |f|: {np.mean(lev_f):.2f}")
print("convex   self-influence minus final loss:", {k: round(v, 4) for k, v in results["a8"]["convex_self_minus_loss"].items()})
for j, k in enumerate(det):
    print(f"convex   {k:22s} AUROC {mean[j, 0]:.3f} ({se[j, 0]:.3f})  precision {mean[j, 1]:.3f} ({se[j, 1]:.3f})")

# %%
Xev, Yev, _ = make_tiles(1000, np.random.default_rng(88))
rows, acc, false_rare = [], [], []
keep_t = tuple(range(20, STEPS, 20))
for r in range(8):
    g = np.random.default_rng(200 + r)
    flipped = np.zeros(N_TR, bool); flipped[g.permutation(N_TR)[:30]] = True
    Ygiven = torch.as_tensor(np.where(flipped, (Ytr.numpy() + g.integers(1, 3, N_TR)) % 3, Ytr.numpy()))
    idx = torch.as_tensor(np.stack([batches(np.arange(N_TR), 40_000 + 10 * r + s) for s in range(5)], 1))
    P0 = [torch.cat(u) for u in zip(*[init(1, 50_000 + 10 * r + s) for s in range(5)])]
    P_end, states = train(Xtr, Ygiven, idx, P0, keep=keep_t)
    lev = qbar = tr_self = mean_loss = 0.0
    final = -margins(P_end, Xtr, Ygiven)
    for m in range(5):
        # >>> SOLUTION
        B = features(P_end, m, Xtr, Ygiven) @ g.standard_normal((1539, 60))
        lev = lev + np.einsum("ij,ij->i", B, np.linalg.solve(B.T @ B, B.T).T) / 5
        qbar = qbar + sigmoid(final[m]) / 5
        # === STUB
        #| raise NotImplementedError("TODO: accumulate lev (diagonal of the projected hat matrix) and qbar (1 - p_i)")
        # <<< END
    for t, (P, _) in states.items():
        mt = margins(P, Xtr, Ygiven)
        mean_loss = mean_loss + np.logaddexp(0, -mt).mean(0)
        for m in range(5):
            tr_self = tr_self + lr_at(t) * sigmoid(-mt[m]) ** 2 * (features(P, m, Xtr, Ygiven) ** 2).sum(1)
    fold = g.permutation(N_TR) % 5
    P_cv = train_pools(Xtr, Ygiven, [np.flatnonzero(fold != k) for k in range(5)] * 2, [60_000 + 10 * r + s for s in range(10)])
    M_cv = margins(P_cv, Xtr, Ygiven)
    oof = np.array([(M_cv[fold[i], i] + M_cv[fold[i] + 5, i]) / 2 for i in range(N_TR)])
    det = {"self-influence": lev * qbar, "TracIn self-influence": tr_self, "final loss": final.mean(0), "mean loss": mean_loss, "out-of-fold": -oof, "leverage alone": lev}
    rows.append([detector_scores(flipped, s) for s in det.values()])
    worst = np.argsort(-det["self-influence"])[:30]
    false_rare.append([(fl_tr[worst[~flipped[worst]]] == 3).sum(), (~flipped[worst]).sum()])

    def accuracy_without(drop):
        pool = np.setdiff1d(np.arange(N_TR), drop)
        return float((margins(train_pools(Xtr, Ygiven, [pool] * 5, [70_000 + 10 * r + s for s in range(5)]), Xev, Yev) > 0).mean())
    acc.append([accuracy_without([]), accuracy_without(g.permutation(N_TR)[:30]), accuracy_without(worst), accuracy_without(np.argsort(oof)[:30]), accuracy_without(np.flatnonzero(flipped))])
mean, se = summary(rows)
rows = np.array(rows)
results["a8"]["network"] = {k: dict(auroc=mean[j, 0], precision=mean[j, 1], auroc_se=se[j, 0], precision_se=se[j, 1]) for j, k in enumerate(det)}
results["a8"]["network_minus_loss"] = {k: dict(auroc=float((rows[:, j, 0] - rows[:, 2, 0]).mean()), auroc_se=float((rows[:, j, 0] - rows[:, 2, 0]).std(ddof=1) / math.sqrt(8)), precision=float((rows[:, j, 1] - rows[:, 2, 1]).mean()), se=float((rows[:, j, 1] - rows[:, 2, 1]).std(ddof=1) / math.sqrt(8))) for j, k in enumerate(det) if k != "final loss"}
acc_names = ["nothing removed", "30 random removed", "30 by self-influence", "30 by out-of-fold", "the 30 wrong labels removed"]
acc = np.array(acc)
results["a8"]["accuracy"] = {k: dict(mean=float(acc[:, j].mean()), se=float(acc[:, j].std(ddof=1) / math.sqrt(8))) for j, k in enumerate(acc_names)}
fr = np.array(false_rare).sum(0)
results["a8"]["false_flags"] = dict(rare=int(fr[0]), total=int(fr[1]), rare_share=float((fl_tr == 3).mean()))
for j, k in enumerate(det):
    print(f"network  {k:22s} AUROC {mean[j, 0]:.3f} ({se[j, 0]:.3f})  precision {mean[j, 1]:.3f} ({se[j, 1]:.3f})")
print("minus the final loss, AUROC (se), precision (se):", {k: tuple(round(v[c], 3) for c in ("auroc", "auroc_se", "precision", "se")) for k, v in results["a8"]["network_minus_loss"].items()})
print("test accuracy:", {k: round(v["mean"], 3) for k, v in results["a8"]["accuracy"].items()})
print("correct tiles flagged by self-influence:", results["a8"]["false_flags"])

# %% [markdown]
# **Stop and explain.** (a) Does self-influence beat the loss? Answer for both models, with the standard errors. (b) For the convex model self-influence is $q_i^2\,\mathbf x_i^\top H^{-1}\mathbf x_i$. Use the row "leverage alone" to explain the result of (a). (c) Which training tiles would you look at by hand, and why should the list not be deleted automatically?

# %% [markdown] solution
# **Answer.** (a) Convex model: no. The differences are 0.0003 ± 0.0005 in AUROC and $-0.012$ ± 0.008 in precision. Network: slightly. Against the final loss, $+0.011$ ± 0.002 in AUROC and $+0.042$ ± 0.023 in precision; but the plain loss averaged over training does as well ($+0.010$ ± 0.003 and $+0.075$ ± 0.022) and costs nothing. The claim of Koh & Liang, made for logistic regression on a spam corpus, does not reproduce for these spectra. The standard errors are over draws of the wrong labels, for one training set in the case of the network.
# (b) The loss is $\log(1 + e^{-f_i})$ and $q_i$ is an increasing function of it. Self-influence can therefore order the spectra differently from the loss only through the factor $\mathbf x_i^\top H^{-1}\mathbf x_i$, and that factor carries no useful signal here: alone it has an AUROC of 0.36, worse than chance. Wrongly labelled spectra pull $f$ towards zero, and examples with small $|f|$ have the largest weight $p(1 - p)$ in $H$, so that their directions are well determined (rank correlation of the factor with $|f|$: 0.66). In a text corpus with rare words the leverages differ far more between examples, and the factor may help; this lab does not test it.
# (c) The 30 tiles flagged by self-influence contain about 22 wrong labels and 8 right ones. Of the 66 right ones flagged in the 8 draws, 19 (29 %) come from the smallest flight, which has 10 % of the tiles: rare tiles look like errors. Deleting the list still raises the accuracy from 0.80 to 0.87 (0.91 if exactly the wrong labels are removed), and it thins out the flight that is already thinnest. Inspect the list, and correct labels instead of deleting tiles.

# %% [markdown]
# ## For your notes on your own problem
#
# This week has no part on your own data. Three questions to write down for the model you would train on your flights:
#
# 1. What would "remove one training example" mean: a pixel, a frame, a flight line, a flight? Which of these is the unit whose effect you need?
# 2. Which retraining would serve as your ground truth, how long does it take, and how many subsets can you afford?
# 3. Which error in your labels would *no* method of this lab find?

# %% [markdown] solution
# **Pointers.** (1) Neighbouring pixels and overlapping frames are near copies. Removing one of them changes little because its copies remain (problem P3), so single-pixel influence says "harmless" about a whole wrong flight. Use the group that shares the error, usually the flight. (2) With $m$ subsets the score has a sampling error of order $1/\sqrt m$ for one explained prediction; leave-one-flight-out needs as many trainings as flights and answers the question directly. (3) An error common to all labels, such as the calibration scale of the reference spectrometer: no example contradicts the others, every residual is small, and no removal changes anything. That is the calibration chain of Week 1.6, and it is found by a second reference, not by attribution.

# %%
save_results(results)
