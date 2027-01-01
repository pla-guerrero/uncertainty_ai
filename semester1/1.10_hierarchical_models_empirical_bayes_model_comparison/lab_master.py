# %% [markdown]
# # Lab 1.10 — Pooling, shrinkage and comparing models
#
# **Practice, 4.5 h.** Part A: calibration sessions as a hierarchy (no, complete and partial pooling; empirical and full Bayes); James–Stein; evidence, leave-one-out and stacking for three forward models. Part B: per-pixel response pooled across pixels, for both cameras.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.10` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results

rng = np.random.default_rng(110)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Eight calibration sessions
#
# The ratio of the two camera coefficients is measured in eight sessions. Work with its deviation from a nominal value, in percent. Session $j$ has a true deviation $\theta_j$ and yields $y_j \sim \mathcal N(\theta_j, s_j^2)$ with known $s_j$. The sessions differ for real (temperature, alignment): $\theta_j \sim \mathcal N(\mu, \tau^2)$.
#
# Three estimates of each $\theta_j$:
# - **no pooling**: $y_j$;
# - **complete pooling**: the weighted mean of all sessions;
# - **partial pooling**: the posterior mean given $\mu$ and $\tau$, $\hat\theta_j = (1 - B_j)\,y_j + B_j\,\mu$ with $B_j = s_j^2/(s_j^2 + \tau^2)$.
#
# Implement the weighted mean and the partial-pooling estimate (with $\mu$ replaced by its weighted estimate for the given $\tau$). First use the true $\tau$; compare the root-mean-square errors over 4000 simulated sets of sessions.

# %%
S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])     # percent
MU, TAU = 0.0, 0.15

def simulate_sessions(reps, tau=TAU):
    theta = MU + tau * rng.standard_normal((reps, S_J.size))
    return theta, theta + S_J * rng.standard_normal((reps, S_J.size))

def mu_hat(y, tau):
    """Precision-weighted mean of the sessions for a given tau; y has shape (reps, J)."""
    # >>> SOLUTION
    w = 1 / (S_J**2 + tau**2)
    return (y * w).sum(axis=-1) / w.sum()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def partial_pooling(y, tau):
    # >>> SOLUTION
    B = S_J**2 / (S_J**2 + tau**2)
    return (1 - B) * y + B * np.asarray(mu_hat(y, tau))[..., None]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

theta, y = simulate_sessions(4000)
rmse = lambda est: float(np.sqrt(np.mean((est - theta) ** 2)))
results["a1"] = dict(none=rmse(y), complete=rmse(np.repeat(mu_hat(y, 0.0)[:, None], S_J.size, axis=1)),
                     partial=rmse(partial_pooling(y, TAU)), shrinkage=(S_J**2 / (S_J**2 + TAU**2)).tolist())
print(f"rmse of the session estimates (percent): no pooling {results['a1']['none']:.4f},"
      f" complete {results['a1']['complete']:.4f}, partial with the true tau {results['a1']['partial']:.4f}")
print("shrinkage factors B_j:", np.round(results["a1"]["shrinkage"], 2))

# %% [markdown]
# ## A2. Nobody knows $\tau$
#
# Marginally, $y_j \sim \mathcal N(\mu, s_j^2 + \tau^2)$. Two ways to deal with the unknown $\tau$:
#
# - **empirical Bayes**: maximise the marginal likelihood over $\tau$ (with $\mu$ at its weighted estimate) and plug the maximiser in;
# - **full Bayes**: put a prior on $\tau$ (half-normal, scale 0.5 %), integrate $\mu$ out under a flat prior, and keep the whole posterior of $\tau$.
#
# 1. Implement the profile log marginal likelihood on a grid of $\tau$.
# 2. Over the 4000 simulated data sets: how often is the empirical-Bayes estimate exactly zero? What is the error of partial pooling with the plugged-in $\hat\tau$?
# 3. For the first data set: the posterior of $\tau$ and the predictive standard deviation of the **next** session's true deviation, by both routes.

# %%
TAU_GRID = np.linspace(0.0, 0.8, 161)

def profile_loglik(y, tau_grid=TAU_GRID):
    """Log marginal likelihood at mu_hat(tau), for each tau; y has shape (reps, J). Returns (reps, len(tau_grid))."""
    # >>> SOLUTION
    out = np.empty((y.shape[0], tau_grid.size))
    for k, tau in enumerate(tau_grid):
        v = S_J**2 + tau**2
        m = mu_hat(y, tau)[:, None]
        out[:, k] = -0.5 * np.sum(np.log(v)) - 0.5 * np.sum((y - m) ** 2 / v, axis=1)
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ll = profile_loglik(y)
tau_eb = TAU_GRID[np.argmax(ll, axis=1)]
est_eb = np.stack([partial_pooling(y[i], tau_eb[i]) for i in range(len(y))])
results["a2"] = dict(frac_zero=float(np.mean(tau_eb == 0)), tau_eb_median=float(np.median(tau_eb)), rmse_eb=rmse(est_eb))
print(f"empirical Bayes: tau-hat is exactly zero in {100 * results['a2']['frac_zero']:.0f} % of data sets; median {np.median(tau_eb):.3f} (truth {TAU})")
print(f"rmse of partial pooling with tau-hat: {results['a2']['rmse_eb']:.4f}")

# %%
y0 = y[0]
# >>> SOLUTION
log_post = np.empty_like(TAU_GRID)
for k, tau in enumerate(TAU_GRID):
    v = S_J**2 + tau**2
    m = mu_hat(y0[None, :], tau)[0]
    # integrating mu out under a flat prior adds -0.5 log(sum of weights)
    log_post[k] = -0.5 * np.sum(np.log(v)) - 0.5 * np.sum((y0 - m) ** 2 / v) - 0.5 * np.log(np.sum(1 / v)) + stats.halfnorm.logpdf(tau, scale=0.5)
post = np.exp(log_post - log_post.max())
post /= post.sum()
cdf = np.cumsum(post)
tau_median, tau_95 = float(np.interp(0.5, cdf, TAU_GRID)), float(np.interp(0.95, cdf, TAU_GRID))
var_mu = 1 / np.array([np.sum(1 / (S_J**2 + t**2)) for t in TAU_GRID])
pred_sd_full = float(np.sqrt(np.sum(post * (TAU_GRID**2 + var_mu))))
pred_sd_eb = float(np.sqrt(tau_eb[0] ** 2 + 1 / np.sum(1 / (S_J**2 + tau_eb[0] ** 2))))
# === STUB
#| post = ...          # TODO: normalised posterior of tau on TAU_GRID (flat prior on mu integrated out, half-normal prior on tau)
#| tau_median = tau_95 = ...
#| pred_sd_full = ...  # TODO: sd of the next session's theta, averaging tau^2 + var(mu | tau) over the posterior
#| pred_sd_eb = ...    # TODO: the same with tau fixed at its empirical-Bayes value
# <<< END
results["a2"].update(tau_eb_first=float(tau_eb[0]), tau_median=tau_median, tau_95=tau_95, pred_sd_full=pred_sd_full, pred_sd_eb=pred_sd_eb)
print(f"first data set: tau-hat {tau_eb[0]:.3f}; posterior median {tau_median:.3f}, 95 % below {tau_95:.3f}")
print(f"predictive sd of the next session's deviation: full Bayes {pred_sd_full:.3f} %, empirical Bayes {pred_sd_eb:.3f} %")
plt.figure(figsize=(5, 3)); plt.plot(TAU_GRID, post / (TAU_GRID[1] - TAU_GRID[0])); plt.axvline(TAU, color="k", lw=0.6); plt.axvline(tau_eb[0], color="C1", ls="--")
plt.xlabel("tau (percent)"); plt.ylabel("posterior density"); plt.show()

# %% [markdown]
# **Stop and explain.** The budget of Week 1.6 needs the differential calibration uncertainty for the *next* flight. Which number above is it? Why is the empirical-Bayes figure dangerous here, and for which quantity is empirical Bayes perfectly adequate?

# %% [markdown] solution
# **Answer.** The next flight uses a calibration made in some session, and the camera's true ratio on that day is a new draw from the population of sessions: its uncertainty is the predictive standard deviation, dominated by $\tau$. With eight sessions $\tau$ is poorly determined: the marginal likelihood is flat near zero and its maximum sits exactly at zero in a substantial fraction of data sets, which would mean "sessions do not differ at all" and a predictive uncertainty that contains only the error of the mean. The full posterior keeps the plausible larger values of $\tau$ and gives a predictive width that is honest about not knowing it. For the session means themselves, empirical Bayes is fine: the shrunken estimates are nearly as accurate with $\hat\tau$ as with the true $\tau$, because an error in $\tau$ changes the shrinkage factors only a little. Point estimates of the groups are robust to the hyperparameter; the spread of future groups is not.

# %% [markdown]
# ## A3. James–Stein
#
# $X \sim \mathcal N(\boldsymbol\theta, I_p)$. The obvious estimate of $\boldsymbol\theta$ is $X$, with risk $\mathbb E\lVert X - \boldsymbol\theta\rVert^2 = p$. The James–Stein estimator shrinks towards the origin,
#
# $$\hat{\boldsymbol\theta}_\text{JS} = \Big(1 - \frac{p - 2}{\lVert X\rVert^2}\Big)X,$$
#
# and the notes show its risk is $p - (p - 2)^2\,\mathbb E\big[1/\lVert X\rVert^2\big]$: smaller than $p$ for every $\boldsymbol\theta$ when $p \ge 3$.
#
# Implement the estimator and its positive-part version (the factor is not allowed to become negative). Estimate the risks by simulation for $p = 10$ at $\lVert\boldsymbol\theta\rVert = 0, 2, 5, 20$ and compare with the formula.

# %%
def james_stein(x, positive_part=False):
    """x has shape (reps, p)."""
    # >>> SOLUTION
    p = x.shape[1]
    factor = 1 - (p - 2) / np.sum(x**2, axis=1, keepdims=True)
    if positive_part:
        factor = np.maximum(factor, 0.0)
    return factor * x
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

P_DIM = 10
results["a3"] = {}
print(f"{'norm':>5s} {'risk of X':>10s} {'James-Stein':>12s} {'formula':>9s} {'positive part':>14s}")
for norm in (0.0, 2.0, 5.0, 20.0):
    th = np.zeros(P_DIM); th[0] = norm
    x = th + rng.standard_normal((200_000, P_DIM))
    risk = lambda est: float(np.mean(np.sum((est - th) ** 2, axis=1)))
    formula = P_DIM - (P_DIM - 2) ** 2 * float(np.mean(1 / np.sum(x**2, axis=1)))
    results["a3"][str(norm)] = dict(mle=risk(x), js=risk(james_stein(x)), formula=formula, js_plus=risk(james_stein(x, True)))
    r = results["a3"][str(norm)]
    print(f"{norm:5.0f} {r['mle']:10.3f} {r['js']:12.3f} {formula:9.3f} {r['js_plus']:14.3f}")

# %% [markdown]
# **Stop and explain.** The ten coordinates may be unrelated quantities (ten different cameras, or a gain, a temperature and a price). Shrinking them towards a common point still lowers the total squared error. What is the catch, and when is the gain worth having?

# %% [markdown] solution
# **Answer.** The guarantee is for the **sum** of squared errors over all coordinates, not for each one. A coordinate far from the shrinkage point is made worse so that the rest are made better; if you care about one particular quantity, the theorem promises you nothing. The gain is large when the true values lie close to the point shrunk towards, compared with the noise (at the origin the risk is 2 instead of 10), and vanishes when they are far (at a norm of 20, almost nothing). So the choice of the point matters in practice though not for the theorem: shrinking pixel gains towards their mean helps because pixels are alike; shrinking a gain towards a price does not hurt the total much and does not help either. A hierarchical model is James–Stein with the shrinkage point and strength estimated from the data, and with a reason for both.

# %% [markdown]
# ## A4. Three forward models, none of them right
#
# Sixty observations of the in-band radiance of a vegetated target. The truth: the band depth falls with the squared field angle $\theta^2$ and rises with time $t$,
# $L_\text{in} = d\,L_\text{out} + F(1 - d)$, $d = 0.40 - 0.0035\,\theta^2 + 0.00035\,t$, noise 0.3.
#
# Three candidate forward models, all linear in their parameters:
# - **M1**: constant depth. Features $(1, L_\text{out})$.
# - **M2**: depth depends on the angle. Features $(1, L_\text{out}, \theta^2 L_\text{out})$.
# - **M3**: depth drifts in time. Features $(1, L_\text{out}, t\,L_\text{out})$.
#
# The model with both terms is deliberately not offered.
#
# 1. Compute each model's log evidence (Week 1.9) and the Bayesian-model-averaging weights.
# 2. Compute each model's leave-one-out predictive density for every observation by refitting without it.
# 3. Find the **stacking** weights: the point on the simplex that maximises $\sum_i \log\sum_k w_k\,p_k(y_i \mid y_{-i})$. The fixed-point iteration $w_k \leftarrow \frac1n\sum_i w_k p_{ik}/\sum_l w_l p_{il}$ converges to it.
# 4. Score all combinations on 2000 fresh observations by the mean log predictive density.

# %%
SIG_Y = 0.3

def make_data(n):
    L_out = rng.uniform(120, 190, n)
    th2 = rng.uniform(0, 2.25, n)
    t = rng.uniform(0, 20, n)
    d = 0.40 - 0.0035 * th2 + 0.00035 * t
    y = d * L_out + 1.5 * (1 - d) + SIG_Y * rng.standard_normal(n)
    feats = {"M1": np.column_stack([np.ones(n), L_out]),
             "M2": np.column_stack([np.ones(n), L_out, th2 * L_out]),
             "M3": np.column_stack([np.ones(n), L_out, t * L_out])}
    return feats, y

PRIOR_MEAN = {"M1": [0.0, 0.4], "M2": [0.0, 0.4, 0.0], "M3": [0.0, 0.4, 0.0]}
PRIOR_SD = {"M1": [5.0, 0.1], "M2": [5.0, 0.1, 0.01], "M3": [5.0, 0.1, 0.001]}

def fit(X, y, name):
    m0, V0_inv = np.array(PRIOR_MEAN[name]), np.diag(1 / np.array(PRIOR_SD[name]) ** 2)
    VN = np.linalg.inv(V0_inv + X.T @ X / SIG_Y**2)
    return VN @ (V0_inv @ m0 + X.T @ y / SIG_Y**2), VN

def predictive_density(X_new, y_new, mN, VN):
    sd = np.sqrt(SIG_Y**2 + np.einsum("ij,jk,ik->i", X_new, VN, X_new))
    return stats.norm.pdf(y_new, X_new @ mN, sd)

def log_evidence(X, y, name):
    m0, V0 = np.array(PRIOR_MEAN[name]), np.diag(np.array(PRIOR_SD[name]) ** 2)
    return float(stats.multivariate_normal(X @ m0, SIG_Y**2 * np.eye(len(y)) + X @ V0 @ X.T).logpdf(y))

def loo_densities(X, y, name):
    """p(y_i | y_{-i}) for every i, by refitting without observation i."""
    # >>> SOLUTION
    out = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        mN, VN = fit(X[keep], y[keep], name)
        out[i] = predictive_density(X[i:i + 1], y[i:i + 1], mN, VN)[0]
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def stacking_weights(P, iterations=2000):
    """P has shape (n, K): leave-one-out densities. Returns the weights on the simplex."""
    # >>> SOLUTION
    w = np.full(P.shape[1], 1 / P.shape[1])
    for _ in range(iterations):
        w = np.mean(w * P / (P @ w)[:, None], axis=0)
    return w
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

NAMES = ["M1", "M2", "M3"]
feats, y_tr = make_data(60)
logev = np.array([log_evidence(feats[k], y_tr, k) for k in NAMES])
w_bma = np.exp(logev - logev.max()); w_bma /= w_bma.sum()
P_loo = np.column_stack([loo_densities(feats[k], y_tr, k) for k in NAMES])
w_stack = stacking_weights(P_loo)
feats_te, y_te = make_data(2000)
P_te = np.column_stack([predictive_density(feats_te[k], y_te, *fit(feats[k], y_tr, k)) for k in NAMES])
score = lambda w: float(np.mean(np.log(P_te @ w)))
results["a4"] = dict(log_evidence=logev.tolist(), w_bma=w_bma.tolist(), loo_log_score=np.mean(np.log(P_loo), axis=0).tolist(),
                     w_stack=w_stack.tolist(), test_single=[score(np.eye(3)[k]) for k in range(3)],
                     test_bma=score(w_bma), test_stack=score(w_stack))
print("log evidence         :", np.round(logev, 1), " -> BMA weights", np.round(w_bma, 3))
print("LOO mean log density :", np.round(results["a4"]["loo_log_score"], 3), " -> stacking weights", np.round(w_stack, 3))
print("test mean log density: single models", np.round(results["a4"]["test_single"], 3),
      f"  BMA {results['a4']['test_bma']:.3f}   stacking {results['a4']['test_stack']:.3f}")

# %% [markdown]
# **Stop and explain.** Model averaging puts all its weight on one model; stacking mixes two and predicts better. Why does averaging by evidence behave like model *selection* here, and which assumption does it make that stacking does not?

# %% [markdown] solution
# **Answer.** Evidence weights are posterior probabilities of the models under the assumption that exactly one of them generated the data. Log evidences grow in proportion to the number of observations, so their differences soon reach tens, and the weights collapse onto the model closest to the truth in the Kullback–Leibler sense, however wrong it is. That is correct if the truth is in the list and wasteful if it is not: here each of M2 and M3 describes a real effect the other lacks, and a mixture of their predictive distributions covers more of the truth than either. Stacking does not ask which model is true; it asks which combination predicts held-out data best, and leave-one-out provides the held-out data. The mixture is still not the model with both effects: it widens the prediction where the two disagree instead of getting the mean right. When the candidates point to a missing model, build it.

# %% [markdown]
# ## Part B — Per-pixel response, pooled across pixels
#
# **Own data, about 1 h.** Each pixel has its own response. Estimated from a few frames it is noisy; pooled over all pixels it ignores real differences. The hierarchical model does both jobs: pixel responses $g_p \sim \mathcal N(\mu, \tau^2)$ (relative to the frame mean, $\tau$ is the response non-uniformity) and estimates $\hat g_p \sim \mathcal N(g_p, s_p^2)$.
#
# The cell fits a straight line of signal against exposure time (exposure series) or against reference radiance (calibration levels) for every pixel, and returns the relative slope of each pixel with its standard uncertainty.
#
# 1. Estimate $\tau$ by the method of moments: the variance of the estimates over pixels is $\tau^2$ plus the mean $s_p^2$.
# 2. Compute the shrinkage factor and the partially pooled map.
# 3. Repeat with only the three shortest exposures (or lowest levels), where each pixel's estimate is much noisier.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")

def per_pixel_slopes(cam, n_points=None):
    """Relative per-pixel slope (mean 1) and its standard uncertainty, from the exposure series or the calibration levels."""
    series = [e for e in data.load_exposure_series() if e["camera"] == cam]
    if series:
        x = np.array([e["exposure_s"] for e in series])
        S = np.stack([e["frames"].mean(axis=0) - (e["dark"].mean(axis=0) if e["dark"] is not None else 0.0) for e in series])
        var = np.stack([e["frames"].var(axis=0, ddof=1) / len(e["frames"]) for e in series])
    else:
        lv = [l for l in data.load_calibration() if l.camera == cam]
        x = np.array([l.radiance_ref for l in lv])
        S = np.stack([l.frames.mean(axis=0) - l.dark_level() for l in lv])
        var = np.stack([l.frames.var(axis=0, ddof=1) / len(l.frames) for l in lv])
    order = np.argsort(x)[:n_points]
    x, S = x[order], S[order]
    s2 = np.maximum(var[order].mean(axis=(1, 2)), 1e-12)          # pooled over pixels: one noise variance per level
    w = 1 / s2
    xm = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xm) ** 2)
    slope = np.tensordot(w * (x - xm), S, axes=(0, 0)) / sxx
    return slope / slope.mean(), np.full(slope.shape, np.sqrt(1 / sxx) / slope.mean())

def pool_pixels(g, s):
    """Return (tau, shrinkage factor B, partially pooled map)."""
    # >>> SOLUTION
    tau2 = max(float(g.var(ddof=1) - np.mean(s**2)), 0.0)
    B = s**2 / (s**2 + tau2) if tau2 > 0 else np.ones_like(s)
    return np.sqrt(tau2), B, (1 - B) * g + B * g.mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

own = dict(standin=data.using_standin(), cameras={})
for cam in ("in", "out"):
    entry = {}
    for label, n_points in (("all", None), ("three", 3)):
        g, s = per_pixel_slopes(cam, n_points)
        tau, B, pooled = pool_pixels(g, s)
        entry[label] = dict(tau=float(tau), s_median=float(np.median(s)), B_median=float(np.median(B)),
                            sd_raw=float(g.std()), sd_pooled=float(pooled.std()))
        print(f"camera {cam}, {label:5s} points: per-pixel noise {100 * np.median(s):.3f} %, scatter over pixels {100 * g.std():.3f} %,"
              f" tau {100 * tau:.3f} %, shrinkage {np.median(B):.2f}")
    own["cameras"][cam] = entry
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Is your per-pixel response determined by the data (shrinkage near 0) or by the pooling (near 1)?
# - The two cameras have their own $\tau$. Are they similar? Would you pool the hyperparameter across cameras?
# - A flat field shrunk too little prints noise into every frame; shrunk too much it leaves the fixed pattern in. Which error is worse for $F$, given Week 1.5?

# %% [markdown] solution
# **Pointers.** With the stand-in and all eleven exposures, each pixel's slope is known to under a tenth of a percent and the non-uniformity is about 1 %: the shrinkage factor is 0.01 and pooling changes nothing. With the three shortest exposures alone, the per-pixel noise (0.67 %) is comparable to the non-uniformity: the raw map scatters by 1.19 % although the true pattern is 0.99 %, and a third of each pixel's deviation is shrunk away. Note that $\tau$ is recovered correctly in both cases: the hierarchy separates real differences from noise even when single pixels cannot. The two cameras come out alike, as they should for the same sensor model; pooling the hyperparameter across cameras is reasonable for sensors of one type and is itself a hierarchical assumption one level up. For $F$, an error of the flat field is differential between the cameras and is amplified by about 100 (Week 1.6, cumulative problem), so too little shrinkage prints noise into every frame and too much leaves the fixed pattern in; the shrinkage factor is the minimum-variance compromise, and it is computed, not chosen.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
