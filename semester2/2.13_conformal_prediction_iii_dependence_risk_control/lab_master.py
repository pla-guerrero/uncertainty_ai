# %% [markdown]
# # Lab 2.13 — Conformal prediction III: dependence, risk control, predictive distributions
#
# **Practice, 5.5 h.** Part A, from scratch in numpy: spatial dependence and what blocking repairs (A1, 1.5 h); conformal risk control for a mask of shaded pixels, and learn-then-test (A2, 1.5 h); a conformal predictive distribution scored by CRPS (A3, 1 h); a prediction-powered field mean of $F$ (A4, 1 h). Part L (30 min): the risk control with MAPIE.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.13` marks it.
#
# **What is synthetic here.** Everything. All fields, tiles, classifiers and plots are teaching models generated in this notebook, with assumed sizes of the errors. The truth is known because it was put in. Nothing below is a statement about a real instrument or canopy.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal, stats
from sklearn.linear_model import LogisticRegression

from uqcourse.evaluation import crps_ensemble, crps_gaussian, pit_uniformity
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene

rng = np.random.default_rng(213)
np.set_printoptions(precision=4, suppress=True)
results = {}
ALPHA = 0.10

def rank(n, alpha):
    """k = ceil((n + 1)(1 - alpha)) of Week 2.11, guarded against round-off."""
    return int(np.ceil(np.round((n + 1) * (1 - alpha), 9)))

def exp_factor(m, a):
    """Cholesky factor of the covariance exp(-h/a) on an m x m grid (unit variance)."""
    ij = np.stack(np.meshgrid(np.arange(m), np.arange(m), indexing="ij"), -1).reshape(-1, 2).astype(float)
    h = np.sqrt(((ij[:, None] - ij[None]) ** 2).sum(-1))
    return np.linalg.cholesky(np.exp(-h / a) + 1e-9 * np.eye(m * m))

# %% [markdown]
# ## A1. Plots, not pixels
#
# **The teaching model.** A prediction of $F$ is checked on $K$ reference plots of $10 \times 10$ pixels. Within a plot the prediction error is $e = g(s) + \varepsilon$: a structured part with standard deviation 0.30 and covariance $e^{-h/a}$, $a = 20$ pixels (longer than the plot), and independent noise with standard deviation 0.10. Different plots are independent. The score is $S = |e|$ and $\alpha = 0.1$.
#
# Four ways to calibrate on the $K \times 100$ scores:
#
# - **pooled**: the split-conformal quantile of all $100K$ scores, as if they were $100K$ exchangeable points;
# - **one pixel per plot**: $K$ scores, one pixel chosen at random in each plot;
# - **weighted**: every pixel gets mass $\frac{1}{(K+1)m}$ and a point at $+\infty$ gets mass $\frac{1}{K+1}$; $\hat q$ is the $(1-\alpha)$ quantile of this distribution (notes, Result 2);
# - **whole plot**: the score of a plot is the 90th smallest of its 100 absolute errors, and $\hat q$ is the conformal quantile of $K$ plot scores.
#
# 1. Implement `q_pooled`, `q_one`, `q_weighted`, `q_plot`. Input: an array `S` of shape `(reps, K, m)`. Output: `(reps,)`.
# 2. For $K = 5, 10, 20, 40$, estimate the coverage of `q_pooled` on a held-out pixel **of the calibration plots**, and of all four on the pixels of a **new plot**. For `q_plot` also compute the fraction of new plots in which at least 90 of 100 pixels are covered.

# %%
M_SIDE, M_PIX, RANGE = 10, 100, 20.0
SIG_S, SIG_N = 0.30, 0.10
CHOL = exp_factor(M_SIDE, RANGE).astype(np.float32)

def draw_plots(reps, K, rng):
    """Prediction errors of K independent plots, shape (reps, K, 100)."""
    z = rng.standard_normal((reps * K, M_PIX), dtype=np.float32)
    e = SIG_S * z @ CHOL.T + SIG_N * rng.standard_normal((reps * K, M_PIX), dtype=np.float32)
    return e.reshape(reps, K, M_PIX)

def kth(a, k):
    """k-th smallest along the last axis, +inf if k exceeds its length."""
    return np.full(a.shape[:-1], np.inf) if k > a.shape[-1] else np.partition(a, k - 1, axis=-1)[..., k - 1]

def q_pooled(S, alpha):
    # >>> SOLUTION
    flat = S.reshape(len(S), -1)
    return kth(flat, rank(flat.shape[1], alpha))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def q_one(S, alpha, rng):
    # >>> SOLUTION
    reps, K, m = S.shape
    pick = rng.integers(0, m, (reps, K))
    return kth(np.take_along_axis(S, pick[..., None], axis=2)[..., 0], rank(K, alpha))
    # === STUB
    #| raise NotImplementedError("TODO: choose one pixel per plot at random, then the conformal quantile of K scores")
    # <<< END

def q_weighted(S, alpha):
    # >>> SOLUTION
    reps, K, m = S.shape
    k = int(np.ceil(np.round((1 - alpha) * (K + 1) * m, 6)))      # smallest count with mass k / ((K+1) m) >= 1 - alpha
    return kth(S.reshape(reps, -1), k)
    # === STUB
    #| raise NotImplementedError("TODO: how many pixels are needed to collect a mass of 1 - alpha?")
    # <<< END

def q_plot(S, alpha, content=0.9):
    # >>> SOLUTION
    m = S.shape[2]
    return kth(kth(S, int(np.ceil(content * m))), rank(S.shape[1], alpha))
    # === STUB
    #| raise NotImplementedError("TODO: one score per plot, then the conformal quantile of K scores")
    # <<< END

def coverage_table(K, reps, rng, chunk=500):
    hit = {k: [] for k in ("same_plots", "pooled", "one", "weighted", "plot", "plot_event", "pooled_by_plot", "pooled_full")}
    width = {k: [] for k in ("pooled", "one", "weighted", "plot")}
    for _ in range(reps // chunk):
        S = np.abs(draw_plots(chunk, K + 1, rng))
        cal, new = S[:, :K], S[:, K]
        hold = rng.integers(0, M_PIX)                                   # one pixel position withheld in plot 0
        kept = np.delete(cal.reshape(chunk, -1), hold, axis=1)
        hit["same_plots"].append(cal[:, 0, hold] <= kth(kept, rank(kept.shape[1], ALPHA)))
        for name, q in (("pooled", q_pooled(cal, ALPHA)), ("one", q_one(cal, ALPHA, rng)),
                        ("weighted", q_weighted(cal, ALPHA)), ("plot", q_plot(cal, ALPHA))):
            c = (new <= q[:, None]).mean(axis=1)                        # fraction of the new plot that is covered
            hit[name].append(c); width[name].append(2 * q)
            if name == "plot": hit["plot_event"].append(c >= 0.9 - 1e-6)
            if name == "pooled": hit["pooled_by_plot"].append(c < 0.5); hit["pooled_full"].append(c > 0.95)
    out = {k: float(np.mean(np.concatenate(v))) for k, v in hit.items()}
    out["median_width"] = {k: float(np.median(np.concatenate(v))) for k, v in width.items()}
    return out

results["a1"] = {"K": {}}
print(f"{'K':>3s} {'pixel of same plots':>20s} | new plot: {'pooled':>7s} {'one':>7s} {'weighted':>9s} {'plot':>7s} | {'P(>=90 % of plot)':>17s}")
for K in (5, 10, 20, 40):
    r = coverage_table(K, 20_000 if K <= 10 else 10_000, rng)
    results["a1"]["K"][str(K)] = r
    print(f"{K:3d} {r['same_plots']:20.3f} | {'':9s} {r['pooled']:7.3f} {r['one']:7.3f} {r['weighted']:9.3f} {r['plot']:7.3f} | {r['plot_event']:17.3f}")
print("median widths:", {K: {k: round(v, 2) for k, v in r["median_width"].items()} for K, r in results["a1"]["K"].items()})
print("fraction of new plots with less than half of their pixels covered (pooled):",
      {K: round(r["pooled_by_plot"], 3) for K, r in results["a1"]["K"].items()},
      "and with more than 95 %:", {K: round(r["pooled_full"], 3) for K, r in results["a1"]["K"].items()})

# %% [markdown]
# **The limits of blocking.** (i) All plots of a flight also share a flight effect with standard deviation 0.40. Calibrate the one-pixel-per-plot rule, which is exact, on $K = 20$ plots of one flight and test on a new plot of the same flight, and on a plot of another flight. (ii) Dependence in time: 99 consecutive values of a stationary series $x_t = \phi x_{t-1} + w_t$ with unit variance calibrate $|x|$ for the next value.

# %%
def flight_experiment(reps, K, sd_flight, rng, chunk=500):
    same, other = [], []
    for _ in range(reps // chunk):
        e = draw_plots(chunk, K + 2, rng)
        b = sd_flight * rng.standard_normal((chunk, 2), dtype=np.float32)
        # >>> SOLUTION
        q = q_one(np.abs(e[:, :K] + b[:, :1, None]), ALPHA, rng)
        same.append(np.abs(e[:, K] + b[:, :1]) <= q[:, None])
        other.append(np.abs(e[:, K + 1] + b[:, 1:]) <= q[:, None])
        # === STUB
        #| q = ...                # TODO: calibrate on plots 0..K-1, all with flight effect b[:, 0]
        #| same.append(...)       # TODO: plot K, same flight effect
        #| other.append(...)      # TODO: plot K + 1, flight effect b[:, 1]
        # <<< END
    return float(np.mean(np.concatenate(same))), float(np.mean(np.concatenate(other)))

same, other = flight_experiment(10_000, 20, 0.40, rng)
results["a1"]["flight"] = dict(same=same, other=other)
print(f"one pixel per plot, 20 plots of one flight: new plot, same flight {same:.3f}; another flight {other:.3f}")

results["a1"]["time"] = {}
for phi in (0.0, 0.9, 0.99):
    reps, n = 40_000, 99
    w = rng.standard_normal((reps, n + 1)); w[:, 1:] *= np.sqrt(1 - phi**2)
    x = signal.lfilter([1.0], [1.0, -phi], w, axis=1)
    c = float(np.mean(np.abs(x[:, n]) <= kth(np.abs(x[:, :n]), rank(n, ALPHA))))
    results["a1"]["time"][str(phi)] = c
    print(f"time series, phi = {phi:4.2f}: coverage of the next value {c:.3f}")

# %% [markdown]
# **Stop and explain.** (a) The same 100$K$ scores give 90 % for a pixel of the same plots and less for a new plot. Which exchangeability holds in the first case and fails in the second? (b) For $K = 5$ three of the rules return an infinite interval. What does that say about the information in 500 pixels? (c) The weighted rule covers 90 % of the pixels of a new plot on average. What does it not say about one plot, and which rule says something about it? (d) Which step would repair the other-flight result?

# %% [markdown] solution
# **Answer.** (a) The withheld pixel was chosen without regard to its value, and the pixels left in the calibration set share its plot: given the plots, all of them come from the same finite set. A pixel of a new plot is different: the calibration pixels carry the structured errors of their own plots, the new one brings its own, and swapping the two changes the joint distribution. The pooled rule falls to 0.875 with 5 plots, 0.887 with 10 and 0.892 with 20. It approaches 0.90 as $K$ grows, not as the number of pixels per plot grows.
#
# (b) There are five exchangeable units. The new plot is the worst of six with probability $1/6 > 0.1$, so no finite interval can be promised without an assumption on the distribution. The 500 pixels contain five independent looks at the structured error. The pooled rule is finite because it ignores this.
#
# (c) The 90 % is an average over plots, over the pixels within the plot and over calibration sets. Single plots scatter widely: with the pooled rule, 5 to 7 % of new plots have fewer than half of their pixels covered, while more than half are covered to over 95 %. The weighted rule is an average of the same kind, only with a wider interval (and conservative when $K$ is small: 0.975 at $K = 10$). The whole-plot rule promises that, with probability at least $1 - \alpha$, at least 90 % of the pixels of the new plot are covered. Its event has the exact probability $k/(K+1)$, and it costs width: 1.34 against 1.06 at $K = 40$.
#
# (d) Plots of one flight are exchangeable with each other and not with plots of another flight (0.84 in place of 0.90). The unit has to be the flight: several calibration flights, each with its own effect. Finer blocking inside one flight cannot help, because the error that is missing never varied in the calibration data. The time series is the milder case of the same thing. With $\phi = 0.9$ the correlation length is about 10 steps, the 99 values span ten of them, and one percentage point is lost; with $\phi = 0.99$ it is about 100 steps, they span one, and the coverage is 0.84.

# %% [markdown]
# ## A2. A mask with a controlled miss rate
#
# Shaded pixels have their own band depth, and the retrieval is biased there (Week 1.8). They are to be removed by a mask. A classifier gives each pixel a probability $\hat p$ of being shaded, and the mask flags the pixels with $\hat p \ge 1 - \lambda$: a larger $\lambda$ flags more. For tile $i$ the loss is the **false-negative rate**,
#
# $$L_i(\lambda) = \frac{\#\{\text{shaded pixels of tile } i \text{ not flagged}\}}{\#\{\text{shaded pixels of tile } i\}}, \qquad L_i = 0 \text{ if the tile has no shaded pixel.}$$
#
# It lies in $[0, 1]$, does not increase with $\lambda$, and is zero at $\lambda = 1$. The unit is the tile. Conformal risk control (notes, Result 3) takes
#
# $$\hat\lambda = \inf\Big\{\lambda : \tfrac{n}{n+1}\hat R_n(\lambda) + \tfrac{B}{n+1} \le \alpha\Big\}, \qquad B = 1 .$$
#
# **The teaching scene.** Tiles of $16 \times 16$ pixels with a smooth shade pattern, a diffuse fraction that differs from tile to tile (so that the contrast between shade and sun differs), and a logistic classifier on $\log L_\text{out}$ trained on separate tiles.
#
# 1. Implement `loss_curves`: the false-negative rate of every tile on the grid `LAM`, and the fraction of sunlit pixels lost to the mask.
# 2. Implement `crc`.

# %%
def make_tiles(n, rng, side=16):
    """Returns L_out (n, 256) and the shade label (n, 256)."""
    z = ndimage.gaussian_filter(rng.standard_normal((n, side + 12, side + 12)), (0, 2, 2))[:, 6:-6, 6:-6]
    z = z / z.std() + 0.5 * rng.standard_normal((n, 1, 1)) + 0.7
    sun = 1 / (1 + np.exp(-z / 0.15))                                  # fraction of direct light at the pixel
    q = rng.uniform(0.25, 0.65, (n, 1, 1))                             # diffuse fraction of the tile (assumed range)
    r = np.clip(0.40 + 0.05 * rng.standard_normal(sun.shape), 0.05, None)
    L = r * Scene().E_out / np.pi * (q + (1 - q) * sun)
    return L.reshape(n, -1), (sun < 0.5).reshape(n, -1)

L_tr, s_tr = make_tiles(100, rng)
clf = LogisticRegression().fit(np.log(L_tr).reshape(-1, 1), s_tr.ravel())
L_pool, shade = make_tiles(8000, rng)
p_shade = clf.predict_proba(np.log(L_pool).reshape(-1, 1))[:, 1].reshape(L_pool.shape)
LAM = np.linspace(0, 1, 201)

def loss_curves(p, s, lam):
    """Per tile and per lambda: false-negative rate, and fraction of sunlit pixels flagged. Shapes (tiles, len(lam))."""
    # >>> SOLUTION
    idx = np.searchsorted(lam, 1 - p - 1e-12)                          # first grid value with 1 - lambda <= p
    def flagged(mask):
        c = np.zeros((len(p), len(lam) + 1))
        np.add.at(c, (np.nonzero(mask)[0], np.minimum(idx[mask], len(lam))), 1)
        return np.cumsum(c[:, :-1], axis=1)
    ns, nu = s.sum(1, keepdims=True), (~s).sum(1, keepdims=True)
    fnr = np.where(ns > 0, 1 - flagged(s) / np.maximum(ns, 1), 0.0)
    return fnr, flagged(~s) / np.maximum(nu, 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def crc(loss, lam, alpha, B=1.0):
    """Smallest lambda with n/(n+1) * mean loss + B/(n+1) <= alpha; the largest lambda if there is none. loss: (n, len(lam))."""
    # >>> SOLUTION
    n = len(loss)
    ok = (loss.sum(0) + B) / (n + 1) <= alpha + 1e-12
    return int(np.argmax(ok)) if ok.any() else len(lam) - 1            # the index of lambda
    # === STUB
    #| raise NotImplementedError("TODO: return the INDEX of lambda-hat on the grid")
    # <<< END

fnr, lost = loss_curves(p_shade, shade, LAM)
assert np.all(np.diff(fnr, axis=1) <= 1e-12) and np.all(fnr[:, -1] < 1e-12)
results["a2"] = dict(frac_shaded=float(shade.mean()), tiles_without_shade=float(np.mean(shade.sum(1) == 0)))
print(f"shaded pixels {shade.mean():.3f}; tiles without shade {results['a2']['tiles_without_shade']:.3f}")
i_half = int(np.argmin(np.abs(LAM - 0.5)))
results["a2"]["fnr_at_half"] = float(fnr[:, i_half].mean())
print(f"threshold 0.5: mean false-negative rate {fnr[:, i_half].mean():.3f}, sunlit pixels lost {lost[:, i_half].mean():.3f}")

# %% [markdown]
# **The guarantee is an expectation over calibration sets and the test tile.** For $n = 10, 20, 50, 200$ draw 4000 calibration sets from the pool. For each, compute the risk of the chosen $\lambda$ on the tiles that were not drawn. Compare CRC with the **plug-in** rule (smallest $\lambda$ with $\hat R_n(\lambda) \le \alpha$), and record how often the risk of the chosen $\lambda$ exceeds $\alpha$.

# %%
def risk_experiment(n, rule, reps, rng):
    """Risk of the selected lambda on the rest of the pool, and sunlit loss, for `reps` calibration sets of n tiles."""
    tot, tot_lost, N = fnr.sum(0), lost.sum(0), len(fnr)
    R, lo = np.empty(reps), np.empty(reps)
    for j in range(reps):
        i = rng.choice(N, n, replace=False, shuffle=False)
        h = rule(fnr[i])
        R[j] = (tot[h] - fnr[i, h].sum()) / (N - n)
        lo[j] = (tot_lost[h] - lost[i, h].sum()) / (N - n)
    return R, lo

def plug_in(loss):
    return int(np.argmax(loss.mean(0) <= ALPHA + 1e-12))

results["a2"]["n"] = {}
print(f"{'n':>4s} {'rule':>8s} {'mean risk':>10s} {'P(risk > 0.1)':>14s} {'sunlit lost':>12s}")
for n in (10, 20, 50, 200):
    row = {}
    for name, rule in (("plug-in", plug_in), ("crc", lambda L: crc(L, LAM, ALPHA))):
        R, lo = risk_experiment(n, rule, 4000, rng)
        row[name] = dict(risk=float(R.mean()), exceed=float(np.mean(R > ALPHA)), lost=float(lo.mean()), se=float(R.std() / np.sqrt(len(R))))
        print(f"{n:4d} {name:>8s} {R.mean():10.4f} {np.mean(R > ALPHA):14.3f} {lo.mean():12.3f}")
    results["a2"]["n"][str(n)] = row

# %% [markdown]
# **Learn-then-test.** For a guarantee that holds for the calibration set at hand with probability $1 - \delta$, treat every $\lambda$ as a null hypothesis $H_\lambda: R(\lambda) > \alpha$ with Hoeffding's p-value $p_\lambda = \exp\{-2n(\alpha - \hat R_n(\lambda))_+^2\}$, and reject only with family-wise control at level $\delta = 0.1$ (Week 1.4).
#
# 1. Implement `ltt_bonferroni` (smallest $\lambda$ with $p_\lambda \le \delta/|\Lambda|$) and `ltt_sequence` (start at $\lambda = 1$, go down while $p_\lambda \le \delta$, return the last one that passed). Both return the index of $\lambda = 1$ if nothing is rejected.
# 2. Compare with CRC at $n = 200$.
# 3. **Without monotonicity.** A tuning knob has 111 settings: 100 with true risk 0.15, then 10 with risk 0.02, then one safe setting with risk 0. Losses are 0 or 1, independent, 100 per setting. Apply "the first setting with $(n\hat R_n + 1)/(n+1) \le 0.1$", and learn-then-test with Bonferroni and the exact binomial p-value $P(\text{Bin}(n, \alpha) \le n\hat R_n)$, which is available because the losses are binary.

# %%
DELTA = 0.10

def hoeffding_p(r_hat, n, alpha):
    # >>> SOLUTION
    return np.exp(-2 * n * np.clip(alpha - r_hat, 0, None) ** 2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ltt_bonferroni(loss, alpha=ALPHA, delta=DELTA):
    # >>> SOLUTION
    ok = hoeffding_p(loss.mean(0), len(loss), alpha) <= delta / loss.shape[1]
    return int(np.argmax(ok)) if ok.any() else loss.shape[1] - 1
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ltt_sequence(loss, alpha=ALPHA, delta=DELTA):
    # >>> SOLUTION
    fail = hoeffding_p(loss.mean(0), len(loss), alpha)[::-1] > delta      # from the safest setting downwards
    first = int(np.argmax(fail)) if fail.any() else loss.shape[1]
    return loss.shape[1] - max(first, 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"]["ltt"] = {}
for n in (200, 1000):
    for name, rule in (("crc", lambda L: crc(L, LAM, ALPHA)), ("sequence", ltt_sequence), ("bonferroni", ltt_bonferroni)):
        R, lo = risk_experiment(n, rule, 2000, rng)
        results["a2"]["ltt"][f"{name}_{n}"] = dict(risk=float(R.mean()), exceed=float(np.mean(R > ALPHA)), lost=float(lo.mean()))
        print(f"n = {n:4d} {name:>11s}: mean risk {R.mean():.3f}, P(risk > 0.1) {np.mean(R > ALPHA):.3f}, sunlit pixels lost {lo.mean():.3f}")

reps, n = 4000, 100
true_risk = np.r_[np.full(100, 0.15), np.full(10, 0.02), 0.0]
count = rng.binomial(n, true_risk, (reps, 111))
# >>> SOLUTION
first = np.argmax((count + 1) / (n + 1) <= ALPHA, axis=1)
certified = stats.binom.cdf(count, n, ALPHA) <= DELTA / 111
pick = np.where(certified.any(1), np.argmax(certified, axis=1), 110)
# === STUB
#| first = ...       # TODO: index of the first setting that the CRC rule accepts, per repetition
#| certified = ...   # TODO: settings whose null hypothesis is rejected with family-wise control
#| pick = ...        # TODO: index of the first certified setting; 110 if there is none
# <<< END
results["a2"]["nonmonotone"] = dict(crc_rule=float(true_risk[first].mean()), ltt_exceed=float(np.mean(true_risk[pick] > ALPHA)), ltt_finds=float(np.mean(true_risk[pick] == 0.02)))
print(f"non-monotone: risk of the CRC rule {true_risk[first].mean():.3f} (target 0.1); learn-then-test picks a bad setting in {np.mean(true_risk[pick] > ALPHA):.4f} of the runs and one of the good ones in {np.mean(true_risk[pick] == 0.02):.3f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(LAM, fnr[:60].T, color="0.8", lw=0.6)
ax[0].plot(LAM, fnr.mean(0), color="C0", lw=2, label="mean over all tiles"); ax[0].axhline(ALPHA, color="k", ls=":")
ax[0].set(xlabel=r"$\lambda$", ylabel="false-negative rate", title="60 tiles and their mean"); ax[0].legend(frameon=False)
ax[1].plot(lost.mean(0), fnr.mean(0), color="C0"); ax[1].axhline(ALPHA, color="k", ls=":")
ax[1].set(xlabel="fraction of sunlit pixels lost", ylabel="false-negative rate", title="the price of a low miss rate")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) The plug-in rule satisfies $\hat R_n \le \alpha$ on every calibration set. Why is its risk above $\alpha$, and why does one term $B/(n+1)$ repair it? (b) CRC meets its target and yet the risk of the chosen $\lambda$ exceeds $\alpha$ for a large share of the calibration sets. Is that a contradiction? (c) What does learn-then-test buy and what does it cost? (d) Where did the non-monotone example break the proof of the CRC guarantee?

# %% [markdown] solution
# **Answer.** (a) $\hat\lambda$ was chosen as the smallest value that looks good on these $n$ tiles, so the tiles that made it look good are in the average and the test tile is not. The term $B/(n+1)$ adds the test tile at its worst possible loss; the average over $n + 1$ tiles is then at most $\alpha$, and the test tile is one of them. The excess of the plug-in rule is 0.012 at $n = 10$ and not measurable at $n = 200$. The correction is a worst case: at $n = 10$ it makes CRC very cautious (risk 0.015), because the worst-case loss of the test tile uses 1 of the allowance $11 \times 0.1 = 1.1$ and leaves 0.1 for the ten calibration tiles together.
#
# (b) No. The guarantee is $\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$, averaged over calibration sets. At $n = 200$ it is nearly tight (0.096), and the risk of a single calibration lies above $\alpha$ in about a third of the cases, by small amounts. It is the same distinction as the Beta distribution of Week 2.11.
#
# (c) $P(R(\hat\lambda) \le \alpha) \ge 1 - \delta$ for the calibration set at hand, and no need for monotonicity. The cost is conservatism. Hoeffding's inequality uses only the range of the losses and ignores that their variance is small: with the fixed sequence at $n = 200$ the risk is 0.024 and the mask removes 3.5 times as many sunlit pixels as with CRC. Bonferroni with 201 settings cannot reject anything at $n = 200$: even with zero observed loss $p = e^{-4} = 0.018$, above $0.1/201$. It then returns $\lambda = 1$, the mask that flags everything, which is valid and useless. At $n = 1000$ both work, and the fixed sequence wastes less.
#
# (d) The last step, $L_{n+1}(\hat\lambda) \le L_{n+1}(\hat\lambda')$, needs a loss that does not increase with $\lambda$. Without it, $\hat\lambda \ge \hat\lambda'$ says nothing about the loss. In the example the rule searches 100 equally bad settings until one looks good by chance: multiple testing without a correction, with the result 0.15 in place of 0.1. Learn-then-test pays for the search, passes over the bad settings and certifies a good one almost every time.

# %% [markdown]
# ## A3. A conformal predictive distribution
#
# The population of Week 2.11: patches of 16 pixels with effective reflectance $r \sim U(0.03, 0.60)$ and $F \sim U(0.3, 2.7)$; the band depth scatters by 0.15 % and the analyst's noise budget $u(x)$ does not know it. The prediction $\hat\mu$ is a linear regression on $(L_\text{in}, L_\text{out})$.
#
# With $C_i(x) = \hat\mu(x) + u(x)\,\dfrac{y_i - \hat\mu(x_i)}{u(x_i)}$ and $\tau$ uniform on $(0, 1)$, the conformal predictive distribution is
#
# $$Q(y, \tau \mid x) = \frac{\#\{i : C_i < y\} + \tau\,(1 + \#\{i : C_i = y\})}{n + 1} .$$
#
# 1. Implement `cps_pit`: $Q(y, \tau)$ at the outcome, from the calibration scores and the test score (signed, not absolute).
# 2. Exactness at small $n$: nine calibration scores and one test score from a skewed distribution **rounded to 0.5**, so that there are many ties. Compare the distribution of $Q$ with the uniform one, with $\tau$ random and with $\tau = 1$.
# 3. Score by CRPS: conformal with constant width ($u = 1$), conformal with the budget, and two Gaussians: $\mathcal N(\hat\mu, u^2)$ with the budget as it is, and with a constant standard deviation equal to the training rmse.

# %%
SCENE, CAM, T_EXP, N_PIX, U_DEPTH = Scene(), Camera(), 1.5e-3, 16, 0.0015
K_RAD = CAM.response * T_EXP                                           # DN per unit radiance

def make_pixels(n, rng):
    """X = measured (L_in, L_out), y = true F: the teaching population of Week 2.11."""
    r, F = rng.uniform(0.03, 0.60, n), rng.uniform(0.3, 2.7, n)
    d = SCENE.depth * (1 + U_DEPTH * rng.standard_normal(n))
    dn = [CAM.expose((r * k * SCENE.E_out / np.pi + F)[:, None], T_EXP, rng, shape=(n, N_PIX)).mean(1) for k in (d, 1.0)]
    return np.column_stack([(v - CAM.dark) / K_RAD for v in dn]), F

def budget(X):
    """Shot and read noise of the two bands propagated through the FLD formula (no depth scatter)."""
    var = (CAM.gain * K_RAD * np.clip(X, 0, None) + CAM.read_noise**2) / N_PIX / K_RAD**2
    return np.sqrt(var[:, 0] + SCENE.depth**2 * var[:, 1]) / (1 - SCENE.depth)

def cps_pit(cal_scores, test_scores, tau):
    """Q(y, tau) at the outcome. cal_scores (..., n); test_scores (...,); tau broadcastable."""
    # >>> SOLUTION
    below = np.sum(cal_scores < test_scores[..., None], axis=-1)
    ties = np.sum(cal_scores == test_scores[..., None], axis=-1)
    return (below + tau * (1 + ties)) / (cal_scores.shape[-1] + 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

reps = 100_000
s = np.round(2 * rng.gamma(2.0, 1.0, (reps, 10))) / 2
results["a3"] = {}
for name, tau in (("randomised", rng.random(reps)), ("tau_one", np.ones(reps))):
    u = pit_uniformity(cps_pit(s[:, :9], s[:, 9], tau))
    results["a3"][name] = dict(ks=u["ks"], mean=u["mean"])
    print(f"n = 9 with ties, {name:>10s}: largest distance from the uniform CDF {u['ks']:.4f}, mean {u['mean']:.3f}")

# %%
A = lambda X: np.column_stack([np.ones(len(X)), X])
X_tr, y_tr = make_pixels(500, rng)
w_hat = np.linalg.lstsq(A(X_tr), y_tr, rcond=None)[0]
rmse = float(np.std(y_tr - A(X_tr) @ w_hat, ddof=3))

def cps_crps(z_cal, mu, u, y):
    """CRPS of the conformal predictive distribution for each case, its n jumps taken as an ensemble."""
    # >>> SOLUTION
    z = (y - mu) / u
    return u * crps_ensemble(np.broadcast_to(z_cal, (len(y), len(z_cal))), z)
    # === STUB
    #| raise NotImplementedError("TODO: CRPS scales with u, so score z = (y - mu)/u against the calibration scores")
    # <<< END

# 200 calibration sets of 200 patches, each tested on 300 fresh patches: the guarantee averages over calibration sets
names = ("conformal, constant", "conformal, budget", "Gaussian, budget", "Gaussian, rmse")
pit, score, L_out_test = {k: [] for k in names}, {k: [] for k in names}, []
for _ in range(200):
    X_cal, y_cal = make_pixels(200, rng); X_te, y_te = make_pixels(300, rng)
    mu_cal, mu_te, u_cal, u_te = A(X_cal) @ w_hat, A(X_te) @ w_hat, budget(X_cal), budget(X_te)
    L_out_test.append(X_te[:, 1])
    for name, uc, ut in ((names[0], np.ones(200), np.ones(300)), (names[1], u_cal, u_te)):
        zc = (y_cal - mu_cal) / uc
        pit[name].append(cps_pit(zc, (y_te - mu_te) / ut, rng.random(300)))
        score[name].append(cps_crps(zc, mu_te, ut, y_te))
    for name, sd in ((names[2], u_te), (names[3], np.full(300, rmse))):
        pit[name].append(stats.norm.cdf((y_te - mu_te) / sd))
        score[name].append(crps_gaussian(mu_te, sd, y_te))
L_out_test = np.concatenate(L_out_test)
dark, bright = L_out_test < 60, L_out_test > 180
results["a3"]["scores"] = {}
print(f"{'':22s} {'CRPS':>8s} {'PIT distance':>13s} {'PIT variance x 12':>18s}   PIT variance x 12, dark / bright patches")
for name in names:
    u, c = np.concatenate(pit[name]), np.concatenate(score[name])
    v = dict(crps=float(c.mean()), ks=pit_uniformity(u)["ks"], var12=float(12 * u.var()), dark12=float(12 * u[dark].var()),
             bright12=float(12 * u[bright].var()), crps_dark=float(c[dark].mean()), crps_bright=float(c[bright].mean()))
    results["a3"]["scores"][name] = v
    print(f"{name:22s} {v['crps']:8.4f} {v['ks']:13.3f} {v['var12']:18.2f}   {v['dark12']:.2f} / {v['bright12']:.2f}      CRPS dark / bright {v['crps_dark']:.4f} / {v['crps_bright']:.4f}")
d = np.concatenate(score[names[0]]).reshape(200, -1).mean(1) - np.concatenate(score[names[1]]).reshape(200, -1).mean(1)
results["a3"]["gain"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(200)))
print(f"CRPS gain of the budget over the constant width: {d.mean():.5f} +- {d.std(ddof=1) / np.sqrt(200):.5f}")
z_b = np.sort((y_cal - mu_cal) / u_cal)
j = int(np.argmin(np.abs(mu_te - 1.2) + 10 * (X_te[:, 1] < 180)))      # the bright patch whose prediction is nearest to 1.2
p_low = (np.sum(mu_te[j] + u_te[j] * z_b < 1.0) + 0.5) / 201             # Q(1.0, tau = 1/2)
results["a3"]["example"] = dict(mu=float(mu_te[j]), p_below_1=float(p_low))
print(f"one patch: prediction {mu_te[j]:.2f}, conformal probability that F < 1.0: {p_low:.3f}")

# %% [markdown]
# **Stop and explain.** (a) Why does $\tau = 1$ give values that are too large, and what does the random $\tau$ restore? (b) Both conformal distributions have uniform PIT values. Which is the better forecast, and which column shows it? (c) The budget is incomplete. Why is the conformal distribution built on it calibrated all the same, and where does the incompleteness remain visible?

# %% [markdown] solution
# **Answer.** (a) With $\tau = 1$, $Q$ is the (upper) rank of the outcome divided by 10: it takes the ten values 0.1 to 1, and ties push it to the upper end of the tied group. The random $\tau$ spreads the outcome uniformly over the interval of probability that belongs to its tied group, which makes $Q$ exactly uniform for every $n$ and every distribution (notes, Result 5).
#
# (b) The uniform PIT is the guarantee, holds for both and cannot rank them. The CRPS does: 0.110 against 0.113, a small difference that is many standard errors from zero. The last column shows where it comes from. Averaged over all patches both PIT variances are $1/12$; within groups the constant-width distribution is too wide for dark patches (0.49 of the uniform variance) and too narrow for bright ones (1.42), and the budget version is within about 10 % of 1 in both. The calibration guarantee is marginal; the score $u(x)$ decides how near one comes to calibration at each $x$.
#
# (c) Conformal calibration needs exchangeable scores, and the scores contain the effect of the depth scatter whether or not the budget names it. The missing term is thereby added on average, as one factor for all patches. It is visible in the third row: the Gaussian with the budget as it stands has a PIT variance 1.22 times that of a uniform variable, above 1 in dark and in bright patches alike, which is what forecasts that are too narrow produce. What remains after the conformal correction is the small difference between dark and bright, 0.95 against 1.08: the missing term does not have the $x$-dependence of the noise.

# %% [markdown]
# ## A4. A field mean of $F$ from many predictions and few plots
#
# A map predicts $F$ for $N = 1600$ plots, $f_i$; reference values $y_i$ exist for $n = 30$ of them. The prediction-powered estimate of the mean is
#
# $$\hat\theta_\omega = \frac{\omega}{N}\sum_{i=1}^{N} f(\tilde x_i) + \frac1n\sum_{i=1}^{n}\big(y_i - \omega f(x_i)\big), \qquad \omega = 1 \text{ or tuned}, \qquad \mathbb V = \frac{\omega^2\sigma_f^2}{N} + \frac{\mathbb V[y - \omega f]}{n} .$$
#
# **Teaching model (assumed sizes).** $y = 1.5 + 0.35\,g_1$; map error $y - f = 0.12 + 0.20\,g_2 + 0.10\,\varepsilon$, with $g_1, g_2, \varepsilon$ of unit variance. First all independent between plots; then $g_1$ and $g_2$ spatially correlated.
#
# 1. Implement `ppi`: estimate and standard error, for given $\omega$ or with the plug-in optimum $\hat\omega = \widehat{\mathrm{Cov}}(y, f)/\big(s_f^2(1 + n/N)\big)$, covariance and $s_f^2$ both from the $n$ labelled plots. Intervals use the Student quantile with $n - 1$ degrees of freedom.
# 2. Independent case: bias, standard deviation and coverage over 20 000 repetitions, for the labelled plots alone, the map alone, $\omega = 1$ and $\hat\omega$; then with a useless map.

# %%
N_MAP, N_LAB = 1600, 30
S_F, BIAS, S_E, S_W = 0.35, 0.12, 0.20, 0.10

def ppi(y, f, f_all, omega=None):
    """y, f: (reps, n) labelled values and their predictions; f_all: (reps, N). Returns estimate, standard error, omega."""
    # >>> SOLUTION
    n, N = y.shape[1], f_all.shape[1]
    if omega is None:
        cov = np.sum((y - y.mean(1, keepdims=True)) * (f - f.mean(1, keepdims=True)), 1) / (n - 1)
        omega = cov / (f.var(1, ddof=1) * (1 + n / N))
    omega = np.broadcast_to(omega, (len(y),))
    resid = y - omega[:, None] * f
    est = omega * f_all.mean(1) + resid.mean(1)
    se = np.sqrt(omega**2 * f_all.var(1, ddof=1) / N + resid.var(1, ddof=1) / n)
    return est, se, omega
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def summary(est, se, truth, dof):
    t = stats.t.ppf(0.975, dof)
    return dict(bias=float(np.mean(est - truth)), sd=float(np.std(est - truth)), se=float(np.sqrt(np.mean(se**2))),
                cover=float(np.mean(np.abs(est - truth) <= t * se)))

def iid_experiment(reps, useless, rng, chunk=1000):
    parts = {k: [] for k in ("labelled", "map", "ppi", "tuned")}
    for _ in range(reps // chunk):
        y = 1.5 + S_F * rng.standard_normal((chunk, N_MAP + N_LAB))
        if useless:                                                      # same variance as the good map, unrelated to y
            f = 1.38 + np.sqrt(S_F**2 + S_E**2 + S_W**2) * rng.standard_normal(y.shape)
        else:
            f = y - (BIAS + S_E * rng.standard_normal(y.shape) + S_W * rng.standard_normal(y.shape))
        yl, fl, fa = y[:, :N_LAB], f[:, :N_LAB], f[:, N_LAB:]
        parts["labelled"].append((yl.mean(1), yl.std(1, ddof=1) / np.sqrt(N_LAB)))
        parts["map"].append((fa.mean(1), fa.std(1, ddof=1) / np.sqrt(N_MAP)))
        parts["ppi"].append(ppi(yl, fl, fa, 1.0)[:2])
        parts["tuned"].append(ppi(yl, fl, fa)[:2])
    return {k: summary(*(np.concatenate([p[j] for p in v]) for j in (0, 1)), 1.5, N_LAB - 1) for k, v in parts.items()}

var_f, var_e = S_F**2 + S_E**2 + S_W**2, S_E**2 + S_W**2
theory = dict(labelled=np.sqrt(S_F**2 / N_LAB), ppi=np.sqrt(var_f / N_MAP + var_e / N_LAB))
rho2 = S_F**4 / (S_F**2 * var_f)
theory["tuned"] = theory["labelled"] * np.sqrt(1 - rho2 / (1 + N_LAB / N_MAP))
results["a4"] = {"theory": {k: float(v) for k, v in theory.items()}}
for key, useless in (("good", False), ("useless", True)):
    results["a4"][key] = iid_experiment(20_000, useless, rng)
    print(f"{key} map: {'':10s} {'bias':>8s} {'sd':>8s} {'mean se':>8s} {'coverage':>9s}")
    for k, v in results["a4"][key].items():
        print(f"{'':12s}{k:>10s} {v['bias']:8.4f} {v['sd']:8.4f} {v['se']:8.4f} {v['cover']:9.3f}" + (f"   theory sd {theory[k]:.4f}" if not useless and k in theory else ""))

# %% [markdown]
# **In a real field.** The 1600 plots are now a $40 \times 40$ grid; $g_1$ has range 8 plots and $g_2$ range 5. The target is the mean of **this** field, $\theta = \bar y$ over its 1600 plots, and the map covers all of them, so the average of $f$ carries no sampling error. Three ways to place 30 reference plots:
#
# - **random**: a simple random sample of the 1600, standard error $\sqrt{(1 - n/N)\,s_e^2/n}$ with $s_e$ the standard deviation of $y - f$;
# - **corner**: one block of $5 \times 6$ adjacent plots at the edge of the field, same formula;
# - **clusters**: the field is divided into 320 strips of 5 adjacent plots; 6 strips are drawn at random. Analyse once with the same formula, and once with the 6 strip means and 5 degrees of freedom.
#
# The cell also estimates an **area**: the fraction of the field with $F < 1.2$, from 100 random reference plots, by counting map pixels, by the prediction-powered estimate with $\omega = 1$, and by the stratified estimate of Olofsson et al. (share of each map class times the observed fraction in it). This part is given.

# %%
G = 40
CH1, CH2 = exp_factor(G, 8.0).astype(np.float32), exp_factor(G, 5.0).astype(np.float32)
STRIPS = np.arange(G * G).reshape(-1, 5)                                 # 320 strips of 5 neighbours along a row
CORNER = (np.arange(5)[:, None] * G + np.arange(6)[None]).ravel()

def field_experiment(reps, rng, chunk=500):
    parts = {k: [] for k in ("random", "random_labelled", "corner", "clusters_naive", "clusters")}
    area = {k: [] for k in ("map", "ppi", "strat", "true", "lab")}
    for _ in range(reps // chunk):
        y = 1.5 + S_F * (rng.standard_normal((chunk, G * G), dtype=np.float32) @ CH1.T)
        e = BIAS + S_E * (rng.standard_normal((chunk, G * G), dtype=np.float32) @ CH2.T) + S_W * rng.standard_normal(y.shape, dtype=np.float32)
        f, theta = y - e, y.mean(1)
        fpc = np.sqrt(1 - N_LAB / N_MAP)
        pick = np.argpartition(rng.random(y.shape), N_LAB, axis=1)[:, :N_LAB]
        er, yr = np.take_along_axis(e, pick, 1), np.take_along_axis(y, pick, 1)
        # >>> SOLUTION
        parts["random"].append((f.mean(1) + er.mean(1) - theta, fpc * er.std(1, ddof=1) / np.sqrt(N_LAB)))
        parts["random_labelled"].append((yr.mean(1) - theta, fpc * yr.std(1, ddof=1) / np.sqrt(N_LAB)))
        ec = e[:, CORNER]
        parts["corner"].append((f.mean(1) + ec.mean(1) - theta, fpc * ec.std(1, ddof=1) / np.sqrt(N_LAB)))
        strips = np.argpartition(rng.random((chunk, len(STRIPS))), 6, axis=1)[:, :6]
        es = np.take_along_axis(e, STRIPS[strips].reshape(chunk, -1), 1)
        sm = es.reshape(chunk, 6, 5).mean(2)
        parts["clusters_naive"].append((f.mean(1) + es.mean(1) - theta, fpc * es.std(1, ddof=1) / np.sqrt(N_LAB)))
        parts["clusters"].append((f.mean(1) + sm.mean(1) - theta, np.sqrt(1 - 6 / 320) * sm.std(1, ddof=1) / np.sqrt(6)))
        # === STUB
        #| parts["random"].append((..., ...))            # TODO: error of the estimate, its standard error
        #| parts["random_labelled"].append((..., ...))   # TODO: the labelled plots without the map
        #| parts["corner"].append((..., ...))            # TODO
        #| strips = ...                                  # TODO: 6 random rows of STRIPS per repetition
        #| parts["clusters_naive"].append((..., ...))    # TODO: 30 plots treated as independent
        #| parts["clusters"].append((..., ...))          # TODO: 6 strip means
        # <<< END
        pick = np.argpartition(rng.random(y.shape), 100, axis=1)[:, :100]  # area of the field with F < 1.2, from 100 random plots
        iy, im = (y < 1.2).astype(float), (f < 1.2).astype(float)
        d = np.take_along_axis(iy - im, pick, 1)
        area["map"].append(im.mean(1) - iy.mean(1))
        area["ppi"].append((im.mean(1) + d.mean(1) - iy.mean(1), np.sqrt((1 - 100 / N_MAP) / 100) * d.std(1, ddof=1)))
        ly, lm = np.take_along_axis(iy, pick, 1), np.take_along_axis(im, pick, 1)
        W, n1 = im.mean(1), lm.sum(1)                                     # map fraction, and number of reference plots in the mapped class
        p1, p0 = (ly * lm).sum(1) / np.maximum(n1, 1), (ly * (1 - lm)).sum(1) / np.maximum(100 - n1, 1)
        area["strat"].append(W * p1 + (1 - W) * p0 - iy.mean(1))
        area["true"].append(iy.mean(1)); area["lab"].append(ly.mean(1) - iy.mean(1))
    out = {k: summary(*(np.concatenate([p[j] for p in v]) for j in (0, 1)), 0.0, 5 if k == "clusters" else N_LAB - 1) for k, v in parts.items()}
    a = summary(*(np.concatenate([p[j] for p in area["ppi"]]) for j in (0, 1)), 0.0, 99)
    out["area"] = dict(true=float(np.mean(np.concatenate(area["true"]))), map_bias=float(np.mean(np.concatenate(area["map"]))),
                       ppi_bias=a["bias"], ppi_sd=a["sd"], ppi_cover=a["cover"], labelled_sd=float(np.std(np.concatenate(area["lab"]))), strat_sd=float(np.std(np.concatenate(area["strat"]))), strat_bias=float(np.mean(np.concatenate(area["strat"]))))
    return out

results["a4"]["field"] = field_experiment(6000, rng)
print(f"{'':>16s} {'bias':>8s} {'sd':>8s} {'mean se':>8s} {'coverage':>9s}")
for k, v in results["a4"]["field"].items():
    if k != "area":
        print(f"{k:>16s} {v['bias']:8.4f} {v['sd']:8.4f} {v['se']:8.4f} {v['cover']:9.3f}")
print("area with F < 1.2:", {k: round(v, 4) for k, v in results["a4"]["field"]["area"].items()})

# %% [markdown]
# **Stop and explain.** (a) The map alone has the smallest standard error. Why is its coverage zero? (b) Why does the random sample give 95 % although neighbouring plots are strongly correlated? (c) The corner and the six strips contain 30 plots each, like the random sample. What distinguishes the corner from the strips, and why can only one of them be repaired by the analysis? (d) For the area, what does counting map pixels estimate?

# %% [markdown] solution
# **Answer.** (a) It is the standard error of the mean *prediction*. With 1600 predictions it is small, and the mean prediction is 0.12 below the mean of $F$, more than ten of its standard errors. No number of predictions reduces a bias; the 30 labelled plots measure it.
#
# (b) The target is the mean of this field, and the only random element needed is the draw of the plots. Under simple random sampling the variance of the sample mean is $(1 - n/N)S_e^2/n$ for any fixed set of 1600 values, whatever their spatial arrangement (notes, Result 7). Correlation between neighbours is irrelevant when the design does not favour neighbours.
#
# (c) Neither treats the plots as exchangeable with the rest of the field one by one. The strips were drawn at random, so the strip is a unit with a known sampling design: the 6 strip means give a valid standard error, wider and with only 5 degrees of freedom. The corner was not drawn. Its 30 plots share one local value of the map error, which shows neither in their scatter nor anywhere else in the data. There is one cluster, and the variance between clusters cannot be estimated from one. Its interval covers 31 % of the time. The strips analysed plot by plot cover 73 %, and analysed as six units 95 %.
#
# (d) The area the map *says* is below 1.2: the true area plus the false positives minus the false negatives. Here it is 14 percentage points above a true 19 %, because the map is low by 0.12 and noisier than the truth. The reference plots estimate the difference of the two error rates and remove it. Note the price: with $\omega = 1$ the corrected area has a larger standard deviation (0.039) than the reference plots alone (0.036), because this map's classification is too poor to help. The stratified estimate uses the same data with the observed fraction in each map class as its own correction, and is better than both (0.030).
#
# **A remark on $\hat\omega$.** With a good map the tuned estimate is the best of the three; with a useless map it falls back to the labelled plots, where $\omega = 1$ makes things worse than no map at all. Estimating $\omega$ from the same 30 plots makes its interval slightly short: 94.2 % in place of 95 %.

# %% [markdown]
# ## Part L. Risk control with MAPIE
#
# MAPIE implements conformal risk control for image masks in `SemanticSegmentationController` (`risk="recall"`, `method="crc"`). Its parameter is the threshold itself, $t = 1 - \lambda$, and it flags pixels with $\hat p > t$. MAPIE 1.6 contains, as far as a search of its source shows, neither conformal predictive distributions nor prediction-powered inference; for these, Part A is the implementation.
#
# 1. Calibrate on 100 tiles that contain shade and compare the threshold with your `crc`.
# 2. Give MAPIE a calibration set that includes a tile without shade. What happens, and what should you do?
# 3. Precision is not monotone in the threshold. MAPIE controls it by learn-then-test (`risk="precision"`, `method="ltt"`). On 400 tiles, ask for a mean precision of at least 0.8 with confidence 0.9 and list the certified thresholds.

# %%
import mapie
from mapie.risk_control import SemanticSegmentationController

GRID = np.round(np.arange(0, 1, 0.01), 2)                              # thresholds t
lam_grid = np.round(1 - GRID[::-1], 2)                                  # the same thresholds as lambda, increasing
has = np.nonzero(shade.sum(1) > 0)[0]; none = np.nonzero(shade.sum(1) == 0)[0]

def fit_mapie(idx, **kw):
    # >>> SOLUTION
    ctl = SemanticSegmentationController(lambda X: X, predict_params=GRID, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ctl.calibrate(p_shade[idx].reshape(-1, 1, 16, 16), shade[idx].reshape(-1, 256).astype(int))
    # === STUB
    #| raise NotImplementedError("TODO: a SemanticSegmentationController whose predict_function returns its input")
    # <<< END

def own_threshold(idx):
    return float(1 - lam_grid[crc(loss_curves(p_shade[idx], shade[idx], lam_grid)[0], lam_grid, ALPHA)])

CRC = dict(risk="recall", method="crc", target_level=1 - ALPHA)
results["l"] = dict(version=mapie.__version__, mapie=float(np.ravel(fit_mapie(has[:100], **CRC).best_predict_param)[0]), own=own_threshold(has[:100]))
print(f"100 tiles with shade: threshold MAPIE {results['l']['mapie']:.2f}, own {results['l']['own']:.2f}")
try:
    fit_mapie(np.r_[has[:99], none[:1]], **CRC); results["l"]["empty_tile"] = "accepted"
except ValueError as err:
    results["l"]["empty_tile"] = "refused"; print("with one tile without shade MAPIE raises:", err)

ctl = fit_mapie(has[:400], risk="precision", method="ltt", target_level=0.8, confidence_level=0.9)
valid = np.ravel(ctl.valid_predict_params[0])
results["l"]["ltt"] = dict(n_valid=int(len(valid)), lowest=float(valid.min()), highest=float(valid.max()), best=float(np.ravel(ctl.best_predict_param)[0]))
print(f"precision >= 0.8 with confidence 0.9: {len(valid)} certified thresholds from {valid.min():.2f} to {valid.max():.2f}; selected {results['l']['ltt']['best']:.2f}")
t_grid_prec = []
for t in GRID:
    fl = p_shade[has] > t
    t_grid_prec.append(np.mean(np.where(fl.sum(1) > 0, (fl & shade[has]).sum(1) / np.maximum(fl.sum(1), 1), 0.0)))
t_grid_prec = np.array(t_grid_prec)
results["l"]["ltt"]["true_precision_min"] = float(t_grid_prec[np.isin(GRID, valid)].min()); results["l"]["ltt"]["peak_t"] = float(GRID[t_grid_prec.argmax()]); results["l"]["ltt"]["precision_last"] = float(t_grid_prec[-1]); results["l"]["ltt"]["precision_peak"] = float(t_grid_prec.max())
results["l"]["ltt"]["unflagged_last"] = float(np.mean((p_shade[has] > GRID[-1]).sum(1) == 0))
print(f"tiles with shade but without any flagged pixel at t = 0.99: {results['l']['ltt']['unflagged_last']:.3f}")
print(f"mean precision over all tiles with shade: lowest among the certified {t_grid_prec[np.isin(GRID, valid)].min():.3f}; peak {t_grid_prec.max():.3f} at t = {GRID[t_grid_prec.argmax()]:.2f}; at t = 0.99 {t_grid_prec[-1]:.3f}")

# %% [markdown]
# **Stop and explain.** (a) Why does MAPIE refuse a tile without shade, and what are your two options? (b) Why does the precision need learn-then-test and the false-negative rate not?

# %% [markdown] solution
# **Answer.** (a) The false-negative rate of a tile without shade is $0/0$, and MAPIE leaves the decision to the user. One option is to calibrate on tiles with shade only; the guarantee then refers to a test tile that contains shade. The other is to define the loss of such a tile as zero, as in A2, and to compute the curves oneself; the guarantee then refers to any tile, and the miss rate on tiles that do contain shade is allowed to be a little larger. Neither is wrong. The report has to say which population the 10 % refers to.
#
# (b) Flagging more pixels can only reduce the number of shaded pixels missed, tile by tile. The precision is a ratio whose numerator and denominator both change: here its mean peaks at 0.96 near $t = 0.95$ and falls again towards $t = 0.99$, where 6 % of the tiles have no flagged pixel (MAPIE counts these as precision 0). Without monotonicity CRC has no guarantee, and the certification of each threshold by a test, with family-wise control, takes its place. The statement is then of the stronger kind: with confidence 0.9, all 54 certified thresholds have a mean precision of at least 0.8. On the whole pool their lowest mean precision is 0.87, which again shows the conservatism.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
