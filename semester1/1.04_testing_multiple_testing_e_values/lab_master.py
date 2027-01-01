# %% [markdown]
# # Lab 1.4 — Thousands of tests, and tests you keep looking at
#
# **Practice, 4.5 h, all from scratch.** Part 1: per-pixel anomaly tests on an image, with Bonferroni and Benjamini–Hochberg. Part 2: monitoring a coverage as reference measurements arrive, first the wrong way and then with a confidence sequence.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.4` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage, special, stats

from uqcourse.labs import save_results

rng = np.random.default_rng(14)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## Part 1 — An image
#
# A 64 × 80 fluorescence map. The background is $F_0 = 1.0$; a disc of 253 pixels is elevated by $\Delta = 1.0$. Each pixel's estimate has standard deviation $\sigma = 0.25$ (the S3 uncertainty of Week 1.1), so the disc is a four-sigma signal.

# %%
SHAPE = (64, 80)
F0, DELTA, SIGMA = 1.0, 1.0, 0.25
yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
ELEVATED = (xx - 50) ** 2 + (yy - 30) ** 2 <= 9**2
M, M1 = ELEVATED.size, int(ELEVATED.sum())
print(f"{M} pixels, {M1} elevated ({100 * M1 / M:.1f} %)")

def white_noise(rng):
    return rng.standard_normal(SHAPE)

def smooth_noise(rng, scale=2.0):
    """Spatially correlated noise with unit variance (Gaussian-filtered white noise)."""
    z = ndimage.gaussian_filter(rng.standard_normal(SHAPE), scale, mode="wrap")
    return z / z.std()

def observe(noise):
    return F0 + DELTA * ELEVATED + SIGMA * noise

image = observe(white_noise(rng))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].imshow(ELEVATED, cmap="gray"); ax[0].set_title("truth: elevated pixels")
ax[1].imshow(image, cmap="viridis"); ax[1].set_title("one observed map")
for a in ax:
    a.set_axis_off()
plt.tight_layout(); plt.show()

# %% [markdown]
# ### A1. p-values
#
# One-sided test of $H_0: F = F_0$ against $F > F_0$ in every pixel. Return the array of p-values.

# %%
def p_values(image, sigma_assumed=SIGMA):
    # >>> SOLUTION
    return stats.norm.sf((image - F0) / sigma_assumed)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

p = p_values(image)
plt.figure(figsize=(5, 3))
plt.hist(p[~ELEVATED], bins=40, density=True, alpha=0.7, label="background pixels")
plt.hist(p[ELEVATED], bins=40, density=True, alpha=0.7, label="elevated pixels")
plt.xlabel("p-value"); plt.legend(); plt.show()
naive = p <= 0.05
results["unadjusted"] = dict(false=int((naive & ~ELEVATED).sum()), true=int((naive & ELEVATED).sum()))
print(f"unadjusted 5 % tests: {results['unadjusted']['false']} false flags, {results['unadjusted']['true']} of {M1} elevated pixels found")

# %% [markdown]
# ### A2. Bonferroni and Benjamini–Hochberg
#
# Each function takes the array of p-values and returns a boolean array of rejections.

# %%
def bonferroni(p, alpha=0.05):
    # >>> SOLUTION
    return p <= alpha / p.size
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def benjamini_hochberg(p, q=0.05):
    # >>> SOLUTION
    flat = np.sort(p.ravel())
    m = flat.size
    below = np.nonzero(flat <= q * np.arange(1, m + 1) / m)[0]
    if below.size == 0:
        return np.zeros(p.shape, dtype=bool)
    return p <= flat[below.max()]
    # === STUB
    #| raise NotImplementedError("TODO: step-up, take the LARGEST k with p_(k) <= k q / m")
    # <<< END

# the hand example of problem P3
p_hand = np.array([0.001, 0.008, 0.012, 0.030, 0.040, 0.200, 0.500, 0.900])
results["bh_hand"] = int(benjamini_hochberg(p_hand).sum())
results["bonferroni_hand"] = int(bonferroni(p_hand).sum())
print("P3 by machine: BH rejects", results["bh_hand"], " Bonferroni rejects", results["bonferroni_hand"])

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].imshow(bonferroni(p), cmap="gray"); ax[0].set_title("Bonferroni")
ax[1].imshow(benjamini_hochberg(p), cmap="gray"); ax[1].set_title("Benjamini–Hochberg")
for a in ax:
    a.set_axis_off()
plt.tight_layout(); plt.show()

# %% [markdown]
# ### A3. Error rates over many images
#
# For one image and one procedure, compute: whether any background pixel was rejected, the false discovery proportion $V/\max(R, 1)$, and the fraction of elevated pixels found. Then average over 200 images for both procedures, with white noise and with spatially smoothed noise.

# %%
def outcome(reject):
    """Return (any_false, false_discovery_proportion, power) for one image."""
    # >>> SOLUTION
    V = int((reject & ~ELEVATED).sum())
    R = int(reject.sum())
    return V > 0, V / max(R, 1), float((reject & ELEVATED).sum() / M1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def study(noise_fn, reps, rng):
    out = {"bonferroni": [], "bh": []}
    for _ in range(reps):
        pv = p_values(observe(noise_fn(rng)))
        out["bonferroni"].append(outcome(bonferroni(pv)))
        out["bh"].append(outcome(benjamini_hochberg(pv)))
    summary = {}
    for name, rows in out.items():
        a = np.array(rows, dtype=float)
        summary[name] = dict(fwer=a[:, 0].mean(), fdr=a[:, 1].mean(), fdp_sd=a[:, 1].std(), power=a[:, 2].mean())
    return summary

results["image_study"] = {"white": study(white_noise, 200, rng), "smooth": study(smooth_noise, 200, rng)}
for kind, summary in results["image_study"].items():
    for name, s in summary.items():
        print(f"{kind:6s} {name:10s} FWER {s['fwer']:.3f}  FDR {s['fdr']:.4f}  sd of FDP {s['fdp_sd']:.4f}  power {s['power']:.3f}")
print(f"BH theory for independent tests: FDR = q m0/m = {0.05 * (M - M1) / M:.4f}")

# %% [markdown]
# **Stop and explain.**
# - BH's family-wise error rate is close to 1. Is the procedure broken?
# - With smoothed noise the average false discovery proportion barely moves, but its spread roughly triples. What does that mean for a user who receives one image?

# %% [markdown] solution
# **Answers.** BH never promised "no false discovery"; with about 230 rejections and an expected 5 % of them false, at least one false rejection is almost certain. It is doing what it guarantees. Under spatial correlation the guarantee, an expectation over many images, still holds (positively correlated one-sided tests), but a single image can contain a cluster of false discoveries or none: the realised proportion is far less predictable. A user of one image should not read "FDR 5 %" as "about 5 % of these flags are wrong".

# %% [markdown]
# ### A4. A wrong noise model
#
# Repeat the white-noise study, but compute the p-values with a noise standard deviation 20 % too small. Report the fraction of background p-values below 0.05 in one image, and BH's false discovery rate over 200 images.

# %%
# >>> SOLUTION
p_wrong = p_values(observe(white_noise(rng)), sigma_assumed=0.8 * SIGMA)
frac_small = float(np.mean(p_wrong[~ELEVATED] <= 0.05))
fdps = [outcome(benjamini_hochberg(p_values(observe(white_noise(rng)), sigma_assumed=0.8 * SIGMA)))[1] for _ in range(200)]
fdr_wrong = float(np.mean(fdps))
# === STUB
#| frac_small = ...   # TODO: fraction of background p-values <= 0.05 with sigma_assumed = 0.8 * SIGMA
#| fdr_wrong = ...    # TODO: mean false discovery proportion of BH over 200 such images
# <<< END
results["wrong_noise"] = dict(frac_null_p_below_005=frac_small, bh_fdr=fdr_wrong)
print(f"background p-values below 0.05: {frac_small:.3f}  (theory {stats.norm.sf(1.645 * 0.8):.3f});  BH false discovery rate {fdr_wrong:.3f}")

# %% [markdown]
# ## Part 2 — A flight
#
# Reference measurements arrive one at a time. Each gives a hit (1) if your nominal 95 % interval contained the reference and a miss (0) otherwise. You want to know, as early as possible, whether the coverage is below 0.95, without crying wolf.

# %%
N_STREAM, N_RUNS = 2000, 2000

def streams(p_true, rng):
    """Cumulative hit counts, shape (N_RUNS, N_STREAM), and the sample sizes 1..N_STREAM."""
    hits = rng.random((N_RUNS, N_STREAM)) < p_true
    return np.cumsum(hits, axis=1), np.arange(1, N_STREAM + 1)

# %% [markdown]
# ### B1. The wrong way: recompute a fixed-sample interval at every step
#
# Write a vectorised test: does the 95 % Clopper–Pearson interval for $k$ hits in $n$ exclude $p_0$? Then, for a stream with true coverage 0.95, estimate the probability that it excludes 0.95 **at some** $n$ between 20 and 2000, and compare with the probability at $n = 2000$ alone.

# %%
def cp_excludes(k, n, p0=0.95, alpha=0.05):
    """Boolean array: True where the Clopper-Pearson interval for k successes in n trials excludes p0."""
    # >>> SOLUTION
    k, n = np.broadcast_arrays(k, n)
    lo = np.where(k == 0, 0.0, stats.beta.ppf(alpha / 2, np.maximum(k, 1), n - k + 1))
    hi = np.where(k == n, 1.0, stats.beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1)))
    return (p0 < lo) | (p0 > hi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

counts_null, ns = streams(0.95, rng)
excl = cp_excludes(counts_null[:, 19:], ns[19:])
results["peeking"] = dict(ever=float(excl.any(axis=1).mean()), at_end=float(excl[:, -1].mean()))
print(f"calibrated method, CP recomputed at every step: false alarm {results['peeking']['ever']:.3f};"
      f"  CP at n = 2000 only: {results['peeking']['at_end']:.3f}")

# %% [markdown]
# ### B2. A test martingale
#
# Implement the logarithm of the mixture likelihood ratio of the notes (section 9) with a uniform mixing distribution ($a = b = 1$):
#
# $$\log M_n(p_0) = \log B(1 + s,\ 1 + n - s) - \log B(1, 1) - s \log p_0 - (n - s) \log(1 - p_0) .$$
#
# Use `scipy.special.betaln`. Then raise an alarm the first time $M_n(0.95) \ge 20$.

# %%
def log_mixture_martingale(s, n, p0, a=1.0, b=1.0):
    # >>> SOLUTION
    return special.betaln(a + s, b + n - s) - special.betaln(a, b) - s * np.log(p0) - (n - s) * np.log1p(-p0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

log_m_null = log_mixture_martingale(counts_null, ns, 0.95)
results["e_process_false_alarm"] = float((log_m_null >= np.log(20)).any(axis=1).mean())
print(f"calibrated method, test martingale: false alarm {results['e_process_false_alarm']:.3f}  (guarantee: at most 0.05)")

# Is it really a martingale? E[M_n] must equal 1 for every n. Check it exactly, by summing over the
# binomial distribution of s, and compare with what the simulated runs show.
s_all = np.arange(N_STREAM + 1)
# (in log space: for small s the ratio is astronomically large and its probability astronomically small)
exact_mean = float(np.exp(special.logsumexp(stats.binom.logpmf(s_all, N_STREAM, 0.95)
                                            + log_mixture_martingale(s_all, N_STREAM, 0.95))))
results["e_process_exact_mean"] = exact_mean
results["e_process_sample_mean"] = float(np.exp(log_m_null[:, -1]).mean())
results["e_process_median"] = float(np.median(np.exp(log_m_null[:, -1])))
print(f"E[M_2000] under the null: exact {exact_mean:.6f};  average over {N_RUNS} simulated runs "
      f"{results['e_process_sample_mean']:.3f};  median {results['e_process_median']:.3f}")

plt.figure(figsize=(6, 3.3))
plt.plot(ns, log_m_null[:30].T, lw=0.6, alpha=0.7)
plt.axhline(np.log(20), color="k", lw=1); plt.xscale("log")
plt.xlabel("n"); plt.ylabel("log wealth"); plt.title("30 runs under the null; line at log 20"); plt.show()

# %% [markdown]
# **Stop and explain.** The expectation of $M_{2000}$ is exactly 1, yet the average over 2000 simulated runs is far below 1 and the median is smaller still. Is the simulation wrong?

# %% [markdown] solution
# **Answer.** No. Under the null the wealth typically shrinks (the median is a few hundredths), and the expectation of 1 is held up by very rare runs with very large wealth; a sample of 2000 runs almost never contains them, so its average underestimates the mean. This is the gambler's view of the guarantee: a fair game in which you usually lose a little and rarely win a lot. It is also a warning about checking a heavy-tailed expectation by simulation, and the reason the exact sum was used here.

# %% [markdown]
# ### B3. Power, and what anytime validity costs
#
# For true coverages 0.90 and 0.93, estimate: the fraction of runs in which the martingale raises the alarm within 2000 arrivals, the median alarm time among those, and the power of a single Clopper–Pearson test at $n = 2000$.

# %%
def detection(p_true, rng):
    """Return (detection_rate, median_alarm_time, fixed_n_power)."""
    # >>> SOLUTION
    counts, ns_ = streams(p_true, rng)
    alarm = log_mixture_martingale(counts, ns_, 0.95) >= np.log(20)
    detected = alarm.any(axis=1)
    first = alarm.argmax(axis=1)[detected] + 1
    return float(detected.mean()), float(np.median(first)), float(cp_excludes(counts[:, -1], N_STREAM).mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["detection"] = {}
for p_true in (0.90, 0.93):
    rate, median, fixed = detection(p_true, rng)
    results["detection"][str(p_true)] = dict(rate=rate, median=median, fixed_n_power=fixed)
    print(f"true coverage {p_true}: alarm in {rate:.3f} of runs, median time {median:.0f};  fixed-n test at 2000: power {fixed:.3f}")

# %% [markdown]
# ### B4. A confidence sequence
#
# Invert the martingale: at each $n$, the confidence sequence is the set of $p$ with $M_n(p) < 20$. Compute it on a grid of $p$ for one run, plot it against the Clopper–Pearson interval at each $n$, and compare the widths at $n = 2000$.

# %%
def confidence_sequence(s, n, alpha=0.05, grid=np.linspace(0.5, 0.9999, 4000)):
    """Return (lo, hi) of {p in grid : M_n(p) < 1/alpha} for scalar s and n."""
    # >>> SOLUTION
    ok = grid[log_mixture_martingale(s, n, grid) < np.log(1 / alpha)]
    return float(ok.min()), float(ok.max())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cp_interval(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)

run = counts_null[0]
look = np.unique(np.round(np.logspace(np.log10(20), np.log10(N_STREAM), 60)).astype(int))
cs = np.array([confidence_sequence(run[n - 1], n) for n in look])
cp = np.array([cp_interval(int(run[n - 1]), int(n)) for n in look])
plt.figure(figsize=(6.5, 3.5))
plt.fill_between(look, cs[:, 0], cs[:, 1], alpha=0.3, label="confidence sequence")
plt.fill_between(look, cp[:, 0], cp[:, 1], alpha=0.5, label="Clopper–Pearson at each n")
plt.axhline(0.95, color="k", lw=0.8); plt.xscale("log"); plt.ylim(0.7, 1.0)
plt.xlabel("n"); plt.ylabel("coverage"); plt.legend(loc="lower right"); plt.show()

cs_lo, cs_hi = confidence_sequence(1900, 2000)
cp_lo, cp_hi = cp_interval(1900, 2000)
results["width_ratio_2000"] = (cs_hi - cs_lo) / (cp_hi - cp_lo)
results["cs_1900_of_2000"] = [cs_lo, cs_hi]
print(f"1900 of 2000: confidence sequence [{cs_lo:.4f}, {cs_hi:.4f}], Clopper–Pearson [{cp_lo:.4f}, {cp_hi:.4f}],"
      f" width ratio {results['width_ratio_2000']:.2f}")

# %% [markdown]
# **Stop and explain.**
# - For a true coverage of 0.93 the martingale detects in about two runs out of three, while a single test at 2000 detects almost always. When is the martingale nevertheless the right tool?
# - The mixing distribution was uniform on $[0, 1]$, although you care about coverages near 0.9. What would a mixing distribution concentrated there buy, and what would it cost?

# %% [markdown] solution
# **Answers.** The martingale is right when you cannot or will not commit to a sample size: monitoring a deployed system, a campaign that may be cut short by weather, or any setting where you would in fact stop early on bad news. A fixed-$n$ test is more powerful *at that $n$* but gives no valid statement before it and none if the plan changes. A mixing distribution concentrated near the alternatives you expect makes the wealth grow faster when the truth is there (the mixture wastes less mass on implausible values such as 0.3), so detection is earlier; if the truth lies outside that region, growth is slower. Validity under the null is unaffected by the choice: it is a bet, and any bet is fair under the null.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
