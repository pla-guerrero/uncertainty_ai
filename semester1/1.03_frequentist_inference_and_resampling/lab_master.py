# %% [markdown]
# # Lab 1.3 — Intervals from twenty frames
#
# **Practice, 4.5 h.** Part A (synthetic): the $t$-interval, three bootstrap intervals, their coverage, and three ways they fail. Part B: bootstrap your own calibration frames.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.3` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene, fld

rng = np.random.default_rng(13)
np.set_printoptions(precision=4, suppress=True)
results = {}

scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
SIGMA = 0.005 * np.array([L_IN, L_OUT])           # per-frame noise of each radiance
N_FRAMES = 20

def simulate_F(n, reps, rng, rho=0.0):
    """Per-frame retrievals F_i, shape (reps, n). rho is the frame-wise correlation between the cameras."""
    z = rng.standard_normal((reps, n, 2))
    z[..., 1] = rho * z[..., 0] + np.sqrt(1 - rho**2) * z[..., 1]
    return fld(L_IN + SIGMA[0] * z[..., 0], L_OUT + SIGMA[1] * z[..., 1], E_IN, E_OUT)

F_one = simulate_F(N_FRAMES, 1, rng)[0]
print("one data set of 20 per-frame retrievals:\n", F_one.round(3))
print(f"mean {F_one.mean():.3f}, sample sd {F_one.std(ddof=1):.3f}   (theory: sd of one frame = 0.7327)")

# %% [markdown]
# ## A1. The interval from a pivot
#
# The retrieval is linear in the radiances, so $\hat F$ is the mean of the per-frame retrievals and the delta method is exact.
#
# Implement the interval $\bar F \pm q\, s/\sqrt n$ with $q$ either the normal quantile or Student's $t$ quantile. Make it work on an array of shape `(reps, n)`, returning arrays `lo, hi` of shape `(reps,)`.

# %%
def mean_interval(x, alpha=0.05, use_t=True):
    # >>> SOLUTION
    x = np.asarray(x)
    n = x.shape[-1]
    m, se = x.mean(axis=-1), x.std(axis=-1, ddof=1) / np.sqrt(n)
    q = stats.t.ppf(1 - alpha / 2, n - 1) if use_t else stats.norm.ppf(1 - alpha / 2)
    return m - q * se, m + q * se
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

lo, hi = mean_interval(F_one)
results["half_width_one"] = float((hi - lo) / 2)
print(f"t-interval for this data set: [{lo:.3f}, {hi:.3f}]   (theory half-width 0.343)")

# %% [markdown]
# **Coverage over 10 000 repetitions**, for the $z$ and the $t$ version.

# %%
REPS = 10_000
F_all = simulate_F(N_FRAMES, REPS, rng)
results["coverage_mean_interval"] = {}
for label, use_t in {"z": False, "t": True}.items():
    lo, hi = mean_interval(F_all, use_t=use_t)
    k = int(np.sum((lo <= scene.F) & (scene.F <= hi)))
    results["coverage_mean_interval"][label] = [k, REPS]
    print(f"{label}-interval coverage: {k / REPS:.4f}")
print(f"theory for z at n = 20: {1 - 2 * stats.t.sf(1.96, N_FRAMES - 1):.4f}")

# %% [markdown]
# ## A2. Three bootstrap intervals
#
# From one sample `x` of shape `(n,)`, draw `B` resamples and return the percentile, basic and studentised intervals for the mean (notes, section 8). Vectorise over the resamples: one index array of shape `(B, n)`.

# %%
def bootstrap_intervals(x, B, rng, alpha=0.05):
    """Return {'percentile': (lo, hi), 'basic': (lo, hi), 'studentised': (lo, hi)} for the mean of x."""
    # >>> SOLUTION
    n = len(x)
    xb = x[rng.integers(0, n, size=(B, n))]
    mb = xb.mean(axis=1)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    q_lo, q_hi = np.quantile(mb, [alpha / 2, 1 - alpha / 2])
    tb = (mb - m) / (xb.std(axis=1, ddof=1) / np.sqrt(n))
    t_lo, t_hi = np.quantile(tb, [alpha / 2, 1 - alpha / 2])
    return {"percentile": (q_lo, q_hi), "basic": (2 * m - q_hi, 2 * m - q_lo),
            "studentised": (m - t_hi * se, m - t_lo * se)}
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

for name, (lo, hi) in bootstrap_intervals(F_one, 4000, rng).items():
    print(f"{name:12s} [{lo:.3f}, {hi:.3f}]   half-width {(hi - lo) / 2:.3f}")

# %% [markdown]
# **Coverage of the bootstrap intervals** over 2000 repetitions with `B = 1000`.

# %%
REPS_B = 2000
counts = {"percentile": 0, "basic": 0, "studentised": 0}
for x in F_all[:REPS_B]:
    for name, (lo, hi) in bootstrap_intervals(x, 1000, rng).items():
        counts[name] += lo <= scene.F <= hi
results["coverage_bootstrap"] = {name: [int(k), REPS_B] for name, k in counts.items()}
for name, k in counts.items():
    print(f"{name:12s} coverage {k / REPS_B:.3f}")

# %% [markdown]
# **Stop and explain.** Rank the five intervals (z, t, percentile, basic, studentised) by coverage. Two of them make the same two errors; which errors, and which interval corrects them by resampling alone?

# %% [markdown] solution
# **Answer.** $t$ and studentised are at the nominal level; $z$ is about 1.5 points short; percentile and basic are about 2 points short. The percentile and basic intervals ignore that the standard error is itself estimated (they use near-normal quantiles) and they use a spread with divisor $n$. The studentised bootstrap resamples the pivot $(\bar x^\ast - \bar x)/\mathrm{se}^\ast$, so it learns the heavier tails from the data without being told about Student's $t$.

# %% [markdown]
# ## A3. Failure 1: the maximum
#
# Estimate the probability that a resample of 20 distinct values contains the sample maximum, and compare with $1 - (1 - 1/n)^n$.

# %%
# >>> SOLUTION
x = rng.standard_normal(N_FRAMES)
idx = rng.integers(0, N_FRAMES, size=(50_000, N_FRAMES))
p_max = float(np.mean(x[idx].max(axis=1) == x.max()))
# === STUB
#| p_max = ...   # TODO
# <<< END
results["p_resample_contains_max"] = p_max
print(f"simulated {p_max:.4f}   theory {1 - (1 - 1 / N_FRAMES) ** N_FRAMES:.4f}   limit {1 - np.exp(-1):.4f}")

# %% [markdown]
# ## A4. Failure 2: frames that are not independent
#
# Illumination drifts, so consecutive frames are correlated. Model the per-frame retrievals as an AR(1) series with coefficient 0.7 around the true $F$, 200 frames.
#
# 1. Measure the coverage of the ordinary $t$-interval.
# 2. Implement a **moving-block bootstrap**: resample contiguous blocks of length `block` with replacement, glue them to the original length, take the mean. Use the percentile interval of the resampled means and measure its coverage.

# %%
def ar1(n, reps, phi, rng, sd=0.7327):
    """Stationary AR(1) deviations with marginal standard deviation sd, shape (reps, n)."""
    e = rng.standard_normal((reps, n)) * sd * np.sqrt(1 - phi**2)
    x = np.empty((reps, n))
    x[:, 0] = rng.standard_normal(reps) * sd
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x

def block_bootstrap_means(x, block, B, rng):
    """Means of B moving-block resamples of the 1-D series x."""
    # >>> SOLUTION
    n = len(x)
    starts = rng.integers(0, n - block + 1, size=(B, n // block))
    idx = starts[:, :, None] + np.arange(block)
    return x[idx].reshape(B, -1).mean(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_AR, PHI = 200, 0.7
series = scene.F + ar1(N_AR, 2000, PHI, rng)
lo, hi = mean_interval(series)
k_t = int(np.sum((lo <= scene.F) & (scene.F <= hi)))

k_block, reps_block = 0, 500
for x in series[:reps_block]:
    q_lo, q_hi = np.quantile(block_bootstrap_means(x, 20, 500, rng), [0.025, 0.975])
    k_block += q_lo <= scene.F <= q_hi
results["dependence"] = dict(t=[k_t, 2000], block=[int(k_block), reps_block],
                             variance_inflation=float(series.mean(axis=1).var() / (0.7327**2 / N_AR)))
print(f"t-interval coverage {k_t / 2000:.3f};  block bootstrap coverage {k_block / reps_block:.3f}")
print(f"variance of the mean is {results['dependence']['variance_inflation']:.2f} times the independent-frames value"
      f"  (theory (1 + phi)/(1 - phi) = {(1 + PHI) / (1 - PHI):.2f})")

# %% [markdown]
# **Stop and explain.** The block bootstrap helps but does not reach 95 %. Give two reasons. What would you change if you had 2000 frames instead of 200?

# %% [markdown] solution
# **Answer.** (1) Joins between blocks break the dependence, so the resampled series is less correlated than the original and the variance is still understated; longer blocks reduce this. (2) With 200 frames and blocks of 20 there are only ten blocks per resample, so the block-to-block variability is itself poorly estimated, and the percentile interval is not studentised. With 2000 frames one can use blocks several correlation times long and still have many of them; the block length should grow with the series, roughly as $n^{1/3}$.

# %% [markdown]
# ## A5. Failure 3: the wrong noise model
#
# A camera reports $\mathrm{DN} = K \times \text{electrons}$ with Poisson electrons. Simulate 50 readings with mean 200 DN for $K = 2$ and $K = 0.5$, 10 000 repetitions each. For each repetition build two nominal 95 % intervals for the mean: one that believes the data are Poisson ($\hat\lambda \pm 1.96\sqrt{\hat\lambda/n}$), one that uses the sample variance (the sandwich). Count coverage.

# %%
def misspecification_coverage(K, rng, lam=200.0, n=50, reps=10_000):
    """Return (model_based_hits, robust_hits, reps)."""
    # >>> SOLUTION
    dn = K * rng.poisson(lam / K, size=(reps, n))
    m = dn.mean(axis=1)
    h_model = 1.96 * np.sqrt(m / n)
    h_robust = 1.96 * dn.std(axis=1, ddof=1) / np.sqrt(n)
    return int(np.sum(np.abs(m - lam) <= h_model)), int(np.sum(np.abs(m - lam) <= h_robust)), reps
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["misspecification"] = {}
for K in (2.0, 0.5):
    k_model, k_robust, reps = misspecification_coverage(K, rng)
    results["misspecification"][str(K)] = dict(model=[k_model, reps], robust=[k_robust, reps])
    print(f"K = {K}: Poisson-model interval {k_model / reps:.3f}  (theory {2 * stats.norm.cdf(1.96 / np.sqrt(K)) - 1:.3f});"
          f"  sample-variance interval {k_robust / reps:.3f}")

# %% [markdown]
# ## A6. How good can an estimator be?
#
# Check the Cramér–Rao bound twice by simulation:
# - Poisson counts ($\lambda = 50$, $n = 30$): variance of the sample mean divided by the bound $\lambda/n$.
# - Normal data ($n = 101$): variance of the sample **median** divided by the bound $\sigma^2/n$ for the mean.

# %%
# >>> SOLUTION
counts_sim = rng.poisson(50.0, size=(40_000, 30))
crb_ratio_poisson = float(counts_sim.mean(axis=1).var() / (50.0 / 30))
normal_sim = rng.standard_normal((40_000, 101))
crb_ratio_median = float(np.median(normal_sim, axis=1).var() / (1.0 / 101))
# === STUB
#| crb_ratio_poisson = ...   # TODO
#| crb_ratio_median = ...    # TODO
# <<< END
results["crb_ratio"] = dict(poisson_mean=crb_ratio_poisson, normal_median=crb_ratio_median)
print(f"Poisson mean: variance / bound = {crb_ratio_poisson:.3f}")
print(f"normal median: variance / bound = {crb_ratio_median:.3f}   (asymptotic theory pi/2 = {np.pi / 2:.3f})")

# %% [markdown]
# **Stop and explain.** The median is 57 % worse than the mean for normal data. Why might you still prefer it for frames from a real camera?

# %% [markdown] solution
# **Answer.** The bound and the mean's optimality are statements about the normal model. Real frames contain outliers (cosmic-ray hits, hot pixels, a bird crossing the target). The mean has unbounded sensitivity to a single bad value; the median does not. Paying 57 % in variance under the ideal model buys protection when the model is wrong, which is the same trade as the sandwich in A5: give up some efficiency for validity under a wider set of distributions.

# %% [markdown]
# ## Part B — Your own calibration frames
#
# **Own data, about 1 h.** For one calibration level:
# 1. Bootstrap the radiometric coefficient $c = L_\text{ref}/(\overline{\mathrm{DN}} - \mathrm{dark})$ of each camera by resampling frames, and compare its standard error with the Type A value from Week 1.1.
# 2. Bootstrap the **ratio** $c_\text{in}/c_\text{out}$ in two ways: resampling frame indices jointly for both cameras (paired), and separately (unpaired). If the two cameras were exposed together and the source flickered, the paired version is the correct one and is smaller.
#
# Keep in mind what none of this can see: the spectrometer's own uncertainty did not vary between frames.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
levels = data.load_calibration()
level_name = levels[-1].level
by_cam = {lv.camera: lv for lv in levels if lv.level == level_name}
net = {cam: lv.roi_means() - lv.dark_level() for cam, lv in by_cam.items()}
ref = {cam: lv.radiance_ref for cam, lv in by_cam.items()}
n_frames = min(len(v) for v in net.values())
net = {cam: v[:n_frames] for cam, v in net.items()}
print("level", level_name, "frames per camera:", n_frames)

def bootstrap_coefficients(net, ref, B, rng):
    """Return dict with arrays c_in, c_out (paired resampling) and c_out_unpaired, each of length B."""
    # >>> SOLUTION
    n = len(net["in"])
    idx = rng.integers(0, n, size=(B, n))
    idx2 = rng.integers(0, n, size=(B, n))
    return dict(c_in=ref["in"] / net["in"][idx].mean(axis=1),
                c_out=ref["out"] / net["out"][idx].mean(axis=1),
                c_out_unpaired=ref["out"] / net["out"][idx2].mean(axis=1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

boot = bootstrap_coefficients(net, ref, 5000, rng)
c_in = ref["in"] / net["in"].mean()
type_a = c_in * net["in"].std(ddof=1) / np.sqrt(n_frames) / net["in"].mean()
se_boot = float(boot["c_in"].std())
se_ratio_paired = float((boot["c_in"] / boot["c_out"]).std())
se_ratio_unpaired = float((boot["c_in"] / boot["c_out_unpaired"]).std())
frame_corr = float(np.corrcoef(net["in"], net["out"])[0, 1])
print(f"c_in = {c_in:.5e};  bootstrap se {se_boot:.3e};  Type A {type_a:.3e};  ratio {se_boot / type_a:.3f}")
print(f"se of c_in / c_out: paired {se_ratio_paired:.3e}, unpaired {se_ratio_unpaired:.3e}")
print(f"frame-to-frame correlation between the two cameras: {frame_corr:+.3f}")
results["own"] = dict(standin=data.using_standin(), n_frames=int(n_frames), ratio_boot_to_type_a=se_boot / type_a,
                      se_ratio_paired=se_ratio_paired, se_ratio_unpaired=se_ratio_unpaired, frame_corr=frame_corr)

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`):
# - Is the frame-to-frame correlation between the two cameras different from zero? If it is positive, something varies that both cameras see (the source, the exposure trigger). Is that a problem or a gift for the retrieval?
# - Plot the region-of-interest means against frame number. A trend means the frames are not exchangeable and every interval in this lab is too narrow.
# - The bootstrap standard error of $c$ is a fraction of a percent. Compare with the spectrometer's stated uncertainty. Which one sets the uncertainty of $c$?

# %% [markdown] solution
# **Pointers.** A positive frame-wise correlation is a gift for the ratio and for $F$: common fluctuations cancel, exactly as the common calibration factor did in Week 1.1, provided the analysis keeps the frames paired. A trend calls for the block methods of A4, or better, for modelling the drift (Week 2.5). On the stand-in, the bootstrap standard error of $c$ is about 0.002 % while the spectrometer term is 2 %: resampling frames measures repeatability, and repeatability is not what limits this calibration.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
