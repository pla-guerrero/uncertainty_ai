# %% [markdown]
# # Lab 1.2 — How sure is a coverage check?
#
# **Practice, 4.5 h, all from scratch.** You build the interval and tolerance functions that every later lab's checkpoints rely on, and you find out where each one fails.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`. `scipy.stats` may be used for distribution functions and quantiles, not for ready-made intervals.
# 3. The last cell writes `results.json`; `make check WEEK=1.2` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse.labs import save_results

rng = np.random.default_rng(12)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Three intervals for a proportion
#
# $k$ successes in $n$ independent trials. Implement, each returning `(lo, hi)`:
# - **Wald:** $\hat p \pm z_{1-\alpha/2} \sqrt{\hat p (1 - \hat p)/n}$.
# - **Clopper–Pearson:** beta quantiles (notes, section 8). Handle $k = 0$ and $k = n$.
# - **Hoeffding:** $\hat p \pm \sqrt{\log(2/\alpha)/(2n)}$.

# %%
def wald_interval(k, n, alpha=0.05):
    # >>> SOLUTION
    p = k / n
    h = stats.norm.ppf(1 - alpha / 2) * np.sqrt(p * (1 - p) / n)
    return p - h, p + h
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def clopper_pearson(k, n, alpha=0.05):
    # >>> SOLUTION
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def hoeffding_interval(k, n, alpha=0.05):
    # >>> SOLUTION
    h = np.sqrt(np.log(2 / alpha) / (2 * n))
    return k / n - h, k / n + h
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

METHODS = {"wald": wald_interval, "clopper_pearson": clopper_pearson, "hoeffding": hoeffding_interval}
k, n = 3800, 4000
results["half_width_4000"] = {}
for name, fn in METHODS.items():
    lo, hi = fn(k, n)
    results["half_width_4000"][name] = (hi - lo) / 2
    print(f"{name:16s} [{lo:.4f}, {hi:.4f}]   half-width {(hi - lo) / 2:.4f}")
results["cp_zero_of_ten"] = clopper_pearson(0, 10)[1]
print("Clopper-Pearson upper limit for 0 of 10:", round(results["cp_zero_of_ten"], 4))

# %% [markdown]
# **Plot** the three half-widths against $n$ from 50 to 20 000 for $\hat p = 0.95$, on log axes. What is the slope, and why is it the same for all three?

# %%
ns = np.unique(np.round(np.logspace(np.log10(50), np.log10(20000), 40)).astype(int))
plt.figure(figsize=(5.5, 3.5))
for name, fn in METHODS.items():
    hw = [np.diff(fn(int(round(0.95 * m)), m))[0] / 2 for m in ns]
    plt.loglog(ns, hw, label=name)
plt.xlabel("n"); plt.ylabel("half-width"); plt.legend(); plt.title("observed proportion 0.95"); plt.show()

# %% [markdown] solution
# **Answer.** The slope is $-\tfrac12$ for all three: each half-width is a constant times $n^{-1/2}$, because the standard deviation of a mean of $n$ independent terms falls as $n^{-1/2}$. The methods differ only in the constant: the actual standard deviation times a normal quantile (Wald), nearly the same (Clopper–Pearson), or the worst-case standard deviation $\tfrac12$ times $\sqrt{2\log(2/\alpha)}$ (Hoeffding).

# %% [markdown]
# ## A2. Do the intervals deliver what they promise?
#
# For a binomial count the coverage of an interval procedure can be computed **exactly**, with no simulation:
#
# $$\text{coverage}(p) = \sum_{k=0}^{n} \binom{n}{k} p^k (1-p)^{n-k}\ \mathbf 1\{p \in C(k)\} .$$
#
# Implement it, evaluate the three methods at $n = 100$ and $n = 4000$ for $p = 0.95$, and plot coverage against $p$ for $n = 100$.

# %%
def exact_coverage(interval, n, p, alpha=0.05):
    """Exact coverage probability at true proportion p of an interval procedure interval(k, n, alpha)."""
    # >>> SOLUTION
    ks = np.arange(n + 1)
    pmf = stats.binom.pmf(ks, n, p)
    covered = np.array([lo <= p <= hi for lo, hi in (interval(int(k), n, alpha) for k in ks)])
    return float(pmf @ covered)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["exact_coverage"] = {}
for m in (100, 4000):
    results["exact_coverage"][str(m)] = {name: exact_coverage(fn, m, 0.95) for name, fn in METHODS.items()}
    print(m, {k_: round(v, 4) for k_, v in results["exact_coverage"][str(m)].items()})

ps = np.linspace(0.80, 0.995, 80)
plt.figure(figsize=(6, 3.5))
for name, fn in METHODS.items():
    plt.plot(ps, [exact_coverage(fn, 100, p) for p in ps], label=name)
plt.axhline(0.95, color="k", lw=0.8); plt.xlabel("true p"); plt.ylabel("coverage, n = 100"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** The Wald curve is jagged and dips far below 0.95 near $p = 1$. Why jagged, and why worst near the boundary? Which of these three would you allow in an automated test, and why?

# %% [markdown] solution
# **Answer.** Jagged because $K$ is discrete: as $p$ moves, individual values of $k$ enter and leave the set whose interval contains $p$, each carrying a finite probability. Worst near the boundary because the binomial is then strongly skewed while the Wald interval is symmetric, and for $k = n$ it collapses to a point. An automated test needs a guaranteed level, so only Clopper–Pearson and Hoeffding qualify; Clopper–Pearson is the tighter of the two for counts.

# %% [markdown]
# ## A3. Planning the sample size
#
# Implement the normal-approximation sample size for telling $p_1$ from $p_0$ with a two-sided level-$\alpha$ test and the stated power (notes, section 10). Then check it honestly: simulate the **exact** Clopper–Pearson test at that $n$ and estimate its power.

# %%
def n_required(p0, p1, alpha=0.05, power=0.80):
    # >>> SOLUTION
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(((z_a * np.sqrt(p0 * (1 - p0)) + z_b * np.sqrt(p1 * (1 - p1))) / (p0 - p1)) ** 2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def power_of_exact_test(n, p_true, p0=0.95, alpha=0.05):
    """Probability that the Clopper-Pearson interval excludes p0 when the truth is p_true. Exact, no simulation."""
    # >>> SOLUTION
    ks = np.arange(n + 1)
    pmf = stats.binom.pmf(ks, n, p_true)
    reject = np.array([not (lo <= p0 <= hi) for lo, hi in (clopper_pearson(int(k), n, alpha) for k in ks)])
    return float(pmf @ reject)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

n_plan = n_required(0.95, 0.93)
results["n_required"] = n_plan
results["power_exact"] = power_of_exact_test(n_plan, 0.93)
results["size_exact"] = power_of_exact_test(n_plan, 0.95)
results["n_hoeffding_001"] = int(np.ceil(np.log(2 / 0.05) / (2 * 0.01**2)))
print(f"planned n = {n_plan};  exact power at 0.93 = {results['power_exact']:.3f};  exact size at 0.95 = {results['size_exact']:.3f}")
print("cases for a guaranteed +-0.01 by Hoeffding:", results["n_hoeffding_001"])

# %% [markdown]
# **Stop and explain.** The exact test's power is below the planned 80 %, and its size is below 5 %. Connect the two facts.

# %% [markdown] solution
# **Answer.** Clopper–Pearson is conservative: its actual level is below the nominal 5 % because of discreteness. A test that rejects less often under the null also rejects less often under the alternative, so the power is below what the normal approximation, which assumes an exact 5 % level, planned for. Guaranteed validity is paid for in power.

# %% [markdown]
# ## A4. A band for a whole distribution: DKW and the PIT
#
# A forecaster issues normal predictive distributions $\mathcal N(\mu_i, \sigma^2)$. If the forecasts are calibrated, the probability integral transform values $u_i = \Phi\big((y_i - \mu_i)/\sigma\big)$ are uniform on $[0, 1]$.
#
# Implement the empirical distribution function and the DKW band, and apply them to two forecasters: one honest ($\sigma = 1$, the truth) and one overconfident ($\sigma = 0.8$).

# %%
def ecdf(sample, grid):
    """Empirical distribution function of `sample`, evaluated at the points of `grid`."""
    # >>> SOLUTION
    return np.searchsorted(np.sort(sample), grid, side="right") / len(sample)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dkw_epsilon(n, alpha=0.05):
    # >>> SOLUTION
    return float(np.sqrt(np.log(2 / alpha) / (2 * n)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

n_fc = 2000
mu = rng.normal(0, 3, n_fc)
y = mu + rng.standard_normal(n_fc)               # the truth has sigma = 1
grid = np.linspace(0, 1, 2001)
eps = dkw_epsilon(n_fc)
results["dkw_eps"] = eps
results["dkw_deviation"] = {}
plt.figure(figsize=(5, 4))
for label, sigma in {"honest": 1.0, "overconfident": 0.8}.items():
    pit = stats.norm.cdf((y - mu) / sigma)
    F = ecdf(pit, grid)
    dev = float(np.max(np.abs(F - grid)))
    results["dkw_deviation"][label] = dev
    print(f"{label:14s} max |F_n - uniform| = {dev:.4f}   band half-width = {eps:.4f}   {'inside' if dev <= eps else 'OUTSIDE'}")
    plt.plot(grid, F, label=label)
plt.fill_between(grid, grid - eps, grid + eps, alpha=0.2, label="DKW band around uniform")
plt.xlabel("u"); plt.ylabel("empirical distribution of PIT"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** Where along $u$ is the overconfident forecaster's curve furthest from the diagonal, and what does the S-shape say about their intervals? Would a single check of 95 % coverage have caught this forecaster with 2000 cases?

# %% [markdown] solution
# **Answer.** The PIT values pile up near 0 and 1 (observations fall in the tails of distributions that are too narrow), so the curve is above the diagonal at small $u$ and below it at large $u$, furthest around $u \approx 0.13$ and $0.87$. Their nominal 95 % interval actually covers $2\Phi(0.8 \times 1.96) - 1 = 88.3\,\%$; with 2000 cases the Clopper–Pearson half-width is about 1.4 %, so a single coverage check would also have caught a shortfall of nearly seven points. The band's advantage is that it tests all levels at once with one guarantee, so a forecaster who is right at 95 % and wrong elsewhere cannot pass.

# %% [markdown]
# ## A5. A tolerance for automated tests
#
# Write the function the course's checkpoints use: is an observed count consistent with a nominal probability, at level $\alpha$? Then compute, for a suite of 50 independent checks on correct code, the probability that at least one fails, at $\alpha = 0.05$ and at $\alpha = 0.001$: exactly, and by the union bound.

# %%
def coverage_consistent(k, n, nominal, alpha=0.001):
    # >>> SOLUTION
    lo, hi = clopper_pearson(k, n, alpha)
    return bool(lo <= nominal <= hi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["consistent_3799"] = coverage_consistent(3799, 4000, 0.95)
results["consistent_3700"] = coverage_consistent(3700, 4000, 0.95)
# >>> SOLUTION
suite = {str(a): dict(exact=1 - (1 - a) ** 50, union=min(1.0, 50 * a)) for a in (0.05, 0.001)}
# === STUB
#| suite = {str(a): dict(exact=..., union=...) for a in (0.05, 0.001)}   # TODO
# <<< END
results["suite_false_alarm"] = suite
print("3799/4000 consistent with 0.95:", results["consistent_3799"], "  3700/4000:", results["consistent_3700"])
for a, v in suite.items():
    print(f"alpha = {a}: P(at least one of 50 fails) = {v['exact']:.3f}  (union bound {v['union']:.3f})")

# smallest shortfall a 4000-case check can see at each level, with 80 % power
for a in (0.05, 0.001):
    deltas = np.arange(0.002, 0.05, 0.001)
    ok = [d for d in deltas if n_required(0.95, 0.95 - d, alpha=a) <= 4000]
    print(f"alpha = {a}: smallest detectable shortfall with n = 4000 is about {min(ok):.3f}")
results["detectable_shortfall"] = {str(a): float(min(d for d in np.arange(0.002, 0.05, 0.001)
                                                      if n_required(0.95, 0.95 - d, alpha=a) <= 4000)) for a in (0.05, 0.001)}

# %% [markdown]
# ## A6. When the cases are not independent
#
# 4000 coverage indicators in 80 blocks of 50. Inside a block the indicators share a latent factor; the marginal coverage is exactly 0.95. (Think of 80 image tiles of 50 pixels each.)
#
# The generator is given. You write two analyses of each simulated data set and count how often each one's 95 % interval contains the true 0.95:
# - **naive:** Clopper–Pearson on all 4000 indicators;
# - **block:** a Student-$t$ interval on the 80 block means.
#
# Also estimate the design effect as the ratio of the variance of the observed frequency to the binomial variance $p(1-p)/n$.

# %%
def dependent_indicators(rng, blocks=80, size=50, rho_latent=0.5, p=0.95):
    """Indicators 1{z <= q} with z equicorrelated inside a block; marginal probability exactly p."""
    q = stats.norm.ppf(p)
    z = np.sqrt(rho_latent) * rng.standard_normal((blocks, 1)) + np.sqrt(1 - rho_latent) * rng.standard_normal((blocks, size))
    return z <= q

def analyse(hits, alpha=0.05):
    """Return (naive_covers, block_covers) for one simulated data set of shape (blocks, size)."""
    # >>> SOLUTION
    lo, hi = clopper_pearson(int(hits.sum()), hits.size, alpha)
    naive = lo <= 0.95 <= hi
    m = hits.mean(axis=1)
    se = m.std(ddof=1) / np.sqrt(len(m))
    t = stats.t.ppf(1 - alpha / 2, len(m) - 1)
    block = m.mean() - t * se <= 0.95 <= m.mean() + t * se
    return bool(naive), bool(block)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

reps = 2000
naive_hits = block_hits = 0
freqs = np.empty(reps)
for i in range(reps):
    hits = dependent_indicators(rng)
    a, b = analyse(hits)
    naive_hits += a; block_hits += b
    freqs[i] = hits.mean()
design_effect = float(freqs.var() / (0.95 * 0.05 / 4000))
results["dependence"] = dict(naive=[naive_hits, reps], block=[block_hits, reps], design_effect=design_effect)
print(f"naive interval contains 0.95 in {naive_hits / reps:.3f} of runs;  block interval in {block_hits / reps:.3f}")
print(f"design effect {design_effect:.1f}  ->  effective sample size {4000 / design_effect:.0f} of 4000")

# %% [markdown]
# **Stop and explain.** Relate the design effect to $1 + (m - 1)\rho$. What is $\rho$ here, and why is it not the 0.5 that appears in the generator? What does this imply for validating pixel-wise uncertainties on an orthomosaic?

# %% [markdown] solution
# **Answer.** $\rho$ is the correlation between two *indicators* in a block, not between the latent normals. Thresholding at the 95 % quantile turns a latent correlation of 0.5 into an indicator correlation of about 0.20, giving $1 + 49 \times 0.20 \approx 11$. For an orthomosaic: neighbouring pixels share calibration, illumination and stitching errors, so the number of independent pieces of evidence about coverage is the number of independent *regions*, not the number of pixels. Validation has to be designed and analysed at the level at which errors are independent (separate flights, separate reference targets), which is the subject of Weeks 2.2 and 2.14.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
