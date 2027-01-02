# %% [markdown]
# # Lab 2.11 — Conformal prediction I
#
# **Practice, 5.5 h.** Part A, from scratch in numpy: the quantile lemma by simulation; split conformal on a fluorescence regression whose truth is known; the coverage of one calibration set as a draw from a Beta distribution; two adaptive scores (a noise budget as normaliser, and conformalised quantile regression); prediction sets for a three-class problem. Part L: the same with MAPIE. Part B (optional, 30 min): what a random split guarantees on your own frames, and what it does not.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.11` marks it.
#
# **What is synthetic here.** Parts A and L use a teaching population of pixels generated in this notebook from `uqcourse.simulator` (the scene and the camera of Week 1.5). The fluorescence is known because it was put in. Nothing in Parts A and L is a statement about a real instrument.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, sparse, stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.metrics import clopper_pearson, interval_score
from uqcourse.simulator import Camera, Scene, fld

rng = np.random.default_rng(211)
np.set_printoptions(precision=4, suppress=True)
results = {}
ALPHA = 0.10

# %% [markdown]
# ## A1. The quantile lemma
#
# For scores $S_1, \dots, S_n, S_{n+1}$ that are exchangeable and almost surely distinct, and $S_{(k)}$ the $k$-th smallest of the first $n$,
#
# $$P\big(S_{n+1} \le S_{(k)}\big) = \frac{k}{n+1} .$$
#
# Split conformal uses $k = \lceil (n+1)(1-\alpha) \rceil$, and $\hat q = +\infty$ when $k > n$.
#
# 1. Implement `conformal_rank` and `conformal_quantile` (it must accept a 2-D array of shape `(repetitions, n)` and work along the last axis).
# 2. Check the lemma with independent log-normal scores for $n = 8, 9, 19, 20, 99, 100$, against $k/(n+1)$, and against the "obvious" choice `np.quantile(scores, 1 - alpha)`.
# 3. Scores that are exchangeable but **not** independent: in every repetition all $n + 1$ scores share one random scale.
# 4. Scores that are **not** exchangeable: the test score has 1.5 times the scale of the calibration scores.

# %%
def conformal_rank(n, alpha):
    """k = ceil((n + 1)(1 - alpha)), guarded against floating-point round-off in the product."""
    # >>> SOLUTION
    return int(np.ceil(np.round((n + 1) * (1 - alpha), 9)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conformal_quantile(scores, alpha):
    """The k-th smallest score along the last axis; +inf if k > n."""
    # >>> SOLUTION
    scores = np.asarray(scores, dtype=float)
    n = scores.shape[-1]
    k = conformal_rank(n, alpha)
    if k > n:
        return np.full(scores.shape[:-1], np.inf) if scores.ndim > 1 else np.inf
    q = np.partition(scores, k - 1, axis=-1)[..., k - 1]
    return q if scores.ndim > 1 else float(q)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

REPS = 200_000
results["a1"] = {"iid": {}}
print(f"{'n':>4s} {'k':>4s} {'k/(n+1)':>9s} {'conformal':>10s} {'np.quantile':>12s}")
for n in (8, 9, 19, 20, 99, 100):
    s = rng.lognormal(0.0, 1.0, (REPS, n + 1))
    cal, test = s[:, :n], s[:, n]
    k = conformal_rank(n, ALPHA)
    # >>> SOLUTION
    cov = float(np.mean(test <= conformal_quantile(cal, ALPHA)))
    cov_naive = float(np.mean(test <= np.quantile(cal, 1 - ALPHA, axis=1)))
    # === STUB
    #| cov = ...         # TODO: fraction of repetitions with test <= conformal quantile of cal
    #| cov_naive = ...   # TODO: the same with np.quantile(cal, 1 - ALPHA, axis=1)
    # <<< END
    results["a1"]["iid"][str(n)] = dict(k=k, theory=min(k / (n + 1), 1.0), conformal=cov, naive=cov_naive)
    print(f"{n:4d} {k:4d} {min(k / (n + 1), 1.0):9.4f} {cov:10.4f} {cov_naive:12.4f}")

n = 19
z = rng.lognormal(0.0, 1.0, (REPS, n + 1))
shared = z * rng.lognormal(0.0, 1.0, (REPS, 1))               # one scale per repetition, common to all n + 1 scores
shifted = z.copy(); shifted[:, n] *= 1.5                       # the test score alone is larger
for label, s in (("exchangeable", shared), ("shifted", shifted)):
    results["a1"][label] = float(np.mean(s[:, n] <= conformal_quantile(s[:, :n], ALPHA)))
print(f"\nn = 19, k = 18, k/(n+1) = 0.9000")
print(f"  common random scale (exchangeable, dependent): {results['a1']['exchangeable']:.4f}")
print(f"  test score scaled by 1.5 (not exchangeable):   {results['a1']['shifted']:.4f}")

# %% [markdown]
# **Stop and explain.** (a) Why is the coverage for $n = 8$ equal to one, why is it exactly 0.90 for $n = 9, 19, 99$ and slightly higher for $n = 20, 100$, and why does `np.quantile` fall short? (b) The scores with a common random scale are strongly dependent. Why does the lemma not care? (c) Which single step of its proof fails for the shifted scores?

# %% [markdown] solution
# **Answer.** (a) With $n = 8$, $k = \lceil 9 \times 0.9 \rceil = 9 > 8$: no calibration score is large enough to be exceeded with probability at most 0.1, because the test score is the largest of nine with probability $1/9 > 0.1$. The honest answer is the whole line. For $n = 9, 19, 99$ the product $(n+1)(1-\alpha)$ is an integer, $k$ equals it, and the coverage $k/(n+1)$ is exactly 0.90. For $n = 100$, $k = \lceil 90.9 \rceil = 91$ and the coverage is $91/101 = 0.901$: the ceiling rounds up by less than one rank, which is the upper bound $1 - \alpha + 1/(n+1)$. `np.quantile` interpolates at the fractional rank $(n-1)(1-\alpha) + 1$, which is $1 - 2\alpha = 0.8$ of a rank below $(n+1)(1-\alpha)$: the shortfall is about $0.8/(n+1)$, four percentage points at $n = 20$, one at $n = 100$ and negligible at $n = 10^4$.
#
# (b) The proof uses one property only: the joint distribution of the $n + 1$ scores does not change when they are permuted. Multiplying all of them by the same random number keeps that property, so the rank of the test score among all $n + 1$ is still uniform. Independence was never used.
#
# (c) The step "each of the $n + 1$ scores is equally likely to be among the $k$ smallest". The shifted test score is more likely to be among the largest, so its rank is no longer uniform and the coverage falls. Nothing in the data of one calibration set would reveal this: the calibration scores look exactly as before.

# %% [markdown]
# ## A2. Split conformal for a fluorescence regression
#
# **The teaching population.** Each sample is a patch of 16 pixels seen by two cameras, in the band inside the O$_2$-A feature and on the continuum. The patch has an effective reflectance $r \sim U(0.03, 0.60)$ (dark or shaded to bright) and a fluorescence $F \sim U(0.3, 2.7)$, independent of $r$ so that the noise level, not the signal, changes with brightness. Its band depth scatters by 0.15 % around $d = 0.40$ (the per-pixel band depth of Week 1.7, at about the tolerance found there); **the analyst does not know this**. The cameras are those of Week 1.5: shot noise and read noise, variance $K(\mathrm{DN} - \text{dark}) + \sigma_\text{read}^2$ with $K = 0.5$ DN per electron and $\sigma_\text{read} = 4$ DN. Radiometric calibration is taken as perfect.
#
# - Features $x = (L_\text{in}, L_\text{out})$ as measured. Target $y = F$, the true fluorescence.
# - In practice $y$ would come from a simulator or from a reference instrument, and an interval calibrated on reference values covers the reference value, not the truth.
#
# The model is a linear regression of $F$ on $(1, L_\text{in}, L_\text{out})$, fitted on 500 training samples. Implement `split_conformal`, calibrate on 1000 fresh samples, and evaluate on 20 000: coverage with its exact binomial interval (Week 1.2), width and interval score (Week 1.11).

# %%
SCENE, CAM = Scene(), Camera()
T_EXP, N_PIX, U_DEPTH = 1.5e-3, 16, 0.0015
K_RAD = CAM.response * T_EXP                    # DN per unit radiance at this exposure

def measure(r, F, rng):
    """Measured (L_in, L_out) of patches with effective reflectance r and fluorescence F."""
    n = len(r)
    d = SCENE.depth * (1 + U_DEPTH * rng.standard_normal(n))
    L_true = (r * d * SCENE.E_out / np.pi + F, r * SCENE.E_out / np.pi + F)
    dn = [CAM.expose(L[:, None], T_EXP, rng, shape=(n, N_PIX)).mean(axis=1) for L in L_true]
    return np.column_stack([(v - CAM.dark) / K_RAD for v in dn])

def make_pixels(n, rng):
    """Teaching population: returns X = measured (L_in, L_out) and y = true fluorescence."""
    r, F = rng.uniform(0.03, 0.60, n), rng.uniform(0.3, 2.7, n)
    return measure(r, F, rng), F

def features(X):
    return np.column_stack([np.ones(len(X)), X])

def split_conformal(mu_cal, y_cal, mu_new, alpha):
    """Absolute-residual score. Returns (lower, upper, q_hat)."""
    # >>> SOLUTION
    q = conformal_quantile(np.abs(y_cal - mu_cal), alpha)
    return mu_new - q, mu_new + q, q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_TRAIN, N_CAL, N_TEST = 500, 1000, 20_000
X_tr, y_tr = make_pixels(N_TRAIN, rng)
X_cal, y_cal = make_pixels(N_CAL, rng)
X_te, y_te = make_pixels(N_TEST, rng)
w_ols = np.linalg.lstsq(features(X_tr), y_tr, rcond=None)[0]
mu_cal, mu_te = features(X_cal) @ w_ols, features(X_te) @ w_ols

lo, hi, q_abs = split_conformal(mu_cal, y_cal, mu_te, ALPHA)
covered = (lo <= y_te) & (y_te <= hi)
cp = clopper_pearson(int(covered.sum()), N_TEST, 0.05)
results["a2"] = dict(w=w_ols.tolist(), k=conformal_rank(N_CAL, ALPHA), q_hat=float(q_abs), coverage=float(covered.mean()),
                     cp=list(cp), width=float(2 * q_abs), interval_score=interval_score(lo, hi, y_te, ALPHA),
                     rmse=float(np.sqrt(np.mean((y_te - mu_te) ** 2))))
print(f"weights (1, L_in, L_out): {w_ols}   FLD would be (0, {1 / (1 - SCENE.depth):.4f}, {-SCENE.depth / (1 - SCENE.depth):.4f})")
print(f"k = {results['a2']['k']} of {N_CAL}, q_hat = {q_abs:.4f}, interval width {2 * q_abs:.4f}")
print(f"test coverage {covered.mean():.4f}, exact 95 % interval [{cp[0]:.4f}, {cp[1]:.4f}]; interval score {results['a2']['interval_score']:.4f}")

# %% [markdown]
# **Why a separate calibration set.** Repeat the whole procedure 1000 times with only 10 training samples (three fitted parameters), once taking $\hat q$ from the 10 training residuals and once from 10 fresh calibration samples. Compare the coverage on fresh test samples, averaged over the repetitions.

# %%
R_SMALL, N_SMALL, M_SMALL = 1000, 10, 100
Xs, ys = make_pixels(R_SMALL * (2 * N_SMALL + M_SMALL), rng)
Xs, ys = Xs.reshape(R_SMALL, -1, 2), ys.reshape(R_SMALL, -1)
cov_in, cov_split = [], []
for Xr, yr in zip(Xs, ys):
    tr, ca, te = slice(0, N_SMALL), slice(N_SMALL, 2 * N_SMALL), slice(2 * N_SMALL, None)
    w = np.linalg.lstsq(features(Xr[tr]), yr[tr], rcond=None)[0]
    mu = features(Xr) @ w
    # >>> SOLUTION
    lo_in, hi_in, _ = split_conformal(mu[tr], yr[tr], mu[te], ALPHA)
    lo_sp, hi_sp, _ = split_conformal(mu[ca], yr[ca], mu[te], ALPHA)
    # === STUB
    #| lo_in, hi_in, _ = ...   # TODO: q_hat from the training residuals
    #| lo_sp, hi_sp, _ = ...   # TODO: q_hat from the calibration samples
    # <<< END
    cov_in.append(np.mean((lo_in <= yr[te]) & (yr[te] <= hi_in)))
    cov_split.append(np.mean((lo_sp <= yr[te]) & (yr[te] <= hi_sp)))
results["a2"]["small"] = dict(in_sample=float(np.mean(cov_in)), split=float(np.mean(cov_split)),
                              theory=conformal_rank(N_SMALL, ALPHA) / (N_SMALL + 1))
print(f"10 training samples, average coverage: q_hat from training residuals {np.mean(cov_in):.3f}, "
      f"from 10 calibration samples {np.mean(cov_split):.3f} (k/(n+1) = {results['a2']['small']['theory']:.3f})")

# %% [markdown]
# **Stop and explain.** The regression is not the FLD retrieval: its weights are about 9.5 % smaller. Does that threaten the coverage? And which step of the coverage proof fails when $\hat q$ is taken from the training residuals?

# %% [markdown] solution
# **Answer.** No. The coverage statement contains no assumption about the model: the model only defines the score, and the lemma holds for any score function that is fixed before the calibration and test points are looked at. A poor model gives large scores, hence a large $\hat q$ and wide intervals, with the same coverage. (The smaller weights are themselves correct for the purpose: regressing the truth on noisy measurements shrinks towards the population mean, the attenuation of Week 1.6 seen from the other side. The fit minimises the squared prediction error over this population; it is not an unbiased retrieval for an individual pixel.)
#
# With training residuals, the score function was chosen by looking at the calibration points: least squares made those ten residuals small on purpose. A fresh test residual is then not exchangeable with them (it is systematically larger: the fit has used up three of ten degrees of freedom), and the step "the test score is equally likely to hold any rank" fails. The result is coverage far below $1 - \alpha$, and the shortfall grows with the flexibility of the model; for an interpolating network the training residuals are zero and the interval has no width.

# %% [markdown]
# ## A3. The coverage of one calibration set is a draw from a Beta distribution
#
# The guarantee of A2 is an average over calibration sets **and** test points. Once a calibration set is fixed, $\hat q$ is a number, and the coverage of the resulting intervals over future test points is $G(\hat q)$, with $G$ the distribution function of the score. The notes show that for independent scores with a continuous distribution
#
# $$G(\hat q) \sim \text{Beta}(k,\ n + 1 - k) .$$
#
# 1. Keep the model of A2. Draw many calibration sets of size $n = 20, 100, 1000$, compute $\hat q$ for each, and evaluate the coverage of each against a pool of one million test scores. Compare mean, standard deviation and the 5 % and 95 % quantiles with the Beta distribution.
# 2. A colleague validates each of the $n = 1000$ calibrations on its own test set of $m = 2000$ samples with the exact binomial test of Week 1.2: is 0.90 inside the 95 % Clopper–Pearson interval? Count how often the answer is no, and compute the same number in closed form from the beta-binomial distribution.
# 3. A guarantee for **this** calibration set: find the smallest rank $k'$ such that $P\big(\text{Beta}(k', n + 1 - k') < 1 - \alpha\big) \le \delta = 0.05$ for $n = 1000$, and check it.

# %%
def score_pool(n_total, rng, chunk=100_000):
    """Absolute residuals of the fixed model of A2 on fresh samples."""
    out = []
    for start in range(0, n_total, chunk):
        X, y = make_pixels(min(chunk, n_total - start), rng)
        out.append(np.abs(y - features(X) @ w_ols))
    return np.concatenate(out)

test_pool = np.sort(score_pool(1_000_000, rng))
cal_pool = score_pool(1_000_000, rng)

def coverage_given_calibration(q_hat):
    """Coverage over the test pool of the set {score <= q_hat}, for each q_hat."""
    # >>> SOLUTION
    return np.searchsorted(test_pool, q_hat, side="right") / len(test_pool)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a3"] = {}
cov_by_n = {}
print(f"{'n':>5s} {'k':>4s} {'draws':>6s} | {'mean':>7s} {'Beta':>7s} | {'sd':>7s} {'Beta':>7s} | {'5 %':>7s} {'Beta':>7s} | {'95 %':>7s} {'Beta':>7s} | {'KS':>6s}")
for n in (20, 100, 1000):
    draws = len(cal_pool) // n                    # every calibration set the pool holds: 50 000, 10 000, 1000
    cal_sets = cal_pool[: draws * n].reshape(draws, n)
    k = conformal_rank(n, ALPHA)
    # >>> SOLUTION
    cov = coverage_given_calibration(conformal_quantile(cal_sets, ALPHA))
    beta = stats.beta(k, n + 1 - k)
    # === STUB
    #| cov = ...    # TODO: one coverage value per calibration set
    #| beta = ...   # TODO: the frozen scipy distribution the notes predict
    # <<< END
    cov_by_n[n] = cov
    row = dict(k=k, draws=draws, mean=float(cov.mean()), sd=float(cov.std(ddof=1)), q05=float(np.quantile(cov, 0.05)),
               q95=float(np.quantile(cov, 0.95)), beta_mean=float(beta.mean()), beta_sd=float(beta.std()),
               beta_q05=float(beta.ppf(0.05)), beta_q95=float(beta.ppf(0.95)), ks=float(stats.kstest(cov, beta.cdf).statistic),
               frac_below_nominal=float(np.mean(cov < 1 - ALPHA)))
    results["a3"][str(n)] = row
    print(f"{n:5d} {k:4d} {draws:6d} | {row['mean']:7.4f} {row['beta_mean']:7.4f} | {row['sd']:7.4f} {row['beta_sd']:7.4f} | "
          f"{row['q05']:7.4f} {row['beta_q05']:7.4f} | {row['q95']:7.4f} {row['beta_q95']:7.4f} | {row['ks']:6.3f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
for ax, n in zip(axes, (20, 100, 1000)):
    k = conformal_rank(n, ALPHA)
    grid = np.linspace(cov_by_n[n].min(), 1.0, 300)
    ax.hist(cov_by_n[n], bins=40, density=True, color="0.75")
    ax.plot(grid, stats.beta.pdf(grid, k, n + 1 - k), "k", lw=1)
    ax.axvline(1 - ALPHA, color="k", ls=":", lw=0.8)
    ax.set_title(f"n = {n}: Beta({k}, {n + 1 - k})", fontsize=9); ax.set_xlabel("coverage of one calibration set")
plt.tight_layout(); plt.show()

# %%
# 2. the colleague's binomial test on m test samples per calibration set (n = 1000)
M_TEST, N_BIG = 2000, 1000
k_big = conformal_rank(N_BIG, ALPHA)
q_draws = conformal_quantile(cal_pool.reshape(-1, N_BIG), ALPHA)
counts = np.array([np.sum(rng.choice(test_pool, M_TEST) <= q) for q in q_draws])
c_grid = np.arange(M_TEST + 1)
excluded = np.array([not (lo_ <= 1 - ALPHA <= hi_) for lo_, hi_ in (clopper_pearson(int(c), M_TEST, 0.05) for c in c_grid)])
# >>> SOLUTION
reject_sim = float(np.mean(excluded[counts]))
reject_theory = float(stats.betabinom.pmf(c_grid, M_TEST, k_big, N_BIG + 1 - k_big)[excluded].sum())
reject_fixed = float(stats.binom.pmf(c_grid, M_TEST, 1 - ALPHA)[excluded].sum())
# === STUB
#| reject_sim = ...      # TODO: fraction of calibration sets whose count falls where 0.90 is excluded
#| reject_theory = ...   # TODO: the same probability from stats.betabinom(M_TEST, k_big, N_BIG + 1 - k_big)
#| reject_fixed = ...    # TODO: and if the coverage were exactly 0.90 for every calibration set (stats.binom)
# <<< END
sd_obs = float((counts / M_TEST).std(ddof=1))
sd_bb = float(stats.betabinom.std(M_TEST, k_big, N_BIG + 1 - k_big) / M_TEST)
results["a3"]["binomial_test"] = dict(m=M_TEST, reject_sim=reject_sim, reject_theory=reject_theory, reject_fixed=reject_fixed,
                                      sd_observed=sd_obs, sd_betabinom=sd_bb, sd_binom=float(np.sqrt(ALPHA * (1 - ALPHA) / M_TEST)))
print(f"observed coverage on m = {M_TEST}: sd over calibration sets {sd_obs:.4f}; beta-binomial {sd_bb:.4f}; binomial alone {np.sqrt(ALPHA * (1 - ALPHA) / M_TEST):.4f}")
print(f"0.90 outside the 95 % Clopper-Pearson interval: simulated {reject_sim:.3f}, beta-binomial {reject_theory:.3f}, "
      f"if every calibration had coverage exactly 0.90: {reject_fixed:.3f}")

# 3. a rank that protects this calibration set
DELTA = 0.05
# >>> SOLUTION
k_pac = next(k for k in range(k_big, N_BIG + 1) if stats.beta.cdf(1 - ALPHA, k, N_BIG + 1 - k) <= DELTA)
# === STUB
#| k_pac = ...   # TODO: smallest k with P(Beta(k, n + 1 - k) < 1 - ALPHA) <= DELTA
# <<< END
sorted_sets = np.sort(cal_pool.reshape(-1, N_BIG), axis=1)
cov_plain = coverage_given_calibration(sorted_sets[:, k_big - 1])
cov_pac = coverage_given_calibration(sorted_sets[:, k_pac - 1])
results["a3"]["pac"] = dict(k=k_big, k_pac=int(k_pac), frac_ok_plain=float(np.mean(cov_plain >= 1 - ALPHA)),
                            frac_ok_pac=float(np.mean(cov_pac >= 1 - ALPHA)), beta_ok_plain=float(stats.beta.sf(1 - ALPHA, k_big, N_BIG + 1 - k_big)),
                            beta_ok_pac=float(stats.beta.sf(1 - ALPHA, k_pac, N_BIG + 1 - k_pac)),
                            mean_cov_pac=float(cov_pac.mean()), width_ratio=float(np.mean(sorted_sets[:, k_pac - 1] / sorted_sets[:, k_big - 1])))
print(f"rank {k_big}: coverage of the calibration set at hand is at least 0.90 in {np.mean(cov_plain >= 1 - ALPHA):.3f} of draws "
      f"(Beta: {results['a3']['pac']['beta_ok_plain']:.3f})")
print(f"rank {k_pac}: in {np.mean(cov_pac >= 1 - ALPHA):.3f} of draws (Beta: {results['a3']['pac']['beta_ok_pac']:.3f}); "
      f"mean coverage {cov_pac.mean():.4f}, intervals wider by {100 * (results['a3']['pac']['width_ratio'] - 1):.1f} %")

# %% [markdown]
# **Stop and explain.** (a) The colleague's test is exact, the conformal procedure is correct, and yet the test fails several times more often than its level. Which of the two is answering the wrong question? (b) State in one sentence each what the rank $k$ and the rank $k'$ promise. Where has the second kind of statement appeared in classical metrology?

# %% [markdown] solution
# **Answer.** (a) Neither is wrong; they are about different quantities. The binomial test asks whether the coverage of *this* calibration, which is one number $G(\hat q)$, equals 0.90. It does not: it is a draw from $\text{Beta}(901, 100)$, with a standard deviation of 0.0095, larger than the resolution of a test on 2000 samples (0.0067). The test detects, correctly, that this calibration's coverage is 0.89 or 0.91. The conformal guarantee is about the average over calibrations, and that average is $901/1001$. A validation of a conformal procedure on one calibration set must therefore compare the observed count with the beta-binomial distribution, or equivalently allow a tolerance of $\sqrt{\alpha(1-\alpha)(1/m + 1/(n+2))}$ on the coverage. With $n = 100$ calibration samples the coverage of one calibration is anywhere between 0.85 and 0.94, and no test set can change that.
#
# (b) Rank $k$: averaged over calibration sets and test points, at least 90 % of intervals cover. Rank $k'$: with probability at least 95 % over the calibration set, the intervals built from it cover at least 90 % of future test points. The second is a distribution-free **tolerance interval** with content 90 % and confidence 95 % (Wilks, 1941): the order-statistic construction is the same, and so is the Beta distribution behind it. The price is a few percent in width.

# %% [markdown]
# ## A4. Adaptive intervals: a noise budget as the score, and conformalised quantile regression
#
# The interval of A2 has the same width for every patch, although a bright patch carries two to three times the noise of a dark one. Two scores that adapt:
#
# **Normalised residual.** $s(x, y) = |y - \hat\mu(x)|/u(x)$ for any positive $u$; the interval is $\hat\mu(x) \pm \hat q\,u(x)$. Take for $u$ the shot-and-read-noise budget of the FLD retrieval (Weeks 1.1, 1.5, 1.7):
# $$u^2(L) = \frac{K\,K_\text{rad}\,L + \sigma_\text{read}^2}{N_\text{pix}\,K_\text{rad}^2}, \qquad u_F^2 = \frac{u^2(L_\text{in}) + d^2\,u^2(L_\text{out})}{(1-d)^2},$$
# with $K_\text{rad}$ the DN per unit radiance. Then $\hat q$ is a coverage factor determined from data: $U = \hat q\,u_F$.
#
# **Conformalised quantile regression (CQR).** Fit the 5 % and 95 % quantiles $\hat q_\text{lo}(x), \hat q_\text{hi}(x)$ by minimising the pinball loss $\rho_\tau(y - q) = \max\{\tau(y - q),\ (\tau - 1)(y - q)\}$ on the training set. Score $s(x, y) = \max\{\hat q_\text{lo}(x) - y,\ y - \hat q_\text{hi}(x)\}$; interval $[\hat q_\text{lo}(x) - \hat q,\ \hat q_\text{hi}(x) + \hat q]$.
#
# For a linear quantile model $q = \boldsymbol\phi^\top\boldsymbol\beta$ the minimisation is a linear programme: with $y_i - \boldsymbol\phi_i^\top\boldsymbol\beta = a_i - b_i$, $a_i, b_i \ge 0$, minimise $\sum_i \tau a_i + (1 - \tau) b_i$.
#
# Implement the budget, the normalised score, the quantile regression and CQR. Compare the three methods on the test set: coverage, mean width, interval score, and coverage in five bins of brightness (measured $L_\text{out}$). Two rows without calibration are added for comparison: the budget with the Gaussian factor 1.645, and the raw quantile band. As a check of the quantile regression, the fitted 5 % line should have a lower pinball loss on the training set than the least-squares line shifted down by 1.645 residual standard deviations.

# %%
def budget_u_F(X):
    """Standard uncertainty of the FLD retrieval from shot and read noise alone, for measured (L_in, L_out)."""
    # >>> SOLUTION
    var_L = (CAM.gain * K_RAD * np.clip(X, 0, None) + CAM.read_noise**2) / N_PIX / K_RAD**2
    d = SCENE.depth
    return np.sqrt(var_L[:, 0] + d**2 * var_L[:, 1]) / (1 - d)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def normalised_conformal(mu_cal, u_cal, y_cal, mu_new, u_new, alpha):
    """Score |y - mu| / u. Returns (lower, upper, q_hat)."""
    # >>> SOLUTION
    q = conformal_quantile(np.abs(y_cal - mu_cal) / u_cal, alpha)
    return mu_new - q * u_new, mu_new + q * u_new, q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pinball(y, q, tau):
    """Mean pinball loss of the predictions q for the tau-quantile."""
    # >>> SOLUTION
    u = y - q
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_quantile(Phi, y, tau):
    """Coefficients of the linear tau-quantile regression, by linear programming (scipy.optimize.linprog, method 'highs')."""
    # >>> SOLUTION
    n, p = Phi.shape
    cost = np.concatenate([np.zeros(p), tau * np.ones(n), (1 - tau) * np.ones(n)])
    A = sparse.hstack([sparse.csr_matrix(Phi), sparse.eye(n), -sparse.eye(n)], format="csr")
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    return optimize.linprog(cost, A_eq=A, b_eq=y, bounds=bounds, method="highs").x[:p]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cqr(lo_cal, hi_cal, y_cal, lo_new, hi_new, alpha):
    """Conformalised quantile regression. Returns (lower, upper, q_hat)."""
    # >>> SOLUTION
    q = conformal_quantile(np.maximum(lo_cal - y_cal, y_cal - hi_cal), alpha)
    return lo_new - q, hi_new + q, q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

u_cal, u_te = budget_u_F(X_cal), budget_u_F(X_te)
b_lo, b_hi = fit_quantile(features(X_tr), y_tr, ALPHA / 2), fit_quantile(features(X_tr), y_tr, 1 - ALPHA / 2)
qlo_cal, qhi_cal = features(X_cal) @ b_lo, features(X_cal) @ b_hi
qlo_te, qhi_te = features(X_te) @ b_lo, features(X_te) @ b_hi

edges = np.quantile(X_te[:, 1], np.linspace(0, 1, 6))
bin_of = np.clip(np.digitize(X_te[:, 1], edges) - 1, 0, 4)

def evaluate(lower, upper):
    inside = (lower <= y_te) & (y_te <= upper)
    return dict(coverage=float(inside.mean()), width=float(np.mean(upper - lower)), interval_score=interval_score(lower, upper, y_te, ALPHA),
                by_bin=[float(inside[bin_of == b].mean()) for b in range(5)], width_by_bin=[float(np.mean((upper - lower)[bin_of == b])) for b in range(5)])

lo_n, hi_n, q_norm = normalised_conformal(mu_cal, u_cal, y_cal, mu_te, u_te, ALPHA)
lo_c, hi_c, q_cqr = cqr(qlo_cal, qhi_cal, y_cal, qlo_te, qhi_te, ALPHA)
z90 = float(stats.norm.ppf(1 - ALPHA / 2))
results["a4"] = {
    "absolute": dict(q_hat=float(q_abs), **evaluate(lo, hi)),
    "normalised": dict(q_hat=float(q_norm), **evaluate(lo_n, hi_n)),
    "cqr": dict(q_hat=float(q_cqr), **evaluate(lo_c, hi_c)),
    "raw_budget": evaluate(mu_te - z90 * u_te, mu_te + z90 * u_te),
    "raw_qr": evaluate(qlo_te, qhi_te),
    "b_lo": b_lo.tolist(), "b_hi": b_hi.tolist(),
    "train_below": [float(np.mean(y_tr < features(X_tr) @ b_lo)), float(np.mean(y_tr < features(X_tr) @ b_hi))],
    "pinball": dict(lo_fit=pinball(y_tr, features(X_tr) @ b_lo, ALPHA / 2), lo_ols_shifted=pinball(y_tr, features(X_tr) @ w_ols - z90 * np.std(y_tr - features(X_tr) @ w_ols), ALPHA / 2)),
    "u_F_by_bin": [float(u_te[bin_of == b].mean()) for b in range(5)],
    "resid_sd_by_bin": [float((y_te - mu_te)[bin_of == b].std()) for b in range(5)],
    "bin_edges": edges.tolist(),
}
print(f"{'method':<28s} {'q_hat':>7s} {'coverage':>9s} {'width':>7s} {'int. score':>11s}   coverage by brightness bin (dark to bright)")
for name, label in (("raw_budget", "budget, k = 1.645, no cal."), ("raw_qr", "quantile regr., no cal."), ("absolute", "split, absolute residual"),
                    ("normalised", "split, budget-normalised"), ("cqr", "CQR")):
    m = results["a4"][name]
    q_txt = f"{m['q_hat']:7.4f}" if "q_hat" in m else f"{'':>7s}"
    print(f"{label:<28s} {q_txt} {m['coverage']:9.4f} {m['width']:7.4f} {m['interval_score']:11.4f}   " + "  ".join(f"{c:.3f}" for c in m["by_bin"]))
print(f"\nmean budget u_F by bin:      " + "  ".join(f"{v:.3f}" for v in results["a4"]["u_F_by_bin"]))
print(f"sd of the residual by bin:   " + "  ".join(f"{v:.3f}" for v in results["a4"]["resid_sd_by_bin"]))
print(f"fraction of training targets below the fitted 5 % and 95 % lines: {results['a4']['train_below']}")
print(f"pinball loss at tau = 0.05: fitted quantile line {results['a4']['pinball']['lo_fit']:.5f}, least-squares line shifted by 1.645 sd {results['a4']['pinball']['lo_ols_shifted']:.5f}")

sub = rng.choice(N_TEST, 400, replace=False)
order = sub[np.argsort(X_te[sub, 1])]
fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
for ax, (lower, upper, title) in zip(axes, ((lo, hi, "absolute residual"), (lo_n, hi_n, "budget-normalised"), (lo_c, hi_c, "CQR"))):
    ax.fill_between(X_te[order, 1], (lower - mu_te)[order], (upper - mu_te)[order], color="0.8", step="mid")
    ax.plot(X_te[order, 1], (y_te - mu_te)[order], "k.", ms=2)
    ax.set_title(title, fontsize=9); ax.set_xlabel("measured L_out")
axes[0].set_ylabel("F minus prediction"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) All three conformal methods have 90 % coverage. Two quantities in the table still tell them apart: which, and what does each measure? (b) The conformal coverage factor for the budget came out near 2.0, not 1.645. Give the two reasons. What did the calibration step do for a budget that is incomplete? (c) $\hat q$ of CQR is tiny compared with the width of the interval, and here it is negative. What does the sign mean?

# %% [markdown] solution
# **Answer.** (a) The coverage by brightness and the interval score. Marginal coverage is fixed by construction, so it cannot rank the methods. The absolute-residual interval has one width for all patches: it covers nearly all of the darkest fifth of the patches and 79 % of the brightest fifth, and the average over both is 90 %. That is what "marginal" allows. The interval score of Week 1.11 charges for width and for misses in proportion to their size; it is proper for the pair of quantiles, so it rewards intervals that are close to the conditional quantiles of $F$ given $x$. It ranks the normalised score and CQR ahead of the constant width by about 10 %, although the mean widths differ by only 5 %. Conformal calibration fixes coverage; the score still has to judge sharpness and the allocation of width.
#
# (b) First, the budget contains shot and read noise only, and the band depth scatters from patch to patch by 0.15 %: an error of $254.6 \times 0.0006 = 0.15$ in $F$ at $L_\text{out} = 154$, growing with brightness, not in the budget. Second, the prediction is a shrunk regression, so part of its error is the shrinkage bias, which is not noise at all. The uncalibrated interval $\hat\mu \pm 1.645\,u_F$ covers about 82 %, not 90 %. The calibration step measured by how much the budget is short on average and inflated the coverage factor accordingly, without knowing why. It repaired the marginal coverage, not the shape: the shrinkage error does not depend on brightness, so it matters most where the noise is smallest, and the band-depth term grows with brightness faster than the budget does. The residual exceeds the budget most at the two ends (compare the two printed rows), and the coverage by bin is slightly low there and slightly high in the middle. A conformal coverage factor well above the Gaussian one is a finding about the budget and should be reported as such.
#
# (c) That the raw quantile band was slightly too wide: more than 90 % of the calibration targets were inside it (the table shows 91 % on the test set), and CQR moves both bounds inwards by $|\hat q|$. A positive value would mean a band that is too narrow, which is the usual case for a flexible quantile model fitted on few data. The correction is the same constant for all $x$, in the units of $y$; all the adaptivity comes from the quantile regressors.

# %% [markdown]
# ## A5. Prediction sets for a three-class problem
#
# **Teaching population.** Three kinds of patch: soil ($F = 0$, $r \sim U(0.10, 0.35)$, 30 %), stressed vegetation ($F \sim \mathcal N(0.9, 0.35^2)$, 35 %) and healthy vegetation ($F \sim \mathcal N(1.7, 0.35^2)$, 35 %), both with $r \sim U(0.25, 0.55)$. Features: the FLD retrieval and the measured $L_\text{out}$. The classifier, given, is a Gaussian discriminant fitted on 600 patches; it returns class probabilities $\hat\pi_j(x)$.
#
# Two scores for a label $y$ at $x$:
# - **LAC** (least ambiguous classifier): $s = 1 - \hat\pi_y(x)$.
# - **APS** (adaptive prediction sets): order the labels by decreasing $\hat\pi$; $s = \sum_{j \text{ before } y} \hat\pi_j(x) + U\,\hat\pi_y(x)$, with $U \sim U(0, 1)$ drawn once per sample.
#
# The set is $\{y : s(x, y) \le \hat q\}$ in both cases. Implement `aps_scores` for **all** labels at once (the calibration score is its entry at the true label), and compare the two methods at $\alpha = 0.10$: coverage, mean set size, fraction of empty sets, coverage by true class, and coverage on ambiguous patches (top probability below 0.8) against the rest.

# %%
CLASSES = ("soil", "stressed", "healthy")

def make_classes(n, rng):
    """Teaching population: returns features Z = (FLD retrieval, measured L_out) and the class index."""
    c = rng.choice(3, n, p=[0.30, 0.35, 0.35])
    r = np.where(c == 0, rng.uniform(0.10, 0.35, n), rng.uniform(0.25, 0.55, n))
    F = np.where(c == 0, 0.0, np.clip(np.where(c == 1, 0.9, 1.7) + 0.35 * rng.standard_normal(n), 0, None))
    X = measure(r, F, rng)
    return np.column_stack([fld(X[:, 0], X[:, 1], SCENE.E_in, SCENE.E_out), X[:, 1]]), c

def gda_fit(Z, c):
    return [(np.mean(c == j), Z[c == j].mean(axis=0), np.cov(Z[c == j].T)) for j in range(3)]

def gda_proba(model, Z):
    logp = np.column_stack([np.log(p) + stats.multivariate_normal(m, S).logpdf(Z) for p, m, S in model])
    P = np.exp(logp - logp.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)

def lac_scores(P):
    """LAC score of every label: array of the shape of P."""
    # >>> SOLUTION
    return 1.0 - P
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def aps_scores(P, u):
    """Randomised APS score of every label: mass of the labels ranked before it, plus u times its own."""
    # >>> SOLUTION
    order = np.argsort(-P, axis=1)
    P_sorted = np.take_along_axis(P, order, axis=1)
    s_sorted = np.cumsum(P_sorted, axis=1) - P_sorted + u[:, None] * P_sorted
    S = np.empty_like(P)
    np.put_along_axis(S, order, s_sorted, axis=1)
    return S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conformal_sets(S_cal, c_cal, S_new, alpha):
    """Boolean array (n_new, n_classes) of the labels in each set, and q_hat."""
    # >>> SOLUTION
    q = conformal_quantile(S_cal[np.arange(len(c_cal)), c_cal], alpha)
    return S_new <= q, q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

Z_tr, c_tr = make_classes(600, rng)
Z_cal, c_cal = make_classes(N_CAL, rng)
Z_te, c_te = make_classes(N_TEST, rng)
gda = gda_fit(Z_tr, c_tr)
P_cal, P_te = gda_proba(gda, Z_cal), gda_proba(gda, Z_te)
ambiguous = P_te.max(axis=1) < 0.8
rows = np.arange(N_TEST)

def evaluate_sets(sets):
    hit = sets[rows, c_te]
    size = sets.sum(axis=1)
    return dict(coverage=float(hit.mean()), size=float(size.mean()), empty=float(np.mean(size == 0)),
                by_class=[float(hit[c_te == j].mean()) for j in range(3)], ambiguous=float(hit[ambiguous].mean()), clear=float(hit[~ambiguous].mean()),
                size_ambiguous=float(size[ambiguous].mean()), size_clear=float(size[~ambiguous].mean()))

u_cal_aps, u_te_aps = rng.uniform(size=N_CAL), rng.uniform(size=N_TEST)
sets_lac, q_lac = conformal_sets(lac_scores(P_cal), c_cal, lac_scores(P_te), ALPHA)
sets_aps, q_aps = conformal_sets(aps_scores(P_cal, u_cal_aps), c_cal, aps_scores(P_te, u_te_aps), ALPHA)
results["a5"] = dict(accuracy=float(np.mean(P_te.argmax(axis=1) == c_te)), frac_ambiguous=float(ambiguous.mean()),
                     accuracy_by_class=[float(np.mean(P_te.argmax(axis=1)[c_te == j] == j)) for j in range(3)],
                     lac=dict(q_hat=float(q_lac), **evaluate_sets(sets_lac)), aps=dict(q_hat=float(q_aps), **evaluate_sets(sets_aps)))
print(f"classifier accuracy {results['a5']['accuracy']:.3f}; by class {np.round(results['a5']['accuracy_by_class'], 3)}; ambiguous patches {ambiguous.mean():.3f}")
print(f"{'':<5s} {'q_hat':>6s} {'coverage':>9s} {'size':>6s} {'empty':>6s}   {'soil':>6s} {'stress':>6s} {'healthy':>7s}   {'ambiguous':>9s} {'clear':>6s}   {'size amb.':>9s} {'size clear':>10s}")
for name in ("lac", "aps"):
    m = results["a5"][name]
    print(f"{name.upper():<5s} {m['q_hat']:6.3f} {m['coverage']:9.4f} {m['size']:6.3f} {m['empty']:6.3f}   " + " ".join(f"{v:6.3f}" for v in m["by_class"])
          + f"    {m['ambiguous']:9.3f} {m['clear']:6.3f}   {m['size_ambiguous']:9.3f} {m['size_clear']:10.3f}")

# %% [markdown]
# **Stop and explain.** (a) Both methods cover 90 % and LAC has the smaller sets. What does APS buy with its larger sets? (b) APS returns an empty set for a few percent of the patches. Is that an error? (c) Neither method has 90 % coverage for each class separately. Does that contradict the guarantee?

# %% [markdown] solution
# **Answer.** (a) LAC includes every label whose probability is at least $1 - \hat q$. On a clear patch that is one label, and the set is right as often as the classifier is; on an ambiguous patch it is one or two labels, and the set misses often. LAC spends its 10 % of misses where they are cheapest in set size, on the hard cases, which keeps the average size small (it is the smallest possible when the probabilities are the true ones) and is the least informative behaviour for a user who wants to know *which* patches are uncertain. APS accumulates probability mass until $\hat q$ is reached: if the classifier's probabilities were the true ones, that would give 90 % coverage at every $x$. With an estimated classifier it gives nearly equal coverage on ambiguous and clear patches, and more even coverage across the classes, for larger sets on the ambiguous ones.
#
# (b) No. On a patch where the top probability is 0.999, a set that always contains the top label covers with probability 0.999. To reach 90 % conditionally and not more, the randomised rule drops the top label with probability about 0.1, which leaves nothing. The empty sets are how exact coverage is paid for on easy inputs; they carry no information about the patch. In use one replaces an empty set by the top label, which can only increase coverage, and accepts over-coverage on easy inputs. Libraries differ in this choice (Part L).
#
# (c) No. The guarantee is marginal: over patches of all classes in the proportions of the population. Soil is easy and covered almost always by LAC; the two vegetation classes pay for it. Coverage within each class needs a calibration within each class, which is the subject of Week 2.12.

# %% [markdown]
# ## Part L — The same with MAPIE
#
# **Check the version first.** MAPIE changed its interface completely between 0.x and 1.0. In 0.x one class did everything (`MapieRegressor(estimator, cv="prefit").fit(X_cal, y_cal)`, then `.predict(X, alpha=0.1)`). From 1.0 there is one class per method, the level is a `confidence_level` given at construction, and the steps are explicit: `.fit(X_train, y_train)` (skipped with `prefit=True`), `.conformalize(X_cal, y_cal)`, then `.predict_interval(X)` or `.predict_set(X)`, which return the point prediction and an array of shape `(n, 2, n_levels)` (bounds) or `(n, n_classes, n_levels)` (boolean membership). This part is written against 1.x and refuses to run otherwise.
#
# Use scikit-learn estimators fitted on the training sets of Part A, pass them with `prefit=True`, and compare with your own functions applied to the **same** fitted estimators and the same calibration sets:
# 1. `SplitConformalRegressor` with `LinearRegression`;
# 2. `ConformalizedQuantileRegressor` with three `QuantileRegressor(quantile=..., alpha=0, solver="highs")` in the order (lower, upper, median), once with the default and once with `symmetric_correction=True`;
# 3. `SplitConformalClassifier` with `QuadraticDiscriminantAnalysis`, `conformity_score="lac"` and `"aps"`; for APS, `predict_set(Z, conformity_score_params={"include_last_label": ...})` with `True` (the default) and `"randomized"`.

# %%
import warnings

import mapie
import sklearn
from mapie.classification import SplitConformalClassifier
from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, QuantileRegressor

assert int(mapie.__version__.split(".")[0]) >= 1, f"this part is written against MAPIE 1.x; found {mapie.__version__}"
print(f"MAPIE {mapie.__version__}, scikit-learn {sklearn.__version__}")
warnings.filterwarnings("ignore", category=UserWarning)
results["lib"] = dict(mapie_version=mapie.__version__)

# 1. split conformal
lin = LinearRegression().fit(X_tr, y_tr)
# >>> SOLUTION
mapie_split = SplitConformalRegressor(estimator=lin, confidence_level=1 - ALPHA, prefit=True).conformalize(X_cal, y_cal)
_, pis = mapie_split.predict_interval(X_te)
# === STUB
#| mapie_split = ...   # TODO: SplitConformalRegressor on the fitted `lin`, conformalised on (X_cal, y_cal)
#| _, pis = ...        # TODO: predict_interval on X_te
# <<< END
mine = split_conformal(lin.predict(X_cal), y_cal, lin.predict(X_te), ALPHA)
results["lib"]["split"] = dict(max_diff=float(max(np.abs(pis[:, 0, 0] - mine[0]).max(), np.abs(pis[:, 1, 0] - mine[1]).max())),
                               coef_diff=float(np.abs(np.r_[lin.intercept_, lin.coef_] - w_ols).max()),
                               coverage=float(np.mean((pis[:, 0, 0] <= y_te) & (y_te <= pis[:, 1, 0]))))
print(f"split: largest difference between MAPIE's bounds and yours {results['lib']['split']['max_diff']:.2e}; coverage {results['lib']['split']['coverage']:.4f}")

# 2. conformalised quantile regression
qr = [QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(X_tr, y_tr) for tau in (ALPHA / 2, 1 - ALPHA / 2, 0.5)]
# >>> SOLUTION
mapie_cqr = ConformalizedQuantileRegressor(estimator=qr, confidence_level=1 - ALPHA, prefit=True).conformalize(X_cal, y_cal)
_, pis_default = mapie_cqr.predict_interval(X_te)
_, pis_sym = mapie_cqr.predict_interval(X_te, symmetric_correction=True)
# === STUB
#| mapie_cqr = ...        # TODO: ConformalizedQuantileRegressor on the list `qr`, conformalised on (X_cal, y_cal)
#| _, pis_default = ...   # TODO: predict_interval on X_te
#| _, pis_sym = ...       # TODO: the same with symmetric_correction=True
# <<< END
lo_cal_sk, hi_cal_sk, lo_te_sk, hi_te_sk = qr[0].predict(X_cal), qr[1].predict(X_cal), qr[0].predict(X_te), qr[1].predict(X_te)
mine_sym = cqr(lo_cal_sk, hi_cal_sk, y_cal, lo_te_sk, hi_te_sk, ALPHA)
# two one-sided corrections, each at alpha / 2
q_low = conformal_quantile(lo_cal_sk - y_cal, ALPHA / 2)
q_high = conformal_quantile(y_cal - hi_cal_sk, ALPHA / 2)
diff = lambda p, lower, upper: float(max(np.abs(p[:, 0, 0] - lower).max(), np.abs(p[:, 1, 0] - upper).max()))
cover = lambda p: float(np.mean((p[:, 0, 0] <= y_te) & (y_te <= p[:, 1, 0])))
results["lib"]["cqr"] = dict(coef_diff=float(max(np.abs(np.r_[qr[0].intercept_, qr[0].coef_] - b_lo).max(), np.abs(np.r_[qr[1].intercept_, qr[1].coef_] - b_hi).max())),
                             sym_vs_mine=diff(pis_sym, mine_sym[0], mine_sym[1]), default_vs_mine=diff(pis_default, mine_sym[0], mine_sym[1]),
                             default_vs_two_sided=diff(pis_default, lo_te_sk - q_low, hi_te_sk + q_high),
                             q_sym=float(mine_sym[2]), q_low=float(q_low), q_high=float(q_high),
                             coverage_default=cover(pis_default), coverage_sym=cover(pis_sym),
                             width_default=float(np.mean(pis_default[:, 1, 0] - pis_default[:, 0, 0])), width_sym=float(np.mean(pis_sym[:, 1, 0] - pis_sym[:, 0, 0])),
                             miss_low_default=float(np.mean(y_te < pis_default[:, 0, 0])), miss_high_default=float(np.mean(y_te > pis_default[:, 1, 0])),
                             miss_low_sym=float(np.mean(y_te < pis_sym[:, 0, 0])), miss_high_sym=float(np.mean(y_te > pis_sym[:, 1, 0])))
m = results["lib"]["cqr"]
print(f"quantile regression: largest difference between scikit-learn's coefficients and your linear programme {m['coef_diff']:.2e}")
print(f"CQR, symmetric_correction=True: difference to yours {m['sym_vs_mine']:.2e}; coverage {m['coverage_sym']:.4f}; misses below / above {m['miss_low_sym']:.4f} / {m['miss_high_sym']:.4f}")
print(f"CQR, default:                   difference to yours {m['default_vs_mine']:.2e}; to two one-sided corrections at alpha/2 {m['default_vs_two_sided']:.2e};"
      f" coverage {m['coverage_default']:.4f}; misses below / above {m['miss_low_default']:.4f} / {m['miss_high_default']:.4f}")
print(f"   q_hat symmetric {m['q_sym']:.4f}; one-sided: lower {m['q_low']:.4f}, upper {m['q_high']:.4f}")

# 3. classification
qda = QuadraticDiscriminantAnalysis().fit(Z_tr, c_tr)
Pq_cal, Pq_te = qda.predict_proba(Z_cal), qda.predict_proba(Z_te)
# >>> SOLUTION
mapie_lac = SplitConformalClassifier(estimator=qda, confidence_level=1 - ALPHA, conformity_score="lac", prefit=True).conformalize(Z_cal, c_cal)
sets_mapie_lac = mapie_lac.predict_set(Z_te)[1][:, :, 0]
mapie_aps = SplitConformalClassifier(estimator=qda, confidence_level=1 - ALPHA, conformity_score="aps", prefit=True, random_state=0).conformalize(Z_cal, c_cal)
sets_mapie_aps = {str(opt): mapie_aps.predict_set(Z_te, conformity_score_params={"include_last_label": opt})[1][:, :, 0] for opt in (True, "randomized")}
# === STUB
#| sets_mapie_lac = ...   # TODO: boolean (n, 3) array from SplitConformalClassifier with conformity_score="lac"
#| mapie_aps = ...        # TODO: the same with conformity_score="aps" and random_state=0
#| sets_mapie_aps = ...   # TODO: dict with keys "True" and "randomized": sets for the two values of include_last_label
# <<< END
mine_lac, _ = conformal_sets(lac_scores(Pq_cal), c_cal, lac_scores(Pq_te), ALPHA)
mine_aps, _ = conformal_sets(aps_scores(Pq_cal, u_cal_aps), c_cal, aps_scores(Pq_te, u_te_aps), ALPHA)
negligible = Pq_te < 1e-6                           # labels the classifier has ruled out
results["lib"]["classification"] = dict(
    proba_diff=float(np.abs(Pq_te - P_te).max()), lac_identical=bool(np.array_equal(sets_mapie_lac, mine_lac)),
    mine_aps=dict(**evaluate_sets(mine_aps), negligible_included=float(np.mean((mine_aps & negligible).any(axis=1)))),
    aps_default=dict(**evaluate_sets(sets_mapie_aps["True"]), negligible_included=float(np.mean((sets_mapie_aps["True"] & negligible).any(axis=1)))),
    aps_randomized=dict(**evaluate_sets(sets_mapie_aps["randomized"]), negligible_included=float(np.mean((sets_mapie_aps["randomized"] & negligible).any(axis=1)))))
m = results["lib"]["classification"]
print(f"\nLAC: MAPIE's sets identical to yours: {m['lac_identical']}")
print(f"{'APS':<34s} {'coverage':>9s} {'size':>6s} {'empty':>6s} {'ambiguous':>10s} {'clear':>6s} {'sets with a label of probability < 1e-6':>41s}")
for key, label in (("mine_aps", "from scratch, randomised"), ("aps_default", "MAPIE, include_last_label=True"), ("aps_randomized", "MAPIE, include_last_label='randomized'")):
    print(f"{label:<34s} {m[key]['coverage']:9.4f} {m[key]['size']:6.3f} {m[key]['empty']:6.3f} {m[key]['ambiguous']:10.3f} {m[key]['clear']:6.3f} {m[key]['negligible_included']:41.3f}")

# %% [markdown]
# **Stop and explain.** (a) MAPIE's default CQR is not the formula of the notes. What does it compute, why is it valid, and what does it guarantee that the symmetric version does not? (b) MAPIE's default APS covers about 98 %, not 90 %. Why, and is it wrong? (c) What is the general lesson for using a conformal library?

# %% [markdown] solution
# **Answer.** (a) Two separate corrections: the $\lceil (n+1)(1 - \alpha/2) \rceil$-th smallest of $\hat q_\text{lo}(x_i) - y_i$ for the lower bound and of $y_i - \hat q_\text{hi}(x_i)$ for the upper. By the lemma each bound is violated with probability at most $\alpha/2$, and by the union bound the interval covers with probability at least $1 - \alpha$. It controls each tail separately, which the symmetric score does not: the symmetric interval may put most of its misses on one side (here it does not, and the two versions differ by 0.0003 in the bounds). The price is that the two-sided coverage may exceed $1 - \alpha$ (the two miss events are disjoint here, so it is close to $1 - \alpha$ anyway) and that each one-sided quantile sits further in the tail, where it is noisier.
#
# (b) With `include_last_label=True` the label at which the cumulative probability crosses $\hat q$ is always included, and a set is never empty. The calibration scores are the randomised ones, so $\hat q$ is the threshold that gives 90 % *with* the random exclusion; including the crossing label every time adds coverage. It is valid (coverage at least $1 - \alpha$) and conservative, by a choice the documentation states. With `"randomized"` the coverage returns to about 90 % and empty sets appear, as in A5.
#
# One further difference, observed with MAPIE 1.6.0 on these data: with `"randomized"`, several percent of MAPIE's sets (6 % in the executed run) contain a label whose probability is below $10^{-6}$, and your construction never does. They occur only where the discriminant's probability for one class is below about $10^{-16}$, so that two cumulative sums are equal in floating point; the tie is then resolved towards the label with the lowest index, here soil, and that label is the one kept or dropped at random. The sets are larger than intended and the coverage is not reduced. If your version differs, the last column may read zero.
#
# (c) "Conformal" fixes the guarantee, not the construction: the score, the treatment of the two tails, randomisation and the handling of empty sets are choices, and defaults differ between libraries and between versions of one library. Before trusting a number, reproduce one case from the definition, as done here: the split interval, the symmetric CQR and the LAC sets agree with the from-scratch versions to machine precision, and the two places where they do not agree were both choices, found by comparing.

# %% [markdown]
# ## Part B — A random split on your own frames (optional, 30 min)
#
# **Own data.** There is no true fluorescence in your frames, so the task here is one whose answer is in the data: predict the in-band signal of a pixel from its continuum signal. A straight line $\mathrm{DN}_\text{in} \approx a + b\,\mathrm{DN}_\text{out}$ is the reference-ratio idea of Week 1.7; its residual is, up to scale, the part of the in-band signal that the continuum does not explain.
#
# The two images must be registered to each other pixel by pixel: the orthomosaic pair is used if the manifest lists one, otherwise the first frame of each camera (for a stereo pair without registration, parallax makes the result meaningless).
#
# 1. **Random split.** Assign every pixel at random to training, calibration or test. Fit the line, calibrate the absolute residual, and measure the test coverage.
# 2. **Spatial split.** Train and calibrate on the left half of the image, test on the right half.
#
# `MAX_PIXELS` limits the work on a large mosaic.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
MAX_PIXELS = 200_000
own = dict(standin=data.using_standin())
ortho = data.load_orthomosaic()
if {"in", "out"} <= set(ortho):
    img_in, img_out, own["source"] = np.asarray(ortho["in"][0], float), np.asarray(ortho["out"][0], float), "orthomosaic"
else:
    first = data.load_flight_frames(limit=1)
    img_in, img_out, own["source"] = np.asarray(first["in"][0], float), np.asarray(first["out"][0], float), "first frame of each camera"
if img_in.shape != img_out.shape or img_in.ndim != 2:
    own["skipped"] = f"the two images have shapes {img_in.shape} and {img_out.shape}; register them first"
    print(own["skipped"])
else:
    rng_b = np.random.default_rng(2110)
    yy, xx = np.indices(img_in.shape)
    valid = np.isfinite(img_in) & np.isfinite(img_out) & (img_in > 0) & (img_out > 0)
    pick = np.flatnonzero(valid.ravel())
    if len(pick) > MAX_PIXELS:
        pick = rng_b.choice(pick, MAX_PIXELS, replace=False)
    x_b, y_b, col = img_out.ravel()[pick], img_in.ravel()[pick], xx.ravel()[pick]
    line = lambda x_fit, y_fit: np.polyfit(x_fit, y_fit, 1)

    def split_coverage(train, cal, test):
        """Coverage on `test` of the split-conformal interval of a line fitted on `train` and calibrated on `cal`."""
        # >>> SOLUTION
        coef = line(x_b[train], y_b[train])
        lower, upper, q = split_conformal(np.polyval(coef, x_b[cal]), y_b[cal], np.polyval(coef, x_b[test]), ALPHA)
        inside = (lower <= y_b[test]) & (y_b[test] <= upper)
        return inside, q
        # === STUB
        #| raise NotImplementedError("TODO: return (boolean array over the test pixels, q_hat)")
        # <<< END

    part = rng_b.integers(0, 3, len(pick))
    inside_r, q_r = split_coverage(part == 0, part == 1, part == 2)
    left = col < np.median(col)
    half = rng_b.integers(0, 2, len(pick)).astype(bool)
    inside_s, q_s = split_coverage(left & half, left & ~half, ~left)
    cp_r = clopper_pearson(int(inside_r.sum()), len(inside_r), 0.05)
    own.update(n_pixels=int(len(pick)), n_cal_random=int(np.sum(part == 1)), n_cal_spatial=int(np.sum(left & ~half)),
               random=dict(coverage=float(inside_r.mean()), cp=list(cp_r), q_hat=float(q_r), n_test=int(len(inside_r))),
               spatial=dict(coverage=float(inside_s.mean()), q_hat=float(q_s), n_test=int(len(inside_s))))
    print(f"{own['source']}, {len(pick)} pixels")
    print(f"random split:  q_hat {q_r:8.2f} DN, test coverage {inside_r.mean():.4f}  (exact 95 % interval [{cp_r[0]:.4f}, {cp_r[1]:.4f}])")
    print(f"spatial split: q_hat {q_s:8.2f} DN, test coverage {inside_s.mean():.4f}  on the right half")
    coef_all = line(x_b[left & half], y_b[left & half])
    resid_img = img_in - np.polyval(coef_all, img_out)
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
    im = ax[0].imshow(resid_img, cmap="gray"); ax[0].set_title("residual of the line fitted on the left half (DN)", fontsize=9); plt.colorbar(im, ax=ax[0])
    ax[1].imshow(np.abs(resid_img) > q_s, cmap="gray_r"); ax[1].set_title("pixels outside the interval (spatial split)", fontsize=9)
    plt.tight_layout(); plt.show()
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - The random split gives 90 % whatever the image contains. What population is that statement about, and is it a population you care about?
# - Where in the image are the pixels that the spatially split interval misses? What do they have in common?
# - Which split of your flights would make calibration and test data exchangeable in the sense that matters for your next campaign: by pixel, by frame, by flight line, by flight, by field, by day?

# %% [markdown] solution
# **Pointers.** A random assignment of the pixels of one image makes calibration and test pixels exchangeable by construction, whatever the spatial structure: the statement "90 %" is about a randomly chosen pixel *of this image*, which was never in doubt. It says nothing about the next image. In the stand-in the spatial split shows this at once: the right half contains a fluorescence hot spot that the left half hardly has, the residual of the line there is systematically positive (the residual *is* the fluorescence signal, times $1 - d$ and the camera's gain), and the coverage falls far below 90 %. The missed pixels are the interesting ones. On real data the same happens between flight lines (illumination, viewing geometry), between fields (crop, cover fraction) and between days; the honest calibration set is drawn the way the future test data will be drawn, which usually means whole flights or fields as units, and then $n$ is the number of flights, not of pixels. Weeks 2.12 and 2.13 take up shift and dependence.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
