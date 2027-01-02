# %% [markdown]
# # Lab 2.8 — Calibrating a classifier and a regressor
#
# **Practice, 5.5 h.** A1–A4: a classifier of sunlit against shaded pixels, its reliability diagram, what the ECE does when the bins change, temperature scaling and isotonic recalibration from scratch. A5: the same with scikit-learn, and three recalibrators against the size of the calibration set. A6–A7: a regressor that predicts fluorescence with a heteroscedastic noise model, trained on a simulation and used in the field: PIT, spread–skill, recalibration, and an ensemble with its rank histogram. A8: your functions against `evaluation.py`.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.8` marks it.
#
# **`evaluation.py`** in this folder is the tested version of the functions you write here, and the module later weeks import. Treat it like `solutions/`: write your own first. Part A8 compares the two.
#
# **Everything in this lab is synthetic.** The scenes are teaching models with a known truth, which is what allows every estimate below to be compared with the quantity it estimates. No statement here has been verified on real data.

# %%
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import special, stats
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB

from uqcourse import metrics
from uqcourse.labs import save_results

rng = np.random.default_rng(208)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. A classifier and its reliability diagram (40 min)
#
# **The scene (teaching model).** Each pixel is sunlit ($y = 0$) or shaded ($y = 1$); 30 % are shaded. The classifier sees the logarithm of the radiance in two broad spectral bands. Shade multiplies the radiance in both bands by $e^{-1.2} \approx 0.30$. Within a class, the log radiance varies for two reasons: a part **common** to both bands (reflectance, leaf angle, depth of the shade), standard deviation 0.6, and a **band-specific** part, standard deviation 0.2:
#
# $$x_k = m_k - 1.2\,y + c + e_k, \qquad c \sim \mathcal N(0, 0.6^2), \quad e_k \sim \mathcal N(0, 0.2^2), \quad k = 1, 2 .$$
#
# The two features have variance $\sigma^2 = 0.40$ and correlation $\rho = 0.36/0.40 = 0.9$ within a class. Because the model is known, so is the true posterior probability $p^\ast(x)$ of shade; `true_logit` returns its log-odds.
#
# **The classifier.** Gaussian naive Bayes (scikit-learn), trained on 2000 pixels. It models each band as an independent Gaussian within each class.
#
# **Your task.** Write the binned reliability curve and the expected calibration error
#
# $$\widehat{\mathrm{ECE}} = \sum_{b=1}^{B}\frac{n_b}{n}\,\big\lvert \bar y_b - \bar p_b\big\rvert ,$$
#
# for bins of equal width on $[0, 1]$ and for bins of equal mass (edges at the empirical quantiles of $p$). Use bins $(\text{lower}, \text{upper}]$, the first closed on the left. Then evaluate two forecasters on the same 2000 test pixels with $B = 5, 10, 15, 30, 100$ and both kinds of bin: the classifier, and the true posterior $p^\ast$, which is perfectly calibrated.

# %%
DELTA, SD_COMMON, SD_BAND, SHADED = 1.2, 0.6, 0.2, 0.30
MEAN_LOG = np.log([60.0, 150.0])                      # sunlit class means of the two log radiances
VAR = SD_COMMON**2 + SD_BAND**2                       # within-class variance of one feature
RHO = SD_COMMON**2 / VAR                              # within-class correlation of the two features
V_SUM = 2 * VAR * (1 + RHO)                           # within-class variance of x_1 + x_2
D_PRIME = 2 * DELTA / np.sqrt(V_SUM)                  # separation of the classes in standard deviations
print(f"rho = {RHO:.2f}, d' = {D_PRIME:.3f}")

def scene(n, shaded=SHADED):
    """Features (n, 2) and labels (n,) of n pixels; y = 1 is shaded."""
    y = (rng.random(n) < shaded).astype(int)
    common = SD_COMMON * rng.standard_normal(n)
    x = MEAN_LOG - DELTA * y[:, None] + common[:, None] + SD_BAND * rng.standard_normal((n, 2))
    return x, y

def true_logit(x, shaded=SHADED):
    """Log-odds of shade under the generating model."""
    u = np.sum(x - MEAN_LOG + DELTA / 2, axis=1)
    return np.log(shaded / (1 - shaded)) - 2 * DELTA * u / V_SUM

def logit_of(model, x):
    log_p = model.predict_log_proba(x)
    return log_p[:, 1] - log_p[:, 0]

x_train, y_train = scene(2000)
nb = GaussianNB().fit(x_train, y_train)
x_test, y_test = scene(2000)
z_test = logit_of(nb, x_test)
p_test = special.expit(z_test)
x_big, y_big = scene(200_000)                          # a large set, used as a stand-in for the population
z_big, p_star_big = logit_of(nb, x_big), special.expit(true_logit(x_big))
p_big = special.expit(z_big)

# %%
def bin_index(p, n_bins, strategy):
    """Bin number of each forecast, for bins (lower, upper]; 'width' or 'mass'."""
    # >>> SOLUTION
    if strategy == "width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.percentile(p, np.linspace(0.0, 1.0, n_bins + 1) * 100)
    return np.searchsorted(edges[1:-1], p, side="left")
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def reliability_curve(p, y, n_bins=15, strategy="width"):
    """Mean forecast, observed frequency and count of every non-empty bin."""
    # >>> SOLUTION
    idx = bin_index(p, n_bins, strategy)
    count = np.bincount(idx, minlength=n_bins)
    keep = count > 0
    mean_p = np.bincount(idx, weights=p, minlength=n_bins)[keep] / count[keep]
    freq = np.bincount(idx, weights=y, minlength=n_bins)[keep] / count[keep]
    return mean_p, freq, count[keep]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ece(p, y, n_bins=15, strategy="width"):
    # >>> SOLUTION
    mean_p, freq, count = reliability_curve(p, y, n_bins, strategy)
    return float(np.sum(count / count.sum() * np.abs(freq - mean_p)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

accuracy = float(np.mean((p_big > 0.5) == y_big))
confidence = float(np.mean(np.maximum(p_big, 1 - p_big)))
dist_big = float(np.mean(np.abs(p_big - p_star_big)))
p_star_test = special.expit(true_logit(x_test))
results["a1"] = dict(accuracy=accuracy, confidence=confidence, bayes_accuracy=float(np.mean((p_star_big > 0.5) == y_big)),
                     distance_to_truth=dist_big, ece={})
print("on 200 000 pixels:")
print(f"accuracy {accuracy:.3f} (best possible {results['a1']['bayes_accuracy']:.3f}), mean confidence {confidence:.3f}")
print(f"mean |p - p*| {dist_big:.4f}")
print(f"\nECE on the 2000 test pixels\n{'':5s} {'classifier':>22s}   {'true posterior':>22s}")
print(f"{'bins':>5s} {'equal width':>11s} {'equal mass':>10s}   {'equal width':>11s} {'equal mass':>10s}")
for B in (5, 10, 15, 30, 100):
    row = dict(width=ece(p_test, y_test, B, "width"), mass=ece(p_test, y_test, B, "mass"),
               truth_width=ece(p_star_test, y_test, B, "width"), truth_mass=ece(p_star_test, y_test, B, "mass"))
    results["a1"]["ece"][str(B)] = row
    print(f"{B:5d} {row['width']:11.4f} {row['mass']:10.4f}   {row['truth_width']:11.4f} {row['truth_mass']:10.4f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, strategy in zip(axes, ("width", "mass")):
    mean_p, freq, count = reliability_curve(p_test, y_test, 15, strategy)
    ax.errorbar(mean_p, freq, yerr=np.sqrt(np.clip(freq * (1 - freq), 1e-4, None) / count), fmt="o-", ms=4, label="2000 test pixels")
    ref = reliability_curve(p_big, p_star_big, 60, "mass")
    ax.plot(ref[0], ref[1], lw=1, label="true curve")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("forecast probability of shade"); ax.set_title(f"15 bins of equal {strategy}")
axes[0].set_ylabel("observed frequency"); axes[0].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The reliability curve lies above the diagonal on the left and below it on the right. Say in one sentence what the classifier does wrong, and explain from the scene why naive Bayes makes exactly this error. Then look at the table: one classifier, one test set, ten values of "the" ECE, and next to them ten values for a forecaster whose calibration error is zero. Which value would you report?

# %% [markdown] solution
# **Answer.** The classifier is overconfident: where it says 0.95 the event happens about 76 % of the time, where it says 0.02 about 8 % of the time. The cause is in the two bands. Most of what distinguishes a pixel from its class mean is common to both bands, so the second band repeats the first. Naive Bayes multiplies the two likelihood ratios as if they were independent evidence, and so counts nearly the same evidence twice: its log-odds are $1 + \rho = 1.9$ times too far from the prior log-odds (notes, section 8). Accuracy is unaffected, because doubling the evidence does not move the decision boundary much.
#
# None of the ten values is "the" ECE. For the classifier they lie between 0.064 and 0.077 and do not fall as the bins are refined. (With equal width, 5, 10 and 15 bins give the same value to every printed digit. Splitting a bin changes the ECE only if the parts have gaps of opposite sign, the equality case of Jensen's inequality in Result 1; on this test set that first happens at 30 bins.) The right-hand columns are the warning: the true posterior, whose calibration error is exactly zero, scores 0.01 with 5 bins and 0.05 to 0.06 with 100, nearly as much as the miscalibrated classifier. An ECE is therefore not a distance from calibration until it is compared with what a calibrated forecaster would have scored with the same forecasts, the same bins and the same number of cases. A2 derives that reference; A8 computes it for this classifier.

# %% [markdown]
# ## A2. The ECE moves with the bins (55 min)
#
# To study the estimator one needs forecasters whose calibration error is known. Two are available in closed form:
#
# - the **calibrated** forecaster reports the true posterior $p^\ast(x)$; its calibration error is 0;
# - the **overconfident** forecaster is naive Bayes with exact parameters: log-odds $b + (1 + \rho)(z^\ast - b)$, where $z^\ast$ is the true log-odds and $b = \log(0.3/0.7)$ the prior log-odds. Its forecast is a monotone function of $p^\ast$, so $\mathbb E[Y \mid P] = p^\ast$ and its calibration error is $\mathbb E\lvert p^\ast - P\rvert$, computed below from $10^6$ pixels.
#
# **Your task.**
# 1. Write the large-sample expectation of the ECE of a calibrated forecaster (notes, Result 1): $\sqrt{2/(\pi n)}\,\sum_b \sqrt{w_b}\,\sigma_b$, with $w_b$ the fraction of cases in bin $b$ and $\sigma_b^2$ the mean of $p(1 - p)$ in it.
# 2. Write the debiased estimate of the **squared** calibration error: in every bin with at least two cases, subtract from $(\bar y_b - \bar p_b)^2$ the estimated variance of the gap, $s_b^2/n_b$, with $s_b^2$ the sample variance of $y - p$ in the bin.
# 3. For $n = 300, 1000, 10\,000$ and $B = 1, 5, 15, 50$, both kinds of bin, average both estimators over 100 scenes for both forecasters.

# %%
B_PRIOR = float(np.log(SHADED / (1 - SHADED)))

def known_forecasts(n):
    """Outcomes, calibrated forecasts and overconfident forecasts for n new pixels."""
    x, y = scene(n)
    z_star = true_logit(x)
    return y, special.expit(z_star), special.expit(B_PRIOR + (1 + RHO) * (z_star - B_PRIOR))

_, p_star_pop, p_over_pop = known_forecasts(1_000_000)
CE1 = float(np.mean(np.abs(p_over_pop - p_star_pop)))                  # true calibration error, L1
CE2 = float(np.sqrt(np.mean((p_over_pop - p_star_pop) ** 2)))          # and L2
print(f"overconfident forecaster: true calibration error {CE1:.4f} (L1), {CE2:.4f} (L2)")

def ece_if_calibrated(p, n_bins=15, strategy="width"):
    """Large-sample expectation of the plug-in ECE if the forecasts p were perfectly calibrated."""
    # >>> SOLUTION
    idx = bin_index(p, n_bins, strategy)
    count = np.bincount(idx, minlength=n_bins)
    keep = count > 0
    sigma_b = np.sqrt(np.bincount(idx, weights=p * (1 - p), minlength=n_bins)[keep] / count[keep])
    return float(np.sqrt(2 / (np.pi * len(p))) * np.sum(np.sqrt(count[keep] / len(p)) * sigma_b))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ece_debiased_sq(p, y, n_bins=15, strategy="width"):
    """Debiased estimate of the squared binned calibration error (can be negative)."""
    # >>> SOLUTION
    idx = bin_index(p, n_bins, strategy)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    e = y - p
    sum_e = np.bincount(idx, weights=e, minlength=n_bins)
    sum_e2 = np.bincount(idx, weights=e * e, minlength=n_bins)
    total = 0.0
    for c, s1, s2 in zip(count, sum_e, sum_e2):
        if c == 0:
            continue
        gap_sq = (s1 / c) ** 2
        var_gap = (s2 - s1**2 / c) / (c - 1) / c if c > 1 else 0.0
        total += c / len(p) * (gap_sq - var_gap)
    return float(total)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

NS, BS, REPS = (300, 1000, 10_000), (1, 5, 15, 50), 100
signed_root = lambda v: float(np.sign(v) * np.sqrt(abs(v)))
acc = {}
for n in NS:
    for rep in range(REPS):
        y, p_cal, p_over = known_forecasts(n)
        for name, p in (("calibrated", p_cal), ("overconfident", p_over)):
            for strategy in ("width", "mass"):
                for B in BS:
                    # >>> SOLUTION
                    plug, deb = ece(p, y, B, strategy), ece_debiased_sq(p, y, B, strategy)
                    form = ece_if_calibrated(p, B, strategy)
                    # === STUB
                    #| plug = ...   # TODO: the plug-in ECE
                    #| deb = ...    # TODO: the debiased squared calibration error
                    #| form = ...   # TODO: the large-sample expectation for a calibrated forecaster
                    # <<< END
                    acc.setdefault((name, strategy, n, B), []).append((plug, deb, form))

results["a2"] = dict(ce1=CE1, ce2=CE2, calibrated={}, overconfident={})
for name in ("calibrated", "overconfident"):
    for strategy in ("width", "mass"):
        print(f"\n{name} forecaster, bins of equal {strategy}: mean ECE | signed root of the mean debiased square"
              + (" | formula" if name == "calibrated" else ""))
        print(f"{'n':>7s} " + " ".join(f"{'B = ' + str(B):>{26 if name == 'calibrated' else 18}s}" for B in BS))
        table = {}
        for n in NS:
            cells = []
            for B in BS:
                plug, deb, form = np.mean(acc[(name, strategy, n, B)], axis=0)
                table.setdefault(str(n), {})[str(B)] = dict(ece=float(plug), debiased=signed_root(deb), debiased_sq=float(deb),
                                                            formula=float(form))
                cells.append(f"{plug:8.4f} | {signed_root(deb):+7.4f}" + (f" | {form:6.4f}" if name == "calibrated" else ""))
            print(f"{n:7d} " + " ".join(cells))
        results["a2"][name][strategy] = table

fig, ax = plt.subplots(figsize=(5.5, 3.4))
for n in NS:
    ax.plot(BS, [results["a2"]["overconfident"]["width"][str(n)][str(B)]["ece"] for B in BS], "o-", label=f"overconfident, n = {n}")
    ax.plot(BS, [results["a2"]["calibrated"]["width"][str(n)][str(B)]["ece"] for B in BS], "s--", label=f"calibrated, n = {n}")
ax.axhline(CE1, color="k", lw=0.8); ax.set_xscale("log"); ax.set_xlabel("number of equal-width bins"); ax.set_ylabel("mean ECE")
ax.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.**
# 1. The calibrated forecaster has calibration error zero and an ECE of about 0.03 with 15 bins and 1000 pixels. Where does it come from, and how does it scale with $B$ and $n$?
# 2. For the overconfident forecaster (true value 0.069) the ECE with one bin is far below the truth, and the ECE with 50 bins and 300 pixels is far above it. Name the two biases and their signs.
# 3. From $B = 15$ on, the debiased column hardly moves with $B$ or $n$ (one cell excepted), but it settles near 0.09, not near 0.07. Why?

# %% [markdown] solution
# **Answer.**
# 1. From the absolute value. In each bin the gap $\bar y_b - \bar p_b$ has mean zero and standard deviation $\sigma_b/\sqrt{n_b}$, and the ECE adds up $\lvert\text{gap}\rvert$, whose expectation is $\sqrt{2/\pi}$ standard deviations. Summed over bins this is $\sqrt{2/(\pi n)}\sum_b\sqrt{w_b}\,\sigma_b$, which for bins of equal mass is $\sqrt{2B/(\pi n)}$ times the mean $\sigma_b$: it grows as $\sqrt B$ and falls as $1/\sqrt n$. The formula column reproduces the simulation to within 6 % in every cell but one (10 % for one bin and 300 pixels), which is the noise of an average over 100 scenes.
# 2. **Binning bias, downwards.** Inside a bin, errors of opposite sign cancel before the absolute value is taken. With one bin the ECE is $\lvert\bar y - \bar p\rvert$, the calibration in the large, here 0.02: the forecaster says too much shade where it is confident of shade and too little where it is confident of sun, and the two nearly cancel. This bias does not shrink with $n$. **Sampling bias, upwards.** The noise of each bin's frequency is folded by the absolute value, as in point 1. It grows with $B$ and shrinks with $n$. The estimator is therefore not monotone in anything useful: more bins trade one bias for the other, and the crossing point depends on $n$.
# 3. The debiased estimator targets the squared error, for which the noise term is exactly the variance of the gap and can be subtracted. Its root is an $L_2$ calibration error, $\sqrt{\mathbb E(p^\ast - P)^2} = 0.095$, which is larger than the $L_1$ error $\mathbb E\lvert p^\ast - P\rvert = 0.069$ by Jensen's inequality: two summaries of the same reliability curve. With 1000 and 10 000 pixels the values, 0.088 to 0.094, lie just below 0.095 because the binning bias remains; only the sampling bias was removed. With 300 pixels the averages are noisier and reach 0.096. For the calibrated forecaster the debiased squares average to zero within their noise, so the signed roots are small and of either sign. The exception is 300 pixels in 50 bins of equal width: many bins then hold a single case, for which no variance can be estimated and nothing is subtracted. The correction needs at least two cases in nearly every bin.

# %% [markdown]
# ## A3. Temperature scaling from scratch (45 min)
#
# Temperature scaling replaces the log-odds $z$ by $z/T$. With $\beta = 1/T$ the mean logarithmic score on a calibration set is
#
# $$\mathrm{NLL}(\beta) = \frac1n\sum_i\Big[\log\big(1 + e^{\beta z_i}\big) - y_i\,\beta z_i\Big],$$
#
# convex in $\beta$ (notes, Result 2). **Your task.** Return the score with its first and second derivative in $\beta$, and minimise it by Newton's method. Then:
#
# 1. fit $T$ on 2000 new pixels and check the likelihood equation $\sum_i z_i\,(y_i - q_i) = 0$, where $q_i$ are the rescaled probabilities;
# 2. on the large set, compare before and after: the mean distance to the true posterior $\lvert p - p^\ast\rvert$, the mean forecast against the base rate, and the accuracy;
# 3. repeat for a scene in which half of the pixels are shaded (a new classifier trained on that scene).

# %%
def nll_beta(beta, z, y):
    """Mean log score of sigmoid(beta z) with its first and second derivative in beta."""
    # >>> SOLUTION
    q = special.expit(beta * z)
    return float(np.mean(np.logaddexp(0, beta * z) - y * beta * z)), float(np.mean(z * (q - y))), float(np.mean(z**2 * q * (1 - q)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_temperature(z, y, tol=1e-12):
    """Maximum-likelihood temperature by Newton's method in beta = 1 / T."""
    # >>> SOLUTION
    beta = 1.0
    for _ in range(100):
        _, grad, curv = nll_beta(beta, z, y)
        step = -grad / curv
        while beta + step <= 0:
            step /= 2
        beta += step
        if abs(step) < tol:
            break
    return 1.0 / beta
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

x_cal, y_cal = scene(2000)
z_cal = logit_of(nb, x_cal)
T_hat = fit_temperature(z_cal, y_cal)
q_cal = special.expit(z_cal / T_hat)
p_big_T = special.expit(z_big / T_hat)
results["a3"] = dict(
    T=float(T_hat), likelihood_equation=float(np.mean(z_cal * (y_cal - q_cal))),
    nll_before=nll_beta(1.0, z_cal, y_cal)[0], nll_after=nll_beta(1 / T_hat, z_cal, y_cal)[0],
    dist_before=float(np.mean(np.abs(p_big - p_star_big))), dist_after=float(np.mean(np.abs(p_big_T - p_star_big))),
    mean_p_before=float(p_big.mean()), mean_p_after=float(p_big_T.mean()), base_rate=float(y_big.mean()),
    ece_before=ece(p_big, y_big, 15), ece_after=ece(p_big_T, y_big, 15),
    accuracy_before=float(np.mean((p_big > 0.5) == y_big)), accuracy_after=float(np.mean((p_big_T > 0.5) == y_big)))
a = results["a3"]
print(f"T = {a['T']:.3f}; likelihood equation residual {a['likelihood_equation']:+.1e}; log score on the calibration set {a['nll_before']:.4f} -> {a['nll_after']:.4f}")
print(f"{'':28s} {'before':>8s} {'after':>8s}")
print(f"{'mean |p - p*|':28s} {a['dist_before']:8.4f} {a['dist_after']:8.4f}")
print(f"{'ECE, 15 bins, 200 000 px':28s} {a['ece_before']:8.4f} {a['ece_after']:8.4f}")
print(f"{'mean forecast (base rate ' + format(a['base_rate'], '.3f') + ')':28s} {a['mean_p_before']:8.4f} {a['mean_p_after']:8.4f}")
print(f"{'accuracy':28s} {a['accuracy_before']:8.4f} {a['accuracy_after']:8.4f}")

# the same for a scene that is half shaded
x_tr_h, y_tr_h = scene(2000, shaded=0.5)
nb_half = GaussianNB().fit(x_tr_h, y_tr_h)
x_cal_h, y_cal_h = scene(2000, shaded=0.5)
x_big_h, y_big_h = scene(200_000, shaded=0.5)
# >>> SOLUTION
T_half = fit_temperature(logit_of(nb_half, x_cal_h), y_cal_h)
# === STUB
#| T_half = ...   # TODO: temperature fitted on (x_cal_h, y_cal_h) for the classifier nb_half
# <<< END
z_big_h, p_star_h = logit_of(nb_half, x_big_h), special.expit(true_logit(x_big_h, shaded=0.5))
results["a3"]["half"] = dict(T=float(T_half), dist_before=float(np.mean(np.abs(special.expit(z_big_h) - p_star_h))),
                             dist_after=float(np.mean(np.abs(special.expit(z_big_h / T_half) - p_star_h))))
h = results["a3"]["half"]
print(f"\nhalf-shaded scene: T = {h['T']:.3f} (1 + rho = {1 + RHO:.1f}); mean |p - p*| {h['dist_before']:.4f} -> {h['dist_after']:.4f}")

# %% [markdown]
# **Stop and explain.** In the half-shaded scene one number repairs the classifier almost completely. In the scene with 30 % shade the same method leaves two thirds of the distance to the truth, and the mean forecast moves *away* from the base rate. The likelihood equation holds in both. What does temperature scaling guarantee, and what is different about the second scene?

# %% [markdown] solution
# **Answer.** Temperature scaling has one parameter and its maximum-likelihood estimate satisfies one equation: $\sum_i z_i(y_i - q_i) = 0$, the residuals are uncorrelated with the log-odds. It guarantees nothing else; in particular not $\sum_i(y_i - q_i) = 0$. It repairs a classifier completely only if the true log-odds are the classifier's log-odds divided by a constant.
#
# Naive Bayes counts the *evidence* $1 + \rho$ times but the *prior* once: $z = b + (1 + \rho)(z^\ast - b)$, hence $z^\ast = z/(1 + \rho) + b\,\rho/(1 + \rho)$. With half of the scene shaded, $b = 0$ and the true log-odds are $z/1.9$: the model family contains the truth and $\hat T$ estimates $1.9$. With 30 % shade, $b = -0.85$ and the true map has an intercept of $-0.40$ that dividing by $T$ cannot produce. Dividing shrinks every probability towards $\tfrac12$, which is the wrong centre when the base rate is 0.3: the mean forecast rises from 0.33 to 0.35 against a base rate of 0.30. The fitted $T$ is the best compromise in the Kullback–Leibler sense, the pseudo-true value of Week 1.9, and more calibration data will not improve on it. A5 adds the missing intercept.

# %% [markdown]
# ## A4. Isotonic recalibration from scratch (45 min)
#
# Isotonic recalibration makes one assumption, that the true probability does not decrease with the classifier's score, and fits the non-decreasing step function $g$ that minimises $\sum_i\big(y_i - g(z_i)\big)^2$. The **pool-adjacent-violators** algorithm computes it: walk through the outcomes in the order of the scores; whenever a block mean is smaller than the block mean before it, merge the two blocks into their weighted mean; repeat until no violation is left.
#
# **Your task.**
# 1. `pav(y, w)`: the fitted values for outcomes already sorted by score.
# 2. `fit_isotonic(x, y)`: merge tied scores, run `pav`, return the distinct scores and the fitted value at each. `apply_isotonic`: linear interpolation between these knots, constant outside them (this is what scikit-learn does).
# 3. Fit on the 2000 calibration pixels of A3. Compute the ECE of the recalibrated forecasts **on the calibration pixels themselves** for several binnings, then on the large set: the distance to the truth, and the fraction of pixels that receive a probability of exactly 0 or 1.

# %%
def pav(y, w=None):
    """Pool-adjacent-violators: the non-decreasing sequence closest to y in weighted least squares."""
    # >>> SOLUTION
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    means, weights, sizes = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        means.append(yi); weights.append(wi); sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            wt = weights[-2] + weights[-1]
            means[-2] = (means[-2] * weights[-2] + means[-1] * weights[-1]) / wt
            weights[-2] = wt
            sizes[-2] += sizes[-1]
            means.pop(); weights.pop(); sizes.pop()
    return np.repeat(means, sizes)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_isotonic(x, y):
    """Distinct scores in increasing order and the isotonic fitted value at each."""
    # >>> SOLUTION
    xs, inverse = np.unique(x, return_inverse=True)
    ws = np.bincount(inverse).astype(float)
    ys = np.bincount(inverse, weights=y) / ws
    return xs, pav(ys, ws)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def apply_isotonic(model, x):
    # >>> SOLUTION
    return np.interp(x, model[0], model[1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

assert pav([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4] and pav([3, 2, 1]).tolist() == [2, 2, 2]
iso = fit_isotonic(z_cal, y_cal)
g_cal = apply_isotonic(iso, z_cal)
g_big = apply_isotonic(iso, z_big)
own_ece = [ece(g_cal, y_cal, B, s) for B in (5, 15, 50) for s in ("width", "mass")]
log_score_big = -(special.xlogy(y_big, g_big) + special.xlog1py(1 - y_big, -g_big))
results["a4"] = dict(
    n_blocks=int(len(np.unique(iso[1]))), ece_on_own_data_max=float(np.max(own_ece)),
    ece_before_cal=ece(special.expit(z_cal), y_cal, 15), dist_after=float(np.mean(np.abs(g_big - p_star_big))),
    ece_after=ece(g_big, y_big, 15), frac_zero_or_one=float(np.mean((g_big == 0) | (g_big == 1))),
    frac_infinite_log_score=float(np.mean(np.isinf(log_score_big))), brier_before=float(np.mean((p_big - y_big) ** 2)),
    brier_after=float(np.mean((g_big - y_big) ** 2)), brier_temperature=float(np.mean((p_big_T - y_big) ** 2)),
    brier_truth=float(np.mean((p_star_big - y_big) ** 2)))
a = results["a4"]
print(f"{a['n_blocks']} blocks from 2000 pixels")
print(f"ECE on the calibration pixels: {a['ece_before_cal']:.4f} before, at most {a['ece_on_own_data_max']:.1e} after, for six binnings")
print(f"on 200 000 new pixels: mean |g - p*| {a['dist_after']:.4f}, ECE {a['ece_after']:.4f}")
print(f"probability exactly 0 or 1 for {100 * a['frac_zero_or_one']:.1f} % of the pixels; infinite log score for {100 * a['frac_infinite_log_score']:.2f} %")
print(f"Brier score: raw {a['brier_before']:.4f}, temperature {a['brier_temperature']:.4f}, isotonic {a['brier_after']:.4f}, true posterior {a['brier_truth']:.4f}")

grid = np.linspace(-9, 7, 400)
plt.figure(figsize=(5.5, 3.4))
plt.plot(grid, special.expit(grid), label="raw")
plt.plot(grid, special.expit(grid / T_hat), label="temperature")
plt.step(iso[0], iso[1], where="post", lw=0.8, label="isotonic")
plt.plot(grid, special.expit(grid / (1 + RHO) + B_PRIOR * RHO / (1 + RHO)), "k:", label="truth for exact naive Bayes")
plt.xlabel("log-odds of the classifier"); plt.ylabel("probability of shade"); plt.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** After isotonic recalibration the ECE on the calibration pixels is zero to rounding, for every binning. Why, and what is that number worth? Why does a share of the new pixels have an infinite logarithmic score, and what would you do about it?

# %% [markdown] solution
# **Answer.** On each block the fitted value is the block's mean outcome: that is what pooling does. A bin of the recalibrated probabilities is a union of whole blocks, because all pixels of a block share one value, so in every bin the mean forecast equals the observed frequency exactly. The ECE on the data the map was fitted to is zero by construction, for any binning, and says nothing: it is the in-sample fit of a model with as many parameters as blocks. Only new pixels can measure what was gained, and there the mean distance to the truth is 0.024, not zero.
#
# The first block is the run of calibration pixels with the lowest scores, all of them sunlit; the fitted value there is exactly 0, and at the other end exactly 1. Every new pixel that falls into those ranges is declared certain, and the ones that turn out the other way score $-\log 0 = \infty$. With these 2000 calibration pixels 5.5 % of the scene is declared certain and 0.02 % of all pixels score infinity, which makes the mean logarithmic score infinite; with smaller calibration sets the certain share is far larger (A5). The statement "no shaded pixel among the $m$ lowest scores" supports a probability of order $1/m$, not 0. Remedies: clip the output to $[\epsilon, 1 - \epsilon]$ with $\epsilon$ of that order, shrink the block means (a Beta prior on each block), or use a parametric map in the tails. The Brier score is bounded and does not show the problem, which is a reason to look at more than one score (Week 1.11).

# %% [markdown]
# ## A5. The library, and three recalibrators against the size of the calibration set (40 min)
#
# scikit-learn has all of this. **Your task.**
#
# 1. Check your reliability curve against `calibration_curve` (`strategy="uniform"` and `"quantile"`), and your isotonic map against `IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")`.
# 2. Temperature scaling is a logistic regression of $y$ on $z$ **without intercept and without penalty** (`LogisticRegression(C=np.inf, fit_intercept=False)`): its coefficient is $1/T$. Check yours. With the intercept it is **Platt scaling**, $q = \mathrm{sigmoid}(a z + c)$: two parameters.
# 3. For calibration sets of 100, 300, 1000 and 10 000 pixels (20 draws each), fit the temperature, Platt scaling and the isotonic map, and evaluate each on the large set by the root mean square distance to the true posterior, $\sqrt{\mathbb E(q - p^\ast)^2}$. Its square is the excess of the Brier score over that of the true posterior (Week 1.11: the divergence of the Brier score).

# %%
# >>> SOLUTION
check_curve = 0.0
for B in (5, 15, 40):
    for mine, theirs in (("width", "uniform"), ("mass", "quantile")):
        mean_p, freq, _ = reliability_curve(p_test, y_test, B, mine)
        sk_freq, sk_mean = calibration_curve(y_test, p_test, n_bins=B, strategy=theirs)
        check_curve = max(check_curve, float(np.max(np.abs(freq - sk_freq))), float(np.max(np.abs(mean_p - sk_mean))))
sk_iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z_cal, y_cal)
check_iso = float(np.max(np.abs(sk_iso.predict(z_big) - g_big)))
sk_T = 1.0 / LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=1000).fit(z_cal[:, None], y_cal).coef_[0, 0]
platt = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(z_cal[:, None], y_cal)
# === STUB
#| check_curve = ...   # TODO: largest absolute difference between your reliability curve and calibration_curve, over several binnings
#| check_iso = ...     # TODO: largest absolute difference on z_big between your isotonic map and scikit-learn's
#| sk_T = ...          # TODO: temperature from a logistic regression without intercept
#| platt = ...         # TODO: LogisticRegression with intercept, fitted on (z_cal, y_cal)
# <<< END
platt_big = platt.predict_proba(z_big[:, None])[:, 1]
platt_pop = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(z_big[:, None], y_big)      # the best sigmoid map for this classifier
results["a5"] = dict(check_curve=check_curve, check_iso=check_iso, sklearn_T=float(sk_T),
                     platt_slope=float(platt.coef_[0, 0]), platt_intercept=float(platt.intercept_[0]),
                     platt_slope_theory=1 / (1 + RHO), platt_intercept_theory=B_PRIOR * RHO / (1 + RHO),
                     platt_slope_big=float(platt_pop.coef_[0, 0]), platt_intercept_big=float(platt_pop.intercept_[0]),
                     platt_dist=float(np.mean(np.abs(platt_big - p_star_big))), platt_mean_p=float(platt_big.mean()), table={})
a = results["a5"]
print(f"reliability curve against calibration_curve: {a['check_curve']:.1e}; isotonic against IsotonicRegression: {a['check_iso']:.1e}")
print(f"temperature: mine {T_hat:.5f}, logistic regression without intercept {a['sklearn_T']:.5f}")
print(f"Platt scaling on the 2000 calibration pixels: slope {a['platt_slope']:.3f}, intercept {a['platt_intercept']:.3f};"
      f" mean |q - p*| {a['platt_dist']:.4f}, mean forecast {a['platt_mean_p']:.4f}")
print(f"       fitted to all 200 000 pixels instead: slope {a['platt_slope_big']:.3f}, intercept {a['platt_intercept_big']:.3f}")
print(f"       naive Bayes with exact parameters:    slope {a['platt_slope_theory']:.3f}, intercept {a['platt_intercept_theory']:.3f}")

def rms_to_truth(q):
    return float(np.sqrt(np.mean((q - p_star_big) ** 2)))

raw_rms = rms_to_truth(p_big)
results["a5"]["raw_rms"] = raw_rms
print(f"\nroot mean square distance to the true posterior; raw classifier {raw_rms:.4f}")
print(f"{'n_cal':>7s} {'temperature':>12s} {'Platt':>8s} {'isotonic':>9s} {'isotonic: share at 0 or 1':>27s}")
for n_cal in (100, 300, 1000, 10_000):
    rows = []
    for rep in range(20):
        xc, yc = scene(n_cal)
        zc = logit_of(nb, xc)
        # >>> SOLUTION
        q_T = special.expit(z_big / fit_temperature(zc, yc))
        q_P = LogisticRegression(C=np.inf, tol=1e-8, max_iter=1000).fit(zc[:, None], yc).predict_proba(z_big[:, None])[:, 1]
        q_I = apply_isotonic(fit_isotonic(zc, yc), z_big)
        # === STUB
        #| q_T = ...   # TODO: temperature-scaled probabilities on z_big
        #| q_P = ...   # TODO: Platt-scaled probabilities on z_big
        #| q_I = ...   # TODO: isotonic probabilities on z_big
        # <<< END
        rows.append((rms_to_truth(q_T), rms_to_truth(q_P), rms_to_truth(q_I), float(np.mean((q_I == 0) | (q_I == 1)))))
    m = np.mean(rows, axis=0)
    results["a5"]["table"][str(n_cal)] = dict(temperature=float(m[0]), platt=float(m[1]), isotonic=float(m[2]), isotonic_certain=float(m[3]))
    print(f"{n_cal:7d} {m[0]:12.4f} {m[1]:8.4f} {m[2]:9.4f} {100 * m[3]:26.1f} %")

# %% [markdown]
# **Stop and explain.** Rank the three recalibrators at 100 and at 10 000 calibration pixels. Each column behaves differently as the calibration set grows: one stalls, one goes to zero quickly, one slowly. Explain each by the number of parameters and by whether the family contains the truth.

# %% [markdown] solution
# **Answer.** The three maps form a ladder: one parameter, two parameters, one parameter per block.
#
# - **Temperature** has almost no variance and stalls at 0.059. Its family, $z/T$, does not contain the true map, which has an intercept. More data estimates the wrong map more precisely: a bias floor (Week 1.9, misspecification).
# - **Platt** contains the truth for this classifier (the true map is linear in $z$ up to the small effect of estimated class variances), so its error is almost all variance and falls roughly as $1/\sqrt{n}$: the best of the three at every size here. The first lines of the output show that variance: on 2000 pixels the intercept came out at $-0.52$, where all 200 000 pixels give $-0.44$. That is a property of this classifier, not of Platt scaling; for a classifier whose true map is not a sigmoid it would stall like the temperature.
# - **Isotonic** assumes only monotonicity. It has no bias floor, but a variance that falls slowly (a rate of $n^{-1/3}$ for a monotone function). With 100 pixels it is hardly closer to the truth than the raw classifier (0.094 against 0.096) and declares 40 % of the scene certain. It draws level with the temperature at 300 pixels and is well ahead at 1000.
#
# The choice is the usual one between bias and variance, with the size of the calibration set as the deciding quantity. Every map here is monotone, so none changes the ranking of the pixels; they differ only in the probabilities attached to it.

# %% [markdown]
# ## A6. A regressor: PIT, spread against skill, recalibration (65 min)
#
# **The task (teaching model).** A retrieval by regression: from the radiances $L_\text{in}$ and $L_\text{out}$ of a pixel, predict its fluorescence $F$ with a standard deviation. The generating model takes the flat-prior view of Week 1.1: given the measured radiances, the true $F$ is the FLD value minus a retrieval error,
#
# $$F = \frac{L_\text{in} - d\,L_\text{out}}{1 - d} - \eta, \qquad \eta \sim \mathcal N\big(0,\ u^2(L_\text{out})\big), \qquad u^2(L) = u_0^2 + kL ,$$
#
# with a floor $u_0 = 0.10$ and a shot-noise term chosen so that $u = 0.30$ at the default scene ($L_\text{out} = 154.29$). The scene mixes sunlit and shaded pixels, so $L_\text{out}$ ranges from about 30 to 250 and $u$ from 0.16 to 0.37. No attenuation (Week 1.6) is built in: the conditional mean is exactly linear.
#
# **The regressor** is trained on 10 000 simulated pixels (simulations are cheap): a linear regression for the mean, and a linear regression of the squared residuals on $L_\text{out}$ for the variance (the photon-transfer fit of Week 1.5). A second forecaster uses one constant standard deviation.
#
# **The field.** The simulation leaves out one effect: a differential gain error between the two cameras of 0.3 % that varies from pixel to pixel. By Week 1.6 it adds $\delta F = \tfrac{A + B}{2}\varepsilon_d$, which is $103.61 \times 0.003 = 0.31$ at the default scene and proportional to the brightness.
#
# **Your task.** Write `spread_skill`, the maximum-likelihood scale factor for the predicted standard deviations, and the PIT recalibration map of Kuleshov, Fenner & Ermon (the empirical distribution function of the PIT values of a calibration set). Evaluate on 5000 simulated and 5000 field pixels; recalibrate on 2000 field pixels.

# %%
D0, BRIGHT0, U_FLOOR = 0.40, 0.40 * 1200 / np.pi, 0.10
K_SHOT = (0.30**2 - U_FLOOR**2) / 154.29
C_FIELD = 0.003 * 103.61 / 154.29                       # field-only error per unit L_out

def pixels(n, field):
    """Radiances (n, 2) as (L_in, L_out) and true fluorescence (n,) of n pixels; field=True adds the gain error."""
    sun = np.where(rng.random(n) < SHADED, 0.30, 1.0)
    bright = BRIGHT0 * sun * np.exp(0.25 * rng.standard_normal(n))
    fld = 1.5 * np.sqrt(sun) * np.exp(0.30 * rng.standard_normal(n))       # FLD value of the measured radiances
    L_out, L_in = bright + fld, D0 * bright + fld
    u2 = U_FLOOR**2 + K_SHOT * L_out + (C_FIELD * L_out) ** 2 * field
    return np.column_stack([L_in, L_out]), fld - np.sqrt(u2) * rng.standard_normal(n)

X_sim, F_sim = pixels(10_000, field=False)
mean_model = LinearRegression().fit(X_sim, F_sim)
resid_sim = F_sim - mean_model.predict(X_sim)
var_model = LinearRegression().fit(X_sim[:, 1:2], resid_sim**2)
SD_CONST = float(resid_sim.std())
print(f"mean model: F = {mean_model.intercept_:+.3f} {mean_model.coef_[0]:+.3f} L_in {mean_model.coef_[1]:+.3f} L_out"
      f"   (FLD: {1 / (1 - D0):+.3f}, {-D0 / (1 - D0):+.3f})")
print(f"variance model: u^2 = {var_model.intercept_:.4f} + {var_model.coef_[0]:.6f} L_out   (truth: {U_FLOOR**2:.4f}, {K_SHOT:.6f})")
print(f"constant standard deviation: {SD_CONST:.3f}")

def predict(X):
    """Predictive mean and standard deviation of the heteroscedastic regressor."""
    return mean_model.predict(X), np.sqrt(np.clip(var_model.predict(X[:, 1:2]), 1e-4, None))

# %%
def spread_skill(sigma, error, n_bins=10, by=None):
    """Root mean predicted variance and root mean squared error in n_bins groups of equal size.

    The cases are ordered by sigma, or by the covariate `by` if it is given.
    """
    # >>> SOLUTION
    groups = np.array_split(np.argsort(sigma if by is None else by, kind="stable"), n_bins)
    return (np.array([np.sqrt(np.mean(sigma[g] ** 2)) for g in groups]),
            np.array([np.sqrt(np.mean(error[g] ** 2)) for g in groups]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_sigma_scale(z):
    """Maximum-likelihood s for forecasts N(mu, (s sigma)^2), from the standardised errors z."""
    # >>> SOLUTION
    return float(np.sqrt(np.mean(z**2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_pit_map(u):
    """Knots (t, R(t)) of the recalibration map: R is the empirical distribution of the PIT values u, with R(0) = 0 and R(1) = 1."""
    # >>> SOLUTION
    u = np.sort(u)
    return np.concatenate([[0.0], u, [1.0]]), np.arange(len(u) + 2) / (len(u) + 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def summarise(name, y, mu, sigma, lo, hi, u, gaussian=True):
    """Checks of one forecaster: PIT, coverage of the nominal 90 % interval with its exact 99 % binomial interval, scores.

    The interval is at 99 % because this lab makes a dozen such checks: at 95 % a calibrated forecaster
    would fail one of them more often than not (Week 1.4).
    """
    k, n = int(np.sum((lo <= y) & (y <= hi))), len(y)
    ci = metrics.clopper_pearson(k, n, alpha=0.01)
    out = dict(pit_var=float(np.var(u)), ks=float(stats.kstest(u, "uniform").statistic), coverage=k / n, ci=[float(ci[0]), float(ci[1])],
               interval_score=metrics.interval_score(lo, hi, y, alpha=0.10), mean_width=float(np.mean(hi - lo)))
    if gaussian:
        out.update(crps=float(np.mean(metrics.crps_gaussian(mu, sigma, y))),
                   log_score=float(np.mean(0.5 * np.log(2 * np.pi * sigma**2) + (y - mu) ** 2 / (2 * sigma**2))))
    print(f"{name:26s} {12 * out['pit_var']:8.3f} {out['ks']:6.3f} {out['coverage']:9.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {out['mean_width']:7.3f}"
          f" {out['interval_score']:9.3f}" + (f" {out['crps']:7.4f} {out['log_score']:8.3f}" if gaussian else ""))
    return out

Z90 = float(stats.norm.ppf(0.95))
HEADER = f"{'forecaster':26s} {'12 var(PIT)':>8s} {'KS':>6s} {'cover 90':>9s} {'99 % interval':>16s} {'width':>7s} {'int.score':>9s} {'CRPS':>7s} {'log':>8s}"
results["a6"] = {}
for field in (False, True):
    X, F = pixels(5000, field)
    mu, sig = predict(X)
    label = "field" if field else "simulation"
    print(f"\n{label}\n{HEADER}")
    block = {}
    for name, s in (("constant", np.full(len(F), SD_CONST)), ("heteroscedastic", sig)):
        block[name] = summarise(name, F, mu, s, mu - Z90 * s, mu + Z90 * s, metrics.pit_gaussian(mu, s, F))
    if field:
        X_field, F_field, mu_field, sig_field = X, F, mu, sig
    else:
        spread, rmse = spread_skill(sig, F - mu)
        _, rmse_const = spread_skill(np.full(len(F), SD_CONST), F - mu, by=X[:, 1])
        block["heteroscedastic"].update(spread=spread.tolist(), rmse=rmse.tolist())
        block["constant"].update(rmse_by_brightness=rmse_const.tolist())
        print("by tenth of the scene, darkest to brightest (the predicted spread increases with L_out, so both orderings agree)")
        print("root mean squared error:       ", np.round(rmse, 3))
        print("spread, heteroscedastic:       ", np.round(spread, 3))
        print(f"spread, constant:               {SD_CONST:.3f} everywhere")
    results["a6"][label] = block

# recalibration on 2000 field pixels
X_c, F_c = pixels(2000, field=True)
mu_c, sig_c = predict(X_c)
# >>> SOLUTION
s_hat = fit_sigma_scale((F_c - mu_c) / sig_c)
pit_map = fit_pit_map(metrics.pit_gaussian(mu_c, sig_c, F_c))
# === STUB
#| s_hat = ...     # TODO: scale factor from the calibration pixels
#| pit_map = ...   # TODO: PIT recalibration map from the calibration pixels
# <<< END
u_field = metrics.pit_gaussian(mu_field, sig_field, F_field)
# >>> SOLUTION
u_recal = np.interp(u_field, pit_map[0], pit_map[1])                                   # R(F(y))
level_lo, level_hi = np.interp([0.05, 0.95], pit_map[1], pit_map[0])                   # R^{-1}(0.05), R^{-1}(0.95)
# === STUB
#| u_recal = ...               # TODO: recalibrated PIT values R(u) of the field test pixels
#| level_lo, level_hi = ...    # TODO: the levels R^{-1}(0.05) and R^{-1}(0.95) to ask of the original forecast
# <<< END
print(f"\nscale factor s = {s_hat:.3f}; to get the 5 % and 95 % quantiles, ask the original forecast for its {100 * level_lo:.2f} % and {100 * level_hi:.2f} % quantiles")
print(f"\nfield, after recalibration\n{HEADER}")
sig_s = s_hat * sig_field
results["a6"]["recalibrated"] = dict(
    s=s_hat, level_lo=float(level_lo), level_hi=float(level_hi),
    scaled=summarise("heteroscedastic, scaled", F_field, mu_field, sig_s, mu_field - Z90 * sig_s, mu_field + Z90 * sig_s,
                     metrics.pit_gaussian(mu_field, sig_s, F_field)),
    pit_map=summarise("heteroscedastic, PIT map", F_field, mu_field, sig_field, mu_field + stats.norm.ppf(level_lo) * sig_field,
                      mu_field + stats.norm.ppf(level_hi) * sig_field, u_recal, gaussian=False))
spread_s, rmse_s = spread_skill(sig_s, F_field - mu_field)
spread_0, rmse_0 = spread_skill(sig_field, F_field - mu_field)
results["a6"]["recalibrated"].update(spread=spread_s.tolist(), rmse=rmse_s.tolist(), ratio_by_tenth=(spread_s / rmse_s).tolist(),
                                     ratio_before=float(np.sqrt(np.mean(sig_field**2) / np.mean((F_field - mu_field) ** 2))),
                                     ratio_after=float(np.sqrt(np.mean(sig_s**2) / np.mean((F_field - mu_field) ** 2))))
print("spread / RMSE by tenth of predicted spread, after scaling:", np.round(spread_s / rmse_s, 2))
print(f"spread / RMSE over all pixels: {results['a6']['recalibrated']['ratio_before']:.3f} before, {results['a6']['recalibrated']['ratio_after']:.3f} after scaling")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].hist(u_field, bins=20, density=True, alpha=0.6, label="field, as trained")
axes[0].hist(metrics.pit_gaussian(mu_field, sig_s, F_field), bins=20, density=True, histtype="step", lw=1.5, label="scaled")
axes[0].axhline(1, color="k", lw=0.6); axes[0].set_xlabel("PIT"); axes[0].legend(fontsize=7)
axes[1].plot(spread_0, rmse_0, "o-", label="field, as trained"); axes[1].plot(spread_s, rmse_s, "s-", label="scaled")
axes[1].plot(results["a6"]["simulation"]["heteroscedastic"]["spread"], results["a6"]["simulation"]["heteroscedastic"]["rmse"], "^-", label="simulation")
axes[1].plot([0.15, 0.65], [0.15, 0.65], "k:", lw=0.8); axes[1].set_xlabel("predicted spread"); axes[1].set_ylabel("RMSE"); axes[1].legend(fontsize=7)
axes[2].plot(pit_map[0], pit_map[1]); axes[2].plot([0, 1], [0, 1], "k:", lw=0.8)
axes[2].set_xlabel("PIT of the original forecast"); axes[2].set_ylabel("recalibrated level R")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.**
# 1. In the simulation the coverage check does not separate the two forecasters: 0.892 and 0.891 for a nominal 0.90. By which numbers is the heteroscedastic one better, and what is that property called?
# 2. In the field, both recalibrations restore the coverage of the 90 % interval. Read the last printed line: what is still wrong, and which plot shows it? Could any function of the PIT value alone repair it?

# %% [markdown] solution
# **Answer.**
# 1. Both are calibrated on average: coverage within its binomial interval of 90 %, PIT variance within 3 % of $1/12$. The constant forecaster is right about the average error and wrong about every pixel: its error doubles from the darkest to the brightest tenth of the scene (0.17 to 0.37) while its spread stays at 0.27. The heteroscedastic forecaster is **sharper where it can be**: its intervals are narrower for dark pixels and wider for bright ones, and it wins on every proper score (interval score 1.12 against 1.20, CRPS 0.154 against 0.156, logarithmic score 0.09 against 0.14). Calibration constrains the average; the scores reward the forecaster that puts the width in the right place (Week 1.11: sharpness subject to calibration). The spread–skill plot is the diagnostic that sees the difference: points on the diagonal for the one, a rising RMSE against a constant spread for the other.
# 2. After scaling, the darkest tenth has a spread 26 % larger than its error and the brightest tenth a spread 12 % smaller. The field error grows in proportion to the brightness, the trained spread only as its square root, so one factor is too large for dark pixels and too small for bright ones. (The overall ratio after scaling is 0.96, not 1, for the same reason: $\hat s$ makes the mean of $z^2$ equal to one, which is not the same as making the mean squared error equal to the mean predicted variance when the two vary together.) The PIT histogram is flat and the coverage is nominal because the two errors compensate in the average; the spread–skill plot shows a line steeper than the diagonal. No function of the PIT value can repair this: the PIT map and the scale factor treat all pixels alike, and the defect is a dependence on a covariate. The repair is a better variance model (here: a term in $L_\text{out}^2$), which is a modelling step and not a recalibration step. Calibration within groups and as a function of covariates is the subject of Week 2.9.

# %% [markdown]
# ## A7. An ensemble and its rank histogram (30 min)
#
# An ensemble forecast is a set of $M$ values per pixel. Its check is the **rank histogram**: the number of members below the outcome, counted over many pixels. If the outcome is exchangeable with the members, all $M + 1$ ranks are equally likely.
#
# Nineteen regressors are trained on bootstrap resamples of the 10 000 simulated pixels. **Your task.** Write `rank_histogram`, and compute it on the field pixels for three ensembles:
#
# 1. the nineteen predicted means;
# 2. each member's mean plus a draw of its own predicted noise;
# 3. the same with the noise scaled by $\hat s$ from A6.

# %%
def rank_histogram(samples, y):
    """Counts of the number of members below the outcome; samples (n, M), y (n,). Returns M + 1 counts."""
    # >>> SOLUTION
    return np.bincount(np.sum(samples < y[:, None], axis=1), minlength=samples.shape[1] + 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

M = 19
member_means = []
for m in range(M):
    idx = rng.integers(0, len(F_sim), len(F_sim))
    member_means.append(LinearRegression().fit(X_sim[idx], F_sim[idx]).predict(X_field))
member_means = np.column_stack(member_means)
noise = rng.standard_normal(member_means.shape)
ensembles = {"means": member_means, "with_noise": member_means + sig_field[:, None] * noise,
             "with_scaled_noise": member_means + s_hat * sig_field[:, None] * noise}
results["a7"] = dict(member_sd=float(np.mean(member_means.std(axis=1, ddof=1))), noise_sd=float(np.mean(sig_field)), expected_outside=2 / (M + 1))
print(f"mean standard deviation across members {results['a7']['member_sd']:.4f}; mean predicted noise {results['a7']['noise_sd']:.3f}")
fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=False)
for ax, (name, ens) in zip(axes, ensembles.items()):
    counts = rank_histogram(ens, F_field)
    outside = float((counts[0] + counts[-1]) / counts.sum())
    results["a7"][name] = dict(counts=counts.tolist(), outside=outside, chi2_p=float(stats.chisquare(counts).pvalue))
    print(f"{name:18s} outcome outside the ensemble: {100 * outside:5.1f} % (exchangeable: {100 * 2 / (M + 1):.0f} %); chi-square p = {results['a7'][name]['chi2_p']:.1e}")
    ax.bar(np.arange(M + 1), counts); ax.axhline(len(F_field) / (M + 1), color="k", lw=0.6); ax.set_title(name, fontsize=9); ax.set_xlabel("rank")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The nineteen means agree to about 0.005 and the truth lies outside their range for 98 % of the pixels. Is that ensemble "wrong"? What does it represent, and what has to be added before a rank histogram is the right check?

# %% [markdown] solution
# **Answer.** The bootstrap members differ only through the training set: their spread is the uncertainty of the fitted regression line, about 0.005 with 10 000 training pixels. That is a correct statement about the *mean function*. It is not a predictive distribution for the fluorescence of a pixel, whose error is dominated by the noise of 0.2 to 0.4. Ranking the outcome among the means compares an outcome that contains noise with members that do not, so the outcome falls outside almost always and the histogram is two spikes. Once each member adds a draw of the noise it predicts, outcome and members are draws of the same kind. In the field the histogram is then still U-shaped, with the outcome outside the ensemble for 21 % of the pixels instead of 10 %, for the reason found in A6: the predicted noise is too small. With the scaled noise it is flat to within the chi-square test.
#
# This is the entropy decomposition of Week 1.11 seen as a diagnostic: disagreement among members measures what the members disagree about, and nothing else. An ensemble of point predictions under-covers by construction when the noise is not negligible. The rank histogram is the PIT histogram of an ensemble forecast, with the same readings: U for too narrow, hump for too wide, slope for bias.

# %% [markdown]
# ## A8. Your functions against the evaluation module (10 min)
#
# `evaluation.py` holds the tested versions, with a few additions (standard errors of the reliability curve, the ECE of a calibrated forecaster by simulation, multi-class temperature scaling, random tie-breaking of ranks). Check yours against it. From next week on, import the module.

# %%
for folder in (Path.cwd(), Path.cwd().parent):
    if (folder / "evaluation.py").exists():
        sys.path.insert(0, str(folder))
        break
import evaluation as ev

checks = {}
r = ev.reliability_curve(p_test, y_test, 15, "mass")
mine = reliability_curve(p_test, y_test, 15, "mass")
checks["reliability_curve"] = bool(np.allclose(mine[0], r["mean_p"]) and np.allclose(mine[1], r["freq"]) and np.array_equal(mine[2], r["count"]))
checks["ece"] = bool(np.isclose(ece(p_test, y_test, 30, "width"), ev.ece(p_test, y_test, 30, "width")))
checks["ece_debiased"] = bool(np.isclose(ece_debiased_sq(p_test, y_test, 15, "mass"), ev.ece_debiased(p_test, y_test, 15, "mass", squared=True)))
checks["ece_if_calibrated"] = bool(np.isclose(ece_if_calibrated(p_test, 15, "mass"), ev.ece_if_calibrated(p_test, 15, "mass")["formula"]))
checks["fit_temperature"] = bool(np.isclose(T_hat, ev.fit_temperature(z_cal, y_cal), rtol=1e-8))
checks["isotonic"] = bool(np.allclose(g_big, ev.apply_isotonic(ev.fit_isotonic(z_cal, y_cal), z_big)))
checks["spread_skill"] = bool(np.allclose(spread_s, ev.spread_skill(sig_s, F_field - mu_field)["spread"])
                              and np.allclose(rmse_s, ev.spread_skill(sig_s, F_field - mu_field)["rmse"]))
checks["fit_sigma_scale"] = bool(np.isclose(s_hat, ev.fit_sigma_scale(mu_c, sig_c, F_c)))
checks["pit_map"] = bool(np.allclose(u_recal, ev.apply_pit_recalibration(ev.fit_pit_recalibration(metrics.pit_gaussian(mu_c, sig_c, F_c)), u_field)))
checks["rank_histogram"] = bool(np.array_equal(rank_histogram(ensembles["with_noise"], F_field), ev.rank_histogram(ensembles["with_noise"], F_field)))
results["a8"] = checks
for name, ok in checks.items():
    print(f"{name:20s} {'agrees' if ok else 'DIFFERS'}")
null = ev.ece_if_calibrated(p_test, 15, "width", n_sim=500, rng=0)
results["a8_null"] = dict(observed=ece(p_test, y_test, 15, "width"), mean=null["mean"], q05=null["quantiles"][0], q95=null["quantiles"][1])
print(f"\nECE of the classifier of A1 on its 2000 test pixels: {results['a8_null']['observed']:.4f}")
print(f"if it were calibrated: mean {null['mean']:.4f}, 5 % to 95 % range {null['quantiles'][0]:.4f} to {null['quantiles'][1]:.4f}")

# %% [markdown]
# **Stop and explain.** The last two lines are the form in which an ECE should be reported. Why is the second line necessary?

# %% [markdown] solution
# **Answer.** Because zero is not the value a calibrated forecaster achieves. With 2000 pixels and 15 bins a perfectly calibrated forecaster with these forecasts scores 0.017 on average, and between 0.012 and 0.023 in nine draws out of ten. The observed 0.064 is far outside that range, so the classifier is miscalibrated; an observed 0.02 would have been no evidence of anything. The reference distribution costs a few lines (draw outcomes from the forecasts, recompute) and turns a number with an unknown offset into a comparison. Formal tests built on this idea are in Week 2.9.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
