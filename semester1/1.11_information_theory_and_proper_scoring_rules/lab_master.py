# %% [markdown]
# # Lab 1.11 — Scoring a predictive distribution
#
# **Practice, 4.5 h.** Part A: entropy and divergence; a scoring-rule module written from scratch; an improper score rewarding a dishonest forecaster; calibration against sharpness; the entropy decomposition of an ensemble and its blind spot. Part B: scoring your own predictive distribution of fluorescence.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.11` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, stats

from uqcourse import data, metrics
from uqcourse.labs import save_results
from uqcourse.simulator import fld

rng = np.random.default_rng(111)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Entropy and divergence
#
# Implement the entropy of a discrete distribution, the Kullback–Leibler divergence between two discrete distributions (in nats), and the closed form for two univariate normal distributions,
#
# $$\mathrm{KL}\big(\mathcal N(m_1, s_1^2)\,\|\,\mathcal N(m_2, s_2^2)\big) = \ln\frac{s_2}{s_1} + \frac{s_1^2 + (m_1 - m_2)^2}{2s_2^2} - \frac12 .$$
#
# Then: the truth is $p = \mathcal N(0, 1)$. Compare the divergence from the truth to an **overconfident** forecast $\mathcal N(0, 0.5^2)$ and to an **underconfident** one $\mathcal N(0, 2^2)$. Which is penalised more, and does the answer change if the arguments are swapped?

# %%
def entropy(p):
    """Entropy in nats of a discrete distribution; zero-probability outcomes contribute nothing."""
    # >>> SOLUTION
    p = np.asarray(p, float)
    nz = p > 0
    return float(-np.sum(p[nz] * np.log(p[nz])))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_discrete(p, q):
    # >>> SOLUTION
    p, q = np.asarray(p, float), np.asarray(q, float)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / q[nz])))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kl_normal(m1, s1, m2, s2):
    # >>> SOLUTION
    return float(np.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

x = np.linspace(-12, 12, 48_001)
numeric = integrate.trapezoid(stats.norm.pdf(x) * (stats.norm.logpdf(x) - stats.norm.logpdf(x, 0.3, 2.0)), x)
results["a1"] = dict(entropy_fair=entropy([0.5, 0.5]), entropy_sure=entropy([1.0, 0.0]), kl_check=kl_discrete([0.5, 0.5], [0.9, 0.1]),
                     kl_normal_closed=kl_normal(0, 1, 0.3, 2.0), kl_normal_numeric=float(numeric),
                     truth_to_over=kl_normal(0, 1, 0, 0.5), truth_to_under=kl_normal(0, 1, 0, 2.0),
                     over_to_truth=kl_normal(0, 0.5, 0, 1), under_to_truth=kl_normal(0, 2.0, 0, 1))
a = results["a1"]
print(f"entropy of a fair coin {a['entropy_fair']:.4f} nats;  KL(fair || 0.9/0.1) = {a['kl_check']:.4f}")
print(f"normal KL: closed form {a['kl_normal_closed']:.5f}, numerical {a['kl_normal_numeric']:.5f}")
print(f"KL(truth || overconfident) = {a['truth_to_over']:.3f}   KL(truth || underconfident) = {a['truth_to_under']:.3f}")
print(f"KL(overconfident || truth) = {a['over_to_truth']:.3f}   KL(underconfident || truth) = {a['under_to_truth']:.3f}")

# %% [markdown]
# ## A2. A scoring-rule module from scratch
#
# All scores here are **negatively oriented**: smaller is better. Implement, for a normal forecast $\mathcal N(\mu, \sigma^2)$ and outcome $y$:
#
# - the logarithmic score, $-\log p(y)$;
# - the CRPS by its closed form, $\sigma\big[z(2\Phi(z) - 1) + 2\phi(z) - 1/\sqrt\pi\big]$ with $z = (y - \mu)/\sigma$;
# - the CRPS by its definition, $\int\big(F(t) - \mathbb 1\{y \le t\}\big)^2dt$, numerically (one forecast at a time);
# - the interval score of the central $1 - \alpha$ interval, $(u - l) + \frac2\alpha(l - y)_+ + \frac2\alpha(y - u)_+$;
# - the PIT value $F(y)$;
#
# and for a probability forecast $p$ of a binary event $o$: the Brier score $(p - o)^2$.

# %%
def log_score(mu, sigma, y):
    # >>> SOLUTION
    return 0.5 * np.log(2 * np.pi * sigma**2) + (y - mu) ** 2 / (2 * sigma**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def crps_normal(mu, sigma, y):
    # >>> SOLUTION
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def crps_by_definition(mu, sigma, y, half_width=12.0, n=40_001):
    # >>> SOLUTION
    t = np.linspace(mu - half_width * sigma - abs(y - mu), mu + half_width * sigma + abs(y - mu), n)
    return float(integrate.trapezoid((stats.norm.cdf(t, mu, sigma) - (y <= t)) ** 2, t))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def interval_score(mu, sigma, y, alpha=0.05):
    # >>> SOLUTION
    k = stats.norm.ppf(1 - alpha / 2)
    lo, hi = mu - k * sigma, mu + k * sigma
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pit(mu, sigma, y):
    # >>> SOLUTION
    return stats.norm.cdf(y, mu, sigma)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def brier(p, o):
    # >>> SOLUTION
    return (np.asarray(p, float) - np.asarray(o, float)) ** 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"] = dict(log=float(log_score(1.0, 2.0, 2.5)), crps=float(crps_normal(1.0, 2.0, 2.5)), crps_def=crps_by_definition(1.0, 2.0, 2.5),
                     crps_package=float(metrics.crps_gaussian(1.0, 2.0, 2.5)), interval_in=float(interval_score(1.0, 2.0, 2.5)),
                     interval_out=float(interval_score(1.0, 2.0, 7.0)), pit=float(pit(1.0, 2.0, 2.5)), brier=float(brier(0.8, 1)))
a = results["a2"]
print(f"forecast N(1, 2^2), outcome 2.5: log score {a['log']:.4f}, CRPS {a['crps']:.4f} (by definition {a['crps_def']:.4f}, package {a['crps_package']:.4f})")
print(f"interval score: outcome inside {a['interval_in']:.3f}, outcome 7.0 outside {a['interval_out']:.3f};  PIT {a['pit']:.4f}")

# %% [markdown]
# ## A3. Honest and dishonest forecasters
#
# The outcome is $Y \sim \mathcal N(0, 1)$. A forecaster who knows this reports $\mathcal N(0, s^2)$ and is free to choose $s$. A score is **proper** if the expected score is best at the honest report, $s = 1$.
#
# Compute the expected score as a function of $s$ for five scores, by averaging over 200 000 outcomes:
# 1. the logarithmic score;
# 2. the CRPS;
# 3. the interval score of the 95 % interval;
# 4. the **linear score**, $-p(y)$: "the density you assigned to what happened";
# 5. the **miss rate** of the 95 % interval: "how often was the truth outside your interval".
#
# Find the $s$ each score rewards most.

# %%
y_sim = rng.standard_normal(200_000)
s_grid = np.round(np.concatenate([np.arange(0.2, 1.0, 0.05), np.arange(1.0, 3.01, 0.1)]), 2)
SCORES = {
    "log": lambda s: log_score(0.0, s, y_sim),
    "crps": lambda s: crps_normal(0.0, s, y_sim),
    "interval": lambda s: interval_score(0.0, s, y_sim),
    "linear": lambda s: -stats.norm.pdf(y_sim, 0.0, s),
    "miss rate": lambda s: (np.abs(y_sim) > 1.959964 * s).astype(float),
}
# >>> SOLUTION
expected = {name: np.array([fn(s).mean() for s in s_grid]) for name, fn in SCORES.items()}
best_s = {name: float(s_grid[np.argmin(v)]) for name, v in expected.items()}
# === STUB
#| expected = ...   # TODO: {name: array of mean scores over s_grid}
#| best_s = ...     # TODO: {name: the s with the smallest mean score}
# <<< END
results["a3"] = dict(best_s=best_s, crps_at_1=float(expected["crps"][s_grid == 1.0][0]), log_at_1=float(expected["log"][s_grid == 1.0][0]))
for name in SCORES:
    print(f"{name:10s} is best at s = {best_s[name]:.2f}")
print(f"honest forecaster: mean log score {results['a3']['log_at_1']:.4f} (entropy of N(0,1): {0.5 * np.log(2 * np.pi * np.e):.4f}),"
      f" mean CRPS {results['a3']['crps_at_1']:.4f} (1/sqrt(pi) = {1 / np.sqrt(np.pi):.4f})")
fig, ax = plt.subplots(1, 5, figsize=(15, 2.8))
for a_, (name, v) in zip(ax, expected.items()):
    a_.plot(s_grid, v); a_.axvline(1.0, color="k", lw=0.6); a_.set_title(name); a_.set_xlabel("reported s")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Two of the five scores are improper. What does each reward? Both sound reasonable when described in words; where have you seen each used?

# %% [markdown] solution
# **Answer.** The linear score rewards overconfidence: the expected density at the outcome is $1/\sqrt{2\pi(1 + s^2)}$, which grows without limit in attractiveness as $s \to 0$, so the best strategy is to put all probability on the most likely point. It is what "likelihood of the data under my forecast" means when the logarithm is forgotten, and accuracy-style metrics have the same flaw. The miss rate rewards underconfidence: an infinitely wide interval never misses. It is used whenever "coverage" is reported alone. Each becomes proper only in combination with its counterpart: the interval score is width plus a penalty for misses, and coverage must be reported together with width. A user who optimises an improper score will be led to a distribution they do not believe.

# %% [markdown]
# ## A4. Calibration is not enough
#
# $Y = X + \varepsilon$ with $X \sim \mathcal N(0, 1)$ observed by the forecasters and $\varepsilon \sim \mathcal N(0, 0.5^2)$. Four forecasters:
#
# | | Forecast | |
# |---|---|---|
# | ideal | $\mathcal N(x, 0.5^2)$ | uses $x$, honest |
# | climatology | $\mathcal N(0, 1.25)$ | ignores $x$, honest about the marginal |
# | overconfident | $\mathcal N(x, 0.3^2)$ | uses $x$, too sharp |
# | biased | $\mathcal N(x + 0.3, 0.5^2)$ | uses $x$, shifted |
#
# For each: the PIT histogram, a Kolmogorov–Smirnov distance of the PIT values from uniform, the coverage of the 95 % interval, the mean width of that interval, the mean CRPS and the mean log score.

# %%
n = 50_000
x_obs = rng.standard_normal(n)
y_obs = x_obs + 0.5 * rng.standard_normal(n)
FORECASTERS = {"ideal": (x_obs, 0.5), "climatology": (np.zeros(n), np.sqrt(1.25)), "overconfident": (x_obs, 0.3), "biased": (x_obs + 0.3, 0.5)}
results["a4"] = {}
fig, ax = plt.subplots(1, 4, figsize=(13, 2.6))
print(f"{'':14s} {'KS':>6s} {'coverage':>9s} {'width':>6s} {'CRPS':>7s} {'log':>7s}")
for a_, (name, (mu, sig)) in zip(ax, FORECASTERS.items()):
    # >>> SOLUTION
    u = pit(mu, sig, y_obs)
    ks = float(stats.kstest(u, "uniform").statistic)
    cov = float(np.mean(np.abs(y_obs - mu) < 1.959964 * sig))
    row = dict(ks=ks, coverage=cov, width=float(2 * 1.959964 * sig), crps=float(np.mean(crps_normal(mu, sig, y_obs))),
               log=float(np.mean(log_score(mu, sig, y_obs))))
    # === STUB
    #| u = ...     # TODO: PIT values
    #| row = ...   # TODO: dict with keys ks, coverage, width, crps, log
    # <<< END
    results["a4"][name] = row
    print(f"{name:14s} {row['ks']:6.3f} {row['coverage']:9.3f} {row['width']:6.2f} {row['crps']:7.4f} {row['log']:7.4f}")
    a_.hist(u, bins=20, density=True); a_.axhline(1, color="k", lw=0.6); a_.set_title(name)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Two forecasters pass every calibration check. What distinguishes them, and which number shows it? State the principle in one sentence.

# %% [markdown] solution
# **Answer.** The ideal forecaster and climatology both have uniform PIT values and 95 % coverage: both are calibrated. Climatology's intervals are more than twice as wide, because it ignores the information in $x$. Calibration says that the stated probabilities are right on average; it does not say they are informative. Sharpness, the concentration of the forecasts, measures that, and a proper score accounts for both at once: the CRPS and the log score rank the ideal forecaster first and put climatology last, behind even the two miscalibrated forecasters who use $x$. The principle (Gneiting, Balabdaoui and Raftery): maximise sharpness subject to calibration.

# %% [markdown]
# ## A5. The entropy decomposition of an ensemble
#
# An ensemble of $M$ classifiers gives probability vectors $\mathbf p_m$. With $\bar{\mathbf p}$ their mean,
#
# $$\underbrace{H(\bar{\mathbf p})}_{\text{total}} = \underbrace{\tfrac1M\textstyle\sum_m H(\mathbf p_m)}_{\text{aleatoric}} + \underbrace{\tfrac1M\textstyle\sum_m \mathrm{KL}(\mathbf p_m\,\|\,\bar{\mathbf p})}_{\text{epistemic: mutual information}} .$$
#
# Implement the decomposition and apply it to four two-member ensembles for a binary label.

# %%
def entropy_decomposition(P):
    """P has shape (M, K): one probability vector per ensemble member. Returns (total, aleatoric, epistemic)."""
    # >>> SOLUTION
    P = np.asarray(P, float)
    total = entropy(P.mean(axis=0))
    aleatoric = float(np.mean([entropy(p) for p in P]))
    return total, aleatoric, total - aleatoric
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

CASES = {
    "members agree, both sure": [[0.99, 0.01], [0.99, 0.01]],
    "members agree, both unsure": [[0.5, 0.5], [0.5, 0.5]],
    "members disagree, each sure": [[0.99, 0.01], [0.01, 0.99]],
    "members disagree mildly": [[0.7, 0.3], [0.4, 0.6]],
}
results["a5"] = {}
print(f"{'':30s} {'total':>7s} {'aleatoric':>10s} {'epistemic':>10s}")
for name, P in CASES.items():
    t, a_, e = entropy_decomposition(P)
    results["a5"][name] = dict(total=t, aleatoric=a_, epistemic=e, kl_form=float(np.mean([kl_discrete(p, np.mean(P, axis=0)) for p in P])))
    print(f"{name:30s} {t:7.4f} {a_:10.4f} {e:10.4f}")

# %% [markdown]
# **Stop and explain.** In the first case the true label is in fact the second class: both members are confidently wrong. What do the three numbers say? What, then, does "epistemic uncertainty" measure in this decomposition?

# %% [markdown] solution
# **Answer.** Total 0.056, aleatoric 0.056, epistemic 0: the ensemble reports almost no uncertainty of either kind, and it is wrong. The epistemic term is the mutual information between the label and the choice of member: it measures **disagreement among the members**, and is zero whenever they agree, whether or not they are right. It is a statement about the ensemble, and becomes a statement about knowledge only if the members' spread represents the plausible models, which a set of similar networks trained on the same data does not guarantee. The "aleatoric" term has the same dependence: it is each member's own opinion of the noise, and a member that is wrong about the mean is usually wrong about that too. The decomposition is an identity; its labels are an interpretation that holds under a well-specified posterior.

# %% [markdown]
# ## Part B — Scoring your own fluorescence
#
# **Own data, about 1 h.** A predictive distribution for $F$ can be scored whenever there is something to score it against.
#
# - **With truth** (the stand-in's flight, or a validation plot with an independent measurement): score the per-pixel predictive distribution against the truth.
# - **Without truth**: split the frames of a static scene in two halves and score the first half's prediction of the second half's mean. This tests the noise model only: errors common to both halves are invisible.
#
# The per-pixel prediction is the mean over frames, with the standard error from the frame-to-frame scatter. With few frames that standard error is itself noisy. Compare a normal predictive with a Student-$t$ predictive with $n - 1$ degrees of freedom.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
manifest = data.load_manifest()
flight = manifest["flights"][0]
frames = data.load_flight_frames(flight["name"])
cal = {lv.camera: lv for lv in data.load_calibration() if lv.level == data.load_calibration()[-1].level}
coef = {c: cal[c].radiance_ref / (cal[c].roi_means().mean() - cal[c].dark_level()) for c in ("in", "out")}
E = flight.get("irradiance", {"E_in": 480.0, "E_out": 1200.0})
F_frames = fld(coef["in"] * (frames["in"] - cal["in"].dark_level()), coef["out"] * (frames["out"] - cal["out"].dark_level()), E["E_in"], E["E_out"])
n_fr = F_frames.shape[0]
own = dict(standin=data.using_standin(), n_frames=int(n_fr))

def score_predictive(mean, se, target, dof):
    """Scores of a normal and of a Student-t predictive N(mean, se^2) / t_dof against target (arrays)."""
    # >>> SOLUTION
    z = (target - mean) / se
    out = dict(coverage_normal=float(np.mean(np.abs(z) < 1.959964)), coverage_t=float(np.mean(np.abs(z) < stats.t.ppf(0.975, dof))),
               log_normal=float(np.mean(log_score(mean, se, target))), log_t=float(np.mean(-stats.t.logpdf(z, dof) + np.log(se))),
               crps_normal=float(np.mean(crps_normal(mean, se, target))),
               ks_normal=float(stats.kstest(stats.norm.cdf(z).ravel(), "uniform").statistic),
               ks_t=float(stats.kstest(stats.t.cdf(z, dof).ravel(), "uniform").statistic))
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
if truth_path.exists():
    mean, se = F_frames.mean(axis=0), F_frames.std(axis=0, ddof=1) / np.sqrt(n_fr)
    own["truth"] = score_predictive(mean, se, np.load(truth_path), n_fr - 1)
    t_ = own["truth"]
    print(f"against the truth ({n_fr} frames): coverage of the 95 % interval normal {t_['coverage_normal']:.3f}, Student-t {t_['coverage_t']:.3f};"
          f" log score normal {t_['log_normal']:.3f}, Student-t {t_['log_t']:.3f}; CRPS {t_['crps_normal']:.3f}")
if n_fr >= 4:
    h = n_fr // 2
    A, B = F_frames[:h], F_frames[h:2 * h]
    # the first half predicts the second half's mean: variance = se_A^2 + se_B^2, and se_B is taken equal to se_A
    mean, se = A.mean(axis=0), A.std(axis=0, ddof=1) / np.sqrt(h) * np.sqrt(2)
    own["split"] = score_predictive(mean, se, B.mean(axis=0), h - 1)
    s_ = own["split"]
    print(f"split halves ({h} + {h} frames): coverage normal {s_['coverage_normal']:.3f}, Student-t {s_['coverage_t']:.3f};"
          f" PIT distance from uniform normal {s_['ks_normal']:.3f}, Student-t {s_['ks_t']:.3f}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Which of your flights has anything that could serve as truth for $F$? A non-fluorescent surface has $F = 0$: that is a truth.
# - The split-half check passes. List three errors of your $F$ that it cannot see.
# - With how many frames per ground point do you work, and is the normal predictive defensible at that number?

# %% [markdown] solution
# **Pointers.** With six frames the normal interval built from the sample standard error covers about 89 %, not 95 %: the standard error is estimated with five degrees of freedom and the right predictive is Student-$t$, which restores the coverage and improves the log score. With three frames per half the effect is stronger still. A non-fluorescent target (road, bare soil, the reference panel itself) is a validation site with known truth $F = 0$ and costs nothing. The split-half check cannot see anything shared by the two halves: the band depth, the calibration coefficients, the fixed pattern of each pixel, the path to the sensor. It validates the smallest term of the budget, and passing it says nothing about the rest.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
