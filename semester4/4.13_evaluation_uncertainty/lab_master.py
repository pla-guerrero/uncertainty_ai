# %% [markdown]
# # Lab 4.13 — Error bars for comparisons
#
# **Practice, 6.5 h.** Part A, from scratch: the standard error of a paired difference when the cases come in clusters (A1), what the intervals cover when clusters are few (A2), the size of an experiment (A3), seeds against data sets (A4), many methods at once (A5). Part B puts error bars on comparison tables of Semesters 3 and 4: an audit (B0), five tables (B1 to B5), and a verdict for each conclusion (B6).
#
# 1. Commit `predictions.md` first.
# 2. Write every block marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.13` marks it.
#
# Everything here is simulated. The tables of Part B are recomputed in a small form, with the generators of the weeks they come from. They say something about those teaching problems and nothing about other data.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import optimize, stats
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from uqcourse import evaluation as ev
from uqcourse import spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

torch.set_num_threads(1)
_limit = threadpool_limits(1)
results = {}
T0 = time.process_time()

# %% [markdown]
# ## A1. One comparison, five standard errors
#
# Two retrievals A and B are scored by their absolute error on the same $n$ plots, which come from $G$ flights. Flight $g$ has $m_g$ plots; $D_{gi} = s^A_{gi} - s^B_{gi}$ is the paired difference of plot $i$. Write:
#
# - `se_unpaired(sA, sB)`: as if the two columns were independent samples of independent plots;
# - `se_naive(D)`: paired, plots independent;
# - `se_cluster(D, g, corrected)`: $\frac1n\big[\sum_g\big(\sum_{i \in g}(D_{gi} - \bar D)\big)^2\big]^{1/2}$ (CR0), times $\sqrt{G/(G - 1)}$ if `corrected` (CR1);
# - `se_bootstrap(D, g, B, rng)`: resample whole flights with replacement and take the standard deviation of the $B$ means. A flight drawn twice counts twice, and the mean is over the plots drawn.
#
# The data are a teaching example: assumed standard deviations for a difficulty of the flight and of the plot that both methods share, a flight-by-method interaction, and noise.

# %%
def se_unpaired(sA, sB):
    # >>> SOLUTION
    return float(np.sqrt(sA.var(ddof=1) / len(sA) + sB.var(ddof=1) / len(sB)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def se_naive(D):
    # >>> SOLUTION
    return float(D.std(ddof=1) / np.sqrt(len(D)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def se_cluster(D, g, corrected=True):
    """g: integer label of the cluster of each case."""
    # >>> SOLUTION
    T = np.bincount(g, weights=D - D.mean())                 # one sum of residuals per cluster
    G = len(np.unique(g))
    return float(np.sqrt((T**2).sum() * (G / (G - 1) if corrected else 1.0)) / len(D))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def se_bootstrap(D, g, B, rng):
    # >>> SOLUTION
    T, m = np.bincount(g, weights=D), np.bincount(g)
    W = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=B)        # how often each cluster was drawn
    return float(((W @ T) / (W @ m)).std(ddof=1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def icc(D, g):
    """Intraclass correlation from the one-way analysis of variance, equal cluster sizes."""
    G = len(np.unique(g)); m = len(D) // G
    means = np.bincount(g, weights=D) / m
    within = ((D - means[g]) ** 2).sum() / (G * (m - 1))
    between = max(means.var(ddof=1) - within / m, 0.0)
    return float(between / (between + within))

rng = np.random.default_rng(413)
G1, M1 = 12, 40
SD1 = dict(flight=0.30, plot=0.20, interaction=0.05, noise=0.10)            # ASSUMED; interaction and noise are drawn for each method
g1 = np.repeat(np.arange(G1), M1)
shared = 1.0 + SD1["flight"] * rng.standard_normal(G1)[g1] + SD1["plot"] * rng.standard_normal(G1 * M1)
own = lambda: SD1["interaction"] * rng.standard_normal(G1)[g1] + SD1["noise"] * rng.standard_normal(G1 * M1)
sA, sB = shared + own(), shared + 0.03 + own()
D1 = sA - sB
import statsmodels.api as sm
lib = float(sm.OLS(D1, np.ones(len(D1))).fit(cov_type="cluster", cov_kwds=dict(groups=g1)).bse[0])
truth = np.sqrt(2 * SD1["interaction"] ** 2 / G1 + 2 * SD1["noise"] ** 2 / (G1 * M1))
results["a1"] = dict(mean=float(D1.mean()), unpaired=se_unpaired(sA, sB), naive=se_naive(D1), cr0=se_cluster(D1, g1, False), cr1=se_cluster(D1, g1),
                     boot=se_bootstrap(D1, g1, 4000, rng), library=lib, truth=float(truth), icc_score=icc(sA, g1), icc_diff=icc(D1, g1),
                     cluster_score=float(np.hypot(se_cluster(sA, g1), se_cluster(sB, g1))))
r = results["a1"]
print(f"mean difference {r['mean']:+.4f}; standard errors: unpaired {r['unpaired']:.4f}, paired {r['naive']:.4f}, CR0 {r['cr0']:.4f}, CR1 {r['cr1']:.4f}, flight bootstrap {r['boot']:.4f}; statsmodels {r['library']:.4f}")
print(f"true value {r['truth']:.4f}; clustered but not paired {r['cluster_score']:.4f}; intraclass correlation of one score {r['icc_score']:.2f}, of the difference {r['icc_diff']:.2f}")

# %% [markdown]
# **Stop and explain.** (i) Pairing makes one standard error smaller and clustering makes it larger. Which variance does each act on? (ii) Why does the bootstrap agree with CR0 rather than with CR1?

# %% [markdown] solution
# **Answer.** (i) Pairing removes what the two methods share: the difficulty of the flight and of the plot, which is most of the variance of a single score. Clustering accounts for what is left in common *within a flight* after the subtraction: the flight-by-method interaction. It is invisible in the scores and small in size, and with 40 plots per flight it dominates the error of the mean. Clustering without pairing keeps the difficulty of the flight and is several times too wide. (ii) Resampling $G$ flights from the observed $G$ treats them as the population, whose variance has divisor $G$, not $G - 1$. For equal sizes the variance of the bootstrap mean is exactly CR0.

# %% [markdown]
# ## A2. What the intervals cover when clusters are few
#
# $D_{gi} = b_g + w_{gi}$ with true mean 0, total variance 1 and intraclass correlation $\rho_I = 0.2$; 40 cases per cluster on average. Nominal 95 % intervals:
#
# | name | standard error | multiplier |
# |---|---|---|
# | `naive z` | cases independent | 1.96 |
# | `CR0 z` | CR0 | 1.96 |
# | `CR1 z` | CR1 | 1.96 |
# | `CR1 t` | CR1 | $t_{0.975,\,G-1}$ |
# | `boot` | percentile interval of the cluster bootstrap | – |
#
# Equal sizes first, then sizes in geometric progression from 1 to 16. Write `intervals`, vectorised over repetitions, and `expected_cr0`, the formula of the notes for the expectation of the CR0 variance at any sizes.

# %%
RHO = 0.2

def sizes(G, equal=True, mean=40):
    w = np.ones(G) if equal else np.geomspace(1, 16, G)
    return np.maximum(np.round(mean * G * w / w.sum()), 1).astype(int)

def half_widths(D, m, weights):
    """D: (reps, n) ordered by cluster, m: cluster sizes, weights: (B, G) bootstrap counts.
    Returns the means, a dict of half-widths, and the bootstrap percentiles (reps, 2)."""
    n, G = D.shape[1], len(m)
    start = np.r_[0, np.cumsum(m)[:-1]]
    T, mean = np.add.reduceat(D, start, axis=1), D.mean(axis=1)
    # >>> SOLUTION
    cr0 = np.sqrt(((T - mean[:, None] * m) ** 2).sum(axis=1)) / n
    cr1 = cr0 * np.sqrt(G / (G - 1))
    out = {"naive z": 1.96 * D.std(axis=1, ddof=1) / np.sqrt(n), "CR0 z": 1.96 * cr0, "CR1 z": 1.96 * cr1, "CR1 t": stats.t.ppf(0.975, G - 1) * cr1}
    boot = (T @ weights.T) / (weights @ m)
    # === STUB
    #| out = {}       # TODO: half-widths for the four names "naive z", "CR0 z", "CR1 z", "CR1 t", each (reps,)
    #| boot = ...     # TODO: bootstrap means, (reps, B), from the cluster sums T and the counts
    # <<< END
    return mean, out, np.quantile(boot, [0.025, 0.975], axis=1).T, cr0

def expected_cr0(m, rho, var=1.0):
    """Expectation of the CR0 variance and the true variance of the mean, for cluster sizes m."""
    n = m.sum()
    # >>> SOLUTION
    v = var * m * (1 + (m - 1) * rho)                        # variance of each cluster sum
    return float((v * (1 - 2 * m / n)).sum() + (m**2).sum() / n**2 * v.sum()) / n**2, float(v.sum() / n**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(4130)
REPS, B = 6000, 999
results["a2"] = {}
for equal in (True, False):
    print(f"\n{'equal' if equal else 'unequal'} sizes\n{'G':>4s}" + "".join(f"{k:>10s}" for k in ("naive z", "CR0 z", "CR1 z", "CR1 t", "boot")) + f"{'E[CR0]/V':>10s}{'formula':>9s}{'1/kappa':>9s}")
    for G in (3, 5, 10, 20, 50):
        m = sizes(G, equal)
        D = np.repeat(np.sqrt(RHO) * rng.standard_normal((REPS, G)), m, axis=1) + np.sqrt(1 - RHO) * rng.standard_normal((REPS, m.sum()))
        W = rng.multinomial(G, np.full(G, 1 / G), size=B)
        mean, h, q, cr0 = half_widths(D, m, W)
        e, v = expected_cr0(m, RHO)
        row = {k: float(np.mean(np.abs(mean) <= x)) for k, x in h.items()}
        row |= dict(boot=float(np.mean((q[:, 0] <= 0) & (q[:, 1] >= 0))), ratio_sim=float(np.mean(cr0**2) / v), ratio=e / v, eff=float(m.sum() ** 2 / (m**2).sum()), n=int(m.sum()))
        results["a2"][f"{'equal' if equal else 'unequal'} {G}"] = row
        print(f"{G:4d}" + "".join(f"{row[k]:10.3f}" for k in ("naive z", "CR0 z", "CR1 z", "CR1 t", "boot")) + f"{row['ratio_sim']:10.3f}{row['ratio']:9.3f}{row['eff']:9.1f}")

# %% [markdown]
# **Stop and explain.** (i) The naive interval is no better with 50 clusters than with 3. Why? (ii) CR1 is unbiased for equal sizes, and with five clusters the interval CR1 z still covers far less than 95 %. What is missing? (iii) What do unequal sizes add?

# %% [markdown] solution
# **Answer.** (i) Its error is a factor, the square root of the design effect $1 + 39 \times 0.2 = 8.8$, and that depends on the size of the clusters, not on their number. More data of the same kind makes the interval narrower and equally wrong. (ii) An unbiased variance estimate from five clusters is itself uncertain, by about $\sqrt{2/4} = 71\,\%$. When it comes out small the interval misses. The $t$ multiplier with $G - 1$ degrees of freedom pays for exactly this, and for equal sizes and normal cluster means it is exact. The percentile bootstrap contains neither correction; for equal sizes it behaves like CR0 z. (iii) The large clusters carry the mean, and a residual that they pull towards zero themselves. The effective number of clusters is $1/\kappa = n^2/\sum m_g^2$, smaller than $G$, and the factor $G/(G - 1)$ corrects too little.

# %% [markdown]
# ## A3. How many flights?
#
# Two retrievals are to be told apart if their mean absolute errors differ by $\Delta = 0.02$. From a pilot (assumed): the paired difference varies between flights with $\sigma_b = 0.02$ and between plots of a flight with $\sigma_w = 0.10$. Two-sided test at 5 %, power 80 %.
#
# Write `flights_z` (the formula of the notes, rounded up) and `flights_t` (the smallest $G$ for which the noncentral $t$ distribution with $G - 1$ degrees of freedom gives the power). Check the power by simulation.

# %%
DELTA, SB, SW = 0.02, 0.02, 0.10

def flights_z(delta, sb, sw, m, alpha=0.05, power=0.80):
    # >>> SOLUTION
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(z**2 * (sb**2 + sw**2 / m) / delta**2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def power_t(G, delta, sb, sw, m, alpha=0.05):
    """Power of the t test on the G flight means."""
    # >>> SOLUTION
    nc, c = delta / np.sqrt((sb**2 + sw**2 / m) / G), stats.t.ppf(1 - alpha / 2, G - 1)
    return float(stats.nct.sf(c, G - 1, nc) + stats.nct.cdf(-c, G - 1, nc))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def flights_t(delta, sb, sw, m, alpha=0.05, power=0.80):
    G = 2
    while power_t(G, delta, sb, sw, m, alpha) < power:
        G += 1
    return G

rng = np.random.default_rng(4133)
results["a3"] = {}
print(f"{'plots per flight':>17s}{'flights, z':>11s}{'flights, t':>11s}{'plots':>8s}{'power at z':>12s}{'power at t':>12s}{'simulated':>11s}{'naive: plots':>14s}")
for m in (5, 10, 40, 200, 10_000):
    Gz, Gt = flights_z(DELTA, SB, SW, m), flights_t(DELTA, SB, SW, m)
    means = DELTA + np.sqrt(SB**2 + SW**2 / m) * rng.standard_normal((20_000, Gt))
    sim = float(np.mean(np.abs(means.mean(1)) > stats.t.ppf(0.975, Gt - 1) * means.std(1, ddof=1) / np.sqrt(Gt)))
    n_naive = int(np.ceil((1.959964 + 0.841621) ** 2 * (SB**2 + SW**2) / DELTA**2))
    results["a3"][str(m)] = dict(z=Gz, t=Gt, power_z=power_t(Gz, DELTA, SB, SW, m), power_t=power_t(Gt, DELTA, SB, SW, m), sim=sim, naive_plots=n_naive)
    q = results["a3"][str(m)]
    print(f"{m:17d}{Gz:11d}{Gt:11d}{Gt * m:8d}{q['power_z']:12.3f}{q['power_t']:12.3f}{sim:11.3f}{n_naive:14d}")
results["a3"]["six flights"] = {str(m): power_t(6, DELTA, SB, SW, m) for m in (40, 200, 10_000)}
results["a3"]["mde six flights, 200 plots"] = float(optimize.brentq(lambda d: power_t(6, d, SB, SW, 200) - 0.8, 0.005, 0.05))
print("power with six flights, by plots per flight:", {k: round(v, 2) for k, v in results["a3"]["six flights"].items()}, f"; difference detectable with 80 % power, six flights of 200 plots: {results['a3']['mde six flights, 200 plots']:.4f}")

# %% [markdown]
# **Stop and explain.** You have six flights and can annotate five times as many plots in each. What does that buy? What would the calculation that counts plots have told you?

# %% [markdown] solution
# **Answer.** Almost nothing: from 40 to 200 plots per flight the power goes from 0.35 to 0.46, and with 10 000 it is 0.51, because $\sigma_b/\sqrt6$ does not depend on the plots. The calculation by plots asks for 205 plots in total, which one flight supplies. One flight has no degrees of freedom for the question.

# %% [markdown]
# ## A4. Seeds are not data sets
#
# Two learning methods are compared on $R$ training sets with $S$ seeds each: $D_{rs} = \Delta + a_r + b_{rs}$, with $\mathbb V[a_r] = v_\text{data}$ and $\mathbb V[b_{rs}] = v_\text{init}$ (Week 3.5, for a difference of scores).
#
# 1. Write `variance_components`: unbiased estimates of the two from an array $(R, S)$.
# 2. Write `seed_interval_coverage`: the exact coverage of the 95 % $t$ interval over $S$ seeds of *one* training set, as a statement about $\Delta$.
# 3. Simulate it, and compare with $R$ training sets of one seed each at the same number of trainings.

# %%
def variance_components(D):
    """D: (R, S). Returns (v_data, v_init); v_data may come out negative."""
    # >>> SOLUTION
    v_init = D.var(axis=1, ddof=1).mean()
    return float(D.mean(axis=1).var(ddof=1) - v_init / D.shape[1]), float(v_init)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def seed_interval_coverage(S, ratio):
    """ratio = v_data / v_init."""
    # >>> SOLUTION
    return float(2 * stats.t.cdf(stats.t.ppf(0.975, S - 1) / np.sqrt(1 + S * ratio), S - 1) - 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def t_interval(x):
    """Mean and half-width of the 95 % t interval over the last axis."""
    k = x.shape[-1]
    return x.mean(-1), stats.t.ppf(0.975, k - 1) * x.std(-1, ddof=1) / np.sqrt(k)

rng = np.random.default_rng(4134)
V_DATA, V_INIT, REPS4 = 1.0, 1.0, 20_000
results["a4"] = {}
print(f"v_data = v_init = 1\n{'trainings':>10s} | {'one set, S seeds: stated se':>28s}{'true':>7s}{'coverage':>10s}{'formula':>9s} | {'R sets, 1 seed: stated':>23s}{'true':>7s}{'coverage':>10s}")
for k in (3, 5, 10, 30):
    one = np.sqrt(V_DATA) * rng.standard_normal((REPS4, 1)) + np.sqrt(V_INIT) * rng.standard_normal((REPS4, k))
    many = np.sqrt(V_DATA + V_INIT) * rng.standard_normal((REPS4, k))
    row = {}
    for name, x in (("seeds", one), ("sets", many)):
        m_, h_ = t_interval(x)
        row[name] = dict(stated=float(np.sqrt((x.var(-1, ddof=1) / k).mean())), true=float(m_.std()), coverage=float(np.mean(np.abs(m_) <= h_)))
    row["formula"] = seed_interval_coverage(k, V_DATA / V_INIT)
    results["a4"][str(k)] = row
    a, c = row["seeds"], row["sets"]
    print(f"{k:10d} | {a['stated']:28.3f}{a['true']:7.3f}{a['coverage']:10.3f}{row['formula']:9.3f} | {c['stated']:23.3f}{c['true']:7.3f}{c['coverage']:10.3f}")

# %% [markdown]
# ## A5. Seven methods, no difference
#
# Seven methods are scored on the same $G = 12$ flights, and *all have the same expected score*. Write `holm` (adjusted p-values) and `rank_sets`: for each method the set of ranks compatible with simultaneous (Bonferroni) $t$ intervals of all pairwise differences. Low scores are good; rank 1 is the best.
#
# Then ask, over repeated studies: how often does a table of 21 uncorrected tests contain a "significant" difference? How much better than its true value does the winner look? How often does the winner stay first in more than half of the bootstrap resamples?

# %%
def holm(p):
    """Holm-adjusted p-values of a family, in the original order."""
    p = np.asarray(p, float)
    # >>> SOLUTION
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p)); out[order] = np.minimum(adj, 1.0)
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pair_tests(S):
    """S: (units, K). Dict (j, k) -> (mean difference, standard error, two-sided p) of the paired t test."""
    G, K = S.shape
    out = {}
    for j in range(K):
        for k in range(j + 1, K):
            d = S[:, j] - S[:, k]
            se = d.std(ddof=1) / np.sqrt(G)
            out[j, k] = (float(d.mean()), float(se), float(2 * stats.t.sf(abs(d.mean()) / se, G - 1)))
    return out

def rank_sets(S, alpha=0.05):
    """List of (lowest, highest) rank of each column of S, simultaneous level 1 - alpha."""
    G, K = S.shape
    better, worse = np.zeros(K, int), np.zeros(K, int)                 # number of methods significantly better, worse, than j
    c = stats.t.ppf(1 - alpha / (K * (K - 1)), G - 1)                  # Bonferroni over K(K - 1)/2 two-sided intervals
    # >>> SOLUTION
    for (j, k), (d, se, _) in pair_tests(S).items():
        if abs(d) > c * se:
            lo, hi = (j, k) if d < 0 else (k, j)                       # lo has the smaller, better score
            better[hi] += 1
            worse[lo] += 1
    return [(1 + int(b), K - int(w)) for b, w in zip(better, worse)]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(4135)
K, G5, REPS5 = 7, 12, 1500
TRUE_SPREAD = np.r_[0, 0, 0, 1.0, 1.0, 3.0, 3.0]                       # second scenario: three tied groups, in units of the noise
unadj = adj = covered = 0
gap, first = [], []
W5 = rng.multinomial(G5, np.full(G5, 1 / G5), size=400)
for _ in range(REPS5):
    Z = rng.standard_normal((G5, 1)) + rng.standard_normal((G5, K))
    p = np.array([t[2] for t in pair_tests(Z).values()])
    unadj += p.min() < 0.05
    adj += holm(p).min() < 0.05
    win = Z.mean(0).argmin()
    gap.append(Z.mean(0)[win])
    first.append(np.mean((W5 @ Z).argmin(1) == win))
    Z2 = Z + TRUE_SPREAD
    true_lo = np.array([1 + np.sum(TRUE_SPREAD < t) for t in TRUE_SPREAD])
    covered += all(a <= r_ <= b for (a, b), r_ in zip(rank_sets(Z2), true_lo))
results["a5"] = dict(any_unadjusted=unadj / REPS5, any_holm=adj / REPS5, winner_bias_in_se=float(-np.mean(gap) / np.sqrt(2 / G5)), winner_first_share=float(np.mean(first)),
                     winner_over_half=float(np.mean(np.array(first) > 0.5)), rank_coverage=covered / REPS5, example=[list(a) for a in rank_sets(Z2)])
r = results["a5"]
print(f"all equal: some p < 0.05 in {100 * r['any_unadjusted']:.0f} % of studies, after Holm in {100 * r['any_holm']:.1f} %")
print(f"the winner looks better than its true score by {r['winner_bias_in_se']:.2f} standard errors of one mean; it stays first in {100 * r['winner_first_share']:.0f} % of resamples on average, in more than half of them in {100 * r['winner_over_half']:.0f} % of studies")
print(f"three true groups: all seven rank sets contain the true rank in {100 * r['rank_coverage']:.1f} % of studies; rank sets of the last study: {r['example']}")

# %% [markdown]
# **Stop and explain.** (i) Why does the interval of A4 over seeds get worse with more seeds? (ii) In A5, a colleague reports "method 4 is best, it wins 55 % of bootstrap resamples". What do you answer?

# %% [markdown] solution
# **Answer.** (i) The interval shrinks around $\Delta + a_1$, the result for that one training set. The offset $a_1$ does not appear in the scatter of the seeds and does not shrink. More seeds answer a narrower question with more confidence. At an equal number of trainings, one seed on each of $R$ training sets has the smaller true error and states it. (ii) That among seven methods that are exactly equal, the winner does this in a sizeable share of studies. A bootstrap share measures how stable the order is within these flights. The statement to ask for is a rank set or an adjusted paired interval against each competitor.

# %% [markdown]
# # Part B — The comparison tables of Semesters 3 and 4
#
# ## B0. Audit: what was replicated?
#
# For each table, name the population that its conclusion is about, and from that the unit of replication. Open the lab of the week and count how many units there are. Fill the last two columns before you read on.
#
# | Week, table | Compared | Units in the lab | Error stated there | Unit that the conclusion needs | Replicated? |
# |---|---|---|---|---|---|
# | 3.1, B3 | NLL against β-NLL network | 1 data set; 3 and 5 seeds | each run listed | | |
# | 3.3, A9 | VI, dropout, SGLD against HMC | 1 data set | none | | |
# | 3.5, B1 | ensemble, SWAG, Laplace at equal cost | 12 training sets, 1 test set per season | paired, over training sets | | |
# | 3.6, A4 | evidential, SNGP, ensemble | 1 training set; up to 10 networks | medians, one range | | |
# | 3.7, A4 and B | single network, ensemble, distance | 1 training set; 10 and 5 seeds | range over seeds | | |
# | 3.12, A3 | four treatments of the emulator error | 3 designs | none | | |
# | 3.13, A2 | acquisition rules | 12 problems | paired, over problems | | |
# | 3.14, C1 | six predictors on three tasks | 100 data sets; 1 network per prior | of the coverage only | | |
# | 3.15, M2 | FLD, repair, hybrid, direct: rms error | 12 campaigns | none for this table; paired for the scores in M4 | | |
# | 4.1, B3 | linear, boosting, EBM | 1 field | none | | |
# | 4.3, A4 | seven attribution methods | 120 tiles; 1 network each, 3 seeds for the CNN | tiles, Holm within a metric; seeds apart | | |
# | 4.4, A4 | four concept bottlenecks | 1 training set; 3 seeds | over seeds | | |
# | 4.5, A5 | attribution scores | 1 set of tiles; 100 subsets; up to 20 networks | paired, over subsets | | |
#
# The next sections recompute four of them (4.1, 4.4, 3.5, 3.15) and re-analyse the published differences of two (3.5 and 3.13).

# %% [markdown] solution
# **Answer.** The needed unit, and whether it was replicated. 3.1, 3.3, 3.6: the training set; no. 3.7 A4 and B: the training set; no (the seeds show one component). 3.5: the training set; yes, and the test season has one sample. 3.12: the design; yes, three. 3.13: the problem; yes. 3.14: the data set; yes, for the rows without a network, while the row of each network rests on one training of it. 3.15: the campaign; yes, but the rms table does not show it. 4.1: the field; no. 4.3: tile and network; tiles yes, networks hardly. 4.4: the training set; no. 4.5: the tile set; no.
#
# None of these weeks claims more than its own task, and most say so. The audit asks a narrower question: does the table show the variation that its own conclusion is exposed to?

# %% [markdown]
# ## B1. Week 4.1: linear regression against boosting, on fields
#
# Week 4.1 cross-validates on one synthetic field of 4096 cells and reports root-mean-square errors without an error bar: random folds 0.251 (linear) and 0.209 (boosting), blocked folds 0.277 and 0.287. On that one field boosting is ahead only where the test cells are neighbours of training cells.
#
# The generator below is that of Week 2.10 in a compact form; seed 210 is the field of Week 4.1. Compute, for the difference of squared errors (boosting minus linear):
#
# 1. from field 210 alone: the standard error with cells as units, and with the 16 blocks of $16 \times 16$ cells as clusters;
# 2. from twelve fields: the paired $t$ interval with the field as the unit.

# %%
N_SIDE, STRIP, Q_DIFF, DEL, THETA_MAX = 64, 16, 0.15, 0.035, 1.0
SCENE, CAM = Scene(), Camera()
D_REF = SCENE.depth
D_DIR = D_REF - Q_DIFF * DEL
T_IN, T_OUT = 3.0e-3, 1.2e-3
_wl = spectra.grid(); _E = spectra.irradiance(_wl, 30.0)
_nodes = np.linspace(0.0, THETA_MAX, 9)
_d = np.array([spectra.band_depth(_wl, _E, spectra.shifted_centre(spectra.IN_CENTRE, t), spectra.shifted_centre(spectra.OUT_CENTRE, t)) for t in _nodes])

def smooth_field(g, ell):
    pad = int(4 * ell)
    f = gaussian_filter(g.standard_normal((N_SIDE + 2 * pad,) * 2), ell)[pad:-pad, pad:-pad]
    return (f - f.mean()) / f.std()

def make_field(seed):
    """Predictors (F0, L_out, sunlit, theta, n_frames), true fluorescence, block number of each cell. Generator of Week 2.10."""
    g = np.random.default_rng(seed)
    ii, jj = np.mgrid[0:N_SIDE, 0:N_SIDE]
    g_r, g_s, g_y = smooth_field(g, 5.0), smooth_field(g, 4.0), smooth_field(g, 8.0)
    r, s, y_ = 0.40 * (1 + 0.10 * g_r), np.clip(0.70 + 0.20 * g_s, 0.10, 1.0), np.exp(0.25 * g_y + 0.08 * g_r)
    patch = np.hypot(ii - 40, jj - 24) < 6.5
    r, s, y_ = np.where(patch, 0.65 * r, r), np.where(patch, np.clip(s + 0.3, 0, 1), s), np.where(patch, 0.35 * y_, y_)
    theta = THETA_MAX * (2 * ((jj % STRIP) + 0.5) / STRIP - 1)
    light = s * (1 - Q_DIFF) + Q_DIFF
    F = SCENE.F * y_ * light
    d_eff = np.interp(np.abs(theta), _nodes, _d / _d[0]) * (s * (1 - Q_DIFF) * D_DIR + Q_DIFF * (D_DIR + DEL)) / light
    c = r * SCENE.E_out / np.pi * light
    n_frames = 1 + g.binomial(3, 0.5, size=F.shape)
    def measure(L, t_exp):
        dn = CAM.expose(np.repeat(L.ravel()[:, None], 4, axis=1), t_exp, g)
        used = np.arange(4)[None, :] < n_frames.ravel()[:, None]
        return ((dn * used).sum(axis=1) / n_frames.ravel() - CAM.dark) / (CAM.response * t_exp)
    L_in, L_out = measure(c * d_eff + F, T_IN), measure(c + F, T_OUT)
    sun = np.clip(s + 0.05 * g.standard_normal(s.shape), 0, 1)
    X = np.column_stack([fld(L_in, L_out, D_REF * SCENE.E_out, SCENE.E_out), L_out, sun.ravel(), theta.ravel(), n_frames.ravel()])
    return X, F.ravel(), (ii // 16 * 4 + jj // 16).ravel()

def gbm():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, early_stopping=False, random_state=0)

def squared_errors(X, y, fold, make):
    p = np.empty(len(y))
    for k in range(4):
        p[fold == k] = make().fit(X[fold != k], y[fold != k]).predict(X[fold == k])
    return (p - y) ** 2

FIELDS = range(210, 222)
e2 = {}
for sd in FIELDS:
    X, y, block = make_field(sd)
    for split, fold in (("random", np.random.default_rng(sd).permutation(len(y)) % 4), ("blocked", (block // 4 + 2 * (block % 4)) % 4)):
        for name, mk in (("linear", LinearRegression), ("boosting", gbm)):
            e2.setdefault((split, name), []).append(squared_errors(X, y, fold, mk))
e2 = {k: np.array(v) for k, v in e2.items()}                                  # (fields, cells)
results["b1"] = {}
for split in ("random", "blocked"):
    a, b_ = e2[split, "boosting"], e2[split, "linear"]
    # >>> SOLUTION
    d0 = a[0] - b_[0]                                                         # field 210, one value per cell
    cells, blocks = se_naive(d0), se_cluster(d0, block)
    d_fields = (a - b_).mean(axis=1)                                          # one value per field
    # === STUB
    #| d0 = ...                   # TODO: paired difference of the squared errors of field 210, one value per cell
    #| cells, blocks = ...        # TODO: its standard error with cells, and with blocks, as units
    #| d_fields = ...             # TODO: mean paired difference of each field, (12,)
    # <<< END
    m_, h_ = t_interval(d_fields)
    row = dict(rmse210=[float(np.sqrt(b_[0].mean())), float(np.sqrt(a[0].mean()))], rmse=[float(np.sqrt(b_.mean(1)).mean()), float(np.sqrt(a.mean(1)).mean())],
               d210=float(d0.mean()), se_cells=cells, se_blocks=blocks, mean=float(m_), half=float(h_), sd_fields=float(d_fields.std(ddof=1)), wins=int((d_fields < 0).sum()),
               p=float(2 * stats.t.sf(abs(m_) / (h_ / stats.t.ppf(0.975, 11)), 11)), icc=icc(d0, block), d_fields=d_fields.tolist())
    results["b1"][split] = row
    print(f"{split:8s} field 210: rmse linear {row['rmse210'][0]:.3f}, boosting {row['rmse210'][1]:.3f}; difference of squared errors {1000 * row['d210']:+.1f} ± {1000 * cells:.1f} (cells) ± {1000 * blocks:.1f} (blocks)   [all x 1000]")
    print(f"{'':8s} 12 fields: rmse {row['rmse'][0]:.3f}, {row['rmse'][1]:.3f}; difference {1000 * m_:+.1f} ± {1000 * h_:.1f} (95 % t interval), p = {row['p']:.2g}; boosting ahead in {row['wins']} of 12 fields; sd between fields {1000 * row['sd_fields']:.1f}")

# %% [markdown]
# **Stop and explain.** (i) Blocks are clusters within one field. What does their standard error include, and what does it leave out? (ii) Rewrite the conclusion of Week 4.1 so that the twelve fields support it.

# %% [markdown] solution
# **Answer.** (i) It includes the dependence of neighbouring cells, which multiplies the standard error by five to six here. It leaves out what a whole field has in common: its own patterns of reflectance, light and yield, and the models fitted to them. It is an approximation in two more ways: neighbouring blocks are correlated too, and all folds share training cells. The analysis by cells would have called the blocked comparison settled (6.0 ± 1.6); the blocks already show that one field does not decide it. (ii) "On random folds boosting has the smaller error, in twelve fields of twelve. On blocked folds no difference is resolved: $-2.5 \pm 5.1$ in $10^{-3}$ squared units, boosting ahead in seven of twelve fields." The sign in field 210 was the other one. What survives is the useful half: the advantage seen on random folds is not to be expected away from the training cells.

# %% [markdown]
# ## B2. Week 4.4: concept bottlenecks, on training sets
#
# Week 4.4 compares concept bottleneck models with three seeds on *one* training set of 1500 pixels: $R^2$ of the label 0.634 (staged training), 0.683 (joint, $\lambda = 1$), 0.659 (joint, $\lambda = 0.1$) in the world with a hidden cause, and 0.764, 0.755, 0.746 in the control world, with seed standard deviations of 0.001 to 0.007.
#
# Here: eight training sets with three seeds each. All 24 networks are trained side by side. Report for each pair the two variance components, the standard error over training sets, and the one that three seeds on the first training set would have given. "Staged" is the model called `sequential` there.

# %%
BETA_C = np.array([1., -1., .6, -.6, .5])

def canopy(n, rng):
    """Six bands, five concepts, standardised brown fraction (teaching model of Week 4.4)."""
    lai, chl, wat = rng.uniform(.5, 5, n), rng.uniform(15, 70, n), rng.uniform(.3, 1.5, n)
    brown_frac, q, tree = rng.uniform(0, .5, n), rng.uniform(0, .7, n), rng.integers(0, 2, n)
    one = np.ones(n)
    leaf = np.stack([.04 * one, .05 + .20 * np.exp(-chl / 30), .03 + .20 * np.exp(-chl / 12), .08 + .40 * np.exp(-chl / 35), .50 * one, .08 + .35 * np.exp(-wat / .8)], 1)
    brown, soil = np.array([.08, .14, .20, .26, .36, .34]), np.array([.08, .11, .15, .18, .24, .32])
    leaf = (1 - brown_frac[:, None]) * leaf + brown_frac[:, None] * brown
    leaf = leaf * np.where(tree[:, None] == 1, np.array([.9, .8, .9, .85, .75, .65]), 1)
    cover = (1 - np.exp(-.6 * lai))[:, None]
    R = cover * leaf + (1 - cover) * soil
    nd = lambda a, b: (R[:, a] - R[:, b]) / (R[:, a] + R[:, b])
    c = np.stack([nd(4, 2), nd(4, 3), nd(4, 5), (q > .35) * 1., tree * 1.], 1)
    X = R * (1 - q[:, None] * np.array([.55, .65, .75, .78, .80, .85])) * (1 + .03 * rng.standard_normal(R.shape)) + .003 * rng.standard_normal(R.shape)
    return np.log(np.maximum(X, 1e-3)), c, (brown_frac - .25) / (.5 / 12**.5)

_X, _c, _ = canopy(20000, np.random.default_rng(1))
X_MU, X_SD, C_MU, C_SD = _X.mean(0), _X.std(0), _c.mean(0), _c.std(0)

def world(n, gamma, rng):
    X, c, h = canopy(n, rng)
    C = (c - C_MU) / C_SD
    return (X - X_MU) / X_SD, C, C @ BETA_C + gamma * h + .3 * rng.standard_normal(n)

def cbm_init(B, gen):
    """B concept networks 6-32-32-5 with a linear head; uniform weights as in torch's default."""
    P = []
    for a, b in ((6, 32), (32, 32), (32, 5), (5, 1)):
        P += [((torch.rand(B, *s, generator=gen) * 2 - 1) / a**.5).requires_grad_() for s in ((a, b), (1, b))]
    return P

concepts = lambda P, x: torch.tanh(torch.tanh(x @ P[0] + P[1]) @ P[2] + P[3]) @ P[4] + P[5]

def cbm_fit(P, X, C, Y, lam=None, steps=800):
    """lam=None: concept loss only. Otherwise label loss + lam * concept loss."""
    opt = torch.optim.Adam(P[:6] if lam is None else P, 1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        H = concepts(P, X)
        loss = ((H - C) ** 2).sum(-1).mean(1)
        if lam is not None:
            loss = (((H @ P[6] + P[7])[..., 0] - Y) ** 2).mean(1) + lam * loss
        opt.zero_grad(); loss.sum().backward(); opt.step(); sched.step()
    return [p.detach() for p in P]

R_SETS, S_SEEDS, N_TR = 8, 3, 1500
f32 = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
r2_cbm, staged, err_cbm = {}, None, {}
for wname, gamma in (("hidden cause", 1.0), ("control", 0.0)):
    g = np.random.default_rng(4132)
    tr, te = [world(N_TR, gamma, g) for _ in range(R_SETS)], world(4000, gamma, g)        # the same pixels in both worlds
    Xs, Cs, Ys = (f32([t[k] for t in tr]).repeat_interleave(S_SEEDS, 0) for k in range(3))
    pred = {}
    if staged is None:
        staged = cbm_fit(cbm_init(R_SETS * S_SEEDS, torch.Generator().manual_seed(1)), Xs, Cs, Ys)
    Htr, Hte = concepts(staged, Xs).numpy().astype(float), concepts(staged, f32(te[0])).numpy().astype(float)
    pred["staged"] = np.array([LinearRegression().fit(h, y).predict(t) for h, y, t in zip(Htr, Ys.numpy(), Hte)])
    for lam in (1.0, 0.1):
        P = cbm_fit(cbm_init(R_SETS * S_SEEDS, torch.Generator().manual_seed(1)), Xs, Cs, Ys, lam)
        pred[f"joint {lam:g}"] = (concepts(P, f32(te[0])) @ P[6] + P[7])[..., 0].numpy().astype(float)
    pred["true concepts"] = np.repeat([LinearRegression().fit(t[1], t[2]).predict(te[1]) for t in tr], S_SEEDS, 0)
    for name, p in pred.items():
        e = (p - te[2]) ** 2 / te[2].var()
        err_cbm[wname, name] = e.reshape(R_SETS, S_SEEDS, -1)
        r2_cbm[wname, name] = 1 - err_cbm[wname, name].mean(-1)               # (sets, seeds)

results["b2"] = dict(r2={f"{w}|{n}": float(v.mean()) for (w, n), v in r2_cbm.items()}, pairs={})
print("mean R2 of the label:", {k: round(v, 3) for k, v in results["b2"]["r2"].items()})
print(f"{'difference of R2':44s}{'mean':>8s}{'se, 8 sets':>12s}{'p':>10s}{'se, 3 seeds of set 1':>22s}{'sd data':>9s}{'sd init':>9s}{'se, test pixels':>17s}{'both':>8s}")
for w in ("hidden cause", "control"):
    for a, b in (("joint 1", "staged"), ("joint 0.1", "joint 1"), ("joint 1", "true concepts")):
        D = r2_cbm[w, a] - r2_cbm[w, b]
        # >>> SOLUTION
        v_data, v_init = variance_components(D)
        d_sets = D.mean(axis=1)
        se_sets, se_seeds = d_sets.std(ddof=1) / np.sqrt(R_SETS), D[0].std(ddof=1) / np.sqrt(S_SEEDS)
        # === STUB
        #| v_data, v_init = ...       # TODO
        #| se_sets, se_seeds = ...    # TODO: from the 8 means over seeds; from the 3 seeds of training set 0
        #| d_sets = ...               # TODO: (8,)
        # <<< END
        se_test = se_naive((err_cbm[w, b] - err_cbm[w, a]).mean((0, 1)))      # the 4000 test pixels, networks held fixed
        pv = float(2 * stats.t.sf(abs(d_sets.mean()) / se_sets, R_SETS - 1))
        both = float(np.hypot(se_sets, se_test))                              # new training set and new test pixels
        results["b2"]["pairs"][f"{w}|{a} - {b}"] = dict(mean=float(d_sets.mean()), se_sets=float(se_sets), se_seeds=float(se_seeds), p=pv, v_data=v_data, v_init=v_init, se_test=se_test, se_both=both, same_sign=int(np.sum(np.sign(d_sets) == np.sign(d_sets.mean()))))
        print(f"{w + ': ' + a + ' - ' + b:44s}{d_sets.mean():+8.4f}{se_sets:12.4f}{pv:10.1e}{se_seeds:22.4f}{np.sqrt(max(v_data, 0)):9.4f}{np.sqrt(v_init):9.4f}{se_test:17.4f}{both:8.4f}")
adj = holm([q["p"] for q in results["b2"]["pairs"].values()])
for q, a_ in zip(results["b2"]["pairs"].values(), adj):
    q["p_holm"] = float(a_)
print("largest Holm-adjusted p-value of the six:", f"{adj.max():.1e}")

# %% [markdown]
# **Stop and explain.** Which source of variation is the largest in the first row, and would eight more training sets reduce it?

# %% [markdown] solution
# **Answer.** The 4000 test pixels: 0.0038, against 0.0018 from eight training sets. All networks are scored on the same pixels, so the error of that sample is common to all of them, and it does not appear in the scatter between training sets either. More training sets leave it untouched; more test pixels reduce it. Combined in quadrature the difference is $0.050 \pm 0.004$, and the ordering of Week 4.4 stands in both worlds. Three seeds of the first training set gave a standard error of 0.0008, less than half of the one over training sets. In other rows three seeds happened to give a larger value than eight sets: a standard deviation from three numbers is uncertain by half of itself. The conclusions of Week 4.4 survive because its differences are large, not because its error bars measured the right thing.

# %% [markdown]
# ## B3. Week 3.5: an ensemble against one network at equal cost
#
# Week 3.5 reports paired differences of the logarithmic score over twelve training sets with one seed (one ensemble) each. Two of its conclusions: at a tight budget five networks of 12 epochs are worse than one of 60 in distribution; at a budget of 300 five members bring no resolvable gain in distribution ($-0.006 \pm 0.024$).
#
# 1. Recompute both with twelve training sets and two independent ensembles per set, and split the variance.
# 2. "No resolvable gain" is a statement about the experiment. Compute the **minimum detectable difference** of the experiment, $(t_{0.975} + t_{0.80})\,\mathrm{SE}$ with 11 degrees of freedom, and compare it with the gains of 0.04 that the week calls real for other methods.
# 3. All 24 differences that the week prints (eight pairs, three seasons) form one family. Apply Holm.

# %%
SIGMA, N_35, R_35, S_35, WIDTH, LR = 0.10, 150, 12, 2, 50, 0.05
ABSORB, SOIL = np.array([0.015, 0.080, 0.020, 0.008, 0.002, 0.0]), np.array([0.10, 0.14, 0.16, 0.17, 0.18, 0.20])
IN_BOX = np.array([[25, 0.5, 0.6, 25.0], [60, 4.5, 1.4, 50.0]])
OUT_BOX = np.array([[8, 0.5, 0.6, 55.0], [20, 4.5, 1.4, 65.0]])

def draw_pixels(n, g, shift):
    u = g.random((n, 4))
    box = (1 - shift) * IN_BOX + shift * OUT_BOX
    return box[0] + (box[1] - box[0]) * u

def bands(z):
    C, L, s, th = z.T
    mu = np.cos(np.radians(th))
    q = np.sqrt(1 - 0.93 * np.exp(-ABSORB * C[:, None]))
    r_inf, t = (1 - q) / (1 + q), np.exp(-0.5 * q * L[:, None] * (1 + 1 / mu[:, None]))
    return np.column_stack([r_inf * (1 - t) + SOIL * s[:, None] * t, mu])

def target(z):
    C, L, s, th = z.T
    mu = np.cos(np.radians(th))
    return 4.5 * mu * (1 - np.exp(-0.5 * L / mu)) * C / (C + 15) - 1.8

f64 = lambda a: torch.tensor(np.array(a), dtype=torch.float64)
g = np.random.default_rng(4136)
ref = bands(draw_pixels(20_000, g, 0.0)); X_M, X_S = ref.mean(0), ref.std(0)
zs = [draw_pixels(N_35, g, 0.0) for _ in range(R_35)]
X35, Y35 = f64([(bands(z) - X_M) / X_S for z in zs]), f64([target(z) + SIGMA * g.standard_normal(N_35) for z in zs])
SEASONS = {"in": 0.0, "mild": 0.5, "strong": 1.0}
test35 = {}
for name, sh in SEASONS.items():
    z = draw_pixels(1000, g, sh)
    test35[name] = (f64((bands(z) - X_M) / X_S), target(z) + SIGMA * g.standard_normal(1000))

def net35(P, x):
    return (torch.tanh(torch.tanh(x @ P[0] + P[1]) @ P[2] + P[3]) @ P[4] + P[5])[..., 0]

def train35(P, X, Y, epochs, gen, batch=25):
    """SGD with momentum 0.9 and cosine decay on a stack of networks (Week 3.5)."""
    P = [p.clone().requires_grad_() for p in P]
    V, n, k, steps, rows = [torch.zeros_like(p) for p in P], N_35, 0, epochs * (N_35 // batch), torch.arange(len(X))[:, None]
    for _ in range(epochs):
        order = torch.argsort(torch.rand(len(X), n, generator=gen), 1)
        for j in range(n // batch):
            i = order[:, j * batch:(j + 1) * batch]
            loss = 0.5 * ((net35(P, X[rows, i]) - Y[rows, i]) ** 2).mean(1).sum() + 0.5 * SIGMA**2 / n * sum((p**2).sum() for p in P)
            step = LR * 0.5 * (1 + np.cos(np.pi * k / steps)); k += 1
            with torch.no_grad():
                for p, v, gr in zip(P, V, torch.autograd.grad(loss, P)):
                    v.mul_(0.9).add_(gr); p.sub_(step * v)
    return [p.detach() for p in P]

gen = torch.Generator().manual_seed(4136)
B35 = R_35 * S_35 * 5
P0 = []
for i, o in ((7, WIDTH), (WIDTH, WIDTH), (WIDTH, 1)):
    P0 += [torch.randn(B35, i, o, generator=gen, dtype=torch.float64) / i**0.5, torch.zeros(B35, 1, o, dtype=torch.float64)]
rep = lambda A, k: A.repeat_interleave(k, 0)
first35 = torch.arange(R_35 * S_35) * 5
nets = {e: train35(P0, rep(X35, S_35 * 5), rep(Y35, S_35 * 5), e, gen) for e in (12, 60)}
nets[300] = train35([p[first35] for p in P0], rep(X35, S_35), rep(Y35, S_35), 300, gen)

results["b3"] = dict(recomputed={})
T_MDE = stats.t.ppf(0.975, 11) + stats.t.ppf(0.80, 11)
print(f"{'season':8s}{'comparison':28s}{'mean':>8s}{'se, sets':>10s}{'p':>9s}{'sd data':>9s}{'sd init':>9s}{'se, test':>10s}{'detectable':>12s}")
for name, (x, y) in test35.items():
    score = lambda mean, var: ev.log_score_gaussian(mean, np.sqrt(SIGMA**2 + var), y)                  # (sets, ensembles, pixels)
    members = {e: net35(nets[e], x).numpy().reshape(R_35, S_35, 5, -1) for e in (12, 60)}
    ens = {e: score(m.mean(2), m.var(2, ddof=1)) for e, m in members.items()}
    single = {60: score(members[60][:, :, 0], 0.0), 300: score(net35(nets[300], x).numpy().reshape(R_35, S_35, -1), 0.0)}
    for lab, d in (("5 x 12 epochs - 1 x 60", ens[12] - single[60]), ("5 x 60 epochs - 1 x 300", ens[60] - single[300])):
        D = d.mean(-1)
        v_data, v_init = variance_components(D)
        se = D.mean(1).std(ddof=1) / np.sqrt(R_35)
        se_test = se_naive(d.mean((0, 1)))
        # >>> SOLUTION
        detectable = float(T_MDE * se)
        # === STUB
        #| detectable = ...    # TODO: the minimum detectable difference
        # <<< END
        q = dict(mean=float(D.mean()), se=float(se), p=float(2 * stats.t.sf(abs(D.mean()) / se, 11)), v_data=v_data, v_init=v_init, se_test=se_test, se_both=float(np.hypot(se, se_test)), mde=detectable)
        results["b3"]["recomputed"][f"{name}|{lab}"] = q
        print(f"{name:8s}{lab:28s}{q['mean']:+8.3f}{se:10.3f}{q['p']:9.1g}{np.sqrt(max(v_data, 0)):9.3f}{np.sqrt(v_init):9.3f}{se_test:10.3f}{detectable:12.3f}")

# %%
# Week 3.5, lab B1: mean paired difference and standard error over 12 training sets, in distribution / mild / strong shift (typed in from its results)
PUBLISHED_35 = {"ens - one, 60": [(0.1366, 0.0213), (-0.2597, 0.1256), (-5.0208, 1.8436)], "ens - one, 300": [(-0.0060, 0.0244), (-0.4935, 0.1724), (-6.2164, 2.1903)],
                "SWAG - one, 300": [(-0.0459, 0.0108), (-0.4215, 0.1030), (-3.9166, 1.3745)], "last - one, 300": [(-0.0386, 0.0093), (-0.4596, 0.1422), (-7.6349, 2.2082)],
                "ens - SWAG, 300": [(0.0399, 0.0164), (-0.0720, 0.0799), (-2.2998, 1.0158)], "ens - last, 300": [(0.0326, 0.0171), (-0.0339, 0.0424), (1.4185, 0.3324)],
                "ens 1500 - 300": [(-0.0463, 0.0138), (0.0387, 0.0547), (-0.9674, 0.2791)], "5 x last - ens": [(-0.0080, 0.0029), (-0.0610, 0.0473), (-0.6973, 0.2474)]}

def family(published, labels, df):
    """Rows (name, mean, se, p, Holm-adjusted p), sorted by p."""
    rows = [(f"{k} [{lab}]", m, s, float(2 * stats.t.sf(abs(m) / s, df))) for k, v in published.items() for lab, (m, s) in zip(labels, v)]
    # >>> SOLUTION
    adj = holm([r_[3] for r_ in rows])
    # === STUB
    #| adj = ...      # TODO
    # <<< END
    return sorted([(*r_, float(a)) for r_, a in zip(rows, adj)], key=lambda r_: r_[3])

fam = family(PUBLISHED_35, ("in", "mild", "strong"), 11)
results["b3"]["family"] = {r_[0]: dict(mean=r_[1], se=r_[2], p=r_[3], p_holm=r_[4]) for r_ in fam}
results["b3"].update(n_unadjusted=int(sum(r_[3] < 0.05 for r_ in fam)), n_holm=int(sum(r_[4] < 0.05 for r_ in fam)), mde_published=float(T_MDE * 0.0244))
print(f"the 24 differences of Week 3.5: p < 0.05 in {results['b3']['n_unadjusted']}, after Holm in {results['b3']['n_holm']}; detectable difference of 'ens - one, 300' in distribution: {results['b3']['mde_published']:.3f} nats")
for r_ in fam[:12]:
    print(f"   {r_[0]:28s}{r_[1]:+8.3f} ± {r_[2]:.3f}   p = {r_[3]:.4f}   Holm {r_[4]:.3f}")

# %% [markdown]
# **Stop and explain.** (i) What may be said about five members of 60 epochs against one of 300, in distribution? (ii) After Holm, five of the seventeen differences with $p < 0.05$ remain. Are the other twelve wrong?

# %% [markdown] solution
# **Answer.** (i) That a difference of more than about 0.05 nats (0.075 with the single ensembles of Week 3.5) would probably have been seen, and was not. The gains that the week reports for SWAG and last-layer Laplace are 0.04, below that limit. So the experiment cannot say that the ensemble brings *less* than they do on the strength of "no gain found"; the direct comparison is the paired one, `ens - SWAG`, $0.040 \pm 0.016$, which does not survive Holm. (ii) No. Holm controls the probability of any false claim in the family, and pays in power. They are not established by this table. A difference that was named before the experiment as the question needs no correction, and the next experiment can name one. Under the strong shift there is a second caution: the scores are skewed, a few training sets dominate the mean, and twelve values are not many for a $t$ interval.

# %% [markdown]
# ## B4. Project 3: four retrievals, on campaigns
#
# The table of milestone M2 lists root-mean-square errors pooled over twelve campaigns, without an error bar: on panels of new flights FLD 0.104, repair 0.061, hybrid network 0.068, direct network 0.114; on field patches 0.119, 0.076, 0.084 and 0.112. A reader would conclude that the direct network is worse than the FLD on panels and better on vegetation.
#
# Below is the simulation of the project, cut down to what this table needs: same seeds, same networks. Compute
#
# 1. for **one** campaign, hybrid against repair on panels: the standard error of the difference of squared errors with patches as units and with flights as clusters;
# 2. over the twelve campaigns: paired $t$ tests of the rms errors for the six pairs on each target, one Holm family of twelve, and the rank set of each retrieval.

# %%
GAIN, GAIN_E, READ, N_MEAN = (298.8, 288.8), 0.5, 4.0, 6 * 64
U_FLAT, U_MAP, SUN_30, U_SCALE, U_SESSION, U_HEIGHT, KAPPA_F, U_HAZE = 7.87e-4, 8.7e-5, 8.65e-4, 0.02, 0.0015 * 2**0.5, 5.0, 4e-4, 3e-4
SZA = np.arange(15.0, 72.1, 0.5)
DEPTH = np.array([spectra.band_depth(_wl, spectra.irradiance(_wl, a)) for a in SZA])
depth = lambda sza: np.interp(sza, SZA, DEPTH)
RATE = SUN_30 / abs(float((np.log(depth(31)) - np.log(depth(29))) / 2))
IN, OUT, DD, TH, QQ, TT = range(6)
noise_var = lambda L, gn: (GAIN_E * gn * np.clip(L, 0, None) + READ**2) / gn**2 / N_MEAN

def campaign_errors(n_camp, seed):
    g = np.random.default_rng(seed)
    return dict(scale=U_SCALE * g.standard_normal((n_camp, 1, 1)), session=U_SESSION * g.standard_normal((n_camp, 1, 1)))

def flights(err, K, m, seed, kind):
    """K flights of m patches per campaign: inputs (C, K, m, 6) and the label or truth (C, K, m). Simulation of Project 3, training season."""
    g, C = np.random.default_rng(seed), len(err["scale"])
    f, p = (C, K, 1), (C, K, m)
    th, q = g.uniform(20.0, 45.0, f), g.uniform(-RATE, RATE, f)
    w, dh = U_HAZE * g.standard_normal(f), U_HEIGHT * g.standard_normal(f)
    t = 3.0 * (np.arange(m) % 3 + g.uniform(size=p)) / 3
    d0, d = depth(th), depth(th + q * t) * (1 + w * t)
    E_out = 1200 * np.cos(np.radians(th)) / np.cos(np.radians(30))
    u_r, u_F = g.uniform(size=p), g.uniform(size=p)
    g_in, g_out = 1 / (1 + err["scale"] + err["session"] / 2), 1 / (1 + err["scale"] - err["session"] / 2)
    if kind == "panel":
        R, y = (0.2 + 0.3 * u_r) * E_out / np.pi, 3.0 * u_F
        L_in, L_out = d * R * g_in + y, R * g_out + y
    else:
        R, y = (0.3 + 0.2 * u_r) * E_out / np.pi, 0.5 + 2.0 * u_F
        Fs = y * (1 - KAPPA_F * dh / (1 - d))
        L_in, L_out = (d * R + Fs) * g_in, (R + Fs) * g_out
    L_in, L_out = (L + np.sqrt(noise_var(L, gn) + (U_FLAT * L) ** 2 / 64) * g.standard_normal(p) for L, gn in ((L_in, GAIN[0]), (L_out, GAIN[1])))
    d_hat = d0 * g_in / g_out * (1 + U_MAP * g.standard_normal(p))
    return np.stack([L_in, L_out, d_hat, np.broadcast_to(th, p), np.broadcast_to(q, p), t], axis=-1), y

def fld_x(x, d=None):
    d = x[..., DD] if d is None else d
    return (x[..., IN] - d * x[..., OUT]) / (1 - d)

basis = lambda x: np.stack([x[..., QQ] * x[..., TT], x[..., QQ] * x[..., TT] * (x[..., TH] - 32.5)], axis=-1)

def fit_repair(x, y):
    """Two coefficients of a depth correction per campaign, by weighted least squares."""
    F, d = fld_x(x), x[..., DD]
    Gn = d * (x[..., OUT] - F) / (1 - d)
    v = (noise_var(x[..., IN], GAIN[0]) + d**2 * noise_var(x[..., OUT], GAIN[1]) + U_FLAT**2 / 64 * (x[..., IN] ** 2 + (d * x[..., OUT]) ** 2)) / (1 - d) ** 2 + (Gn * U_MAP) ** 2 + (Gn * U_HAZE * x[..., TT]) ** 2
    A = Gn[..., None] * basis(x)
    return np.linalg.solve(np.einsum("ckmi,ckm,ckmj->cij", A, 1 / v, A), np.einsum("ckmi,ckm,ckm->ci", A, 1 / v, F - y)[..., None])[..., 0]

def mlp(par, x):
    for k in range(0, len(par), 2):
        x = x @ par[k] + par[k + 1]
        if k < len(par) - 2:
            x = torch.tanh(x)
    return x[..., 0]

geometry = lambda x: torch.stack([(x[..., 3 + i] - c) / w for i, (c, w) in enumerate(zip((32.5, 0.0, 1.5), (7.2, 0.092, 0.87)))], dim=-1)

def hybrid(nets, x):
    a, L_in, L_out = geometry(x), x[..., IN], x[..., OUT]
    d = x[..., DD] * (1 + 2e-3 * mlp(nets[0], a))
    mu = (L_in - d * L_out) / (1 - d)
    b = torch.cat([a, ((L_out - 130.0) / 40.0)[..., None]], dim=-1)
    return mu, torch.log(d * (L_out - mu) / (1 - d) / 100) - 3 + mlp(nets[1], b).clamp(-4, 4)

def direct(nets, x):
    z = torch.cat([(x[..., :3] - torch.tensor([52.0, 130.0, 0.39], dtype=x.dtype)) / torch.tensor([15.0, 40.0, 0.017], dtype=x.dtype), geometry(x)], dim=-1)
    return 1.5 + mlp(nets[0], z), -2 + mlp(nets[1], z).clamp(-6, 6)

def train_retrieval(model, sizes_, x, y, seed, members=5, steps=800):
    flat = lambda a: f32(a).flatten(1, 2).repeat_interleave(members, 0)
    X, Y, gen = flat(x), flat(y), torch.Generator().manual_seed(seed)
    nets = []
    for sz in sizes_:
        par = []
        for k, (i, o) in enumerate(zip(sz[:-1], sz[1:])):
            par += [(torch.randn(len(X), i, o, generator=gen) / i**0.5 * (0.1 if k == len(sz) - 2 else 1.0)).requires_grad_(), torch.zeros(len(X), 1, o).requires_grad_()]
        nets.append(par)
    par = nets[0] + nets[1]
    opt = torch.optim.Adam(par, 1e-2); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        mu, ls = model(nets, X)
        loss = (torch.exp(ls.detach()) * (ls + 0.5 * (Y - mu) ** 2 * torch.exp(-2 * ls))).mean(dim=1).sum() + 1e-3 * sum((w**2).sum() for w in par[::2])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return [[w.detach().double() for w in n] for n in nets]

def retrieve(model, nets, x, members=5):
    with torch.no_grad():
        mu = model(nets, f64(x).flatten(1, 2).repeat_interleave(members, 0))[0]
    return mu.reshape(len(x), members, -1).mean(1).numpy().reshape(x.shape[:-1])

ERR = campaign_errors(12, 315)
pool, y_pool = flights(ERR, 48, 24, 2, "panel")
x_tr, y_tr = pool[:, :24, :12], y_pool[:, :24, :12]
NET_H = train_retrieval(hybrid, ((3, 24, 24, 1), (4, 16, 1)), x_tr, y_tr, 1)
NET_D = train_retrieval(direct, ((6, 24, 24, 1), (6, 16, 1)), x_tr, y_tr, 2)
COEF = fit_repair(x_tr, y_tr)
METHODS4 = ("FLD", "repair", "hybrid", "direct")
results["b4"] = dict(rmse={}, pairs={}, ranks={})
se2 = {}
for target_, seed in (("panel", 3), ("field", 1)):
    x, y = flights(ERR, 100, 12, seed, target_)
    est = (fld_x(x), fld_x(x, x[..., DD] * (1 + np.einsum("ckmi,ci->ckm", basis(x), COEF))), retrieve(hybrid, NET_H, x), retrieve(direct, NET_D, x))
    se2[target_] = {n: (F - y) ** 2 for n, F in zip(METHODS4, est)}                                   # (campaigns, flights, patches)
    results["b4"]["rmse"][target_] = {n: float(np.sqrt(v.mean())) for n, v in se2[target_].items()}
    print(f"{target_}: rms error pooled", {k: round(v, 3) for k, v in results["b4"]["rmse"][target_].items()})

# one campaign: hybrid minus repair on panels
d_one = (se2["panel"]["hybrid"] - se2["panel"]["repair"])                                             # (12, 100, 12)
g_f = np.repeat(np.arange(100), 12)
one_c = [dict(mean=float(d.mean()), patches=se_naive(d.ravel()), flights=se_cluster(d.ravel(), g_f), icc=icc(d.ravel(), g_f)) for d in d_one]
ratio = np.array([c["flights"] / c["patches"] for c in one_c])
results["b4"]["one"] = dict(first=one_c[0], ratio_median=float(np.median(ratio)), icc_median=float(np.median([c["icc"] for c in one_c])), sd_campaigns=float(np.std([c["mean"] for c in one_c], ddof=1)), se_flights_median=float(np.median([c["flights"] for c in one_c])))
o = results["b4"]["one"]
print(f"\nhybrid - repair, panels, campaign 1, squared error x 1000: {1000 * one_c[0]['mean']:+.2f} ± {1000 * one_c[0]['patches']:.2f} (patches) ± {1000 * one_c[0]['flights']:.2f} (flights); over campaigns: median ratio of the two {o['ratio_median']:.2f}, median intraclass correlation {o['icc_median']:.2f}")
print(f"standard deviation of the difference between campaigns {1000 * o['sd_campaigns']:.2f}, median standard error from the 100 flights of a campaign {1000 * o['se_flights_median']:.2f}")

rows = []
for target_ in se2:
    S4 = np.column_stack([np.sqrt(se2[target_][n].mean((1, 2))) for n in METHODS4])                   # (campaigns, methods)
    # >>> SOLUTION
    rows += [(target_, METHODS4[j], METHODS4[k], *t) for (j, k), t in pair_tests(S4).items()]
    results["b4"]["ranks"][target_] = {n: list(r_) for n, r_ in zip(METHODS4, rank_sets(S4))}
    # === STUB
    #| rows += []                                  # TODO: one tuple (target, method, method, mean, se, p) for each pair
    #| results["b4"]["ranks"][target_] = {}        # TODO: {method: [lowest, highest rank]}
    # <<< END
adj = holm([r_[5] for r_ in rows])
print(f"\n{'':32s}{'rms difference':>15s}{'se, campaigns':>15s}{'p':>10s}{'Holm':>10s}")
for r_, a_ in zip(rows, adj):
    results["b4"]["pairs"][f"{r_[0]}|{r_[1]} - {r_[2]}"] = dict(mean=r_[3], se=r_[4], p=r_[5], p_holm=float(a_))
    print(f"{r_[0] + ': ' + r_[1] + ' - ' + r_[2]:32s}{r_[3]:+15.4f}{r_[4]:15.4f}{r_[5]:10.2g}{a_:10.2g}")
print("rank sets:", results["b4"]["ranks"])

# %% [markdown]
# **Stop and explain.** (i) On the field, Holm separates repair from hybrid and the rank sets do not. Why? (ii) One campaign of 100 flights gives a standard error with flights as clusters. Is it the right one for "the repair beats the hybrid network"?

# %% [markdown] solution
# **Answer.** (i) The rank sets use simultaneous intervals with Bonferroni's constant, six pairs at once; $0.014 \times 6 = 0.09$. Holm is a step-down test: the largest p-values of the family meet milder thresholds, and this one ends at 0.043. A conclusion that depends on the choice between two valid procedures is a weak one. On panels both agree. (ii) No, for the method. It holds the trained network and the calibration of that campaign fixed, and is right for "in this campaign, on new flights". Between campaigns the difference varies with a standard deviation of 0.61, twice the 0.30 that the flights of one campaign state (in $10^{-3}$ squared units): another 24 training flights give another network.

# %% [markdown]
# ## B5. Week 3.13: acquisition rules, as one family
#
# Week 3.13 gives paired differences from random selection over twelve problems, at 30, 50 and 72 runs. Its units are right. What is missing is the number of comparisons: four rules at three sizes. The numbers below are typed in from that lab. Which of the twelve survive Holm?

# %%
PUBLISHED_313 = {"total": [(-0.006508, 0.001966), (-0.002957, 0.001668), (-0.001692, 0.000969)], "epistemic": [(-0.005882, 0.001986), (-0.002362, 0.001479), (-0.002901, 0.000970)],
                 "bald": [(0.018480, 0.002553), (0.005824, 0.002920), (0.000534, 0.001169)], "ivr": [(-0.008244, 0.002146), (-0.007734, 0.001161), (-0.006026, 0.000864)]}
fam = family(PUBLISHED_313, ("30", "50", "72"), 11)
results["b5"] = dict(family={r_[0]: dict(mean=r_[1], se=r_[2], p=r_[3], p_holm=r_[4]) for r_ in fam}, n_unadjusted=int(sum(r_[3] < 0.05 for r_ in fam)), n_holm=int(sum(r_[4] < 0.05 for r_ in fam)),
                     sign_12_of_12=float(2 * 0.5**12), sign_8_of_12=float(stats.binomtest(8, 12).pvalue))
for r_ in fam:
    print(f"   {r_[0]:16s}{1000 * r_[1]:+8.2f} ± {1000 * r_[2]:.2f}  (x 1000)   p = {r_[3]:.2g}   Holm {r_[4]:.2g}")
print(f"p < 0.05: {results['b5']['n_unadjusted']} of 12, after Holm {results['b5']['n_holm']};  sign test for 12 wins of 12: p = {results['b5']['sign_12_of_12']:.5f}, for 8 of 12: {results['b5']['sign_8_of_12']:.2f}")

# %% [markdown]
# ## B6. Verdicts
#
# Write one line for each conclusion: *survives*, *does not survive* or *not resolved*, with the unit and the number that decides. "Not resolved" means that the interval contains zero and also differences that would matter.
#
# 1. 4.1: boosting beats linear regression on random folds. 2. 4.1: it does not on blocked folds. 3. 4.4: joint training predicts the label better than staged training when a cause is hidden, and worse in the control world. 4. 4.4: no model exceeds the ceiling set by the true concepts. 5. 3.5: many short trainings are worse than one long one in distribution. 6. 3.5: five times the cost improves the ensemble in distribution. 7. 3.15: the two-coefficient repair beats the hybrid network. 8. 3.15: the direct network is better than the FLD on vegetation, and worse on panels. 9. 3.13: integrated variance reduction beats random selection at every size. 10. 3.13: the predictive-variance rule beats random at 30 runs.

# %%
q1, q2, q3, q4, q5 = results["b1"], results["b2"]["pairs"], results["b3"], results["b4"]["pairs"], results["b5"]["family"]
decide = lambda p, sign_ok=True: "survives" if p < 0.05 and sign_ok else "not resolved" if p >= 0.05 else "reversed"
# >>> SOLUTION
verdicts = {"1": decide(holm([q1["random"]["p"], q1["blocked"]["p"]])[0], q1["random"]["mean"] < 0),
            "2": decide(holm([q1["random"]["p"], q1["blocked"]["p"]])[1], q1["blocked"]["mean"] > 0),
            "3": decide(max(q2["hidden cause|joint 1 - staged"]["p_holm"], q2["control|joint 1 - staged"]["p_holm"]), q2["hidden cause|joint 1 - staged"]["mean"] > 0 > q2["control|joint 1 - staged"]["mean"]),
            "4": decide(q2["hidden cause|joint 1 - true concepts"]["p_holm"], q2["hidden cause|joint 1 - true concepts"]["mean"] < 0),
            "5": decide(q3["family"]["ens - one, 60 [in]"]["p_holm"], q3["recomputed"]["in|5 x 12 epochs - 1 x 60"]["mean"] > 0),
            "6": decide(q3["family"]["ens 1500 - 300 [in]"]["p_holm"]),
            "7": decide(max(q4["panel|repair - hybrid"]["p_holm"], q4["field|repair - hybrid"]["p_holm"]), q4["field|repair - hybrid"]["mean"] < 0),
            "8": decide(max(q4["panel|FLD - direct"]["p_holm"], q4["field|FLD - direct"]["p_holm"])),
            "9": decide(max(q5[f"ivr [{n}]"]["p_holm"] for n in (30, 50, 72))), "10": decide(q5["total [30]"]["p_holm"])}
# === STUB
#| verdicts = {}      # TODO: {"1": "survives" | "not resolved" | "reversed", ...}; use the Holm-adjusted p-values of the family each comparison belongs to
# <<< END
results["b6"] = verdicts
for k, v in verdicts.items():
    print(f"{k:>3s}  {v}")

# %% [markdown] solution
# **Answer.** With the family of each comparison as corrected above.
#
# | | Conclusion | Unit | Decides | Verdict |
# |---|---|---|---|---|
# | 1 | boosting ahead on random folds (4.1) | 12 fields | 12 of 12, $p \approx 10^{-7}$ | survives |
# | 2 | and not on blocked folds (4.1) | 12 fields | $-2.5 \pm 5.1$, $p = 0.31$ | not resolved; the published sign is that of one field |
# | 3 | joint training: better with a hidden cause, worse in the control (4.4) | 8 training sets | $+0.050$, $-0.011$; Holm below 0.001 | survives |
# | 4 | no model exceeds the ceiling (4.4) | 8 training sets | $-0.055 \pm 0.002$ | survives |
# | 5 | $5 \times 12$ epochs worse than $1 \times 60$ in distribution (3.5) | 12 training sets | $+0.137 \pm 0.021$, again $+0.118 \pm 0.010$ | survives |
# | 6 | five times the cost improves the ensemble in distribution (3.5) | 12 training sets | $p = 0.006$, Holm 0.11 | not resolved within its family of 24 |
# | 7 | repair beats hybrid (3.15) | 12 campaigns | Holm 0.0005 on panels, 0.043 on the field | survives, narrowly on the field |
# | 8 | direct network better than the FLD on vegetation, worse on panels (reading of a table in 3.15) | 12 campaigns | Holm 0.099 and 0.052 | not resolved, either way |
# | 9 | IVR beats random at every size (3.13) | 12 problems | largest Holm 0.025 | survives |
# | 10 | the predictive variance beats random at 30 runs (3.13) | 12 problems | $p = 0.007$, Holm 0.056 | not resolved by this test |
#
# For the last row a sign test on twelve wins of twelve gives 0.0005, which would pass any correction used here. Choosing the test after seeing both is one more comparison. The choice belongs in the plan.

# %% [markdown]
# **For your notes on your own comparisons.** Take the last table in which you compared two ways of processing your flights. What is its unit: the pixel, the plot, the flight, the day? How many of those did it contain? Write the sentence that its conclusion supports, with that unit in it.

# %% [markdown] solution
# **Pointers.** Plots of one flight share the sun angle, the haze, the calibration of the day and the distance to the last reference. A difference between two processing chains that depends on any of these is constant within the flight and varies between flights. Compute one paired difference per flight, or per day if several flights share a calibration, and give the $t$ interval of those. With fewer than about six units, list them all in the table: the reader then sees what there is.

# %%
save_results(results)
print(f"CPU time {time.process_time() - T0:.0f} s")
