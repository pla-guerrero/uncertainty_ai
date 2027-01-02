# %% [markdown]
# # Lab 2.9 — Multicalibrating a retrieval across crop, illumination and view angle
#
# **Practice, 5.5 h.** A retrieval issues, for every plot, the probability that its fluorescence is below a threshold. The probabilities are calibrated over the whole survey and wrong inside most of its groups. You test for that (A2), draw the diagram without choosing bins (A3), repair it with a boosting-style algorithm (A4), see what the repair does to small groups (A5), and ask how much calibration two decisions need (A6).
#
# Suggested time: A1 0.5 h, A2 1.25 h, A3 0.75 h, A4 1.25 h, A5 0.75 h, A6 1 h. The minimum viable week is A1 and A4.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.9` marks it.
#
# **All data here are synthetic.** The population, its biases and the costs are assumed values chosen for teaching. Nothing in this lab has been verified on a real survey.

# %%
import itertools

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.optimize import brentq

from uqcourse.evaluation import ece, fit_isotonic, apply_isotonic, reliability_curve
from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. A population that is calibrated on average
#
# Each plot has a crop, an illumination and a view class, drawn independently:
#
# | Crop | share | mean $F$, direct sun | Illumination | share | change of mean $F$ | bias of $\hat F$ | noise | View | share | bias of $\hat F$ |
# |---|---|---|---|---|---|---|---|---|---|---|
# | wheat | 0.60 | 1.55 | direct | 0.65 | 0 | 0 | 0.25 | nadir | 0.60 | 0 |
# | beet | 0.30 | 1.75 | diffuse | 0.25 | −0.15 | +0.10 | 0.30 | middle | 0.30 | −0.10 |
# | maize | 0.10 | 1.30 | shaded | 0.10 | −0.40 | +0.30 | 0.40 | oblique | 0.10 | −0.30 |
#
# Within a cell (one of 27 combinations) $F \sim \mathcal N(\mu, 0.35^2)$ and $\hat F = F + b + \text{noise}$, with the biases of illumination and view added. The outcome is $Y = 1$ if $F < 1.2$ ("low"). For scale: in the default scene (reflectance 0.40) an error of 0.1 % of the band depth moves $F$ by 0.10 (Week 1.7), so these are biases of 0.1 to 0.3 % of $d$.
#
# The **forecaster** sees only $\hat F$ and issues $f_0 = P(Y = 1 \mid \hat F)$, computed for the whole population. It is calibrated exactly, by construction. Because the model is known, so is the **full-information probability** $p^\ast = P(Y = 1 \mid \hat F, \text{cell})$.
#
# This cell is given. `POP` represents the population by 27 cells times a grid in $\hat F$, with weights: sums over it are exact expectations up to quadrature error, with no sampling noise. Real data never offer that, and the lab uses it to check what the held-out estimates say.

# %%
CROPS, ILLUM, VIEWS = ("wheat", "beet", "maize"), ("direct", "diffuse", "shaded"), ("nadir", "middle", "oblique")
F_LOW = 1.2
CELLS = np.array(list(itertools.product(range(3), repeat=3)))
_c, _i, _v = CELLS.T
CELL_W = np.array([0.60, 0.30, 0.10])[_c] * np.array([0.65, 0.25, 0.10])[_i] * np.array([0.60, 0.30, 0.10])[_v]
CELL_MU = np.array([1.55, 1.75, 1.30])[_c] + np.array([0.0, -0.15, -0.40])[_i]
CELL_BIAS = np.array([0.0, 0.10, 0.30])[_i] + np.array([0.0, -0.10, -0.30])[_v]
CELL_S = np.array([0.25, 0.30, 0.40])[_i]
TAU = 0.35

def p_star(cell, f_hat):
    """P(F < F_LOW | F_hat, cell): normal-normal update, then a normal tail."""
    prec = 1 / TAU**2 + 1 / CELL_S[cell]**2
    m = (CELL_MU[cell] / TAU**2 + (f_hat - CELL_BIAS[cell]) / CELL_S[cell]**2) / prec
    return stats.norm.cdf((F_LOW - m) * np.sqrt(prec))

def forecast(f_hat):
    """P(F < F_LOW | F_hat) over the whole population: the globally calibrated forecaster."""
    f_hat = np.asarray(f_hat)[..., None]
    dens = CELL_W * stats.norm.pdf(f_hat, CELL_MU + CELL_BIAS, np.sqrt(TAU**2 + CELL_S**2))
    return (dens * p_star(np.arange(27), f_hat)).sum(-1) / dens.sum(-1)

def membership(cell):
    """Boolean array (groups, cases): everything, 9 single attributes, 27 pairs of attributes."""
    a, names = (CROPS, ILLUM, VIEWS), ["all"]
    rows = [np.ones(len(cell), bool)]
    for ax in range(3):
        for l in range(3):
            rows.append(CELLS[cell, ax] == l); names.append(a[ax][l])
    for x, y in ((0, 1), (0, 2), (1, 2)):
        for l in range(3):
            for m in range(3):
                rows.append((CELLS[cell, x] == l) & (CELLS[cell, y] == m)); names.append(a[x][l] + "+" + a[y][m])
    return np.array(rows), names

def draw(n, rng):
    """n plots: forecasts f0, outcomes y, membership, full-information probability."""
    cell = rng.choice(27, n, p=CELL_W)
    F = CELL_MU[cell] + TAU * rng.standard_normal(n)
    f_hat = F + CELL_BIAS[cell] + CELL_S[cell] * rng.standard_normal(n)
    return dict(p=forecast(f_hat), y=(F < F_LOW).astype(float), G=membership(cell)[0], pstar=p_star(cell, f_hat))

def population(n_grid=1201):
    z = np.linspace(-5, 5, n_grid)
    wz = stats.norm.pdf(z); wz /= wz.sum()
    cell = np.repeat(np.arange(27), n_grid)
    f_hat = (CELL_MU + CELL_BIAS)[cell] + np.sqrt(TAU**2 + CELL_S**2)[cell] * np.tile(z, 27)
    return dict(p=forecast(f_hat), y=p_star(cell, f_hat), G=membership(cell)[0], w=CELL_W[cell] * np.tile(wz, 27))

POP = population()
NAMES = membership(np.arange(27))[1]
MASS = (POP["G"] * POP["w"]).sum(1)
M_LEV = 10
def levels(p):
    """Index of the level set of each forecast: ten equal intervals of [0, 1]."""
    return np.minimum((np.asarray(p) * M_LEV).astype(int), M_LEV - 1)
print(f"{len(NAMES)} groups, smallest share {MASS.min():.3f}; base rate {np.sum(POP['w'] * POP['y']):.4f}")

# %% [markdown]
# **Group calibration error.** For a group $g$ with level sets $I_v$: $\mathrm{err}(g) = \sum_v P(f \in I_v \mid g)\,\lvert\mathbb E[Y - f \mid g, f \in I_v]\rvert$. Implement it for weighted cases, and evaluate the forecaster on the population.

# %%
def group_errors(p, y, G, w=None, region=levels, m=M_LEV):
    """Calibration error of every group, as defined above; region maps forecasts to set indices 0..m-1."""
    w = np.ones(len(p)) if w is None else w
    # >>> SOLUTION
    idx, r = region(p), w * (y - p)
    return np.array([np.abs(np.bincount(idx[g], r[g], m)).sum() / w[g].sum() for g in G])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def excess(p):
    """E (p - p*)^2 over the population: Brier score minus the Brier score of full information."""
    return float(np.sum(POP["w"] * (p - POP["y"])**2))

err0 = group_errors(POP["p"], POP["y"], POP["G"], POP["w"])
noise_floor = float(np.sum(POP["w"] * POP["y"] * (1 - POP["y"])))
results["a1"] = dict(base_rate=float(np.sum(POP["w"] * POP["y"])), err=dict(zip(NAMES, err0.tolist())), mass=dict(zip(NAMES, MASS.tolist())),
                     excess=excess(POP["p"]), brier=excess(POP["p"]) + noise_floor, n_above=int(np.sum(err0 > 0.05)),
                     bias_shaded=float(np.sum((POP["w"] * (POP["y"] - POP["p"]))[POP["G"][6]]) / MASS[6]))
for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):
    print(f"{NAMES[k]:>8s}  share {MASS[k]:.2f}  error {err0[k]:.3f}")
worst = int(err0.argmax())
print(f"worst group: {NAMES[worst]} {err0[worst]:.3f}; {results['a1']['n_above']} of {len(NAMES)} groups above 0.05")
print(f"Brier score {results['a1']['brier']:.4f}, of which {results['a1']['excess']:.4f} is the price of not using the group; shaded: outcome minus forecast {results['a1']['bias_shaded']:+.3f}")

# %% [markdown]
# **Stop and explain.** The forecaster is calibrated, in the exact sense of Week 2.8. Why are shaded plots so badly served, and in which direction? Why is no recalibration map $g(f_0)$ able to help?

# %% [markdown] solution
# **Answer.** Shade lowers the true $F$ and raises the retrieved one, so low plots look healthy: the forecaster is too low by 0.24 on average in the shade. In the other 90 % of the survey the forecast is slightly too high, and the two cancel in the average over each value of the forecast. A map $g(f_0)$ moves shaded and sunlit plots with the same forecast by the same amount; since $f_0$ is already calibrated, the best such map is the identity. The missing information is the group.

# %% [markdown]
# ## A2. Testing calibration
#
# The null hypothesis is $H_0$: $P(Y_i = 1 \mid P_i) = P_i$, cases independent. Given the forecasts, $H_0$ fixes the distribution of the outcomes completely, $Y_i \sim \mathrm{Bernoulli}(P_i)$: any statistic can be simulated under it. That is **consistency resampling**.
#
# Implement
# 1. `mc_pvalue`: the Monte Carlo p-value $(1 + \#\{T_r \ge T\})/(R + 1)$, for a statistic that accepts an array of outcomes with one column per replicate;
# 2. the binned statistic $Q = \sum_b \big(\sum_{i \in b}(Y_i - P_i)\big)^2 / \sum_{i \in b}P_i(1 - P_i)$ with equal-mass bins (`bin_matrix` is given: a sparse matrix, one row per bin);
# 3. the group statistic $\max_S \lvert Z_S\rvert$ over all sets $S = g \cap \{f \in I_v\}$ with $Z_S = \sum_{i\in S}(Y_i - P_i)/\sqrt{\sum_{i \in S}P_i(1 - P_i)}$, sets with $\sum_S P_i(1 - P_i) < 2$ left out.

# %%
def bin_matrix(p, B):
    """Indicator matrix (B, n) of B equal-mass bins of the forecasts."""
    order = np.argsort(p, kind="stable")
    b = np.empty(len(p), int); b[order] = np.arange(len(p)) * B // len(p)
    return sparse.csr_matrix((np.ones(len(p)), (b, np.arange(len(p)))), shape=(B, len(p)))

def set_matrix(p, G, region=levels, m=M_LEV, v_min=2.0):
    """Indicator matrix of the sets group x level that carry enough variance, and their labels."""
    idx, v, rows, labels = region(p), p * (1 - p), [], []
    for gi, g in enumerate(G):
        for j in range(m):
            s = g & (idx == j)
            if v[s].sum() >= v_min:
                rows.append(s); labels.append((gi, j))
    return sparse.csr_matrix(np.array(rows, float)), labels

def z_scores(A, p, Y):
    """Z of every row (set) of A for outcomes Y of shape (n,) or (n, R)."""
    # >>> SOLUTION
    sd = np.sqrt(A @ (p * (1 - p)))
    R = (Y.T - p).T
    return ((A @ R).T / sd).T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mc_pvalue(statistic, p, y, R, rng):
    """Consistency-resampling p-value, and the simulated null values."""
    # >>> SOLUTION
    null = statistic((rng.random((len(p), R)) < p[:, None]).astype(float))
    return float((1 + np.sum(null >= statistic(y))) / (R + 1)), null
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(291)
test = draw(2000, rng)
A_bin, (A_set, labels) = bin_matrix(test["p"], 10), set_matrix(test["p"], test["G"])
q_stat = lambda Y: (z_scores(A_bin, test["p"], Y)**2).sum(0)
max_stat = lambda Y: np.abs(z_scores(A_set, test["p"], Y)).max(0)
p_q, null_q = mc_pvalue(q_stat, test["p"], test["y"], 1999, rng)
p_max, null_max = mc_pvalue(max_stat, test["p"], test["y"], 1999, rng)
z_obs = z_scores(A_set, test["p"], test["y"])
gi, j = labels[int(np.abs(z_obs).argmax())]
results["a2"] = dict(q=float(q_stat(test["y"])), p_q=p_q, null_q_mean=float(null_q.mean()), n_sets=len(labels), z_max=float(max_stat(test["y"])),
                     p_max=p_max, crit_max=float(np.quantile(null_max, 0.95)), argmax=f"{NAMES[gi]}, level {j}")
print(f"global test, 10 bins: Q = {results['a2']['q']:.1f} (mean under H0 {null_q.mean():.2f}), p = {p_q:.3f}")
print(f"group test, {len(labels)} sets: max|Z| = {results['a2']['z_max']:.1f} at {results['a2']['argmax']}; 95 % point under H0 {results['a2']['crit_max']:.2f}; p = {p_max:.4f}")

# %% [markdown]
# **Power.** The notes approximate $Q$ under an alternative by a non-central $\chi^2_B(\lambda)$ with $\lambda = n\sum_b w_b\Delta_b^2/v_b$, where $v_b = \mathbb E[P(1-P) \mid b]$. Take an overconfident forecaster: forecasts distributed as $f_0$, but the true probability is $\mathrm{sigmoid}(z/1.25)$ with $z$ the log-odds of the forecast.
#
# For $B = 1, 5, 10, 20, 50$ bins compute $\lambda/n$ on the population, the $n$ at which a 5 % test has power 0.8, and the power at $n = 1000$; check the last by simulation (critical value from resampling).

# %%
T_OVER = 1.25
def mu_over(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / T_OVER))

def lambda_per_case(B):
    """sum_b w_b Delta_b^2 / v_b on the population, equal-mass bins."""
    order = np.argsort(POP["p"])
    b = np.empty(len(order), int)
    b[order] = np.minimum((np.cumsum(POP["w"][order]) * B).astype(int), B - 1)
    # >>> SOLUTION
    w, p = POP["w"], POP["p"]
    wb = np.bincount(b, w, B)
    delta = np.bincount(b, w * (mu_over(p) - p), B) / wb
    v = np.bincount(b, w * p * (1 - p), B) / wb
    return float(np.sum(wb * delta**2 / v))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def chi2_power(B, lam, alpha=0.05):
    # >>> SOLUTION
    return float(stats.ncx2.sf(stats.chi2.ppf(1 - alpha, B), B, lam))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(292)
N_POW, N_REP = 1000, 1000
results["a2"]["power"] = {}
print(f"{'bins':>5s} {'lambda/n':>9s} {'n for 80 %':>11s} {'power n=1000':>13s} {'simulated':>10s} {'size':>6s}")
for B in (1, 5, 10, 20, 50):
    lam1 = lambda_per_case(B)
    n80 = brentq(lambda n: chi2_power(B, n * lam1) - 0.8, 10, 1e6)
    hits = size = 0
    for _ in range(10):                                   # ten sets of forecasts, 100 outcome vectors each
        p = draw(N_POW, rng)["p"]
        A = bin_matrix(p, B)
        q = lambda mu, R: (z_scores(A, p, (rng.random((N_POW, R)) < mu[:, None]).astype(float))**2).sum(0)
        crit = np.quantile(q(p, 2000), 0.95)
        hits += np.sum(q(mu_over(p), N_REP // 10) > crit)
        size += np.sum(q(p, N_REP // 10) > crit)
    results["a2"]["power"][str(B)] = dict(lam1=lam1, n80=float(n80), power=chi2_power(B, N_POW * lam1), sim=float(hits / N_REP), size=float(size / N_REP))
    print(f"{B:5d} {lam1:9.4f} {n80:11.0f} {chi2_power(B, N_POW * lam1):13.2f} {hits / N_REP:10.2f} {size / N_REP:6.3f}")

# %% [markdown]
# **Stop and explain.** (1) The global test does not reject and the group test rejects without doubt. Which of the two is right about this forecaster? (2) The 95 % point of $\max\lvert Z\rvert$ is far above 1.96. Why, and why is it obtained by simulation and not from Bonferroni? (3) Why do both one bin and fifty bins need more cases than five?

# %% [markdown] solution
# **Answer.** (1) Both. They test different hypotheses, and the first is true here: a large p-value of a global test says nothing about groups. (2) It is the maximum over a few hundred sets; even if nothing is wrong, one of them will look bad. The sets overlap (wheat, direct sun, wheat in direct sun), so their scores are dependent; resampling whole outcome vectors reproduces the dependence, while Bonferroni is valid and ignores it. (3) One bin sees only the mean error, and the overconfident forecaster errs in both directions, so most of $\lambda$ is lost. With five bins almost all of $\lambda$ has been found; every further bin adds a degree of freedom, hence noise, and hardly any signal. The simulated power for 20 and 50 bins is higher than the formula says: bins of forecasts near zero expect a small fraction of one occurrence, the normal approximation fails there, and a single unexpected low plot adds a large term. The size is right in every row because the critical value was simulated; with the $\chi^2$ table it would not be guaranteed.

# %% [markdown]
# ## A3. A reliability diagram without bins: CORP
#
# Implement the CORP decomposition of a mean score $\bar S$: with $\hat g$ the isotonic regression of $y$ on $p$ and $\bar y$ the base rate, $\mathrm{MCB} = \bar S(p) - \bar S(\hat g)$, $\mathrm{DSC} = \bar S(\bar y) - \bar S(\hat g)$, $\mathrm{UNC} = \bar S(\bar y)$, and $\bar S(p) = \mathrm{MCB} - \mathrm{DSC} + \mathrm{UNC}$. Use `fit_isotonic` from the shared package (written in Week 2.8); it merges tied forecasts first.
#
# Evaluate it with the Brier and the logarithmic score for $f_0$, the full-information forecast and the base rate, and for $f_0$ on the shaded plots. To see what MCB is worth, compute its mean under $H_0$ by consistency resampling.

# %%
def brier(p, y):
    return float(np.mean((p - y)**2))

def logs(p, y):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))

def corp(p, y, score):
    """(mean score, MCB, DSC, UNC)."""
    # >>> SOLUTION
    g = apply_isotonic(fit_isotonic(p, y), p)
    s, s_g, s_0 = score(p, y), score(g, y), score(np.full(len(y), y.mean()), y)
    return s, s - s_g, s_0 - s_g, s_0
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(293)
shaded = test["G"][6]
cases = {"f0": (test["p"], test["y"]), "full information": (test["pstar"], test["y"]), "base rate": (np.full(2000, test["y"].mean()), test["y"]),
         "f0, shaded": (test["p"][shaded], test["y"][shaded])}
results["a3"] = {}
for name, (p, y) in cases.items():
    null = np.mean([corp(p, (rng.random(len(p)) < p).astype(float), brier)[1] for _ in range(200)])
    results["a3"][name] = dict(brier=corp(p, y, brier), log=corp(p, y, logs), mcb_null=float(null), n=len(p))
    print(f"{name:>17s} n={len(p):4d}  Brier {corp(p, y, brier)[0]:.4f} = MCB {corp(p, y, brier)[1]:.4f} - DSC {corp(p, y, brier)[2]:.4f} + UNC {corp(p, y, brier)[3]:.4f}"
          f"   (MCB if calibrated {null:.4f})   log: MCB {corp(p, y, logs)[1]:.4f} DSC {corp(p, y, logs)[2]:.4f}")
for key, sel in (("all", np.ones(2000, bool)), ("shaded", shaded)):
    eces = [ece(test["p"][sel], test["y"][sel], B, "width") for B in range(5, 31)]
    results["a3"][f"ece_range_{key}"] = [min(eces), max(eces)]
    print(f"binned ECE, {key} plots, 5 to 30 bins: {min(eces):.3f} to {max(eces):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
for a, sel, title in ((ax[0], np.ones(2000, bool), "all plots"), (ax[1], shaded, "shaded plots")):
    p, y = test["p"][sel], test["y"][sel]
    grid = np.linspace(p.min(), p.max(), 200)
    sims = np.array([apply_isotonic(fit_isotonic(p, (rng.random(len(p)) < p).astype(float)), grid) for _ in range(300)])
    a.fill_between(grid, *np.quantile(sims, [0.05, 0.95], axis=0), color="0.85", label="90 % consistency band")
    a.plot([0, 1], [0, 1], "k:", lw=1)
    a.plot(grid, apply_isotonic(fit_isotonic(p, y), grid), "C0", label="CORP")
    for B, mk in ((8, "o"), (15, "s")):
        r = reliability_curve(p, y, B)
        a.plot(r["mean_p"], r["freq"], "C1" + mk, ms=4, mfc="none", label=f"{B} bins")
    a.set(title=title, xlabel="forecast probability of low F")
ax[0].set_ylabel("observed frequency"); ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** MCB of $f_0$ is not zero, although $f_0$ is calibrated exactly. Why? Which two comparisons tell you that the shaded plots have a real problem and the whole set does not? And what does the range of the binned ECE say?

# %% [markdown] solution
# **Answer.** The isotonic fit is the best monotone map *for these outcomes*, so it also fits their noise, and $\bar S(\hat g)$ is optimistic: MCB is non-negative in every sample. Its size must be compared with the value a calibrated forecaster would have obtained on the same forecasts. For the whole set the two are of similar size; for the shaded plots MCB is more than five times its null mean. The curve tells the same story against its consistency band. The ECE of all plots changes by a factor of more than two with the number of bins, although nothing about the forecaster has changed; in the shade, where the error is large and of one sign, the choice hardly matters. CORP has no such choice to make.

# %% [markdown]
# ## A4. Multicalibration by boosting
#
# Derived in the notes: while some set $S = g \cap \{f \in I_v\}$ has $\hat\mu_S\hat\Delta_S^2 \ge \varepsilon$ (share times squared mean residual), take the set with the largest value, add $\hat\Delta_S$ to $f$ on it, clip to $[0, 1]$. Each round lowers the mean squared error by at least $\hat\mu_S\hat\Delta_S^2$.
#
# Implement `multicalibrate`, which returns the corrected forecasts, the list of updates $(g, v, \hat\Delta)$ and the potential $\Phi$ after each round, and `apply_updates`, which replays the list on new cases. The option `z_min` (used in A5) admits only sets with $\lvert Z_S\rvert \ge z_\text{min}$.

# %%
def multicalibrate(p, y, G, eps, w=None, region=levels, m=M_LEV, z_min=0.0, max_rounds=5000):
    p, w = p.copy(), (np.full(len(p), 1 / len(p)) if w is None else w / w.sum())
    n, members = len(p), [np.flatnonzero(g) for g in G]
    updates, potential, gains = [], [float(np.sum(w * (y - p)**2))], []
    for _ in range(max_rounds):
        idx = region(p)
        best = (0.0, None, None, None)
        for gi, ix in enumerate(members):
            # >>> SOLUTION
            mass = np.bincount(idx[ix], w[ix], m)
            resid = np.bincount(idx[ix], (w * (y - p))[ix], m)
            var = np.bincount(idx[ix], (w * p * (1 - p))[ix], m)
            ok = (mass > 0) & (np.abs(resid) * np.sqrt(n) >= z_min * np.sqrt(var))
            gain = np.where(ok, resid**2 / np.where(mass > 0, mass, 1), 0)      # mu Delta^2
            j = int(gain.argmax())
            if gain[j] > best[0]:
                best = (float(gain[j]), gi, j, float(resid[j] / mass[j]))
            # === STUB
            #| raise NotImplementedError("TODO: mass, mean residual and gain of the m sets of this group; keep the best")
            # <<< END
        gain, gi, j, delta = best
        if gi is None or gain < eps:
            break
        # >>> SOLUTION
        s = members[gi][idx[members[gi]] == j]
        p[s] = np.clip(p[s] + delta, 0, 1)
        # === STUB
        #| raise NotImplementedError("TODO: the update")
        # <<< END
        updates.append((gi, j, delta)); gains.append(gain)
        potential.append(float(np.sum(w * (y - p)**2)))
    return p, updates, np.array(potential), np.array(gains)

def apply_updates(updates, p, G, region=levels):
    # >>> SOLUTION
    p = p.copy()
    for gi, j, delta in updates:
        s = G[gi] & (region(p) == j)
        p[s] = np.clip(p[s] + delta, 0, 1)
    return p
    # === STUB
    #| raise NotImplementedError("TODO: replay the updates, in order, on new cases")
    # <<< END

results["a4"] = dict(pop={})
print("on the population itself (no sampling noise):")
for eps in (1e-3, 1e-4, 1e-5):
    q, ups, pot, gains = multicalibrate(POP["p"], POP["y"], POP["G"], eps, POP["w"])
    e = group_errors(q, POP["y"], POP["G"], POP["w"])
    results["a4"]["pop"][f"{eps:.0e}"] = dict(rounds=len(ups), bound=excess(POP["p"]) / eps, excess=excess(q), worst=float(e.max()),
                                             promise_ok=bool(np.all(e <= np.sqrt(M_LEV * eps / MASS))), slack=float(np.min(-np.diff(pot) - gains)))
    print(f"  eps {eps:.0e}: {len(ups):3d} rounds (bound {excess(POP['p']) / eps:6.0f}), excess Brier {excess(POP['p']):.4f} -> {excess(q):.4f}, worst group {err0.max():.3f} -> {e.max():.3f}")

# %% [markdown]
# Now with data: 16 000 calibration plots, $\varepsilon = 10^{-4}$ (fixed here in advance; on your own data it is a tuning choice that needs its own split), and 16 000 held-out plots. Report the held-out Brier score, the group errors (held-out estimate and exact population value), and repeat the group test of A2 on the first 2000 held-out plots.

# %%
rng = np.random.default_rng(294)
cal, held = draw(16_000, rng), draw(16_000, rng)
q_cal, ups, pot, gains = multicalibrate(cal["p"], cal["y"], cal["G"], 1e-4)
q_held, q_pop = apply_updates(ups, held["p"], held["G"]), apply_updates(ups, POP["p"], POP["G"])
e_pop, e_held, e_cal = group_errors(q_pop, POP["y"], POP["G"], POP["w"]), group_errors(q_held, held["y"], held["G"]), group_errors(q_cal, cal["y"], cal["G"])
e_held0 = group_errors(held["p"], held["y"], held["G"])

def group_test(p, d, rng, R=999):
    A, lab = set_matrix(p, d["G"])
    stat = lambda Y: np.abs(z_scores(A, p, Y)).max(0)
    return float(stat(d["y"])), mc_pvalue(stat, p, d["y"], R, rng)[0]
first = dict(y=held["y"][:2000], G=held["G"][:, :2000])
t0, t1 = group_test(held["p"][:2000], first, rng), group_test(q_held[:2000], first, rng)
results["a4"]["data"] = dict(rounds=len(ups), bound=float(pot[0] / 1e-4), cal=[pot[0], pot[-1]], held=[brier(held["p"], held["y"]), brier(q_held, held["y"])],
                             excess=[excess(POP["p"]), excess(q_pop)], worst=[float(err0.max()), float(e_pop.max())], n_above=[int(np.sum(err0 > 0.05)), int(np.sum(e_pop > 0.05))],
                             shaded=dict(before=float(err0[6]), exact=float(e_pop[6]), held=float(e_held[6]), held_before=float(e_held0[6]), cal=float(e_cal[6])),
                             all=[float(err0[0]), float(e_pop[0])], test_before=t0, test_after=t1, first_update=[NAMES[ups[0][0]], ups[0][1], ups[0][2]],
                             mean_err=[float(err0.mean()), float(e_pop.mean()), float(e_cal.mean()), float(e_held.mean())])
r = results["a4"]["data"]
print(f"{r['rounds']} rounds (bound {r['bound']:.0f}); first: {NAMES[ups[0][0]]}, level {ups[0][1]}, shift {ups[0][2]:+.3f}")
print(f"Brier, calibration data {r['cal'][0]:.4f} -> {r['cal'][1]:.4f}; held out {r['held'][0]:.4f} -> {r['held'][1]:.4f}; exact excess {r['excess'][0]:.4f} -> {r['excess'][1]:.4f}")
print(f"worst group (exact) {r['worst'][0]:.3f} -> {r['worst'][1]:.3f}; groups above 0.05: {r['n_above'][0]} -> {r['n_above'][1]}; the whole survey {r['all'][0]:.3f} -> {r['all'][1]:.3f}")
print(f"shaded: exact {err0[6]:.3f} -> {e_pop[6]:.3f}; held-out estimate {e_held0[6]:.3f} -> {e_held[6]:.3f}; calibration data {e_cal[6]:.3f}")
print(f"mean over groups: before {r['mean_err'][0]:.3f}, after: exact {r['mean_err'][1]:.3f}, calibration data {r['mean_err'][2]:.3f}, held-out estimate {r['mean_err'][3]:.3f}")
print(f"group test on 2000 held-out plots: max|Z| {t0[0]:.1f} (p = {t0[1]:.3f}) -> {t1[0]:.1f} (p = {t1[1]:.3f})")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
ax[0].plot(pot - noise_floor, "C0", label="calibration data"); ax[0].plot([excess(apply_updates(ups[:t], POP["p"], POP["G"])) for t in range(len(ups) + 1)], "C3", label="population")
ax[0].set(xlabel="round", ylabel="Brier score minus that of full information"); ax[0].legend(fontsize=8)
ax[1].plot([0, 0.4], [0, 0.4], "k:", lw=1); ax[1].scatter(err0, e_pop, s=200 * np.sqrt(MASS), alpha=0.5)
ax[1].set(xlabel="group error before", ylabel="after (exact)", title="37 groups (larger marker, larger share)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (1) The number of rounds is far below the bound. Which step of the derivation is generous? (2) The error of the whole survey was zero and is not zero any more. Is that a contradiction? (3) Which of the three versions of "shaded, after" would you report, and what is wrong with each of the other two?

# %% [markdown] solution
# **Answer.** (1) The bound charges every round with the smallest admissible gain $\varepsilon$; the first rounds gain many times that. It also assumes the whole excess can be removed. (2) No. The algorithm controls every set up to $\varepsilon$, the set "all" included, and it works on a sample. It exchanged an exact property that was useless inside groups for an approximate one that holds in all of them. (3) On real data only the held-out estimate is available, and it carries the upward sampling bias of Week 2.8 (visible in the mean over the groups; the single value for the shade happens to lie below the exact one): report it next to the value a calibrated forecaster would obtain. The value on the calibration data is optimistic, because the algorithm drove exactly that number down. The exact value exists only because the population is synthetic.

# %% [markdown]
# ## A5. Small groups
#
# An update estimated from $n_S$ cases with residual variance $s^2$ changes the population error by $\mu_S(\Delta_S^2 - (\hat\Delta_S - \Delta_S)^2)$, in expectation $\mu_S(\Delta_S^2 - s^2/n_S)$ for a set chosen in advance. For sets chosen because their residual looks large it is worse.
#
# Run the algorithm for calibration sets of 500 to 32 000 plots, ten repetitions each, with $\varepsilon = 10^{-4}$: once as in A4, once with the guard $z_\text{min} = 3$. Record the exact excess Brier score, and for every group whether its exact error got better or worse, against the expected number of its cases.

# %%
SIZES = (500, 2000, 8000, 32_000)
rng = np.random.default_rng(295)
results["a5"] = dict(excess0=excess(POP["p"]), sizes={})
ng, change, train_gap = [], [], []
for n in SIZES:
    rec = {"plain": [], "guard": []}
    for _ in range(10):
        d = draw(n, rng)
        for kind, z in (("plain", 0.0), ("guard", 3.0)):
            # >>> SOLUTION
            q, u, pot_n, _ = multicalibrate(d["p"], d["y"], d["G"], 1e-4, z_min=z)
            q_p = apply_updates(u, POP["p"], POP["G"])
            # === STUB
            #| q, u, pot_n, _ = ...   # TODO: run the algorithm on d
            #| q_p = ...              # TODO: replay the updates on the population
            # <<< END
            e = group_errors(q_p, POP["y"], POP["G"], POP["w"])
            rec[kind].append((excess(q_p), pot_n[-1] - pot_n[0], len(u), e.max()))
            if kind == "plain":
                ng.extend(n * MASS[1:]); change.extend(e[1:] - err0[1:]); train_gap.extend(group_errors(q, d["y"], d["G"])[1:])
    out = {k: dict(excess=float(np.mean([r[0] for r in v])), train=float(np.mean([r[1] for r in v])), rounds=float(np.mean([r[2] for r in v])), worst=float(np.mean([r[3] for r in v]))) for k, v in rec.items()}
    results["a5"]["sizes"][str(n)] = out
    print(f"n = {n:6d}: plain: {out['plain']['rounds']:5.1f} rounds, Brier on its own data {out['plain']['train']:+.4f}, exact {out['plain']['excess'] - excess(POP['p']):+.4f}, worst group {out['plain']['worst']:.3f}"
          f" | guard: {out['guard']['rounds']:5.1f} rounds, exact {out['guard']['excess'] - excess(POP['p']):+.4f}, worst group {out['guard']['worst']:.3f}")
ng, change, train_gap = map(np.array, (ng, change, train_gap))
results["a5"]["by_ng"] = {}
print(f"{'cases in group':>16s} {'share of groups made worse':>27s} {'mean change of error':>21s} {'error on own data':>18s}")
for lo, hi in ((0, 30), (30, 100), (100, 300), (300, 1000), (1000, 30_000)):
    s = (ng >= lo) & (ng < hi)
    results["a5"]["by_ng"][f"{lo}-{hi}"] = dict(worse=float(np.mean(change[s] > 0)), change=float(change[s].mean()), own=float(train_gap[s].mean()), count=int(s.sum()))
    print(f"{lo:7d} - {hi:6d} {np.mean(change[s] > 0):27.2f} {change[s].mean():+21.3f} {train_gap[s].mean():18.3f}")

# %% [markdown]
# **Stop and explain.** (1) On 500 plots the algorithm improves the Brier score of its own data by a wide margin. What happened to the population? (2) How would you have noticed without `POP`? (3) The guard helps with few data. What does it cost, and for whom?

# %% [markdown] solution
# **Answer.** (1) It became worse than before the "correction": the rounds fitted noise in sets of a handful of plots. The convergence proof holds for the empirical distribution and promises nothing else. (2) With held-out plots: the Brier score on them would be expected to rise. That split has to be made before the algorithm runs, and if it is also used to choose $\varepsilon$ or the number of rounds, a third set is needed for the report. (3) A set must show its error at three standard errors before it is touched, so small groups with a real but undetectable error keep the global forecast. With 32 000 plots the guard changes nothing: the stopping rule already implies $Z_S^2 \ge 4n\varepsilon = 12.8 > 9$. The table by group size mixes calibration sets of different total size, so read it as a tendency and not as a law in $n_g$ alone. Neither rule gives a useful guarantee to a group with a few dozen calibration plots, and the report should name such groups.

# %% [markdown]
# ## A6. Decision calibration
#
# Two decisions from Week 1.12, with the same illustrative costs:
#
# - **Accept or refly.** Accepting a plot as healthy costs 20 minutes later if $F$ is low; flying it again costs 5 minutes whatever the truth. Refly if $f \ge t = 0.25$.
# - **Answer or abstain.** A wrong answer costs 1, an empty pixel $c = 0.1$. Answer "no" if $f < 0.1$, "yes" if $f \ge 0.9$, otherwise abstain.
#
# Both rules only look at which of the four regions cut at 0.1, 0.25, 0.9 the forecast lies in. The notes show that the cost announced by the forecast equals the cost realised if $\mathbb E[(Y - f)\mathbb 1\{f \in \text{region}\}] = 0$ for each region.
#
# 1. Implement the realised and the announced mean cost of both decisions.
# 2. Run `multicalibrate` with `region=decision_regions, m=4` in place of the ten levels: groups times regions.
# 3. Compare $f_0$, the forecast of A4, and the new one: in the whole survey, in the shade, and over calibration sets of 1000 plots.

# %%
T_REFLY, C_BAD, C_FLY, C_EMPTY = 0.25, 20.0, 5.0, 0.1
CUTS = np.array([C_EMPTY, T_REFLY, 1 - C_EMPTY])
def decision_regions(p):
    return np.digitize(p, CUTS)

def refly_cost(p, prob, w):
    """Mean cost in minutes if the forecast p decides and prob is the probability of a low plot."""
    # >>> SOLUTION
    return float(np.sum(w * np.where(p >= T_REFLY, C_FLY, C_BAD * prob)) / w.sum())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def abstain_cost(p, prob, w):
    # >>> SOLUTION
    return float(np.sum(w * np.select([p < C_EMPTY, p >= 1 - C_EMPTY], [prob, 1 - prob], C_EMPTY)) / w.sum())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

q_dec, ups_dec, _, _ = multicalibrate(cal["p"], cal["y"], cal["G"], 1e-4, region=decision_regions, m=4)
forecasts = {"f0": POP["p"], "ten levels": q_pop, "four regions": apply_updates(ups_dec, POP["p"], POP["G"], decision_regions), "full information": POP["y"]}
results["a6"] = dict(rounds=len(ups_dec), always=C_FLY, never=C_BAD * results["a1"]["base_rate"])
print("realised / announced mean cost")
print(f"{'':>17s} {'refly, all':>15s} {'refly, shaded':>15s} {'abstain, all':>17s} {'abstain, shaded':>17s} {'worst group gap':>16s} {'excess Brier':>13s}")
for name, q in forecasts.items():
    row = {}
    for gname, g in (("all", POP["G"][0]), ("shaded", POP["G"][6])):
        for dname, fn in (("refly", refly_cost), ("abstain", abstain_cost)):
            row[f"{dname}_{gname}"] = [fn(q[g], POP["y"][g], POP["w"][g]), fn(q[g], q[g], POP["w"][g])]
    row["worst_gap"] = max(abs(refly_cost(q[g], POP["y"][g], POP["w"][g]) - refly_cost(q[g], q[g], POP["w"][g])) for g in POP["G"])
    row["excess"] = excess(q)
    results["a6"][name] = row
    print(f"{name:>17s} " + " ".join(f"{row[k][0]:7.2f} /{row[k][1]:6.2f}" for k in ("refly_all", "refly_shaded")) + " "
          + " ".join(f"{row[k][0]:8.3f} /{row[k][1]:7.3f}" for k in ("abstain_all", "abstain_shaded")) + f" {row['worst_gap']:16.2f} {row['excess']:13.4f}")
print(f"refly everything: {C_FLY:.2f} min; accept everything: {results['a6']['never']:.2f} min")

# %%
rng = np.random.default_rng(296)
small = {"ten levels": [], "four regions": []}
for _ in range(20):
    d = draw(1000, rng)
    for name, reg, m in (("ten levels", levels, M_LEV), ("four regions", decision_regions, 4)):
        u = multicalibrate(d["p"], d["y"], d["G"], 1e-4, region=reg, m=m)[1]
        q = apply_updates(u, POP["p"], POP["G"], reg)
        small[name].append((excess(q), refly_cost(q, POP["y"], POP["w"])))
results["a6"]["small"] = {k: np.mean(v, 0).tolist() for k, v in small.items()}
for k, v in results["a6"]["small"].items():
    print(f"1000 calibration plots, {k:>12s}: excess Brier {v[0]:.4f} (f0: {excess(POP['p']):.4f}), refly cost {v[1]:.2f} min (f0: {results['a6']['f0']['refly_all'][0]:.2f})")

# %% [markdown]
# **Stop and explain.** (1) For $f_0$ the announced and the realised cost agree over the whole survey. What does a planner who only flies shaded plots experience? Compare with the simplest policy. (2) Four regions did better than ten levels here. Is that a law?

# %% [markdown] solution
# **Answer.** (1) The planner is told 2.8 minutes per plot and pays 6.1, more than the 5 minutes of flying every shaded plot again without looking at the forecast. A forecast that is calibrated on average has made the decision worse than no forecast in this group. After multicalibration the two numbers agree to 0.3 minutes and the cost is below 5. (2) No. Four regions ask for less: 37 × 4 conditions in place of 37 × 10, each estimated from more plots. That reduces variance and always weakens the promise, which now covers these two decisions and no other threshold. That the Brier score improves as well is a property of this population, in which the group errors are broad shifts of $\hat F$ that few sets can describe.

# %%
save_results(results)
