# %% [markdown]
# # Lab 2.12 — Conformal prediction II: groups, shift, streams
#
# **Practice, 5.5 h.** Part A, from scratch in numpy: coverage within groups and what it costs; a flight in clear sky used to calibrate intervals for a flight under cloud, with the likelihood ratio known; the same with an estimated ratio; a band-depth error, which weighting does not repair; adaptive conformal inference on a drifting series. Part B (about 1.5 h): shift between your own flights, with injected fluorescence as labels.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.12` marks it.
#
# The solved notebook runs in about half a minute.
#
# **What is synthetic here.** All of Part A. The patches come from `uqcourse.simulator` (the scene and the linear camera of Week 1.5), the two flights differ in a way chosen below, and the fluorescence is known because it was put in. The illumination densities are teaching choices, not a weather record.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

np.set_printoptions(precision=4, suppress=True)
results = {}
ALPHA = 0.10
scene, cam = Scene(), Camera()
D0 = scene.depth
T_EXP, N_PIX = 0.0015, 16                 # exposure (s) and pixels per patch, as in Week 2.11
G_RAD = cam.response * T_EXP              # DN per unit radiance: 225
E_LO, E_HI = 0.2, 1.0                     # range of the relative illumination e

# %% [markdown]
# ## The two flights
#
# One observation is a patch of 16 pixels. Its covariate is the **relative illumination** $e$ (1 is full sun), read from a downwelling sensor and taken as exact. The label is the fluorescence **normalised to full sun**, $Y$: the patch emits $eY$. That emission is proportional to illumination is an assumption of this teaching scene. The prediction is the retrieval divided by $e$, $\hat\mu = \hat F / e$, and the score is $|Y - \hat\mu|$.
#
# The camera noise of $\hat F$ grows like $\sqrt e$, so that of $\hat F/e$ grows like $1/\sqrt e$ as the light fails: dark patches are the hard ones.
#
# The illumination has density $p_1(e) \propto \mathrm e^{+ae}$ on $[0.2, 1]$ in flight 1 (mostly clear) and $p_2(e) \propto \mathrm e^{-ae}$ in flight 2 (mostly cloudy). Reflectance, fluorescence and camera are the same in both. The likelihood ratio is therefore known exactly: $w(e) = p_2(e)/p_1(e) \propto \mathrm e^{-2ae}$.
#
# The simulator is given. Read it, in particular the argument `depth_error`, which is the relative difference between the true band depth of the flight and the value $d = 0.40$ that the retrieval uses.

# %%
def draw_e(n, a, rng):
    """Relative illumination with density proportional to exp(a e) on [E_LO, E_HI]."""
    u = rng.random(n)
    if a == 0:
        return E_LO + (E_HI - E_LO) * u
    return E_LO + np.log1p(u * np.expm1(a * (E_HI - E_LO))) / a

def patch_radiance(L, rng):
    """Radiance estimated from the mean of N_PIX pixels (the sum of Poisson counts is Poisson)."""
    electrons = rng.poisson(N_PIX * G_RAD * L / cam.gain)
    return (cam.gain * electrons / N_PIX + cam.read_noise / np.sqrt(N_PIX) * rng.standard_normal(np.shape(L))) / G_RAD

def fly(n, a, rng, depth_error=0.0):
    """One flight of n patches: illumination e, reflectance r, label y, prediction mu. n may be a shape."""
    e, r, y = draw_e(n, a, rng), rng.uniform(0.3, 0.5, n), rng.uniform(0.5, 2.5, n)
    E_out, E_in = e * scene.E_out, e * scene.E_out * D0 * (1 + depth_error)
    L_in, L_out = patch_radiance(r * E_in / np.pi + e * y, rng), patch_radiance(r * E_out / np.pi + e * y, rng)
    return dict(e=e, r=r, y=y, mu=fld(L_in, L_out, D0, 1.0) / e)

def score(f):
    return np.abs(f["y"] - f["mu"])

def sigma_mu(e, r, y):
    """Standard deviation of mu from the photon-transfer relation."""
    v = lambda L: (cam.gain * G_RAD * L + cam.read_noise**2) / (N_PIX * G_RAD**2)
    return np.sqrt(v(e * (r * D0 * scene.E_out / np.pi + y)) + D0**2 * v(e * (r * scene.E_out / np.pi + y))) / ((1 - D0) * e)

A_TILT = 3.0
rng = np.random.default_rng(2120)
demo = {k: fly(200_000, s * A_TILT, rng) for k, s in (("flight 1", +1), ("flight 2", -1))}
results["scene"] = {}
for k, f in demo.items():
    results["scene"][k] = dict(mean_e=float(f["e"].mean()), q90=float(np.quantile(score(f), 0.9)), sd=float(np.std(f["y"] - f["mu"])))
    print(k, {a_: round(b_, 3) for a_, b_ in results["scene"][k].items()})
print("sd of the normalised fluorescence at e = 0.2, 0.5, 1 (r = 0.4, Y = 1.5):", sigma_mu(np.array([0.2, 0.5, 1.0]), 0.4, 1.5))
results["scene"]["sigma_at"] = sigma_mu(np.array([0.2, 0.5, 1.0]), 0.4, 1.5).tolist()

# %% [markdown]
# ## A1. Groups: Mondrian conformal prediction
#
# 1. `conformal_quantile` is that of Week 2.11 (given). Write `mondrian_quantiles`: one conformal quantile per group, from the calibration scores of that group only; $+\infty$ for a group whose calibration count is too small.
# 2. Flight 1 only. Groups: $e$ below 0.5, between 0.5 and 0.8, above 0.8. Compare the coverage per group of one common quantile with that of the Mondrian quantiles, over 2000 calibration sets of $n = 500$.
# 3. The price of finer groups. Use $G$ equal-width bins of $e$ with $G = 1, 3, 10, 30, 100$. Report the share of test patches whose interval is the whole line and the median half-width of the rest.

# %%
def conformal_rank(n, alpha):
    return int(np.ceil(np.round((n + 1) * (1 - alpha), 9)))

def conformal_quantile(scores, alpha):
    n = len(scores)
    k = conformal_rank(n, alpha)
    return np.inf if k > n else float(np.partition(scores, k - 1)[k - 1])

def mondrian_quantiles(scores, groups, n_groups, alpha):
    """Array of n_groups conformal quantiles, each from the scores of its own group."""
    # >>> SOLUTION
    return np.array([conformal_quantile(scores[groups == g], alpha) for g in range(n_groups)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(2121)
R1, N_CAL, N_TEST = 2000, 500, 500
EDGES = np.array([0.5, 0.8])
hit = {"common": np.zeros(3), "mondrian": np.zeros(3)}
count, widths = np.zeros(3), np.zeros((R1, 4))
for rep in range(R1):
    f_cal, f_test = fly(N_CAL, A_TILT, rng), fly(N_TEST, A_TILT, rng)
    s_cal, s_test = score(f_cal), score(f_test)
    g_cal, g_test = np.digitize(f_cal["e"], EDGES), np.digitize(f_test["e"], EDGES)
    q_common = conformal_quantile(s_cal, ALPHA)
    q_group = mondrian_quantiles(s_cal, g_cal, 3, ALPHA)
    count += np.bincount(g_test, minlength=3)
    hit["common"] += np.bincount(g_test, weights=s_test <= q_common, minlength=3)
    hit["mondrian"] += np.bincount(g_test, weights=s_test <= q_group[g_test], minlength=3)
    widths[rep] = [q_common, *q_group]
results["a1"] = dict(share=(count / count.sum()).tolist(), common=(hit["common"] / count).tolist(), mondrian=(hit["mondrian"] / count).tolist(),
                     common_all=float(hit["common"].sum() / count.sum()), mondrian_all=float(hit["mondrian"].sum() / count.sum()),
                     q_common=float(np.median(widths[:, 0])), q_group=np.median(widths[:, 1:], axis=0).tolist())
a1 = results["a1"]
print(f"{'group':>12s} {'share':>7s} {'common q':>9s} {'Mondrian':>9s} {'half-width':>11s}")
for g, name in enumerate(("e < 0.5", "0.5 to 0.8", "e > 0.8")):
    print(f"{name:>12s} {a1['share'][g]:7.3f} {a1['common'][g]:9.3f} {a1['mondrian'][g]:9.3f} {a1['q_group'][g]:11.3f}")
print(f"{'all':>12s} {1:7.3f} {a1['common_all']:9.3f} {a1['mondrian_all']:9.3f}   (common half-width {a1['q_common']:.3f})")

results["a1"]["bins"] = {}
print(f"\n{'bins':>5s} {'coverage':>9s} {'whole line':>11s} {'median finite half-width':>25s}")
for G in (1, 3, 10, 30, 100):
    edges = np.linspace(E_LO, E_HI, G + 1)[1:-1]
    cov, inf_share, hw = [], [], []
    for rep in range(300):
        f_cal, f_test = fly(N_CAL, A_TILT, rng), fly(N_TEST, A_TILT, rng)
        # >>> SOLUTION
        q = mondrian_quantiles(score(f_cal), np.digitize(f_cal["e"], edges), G, ALPHA)[np.digitize(f_test["e"], edges)]
        # === STUB
        #| q = ...   # TODO: the half-width of each test patch with groups given by the bins of e
        # <<< END
        cov.append(np.mean(score(f_test) <= q)); inf_share.append(np.mean(np.isinf(q))); hw.append(q[np.isfinite(q)])
    hw = np.concatenate(hw)
    results["a1"]["bins"][str(G)] = dict(coverage=float(np.mean(cov)), infinite=float(np.mean(inf_share)), half_width=float(np.median(hw)) if len(hw) else None)
    b_ = results["a1"]["bins"][str(G)]
    print(f"{G:5d} {b_['coverage']:9.3f} {b_['infinite']:11.3f} {b_['half_width'] if b_['half_width'] is not None else float('nan'):25.3f}")

# %% [markdown]
# **Stop and explain.** (a) Where were the misses of the common quantile, and what did Mondrian do with the widths? (b) Coverage is valid for every number of bins. What happens to the intervals, and which theorem of the notes is this the finite-sample face of?

# %% [markdown] solution
# **Answer.** (a) In the dark patches, 15 % of the flight, whose noise is the largest: the common quantile covers 77 % of them, and 94 % of the brightest. Mondrian widens the interval of the dark group from 0.37 to 0.53 and narrows that of the bright group to 0.32, and each group is covered at 90 % or slightly more (the dark group has about 73 calibration patches, so the rounding of the rank costs up to $1/(n_g + 1)$). (b) With more bins, more of them hold fewer than nine calibration patches and return the whole line: about 13 % of the test patches at 30 bins and 64 % at 100. This is the impossibility result at work: as the groups shrink to points, a procedure that stays valid for every distribution has to return intervals of infinite length. Three to ten bins are useful here because the noise changes slowly with $e$, and that is knowledge about the distribution, not a consequence of the theorem.

# %% [markdown]
# ## A2. Shift with a known likelihood ratio
#
# Calibrate on flight 1, test on flight 2. By Result 3 of the notes the quantile for a test patch with weight $w_{n+1} = w(e_{n+1})$ is the $(1-\alpha)$ quantile of
# $\sum_{i \le n} p_i\,\delta_{S_i} + p_{n+1}\,\delta_{+\infty}$ with $p_i = w_i / \sum_{j \le n+1} w_j$.
#
# 1. Write `weighted_quantiles` for many test patches at once: sort the calibration scores, accumulate their weights to $W_1 \le \dots \le W_n$, and find for each test patch the smallest $k$ with $W_k \ge (1-\alpha)(W_n + w_{n+1})$; $+\infty$ if there is none. With all weights equal it must return the quantile of Week 2.11.
# 2. Write `ess`, the effective sample size $(\sum w_i)^2/\sum w_i^2$.
# 3. Compare the coverage on flight 2 without and with weights, for $n = 20, 50, 200, 1000$. Record the share of infinite intervals, and the mean of $\max_i p_i$, which bounds the excess coverage.

# %%
def weighted_quantiles(s_cal, w_cal, w_test, alpha):
    """Weighted conformal quantile for each test weight; +inf where the finite scores do not carry enough mass."""
    # >>> SOLUTION
    order = np.argsort(s_cal)
    s_sorted, W = s_cal[order], np.cumsum(w_cal[order])
    need = (1 - alpha) * (W[-1] + np.atleast_1d(w_test)) * (1 - 1e-12)
    return np.append(s_sorted, np.inf)[np.searchsorted(W, need, side="left")]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ess(w):
    """Effective sample size of a set of weights."""
    # >>> SOLUTION
    return float(w.sum() ** 2 / np.sum(w**2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def log_ratio(e, a):
    """log w(e) up to a constant, for flight 1 with tilt +a and flight 2 with tilt -a."""
    return -2 * a * e

rng = np.random.default_rng(2122)
s_ = rng.random(57)
assert weighted_quantiles(s_, np.ones(57), np.ones(1), ALPHA)[0] == conformal_quantile(s_, ALPHA), "equal weights must give split conformal"

results["a2"] = dict(n={})
print(f"{'n':>5s} {'unweighted':>11s} {'weighted':>9s} {'infinite':>9s} {'1-a+E max p':>12s} {'ESS':>7s} {'median half-width (plain, weighted)':>37s}")
for n, reps in ((20, 20_000), (50, 8000), (200, 3000), (1000, 1500)):
    m_ = 100
    rows = np.zeros((reps, 5)); med = np.zeros((reps, 2))
    for rep in range(reps):
        f_cal, f_test = fly(n, +A_TILT, rng), fly(m_, -A_TILT, rng)
        w_cal, w_test = np.exp(log_ratio(f_cal["e"], A_TILT)), np.exp(log_ratio(f_test["e"], A_TILT))
        s_cal, s_test = score(f_cal), score(f_test)
        q0, qw = conformal_quantile(s_cal, ALPHA), weighted_quantiles(s_cal, w_cal, w_test, ALPHA)
        rows[rep] = [np.mean(s_test <= q0), np.mean(s_test <= qw), np.mean(np.isinf(qw)),
                     np.mean(np.maximum(w_cal.max(), w_test) / (w_cal.sum() + w_test)), ess(w_cal)]
        med[rep] = [q0, np.median(qw)]
    mean, se = rows.mean(axis=0), rows.std(axis=0) / np.sqrt(reps)
    results["a2"]["n"][str(n)] = dict(unweighted=mean[0], weighted=mean[1], se=se[1], infinite=mean[2], max_p=mean[3], ess=mean[4],
                                      half_width=float(np.median(med[:, 0])), half_width_w=float(np.median(med[:, 1])) if np.isfinite(np.median(med[:, 1])) else None)
    r_ = results["a2"]["n"][str(n)]
    print(f"{n:5d} {mean[0]:11.3f} {mean[1]:9.3f} {mean[2]:9.3f} {1 - ALPHA + mean[3]:12.3f} {mean[4]:7.1f} {r_['half_width']:20.3f} {np.median(med[:, 1]):16.3f}")

# %% [markdown]
# **The price: effective sample size.** One calibration set gives one coverage, and with equal weights its standard deviation is close to $\sqrt{\alpha(1-\alpha)/n}$ (Week 2.11). Repeat for $n = 500$ with tilts $a = 0, 1, 2, 3, 4$ and record: the analytic fraction $n_\text{eff}/n = (\mathbb E_1 w)^2/\mathbb E_1 w^2$, the observed one, the mean coverage and its standard deviation over calibration sets, against $\sqrt{\alpha(1-\alpha)/n_\text{eff}}$. A large test set per calibration keeps the test scatter small; its variance is subtracted.

# %%
def ess_fraction(a):
    """(E_1 w)^2 / E_1 w^2 for the exponential tilts: closed form."""
    if a == 0:
        return 1.0
    I = lambda c: (np.exp(c * E_HI) - np.exp(c * E_LO)) / c if c != 0 else E_HI - E_LO   # integral of exp(c e)
    return float(I(-a) ** 2 / (I(a) * I(-3 * a)))

rng = np.random.default_rng(2123)
results["a2"]["tilt"] = {}
print(f"{'a':>3s} {'n_eff/n theory':>15s} {'observed':>9s} {'plain cov':>10s} {'weighted':>9s} {'sd':>7s} {'sqrt(a(1-a)/n_eff)':>19s} {'infinite':>9s}")
for a in (0, 1, 2, 3, 4):
    reps, m_ = 1000, 2000
    cov, plain, obs, inf_ = np.zeros(reps), np.zeros(reps), np.zeros(reps), np.zeros(reps)
    for rep in range(reps):
        f_cal, f_test = fly(500, +a, rng), fly(m_, -a, rng)
        # >>> SOLUTION
        w_cal, w_test = np.exp(log_ratio(f_cal["e"], a)), np.exp(log_ratio(f_test["e"], a))
        qw = weighted_quantiles(score(f_cal), w_cal, w_test, ALPHA)
        # === STUB
        #| w_cal, qw = ...   # TODO: the calibration weights and the weighted quantiles of the test patches
        # <<< END
        cov[rep], plain[rep] = np.mean(score(f_test) <= qw), np.mean(score(f_test) <= conformal_quantile(score(f_cal), ALPHA))
        obs[rep], inf_[rep] = ess(w_cal) / 500, np.mean(np.isinf(qw))
    sd = float(np.sqrt(max(cov.var() - ALPHA * (1 - ALPHA) / m_, 0)))
    th = ess_fraction(a)
    results["a2"]["tilt"][str(a)] = dict(ess_theory=th, ess_obs=float(obs.mean()), plain=float(plain.mean()), weighted=float(cov.mean()), sd=sd,
                                         sd_ess=float(np.sqrt(ALPHA * (1 - ALPHA) / (500 * th))), infinite=float(inf_.mean()))
    r_ = results["a2"]["tilt"][str(a)]
    print(f"{a:3d} {th:15.3f} {r_['ess_obs']:9.3f} {r_['plain']:10.3f} {r_['weighted']:9.3f} {sd:7.4f} {r_['sd_ess']:19.4f} {r_['infinite']:9.3f}")

# %% [markdown]
# **Stop and explain.** (a) Why does weighting widen the intervals here, and for which pair of flights would it narrow them? (b) At $n = 20$ the weighted coverage is well above 90 %. Where does the excess come from? (c) What does the effective sample size tell you, and what does it not?

# %% [markdown] solution
# **Answer.** (a) Flight 2 has many dark patches, which are rare in flight 1. The weights give the few dark calibration patches the importance that dark patches have in flight 2, and their scores are the large ones. Calibrating on the cloudy flight and testing in the clear would narrow the intervals: without weights the coverage would be too high, which wastes width but breaks no promise. (b) From the infinite intervals. A dark test patch carries a weight that exceeds a tenth of the total when the calibration set holds few dark patches, and then the finite scores cannot supply 90 % of the mass: six in ten intervals are the whole line at $n = 20$. The bound $1 - \alpha + \mathbb E\max p_i$ allows it. (c) It says how many equally weighted scores the quantile is worth: 500 patches at $a = 3$ behave like about 124, and the coverage of one calibration scatters about as $\sqrt{\alpha(1-\alpha)/n_\text{eff}}$. The formula treats weight and miss as independent. They are not, because the dark patches have both the large weights and the large scores, so the observed scatter is larger than it says (by 7 to 15 % for $a$ from 2 to 4). It says nothing about whether the weights are right: wrong weights can have an excellent effective sample size, and equal weights always have the best one.

# %% [markdown]
# ## A3. An estimated likelihood ratio
#
# In practice $p_1$ and $p_2$ are unknown, but unlabelled patches of both flights are plentiful. Label the patches of flight 1 with $c = 0$ and those of flight 2 with $c = 1$ and fit a classifier. By Bayes' rule
#
# $$\frac{p_2(x)}{p_1(x)} = \frac{P(c = 1 \mid x)}{P(c = 0 \mid x)}\cdot\frac{P(c = 0)}{P(c = 1)},$$
#
# so the odds are the ratio up to a constant, which the weighted quantile does not need.
#
# 1. Write `fit_logistic`: maximum likelihood by Newton's method, with an intercept and a small ridge on the slopes.
# 2. Estimate the ratio from $m = 50, 200, 2000$ unlabelled patches per flight with $x = e$; the logarithm of the true ratio is linear in $e$, so the model is right.
# 3. Repeat with the wrong covariate, the reflectance, which has the same distribution in both flights.
# 4. For the estimated ratios compute the bound of Result 4 on the coverage that can be lost, $\tfrac12\mathbb E_1|\hat w - w|$, both ratios normalised to mean 1 under flight 1.

# %%
def fit_logistic(X, c, ridge=1e-3, n_iter=25):
    """Coefficients (intercept first) of P(c=1|x) = 1/(1+exp(-b0 - x.b)); X has shape (n, p)."""
    A = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(A.shape[1])
    pen = ridge * np.diag([0.0] + [1.0] * X.shape[1])
    for _ in range(n_iter):
        # >>> SOLUTION
        p = 1 / (1 + np.exp(-A @ b))
        grad = A.T @ (c - p) - pen @ b
        H = (A * (p * (1 - p))[:, None]).T @ A + pen
        step = np.linalg.solve(H, grad)
        # === STUB
        #| step = ...   # TODO: Newton step, (negative Hessian)^{-1} times the gradient of the penalised log-likelihood
        # <<< END
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b

def ratio_from_logistic(b, X):
    return np.exp(X @ b[1:])          # odds, up to the constant exp(b0) and the class sizes

rng = np.random.default_rng(2124)
e_ref = draw_e(200_000, +A_TILT, rng)
w_ref = np.exp(log_ratio(e_ref, A_TILT)); w_ref /= w_ref.mean()
results["a3"] = {}
print(f"{'ratio':>24s} {'coverage':>9s} {'infinite':>9s} {'ESS/n':>7s} {'slope: mean, sd':>17s} {'TV bound':>9s}")
for label, m_un, cov_name in (("known", 0, "e"), ("estimated, m = 50", 50, "e"), ("estimated, m = 200", 200, "e"), ("estimated, m = 2000", 2000, "e"), ("reflectance, m = 2000", 2000, "r")):
    reps = 1000
    rows = np.zeros((reps, 5))
    for rep in range(reps):
        f_cal, f_test = fly(500, +A_TILT, rng), fly(500, -A_TILT, rng)
        if label == "known":
            slope, tv = -2 * A_TILT, 0.0
        else:
            u1, u2 = fly(m_un, +A_TILT, rng), fly(m_un, -A_TILT, rng)
            b = fit_logistic(np.concatenate([u1[cov_name], u2[cov_name]])[:, None], np.repeat([0.0, 1.0], m_un))
            slope = b[1]
            w_hat = np.exp(slope * e_ref[:20_000]) if cov_name == "e" else np.ones(20_000)
            tv = 0.5 * np.mean(np.abs(w_hat / w_hat.mean() - w_ref[:20_000]))
        w_cal, w_test = np.exp(slope * f_cal[cov_name]), np.exp(slope * f_test[cov_name])
        qw = weighted_quantiles(score(f_cal), w_cal, w_test, ALPHA)
        rows[rep] = [np.mean(score(f_test) <= qw), np.mean(np.isinf(qw)), ess(w_cal) / 500, slope, tv]
    mean = rows.mean(axis=0)
    results["a3"][label] = dict(coverage=mean[0], infinite=mean[1], ess=mean[2], slope=mean[3], slope_sd=float(rows[:, 3].std()), tv=mean[4])
    print(f"{label:>24s} {mean[0]:9.3f} {mean[1]:9.3f} {mean[2]:7.3f} {mean[3]:9.2f} {rows[:, 3].std():7.2f} {mean[4]:9.3f}")

# %% [markdown]
# **Stop and explain.** (a) The bound allows a much larger loss than is observed. Why? (b) The weights from the reflectance have an effective sample size of nearly 1 per patch. Is that good news?

# %% [markdown] solution
# **Answer.** (a) The bound is the largest loss over every event, that is over every score; the event that matters here is a smooth one, and errors of the slope in the two directions partly cancel in the average over unlabelled samples. It is a guarantee, not a forecast. Already with 50 unlabelled patches per flight the average coverage is within a percentage point of 90 %, because one slope is all there is to estimate. That depends on the right covariate and the right form of the ratio. (b) No. The classifier found no difference in reflectance because there is none, returned weights close to one, and left the coverage at the unweighted 79 %. A good effective sample size with a shift in an unlooked-at covariate is exactly what a missed shift looks like. The bound for this row is 0.54, the full distance between the flights, but it can be computed here only because the truth is known.

# %% [markdown]
# ## A4. What weighting does not repair
#
# In flight 2 the true band depth now differs from the value used in the retrieval by a relative error $\delta$: another sun angle, or a filter that has shifted. The relation between the radiances and the fluorescence has changed. This is **concept shift**: $P(Y \mid X)$ differs between the flights.
#
# For $\delta = 0, 0.1, 0.2, 0.3, 0.5\,\%$ compare on flight 2:
#
# 1. no weights; the exact illumination ratio;
# 2. a classifier given more: $x = (e, \hat\mu)$, every observable that could betray the change;
# 3. a fresh calibration on 99 labelled patches **of flight 2**.
#
# Also compute the loss allowed by Result 4, the total variation distance between the assumed and the actual joint distribution: given $x = (e, r, Y)$ both predictions are close to normal with the same standard deviation $\sigma$ and means that differ by $b$, so the distance is the mean over flight 2 of $2\Phi(|b|/2\sigma) - 1$, with $b = r E_\text{out}\,d\,\delta/\big(\pi(1-d)\big)$.

# %%
rng = np.random.default_rng(2125)
results["a4"] = {}
print(f"{'depth error':>12s} {'plain':>7s} {'known ratio':>12s} {'(e, mu) ratio':>14s} {'99 new labels':>14s} {'bias, r = 0.4':>14s} {'bound 0.9 - TV':>15s}")
for delta in (0.0, 0.001, 0.002, 0.003, 0.005):
    reps = 600
    rows = np.zeros((reps, 4))
    for rep in range(reps):
        f_cal = fly(500, +A_TILT, rng)
        f_test, f_new = fly(500, -A_TILT, rng, delta), fly(99, -A_TILT, rng, delta)
        u1, u2 = fly(1000, +A_TILT, rng), fly(1000, -A_TILT, rng, delta)
        s_cal, s_test = score(f_cal), score(f_test)
        q0 = conformal_quantile(s_cal, ALPHA)
        # >>> SOLUTION
        q_known = weighted_quantiles(s_cal, np.exp(log_ratio(f_cal["e"], A_TILT)), np.exp(log_ratio(f_test["e"], A_TILT)), ALPHA)
        feats = lambda f: np.column_stack([f["e"], f["mu"]])
        b = fit_logistic(np.vstack([feats(u1), feats(u2)]), np.repeat([0.0, 1.0], 1000))
        q_full = weighted_quantiles(s_cal, ratio_from_logistic(b, feats(f_cal)), ratio_from_logistic(b, feats(f_test)), ALPHA)
        q_new = conformal_quantile(score(f_new), ALPHA)
        # === STUB
        #| q_known, q_full, q_new = ...   # TODO: exact ratio in e; classifier on (e, mu); split conformal on f_new
        # <<< END
        rows[rep] = [np.mean(s_test <= q) for q in (q0, q_known, q_full, q_new)]
    f = fly(100_000, -A_TILT, rng, delta)
    bias = f["r"] * scene.E_out * D0 * delta / (np.pi * (1 - D0))
    tv = float(np.mean(2 * stats.norm.cdf(bias / (2 * sigma_mu(f["e"], f["r"], f["y"]))) - 1))
    mean = rows.mean(axis=0)
    results["a4"][f"{100 * delta:.1f}"] = dict(plain=mean[0], known=mean[1], full=mean[2], new=mean[3], bias=float(0.4 * scene.E_out * D0 * delta / (np.pi * (1 - D0))), tv=tv)
    print(f"{100 * delta:10.1f} % {mean[0]:7.3f} {mean[1]:12.3f} {mean[2]:14.3f} {mean[3]:14.3f} {results['a4'][f'{100 * delta:.1f}']['bias']:14.3f} {0.9 - tv:15.3f}")

# %% [markdown]
# **Stop and explain.** (a) Why does the classifier with more features help so little, although it sees a change in $\hat\mu$? (b) What does the repair that works have that the others lack?

# %% [markdown] solution
# **Answer.** (a) The weights can only change how often each kind of calibration patch counts. With the band depth wrong, a patch of flight 2 with a given $(e, \hat\mu)$ has a label lower by the bias than any typical calibration patch with the same $(e, \hat\mu)$; no reweighting of flight 1 produces such pairs. Seeing that $\hat\mu$ has moved, the classifier prefers calibration patches with large $\hat\mu$, as if the fluorescence had risen. It explains the change as covariate shift, because that is all it can express. The few points it gains (77 % against 74 % at $\delta = 0.3\,\%$) come from patches whose $\hat\mu$ is large through noise, which have larger scores; they are not a repair. (b) Labels from flight 2. With 99 of them the intervals are valid again, and wider, since they now contain the bias; the better repair is to find the bias and remove it (a reference panel, Week 1.7). An error of 0.3 % in the band depth, a little over half a degree of sun angle near 30° zenith (Week 1.8), takes the coverage from 90 % to about three quarters, with exact weights and nothing in the unlabelled data that proves it.

# %% [markdown]
# ## A5. Adaptive conformal inference on a drifting series
#
# A camera looks at a non-fluorescent reference panel ($r = 0.5$) at regular intervals. The truth is known at every step, $Y_t = 0$, so the score $S_t = |\hat F_t/e_t|$ is available after each prediction. The series (teaching values): 1000 steps stationary; 1000 steps in which the sun moves by 1° near a zenith angle of 30°, which changes the true band depth by $-0.54\,\%$ (Week 1.8) while the retrieval keeps the old one; 500 steps under cloud ($e = 0.3$); 1500 steps clear again with the band depth still off. The first 500 steps are for calibration only.
#
# Adaptive conformal inference (ACI) predicts at step $t$ with the level $\alpha_t$ and then updates
#
# $$\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t), \qquad \mathrm{err}_t = \mathbf 1\{S_t > \hat q_t\},$$
#
# with $\hat q_t$ the conformal quantile at level $\alpha_t$ of the last 200 scores; $\alpha_t \le 0$ gives the whole line and $\alpha_t \ge 1$ the empty set.
#
# 1. Write `aci`.
# 2. Compare: a static quantile from the first 500 steps; the moving window alone ($\gamma = 0$); ACI with $\gamma = 0.005, 0.02, 0.1$. Report coverage over the 3500 steps, the lowest coverage over any 200 consecutive steps, the median half-width and the share of infinite intervals.
# 3. Check the bound of Result 5, $|\overline{\mathrm{err}} - \alpha| \le \big(\max(\alpha_1, 1 - \alpha_1) + \gamma\big)/(T\gamma)$.
# 4. An **adversary** who sees $\hat q_t$ before choosing $S_t$: whenever the interval is finite, the outcome falls outside. Run ACI with $\gamma = 0.02$ against it for 3500 steps.

# %%
def quantile_at_level(window, a):
    """Conformal quantile at level a; whole line (+inf) for a <= 0, empty set (-inf) for a >= 1."""
    n = len(window)
    k = int(np.ceil(np.round((n + 1) * (1 - a), 9)))
    if k > n:
        return np.inf
    if k < 1:
        return -np.inf
    return np.partition(window, k - 1)[k - 1]

def aci(s, t0, alpha, gamma, window=200, adversary=False):
    """Run ACI on the scores s from step t0 on. Returns (half-widths, errors, levels) for the steps t0, ..., len(s) - 1."""
    s = s.copy()
    a_t, q, err, level = alpha, [], [], []
    for t in range(t0, len(s)):
        q_t = quantile_at_level(s[t - window:t], a_t)
        if adversary:
            s[t] = q_t + 1e-3 if np.isfinite(q_t) else s[t]
        # >>> SOLUTION
        err_t = float(s[t] > q_t)
        q.append(q_t); err.append(err_t); level.append(a_t)
        a_t = a_t + gamma * (alpha - err_t)
        # === STUB
        #| raise NotImplementedError("TODO: err_t, the three appends, and the update of a_t")
        # <<< END
    return np.array(q), np.array(err), np.array(level)

def panel_series(rng, drift=True):
    """Scores of a non-fluorescent panel, r = 0.5, over 4000 steps."""
    T = 4000
    t = np.arange(T)
    dd = -0.0054 * np.clip((t - 1000) / 1000, 0, 1) if drift else np.zeros(T)
    e = np.where((t >= 2000) & (t < 2500), 0.3, 1.0) if drift else np.ones(T)
    E_out, E_in = e * scene.E_out, e * scene.E_out * D0 * (1 + dd)
    return np.abs(fld(patch_radiance(0.5 * E_in / np.pi, rng), patch_radiance(0.5 * E_out / np.pi, rng), D0, 1.0) / e)

T0, W = 500, 200
def rolling_min(err, w=200):
    c = np.cumsum(np.insert(err, 0, 0.0))
    return float(1 - np.max(c[w:] - c[:-w]) / w)

rng = np.random.default_rng(2126)
s_series = panel_series(rng)
T_run = len(s_series) - T0
q_static = conformal_quantile(s_series[:T0], ALPHA)
runs = {"static": (np.full(T_run, q_static), (s_series[T0:] > q_static).astype(float), np.full(T_run, ALPHA))}
for g in (0.0, 0.005, 0.02, 0.1):
    runs[f"gamma={g}"] = aci(s_series, T0, ALPHA, g)
results["a5"] = {}
print(f"{'method':>12s} {'coverage':>9s} {'lowest over 200':>16s} {'median half-width':>18s} {'infinite':>9s} {'|err - a|':>10s} {'bound':>7s}")
for name, (q, err, level) in runs.items():
    g = float(name.split("=")[1]) if "=" in name else 0.0
    bound = (max(ALPHA, 1 - ALPHA) + g) / (T_run * g) if g > 0 else None
    results["a5"][name] = dict(coverage=float(1 - err.mean()), worst=rolling_min(err), half_width=float(np.median(q)), infinite=float(np.mean(np.isinf(q) & (q > 0))),
                               gap=float(abs(err.mean() - ALPHA)), bound=bound, level_min=float(level.min()), level_max=float(level.max()))
    r_ = results["a5"][name]
    print(f"{name:>12s} {r_['coverage']:9.3f} {r_['worst']:16.3f} {r_['half_width']:18.3f} {r_['infinite']:9.3f} {r_['gap']:10.5f} {bound if bound else float('nan'):7.4f}")

q_adv, err_adv, lev_adv = aci(s_series, T0, ALPHA, 0.02, adversary=True)
q_adv0, err_adv0, _ = aci(s_series, T0, ALPHA, 0.0, adversary=True)
results["a5"]["adversary"] = dict(coverage=float(1 - err_adv.mean()), infinite=float(np.mean(np.isposinf(q_adv))), coverage_window=float(1 - err_adv0.mean()),
                                  gap=float(abs(err_adv.mean() - ALPHA)), bound=(0.9 + 0.02) / (T_run * 0.02))
ad = results["a5"]["adversary"]
print(f"\nadversary: ACI coverage {ad['coverage']:.3f}, infinite intervals {ad['infinite']:.3f}; the moving window alone covers {ad['coverage_window']:.3f}")

# the price on a stationary series
results["a5"]["stationary"] = {}
for g in (0.0, 0.005, 0.02, 0.1):
    cov_, sdq, inf_ = [], [], []
    for rep in range(5):
        q, err, level = aci(panel_series(np.random.default_rng(900 + rep), drift=False), T0, ALPHA, g)
        cov_.append(1 - err.mean()); inf_.append(np.mean(np.isposinf(q))); sdq.append(np.std(q[np.isfinite(q)]) / np.median(q))
    results["a5"]["stationary"][str(g)] = dict(coverage=float(np.mean(cov_)), infinite=float(np.mean(inf_)), rel_sd_width=float(np.mean(sdq)))
    print(f"stationary series, gamma = {g:5.3f}: coverage {np.mean(cov_):.3f}, infinite {np.mean(inf_):.3f}, relative scatter of the half-width {np.mean(sdq):.3f}")

fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
tt = np.arange(T0, len(s_series))
ax[0].plot(tt, s_series[T0:], ".", ms=2, color="0.7", label="score")
for name, col in (("static", "k"), ("gamma=0.0", "C0"), ("gamma=0.02", "C3")):
    q = runs[name][0]
    ax[0].plot(tt, np.where(np.isfinite(q), q, np.nan), color=col, lw=1, label=name)
    c = np.cumsum(np.insert(runs[name][1], 0, 0.0))
    ax[1].plot(tt[W - 1:], 1 - (c[W:] - c[:-W]) / W, color=col, lw=1)
ax[0].set_ylabel("half-width"); ax[0].legend(fontsize=8, ncol=4); ax[1].axhline(0.9, color="0.5", lw=0.8)
ax[1].set_ylabel("coverage, last 200"); ax[1].set_xlabel("step"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) Against the adversary ACI covers 90 % of the time. How, and what is that coverage worth? (b) What does a large $\gamma$ buy and cost? (c) Could ACI run on your flights?

# %% [markdown] solution
# **Answer.** (a) By returning the whole line nine times out of ten: every finite interval misses, $\alpha_t$ falls below $1/201$, the quantile of 200 scores becomes infinite, and it stays so until the accumulated credit brings back a finite interval. The long-run statement holds for every sequence because it is a statement about the controller, not about the data; it says nothing about the usefulness of any one interval. (b) A fast response: the lowest coverage over 200 steps rises from 0.79 for the window alone to 0.87 for $\gamma = 0.02$ and 0.89 for $\gamma = 0.1$. The cost is an unsteady interval: on a stationary series the half-width scatters by 6 % with the window alone and by 12 % at $\gamma = 0.02$, and at $\gamma = 0.1$ it scatters by 22 % and 7 % of the intervals are infinite. (c) Only where the truth arrives after each prediction. A panel in the field of view provides it for the panel's own pixels; the canopy's fluorescence is never revealed, and applying the panel's $\alpha_t$ or $\hat q_t$ to the canopy assumes that the two share their errors.

# %% [markdown]
# ## Part B — Shift between your own flights, with injected fluorescence
#
# **Own data, about 1.5 h.** There is no true fluorescence for your frames. As in the injection lab of Week 3.1 (you do not need to have done it), a labelled test is made by adding a **known** signal $\iota$ to the raw frames of both bands:
#
# - Each frame is cut into blocks of $4 \times 4$ pixels. The eight pixels of one colour of a checkerboard receive the injection $\iota_b \sim U(0, 3)$, the other eight do not.
# - The estimate is the difference of the two mean retrieved fluorescences, $z_b$. The unknown natural fluorescence of the block cancels to the extent that the scene is smooth over four pixels. The score is $|z_b - \iota_b|$.
#
# Two comparisons:
#
# 1. **Designed shift.** From the first flight, the first half of the frames becomes a "clear" flight and the second half a "cloudy" one: each block is darkened to a relative illumination $e_b$ drawn from $p_1$ or $p_2$ of Part A. A photon signal is darkened correctly by scaling it and adding the noise that scaling removed: $S \to eS + \mathcal N\big(0,\ K e(1-e)S + \sigma_r^2(1 - e^2)\big)$ has variance $KeS + \sigma_r^2$. The ratio is known by design and can also be estimated from the brightness of the blocks.
# 2. **Your real pair.** Calibrate on the first flight of the manifest and test on the second, without darkening. If there is only one flight, its first and second halves are used and the result says so.
#
# **Assumed**, and flagged in the results: the gain and read noise of your camera (replace the Week 1.5 values), and the default band depth if the manifest has no irradiances. Calibration coefficients come from your calibration levels.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
K_GAIN, READ_NOISE, FULL_SCALE, BLOCK = 0.5, 4.0, 65535.0, 4      # gain, read noise: ASSUMED, replace with yours
manifest = data.load_manifest()
levels = data.load_calibration()
dark, coef_cal, t_cal = {}, {}, {}
for c in ("in", "out"):
    lv = [l for l in levels if l.camera == c]
    dark[c] = float(lv[0].dark_level())
    coef_cal[c] = float(sum(l.radiance_ref for l in lv) / sum(l.roi_means().mean() - l.dark_level() for l in lv))
    t_cal[c] = lv[0].exposure_s

def load_flight(entry, max_frames=12):
    """Raw frames cut to whole blocks, radiance coefficients at the flight's exposure, band depth."""
    fr = data.load_flight_frames(entry["name"])
    n = min(len(fr["in"]), len(fr["out"]), max_frames)
    ny, nx = (s // BLOCK * BLOCK for s in fr["in"].shape[-2:])
    irr = entry.get("irradiance")
    coef = {c: coef_cal[c] * (t_cal[c] / entry["exposure_s"] if t_cal[c] and entry.get("exposure_s") else 1.0) for c in ("in", "out")}
    return dict(name=entry["name"], raw={c: np.asarray(fr[c][:n, :ny, :nx], float) for c in ("in", "out")}, coef=coef,
                d=irr["E_in"] / irr["E_out"] if irr else D0, d_assumed=irr is None)

def darken(dn, e, c, rng):
    """Raw frame as it would look at relative illumination e (array of the same shape); e = 1 changes nothing."""
    # >>> SOLUTION
    S = np.clip(dn - dark[c], 0, None)
    return dark[c] + e * (dn - dark[c]) + np.sqrt(K_GAIN * e * (1 - e) * S + READ_NOISE**2 * (1 - e**2)) * rng.standard_normal(dn.shape)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def block_mean(a, mask):
    n, ny, nx = a.shape
    shape = (n, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    m = np.broadcast_to(mask, a.shape)
    return (a * m).reshape(shape).sum(axis=(2, 4)) / m.reshape(shape).sum(axis=(2, 4))

def injection(flight, rng, tilt=None, frames=slice(None), depth_error=0.0):
    """Inject and retrieve. tilt: illumination density exp(tilt e), or None for no darkening. Values per block."""
    raw = {c: flight["raw"][c][frames] for c in ("in", "out")}
    n, ny, nx = raw["in"].shape
    checker = np.add.outer(np.arange(ny), np.arange(nx)) % 2 == 0
    up = lambda b: np.repeat(np.repeat(b, BLOCK, axis=1), BLOCK, axis=2)
    shape_b = (n, ny // BLOCK, nx // BLOCK)
    e_b = np.ones(shape_b) if tilt is None else draw_e(shape_b, tilt, rng)
    iota_b = rng.uniform(0, 3, shape_b)
    L = {}
    for c in ("in", "out"):
        dn = raw[c] if tilt is None else darken(raw[c], up(e_b), c, rng)
        add = up(e_b * iota_b) * checker / flight["coef"][c]
        dn = np.clip(np.round(dn + add + np.sqrt(K_GAIN * add) * rng.standard_normal(dn.shape)), 0, FULL_SCALE)
        L[c] = flight["coef"][c] * (dn - dark[c])
    d = flight["d"] * (1 + depth_error)
    F_hat = (L["in"] - d * L["out"]) / (1 - d) / up(e_b)
    z_b = block_mean(F_hat, checker) - block_mean(F_hat, ~checker)
    return dict(e=e_b.ravel(), iota=iota_b.ravel(), z=z_b.ravel(), s=np.abs(z_b - iota_b).ravel(), bright=block_mean(L["out"], ~checker).ravel(), F_mean=float(F_hat[:, ~checker].mean()),
                F_block=block_mean(F_hat, ~checker))

flights = [load_flight(f) for f in manifest["flights"][:2]]
fl = flights[0]
n_fr = len(fl["raw"]["in"])
half = (slice(0, n_fr // 2), slice(n_fr // 2, n_fr)) if n_fr >= 2 else (slice(None), slice(None))
own = dict(standin=data.using_standin(), flights=[f["name"] for f in flights], noise_assumed=True, d_assumed=bool(fl["d_assumed"]), n_frames=int(n_fr))

def estimated_weights(b_cal, b_test):
    """Density ratio of the block brightness from a logistic classifier, for calibration and test blocks."""
    m, sd = b_cal.mean(), b_cal.std() + 1e-12
    x1, x2 = ((b_cal - m) / sd)[:, None], ((b_test - m) / sd)[:, None]
    b = fit_logistic(np.vstack([x1, x2]), np.repeat([0.0, 1.0], [len(x1), len(x2)]), ridge=1.0)
    return ratio_from_logistic(b, x1), ratio_from_logistic(b, x2)

reps = 20
rows, n_blocks = np.zeros((reps, 7)), 0
for rep in range(reps):
    rng_b = np.random.default_rng(3000 + rep)
    c_, t_ = injection(fl, rng_b, +A_TILT, half[0]), injection(fl, rng_b, -A_TILT, half[1])
    n_blocks = len(c_["s"])
    w_known = np.exp(log_ratio(c_["e"], A_TILT)), np.exp(log_ratio(t_["e"], A_TILT))
    w_est = estimated_weights(c_["bright"], t_["bright"])
    g_c, g_t = np.digitize(c_["e"], EDGES), np.digitize(t_["e"], EDGES)
    q0 = conformal_quantile(c_["s"], ALPHA)
    rows[rep] = [np.mean(t_["s"] <= q0), np.mean(t_["s"] <= weighted_quantiles(c_["s"], *w_known, ALPHA)), np.mean(t_["s"] <= weighted_quantiles(c_["s"], *w_est, ALPHA)),
                 np.mean(t_["s"] <= mondrian_quantiles(c_["s"], g_c, 3, ALPHA)[g_t]), ess(w_known[0]) / n_blocks, ess(w_est[0]) / n_blocks, np.mean(c_["s"][g_c == 2] <= q0)]
own["designed"] = dict(zip(("plain", "known", "estimated", "mondrian", "ess_known", "ess_est", "bright_cal"), rows.mean(axis=0).tolist()), n_blocks=int(n_blocks), sd=rows.std(axis=0).tolist())
de = own["designed"]
print(f"flight {fl['name']}: {n_fr} frames, {n_blocks} blocks per half; band depth {fl['d']:.3f}{' (ASSUMED)' if fl['d_assumed'] else ''}; gain and read noise ASSUMED")
print(f"designed shift, coverage of the injected amount (mean of {reps} injections):")
print("  (the estimated ratio is fitted on the same blocks it weights: one slope from many blocks, a small departure from Result 4)")
print(f"  plain {de['plain']:.3f} | known ratio {de['known']:.3f} (ESS/n {de['ess_known']:.2f}) | ratio from brightness {de['estimated']:.3f} (ESS/n {de['ess_est']:.2f}) | three illumination groups {de['mondrian']:.3f}")

# %% [markdown]
# **Your real pair, and what the injection cannot see.** Calibrate on the first flight, test on the second. Then repeat the test with the band depth of the second flight deliberately 1 % too large, and compare the coverage of the injected amount with the change of the mean retrieved fluorescence. On the stand-in the true fluorescence is known as well, so the intervals can be tried on it.

# %%
if len(flights) == 2:
    f_a, f_b, sl_a, sl_b = flights[0], flights[1], slice(None), slice(None)
else:
    f_a, f_b, sl_a, sl_b = fl, fl, half[0], half[1]
own["pair"] = dict(same_flight=len(flights) < 2)
rows = np.zeros((reps, 6))
for rep in range(reps):
    rng_b = np.random.default_rng(4000 + rep)
    c_, t_ = injection(f_a, rng_b, None, sl_a), injection(f_b, rng_b, None, sl_b)
    # >>> SOLUTION
    w = estimated_weights(c_["bright"], t_["bright"])
    q0, qw = conformal_quantile(c_["s"], ALPHA), weighted_quantiles(c_["s"], *w, ALPHA)
    wrong = injection(f_b, np.random.default_rng(5000 + rep), None, sl_b, depth_error=0.01)
    # === STUB
    #| w, q0, qw, wrong = ...   # TODO: weights from the brightness; plain and weighted quantiles; injection(f_b, ..., depth_error=0.01)
    # <<< END
    rows[rep] = [np.mean(t_["s"] <= q0), np.mean(t_["s"] <= qw), ess(w[0]) / len(w[0]), np.mean(wrong["s"] <= q0), wrong["F_mean"] - t_["F_mean"], q0]
own["pair"].update(dict(zip(("plain", "weighted", "ess", "plain_wrong_depth", "F_change", "q"), rows.mean(axis=0).tolist())))
pa = own["pair"]
print(f"calibrated on {f_a['name']}, tested on {f_b['name']}{' (two halves of one flight)' if pa['same_flight'] else ''}")
print(f"  coverage of the injected amount: plain {pa['plain']:.3f}, weighted by brightness {pa['weighted']:.3f} (ESS/n {pa['ess']:.2f}); half-width {pa['q']:.3f}")
print(f"  band depth of the test flight 1 % too large: coverage {pa['plain_wrong_depth']:.3f}, mean retrieved fluorescence changes by {pa['F_change']:+.2f}")
truth = [data.data_root() / f["name"] / "truth_fluorescence.npy" for f in flights]
if own["standin"] and all(p.exists() for p in truth):
    own["truth"] = {}
    for f, p in zip(flights, truth):
        t_ = injection(f, np.random.default_rng(1))
        ny, nx = f["raw"]["in"].shape[-2:]
        y_b = block_mean(np.load(p)[None, :ny, :nx], np.ones((ny, nx), bool))
        err = t_["F_block"] - y_b
        own["truth"][f["name"]] = dict(coverage=float(np.mean(np.abs(err) <= pa["q"])), bias=float(err.mean()), sd=float(err.std()))
        print(f"  stand-in truth, {f['name']}: the same half-width covers the TRUE fluorescence of {own['truth'][f['name']]['coverage']:.3f} of the blocks (mean error {err.mean():+.2f})")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Which covariates differ between your flights (sun angle, cloud, height, view angle, crop, growth stage)? For which of them would you expect the relation between radiances and fluorescence to be unchanged?
# - Is there overlap? Name the conditions of your next campaign that no past flight contains.
# - Replace the three illumination groups by a crop map or by bare soil, shaded and sunlit canopy. How many labelled blocks does the smallest group have?
# - Write down which errors of your processing chain the injection test would reveal, and which it would pass.

# %% [markdown] solution
# **Pointers.** The designed shift behaves as in Part A: plain calibration falls short, and weighting by the known ratio or by the brightness restores the coverage at an effective sample size of roughly a quarter of the blocks. Three illumination groups recover most of it, 88 %, without any ratio; the rest is missing because the illumination has shifted within each group as well. Brightness works as the covariate here because the stand-in scene varies little. On a real scene a dark block can be dark soil in full sun or bright canopy under cloud, and the two have different noise in the normalised fluorescence; then the ratio needs the irradiance as well.
#
# What injected labels **can** validate: that the intervals cover an amount of signal *added* to your frames, hence the noise at block scale and everything between raw frame and retrieval that acts on added signal, in the conditions of each flight; whether a shift in brightness changes that noise, and whether weighting repairs it. What they **cannot** validate: anything that acts on the scene's own light. The injected amount passes as $(\iota - \hat d\,\iota)/(1 - \hat d) = \iota$ for every $\hat d$, and a wrong calibration coefficient cancels because it is used to inject and to retrieve. With the band depth 1 % too large the coverage of the injected amount does not move while the mean fluorescence falls by about one unit. The stand-in's second flight shows the same thing without any help: its band depth varies over the field of view and lies below the single value in the manifest, so the injection test passes at 90 % while the same half-width covers the true fluorescence of 5 % of the blocks. On the first flight, whose band depth is right, it covers 98 %. The injection test returned the same number for both. A concept shift between flights is invisible to injected labels. To see it you need labels that respond to it: a reference panel in each flight (Weeks 1.7 and 1.8), or an independent measurement of the canopy (Week 2.14).

# %% [markdown]
# ## Save the results

# %%
save_results(results)
