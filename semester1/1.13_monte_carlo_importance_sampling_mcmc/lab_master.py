# %% [markdown]
# # Lab 1.13 — Monte Carlo, importance sampling, MCMC
#
# **Practice, 5 h.** Part A, from scratch in numpy: the error of plain Monte Carlo and a rare event; importance sampling, its effective sample size and its two failures; random-walk Metropolis with R-hat and effective sample size written by hand and checked against ArviZ; Hamiltonian Monte Carlo on a banana-shaped target, with the leapfrog integrator tested for reversibility and volume preservation. Then the library: the retrieval posterior and the eight calibration sessions of Week 1.10 in NumPyro. Part B: the same hierarchical model on your own calibration levels.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.13` marks it.
#
# Everything here is a teaching model: the scene is the synthetic default scene of the course, the banana is an artificial target with known moments, and the eight session values are invented numbers with the uncertainties of Week 1.10.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import arviz as az

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

warnings.filterwarnings("ignore", category=RuntimeWarning)     # overflow inside deliberately unstable trajectories
rng = np.random.default_rng(113)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Plain Monte Carlo, its error, and a rare event (30 min)
#
# The default scene: $L_\text{in} = 62.62$, $L_\text{out} = 154.29$, $d = 0.40$, $F = 1.5$. Each radiance carries an independent relative error of 0.3 %; the band depth is taken as known. Then the retrieved value is linear in two standard normal variables $z$,
#
# $$\hat F = \frac{L_\text{in}(1 + u z_1) - d\,L_\text{out}(1 + u z_2)}{1 - d} = F + \mathbf c^\top\mathbf z, \qquad \mathbf c = \frac{u}{1 - d}\,(L_\text{in},\ -d\,L_\text{out}),$$
#
# so every probability below has an exact value to compare with. The event of interest: **the retrieval returns a negative fluorescence**, $\hat F < 0$. It lies $\beta = F/\lVert\mathbf c\rVert$ standard deviations out.
#
# 1. Implement `mc_estimate`: the Monte Carlo estimate of $\mathbb E[h]$ and its standard error from the sample itself.
# 2. For the common event $\hat F < 1$: the standard deviation of the estimate over 400 repetitions at $N = 100, 1600, 25\,600$, and the slope of its logarithm against $\log N$.
# 3. For the rare event $\hat F < 0$ with $N = 10^4$: the relative standard deviation of the estimate over 2000 repetitions, and the fraction of repetitions that return exactly zero.

# %%
scene = Scene()
L_IN, L_OUT = scene.radiances()
D_TRUE, F_TRUE = scene.depth, scene.F
U_REL = 0.003
C_SENS = U_REL * np.array([L_IN, -D_TRUE * L_OUT]) / (1 - D_TRUE)      # dF/dz
U_F = float(np.linalg.norm(C_SENS))
BETA = F_TRUE / U_F
P_RARE = float(stats.norm.cdf(-BETA))
P_COMMON = float(stats.norm.cdf((1.0 - F_TRUE) / U_F))

def retrieved_F(z):
    """Retrieved fluorescence for standard normal errors z of shape (..., 2)."""
    return F_TRUE + z @ C_SENS

def mc_estimate(h):
    """Monte Carlo estimate of E[h] and its standard error, from the values h of shape (N,)."""
    # >>> SOLUTION
    h = np.asarray(h, float)
    return float(h.mean()), float(h.std(ddof=1) / np.sqrt(h.size))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

print(f"u(F) = {U_F:.4f}, beta = {BETA:.3f}, P(F_hat < 1) = {P_COMMON:.4f}, P(F_hat < 0) = {P_RARE:.3e}")
results["a1"] = dict(u_F=U_F, beta=float(BETA), p_rare=P_RARE, p_common=P_COMMON)

NS = (100, 1600, 25_600)
sd_by_n = []
for n in NS:
    est = [mc_estimate(retrieved_F(rng.standard_normal((n, 2))) < 1.0)[0] for _ in range(400)]
    sd_by_n.append(float(np.std(est)))
# >>> SOLUTION
slope = float(np.polyfit(np.log(NS), np.log(sd_by_n), 1)[0])
# === STUB
#| slope = ...   # TODO: slope of log(sd) against log(N)
# <<< END
results["a1"].update(sd_by_n=sd_by_n, slope=slope, sd_theory=[float(np.sqrt(P_COMMON * (1 - P_COMMON) / n)) for n in NS])
print("sd of the estimate of P(F_hat < 1):", np.round(sd_by_n, 5), " theory", np.round(results["a1"]["sd_theory"], 5), f" slope {slope:.3f}")

N_RARE, REPS = 10_000, 2000
mc_rare = np.array([np.mean(retrieved_F(rng.standard_normal((N_RARE, 2))) < 0.0) for _ in range(REPS)])
results["a1"].update(mc_rel_sd=float(mc_rare.std() / P_RARE), mc_rel_sd_theory=float(np.sqrt((1 - P_RARE) / (P_RARE * N_RARE))),
                     mc_frac_zero=float(np.mean(mc_rare == 0)), mc_frac_zero_theory=float((1 - P_RARE) ** N_RARE))
print(f"rare event, N = {N_RARE}: relative sd {results['a1']['mc_rel_sd']:.3f} (theory {results['a1']['mc_rel_sd_theory']:.3f});"
      f" estimate exactly zero in {100 * results['a1']['mc_frac_zero']:.1f} % of runs (theory {100 * results['a1']['mc_frac_zero_theory']:.1f} %)")

# %% [markdown]
# **Importance sampling for the rare event.** Sample $\mathbf z$ from a proposal $q = \mathcal N(\mathbf z^\ast, I)$ centred on the most probable point of the failure region, $\mathbf z^\ast = -\beta\,\mathbf c/\lVert\mathbf c\rVert$, and weight each draw by $w = p(\mathbf z)/q(\mathbf z) = \exp(-\mathbf z^\top\mathbf z^\ast + \tfrac12\lVert\mathbf z^\ast\rVert^2)$. The estimate is the mean of $w\,\mathbb 1[\hat F < 0]$.
#
# Implement `ess_weights` (Kish: $(\sum w)^2/\sum w^2$, from log weights) and `is_rare`. Then, over 2000 repetitions with $N = 10^4$: the relative standard deviation of the estimate, the factor by which the variance fell, and the median effective sample size of the weights.

# %%
def ess_weights(logw):
    """Kish effective sample size (sum w)^2 / sum w^2, computed stably from log weights."""
    # >>> SOLUTION
    w = np.exp(np.asarray(logw, float) - np.max(logw))
    return float(w.sum() ** 2 / np.sum(w**2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

Z_STAR = -BETA * C_SENS / U_F

def is_rare(n):
    """Importance-sampling estimate of P(F_hat < 0). Returns (estimate, standard error, ESS of the weights)."""
    # >>> SOLUTION
    z = Z_STAR + rng.standard_normal((n, 2))
    logw = -z @ Z_STAR + 0.5 * Z_STAR @ Z_STAR
    est, se = mc_estimate(np.exp(logw) * (retrieved_F(z) < 0.0))
    return est, se, ess_weights(logw)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

runs = np.array([is_rare(N_RARE) for _ in range(REPS)])
var_theory = (np.exp(BETA**2) * stats.norm.cdf(-2 * BETA) - P_RARE**2) / N_RARE
results["a1"].update(is_rel_sd=float(runs[:, 0].std() / P_RARE), is_rel_sd_theory=float(np.sqrt(var_theory) / P_RARE),
                     is_mean_over_exact=float(runs[:, 0].mean() / P_RARE), is_se_reported=float(np.median(runs[:, 1]) / P_RARE),
                     var_reduction=float(mc_rare.var() / runs[:, 0].var()), is_ess_median=float(np.median(runs[:, 2])),
                     is_ess_over_n_theory=float(np.exp(-BETA**2)))
a = results["a1"]
print(f"importance sampling: relative sd {a['is_rel_sd']:.4f} (theory {a['is_rel_sd_theory']:.4f}), reported by one run {a['is_se_reported']:.4f};"
      f" variance down by a factor {a['var_reduction']:.0f}")
print(f"median Kish ESS of the weights: {a['is_ess_median']:.0f} of {N_RARE}")

# %% [markdown]
# **Stop and explain.** The importance-sampling estimate is some 800 times better than plain Monte Carlo, yet the effective sample size of its weights is about twenty out of ten thousand. Which of the two numbers is wrong?

# %% [markdown] solution
# **Answer.** Neither. The Kish effective sample size answers a question about the weights alone: how good is this weighted sample as a stand-in for a sample from $p$, for an integrand that is not known in advance? For that purpose the shifted proposal is dreadful: almost all draws sit 3.4 standard deviations out, and the few that land near the origin carry nearly all the weight. The variance of one particular estimate depends on $w\,h$, not on $w$: the indicator removes exactly the half of the draws with large weights (those on the safe side of the boundary), and on the failure side the weights are small and vary little. A proposal is good *for an integrand*: the optimal one is proportional to $\lvert h\rvert p$, and it is a poor proposal for everything else. Use the effective sample size of the weights when the sample will be reused for many expectations (a posterior), and the standard error of $w\,h$ when there is one integrand.
#
# The twenty is itself flattering. The limit of the Kish fraction is $1/\mathbb E_q[w^2] = e^{-\beta^2}$, which is 0.09 draws out of ten thousand, not twenty. The second moment of the weights is dominated by draws $2\beta$ standard deviations from the proposal's centre; none occurred, so the sample value is too favourable by a factor of two hundred. A2 looks at that failure on its own.

# %% [markdown]
# ## A2. Self-normalised importance sampling: two ways to fail (25 min)
#
# For a posterior known up to a constant the weights are normalised by their own sum: $\hat\mu = \sum_i w_i h(x_i)/\sum_i w_i$. The Kish effective sample size is now the right diagnostic, and it has a closed form in one case: target $\mathcal N(0, I_D)$, proposal $\mathcal N(0, s^2 I_D)$,
#
# $$\frac{N_\text{eff}}{N} \to \frac{1}{\mathbb E_q[w^2]} = \Big(\frac{\sqrt{2s^2 - 1}}{s^2}\Big)^{D} \quad (s^2 > \tfrac12), \qquad \mathbb E_q[w^2] = \infty \quad (s^2 \le \tfrac12) .$$
#
# 1. **Light tails.** $D = 1$, $N = 1000$, estimate $\mathbb E[x^2] = 1$. For $s = 2, 0.8, 0.6$: over 2000 repetitions, the standard deviation of the estimate, the fraction of estimates within 10 % of the truth, and the median effective sample size.
# 2. **Dimension.** $s = 1.2$, $N = 10^5$: the effective sample size as a fraction of $N$ for $D = 1, 10, 100$, against the formula.

# %%
def snis_second_moment(s, n):
    """Self-normalised estimate of E[x^2] under N(0,1) from a proposal N(0, s^2). Returns (estimate, ESS)."""
    # >>> SOLUTION
    x = s * rng.standard_normal(n)
    logw = -0.5 * x**2 * (1 - 1 / s**2)           # log p - log q, constants dropped
    w = np.exp(logw - logw.max())
    return float(np.sum(w * x**2) / np.sum(w)), ess_weights(logw)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"] = {"tails": {}, "dimension": {}}
print(f"{'s':>5s} {'mean':>7s} {'sd':>7s} {'within 10 %':>12s} {'median ESS':>11s} {'theory ESS':>11s}")
for s in (2.0, 0.8, 0.6):
    r = np.array([snis_second_moment(s, 1000) for _ in range(2000)])
    theory = 1000 * np.sqrt(2 * s**2 - 1) / s**2 if 2 * s**2 > 1 else float("nan")
    results["a2"]["tails"][str(s)] = dict(mean=float(r[:, 0].mean()), sd=float(r[:, 0].std()), within10=float(np.mean(np.abs(r[:, 0] - 1) < 0.1)),
                                          ess_median=float(np.median(r[:, 1])), below_truth=float(np.mean(r[:, 0] < 1.0)))
    t = results["a2"]["tails"][str(s)]
    print(f"{s:5.1f} {t['mean']:7.3f} {t['sd']:7.3f} {t['within10']:12.3f} {t['ess_median']:11.0f} {theory:11.0f}")

S_PROP = 1.2
for D in (1, 10, 100):
    x = S_PROP * rng.standard_normal((100_000, D))
    # >>> SOLUTION
    logw = -0.5 * np.sum(x**2, axis=1) * (1 - 1 / S_PROP**2)
    frac = ess_weights(logw) / len(x)
    # === STUB
    #| frac = ...   # TODO: Kish ESS of the weights, divided by the number of draws
    # <<< END
    results["a2"]["dimension"][str(D)] = dict(ess_frac=float(frac), theory=float((np.sqrt(2 * S_PROP**2 - 1) / S_PROP**2) ** D))
    print(f"D = {D:3d}: ESS/N = {frac:.4f}   formula {results['a2']['dimension'][str(D)]['theory']:.4f}")

# %% [markdown]
# **Stop and explain.** With $s = 0.6$ the effective sample size looks acceptable, around 400 of 1000, and the estimate is wrong most of the time. Why does the diagnostic not see the failure, and in which direction is the estimate wrong?

# %% [markdown] solution
# **Answer.** The proposal is narrower than the target, so the weight $p/q$ grows without bound in the tails, where the proposal almost never puts a draw. The true second moment of the weights is infinite; the sample's second moment is finite because the draws that would make it large have not occurred. The effective sample size is computed from the weights that were drawn, and it cannot report on the ones that were not. Most runs therefore miss the tails altogether and return a second moment that is too small (the median estimate is below 1), and the occasional run that does catch a tail draw gives it an enormous weight and overshoots. Even the mean over the 2000 runs is still about 6 % low, and a single run can be anywhere. The rule: the proposal must have heavier tails than the target, and a comfortable effective sample size proves nothing when that is in doubt. The dimension table shows the other failure: a proposal that is only 20 % too wide in each of 100 directions loses 99 % of the sample. Importance sampling is a low-dimensional tool unless the proposal is built for the target.

# %% [markdown]
# ## A3. Random-walk Metropolis, and diagnostics by hand (45 min)
#
# **The target.** A banana with known moments, used for the rest of Part A:
#
# $$x_1 \sim \mathcal N(0, 1), \qquad x_2 \mid x_1 \sim \mathcal N\big(b\,(x_1^2 - 1),\ s^2\big), \qquad b = 1,\ s = 0.5,$$
#
# so $\mathbb E[x_1] = \mathbb E[x_2] = 0$, $\mathbb V[x_1] = 1$ and $\mathbb V[x_2] = s^2 + 2b^2 = 2.25$. A vector of even length $D$ holds $D/2$ independent bananas (coordinates $0, 2, 4, \dots$ are the $x_1$'s). It can be sampled exactly, which gives dispersed starting points and a truth for every check.
#
# 1. Implement the gradient of the log density (needed in A4; the cell checks it against finite differences).
# 2. Implement `rwm`: proposal $x' = x + \text{step}\cdot\xi$, $\xi \sim \mathcal N(0, I)$, accepted with probability $\min(1, p(x')/p(x))$. `step` may be a number or a matrix (used in A5).
# 3. Implement split-$\hat R$ and the effective sample size by hand:
#    - split every chain in half: $m$ chains of length $n$;
#    - $W$ = mean of the within-chain variances, $B/n$ = variance of the chain means, $\widehat{\text{var}}^+ = \tfrac{n-1}{n}W + \tfrac Bn$, $\hat R = \sqrt{\widehat{\text{var}}^+/W}$;
#    - autocorrelation at lag $t$ from all chains: $\hat\rho_t = 1 - \big(W - \tfrac{n}{n-1}\,\overline{c_t}\big)/\widehat{\text{var}}^+$, with $\overline{c_t}$ the mean over chains of the autocovariance `autocov` returns;
#    - Geyer's rule: add the pairs $P_k = \hat\rho_{2k} + \hat\rho_{2k+1}$ for $k = 0, 1, \dots$ while they are positive, replacing each by the smallest pair so far; $\hat\tau = -1 + 2\sum_k P_k$; $N_\text{eff} = mn/\hat\tau$.
# 4. Run four chains of 10 000 draws with steps 0.1, 1.1 and 8, and compare your two diagnostics with ArviZ.

# %%
B_BAN, S_BAN = 1.0, 0.5
VAR_X2 = S_BAN**2 + 2 * B_BAN**2

def banana_logp(x):
    a, b = x[0::2], x[1::2]
    return float(-0.5 * np.sum(a**2) - 0.5 * np.sum(((b - B_BAN * (a**2 - 1)) / S_BAN) ** 2))

def banana_grad(x):
    """Gradient of banana_logp."""
    # >>> SOLUTION
    a, b = x[0::2], x[1::2]
    r = (b - B_BAN * (a**2 - 1)) / S_BAN**2
    g = np.empty_like(x)
    g[0::2] = -a + 2 * B_BAN * a * r
    g[1::2] = -r
    return g
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def banana_draw(n, D):
    """n exact draws from D/2 independent bananas."""
    x = np.empty((n, D))
    x[:, 0::2] = rng.standard_normal((n, D // 2))
    x[:, 1::2] = B_BAN * (x[:, 0::2] ** 2 - 1) + S_BAN * rng.standard_normal((n, D // 2))
    return x

x_test = np.array([0.7, -0.4, -1.3, 1.1])
fd = np.array([(banana_logp(x_test + 1e-6 * e) - banana_logp(x_test - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
assert np.allclose(banana_grad(x_test), fd, atol=1e-6), "gradient does not match finite differences"

def rwm(logp, x0, step, n):
    """Random-walk Metropolis. Returns (chain of shape (n, D), acceptance rate)."""
    # >>> SOLUTION
    x = np.array(x0, float)
    lp = logp(x)
    chain, accepted = np.empty((n, x.size)), 0
    for i in range(n):
        prop = x + np.dot(step, rng.standard_normal(x.size))
        lp_prop = logp(prop)
        if np.log(rng.random()) < lp_prop - lp:
            x, lp = prop, lp_prop
            accepted += 1
        chain[i] = x
    return chain, accepted / n
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def autocov(c):
    """Autocovariance of each row of c (chains by draws) at lags 0..n-1, normalised by n."""
    n = c.shape[1]
    f = np.fft.rfft(c - c.mean(axis=1, keepdims=True), 2 * n, axis=1)
    return np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n

def split_chains(chains):
    """(m, n) -> (2m, n // 2)."""
    n = chains.shape[1] // 2
    return np.concatenate([chains[:, :n], chains[:, n:2 * n]], axis=0)

def split_rhat(chains):
    """Split R-hat of one scalar quantity; chains has shape (chains, draws)."""
    # >>> SOLUTION
    c = split_chains(np.asarray(chains, float))
    n = c.shape[1]
    W = c.var(axis=1, ddof=1).mean()
    B_over_n = c.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B_over_n) / W))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ess_mean(chains):
    """Effective sample size for the mean of one scalar quantity (Geyer's initial monotone sequence on split chains)."""
    # >>> SOLUTION
    c = split_chains(np.asarray(chains, float))
    m, n = c.shape
    W = c.var(axis=1, ddof=1).mean()
    var_plus = (n - 1) / n * W + c.mean(axis=1).var(ddof=1)
    rho = 1 - (W - autocov(c).mean(axis=0) * n / (n - 1)) / var_plus
    tau, smallest, t = -1.0, np.inf, 0
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        smallest = min(smallest, pair)
        tau += 2 * smallest
        t += 2
    return float(m * n / tau)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_RWM = 10_000
starts2 = banana_draw(4, 2)
results["a3"] = {}
fig, axes = plt.subplots(3, 1, figsize=(9, 5), sharex=True)
print(f"{'step':>5s} {'accept':>7s} {'R-hat x2':>9s} {'ArviZ':>7s} {'ESS x1':>8s} {'ESS x2':>8s} {'ArviZ':>8s} {'var x2':>7s}")
for ax, step in zip(axes, (0.1, 1.1, 8.0)):
    runs_ = [rwm(banana_logp, s0, step, N_RWM) for s0 in starts2]
    ch = np.stack([r[0] for r in runs_])                                  # (chains, draws, 2)
    row = dict(accept=float(np.mean([r[1] for r in runs_])), rhat=split_rhat(ch[:, :, 1]), rhat_arviz=float(az.rhat(ch[:, :, 1], method="split")),
               ess_x1=ess_mean(ch[:, :, 0]), ess_x2=ess_mean(ch[:, :, 1]), ess_x2_arviz=float(az.ess(ch[:, :, 1], method="mean")),
               mean_x2=float(ch[:, :, 1].mean()), var_x2=float(ch[:, :, 1].var()), rhat_first_500=split_rhat(ch[:, :500, 1]))
    row["mcse_x2"] = float(ch[:, :, 1].std() / np.sqrt(row["ess_x2"]))
    results["a3"][str(step)] = row
    print(f"{step:5.1f} {row['accept']:7.2f} {row['rhat']:9.3f} {row['rhat_arviz']:7.3f} {row['ess_x1']:8.0f} {row['ess_x2']:8.0f} {row['ess_x2_arviz']:8.0f} {row['var_x2']:7.2f}")
    ax.plot(ch[0, :2000, 1], lw=0.5); ax.plot(ch[1, :2000, 1], lw=0.5); ax.set_ylabel(f"x2, step {step}")
axes[-1].set_xlabel("iteration (first 2000 of two chains)"); plt.tight_layout(); plt.show()
best = results["a3"]["1.1"]
print(f"step 1.1: mean of x2 = {best['mean_x2']:+.3f} +- {best['mcse_x2']:.3f} (truth 0); variance {best['var_x2']:.2f} (truth {VAR_X2})")
print("R-hat of x2 from the first 500 draws only:", {k: round(v["rhat_first_500"], 2) for k, v in results["a3"].items()})

# %% [markdown]
# **Stop and explain.** Steps 0.1 and 8 are wrong in opposite directions. Describe what each trace looks like and why, and read off the table what each of them costs. Then: the chain with step 0.1 accepts nine proposals in ten, and its $\hat R$ over the full run is 1.02. Is it a good sampler?

# %% [markdown] solution
# **Answer.** With step 0.1 nearly every proposal is accepted because it hardly moves: the chain is a slow diffusion, and crossing the banana (a few units long) takes of the order of $(\text{length}/\text{step})^2$ steps. The trace wanders, and short stretches of two chains do not overlap, which is what $\hat R$ measures. With step 8 the proposals jump far outside the region of appreciable density, almost all are rejected, and the trace is a staircase: long flat stretches with rare large moves.
#
# The table does not punish the two equally. Step 0.1 is by far the worst: 44 effective draws of $x_1$ from 40 000, and a wrong variance. Step 8 is no worse than step 1.1 in this run. Each of its rare acceptances lands anywhere in the banana and is nearly an independent draw, so a chain with acceptance $a$ is worth about $N a/(2 - a) = 300$ draws, which is what the table shows; the step 1.1, with its textbook acceptance of 0.28, delivers between 190 and 360. An oversized step is cheap in two dimensions, where the acceptance falls only as the inverse square of the step; in $D$ dimensions it falls as the inverse $D$-th power, and the staircase becomes fatal. The finding that matters is that no step is good: all three stay below one effective draw per hundred, because a banana has no single scale (the step that suits its length is too long for its width).
#
# Acceptance measures whether proposals are accepted, not how far the chain travels. The quantity that matters is the expected squared jump, acceptance times squared step length, and it is maximal at a moderate acceptance: about 0.44 in one dimension, falling to about 0.23 in many for a target of independent components. An acceptance near 1 means the steps are too timid.
#
# Nor does $\hat R = 1.02$ rescue the chain with step 0.1: its variance of $x_2$ is a third of the truth. All four chains started in the body of the banana and none has yet spent its share of time in the arms, so they agree with one another about a distribution that is too narrow. $\hat R$ compares chains; it cannot see a region that no chain has visited. The effective sample size of 44 for $x_1$, from 40 000 draws, is the number that tells the truth here, and the first 500 draws of each chain, where $\hat R$ is 1.3 to 1.8 for all three step sizes, show what the diagnostic looks like when it does fire. Current practice asks for $\hat R < 1.01$ and an effective sample size of a few hundred before any number is quoted.
#
# These numbers belong to this seed. At some forty effective draws the run with step 0.1 is a lottery: another seed can return a variance that is too large instead of too small, and an $\hat R$ well above the threshold. This seed shows the dangerous case, in which $\hat R$ by itself looks nearly acceptable.

# %% [markdown]
# ## A4. Hamiltonian Monte Carlo from scratch (70 min)
#
# Augment the position $x$ with a momentum $p \sim \mathcal N(0, I)$ and define $H(x, p) = -\log\pi(x) + \tfrac12 p^\top p$. The leapfrog integrator with step $\varepsilon$:
#
# $$p \leftarrow p + \tfrac{\varepsilon}{2}\nabla\log\pi(x), \qquad x \leftarrow x + \varepsilon p, \qquad p \leftarrow p + \tfrac{\varepsilon}{2}\nabla\log\pi(x) .$$
#
# **First the integrator.** Implement `leapfrog` ($L$ steps; merge the inner half-steps if you like). The cell then tests the three properties the notes prove or use:
# - **reversibility**: integrate, flip the momentum, integrate again, flip: you are back at the start;
# - **volume preservation**: the Jacobian determinant of the map $(x, p) \mapsto (x', p')$ is 1 (computed by finite differences, and compared with the explicit Euler method);
# - **second order**: the energy error of a trajectory of fixed length falls by four when $\varepsilon$ is halved.

# %%
def leapfrog(x, p, eps, L, grad):
    """L leapfrog steps of size eps for H = -log pi(x) + p.p/2. Returns the new (x, p)."""
    # >>> SOLUTION
    x, p = np.array(x, float), np.array(p, float)
    p = p + 0.5 * eps * grad(x)
    for step in range(L):
        x = x + eps * p
        p = p + (eps if step < L - 1 else 0.5 * eps) * grad(x)
    return x, p
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def euler(x, p, eps, L, grad):
    """Explicit Euler, for comparison: both updates use the old state."""
    x, p = np.array(x, float), np.array(p, float)
    for _ in range(L):
        x, p = x + eps * p, p + eps * grad(x)
    return x, p

def jacobian_det(flow, x, p, h=1e-5):
    """Determinant of d(x', p')/d(x, p) by central differences."""
    z0, D = np.concatenate([x, p]), len(x)
    f = lambda z: np.concatenate(flow(z[:D], z[D:]))
    J = np.column_stack([(f(z0 + h * e) - f(z0 - h * e)) / (2 * h) for e in np.eye(2 * D)])
    return float(np.linalg.det(J))

def energy(x, p):
    return -banana_logp(x) + 0.5 * float(p @ p)

x0, p0 = np.array([0.8, -0.3]), np.array([0.5, 1.2])
x1, p1 = leapfrog(x0, p0, 0.1, 30, banana_grad)
xb, pb = leapfrog(x1, -p1, 0.1, 30, banana_grad)
# >>> SOLUTION
reverse_error = float(np.max(np.abs(np.concatenate([xb - x0, -pb - p0]))))
# === STUB
#| reverse_error = ...   # TODO: largest absolute difference between (xb, -pb) and the start (x0, p0)
# <<< END
det_leapfrog = jacobian_det(lambda x, p: leapfrog(x, p, 0.1, 30, banana_grad), x0, p0)
det_euler = jacobian_det(lambda x, p: euler(x, p, 0.1, 30, banana_grad), x0, p0)
dH = {eps: abs(energy(*leapfrog(x0, p0, eps, int(round(1.0 / eps)), banana_grad)) - energy(x0, p0)) for eps in (0.1, 0.05, 0.025)}
dH_euler = abs(energy(*euler(x0, p0, 0.025, 40, banana_grad)) - energy(x0, p0))
results["a4"] = dict(reverse_error=reverse_error, det_leapfrog=det_leapfrog, det_euler=det_euler,
                     dH={str(k): float(v) for k, v in dH.items()}, dH_ratio=[float(dH[0.1] / dH[0.05]), float(dH[0.05] / dH[0.025])],
                     dH_euler=float(dH_euler))
print(f"reversal error {reverse_error:.1e};  Jacobian determinant: leapfrog {det_leapfrog:.6f}, Euler {det_euler:.3f}")
print("energy error over unit time:", {k: f"{v:.5f}" for k, v in dH.items()}, " ratios", np.round(results["a4"]["dH_ratio"], 2),
      f"  (Euler at 0.025: {dH_euler:.3f})")

# %% [markdown]
# **Now the sampler.** One iteration: draw $p \sim \mathcal N(0, I)$; integrate $L$ leapfrog steps to $(x', p')$; accept $x'$ with probability $\min\big(1, e^{-\Delta H}\big)$, $\Delta H = H(x', p') - H(x, p)$. Mark the iteration as **divergent** when $\Delta H$ exceeds 1000 or is not finite (and reject it). The step is jittered by $\pm 20\,\%$ in each iteration, independently of the state, so that no trajectory length resonates with a period of the target.
#
# Implement `hmc`, then:
# 1. one banana ($D = 2$), four chains of 1000 draws, $\varepsilon = 0.1$, $L = 30$;
# 2. the same with $\varepsilon = 0.3$, $L = 10$ (the same trajectory length): count the divergences and find where the divergent trajectories *started*.

# %%
def hmc(logp, grad, x0, eps, L, n, jitter=0.2):
    """Hamiltonian Monte Carlo with unit mass matrix. Returns (chain (n, D), acceptance rate, boolean array of divergent iterations)."""
    # >>> SOLUTION
    x = np.array(x0, float)
    chain, divergent, accepted = np.empty((n, x.size)), np.zeros(n, bool), 0
    for i in range(n):
        p = rng.standard_normal(x.size)
        H0 = -logp(x) + 0.5 * p @ p
        x_new, p_new = leapfrog(x, p, eps * (1 + jitter * (2 * rng.random() - 1)), L, grad)
        dH_ = -logp(x_new) + 0.5 * p_new @ p_new - H0
        if not np.isfinite(dH_) or dH_ > 1000:
            divergent[i] = True
        elif np.log(rng.random()) < -dH_:
            x = x_new
            accepted += 1
        chain[i] = x
    return chain, accepted / n, divergent
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def run_hmc(D, eps, L, n, starts):
    runs_ = [hmc(banana_logp, banana_grad, s0, eps, L, n) for s0 in starts]
    ch = np.stack([r[0] for r in runs_])
    prev = np.stack([np.vstack([s0, r[0][:-1]]) for s0, r in zip(starts, runs_)])     # where each trajectory started
    div = np.stack([r[2] for r in runs_])
    return ch, float(np.mean([r[1] for r in runs_])), div, prev

def worst_ess(ch):
    """Smallest effective sample size over all coordinates; ch has shape (chains, draws, D)."""
    return float(min(ess_mean(ch[:, :, k]) for k in range(ch.shape[2])))

results["a4"]["d2"] = {}
for label, eps, L in (("good", 0.1, 30), ("coarse", 0.3, 10)):
    ch, acc, div, prev = run_hmc(2, eps, L, 1000, starts2)
    row = dict(eps=eps, L=L, accept=acc, n_divergent=int(div.sum()), rhat_x2=split_rhat(ch[:, :, 1]), ess_x1=ess_mean(ch[:, :, 0]),
               ess_x2=ess_mean(ch[:, :, 1]), var_x1=float(ch[:, :, 0].var()), var_x2=float(ch[:, :, 1].var()),
               median_abs_x1_all=float(np.median(np.abs(prev[:, :, 0]))),
               median_abs_x1_divergent=float(np.median(np.abs(prev[:, :, 0][div]))) if div.any() else None)
    row["ess_per_grad"] = min(row["ess_x1"], row["ess_x2"]) / (4 * 1000 * L)
    results["a4"]["d2"][label] = row
    print(f"eps {eps}, L {L}: acceptance {acc:.2f}, divergent {row['n_divergent']:4d} of 4000, R-hat {row['rhat_x2']:.3f},"
          f" ESS {row['ess_x1']:.0f} / {row['ess_x2']:.0f}, variances {row['var_x1']:.2f} / {row['var_x2']:.2f} (truth 1 / {VAR_X2})")
    if div.any():
        print(f"      median |x1| where trajectories start: all {row['median_abs_x1_all']:.2f}, divergent ones {row['median_abs_x1_divergent']:.2f}")
        plt.figure(figsize=(5, 3.2)); plt.plot(ch[:, :, 0].ravel(), ch[:, :, 1].ravel(), ".", ms=1, alpha=0.4)
        plt.plot(prev[:, :, 0][div], prev[:, :, 1][div], "r.", ms=4); plt.xlabel("x1"); plt.ylabel("x2"); plt.title("red: starts of divergent trajectories"); plt.show()

# %% [markdown]
# **Stop and explain.** The leapfrog integrator is stable for a quadratic potential of curvature $\omega^2$ only if $\varepsilon\,\omega < 2$. Compute the Hessian of $-\log\pi$ on the ridge of the banana, $x_2 = b(x_1^2 - 1)$, and its largest eigenvalue at $x_1 = 0$ and at $x_1 = 2.5$. Then explain the picture: why do the divergences start where they do, and what have they done to the estimates? Which diagnostic noticed?

# %% [markdown] solution
# **Answer.** On the ridge the Hessian of $-\log\pi$ is
# $$\begin{pmatrix} 1 + 4b^2x_1^2/s^2 & -2bx_1/s^2 \\ -2bx_1/s^2 & 1/s^2 \end{pmatrix},$$
# with largest eigenvalue 4 at $x_1 = 0$ (the direction across the ridge, $1/s^2$) and 105 at $x_1 = 2.5$, where the ridge is steep. So $\omega$ is 2 at the centre and about 10 in the arms. A step of 0.3 is stable only where the largest eigenvalue is below $(2/0.3)^2 = 44$, that is for $\lvert x_1\rvert < 1.57$; 12 % of the probability lies outside. A trajectory that enters the arms with that step has an energy error that grows exponentially, and the proposal is rejected. Divergences are therefore not spread evenly: the median $\lvert x_1\rvert$ of their starting points is twice that of all draws. The chain is turned back whenever it heads for the arms, so the arms are missing from the sample: $\mathbb V[x_2]$ comes out at 1.0 instead of 2.25 and $\mathbb V[x_1]$ at 0.77 instead of 1. Nothing in the proof has failed: detailed balance holds for every step, stable or not, and the target is still the stationary distribution. What has failed is the time needed to reach it: a chain in the body can hardly enter the arms, a chain in the arms could hardly leave, and a run of practical length sees only one of the two.
#
# In this run $\hat R$ is 1.007 and the effective sample size is 500: both are content, because all four chains are confined to the same region and mix well inside it. (With another seed $\hat R$ can come out above the threshold.) The divergences are the warning that does not depend on such luck, and they are the one diagnostic that points at a *place*: the step is too large for the curvature there. Remedies: a smaller step (in adaptive samplers, a higher target acceptance), or a parametrisation in which the curvature is more uniform. The funnel of A6 is the same phenomenon.

# %% [markdown]
# **Dimension.** Now $D/2$ independent bananas, $D = 2, 20, 100$. Count cost in evaluations: one density evaluation per Metropolis iteration, $L$ gradient evaluations per HMC iteration (a gradient by reverse-mode differentiation costs a small multiple of a density evaluation; they are counted as equal here, which flatters HMC by that multiple). The steps below were tuned by hand: the random walk to an acceptance near 0.25, HMC to a trajectory length of 3 with a step small enough that divergences are rare.
#
# Report the smallest effective sample size over all coordinates, per evaluation.

# %%
SCAN = {2: dict(rwm_step=1.1, n_rwm=10_000, eps=0.10, L=30, n_hmc=1000),
        20: dict(rwm_step=0.20, n_rwm=10_000, eps=0.11, L=27, n_hmc=500),
        100: dict(rwm_step=0.07, n_rwm=5_000, eps=0.075, L=40, n_hmc=500)}
results["a4"]["scan"] = {}
print(f"{'D':>4s} {'RWM accept':>11s} {'RWM ESS/eval':>13s} {'HMC accept':>11s} {'HMC ESS/grad':>13s} {'ratio':>7s} {'HMC R-hat':>10s}")
for D, cfg in SCAN.items():
    starts = banana_draw(4, D)
    runs_ = [rwm(banana_logp, s0, cfg["rwm_step"], cfg["n_rwm"]) for s0 in starts]
    ch_r = np.stack([r[0] for r in runs_])
    ch_h, acc_h, div_h, _ = run_hmc(D, cfg["eps"], cfg["L"], cfg["n_hmc"], starts)
    # >>> SOLUTION
    rwm_per_eval = worst_ess(ch_r) / (4 * cfg["n_rwm"])
    hmc_per_grad = worst_ess(ch_h) / (4 * cfg["n_hmc"] * cfg["L"])
    # === STUB
    #| rwm_per_eval = ...   # TODO: smallest ESS over coordinates, per density evaluation
    #| hmc_per_grad = ...   # TODO: smallest ESS over coordinates, per gradient evaluation
    # <<< END
    row = dict(rwm_accept=float(np.mean([r[1] for r in runs_])), rwm_ess_per_eval=float(rwm_per_eval), rwm_rhat_max=float(max(split_rhat(ch_r[:, :, k]) for k in range(D))),
               hmc_accept=acc_h, hmc_ess_per_grad=float(hmc_per_grad), hmc_rhat_max=float(max(split_rhat(ch_h[:, :, k]) for k in range(D))),
               hmc_divergent=int(div_h.sum()), hmc_var_x2=float(ch_h[:, :, 1::2].var()))
    results["a4"]["scan"][str(D)] = row
    print(f"{D:4d} {row['rwm_accept']:11.2f} {rwm_per_eval:13.5f} {acc_h:11.2f} {hmc_per_grad:13.5f} {hmc_per_grad / rwm_per_eval:7.1f} {row['hmc_rhat_max']:10.3f}")

# %% [markdown]
# **Stop and explain.** In two dimensions the two samplers are about equally efficient. In a hundred the random walk has not converged at all, and HMC has lost only a modest factor. Where does the difference in scaling come from?

# %% [markdown] solution
# **Answer.** A random-walk proposal perturbs all $D$ coordinates at once, and the log density ratio is a sum of $D$ terms; for the ratio to stay of order one the step must shrink as $D^{-1/2}$. The chain then diffuses: to travel a distance of order one it needs of the order of $D$ steps, so the cost per independent draw grows as $D$ (and each draw costs one evaluation of a $D$-dimensional density). With 100 dimensions and 5000 iterations the chains have not yet forgotten their starting points: the largest $\hat R$ is above 5 (and 1.3 already at $D = 20$), and the "effective sample size" is at its floor of a few, so the efficiency printed for the random walk is an upper bound, not an estimate, and the ratios at $D = 20$ and 100 are lower bounds. The ratio at $D = 2$ is a quotient of two effective sample sizes of a few hundred, each the smaller of two: it is known to a factor of a few at best, and "about equal" is all it supports. HMC moves along a trajectory instead of diffusing. Its acceptance depends on the energy error, which is a sum of $D$ terms each of order $\varepsilon^2$ with near-cancelling signs; its variance grows as $D\varepsilon^4$, so $\varepsilon \propto D^{-1/4}$ keeps the acceptance fixed, and the number of gradient evaluations per independent draw grows only as $D^{1/4}$: from $D = 2$ to $D = 100$ that is a factor $50^{1/4} = 2.7$. The table shows a loss of 2.4. The agreement is of order only: at $D = 2$ the step was limited by stability in the arms of the banana (acceptance 0.99), not by the acceptance rate, and the steps used here fall by less than $D^{-1/4}$. The price is the gradient and two tuning constants. The trajectory length matters as much as the step: a trajectory much shorter than the scale of the target turns HMC back into a random walk, which is what the no-U-turn criterion of NUTS removes by choosing the length on the fly.

# %% [markdown]
# ## A5. The retrieval posterior: grid, importance sampling, Metropolis, NUTS (50 min)
#
# Now a posterior from the case study. The unknowns are the band depth $d$, the fluorescence $F$ and the reflected continuum radiance $G = rE_\text{out}/\pi$. The data are the two radiances with 0.3 % noise each:
#
# $$L_\text{out} \sim \mathcal N(G + F,\ \sigma_\text{out}^2), \qquad L_\text{in} \sim \mathcal N(d\,G + F,\ \sigma_\text{in}^2) .$$
#
# Priors: $d \sim \mathcal N(0.400, 0.004^2)$ (a model of the atmosphere, good to 1 %), $F \sim \mathcal U(0, 10)$ (fluorescence is not negative), $G \sim \mathcal U(0, 400)$. Two data and three unknowns: the posterior of $F$ exists only because of the prior on $d$. The data are set to the noise-free radiances of the default scene, so that the numbers are reproducible; that is a teaching choice, not a typical data set.
#
# With a flat prior on $G$ the integral over $G$ is Gaussian and can be done by hand, which leaves a two-dimensional posterior,
#
# $$p(d, F \mid L) \propto \mathcal N(d;\,0.400, 0.004^2)\;v(d)^{-1/2}\exp\Big[-\frac{\big(L_\text{in} - d\,L_\text{out} - F(1 - d)\big)^2}{2\,v(d)}\Big], \quad v(d) = \sigma_\text{in}^2 + d^2\sigma_\text{out}^2, \quad 0 \le F \le 10 .$$
#
# The cell below integrates it on a fine grid: that is the reference for everything else in this section.
#
# 1. Implement `retrieval_logpost` (return `-np.inf` outside $0 \le F \le 10$).
# 2. **Importance sampling** with $N = 20\,000$: once with the prior as the proposal, once with a Gaussian proposal built from the linearised budget of Week 1.1: mean $(0.400, 1.5)$, $\mathbb V[d] = 0.004^2$, $\mathrm{Cov}(d, F) = c\,\mathbb V[d]$, $\mathbb V[F] = c^2\,\mathbb V[d] + u_F^2$ with $c = \partial F/\partial d = -254.6$ and $u_F = 0.44$ from A1. Report the effective sample sizes and the posterior mean of $F$.
# 3. **Metropolis**, four chains of 10 000: once with an isotropic step of 0.003, once with the proposal matrix `1.7 * chol(linearised covariance)`.

# %%
SIG_IN, SIG_OUT = U_REL * L_IN, U_REL * L_OUT
D_PRIOR, SD_PRIOR = 0.400, 0.004
DFDD = (F_TRUE - L_OUT) / (1 - D_TRUE)

def retrieval_logpost(theta):
    """Unnormalised log posterior of theta = (d, F), with G integrated out."""
    # >>> SOLUTION
    d, F = theta
    if not 0.0 <= F <= 10.0:
        return -np.inf
    v = SIG_IN**2 + d**2 * SIG_OUT**2
    return float(-0.5 * ((d - D_PRIOR) / SD_PRIOR) ** 2 - 0.5 * np.log(v) - 0.5 * (L_IN - d * L_OUT - F * (1 - d)) ** 2 / v)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def grid_reference():
    d = np.linspace(0.37, 0.43, 1201)
    F = np.linspace(0.0, 10.0, 4001)
    DD, FF = np.meshgrid(d, F, indexing="ij")
    v = SIG_IN**2 + DD**2 * SIG_OUT**2
    lp = -0.5 * ((DD - D_PRIOR) / SD_PRIOR) ** 2 - 0.5 * np.log(v) - 0.5 * (L_IN - DD * L_OUT - FF * (1 - DD)) ** 2 / v
    p = np.exp(lp - lp.max())
    p[:, [0, -1]] *= 0.5                                   # trapezoid rule at the two ends of F
    p /= p.sum()
    pd_, pF = p.sum(axis=1), p.sum(axis=0)
    mF, md = float(pF @ F), float(pd_ @ d)
    sF, sd_ = float(np.sqrt(pF @ (F - mF) ** 2)), float(np.sqrt(pd_ @ (d - md) ** 2))
    cdf = np.cumsum(pF) - 0.5 * pF                         # probability below each grid value
    cdf[0] = 0.0
    return dict(F_mean=mF, F_sd=sF, d_mean=md, d_sd=sd_, corr=float(np.sum(p * (DD - md) * (FF - mF)) / sd_ / sF),
                F_q025=float(np.interp(0.025, cdf, F)), F_q50=float(np.interp(0.5, cdf, F)), F_q975=float(np.interp(0.975, cdf, F)),
                p_F_below_half=float(np.interp(0.5, F, cdf)), p_d_above=float(pd_[d > L_IN / L_OUT].sum()))

ref = grid_reference()
results["a5"] = dict(grid=ref, dFdd=float(DFDD), d_bound=float(L_IN / L_OUT))
print(f"grid: F = {ref['F_mean']:.3f} +- {ref['F_sd']:.3f}, median {ref['F_q50']:.3f}, 95 % interval [{ref['F_q025']:.2f}, {ref['F_q975']:.2f}];"
      f" d = {ref['d_mean']:.5f} +- {ref['d_sd']:.5f}; correlation {ref['corr']:+.3f}")
print(f"      L_in / L_out = {L_IN / L_OUT:.4f}; posterior probability that d exceeds it: {ref['p_d_above']:.3f} (prior: {stats.norm.sf(L_IN / L_OUT, D_PRIOR, SD_PRIOR):.3f})")

# %%
N_IS = 20_000
COV_LIN = np.array([[SD_PRIOR**2, DFDD * SD_PRIOR**2], [DFDD * SD_PRIOR**2, DFDD**2 * SD_PRIOR**2 + U_F**2]])
MEAN_LIN = np.array([D_PRIOR, F_TRUE])

# >>> SOLUTION
# proposal 1: the prior. The weight is the likelihood (the prior cancels).
th1 = np.column_stack([D_PRIOR + SD_PRIOR * rng.standard_normal(N_IS), rng.uniform(0, 10, N_IS)])
v1 = SIG_IN**2 + th1[:, 0] ** 2 * SIG_OUT**2
logw1 = -0.5 * np.log(v1) - 0.5 * (L_IN - th1[:, 0] * L_OUT - th1[:, 1] * (1 - th1[:, 0])) ** 2 / v1
# proposal 2: the linearised Gaussian. The weight is posterior over proposal density.
th2 = rng.multivariate_normal(MEAN_LIN, COV_LIN, N_IS)
logw2 = np.array([retrieval_logpost(t) for t in th2]) - stats.multivariate_normal(MEAN_LIN, COV_LIN).logpdf(th2)
# === STUB
#| th1 = ...     # TODO: N_IS draws of (d, F) from the prior
#| logw1 = ...   # TODO: their log weights
#| th2 = ...     # TODO: N_IS draws from N(MEAN_LIN, COV_LIN)
#| logw2 = ...   # TODO: their log weights (minus infinity where F is outside [0, 10])
# <<< END

def snis(theta, logw, k=1):
    w = np.exp(logw - logw.max())
    return float(np.sum(w * theta[:, k]) / np.sum(w))

results["a5"]["is_prior"] = dict(ess=ess_weights(logw1), F_mean=snis(th1, logw1))
results["a5"]["is_linear"] = dict(ess=ess_weights(logw2), F_mean=snis(th2, logw2), frac_zero_weight=float(np.mean(~np.isfinite(logw2))))
print(f"importance sampling from the prior:       ESS {results['a5']['is_prior']['ess']:7.0f} of {N_IS}, mean F {results['a5']['is_prior']['F_mean']:.3f}")
print(f"importance sampling, linearised proposal: ESS {results['a5']['is_linear']['ess']:7.0f} of {N_IS}, mean F {results['a5']['is_linear']['F_mean']:.3f}"
      f"  ({100 * results['a5']['is_linear']['frac_zero_weight']:.1f} % of draws have F < 0 and weight zero)")

starts_r = np.column_stack([D_PRIOR + 0.5 * SD_PRIOR * rng.standard_normal(4), rng.uniform(0.5, 3.0, 4)])
for label, step in (("isotropic", 0.003), ("shaped", 1.7 * np.linalg.cholesky(COV_LIN))):
    runs_ = [rwm(retrieval_logpost, s0, step, 10_000) for s0 in starts_r]
    ch = np.stack([r[0] for r in runs_])
    results["a5"]["rwm_" + label] = dict(accept=float(np.mean([r[1] for r in runs_])), rhat_F=split_rhat(ch[:, :, 1]), ess_F=ess_mean(ch[:, :, 1]),
                                         F_mean=float(ch[:, 2000:, 1].mean()), F_sd=float(ch[:, 2000:, 1].std()))
    r_ = results["a5"]["rwm_" + label]
    print(f"Metropolis, {label:9s} proposal: acceptance {r_['accept']:.2f}, R-hat {r_['rhat_F']:.3f}, ESS {r_['ess_F']:6.0f} of 40000, F = {r_['F_mean']:.3f} +- {r_['F_sd']:.3f}")

# %% [markdown]
# **The library.** Write the three-parameter model in NumPyro and sample it with NUTS: four chains, 500 warm-up and 1000 retained draws each. The helper runs the sampler and returns the draws by chain together with the per-draw flags (`diverging`, `num_steps`). ArviZ's default $\hat R$ is the rank-normalised version of the split-$\hat R$ you wrote, and its default effective sample size is the "bulk" version of your `ess_mean`.

# %%
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)

def run_nuts(model, *args, seed=0, warmup=500, draws=1000, chains=4, **nuts_kwargs):
    """Run NUTS; returns (dict of arrays of shape (chains, draws, ...), dict of per-draw diagnostics)."""
    mcmc = MCMC(NUTS(model, **nuts_kwargs), num_warmup=warmup, num_samples=draws, num_chains=chains,
                chain_method="vectorized", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), *args, extra_fields=("diverging", "num_steps"))
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    extra = {k: np.asarray(v) for k, v in mcmc.get_extra_fields(group_by_chain=True).items()}
    return samples, extra

def retrieval_model(L_in_obs, L_out_obs):
    # >>> SOLUTION
    d = numpyro.sample("d", dist.Normal(D_PRIOR, SD_PRIOR))
    F = numpyro.sample("F", dist.Uniform(0.0, 10.0))
    G = numpyro.sample("G", dist.Uniform(0.0, 400.0))
    numpyro.sample("L_out", dist.Normal(G + F, SIG_OUT), obs=L_out_obs)
    numpyro.sample("L_in", dist.Normal(d * G + F, SIG_IN), obs=L_in_obs)
    # === STUB
    #| raise NotImplementedError("TODO")   # three priors and two observed nodes
    # <<< END

post, extra = run_nuts(retrieval_model, L_IN, L_OUT, seed=1)
F_s, d_s = post["F"], post["d"]
nuts = dict(F_mean=float(F_s.mean()), F_sd=float(F_s.std()), d_mean=float(d_s.mean()), d_sd=float(d_s.std()),
            corr=float(np.corrcoef(d_s.ravel(), F_s.ravel())[0, 1]), p_F_below_half=float(np.mean(F_s < 0.5)),
            rhat_F=float(az.rhat(F_s)), ess_bulk_F=float(az.ess(F_s)), ess_mean_F=ess_mean(F_s), rhat_split_F=split_rhat(F_s),
            n_divergent=int(extra["diverging"].sum()), mean_steps=float(extra["num_steps"].mean()))
nuts["mcse_F"] = nuts["F_sd"] / np.sqrt(nuts["ess_mean_F"])
results["a5"]["nuts"] = nuts
print(f"NUTS: F = {nuts['F_mean']:.3f} +- {nuts['F_sd']:.3f} (Monte Carlo error of the mean {nuts['mcse_F']:.3f}); d = {nuts['d_mean']:.5f} +- {nuts['d_sd']:.5f};"
      f" correlation {nuts['corr']:+.3f}")
print(f"      R-hat {nuts['rhat_F']:.3f} (by hand {nuts['rhat_split_F']:.3f}), ESS {nuts['ess_bulk_F']:.0f} bulk / {nuts['ess_mean_F']:.0f} by hand of {F_s.size},"
      f" {nuts['n_divergent']} divergent, {nuts['mean_steps']:.1f} leapfrog steps per draw")

# %% [markdown]
# **Stop and explain.** (a) The data say nothing about $d$ on their own, and yet the posterior of $d$ is narrower than its prior and shifted. Where does the information come from? (b) The isotropic random walk fails and the shaped one works. What did the linearised budget of Week 1.1 contribute, and what is the equivalent inside HMC? (c) NUTS needs some fifteen gradient evaluations per draw here, and its 4000 draws are worth about 450 independent ones. Name two features of this posterior that make it awkward.

# %% [markdown] solution
# **Answer.** (a) From the positivity of $F$. The data tie $F$ to $d$ along the line $F = (L_\text{in} - dL_\text{out})/(1 - d)$, which crosses zero at $d = L_\text{in}/L_\text{out} = 0.4058$. Depths above that value would need a negative fluorescence, and the prior on $F$ forbids it: the upper tail of the prior of $d$ beyond that value, 7 % of it, is cut down to the 2 % that the noise still allows. The ratio of the two radiances is an upper bound on the band depth, whatever the atmosphere model says, and it moves the posterior mean of $d$ down by about a sixth of a prior standard deviation. (b) The posterior is a ridge: $d$ varies by 0.004, $F$ by 1, and the two are correlated at $-0.9$. An isotropic step small enough to be accepted across the ridge (a few thousandths) needs of the order of $(1/0.003)^2$ steps to travel along it. The sensitivity $\partial F/\partial d$ and the two variances of the budget give the ridge's covariance, and a proposal with that covariance takes steps matched to both directions at once. Inside HMC the same matrix is the inverse mass matrix: a diagonal one equalises the scales, a dense one also removes the correlation; the warm-up of NUTS estimates it from the early draws. (c) The hard boundary at $F = 0$ carries posterior density: the sampler works in an unconstrained variable (the logit of $F/10$), in which the region near zero is stretched into a long tail and the straight ridge becomes a curved one. And $G$ is almost perfectly anti-correlated with $F$, since only their sum is measured well. A diagonal mass matrix cannot align with either ridge. The result is still correct within its Monte Carlo error, which is what the comparison with the grid is for; the effective sample size tells you how large that error is. Note the ranking on this two-dimensional problem: importance sampling with the linearised proposal (nine draws in ten effective) beats the shaped random walk (one in eight), which beats NUTS per gradient. A general-purpose sampler earns its keep where no good proposal is available and the dimension is high, not here.

# %% [markdown]
# ## A6. Eight calibration sessions: the funnel (35 min)
#
# The hierarchical model of Week 1.10: session $j$ has a true deviation $\theta_j \sim \mathcal N(\mu, \tau^2)$ and yields $y_j \sim \mathcal N(\theta_j, s_j^2)$, in percent, with $s_j$ = 0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30. Priors: $\mu \sim \mathcal N(0, 1)$, $\tau \sim$ half-normal with scale 0.5. The eight values $y_j$ below are invented for this lab; their scatter is barely larger than their uncertainties, so small values of $\tau$ are plausible.
#
# For this model $\theta$ and $\mu$ can be integrated out by hand, which leaves a one-dimensional posterior of $\tau$ to put on a grid (the cell does it): again a reference.
#
# Two ways to write the same model for a sampler:
# - **centred**: sample $\theta_j \sim \mathcal N(\mu, \tau)$ directly;
# - **non-centred**: sample $z_j \sim \mathcal N(0, 1)$ and set $\theta_j = \mu + \tau z_j$.
#
# The centred model is given. Write the non-centred one, run both, and compare with the grid: the number of divergences, the effective sample size of $\log\tau$, the posterior probability that $\tau < 0.01$, and the predictive standard deviation of the next session's deviation, $\theta_\text{new} = \mu + \tau z$.

# %%
S_J = np.array([0.10, 0.10, 0.15, 0.15, 0.20, 0.20, 0.30, 0.30])
Y_J = np.array([0.08, -0.05, 0.16, -0.12, 0.10, -0.21, 0.35, -0.02])        # invented session values, percent
MU_SD, TAU_SCALE = 1.0, 0.5

def tau_grid_posterior(y, s, mu_sd=MU_SD, tau_scale=TAU_SCALE, n_grid=4001):
    """Exact posterior of tau on a grid, with theta and mu integrated out. Returns a dict of summaries."""
    tau = np.linspace(0.0, 4 * tau_scale, n_grid)
    v = s[None, :] ** 2 + tau[:, None] ** 2                       # marginal variances of the y_j given mu
    prec_mu = 1 / mu_sd**2 + np.sum(1 / v, axis=1)                 # posterior precision of mu given tau
    mean_mu = np.sum(y / v, axis=1) / prec_mu
    log_p = (-0.5 * np.sum(np.log(v), axis=1) - 0.5 * np.sum(y**2 / v, axis=1) + 0.5 * prec_mu * mean_mu**2
             - 0.5 * np.log(prec_mu) - 0.5 * (tau / tau_scale) ** 2)
    p = np.exp(log_p - log_p.max())
    p[[0, -1]] *= 0.5
    p /= p.sum()
    cdf = np.cumsum(p) - 0.5 * p                                   # probability below each grid value
    cdf[0] = 0.0
    var_mu = p @ (1 / prec_mu) + p @ mean_mu**2 - (p @ mean_mu) ** 2
    return dict(tau_mean=float(p @ tau), tau_median=float(np.interp(0.5, cdf, tau)), tau_q95=float(np.interp(0.95, cdf, tau)),
                p_tau_below_002=float(np.interp(0.02, tau, cdf)), p_tau_below_001=float(np.interp(0.01, tau, cdf)),
                pred_sd=float(np.sqrt(p @ tau**2 + var_mu)), mu_sd=float(np.sqrt(var_mu)))

def hier_centred(y, s):
    mu = numpyro.sample("mu", dist.Normal(0.0, MU_SD))
    tau = numpyro.sample("tau", dist.HalfNormal(TAU_SCALE))
    with numpyro.plate("sessions", len(s)):
        theta = numpyro.sample("theta", dist.Normal(mu, tau))
        numpyro.sample("y", dist.Normal(theta, s), obs=y)

def hier_noncentred(y, s):
    # >>> SOLUTION
    mu = numpyro.sample("mu", dist.Normal(0.0, MU_SD))
    tau = numpyro.sample("tau", dist.HalfNormal(TAU_SCALE))
    with numpyro.plate("sessions", len(s)):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        theta = numpyro.deterministic("theta", mu + tau * z)
        numpyro.sample("y", dist.Normal(theta, s), obs=y)
    # === STUB
    #| raise NotImplementedError("TODO")   # sample z ~ N(0, 1), register theta = mu + tau * z with numpyro.deterministic
    # <<< END

def summarise_hier(post, extra):
    """Summaries of one NUTS run of the hierarchical model; the next session's deviation is mu + tau * z."""
    tau, mu = post["tau"], post["mu"]
    z = np.random.default_rng(0).standard_normal(tau.shape)
    return dict(n_divergent=int(extra["diverging"].sum()), tau_mean=float(tau.mean()), tau_median=float(np.median(tau)),
                tau_q95=float(np.quantile(tau, 0.95)), p_tau_below_002=float(np.mean(tau < 0.02)), p_tau_below_001=float(np.mean(tau < 0.01)),
                min_log_tau=float(np.log(tau).min()),
                rhat_log_tau=float(az.rhat(np.log(tau))), ess_log_tau=float(az.ess(np.log(tau))),
                pred_sd=float((mu + tau * z).std()), theta_mean=post["theta"].mean(axis=(0, 1)).tolist(),
                theta_sd=post["theta"].std(axis=(0, 1)).tolist(), mean_steps=float(extra["num_steps"].mean()))

grid8 = tau_grid_posterior(Y_J, S_J)
results["a6"] = dict(grid=grid8)
print(f"grid:        tau median {grid8['tau_median']:.3f}, mean {grid8['tau_mean']:.3f}, 95 % below {grid8['tau_q95']:.3f};"
      f" P(tau < 0.01) = {grid8['p_tau_below_001']:.3f}; predictive sd of the next session {grid8['pred_sd']:.3f} %")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (label, model) in zip(axes, (("centred", hier_centred), ("noncentred", hier_noncentred))):
    post, extra = run_nuts(model, jnp.asarray(Y_J), jnp.asarray(S_J), seed=2)
    results["a6"][label] = summarise_hier(post, extra)
    r_ = results["a6"][label]
    print(f"{label:11s}: tau median {r_['tau_median']:.3f}, mean {r_['tau_mean']:.3f}, 95 % below {r_['tau_q95']:.3f}; P(tau < 0.01) = {r_['p_tau_below_001']:.3f};"
          f" predictive sd {r_['pred_sd']:.3f} %; {r_['n_divergent']} divergent; R-hat {r_['rhat_log_tau']:.3f}, ESS of log tau {r_['ess_log_tau']:.0f},"
          f" smallest log tau {r_['min_log_tau']:.1f}")
    div = extra["diverging"].ravel()
    dev = (post["theta"][:, :, 6] - post["mu"]).ravel()
    ax.plot(dev[~div], np.log(post["tau"]).ravel()[~div], ".", ms=2, alpha=0.4); ax.plot(dev[div], np.log(post["tau"]).ravel()[div], "r.", ms=4)
    ax.set_title(label); ax.set_xlabel("theta_7 - mu (percent)")
axes[0].set_ylabel("log tau"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The two runs sample the same posterior. Why does the centred one report divergences, and what do the plot and the column "P(tau < 0.01)" say about the draws it returned? Would you always prefer the non-centred form?

# %% [markdown] solution
# **Answer.** In the centred form the prior of $\theta_j$ given $\tau$ has width $\tau$. Where $\tau$ is small, all eight $\theta_j$ are confined to a narrow neighbourhood of $\mu$; where it is large, they are free. Plotted against $\log\tau$ the region of appreciable density is a funnel, and the curvature of $-\log\pi$ across its neck grows as $1/\tau^2$. One step size cannot serve both the mouth and the neck: the step adapted to the bulk is unstable in the neck, trajectories that enter it diverge (the red points sit at the tip of what the chain reached), and the chain turns back. The returned draws are therefore missing the small values of $\tau$: not one of 4000 draws lies below 0.01, where the grid has 7.4 % of the probability, the smallest $\log\tau$ reached is $-4.5$, and the session estimates are shrunk too little. Here $\hat R = 1.05$ and an effective sample size of 92 are poor as well, but they would pass a lenient check; the 176 divergences are the specific warning, and they are not a nuisance to be tuned away but a statement that part of the posterior was not sampled. In the non-centred form the sampler sees $z_j$, $\mu$ and $\log\tau$, which are nearly independent a priori whatever $\tau$ is; the funnel has been moved into the deterministic map $\theta = \mu + \tau z$, and the sampler reaches $\log\tau$ of $-8$ and below without trouble (one divergence in 4000).
#
# Not always. The non-centred form is the better one when the data say little about each $\theta_j$ compared with the population (small $\tau$ relative to $s_j$, few observations per group), as here. When each group is measured precisely, the likelihood ties $\theta_j = \mu + \tau z_j$ to $y_j$, and it is the non-centred variables that become strongly dependent on $\tau$; then the centred form samples better. The geometry depends on the data, so the diagnostics have to be read for each data set.

# %% [markdown]
# ## Part B — Your own calibration sessions, sampled with NUTS
#
# **Own data, about 45 min.** Every calibration entry of your manifest that has frames from both cameras gives one value of the ratio of the two cameras' responses,
#
# $$\rho_j = \frac{S_{\text{in},j}/L_{\text{in},j}}{S_{\text{out},j}/L_{\text{out},j}},$$
#
# with $S$ the dark-corrected mean signal and $L$ the band radiance from the spectrometer. This ratio is the differential quantity of Week 1.6. Work with its deviation from the mean over entries, in percent: $y_j = 100\,(\rho_j/\bar\rho - 1)$.
#
# - **Uncertainty of one entry.** $s_j^2$ = the relative scatter of the frame means of both cameras, divided by the number of frames, plus $u_\text{ratio}^2$: the error of the *ratio* of the two reference radiances that differs from entry to entry. `U_RATIO` below is an **assumption** (0.05 %), to be replaced by your own figure; an error of the spectrometer common to both bands cancels in the ratio and is not in it.
# - **Model.** The hierarchical model of A6 with the same priors, $\mu \sim \mathcal N(0, 1)$ and $\tau \sim$ half-normal(0.5), in percent. Which way of writing it samples well depends on the data, and your data are not those of A6. So write it a **third** way, which has no funnel at all: integrate the $\theta_j$ out by hand, $y_j \mid \mu, \tau \sim \mathcal N(\mu, s_j^2 + \tau^2)$ (Week 1.10), sample only $\mu$ and $\tau$, and draw each $\theta_j$ afterwards from its conditional $\mathcal N\big((1 - B_j)y_j + B_j\mu,\ (1 - B_j)s_j^2\big)$ with $B_j = s_j^2/(s_j^2 + \tau^2)$. It is run with a target acceptance of 0.95 (a smaller step than the default 0.8 gives). The cell also runs the non-centred form of A6 with default settings, for comparison, and the grid of A6.
# - The stand-in has three radiance levels taken in one session. They are treated as three sessions here so that the code runs; with your data, use one entry per session.
#
# Report the posterior of $\tau$, the divergences, and the predictive standard deviation of the next session's deviation: the differential calibration term of the budget of $F$ for the next flight.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
U_RATIO = 0.05                                       # percent; ASSUMED entry-to-entry error of the ratio of the reference radiances
levels = data.load_calibration()
by_level = {}
for lv in levels:
    by_level.setdefault(lv.level, {})[lv.camera] = lv
pairs = {name: cams for name, cams in by_level.items() if "in" in cams and "out" in cams}
own = dict(standin=data.using_standin(), u_ratio=U_RATIO, n_sessions=len(pairs))

def session_ratio(cams):
    """Ratio of the two responses for one calibration entry and its relative standard uncertainty from frame noise."""
    # >>> SOLUTION
    resp, rel_var = {}, 0.0
    for cam in ("in", "out"):
        lv = cams[cam]
        m = lv.roi_means()
        signal = m.mean() - lv.dark_level()
        resp[cam] = signal / lv.radiance_ref
        if len(m) > 1:
            rel_var += m.var(ddof=1) / len(m) / signal**2
    return resp["in"] / resp["out"], float(np.sqrt(rel_var))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def hier_marginal(y, s):
    # >>> SOLUTION
    mu = numpyro.sample("mu", dist.Normal(0.0, MU_SD))
    tau = numpyro.sample("tau", dist.HalfNormal(TAU_SCALE))
    with numpyro.plate("sessions", len(s)):
        numpyro.sample("y", dist.Normal(mu, jnp.sqrt(s**2 + tau**2)), obs=y)
    # === STUB
    #| raise NotImplementedError("TODO")   # only mu and tau are sampled
    # <<< END

def draw_theta(post, y, s):
    """One draw of every theta_j for each posterior draw of (mu, tau); returns shape (chains, draws, J)."""
    # >>> SOLUTION
    tau, mu = post["tau"][..., None], post["mu"][..., None]
    B = s**2 / (s**2 + tau**2)
    return (1 - B) * y + B * mu + np.sqrt(1 - B) * s * rng.standard_normal(B.shape)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if len(pairs) >= 2:
    rho, u_frames = map(np.array, zip(*[session_ratio(c) for c in pairs.values()]))
    y_own = 100 * (rho / rho.mean() - 1)
    s_own = np.sqrt((100 * u_frames) ** 2 + U_RATIO**2)
    grid_own = tau_grid_posterior(y_own, s_own)
    own.update(y=y_own.tolist(), s=s_own.tolist(), u_frames_percent=(100 * u_frames).tolist(), scatter=float(y_own.std(ddof=1)), grid=grid_own)
    print(f"{len(pairs)} entries; deviations (percent): {np.round(y_own, 4)}; uncertainties: {np.round(s_own, 4)} (frame noise alone: {np.round(100 * u_frames, 4)})")
    print(f"grid:        tau median {grid_own['tau_median']:.3f} %, 95 % below {grid_own['tau_q95']:.3f} %; predictive sd of the next session {grid_own['pred_sd']:.3f} %")
    for label, model, accept in (("marginal", hier_marginal, 0.95), ("noncentred", hier_noncentred, 0.8)):
        post, extra = run_nuts(model, jnp.asarray(y_own), jnp.asarray(s_own), seed=3, target_accept_prob=accept)
        if "theta" not in post:
            post["theta"] = draw_theta(post, y_own, s_own)
        own[label] = summarise_hier(post, extra)
        r_ = own[label]
        print(f"{label:11s}: tau median {r_['tau_median']:.3f} %, 95 % below {r_['tau_q95']:.3f} %; predictive sd {r_['pred_sd']:.3f} %;"
              f" {r_['n_divergent']} divergent, R-hat {r_['rhat_log_tau']:.3f}, ESS of log tau {r_['ess_log_tau']:.0f}")
    own["pred_sd_of_F"] = float(own["marginal"]["pred_sd"] / 100 * (L_IN + D_TRUE * L_OUT) / (2 * (1 - D_TRUE)))
    print(f"observed scatter of the entries {own['scatter']:.4f} %; session estimates {np.round(own['marginal']['theta_mean'], 4)} +- {np.round(own['marginal']['theta_sd'], 4)} %")
    print(f"next flight: differential calibration term {own['marginal']['pred_sd']:.3f} % times 103.6 = {own['pred_sd_of_F']:.3f} in F (default scene, F = 1.5)")
else:
    own["skipped"] = "fewer than two calibration entries with frames from both cameras"
    print(own["skipped"])
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - How does the 95 % bound on $\tau$ compare with the scatter your entries actually show? What would it take to bring it down: more sessions, or better sessions?
# - Change `U_RATIO` by a factor of 3 in each direction, and the scale of the prior on $\tau$ by a factor of 2. Which of your conclusions is the data's and which is the prior's?
# - Which form had divergences on your data, and does it agree with the grid? If your sessions are many and precise, run `hier_centred` as well.
# - The last line multiplies the predictive standard deviation by the differential gain of Week 1.6 (103.6 per unit relative error, default scene). Is the next flight's calibration term within 10 % of $F$?

# %% [markdown] solution
# **Pointers.** With the stand-in the three entries agree to a few thousandths of a percent, far better than the assumed 0.05 % of each, and still the posterior of $\tau$ reaches up to about 0.3 %: three values cannot exclude a between-session spread several times their own uncertainty (Week 1.6 found the same from the frequentist side), and the upper end of the posterior is set by the prior's scale, which a change of that scale shows at once. The predictive standard deviation for the next session is therefore dominated by what is *not known* about $\tau$: about 0.16 %, some thirty times the observed scatter, and above the 0.145 % that Week 1.6 allows for 10 % of $F$ (it is 0.164 in $F$, or 11 %). Three agreeing sessions do not demonstrate that the requirement is met. More sessions are what brings the bound down: for $\tau$ well above the $s_j$ the likelihood falls as $\tau^{-(J-1)}$, so each additional session sharpens it, while better sessions only lower the floor.
#
# On the sampler: the form that won in A6 is not the winner here. The posterior of $\tau$ now spans two regimes, $\tau \ll s_j$ (where the non-centred form is the natural one) and $\tau \gg s_j$ (where the data pin each $\theta_j$ and the non-centred variables $z_j = (\theta_j - \mu)/\tau$ are squeezed into a funnel of their own). The non-centred run reports 42 divergences and its upper tail of $\tau$ is short: a 95 % bound of 0.24 % where the grid has 0.29 %, and a predictive standard deviation of 0.13 % against 0.16 %, too small, which is the unsafe direction. The marginal form has no $\theta_j$ left to squeeze: no divergences in this run, and agreement with the grid within its Monte Carlo error. It is not immune (the width of $\mu$ still grows with $\tau$, a shallow funnel of its own, and a few divergences can appear with another seed), so the count of divergences is not the comparison to rely on; the agreement with the grid is. When part of a model can be integrated by hand, do it. The stand-in has no real session-to-session variation at all (its three levels were recorded in one sitting and the spectrometer's error is common to them), so its honest summary is: $\tau$ is compatible with zero and bounded only weakly. Whether 0.05 % is right for your reference is for you to establish.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
