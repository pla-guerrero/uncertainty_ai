# %% [markdown]
# # Lab 3.13 — Active learning, Bayesian optimisation, experimental design
#
# **Practice, 6 h.** Part A (from scratch): BALD in both forms (40 min); active learning of an emulator of the teaching radiative-transfer model (2 h); when active selection does not help, and what it does to an error estimate (50 min). Part B (with scikit-learn): expected improvement and a small Bayesian optimisation (50 min). Part C: expected information gain, the nested Monte Carlo bias, and the design of your own campaign (1 h 40 min).
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.13` marks it.
#
# The radiative transfer is the synthetic oxygen band of `uqcourse.spectra`, a teaching model. Drift, look noise, prior widths and reference scatter in Parts B and C are **assumed values**, stated where they are used.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from scipy.linalg import cho_factor, cho_solve

from uqcourse import data, spectra
from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. BALD, two forms, one number
#
# A binary label $y$ (say, "sunlit or shaded") is modelled by logistic regression with radial-basis features, and the posterior of the weights is represented by samples. The labelled data sit at $x < 0$. Around $x = -2$ the two classes genuinely mix: many labels, half of them positive. At $x > 1$ there are no labels.
#
# Implement, in nats, from an array `p` of shape (samples, candidates) with $p_{sj} = P(y = 1 \mid x_j, \theta_s)$:
#
# - the entropy of the averaged prediction, $H[y \mid x, \mathcal D]$;
# - BALD as $H[y \mid x, \mathcal D] - \mathbb E_\theta H[y \mid x, \theta]$;
# - BALD as the expected reduction of the entropy of $\theta$. With equally weighted samples the prior over samples is uniform, and a label $y$ reweights sample $s$ in proportion to $p(y \mid x, \theta_s)$; the reduction is the entropy of the uniform weights minus the expected entropy of the new weights.

# %%
def h2(p):
    """Binary entropy in nats."""
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)

def bald_predictive(p):
    """Form 1: entropy of the mean prediction minus mean entropy of the predictions."""
    # >>> SOLUTION
    return h2(p.mean(0)) - h2(p).mean(0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def bald_parameter(p):
    """Form 2: entropy of the (uniform) sample weights minus the expected entropy after seeing y."""
    # >>> SOLUTION
    S = p.shape[0]
    out = np.zeros(p.shape[1])
    for lik in (p, 1 - p):                         # y = 1, y = 0
        prob = lik.mean(0)                         # p(y | x, D)
        w = lik / lik.sum(0)                       # new weights of the samples
        ent = -np.sum(w * np.log(np.clip(w, 1e-300, None)), axis=0)
        out += prob * (np.log(S) - ent)
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(3131)
CENTRES = np.linspace(-4, 4, 9)
phi = lambda x: np.exp(-0.5 * (np.asarray(x)[:, None] - CENTRES) ** 2)
x_lab = np.concatenate([rng.uniform(-4, -3, 40), rng.normal(-2, 0.25, 160), rng.uniform(-1, 0, 40)])
p_lab = np.where(x_lab < -3, 0.03, np.where(x_lab < -1, 0.5, 0.97))
y_lab = (rng.random(len(x_lab)) < p_lab).astype(float)

def laplace_logistic(Phi, y, prior_sd=2.0, iters=50):
    """Gaussian (Laplace, Week 1.14) approximation to the posterior of the weights."""
    w = np.zeros(Phi.shape[1])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-Phi @ w))
        H = (Phi.T * (q * (1 - q))) @ Phi + np.eye(len(w)) / prior_sd**2
        w = w + np.linalg.solve(H, Phi.T @ (y - q) - w / prior_sd**2)
    return w, np.linalg.inv(H)

w_map, V_lap = laplace_logistic(phi(x_lab), y_lab)
x_cand = np.linspace(-4, 4, 161)
theta_s = rng.multivariate_normal(w_map, V_lap, 4000)
p_s = 1 / (1 + np.exp(-theta_s @ phi(x_cand).T))
H_pred, b1, b2 = h2(p_s.mean(0)), bald_predictive(p_s), bald_parameter(p_s)
i_mix = int(np.argmin(np.abs(x_cand + 2)))
results["a1"] = dict(max_diff=float(np.abs(b1 - b2).max()), H_mix=float(H_pred[i_mix]), bald_mix=float(b1[i_mix]),
                     x_bald=float(x_cand[np.argmax(b1)]), bald_max=float(b1.max()), H_at_bald=float(H_pred[np.argmax(b1)]))
print(f"largest difference of the two forms: {results['a1']['max_diff']:.1e} nat")
print(f"mixed region x = -2: predictive entropy {H_pred[i_mix]:.3f}, BALD {b1[i_mix]:.4f} nat   (ln 2 = {np.log(2):.3f})")
print(f"BALD is largest at x = {x_cand[np.argmax(b1)]:+.2f}: {b1.max():.3f} nat, predictive entropy there {H_pred[np.argmax(b1)]:.3f}")

# few posterior samples, as with a handful of dropout passes or ensemble members
i_far = int(np.argmax(b1))
small = {}
for S in (5, 20, 100):
    est = np.array([bald_predictive(p_s[rng.integers(0, 4000, S)][:, [i_far]])[0] for _ in range(3000)])
    small[str(S)] = float(est.mean())
results["a1"]["few_samples"] = small
print("BALD at that point estimated from S posterior samples (mean of 3000 estimates):",
      ", ".join(f"S = {k}: {v:.3f}" for k, v in small.items()), f"; all 4000: {b1[i_far]:.3f}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(x_cand, H_pred, label="predictive entropy"); ax.plot(x_cand, b1, label="BALD")
ax.plot(x_lab, np.full_like(x_lab, -0.03), "|", color="k", ms=6, label="labelled")
ax.set_xlabel("x"); ax.set_ylabel("nat"); ax.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** At $x = -2$ the predictive entropy is close to its maximum and BALD is close to zero. Say what each number means. Why does a small number of posterior samples make BALD too small?

# %% [markdown] solution
# **Answer.** At $x = -2$ the next label is a coin toss, and the model knows that it is: all posterior samples agree on $p \approx 0.5$. The entropy is in the outcome and no label reduces it. BALD subtracts exactly that part, and what is left is the disagreement between samples. At the unlabelled end the samples disagree, each being fairly sure, and a label there removes samples. With $S$ samples the mean prediction $\bar p$ scatters around the true posterior mean; the entropy is concave, so $\mathbb E\,H(\bar p) \le H(\mathbb E\,\bar p)$ and the first term is too small on average, while the second is unbiased. An ensemble of five understates BALD, and by different amounts at different candidates.

# %% [markdown]
# ## A2. Active learning of the emulator
#
# **The simulator.** Band depth $d(\mathbf x)$ of the synthetic O$_2$-A band seen through a Gaussian filter, as a function of $\mathbf x$ = (solar zenith angle 10–70°, filter centre 757–764 nm, filter width 0.5–2.5 nm). It is run as a Monte Carlo radiative-transfer code would be: 200 wavelengths are drawn from the filter's response and the transmittance is averaged. The standard error $\sigma(\mathbf x) = \sqrt{\mathrm{Var}[T]/200 + 0.002^2}$ depends strongly on the input: almost nothing on the continuum, where the transmittance is flat, and a few hundredths inside the band. The 0.002 is an assumed numerical floor, and $\sigma(\mathbf x)$ is taken as known (a Monte Carlo code can report it).
#
# **The emulator.** A Gaussian process (Week 2.1) with a Matérn-5/2 kernel and one length-scale per input; hyperparameters by penalised marginal likelihood, refitted every ten runs.
#
# **The task.** Twelve random runs to start, then sixty chosen one at a time from a pool of 400. Target: 300 points drawn from the same uniform distribution. Score: root-mean-square error of the emulator's mean against the noise-free $d$ on the target.
#
# Write the five acquisition scores. `v` is the posterior variance of $f$ at the pool points, `s2` the noise variance there, and `C_tp` the posterior covariance between target points (rows) and pool points (columns).
#
# - `random`;
# - `total`: the predictive variance of a run, $v + \sigma^2$ ("uncertainty sampling");
# - `epistemic`: $v$ alone;
# - `bald`: the information a run carries about $f$, $\tfrac12\ln(1 + v/\sigma^2)$;
# - `ivr`: integrated variance reduction, the drop of the posterior variance summed over the target if the run is made, $\sum_t C_{tp}^2/(v + \sigma^2)$.

# %%
WL = spectra.grid(750.0, 772.0, 0.002)
TAU = spectra.o2_optical_depth(WL)
LO, HI = np.array([10.0, 757.0, 0.5]), np.array([70.0, 764.0, 2.5])
N_RAYS, FLOOR, D_MEAN = 200, 0.002, 0.8            # D_MEAN: constant prior mean of the emulator

def simulator(U):
    """Noise-free band depth and standard error of one Monte Carlo run, for inputs U in the unit cube."""
    X = LO + U * (HI - LO)
    d, sd = np.empty(len(X)), np.empty(len(X))
    for i, (sza, c, fw) in enumerate(X):
        sel = slice(*np.searchsorted(WL, [c - 2 * fw, c + 2 * fw]))
        w = spectra.gaussian_response(WL[sel], c, fw)
        w /= w.sum()
        T = np.exp(-spectra.airmass(sza) * TAU[sel])
        d[i] = w @ T
        sd[i] = np.sqrt(max(w @ T**2 - d[i] ** 2, 0.0))
    return d, np.sqrt(sd**2 / N_RAYS + FLOOR**2)

def kernel(A, B, th):
    """Matérn 5/2; th = log(amplitude, three length-scales)."""
    amp, ell = np.exp(th[0]), np.exp(th[1:])
    r = np.sqrt(5 * (((A[:, None] - B[None]) / ell) ** 2).sum(-1))
    return amp**2 * (1 + r + r**2 / 3) * np.exp(-r)

def fit_gp(U, y, sn, th0):
    """Maximise the marginal likelihood with weak log-normal priors on the hyperparameters."""
    def objective(th):
        K = kernel(U, U, th) + np.diag(sn**2 + 1e-10)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e6
        penalty = 0.5 * (th[0] - np.log(0.3)) ** 2 + 0.5 * np.sum((th[1:] - np.log(0.4)) ** 2)
        return 0.5 * y @ cho_solve(c, y) + np.log(np.diag(c[0])).sum() + penalty
    return optimize.minimize(objective, th0, method="L-BFGS-B", options=dict(maxiter=30)).x

def posterior(U, y, sn, Z, th):
    """Posterior mean and covariance of f at Z."""
    c = cho_factor(kernel(U, U, th) + np.diag(sn**2 + 1e-10), lower=True)
    Ks = kernel(Z, U, th)
    return Ks @ cho_solve(c, y), kernel(Z, Z, th) - Ks @ cho_solve(c, Ks.T)

def acquisition(name, v, s2, C_tp, rng):
    """Score of each pool point; the largest is run next."""
    # >>> SOLUTION
    if name == "random":
        return rng.random(len(v))
    if name == "total":
        return v + s2
    if name == "epistemic":
        return v
    if name == "bald":
        return 0.5 * np.log1p(v / s2)
    if name == "ivr":
        return (C_tp**2).sum(0) / (v + s2)
    raise ValueError(name)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# %% [markdown]
# The loop. The pool, the noise and the twelve starting runs are the same for all strategies at a given seed, so strategies can be compared in pairs. Adding one run updates the joint posterior of pool and target by one rank; write that update (it is the scalar Kalman update of Week 2.5).

# %%
def condition(m, C, j, y_j, s2_j):
    """Posterior mean and covariance after observing y_j = f_j + noise of variance s2_j."""
    # >>> SOLUTION
    gain = C[:, j] / (C[j, j] + s2_j)
    return m + gain * (y_j - m[j]), C - np.outer(gain, C[:, j])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N0, N1, M_POOL, M_TGT, REFIT = 12, 72, 400, 300, 10
SNAP, N_CAL = 30, 39                                 # state kept at 30 runs; size of the calibration sets in A3

def make_problem(seed, target=None):
    """Pool, target and one noisy run per point. target=(lo, hi) restricts the target box (unit cube)."""
    r = np.random.default_rng(seed)
    U = r.random((M_POOL + M_TGT, 3))
    if target is not None:
        U[M_POOL:] = target[0] + U[M_POOL:] * (target[1] - target[0])
    d, sn = simulator(U)
    return dict(U=U, d=d, sn=sn, y=d + sn * np.random.default_rng(10_000 + seed).standard_normal(len(d)))

def run(name, pb, seed, n1=N1):
    """Active-learning loop; returns the learning curve and the states at SNAP and at the last run."""
    U, d, sn, y = pb["U"], pb["d"], pb["sn"], pb["y"] - D_MEAN
    r = np.random.default_rng(20_000 + seed)
    tgt = np.arange(M_POOL, len(U))
    idx = list(range(N0))
    th = fit_gp(U[idx], y[idx], sn[idx], np.log([0.3, 0.4, 0.4, 0.4]))
    m, C = posterior(U[idx], y[idx], sn[idx], U, th)
    curve, states = [np.sqrt(np.mean((m[tgt] + D_MEAN - d[tgt]) ** 2))], {}
    while len(idx) < n1:
        pool = np.setdiff1d(np.arange(M_POOL), idx)
        v = np.maximum(C[pool, pool], 1e-12)
        j = int(pool[np.argmax(acquisition(name, v, sn[pool] ** 2, C[np.ix_(tgt, pool)] if name == "ivr" else None, r))])
        m, C = condition(m, C, j, y[j], sn[j] ** 2)
        idx.append(j)
        if len(idx) % REFIT == 0:
            th = fit_gp(U[idx], y[idx], sn[idx], th)
            m, C = posterior(U[idx], y[idx], sn[idx], U, th)
        curve.append(np.sqrt(np.mean((m[tgt] + D_MEAN - d[tgt]) ** 2)))
        if len(idx) in (SNAP, n1):
            th_s = fit_gp(U[idx], y[idx], sn[idx], th) if len(idx) % REFIT else th
            states[len(idx)] = dict(idx=np.array(idx), th=th_s)
    return dict(curve=np.array(curve), idx=np.array(idx), states=states)

STRATEGIES = ["random", "total", "epistemic", "bald", "ivr"]
N_SEEDS = 12
problems = [make_problem(s) for s in range(N_SEEDS)]
runs = {nm: [run(nm, problems[s], s) for s in range(N_SEEDS)] for nm in STRATEGIES}

def summarise(runs_):
    """Mean, seed-to-seed sd at 30, 50, 72 runs, and the paired difference from random."""
    out = {}
    ref = np.array([q["curve"] for q in runs_["random"]])
    for nm, rr in runs_.items():
        c = np.array([q["curve"] for q in rr])
        out[nm] = {str(n): dict(mean=float(c[:, n - N0].mean()), sd=float(c[:, n - N0].std(ddof=1)),
                                diff=float((c - ref)[:, n - N0].mean()),
                                se_diff=float((c - ref)[:, n - N0].std(ddof=1) / np.sqrt(len(c))),
                                wins=int(np.sum(c[:, n - N0] < ref[:, n - N0]))) for n in (12, 30, 50, 72)}
    return out

def show(tab, n_seeds):
    print(f"{'strategy':10s}" + "".join(f"{'n = ' + n:>24s}" for n in ("30", "50", "72")))
    for nm, row in tab.items():
        print(f"{nm:10s}" + "".join(f"{row[n]['mean']:10.4f} ± {row[n]['sd']:.4f} ({row[n]['wins']:2d})" for n in ("30", "50", "72")))
    print(f"mean ± seed-to-seed sd over {n_seeds} seeds; in brackets: seeds in which the strategy beats random")

results["a2"] = summarise(runs)
results["a2_noise_of_chosen"] = {nm: float(np.mean([problems[s]["sn"][runs[nm][s]["idx"][N0:]].mean() for s in range(N_SEEDS)])) for nm in STRATEGIES}
results["a2_noise_range"] = [float(q) for q in np.quantile(np.concatenate([p["sn"][:M_POOL] for p in problems]), [0.05, 0.5, 0.95])]
print("RMSE at the 12 starting runs:", round(results["a2"]["random"]["12"]["mean"], 4))
show(results["a2"], N_SEEDS)
print("mean noise sd of the chosen runs:", {k: round(v, 4) for k, v in results["a2_noise_of_chosen"].items()},
      " pool 5/50/95 %:", np.round(results["a2_noise_range"], 4))
for nm in ("total", "bald", "ivr"):
    q = results["a2"][nm]
    print(f"{nm:6s} minus random, paired: " + ", ".join(f"n = {n}: {q[n]['diff']:+.4f} ± {q[n]['se_diff']:.4f}" for n in ("30", "50", "72")))
c_r = np.mean([q["curve"] for q in runs["random"]], axis=0)
results["a2_runs_to_match"] = {nm: int(N0 + np.argmax(np.mean([q["curve"] for q in runs[nm]], axis=0) <= c_r[-1])) for nm in ("total", "ivr")}
print("runs at which the mean curve first reaches the error of 72 random runs:", results["a2_runs_to_match"])

fig, ax = plt.subplots(figsize=(7, 4))
for nm in STRATEGIES:
    c = np.array([q["curve"] for q in runs[nm]])
    line, = ax.plot(np.arange(N0, N1 + 1), c.mean(0), label=nm)
    ax.fill_between(np.arange(N0, N1 + 1), c.min(0), c.max(0), color=line.get_color(), alpha=0.08)
ax.set_yscale("log"); ax.set_xlabel("simulator runs"); ax.set_ylabel("RMSE of the emulator"); ax.legend()
ax.set_title("mean over seeds; bands from smallest to largest"); plt.show()

# %% [markdown]
# **When BALD and the variance rules coincide.** Replace the input-dependent noise by a constant one. Without running anything: what does BALD choose compared with `total` and `epistemic`? Check it on one posterior.

# %%
# >>> SOLUTION
_pb, _st = problems[0], runs["random"][0]["states"][N1]
_v = np.diag(posterior(_pb["U"][_st["idx"]], _pb["y"][_st["idx"]], _pb["sn"][_st["idx"]], _pb["U"][:M_POOL], _st["th"])[1])
_s2 = np.full(M_POOL, 0.02**2)
orders = [np.argsort(acquisition(nm, _v, _s2, None, None)) for nm in ("total", "epistemic", "bald")]
same_order = bool(all(np.array_equal(orders[0], o) for o in orders[1:]))
# === STUB
#| same_order = ...   # TODO: True if the three rules rank all pool points identically under constant noise
# <<< END
results["a2_same_order_constant_noise"] = same_order
print("constant noise: total, epistemic and BALD rank the pool identically:", same_order)

# %% [markdown]
# **Stop and explain.** BALD is the information-theoretic rule, and here it does badly for most of the run. What does it select, and is the calculation wrong? Why does `ivr` do best?

# %% [markdown] solution
# **Answer.** The calculation is right; the question it answers is not ours. BALD measures information about the whole function $f$, in nats. A nat is a fixed *ratio* of standard deviations, and the ratio is largest where the noise is smallest: on the continuum, where the noise is ten times smaller than in the band. A run there gives much information about $f$ and reduces the RMSE little, because the RMSE counts absolute errors and those are largest in the band. The noise of the chosen runs shows it. `total` has the opposite habit: it likes noisy inputs because they are noisy. In this simulator the noisy inputs are also those where $d$ varies, so the habit costs little: `total` and `epistemic` end close together. That is a property of this problem, not of the rule. `ivr` asks for the reduction of the score we use, at the points where we use the emulator. The general rule: write the acquisition for the quantity and the region of interest. With constant noise, BALD, total and epistemic variance are increasing functions of each other, and the comparison "BALD against variance" is empty.

# %% [markdown]
# ## A3. When active selection does not help, and the error estimate it spoils
#
# **(a) The campaign uses a corner of the input space.** The emulator is wanted for zenith angles 30–40°, centres 760.4–761.0 nm and widths 0.8–1.2 nm, and the pool still covers the whole box. Compare `random`, `total`, `bald`, `ivr` (which knows the target) and a fifth strategy that needs no model: draw the sixty runs at random from the target box itself.

# %%
BOX = (((np.array([30.0, 760.4, 0.8]) - LO) / (HI - LO)), ((np.array([40.0, 761.0, 1.2]) - LO) / (HI - LO)))
problems_c = [make_problem(100 + s, BOX) for s in range(N_SEEDS)]
runs_c = {nm: [run(nm, problems_c[s], s) for s in range(N_SEEDS)] for nm in ("random", "total", "bald", "ivr")}
# random draws in the target box: the same loop, with the pool replaced after the 12 starting runs
runs_c["random in box"] = []
for s in range(N_SEEDS):
    pb = problems_c[s]
    U2 = pb["U"].copy()
    U2[N0:M_POOL] = BOX[0] + U2[N0:M_POOL] * (BOX[1] - BOX[0])
    d2, sn2 = simulator(U2)
    y2 = d2 + sn2 * np.random.default_rng(10_000 + 100 + s).standard_normal(len(d2))
    runs_c["random in box"].append(run("random", dict(U=U2, d=d2, sn=sn2, y=y2), s))
results["a3_target"] = summarise(runs_c)
results["a3_target_sd"] = float(np.mean([p["d"][M_POOL:].std() for p in problems_c]))
print(f"spread (sd) of d over the target box: {results['a3_target_sd']:.4f}")
show(results["a3_target"], N_SEEDS)
q = results["a3_target"]["total"]
print("total minus random, paired: " + ", ".join(f"n = {n}: {q[n]['diff']:+.4f} ± {q[n]['se_diff']:.4f}" for n in ("30", "50", "72")))
edge = lambda U: float(np.mean(np.any((U < 0.1) | (U > 0.9), axis=1)))
results["a3_edge"] = {nm: float(np.mean([edge(problems_c[s]["U"][runs_c[nm][s]["idx"][N0:]]) for s in range(N_SEEDS)])) for nm in ("random", "total", "ivr")}
print("share of chosen runs in the outer tenth of at least one input:", {k: round(v, 2) for k, v in results["a3_edge"].items()})

# %% [markdown]
# **(b) The chosen points as a test set.** The sixty chosen runs have residuals, so it is tempting to read the emulator's error off them, or to calibrate a conformal interval on them (Week 2.11). For each strategy of A2:
#
# 1. compute the **leave-one-out** RMSE of the training runs, after 30 and after 72 runs. For a GP with fixed hyperparameters the leave-one-out residual is $[K_y^{-1}\mathbf y]_i/[K_y^{-1}]_{ii}$. Compare with the RMSE against *noisy* new runs at the target points;
# 2. hold the emulator at 30 runs, let the rule choose 39 further runs, and use their residuals as conformal calibration scores for a 90 % interval ($k = \lceil 40 \times 0.9\rceil = 36$ of 39). Compare the coverage of noisy runs at target points with the coverage obtained from 39 fresh runs at random inputs. Do it for absolute residuals, and for residuals divided by the emulator's predictive standard deviation $\sqrt{v + \sigma^2}$.

# %%
def loo_residuals(U, y, sn, th):
    """Leave-one-out residuals of the GP with fixed hyperparameters."""
    # >>> SOLUTION
    Ki = np.linalg.inv(kernel(U, U, th) + np.diag(sn**2 + 1e-10))
    return Ki @ y / np.diag(Ki)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conformal_halfwidth(scores, alpha=0.10):
    """Split-conformal quantile of absolute residuals."""
    # >>> SOLUTION
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.inf if k > len(scores) else float(np.sort(scores)[k - 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def more_points(name, pb, C, idx, k, seed):
    """Let the rule choose k further runs, with the emulator held at the runs idx."""
    r = np.random.default_rng(30_000 + seed)
    idx, new = list(idx), []
    tgt = np.arange(M_POOL, len(pb["U"]))
    for _ in range(k):
        pool = np.setdiff1d(np.arange(M_POOL), idx + new)
        j = int(pool[np.argmax(acquisition(name, np.maximum(C[pool, pool], 1e-12), pb["sn"][pool] ** 2,
                                          C[np.ix_(tgt, pool)] if name == "ivr" else None, r))])
        C = condition(np.zeros(len(C)), C, j, 0.0, pb["sn"][j] ** 2)[1]      # the covariance needs no observation
        new.append(j)
    return np.array(new)

results["a3_loo"], results["a3_conformal"] = {}, {}
tgt = np.arange(M_POOL, M_POOL + M_TGT)
fresh = []                                                                    # calibration runs at random inputs, one set per seed
for s in range(N_SEEDS):
    r = np.random.default_rng(40_000 + s)
    U_f = r.random((N_CAL, 3))
    d_f, sn_f = simulator(U_f)
    fresh.append(dict(U=U_f, sn=sn_f, y=d_f + sn_f * r.standard_normal(N_CAL)))
for nm in STRATEGIES:
    loo = {n: ([], []) for n in (SNAP, N1)}
    quiet = []
    cov = {k: [] for k in ("abs_chosen", "abs_fresh", "std_chosen", "std_fresh")}
    for s in range(N_SEEDS):
        pb, fr = problems[s], fresh[s]
        y = pb["y"] - D_MEAN
        for n in (SNAP, N1):
            st = runs[nm][s]["states"][n]
            ix = st["idx"]
            m, C = posterior(pb["U"][ix], y[ix], pb["sn"][ix], np.vstack([pb["U"], fr["U"]]), st["th"])
            loo[n][0].append(np.sqrt(np.mean(loo_residuals(pb["U"][ix], y[ix], pb["sn"][ix], st["th"]) ** 2)))
            loo[n][1].append(np.sqrt(np.mean((y[tgt] - m[tgt]) ** 2)))
            if n == SNAP:
                M_ = len(pb["U"])
                j = more_points(nm, pb, C[:M_, :M_], ix, N_CAL, s)
                quiet.append([np.mean(pb["sn"][ix[N0:]] < 0.01), np.mean(pb["sn"][j] < 0.01), np.mean(pb["sn"][tgt] < 0.01)])
                sd = np.sqrt(np.maximum(np.diag(C), 0) + np.concatenate([pb["sn"], fr["sn"]]) ** 2)
                res = np.abs(np.concatenate([y, fr["y"] - D_MEAN]) - m)
                for lab, w in (("abs", np.ones_like(sd)), ("std", sd)):
                    for src, pts in (("chosen", j), ("fresh", np.arange(M_, M_ + N_CAL))):
                        cov[f"{lab}_{src}"].append(np.mean(res[tgt] <= conformal_halfwidth(res[pts] / w[pts]) * w[tgt]))
    results["a3_loo"][nm] = {str(n): dict(loo=float(np.mean(a)), true=float(np.mean(b)), ratio=float(np.mean(a) / np.mean(b)),
                                          n_below=int(np.sum(np.array(a) < np.array(b)))) for n, (a, b) in loo.items()}
    results["a3_conformal"][nm] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in cov.items()}
    results["a3_conformal"][nm]["quiet_share"] = [float(q) for q in np.mean(quiet, axis=0)]      # first 18 chosen, next 39, target
print("leave-one-out RMSE / RMSE on new runs (ratio of means; in brackets: seeds with the leave-one-out value too small)")
for nm in STRATEGIES:
    print(f"   {nm:10s}" + "".join(f"  n = {n}: {q['loo']:.4f} / {q['true']:.4f} = {q['ratio']:.2f} ({q['n_below']:2d})" for n, q in results["a3_loo"][nm].items()))
print("coverage of a nominal 90 % interval, emulator at 30 runs (mean ± sd over seeds)")
print(f"   {'':10s} {'absolute: chosen':>18s} {'fresh':>15s} {'standardised: chosen':>22s} {'fresh':>15s}")
for nm in STRATEGIES:
    q = results["a3_conformal"][nm]
    print(f"   {nm:10s} " + " ".join(f"{q[k]['mean']:{w}.3f} ± {q[k]['sd']:.3f}" for k, w in (("abs_chosen", 10), ("abs_fresh", 7), ("std_chosen", 14), ("std_fresh", 7))))
print("share of quiet inputs (noise sd below 0.01) among the first 18 chosen runs, the 39 calibration runs, the target:")
print("   " + ";  ".join(f"{nm} " + " / ".join(f"{q:.2f}" for q in results["a3_conformal"][nm]["quiet_share"]) for nm in STRATEGIES))

# %% [markdown]
# **Stop and explain.** In (a), why does spending runs where the model is most uncertain not help? In (b), which assumption of Week 2.11 fails for the chosen points? What does a campaign need in order to have both a good emulator and an honest error?

# %% [markdown] solution
# **Answer.** (a) The largest predictive variance lies near the faces of the pool box, far from the corner that matters: most chosen runs of `total` are in the outer tenth of some input, against half of the random ones. After 72 runs its error in the target box is as large as the spread of $d$ there, so a constant would do as well. `ivr` knows the target and is several times better. Drawing at random inside the box needs no acquisition function and is as good at 30 runs and better at 72. The comparison is not quite even: the pool has about one point inside the box, so `ivr` has to learn from its surroundings. The point stands: what mattered was knowing the target, and choosing cleverly was secondary.
#
# (b) Exchangeability. The chosen points were selected by a function of the input, so their distribution is not that of the target points: a covariate shift, made on purpose (Week 2.12). For the three variance-based rules the leave-one-out error overstates the error on new points, by about one third to one half at 30 runs, because the rules put runs where neighbours are missing. The conformal intervals built on the chosen runs cover somewhat more than 90 %, which is a smaller effect: over-coverage can only use up the remaining 10 %. The direction is not guaranteed. BALD spends its first runs on quiet inputs, whose residuals are small; intervals built on those alone would be far too short (problem P5). Here the danger does not materialise: 85 % of its first 18 choices are quiet, but fewer than half of the 39 calibration runs are, and the length of a 90 % interval is set by the largest residuals, which the noisy half supplies. Dividing the residuals by the predictive standard deviation brings the chosen points back close to 90 %: if the emulator's variance is right, the standardised residual has the same distribution at every input, and selection by input does no harm. That remedy rests on the model. The remedy that does not is a set of runs drawn at random from the target distribution and kept out of the training and of the selection.

# %% [markdown]
# ## B1. Expected improvement and a small Bayesian optimisation
#
# **The design problem.** Which in-band filter gives the smallest uncertainty of $F$? For centre $c$ and width $w$ (both bands have the same width; the continuum band stays at 757.9 nm), take
#
# $$u^2(F) = \frac{\sigma_\text{in}^2 + d^2\sigma_\text{out}^2}{(1 - d)^2} + \Big(G\,\frac{\partial \ln d}{\partial c}\,u_c\Big)^2, \qquad G = \frac{r\,E_\text{in}}{\pi(1 - d)},$$
#
# the camera noise of 400 pixel-frames (signal proportional to the width $w$) and a spectral calibration uncertain by $u_c = 0.02$ nm (**assumed**). Each evaluation of a real design would be a simulation campaign; here it takes a millisecond, so the answer is also known from a dense grid.
#
# Implement the closed-form expected improvement for **minimisation**, $\mathbb E[(y_\text{best} - f)_+]$ with $f \sim \mathcal N(\mu, s^2)$, and check it by Monte Carlo. Then run the optimisation of $\ln u(F)$ with the library's GP.

# %%
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

def expected_improvement(mu, s, best):
    """E[(best - f)_+] for f ~ N(mu, s^2)."""
    # >>> SOLUTION
    s = np.maximum(s, 1e-12)
    z = (best - mu) / s
    return (best - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

f_mc = -3.0 + 0.5 * np.random.default_rng(5).standard_normal(1_000_000)
results["b1_ei"] = dict(closed=float(expected_improvement(-3.0, 0.5, -3.2)), mc=float(np.maximum(-3.2 - f_mc, 0).mean()))
print(f"EI for N(-3, 0.5^2) against a best value of -3.2: closed form {results['b1_ei']['closed']:.4f}, Monte Carlo {results['b1_ei']['mc']:.4f}")

E_SPEC = np.exp(-spectra.airmass(30.0) * TAU)
R_, EOUT, F_, U_C, N_PF = 0.40, 1200.0, 1.5, 0.02, 400

def ln_uF(c, w, u_c=U_C):
    """ln of the standard uncertainty of F for in-band centre c and width w (nm)."""
    def depth(centre):
        g = spectra.gaussian_response(WL, centre, w)
        return g @ E_SPEC / g.sum()
    cont = depth(spectra.OUT_CENTRE)
    d = depth(c) / cont
    slope = (np.log(depth(c + 0.01)) - np.log(depth(c - 0.01))) / 0.02
    L_in, L_out = R_ * d * EOUT / np.pi + F_, R_ * EOUT / np.pi + F_
    var = lambda L: (150 * L * w + 16) / (300 * w) ** 2 / N_PF         # Week 2.4 noise model, signal scaled by w
    G = R_ * d * EOUT / (np.pi * (1 - d))
    return 0.5 * np.log((var(L_in) + d**2 * var(L_out)) / (1 - d) ** 2 + (G * slope * u_c) ** 2)

B_LO, B_HI = np.array([759.0, 0.3]), np.array([763.0, 2.0])
cs, ws = np.linspace(759, 763, 161), np.linspace(0.3, 2.0, 35)
Z = np.array([[ln_uF(c, w) for c in cs] for w in ws])
iw, ic = np.unravel_index(Z.argmin(), Z.shape)
opt = optimize.minimize(lambda q: ln_uF(*q), [cs[ic], ws[iw]], method="Nelder-Mead",
                        options=dict(xatol=1e-4, fatol=1e-6, initial_simplex=[[cs[ic], ws[iw]], [cs[ic] + 0.02, ws[iw]], [cs[ic], ws[iw] + 0.05]]))
best_true = float(min(opt.fun, Z.min()))
results["b1_truth"] = dict(c=float(opt.x[0]), w=float(opt.x[1]), u=float(np.exp(best_true)), u_default=float(np.exp(ln_uF(760.7, 1.0))),
                           u_median=float(np.exp(np.median(Z))), share_within_2x=float(np.mean(Z < best_true + np.log(2))))
Z0 = np.array([[ln_uF(c, w, 0.0) for c in cs] for w in ws])                       # the same without spectral uncertainty
iw0, ic0 = np.unravel_index(Z0.argmin(), Z0.shape)
results["b1_truth"].update(c_noshift=float(cs[ic0]), w_noshift=float(ws[iw0]), share_noshift=float(np.mean(Z0 < Z0.min() + np.log(2))),
                           u_default_noshift=float(np.exp(ln_uF(760.7, 1.0, 0.0))))
print(f"reference: best filter {opt.x[0]:.2f} nm, width {opt.x[1]:.2f} nm, u(F) = {np.exp(best_true):.4f};"
      f" default filter (760.7, 1.0): {results['b1_truth']['u_default']:.3f}; median over the grid {results['b1_truth']['u_median']:.3f}")
print(f"share of the design box within a factor 2 of the optimum: {100 * results['b1_truth']['share_within_2x']:.1f} %;"
      f" without spectral uncertainty: {100 * results['b1_truth']['share_noshift']:.0f} %, optimum {cs[ic0]:.2f} nm, width {ws[iw0]:.2f} nm,"
      f" default filter {results['b1_truth']['u_default_noshift']:.3f}")

# %%
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)     # length-scale bounds reached in early iterations

N_INIT, N_EVAL, N_REP = 8, 40, 10

def bayes_opt(seed, n_eval=N_EVAL):
    """Minimise ln u(F) with a GP and expected improvement; returns best-so-far after each evaluation."""
    r = np.random.default_rng(seed)
    X = r.random((N_INIT, 2))
    y = np.array([ln_uF(*(B_LO + x * (B_HI - B_LO))) for x in X])
    k = ConstantKernel(1.0, (0.05, 50)) * Matern([0.3, 0.3], (0.03, 5), nu=2.5) + WhiteKernel(1e-5, (1e-8, 1e-3))
    while len(y) < n_eval:
        # >>> SOLUTION
        gp = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(X, y)
        cand = np.vstack([r.random((2000, 2)), np.clip(X[np.argmin(y)] + 0.03 * r.standard_normal((500, 2)), 0, 1)])
        mu, s = gp.predict(cand, return_std=True)
        x_new = cand[np.argmax(expected_improvement(mu, s, y.min()))]
        # === STUB
        #| x_new = ...   # TODO: fit the GP, evaluate EI on random candidates (and some near the incumbent), take the best
        # <<< END
        X = np.vstack([X, x_new])
        y = np.append(y, ln_uF(*(B_LO + x_new * (B_HI - B_LO))))
    return np.minimum.accumulate(y), X

def random_search(seed, n_eval=N_EVAL):
    r = np.random.default_rng(seed)
    return np.minimum.accumulate([ln_uF(*(B_LO + x * (B_HI - B_LO))) for x in r.random((n_eval, 2))])

bo = np.array([bayes_opt(s)[0] for s in range(N_REP)])
rs = np.array([random_search(s) for s in range(N_REP)])
rs_big = np.array([random_search(500 + s, 400)[-1] for s in range(N_REP)])
results["b1_bo"] = {lab: dict(median=[float(np.exp(np.median(a[:, n - 1]))) for n in (8, 20, 40)],
                              worst=float(np.exp(a[:, -1].max())), best=float(np.exp(a[:, -1].min()))) for lab, a in (("bo", bo), ("random", rs))}
results["b1_bo"]["random400_median"] = float(np.exp(np.median(rs_big)))
results["b1_bo"]["wins"] = int(np.sum(bo[:, -1] < rs[:, -1]))
for lab in ("bo", "random"):
    q = results["b1_bo"][lab]
    print(f"{lab:7s} best u(F) after 8, 20, 40 evaluations (median of {N_REP}): " + ", ".join(f"{v:.4f}" for v in q["median"]) + f"; range at 40: {q['best']:.4f} to {q['worst']:.4f}")
print(f"random search with 400 evaluations: {results['b1_bo']['random400_median']:.4f};  optimum {np.exp(best_true):.4f};  BO better at 40 in {results['b1_bo']['wins']} of {N_REP}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
im = ax[0].pcolormesh(cs, ws, Z, shading="auto"); plt.colorbar(im, ax=ax[0], label="ln u(F)")
Xb = B_LO + bayes_opt(0)[1] * (B_HI - B_LO)
ax[0].plot(Xb[:, 0], Xb[:, 1], "r.", ms=5); ax[0].set_xlabel("centre (nm)"); ax[0].set_ylabel("width (nm)")
for a, lab in ((bo, "Bayesian optimisation"), (rs, "random")):
    ax[1].plot(np.arange(1, N_EVAL + 1), np.exp(np.median(a, 0)), label=lab)
ax[1].axhline(np.exp(best_true), color="k", lw=0.8); ax[1].set_yscale("log"); ax[1].set_xlabel("evaluations"); ax[1].set_ylabel("best u(F)"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** What makes this landscape hard? What is the GP of a finished optimisation good for, and what not?

# %% [markdown] solution
# **Answer.** The optimum lies in a narrow curved valley where $\partial\ln d/\partial c = 0$: the filter sits at a depth extremum and a spectral shift has no first-order effect (Week 1.7). Away from the valley $u(F)$ is set by the shift term and is many times larger. The valley is a small share of the area, which random search finds rarely, and the GP finds by interpolating the slope towards it. Afterwards the GP is constrained where the search went and not elsewhere: it is a record of the search, and it was not designed to be an emulator of $u(F)$ over the whole box. Its best observed value is a fair estimate here because the evaluations are noise-free; with noisy evaluations the smallest of many noisy values is biased low (the winner's curse), and the incumbent must be evaluated again. The result inherits the assumptions: without the spectral uncertainty the landscape is flat, and the default filter is nearly as good as the best.

# %% [markdown]
# ## C1. Expected information gain: exact, and by nested Monte Carlo
#
# For $\mathbf y = K\mathbf x + \boldsymbol\epsilon$ with Gaussian prior and noise the expected information gain is $\tfrac12\ln\lvert I + S_\epsilon^{-1}KS_aK^\top\rvert$: the information content of Week 2.4. Take independent standardised components, $y_i = \lambda_i\theta_i + \varepsilon_i$ with $\theta_i, \varepsilon_i \sim \mathcal N(0, 1)$: $\mathrm{EIG} = \tfrac12\sum_i\ln(1 + \lambda_i^2)$.
#
# When only the likelihood can be evaluated, the nested estimator is used:
#
# $$\widehat{\mathrm{EIG}} = \frac1N\sum_{n}\Big[\ln p(y_n \mid \theta_n) - \ln\frac1M\sum_{m=1}^M p(y_n \mid \theta'_{nm})\Big].$$
#
# Implement it, and a variant that adds $\theta_n$ itself to the inner average, $\frac1{M+1}\big(p(y_n \mid \theta_n) + \sum_m p(y_n \mid \theta'_{nm})\big)$. Compare both with the exact value and with the predicted bias $\big[\prod_i(1 + \lambda_i^2) - 1\big]/2M$ of the first (derived in the notes) for the two-band camera: one pixel-frame ($\lambda = 1.57$), and the same quantity from 100 pixel-frames ($\lambda = 15.7$).

# %%
from scipy.special import logsumexp

def nested_eig(lam, N, M, rng, include_outer=False):
    """Nested Monte Carlo estimate of the expected information gain in nats, and its standard error."""
    lam = np.atleast_1d(lam)
    # >>> SOLUTION
    th = rng.standard_normal((N, len(lam)))
    y = lam * th + rng.standard_normal((N, len(lam)))
    loglik = lambda t: -0.5 * np.sum((y - lam * t) ** 2, axis=-1)       # constants cancel
    inner = np.array([loglik(rng.standard_normal((N, len(lam)))) for _ in range(M)])
    ll = loglik(th)
    if include_outer:
        inner = np.vstack([inner, ll])
    terms = ll - (logsumexp(inner, axis=0) - np.log(len(inner)))
    return float(terms.mean()), float(terms.std(ddof=1) / np.sqrt(N))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

eig_exact = lambda lam: 0.5 * np.sum(np.log1p(np.atleast_1d(lam) ** 2))
rng = np.random.default_rng(3132)
results["c1"] = {}
for lab, lam in (("one pixel-frame", 1.572), ("100 pixel-frames", 15.72)):
    exact, rows = float(eig_exact(lam)), {}
    print(f"{lab}: exact EIG {exact:.3f} nat = {exact / np.log(2):.2f} bit")
    for M in (4, 16, 64, 256):
        up, se = nested_eig(lam, 20_000, M, rng)
        lowb, se2 = nested_eig(lam, 20_000, M, rng, include_outer=True)
        pred = lam**2 / (2 * M)
        rows[str(M)] = dict(nmc=up, se=se, with_outer=lowb, se_outer=se2, pred_bias=float(pred))
        print(f"   M = {M:3d}: nested {up:7.3f} ± {se:.3f} (bias {up - exact:+.3f}, predicted {pred:+.3f});  with the outer sample {lowb:.3f} ± {se2:.3f} (cap ln(M+1) = {np.log(M + 1):.2f})")
    results["c1"][lab] = dict(exact=exact, rows=rows)

# %% [markdown]
# **Stop and explain.** More outer samples $N$ shrink the error bar. Do they shrink the bias? For 100 pixel-frames the predicted bias at small $M$ is far from the observed one: why, and which of the two estimators would you report?

# %% [markdown] solution
# **Answer.** The bias comes from the logarithm of a noisy average; it depends on $M$ only, and a larger $N$ gives a more precise wrong number. The prediction is the first term of an expansion in the relative variance of the inner average, $\lambda^2/M$ here. It holds when that is small, and for $\lambda = 15.7$ it is about 1 at $M = 256$ and 60 at $M = 4$: the expansion cannot be trusted there, although the sign of the bias is still fixed by Jensen's inequality. An informative experiment is the hard case, because few prior draws explain the data. Report both: the first is high on average, the second is low on average, and the gap shows whether $M$ is large enough. In this linear-Gaussian case neither is needed.

# %% [markdown]
# ## C2. How often to look at the reference panel
#
# The band depth drifts during a flight and a look at a non-fluorescent panel measures it (Weeks 1.7, 2.5). Flight of 21 one-minute slots, $t = 0, \dots, 20$. State: the relative error $\delta(t)$ of the depth in per cent, with the teaching model of Week 2.5, **assumed values**: $\delta(0) \sim \mathcal N(0, 1^2)$, a constant rate with standard deviation 0.03 per cent per minute, and a wandering rate with spectral density $q_c = 4 \times 10^{-4}$:
#
# $$k(t, t') = 1 + 0.03^2\,tt' + q_c\Big(\frac{a^2b}{2} - \frac{a^3}{6}\Big), \qquad a = \min(t, t'),\ b = \max(t, t').$$
#
# A look takes one slot and measures $\delta$ with standard deviation 0.05 per cent. All other slots are flight lines. After the flight $\delta(t)$ is smoothed with all looks.
#
# 1. Write the information of a set of looks about the whole path, and the posterior variance of $\delta$ in all slots.
# 2. Select looks greedily by information, and compare with the best set found by enumeration up to four looks.
# 3. Count the **usable lines**: slots without a look whose posterior standard deviation meets the requirement of 0.147 per cent (10 % of $F$ at the default scene, Week 1.7). How many looks maximise it?

# %%
T = np.arange(21.0)
QC, LOOK_SD, REQ = 4e-4, 0.05, 0.147
_a, _b = np.minimum.outer(T, T), np.maximum.outer(T, T)
K_DRIFT = 1.0 + 0.03**2 * np.outer(T, T) + QC * (_a**2 * _b / 2 - _a**3 / 6)

def info(A, K=K_DRIFT, s2=LOOK_SD**2):
    """Information in nats of looks in slots A about the path."""
    A = list(A)
    # >>> SOLUTION
    return 0.5 * np.linalg.slogdet(np.eye(len(A)) + K[np.ix_(A, A)] / s2)[1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def post_var(A, K=K_DRIFT, s2=LOOK_SD**2):
    """Posterior variance of delta in every slot."""
    A = list(A)
    # >>> SOLUTION
    return np.diag(K) - np.einsum("ij,ji->i", K[:, A], np.linalg.solve(K[np.ix_(A, A)] + s2 * np.eye(len(A)), K[A, :]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def greedy(score, k, n=len(T)):
    """Add k elements one at a time, each time the one with the largest score of the enlarged set."""
    # >>> SOLUTION
    A = []
    for _ in range(k):
        A.append(max((j for j in range(n) if j not in A), key=lambda j: score(A + [j])))
    return A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def usable(A, K=K_DRIFT):
    sd = np.sqrt(post_var(A, K))
    return int(sum(sd[j] < REQ for j in range(len(T)) if j not in A))

rms = lambda A: float(np.sqrt(post_var(A).mean()))
results["c2"] = {}
print(f"{'looks':>5s} {'greedy (information)':>24s} {'nat':>6s} {'best':>6s} {'rms sd %':>9s} | {'best for mean variance':>24s} {'rms sd %':>9s} | {'most usable lines':>20s}")
for k in range(1, 6):
    g = greedy(info, k)
    row = dict(greedy=g, info=float(info(g)), rms=rms(g), usable=usable(g))
    sets = list(itertools.combinations(range(21), k))
    if k <= 4:
        b_i, b_v = max(sets, key=info), min(sets, key=lambda A: post_var(A).mean())
        row.update(best_info=float(info(b_i)), best_set=list(b_i), var_set=list(b_v), var_rms=rms(b_v))
    u_all = [usable(A) for A in sets]
    b_u = sets[int(np.argmax(u_all))]
    row.update(max_usable=int(max(u_all)), usable_set=list(b_u))
    results["c2"][str(k)] = row
    print(f"{k:5d} {str(g):>24s} {row['info']:6.2f} {row.get('best_info', np.nan):6.2f} {row['rms']:9.3f} | {str(row.get('var_set', '-')):>24s} {row.get('var_rms', np.nan):9.3f} | {row['max_usable']:3d} with {str(list(b_u)):>20s}")
results["c2_marginal"] = [float(x) for x in np.diff([0.0] + [results["c2"][str(k)]["info"] for k in range(1, 6)])]
print("information added by each greedy look:", np.round(results["c2_marginal"], 2))

# how the answer depends on the assumed drift
results["c2_sens"] = {}
for fac in (1, 10, 100):
    K_f = 1.0 + 0.03**2 * np.outer(T, T) + fac * QC * (_a**2 * _b / 2 - _a**3 / 6)
    best = [max(usable(A, K_f) for A in itertools.combinations(range(21), k)) for k in range(1, 6)]
    results["c2_sens"][str(fac)] = best
    print(f"q_c x {fac:3d}: most usable lines with 1 to 5 looks: {best}")

# %% [markdown]
# **Where greedy selection fails.** Submodularity needs observations that are independent given the quantity of interest. Take the quantity of interest to be $F$ alone, for one pixel-frame of the two-band camera with priors $r \sim \mathcal N(0.4, 0.1^2)$ and $F \sim \mathcal N(1, 1^2)$ (**assumed**). Compute the information about $F$ from the in-band image, from the continuum image, and from both.

# %%
K_cam = np.array([[480 / np.pi, 1.0], [1200 / np.pi, 1.0]])            # rows: in-band, continuum; columns: r, F
S_a = np.diag([0.1**2, 1.0])
S_e = np.diag([(150 * 62.6155 + 16) / 300**2, (150 * 154.2887 + 16) / 300**2])

def info_about_F(rows):
    """Mutual information (nat) between the chosen images and F, with r as a nuisance parameter."""
    rows = list(rows)
    # >>> SOLUTION
    Kr = K_cam[rows]
    Sinv = Kr.T @ np.linalg.inv(S_e[np.ix_(rows, rows)]) @ Kr + np.linalg.inv(S_a)
    return float(0.5 * np.log(S_a[1, 1] / np.linalg.inv(Sinv)[1, 1]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["c2_bands"] = dict(inband=info_about_F([0]), out=info_about_F([1]), both=info_about_F([0, 1]))
print("information about F (nat): in-band {inband:.4f}, continuum {out:.4f}, both {both:.4f}".format(**results["c2_bands"]))

# %% [markdown]
# **Stop and explain.** One look: information wants the last minute, the mean variance wants the middle. Why? How many looks would you fly, and on which assumption does that number hang? Why does the camera example violate diminishing returns?

# %% [markdown] solution
# **Answer.** A single look informs most where the prior variance is largest, which is the end of the flight, and information about *the path* is indifferent to whether the lines flown in between benefit. The mean variance is the target. From three looks on the two designs are close. With the drift of the teaching model two well-placed looks make every remaining slot usable, and each further look costs a slot and gains none. That holds for the assumed rate fluctuations and no others: with a hundred times the spectral density the best number of looks is larger and fewer lines are usable. So the first use of spare time is to measure the drift itself. A design computed from a model is as good as the model, and looks at regular intervals also test it, which the optimal design does not. In the camera example each image alone is useless, because reflectance explains it; together they separate $F$ from $r$. The images are not independent given $F$, they share $r$, and the second observation is worth more after the first. Greedy selection would see two worthless candidates.

# %% [markdown]
# ## C3. The next calibration level of your cameras
#
# Your calibration has some levels already. Which radiance should the next one have? State: offset and gain of each camera. The levels come from `uqcourse.data` (the synthetic stand-in if `UQCOURSE_DATA` is not set). **Assumed** as in Week 1.9: prior offset $\mathcal N(0, 5^2)$ DN, prior gain within 10 %, and an independent reference error of 0.2 % at each level. Error of the reference common to all levels is not in this model.
#
# For a candidate level $L$ seen by both cameras, compute
# 1. the information about all four parameters (D-optimality);
# 2. the information about the error of $F$ that the calibration causes at a sunlit target (radiances of the default scene) and at a shaded one (a fifth of them, fluorescence included, a simplification).

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
U_REF = 0.002
levels = data.load_calibration()
cams = ("in", "out")
cal = {}
for cam in cams:
    lv_cam = [lv for lv in levels if lv.camera == cam]
    L_ref = np.array([lv.radiance_ref for lv in lv_cam])
    S_sig = np.array([lv.roi_means().mean() - lv.dark_level() for lv in lv_cam])
    s_fr = np.array([lv.roi_means().std(ddof=1) / np.sqrt(len(lv.roi_means())) if len(lv.frames) > 1 else 0.0 for lv in lv_cam])
    cal[cam] = dict(L=L_ref, gain=float(S_sig.sum() / L_ref.sum()), s_frames=float(np.median(s_fr)))

def level_precision(cam, L):
    """Fisher information matrix (offset, gain) of one level at radiance L."""
    s2 = cal[cam]["s_frames"] ** 2 + (cal[cam]["gain"] * L * U_REF) ** 2 + 0.05**2      # 0.05 DN: assumed floor for the dark level
    h = np.array([1.0, L])
    return np.outer(h, h) / s2

P0 = {cam: np.diag([1 / 5.0**2, 1 / (0.1 * cal[cam]["gain"]) ** 2]) + sum(level_precision(cam, L) for L in cal[cam]["L"]) for cam in cams}

def var_F(P, scale, d=0.40):
    """Variance of F caused by the calibration, at the default radiances times `scale`."""
    # >>> SOLUTION
    total = 0.0
    for cam, coef, L in (("in", 1 / (1 - d), 62.6155 * scale), ("out", -d / (1 - d), 154.2887 * scale)):
        c = -coef * np.array([1.0, L]) / cal[cam]["gain"]          # dF/d(offset), dF/d(gain)
        total += c @ np.linalg.solve(P[cam], c)
    return float(total)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

cand = np.linspace(0, 1.3 * max(cal["in"]["L"].max(), cal["out"]["L"].max()), 40)
tab = []
for L in cand:
    P1 = {cam: P0[cam] + level_precision(cam, L) for cam in cams}
    # >>> SOLUTION
    d_opt = 0.5 * sum(np.linalg.slogdet(P1[cam])[1] - np.linalg.slogdet(P0[cam])[1] for cam in cams)
    sun, shade = (0.5 * np.log(var_F(P0, s) / var_F(P1, s)) for s in (1.0, 0.2))
    # === STUB
    #| d_opt = ...          # TODO: information about the four parameters
    #| sun, shade = ...     # TODO: information about F at scale 1.0 and 0.2
    # <<< END
    tab.append([d_opt, sun, shade])
tab = np.array(tab)
best = cand[tab.argmax(0)]
P_dark = {cam: P0[cam] + level_precision(cam, 0.0) for cam in cams}
P_sun = {cam: P0[cam] + level_precision(cam, best[1]) for cam in cams}
results["c3"] = dict(standin=data.using_standin(), levels=[float(x) for x in cal["in"]["L"]], best_all=float(best[0]), best_sun=float(best[1]),
                     best_shade=float(best[2]), gain_nats=[float(x) for x in tab.max(0)],
                     uF_now=[var_F(P0, s) ** 0.5 for s in (1.0, 0.2)], uF_dark=[var_F(P_dark, s) ** 0.5 for s in (1.0, 0.2)],
                     uF_sunlevel=[var_F(P_sun, s) ** 0.5 for s in (1.0, 0.2)])
q = results["c3"]
print("existing levels (in-band camera):", np.round(cal["in"]["L"], 1))
print(f"best next level: all parameters {best[0]:.0f}, F sunlit {best[1]:.0f}, F shaded {best[2]:.0f}   (information {np.round(tab.max(0), 2)} nat)")
print(f"u(F) from the calibration, sunlit / shaded: now {q['uF_now'][0]:.3f} / {q['uF_now'][1]:.3f};"
      f" after a dark level {q['uF_dark'][0]:.3f} / {q['uF_dark'][1]:.3f}; after the best sunlit level {q['uF_sunlevel'][0]:.3f} / {q['uF_sunlevel'][1]:.3f}")
plt.figure(figsize=(7, 3)); plt.plot(cand, tab); plt.legend(["all parameters", "F, sunlit", "F, shaded"])
plt.xlabel("radiance of the next level"); plt.ylabel("information (nat)"); plt.show()

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Which of the three columns is your question? What radiances do your canopies and their shadows have?
# - Replace `U_REF` by your own figure, and 0.05 DN by the repeatability of your dark level. Does the recommended level move?
# - Write down the one measurement you would add to your next campaign, and the decision it could change (Week 1.12). If there is none, do not add it.

# %% [markdown] solution
# **Pointers.** The three columns need not agree, because the parameters are not the target. On the stand-in, a dark level carries by far the most information about the four parameters, since it fixes the offsets. For $F$ at a sunlit canopy it is worth next to nothing: the two radiances lie inside the calibrated range, and there the error of the line comes from the reference error of the levels. For shade, outside the range, a level near zero is the right choice. So nats about the parameters do not rank campaigns; the printed uncertainties of $F$ do. What the calculation leaves out: the common error of the reference, which no further level reduces; non-linearity, which a level in the middle would test and which this linear model takes to be zero; and a correlation of the two cameras' reference errors at one level, which matters because $F$ is a difference (Week 1.6).

# %% [markdown]
# ## Save the results

# %%
save_results(results)
