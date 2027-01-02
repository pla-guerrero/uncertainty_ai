# %% [markdown]
# # Lab 3.8 — The critique: disentanglement, credal sets, imprecise probability
#
# **Practice, 6.5 h.** Part A, from scratch: credal sets on three classes; the bias experiment in closed form and by simulation; belief functions and possibility; the budget of $F$ with effects known only by their bounds; credal-set width against ensemble disagreement under shift. Part B, reproduction in a small setting: the bias claim of Jiménez, Jürgens & Waegeman, and the entanglement claim of Mucsányi, Kirchhof & Oh.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.8` marks it.
#
# All data here are synthetic and every true value is known. Nothing in this lab is a statement about your own instrument.

# %%
import itertools
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import optimize, stats

from uqcourse.labs import save_results
from uqcourse.simulator import Scene

torch.set_num_threads(1)
rng = np.random.default_rng(38)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Credal sets with three classes (0.75 h)
#
# A pixel is *healthy*, under *drought*, or *diseased*. A credal set is given by its extreme points, one probability vector per row. Implement
#
# 1. the lower and upper expectation of a function $g$ of the class (the notes show that the extreme points suffice);
# 2. the lower and upper entropy of the set. The entropy is concave, so its minimum is at an extreme point and its maximum may lie inside: maximise over the mixture weights;
# 3. the area of a triangular set in the coordinates $(p_1, p_2)$.
#
# Then decide: irrigating costs 1; not irrigating a pixel under drought costs 4.

# %%
def envelope(K, g):
    """Lower and upper expectation of g over the credal set with extreme points K (rows)."""
    # >>> SOLUTION
    e = np.asarray(K) @ np.asarray(g, float)
    return float(e.min()), float(e.max())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def entropy(p):
    p = np.clip(np.asarray(p, float), 1e-300, 1)
    return -np.sum(p * np.log(p), axis=-1)

def entropy_bounds(K):
    """Lower and upper Shannon entropy over the convex hull of the rows of K."""
    # >>> SOLUTION
    K = np.asarray(K, float)
    M = len(K)
    sol = optimize.minimize(lambda w: -entropy(w @ K), np.full(M, 1 / M), bounds=[(0, 1)] * M, method="SLSQP",
                            constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, options={"ftol": 1e-12})
    return float(entropy(K).min()), float(-sol.fun)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def area(K):
    # >>> SOLUTION
    a, b = np.asarray(K)[1, :2] - np.asarray(K)[0, :2], np.asarray(K)[2, :2] - np.asarray(K)[0, :2]
    return float(abs(a[0] * b[1] - a[1] * b[0]) / 2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

SETS = {
    "K1": np.array([[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.6, 0.1, 0.3]]),
    "K2": np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.45, 0.45, 0.1]]),      # three points on a line
    "K3": np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]),
}
results["a1"] = {}
for name, K in SETS.items():
    widths = [float(np.subtract(*envelope(K, np.eye(3)[c])[::-1])) for c in range(3)]
    lo, hi = envelope(K, np.eye(3)[1])
    h_lo, h_hi = entropy_bounds(K)
    loss_no = envelope(K, [0, 4, 0])
    results["a1"][name] = dict(drought=[lo, hi], widths=widths, entropy=[h_lo, h_hi], area=area(K), loss_no=list(loss_no))
    print(f"{name}: P(drought) in [{lo:.2f}, {hi:.2f}], widest class interval {max(widths):.2f}, area {area(K):.4f}, "
          f"entropy [{h_lo:.3f}, {h_hi:.3f}], expected loss without irrigation [{loss_no[0]:.1f}, {loss_no[1]:.1f}] against 1")

# %% [markdown]
# **Stop and explain.** Which of K2 and K3 is the more ignorant set, and which does the area call more ignorant? What does K1 say about irrigation, and what does a user do with that answer?

# %% [markdown] solution
# **Answer.** K2 leaves the probability of drought anywhere between 0.1 and 0.8; K3 fixes every class to within 0.1. K2 is far more ignorant, and its area is zero because its three points lie on a line: a volume sees only sets that are extended in every direction. With two classes the volume is the width and the problem does not arise. This is the kind of pitfall Sale, Caprio & Hüllermeier describe for the multi-class case.
#
# For K1 the expected loss without irrigation runs from 0.4 to 1.6 while irrigation costs 1. Some members of the set favour one action, some the other: the set does not determine the decision. A further rule is needed. Guarding against the worst member ($\Gamma$-minimax) gives "irrigate"; a second rule is to abstain and measure. A single probability vector would have produced a decision, and would have hidden that it rested on a choice within the set.

# %% [markdown]
# ## A2. The bias experiment, where everything can be computed (1.25 h)
#
# Fluorescence along a transect with planted rows: $m(x) = 1.5 + 0.6\sin 4\pi x$, $x_i = i/64$, label noise $\sigma = 0.3$ (teaching values). The model class is a trigonometric polynomial of order $K$, with $p = 2K + 1$ coefficients. Order 1 cannot represent the rows, order 2 can, order 8 has capacity to spare.
#
# For each order, fit by least squares and report
#
# - the "aleatoric" estimate $\hat\sigma^2 = \mathrm{RSS}/(N - p)$, and the maximum-likelihood version $\mathrm{RSS}/N$;
# - four "epistemic" estimates, averaged over the design: (i) the variance over members trained on independent replicates of the labels; (ii) the variance over members that see **the same data** and differ only in their initialisation; (iii) the pairs bootstrap; (iv) the posterior variance with a flat prior and $\hat\sigma^2$ plugged in;
# - the actual mean squared error of the fitted mean.
#
# For (ii), think before you compute: what does an initialisation change when the loss is convex with a unique minimum?

# %%
N, SIGMA, AMP = 64, 0.3, 0.6
x = np.arange(N) / N
m_rows = 1.5 + AMP * np.sin(4 * np.pi * x)

def fourier(x, K):
    """Columns 1, sqrt2 cos(2 pi k x), sqrt2 sin(2 pi k x), k = 1..K."""
    cols = [np.ones_like(x)]
    for k in range(1, K + 1):
        cols += [np.sqrt(2) * np.cos(2 * np.pi * k * x), np.sqrt(2) * np.sin(2 * np.pi * k * x)]
    return np.column_stack(cols)

def bias_experiment(K, reps=4000, boots=2000):
    Phi = fourier(x, K)
    p = Phi.shape[1]
    Y = m_rows + SIGMA * rng.standard_normal((reps, N))
    # >>> SOLUTION
    H = Phi @ np.linalg.solve(Phi.T @ Phi, Phi.T)
    fits = Y @ H                                            # one member per replicate of the labels
    rss = np.sum((Y - fits) ** 2, axis=1)
    alea, alea_ml = rss.mean() / (N - p), rss.mean() / N
    ep_replicates = fits.var(axis=0, ddof=1).mean()
    ep_init = 0.0                                           # unique minimiser: the initialisation is forgotten
    boot_var = []
    for y in Y[:20]:                                        # pairs bootstrap on 20 data sets
        preds = []
        for _ in range(boots // 20):
            idx = rng.integers(0, N, N)
            preds.append(Phi @ np.linalg.lstsq(Phi[idx], y[idx], rcond=None)[0])
        boot_var.append(np.var(preds, axis=0, ddof=1).mean())
    ep_pairs = np.mean(boot_var)
    ep_posterior = alea * np.trace(H) / N
    mse = np.mean((fits - m_rows) ** 2)
    # === STUB
    #| alea, alea_ml = ..., ...      # TODO: averages over the replicates
    #| ep_replicates = ...           # TODO (i)
    #| ep_init = ...                 # TODO (ii): a number you can write down
    #| ep_pairs = ...                # TODO (iii)
    #| ep_posterior = ...            # TODO (iv)
    #| mse = ...                     # TODO: mean squared error of the fitted mean against m_rows
    # <<< END
    return dict(p=p, aleatoric=float(alea), aleatoric_ml=float(alea_ml), ep_replicates=float(ep_replicates), ep_init=float(ep_init),
                ep_pairs=float(ep_pairs), ep_posterior=float(ep_posterior), mse=float(mse))

results["a2"] = {}
print(f"true noise variance {SIGMA**2:.3f}")
print(f"{'order':>5s} {'p':>3s} {'aleatoric':>10s} {'ML':>7s} {'replicates':>11s} {'init only':>10s} {'pairs boot':>11s} {'posterior':>10s} {'true MSE':>9s}")
for K in (1, 2, 8):
    row = bias_experiment(K)
    results["a2"][str(K)] = row
    print(f"{K:5d} {row['p']:3d} {row['aleatoric']:10.4f} {row['aleatoric_ml']:7.4f} {row['ep_replicates']:11.5f} {row['ep_init']:10.5f} "
          f"{row['ep_pairs']:11.5f} {row['ep_posterior']:10.5f} {row['mse']:9.4f}")

# %% [markdown]
# **Repeated frames.** Now each position is measured 4 times (same truth, independent noise; 64 positions). Estimate the noise from the scatter **within** positions, and compare with the residual variance of the order-1 fit to all 256 labels. Average over 2000 repetitions.

# %%
Y4 = m_rows[None, :, None] + SIGMA * rng.standard_normal((2000, N, 4))
# >>> SOLUTION
within = float(Y4.var(axis=2, ddof=1).mean())
Phi1 = fourier(x, 1)
H1 = Phi1 @ np.linalg.solve(Phi1.T @ Phi1, Phi1.T)
fit4 = Y4.mean(axis=2) @ H1
residual = float((np.sum((Y4 - fit4[:, :, None]) ** 2, axis=(1, 2)) / (4 * N - 3)).mean())
# === STUB
#| within = ...     # TODO: mean of the per-position sample variances
#| residual = ...   # TODO: residual variance of the order-1 fit, divided by 256 - 3
# <<< END
results["a2"]["repeats"] = dict(within=within, residual=residual)
print(f"within positions {within:.4f}; residual variance of the biased model {residual:.4f}; truth {SIGMA**2:.4f}")

# %% [markdown]
# **Squared error against the likelihood.** In the population limit, a mean–variance model with a free variance function minimises $\mathbb E_x\,\tfrac12\log\big(\sigma^2 + b_w(x)^2\big)$ over the mean's coefficients, and squared error minimises $\mathbb E_x\,b_w(x)^2$. Fit order 1 both ways to the rows, and to a transect with a single bright strip, $m(x) = 1.5 + 0.9\,e^{-(x - 0.5)^2/(2 \times 0.06^2)}$. Use a fine grid for $\mathbb E_x$, and several starts for the non-convex problem. Report the average excess of the variance output over the noise, and the largest misfit.

# %%
xg = (np.arange(2000) + 0.5) / 2000
Phig = fourier(xg, 1)
SIGNALS = {"rows": 1.5 + AMP * np.sin(4 * np.pi * xg), "strip": 1.5 + 0.9 * np.exp(-((xg - 0.5) ** 2) / (2 * 0.06**2))}

def fit_population(m):
    """Return the misfit functions b(x) of the squared-error fit and of the mean-variance NLL fit."""
    w_se = Phig.T @ m / len(xg)                              # the columns are orthonormal
    # >>> SOLUTION
    obj = lambda w: 0.5 * np.mean(np.log(SIGMA**2 + (Phig @ w - m) ** 2))
    grad = lambda w: Phig.T @ ((Phig @ w - m) / (SIGMA**2 + (Phig @ w - m) ** 2)) / len(xg)
    start_rng = np.random.default_rng(1)
    starts = [w_se] + [w_se + 0.3 * start_rng.standard_normal(3) for _ in range(20)]
    best = min((optimize.minimize(obj, w0, jac=grad, method="BFGS") for w0 in starts), key=lambda s: s.fun)
    w_nll = best.x
    # === STUB
    #| w_nll = ...   # TODO: coefficients that minimise the profiled NLL
    # <<< END
    return Phig @ w_se - m, Phig @ w_nll - m

results["a2"]["population"] = {}
for name, m in SIGNALS.items():
    b_se, b_nll = fit_population(m)
    results["a2"]["population"][name] = dict(excess_se=float(np.mean(b_se**2)), excess_nll=float(np.mean(b_nll**2)),
                                             max_se=float(np.abs(b_se).max()), max_nll=float(np.abs(b_nll).max()))
    print(f"{name:5s}: mean excess of the variance output {np.mean(b_se**2):.4f} (squared error), {np.mean(b_nll**2):.4f} (NLL); "
          f"largest misfit {np.abs(b_se).max():.3f}, {np.abs(b_nll).max():.3f}")

# %% [markdown]
# **Stop and explain.** In which of the epistemic columns does the misfit of the order-1 model leave a trace, and is any of them close to the actual error? Which quantity in this experiment measures the noise whatever the model?

# %% [markdown] solution
# **Answer.** The rows that order 1 cannot represent have mean square 0.18. They appear in the aleatoric estimate, which is three times the noise. In the epistemic columns: replicates of the labels give $\sigma^2p/N$, which knows nothing of the rows and is *smallest* for the poorest model; members that differ only in initialisation give exactly zero, because least squares has one minimum; the pairs bootstrap and the plug-in posterior are both about three times larger, since both see residuals inflated by the misfit. So for this class the misfit leaves the first two untouched and *raises* the last two. What holds for all four is that none is near the actual squared error, 0.184: the largest is thirteen times too small, and by section 5 of the notes all of them fall as $1/N$ while the misfit does not.
#
# The scatter within repeated measurements estimates the noise without using the model's mean, so the misfit cannot enter. In remote sensing that is a static target and several frames.
#
# For the single strip, the likelihood fit misses by more at the strip than least squares, and the average excess is larger: the mean–variance model declares the strip noisy and stops trying, the mechanism of Week 3.1. For the rows both fits are the same, by symmetry.

# %% [markdown]
# ## A3. Belief functions and possibility (0.75 h)
#
# A mass function assigns weights to **sets** of classes; represent it as a dictionary from `frozenset` to mass. Implement belief, plausibility and Dempster's rule, returning also the conflict $\kappa$. Apply it to
#
# 1. two sources that agree: a thermal index, $m_1(\{\text{drought}\}) = 0.6$ and the rest on the whole frame; a red-edge index, $m_2(\{\text{drought}, \text{disease}\}) = 0.7$ and the rest on the whole frame;
# 2. Zadeh's example: $m_1$: drought 0.99, disease 0.01; $m_2$: healthy 0.99, disease 0.01;
# 3. the same after **discounting** each source by 10 % (multiply its masses by 0.9, give 0.1 to the whole frame).

# %%
FRAME = frozenset({"healthy", "drought", "disease"})

def belief(m, A):
    # >>> SOLUTION
    return sum(v for B, v in m.items() if B <= A)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def plausibility(m, A):
    # >>> SOLUTION
    return sum(v for B, v in m.items() if B & A)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dempster(m1, m2):
    """Normalised combination and the conflict kappa."""
    # >>> SOLUTION
    out, conflict = {}, 0.0
    for (B, v), (C, w) in itertools.product(m1.items(), m2.items()):
        if B & C:
            out[B & C] = out.get(B & C, 0.0) + v * w
        else:
            conflict += v * w
    return {A: v / (1 - conflict) for A, v in out.items()}, conflict
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def discount(m, a):
    out = {A: (1 - a) * v for A, v in m.items()}
    out[FRAME] = out.get(FRAME, 0.0) + a
    return out

s = lambda *names: frozenset(names)
PAIRS = {
    "agree": ({s("drought"): 0.6, FRAME: 0.4}, {s("drought", "disease"): 0.7, FRAME: 0.3}),
    "zadeh": ({s("drought"): 0.99, s("disease"): 0.01}, {s("healthy"): 0.99, s("disease"): 0.01}),
}
PAIRS["zadeh discounted"] = tuple(discount(m, 0.1) for m in PAIRS["zadeh"])
results["a3"] = {}
for name, (m1, m2) in PAIRS.items():
    m12, kappa = dempster(m1, m2)
    results["a3"][name] = dict(conflict=float(kappa), **{c: [float(belief(m12, s(c))), float(plausibility(m12, s(c)))] for c in sorted(FRAME)})
    print(f"{name:17s} conflict {kappa:.4f}  " + "  ".join(f"{c}: [{belief(m12, s(c)):.3f}, {plausibility(m12, s(c)):.3f}]" for c in sorted(FRAME)))

# %% [markdown]
# **Possibility.** A measurement $\hat F \sim \mathcal N(F, u^2)$ gives the contour $\pi(t) = 2\Phi(-|t - \hat F|/u)$, whose cuts $\{\pi \ge \alpha\}$ are the central confidence intervals. With $u = 0.234$ and true value 1.5:
#
# 1. check by simulation that $P(\pi(1.5) \le \alpha) = \alpha$ for $\alpha = 0.05$ and $0.32$;
# 2. for $\hat F = 1.5$, compare the possibility $\Pi(F < 1) = \sup_{t < 1}\pi(t)$ with the probability $\Phi\big((1 - \hat F)/u\big)$.

# %%
U_P = 0.234
# >>> SOLUTION
contour = lambda t, F_hat: 2 * stats.norm.cdf(-np.abs(t - F_hat) / U_P)
F_hats = 1.5 + U_P * rng.standard_normal(200_000)
valid = {str(a): float(np.mean(contour(1.5, F_hats) <= a)) for a in (0.05, 0.32)}
poss = float(contour(1.0, 1.5))
prob = float(stats.norm.cdf((1.0 - 1.5) / U_P))
# === STUB
#| valid = {"0.05": ..., "0.32": ...}   # TODO
#| poss = ...                            # TODO: the contour increases towards F_hat, so the supremum is at t = 1
#| prob = ...                            # TODO
# <<< END
results["a3"]["possibility"] = dict(valid=valid, poss=poss, prob=prob)
print(f"P(contour at the truth <= alpha): {valid};  possibility of F < 1: {poss:.4f}, probability {prob:.4f}")

# %% [markdown]
# **Stop and explain.** In Zadeh's example both sources consider disease almost excluded, and the combination is certain of it. Which step of the rule produces this, and what does discounting change?

# %% [markdown] solution
# **Answer.** 99.99 % of the product mass falls on pairs of contradictory sets. Dempster's rule deletes that mass and rescales what is left, and the only thing left is the 1 % × 1 % on which the two agree. The rule takes both sources as fully reliable and the frame as complete: given that, disease is the only hypothesis neither source excluded, and the arithmetic is right. What deserves attention is the conflict of 0.9999, which says that the assumption of two reliable sources is itself nearly excluded by the data. Discounting admits that a source may be wrong: then drought and healthy recover equal beliefs of 0.47, and disease drops to the interval from 0.010 to 0.063. Bayes' rule with independent likelihoods $(0, 0.99, 0.01)$ and $(0.99, 0, 0.01)$ gives the same certainty of disease, so the effect is not peculiar to belief functions.

# %% [markdown]
# ## A4. The budget of F when the bounds are all you know (0.75 h)
#
# Mean of 100 pixels. Noise contributes a standard deviation $s = 0.0733$ to $\bar F$ (Week 1.6: 0.733 per pixel, independent between pixels). Two kinds of systematic effect are stated in the documents as **bounds** without a distribution (assumed values for this lab, chosen to give the standard uncertainties of Week 1.6 when a rectangular distribution is assigned): a band-specific relative error within $\pm\sqrt3 \times 0.15\,\% = \pm 0.26\,\%$ in each band, and a common relative error within $\pm\sqrt3 \times 2\,\% = \pm 3.46\,\%$.
#
# 1. **GUM.** Rectangular distributions, independent effects: $u(\bar F)$ and $1.96\,u$.
# 2. **Bounds.** The largest systematic error $\beta_\text{max}$ that the bounds allow, from $\delta F = A\varepsilon_\text{in} - B\varepsilon_\text{out} + F\varepsilon_\text{com}$.
# 3. **Credal set.** All distributions "fixed bias $b$, $|b| \le \beta_\text{max}$, plus normal noise". Find the smallest half-width $h$ with $\min_b P(|b + sZ| \le h) = 0.95$.
# 4. Lower and upper probability of $F > 1.0$ when $\bar F = 1.5$, against the GUM value.

# %%
sc = Scene()
DEP = sc.E_in / sc.E_out
A_RAD = (sc.r * sc.E_in / np.pi + sc.F) / (1 - DEP)
B_RAD = A_RAD - sc.F
S_NOISE, A_BAND, A_COM = 0.0733, np.sqrt(3) * 0.0015, np.sqrt(3) * 0.02

def coverage_given_bias(h, b, s=S_NOISE):
    return stats.norm.cdf((h - b) / s) - stats.norm.cdf((-h - b) / s)

# >>> SOLUTION
u_gum = float(np.sqrt(S_NOISE**2 + (A_RAD**2 + B_RAD**2) * A_BAND**2 / 3 + sc.F**2 * A_COM**2 / 3))
b_max = float((A_RAD + B_RAD) * A_BAND + sc.F * A_COM)
h_credal = float(optimize.brentq(lambda h: coverage_given_bias(h, b_max) - 0.95, 0.0, 3.0))   # the minimum is at |b| = b_max
p_gum = float(stats.norm.cdf(0.5 / u_gum))
p_low, p_up = float(stats.norm.cdf((0.5 - b_max) / S_NOISE)), float(stats.norm.cdf((0.5 + b_max) / S_NOISE))
# === STUB
#| u_gum = ...            # TODO 1
#| b_max = ...            # TODO 2
#| h_credal = ...         # TODO 3
#| p_gum = ...            # TODO 4: P(F > 1) with the GUM normal distribution
#| p_low, p_up = ..., ... # TODO 4: lower and upper probability
# <<< END
h_bel = b_max + 1.959964 * S_NOISE
results["a4"] = dict(u_gum=u_gum, h_gum=1.959964 * u_gum, b_max=b_max, h_credal=h_credal, h_belief=float(h_bel), p_gum=p_gum, p_low=p_low, p_up=p_up)
print(f"GUM: u = {u_gum:.3f}, half-width {1.959964 * u_gum:.3f};  bounds: largest bias {b_max:.3f}, credal half-width {h_credal:.3f}, random-set half-width {h_bel:.3f}")
print(f"P(F > 1): GUM {p_gum:.3f};  credal [{p_low:.3f}, {p_up:.3f}]")

# %% [markdown]
# **Who is right depends on the world.** Compute the coverage of both intervals in four worlds that all respect the bounds: (a) independent rectangular effects; (b) independent effects that sit at $+$ or $-$ their bound with equal probability; (c) the two band errors have a shared cause that pushes them in opposite directions, each rectangular in size, $\varepsilon_\text{in} = -\varepsilon_\text{out}$; (d) one fixed camera pair at the worst corner.
#
# Then let the number $K$ of independent, equal, bounded effects grow, and compare $1.96\,a\sqrt{K/3}$ with $Ka$ for a total variance that is held fixed in the GUM sense.

# %%
R = 200_000
unif = lambda a: a * rng.uniform(-1, 1, R)
sign = lambda a: a * rng.choice([-1.0, 1.0], R)
# >>> SOLUTION
e_in = unif(A_BAND)
WORLDS = {
    "a": (unif(A_BAND), unif(A_BAND), unif(A_COM)),
    "b": (sign(A_BAND), sign(A_BAND), sign(A_COM)),
    "c": (e_in, -e_in, unif(A_COM)),
    "d": (np.full(R, A_BAND), np.full(R, -A_BAND), np.full(R, A_COM)),
}
# === STUB
#| WORLDS = {"a": ..., "b": ..., "c": ..., "d": ...}   # TODO: tuples (eps_in, eps_out, eps_com) of arrays of length R
# <<< END
results["a4"]["worlds"] = {}
for name, (ei, eo, ec) in WORLDS.items():
    err = np.abs(A_RAD * ei - B_RAD * eo + sc.F * ec + S_NOISE * rng.standard_normal(R))
    cov = [float(np.mean(err <= 1.959964 * u_gum)), float(np.mean(err <= h_credal))]
    results["a4"]["worlds"][name] = cov
    print(f"world {name}: coverage of the GUM interval {cov[0]:.3f}, of the credal interval {cov[1]:.3f}")
ratio = {str(K): float(np.sqrt(3 * K) / 1.959964) for K in (2, 5, 10, 30)}
results["a4"]["ratio"] = ratio
print("K effects of equal size, half-width by bounds over GUM half-width:", {k: round(v, 2) for k, v in ratio.items()})

# %% [markdown]
# **Stop and explain.** In which worlds does the GUM interval fail, and is the fault in the rectangular distributions or elsewhere? What is the price of the credal interval, and how does it grow?

# %% [markdown] solution
# **Answer.** World (a) is the GUM's own assumption, and the interval covers. In (b) each effect is at its bound, its standard deviation is $\sqrt3$ times the rectangular one, and coverage drops to 0.60. In (c) each effect *is* rectangular: the drop to 0.84 comes from independence, which the document never stated. In (d) there is one pair of cameras, no randomness in the effects at all, and the interval contains the truth in 3.6 % of repetitions: the GUM statement was about a population of calibrations, and this user owns one. The credal interval covers at least 95 % in all four because that is what it was built for, and covers far more than that in the mild worlds.
#
# The price is width: 0.711 against 0.458 here. Bounds add linearly and standard uncertainties in quadrature, so for $K$ independent effects of equal size the ratio grows as $\sqrt K$. With thirty effects the bound describes a conspiracy. Interval treatment pays for the one or two dominant effects about which nothing but a bound is known; for a long list of small unrelated effects the probabilistic treatment is the better description.

# %% [markdown]
# ## A5. Credal-set width against ensemble disagreement under shift (1.25 h)
#
# Binary classification with two standardised inputs and known truth $P(y = 1 \mid x) = \mathrm{sigmoid}\big(2\sin(1.5x_1) + x_2\big)$. Training inputs are standard normal, $N = 400$. Test inputs are shifted by $\delta$ along $x_1$.
#
# The helper below trains $M$ networks at once. Two sets of 20 networks:
#
# - **one recipe**: ReLU, weight decay $10^{-4}$, 20 initialisations;
# - **four recipes**: ReLU and tanh, weight decay $10^{-4}$ and $3 \times 10^{-3}$, 5 initialisations each. This plays the part of a set of priors, in the spirit of credal Bayesian deep learning; it is not an implementation of that method.
#
# The credal set is the convex hull of the members' predictions; for two classes it is the interval from the smallest to the largest $p_m(x)$. Implement the width, the disagreement (standard deviation over members) and the containment rate: how often the true probability lies in the interval.

# %%
def init_net(M, sizes, gen):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params += [(torch.randn(M, a, b, generator=gen) * (2 / a) ** 0.5), (torch.randn(M, 1, b, generator=gen) * 0.5)]
    return [q.requires_grad_(True) for q in params]

def forward(params, X, act=torch.relu):
    """X of shape (N, d), shared by all nets, or (M, N, d). Returns (M, N, outputs)."""
    h = X if X.ndim == 3 else X.expand(params[0].shape[0], *X.shape)
    for k in range(0, len(params), 2):
        h = h @ params[k] + params[k + 1]
        if k < len(params) - 2:
            h = act(h)
    return h

def train(params, loss_fn, steps, lr, wd=0.0):
    """loss_fn(params) returns one loss per net; the nets do not interact."""
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(params).sum() + wd * sum((q**2).sum() for q in params[::2])
        loss.backward()
        opt.step(); sched.step()
    return [q.detach() for q in params]

T32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
p_true = lambda X: 1 / (1 + np.exp(-(2 * np.sin(1.5 * X[:, 0]) + X[:, 1])))

rng5 = np.random.default_rng(385)
X5 = rng5.standard_normal((400, 2))
y5 = (rng5.random(400) < p_true(X5)).astype(float)
X5t, y5t = T32(X5), T32(y5)

def classifier_ensemble(M, act, wd, seed):
    params = init_net(M, [2, 32, 32, 1], torch.Generator().manual_seed(seed))
    bce = lambda q: torch.nn.functional.binary_cross_entropy_with_logits(forward(q, X5t, act)[..., 0], y5t.expand(M, -1), reduction="none").mean(1)
    params = train(params, bce, 600, 0.01, wd)
    return lambda X: torch.sigmoid(forward(params, T32(X), act)[..., 0]).double().numpy()

one = classifier_ensemble(20, torch.relu, 1e-4, 1)
parts = [classifier_ensemble(5, act, wd, 10 + i) for i, (act, wd) in enumerate([(torch.relu, 1e-4), (torch.relu, 3e-3), (torch.tanh, 1e-4), (torch.tanh, 3e-3)])]
four = lambda X: np.concatenate([f(X) for f in parts])

def credal_summary(P, p):
    """P: (members, points); p: true probabilities. Returns width, disagreement (both per point) and containment rate."""
    # >>> SOLUTION
    lo, hi = P.min(0), P.max(0)
    return hi - lo, P.std(0, ddof=1), float(np.mean((lo <= p) & (p <= hi)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a5"] = {"one": {}, "four": {}}
base = rng5.standard_normal((4000, 2))
print(f"{'':6s} {'shift':>5s} {'width':>7s} {'sd':>7s} {'width/sd':>9s} {'rank corr':>10s} {'contains truth':>15s} {'|error| of mean':>16s}")
for name, f in (("one", one), ("four", four)):
    for delta in (0, 1, 2, 4, 8):
        X = base + np.array([delta, 0.0])
        P, p = f(X), p_true(X)
        w, sd, cont = credal_summary(P, p)
        rc = float(stats.spearmanr(w, sd)[0])
        err = float(np.mean(np.abs(P.mean(0) - p)))
        results["a5"][name][str(delta)] = dict(width=float(w.mean()), sd=float(sd.mean()), ratio=float(w.mean() / sd.mean()), rank=rc, contains=cont, error=err)
        print(f"{name:6s} {delta:5d} {w.mean():7.3f} {sd.mean():7.3f} {w.mean() / sd.mean():9.2f} {rc:10.3f} {cont:15.3f} {err:16.3f}")

# %% [markdown]
# **How many members?** Take the first $M = 2, 5, 10, 20$ members of the single recipe, at shift 0. Report mean width, mean disagreement, and containment.

# %%
P0, p0 = one(base), p_true(base)
results["a5"]["members"] = {}
for M in (2, 5, 10, 20):
    # >>> SOLUTION
    w, sd, cont = credal_summary(P0[:M], p0)
    # === STUB
    #| w, sd, cont = ...   # TODO
    # <<< END
    results["a5"]["members"][str(M)] = dict(width=float(w.mean()), sd=float(sd.mean()), contains=cont)
    print(f"M = {M:2d}: width {w.mean():.3f}, disagreement {sd.mean():.3f}, contains the truth {cont:.3f}")

# %% [markdown]
# **Stop and explain.** Does the width tell you anything that the standard deviation does not? What does a width of 0.1 mean with 5 members and with 20? Does a credal set contain the truth because it is a credal set?

# %% [markdown] solution
# **Answer.** At every shift the ranking of the points by width and by standard deviation is almost the same (rank correlation above 0.92): two summaries of the same 20 numbers. The hull of an ensemble is a way of *reading* an ensemble and adds no information to it. The width, unlike the standard deviation, grows with the number of members, since a range can only grow: 0.08 with 2 members and 0.22 with 20, at a constant disagreement near 0.06. A width without its $M$ is not interpretable, and as a statement of ignorance it depends on the computing budget.
#
# **Under shift the width shrinks.** At shifts of 4 and 8 the networks saturate, agree that $p$ is close to 0 or 1, and the interval closes while the true probability keeps oscillating: containment falls below 0.1 for the single recipe and the mean error exceeds 0.4. Neither summary warns. This is the blind spot of Week 1.11 in a new notation. Distance from the training data is not among the things on which these members differ.
#
# A lower and an upper probability are a claim that the truth lies between them, and here the claim can be checked. For the single recipe it fails for more than half of the inputs even without shift. Mixing recipes raises containment (0.64 against 0.45 at shift 0) with the same number of members: what is gained comes from admitting several models, not from calling the result a credal set. It does not rescue the far shifts, where all four recipes are wrong together. No construction here guarantees containment; that would need the truth to be in the set of models one started from.

# %% [markdown]
# ## Part B — Reproduction
#
# ### B1. Jiménez, Jürgens & Waegeman: bias is reported as aleatoric (0.75 h)
#
# **Claim to reproduce.** Where a second-order method has high bias, its aleatoric estimate is inflated and its epistemic estimate does not show the error; and a deep ensemble captures only the procedural part of the epistemic variance, not the part due to the data.
#
# **Setting.** Their synthetic problem: $x \sim \mathrm{Beta}(1.2, 0.5)$, $y = \sin\big(1/(5(x + 0.16)^3)\big) + \varepsilon$, $\mathbb V\varepsilon = x^4$. Hard function and little noise on the left ($x < 0.4$), easy function and large noise on the right. **Differences from the paper:** smaller networks (two layers of 64 units), $N = 300$, 10 data sets with 5 initialisations each, our own training schedule, log-variance bounded below at $-9$; and we use the **median** over networks for the aleatoric estimate, because near $x = 0$, where a data set has only a handful of points, a few networks output enormous variances that dominate any mean (both are printed). This tests whether the qualitative claim survives in a small setting; it does not check the paper's numbers.
#
# For each data set the 5 networks form one ensemble. From the $10 \times 5$ predictions compute per $x$: the aleatoric estimate (median of the variance outputs); the ensemble's epistemic estimate (variance over initialisations, averaged over data sets); the variance over data sets **and** initialisations; the squared bias.

# %%
D_SETS, SEEDS, N_B1 = 10, 5, 300
m_b1 = lambda x: np.sin(1 / (5 * (x + 0.16) ** 3))
rngb = np.random.default_rng(3801)
Xb = rngb.beta(1.2, 0.5, (D_SETS, N_B1))
Yb = m_b1(Xb) + Xb**2 * rngb.standard_normal(Xb.shape)
Xrep, Yrep = T32(np.repeat(Xb, SEEDS, 0))[..., None], T32(np.repeat(Yb, SEEDS, 0))

def nll(params):
    out = forward(params, 2 * Xrep - 1)
    mu, s2 = out[..., 0], out[..., 1].clamp(min=-9.0)
    return (0.5 * s2 + 0.5 * (Yrep - mu) ** 2 * torch.exp(-s2)).mean(1)

nets_b1 = train(init_net(D_SETS * SEEDS, [1, 64, 64, 2], torch.Generator().manual_seed(7)), nll, 1500, 0.005)
xt = np.linspace(0.02, 0.98, 97)
out = forward(nets_b1, T32(2 * xt - 1)[:, None]).double().numpy().reshape(D_SETS, SEEDS, len(xt), 2)
MU, S2 = out[..., 0], np.exp(np.maximum(out[..., 1], -9.0))

# >>> SOLUTION
alea_b1 = np.median(S2, axis=(0, 1))
v_init = MU.var(axis=1, ddof=1).mean(0)                                          # procedural: what one ensemble sees
v_data = np.maximum(MU.mean(1).var(axis=0, ddof=1) - v_init / SEEDS, 0)          # between data sets, corrected for the finite number of seeds
v_all = v_init + v_data
bias2 = (MU.mean((0, 1)) - m_b1(xt)) ** 2 - (v_data + v_init / SEEDS) / D_SETS
# === STUB
#| alea_b1 = ...   # TODO: median variance output
#| v_init = ...    # TODO: variance over initialisations, averaged over data sets
#| v_data = ...    # TODO: variance component between data sets (subtract v_init / SEEDS, clip at 0)
#| v_all = ...     # TODO: total variance of a fitted mean
#| bias2 = ...     # TODO: squared bias, minus the sampling variance of the grand mean
# <<< END

results["b1"] = {}
print(f"{'region':>12s} {'true noise':>11s} {'aleatoric':>10s} {'bias^2':>8s} {'ensemble ep.':>13s} {'data + init':>12s} {'ep./(bias^2 + var)':>19s}")
for name, sel in (("x < 0.4", xt < 0.4), ("x > 0.6", xt > 0.6)):
    q = dict(noise=float((xt**4)[sel].mean()), aleatoric=float(alea_b1[sel].mean()), aleatoric_mean=float(S2.mean((0, 1))[sel].mean()), bias2=float(bias2[sel].mean()),
             ep_ensemble=float(v_init[sel].mean()), ep_reference=float(v_all[sel].mean()))
    q["captured"] = q["ep_ensemble"] / (q["bias2"] + q["ep_reference"])
    results["b1"][name] = q
    print(f"{name:>12s} {q['noise']:11.4f} {q['aleatoric']:10.4f} {q['bias2']:8.4f} {q['ep_ensemble']:13.4f} {q['ep_reference']:12.4f} {q['captured']:19.2f}   (mean over networks of the variance output: {q['aleatoric_mean']:.3g})")
results["b1"]["bias_share_below_0.2"] = float(np.clip(bias2[xt < 0.2], 0, None).sum() / np.clip(bias2, 0, None).sum())
results["b1"]["points_below_0.06"] = float((Xb < 0.06).sum(1).mean())
results["b1"]["rank_ep_bias"] = float(stats.spearmanr(v_init, np.abs(bias2))[0])
print(f"rank correlation over x between the ensemble's epistemic term and the squared bias: {results['b1']['rank_ep_bias']:.2f}; share of the squared bias at x < 0.2: {results['b1']['bias_share_below_0.2']:.2f}; "
      f"training points per data set at x < 0.06: {results['b1']['points_below_0.06']:.1f}")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.semilogy(xt, xt**4, "k", lw=1, label="true noise variance"); ax.semilogy(xt, alea_b1, label="aleatoric estimate")
ax.semilogy(xt, v_init, label="epistemic (ensemble)"); ax.semilogy(xt, np.maximum(bias2, 1e-6), ".", ms=3, label="squared bias")
ax.set_xlabel("x"); ax.set_ylabel("variance"); ax.set_ylim(1e-6, 3); ax.legend(fontsize=7); plt.show()

# %% [markdown]
# **Stop and explain.** Which parts of the claim reproduce here, and which only in a weaker form?

# %% [markdown] solution
# **Answer.** *Reproduced:* in the hard region the median variance output is some 66 times the true noise, and in the easy region it is 12 % below it. The inflation is where the bias is. *Reproduced:* variation over initialisations is less than half of the variance over data sets and initialisations on the left, and about a tenth of it on the right, so one ensemble does not see what another data set would have given. *Only in part:* the epistemic term is not blind to the hard region. It is two orders of magnitude larger there than on the right, and its rank correlation with the squared bias over $x$ is 0.51: the optimiser lands in different places when the function is hard to fit. What holds is that it is too small, a quarter of bias squared plus variance. An ensemble of non-convex networks registers some bias because its members are biased in different ways; the convex model of A2 registers none. Almost all of the squared bias sits at $x < 0.2$, where data are also scarce, so "bias" here mixes a hard function with few points.

# %% [markdown]
# ### B2. Mucsányi, Kirchhof & Oh: the two estimates are rank-correlated (1 h)
#
# **Claim to reproduce.** For distributional methods, the aleatoric part $\mathbb E\,H(p_\theta)$ and the epistemic part $I$ of the information-theoretic decomposition are strongly rank-correlated over inputs, so they do not act as two separate signals. They report rank correlations between 0.78 and 0.99 on ImageNet.
#
# **Setting.** Three classes, two inputs, known class probabilities, so that the true aleatoric part $H(p^\ast(x))$ and the actual error $\mathrm{KL}(p^\ast\,\|\,\bar p)$ are available. Ensembles of 10 networks. Two label regimes: *noisy* (logits as given, mean entropy 0.83 of a possible 1.10) and *clean* (logits multiplied by 10). Nothing here resembles ImageNet in scale: a failure to reproduce would say that the claim depends on the setting, not that it is wrong.
#
# The notes derive $I \approx \tfrac12\,p(1 - p)\,\tau^2$ for two classes, with $\tau$ the spread of the members' logits. For three classes use $g = 1 - \sum_k\bar p_k^2$ in place of $p(1 - p)$. Report the rank correlation (i) between the two estimates; (ii) between the two true quantities; (iii) of each estimate with its own target and with the other's; (iv) between the epistemic estimate and $g$; and the standard deviation over inputs of $\log g$ and of $\log\tau^2$.
#
# *How this experiment came about.* The first version had only the noisy regime, and the claim did not reproduce. The clean regime was added afterwards, to test the explanation from the formula above.

# %%
def p3_true(X, sharp=1.0):
    z = sharp * np.stack([2 * np.sin(1.5 * X[:, 0]), X[:, 1] * X[:, 0], 1.5 * np.cos(1.5 * X[:, 1]) - 0.5], 1)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)

def decompose(P):
    """P: (members, points, classes). Returns the aleatoric and epistemic parts of the entropy decomposition."""
    # >>> SOLUTION
    alea = entropy(P).mean(0)
    return alea, entropy(P.mean(0)) - alea
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng6 = np.random.default_rng(3802)
Xtest = rng6.standard_normal((4000, 2))
results["b2"] = {}
rank = lambda a, b: float(stats.spearmanr(a, b)[0])
print(f"{'labels':>6s} {'N':>5s} {'estimates':>10s} {'truths':>7s} {'alea->H*':>9s} {'alea->KL':>9s} {'ep->KL':>7s} {'ep->H*':>7s} {'ep->g':>6s} {'sd log g':>9s} {'sd log tau2':>12s}")
for regime, sharp in (("noisy", 1.0), ("clean", 10.0)):
    Ptest = p3_true(Xtest, sharp)
    H_star = entropy(Ptest)
    for n in (100, 400, 2000):
        Xn = rng6.standard_normal((n, 2))
        yn = np.array([rng6.choice(3, p=q) for q in p3_true(Xn, sharp)])
        Xn_t, yn_t = T32(Xn), torch.as_tensor(yn)
        ce = lambda q: torch.nn.functional.cross_entropy(forward(q, Xn_t).permute(0, 2, 1), yn_t.expand(10, -1), reduction="none").mean(1)
        nets = train(init_net(10, [2, 32, 32, 3], torch.Generator().manual_seed(n)), ce, 500, 0.01, 1e-4)
        Z = forward(nets, T32(Xtest)).double()
        P = torch.softmax(Z, -1).numpy()
        Zc = (Z - Z.mean(-1, keepdim=True)).numpy()                       # a constant added to all logits has no meaning
        alea, ep = decompose(P)
        pbar = P.mean(0)
        kl = np.sum(Ptest * (np.log(np.clip(Ptest, 1e-300, 1)) - np.log(np.clip(pbar, 1e-12, 1))), 1)
        g, tau2 = 1 - np.sum(pbar**2, 1), Zc.var(0, ddof=1).sum(-1)
        row = dict(estimates=rank(alea, ep), truths=rank(H_star, kl), alea_own=rank(alea, H_star), alea_other=rank(alea, kl),
                   ep_own=rank(ep, kl), ep_other=rank(ep, H_star), ep_g=rank(ep, g), sd_log_g=float(np.log(np.clip(g, 1e-9, 1)).std()),
                   sd_log_tau2=float(np.log(tau2).std()), mean_H=float(H_star.mean()), mean_alea=float(alea.mean()), mean_ep=float(ep.mean()), mean_kl=float(kl.mean()))
        results["b2"][f"{regime} {n}"] = row
        print(f"{regime:>6s} {n:5d} {row['estimates']:10.2f} {row['truths']:7.2f} {row['alea_own']:9.2f} {row['alea_other']:9.2f} {row['ep_own']:7.2f} {row['ep_other']:7.2f} "
              f"{row['ep_g']:6.2f} {row['sd_log_g']:9.2f} {row['sd_log_tau2']:12.2f}")

# %% [markdown]
# **Stop and explain.** When does the claim reproduce, and what decides it? Does a high correlation between the two estimates prove that the decomposition failed?

# %% [markdown] solution
# **Answer.** With noisy labels the claim does **not** reproduce: the rank correlation between the two estimates is 0.58 with 100 labels, and 0.25 and 0.09 with 400 and 2000. With clean labels it reproduces at every sample size, at 0.96 or more.
#
# The approximation $I \approx \tfrac12p(1 - p)\tau^2$ says why. Both estimates contain the factor $g$: the aleatoric one is almost a function of it, the epistemic one is its product with the logit spread. Which factor orders the inputs depends on which varies more. With clean labels most predictions sit near a corner of the simplex, $g$ spans many orders of magnitude (standard deviation of $\log g$ 3.8 to 4.9, against 1.0 to 1.2 for $\log\tau^2$) and orders both estimates. With noisy labels and 400 or more of them $g$ varies less than $\tau^2$, and the two come apart. The entanglement is a property of reading disagreement in probabilities near the corners of the simplex. That most predictions on a benchmark such as ImageNet lie near corners is a plausible link to the published result, which this lab has not tested.
#
# A high correlation is not by itself proof of failure. In the clean regime the two **true** quantities are correlated too, at 0.74 to 0.89: where classes meet, labels are ambiguous and the model is also wrong. The paper makes the same kind of reservation and compares with the correlation of the ground truths. And a low correlation does not prove success: in the noisy regime with 400 labels the epistemic estimate is nearly unrelated to the actual error (0.14).

# %%
save_results(results)
