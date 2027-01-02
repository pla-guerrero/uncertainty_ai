# %% [markdown]
# # Lab 3.7 — Distribution shift, OOD scores, selective prediction
#
# **Practice, 6.5 h.** Part A (from scratch, about 4 h): Chow's rule on a problem with known answer; risk–coverage curves; three kinds of shift in a teaching scene, and how a mean–variance network, an ensemble of five and a distance score behave under each; a runtime monitor with its false-alarm rate. Part B (scikit-learn, about 1 h): out-of-distribution scores of a classifier. Part C (own data, about 1.5 h): a learned retrieval trained on one flight and tested on another.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.7` marks it.
#
# The solved notebook needs about one minute of processor time.
#
# **What is synthetic here.** Everything in Parts A and B. The relation between canopy and fluorescence in A3 and the spectra of Part B are invented, with round numbers, so that the truth is known. No number here is a statement about a real canopy.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import stats
from scipy.spatial import cKDTree

from uqcourse import data, evaluation
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A1. Chow's rule where everything is known
#
# Two equally frequent classes, $y = \pm1$, and one feature $x \mid y \sim \mathcal N(y, 1)$. The posterior is $P(y = 1 \mid x) = 1/(1 + \mathrm e^{-2x})$. A wrong answer costs 1, abstaining costs $c$.
#
# 1. Write `chow_accept`: answer where the smaller class probability is at most $c$.
# 2. For $c = 0.1$ compare error share, reject share and mean cost with the closed form of the notes (section 3).
# 3. Sweep the threshold $t$ on the smaller class probability at fixed $c = 0.1$ and locate the cheapest one.
# 4. An overconfident classifier reports logits twice too large. Apply the same rule to its probabilities.

# %%
def chow_accept(p, c):
    """True where the classifier should answer, for P(y=1|x) = p, error cost 1 and abstention cost c."""
    # >>> SOLUTION
    return np.minimum(p, 1 - p) <= c
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def chow_closed_form(x_t):
    """(error share, reject share) if the classifier answers sign(x) where |x| >= x_t."""
    err = stats.norm.cdf(-1 - x_t)
    return float(err), float(stats.norm.cdf(x_t - 1) - err)

rng = np.random.default_rng(3701)
C, N = 0.10, 1_000_000
y = rng.choice([-1, 1], N)
x = y + rng.standard_normal(N)
p_true, p_over = 1 / (1 + np.exp(-2 * x)), 1 / (1 + np.exp(-4 * x))
wrong = np.sign(x) != y

def reject_summary(p, c):
    a = chow_accept(p, c)
    return dict(error=float(np.mean(a & wrong)), reject=float(np.mean(~a)), cost=float(np.mean(a & wrong) + c * np.mean(~a)), selective=float(wrong[a].mean()))

grid = np.arange(0.01, 0.501, 0.005)
cost = np.array([np.mean(chow_accept(p_true, t) & wrong) + C * np.mean(~chow_accept(p_true, t)) for t in grid])
results["a1"] = dict(true=reject_summary(p_true, C), over=reject_summary(p_over, C), closed=dict(zip(("error", "reject"), chow_closed_form(0.5 * np.log((1 - C) / C)))),
                     no_reject=float(wrong.mean()), best_threshold=float(grid[cost.argmin()]), best_cost=float(cost.min()))
for k in ("closed", "true", "over"):
    print(f"{k:>7s}", {a_: round(b_, 4) for a_, b_ in results["a1"][k].items()})
print(f"never abstaining costs {results['a1']['no_reject']:.4f}; cheapest threshold in the sweep {results['a1']['best_threshold']:.3f}")

# %% [markdown]
# **Stop and explain.** Halving all logits of the overconfident classifier repairs its cost. Would it change its risk–coverage curve?

# %% [markdown] solution
# **Answer.** No. The overconfident probability is an increasing function of the correct one, so both rank the cases identically and trace the same curve of selective risk against coverage. What is wrong is the *place on the curve* at which the rule $\min(p, 1-p) \le c$ stops: it answers 73 % of the cases instead of 48 %, and the mean cost is 0.087 instead of 0.070. Ranking and threshold are separate properties: a curve tests the first, calibration is needed for the second.

# %% [markdown]
# ## A2. Risk–coverage curves for a regression
#
# Inputs $x \sim U(0, 1)$, label noise of standard deviation $\sigma(x) = 0.1 + 0.4x$, squared error. The fitted mean is off by $b(x) = 0.5$ for $x < 0.2$ and right elsewhere. By section 4 of the notes the conditional risk of the given predictor is $r(x) = \sigma^2(x) + b^2(x)$.
#
# 1. Write `risk_coverage`: sort by the score (small means trusted) and return coverage $k/n$ and the mean loss of the $k$ most trusted cases, for $k = 1, \dots, n$.
# 2. Write `aurc`, the mean of that risk over $k$.
# 3. Compare four scores: $r(x)$; $\sigma^2(x)$ alone; random; and the **realised loss** itself, which no method can know.
# 4. Reject where the score exceeds $c = 0.09$ and compare the mean cost of $r$ and of $\sigma^2$.

# %%
def risk_coverage(score, loss):
    """Coverage and selective risk when cases are accepted in order of increasing score."""
    # >>> SOLUTION
    k = np.arange(1, len(loss) + 1)
    return k / len(loss), np.cumsum(np.asarray(loss)[np.argsort(score, kind="stable")]) / k
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def aurc(score, loss):
    """Area under the risk-coverage curve: the mean selective risk over all coverages."""
    # >>> SOLUTION
    return float(np.mean(risk_coverage(score, loss)[1]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def risk_at(score, loss, coverage):
    cov, risk = risk_coverage(score, loss)
    return float(risk[np.searchsorted(cov, coverage - 1e-12)])

rng = np.random.default_rng(3702)
n = 200_000
x = rng.uniform(0, 1, n)
s2, b = (0.1 + 0.4 * x) ** 2, np.where(x < 0.2, 0.5, 0.0)
loss = (b + np.sqrt(s2) * rng.standard_normal(n)) ** 2
scores = {"conditional risk": s2 + b**2, "noise variance": s2, "random": rng.random(n), "realised loss": loss}
results["a2"] = {k: dict(aurc=aurc(s, loss), r20=risk_at(s, loss, 0.2), r80=risk_at(s, loss, 0.8)) for k, s in scores.items()}
results["a2"]["full_risk"] = float(loss.mean())
C2 = 0.09
for k in ("conditional risk", "noise variance"):
    acc = scores[k] <= C2
    results["a2"][k].update(cost=float(np.mean(np.where(acc, loss, C2))), accepted=float(acc.mean()))
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for k, s in scores.items():
    cov, risk = risk_coverage(s, loss)
    ax.plot(cov[500::200], risk[500::200], label=k)
    r_ = results["a2"][k]
    print(f"{k:>17s}: AURC {r_['aurc']:.4f}, risk at 20 % {r_['r20']:.4f}, at 80 % {r_['r80']:.4f}" + (f"; reject above {C2}: accepted {r_['accepted']:.3f}, mean cost {r_['cost']:.4f}" if "cost" in r_ else ""))
ax.set_xlabel("coverage"); ax.set_ylabel("selective risk (mean squared error)"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Ranking by the noise variance has a larger AURC than random ranking. How can a correct noise variance rank badly? And why is the curve of the realised loss not a target?

# %% [markdown] solution
# **Answer.** The cases with the smallest noise are those with $x < 0.2$, where the fitted mean is wrong by 0.5: the 20 % trusted most have a risk of 0.27, against 0.15 for a random choice. The noise variance is right and is not the conditional risk of *this* predictor; the squared error of the mean is missing. A mean–variance network that is wrong somewhere and does not know it is in the same position. The realised loss orders the cases after the outcome is known. A case with large $r(x)$ can have a small error by luck, and no function of $x$ can tell. The lowest curve that a function of $x$ can reach is that of the conditional risk; the gap between it and the realised-loss curve is not a defect of a method.

# %% [markdown]
# ## A3. Three ways for a region to differ
#
# The task: predict the fluorescence $Y$ (arbitrary units near 1) of a plot from three inputs:
#
# - $v$, a vegetation index, $\mathcal N(0.25, 0.05^2)$ in region A;
# - $e$, the relative illumination, $U(0.4, 1)$;
# - $w$, the standardised temperature of the camera housing, $\mathcal N(0, 1)$, which has **no effect** on $Y$.
#
# The label is $Y = m(v, e) + \sigma(v, e)\,\varepsilon$ with $m = 7e\,g(v)$, where $g(v) = v$ for open canopies and grows four times more slowly once the canopy closes near $v = 0.36$; $\sigma = 0.04 + 0.4\,ve$. Region A contains few closed canopies.
#
# Four shifts, each graded by $s \in [0, 1]$:
#
# | Shift | What changes | What stays |
# |---|---|---|
# | covariate | mean of $v$ by $+0.2s$ | $p(y \mid x)$ |
# | nuisance | mean of $w$ by $+4s$: also a covariate shift | $p(y \mid x)$ |
# | label | $p(y)$ tilted by $\mathrm e^{\lambda y}$, $\lambda = 4s$ | $p(x \mid y)$ |
# | concept | stress lowers the yield: $m \to (1 - 0.3s)\,m$ | $p(x)$ |
#
# The label shift is drawn from its definition: resample pairs $(x, y)$ of region A with weights $\mathrm e^{\lambda y}$.
#
# Write `tilted_mean`: by Result 4(a) of the notes, the label tilt leaves $Y \mid x$ normal with the same variance and moves its mean by $\lambda\sigma^2(x)$. Check it, and check that $p(x \mid y)$ has not moved.

# %%
def m_true(v, e):
    return 7 * e * (v - 0.75 * 0.015 * np.logaddexp(0, (v - 0.36) / 0.015))

def sd_true(v, e):
    return 0.04 + 0.4 * np.clip(v, 0, None) * e

KINDS = ("covariate", "nuisance", "label", "concept")

def draw(n, rng, kind=None, s=0.0):
    """n plots: inputs X = (v, e, w) and labels y, with a shift of the given kind and grade s."""
    k = max(60 * n, 200_000) if kind == "label" and s > 0 else n
    v = 0.25 + 0.05 * rng.standard_normal(k) + (0.2 * s if kind == "covariate" else 0.0)
    e = rng.uniform(0.4, 1.0, k)
    w = rng.standard_normal(k) + (4 * s if kind == "nuisance" else 0.0)
    y = m_true(v, e) * (1 - 0.3 * s if kind == "concept" else 1.0) + sd_true(v, e) * rng.standard_normal(k)
    X = np.column_stack([v, e, w])
    if kind == "label" and s > 0:
        g = np.exp(4 * s * (y - y.max()))
        i = rng.choice(k, n, p=g / g.sum())
        X, y = X[i], y[i]
    return X, y

def tilted_mean(X, lam):
    """Conditional mean of Y given the inputs after the label tilt exp(lam y)."""
    # >>> SOLUTION
    return m_true(X[:, 0], X[:, 1]) + lam * sd_true(X[:, 0], X[:, 1]) ** 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conditional_mean(X, kind=None, s=0.0):
    """The true regression function of the shifted region."""
    if kind == "label":
        return tilted_mean(X, 4 * s)
    return m_true(X[:, 0], X[:, 1]) * (1 - 0.3 * s if kind == "concept" else 1.0)

rng = np.random.default_rng(3703)
Xa, ya = draw(200_000, rng)
Xl, yl = draw(200_000, rng, "label", 1.0)
zl = (yl - tilted_mean(Xl, 4.0)) / sd_true(Xl[:, 0], Xl[:, 1])
za = (yl - m_true(Xl[:, 0], Xl[:, 1])) / sd_true(Xl[:, 0], Xl[:, 1])
slice_a, slice_l = np.abs(ya - 1.5) < 0.05, np.abs(yl - 1.5) < 0.05
results["a3"] = dict(mean_y=float(ya.mean()), sd_y=float(ya.std()), mean_y_label=float(yl.mean()), z_mean_tilted=float(zl.mean()), z_sd_tilted=float(zl.std()), z_mean_old=float(za.mean()),
                     v_given_y=[float(Xa[slice_a, 0].mean()), float(Xl[slice_l, 0].mean())], v_mean=[float(Xa[:, 0].mean()), float(Xl[:, 0].mean())],
                     mean_shift=float(np.mean(4 * sd_true(Xl[:, 0], Xl[:, 1]) ** 2)), rms_shift=float(np.sqrt(np.mean((4 * sd_true(Xl[:, 0], Xl[:, 1]) ** 2) ** 2))), closed_share=float(np.mean(Xa[:, 0] > 0.36)))
a = results["a3"]
print(f"region A: mean label {a['mean_y']:.3f}, sd {a['sd_y']:.3f}; {100 * a['closed_share']:.1f} % closed canopies (v > 0.36)")
print(f"label shift s = 1: mean label {a['mean_y_label']:.3f}; standardised residual about m: mean {a['z_mean_old']:+.3f}; about the tilted mean: {a['z_mean_tilted']:+.3f} (sd {a['z_sd_tilted']:.3f})")
print(f"  the conditional mean has moved by {a['mean_shift']:.3f} on average (root mean square {a['rms_shift']:.3f}); mean v given y near 1.5: {a['v_given_y'][0]:.4f} in A, {a['v_given_y'][1]:.4f} shifted; overall {a['v_mean'][0]:.3f} and {a['v_mean'][1]:.3f}")

# %% [markdown]
# ## A4. Three methods, four shifts
#
# Train on 3000 plots of region A. Ten mean–variance networks (two hidden layers of 32 tanh units, β-NLL with $\beta = \tfrac12$ as in Week 3.1) differ only in their initial weights; they are trained together as one batched network. Call a single network the **plain** method and report the mean and range over the ten; the **ensemble** is the first five, combined by the law of total variance. The third method is a **distance score**: the distance to the tenth-nearest training plot in standardised inputs. It gives no predictive distribution, only a ranking.
#
# 1. Write `combine`, the mean and total variance of an ensemble, and its epistemic part (the variance of the means).
# 2. Write `knn_distance` with a k-d tree.
# 3. Both predictive methods are rescaled by one factor each on 2000 validation plots of region A (`evaluation.fit_sigma_scale`), so that all start from a fair place.
# 4. For every shift and grade: RMSE against the labels; **excess error**, the RMSE against the true regression function of the shifted region; coverage of the 90 % interval; CRPS.

# %%
def to_t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)

class BatchedNet(torch.nn.Module):
    """M independent mean-variance networks evaluated together. Output: two arrays (M, n), mean and log-variance."""
    def __init__(self, M, n_in, width=32):
        super().__init__()
        W = lambda a, b: torch.nn.Parameter(torch.randn(M, a, b) / a**0.5)
        B = lambda b: torch.nn.Parameter(0.5 * torch.randn(M, 1, b))
        self.M, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = M, W(n_in, width), B(width), W(width, width), B(width), W(width, 2), B(2)
        with torch.no_grad():
            self.w3 *= 0.1; self.b3 *= 0.0

    def forward(self, x):
        h = torch.tanh(x.expand(self.M, -1, -1) @ self.w1 + self.b1)
        h = torch.tanh(h @ self.w2 + self.b2) @ self.w3 + self.b3
        return h[..., 0], h[..., 1]

class Fitted:
    """Standardisation, M networks trained with the beta-NLL (beta = 1/2), and the training inputs for the distance score."""
    def __init__(self, X, y, M=10, steps=500, seed=0):
        self.mx, self.sx, self.my, self.sy = X.mean(axis=0), X.std(axis=0), y.mean(), y.std()
        torch.manual_seed(seed)
        self.net = BatchedNet(M, X.shape[1])
        xt, yt = to_t(self.z(X)), to_t((y - self.my) / self.sy)
        opt = torch.optim.Adam(self.net.parameters(), lr=5e-3)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.8 * steps)], 0.1)
        for _ in range(steps):
            mu, lv = self.net(xt)
            loss = (torch.exp(0.5 * lv.detach()) * 0.5 * (lv + (yt - mu) ** 2 * torch.exp(-lv))).mean(dim=1).sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        self.tree = cKDTree(self.z(X))

    def z(self, X):
        return (X - self.mx) / self.sx

    def members(self, X):
        """Means and standard deviations of the members, each (M, n)."""
        with torch.no_grad():
            mu, lv = self.net(to_t(self.z(X)))
        return mu.numpy().astype(float) * self.sy + self.my, np.exp(0.5 * lv.numpy().astype(float)) * self.sy

def combine(mu, sd):
    """Ensemble mean, total variance and epistemic variance from member means and sds of shape (M, n)."""
    # >>> SOLUTION
    epistemic = mu.var(axis=0)
    return mu.mean(axis=0), (sd**2).mean(axis=0) + epistemic, epistemic
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def knn_distance(fit, X, k=10):
    """Distance from each row of X to its k-th nearest training input, in standardised units (use fit.tree and fit.z)."""
    # >>> SOLUTION
    return fit.tree.query(fit.z(X), k=k)[0][:, -1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(3704)
X_train, y_train = draw(3000, rng)
X_val, y_val = draw(2000, rng)
fit = Fitted(X_train, y_train)
Z90 = stats.norm.ppf(0.95)

def calibrate(fit, X, y):
    mu, sd = fit.members(X)
    m_e, v_e, _ = combine(mu[:5], sd[:5])
    return np.array([evaluation.fit_sigma_scale(a_, b_, y) for a_, b_ in zip(mu, sd)]), evaluation.fit_sigma_scale(m_e, np.sqrt(v_e), y)

scale_1, scale_e = calibrate(fit, X_val, y_val)

def predict_all(fit, X, scale_1, scale_e):
    """Predictions and the four scores of each input."""
    mu, sd = fit.members(X)
    m_e, v_e, ep = combine(mu[:5], sd[:5])
    return dict(mu=mu, sd=sd * scale_1[:, None], mu_e=m_e, sd_e=np.sqrt(v_e) * scale_e, epistemic=np.sqrt(ep), distance=knn_distance(fit, X))

def scores_of(q):
    return {"plain sd": q["sd"][0], "ensemble sd": q["sd_e"], "epistemic sd": q["epistemic"], "distance": q["distance"]}

def evaluate(q, y, f):
    cov = np.mean(np.abs(y - q["mu"]) <= Z90 * q["sd"], axis=1)
    rm = np.sqrt(np.mean((q["mu"] - y) ** 2, axis=1))
    return dict(rmse_1=float(rm.mean()), excess_1=float(np.sqrt(np.mean((q["mu"] - f) ** 2, axis=1)).mean()), cov_1=float(cov.mean()), cov_1_range=[float(cov.min()), float(cov.max())],
                crps_1=float(np.mean([evaluation.crps_gaussian(a_, b_, y).mean() for a_, b_ in zip(q["mu"], q["sd"])])),
                rmse_e=float(np.sqrt(np.mean((q["mu_e"] - y) ** 2))), excess_e=float(np.sqrt(np.mean((q["mu_e"] - f) ** 2))), cov_e=float(np.mean(np.abs(y - q["mu_e"]) <= Z90 * q["sd_e"])),
                crps_e=float(evaluation.crps_gaussian(q["mu_e"], q["sd_e"], y).mean()), stated_e=float(np.mean(q["sd_e"] ** 2)), mse_e=float(np.mean((q["mu_e"] - y) ** 2)))

N_TEST = 20_000
tests = {("none", 0.0): draw(N_TEST, rng)}
for kind in KINDS:
    for s in (0.25, 0.5, 0.75, 1.0):
        tests[kind, s] = draw(N_TEST, rng, kind, s)
preds = {k: predict_all(fit, X, scale_1, scale_e) for k, (X, _) in tests.items()}
results["a4"] = {"scale": [float(scale_1.mean()), float(scale_e)]}
print(f"scale factors from validation: plain {scale_1.mean():.3f}, ensemble {scale_e:.3f}")
print(f"{'':>16s} {'RMSE':>12s} {'excess error':>14s} {'90 % coverage (plain: range)':>32s} {'CRPS':>14s}")
print(f"{'shift':>11s} {'s':>4s} {'plain':>6s} {'ens':>5s} {'plain':>8s} {'ens':>5s} {'plain':>10s} {'':>12s} {'ens':>7s} {'plain':>8s} {'ens':>6s}")
for (kind, s), (X, y_) in tests.items():
    r_ = evaluate(preds[kind, s], y_, conditional_mean(X, kind, s))
    results["a4"][f"{kind} {s:g}"] = r_
    print(f"{kind:>11s} {s:4.2f} {r_['rmse_1']:6.3f} {r_['rmse_e']:5.3f} {r_['excess_1']:8.3f} {r_['excess_e']:5.3f} {r_['cov_1']:10.3f} ({r_['cov_1_range'][0]:.2f}-{r_['cov_1_range'][1]:.2f}) {r_['cov_e']:8.3f} {r_['crps_1']:8.4f} {r_['crps_e']:6.4f}")

# %% [markdown]
# ## A5. Which scores see which shift
#
# For each shift, how well does a score tell a plot of the shifted region from a plot of region A?
#
# 1. Write `auroc(neg, pos)`, the probability that a positive case has the larger score (ties count half), through ranks.
# 2. Tabulate it for the four scores.
# 3. For the covariate and nuisance shifts the optimal score is known. A normal variable moved by $\Delta$ standard deviations has the best attainable AUROC $\Phi(\Delta/\sqrt2)$, here with $\Delta = 4s$. For the concept shift the best attainable value is $\tfrac12$.

# %%
def auroc(neg, pos):
    """P(score of a positive > score of a negative) + half the probability of a tie."""
    # >>> SOLUTION
    r = stats.rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

base = scores_of(preds["none", 0.0])
results["a5"] = {}
print(f"{'shift':>11s} {'s':>5s} " + " ".join(f"{k:>13s}" for k in base) + f" {'best possible':>14s}")
for (kind, s) in tests:
    if kind == "none":
        continue
    row = {k: auroc(base[k], sc) for k, sc in scores_of(preds[kind, s]).items()}
    row["best"] = float(stats.norm.cdf(4 * s / np.sqrt(2))) if kind in ("covariate", "nuisance") else 0.5 if kind == "concept" else None
    results["a5"][f"{kind} {s:g}"] = row
    print(f"{kind:>11s} {s:5.2f} " + " ".join(f"{row[k]:13.3f}" for k in base) + f" {row['best'] if row['best'] is not None else float('nan'):14.3f}")

# %% [markdown]
# **Stop and explain.** Put the last two tables side by side. (a) Order the four shifts at $s = 1$ by the loss of coverage and by the AUROC of the distance. (b) Why does the excess error of the label shift stay near $\lambda\sigma^2$? (c) What did the ensemble buy?

# %% [markdown] solution
# **Answer.** (a) The concept shift is by far the worst, with 7 % coverage instead of 90 %, and is the one no score sees: every AUROC is 0.5 within 0.01. By loss of coverage the label shift follows (77 %), then the covariate and the nuisance shift (ensemble 87 % each). By the AUROC of the distance the order is nearly reversed: covariate and nuisance 0.99, label 0.66, concept 0.50. The nuisance shift is as visible as the covariate shift, and its cost is the smallest in RMSE: 0.121 against 0.113 without shift, caused by weights on an irrelevant input that the training data did not force to zero. An OOD score answers "is this input unusual", not "is the prediction wrong". (b) Under the tilt the conditional mean moves by $\lambda\sigma^2(x)$, root mean square 0.095 at $s = 1$, which is small where the labels are precise. The remaining part of the excess error of 0.118 comes from the inputs, which have moved towards bright, dense canopies. A label shift is a concept shift of that size plus a shift of the inputs; with exact labels it would be a pure covariate shift. (c) Protection against the accident of one initialisation: at $s = 1$ of the covariate shift the single networks cover between 80 % and 89 % and the ensemble 87 %. The errors are nearly the same (0.196 against 0.197), because all members continue the same trend beyond the closed canopy. It bought nothing against the label and the concept shift: ten networks that learned the same outdated relation agree with each other. Ovadia et al. found ensembles the most robust of the methods they compared; here they have a small advantage where extrapolation is at stake and none elsewhere.

# %% [markdown]
# ## A6. Abstaining under shift
#
# A test set that is half region A and half shifted region, $s = 1$.
#
# 1. **Ranking.** Risk–coverage curves of the ensemble mean for the four scores and for the true conditional risk $r(x) = \sigma^2(x) + (\hat\mu(x) - f(x))^2$, where $f$ and $\sigma$ are those of the region each plot came from. Report the AURC and the RMSE of the 80 % kept.
# 2. **Chow's threshold.** Price an empty pixel at $c = 0.03$ and withhold where the stated variance $\hat\sigma^2$ of the ensemble exceeds $c$. Compare the cost the rule **believes** it pays, the mean of $\min(\hat\sigma^2, c)$, with the cost it pays, and with that of the same rule applied to $r(x)$.
# 3. **A gate.** Set each threshold so that 95 % of region A passes. Which share of the shifted region passes, and what is the RMSE there?

# %%
C_EMPTY = 0.03
results["a6"] = {"price": C_EMPTY}
Xa, ya = tests["none", 0.0]
qa = preds["none", 0.0]
X_gate, _ = draw(20_000, rng)
gate = {k: float(np.quantile(v, 0.95)) for k, v in scores_of(predict_all(fit, X_gate, scale_1, scale_e)).items()}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.3), sharex=True)
for j, kind in enumerate(KINDS):
    Xb, yb = tests[kind, 1.0]
    qb = preds[kind, 1.0]
    sq = np.concatenate([(qa["mu_e"] - ya) ** 2, (qb["mu_e"] - yb) ** 2])
    r_cond = np.concatenate([sd_true(X[:, 0], X[:, 1]) ** 2 + (q["mu_e"] - conditional_mean(X, kd, 1.0)) ** 2 for X, q, kd in ((Xa, qa, None), (Xb, qb, kind))])
    sb = scores_of(qb)
    sc = {k: np.concatenate([base[k], sb[k]]) for k in base}
    sc["true conditional risk"] = r_cond
    out = {k: dict(aurc=aurc(v, sq), rmse80=float(np.sqrt(risk_at(v, sq, 0.8)))) for k, v in sc.items()}
    # >>> SOLUTION
    stated = sc["ensemble sd"] ** 2
    believed = float(np.mean(np.minimum(stated, C_EMPTY)))
    paid = float(np.mean(np.where(stated <= C_EMPTY, sq, C_EMPTY)))
    best = float(np.mean(np.where(r_cond <= C_EMPTY, sq, C_EMPTY)))
    # === STUB
    #| believed, paid, best = ...   # TODO: believed cost, paid cost with the stated variance, paid cost with r_cond
    # <<< END
    out["chow"] = dict(believed=believed, paid=paid, best=best, kept=float(np.mean(sc["ensemble sd"] ** 2 <= C_EMPTY)))
    err_b = (qb["mu_e"] - yb) ** 2
    out["gate"] = {k: dict(passed=float(np.mean(sb[k] <= gate[k])), rmse=float(np.sqrt(err_b[sb[k] <= gate[k]].mean())) if np.any(sb[k] <= gate[k]) else None) for k in base}
    out["rmse_all"] = float(np.sqrt(sq.mean()))
    results["a6"][kind] = out
    print(f"\n{kind}: RMSE of the mixture {out['rmse_all']:.3f}")
    print("  AURC x 1000      " + ", ".join(f"{k} {1000 * out[k]['aurc']:.1f}" for k in sc))
    print("  RMSE at 80 %     " + ", ".join(f"{k} {out[k]['rmse80']:.3f}" for k in sc))
    print(f"  Chow at c = {C_EMPTY}  believed {believed:.4f}, paid {paid:.4f}, with the true conditional risk {best:.4f}; kept {out['chow']['kept']:.2f}")
    print("  gate: share of the shifted region let through (RMSE there)  " + ", ".join(f"{k} {g_['passed']:.2f} ({g_['rmse'] if g_['rmse'] is not None else float('nan'):.2f})" for k, g_ in out["gate"].items()))
    for k, v in sc.items():
        cov, risk = risk_coverage(v, sq)
        ax[j].plot(cov[1000::200], np.sqrt(risk[1000::200]), label=k, color="k" if k.startswith("true") else None)
    ax[j].set_title(kind); ax[j].set_xlabel("coverage")
ax[0].set_ylabel("RMSE of the plots kept"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) For which shifts is abstention by $\hat\sigma$ a protection? (b) The distance is the best detector of the covariate and nuisance shifts among the four. Is it the best score to abstain by?

# %% [markdown] solution
# **Answer.** (a) For the covariate shift: $\hat\sigma$ grows towards dense canopies, because the noise does, so the error-prone plots are also those with a large stated variance, and the rule withholds a quarter of the mixture. The cost it pays exceeds the cost it believes it pays in all four cases: by 6 % for the covariate and 10 % for the nuisance shift, by nearly 60 % for the label shift and sevenfold for the concept shift, where it withholds almost nothing. (b) No. Its AURC is the largest of the four scores in all four mixtures. Inside region A the distance says how rare the inputs are and not how noisy the label is; under the nuisance shift it withholds good predictions. The best ranking by a function of the input is by conditional risk (Result 3 of the notes), and the distance is at best a warning that the stated variance may no longer be trusted. A workable arrangement uses both: a gate on the distance (it lets 4 % of the region with dense canopies pass), and Chow's rule on $\hat\sigma^2$ behind it. Neither sees the concept shift, of which every gate lets 95 % pass.

# %% [markdown]
# ## A7. A runtime monitor and its false-alarm rate
#
# Plots arrive one after another during a flight. 1000 validation plots of region A serve as the reference. Three monitors watch the inputs over 1000 arrivals:
#
# 1. **Repeated KS.** After every 100 arrivals, a two-sample Kolmogorov–Smirnov test of the last 100 against the reference for each of the three inputs, each at level $0.05/3$. Ten looks, no correction for them.
# 2. **Corrected KS.** The same at level $0.05/30$.
# 3. **A test martingale** on the distance score (notes, section 7). Each arriving score $S_t$ is ranked among the reference and everything that arrived before it, $p_t = (\#\{S_i > S_t\} + U_t)/N_t$ with $N_t$ the number of scores including $S_t$ and $U_t \sim U(0, 1)$. Under exchangeability the $p_t$ are independent and uniform. Bet on small ones: the wealth $M_t = \frac19\sum_\kappa\prod_{i \le t}\kappa\,p_i^{\kappa - 1}$, $\kappa = 0.1, \dots, 0.9$. Alarm when $M_t \ge 20$.
#
# Write `rank_p_values` and `log_wealth`. Then measure: the false-alarm rate per flight without shift; the same with a **dependent** stream of unchanged distribution (neighbouring plots correlated at 0.9); the same when the reference scores are those of the **training** plots; and the detection rate and delay when the shift begins at arrival 300.

# %%
def rank_p_values(ref, stream, rng):
    """Sequential randomised rank p-values of a stream of scores; small means unusually large score."""
    # >>> SOLUTION
    T = len(stream)
    above_ref = len(ref) - np.searchsorted(np.sort(ref), stream, side="right")
    above_past = np.sum(np.tril(stream[None, :] > stream[:, None], -1), axis=1)
    return (above_ref + above_past + rng.random(T)) / (len(ref) + np.arange(1, T + 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

KAPPA = np.arange(1, 10) / 10

def log_wealth(p):
    """Logarithm of the mixture of power martingales after each p-value."""
    # >>> SOLUTION
    paths = np.cumsum(np.log(KAPPA)[:, None] + (KAPPA[:, None] - 1) * np.log(p), axis=1)
    return np.logaddexp.reduce(paths, axis=0) - np.log(len(KAPPA))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ks_statistics(ref_sorted, windows):
    """Two-sample KS distance of each row of windows from the reference."""
    w = np.sort(windows, axis=1)
    k = w.shape[1]
    lo = np.searchsorted(ref_sorted, w, side="left") / len(ref_sorted)
    hi = np.searchsorted(ref_sorted, w, side="right") / len(ref_sorted)
    return np.maximum(np.arange(1, k + 1) / k - lo, hi - np.arange(k) / k).max(axis=1)

N_REF, T_FLY, WIN, START = 1000, 1000, 100, 300
ROOT = np.sqrt(N_REF * WIN / (N_REF + WIN))
CRIT = {"KS, repeated": stats.kstwobign.isf(0.05 / 3) / ROOT, "KS, corrected": stats.kstwobign.isf(0.05 / 30) / ROOT}

def correlated_inputs(n, rng, phi=0.9):
    """Region A inputs with the same distribution, correlated from one arrival to the next."""
    g = rng.standard_normal((n, 3))
    for t in range(1, n):
        g[t] = phi * g[t - 1] + np.sqrt(1 - phi**2) * g[t]
    return np.column_stack([0.25 + 0.05 * g[:, 0], 0.4 + 0.6 * stats.norm.cdf(g[:, 1]), g[:, 2]])

train_scores = fit.tree.query(fit.z(X_train), k=10)[0][:, -1]

def first_alarms(rng, kind=None, s=0.0, start=0, dependent=False, ref_from_training=False):
    """Arrival at which each monitor first raises an alarm (inf if never)."""
    ref = draw(N_REF, rng)[0]
    if dependent:
        st = correlated_inputs(T_FLY, rng)
    else:
        st = draw(T_FLY, rng)[0] if start == T_FLY or kind is None else np.vstack([draw(start, rng)[0], draw(T_FLY - start, rng, kind, s)[0]])
    D = np.array([ks_statistics(np.sort(ref[:, j]), st[:, j].reshape(-1, WIN)) for j in range(3)]).max(axis=0)
    out = {k: (np.argmax(D > c) + 1) * WIN if np.any(D > c) else np.inf for k, c in CRIT.items()}
    ref_scores = rng.choice(train_scores, N_REF, replace=False) if ref_from_training else knn_distance(fit, ref)
    lw = log_wealth(rank_p_values(ref_scores, knn_distance(fit, st), rng))
    out["martingale"] = np.argmax(lw >= np.log(20)) + 1 if np.any(lw >= np.log(20)) else np.inf
    return out

rng = np.random.default_rng(3707)
MON = ("KS, repeated", "KS, corrected", "martingale")
results["a7"] = {"false": {}, "detect": {}}
REPS0, REPS1 = 1000, 100
for label, kw in (("independent", {}), ("dependent", dict(dependent=True)), ("training reference", dict(ref_from_training=True))):
    reps = REPS0 if label == "independent" else 300
    al = [first_alarms(rng, **kw) for _ in range(reps)]
    results["a7"]["false"][label] = {k: float(np.mean([np.isfinite(a_[k]) for a_ in al])) for k in MON}
    print(f"no shift, {label:>18s} ({reps} flights): share of flights with an alarm  " + ", ".join(f"{k} {v:.3f}" for k, v in results["a7"]["false"][label].items()))
print(f"\nshift from arrival {START}: share detected after the onset, median delay (false alarms before the onset not counted)")
for kind in KINDS:
    for s in (0.25, 0.5, 1.0):
        al = [first_alarms(rng, kind, s, START) for _ in range(REPS1)]
        row = {}
        for k in MON:
            t_ = np.array([a_[k] for a_ in al])
            t_ = t_[t_ > START] - START
            row[k] = dict(detected=float(np.mean(np.isfinite(t_))), delay=float(np.median(t_)) if np.isfinite(np.median(t_)) else None)
        results["a7"]["detect"][f"{kind} {s:g}"] = row
        print(f"{kind:>11s} {s:4.2f}  " + "   ".join(f"{k}: {v['detected']:.2f} ({v['delay'] if v['delay'] is not None else '-'})" for k, v in row.items()))

# %% [markdown]
# **Stop and explain.** (a) Which monitors keep their promise without shift, and what was the promise? (b) Why does correlation between neighbours break all three, and why does a reference made of training plots break the martingale? (c) The monitors raise an alarm for the nuisance shift and stay silent for the concept shift. What should a flight procedure do with an alarm, and with silence?

# %% [markdown] solution
# **Answer.** (a) The corrected KS test (5 % within sampling error) and the martingale (2 %) keep a false-alarm rate of at most 5 % per flight; the repeated KS test, each look of which has level 5 % by itself, gives an alarm in more than a third of the flights. The martingale's bound holds for a flight of any length, the corrected test's for the ten planned looks. (b) All three assume *exchangeable* inputs, not only the same distribution. A hundred correlated plots carry the information of a handful, their empirical distribution wanders, and the test takes the wandering for a shift: both KS monitors raise an alarm in every flight and the martingale in over 40 %. Neighbouring pixels and successive overlapping frames are of this kind: thin them, or use one value per frame, or set the threshold on whole undisturbed flights. A training plot has itself as its nearest neighbour, so training scores are systematically smaller than those of new plots from the same region: the martingale compares unlike things from the first arrival and raises a false alarm in about a quarter of the flights. The KS monitors do not use the scores and are unaffected. Use held-out data for the reference. (c) An alarm says that the inputs are not those of the validation; it is a reason to look, not a proof of error, and the cause decides (a warm camera housing, or a closed canopy). Silence says that the inputs look familiar. It is no evidence that the relation between inputs and fluorescence still holds; for that the flight needs labels or a reference. The choice of the watched quantity matters too: the martingale on the distance misses the weaker label shifts, which the tests on the separate inputs find, and is the faster one for strong covariate shifts (about 13 arrivals instead of a full window of 100).

# %% [markdown]
# ## Part B — OOD scores of a classifier (scikit-learn)
#
# Hendrycks & Gimpel proposed the **maximum softmax probability** (MSP) as the baseline score for unusual inputs. Three land-cover classes are described by six band reflectances (invented mean spectra, standard deviation 0.03 per band, and a common brightness factor of 10 %). Two classes are missing from training: **sparse crop**, halfway between crop and soil, and **snow**, far from everything and bright in all bands.
#
# 1. Train `MLPClassifier` on the three classes. Write `msp_score` (one minus the maximum probability, so that large means unusual).
# 2. Write `mahalanobis_score`: the smallest squared Mahalanobis distance to a class mean, with one pooled covariance matrix.
# 3. AUROC of both against the known classes with `sklearn.metrics.roc_auc_score`; check your `auroc` against it.

# %%
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

SPECTRA = {"crop": [0.04, 0.08, 0.05, 0.30, 0.45, 0.20], "grass": [0.06, 0.11, 0.09, 0.28, 0.34, 0.26], "soil": [0.12, 0.16, 0.21, 0.25, 0.29, 0.36]}
SPECTRA = {k: np.array(v) for k, v in SPECTRA.items()}
SPECTRA["sparse crop"] = 0.5 * (SPECTRA["crop"] + SPECTRA["soil"])
SPECTRA["snow"] = np.array([0.90, 0.88, 0.85, 0.80, 0.75, 0.15])

def spectra_of(name, n, rng):
    return SPECTRA[name] * (1 + 0.10 * rng.standard_normal((n, 1))) + 0.03 * rng.standard_normal((n, 6))

rng = np.random.default_rng(3708)
KNOWN = ("crop", "grass", "soil")
Xc = np.vstack([spectra_of(k, 1000, rng) for k in KNOWN]); yc = np.repeat([0, 1, 2], 1000)
Xt = np.vstack([spectra_of(k, 2000, rng) for k in KNOWN]); yt_ = np.repeat([0, 1, 2], 2000)
mc, sc_ = Xc.mean(axis=0), Xc.std(axis=0)

def msp_score(clf, X):
    """One minus the maximum softmax probability. clf was trained on standardised inputs (X - mc) / sc_."""
    # >>> SOLUTION
    return 1 - clf.predict_proba((X - mc) / sc_).max(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mahalanobis_score(X, X_tr, y_tr):
    """Smallest squared Mahalanobis distance to a class mean, pooled within-class covariance."""
    # >>> SOLUTION
    means = np.array([X_tr[y_tr == k].mean(axis=0) for k in np.unique(y_tr)])
    P = np.linalg.inv(np.cov((X_tr - means[y_tr]).T))
    d = X[:, None, :] - means[None]
    return np.einsum("nki,ij,nkj->nk", d, P, d).min(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["b"] = dict(accuracy=[], msp={k: [] for k in ("sparse crop", "snow")}, confidence_snow=[], own_minus_library=0.0)
ood = {k: spectra_of(k, 2000, rng) for k in ("sparse crop", "snow")}
for seed in range(5):
    clf = MLPClassifier((32,), alpha=1e-3, max_iter=300, random_state=seed).fit((Xc - mc) / sc_, yc)
    s_in = msp_score(clf, Xt)
    results["b"]["accuracy"].append(float(clf.score((Xt - mc) / sc_, yt_)))
    for k in ood:
        s_out = msp_score(clf, ood[k])
        a_lib = float(roc_auc_score(np.repeat([0, 1], [len(s_in), len(s_out)]), np.concatenate([s_in, s_out])))
        results["b"]["msp"][k].append(a_lib)
        results["b"]["own_minus_library"] = max(results["b"]["own_minus_library"], abs(a_lib - auroc(s_in, s_out)))
    results["b"]["confidence_snow"].append(float(np.median(1 - msp_score(clf, ood["snow"]))))
    if seed == 0:
        results["b"]["aurc"] = aurc(s_in, (clf.predict((Xt - mc) / sc_) != yt_).astype(float))
results["b"]["mahalanobis"] = {k: auroc(mahalanobis_score(Xt, Xc, yc), mahalanobis_score(ood[k], Xc, yc)) for k in ood}
rb = results["b"]
print(f"accuracy on the known classes {np.mean(rb['accuracy']):.3f}; AURC of the error with the MSP {rb['aurc']:.5f}")
for k in ood:
    print(f"{k:>12s}: AUROC of the MSP {np.round(rb['msp'][k], 3)} (five seeds), of the Mahalanobis distance {rb['mahalanobis'][k]:.3f}")
print(f"median confidence given to snow: {np.round(rb['confidence_snow'], 4)}; largest difference between auroc and scikit-learn {rb['own_minus_library']:.1e}")

# %% [markdown]
# **Stop and explain.** Which of the two unseen classes does the MSP find, how far can it be relied on for the other, and why?

# %% [markdown] solution
# **Answer.** It finds sparse crop (AUROC about 0.8), which lies between known classes: near a decision boundary the largest probability is low. Snow lies far outside. In three of the five networks its AUROC is zero to two decimals: snow is declared a known class with more certainty than practically every known pixel, because the logits of a network with ReLU units grow in proportion to the distance along a ray, and the confidence tends to 1. In the other two the AUROC is 0.71 and 0.90, presumably because a boundary of those networks, continued outwards, passes closer to snow; the median confidence is still above 0.9. Nothing in the performance on the known classes tells these networks apart. The MSP measures the distance to the nearest boundary, not to the data. The Mahalanobis distance separates snow completely in every case. It is the weaker score for sparse crop (0.66), which is not far from the data in its metric, since the common brightness factor and the noise make the classes wide. Two kinds of unusual input, two scores. That neither dominates is a property of the problem, and a single AUROC from one pair of data sets says little about a score in general.

# %% [markdown]
# ## Part C — Train on one flight, test on another
#
# **Own data, about 1.5 h.** There is no true fluorescence for your frames, so the labels are made by **injection** as in Week 3.1, with one change. There, half of the pixels of a block were left alone and the difference was scored, so the scene's own light cancelled. Here a *learned* retrieval is tested that sees the whole radiance of a block:
#
# - Blocks of $4 \times 4$ pixels. All 16 pixels of block $b$ receive $\iota_b \sim U(0, 3)$ in both bands.
# - Inputs of the network: the two block means, in the coordinates $x_1 = \bar L_\text{out}$ and $x_2 = \bar L_\text{in} - d\,\bar L_\text{out}$ with the band depth $d$ that the manifest states for the **training** flight. This is an invertible linear change of coordinates; it only speeds up training.
# - Label: $\iota_b$. Since $x_2 = (1 - d)(F_b + \iota_b) + {}$ noise, the network must learn the average natural fluorescence of its training blocks as an offset, and the variation of $F_b$ about it is label noise.
#
# Four tests of networks trained on the first flight:
#
# 1. **Random blocks.** Ground positions held out at random from the same flight.
# 2. **Another crop.** Trained on the left half of the frame, tested on the right half.
# 3. **Another flight.** Tested on the second flight of the manifest (if there is none, this test is left out).
# 4. **Another flight, harmonised.** If the second flight has reference frames, the panel gives the band depth $\hat d_b$ of each block directly, $\bar L_\text{in}/\bar L_\text{out}$ on a non-fluorescent panel, and $\bar L_\text{in}$ of the test is replaced by $\bar L_\text{in} - (\hat d_b - d)\,\bar L_\text{out}$.
#
# **Assumed**, and flagged in the results: the gain of your camera (for the shot noise of the injected signal), and the default band depth if the manifest has no irradiances.
#
# Write `block_inputs` and `harmonise`.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
K_GAIN, FULL_SCALE, BLOCK = 0.5, 65535.0, 4          # gain ASSUMED: replace with your Week 1.5 value
manifest = data.load_manifest()
dark, coef_cal, t_cal = {}, {}, {}
levels = data.load_calibration()
for c in ("in", "out"):
    lv = [l for l in levels if l.camera == c]
    dark[c] = float(lv[0].dark_level())
    coef_cal[c] = float(sum(l.radiance_ref for l in lv) / sum(l.roi_means().mean() - l.dark_level() for l in lv))
    t_cal[c] = lv[0].exposure_s

def load_flight(entry, max_frames=12):
    fr = data.load_flight_frames(entry["name"])
    n = min(len(fr["in"]), len(fr["out"]), max_frames)
    ny, nx = (s_ // BLOCK * BLOCK for s_ in fr["in"].shape[-2:])
    irr = entry.get("irradiance")
    coef = {c: coef_cal[c] * (t_cal[c] / entry["exposure_s"] if t_cal[c] and entry.get("exposure_s") else 1.0) for c in ("in", "out")}
    return dict(name=entry["name"], raw={c: np.asarray(fr[c][:n, :ny, :nx], float) for c in ("in", "out")}, coef=coef,
                d=irr["E_in"] / irr["E_out"] if irr else Scene().depth, d_assumed=irr is None)

def block_mean(a):
    """(n, ny, nx) -> (n, ny/B, nx/B)."""
    n, ny, nx = a.shape
    return a.reshape(n, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK).mean(axis=(2, 4))

def injected_radiance(flight, rng):
    """Inject iota_b into every pixel of each block. Returns (iota, L_in, L_out) as block means, each (n, by, bx)."""
    n, ny, nx = flight["raw"]["in"].shape
    iota = rng.uniform(0, 3, (n, ny // BLOCK, nx // BLOCK))
    up = np.repeat(np.repeat(iota, BLOCK, axis=1), BLOCK, axis=2)
    L = {}
    for c in ("in", "out"):
        add = up / flight["coef"][c]
        dn = np.clip(np.round(flight["raw"][c] + add + np.sqrt(K_GAIN * add) * rng.standard_normal(up.shape)), 0, FULL_SCALE)
        L[c] = block_mean(flight["coef"][c] * (dn - dark[c]))
    return iota, L["in"], L["out"]

def block_inputs(L_in, L_out, d):
    """Inputs (x1, x2) of the network, shape (number of blocks, 2)."""
    # >>> SOLUTION
    return np.column_stack([L_out.ravel(), (L_in - d * L_out).ravel()])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def harmonise(L_in, L_out, d_hat, d):
    """In-band radiance as it would have been with band depth d instead of d_hat."""
    # >>> SOLUTION
    return L_in - (d_hat - d) * L_out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def panel_depth(name, flight):
    """Band depth of each block from a non-fluorescent reference that fills the frame, or None if there is none of that shape."""
    try:
        ref = data.load_reference_frames(name)
        L = {c: flight["coef"][c] * (np.asarray(ref["frames"][c], float).mean(axis=0) - dark[c]) for c in ("in", "out")}
        ny, nx = flight["raw"]["in"].shape[-2:]
        if ref["roi"] != (slice(None), slice(None)):        # the panel covers part of the frame: one depth for all blocks
            return np.full((ny // BLOCK, nx // BLOCK), L["in"][ref["roi"]].mean() / L["out"][ref["roi"]].mean())
        if L["in"].shape[0] < ny or L["in"].shape[1] < nx:
            return None
        return (block_mean(L["in"][None, :ny, :nx]) / block_mean(L["out"][None, :ny, :nx]))[0]
    except (KeyError, ValueError, FileNotFoundError, TypeError, StopIteration):
        return None

flights = [load_flight(f) for f in manifest["flights"][:2]]
fl = flights[0]
rng = np.random.default_rng(3709)
REPEAT = 3                                             # independent injections into the same frames
draws = [injected_radiance(fl, rng) for _ in range(2 * REPEAT)]
by, bx = draws[0][0].shape[1:]
where = {"random": rng.random((by, bx)) < 0.6, "crop": np.broadcast_to(np.arange(bx) < bx // 2, (by, bx))}
held = rng.random((by, bx)) < 0.5                      # splits the positions not trained on: validation and test

def collect(draws, mask, d):
    X = np.vstack([block_inputs(Li[:, mask], Lo[:, mask], d) for _, Li, Lo in draws])
    return X, np.concatenate([i_[:, mask].ravel() for i_, _, _ in draws])

def own_row(q, y, q_ref):
    sc, ref = scores_of(q), scores_of(q_ref)
    err = q["mu_e"] - y
    return dict(rmse=float(np.sqrt(np.mean(err**2))), bias=float(err.mean()), stated=float(np.sqrt(np.mean(q["sd_e"] ** 2))),
                cov_1=float(np.mean(np.abs(y - q["mu"]) <= Z90 * q["sd"])), cov_e=float(np.mean(np.abs(err) <= Z90 * q["sd_e"])),
                auroc={k: auroc(ref[k], sc[k]) for k in sc}, rmse80={k: float(np.sqrt(risk_at(sc[k], err**2, 0.8))) for k in sc}, n=int(len(y)))

own = dict(standin=data.using_standin(), flights=[f["name"] for f in flights], gain_assumed=True, d_assumed=bool(fl["d_assumed"]), d_train=float(fl["d"]), n_frames=int(len(fl["raw"]["in"])), tests={})
models = {}
for split, train_mask in where.items():
    X_tr, y_tr = collect(draws[:REPEAT], train_mask & (held if split == "crop" else True), fl["d"])
    val_mask = (train_mask & ~held) if split == "crop" else (~train_mask & held)     # validation: same crop as the training, other positions
    X_va, y_va = collect(draws[REPEAT:], val_mask, fl["d"])
    f_ = Fitted(X_tr, y_tr, M=5, steps=500, seed=1)
    c1, ce = calibrate(f_, X_va, y_va)
    q_va = predict_all(f_, X_va, c1, ce)
    test_mask = ~train_mask if split == "crop" else ~train_mask & ~held
    X_te, y_te = collect(draws[REPEAT:], test_mask, fl["d"])
    own["tests"]["random blocks" if split == "random" else "another crop"] = own_row(predict_all(f_, X_te, c1, ce), y_te, q_va)
    models[split] = (f_, c1, ce, q_va, X_te)
f_, c1, ce, q_va, X_same = models["random"]
if len(flights) == 2:
    fl2 = flights[1]
    d2 = [injected_radiance(fl2, rng) for _ in range(REPEAT)]
    full = np.ones(d2[0][0].shape[1:], bool)
    X_b, y_b = collect(d2, full, fl["d"])
    own["tests"]["another flight"] = own_row(predict_all(f_, X_b, c1, ce), y_b, q_va)
    q_b = predict_all(f_, X_b, c1, ce)
    inside = q_b["distance"] <= np.quantile(q_va["distance"], 0.95)
    own["inside"] = dict(share=float(inside.mean()), bias=float((q_b["mu_e"] - y_b)[inside].mean()), cov_e=float(np.mean((np.abs(y_b - q_b["mu_e"]) <= Z90 * q_b["sd_e"])[inside]))) if inside.any() else None
    own["mean_prediction"] = [float(y_b.mean()), float(q_b["mu_e"].mean())]
    d_hat = panel_depth(fl2["name"], fl2)
    if d_hat is not None:
        X_h, y_h = collect([(i_, harmonise(Li, Lo, d_hat, fl["d"]), Lo) for i_, Li, Lo in d2], full, fl["d"])
        own["tests"]["flight, harmonised"] = own_row(predict_all(f_, X_h, c1, ce), y_h, q_va)
        own["panel_depth"] = [float(d_hat.min()), float(d_hat.mean()), float(d_hat.max())]
        print(f"band depth: {fl['d']:.4f} stated for the training flight; panel of {fl2['name']}: {d_hat.min():.4f} to {d_hat.max():.4f}, mean {d_hat.mean():.4f}")
print(f"trained on {fl['name']}, {own['n_frames']} frames; gain ASSUMED{'; band depth ASSUMED' if fl['d_assumed'] else ''}")
print(f"{'test':>20s} {'RMSE':>7s} {'bias':>7s} {'stated':>7s} {'90 % coverage: plain, ens':>26s} {'AUROC: ens sd, epistemic, distance':>36s} {'RMSE of 80 % kept: ens sd, distance':>37s}")
for k, r_ in own["tests"].items():
    print(f"{k:>20s} {r_['rmse']:7.3f} {r_['bias']:+7.3f} {r_['stated']:7.3f} {r_['cov_1']:18.3f} {r_['cov_e']:7.3f} {r_['auroc']['ensemble sd']:20.3f} {r_['auroc']['epistemic sd']:7.3f} {r_['auroc']['distance']:7.3f} {r_['rmse80']['ensemble sd']:24.3f} {r_['rmse80']['distance']:12.3f}")

if own.get("inside"):
    i_ = own["inside"]
    print(f"another flight: mean label {own['mean_prediction'][0]:.2f}, mean prediction {own['mean_prediction'][1]:.2f}; blocks inside the distance gate (95 % of validation): share {i_['share']:.2f}, bias {i_['bias']:+.2f}, coverage {i_['cov_e']:.2f}")

# %% [markdown]
# **The monitor on your flights.** Use the distance scores of the held-out blocks of the training flight as the reference and feed the martingale with 300 blocks in random order (the random order makes the blocks of one flight exchangeable, whatever their spatial correlation), drawn from held-out blocks of the same flight and from the second flight. Report the share of 200 orders with an alarm.
#
# Then ask what the injected labels could have told you. Change the natural fluorescence of the **test** blocks of the first flight by $\Delta F$, which adds $\Delta F$ to both radiances, hence $\Delta F$ to $x_1$ and $(1 - d)\,\Delta F$ to $x_2$, and compare the bias with that of the second flight.

# %%
pool = {"same flight": X_same}
if len(flights) == 2:
    pool["another flight"] = X_b
    if "flight, harmonised" in own["tests"]:
        pool["flight, harmonised"] = X_h
own["monitor"] = {}
rng = np.random.default_rng(3710)
for k, X_ in pool.items():
    hits = []
    for _ in range(200):
        if k == "same flight":                         # reference and stream: disjoint random parts of one pool
            pr = rng.permutation(len(X_)); half = len(pr) // 2
            ref_s, str_s = knn_distance(f_, X_[pr[:half]]), knn_distance(f_, X_[pr[half:half + 300]])
        else:
            ref_s, str_s = knn_distance(f_, X_same), knn_distance(f_, X_[rng.choice(len(X_), min(300, len(X_)), replace=False)])
        hits.append(np.any(log_wealth(rank_p_values(ref_s, str_s, rng)) >= np.log(20)))
    own["monitor"][k] = float(np.mean(hits))
print("share of orders with an alarm within 300 blocks:", own["monitor"])

X_r, y_r = collect(draws[REPEAT:], ~where["random"] & ~held, fl["d"])
own["natural_change"] = {}
for dF in (-1.0, -0.5, 0.5, 1.0):
    # >>> SOLUTION
    X_s = X_r + np.array([dF, (1 - fl["d"]) * dF])
    # === STUB
    #| X_s = ...   # TODO: the test inputs if the natural fluorescence of every block were larger by dF
    # <<< END
    own["natural_change"][f"{dF:+g}"] = float(np.mean(predict_all(f_, X_s, c1, ce)["mu_e"] - y_r))
print("bias if only the natural fluorescence changes by dF:", {k: round(v, 3) for k, v in own["natural_change"].items()})
truth = [data.data_root() / f["name"] / "truth_fluorescence.npy" for f in flights]
if own["standin"] and all(p_.exists() for p_ in truth):
    own["true_F_mean"] = [float(np.load(p_).mean()) for p_ in truth]
    print("true mean fluorescence of the two flights (known for the stand-in only):", np.round(own["true_F_mean"], 3))
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - List what differs between your two flights. For each item: does it change $p(x)$, $p(y \mid x)$ or both, for the inputs your retrieval uses?
# - Which of your flights, crops or dates would you hold out as a whole to estimate the error of the next campaign?
# - Which quantity in your processing chain plays the role of the camera-housing temperature, unusual but harmless?
# - Put a price on an empty pixel for one product of yours. Which share of the pixels would Chow's rule withhold?

# %% [markdown] solution
# **Pointers.** On the stand-in: blocks at random positions of the same flight are predicted with the error the ensemble states (0.24). The right half of the frame holds the fluorescence hot spot, so a network trained on the left reads part of the additional natural fluorescence as injected signal (bias $+0.16$): a concept shift with respect to the label $\iota$; the coverage falls to 74 % and the input scores hardly react (AUROC of the distance 0.61). The second flight has the same field and the same true fluorescence, but its band depth lies below the stated one over most of the frame. The in-band radiance is lower, and the network reads this as less fluorescence: it predicts 0.09 on average where 1.50 was injected, and its intervals cover 9 %. The stated standard deviation is **smaller** than at home (0.17 against 0.24), so abstaining by it keeps the worst blocks. The inputs are mostly outside the training range and the monitor raises the alarm. That is a property of this shift, not of the method: 18 % of the blocks pass a gate on the distance, and their bias is still $-0.81$. Harmonising the in-band radiance with the panel restores the error and the coverage, without labels and without retraining.
#
# **What this can show.** That a learned retrieval does not transfer between two flights, by how much its stated uncertainty is then wrong, whether an input score notices, and whether a correction restores it. This goes beyond the checkerboard test of Week 3.1, which passes whatever the band depth is, because here the scene's own light enters the prediction.
#
# **What it cannot show.** (1) The cause. A lower natural fluorescence gives a bias of the same sign as a lower band depth (the last table: $-0.82$ for $\Delta F = -1$), and only the panel, or the stand-in's truth, tells them apart. (2) The error for the *natural* fluorescence: the label is the added amount, and the network subtracts an average natural fluorescence that nobody measured. (3) Errors that act alike on injection and retrieval, such as a wrong calibration coefficient common to both flights. (4) Generality: two flights are one pair, and the six frames of the stand-in flight show the same ground, so held-out frames would not be independent of the training frames. That is why positions were held out, and even those are neighbours of training blocks.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
