# %% [markdown]
# # Lab 4.1 — Shapley values, and what an attribution is an answer to
#
# **Practice, 6.5 h.** Part A (from scratch): exact Shapley values of a game and its dividends; conditional against marginal attribution for the two radiance errors; a sampling estimator with its standard error; partial dependence, accumulated local effects and permutation importance. Part B (libraries `shap` and `interpret`): the tabular field of Week 2.10 with gradient boosting and an explainable boosting machine; attributions checked against your own code; Sobol indices; the same function in two sets of variables; how stable the attributions are.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.1` marks it.
#
# **Everything here is synthetic.** The field is the teaching model of Week 2.10; no number below was verified on real data.
#
# Two packages beyond the course requirements are used in Part B: `pip install shap==0.55.0 interpret-core==0.7.8` (about 16 MB together). Part A needs neither.

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # the machine is shared: one thread
import warnings
from itertools import permutations
from math import factorial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from uqcourse import spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

warnings.filterwarnings("ignore")
rng = np.random.default_rng(401)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Exact Shapley values of a game
#
# A game on $k$ players is a table of $2^k$ values $v(S)$. Store it as an array indexed by a **bitmask**: player $i$ is in $S$ when bit $i$ is set, so `v[0]` is the empty set and `v[2**k - 1]` the full one.
#
# 1. `shapley_exact(v)`: the weighted sum over the sets without $i$, $\phi_i = \sum_{S \not\ni i}\frac{|S|!\,(k - |S| - 1)!}{k!}\,[v(S \cup i) - v(S)]$.
# 2. `dividends(v)`: the coefficients $c_T$ of $v = \sum_T c_T u_T$ in the unanimity games (notes, section 3), $c_T = \sum_{S \subseteq T}(-1)^{|T| - |S|}v(S)$.
# 3. `shapley_from_dividends(c)`: each dividend shared equally among its members.
#
# Check them against each other on a random game, and against the average over all $k!$ orders. Then apply them to two **variance games** $v(S) = \mathbb V[\mathbb E[Y \mid X_S]]/\mathbb V[Y]$:
# - the three-input retrieval of Week 2.3, section 9, in the order $(\varepsilon_d, f, r)$; the conditional variances are given below;
# - **the irrelevant input**: $Y = X_3$, $X_1 = Z$, $X_2 = X_3 + Z$, with $X_3$ and $Z$ independent and of unit variance. $X_1$ is not in the model and is independent of $Y$.

# %%
def size(mask):
    return int(mask).bit_count()

def shapley_exact(v):
    """Shapley values of the game v, an array of length 2**k indexed by bitmask; trailing axes are carried along."""
    v = np.asarray(v, float)
    k = int(np.log2(len(v)))
    # >>> SOLUTION
    phi = np.zeros((k,) + v.shape[1:])
    for S in range(2**k):
        w = factorial(size(S)) * factorial(k - size(S) - 1) / factorial(k) if size(S) < k else 0.0
        for i in range(k):
            if not S >> i & 1:
                phi[i] += w * (v[S | 1 << i] - v[S])
    return phi
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dividends(v):
    """Coefficients c_T of v in the unanimity games."""
    # >>> SOLUTION
    c = np.array(v, float)
    for i in range(int(np.log2(len(c)))):            # Moebius inversion, one player at a time
        for S in range(len(c)):
            if S >> i & 1:
                c[S] -= c[S ^ 1 << i]
    return c
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def shapley_from_dividends(c):
    k = int(np.log2(len(c)))
    # >>> SOLUTION
    return np.array([sum(c[T] / size(T) for T in range(1, len(c)) if T >> i & 1) for i in range(k)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def shapley_by_orders(v):
    k = int(np.log2(len(v)))
    phi = np.zeros(k)
    for order in permutations(range(k)):
        S = 0
        for i in order:
            phi[i] += v[S | 1 << i] - v[S]
            S |= 1 << i
    return phi / factorial(k)

game = rng.normal(size=2**5); game[0] = 0.0
p1, p2, p3 = shapley_exact(game), shapley_from_dividends(dividends(game)), shapley_by_orders(game)
results["a1"] = dict(max_diff=float(max(np.abs(p1 - p2).max(), np.abs(p1 - p3).max())), efficiency=float(abs(p1.sum() - game[-1])))
print(f"random game, three ways: largest difference {results['a1']['max_diff']:.1e}; sum minus v(N): {results['a1']['efficiency']:.1e}")

# Week 2.3: Y = R (103.61 eps_d + 1.136 f), R uniform on (0.5, 1.5), f uniform on (0, 0.2), u(eps_d) = 0.15 %
Ve, Vf, Vr, Ver, Vfr = (103.61 * 0.0015) ** 2, 1.136**2 * 0.04 / 12, 0.1136**2 / 12, (103.61 * 0.0015) ** 2 / 12, 1.136**2 * 0.04 / 144
V = Ve + Vf + Vr + Ver + Vfr
# bitmask order: {}, e, f, ef, r, er, fr, efr
v_ret = np.array([0, Ve, Vf, Ve + Vf, Vr, Ve + Vr + Ver, Vf + Vr + Vfr, V]) / V
div_ret, sh_ret = dividends(v_ret), shapley_exact(v_ret)
v_irr = np.array([0, 0, 1 / 2, 1, 1, 1, 1, 1.0])     # {}, 1, 2, 12, 3, 13, 23, 123
sh_irr = shapley_exact(v_irr)
results["a1"].update(div_ret=div_ret.tolist(), sh_ret=sh_ret.tolist(), sh_irr=sh_irr.tolist(),
                     single_irr=float(v_irr[1]), total_irr=float(1 - v_irr[6]), div_irr=dividends(v_irr).tolist())
print("retrieval: dividends", div_ret.round(3), " Shapley effects", sh_ret.round(3))
print("irrelevant input: Shapley effects", sh_irr.round(4), f" first-order of X1 {v_irr[1]:.0f}, total of X1 {1 - v_irr[6]:.0f}")
print("irrelevant input: dividends", dividends(v_irr).round(3))

# %% [markdown]
# **Stop and explain.** What are the dividends of the retrieval's variance game in the language of Week 2.3? And how can $X_1$, which is neither in the model nor correlated with its output, have a positive Shapley effect?

# %% [markdown] solution
# **Answer.** They are the Sobol indices $S_u$: with independent inputs $v(S) = \sum_{u \subseteq S}S_u$, and the expansion in unanimity games is unique. The dividend of $\{\varepsilon_d, f\}$ is zero because the two do not interact. Sharing each interaction equally gives the Shapley effects 0.789, 0.141, 0.071 of Week 2.3.
#
# In the second game $X_1$ alone says nothing about $Y$, and nothing is left for it when the others are known: first-order and total index are both zero. But once $X_2 = X_3 + Z$ is known and $X_3$ is not, $X_1 = Z$ removes the disturbance from $X_2$: the gain is $1 - \tfrac12$. That happens in one of the six orders ($X_2, X_1, X_3$), so $\mathrm{Sh}_1 = \tfrac16 \times \tfrac12 = 1/12$. The value measures what $X_1$ is worth *as information*, in the company of other inputs. It says nothing about the model's dependence on $X_1$, which is nil. The bracket $S_i \le \mathrm{Sh}_i \le T_i$ needs independent inputs, and this game shows that it fails without them. The negative dividend of $\{X_2, X_3\}$ is redundancy, which cannot occur for independent inputs, where every dividend is a variance.

# %% [markdown]
# ## A2. The same formula, two value functions
#
# The prediction to be explained is the retrieval error to first order, $f(e_\text{in}, e_\text{out}) = A\,e_\text{in} - B\,e_\text{out}$, with $A = 104.36$, $B = 102.86$ and relative errors $e_\text{in} = \varepsilon_c + \varepsilon_d/2$, $e_\text{out} = \varepsilon_c - \varepsilon_d/2$ (Week 1.6); $u_c = 2\,\%$, $u_d = 0.15\,\%$, all means zero.
#
# - **Marginal** (interventional): $v_x(S) = \mathbb E[f(x_S, X_{\sim S})]$, the absent inputs drawn from their own distribution whatever $x_S$ is.
# - **Conditional** (observational): $v_x(S) = \mathbb E[f(X) \mid X_S = x_S]$.
#
# Implement both for a linear function of a zero-mean Gaussian vector. Apply them to two cells: **common**, $\varepsilon_c = +2\,\%$, $\varepsilon_d = 0$; **differential**, $\varepsilon_c = 0$, $\varepsilon_d = +0.15\,\%$. Then repeat the attribution in the coordinates $(\varepsilon_c, \varepsilon_d)$.

# %%
def value_marginal(beta, x):
    """Game (length 2**k) of f = beta @ x at the point x, zero-mean inputs, marginal value function."""
    k = len(beta)
    # >>> SOLUTION
    return np.array([sum(beta[i] * x[i] for i in range(k) if S >> i & 1) for S in range(2**k)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def value_conditional(beta, Sigma, x):
    """The same with E[f(X) | X_S = x_S] for X ~ N(0, Sigma)."""
    k = len(beta)
    # >>> SOLUTION
    g = Sigma @ beta                                  # Cov(X_i, f)
    v = np.zeros(2**k)
    for S in range(1, 2**k):
        idx = [i for i in range(k) if S >> i & 1]
        v[S] = g[idx] @ np.linalg.solve(Sigma[np.ix_(idx, idx)], x[idx])
    return v
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

A, B, U_C, U_D = 104.36, 102.86, 0.02, 0.0015
beta = np.array([A, -B])
M = np.array([[1, 0.5], [1, -0.5]])                   # (e_in, e_out) = M (eps_c, eps_d)
Sigma_modes = np.diag([U_C**2, U_D**2])
Sigma_e = M @ Sigma_modes @ M.T
rho = Sigma_e[0, 1] / np.sqrt(Sigma_e[0, 0] * Sigma_e[1, 1])
results["a2"] = dict(rho=float(rho))
print(f"correlation of the two radiance errors: {rho:.5f}")
for name, modes in (("common", np.array([U_C, 0.0])), ("differential", np.array([0.0, U_D]))):
    e = M @ modes
    row = dict(f=float(beta @ e), marginal=shapley_exact(value_marginal(beta, e)).tolist(),
               conditional=shapley_exact(value_conditional(beta, Sigma_e, e)).tolist(),
               modes_marginal=shapley_exact(value_marginal(M.T @ beta, modes)).tolist(),
               modes_conditional=shapley_exact(value_conditional(M.T @ beta, Sigma_modes, modes)).tolist())
    results["a2"][name] = row
    print(f"{name:12s} f = {row['f']:+.4f}   (L_in, L_out): marginal {np.round(row['marginal'], 4)}, conditional {np.round(row['conditional'], 4)}"
          f"   (common, differential): {np.round(row['modes_marginal'], 4)}")

pairs = rng.multivariate_normal(np.zeros(2), Sigma_e, 200_000)
# >>> SOLUTION
hybrid_d = pairs[:, 0] - np.roll(pairs[:, 1], 1)      # e_in of one cell, e_out of another
# === STUB
#| hybrid_d = ...   # TODO: differential error e_in - e_out of hybrid cells: e_in of one cell with e_out of an independent one
# <<< END
results["a2"]["hybrid_outside_3u"] = float(np.mean(np.abs(hybrid_d) > 3 * U_D))
results["a2"]["hybrid_f_sd"] = float(np.std(A * pairs[:, 0] - B * np.roll(pairs[:, 1], 1)))
results["a2"]["real_f_sd"] = float(np.std(pairs @ beta))
print(f"hybrids with a differential error beyond 3 u_d: {100 * results['a2']['hybrid_outside_3u']:.1f} % (real cells 0.3 %);"
      f" sd of f over hybrids {results['a2']['hybrid_f_sd']:.2f}, over real cells {results['a2']['real_f_sd']:.3f}")

# %% [markdown]
# **Stop and explain.** For the common-mode cell the marginal attribution says that $L_\text{in}$ contributes $+2.09$ and $L_\text{out}$ contributes $-2.06$ to an error of 0.03. In what sense is this true, and why would it mislead a colleague who asks which camera to recalibrate? What does the conditional attribution say instead, and is it better?

# %% [markdown] solution
# **Answer.** It is true of the formula: if $L_\text{in}$ alone were reset to its error-free value and $L_\text{out}$ were left as it is, the error would change by 2.09. No cell of this instrument is ever in that state; nearly nine in ten of the hybrids on which the attribution is computed have a differential error beyond three standard uncertainties. The colleague would conclude that both cameras are badly off and happen to compensate. They do not happen to: the two errors are one error, the common mode, and it is harmless.
#
# The conditional attribution is small for both radiances (0.021 and 0.009), because learning one radiance error hardly changes the expectation of $f$. That respects the joint distribution and still does not name the cause. It is also not a statement about the formula: an input that the formula ignores would receive a share as soon as it is correlated with one that it uses. For the differential cell the two agree to within one per cent, because there each radiance alone is uninformative and the pair carries everything.
#
# In the coordinates $(\varepsilon_c, \varepsilon_d)$ the inputs are independent, the two value functions coincide for this additive function, and the answer is the useful one: 0.03 from the common mode, or 0.155 from the differential one. The choice of variables did more than the choice of value function.

# %% [markdown]
# ## A3. A sampling estimator and its standard error
#
# $2^k$ coalitions are out of reach for large $k$. Draw instead a random order of the inputs and a random background row $X'$; start from $X'$ and switch the inputs to the values of $x$ one at a time in that order. The change of $f$ at each switch is one draw of $\phi_i$ for that input: unbiased for the marginal Shapley value, at a cost of $k + 1$ runs for all $k$ inputs.
#
# Model (a teaching version of the retrieval error, first order, with the reflectance as a factor as in Week 2.3): inputs $(\varepsilon_c, \varepsilon_d, R, f, \theta, n_\text{in}, n_\text{out})$,
# $$Y = 1.5\,\varepsilon_c + R\,(103.61\,\varepsilon_d + 1.136\,f - 1.09\,\theta^2) + \sqrt R\,(n_\text{in} + n_\text{out}).$$
# The noise levels 0.15 and 0.05 are assumed.
#
# 1. `exact_marginal`: all $2^7$ coalitions, each averaged over the whole background. This is the reference for *this* background of 256 rows.
# 2. `sample_shapley`: estimate and standard error from `M` independent orders; each draw uses one random background row.
# 3. Check the standard error: repeat 400 times with $M = 100$ and count how often $\hat\phi_i \pm 1.96\,\mathrm{se}_i$ contains the exact value.
# 4. **Antithetic pairs**: an order and its reverse on the same background row, averaged, count as one draw (so `M` orders give `M/2` draws).

# %%
K = 7
NAMES = ["eps_c", "eps_d", "R", "f", "theta", "n_in", "n_out"]

def model(X):
    ec, ed, R, f, th, n1, n2 = np.moveaxis(X, -1, 0)
    return 1.5 * ec + R * (103.61 * ed + 1.136 * f - 1.09 * th**2) + np.sqrt(R) * (n1 + n2)

def draw_inputs(n, g):
    return np.column_stack([0.02 * g.standard_normal(n), 0.0015 * g.standard_normal(n), g.uniform(0.5, 1.5, n), g.uniform(0, 0.2, n),
                            g.uniform(-0.5, 0.5, n), 0.15 * g.standard_normal(n), 0.05 * g.standard_normal(n)])

def exact_marginal(f, x, background):
    """Exact marginal Shapley values of f at x for a background sample: every coalition, every background row."""
    k = len(x)
    # >>> SOLUTION
    v = np.empty(2**k)
    for S in range(2**k):
        present = np.array([S >> i & 1 for i in range(k)], bool)
        v[S] = f(np.where(present, x, background)).mean()
    return shapley_exact(v)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sample_shapley(f, x, background, M, g, antithetic=False):
    """Permutation estimate and its standard error, both of length k."""
    k = len(x)
    # >>> SOLUTION
    n = M // 2 if antithetic else M
    order = np.argsort(g.random((n, k)), axis=1)
    rows = background[g.integers(len(background), size=n)]

    def contributions(order):
        rank = np.argsort(order, axis=1)                                 # position of each input in the order
        path = np.where(rank[:, None, :] < np.arange(k + 1)[None, :, None], x, rows[:, None, :])
        steps = np.diff(f(path), axis=1)                                 # (n, k): change of f at each position
        return np.take_along_axis(steps, rank, axis=1)

    d = contributions(order)
    if antithetic:
        d = (d + contributions(order[:, ::-1])) / 2
    return d.mean(axis=0), d.std(axis=0, ddof=1) / np.sqrt(n)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

background = draw_inputs(256, rng)
x0 = np.array([0.02, 0.0015, 1.4, 0.15, 0.4, -0.15, 0.05])
phi_exact = exact_marginal(model, x0, background)
results["a3"] = dict(f=float(model(x0)), base=float(model(background).mean()), exact=phi_exact.tolist())
print("prediction", model(x0).round(4), " base value", model(background).mean().round(4))
print("exact       ", dict(zip(NAMES, phi_exact.round(4).tolist())))

REP, MM = 400, 100
for name, anti in (("plain", False), ("antithetic", True)):
    est = [sample_shapley(model, x0, background, MM, rng, anti) for _ in range(REP)]
    ph, se = np.array([e[0] for e in est]), np.array([e[1] for e in est])
    cover = np.mean(np.abs(ph - phi_exact) <= 1.96 * se, axis=0)
    results["a3"][name] = dict(sd=ph.std(axis=0).tolist(), se=np.sqrt((se**2).mean(axis=0)).tolist(), bias=(ph.mean(axis=0) - phi_exact).tolist(), coverage=cover.tolist())
    print(f"{name:11s} sd over repeats {ph.std(axis=0)}  mean se {np.sqrt((se**2).mean(axis=0))}  coverage {cover.round(3)}")
rmse = []
for m in (25, 100, 400, 1600):
    e = np.array([sample_shapley(model, x0, background, m, rng)[0] for _ in range(100)]) - phi_exact
    rmse.append(float(np.sqrt((e**2).mean())))
results["a3"]["rmse"] = rmse
results["a3"]["slope"] = float(np.polyfit(np.log([25, 100, 400, 1600]), np.log(rmse), 1)[0])
print("rmse for 25, 100, 400, 1600 orders:", np.round(rmse, 4), f" slope {results['a3']['slope']:.2f}")

one = np.array([sample_shapley(model, x0, background[:1], 2, rng, True)[0] for _ in range(20)])
results["a3"]["antithetic_order_sd"] = float(one.std(axis=0).max())
phis_bg = np.array([exact_marginal(model, x0, draw_inputs(256, rng)) for _ in range(40)])
results["a3"]["background_sd"] = phis_bg.std(axis=0, ddof=1).tolist()
print(f"one background row, antithetic pair: sd over orders {results['a3']['antithetic_order_sd']:.1e}")
print("sd of the EXACT values over new backgrounds of 256 rows:", phis_bg.std(axis=0, ddof=1))

# %% [markdown]
# **Stop and explain.** Why does an antithetic pair remove the variance of the order completely for this model, and would it for any model? And which uncertainty does the standard error of the sampling estimator leave out?

# %% [markdown] solution
# **Answer.** For a fixed background row the switched function can be written as a sum of dividends (notes, section 3), and every term of this model involves at most two inputs. A two-input dividend goes to whichever arrives last; in an order and its reverse, each of the two is last once, so the pair of orders shares it equally, which is the Shapley value. With a three-way interaction this fails: in an order and its reverse the middle player is never last. What remains for this model is the variance over background rows.
#
# The pairs are nevertheless no better at equal cost: 100 orders in pairs use 50 background rows instead of 100, and for six of the seven inputs that loss outweighs the gain (standard deviations up to 1.4 times those of the plain estimator). Only $R$, which enters every interaction, profits.
#
# The standard error refers to the exact value *for this background sample of 256 rows*. A new sample gives other exact values, with a standard deviation that the error bar does not contain (last line), and no number of orders reduces it. The background is part of the definition of the attribution ("compared with what?") and has to be reported with it.

# %% [markdown]
# ## A4. Effect plots and permutation importance with dependent inputs
#
# Three curves claim to show the effect of $x_1$ on a prediction:
# - partial dependence, $\mathrm{PD}(z) = \mathbb E[f(z, X_2)]$;
# - the conditional mean, $\mathrm{M}(z) = \mathbb E[f(X) \mid X_1 = z]$;
# - accumulated local effects, $\mathrm{ALE}(z) = \int^z\mathbb E[\partial_1f(X) \mid X_1 = t]\,dt$, estimated from finite differences inside bins.
#
# Implement the three for column `j` of an array and test them on two functions of a standard bivariate normal pair with $\rho = 0.8$: $f = x_1x_2$ and $f = x_2$. Return the curves **centred** to zero mean over the data. Then the permutation importance: the mean squared change of $f$ when column $j$ is shuffled.

# %%
def partial_dependence(f, X, j, grid):
    # >>> SOLUTION
    out = []
    for z in grid:
        Xz = X.copy(); Xz[:, j] = z
        out.append(f(Xz).mean())
    out = np.array(out)
    # === STUB
    #| out = ...   # TODO: mean prediction with column j set to each grid value
    # <<< END
    return out - np.interp(X[:, j], grid, out).mean()

def conditional_mean(f, X, j, edges):
    which = np.clip(np.searchsorted(edges, X[:, j], side="right") - 1, 0, len(edges) - 2)
    fx = f(X)
    m = np.array([fx[which == b].mean() for b in range(len(edges) - 1)])
    return m - m[which].mean()                        # value per bin

def ale(f, X, j, edges):
    """ALE at the bin edges."""
    which = np.clip(np.searchsorted(edges, X[:, j], side="right") - 1, 0, len(edges) - 2)
    # >>> SOLUTION
    lo, hi = X.copy(), X.copy()
    lo[:, j], hi[:, j] = edges[which], edges[which + 1]
    diff = f(hi) - f(lo)
    local = np.array([diff[which == b].mean() for b in range(len(edges) - 1)])
    out = np.concatenate([[0.0], np.cumsum(local)])
    # === STUB
    #| out = ...   # TODO: accumulate the mean differences f(upper edge) - f(lower edge) of the points in each bin
    # <<< END
    return out - np.interp(X[:, j], edges, out).mean()

def permutation_importance(f, X, j, g):
    """E[(f(X) - f(X with column j shuffled))^2]."""
    # >>> SOLUTION
    Xp = X.copy(); Xp[:, j] = g.permutation(Xp[:, j])
    return float(np.mean((f(X) - f(Xp)) ** 2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

RHO = 0.8
XX = rng.multivariate_normal([0, 0], [[1, RHO], [RHO, 1]], 40_000)
edges = np.quantile(XX[:, 0], np.linspace(0, 1, 41))
mid = (edges[1:] + edges[:-1]) / 2
results["a4"] = {}
inner = np.abs(mid) < 2
for name, f in (("product", lambda X: X[:, 0] * X[:, 1]), ("x2 only", lambda X: X[:, 1])):
    pd_, m_, ale_ = partial_dependence(f, XX, 0, edges), conditional_mean(f, XX, 0, edges), ale(f, XX, 0, edges)
    deg = 2 if name == "product" else 1
    coef = [float(np.polyfit(edges[np.abs(edges) < 2], pd_[np.abs(edges) < 2], deg)[0]), float(np.polyfit(mid[inner], m_[inner], deg)[0]),
            float(np.polyfit(edges[np.abs(edges) < 2], ale_[np.abs(edges) < 2], deg)[0])]
    results["a4"][name] = dict(pd=coef[0], m=coef[1], ale=coef[2], perm=[permutation_importance(f, XX, j, rng) for j in (0, 1)])
    print(f"f = {name:8s} leading coefficient in x1: partial dependence {coef[0]:+.3f}, conditional mean {coef[1]:+.3f}, ALE {coef[2]:+.3f};"
          f"  permutation importances {np.round(results['a4'][name]['perm'], 2)}")

# %% [markdown]
# **Stop and explain.** For $f = x_2$, which of the three curves reports an effect of $x_1$, and why? For $f = x_1x_2$ all three differ. What does each describe?

# %% [markdown] solution
# **Answer.** Only the conditional mean: $\mathbb E[X_2 \mid X_1 = z] = 0.8\,z$. It attributes to $x_1$ what comes from its correlate. Partial dependence and ALE both change $x_1$ and hold $x_2$, so they return zero.
#
# For the product, partial dependence averages $z\,x_2$ over all $x_2$ and gives zero, including over pairs such as $(2, -2)$ that do not occur. ALE integrates the local slope $\mathbb E[X_2 \mid X_1 = t] = 0.8\,t$ and gives $0.4\,z^2$. The conditional mean gives $0.8\,z^2$: half from the change of $x_1$ and half from the change of $x_2$ that comes along with it. None is wrong; they answer "if $x_1$ were set at random", "if $x_1$ were nudged where the data are" and "what is predicted for cells with this $x_1$".

# %% [markdown]
# ## B1. The field of Week 2.10
#
# The generator is copied from Week 2.10: $64 \times 64$ cells with two measured radiances, an estimate of the sunlit fraction, the field angle and the number of frames; the target is the true fluorescence. The fluorescence yield is hidden.
#
# Two sets of variables for the same information:
# - **raw**: `L_in`, `L_out`, `sunlit`, `theta`, `n_frames`;
# - **physical**: `F0`, `L_out`, `sunlit`, `theta`, `n_frames`, where $F_0 = (L_\text{in} - dL_\text{out})/(1 - d)$ is the retrieval with the reference depth.
#
# The map between them is linear and invertible. First: what a linear regression does with each, and what its marginal attributions $\phi_i = \beta_i(x_i - \bar x_i)$ look like.

# %%
N_SIDE, STRIP = 64, 16
Q_DIFF, DELTA, THETA_MAX = 0.15, 0.035, 1.0
SCENE, CAM = Scene(), Camera()
D_REF = SCENE.depth                                  # depth seen by a sunlit horizontal reference on the optical axis
D_DIR = D_REF - Q_DIFF * DELTA
D_DIF = D_DIR + DELTA
T_IN, T_OUT = 3.0e-3, 1.2e-3                         # exposure times of the two cameras, s

def smooth_field(rng, ell):
    """Standardised Gaussian random field with correlation length of about `ell` cells."""
    pad = int(4 * ell)
    f = gaussian_filter(rng.standard_normal((N_SIDE + 2 * pad,) * 2), ell)[pad:-pad, pad:-pad]
    return (f - f.mean()) / f.std()

def depth_ratio(theta_deg):
    """Band depth at field angle theta relative to the axis, from the synthetic O2-A band of uqcourse.spectra."""
    wl = spectra.grid()
    E = spectra.irradiance(wl, 30.0)
    nodes = np.linspace(0.0, THETA_MAX, 9)
    d = np.array([spectra.band_depth(wl, E, spectra.shifted_centre(spectra.IN_CENTRE, t), spectra.shifted_centre(spectra.OUT_CENTRE, t))
                  for t in nodes])
    return np.interp(np.abs(theta_deg), nodes, d / d[0])

def make_field(seed=210):
    g = np.random.default_rng(seed)
    ii, jj = np.mgrid[0:N_SIDE, 0:N_SIDE]
    g_r, g_s, g_y = smooth_field(g, 5.0), smooth_field(g, 4.0), smooth_field(g, 8.0)
    r = 0.40 * (1 + 0.10 * g_r)
    s = np.clip(0.70 + 0.20 * g_s, 0.10, 1.0)
    yield_ = np.exp(0.25 * g_y + 0.08 * g_r)
    patch = np.hypot(ii - 40, jj - 24) < 6.5
    r, s, yield_ = np.where(patch, 0.65 * r, r), np.where(patch, np.clip(s + 0.3, 0, 1), s), np.where(patch, 0.35 * yield_, yield_)
    theta = THETA_MAX * (2 * ((jj % STRIP) + 0.5) / STRIP - 1)
    light = s * (1 - Q_DIFF) + Q_DIFF                               # irradiance relative to a sunlit horizontal surface
    F = SCENE.F * yield_ * light
    d_eff = depth_ratio(theta) * (s * (1 - Q_DIFF) * D_DIR + Q_DIFF * D_DIF) / light
    c = r * SCENE.E_out / np.pi * light                             # reflected continuum radiance
    L_in, L_out = c * d_eff + F, c + F
    n_frames = 1 + g.binomial(3, 0.5, size=F.shape)

    def measure(L, t_exp):
        dn = CAM.expose(np.repeat(L.ravel()[:, None], 4, axis=1), t_exp, g)
        used = np.arange(4)[None, :] < n_frames.ravel()[:, None]
        return ((dn * used).sum(axis=1) / n_frames.ravel() - CAM.dark) / (CAM.response * t_exp)

    table = pd.DataFrame(dict(i=ii.ravel(), j=jj.ravel(), L_in=measure(L_in, T_IN), L_out=measure(L_out, T_OUT),
                              sunlit=np.clip(s + 0.05 * g.standard_normal(s.shape), 0, 1).ravel(), theta=theta.ravel(),
                              n_frames=n_frames.ravel().astype(float), F=F.ravel()))
    hidden = dict(d_eff=d_eff.ravel(), patch=patch.ravel(), s=s.ravel(), r=r.ravel(), yield_=yield_.ravel())
    return table, hidden

tab, hidden = make_field()
tab["F0"] = fld(tab["L_in"], tab["L_out"], D_REF * SCENE.E_out, SCENE.E_out)
y = tab["F"].to_numpy()
SETS = dict(raw=["L_in", "L_out", "sunlit", "theta", "n_frames"], physical=["F0", "L_out", "sunlit", "theta", "n_frames"])
XS = {s: tab[c].to_numpy() for s, c in SETS.items()}
results["b1"] = dict(sd_F=float(y.std()), corr_raw=float(np.corrcoef(tab["L_in"], tab["L_out"])[0, 1]), corr_phys=float(np.corrcoef(tab["F0"], tab["L_out"])[0, 1]))
print(f"correlation L_in, L_out: {results['b1']['corr_raw']:.4f};  F0, L_out: {results['b1']['corr_phys']:.3f};  sd of the target {y.std():.3f}")
lin = {s: LinearRegression().fit(X, y) for s, X in XS.items()}
results["b1"]["max_pred_diff"] = float(np.abs(lin["raw"].predict(XS["raw"]) - lin["physical"].predict(XS["physical"])).max())
for s, X in XS.items():
    # >>> SOLUTION
    phi = lin[s].coef_ * (X - X.mean(axis=0))
    # === STUB
    #| phi = ...   # TODO: marginal attributions of the linear model for every cell, shape (4096, 5)
    # <<< END
    results["b1"][s] = dict(mean_abs=np.abs(phi).mean(axis=0).tolist(), coef=lin[s].coef_.tolist(), corr12=float(np.corrcoef(phi[:, 0], phi[:, 1])[0, 1]))
    print(f"linear model, {s:8s} mean |phi|: " + ", ".join(f"{n} {a:.3f}" for n, a in zip(SETS[s], np.abs(phi).mean(axis=0))))
print(f"largest difference between the two models' predictions: {results['b1']['max_pred_diff']:.1e}")

# %% [markdown]
# **Stop and explain.** The two linear models make identical predictions. Which variable is "most important", and is the question answerable?

# %% [markdown] solution
# **Answer.** In the raw variables $L_\text{in}$ and $L_\text{out}$ receive attributions of opposite sign that are each many times larger than the spread of the target and almost cancel; in the physical ones $L_\text{out}$ and $F_0$ lead with modest values. Same function of the same measurements. An attribution is a property of a function *and of a coordinate system*. In $(L_\text{in}, L_\text{out})$ it is dominated by a direction in which the field does not vary; in $(F_0, L_\text{out})$ each coordinate can be varied within the data while the other is held, and the attribution can be read.

# %% [markdown]
# ## B2. Gradient boosting: your code against `shap`
#
# Fit gradient boosting to both sets and explain 300 cells against a background of 100.
#
# 1. Exact marginal attributions with your `exact_marginal`, and `shap.TreeExplainer` with `feature_perturbation="interventional"`: they should agree to rounding.
# 2. `shap.TreeExplainer` without a background uses `tree_path_dependent`, which weights the branches of a tree by the number of training cells that took them. It is a different value function: neither of the two in section A2.
# 3. **Permuted rows are not cells.** Shuffle $L_\text{in}$, and compute the retrieval $F_0$ that each shuffled row implies. How many rows lie outside the range of $F_0$ in the data? And what does this do to the partial dependence of the boosted model on $L_\text{in}$, compared with the slope $1/(1 - d) = 1.67$ of the FLD formula?

# %%
import shap

def gbm():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, early_stopping=False, random_state=0)

pick = rng.choice(len(y), 400, replace=False)
bg_rows, cells = pick[:100], pick[100:]
gb = {s: gbm().fit(X, y) for s, X in XS.items()}
results["b2"] = {}
SV = {}
for s, X in XS.items():
    ex = shap.TreeExplainer(gb[s], X[bg_rows], feature_perturbation="interventional")
    SV[s] = ex.shap_values(X[cells], check_additivity=False)
    path = shap.TreeExplainer(gb[s]).shap_values(X[cells], check_additivity=False)
    # >>> SOLUTION
    own = np.array([exact_marginal(gb[s].predict, X[c], X[bg_rows]) for c in cells[:20]])
    # === STUB
    #| own = ...   # TODO: your exact attributions for the first 20 cells, shape (20, 5)
    # <<< END
    results["b2"][s] = dict(own_vs_shap=float(np.abs(own - SV[s][:20]).max()), mean_abs=np.abs(SV[s]).mean(axis=0).tolist(),
                            path_mean_abs=np.abs(path).mean(axis=0).tolist(), path_rms_diff=float(np.sqrt(np.mean((path - SV[s])[:, 0] ** 2))),
                            corr12=float(np.corrcoef(SV[s][:, 0], SV[s][:, 1])[0, 1]))
    print(f"{s:8s} largest |own - shap| {results['b2'][s]['own_vs_shap']:.1e};  mean |phi| interventional {np.abs(SV[s]).mean(axis=0).round(3)},"
          f" path-dependent {np.abs(path).mean(axis=0).round(3)};  rms difference for {SETS[s][0]}: {results['b2'][s]['path_rms_diff']:.3f}")

perm = rng.permutation(len(y))
F0_implied = fld(tab["L_in"].to_numpy()[perm], tab["L_out"].to_numpy(), D_REF * SCENE.E_out, SCENE.E_out)
lo, hi = tab["F0"].min(), tab["F0"].max()
# >>> SOLUTION
outside = float(np.mean((F0_implied < lo) | (F0_implied > hi)))
# === STUB
#| outside = ...   # TODO: share of shuffled rows whose implied F0 is outside the range of the data
# <<< END
grid = np.quantile(tab["L_in"], np.linspace(0.05, 0.95, 31))
pd_lin = partial_dependence(gb["raw"].predict, XS["raw"][bg_rows], 0, grid)
F0_pd = fld(grid[:, None], tab["L_out"].to_numpy()[bg_rows][None, :], D_REF * SCENE.E_out, SCENE.E_out)
results["b2"].update(outside=outside, outside_pd=float(np.mean((F0_pd < lo) | (F0_pd > hi))), F0_range=[float(lo), float(hi)], F0_implied_sd=float(F0_implied.std()),
                     pd_slope=float(np.polyfit(grid, pd_lin, 1)[0]), lin_slope=float(lin["raw"].coef_[0]), fld_slope=float(1 / (1 - D_REF)))
print(f"F0 in the data: {lo:.2f} to {hi:.2f}; implied by shuffled rows: sd {F0_implied.std():.1f}, outside the range {100 * outside:.0f} % (points of the partial dependence: {100 * results['b2']['outside_pd']:.0f} %)")
print(f"slope with respect to L_in: FLD formula {1 / (1 - D_REF):.2f}, linear model {lin['raw'].coef_[0]:.3f}, partial dependence of the boosted model {results['b2']['pd_slope']:.4f}")

# %% [markdown]
# **Stop and explain.** The boosted model's partial dependence on $L_\text{in}$ has a slope far below the FLD formula's. Is the model wrong?

# %% [markdown] solution
# **Answer.** Not on the data. More than nine in ten of the shuffled rows, and of the points at which the partial dependence is evaluated, combine an $L_\text{in}$ with an $L_\text{out}$ that no cell of the field could show, and a tree ensemble extrapolates there by whatever constant its outermost leaves hold. The training data put hardly any constraint on those values. The curve, the permutation importance and the interventional attribution in the raw variables are all averages over such points: they describe the model faithfully and the relation between radiance and fluorescence hardly at all.

# %% [markdown]
# ## B3. Interpretable by design: an explainable boosting machine
#
# An EBM is an additive model $f(x) = \beta_0 + \sum_if_i(x_i) + \sum_{(i,j)}f_{ij}(x_i, x_j)$ whose terms are fitted by boosting one variable at a time. Its terms *are* the model; there is nothing to approximate afterwards.
#
# 1. Compare errors of prediction (root mean square) for the linear model, boosting, and the EBM without and with three pairwise terms, on random and on spatially blocked folds (Week 2.10).
# 2. For the EBM without pairs, show that the marginal Shapley value is the centred term: $\phi_i(x) = f_i(x_i) - \overline{f_i}$, with the mean over the background.
# 3. **Read the model.** The filter shift makes $F_0$ too low by $a\,\theta^2L_\text{out}/100$; Week 2.10 found $a = 0.67$ on the hidden truth. A predictor of $F$ should undo it. Compare the curvature of the EBM's shape function of $\theta$ with the slope of its shape function of $F_0$.

# %%
import logging
logging.getLogger("interpret").setLevel(logging.ERROR)
from interpret.glassbox import ExplainableBoostingRegressor

def ebm(pairs):
    return ExplainableBoostingRegressor(interactions=pairs, outer_bags=2, max_rounds=500, learning_rate=0.05, smoothing_rounds=50, n_jobs=1, random_state=0)

MODELS = {"linear": LinearRegression, "boosting": gbm, "EBM": lambda: ebm(0), "EBM + 3 pairs": lambda: ebm(3)}
bi, bj = tab["i"].to_numpy() // 16, tab["j"].to_numpy() // 16
FOLDS = dict(random=rng.permutation(len(y)) % 4, blocked=(bi + 2 * bj) % 4)
results["b3"] = dict(rmse={})
print(f"{'rmse':26s} random  blocked   (sd of the target {y.std():.3f})")
for s, X in XS.items():
    for name, make in MODELS.items():
        row = {}
        for split, fold in FOLDS.items():
            p = np.empty(len(y))
            for k in range(4):
                p[fold == k] = make().fit(X[fold != k], y[fold != k]).predict(X[fold == k])
            row[split] = float(np.sqrt(np.mean((p - y) ** 2)))
        results["b3"]["rmse"][f"{s}/{name}"] = row
        print(f"{s:9s}{name:17s} {row['random']:6.3f} {row['blocked']:8.3f}")

X = XS["physical"]
e0, e3 = ebm(0).fit(X, y), ebm(3).fit(X, y)
# >>> SOLUTION
terms = e0.eval_terms(X)                                   # (n, 5): f_i(x_i) for every cell
phi_terms = terms[cells[:20]] - terms[bg_rows].mean(axis=0)
# === STUB
#| terms = e0.eval_terms(X)                                # (n, 5): f_i(x_i) for every cell
#| phi_terms = ...   # TODO: the marginal Shapley values of the first 20 cells, from the terms
# <<< END
own = np.array([exact_marginal(e0.predict, X[c], X[bg_rows]) for c in cells[:20]])
results["b3"]["terms_vs_shapley"] = float(np.abs(own - phi_terms).max())
print(f"EBM without pairs: largest |centred term - exact Shapley value| {results['b3']['terms_vs_shapley']:.1e}")

names = SETS["physical"]
theta, F0 = X[:, 3], X[:, 0]
curv = float(np.polyfit(theta**2, terms[:, 3], 1)[0])
central = np.abs(F0 - np.median(F0)) < 0.5
slope_F0 = float(np.polyfit(F0[central], terms[central, 0], 1)[0])
results["b3"].update(theta_curvature=curv, slope_F0=slope_F0, ratio=curv / slope_F0, physics=0.666 * float(tab["L_out"].mean()) / 100,
                     pairs=[[int(a) for a in t] for t in e3.term_features_ if len(t) == 2])
print(f"shape of theta: {curv:+.3f} theta^2;  slope of the F0 term {slope_F0:.3f};  ratio {curv / slope_F0:.2f};  physics at the mean L_out {results['b3']['physics']:.2f}")
print("pairs chosen:", [f"{names[a]} x {names[b]}" for a, b in results["b3"]["pairs"]])

fig, ax = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
for a, j in zip(ax, range(4)):
    o = np.argsort(X[:, j]); a.plot(X[o, j], terms[o, j]); a.set_xlabel(names[j]); a.axhline(0, lw=0.5, color="grey")
ax[0].set_ylabel("term of the EBM"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The shape function of $\theta$ corrects much less than the physics asks for, and the ratio to the slope of $F_0$ comes out about right. Why? What would a reader conclude who took the shape function for the filter's response?

# %% [markdown] solution
# **Answer.** The model is trained to predict $F$ from noisy inputs with least squared error; it is not an inverse of the instrument. $F_0$ carries camera noise of about 0.34 per cell, comparable with the spread of $F$, so the predictor trusts it only in part: the slope of its term is well below one (regression attenuation, Week 1.6). The correction for the filter shift acts on $F_0$ and is scaled down by the same factor. A reader who took the curve at face value would report a filter shift about a third of the true one. An interpretable model shows exactly what it does; what its terms mean still needs the measurement model.

# %% [markdown]
# ## B4. Importances, five ways, and the Sobol indices
#
# For the boosted model on the physical variables, compute
#
# 1. the **Sobol indices** of the model when its inputs are drawn independently from their marginals (shuffle each column), with the Saltelli and Jansen estimators of Week 2.3;
# 2. for the same independent inputs, from the marginal Shapley values: $\mathbb E[(\phi_i - \bar\phi_i)^2]/V$ and $\mathrm{Cov}(\phi_i, f)/V$. The notes (section 5) prove that the second **is** the Shapley effect and that $S_i \le \mathbb E[(\phi_i - \bar\phi_i)^2]/V \le \mathrm{Sh}_i \le T_i$;
# 3. on the real, dependent rows: the permutation importance divided by $2V$;
# 4. **the information in the variables**: refit the model for every one of the 32 subsets, take the cross-validated $R^2$ as the value of the subset, and compute its Shapley values. This is an estimate of the variance game with the true dependence.

# %%
f = gb["physical"].predict
N = 8000
indep = lambda g: np.column_stack([g.choice(X[:, j], N) for j in range(5)])
SA, SB = indep(rng), indep(rng)
fA, fB = f(SA), f(SB)
V = np.concatenate([fA, fB]).var()
S1, ST = np.empty(5), np.empty(5)
for j in range(5):
    AB = SA.copy(); AB[:, j] = SB[:, j]
    fAB = f(AB)
    # >>> SOLUTION
    S1[j], ST[j] = np.mean((fB - fB.mean()) * (fAB - fA)) / V, np.mean((fA - fAB) ** 2) / (2 * V)
    # === STUB
    #| S1[j], ST[j] = ..., ...   # TODO: first-order (Saltelli) and total (Jansen) index
    # <<< END
n_ex = 1000
ex = shap.TreeExplainer(gb["physical"], shap.maskers.Independent(SB[:200], max_samples=200), feature_perturbation="interventional")
phi_ind = np.vstack([ex.shap_values(SA[m:m + 200], check_additivity=False) for m in range(0, n_ex, 200)])
fx = fA[:n_ex]
# >>> SOLUTION
msq = phi_ind.var(axis=0) / fx.var()
cov = np.array([np.cov(phi_ind[:, j], fx, ddof=0)[0, 1] for j in range(5)]) / fx.var()
# === STUB
#| msq = ...   # TODO: variance of phi_j over the rows, divided by the variance of f
#| cov = ...   # TODO: covariance of phi_j with f, divided by the variance of f
# <<< END
perm_imp = np.array([np.mean([permutation_importance(f, X, j, rng) for _ in range(3)]) for j in range(5)]) / (2 * f(X).var())

def information_game(X, fold):
    """Cross-validated R^2 and predictions of boosting refitted on every subset of the columns."""
    r2, preds = np.zeros(32), np.full((len(y), 32), y.mean())
    for S in range(1, 32):
        idx = [j for j in range(5) if S >> j & 1]
        for k in range(4):
            preds[fold == k, S] = gbm().fit(X[fold != k][:, idx], y[fold != k]).predict(X[fold == k][:, idx])
        r2[S] = 1 - np.mean((preds[:, S] - y) ** 2) / y.var()
    return r2, preds

r2_phys, _ = information_game(X, FOLDS["random"])
r2_raw, preds_raw = information_game(XS["raw"], FOLDS["random"])
info, info_raw = shapley_exact(r2_phys), shapley_exact(r2_raw)
results["b4"] = dict(S=S1.tolist(), T=ST.tolist(), msq=msq.tolist(), cov=cov.tolist(), perm=perm_imp.tolist(), info=info.tolist(), info_raw=info_raw.tolist(),
                     r2_full=float(r2_phys[-1]), r2_full_raw=float(r2_raw[-1]), drop=[float(r2_phys[-1] - r2_phys[31 ^ 1 << j]) for j in range(5)], r2_single=[float(r2_phys[1 << j]) for j in range(5)],
                     r2_single_raw=[float(r2_raw[1 << j]) for j in range(5)], sum_S=float(S1.sum()), sum_T=float(ST.sum()))
print(f"{'':34s}" + "".join(f"{n:>10s}" for n in names) + f"{'sum':>8s}")
for lab, row in (("first-order Sobol", S1), ("var(phi)/V", msq), ("cov(phi, f)/V = Shapley effect", cov), ("total Sobol", ST), ("permutation / 2V, real rows", perm_imp), ("information (R^2 game)", info)):
    print(f"{lab:34s}" + "".join(f"{v:10.3f}" for v in row) + f"{np.sum(row):8.3f}")
print(f"information, raw variables        " + "".join(f"{v:10.3f}" for v in info_raw) + f"{info_raw.sum():8.3f}    (columns: {', '.join(SETS['raw'])})")
print(f"R^2 with all five variables: {r2_phys[-1]:.3f};  loss of R^2 when one is removed:", np.round(results["b4"]["drop"], 3))
print("R^2 of single variables: physical", np.round(results["b4"]["r2_single"], 3), " raw", np.round(results["b4"]["r2_single_raw"], 3))

# %% [markdown]
# **Stop and explain.** `sunlit` alone predicts a fifth of the variance of $F$, and the Sobol indices of the fitted model give it a small share. Which statement is about the model and which about the field? Which would you quote when deciding whether to keep the sunlit-fraction product in the processing chain?

# %% [markdown] solution
# **Answer.** The Sobol indices, the variance of $\phi$, its covariance with $f$ and the permutation importance are statements about the fitted function: how much its output moves when one input is moved and the others are not. The information game is a statement about the joint distribution of field and target: how much better $F$ can be predicted once the variable is known. Brightness $L_\text{out}$ and the sunlit fraction are strongly correlated, so the function can use one and ignore the other, and refitting without `sunlit` loses only 0.024 of an $R^2$ of 0.78, although `sunlit` alone reaches 0.22.
#
# For the decision the relevant number is neither: it is the loss of $R^2$ when `sunlit` is removed and everything else is kept, $v(N) - v(N \setminus i)$, on folds that resemble the intended use. A Shapley value averages this with the gains in all other coalitions, including those in which the variable would never be used.

# %% [markdown]
# ## B5. One cell, four explanations, and their stability
#
# 1. For the boosted models on the **raw** variables, compare for the 300 cells the interventional attribution of $L_\text{in}$ with the conditional one, estimated from the 32 refits of B4: the game $v_x(S) = \hat{\mathbb E}[F \mid X_S = x_S]$.
# 2. Refit boosting on six bootstrap samples of the cells. How much do the attributions of a cell vary between refits, compared with how much the prediction varies, for raw and for physical variables?

# %%
# >>> SOLUTION
phi_cond = shapley_exact(preds_raw[cells].T)               # (5, 300): the 32 refits as a game, cell by cell
# === STUB
#| phi_cond = ...   # TODO: Shapley values of the 32-refit game for each of the 300 cells, shape (5, 300)
# <<< END
results["b5"] = dict(mean_abs_conditional=np.abs(phi_cond).mean(axis=1).tolist(), corr12_conditional=float(np.corrcoef(phi_cond[0], phi_cond[1])[0, 1]),
                     opposite_marginal=float(np.mean(SV["raw"][:, 0] * SV["raw"][:, 1] < 0)), opposite_conditional=float(np.mean(phi_cond[0] * phi_cond[1] < 0)))
print("raw variables, mean |phi|: interventional", np.abs(SV["raw"]).mean(axis=0).round(3), " conditional (refits)", np.abs(phi_cond).mean(axis=1).round(3))
print(f"cells in which L_in and L_out get opposite signs: interventional {results['b5']['opposite_marginal']:.2f}, conditional {results['b5']['opposite_conditional']:.2f}")

for s, Xs in XS.items():
    phis, preds = [], []
    for b in range(6):
        idx = np.random.default_rng(1000 + b).integers(len(y), size=len(y))
        m = gbm().fit(Xs[idx], y[idx])
        phis.append(shap.TreeExplainer(m, Xs[bg_rows], feature_perturbation="interventional").shap_values(Xs[cells], check_additivity=False))
        preds.append(m.predict(Xs[cells]))
    phis, preds = np.array(phis), np.array(preds)
    # >>> SOLUTION
    sd_phi, sd_pred = phis.std(axis=0, ddof=1), preds.std(axis=0, ddof=1)
    # === STUB
    #| sd_phi, sd_pred = ..., ...   # TODO: standard deviations over the refits, shapes (300, 5) and (300,)
    # <<< END
    results["b5"][s] = dict(sd_phi=np.sqrt((sd_phi**2).mean(axis=0)).tolist(), sd_pred=float(np.sqrt((sd_pred**2).mean())), sd_sum12=float(np.sqrt((phis[..., 0] + phis[..., 1]).var(axis=0, ddof=1).mean())))
    print(f"{s:8s} sd over refits: prediction {results['b5'][s]['sd_pred']:.3f}; phi " + ", ".join(f"{n} {v:.3f}" for n, v in zip(SETS[s], results["b5"][s]["sd_phi"]))
          + f";  phi_1 + phi_2: {results['b5'][s]['sd_sum12']:.3f}")

# %% [markdown]
# **Stop and explain.** Write the sentence you would put under a map of "contribution of $L_\text{in}$ to the predicted fluorescence", so that a reader cannot misuse it.

# %% [markdown] solution
# **Answer.** The refits move the attribution of $L_\text{in}$ about twice as much as that of $F_0$, which takes its place in the physical set, and that of $L_\text{out}$ about 1.3 times as much as in the physical set. In both sets the sum of the two attributions varies less than the prediction itself (0.053 against 0.061, and 0.037 against 0.046). The sign is the larger problem: the two radiances receive opposite signs in 80 % of the cells under the marginal value function and in 12 % under the conditional one.
#
# A possible caption: "Change of this model's prediction when $L_\text{in}$ is switched from the values of a background of 100 field cells to the cell's own value, averaged over all combinations of the other inputs, most of which pair radiances that do not occur together; refitting the model on a bootstrap sample changes the value by the amount shown in the second panel; it is not the effect of in-band radiance on fluorescence, nor a share of the measurement error." If that sentence is too long for the map, the map is probably not the right product. The same figure in the variables $(F_0, L_\text{out}, \dots)$ needs fewer warnings.

# %%
save_results(results)
