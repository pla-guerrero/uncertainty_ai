# %% [markdown]
# # Lab 4.8 — Causal and counterfactual explanation
#
# **Practice, 6.5 h.** Part A (from scratch): a linear-Gaussian structural causal model on all three rungs; the Darmois construction; adjustment against the naive contrast, with intervals and coverage. Part B (libraries where they help): the tabular regression of Week 2.10 explained by nearest counterfactuals, with and without a causal graph, and checked by carrying the recommended action out in the simulator; attribution against causal effect.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.8` marks it.
#
# **Everything here is synthetic.** The causal graph of Part A3 is an illustrative assumption with assumed coefficients, not a finding about plants. The field of Part B is the teaching generator of Week 2.10.
#
# Suggested split: A1 1 h, A2 1.5 h, A3 2 h, B 2 h.

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # the machine is shared: one thread

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from sklearn.decomposition import FastICA
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

from uqcourse import spectra
from uqcourse.evaluation import clopper_pearson
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

rng = np.random.default_rng(48)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. One model, three rungs
#
# The linear-Gaussian model of the notes, section 5: soil dryness $Z$, stress index $W$, reflectance $R$, retrieved fluorescence $\hat F$,
#
# $$Z = U_Z,\quad W = 0.8Z + U_W,\quad R = 0.40 - 0.03W + U_R,\quad \hat F = 1.5 - 0.05Z - 0.15W - 2.56R + U_F,$$
#
# with independent normal $U$ of standard deviation $1, 0.6, 0.02, 0.05$. In matrix form $\mathbf v = \mathbf c + B\mathbf v + \mathbf u$, with $B$ strictly lower triangular.
#
# 1. Implement `solve_scm`: the variables from the noises, with optional interventions `do = {index: value}` (the equation of that variable is replaced by the constant).
# 2. Implement `counterfactual`: abduction, action, prediction for one fully observed unit.
# 3. Compare, for $W = 1$: $\mathbb E[\hat F \mid W = 1]$ (from observational samples, by regression of $\hat F$ on $W$), $\mathbb E[\hat F \mid do(W = 1)]$, and for the unit $(Z, W, R, \hat F) = (1, 1, 0.36, 0.45)$ the value $\hat F$ would have had with $W = 0$.

# %%
NAMES = ["Z", "W", "R", "Fhat"]
C_SCM = np.array([0.0, 0.0, 0.40, 1.5])
B_SCM = np.array([[0, 0, 0, 0], [0.8, 0, 0, 0], [0, -0.03, 0, 0], [-0.05, -0.15, -2.56, 0]], float)
SD_SCM = np.array([1.0, 0.6, 0.02, 0.05])

def solve_scm(u, do=None):
    """Variables v (n, 4) of v = c + B v + u for noises u (n, 4); `do` maps an index to the value it is set to."""
    do = do or {}
    # >>> SOLUTION
    v = np.zeros_like(np.atleast_2d(u), dtype=float)
    for j in range(v.shape[1]):                          # causal order
        v[:, j] = do[j] if j in do else C_SCM[j] + v @ B_SCM[j] + np.atleast_2d(u)[:, j]
    return v
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def counterfactual(v_obs, do):
    """The values the observed unit would have had under `do`."""
    # >>> SOLUTION
    v_obs = np.atleast_2d(v_obs)
    u = v_obs - C_SCM - v_obs @ B_SCM.T                  # abduction
    return solve_scm(u, do)[0]                           # action and prediction
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

u = SD_SCM * rng.standard_normal((400_000, 4))
obs = solve_scm(u)
slope_obs, icpt_obs = np.polyfit(obs[:, 1], obs[:, 3], 1)
do1, do0 = solve_scm(u, {1: 1.0})[:, 3].mean(), solve_scm(u, {1: 0.0})[:, 3].mean()
unit = np.array([1.0, 1.0, 0.36, 0.45])
cf = counterfactual(unit, {1: 0.0})
results["a1"] = dict(assoc_at_1=float(icpt_obs + slope_obs), naive_slope=float(slope_obs), do_at_1=float(do1), do_at_0=float(do0),
                     effect=float(do1 - do0), cf_R=float(cf[2]), cf_F=float(cf[3]), unit_effect=float(unit[3] - cf[3]))
print(f"rung 1: E[Fhat | W = 1]     = {icpt_obs + slope_obs:.4f}   slope {slope_obs:+.4f}")
print(f"rung 2: E[Fhat | do(W = 1)] = {do1:.4f}   effect of do(1) against do(0) {do1 - do0:+.4f}")
print(f"rung 3: the unit {unit} under W = 0: R = {cf[2]:.3f}, Fhat = {cf[3]:.4f}; its own effect {unit[3] - cf[3]:+.4f}")

# %% [markdown]
# **Rung 2 does not fix rung 3.** $W$ and $U$ are independent fair coins. Model $M_1$: $Y = U$. Model $M_2$: $Y = W \oplus U$ (exclusive or). Simulate both: compare $P(Y = 1 \mid do(W = w))$, and for the units with $W = 0$, $Y = 1$ compute the fraction that would have had $Y = 1$ under $W = 1$.

# %%
w_, u_ = rng.integers(0, 2, 100_000), rng.integers(0, 2, 100_000)
results["a1"]["xor"] = {}
for name, mech in (("M1", lambda w, u: u + 0 * w), ("M2", lambda w, u: w ^ u)):
    y_ = mech(w_, u_)
    # >>> SOLUTION
    p_do = [float(mech(np.full_like(u_, w), u_).mean()) for w in (0, 1)]
    sel = (w_ == 0) & (y_ == 1)
    p_cf = float(mech(np.ones_like(u_), u_)[sel].mean())
    # === STUB
    #| p_do = ...   # TODO: [P(Y = 1 | do(W = 0)), P(Y = 1 | do(W = 1))]
    #| p_cf = ...   # TODO: among units with W = 0 and Y = 1, the fraction with Y = 1 under W = 1
    # <<< END
    results["a1"]["xor"][name] = dict(p_do=p_do, p_cf=p_cf)
    print(f"{name}: P(Y=1 | do(0)) = {p_do[0]:.3f}, P(Y=1 | do(1)) = {p_do[1]:.3f};  P(Y would be 1 under W=1 | W=0, Y=1) = {p_cf:.3f}")

# %% [markdown]
# **Stop and explain.** Why is the effect for the single unit equal to the average effect in the first model? And what experiment would tell $M_1$ from $M_2$?

# %% [markdown] solution
# **Answer.** The equations are linear with additive noise, so the noises cancel in the difference between the unit's two values: every unit has the same effect. The noises matter for the *level* of the counterfactual (0.523 for this unit, against an average of 0.476 under $do(W = 0)$), not for the difference. With an interaction between $W$ and a noise this would fail.
#
# No experiment on $W$ and $Y$ does, as long as one unit is seen under one value of $W$: both models give the same distribution under each intervention. The difference lies in the joint behaviour of the two potential values of one unit. Observing $U$, or assuming that the effect does not change sign between units, would settle it. That is why a counterfactual statement always rests on the functional form of the model, besides the graph and the data.

# %% [markdown]
# ## A2. The Darmois construction
#
# Two independent Laplace sources with unit variance are mixed by the invertible, smooth map
#
# $$x_1 = s_1 + 0.8\,s_2, \qquad x_2 = s_2 + 2\sin x_1 .$$
#
# Its inverse is $s_2 = x_2 - 2\sin x_1$, $s_1 = x_1 - 0.8\,s_2$, and its Jacobian determinant is one, so $p(x_1, x_2) = p_s(x_1 - 0.8s_2)\,p_s(s_2)$.
#
# 1. Implement `darmois`: $z_1 = F(x_1)$ and $z_2 = F(x_2 \mid x_1)$, by numerical integration over $s_2$ on the grid given. (Given $x_1$, $x_2$ is an increasing function of $s_2$.)
# 2. Implement `darmois_from_data`, which uses nothing but the observed sample: ranks of $x_1$, and ranks of $x_2$ among the `k` samples with the nearest $x_1$ values.
# 3. Test independence of $(z_1, z_2)$ with the given chi-square test on a $10 \times 10$ table of ranks, and compute the Spearman correlation of each output with each source.

# %%
laplace = stats.laplace(scale=1 / np.sqrt(2))

def mix(s):
    x1 = s[:, 0] + 0.8 * s[:, 1]
    return np.column_stack([x1, s[:, 1] + 2.0 * np.sin(x1)])

def unmix(x):
    s2 = x[:, 1] - 2.0 * np.sin(x[:, 0])
    return np.column_stack([x[:, 0] - 0.8 * s2, s2])

def independence_test(a, b, bins=10):
    """p-value of the chi-square test and mutual information (nats, plug-in) on a table of equal-count bins."""
    i = (stats.rankdata(a) - 1) * bins // len(a)
    j = (stats.rankdata(b) - 1) * bins // len(b)
    table = np.histogram2d(i, j, bins=(bins, bins))[0]
    p = table / table.sum()
    mi = float(np.sum(p[p > 0] * np.log((p / (p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)))[p > 0])))
    return float(stats.chi2_contingency(table)[1]), mi

T_GRID = np.linspace(-12, 12, 2401)        # grid for s2

def darmois(x):
    """(F(x1), F(x2 | x1)) from the known density, by quadrature."""
    # >>> SOLUTION
    dt = T_GRID[1] - T_GRID[0]
    s2 = x[:, 1] - 2.0 * np.sin(x[:, 0])
    z = np.empty_like(x)
    p2 = laplace.pdf(T_GRID)
    for a in range(0, len(x), 500):
        b = slice(a, a + 500)
        z[b, 0] = laplace.cdf(x[b, :1] - 0.8 * T_GRID) @ p2 * dt
        joint = laplace.pdf(x[b, :1] - 0.8 * T_GRID) * p2                 # density of (x1, s2 = t)
        cum = np.cumsum(joint, axis=1)
        cum = (cum - 0.5 * joint) / cum[:, -1:]                           # midpoint rule
        z[b, 1] = [np.interp(v, T_GRID, c) for v, c in zip(s2[b], cum)]
    return z
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def darmois_from_data(x, k=200):
    """The same construction from the sample alone: ranks, and ranks within consecutive groups of k neighbours in x1."""
    # >>> SOLUTION
    n = len(x)
    order = np.argsort(x[:, 0])
    z = np.empty_like(x)
    z[order, 0] = (np.arange(n) + 0.5) / n
    for a in range(0, n, k):
        idx = order[a:a + k]
        z[idx, 1] = (stats.rankdata(x[idx, 1]) - 0.5) / len(idx)
    return z
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def spearman(z, s):
    return np.array([[stats.spearmanr(z[:, i], s[:, j])[0] for j in range(2)] for i in range(2)])

N_ICA = 20_000
s = laplace.rvs((N_ICA, 2), random_state=rng)
x = mix(s)
z, z_data = darmois(x), darmois_from_data(x)
ks = [float(stats.kstest(z[:, i], "uniform").pvalue) for i in range(2)]
results["a2"] = dict(ks=ks, jac_check=float(np.abs(unmix(x) - s).max()))
print("uniformity of z1, z2 (Kolmogorov-Smirnov p-values):", np.round(ks, 3))
for name, v in (("observed x", x), ("true sources", s), ("Darmois, known density", z), ("Darmois, from the sample", z_data)):
    p, mi = independence_test(v[:, 0], v[:, 1])
    c = spearman(v, s)
    results["a2"][name] = dict(p=p, mi=mi, spearman=c.tolist())
    print(f"{name:25s} independence p = {p:8.2g}, MI = {mi:.4f} nats;  Spearman with (s1, s2): first {np.round(c[0], 3)}, second {np.round(c[1], 3)}")

# one sample can be unlucky: repeat the test on ten new samples
p_rep = []
for i in range(10):
    s_i = laplace.rvs((N_ICA, 2), random_state=1000 + i)
    p_rep.append(independence_test(*darmois(mix(s_i)).T)[0])
results["a2"]["p_rep"] = p_rep
print("Darmois outputs, ten new samples, p-values:", np.round(np.sort(p_rep), 3))

# %% [markdown]
# **A continuum of solutions, and what removes them.** Map $z$ to normal scores, $g = \Phi^{-1}(z)$, rotate by an angle $\alpha$: the components stay independent. Test the angles 0, 15, ..., 75 degrees; with six tests, reject at $0.01/6$ (Bonferroni, Week 1.4).
#
# Then a second **environment**: the same mixing, but $s_2$ has three times the scale (an observed auxiliary variable says which environment a sample comes from). Apply to the new samples the unmixing maps that were built for the first environment: the true one and Darmois'. Which outputs are still independent within the second environment?
#
# Last, the contrast with the linear case: FastICA on the linear mixture $x = As$, and on the non-linear one.

# %%
g = stats.norm.ppf(np.clip(z, 1e-9, 1 - 1e-9))
p_rot = []
for alpha in np.deg2rad(np.arange(0, 90, 15)):
    # >>> SOLUTION
    Q = np.array([[np.cos(alpha), -np.sin(alpha)], [np.sin(alpha), np.cos(alpha)]])
    p_rot.append(independence_test(*(g @ Q.T).T)[0])
    # === STUB
    #| ...   # TODO: rotate g by alpha and append the p-value of the independence test to p_rot
    # <<< END
s_env = laplace.rvs((N_ICA, 2), random_state=rng) * np.array([1.0, 3.0])
x_env = mix(s_env)
env = {"true unmixing": independence_test(*unmix(x_env).T), "Darmois map of environment 1": independence_test(*darmois(x_env).T)}
results["a2"].update(p_rot=p_rot, n_rot_pass=int(np.sum(np.array(p_rot) > 0.01 / 6)), env={k: dict(p=v[0], mi=v[1]) for k, v in env.items()})
print("rotated normal scores, p-values:", np.round(p_rot, 3))
for k_, v in env.items():
    print(f"environment 2, {k_:30s} p = {v[0]:8.2g}, MI = {v[1]:.4f}")

A_LIN = np.array([[1.0, 0.8], [0.5, 1.0]])
results["a2"]["fastica"] = {}
for name, data_ in (("linear mixture", s @ A_LIN.T), ("non-linear mixture", x)):
    est = FastICA(2, whiten="unit-variance", random_state=0, max_iter=1000, tol=1e-6).fit_transform(data_)
    c = np.abs(spearman(est, s))
    match = c if c[0, 0] + c[1, 1] >= c[0, 1] + c[1, 0] else c[::-1]
    p, mi = independence_test(est[:, 0], est[:, 1])
    results["a2"]["fastica"][name] = dict(match=[float(match[0, 0]), float(match[1, 1])], p=p, mi=mi)
    print(f"FastICA, {name:19s} |Spearman| with the matched sources {match[0, 0]:.3f}, {match[1, 1]:.3f};  independence p = {p:.2g}")

# %% [markdown]
# **Stop and explain.** The Darmois outputs pass every test of independence. In what sense are they wrong, and could any amount of data from environment 1 show it? Why does the second environment help?

# %% [markdown] solution
# **Answer.** They are independent and uniform, and they determine $x$ exactly, as the sources do. They are wrong only with respect to the process that generated the data: the first output is a function of $x_1 = s_1 + 0.8s_2$, a mixture of both sources (rank correlations 0.75 and 0.60), and the second depends on both as well ($-0.63$ and $0.76$). One of the eleven p-values of the quadrature version is 0.009 and the rest are above 0.07; about one small value in a hundred tests is what independence produces. The sample version has $p = 1$ by construction: ranks within groups are spread evenly, so this test can no longer see anything in them. More data from environment 1 cannot show it, because the distribution of $x$ is explained equally well by both pairs: the model "independent sources, some invertible mixing" contains both. The same holds for each rotation of the normal scores.
#
# The second environment changes the distribution of a source and keeps the mixing. The true unmixing gives independent components in both environments with one and the same map. The Darmois map was tailored to the joint density of environment 1 and fails in environment 2 (mutual information 0.26 nats). This eliminates *this* candidate. That enough environments eliminate all candidates, up to trivial ambiguities, is what the identifiability theorems with auxiliary variables prove, under conditions on how strongly the sources vary.
#
# FastICA recovers the sources of the linear mixture (rank correlations 1.00) because the class of linear maps does not contain the Darmois map, and for non-Gaussian sources nothing else in the class gives independent outputs. On the non-linear mixture its best linear answer is neither independent nor close to the sources (0.77 and 0.80).

# %% [markdown]
# ## A3. A treatment effect on retrieved fluorescence
#
# **Illustrative graph (assumed).** Per canopy patch: soil dryness class $Z \in \{0, 1, 2\}$; water stress $W \in \{0, 1\}$; canopy structure $S$; relative fluorescence yield $\varphi$; reflectance $r$; relative error $\delta$ of the band depth used in the retrieval.
#
# $Z \to W$, $Z \to S$, $Z \to \varphi$; $\ W \to S \to r \to \hat F$ (artefact); $\ W \to \varphi \to F \to \hat F$ (physiology); $\ \delta \to \hat F$.
#
# With $\hat d = d(1 + \delta)$ the retrieval is exactly $\hat F = F + k(\delta)\,r$, $k(\delta) = -\dfrac{E_\text{in}}{\pi}\,\dfrac{\delta}{1 - d(1 + \delta)}$.
#
# The simulator below is given; its options break the assumptions one at a time. Implement the four estimators, each returning estimate and standard error:
#
# - `naive`: difference of the means of $\hat F$;
# - `standardise`: back-door adjustment for $Z$, $\sum_zP(z)\big[\bar y_{1z} - \bar y_{0z}\big]$ with observed class shares;
# - `ols_adjusted`: coefficient of $W$ in least squares of $\hat F$ on $W$, class indicators of $Z$ and the measured apparent reflectance $\hat r = \pi L_\text{out}/E_\text{out}$, with heteroscedasticity-consistent (HC1) standard errors; return also the coefficient of $\hat r$;
# - correction at the source: re-retrieve with the band depth from a non-fluorescent reference (standard uncertainty 0.05 %, one error per campaign), then standardise over $Z$.

# %%
SCENE, CAM = Scene(), Camera()
E_IN, E_OUT, D_TRUE = SCENE.E_in, SCENE.E_out, SCENE.depth
PW = np.array([0.2, 0.5, 0.8])              # P(W = 1 | Z)
DF_PHYS, DR = -0.15, -0.03                  # assumed effects of stress on F through the yield, and on r through structure
K1 = float(-(E_IN / np.pi) * 0.01 / (1 - D_TRUE * 1.01))

def simulate_patches(n, rng, do_w=None, u_shared=False, s_to_f=0.0, delta_w=0.0, delta0=0.01):
    """One campaign of n patches. do_w sets the stress; the other options break assumptions."""
    Z = rng.integers(0, 3, n)
    W = (rng.random(n) < PW[Z]).astype(float) if do_w is None else np.full(n, float(do_w))
    e_S, e_phi = rng.standard_normal(n), rng.standard_normal(n)
    if u_shared:                                           # hidden common cause of structure and yield
        U = rng.standard_normal(n)
        e_S, e_phi = 0.8 * U + 0.6 * e_S, 0.8 * U + 0.6 * e_phi
    S = -W - 0.5 * Z + 0.5 * e_S
    r = 0.40 + 0.03 * S + 0.005 * rng.standard_normal(n)
    F = 1.5 * (1 - 0.10 * W - 0.12 * Z + 0.06 * e_phi) + s_to_f * S
    delta = delta0 + delta_w * W + 0.001 * rng.standard_normal(n)
    c = r * E_OUT / np.pi
    L_out = (c + F) * (1 + 0.0005 * rng.standard_normal(n))      # patch means: camera noise averages down to 0.05 %
    L_in = (D_TRUE * c + F) * (1 + 0.0005 * rng.standard_normal(n))
    d_hat = D_TRUE * (1 + delta)
    return dict(Z=Z, W=W, r=r, F=F, L_in=L_in, L_out=L_out, d_hat=d_hat, Fhat=(L_in - d_hat * L_out) / (1 - d_hat),
                r_app=np.pi * L_out / E_OUT, delta=delta)

def naive(y, W):
    # >>> SOLUTION
    a, b = y[W == 1], y[W == 0]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def standardise(y, W, Z):
    # >>> SOLUTION
    n, est, var, diffs, shares = len(y), 0.0, 0.0, [], []
    for v in np.unique(Z):
        a, b = y[(Z == v) & (W == 1)], y[(Z == v) & (W == 0)]
        p = np.mean(Z == v)
        diffs.append(a.mean() - b.mean()); shares.append(p)
        var += p**2 * (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    diffs, shares = np.array(diffs), np.array(shares)
    est = float(shares @ diffs)
    var += shares @ (diffs - est) ** 2 / n                # the class shares are estimated too
    return est, np.sqrt(var)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ols_adjusted(y, W, Z, r_app):
    """(estimate, standard error) of the coefficient of W, and the same for the coefficient of r_app."""
    # >>> SOLUTION
    X = np.column_stack([np.ones_like(y), W, Z == 1, Z == 2, r_app - 0.38]).astype(float)
    P = np.linalg.inv(X.T @ X)
    b = P @ (X.T @ y)
    e = y - X @ b
    V = P @ ((X * e[:, None] ** 2).T @ X) @ P * len(y) / (len(y) - X.shape[1])
    return b[1], np.sqrt(V[1, 1]), b[4], np.sqrt(V[4, 4])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def truth(**options):
    """Effects under intervention, from two very large campaigns with the same seed."""
    a, b = (simulate_patches(1_000_000, np.random.default_rng(7), do_w=w, **options) for w in (1, 0))
    return float((a["Fhat"] - b["Fhat"]).mean()), float((a["F"] - b["F"]).mean())

one = simulate_patches(300, rng)
tr_hat, tr_F = truth()
e1, e2, e3 = naive(one["Fhat"], one["W"]), standardise(one["Fhat"], one["W"], one["Z"]), ols_adjusted(one["Fhat"], one["W"], one["Z"], one["r_app"])
X_ = sm.add_constant(np.column_stack([one["W"], one["Z"] == 1, one["Z"] == 2, one["r_app"] - 0.38]).astype(float))
chk = sm.OLS(one["Fhat"], X_).fit(cov_type="HC1")
results["a3"] = dict(k=K1, artefact=K1 * DR, total=DF_PHYS + K1 * DR, truth_Fhat=tr_hat, truth_F=tr_F,
                     one=dict(naive=list(map(float, e1)), z=list(map(float, e2)), zr=list(map(float, e3))),
                     statsmodels_gap=float(max(abs(chk.params[1] - e3[0]), abs(chk.bse[1] - e3[1]))))
print(f"k(1 %) = {K1:.4f}; artefact path k x ({DR}) = {K1 * DR:+.4f}; total effect on Fhat {DF_PHYS + K1 * DR:+.4f}; by simulation {tr_hat:+.4f}; on F {tr_F:+.4f}")
print(f"one campaign of 300 patches: naive {e1[0]:+.3f} +- {e1[1]:.3f}, adjusted for Z {e2[0]:+.3f} +- {e2[1]:.3f}, for Z and r {e3[0]:+.3f} +- {e3[1]:.3f}"
      f"  (statsmodels agrees to {results['a3']['statsmodels_gap']:.1e})")

# %% [markdown]
# **Coverage.** Repeat the campaign 2000 times. For each estimator compute the mean estimate, the mean standard error, and the coverage of the 95 % interval for two targets: the total effect on $\hat F$, and the effect on true $F$. Then break the assumptions:
#
# - `U`: a hidden common cause of structure and yield (nitrogen supply, say);
# - `S to F`: structure also changes the emitted fluorescence (0.06 per unit of $S$);
# - `delta(W)`: stressed patches were flown at another time, and their depth error is larger by 0.1 %.

# %%
REPS, N_PATCH = 2000, 300

def campaign_estimates(rng, **options):
    c = simulate_patches(N_PATCH, rng, **options)
    ref = D_TRUE * (1 + 0.0005 * rng.standard_normal())                                    # depth from the reference, one error per campaign
    resid = D_TRUE * (c["delta"] - c["delta"].mean())                                      # the patch-to-patch part is not seen by the reference
    F_ref = (c["L_in"] - (ref + resid) * c["L_out"]) / (1 - ref - resid)
    o = ols_adjusted(c["Fhat"], c["W"], c["Z"], c["r_app"])
    return [naive(c["Fhat"], c["W"]), standardise(c["Fhat"], c["W"], c["Z"]), o[:2], standardise(F_ref, c["W"], c["Z"]), o[2:]]

CASES = {"graph holds": {}, "U": dict(u_shared=True), "S to F": dict(s_to_f=0.06), "delta(W)": dict(delta_w=0.001)}
LABELS = ["naive", "adjust Z", "adjust Z, r", "reference, Z"]
results["a3"]["cases"] = {}
for name, opt in CASES.items():
    t_hat, t_F = truth(**opt)
    sims = np.array([campaign_estimates(rng, **opt) for _ in range(REPS)])                 # (reps, 5, 2)
    row = dict(total_Fhat=t_hat, effect_F=t_F, slope_r=float(sims[:, 4, 0].mean()))
    print(f"\n{name}: true total effect on Fhat {t_hat:+.4f}, on F {t_F:+.4f};  mean slope on r {row['slope_r']:+.2f}")
    for j, lab in enumerate(LABELS):
        est, se = sims[:, j, 0], sims[:, j, 1]
        cov = {}
        for tn, t in (("Fhat", t_hat), ("F", t_F)):
            # >>> SOLUTION
            k_in = int(np.sum(np.abs(est - t) <= 1.96 * se))
            # === STUB
            #| k_in = ...   # TODO: number of campaigns whose 95 % interval contains t
            # <<< END
            cov[tn] = [k_in / REPS, *clopper_pearson(k_in, REPS)]
        row[lab] = dict(mean=float(est.mean()), sd=float(est.std()), se=float(se.mean()), cover_Fhat=cov["Fhat"], cover_F=cov["F"])
        print(f"  {lab:13s} mean {est.mean():+.4f}  sd {est.std():.4f}  se {se.mean():.4f}   coverage of effect on Fhat {cov['Fhat'][0]:.3f} [{cov['Fhat'][1]:.3f}, {cov['Fhat'][2]:.3f}],"
              f" of effect on F {cov['F'][0]:.3f} [{cov['F'][1]:.3f}, {cov['F'][2]:.3f}]")
    results["a3"]["cases"][name] = row
slope = results["a3"]["cases"]["graph holds"]["slope_r"]
delta_from_slope = float(slope * (1 - D_TRUE) / (D_TRUE * slope - E_IN / np.pi))           # solve k(delta) = slope
slope_bad = results["a3"]["cases"]["S to F"]["slope_r"]
results["a3"]["delta_from_slope"] = delta_from_slope
results["a3"]["delta_from_slope_bad"] = float(slope_bad * (1 - D_TRUE) / (D_TRUE * slope_bad - E_IN / np.pi))
print(f"\nband-depth error read off the slope on r: {100 * delta_from_slope:.2f} % (true 1 %); with structure acting on F: {100 * results['a3']['delta_from_slope_bad']:.2f} %")

fig, ax = plt.subplots(1, 4, figsize=(13, 2.6), sharex=True, sharey=True)
for a, (name, row) in zip(ax, results["a3"]["cases"].items()):
    for j, lab in enumerate(LABELS):
        a.errorbar(row[lab]["mean"], 3 - j, xerr=1.96 * row[lab]["sd"], fmt="o", color="C0", capsize=3)
    a.axvline(row["total_Fhat"], color="0.3", ls="--", label="effect on retrieved F"); a.axvline(row["effect_F"], color="C1", label="effect on true F")
    a.set_title(name); a.set_yticks(range(4), LABELS[::-1]); a.set_xlabel("effect of stress")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Which estimator answers "what does stress do to my retrieved map", and which "what does stress do to the emission of the canopy"? For each of the three broken cases, name the arrow or path responsible. Which of the failures would the data of one campaign reveal?

# %% [markdown] solution
# **Answer.** Adjustment for $Z$ alone estimates the total effect of stress on $\hat F$: $-0.073$, the sum of $-0.150$ from the physiology and $+0.077$ from the artefact. Half of the real effect is hidden. Adding $\hat r$ blocks the path through structure and leaves the physiological path; the reference removes the artefact at its source. The naive contrast ($-0.186$) has neither meaning: it includes what dry soil does without the stress.
#
# - `U`: the path $W \to S \leftarrow U \to \varphi$ is closed until $S$, or its child $r$, is conditioned on. Adjusting for $r$ opens it, and the estimate moves from $-0.149$ to $-0.045$; the slope on $r$ even changes sign. Adjustment for $Z$ and the reference method do not condition on $r$ and are unaffected.
# - `S to F`: part of the emission now runs through structure. Adjusting for $r$ removes it along with the artefact; the coverage of the effect on $F$ collapses, although the estimate ($-0.155$) remains close to the effect through the yield ($-0.15$). The slope on $r$ no longer measures the band-depth error: it suggests 0.28 % instead of 1 %.
# - `delta(W)`: a new path $W \to \delta \to \hat F$ that does not pass through $r$. It shifts all four estimates by $-0.09$ to $-0.10$: 0.1 % times a gain of 92 at the stressed patches' reflectance. The reference in this lab is one per campaign; only a reference in each flight would catch it.
#
# None of the failures shows in the residuals or the standard errors of one campaign. They show against outside information only: an independent value of $\delta$ to compare with the slope on $r$, a reference in every flight, a measurement of structure or nitrogen, a randomised treatment. The reference method survives the first two because it attacks the measurement error and leaves the biology to the design. Its own error of 0.05 % changes the contrast by 0.004, negligible against a standard error of 0.020, and would matter with many more patches.

# %% [markdown]
# ## B1. The regression of Week 2.10 and its nearest counterfactuals
#
# The generator of Week 2.10 is copied below (same seed). A linear regression and a small neural network (`MLPRegressor`) predict $F$ from five variables: the nominal retrieval $F_0$ (reference depth for every cell), $L_\text{out}$, the estimated sunlit fraction $\hat s$, $\theta^2$ and the number of frames.
#
# For 200 held-out cells with $\hat s \le 0.6$ the question is: *what would have to be different for the predicted $F$ to be higher by 0.2?*
#
# Nearest counterfactual (Wachter, Mittelstadt and Russell): minimise $\sum_j|x_j' - x_j|/\mathrm{MAD}_j$ subject to $f(\mathbf x') = f(\mathbf x) + 0.2$ (MAD: median absolute deviation of the variable over the training rows).
#
# 1. Linear model: implement the closed form of the notes, section 7.
# 2. Neural network: solve the penalised problem numerically. The code is given; write the objective. ($\Delta = p - m$ with $p, m \ge 0$ makes the $\ell_1$ distance smooth.)

# %%
N_SIDE, STRIP = 64, 16
Q_DIFF, DELTA, THETA_MAX = 0.15, 0.035, 1.0
D_REF = SCENE.depth
D_DIR = D_REF - Q_DIFF * DELTA
D_DIF = D_DIR + DELTA
T_IN, T_OUT = 3.0e-3, 1.2e-3

def smooth_field(rng, ell):
    pad = int(4 * ell)
    f = gaussian_filter(rng.standard_normal((N_SIDE + 2 * pad,) * 2), ell)[pad:-pad, pad:-pad]
    return (f - f.mean()) / f.std()

def depth_ratio(theta_deg):
    wl = spectra.grid()
    E = spectra.irradiance(wl, 30.0)
    nodes = np.linspace(0.0, THETA_MAX, 9)
    d = np.array([spectra.band_depth(wl, E, spectra.shifted_centre(spectra.IN_CENTRE, t), spectra.shifted_centre(spectra.OUT_CENTRE, t))
                  for t in nodes])
    return np.interp(np.abs(theta_deg), nodes, d / d[0])

def light_of(s):
    """Irradiance relative to a sunlit horizontal surface."""
    return s * (1 - Q_DIFF) + Q_DIFF

def depth_of(s, ratio):
    """Effective band depth of a cell with sunlit fraction s; ratio is the angle factor."""
    return ratio * (s * (1 - Q_DIFF) * D_DIR + Q_DIFF * D_DIF) / light_of(s)

def radiances(r, s, yield_, ratio):
    """Causal mechanism of the generator: true (L_in, L_out, F)."""
    F = SCENE.F * yield_ * light_of(s)
    c = r * SCENE.E_out / np.pi * light_of(s)
    return c * depth_of(s, ratio) + F, c + F, F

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
    ratio = depth_ratio(theta)
    L_in, L_out, F = radiances(r, s, yield_, ratio)
    n_frames = 1 + g.binomial(3, 0.5, size=F.shape)

    def measure(L, t_exp):
        dn = CAM.expose(np.repeat(L.ravel()[:, None], 4, axis=1), t_exp, g)
        used = np.arange(4)[None, :] < n_frames.ravel()[:, None]
        return ((dn * used).sum(axis=1) / n_frames.ravel() - CAM.dark) / (CAM.response * t_exp)

    table = pd.DataFrame(dict(L_in=measure(L_in, T_IN), L_out=measure(L_out, T_OUT),
                              sunlit=np.clip(s + 0.05 * g.standard_normal(s.shape), 0, 1).ravel(), theta=theta.ravel(),
                              n_frames=n_frames.ravel().astype(float), F=F.ravel()))
    hidden = dict(s=s.ravel(), r=r.ravel(), yield_=yield_.ravel(), ratio=ratio.ravel(), L_in=L_in.ravel(), L_out=L_out.ravel())
    return table, hidden

def features(L_in, L_out, sunlit, theta, n_frames):
    F0 = fld(L_in, L_out, D_REF * SCENE.E_out, SCENE.E_out)
    return np.column_stack([F0, L_out, sunlit, np.asarray(theta) ** 2, n_frames])

FEATS = ["F0", "L_out", "sunlit", "theta^2", "frames"]
tab, hid = make_field()
X_all = features(tab["L_in"], tab["L_out"], tab["sunlit"], tab["theta"], tab["n_frames"])
y_all = tab["F"].to_numpy()
perm = np.random.default_rng(481).permutation(len(y_all))
train, test = perm[:3000], perm[3000:]
lin = LinearRegression().fit(X_all[train], y_all[train])
mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=0.1, max_iter=1000, random_state=0)).fit(X_all[train], y_all[train])
rmse = {n: float(np.sqrt(np.mean((m.predict(X_all[test]) - y_all[test]) ** 2))) for n, m in (("linear", lin), ("mlp", mlp))}
MAD = np.median(np.abs(X_all[train] - np.median(X_all[train], axis=0)), axis=0)
cells = test[X_all[test, 2] <= 0.6][:200]
GAP = 0.2
results["b1"] = dict(rmse=rmse, sd_F=float(y_all.std()), coef=lin.coef_.tolist(), mad=MAD.tolist(), n_cells=int(len(cells)))
print(f"RMSE on held-out cells: linear {rmse['linear']:.3f}, network {rmse['mlp']:.3f} (sd of F {y_all.std():.3f})")
print("linear coefficients:", dict(zip(FEATS, np.round(lin.coef_, 4))))
print("MAD                :", dict(zip(FEATS, np.round(MAD, 4))))

def nearest_linear(w, mad, gap):
    """Change of the features that raises a linear model by gap at the smallest MAD-weighted l1 distance."""
    # >>> SOLUTION
    j = np.argmax(np.abs(w) * mad)
    delta = np.zeros_like(w)
    delta[j] = gap / w[j]
    return delta
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

d_lin = nearest_linear(lin.coef_, MAD, GAP)
print("nearest counterfactual of the linear model, same change for every cell:", dict(zip(FEATS, np.round(d_lin, 3))))

LAM = 2000.0
def nearest_mlp(x0):
    """Wachter's objective with a fixed large penalty, from three starting points."""
    target = mlp.predict(x0[None])[0] + GAP
    def objective(q):
        # >>> SOLUTION
        change = (q[:5] - q[5:]) * MAD
        return LAM * (mlp.predict((x0 + change)[None])[0] - target) ** 2 + q.sum()
        # === STUB
        #| return ...   # TODO: LAM * (prediction - target)^2 + distance; q = (p, m) in MAD units
        # <<< END
    best = None
    for start in (0, 1, 2):
        q0 = np.zeros(10); q0[start] = 0.5
        fit = minimize(objective, q0, method="L-BFGS-B", bounds=[(0, None)] * 10)
        if best is None or fit.fun < best.fun:
            best = fit
    return (best.x[:5] - best.x[5:])

N_MLP = 60
D_mlp = np.array([nearest_mlp(X_all[c]) for c in cells[:N_MLP]])
share = np.abs(D_mlp) / np.abs(D_mlp).sum(axis=1, keepdims=True)
reached = mlp.predict(X_all[cells[:N_MLP]] + D_mlp * MAD) - mlp.predict(X_all[cells[:N_MLP]])
results["b1"].update(delta_linear=d_lin.tolist(), mlp_share=share.mean(axis=0).tolist(), mlp_reached=float(np.median(reached)),
                     mlp_F0_change=float(np.median(D_mlp[:, 0] * MAD[0])), mlp_sunlit_change=float(np.median(D_mlp[:, 2] * MAD[2])),
                     mlp_L_out_change=float(np.median(D_mlp[:, 1] * MAD[1])))
print(f"network, {N_MLP} cells: median rise reached {np.median(reached):.3f}; mean share of the distance per feature:", dict(zip(FEATS, np.round(share.mean(axis=0), 2))))
print(f"  median change of F0 {results['b1']['mlp_F0_change']:+.3f}, of L_out {results['b1']['mlp_L_out_change']:+.1f}, of sunlit {results['b1']['mlp_sunlit_change']:+.3f}")

# %% [markdown]
# ## B2. Recourse: an action on the sunlit fraction
#
# "Have a higher $F_0$" is not something anyone can do. Suppose the one thing that can be acted on is the sunlit fraction (by choosing the time of overflight, say; an illustrative action that changes nothing else). By how much must $s$ rise?
#
# - **Without the graph**: raise $\hat s$ and keep the other columns of the table as they are.
# - **With the graph**: $s \to L_\text{in}, L_\text{out}, F$, and these determine $F_0$. Abduct reflectance and yield of the cell from its own measurements, set $s' = \hat s + \Delta$, recompute the radiances, then the features.
#
# 1. Implement `scm_features`: abduction (solve the two radiances for $r$ and the yield, taking $\hat s$ and the angle factor as known; camera noise is absorbed in them), action, prediction.
# 2. For each cell find the smallest $|\Delta|$ on the grid $-\hat s \le \Delta \le 1 - \hat s$ for which the predicted rise is at least 0.2, with both versions.
# 3. Carry the recommended $\Delta$ out in the simulator (true $r$, yield, $s$; the same measurement errors) and see what the model then predicts.

# %%
def scm_features(row, delta, ratio):
    """Features of the cells in `row` after s -> s + delta, by abduction, action and prediction (vectorised over delta or cells)."""
    L_in, L_out, s_hat = (np.asarray(row[c], float) for c in ("L_in", "L_out", "sunlit"))
    # >>> SOLUTION
    d0 = depth_of(s_hat, ratio)
    F_now = (L_in - d0 * L_out) / (1 - d0)                                         # abduction
    r_now = (L_out - F_now) * np.pi / (SCENE.E_out * light_of(s_hat))
    y_now = F_now / (SCENE.F * light_of(s_hat))
    L_in2, L_out2, _ = radiances(r_now, s_hat + delta, y_now, ratio)               # action and prediction
    # === STUB
    #| L_in2, L_out2 = ...   # TODO: radiances after the action
    # <<< END
    return features(L_in2, L_out2, s_hat + delta, row["theta"], row["n_frames"])

def execute(c, delta):
    """What the instrument would record if the action were carried out: true r, yield and s, same errors as in the observation."""
    row = tab.iloc[c]
    s2 = np.clip(hid["s"][c] + delta, 0, 1)
    a, b, F2 = radiances(hid["r"][c], s2, hid["yield_"][c], hid["ratio"][c])
    L_in2, L_out2 = a + row["L_in"] - hid["L_in"][c], b + row["L_out"] - hid["L_out"][c]
    return features(np.array([L_in2]), np.array([L_out2]), np.array([row["sunlit"] + delta]), row["theta"], np.array([row["n_frames"]])), F2

def smallest_action(model, c, graph):
    """Smallest |delta| with a predicted rise of at least GAP; nan if none."""
    row = tab.iloc[c]
    grid = np.arange(-row["sunlit"], 1 - row["sunlit"] + 1e-9, 0.005)
    if graph:
        rows = dict(L_in=np.full(len(grid), row["L_in"]), L_out=np.full(len(grid), row["L_out"]), sunlit=np.full(len(grid), row["sunlit"]),
                    theta=np.full(len(grid), row["theta"]), n_frames=np.full(len(grid), row["n_frames"]))
        Xg = scm_features(rows, grid, hid["ratio"][c])
    else:
        Xg = np.tile(X_all[c], (len(grid), 1))
        Xg[:, 2] += grid
    ok = np.flatnonzero(model.predict(Xg) - model.predict(X_all[c][None])[0] >= GAP)
    return float(grid[ok[np.argmin(np.abs(grid[ok]))]]) if len(ok) else np.nan

results["b2"] = {}
for mname, model in (("linear", lin), ("mlp", mlp)):
    for graph in (False, True):
        deltas = np.array([smallest_action(model, c, graph) for c in cells])
        has = np.isfinite(deltas)
        rise, rise_F = [], []
        for c, dl in zip(cells[has], deltas[has]):
            Xn, F2 = execute(c, dl)
            rise.append(model.predict(Xn)[0] - model.predict(X_all[c][None])[0]); rise_F.append(F2 - y_all[c])
        rise, rise_F = np.array(rise), np.array(rise_F)
        key = f"{mname}, {'with' if graph else 'without'} graph"
        k_ok = int(np.sum(rise >= 0.9 * GAP))
        q = (lambda a: float(np.median(a)) if len(a) else None)
        show = (lambda a: "  none" if a is None else f"{a:+.3f}")
        results["b2"][key] = dict(found=int(has.sum()), delta=q(deltas[has]), negative=int(np.sum(deltas[has] < 0)), success=k_ok,
                                  rise=q(rise), rise_F=q(rise_F), rise_sd=float(np.std(rise)) if len(rise) else 0.0)
        r_ = results["b2"][key]
        print(f"{key:22s} action found for {r_['found']:3d} of {len(cells)} cells, median delta {show(r_['delta'])} ({r_['negative']} negative);"
              f" executed: median rise of the prediction {show(r_['rise'])}, at least 90 % of the target in {k_ok}; median rise of true F {show(r_['rise_F'])}")

# %% [markdown]
# **The nearest counterfactual as an action.** The nearest counterfactual of the linear model asks for a brighter continuum, $L_\text{out}$ up by a fixed amount with everything else as it is. One thing that raises $L_\text{out}$ is a higher reflectance. Carry that out in the simulator: raise the true $r$ of each cell until the continuum radiance has risen by that amount, keep $s$ and the yield. What happens to the linear model's prediction, and to the true $F$?

# %%
# >>> SOLUTION
dr = d_lin[1] * np.pi / (SCENE.E_out * light_of(hid["s"][cells]))
a2, b2, F_r = radiances(hid["r"][cells] + dr, hid["s"][cells], hid["yield_"][cells], hid["ratio"][cells])
# === STUB
#| dr = ...               # TODO: rise of the reflectance that gives d_lin[1] in L_out
#| a2, b2, F_r = ...      # TODO: true radiances and fluorescence after the action
# <<< END
row_c = tab.iloc[cells]
X_r = features(a2 + (row_c["L_in"].to_numpy() - hid["L_in"][cells]), b2 + (row_c["L_out"].to_numpy() - hid["L_out"][cells]),
               row_c["sunlit"], row_c["theta"], row_c["n_frames"])
results["b2"]["reflectance"] = dict(dr=float(np.median(dr)), rise=float(np.median(lin.predict(X_r) - lin.predict(X_all[cells]))),
                                    rise_F=float(np.max(np.abs(F_r - y_all[cells]))), dF0=float(np.median(X_r[:, 0] - X_all[cells][:, 0])))
q_ = results["b2"]["reflectance"]
print(f"raise r by {q_['dr']:.3f} (median): prediction {q_['rise']:+.3f}, of which through F0 {lin.coef_[0] * q_['dF0']:+.3f}; largest change of the true F {q_['rise_F']:.1e}")

# %% [markdown]
# ## B3. Attribution is not causation
#
# For the same cells compare, per unit of sunlit fraction:
#
# 1. what the model attributes: the slope of the model in $\hat s$ with the other columns fixed (for the linear model this is the coefficient, and $\phi_s = \beta_s(\hat s - \bar s)$ is the marginal Shapley value of Week 4.1);
# 2. the causal effect on the *prediction*: the slope along the SCM;
# 3. the causal effect on $F$: $1.5 \times \text{yield} \times 0.85$.

# %%
h = 0.02
results["b3"] = dict(causal_F=float(np.mean(SCENE.F * hid["yield_"][cells] * (1 - Q_DIFF))))
rows = {k: tab.iloc[cells][k].to_numpy() for k in ("L_in", "L_out", "sunlit", "theta", "n_frames")}
for mname, model in (("linear", lin), ("mlp", mlp)):
    # >>> SOLUTION
    up, dn = X_all[cells].copy(), X_all[cells].copy()
    up[:, 2] += h; dn[:, 2] -= h
    slope_fixed = (model.predict(up) - model.predict(dn)) / (2 * h)
    slope_scm = (model.predict(scm_features(rows, h, hid["ratio"][cells])) - model.predict(scm_features(rows, -h, hid["ratio"][cells]))) / (2 * h)
    # === STUB
    #| slope_fixed = ...   # TODO: central difference in the sunlit column alone, one value per cell
    #| slope_scm = ...     # TODO: central difference along scm_features
    # <<< END
    results["b3"][mname] = dict(fixed=float(slope_fixed.mean()), scm=float(slope_scm.mean()))
    print(f"{mname:7s} slope in the sunlit fraction: other columns fixed {slope_fixed.mean():+.3f}, along the graph {slope_scm.mean():+.3f}")
print(f"causal effect on the true F per unit of sunlit fraction: {results['b3']['causal_F']:+.3f}")
slopes = {n: float(np.polyfit(X_all[cells, 2], X_all[cells, j], 1)[0]) for j, n in ((0, "F0"), (1, "L_out"))}
along = (scm_features(rows, h, hid["ratio"][cells]) - scm_features(rows, -h, hid["ratio"][cells])).mean(axis=0) / (2 * h)
results["b3"].update(dF0_ds=float(along[0]), dLout_ds=float(along[1]))
print(f"along the graph, per unit of s: dF0 = {along[0]:+.3f}, dL_out = {along[1]:+.1f};  linear model: "
      f"{lin.coef_[0]:.3f} x {along[0]:.3f} + {lin.coef_[1]:.5f} x {along[1]:.1f} + ({lin.coef_[2]:.3f}) = {lin.coef_[:3] @ along[:3]:+.3f}")

# %% [markdown]
# **Stop and explain.** What does the nearest counterfactual tell the user, and what does it not? Why do the two versions of the same action differ so much?

# %% [markdown] solution
# **Answer.** The nearest counterfactual describes the function: the linear model would return 0.2 more if $L_\text{out}$ were 23 units larger and nothing else changed. That is correct, the same for every cell, and useful for a check of the model. It is not advice. Carried out as a change of reflectance it raises the prediction and leaves the fluorescence exactly where it was: the model uses brightness as a sign of light, and in the training field brightness mostly was one.
#
# The sunlit fraction shows the difference for one action. With the other columns frozen, the linear model credits it with 0.21 per unit and the network with $-0.42$: no feasible action exists for the linear model, and for the network one exists for 43 cells only, 24 of these actions point the wrong way, and 26 miss the target when carried out. Along the graph, more sun raises both radiances, and $L_\text{out}$ carries most of the effect into the prediction: 1.24 and 1.37 per unit, close to the true effect on $F$ of 1.31. The slope with the other columns frozen is not wrong. It answers "two cells with the same radiances, one sunnier than the other", and for those the sunnier one must have, for instance, a lower reflectance.
#
# The graph-based action is no certainty either: it reaches 90 % of the target in 155 of 198 cells (linear) and 166 of 194 (network). The abduction takes the measured sunlit fraction as the true one (standard uncertainty 0.05) and pushes camera noise into reflectance and yield. And the whole calculation is as good as the graph: here it is the simulator's own.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
