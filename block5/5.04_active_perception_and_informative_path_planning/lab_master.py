# %% [markdown]
# # Lab 5.4 — A UAV that chooses where to look
#
# **Practice, 6 h.** From scratch: a Gaussian-process map on a grid and its update (A1); the expected misclassified area after a look (A2); greedy selection, its guarantee and what a travel budget does to it (A3); a vehicle, a camera and a tuned lawnmower pattern (A4); a planner (A5); the comparison at equal flight time over many fields (A6); where the result holds and where it does not (A7).
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`. Suggested time: A1 0.5 h, A2 0.75 h, A3 1 h, A4 1 h, A5 1.25 h, A6 0.75 h, A7 0.75 h.
# 3. The last cell writes `results.json`; `make check WEEK=5.4` marks it.
#
# **Everything here is synthetic.** The stress index, its kernel, the noise of the camera against altitude and the speeds of the vehicle are **assumed teaching values**. No flight data are used.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats
from scipy.interpolate import CubicSpline
from scipy.linalg.blas import dtrsm
from scipy.linalg.lapack import dpotrf
from scipy.special import ndtr
from scipy.stats import norm

from uqcourse.labs import save_results

np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# ## A1. The map, its update, and what the variance does not know
#
# The field is a square of 120 m, divided into $12 \times 12$ plots of 10 m. The unknown is a vector $\mathbf f$ of 144 plot means of a standardised stress index with prior $\mathcal N(0, K)$ and a Matérn kernel with $\nu = 3/2$, $k(r) = (1 + \sqrt3r/\ell)\,e^{-\sqrt3r/\ell}$, $\ell = 30$ m. A plot is **stressed** if its index exceeds $h = 0.8$.
#
# A flight leg is summarised by a vector $\boldsymbol\lambda$: for every plot, the sum of $1/\sigma^2$ over the images that contain it, zero if none does. The precision-weighted mean of those readings is one reading of the plot with variance $1/\lambda_i$.
#
# 1. `gp_update(m, P, lam, y)`: posterior mean and covariance, by the conditioning lemma of Week 2.1, using only plots with $\lambda_i > 0$.
# 2. `new_variance(P, lam)`: only the diagonal of the new covariance, without forming the matrix. The planner calls it thousands of times.
# 3. Check that two legs one after the other give the same as both at once, and that the covariance is the same for two different fields.

# %%
N, CELL = 12, 10.0
SIDE, NC = N * CELL, N * N
H, ELL = 0.8, 30.0
_c = (np.arange(N) + 0.5) * CELL
XY = np.array([(a, b) for a in _c for b in _c])
DIST = np.linalg.norm(XY[:, None] - XY[None], axis=-1)

def kernel(ell):
    r = np.sqrt(3) * DIST / ell
    return (1 + r) * np.exp(-r)

def draw_field(K, rng):
    return np.linalg.cholesky(K + 1e-9 * np.eye(len(K))) @ rng.standard_normal(len(K))

def read(f, lam, rng, noise_factor=1.0):
    """One reading per plot with lam > 0, with standard deviation noise_factor / sqrt(lam). Other entries are 0."""
    y = np.zeros(NC)
    S = lam > 0
    y[S] = f[S] + noise_factor * rng.standard_normal(S.sum()) / np.sqrt(lam[S])
    return y

def gp_update(m, P, lam, y):
    """Posterior mean and covariance after readings y with precisions lam."""
    # >>> SOLUTION
    S = np.flatnonzero(lam)
    if len(S) == 0:
        return m, P
    A = P[np.ix_(S, S)] + np.diag(1 / lam[S])
    W = np.linalg.solve(A, np.column_stack([P[S], y[S] - m[S]]))
    P_new = P - P[:, S] @ W[:, :-1]
    return m + P[:, S] @ W[:, -1], (P_new + P_new.T) / 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def new_variance(P, lam):
    """Diagonal of the covariance after a leg with precisions lam. No readings are needed."""
    # >>> SOLUTION
    S = np.flatnonzero(lam)
    if len(S) == 0:
        return np.diag(P).copy()
    R = P[S]
    A = R[:, S]
    A.flat[:: len(S) + 1] += 1 / lam[S]
    C = dpotrf(A, lower=1)[0]                         # A = C C^T; LAPACK directly, because this is the inner loop of the planner
    B = dtrsm(1.0, C, R, lower=1)                     # B = C^-1 P_S, so the reduction is the column sum of B^2
    return np.diag(P) - np.einsum("ij,ij->j", B, B)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

K30 = kernel(ELL)
rng = np.random.default_rng(540)
lam1, lam2 = np.zeros(NC), np.zeros(NC)
lam1[rng.choice(NC, 30, replace=False)] = 4.0
lam2[rng.choice(NC, 30, replace=False)] = 1.5
covs, means, gaps = [], [], []
for i in range(2):
    f = draw_field(K30, rng)
    y1, y2 = read(f, lam1, rng), read(f, lam2, rng)
    m, P = gp_update(*gp_update(np.zeros(NC), K30, lam1, y1), lam2, y2)
    lam = lam1 + lam2
    y = np.divide(lam1 * y1 + lam2 * y2, lam, out=np.zeros(NC), where=lam > 0)
    mb, Pb = gp_update(np.zeros(NC), K30, lam, y)
    gaps.append(max(np.abs(m - mb).max(), np.abs(P - Pb).max(), np.abs(np.diag(P) - new_variance(K30, lam)).max()))
    covs.append(P); means.append(m)
results["a1"] = dict(batch_gap=float(max(gaps)), cov_gap=float(np.abs(covs[0] - covs[1]).max()),
                     mean_gap=float(np.abs(means[0] - means[1]).max()), stressed_prior=float(norm.sf(H)))
print(f"two legs against one batch: largest difference {max(gaps):.1e}")
print(f"two fields, same legs: covariances differ by {results['a1']['cov_gap']:.1e}, means by up to {results['a1']['mean_gap']:.2f}")
print(f"prior share of stressed plots: {results['a1']['stressed_prior']:.3f}")

# %% [markdown]
# **With a hyperparameter to learn.** Let the length-scale be 15 m or 60 m with probability ½ each. The posterior variance is then, by the law of total variance,
# $$\mathbb V[f_i \mid \mathbf y] = \sum_jp_j\,V_{ji} + \sum_jp_j\,(m_{ji} - \bar m_i)^2, \qquad p_j \propto p(\mathbf y \mid \ell_j).$$
# Use the readings of `lam1` from 200 fields, half of them drawn with each length-scale. Compute the mean posterior variance over the plots for each data set.

# %%
K_pair = [kernel(15.0), kernel(60.0)]
S1 = np.flatnonzero(lam1)
var_mix, p_true = [], []
for i in range(200):
    j_true = i % 2
    f = draw_field(K_pair[j_true], rng)
    y = read(f, lam1, rng)
    # >>> SOLUTION
    post = [gp_update(np.zeros(NC), Kj, lam1, y) for Kj in K_pair]
    logp = np.array([stats.multivariate_normal.logpdf(y[S1], np.zeros(len(S1)), Kj[np.ix_(S1, S1)] + np.diag(1 / lam1[S1])) for Kj in K_pair])
    p = np.exp(logp - logp.max()); p /= p.sum()
    mbar = p[0] * post[0][0] + p[1] * post[1][0]
    v = sum(p[j] * (np.diag(post[j][1]) + (post[j][0] - mbar) ** 2) for j in range(2))
    # === STUB
    #| p = ...   # TODO: posterior probabilities of the two length-scales
    #| v = ...   # TODO: posterior variance of every plot, averaged over the length-scale
    # <<< END
    var_mix.append(v.mean()); p_true.append(p[j_true])
fixed = [float(new_variance(Kj, lam1).mean()) for Kj in K_pair]
q05, q95 = np.quantile(var_mix, [0.05, 0.95])
results["a1"].update(var_fixed=fixed, var_mix_q05=float(q05), var_mix_q95=float(q95), p_true=float(np.mean(p_true)))
print(f"mean variance with known length-scale: 15 m {fixed[0]:.3f}, 60 m {fixed[1]:.3f} (no spread over data sets)")
print(f"length-scale learned: 5 to 95 % of data sets {q05:.3f} to {q95:.3f}; mean probability of the true one {np.mean(p_true):.2f}")

# %% [markdown]
# **Stop and explain.** (1) Camera noise will depend on altitude in A4. Does that make the covariance depend on the readings? (2) Why does it depend on them once the length-scale is learned?

# %% [markdown] solution
# **Answer.** (1) No. The altitude of every image is known before the image is taken, so the noise variance is a function of the design. It enters through $\boldsymbol\lambda$, and nothing in `new_variance` takes a reading. Altitude changes *which* flight is best, not whether it can be planned on the ground. (2) The readings change the probabilities of the two length-scales, and each length-scale has its own variance (here 0.53 and 0.12). There is also the disagreement of the two means, which contains the readings directly. A leg that separates the two hypotheses has a value that depends on what was seen before.

# %% [markdown]
# ## A2. Expected misclassified area after a look
#
# The product is a map of stressed plots. With posterior $f_i \sim \mathcal N(m_i, v_i)$ and $a_i = (m_i - h)/\sqrt{v_i}$, the better label is wrong with probability $\Phi(-\lvert a_i\rvert)$. A look that reduces the variance to $v_i'$ has $\rho_i^2 = 1 - v_i'/v_i$, and the notes derive the expected error after it:
# $$e(a, \rho) = \mathbb E_{u \sim \mathcal N(0, 1)}\,\Phi\Big(-\frac{\lvert a + \rho u\rvert}{\sqrt{1 - \rho^2}}\Big), \qquad e(0, \rho) = \frac{\arccos\rho}{\pi}.$$
#
# 1. `error_after(a, rho)` by numerical integration, for scalars.
# 2. Check it by simulation at $a = 0.7$, $\rho = 0.6$: draw $f$, a reading, the new mean, and count wrong labels.
# 3. Compute the gain $\Phi(-\lvert a\rvert) - e$ of one, two and four looks with $\sigma = \sqrt v$ at $a = 0$ and at $a = 2$. Is there a diminishing return in both cases?

# %%
def error_after(a, rho):
    # >>> SOLUTION
    u = np.linspace(-8, 8, 3201)
    return float(integrate.trapezoid(norm.pdf(u) * norm.cdf(-np.abs(a + rho * u) / np.sqrt(1 - rho**2)), u))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(541)
# >>> SOLUTION
n_mc, a0, r0 = 400_000, 0.7, 0.6
f_ = a0 + rng.standard_normal(n_mc)                       # threshold 0, variance 1, mean a0
s2_ = 1 / r0**2 - 1                                        # noise variance that gives rho^2 = 1/(1 + s2)
y_ = f_ + np.sqrt(s2_) * rng.standard_normal(n_mc)
m_new = a0 + r0**2 * (y_ - a0)
mc = float(np.mean((m_new > 0) != (f_ > 0)))
# === STUB
#| mc = ...   # TODO: share of wrong labels in a simulation with a = 0.7, rho = 0.6
# <<< END
looks = {}
for a in (0.0, 2.0):
    g = [norm.cdf(-abs(a)) - error_after(a, np.sqrt(n / (n + 1))) for n in (1, 2, 4)]
    looks[str(a)] = [float(x) for x in g]
    print(f"a = {a}: gain of 1, 2, 4 looks {g[0]:.5f} {g[1]:.5f} {g[2]:.5f}; second look adds {g[1] - g[0]:.5f}")
results["a2"] = dict(formula=error_after(0.7, 0.6), mc=mc, zero=error_after(0.0, 0.6), zero_exact=float(np.arccos(0.6) / np.pi), looks=looks)
print(f"e(0.7, 0.6): formula {results['a2']['formula']:.4f}, simulation {mc:.4f};  e(0, 0.6): {results['a2']['zero']:.4f}, arccos form {results['a2']['zero_exact']:.4f}")

# %% [markdown]
# For the planner the function is tabulated once and interpolated.

# %%
_a, _r = np.linspace(0, 6, 121), np.linspace(0, 0.999, 161)
_u = np.linspace(-7, 7, 1401)
_wu = norm.pdf(_u) * (_u[1] - _u[0])
TAB = np.array([[np.sum(_wu * norm.cdf(-np.abs(a + r * _u) / np.sqrt(1 - r * r))) for r in _r] for a in _a])

def error_table(a, rho):
    """Vectorised e(a, rho) by bilinear interpolation."""
    i = np.minimum(np.abs(a) * 20, 119.999); j = np.minimum(rho / 0.999 * 160, 159.999)
    i0, j0 = i.astype(int), j.astype(int); p, q = i - i0, j - j0
    k, n = i0 * TAB.shape[1] + j0, TAB.shape[1]
    low, high = TAB.take(k), TAB.take(k + n)
    return (1 - p) * (low + q * (TAB.take(k + 1) - low)) + p * (high + q * (TAB.take(k + n + 1) - high))

chk = [(a, r) for a in (0.03, 0.52, 1.33, 2.71) for r in (0.05, 0.33, 0.71, 0.95)]
results["a2"]["table_gap"] = float(max(abs(error_table(np.array([a]), np.array([r]))[0] - error_after(a, r)) for a, r in chk))
print(f"largest interpolation error at 16 test points: {results['a2']['table_gap']:.1e}")

# %% [markdown]
# **Stop and explain.** At $a = 2$, what is one look worth, and what does that do to a planner that looks one step ahead?

# %% [markdown] solution
# **Answer.** At $a = 0$ the first look is worth 0.25 and the second adds 0.054: diminishing returns. At $a = 2$ one look is worth 0.0005 and the second adds 0.0018, more than three times the first. A single weak look can hardly move a confident posterior across the threshold, and a look that cannot change the label has no value (Week 1.12). The gain in classified area is therefore not submodular, and a planner that looks one step ahead undervalues the first of several looks that would pay together.

# %% [markdown]
# ## A3. Greedy selection: the guarantee, and what a travel budget does to it
#
# **Equal cost.** Twelve candidate looks at random plots, each with its own noise. Choose four.
# 1. `mi(K, idx, prec)`: $I(\mathbf y_A; \mathbf f) = \tfrac12\ln\lvert I + \Lambda^{1/2}K_{AA}\Lambda^{1/2}\rvert$.
# 2. Greedy selection against the best of all 495 subsets, for 100 random problems.
# 3. Look for violations of submodularity, $g(j \mid A) < g(j \mid A \cup i)$, for three objectives: information about $\mathbf f$; the reduction of variance of the *mean index of the field*; the reduction of the expected misclassified area at the prior.

# %%
def mi(K, idx, prec):
    # >>> SOLUTION
    idx = list(idx)
    if not idx:
        return 0.0
    w = np.sqrt(prec[idx])
    return 0.5 * float(np.linalg.slogdet(np.eye(len(idx)) + w[:, None] * K[np.ix_(idx, idx)] * w)[1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def greedy(g, n, k):
    """k indices out of range(n), each with the largest increment of the set function g."""
    # >>> SOLUTION
    A = []
    for _ in range(k):
        A.append(max((j for j in range(n) if j not in A), key=lambda j: g(A + [j])))
    return A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def lam_of_looks(cand, prec, A):
    lam = np.zeros(NC)
    for j in A:
        lam[cand[j]] += prec[j]
    return lam

rng = np.random.default_rng(542)
ratio, viol = [], dict(information=0, field_mean=0, area=0)
one = np.ones(NC) / NC
base_err = norm.cdf(-H)
_rho = np.linspace(0, 0.999, 400)
gain_at_prior = CubicSpline(_rho, [base_err - error_after(H, r) for r in _rho])       # finer than the table: differences of differences follow
trials = 0
for rep in range(100):
    cand = rng.choice(NC, 12, replace=False)
    prec = 1 / rng.uniform(0.3, 2.0, 12) ** 2
    Kc = K30[np.ix_(cand, cand)]
    g_mi = lambda A: mi(Kc, A, prec)
    ratio.append(g_mi(greedy(g_mi, 12, 4)) / max(g_mi(A) for A in itertools.combinations(range(12), 4)))

    def g_mean(A):
        lam = lam_of_looks(cand, prec, A); S = np.flatnonzero(lam)
        if len(S) == 0:
            return 0.0
        b = K30[S] @ one
        return float(b @ np.linalg.solve(K30[np.ix_(S, S)] + np.diag(1 / lam[S]), b))

    def g_area(A):
        rho = np.sqrt(np.clip(1 - new_variance(K30, lam_of_looks(cand, prec, A)), 0, 1))
        return float(np.sum(gain_at_prior(rho)))

    for _ in range(10):
        i, j, *A = rng.choice(12, 4, replace=False).tolist()
        trials += 1
        for name, g in (("information", g_mi), ("field_mean", g_mean), ("area", g_area)):
            small, large = g(A + [j]) - g(A), g(A + [i, j]) - g(A + [i])
            viol[name] += bool(large > small * (1 + 1e-6) + 1e-10)
results["a3"] = dict(ratio_min=float(min(ratio)), ratio_mean=float(np.mean(ratio)), optimal=int(np.sum(np.array(ratio) > 1 - 1e-9)),
                     bound=1 - 0.75**4, trials=trials, violations=viol)
print(f"greedy / best over 100 problems: mean {np.mean(ratio):.4f}, worst {min(ratio):.4f}, equal in {results['a3']['optimal']}; guaranteed {1 - 0.75**4:.3f}")
print(f"violations of submodularity in {trials} trials: {viol}")

# %% [markdown]
# **Travel budget.** Eight sites at random positions; a look costs 2 s and the flight between sites runs at 5 m/s, from a start in the corner. The budget is 40 s. The value is the information about the field.
#
# Compare three choices over 100 random problems: the feasible site with the largest gain next; the feasible site with the largest gain *per second* next; and the best route, by exhaustive search over the order of visits.

# %%
def route_problem(rng, n=8, budget=40.0):
    cand = rng.choice(NC, n, replace=False)
    prec = 1 / rng.uniform(0.3, 2.0, n) ** 2
    Kc = K30[np.ix_(cand, cand)]
    val = {}
    def g(A):
        key = frozenset(A)
        if key not in val:
            val[key] = mi(Kc, sorted(key), prec)
        return val[key]
    pos = np.vstack([XY[cand], [5.0, 5.0]])
    cost = np.linalg.norm(pos[:, None] - pos[None], axis=-1) / 5.0 + 2.0        # cost[i, j]: fly from i to j and look
    return n, cost, g, budget

def route_greedy(n, cost, g, budget, per_second):
    """Value of the route that always goes to the feasible site with the largest gain, or gain per second."""
    # >>> SOLUTION
    A, here, t = [], n, 0.0
    while True:
        C = [j for j in range(n) if j not in A and t + cost[here, j] <= budget]
        if not C:
            return g(A)
        gain = lambda j: (g(A + [j]) - g(A)) / (cost[here, j] if per_second else 1.0)
        j = max(C, key=gain)
        t += cost[here, j]; here = j; A.append(j)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def route_best(n, cost, g, budget):
    """Best value over all feasible routes: shortest route for every subset and end point."""
    best_t = {(frozenset([j]), j): cost[n, j] for j in range(n) if cost[n, j] <= budget}
    best, layer = 0.0, best_t
    while layer:
        nxt = {}
        for (A, here), t in layer.items():
            best = max(best, g(A))
            for j in range(n):
                if j not in A and t + cost[here, j] <= budget:
                    key = (A | {j}, j)
                    nxt[key] = min(nxt.get(key, np.inf), t + cost[here, j])
        layer = nxt
    return best

rng = np.random.default_rng(543)
R = []
for _ in range(100):
    pr = route_problem(rng)
    b = route_best(*pr)
    R.append((route_greedy(*pr, False) / b, route_greedy(*pr, True) / b))
R = np.array(R)
below = [int(np.sum(R[:, k] < 1 - 1 / np.e)) for k in range(2)]
results["a3"]["route"] = dict(gain_mean=float(R[:, 0].mean()), gain_min=float(R[:, 0].min()), rate_mean=float(R[:, 1].mean()),
                              rate_min=float(R[:, 1].min()), below_bound_gain=below[0], below_bound_rate=below[1])
for k, name in enumerate(("largest gain", "gain per second")):
    print(f"{name:16s}: share of the best route, mean {R[:, k].mean():.3f}, worst {R[:, k].min():.3f}, below 1 - 1/e in {below[k]} of 100")

# %% [markdown]
# **Stop and explain.** (1) Which objectives violate submodularity, and why is that not a contradiction to the theorem? (2) What changed between the two halves of this part?

# %% [markdown] solution
# **Answer.** (1) Information about the whole field never does: given the field, the readings are independent. The variance of one summary of the field can violate it, because a look may become useful only after another has removed what it confuses with the target. The expected misclassified area violates it for the reason of A2. The theorem needs submodularity; where it fails, greedy may still be good, but nothing promises it. (2) With equal costs, greedy found the best four in 99 of 100 problems and 99.4 % of their value in the other and the guarantee is far below what happens. With travel, a choice changes the price of all later choices. Going for the largest gain falls below $1 - 1/e$ of the best route in a number of the problems: the theorem does not apply, and its bound is indeed broken. Gain per second does better on average, without a guarantee either.

# %% [markdown]
# ## A4. Vehicle, camera and the pattern to beat
#
# **Camera (assumed).** A square footprint of side $z$ at altitude $z$; an image gives one reading of each plot whose centre it contains. An altitude of 10, 20 or 40 m shows 1, 4 or 16 plots. The noise of a reading is
# $$\sigma^2(z) = \Big(0.3\,\tfrac z{10}\Big)^2 + \Big(0.1\,\big(\tfrac z{10}\big)^2\Big)^2 .$$
# The first term is pixel noise: a plot is covered by a number of pixels proportional to $1/z^2$. The second stands for the path between canopy and camera. Errors are independent between images and plots, which a real camera does not grant (Week 1.5).
#
# **Vehicle (assumed).** Horizontal speed 5 m/s, climb and descent 3 m/s on the spot, acceleration 2.5 m/s², yaw 45°/s. A change of direction or altitude means a stop: $v/a = 2$ s lost plus the time to yaw. One image every 10 m and one on arrival. The flight starts on the ground in the corner plot with the first climb on the clock. The return flight is counted for nobody.
#
# 1. `leg(state, wp)`: time and images of one leg.
# 2. `lawnmower(z, n)`: way-points of $n$ equally spaced lines at altitude $z$.
# 3. Tune the pattern: for a flight time $T$, choose $z$ and $n$ with the smallest expected misclassified area. This needs no data. Time left after the last line is used to fly the pattern backwards.

# %%
V_H, V_Z, ACC, YAW = 5.0, 3.0, 2.5, 45.0
ALTS = (10.0, 20.0, 40.0)
START = (5.0, 5.0, 0.0, None)                       # x, y, altitude, heading in degrees

def sigma_z(z):
    return np.sqrt((0.3 * z / 10) ** 2 + (0.1 * (z / 10) ** 2) ** 2)

def leg(state, wp):
    """Return (list of (time of image, x, y)), duration, new state) for the flight from state to way-point wp = (x, y, z)."""
    # >>> SOLUTION
    x, y, z, hd = state
    X, Y, Z = wp
    t = abs(Z - z) / V_Z
    d = float(np.hypot(X - x, Y - y))
    if d == 0:
        return [(t + 1.0, X, Y)], t + 1.0, (X, Y, Z, hd)
    new = float(np.degrees(np.arctan2(Y - y, X - x)))
    turn = 0.0 if hd is None else abs((new - hd + 180) % 360 - 180)
    if hd is None or turn > 1 or Z != z:
        t += V_H / ACC + turn / YAW
    s = list(np.arange(10.0, d - 1e-6, 10.0)) + [d]
    return [(t + q / V_H, x + (X - x) * q / d, y + (Y - y) * q / d) for q in s], t + d / V_H, (X, Y, Z, new)
    # === STUB
    #| # TODO: climb first, then stop-and-turn (only if heading or altitude changes), then the line with an image every 10 m and one on arrival.
    #| # If the way-point is straight above or below, hover 1 s and take one image.
    #| raise NotImplementedError("TODO")
    # <<< END

_foot = {}
def footprint(x, y, z):
    """Indices of the plots whose centre lies in the square of side z around (x, y)."""
    key = (round(x, 3), round(y, 3), z)
    if key not in _foot:
        d = XY - np.array([x, y])
        _foot[key] = np.flatnonzero(np.all((d >= -z / 2 - 1e-9) & (d < z / 2 - 1e-9), axis=1))
    return _foot[key]

def precision_map(images, z, t_left=np.inf):
    """Vector lambda of the images of one leg taken before t_left."""
    lam = np.zeros(NC)
    for t, x, y in images:
        if t <= t_left:
            lam[footprint(x, y, z)] += 1 / sigma_z(z) ** 2
    return lam

def lawnmower(z, n):
    """Way-points of n lines at altitude z, footprints touching the field's edges, alternating direction."""
    # >>> SOLUTION
    w = []
    for i, y in enumerate(np.linspace(z / 2, SIDE - z / 2, n)):
        ends = (z / 2, SIDE - z / 2) if i % 2 == 0 else (SIDE - z / 2, z / 2)
        w += [(ends[0], float(y), z), (ends[1], float(y), z)]
    return w
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fly_pattern(way, T):
    """Fly the way-points, then backwards, and so on until T. Returns lambda, the time of the first pass and the path."""
    lam, t, state, path, first = np.zeros(NC), 0.0, START, [START[:3]], None
    seq = list(way)
    while t < T:
        for w in seq:
            if state[:3] == w:
                continue
            images, dt, new = leg(state, w)
            lam += precision_map(images, w[2], T - t)
            t += dt; state = new; path.append(w)
            if t >= T and first is not None:
                break
        first = t if first is None else first
        seq = seq[::-1]
    return lam, first, path

def prior_error(K, lam, h=H):
    """Expected misclassified share of the field for a flight that is fixed in advance (prior variance 1)."""
    return float(error_table(np.full(NC, h), np.sqrt(np.clip(1 - new_variance(K, lam), 0, 1))).mean())

def tune_lawnmower(K, T, h=H):
    table = []
    for z in ALTS:
        for n in range(2, N + 1):
            lam, first, path = fly_pattern(lawnmower(z, n), T)
            table.append((prior_error(K, lam, h), z, n, first, lam, path))
    return sorted(table, key=lambda r: r[0])

results["a4"] = dict(sigma={str(int(z)): float(sigma_z(z)) for z in ALTS}, first_climb=ALTS[-1] / V_Z, patterns={})
print("noise of a reading:", {int(z): round(float(sigma_z(z)), 3) for z in ALTS}, " prior error", round(float(norm.cdf(-H)), 3))
for T in (90.0, 150.0, 240.0, 400.0):
    tab = tune_lawnmower(K30, T)
    best_z = {int(z): min(r[0] for r in tab if r[1] == z) for z in ALTS}
    results["a4"]["patterns"][str(int(T))] = dict(z=tab[0][1], n=tab[0][2], first=float(tab[0][3]), error=tab[0][0], best_by_altitude={str(k): v for k, v in best_z.items()})
    print(f"T = {T:3.0f} s: best {tab[0][2]:2d} lines at {tab[0][1]:2.0f} m (one pass {tab[0][3]:3.0f} s), expected error {100 * tab[0][0]:.2f} %;"
          f" best at each altitude " + ", ".join(f"{k} m {100 * v:.2f} %" for k, v in best_z.items()))

# %% [markdown]
# **Stop and explain.** Why does the best altitude fall as the flight time grows? Compare the sum of $1/\sigma^2$ that one image delivers at the three altitudes.

# %% [markdown] solution
# **Answer.** One image delivers a total precision of $1/0.10 = 10$ at 10 m, $4/0.52 = 7.7$ at 20 m and $16/4 = 4$ at 40 m. Without the path term the three would be equal. High images spread a smaller total over more plots. As long as most of the field is unseen, spreading wins, because precision on a plot has diminishing returns. Once every plot can be reached at a lower altitude, the larger total wins.

# %% [markdown]
# ## A5. The planner
#
# Way-points lie on a 20 m grid at each altitude (97 in all). From the current state, the planner scores the leg to every way-point by its gain divided by its duration, flies the best one, updates the map, and repeats until $T$. Legs are cut at $T$.
#
# Three gains:
# - `"variance"`: $\sum_i(v_i - v_i')$;
# - `"area"`, adaptive: $\sum_i\big[\Phi(-\lvert a_i\rvert) - e(a_i, \rho_i)\big]$ with the *current* mean in $a_i$;
# - `"area"`, offline: the same, from the prior: $\sum_i\big[e(a^0_i, \rho^0_i) - e(a^0_i, \rho'_i)\big]$, $a^0 = -h$, with $\rho^0$ and $\rho'$ measured from the prior variance. It is known before take-off.
#
# Write `leg_gain`. Then run the variance planner on five different fields, letting it see the readings, and compare the paths.

# %%
WAY = [(float(x), float(y), z) for z in ALTS for x in np.arange(z / 2, SIDE - z / 2 + 1e-9, 20.0) for y in np.arange(z / 2, SIDE - z / 2 + 1e-9, 20.0)]

def leg_gain(kind, adaptive, m, v, v_new, h):
    """Gain of a leg that changes the variances from v to v_new. The prior variance is 1 and the prior mean 0."""
    # >>> SOLUTION
    if kind == "variance":
        return float(np.sum(v - v_new))
    if adaptive:
        a = (m - h) / np.sqrt(v)
        return float(np.sum(ndtr(-np.abs(a)) - error_table(a, np.sqrt(np.clip(1 - v_new / v, 0, 1)))))
    a = np.full(len(v), -h)
    return float(np.sum(error_table(a, np.sqrt(np.clip(1 - v, 0, 1))) - error_table(a, np.sqrt(np.clip(1 - v_new, 0, 1)))))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

_legs = {}
def cached_leg(state, w):
    key = (state, w)
    if key not in _legs:
        images, dt, new = leg(state, w)
        _legs[key] = (images, dt, new, precision_map(images, w[2]))
    return _legs[key]

def plan(K, T, kind, adaptive, f=None, rng=None, h=H, noise_factor=1.0):
    """Fly until T. Offline plans ignore the readings; without f only the covariance is propagated."""
    m, P, state, t = np.zeros(NC), K.copy(), START, 0.0
    lam_all, path = np.zeros(NC), [START[:3]]
    while True:
        v, best = np.diag(P).copy(), None
        for w in WAY:
            if w == state[:3]:
                continue
            images, dt, new, lam = cached_leg(state, w)
            left = T - t
            if images[0][0] > left:
                continue
            if images[-1][0] > left:
                lam = precision_map(images, w[2], left)
            score = leg_gain(kind, adaptive, m, v, new_variance(P, lam), h) / min(dt, left)
            if best is None or score > best[0] * (1 + 1e-9):     # mirror-image legs tie: the first in the list wins, whatever the rounding
                best = (score, w, dt, new, lam)
        if best is None:
            break
        _, w, dt, state, lam = best
        y = np.zeros(NC) if f is None else read(f, lam, rng, noise_factor)
        m, P = gp_update(m, P, lam, y)
        lam_all += lam; t += dt; path.append(w)
        if t >= T:
            break
    return m, P, lam_all, path

T_MAIN = 240.0
rng = np.random.default_rng(544)
paths_var, paths_area = [], []
for _ in range(5):
    f = draw_field(K30, rng)
    paths_var.append(plan(K30, T_MAIN, "variance", True, f, rng)[3])
    paths_area.append(plan(K30, T_MAIN, "area", True, f, rng)[3])
distinct = lambda paths: len({tuple(p) for p in paths})
off_area, off_var = plan(K30, T_MAIN, "area", False), plan(K30, T_MAIN, "variance", False)
best_lawn = tune_lawnmower(K30, T_MAIN)[0]
share = lambda path: {str(int(z)): int(sum(w[2] == z for w in path[1:])) for z in ALTS}
results["a5"] = dict(n_way=len(WAY), distinct_variance=distinct(paths_var), distinct_area=distinct(paths_area), same_as_offline=bool(paths_var[0] == off_var[3]),
                     lawn_error=best_lawn[0], offline_area_error=prior_error(K30, off_area[2]), offline_var_error=prior_error(K30, off_var[2]),
                     lawn_var=float(new_variance(K30, best_lawn[4]).mean()), offline_var_var=float(np.diag(off_var[1]).mean()),
                     altitudes_offline=share(off_area[3]), altitudes_adaptive=[share(p) for p in paths_area])
a5 = results["a5"]
print(f"{len(WAY)} way-points. Distinct paths over five fields: variance {a5['distinct_variance']}, area {a5['distinct_area']}")
print("variance planner that sees the readings flies the offline plan:", a5["same_as_offline"])
print(f"expected error of plans fixed in advance: lawnmower {100 * a5['lawn_error']:.2f} %, greedy for area {100 * a5['offline_area_error']:.2f} %, greedy for variance {100 * a5['offline_var_error']:.2f} %")
print(f"mean variance: lawnmower {a5['lawn_var']:.4f}, greedy for variance {a5['offline_var_var']:.4f}")
print("legs per altitude, offline:", a5["altitudes_offline"], " adaptive:", a5["altitudes_adaptive"])

# %%
rng = np.random.default_rng(545)
f = draw_field(K30, rng)
m_a, P_a, _, path_a = plan(K30, T_MAIN, "area", True, f, rng)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, path, title in zip(axes, (best_lawn[5], path_a), ("tuned lawnmower", "adaptive planner")):
    im = ax.imshow(f.reshape(N, N).T, origin="lower", extent=(0, SIDE, 0, SIDE), cmap="Greys", vmin=-2.5, vmax=2.5)
    ax.contour(_c, _c, f.reshape(N, N).T, levels=[H], colors="k", linewidths=1)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], "-", color="C0", lw=1)
    for z, c in zip(ALTS, ("C3", "C1", "C2")):
        q = p[p[:, 2] == z]
        if len(q):
            ax.plot(q[:, 0], q[:, 1], "o", color=c, ms=5, label=f"{z:.0f} m")
    ax.set(title=f"{title}, {T_MAIN:.0f} s", xlabel="x / m"); ax.legend(title="altitude", loc="upper right")
axes[0].set_ylabel("y / m")
fig.colorbar(im, ax=axes, label="true stress index (line: threshold)")
plt.show()

# %% [markdown]
# **Stop and explain.** (1) Why does the variance planner fly one path for every field? (2) The offline greedy plan optimises the expected error and the lawnmower was only chosen from a list of 33 patterns. Which has the smaller expected error, and how is that possible?

# %% [markdown] solution
# **Answer.** (1) Its gain contains only variances, and they do not depend on the readings, although the noise depends on altitude. Seeing the data changes nothing. (2) The lawnmower. Greedy chooses each leg for its own rate of gain and pays for the sum of its detours and turns later. Part A3 showed that no guarantee covers this. The lawnmower is the outcome of a search over whole flights. So "a planner" is not by itself better than a pattern: as an offline plan for this field, the pattern wins.

# %% [markdown]
# ## A6. Equal flight time, many fields
#
# The primary comparison, fixed before running: $T = 240$ s, 160 new fields, the share of plots with the wrong label. Four flights see the same field: tuned lawnmower, offline greedy for variance, offline greedy for area, adaptive greedy for area. The unit is the field.
#
# 1. `paired(d)`: mean difference, standard error, 95 % $t$ interval and two-sided p-value over the fields.
# 2. Report the differences to the lawnmower with the rule of Week 4.13, with Holm's correction over the three.
# 3. As a second score compute the error the map *expects*, $\frac1{144}\sum_i\Phi(-\lvert a_i\rvert)$. Under the right model its mean is the same as that of the true error, with less scatter.

# %%
def paired(d):
    # >>> SOLUTION
    d = np.asarray(d, float); n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    return dict(n=n, diff=float(d.mean()), se=float(se), lo=float(d.mean() - half), hi=float(d.mean() + half),
                p=float(2 * stats.t.sf(abs(d.mean()) / se, n - 1)), better=float(np.mean(d < 0)), worse=float(np.mean(d > 0)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def holm(p):
    p = np.asarray(p); order = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i]); out[i] = min(run, 1.0)
    return out

def scores(m, P, f, h=H):
    """True and expected misclassified share, in percent."""
    return 100 * np.mean((m > h) != (f > h)), 100 * np.mean(norm.cdf(-np.abs(m - h) / np.sqrt(np.diag(P))))

def compare(T, K_model, K_true, h, n_fields, seed, noise_factor=1.0, offline=True):
    """Error of each flight on n_fields new fields; the flights are planned with K_model and the stated noise."""
    fixed = {"lawnmower": tune_lawnmower(K_model, T, h)[0][4]}
    if offline:
        fixed["offline variance"] = plan(K_model, T, "variance", False, h=h)[2]
        fixed["offline area"] = plan(K_model, T, "area", False, h=h)[2]
    out = {k: [] for k in [*fixed, "adaptive area"]}
    for i in range(n_fields):
        rng = np.random.default_rng([seed, i])
        f = draw_field(K_true, rng)
        for name, lam in fixed.items():
            m, P = gp_update(np.zeros(NC), K_model, lam, read(f, lam, rng, noise_factor))
            out[name].append(scores(m, P, f, h))
        m, P, _, _ = plan(K_model, T, "area", True, f, rng, h, noise_factor)
        out["adaptive area"].append(scores(m, P, f, h))
    return {k: np.array(v) for k, v in out.items()}

main = compare(T_MAIN, K30, K30, H, 160, 546)
results["a6"] = dict(T=T_MAIN, mean={k: float(v[:, 0].mean()) for k, v in main.items()}, expected={k: float(v[:, 1].mean()) for k, v in main.items()}, diff={}, diff_expected={})
names = [k for k in main if k != "lawnmower"]
for k in names:
    results["a6"]["diff"][k] = paired(main[k][:, 0] - main["lawnmower"][:, 0])
    results["a6"]["diff_expected"][k] = paired(main[k][:, 1] - main["lawnmower"][:, 1])
adj = holm([results["a6"]["diff"][k]["p"] for k in names])
print(f"lawnmower: true error {results['a6']['mean']['lawnmower']:.2f} %, expected by its maps {results['a6']['expected']['lawnmower']:.2f} %")
for k, pa in zip(names, adj):
    r, q = results["a6"]["diff"][k], results["a6"]["diff_expected"][k]
    r["p_holm"] = float(pa)
    print(f"{k:17s}: {results['a6']['mean'][k]:.2f} %, minus lawnmower {r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] points, Holm p = {pa:.3g};"
          f" better in {100 * r['better']:.0f} %, worse in {100 * r['worse']:.0f} % of {r['n']} fields; by expected error {q['diff']:+.2f} +- {q['se']:.2f}")
ad = paired(main["adaptive area"][:, 0] - main["offline area"][:, 0])
sd_pair = float(np.std(main["adaptive area"][:, 0] - main["lawnmower"][:, 0], ddof=1))
results["a6"]["adaptive_minus_offline"] = ad
results["a6"]["sd_pair"] = sd_pair
results["a6"]["fields_needed"] = int(np.ceil((norm.ppf(0.975) + norm.ppf(0.8)) ** 2 * sd_pair**2 / results["a6"]["diff"]["adaptive area"]["diff"] ** 2))
print(f"adaptive minus offline, same objective: {ad['diff']:+.2f} [{ad['lo']:+.2f}, {ad['hi']:+.2f}]")
print(f"sd of the paired difference between fields {sd_pair:.2f} points; fields for 80 % power at the observed difference: {results['a6']['fields_needed']}")

# %% [markdown]
# **Stop and explain.** Write the result as Week 4.13 asks: population, unit and number, paired difference with interval, what was redrawn and what was held fixed, family and correction. Then say what you would expect from a trial on six fields.

# %% [markdown] solution
# **Answer.** Population: fields drawn from the stated prior (30 m patches, 21 % stressed), flown for 240 s with the assumed camera and vehicle. Unit: the field, 160 of them. The adaptive planner mislabels 5.02 % of the plots and the tuned lawnmower 5.64 %: a paired difference of $-0.62$ points, 95 % interval $[-0.97, -0.28]$, Holm-adjusted $p = 0.0015$ in a family of three. Redrawn: field and image noise. Held fixed: kernel, threshold, noise model, one tuned pattern, one start corner. Neither offline greedy plan is distinguishable from the lawnmower by the true error; by the less noisy expected error both are slightly *worse* ($+0.38 \pm 0.09$ and $+0.26 \pm 0.10$), as the calculation before take-off in A5 said. The gain therefore comes from adapting, not from "planning": against the offline plan with the same objective it is $-0.64$.
#
# The advantage is about a tenth of the error, and on 28 % of the fields the lawnmower was better. The difference scatters by 2.2 points from field to field. On six fields the standard error would be 0.9 points, larger than the effect, and the mean would have the wrong sign about one time in four.

# %% [markdown]
# **A by-product to be careful with.** Somebody averages all readings of an adaptive flight to estimate the mean index of the field. Compare the (noise-free) mean over the plots as they were read, and the posterior mean of the field average, with the truth on 60 fields. The code is given.

# %%
def reading_counts(path, T):
    """How often each plot was read on a path."""
    count, state, t = np.zeros(NC), START, 0.0
    for w in path[1:]:
        images, dt, new, _ = cached_leg(state, w)
        for a, x, y in images:
            if t + a <= T:
                count[footprint(x, y, w[2])] += 1
        t += dt; state = new
    return count

by_reading, by_posterior = [], []
for i in range(60):
    rng = np.random.default_rng([99, i])
    f = draw_field(K30, rng)
    m, _, _, path = plan(K30, T_MAIN, "area", True, f, rng)
    n_read = reading_counts(path, T_MAIN)
    by_reading.append(n_read @ f / n_read.sum() - f.mean())
    by_posterior.append(m.mean() - f.mean())
results["a6"]["average"] = dict(readings=paired(by_reading), posterior=paired(by_posterior))
for name, r in results["a6"]["average"].items():
    print(f"field mean from {name:9s}: error {r['diff']:+.3f} +- {r['se']:.3f}")

# %% [markdown]
# ## A7. Where does it hold?
#
# Change one thing at a time, with the lawnmower tuned again for each planned case, 60 fields each:
# - flight time 90, 150 and 400 s;
# - rarer stress, $h = 1.3$;
# - smaller and larger patches, $\ell = 15$ and 60 m;
# - **wrong model**: the planner and the tuning believe $\ell = 30$ m, the field has 15 m; or the noise is twice the stated one.
#
# These eight cases are secondary. Correct them as one family.

# %%
K15, K60 = kernel(15.0), kernel(60.0)
CASES = {
    "T = 90 s": (90.0, K30, K30, H, 1.0),
    "T = 150 s": (150.0, K30, K30, H, 1.0),
    "T = 400 s": (400.0, K30, K30, H, 1.0),
    "rare stress, h = 1.3": (240.0, K30, K30, 1.3, 1.0),
    "patches 15 m": (240.0, K15, K15, H, 1.0),
    "patches 60 m": (240.0, K60, K60, H, 1.0),
    "wrong: 15 m, believed 30 m": (240.0, K30, K15, H, 1.0),
    "wrong: noise twice stated": (240.0, K30, K30, H, 2.0),
}
results["a7"] = {}
for c, (name, (T, Km, Kt, h, nf)) in enumerate(CASES.items()):
    o = compare(T, Km, Kt, h, 60, 5470 + c, nf, offline=False)
    r = paired(o["adaptive area"][:, 0] - o["lawnmower"][:, 0])
    r.update({f"{s}_{w}": float(o[k][:, j].mean()) for s, k in (("lawn", "lawnmower"), ("adaptive", "adaptive area")) for j, w in enumerate(("true", "expected"))})
    results["a7"][name] = r
for r, pa in zip(results["a7"].values(), holm([r["p"] for r in results["a7"].values()])):
    r["p_holm"] = float(pa)
print(f"{'case':28s} {'lawn':>6s} {'adapt':>6s}  {'difference, 95 %':>22s} {'Holm p':>7s}   {'expected by the maps':>20s}")
for name, r in results["a7"].items():
    print(f"{name:28s} {r['lawn_true']:6.2f} {r['adaptive_true']:6.2f}  {r['diff']:+6.2f} [{r['lo']:+5.2f}, {r['hi']:+5.2f}] {r['p_holm']:7.3f}   {r['lawn_expected']:8.2f} {r['adaptive_expected']:8.2f}")

# %% [markdown]
# **Stop and explain.** (1) In which cases is the advantage resolved? (2) What do the maps say about their own error when the model is wrong, and which flight is misled more?

# %% [markdown] solution
# **Answer.** (1) The estimate favours the adaptive planner in all eight cases. After correction it is resolved in three: the shortest flight ($-2.06$ points), the longest ($-0.98$) and rare stress ($-0.66$). In the other five the data do not exclude zero after correction. That is a statement about 60 fields, not evidence of no effect. (2) With the wrong length-scale the lawnmower's maps claim an error of 6.14 % and have 10.12 %; the adaptive maps claim 4.87 % and have 9.31 %. With twice the stated noise: 5.43 against 8.88 and 4.68 against 8.59. Both are misled, the adaptive flight by the larger factor in both cases (1.9 and 1.8 against 1.6 and 1.6). It flies where the model promises the largest drop of the stated error, so it collects the model's optimism. Its own map is not evidence for its advantage; independent ground truth is.

# %% [markdown]
# **For your notes on your own flights** (write in `attempt.md`).
# - What is your threshold, and who set it? Without a decision the objective is a variance and the plan can be made on the ground.
# - Write down the time of one pass of your usual pattern, its turns and its climb. Which altitude would the table of A4 choose for your battery?
# - Which of your camera's errors are shared by all images of a flight? They are missing here, and no path removes them.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
