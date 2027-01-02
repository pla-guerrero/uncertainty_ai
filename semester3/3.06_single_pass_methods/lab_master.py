# %% [markdown]
# # Lab 3.6 — Single-pass methods: evidential regression, SNGP and a small ensemble
#
# **Practice, 6.5 h.** Part A (from scratch): the normal-inverse-gamma model and its Student-t predictive; the direction in parameter space that the likelihood cannot see; what gradient descent and the regulariser do along that direction; then the three methods on one retrieval task: cost, calibration, behaviour outside the training domain, and behaviour as the data set grows. Part B (library): the same spectral normalisation from `torch.nn.utils.parametrizations`, and the random-feature layer against an exact Gaussian process from scikit-learn. Part C (reproduction): the one-dimensional cubic example of Amini et al.
#
# Everything is **synthetic**. The retrieval task is a teaching scene with assumed numbers; its label noise is known because it was put there. Conclusions about the three methods are observations on this task with these settings, not general rankings.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.6` marks it.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import integrate, optimize, stats
from scipy.special import digamma, gammaln

from uqcourse.evaluation import coverage
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=4, suppress=True)
results = {}
T_START = time.time()

# %% [markdown]
# ## A1. The normal-inverse-gamma model and its predictive
#
# The evidential network outputs four numbers per input, $m = (\gamma, \upsilon, \alpha, \beta)$, read as
# $$\sigma^2 \sim \text{Inv-Gamma}(\alpha, \beta), \qquad \mu \mid \sigma^2 \sim \mathcal N(\gamma, \sigma^2/\upsilon), \qquad y \mid \mu, \sigma^2 \sim \mathcal N(\mu, \sigma^2).$$
#
# Write (1) `nig_variances`: $\mathbb E[\sigma^2]$ and $\mathbb V[\mu]$; (2) `student_params`: location, squared scale and degrees of freedom of the predictive; (3) `nig_nll`: the negative log of the predictive density, in the four parameters. The cell checks (2) against numerical integration over $\sigma^2$ and (1) against a million draws.

# %%
def nig_variances(ups, alpha, beta):
    """(aleatoric, epistemic) = (E[sigma^2], V[mu]); alpha > 1."""
    # >>> SOLUTION
    return beta / (alpha - 1), beta / (ups * (alpha - 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def student_params(gamma, ups, alpha, beta):
    """(location, scale^2, degrees of freedom) of the predictive distribution of y."""
    # >>> SOLUTION
    return gamma, beta * (1 + ups) / (ups * alpha), 2 * alpha
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def nig_nll(y, gamma, ups, alpha, beta, lib=torch):
    """-log p(y | gamma, ups, alpha, beta), elementwise. lib is torch or numpy (numpy uses scipy's gammaln)."""
    lg = torch.lgamma if lib is torch else gammaln
    # >>> SOLUTION
    omega = 2 * beta * (1 + ups)
    return (0.5 * lib.log(np.pi / ups) - alpha * lib.log(omega)
            + (alpha + 0.5) * lib.log(ups * (y - gamma) ** 2 + omega) + lg(alpha) - lg(alpha + 0.5))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


NIG = (0.3, 2.0, 3.0, 4.0)                                       # gamma, upsilon, alpha, beta
rng = np.random.default_rng(360)
y_grid = np.array([-3.0, -1.0, 0.3, 1.0, 4.0])


def predictive_by_quadrature(y, g, u, a, b):
    """Integrate N(y; gamma, sigma^2 (1 + 1/upsilon)) over the inverse-gamma density of sigma^2."""
    f = lambda s2: stats.norm.pdf(y, g, np.sqrt(s2 * (1 + 1 / u))) * stats.invgamma.pdf(s2, a, scale=b)
    return integrate.quad(f, 0, 5, limit=200)[0] + integrate.quad(f, 5, np.inf, limit=200)[0]


loc, sc2, nu = student_params(*NIG)
quad = np.array([predictive_by_quadrature(y, *NIG) for y in y_grid])
err_t = np.abs(stats.t.pdf(y_grid, nu, loc, np.sqrt(sc2)) - quad).max()
err_nll = np.abs(np.exp(-nig_nll(y_grid, *NIG, lib=np)) - quad).max()
s2 = stats.invgamma.rvs(NIG[2], scale=NIG[3], size=1_000_000, random_state=rng)
mu = NIG[0] + np.sqrt(s2 / NIG[1]) * rng.standard_normal(len(s2))
ymc = mu + np.sqrt(s2) * rng.standard_normal(len(s2))
al, ep = nig_variances(*NIG[1:])
results["a1"] = dict(scale2=sc2, nu=nu, aleatoric=al, epistemic=ep, total=sc2 * nu / (nu - 2), err_t=err_t, err_nll=err_nll,
                     mc_aleatoric=s2.mean(), mc_epistemic=mu.var(), mc_total=ymc.var())
print(f"Student-t: location {loc}, scale^2 {sc2:.3f}, {nu:.0f} degrees of freedom; largest error against quadrature {err_t:.1e} (density), {err_nll:.1e} (nig_nll)")
print(f"E[sigma^2] {al:.3f} (draws {s2.mean():.3f});  V[mu] {ep:.3f} (draws {mu.var():.3f});  V[y] {al + ep:.3f} (draws {ymc.var():.3f})")

# %% [markdown]
# **Stop and explain.** Count the numbers that the predictive distribution depends on, and the numbers the network outputs. What follows for training on the predictive density?

# %% [markdown] solution
# **Answer.** The Student-t has three: $\gamma$, the squared scale $\beta(1+\upsilon)/(\upsilon\alpha)$, and $2\alpha$. The network outputs four. Every loss that looks at $(\gamma, \upsilon, \alpha, \beta)$ only through the predictive density is constant on curves in the $(\upsilon, \beta)$ plane, and the ratio "epistemic over aleatoric", $1/\upsilon$, runs from infinity to zero along each of them.

# %% [markdown]
# ## A2. The direction the likelihood cannot see, and when it can
#
# 1. Write `fibre_beta`: the $\beta$ that keeps the predictive fixed when $\upsilon$ changes (fixed $\alpha$, fixed squared scale $c$).
# 2. Draw 20 000 groups $(\mu_j, \sigma_j^2)$ from a normal-inverse-gamma with $\upsilon = 2$, $\alpha = 3$, $\beta = 2$, $\gamma = 0$, and **two** observations from each. Profile the likelihood over $\upsilon$ twice: from the first observation of every group only, and from the pairs. For the pairs use $p(y_1, y_2) = p(y_1)\,p(y_2 \mid y_1)$, where the second factor is again a normal-inverse-gamma predictive with the updated parameters
# $$\upsilon' = \upsilon + 1,\quad \gamma' = \frac{\upsilon\gamma + y_1}{\upsilon + 1},\quad \alpha' = \alpha + \tfrac12,\quad \beta' = \beta + \frac{\upsilon\,(y_1 - \gamma)^2}{2(\upsilon + 1)} .$$

# %%
def fibre_beta(ups, alpha, c):
    """beta such that the squared scale of the predictive is c."""
    # >>> SOLUTION
    return c * alpha * ups / (1 + ups)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def pair_nll(y1, y2, g, u, a, b):
    """-log p(y1, y2) for two observations that share (mu, sigma^2)."""
    # >>> SOLUTION
    first = nig_nll(y1, g, u, a, b, lib=np)
    return first + nig_nll(y2, (u * g + y1) / (u + 1), u + 1, a + 0.5, b + u * (y1 - g) ** 2 / (2 * (u + 1)), lib=np)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


print("  upsilon     beta   aleatoric  epistemic   share     NLL(y = 1)")
rows = []
for u in (0.01, 0.1, 1.0, 2.0, 10.0, 100.0):
    b = fibre_beta(u, NIG[2], sc2)
    a_, e_ = nig_variances(u, NIG[2], b)
    rows.append([u, b, a_, e_, e_ / (a_ + e_), float(nig_nll(1.0, NIG[0], u, NIG[2], b, lib=np))])
    print("%9.2f %8.3f %10.3f %10.3f %8.3f %13.10f" % tuple(rows[-1]))

G = 20_000
s2g = stats.invgamma.rvs(3.0, scale=2.0, size=G, random_state=rng)
mug = np.sqrt(s2g / 2.0) * rng.standard_normal(G)
y1, y2 = mug + np.sqrt(s2g) * rng.standard_normal((2, G))
ups_grid = np.geomspace(0.1, 50, 16)


def profile(nll):
    """Minimise nll(g, u, a, b) over (g, a, b) for each upsilon on the grid; relative to the smallest value."""
    out, start = [], np.array([0.0, np.log(2.0), np.log(2.0)])
    for u in ups_grid:
        r = optimize.minimize(lambda p: nll(p[0], u, 1 + np.exp(p[1]), np.exp(p[2])).mean(), start, method="BFGS", options=dict(gtol=1e-7))
        out.append(r.fun * G)
        start = r.x
    return np.array(out) - min(out)


prof1 = profile(lambda g, u, a, b: nig_nll(y1, g, u, a, b, lib=np))
prof2 = profile(lambda g, u, a, b: pair_nll(y1, y2, g, u, a, b))
fit2 = optimize.minimize(lambda p: pair_nll(y1, y2, p[0], np.exp(p[1]), 1 + np.exp(p[2]), np.exp(p[3])).mean(), np.zeros(4), method="BFGS")
results["a2"] = dict(fibre=rows, fibre_spread=float(np.ptp([r[5] for r in rows])), prof_single_range=float(np.ptp(prof1)),
                     prof_pair_range=float(np.ptp(prof2)), ups_pair=float(np.exp(fit2.x[1])), corr_pair=float(np.corrcoef(y1, y2)[0, 1]))
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogx(ups_grid, prof1, "o-", label="one observation per group")
ax.semilogx(ups_grid, prof2, "s-", label="two observations per group")
ax.axvline(2.0, color="k", lw=0.8, ls=":")
ax.set(xlabel="$\\upsilon$", ylabel="profile negative log likelihood", ylim=(-20, 800))
ax.legend()
plt.show()
print(f"profile over upsilon, range on the grid: {np.ptp(prof1):.1e} nats from singles, {np.ptp(prof2):.0f} nats from pairs")
print(f"upsilon estimated from pairs: {results['a2']['ups_pair']:.2f} (true 2); correlation within a pair {results['a2']['corr_pair']:.3f} (theory 1/(1 + upsilon) = {1/3:.3f})")

# %% [markdown]
# **Stop and explain.** (a) 20 000 single observations say nothing about $\upsilon$; would four million? (b) With pairs $\upsilon$ is estimated. Is the $\mathbb V[\mu]$ computed from it "epistemic" in the sense of ignorance that data remove?

# %% [markdown] solution
# **Answer.** (a) No. The profile is flat because the density is the same function, not because the sample is small. (b) No. It is the variance of the group means around $\gamma$: a property of the population of groups (Week 1.10), which more groups determine better and do not reduce. It is the prior of a new group. It becomes ignorance about *one* group's mean only after conditioning on that group's data, and then it falls with the number of observations in the group. In regression with a continuous input there is one observation per input, and pairs are not available unless something (smoothness, a repeated measurement) supplies them.

# %% [markdown]
# ## A3. What training does along the blind direction
#
# Give one input its own four parameters and let gradient flow act on $\log\upsilon$, $\log\beta$ and $\log(\alpha - 1)$, with $\gamma$ held at the sample mean and the loss of Amini et al.,
# $$\mathcal L = \overline{\text{NLL}} + \lambda\,\overline{|y - \gamma|}\,(2\upsilon + \alpha),$$
# the bar being the mean over $N$ observations $y \sim \mathcal N(0, 1)$ at that input.
#
# 1. Write `nll_gradients` by hand: derivatives with respect to $\gamma, \upsilon, \alpha, \beta$.
# 2. The notes show that for $\lambda = 0$ the flow conserves $I = \log\upsilon + \upsilon + \log\beta$. Check it, and predict the final $\upsilon$ from the starting point and the final squared scale $c$: solve $\log\upsilon + \upsilon + \log\!\big(c\,\alpha\,\upsilon/(1+\upsilon)\big) = I$.
# 3. Write `alpha_star`: the minimiser over $\alpha \ge 1$ of the expected loss for normal observations, $\min_c \mathbb E_z[-\log t_{2\alpha}(z; 0, c)] + \lambda\bar r\,\alpha$ (Result 4 of the notes: $\upsilon \to 0$, and $\alpha$ depends on the product $\lambda\bar r$ alone, $\bar r$ being the mean absolute residual in label units).
# 4. Repeat for $N$ from 10 to 10 000 and for $\lambda > 0$. Compare with the conjugate Bayesian posterior from a weak prior ($\gamma_0 = 0$, $\upsilon_0 = 0.1$, $\alpha_0 = 2$, $\beta_0 = 1$), whose update is that of A2 applied $N$ times.

# %%
def nll_gradients(y, g, u, a, b):
    """Derivatives of nig_nll with respect to gamma, upsilon, alpha, beta, averaged over the observations y."""
    # >>> SOLUTION
    e = y - g
    om = 2 * b * (1 + u)
    q = u * e**2 + om
    dg = -(2 * a + 1) * u * e / q
    du = -1 / (2 * u) - a / (1 + u) + (a + 0.5) * (e**2 + 2 * b) / q
    da = -np.log(om) + np.log(q) + digamma(a) - digamma(a + 0.5)
    db = -a / b + (a + 0.5) * 2 * (1 + u) / q
    return dg.mean(), du.mean(), da.mean(), db.mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def flow(y, lam, start, t_end, t_eval=None):
    """Gradient flow on (log ups, log(alpha - 1), log beta) with gamma = mean(y). start = (ups, alpha, beta). Returns times and a (3, T) array."""
    g = y.mean()
    r = np.abs(y - g).mean()

    def rhs(t, p):
        u, a, b = np.exp(p[0]), 1 + np.exp(p[1]), np.exp(p[2])
        _, du, da, db = nll_gradients(y, g, u, a, b)
        return [-(du + 2 * lam * r) * u, -(da + lam * r) * (a - 1), -db * b]
    u, a, b = start
    s = integrate.solve_ivp(rhs, (0, t_end), [np.log(u), np.log(a - 1), np.log(b)], method="LSODA", rtol=1e-8, atol=1e-10, t_eval=t_eval)
    return s.t, np.array([np.exp(s.y[0]), 1 + np.exp(s.y[1]), np.exp(s.y[2])])


def invariant(u, b):
    return np.log(u) + u + np.log(b)


def nig_posterior(y, prior=(0.0, 0.1, 2.0, 1.0)):
    """Conjugate update of a normal-inverse-gamma prior with the sample y."""
    # >>> SOLUTION
    g0, u0, a0, b0 = prior
    n, ybar = len(y), y.mean()
    return ((u0 * g0 + n * ybar) / (u0 + n), u0 + n, a0 + n / 2,
            b0 + 0.5 * ((y - ybar) ** 2).sum() + u0 * n * (ybar - g0) ** 2 / (2 * (u0 + n)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


Z_NODES = np.linspace(-9, 9, 1801)
Z_WEIGHTS = stats.norm.pdf(Z_NODES) * (Z_NODES[1] - Z_NODES[0])


def alpha_star(lam_r):
    """alpha >= 1 that minimises the best expected Student-t loss for z ~ N(0, 1) plus lam_r * alpha."""
    # >>> SOLUTION
    def best_fit(a):
        loss = lambda log_sc: -(Z_WEIGHTS * stats.t.logpdf(Z_NODES, 2 * a, 0, np.exp(log_sc))).sum()
        return optimize.minimize_scalar(loss, bounds=(-1, 0.5), method="bounded").fun
    return float(optimize.minimize_scalar(lambda a: best_fit(a) + lam_r * a, bounds=(1, 40), method="bounded").x)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


y_all = np.random.default_rng(361).standard_normal(10_000)
ynum, h = y_all[:50], 1e-6
base = np.array([0.2, 0.7, 2.5, 1.3])
num = [(nig_nll(ynum, *(base + h * d), lib=np).mean() - nig_nll(ynum, *(base - h * d), lib=np).mean()) / (2 * h) for d in np.eye(4)]
grad_err = float(np.abs(np.array(nll_gradients(ynum, *base)) - num).max())
print(f"gradients by hand against central differences: {grad_err:.1e}")

init_rows = []
print("lambda = 0, N = 1000, t = 200:  start upsilon -> final upsilon (predicted), epistemic share, drift of I")
for u0 in (0.1, 0.5, 2.0):
    _, p = flow(y_all[:1000], 0.0, (u0, 2.0, 1.0), 200.0)
    u, a, b = p[:, -1]
    c = student_params(0.0, u, a, b)[1]
    I0 = invariant(u0, 1.0)
    u_pred = optimize.brentq(lambda x: invariant(x, fibre_beta(x, a, c)) - I0, 1e-6, 50)
    init_rows.append([u0, u, u_pred, 1 / (1 + u), abs(invariant(u, b) - I0), c * 2 * a / (2 * a - 2)])
    print(f"   {u0:4.1f} -> {u:.3f} ({u_pred:.3f}), share {1/(1+u):.2f}, drift {abs(invariant(u, b) - I0):.0e}, predictive variance {init_rows[-1][5]:.3f}")

n_rows = []
print("     N   evidential V[mu], lambda = 0 | 0.01      Bayes V[mu]")
for n in (10, 100, 1000, 10_000):
    vals = []
    for lam in (0.0, 0.01):
        _, p = flow(y_all[:n], lam, (0.5, 2.0, 1.0), 200.0)
        vals.append(float(nig_variances(*p[:, -1])[1]))
    post = nig_posterior(y_all[:n])
    n_rows.append([n, vals[0], vals[1], float(nig_variances(*post[1:])[1])])
    print("%6d %15.3f %10.3f %20.5f" % tuple(n_rows[-1]))

t_eval = np.array([0.0, 100, 300, 1000, 3000, 10_000])
lam_paths = {}
for lam in (0.003, 0.03):
    t, p = flow(y_all[:1000], lam, (0.5, 2.0, 1.0), 10_000.0, t_eval)
    a_th = alpha_star(lam * np.abs(y_all[:1000] - y_all[:1000].mean()).mean())
    lam_paths[str(lam)] = dict(alpha_star=a_th, t=t, upsilon=p[0], alpha=p[1], share=1 / (1 + p[0]), ratio_over_t=(1 / p[0][1:]) / (lam * t[1:] * np.abs(y_all[:1000] - y_all[:1000].mean()).mean()))
    print(f"lambda = {lam}: upsilon at t = {t.astype(int)}: {p[0]};  (1/upsilon)/(lambda r t) from t = 100: {lam_paths[str(lam)]['ratio_over_t']};  alpha {p[1][-1]:.2f} (alpha_star {a_th:.2f})")
results["a3"] = dict(grad_err=grad_err, init=init_rows, n_scan=n_rows, lam_paths=lam_paths)

# %% [markdown]
# **Stop and explain.** (a) Three starting points, one predictive distribution, three epistemic shares. What determines the share? (b) Describe how the epistemic output depends on $N$, on $\lambda$ and on the training time, and compare with the posterior.

# %% [markdown] solution
# **Answer.** (a) The conserved quantity $I$, a function of the starting values alone: the likelihood moves $(\log\upsilon, \log\beta)$ along a fixed curve, and the data decide only where on that curve to stop. (b) It does not depend on $N$ beyond the sampling noise of the sample variance, which enters the predictive scale; $N$ appears nowhere in the mean loss. With $\lambda > 0$ the regulariser pushes $\upsilon$ towards zero without end, as $\upsilon \approx 1/(\lambda\,\bar r\,t)$, so the epistemic share rises towards 1 with $\lambda$ and with the training time: the opposite of what more evidence should do. $\alpha$ settles at a value fixed by $\lambda\bar r$. The conjugate posterior variance falls as $1/N$.

# %% [markdown]
# ## A4. The retrieval task
#
# A **teaching scene**, with assumed numbers. Fluorescence is retrieved by FLD with a nominal band depth of 0.40, but the true band depth seen by a pixel depends on its field angle $\vartheta$ (Week 1.7), $d = 0.40 + 0.010\,(\vartheta/12°)^2$. The network receives three inputs: the nominal retrieval $F_0$, the continuum radiance $L_\text{out}$ and $\vartheta$; its label is a reference fluorescence with noise of standard deviation $0.10 + 0.20\,(r - 0.1)/0.4$, known here because it is simulated. The correction it has to learn is up to 3.2 radiance units for $r = 0.5$.
#
# Training domain: $r \in [0.1, 0.5]$, $F \in [0, 3]$, $\vartheta \in [0°, 12°]$ **without** the interval from 5° to 8°. Four test sets of 1000 points:
#
# | Set | What it is |
# |---|---|
# | `id` | the training distribution |
# | `gap` | $\vartheta$ between 5.5° and 7.5°: inside the range, never seen |
# | `bright` | $r$ between 0.7 and 1.0: outside the range |
# | `shift` | the training scenes, but every band depth is larger by 0.004: the relation between inputs and target has changed. Three quarters of these inputs could have come from a training scene with a larger $F$; the others lie just outside |
#
# The network body is the same for all methods: a linear map from 3 to 32 dimensions and three residual blocks $h \leftarrow h + \mathrm{relu}(hA + a)B$. All functions carry a leading axis of $M$ independent networks, which are trained side by side.

# %%
W, BLOCKS = 32, 3
MU_X, SD_X = np.array([2.2, 116.0, 6.0]), np.array([1.0, 45.0, 4.0])
Y0 = 1.5                                                         # labels are centred; their scale is left at 1


def sample_scene(n, rng, r=(0.1, 0.5), angle=(0.0, 12.0), gap=(5.0, 8.0), shift=0.0):
    """Inputs (F0, L_out, angle), true fluorescence, label noise standard deviation."""
    th = rng.uniform(*angle, n)
    while gap is not None and (bad := (th > gap[0]) & (th < gap[1])).any():
        th[bad] = rng.uniform(*angle, bad.sum())
    rr, F = rng.uniform(*r, n), rng.uniform(0, 3, n)
    L_out = 1200 * rr / np.pi + F
    dd = 0.010 * (th / 12) ** 2 + shift
    return np.c_[F + dd * (L_out - F) / 0.6, L_out, th], F, 0.10 + 0.20 * (rr - 0.1) / 0.4


def as_input(x):
    return torch.tensor((x - MU_X) / SD_X, dtype=torch.float32)


def init_body(M, seed, n_in=3):
    """List of tensors: input map, then (A, a, B) per block. The input map has orthonormal rows (an isometry) and stays fixed."""
    g = torch.Generator().manual_seed(seed)
    P = [torch.linalg.qr(torch.randn(M, W, n_in, generator=g))[0].transpose(1, 2)]
    for _ in range(BLOCKS):
        P += [torch.randn(M, W, W, generator=g) * np.sqrt(2 / W), torch.randn(M, 1, W, generator=g), torch.randn(M, W, W, generator=g) * 0.5 / np.sqrt(W)]
    return P


def init_head(M, n_out, seed):
    g = torch.Generator().manual_seed(seed + 10_000)
    return [torch.randn(M, W, n_out, generator=g) * 0.3 / np.sqrt(W), torch.zeros(M, 1, n_out)]


def body(P, x):
    """Hidden representation h(x), shape (M, n, W)."""
    h = x @ P[0]
    for i in range(BLOCKS):
        A, a, B = P[1 + 3 * i: 4 + 3 * i]
        h = h + torch.relu(h @ A + a) @ B
    return h


N_BODY = 1 + 3 * BLOCKS


def linear_out(P, x):
    return body(P, x) @ P[N_BODY] + P[N_BODY + 1]


def train(P, loss, x, y, steps=1500, lr=3e-3, batch=128, seed=0, after_step=None, snapshot=None, every=100, cosine=True):
    """Adam (cosine learning rate, or constant) on the sum over the M networks of the mean loss of a minibatch. P[0] is not trained."""
    P = [p.clone().requires_grad_(i > 0) for i, p in enumerate(P)]
    opt = torch.optim.Adam(P[1:], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for t in range(steps):
        idx = torch.randint(len(x), (P[1].shape[0], min(batch, len(x))), generator=g)
        opt.zero_grad()
        loss(P, x[idx], y[idx]).mean(1).sum().backward()
        opt.step()
        if cosine:
            sched.step()
        if after_step is not None:
            after_step(P)
        if snapshot is not None and (t + 1) % every == 0:
            snapshot(t + 1, P)
    return [p.detach() for p in P]


def auroc(neg, pos):
    """Probability that a random element of pos exceeds a random element of neg."""
    return float(stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


rng = np.random.default_rng(362)
N_MAIN = 1000
SETS = {"id": {}, "gap": dict(angle=(5.5, 7.5), gap=None), "bright": dict(r=(0.7, 1.0)), "shift": dict(shift=0.004)}
pool_x, pool_F, pool_s = sample_scene(5000, rng)
pool_y = pool_F + pool_s * rng.standard_normal(5000)
tests = {}
for name, kw in SETS.items():
    xt, Ft, st = sample_scene(1000, rng, **kw)
    tests[name] = dict(x=xt, F=Ft, s=st, y=Ft + st * rng.standard_normal(1000), t=as_input(xt))
X_all, Y_all = as_input(pool_x), torch.tensor(pool_y - Y0, dtype=torch.float32)
X, Y = X_all[:N_MAIN], Y_all[:N_MAIN]
oracle = {k: float(-stats.norm.logpdf(d["y"], d["F"], d["s"]).mean()) for k, d in tests.items()}
raw_rmse = float(np.sqrt(np.mean((tests["id"]["x"][:, 0] - tests["id"]["F"]) ** 2)))
print("uncorrected retrieval F0: rmse %.2f;  median label noise sd: %.2f" % (raw_rmse, np.median(pool_s)))
print("log score of the oracle (true F and noise):", {k: round(v, 3) for k, v in oracle.items()})

# %% [markdown]
# ### The three methods
#
# 1. **Evidential.** Head with four outputs; $\upsilon = \mathrm{softplus}$, $\alpha = 1 + \mathrm{softplus}$, $\beta = \mathrm{softplus}$. Loss: NLL $+ \lambda\,|y - \gamma|(2\upsilon + \alpha)$ with $\lambda = 0.01$.
# 2. **Minimal SNGP.** Write `spectral_project`: after every optimiser step divide each $A$ and $B$ by $\max(1, \lVert\cdot\rVert_2/\kappa)$ with $\kappa = \sqrt{0.9}$, so that each residual branch has Lipschitz constant at most $\kappa^2 = 0.9$. (The published method uses one step of power iteration per update; the matrices here are small enough for an exact norm every 10 steps.) The output layer is a random-feature approximation of a GP with an RBF kernel on $h$: $\Phi(x) = \sqrt{2/D}\,\cos(h(x)\Omega/\ell + b)$ with fixed $\Omega_{ij} \sim \mathcal N(0, 1)$, $b_j \sim U(0, 2\pi)$, $D = 512$, $\ell = 2$, weights with prior $\mathcal N(0, I)$; a linear head on $h$ gives $\log\sigma^2(x)$. Train all of it on the Gaussian NLL plus $\lVert w\rVert^2/2N$. Then write `laplace_last_layer`: with the features and the noise fixed the output layer is Bayesian linear regression (Week 1.9), so the posterior of $w$ is exact: $\Sigma^{-1} = I + \sum_i\Phi_i\Phi_i^\top/\sigma_i^2$, mean $\Sigma\sum_i\Phi_i y_i/\sigma_i^2$.
# 3. **Ensemble.** Five mean–variance networks (Week 3.1), each from its own initialisation and minibatch order. Write `ensemble_moments`.
#
# Each method returns a location, a scale, degrees of freedom (infinite for a normal predictive) and its two variance terms.

# %%
def nig_heads(o, shift_ups=0.0):
    sp = torch.nn.functional.softplus
    return o[..., 0], sp(o[..., 1] + shift_ups) + 1e-6, 1 + sp(o[..., 2]) + 1e-6, sp(o[..., 3]) + 1e-6


def evidential_loss(lam, shift_ups=0.0):
    def loss(P, x, y):
        g, u, a, b = nig_heads(linear_out(P, x), shift_ups)
        return nig_nll(y, g, u, a, b) + lam * (y - g).abs() * (2 * u + a)
    return loss


def evidential_predict(P, x, shift_ups=0.0):
    g, u, a, b = (q.double().numpy() for q in nig_heads(linear_out(P, x), shift_ups))
    al, ep = nig_variances(u, a, b)
    loc, c, nu = student_params(g, u, a, b)
    return dict(loc=loc + Y0, scale=np.sqrt(c), nu=nu, al=al, ep=ep, ups=u, alpha=a)


def fit_evidential(x, y, M=5, lam=0.01, seed=1, shift_ups=0.0, **kw):
    return train(init_body(M, seed) + init_head(M, 4, seed), evidential_loss(lam, shift_ups), x, y, seed=seed, **kw)


KAPPA, D_RFF, ELL = np.sqrt(0.9), 512, 2.0


def spectral_project(P, kappa=KAPPA):
    """Rescale every A and B in place so that its largest singular value is at most kappa."""
    with torch.no_grad():
        for i in range(BLOCKS):
            for Q in (P[1 + 3 * i], P[3 + 3 * i]):
                # >>> SOLUTION
                norm = torch.linalg.matrix_norm(Q, ord=2, keepdim=True)
                Q /= torch.clamp(norm / kappa, min=1.0)
                # === STUB
                #| raise NotImplementedError("TODO")
                # <<< END


def rff(h, Om, b):
    return np.sqrt(2 / Om.shape[-1]) * torch.cos(h @ Om / ELL + b)


def laplace_last_layer(Phi, y, s2):
    """Posterior mean and covariance of the output weights: prior N(0, I), noise variances s2. Phi: (n, D)."""
    # >>> SOLUTION
    prec = np.eye(Phi.shape[1]) + (Phi / s2[:, None]).T @ Phi
    S = np.linalg.inv(prec)
    return S @ (Phi.T @ (y / s2)), S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def fit_sngp(x, y, M=3, seed=2, normalise=True, **kw):
    g = torch.Generator().manual_seed(seed + 20_000)
    Om, b = torch.randn(M, W, D_RFF, generator=g), 2 * np.pi * torch.rand(M, 1, D_RFF, generator=g)
    P0 = init_body(M, seed) + [torch.zeros(M, W, 1), torch.full((M, 1, 1), -3.0), torch.zeros(M, D_RFF, 1)]   # log-variance head, output weights
    n, count = len(x), [0]

    def loss(P, xb, yb):
        h = body(P, xb)
        lv = (h @ P[N_BODY] + P[N_BODY + 1])[..., 0]
        m = (rff(h, Om, b) @ P[N_BODY + 2])[..., 0]
        return 0.5 * lv + 0.5 * (yb - m) ** 2 * torch.exp(-lv) + (P[N_BODY + 2] ** 2).sum((1, 2))[:, None] / (2 * n)

    def project(P):
        count[0] += 1
        if count[0] % 10 == 0:
            spectral_project(P)

    if normalise:
        spectral_project(P0)
    P = train(P0, loss, x, y, seed=seed, after_step=project if normalise else None, **kw)
    if normalise:
        spectral_project(P)
    h = body(P, x)
    Phi, s2 = rff(h, Om, b).double().numpy(), torch.exp(h @ P[N_BODY] + P[N_BODY + 1])[..., 0].double().numpy()
    post = [laplace_last_layer(Phi[m], y.double().numpy(), s2[m]) for m in range(M)]
    return dict(P=P, Om=Om, b=b, post=post)


def sngp_predict(mod, x):
    h = body(mod["P"], x)
    Phi = rff(h, mod["Om"], mod["b"]).double().numpy()
    al = torch.exp(h @ mod["P"][N_BODY] + mod["P"][N_BODY + 1])[..., 0].double().numpy()
    loc = np.stack([Phi[m] @ w for m, (w, _) in enumerate(mod["post"])])
    ep = np.stack([np.einsum("ni,ij,nj->n", Phi[m], S, Phi[m], optimize=True) for m, (_, S) in enumerate(mod["post"])])
    return dict(loc=loc + Y0, scale=np.sqrt(al + ep), nu=np.full(loc.shape, np.inf), al=al, ep=ep)


def mv_loss(P, x, y):
    o = linear_out(P, x)
    return 0.5 * o[..., 1] + 0.5 * (y - o[..., 0]) ** 2 * torch.exp(-o[..., 1])


def ensemble_moments(mu, s2):
    """Mean, aleatoric and epistemic variance of an equal-weight mixture; members on axis 0. Epistemic with divisor M - 1."""
    # >>> SOLUTION
    return mu.mean(0), s2.mean(0), mu.var(0, ddof=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def fit_ensemble(x, y, M=5, seed=3, **kw):
    return train(init_body(M, seed) + init_head(M, 2, seed), mv_loss, x, y, seed=seed, **kw)


def ensemble_predict(P, x, members=5):
    """Groups the M networks of P into ensembles of the given size."""
    o = linear_out(P, x).double().numpy()
    parts = [ensemble_moments(o[i:i + members, :, 0], np.exp(o[i:i + members, :, 1])) for i in range(0, len(o), members)]
    loc, al, ep = (np.stack(q) for q in zip(*parts))
    return dict(loc=loc + Y0, scale=np.sqrt(al + ep), nu=np.full(loc.shape, np.inf), al=al, ep=ep)


def evaluate(pred, d):
    """Scores of every replicate on test set d; returns lists, one entry per replicate."""
    out = {k: [] for k in ("rmse", "nll", "cover", "sd_al", "sd_ep")}
    for m in range(len(pred["loc"])):
        loc, sc, nu = pred["loc"][m], pred["scale"][m], pred["nu"][m]
        q = stats.t.ppf(0.975, nu)
        out["rmse"].append(float(np.sqrt(np.mean((loc - d["F"]) ** 2))))
        out["nll"].append(float(-stats.t.logpdf(d["y"], nu, loc, sc).mean()))
        out["cover"].append(float(coverage(loc - q * sc, loc + q * sc, d["y"])["coverage"]))
        out["sd_al"].append(float(np.sqrt(np.median(pred["al"][m]))))
        out["sd_ep"].append(float(np.sqrt(np.median(pred["ep"][m]))))
    return out


med = lambda a: float(np.median(a))
t0 = time.time()
ev_model = fit_evidential(X, Y)
t1 = time.time()
sn_model = fit_sngp(X, Y)
t2 = time.time()
en_model = fit_ensemble(X, Y, M=10)
print(f"trained: 5 evidential networks {t1 - t0:.0f} s, 3 SNGP {t2 - t1:.0f} s, 2 ensembles of 5 {time.time() - t2:.0f} s")
predict = {"evidential": lambda x: evidential_predict(ev_model, x), "sngp": lambda x: sngp_predict(sn_model, x), "ensemble": lambda x: ensemble_predict(en_model, x)}
table, preds = {}, {}
for meth, f in predict.items():
    preds[meth] = {k: f(d["t"]) for k, d in tests.items()}
    table[meth] = {k: evaluate(preds[meth][k], d) for k, d in tests.items()}
    for k in tests:
        p, p0 = preds[meth][k], preds[meth]["id"]
        table[meth][k]["auroc_ep"] = [auroc(p0["ep"][m], p["ep"][m]) for m in range(len(p["ep"]))]
        table[meth][k]["auroc_tot"] = [auroc(p0["scale"][m], p["scale"][m]) for m in range(len(p["ep"]))]
results["a4"] = dict(table=table, oracle=oracle, raw_rmse=raw_rmse)
print("medians over replicates\nmethod      set      rmse     nll (oracle)   cover95  sd_al  sd_ep  AUROC(ep)  AUROC(total)  range of AUROC(ep)")
for meth in table:
    for k in tests:
        r = table[meth][k]
        print(f"{meth:11s} {k:7s} {med(r['rmse']):6.3f} {med(r['nll']):8.2f} ({oracle[k]:5.2f}) {med(r['cover']):8.3f} {med(r['sd_al']):7.3f} {med(r['sd_ep']):6.3f} {med(r['auroc_ep']):8.2f} {med(r['auroc_tot']):11.2f}      {min(r['auroc_ep']):.2f}-{max(r['auroc_ep']):.2f}")

# %% [markdown]
# ### Distance preservation and cost
#
# For 2000 pairs of an ID point and a point of any test set, compute the ratio $\lVert h(x) - h(x')\rVert/\lVert x - x'\rVert$ (standardised inputs). Result 5 of the notes bounds it by $0.1^3$ and $1.9^3$ for the SNGP body. The same SNGP is then trained **without** spectral normalisation. Cost is measured for one network of each kind, trained alone.

# %%
def expansion(P, n=2000, seed=0):
    r = np.random.default_rng(seed)
    pts = torch.cat([d["t"] for d in tests.values()])
    i, j = r.integers(0, 1000, n), r.integers(0, len(pts), n)
    keep = np.linalg.norm((pts[i] - pts[j]).numpy(), axis=1) > 0.05
    a, b = pts[i][keep], pts[j][keep]
    ratio = (body(P, a) - body(P, b)).norm(dim=-1) / (a - b).norm(dim=-1)
    return float(ratio.min()), float(ratio.median()), float(ratio.max())


un_model = fit_sngp(X, Y, normalise=False)
un_tab = {k: evaluate(sngp_predict(un_model, d["t"]), d) for k, d in tests.items()}
un_ep = {k: sngp_predict(un_model, d["t"])["ep"] for k, d in tests.items()}
norms = [float(torch.linalg.matrix_norm(sn_model["P"][1 + 3 * i + j], ord=2).max()) for i in range(BLOCKS) for j in (0, 2)]
norms_un = [float(torch.linalg.matrix_norm(un_model["P"][1 + 3 * i + j], ord=2).max()) for i in range(BLOCKS) for j in (0, 2)]
dist = dict(sn=expansion(sn_model["P"]), plain=expansion(un_model["P"]), max_norm=max(norms), max_norm_plain=max(norms_un), lower=0.1**3, upper=1.9**3,
            plain_auroc={k: [auroc(un_ep["id"][m], un_ep[k][m]) for m in range(3)] for k in tests},
            plain_sd_ep={k: un_tab[k]["sd_ep"] for k in tests}, plain_nll={k: un_tab[k]["nll"] for k in tests}, plain_rmse={k: un_tab[k]["rmse"] for k in tests})
results["dist"] = dist
print(f"expansion ratio min / median / max: normalised {np.round(dist['sn'], 3)} (bounds {0.1**3:.3f}, {1.9**3:.2f}), not normalised {np.round(dist['plain'], 3)}")
print(f"largest spectral norm: {max(norms):.3f} against {max(norms_un):.2f}")
print("without normalisation: AUROC(ep)", {k: round(med(v), 2) for k, v in dist["plain_auroc"].items()}, " sd_ep", {k: round(med(v), 3) for k, v in dist["plain_sd_ep"].items()}, " nll", {k: round(med(v), 2) for k, v in dist["plain_nll"].items()})

cost = {}
xb = tests["id"]["t"]
for name, fit, pred, reps in (("evidential", lambda: fit_evidential(X, Y, M=1, steps=300), lambda m: evidential_predict(m, xb), 1),
                              ("sngp", lambda: fit_sngp(X, Y, M=1, steps=300), lambda m: sngp_predict(m, xb), 1),
                              ("ensemble", lambda: fit_ensemble(X, Y, M=1, steps=300), lambda m: linear_out(m, xb), 5)):
    t0 = time.perf_counter()
    m = fit()
    t_fit = (time.perf_counter() - t0) * reps
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        pred(m)
        times.append(time.perf_counter() - t0)
    n_par = sum(p[0].numel() for p in (m["P"] if name == "sngp" else m)[1:]) * reps
    cost[name] = dict(ms_per_step=1000 * t_fit / 300, predict_ms=1000 * med(times) * reps, params=n_par, passes=reps, covariance_entries=D_RFF**2 if name == "sngp" else 0)
    print(f"{name:11s} {n_par:6d} trained parameters, {cost[name]['ms_per_step']:.2f} ms per training step, {cost[name]['predict_ms']:.2f} ms to predict 1000 inputs, {reps} pass(es)")
results["cost"] = cost

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
line = np.linspace(0.1, 1.0, 60)
L = 1200 * line / np.pi + 1.5
dd = 0.010 * (4 / 12) ** 2
xl = as_input(np.c_[1.5 + dd * (L - 1.5) / 0.6, L, np.full(60, 4.0)])
for ax, (meth, f) in zip(axes, predict.items()):
    p = f(xl)
    for m in range(len(p["ep"])):
        ax.semilogy(line, np.sqrt(p["ep"][m]), color="C0", lw=1, label="epistemic" if m == 0 else None)
        ax.semilogy(line, np.sqrt(p["al"][m]), color="C1", lw=1, label="aleatoric" if m == 0 else None)
        ax.semilogy(line, np.abs(p["loc"][m] - 1.5), color="0.6", lw=0.8, label="|error|" if m == 0 else None)
    ax.axvspan(0.1, 0.5, color="0.93")
    ax.set(title=meth, xlabel="reflectance (training range shaded)", ylim=(1e-3, 10))
axes[0].set_ylabel("standard deviation or error")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Stop and explain.** (a) Which of the four test sets does each method recognise, and is "recognised" the same as "calibrated"? (b) Why does no method flag `shift`? (c) The five evidential networks do not agree about `bright`. Where does the evidential epistemic output get its value there?
#
# *(The answer cell was written after running the lab; your numbers should be close.)*

# %% [markdown] solution
# **Answer.** (a) All three are close to the oracle on `id`. `bright` is recognised by every SNGP (AUROC 1.00) and every ensemble (1.00), and by most evidential networks. Recognised is not calibrated: the ensemble's epistemic standard deviation on `bright` is about half its rms error, and only the SNGP's is of the size of the error in every replicate. `gap` is flagged partly by the ensemble, weakly by the SNGP, because the distance from a gap point to the nearest training points is small against its length scale, and not at all by the evidential networks; the errors there are small too, so little is lost. (b) A larger band depth shifts $F_0$ by 0.76 on average, which to the network looks like a scene with more fluorescence. For three quarters of the points that scene lies inside the training domain; for the rest ($F + \delta > 3$) it lies just outside. What changed is the relation between inputs and target, and where the input is an ordinary one no function of the input alone can show that. The rms error is about 0.75 with a claimed total uncertainty of 0.2, and the coverage of the 95 % intervals falls below 16 %. A reference target (Week 1.7) would show it; a distance-aware layer cannot. (c) From the extrapolation of its output heads. No training point constrains $\upsilon$, $\alpha$ and $\beta$ at $r > 0.5$, and nothing in the loss asks them to report distance. Five networks that agree on `id` report median epistemic standard deviations between 0.06 and 7.7 on `bright`, with rms errors between 0.8 and 1.2, and their 95 % intervals cover between 10 % and 100 % of the points. In one of them the epistemic output falls below its level on `id` (AUROC 0.17): that network is more certain about the unseen scenes than about the training domain. The SNGP's value there comes from its prior, by construction.

# %% [markdown]
# ## A5. More data
#
# Train each method on $N = 100, 300, 1000, 3000$ points of the same pool and read the epistemic standard deviation on `id` (median over the test points, then over replicates). Two references: the actual root-mean-square error of the predictive mean, and the posterior standard deviation of an exact Gaussian process on the three inputs, with the true noise variances and with hyperparameters fitted once at $N = 300$ and then held fixed.

# %%
def gp_kernel(x, xp, p):
    """RBF kernel with one length per input; p = log(amplitude, lengths)."""
    d = ((x[:, None] - xp[None]) / np.exp(p[1:])) ** 2
    return np.exp(2 * p[0] - 0.5 * d.sum(-1))


def gp_sd_mean(x, y, s, xt, p):
    """Posterior mean and standard deviation of f at xt (Week 2.1)."""
    # >>> SOLUTION
    C = np.linalg.cholesky(gp_kernel(x, x, p) + np.diag(s**2))
    Ks = gp_kernel(xt, x, p)
    V = np.linalg.solve(C, Ks.T)
    return Ks @ np.linalg.solve(C.T, np.linalg.solve(C, y)), np.sqrt(np.exp(2 * p[0]) - (V**2).sum(0))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


Z = (pool_x - MU_X) / SD_X
Zt = (tests["id"]["x"] - MU_X) / SD_X


def gp_nll(p, n=300):
    C = np.linalg.cholesky(gp_kernel(Z[:n], Z[:n], p) + np.diag(pool_s[:n] ** 2))
    return 0.5 * (np.linalg.solve(C, pool_y[:n] - Y0) ** 2).sum() + np.log(np.diag(C)).sum()


p_gp = optimize.minimize(gp_nll, np.log([2.0, 3.0, 3.0, 3.0]), method="L-BFGS-B", bounds=[(-3, 4)] * 4, options=dict(maxiter=25)).x
scan = {}
print("epistemic sd on id | rmse of the mean\n    N    evidential        sngp          ensemble        exact GP     evidential share of V[y], upsilon")
for n in (100, 300, 1000, 3000):
    xn, yn = X_all[:n], Y_all[:n]
    if n == N_MAIN:
        rows = {k: table[k]["id"] for k in table}
        pe = preds["evidential"]["id"]
    else:
        pe = evidential_predict(fit_evidential(xn, yn, M=3), tests["id"]["t"])
        rows = {"evidential": evaluate(pe, tests["id"]),
                "sngp": evaluate(sngp_predict(fit_sngp(xn, yn, M=2), tests["id"]["t"]), tests["id"]),
                "ensemble": evaluate(ensemble_predict(fit_ensemble(xn, yn), tests["id"]["t"]), tests["id"])}
    mg, sg = gp_sd_mean(Z[:n], pool_y[:n] - Y0, pool_s[:n], Zt, p_gp)
    scan[n] = {k: dict(sd_ep=med(r["sd_ep"]), rmse=med(r["rmse"]), nll=med(r["nll"])) for k, r in rows.items()}
    scan[n]["gp"] = dict(sd_ep=med(sg), rmse=float(np.sqrt(np.mean((mg + Y0 - tests["id"]["F"]) ** 2))))
    scan[n]["share"], scan[n]["upsilon"] = med(pe["ep"] / (pe["ep"] + pe["al"])), med(pe["ups"])
    print(f"{n:5d}  " + "  ".join(f"{scan[n][k]['sd_ep']:.3f} | {scan[n][k]['rmse']:.3f} " for k in ("evidential", "sngp", "ensemble", "gp")) + f"      {scan[n]['share']:.2f}  {scan[n]['upsilon']:.2f}")
slope = {k: float(np.polyfit(np.log(list(scan)), [np.log(scan[n][k]["sd_ep"]) for n in scan], 1)[0]) for k in ("evidential", "sngp", "ensemble", "gp")}
print("slope of log sd_ep against log N:", {k: round(v, 2) for k, v in slope.items()})
results["a5"] = dict(scan={str(k): v for k, v in scan.items()}, slope=slope)

# %% [markdown]
# **Stop and explain.** Which columns behave as a posterior would? If one does not, which result of the notes explains it, and is the evidential *total* variance also wrong?

# %% [markdown] solution
# **Answer.** SNGP, ensemble and exact GP: their epistemic standard deviations fall with slopes of about $-0.45$ in $\log N$, and so do their errors. The evidential one does not fall. It *rises* from 0.03 at $N = 100$ to 0.15 at $N = 1000$ and stays there, while the actual error of the mean falls to 0.03. Results 2 and 3 explain it: the predictive scale is learned from the residuals, and the split of that scale is set by $\lambda$, the starting values and the training time. The share of the epistemic term stays near 0.6 at every $N$. At $N = 100$ the network over-fits, the whole fitted scale is too small, and its epistemic part with it. At large $N$ the epistemic output is a fixed fraction of the **noise**. The total is not wrong: at $N = 3000$ the log score is $-0.24$, against $-0.26$ for the oracle. What is wrong is the name of the part.

# %% [markdown]
# ## A6. The regulariser, the initialisation and the training time
#
# The prediction of Result 4 for $\alpha$ is printed next to the fitted one. Same data ($N = 1000$), three networks per setting: $\lambda \in \{0, 0.001, 0.01, 0.1\}$; and, at $\lambda = 0.001$, a constant added to the raw $\upsilon$ output before the softplus ($-2$, $0$, $+2$), which is a choice of starting value. Snapshots record the epistemic share along the training.

# %%
def run_setting(lam, shift_ups=0.0):
    share_path = []
    snap = lambda t, P: share_path.append([t, med(1 / (1 + nig_heads(linear_out(P, tests["id"]["t"]), shift_ups)[1].detach().numpy()))])
    P = fit_evidential(X, Y, M=3, lam=lam, shift_ups=shift_ups, snapshot=snap, every=300)
    p = evidential_predict(P, tests["id"]["t"], shift_ups)
    e = evaluate(p, tests["id"])
    br = evidential_predict(P, tests["bright"]["t"], shift_ups)
    res = med([np.abs((evidential_predict(P, X, shift_ups)["loc"] - Y0)[m] - Y.numpy()).mean() for m in range(3)])
    return dict(mean_abs_res=res, alpha_star=alpha_star(lam * res) if lam > 0 else None, nll=med(e["nll"]), rmse=med(e["rmse"]), sd_ep=med(e["sd_ep"]), sd_al=med(e["sd_al"]), sd_tot=float(np.sqrt(np.median(p["al"] + p["ep"]))), share=med(1 / (1 + p["ups"])), alpha=med(p["alpha"]),
                auroc_bright=[auroc(p["ep"][m], br["ep"][m]) for m in range(3)], path=share_path)


sweep = {f"lam={lam}": run_setting(lam) for lam in (0.0, 0.001, 0.01, 0.1)}
sweep["lam=0.001, start -2"] = run_setting(0.001, -2.0)
sweep["lam=0.001, start +2"] = run_setting(0.001, 2.0)
print("setting                 nll    rmse   sd_al  sd_ep  sd_total  share  alpha (star)   share during training             AUROC(ep) bright, 3 networks")
for k, r in sweep.items():
    print(f"{k:22s} {r['nll']:6.3f} {r['rmse']:6.3f} {r['sd_al']:7.3f} {r['sd_ep']:6.3f} {r['sd_tot']:7.3f} {r['share']:7.2f} {r['alpha']:5.1f} ({'inf' if r['alpha_star'] is None else round(r['alpha_star'], 1)})   {np.round([q[1] for q in r['path']], 2)}   {np.round(r['auroc_bright'], 2)}")
results["a6"] = sweep

# %% [markdown]
# **Stop and explain.** Compare the columns `nll`, `sd_total` and `sd_ep` across the rows. Which of them would a validation set let you choose?

# %% [markdown] solution
# **Answer.** The log score and the total standard deviation hardly change (0.19 to 0.21 for the total) while the epistemic standard deviation varies by a factor of two and its share from 0.3 to 0.95. Neither a validation log score nor coverage can choose between the rows, because both see only the predictive distribution. The starting value matters as Result 3 says (share 0.50 against 0.32 at the same $\lambda$), and the share rises during training in every row with $\lambda > 0$. In a shared network the conserved quantity of A3 is not exact; the dependence it predicts survives. $\alpha$ agrees with Result 4 where the regulariser is strong enough to act within 1500 steps (5.1 against 5.5 at $\lambda = 0.01$, 2.2 against 2.3 at 0.1). The last column shows that the detection of `bright` is not stable over settings and networks.

# %% [markdown]
# ## Part B. Library: spectral normalisation in torch, and the random-feature layer against an exact GP
#
# 1. `torch.nn.utils.parametrizations.spectral_norm` wraps a layer so that its weight is always divided by a power-iteration estimate of its largest singular value. Apply it to a linear layer holding the matrix below and compare with an exact singular value after 1 and after 50 further iterations (the wrapper already runs some when it is created). Note the difference from `spectral_project`: the library sets the norm **to** 1; the SNGP rule only caps it.
# 2. With the hidden representation of the trained SNGP fixed, the random-feature posterior approximates an exact GP with kernel $\exp(-\lVert h - h'\rVert^2/2\ell^2)$. Compute the latter with scikit-learn (`GaussianProcessRegressor`, `optimizer=None`, `alpha` = the noise variances) and compare posterior standard deviations for $D = 128, 512, 2048$.
# 3. Evaluate the lower bound of Result 5, $\mathbb V[f(x)] \ge 1 - \sum_i k(h(x), h(x_i))^2/\sigma_i^2$, on `bright`: with the actual hidden distances, and with the distances that the guarantee $0.1^3\lVert x - x_i\rVert$ allows.

# %%
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from torch.nn.utils.parametrizations import spectral_norm

torch.manual_seed(5)
mat = un_model["P"][1][0].clone()
layer = torch.nn.Linear(W, W, bias=False)
with torch.no_grad():
    layer.weight.copy_(mat)
layer = spectral_norm(layer, n_power_iterations=1)
layer.train()
sn_err = []
for reps in (1, 49):
    for _ in range(reps):
        layer(torch.zeros(1, W))                                 # each forward pass in training mode does one power iteration
    sn_err.append(float(torch.linalg.matrix_norm(layer.weight.detach(), ord=2)) - 1)
print(f"largest singular value: before {float(torch.linalg.matrix_norm(mat, ord=2)):.3f}; excess over 1 after wrapping and 1 / 50 iterations: {sn_err[0]:.1e} / {sn_err[1]:.1e}")

h_tr = body(sn_model["P"], X)[0].double().numpy()
s2_tr = torch.exp(body(sn_model["P"], X) @ sn_model["P"][N_BODY] + sn_model["P"][N_BODY + 1])[0, :, 0].double().numpy()
h_te = {k: body(sn_model["P"], d["t"])[0].double().numpy() for k, d in tests.items()}
gp = GaussianProcessRegressor(RBF(ELL), alpha=s2_tr, optimizer=None).fit(h_tr, Y.double().numpy())
exact_sd = {k: gp.predict(h, return_std=True)[1] for k, h in h_te.items()}
lib = dict(sn_before=float(torch.linalg.matrix_norm(mat, ord=2)), sn_err=sn_err, exact={k: med(v) for k, v in exact_sd.items()}, rff={})
r6 = np.random.default_rng(6)
for D in (128, 512, 2048):
    Om, bb = r6.standard_normal((W, D)), r6.uniform(0, 2 * np.pi, D)
    ph = lambda h: np.sqrt(2 / D) * np.cos(h @ Om / ELL + bb)
    _, S = laplace_last_layer(ph(h_tr), Y.double().numpy(), s2_tr)
    lib["rff"][str(D)] = {k: med(np.sqrt(np.einsum("ni,ij,nj->n", ph(h), S, ph(h), optimize=True))) for k, h in h_te.items()}
d2_h = ((h_te["bright"][:, None] - h_tr[None]) ** 2).sum(-1)
d2_x = ((tests["bright"]["t"].numpy()[:, None] - X.numpy()[None]) ** 2).sum(-1)
bound_h = 1 - (np.exp(-d2_h / ELL**2) / s2_tr).sum(1)
bound_w = 1 - (np.exp(-(0.1**6) * d2_x / ELL**2) / s2_tr).sum(1)
lib.update(bound_ok=float((bound_h <= exact_sd["bright"] ** 2 + 1e-9).mean()), bound_useful=float((bound_h > 0).mean()), bound_worst_useful=float((bound_w > 0).mean()), exact_far=float(np.median(exact_sd["bright"][bound_h > 0])) if (bound_h > 0).any() else None)
print("median posterior sd, exact GP:", {k: round(v, 3) for k, v in lib["exact"].items()})
for D, v in lib["rff"].items():
    print(f"   random features, D = {D:>4s}:", {k: round(q, 3) for k, q in v.items()})
print(f"lower bound holds at {100 * lib['bound_ok']:.0f} % of the bright points; it is positive at {100 * lib['bound_useful']:.0f} % with the actual hidden distances, at {100 * lib['bound_worst_useful']:.0f} % with the guaranteed ones")
results["lib"] = lib

# %% [markdown]
# **Stop and explain.** (a) With few random features, which test set is misjudged, and in which direction? (b) The guarantee gives nothing here although the method works. What is the status of its distance awareness on this task?

# %% [markdown] solution
# **Answer.** (a) `bright`: with $D = 128$ the standard deviation is 0.79 instead of 0.94. Far from the data the exact kernel is nearly zero, but a finite set of cosines never decorrelates completely, and its error, of order $D^{-1/2}$, lets the data reduce the variance there: the approximation is overconfident exactly where the method is needed. At $D = 2048$ the difference is about 0.01. (b) An observation. The guarantee allows three blocks to shrink distances by $0.1^3$; the measured minimum is about 0.6, so the trained map is far better than its bound. The bound of Result 5 is valid at every point and informative (positive) at a minority of them even with the measured distances, because it uses the sum over all 1000 training points. What can be said is "the hidden distances were measured and preserved on these pairs", which is a check the user has to do on their own data. Note also that the network without spectral normalisation detected `bright` equally well: with three inputs and an isometric first layer, feature collapse did not occur, and this experiment gives no evidence for the normalisation.

# %% [markdown]
# ## Part C. Reproduction: the cubic example
#
# **Claim to reproduce** (Amini et al., the one-dimensional example): trained on $y = x^3 + \varepsilon$ for $|x| \le 4$ with $\lambda = 0.01$, evidential regression reports an epistemic uncertainty that grows outside the training interval; with a weaker regulariser it does not. Setting, following the paper: $\varepsilon$ with standard deviation 3 (the paper writes $\mathcal N(0, 3)$), three ReLU layers of 100 units, Adam with constant learning rate 0.005, 5000 steps, minibatches of 128, labels in their raw units. Assumed here because we did not find it stated: 1000 training points and the default weight initialisation of torch. Four networks per $\lambda$.
#
# Measured for each network and each side: the median epistemic standard deviation on $4 < x \le 6$ and on $-6 \le x < -4$, divided by that on $|x| \le 4$; and the actual rms error there.

# %%
def init_mlp(M, seed, width=100, depth=3):
    g = torch.Generator().manual_seed(seed)
    sizes = [1] + [width] * depth + [4]
    P = []
    for a, b in zip(sizes, sizes[1:]):
        bound = 1 / np.sqrt(a)                                   # the default initialisation of torch.nn.Linear
        P += [(2 * torch.rand(M, a, b, generator=g) - 1) * bound, (2 * torch.rand(M, 1, b, generator=g) - 1) * bound]
    return P


def mlp(P, x):
    h = x
    for i in range(0, len(P), 2):
        h = h @ P[i] + P[i + 1]
        if i < len(P) - 2:
            h = torch.relu(h)
    return h


def cubic_loss(lam):
    def loss(P, x, y):
        g, u, a, b = nig_heads(mlp(P[1:], x))
        return nig_nll(y, g, u, a, b) + lam * (y - g).abs() * (2 * u + a)
    return loss


r7 = np.random.default_rng(7)
xc = r7.uniform(-4, 4, 1000)
yc = xc**3 + 3 * r7.standard_normal(1000)
xg = np.linspace(-6, 6, 241)
zones = {"in": np.abs(xg) <= 4, "right": xg > 4, "left": xg < -4}
Xc, Yc, Xg = (torch.tensor(q, dtype=torch.float32) for q in (xc[:, None], yc, xg[:, None]))
cubic = {}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, lam in zip(axes, (0.001, 0.01, 0.1)):
    P = train([torch.zeros(1)] + init_mlp(4, 70), cubic_loss(lam), Xc, Yc, steps=5000, lr=5e-3, seed=70, cosine=False)
    g, u, a, b = (q.detach().double().numpy() for q in nig_heads(mlp(P[1:], Xg)))
    al_, ep_ = nig_variances(u, a, b)
    sd = np.sqrt(ep_)
    c = dict(sd={k: np.median(sd[:, z], axis=1) for k, z in zones.items()}, rmse={k: np.sqrt(np.mean((g[:, z] - xg[z] ** 3) ** 2, axis=1)) for k, z in zones.items()},
             alpha_in=np.median(a[:, zones["in"]], axis=1), scale_in=np.median(np.sqrt(b * (1 + u) / (u * a))[:, zones["in"]], axis=1))
    c["alpha_star"] = alpha_star(lam * np.abs(yc - np.interp(xc, xg, g.mean(0))).mean())
    c["ratio_left"], c["ratio_right"] = c["sd"]["left"] / c["sd"]["in"], c["sd"]["right"] / c["sd"]["in"]
    c["grows"] = int((c["ratio_left"] > 1).sum() + (c["ratio_right"] > 1).sum())
    cubic[str(lam)] = c
    print(f"lambda = {lam}: ratio left {np.round(c['ratio_left'], 2)}, right {np.round(c['ratio_right'], 2)}: above 1 in {c['grows']} of 8")
    print(f"     epistemic sd inside {np.round(c['sd']['in'], 2)}, left {np.round(c['sd']['left'], 2)}, right {np.round(c['sd']['right'], 2)}")
    print(f"     rms error inside {np.round(c['rmse']['in'], 2)}, left {np.round(c['rmse']['left'], 0)}, right {np.round(c['rmse']['right'], 0)};  inside: alpha - 1 = {np.array2string(c['alpha_in'] - 1, precision=1)} (theory {c['alpha_star'] - 1:.1f}), Student-t scale {np.round(c['scale_in'], 2)}")
    ax.semilogy(xg, sd.T, lw=1)
    ax.axvspan(-4, 4, color="0.93")
    ax.set(title=f"$\\lambda$ = {lam}", xlabel="x")
axes[0].set_ylabel("epistemic standard deviation")
plt.tight_layout()
plt.show()
results["cubic"] = cubic

# %% [markdown]
# **Stop and explain.** Does the claim reproduce? State exactly what you saw and what it does not show.

# %% [markdown] solution
# **Answer.** In part. Reproduced: the dependence on the regulariser. With $\lambda = 0.001$ the epistemic standard deviation falls outside the interval on both sides in all four networks. Not reproduced as a general statement: with the paper's $\lambda = 0.01$ it grows on the left in all four networks and falls on the right in all four. Where it grows, it is between 4 and 6, against an rms error of about 30. With $\lambda = 0.1$ the networks reach $\alpha \to 1$, as Result 4 predicts for $\lambda\bar r > 0.104$, where $\mathbb E[\sigma^2]$ and $\mathbb V[\mu]$ are infinite: the values near 1000 are set by the constant $10^{-6}$ in the code, while the Student-t scale is an ordinary 2.2 to 2.5. The same $\lambda$ was harmless in A6, where the labels have residuals about fifteen times smaller: $\lambda$ multiplies $|y - \gamma|$ and so has the inverse unit of the label. What the experiment does not show: that the published figure is wrong. Initialisation, number of points and seed differ or are not known to us, and the point of the exercise is that such choices decide the outcome.

# %%
save_results(results)
print(f"runtime {time.time() - T_START:.0f} s, processor time {time.process_time():.0f} s")
