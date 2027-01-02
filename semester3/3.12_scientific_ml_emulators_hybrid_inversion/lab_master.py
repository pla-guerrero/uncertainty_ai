# %% [markdown]
# # Lab 3.12 — Hybrid inversion through an emulator
#
# **Practice, 6 h.** Part A, from scratch: an emulator of a spectral forward model with its error covariance; optimal estimation with that covariance added; the non-linear hybrid inversion against inversion with the true model; the log-determinant term; why a plot mean keeps the emulator error; a physics-informed regression and what its residual guarantees. Part B, with libraries: scikit-learn against your emulator, a network ensemble on the same runs, an extrapolation guard, and a better design. Part C: a retrieval trained on simulations and used where the simulator lacks an effect.
#
# The forward model is a **teaching model** built from `uqcourse.spectra`; the priors, the noise level and the design ranges are **assumed values**. It stands in for a radiative-transfer code such as DART. Nothing here was verified with DART or with flight data.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.12` marks it.
#
# The minimum version of the week ends with A3.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.polynomial.chebyshev import chebvander
from scipy import stats
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import qmc

from uqcourse import spectra
from uqcourse.evaluation import coverage
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=4, suppress=True, linewidth=140)
results = {}

# %% [markdown]
# ## The forward model (given)
#
# Eight channels of 1 nm width across the oxygen band, as in Week 2.4. The **state** is $\mathbf x = (r, F, \delta)$: reflectance, fluorescence at 760.7 nm, and a common spectral shift in nm. The solar zenith angle $\theta_s$ is a known **condition**. An input of the forward model is the row $(r, F, \delta, \theta_s)$, and
#
# $$f_i(r, F, \delta, \theta_s) = r\,e_i(\delta, \theta_s, h) + F\,q_i(\delta, h),$$
#
# with $e_i$ the band mean of irradiance over $\pi$ times path transmittance and $q_i$ that of the fluorescence shape times path transmittance. $h$ is the height of the sensor above the target. **The simulator has $h = 0$: it knows nothing of the path.** Part C uses the same code with $h > 0$ as "reality".
#
# To make thousands of reference values affordable, `Simulator` tabulates $e_i$ and $q_i$ once on Chebyshev nodes and evaluates the interpolating polynomial. The error of that table is checked below. Treat every call for *training* as an expensive run.
#
# **Noise.** 100 averaged pixel-frames of the course's camera (Week 1.5), evaluated once at the prior mean and then held fixed, so that any dependence of a covariance on the state comes from the emulator alone.

# %%
CENTRES = np.array([753.0, 756.0, 757.9, 760.0, 760.7, 761.4, 764.0, 775.0])
NAMES = ("r", "F", "delta", "sza")
wl = spectra.grid(749.0, 779.0, 0.002)
TAU_COLUMN = spectra.o2_optical_depth(wl, 1.0, spectra.GAMMA_COLUMN)
TAU_PATH = spectra.o2_optical_depth(wl, 1.0, spectra.GAMMA_SURFACE)
H_F = spectra.fluorescence_shape(wl)


def run_bands(shift, sza, height):
    """e_i and q_i by direct integration over the spectrum: shape (2, 8)."""
    R = np.exp(-0.5 * ((wl[None, :] - CENTRES[:, None] - shift) * 2.354820045) ** 2)
    R /= R.sum(axis=1, keepdims=True)
    T = np.exp(-height / spectra.SCALE_HEIGHT_M * TAU_PATH)
    return np.stack([R @ (1200.0 * np.exp(-spectra.airmass(sza) * TAU_COLUMN) * T) / np.pi, R @ (H_F * T)])


class Simulator:
    """Teaching forward model; X has the columns (r, F, shift, sza), h is a scalar or one height per row."""

    BOX = np.array([[-0.2, 0.2], [15.0, 72.0], [0.0, 90.0]])       # range of (shift, sza, height) of the table
    N = (13, 15, 8)

    def __init__(self):
        x = [np.cos(np.pi * (np.arange(k) + 0.5) / k) for k in self.N]
        phys = [b[0] + (t + 1) / 2 * (b[1] - b[0]) for t, b in zip(x, self.BOX)]
        T = np.array([[[run_bands(d, a, h) for h in phys[2]] for a in phys[1]] for d in phys[0]])
        V = [np.linalg.inv(chebvander(t, k - 1)) for t, k in zip(x, self.N)]
        self.c = np.einsum("ai,bj,ck,ijkuv->abcuv", *V, T, optimize=True)

    def _basis(self, values, axis):
        lo, hi = self.BOX[axis]
        return chebvander((2 * np.asarray(values, float) - lo - hi) / (hi - lo), self.N[axis] - 1)

    def bands(self, shift, sza, h=0.0):
        """e_i and q_i for arrays of shift and sza: shape (n, 2, 8)."""
        A, B = self._basis(shift, 0), self._basis(sza, 1)
        if np.ndim(h) == 0:
            c = np.einsum("c,abcuv->abuv", self._basis([h], 2)[0], self.c)
            return np.einsum("pa,pb,abuv->puv", A, B, c, optimize=True)
        return np.einsum("pa,pb,pc,abcuv->puv", A, B, self._basis(h, 2), self.c, optimize=True)

    def __call__(self, X, h=0.0):
        X = np.atleast_2d(X)
        t = self.bands(X[:, 2], X[:, 3], h)
        return X[:, :1] * t[:, 0] + X[:, 1:2] * t[:, 1]


sim = Simulator()
chk = np.random.default_rng(3120)
table_error = max(np.abs(sim.bands([d], [a], h)[0] / run_bands(d, a, h) - 1).max()
                  for d, a, h in zip(chk.uniform(-0.15, 0.15, 15), chk.uniform(20, 70, 15), chk.uniform(0, 80, 15)))

X_A = np.array([0.40, 1.6, 0.0])                            # ASSUMED prior mean of (r, F, shift) ...
SD_A = np.array([0.08, 0.5, 0.03])                          # ... and prior standard deviations
S_A = np.diag(SD_A**2)
LO = np.array([0.16, 0.0, -0.12, 20.0])                     # design box: 3 to 4 prior sd, and the sun angles of the season
HI = np.array([0.64, 3.2, 0.12, 60.0])
Y_REF = sim(np.append(X_A, 40.0))[0]
SD_E = np.sqrt(150.0 * Y_REF + 16.0) / 300.0 / 10.0         # Week 1.5 camera, 100 pixel-frames
S_E = np.diag(SD_E**2)


def draw_inputs(n, rng):
    """States from the prior, sun angles uniform between 25 and 55 degrees."""
    return np.column_stack([X_A + SD_A * rng.standard_normal((n, 3)), rng.uniform(25.0, 55.0, n)])


def design(n, seed):
    """Latin hypercube of n runs in the design box."""
    return qmc.scale(qmc.LatinHypercube(d=4, seed=seed).random(n), LO, HI)


print(f"largest relative error of the table: {table_error:.1e}")
print("radiances at the prior mean:", Y_REF)
print("noise (100 pixel-frames):   ", SD_E)
results["given"] = dict(table_error=float(table_error), y_ref=Y_REF.tolist(), sd_e=SD_E.tolist())

# %% [markdown]
# ## A1. An emulator with a full output covariance
#
# The eight outputs are strongly related, and for the retrieval their *differences* matter. An emulator per channel would give eight variances and no covariances. The usual construction for radiative-transfer codes compresses the spectra first:
#
# 1. Centre the $n$ training spectra, take the singular value decomposition, keep $q = 6$ principal components: $\mathbf f(\mathbf x) \approx \bar{\mathbf y} + \sum_j z_j(\mathbf x)\,\mathbf b_j$, where $\mathbf b_j$ is the scaled pattern and $z_j$ the score with unit training variance.
# 2. Fit an independent Gaussian process (Week 2.1; squared-exponential kernel, one length-scale per input) to each score. `ScoreGP` is given: it returns mean $m_j$ and variance $v_j$.
# 3. Assemble mean and covariance,
#
# $$\mathbf m(\mathbf x) = \bar{\mathbf y} + \sum_j m_j(\mathbf x)\,\mathbf b_j, \qquad S_\text{em}(\mathbf x) = \sum_j v_j(\mathbf x)\,\mathbf b_j\mathbf b_j^\top + S_\text{tr},$$
#
# with $S_\text{tr}$ the covariance of the training residuals left by the truncation.
#
# **Write** `Emulator.assemble` and `validate`. Validation on 1000 held-out states asks three different questions: the root-mean-square error per channel; the standard deviation of the standardised errors per channel (is the stated variance right?); and the mean of $\mathbf e^\top(S_\epsilon + S_\text{em})^{-1}\mathbf e$ with $\mathbf e$ = emulator error plus a noise draw (is the *covariance* right in the metric the retrieval uses? It should be 8).

# %%
class ScoreGP:
    """Zero-mean GP for one standardised score; amplitude profiled out, length-scales and nugget by marginal likelihood."""

    def __init__(self, U, z, seed=0, nugget_floor=1e-4):
        n, k = U.shape
        D2 = (U[:, None] - U[None]) ** 2

        def nlml(p):
            inv_l2 = np.exp(-2 * p[:-1])
            K0 = np.exp(-0.5 * D2 @ inv_l2)
            L = np.linalg.cholesky(K0 + np.exp(2 * p[-1]) * np.eye(n))
            Ki = cho_solve((L, True), np.eye(n))
            a = Ki @ z
            s2 = z @ a / n
            M = np.outer(a, a) / s2 - Ki
            g = [-0.5 * np.sum(M * K0 * D2[:, :, j]) * inv_l2[j] for j in range(k)] + [-np.trace(M) * np.exp(2 * p[-1])]
            return 0.5 * n * np.log(s2) + np.log(np.diag(L)).sum(), np.array(g)

        rng = np.random.default_rng(seed)
        p0 = np.log(np.r_[np.full(k, 1.5), 1e-3])
        fits = [minimize(nlml, p0 + (rng.normal(0, 0.6, k + 1) if i else 0), jac=True, method="L-BFGS-B",
                         bounds=[(-2.0, 3.0)] * k + [(np.log(nugget_floor), 0.0)]) for i in range(4)]
        best = min(fits, key=lambda o: o.fun)
        self.U, self.ell, self.nugget = U, np.exp(best.x[:-1]), np.exp(best.x[-1])
        K = self.kernel(U, U) + self.nugget**2 * np.eye(n)
        self.L = np.linalg.cholesky(K)
        self.alpha = cho_solve((self.L, True), z)
        self.s2 = float(z @ self.alpha / n)
        self.lml = float(-best.fun - 0.5 * n * (1 + np.log(2 * np.pi)))

    def kernel(self, A, B):
        return np.exp(-0.5 * (((A[:, None] - B[None]) / self.ell) ** 2).sum(-1))

    def predict(self, U):
        k = self.kernel(U, self.U)
        w = solve_triangular(self.L, k.T, lower=True)
        return k @ self.alpha, self.s2 * (1.0 + self.nugget**2 - (w**2).sum(0))

    def posterior_cov(self, U):
        """Posterior covariance matrix of the score between the rows of U."""
        w = solve_triangular(self.L, self.kernel(U, self.U).T, lower=True)
        return self.s2 * (self.kernel(U, U) - w.T @ w)


class Emulator:
    """Principal components of the outputs, one GP per score."""

    def __init__(self, X, Y, q=6, lo=LO, hi=HI):
        self.lo, self.hi, self.mean = lo, hi, Y.mean(0)
        u, d, vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        self.B = (d[:q] / np.sqrt(len(X)))[:, None] * vt[:q]                     # rows b_j
        self.Z = u[:, :q] * np.sqrt(len(X))                                      # scores, unit variance
        rest = Y - self.mean - self.Z @ self.B
        self.S_tr = rest.T @ rest / len(X)
        self.U = self.unit(X)
        self.gps = [ScoreGP(self.U, self.Z[:, j], seed=j) for j in range(q)]

    def unit(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def scores(self, X):
        out = [g.predict(self.unit(X)) for g in self.gps]
        return np.stack([o[0] for o in out], 1), np.stack([o[1] for o in out], 1)

    def assemble(self, m, v):
        """Mean (n, 8) and covariance (n, 8, 8) of the outputs from score means and variances (n, q)."""
        # >>> SOLUTION
        return self.mean + m @ self.B, np.einsum("pj,ja,jb->pab", v, self.B, self.B) + self.S_tr
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END

    def __call__(self, X):
        return self.assemble(*self.scores(X))


def validate(emulator, X_val, Y_val, noise):
    """rmse per channel, sd of standardised errors per channel, mean chi-square with the noise included."""
    # >>> SOLUTION
    m, S = emulator(X_val)
    e = Y_val - m
    z = e / np.sqrt(np.einsum("pii->pi", S))
    en = e + noise
    chi2 = np.einsum("pi,pij,pj->p", en, np.linalg.inv(S + S_E), en)
    return np.sqrt((e**2).mean(0)), np.sqrt((z**2).mean(0)), float(chi2.mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


rng_a = np.random.default_rng(3121)
X_VAL = draw_inputs(1000, rng_a)
Y_VAL = sim(X_VAL)
NOISE_VAL = SD_E * rng_a.standard_normal((1000, 8))
IN, OUT = 4, 2
emus, results["a1"] = {}, {}
print(f"{'runs':>5s} {'seed':>4s} {'rmse out':>9s} {'rmse in':>8s} {'sd z out':>9s} {'sd z in':>8s} {'chi2 (8)':>9s}")
for n in (20, 30, 60):
    rows = []
    for seed in (1, 2, 3):
        X_tr = design(n, seed)
        emus[n, seed] = Emulator(X_tr, sim(X_tr))
        rmse, sdz, chi2 = validate(emus[n, seed], X_VAL, Y_VAL, NOISE_VAL)
        rows.append(dict(rmse=rmse.tolist(), sdz=sdz.tolist(), chi2=chi2))
        print(f"{n:5d} {seed:4d} {rmse[OUT]:9.4f} {rmse[IN]:8.4f} {sdz[OUT]:9.2f} {sdz[IN]:8.2f} {chi2:9.1f}")
    results["a1"][str(n)] = rows
em = emus[30, 1]
S_mid = em(np.append(X_A, 40.0))[1][0]
corr_mid = float(S_mid[IN, OUT] / np.sqrt(S_mid[IN, IN] * S_mid[OUT, OUT]))
spec = np.linalg.svd(em.Z @ em.B, compute_uv=False) ** 2
explained4 = float(spec[:4].sum() / spec.sum())
q4 = Emulator(design(30, 1), sim(design(30, 1)), q=4)
q4.S_tr = 0 * q4.S_tr                                       # four components, truncation ignored
r4, z4, c4 = validate(q4, X_VAL, Y_VAL, NOISE_VAL)
results["a1"]["truncated"] = dict(rmse_in=float(r4[IN]), sdz_in=float(z4[IN]), chi2=c4, unexplained=1 - explained4)
results["a1"]["corr_mid"] = corr_mid
results["a1"]["sd_mid"] = np.sqrt(np.diag(S_mid)).tolist()
print(f"30 runs, seed 1, prior mean: emulator sd {np.sqrt(np.diag(S_mid))}, correlation in-band/continuum {corr_mid:.2f}")
print(f"four components (they leave {1 - explained4:.1e} of the variance) without the truncation term: rmse in-band {r4[IN]:.4f}, sd of z {z4[IN]:.2f}, chi2 {c4:.1f}")

# %% [markdown]
# **Stop and explain.** (a) With 30 runs the in-band channel is emulated to about 0.04 in 59. Is that good? (b) What does the chi-square see that the eight standardised errors do not? (c) What went wrong with four components?

# %% [markdown] solution
# **Answer.** (a) Relative accuracy is the wrong yardstick. The in-band noise of 100 averaged pixel-frames is 0.031, and with 30 runs the in-band emulator error is 0.034 to 0.046 in the three designs: in that channel $S_\text{em}$ is not a small correction to $S_\epsilon$. In the units of the FLD, a relative error that differs between the bands is amplified by about a hundred. (b) The covariances. The retrieval forms differences of channels; an emulator can have eight correct variances and a wrong correlation, and be wrong by a large factor for the difference that carries $F$. With 20 runs the chi-square exceeds 8 in every design: the stated covariance is too optimistic, as Week 2.1 found for sparse designs. (c) The dropped components are an emulator error that no Gaussian process knows about. Without $S_\text{tr}$ the covariance has no variance in those directions and the chi-square is far above 8. Variance explained is not the criterion for the number of components: four components leave only $2\times10^{-6}$ of it, and the chi-square with them is 21 instead of 8.

# %% [markdown]
# ## A2. Optimal estimation with $S_\epsilon + S_\text{em}$, linear case
#
# Linearise at the prior mean with $\theta_s = 40°$: $K$ is the Jacobian of the emulator mean, and $S_\text{em}$ is frozen there. The notes give, with $C = S_\epsilon + S_\text{em}$,
#
# $$\hat S = (K^\top C^{-1}K + S_a^{-1})^{-1}, \qquad G = \hat SK^\top C^{-1},$$
#
# and for **any** gain $G$ the covariance of $\hat{\mathbf x} - \mathbf x$: $\;P(G) = (GK - I)S_a(GK - I)^\top + GCG^\top$.
#
# **Write** `oe_gain` and `error_covariance`. Then compare for $F$: what the naive retrieval states ($C = S_\epsilon$ everywhere), what its error really is, what the optimal retrieval states, and what happens if the off-diagonal elements of $S_\text{em}$ are dropped from the gain. Check by Monte Carlo that the optimal retrieval's stated covariance is its error covariance under this linear model.

# %%
def jacobian(model, X, steps=(0.01, 0.05, 0.003)):
    """Central differences with respect to (r, F, shift): mean (n, 8, 3) and covariance (n, 3, 8, 8) derivatives."""
    K, dC = [], []
    for j, h in enumerate(steps):
        d = np.zeros(4)
        d[j] = h
        (mp, Sp), (mm, Sm) = model(X + d), model(X - d)
        K.append((mp - mm) / (2 * h))
        dC.append((Sp - Sm) / (2 * h))
    return np.stack(K, -1), np.stack(dC, 1)


def oe_gain(K, C):
    """Gain and posterior covariance for measurement covariance C (prior S_A)."""
    # >>> SOLUTION
    S_hat = np.linalg.inv(K.T @ np.linalg.solve(C, K) + np.linalg.inv(S_A))
    return S_hat @ np.linalg.solve(C, K).T, S_hat
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def error_covariance(G, K, C):
    """Covariance of x_hat - x for any gain G if the measurement error really has covariance C."""
    # >>> SOLUTION
    D = G @ K - np.eye(3)
    return D @ S_A @ D.T + G @ C @ G.T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


X_LIN = np.append(X_A, 40.0)[None]
K0 = jacobian(em, X_LIN)[0][0]
S_em0 = em(X_LIN)[1][0]
C0 = S_E + S_em0
G_naive, S_naive = oe_gain(K0, S_E)
G_opt, S_opt = oe_gain(K0, C0)
G_diag, S_diag = oe_gain(K0, S_E + np.diag(np.diag(S_em0)))
sd_F = lambda S: float(np.sqrt(S[1, 1]))
rng_b = np.random.default_rng(3122)
x_mc = SD_A * rng_b.standard_normal((200_000, 3))
y_mc = x_mc @ K0.T + rng_b.standard_normal((200_000, 8)) @ np.linalg.cholesky(C0).T
mc = float(np.std((y_mc @ G_opt.T - x_mc)[:, 1]))
results["a2"] = dict(naive_stated=sd_F(S_naive), naive_true=sd_F(error_covariance(G_naive, K0, C0)), opt_stated=sd_F(S_opt),
                     opt_true=sd_F(error_covariance(G_opt, K0, C0)), opt_mc=mc, diag_stated=sd_F(S_diag),
                     diag_true=sd_F(error_covariance(G_diag, K0, C0)), noise_only_best=sd_F(S_naive),
                     g_naive=G_naive[1].tolist(), g_opt=G_opt[1].tolist(),
                     em_part=float(np.sqrt(G_opt[1] @ S_em0 @ G_opt[1])), noise_part=float(np.sqrt(G_opt[1] @ S_E @ G_opt[1])))
a = results["a2"]
a["naive_coverage"] = float(2 * stats.norm.cdf(1.96 * a["naive_stated"] / a["naive_true"]) - 1)
print("standard deviation of F                 stated   actual")
print(f"naive, C = S_eps                        {a['naive_stated']:.4f}   {a['naive_true']:.4f}   coverage of a stated 95 % interval {a['naive_coverage']:.2f}")
print(f"S_em without its off-diagonal elements  {a['diag_stated']:.4f}   {a['diag_true']:.4f}")
print(f"optimal, C = S_eps + S_em               {a['opt_stated']:.4f}   {a['opt_true']:.4f}   Monte Carlo {a['opt_mc']:.4f}")
print(f"optimal gain: noise part {a['noise_part']:.4f}, emulator part {a['em_part']:.4f}")
print("F-row of the gain, naive  ", G_naive[1])
print("F-row of the gain, optimal", G_opt[1])

# %% [markdown]
# **Stop and explain.** (a) Adding $S_\text{em}$ does two things. Which, and which of them survives if the instrument has only two bands and two unknowns? (b) Why does the inversion with the optimal gain have a larger *noise* error than the naive one, and why is that right?

# %% [markdown] solution
# **Answer.** (a) It changes the statement (the uncertainty now contains the emulator) and it changes the estimate (channels and combinations of channels that the emulator reproduces badly lose weight). With two bands, two unknowns and a flat prior, $G = K^{-1}$ whatever $C$ is: no reweighting is possible, and only the statement changes. (b) The naive gain minimises smoothing plus noise error, so any other gain has a larger sum of these two; here, where smoothing is small, that shows as more noise. The optimal gain accepts it in exchange for passing less emulator error: the sum of all three is what is minimised.

# %% [markdown]
# ## A3. The non-linear hybrid inversion
#
# For a non-linear emulator with a state-dependent covariance the posterior is $p(\mathbf x \mid \mathbf y) \propto p(\mathbf x)\,\mathcal N\big(\mathbf y;\ \mathbf m(\mathbf x), C(\mathbf x)\big)$, hence
#
# $$J(\mathbf x) = \mathbf e^\top C^{-1}\mathbf e + \log\lvert C\rvert + (\mathbf x - \mathbf x_a)^\top S_a^{-1}(\mathbf x - \mathbf x_a), \qquad \mathbf e = \mathbf y - \mathbf m(\mathbf x),\quad C = S_\epsilon + S_\text{em}(\mathbf x) .$$
#
# **Write** the gradient and the expected half-Hessian in `gradient_and_information`:
#
# $$\partial_jJ = -2\,(\partial_j\mathbf m)^\top C^{-1}\mathbf e - \mathbf e^\top C^{-1}(\partial_jC)C^{-1}\mathbf e + \operatorname{tr}\big(C^{-1}\partial_jC\big) + 2\big[S_a^{-1}(\mathbf x - \mathbf x_a)\big]_j,$$
# $$\mathcal I_{jk} = \big[K^\top C^{-1}K + S_a^{-1}\big]_{jk} + \tfrac12\operatorname{tr}\big(C^{-1}\partial_jC\,C^{-1}\partial_kC\big) .$$
#
# The trace terms belong to the log determinant; with `logdet=False` both are dropped. The solver `retrieve` (given) is a damped Fisher scoring for many pixels at once.
#
# The five retrievals compared are: the **true** forward model; the **naive** emulator inversion ($C = S_\epsilon$); the naive estimate with an **honest report**, $\hat S + GS_\text{em}G^\top$; $S_\text{em}$ with **diagonal** only; and the **full** version. All emulator versions with a covariance start from the naive solution; A4 shows why.

# %%
S_A_INV = np.linalg.inv(S_A)
SPARE = np.zeros((8, 8))


def no_cov(model):
    """The same model with S_em set to zero."""
    return lambda X: (model(X)[0], np.broadcast_to(SPARE, (len(X), 8, 8)))


def diag_cov(model):
    def f(X):
        m, S = model(X)
        return m, S * np.eye(8)
    return f


def true_model(X):
    return sim(X), np.broadcast_to(SPARE, (len(X), 8, 8))


def objective(model, Y, x, sza, logdet):
    m, S = model(np.column_stack([x, sza]))
    C, e, dx = S + S_E, Y - m, x - X_A
    J = np.einsum("pi,pi->p", e, np.linalg.solve(C, e[..., None])[..., 0]) + np.einsum("pi,ij,pj->p", dx, S_A_INV, dx)
    return J + (np.linalg.slogdet(C)[1] if logdet else 0.0)


def gradient_and_information(e, K, dC, Ci, dx, logdet):
    """e (n, 8), K (n, 8, 3), dC (n, 3, 8, 8), Ci = C^-1 (n, 8, 8), dx = x - x_a (n, 3).

    Returns the gradient of J (n, 3), the information matrix (n, 3, 3) and t_j = tr(C^-1 dC_j) (n, 3)."""
    # >>> SOLUTION
    w = np.einsum("pij,pj->pi", Ci, e)
    A = np.einsum("pab,pjbc->pjac", Ci, dC)
    t = np.einsum("pjaa->pj", A)
    grad = -2 * np.einsum("pij,pi->pj", K, w) - np.einsum("pi,pjik,pk->pj", w, dC, w) + 2 * dx @ S_A_INV
    info = np.einsum("pia,pij,pjb->pab", K, Ci, K) + S_A_INV
    if logdet:
        grad = grad + t
        info = info + 0.5 * np.einsum("pjab,pkba->pjk", A, A)
    return grad, info, t
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def retrieve(model, Y, sza, logdet=True, start=None, n_iter=8):
    """MAP estimate (n, 3), covariance (n, 3, 3) and a dict with J, t, gain."""
    n = len(Y)
    x = np.tile(X_A, (n, 1)) if start is None else start.copy()
    lam, J = np.full(n, 1e-3), objective(model, Y, x, sza, logdet)

    def local(x):
        X = np.column_stack([x, sza])
        m, S = model(X)
        K, dC = jacobian(model, X)
        Ci = np.linalg.inv(S + S_E)
        return (*gradient_and_information(Y - m, K, dC, Ci, x - X_A, logdet), K, Ci)

    for _ in range(n_iter):
        g, I, *_ = local(x)
        damp = np.einsum("pii->pi", I)[:, :, None] * np.eye(3)
        x_new = x - np.linalg.solve(I + lam[:, None, None] * damp, 0.5 * g[..., None])[..., 0]
        J_new = objective(model, Y, x_new, sza, logdet)
        ok = J_new <= J + 1e-10
        x, J = np.where(ok[:, None], x_new, x), np.where(ok, J_new, J)
        lam = np.where(ok, lam / 5, lam * 10)
    g, I, t, K, Ci = local(x)
    S = np.linalg.inv(I)
    return x, S, dict(J=J, t=t, G=np.einsum("pij,pkj,pkl->pil", S, K, Ci))


def score_F(x, S, F_true):
    """Bias, rmse, mean stated sd and coverage of 95 % intervals for F."""
    e, s = x[:, 1] - F_true, np.sqrt(S[:, 1, 1])
    c = coverage(x[:, 1] - 1.96 * s, x[:, 1] + 1.96 * s, F_true)
    return dict(bias=float(e.mean()), rmse=float(np.sqrt((e**2).mean())), sd=float(np.sqrt((s**2).mean())), cover=c["coverage"])


N_TEST = 800
rng_c = np.random.default_rng(3123)
X_TEST = draw_inputs(N_TEST, rng_c)
Y_TEST = sim(X_TEST) + SD_E * rng_c.standard_normal((N_TEST, 8))
SZA, F_TRUE = X_TEST[:, 3], X_TEST[:, 1]

x_true, S_true, _ = retrieve(true_model, Y_TEST, SZA)
results["a3"] = {"true": score_F(x_true, S_true, F_TRUE)}
show = lambda name, s: print(f"{name:26s} bias {s['bias']:+.4f}  rmse {s['rmse']:.4f}  stated sd {s['sd']:.4f}  coverage {s['cover']:.3f}")
show("true forward model", results["a3"]["true"])
fits = {}
for (n, seed), e_ in emus.items():
    x0, S0, d0 = retrieve(no_cov(e_), Y_TEST, SZA, logdet=False)
    S_em = e_(np.column_stack([x0, SZA]))[1]
    out = {"naive": score_F(x0, S0, F_TRUE),
           "report": score_F(x0, S0 + np.einsum("pia,pab,pjb->pij", d0["G"], S_em, d0["G"]), F_TRUE)}
    x1, S1, _ = retrieve(diag_cov(e_), Y_TEST, SZA, start=x0, n_iter=5)
    out["diagonal"] = score_F(x1, S1, F_TRUE)
    x2, S2, _ = retrieve(e_, Y_TEST, SZA, start=x0, n_iter=5)
    out["full"] = score_F(x2, S2, F_TRUE)
    fits[n, seed] = dict(naive=x0, full=x2, S_full=S2)
    results["a3"][f"{n}_{seed}"] = out
    print(f"--- {n} runs, design {seed}")
    for k, s in out.items():
        show(k, s)
summary = {}
for n in (20, 30, 60):
    summary[str(n)] = {k: {m: float(np.mean([results["a3"][f"{n}_{s}"][k][m] for s in (1, 2, 3)])) for m in ("rmse", "sd", "cover")}
                       for k in ("naive", "report", "diagonal", "full")}
    print(f"mean over three designs of {n} runs: " + "; ".join(f"{k} rmse {v['rmse']:.3f} cov {v['cover']:.2f}" for k, v in summary[str(n)].items()))
results["a3"]["summary"] = summary

# %% [markdown]
# **Stop and explain.** (a) With 30 runs, compare *naive*, *honest report* and *full*: what does each of them get right? (b) The coverage of the full version is not 95 % for every design. Whose failure is that? (c) At 60 runs the emulator term hardly matters. State a rule for when it can be dropped.

# %% [markdown] solution
# **Answer.** (a) The naive inversion gets neither the estimate nor the statement right: it weights channels as if the emulator were exact and its interval is too narrow. The honest report keeps the naive estimate and its error, and states an uncertainty that contains the emulator: the coverage is mostly repaired, the error is not. The full version also re-weights, and its root-mean-square error is smaller in all six designs with 20 or 30 runs (on average 0.081 against 0.179, and 0.053 against 0.062). Keeping only the diagonal of $S_\text{em}$ loses a large part of that gain with 20 runs, because the correlations say which differences of channels can be trusted. (b) The emulator's. The inversion is exact for the covariance it is given, up to the local Gaussian approximation; the covariance comes from a Gaussian process whose hyperparameters were fitted to 20 or 30 points, and the chi-square of A1 already showed that it is too optimistic for the sparse designs. The term is as good as its validation. (c) Compare $\sqrt{\mathbf g_F^\top S_\text{em}\mathbf g_F}$ with the other terms of the budget of $F$, in units of $F$. If it is a fifth of their total, it adds 2 % in quadrature and can be dropped for a single pixel. For a plot mean the other terms shrink and this one does not (A5), so the comparison must be made with the noise of the *product*.

# %% [markdown]
# ## A4. The log determinant
#
# 1. **Expected gradient.** Take the 20-run emulator `emus[20, 1]` and one input inside the box. Draw 200 000 measurements (100 000 antithetic pairs) from $\mathcal N(\mathbf m(\mathbf x), C(\mathbf x))$ and average the gradient of the misfit $\mathbf e^\top C^{-1}\mathbf e$ alone at the true $\mathbf x$. The notes say it is $-\operatorname{tr}(C^{-1}\partial_jC)$ and not zero.
# 2. **Displacement.** Drop the log determinant from the hybrid inversion and compare the change of $\hat{\mathbf x}$ with the prediction $\tfrac12\hat S\,\mathbf t$, $t_j = \operatorname{tr}(C^{-1}\partial_jC)$. Write `predicted_shift`.
# 3. **A case where it matters** (a toy, not the spectrometer): twenty channels with independent errors, $y_i = x + e_i$, standard deviation $\sigma(x) = \sigma_0e^{\beta(x - x_0)}$, $\sigma_0 = 0.5$, $\beta = 0.5$, flat prior. Minimise with and without the log determinant.
# 4. **Starting point.** Start the 30-run hybrid inversion from the prior mean instead of from the naive solution, and count the pixels that end more than 1 away in $F$ from the other run.

# %%
def predicted_shift(S_hat, t):
    """First-order displacement of the minimiser when log|C| is dropped: (n, 3)."""
    # >>> SOLUTION
    return 0.5 * np.einsum("pij,pj->pi", S_hat, t)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


e20 = emus[20, 1]
x_pt = np.array([[0.50, 2.2, 0.03, 50.0]])
m_pt, S_pt = e20(x_pt)
K_pt, dC_pt = jacobian(e20, x_pt)
C_pt = S_pt[0] + S_E
rng_d = np.random.default_rng(3124)
err = rng_d.standard_normal((100_000, 8)) @ np.linalg.cholesky(C_pt).T
err = np.stack([err, -err])                                       # antithetic pairs: the term linear in e averages out exactly
w_pt = np.linalg.solve(C_pt, err.reshape(-1, 8).T).T
grads = np.stack([-2 * w_pt @ K_pt[0][:, j] - np.einsum("pi,ik,pk->p", w_pt, dC_pt[0, j], w_pt) for j in range(3)], 1)
grads = grads.reshape(2, -1, 3).mean(0)
g_mc, g_se = grads.mean(0), grads.std(0) / np.sqrt(len(grads))
t_pt = np.array([np.trace(np.linalg.solve(C_pt, dC_pt[0, j])) for j in range(3)])
print("mean gradient of the misfit at the truth:", g_mc, "+-", g_se)
print("- tr(C^-1 dC):                           ", -t_pt)
results["a4"] = dict(grad_mc=g_mc.tolist(), grad_se=g_se.tolist(), minus_trace=(-t_pt).tolist())

for n in (20, 30):
    xf, Sf = fits[n, 1]["full"], fits[n, 1]["S_full"]
    x_no, S_no, d_no = retrieve(emus[n, 1], Y_TEST, SZA, logdet=False, start=fits[n, 1]["naive"], n_iter=5)
    got, pred = (x_no - xf)[:, 1], predicted_shift(S_no, d_no["t"])[:, 1]
    row = dict(rms_shift=float(np.sqrt((got**2).mean())), corr=float(np.corrcoef(got, pred)[0, 1]), slope=float(got @ pred / (pred @ pred)),
               ratio_to_sd=float(np.sqrt((got**2).mean()) / np.sqrt(Sf[:, 1, 1].mean())), cover=score_F(x_no, S_no, F_TRUE)["cover"],
               same_side=float(np.mean(got * d_no["t"][:, 1] > 0)))
    results["a4"][str(n)] = row
    print(f"{n} runs: dropping log|C| moves F by {row['rms_shift']:.4f} rms ({100 * row['ratio_to_sd']:.1f} % of the posterior sd);"
          f" correlation with the prediction {row['corr']:.3f}, slope {row['slope']:.2f}; coverage {row['cover']:.3f}")

m_ch, sig0, beta = 20, 0.5, 0.5
grid = np.linspace(-1.5, 3.0, 4501)
y_toy = sig0 * rng_d.standard_normal((4000, m_ch))               # truth x = x0 = 0
ybar, s2 = y_toy.mean(1), y_toy.var(1)
quad = m_ch * (s2[:, None] + (ybar[:, None] - grid) ** 2) * np.exp(-2 * beta * grid) / sig0**2
x_mis = grid[np.argmin(quad, axis=1)]
x_ful = grid[np.argmin(quad + 2 * m_ch * beta * grid, axis=1)]
toy_pred = beta * sig0**2 / (1 + 2 * beta**2 * sig0**2)
toy_sd = lambda x: sig0 * np.exp(beta * x) / np.sqrt(m_ch * (1 + 2 * beta**2 * sig0**2 * np.exp(2 * beta * x)))
toy_cov = lambda x: float(np.mean(np.abs(x) < 1.96 * toy_sd(x)))
results["a4"]["toy"] = dict(shift_misfit=float(x_mis.mean()), shift_full=float(x_ful.mean()), predicted=toy_pred, sd=float(toy_sd(0.0)),
                            cover_misfit=toy_cov(x_mis), cover_full=toy_cov(x_ful), at_edge=float(np.mean(x_mis >= grid[-1] - 1e-9)))
t = results["a4"]["toy"]
print(f"toy: mean displacement without log|C| {t['shift_misfit']:+.3f} (predicted {t['predicted']:+.3f}, posterior sd {t['sd']:.3f}), with it {t['shift_full']:+.3f};"
      f" coverage {t['cover_misfit']:.2f} against {t['cover_full']:.2f}")

x_pr, _, d_pr = retrieve(em, Y_TEST, SZA, n_iter=20)
lost = np.abs(x_pr[:, 1] - fits[30, 1]["full"][:, 1]) > 1.0
J_ref = objective(em, Y_TEST, fits[30, 1]["full"], SZA, True)
outside = ((x_pr < LO[:3]) | (x_pr > HI[:3])).any(1)
results["a4"]["start"] = dict(lost=float(lost.mean()), lost_worse=float((d_pr["J"] > J_ref)[lost].mean()) if lost.any() else 1.0,
                              lost_outside=float(outside[lost].mean()) if lost.any() else 1.0)
print(f"started from the prior mean: {100 * lost.mean():.0f} % of the pixels end elsewhere; of these {100 * results['a4']['start']['lost_worse']:.0f} % have a larger J"
      f" and {100 * results['a4']['start']['lost_outside']:.0f} % lie outside the design box")

# %% [markdown]
# **Stop and explain.** (a) In which direction does an inversion without the log determinant move, and why? (b) Why is the effect negligible for the spectrometer and large in the toy? (c) What happens to a solver started far from the solution?

# %% [markdown] solution
# **Answer.** (a) Towards states where the emulator is more uncertain: a large $C$ excuses any misfit, and without $\log\lvert C\rvert$ the excuse is free. (b) The displacement in units of the posterior standard deviation is half the sum over the emulator's components of the relative change of their variance across one posterior standard deviation, at most (notes, Result 2). The spectrometer has six components, and its posterior is narrow compared with the scale on which their variances change: the displacement is 4 % of a posterior standard deviation with 30 runs and 9 % with 20. In the toy twenty channels have independent errors whose variances all grow in the same direction, and each adds its share: the displacement exceeds a standard deviation and the coverage falls to 80 %. Look at the numbers, then include the term anyway: it costs nothing, and the next emulator may have a gap in its design. (c) Most pixels do not arrive. Far from the solution the residuals are many noise standard deviations, and a step towards larger $C$ reduces $J$; the solver leaves the design box, where the emulator is uncertain, and stays there. Every one of these end points has a larger $J$ than the solution found from the naive start: the objective is right and the search failed. Start from the naive solution, and reject a result outside the design box.

# %% [markdown]
# ## A5. A plot mean keeps the emulator error
#
# A plot is a group of pixels with nearly the same state. Forty plots of 64 pixels: within a plot, $r$ scatters by 0.02 and $F$ by 0.10; $\delta$ and $\theta_s$ are common. Each pixel is retrieved by the full hybrid inversion of A3, and the plot mean of $F$ is compared with the true plot mean.
#
# The notes give for the mean over $N$ pixels with a common gain $G$
#
# $$u^2(\bar F) \approx \tfrac1N\,\mathbf g^\top S_\epsilon\,\mathbf g + \mathbf g^\top\bar S_\text{em}\,\mathbf g, \qquad \bar S_\text{em} = \tfrac1{N^2}\sum_{p,q}S_\text{em}(\mathbf x_p, \mathbf x_q) .$$
#
# **Write** `mean_emulator_cov`. `ScoreGP.posterior_cov` returns the posterior covariance of one score between inputs. Treat $S_\text{tr}$ as common to all pixels.

# %%
def mean_emulator_cov(emulator, X):
    """Covariance (8, 8) of the emulator error averaged over the rows of X."""
    # >>> SOLUTION
    U = emulator.unit(X)
    S = emulator.S_tr.copy()
    for g, b in zip(emulator.gps, emulator.B):
        S += g.posterior_cov(U).mean() * np.outer(b, b)
    return S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


N_PLOT, N_PIX = 40, 64
rng_e = np.random.default_rng(3125)
centres = draw_inputs(N_PLOT, rng_e)
X_PL = np.repeat(centres, N_PIX, axis=0)
X_PL[:, 0] += 0.02 * rng_e.standard_normal(len(X_PL))
X_PL[:, 1] += 0.10 * rng_e.standard_normal(len(X_PL))
Y_PL = sim(X_PL) + SD_E * rng_e.standard_normal((len(X_PL), 8))
xp0, _, _ = retrieve(no_cov(em), Y_PL, X_PL[:, 3], logdet=False)
xp, Sp, dp = retrieve(em, Y_PL, X_PL[:, 3], start=xp0, n_iter=4)
err_pl = (xp[:, 1] - X_PL[:, 1]).reshape(N_PLOT, N_PIX)
g_pl = dp["G"][:, 1].reshape(N_PLOT, N_PIX, 8).mean(1)
u_pix = np.sqrt(Sp[:, 1, 1].reshape(N_PLOT, N_PIX).mean(1))
u_indep = u_pix / np.sqrt(N_PIX)
u_noise = np.sqrt(np.einsum("pi,ij,pj->p", g_pl, S_E, g_pl) / N_PIX)
u_em = np.array([np.sqrt(g @ mean_emulator_cov(em, np.column_stack([xp[i * N_PIX:(i + 1) * N_PIX], X_PL[i * N_PIX:(i + 1) * N_PIX, 3]])) @ g)
                 for i, g in enumerate(g_pl)])
u_full = np.sqrt(u_noise**2 + u_em**2)
mean_err = err_pl.mean(1)
cov_of = lambda u: float(np.mean(np.abs(mean_err) < 1.96 * u))
rms = lambda v: float(np.sqrt(np.mean(np.asarray(v) ** 2)))
results["a5"] = dict(rms_error=rms(mean_err), u_independent=rms(u_indep), u_noise=rms(u_noise), u_emulator=rms(u_em), u_full=rms(u_full),
                     cover_independent=cov_of(u_indep), cover_full=cov_of(u_full), u_pixel=rms(u_pix), pixel_rmse=rms(err_pl))
a = results["a5"]
print(f"one pixel: rmse {a['pixel_rmse']:.4f}, stated {a['u_pixel']:.4f}")
print(f"mean of {N_PIX} pixels: rms error {a['rms_error']:.4f}; stated if pixels are treated as independent {a['u_independent']:.4f} (coverage {a['cover_independent']:.2f});"
      f" with the common term {a['u_full']:.4f} (noise {a['u_noise']:.4f}, emulator {a['u_emulator']:.4f}; coverage {a['cover_full']:.2f})")

g_lin = G_opt[1]                                           # one fixed gain: only the averaging differs between the three groups
results["a5"]["groups"] = {}
for name, width in (("same state", 0.0), ("a plot", 1.0), ("prior states, all sun angles", None)):
    pred, got = [], []
    for c in centres:
        if width is None:
            X = draw_inputs(400, rng_e)
        else:
            X = np.repeat(c[None], 400, 0)
            X[:, 0] += 0.02 * width * rng_e.standard_normal(400)
            X[:, 1] += 0.10 * width * rng_e.standard_normal(400)
        got.append(((sim(X) - em(X)[0]) @ g_lin).mean())
        pred.append(np.sqrt(g_lin @ mean_emulator_cov(em, X) @ g_lin))
    results["a5"]["groups"][name] = dict(actual=rms(got), predicted=rms(pred))
    print(f"emulator error of F averaged over 400 pixels, {name:30s} actual {rms(got):.4f}, predicted {rms(pred):.4f}")

# %% [markdown]
# **Stop and explain.** (a) Why does the emulator error not average down over a plot, although the emulator's error is different at every state? (b) It does shrink for the pixels of the whole campaign. Does that help a map of plot means, or a comparison of two treatments? (c) Is the emulator error a systematic or a random effect?

# %% [markdown] solution
# **Answer.** (a) It is a function of the state, evaluated at nearly the same point 64 times. The function is smooth on the scale of the length-scales, which are comparable with the design box, and a plot occupies a tiny part of the box. 64 pixels give one sample of the emulator error. (b) Averaging over the campaign samples many different parts of the function, and positive and negative errors cancel in the grand mean. A map of plot means gets no help: each plot keeps its own value. For two treatments the relevant quantity is the covariance of the error at the two mean states: if they are close, the error is common and cancels in the difference; if stress has moved the state, it does not. $S_\text{em}(\mathbf x_p, \mathbf x_q)$ answers the question for any pair. (c) Neither word fits. The emulator is a fixed function: repeat the retrieval and the same error returns, so for a given state it is systematic. Over states it varies, and the Gaussian process describes that variation by a covariance function. In the effects table of Week 1.6 it is an effect with a correlation structure, here in state space.

# %% [markdown]
# ## A6. What a physics residual guarantees
#
# A network with one hidden layer and **fixed random** hidden weights is linear in its output weights: $u(z) = \sum_j w_j\tanh(a_jz + b_j)$. Attenuation along a path obeys $u'(z) = -\kappa(z)\,u(z)$. A Bayesian physics-informed network takes as data (i) a measurement of $u(0)$, and (ii) the statement "the residual $u' + \kappa u$ is $0 \pm \sigma_f$" at collocation points. With a normal prior on $\mathbf w$ the posterior is the regression of Week 1.9, in closed form.
#
# **Write** `pinn_posterior`. Then look at four cases, with $\kappa_\text{true}(z) = 2 + 1.5\sin(4\pi z)$ on $[0, 1]$, $u(0) = 1$ measured with a standard deviation of 0.01:
#
# | Case | collocation points | $\sigma_f$ | $\kappa$ in the residual |
# |---|---|---|---|
# | base | 40 | 0.01 | true |
# | loose | 40 | 0.3 | true |
# | sparse | 4 | 0.01 | true |
# | wrong physics | 40 | 0.01 | true $-\,0.3$ |

# %%
rng_f = np.random.default_rng(3126)
M = 80
a_j, b_j = rng_f.normal(0, 8, M), rng_f.uniform(-8, 8, M)
phi = lambda z: np.tanh(np.outer(z, a_j) + b_j)
dphi = lambda z: a_j * (1 - np.tanh(np.outer(z, a_j) + b_j) ** 2)
kappa = lambda z: 2.0 + 1.5 * np.sin(4 * np.pi * z)
tau = lambda z: 2.0 * z + 1.5 * (1 - np.cos(4 * np.pi * z)) / (4 * np.pi)
u_true = lambda z: np.exp(-tau(z))
ZG = np.linspace(0, 1, 401)


def pinn_posterior(z_c, kappa_fn, sigma_f, u0, sigma_0=0.01, prior_sd=1.0):
    """Posterior mean and covariance of the output weights given u(0) = u0 +- sigma_0 and residual 0 +- sigma_f at z_c."""
    # >>> SOLUTION
    X = np.vstack([phi(np.array([0.0])) / sigma_0, (dphi(z_c) + kappa_fn(z_c)[:, None] * phi(z_c)) / sigma_f])
    y = np.r_[u0 / sigma_0, np.zeros(len(z_c))]
    V = np.linalg.inv(X.T @ X + np.eye(M) / prior_sd**2)
    return V @ X.T @ y, V
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


u0_obs = 1.0 + 0.01 * rng_f.standard_normal()
cases = dict(base=(40, 0.01, 0.0), loose=(40, 0.3, 0.0), sparse=(4, 0.01, 0.0), wrong=(40, 0.01, -0.3))
results["a6"] = dict(u0_error=float(u0_obs - 1.0))
plt.figure(figsize=(6, 3))
plt.plot(ZG, u_true(ZG), "k", lw=2, label="exact")
for name, (nc, sf, dk) in cases.items():
    z_c, k_used = np.linspace(0, 1, nc), (lambda z, dk=dk: kappa(z) + dk)
    w_m, V = pinn_posterior(z_c, k_used, sf, u0_obs)
    mean, sd = phi(ZG) @ w_m, np.sqrt(np.einsum("pi,ij,pj->p", phi(ZG), V, phi(ZG)))
    R = dphi(ZG) @ w_m + k_used(ZG) * mean                                   # residual of the mean against the equation used
    T = np.exp(-(tau(ZG) + dk * ZG))
    bound = T * (abs(mean[0] - 1.0) + np.concatenate([[0], np.cumsum(0.5 * (np.abs(R / T)[1:] + np.abs(R / T)[:-1]) * np.diff(ZG))]))
    err = np.abs(mean - u_true(ZG))
    results["a6"][name] = dict(err_end=float(err[-1]), sd_end=float(sd[-1]), err_max=float(err.max()), sd_max=float(sd.max()),
                               res_coll=float(np.abs(dphi(z_c) @ w_m + k_used(z_c) * (phi(z_c) @ w_m)).max()), res_max=float(np.abs(R).max()),
                               inside_bound=bool(np.all(err <= bound + 2e-4)), cover=float(np.mean(err < 1.96 * sd)))
    r_ = results["a6"][name]
    print(f"{name:7s} residual at the points {r_['res_coll']:.4f}, anywhere {r_['res_max']:.4f}; error at z = 1 {r_['err_end']:.4f} (sd {r_['sd_end']:.4f}), largest {r_['err_max']:.4f};"
          f" inside 1.96 sd for {100 * r_['cover']:.0f} % of z; error bound of the notes holds: {r_['inside_bound']}")
    plt.plot(ZG, mean, label=name, lw=1)
plt.xlabel("z"); plt.ylabel("u"); plt.legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) Two of the cases have a tiny residual at the collocation points and a large error somewhere. Why, in each? (b) Where does the width of the posterior in the *loose* case come from? (c) What would have revealed the *wrong* case?

# %% [markdown] solution
# **Answer.** (a) *Sparse*: the residual is small at four points and large between them; the bound needs the residual everywhere. The posterior is wide there and says so. *Wrong physics*: the residual is small everywhere, with respect to the wrong equation. The network solves that equation accurately, and the posterior is narrow around its solution. The bound holds for the distance to the solution of the equation used, not to the truth, which is why the last line reports that it fails. (b) From $\sigma_f$, which was assumed. No data determine it here: it is a statement of how much the equation may be violated, a discrepancy term (Week 2.6) whose size is a choice. (c) A measurement of $u$ somewhere else than at $z = 0$. The residual cannot do it, because the residual is computed with the same wrong equation.

# %% [markdown]
# ## Part B — With libraries
#
# ## B1. The same Gaussian process in scikit-learn, and a network ensemble on the same runs
#
# 1. Fit the first score of `em` with `sklearn.gaussian_process.GaussianProcessRegressor` (constant times anisotropic RBF plus white noise) and compare length-scales, log marginal likelihood and predictions. Note how the white-noise level relates to your nugget.
# 2. Fit five networks (`MLPRegressor`, two hidden layers of 32 tanh units, different seeds; Week 3.5) to the six scores on the same 30 runs. Compare error and spread with the Gaussian process, inside the design and at $\theta_s = 65°$ and $70°$, outside it.

# %%
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
g0 = em.gps[0]
# >>> SOLUTION
kern = ConstantKernel(g0.s2, (1e-3, 1e6)) * RBF(g0.ell, (np.exp(-2), np.exp(3))) + WhiteKernel(g0.s2 * g0.nugget**2, (1e-12, 1e2))
sk = GaussianProcessRegressor(kern, optimizer=None, alpha=0.0).fit(em.U, em.Z[:, 0])
sk_free = GaussianProcessRegressor(kern, alpha=0.0, n_restarts_optimizer=0).fit(em.U, em.Z[:, 0])
# === STUB
#| kern = ...      # TODO: constant * RBF(anisotropic) + white noise, started at the hyperparameters of g0
#| sk = ...        # TODO: fitted with optimizer=None, to compare the same model
#| sk_free = ...   # TODO: with its own optimiser
# <<< END
mu_sk, sd_sk = sk.predict(em.unit(X_VAL), return_std=True)
mu_me, v_me = g0.predict(em.unit(X_VAL))
results["b1"] = dict(mean_diff=float(np.abs(mu_sk - mu_me).max()), sd_ratio=float(np.median(sd_sk / np.sqrt(v_me))),
                     lml_mine=g0.lml, lml_sk=float(sk.log_marginal_likelihood_value_), lml_free=float(sk_free.log_marginal_likelihood_value_))
print(f"same hyperparameters: largest difference of the means {results['b1']['mean_diff']:.1e}, median ratio of the sds {results['b1']['sd_ratio']:.4f};"
      f" log marginal likelihood {g0.lml:.3f} (mine), {results['b1']['lml_sk']:.3f} (scikit-learn), {results['b1']['lml_free']:.3f} (its own optimum)")

X30 = design(30, 1)
# >>> SOLUTION
nets = [MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", solver="lbfgs", alpha=1e-4, max_iter=2000, random_state=k).fit(2 * em.U - 1, em.Z) for k in range(5)]
# === STUB
#| nets = ...      # TODO: five MLPRegressor, solver "lbfgs", inputs 2 * em.U - 1, targets em.Z
# <<< END


def ensemble(X):
    P = np.stack([em.mean + m.predict(2 * em.unit(X) - 1) @ em.B for m in nets])
    return P.mean(0), P.std(0, ddof=1)


m_gp, S_gp = em(X_VAL)
m_nn, sd_nn = ensemble(X_VAL)
rmse_ch = lambda m: np.sqrt(((m - Y_VAL) ** 2).mean(0))
results["b1"].update(rmse_gp_in=float(rmse_ch(m_gp)[IN]), rmse_nn_in=float(rmse_ch(m_nn)[IN]),
                     sdz_nn_in=float(np.sqrt((((m_nn - Y_VAL) / sd_nn)[:, IN] ** 2).mean())), outside={})
print(f"in-band rmse inside the design: GP {results['b1']['rmse_gp_in']:.3f}, network ensemble {results['b1']['rmse_nn_in']:.3f} (its standardised errors have sd {results['b1']['sdz_nn_in']:.2f})")

# %% [markdown]
# ## B2. An extrapolation guard
#
# The guard has two parts: the input must lie in the design box, and the emulator's own contribution to $F$, $u_\text{em}(F) = \sqrt{\mathbf g_F^\top S_\text{em}(\mathbf x)\,\mathbf g_F}$, must not exceed the largest value found on held-out states inside the box. **Write** `guard`. Apply it at $\theta_s$ = 55, 65 and 70 degrees.

# %%
def u_em_F(emulator, X, g=G_opt[1]):
    return np.sqrt(np.einsum("i,pij,j->p", g, emulator(X)[1], g))


LIMIT = float(u_em_F(em, X_VAL).max())


def guard(emulator, X, limit=LIMIT):
    """Two boolean arrays: inside the design box, and emulator uncertainty of F within the limit."""
    # >>> SOLUTION
    X = np.atleast_2d(X)
    return ((X >= emulator.lo) & (X <= emulator.hi)).all(1), u_em_F(emulator, X) <= limit
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


print(f"limit on the emulator's contribution to F: {LIMIT:.3f}")
rng_g = np.random.default_rng(3127)
for sza in (55.0, 65.0, 70.0):
    X = draw_inputs(300, rng_g)
    X[:, :3] = np.clip(X[:, :3], LO[:3], HI[:3])
    X[:, 3] = sza
    err_gp, err_nn = (em(X)[0] - sim(X)) @ G_opt[1], (ensemble(X)[0] - sim(X)) @ G_opt[1]
    box, var = guard(em, X)
    row = dict(err_F=rms(err_gp), u_F=rms(u_em_F(em, X)), sdz=rms(err_gp / u_em_F(em, X)), box=float(box.mean()), var=float(var.mean()),
               nn_in=rms((ensemble(X)[0] - sim(X))[:, IN]), nn_sd=rms(ensemble(X)[1][:, IN]))
    results["b1"]["outside"][str(int(sza))] = row
    print(f"sun at {sza:.0f} deg: emulator error of F {row['err_F']:.3f} (stated {row['u_F']:.3f}); passes the box {100 * row['box']:.0f} %, passes the variance limit {100 * row['var']:.0f} %;"
          f" network ensemble, in-band error {row['nn_in']:.2f}, spread {row['nn_sd']:.2f}")
results["b1"]["limit"] = LIMIT

# %% [markdown]
# ## B3. Emulate only what is not known
#
# The model is linear in $r$ and $F$. A radiative-transfer code is linear in its sources too. So two runs at each of 15 designs in $(\delta, \theta_s)$, one with $(r, F) = (0.4, 0)$ and one with $(0.4, 1)$, give $e_i$ and $q_i$, and only these sixteen functions of two variables need an emulator; the combination with $r$ and $F$ is exact. Compare with 30 runs of the black-box design.

# %%
def structured(seed, n_points=15):
    """Emulator of (e_i, q_i) on a 2-D design; returns a function X -> mean (n, 8)."""
    P = qmc.scale(qmc.LatinHypercube(d=2, seed=seed).random(n_points), LO[2:], HI[2:])
    at = lambda r, F: sim(np.column_stack([np.full(n_points, r), np.full(n_points, F), P]))
    # >>> SOLUTION
    y0, y1 = at(0.4, 0.0), at(0.4, 1.0)                     # 2 * n_points runs
    inner = Emulator(P, np.hstack([y0 / 0.4, y1 - y0]), q=6, lo=LO[2:], hi=HI[2:])
    def predict(X):
        t = inner(X[:, 2:])[0]
        return X[:, :1] * t[:, :8] + X[:, 1:2] * t[:, 8:]
    return predict
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


results["b3"] = dict(structured=[], black_box=[])
for seed in (1, 2, 3):
    e_s = (structured(seed)(X_VAL) - Y_VAL) @ G_opt[1]
    e_b = (emus[30, seed](X_VAL)[0] - Y_VAL) @ G_opt[1]
    results["b3"]["structured"].append(rms(e_s)); results["b3"]["black_box"].append(rms(e_b))
    print(f"design {seed}: emulator error of F with 30 runs, black box {rms(e_b):.4f}, structured {rms(e_s):.4f}")

# %% [markdown]
# **Stop and explain.** (a) Which model assumption makes the Gaussian process so much better than the networks here, and when would that reverse? (b) The variance limit lets some inputs at 65° pass. What follows for the guard? (c) Where does the gain of B3 come from, and what does it correspond to in a real radiative-transfer code?

# %% [markdown] solution
# **Answer.** (a) Thirty runs of a smooth function of four variables: the squared-exponential prior states smoothness and lets the data set one length-scale per input, which also tells it that the output is nearly linear in $F$ and $r$. Networks with more than a thousand weights have to learn that from thirty points. With $10^4$ runs, high-dimensional inputs (a leaf-angle distribution, a spectrum, an image) and outputs with sharp structure the balance reverses, and the $n^3$ cost of the Gaussian process becomes the obstacle. The ensemble's spread is of the right order inside the design (standardised errors with a standard deviation of 0.85): its members disagree because the runs do not determine them. At 65° and 70° its error is 1.4 and 2 times its spread. (b) The stated variance is a property of the kernel, and a long length-scale in the sun angle lets it grow slowly outside the box. The variance limit alone is not a guard. The box test is crude and catches every case; use both, and for a design that is not a box test the distance to the nearest run as well. (c) Of four input dimensions two are removed by exact knowledge, and the runs are spent on the two that are not known. In a real code: linearity in the incident radiation and in the emitted fluorescence, separation of the atmosphere from the surface, and the known dependence on solar irradiance. Multiple scattering makes the radiance non-linear in the leaf properties, so that part has to be emulated. Each known structure imposed is worth more than a better kernel.

# %% [markdown]
# ## Part C — Trained on simulations, used in a world with one more effect
#
# "Reality" now has a path of height $h$ between target and sensor, with oxygen in it. The simulator has none.
#
# ## C1. Optimal estimation
#
# Invert measurements made at $h = 0, 10, 30, 50$ m with (i) the **true simulator code** at $h = 0$, so that there is no emulator error at all, and (ii) the 30-run emulator with $S_\text{em}$. With eight channels and three unknowns there are residuals: **write** `residual_chi2`, the minimum of the misfit plus prior term, $J_{\min}$ without the log determinant, which under a right linear model is $\chi^2$ with 8 degrees of freedom. Flag pixels above its 95 % point.

# %%
def residual_chi2(model, Y, x, sza):
    """Misfit plus prior term at x (no log determinant)."""
    # >>> SOLUTION
    return objective(model, Y, x, sza, logdet=False)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


HEIGHTS = (0, 10, 30, 50)
CRIT = stats.chi2.ppf(0.95, 8)
noise_c = Y_TEST - sim(X_TEST)
results["c1"] = {}
for h in HEIGHTS:
    Y_h = sim(X_TEST, float(h)) + noise_c
    x_o, S_o, _ = retrieve(true_model, Y_h, SZA)
    x_i, _, _ = retrieve(no_cov(em), Y_h, SZA, logdet=False)
    x_e, S_e_, _ = retrieve(em, Y_h, SZA, start=x_i, n_iter=5)
    row = dict(true_code=score_F(x_o, S_o, F_TRUE), emulator=score_F(x_e, S_e_, F_TRUE),
               flag_true=float(np.mean(residual_chi2(true_model, Y_h, x_o, SZA) > CRIT)),
               flag_em20=float(np.mean(residual_chi2(e20, Y_h, retrieve(e20, Y_h, SZA, start=retrieve(no_cov(e20), Y_h, SZA, logdet=False)[0], n_iter=5)[0], SZA) > CRIT)),
               flag_em=float(np.mean(residual_chi2(em, Y_h, x_e, SZA) > CRIT)))
    results["c1"][str(h)] = row
    print(f"h = {h:2d} m")
    show("  simulator code", row["true_code"]); show("  emulator with S_em", row["emulator"])
    print(f"   flagged by the residual test: simulator code {100 * row['flag_true']:.0f} %, 30-run emulator {100 * row['flag_em']:.0f} %, 20-run emulator {100 * row['flag_em20']:.0f} %")

# %% [markdown]
# The notes (Result 6) say that in the linear case $J_{\min}$ is a non-central $\chi^2_8$ with non-centrality $\boldsymbol\Delta^\top M^{-1}\boldsymbol\Delta$, where $\boldsymbol\Delta$ is the missing effect in the spectrum and $M = KS_aK^\top + S_\epsilon + S_\text{em}$. The cell evaluates it at the prior mean for $h = 30$ m, next to the frequencies just found.

# %%
DELTA = (sim(X_LIN, 30.0) - sim(X_LIN))[0]
results["c1"]["linear"] = {}
for name, e_ in (("simulator code", None), ("30-run emulator", em), ("20-run emulator", e20)):
    M = K0 @ S_A @ K0.T + S_E + (0 if e_ is None else e_(X_LIN)[1][0])
    nc = float(DELTA @ np.linalg.solve(M, DELTA))
    power = float(stats.ncx2.sf(CRIT, 8, nc))
    results["c1"]["linear"][name] = dict(nc=nc, power=power)
    print(f"{name:16s} non-centrality {nc:5.1f}, expected share flagged {power:.2f}")
print("bias of F predicted by G * Delta, simulator code:", float(G_naive[1] @ DELTA))
results["c1"]["linear_bias"] = float(G_naive[1] @ DELTA)

# %% [markdown]
# ## C2. A network trained on simulations
#
# A mean–variance network (Week 3.1) is trained to return $F$ from the eight radiances and the sun angle, in three versions:
#
# - **plain**: simulations at $h = 0$;
# - **randomised**: $h$ drawn from $U(0, 60)$ m in every simulation and not shown to the network (domain randomisation; the latent variable of Week 2.6);
# - **informed**: the same simulations, with $h$ as a further input, as the flight controller would supply it.
#
# The training loop is given. **Write** the loss. Test at $h = 0, 10, 30, 50$ m and at 80 m, outside the training range.

# %%
def gaussian_nll(mu, s, target):
    """Mean of 0.5 s + 0.5 (target - mu)^2 exp(-s), s = log variance."""
    # >>> SOLUTION
    return (0.5 * s + 0.5 * (target - mu) ** 2 * torch.exp(-s)).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def train_network(version, n=20_000, epochs=50, seed=0):
    rng = np.random.default_rng(31280 + seed)
    X = draw_inputs(n, rng)
    h = np.zeros(n) if version == "plain" else rng.uniform(0, 60, n)
    Y = sim(X, h) + SD_E * rng.standard_normal((n, 8))
    mu, (w, V) = Y.mean(0), np.linalg.eigh(np.cov(Y.T))

    def features(Y, sza, h):
        cols = [(Y - mu) @ V / np.sqrt(w), Y / Y[:, [OUT]], (sza[:, None] - 40) / 9]      # whitened radiances, ratios, sun angle
        if version == "informed":
            cols.append((h[:, None] - 30) / 17)
        return np.hstack(cols)

    raw = features(Y, X[:, 3], h)
    shift, scale = raw.mean(0), raw.std(0) + 1e-12
    tensor = lambda *a: torch.tensor((features(*a) - shift) / scale, dtype=torch.float32)
    A, target = tensor(Y, X[:, 3], h), torch.tensor((X[:, 1] - X_A[1]) / SD_A[1], dtype=torch.float32)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    steps = n // 512
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=epochs * steps)
    for _ in range(epochs):
        for idx in torch.randperm(n)[:steps * 512].reshape(steps, 512):
            out = net(A[idx])
            loss = gaussian_nll(out[:, 0], out[:, 1], target[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    def predict(Y, sza, h):
        with torch.no_grad():
            out = net(tensor(Y, sza, h)).double().numpy()
        return X_A[1] + SD_A[1] * out[:, 0], SD_A[1] * np.exp(0.5 * out[:, 1])
    return predict


results["c2"] = {}
for version in ("plain", "randomised", "informed"):
    predict = train_network(version)
    results["c2"][version] = {}
    for h in (*HEIGHTS, 80):
        m, s = predict(sim(X_TEST, float(h)) + noise_c, SZA, np.full(N_TEST, float(h)))
        S = np.zeros((N_TEST, 3, 3)); S[:, 1, 1] = s**2
        x = np.zeros((N_TEST, 3)); x[:, 1] = m
        results["c2"][version][str(h)] = score_F(x, S, F_TRUE)
        show(f"{version}, h = {h} m", results["c2"][version][str(h)])

# %% [markdown]
# **Stop and explain.** (a) The plain network is perfectly calibrated on its own test set. What was tested? (b) Which inversion has a chance of noticing the missing path, and what does the emulator covariance do to that chance? (c) Compare the randomised and the informed network. When is each the right remedy? (d) What do all versions say at 80 m?

# %% [markdown] solution
# **Answer.** (a) The inversion of the simulator. Training and test cases come from the same program; nothing about the world entered (Week 2.6, section 6). (b) The one with residuals. Optimal estimation compares the measured spectrum with the best the simulator can do; five directions of the eight-channel space are free to disagree, and at 30 m 52 % of the pixels are flagged when the simulator itself is used. With the emulator term fewer are (44 %), and with the 20-run emulator only 15 %: $S_\text{em}$ allows misfit in the directions in which the emulator is uncertain, and a missing effect hides there. A better emulator therefore buys not only precision but also the power to detect that the *simulator* is wrong. Even so, at 10 m the bias is 1.8 times the stated standard deviation and 90 % of the pixels pass. The network returns a number and a width and has no residual to inspect; it would need a separate test of its input (Week 3.7). (c) Randomising the height makes the network honest about its ignorance: it weights the channels so that the path matters less and states a larger uncertainty, 0.066 instead of 0.039. Its coverage is right on average over the simulated heights; at a single height a bias remains ($+0.040$ at 0 m, $-0.020$ at 50 m), and that bias is common to the whole flight. Informing it removes the cause and recovers the precision of the plain network at home (0.041). Inform when the quantity is known in flight, randomise when it is not, and measure on a reference when neither is good enough. Both remedies require knowing that the effect exists. (d) The plain network is wrong by 0.43 with a stated 0.041. The randomised one has a bias of $-0.055$ and covers 88 %. The informed one still covers 93 %: the effect of the path is smooth and nearly linear in $h$, and this extrapolation happens to be benign. None of the three announces that 80 m is outside its training range, and the stated widths hardly change. The training range is part of the product's specification and has to be checked separately.

# %%
save_results(results)
