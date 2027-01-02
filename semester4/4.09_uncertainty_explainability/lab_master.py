# %% [markdown]
# # Lab 4.9 — Uncertainty of an explanation, and explanation of an uncertainty
#
# **Practice, 6.5 h.** Part A, all from scratch on the case study. *Uncertainty of an explanation:* the sampling covariance of KernelSHAP against its formula, interval coverage (A1); background, model posterior and training data as further sources, and a conformal band (A2). *Explanation of an uncertainty:* shares of a measurement variance, checked against the Sobol analysis (A3); shares of an epistemic variance from the covariance of attributions (A4); how far the methods disagree, with error bars (A5). Part B: a per-pixel map of the effect that dominates $u(F)$, from calibration, reference and flight frames.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.9` marks it.
#
# **Suggested time:** A1 1.5 h, A2 1 h, A3 1 h, A4 and A5 1.5 h, Part B 1.5 h. Minimum viable week: A1 up to its first printed table.
#
# **Everything in Part A is synthetic.** The ten-input retrieval is the simulation of Week 2.3 (teaching model of the oxygen band, assumed input distributions). The learned correction of A2, A4 and A5 is trained on data from a stated formula. No number was verified on real data.

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # the machine is shared: one thread
from itertools import combinations
from math import comb, factorial

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtri
from scipy.stats import qmc, rankdata

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

rng = np.random.default_rng(409)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## Given: the retrieval of Week 2.3
#
# `retrieval_error(X)` returns $\hat F - F$ for rows of ten independent inputs: common and differential calibration error, filter centre (pm), angle of incidence (degrees), time since the last depth update (min), height error (m), shaded fraction, reflectance, and noise in the two bands. It is copied from Lab 2.3; distributions and labels (assumed, illustrative) are explained there.

# %%
SCENE = Scene()
L_IN0, L_OUT0 = SCENE.radiances()
D0, SZA0, H0 = SCENE.depth, 30.0, 30.0
WL = spectra.grid()
E_SUN = spectra.irradiance(WL, SZA0)
_c = np.arange(759.9, 761.5001, 0.004)
DEPTH = CubicSpline(_c, [spectra.band_depth(WL, E_SUN, centre_in=c) for c in _c])
DEPTH_NOMINAL = float(DEPTH(spectra.IN_CENTRE))
DRIFT = -0.15 * float((spectra.band_depth(WL, spectra.irradiance(WL, SZA0 + 0.5)) - spectra.band_depth(WL, spectra.irradiance(WL, SZA0 - 0.5))) / D0)
_R, _T = spectra.gaussian_response(WL, spectra.IN_CENTRE), spectra.transmittance_path(WL, H0)
KAPPA_R = float(-np.log(spectra.band_mean(WL, E_SUN * _T, _R) / spectra.band_mean(WL, E_SUN, _R)) / H0)
KAPPA_F = float(-np.log(spectra.band_mean(WL, _T, _R)) / H0)

NAMES = ["eps_c", "eps_d", "dlam_pm", "theta_deg", "t_min", "dh", "shade", "r", "n_in", "n_out"]
K = len(NAMES)
BOUNDS = np.array([[0, 0.02], [0, 0.0015], [0, 2.0], [-0.5, 0.5], [-1, 1], [0, 5.0], [0, 0.2], [0.2, 0.6],
                   [0, 5e-4 * L_IN0], [0, 5e-4 * L_OUT0]], float)        # (mean, sd) if normal, (lower, upper) if uniform
NORMAL = np.array([1, 1, 1, 0, 0, 1, 0, 0, 1, 1], bool)
MEAN = np.where(NORMAL, BOUNDS[:, 0], BOUNDS.mean(axis=1))
SD = np.where(NORMAL, BOUNDS[:, 1], (BOUNDS[:, 1] - BOUNDS[:, 0]) / np.sqrt(12))

def to_inputs(U):
    """Unit cube (N, 10) to the inputs, through the inverse distribution functions."""
    U = np.clip(U, 1e-12, 1 - 1e-12)
    return np.where(NORMAL, BOUNDS[:, 0] + BOUNDS[:, 1] * ndtri(U), BOUNDS[:, 0] + (BOUNDS[:, 1] - BOUNDS[:, 0]) * U)

def retrieval_error(X):
    eps_c, eps_d, dlam, theta, t, dh, shade, r, n_in, n_out = np.asarray(X, float).T
    F, q, delta = SCENE.F, 0.15, 0.035
    centre = spectra.shifted_centre(spectra.IN_CENTRE + 1e-3 * dlam, theta, 2.0)
    d = D0 * DEPTH(centre) / DEPTH_NOMINAL * (1 + DRIFT * t)
    c, sun = r * SCENE.E_out / np.pi, 1 - shade
    L_out = c * (sun * (1 - q) + q) + F
    L_in = c * (sun * (1 - q) * (d - q * delta) + q * (d + (1 - q) * delta)) * np.exp(-KAPPA_R * (H0 + dh)) + F * np.exp(-KAPPA_F * (H0 + dh))
    t_r, t_F = np.exp(-KAPPA_R * H0), np.exp(-KAPPA_F * H0)
    return (L_in * (1 + eps_c + eps_d / 2) + n_in - D0 * t_r * (L_out * (1 + eps_c - eps_d / 2) + n_out)) / (t_F - D0 * t_r) - F

print("error with every input at zero and r = 0.4:", round(float(retrieval_error(np.array([[0, 0, 0, 0, 0, 0, 0, 0.4, 0, 0.0]]))[0]), 12))

# %% [markdown]
# ## A1. KernelSHAP is an estimator: its covariance
#
# The explained case is one plot, `X_CASE`, whose retrieval error is to be attributed to the ten inputs. The game is the marginal one of Week 4.1: $v(S)$ is the mean of the model with the inputs in $S$ set to the case and the others taken from a background sample, minus the background mean.
#
# Code a coalition as $z \in \{0,1\}^k$. Write:
#
# 1. `coalition_table`: all $2^k$ values of $v$, by enumeration. This is affordable here ($1024 \times 256$ runs) and gives the truth that an application does not have.
# 2. `shapley_exact`: the Shapley values from the table (formula (1) of Week 4.1).
# 3. `kernel_shap`: for sampled rows $z_1, \dots, z_M$ and values $v(z_m)$, the minimiser of $\sum_m (v(z_m) - z_m^\top\phi)^2$ subject to $\sum_i\phi_i = \Delta$. Use the elimination of the notes, section 3: $\phi = \tfrac{\Delta}{k}\mathbf 1 + \eta$ with $\eta \perp \mathbf 1$, a regression of $v - |z|\Delta/k$ on $Pz$, $P = I - \mathbf 1\mathbf 1^\top/k$.
# 4. `theory_covariance`: $M\,\mathrm{Cov}(\hat\phi) \to 4h^2\,\mathbb E\big[r(z)^2\,Pz\,z^\top P\big]$ with $h = \sum_{j=1}^{k-1}1/j$ and $r(z) = v(z) - z^\top\phi$, from the table.
#
# Coalitions are drawn from $p(z) \propto 1/\big[\tbinom k{|z|}|z|(k - |z|)\big]$, $0 < |z| < k$.

# %%
X_CASE = np.array([0.02, 0.0015, 2.0, 0.40, 0.5, 5.0, 0.15, 0.55, 0.02, -0.05])
BACKGROUND = to_inputs(qmc.Sobol(K, seed=1).random_base2(8))

def all_coalitions(k):
    """(2^k, k) array; row number m holds the binary digits of m, input 0 being the lowest digit."""
    return ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(bool)

def coalition_table(model, x, background):
    """v(S) for all coalitions, in the order of all_coalitions."""
    # >>> SOLUTION
    Z = all_coalitions(len(x))
    hybrids = np.where(Z[:, None, :], x, background[None])               # (2^k, n_background, k)
    y = model(hybrids.reshape(-1, len(x))).reshape(len(Z), -1).mean(axis=1)
    return y - y[0]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def shapley_exact(v):
    """Shapley values from a table of 2^k coalition values (last axis may be extra outputs)."""
    # >>> SOLUTION
    k = int(np.log2(len(v)))
    size = all_coalitions(k).sum(axis=1)
    w = np.array([factorial(s) * factorial(k - s - 1) / factorial(k) if s < k else 0.0 for s in range(k + 1)])
    idx = np.arange(2**k)
    out = []
    for i in range(k):
        without = idx[(idx >> i) & 1 == 0]
        out.append(np.tensordot(w[size[without]], v[without + 2**i] - v[without], axes=1))
    return np.array(out)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def coalition_probabilities(k):
    """Probability of every coalition under the Shapley kernel; zero for the empty and the full one."""
    s = all_coalitions(k).sum(axis=1)
    p = np.array([0.0 if t in (0, k) else 1 / (comb(k, t) * t * (k - t)) for t in range(k + 1)])[s]
    return p / p.sum()

def kernel_shap(Z, v, total):
    """Constrained least squares for a batch: Z (..., M, k), v (..., M). Returns (phi, A_inverse, residuals)."""
    # >>> SOLUTION
    k = Z.shape[-1]
    W = Z - Z.mean(axis=-1, keepdims=True)                               # rows P z
    w = v - Z.sum(axis=-1) * total / k
    A = np.einsum("...mi,...mj->...ij", W, W) + np.ones((k, k)) / k      # the added term acts on the direction 1 only
    b = np.einsum("...mi,...m->...i", W, w)
    A_inv = np.linalg.inv(A)
    phi = total / k + np.einsum("...ij,...j->...i", A_inv, b)
    return phi, A_inv, v - np.einsum("...mi,...i->...m", Z, phi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def theory_covariance(v, phi):
    """Limit of M * Cov(phi_hat) for independent coalitions."""
    # >>> SOLUTION
    k = len(phi)
    Z, p = all_coalitions(k).astype(float), coalition_probabilities(k)
    W, r = Z - Z.mean(axis=1, keepdims=True), v - Z @ phi
    h = np.sum(1 / np.arange(1, k))
    return 4 * h**2 * np.einsum("m,mi,mj->ij", p * r**2, W, W)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

V_TAB = coalition_table(retrieval_error, X_CASE, BACKGROUND)
PHI = shapley_exact(V_TAB)
TOTAL = float(V_TAB[-1])
Z_ALL, P_Z = all_coalitions(K).astype(float), coalition_probabilities(K)
# the population version of the constrained regression returns the Shapley values exactly (notes, Result 1)
h = float(np.sum(1 / np.arange(1, K)))
phi_population = TOTAL / K + 2 * h * (Z_ALL - Z_ALL.mean(axis=1, keepdims=True)).T @ (P_Z * V_TAB)
SE1 = np.sqrt(np.diag(theory_covariance(V_TAB, PHI)))                   # standard error for M = 1
print(f"total {TOTAL:.4f}; sum of phi {PHI.sum():.4f}; largest difference from the population regression {np.abs(phi_population - PHI).max():.1e}")
for n, p_, s in zip(NAMES, PHI, SE1):
    print(f"{n:10s} phi {p_:8.4f}   standard error at M = 256: {s / 16:.4f}")

# %% [markdown]
# Now the sampling experiment: 2000 repetitions of the whole explanation at several $M$, with three estimators.
#
# - *regression*: `kernel_shap`.
# - *known matrix*: $\tilde\phi = \tfrac\Delta k\mathbf 1 + 2hP\,\tfrac1M\sum_m z_mv(z_m)$, which is unbiased.
# - *paired*: `kernel_shap` with $M/2$ independent coalitions and their complements.

# %%
def draw(M, reps, paired=False):
    """Indices of sampled coalitions, shape (reps, M)."""
    if not paired:
        return rng.choice(2**K, size=(reps, M), p=P_Z)
    half = rng.choice(2**K, size=(reps, M // 2), p=P_Z)
    return np.concatenate([half, 2**K - 1 - half], axis=1)               # the complement flips every digit

def known_matrix(idx):
    Z = Z_ALL[idx]
    b = np.einsum("rmi,rm->ri", Z, V_TAB[idx]) / idx.shape[1]
    return TOTAL / K + 2 * h * (b - b.mean(axis=1, keepdims=True))

REPS = 2000
a1 = dict(phi=PHI, total=TOTAL, se_M1=SE1, population_gap=float(np.abs(phi_population - PHI).max()), h=h, runs_exact=2**K * len(BACKGROUND), M={})
print(f"{'M':>6s}{'rms error: regression':>24s}{'formula':>10s}{'known matrix':>14s}{'paired':>10s}   coverage of 95 % intervals: sandwich, homoscedastic")
for M in (64, 128, 256, 1024):
    idx = draw(M, REPS)
    phi, A_inv, res = kernel_shap(Z_ALL[idx], V_TAB[idx], TOTAL)
    W = Z_ALL[idx] - Z_ALL[idx].mean(axis=2, keepdims=True)
    G = np.einsum("rij,rmj->rmi", A_inv, W)
    dof = M / (M - (K - 1))
    se_sand = np.sqrt(dof * np.einsum("rmi,rm->ri", G**2, res**2))       # plug-in version of the formula, from one run only
    se_homo = np.sqrt(np.einsum("rii->ri", A_inv - 1 / K) * (res**2).sum(axis=1, keepdims=True) / (M - K + 1))
    rms = lambda e: float(np.sqrt(np.mean(e**2)))
    cov = lambda se: np.mean(np.abs(phi - PHI) < 1.96 * se, axis=0)
    pair, *_ = kernel_shap(Z_ALL[idx2 := draw(M, REPS, True)], V_TAB[idx2], TOTAL)
    a1["M"][str(M)] = dict(rms=rms(phi - PHI), theory=float(np.sqrt(np.mean(SE1**2) / M)), known=rms(known_matrix(idx) - PHI), paired=rms(pair - PHI),
                           sd_per_input=phi.std(axis=0), bias_max=float(np.abs(phi.mean(axis=0) - PHI).max()),
                           cov_sandwich=float(cov(se_sand).mean()), cov_homo=float(cov(se_homo).mean()),
                           cov_sandwich_per=cov(se_sand), cov_homo_per=cov(se_homo))
    e = a1["M"][str(M)]
    print(f"{M:6d}{e['rms']:24.5f}{e['theory']:10.5f}{e['known']:14.5f}{e['paired']:10.5f}   {e['cov_sandwich']:.3f} {e['cov_homo']:.3f}   per input, homoscedastic: {np.array(e['cov_homo_per']).round(2)}")
results["a1"] = a1

# %% [markdown]
# **Stop and explain.** (i) The formula contains the residual $r(z)$, not $v(z)$. For which games is KernelSHAP exact after a handful of coalitions? (ii) Why is the known-matrix estimator, which is unbiased, so much worse here? (iii) Explain the paired column from the kind of interactions in the retrieval. (iv) The homoscedastic interval assumes one residual variance for all coalitions. For which input does it fail, and why? (v) What is *not* in these standard errors?

# %% [markdown] solution
# **Answer.** (i) For additive games: $r = 0$ for every coalition, and any $M$ that determines the regression returns the exact values. The sampling error measures the interactions in the game, not its size.
#
# (ii) Its summand is $z\,v(z)$, whose scatter contains the additive part $z\,z^\top\phi$. The regression estimates the matrix $\overline{zz^\top}$ from the same coalitions, and the scatter of the additive part cancels. The price is a small bias that vanishes as $M$ grows; in the experiment it is below 0.0003 at every $M$.
#
# (iii) Interactions of two inputs give a residual that is the same for a coalition and its complement (notes, Result 3), and it cancels in the pair. The retrieval is dominated by products of reflectance with one error each; what is left for the paired estimator are the interactions of three and more inputs, such as reflectance × calibration × shade. They are weak. At $M = 64$ some designs of 32 pairs are nearly singular, which is why the gain is smaller there.
#
# (iv) For reflectance (coverage 0.80 to 0.82 at every $M$), and a little for the differential error. Reflectance multiplies every other error, so the residual is large in particular coalitions, those where the presence of $r$ matters most, and the average residual variance is too small for its coefficient. The sandwich form weights each residual with its own row.
#
# (v) The background sample (A2), the model, the data it was trained on, and whether the marginal game is the one the reader has in mind. The interval is a statement about what the same game would give if all coalitions were enumerated.

# %% [markdown]
# ## A2. Other sources: background, model posterior, data
#
# **Background.** The exact $\phi$ for a background of $n_b$ rows is the average of the exact $\phi$ for each row, so its standard error is $s_b/\sqrt{n_b}$ with $s_b$ the standard deviation between rows. Compute the one-row attributions from the table without the averaging.

# %%
def one_row_attributions(model, x, background):
    """Exact Shapley values against each background row separately: (n_background, k)."""
    Z = all_coalitions(len(x))
    hybrids = np.where(Z[:, None, :], x, background[None])
    return shapley_exact(model(hybrids.reshape(-1, len(x))).reshape(len(Z), -1)).T

big = to_inputs(rng.random((512, K)))                                     # independent draws
phi_rows = one_row_attributions(retrieval_error, X_CASE, big)
s_b = phi_rows.std(axis=0, ddof=1)
main = int(np.argmax(np.abs(PHI)))
a2 = dict(s_background=s_b, main=NAMES[main], se_background_32=float(s_b[main] / np.sqrt(32)), se_background_256=float(s_b[main] / 16),
          se_coalitions_256=float(SE1[main] / 16), se_background_mean_32=float(np.sqrt(np.mean(s_b**2) / 32)))
print(f"input with the largest attribution: {NAMES[main]}, phi = {PHI[main]:.4f}")
print(f"  standard error from 256 coalitions {a2['se_coalitions_256']:.4f}; from a background of 32 rows {a2['se_background_32']:.4f}, of 256 rows {a2['se_background_256']:.4f}")
print("  standard deviation between background rows, per input:", s_b)

# %% [markdown]
# **A learned correction.** From here on the explained model is *learned*: it predicts the retrieval error from five plot variables, and it has parameters with a posterior. The data come from a stated formula (a teaching model with the gains of Weeks 1.7 and 1.8, all proportional to reflectance):
#
# $$y = \frac r{0.4}\big(-1.09\,a + 1.136\,f + 0.082\,t\big) + \sigma(x)\,\varepsilon, \qquad \sigma^2(x) = \Big(0.10\,\frac r{0.4}\Big)^2 + (1.5f)^2,$$
#
# with $r \sim \mathcal U(0.2, 0.6)$ reflectance, $f \sim \mathcal U(0, 0.2)$ shaded fraction, $a = \theta^2 \sim \mathcal U(0, 0.25)$ squared field angle, $t \sim \mathcal U(-1, 1)$ minutes and $w \sim \mathcal U(0, 1)$ wind, which has no effect. The noise law is **assumed**. Inputs are scaled to $(-1, 1)$.
#
# The model is a Bayesian linear regression on all quadratic features (21 parameters); it contains the truth. The noise law is estimated from the residuals of a first fit, then the posterior is that of Week 1.9 with known noise.
#
# An attribution of a model that is linear in its parameters is linear in them: $\phi(x; \mathbf w) = \Phi(x)\,\mathbf w$, where column $j$ of the $5 \times 21$ matrix $\Phi(x)$ holds the Shapley values of feature $j$ alone. So the posterior of the *explanation* is available in closed form. Write `attribution_matrix` and `attribution_posterior`.

# %%
VARS = ["r", "shade", "angle2", "t", "wind"]
LO, HI = np.array([0.2, 0, 0, -1, 0.0]), np.array([0.6, 0.2, 0.25, 1, 1.0])
KM = 5
PAIRS = [(i, j) for i in range(KM) for j in range(i, KM)]

def natural(z):
    return LO + (HI - LO) * (np.asarray(z) + 1) / 2

def g_true(z):
    r, f, a, t, _ = np.moveaxis(natural(z), -1, 0)
    return r / 0.4 * (-1.09 * a + 1.136 * f + 0.082 * t)

def s2_true(z):
    r, f, *_ = np.moveaxis(natural(z), -1, 0)
    return (0.10 * r / 0.4) ** 2 + (1.5 * f) ** 2

def psi(z):
    """Quadratic features (..., 21)."""
    z = np.asarray(z, float)
    return np.concatenate([np.ones(z.shape[:-1] + (1,)), z, np.stack([z[..., i] * z[..., j] for i, j in PAIRS], axis=-1)], axis=-1)

def simulate(n, rng, keep=None):
    """n training rows; keep(z) -> bool restricts where they may lie."""
    z = rng.uniform(-1, 1, (20 * n, KM))
    z = z[keep(z)][:n] if keep is not None else z[:n]
    return z, g_true(z) + np.sqrt(s2_true(z)) * rng.standard_normal(n)

def fit(z, y, prior_sd=10.0):
    """Two stages: least squares, log-linear variance model on its residuals, then the weighted posterior. Returns (m, V, gamma)."""
    X = psi(z)
    lev = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    e2 = (y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2 / (1 - lev)
    gamma = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), np.log(e2 + 1e-12) + 1.27, rcond=None)[0]   # E log chi2_1 = -1.27
    s2 = np.exp(gamma[0] + z @ gamma[1:])
    V = np.linalg.inv(X.T @ (X / s2[:, None]) + np.eye(X.shape[1]) / prior_sd**2)
    return V @ (X.T @ (y / s2)), V, gamma

B_M = qmc.scale(qmc.Sobol(KM, seed=2).random_base2(6), -1, 1)             # background: 64 rows
Z5 = all_coalitions(KM)

def attribution_matrix(z, background=B_M):
    """Phi(x), shape (k, 21): Shapley values of every feature for the marginal game at z."""
    # >>> SOLUTION
    hybrids = np.where(Z5[:, None, :], z, background[None])
    return shapley_exact(psi(hybrids).mean(axis=1))                      # (32, 21) table -> (5, 21)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def attribution_posterior(z, m, V):
    """Posterior mean (k,) and covariance (k, k) of the attributions."""
    # >>> SOLUTION
    Phi = attribution_matrix(z)
    return Phi @ m, Phi @ V @ Phi.T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_TRAIN = 120
z_train, y_train = simulate(N_TRAIN, rng)
m_hat, V_hat, gamma_hat = fit(z_train, y_train)
z_case = np.array([0.8, 0.7, 0.6, 0.5, -0.5])
phi_case, K_case = attribution_posterior(z_case, m_hat, V_hat)
w_true = np.linalg.lstsq(psi(big5 := rng.uniform(-1, 1, (200, KM))), g_true(big5), rcond=None)[0]       # exact: the model contains the truth
phi_true = attribution_matrix(z_case) @ w_true

reps = []
for _ in range(400):
    m_, V_, _g = fit(*simulate(N_TRAIN, rng))
    p_, K_ = attribution_posterior(z_case, m_, V_)
    reps.append((p_, np.sqrt(np.diag(K_))))
reps = np.array(reps)
sd_data, sd_post = reps[:, 0].std(axis=0), reps[:, 1].mean(axis=0)
cover = np.mean(np.abs(reps[:, 0] - phi_true) < 1.96 * reps[:, 1], axis=0)
a2.update(phi_case=phi_case, sd_posterior_case=np.sqrt(np.diag(K_case)), phi_true=phi_true, sd_between_datasets=sd_data, sd_posterior_mean=sd_post, coverage=cover)
print(f"\n{'input':8s}{'true phi':>10s}{'posterior':>20s}{'sd between data sets':>22s}{'mean posterior sd':>19s}{'coverage':>10s}")
for i, n in enumerate(VARS):
    print(f"{n:8s}{phi_true[i]:10.4f}{phi_case[i]:12.4f} ± {np.sqrt(K_case[i, i]):.4f}{sd_data[i]:22.4f}{sd_post[i]:19.4f}{cover[i]:10.3f}")

# %% [markdown]
# **A conformal band for a cheap explainer.** Suppose KernelSHAP with $M$ coalitions is run on every plot, and the exact values are computed on a calibration set only. For plot $j$ the score is $s_j = \max_i |\hat\phi_i - \phi_i|/\widehat{se}_i$; the band is $\hat\phi_i \pm \hat q\,\widehat{se}_i$ with $\hat q$ the $\lceil (n + 1)(1 - \alpha)\rceil$-th smallest score (split conformal, Week 2.11). Write `conformal_quantile`.

# %%
def conformal_quantile(scores, alpha):
    # >>> SOLUTION
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[rank - 1]) if rank <= n else float("inf")
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cheap_explanation(v, M):
    idx = rng.choice(len(v), size=M, p=P_Z)
    phi, A_inv, res = kernel_shap(Z_ALL[idx], v[idx], v[-1])
    G = (Z_ALL[idx] - Z_ALL[idx].mean(axis=1, keepdims=True)) @ A_inv
    return phi, np.sqrt(M / (M - K + 1) * (G**2).T @ res**2)

N_CAL, N_TEST, M_CHEAP, ALPHA = 200, 400, 48, 0.1
plots = to_inputs(rng.random((N_CAL + N_TEST, K)))
B32 = BACKGROUND[:32]
tables = [coalition_table(retrieval_error, x, B32) for x in plots]
scores = np.empty(len(plots))
for j, v in enumerate(tables):
    p_, se_ = cheap_explanation(v, M_CHEAP)
    scores[j] = np.max(np.abs(p_ - shapley_exact(v)) / se_)
q_hat = conformal_quantile(scores[:N_CAL], ALPHA)
z_bonf = float(-ndtri(ALPHA / 2 / K))
a2["conformal"] = dict(q=q_hat, coverage=float(np.mean(scores[N_CAL:] <= q_hat)), z_bonferroni=z_bonf, coverage_bonferroni=float(np.mean(scores[N_CAL:] <= z_bonf)),
                       coverage_196=float(np.mean(scores[N_CAL:] <= 1.96)), n_cal=N_CAL, n_test=N_TEST, M=M_CHEAP)
split = []
for _ in range(1000):                                                     # the same 600 scores, split at random again and again
    s_ = rng.permutation(scores)
    split.append(np.mean(s_[N_CAL:] <= conformal_quantile(s_[:N_CAL], ALPHA)))
a2["conformal"].update(coverage_splits=float(np.mean(split)), sd_splits=float(np.std(split)), coverage_bonferroni_all=float(np.mean(scores <= z_bonf)),
                       coverage_196_all=float(np.mean(scores <= 1.96)))
print(f"simultaneous 90 % band over ten inputs, M = {M_CHEAP}: conformal factor {q_hat:.2f}, coverage on new plots {a2['conformal']['coverage']:.3f}")
print(f"normal theory with Bonferroni: factor {z_bonf:.2f}, coverage {a2['conformal']['coverage_bonferroni']:.3f};  factor 1.96: {a2['conformal']['coverage_196']:.3f}")
print(f"over 1000 random splits of the 600 plots: conformal {np.mean(split):.3f} ± {np.std(split):.3f} (sd between splits);  on all 600 plots: Bonferroni {a2['conformal']['coverage_bonferroni_all']:.3f}, 1.96 {a2['conformal']['coverage_196_all']:.3f}")
results["a2"] = a2

# %% [markdown]
# **Stop and explain.** (i) Name the population over which each of the four uncertainties (coalitions, background, posterior, conformal) is a statement. (ii) The first split covers less than 90 %. Is the guarantee broken? (iii) What does the band cover, and what would a user wrongly think it covers?

# %% [markdown] solution
# **Answer.** (i) *Coalitions*: repetitions of the sampling inside the explainer, with plot, background and model fixed. *Background*: repetitions of the choice of reference rows. *Posterior*: models that are plausible given the training data, if the model class and the noise law are right; here they are (the class contains the truth, the log-linear noise law is an approximation), and the coverage is close to nominal, a little low. *Conformal*: new plots exchangeable with the calibration plots, on average over plots and not for the plot in hand.
#
# (ii) No. The guarantee is an average over calibration sets and test plots. One calibration set of 200 gives a coverage that scatters by about 0.02 around the average, and 400 test plots add 0.015 of counting noise. Over random splits the average is at the nominal level. The factors from normal theory have no such guarantee, and here both fall short, because standard errors estimated from 48 coalitions are themselves noisy.
#
# (iii) It covers the value that the exact calculation would give for *this model* with *this background*. It says nothing about the effect of the variable on fluorescence, nor about a model retrained on other data. There is no calibration set for those, because the true attribution is never observed.

# %% [markdown]
# ## A3. Explaining a measurement variance, against the Sobol analysis
#
# For a retrieval with gradient $J$ and input covariance $\Sigma$, the share of input $i$ is $s_i = J_i(\Sigma J^\top)_i$. Write `variance_shares`, and two variance games as tables over coalitions:
#
# - *switched on*: $v_\text{on}(S) = J_S\Sigma_{SS}J_S^\top$, the variance if only the inputs in $S$ are uncertain and the others are known to be at their estimates;
# - *explained*: $v_\text{ex}(S) = \mathbb V\big[\mathbb E[Y \mid X_S]\big]$, for a normal vector $\mathbf g_S^\top\Sigma_{SS}^{-1}\mathbf g_S$ with $\mathbf g = \Sigma J^\top$ (Week 2.3).
#
# Apply them to the two radiances with a common error of 2 % and a differential error of 0.15 %.

# %%
def variance_shares(J, Sigma):
    """Shares J_i (Sigma J^T)_i of the variance J Sigma J^T."""
    # >>> SOLUTION
    return J * (Sigma @ J)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def variance_games(J, Sigma):
    """Tables (switched-on game, explained-variance game) over all coalitions."""
    # >>> SOLUTION
    k, g = len(J), Sigma @ J
    on, ex = np.zeros(2**k), np.zeros(2**k)
    for m, S in enumerate(all_coalitions(k)):
        if S.any():
            C = Sigma[np.ix_(S, S)]
            on[m], ex[m] = J[S] @ C @ J[S], g[S] @ np.linalg.solve(C, g[S])
    return on, ex
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

A, B = SCENE.E_out * L_IN0 / (SCENE.E_out - SCENE.E_in), SCENE.E_in * L_OUT0 / (SCENE.E_out - SCENE.E_in)
U_C, U_D = 0.02, 0.0015
T_modes = np.array([[1, 0.5], [1, -0.5]])                                 # (e_in, e_out) = T (eps_c, eps_d)
J_rad, S_modes = np.array([A, -B]), np.diag([U_C**2, U_D**2])
S_rad = T_modes @ S_modes @ T_modes.T
V_rad = float(J_rad @ S_rad @ J_rad)
on, ex = variance_games(J_rad, S_rad)
scaled = S_rad * np.array([[1, 0.999], [0.999, 0.999**2]])                # u(L_out) reduced by 0.1 %, same correlation
a3 = dict(u=float(np.sqrt(V_rad)), rho=float(S_rad[0, 1] / S_rad[0, 0]), shares=variance_shares(J_rad, S_rad) / V_rad, shapley_on=shapley_exact(on) / V_rad,
          shapley_ex=shapley_exact(ex) / V_rad, modes=variance_shares(J_rad @ T_modes, S_modes) / V_rad,
          change_when_u_out_falls=float(J_rad @ scaled @ J_rad / V_rad - 1))
print(f"u(F) = {a3['u']:.4f}, correlation {a3['rho']:.5f}")
print(f"  shares J_i (Sigma J)_i            L_in {a3['shares'][0]:+.3f}   L_out {a3['shares'][1]:+.3f}")
print(f"  Shapley values, switched-on game  L_in {a3['shapley_on'][0]:+.3f}   L_out {a3['shapley_on'][1]:+.3f}")
print(f"  Shapley effects                   L_in {a3['shapley_ex'][0]:+.3f}   L_out {a3['shapley_ex'][1]:+.3f}")
print(f"  shares of the modes               common {a3['modes'][0]:+.3f}   differential {a3['modes'][1]:+.3f}")
print(f"  u(L_out) lowered by 0.1 % at fixed correlation: the variance changes by {100 * a3['change_when_u_out_falls']:+.3f} %")

# %% [markdown]
# **The ten inputs.** They are independent, so all shares are non-negative. Compare four columns: the GUM shares from the gradient at the means; $\mathrm{Cov}(a_i, Y)/V$ with the gradient attribution $a_i = c_i(X_i - \mu_i)$; the Sobol indices $S_i$ and $T_i$ by pick-freeze (estimators of Week 2.3); and $\mathrm{Cov}(\phi_i, Y)/V$ with Shapley attributions, which Week 4.1 identified with the Shapley effect.
#
# For the last one exact attributions are not needed. Draw a case $x$, a background row $x'$ and a random order; switch the inputs from $x'$ to $x$ in that order and record the change at each input. Given $x$ its mean is $\phi_i(x)$, so its covariance with $f(x)$ is that of $\phi_i$. Write `switching_attributions`.

# %%
def switching_attributions(model, X, X_ref, rng):
    """One-draw attributions (N, k): inputs switched from X_ref to X in a random order, row by row. Also returns model(X)."""
    # >>> SOLUTION
    N, k = X.shape
    order = np.argsort(rng.random((N, k)), axis=1)
    cur, rows = X_ref.copy(), np.arange(N)
    y_prev, out = model(cur), np.empty((N, k))
    for step in range(k):
        i = order[:, step]
        cur[rows, i] = X[rows, i]
        y = model(cur)
        out[rows, i] = y - y_prev
        y_prev = y
    return out, y_prev
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def share_with_error(a, y):
    """Cov(a_i, y) / V[y] and its standard error over independent rows (delta method)."""
    yc, ac = y - y.mean(), a - a.mean(axis=0)
    V = np.mean(yc**2)
    s = (ac * yc[:, None]).mean(axis=0) / V
    return s, np.std(ac * yc[:, None] - s * yc[:, None] ** 2, axis=0) / V / np.sqrt(len(y))

grad = np.array([(retrieval_error((MEAN + e)[None])[0] - retrieval_error((MEAN - e)[None])[0]) / (2 * e[i]) for i, e in enumerate(np.diag(1e-4 * SD))])
gum = variance_shares(grad, np.diag(SD**2))
N3 = 2**18
X3 = to_inputs(rng.random((N3, K)))
att, y3 = switching_attributions(retrieval_error, X3, to_inputs(rng.random((N3, K))), rng)
sh, sh_se = share_with_error(att, y3)
lin, lin_se = share_with_error(grad * (X3 - MEAN), y3)
U = qmc.Sobol(2 * K, seed=3).random_base2(14)
XA, XB = to_inputs(U[:, :K]), to_inputs(U[:, K:])
fA, fB = retrieval_error(XA), retrieval_error(XB)
V3, S1, ST = np.concatenate([fA, fB]).var(), [], []
for i in range(K):
    XH = XA.copy(); XH[:, i] = XB[:, i]
    fH = retrieval_error(XH)
    S1.append(np.mean((fB - fB.mean()) * (fH - fA)) / V3); ST.append(0.5 * np.mean((fA - fH) ** 2) / V3)
S1, ST = np.array(S1), np.array(ST)
a3.update(names=NAMES, V=float(V3), gum=gum / gum.sum(), gum_fraction=float(gum.sum() / V3), cov_gradient=lin, cov_gradient_sum=float(lin.sum()), cov_shap=sh, cov_shap_se=sh_se,
          S1=S1, ST=ST, n_runs_shap=N3 * (K + 1))
print(f"\nstandard deviation {np.sqrt(V3):.4f}; the gradient budget contains {a3['gum_fraction']:.3f} of the variance")
print(f"{'input':10s}{'GUM share':>10s}{'Cov(grad)':>11s}{'S_i':>8s}{'Cov(shap)':>16s}{'(S+T)/2':>10s}{'T_i':>8s}")
for i, n in enumerate(NAMES):
    print(f"{n:10s}{a3['gum'][i]:10.3f}{lin[i]:11.3f}{S1[i]:8.3f}{sh[i]:10.3f} ±{sh_se[i]:.3f}{(S1[i] + ST[i]) / 2:10.3f}{ST[i]:8.3f}")
print(f"{'sum':10s}{1.0:10.3f}{lin.sum():11.3f}{S1.sum():8.3f}{sh.sum():10.3f}{'':16s}{ST.sum():8.3f}")
results["a3"] = a3

# %% [markdown]
# **Stop and explain.** (i) The share of $L_\text{out}$ is $-2$. Say in one sentence what that number predicts, and check it against the last line of the first table. (ii) Which two inputs does the gradient budget misjudge, and why in opposite ways? (iii) The gradient attributions explain less than all of the variance. Where is the rest?

# %% [markdown] solution
# **Answer.** (i) Lowering $u(L_\text{out})$ by a small fraction $\epsilon$ with the correlation unchanged *raises* the variance by the fraction $2 \times 1.98\,\epsilon$ to first order: 0.40 % for 0.1 %. The table gives 0.41 %; the quadratic term has the coefficient $B^2\sigma^2/V = 169$, so the first-order reading holds for very small changes only. A better out-band camera alone spoils the cancellation. The negative sign does not mean that $L_\text{out}$ is harmless, and it says nothing about what to repair; the modes do (96 % differential).
#
# (ii) The angle of incidence, which the budget misses entirely: the response is even and its tangent at the mean is flat. And the reflectance, whose share in the budget comes only from its product with the *mean* shade; its products with the zero-mean errors are invisible to the gradient. The budget gives reflectance 0.027 of its own total, the Shapley effect is 0.031, the total index 0.067.
#
# (iii) In the part of $Y$ that is not linear in the inputs: the curvature in the angle and the products with reflectance. Gradient attributions sum to the output only for a linear model. Shapley attributions sum to it always, which is why their covariances account for all of the variance.

# %% [markdown]
# ## A4. Explaining an epistemic variance
#
# Back to the learned correction. Its attributions sum to $f(x) - \mathbb E_bf$, whatever the parameters. So with $K = \mathrm{Cov}_{\mathbf w}(\phi)$, the posterior covariance from A2,
#
# $$\mathbb V_{\mathbf w}\big[f(x) - \mathbb E_bf\big] = \mathbf 1^\top K\mathbf 1, \qquad \text{share of input } i = (K\mathbf 1)_i .$$
#
# The diagonal of $K$ is the uncertainty *of* the explanation. Its row sums are the explanation *of* the uncertainty. First check the identity, and how well a finite ensemble of $m$ models estimates the shares.

# %%
def epistemic_shares(K_phi):
    """Row sums of the covariance matrix of the attributions."""
    # >>> SOLUTION
    return K_phi.sum(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def u2_epistemic(z, V, background=B_M):
    """Posterior variance of f(z) - mean of f over the background, for rows z."""
    d = psi(z) - psi(background).mean(axis=0)
    return np.einsum("...i,ij,...j->...", d, V, d)

shares_case = epistemic_shares(K_case)
u2_case = float(u2_epistemic(z_case, V_hat))
chol = np.linalg.cholesky(V_hat)
Phi_case = attribution_matrix(z_case)
ens = {}
for m in (5, 10, 50, 500):
    est = []
    for _ in range(1000 if m < 500 else 200):
        phi_m = (m_hat + rng.standard_normal((m, 21)) @ chol.T) @ Phi_case.T
        est.append(np.cov(phi_m.T).sum(axis=1))
    est = np.array(est)
    ens[str(m)] = dict(sd=est.std(axis=0) / u2_case, top_right=float(np.mean(est.argmax(axis=1) == shares_case.argmax())))
a4 = dict(shares=shares_case / u2_case, diagonal=np.diag(K_case) / u2_case, u=float(np.sqrt(u2_case)), identity_gap=float(abs(shares_case.sum() / u2_case - 1)), ensemble=ens)
print(f"u_epistemic at the case {np.sqrt(u2_case):.4f}; row sums add to it within {a4['identity_gap']:.1e}")
print(f"{'input':8s}{'K_ii / u2':>11s}{'row sum / u2':>14s}   sd of the row sum with m = 5, 10, 50, 500 posterior draws")
for i, n in enumerate(VARS):
    print(f"{n:8s}{a4['diagonal'][i]:11.3f}{a4['shares'][i]:14.3f}   " + "  ".join(f"{ens[m]['sd'][i]:.3f}" for m in ens))
print("probability that the top-ranked input is right:", {m: round(e["top_right"], 3) for m, e in ens.items()})

# %% [markdown]
# **Three variances, three answers.** For one learned model, compare over 200 test plots: the *aleatoric* variance $\sigma^2(x)$, predicted by the noise law and attributed by its own Shapley values ("which input values make this plot noisier than average?"); the *epistemic* variance, by the row sums above ("along which inputs is the model undetermined here?"); and the *measurement* variance of the prediction caused by uncertain inputs, $J_i^2u_i^2$ ("whose measurement error matters?"). Input uncertainties are **assumed**: 0.008 in reflectance, 0.005 in shaded fraction (many classified pixels), 0.02 in squared angle (an attitude error of 0.02° at 0.5°), 0.05 min, 0.1 in wind, independent.
#
# The true noise law is known here, so the aleatoric attribution can be marked against the truth.

# %%
def shap_of(fun, z_rows, background=B_M):
    """Exact Shapley values of any function at each row (n, k)."""
    hybrids = np.where(Z5[:, None, None, :], z_rows[None, :, None, :], background[None, None])     # (32, n, b, k)
    return shapley_exact(fun(hybrids).mean(axis=2)).T

def grad_psi(z):
    """Derivatives of the features, (..., 21, k); central differences are exact for quadratics."""
    return np.stack([(psi(z + e) - psi(z - e)) for e in np.eye(KM) * 0.5], axis=-1)

u_in = np.array([0.008, 0.005, 0.02, 0.05, 0.1]) * 2 / (HI - LO)         # in scaled units
z_test = rng.uniform(-1, 1, (200, KM))
s2_hat = lambda z: np.exp(gamma_hat[0] + np.asarray(z) @ gamma_hat[1:])
al, al_true = shap_of(s2_hat, z_test), shap_of(s2_true, z_test)
ep = np.array([epistemic_shares(attribution_posterior(z, m_hat, V_hat)[1]) for z in z_test])
me = (np.einsum("nfk,f->nk", grad_psi(z_test), m_hat) * u_in) ** 2
size = lambda s: np.abs(s).mean(axis=0) / np.abs(s).mean(axis=0).sum()
a4.update(size_aleatoric=size(al), size_epistemic=size(ep), size_measurement=size(me), size_aleatoric_true=size(al_true),
          aleatoric_corr=[float(np.corrcoef(al[:, i], al_true[:, i])[0, 1]) for i in (0, 1)], negative_epistemic=float(np.mean(ep < 0)),
          mean_aleatoric=float(s2_hat(z_test).mean()), mean_epistemic=float(ep.sum(axis=1).mean()), mean_measurement=float(me.sum(axis=1).mean()))
print(f"\nmean variance: aleatoric {a4['mean_aleatoric']:.4f}, epistemic {a4['mean_epistemic']:.4f}, measurement {a4['mean_measurement']:.4f}")
print(f"{'mean |share|, normalised':28s}" + "".join(f"{n:>9s}" for n in VARS))
for lab, key in (("aleatoric, estimated law", "size_aleatoric"), ("aleatoric, true law", "size_aleatoric_true"), ("epistemic (row sums)", "size_epistemic"), ("measurement (J^2 u^2)", "size_measurement")):
    print(f"{lab:28s}" + "".join(f"{x:9.3f}" for x in a4[key]))
print(f"correlation of estimated with true aleatoric attributions: r {a4['aleatoric_corr'][0]:.3f}, shade {a4['aleatoric_corr'][1]:.3f};  negative epistemic shares: {100 * a4['negative_epistemic']:.0f} %")
results["a4"] = a4

# %% [markdown]
# **Stop and explain.** (i) Wind has no effect on $y$. Why does it have a share of the epistemic variance, and why is that right? (ii) Each of the three rows names its own most important input. What would you do about each? (iii) With five ensemble members, how far can you trust a ranking of the shares?

# %% [markdown] solution
# **Answer.** (i) The data do not say that wind has no effect; they say that its effect is small, within an uncertainty. The model has six coefficients that involve wind, each with a posterior width, and at a plot with unusual wind they contribute to the uncertainty of the prediction. More data (or a justified decision to drop the variable) removes it. In the aleatoric row the *true* law gives wind nothing; its share in the estimated law is estimation error of the noise model, and so are those of the angle and the time.
#
# (ii) Aleatoric: shade. Choose plots or views with less shade, or average more; more training plots do not help. Epistemic: spread over all inputs, largest where a plot lies at the edge of the training data; collect training plots there. Measurement: the input whose $|J_i|u_i$ is largest; measure it better. Total variance alone would not separate these actions.
#
# (iii) Not far: with five members the standard deviation of a share is about as large as the share itself, and the top-ranked input is wrong in two cases of three. The covariance of attributions is a covariance estimate with $m - 1$ degrees of freedom and inherits its noise. At this plot the two leading shares differ by 0.013, which even 500 draws do not resolve reliably: report them as tied.

# %% [markdown]
# ## A5. Do the methods agree?
#
# Six ways to attribute the same epistemic variance $u^2(x)$ at the same plot:
#
# | Label | Definition | Sums to |
# |---|---|---|
# | V-SHAP | Shapley values of the function $x \mapsto u^2(x)$ | $u^2(x) - \mathbb E_bu^2$ |
# | H-SHAP | Shapley values of $x \mapsto \tfrac12\log u^2(x)$, the entropy of a normal predictive up to a constant | entropy minus its mean |
# | V-IG | integrated gradients of $u^2$ from the centre $z = 0$ | $u^2(x) - u^2(0)$ |
# | Cov-SHAP | row sums of $\mathrm{Cov}_{\mathbf w}(\phi)$ | $u^2(x)$ |
# | Cov-GI | row sums of the covariance of gradient × input | variance of their sum |
# | Diag | $K_{ii}$, the uncertainty of $\phi_i$ | – |
#
# Agreement of two methods: the Spearman correlation of their five values at a plot, averaged over 200 plots. The whole experiment, from new training data on, is repeated 20 times; the error bar is the standard deviation between repetitions, and the standard error of the mean is smaller by $\sqrt{20}$. The plots are the same in all repetitions; the error from their choice is printed separately. Two comparisons put the numbers in proportion: the same method on two training sets, and everything again with 3000 training plots.

# %%
METHODS = ["V-SHAP", "H-SHAP", "V-IG", "Cov-SHAP", "Cov-GI", "Diag"]
GL_X, GL_W = np.polynomial.legendre.leggauss(4)                           # exact here: the integrand is a cubic along the path

def prepare(z):
    """Everything that depends on the plots and the background only."""
    hybrids = np.where(Z5[:, None, None, :], z[None, :, None, :], B_M[None, None])
    nodes = (GL_X + 1) / 2
    centre = psi(B_M).mean(axis=0)
    return dict(z=z, D=psi(hybrids) - centre, Phi=np.array([attribution_matrix(x) for x in z]), GI=grad_psi(z) * z[:, None, :],
                path=[(w / 2, psi(t * z) - centre, grad_psi(t * z)) for t, w in zip(nodes, GL_W)])

def attribute_all(pre, V):
    """Dictionary method -> (n_plots, k)."""
    # >>> SOLUTION
    u2 = np.einsum("...i,ij,...j->...", pre["D"], V, pre["D"], optimize=True)
    Ks = np.einsum("nif,fg,njg->nij", pre["Phi"], V, pre["Phi"], optimize=True)
    Kg = np.einsum("nfi,fg,ngj->nij", pre["GI"], V, pre["GI"], optimize=True)
    ig = sum(w * 2 * np.einsum("nf,fg,ngk->nk", d, V, g, optimize=True) for w, d, g in pre["path"]) * pre["z"]
    return {"V-SHAP": shapley_exact(u2.mean(axis=2)).T, "H-SHAP": shapley_exact((0.5 * np.log(u2)).mean(axis=2)).T, "V-IG": ig,
            "Cov-SHAP": Ks.sum(axis=2), "Cov-GI": Kg.sum(axis=2), "Diag": np.einsum("nii->ni", Ks)}
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mean_spearman(a, b, per_plot=False):
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    c = np.sum(ra * rb, axis=1) / np.sqrt(np.sum(ra**2, axis=1) * np.sum(rb**2, axis=1))
    return c if per_plot else float(np.mean(c))

pre = prepare(rng.uniform(-1, 1, (200, KM)))
agree, top, refit = [], [], []
prev = None
for _ in range(20):
    _, V_, _ = fit(*simulate(N_TRAIN, rng))
    S = attribute_all(pre, V_)
    agree.append([[mean_spearman(S[a], S[b]) for b in METHODS] for a in METHODS])
    top.append([[np.mean(S[a].argmax(axis=1) == S[b].argmax(axis=1)) for b in METHODS] for a in METHODS])
    if prev is not None:
        refit.append([mean_spearman(S[a], prev[a]) for a in METHODS])
    prev = S
agree, top, refit = np.array(agree), np.array(top), np.array(refit)
pairs = list(combinations(range(len(METHODS)), 2))

big_sets = [attribute_all(pre, fit(*simulate(3000, rng))[1]) for _ in range(8)]       # 25 times more training data
agree_big = np.array([[[mean_spearman(S[a], S[b]) for b in METHODS] for a in METHODS] for S in big_sets])
refit_big = np.array([[mean_spearman(S[a], T[a]) for a in METHODS] for S, T in zip(big_sets[1:], big_sets[:-1])])
plot_se = float(np.std(np.mean([mean_spearman(S["V-SHAP"], S["Cov-SHAP"], True) for S in big_sets], axis=0)) / np.sqrt(len(pre["z"])))
u2_centre = u2_epistemic(np.zeros(KM), V_hat) / np.mean(u2_epistemic(B_M, V_hat))
a5 = dict(spearman_3000=agree_big.mean(axis=0), refit_3000=refit_big.mean(axis=0), centre_over_mean=float(u2_centre), plot_se=plot_se,
          off_diagonal_mean_3000=float(np.mean([agree_big.mean(axis=0)[p] for p in pairs])), methods=METHODS, spearman=agree.mean(axis=0), spearman_sd=agree.std(axis=0, ddof=1), top1=top.mean(axis=0), refit=refit.mean(axis=0), refit_sd=refit.std(axis=0, ddof=1),
          off_diagonal_mean=float(np.mean([agree.mean(axis=0)[p] for p in pairs])))
print("mean Spearman correlation ± sd between repetitions")
print(" " * 10 + "".join(f"{m:>14s}" for m in METHODS))
for i, m in enumerate(METHODS):
    print(f"{m:10s}" + "".join(f"{a5['spearman'][i][j]:8.2f} ±{a5['spearman_sd'][i][j]:.2f}" for j in range(len(METHODS))))
print("same method, two training sets:", {m: f"{x:.2f} ± {s:.2f}" for m, x, s in zip(METHODS, a5["refit"], a5["refit_sd"])})
print("with 3000 training plots, same method on two training sets:", {m: round(float(x), 2) for m, x in zip(METHODS, a5["refit_3000"])})
print("with 3000 training plots, agreement with Cov-SHAP:", {m: round(float(x), 2) for m, x in zip(METHODS, a5["spearman_3000"][3])})
print(f"mean agreement of two different methods: {a5['off_diagonal_mean']:.2f} with 120 plots, {a5['off_diagonal_mean_3000']:.2f} with 3000;  u2 at the centre over mean u2: {u2_centre:.2f}")
print(f"standard error from the choice of the 200 plots, for V-SHAP against Cov-SHAP: {plot_se:.3f}")
print("same top input as Cov-SHAP:", {m: round(float(x), 2) for m, x in zip(METHODS, a5["top1"][3])})

# %% [markdown]
# **A test with a known answer.** Raise the epistemic uncertainty on purpose along one input: train without plots that have $z_j > 0.3$, and look at 60 plots with $z_j \in (0.6, 1)$. The uncertainty rises because of input $j$. Does the attribution to $j$ rise more than the attribution to any other input? (This is in the spirit of the "conveyance" property that Schiller et al. propose; the construction here is ours.) Both models use the same number of training plots.

# %%
hits = np.zeros((KM, 20, len(METHODS)))
ratio = np.zeros((KM, 20))
for j in range(KM):
    zt = rng.uniform(-1, 1, (60, KM)); zt[:, j] = rng.uniform(0.6, 1, 60)
    pj = prepare(zt)
    for rep in range(20):
        _, V_full, _ = fit(*simulate(N_TRAIN, rng))
        _, V_gap, _ = fit(*simulate(N_TRAIN, rng, keep=lambda z: z[:, j] <= 0.3))
        S0, S1_ = attribute_all(pj, V_full), attribute_all(pj, V_gap)
        hits[j, rep] = [np.mean((S1_[m] - S0[m]).argmax(axis=1) == j) for m in METHODS]
        ratio[j, rep] = np.mean(u2_epistemic(zt, V_gap)) / np.mean(u2_epistemic(zt, V_full))
by_rep = hits.mean(axis=0)
a5.update(conveyance=by_rep.mean(axis=0), conveyance_se=by_rep.std(axis=0, ddof=1) / np.sqrt(20), gap_variance_ratio=float(ratio.mean()))
print(f"\nthe gap raises the epistemic variance at these plots by a factor {ratio.mean():.1f} on average; chance level 0.20")
for m, x, s in zip(METHODS, a5["conveyance"], a5["conveyance_se"]):
    print(f"{m:10s} the largest rise goes to the right input at {x:.3f} ± {s:.3f} of the plots")
results["a5"] = a5

# %% [markdown]
# **Stop and explain.** (i) Is the disagreement between methods noise, that is, does it vanish with more training data? (ii) Which methods answer "compared with a typical plot" and which "in absolute terms", and does that explain the blocks of the matrix? (iii) What does the gap test show that the agreement matrix cannot?

# %% [markdown] solution
# **Answer.** (i) Partly. With 120 training plots, one method applied to two training sets agrees with itself at 0.62 to 0.87, no better than two different methods applied to one set (0.73 on average). With 3000 plots the self-agreement is 0.94 or more, and the agreement between different methods is still 0.77 on average, from 0.50 to 0.97. So there are two parts: estimation noise, which data remove, and a difference of definition, which they do not.
#
# (ii) V-SHAP and H-SHAP compare with the average background plot: an input at a harmless value gets a negative number. Cov-SHAP and Cov-GI divide the variance at the plot itself. V-IG compares with the centre, where the variance is a quarter of its average, so it is nearly an account of the whole; once the noise is gone it sides with Cov-SHAP (0.90) more than with V-SHAP (0.73). The reference point matters more than the name of the method.
#
# (iii) Agreement is not correctness: two methods can agree and both be wrong. The gap has a known cause. Here all six methods pass, including *Diag*, which was never meant to explain $u^2$. So the test is a necessary condition, and with a cause this strong it does not separate the methods.

# %% [markdown]
# ## Part B. Which effect dominates $u(F)$, pixel by pixel, on your frames
#
# **Retrieval.** With a reference pass (Week 1.7) the relative response of the two cameras and the band depth come as one ratio per pixel, $q = R_\text{in}/R_\text{out}$ (reference signals above dark). With calibration coefficients $k$ in DN per radiance unit,
#
# $$F = \frac{S_\text{in} - q\,S_\text{out}}{k_\text{in} - q\,k_\text{out}}, \qquad S = T - D, \quad k = \frac{\sum_\ell (C_\ell - D)L_\ell}{\sum_\ell L_\ell^2} .$$
#
# Without a reference, $q = (k_\text{in}/k_\text{out})\,E_\text{in}/E_\text{out}$ from the manifest.
#
# **Inputs.** Raw frame means, which have independent noise: flight $T$, reference $R$, calibration $C$, dark $D$, for each camera, and the scale of the spectrometer (Type B, common to both bands and all pixels). The dark mean enters $S$, $R$ and $k$ at once. In these coordinates that is a sensitivity, not a correlation.
#
# **Noise.** The variance of one frame is taken from a photon-transfer fit (variance against mean, Week 1.5) to the *static* stacks, calibration and dark. In a real flight the scene moves between frames, so the scatter at a fixed pixel of the flight stack is not noise unless the frames are registered.
#
# Write `retrieve` and `contributions`: the squared contribution $(\partial F/\partial x_i)^2u^2(x_i)$ per pixel for every input, by central differences with a step of one standard uncertainty.

# %%
MANIFEST = data.load_manifest()
own = dict(standin=data.using_standin())
ref = data.load_reference_frames()
flight = ref["flight"] if ref else None
frames = data.load_flight_frames(flight)
roi = ref["roi"] if ref else (slice(None), slice(None))
entry = next((f for f in MANIFEST["flights"] if f["name"] == flight), MANIFEST["flights"][0])
levels = {c: [lv for lv in data.load_calibration() if lv.camera == c] for c in ("in", "out")}
crop = lambda a: np.asarray(a, float)[(slice(None),) + tuple(roi)]

inputs, n_avg = {}, {}                                                    # mean image and number of frames of every raw input
for c in ("in", "out"):
    inputs[f"T_{c}"], n_avg[f"T_{c}"] = crop(frames[c]).mean(axis=0), len(frames[c])
    if ref:
        inputs[f"R_{c}"], n_avg[f"R_{c}"] = crop(ref["frames"][c]).mean(axis=0), len(ref["frames"][c])
    for l, lv in enumerate(levels[c]):
        inputs[f"C{l}_{c}"], n_avg[f"C{l}_{c}"] = crop(lv.frames).mean(axis=0), len(lv.frames)
    dark = levels[c][0].dark
    inputs[f"D_{c}"] = crop(dark).mean(axis=0) if dark is not None else np.zeros(inputs[f"T_{c}"].shape)
    n_avg[f"D_{c}"] = len(dark) if dark is not None else 1
inputs["scale"] = np.zeros(inputs["T_in"].shape)
L_REF = {c: np.array([lv.radiance_ref for lv in levels[c]]) for c in ("in", "out")}
U_SCALE = float(levels["in"][0].u_rel_radiance_ref)
T_RATIO = float((entry.get("exposure_s") or 1.0) / (levels["in"][0].exposure_s or entry.get("exposure_s") or 1.0))    # flight exposure over calibration exposure
IRR = entry.get("irradiance") or {}

def photon_transfer(camera):
    """Frame variance = gain * (mean - dark) + floor, fitted to the static stacks. Returns (gain, floor)."""
    dark = levels[camera][0].dark
    stacks = [lv.frames for lv in levels[camera]] + ([dark] if dark is not None else [])
    d0 = float(np.mean(dark)) if dark is not None else 0.0
    m = np.array([np.mean(s) - d0 for s in stacks]); v = np.array([np.mean(np.var(crop(s), axis=0, ddof=1)) for s in stacks])
    w = 1 / v                                                             # the variance of a variance estimate grows as v^2
    gain, floor = np.linalg.lstsq(np.column_stack([m, np.ones(len(m))]) * w[:, None], v * w, rcond=None)[0]
    return float(gain), float(max(floor, 0.0))

PTC = {c: photon_transfer(c) for c in ("in", "out")}
def input_uncertainty(name):
    if name == "scale":
        return np.full(inputs["T_in"].shape, U_SCALE)
    c = name.split("_")[1]
    signal = np.clip(inputs[name] - inputs[f"D_{c}"], 0, None) if name[0] != "D" else 0.0
    return np.sqrt((PTC[c][0] * signal + PTC[c][1]) / n_avg[name]) * np.ones(inputs["T_in"].shape)

def retrieve(x):
    """Map of F from the dictionary of raw inputs."""
    # >>> SOLUTION
    k = {}
    for c in ("in", "out"):
        k[c] = sum((x[f"C{l}_{c}"] - x[f"D_{c}"]) * L for l, L in enumerate(L_REF[c])) / np.sum(L_REF[c] ** 2) * T_RATIO
    if "R_in" in x:
        q = (x["R_in"] - x["D_in"]) / (x["R_out"] - x["D_out"])
    else:
        q = k["in"] / k["out"] * IRR["E_in"] / IRR["E_out"]
    q = q * (1 + x.get("drift", 0.0))                                     # used below for an effect the frames cannot show
    S = {c: x[f"T_{c}"] - x[f"D_{c}"] for c in ("in", "out")}
    return (1 + x["scale"]) * (S["in"] - q * S["out"]) / (k["in"] - q * k["out"])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def contributions(x, u):
    """Dictionary input -> map of (dF/dx_i)^2 u_i^2."""
    # >>> SOLUTION
    out = {}
    for n in u:
        up, down = dict(x), dict(x)
        up[n], down[n] = x[n] + u[n], x[n] - u[n]
        out[n] = ((retrieve(up) - retrieve(down)) / 2) ** 2
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

u_raw = {n: input_uncertainty(n) for n in inputs}
F_map, contrib = retrieve(inputs), contributions(inputs, u_raw)
GROUPS = {"flight, in": ["T_in"], "flight, out": ["T_out"], "reference, in": ["R_in"], "reference, out": ["R_out"],
          "calibration": [n for n in inputs if n[0] == "C"], "dark": ["D_in", "D_out"], "scale": ["scale"]}
GROUPS = {g: [n for n in ns if n in inputs] for g, ns in GROUPS.items()}
GROUPS = {g: ns for g, ns in GROUPS.items() if ns}
maps = {g: sum(contrib[n] for n in ns) for g, ns in GROUPS.items()}
u_map = np.sqrt(sum(maps.values()))
own.update(photon_transfer={c: list(PTC[c]) for c in PTC}, has_reference=bool(ref), median_F=float(np.median(F_map)), median_u=float(np.median(u_map)),
           median_share={g: float(np.median(m / u_map**2)) for g, m in maps.items()})
print("stand-in data" if own["standin"] else "own data", "| reference pass:", bool(ref), "| photon transfer (gain, floor):", {c: tuple(np.round(PTC[c], 3)) for c in PTC})
print(f"one pixel: median F {own['median_F']:.3f}, median u(F) {own['median_u']:.3f}")
print("median share of the variance, one pixel:", {g: round(s, 3) for g, s in own["median_share"].items()})

# %% [markdown]
# **Two checks that need no truth.** Retrieve $F$ from the even and from the odd flight frames separately, with the same reference and calibration; half the difference has a variance that the two flight shares predict. And ask how stable the label "dominant effect" is: recompute it with the noise variance taken from the few flight frames at each pixel instead of the photon-transfer fit. On the stand-in the true $F$ is known as well.

# %%
half = {}
for s in (0, 1):
    x = dict(inputs)
    for c in ("in", "out"):
        x[f"T_{c}"] = crop(frames[c])[s::2].mean(axis=0)
    half[s] = retrieve(x)
n_even, n_odd = (n_avg["T_in"] + 1) // 2, n_avg["T_in"] // 2
pred = np.sqrt((maps["flight, in"] + maps["flight, out"]) * n_avg["T_in"] * (1 / n_even + 1 / n_odd))
own["split_ratio"] = float(np.sqrt(np.mean((half[0] - half[1]) ** 2 / pred**2)))
names = list(maps)
label = np.argmax([maps[g] for g in names], axis=0)
u_alt = dict(u_raw)
for n in inputs:
    if n[0] in "TR":
        stack = crop(frames[n[2:]] if n[0] == "T" else ref["frames"][n[2:]])
        u_alt[n] = np.sqrt(stack.var(axis=0, ddof=1) / len(stack))
c_alt = contributions(inputs, u_alt)
label_alt = np.argmax([sum(c_alt[n] for n in GROUPS[g]) for g in names], axis=0)
own["dominant_fraction"] = {g: float(np.mean(label == i)) for i, g in enumerate(names)}
own["dominant_fraction_raw_scatter"] = {g: float(np.mean(label_alt == i)) for i, g in enumerate(names)}
own["label_agreement"] = float(np.mean(label == label_alt))
print(f"even minus odd frames: scatter over prediction = {own['split_ratio']:.3f}")
print("dominant effect, fraction of pixels, photon-transfer noise:", {g: round(f, 3) for g, f in own["dominant_fraction"].items()})
print("the same with the scatter of the frames at each pixel:     ", {g: round(f, 3) for g, f in own["dominant_fraction_raw_scatter"].items()}, f"| same label at {100 * own['label_agreement']:.0f} %")
truth_path = data.data_root() / str(flight) / "truth_fluorescence.npy"
if truth_path.exists():
    truth = np.load(truth_path)[tuple(roi)]
    own["rms_error_over_u"] = float(np.sqrt(np.mean(((F_map - truth) / u_map) ** 2)))
    print(f"stand-in truth: rms of error / u(F) = {own['rms_error_over_u']:.3f}")

# %% [markdown]
# **The answer depends on the support.** Average $F$ over blocks of $b \times b$ pixels. Noise contributions of different pixels are independent and fall as $1/b^2$; the spectrometer scale is one number for the whole map and does not fall. Write `block_contributions`: for the noise groups the sum of the pixel contributions divided by $b^4$, for the scale $(\bar F\,u_\text{scale})^2$.
#
# Then the effect the frames cannot show: a relative change $\delta$ of the band depth between the reference pass and the flight (sun, height, misregistration of the reference). Compute the $\delta^\ast$ at which it would equal all visible effects together.

# %%
def block_mean(m, b):
    ny, nx = (m.shape[0] // b) * b, (m.shape[1] // b) * b
    return m[:ny, :nx].reshape(ny // b, b, nx // b, b).mean(axis=(1, 3))

def block_contributions(maps, F, b):
    """Dictionary group -> map of variance contributions to the block mean of F."""
    # >>> SOLUTION
    out = {g: block_mean(m, b) / b**2 for g, m in maps.items() if g != "scale"}
    out["scale"] = (block_mean(F, b) * U_SCALE) ** 2
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

up, down = dict(inputs, drift=1e-4), dict(inputs, drift=-1e-4)
dF_drift = (retrieve(up) - retrieve(down)) / 2e-4                         # change of F per unit relative change of the band depth
own["blocks"] = {}
sizes = [b for b in (1, 4, 8, 16) if b <= min(F_map.shape) // 2]
fig, axes = plt.subplots(1, len(sizes) + 1, figsize=(3.2 * (len(sizes) + 1), 3.2))
colours = plt.get_cmap("tab10", 10)
im = axes[0].imshow(u_map, cmap="viridis"); axes[0].set_title("u(F), one pixel"); plt.colorbar(im, ax=axes[0], fraction=0.04)
for ax, b in zip(axes[1:], sizes):
    bc = block_contributions(maps, F_map, b)
    tot = sum(bc.values())
    lab = np.argmax([bc[g] for g in names], axis=0)
    delta_star = np.sqrt(tot) / np.abs(block_mean(dF_drift, b))
    own["blocks"][str(b)] = dict(median_u=float(np.median(np.sqrt(tot))), scale_share=float(np.median(bc["scale"] / tot)),
                                 dominant={g: float(np.mean(lab == i)) for i, g in enumerate(names)}, delta_star_percent=float(100 * np.median(delta_star)))
    ax.imshow(lab, cmap=colours, vmin=-0.5, vmax=9.5, interpolation="nearest"); ax.set_title(f"dominant effect, {b} x {b}")
    e = own["blocks"][str(b)]
    print(f"{b:3d} x {b:<3d} median u {e['median_u']:.4f}   scale: median share {e['scale_share']:.3f}, dominates {100 * e['dominant']['scale']:.0f} % of blocks   hidden depth change that would equal everything visible: {e['delta_star_percent']:.3f} %")
present = [i for i in range(len(names)) if any(own["blocks"][str(b)]["dominant"][names[i]] > 0 for b in sizes)]
axes[-1].legend(handles=[plt.Line2D([], [], marker="s", ls="", color=colours(i), label=names[i]) for i in present], loc="upper left", bbox_to_anchor=(1.02, 1))
plt.tight_layout(); plt.show()

# %% [markdown]
# **The same variance in radiance coordinates.** Repeat the budget for blocks of the largest size with the inputs a colleague would list, $L_\text{in}$, $L_\text{out}$ and $d$, from the covariance of these three under the same causes. Use $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ and `variance_shares`.

# %%
b = sizes[-1]
def radiances(x):
    k = {c: sum((x[f"C{l}_{c}"] - x[f"D_{c}"]) * L for l, L in enumerate(L_REF[c])) / np.sum(L_REF[c] ** 2) * T_RATIO / (1 + x["scale"]) for c in ("in", "out")}
    L = [(x[f"T_{c}"] - x[f"D_{c}"]) / k[c] for c in ("in", "out")]
    d = (x["R_in"] - x["D_in"]) / (x["R_out"] - x["D_out"]) * k["out"] / k["in"] if "R_in" in x else np.full(L[0].shape, IRR["E_in"] / IRR["E_out"])
    return np.array([*L, d])

base = radiances(inputs)
J_pix = np.array([1 / (1 - base[2]), -base[2] / (1 - base[2]), (base[0] - base[1]) / (1 - base[2]) ** 2])      # dF/d(L_in, L_out, d)
share3 = np.zeros((3, *block_mean(F_map, b).shape))
for n in inputs:
    up, down = dict(inputs), dict(inputs)
    up[n], down[n] = inputs[n] + u_raw[n], inputs[n] - u_raw[n]
    a = J_pix * (radiances(up) - radiances(down)) / 2                     # first-order attributions of this cause to the three quantities
    if n == "scale":                                                      # one error for the block: add amplitudes, then multiply
        a = np.array([block_mean(t, b) for t in a]); share3 += a * a.sum(axis=0)
    else:                                                                 # independent from pixel to pixel: multiply, then add
        share3 += np.array([block_mean(t * a.sum(axis=0), b) for t in a]) / b**2
tot3 = share3.sum(axis=0)
own["radiance_coordinates"] = dict(block=b, median_share=[float(np.median(s / tot3)) for s in share3], negative_L_out=float(np.mean(share3[1] < 0)),
                                   total_gap=float(np.max(np.abs(tot3 / sum(block_contributions(maps, F_map, b).values()) - 1))))
rc = own["radiance_coordinates"]
print(f"blocks of {b}: median share of L_in {rc['median_share'][0]:+.1f}, L_out {rc['median_share'][1]:+.1f}, d {rc['median_share'][2]:+.2f}; L_out negative in {100 * rc['negative_L_out']:.0f} % of blocks; same total within {100 * rc['total_gap']:.1f} %")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
#
# 1. At which block size does your spectrometer scale take over from noise, and is it the block size at which you report fluorescence?
# 2. List the effects that none of your frames can reveal, and for each the measurement that would.
# 3. How many minutes lie between your reference pass and the plots? Compare the change of band depth in that time with $\delta^\ast$.

# %% [markdown] solution
# **Pointers.** (1) The crossing is at $b^2 = u_\text{noise}^2/(F\,u_\text{scale})^2$ with the one-pixel noise. A budget drawn up for pixels does not rank the effects for plots. (2) Not visible in these frames: a change of band depth between reference pass and flight; a fluorescent or spectrally sloped reference; a common error of the spectrometer that differs between the bands; spatial structure of the calibration source, which looks like pixel response; a difference in reflectance between the bands; misregistration of the two cameras; non-linearity between the calibration and flight levels. A share of zero for them in the map is an omission, not a result. On the stand-in all of them are absent by construction, which is why error over $u(F)$ comes out near one. (3) In the teaching model of Week 1.8 the depth changes by 0.54 % per degree of solar zenith angle; at 0.15° per minute that is 0.08 % per minute. Use your own reference series for the real rate.

# %%
save_results(results)
