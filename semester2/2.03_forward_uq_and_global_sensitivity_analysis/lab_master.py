# %% [markdown]
# # Lab 2.3 — Forward propagation and global sensitivity analysis of the retrieval
#
# **Practice, 5.5 h.** Part A: Sobol indices from scratch on a function whose indices are known (A1); the same with SALib (A2); the error of the retrieved fluorescence as a function of ten physical inputs, with its linearised budget, its ranking and its interactions (A3); the same analysis through a Gaussian-process emulator and a polynomial chaos expansion (A4); quasi-Monte Carlo against plain Monte Carlo (A5); correlated inputs and Shapley effects (A6). Part B: the ranking again, with the input distributions that your calibration data can supply estimated from them.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.3` marks it.
#
# **This is a sprint week.** The part that must be done slowly is A1: the estimators, written by you, checked against closed-form indices (the first checkpoint, `test_a1_*`). A2 is two library calls. In A3 the model is given: write the three short functions and spend the time on the printed tables. A4, A5 and A6 have few blanks each and can be read and run; their *Stop and explain* cells are the work. Part B is yours.
#
# The retrieval model of this lab is a simulation. Its oxygen band is the **teaching model** of `uqcourse.spectra`, and several input distributions are **assumed** or **illustrative**; each is labelled where it is introduced. The rankings are properties of those assumptions, not of your instrument. Part B starts replacing them.

# %%
import itertools
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.special import ndtri
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from SALib.analyze import sobol as salib_analyze
from SALib.sample import sobol as salib_sample

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

SEED = 23
rng = np.random.default_rng(SEED)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Sobol indices from scratch
#
# **The design.** Take two independent samples of the inputs, matrices $A$ and $B$ with $N$ rows and $k$ columns, and the $k$ hybrids $A_B^{(i)}$: $A$ with its column $i$ replaced by column $i$ of $B$. The notes (section 5) derive
#
# $$\hat S_i = \frac{\tfrac1N\sum_j f(B)_j\,\big(f(A_B^{(i)})_j - f(A)_j\big)}{\hat V} \quad\text{(Saltelli et al. 2010)}, \qquad \hat T_i = \frac{\tfrac1{2N}\sum_j \big(f(A)_j - f(A_B^{(i)})_j\big)^2}{\hat V} \quad\text{(Jansen 1999)},$$
#
# at a cost of $N(k + 2)$ runs of the model.
#
# **The test function.** Ishigami's function, $f(x) = \sin x_1 + a\sin^2x_2 + b\,x_3^4\sin x_1$ with $x_i \sim \mathcal U(-\pi, \pi)$, $a = 7$, $b = 0.1$. Its indices are known in closed form (you derive them in P4): $x_3$ has no effect of its own and a large one together with $x_1$.
#
# Write:
# 1. `to_inputs`: the inverse-CDF transform from the unit cube to the inputs. A *problem* is the dictionary SALib uses: `names`, `bounds` and optionally `dists`; for `"unif"` the bounds are (lower, upper), for `"norm"` they are (mean, standard deviation).
# 2. `pick_freeze`: from a unit-cube sample with $2k$ columns, the matrices $A$, $B$ and the stack of hybrids.
# 3. `sobol_indices`: the two estimators above, with $\hat V$ the variance of $f(A)$ and $f(B)$ together. Subtract the mean of $f(A)$ and $f(B)$ from $f(B)$ first: a constant added to $f$ changes no index, and removing it reduces the scatter of $\hat S_i$.
# 4. `first_order_by_binning`: $S_i$ from any plain sample, as the variance of the bin means of $y$ over quantile bins of $x_i$, divided by the variance of $y$.

# %%
def ishigami(X, a=7.0, b=0.1):
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])

def ishigami_analytic(a=7.0, b=0.1):
    """Variance, first-order and total indices of the Ishigami function (derived in P4)."""
    V1, V2, V13 = 0.5 * (1 + b * np.pi**4 / 5) ** 2, a**2 / 8, 8 * b**2 * np.pi**8 / 225
    V = V1 + V2 + V13
    return V, np.array([V1, V2, 0.0]) / V, np.array([V1 + V13, V2, V13]) / V

ISHIGAMI = dict(num_vars=3, names=["x1", "x2", "x3"], bounds=[[-np.pi, np.pi]] * 3)

def to_inputs(U, problem):
    """Map points of the unit cube, shape (N, k), to the inputs of `problem` through the inverse CDFs."""
    # >>> SOLUTION
    U = np.asarray(U, float)
    X = np.empty_like(U)
    for i, (lo, hi) in enumerate(problem["bounds"]):
        dist = problem.get("dists", ["unif"] * U.shape[1])[i]
        X[:, i] = lo + (hi - lo) * U[:, i] if dist == "unif" else lo + hi * ndtri(U[:, i])
    return X
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pick_freeze(U):
    """Split a unit-cube sample of shape (N, 2k) into A (N, k), B (N, k) and the hybrids AB of shape (k, N, k)."""
    # >>> SOLUTION
    k = U.shape[1] // 2
    A, B = U[:, :k], U[:, k:]
    AB = np.repeat(A[None], k, axis=0)
    for i in range(k):
        AB[i, :, i] = B[:, i]
    return A, B, AB
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sobol_indices(fA, fB, fAB):
    """First-order (Saltelli 2010) and total (Jansen) indices. fA and fB have shape (N,), fAB has shape (k, N)."""
    # >>> SOLUTION
    pooled = np.concatenate([fA, fB])
    f0, V = pooled.mean(), pooled.var()
    return np.mean((fB - f0) * (fAB - fA), axis=1) / V, 0.5 * np.mean((fA - fAB) ** 2, axis=1) / V
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def first_order_by_binning(x, y, bins=32):
    """First-order index of one input from a plain sample: variance of the bin means over the variance of y."""
    # >>> SOLUTION
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    counts = np.bincount(idx, minlength=bins)
    means = np.bincount(idx, weights=y, minlength=bins) / counts
    return float(np.sum(counts * (means - y.mean()) ** 2) / len(y) / y.var())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def run_sobol(model, problem, U):
    """Evaluate the model on the pick-freeze design built from the unit-cube sample U; return (S, T, fA, fB, fAB)."""
    A, B, AB = pick_freeze(U)
    fA, fB = model(to_inputs(A, problem)), model(to_inputs(B, problem))
    fAB = np.array([model(to_inputs(AB[i], problem)) for i in range(A.shape[1])])
    return (*sobol_indices(fA, fB, fAB), fA, fB, fAB)

def bootstrap_halfwidth(fA, fB, fAB, rng, n_boot=200):
    """Half-widths of 95 % intervals of S and T, by resampling the N rows of the design."""
    draws = []
    for _ in range(n_boot):
        j = rng.integers(0, len(fA), len(fA))
        draws.append(np.concatenate(sobol_indices(fA[j], fB[j], fAB[:, j])))
    hw = 1.96 * np.std(draws, axis=0)
    return hw[: len(fAB)], hw[len(fAB):]

V_true, S_true, T_true = ishigami_analytic()
N1 = 2**13
S_rand, T_rand, fA, fB, fAB = run_sobol(ishigami, ISHIGAMI, rng.random((N1, 6)))
hw_S, hw_T = bootstrap_halfwidth(fA, fB, fAB, rng)
S_qmc, T_qmc, *_ = run_sobol(ishigami, ISHIGAMI, qmc.Sobol(6, seed=SEED).random_base2(13))
X_plain = to_inputs(rng.random((2**15, 3)), ISHIGAMI)
y_plain = ishigami(X_plain)
S_bin = np.array([first_order_by_binning(X_plain[:, i], y_plain) for i in range(3)])

results["a1"] = dict(V=float(V_true), S_true=S_true, T_true=T_true, n_runs=N1 * (3 + 2),
                     S_random=S_rand, T_random=T_rand, hw_S=hw_S, hw_T=hw_T, S_qmc=S_qmc, T_qmc=T_qmc, S_binning=S_bin,
                     var_sampled=float(np.var(np.concatenate([fA, fB]))))
print(f"variance: analytic {V_true:.4f}, sampled {results['a1']['var_sampled']:.4f};  model runs {results['a1']['n_runs']}")
print(f"{'':22s}{'x1':>9s}{'x2':>9s}{'x3':>9s}")
for label, v in (("S analytic", S_true), ("S random design", S_rand), ("  half-width (95 %)", hw_S), ("S Sobol' design", S_qmc),
                 ("S by binning", S_bin), ("T analytic", T_true), ("T random design", T_rand), ("  half-width (95 %)", hw_T),
                 ("T Sobol' design", T_qmc)):
    print(f"{label:22s}" + "".join(f"{x:9.4f}" for x in v))

# %% [markdown]
# **Why this estimator of $S_i$.** Sobol's original estimator is a mean of products minus the squared mean, $\hat V_i = \tfrac1N\sum_j f(B)_jf(A_B^{(i)})_j - \hat f_0^2$ (written below with both factors centred, which is its best case). Saltelli's subtracts $f(A)_j$ inside the sum instead. Both are consistent. Compare their scatter over 200 independent random designs of $N = 1024$, with a fourth input added on which the function does not depend at all.

# %%
def sobol_first_original(fA, fB, fAB):
    f0 = np.concatenate([fA, fB]).mean()
    V = np.var(np.concatenate([fA, fB]))
    return np.mean((fB - f0) * (fAB - f0), axis=1) / V

ISHIGAMI_DUMMY = dict(num_vars=4, names=["x1", "x2", "x3", "dummy"], bounds=[[-np.pi, np.pi]] * 4)
spread = []
for _ in range(200):
    S_new, _, fA_, fB_, fAB_ = run_sobol(ishigami, ISHIGAMI_DUMMY, rng.random((1024, 8)))
    spread.append(np.concatenate([S_new, sobol_first_original(fA_, fB_, fAB_)]))
spread = np.std(spread, axis=0)
results["a1"].update(sd_saltelli=spread[:4], sd_original=spread[4:])
print("standard deviation of the estimate of S over 200 designs, N = 1024   (x1, x2, x3, dummy)")
print(f"  Saltelli 2010: {spread[:4]}\n  Sobol' 1993:   {spread[4:]}")

# %% [markdown]
# **Stop and explain.** (i) $x_3$ has $S_3 = 0$ and $T_3 = 0.24$. Say in one sentence each what the two numbers mean for someone who wants to reduce the variance of $f$. (ii) Why does Saltelli's estimator return exactly zero for the dummy input, and the original one does not? For which inputs is the original one no worse? (iii) The binning estimator used no special design. What can it not give you?

# %% [markdown] solution
# **Answer.** (i) $S_3 = 0$: learning $x_3$ exactly, with the other inputs left uncertain, would not reduce the variance of $f$ at all on average, because the mean of $f$ at fixed $x_3$ does not depend on $x_3$. $T_3 = 0.24$: if everything except $x_3$ were known exactly, a quarter of the variance would remain on average; $x_3$ cannot be fixed at a nominal value without changing the answer. The difference is the interaction with $x_1$: $x_3$ sets the size of the effect of $x_1$.
#
# (ii) Saltelli's form averages $f(B)\,(f(A_B^{(i)}) - f(A))$, and the two terms in the bracket are evaluated at points that differ in input $i$ only. For an input that does nothing they are equal row by row, and the estimate is zero whatever the sample. In general the bracket has mean square $2VT_i$, so the error of $\hat S_i$ shrinks with the total effect of the input: the subtraction happens before the averaging. The original estimator averages products of two outputs that each carry the whole variance of $f$; its error does not vanish with the index, and at $N = 1024$ it gives the dummy an index of $\pm 0.03$, enough to rank it above a real input with a small effect. For the influential inputs $x_1$ and $x_2$ the two estimators scatter alike. Screening is about telling small from zero, which is why the 2010 form is the default.
#
# (iii) Total indices and interactions. Binning estimates $\mathbb V[\mathbb E[Y \mid X_i]]$, a one-dimensional conditional mean. The total index needs the conditional mean given all the *other* inputs, a function of $k - 1$ variables, and bins in $k - 1$ dimensions are empty. That is what the pick-freeze design buys. Binning is also biased upwards by about (bins − 1)/$N$ times the unexplained fraction, since the bin means are noisy.

# %% [markdown]
# ## A2. The same with SALib
#
# `SALib.sample.sobol.sample(problem, N, calc_second_order=True)` returns $N(2k + 2)$ rows built from a scrambled Sobol' sequence: $A$, the hybrids $A_B^{(i)}$, the hybrids $B_A^{(i)}$ needed for second-order indices, and $B$. With `calc_second_order=False` it returns the $N(k + 2)$ rows of A1. `SALib.analyze.sobol.analyze` returns `S1`, `ST`, `S2` and bootstrap half-widths `S1_conf`, `ST_conf`, `S2_conf`. It uses the two estimators you have just written.
#
# Run it on the Ishigami function with $N = 2^{12}$ and compare with the analytic indices, including the second-order index of the pair $(x_1, x_3)$.

# %%
N2 = 2**12
# >>> SOLUTION
X2 = salib_sample.sample(ISHIGAMI, N2, calc_second_order=True, seed=SEED)
Si2 = salib_analyze.analyze(ISHIGAMI, ishigami(X2), calc_second_order=True, num_resamples=200, seed=SEED)
# === STUB
#| X2 = ...    # TODO: the SALib sample
#| Si2 = ...   # TODO: the SALib analysis of ishigami(X2)
# <<< END
S13_true = float(T_true[2])           # V_13 / V: the whole of the total effect of x3
results["a2"] = dict(n_runs=len(X2), S1=Si2["S1"], ST=Si2["ST"], S1_conf=Si2["S1_conf"], ST_conf=Si2["ST_conf"],
                     S2_13=float(Si2["S2"][0, 2]), S2_13_conf=float(Si2["S2_conf"][0, 2]), S2_13_true=S13_true,
                     S2_12=float(Si2["S2"][0, 1]))
print(f"model runs: {len(X2)} = N (2k + 2)")
print(f"S1 {Si2['S1']} +- {Si2['S1_conf']}   analytic {S_true}")
print(f"ST {Si2['ST']} +- {Si2['ST_conf']}   analytic {T_true}")
print(f"S2(x1, x3) {Si2['S2'][0, 2]:.4f} +- {Si2['S2_conf'][0, 2]:.4f}   analytic {S13_true:.4f};   S2(x1, x2) {Si2['S2'][0, 1]:+.4f}")

# %% [markdown]
# **Stop and explain.** SALib's half-widths come from a bootstrap over the rows of the design. The design here is a scrambled Sobol' sequence, and the estimates are much closer to the analytic values than the half-widths suggest. Why?

# %% [markdown] solution
# **Answer.** The bootstrap resamples rows as if they were independent draws, and reports the scatter an independent sample of that size would have. The rows of a Sobol' sequence are not independent: they are spread evenly on purpose, and the estimate built from all of them is more accurate than one built from $N$ random points (A5 measures by how much). A bootstrap resample destroys that evenness, so the half-width describes the resamples and not the estimate. It is a conservative statement here, which is the safe direction; an honest error bar for a quasi-Monte Carlo estimate comes from repeating the whole design with independent scrambles.

# %% [markdown]
# ## A3. The retrieval: ten physical inputs
#
# **The retrieval.** The design analysed here is the calibration-based one, in which every link of the chain of Weeks 1.5 to 1.8 appears: the two radiances come from the radiometric calibration (Week 1.6); the band depth is computed from the irradiance spectrum for the nominal in-band filter at normal incidence and refreshed every two minutes (Weeks 1.7 and 1.8); the path terms $t_r$, $t_F$ are modelled for the assumed flight height of 30 m (Week 1.8). Week 1.7 showed that a non-fluorescent reference seen through the same cameras removes the differential calibration term and the two filter terms from this list. That design has a different budget; the method of this lab applies to it unchanged.
#
# **The model.** `retrieval_error` simulates one plot mean of the default scene and returns the error $\hat F - F$ of the retrieved fluorescence.
#
# | Budget term | Input | Distribution | Where the number comes from |
# |---|---|---|---|
# | common calibration | $\varepsilon_c$ | $\mathcal N(0, 2\,\%)$ | spectrometer scale (Week 1.6) |
# | differential calibration | $\varepsilon_d$ | $\mathcal N(0, 0.15\,\%)$ | **assumed**: a calibration that just misses the requirement of 0.145 % (Week 1.6) |
# | filter centre | $\delta\lambda$ | $\mathcal N(0, 2\text{ pm})$ | **assumed**: a filter characterised against the band itself. A tolerance of a tenth of a nanometre would leave nothing else in the budget |
# | angle of incidence | $\theta$ | $\mathcal U(-0.5°, 0.5°)$ | **illustrative**: residual chief-ray angle on the filter at the plot's pixel, for optics that are nearly telecentric; the centre shifts as $\lambda_0\sqrt{1 - \sin^2\theta/n_\text{eff}^2}$ with $n_\text{eff} = 2$ (Week 1.7) |
# | sun angle (timing) | $t$ | $\mathcal U(-1, 1)$ min | time from the nearest update of the depth; the sun rises by 0.15° per minute (**assumed**, as in the stand-in series of Week 1.8) |
# | height | $\delta h$ | $\mathcal N(0, 5\text{ m})$ | **assumed**; true minus assumed height above the target |
# | shade | $f$ | $\mathcal U(0, 0.2)$ | **illustrative**: shaded fraction of pixels classified as sunlit; diffuse share $q = 0.15$ and depth difference $\Delta = 0.035$ as assumed in Week 1.8 |
# | reflectance | $r$ | $\mathcal U(0.2, 0.6)$ | **illustrative**: from soil showing through to dense canopy |
# | noise | $n_\text{in}$, $n_\text{out}$ | $\mathcal N(0, 0.05\,\%$ of the nominal radiance$)$ | 0.5 % per pixel (Week 1.6), mean over 100 pixels |
#
# The band depth against the filter centre, its change with the sun angle and the two absorption coefficients of the path are computed below from `uqcourse.spectra`, the **teaching model** of the oxygen band.
#
# All ten inputs are independent by construction. That is the reason for the parametrisation of the calibration error by its common and differential modes: the errors of the two radiances are strongly correlated, their common and differential parts are not (Week 1.6). A6 returns to this.
#
# First check the model against earlier weeks: its sensitivities at the nominal point (no errors, $r = 0.4$) against the closed forms of Weeks 1.6 to 1.8.

# %%
SCENE = Scene()
L_IN0, L_OUT0 = SCENE.radiances()
D0, SZA0, H_ASSUMED = SCENE.depth, 30.0, 30.0          # band depth, solar zenith angle in degrees, assumed flight height in metres
N_EFF, SUN_RATE = 2.0, 0.15                            # effective index of the filter; degrees per minute (assumed)
Q_DIF, DELTA = 0.15, 0.035                             # diffuse share and depth difference of diffuse light: assumed (Week 1.8)
N_PIX = 100                                            # pixels in the plot mean

# what the model needs from the oxygen band (teaching model), tabulated once
WL = spectra.grid()
E_SUN = spectra.irradiance(WL, SZA0)
_centres = np.arange(759.9, 761.5001, 0.004)
DEPTH_OF_CENTRE = CubicSpline(_centres, [spectra.band_depth(WL, E_SUN, centre_in=c) for c in _centres])
SLOPE = float(DEPTH_OF_CENTRE(spectra.IN_CENTRE, 1) / DEPTH_OF_CENTRE(spectra.IN_CENTRE))            # relative change of d per nm of centre
SUN_SENS = float((spectra.band_depth(WL, spectra.irradiance(WL, SZA0 + 0.5)) - spectra.band_depth(WL, spectra.irradiance(WL, SZA0 - 0.5))) / D0)
DRIFT = -SUN_SENS * SUN_RATE                           # relative change of d per minute with a rising sun
_R_IN = spectra.gaussian_response(WL, spectra.IN_CENTRE)
_T_PATH = spectra.transmittance_path(WL, H_ASSUMED)
KAPPA_R = float(-np.log(spectra.band_mean(WL, E_SUN * _T_PATH, _R_IN) / spectra.band_mean(WL, E_SUN, _R_IN)) / H_ASSUMED)
KAPPA_F = float(-np.log(spectra.band_mean(WL, _T_PATH, _R_IN)) / H_ASSUMED)
print(f"from the teaching model: d changes by {100 * SLOPE:.1f} % per nm of filter centre and by {100 * SUN_SENS:.2f} % per degree of sun zenith angle")
print(f"                         ({100 * DRIFT:.4f} % per minute); path absorption {KAPPA_R:.2e} (reflected) and {KAPPA_F:.2e} (fluorescence) per metre")

NAMES = ["eps_c", "eps_d", "dlam_pm", "theta_deg", "t_min", "dh", "shade", "r", "n_in", "n_out"]
K = len(NAMES)
TERMS = {"common calibration": [0], "differential calibration": [1], "filter centre": [2], "angle of incidence": [3],
         "sun angle (timing)": [4], "height": [5], "shade": [6], "reflectance": [7], "noise": [8, 9]}

def make_problem(u_c=0.02, u_d=0.0015, u_lam=2.0, theta_max=0.5, u_h=5.0,
                 noise_in=0.005 / np.sqrt(N_PIX), noise_out=0.005 / np.sqrt(N_PIX)):
    """SALib problem for the retrieval. The noise arguments are relative to the nominal radiance of each band."""
    return dict(num_vars=K, names=NAMES,
                bounds=[[0.0, u_c], [0.0, u_d], [0.0, u_lam], [-theta_max, theta_max], [-1.0, 1.0], [0.0, u_h], [0.0, 0.2], [0.2, 0.6],
                        [0.0, noise_in * L_IN0], [0.0, noise_out * L_OUT0]],
                dists=["norm", "norm", "norm", "unif", "unif", "norm", "unif", "unif", "norm", "norm"])

def input_moments(problem):
    """Mean and standard deviation of every input of a problem."""
    b = np.array(problem["bounds"], float)
    unif = np.array([d == "unif" for d in problem.get("dists", ["unif"] * len(b))])
    return np.where(unif, b.mean(axis=1), b[:, 0]), np.where(unif, (b[:, 1] - b[:, 0]) / np.sqrt(12), b[:, 1])

def retrieval_error(X, drift=DRIFT):
    """Error of the retrieved fluorescence, F_hat - F, for rows of the ten inputs in the order of NAMES."""
    eps_c, eps_d, dlam_pm, theta, t_min, dh, shade, r, n_in, n_out = np.asarray(X, float).T
    E_out, F = SCENE.E_out, SCENE.F
    # the scene at the moment of the measurement, as this pixel sees it
    centre = spectra.shifted_centre(spectra.IN_CENTRE + 1e-3 * dlam_pm, theta, N_EFF)       # the filter as it is, at this angle
    d_now = D0 * DEPTH_OF_CENTRE(centre) / DEPTH_OF_CENTRE(spectra.IN_CENTRE) * (1 + drift * t_min)
    d_dir, d_dif = d_now - Q_DIF * DELTA, d_now + (1 - Q_DIF) * DELTA
    sunlit = 1.0 - shade
    c = r * E_out / np.pi
    refl_out = c * (sunlit * (1 - Q_DIF) + Q_DIF)               # a shaded part receives diffuse light only
    refl_in = c * (sunlit * (1 - Q_DIF) * d_dir + Q_DIF * d_dif)
    h = H_ASSUMED + dh
    L_in = refl_in * np.exp(-KAPPA_R * h) + F * np.exp(-KAPPA_F * h)    # oxygen between target and sensor
    L_out = refl_out + F
    # the measurement
    L_in_hat = L_in * (1 + eps_c + eps_d / 2) + n_in
    L_out_hat = L_out * (1 + eps_c - eps_d / 2) + n_out
    # the retrieval: depth for the nominal filter at the last update, path terms for the assumed height
    t_r, t_F = np.exp(-KAPPA_R * H_ASSUMED), np.exp(-KAPPA_F * H_ASSUMED)
    return (L_in_hat - D0 * t_r * L_out_hat) / (t_F - D0 * t_r) - F

def gradient(model, x, scale):
    """Central-difference gradient of the model at x, with steps of 1e-4 of `scale` per input."""
    g = np.empty(len(x))
    for i in range(len(x)):
        step = np.zeros(len(x)); step[i] = 1e-4 * scale[i]
        g[i] = (model((x + step)[None])[0] - model((x - step)[None])[0]) / (2 * step[i])
    return g

PROBLEM = make_problem()
MEAN, SD = input_moments(PROBLEM)
x_nominal = np.array([0, 0, 0, 0, 0, 0, 0, 0.4, 0, 0.0])
c_nominal = gradient(retrieval_error, x_nominal, SD)
G0 = SCENE.r * SCENE.E_in / (np.pi * (1 - D0))                       # the gain G of Week 1.7
c_earlier = np.array([SCENE.F, (L_IN0 + D0 * L_OUT0) / (2 * (1 - D0)), 1e-3 * SLOPE * G0, 0.0, DRIFT * G0,
                      -(G0 * KAPPA_R + SCENE.F * KAPPA_F / (1 - D0)), Q_DIF * (1 - Q_DIF) * DELTA * SCENE.r * SCENE.E_out / (np.pi * (1 - D0)),
                      0.0, 1 / (1 - D0), -D0 / (1 - D0)])
angle_curve = {str(th): float(retrieval_error(np.where(np.arange(K) == 3, th, x_nominal)[None])[0]) for th in (-0.5, -0.25, 0.0, 0.25, 0.5)}
results["a3"] = dict(slope_per_nm=SLOPE, sun_sens_per_deg=SUN_SENS, drift_per_min=DRIFT, kappa_r=KAPPA_R, kappa_F=KAPPA_F,
                     c_nominal=c_nominal, c_earlier=c_earlier, error_at_nominal=float(retrieval_error(x_nominal[None])[0]), angle_curve=angle_curve)
print(f"\n{'input':10s}{'model':>10s}{'Weeks 1.6-1.8':>15s}")
for n, a, b in zip(NAMES, c_nominal, c_earlier):
    print(f"{n:10s}{a:10.4f}{b:15.4f}")
print("error of F against the angle of incidence, all else nominal:", {k: round(v, 4) for k, v in angle_curve.items()})

# %% [markdown]
# The sensitivities are within 2 % of the closed forms of Weeks 1.6 to 1.8 (the path transmittances in the denominator of the retrieval account for the difference). Two of them are zero. The sensitivity to $r$ vanishes because with no errors present the retrieval is exact for every reflectance. The sensitivity to $\theta$ vanishes because the filter shifts with $\theta^2$: the error is the same for $+0.5°$ and $-0.5°$, and it is not small.
#
# **The linearised budget.** Write `linear_budget`: the GUM budget of Week 1.1 at the **means** of the inputs, that is sensitivities $c_i$ by central differences and contributions $|c_i|u_i$.
#
# **Regression.** Write `src_squared`: fit $y$ by least squares on the standardised inputs and return the squared standardised regression coefficients $(b_i\,u_i)^2/\mathbb V[y]$ and the coefficient of determination $R^2$. This is the cheapest global measure: it needs one plain sample and no design. For independent inputs the squared coefficients sum to $R^2$, the fraction of the variance that a linear model explains.
#
# **The Sobol analysis.** Run SALib with $N = 2^{13}$ and `calc_second_order=False` (the `dists` entry of the problem tells it which inputs are normal), and your own estimators on a scrambled Sobol' design of the same $N$, as a check of both.

# %%
def linear_budget(model, problem):
    """Return (c, contributions |c| u, combined standard uncertainty) at the input means."""
    # >>> SOLUTION
    mean, sd = input_moments(problem)
    c = gradient(model, mean, sd)
    contrib = np.abs(c) * sd
    return c, contrib, float(np.sqrt(np.sum(contrib**2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def src_squared(X, y, problem):
    """Squared standardised regression coefficients of y on the inputs, and R^2 of the linear fit."""
    # >>> SOLUTION
    mean, sd = input_moments(problem)
    design = np.column_stack([np.ones(len(y)), (X - mean) / sd])
    b, *_ = np.linalg.lstsq(design, y, rcond=None)
    return b[1:] ** 2 / y.var(), float(1 - np.var(y - design @ b) / y.var())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def by_term(values):
    """Sum per-input values into budget terms (the two noise inputs are additive and do not interact with each other)."""
    return {name: float(np.sum(np.asarray(values)[idx])) for name, idx in TERMS.items()}

def ranking(term_values):
    return sorted(term_values, key=term_values.get, reverse=True)

N3 = 2**13
c_lin, contrib_lin, u_lin = linear_budget(retrieval_error, PROBLEM)
X_mc = to_inputs(qmc.Sobol(K, seed=SEED + 2).random_base2(15), PROBLEM)          # a plain sample, used again below
y_mc = retrieval_error(X_mc)
src2, r2 = src_squared(X_mc, y_mc, PROBLEM)
# >>> SOLUTION
X3 = salib_sample.sample(PROBLEM, N3, calc_second_order=False, seed=SEED)
Y3 = retrieval_error(X3)
Si3 = salib_analyze.analyze(PROBLEM, Y3, calc_second_order=False, num_resamples=200, seed=SEED)
S_own, T_own, *_ = run_sobol(retrieval_error, PROBLEM, qmc.Sobol(2 * K, seed=SEED + 1).random_base2(13))
# === STUB
#| X3 = ...      # TODO: SALib sample for PROBLEM, calc_second_order=False
#| Y3 = ...      # TODO: the model on it
#| Si3 = ...     # TODO: SALib analysis
#| S_own, T_own, *_ = ...   # TODO: run_sobol on qmc.Sobol(2 * K, seed=SEED + 1).random_base2(13)
# <<< END
mean_err, sd_err = float(y_mc.mean()), float(y_mc.std())
share_lin = contrib_lin**2 / sd_err**2                   # linearised contributions as fractions of the true variance
terms_S, terms_T, terms_lin, terms_src = by_term(Si3["S1"]), by_term(Si3["ST"]), by_term(share_lin), by_term(src2)
results["a3"].update(n_runs=len(X3), mean=mean_err, sd=sd_err, c_lin=c_lin, contrib_lin=contrib_lin, share_lin=share_lin, u_lin=u_lin,
                     lin_fraction=float(u_lin**2 / sd_err**2), src2=src2, r2=r2,
                     S1=Si3["S1"], ST=Si3["ST"], S1_conf=Si3["S1_conf"], ST_conf=Si3["ST_conf"], S_own=S_own, T_own=T_own,
                     sum_S1=float(Si3["S1"].sum()), sum_ST=float(Si3["ST"].sum()),
                     terms_S1=terms_S, terms_ST=terms_T, terms_linear=terms_lin, terms_src=terms_src,
                     rank_S1=ranking(terms_S), rank_ST=ranking(terms_T), rank_linear=ranking(terms_lin))
print(f"error of F: mean {mean_err:+.4f} ({100 * mean_err / SCENE.F:.1f} % of F), standard deviation {sd_err:.4f} ({100 * sd_err / SCENE.F:.1f} % of F)")
print(f"linearised budget: {u_lin:.4f}, which is {100 * u_lin**2 / sd_err**2:.1f} % of the variance; linear regression: R2 = {r2:.3f}")
print(f"Sobol analysis: {len(X3)} runs = N (k + 2)")
print(f"\n{'input':10s}{'c at mean':>11s}{'|c|u':>9s}{'(|c|u)2/V':>11s}{'SRC2':>8s}{'S1':>8s}{'+-':>7s}{'ST':>8s}{'+-':>7s}{'S own':>8s}{'T own':>8s}")
for i, n in enumerate(NAMES):
    print(f"{n:10s}{c_lin[i]:11.4f}{contrib_lin[i]:9.4f}{share_lin[i]:11.3f}{src2[i]:8.3f}{Si3['S1'][i]:8.3f}{Si3['S1_conf'][i]:7.3f}"
          f"{Si3['ST'][i]:8.3f}{Si3['ST_conf'][i]:7.3f}{S_own[i]:8.3f}{T_own[i]:8.3f}")
print(f"{'sum':10s}{'':20s}{share_lin.sum():11.3f}{src2.sum():8.3f}{Si3['S1'].sum():8.3f}{'':7s}{Si3['ST'].sum():8.3f}")
print(f"\n{'budget term':28s}{'linear':>8s}{'S1':>8s}{'ST':>8s}")
for name in ranking(terms_T):
    print(f"{name:28s}{terms_lin[name]:8.3f}{terms_S[name]:8.3f}{terms_T[name]:8.3f}")
print("rank by linearised budget:", results["a3"]["rank_linear"])
print("rank by S1:               ", results["a3"]["rank_S1"])
print("rank by ST:               ", results["a3"]["rank_ST"])

# %% [markdown]
# **Where the linear picture fails.** Three experiments on the plain sample `X_mc`, `y_mc` ($2^{15}$ points):
# 1. the conditional mean of the error against the angle of incidence and against the reflectance (bin means; plotted), and the first-order index of the angle by `first_order_by_binning`, which needs no design;
# 2. the standard deviation of the error for a fixed reflectance of 0.2, 0.4 and 0.6: write `moments_given`, which fixes one input and returns the mean and the standard deviation over the others;
# 3. the mean error with the shaded fraction fixed at zero, and with the angle fixed at zero.

# %%
def bin_means(x, y, bins=16):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    return np.bincount(idx, weights=x) / np.bincount(idx), np.bincount(idx, weights=y) / np.bincount(idx)

def moments_given(i, value):
    """Mean and standard deviation of the error with input i fixed at `value`, over the plain sample of the other inputs."""
    # >>> SOLUTION
    X = X_mc.copy()
    X[:, i] = value
    y = retrieval_error(X)
    return float(y.mean()), float(y.std())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

S_theta_binned = first_order_by_binning(X_mc[:, 3], y_mc)
cond_r = {r_value: moments_given(7, r_value) for r_value in (0.2, 0.4, 0.6)}
mean_no_shade, mean_no_angle = moments_given(6, 0.0)[0], moments_given(3, 0.0)[0]
results["a3"].update(S_theta_binned=S_theta_binned, sd_given_r={str(k): v[1] for k, v in cond_r.items()},
                     mean_given_r={str(k): v[0] for k, v in cond_r.items()}, mean_no_shade=mean_no_shade, mean_no_angle=mean_no_angle,
                     corr_theta=float(np.corrcoef(X_mc[:, 3], y_mc)[0, 1]))
print(f"angle of incidence: correlation with the error {results['a3']['corr_theta']:+.4f}, SRC2 {src2[3]:.4f},"
      f" first-order index by binning {S_theta_binned:.3f} (SALib {Si3['S1'][3]:.3f})")
for r_value, (m_, s_) in cond_r.items():
    print(f"r = {r_value}: mean error {m_:+.4f}, standard deviation {s_:.4f} ({100 * s_ / SCENE.F:.1f} % of F)")
print(f"mean error {mean_err:+.4f};  with the angle fixed at zero {mean_no_angle:+.4f} (shade alone);  with no shade {mean_no_shade:+.4f} (angle alone)")
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
for ax, i, label in zip(axes, (3, 7), ("angle of incidence (degrees)", "reflectance")):
    ax.plot(*bin_means(X_mc[:, i], y_mc), "o-", label="mean error given the input")
    ax.plot(MEAN[i] + np.array([-1.7, 1.7]) * SD[i], mean_err + c_lin[i] * np.array([-1.7, 1.7]) * SD[i], "--", label="tangent at the input means")
    ax.set_xlabel(label)
axes[0].set_ylabel("error of F"); axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (i) The linearised budget and the regression both give the angle of incidence a share of zero. Sobol gives it 11 % of the variance. Which property of the response produces the disagreement, and is it an interaction? (ii) Reflectance has a first-order index near zero and a total index of several percent. Which of the two rankings answers "what should I measure better", and which answers "what may I leave out of the budget"? What does the table of conditional standard deviations tell you to do about reflectance? (iii) Name two things in the output above that neither the linearised budget nor the Sobol indices report.

# %% [markdown] solution
# **Answer.** (i) The response to the angle is even: the filter moves to shorter wavelengths whichever way the ray is tilted, so the error goes as $\theta^2$. At the mean of the input, $\theta = 0$, the tangent is flat, and a straight line fitted over the symmetric range is flat too: derivative and correlation are both zero. The variance of $\theta^2$ is not. It is not an interaction: the effect belongs to $\theta$ alone, its first-order and total indices agree, and the one-dimensional conditional mean (the left panel) shows all of it. What failed is linearity in one input, and the failure is total because the input is centred on the stationary point. The same term at the edge of the field, say $\theta \sim \mathcal U(1.5°, 2.5°)$, would be monotone and a linear budget would find it.
#
# (ii) The first-order index is the expected fraction of the variance removed by learning that input exactly: it ranks what to measure better, one input at a time. The total index is the fraction that remains on average if everything *else* is learned: an input may be left out of the budget (fixed at a nominal value) only if its total index is negligible. Reflectance fails the second test. It carries almost no variance by itself, yet every term whose gain is the reflected radiance is proportional to it: the differential calibration, the filter centre, the angle, the timing, the shade and most of the height term. The standard deviation of the error is 0.13 for a dark plot and 0.31 for a bright one. So: do not report one budget for the flight. Report the uncertainty conditional on reflectance, which is known per pixel from the continuum band.
#
# (iii) First, the mean error. It is $+0.03$ here and looks harmless, and it is the sum of $+0.12$ from shade and $-0.09$ from the angle: two one-sided effects, each larger than most terms of the budget, which nearly cancel for this choice of ranges and would not for another. (They do not add exactly: shade lowers the reflected radiance that the angle error multiplies.) A variance-based quantity reports neither. Second, the shape of the output distribution and anything that depends on it: the two one-sided terms make it skewed, and a coverage interval has to come from the propagated sample (Week 1.1, GUM Supplement 1), not from $\pm 2u$. Indices allocate variance; they say nothing about bias or tails.

# %% [markdown]
# ## A4. Through an emulator
#
# The retrieval formula costs a microsecond, so the runs above were free. A radiative-transfer model in its place would cost minutes per run, and the analysis would have to go through a surrogate trained on a few hundred runs. Rehearse that here, where the truth is available.
#
# **Gaussian process.** Write `fit_emulator`: a `GaussianProcessRegressor` on the standardised inputs, with kernel `ConstantKernel * RBF` with one length scale per input, plus a small `WhiteKernel`, and `normalize_y=True`. Train it on $n = 32, 64, 128, 256$ runs (a scrambled Sobol' design pushed through `to_inputs`), and for each report on 2000 fresh runs: the root-mean-square error, $1 - Q^2 = \text{MSE}/\mathbb V[y]$, the coverage of the 95 % predictive interval, and the largest difference between the total indices computed through the emulator (its predictive mean on the SALib sample `X3`) and the direct ones.
#
# The two noise inputs are kept as emulator inputs so that the comparison is like for like. With an expensive model they would be left out and added analytically, since they are additive by construction.

# %%
def standardise(X, problem=None):
    mean, sd = input_moments(PROBLEM if problem is None else problem)
    return (np.asarray(X, float) - mean) / sd

def fit_emulator(X, y):
    """Gaussian-process emulator of the model on standardised inputs (anisotropic RBF kernel)."""
    # >>> SOLUTION
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.full(X.shape[1], 3.0), (0.3, 300.0)) + WhiteKernel(1e-6, (1e-10, 1e-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # length scales at their upper bound: inputs in which the model is linear
        return GaussianProcessRegressor(kernel, normalize_y=True, random_state=0).fit(standardise(X), y)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

X_val = to_inputs(rng.random((2000, K)), PROBLEM)
y_val = retrieval_error(X_val)
results["a4"] = {"curve": {}}
print(f"{'runs':>5s}{'RMSE':>10s}{'% of F':>8s}{'1 - Q2':>10s}{'coverage':>10s}{'max |dST|':>11s}{'same ranking':>14s}")
for m in (5, 6, 7, 8):
    X_tr = to_inputs(qmc.Sobol(K, seed=SEED + 3).random_base2(m), PROBLEM)
    gp = fit_emulator(X_tr, retrieval_error(X_tr))
    # >>> SOLUTION
    mu, sd_pred = gp.predict(standardise(X_val), return_std=True)
    rmse = float(np.sqrt(np.mean((mu - y_val) ** 2)))
    q2 = 1 - rmse**2 / y_val.var()
    coverage = float(np.mean(np.abs(mu - y_val) < 1.96 * sd_pred))
    Y_gp = gp.predict(standardise(X3))
    Si_gp = salib_analyze.analyze(PROBLEM, Y_gp, calc_second_order=False, num_resamples=50, seed=SEED)
    # === STUB
    #| rmse, q2, coverage = ...   # TODO: on (X_val, y_val)
    #| Y_gp = ...                 # TODO: emulator mean on the SALib sample X3
    #| Si_gp = ...                # TODO: SALib analysis of Y_gp
    # <<< END
    d_ST = float(np.max(np.abs(Si_gp["ST"] - Si3["ST"])))
    rank_gp = ranking(by_term(Si_gp["ST"]))
    same = rank_gp == results["a3"]["rank_ST"]
    results["a4"]["curve"][str(2**m)] = dict(rmse=rmse, one_minus_q2=float(1 - q2), coverage=coverage, max_dST=d_ST, same_ranking=bool(same), rank_ST=rank_gp,
                                             mean=float(Y_gp.mean()), sd=float(Y_gp.std()), S1=Si_gp["S1"], ST=Si_gp["ST"])
    print(f"{2**m:5d}{rmse:10.5f}{100 * rmse / SCENE.F:8.3f}{1 - q2:10.2e}{coverage:10.3f}{d_ST:11.5f}{str(same):>14s}")
print("ranking through the emulator with 32 runs:", results["a4"]["curve"]["32"]["rank_ST"])
print("length scales of the last emulator, in input standard deviations:", np.round(gp.kernel_.k1.k2.length_scale, 1))

# %% [markdown]
# **Polynomial chaos.** In an orthonormal polynomial basis (Hermite polynomials for the normal inputs, Legendre polynomials for the uniform ones, both in the standardised input) the coefficients *are* the ANOVA decomposition: the mean is the coefficient of the constant, the variance is the sum of the squares of all the others, and a Sobol index is a partial sum of squares (notes, section 7). No sampling is needed once the coefficients are known.
#
# The basis and the least-squares fit are given. Write `pce_indices`. Then compare a total degree of 2 (66 coefficients, fitted on 256 runs) with a total degree of 3 (286 coefficients, fitted on 1024 runs), and read the five largest interaction terms off the coefficients.

# %%
IS_NORMAL = np.array([d == "norm" for d in PROBLEM["dists"]])

def multi_indices(degree, k=K):
    """All multi-indices of k inputs with total degree <= degree."""
    return [alpha for alpha in itertools.product(range(degree + 1), repeat=k) if sum(alpha) <= degree]

def orthonormal(z, normal, degree):
    """Orthonormal polynomial of the given degree (0 to 3) in a standardised input (zero mean, unit variance)."""
    if normal:                                   # Hermite
        return [np.ones_like(z), z, (z**2 - 1) / np.sqrt(2), (z**3 - 3 * z) / np.sqrt(6)][degree]
    x = z / np.sqrt(3)                           # Legendre on [-1, 1]
    return [np.ones_like(z), np.sqrt(3) * x, np.sqrt(5) * (3 * x**2 - 1) / 2, np.sqrt(7) * (5 * x**3 - 3 * x) / 2][degree]

def pce_design(Z, multi):
    return np.column_stack([np.prod([orthonormal(Z[:, j], IS_NORMAL[j], a) for j, a in enumerate(alpha) if a], axis=0)
                            if any(alpha) else np.ones(len(Z)) for alpha in multi])

def pce_indices(coef, multi):
    """Mean, variance, first-order and total indices from the coefficients of an orthonormal expansion."""
    # >>> SOLUTION
    active = np.array(multi) > 0                                     # which inputs each basis function involves
    var = float(np.sum(coef[1:] ** 2))
    k = active.shape[1]
    S = np.array([np.sum(coef[active[:, j] & (active.sum(axis=1) == 1)] ** 2) for j in range(k)]) / var
    T = np.array([np.sum(coef[active[:, j]] ** 2) for j in range(k)]) / var
    return float(coef[0]), var, S, T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pce_interactions(coef, multi, top=5):
    """The largest partial variances of groups of two or more inputs, as fractions of the variance."""
    groups = {}
    for a, alpha in zip(coef, multi):
        members = tuple(NAMES[j] for j, deg in enumerate(alpha) if deg)
        if len(members) >= 2:
            groups[members] = groups.get(members, 0.0) + a**2
    var = np.sum(coef[1:] ** 2)
    return sorted(((v / var, g) for g, v in groups.items()), reverse=True)[:top]

results["a4"]["pce"] = {}
for degree, m in ((2, 8), (3, 10)):
    multi = multi_indices(degree)
    X_tr = to_inputs(qmc.Sobol(K, seed=SEED + 3).random_base2(m), PROBLEM)
    coef, *_ = np.linalg.lstsq(pce_design(standardise(X_tr), multi), retrieval_error(X_tr), rcond=None)
    pce_mean, pce_var, S_pce, T_pce = pce_indices(coef, multi)
    rmse_pce = float(np.sqrt(np.mean((pce_design(standardise(X_val), multi) @ coef - y_val) ** 2)))
    inter = pce_interactions(coef, multi)
    results["a4"]["pce"][str(degree)] = dict(
        n_terms=len(multi), n_runs=2**m, rmse=rmse_pce, one_minus_q2=float(rmse_pce**2 / y_val.var()), mean=pce_mean, sd=float(np.sqrt(pce_var)),
        S1=S_pce, ST=T_pce, max_dST=float(np.max(np.abs(T_pce - Si3["ST"]))), max_dST_own=float(np.max(np.abs(T_pce - T_own))),
        same_ranking=bool(ranking(by_term(T_pce)) == results["a3"]["rank_ST"]), rank_ST=ranking(by_term(T_pce)),
        interactions=[[" x ".join(g), float(v)] for v, g in inter], sum_S1=float(S_pce.sum()))
    print(f"degree {degree}: {len(multi)} terms, {2**m} runs: RMSE {rmse_pce:.5f} ({100 * rmse_pce / SCENE.F:.2f} % of F),"
          f" 1 - Q2 = {rmse_pce**2 / y_val.var():.1e};  mean {pce_mean:+.4f}, standard deviation {np.sqrt(pce_var):.4f}"
          f"  (direct: {mean_err:+.4f}, {sd_err:.4f})")
    print(f"   S1 {S_pce}\n   ST {T_pce}\n   largest difference from the direct total indices: {results['a4']['pce'][str(degree)]['max_dST']:.4f};"
          f" same ranking: {results['a4']['pce'][str(degree)]['same_ranking']}")
print("largest interaction terms (degree 3): " + "; ".join(f"{' x '.join(g)} {v:.4f}" for v, g in inter))

# %% [markdown]
# **Stop and explain.** (i) State the emulator's own error in the unit that matters for a sensitivity analysis. (ii) With 32 runs the emulator ranks the filter centre second and shade fifth; the direct analysis has the angle second and shade third. Is the emulator's ranking wrong? What would you check on a model you cannot run a hundred thousand times? (iii) The degree-2 polynomial has a far larger error than the Gaussian process at 256 runs and would not improve with more runs. Why, and does it matter? (iv) The coverage of the Gaussian process's 95 % intervals is not 95 % in every row. Does that invalidate the indices?

# %% [markdown] solution
# **Answer.** (i) As a fraction of the output variance: $1 - Q^2$ on runs the emulator has not seen. Indices computed through the emulator are indices of the emulator; the part of the variance it does not reproduce is not attributed to any input. Here it is 2 % with 32 runs, 0.1 % with 64 and $10^{-4}$ with 128. Once $1 - Q^2$ is below about $10^{-3}$, that part is smaller than the sampling error of the Sobol estimators themselves (their half-widths are several thousandths), and the emulator adds nothing to the uncertainty of the ranking.
#
# (ii) It is not wrong; it is unresolved, and the table says so. The terms ranked second to fifth (angle 0.121, shade 0.112, noise 0.111, filter centre 0.104) lie within 0.02 of each other, and an emulator that leaves 2 % of the variance unexplained moves total indices by up to 0.03. It finds the leader and the tail, and cannot order the middle. The honest report is "one dominant term, four tied". What can be checked without the truth: $Q^2$ and the coverage of the predictive intervals on held-out runs or by leave-one-out; the stability of the indices when the training set grows or is redrawn; and whether the gaps between ranked terms are larger than that instability. Terms whose indices differ by less than the emulator's unexplained variance fraction plus the estimator's half-width are tied. The retrieval is also an easy case, smooth and nearly bilinear; a model with thresholds or saturation needs more runs and will say so through a poor $Q^2$.
#
# (iii) It is a truncation error, not an estimation error. The model contains products of three inputs: reflectance times the square of the angle, reflectance times shade times a calibration error. A polynomial of total degree 2 cannot represent them (its list of interactions has no angle term at all); more runs fit the 66 coefficients better and leave that residual, 1 % of the variance, where it is. With only 256 runs the missing terms also leak into the fitted coefficients, because the basis functions are orthogonal under the distribution and not on a finite sample: the index of the in-band noise comes out at 0.043 instead of 0.056. Degree 3 removes nearly all of it ($1 - Q^2 = 4\times10^{-5}$), at the price of 286 coefficients and four times the runs: the number of terms grows as $\binom{k + p}{p}$. The Gaussian process is not truncated and keeps improving. Does it matter? For the leader and the tail, no. For the tied middle, yes: the degree-2 expansion swaps two of them. It would matter more for a tail probability.
#
# (iv) No. The indices use the predictive mean only, and its error is what $1 - Q^2$ measures. The coverage says whether the emulator's own statement of uncertainty can be trusted, which matters when that uncertainty is propagated into the indices (by drawing functions from the posterior) or used to decide where to run the model next. With a deterministic model and a few dozen runs the length scales are poorly determined and the intervals are unreliable in either direction; Week 2.1 treats the diagnostics.

# %% [markdown]
# ## A5. Quasi-Monte Carlo against plain Monte Carlo
#
# Forward propagation alone: the mean and the variance of the error of $F$ from $N$ runs. Compare plain random sampling with scrambled Sobol' points, both pushed through `to_inputs`, for $N = 2^6, \dots, 2^{14}$. For each $N$ repeat 40 times with fresh randomness and compute the root-mean-square error of the two estimates against a reference from $2^{20}$ Sobol' points. Fit the slope of $\log$ RMSE against $\log N$.

# %%
# >>> SOLUTION
ref = np.array([[y.mean(), y.var()] for y in (retrieval_error(to_inputs(qmc.Sobol(K, seed=SEED + 10 + s).random_base2(20), PROBLEM)) for s in range(3))])
mean_ref, var_ref = ref.mean(axis=0)
# === STUB
#| mean_ref, var_ref = ...   # TODO: reference mean and variance from 2**20 scrambled Sobol' points (average a few scrambles)
# <<< END
powers = np.arange(6, 15)
rmse = []
for m in powers:
    err = []
    for _ in range(40):
        # >>> SOLUTION
        y_mc_ = retrieval_error(to_inputs(rng.random((2**m, K)), PROBLEM))
        y_q = retrieval_error(to_inputs(qmc.Sobol(K, seed=rng).random_base2(m), PROBLEM))
        # === STUB
        #| y_mc_ = ...  # TODO: the model on 2**m plain random points
        #| y_q = ...    # TODO: the model on 2**m scrambled Sobol' points, freshly scrambled (seed=rng)
        # <<< END
        err.append([y_mc_.mean() - mean_ref, y_mc_.var() - var_ref, y_q.mean() - mean_ref, y_q.var() - var_ref])
    rmse.append(np.sqrt(np.mean(np.square(err), axis=0)))
rmse = np.array(rmse)
slopes = [float(np.polyfit(powers * np.log(2), np.log(rmse[:, j]), 1)[0]) for j in range(4)]
labels = ["mc_mean", "mc_var", "qmc_mean", "qmc_var"]
results["a5"] = dict(N=(2**powers).tolist(), mean_ref=float(mean_ref), var_ref=float(var_ref), sd_ref=float(np.sqrt(var_ref)),
                     rmse={lab: rmse[:, j] for j, lab in enumerate(labels)}, slopes=dict(zip(labels, slopes)),
                     gain_mean_4096=float(rmse[6, 0] / rmse[6, 2]), gain_var_4096=float(rmse[6, 1] / rmse[6, 3]),
                     mc_mean_theory_4096=float(np.sqrt(var_ref / 4096)),
                     runs_mc_for_qmc_4096=float(var_ref / rmse[6, 2] ** 2))
print(f"reference: mean {mean_ref:+.5f}, standard deviation {np.sqrt(var_ref):.5f}")
print(f"{'N':>6s}{'MC mean':>11s}{'QMC mean':>11s}{'MC var':>11s}{'QMC var':>11s}")
for m, row in zip(powers, rmse):
    print(f"{2**m:6d}{row[0]:11.2e}{row[2]:11.2e}{row[1]:11.2e}{row[3]:11.2e}")
print("slopes:", {k: round(v, 2) for k, v in results["a5"]["slopes"].items()})
print(f"at N = 4096: plain Monte Carlo error of the mean {rmse[6, 0]:.2e} (sigma / sqrt N = {results['a5']['mc_mean_theory_4096']:.2e});"
      f" quasi-Monte Carlo is better by a factor {results['a5']['gain_mean_4096']:.0f} for the mean and {results['a5']['gain_var_4096']:.0f} for the variance")
print(f"plain Monte Carlo would need {results['a5']['runs_mc_for_qmc_4096']:.1e} runs for the error of the mean that 4096 Sobol' points reach")
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for j, (lab, style) in enumerate(zip(["MC, mean", "MC, variance", "QMC, mean", "QMC, variance"], ["o-", "s-", "o--", "s--"])):
    ax.loglog(2**powers, rmse[:, j], style, label=lab)
ax.set_xlabel("model runs N"); ax.set_ylabel("root-mean-square error"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Plain Monte Carlo converges as $N^{-1/2}$ in any dimension. Why does the Sobol' sequence do so much better on this ten-dimensional problem, and what in the results of A3 told you in advance that it would? When would you expect the advantage to disappear?

# %% [markdown] solution
# **Answer.** A Sobol' sequence fills every one-dimensional and low-dimensional projection of the cube far more evenly than random points do. The integration error of quasi-Monte Carlo is driven by how the integrand varies, and for a function that is a sum of one-dimensional terms only the one-dimensional projections matter, where the first $2^m$ points of a Sobol' sequence are perfectly stratified. A3 showed that about 94 % of the variance of the error is additive (the first-order indices sum to 0.94) and A4 that almost all the rest sits in two-input terms: the *effective dimension* of the problem is between one and two, whatever the nominal dimension. Scrambling then turns the deterministic points into an unbiased estimator whose error can be estimated from a few replicates, as was done here.
#
# The advantage shrinks when the variance sits in high-order interactions of many inputs, when the integrand is discontinuous (an indicator, as in a tail probability or a coverage), and when $N$ is not a power of two for a Sobol' sequence. It does not turn into a disadvantage: the variance of a scrambled-net estimate is bounded by a fixed multiple of the Monte Carlo variance.

# %% [markdown]
# ## A6. Correlated inputs and Shapley effects
#
# Everything so far rests on independent inputs. The calibration certificate of Week 1.6 does not come in that form. It says: each radiance has a relative error with standard deviation 2 %, and the two errors are almost the same. In terms of the two modes, $e_\text{in} = \varepsilon_c + \varepsilon_d/2$ and $e_\text{out} = \varepsilon_c - \varepsilon_d/2$, so that
#
# $$\mathbb V[e_\text{in}] = \mathbb V[e_\text{out}] = u_c^2 + u_d^2/4, \qquad \mathrm{Cov}(e_\text{in}, e_\text{out}) = u_c^2 - u_d^2/4 .$$
#
# This part asks what the indices mean when the analysis is done in the inputs $(e_\text{in}, e_\text{out})$.
#
# **Definitions that survive dependence** (notes, section 8). For a subset $u$ of the inputs let $c(u) = \mathbb V\big[\mathbb E[Y \mid X_u]\big]/\mathbb V[Y]$, the fraction of the variance explained by knowing $X_u$. Then
# - the *full* first-order index is $c(\{i\})$: it includes what $X_i$ tells about the inputs correlated with it;
# - the total index is $1 - c(\text{all but } i)$: the fraction left when everything else is known;
# - the **Shapley effect** averages the gain $c(u \cup \{i\}) - c(u)$ over all orders in which the inputs can be learned:
# $$\mathrm{Sh}_i = \sum_{u \subseteq \{1..k\} \setminus \{i\}} \frac{|u|!\,(k - |u| - 1)!}{k!}\,\big[c(u \cup \{i\}) - c(u)\big] .$$
# The Shapley effects are non-negative and sum to one, with or without dependence.
#
# **Estimating $c(u)$.** Draw $X$ from the joint distribution, and $X'$ which keeps $X_u$ and redraws the other inputs *from their conditional distribution given $X_u$*. Then $\tfrac12\mathbb E[(f(X) - f(X'))^2] = \mathbb E\big[\mathbb V[Y \mid X_u]\big]$, so $c(u) = 1 - \tfrac12\mathbb E[(f(X) - f(X'))^2]/\mathbb V[Y]$: the Jansen estimator of A1, with a conditional redraw. `redraw` below does the conditional sampling for normal inputs with a correlation matrix and independent uniform inputs. The error of this estimate is proportional to the unexplained fraction $1 - c(u)$, so the sets of a single input are its noisiest entries; `explained_fractions` replaces them at the end by `first_order_by_binning` on a larger joint sample, which works with or without dependence.
#
# Write `explained_fractions` (the loop over all $2^k$ subsets, subsets coded as bit masks) and `shapley_effects`. Check them on the Ishigami function, where the inputs are independent and $\mathrm{Sh}_i = \sum_{u \ni i} S_u/|u|$: $S_1 + S_{13}/2$, $S_2$ and $S_{13}/2$.

# %%
def joint(problem, corr=None):
    """Joint distribution: the marginals of a SALib problem, and a correlation matrix among its normal inputs."""
    k = problem["num_vars"]
    return dict(problem=problem, corr=np.eye(k) if corr is None else np.asarray(corr, float))

def sample_joint(jd, n, rng):
    """n draws from the joint distribution."""
    return redraw(np.zeros((n, jd["problem"]["num_vars"])), [], jd, rng)

def redraw(X, keep, jd, rng):
    """Copy of X in which the inputs not in `keep` are drawn afresh from their conditional distribution given the kept ones."""
    problem, R = jd["problem"], jd["corr"]
    mean, sd = input_moments(problem)
    dists = problem.get("dists", ["unif"] * problem["num_vars"])
    Xn, n = X.copy(), len(X)
    free = [j for j in range(problem["num_vars"]) if j not in keep]
    for j in free:
        if dists[j] == "unif":
            lo, hi = problem["bounds"][j]
            Xn[:, j] = lo + (hi - lo) * rng.random(n)
    a = [j for j in free if dists[j] == "norm"]
    b = [j for j in keep if dists[j] == "norm"]
    if a:
        cond_mean, cond_cov = np.zeros((n, len(a))), R[np.ix_(a, a)]
        if b:                                                   # conditional normal, in standardised units
            W = R[np.ix_(a, b)] @ np.linalg.inv(R[np.ix_(b, b)])
            cond_mean = ((X[:, b] - mean[b]) / sd[b]) @ W.T
            cond_cov = cond_cov - W @ R[np.ix_(b, a)]
        w, V = np.linalg.eigh(cond_cov)
        z = cond_mean + rng.standard_normal((n, len(a))) @ (V * np.sqrt(np.clip(w, 0.0, None))).T
        Xn[:, a] = mean[a] + sd[a] * z
    return Xn

def explained_fractions(model, jd, n, rng):
    """c(u) for every subset u of the inputs, indexed by bit mask: bit j of the index set means input j is known."""
    k = jd["problem"]["num_vars"]
    X = sample_joint(jd, n, rng)
    y = model(X)
    c = np.zeros(2**k)
    c[-1] = 1.0
    # >>> SOLUTION
    for mask in range(1, 2**k - 1):
        keep = [j for j in range(k) if mask >> j & 1]
        c[mask] = 1.0 - 0.5 * np.mean((y - model(redraw(X, keep, jd, rng))) ** 2) / y.var()
    # === STUB
    #| ...   # TODO: for every mask from 1 to 2**k - 2, the Jansen estimate of c with a conditional redraw
    # <<< END
    # the subsets of one input are the noisiest entries (the error of the estimate is proportional to the unexplained
    # fraction) and the cheapest to improve: a one-dimensional conditional mean needs no design, with or without dependence
    X1 = sample_joint(jd, max(n, 2**16), rng)
    y1 = model(X1)
    for i in range(k):
        c[1 << i] = first_order_by_binning(X1[:, i], y1)
    return c

def shapley_effects(c):
    """Shapley effects from the explained fractions c(u) of all subsets (bit-mask indexing)."""
    # >>> SOLUTION
    k = int(np.log2(len(c)))
    masks = np.arange(len(c))
    size = np.array([bin(m).count("1") for m in masks])
    fact = np.array([float(np.prod(np.arange(1, m + 1))) for m in range(k + 1)])
    sh = np.empty(k)
    for i in range(k):
        without = masks[(masks >> i & 1) == 0]
        weight = fact[size[without]] * fact[k - size[without] - 1] / fact[k]
        sh[i] = np.sum(weight * (c[without | (1 << i)] - c[without]))
    return sh
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def full_and_total(c):
    """Full first-order indices c({i}) and total indices 1 - c(all but i) from the table of explained fractions."""
    k = int(np.log2(len(c)))
    return np.array([c[1 << i] for i in range(k)]), np.array([1.0 - c[len(c) - 1 - (1 << i)] for i in range(k)])

c_ish = explained_fractions(ishigami, joint(ISHIGAMI), 2**15, rng)
sh_ish = shapley_effects(c_ish)
sh_ish_true = np.array([S_true[0] + T_true[2] / 2, S_true[1], T_true[2] / 2])
results["a6"] = dict(ishigami=dict(shapley=sh_ish, shapley_true=sh_ish_true, sum=float(sh_ish.sum()), S_full=full_and_total(c_ish)[0],
                                   T=full_and_total(c_ish)[1]))
print(f"Ishigami: Shapley effects {sh_ish} (sum {sh_ish.sum():.4f});  analytic {sh_ish_true}")
print(f"          first-order {S_true}  <=  Shapley  <=  total {T_true}")

# %% [markdown]
# **Two radiances, linear model.** To first order the calibration part of the error is $Y = A\,e_\text{in} - B\,e_\text{out}$ with $A = L_\text{in}/(1 - d) = 104.36$ and $B = d\,L_\text{out}/(1 - d) = 102.86$ (Week 1.6). For a linear model with jointly normal inputs of covariance $\Sigma$, $\mathbb V\big[\mathbb E[Y \mid X_u]\big] = \boldsymbol\beta^\top\Sigma_{\cdot u}\Sigma_{uu}^{-1}\Sigma_{u\cdot}\,\boldsymbol\beta$ (notes, section 8).
#
# Write `explained_linear`. Then compute, for the pair $(e_\text{in}, e_\text{out})$: the variance of $Y$ with the correlation and as if the two were independent; the full first-order indices, the totals and the Shapley effects. Compare with the indices of the pair $(\varepsilon_c, \varepsilon_d)$, for which $Y = (A - B)\,\varepsilon_c + \tfrac{A + B}{2}\,\varepsilon_d$.

# %%
def explained_linear(beta, cov):
    """c(u) for all subsets, for Y = beta . X with X jointly normal with covariance `cov` (bit-mask indexing)."""
    # >>> SOLUTION
    beta, cov = np.asarray(beta, float), np.asarray(cov, float)
    k = len(beta)
    c = np.zeros(2**k)
    for mask in range(1, 2**k):
        u = [j for j in range(k) if mask >> j & 1]
        g = cov[u] @ beta                                       # covariance of X_u with Y
        c[mask] = g @ np.linalg.solve(cov[np.ix_(u, u)], g)
    return c / (beta @ cov @ beta)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

U_C, U_D = PROBLEM["bounds"][0][1], PROBLEM["bounds"][1][1]
A_GAIN, B_GAIN = L_IN0 / (1 - D0), D0 * L_OUT0 / (1 - D0)
var_e, cov_e = U_C**2 + U_D**2 / 4, U_C**2 - U_D**2 / 4
RHO_E = cov_e / var_e
cov_rad = np.array([[var_e, cov_e], [cov_e, var_e]])
beta_rad, beta_modes = np.array([A_GAIN, -B_GAIN]), np.array([A_GAIN - B_GAIN, (A_GAIN + B_GAIN) / 2])
c_rad = explained_linear(beta_rad, cov_rad)
c_modes = explained_linear(beta_modes, np.diag([U_C**2, U_D**2]))
sd_true, sd_indep = float(np.sqrt(beta_rad @ cov_rad @ beta_rad)), float(np.sqrt(var_e * np.sum(beta_rad**2)))
S_indep = beta_rad**2 / np.sum(beta_rad**2)                     # what a Sobol analysis with independent sampling would return
results["a6"]["linear"] = dict(rho=float(RHO_E), sd_true=sd_true, sd_as_if_independent=sd_indep, S_as_if_independent=S_indep,
                               S_full=full_and_total(c_rad)[0], T=full_and_total(c_rad)[1], shapley=shapley_effects(c_rad),
                               S_modes=full_and_total(c_modes)[0], shapley_modes=shapley_effects(c_modes))
lin = results["a6"]["linear"]
print(f"correlation of the two radiance errors: {RHO_E:.5f}")
print(f"standard deviation of Y: {sd_true:.4f} with the correlation, {sd_indep:.3f} as if independent (a factor {sd_indep / sd_true:.1f})")
print(f"{'':28s}{'e_in':>8s}{'e_out':>8s}{'sum':>8s}")
for label, v in (("Sobol, as if independent", S_indep), ("full first-order", lin["S_full"]), ("total", lin["T"]), ("Shapley", lin["shapley"])):
    print(f"{label:28s}{v[0]:8.4f}{v[1]:8.4f}{np.sum(v):8.4f}")
print(f"{'':28s}{'eps_c':>8s}{'eps_d':>8s}\n{'first-order = total':28s}{lin['S_modes'][0]:8.4f}{lin['S_modes'][1]:8.4f}{np.sum(lin['S_modes']):8.4f}")

# %% [markdown]
# **The whole retrieval, in both parametrisations.** `retrieval_error_radiances` takes the ten inputs with the first two replaced by $(e_\text{in}, e_\text{out})$. Compute the explained fractions of all $2^{10}$ subsets for both parametrisations ($N = 2^{15}$ per subset, about thirty-four million model runs each) and from them the full first-order indices, the totals and the Shapley effects.

# %%
def retrieval_error_radiances(X, drift=DRIFT):
    """The retrieval error with the calibration errors given per radiance: columns 0 and 1 are (e_in, e_out)."""
    X = np.array(X, float)
    e_in, e_out = X[:, 0].copy(), X[:, 1].copy()
    X[:, 0], X[:, 1] = (e_in + e_out) / 2, e_in - e_out
    return retrieval_error(X, drift=drift)

NAMES_RAD = ["e_in", "e_out"] + NAMES[2:]
PROBLEM_RAD = dict(PROBLEM, names=NAMES_RAD, bounds=[[0.0, np.sqrt(var_e)], [0.0, np.sqrt(var_e)]] + PROBLEM["bounds"][2:])
corr_rad = np.eye(K)
corr_rad[0, 1] = corr_rad[1, 0] = RHO_E
N6 = 2**15
c_ind = explained_fractions(retrieval_error, joint(PROBLEM), N6, rng)
c_dep = explained_fractions(retrieval_error_radiances, joint(PROBLEM_RAD, corr_rad), N6, rng)
(S_ind, T_ind), (S_dep, T_dep) = full_and_total(c_ind), full_and_total(c_dep)
sh_ind, sh_dep = shapley_effects(c_ind), shapley_effects(c_dep)
y_naive = retrieval_error_radiances(to_inputs(qmc.Sobol(K, seed=SEED + 4).random_base2(14), PROBLEM_RAD))   # correlation ignored
results["a6"]["retrieval"] = dict(
    names_independent=NAMES, names_radiances=NAMES_RAD, S_ind=S_ind, T_ind=T_ind, shapley_ind=sh_ind, S_dep=S_dep, T_dep=T_dep, shapley_dep=sh_dep,
    sum_shapley_ind=float(sh_ind.sum()), sum_shapley_dep=float(sh_dep.sum()), sum_S_dep=float(S_dep.sum()), sum_T_dep=float(T_dep.sum()),
    calibration_ind=float(sh_ind[:2].sum()), calibration_dep=float(sh_dep[:2].sum()), c_pair_dep=float(c_dep[3]), c_pair_ind=float(c_ind[3]),
    sd_as_if_independent=float(y_naive.std()))
print(f"{'independent inputs':22s}{'S':>8s}{'Shapley':>9s}{'T':>8s}   |  {'radiance errors':18s}{'full S':>8s}{'Shapley':>9s}{'T':>8s}")
for i in range(K):
    print(f"{NAMES[i]:22s}{S_ind[i]:8.3f}{sh_ind[i]:9.3f}{T_ind[i]:8.3f}   |  {NAMES_RAD[i]:18s}{S_dep[i]:8.3f}{sh_dep[i]:9.3f}{T_dep[i]:8.3f}")
print(f"{'sum':22s}{S_ind.sum():8.3f}{sh_ind.sum():9.3f}{T_ind.sum():8.3f}   |  {'':18s}{S_dep.sum():8.3f}{sh_dep.sum():9.3f}{T_dep.sum():8.3f}")
print(f"calibration as a whole: Shapley {sh_ind[:2].sum():.3f} (modes) and {sh_dep[:2].sum():.3f} (radiances);"
      f" explained by knowing both: {c_ind[3]:.3f} and {c_dep[3]:.3f}")
print(f"standard deviation of the error if the correlation of the radiance errors is ignored: {y_naive.std():.2f}  (true: {sd_err:.3f})")

# %% [markdown]
# **Stop and explain.** (i) In the radiance parametrisation each calibration error has a full first-order index of one to three percent and a total index of 0.45. Explain both numbers in words. (ii) The Shapley effects divide the calibration share equally between the two radiances. Is that a useful answer to "what should I improve"? (iii) Someone runs SALib on the four inputs of the FLD formula with "2 % on each radiance" and independent sampling. What do they get, and which two statements of theirs are wrong? (iv) For the independent inputs the Shapley effect of reflectance lies between its first-order and its total index. Why must it?

# %% [markdown] solution
# **Answer.** (i) Learning $e_\text{in}$ alone tells you, through the correlation of 0.997, nearly everything about $e_\text{out}$ too, but only about the part the two share: the common mode, which the retrieval hardly feels. What drives the error is the difference, and a single radiance error says almost nothing about it. Hence a first-order index close to the common-mode share. The total index asks the opposite question: with $e_\text{out}$ and everything else known, what is left? The whole of the differential mode, since $e_\text{in} - e_\text{out}$ is still free. The same 45 % of the variance is "left" for either radiance, so the totals of the ten inputs add to 1.5 and the first-order indices to 0.53: with dependent inputs neither set of indices is a decomposition of the variance.
#
# (ii) It is a fair allocation and a useless instruction. It is fair because the two radiances enter symmetrically: the variance they cause belongs to their difference, and neither owns it. It is useless because the action it suggests, a better calibration of one camera, is not what reduces the variance: what counts is how well the two coefficients agree with each other, and that is a property of the pair. The actionable statement is in the other parametrisation: the ratio of the two coefficients carries the calibration share, and the absolute scale carries almost nothing. When the inputs can be rewritten as independent physical causes, do that first (Week 1.6 did). Keep Shapley effects for inputs whose dependence cannot be removed, such as reflectance and shaded fraction across real canopies, and report them with the full first-order and total indices beside them, because the three answer different questions.
#
# (iii) They get a standard deviation of the error near 2.9, thirteen times the true 0.22 (for the calibration part alone, 2.93 against 0.158), and indices of one half for each radiance. Wrong statement one: the size of the uncertainty, because the sampling drew the two errors independently and the retrieval amplifies their difference a hundredfold (Week 1.1: 1.03 against 0.0075). Wrong statement two: the ranking of everything else, since all other terms are compared with an inflated calibration term and look negligible. The indices are correct for the distribution that was sampled. It was the wrong distribution.
#
# (iv) With independent inputs, $c(u)$ is the sum of the ANOVA variances $V_v$ over $v \subseteq u$, and the Shapley value shares each $V_v$ equally among its members: $\mathrm{Sh}_i = \sum_{v \ni i} S_v/|v|$. The first-order index keeps only $v = \{i\}$, the total index counts every $v \ni i$ in full, so $S_i \le \mathrm{Sh}_i \le T_i$, with equality when the input has no interactions. For reflectance the interactions are almost all of pairs, and its Shapley effect is close to half-way.

# %% [markdown]
# ## Part B — The ranking with input distributions estimated from your calibration data
#
# **Own data, about 1.5 h.** Three of the input distributions of A3 were assumptions that your calibration data can replace:
#
# 1. **Differential calibration.** Per calibration level, the coefficient of each camera and the ratio $c_\text{in}/c_\text{out}$ (Week 1.6). The relative scatter of the ratio over the levels estimates the part of the differential mode that varies from level to level. With $m$ levels it has $m - 1$ degrees of freedom; a 95 % upper limit is the estimate times $\sqrt{(m - 1)/\chi^2_{0.05,\,m-1}}$.
# 2. **Noise.** Per camera and level, the temporal variance of a pixel over the frames, against the mean signal above dark: the photon-transfer line of Week 1.5. Evaluate it at the signal the camera would record for the default scene's radiance, and divide by $\sqrt{100}$ for the plot mean. This takes the flight exposure to be that of the calibration; rescale the signal if yours differs.
# 3. **Drift of the band depth.** The slope of the reference's signal ratio against time, from `load_reference_series()` at its most common height (Week 1.8). It replaces the product of the modelled sun-angle sensitivity and the assumed rate of the sun.
#
# Then rerun the Sobol analysis and compare the rankings with those of A3. The common calibration term is taken from the manifest (`u_rel_spectrometer`): it is a Type B figure that no calibration data can check.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
own = dict(standin=data.using_standin(), estimated=[],
           assumed=["filter centre", "angle of incidence", "time from the depth update", "height", "shade", "reflectance"])

def central(frames):
    ny, nx = frames.shape[-2:]
    return frames[:, ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4]

def calibration_summary(levels, cam):
    """Per level of one camera: reference radiance, mean signal above dark, temporal variance of one pixel."""
    # >>> SOLUTION
    lv_cam = sorted((lv for lv in levels if lv.camera == cam), key=lambda lv: lv.radiance_ref)
    L = np.array([lv.radiance_ref for lv in lv_cam])
    S = np.array([lv.roi_means().mean() - lv.dark_level() for lv in lv_cam])
    var = np.array([central(lv.frames).var(axis=0, ddof=1).mean() for lv in lv_cam])
    return L, S, var
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

try:
    levels = data.load_calibration()
except Exception as exc:                      # a manifest without calibration entries, or unreadable files
    levels = []
    print("no calibration data:", exc)
cams = sorted({lv.camera for lv in levels})
kwargs, drift_own = {}, DRIFT
if set(cams) >= {"in", "out"}:
    cal = {cam: calibration_summary(levels, cam) for cam in ("in", "out")}
    n_levels = min(len(cal["in"][0]), len(cal["out"][0]))
    own["n_levels"] = n_levels
    u_stated = [lv.u_rel_radiance_ref for lv in levels if np.isfinite(lv.u_rel_radiance_ref)]
    if u_stated:
        kwargs["u_c"] = own["u_common_manifest"] = float(np.mean(u_stated))
    else:
        print("no u_rel_spectrometer in the manifest: the common calibration term stays as assumed")
    if n_levels >= 2:
        # >>> SOLUTION
        ratio = (cal["in"][0] / cal["in"][1])[:n_levels] / (cal["out"][0] / cal["out"][1])[:n_levels]
        u_d_emp = float(ratio.std(ddof=1) / ratio.mean())
        u_d_upper = float(u_d_emp * np.sqrt((n_levels - 1) / stats.chi2.ppf(0.05, n_levels - 1)))
        # === STUB
        #| ratio = ...       # TODO: c_in / c_out per level, with c = L_ref / S
        #| u_d_emp = ...     # TODO: relative scatter of the ratio over the levels
        #| u_d_upper = ...   # TODO: its 95 % upper limit
        # <<< END
        kwargs["u_d"] = u_d_emp
        own.update(u_d_emp=u_d_emp, u_d_upper=u_d_upper)
        own["estimated"].append("differential calibration")
        print(f"ratio c_in / c_out over {n_levels} levels: scatter {100 * u_d_emp:.4f} %, 95 % upper limit {100 * u_d_upper:.4f} %  (assumed in A3: 0.15 %)")
    else:
        print("fewer than two calibration levels: the scatter of the ratio cannot be estimated, the differential term stays as assumed")
    noise = {}
    for cam, L_flight in (("in", L_IN0), ("out", L_OUT0)):
        L, S, var = cal[cam]
        # >>> SOLUTION
        gain_pt, read2 = np.polyfit(S, var, 1) if len(S) >= 2 else (var[0] / S[0], 0.0)
        S_flight = L_flight * np.sum(S) / np.sum(L)                 # signal for the scene's radiance, by the ratio-of-means coefficient
        noise[cam] = float(np.sqrt(max(gain_pt * S_flight + read2, 0.0)) / S_flight)
        # === STUB
        #| gain_pt, read2 = ... # TODO: photon-transfer line, variance = gain_pt * S + read2
        #| S_flight = ...       # TODO: the signal this camera records for the radiance L_flight
        #| noise[cam] = ...     # TODO: relative noise of one pixel at that signal
        # <<< END
        own[f"gain_{cam}"] = float(gain_pt)
        print(f"camera {cam}: photon-transfer slope {gain_pt:.3f} DN per electron; one pixel at the flight signal: {100 * noise[cam]:.3f} %  (assumed: 0.5 %)")
    kwargs.update(noise_in=noise["in"] / np.sqrt(N_PIX), noise_out=noise["out"] / np.sqrt(N_PIX))
    own.update(noise_pixel_in=noise["in"], noise_pixel_out=noise["out"])
    own["estimated"].append("noise")
else:
    print("calibration of both cameras not found: differential calibration and noise stay as assumed")

try:
    series = data.load_reference_series()
except Exception as exc:
    series = []
    print("no reference series:", exc)
if series and set(cams) >= {"in", "out"}:
    dark = {cam: float(np.mean([lv.dark_level() for lv in levels if lv.camera == cam])) for cam in ("in", "out")}
    heights = np.array([e["height_m"] for e in series])
    values, counts = np.unique(heights, return_counts=True)
    same = heights == values[np.argmax(counts)]
    if same.sum() >= 3:
        # >>> SOLUTION
        t_series = np.array([e["time_s"] for e in series])[same] / 60.0
        rho = np.array([(e["frames"]["in"].mean() - dark["in"]) / (e["frames"]["out"].mean() - dark["out"]) for e in series])[same]
        (slope, intercept), cov = np.polyfit(t_series, rho, 1, cov=True)
        drift_own, u_drift = float(slope / intercept), float(np.sqrt(cov[0, 0]) / intercept)
        # === STUB
        #| drift_own, u_drift = ...   # TODO: relative drift of the signal ratio per minute, and its standard uncertainty
        # <<< END
        own.update(drift_per_min=drift_own, u_drift_per_min=u_drift, n_series=int(same.sum()))
        own["estimated"].append("drift of the band depth")
        print(f"drift of the reference ratio: {100 * drift_own:+.4f} % per minute (+- {100 * u_drift:.4f});  assumed in A3: {100 * DRIFT:+.4f}")
else:
    print("no usable reference series: the drift stays as assumed")

def sobol_terms(problem, drift, seed=SEED):
    """Total and first-order indices per budget term, and mean and standard deviation of the error."""
    X = salib_sample.sample(problem, N3, calc_second_order=False, seed=seed)
    Y = retrieval_error(X, drift=drift)
    Si = salib_analyze.analyze(problem, Y, calc_second_order=False, num_resamples=100, seed=seed)
    return by_term(Si["S1"]), by_term(Si["ST"]), float(Y.mean()), float(Y.std())

problem_own = make_problem(**kwargs)
S_o, T_o, mean_o, sd_o = sobol_terms(problem_own, drift_own)
own.update(terms_S1=S_o, terms_ST=T_o, rank_S1=ranking(S_o), rank_ST=ranking(T_o), mean=mean_o, sd=sd_o)
rank_a3 = results["a3"]["rank_ST"]
own["rank_change"] = {name: rank_a3.index(name) - own["rank_ST"].index(name) for name in TERMS}     # positive: moved up
print(f"\nerror of F with the estimated inputs: mean {mean_o:+.4f}, standard deviation {sd_o:.4f} ({100 * sd_o / SCENE.F:.1f} % of F);"
      f" with the assumed inputs {sd_err:.4f}")
print(f"{'budget term':28s}{'ST assumed':>11s}{'rank':>5s}{'ST estimated':>14s}{'rank':>5s}")
for name in own["rank_ST"]:
    print(f"{name:28s}{results['a3']['terms_ST'][name]:11.3f}{rank_a3.index(name) + 1:5d}{T_o[name]:14.3f}{own['rank_ST'].index(name) + 1:5d}")
if "u_d_upper" in own:
    _, T_up, _, sd_up = sobol_terms(make_problem(**{**kwargs, "u_d": own["u_d_upper"]}), drift_own)
    own.update(terms_ST_upper=T_up, rank_ST_upper=ranking(T_up), sd_upper=sd_up)
    print(f"with the differential term at its 95 % upper limit: standard deviation {sd_up:.4f}; ranking {ranking(T_up)}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Which rankings changed, and is the change larger than the half-widths of the indices?
# - Does the ranking survive the differential term at its upper limit? If not, the number of calibration levels decides your budget, and that is the next thing to measure.
# - The scatter of the ratio over levels sees only what varies from level to level. List the differential effects of your calibration that are the same at every level (Week 1.6, effects table) and put a Type B figure on them.
# - Six inputs are still assumed: the filter centre, the angle of incidence, the time from the depth update, the height error, the shaded fraction and the reflectance. For each, name the measurement or data product of yours that would replace the assumption.

# %% [markdown] solution
# **Pointers.** On the stand-in the ratio of the coefficients scatters by a few thousandths of a percent, thirty times less than the 0.15 % assumed, and the differential calibration term falls from first place to last; the angle of incidence, shade and the filter centre lead, and the standard deviation of the error drops from 0.22 to about 0.16. This is the stand-in's best case and not a finding: its spectrometer error was generated as one factor common to both bands and all levels, so the only differential scatter is the noise of the calibration frames. The upper limit (4.4 times the estimate with three levels) does not change the ranking here. On real data expect the opposite risk: a differential error that is constant over the levels (filter response, wavelength-dependent spectrometer error, non-linearity between calibration and flight signal) is invisible in this scatter and has to be added as a Type B term, so the estimate is a lower bound.
#
# The noise of the stand-in is 0.52 % per pixel in the band inside the feature and 0.34 % on the continuum, against 0.5 % assumed for both: the in-band camera works at 40 % of the signal, and shot noise is relatively larger there. The drift of the stand-in's reference series is 0.087 % per minute against 0.080 % modelled in A3: the series runs from a zenith angle of 33° to 30°, and the depth changes faster with the sun at the larger angles.
#
# What the calibration data cannot inform: the common calibration error (it rescales every level alike and leaves no trace; it comes from the traceability chain), the two filter inputs, and the four scene and flight inputs. The leaders of the new ranking are therefore all assumed, which is the result of this part: the next measurements to make are of the filter, not of the cameras. Filter centre and angle of incidence: from a per-pixel map of the signal ratio over a non-fluorescent reference (Week 1.7), which replaces both inputs by the noise of that map. Height error: from the flight log and a surface model. Shaded fraction: from the classification of sunlit pixels (Semester 3). Reflectance: from the continuum band of the orthomosaic, per pixel, which is the argument for reporting the uncertainty conditional on it. Time from the depth update: from the flight plan. A sensitivity analysis ranks the inputs under the distributions it was given; an input whose distribution was guessed has a guessed rank.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
