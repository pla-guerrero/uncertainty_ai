# %% [markdown]
# # Lab 2.4 — Optimal estimation: from a small spectrometer to the two-band camera
#
# **Practice, 5.5 h.** Part A, from scratch: a linear forward model across the oxygen band; the singular values that say what is measured; the optimal-estimation retrieval with gain, averaging kernel and full posterior covariance; Rodgers' error decomposition checked by Monte Carlo; a non-linear version against Hamiltonian Monte Carlo and against an exact answer; a spatial prior as a retrieval of a function. Part B: the same machinery on your own two-band frames.
#
# The oxygen band of `uqcourse.spectra` is a **teaching model**, the priors are **assumed**, and every channel is given the noise model of the course's camera (Week 1.5). The structure of the results carries over to a real instrument; the numbers do not.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.4` marks it.

# %%
import arviz as az
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import ndtr

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import fld

rng = np.random.default_rng(24)
np.set_printoptions(precision=4, suppress=True, linewidth=140)
results = {}

# %% [markdown]
# ## The forward model (given)
#
# **State.** $\mathbf x = (r, a, F)$: reflectance at $\lambda_0 = 760.7$ nm, its slope $a$ per nm, and fluorescence at $\lambda_0$. The radiance at the sensor is
#
# $$L(\lambda) = \big[r + a(\lambda - \lambda_0)\big]\frac{E(\lambda)}{\pi}\,T_\uparrow(\lambda) + F\,h_F(\lambda)\,T_\uparrow(\lambda),$$
#
# with $h_F$ the far-red fluorescence shape (1 at $\lambda_0$) and $T_\uparrow$ the transmittance of the path from target to sensor. A channel $i$ records the mean of $L$ over a Gaussian response of 1 nm width. The model is **linear in the state**: $\mathbf y = K\mathbf x$, and the three columns of $K$ are the band means of $E\,T_\uparrow/\pi$, $(\lambda - \lambda_0)E\,T_\uparrow/\pi$ and $h_F T_\uparrow$.
#
# **Model parameters** $\mathbf b = (\delta, h, \theta_s)$: a common spectral shift of all channels (nm), the height of the sensor above the target (m), and the solar zenith angle (degrees). They are not retrieved; they are needed to compute $K$.
#
# **Instrument.** Eight channels; the two cameras of the course are channels 4 (in-band, 760.7 nm) and 2 (continuum, 757.9 nm).
#
# **Noise.** One pixel in one frame has $\sigma_L = \sqrt{150\,L + 16}/300$ (gain 0.5 DN per electron, read noise 4 DN, 300 DN per unit of radiance: the camera of Week 1.5). `n_avg` pixel-frames are averaged.

# %%
wl = spectra.grid(750.0, 778.0)
LAM0 = spectra.IN_CENTRE
TAU_COLUMN = spectra.o2_optical_depth(wl, 1.0, spectra.GAMMA_COLUMN)     # one vertical column, sun to ground
TAU_PATH = spectra.o2_optical_depth(wl, 1.0, spectra.GAMMA_SURFACE)      # one column at surface pressure, target to sensor
H_F = spectra.fluorescence_shape(wl)

CENTRES = np.array([753.0, 756.0, 757.9, 760.0, 760.7, 761.4, 764.0, 775.0])
IN, OUT = 4, 2
B_HAT = np.array([0.0, 30.0, 30.0])            # shift (nm), height (m), solar zenith angle (deg)
B_NAMES = ("shift", "height", "sun angle")


def jacobian(centres, b=B_HAT, fwhm=1.0):
    """K for the state (r, a, F) at model parameters b = (shift, height, sza)."""
    shift, height, sza = b
    R = np.exp(-0.5 * ((wl[None, :] - (np.asarray(centres, float)[:, None] + shift)) / (fwhm / 2.354820045)) ** 2)
    R /= R.sum(axis=1, keepdims=True)
    T_up = np.exp(-height / spectra.SCALE_HEIGHT_M * TAU_PATH)
    E = 1200.0 * np.exp(-spectra.airmass(sza) * TAU_COLUMN)
    return np.column_stack([R @ (E * T_up) / np.pi, R @ ((wl - LAM0) * E * T_up) / np.pi, R @ (H_F * T_up)])


def noise_sd(L, n_avg=1):
    """Standard deviation of a band radiance averaged over n_avg pixel-frames (Week 1.5 camera)."""
    return np.sqrt(150.0 * np.asarray(L, float) + 16.0) / 300.0 / np.sqrt(n_avg)


X_TRUE = np.array([0.40, 0.0002, 1.5])                  # the scene of the course, with the reflectance slope of Week 1.7
X_A = np.array([0.35, 0.0, 1.0])                        # ASSUMED prior mean ...
S_A = np.diag([0.15**2, 0.001**2, 1.0**2])              # ... and covariance: a "climatology" of vegetated targets
K8 = jacobian(CENTRES)
Y8 = K8 @ X_TRUE
print("K (rows: channels; columns: r, a, F)"); print(K8)
print("radiances:", Y8)
print("noise of one pixel-frame:", noise_sd(Y8))

# %% [markdown]
# ## A1. What the measurement can see
#
# An inverse problem is ill-posed when a solution does not exist, is not unique, or does not depend continuously on the data. For a linear model all three are read off the singular values of $K$.
#
# 1. **Two bands, two unknowns** $(r, F)$. Take rows `IN`, `OUT` and columns $r$, $F$ of $K$. Compute its singular values, its condition number and its inverse. Check that the $F$-row of the inverse is the FLD in the exact form of Week 1.8, extended by the fluorescence shape of Week 1.7: weights $(1, -d)/(h_\text{in} - d\,h_\text{out})$ on $(L_\text{in}, L_\text{out})$, with $d$ the ratio of the two entries of the $r$-column (the band depth at the sensor) and $h_\text{in}$, $h_\text{out}$ the two entries of the $F$-column (path transmittance for fluorescence in band; fluorescence shape in the continuum band). Compute the noise of $F$ for one pixel-frame, and the gain of $F$ on a relative difference $\varepsilon_d$ between the two radiances ($L_\text{in}$ up by $\varepsilon_d/2$, $L_\text{out}$ down by $\varepsilon_d/2$).
# 2. **Two bands, three unknowns** $(r, a, F)$. The matrix has a null space. Find the null vector and scale it to a slope of $+0.001$ per nm: which changes of $r$ and $F$ are indistinguishable from that slope?
# 3. **Pre-whitening.** Singular values of $K$ depend on units. Those of $\tilde K = S_\epsilon^{-1/2} K S_a^{1/2}$ do not: each is the signal-to-noise ratio of one independent pattern, prior standard deviation over noise. Write `whitened_singular_values` and apply it to the three instruments.

# %%
def whitened_singular_values(K, S_e, S_a):
    """Singular values of S_e^{-1/2} K S_a^{1/2} (S_e diagonal; S_a any covariance)."""
    # >>> SOLUTION
    Kt = (K / np.sqrt(np.diag(S_e))[:, None]) @ np.linalg.cholesky(S_a)
    return np.linalg.svd(Kt, compute_uv=False)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

K2 = K8[np.ix_([IN, OUT], [0, 2])]                       # two bands, state (r, F)
Y2 = Y8[[IN, OUT]]
S_E2 = np.diag(noise_sd(Y2) ** 2)
# >>> SOLUTION
sv2 = np.linalg.svd(K2, compute_uv=False)
G2 = np.linalg.inv(K2)
d_band, h_in, h_out = K2[0, 0] / K2[1, 0], K2[0, 1], K2[1, 1]
fld_weights = np.array([1.0, -d_band]) / (h_in - d_band * h_out)
sd_F_two = float(np.sqrt(G2[1] @ S_E2 @ G2[1]))
diff_gain = float(G2[1] @ (Y2 * np.array([0.5, -0.5])))
# === STUB
#| sv2 = ...           # TODO: singular values of K2
#| G2 = ...            # TODO: inverse of K2
#| d_band, h_in, h_out = ...   # TODO: band depth at the sensor; the two entries of the F-column
#| fld_weights = ...   # TODO: (1, -d) / (h_in - d h_out)
#| sd_F_two = ...      # TODO: noise of F for one pixel-frame, from G2 and S_E2
#| diff_gain = ...     # TODO: dF / d eps_d for L_in -> L_in (1 + eps_d / 2), L_out -> L_out (1 - eps_d / 2)
# <<< END
print(f"two bands, (r, F): singular values {sv2}, condition number {sv2[0] / sv2[1]:.0f}")
print(f"band depth at the sensor {d_band:.4f}; F-column ({h_in:.4f}, {h_out:.4f})")
print(f"F-row of the inverse {G2[1]}; FLD weights {fld_weights}")
print(f"noise of F for one pixel-frame: {sd_F_two:.3f}; norm of the F-row {np.linalg.norm(G2[1]):.2f}; gain on a relative difference of the radiances {diff_gain:.1f}")

K23 = K8[[IN, OUT]]                                      # two bands, state (r, a, F)
# >>> SOLUTION
null = np.linalg.svd(K23)[2][-1]
null = null / null[1] * 0.001
# === STUB
#| null = ...   # TODO: the null vector of K23, scaled so that its slope component is +0.001
# <<< END
print(f"null vector, scaled to a slope of 0.001 per nm: dr = {null[0]:+.5f}, da = {null[1]:+.4f}, dF = {null[2]:+.3f};"
      f" K @ null = {K23 @ null}")

results["a1"] = dict(sv_two=sv2.tolist(), cond_two=float(sv2[0] / sv2[1]), fld_weight_error=float(np.max(np.abs(G2[1] - fld_weights))),
                     d_band=float(d_band), sd_F_two=sd_F_two, diff_gain=diff_gain, f_row_norm=float(np.linalg.norm(G2[1])), null_dr=float(null[0]), null_dF=float(null[2]), whitened={})
S_A2 = S_A[np.ix_([0, 2], [0, 2])]
for name, K, S_a in (("two bands, (r, F)", K2, S_A2), ("two bands, (r, a, F)", K23, S_A), ("eight channels, (r, a, F)", K8, S_A)):
    rows = [IN, OUT] if K.shape[0] == 2 else slice(None)
    lam = whitened_singular_values(K, np.diag(noise_sd(Y8[rows]) ** 2), S_a)
    results["a1"]["whitened"][name] = lam.tolist()
    print(f"{name:26s} whitened singular values {np.round(lam, 2)}")

# %% [markdown]
# **Stop and explain.** (a) The two-band problem has a unique solution and is still called ill-conditioned. Where have you met the number $1/\sigma_\text{min} \approx 2$ before, in units that made it look like 100 (here 113)? (b) What does the null vector say about the standard FLD? (c) With eight channels the smallest whitened singular value is about 2.4. What does that number mean, and what would a value of 0.2 mean?

# %% [markdown] solution
# **Answer.** (a) The small singular value belongs to the pattern "in-band radiance minus $d$ times continuum radiance", which is what carries $F$. Its reciprocal, 1.97, is the length of the $F$-row of $K^{-1}$, $(1.83, -0.73)$: errors of the radiances are amplified by about 2 in absolute terms. In relative terms the radiances are 62 and 154 and $F$ is 1.5, so a relative difference of the two radiances has a gain of 113: the differential-mode gain $(A + B)/2 = 103.6$ of Week 1.6 and the gain $G = 101.9$ of Week 1.7, a tenth larger here because the forward model contains the path and the fluorescence shape (the denominator is $h_\text{in} - d\,h_\text{out} = 0.546$ where the plain FLD has $1 - d = 0.6$). Ill-conditioning of $K$ and "the FLD amplifies differential errors by 100" are one statement. (b) A slope of 0.001 per nm is indistinguishable from a reflectance 0.005 higher together with a fluorescence 0.80 lower. Two bands cannot separate slope from fluorescence at all; the standard FLD resolves the ambiguity by a prior of zero width on the slope, and the bias for a slope of 0.0002 ($+0.14$ in Week 1.7, $+0.16$ with this forward model) is that prior being wrong. (c) A whitened singular value is prior standard deviation over noise standard deviation for one pattern of the state. At 2.4 the measurement of that pattern (essentially $F$) is 2.4 times more precise than the prior for one pixel-frame: it is measured, and the prior still contributes $1/(1 + 2.4^2) = 15\,\%$. At 0.2 the retrieval would return the prior for that pattern with 4 % of the data mixed in.

# %% [markdown]
# ## A2. The optimal-estimation retrieval
#
# With $\mathbf y = K\mathbf x + \boldsymbol\epsilon$, $\boldsymbol\epsilon \sim \mathcal N(0, S_\epsilon)$ and prior $\mathbf x \sim \mathcal N(\mathbf x_a, S_a)$, the notes derive (it is the Bayesian linear regression of Week 1.9 in other letters)
#
# $$\hat S = \big(K^\top S_\epsilon^{-1}K + S_a^{-1}\big)^{-1},\quad G = \hat S K^\top S_\epsilon^{-1} = S_aK^\top\big(KS_aK^\top + S_\epsilon\big)^{-1},\quad \hat{\mathbf x} = \mathbf x_a + G(\mathbf y - K\mathbf x_a),\quad A = GK .$$
#
# 1. Write `oe_linear` with the first form of the gain and `gain_m_form` with the second. Check that they agree.
# 2. Write `dofs` (degrees of freedom for signal, $d_s = \operatorname{tr}A$) and `information_bits` ($H = \tfrac12\log_2\lvert S_a\hat S^{-1}\rvert$).
# 3. Check $d_s = \sum_i \lambda_i^2/(1 + \lambda_i^2)$ with the whitened singular values of A1.
# 4. Tabulate four instruments for 1 and 100 averaged pixel-frames.

# %%
def oe_linear(K, S_e, x_a, S_a, y):
    """Linear optimal estimation. Returns x_hat, S_hat, gain G and averaging kernel A."""
    # >>> SOLUTION
    S_e_inv = np.linalg.inv(S_e)
    S_hat = np.linalg.inv(K.T @ S_e_inv @ K + np.linalg.inv(S_a))
    G = S_hat @ K.T @ S_e_inv
    return x_a + G @ (y - K @ x_a), S_hat, G, G @ K
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def gain_m_form(K, S_e, S_a):
    """The gain written with an inverse in measurement space."""
    # >>> SOLUTION
    return S_a @ K.T @ np.linalg.inv(K @ S_a @ K.T + S_e)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dofs(A):
    # >>> SOLUTION
    return float(np.trace(A))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def information_bits(S_a, S_hat):
    # >>> SOLUTION
    return float(0.5 * (np.linalg.slogdet(S_a)[1] - np.linalg.slogdet(S_hat)[1]) / np.log(2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

S_E8 = np.diag(noise_sd(Y8) ** 2)
y_obs = Y8 + noise_sd(Y8) * rng.standard_normal(8)
x_hat, S_hat, G8, A8 = oe_linear(K8, S_E8, X_A, S_A, y_obs)
# Week 1.9, written out: m_N = V_N (V_0^-1 m_0 + X^T Sigma^-1 y)
m_N = S_hat @ (np.linalg.inv(S_A) @ X_A + K8.T @ np.linalg.inv(S_E8) @ y_obs)
lam8 = whitened_singular_values(K8, S_E8, S_A)
sd8 = np.sqrt(np.diag(S_hat))
results["a2"] = dict(x_hat=x_hat.tolist(), sd=sd8.tolist(), A=A8.tolist(), dofs=dofs(A8), bits=information_bits(S_A, S_hat),
                     gain_forms_differ=float(np.max(np.abs(G8 - gain_m_form(K8, S_E8, S_A)) / np.abs(G8).max())),
                     blr_differs=float(np.max(np.abs(m_N - x_hat) / sd8)),
                     dofs_from_sv=float(np.sum(lam8**2 / (1 + lam8**2))),
                     corr_rF=float(S_hat[0, 2] / sd8[0] / sd8[2]), corr_aF=float(S_hat[1, 2] / sd8[1] / sd8[2]), table={})
print(f"eight channels, one pixel-frame: x_hat = {x_hat}, sd = {sd8}")
print(f"  correlation of r and F {results['a2']['corr_rF']:+.3f}, of a and F {results['a2']['corr_aF']:+.3f}")
print("  averaging kernel A ="); print(A8)
print(f"  d_s = {dofs(A8):.3f} (from the singular values {results['a2']['dofs_from_sv']:.3f}); information {results['a2']['bits']:.1f} bits")
print(f"  two forms of the gain differ by {results['a2']['gain_forms_differ']:.1e} (relative); Week 1.9's formula differs by {results['a2']['blr_differs']:.1e} sd")

K3 = jacobian([757.9, 760.7, 775.0])
INSTRUMENTS = {"two bands, (r, F)": (K2, [0, 2]), "two bands, (r, a, F)": (K23, [0, 1, 2]),
               "three bands, (r, a, F)": (K3, [0, 1, 2]), "eight channels, (r, a, F)": (K8, [0, 1, 2])}
print(f"\n{'instrument':26s} {'n_avg':>5s} {'sd(F)':>7s} {'A_FF':>6s} {'A_Fa':>7s} {'d_s':>6s} {'bits':>6s}")
for name, (K, cols) in INSTRUMENTS.items():
    y = (K3 if name.startswith("three") else K8[[IN, OUT]] if name.startswith("two") else K8) @ X_TRUE   # the scene has a slope in every case
    for n_avg in (1, 100):
        S_e = np.diag(noise_sd(y, n_avg) ** 2)
        _, S, _, A = oe_linear(K, S_e, X_A[cols], S_A[np.ix_(cols, cols)], y)
        row = dict(sd_F=float(np.sqrt(S[-1, -1])), A_FF=float(A[-1, -1]), dofs=dofs(A), bits=information_bits(S_A[np.ix_(cols, cols)], S))
        row["A_Fa"] = float(A[2, 1]) if len(cols) == 3 else 0.0
        results["a2"]["table"][f"{name} | {n_avg}"] = row
        print(f"{name:26s} {n_avg:5d} {row['sd_F']:7.3f} {row['A_FF']:6.3f} {row['A_Fa']:7.1f} {row['dofs']:6.3f} {row['bits']:6.1f}")

# %% [markdown]
# **The exactly determined case.** For two bands and $(r, F)$, let the prior become flat ($S_a \to \infty$). Show numerically that $G \to K^{-1}$, $A \to I$ and $d_s \to 2$, and that $\hat S \to K^{-1}S_\epsilon K^{-\top}$: the retrieval is the FLD, and its posterior covariance is the law of propagation of Week 1.1.

# %%
# >>> SOLUTION
_, S_flat, G_flat, A_flat = oe_linear(K2, S_E2, X_A[[0, 2]], 1e8 * S_A2, Y2)
# === STUB
#| S_flat, G_flat, A_flat = ...   # TODO: oe_linear with the prior covariance multiplied by 1e8
# <<< END
results["a2"]["flat"] = dict(G_minus_Kinv=float(np.max(np.abs(G_flat - G2))), A_minus_I=float(np.max(np.abs(A_flat - np.eye(2)))),
                             dofs=dofs(A_flat), sd_F=float(np.sqrt(S_flat[1, 1])), sd_F_lpu=sd_F_two)
print(f"flat prior: max |G - K^-1| = {results['a2']['flat']['G_minus_Kinv']:.1e}, max |A - I| = {results['a2']['flat']['A_minus_I']:.1e},"
      f" d_s = {dofs(A_flat):.6f}, sd(F) = {np.sqrt(S_flat[1, 1]):.4f} (law of propagation: {sd_F_two:.4f})")

# %% [markdown]
# **Stop and explain.** (a) Read the $F$-row of the averaging kernel of the eight-channel retrieval, entry by entry. (b) "Two bands, $(r, a, F)$" reports $d_s$ close to 2 with three unknowns, and its $F$-row has a large entry in the slope column. What does the retrieval return as "fluorescence"? (c) With a flat prior the two-band retrieval has $A = I$. Does that make it a good retrieval?

# %% [markdown] solution
# **Answer.** (a) $A = \partial\hat{\mathbf x}/\partial\mathbf x$: the $F$-row says how the retrieved fluorescence responds to changes of the true state. $A_{FF} = 0.85$: of a true departure of $F$ from the prior mean, 85 % is returned and 15 % is withheld (for one pixel-frame; 99.8 % for a hundred). $A_{Fr} = 0.023$ and $A_{Fa} = -14$: a true reflectance 0.05 above the prior moves the retrieved $F$ by 0.001, and a true slope of 0.0002 moves it by $-0.003$. Cross-talk from the other state elements is small because eight channels measure them separately. (b) With two bands the slope column of the $F$-row is several hundred: the retrieved "fluorescence" is the true fluorescence (47 % to 61 % of its departure from the prior mean) plus 380 to 490 times the true slope, since the data cannot tell them apart and the prior divides the ambiguous signal between them according to the prior variances. Averaging a hundred pixel-frames does not help: the posterior standard deviation of $F$ stays at 0.63, because the null direction of A1 is not touched by any amount of data. $d_s \approx 2$ is the honest count: two numbers were measured, and three were asked for. (c) No. $A = I$ says only that nothing of the prior is in the result and that the retrieval is unbiased if the forward model is right. All of the difficulty has moved into $S_\epsilon$ (amplified by $K^{-1}$) and into the forward model's parameters, which $A$ does not see.

# %% [markdown]
# ## A3. Rodgers' error decomposition, checked by Monte Carlo
#
# The notes derive, for a retrieval that uses model parameters $\hat{\mathbf b}$ while the world has $\mathbf b$,
#
# $$\hat{\mathbf x} - \mathbf x = \underbrace{(A - I)(\mathbf x - \mathbf x_a)}_{\text{smoothing}} + \underbrace{G\boldsymbol\epsilon}_{\text{measurement}} + \underbrace{GK_b(\mathbf b - \hat{\mathbf b})}_{\text{model parameters}},\qquad K_b = \partial\mathbf f/\partial\mathbf b .$$
#
# with covariances $S_s = (A - I)S_\text{ens}(A - I)^\top$ (over the ensemble of true states, covariance $S_\text{ens}$), $S_m = GS_\epsilon G^\top$ and $S_f = GK_bS_bK_b^\top G^\top$.
#
# 1. Write `error_budget`.
# 2. **Fixed truth.** For the scene `X_TRUE` and 20 000 noise draws, compare the mean and covariance of $\hat{\mathbf x} - \mathbf x$ with the first two terms.
# 3. **Ensemble.** Draw the truth from the prior: the covariance of the error should be $\hat S$. Then draw it from a narrower ensemble (half the prior's standard deviations): $\hat S$ should overstate the error.
# 4. **Model parameters.** `K_b` is given by finite differences. Draw $\mathbf b \sim \mathcal N(\hat{\mathbf b}, S_b)$ with the **assumed** uncertainties below, compute the measurement with the true $\mathbf b$ through the full forward model, retrieve with $\hat{\mathbf b}$, and compare with $S_f$.
# 5. The budget of $F$ against the number of averaged pixel-frames.

# %%
U_B = np.array([0.005, 5.0, 0.1])          # ASSUMED standard uncertainties: 5 pm, 5 m, 0.1 degree
S_B = np.diag(U_B**2)

def model_parameter_jacobian(x, centres, b=B_HAT, steps=(1e-4, 0.1, 1e-3)):
    """K_b = d y / d b at state x (columns: shift, height, sun angle), by central differences."""
    cols = []
    for j, step in enumerate(steps):
        bp, bm = np.array(b, float), np.array(b, float)
        bp[j] += step; bm[j] -= step
        cols.append((jacobian(centres, bp) - jacobian(centres, bm)) @ x / (2 * step))
    return np.column_stack(cols)

def error_budget(G, A, S_e, S_ens, K_b=None, S_b=None):
    """Covariances of the three error terms, as a dict with keys smoothing, measurement, model."""
    # >>> SOLUTION
    I = np.eye(A.shape[0])
    out = dict(smoothing=(A - I) @ S_ens @ (A - I).T, measurement=G @ S_e @ G.T)
    out["model"] = G @ K_b @ S_b @ K_b.T @ G.T if K_b is not None else np.zeros_like(A)
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_MC = 20_000
KB8 = model_parameter_jacobian(X_TRUE, CENTRES)
bud = error_budget(G8, A8, S_E8, S_A, KB8, S_B)
sdF = lambda S: float(np.sqrt(S[2, 2]))

# fixed truth
eps = rng.standard_normal((N_MC, 8)) * noise_sd(Y8)
# >>> SOLUTION
err_fixed = (X_A + (Y8 + eps - K8 @ X_A) @ G8.T) - X_TRUE
bias_pred = (A8 - np.eye(3)) @ (X_TRUE - X_A)
# === STUB
#| err_fixed = ...   # TODO: retrieval error for each noise draw, shape (N_MC, 3)
#| bias_pred = ...   # TODO: the smoothing error of this one scene
# <<< END
# ensembles of true states
def ensemble_error(S_ens):
    x = rng.multivariate_normal(X_A, S_ens, N_MC)
    y = x @ K8.T + rng.standard_normal((N_MC, 8)) * noise_sd(Y8)
    return (X_A + (y - K8 @ X_A) @ G8.T) - x

err_prior = ensemble_error(S_A)
err_narrow = ensemble_error(S_A / 4)
bud_narrow = error_budget(G8, A8, S_E8, S_A / 4)
results["a3"] = dict(
    fixed=dict(bias_F_mc=float(err_fixed[:, 2].mean()), bias_F_pred=float(bias_pred[2]), sd_F_mc=float(err_fixed[:, 2].std()), sd_F_pred=sdF(bud["measurement"])),
    prior=dict(sd_F_mc=float(err_prior[:, 2].std()), sd_F_hat=float(sd8[2]), sd_F_smoothing=sdF(bud["smoothing"]), sd_F_measurement=sdF(bud["measurement"]),
               max_cov_diff=float(np.max(np.abs(np.cov(err_prior.T) - S_hat) / np.outer(sd8, sd8)))),
    narrow=dict(sd_F_mc=float(err_narrow[:, 2].std()), sd_F_pred=float(np.sqrt(bud_narrow["smoothing"][2, 2] + bud_narrow["measurement"][2, 2])), sd_F_hat=float(sd8[2])))
f_, p_, n_ = results["a3"]["fixed"], results["a3"]["prior"], results["a3"]["narrow"]
print(f"fixed truth:      error of F: mean {f_['bias_F_mc']:+.4f} (smoothing term {f_['bias_F_pred']:+.4f}), sd {f_['sd_F_mc']:.4f} (measurement term {f_['sd_F_pred']:.4f})")
print(f"truth from prior: sd {p_['sd_F_mc']:.4f}; S_hat says {p_['sd_F_hat']:.4f} = sqrt({p_['sd_F_smoothing']:.4f}^2 + {p_['sd_F_measurement']:.4f}^2)")
print(f"narrow ensemble:  sd {n_['sd_F_mc']:.4f}; decomposition with the true ensemble {n_['sd_F_pred']:.4f}; S_hat still says {n_['sd_F_hat']:.4f}")

# %%
# model parameters: the world has b, the retrieval uses B_HAT
N_B = 1000
b_draws = B_HAT + rng.standard_normal((N_B, 3)) * U_B
# >>> SOLUTION
err_b = np.array([G8 @ (jacobian(CENTRES, b) @ X_TRUE - Y8) for b in b_draws])
# === STUB
#| err_b = ...   # TODO: retrieval error caused by each draw of b alone (no noise, truth X_TRUE), shape (N_B, 3)
# <<< END
per_b = np.abs(G8 @ KB8)[2] * U_B
results["a3"]["model"] = dict(sd_F_mc=float(err_b[:, 2].std()), sd_F_pred=sdF(bud["model"]), per_parameter=dict(zip(B_NAMES, per_b.tolist())),
                              dF_per_unit=dict(zip(B_NAMES, (G8 @ KB8)[2].tolist())))
print(f"model parameters: sd of F {results['a3']['model']['sd_F_mc']:.4f} by Monte Carlo through the full model; G K_b S_b K_b^T G^T gives {sdF(bud['model']):.4f}")
print("  per parameter:", {k: round(v, 4) for k, v in results["a3"]["model"]["per_parameter"].items()})

print(f"\n{'n_avg':>6s} {'smoothing':>10s} {'measurement':>12s} {'model param.':>13s} {'S_hat says':>11s} {'total':>7s}")
results["a3"]["budget"] = {}
for n_avg in (1, 10, 100, 10_000):
    S_e = S_E8 / n_avg
    _, S, G, A = oe_linear(K8, S_e, X_A, S_A, Y8)
    bd = error_budget(G, A, S_e, S_A, KB8, S_B)
    row = dict(smoothing=sdF(bd["smoothing"]), measurement=sdF(bd["measurement"]), model=sdF(bd["model"]), s_hat=sdF(S),
               total=sdF(bd["smoothing"] + bd["measurement"] + bd["model"]))
    results["a3"]["budget"][str(n_avg)] = row
    print(f"{n_avg:6d} {row['smoothing']:10.4f} {row['measurement']:12.4f} {row['model']:13.4f} {row['s_hat']:11.4f} {row['total']:7.4f}")
def f_terms(n_avg):
    """Measurement and model-parameter standard deviations of F for n_avg averaged pixel-frames."""
    _, _, G, A = oe_linear(K8, S_E8 / n_avg, X_A, S_A, Y8)
    bd = error_budget(G, A, S_E8 / n_avg, S_A, KB8, S_B)
    return sdF(bd["measurement"]), sdF(bd["model"])

# >>> SOLUTION
n_cross = next(n for n in range(1, 1000) if f_terms(n)[0] <= f_terms(n)[1])
# === STUB
#| n_cross = ...   # TODO: smallest number of pixel-frames at which the measurement error is no larger than the model-parameter error
# <<< END
results["a3"]["n_cross"] = int(n_cross)
results["a3"]["s_hat_too_small_at_10000"] = float(results["a3"]["budget"]["10000"]["total"] / results["a3"]["budget"]["10000"]["s_hat"])
print(f"the measurement error falls below the model-parameter error at {n_cross} pixel-frames;"
      f" at 10 000 the total error is {results['a3']['s_hat_too_small_at_10000']:.0f} times what S_hat says")

# %% [markdown]
# **The two-band camera in the same terms.** For two bands and a flat prior, $G = K^{-1}$ and the smoothing error is zero. The reflectance slope cannot be retrieved, so it becomes a **model parameter** with assumed value zero. Compute $GK_b$ for $\mathbf b = (a, \delta, h, \theta_s)$: the error of $F$ per unit of each.

# %%
KB2 = np.column_stack([K8[[IN, OUT], 1], model_parameter_jacobian(X_TRUE, CENTRES)[[IN, OUT]]])     # columns: slope, shift, height, sun
# >>> SOLUTION
dF_two = (G2 @ KB2)[1]
# === STUB
#| dF_two = ...   # TODO: error of F per unit of each model parameter, for the two-band retrieval with a flat prior
# <<< END
U_B2 = np.concatenate([[0.0002], U_B])
results["a3"]["two_band"] = dict(dF_per_unit=dict(zip(("slope",) + B_NAMES, dF_two.tolist())),
                                 dF_at_u=dict(zip(("slope",) + B_NAMES, (dF_two * U_B2).tolist())))
for name, c, u, unit in zip(("slope",) + B_NAMES, dF_two, U_B2, ("per nm", "nm", "m", "deg")):
    print(f"  {name:10s} dF per unit {c:+10.4f}; at {u:g} {unit}: {c * u:+.4f}")
print("  eight channels, for comparison:", {k: round(float(v), 4) for k, v in zip(B_NAMES, (G8 @ KB8)[2])})

# %% [markdown]
# **Stop and explain.** (a) In the fixed-truth experiment the error of $F$ has a non-zero mean. Is the retrieval wrong? (b) When is $\hat S$ the covariance of the retrieval error, and which two of your experiments show it failing? (c) The budget table has a column that does not move with `n_avg`. What does it mean for a map averaged over a plot of 1000 pixels? (d) Compare the two-band and the eight-channel sensitivities to the spectral shift.

# %% [markdown] solution
# **Answer.** (a) No. For one fixed scene the smoothing error $(A - I)(\mathbf x - \mathbf x_a)$ is a bias: the retrieval withholds 15 % of the scene's departure from the prior mean, here $0.15 \times 0.5 = 0.075$ in $F$, plus 0.002 of cross-talk from reflectance and slope. Over the ensemble of scenes the prior describes, that bias averages to zero and appears as the variance $S_s$. It is the "coverage for a fixed truth against coverage averaged over the prior" of Week 1.9. (b) $\hat S = S_s + S_m$ exactly when the true states are distributed as the prior says and the forward model, its parameters and the noise covariance are right. The narrow ensemble shows the first condition failing: $\hat S$ overstates the error, because the prior was wider than the population. The model-parameter experiment shows the second: $\hat S$ contains no $S_f$ at all. (c) Measurement error falls as $1/\sqrt{n}$ and smoothing error falls as the data take over, but $GK_b(\mathbf b - \hat{\mathbf b})$ is the same for every pixel that shares $\mathbf b$. From 31 pixel-frames on it is the largest term, and the average over a plot is no better than a few tens of pixel-frames. At 10 000 pixel-frames the retrieval's own $\hat S$ is 18 times too small. (The model-parameter term itself grows a little with `n_avg`, from 0.065 to 0.077: as the prior loses weight, the gain on everything in the data rises, errors of the forward model included.) (d) The two-band $F$ moves by 41 per nm of common shift: 5 pm cost 0.21, or 14 % of the signal, the flank sensitivity of Week 1.7. Eight channels move by about $-4$ per nm: channels on both flanks of the band and on both sides of the feature constrain each other. More channels do not only reduce noise; they reduce the gain on model-parameter errors, and they make it possible to retrieve the shift (A4).

# %% [markdown]
# ## A4. A non-linear version: Gauss–Newton, Hamiltonian Monte Carlo and an exact answer
#
# Put the spectral shift $\delta$ into the state. The forward model $\mathbf f(\mathbf x) = K(\delta)\,(r, a, F)^\top$ is now non-linear. The cell below tabulates $K(\delta)$ on a grid and returns fast, vectorised functions for it and its derivative (a cubic spline; given).
#
# **Optimal estimation for a non-linear model** is the Gauss–Newton iteration for the maximum of the posterior,
#
# $$\mathbf x_{i+1} = \mathbf x_a + \big(K_i^\top S_\epsilon^{-1}K_i + S_a^{-1}\big)^{-1}K_i^\top S_\epsilon^{-1}\big[\mathbf y - \mathbf f(\mathbf x_i) + K_i(\mathbf x_i - \mathbf x_a)\big],$$
#
# with $\hat S$ from the Jacobian at convergence. It returns the MAP and a Gaussian around it.
#
# 1. Write `gauss_newton`.
# 2. Write `log_posterior_and_gradient` (vectorised over chains), for the Hamiltonian Monte Carlo sampler given below.
# 3. Write `exact_by_quadrature`: given $\delta$, the model is linear and Gaussian in the rest, so the posterior is a mixture over a grid of $\delta$ of Gaussians with weights prior$(\delta)$ $\times$ evidence$(\mathbf y \mid \delta)$ (Week 1.9). This is the reference both approximations are judged against.
#
# Two cases:
#
# - **Case 1, eight channels**, state $(r, a, F, \delta)$, prior $\delta \sim \mathcal N(0, 0.02^2)$ nm, one pixel-frame.
# - **Case 2, the two-band camera with its in-band filter at the depth minimum** (the design rule of Week 1.7), state $(r, F, \delta)$, prior $\delta \sim \mathcal N(0, 0.03^2)$ nm, 100 pixel-frames, true shift $+0.04$ nm.

# %%
def make_model(centres, cols, half_range=0.30, n_nodes=121):
    """Fast forward model y = K(delta) x_lin for states X of shape (chains, n_lin + 1); the last element is delta."""
    nodes = np.linspace(-half_range, half_range, n_nodes)
    spline = CubicSpline(nodes, np.stack([jacobian(centres, (s, B_HAT[1], B_HAT[2]))[:, cols] for s in nodes]), axis=0)
    c, x0, step = spline.c, nodes[0], nodes[1] - nodes[0]            # c[k, i] multiplies (delta - node_i)^(3 - k)

    def K_of(delta):
        """K and dK/d delta at each delta; shapes (chains, m, n_lin)."""
        delta = np.atleast_1d(delta)
        i = np.clip(((delta - x0) / step).astype(int), 0, n_nodes - 2)
        t = (delta - nodes[i])[:, None, None]
        return ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i], (3 * c[0, i] * t + 2 * c[1, i]) * t + c[2, i]

    def forward(X):
        X = np.atleast_2d(X)
        return np.einsum("cmn,cn->cm", K_of(X[:, -1])[0], X[:, :-1])

    def jac(X):
        """Jacobian with respect to the full state, shape (chains, m, n_lin + 1)."""
        X = np.atleast_2d(X)
        K, dK = K_of(X[:, -1])
        return np.concatenate([K, np.einsum("cmn,cn->cm", dK, X[:, :-1])[:, :, None]], axis=2)

    return forward, jac, K_of


def gauss_newton(forward, jac, y, S_e, x_a, S_a, tol=1e-6, max_iter=50):
    """MAP by Gauss-Newton from the prior mean. Returns x_hat, S_hat and the number of iterations."""
    # >>> SOLUTION
    S_e_inv, S_a_inv = np.linalg.inv(S_e), np.linalg.inv(S_a)
    x = x_a.copy()
    for it in range(1, max_iter + 1):
        K = jac(x)[0]
        S = np.linalg.inv(K.T @ S_e_inv @ K + S_a_inv)
        x_new = x_a + S @ K.T @ S_e_inv @ (y - forward(x)[0] + K @ (x - x_a))
        converged = np.max(np.abs(x_new - x) / np.sqrt(np.diag(S))) < tol
        x = x_new
        if converged:
            break
    K = jac(x)[0]
    return x, np.linalg.inv(K.T @ S_e_inv @ K + S_a_inv), it
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def log_posterior_and_gradient(X, forward, jac, y, S_e_inv, x_a, S_a_inv):
    """Unnormalised log posterior and its gradient for states X of shape (chains, n). Returns (chains,), (chains, n)."""
    # >>> SOLUTION
    res, dx = y - forward(X), X - x_a
    w_res, w_dx = res @ S_e_inv, dx @ S_a_inv
    lp = -0.5 * np.sum(w_res * res, axis=1) - 0.5 * np.sum(w_dx * dx, axis=1)
    return lp, np.einsum("cmn,cm->cn", jac(X), w_res) - w_dx
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def hmc(logp_grad, z0, n_draws, step, n_leapfrog, rng):
    """Hamiltonian Monte Carlo with unit mass, vectorised over chains. z0 has shape (chains, n). Given.

    Each iteration draws momenta, integrates Hamilton's equations with `n_leapfrog` leapfrog steps of a jittered
    step size, and accepts or rejects each chain with the Metropolis rule on the change of total energy.
    """
    z = z0.copy()
    lp, grad = logp_grad(z)
    draws, accepted = np.empty((n_draws,) + z.shape), np.zeros(len(z))
    for i in range(n_draws):
        p0 = rng.standard_normal(z.shape)
        e = step * rng.uniform(0.7, 1.3)
        z_new, p = z.copy(), p0 + 0.5 * e * grad
        for leap in range(n_leapfrog):
            z_new = z_new + e * p
            lp_new, grad_new = logp_grad(z_new)
            p = p + (e if leap < n_leapfrog - 1 else 0.5 * e) * grad_new
        log_ratio = lp_new - 0.5 * np.sum(p**2, axis=1) - lp + 0.5 * np.sum(p0**2, axis=1)
        accept = np.log(rng.uniform(size=len(z))) < np.nan_to_num(log_ratio, nan=-np.inf)
        z[accept], lp[accept], grad[accept] = z_new[accept], lp_new[accept], grad_new[accept]
        accepted += accept
        draws[i] = z
    return draws, accepted / n_draws


def exact_by_quadrature(K_of, y, S_e, x_a, S_a, grid):
    """Posterior as a mixture over a grid of delta. Returns weights, conditional means (len(grid), n_lin) and covariances.

    Assumes a prior covariance without correlation between delta and the other state elements. `K_of(grid)[0]` has
    shape (len(grid), m, n_lin); `@`, `np.linalg.inv` and `np.linalg.slogdet` all work on such stacks of matrices.
    """
    # >>> SOLUTION
    n_lin = len(x_a) - 1
    xa_l, Sa_l = x_a[:n_lin], S_a[:n_lin, :n_lin]
    K = K_of(grid)[0]
    Kt = np.swapaxes(K, 1, 2)
    C = K @ Sa_l @ Kt + S_e                                        # evidence covariance given delta
    C_inv = np.linalg.inv(C)
    G = Sa_l @ Kt @ C_inv
    resid = y - K @ xa_l
    means = xa_l + np.einsum("gnm,gm->gn", G, resid)
    covs = Sa_l - G @ K @ Sa_l
    log_w = (-0.5 * np.einsum("gm,gmk,gk->g", resid, C_inv, resid) - 0.5 * np.linalg.slogdet(C)[1]
             - 0.5 * (grid - x_a[-1]) ** 2 / S_a[-1, -1])           # log evidence given delta + log prior of delta
    w = np.exp(log_w - log_w.max())
    return w / w.sum(), means, covs
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def mixture_moments(w, mu, var):
    """Mean, standard deviation and skewness of a mixture of normal distributions."""
    m = np.sum(w * mu)
    v = np.sum(w * (var + (mu - m) ** 2))
    return float(m), float(np.sqrt(v)), float(np.sum(w * ((mu - m) ** 3 + 3 * (mu - m) * var)) / v**1.5)


def mixture_interval(w, mu, var, p=0.95):
    """Central interval of a mixture of normal distributions, from its distribution function on a grid."""
    sd = np.sqrt(var)
    f = np.linspace((mu - 6 * sd).min(), (mu + 6 * sd).max(), 1501)
    cdf = ndtr((f[:, None] - mu[None, :]) / sd[None, :]) @ w
    return np.interp([(1 - p) / 2, (1 + p) / 2], cdf, f)


def run_case(centres, cols, x_true, x_a, S_a, n_avg, step, n_leapfrog, n_draws=3000, n_warm=300, n_chains=8):
    """Simulate one measurement and return Gauss-Newton, HMC and exact summaries for F (second-to-last state element)."""
    forward, jac, K_of = make_model(centres, cols)
    y0 = forward(x_true)[0]
    S_e = np.diag(noise_sd(y0, n_avg) ** 2)
    y = y0 + np.sqrt(np.diag(S_e)) * rng.standard_normal(len(y0))
    x_map, S_map, n_iter = gauss_newton(forward, jac, y, S_e, x_a, S_a)
    sd_map = np.sqrt(np.diag(S_map))
    # sample in coordinates scaled by the Gauss-Newton standard deviations: z = (x - x_map) / sd_map
    S_e_inv, S_a_inv = np.linalg.inv(S_e), np.linalg.inv(S_a)
    def logp_grad(z):
        lp, grad = log_posterior_and_gradient(x_map + z * sd_map, forward, jac, y, S_e_inv, x_a, S_a_inv)
        return lp, grad * sd_map
    with np.errstate(all="ignore"):
        draws, acc = hmc(logp_grad, 0.5 * rng.standard_normal((n_chains, len(x_a))), n_draws + n_warm, step, n_leapfrog, rng)
    chains = x_map + draws[n_warm:] * sd_map                           # (draws, chains, n)
    ds = az.convert_to_dataset(np.swapaxes(chains, 0, 1))
    flat = chains.reshape(-1, len(x_a))
    grid = np.linspace(x_a[-1] - 6 * np.sqrt(S_a[-1, -1]), x_a[-1] + 6 * np.sqrt(S_a[-1, -1]), 1201)
    w, mu, cov = exact_by_quadrature(K_of, y, S_e, x_a, S_a, grid)
    m_ex, sd_ex, skew_ex = mixture_moments(w, mu[:, -1], cov[:, -1, -1])
    lo, hi = mixture_interval(w, mu[:, -1], cov[:, -1, -1])
    iF = len(x_a) - 2
    out = dict(F_true=float(x_true[iF]), n_iter=int(n_iter),
               oe=dict(F=float(x_map[iF]), sd_F=float(sd_map[iF]), delta=float(x_map[-1]), sd_delta=float(sd_map[-1])),
               hmc=dict(F=float(flat[:, iF].mean()), sd_F=float(flat[:, iF].std()), skew_F=float(stats.skew(flat[:, iF])),
                        delta=float(flat[:, -1].mean()), sd_delta=float(flat[:, -1].std()),
                        q025=float(np.quantile(flat[:, iF], 0.025)), q975=float(np.quantile(flat[:, iF], 0.975)),
                        rhat_max=float(az.rhat(ds).x.values.max()), ess_min=float(az.ess(ds).x.values.min()),
                        ess_tail_min=float(az.ess(ds, method="tail").x.values.min()), accept=float(acc.mean())),
               exact=dict(F=m_ex, sd_F=sd_ex, skew_F=skew_ex, q025=float(lo), q975=float(hi),
                          delta=float(np.sum(w * grid)), sd_delta=float(np.sqrt(np.sum(w * grid**2) - np.sum(w * grid) ** 2))))
    return out, flat, (x_map, S_map)

def report(case):
    print(f"  truth F = {case['F_true']:.3f}; Gauss-Newton converged in {case['n_iter']} iterations")
    print(f"  {'':12s} {'F':>7s} {'sd(F)':>7s} {'skew':>6s} {'2.5 %':>7s} {'97.5 %':>7s} {'delta':>8s} {'sd':>7s}")
    o, h, e = case["oe"], case["hmc"], case["exact"]
    print(f"  {'Gauss-Newton':12s} {o['F']:7.3f} {o['sd_F']:7.3f} {0:6.2f} {o['F'] - 1.96 * o['sd_F']:7.3f} {o['F'] + 1.96 * o['sd_F']:7.3f} {o['delta']:8.4f} {o['sd_delta']:7.4f}")
    print(f"  {'HMC':12s} {h['F']:7.3f} {h['sd_F']:7.3f} {h['skew_F']:6.2f} {h['q025']:7.3f} {h['q975']:7.3f} {h['delta']:8.4f} {h['sd_delta']:7.4f}"
          f"   (R-hat {h['rhat_max']:.3f}, ESS bulk {h['ess_min']:.0f}, tail {h['ess_tail_min']:.0f}, acceptance {h['accept']:.2f})")
    print(f"  {'exact':12s} {e['F']:7.3f} {e['sd_F']:7.3f} {e['skew_F']:6.2f} {e['q025']:7.3f} {e['q975']:7.3f} {e['delta']:8.4f} {e['sd_delta']:7.4f}")

rng = np.random.default_rng(244)        # a fresh generator for this part
print("Case 1: eight channels, shift retrieved, one pixel-frame")
case1, flat1, _ = run_case(CENTRES, [0, 1, 2], np.array([0.40, 0.0002, 1.5, 0.010]), np.append(X_A, 0.0),
                           np.diag(np.append(np.diag(S_A), 0.02**2)), n_avg=1, step=0.35, n_leapfrog=8)
report(case1)

# the in-band centre at which the band depth is smallest (Week 1.7)
scan = np.arange(760.30, 760.50, 0.001)
depth_scan = np.array([jacobian([c, 757.9])[0, 0] for c in scan]) / jacobian([757.9])[0, 0]
C_MIN = float(scan[np.argmin(depth_scan)])
print(f"\nCase 2: two bands, in-band filter at the depth minimum ({C_MIN:.3f} nm, depth {depth_scan.min():.4f}), 100 pixel-frames, true shift +0.04 nm")
X_A2, S_A2D = np.array([0.35, 1.0, 0.0]), np.diag([0.15**2, 1.0**2, 0.03**2])
case2, flat2, (x_map2, S_map2) = run_case([C_MIN, 757.9], [0, 2], np.array([0.40, 1.5, 0.04]), X_A2, S_A2D, n_avg=100, step=0.12, n_leapfrog=30)
report(case2)
results["a4"] = dict(case1=case1, case2=case2, c_min=C_MIN)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, flat, iF, title in ((ax[0], flat1, 2, "case 1: eight channels"), (ax[1], flat2, 1, "case 2: two bands at the depth minimum")):
    a.plot(1000 * flat[::8, -1], flat[::8, iF], ".", ms=2, alpha=0.4); a.set_xlabel("shift (pm)"); a.set_ylabel("F"); a.set_title(title)
ax[1].errorbar(1000 * x_map2[2], x_map2[1], 1.96 * np.sqrt(S_map2[1, 1]), 1960 * np.sqrt(S_map2[2, 2]), color="C1", capsize=3, label="Gauss-Newton, 95 %")
ax[1].axhline(1.5, color="k", lw=0.6); ax[1].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Is case 2 one unlucky draw?** Repeat it 400 times with the truth drawn from the prior (reflectance, fluorescence and shift) and count how often the 95 % interval contains the true $F$: for the Gauss–Newton Gaussian, and for the exact posterior. (Hamiltonian Monte Carlo is too slow to repeat 400 times here; the exact mixture stands in for it.) The noise covariance is held at the value for the reference scene, so that the model is exactly the one the retrieval assumes.

# %%
forward2, jac2, K_of2 = make_model([C_MIN, 757.9], [0, 2])
S_E_REP = np.diag(noise_sd(forward2(np.array([0.40, 1.5, 0.0]))[0], 100) ** 2)
grid_rep = np.linspace(-0.18, 0.18, 241)
N_REP = 400
hits_oe, hits_exact, z_oe = 0, 0, []
for _ in range(N_REP):
    x_t = rng.multivariate_normal(X_A2, S_A2D)
    y = forward2(x_t)[0] + np.sqrt(np.diag(S_E_REP)) * rng.standard_normal(2)
    # >>> SOLUTION
    x_m, S_m, _ = gauss_newton(forward2, jac2, y, S_E_REP, X_A2, S_A2D)
    w, mu, cov = exact_by_quadrature(K_of2, y, S_E_REP, X_A2, S_A2D, grid_rep)
    lo, hi = mixture_interval(w, mu[:, 1], cov[:, 1, 1])
    z = (x_m[1] - x_t[1]) / np.sqrt(S_m[1, 1])
    # === STUB
    #| x_m, S_m, _ = ...   # TODO: Gauss-Newton
    #| lo, hi = ...        # TODO: central 95 % interval of F from the exact mixture
    #| z = ...             # TODO: Gauss-Newton error of F in units of its reported standard deviation
    # <<< END
    hits_oe += abs(z) < 1.959964
    hits_exact += lo < x_t[1] < hi
    z_oe.append(z)
z_oe = np.array(z_oe)
results["a4"]["coverage"] = dict(oe=float(hits_oe / N_REP), exact=float(hits_exact / N_REP), z_sd=float(z_oe.std()), z_mean=float(z_oe.mean()),
                                 n_rep=N_REP)
print(f"coverage of the 95 % interval for F over {N_REP} scenes from the prior: Gauss-Newton {hits_oe / N_REP:.3f}, exact posterior {hits_exact / N_REP:.3f}")
print(f"Gauss-Newton error in units of its own sd: mean {z_oe.mean():+.2f}, sd {z_oe.std():.2f}")

# %% [markdown]
# **Stop and explain.** (a) In case 1 the three answers agree. Why, although the model is non-linear in $\delta$? (b) In case 2 Gauss–Newton leaves $\delta$ at its prior and reports a small uncertainty of $F$. Which entry of the Jacobian is responsible, and what is the shape of the true posterior? (c) Week 1.7 recommended the depth minimum because the first-order sensitivity to the filter centre vanishes there. What has this lab added to that recommendation? (d) MAP against posterior mean: which is the better estimate in case 2?

# %% [markdown] solution
# **Answer.** (a) Non-linearity matters only over the region the posterior occupies. Eight channels determine the shift to 4.6 pm from a single pixel-frame; over $\pm 10$ pm the band means are straight lines in $\delta$ to a good approximation, so the posterior is Gaussian and the linearisation at the MAP describes it: Gauss–Newton and the exact posterior agree to four decimals in mean and standard deviation, and the sampler agrees with both to within its Monte Carlo error of about 0.002. Rodgers calls this *moderately non-linear*: iteration is needed to find the solution, and linear error analysis is valid at it. (b) At the depth minimum $\partial d/\partial\delta = 0$, so the $\delta$-column of the Jacobian is essentially zero at the prior mean. To first order the data say nothing about $\delta$ and $\delta$ does nothing to the data: Gauss–Newton returns the prior for $\delta$ and a covariance of $F$ that contains noise only. But the depth rises quadratically on both sides of the minimum, so every non-zero shift makes the assumed depth too small and the linearised $F$ too large. The posterior is a parabola-shaped ridge in the $(\delta, F)$ plane: $F \approx F_0 - c\,\delta^2$. Its marginal for $F$ is a scaled chi-square flipped to the low side and blurred by the noise: skewness $-1.86$, mean 0.08 below the MAP (that is $c\,\sigma_\delta^2$), standard deviation 0.132 against the 0.062 that Gauss–Newton reports. Over scenes drawn from the prior the Gaussian interval covers 78 %, and the exact posterior's interval 94 %, consistent with the 95 % it must reach when truth and prior agree (Week 1.9; with 400 scenes the binomial standard error is 1.1 %). Hamiltonian Monte Carlo reproduces the exact mean, standard deviation and interval to within 0.01. Its skewness, $-1.66$, is the least certain number in the table: a third moment of a long-tailed distribution rests on the few draws far out on the ridge, and neither $\hat R$ nor the bulk effective sample size (Week 1.13) says how well those were sampled. (c) The design rule removes the first-order term and leaves a second-order term that is one-sided, cannot be averaged away and is invisible to any first-order budget: law of propagation, Rodgers' $GK_bS_bK_b^\top G^\top$ and the Gauss–Newton $\hat S$ all report zero. At the minimum a prior of 30 pm on the shift moves the posterior mean 0.08 below the MAP and its 2.5 % point 0.43 below it. The rule is still right (on the flank the same 30 pm would cost 1.2), but the budget at the minimum must be computed to second order or by sampling. An off-axis pixel is the extreme case: its shift is always to the blue (Week 1.7), so the "prior" is one-sided to begin with. (d) The MAP sits at $\delta = 0$, the top of the ridge, which is the least representative point of the posterior: nearly all its mass lies at lower $F$. The posterior mean is the minimum-mean-square-error estimate, and here it is closer to the truth on average. A MAP is also not invariant under a change of variables, while posterior probabilities are.

# %% [markdown]
# ## A5. The function-space view: a spatial prior along a transect
#
# Now the state is a **function**: fluorescence along a transect of $n$ pixels, $F(s)$. Each pixel has been through the two-band retrieval, which is exactly determined, so the measurement is $\mathbf y = \mathbf F + \boldsymbol\epsilon$ with $K = I$ and $S_\epsilon = \sigma^2 I$ ($\sigma = 0.26$: one pixel, six frames). The prior is a Gaussian process: mean 1, covariance
#
# $$S_a(s, s') = \sigma_0^2 + \sigma_a^2\exp\big(-(s - s')^2/2\ell^2\big),$$
#
# an uncertain level plus smooth variation with correlation length $\ell$.
#
# 1. Write `spatial_oe` with the measurement-space form of the gain, $G = S_a(S_a + S_\epsilon)^{-1}$ (why not the other form? Try to invert $S_a$), and `spatial_log_evidence`, $\log\mathcal N(\mathbf y; \mathbf x_a, S_a + S_\epsilon)$ (Week 1.9).
# 2. The truth is the profile below: a Gaussian hot spot (standard deviation 10 pixels) on a level of 1. For $\ell$ from 2 to 40 pixels compute $d_s$, the root-mean-square smoothing error of *this* profile, the root-mean-square measurement error, and the log evidence of one simulated data set.
# 3. At the $\ell$ the evidence prefers: plot three rows of the averaging kernel; compute the number of pixels per degree of freedom; and push a **common** error of $+0.10$ in $F$ (a band depth wrong by 0.1 % for all pixels) through the retrieval.
# 4. Refine the grid four-fold (each new pixel collects a quarter of the light, so its noise variance is four times larger). Compare $d_s$ for the Gaussian-process prior, whose $\ell$ is a physical length, with a "white" prior $S_a = \sigma_a^2 I$ per pixel.

# %%
def sq_exp(s, ell, sd_a, sd_0=1.0):
    """Prior covariance on positions s: an uncertain level plus a squared-exponential term."""
    return sd_0**2 + sd_a**2 * np.exp(-0.5 * (s[:, None] - s[None, :]) ** 2 / ell**2)

def spatial_oe(y, var_e, x_a, S_a):
    """Retrieval with K = I and independent noise of variance var_e. Returns x_hat, S_hat and A (= G)."""
    # >>> SOLUTION
    A = cho_solve(cho_factor(S_a + var_e * np.eye(len(y))), S_a).T          # S_a (S_a + S_e)^-1; both are symmetric
    return x_a + A @ (y - x_a), S_a - A @ S_a, A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def spatial_log_evidence(y, var_e, x_a, S_a):
    """log N(y; x_a, S_a + S_e), from one Cholesky factorisation."""
    # >>> SOLUTION
    cho = np.linalg.cholesky(S_a + var_e * np.eye(len(y)))
    alpha = solve_triangular(cho, y - x_a, lower=True)
    return float(-0.5 * alpha @ alpha - np.log(np.diag(cho)).sum() - 0.5 * len(y) * np.log(2 * np.pi))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(245)        # a fresh generator: this part does not depend on how many draws the sampler used
N_PIX, SIGMA_PIX, SD_A = 200, 0.26, 0.4
s = np.arange(N_PIX, dtype=float)
truth_profile = 1.0 + np.exp(-0.5 * (s - 120.0) ** 2 / 10.0**2)
y_profile = truth_profile + SIGMA_PIX * rng.standard_normal(N_PIX)
x_a_profile = np.ones(N_PIX)
results["a5"] = dict(sweep={})
print(f"{'ell':>4s} {'d_s':>7s} {'smoothing rms':>14s} {'measurement rms':>16s} {'total rms':>10s} {'actual rmse':>12s} {'log evidence':>13s}")
for ell in (2.0, 5.0, 10.0, 15.0, 25.0, 40.0):
    x_hat_p, S_hat_p, A_p = spatial_oe(y_profile, SIGMA_PIX**2, x_a_profile, sq_exp(s, ell, SD_A))
    log_ev = spatial_log_evidence(y_profile, SIGMA_PIX**2, x_a_profile, sq_exp(s, ell, SD_A))
    # >>> SOLUTION
    smooth = (A_p - np.eye(N_PIX)) @ (truth_profile - x_a_profile)
    meas_var = SIGMA_PIX**2 * np.sum(A_p**2, axis=1)
    # === STUB
    #| smooth = ...     # TODO: smoothing error of the true profile, per pixel
    #| meas_var = ...   # TODO: variance of the measurement error, per pixel (the diagonal of G S_e G^T)
    # <<< END
    row = dict(dofs=dofs(A_p), smoothing=float(np.sqrt(np.mean(smooth**2))), measurement=float(np.sqrt(np.mean(meas_var))),
               rmse=float(np.sqrt(np.mean((x_hat_p - truth_profile) ** 2))), log_evidence=log_ev, peak_bias=float(smooth[120]),
               sd_hat=float(np.sqrt(np.mean(np.diag(S_hat_p)))))
    row["total"] = float(np.hypot(row["smoothing"], row["measurement"]))
    results["a5"]["sweep"][str(int(ell))] = row
    print(f"{ell:4.0f} {row['dofs']:7.2f} {row['smoothing']:14.4f} {row['measurement']:16.4f} {row['total']:10.4f} {row['rmse']:12.4f} {log_ev:13.2f}")
ELL_BEST = float(max(results["a5"]["sweep"], key=lambda k: results["a5"]["sweep"][k]["log_evidence"]))
x_hat_p, S_hat_p, A_p = spatial_oe(y_profile, SIGMA_PIX**2, x_a_profile, sq_exp(s, ELL_BEST, SD_A))
# >>> SOLUTION
pixels_per_dof = float(1 / A_p[100, 100])
common_out = A_p @ np.full(N_PIX, 0.10)
# === STUB
#| pixels_per_dof = ...   # TODO: reciprocal of the diagonal of A in the middle of the transect
#| common_out = ...       # TODO: what the retrieval returns for an error of +0.10 common to all pixels
# <<< END
half = A_p[100] > A_p[100, 100] / 2
results["a5"].update(ell_best=ELL_BEST, rmse_raw=float(np.sqrt(np.mean((y_profile - truth_profile) ** 2))), pixels_per_dof=pixels_per_dof,
                     kernel_fwhm=int(half.sum()), row_sum=float(A_p[100].sum()), common_out_mean=float(common_out[20:180].mean()),
                     z_sd=float(np.std((x_hat_p - truth_profile) / np.sqrt(np.diag(S_hat_p)))))
print(f"\nevidence prefers ell = {ELL_BEST:.0f}: raw rmse {results['a5']['rmse_raw']:.3f}, retrieved rmse {results['a5']['sweep'][str(int(ELL_BEST))]['rmse']:.3f}")
print(f"averaging kernel at pixel 100: peak {A_p[100, 100]:.3f} ({pixels_per_dof:.1f} pixels per degree of freedom), full width at half maximum"
      f" {results['a5']['kernel_fwhm']} pixels, row sum {results['a5']['row_sum']:.3f}")
print(f"a common error of +0.100 comes out as {results['a5']['common_out_mean']:+.3f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(s, y_profile, ".", ms=3, color="0.6", label="per-pixel FLD"); ax[0].plot(s, truth_profile, "k", lw=1, label="truth")
ax[0].plot(s, x_hat_p, "C1", label="with the spatial prior"); ax[0].fill_between(s, x_hat_p - 2 * np.sqrt(np.diag(S_hat_p)), x_hat_p + 2 * np.sqrt(np.diag(S_hat_p)), color="C1", alpha=0.25)
ax[0].set_xlabel("pixel"); ax[0].set_ylabel("F"); ax[0].legend()
for i in (30, 100, 120):
    ax[1].plot(s, A_p[i], label=f"row {i}")
ax[1].set_xlabel("pixel"); ax[1].set_title("rows of the averaging kernel"); ax[1].legend(); plt.tight_layout(); plt.show()

# grid refinement: the same transect with pixels a quarter as wide
s_fine = np.arange(4 * N_PIX, dtype=float) / 4
results["a5"]["refine"] = {}
for label, S_coarse, S_fine in (("Gaussian process", sq_exp(s, ELL_BEST, SD_A), sq_exp(s_fine, ELL_BEST, SD_A)),
                                ("white per pixel", SD_A**2 * np.eye(N_PIX), SD_A**2 * np.eye(4 * N_PIX))):
    d_coarse = dofs(spatial_oe(np.zeros(N_PIX), SIGMA_PIX**2, np.zeros(N_PIX), S_coarse)[2])
    d_fine = dofs(spatial_oe(np.zeros(4 * N_PIX), 4 * SIGMA_PIX**2, np.zeros(4 * N_PIX), S_fine)[2])
    results["a5"]["refine"][label] = dict(coarse=d_coarse, fine=d_fine)
    print(f"{label:17s} prior: d_s = {d_coarse:7.2f} on 200 pixels, {d_fine:7.2f} on 800 pixels of a quarter of the width")

# %% [markdown]
# **Stop and explain.** (a) The retrieved map has 200 values. How many numbers were measured, and what is the spatial resolution of the product? (b) Which error did the spatial prior reduce, which did it introduce, and which did it leave untouched? (c) Why does the Gaussian-process prior give the same $d_s$ on both grids while the white prior does not, and why does that matter?

# %% [markdown] solution
# **Answer.** (a) $d_s = 13.3$ at the correlation length of 15 pixels that the evidence prefers (the uncertain level is one of them): one independent number per 16 pixels in the interior, $1/A_{ii}$. A row of the averaging kernel is the point-spread function of the product: 19 pixels wide at half maximum. Structure narrower than that is returned attenuated, whatever the pixel size of the map. A product delivered without its averaging kernel invites users to interpret single pixels. (b) The measurement error fell from 0.26 to 0.06 per pixel, because each value now draws on about 16 pixels. In exchange the retrieval has a smoothing error: the hot spot is flattened, its peak underestimated by 0.08 here and by 0.23 to 0.42 when $\ell$ is chosen too long (25 or 40 pixels). The evidence weighs exactly this trade: it falls by 7 and by 29 log units for those two choices, and by 21 for $\ell = 2$, where the noise is hardly reduced. The common error of $+0.10$ comes out as $+0.10$: rows of the averaging kernel sum to one, so anything shared by the pixels passes through unchanged. A spatial prior is a statement about the scene, and it cannot remove an error of the forward model. (c) The Gaussian-process prior is a statement about the function $F(s)$: a variance and a correlation length in physical units. Refining the grid adds pixels that are correlated with their neighbours under the prior and carry proportionally less light each, so the information is unchanged, and the posterior has a limit as the grid is refined. The white prior says that every pixel is independent with variance $\sigma_a^2$, whatever its size: on a finer grid that is a different, rougher function with four times as many free values, and the answer changes with the discretisation. A prior for a field has to be specified on the function, and the grid is then a numerical detail. This is the starting point of Stuart's treatment of inverse problems, and it is why a regularisation parameter "per pixel" has to be retuned whenever the resolution changes.

# %% [markdown]
# ## Part B — Your two-band frames as an optimal-estimation retrieval
#
# **Own data, about 1.5 h.** Two bands and two unknowns per pixel are exactly determined. The retrieval is the FLD, the averaging kernel is the identity, and the only term the optimal-estimation formalism adds per pixel is a statement of what is *not* in $\hat S$. The informative terms are the model-parameter error and a spatial prior across pixels.
#
# The cell loads the first flight of the manifest (at most 20 frames per camera), converts both cameras to radiance with the last calibration level of the manifest, and cuts a central patch of at most $32 \times 40$ pixels (so that the matrices of B3 stay small). The irradiances are read from an optional entry `irradiance: {E_in: ..., E_out: ...}` of the flight; the stand-in has one, and without it placeholders are used and flagged.
#
# **B1.** Build $K$ for the state $(r, F)$ from the irradiances, pool the frame-to-frame variance over the patch to get $S_\epsilon$ for the mean of the frames, and retrieve. Confirm that the result is the FLD.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
manifest = data.load_manifest()
own = dict(standin=data.using_standin(), has_flight=False)
if manifest.get("flights"):
    flight = manifest["flights"][0]
    frames = data.load_flight_frames(flight["name"], limit=20)         # at most 20 frames per camera
    own["has_flight"] = all(c in frames and len(frames[c]) > 0 for c in ("in", "out"))
if not own["has_flight"]:
    print("no flight with frames of both cameras ('in' and 'out') in the manifest: Part B is skipped")
if own["has_flight"]:
    levels = data.load_calibration() if manifest.get("calibration") else []
    cal = {lv.camera: lv for lv in levels if lv.level == levels[-1].level}
    own["calibrated"] = all(c in cal for c in ("in", "out"))
    if own["calibrated"]:
        dark = {c: cal[c].dark_level() for c in ("in", "out")}
        coef = {c: cal[c].radiance_ref / (cal[c].roi_means().mean() - dark[c]) for c in ("in", "out")}
    else:
        print("no calibration level for both cameras: the signals are used as if they were radiances. Only the structure of the results is meaningful.")
        dark, coef = {"in": 0.0, "out": 0.0}, {"in": 1.0, "out": 1.0}
    own["irradiance_from_manifest"] = "irradiance" in flight
    if not own["irradiance_from_manifest"]:
        print("no irradiance in the manifest: using E_in = 480, E_out = 1200 as placeholders. Replace them.")
    E_own = flight.get("irradiance", {"E_in": 480.0, "E_out": 1200.0})
    ny, nx = frames["in"].shape[-2:]
    py, px = min(ny, 32), min(nx, 40)
    patch = (slice((ny - py) // 2, (ny - py) // 2 + py), slice((nx - px) // 2, (nx - px) // 2 + px))
    L_frames = {c: coef[c] * (frames[c][(slice(None),) + patch] - dark[c]) for c in ("in", "out")}
    n_fr = min(L_frames["in"].shape[0], L_frames["out"].shape[0])
    y_px = np.stack([L_frames["in"].mean(axis=0), L_frames["out"].mean(axis=0)], axis=-1)          # (py, px, 2)
    if n_fr >= 2:
        var_px = np.array([L_frames[c].var(axis=0, ddof=1).mean() / len(L_frames[c]) for c in ("in", "out")])   # pooled over the patch
    else:
        print("a single frame: using the noise model of Week 1.5 in place of the frame-to-frame scatter")
        var_px = noise_sd(y_px.mean(axis=(0, 1))) ** 2
    # >>> SOLUTION
    K_own = np.array([[E_own["E_in"] / np.pi, 1.0], [E_own["E_out"] / np.pi, 1.0]])
    G_own = np.linalg.inv(K_own)
    x_px = y_px @ G_own.T                                   # (py, px, 2): r and F per pixel
    S_own = G_own @ np.diag(var_px) @ G_own.T
    # === STUB
    #| K_own = ...   # TODO: 2 x 2 Jacobian for the state (r, F); rows in-band, continuum
    #| G_own = ...   # TODO: the gain for a flat prior
    #| x_px = ...    # TODO: r and F for every pixel of the patch, shape (py, px, 2)
    #| S_own = ...   # TODO: posterior covariance of (r, F) for one pixel
    # <<< END
    F_px, r_px = x_px[..., 1], x_px[..., 0]
    sd_F_px = float(np.sqrt(S_own[1, 1]))
    own.update(flight=flight["name"], n_frames=int(n_fr), patch=[int(py), int(px)], d=float(E_own["E_in"] / E_own["E_out"]),
               fld_difference=float(np.max(np.abs(F_px - fld(y_px[..., 0], y_px[..., 1], E_own["E_in"], E_own["E_out"])))),
               dofs_per_pixel=dofs(G_own @ K_own), sd_F_pixel=sd_F_px, sd_r_pixel=float(np.sqrt(S_own[0, 0])),
               corr_rF=float(S_own[0, 1] / np.sqrt(S_own[0, 0] * S_own[1, 1])), F_mean=float(F_px.mean()), r_mean=float(r_px.mean()))
    print(f"flight {flight['name']}: {n_fr} frames, patch {py} x {px}, band depth {own['d']:.3f}")
    print(f"per pixel: d_s = {own['dofs_per_pixel']:.3f}; largest difference from the FLD {own['fld_difference']:.1e}")
    print(f"posterior of one pixel: sd(r) = {own['sd_r_pixel']:.5f}, sd(F) = {sd_F_px:.3f}, correlation {own['corr_rF']:+.3f}; patch means r = {own['r_mean']:.3f}, F = {own['F_mean']:.3f}")
    truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
    truth = np.load(truth_path)[patch] if truth_path.exists() else None
    if truth is not None:
        own["rmse_pixel"] = float(np.sqrt(np.mean((F_px - truth) ** 2)))
        own["bias_pixel"] = float(np.mean(F_px - truth))
        print(f"against the truth of the stand-in: rmse {own['rmse_pixel']:.3f}, mean error {own['bias_pixel']:+.3f}")

# %% [markdown]
# **B2. The model-parameter error.** The forward model of one pixel, with the path to the sensor (Week 1.8), is
#
# $$L_\text{in} = r\,d\,t_r\,\frac{E_\text{out}}{\pi} + F\,t_F, \qquad L_\text{out} = r\,\frac{E_\text{out}}{\pi} + F .$$
#
# Take $\mathbf b = (\ln d,\ \delta,\ h)$: the band depth as it was determined, a spectral shift of the filters *since* then, and the flight height, with $t_r = 1 - \kappa_r h$ and $t_F = 1 - \kappa_F h$. The derivatives $\partial\ln d/\partial\delta$, $\kappa_r$ and $\kappa_F$ are computed below from the **teaching model** for your band centres and widths; the standard uncertainties in `U_OWN` are **assumptions**. Replace both with your own.
#
# Write $K_b$ at the patch-mean state and compute $GK_b$ and the contribution of each parameter to $F$. Then: how many pixels may be averaged before the model-parameter error exceeds the noise?

# %%
U_OWN = dict(ln_d=0.001, shift_nm=0.002, height_m=5.0)     # ASSUMED: depth to 0.1 %, 2 pm, 5 m
H_FLIGHT = 30.0                                            # ASSUMED flight height in metres
if own["has_flight"]:
    cams = manifest["cameras"]
    c_in, c_out = cams["in"]["band_centre_nm"], cams["out"]["band_centre_nm"]
    w_in = cams["in"].get("band_fwhm_nm", 1.0)
    wl_b = spectra.grid()
    depth_of = lambda shift, E: spectra.band_depth(wl_b, E, c_in + shift, c_out + shift, w_in)
    E_b = spectra.irradiance(wl_b)
    dlnd_dshift = float((np.log(depth_of(1e-3, E_b)) - np.log(depth_of(-1e-3, E_b))) / 2e-3)
    R_in_b = spectra.gaussian_response(wl_b, c_in, w_in)
    T_b = spectra.transmittance_path(wl_b, H_FLIGHT)
    kappa_r = float((1 - spectra.band_mean(wl_b, E_b * T_b, R_in_b) / spectra.band_mean(wl_b, E_b, R_in_b)) / H_FLIGHT)
    kappa_F = float((1 - spectra.band_mean(wl_b, T_b, R_in_b)) / H_FLIGHT)
    refl_in = own["r_mean"] * E_own["E_in"] / np.pi                  # reflected in-band radiance of the mean pixel
    # >>> SOLUTION
    K_b_own = np.array([[refl_in, refl_in * dlnd_dshift, -kappa_r * refl_in - kappa_F * own["F_mean"]],
                        [0.0, 0.0, 0.0]])
    dF_db = (G_own @ K_b_own)[1]
    # === STUB
    #| K_b_own = ...   # TODO: 2 x 3, derivatives of (L_in, L_out) with respect to (ln d, shift, height)
    #| dF_db = ...     # TODO: the F-row of G K_b
    # <<< END
    contrib = np.abs(dF_db) * np.array(list(U_OWN.values()))
    sd_model = float(np.sqrt(np.sum(contrib**2)))
    own["model"] = dict(dlnd_dshift=dlnd_dshift, kappa_r=kappa_r, kappa_F=kappa_F, dF_per_unit=dict(zip(U_OWN, dF_db.tolist())),
                        contributions=dict(zip(U_OWN, contrib.tolist())), sd_model=sd_model,
                        n_pixels_equal=float((sd_F_px / sd_model) ** 2), sd_patch_noise=float(sd_F_px / np.sqrt(py * px)))
    print(f"teaching model for bands at {c_in} and {c_out} nm: d ln d / d shift = {dlnd_dshift:+.3f} per nm,"
          f" kappa_r = {kappa_r:.2e} per m, kappa_F = {kappa_F:.2e} per m")
    for (name, u), c, k in zip(U_OWN.items(), contrib, dF_db):
        print(f"  {name:9s} dF per unit {k:+9.3f}   x {u:g} = {c:.3f}")
    print(f"model-parameter error of F: {sd_model:.3f}; noise of one pixel ({n_fr} frames) {sd_F_px:.3f}; noise of the patch mean {own['model']['sd_patch_noise']:.4f}")
    print(f"the two are equal after averaging {own['model']['n_pixels_equal']:.1f} pixels")

# %% [markdown]
# **B3. A spatial prior across pixels.** The state is now the map $F$ on the patch; the measurement is the per-pixel $F$ of B1 with independent noise `sd_F_px`; the prior is the Gaussian process of A5 in two dimensions. Its mean is set to the patch mean and its level is left almost free (standard deviation ten times the pixel noise), so that taking the mean from the data costs nothing.
#
# 1. Choose $\ell$ and $\sigma_a$ by the evidence on the grid given.
# 2. Report $d_s$, pixels per degree of freedom, and the posterior standard deviation.
# 3. Push the model-parameter error of the band depth through the averaging kernel: the pattern $\delta F_i = (\partial F/\partial\ln d)_i \times u(\ln d)$, proportional to each pixel's reflected radiance.
# 4. With the stand-in: compare with the truth.

# %%
if own["has_flight"]:
    yy, xx = np.mgrid[0:py, 0:px]
    pos = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    dist2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
    y_map = F_px.ravel()
    x_a_map = np.full(y_map.size, y_map.mean())
    # the level is left almost free (ten times the pixel noise); sd_a is tried in multiples of the pixel noise,
    # so that the grid does not depend on the units of your radiances
    prior_cov = lambda ell, sd_a: (10 * sd_F_px) ** 2 + sd_a**2 * np.exp(-0.5 * dist2 / ell**2)
    best = None
    for ell in (2.0, 4.0, 6.0, 8.0, 12.0, 16.0):
        for sd_a in sd_F_px * np.array([0.5, 1.0, 1.5, 2.0, 3.0]):
            # >>> SOLUTION
            log_ev = spatial_log_evidence(y_map, sd_F_px**2, x_a_map, prior_cov(ell, sd_a))
            # === STUB
            #| log_ev = ...   # TODO: log evidence for this pair of hyperparameters
            # <<< END
            if best is None or log_ev > best[0]:
                best = (log_ev, ell, sd_a)
    _, ELL_OWN, SD_A_OWN = best
    own["evidence_at_grid_edge"] = bool(ELL_OWN in (2.0, 16.0))
    x_map_own, S_map_own, A_own = spatial_oe(y_map, sd_F_px**2, x_a_map, prior_cov(ELL_OWN, SD_A_OWN))
    centre = (py // 2) * px + px // 2
    # >>> SOLUTION
    pattern = (G_own[1, 0] * r_px.ravel() * E_own["E_in"] / np.pi) * U_OWN["ln_d"]      # error of F per pixel for ln d off by u
    pattern_out = A_own @ pattern
    # === STUB
    #| pattern = ...       # TODO: error of each pixel's F if ln d is off by U_OWN["ln_d"] for all pixels
    #| pattern_out = ...   # TODO: the same pattern after the retrieval with the spatial prior
    # <<< END
    sd_map = np.sqrt(np.diag(S_map_own))
    own["spatial"] = dict(ell=float(ELL_OWN), sd_a=float(SD_A_OWN), dofs=dofs(A_own), n_pixels=int(y_map.size),
                          pixels_per_dof=float(y_map.size / dofs(A_own)), sd_map_median=float(np.median(sd_map)),
                          noise_reduction=float(sd_F_px / np.median(sd_map)), row_sum_centre=float(A_own[centre].sum()),
                          pattern_in=float(np.sqrt(np.mean(pattern**2))), pattern_out=float(np.sqrt(np.mean(pattern_out**2))))
    sp = own["spatial"]
    print(f"evidence prefers ell = {ELL_OWN:.0f} pixels, sd_a = {SD_A_OWN:.3f} ({SD_A_OWN / sd_F_px:.1f} times the pixel noise)"
          + (" -- at the edge of the grid: extend it" if own["evidence_at_grid_edge"] else ""))
    print(f"d_s = {sp['dofs']:.1f} for {sp['n_pixels']} pixels: {sp['pixels_per_dof']:.0f} pixels per degree of freedom")
    print(f"posterior sd per pixel {sp['sd_map_median']:.3f} (median), against {sd_F_px:.3f} without the prior: a factor {sp['noise_reduction']:.1f}")
    print(f"model-parameter pattern of the band depth: rms {sp['pattern_in']:.3f} before, {sp['pattern_out']:.3f} after the spatial prior")
    if truth is not None:
        err = x_map_own - truth.ravel()
        peak = int(np.argmax(truth.ravel()))
        sp.update(rmse=float(np.sqrt(np.mean(err**2))), z_sd=float(np.std(err / sd_map)), peak_error=float(err[peak]),
                  peak_smoothing=float(((A_own - np.eye(y_map.size)) @ (truth.ravel() - x_a_map))[peak]), peak_sd=float(sd_map[peak]))
        print(f"against the truth: rmse {sp['rmse']:.3f} (per-pixel FLD: {own['rmse_pixel']:.3f}); errors in units of the posterior sd have sd {sp['z_sd']:.2f}")
        print(f"at the hot spot: error {sp['peak_error']:+.3f}, of which smoothing {sp['peak_smoothing']:+.3f}; posterior sd there {sp['peak_sd']:.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for a, img, title in zip(ax, (F_px, x_map_own.reshape(py, px), A_own[centre].reshape(py, px)),
                             ("per-pixel FLD", "with the spatial prior", "averaging kernel of the centre pixel")):
        im = a.imshow(img); a.set_title(title); plt.colorbar(im, ax=a, fraction=0.04)
    plt.tight_layout(); plt.show()
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Write down your $\mathbf b$: every quantity your retrieval uses and does not retrieve. For each, where does its value come from, how old is it at the time of the measurement, and is its error common to the frame, smooth across it, or independent per pixel?
# - Replace `U_OWN`, `H_FLIGHT` and the teaching-model derivatives by your own figures. After how many pixels does the model-parameter error exceed the noise? What does that say about plot means?
# - What correlation length does the evidence prefer on your data, and is it the scale of the canopy or of something else (rows, shadows, registration between the two cameras)?
# - Would you publish the map with the spatial prior, or the per-pixel map with its noise? What would a user need alongside either?

# %% [markdown] solution
# **Pointers.** With the stand-in: per pixel the retrieval is the FLD to rounding error, $d_s = 2$, and $\hat S$ is the propagated noise, 0.26 in $F$ for six frames, with $r$ and $F$ correlated at $-0.90$. With the assumed uncertainties the model-parameter error is 0.135 in $F$ (depth 0.10, shift 0.08, height 0.05): equal to the noise after averaging only four pixels, and 18 times the noise of the patch mean. For any product averaged over more than a handful of pixels, $S_b$ is the budget and $S_\epsilon$ is a detail; the stand-in contains none of these effects, so nothing here has been verified against data, and on your instrument the three numbers in `U_OWN` are the ones to establish. The spatial prior (the evidence chooses $\ell = 12$ pixels and $\sigma_a$ equal to the pixel noise, 0.26) reduces the posterior standard deviation per pixel by a factor of 10 and leaves 17 degrees of freedom for 1280 pixels, one per 77 pixels; the errors against the truth are consistent with the posterior standard deviation (ratio 0.96); the smoothing error at the hot spot is $-0.023$, one posterior standard deviation; and the band-depth pattern passes through the averaging kernel unchanged (0.103 before and after), since it is as smooth as the reflectance. The factor of 10 is as large as it is because the stand-in's fluorescence field is one smooth bump, of the kind the prior describes, and its noise is exactly independent. Neither holds for a canopy seen by two registered cameras, so read the factor as an upper limit. On real data, three cautions. The evidence will attribute any smooth structure to the fluorescence field, including a smooth error of the band-depth map (filter shift with field angle, Week 1.7): fit or map the depth first. Misregistration between the two cameras produces fine-scale structure correlated with reflectance edges, which violates the independent-noise assumption. And a user of the smoothed map needs its averaging kernel, or at least its width; a user of the per-pixel map needs the statement that averaging pixels does not reduce the model-parameter part.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
