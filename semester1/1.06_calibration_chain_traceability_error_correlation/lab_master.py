# %% [markdown]
# # Lab 1.6 — An effects table, and what the two cameras share
#
# **Practice, 5.5 h.** Part A: from an effects table to the covariance of the two radiances, to the uncertainty of $F$, first by hand and then with `obsarray` and `punpy`; then calibration as an errors-in-variables problem. Part B: the effects table of your own calibration.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.6` marks it.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene, fld

warnings.filterwarnings("ignore")          # obsarray and xarray are noisy about future changes
rng = np.random.default_rng(16)
np.set_printoptions(precision=5, suppress=True)
results = {}

scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
D = E_OUT - E_IN
A = E_OUT / D * L_IN           # c_Lin * L_in   = +104.36
B = E_IN / D * L_OUT           # -c_Lout * L_out = +102.86
print(f"A = {A:.2f}, B = {B:.2f}, A - B = {A - B:.3f} = F,  (A + B)/2 = {(A + B) / 2:.2f}")

# %% [markdown]
# ## A1. From an effects table to a covariance
#
# An effects table lists each error source with its size in each band and how it is correlated between the bands. Here all sizes are **relative** standard uncertainties of the radiance, in percent, and the irradiances are taken as exact.
#
# | Effect | in-band | out-of-band | between bands | between pixels |
# |---|---|---|---|---|
# | noise | 0.50 | 0.50 | independent | independent |
# | band-specific calibration | 0.15 | 0.15 | independent | common |
# | common calibration (spectrometer scale) | 2.00 | 2.00 | common | common |
#
# Write a function that turns such a table into the $2 \times 2$ relative covariance matrix of $(L_\text{in}, L_\text{out})$ for one pixel: for each effect add $u_\text{in}^2$ and $u_\text{out}^2$ to the diagonal and $\rho\,u_\text{in} u_\text{out}$ to the off-diagonal, with $\rho = 1$ for a common effect and $0$ for an independent one.

# %%
EFFECTS = [
    dict(name="noise", u_in=0.50, u_out=0.50, band_corr=0.0, pixel="random"),
    dict(name="band-specific calibration", u_in=0.15, u_out=0.15, band_corr=0.0, pixel="systematic"),
    dict(name="common calibration", u_in=2.00, u_out=2.00, band_corr=1.0, pixel="systematic"),
]

def band_covariance(effects):
    """Relative covariance matrix (as fractions, not percent) of (L_in, L_out) from an effects table."""
    # >>> SOLUTION
    C = np.zeros((2, 2))
    for e in effects:
        ui, uo = e["u_in"] / 100, e["u_out"] / 100
        C += np.array([[ui**2, e["band_corr"] * ui * uo], [e["band_corr"] * ui * uo, uo**2]])
    return C
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def corr_of(C):
    return float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))

C_all = band_covariance(EFFECTS)
C_cal = band_covariance(EFFECTS[1:])           # calibration only, no noise
results["r_all"], results["r_cal"] = corr_of(C_all), corr_of(C_cal)
print(f"relative uncertainty of each radiance: {100 * np.sqrt(C_all[0, 0]):.3f} %")
print(f"correlation between the two radiances: all effects {results['r_all']:.4f};  calibration only {results['r_cal']:.5f}")

# %% [markdown]
# ## A2. Common mode and differential mode
#
# Write the relative errors of the two radiances as $\varepsilon_\text{in} = \varepsilon_c + \tfrac12 \varepsilon_d$ and $\varepsilon_\text{out} = \varepsilon_c - \tfrac12 \varepsilon_d$. Then (notes, section 6)
#
# $$\delta F = A\,\varepsilon_\text{in} - B\,\varepsilon_\text{out} = F\,\varepsilon_c + \tfrac{A + B}{2}\,\varepsilon_d .$$
#
# Implement two routes to $u(F)$ from a relative covariance matrix `C` and check that they agree:
# 1. directly, $u^2(F) = \mathbf a^\top C\, \mathbf a$ with $\mathbf a = (A, -B)$;
# 2. through the common and differential parts: $u_c^2 = \mathbb V[(\varepsilon_\text{in} + \varepsilon_\text{out})/2]$, $u_d^2 = \mathbb V[\varepsilon_\text{in} - \varepsilon_\text{out}]$, and their covariance.

# %%
def u_F_direct(C):
    # >>> SOLUTION
    a = np.array([A, -B])
    return float(np.sqrt(a @ C @ a))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def common_differential(C):
    """Return (u_c, u_d, cov_cd) for relative covariance C of (eps_in, eps_out)."""
    # >>> SOLUTION
    T = np.array([[0.5, 0.5], [1.0, -1.0]])          # rows: eps_c, eps_d
    M = T @ C @ T.T
    return float(np.sqrt(M[0, 0])), float(np.sqrt(M[1, 1])), float(M[0, 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def u_F_modes(C):
    # >>> SOLUTION
    u_c, u_d, cov = common_differential(C)
    g = (A + B) / 2
    return float(np.sqrt((scene.F * u_c) ** 2 + (g * u_d) ** 2 + 2 * scene.F * g * cov))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

u_c, u_d, _ = common_differential(C_cal)
results["modes_cal"] = dict(u_c=u_c, u_d=u_d, u_F_direct=u_F_direct(C_cal), u_F_modes=u_F_modes(C_cal))
print(f"calibration only: common mode {100 * u_c:.3f} %, differential mode {100 * u_d:.4f} %")
print(f"u(F) direct {u_F_direct(C_cal):.4f};  via modes {u_F_modes(C_cal):.4f}  ({100 * u_F_direct(C_cal) / scene.F:.1f} % of F)")
print(f"  common-mode contribution       F * u_c         = {scene.F * u_c:.4f}")
print(f"  differential-mode contribution (A+B)/2 * u_d   = {(A + B) / 2 * u_d:.4f}")

# %% [markdown]
# **The correlation coefficient is a poor summary near 1.** Vary the band-specific calibration term and tabulate the correlation between the two radiances (calibration only) next to $u(F)/F$.

# %%
results["r_versus_uF"] = {}
print(f"{'band-specific %':>16s} {'r':>9s} {'u(F)/F %':>10s}")
for ub in (0.0, 0.05, 0.15, 0.5):
    C = band_covariance([dict(u_in=ub, u_out=ub, band_corr=0.0), EFFECTS[2]])
    results["r_versus_uF"][str(ub)] = dict(r=corr_of(C), rel_uF=u_F_direct(C) / scene.F)
    print(f"{ub:16.2f} {corr_of(C):9.5f} {100 * u_F_direct(C) / scene.F:10.1f}")
u_d_max = 0.10 * scene.F / ((A + B) / 2)
results["u_d_requirement"] = float(u_d_max)
print(f"\nfor calibration to contribute at most 10 % of F, the differential mode must be below {100 * u_d_max:.3f} %")

# %% [markdown]
# **Stop and explain.** A correlation of 0.994 sounds like "essentially 1". What does the table say, and which single number would you report instead of $r$?

# %% [markdown] solution
# **Answer.** Between $r = 1$ and $r = 0.994$ the uncertainty of $F$ grows from 2 % to 15 % of $F$. The correlation coefficient compresses everything that matters into its distance from 1, because $u_d^2 = 2u^2(1 - r)$ and $u_d$ is multiplied by about 100. Report the differential-mode uncertainty $u_d$ directly (here 0.21 %), next to the common-mode one; the requirement on a two-camera calibration is a requirement on $u_d$.

# %% [markdown]
# ## A3. The same with a digital effects table
#
# `obsarray` stores each uncertainty component with the form of its error correlation along each dimension; `punpy` propagates it and keeps the components apart. Here the dimensions are `band` (2) and `pixel`.
#
# The dataset is built for you. Your tasks:
# 1. run the propagation and read off the random, structured and systematic components of $F$ for one pixel;
# 2. explain which effect went into which component;
# 3. compute the uncertainty of the **mean** of $F$ over $N$ pixels from the three components.

# %%
import obsarray
import punpy
from punpy import MeasurementFunction

obsarray.set_options(unc_conventions="v0.1")
N_PIX = 50

def err_corr(band, pixel):
    return [{"dim": "band", "form": band, "params": [], "units": []},
            {"dim": "pixel", "form": pixel, "params": [], "units": []}]

template = {
    "radiance": {"dtype": np.float64, "dim": ["band", "pixel"],
                 "attributes": {"units": "mW m-2 nm-1 sr-1", "unc_comps": ["u_noise", "u_band", "u_common"]}},
    "u_noise": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("random", "random")}},
    "u_band": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("random", "systematic")}},
    "u_common": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("systematic", "systematic")}},
}
ds = obsarray.create_ds(template, {"band": 2, "pixel": N_PIX})
ds["radiance"].values = np.array([[L_IN] * N_PIX, [L_OUT] * N_PIX])
ds["u_noise"].values[:] = 0.50
ds["u_band"].values[:] = 0.15
ds["u_common"].values[:] = 2.00
print("relative total uncertainty per element (%):", float(100 * ds.unc["radiance"].total_unc()[0, 0] / L_IN))

class FLDFunction(MeasurementFunction):
    def meas_function(self, radiance):
        return fld(radiance[0], radiance[1], E_IN, E_OUT)

# %%
# >>> SOLUTION
fld_fn = FLDFunction(punpy.MCPropagation(20_000), xvariables=["radiance"], yvariable="fluorescence",
                     yunit="mW m-2 nm-1 sr-1", ydims=["pixel"])
ds_F = fld_fn.propagate_ds(ds)
u_ran = float(ds_F["u_ran_fluorescence"].mean())
u_str = float(ds_F["u_str_fluorescence"].mean())
u_sys = float(ds_F["u_sys_fluorescence"].mean())
# === STUB
#| fld_fn = ...   # TODO: FLDFunction(punpy.MCPropagation(20_000), xvariables=[...], yvariable="fluorescence",
#|                #                   yunit="mW m-2 nm-1 sr-1", ydims=["pixel"])
#| ds_F = ...     # TODO: fld_fn.propagate_ds(ds)
#| u_ran = u_str = u_sys = ...   # TODO: mean over pixels of the three components in ds_F
# <<< END
results["components"] = dict(random=u_ran, structured=u_str, systematic=u_sys)
print(f"per pixel: random {u_ran:.4f}, structured {u_str:.4f}, systematic {u_sys:.4f},"
      f" total {np.sqrt(u_ran**2 + u_str**2 + u_sys**2):.4f}")
print(f"by hand:   noise {np.hypot(A, B) * 0.005:.4f}, band-specific {np.hypot(A, B) * 0.0015:.4f}, common {scene.F * 0.02:.4f}")

# %%
def u_mean_F(n, u_ran, u_str, u_sys):
    """Standard uncertainty of the mean of F over n pixels."""
    # >>> SOLUTION
    return float(np.sqrt(u_ran**2 / n + u_str**2 + u_sys**2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# check against the full covariance matrix that obsarray builds from the table
C_full = np.asarray(ds.unc["radiance"].total_err_cov_matrix())       # order: band 0 pixels, band 1 pixels
J = np.hstack([np.full((1, N_PIX), E_OUT / D / N_PIX), np.full((1, N_PIX), -E_IN / D / N_PIX)])
u_mean_cov = float(np.sqrt(J @ C_full @ J.T)[0, 0])
results["u_mean"] = dict(from_components=u_mean_F(N_PIX, u_ran, u_str, u_sys), from_covariance=u_mean_cov,
                         floor=u_mean_F(1e12, u_ran, u_str, u_sys))
print(f"u(mean F over {N_PIX} pixels): from components {results['u_mean']['from_components']:.4f};"
      f" from the full covariance matrix {u_mean_cov:.4f}")

ns = np.unique(np.round(np.logspace(0, 4, 40)).astype(int))
plt.figure(figsize=(5.5, 3.5))
plt.loglog(ns, [u_mean_F(n, u_ran, u_str, u_sys) for n in ns], label="all three components")
plt.loglog(ns, u_ran / np.sqrt(ns), "--", label="noise only")
plt.axhline(0.10 * scene.F, color="k", lw=0.8); plt.text(1.2, 0.16, "10 % of F")
plt.xlabel("pixels averaged"); plt.ylabel("u(mean F)"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** Averaging pixels stops helping at about how many pixels, and what sets the floor? If you could improve one row of the effects table by a factor of two, which one?

# %% [markdown] solution
# **Answer.** The noise term falls below the structured term once $0.73/\sqrt N < 0.22$, that is beyond about 11 pixels; after some tens of pixels nothing more is gained. The floor of 0.22 (15 % of $F$) is the band-specific calibration term, with the common 2 % scale error contributing only 0.03. Halving the band-specific term halves the floor; halving the 2 % spectrometer scale uncertainty, the largest number in the table, changes almost nothing. The size of an effect and its importance for $F$ are different things: what matters is size times sensitivity, and the sensitivity of the differential mode is about 70 times that of the common mode.

# %% [markdown]
# ## A4. Calibration is an errors-in-variables problem
#
# The camera signal $S$ is regressed on the spectrometer's radiance $L$ over several target levels to obtain $c = L/S$. Both sides are uncertain. Errors of the spectrometer that differ from level to level act as noise in the regressor.
#
# The generator below makes one calibration. The spectrometer reading has an independent 3 % error per level and, optionally, one common scale error. The camera signal has 0.1 % noise.
#
# Implement four estimators of the **slope** $\beta = 1/c$ of $S$ against $L$:
# 1. `slope_ols`: ordinary least squares **with** an intercept;
# 2. `slope_origin`: least squares through the origin;
# 3. `slope_ratio`: ratio of means, $\bar S/\bar L$;
# 4. `slope_deming`: Deming regression with intercept, with the known ratio $\lambda$ of the error variance of $S$ to that of $L$ (notes, section 7).
#
# Then measure the bias of the mean slope and its spread over 20 000 simulated calibrations, for a design with 4 levels and one with 40 levels over the same range.

# %%
C_TRUE = 1 / 300.0
DESIGNS = {"4": np.array([60.0, 90.0, 120.0, 150.0]), "40": np.linspace(60.0, 150.0, 40)}

def calibration_run(rng, levels, u_indep=0.03, u_common=0.0, u_signal=0.001):
    scale = 1 + u_common * rng.standard_normal()
    L_meas = levels * scale * (1 + u_indep * rng.standard_normal(levels.size))
    S = levels / C_TRUE * (1 + u_signal * rng.standard_normal(levels.size))
    return L_meas, S

def slope_ols(L, S):
    # >>> SOLUTION
    return np.mean((L - L.mean()) * (S - S.mean())) / np.var(L)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def slope_origin(L, S):
    # >>> SOLUTION
    return np.sum(L * S) / np.sum(L * L)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def slope_ratio(L, S):
    # >>> SOLUTION
    return S.mean() / L.mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def slope_deming(L, S, lam):
    """Deming regression of S on L; lam = var(error of S) / var(error of L)."""
    # >>> SOLUTION
    sxx, syy = np.var(L), np.var(S)
    sxy = np.mean((L - L.mean()) * (S - S.mean()))
    return (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

LAM = (0.001 / 0.03) ** 2 / C_TRUE**2        # both errors are relative, so the ratio is the same at every level
ESTIMATORS = {"ols": slope_ols, "origin": slope_origin, "ratio": slope_ratio,
              "deming": lambda L, S: slope_deming(L, S, LAM)}
results["eiv"] = {}
for design, levels in DESIGNS.items():
    runs = [calibration_run(rng, levels) for _ in range(20_000)]
    results["eiv"][design] = {}
    print(f"\n{design} levels       bias of mean slope %   spread %")
    for name, fn in ESTIMATORS.items():
        rel = np.array([fn(L, S) for L, S in runs]) * C_TRUE - 1
        results["eiv"][design][name] = dict(bias=float(rel.mean()), spread=float(rel.std()))
        print(f"  {name:8s} {100 * rel.mean():18.2f} {100 * rel.std():10.2f}")
lv = DESIGNS["40"]
print(f"\nclassical attenuation factor for the 40-level design: {np.var(lv) / (np.var(lv) + 0.03**2 * np.mean(lv**2)):.4f}")

# %% [markdown]
# **Now switch a common scale error on** (2 %) and look at the ratio of means in the four-level design: bias and spread.

# %%
rel = np.array([slope_ratio(*calibration_run(rng, DESIGNS["4"], u_common=0.02)) for _ in range(20_000)]) * C_TRUE - 1
results["eiv"]["ratio_with_common"] = dict(bias=float(rel.mean()), spread=float(rel.std()))
print(f"ratio of means with a 2 % common scale error: bias {100 * rel.mean():+.2f} %, spread {100 * rel.std():.2f} %")

# %% [markdown]
# **Stop and explain.**
# - With 40 levels, ordinary least squares with an intercept is biased by more than one percent and the fit through the origin hardly at all. Why? What is the price of forcing the line through the origin?
# - With 4 levels the bias of the intercept fit is hard to see. What do you see instead, and what does it say about calibrating with few levels?
# - Which of the four estimators removes the common scale error?

# %% [markdown] solution
# **Answers.** With an intercept, the slope is determined by the *spread* of the levels around their mean, and noise in $L$ inflates that spread: the slope is attenuated by roughly the ratio of true to observed variance of $L$ (0.985 here). More levels do not help: the bias stays while the scatter shrinks, so it becomes more significant, not less. Deming regression removes it by using the known error ratio. Through the origin, the slope is determined by the levels' distance from zero, which is large compared with the noise, so the attenuation is more than ten times smaller. The price is that a fit through the origin assumes the offset is exactly right: an error in the dark level, or stray light, becomes a bias that the intercept would have revealed. Fit both; a significant intercept is a finding.
#
# With four levels the intercept fit scatters by 5 %, three times more than the ratio of means, because a line with two free parameters through four noisy points is poorly determined. The practical message for a calibration with few levels: the choice of estimator matters more for variance than for bias, and an intercept should be estimated only if the levels span a wide range.
#
# None of the estimators removes the common scale error. It shifts every level by the same factor, is invisible in the fit, and passes unchanged into $c$ for both cameras, where it is harmless to $F$ to the extent that it is truly common.

# %% [markdown]
# ## Part B — The effects table of your own calibration
#
# **Own data, about 1.5 h.** Your calibration compares camera DN with a spectrometer reading at one or more levels or sessions. From it:
#
# 1. **Per level**, the coefficient of each camera and the ratio $c_\text{in}/c_\text{out}$. The scatter of the ratio across levels is an empirical view of the differential mode: everything common to the two bands has cancelled in it.
# 2. **Intercepts.** Fit the signal against the reference radiance with an intercept, per camera. An intercept that differs from zero by more than its uncertainty points to an offset error, stray light or non-linearity.
# 3. **The consequence for $F$**, using the common part from the manifest and the differential part from step 1.
#
# With two or three levels these are indications, not estimates; the point is to know what to measure next.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
levels = data.load_calibration()
cams = sorted({lv.camera for lv in levels})
names = sorted({lv.level for lv in levels})
table = {cam: {lv.level: lv for lv in levels if lv.camera == cam} for cam in cams}

def level_coefficients(table, cam, names):
    """Return arrays (L_ref, net signal, coefficient) over the levels, for one camera."""
    # >>> SOLUTION
    L = np.array([table[cam][n].radiance_ref for n in names])
    S = np.array([table[cam][n].roi_means().mean() - table[cam][n].dark_level() for n in names])
    return L, S, L / S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

own = dict(standin=data.using_standin(), n_levels=len(names))
coef = {}
for cam in cams:
    L, S, c = level_coefficients(table, cam, names)
    coef[cam] = c
    line = np.polyfit(L, S, 1, cov=True) if len(names) > 2 else (np.polyfit(L, S, 1), None)
    intercept = float(line[0][1])
    u_int = float(np.sqrt(line[1][1, 1])) if line[1] is not None else float("nan")
    own[f"intercept_{cam}"] = [intercept, u_int]
    print(f"camera {cam}: c per level {c};  scatter {100 * c.std(ddof=1) / c.mean():.3f} %;"
          f"  intercept {intercept:+.1f} +- {u_int:.1f} DN")

if len(cams) == 2 and len(names) >= 2:
    # >>> SOLUTION
    ratio = coef["in"] / coef["out"]
    u_d_emp = float(ratio.std(ddof=1) / ratio.mean())
    # === STUB
    #| ratio = ...     # TODO: c_in / c_out per level
    #| u_d_emp = ...   # TODO: relative scatter of the ratio across levels
    # <<< END
    u_common = float(np.nanmean([lv.u_rel_radiance_ref for lv in levels]))
    u_F_cal = float(np.hypot(scene.F * u_common, (A + B) / 2 * u_d_emp))
    own.update(u_d_emp=u_d_emp, u_common=u_common, u_F_cal=u_F_cal)
    print(f"ratio c_in / c_out per level: {ratio}")
    print(f"differential mode from its scatter: {100 * u_d_emp:.4f} %;  common mode from the manifest: {100 * u_common:.2f} %")
    print(f"calibration contribution to u(F): {u_F_cal:.4f}  ({100 * u_F_cal / scene.F:.1f} % of F),"
          f" of which differential {(A + B) / 2 * u_d_emp:.4f}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`). Fill in the table for your calibration. For each row decide whether it is independent, structured or common along each of three dimensions: between the two bands, between pixels, between flights.
#
# | Effect | Size (your estimate) | Between bands | Between pixels | Between flights |
# |---|---|---|---|---|
# | Spectrometer absolute radiance scale | | | | |
# | Spectrometer error that varies with wavelength | | | | |
# | Spectrometer wavelength calibration | | | | |
# | Knowledge of the filter response (centre, width) | | | | |
# | Footprint and timing mismatch between spectrometer and camera | | | | |
# | Camera noise in the calibration frames | | | | |
# | Camera offset and dark level | | | | |
# | Camera non-linearity between calibration and flight signal levels | | | | |
# | Flat field or vignetting correction | | | | |
#
# Then mark the rows that feed the differential mode.

# %% [markdown] solution
# **Pointers.** Common between bands: absolute scale, footprint and timing mismatch (if both cameras see the same area at the same time). Differential: wavelength-dependent spectrometer error, wavelength calibration (its effect depends on the slope of the spectrum in each band, so it differs between a band on the continuum and one in an absorption feature), filter knowledge, each camera's offset and non-linearity, each camera's flat field. Structured between pixels: flat field, and filter knowledge through the angle of incidence. Common between flights unless the calibration is repeated. On the stand-in the ratio scatters by a few thousandths of a percent because its spectrometer error was generated as one common factor: that is the best case, not a typical one.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
