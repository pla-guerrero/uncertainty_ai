# %% [markdown]
# # Lab 1.8 — Atmosphere, illumination, geometry
#
# **Practice, 5.5 h.** Part A: oxygen between target and sensor; why a band does not follow Beer–Lambert's law; height, pressure and sun angle as errors of the band depth; sunlit and shaded pixels. Part B: your own reference panel against time and height.
#
# The oxygen band is the synthetic teaching model of `uqcourse.spectra` (see Lab 1.7). Sensitivities are of the right kind and order; the values for your instrument need your filters and a line-by-line calculation.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.8` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

rng = np.random.default_rng(18)
np.set_printoptions(precision=5, suppress=True)
results = {}

scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
D0, F0 = scene.depth, scene.F
G = scene.r * E_IN / np.pi / (1 - D0)

wl = spectra.grid()
E = spectra.irradiance(wl)                               # at the ground, solar zenith angle 30 degrees
R_in = spectra.gaussian_response(wl, spectra.IN_CENTRE)
R_out = spectra.gaussian_response(wl, spectra.OUT_CENTRE)
bm = spectra.band_mean

# %% [markdown]
# ## A1. Oxygen between the target and the sensor
#
# On the way up, the light crosses $h$ metres of air. Per wavelength, Beer–Lambert holds: $T_\uparrow(\lambda) = e^{-k(\lambda)h}$ (`spectra.transmittance_path`). For a band, two different transmittances result (notes, section 2):
#
# - for **reflected sunlight**, $t_r(h) = \overline{E\,T_\uparrow}/\overline{E}$: the light has already lost its line cores on the way down;
# - for **fluorescence**, $t_F(h) = \overline{T_\uparrow}$: emitted without lines, it meets the full absorption.
#
# The bars are in-band means. Implement both, then the three retrievals for a sensor at height $h$:
# 1. `ignore`: ground depth $d$, no correction;
# 2. `depth_at_height`: the depth $d\,t_r(h)$, as obtained from a reference on the ground seen from the same height;
# 3. `full`: $F = (L_\text{in} - d\,t_r L_\text{out})/(t_F - d\,t_r)$.

# %%
def path_terms(h, pressure=spectra.P0):
    """Return (t_r, t_F) for the in-band filter and a path of h metres."""
    # >>> SOLUTION
    T_up = spectra.transmittance_path(wl, h, pressure)
    return bm(wl, E * T_up, R_in) / bm(wl, E, R_in), bm(wl, T_up, R_in)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def at_sensor(h, pressure=spectra.P0):
    """In-band radiance at the sensor for the default scene (the continuum band is unaffected)."""
    t_r, t_F = path_terms(h, pressure)
    return scene.r * E_IN * t_r / np.pi + F0 * t_F

def retrieve(L_in_s, method, t_r=1.0, t_F=1.0):
    # >>> SOLUTION
    if method == "ignore":
        return (L_in_s - D0 * L_OUT) / (1 - D0)
    if method == "depth_at_height":
        return (L_in_s - D0 * t_r * L_OUT) / (1 - D0 * t_r)
    return (L_in_s - D0 * t_r * L_OUT) / (t_F - D0 * t_r)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a1"] = {}
print(f"{'h (m)':>6s} {'1 - t_r':>9s} {'1 - t_F':>9s} {'ignore':>9s} {'depth at h':>11s} {'full':>8s}")
for h in (10, 30, 100):
    t_r, t_F = path_terms(h)
    L = at_sensor(h)
    out = {m: float(retrieve(L, m, t_r, t_F)) for m in ("ignore", "depth_at_height", "full")}
    results["a1"][str(h)] = dict(t_r=float(t_r), t_F=float(t_F), **out)
    print(f"{h:6d} {1 - t_r:9.5f} {1 - t_F:9.5f} {out['ignore']:9.3f} {out['depth_at_height']:11.3f} {out['full']:8.3f}")
print(f"first-order prediction for 'ignore' at 100 m: F - G (1 - t_r) - F (1 - t_F) / (1 - d) ="
      f" {F0 - G * (1 - results['a1']['100']['t_r']) - F0 * (1 - results['a1']['100']['t_F']) / (1 - D0):.3f}")

# %% [markdown]
# **Stop and explain.** At 100 m the in-band radiance has lost less than 1 %. Why is the error of $F$ 60 %? And why does a reference on the ground, seen from flight height, remove most but not all of it?

# %% [markdown] solution
# **Answer.** The loss of reflected light is a relative error of the in-band radiance only: a differential error, with gain $G \approx 100$. So 0.8 % becomes 0.81 in $F$; the absorption of the fluorescence itself adds 0.09. A ground reference seen from the same height has gone through the same path, so its ratio is the depth at the sensor, $d\,t_r$, and the reflected light cancels again (Week 1.7, Result 3). What it cannot know is $t_F$: the reference does not fluoresce, and fluorescence is absorbed five times more strongly than reflected light, because it still has its line cores. That leaves $-6\,\%$ at 100 m, a scale error that a model of $t_F$ removes.

# %% [markdown]
# ## A2. A band does not follow Beer–Lambert's law
#
# If the band obeyed $t_F = e^{-\kappa h}$, then $\ln(1/t_F)$ would be proportional to $h$. Compute the absorption $1 - t_F$ for paths from 5 m to 2 km and its local slope on log–log axes. Then extrapolate the absorption measured at 10 m to 500 m with a single exponential, and compare with the truth.

# %%
heights = np.array([5.0, 10, 20, 50, 100, 200, 500, 1000, 2000])
# >>> SOLUTION
absorb_F = np.array([1 - path_terms(h)[1] for h in heights])
absorb_r = np.array([1 - path_terms(h)[0] for h in heights])
loglog_slope = np.diff(np.log(absorb_F)) / np.diff(np.log(heights))
kappa_10 = -np.log(1 - absorb_F[1]) / 10.0
extrap_500 = 1 - np.exp(-kappa_10 * 500.0)
# === STUB
#| absorb_F = ...      # TODO: 1 - t_F at each height
#| absorb_r = ...      # TODO: 1 - t_r at each height
#| loglog_slope = ...  # TODO: d ln(absorb_F) / d ln(h) between neighbouring heights
#| kappa_10 = ...      # TODO: the exponential coefficient that reproduces the absorption at 10 m
#| extrap_500 = ...    # TODO: the absorption at 500 m it predicts
# <<< END
results["a2"] = dict(kappa_F=float(absorb_F[1] / 10), kappa_r=float(absorb_r[1] / 10), slope_first=float(loglog_slope[0]),
                     slope_last=float(loglog_slope[-1]), extrap_500=float(extrap_500), true_500=float(absorb_F[6]))
print("log-log slope of the fluorescence absorption:", loglog_slope.round(2))
print(f"per metre near the ground: fluorescence {1e4 * absorb_F[1] / 10:.2f}e-4, reflected light {1e4 * absorb_r[1] / 10:.2f}e-4")
print(f"absorption at 500 m: exponential extrapolated from 10 m {extrap_500:.3f}; truth {absorb_F[6]:.3f}")
plt.figure(figsize=(5, 3.3))
plt.loglog(heights, absorb_F, "o-", label="fluorescence"); plt.loglog(heights, absorb_r, "s-", label="reflected sunlight")
plt.loglog(heights, absorb_F[0] * (heights / 5) ** 0.5, "k:", label="slope 1/2")
plt.xlabel("path (m)"); plt.ylabel("in-band absorption"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** Why does the slope fall from 1 towards 1/2, and why does it stay near 1 much longer for reflected sunlight?

# %% [markdown] solution
# **Answer.** The band mean is an average of exponentials with very different coefficients. Near a line centre the coefficient is large and the transmittance reaches zero after a short path: that wavelength cannot absorb any more. Further absorption comes only from the line wings, and for a Lorentzian line the absorbed width grows as the square root of the path. Reflected sunlight arrives without its line cores: they were removed by the whole atmosphere on the way down. For it, only the wings matter from the start, where the absorption is weak and still linear. This is why one coefficient per band, fitted at one path length, is wrong at another, and why the correction for reflected light and for fluorescence must be computed separately.

# %% [markdown]
# ## A3. Height as an input with an uncertainty
#
# The full correction needs $t_r$ and $t_F$ for the height above the target. That height is uncertain: terrain, canopy height, altitude hold.
#
# 1. Compute the sensitivity of the corrected $F$ to an error of the assumed height, at a true height of 60 m, by finite differences, and compare with the first-order expression $G\kappa_r + F\kappa_F/(1 - d)$ per metre.
# 2. Propagate $u(h) = 5$ m by Monte Carlo and compare with the linear estimate.
# 3. How accurately must the height be known for 10 % of $F$?

# %%
H_GRID = np.linspace(0, 200, 81)
TR_GRID, TF_GRID = np.array([path_terms(h) for h in H_GRID]).T

def corrected_F(h_true, h_assumed):
    """Full correction with the path terms for an assumed height; works on arrays of h_assumed."""
    # >>> SOLUTION
    L = scene.r * E_IN * np.interp(h_true, H_GRID, TR_GRID) / np.pi + F0 * np.interp(h_true, H_GRID, TF_GRID)
    t_r, t_F = np.interp(h_assumed, H_GRID, TR_GRID), np.interp(h_assumed, H_GRID, TF_GRID)
    return (L - D0 * t_r * L_OUT) / (t_F - D0 * t_r)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

H_TRUE, U_H = 60.0, 5.0
sens = (corrected_F(H_TRUE, H_TRUE + 1) - corrected_F(H_TRUE, H_TRUE - 1)) / 2
first_order = G * results["a2"]["kappa_r"] + F0 * results["a2"]["kappa_F"] / (1 - D0)
mc = corrected_F(H_TRUE, H_TRUE + U_H * rng.standard_normal(100_000))
results["a3"] = dict(sensitivity_per_m=float(sens), first_order_per_m=float(first_order), u_F_mc=float(mc.std()),
                     u_F_linear=float(abs(sens) * U_H), h_tolerance_10pct=float(0.10 * F0 / abs(sens)))
print(f"sensitivity of the corrected F to the assumed height: {sens:+.5f} per metre (first order {first_order:.5f})")
print(f"u(h) = {U_H:.0f} m gives u(F) = {mc.std():.4f} by Monte Carlo, {abs(sens) * U_H:.4f} linear ({100 * mc.std() / F0:.1f} % of F)")
print(f"height tolerance for 10 % of F: {results['a3']['h_tolerance_10pct']:.0f} m")

# %% [markdown]
# ## A4. The sun moves
#
# The band depth at the ground depends on the path of the sunlight through the atmosphere: on the airmass $m = 1/\cos\theta_s$ and on the surface pressure.
#
# 1. Compute the depth for solar zenith angles from 0 to 70 degrees and fit $-\ln d = a\,m^b$. What would $b$ be for Beer–Lambert, and for fully saturated lines?
# 2. Compute the relative change of the depth per degree at 30 degrees and per hectopascal.
# 3. A flight lasts 20 minutes while the sun rises by 0.15 degrees per minute from 33 degrees. The reference was seen at the start only. Compute the error of $F$ against time. Then use a second look at the reference at the end, with linear interpolation of the depth in time.

# %%
def depth_ground(sza_deg, pressure=spectra.P0):
    return spectra.band_depth(wl, spectra.irradiance(wl, sza_deg, pressure))

szas = np.arange(0, 71, 5.0)
d_sza = np.array([depth_ground(z) for z in szas])
# >>> SOLUTION
airmass = 1 / np.cos(np.radians(szas))
b_fit, ln_a = np.polyfit(np.log(airmass), np.log(-np.log(d_sza)), 1)
a_fit = float(np.exp(ln_a))
fit_residual = float(np.max(np.abs(np.exp(-a_fit * airmass**b_fit) / d_sza - 1)))
rel_per_deg = (depth_ground(31.0) - depth_ground(29.0)) / 2 / depth_ground(30.0)
rel_per_hpa = (depth_ground(30.0, spectra.P0 + 5) - depth_ground(30.0, spectra.P0 - 5)) / 10 / depth_ground(30.0)
# === STUB
#| b_fit = a_fit = ...     # TODO: power-law fit of -ln d against airmass
#| fit_residual = ...      # TODO: largest relative deviation of the fitted depth
#| rel_per_deg = ...       # TODO: (1/d) dd/d(sza) at 30 degrees, per degree
#| rel_per_hpa = ...       # TODO: (1/d) dd/dp at 30 degrees, per hPa
# <<< END
results["a4"] = dict(a=a_fit, b=float(b_fit), fit_residual=fit_residual, rel_per_deg=float(rel_per_deg), rel_per_hpa=float(rel_per_hpa),
                     deg_tolerance=float(0.00147 / abs(rel_per_deg)), hpa_tolerance=float(0.00147 / abs(rel_per_hpa)))
print(f"-ln d = {a_fit:.3f} m^{b_fit:.3f}; largest deviation of the fit {100 * fit_residual:.2f} %")
print(f"depth changes by {100 * rel_per_deg:+.3f} % per degree of solar zenith angle and {100 * rel_per_hpa:+.4f} % per hPa")
print(f"for 10 % of F the depth must be right to 0.147 %: {results['a4']['deg_tolerance']:.2f} degrees, or {results['a4']['hpa_tolerance']:.1f} hPa")

# %%
minutes = np.arange(0, 21, 1.0)
sza_t = 33.0 - 0.15 * minutes
d_t = np.array([depth_ground(z) for z in sza_t])

def F_error_over_time(d_used):
    """Error of F at each minute when the depth d_used (array) is used instead of the true depth d_t."""
    # >>> SOLUTION
    L_in_true = scene.r * d_t * E_OUT / np.pi + F0
    return (L_in_true - d_used * L_OUT) / (1 - d_used) - F0
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

err_start = F_error_over_time(np.full_like(d_t, d_t[0]))
err_interp = F_error_over_time(np.interp(minutes, [0, 20], [d_t[0], d_t[-1]]))
results["a4"].update(err_after_20min=float(err_start[-1]), err_per_min=float(err_start[-1] / 20),
                     max_err_interp=float(np.max(np.abs(err_interp))),
                     minutes_to_10pct=float(np.interp(0.10 * F0, np.abs(err_start), minutes)))
print(f"reference at the start only: error after 20 min {err_start[-1]:+.3f} ({100 * err_start[-1] / F0:+.0f} % of F);"
      f" 10 % is reached after {results['a4']['minutes_to_10pct']:.1f} min")
print(f"reference at start and end, linear in time: largest error {np.max(np.abs(err_interp)):.4f}")
plt.figure(figsize=(5, 3)); plt.plot(minutes, err_start, label="reference at start"); plt.plot(minutes, err_interp, label="start and end, interpolated")
plt.axhspan(-0.15, 0.15, color="0.88"); plt.xlabel("minutes"); plt.ylabel("error of F"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** A cloud passes and the irradiance drops by 30 % for a minute. Your colleague wants to discard those frames. What does the band-depth form of the retrieval say, and what is the real risk?

# %% [markdown] solution
# **Answer.** The retrieval contains the irradiance only through the ratio $d$. A change of brightness that leaves the spectrum's shape alone changes neither $d$ nor $F$ (the emitted fluorescence itself follows the light, but that is signal, not error). The risk is that a cloud does change the shape: it removes direct light and leaves diffuse light, which has travelled other paths and has another band depth (A5). So the question to ask of those frames is whether the reference ratio changed, and the place to look is the reference series, not the brightness.

# %% [markdown]
# ## A5. Sunlit and shaded
#
# A horizontal reference receives direct and diffuse light. A pixel of a canopy receives a fraction $s$ of the direct beam. If direct and diffuse light have depths $d_\text{dir}$ and $d_\text{dif}$, and $q$ is the diffuse share of the continuum irradiance on the reference,
#
# $$d_\text{eff}(s) = \frac{s(1 - q)\,d_\text{dir} + q\,d_\text{dif}}{s(1 - q) + q} .$$
#
# **Assumed for illustration:** $q = 0.15$, $d_\text{dif} = d_\text{dir} + 0.035$, with the reference's depth fixed at 0.40. The size and even the sign of the difference depend on aerosol, sun angle and filter, and have to be measured (by shading the reference) or modelled.
#
# Implement $d_\text{eff}$ and the error of $F$ for a pixel with sunlit fraction $s$ that is processed with the reference's depth. The pixel's continuum radiance is $r E_\text{out}\,(s(1 - q) + q)/\pi$.

# %%
Q_DIF, DELTA_DIF = 0.15, 0.035
D_DIR = D0 - Q_DIF * DELTA_DIF
D_DIF = D_DIR + DELTA_DIF

def d_eff(s, q=Q_DIF, d_dir=D_DIR, d_dif=D_DIF):
    # >>> SOLUTION
    return (s * (1 - q) * d_dir + q * d_dif) / (s * (1 - q) + q)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def F_error_shade(s, q=Q_DIF, d_ref=D0, d_dir=D_DIR, d_dif=D_DIF):
    """Error of F for a pixel with sunlit fraction s processed with the reference depth d_ref."""
    # >>> SOLUTION
    cont = scene.r * E_OUT * (s * (1 - q) + q) / np.pi
    L_in, L_out = cont * d_eff(s, q, d_dir, d_dif) + F0, cont + F0
    return (L_in - d_ref * L_out) / (1 - d_ref) - F0
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a5"] = dict(d_dir=float(D_DIR), d_eff_half=float(d_eff(0.5)), d_eff_shade=float(d_eff(0.0)),
                     err_sunlit=float(F_error_shade(1.0)), err_half=float(F_error_shade(0.5)), err_shade=float(F_error_shade(0.0)))
for s in (1.0, 0.5, 0.0):
    print(f"sunlit fraction {s:.1f}: effective depth {d_eff(s):.4f}, error of F {F_error_shade(s):+.3f}")
# a thin cloud raises the diffuse share from 0.15 to 0.40 after the reference was measured
d_cloud = d_eff(1.0, q=0.40)
results["a5"]["err_thin_cloud"] = float(F_error_shade(1.0, q=0.40))
print(f"diffuse share 0.40 instead of 0.15: depth on a sunlit surface {d_cloud:.4f}, error of F {results['a5']['err_thin_cloud']:+.3f}")

# %% [markdown]
# ## Part B — Your reference against time and height
#
# **Own data, about 1.5 h.** List repeated observations of a non-fluorescent reference under `reference_series:` in the manifest, with time and height above the reference. The stand-in watches a panel for 20 minutes from 30 m, then from four other heights.
#
# 1. Compute the signal ratio $\rho$ and its standard uncertainty for each observation.
# 2. From the observations at the most common height: fit a straight line in time. Is the drift significant? How long may a single look at the reference be used before the depth has changed by 0.147 %?
# 3. From the observations at different heights, after removing the drift: fit $\ln\rho$ against height. The slope estimates $-\kappa_r$ for your filters.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
series = data.load_reference_series()
own = dict(standin=data.using_standin(), n_obs=len(series))
if series:
    cal = {lv.camera: lv for lv in data.load_calibration() if lv.level == data.load_calibration()[-1].level}
    dark = {cam: cal[cam].dark_level() for cam in ("in", "out")}

def ratio_and_uncertainty(frames_in, frames_out, dark_in, dark_out):
    """Signal ratio of the panel and its standard uncertainty from the scatter over pixels and frames."""
    # >>> SOLUTION
    a, b = frames_in.astype(float) - dark_in, frames_out.astype(float) - dark_out
    rho = a.mean() / b.mean()
    rel = np.sqrt(a.var(ddof=1) / a.size / a.mean() ** 2 + b.var(ddof=1) / b.size / b.mean() ** 2)
    return rho, rho * rel
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if series:
    t = np.array([e["time_s"] for e in series]) / 60.0
    hgt = np.array([e["height_m"] for e in series])
    rho, u_rho = np.array([ratio_and_uncertainty(e["frames"]["in"], e["frames"]["out"], dark["in"], dark["out"]) for e in series]).T
    values, counts = np.unique(hgt, return_counts=True)
    h_main = values[np.argmax(counts)]
    same = hgt == h_main
    own.update(h_main=float(h_main), u_rho_rel=float(np.median(u_rho / rho)))
    if same.sum() >= 3:
        # >>> SOLUTION
        (slope, intercept), cov = np.polyfit(t[same], rho[same], 1, w=1 / u_rho[same], cov="unscaled")
        chi2 = float(np.sum(((rho[same] - (slope * t[same] + intercept)) / u_rho[same]) ** 2) / (same.sum() - 2))
        # === STUB
        #| slope, intercept, cov, chi2 = ...   # TODO: weighted straight line in time, its covariance, reduced chi-square
        # <<< END
        drift_rel = slope / intercept
        own.update(drift_rel_per_min=float(drift_rel), u_drift_rel_per_min=float(np.sqrt(cov[0, 0]) / intercept), chi2_time=chi2,
                   minutes_valid=float(0.00147 / abs(drift_rel)))
        print(f"{same.sum()} observations at {h_main:.0f} m; noise of one ratio {100 * own['u_rho_rel']:.3f} %")
        print(f"drift {100 * drift_rel:+.4f} % per minute (+- {100 * own['u_drift_rel_per_min']:.4f}); reduced chi-square of the line {chi2:.2f}")
        print(f"one look at the reference is good for {own['minutes_valid']:.1f} minutes")
    if (~same).sum() >= 2 and same.sum() >= 3:
        # >>> SOLUTION
        rho_detrended = rho / (slope * t + intercept)            # 1 at the main height by construction
        use = np.ones_like(same)
        (k_slope, _), k_cov = np.polyfit(hgt[use] - h_main, np.log(rho_detrended[use]), 1, w=rho[use] / u_rho[use], cov="unscaled")
        # === STUB
        #| k_slope, k_cov = ...   # TODO: weighted line of ln(rho / drift model) against (height - h_main)
        # <<< END
        own.update(kappa_r=float(-k_slope), u_kappa_r=float(np.sqrt(k_cov[0, 0])))
        print(f"kappa_r from the height ladder: {1e5 * own['kappa_r']:.1f}e-5 per metre (+- {1e5 * own['u_kappa_r']:.1f}e-5);"
              f" the teaching model has {1e5 * results['a2']['kappa_r']:.1f}e-5")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        ax[0].errorbar(t[same], rho[same], u_rho[same], fmt="o"); ax[0].plot(t[same], slope * t[same] + intercept)
        ax[0].set_xlabel("minutes"); ax[0].set_ylabel("signal ratio of the reference")
        ax[1].errorbar(hgt, rho_detrended, u_rho / rho, fmt="o"); ax[1].plot(np.sort(hgt), np.exp(k_slope * (np.sort(hgt) - h_main)))
        ax[1].set_xlabel("height above the reference (m)"); ax[1].set_ylabel("ratio relative to the drift model")
        plt.tight_layout(); plt.show()
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - How often does your flight plan see a reference, and how does that compare with the time for which one look is valid?
# - What is the range of heights above ground in one flight (terrain, canopy height), and what does it cost through $\kappa_r$?
# - Do you record air pressure and temperature at the site? Sun angle follows from time and position.
# - Have you ever shaded the reference during a flight to measure the depth of diffuse light?

# %% [markdown] solution
# **Pointers.** With the stand-in the drift is about $+0.09\,\%$ per minute, so one look at the reference is valid for under two minutes, and a 20-minute flight needs the reference at least at both ends (A4) and better every few minutes. The height ladder recovers $\kappa_r$ to a few percent, because a panel of 256 pixels in three frames gives the ratio to 0.02 %. Two caveats: the fit treats the drift model as exact, although it was estimated from the same data; and on real data the ladder also changes the footprint, the adjacency of the panel's surroundings and the time, so fly it up and down. If your manifest has no series, the most useful next flight is one that produces it.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
