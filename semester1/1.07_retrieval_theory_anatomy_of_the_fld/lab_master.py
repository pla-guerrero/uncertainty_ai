# %% [markdown]
# # Lab 1.7 — Anatomy of the FLD error
#
# **Practice, 5.5 h.** Part A: the retrieval in band-depth form, on a synthetic high-resolution oxygen band; the filter's shift with the angle of incidence; the assumptions about reflectance and fluorescence; out-of-band leakage; what a reference in the scene buys. Part B: a per-pixel band-depth map from your own in-flight reference.
#
# The oxygen band in `uqcourse.spectra` is a **teaching model**: it has the structure of the real band (saturated lines, a dense branch, a band head) but not its line list. The conclusions about sensitivities carry over in kind; the numbers for your instrument must come from your filters and a real spectrum.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.7` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Scene, fld

rng = np.random.default_rng(17)
np.set_printoptions(precision=4, suppress=True)
results = {}

scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
D0 = scene.depth

# %% [markdown]
# ## A1. The retrieval in band-depth form
#
# Dividing numerator and denominator of the FLD by $E_\text{out}$ gives $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with $d = E_\text{in}/E_\text{out}$. Only the *ratio* of the irradiances enters.
#
# Implement it, and the analytic sensitivity $\partial F/\partial d$ from the notes. Check the sensitivity by finite differences, then answer: what error of $F$ does a 1 % error of $d$ cause?

# %%
def fld_depth(L_in, L_out, d):
    """FLD in band-depth form. Works on scalars and arrays."""
    # >>> SOLUTION
    return (L_in - d * L_out) / (1 - d)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def dF_dd(L_in, L_out, d):
    """Analytic partial derivative of F with respect to d."""
    # >>> SOLUTION
    return (fld_depth(L_in, L_out, d) - L_out) / (1 - d)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

h = 1e-6
numeric = (fld_depth(L_IN, L_OUT, D0 + h) - fld_depth(L_IN, L_OUT, D0 - h)) / (2 * h)
results["a1"] = dict(F=float(fld_depth(L_IN, L_OUT, D0)), dF_dd=float(dF_dd(L_IN, L_OUT, D0)), numeric=float(numeric),
                     dF_for_1pct=float(dF_dd(L_IN, L_OUT, D0) * 0.01 * D0))
print(f"F = {results['a1']['F']:.4f} (same as the four-input form: {fld(L_IN, L_OUT, E_IN, E_OUT):.4f})")
print(f"dF/dd = {results['a1']['dF_dd']:.2f} (finite differences {numeric:.2f})")
print(f"a 1 % error of d changes F by {results['a1']['dF_for_1pct']:+.3f}, which is {100 * results['a1']['dF_for_1pct'] / scene.F:+.0f} % of F")

# %% [markdown]
# ## A2. What the filter sees
#
# The irradiance spectrum at 0.001 nm resolution, and the two filters (Gaussian, 1 nm wide).

# %%
wl = spectra.grid()
E = spectra.irradiance(wl)                       # solar zenith angle 30 degrees
R_in = spectra.gaussian_response(wl, spectra.IN_CENTRE)
R_out = spectra.gaussian_response(wl, spectra.OUT_CENTRE)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(wl, E, lw=0.4, color="0.4"); ax[0].plot(wl, 1200 * R_in, label="in-band filter"); ax[0].plot(wl, 1200 * R_out, label="out-of-band filter")
ax[0].set_xlim(756, 766); ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("irradiance"); ax[0].legend()
ax[1].plot(wl, E, lw=0.6, color="0.4"); ax[1].set_xlim(760.2, 761.2); ax[1].set_xlabel("wavelength (nm)"); ax[1].set_title("inside the in-band filter")
plt.tight_layout(); plt.show()
print(f"fraction of the in-band filter's range where the irradiance is below 1 % of the continuum:"
      f" {np.sum(R_in * (E < 12)) / np.sum(R_in):.2f}")

# %% [markdown]
# Write `band_mean` (the response-weighted mean of a spectrum) and `depth` (the ratio of the in-band to the out-of-band mean for given filter centres and width). Then tabulate the band depth against the in-band centre and against the filter width.

# %%
def band_mean(wl, spectrum, response):
    # >>> SOLUTION
    return float(np.sum(response * spectrum) / np.sum(response))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def depth(spectrum, centre_in=spectra.IN_CENTRE, centre_out=spectra.OUT_CENTRE, fwhm=1.0):
    # >>> SOLUTION
    return (band_mean(wl, spectrum, spectra.gaussian_response(wl, centre_in, fwhm))
            / band_mean(wl, spectrum, spectra.gaussian_response(wl, centre_out, fwhm)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

d0 = depth(E)
slope = (depth(E, spectra.IN_CENTRE + 0.05) - depth(E, spectra.IN_CENTRE - 0.05)) / 0.1
results["a2"] = dict(d0=d0, slope_per_nm=float(slope), rel_slope=float(slope / d0),
                     depth_by_fwhm={str(f): depth(E, fwhm=f) for f in (0.5, 1.0, 2.0, 3.0)})
print(f"band depth at the nominal centres: {d0:.4f}")
print(f"slope with the in-band centre: {slope:+.3f} per nm, that is {100 * slope / d0:+.0f} % per nm")
print("depth against filter width:", {k: round(v, 3) for k, v in results["a2"]["depth_by_fwhm"].items()})
shift_for_10pct = 0.10 * scene.F / abs(dF_dd(L_IN, L_OUT, D0) * slope)
results["a2"]["shift_for_10pct_nm"] = float(shift_for_10pct)
print(f"in-band centre error that costs 10 % of F: {1000 * shift_for_10pct:.1f} pm")

# %% [markdown]
# **Where the filter sits matters.** Scan the in-band centre from 760.0 to 761.2 nm, find the centre at which the band depth is smallest, and compute how far the centre may move from *there* before the depth has changed by the same 0.147 % that costs 10 % of $F$.

# %%
centres = np.arange(760.0, 761.2001, 0.01)
d_scan = np.array([depth(E, c) for c in centres])
# >>> SOLUTION
c_min = float(centres[np.argmin(d_scan)])
tol = 0.10 * scene.F / abs(dF_dd(L_IN, L_OUT, d_scan.min())) / d_scan.min()       # admissible relative change of d
ok = np.abs(d_scan / d_scan.min() - 1) < tol
tolerance_at_min = float((centres[ok].max() - centres[ok].min()) / 2)
# === STUB
#| c_min = ...              # TODO: centre with the smallest depth
#| tolerance_at_min = ...   # TODO: half-width of the range of centres where d is within the admissible relative change
# <<< END
results["a2"].update(c_min=c_min, d_min=float(d_scan.min()), tolerance_at_min_nm=tolerance_at_min)
print(f"depth is smallest ({d_scan.min():.4f}) for a centre of {c_min:.2f} nm; there the centre may move by +-{1000 * tolerance_at_min:.0f} pm")
plt.figure(figsize=(5, 3)); plt.plot(centres, d_scan); plt.axvline(spectra.IN_CENTRE, color="k", lw=0.6)
plt.xlabel("in-band centre (nm)"); plt.ylabel("band depth"); plt.show()

# %% [markdown]
# **Stop and explain.**
# - What do the two tolerances say about choosing the in-band centre?
# - A wider filter is cheaper and collects more light. Using the table and $\partial F/\partial d = (F - L_\text{out})/(1 - d)$, what does it cost?

# %% [markdown] solution
# **Answers.** On the flank of the band the depth changes linearly with the centre wavelength, and a few picometres cost 10 % of $F$. At the minimum of the depth curve the first-order sensitivity is zero and the tolerance is ten times wider. In this teaching model the nominal 760.7 nm happens to sit on the flank; where the minimum lies for a real filter has to be computed from its measured response and a real spectrum. The design rule is general: put the in-band filter where the band depth is stationary with respect to wavelength.

A wider filter sees a shallower band: $d$ rises from 0.40 at 1 nm to 0.63 at 3 nm. The sensitivity of $F$ to every input contains $1/(1 - d)$: at $d = 0.63$ it is 1.6 times larger than at 0.40, so all relative errors of the radiances are amplified more, and the fluorescence contrast (the share of $F$ in the in-band radiance) falls. Three times the light reduces the relative shot noise of each radiance, but not by enough: with shot-noise-limited radiances the noise of $F$ still comes out 1.27 times larger at 3 nm than at 1 nm (problem P6). And every error that is not noise is amplified 2.6 times more, because the two radiance terms grow from about 104 to about 266.

# %% [markdown]
# ## A3. The filter shifts with the angle of incidence
#
# An interference filter's centre moves to shorter wavelengths off-axis: $\lambda(\theta) = \lambda_0\sqrt{1 - \sin^2\theta/n_\text{eff}^2}$. Without telecentric optics, each pixel looks through the filter at its own angle.
#
# 1. Implement `shifted`, and compute the band depth as a function of angle from 0 to 6 degrees, shifting both filters.
# 2. A pixel at angle $\theta$ is processed with the on-axis depth. Compute the error of $F$ against angle (the true radiances of that pixel follow from its own depth).
# 3. Find the largest angle for which the error stays below 10 % of $F$, for the nominal centre and for the centre of smallest depth found in A2.

# %% [markdown]
# **Stop and explain** (after running the cell below). A camera without telecentric optics has a field of view of several degrees. What follows for the processing, whatever the filter centre?

# %% [markdown] solution
# **Answer.** The band depth is a property of the pixel, not of the camera. Even with the filter at the most forgiving centre, the admissible angle is about a degree, far less than any practical field of view, and beyond a few degrees the in-band filter has left the absorption feature altogether. So either the optics must make the angle of incidence the same for all pixels (telecentric on the filter side, at the cost of a wider effective band from the cone of rays), or the depth must be mapped per pixel and the retrieval done per pixel with its own depth: before mosaicking, because a mosaic mixes pixels with different depths. Part B does the mapping.

# %%
N_EFF = 2.0

def shifted(centre, theta_deg, n_eff=N_EFF):
    # >>> SOLUTION
    return centre * np.sqrt(1 - (np.sin(np.radians(theta_deg)) / n_eff) ** 2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def depth_at_angle(theta_deg, centre_in=spectra.IN_CENTRE):
    # >>> SOLUTION
    return depth(E, shifted(centre_in, theta_deg), shifted(spectra.OUT_CENTRE, theta_deg))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def F_error_with_on_axis_depth(theta_deg, centre_in=spectra.IN_CENTRE):
    """Error of F for a pixel at angle theta when the on-axis depth is used."""
    # >>> SOLUTION
    d_axis, d_true = depth_at_angle(0.0, centre_in), depth_at_angle(theta_deg, centre_in)
    L_in_true = scene.r * d_true * E_OUT / np.pi + scene.F
    return fld_depth(L_in_true, L_OUT, d_axis) - scene.F
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

thetas = np.linspace(0, 6, 61)
d_theta = np.array([depth_at_angle(t) for t in thetas])
err_theta = np.array([F_error_with_on_axis_depth(t) for t in thetas])
theta_max = float(thetas[np.argmax(np.abs(err_theta) > 0.10 * scene.F)])
results["a3"] = dict(shift_2deg=float(spectra.IN_CENTRE - shifted(spectra.IN_CENTRE, 2.0)),
                     d_2deg=float(depth_at_angle(2.0)), err_2deg=float(F_error_with_on_axis_depth(2.0)),
                     theta_max_10pct=theta_max, d_6deg=float(depth_at_angle(6.0)))
for t in (0.5, 1, 2, 3, 6):
    print(f"theta {t:3.1f} deg: shift {1000 * (spectra.IN_CENTRE - shifted(spectra.IN_CENTRE, t)):6.1f} pm,"
          f" depth {depth_at_angle(t):.4f}, error of F {F_error_with_on_axis_depth(t):+7.3f}")
print(f"error stays below 10 % of F up to {theta_max:.1f} degrees")
err_min = np.array([F_error_with_on_axis_depth(t, c_min) for t in thetas])
results["a3"]["theta_max_at_min"] = float(thetas[np.argmax(np.abs(err_min) > 0.10 * scene.F)])
print(f"with the filter centred at {c_min:.2f} nm instead: up to {results['a3']['theta_max_at_min']:.1f} degrees")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(thetas, d_theta); ax[0].set_xlabel("angle of incidence (deg)"); ax[0].set_ylabel("band depth")
ax[1].plot(thetas, err_theta, label="centre 760.70"); ax[1].plot(thetas, err_min, label=f"centre {c_min:.2f}"); ax[1].legend(); ax[1].axhspan(-0.15, 0.15, color="0.85"); ax[1].set_ylim(-6, 6)
ax[1].set_xlabel("angle of incidence (deg)"); ax[1].set_ylabel("error of F with on-axis depth")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## A4. Reflectance and fluorescence are not the same in both bands
#
# The standard FLD assumes equal reflectance and equal fluorescence in the two bands. Let $\alpha_r = r_\text{out}/r_\text{in}$ and $\alpha_F = F_\text{out}/F_\text{in}$. The notes derive
#
# $$\hat F = F_\text{in}\,\frac{1 - d\,\alpha_F}{1 - d} + (1 - \alpha_r)\,\frac{r_\text{in} E_\text{in}}{\pi\,(1 - d)} .$$
#
# 1. Implement the formula as `sfld_bias`.
# 2. Simulate it from spectra: reflectance rising by `slope` per nm, fluorescence with the far-red shape of `spectra.fluorescence_shape`. Compare.
# 3. Implement the three-band FLD: a second continuum band on the other side of the feature (here at 770.0 nm; the cell prints how much absorption is left there) and linear interpolation of the continuum radiance **and** irradiance to the in-band wavelength.

# %%
def sfld_bias(alpha_r, alpha_F, d=D0, r_in=scene.r, F_in=scene.F, E_out=E_OUT):
    """Bias of the standard FLD, as hat F - F_in."""
    # >>> SOLUTION
    return F_in * (1 - d * alpha_F) / (1 - d) + (1 - alpha_r) * r_in * d * E_out / np.pi / (1 - d) - F_in
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def simulate_bands(slope, centres, with_shape=True):
    """Band-mean radiance and irradiance at each centre for a scene with a reflectance slope."""
    r = spectra.reflectance(wl, scene.r, slope)
    f = scene.F * (spectra.fluorescence_shape(wl) if with_shape else np.ones_like(wl))
    L = r * E / np.pi + f
    out = []
    for c in centres:
        R = spectra.gaussian_response(wl, c)
        out.append((band_mean(wl, L, R), band_mean(wl, E, R)))
    return out

SLOPE = 0.0005     # reflectance rises by 0.05 % per nm
(Li, Ei), (Lo, Eo) = simulate_bands(SLOPE, (spectra.IN_CENTRE, spectra.OUT_CENTRE))
F_sfld = fld(Li, Lo, Ei, Eo)
alpha_r = 1 + SLOPE * (spectra.OUT_CENTRE - spectra.IN_CENTRE)
alpha_F = float(spectra.fluorescence_shape(np.array([spectra.OUT_CENTRE]))[0])
results["a4"] = dict(alpha_r=alpha_r, alpha_F=alpha_F, bias_formula=float(sfld_bias(alpha_r, alpha_F)),
                     bias_simulated=float(F_sfld - scene.F),
                     bias_r_only=float(sfld_bias(alpha_r, 1.0)), bias_F_only=float(sfld_bias(1.0, alpha_F)))
print(f"alpha_r = {alpha_r:.5f}, alpha_F = {alpha_F:.4f}")
print(f"standard FLD: simulated bias {F_sfld - scene.F:+.4f}; formula {sfld_bias(alpha_r, alpha_F):+.4f}")
print(f"  from the reflectance slope alone {sfld_bias(alpha_r, 1.0):+.4f};  from the fluorescence shape alone {sfld_bias(1.0, alpha_F):+.4f}")

# %%
RIGHT_CENTRE = 770.0

def fld3(slope):
    """Three-band FLD: interpolate the two continuum bands linearly to the in-band wavelength."""
    # >>> SOLUTION
    (Li, Ei), (Ll, El), (Lr, Er) = simulate_bands(slope, (spectra.IN_CENTRE, spectra.OUT_CENTRE, RIGHT_CENTRE))
    w = (RIGHT_CENTRE - spectra.IN_CENTRE) / (RIGHT_CENTRE - spectra.OUT_CENTRE)      # weight of the left band
    return fld(Li, w * Ll + (1 - w) * Lr, Ei, w * El + (1 - w) * Er)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a4"]["bias_3fld"] = float(fld3(SLOPE) - scene.F)
results["a4"]["residual_absorption_right"] = float(1 - band_mean(wl, E, spectra.gaussian_response(wl, RIGHT_CENTRE)) / 1200)
print(f"three-band FLD: bias {fld3(SLOPE) - scene.F:+.4f}")
print(f"residual absorption in the right-hand continuum band: {100 * results['a4']['residual_absorption_right']:.2f} %")

# %% [markdown]
# **Stop and explain.** A reflectance difference of 0.14 % between the bands biases $F$ by as much as a 10 % difference in fluorescence. Why? Where have you seen this before? And why is the three-band result not zero?

# %% [markdown] solution
# **Answer.** The reflectance term is multiplied by the reflected radiance $r E_\text{in}/\pi \approx 61$, the fluorescence term by $F = 1.5$. A relative difference between the bands in anything that scales the reflected light is a differential-mode error with gain $(A + B)/2 \approx 100$ (Week 1.6): the retrieval cannot tell "the in-band camera reads 0.14 % high" from "the canopy reflects 0.14 % more in band". The three-band method removes the linear reflectance slope exactly, and most of the fluorescence term, because the linear interpolation of the fluorescence spectrum to the in-band wavelength is nearly right. What remains comes from the curvature of the fluorescence spectrum and from band-averaging: inside the in-band filter the light comes from between the lines, so the effective wavelength is not the filter centre. The residual absorption in the right-hand band does no harm by itself, since radiance and irradiance are interpolated alike; it would if the two were measured with different instrument functions. Every member of the FLD family trades one assumption for another; none is assumption-free.

# %% [markdown]
# ## A5. Out-of-band leakage, and what a reference in the scene buys
#
# A filter transmits a small fraction of light far from its band. Let the leak add $\ell\,\kappa\,rE_\text{out}/\pi$ to both bands' radiance: $\ell$ is the leak as a fraction of the continuum signal for a spectrally grey target, and $\kappa$ says how the target's broadband radiance compares with a grey target's of the same continuum radiance (vegetation is dark in the visible, so $\kappa < 1$).
#
# Two ways to obtain the band depth:
# - **known irradiance**: $d = E_\text{in}/E_\text{out}$ from an ideal instrument without leak;
# - **reference in the scene**: $\rho = S_\text{in}^\text{ref}/S_\text{out}^\text{ref}$ from a grey, non-fluorescent panel seen through the same cameras.
#
# Implement the simulated retrieval for both and compare with the formulas of the notes: bias $= \ell\,\kappa\, rE_\text{out}/\pi$ with known irradiance, and $\ell\,(\kappa - 1)\, rE_\text{out}/\pi$ with the reference.

# %%
def retrieve_with_leak(leak, kappa, use_reference, gain_ratio_error=0.0):
    """Simulated FLD with leakage. gain_ratio_error is a relative error of c_in / c_out."""
    # >>> SOLUTION
    cont = scene.r * E_OUT / np.pi
    g = 1 + gain_ratio_error                                   # the in-band camera reads high by this factor
    L_in = g * (scene.r * E_IN / np.pi + scene.F + leak * kappa * cont)
    L_out = cont + scene.F + leak * kappa * cont
    if use_reference:
        d = g * (E_IN + leak * E_OUT) / (E_OUT + leak * E_OUT)  # the same cameras see the grey panel
    else:
        d = D0
    return fld_depth(L_in, L_out, d)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

cont = scene.r * E_OUT / np.pi
results["a5"] = {}
print(f"{'leak':>8s} {'kappa':>6s} {'known irradiance':>18s} {'formula':>9s} {'with reference':>16s} {'formula':>9s}")
for leak in (1e-4, 1e-3, 1e-2):
    for kappa in (1.0, 0.5):
        b_known = retrieve_with_leak(leak, kappa, False) - scene.F
        b_ref = retrieve_with_leak(leak, kappa, True) - scene.F
        results["a5"][f"{leak:g}_{kappa:g}"] = dict(known=float(b_known), reference=float(b_ref))
        print(f"{leak:8.0e} {kappa:6.1f} {b_known:18.4f} {leak * kappa * cont:9.4f} {b_ref:16.4f} {leak * (kappa - 1) * cont:9.4f}")

# %% [markdown]
# **The reference and the calibration.** Set the leak to zero and give the in-band camera a gain error of 0.2 % relative to the out-of-band camera (a differential calibration error, which cost 14 % of $F$ in Week 1.6). Compare the two ways of obtaining the depth.

# %%
b_known = retrieve_with_leak(0.0, 1.0, False, gain_ratio_error=0.002) - scene.F
b_ref = retrieve_with_leak(0.0, 1.0, True, gain_ratio_error=0.002) - scene.F
results["a5"]["gain_error"] = dict(known=float(b_known), reference=float(b_ref))
print(f"0.2 % differential gain error: known irradiance {b_known:+.4f} ({100 * b_known / scene.F:+.1f} % of F);"
      f" with reference {b_ref:+.4f} ({100 * b_ref / scene.F:+.2f} % of F)")

# %% [markdown]
# **Stop and explain.** With the reference, the differential gain error has almost vanished. Where did it go? What must be true of the reference for this to work, and what does it not protect against?

# %% [markdown] solution
# **Answer.** The same error multiplies the in-band signal of the target and of the reference. The retrieval's numerator is $S_\text{in} - \rho\,S_\text{out}$ with $\rho$ measured by the same two cameras, so the ratio of the two gains cancels in it exactly; what remains is an error of $d$ in the denominator only, with gain $F\,d/(1 - d) = 1.0$ instead of 104, and the absolute gain of the in-band camera, with gain $F$. The differential mode has been turned into a common mode. Conditions: the reference must be seen by the **same pixels** (or the depth must be mapped per pixel, Part B), under the **same illumination and path** (same time, same height: Week 1.8), it must be **non-fluorescent**, and its reflectance must be the **same in both bands**. It does not protect against anything that differs between target and reference: the target's own reflectance slope and fluorescence shape (A4), and leakage when the target's broadband spectrum differs from the reference's ($\kappa \ne 1$): for vegetation against a grey panel a leak of $10^{-3}$ still costs 5 % of $F$.

# %% [markdown]
# ## Part B — A per-pixel band-depth map from a reference seen in flight
#
# **Own data, about 2 h.** If your flights include frames of a non-fluorescent target (a reference panel, a road, bare soil, a tarp), list them under `reference:` in the manifest. Without own data the stand-in provides a wide-field flight in which the band depth varies across the frame because of the filter shift.
#
# 1. Compute the per-pixel ratio $\rho = S_\text{in}^\text{ref}/S_\text{out}^\text{ref}$ from the mean reference frames, after subtracting the dark level, and its per-pixel noise from the scatter between frames.
# 2. The map is a smooth function of position, and its noise is not. Fit polynomial surfaces of increasing degree and compare the residual scatter with the noise (a reduced chi-square): choose the lowest degree at which the residuals are consistent with noise.
# 3. Retrieve $F$ on the flight frames in three ways: with one depth for the whole frame (the value at the image centre, as if a panel had been seen only there); with the raw per-pixel map; with the fitted map. With the stand-in, compare with the truth.
#
# Note that $\rho$ is formed from **signals**, not radiances: the radiometric coefficients are not needed for the numerator. Here both are folded into one factor, $S_\text{in} - \rho\,S_\text{out}$, converted to radiance with the in-band coefficient only.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
ref = data.load_reference_frames()
own = dict(standin=data.using_standin(), has_reference=bool(ref))
if ref:
    cal = {lv.camera: lv for lv in data.load_calibration() if lv.level == data.load_calibration()[-1].level}
    dark = {cam: cal[cam].dark_level() for cam in ("in", "out")}
    coef = {cam: cal[cam].radiance_ref / (cal[cam].roi_means().mean() - dark[cam]) for cam in ("in", "out")}
    roi = ref["roi"]
    S_ref = {cam: ref["frames"][cam][(slice(None),) + roi].astype(float) - dark[cam] for cam in ("in", "out")}
    n_ref = S_ref["in"].shape[0]

def ratio_map(S_in, S_out):
    """Per-pixel ratio of the mean signals and its standard uncertainty from the scatter between frames."""
    # >>> SOLUTION
    m_in, m_out = S_in.mean(axis=0), S_out.mean(axis=0)
    rho = m_in / m_out
    rel = np.sqrt(S_in.var(axis=0, ddof=1) / len(S_in) / m_in**2 + S_out.var(axis=0, ddof=1) / len(S_out) / m_out**2)
    return rho, rho * rel
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def fit_surface(z, degree=4):
    """Least-squares polynomial surface of total degree `degree` in normalised pixel coordinates."""
    # >>> SOLUTION
    ny, nx = z.shape
    y, x = np.mgrid[-1:1:ny * 1j, -1:1:nx * 1j]
    terms = [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    Amat = np.stack([t.ravel() for t in terms], axis=1)
    coef_, *_ = np.linalg.lstsq(Amat, z.ravel(), rcond=None)
    return (Amat @ coef_).reshape(z.shape), len(terms)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if ref:
    rho, u_rho = ratio_map(S_ref["in"], S_ref["out"])
    # Pool the noise over pixels: a variance from ten frames is too noisy to weight single pixels with
    # (the mean of 1/s^2 exceeds 1/sigma^2, which would inflate the chi-square even for a perfect fit).
    u_pooled = float(np.sqrt(np.mean(u_rho**2)))
    own["chi2_by_degree"] = {}
    for degree in (2, 4, 6, 8):
        fit, n_terms = fit_surface(rho, degree)
        chi2 = float(np.sum((rho - fit) ** 2) / u_pooled**2 / (rho.size - n_terms))
        own["chi2_by_degree"][str(degree)] = chi2
        print(f"degree {degree}: {n_terms:3d} coefficients, reduced chi-square {chi2:.2f}")
    # >>> SOLUTION
    DEGREE = min(int(k) for k, v in own["chi2_by_degree"].items() if v < 1.06)
    # === STUB
    #| DEGREE = ...   # TODO: the lowest degree whose reduced chi-square is consistent with 1
    # <<< END
    rho_fit, n_terms = fit_surface(rho, DEGREE)
    resid = rho - rho_fit
    own["degree"] = DEGREE
    own.update(n_ref_frames=int(n_ref), rho_centre=float(rho[rho.shape[0] // 2, rho.shape[1] // 2]),
               rho_min=float(rho_fit.min()), rho_max=float(rho_fit.max()),
               u_rho_rel=float(np.median(u_rho / rho)), resid_rel=float(resid.std() / rho.mean()), n_terms=int(n_terms))
    print(f"{n_ref} reference frames; ratio at the centre {own['rho_centre']:.4f}; fitted map from {own['rho_min']:.4f} to {own['rho_max']:.4f}")
    print(f"per-pixel noise of the ratio {100 * own['u_rho_rel']:.3f} %; residual scatter about the surface {100 * own['resid_rel']:.3f} %"
          f" ({n_terms} coefficients for {rho.size} pixels)")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for a, img, title in zip(ax, (rho, rho_fit, resid), ("ratio map", "fitted surface", "residual")):
        im = a.imshow(img); a.set_title(title); plt.colorbar(im, ax=a, fraction=0.04)
    plt.tight_layout(); plt.show()

# %%
def retrieve_with_ratio(S_in, S_out, rho, c_in):
    """FLD from dark-corrected signals and a signal ratio rho of a non-fluorescent reference."""
    # >>> SOLUTION
    return c_in * (S_in - rho * S_out) / (1 - rho * coef["in"] / coef["out"])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if ref:
    frames = data.load_flight_frames(ref["flight"])
    S = {cam: frames[cam][(slice(None),) + roi].astype(float).mean(axis=0) - dark[cam] for cam in ("in", "out")}
    cy, cx = rho.shape[0] // 2, rho.shape[1] // 2
    maps = {"one depth for the frame": np.full_like(rho, rho[cy - 4:cy + 4, cx - 4:cx + 4].mean()),
            "raw per-pixel map": rho, "fitted map": rho_fit}
    truth_path = data.data_root() / ref["flight"] / "truth_fluorescence.npy"
    truth = np.load(truth_path)[roi] if truth_path.exists() else None
    own["retrievals"] = {}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for a, (name, m) in zip(ax, maps.items()):
        F_map = retrieve_with_ratio(S["in"], S["out"], m, coef["in"])
        entry = dict(mean=float(F_map.mean()), std=float(F_map.std()))
        if truth is not None:
            entry.update(bias=float((F_map - truth).mean()), rmse=float(np.sqrt(np.mean((F_map - truth) ** 2))))
        own["retrievals"][name] = entry
        print(f"{name:26s} mean F {entry['mean']:7.3f}" + (f"   bias {entry['bias']:+7.3f}   rmse {entry['rmse']:6.3f}" if truth is not None else ""))
        im = a.imshow(F_map, vmin=-1, vmax=4); a.set_title(name); plt.colorbar(im, ax=a, fraction=0.04)
    plt.tight_layout(); plt.show()
    if truth is not None:
        r_raw, r_fit = own["retrievals"]["raw per-pixel map"]["rmse"], own["retrievals"]["fitted map"]["rmse"]
        own["pattern_from_raw_map"] = float(np.sqrt(max(r_raw**2 - r_fit**2, 0.0)))
        print(f"fixed pattern that the raw map's own noise adds to every frame: {own['pattern_from_raw_map']:.3f} in F")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - What is the field of view of your cameras, and are the optics telecentric on the filter side? What range of angles of incidence follows?
# - What in your flights can serve as a non-fluorescent reference, and how many pixels see it? If only a corner of the frame does, how will you obtain the depth for the other pixels?
# - Is the reference's reflectance the same in both bands to 0.1 %? How would you find out?
# - What is the blocking (optical density) of your filters outside the band, and over what range is the sensor sensitive?

# %% [markdown] solution
# **Pointers.** With the stand-in: one depth for the whole frame is wrong by several units of $F$ towards the edges; the raw map removes the bias but prints its own noise into every frame as a fixed pattern of about 0.17 in $F$ (11 % of the default signal), which no averaging of flight frames reduces; the fitted surface removes the bias and nearly all of that pattern, because a few dozen coefficients are estimated from 5120 pixels. The remaining error is the noise of the flight frames themselves. A panel that covers only part of the frame gives the depth only there: fly the panel through the whole field of view once, or image a uniform non-fluorescent surface (a road, bare soil) from flight height, which also includes the path to the sensor (Week 1.8). Grey reference materials are flat to a fraction of a percent over 3 nm, but not exactly: the manufacturer's spectrum, or your own spectrometer measurement of the panel, bounds $\alpha_r$ of the reference. For the leak, ask the filter supplier for the blocking range and level, and compare an image through the filter of a source that emits only outside the band.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
