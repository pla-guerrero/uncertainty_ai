# %% [markdown]
# # Project 1 — The instrument budget
#
# **Two weeks, about 20 h.** The question: *what is $u(F)$ per pixel and per plot for this instrument, and which three effects dominate it?* `brief.md` states the required analyses and their acceptance criteria; this notebook is a scaffold organised by the milestones M0 to M7 of the brief. It runs end to end on the synthetic stand-in and on your own data, as far as your data have the products.
#
# How to work with it:
#
# 1. Read `brief.md` and write the measurement model by hand (M0) before running anything.
# 2. Write every function marked `TODO`. The scaffold is one way to organise the analysis, not the only one: restructure freely, as long as `results.json` keeps the keys that `tests/test_lab.py` reads.
# 3. The last cell writes `results.json`; `python -m pytest semester1/1.15_project/tests/test_lab.py -q` marks it.
#
# **What the stand-in is.** Generated data with known truth. Its cameras have shot and read noise only; its spectrometer error is one common factor; its flights were generated with exactly known irradiance (`flight_demo`) or with a per-pixel band depth and a reference (`flight_fov`); it has one calibration session. Every effect that the stand-in cannot exercise enters the budget as a **stated assumption** with a number from Weeks 1.5 to 1.10, and is marked as such in every table. Numbers that involve the oxygen band come from the teaching model of `uqcourse.spectra`. Nothing below is a property of your instrument until you have run it on your data.
#
# **Two budgets.** *Exercised*: only the effects that the data at hand realise. *Full*: with the stated assumptions added. On the stand-in the exercised budget is the one that can be tested against the truth; on your instrument only the full one exists.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.metrics import clopper_pearson
from uqcourse.simulator import fld

warnings.filterwarnings("ignore")          # obsarray and xarray are noisy about future changes
rng = np.random.default_rng(115)
np.set_printoptions(precision=4, suppress=True)
results = {}

STANDIN = data.using_standin()
CAMS = ("in", "out")
PLOT = 16                 # a plot is a block of PLOT x PLOT pixels; replace by your plot masks if you have them
N_DRAWS = 4000            # Monte Carlo draws
MAX_WINDOW = (96, 128)    # largest window of a frame that is analysed (the Jacobian is dense: pixels x parameters)
DEPTH_OVERRIDE = None     # own data without a measured irradiance: the band depth from your model, to run the irradiance route
print("using the synthetic stand-in" if STANDIN else f"using your data at {data.data_root()}")

# %% [markdown]
# ## M0. Inventory and measurement model
#
# **Two routes to $F$.** With dark-corrected signals $S_k$, a calibration line $S_k = \alpha_k + \beta_k L_k$ per camera, and $S'_k = S_k - \alpha_k$:
#
# - **Irradiance route** (Week 1.1, 1.6): radiances from the calibration, band depth $d = E_\text{in}/E_\text{out}$ from a measured or modelled irradiance,
#   $$F = \frac{L_\text{in} - d\,L_\text{out}}{1 - d}, \qquad L_k = S'_k/\beta_k .$$
# - **Reference route** (Week 1.7, Result 3): the signal ratio $\rho = S'^{\,\text{ref}}_\text{in}/S'^{\,\text{ref}}_\text{out}$ of a non-fluorescent reference seen by the same pixels,
#   $$F = \frac{S'_\text{in} - \rho\,S'_\text{out}}{\beta_\text{in} - \rho\,\beta_\text{out}} .$$
#   The reflected light cancels in the numerator without any calibration; the gains enter only through the denominator.
#
# The cell below finds which products the data set has. On the stand-in, `flight_fov` serves the reference route and `flight_demo` the irradiance route.
#
# **Conventions that matter on own data.**
# - *Window.* The propagation below holds a dense Jacobian (pixels times parameters). Frames larger than `MAX_WINDOW` are cropped to a central window of that size (inside the reference's region of interest, if the manifest gives one). To cover a whole frame, run the analysis window by window.
# - *Exposure.* The calibration line is fitted to the radiance scaled to one exposure time, `T_REF`. A flight with another exposure time has its gains scaled by the ratio of the exposure times, which assumes that the signal above dark is proportional to exposure (Week 1.5 tested this). Where the manifest gives no exposure time the ratio is taken as 1, and the cell says so.
# - *Dark.* The dark level comes from the calibration's dark frames. Without dark frames the offset of the line carries the whole dark level and its prior is widened accordingly.

# %%
manifest = data.load_manifest()
levels = data.load_calibration(manifest)
cal = {cam: sorted([lv for lv in levels if lv.camera == cam], key=lambda lv: lv.radiance_ref) for cam in CAMS}
assert all(cal[cam] for cam in CAMS), "the project needs calibration levels for both cameras"
assert [lv.level for lv in cal["in"]] == [lv.level for lv in cal["out"]], "both cameras must have the same calibration levels"
HAS_DARK = all(lv.dark is not None for lv in levels)
DARK = {cam: float(np.mean([lv.dark_level() for lv in cal[cam]])) for cam in CAMS}
OFFSET_PRIOR_SD = 5.0 if HAS_DARK else 1000.0                               # DN; prior of the offset of the line
u_manifest = np.array([lv.u_rel_radiance_ref for lv in levels], dtype=float)
SCALE_FROM_MANIFEST = bool(np.isfinite(u_manifest).any())
U_SCALE = float(np.nanmean(u_manifest)) if SCALE_FROM_MANIFEST else 0.02    # Type B; 2 % is an assumption if the manifest is silent
exposures = [lv.exposure_s for lv in levels if lv.exposure_s]
T_REF = float(exposures[0]) if exposures else None                          # exposure time the calibration line refers to

flights = {f["name"]: f for f in manifest.get("flights", [])}
ref = data.load_reference_frames(manifest=manifest)
FLIGHT_R = ref["flight"] if ref else None
# the irradiance route: a flight with a measured irradiance, preferably not the reference flight
FLIGHT_K = next((n for n, f in flights.items() if f.get("irradiance") and n != FLIGHT_R), None)
if FLIGHT_K is None:
    FLIGHT_K = next((n for n, f in flights.items() if f.get("irradiance")), None)
if FLIGHT_K is None and DEPTH_OVERRIDE is not None and flights:
    FLIGHT_K = FLIGHT_R or next(iter(flights))


def window(shape, roi=None):
    """Central window of at most MAX_WINDOW pixels inside `roi` (a pair of slices) of a frame of the given shape."""
    out = []
    for n, sl, m in zip(shape, roi or (slice(None), slice(None)), MAX_WINDOW):
        lo, hi, _ = sl.indices(n)
        size = min(hi - lo, m)
        if size >= PLOT:
            size -= size % PLOT               # whole plots only, when the frame is large enough
        start = lo + (hi - lo - size) // 2
        out.append(slice(start, start + size))
    return tuple(out)


def exposure_ratio(name):
    """Exposure time of a flight over the exposure time the calibration line refers to (1 if either is unknown)."""
    t = flights[name].get("exposure_s")
    return float(t) / T_REF if (t and T_REF) else 1.0


def flight_signals(name, roi):
    """Mean dark-corrected signal per pixel over the frames of a flight, and the frames themselves.

    The stand-in's frames all view the same scene, so their mean is one measurement. With own data, select
    frames that view the same ground (a hover), or pass one frame at a time.
    """
    frames = data.load_flight_frames(name, manifest)
    frames = {cam: frames[cam][(slice(None),) + roi].astype(float) for cam in CAMS}
    return {cam: frames[cam].mean(axis=0) - DARK[cam] for cam in CAMS}, frames


def truth_map(name, roi):
    path = data.data_root() / name / "truth_fluorescence.npy"
    return np.load(path)[roi] if path.exists() else None


ROI = window(ref["frames"]["in"].shape[-2:], ref["roi"]) if ref else None                 # the pixels of the reference route
ROI_K = None
if FLIGHT_K:
    shape_K = data.load_flight_frames(FLIGHT_K, manifest, limit=1)["in"].shape[-2:]
    ROI_K = ROI if FLIGHT_K == FLIGHT_R else window(shape_K)


results["standin"] = STANDIN
results["data"] = dict(n_levels=len(cal["in"]), frames_per_level=int(len(cal["in"][0].frames)),
                       dark_frames=int(len(cal["in"][0].dark)) if HAS_DARK else 0, flight_reference=FLIGHT_R, flight_irradiance=FLIGHT_K,
                       has_reference=bool(ref), has_dark=HAS_DARK, has_exposure_series=bool(manifest.get("exposure_series")),
                       has_reference_series=bool(manifest.get("reference_series")), plot_size=PLOT, u_scale=U_SCALE,
                       u_scale_from_manifest=SCALE_FROM_MANIFEST,
                       exposure_ratio={n: exposure_ratio(n) for n in (FLIGHT_R, FLIGHT_K) if n},
                       window={n: [r[0].stop - r[0].start, r[1].stop - r[1].start] for n, r in ((FLIGHT_R, ROI), (FLIGHT_K, ROI_K)) if n})
for k, v in results["data"].items():
    print(f"{k:22s} {v}")
print(f"dark levels: {DARK['in']:.2f} and {DARK['out']:.2f} DN" + ("" if HAS_DARK else "  (no dark frames: the offset of the line carries the dark level)"))
print(f"spectrometer scale uncertainty: {100 * U_SCALE:.1f} % ({'manifest' if SCALE_FROM_MANIFEST else 'ASSUMED: the manifest gives none'})")
for n in (FLIGHT_R, FLIGHT_K):
    if n and not (flights[n].get("exposure_s") and T_REF):
        print(f"{n}: no exposure time in the manifest; taken as equal to the calibration's. Check this before using any number below.")
if not (FLIGHT_R or FLIGHT_K):
    print("no flight with a reference or an irradiance: only M1 and M2 can run. See brief.md, section 6.")

# %% [markdown]
# **Stated assumptions.** Each entry is an effect that the stand-in cannot exercise, with the number the course has derived or used for it. Replace every one by your own evidence where you have it; where you do not, keep the number and keep the label "assumed".

# %%
ASSUMED = dict(
    u_level=0.002,             # level-to-level error of the spectrometer reading, shared by both cameras (Week 1.9, Part B)
    tau_session=0.0015,        # session-to-session standard deviation of c_in / c_out (Week 1.10: tau = 0.15 %)
    n_sessions=1,              # calibration sessions behind the coefficients
    dt_max_min=1.0,            # longest time between a frame and the nearest look at the reference, minutes
    drift_rel_per_min=0.00081, # fallback: 0.54 % per degree (Week 1.8) times a sun moving 0.15 degrees per minute
    u_height_m=5.0,            # standard uncertainty of the height above the target (Week 1.8)
    u_flat=0.00078,            # fallback: per-pixel uncertainty of a flat field from the stand-in's exposure series (Week 1.10)
    u_depth_model=0.01,        # irradiance route without a measured irradiance: band depth from a model (Week 1.9, A1)
)
KAPPA_R, KAPPA_F = 0.8e-4, 4.0e-4      # path absorption per metre for reflected light and fluorescence: teaching model, Week 1.8
NOT_EXERCISED = {k: 0.0 for k in ASSUMED} | dict(n_sessions=1)

# %% [markdown]
# ## M1. Noise model of the two cameras
#
# The independent part of the budget comes from the photon-transfer relation of Week 1.5, $\sigma_t^2 = K S + \sigma_r^2$. Fit it per camera to the calibration frames and the dark frames: for each stack, the mean signal above dark and the temporal variance per pixel, averaged over pixels. Weight the straight-line fit with $u(\hat v) = v\sqrt{2/(n_\text{pix}(n_\text{frames} - 1))}$.
#
# **Acceptance.** The model predicts the temporal variance of the flight frames to within 10 %. (With own frames that do not view the same scene this check does not apply; say so.)
#
# **Figure 1** of the report: the photon-transfer points of both cameras with the fitted lines.

# %%
def photon_transfer(cam):
    """Weighted straight-line fit of temporal variance against mean signal.

    Returns a dict with K (DN per electron), u_K, read_var (DN^2, the intercept), and the points S, v.
    """
    stacks = ([cal[cam][0].dark] if cal[cam][0].dark is not None else []) + [lv.frames for lv in cal[cam]]
    # >>> SOLUTION
    S = np.array([s.mean() - DARK[cam] for s in stacks])
    v = np.array([s.var(axis=0, ddof=1).mean() for s in stacks])
    u_v = v * np.sqrt([2 / (s[0].size * (len(s) - 1)) for s in stacks])
    X, W = np.column_stack([np.ones_like(S), S]), 1 / u_v**2
    C = np.linalg.inv((X.T * W) @ X)
    b = C @ (X.T @ (W * v))
    return dict(K=float(b[1]), u_K=float(np.sqrt(C[1, 1])), read_var=float(b[0]), S=S, v=v)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


NOISE = {cam: photon_transfer(cam) for cam in CAMS}


def noise_var(cam, S):
    """Temporal variance in DN^2 of one pixel in one frame at mean signal S above dark."""
    n = NOISE[cam]
    return np.maximum(n["read_var"] + n["K"] * np.asarray(S, dtype=float), max(n["read_var"], 1e-6))


results["noise"] = {}
for cam in CAMS:
    n = NOISE[cam]
    results["noise"][cam] = dict(K=n["K"], u_K=n["u_K"], read_noise=float(np.sqrt(max(n["read_var"], 0.0))))
    print(f"camera {cam}: K = {n['K']:.4f} +- {n['u_K']:.4f} DN per electron, read noise {results['noise'][cam]['read_noise']:.2f} DN")

# check against the flight frames: observed temporal variance over predicted
for name in dict.fromkeys((FLIGHT_R, FLIGHT_K)):
    if name is None:
        continue
    S_chk, frames_chk = flight_signals(name, ROI if name == FLIGHT_R else ROI_K)
    for cam in CAMS:
        if len(frames_chk[cam]) > 1:
            ratio = float(frames_chk[cam].var(axis=0, ddof=1).mean() / noise_var(cam, S_chk[cam]).mean())
            results["noise"][cam][f"check_{name}"] = ratio
            print(f"  {name}, camera {cam}: observed / predicted temporal variance = {ratio:.3f}")

fig, ax = plt.subplots(figsize=(5, 3.2))
for cam in CAMS:
    ax.plot(NOISE[cam]["S"], NOISE[cam]["v"], "o", label=f"camera {cam}")
    ax.plot(NOISE[cam]["S"], NOISE[cam]["read_var"] + NOISE[cam]["K"] * NOISE[cam]["S"], lw=0.8, color="k")
ax.set_xlabel("signal above dark (DN)"); ax.set_ylabel("temporal variance (DN$^2$)"); ax.legend(); plt.show()

# %% [markdown]
# ## M2. Bayesian calibration of both cameras
#
# One joint model for the two cameras (Week 1.9, Result 2, with a full noise covariance). Unknowns $\mathbf w = (\alpha_\text{in}, \beta_\text{in}, \alpha_\text{out}, \beta_\text{out})$; data: the mean signal of each camera at each level, regressed on the band radiance from the spectrometer.
#
# **Noise covariance $\Sigma$, built from an effects table (Week 1.6, Result 1).**
#
# | Effect in the calibration | Between cameras | Between levels | In $\Sigma$ |
# |---|---|---|---|
# | camera noise in the frame means | independent | independent | diagonal, from the scatter of the frame means |
# | error of the spectrometer reading that differs from level to level (`u_level`) | **common**: one spectrum serves both cameras | independent | rank-one block per level, $t_i t_i^\top$ with $t_{k,i} = \beta_k L_{k,i} u_\text{level}$ |
# | spectrometer absolute scale (`U_SCALE`) | common | common | not in $\Sigma$: it leaves the fit perfect (Week 1.6, section 7) |
#
# **Prior.** Offsets $\mathcal N(0, 5^2)$ DN (dark subtraction is trusted to a few DN; `OFFSET_PRIOR_SD` is widened when there are no dark frames), gains within 10 % of the ratio estimate, as in Week 1.9. The prior is a Type B statement and goes into the report with its numbers.
#
# **The scale.** The regression is on the *reported* radiance $x = s L$, so its slope is $b = \beta/s$. With $s \sim \mathcal N(1, u_s^2)$ the gains are $\beta_k = b_k s$: add $u_s^2\,\mathbf g\mathbf g^\top$ with $\mathbf g = (0, b_\text{in}, 0, b_\text{out})$ to the posterior covariance. Keep the two parts apart: they are different rows of the budget.
#
# Week 1.9 fitted the cameras one at a time, which treats the level-to-level error as independent between them. Here it is shared, and the joint posterior knows that it cancels in the ratio of the gains.
#
# **What the model leaves out.** The regressor is taken as exact apart from the two terms above (assumption B3 of Week 1.9). The attenuation of Week 1.6 is of relative size $(u_\text{level}/\mathrm{cv})^2$, with cv the relative spread of the levels; the cell prints it so that the report can say it is negligible instead of assuming it. The response is taken as linear; the residuals of Figure 2 are the check.
#
# **Acceptance.** Posterior mean and $4 \times 4$ covariance for both budgets (with and without the assumed `u_level`); correlation of offset and gain per camera; correlation of the two gains; common-mode and differential-mode uncertainty of the gains (Week 1.6, Result 2).
#
# **Table 2** of the report: posterior means, standard deviations and the $4 \times 4$ correlation matrix. **Figure 2**: residuals of the calibration points against the posterior mean line, in units of their standard uncertainty, for both cameras.

# %%
def calibration_points(cam):
    """Reference radiance (scaled to the exposure time T_REF), mean dark-corrected signal and its standard error, per level."""
    L = np.array([lv.radiance_ref * (lv.exposure_s / T_REF if (lv.exposure_s and T_REF) else 1.0) for lv in cal[cam]])
    S = np.array([lv.roi_means().mean() - lv.dark_level() for lv in cal[cam]])
    s = np.array([lv.roi_means().std(ddof=1) / np.sqrt(len(lv.frames)) for lv in cal[cam]])
    return L, S, s


def blr_posterior(X, y, Sigma, m0, V0):
    """Posterior mean and covariance of the weights for y = X w + e, e ~ N(0, Sigma), w ~ N(m0, V0)."""
    # >>> SOLUTION
    Si, V0i = np.linalg.inv(Sigma), np.linalg.inv(V0)
    VN = np.linalg.inv(V0i + X.T @ Si @ X)
    return VN @ (V0i @ m0 + X.T @ Si @ y), VN
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def calibrate(u_level, u_scale=U_SCALE):
    """Joint posterior of w = (alpha_in, beta_in, alpha_out, beta_out).

    Returns dict(m, V_line, V_scale): V_line is the posterior covariance given the reported radiances,
    V_scale the contribution of the spectrometer's absolute scale.
    """
    (L_i, S_i, s_i), (L_o, S_o, s_o) = calibration_points("in"), calibration_points("out")
    n = len(L_i)
    b0 = np.array([S_i.sum() / L_i.sum(), S_o.sum() / L_o.sum()])           # ratio estimates, for the prior and for Sigma
    m0 = np.array([0.0, b0[0], 0.0, b0[1]])
    V0 = np.diag([OFFSET_PRIOR_SD**2, (0.1 * b0[0]) ** 2, OFFSET_PRIOR_SD**2, (0.1 * b0[1]) ** 2])
    # >>> SOLUTION
    X = np.zeros((2 * n, 4))
    X[:n, 0], X[:n, 1], X[n:, 2], X[n:, 3] = 1.0, L_i, 1.0, L_o
    y = np.concatenate([S_i, S_o])
    Sigma = np.diag(np.concatenate([s_i, s_o]) ** 2)
    t = np.concatenate([b0[0] * L_i, b0[1] * L_o]) * u_level
    for i in range(n):                                   # the error of level i is shared by the two cameras
        e = np.zeros(2 * n)
        e[i], e[n + i] = t[i], t[n + i]
        Sigma += np.outer(e, e)
    m, V = blr_posterior(X, y, Sigma, m0, V0)
    g = np.array([0.0, m[1], 0.0, m[3]])
    return dict(m=m, V_line=V, V_scale=u_scale**2 * np.outer(g, g))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def calibration_summary(c):
    """Numbers for the report from a calibration dict."""
    m, V, Vl = c["m"], c["V_line"] + c["V_scale"], c["V_line"]
    sd, sdl = np.sqrt(np.diag(V)), np.sqrt(np.diag(Vl))
    # >>> SOLUTION
    T = np.array([[0.0, 0.5 / m[1], 0.0, 0.5 / m[3]], [0.0, 1 / m[1], 0.0, -1 / m[3]]])     # rows: eps_c, eps_d of the gains
    M = T @ V @ T.T
    u_c, u_d = float(np.sqrt(M[0, 0])), float(np.sqrt(M[1, 1]))
    corr_gains = float(V[1, 3] / sd[1] / sd[3])
    # === STUB
    #| u_c = u_d = ...       # TODO: common-mode and differential-mode relative uncertainty of the two gains, from V
    #| corr_gains = ...      # TODO: correlation of beta_in and beta_out in V
    # <<< END
    return dict(mean=m.tolist(), sd=sd.tolist(), sd_line=sdl.tolist(), cov=V.tolist(), cov_line=Vl.tolist(),
                corr_offset_gain={"in": float(Vl[0, 1] / sdl[0] / sdl[1]), "out": float(Vl[2, 3] / sdl[2] / sdl[3])},
                corr_gains=corr_gains, u_common=u_c, u_differential=u_d, ratio=float(m[1] / m[3]))


def at_exposure(c, q):
    """The calibration for a flight whose exposure time is q times T_REF: the gains scale with q, the offsets do not."""
    D = np.diag([1.0, q, 1.0, q])
    return dict(m=D @ c["m"], V_line=D @ c["V_line"] @ D, V_scale=D @ c["V_scale"] @ D)


CAL = {"exercised": calibrate(0.0), "full": calibrate(ASSUMED["u_level"])}
results["calibration"] = {k: calibration_summary(c) for k, c in CAL.items()}
for k, s in results["calibration"].items():
    print(f"{k:9s}: offsets {s['mean'][0]:+.2f} +- {s['sd'][0]:.2f} and {s['mean'][2]:+.2f} +- {s['sd'][2]:.2f} DN;"
          f" gains {s['mean'][1]:.2f} and {s['mean'][3]:.2f} DN per unit")
    print(f"{'':9s}  gain uncertainty from the fit {100 * s['sd_line'][1] / s['mean'][1]:.4f} % and {100 * s['sd_line'][3] / s['mean'][3]:.4f} %;"
          f" with the scale {100 * s['sd'][1] / s['mean'][1]:.3f} %")
    print(f"{'':9s}  corr(offset, gain) {s['corr_offset_gain']['in']:+.3f} and {s['corr_offset_gain']['out']:+.3f};"
          f" corr(gain_in, gain_out) {s['corr_gains']:.6f}")
    print(f"{'':9s}  common mode {100 * s['u_common']:.3f} %, differential mode {100 * s['u_differential']:.4f} %;"
          f" ratio of the gains {s['ratio']:.5f}")
L_pts, S_pts, s_pts = zip(*(calibration_points(cam) for cam in CAMS))
cv_levels = float(np.std(L_pts[0]) / np.mean(L_pts[0]))
results["calibration"]["points"] = {cam: dict(radiance=L_pts[i].tolist(), signal=S_pts[i].tolist(), se=s_pts[i].tolist()) for i, cam in enumerate(CAMS)}
results["calibration"]["attenuation"] = float((ASSUMED["u_level"] / cv_levels) ** 2) if cv_levels > 0 else 1.0   # one level: no slope from the data
results["calibration"]["prior"] = dict(offset_sd=OFFSET_PRIOR_SD, gain_rel=0.1)
results["calibration"]["prior_to_posterior_offset"] = [float(OFFSET_PRIOR_SD / results["calibration"]["full"]["sd"][i]) for i in (0, 2)]
print(f"attenuation of the gains by the level-to-level error of the regressor: {100 * results['calibration']['attenuation']:.4f} %"
      f" (relative spread of the levels {cv_levels:.2f})")
print(f"prior sd over posterior sd of the offsets, full budget: {results['calibration']['prior_to_posterior_offset'][0]:.2f}"
      f" and {results['calibration']['prior_to_posterior_offset'][1]:.2f}")

fig, ax = plt.subplots(figsize=(5, 3.2))
for i, cam in enumerate(CAMS):
    m = CAL["exercised"]["m"]
    ax.errorbar(L_pts[i], (S_pts[i] - m[2 * i] - m[2 * i + 1] * L_pts[i]) / s_pts[i], yerr=1.0, fmt="o", capsize=3, label=f"camera {cam}")
ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("reference radiance"); ax.set_ylabel("residual / standard error"); ax.legend(); plt.show()

# %% [markdown]
# **Checkpoint.** The assumed level-to-level error of 0.2 % widens each gain's own uncertainty thirty-fold and leaves the differential mode where it was. Why? What would have to be true of the spectrometer for that to be wrong, and which row of the budget carries that case?

# %% [markdown] solution
# **Answer.** Both cameras are regressed on numbers taken from the same spectrum at each level. An error of that spectrum that is the same in both bands moves the two lines together: each gain, taken alone, is uncertain by about 0.12 %, but their ratio is not affected, and the joint posterior records this as a correlation between the gains. The differential mode stays at 0.006 %, set by camera noise. It would be wrong if the spectrometer's level-to-level error differed between two bands 2.8 nm apart (a wavelength-dependent error, a wavelength shift on a sloped spectrum, stray light), or if the cameras did not see the same target at the same time. That band-specific part cannot be estimated from one session with three levels. It is carried by the row "session differential", whose size comes from repeated sessions (Week 1.10), not from this fit.
#
# Two further readings of the same printout. The offsets: with the level-to-level term their posterior standard deviation is 3.7 and 3.5 DN against a prior of 5 DN, so what the report says about the offsets is mostly the prior, and the correlation of offset and gain has fallen from $-0.93$ to $-0.12$ for the same reason. And the 2 % of the scale: it is the reason why the two gains are correlated at 0.999996, and it sits entirely in the common mode, where it costs 2 % of $F$ and no more (Week 1.6, Result 2).

# %% [markdown]
# ## M3. Band depth from the reference in the scene
#
# Per pixel, the ratio $\rho$ of the mean reference signals and its uncertainty from the noise model of M1. The map is a smooth function of position: fit a polynomial surface by weighted least squares and keep the covariance of its coefficients, $C = (A^\top W A)^{-1}$; the uncertainty of the fitted map at a pixel is $\sqrt{\mathbf a_p^\top C\,\mathbf a_p}$ and it is correlated between pixels.
#
# **Choosing the degree.** Two rules are implemented below. `"chi2"` is the rule of Week 1.7: the lowest degree whose reduced chi-square is within three standard deviations of 1. `"nested"` raises the degree as long as the drop of chi-square exceeds the 99.9 % quantile of what the extra coefficients would produce by chance. M6 shows why the rule matters.
#
# **What smoothing costs.** A raw per-pixel ratio would carry each pixel's own response and cancel it in the retrieval (assumption R3 of Week 1.7: same pixels, same gains). A smooth surface does not contain the pixel-to-pixel response pattern, so that pattern must be removed by a flat field first, and the residual of the flat field becomes a row of the budget ("flat-field residual"). The surface buys a reduction of the reference's noise by more than a factor of ten and pays with that row. If the residuals of the surface show a fixed pattern above the noise, the flat field is the place to look.
#
# **Acceptance.** Degree, number of coefficients, per-pixel uncertainty of the raw and of the fitted ratio; on the stand-in, the deviation of the fitted map from the true one.
#
# **Figure 3** of the report: the fitted ratio map and the residuals of the raw ratio in units of their standard uncertainty.

# %%
DEGREES = (2, 4, 6, 8)


def surface_design(shape, degree):
    """Design matrix of a polynomial surface of total degree `degree` in normalised pixel coordinates."""
    ny, nx = shape
    y, x = np.mgrid[-1:1:ny * 1j, -1:1:nx * 1j]
    return np.stack([(x**i * y**j).ravel() for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)


def choose_degree(chi2, n_terms, n, rule):
    """Degree of the surface from the reduced chi-squares `chi2[degree]` of fits with `n_terms[degree]` coefficients to n pixels."""
    degrees = sorted(chi2)
    # >>> SOLUTION
    if rule == "chi2":
        ok = [d for d in degrees if chi2[d] < 1 + 3 * np.sqrt(2 / (n - n_terms[d]))]
        return min(ok) if ok else max(degrees)
    best = degrees[0]
    for d in degrees[1:]:
        drop = chi2[best] * (n - n_terms[best]) - chi2[d] * (n - n_terms[d])
        if drop <= stats.chi2.ppf(0.999, n_terms[d] - n_terms[best]):
            break
        best = d
    return best
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def build_reference(frames, alpha, rule="nested"):
    """Ratio map of a non-fluorescent reference and its fitted surface.

    frames: {camera: (n, ny, nx)} raw DN; alpha: {camera: offset of the calibration line}.
    Returns a dict with the design matrix A, coefficients coef and their covariance C, the mean reference
    signals R, the raw ratio rho_raw with its per-pixel uncertainty u_rho, the chosen degree and chi2 per degree.
    """
    n = len(frames["in"])
    R = {cam: frames[cam].astype(float).mean(axis=0) - DARK[cam] - alpha[cam] for cam in CAMS}
    # >>> SOLUTION
    rho = R["in"] / R["out"]
    u_rho = rho * np.sqrt(sum(noise_var(cam, R[cam]) / n / R[cam] ** 2 for cam in CAMS))
    w = 1 / u_rho.ravel() ** 2
    fits, chi2, n_terms = {}, {}, {}
    for degree in DEGREES:
        A = surface_design(rho.shape, degree)
        C = np.linalg.inv((A.T * w) @ A)
        coef = C @ (A.T @ (w * rho.ravel()))
        fits[degree], n_terms[degree] = (A, coef, C), A.shape[1]
        chi2[degree] = float(np.sum(w * (rho.ravel() - A @ coef) ** 2) / (rho.size - A.shape[1]))
    degree = choose_degree(chi2, n_terms, rho.size, rule)
    A, coef, C = fits[degree]
    # === STUB
    #| rho = u_rho = ...          # TODO: ratio per pixel and its standard uncertainty from noise_var
    #| chi2, n_terms = {}, {}     # TODO: weighted fit for each degree in DEGREES; reduced chi-square and number of coefficients
    #| degree = ...               # TODO: choose_degree(chi2, n_terms, rho.size, rule)
    #| A = coef = C = ...         # TODO: design matrix, coefficients and their covariance at the chosen degree
    # <<< END
    return dict(A=A, coef=coef, C=C, R=R, alpha0=dict(alpha), rho_raw=rho, u_rho=u_rho, degree=int(degree),
                chi2=chi2, n_terms=n_terms, n_frames=n, shape=rho.shape)


def rho_map(refm, coef, a_in, a_out):
    """Fitted ratio map for surface coefficients `coef` and calibration offsets (a_in, a_out).

    The surface was fitted with the offsets refm["alpha0"]; other offsets change the reference signals, and the
    ratio with them.
    """
    R, a0 = refm["R"], refm["alpha0"]
    base = (refm["A"] @ coef).reshape(refm["shape"])
    return base * (1 - (a_in - a0["in"]) / R["in"]) / (1 - (a_out - a0["out"]) / R["out"])


def reference_for(calib, frames=None, rule="nested"):
    frames = {cam: ref["frames"][cam][(slice(None),) + ROI] for cam in CAMS} if frames is None else frames
    return build_reference(frames, {"in": calib["m"][0], "out": calib["m"][2]}, rule)


if ref:
    REF = {k: reference_for(c) for k, c in CAL.items()}
    r0 = REF["exercised"]
    rho_fit = rho_map(r0, r0["coef"], r0["alpha0"]["in"], r0["alpha0"]["out"])
    u_fit = np.sqrt(np.einsum("pi,ij,pj->p", r0["A"], r0["C"], r0["A"])).reshape(r0["shape"])
    results["reference"] = dict(
        n_frames=r0["n_frames"], degree=r0["degree"], n_terms=int(r0["n_terms"][r0["degree"]]),
        chi2_by_degree={str(d): v for d, v in r0["chi2"].items()},
        degree_week17_rule=int(choose_degree(r0["chi2"], r0["n_terms"], rho_fit.size, "chi2")),
        rho_min=float(rho_fit.min()), rho_max=float(rho_fit.max()),
        u_rho_raw_rel=float(np.median(r0["u_rho"] / r0["rho_raw"])), u_rho_fit_rel=float(np.median(u_fit / rho_fit)),
        u_rho_fit_rel_max=float(np.max(u_fit / rho_fit)))
    rr = results["reference"]
    print(f"{rr['n_frames']} reference frames; reduced chi-square by degree: " + ", ".join(f"{d}: {v:.3f}" for d, v in r0["chi2"].items()))
    print(f"degree {rr['degree']} ({rr['n_terms']} coefficients for {rho_fit.size} pixels); ratio from {rr['rho_min']:.4f} to {rr['rho_max']:.4f}")
    print(f"per-pixel uncertainty of the ratio: raw {100 * rr['u_rho_raw_rel']:.3f} %, fitted {100 * rr['u_rho_fit_rel']:.4f} %"
          f" (largest {100 * rr['u_rho_fit_rel_max']:.4f} %, at the corners)")
    depth_path = data.data_root() / FLIGHT_R / "truth_band_depth.npy"
    if STANDIN and depth_path.exists():
        # stand-in truth: the signal ratio is the band depth times the ratio of the true gains (1.5e5 and 1.45e5)
        rho_true = np.load(depth_path)[ROI] * 1.5e5 / 1.45e5
        dev = rho_fit / rho_true - 1
        rr.update(dev_rms=float(np.sqrt(np.mean(dev**2))), dev_mean=float(dev.mean()), dev_max=float(np.abs(dev).max()))
        print(f"stand-in: fitted map against the truth: mean {100 * dev.mean():+.4f} %, rms {100 * rr['dev_rms']:.4f} %,"
              f" largest {100 * rr['dev_max']:.4f} %  (requirement for 10 % of F: 0.147 %)")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, img, title in zip(ax, (rho_fit, (r0["rho_raw"] - rho_fit) / r0["u_rho"]), ("fitted ratio of the reference signals", "residual / standard uncertainty")):
        im = a.imshow(img); a.set_title(title, fontsize=10); plt.colorbar(im, ax=a, fraction=0.04)
    plt.tight_layout(); plt.show()

# %% [markdown]
# **Drift and flat field from the other data products.** Two of the assumed terms can be given a measured size where the data allow:
# - the rate at which the ratio of a reference panel changes with time (`reference_series`, Week 1.8), for the term "time since reference";
# - the per-pixel uncertainty that a flat field from the exposure series would have (`exposure_series`, Week 1.10), for the term "flat-field residual".
#
# Both remain assumptions about the flight: the stand-in's flight frames contain neither a drift nor a fixed pattern.

# %%
def drift_rate():
    """Relative change of the reference ratio per minute from the reference series, or None."""
    series = data.load_reference_series(manifest)
    if len(series) < 3:
        return None
    heights = [e["height_m"] for e in series]
    main = max(set(heights), key=heights.count)
    sel = [e for e in series if e["height_m"] == main]
    t = np.array([e["time_s"] for e in sel]) / 60.0
    lr = np.log([(e["frames"]["in"].mean() - DARK["in"]) / (e["frames"]["out"].mean() - DARK["out"]) for e in sel])
    return float(abs(np.polyfit(t, lr, 1)[0]))


def flat_field_uncertainty(cam):
    """Per-pixel relative standard uncertainty of the response map from the exposure series, or None (Week 1.10, Part B)."""
    series = [e for e in data.load_exposure_series(manifest) if e["camera"] == cam]
    if len(series) < 3:
        return None
    x = np.array([e["exposure_s"] for e in series])
    S = np.stack([e["frames"].mean(axis=0) - (e["dark"].mean(axis=0) if e["dark"] is not None else 0.0) for e in series])
    s2 = np.maximum(np.stack([e["frames"].var(axis=0, ddof=1) / len(e["frames"]) for e in series]).mean(axis=(1, 2)), 1e-12)
    w = 1 / s2
    xm = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xm) ** 2)
    slope = np.tensordot(w * (x - xm), S, axes=(0, 0)) / sxx
    return float(np.sqrt(1 / sxx) / slope.mean())


measured = dict(drift=drift_rate(), flat=[flat_field_uncertainty(cam) for cam in CAMS])
if measured["drift"] is not None:
    ASSUMED["drift_rel_per_min"] = measured["drift"]
if all(f is not None for f in measured["flat"]):
    ASSUMED["u_flat"] = float(np.mean(measured["flat"]))
results["assumed"] = dict(ASSUMED, kappa_r=KAPPA_R, kappa_F=KAPPA_F, drift_measured=measured["drift"] is not None,
                          flat_measured=all(f is not None for f in measured["flat"]))
print(f"drift of the reference ratio: {100 * ASSUMED['drift_rel_per_min']:.4f} % per minute"
      f" ({'reference series' if measured['drift'] is not None else 'fallback from Week 1.8'})")
print(f"flat-field uncertainty per pixel and camera: {100 * ASSUMED['u_flat']:.4f} %"
      f" ({'exposure series' if results['assumed']['flat_measured'] else 'fallback from Week 1.10'})")

# %% [markdown]
# ## M4. Effects table and propagation
#
# **The effects table.** One row per effect: how it was evaluated, its size, its distribution, and the form of its error correlation along four dimensions: between the two **bands**, between **pixels** of a frame, between **frames** of a flight, between **flights** calibrated in the same session. The forms are `independent`, `structured` and `common` (Week 1.6); `differential` marks a quantity of the band pair (a ratio), which acts on the two bands with opposite sign.
#
# Fill in `STRUCTURE`. The sizes are filled in from M1 to M3.
#
# **How the table is used.** Along *bands* and *pixels* the structure is carried exactly: every effect enters the measurement function at the place where it acts, and the covariance between pixels follows (the plot means below use it in full). Along *frames*, the signals are means over the frames of one hover, so the noise is divided by the number of frames and everything else is left as it is. Along *flights*, M5 applies the entry of the table: a term that is independent between flights is divided by the number of flights in the variance of a mean over flights; a common or structured term is not. Treating a structured term as common is an upper bound, and the report says so.
#
# **Table 1** of the report is this table.

# %%
EFFECT_NAMES = ["frame noise", "calibration line", "spectrometer scale", "reference ratio map", "flat-field residual",
                "session differential", "time since reference", "band depth from a model", "path height"]
ROUTE_EFFECTS = {"reference": [n for n in EFFECT_NAMES if n != "band depth from a model"],
                 "irradiance": [n for n in EFFECT_NAMES if n not in ("reference ratio map", "time since reference")]}
# >>> SOLUTION
STRUCTURE = {      # (band, pixel, frame, flight)
    "frame noise": ("independent", "independent", "independent", "independent"),
    "calibration line": ("structured", "common", "common", "common"),
    "spectrometer scale": ("common", "common", "common", "common"),
    "reference ratio map": ("differential", "structured", "common", "independent"),
    "flat-field residual": ("independent", "independent", "common", "common"),
    "session differential": ("differential", "common", "common", "structured"),
    "time since reference": ("differential", "common", "structured", "independent"),
    "band depth from a model": ("differential", "common", "common", "structured"),
    "path height": ("differential", "common", "common", "independent"),
}
# === STUB
#| STRUCTURE = {name: ("?", "?", "?", "?") for name in EFFECT_NAMES}    # TODO: (band, pixel, frame, flight) for every effect
# <<< END
u_session = ASSUMED["tau_session"] * np.sqrt(1 + 1 / ASSUMED["n_sessions"])
a_time = ASSUMED["drift_rel_per_min"] * ASSUMED["dt_max_min"]
cs = results["calibration"]
EFFECTS = [
    dict(name="frame noise", evaluation="A", distribution="normal", exercised=True, source="M1; Week 1.5",
         size=f"K = {NOISE['in']['K']:.3f} DN/e-, read noise {results['noise']['in']['read_noise']:.1f} DN"),
    dict(name="calibration line", evaluation="A (posterior); the level-to-level part is assumed", distribution="normal, 4 x 4 covariance",
         exercised="partly", source="M2; Weeks 1.6, 1.9",
         size=f"gain {100 * cs['full']['sd_line'][1] / cs['full']['mean'][1]:.3f} % with u_level = {100 * ASSUMED['u_level']:.1f} %,"
              f" {100 * cs['exercised']['sd_line'][1] / cs['exercised']['mean'][1]:.4f} % without"),
    dict(name="spectrometer scale", evaluation="B (manifest)", distribution="normal", exercised=True, source="M2; Week 1.6",
         size=f"{100 * U_SCALE:.1f} % of both gains"),
    dict(name="reference ratio map", evaluation="A", distribution="normal, covariance of the surface coefficients", exercised=True,
         source="M3; Week 1.7", size=(f"{100 * results['reference']['u_rho_fit_rel']:.4f} % of rho per pixel" if ref else "no reference")),
    dict(name="flat-field residual", evaluation="B (assumed)", distribution="normal", exercised=False, source="Weeks 1.5, 1.10",
         size=f"{100 * ASSUMED['u_flat']:.3f} % per pixel and camera"),
    dict(name="session differential", evaluation="B (assumed)", distribution="normal", exercised=False, source="Week 1.10",
         size=f"{100 * u_session:.3f} % of c_in/c_out (tau = {100 * ASSUMED['tau_session']:.2f} %, {ASSUMED['n_sessions']} session)"),
    dict(name="time since reference", evaluation="B (assumed)", distribution="rectangular", exercised=False, source="Week 1.8",
         size=f"half-width {100 * a_time:.3f} % of rho ({ASSUMED['dt_max_min']:.1f} min at {100 * ASSUMED['drift_rel_per_min']:.3f} % per min)"),
    dict(name="band depth from a model", evaluation="B (assumed)", distribution="normal", exercised=False, source="Weeks 1.7, 1.9",
         size=f"{100 * ASSUMED['u_depth_model']:.1f} % of d"),
    dict(name="path height", evaluation="B (assumed)", distribution="normal", exercised=False, source="Week 1.8",
         size=f"{ASSUMED['u_height_m']:.0f} m"),
]
for e in EFFECTS:
    e.update(dict(zip(("band", "pixel", "frame", "flight"), STRUCTURE[e["name"]])),
             routes=[r for r, names in ROUTE_EFFECTS.items() if e["name"] in names])
results["effects"] = EFFECTS
print(f"{'effect':26s} {'band':13s} {'pixel':12s} {'frame':12s} {'flight':12s} exercised   size")
for e in EFFECTS:
    print(f"{e['name']:26s} {e['band']:13s} {e['pixel']:12s} {e['frame']:12s} {e['flight']:12s} {str(e['exercised']):11s} {e['size']}")

# %% [markdown]
# **The two measurement functions.** Each takes one vector `phi` of scalar influence quantities and the signal maps, and returns the map of $F$. Perturbing `phi` or the signals is how every effect enters, for the law of propagation and for Monte Carlo alike.
#
# - Reference route: `phi = (alpha_in, beta_in, alpha_out, beta_out, surface coefficients ..., e_session, e_time, dh)`.
# - Irradiance route: `phi = (alpha_in, beta_in, alpha_out, beta_out, e_session, e_depth, dh)`.
#
# `e_session` is a relative change of $\beta_\text{in}/\beta_\text{out}$ between the calibration and the flight, split evenly between the gains (the differential mode of Week 1.6). `e_time` is a relative change of $\rho$ since the reference was seen; `e_depth` a relative error of $d$. `dh` is an error of the height in metres: on the reference route the reference is assumed to be seen from flight height, so that only the transmittance of fluorescence is left, a factor $1 + \kappa_F\,dh/(1 - d_\text{eff})$; on the irradiance route both path terms of Week 1.8, section 4, apply.

# %%
def forward_reference(phi, S_in, S_out, refm):
    """Map of F by the reference route."""
    n_c = len(refm["coef"])
    a_in, b_in, a_out, b_out = phi[:4]
    e_session, e_time, dh = phi[4 + n_c:]
    # >>> SOLUTION
    rho = rho_map(refm, phi[4:4 + n_c], a_in, a_out) * (1 + e_time)
    F = ((S_in - a_in) - rho * (S_out - a_out)) / (b_in * (1 + e_session / 2) - rho * b_out * (1 - e_session / 2))
    return F * (1 + KAPPA_F * dh / (1 - rho * b_out / b_in))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def forward_irradiance(phi, S_in, S_out, depth):
    """Map of F by the irradiance route."""
    a_in, b_in, a_out, b_out, e_session, e_depth, dh = phi
    # >>> SOLUTION
    L_in = (S_in - a_in) / (b_in * (1 + e_session / 2))
    L_out = (S_out - a_out) / (b_out * (1 - e_session / 2))
    d = depth * (1 + e_depth)
    F = (L_in - d * L_out) / (1 - d)
    return F + (KAPPA_R * d * (L_out - F) + KAPPA_F * F) / (1 - d) * dh
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def plot_matrix(shape, size=PLOT):
    """Averaging matrix P (n_plots x n_pixels): row j averages the pixels of plot j."""
    rows = []
    for y0 in range(0, shape[0] - size + 1, size):
        for x0 in range(0, shape[1] - size + 1, size):
            m = np.zeros(shape)
            m[y0:y0 + size, x0:x0 + size] = 1 / size**2
            rows.append(m.ravel())
    return np.array(rows)


def setup_route(route, S, calib, assumed, refm=None, depth=None):
    """Assemble what the propagation needs: f(phi, S_in, S_out), phi0, finite-difference steps, and the scalar effects.

    scalar[name] = (indices into phi, covariance matrix of those entries). `rect` maps an index of phi to the
    half-width of a rectangular distribution, for the Monte Carlo.
    """
    w = calib["m"]
    u_sess = assumed["tau_session"] * np.sqrt(1 + 1 / assumed["n_sessions"])
    scalar = {"calibration line": (np.arange(4), calib["V_line"]), "spectrometer scale": (np.arange(4), calib["V_scale"])}
    if route == "reference":
        n_c = len(refm["coef"])
        phi0 = np.concatenate([w, refm["coef"], [0.0, 0.0, 0.0]])
        f = lambda phi, S_in=S["in"], S_out=S["out"]: forward_reference(phi, S_in, S_out, refm)
        half = assumed["drift_rel_per_min"] * assumed["dt_max_min"]
        scalar |= {"reference ratio map": (np.arange(4, 4 + n_c), refm["C"]),
                   "session differential": (np.array([4 + n_c]), np.array([[u_sess**2]])),
                   "time since reference": (np.array([5 + n_c]), np.array([[half**2 / 3]])),
                   "path height": (np.array([6 + n_c]), np.array([[assumed["u_height_m"] ** 2]]))}
        steps = np.concatenate([[1.0, 1e-3 * w[1], 1.0, 1e-3 * w[3]], np.full(n_c, 1e-5), [1e-5, 1e-5, 1.0]])
        rect = {5 + n_c: half}
    else:
        phi0 = np.concatenate([w, [0.0, 0.0, 0.0]])
        f = lambda phi, S_in=S["in"], S_out=S["out"]: forward_irradiance(phi, S_in, S_out, depth)
        scalar |= {"session differential": (np.array([4]), np.array([[u_sess**2]])),
                   "band depth from a model": (np.array([5]), np.array([[assumed["u_depth_model"] ** 2]])),
                   "path height": (np.array([6]), np.array([[assumed["u_height_m"] ** 2]]))}
        steps = np.array([1.0, 1e-3 * w[1], 1.0, 1e-3 * w[3], 1e-5, 1e-5, 1.0])
        rect = {}
    return f, phi0, steps, scalar, rect

# %% [markdown]
# **Law of propagation.** For the scalar effects, a numerical Jacobian $J$ of the map with respect to `phi` (central differences), then per effect $g$ with covariance $U_g$:
#
# $$u_g^2(F_p) = \big(J_g U_g J_g^\top\big)_{pp}, \qquad \mathrm{Cov}_g(\text{plots}) = (PJ_g)\,U_g\,(PJ_g)^\top .$$
#
# For the effects that are independent from pixel to pixel (noise, flat-field residual), $F_p$ depends on the signals of pixel $p$ only: with $c_{1,p} = \partial F_p/\partial S_{\text{in},p}$ and $c_{2,p} = \partial F_p/\partial S_{\text{out},p}$,
#
# $$u^2_\text{noise}(F_p) = \frac{c_{1,p}^2\,\sigma_t^2(S_{\text{in},p}) + c_{2,p}^2\,\sigma_t^2(S_{\text{out},p})}{n_\text{frames}}, \qquad \mathrm{Cov}(\text{plots}) = \mathrm{diag}\big(P^{\circ 2}\,u^2(F)\big) .$$
#
# **Monte Carlo (JCGM 101).** Draw `phi` from its joint distribution (normal, except the rectangular term), add a noise draw and a flat-field draw to the signal maps, and evaluate the same function. Keep per-pixel standard deviations and the draws of the plot means.
#
# **Acceptance.** Per-pixel and per-plot standard uncertainties from the two methods agree within 5 % for every plot; the shift of the Monte Carlo mean against the estimate is reported. With $M$ draws the Monte Carlo standard deviation itself is uncertain by $1/\sqrt{2M}$, which is 1.1 % for 4000 draws: agreement cannot be demanded more tightly than a few times that.
#
# **Figure 4** of the report: Monte Carlo against law of propagation for the plot means, all budgets.

# %%
def jacobian(f, phi0, steps):
    """Central-difference Jacobian of the flattened map f(phi): shape (n_pixels, len(phi0))."""
    # >>> SOLUTION
    cols = []
    for i, h in enumerate(steps):
        up, down = phi0.copy(), phi0.copy()
        up[i] += h
        down[i] -= h
        cols.append(((f(up) - f(down)) / (2 * h)).ravel())
    return np.stack(cols, axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def lpu_budget(f, phi0, steps, scalar, S, n_frames, calib, assumed, P):
    """Law of propagation. Returns (var_pix, cov_plot): per effect, the variance per pixel and the covariance of the plot means."""
    S_in, S_out, w = S["in"], S["out"], calib["m"]
    var_pix, cov_plot = {}, {}
    # >>> SOLUTION
    c1 = ((f(phi0, S_in + 1.0) - f(phi0, S_in - 1.0)) / 2).ravel()            # dF/dS_in per pixel (F is linear in the signals)
    c2 = ((f(phi0, S_in, S_out + 1.0) - f(phi0, S_in, S_out - 1.0)) / 2).ravel()
    v_in, v_out = noise_var("in", S_in).ravel() / n_frames, noise_var("out", S_out).ravel() / n_frames
    var_pix["frame noise"] = c1**2 * v_in + c2**2 * v_out
    var_pix["flat-field residual"] = ((c1 * (S_in.ravel() - w[0])) ** 2 + (c2 * (S_out.ravel() - w[2])) ** 2) * assumed["u_flat"] ** 2
    for name in ("frame noise", "flat-field residual"):
        cov_plot[name] = np.diag(P**2 @ var_pix[name])
    J = jacobian(f, phi0, steps)
    for name, (idx, U) in scalar.items():
        Jg = J[:, idx]
        var_pix[name] = np.einsum("pi,ij,pj->p", Jg, U, Jg)
        cov_plot[name] = (P @ Jg) @ U @ (P @ Jg).T
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END
    return var_pix, cov_plot


def mc_budget(f, phi0, scalar, rect, S, n_frames, calib, assumed, P, n_draws, rng):
    """Monte Carlo propagation of all effects together. Returns dict(u_pix, mean, plots) with plots of shape (n_draws, n_plots)."""
    S_in, S_out, w, shape = S["in"], S["out"], calib["m"], S["in"].shape
    U = np.zeros((len(phi0), len(phi0)))
    for idx, Ug in scalar.values():
        U[np.ix_(idx, idx)] += Ug
    # >>> SOLUTION
    ev, V = np.linalg.eigh(U)                                  # copes with the zero variances of effects switched off
    draws = phi0 + rng.standard_normal((n_draws, len(phi0))) @ (V * np.sqrt(np.clip(ev, 0.0, None))).T
    for i, half in rect.items():
        draws[:, i] = phi0[i] + rng.uniform(-half, half, n_draws)
    sd_in, sd_out = np.sqrt(noise_var("in", S_in) / n_frames), np.sqrt(noise_var("out", S_out) / n_frames)
    s1, s2, plots = np.zeros(S_in.size), np.zeros(S_in.size), np.empty((n_draws, len(P)))
    for k in range(n_draws):
        Si = S_in + sd_in * rng.standard_normal(shape)
        So = S_out + sd_out * rng.standard_normal(shape)
        if assumed["u_flat"]:
            Si = w[0] + (Si - w[0]) * (1 + assumed["u_flat"] * rng.standard_normal(shape))
            So = w[2] + (So - w[2]) * (1 + assumed["u_flat"] * rng.standard_normal(shape))
        Fk = f(draws[k], Si, So).ravel()
        s1 += Fk
        s2 += Fk**2
        plots[k] = P @ Fk
    mean = s1 / n_draws
    return dict(u_pix=np.sqrt(s2 / n_draws - mean**2).reshape(shape), mean=mean.reshape(shape), plots=plots)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def run_budget(route, S, n_frames, calib, assumed, refm=None, depth=None, n_draws=0):
    """Estimate, budget by the law of propagation and, if n_draws > 0, by Monte Carlo."""
    f, phi0, steps, scalar, rect = setup_route(route, S, calib, assumed, refm, depth)
    P = plot_matrix(S["in"].shape)
    var_pix, cov_plot = lpu_budget(f, phi0, steps, scalar, S, n_frames, calib, assumed, P)
    out = dict(route=route, F=f(phi0), P=P, var_pix=var_pix, cov_plot=cov_plot,
               u_pix=np.sqrt(sum(var_pix.values())).reshape(S["in"].shape), C_plot=sum(cov_plot.values()))
    out["u_plot"] = np.sqrt(np.diag(out["C_plot"]))
    if n_draws:
        out["mc"] = mc_budget(f, phi0, scalar, rect, S, n_frames, calib, assumed, P, n_draws, rng)
    return out


def flight_depth(name):
    """Band depth of a flight from the irradiance in the manifest, or DEPTH_OVERRIDE."""
    irr = flights[name].get("irradiance")
    return float(irr["E_in"] / irr["E_out"]) if irr else DEPTH_OVERRIDE


ROUTES = {}
if FLIGHT_R:
    S_R, frames_R = flight_signals(FLIGHT_R, ROI)
    ROUTES["reference"] = dict(flight=FLIGHT_R, S=S_R, n_frames=len(frames_R["in"]), truth=truth_map(FLIGHT_R, ROI),
                               cal={k: at_exposure(c, exposure_ratio(FLIGHT_R)) for k, c in CAL.items()},
                               kwargs={k: dict(refm=REF[k]) for k in CAL})
if FLIGHT_K:
    S_K, frames_K = flight_signals(FLIGHT_K, ROI_K)
    ROUTES["irradiance"] = dict(flight=FLIGHT_K, S=S_K, n_frames=len(frames_K["in"]), truth=truth_map(FLIGHT_K, ROI_K),
                                cal={k: at_exposure(c, exposure_ratio(FLIGHT_K)) for k, c in CAL.items()},
                                kwargs={k: dict(depth=flight_depth(FLIGHT_K)) for k in CAL})
VARIANTS = {"exercised": NOT_EXERCISED, "full": ASSUMED}
BUDGET = {route: {k: run_budget(route, r["S"], r["n_frames"], r["cal"][k], VARIANTS[k], n_draws=N_DRAWS, **r["kwargs"][k]) for k in CAL}
          for route, r in ROUTES.items()}

results["propagation"] = {}
for route, variants in BUDGET.items():
    results["propagation"][route] = {}
    for k, b in variants.items():
        mc = b["mc"]
        # >>> SOLUTION
        ratio_pix = float(np.median(mc["u_pix"] / b["u_pix"]))
        ratio_plot = mc["plots"].std(axis=0) / b["u_plot"]
        shift = float(np.median(b["P"] @ (mc["mean"] - b["F"]).ravel()))
        # === STUB
        #| ratio_pix = ...     # TODO: median over pixels of (Monte Carlo u) / (law-of-propagation u)
        #| ratio_plot = ...    # TODO: the same ratio for every plot mean (array)
        #| shift = ...         # TODO: median over plots of (Monte Carlo mean - estimate)
        # <<< END
        se_shift = float(np.median(b["u_plot"]) / np.sqrt(N_DRAWS))          # Monte Carlo standard error of the mean of one plot
        results["propagation"][route][k] = dict(ratio_pixel=ratio_pix, ratio_plot_min=float(ratio_plot.min()),
                                                ratio_plot_max=float(ratio_plot.max()), mean_shift_plot=shift, se_shift=se_shift, n_draws=N_DRAWS)
        print(f"{route:10s} {k:9s}: MC / LPU per pixel {ratio_pix:.3f}; per plot {ratio_plot.min():.3f} to {ratio_plot.max():.3f};"
              f" shift of the MC mean {shift:+.4f} (its standard error {se_shift:.4f})")
results["propagation"]["se_ratio"] = float(1 / np.sqrt(2 * N_DRAWS))
print(f"Monte Carlo standard error of a ratio of standard deviations: {100 * results['propagation']['se_ratio']:.1f} %")

if "irradiance" in BUDGET:
    # second-order term of the band depth, the one strongly non-linear input: shift of the mean = f'' u^2 / 2
    rK = ROUTES["irradiance"]
    f_K, phi_K, _, _, _ = setup_route("irradiance", rK["S"], rK["cal"]["full"], ASSUMED, depth=rK["kwargs"]["full"]["depth"])
    # >>> SOLUTION
    h, e = 1e-3, np.zeros(len(phi_K))
    e[5] = 1.0
    curvature = BUDGET["irradiance"]["full"]["P"] @ ((f_K(phi_K + h * e) + f_K(phi_K - h * e) - 2 * f_K(phi_K)) / h**2).ravel()
    shift2 = float(0.5 * np.median(curvature) * ASSUMED["u_depth_model"] ** 2)
    # === STUB
    #| shift2 = ...      # TODO: median over plots of (second derivative of F with respect to e_depth) * u_depth_model^2 / 2
    # <<< END
    u_K = results["propagation"]["irradiance"]["full"]["se_shift"] * np.sqrt(N_DRAWS)
    results["propagation"]["irradiance"]["second_order_shift"] = shift2
    results["propagation"]["irradiance"]["draws_to_resolve"] = float((3 * u_K / abs(shift2)) ** 2) if shift2 else None
    print(f"irradiance route, full budget: second-order shift of the mean from the band depth {shift2:+.4f};"
          f" draws needed to see it at three standard errors: {results['propagation']['irradiance']['draws_to_resolve']:.0f}")

if BUDGET:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for route, variants in BUDGET.items():
        for k, b in variants.items():
            ax.loglog(b["u_plot"], b["mc"]["plots"].std(axis=0), "o", ms=3, label=f"{route}, {k}")
    lim = ax.get_xlim(); ax.plot(lim, lim, "k", lw=0.6)
    ax.set_xlabel("u(plot mean), law of propagation"); ax.set_ylabel("u(plot mean), Monte Carlo"); ax.legend(fontsize=7); plt.show()

# %% [markdown]
# **Checkpoint.** (i) In three of the four runs the ratio of Monte Carlo to first-order standard deviation scatters over the plots by a percent or two; on the irradiance route with all assumed terms it is the same for every plot to three digits. Why, and how many independent checks of the first-order budget do the twenty plots of that run amount to? (ii) In the same run the Monte Carlo mean differs from the estimate by more than in the others. Is that a bias of the retrieval? Use the two numbers the cell printed for it.

# %% [markdown] solution
# **Answer.** (i) On the irradiance route with its assumptions, one input carries 95 % of the variance of every plot mean: the band depth, and one draw of it serves the whole frame. All twenty plots therefore see the same 4000 draws of the dominant term, and their ratios are one number repeated, not twenty. Its own uncertainty is $1/\sqrt{2M} = 1.1\,\%$. In the other runs a good part of the plot variance is noise that is drawn afresh for every plot, and the ratios scatter by about that 1.1 %. All ratios lie between 0.98 and 1.02: the two methods agree within what 4000 draws can tell.
#
# (ii) Not on this evidence. The Monte Carlo mean of a plot has standard error $u/\sqrt M = 1.05/63 = 0.017$, common to all plots for the reason just given, and the observed shift is one such standard error. The curvature of $F$ in the band depth does predict a shift, $\tfrac12 f''u^2 = -0.007$ (the retrieval contains $1/(1 - d)$), of the opposite sign and less than half a standard error: to see it at three standard errors would take about 200 000 draws. It is also irrelevant, at 0.7 % of the standard uncertainty. So the first-order budget is adequate on both routes, and the second-order term says why; the Monte Carlo run by itself could not have shown it. A difference between two methods is evidence only when it is compared with the Monte Carlo error of the difference.

# %% [markdown]
# **Library cross-check (Week 1.6, A3).** For one plot of the irradiance-route flight, encode the radiance effects as an `obsarray` dataset with dimensions `band` and `pixel`, propagate with `punpy`, and compare its random, structured and systematic components with the from-scratch numbers for the same pixels. The digital table can hold effects that act as relative errors of the radiances: noise and flat field (random in both dimensions), the differential part of the calibration and the session term (independent between bands, common between pixels), and the common part. Offsets, band depth and path are not in it, so the from-scratch side of the comparison is computed with the uncertainty of the offsets switched off.

# %%
if "irradiance" in BUDGET:
    import obsarray
    import punpy
    from punpy import MeasurementFunction

    obsarray.set_options(unc_conventions="v0.1")
    bK, rK = BUDGET["irradiance"]["full"], ROUTES["irradiance"]
    cK, depth_K = rK["cal"]["full"], rK["kwargs"]["full"]["depth"]
    pix = np.flatnonzero(bK["P"][0] > 0)                    # the pixels of the first plot
    sK = results["calibration"]["full"]
    Lr = np.array([(rK["S"][cam].ravel()[pix] - cK["m"][2 * i]) / cK["m"][2 * i + 1] for i, cam in enumerate(CAMS)])
    u_noise = np.array([np.sqrt(noise_var(cam, rK["S"][cam].ravel()[pix]) / rK["n_frames"]) / (rK["S"][cam].ravel()[pix] - cK["m"][2 * i])
                        for i, cam in enumerate(CAMS)])

    def err_corr(band, pixel):
        return [{"dim": "band", "form": band, "params": [], "units": []},
                {"dim": "pixel", "form": pixel, "params": [], "units": []}]

    template = {
        "radiance": {"dtype": np.float64, "dim": ["band", "pixel"],
                     "attributes": {"units": "mW m-2 nm-1 sr-1", "unc_comps": ["u_random", "u_band", "u_common"]}},
        "u_random": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("random", "random")}},
        "u_band": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("random", "systematic")}},
        "u_common": {"dtype": np.float64, "dim": ["band", "pixel"], "attributes": {"units": "%", "err_corr": err_corr("systematic", "systematic")}},
    }
    ds = obsarray.create_ds(template, {"band": 2, "pixel": len(pix)})
    ds["radiance"].values = Lr
    # >>> SOLUTION
    ds["u_random"].values = 100 * np.sqrt(u_noise**2 + ASSUMED["u_flat"] ** 2)
    ds["u_band"].values[:] = 100 * np.sqrt(sK["u_differential"] ** 2 + u_session**2) / np.sqrt(2)
    ds["u_common"].values[:] = 100 * np.sqrt(sK["u_common"] ** 2 - sK["u_differential"] ** 2 / 4)
    # === STUB
    #| ds["u_random"].values = ...      # TODO: percent; noise and flat-field residual of each band and pixel
    #| ds["u_band"].values[:] = ...     # TODO: percent per band; from the differential mode of the gains and the session term
    #| ds["u_common"].values[:] = ...   # TODO: percent; the part of the gain uncertainty shared by both bands
    # <<< END
    E_in, E_out = depth_K, 1.0                    # the retrieval depends on the irradiances through their ratio only

    class FLDFunction(MeasurementFunction):
        def meas_function(self, radiance):
            return fld(radiance[0], radiance[1], E_in, E_out)

    fld_fn = FLDFunction(punpy.MCPropagation(20_000), xvariables=["radiance"], yvariable="fluorescence",
                         yunit="mW m-2 nm-1 sr-1", ydims=["pixel"])
    np.random.seed(115)                           # punpy draws from numpy's global generator
    ds_F = fld_fn.propagate_ds(ds)
    lib = {c: float(np.median(ds_F[f"u_{c}_fluorescence"])) for c in ("ran", "str", "sys")}
    # the from-scratch side of the comparison: the same budget with the uncertainty of the offsets left out, as in the digital table
    gains_only = np.diag([0.0, 1.0, 0.0, 1.0])
    b_gain = run_budget("irradiance", rK["S"], rK["n_frames"], dict(cK, V_line=gains_only @ cK["V_line"] @ gains_only), ASSUMED, depth=depth_K)
    vp, cp = b_gain["var_pix"], b_gain["cov_plot"]
    own = dict(ran=float(np.sqrt(np.median((vp["frame noise"] + vp["flat-field residual"])[pix]))),
               str=float(np.sqrt(np.median((vp["session differential"] + vp["calibration line"])[pix]))),
               sys=float(np.sqrt(np.median(vp["spectrometer scale"][pix]))))
    C_full = np.asarray(ds.unc["radiance"].total_err_cov_matrix())               # order: band 0 pixels, band 1 pixels
    Jm = np.hstack([np.full((1, len(pix)), E_out / (E_out - E_in) / len(pix)), np.full((1, len(pix)), -E_in / (E_out - E_in) / len(pix))])
    lib["plot_mean"] = float(np.sqrt(Jm @ C_full @ Jm.T)[0, 0])
    own["plot_mean"] = float(np.sqrt(sum(cp[n][0, 0] for n in ("frame noise", "flat-field residual", "session differential",
                                                               "calibration line", "spectrometer scale"))))
    results["punpy"] = dict(library=lib, scratch=own, n_pixels=int(len(pix)))
    print(f"{'':14s} {'random':>8s} {'structured':>11s} {'systematic':>11s} {'plot mean':>10s}")
    print(f"{'punpy':14s} {lib['ran']:8.4f} {lib['str']:11.4f} {lib['sys']:11.4f} {lib['plot_mean']:10.4f}")
    print(f"{'from scratch':14s} {own['ran']:8.4f} {own['str']:11.4f} {own['sys']:11.4f} {own['plot_mean']:10.4f}")

# %% [markdown]
# ## M5. The ranked budget
#
# Per effect: the standard uncertainty for a typical pixel (median over pixels) and a typical plot (median over plots), and its share of $u^2(F)$ (the mean over pixels, or plots, of its fraction of the variance). The effects are independent of one another by construction, so the shares add to one. Rank them, and name the three largest per pixel and per plot.
#
# Two budgets per route: **exercised** (only what the data at hand realise; on the stand-in this is the one that can be validated against the truth) and **full** (with the stated assumptions). On your own instrument there is only one budget, the full one: the instrument does not know which of its errors you have measured.
#
# The last column uses the `flight` entry of the effects table: the uncertainty of a plot mean over four flights, with terms that are independent between flights divided by $\sqrt 4$ and everything else left as it is.
#
# **Table 3** of the report is the full budget of each route; **Figure 5** shows it as bars, per pixel and per plot.

# %%
def summarise(b, n_flights=4):
    """Budget table of one run: per effect u for a typical pixel and plot, shares of the variance, ranking."""
    tot_pix, tot_plot = sum(b["var_pix"].values()), np.diag(b["C_plot"])
    rows = {}
    # >>> SOLUTION
    for name, v in b["var_pix"].items():
        vplot = np.diag(b["cov_plot"][name])
        rows[name] = dict(u_pixel=float(np.sqrt(np.median(v))), u_plot=float(np.sqrt(np.median(vplot))),
                          share_pixel=float(np.mean(v / tot_pix)), share_plot=float(np.mean(vplot / tot_plot)))
    top = lambda key: sorted(rows, key=lambda n: -rows[n][key])[:3]
    shrink = np.array([1 / n_flights if STRUCTURE[n][3] == "independent" else 1.0 for n in b["cov_plot"]])
    many = np.sqrt(np.median(sum(s * np.diag(c) for s, c in zip(shrink, b["cov_plot"].values()))))
    # === STUB
    #| raise NotImplementedError("TODO: fill rows[name] = dict(u_pixel, u_plot, share_pixel, share_plot); top(key) -> three names; many")
    # <<< END
    F_typ = float(np.median(b["F"]))
    return dict(effects=rows, F_median=F_typ, total_pixel=float(np.median(b["u_pix"])), total_plot=float(np.median(b["u_plot"])),
                top3_pixel=top("share_pixel"), top3_plot=top("share_plot"), total_plot_4_flights=float(many))


results["budget"] = {route: {k: summarise(b) for k, b in variants.items()} for route, variants in BUDGET.items()}
for route, variants in results["budget"].items():
    for k, s in variants.items():
        print(f"\n{route} route, {k} budget ({ROUTES[route]['flight']}, mean of {ROUTES[route]['n_frames']} frames); median F = {s['F_median']:.3f}")
        print(f"  {'effect':26s} {'u pixel':>8s} {'share':>7s} {'u plot':>8s} {'share':>7s}")
        for name in sorted(s["effects"], key=lambda n: -s["effects"][n]["share_plot"]):
            e = s["effects"][name]
            print(f"  {name:26s} {e['u_pixel']:8.4f} {100 * e['share_pixel']:6.1f}% {e['u_plot']:8.4f} {100 * e['share_plot']:6.1f}%")
        print(f"  {'total':26s} {s['total_pixel']:8.4f} {'':7s} {s['total_plot']:8.4f}"
              f"   = {100 * s['total_pixel'] / s['F_median']:.1f} % and {100 * s['total_plot'] / s['F_median']:.1f} % of F")
        print(f"  largest three per pixel: {s['top3_pixel']}")
        print(f"  largest three per plot:  {s['top3_plot']};  plot mean over 4 flights: {s['total_plot_4_flights']:.4f}")

if BUDGET:
    fig, axes = plt.subplots(1, len(BUDGET), figsize=(6 * len(BUDGET), 3.6), squeeze=False)
    for ax, (route, variants) in zip(axes[0], results["budget"].items()):
        names = sorted(variants["full"]["effects"], key=lambda n: variants["full"]["effects"][n]["share_plot"])
        y = np.arange(len(names))
        ax.barh(y + 0.2, [variants["full"]["effects"][n]["u_pixel"] for n in names], 0.4, label="per pixel")
        ax.barh(y - 0.2, [variants["full"]["effects"][n]["u_plot"] for n in names], 0.4, label="per plot")
        label = {e["name"]: e["name"] + {True: "", False: " (assumed)", "partly": " (partly assumed)"}[e["exercised"]] for e in EFFECTS}
        ax.set_yticks(y); ax.set_yticklabels([label[n] for n in names], fontsize=8); ax.set_xscale("log"); ax.set_xlim(1e-3, 2)
        ax.set_xlabel("standard uncertainty of F"); ax.set_title(f"{route} route, full budget", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** On the reference route the ranking per pixel and the ranking per plot differ. State the rule that turns one into the other, and say what it implies for how to spend effort, depending on whether the product is a map or a table of plot means.

# %% [markdown] solution
# **Answer.** Averaging over the $N$ pixels of a plot divides the variance of every effect that is independent between pixels by $N$ (here 256) and leaves the effects that are common or smoothly structured between pixels as they are. Per pixel, frame noise carries about four fifths of the variance and the flat-field residual most of the rest; per plot both have fallen to a few percent of the total, and the terms that no averaging touches decide: the time since the reference was seen, then the spectrometer's scale. For a map, effort goes into light and frames (exposure, number of frames, binning) and into the flat field. For plot means, more frames or pixels buy nothing: what helps is seeing the reference more often, and then the absolute scale of the radiance standard. The flight column says the same one level up: repeating the flight four times reduces the plot uncertainty only by the share of the terms that are new in each flight.

# %% [markdown]
# ## M6. Validation against a known truth
#
# Three tests, each at pixel level and at plot level.
#
# 1. **Truth map** (stand-in only): $z = (\hat F - F_\text{true})/u$ per pixel, coverage of $\pm 1.96\,u$; for the plot means, coverage and $\chi^2 = \mathbf r^\top C^{-1}\mathbf r$ with the full covariance $C$ of the plot means, which knows that the plots share errors.
# 2. **Null test** (any data with a reference): build the ratio map from the first half of the reference frames and retrieve $F$ on the mean of the second half. The truth is $F = 0$. This works on a real instrument, provided the reference does not fluoresce.
# 3. **The other route on the same frames** (when the reference flight also has an irradiance): the irradiance route applied to the reference flight, with one band depth for the whole frame. Against the truth on the stand-in; against the reference route on own data.
#
# On the stand-in the budget under test is the *exercised* one; on own data it is the full one. The cell also tests the stand-in's *full* budget against the truth, to show what such a test can and cannot say.
#
# **Acceptance.** Pixel coverage of the 95 % interval between 93 % and 97 %; for the plot means a $\chi^2$ with a $p$-value above 0.01; any failure explained and repaired, not tuned away.
#
# **Table 4** of the report collects these numbers; **Figure 6** shows the map of $z$ and the plot means of the null test.

# %%
TEST = "exercised" if STANDIN else "full"


def validate(F, truth, b):
    """Coverage and chi-square of a retrieved map against a truth map, per pixel and per plot."""
    # >>> SOLUTION
    z = (F - truth) / b["u_pix"]
    r = b["P"] @ (F - truth).ravel()
    z_plot = r / b["u_plot"]
    chi2 = float(r @ np.linalg.solve(b["C_plot"], r))
    k = int(np.sum(np.abs(z_plot) < 1.96))
    return dict(coverage_pixel=float(np.mean(np.abs(z) < 1.96)), z_sd_pixel=float(z.std()), bias=float((F - truth).mean()),
                rmse=float(np.sqrt(np.mean((F - truth) ** 2))), coverage_plot=k / len(r), plots_covered=k, n_plots=len(r),
                coverage_plot_interval=list(clopper_pearson(k, len(r))), chi2_plot=chi2, p_value=float(stats.chi2.sf(chi2, len(r))),
                z_plot_max=float(np.abs(z_plot).max()))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def report(label, v):
    print(f"{label}: pixel coverage {v['coverage_pixel']:.3f} (sd of z {v['z_sd_pixel']:.3f}), bias {v['bias']:+.4f}, rmse {v['rmse']:.3f};"
          f" plots {v['plots_covered']}/{v['n_plots']}, chi2 {v['chi2_plot']:.1f} on {v['n_plots']} (p = {v['p_value']:.2g})")


results["validation"] = {"budget_tested": TEST, "truth": {}, "truth_full_budget": {}, "null": {}, "other_route": {}}
for route, r in ROUTES.items():
    if r["truth"] is not None:
        v = validate(BUDGET[route][TEST]["F"], r["truth"], BUDGET[route][TEST])
        results["validation"]["truth"][route] = v
        report(f"truth map, {route:10s}, {TEST} budget", v)
        if TEST != "full":
            v = validate(BUDGET[route]["full"]["F"], r["truth"], BUDGET[route]["full"])
            results["validation"]["truth_full_budget"][route] = v
            report(f"truth map, {route:10s}, full budget     ", v)

if ref and len(ref["frames"]["in"]) >= 4:
    n_ref = len(ref["frames"]["in"])
    first = {cam: ref["frames"][cam][(slice(0, n_ref // 2),) + ROI] for cam in CAMS}
    second = {cam: ref["frames"][cam][(slice(n_ref // 2, n_ref),) + ROI].astype(float) for cam in CAMS}
    S_null = {cam: second[cam].mean(axis=0) - DARK[cam] for cam in CAMS}
    half = {}
    for rule in ("chi2", "nested"):
        refm_half = half[rule] = reference_for(CAL[TEST], first, rule)
        b_null = run_budget("reference", S_null, n_ref - n_ref // 2, ROUTES["reference"]["cal"][TEST], VARIANTS[TEST], refm=refm_half)
        v = validate(b_null["F"], np.zeros_like(b_null["F"]), b_null)
        v.update(degree=refm_half["degree"], chi2_of_fit=refm_half["chi2"][refm_half["degree"]],
                 u_pixel=float(np.median(b_null["u_pix"])), u_plot=float(np.median(b_null["u_plot"])))
        v.update(drop_to_next_degree=None)
        nxt = [d for d in DEGREES if d > v["degree"]]
        if nxt:                      # the statistic of the nested rule: drop of chi-square to the next degree, and its threshold
            c2, nt, npx = refm_half["chi2"], refm_half["n_terms"], S_null["in"].size
            v.update(drop_to_next_degree=float(c2[v["degree"]] * (npx - nt[v["degree"]]) - c2[nxt[0]] * (npx - nt[nxt[0]])),
                     drop_threshold=float(stats.chi2.ppf(0.999, nt[nxt[0]] - nt[v["degree"]])))
        results["validation"]["null"][rule] = v
        null_plots = dict(r=b_null["P"] @ b_null["F"].ravel(), u=b_null["u_plot"])          # for Figure 6: the rule named last
        print(f"null test, degree rule '{rule}': degree {v['degree']} (reduced chi-square of the fit {v['chi2_of_fit']:.3f});"
              f" pixel coverage {v['coverage_pixel']:.3f}; plots {v['plots_covered']}/{v['n_plots']},"
              f" chi2 {v['chi2_plot']:.1f} on {v['n_plots']} (p = {v['p_value']:.1e})")

    if half["chi2"]["degree"] != half["nested"]["degree"]:
        # what the lower-degree surface misses, measured against the higher-degree one
        lo, hi = (rho_map(h, h["coef"], h["alpha0"]["in"], h["alpha0"]["out"]) for h in (half["chi2"], half["nested"]))
        misfit, P_null = lo / hi - 1, plot_matrix(lo.shape)
        results["validation"]["null"]["misfit"] = dict(
            rms_pixel=float(np.sqrt(np.mean(misfit**2))), rms_plot=float(np.sqrt(np.mean((P_null @ misfit.ravel()) ** 2))),
            noise_pixel=float(np.median(half["chi2"]["u_rho"] / half["chi2"]["rho_raw"])))
        mf = results["validation"]["null"]["misfit"]
        print(f"  the two surfaces differ by {100 * mf['rms_pixel']:.3f} % of rho (rms over pixels), {100 * mf['rms_plot']:.3f} % (rms over plot means);"
              f" noise of the raw ratio per pixel {100 * mf['noise_pixel']:.2f} %, per plot mean {100 * mf['noise_pixel'] / PLOT:.3f} %")

# the irradiance route on the frames of the reference flight: one band depth for all pixels
if "reference" in ROUTES and flight_depth(FLIGHT_R) is not None:
    rR = ROUTES["reference"]
    b_other = run_budget("irradiance", rR["S"], rR["n_frames"], rR["cal"][TEST], VARIANTS[TEST], depth=flight_depth(FLIGHT_R))
    diff = b_other["F"] - BUDGET["reference"][TEST]["F"]
    o = dict(depth=flight_depth(FLIGHT_R), diff_median=float(np.median(diff)), diff_min=float(diff.min()), diff_max=float(diff.max()),
             u_pixel=float(np.median(b_other["u_pix"])), u_plot=float(np.median(b_other["u_plot"])))
    print(f"irradiance route on {FLIGHT_R} (one depth, {o['depth']:.3f}): minus the reference route, median {o['diff_median']:+.2f},"
          f" from {o['diff_min']:+.2f} to {o['diff_max']:+.2f}; stated u(F) per plot {o['u_plot']:.3f}")
    if rR["truth"] is not None:
        o["truth"] = validate(b_other["F"], rR["truth"], b_other)
        report(f"  against the truth, {TEST} budget", o["truth"])
    results["validation"]["other_route"] = o

if "reference" in BUDGET:
    b = BUDGET["reference"][TEST]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3))
    z_img = (b["F"] - ROUTES["reference"]["truth"]) / b["u_pix"] if ROUTES["reference"]["truth"] is not None else None
    for a, img, title in zip(ax, (b["F"], z_img), ("retrieved F, reference route", "z against the truth")):
        if img is not None:
            im = a.imshow(img); a.set_title(title, fontsize=10); plt.colorbar(im, ax=a, fraction=0.04)
    if results["validation"]["null"]:
        ax[2].errorbar(np.arange(len(null_plots["r"])), null_plots["r"], yerr=1.96 * null_plots["u"], fmt="o", ms=3, capsize=2)
        ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xlabel("plot"); ax[2].set_title("null test: plot means of F on the reference", fontsize=10)
    plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint 1.** With half of the reference frames, the degree rule of Week 1.7 and the nested rule choose different surfaces. Compare the two null tests. Which numbers show the problem, which hide it, and why?

# %% [markdown] solution
# **Answer.** With five frames the reduced chi-square of the degree-4 surface is 1.046, inside the tolerance of $1 + 3\sqrt{2/\nu} = 1.06$, so the rule of Week 1.7 accepts it. The per-pixel coverage of the null test is 94 %: nothing to see. At plot level the same retrieval fails outright: 13 of 20 plots covered and $\chi^2 = 63$ on 20, a $p$-value of $2 \times 10^{-6}$. The degree-4 surface misses a smooth part of the map, 0.06 % of $\rho$ (root mean square over pixels). Per pixel that is a quarter of the noise of the raw ratio (0.25 %), and it moves a reduced chi-square over 5000 pixels by only 5 %. Averaged over a plot the noise falls sixteen-fold, to 0.016 %, and the smooth misfit only to 0.03 %: now it is twice the noise. And it is not in the budget, because the covariance of the coefficients describes noise in a model assumed to be right (Week 1.9, section 7). The nested rule compares the drop of chi-square from degree 4 to 6, which is 306, with what thirteen idle coefficients would produce by chance, 34.5 at the 99.9 % level, and goes on to degree 6; from 6 to 8 the drop is 9 against a threshold of 41, and it stops. With degree 6 the null test passes at both levels (20 of 20 plots, $\chi^2 = 23.5$). Three lessons: a goodness-of-fit statistic dominated by noise cannot certify a smooth model; validation must be done at the scale at which the product is used; and a test with a known answer finds what no amount of propagation can, an effect that was never in the table. Note also what the null test is blind to: every error that scales with $F$ vanishes at $F = 0$.

# %% [markdown]
# **Checkpoint 2.** (i) On the stand-in the *full* budget passes the plot-level $\chi^2$ as comfortably as the exercised one, although five of its rows describe effects that the stand-in's flights do not contain. Which printed number does show that it overstates, and why is the $\chi^2$ silent? (ii) The irradiance route, applied to the frames of the reference flight with the band depth of the manifest, is wrong by several units of $F$ while stating an uncertainty of a few hundredths. Which effect is missing from its table, and would the row "band depth from a model" have covered it?

# %% [markdown] solution
# **Answer.** (i) The standard deviation of $z$ per pixel: 0.90 on the reference route and 0.24 on the irradiance route, where it should be 1; the pixel coverage is 97 % and 100 %. The plot-level $\chi^2$ is 18.3 and 17.7 on 20, unremarkable. The overstated rows that matter at plot level are common to all plots (time since the reference, band depth, session). In the covariance $C$ of the plot means such a term is $\sigma^2\mathbf a\mathbf a^\top$ with a smooth pattern $\mathbf a$; in $C^{-1}$ the direction $\mathbf a$ then has almost no weight, so $\chi^2 = \mathbf r^\top C^{-1}\mathbf r$ tests the remaining directions, the differences between plots, which a common term does not touch. Making a common term ten times larger can only remove from $\chi^2$ the part of the residual that lies along $\mathbf a$: one degree of freedom of twenty. The consequence is general: a single realisation says almost nothing about the size of a common term. One draw cannot show that a stated standard deviation is too large, and it shows that one is too small only when the error is several times the stated value, as in part (ii). A real test takes repetitions in which the term is drawn again: other flights, other sessions, another instrument. What one frame can test is the structure between pixels and plots, and the null test above shows that it does so sharply.
#
# (ii) The band depth differs from pixel to pixel because the filters shift with the angle of incidence (Week 1.7, section 5). The manifest's 0.400 holds on the optical axis, where the two routes agree to 0.03; towards the corners the depth seen by the pixels is up to 6 % lower and the irradiance route is low by up to 7.2, with a median of 4.3 against the reference route. Against the truth: bias $-4.0$, 5 % of the pixels covered, no plot. The row "band depth from a model" would not have covered it: it is one relative error of 1 % for the whole frame, common between pixels, while the missing effect is several percent and structured across the frame. This is the comparison the project asks for, with and without a reference in the scene, on the same frames: the reference does not merely shrink a row of the budget, it supplies a quantity (the depth per pixel) that the other route does not have.

# %% [markdown]
# ## M7. Sensitivity to the weakest assumption
#
# Take the assumed effect with the largest share of the plot-level variance on your main route. It has the most leverage and the least evidence. Vary its size by a factor of three in each direction and report what happens to $u(F)$ per plot and to the ranking.

# %%
MAIN = "reference" if "reference" in BUDGET else "irradiance"
KNOB = {"time since reference": "dt_max_min", "session differential": "tau_session", "flat-field residual": "u_flat",
        "band depth from a model": "u_depth_model", "path height": "u_height_m", "calibration line": "u_level"}
if BUDGET:
    full = results["budget"][MAIN]["full"]
    # >>> SOLUTION
    assumed_names = [e["name"] for e in EFFECTS if e["exercised"] is not True and e["name"] in full["effects"]]
    weakest = max(assumed_names, key=lambda n: full["effects"][n]["share_plot"])
    # === STUB
    #| weakest = ...      # TODO: the name of the assumed (or partly assumed) effect with the largest share of the plot-level variance
    # <<< END
    knob = KNOB[weakest]
    results["sensitivity"] = dict(route=MAIN, effect=weakest, parameter=knob, base=ASSUMED[knob], cases={})
    print(f"weakest assumption on the {MAIN} route: '{weakest}' (parameter {knob} = {ASSUMED[knob]})")
    for factor in (1 / 3, 1.0, 3.0):
        varied = dict(ASSUMED)
        varied[knob] = ASSUMED[knob] * factor
        calib = calibrate(varied["u_level"])
        kw = dict(refm=reference_for(calib)) if MAIN == "reference" else ROUTES[MAIN]["kwargs"]["full"]
        s = summarise(run_budget(MAIN, ROUTES[MAIN]["S"], ROUTES[MAIN]["n_frames"], at_exposure(calib, exposure_ratio(ROUTES[MAIN]["flight"])), varied, **kw))
        results["sensitivity"]["cases"][f"{factor:.3f}"] = dict(value=varied[knob], total_pixel=s["total_pixel"], total_plot=s["total_plot"],
                                                               share_plot=s["effects"][weakest]["share_plot"], top3_plot=s["top3_plot"])
        print(f"  x{factor:5.2f}: u(F) per pixel {s['total_pixel']:.4f}, per plot {s['total_plot']:.4f} ({100 * s['total_plot'] / s['F_median']:.1f} % of F);"
              f" share {100 * s['effects'][weakest]['share_plot']:.0f} %; top three {s['top3_plot']}")

# %% [markdown]
# **Checkpoint.** Write the sensitivity statement for the report in two sentences: what was assumed, on what evidence, and how far the conclusion moves.

# %% [markdown] solution
# **Answer (stand-in).** The budget assumes that every frame is within one minute of a look at the reference, with the ratio drifting at the 0.086 % per minute measured on the panel series; neither the interval nor the drift during a flight is exercised by the stand-in's flight data. If the interval is 20 seconds the plot-level uncertainty falls from 0.056 to 0.033 and the spectrometer scale becomes the largest term; at three minutes it rises to 0.145, thirteen percent of $F$, and that one term carries 96 % of the variance. The per-pixel uncertainty hardly moves (0.27 to 0.31), because it is noise-limited. The plot-level figure of the budget is therefore a statement about the flight plan as much as about the instrument.

# %% [markdown]
# ## The answer to the project's question
#
# One paragraph of the report's results is this cell: $u(F)$ per pixel and per plot on each route, as a value and as a share of $F$, with the three largest effects. Everything else in the report is the evidence for it.

# %%
results["headline"] = {}
for route, variants in results["budget"].items():
    f_ = variants["full"]
    results["headline"][route] = dict(flight=ROUTES[route]["flight"], n_frames=ROUTES[route]["n_frames"], F_median=f_["F_median"],
                                      u_pixel=f_["total_pixel"], u_plot=f_["total_plot"],
                                      rel_pixel=f_["total_pixel"] / f_["F_median"], rel_plot=f_["total_plot"] / f_["F_median"],
                                      top3_pixel=f_["top3_pixel"], top3_plot=f_["top3_plot"])
    h = results["headline"][route]
    print(f"{route} route ({h['flight']}, {h['n_frames']} frames, plots of {PLOT} x {PLOT} pixels), full budget:")
    print(f"  u(F) per pixel {h['u_pixel']:.3f} ({100 * h['rel_pixel']:.0f} % of F); largest: {', '.join(h['top3_pixel'])}")
    print(f"  u(F) per plot  {h['u_plot']:.3f} ({100 * h['rel_plot']:.1f} % of F); largest: {', '.join(h['top3_plot'])}")

# %% [markdown]
# **For your notes on your own instrument** (they become the limitations paragraph of the report).
# - Which rows of your effects table rest on your own measurements, which on a data sheet, and which on a number taken from this course? Mark each row A, B or "assumed".
# - Which effects of your instrument are not in the table at all? Go through the "What breaks" tables of Weeks 1.5 to 1.8 and give each entry one line: in the table, negligible with a reason, or missing.
# - Which of the validation tests could you run, and what is each of them blind to?
# - What is the one measurement that would shrink your plot-level uncertainty most, and what would it cost?

# %% [markdown] solution
# **Pointers.**
# - On the stand-in, four rows are measured (noise, calibration line without the level-to-level part, spectrometer scale from the manifest, reference map) and five are assumed. A first budget of a real instrument usually looks the same. That is not a defect as long as the report says which is which and the sensitivity analysis covers the assumed row with the largest share.
# - Candidates that this scaffold does not contain: non-linearity between the signal levels of calibration, reference and target (Week 1.5); dark level and dark current at the flight's exposure time and temperature; the reflectance slope of the target and the shape of its fluorescence spectrum between the bands (Week 1.7, Result 2); out-of-band leakage (Week 1.7, section 6); residual fluorescence or a spectral slope of the reference; sunlit fraction and the diffuse share (Week 1.8, section 6); the nominal path correction for fluorescence, which the stand-in does not need because its flights were generated without a path; registration between the two cameras and between reference and target; motion between frames that are averaged.
# - The truth map exists only for simulated data. The null test exists for any data with a reference, and is blind to every error that is proportional to $F$ (the whole common mode, the fluorescence path) and to every difference between the reference and vegetation (leakage, spectral slopes, shade). Repeated flights over the same plots test the terms that are independent between flights and nothing else. Agreement with a second instrument tests the sum, within that instrument's own budget.
# - With a reference in the scene the plot-level budget is led by the time since the reference was last seen, which a flight plan changes at no cost in hardware; then by the radiance standard. Without a reference, nothing competes with the band depth.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
