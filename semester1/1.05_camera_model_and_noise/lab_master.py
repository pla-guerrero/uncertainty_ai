# %% [markdown]
# # Lab 1.5 — The photon-transfer curve
#
# **Practice, 5.5 h.** Part A (synthetic sensor with known truth): measure gain, read noise, fixed-pattern noise, dark current, linearity and drift from frames alone. Part B: the same analysis on your own calibration frames.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.5` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Sensor

rng = np.random.default_rng(15)
np.set_printoptions(precision=4, suppress=True)
results = {}

sensor = Sensor()            # the truth, which you will pretend not to know
L_TARGET = 100.0             # a steady, uniform target
EXPOSURES = np.array([0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]) / 1000.0   # seconds

def acquire(t, rng, n=2):
    """n frames of the target and n dark frames at exposure t."""
    return sensor.expose(L_TARGET, t, rng, n), sensor.expose(0.0, t, rng, n)

frames, darks = acquire(2.0e-3, rng)
fig, ax = plt.subplots(1, 3, figsize=(12, 3))
ax[0].imshow(frames[0], cmap="gray"); ax[0].set_title("one frame")
ax[1].imshow(frames[0] - frames[1], cmap="gray"); ax[1].set_title("difference of two frames")
ax[2].imshow(frames.mean(axis=0) - darks.mean(axis=0), cmap="gray"); ax[2].set_title("mean of two, dark-subtracted")
for a in ax:
    a.set_axis_off()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## A1. Signal and temporal variance from a frame pair
#
# From two frames `a`, `b` of the target and two dark frames `da`, `db` at the same exposure, return
# - the mean signal above dark, in DN;
# - the **temporal** variance of one frame, estimated as half the variance of the difference `a - b` over the pixels.
#
# The difference removes everything that is the same in both frames: the scene, the pixel-to-pixel response pattern, the offset pattern.

# %%
def pair_stats(a, b, da, db):
    # >>> SOLUTION
    signal = 0.5 * (a.mean() + b.mean()) - 0.5 * (da.mean() + db.mean())
    var_t = (a - b).var(ddof=1) / 2
    return float(signal), float(var_t)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

series = []
for t in EXPOSURES:
    f, d = acquire(t, rng)
    series.append(dict(t=t, frames=f, darks=d, stats=pair_stats(f[0], f[1], d[0], d[1])))
signal = np.array([s["stats"][0] for s in series])
var_t = np.array([s["stats"][1] for s in series])
for t, s_, v in zip(EXPOSURES, signal, var_t):
    print(f"t = {1000 * t:4.1f} ms   signal {s_:9.1f} DN   temporal variance {v:9.1f} DN^2")

# %% [markdown]
# ## A2. Fit the photon-transfer curve
#
# Theory: $\sigma_t^2 = K\,S + \sigma_0^2$, with $K$ the gain in DN per electron and $\sigma_0^2$ the variance at zero signal.
#
# The variance estimates are not equally good. A sample variance from $n$ values has standard deviation $\sigma^2\sqrt{2/(n-1)}$, so the absolute error grows with the signal. Implement a **weighted** straight-line fit that returns the coefficients and their covariance matrix:
#
# $$\hat\beta = (X^\top W X)^{-1} X^\top W y, \qquad \mathrm{Cov}(\hat\beta) = (X^\top W X)^{-1}, \qquad W = \mathrm{diag}(1/u_i^2) .$$

# %%
def weighted_line(x, y, u):
    """Fit y = slope * x + intercept with standard uncertainties u on y. Return (slope, intercept, cov 2x2)."""
    # >>> SOLUTION
    X = np.column_stack([x, np.ones_like(x)])
    W = 1.0 / np.asarray(u) ** 2
    cov = np.linalg.inv(X.T @ (W[:, None] * X))
    beta = cov @ (X.T @ (W * y))
    return float(beta[0]), float(beta[1]), cov
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

n_pix = sensor.shape[0] * sensor.shape[1]
u_var = var_t * np.sqrt(2 / (n_pix - 1))
low = signal < 20_000                     # stay where the response is linear

K_low, i_low, cov_low = weighted_line(signal[low], var_t[low], u_var[low])
K_full, i_full, cov_full = weighted_line(signal, var_t, u_var)
K_ols = float(np.polyfit(signal[low], var_t[low], 1)[0])
results["ptc"] = dict(K_low=K_low, u_K_low=float(np.sqrt(cov_low[0, 0])), K_full=K_full, K_ols_low=K_ols,
                      intercept_low=i_low, u_intercept_low=float(np.sqrt(cov_low[1, 1])))
print(f"weighted fit, signal < 20000 DN: K = {K_low:.4f} +- {np.sqrt(cov_low[0, 0]):.4f} DN/e-   (truth {sensor.gain})")
print(f"weighted fit, full range:        K = {K_full:.4f}")
print(f"unweighted fit, low range:       K = {K_ols:.4f}")
print(f"intercept (low range): {i_low:.1f} +- {np.sqrt(cov_low[1, 1]):.1f} DN^2   (truth {sensor.read_noise**2 + 1 / 12:.1f})")

plt.figure(figsize=(5.5, 3.6))
plt.errorbar(signal, var_t, yerr=2 * u_var, fmt="o", ms=3, label="measured")
xs = np.linspace(0, signal.max(), 50)
plt.plot(xs, K_low * xs + i_low, label="fit to signal < 20000")
plt.xlabel("signal above dark (DN)"); plt.ylabel("temporal variance (DN$^2$)"); plt.legend(); plt.show()

# %% [markdown]
# **Read noise from the dark frames.** The intercept is an extrapolation and poorly determined. The dark frames measure it directly: half the variance of the difference of two dark frames, at the shortest exposure.

# %%
# >>> SOLUTION
d = series[0]["darks"]
var_dark = float((d[0] - d[1]).var(ddof=1) / 2)
read_noise_est = float(np.sqrt(var_dark - 1 / 12))
# === STUB
#| var_dark = ...         # TODO
#| read_noise_est = ...   # TODO: remove the digitisation variance of 1/12 DN^2
# <<< END
results["read_noise"] = read_noise_est
print(f"dark temporal variance {var_dark:.2f} DN^2  ->  read noise {read_noise_est:.2f} DN   (truth {sensor.read_noise})")
print(f"in electrons: {read_noise_est / K_low:.1f} e-   full well: {sensor.full_well / K_low:.0f} e-")

# %% [markdown]
# **Stop and explain.** The full-range fit gives a smaller $K$ than the low-range fit. The sensor's gain did not change. What bends the curve, and in which direction would saturation bend it?

# %% [markdown] solution
# **Answer.** The response compresses towards full well: the output is $S(1 - aS/S_\text{fw})$, so a fluctuation of the input produces a smaller fluctuation of the output, by the local slope $1 - 2aS/S_\text{fw}$. The variance is reduced by the square of that slope while the mean is reduced only by $1 - aS/S_\text{fw}$, so the curve falls below the straight line at high signal. Saturation is the extreme case: pixels pinned at full well have no variance, so the curve turns over and drops to zero. Both bias a straight-line fit low, which is why the gain is fitted in the linear range.

# %% [markdown]
# ## A3. What a single frame would have told you
#
# Skip the differencing: take the **spatial** variance of one dark-subtracted frame as the noise. Fit the same line. Then use the difference between spatial and temporal variance to estimate the fixed-pattern noise: at high signal it is dominated by $(p\,S)^2$ with $p$ the relative pixel response non-uniformity (PRNU).

# %%
# >>> SOLUTION
var_s = np.array([(s["frames"][0] - s["darks"].mean(axis=0)).var(ddof=1) for s in series])
K_single = float(np.polyfit(signal[low], var_s[low], 1)[0])
# the pair mean has temporal variance var_t / 2 (plus dark-mean noise var_dark / 2); the rest is fixed pattern
var_fp = np.array([(s["frames"].mean(axis=0) - s["darks"].mean(axis=0)).var(ddof=1) for s in series]) - var_t / 2 - var_dark / 2
prnu_est = float(np.sqrt(np.polyfit(signal[low] ** 2, var_fp[low], 1)[0]))
# === STUB
#| var_s = ...      # TODO: spatial variance of frame 0 minus the mean dark frame, per exposure
#| K_single = ...   # TODO: slope of var_s against signal in the low range
#| prnu_est = ...   # TODO: fixed-pattern variance ~ (p S)^2 + const; fit against S^2
# <<< END
results["fixed_pattern"] = dict(K_single_frame=K_single, prnu=prnu_est)
print(f"'gain' from single-frame spatial variance: {K_single:.3f}   (truth {sensor.gain})")
print(f"PRNU estimate: {100 * prnu_est:.2f} %   (truth {100 * sensor.prnu:.2f} %)")

plt.figure(figsize=(5.5, 3.6))
plt.loglog(signal, np.sqrt(var_s), "o-", label="one frame, spatial")
plt.loglog(signal, np.sqrt(var_t), "o-", label="temporal (pair difference)")
plt.loglog(signal, np.sqrt(np.clip(var_fp, 1e-9, None)), "o-", label="fixed pattern")
plt.xlabel("signal above dark (DN)"); plt.ylabel("noise (DN)"); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** On the log–log plot, the temporal noise has slope $\tfrac12$ and the fixed pattern has slope 1. At what signal do they cross, and what does that mean for averaging many frames of a bright target?

# %% [markdown] solution
# **Answer.** They cross where $K S = (pS)^2$, at $S = K/p^2 = 0.5/10^{-4} = 5000$ DN. Above that, a single pixel's error is dominated by its response non-uniformity, which is the same in every frame: averaging frames reduces the temporal part and leaves the fixed pattern untouched. The signal-to-noise ratio of an uncorrected pixel saturates at $1/p = 100$ however many frames are averaged. Only a flat-field correction, whose own uncertainty then enters the budget, gets past it.

# %% [markdown]
# ## A4. Dark current and linearity
#
# - Fit the mean dark level against exposure time: the slope is the dark current in DN/s, the intercept the offset.
# - Fit the signal against exposure time using only exposures up to 1 ms, extrapolate to the longest exposure, and report the relative deviation of the measured signal there.

# %%
# >>> SOLUTION
dark_mean = np.array([s["darks"].mean() for s in series])
dark_rate, offset_est = (float(v) for v in np.polyfit(EXPOSURES, dark_mean, 1))
short = EXPOSURES <= 1.0e-3
rate = float(np.polyfit(EXPOSURES[short], signal[short], 1)[0])
# through the origin would be stricter; the intercept is negligible here
pred = np.polyval(np.polyfit(EXPOSURES[short], signal[short], 1), EXPOSURES[-1])
nonlin_at_max = float(signal[-1] / pred - 1)
# === STUB
#| dark_rate, offset_est = ...   # TODO
#| nonlin_at_max = ...           # TODO: measured / extrapolated - 1 at the longest exposure
# <<< END
results["dark"] = dict(rate=dark_rate, offset=offset_est)
results["nonlinearity_at_max"] = nonlin_at_max
print(f"dark current {dark_rate:.0f} DN/s (truth {sensor.dark_rate:.0f});  offset {offset_est:.2f} DN (truth {sensor.offset})")
print(f"deviation from linearity at {1000 * EXPOSURES[-1]:.1f} ms: {100 * nonlin_at_max:+.2f} %")

# %% [markdown]
# ## A5. How long is it worth averaging? The Allan variance
#
# A long series of frame means of a "steady" target: white noise plus a slow linear drift of the source. Averaging $m$ frames reduces the white part as $1/m$ but lets the drift in.
#
# Implement the Allan variance at block size $m$: average the series in consecutive blocks of $m$, then take half the mean squared difference of successive block means. Find the block size that minimises it.

# %%
SIGMA_W, DRIFT = 4.0, 0.01                         # DN per frame; DN per frame of drift
y = 2000.0 + SIGMA_W * rng.standard_normal(4096) + DRIFT * np.arange(4096)

def allan_variance(y, m):
    # >>> SOLUTION
    n_blocks = len(y) // m
    means = y[: n_blocks * m].reshape(n_blocks, m).mean(axis=1)
    return float(0.5 * np.mean(np.diff(means) ** 2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ms = 2 ** np.arange(0, 10)
av = np.array([allan_variance(y, int(m)) for m in ms])
theory = SIGMA_W**2 / ms + 0.5 * (DRIFT * ms) ** 2
m_best = int(ms[np.argmin(av)])
results["allan"] = dict(m_best=m_best, av_1=float(av[0]), m_theory=float((SIGMA_W**2 / DRIFT**2) ** (1 / 3)))
print(f"Allan variance at m = 1: {av[0]:.2f} (white-noise variance {SIGMA_W**2});  minimum at m = {m_best}"
      f"  (theory {(SIGMA_W**2 / DRIFT**2) ** (1 / 3):.0f})")
plt.figure(figsize=(5.5, 3.6))
plt.loglog(ms, np.sqrt(av), "o-", label="measured")
plt.loglog(ms, np.sqrt(theory), "--", label=r"$\sigma^2/m + (r m)^2/2$")
plt.xlabel("frames averaged, m"); plt.ylabel("Allan deviation (DN)"); plt.legend(); plt.show()

# %% [markdown]
# ## Part B — Your own frames
#
# **Own data, about 1.5 h.** Three questions about your files, then the photon-transfer analysis.
#
# **B1. Are the frames raw?** Everything in this lab assumes raw digital numbers. A dark subtraction, flat-field, resampling or compression applied by the camera software changes the noise statistics. The cell below gives three quick indications; none is proof.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
levels = data.load_calibration()

def describe(frames):
    integer = bool(np.all(frames == np.round(frames)))
    top = float(frames.max())
    return dict(integer_valued=integer, max=top, bits_needed=int(np.ceil(np.log2(top + 1))),
                distinct_values=int(len(np.unique(frames[0]))))

info = describe(levels[-1].frames)
print(levels[-1].camera, levels[-1].level, info, "dtype", levels[-1].meta["dtype"])
print("integer-valued frames with many distinct values and a dtype wider than the bits needed suggest raw data;")
print("non-integer values mean some processing has been applied.")

# %% [markdown]
# **B2. Photon transfer from the calibration levels.** Each calibration level is a signal level. Use the first two frames and the first two dark frames of each level with `pair_stats`, per camera, and fit the gain. With only a few levels the fit is crude; its uncertainty says how crude.

# %%
def ptc_from_levels(levels, camera):
    """Return (signal array, temporal-variance array, n_pixels) over the calibration levels of one camera."""
    # >>> SOLUTION
    sig, var = [], []
    for lv in levels:
        if lv.camera != camera or lv.dark is None or len(lv.frames) < 2:
            continue
        s_, v_ = pair_stats(lv.frames[0], lv.frames[1], lv.dark[0], lv.dark[1])
        sig.append(s_); var.append(v_)
    return np.array(sig), np.array(var), lv.frames[0].size
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["own"] = dict(standin=data.using_standin(), raw_check=info, K_levels={}, K_series={})
for cam in sorted({lv.camera for lv in levels}):
    sig, var, n = ptc_from_levels(levels, cam)
    if len(sig) >= 2:
        K_c, i_c, cov_c = weighted_line(sig, var, var * np.sqrt(2 / (n - 1)))
        results["own"]["K_levels"][cam] = [K_c, float(np.sqrt(cov_c[0, 0]))]
        print(f"camera {cam}: K = {K_c:.4f} +- {np.sqrt(cov_c[0, 0]):.4f} DN/e- from {len(sig)} levels")

# %% [markdown]
# **B3. Photon transfer from an exposure series, if you have one.** Add an `exposure_series` entry to your `dataset.yaml` (see the stand-in's manifest for the format) if your calibration sessions include several exposure times of a steady target with dark frames. Otherwise this cell does nothing on your data.

# %%
own_series = data.load_exposure_series()
for cam in sorted({s["camera"] for s in own_series}):
    rows = [s for s in own_series if s["camera"] == cam and s["dark"] is not None]
    st = np.array([pair_stats(s["frames"][0], s["frames"][1], s["dark"][0], s["dark"][1]) for s in rows])
    keep = st[:, 0] < 0.3 * st[:, 0].max() if len(st) > 4 else np.ones(len(st), bool)
    n = rows[0]["frames"][0].size
    K_c, i_c, cov_c = weighted_line(st[keep, 0], st[keep, 1], st[keep, 1] * np.sqrt(2 / (n - 1)))
    results["own"]["K_series"][cam] = [K_c, float(np.sqrt(cov_c[0, 0]))]
    print(f"camera {cam}: K = {K_c:.4f} +- {np.sqrt(cov_c[0, 0]):.4f} DN/e- from {int(keep.sum())} exposures in the linear range")
if not own_series:
    print("no exposure series in this data set")

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`):
# - Do the two cameras have the same gain? Should they?
# - Is the gain you found consistent with the sensor's data sheet (full-well capacity divided by the digital range)?
# - Plot the region-of-interest mean of a long frame series against frame number and compute its Allan deviation. Is there a drift, and how many frames is it worth averaging?
# - If your frames are not raw, which step was applied, and can you get the raw ones?

# %% [markdown] solution
# **Pointers.** Two cameras of the same model usually have gains within a few percent; a large difference suggests different settings (analogue gain, bit depth, binning). A gain far from full well over digital range suggests that the frames are not raw or that a digital gain is applied. On the stand-in the calibration-level fit is rough (three levels, frames written without rounding) while the exposure series recovers 0.5 DN per electron to about one percent.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
