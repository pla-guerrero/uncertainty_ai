# %% [markdown]
# # Week 0 — The whole pipeline, once
#
# This notebook runs the case study end to end with the course library as a black box. Nothing is derived here. Every later week opens one of these boxes and rebuilds it from first principles.
#
# There are six questions, marked **Q1** to **Q6**. Write your answers in `answers.md` before Week 1.1 and leave them unrevised.

# %%
import numpy as np
import matplotlib.pyplot as plt

from uqcourse import data
from uqcourse.metrics import clopper_pearson, empirical_coverage
from uqcourse.propagate import budget, lpu, monte_carlo, shortest_interval
from uqcourse.simulator import Camera, Scene, fld, radiometric_coefficient

rng = np.random.default_rng(0)
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## 1. The scene
#
# A vegetated target under sunlight. Two narrow bands are observed: one inside the oxygen A absorption feature near 760 nm ("in"), one on the continuum next to it ("out"). Inside the feature the sun is dim, so the small fluorescence signal $F$ is a larger share of what the camera sees. With reflectance $r$ and fluorescence $F$ assumed equal in both bands,
#
# $$L_\text{in} = \frac{r\,E_\text{in}}{\pi} + F, \qquad L_\text{out} = \frac{r\,E_\text{out}}{\pi} + F .$$

# %%
scene = Scene()
L_in, L_out = scene.radiances()
print(f"irradiance   E_in = {scene.E_in:7.1f}   E_out = {scene.E_out:7.1f}   mW m-2 nm-1")
print(f"radiance     L_in = {L_in:7.3f}   L_out = {L_out:7.3f}   mW m-2 nm-1 sr-1")
print(f"fluorescence F    = {scene.F:7.3f}   ({100 * scene.F / L_in:.1f} % of L_in, {100 * scene.F / L_out:.1f} % of L_out)")

# %% [markdown]
# **Q1.** Fluorescence is about 2.4 % of the in-band radiance and 1 % of the out-of-band radiance. Before running anything else: if each radiance and each irradiance is known to 0.5 %, roughly how well do you expect to know $F$? Write a number.

# %% [markdown]
# ## 2. Two cameras
#
# Each camera turns radiance into digital numbers (DN). The model has a linear response, a dark level, photon shot noise and read noise.

# %%
cam_in = Camera(response=1.50e5, dark=100.0)
cam_out = Camera(response=1.45e5, dark=104.0)
t_exp = 0.002
shape = (64, 80)

frames_in = np.stack([cam_in.expose(L_in, t_exp, rng, shape) for _ in range(20)])
frames_out = np.stack([cam_out.expose(L_out, t_exp, rng, shape) for _ in range(20)])

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].hist(frames_in[0].ravel(), bins=60); ax[0].set_title("in-band frame, DN"); ax[0].set_xlabel("DN")
ax[1].plot(frames_in[:, 10, 10], "o-"); ax[1].set_title("one pixel over 20 frames"); ax[1].set_xlabel("frame")
plt.tight_layout(); plt.show()
print(f"in-band : mean {frames_in.mean():9.1f} DN, pixel noise {frames_in.std(axis=0).mean():6.1f} DN")
print(f"out-band: mean {frames_out.mean():9.1f} DN, pixel noise {frames_out.std(axis=0).mean():6.1f} DN")

# %% [markdown]
# **Q2.** The out-of-band frame is brighter and has more noise in DN. Is its signal-to-noise ratio higher or lower than the in-band frame's, and why?

# %% [markdown]
# ## 3. Calibration against a spectrometer
#
# Both cameras look at a calibration target whose radiance a spectrometer measures at the same time. The radiometric coefficient $c$ converts dark-corrected DN to radiance, $L = c\,(\mathrm{DN} - \mathrm{dark})$.
#
# The spectrometer is not perfect. Here its reading is off by an unknown factor with a standard uncertainty of 2 %, and **the same factor applies to both bands**, because it is one instrument.

# %%
L_cal = 150.0                                   # true radiance of the calibration target
u_rel_spec = 0.02
spec_error = 1.0 + u_rel_spec * rng.standard_normal()   # one draw, shared by both cameras
L_cal_measured = L_cal * spec_error

def calibrate(cam):
    frames = np.stack([cam.expose(L_cal, t_exp, rng, shape) for _ in range(20)])
    dark = np.stack([cam.expose(0.0, t_exp, rng, shape) for _ in range(10)]).mean()
    return radiometric_coefficient(frames.mean(), dark, L_cal_measured), dark

c_in, dark_in = calibrate(cam_in)
c_out, dark_out = calibrate(cam_out)
print(f"spectrometer read {L_cal_measured:.3f} for a true {L_cal:.1f}  (error {100 * (spec_error - 1):+.2f} %)")
print(f"c_in  = {c_in:.6e}   true {1 / (cam_in.response * t_exp):.6e}")
print(f"c_out = {c_out:.6e}   true {1 / (cam_out.response * t_exp):.6e}")

# %% [markdown]
# ## 4. Retrieval
#
# Solving the two radiance equations for $F$ gives the standard FLD retrieval
#
# $$F = \frac{E_\text{out} L_\text{in} - E_\text{in} L_\text{out}}{E_\text{out} - E_\text{in}} .$$

# %%
L_in_hat = c_in * (frames_in.mean() - dark_in)
L_out_hat = c_out * (frames_out.mean() - dark_out)
F_hat = fld(L_in_hat, L_out_hat, scene.E_in, scene.E_out)
print(f"L_in  = {L_in_hat:8.3f}  (true {L_in:8.3f}, error {100 * (L_in_hat / L_in - 1):+.2f} %)")
print(f"L_out = {L_out_hat:8.3f}  (true {L_out:8.3f}, error {100 * (L_out_hat / L_out - 1):+.2f} %)")
print(f"F     = {F_hat:8.3f}  (true {scene.F:8.3f}, error {100 * (F_hat / scene.F - 1):+.2f} %)")

# %% [markdown]
# **Q3.** Both radiances are off by about the spectrometer error, which can be a couple of percent. The error of the fluorescence is of the same order in percent, not fifty times larger. Why does a calibration error of that size not destroy a signal that is only 1–2 % of the radiance?

# %% [markdown]
# ## 5. An uncertainty for F
#
# Now attach an uncertainty. Take the four inputs $(L_\text{in}, L_\text{out}, E_\text{in}, E_\text{out})$, each with a relative standard uncertainty of 0.5 %, and propagate to $F$ under three assumptions about how their errors are related.

# %%
x = scene.inputs()
u = 0.005 * x
names = ["L_in", "L_out", "E_in", "E_out"]

def corr(rho_L, rho_E):
    R = np.eye(4)
    R[0, 1] = R[1, 0] = rho_L
    R[2, 3] = R[3, 2] = rho_E
    return R

scenarios = {"independent": corr(0, 0), "fully correlated": corr(1, 1), "correlation 0.95": corr(0.95, 0.95)}
for name, R in scenarios.items():
    F0, u_F, c = lpu(fld, x, u, R)
    samples = monte_carlo(fld, x, u, R, n=200_000, rng=rng)
    lo, hi = shortest_interval(samples)
    print(f"{name:18s}  u(F) = {u_F:6.4f}  ({100 * u_F / F0:5.1f} % of F)   Monte Carlo 95 % interval [{lo:6.3f}, {hi:6.3f}]")

print("\nper-input contributions |c_i| u_i (the same in all three scenarios):")
for row in budget(c, u, names):
    print(f"  {row['input']:6s} sensitivity {row['sensitivity']:+8.4f}   u {row['u']:7.4f}   contribution {row['contribution']:.4f}")

# %% [markdown]
# **Q4.** The same four input uncertainties give an uncertainty of $F$ anywhere between 0.5 % and about 70 %. Compare with your answer to Q1. What single piece of information decides where in that range a real instrument sits, and where would you get it from for your own cameras?

# %% [markdown]
# ## 6. Is the uncertainty right?
#
# An uncertainty is a claim that can be tested when the truth is known. Simulate many measurements with errors drawn from the "correlation 0.95" model, build the interval $\hat F \pm 1.96\,u(F)$ each time, and count how often it contains the true $F$. Then repeat with an analyst who wrongly assumes independence, and one who wrongly assumes full correlation.

# %%
def coverage(R_true, R_assumed, n_rep=4000):
    hits = 0
    errors = monte_carlo(lambda *a: np.stack(a), np.zeros(4), u, R_true, n=n_rep, rng=rng).T
    for e in errors:
        xm = x + e
        F_m, u_m, _ = lpu(fld, xm, 0.005 * xm, R_assumed)
        hits += abs(F_m - scene.F) <= 1.96 * u_m
    return hits, n_rep

for label, R_assumed in scenarios.items():
    k, n = coverage(scenarios["correlation 0.95"], R_assumed)
    lo, hi = clopper_pearson(k, n)
    print(f"analyst assumes {label:18s}: coverage {k / n:.3f}   (exact 95 % interval for the coverage: [{lo:.3f}, {hi:.3f}])")

# %% [markdown]
# **Q5.** One analyst's intervals contain the truth every time and another's almost never. Which is worse for a user of the data, and does your answer depend on what the data is used for?

# %% [markdown]
# ## 7. Your own data
#
# The loader reads `.tif` frames and a spectrometer spectrum through the manifest described in `uqcourse/data/README.md`. Without `UQCOURSE_DATA` it runs on a synthetic stand-in.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
levels = data.load_calibration()
print(f"\n{'camera':6s} {'level':12s} {'frames':>14s} {'dtype':>7s} {'mean DN':>10s} {'dark':>7s} {'L_ref':>8s} {'c':>12s}")
for lv in levels:
    net = lv.roi_means().mean() - lv.dark_level()
    print(f"{lv.camera:6s} {lv.level:12s} {str(lv.frames.shape):>14s} {lv.meta['dtype']:>7s} "
          f"{lv.roi_means().mean():10.1f} {lv.dark_level():7.1f} {lv.radiance_ref:8.3f} {lv.radiance_ref / net:12.5e}")

print("\nTIFF tags of the first file:")
for key, value in list(levels[0].meta["tags"].items())[:12]:
    print(f"  {key}: {value}")

# %%
ortho = data.load_orthomosaic()
frames = data.load_flight_frames(limit=1)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].imshow(frames["in"][0], cmap="gray"); ax[0].set_title("one in-band flight frame (DN)")
ax[1].imshow(ortho["in"][0], cmap="gray"); ax[1].set_title("in-band orthomosaic")
for a in ax:
    a.set_axis_off()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Q6.** Look at the coefficient $c$ across calibration levels for each camera. If the camera were perfectly linear and the dark level correct, $c$ would be the same at every level. Is it, within what you would expect from noise? On your own data, list what the loader could not tell you (exposure time, bit depth, whether frames are raw) and where that information lives.
#
# Log your hours for this week in `log/hours.csv`.
