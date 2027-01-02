# %% [markdown]
# # Lab 4.14 — From a map with uncertainty to a decision, and a datasheet that permits it
#
# **Practice, 6 h.** Part A: the abstention interval under an explicit cost table, what a wrong probability costs, and what one more measurement is worth. Part B (own data or stand-in): an uncertainty datasheet for a retrieved fluorescence map, encoded with `obsarray`, and the decision *irrigate, leave, or measure again* taken from it.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.14` marks it.
#
# **All costs in this lab are invented.** They are in arbitrary units per plot. So is the rule "low fluorescence means water stress, and irrigation repairs it": it stands in for an agronomic model that this course does not have.

# %%
import tempfile
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy import stats
from scipy.special import expit, logit

from uqcourse import data
from uqcourse.labs import save_results

warnings.filterwarnings("ignore")          # obsarray and xarray are noisy about future changes
rng = np.random.default_rng(414)
np.set_printoptions(precision=4, suppress=True)
results = {}

# INVENTED costs, arbitrary units per plot. Each is the excess over the right action.
C_FN = 100.0     # a stressed plot is left alone
C_FP = 30.0      # a healthy plot is irrigated
C_D = 8.0        # the decision is deferred: somebody looks at the plot

# %% [markdown]
# ## A1. The abstention interval
#
# A plot is stressed with probability $\eta$. Expected costs: irrigate $(1 - \eta)\,c_\text{FP}$; leave $\eta\,c_\text{FN}$; defer $c_D + \eta\,\beta\,c_\text{FN} + (1 - \eta)\,\alpha\,c_\text{FP}$, where the inspector who takes over calls a healthy plot stressed with probability $\alpha$ and a stressed plot healthy with probability $\beta$.
#
# 1. Implement the three costs and the closed-form interval of $\eta$ on which deferring is cheapest (notes, Result 1). Return `(t, t)` with $t = c_\text{FP}/(c_\text{FP} + c_\text{FN})$ if it is empty.
# 2. The check compares it with a brute-force search on a grid.

# %%
def action_costs(eta, c_fn=C_FN, c_fp=C_FP, c_d=C_D, alpha=0.0, beta=0.0):
    """Expected cost of (irrigate, leave, defer) for each eta; shape (3, n)."""
    eta = np.asarray(eta, float)
    # >>> SOLUTION
    return np.stack([(1 - eta) * c_fp, eta * c_fn, c_d + eta * beta * c_fn + (1 - eta) * alpha * c_fp])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def defer_interval(c_fn=C_FN, c_fp=C_FP, c_d=C_D, alpha=0.0, beta=0.0):
    """Interval (lo, hi) of eta on which deferring is the cheapest action; (t, t) if there is none."""
    # >>> SOLUTION
    lo = (c_d + alpha * c_fp) / ((1 - beta) * c_fn + alpha * c_fp)
    hi = 1 - (c_d + beta * c_fn) / ((1 - alpha) * c_fp + beta * c_fn)
    t = c_fp / (c_fp + c_fn)
    return (lo, hi) if lo < hi else (t, t)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

grid = np.linspace(0, 1, 100_001)
results["a1"] = {}
for name, kw in (("perfect", {}), ("fallible", dict(alpha=0.1, beta=0.1)), ("dear", dict(c_d=25.0))):
    lo, hi = defer_interval(**kw)
    best = np.argmin(action_costs(grid, **kw), axis=0)
    d = grid[best == 2]
    brute = [float(d.min()), float(d.max())] if len(d) else None
    results["a1"][name] = dict(lo=float(lo), hi=float(hi), brute=brute)
    print(f"{name:9s} inspector: defer for eta in ({lo:.4f}, {hi:.4f}); brute force {brute}")

# a population of plots with known probabilities: eta ~ Beta(1, 2), an assumption
eta = rng.beta(1.0, 2.0, 400_000)
T_ACT = C_FP / (C_FP + C_FN)
cost = action_costs(eta)
pop = dict(irrigate_all=cost[0].mean(), leave_all=cost[1].mean(),
           half=np.where(eta > 0.5, cost[0], cost[1]).mean(),
           # >>> SOLUTION
           bayes=np.where(eta > T_ACT, cost[0], cost[1]).mean(),
           defer=cost.min(axis=0).mean(),
           # === STUB
           #| bayes=...,   # TODO: irrigate where eta exceeds the cost ratio T_ACT, otherwise leave
           #| defer=...,   # TODO: the cheapest of the three actions, plot by plot
           # <<< END
           defer_fallible=action_costs(eta, alpha=0.1, beta=0.1).min(axis=0).mean(),
           share_deferred=np.mean(np.argmin(cost, axis=0) == 2))
results["a1"]["population"] = {k: float(v) for k, v in pop.items()}
print({k: round(float(v), 3) for k, v in pop.items()})

# %% [markdown]
# **Stop and explain.** The interval for deferring is not centred on $\eta = \tfrac12$. Which question does "abstain when the two classes are about equally likely" answer, and why is it the wrong one here? Why does a fallible inspector shrink the interval from both sides?

# %% [markdown] solution
# **Answer.** "About equally likely" is the centre of the interval when both errors cost the same (Chow's setting). Here a missed plot costs more than three times an unneeded irrigation, so the two cheap-to-choose actions tie at $\eta = 0.23$, and the region where neither is good lies around that tie, from 0.08 to 0.73. At $\eta = 0.75$ the answer "stressed" is wrong in a quarter of the cases, and irrigating is still cheaper than looking. An inspector who errs adds an expected cost of his own to the price of deferring. At the lower end that is mainly the false alarms, at the upper end the misses, and both ends move inwards.

# %% [markdown]
# ## A2. What a wrong probability costs
#
# Stated probabilities $p$ are obtained from the true $\eta$ by a distortion that keeps the order: $\operatorname{logit}p = T\operatorname{logit}\eta + b$. $T = 2$: overconfident; $T = \tfrac12$: underconfident; $b = -1$: biased towards "healthy". The action is chosen as if $p$ were right; the cost is paid at $\eta$.
#
# 1. Implement the **regret**, the mean paid cost minus the mean cost of acting on $\eta$, for the three actions of A1 (perfect inspector).
# 2. Compare with the bound $(c_\text{FN} + c_\text{FP})\,\mathbb E\lvert p - \eta\rvert$ of Result 2.
# 3. Without the option to defer, and with $c_\text{FN} + c_\text{FP} = 1$, average the regret over cost ratios $t$ uniform on $(0, 1)$. The notes claim $\tfrac12\mathbb E(p - \eta)^2$.

# %%
def regret(p, eta, **kw):
    """Mean excess cost of choosing the action with p when the truth is eta."""
    # >>> SOLUTION
    chosen = np.argmin(action_costs(p, **kw), axis=0)
    paid = action_costs(eta, **kw)
    return float(np.mean(paid[chosen, np.arange(len(eta))] - paid.min(axis=0)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"] = {}
ts = (np.arange(200) + 0.5) / 200
sub = slice(0, 50_000)
print(f"{'distortion':>16s} {'believed':>9s} {'paid':>7s} {'regret':>7s} {'bound':>7s} {'mean over t':>12s} {'half sq.':>9s}")
for name, (T, b) in dict(overconfident=(2.0, 0.0), underconfident=(0.5, 0.0), biased=(1.0, -1.0)).items():
    p = expit(T * logit(eta) + b)
    reg = regret(p, eta)
    believed = float(action_costs(p).min(axis=0).mean())
    avg_t = float(np.mean([regret(p[sub], eta[sub], c_fn=1 - t, c_fp=t, c_d=9.0) for t in ts]))   # c_d = 9: never defer
    row = dict(regret=reg, believed=believed, paid=float(cost.min(axis=0).mean() + reg),
               bound=float((C_FN + C_FP) * np.mean(np.abs(p - eta))),
               avg_over_t=avg_t, half_sq=float(0.5 * np.mean((p[sub] - eta[sub]) ** 2)))
    results["a2"][name] = row
    print(f"{name:>16s} {believed:9.2f} {row['paid']:7.2f} {reg:7.3f} {row['bound']:7.2f} {avg_t:12.5f} {row['half_sq']:9.5f}")

# the regression counterpart: squared error, abstention at price C2, stated sd = KAPPA * true sd
C2, KAPPA = 0.09, 0.5
var = np.exp(rng.normal(np.log(0.09), 0.8, 400_000))        # true error variances, an assumption
# >>> SOLUTION
answered = KAPPA**2 * var <= C2
reg_row = dict(optimal=float(np.minimum(var, C2).mean()), believed=float(np.minimum(KAPPA**2 * var, C2).mean()),
               paid=float(np.where(answered, var, C2).mean()), no_option=float(var.mean()), answered=float(answered.mean()))
# === STUB
#| answered = ...   # TODO: which cases does the rule answer when it uses the stated variance?
#| reg_row = dict(optimal=..., believed=..., paid=..., no_option=float(var.mean()), answered=float(answered.mean()))   # TODO: mean costs
# <<< END
results["a2"]["regression"] = reg_row
print("regression:", {k: round(v, 4) for k, v in reg_row.items()})

# %% [markdown]
# **Stop and explain.** (i) The regret is far below the bound. Which cases contribute nothing? (ii) Compare "believed" with "paid" for the overconfident forecast: which of the two numbers would appear in a report, and who finds out? (iii) In the regression example, was it worth having the abstention option at all with these stated uncertainties?

# %% [markdown] solution
# **Answer.** (i) Every case whose stated and true probability lead to the same action: a wrong number that does not change the decision costs nothing. The bound is an equality only if every error straddles a boundary in the least favourable way. (ii) The believed cost is computed from $p$ alone and is the one a report would contain. For the overconfident forecast it is well below the cost paid, and the difference shows only when outcomes are collected and compared, that is in a calibration check. The regret is about half of that difference; the rest is not a worse decision but a wrong account of a cost that was there anyway. The underconfident forecast errs the other way: it pays a little less than it believes. (iii) Only in part: with standard deviations stated at half their size the rule withholds 4 % of the cases and realises a third of the saving that the option offers with honest ones (0.106 against 0.124 without the option and 0.071 at best).

# %% [markdown]
# ## A3. What one more measurement is worth
#
# The fluorescence of a plot is $F \sim \mathcal N(m, \sigma^2)$ after the first flight. A second measurement will move the mean to $m' \sim \mathcal N(m, \tilde\sigma^2)$, where $\tilde\sigma^2$ is the **drop in variance** it brings (notes, Result 3).
#
# 1. *Linear loss.* Leaving the plot costs $b\,(F_0 - F)$ more than irrigating. Implement $\mathrm{EVSI} = b\,\tilde\sigma\,\Psi(\lvert m - F_0\rvert/\tilde\sigma)$, $\Psi(u) = \phi(u) - u\,\Phi(-u)$, and check by simulation.
# 2. *Cost table.* Stressed means $F < F_0$. Implement the EVSI for the costs $c_\text{FN}$, $c_\text{FP}$ by integrating $\min(\eta' c_\text{FN}, (1 - \eta')c_\text{FP})$ over $m'$.
# 3. *What is redrawn.* The variance has a part $\sigma_r^2$ that a new flight redraws (noise, drift of the light) and a part $\sigma_c^2$ that it repeats (calibration, band depth). Compare the value of a second flight as believed by someone who treats all errors as new, its actual value, and the value of a look at a reference panel that determines the shared part with uncertainty $s$.

# %%
def evsi_linear(m, f0, b, sd_tilde):
    # >>> SOLUTION
    u = np.abs(m - f0) / sd_tilde
    return b * sd_tilde * (stats.norm.pdf(u) - u * stats.norm.sf(u))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

Z = np.linspace(-8, 8, 4001)
WZ = stats.norm.pdf(Z) * (Z[1] - Z[0])

def cost_after(m, f0, sd, sd_tilde, c_fn=C_FN, c_fp=C_FP):
    """Expected cost of the better action after a measurement that lowers the variance by sd_tilde^2."""
    # >>> SOLUTION
    sd_after = np.sqrt(sd**2 - sd_tilde**2)
    eta_after = stats.norm.cdf((f0 - m - sd_tilde * Z) / sd_after)
    return float(np.sum(WZ * np.minimum(eta_after * c_fn, (1 - eta_after) * c_fp)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cost_now(m, f0, sd, c_fn=C_FN, c_fp=C_FP):
    e = stats.norm.cdf((f0 - m) / sd)
    return float(np.minimum(e * c_fn, (1 - e) * c_fp))

M, F0A, SR, SC, S_PANEL = 1.4, 1.1, 0.12, 0.24, 0.06
SD = np.hypot(SR, SC)
# >>> SOLUTION
drops = dict(flight_believed=SD / np.sqrt(2),                       # all errors redrawn: variance sd^2 -> sd^2 / 2
             flight_actual=SR / np.sqrt(2),                         # only the redrawn part is halved
             panel=SC**2 / np.hypot(SC, S_PANEL))                   # shared part: normal update with noise S_PANEL
# === STUB
#| drops = dict(flight_believed=..., flight_actual=..., panel=...)   # TODO: sd_tilde of each, from the drop in variance
# <<< END
results["a3"] = dict(sd=float(SD), now=cost_now(M, F0A, SD), drops={k: float(v) for k, v in drops.items()}, evsi={}, linear={})
print(f"cost of acting now: {results['a3']['now']:.3f}")
n_mc = 1_000_000
F_mc = M + SD * rng.standard_normal(n_mc)
for name, sdt in drops.items():
    ev = cost_now(M, F0A, SD) - cost_after(M, F0A, SD, sdt)
    # simulation of the same: draw m' jointly with F (correlation sdt / SD), act on m', pay at F
    m1 = M + sdt**2 / SD**2 * (F_mc - M) + sdt * np.sqrt(1 - sdt**2 / SD**2) * rng.standard_normal(n_mc)
    irrigate = stats.norm.cdf((F0A - m1) / np.sqrt(SD**2 - sdt**2)) > T_ACT
    paid = np.where(irrigate, C_FP * (F_mc >= F0A), C_FN * (F_mc < F0A))
    lin = evsi_linear(M, F0A, 100.0, sdt)
    lin_mc = float(np.mean(np.maximum(100.0 * (F0A - m1), 0)))      # best-action gain over "leave", the best action at M > F0
    results["a3"]["evsi"][name] = dict(quad=float(ev), mc=float(cost_now(M, F0A, SD) - paid.mean()), se=float(paid.std() / np.sqrt(n_mc)))
    results["a3"]["linear"][name] = dict(formula=float(lin), mc=lin_mc)
    print(f"{name:16s} sd_tilde {sdt:.4f}   cost table: EVSI {ev:6.3f} (simulated {cost_now(M, F0A, SD) - paid.mean():6.3f})"
          f"   linear loss: {lin:6.3f} (simulated {lin_mc:6.3f})")

# %% [markdown]
# **Stop and explain.** The second flight is the same flight in the first two rows. Why is its value so different? A measurement costs 4 per plot. Which of the three lines would lead to a purchase, and which purchase is a mistake?

# %% [markdown] solution
# **Answer.** The value depends on how far the measurement can move the mean, and a repeat can move it only through the errors it redraws. An error shared by both flights appears in both readings, cancels in their difference and stays in their mean. A budget that lists one total uncertainty without saying what is shared makes the second flight look able to halve the variance. At a price of 4 the believed value (5.1) would buy the flight; its actual value (0.6) does not justify it. The panel attacks the shared part, which is the larger one, and is worth 8.1, twice its price. To take this decision the user needs the split of the uncertainty by correlation, not only its size.

# %% [markdown]
# ## Part B — A datasheet for a retrieved map, and a decision from it
#
# **Own data, about 3 h.**
#
# ### B1. The product
#
# Fluorescence averaged over plots (blocks of pixels) from the orthomosaic of the first flight that has one (otherwise the mean of its frames). Gains: ratio of summed reference radiance to summed signal over the calibration levels. Everything in `ASSUMED` is an **assumed** value to replace with your own budget (Weeks 1.5 to 1.8, Project 1). On own data also set the threshold, and the band depth if the manifest has no irradiance.

# %%
ASSUMED = dict(
    gain_dn_per_e=0.5, read_noise_dn=4.0, n_overlap=6,     # noise of an orthomosaic pixel (frames averaged)
    u_flat=0.003,        # residual of the flat field, per pixel and band, independent between pixels
    u_light=0.0007,      # drift of the light between the cameras' exposures, per band, correlated over neighbouring plots
    light_range=3.0,     # its correlation length in plots, exponential model
    u_band=0.0015,       # calibration error of each band, the same over the whole map, independent between bands
    u_scale=0.02,        # error of the spectrometer's scale, the same in both bands and everywhere
    u_depth=0.001)       # relative error of the band depth, the same everywhere
DEPTH_IF_MISSING = 0.40  # used, with a warning, when the manifest has no irradiance
F_STRESS = 1.1           # INVENTED: a plot counts as stressed below this fluorescence
MAX_PLOTS_PER_SIDE = 10
STANDIN = data.using_standin()
print("using the synthetic stand-in" if STANDIN else f"using your data at {data.data_root()}")

manifest = data.load_manifest()
flights = manifest.get("flights", [])
flight = next((f for f in flights if f.get("orthomosaic")), flights[0])
CAMS = ("in", "out")
if flight.get("orthomosaic"):
    image = {c: np.squeeze(a) for c, (a, _) in data.load_orthomosaic(flight["name"]).items()}
else:
    image = {c: a.mean(axis=0) for c, a in data.load_flight_frames(flight["name"]).items()}
    print("no orthomosaic: using the mean of the flight frames")
ny, nx = (min(image[c].shape[k] for c in CAMS) for k in (0, 1))
block = max(8, int(np.ceil(max(ny, nx) / MAX_PLOTS_PER_SIDE)))
gy, gx = ny // block, nx // block

coef, dark = {}, {}
for c in CAMS:
    lv = [l for l in data.load_calibration() if l.camera == c]
    sig = sum((l.roi_means().mean() - l.dark_level()) for l in lv)
    coef[c] = sum(l.radiance_ref for l in lv) / sig
    dark[c] = np.mean([l.dark_level() for l in lv])
    t_cal, t_fl = lv[0].exposure_s, flight.get("exposure_s")
    if t_cal and t_fl:
        coef[c] *= t_cal / t_fl                              # signal proportional to exposure (Week 1.5)
if "irradiance" in flight:
    depth = flight["irradiance"]["E_in"] / flight["irradiance"]["E_out"]
else:
    depth = DEPTH_IF_MISSING
    print(f"WARNING: no irradiance in the manifest; band depth {depth} assumed. The level of F below is then an assumption too.")

def to_plots(a):
    """Mean over blocks; pixels without data (non-finite or zero) are left out."""
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)[: gy * block, : gx * block]
    return np.nanmean(a.reshape(gy, block, gx, block), axis=(1, 3))

S = np.stack([to_plots(image[c]) - dark[c] for c in CAMS])   # (band, y, x)
L = S * np.array([coef[c] for c in CAMS])[:, None, None]
# >>> SOLUTION
F_map = (L[0] - depth * L[1]) / (1 - depth)
# === STUB
#| F_map = ...    # TODO: fluorescence of each plot from L[0] (in-band), L[1] (continuum) and the band depth
# <<< END
valid = np.isfinite(F_map)
if not valid.all():
    print(f"{(~valid).sum()} plots without data are filled with the map mean and excluded from the decision")
    L = np.where(np.isfinite(L), L, np.nanmean(L, axis=(1, 2), keepdims=True))
    S = np.where(np.isfinite(S), S, np.nanmean(S, axis=(1, 2), keepdims=True))
    F_map = (L[0] - depth * L[1]) / (1 - depth)
print(f"flight {flight['name']}: {gy} x {gx} plots of {block} x {block} pixels; F from {F_map.min():.2f} to {F_map.max():.2f}")

# %% [markdown]
# ### B2. The effects table and the covariance
#
# With $A = L_\text{in}/(1 - d)$ and $B = d\,L_\text{out}/(1 - d)$, a relative error $\varepsilon_\text{in}$, $\varepsilon_\text{out}$ of the radiances gives $\delta F = A\,\varepsilon_\text{in} - B\,\varepsilon_\text{out}$, and a relative error $\varepsilon$ of the band depth gives $\delta F = d\,(F - L_\text{out})\,\varepsilon/(1 - d)$.
#
# | Effect | between bands | between plots | redrawn by a new flight? |
# |---|---|---|---|
# | noise | independent | independent | yes |
# | flat-field residual | independent | independent | yes (assumed: the pattern falls elsewhere on the field) |
# | drift of the light | independent | exponential, 3 plots | yes |
# | band calibration | independent | fully correlated | no |
# | scale of the spectrometer | fully correlated | fully correlated | no |
# | band depth | (not a radiance) | fully correlated | no (same model) |
#
# Build, for each effect, the covariance matrix of the plot values of $F$. Plots are ordered row by row.

# %%
A, B = (L[0] / (1 - depth)).ravel(), (depth * L[1] / (1 - depth)).ravel()
n_plots = A.size
yy, xx = np.divmod(np.arange(n_plots), gx)
dist = np.hypot(yy[:, None] - yy, xx[:, None] - xx)
R_light = np.exp(-dist / ASSUMED["light_range"])
var_dn = ASSUMED["gain_dn_per_e"] * np.clip(S, 0, None) + ASSUMED["read_noise_dn"] ** 2
u_noise_rel = np.sqrt(var_dn / ASSUMED["n_overlap"]) / S / block                         # relative, per band and plot
one = np.ones((n_plots, n_plots))

def cov_bands(ua, ub, R, rho_band=0.0):
    """Covariance of F from relative errors ua (in) and ub (out), plot correlation R, band correlation rho_band."""
    # >>> SOLUTION
    a, b = A * ua, B * ub
    return R * (np.outer(a, a) + np.outer(b, b) - rho_band * (np.outer(a, b) + np.outer(b, a)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

k_depth = (depth * (F_map - L[1]) / (1 - depth)).ravel()
C_eff = {"noise": cov_bands(u_noise_rel[0].ravel(), u_noise_rel[1].ravel(), np.eye(n_plots)),
         "flat field": cov_bands(ASSUMED["u_flat"] / block, ASSUMED["u_flat"] / block, np.eye(n_plots)),
         "light drift": cov_bands(ASSUMED["u_light"], ASSUMED["u_light"], R_light),
         "band calibration": cov_bands(ASSUMED["u_band"], ASSUMED["u_band"], one),
         "scale": cov_bands(ASSUMED["u_scale"], ASSUMED["u_scale"], one, rho_band=1.0),
         "band depth": ASSUMED["u_depth"] ** 2 * np.outer(k_depth, k_depth)}
REDRAWN = ("noise", "flat field", "light drift")
C_r = sum(C_eff[e] for e in REDRAWN)
C_c = sum(C_eff[e] for e in C_eff if e not in REDRAWN)
C_F = C_r + C_c
u_r, u_c, u_F = (np.sqrt(np.diag(C)) for C in (C_r, C_c, C_F))
w = valid.ravel() / valid.sum()
field = dict(full=float(np.sqrt(w @ C_F @ w)), if_independent=float(np.sqrt(w**2 @ np.diag(C_F))), noise_only=float(np.sqrt(w @ C_eff["noise"] @ w)))
results["b2"] = dict(u_plot={e: float(np.median(np.sqrt(np.diag(C)))) for e, C in C_eff.items()},
                     u_r=float(np.median(u_r)), u_c=float(np.median(u_c)), u_F=float(np.median(u_F)), field_mean=field)
print("median standard uncertainty of a plot, by effect:")
for e, v in results["b2"]["u_plot"].items():
    print(f"   {e:17s} {v:.4f}")
print(f"   redrawn by a new flight {np.median(u_r):.4f}, shared {np.median(u_c):.4f}, total {np.median(u_F):.4f}")
print(f"mean of the field: u = {field['full']:.4f}; if the plot errors were independent {field['if_independent']:.4f}; noise alone {field['noise_only']:.4f}")

# %% [markdown]
# ### B3. The datasheet, in `obsarray`
#
# `obsarray` stores each uncertainty component as a variable next to the data, with the form of its error correlation along each dimension in the attributes, and rebuilds covariance matrices from them. The radiances carry the five radiance effects; the map of $F$ carries all six. For the $F$ variables the effects "band calibration", "scale" and "band depth" are declared *systematic* over the plots. For the band calibration that is an approximation (bright and dark plots respond in slightly different proportions to the two bands); the cell measures its size.
#
# The global attributes follow the information that Article 13(3) of the EU AI Act asks for in instructions for use, as a **checklist**. Whether the Act applies to a given product is a legal question that this lab does not answer. This is not legal advice.

# %%
import obsarray

obsarray.set_options(unc_conventions="v0.1")

def form(dims, kind, params=()):
    return {"dim": dims, "form": kind, "params": list(params), "units": []}

PLOT = ["y", "x"]
SPACE = {"noise": ("random", ()), "flat": ("random", ()), "light": ("err_corr_matrix", ("corr_light",)),
         "band": ("systematic", ()), "scale": ("systematic", ()), "depth": ("systematic", ())}
def unc(name, dims, units, band=None):
    kind, params = SPACE[name]
    ec = [form(PLOT, kind, params)] + ([form("band", band)] if band else [])
    return {"dtype": np.float64, "dim": dims, "attributes": {"units": units, "err_corr": ec}}

UNIT = "mW m-2 nm-1 sr-1"
L_EFFECTS = {"noise": "random", "flat": "random", "light": "random", "band": "random", "scale": "systematic"}   # between bands
template = {
    "radiance": {"dtype": np.float64, "dim": ["band", *PLOT], "attributes": {"units": UNIT, "unc_comps": [f"u_{e}_L" for e in L_EFFECTS]}},
    **{f"u_{e}_L": unc(e, ["band", *PLOT], "%", band=b) for e, b in L_EFFECTS.items()},
    "F": {"dtype": np.float64, "dim": PLOT, "attributes": {"units": UNIT, "unc_comps": [f"u_{e}_F" for e in SPACE]}},
    **{f"u_{e}_F": unc(e, PLOT, UNIT) for e in SPACE},
    "corr_light": {"dtype": np.float64, "dim": ["p1", "p2"], "attributes": {"units": "1"}},
}
ds = obsarray.create_ds(template, {"band": 2, "y": gy, "x": gx, "p1": n_plots, "p2": n_plots})
ds["radiance"].values = L
ds["F"].values = F_map
ds["corr_light"].values = R_light
# >>> SOLUTION
ds["u_noise_L"].values = 100 * u_noise_rel
ds["u_flat_L"].values[:] = 100 * ASSUMED["u_flat"] / block
ds["u_light_L"].values[:] = 100 * ASSUMED["u_light"]
ds["u_band_L"].values[:] = 100 * ASSUMED["u_band"]
ds["u_scale_L"].values[:] = 100 * ASSUMED["u_scale"]
# === STUB
#| ds["u_noise_L"].values = ...       # TODO: percent of the radiance, per band and plot (five effects)
#| ds["u_flat_L"].values[:] = ...
#| ds["u_light_L"].values[:] = ...
#| ds["u_band_L"].values[:] = ...
#| ds["u_scale_L"].values[:] = ...
# <<< END
for short, e in zip(SPACE, C_eff):
    ds[f"u_{short}_F"].values = np.sqrt(np.diag(C_eff[e])).reshape(gy, gx)

ds.attrs.update(                                     # text fields: EDIT for a real product
    title="Plot-mean sun-induced fluorescence from two-band FLD",
    provider="NAME AND CONTACT TO BE FILLED IN",
    intended_purpose="Relative comparison of plots within one flight; teaching example",
    not_intended_for="Absolute comparison between flights calibrated in different sessions; any real irrigation decision",
    measurand="Fluorescence radiance at 760 nm averaged over a plot, at sensor level, standard FLD with equal reflectance and F in both bands",
    accuracy_metric="standard uncertainty per plot (k = 1), by effect; coverage of 95 % intervals against injected truth",
    accuracy_level=f"median standard uncertainty {np.median(u_F):.2f} {UNIT} per plot, {field['full']:.2f} for the field mean",
    accuracy_status="synthetic data, assumed budget; not validated on real data" if STANDIN else "assumed budget; state here what was validated, where and when",
    known_limitations="Band depth from a model; path between canopy and sensor ignored; shaded plots not flagged",
    input_specification=f"Two bands, 1 nm wide, registered; {block} x {block} pixels per plot; raw DN before any flat field",
    interpretation="Shared effects do not average out over plots and do not change the ranking of plots much; use err_corr before averaging",
    human_oversight="Plots in the class 'measure again' go to a person; the class and its cost table are stated with the map",
    maintenance="Repeat the calibration every session; recompute the datasheet when the calibration changes",
    costs_are_invented="yes")
ARTICLE_13 = {                                       # Article 13(3) point -> attributes that answer it
    "13(3)(a) provider": ["provider"],
    "13(3)(b)(i) intended purpose": ["intended_purpose", "not_intended_for"],
    "13(3)(b)(ii) accuracy and its metrics (with Article 15)": ["accuracy_metric", "accuracy_level", "accuracy_status"],
    "13(3)(b)(ii)-(iii) circumstances that affect it, foreseeable misuse": ["known_limitations", "not_intended_for"],
    "13(3)(b)(vi) input data": ["input_specification"],
    "13(3)(b)(vii) interpreting the output": ["measurand", "interpretation"],
    "13(3)(d) human oversight": ["human_oversight"],
    "13(3)(e) maintenance": ["maintenance"]}

def missing_fields(attrs):
    """Attributes named in ARTICLE_13 that are absent, empty or still a placeholder."""
    # >>> SOLUTION
    names = sorted({a for need in ARTICLE_13.values() for a in need})
    return [a for a in names if not str(attrs.get(a, "")).strip() or "TO BE FILLED IN" in str(attrs.get(a, ""))]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# check 1: covariance of F from the radiance table, through the Jacobian, against B2 without the band depth
C_L = np.asarray(ds.unc["radiance"].total_err_cov_matrix())                      # order: band, y, x
J = np.hstack([np.eye(n_plots) / (1 - depth), -depth * np.eye(n_plots) / (1 - depth)])
ref = C_F - C_eff["band depth"]
err_L = float(np.max(np.abs(J @ C_L @ J.T - ref)) / np.max(np.diag(ref)))
# check 2: covariance of F from the F table, against B2
C_ds = np.asarray(ds.unc["F"].total_err_cov_matrix())
err_F = float(np.max(np.abs(C_ds - C_F)) / np.max(np.diag(C_F)))
# check 3: does the datasheet survive being written and read? (a temporary folder, not your data folder)
path = Path(tempfile.mkdtemp(prefix="datasheet_")) / "fluorescence_datasheet.nc"
ds.to_netcdf(path)
with xr.open_dataset(path) as fh:
    back = fh.load()
same = bool(np.allclose(np.asarray(back.unc["F"].total_err_cov_matrix()), C_ds) and back.attrs == ds.attrs)
results["b3"] = dict(obsarray=obsarray.__version__, err_from_radiances=err_L, err_from_F_table=err_F, round_trip=same,
                     missing=missing_fields(ds.attrs), n_effects=len(SPACE), n_articles=len(ARTICLE_13))
print(f"covariance of F from the radiance table: largest deviation {err_L:.1e} of the largest variance; from the F table: {err_F:.1e}")
print(f"round trip through a file: {same};  fields still missing: {results['b3']['missing']}")
print(ds.unc["F"])

# %% [markdown]
# **Stop and explain.** A user wants the mean of the field. Which single number per plot would have misled him, and by what factor? Which line of the datasheet prevents it?

# %% [markdown] solution
# **Answer.** The total standard uncertainty per plot, without the correlation. Dividing it by $\sqrt{n}$ gives 0.030 for the field mean in place of 0.249, eight times too small: the shared effects do not average. The form "systematic" in the attribute of three of the six components prevents it, because software (or a reader) that builds the covariance from the table gets the right answer. This is the reason to ship components and their correlation rather than one total.

# %% [markdown]
# ### B4. The decision
#
# Each plot has $F \sim \mathcal N(\hat F, u^2)$ (flat prior). It is stressed if $F < F_0$ (`F_STRESS`). Costs: the invented $c_\text{FN} = 100$, $c_\text{FP} = 30$; a repeated flight costs $c_M = 2$ per plot; a visit to the reference panel costs $C_P = 150$ once, for the whole map, and determines the shared error with uncertainty 0.06.
#
# Policies:
# - **ignore**: irrigate if $\hat F < F_0$;
# - **significance**: irrigate only if the whole 95 % interval lies below $F_0$;
# - **noise only**: the cost rule with a stated uncertainty that contains the noise alone;
# - **cost rule**: irrigate if $\eta > t = c_\text{FP}/(c_\text{FP} + c_\text{FN})$;
# - **repeat**: cost rule, and a second flight for the plots where its EVSI exceeds $c_M$;
# - **panel**: visit the panel first, then the cost rule.
#
# The panel's value is the **sum** over plots of the EVSI at each plot, since one visit serves all of them. (For one plot, the covariance with the others does not enter the expected cost: expectations add.)

# %%
C_M, C_P, U_PANEL = 2.0, 150.0, 0.06          # INVENTED costs; U_PANEL is an assumption
ok = valid.ravel()
f_hat, n_ok = F_map.ravel()[ok], int(ok.sum())
ur, uc, uF, un = u_r[ok], u_c[ok], u_F[ok], np.sqrt(np.diag(C_eff["noise"]))[ok]
f0 = F_STRESS if (STANDIN or f_hat.min() < F_STRESS < f_hat.max()) else float(np.median(f_hat))
if f0 != F_STRESS:
    print(f"no plot near F_STRESS: using the median of the map, {f0:.2f}, for illustration")
prob = stats.norm.cdf((f0 - f_hat) / uF)
z_t = stats.norm.ppf(T_ACT)

# >>> SOLUTION
act = {"ignore": f_hat < f0,
       "significance": f_hat + 1.96 * uF < f0,
       "noise only": stats.norm.cdf((f0 - f_hat) / un) > T_ACT,
       "cost rule": prob > T_ACT}
# === STUB
#| act = {"ignore": ..., "significance": ..., "noise only": ..., "cost rule": ...}   # TODO: True = irrigate, one value per plot
# <<< END
paid_now = {k: np.where(a, (1 - prob) * C_FP, prob * C_FN) for k, a in act.items()}
now = paid_now["cost rule"]
# >>> SOLUTION
after_flight = np.array([cost_after(m, f0, s, sr / np.sqrt(2)) for m, s, sr in zip(f_hat, uF, ur)])
after_panel = np.array([cost_after(m, f0, s, sc**2 / np.hypot(sc, U_PANEL)) for m, s, sc in zip(f_hat, uF, uc)])
again = now - after_flight > C_M
# === STUB
#| after_flight = ...   # TODO: cost_after for each plot with the sd_tilde of a second flight
#| after_panel = ...    # TODO: the same for a panel visit
#| again = ...          # TODO: plots where the second flight is worth its price
# <<< END
total = {k: float(v.sum()) for k, v in paid_now.items()}
total["repeat"] = float(np.where(again, after_flight + C_M, now).sum())
total["panel"] = float(after_panel.sum() + C_P)
believed_noise = float(np.minimum(stats.norm.cdf((f0 - f_hat) / un) * C_FN, stats.norm.sf((f0 - f_hat) / un) * C_FP).sum())
results["b4"] = dict(n_plots=n_ok, f0=float(f0), total=total, irrigated={k: int(a.sum()) for k, a in act.items()}, n_again=int(again.sum()),
                     value_panel=float((now - after_panel).sum()), max_evsi_flight=float((now - after_flight).max()),
                     max_evsi_panel=float((now - after_panel).max()), believed_noise_only=believed_noise)
print(f"{'policy':14s} {'irrigated':>9s} {'expected cost of the map':>25s}")
for k, v in total.items():
    print(f"{k:14s} {results['b4']['irrigated'].get(k, ''):>9} {v:25.1f}")
print(f"the noise-only user believes the cost will be {believed_noise:.1f}")
print(f"plots worth a second flight at {C_M:.0f} each: {again.sum()} (largest EVSI {results['b4']['max_evsi_flight']:.2f});"
      f" value of the panel for the whole map {results['b4']['value_panel']:.1f} against {C_P:.0f} (largest per plot {results['b4']['max_evsi_panel']:.2f})")

# %%
def to_map(v):
    out = np.full(n_plots, np.nan); out[ok] = v
    return out.reshape(gy, gx)

klass = np.where(again, 1, np.where(act["cost rule"], 2, 0))
fig, axes = plt.subplots(1, 4, figsize=(14, 2.9))
panels = ((to_map(f_hat), "F (retrieved)", "viridis", None), (to_map(uF), "u(F), one plot", "Greys", None),
          (to_map(prob), "P(F below threshold)", "cividis", (0, 1)), (to_map(klass), "0 leave, 1 measure again, 2 irrigate", "cividis", (0, 2)))
for ax, (v, title, cmap, lim) in zip(axes, panels):
    im = ax.imshow(v, cmap=cmap, vmin=lim and lim[0], vmax=lim and lim[1]); ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### B5. The same policies against a known truth
#
# The expected costs in B4 are computed from the posterior: they are right if the datasheet is right. On the stand-in the true fluorescence is known. Keep it fixed, draw 4000 sets of errors from the effects table (B2), retrieve, decide, and pay at the truth. (With own data the retrieved map takes the place of the truth, which makes this a simulation around your map and not a validation.)
#
# Report the mean cost of the map for each policy, its standard deviation between flights, and the mean of the worst tenth of flights.

# %%
truth_file = Path(manifest["_root"]) / flight["name"] / "truth_fluorescence.npy"
known = STANDIN and truth_file.exists()
f_true = to_plots(np.load(truth_file)).ravel()[ok] if known else f_hat.copy()
REPS = 4000
idx = np.flatnonzero(ok)
chol = lambda C: np.linalg.cholesky(C[np.ix_(idx, idx)] + 1e-10 * np.eye(n_ok))
K_r, K_c = chol(C_r), chol(C_c)
e_c = rng.standard_normal((REPS, n_ok)) @ K_c.T
e1, e2 = (rng.standard_normal((REPS, n_ok)) @ K_r.T for _ in range(2))
f1 = f_true + e_c + e1
stressed = f_true < f0
pay = lambda irrigate: np.where(irrigate, C_FP * ~stressed, C_FN * stressed)

# for the "repeat" policy: the range of f1 for which a second flight is worth its price, per plot
offs = np.linspace(-0.8, 0.8, 161)
lo_again, hi_again = np.zeros(n_ok), np.zeros(n_ok)
for j in range(n_ok):
    gain = np.array([cost_now(f0 + o, f0, uF[j]) - cost_after(f0 + o, f0, uF[j], ur[j] / np.sqrt(2)) for o in offs]) > C_M
    g = offs[gain]
    lo_again[j], hi_again[j] = (f0 + g.min(), f0 + g.max()) if gain.any() else (np.inf, -np.inf)

def rule(f, u):
    return f < f0 - z_t * u                       # the same as P(F < f0) > t

costs = {"ignore": pay(f1 < f0), "significance": pay(f1 + 1.96 * uF < f0), "noise only": pay(rule(f1, un)), "cost rule": pay(rule(f1, uF))}
f_ind = f_true + uF * rng.standard_normal((REPS, n_ok))
costs["cost rule, independent errors"] = pay(rule(f_ind, uF))     # same variance per plot, no correlation
# >>> SOLUTION
do = (f1 > lo_again) & (f1 < hi_again)
u_after = np.sqrt(uF**2 - ur**2 / 2)
costs["repeat"] = np.where(do, pay(rule((f1 + f_true + e_c + e2) / 2, u_after)) + C_M, costs["cost rule"])
# === STUB
#| do = ...                  # TODO: where is the second flight flown?
#| u_after = ...             # TODO: uncertainty of the mean of two flights that share the error e_c
#| costs["repeat"] = ...     # TODO: act on the mean of the two flights where do is True and add C_M; otherwise the cost rule
# <<< END
g = uc**2 / (uc**2 + U_PANEL**2)                  # the panel reads the shared error with noise U_PANEL (one common draw)
e_hat = g * (e_c + U_PANEL * rng.standard_normal((REPS, 1)))
costs["panel"] = pay(rule(f1 - e_hat, np.sqrt(ur**2 + uc**2 * (1 - g))))
results["b5"] = dict(known_truth=bool(known), n_stressed=int(stressed.sum()), policies={})
inside = np.abs(f1 - f_true) < 1.96 * uF
results["b5"]["coverage"] = float(inside.mean())
results["b5"]["coverage_sd_between_flights"] = float(inside.mean(axis=1).std())
print(f"{stressed.sum()} of {n_ok} plots are truly below the threshold; 95 % intervals cover {inside.mean():.3f} of the plots,"
      f" with a standard deviation between flights of {inside.mean(axis=1).std():.2f}")
print(f"{'policy':30s} {'mean':>8s} {'sd':>8s} {'worst tenth':>12s}")
for k, v in costs.items():
    tot = v.sum(axis=1) + (C_P if k == "panel" else 0.0)
    worst = np.sort(tot)[-REPS // 10:].mean()
    results["b5"]["policies"][k] = dict(mean=float(tot.mean()), sd=float(tot.std()), worst=float(worst))
    print(f"{k:30s} {tot.mean():8.1f} {tot.std():8.1f} {worst:12.1f}")

results["own"] = dict(standin=STANDIN, flight=flight["name"], plots=[gy, gx], block=block, depth=float(depth),
                      f_range=[float(f_hat.min()), float(f_hat.max())],
                      rms_error_of_the_one_map=float(np.sqrt(np.mean((f_hat - f_true) ** 2))) if known else None)
if known:
    print(f"error of the one stand-in map (rms): {results['own']['rms_error_of_the_one_map']:.3f}, against a stated {np.median(uF):.3f}:"
          " the stand-in's generator contains fewer errors than the assumed budget")

# %% [markdown]
# **Stop and explain.** (i) Which policies use the uncertainty map and still lose money against "ignore"? (ii) Compare the "worst tenth" with the mean. What makes flights so unequal, and would independent plot errors do the same? (iii) The ranking is that of B4, but the costs are about twice as high for "ignore". Why may the two tables differ?

# %% [markdown] solution
# **Answer.** (i) "Significance". It uses the full, correct uncertainty and is by far the most expensive policy, since it demands strong evidence before the cheap action and none before the dear one: it irrigates nothing here. Showing an uncertainty is not enough; the rule that turns it into an action has to contain the costs. "Noise only" gains a little over "ignore" and expects a cost of 168 where its own choices cost 1094 under the full budget.
#
# (ii) The shared errors. In a flight whose calibration is off by $+0.25$, all plots look healthier by that amount and the stressed ones are missed together; in the next flight all goes well. The row with independent errors of the same size has the same mean cost within Monte Carlo noise (expectations add, whatever the correlation), a fifth of the standard deviation, and a worst tenth of 1660 in place of 4850. A farmer with one field and one flight lives in the distribution, not in the mean. The panel lowers both.
#
# (iii) They answer different questions. B4 averages over the truths that are compatible with this one map, with a flat prior for each plot. B5 fixes one truth and averages over the maps it could have produced. In the stand-in most of the field has $F$ close to 1.0, one tenth below the threshold, so a shared error of ordinary size moves many plots across at once; a flat prior knows nothing of that. Neither is a validation: both take the assumed budget as true.

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Replace every line of `ASSUMED` by a figure with a source, or mark it as a guess in the datasheet. Which line decides the total?
# - Fill in the global attributes for a product you have delivered. Which of them had you never written down for the user?
# - Ask one user of your maps for the two costs. If he cannot give them, ask at which probability of stress he would act: that is $t$.
# - Which of your effects does a second flight on the same day redraw? Which one on another day with a new calibration?

# %% [markdown] solution
# **Pointers.** With the default budget the calibration of the two bands relative to each other dominates, as in Week 1.6; a reference seen in flight attacks exactly this term (Week 1.7). In most deliveries the missing fields are the intended purpose stated negatively (what the map must not be used for), the correlation of the errors between plots, and the circumstances under which the stated accuracy was tested. The probability at which a user acts is usually easier to obtain than costs, and it contains only their ratio; the price of deferring has to be asked separately. Noise and drift are redrawn by a repeat; the laboratory calibration is not redrawn on the same day or on another day unless it is itself repeated, and the scale of the spectrometer not even then.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
