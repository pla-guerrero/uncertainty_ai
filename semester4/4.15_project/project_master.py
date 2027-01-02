# %% [markdown]
# # Project 4 — From raw frames to a datasheet
#
# **Capstone, two weeks, about 20 h.** The question: *what may be stated about the fluorescence in a flight of a day that has not been seen, by a retrieval that was partly learned from your own flights, and what is the statement worth?* `brief.md` has the tasks and the acceptance criteria. This notebook is organised by its milestones M0 to M8.
#
# 1. Read `brief.md`, sections 1 to 5. Draft your pre-registration on `preregistration_template.md` **before** running M1.
# 2. Write every block marked `TODO`. `pipeline.py` holds what Project 3 already built: reading, the learned correction, unit-wise summaries. Read it once. `campaign.py` generates the stand-in.
# 3. The last cell writes `results.json`; `python -m pytest semester4/4.15_project/tests/test_lab.py -q` marks it.
#
# **Three kinds of evidence.**
# - *The campaign on files* (M1 to M6): flights read through `uqcourse.data` from a `dataset.yaml`. Yours, if `UQCOURSE_DATA` points to enough flying days with panels; otherwise a generated campaign in the same layout.
# - *Repeated simulated campaigns* (M7): the same design drawn 40 times, to see what one campaign's numbers are worth. A teaching model.
# - *The audit* on vegetation: uses the true $F$ of generated frames. You will not have it on your own data.

# %%
import hashlib
import json
import sys
import tempfile
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

HERE = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "pipeline.py").exists())
sys.path.insert(0, str(HERE))
import campaign as cp
import pipeline as pl
from uqcourse import data
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=4, suppress=True)
results = {"standin": data.using_standin()}
METHODS = ("FLD", "repair", "network")
# >>> SOLUTION
SEALED, SHEET = HERE / "solutions" / "preregistration.json", HERE / "solutions" / "reference_datasheet.md"
# === STUB
#| SEALED, SHEET = HERE / "preregistration.json", HERE / "datasheet.md"
# <<< END

# %% [markdown]
# ## M0. The choices, before the data
#
# `CHOICES` is the machine-readable half of your pre-registration. Everything that could be tuned after seeing a result is in it. The values below are those of the reference; the sizes of effects are Project 3's. Replace them by yours and give the reason in the written half.
#
# | Key | Meaning |
# |---|---|
# | `alpha` | 1 − level of all intervals |
# | `unit` | what is assumed exchangeable: the flying day |
# | `days` | days for training, calibration, test; the rest of the days goes to training |
# | `members` | size of the ensemble, one Dirichlet weight per training day and member |
# | `decays` | weight decays that may be chosen, by left-out training days |
# | `family` | the comparisons that will be tested, and nothing else |
# | `min_coverage` | below this coverage a retrieval is not adopted, whatever its score |
# | `alarm_p` | a day is refused if the rank p-value of its panels is at most this |
# | `h_max` | largest useful half-width, in the unit of $F$: the requirement of the application |
# | `u_*`, `kappa_F`, `sun` | the effects table: sizes of the effects that the frames do not show |

# %%
CHOICES = dict(alpha=0.10, unit="day", days=dict(calibration=15, test=15, min_training=6), split_seed=4, patch=cp.PATCH, grid=list(cp.GRID), members=10, decays=[0.01, 0.1, 1.0],
               family=[["repair", "FLD"], ["network", "FLD"], ["network", "repair"]], score="interval score of the calibrated visible interval on injected panels, mean per day",
               test="two-sided paired t test over test days, Holm over the family, level 0.05", min_coverage=0.85, alarm_p=0.10, sza_margin=1.0, h_max=0.20, minutes_if_missing=3.0,
               u_haze=cp.U_HAZE, u_session=cp.U_SESSION, u_height=cp.U_HEIGHT, kappa_F=cp.KAPPA_F, sun=cp.SUN)
ALPHA, KP = CHOICES["alpha"], float(stats.norm.ppf(1 - CHOICES["alpha"] / 2))
UNITS_NEEDED = ceil((1 - ALPHA) / ALPHA - 1e-9)             # calibration units below which the factor is infinite
assert CHOICES["days"]["calibration"] >= UNITS_NEEDED, "too few calibration days for this level: change alpha or days, before sealing"
results["settings"] = dict(CHOICES, k_normal=KP, units_needed=UNITS_NEEDED)
print(f"a {100 * (1 - ALPHA):.0f} % statement about a new {CHOICES['unit']} needs at least {UNITS_NEEDED} calibration {CHOICES['unit']}s")

# %% [markdown]
# **Find the campaign and assign the days.** The split is by day, random with a fixed seed. Flights that carry a `role` in the manifest (here: days flown on purpose outside the usual conditions) are set aside as challenges. If your data have too few usable days, the full analysis runs on the stand-in campaign and your flights get the minimum viable version in M1.

# %%
def usable(f):
    return bool(f.get("reference") and f.get("panel_passes") and "sza_deg" in f.get("geometry", {}) and "sza_rate_deg_per_min" in f.get("geometry", {}))


own = data.load_manifest()
DAYS_NEEDED = sum(CHOICES["days"].values())
own_days = {str(f.get("day", f["name"])) for f in own.get("flights", []) if usable(f) and not f.get("role")}
CAMPAIGN_IS_STANDIN = len(own_days) < DAYS_NEEDED
if CAMPAIGN_IS_STANDIN:
    root = cp.write_campaign(tempfile.mkdtemp(prefix="project4_"), [("day", 42, None, {}), ("low", 4, "challenge: low sun", dict(sza=(55.0, 65.0))), ("hazy", 4, "challenge: haze", dict(haze=4.0))], seed=41)
    manifest = data.load_manifest(root)
else:
    manifest = own
print(f"your manifest: {len(own_days)} usable days, {DAYS_NEEDED} needed for the full analysis. Campaign: {'generated stand-in' if CAMPAIGN_IS_STANDIN else 'your data'}")

ENTRIES = [f for f in manifest["flights"] if usable(f)]
day_of = lambda f: str(f.get("day", f["name"]))
regular = sorted({day_of(f) for f in ENTRIES if not f.get("role")})
order = [regular[i] for i in np.random.default_rng(CHOICES["split_seed"]).permutation(len(regular))]
n_cal, n_test = CHOICES["days"]["calibration"], CHOICES["days"]["test"]
ROLE = {d: "test" if i < n_test else "calibration" if i < n_test + n_cal else "training" for i, d in enumerate(order)}
CAL, U_SCALE, T_CAL = pl.read_calibration(manifest)
results["campaign"] = dict(standin=CAMPAIGN_IS_STANDIN, own_usable_days=len(own_days), days={r: sum(v == r for v in ROLE.values()) for r in ("training", "calibration", "test")}, flights=len(ENTRIES),
                           calibration=CAL, u_scale=U_SCALE)
print(results["campaign"]["days"], "calibration:", {c: {k: round(v, 3) for k, v in q.items()} for c, q in CAL.items()})

OPENED = []


def open_role(role):
    """Read the frames of one role. Test and challenge days stay closed until the choices are sealed (M3)."""
    if role not in ("training", "calibration"):
        assert SEALED.exists() and json.loads(SEALED.read_text())["choices"] == json.loads(json.dumps(CHOICES)), "seal the choices first (M3); a later change is a deviation and must be reported"
    OPENED.append(role)
    chosen = [f for f in ENTRIES if (f.get("role") == role if f.get("role") else ROLE[day_of(f)] == role)]
    fl = [pl.read_flight(f, manifest, CAL, T_CAL, CHOICES["patch"], CHOICES["grid"], CHOICES["minutes_if_missing"]) for f in chosen]
    return dict(panel=pl.inject(pl.assemble(fl, "panel"), seed=len(OPENED)), field=pl.assemble(fl, "field"), names=[f["name"] for f in fl])


TRAIN = open_role("training")
print("training table:", TRAIN["panel"]["x"].shape[1], "panel patches,", TRAIN["panel"]["passes"].max() + 1, "passes,", len(TRAIN["panel"]["names"]), "days")

# %% [markdown]
# ## M1. Measurement uncertainty in
#
# Every retrieval of this project is the FLD with a corrected band depth, $\tilde d = \hat d\,(1 + c)$, $\hat F = (\hat L_\text{in} - \tilde d\,\hat L_\text{out})/(1 - \tilde d)$. The correction $c$ depends on sun angle, rate and time only, never on the radiances. So the propagation is analytic and the same for all three:
#
# | Row | Variance at the output | In an injected label? | Shared by |
# |---|---|---|---|
# | signal noise | $(v_\text{in} + \tilde d^2v_\text{out})/(1 - \tilde d)^2$ | yes | nothing |
# | reference noise | $(G\,u_\text{rel}(\hat d))^2$ | yes | patches at one position of a flight |
# | haze drift | $(G\,u_\text{haze}\,t)^2$ | yes | the day |
# | correction | $G^2\,\mathbb V[c]$ | yes | all flights: one set of training days (FLD: see below) |
# | scale | $(\hat F\,u_\text{scale})^2$ | no | the campaign |
# | session | $\big(\hat F\,u_\text{session}\tfrac{1 + d}{2(1 - d)}\big)^2$ | no | the campaign |
# | path height | $\big(\hat F\kappa_Fu_h/(1 - d)\big)^2$ | no | the flight |
#
# with $G = \tilde d(\hat L_\text{out} - \hat F)/(1 - \tilde d)$. For the plain FLD $c = 0$, and the variance of the correction is that of an unknown sun drift, rectangular with half-width `sun` $\cdot\,t$.

# %%
VISIBLE, HIDDEN = ("signal noise", "reference noise", "haze drift", "correction"), ("scale", "session", "path height")


def retrieve(x, c, var_c, u_scale=None, u_haze=CHOICES["u_haze"]):
    """FLD with the relative depth correction c of variance var_c. Returns F, G and the variance of every row."""
    u_scale = U_SCALE if u_scale is None else u_scale
    # >>> SOLUTION
    d = x[..., pl.D] * (1 + c)
    F = (x[..., pl.IN] - d * x[..., pl.OUT]) / (1 - d)
    G = d * (x[..., pl.OUT] - F) / (1 - d)
    rows = {"signal noise": (x[..., pl.VIN] + d**2 * x[..., pl.VOUT]) / (1 - d) ** 2, "reference noise": G**2 * x[..., pl.VD], "haze drift": (G * u_haze * x[..., pl.T]) ** 2, "correction": G**2 * var_c,
            "scale": (F * u_scale) ** 2, "session": (F * CHOICES["u_session"] * (1 + d) / (2 * (1 - d))) ** 2, "path height": (F * CHOICES["kappa_F"] * CHOICES["u_height"] / (1 - d)) ** 2}
    # === STUB
    #| F = G = ...      # TODO
    #| rows = {}        # TODO: one entry per name in VISIBLE + HIDDEN
    # <<< END
    return F, G, rows


def total(rows, names):
    return sum(rows[r] for r in names)


def fld(x, **kw):
    return retrieve(x, 0.0, (CHOICES["sun"] * x[..., pl.T]) ** 2 / 3, **kw)


p = TRAIN["panel"]
F, G, rows = fld(p["x"])
z_day = pl.unit_means((F - p["label"]) ** 2 / total(rows, VISIBLE), p["day"])[0]
results["baseline"] = dict(z2=pl.t_interval(z_day), G_median=float(np.median(G)), u_median=float(np.sqrt(np.median(total(rows, VISIBLE)))), shares={r: float(np.mean(rows[r] / total(rows, VISIBLE))) for r in VISIBLE})
b = results["baseline"]
print(f"FLD on the panels of the training days: mean of (error / u)^2 = {b['z2']['mean']:.2f} +- {b['z2']['half']:.2f} (95 %, {b['z2']['n']} days); median gain {b['G_median']:.0f}, median u {b['u_median']:.3f}")

# %% [markdown]
# **Minimum viable version: whatever flights you have.** The function below asks only for a reference. Without panel passes it splits the reference frames: the first half gives the band depth, the second half is the panel, and an injected signal must come back. It reports the budget, a check on the panel, and the level that the number of days allows. By default it runs on the two flights of `uqcourse.data`.

# %%
def minimum_viable(manifest):
    cal, u_scale, t_cal = pl.read_calibration(manifest)
    out, refused = {}, []
    for f in manifest["flights"]:
        if not f.get("reference"):
            refused.append(f["name"])
            continue
        fl = pl.read_flight(f, manifest, cal, t_cal, CHOICES["patch"], CHOICES["grid"], CHOICES["minutes_if_missing"])
        pan, fie = pl.inject(pl.assemble([fl], "panel"), seed=0), pl.assemble([fl], "field")
        F, _, r = fld(pan["x"], u_scale=u_scale)
        Fv, _, rv = fld(fie["x"], u_scale=u_scale)
        u2 = total(rv, VISIBLE + HIDDEN)
        out[f["name"]] = dict(day=fl["day"], panel_from_halves=fl["halves"], minutes_assumed=fl["minutes_assumed"], panel_z2=float(np.mean((F - pan["label"]) ** 2 / total(r, VISIBLE))), n_patches=int(Fv.size),
                              F_median=float(np.median(Fv)), u_median=float(np.sqrt(np.median(u2))), shares={k: float(np.mean(rv[k] / u2)) for k in rv})
        if np.isfinite(fie["truth"]).all():
            out[f["name"]]["audit_rmse"] = float(np.sqrt(np.mean((Fv - fie["truth"]) ** 2)))
    K = len({v["day"] for v in out.values()})
    return dict(flights=out, refused=refused, days=K, largest_level=K / (K + 1))


results["minimum_viable"] = minimum_viable(own)
for name, r in results["minimum_viable"]["flights"].items():
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "shares"}, "\n   shares:", {k: round(v, 2) for k, v in r["shares"].items()})
print("no reference, refused:", results["minimum_viable"]["refused"], f"; {results['minimum_viable']['days']} day(s) with a label: largest conformal level {results['minimum_viable']['largest_level']:.2f}")

# %% [markdown]
# **Checkpoint.** (i) The mean of $(e/u)^2$ of the FLD is one number with an interval over days. Why not over patches, and does it contradict the budget? (ii) In the minimum version the panel check passes. Which rows did it test?

# %% [markdown] solution
# **Answer.** (i) All patches of a day share its haze, those of a flight its sun drift, and 432 patches are 12 days. The mean is 0.99 ± 0.27: compatible with 1, and as compatible with variances that are wrong by a quarter in either direction. Twelve days do not settle it better than that.
#
# (ii) Signal and reference noise only. The second half of the reference is seen at $t = 0$, so neither sun nor haze had time to act, and the panel carries no scale, session or path error. In the field of that flight the sun drift, taken at the assumed 3 minutes, leads the budget with 76 %, and the panel has not tested it.

# %% [markdown]
# ## M2. Model uncertainty added
#
# **The label as a correction.** $\hat F = \iota$ holds exactly for $\tilde d = (\hat L_\text{in} - \iota)/(\hat L_\text{out} - \iota)$. Each panel pass therefore gives a target $c_p$ with a known variance, and learning the retrieval is a regression of $c$ on $(\theta, q, t)$ (`pipeline.needed_correction`). The budget supplies the weights; no variance is learned.
#
# - **network**: three inputs, two layers of 24, ten members;
# - **repair**: $c = qt\,[c_0 + c_1(\theta - 32.5)]$, two coefficients.
#
# **Model uncertainty.** The members of a plain ensemble see the same days and agree on their haze (Project 3). Week 3.14, Result 1, gives the remedy: treat the training *days* as a sample from a population that is completed by resampling. This is the Bayesian bootstrap with the day as the unit: each member gets one weight per day, $(w_1, \dots, w_D) \sim D\cdot\text{Dirichlet}(1, \dots, 1)$, and is fitted with all passes of day $j$ weighted by $w_j$. The variance of the members' $c$ is the row `correction`.
#
# Write `member_weights`. For comparison it also returns equal weights (`init`: only the starting values differ) and one Dirichlet weight per pass (`pass`).

# %%
def member_weights(kind, day, n_camp, members, seed):
    """Weights (campaign, member, pass) with mean one over the passes or days. day: day of each pass."""
    rng, n = np.random.default_rng(seed), len(day)
    if kind == "init":
        return np.ones((n_camp, members, n))
    # >>> SOLUTION
    unit = np.arange(n) if kind == "pass" else np.unique(day, return_inverse=True)[1]
    k = unit.max() + 1
    return k * rng.dirichlet(np.ones(k), (n_camp, members))[..., unit]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def fit(panel, kind="day", decay=None, seed=1, sel=None):
    """Both learned corrections from the panels of the training days: {method: function x -> members (C, M, n)}."""
    a, c, v, day = pl.needed_correction(panel, CHOICES["u_haze"])
    sel = np.ones(len(day), bool) if sel is None else np.isin(day, sel)
    w = member_weights(kind, day[sel], len(a), CHOICES["members"], seed)
    nets = pl.train_networks(a[:, sel], c[:, sel], v[:, sel], w, DECAY if decay is None else decay, seed)
    coef = pl.fit_repair(a[:, sel], c[:, sel], v[:, sel], w)
    return dict(network=lambda x: pl.network_members(nets, x), repair=lambda x: pl.repair_members(coef, x), coef=coef)


def learned(method, fits, x, **kw):
    """F, G, rows of one of the METHODS."""
    if method == "FLD":
        return fld(x, **kw)
    m = fits[method](x)
    return retrieve(x, m.mean(axis=1), m.var(axis=1, ddof=1), **kw)


# the weight decay: left-out training DAYS, three folds
D_TRAIN = len(TRAIN["panel"]["names"])
results["weight_decay"] = {}
a, c, v, pday = pl.needed_correction(TRAIN["panel"], CHOICES["u_haze"])
xp = np.zeros((1, a.shape[1], 9)); xp[..., [pl.TH, pl.Q, pl.T]] = a
for decay in CHOICES["decays"]:
    loss = np.zeros(len(pday))
    for k in range(3):
        out = np.arange(D_TRAIN) % 3 == k
        f = fit(TRAIN["panel"], "init", decay, seed=10 + k, sel=np.flatnonzero(~out))
        t = np.isin(pday, np.flatnonzero(out))
        loss[t] = ((f["network"](xp).mean(axis=1) - c) ** 2 / v)[0, t]
    results["weight_decay"][f"{decay:g}"] = pl.t_interval(pl.unit_means(loss[None], pday)[0])
DECAY = float(min(results["weight_decay"], key=lambda k: results["weight_decay"][k]["mean"]))
results["decay"] = DECAY
print("squared standardised error on left-out days:", {k: f"{r['mean']:.2f} +- {r['half']:.2f}" for k, r in results["weight_decay"].items()}, "-> chosen", DECAY)
FITS = fit(TRAIN["panel"])
print("repair:", {k: f"{m:.5f} +- {s:.5f}" for k, m, s in zip(("c0", "c1"), FITS["coef"][0].mean(axis=0), FITS["coef"][0].std(axis=0, ddof=1))}, f"; slope of ln d at 32.5 deg in the generator: {float(np.log(cp.depth(33.5)) - np.log(cp.depth(31.5))) / 2:.5f}" if CAMPAIGN_IS_STANDIN else "")
results["repair"] = dict(c0=float(FITS["coef"][0, :, 0].mean()), u_c0=float(FITS["coef"][0, :, 0].std(ddof=1)))

# %% [markdown]
# **Is the spread the error?** It can be tested only where the right correction is known: 40 simulated campaigns of the same design, each with its own training days. Report, on the patches of new days, the rms error of the mean correction and the rms spread of the members, in F units (times the gain).

# %%
C_SIM = 40                                                  # the design is fixed at 12 + 15 + 15 days, whatever your own campaign has
ERR = cp.campaign_errors(C_SIM, 415)
SIM = cp.simulate(ERR, 12 + 15 + 15, 416)
SIM_ROLE = {"training": range(12), "calibration": range(12, 27), "test": range(27, 42)}


def take(table, days):
    """Rows of a flat table that belong to the given days, indices renumbered from zero."""
    s = np.isin(table["day"], list(days))
    out = {k: (v[:, s] if k in ("x", "truth", "label", "sun_only", "correction") else np.unique(v[s], return_inverse=True)[1]) for k, v in table.items() if k != "names"}
    return out


SIM["panel"] = pl.inject(SIM["panel"], 417)
SIM = {r: {k: take(SIM[k], d) for k in ("panel", "field")} for r, d in SIM_ROLE.items()}
SIM_FITS, results["spread_check"] = {}, {}
x = SIM["test"]["panel"]
for kind in ("init", "pass", "day"):
    SIM_FITS[kind] = fit(SIM["training"]["panel"], kind, seed=3)
    for method in ("repair", "network"):
        m = SIM_FITS[kind][method](x["x"])
        G = fld(x["x"])[1]
        e2, s2 = ((G * (m.mean(axis=1) - x["sun_only"])) ** 2).mean(axis=1), (G**2 * m.var(axis=1, ddof=1)).mean(axis=1)
        results["spread_check"][f"{method}, {kind}"] = r = dict(error=float(np.sqrt(e2.mean())), spread=float(np.sqrt(s2.mean())), ratio=float(np.sqrt(e2.mean() / s2.mean())) if s2.mean() > 1e-20 else "infinite")
        print(f"{method:8s} weights per {kind:5s} rms error of the correction {r['error']:.4f}  spread {r['spread']:.4f}  ratio {r['ratio'] if isinstance(r['ratio'], str) else round(r['ratio'], 2)}")

# %% [markdown]
# **Checkpoint.** (i) What does the spread of the plain ensemble miss, and why is it exactly zero for the repair? (ii) For which of the two models does the day-wise bootstrap give the right size, and what is left in the other one?

# %% [markdown] solution
# **Answer.** (i) Everything that the training days have in common with each other for all members: their haze and noise. The repair has a unique solution, so starting values change nothing.
#
# (ii) Exactly right for neither. For the repair the error is 1.20 times the spread with one weight per day and 1.68 times with one per pass, which treats the passes of a day as independent. Part of the remaining gap is known: the Bayesian bootstrap of a mean of 12 values gives $\sqrt{11/13} = 0.92$ of the unbiased standard error. For the network the ratio falls from 12.8 to 1.70. What remains there includes error that all members share whatever the weights, such as the pull of the weight decay. A bootstrap resamples days; it does not know a bias. The conformal factor of M3 has to take up the rest.

# %% [markdown]
# ## M3. Seal the choices
#
# From here on nothing in `CHOICES` changes. `seal` writes the file with a fingerprint; commit it together with the written half **before** running M4. A change after this point is allowed and is called a *deviation*: list it in the report.

# %%
def seal(choices, path):
    rounded = json.loads(json.dumps(choices), parse_float=lambda s: float(f"{float(s):.10g}"))  # the last digits differ between processors
    text = json.dumps(rounded, sort_keys=True)
    record = dict(choices=choices, sha256=hashlib.sha256(text.encode()).hexdigest())
    if path.exists():
        assert json.loads(path.read_text())["sha256"] == record["sha256"], f"{path.name} holds other choices. Restore them, or record a deviation and seal under a new name."
    else:
        path.write_text(json.dumps(record, indent=2))
    return record["sha256"]


assert "test" not in OPENED
results["sha256"] = seal(CHOICES, SEALED)
print("sealed:", results["sha256"][:16], "; roles opened so far:", OPENED)

# %% [markdown]
# **Calibration over days.** Score $s = |\hat F - \iota|/u_\text{vis}$ on the panels of the calibration days. With $\hat F_j(q)$ the share of scores of day $j$ that are at most $q$,
# $$\hat q = \inf\Big\{q:\ \sum_{j=1}^K\hat F_j(q) \ge (1 - \alpha)(K + 1)\Big\},$$
# infinite if $K < (1 - \alpha)(K + 1)$. The brief, section 5B, proves the coverage for days of any size. The interval is $\hat F \pm \sqrt{\hat q^2u_\text{vis}^2 + 1.645^2u_\text{hid}^2}$.

# %%
def unit_quantile(s, unit, alpha=ALPHA):
    """Conformal factor with `unit` as the exchangeable unit. s: (C, n); unit: (n,). Returns (C, 1)."""
    u, inv, size = np.unique(unit, return_inverse=True, return_counts=True)
    # >>> SOLUTION
    need = (1 - alpha) * (len(u) + 1)
    if need > len(u) + 1e-9:
        return np.full((len(s), 1), np.inf)
    o = np.argsort(s, axis=1)
    mass = np.cumsum((1 / size[inv])[o], axis=1)
    k = np.argmax(mass >= need - 1e-9, axis=1)
    return np.take_along_axis(s, np.take_along_axis(o, k[:, None], 1), 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def calibrate(fits, cal, **kw):
    """Factors by day for every method, and the day statistics of the null test."""
    q, T_day = {}, {}
    for m in METHODS:
        F, _, rows = learned(m, fits, cal["x"], **kw)
        s = np.abs(F - cal["label"]) / np.sqrt(total(rows, VISIBLE))
        q[m], T_day[m] = unit_quantile(s, cal["day"]), pl.unit_means(s**2, cal["day"])
    return q, T_day


CALIB = open_role("calibration")
QHAT, T_DAY = calibrate(FITS, CALIB["panel"])
results["factors"] = {m: float(q[0, 0]) for m, q in QHAT.items()}
print("calibration factors (1.645 if the visible budget were right and the number of days large):", {k: round(v, 2) for k, v in results["factors"].items()})

# %% [markdown]
# ## M4. Open the test days
#
# **Primary result, on labels that you also have.** For each method the interval $\hat F \pm \hat q\,u_\text{vis}$ on the injected panels of the test days: interval score and coverage, each as a mean over days with its 95 % $t$ interval. Then the three paired differences of the family with Holm's correction, and the minimum detectable difference at 80 % power (Week 4.13, sections 4, 6 and 11).
#
# **Adoption rule.** Start from the FLD. Adopt the repair if it beats the FLD (Holm) and covers at least `min_coverage`. Adopt the network only if it covers as much and beats both.
#
# **Audit, stand-in only.** The full interval on vegetation against the true $F$.

# %%
def holm(p):
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    o, out = np.argsort(p), np.empty(len(p))
    # >>> SOLUTION
    out[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def compare_days(a, b):
    """Paired comparison of two lists of day means: difference a - b with its interval, p-value and detectable difference."""
    # >>> SOLUTION
    r = pl.t_interval(np.asarray(a) - np.asarray(b))
    r["p"] = float(2 * stats.t.sf(abs(r["mean"]) / r["se"], r["n"] - 1))
    r["detectable"] = float((stats.t.ppf(0.975, r["n"] - 1) + stats.t.ppf(0.80, r["n"] - 1)) * r["se"])
    # === STUB
    #| r = pl.t_interval(np.asarray(a) - np.asarray(b))      # TODO: add r["p"] (two-sided t test) and r["detectable"]
    # <<< END
    return r


def evaluate(fits, q, table, label, hidden, **kw):
    """Per method: day means (campaign, day) of score, coverage, squared error and width of the interval."""
    out = {}
    for m in METHODS:
        F, _, rows = learned(m, fits, table["x"], **kw)
        half = np.sqrt(q[m] ** 2 * total(rows, VISIBLE) + hidden * KP**2 * total(rows, HIDDEN))
        e = F - label
        out[m] = {k: pl.unit_means(v, table["day"]) for k, v in dict(score=pl.interval_score(e, half, ALPHA), coverage=1.0 * (np.abs(e) <= half), mse=e**2, half=half).items()}
    return out


def adopt(ev, tests):
    """The adoption rule. tests: {'a - b': result with 'holm'}."""
    wins = lambda a, b: tests[f"{a} - {b}"]["mean"] < 0 and tests[f"{a} - {b}"]["holm"] < 0.05
    covers = lambda m: ev[m]["coverage"].mean() >= CHOICES["min_coverage"]
    choice = "FLD"
    if wins("repair", "FLD") and covers("repair"):
        choice = "repair"
    if wins("network", "FLD") and wins("network", "repair") and covers("network"):
        choice = "network"
    return choice


def family_tests(ev, c=0):
    out = {f"{a} - {b}": compare_days(ev[a]["score"][c], ev[b]["score"][c]) for a, b in CHOICES["family"]}
    for k, p_ in zip(out, holm([r["p"] for r in out.values()])):
        out[k]["holm"] = float(p_)
    return out


TEST = open_role("test")
EV = evaluate(FITS, QHAT, TEST["panel"], TEST["panel"]["label"], hidden=0)
results["test"] = {m: {k: pl.t_interval(v[0]) for k, v in EV[m].items()} for m in METHODS}
results["coverage_by_day"] = {m: EV[m]["coverage"][0].tolist() for m in METHODS}
results["family"] = family_tests(EV)
PRODUCT = results["product"] = adopt(EV, results["family"])
print(f"injected panels of {results['test']['FLD']['score']['n']} test days; mean over days +- 95 % half-width")
for m in METHODS:
    r = results["test"][m]
    print(f"  {m:8s} score {r['score']['mean']:.3f} +- {r['score']['half']:.3f}   coverage {r['coverage']['mean']:.3f} +- {r['coverage']['half']:.3f}   half-width {r['half']['mean']:.3f}   rms error {r['mse']['mean'] ** 0.5:.4f}")
for k, r in results["family"].items():
    print(f"  {k:18s} {r['mean']:+.3f} +- {r['half']:.3f}   p {r['p']:.4f}, Holm {r['holm']:.4f}   detectable with 80 % power: {r['detectable']:.3f}")
print("adopted:", PRODUCT)
if np.isfinite(TEST["field"]["truth"]).all():
    AUD = evaluate(FITS, QHAT, TEST["field"], TEST["field"]["truth"], hidden=1)
    results["audit"] = {m: {k: pl.t_interval(v[0]) for k, v in AUD[m].items()} for m in METHODS}
    results["audit_family"] = family_tests(AUD)
    print("audit on vegetation, full interval (generated truth):")
    for m in METHODS:
        r = results["audit"][m]
        print(f"  {m:8s} score {r['score']['mean']:.3f} +- {r['score']['half']:.3f}   coverage {r['coverage']['mean']:.3f} +- {r['coverage']['half']:.3f}   half-width {r['half']['mean']:.3f}   rms error {r['mse']['mean'] ** 0.5:.4f}")

fig, ax = plt.subplots(figsize=(6.4, 3))
for i, (k, r) in enumerate(results["family"].items()):
    a, b_ = k.split(" - ")
    dd = EV[a]["score"][0] - EV[b_]["score"][0]
    ax.plot(dd, np.full(len(dd), i), "o", ms=4, mfc="none", color="0.5")
    ax.errorbar(r["mean"], i + 0.2, xerr=r["half"], fmt="s", ms=5, color="C0", capsize=3)
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(range(3)); ax.set_yticklabels(results["family"]); ax.invert_yaxis()
ax.set_xlabel("difference of interval scores (below zero: first is better); circles: days, square: mean with 95 % interval", fontsize=8)
ax.set_title("the family of three comparisons on the test days; generated frames" if CAMPAIGN_IS_STANDIN else "the family of three comparisons on the test days", fontsize=9); plt.tight_layout(); plt.show()

# %% [markdown]
# ## M5. Shift check and abstention
#
# Three gates, in this order, all fixed in M0:
# 1. **Support.** A flight is refused if its sun angle lies outside the range of the training flights by more than `sza_margin`, or a time beyond theirs.
# 2. **Null test.** The panels of the day give $T = $ mean of $s^2$. With $K$ calibration days the rank p-value is $(1 + \#\{j: T_j \ge T\})/(K + 1)$. The day is refused if it is at most `alarm_p`. For a day exchangeable with the calibration days $P(p \le a) \le a$.
# 3. **Requirement.** A patch is not reported if its half-width exceeds `h_max`. This is the reject option of Week 3.7 (Result 2) with the stated uncertainty in place of the conditional risk.
#
# Report for the test days and for each challenge: the share of patches refused by each gate, and coverage and error of what is left.

# %%
def gates(panel, field, fits, q, T_cal, train, method, **kw):
    """Index of the first gate that refuses each field patch (0: reported, 1: support, 2: null test, 3: requirement); (C, n). Also the half-width and F."""
    F_p, _, rows_p = learned(method, fits, panel["x"], **kw)
    T = pl.unit_means((F_p - panel["label"]) ** 2 / total(rows_p, VISIBLE), panel["day"])
    F, _, rows = learned(method, fits, field["x"], **kw)
    half = np.sqrt(q[method] ** 2 * total(rows, VISIBLE) + KP**2 * total(rows, HIDDEN))
    th, t = field["x"][..., pl.TH], field["x"][..., pl.T]
    lo, hi, t_max = (f(train["x"][..., c], axis=1, keepdims=True) for f, c in ((np.min, pl.TH), (np.max, pl.TH), (np.max, pl.T)))
    # >>> SOLUTION
    outside = (th < lo - CHOICES["sza_margin"]) | (th > hi + CHOICES["sza_margin"]) | (t > t_max)
    K = T_cal[method].shape[1]
    p_day = (1 + (T_cal[method][:, None, :] >= T[:, :, None]).sum(axis=2)) / (K + 1)
    alarm = (p_day <= CHOICES["alarm_p"])[:, field["day"]]
    gate = np.where(outside, 1, np.where(alarm, 2, np.where(half > CHOICES["h_max"], 3, 0)))
    # === STUB
    #| gate, p_day = ..., ...      # TODO
    # <<< END
    return gate, half, F, p_day


def gate_summary(gate, half, F, field):
    r = {name: float((gate == k).mean()) for k, name in enumerate(("reported", "support", "null test", "requirement"))}
    if np.isfinite(field["truth"]).all():
        e, ok = F - field["truth"], gate == 0
        r.update(coverage_all=float((np.abs(e) <= half).mean()), rmse_all=float(np.sqrt((e**2).mean())))
        if ok.any():
            r.update(coverage_reported=float((np.abs(e) <= half)[ok].mean()), rmse_reported=float(np.sqrt((e[ok] ** 2).mean())))
    return r


SETS = {"test": TEST, **{r.split(": ")[-1]: open_role(r) for r in sorted({f["role"] for f in ENTRIES if f.get("role")})}}
results["gates"], GATED = {}, {}
for name, s in SETS.items():
    gate, half, F, p_day = GATED[name] = gates(s["panel"], s["field"], FITS, QHAT, T_DAY, TRAIN["panel"], PRODUCT)
    results["gates"][name] = dict(gate_summary(gate, half, F, s["field"]), days=int(p_day.shape[1]), days_alarmed=int((p_day <= CHOICES["alarm_p"]).sum()), half_median=float(np.median(half)), above_requirement=float((half > CHOICES["h_max"]).mean()))
    print(f"{name:8s}", {k: round(v, 3) for k, v in results["gates"][name].items()})

# %% [markdown]
# **Checkpoint.** (i) Which gate refuses what? (ii) Why does the order of the gates matter at low sun? (iii) What may be said about the coverage of the patches that were reported?

# %% [markdown] solution
# **Answer.** (i) On the generated campaign support refuses every low-sun flight. The null test refuses two of the four hazy days; the other two are reported with the ordinary interval. On the test days it refuses two of fifteen, where at most one in sixteen is expected: with so few days that happens. Support takes 10 % and the requirement 8 % of the test patches.
#
# (ii) The scene is darker and the gain smaller there, so the stated half-width is *smaller* than in the season (median 0.089 against 0.145). The requirement alone would report all of it, with a correction that was extrapolated.
#
# (iii) The theorem covers all patches of an exchangeable day on average. After selection by half-width and by alarm it says nothing about the rest. In the audit 92 % of all and 98 % of the reported test patches are covered, which is a measurement on 15 days and not a guarantee.

# %% [markdown]
# ## M6. What drives the uncertainty
#
# Week 4.9, Result 4: in coordinates of independent causes the shares of a linear output are the squared rows of the budget. Which row leads depends on the **support**, the area or period that the number describes. For a mean over patches $i \in A$, an effect that is shared within a group $g$ adds linearly inside the group and in quadrature between groups:
# $$\mathbb V = \frac1{|A|^2}\sum_g\Big(\sum_{i \in A \cap g}a_i\Big)^2, \qquad a_i = \sqrt{\text{row}_i}\ \text{(all of one sign here)} .$$
# The correction is shared by everything that uses the same trained members: take the variance over members of the *mean* of $G_ic_m(x_i)$.
#
# **Write** `support_shares` for the adopted retrieval on the field patches of the test days: one patch, one flight (6 patches), one day, all test days.

# %%
SCOPE = {"signal noise": "patch", "reference noise": "patch", "haze drift": "day", "scale": "campaign", "session": "campaign", "path height": "flight"}        # the field has one pass per flight, so reference noise is private to a patch


def support_shares(table, fits, method, support):
    """Mean variance of each row for means over the given support ('patch', 'flight', 'day', 'campaign'). One campaign."""
    n = table["x"].shape[1]
    index = dict(patch=np.arange(n), flight=table["flight"], day=table["day"], campaign=np.zeros(n, int))
    _, G, rows = learned(method, fits, table["x"])
    A = (index[support] == np.unique(index[support])[:, None]).astype(float)        # (support, patch)
    size = A.sum(axis=1)
    # >>> SOLUTION
    out = {}
    for r, scope in SCOPE.items():
        B = (index[scope] == np.unique(index[scope])[:, None]).astype(float)        # (group, patch)
        out[r] = float(np.mean((((A[:, None] * B[None]) @ np.sqrt(rows[r][0])) ** 2).sum(axis=1) / size**2))
    if method == "FLD":
        # the unknown drift has one sign per flight, independent between flights
        B = (index["flight"] == np.unique(index["flight"])[:, None]).astype(float)
        out["correction"] = float(np.mean((((A[:, None] * B[None]) @ np.sqrt(rows["correction"][0])) ** 2).sum(axis=1) / size**2))
    else:
        out["correction"] = float(np.mean(np.var((fits[method](table["x"])[0] * G[0]) @ A.T / size, axis=0, ddof=1)))
    return out
    # === STUB
    #| raise NotImplementedError("TODO")      # {row: variance}, for the rows of SCOPE and 'correction'
    # <<< END


results["drivers"] = {}
ROWS = VISIBLE + HIDDEN
print(f"shares of the variance of {PRODUCT}, in % ; u in the unit of F")
print(f"{'support':10s} {'u':>7s} " + " ".join(f"{r:>15s}" for r in ROWS))
for s in ("patch", "flight", "day", "campaign"):
    w = support_shares(TEST["field"], FITS, PRODUCT, s)
    V = sum(w.values())
    results["drivers"][s] = dict(u=V**0.5, **{r: w[r] / V for r in ROWS})
    print(f"{s:10s} {V ** 0.5:7.4f} " + " ".join(f"{100 * w[r] / V:15.1f}" for r in ROWS))
fig, ax = plt.subplots(figsize=(6.4, 2.8))
left = np.zeros(4)
for i, r in enumerate(ROWS):
    h = np.array([results["drivers"][s][r] for s in results["drivers"]])
    ax.barh(range(4), h, left=left, color=plt.cm.tab10(i), edgecolor="w", label=r)
    left += h
ax.set_yticks(range(4)); ax.set_yticklabels([f"{s}: u = {results['drivers'][s]['u']:.3f}" for s in results["drivers"]]); ax.invert_yaxis(); ax.set_xlabel("share of the variance")
ax.legend(fontsize=6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0)); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) Name the leading row for one patch and for the mean of the campaign, and one action for each. (ii) The shares divide the *stated* variance. How could you find out whether they describe the *error*?

# %% [markdown] solution
# **Answer.** (i) For one patch haze drift leads (43 %), then signal noise (23 %): shorten the time since the reference, or average more frames. For the mean of all test days the calibration leads: scale 82 %. More flights do not reduce it; a second spectrometer calibration would.
#
# (ii) By intervention: remove one cause and look at the fall of the squared error. In the field this takes an experiment for every row. In the simulation it takes one switch (M7).

# %% [markdown]
# ## M7. What one campaign's numbers are worth
#
# The same analysis on the 40 simulated campaigns, each with its own calibration error, training, calibration and test days, and its own factor.
#
# 1. **The procedure.** Coverage for three choices of the exchangeable unit (patch, flight, day) and for the unscaled budget; mean over campaigns ± 95 % half-width. Once in the world of the budget, once with a haze drift three times the stated one throughout the campaign.
# 2. **The error bar of M4.** For each campaign, does the 95 % interval over test *days* contain (a) the mean difference over 150 further days of the same campaign, (b) the mean difference over all campaigns? Training and calibration days are redrawn between campaigns and held fixed within one.
# 3. **The explanation.** Switch off one source at a time in the vegetation of the test days and compare the fall of the squared error with the share stated by the budget, in the same two worlds. Then compare the stated uncertainty of means with their error.

# %%
SIM_KW = dict(u_scale=cp.U_SCALE)
fits, tp, tf, cal = SIM_FITS["day"], SIM["test"]["panel"], SIM["test"]["field"], SIM["calibration"]["panel"]
q_day, T_sim = calibrate(fits, cal, **SIM_KW)
# 1. units of calibration, for the repair and the network
results["units"] = {}
hazy = pl.inject(cp.simulate(ERR, 42, 423, haze=3.0)["panel"], 424)        # a second world: the haze of every day, also of training and calibration, is three times the stated one
hazy = {r: take(hazy, d) for r, d in SIM_ROLE.items()}
for m, f_, cal_, new in (("repair", fits, cal, tp), ("network", fits, cal, tp), ("repair in haze x3", fit(hazy["training"], seed=3), hazy["calibration"], hazy["test"])):
    F, _, rows = learned(m.split()[0], f_, cal_["x"], **SIM_KW)
    s = np.abs(F - cal_["label"]) / np.sqrt(total(rows, VISIBLE))
    F_t, _, rows_t = learned(m.split()[0], f_, new["x"], **SIM_KW)
    s_t = np.abs(F_t - new["label"]) / np.sqrt(total(rows_t, VISIBLE))
    for name, q in {"budget, k = 1.645": np.full((C_SIM, 1), KP), "patch": unit_quantile(s, np.arange(s.shape[1])), "flight": unit_quantile(s, cal["flight"]), "day": unit_quantile(s, cal["day"])}.items():
        cov = (s_t <= q).mean(axis=1)
        results["units"][f"{m}, {name}"] = dict(pl.t_interval(cov), q=float(np.median(q)), sd=float(cov.std(ddof=1)))
        print(f"{m:18s} {name:18s} factor {np.median(q):.2f}   coverage in new days {cov.mean():.3f} +- {results['units'][f'{m}, {name}']['half']:.3f}   sd between campaigns {cov.std(ddof=1):.3f}")

# 2. the error bar
ev = evaluate(fits, q_day, tp, tp["label"], hidden=0, **SIM_KW)
ev_f = evaluate(fits, q_day, tf, tf["truth"], hidden=1, **SIM_KW)
results["campaigns"], results["error_bar"] = {}, {}
for where, e_ in (("panels", ev), ("vegetation", ev_f)):
    results["campaigns"][where] = {m: {k: pl.t_interval(v.mean(axis=1)) for k, v in e_[m].items()} for m in METHODS}
    results["campaigns"][where]["family"] = {f"{a} - {b}": compare_days(e_[a]["score"].mean(axis=1), e_[b]["score"].mean(axis=1)) for a, b in CHOICES["family"]}
    print(where, {m: f"score {r['score']['mean']:.3f} +- {r['score']['half']:.3f}, coverage {r['coverage']['mean']:.3f} +- {r['coverage']['half']:.3f}" for m, r in results["campaigns"][where].items() if m != "family"})
    for k, r in results["campaigns"][where]["family"].items():
        print(f"   {k:18s} {r['mean']:+.4f} +- {r['half']:.4f}")
far = pl.inject(cp.simulate(ERR, 150, 421)["panel"], 422)           # 150 further days of every campaign: what the interval over days is about
ev_far = evaluate(fits, q_day, far, far["label"], hidden=0, **SIM_KW)
for a, b in CHOICES["family"]:
    d = ev[a]["score"] - ev[b]["score"]                              # (campaign, day)
    own_target = (ev_far[a]["score"] - ev_far[b]["score"]).mean(axis=1)
    t = [pl.t_interval(row) for row in d]
    means, se2, grand = d.mean(axis=1), np.mean([r["se"] ** 2 for r in t]), d.mean()
    results["error_bar"][f"{a} - {b}"] = r = dict(sd_between_campaigns=float(means.std(ddof=1)), rms_se_over_days=float(se2**0.5), covers=float(np.mean([abs(r["mean"] - grand) <= r["half"] for r in t])),
                                                  covers_own=float(np.mean([abs(r["mean"] - o) <= r["half"] for r, o in zip(t, own_target)])),
                                                  significant=float(np.mean([r["mean"] + r["half"] < 0 for r in t])), sd_days=float(d.std(axis=1, ddof=1).mean()))
    print(f"{a} - {b}: sd of the campaign means {r['sd_between_campaigns']:.4f}, standard error over days {r['rms_se_over_days']:.4f}; the 95 % interval contains the mean of further days of the same campaign in {100 * r['covers_own']:.0f} %, the mean over campaigns in {100 * r['covers']:.0f} % of the campaigns")
products = [adopt({m: {k: v[c:c + 1] for k, v in ev[m].items()} for m in METHODS}, family_tests(ev, c)) for c in range(C_SIM)]
results["adopted"] = {m: products.count(m) for m in METHODS}
print("adopted in", results["adopted"])

# %%
# 3. the explanation against interventions
SOURCES = {"signal noise": {}, "reference noise": {}, "haze drift": {}, "path height": {}, "scale": {}, "session": {}}


def intervene(method, **world):
    """Stated variance of every row, and the fall of the squared error on vegetation when its cause is removed: per campaign."""
    def mse(off, perfect=False):
        f = cp.simulate(cp.campaign_errors(C_SIM, 415, off=off), 15, 418, off=off, **world)["field"]
        F, _, rows = learned(method, fits, f["x"], **SIM_KW)
        if perfect:
            F = retrieve(f["x"], f["sun_only"], 0.0)[0]
        return ((F - f["truth"]) ** 2).mean(axis=1), rows
    base, rows = mse(())
    # >>> SOLUTION
    fall = {r: base - mse((r,))[0] for r in SOURCES} | {"correction": base - mse((), perfect=True)[0]}
    # === STUB
    #| fall = {}      # TODO: {source: base - squared error without it}, and 'correction' with the perfect one
    # <<< END
    return base, {r: v.mean(axis=1) for r, v in rows.items()}, fall


results["interventions"] = {}
for world, kw in (("as stated", {}), ("haze x3", dict(haze=3.0))):
    base, stated, fall = intervene("repair", **kw)
    V = sum(v.mean() for v in stated.values())
    results["interventions"][world] = dict(mse=pl.t_interval(base), stated_variance=float(V), rows={r: dict(stated=float(stated[r].mean() / V), found=float(fall[r].mean() / base.mean()), half=float(pl.t_interval(fall[r])["half"] / base.mean())) for r in ROWS})
    print(f"{world}: mean squared error over stated variance {base.mean() / V:.2f}")
    for r, v in results["interventions"][world]["rows"].items():
        print(f"   {r:16s} stated share {100 * v['stated']:5.1f} %   fall of the squared error {100 * v['found']:5.1f} +- {100 * v['half']:.1f} %")

# the stated uncertainty of means, against their error: V from support_shares, and the patch variance divided by the number of patches
results["supports"] = {}
F_v = learned("repair", fits, tf["x"], **SIM_KW)[0] - tf["truth"]
for s, per in (("patch", 1), ("flight", 6), ("day", 12), ("campaign", 180)):
    V, V_patch = [], []
    for c in range(C_SIM):
        one = {**tf, "x": tf["x"][c:c + 1]}
        f_c = {"repair": lambda x, c=c: pl.repair_members(fits["coef"][c:c + 1], x)}
        V.append(sum(support_shares(one, f_c, "repair", s).values())); V_patch.append(sum(support_shares(one, f_c, "repair", "patch").values()) / per)
    e2 = (F_v.reshape(C_SIM, -1, per).mean(axis=2) ** 2).mean(axis=1)        # patches are ordered by day and flight
    results["supports"][s] = dict(rms_error=float(e2.mean() ** 0.5), stated=float(np.mean(V) ** 0.5), divided_by_root_n=float(np.mean(V_patch) ** 0.5), half_of_squares=float(pl.t_interval(e2)["half"] / e2.mean()))
    print(f"mean over a {s:9s} rms error {results['supports'][s]['rms_error']:.4f} (+- {50 * results['supports'][s]['half_of_squares']:.0f} %)   stated {results['supports'][s]['stated']:.4f}   patch u / sqrt(n) {results['supports'][s]['divided_by_root_n']:.4f}")

# the gates, over campaigns
results["gates_sim"] = {}
for name, kw in (("test", None), ("low sun", dict(sza=(55.0, 65.0))), ("haze", dict(haze=4.0))):
    s = SIM["test"] if kw is None else (lambda t: dict(panel=pl.inject(t["panel"], 5), field=t["field"]))(cp.simulate(ERR, 15, 420, **kw))
    gate, half, F, p_day = gates(s["panel"], s["field"], fits, q_day, T_sim, SIM["training"]["panel"], "repair", **SIM_KW)
    results["gates_sim"][name] = dict(gate_summary(gate, half, F, s["field"]), days_alarmed=float((p_day <= CHOICES["alarm_p"]).mean()))
    print(f"{name:8s}", {k: round(v, 3) for k, v in results["gates_sim"][name].items()})

# %% [markdown]
# **Planning.** What can $D$ flying days support? For $D_t$ test days the minimum detectable difference at 80 % power follows from the standard deviation between days; for $K$ calibration days the largest level is $K/(K + 1)$ and the expected coverage lies between $1 - \alpha$ and about $1 - \alpha + 1/(K + 1)$ (brief, section 5B).

# %%
sd_days = results["error_bar"]["repair - FLD"]["sd_days"]
results["planning"] = {}
for D in (3, 5, 10, 15, 30):
    # >>> SOLUTION
    results["planning"][str(D)] = dict(detectable=float((stats.t.ppf(0.975, D - 1) + stats.t.ppf(0.80, D - 1)) * sd_days / D**0.5), largest_level=D / (D + 1))
    # === STUB
    #| results["planning"][str(D)] = dict(detectable=..., largest_level=...)      # TODO
    # <<< END
effect = -results["campaigns"]["panels"]["family"]["repair - FLD"]["mean"]
print(f"repair against FLD: difference over campaigns {-effect:+.3f}; sd between days {sd_days:.3f}")
print({D: {k: round(v, 3) for k, v in r.items()} for D, r in results["planning"].items()})

# %% [markdown]
# **Checkpoint.** (i) Does the unit matter here, and how much? (ii) The error bar over days holds the training and calibration days fixed. What does it miss? (iii) Where do the stated shares agree with the interventions, and what happens to the explanation when the haze is stronger than stated?

# %% [markdown] solution
# **Answer.** (i) In the world of the budget the unscaled interval of the repair covers 0.901 ± 0.009 of the injected labels in new days: nothing was wrong, and nothing needed calibration. The factor by days gives 0.962 at the price of a visible part that is 24 % wider; the bound allows up to 0.964. Calibration by patches gives 0.905 without any guarantee. With three times the haze the budget covers 0.662, by patches 0.896, by days 0.952. Calibration is an insurance against a wrong budget, and with 15 days its premium is visible.
#
# (ii) The change of the result with another set of training and calibration days. The campaign means of repair − FLD scatter by 0.029, the standard error over days is 0.016. The 95 % interval contains the mean of further days of the same campaign in 98 % of the 40 campaigns, and the mean over campaigns in 68 %. The interval is honest for its own question: these fitted retrievals, in new days of this campaign. The difference network − repair, unresolved in the one campaign of M4, is $+0.022 \pm 0.005$ over 40.
#
# (iii) With the stated haze every intervention agrees with its share within its 95 % interval, and the stated uncertainty agrees with the error of means over a flight, a day and a campaign; dividing the patch uncertainty by $\sqrt n$ gives 0.006 for the campaign mean, whose error is 0.035. With three times the haze the budget still states 45 % for it, while removing it lowers the squared error by 88 %, and the squared error is 4.4 times the stated variance. An explanation of a budget explains the budget. What raises the alarm is the null test on panels (M5), not the shares.

# %% [markdown]
# ## M8. The datasheet
#
# One page that travels with the map. It is filled by the program from `results`, so that no number is typed. The fields are those of `datasheet_template.md`; the week *Decisions, communication, standards, regulation* treats datasheets and decision rules in general, and this template does not depend on it.

# %%
def datasheet(r):
    """Markdown text of the datasheet from the results."""
    t, a, g, c, d = r["test"][r["product"]], r.get("audit", {}).get(r["product"]), r["gates"]["test"], r["campaign"], r["drivers"]
    lead = lambda s: max(ROWS, key=lambda k: d[s][k])
    th = TRAIN["panel"]["x"][..., pl.TH]
    # >>> SOLUTION
    few = "; day by day: " + ", ".join(f"{v:.2f}" for v in r["coverage_by_day"][r["product"]]) if t["coverage"]["n"] < 6 else ""        # a t interval over so few days says little, and has width zero if all agree
    lines = [
        ("Product", f"sun-induced fluorescence radiance at the O2-A band, mW m⁻² nm⁻¹ sr⁻¹, patches of {CHOICES['patch']} × {CHOICES['patch']} pixels"),
        ("Data", "GENERATED FRAMES, no instrument" if c["standin"] else "own flights"),
        ("Retrieval", f"FLD with a correction of the band depth: {r['product']}; trained on {c['days']['training']} days"),
        ("Interval", f"{100 * (1 - ALPHA):.0f} %, half-width √(q̂² u_vis² + {KP:.3f}² u_hid²), q̂ = {r['factors'][r['product']]:.2f} from {c['days']['calibration']} calibration days"),
        ("What the level means", "average over patches and days exchangeable with the calibration days, for the visible part; the hidden part rests on the effects table"),
        ("Validation on injected panels", f"{t['coverage']['n']} test days: coverage {t['coverage']['mean']:.2f} ± {t['coverage']['half']:.2f} (95 % interval over days), visible part only{few}"),
        ("Validation on vegetation", f"generated truth: coverage {a['coverage']['mean']:.2f} ± {a['coverage']['half']:.2f}; impossible on real flights without an independent measurement" if a else "none"),
        ("Domain", f"sun zenith angle {th.min() - CHOICES['sza_margin']:.0f}° to {th.max() + CHOICES['sza_margin']:.0f}°, up to {TRAIN['panel']['x'][..., pl.T].max():.1f} min after the reference; outside: no value"),
        ("Refused on the test days", f"{100 * g['support']:.0f} % by support, {100 * g['null test']:.0f} % by the null test of the day, {100 * g['requirement']:.0f} % by the half-width limit {CHOICES['h_max']:.2f}"),
        ("Main driver, one patch", f"{lead('patch')} ({100 * d['patch'][lead('patch')]:.0f} % of the stated variance, u = {d['patch']['u']:.3f})"),
        ("Main driver, campaign mean", f"{lead('campaign')} ({100 * d['campaign'][lead('campaign')]:.0f} %, u = {d['campaign']['u']:.3f}); do not divide patch uncertainties by √n"),
        ("Not tested", "scale, session, path height, spectral slope of vegetation, registration of the two cameras, filter response"),
        ("Do not use for", "flights without a reference and panels; single patches marked as refused; differences between campaigns without a common calibration"),
        ("Pre-registration", f"sha256 {r['sha256'][:16]}; deviations: none recorded"),
    ]
    # === STUB
    #| lines = [("Product", "TODO")]      # one (field, text) pair per field of datasheet_template.md
    # <<< END
    return "# Uncertainty datasheet\n\n| Field | Content |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in lines) + "\n"


results["datasheet"] = datasheet(results)
SHEET.write_text(results["datasheet"])
print(results["datasheet"])

# %% [markdown]
# **For your notes on your own instrument** (they become the discussion of the report).
# - How many flying days have a reference, panels at known times after it, and a record of the sun angle? Which level and which detectable difference does that give (M7, planning)?
# - Is the day your exchangeable unit, or do several days share a calibration, a filter setting or a crop stage?
# - Which rows of your effects table have been measured, and which are typed in from a data sheet or from this project?
# - Which statement on your datasheet would a user misread?

# %% [markdown] solution
# **Pointers.**
# - Most campaigns have too few days for a 90 % conformal statement. Then give the budget interval, the panel check per day, and the level $K/(K + 1)$ as the best available; do not pool patches to get a finite factor.
# - The unit is the largest group that shares an error which the labels contain. If a calibration is renewed every month, a new month is a new unit, and days say nothing about it.
# - Mark each row "measured", "certificate" or "assumed". The assumed rows belong into the limitations, with the measurement that would replace them.
# - Usually the level: "90 %" is read as a statement about each patch.

# %% [markdown]
# ## Save the results

# %%
results["opened"] = OPENED
save_results(results, HERE / "results.json")
