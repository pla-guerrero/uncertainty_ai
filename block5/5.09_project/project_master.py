# %% [markdown]
# # Project 5 — A flight plan that looks where the decision is open
#
# **Robotics capstone, two weeks, about 20 h.** The question: *in the same number of minutes, does a UAV that plans its own path deliver a better stress map than the pattern you already fly, and can the intervals on that map be trusted?* `brief.md` has the tasks and the acceptance criteria. This notebook is organised by its milestones M0 to M7.
#
# 1. Read `brief.md`, sections 1 to 5. Draft your pre-registration on `preregistration_template.md` **before** running M3.
# 2. Write every block marked `TODO`. `flightsim.py` holds what Week 5.4 already built: field, vehicle, lawnmower, greedy planner. Read it once.
# 3. The last cell writes `results.json`; `python -m pytest block5/5.09_project/tests/test_lab.py -q` marks it.
#
# **Everything here is simulated.** Field, camera, vehicle, costs and error sizes are assumed teaching values. Nothing in this notebook is evidence about a real flight; `brief.md`, section 6, says what would be.

# %%
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # thousands of small matrices: one thread is faster
import hashlib
import json
import sys
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import ndtr

HERE = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "flightsim.py").exists())
sys.path.insert(0, str(HERE))
import flightsim as fs
from uqcourse.labs import save_results

np.set_printoptions(precision=4, suppress=True)
results = {}
NC = fs.NC
# >>> SOLUTION
SEALED, SHEET = HERE / "solutions" / "preregistration.json", HERE / "solutions" / "reference_datasheet.md"
# === STUB
#| SEALED, SHEET = HERE / "preregistration.json", HERE / "datasheet.md"
# <<< END

# %% [markdown]
# ## M0. The choices, before the data
#
# `CHOICES` is the machine-readable half of your pre-registration. Everything that could be tuned after seeing a result is in it.
#
# | Key | Meaning |
# |---|---|
# | `T` | flight time in seconds, climbs, stops and turns included, for **both** flights |
# | `h` | threshold: a plot is stressed if its index exceeds it |
# | `c_fp`, `c_fn` | cost of treating a healthy plot, and of missing a stressed one |
# | `alpha` | 1 − level of all intervals |
# | `n_main` | fields of the primary comparison |
# | `n_side` | fields of each secondary case |
# | `n_cal` | simulated calibration fields |
# | `n_truth` | fields with ground truth that a real trial could supply |
# | `min_coverage` | below this coverage of the area interval a flight is not adopted |
# | `primary`, `test`, `rule` | the one comparison that decides, its test, and the adoption rule |
# | `worlds` | the wrong models in which the intervals are tested |
# | `pause`, `h_other`, `price` | three secondary cases, explained in M6 |

# %%
CHOICES = dict(T=240.0, h=0.8, c_fp=1.0, c_fn=3.0, alpha=0.10, n_main=300, n_side=100, n_cal=99, n_truth=19, min_coverage=0.85,
               primary="decision cost per plot, adaptive planner minus tuned lawnmower, paired by field",
               test="two-sided paired t test over fields, level 0.05",
               rule="fly the planner if the primary difference is below zero with p < 0.05 and its area interval covers at least min_coverage; otherwise fly the lawnmower",
               worlds={"patches 15 m": dict(ell=15.0), "path noise x3": dict(path=3 * fs.PATH), "offset x3": dict(u_offset=3 * fs.U_OFFSET), "displaced 6 m": dict(u_pos=6.0)},
               pause=3.0, h_other=0.0, price=0.03, seed=59)
T, H, CFP, CFN, ALPHA = (CHOICES[k] for k in ("T", "h", "c_fp", "c_fn", "alpha"))
KP = float(stats.norm.ppf(1 - ALPHA / 2))
BELIEF = fs.Belief(h=H)
results["settings"] = dict(CHOICES, treat_above=CFP / (CFP + CFN))
print(f"a plot is treated if its probability of stress exceeds {CFP / (CFP + CFN):.2f}")

# %% [markdown]
# ## M1. What a reading is worth
#
# Three errors are on a reading of plot $i$ from altitude $z$, $y = f_i + b + \varepsilon$:
#
# | Effect | Size | Shared by |
# |---|---|---|
# | pixel noise | $0.3\,z/10$ | nothing |
# | path between canopy and camera | $0.1\,(z/10)^2$ | nothing |
# | displacement on the ground, $\boldsymbol\delta = \mathbf p + z\boldsymbol\theta$ (Week 5.1, section 9) | $u_p = 1.5$ m and $u_\theta = 1°$ per axis | the flight |
# | calibration offset $b$ | 0.2 | the flight |
#
# The offset is a component of the state, so the map knows that averaging does not remove it. The displacement is turned into an index error by the gradient of the field. For a Matérn field with $\nu = 3/2$, unit variance and length $\ell$, the derivative along each axis has variance $3/\ell^2$ (take $-k''(0)$). To first order
# $$\sigma^2(z) = \Big(0.3\tfrac z{10}\Big)^2 + \Big(0.1\big(\tfrac z{10}\big)^2\Big)^2 + 2\cdot\frac3{\ell^2}\,\big(u_p^2 + z^2u_\theta^2\big).$$
# **This is an approximation**: the displacement is shared by all images of a flight, and the map treats its effect as independent between legs. M5 tests what that costs.
#
# Write `sigma2`, then compare its last term with the mean square of $f(\mathbf x + \boldsymbol\delta) - f(\mathbf x)$ in 400 drawn fields.

# %%
def sigma2(z, ell=BELIEF.ell, parts=False):
    """Variance that the map assumes for one reading at altitude z."""
    # >>> SOLUTION
    p = ((fs.PIXEL * z / 10) ** 2, (fs.PATH * (z / 10) ** 2) ** 2, 2 * 3 / ell**2 * (fs.U_POS**2 + (z * fs.U_TILT) ** 2))
    # === STUB
    #| p = (..., ..., ...)      # TODO: pixel, path, displacement
    # <<< END
    return p if parts else sum(p)


sample = [fs.Field(fs.World(), [CHOICES["seed"], 1, i]) for i in range(400)]
results["reading"] = {}
print("altitude  sd of a reading   shares: pixel, path, displacement   displacement term: formula, drawn fields")
for z in fs.ALTS:
    p = np.array(sigma2(z, parts=True))
    drawn = float(np.mean([np.mean((f.at(fs.XY + f.shift + z * f.tilt) - f.f) ** 2) for f in sample]))
    results["reading"][f"{z:.0f}"] = dict(sd=float(p.sum() ** 0.5), shares=(p / p.sum()).tolist(), formula=float(p[2]), drawn=drawn)
    print(f"{z:5.0f} m   {p.sum() ** 0.5:10.3f}   {np.round(p / p.sum(), 3)}   {p[2]:.4f}  {drawn:.4f}")
stressed = float(np.mean([np.mean(f.f > H) for f in sample]))
results["stressed_share"] = stressed
print(f"share of stressed plots over these fields: {stressed:.3f}")

# %% [markdown]
# **Checkpoint.** (i) At which altitude does the position matter most, relative to the rest? (ii) Which of the four effects can a longer flight reduce?

# %% [markdown] solution
# **Answer.** (i) At 10 m, where it is 13 % of the variance of a reading; at 40 m the path term dominates everything. In absolute terms it hardly changes with altitude, because 1° of tilt is 0.7 m at 40 m and the position offset of 1.5 m leads. The formula overstates the effect of the drawn fields by about 40 %: the plot mean is smoother than the field at a point, and the truth is interpolated between points 5 m apart. A cautious term, not an exact one.
#
# (ii) The first two. Offset and displacement belong to the flight. The offset is partly seen in the data, because the mean index of the field is known beforehand to be near zero; that is information from the prior, not from the camera.

# %% [markdown]
# ## M2. Objective and planner
#
# The product is a decision per plot. With $a = (m - h)/\sqrt v$ the probability of stress is $\Phi(a)$, and the cheaper action costs $\min\{c_\text{FP}\Phi(-a),\ c_\text{FN}\Phi(a)\}$. A leg that reduces $v$ to $v'$ has $\rho^2 = 1 - v'/v$, and by Week 5.4, Result 2, $a' = (a + \rho u)/\sqrt{1 - \rho^2}$ with $u \sim \mathcal N(0, 1)$. The expected cost after the leg is therefore
# $$C(a, \rho) = \mathbb E_u\min\big\{c_\text{FP}\,\Phi(-a'),\ c_\text{FN}\,\Phi(a')\big\},$$
# which is the expected cost after sample information of Week 1.12. Week 5.4 had $c_\text{FP} = c_\text{FN} = 1$.
#
# 1. `cost_after(a, rho)` by numerical integration. Check: with equal costs $C(0, \rho) = \arccos(\rho)/\pi$.
# 2. `make_gain(kind)`: the gain of a leg, summed over plots, for `"adaptive"` (current means), `"offline"` (known before take-off, measured from the prior) and `"variance"`.

# %%
def cost_after(a, rho, c_fp=CFP, c_fn=CFN):
    """C(a, rho) for scalars."""
    u = np.linspace(-8, 8, 1601)
    # >>> SOLUTION
    b = (a + rho * u) / np.sqrt(1 - rho**2)
    return float(np.sum(stats.norm.pdf(u) * np.minimum(c_fp * ndtr(-b), c_fn * ndtr(b))) * (u[1] - u[0]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


TAB = np.array([[cost_after(a, r) for r in np.linspace(0, 0.999, 161)] for a in np.linspace(-6, 6, 241)])


def cost_table(a, rho):
    """C(a, rho) for arrays that broadcast, by bilinear interpolation in the table."""
    i, j = np.clip((a + 6) * 20, 0, 239.999), np.clip(rho / 0.999 * 160, 0, 159.999)
    i0, j0 = i.astype(int), j.astype(int)
    p, q, n = i - i0, j - j0, TAB.shape[1]
    k = i0 * n + j0
    low, high = TAB.take(k), TAB.take(k + n)
    return (1 - p) * (low + q * (TAB.take(k + 1) - low)) + p * (high + q * (TAB.take(k + n + 1) - high))


def cost_now(a):
    return np.minimum(CFP * ndtr(-a), CFN * ndtr(a))


def rho_of(v, v_new):
    return np.sqrt(np.clip(1 - v_new / v, 0, 1))


def make_gain(kind, belief=BELIEF):
    """Function (m, v, V_new) -> gain of every candidate leg (rows of V_new)."""
    v0 = np.diag(fs.prior(belief)[1])[:NC].copy()
    a0 = -belief.h / np.sqrt(v0)
    if kind == "variance":
        return lambda m, v, V_new: np.sum(v - V_new, axis=1)
    if kind == "offline":
        return lambda m, v, V_new: np.sum(cost_table(a0, rho_of(v0, v)) - cost_table(a0[None], rho_of(v0, V_new)), axis=1)
    # >>> SOLUTION
    def adaptive(m, v, V_new):
        a = (m - belief.h) / np.sqrt(v)
        return np.sum(cost_now(a) - cost_table(a[None], rho_of(v, V_new)), axis=1)
    return adaptive
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


chk = [(a, r) for a in (-2.71, -0.52, 0.03, 1.33) for r in (0.05, 0.33, 0.71, 0.95)]
results["objective"] = dict(equal_costs_at_zero=cost_after(0.0, 0.6, 1, 1), arccos=float(np.arccos(0.6) / np.pi), table_gap=float(max(abs(cost_table(np.array([a]), np.array([r]))[0] - cost_after(a, r)) for a, r in chk)),
                            most_valuable_a=float(np.linspace(-6, 6, 241)[np.argmax(TAB[:, 0] - TAB[:, 80])]), indifferent_a=float(stats.norm.ppf(CFP / (CFP + CFN))))
print({k: round(v, 5) for k, v in results["objective"].items()})

# %% [markdown]
# **The pattern to beat.** The lawnmower gets the same tools as the planner: of 33 patterns (three altitudes, 2 to 12 lines) take the one with the smallest expected cost before take-off. Time left after one pass is used to fly it backwards.

# %%
def expected_cost(legs, belief=BELIEF):
    """Expected decision cost per plot of a flight that is fixed in advance."""
    v0, v = fs.variance_after(belief, legs, lambda z: sigma2(z, belief.ell))
    return float(cost_table(-belief.h / np.sqrt(v0), rho_of(v0, v)).mean())


def tune_lawnmower(T, belief=BELIEF):
    """(expected cost, altitude, lines, seconds of one pass, legs) of the best pattern for the flight time T."""
    # >>> SOLUTION
    rows = []
    for z in fs.ALTS:
        for n in range(2, fs.N + 1):
            legs, first = fs.pattern(fs.lawnmower(z, n), T)
            rows.append((expected_cost(legs, belief), z, n, first, legs))
    return min(rows, key=lambda r: r[0])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


PLANS = {}
results["before_takeoff"] = {}
for t in (90.0, T, 400.0):
    PLANS[t] = tune_lawnmower(t)
    off = fs.fly_planner(BELIEF, t, make_gain("offline"), sigma2)[2]
    results["before_takeoff"][f"{t:.0f}"] = r = dict(cost=PLANS[t][0], altitude=PLANS[t][1], lines=PLANS[t][2], one_pass=float(PLANS[t][3]), greedy_fixed=expected_cost(off))
    print(f"T = {t:3.0f} s: best pattern {r['lines']:2d} lines at {r['altitude']:.0f} m (one pass {r['one_pass']:.0f} s), expected cost {r['cost']:.4f}; greedy plan fixed before take-off {r['greedy_fixed']:.4f}")
prior_cost = float(cost_now(-H / np.sqrt(np.diag(fs.prior(BELIEF)[1])[:NC])).mean())
results["before_takeoff"]["no flight"] = prior_cost
print(f"without a flight {prior_cost:.3f}")

# %% [markdown]
# **One flight, one record.** `fly` runs one flight over one field and keeps everything that later milestones need. Write `area_interval`: the stressed area is $A = \frac1{144}\sum_i\mathbf 1\{f_i > h\}$. Draw 400 maps from the **joint** posterior of the plots and take the 5 % and 95 % quantiles of $A$. For comparison the function also returns the interval of somebody who adds the plots as if they were independent.

# %%
Z_DRAWS = np.random.default_rng(590).standard_normal((NC, 400))


def area_interval(m, P, h=H):
    """(low, high) from the joint posterior, (low, high) with independent plots, posterior mean: shares of the field."""
    p = ndtr((m[:NC] - h) / np.sqrt(np.diag(P)[:NC]))
    half = KP * np.sqrt(np.sum(p * (1 - p))) / NC
    # >>> SOLUTION
    draws = m[:NC, None] + np.linalg.cholesky(P[:NC, :NC] + 1e-10 * np.eye(NC)) @ Z_DRAWS
    A = (draws > h).mean(axis=0)
    joint = (float(np.quantile(A, ALPHA / 2, method="lower")), float(np.quantile(A, 1 - ALPHA / 2, method="higher")))
    # === STUB
    #| joint = ...      # TODO
    # <<< END
    return joint, (float(p.mean() - half), float(p.mean() + half)), float(p.mean())


def decide(m, P, f, h=H):
    """Realised cost per plot, stated cost per plot, share of plots with the less probable label, in that order."""
    p = ndtr((m[:NC] - h) / np.sqrt(np.diag(P)[:NC]))
    treat, s = p > CFP / (CFP + CFN), f > h
    return float(np.mean(CFP * (treat & ~s) + CFN * (~treat & s))), float(np.mean(np.minimum(CFP * (1 - p), CFN * p))), float(np.mean((p > 0.5) != s))


def record(m, P, field, seconds=T, promised=0.0, legs=()):
    f, sd = field.f, np.sqrt(np.diag(P)[:NC])
    joint, indep, mean = area_interval(m, P)
    cost, stated, wrong = decide(m, P, f)
    return dict(cost=cost, stated=stated, wrong=wrong, cost_other=decide(m, P, f, CHOICES["h_other"])[0], z=np.abs(f - m[:NC]) / sd, sd=float(sd.mean()), area=float(np.mean(f > H)), mean=mean, lo=joint[0], hi=joint[1],
                lo_i=indep[0], hi_i=indep[1], open=float(np.mean(np.abs(m[:NC] - H) < KP * sd)), seconds=seconds, promised=promised / NC, above_10=float(np.mean([w[2] > 10 for w, _ in legs])) if len(legs) else 0.0)


def flights(world, seed, n, T=T, belief=BELIEF, which=("lawnmower", "planner"), **kw):
    """Both flights over the same n fields. Returns {flight: {quantity: array over fields}}."""
    s2 = lambda z: sigma2(z, belief.ell)
    legs = tune_lawnmower(T, belief)[4]
    g, out = make_gain("adaptive", belief), {k: [] for k in which}
    for i in range(n):
        field = fs.Field(world, [CHOICES["seed"], seed, i])
        rng = [np.random.default_rng([CHOICES["seed"], seed, i, k]) for k in (1, 2)]
        if "lawnmower" in which:
            out["lawnmower"].append(record(*fs.fly_fixed(belief, legs, s2, field, rng[0]), field))
        if "planner" in which:
            m, P, legs_, sec, prom = fs.fly_planner(belief, T, g, s2, field, rng[1], **kw)
            out["planner"].append(record(m, P, field, sec, prom, legs_))
    return {k: {q: np.array([r[q] for r in v]) for q in v[0]} for k, v in out.items()}


field = fs.Field(fs.World(), [CHOICES["seed"], 2, 0])
m_l, P_l = fs.fly_fixed(BELIEF, PLANS[T][4], sigma2, field, np.random.default_rng(1))
m_p, P_p, legs_p, _, _ = fs.fly_planner(BELIEF, T, make_gain("adaptive"), sigma2, field, np.random.default_rng(2))
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
for ax, legs, m, P, title in ((axes[0], PLANS[T][4], m_l, P_l, "tuned lawnmower"), (axes[1], legs_p, m_p, P_p, "adaptive planner")):
    a = (m[:NC] - H) / np.sqrt(np.diag(P)[:NC])
    cls = np.where(a > KP, 2, np.where(a < -KP, 0, 1))
    im = ax.imshow(cls.reshape(fs.N, fs.N).T, origin="lower", extent=(0, fs.SIDE, 0, fs.SIDE), cmap=plt.get_cmap("Greys", 3), vmin=-0.5, vmax=3.0, alpha=0.8)
    ax.contour(fs._c, fs._c, field.f.reshape(fs.N, fs.N).T, levels=[H], colors="C3", linewidths=1.5)
    q = np.array([fs.START[:3]] + [w for w, _ in legs])
    ax.plot(q[:, 0], q[:, 1], "-", color="C0", lw=1)
    for z, mk in zip(fs.ALTS, ("o", "s", "^")):
        s = q[:, 2] == z
        ax.plot(q[s, 0], q[s, 1], mk, color="C0", ms=5, mfc="w", label=f"{z:.0f} m")
    ax.set(title=f"{title}, {T:.0f} s", xlabel="x / m")
axes[0].set_ylabel("y / m"); axes[1].legend(title="way-points at", fontsize=8, loc="upper right")
fig.suptitle("simulated field; light: healthy, mid: open at 90 %, dark: stressed; red: true boundary", fontsize=9); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) At which $a$ is a look worth most, and why is it not zero? (ii) Before take-off, which has the smaller expected cost, the tuned pattern or the greedy plan? What follows for the comparison that is worth making?

# %% [markdown] solution
# **Answer.** (i) Near $a = -0.67$, where the probability of stress is ¼ and both actions cost the same. A missed stressed plot is three times as expensive, so the planner looks at plots that are probably healthy but not healthy enough.
#
# (ii) The pattern for 240 s and 400 s, the greedy plan for 90 s, which is too short to cover the field. At the flight time of the primary comparison, greedy planning by itself wins nothing (as in Week 5.4, section 7). If the planner has an advantage there, it comes from using the readings, and that is measured by flying both over many fields.

# %% [markdown]
# ## M3. Pilot, power, seal
#
# A pilot on 40 fields, which are never used again, gives the scatter between fields. Write `compare`: the paired difference over **fields** with its interval, its p-value and the difference detectable with 80 % power (Week 4.13). The plots of a field share offset, displacement and path; they are not units.
#
# The pilot's own difference is printed. Do not change `CHOICES` because of it, or say that you did.

# %%
def compare(a, b):
    """Paired comparison a - b over fields."""
    d = np.asarray(a, float) - np.asarray(b, float)
    # >>> SOLUTION
    n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    return dict(n=n, mean=float(d.mean()), se=float(se), half=half, p=float(2 * stats.t.sf(abs(d.mean()) / se, n - 1)), sd=float(d.std(ddof=1)),
                detectable=float((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * se), first_better=float(np.mean(d < 0)), first_worse=float(np.mean(d > 0)))
    # === STUB
    #| raise NotImplementedError("TODO")      # keys n, mean, se, half, p, sd, detectable, first_better, first_worse
    # <<< END


def mean_ci(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=float(x.mean()), half=float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))))


pilot = flights(fs.World(), 3, 40)
results["pilot"] = compare(pilot["planner"]["cost"], pilot["lawnmower"]["cost"])
r = results["pilot"]
n_main = CHOICES["n_main"]
results["pilot"]["detectable_main"] = float((stats.t.ppf(0.975, n_main - 1) + stats.t.ppf(0.80, n_main - 1)) * r["sd"] / n_main**0.5)
print(f"pilot, {r['n']} fields: {r['mean']:+.4f} +- {r['half']:.4f}; sd between fields {r['sd']:.4f}. Detectable with {n_main} fields: {results['pilot']['detectable_main']:.4f} (the cost itself is about {pilot['lawnmower']['cost'].mean():.3f})")

# %%
def seal(choices, path):
    rounded = json.loads(json.dumps(choices), parse_float=lambda s: float(f"{float(s):.10g}"))  # the last digits differ between processors
    text = json.dumps(rounded, sort_keys=True)
    record_ = dict(choices=choices, sha256=hashlib.sha256(text.encode()).hexdigest())
    if path.exists():
        assert json.loads(path.read_text())["sha256"] == record_["sha256"], f"{path.name} holds other choices. Restore them, or record a deviation and seal under a new name."
    else:
        path.write_text(json.dumps(record_, indent=2))
    return record_["sha256"]


results["sha256"] = seal(CHOICES, SEALED)
print("sealed:", results["sha256"][:16])


def held_out(*a, **kw):
    """Flights over held-out fields: only with sealed and unchanged choices."""
    assert json.loads(SEALED.read_text())["choices"] == json.loads(json.dumps(CHOICES)), "the choices differ from the sealed ones: a deviation, to be reported"
    return flights(*a, **kw)


# %% [markdown]
# ## M4. The primary comparison
#
# 300 held-out fields, both flights 240 s. One primary number: the realised decision cost per plot, planner minus lawnmower. Two secondary views of the same flights: the share of plots with the wrong label at equal costs, and the **stated** cost. By the brief, section 5B (b), stated and realised cost have the same expectation if the model is right, and the stated one scatters less.

# %%
MAIN = held_out(fs.World(), 4, CHOICES["n_main"])
L, Q = MAIN["lawnmower"], MAIN["planner"]
results["main"] = dict(cost={k: mean_ci(v["cost"]) for k, v in MAIN.items()}, wrong={k: mean_ci(v["wrong"]) for k, v in MAIN.items()}, stated={k: mean_ci(v["stated"]) for k, v in MAIN.items()}, open={k: mean_ci(v["open"]) for k, v in MAIN.items()},
                       primary=compare(Q["cost"], L["cost"]), wrong_diff=compare(Q["wrong"], L["wrong"]), stated_diff=compare(Q["stated"], L["stated"]), optimism={k: compare(v["stated"], v["cost"]) for k, v in MAIN.items()}, planner_legs_above_10=float(Q["above_10"].mean()))
M = results["main"]
for k in MAIN:
    print(f"{k:10s} cost {M['cost'][k]['mean']:.4f} +- {M['cost'][k]['half']:.4f}   stated {M['stated'][k]['mean']:.4f}   wrong labels {100 * M['wrong'][k]['mean']:.2f} %   open plots {100 * M['open'][k]['mean']:.1f} %")
for name, key in (("PRIMARY: cost", "primary"), ("wrong labels", "wrong_diff"), ("stated cost", "stated_diff")):
    r = M[key]
    print(f"{name:14s} planner - lawnmower {r['mean']:+.4f} +- {r['half']:.4f}, p = {r['p']:.3g}, detectable {r['detectable']:.4f}; planner better on {100 * r['first_better']:.0f} %, worse on {100 * r['first_worse']:.0f} % of {r['n']} fields")
for k, r in M["optimism"].items():
    print(f"stated minus realised cost, {k}: {r['mean']:+.4f} +- {r['half']:.4f}")
print(f"the pattern flies at {PLANS[T][1]:.0f} m; the planner flies {100 * M['planner_legs_above_10']:.0f} % of its legs above 10 m")

# %% [markdown]
# **Checkpoint.** Write the result by the reporting rule of Week 4.13. Then answer: may the secondary comparison of stated costs replace the primary one?

# %% [markdown] solution
# **Answer.** Population: simulated fields drawn from the believed world, 240 s, the assumed camera, vehicle and costs. Unit: the field, 300. The planner costs 0.1191 per plot and the tuned lawnmower 0.1264: a paired difference of $-0.0073 \pm 0.0055$ (95 %), $p = 0.0096$, 5.8 % of the cost. Redrawn: field, offset, displacement, noise. Held fixed: kernel, threshold, costs, noise law, start corner, the tuned pattern. One comparison, so no correction. The planner was better on 50 % of the fields and worse on 40 %.
#
# Two cautions. The detectable difference, 0.0078, is larger than the estimate; a result that is significant in such a design tends to be too large. And the share of wrong labels did not change ($+0.07 \pm 0.29$ percentage points): what changed is which errors are made, not how many.
#
# The stated costs give $-0.0060 \pm 0.0023$, less than half the width. They may support the primary result and not replace it: their expectation equals that of the realised cost only if the model is right, and the map's treatment of the displacement is an approximation already here.

# %% [markdown]
# ## M5. Are the intervals valid?
#
# Two intervals are delivered. Per plot: $m_i \pm q\sqrt{v_i}$. For the stressed area: the joint interval of M2, widened by $w$ on both sides.
#
# **Factors from simulated fields.** From 99 calibration fields of the *believed* world, with the field as the unit:
# - $q$: Project 4's rule, the smallest $q$ at which the mean share of covered plots, summed over the 99 fields, reaches $(1 - \alpha)(99 + 1)$;
# - $w$: the score of a field is $\max(l - A, A - u)$, negative if the area is inside; $w$ is its $\lceil(1 - \alpha)(99 + 1)\rceil$-th smallest value. It may be negative, which would narrow the interval; take $w \ge 0$.
#
# **Worlds.** The 300 fields of M4, and 100 fields in each of four worlds that the map does not know: patches half as large, three times the path noise, three times the calibration offset, a displacement of 6 m.

# %%
def field_factor(z, alpha=ALPHA):
    """Smallest q with sum over fields of (share of plots with z <= q) >= (1 - alpha)(K + 1). z: (K, plots)."""
    K, n = z.shape
    need = ceil((1 - alpha) * (K + 1) * n - 1e-9)
    # >>> SOLUTION
    return float("inf") if need > K * n else float(np.sort(z, axis=None)[need - 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def area_widening(r, alpha=ALPHA):
    """Conformal widening of the area interval, one score per field."""
    s = np.sort(np.maximum(r["lo"] - r["area"], r["area"] - r["hi"]))
    # >>> SOLUTION
    k = ceil((1 - alpha) * (len(s) + 1) - 1e-9)
    return float("inf") if k > len(s) else max(0.0, float(s[k - 1]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


CAL = held_out(fs.World(), 5, CHOICES["n_cal"])
results["factors"] = {k: dict(q=field_factor(v["z"]), w=area_widening(v)) for k, v in CAL.items()}
print("factors from 99 simulated fields:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in results["factors"].items()}, f"(normal: {KP:.3f} and 0)")

WORLDS = {"as modelled": MAIN}
for j, (name, kw) in enumerate(CHOICES["worlds"].items()):
    WORLDS[name] = held_out(fs.World(**kw), 60 + j, CHOICES["n_side"])


def covered(r, q=KP, w=0.0, which=""):
    """Per field: share of plots covered; whether the area is covered."""
    return (r["z"] <= q).mean(axis=1), ((r["area"] >= r["lo" + which] - w - 1e-12) & (r["area"] <= r["hi" + which] + w + 1e-12)).astype(float)


results["coverage"] = {}
print(f"{'world':16s} {'flight':10s} {'plots, model':>14s} {'plots, calibr.':>15s} {'area, model':>14s} {'area, calibr.':>14s} {'area, indep.':>13s}   width of the area interval")
for name, W in WORLDS.items():
    for k, r in W.items():
        f = results["factors"][k]
        plots, area = covered(r)
        plots_c, area_c = covered(r, f["q"], f["w"])
        out = dict(plots=mean_ci(plots), area=mean_ci(area), plots_cal=mean_ci(plots_c), area_cal=mean_ci(area_c), area_indep=mean_ci(covered(r, which="_i")[1]), width=float(np.mean(r["hi"] - r["lo"])), bias=mean_ci(r["mean"] - r["area"]),
                   stated=float(r["stated"].mean()), cost=float(r["cost"].mean()))
        results["coverage"][f"{name}, {k}"] = out
        print(f"{name:16s} {k:10s} " + " ".join(f"{out[c]['mean']:6.3f} +- {out[c]['half']:.3f}" for c in ("plots", "plots_cal", "area", "area_cal", "area_indep")) + f"   {out['width']:.3f}")

# %% [markdown]
# **Calibration that saw the real world.** Suppose a trial supplies 19 fields with ground truth, from the world as it is. Recompute both factors from 19 random fields of each world and test on the others; repeat 400 times. The mean over repetitions shows what the theorem of section 5B promises for exchangeable fields; the scatter shows what one trial gives.

# %%
results["ground_truth"] = {}
rng = np.random.default_rng(595)
for name, W in WORLDS.items():
    r, n = W["planner"], len(W["planner"]["cost"])
    rep = []
    for _ in range(400):
        o = rng.permutation(n)
        a, b = ({q: v[s] for q, v in r.items()} for s in (o[:CHOICES["n_truth"]], o[CHOICES["n_truth"]:]))
        q, w = field_factor(a["z"]), area_widening(a)
        c = covered(b, q, w)
        rep.append((q, w, c[0].mean(), c[1].mean()))
    rep = np.array(rep)
    results["ground_truth"][name] = dict(q=float(np.median(rep[:, 0])), w=float(np.median(rep[:, 1])), plots=float(rep[:, 2].mean()), plots_low=float(np.quantile(rep[:, 2], 0.05)), area=float(rep[:, 3].mean()), area_low=float(np.quantile(rep[:, 3], 0.05)))
    print(f"{name:16s} planner, 19 fields with truth: " + "  ".join(f"{k} {v:.3f}" for k, v in results["ground_truth"][name].items()))

# the offset left out of the map, same readings of the lawnmower
NO_OFFSET = fs.replace(BELIEF, u_offset=0.0)
rows = []
for i in range(CHOICES["n_side"]):
    field = fs.Field(fs.World(), [CHOICES["seed"], 4, i])
    rows.append(record(*fs.fly_fixed(NO_OFFSET, PLANS[T][4], sigma2, field, np.random.default_rng([CHOICES["seed"], 4, i, 1])), field))
r = {q: np.array([x[q] for x in rows]) for q in rows[0]}
results["offset_ignored"] = dict(plots=mean_ci(covered(r)[0]), area=mean_ci(covered(r)[1]), area_with=mean_ci(covered({q: v[:CHOICES["n_side"]] for q, v in L.items()})[1]), width=float(np.mean(r["hi"] - r["lo"])), width_with=float(np.mean((L["hi"] - L["lo"])[:CHOICES["n_side"]])))
print("lawnmower, offset left out of the map:", {k: (round(v["mean"], 3) if isinstance(v, dict) else round(v, 3)) for k, v in results["offset_ignored"].items()})

# %% [markdown]
# **Checkpoint.** (i) Why do 99 calibration fields not help in the four wrong worlds? (ii) Which interval fails where, and in which direction? (iii) The path was chosen by the readings. Does that damage the coverage?

# %% [markdown] solution
# **Answer.** (i) They are drawn from the belief. They correct what the map approximates within its own model: the factor for the planner is 1.77 in place of 1.645. They know nothing of what the belief leaves out.
#
# (ii) Per plot, both flights' intervals are too narrow in every wrong world. The planner's calibrated coverage falls from 0.92 to between 0.71 and 0.81, the lawnmower's from 0.91 to between 0.67 and 0.88. The largest gap between the two flights is under the wrong noise law, 0.79 against 0.88: the planner flies 89 % of its legs above 10 m, where the understated path term matters, and the pattern flies at 10 m. The area interval stays between 0.85 and 0.92 in three of the worlds and falls to 0.56 and 0.60 when the offset is three times the stated one: an error shared by all plots does not average out of a sum. For the same reason the interval that adds plots as independent covers 0.44 when everything else is right, and a map without the offset covers 0.57 instead of 0.93.
#
# With 19 fields of ground truth from the right world the mean coverage is back at 0.94 to 0.95 per plot and 0.90 to 0.95 for the area, at the price of factors up to 3.3. One trial can still be unlucky: with the large offset, 5 % of the trials give an area coverage below 0.77.
#
# (iii) No. Before calibration 0.891 for the planner and 0.894 for the pattern. Given the readings, the path carries no further information about the field (brief, section 5B (a)).

# %% [markdown]
# ## M6. What the planner is made of, and when to fly the pattern
#
# **Ablation.** 100 held-out fields of their own, five flights over each. Family of four: each variant minus the full planner, Holm.
# - *fixed plan*: the same objective, planned before take-off;
# - *variance*: the objective is the variance (the readings cannot matter: Week 5.4, Result 1);
# - *20 m only*: adaptive without the choice of altitude;
# - *survey first*: two lines at 40 m, then adaptive.

# %%
def holm(p):
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    o, out = np.argsort(p), np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return out


SURVEY = tuple(fs.lawnmower(40.0, 2))
low = fs.replace(BELIEF, alts=(20.0,))
n = CHOICES["n_side"]
AB = {"full planner": held_out(fs.World(), 70, n, which=("planner",))["planner"]}
# >>> SOLUTION
AB["20 m only"] = held_out(fs.World(), 70, n, belief=low, which=("planner",))["planner"]
AB["survey first"] = held_out(fs.World(), 70, n, which=("planner",), first=SURVEY)["planner"]
for name, kind in (("fixed plan", "offline"), ("variance", "variance")):
    legs = fs.fly_planner(BELIEF, T, make_gain(kind), sigma2)[2]
    rec = []
    for i in range(n):
        field = fs.Field(fs.World(), [CHOICES["seed"], 70, i])
        rec.append(record(*fs.fly_fixed(BELIEF, legs, sigma2, field, np.random.default_rng([CHOICES["seed"], 70, i, 2])), field))
    AB[name] = {q: np.array([x[q] for x in rec]) for q in rec[0]}
# === STUB
#| # TODO: AB["20 m only"], AB["survey first"] with held_out(...); AB["fixed plan"], AB["variance"] with fs.fly_planner (no field), then fs.fly_fixed on the same fields
# <<< END
results["ablation_same_path"] = bool([w for w, _ in fs.fly_planner(BELIEF, T, make_gain("offline"), sigma2)[2]] == [w for w, _ in fs.fly_planner(BELIEF, T, make_gain("variance"), sigma2)[2]])
print("fixed plan and variance fly the same way-points:", results["ablation_same_path"])
results["ablation"] = {k: dict(compare(v["cost"], AB["full planner"]["cost"]), stated_diff=compare(v["stated"], AB["full planner"]["stated"])) for k, v in AB.items() if k != "full planner"}
for (k, r), p in zip(results["ablation"].items(), holm([r["p"] for r in results["ablation"].values()])):
    r["holm"] = float(p)
    print(f"{k:13s} minus full planner: cost {r['mean']:+.4f} +- {r['half']:.4f}, Holm p {p:.3f}; stated cost {r['stated_diff']['mean']:+.4f} +- {r['stated_diff']['half']:.4f}")

# %% [markdown]
# **Regimes.** Nine secondary cases, one Holm family, planner minus lawnmower; the pattern is tuned again wherever the *belief* or the time changes:
# - known to both: flight times of 90 s and 400 s; patches of 15 m, known; a pause of 3 s before every leg that the planner chooses (computing, hovering, data link);
# - the threshold is set to 0 after landing, for the flights of M4;
# - the four wrong worlds of M5.
#
# **A rule before take-off.** Under the belief, stated and realised costs have the same mean. So simulate both flights on the ground, compare the *stated* costs, and fly the planner only if the 95 % interval of the difference lies below zero. The rule can be applied to the cases that the belief contains. Write `verdict`, which returns `"planner"`, `"lawnmower"` or `"open"` for an interval.

# %%
def verdict(r):
    # >>> SOLUTION
    return "planner" if r["mean"] + r["half"] < 0 else "lawnmower" if r["mean"] - r["half"] > 0 else "open"
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


CASES = {"90 s": held_out(fs.World(), 80, n, T=90.0), "400 s": held_out(fs.World(), 81, n, T=400.0), "patches 15 m, known": held_out(fs.World(ell=15.0), 82, n, belief=fs.Belief(ell=15.0, h=H)),
         "pause 3 s": held_out(fs.World(), 83, n, overhead=CHOICES["pause"])}
results["regimes"] = {}
for name, W in {**CASES, "threshold changed": MAIN, **{f"wrong: {k}": v for k, v in WORLDS.items() if k != "as modelled"}}.items():
    key = "cost_other" if name == "threshold changed" else "cost"
    r = compare(W["planner"][key], W["lawnmower"][key])
    r.update(lawnmower=float(W["lawnmower"][key].mean()), planner=float(W["planner"][key].mean()), by_cost=verdict(r))
    if name in CASES:
        s = compare(W["planner"]["stated"], W["lawnmower"]["stated"])
        r.update(stated=dict(mean=s["mean"], half=s["half"]), before_takeoff=verdict(s))
    results["regimes"][name] = r
for (name, r), p in zip(results["regimes"].items(), holm([r["p"] for r in results["regimes"].values()])):
    r["holm"] = float(p)
    extra = f"   stated {r['stated']['mean']:+.4f} +- {r['stated']['half']:.4f} -> rule: {r['before_takeoff']}" if "stated" in r else ""
    print(f"{name:22s} lawnmower {r['lawnmower']:.4f}  difference {r['mean']:+.4f} +- {r['half']:.4f}  Holm p {p:.3f}{extra}")

fig, ax = plt.subplots(figsize=(7, 3.6))
rows = {"PRIMARY, 240 s": results["main"]["primary"], **results["regimes"]}
base = {"PRIMARY, 240 s": results["main"]["cost"]["lawnmower"]["mean"], **{k: r["lawnmower"] for k, r in results["regimes"].items()}}
for i, (k, r) in enumerate(rows.items()):
    ax.errorbar(100 * r["mean"] / base[k], i, xerr=100 * r["half"] / base[k], fmt="s", color="C0" if i else "k", ms=5, capsize=3)
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.invert_yaxis()
ax.set_xlabel("difference of cost, planner minus lawnmower, % of the lawnmower's cost; 95 % interval over fields", fontsize=8)
ax.set_title("simulated fields; left of zero: the planner is better", fontsize=9); plt.tight_layout(); plt.show()

# %% [markdown]
# **When does a further leg pay?** (Weeks 4.14 and 5.5.) Let a second of flight cost `price`, in the unit of $c_\text{FP}$. The planner stops when its best leg promises less than that per second. Compare the total $144\,\bar c + \text{price}\cdot t$ with two alternatives on the same fields: the planner that always flies 240 s, and the lawnmower at the flight time that minimises its expected total before take-off.

# %%
price = CHOICES["price"]
totals = lambda r: NC * r["cost"] + price * r["seconds"]
grid = np.arange(40.0, 401.0, 20.0)
exp_total = [NC * tune_lawnmower(t)[0] + price * t for t in grid]
T_STAR = float(grid[int(np.argmin(exp_total))])
stop = held_out(fs.World(), 90, n, T=400.0, which=("planner",), price=price)["planner"]
always = held_out(fs.World(), 90, n, which=("planner",))["planner"]
pat = held_out(fs.World(), 90, n, T=T_STAR, which=("lawnmower",))["lawnmower"]
pat["seconds"] = np.full(n, T_STAR)
results["stopping"] = dict(price=price, T_star=T_STAR, seconds=mean_ci(stop["seconds"]), seconds_range=[float(stop["seconds"].min()), float(stop["seconds"].max())], total={k: mean_ci(totals(r)) for k, r in (("stop", stop), ("240 s", always), ("pattern", pat))},
                           minus_240=compare(totals(stop), totals(always)), minus_pattern=compare(totals(stop), totals(pat)), promised=float(stop["promised"].mean()), gained=float(prior_cost - stop["cost"].mean()))
s = results["stopping"]
print(f"stops after {s['seconds']['mean']:.0f} s on average ({s['seconds_range'][0]:.0f} to {s['seconds_range'][1]:.0f}); best fixed time of the pattern {T_STAR:.0f} s")
print("total:", {k: f"{v['mean']:.1f} +- {v['half']:.1f}" for k, v in s["total"].items()}, f"; stop minus 240 s {s['minus_240']['mean']:+.2f} +- {s['minus_240']['half']:.2f}; stop minus pattern {s['minus_pattern']['mean']:+.2f} +- {s['minus_pattern']['half']:.2f}")

# %% [markdown]
# **Checkpoint.** (i) Which parts of the planner are shown to matter? (ii) Name the cases in which the lawnmower is better, those in which the planner is, and those in which you do not know. What would you have been told before take-off? (iii) What did stopping change?

# %% [markdown] solution
# **Answer.** (i) By the realised cost, none of the variants differs from the full planner after correction. The estimates: $+0.0110 \pm 0.0100$ without adapting, $+0.0084 \pm 0.0108$ with a survey first, $+0.0010 \pm 0.0035$ at 20 m only. The stated costs, which hold under the model, resolve the first two and not the third: using the readings matters, the choice of altitude hardly does, because the planner lives at 20 m anyway. *Fixed plan* and *variance* turned out to be **the same flight**: before take-off all plots have the same mean and nearly the same variance, and both objectives chose the same way-points. The family has three members, and Holm over four is slightly too strict.
#
# (ii) The lawnmower is better where the patches are small and known to be ($+0.0149 \pm 0.0102$), where the threshold is changed after landing ($+0.0178 \pm 0.0071$) and where the path noise is three times the stated one ($+0.0418 \pm 0.0142$, 29 % of the cost). The planner is resolved in none of the nine cases after correction. The other six are unknown, not equal. The rule before take-off advises the pattern for small patches and the planner for 90 s and 400 s, and leaves the pause open. It cannot warn of the wrong noise law or of the changed threshold, which are the two largest losses: they are not in the belief.
#
# (iii) The flights last between 94 s and 334 s, 206 s on average. The total is not resolved from that of 240 s for every field ($-0.57 \pm 0.76$), nor from the pattern flown for its best fixed time of 200 s ($+0.49 \pm 1.25$). Spending the minutes where they are needed is a sound idea whose gain this experiment did not show.

# %% [markdown]
# ## M7. Verdict, trial plan, datasheet
#
# **Verdict.** Apply the sealed rule.
#
# **Trial.** A real trial has few fields. For $n$ fields flown with both flights, compute the detectable difference from the scatter found in M4, as a share of the lawnmower's cost, and the number of fields needed for a difference of 10 %, 20 % and 30 %. Ground truth of a plot is itself uncertain and is not in this calculation.

# %%
# >>> SOLUTION
p_ = results["main"]["primary"]
adopted = "planner" if p_["mean"] < 0 and p_["p"] < 0.05 and results["coverage"]["as modelled, planner"]["area"]["mean"] >= CHOICES["min_coverage"] else "lawnmower"
# === STUB
#| adopted = ...      # TODO: the sealed rule
# <<< END
results["adopted"] = adopted
sd, base_cost = results["main"]["primary"]["sd"], results["main"]["cost"]["lawnmower"]["mean"]
power = lambda n: (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * sd / n**0.5 / base_cost
results["trial"] = dict(detectable={str(n_): float(power(n_)) for n_ in (4, 6, 10, 20)}, fields={str(s_): int(next(k for k in range(3, 5000) if power(k) <= s_ / 100)) for s_ in (10, 20, 30)})
print("sealed rule:", adopted)
print("detectable difference, share of the cost:", {k: round(v, 2) for k, v in results["trial"]["detectable"].items()}, " fields needed for 10, 20, 30 %:", results["trial"]["fields"])


def datasheet(r):
    """Markdown text of the datasheet for maps of the adopted flight, from the results."""
    k = r["adopted"]
    c, f, m = r["coverage"][f"as modelled, {k}"], r["factors"][k], r["main"]
    worst = lambda q: min(((name, r["coverage"][f"{name}, {k}"][q]["mean"]) for name in CHOICES["worlds"]), key=lambda x: x[1])
    b = r["before_takeoff"][f"{T:.0f}"]
    rival = "lawnmower" if k == "planner" else "planner"
    found = [f"{name} (+{100 * abs(v['mean']) / v[rival]:.0f} %)" for name, v in r.get("regimes", {}).items() if v["by_cost"] == rival and v["holm"] < 0.05]
    other = (f"{rival}; extra cost of the {k}: " + "; ".join(found) if found else "no case resolved") if "regimes" in r else "not examined"
    # >>> SOLUTION
    lines = [
        ("Product", f"map of stressed plots (10 m, index above {H}), treated if the probability of stress exceeds {r['settings']['treat_above']:.2f}; stressed area as a share of the field"),
        ("Data", "SIMULATED FIELDS, no aircraft, no camera"),
        ("Flight", f"{k}, {T:.0f} s including climb, stops and turns, return flight not counted" + (f"; {b['lines']} lines at {b['altitude']:.0f} m, tuned before take-off" if k == "lawnmower" else "; the path depends on the readings")),
        ("Interval per plot", f"90 %, m ± {f['q']:.2f} sd; factor from {CHOICES['n_cal']} simulated fields of the believed world"),
        ("Interval of the area", f"90 %, from the joint posterior, widened by {f['w']:.3f}; mean width before widening {c['width']:.3f} of the field"),
        ("What the level means", "average over fields of the believed world; for plots also over the plots of a field. No promise for a single field"),
        ("Validation, model right", f"{c['plots']['n']} simulated fields: plots {c['plots_cal']['mean']:.3f} ± {c['plots_cal']['half']:.3f}, area {c['area_cal']['mean']:.3f} ± {c['area_cal']['half']:.3f} (95 % intervals over fields)"),
        ("Validation, model wrong", f"lowest coverage among {len(CHOICES['worlds'])} wrong worlds: plots {worst('plots_cal')[1]:.2f} ({worst('plots_cal')[0]}), area {worst('area_cal')[1]:.2f} ({worst('area_cal')[0]}); {CHOICES['n_side']} fields each"),
        ("Validation on real fields", "none"),
        ("When the other flight is better", other),
        ("Decision cost", f"{m['cost'][k]['mean']:.3f} ± {m['cost'][k]['half']:.3f} per plot, a treated healthy plot costing {CFP:.0f} and a missed stressed one {CFN:.0f}; planner minus lawnmower {m['primary']['mean']:+.4f} ± {m['primary']['half']:.4f}"),
        ("Assumed, not measured", f"patch size {BELIEF.ell:.0f} m; noise against altitude; calibration offset {fs.U_OFFSET}; displacement {fs.U_POS} m and 1° per axis; speeds and turns; both costs"),
        ("Do not use for", "another threshold than the stated one without new validation; adding plots as if independent; fields with smaller patches than assumed; any statement about a real flight"),
        ("Pre-registration", f"sha256 {r['sha256'][:16]}; deviations: none recorded"),
    ]
    # === STUB
    #| lines = [("Product", "TODO")]      # one (field, text) pair per field of datasheet_template.md
    # <<< END
    return "# Uncertainty datasheet\n\n| Field | Content |\n|---|---|\n" + "\n".join(f"| {a} | {b_} |" for a, b_ in lines) + "\n"


results["datasheet"] = datasheet(results)
SHEET.write_text(results["datasheet"])
print(results["datasheet"])

# %% [markdown]
# **For your notes on your own flights** (they become section 7 of the report).
# - Which pattern do you fly today, and how many seconds of it are turns and climbs?
# - Could you measure $\sigma(z)$ with one afternoon of hovering over a panel and a homogeneous plot at three altitudes? Which of the four effects would that show, and which not?
# - Who sets the threshold, and when: before the flight or after seeing the map?
# - What would serve as ground truth for a plot, and how uncertain is it?

# %% [markdown] solution
# **Pointers.**
# - Time one pass from the log file, not from the plan.
# - Repeated images at one place show pixel noise and the part of the path that varies between images. Offset and displacement are common to the series and do not show; they need a reference and surveyed ground targets.
# - If the threshold is set afterwards, the objective of the planner is undefined. Plan for the variance, or fly the pattern.
# - If the ground truth has an error of its own, disagreement with the map contains it. Estimate it by sampling some plots twice.

# %% [markdown]
# ## Save the results

# %%
save_results(results, HERE / "results.json")
