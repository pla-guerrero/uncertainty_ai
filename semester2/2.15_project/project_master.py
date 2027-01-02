# %% [markdown]
# # Project 2 — The retrieval budget, three ways
#
# **Two weeks, about 20 h.** The question: *what does a 90 % interval for the retrieved $F$ guarantee when it comes from a GUM budget, from a posterior, or from conformal calibration, and which of the three statements can be defended for this instrument?* `brief.md` states the required analyses and their acceptance criteria; this notebook is a scaffold organised by the milestones M0 to M7 of the brief. It runs end to end on the synthetic stand-in and on your own data, as far as your data have the products.
#
# How to work with it:
#
# 1. Read `brief.md` and fill in your own version of the statement table (M0) before running anything.
# 2. Write every function marked `TODO`. Restructure freely, as long as `results.json` keeps the keys that `tests/test_lab.py` reads.
# 3. The last cell writes `results.json`; `python -m pytest semester2/2.15_project/tests/test_lab.py -q` marks it.
#
# **Input.** The `results.json` of your Project 1: noise model, calibration posterior with its covariance, sizes of the assumed effects, and the budget. Run that notebook first. Nothing of it is re-derived here.
#
# **Three kinds of evidence, kept apart.**
# - *The stand-in's flights*: generated frames with known truth. They contain noise, one calibration error and the filter shift with angle. They are **one** flight with a reference.
# - *The simulated campaign* (from M4 on): many flights drawn from the full budget of Project 1. It is a teaching model in which, by construction, the budget is right unless a cell says otherwise. It shows what each interval does under stated conditions; it is not evidence about an instrument.
# - *Your data*, if `UQCOURSE_DATA` is set.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import uqcourse
from uqcourse import data
from uqcourse.evaluation import coverage, interval_score
from uqcourse.labs import load_results, save_results

rng = np.random.default_rng(215)
np.set_printoptions(precision=4, suppress=True)
results = {}

CAMS = ("in", "out")
ALPHA = 0.10                                  # all intervals of the project are 90 % intervals
KP = float(stats.norm.ppf(1 - ALPHA / 2))     # 1.645, the normal coverage factor
PLOT = 16                                     # a plot is a block of PLOT x PLOT pixels, as in Project 1
N_DRAWS = 4000                                # Monte Carlo draws of the GUM route
MAX_WINDOW = (96, 128)                        # as in Project 1
F_PRIOR = (1.0, 1.0)                          # assumed prior of F: mean and standard deviation (Week 2.4)
STANDIN = data.using_standin()

P1_DIR = Path(uqcourse.__file__).resolve().parents[1] / "semester1" / "1.15_project"
P1 = load_results(P1_DIR)                     # fails with a message if Project 1 has not been run
print("using the synthetic stand-in" if STANDIN else f"using your data at {data.data_root()}")
if P1["standin"] != STANDIN:
    print("WARNING: Project 1's results.json comes from", "the stand-in" if P1["standin"] else "own data", "and this run does not. Re-run Project 1 on the same data.")

# %% [markdown]
# ## M0. Inputs, and the statement table before the numbers
#
# Write, on paper, one row per method with five entries: what the interval **conditions on**; the **assumption** under which it covers; over what the coverage **averages**; what **breaks** it; what **evidence** you have for the assumption. You will revise it in M7. The cell below only loads the inputs.

# %%
A1 = P1["assumed"]
U_SCALE = P1["data"]["u_scale"]
U_SESSION = A1["tau_session"] * np.sqrt(1 + 1 / A1["n_sessions"])
HALF_TIME = A1["drift_rel_per_min"] * A1["dt_max_min"]            # half-width of the rectangular term "time since reference"
NOISE = {c: (P1["noise"][c]["read_noise"] ** 2, P1["noise"][c]["K"]) for c in CAMS}


def noise_var(cam, S):
    """Temporal variance (DN^2) of one pixel in one frame at signal S above dark: the noise model of Project 1."""
    read, K = NOISE[cam]
    return read + K * np.clip(S, 0.0, None)


manifest = data.load_manifest()
flights = {f["name"]: f for f in manifest.get("flights", [])}
REF_FLIGHTS = [n for n, f in flights.items() if f.get("reference")]
levels = data.load_calibration(manifest)
DARK = {c: float(np.mean([lv.dark_level() for lv in levels if lv.camera == c])) for c in CAMS}


def central(shape, roi=(slice(None), slice(None))):
    """Central window of whole plots, at most MAX_WINDOW, inside `roi` (as in Project 1)."""
    out = []
    for n, sl, m in zip(shape, roi, MAX_WINDOW):
        lo, hi, _ = sl.indices(n)
        size = min(hi - lo, m)
        size -= size % PLOT if size >= PLOT else 0
        start = lo + (hi - lo - size) // 2
        out.append(slice(start, start + size))
    return tuple(out)


def target_signals(name, win):
    """Mean dark-corrected signal per pixel over the frames of a flight, and the number of frames."""
    fr = data.load_flight_frames(name, manifest)
    return {c: fr[c][(slice(None),) + win].astype(float).mean(axis=0) - DARK[c] for c in CAMS}, len(fr["in"])


def truth_map(name, win):
    path = data.data_root() / name / "truth_fluorescence.npy"
    return np.load(path)[win] if path.exists() else None


results["standin"] = STANDIN
results["settings"] = dict(alpha=ALPHA, plot_size=PLOT, n_draws=N_DRAWS, prior_F=list(F_PRIOR), coverage_factor=KP)
results["input"] = dict(project1_standin=P1["standin"], n_reference_flights=len(REF_FLIGHTS), u_scale=U_SCALE, u_session=float(U_SESSION),
                        half_time=float(HALF_TIME), u_flat=A1["u_flat"], u_height_m=A1["u_height_m"],
                        u_pixel=P1["budget"].get("reference", {}).get("full", {}).get("total_pixel"),
                        u_plot=P1["budget"].get("reference", {}).get("full", {}).get("total_plot"))
for k, v in results["input"].items():
    print(f"{k:22s} {v}")
print(f"flights with a non-fluorescent reference: {len(REF_FLIGHTS)}; a 90 % conformal interval over flights needs at least {int(np.ceil(1 / ALPHA)) - 1}")

# %% [markdown]
# ## M1. The GUM interval
#
# **Measurement model** (the reference route of Project 1), with $S'_k = S_k - \alpha_k$ and $\rho$ the fitted map of the reference's signal ratio:
# $$F = \frac{S'_\text{in} - \rho\,S'_\text{out}}{\beta_\text{in} - \rho\,\beta_\text{out}} .$$
# Rebuild it compactly, with one vector `phi` of scalar influence quantities: $(\alpha_\text{in}, \beta_\text{in}, \alpha_\text{out}, \beta_\text{out}, e_\text{session}, e_\text{time}, dh, \text{surface coefficients})$. You may copy from your Project 1. Two budgets, as there: **exercised** (only effects that the stand-in's frames contain) and **full** (with the assumed rows).
#
# **Two intervals.** (i) $\hat F \pm 1.645\,u(F)$ from the law of propagation. (ii) The 5 % and 95 % quantiles of the Monte Carlo draws (JCGM 101), which do not assume that the result is normal. The leading plot-level row is rectangular, so the two could differ.
#
# **Acceptance.** $u(F)$ per pixel and per plot agrees with Project 1 within 2 %; the half-width of (ii) over that of (i) is reported.

# %%
def surface(shape, degree):
    """Design matrix of a polynomial surface of total degree `degree`."""
    y, x = np.mgrid[-1:1:shape[0] * 1j, -1:1:shape[1] * 1j]
    return np.stack([(x**i * y**j).ravel() for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)


def fit_reference(frames, cal, degree):
    """Weighted fit of the ratio map. frames: {camera: (n, ny, nx)} raw DN of the reference."""
    n, w0 = len(frames["in"]), cal["m"]
    R = {c: frames[c].astype(float).mean(axis=0) - DARK[c] - w0[2 * i] for i, c in enumerate(CAMS)}
    # >>> SOLUTION
    rho = R["in"] / R["out"]
    u = rho * np.sqrt(sum(noise_var(c, R[c]) / n / R[c] ** 2 for c in CAMS))
    X, w = surface(rho.shape, degree), 1 / u.ravel() ** 2
    C = np.linalg.inv((X.T * w) @ X)
    return dict(X=X, coef=C @ (X.T @ (w * rho.ravel())), C=C, R=R, a0=(w0[0], w0[2]), shape=rho.shape)
    # === STUB
    #| raise NotImplementedError("TODO")      # return dict(X, coef, C (covariance of coef), R, a0, shape)
    # <<< END


def retrieve(phi, S_in, S_out, rm):
    """Map of F for the influence quantities phi."""
    a_in, b_in, a_out, b_out, e_s, e_t, dh = phi[:7]
    base = (rm["X"] @ phi[7:]).reshape(rm["shape"])
    rho = base * (1 - (a_in - rm["a0"][0]) / rm["R"]["in"]) / (1 - (a_out - rm["a0"][1]) / rm["R"]["out"]) * (1 + e_t)
    # >>> SOLUTION
    F = ((S_in - a_in) - rho * (S_out - a_out)) / (b_in * (1 + e_s / 2) - rho * b_out * (1 - e_s / 2))
    return F * (1 + A1["kappa_F"] * dh / (1 - rho * b_out / b_in))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def plot_matrix(shape):
    """Averaging matrix: row j averages the pixels of plot j."""
    idx = np.arange(shape[0] * shape[1]).reshape(shape)
    blocks = [idx[y:y + PLOT, x:x + PLOT].ravel() for y in range(0, shape[0] - PLOT + 1, PLOT) for x in range(0, shape[1] - PLOT + 1, PLOT)]
    P = np.zeros((len(blocks), idx.size))
    for j, b in enumerate(blocks):
        P[j, b] = 1 / PLOT**2
    return P


def gum(S, n_frames, rm, cal, full, n_draws=0):
    """Estimate, budget and (if n_draws) Monte Carlo interval of the plot means.

    Returns F, P, var (per effect: variance per pixel), cov (per effect: covariance of the plot means),
    u_pix, u_plot and, with draws, mc = (lower, upper) quantiles per plot.
    """
    on, nc = float(full), len(rm["coef"])
    phi0 = np.concatenate([cal["m"], np.zeros(3), rm["coef"]])
    U = np.zeros((len(phi0),) * 2)                                         # covariance of phi, block by block
    blocks = {"calibration line": (slice(0, 4), cal["V_line"]), "spectrometer scale": (slice(0, 4), cal["V_scale"]),
              "session differential": (slice(4, 5), on * np.array([[U_SESSION**2]])), "time since reference": (slice(5, 6), on * np.array([[HALF_TIME**2 / 3]])),
              "path height": (slice(6, 7), on * np.array([[A1["u_height_m"] ** 2]])), "reference ratio map": (slice(7, 7 + nc), rm["C"])}
    P, w = plot_matrix(S["in"].shape), cal["m"]
    f = lambda phi, Si=S["in"], So=S["out"]: retrieve(phi, Si, So, rm)
    steps = np.concatenate([[1.0, 1e-3 * w[1], 1.0, 1e-3 * w[3], 1e-5, 1e-5, 1.0], np.full(nc, 1e-5)])
    var, cov = {}, {}
    # >>> SOLUTION
    c_in = ((f(phi0, S["in"] + 1) - f(phi0, S["in"] - 1)) / 2).ravel()
    c_out = ((f(phi0, S["in"], S["out"] + 1) - f(phi0, S["in"], S["out"] - 1)) / 2).ravel()
    var["frame noise"] = (c_in**2 * noise_var("in", S["in"]).ravel() + c_out**2 * noise_var("out", S["out"]).ravel()) / n_frames
    var["flat-field residual"] = on * A1["u_flat"] ** 2 * ((c_in * (S["in"].ravel() - w[0])) ** 2 + (c_out * (S["out"].ravel() - w[2])) ** 2)
    for name in tuple(var):
        cov[name] = np.diag(P**2 @ var[name])
    J = np.stack([((f(phi0 + h * e) - f(phi0 - h * e)) / (2 * h)).ravel() for h, e in zip(steps, np.eye(len(phi0)))], axis=1)
    for name, (sl, V) in blocks.items():
        var[name] = np.einsum("pi,ij,pj->p", J[:, sl], V, J[:, sl])
        cov[name] = (P @ J[:, sl]) @ V @ (P @ J[:, sl]).T
    # === STUB
    #| ...      # TODO: fill var[name] (per pixel) and cov[name] (plots) for noise, flat field and every block of phi
    # <<< END
    out = dict(F=f(phi0), P=P, var=var, cov=cov, u_pix=np.sqrt(sum(var.values())).reshape(S["in"].shape), C=sum(cov.values()))
    out["u_plot"], out["F_plot"] = np.sqrt(np.diag(out["C"])), P @ out["F"].ravel()
    if n_draws:
        # >>> SOLUTION
        for sl, V in blocks.values():
            U[sl, sl] += V
        ev, Q = np.linalg.eigh(U)
        draws = phi0 + rng.standard_normal((n_draws, len(phi0))) @ (Q * np.sqrt(np.clip(ev, 0, None))).T
        draws[:, 5] = on * rng.uniform(-HALF_TIME, HALF_TIME, n_draws)                     # rectangular, as stated in the effects table
        sd = {c: np.sqrt(noise_var(c, S[c]) / n_frames + (on * A1["u_flat"] * S[c]) ** 2) for c in CAMS}
        plots = np.array([P @ f(d, *(S[c] + sd[c] * rng.standard_normal(S[c].shape) for c in CAMS)).ravel() for d in draws])
        out["mc"] = np.quantile(plots, [ALPHA / 2, 1 - ALPHA / 2], axis=0)
        # === STUB
        #| out["mc"] = ...      # TODO: draw phi, noise and flat field together; 5 % and 95 % quantiles of the plot means, shape (2, n_plots)
        # <<< END
    return out


def cover(centre, u, truth, k=KP):
    """Coverage of centre +- k u with its counts, and the standard deviation of the normalised error."""
    c = coverage(centre - k * u, centre + k * u, truth)
    return dict(coverage=c["coverage"], k=c["k"], n=c["n"], ci=c["ci"], z_sd=float(np.sqrt(np.mean(((centre - truth) / u) ** 2))))


def calibration_for(name, kind):
    """Project 1's calibration posterior at the exposure time of a flight: the gains scale with exposure, the offsets do not."""
    t, t_ref = flights[name].get("exposure_s"), next((lv.exposure_s for lv in levels if lv.exposure_s), None)
    Dq, c = np.diag([1.0, t / t_ref, 1.0, t / t_ref]) if t and t_ref else np.eye(4), P1["calibration"][kind]
    V, Vl = np.array(c["cov"]), np.array(c["cov_line"])
    return dict(m=Dq @ np.array(c["mean"]), V_line=Dq @ Vl @ Dq, V_scale=Dq @ (V - Vl) @ Dq)


CAL, REF, G1 = {}, None, {}
if REF_FLIGHTS:
    NAME_R = REF_FLIGHTS[0]
    REF = data.load_reference_frames(NAME_R, manifest)
    WIN = central(REF["frames"]["in"].shape[-2:], REF["roi"])
    CAL = {kind: calibration_for(NAME_R, kind) for kind in ("exercised", "full")}
    DEGREE = P1["reference"]["degree"]
    ref_frames = {c: REF["frames"][c][(slice(None),) + WIN] for c in CAMS}
    S_R, N_R = target_signals(NAME_R, WIN)
    T_R = truth_map(NAME_R, WIN)
    results["gum"] = {}
    for kind in ("exercised", "full"):
        rm = fit_reference(ref_frames, CAL[kind], DEGREE)
        g = G1[kind] = gum(S_R, N_R, rm, CAL[kind], kind == "full", N_DRAWS)
        g["rm"] = rm
        p1b = P1["budget"]["reference"][kind]
        half_mc = (g["mc"][1] - g["mc"][0]) / 2
        r_ = results["gum"][kind] = dict(u_pixel=float(np.median(g["u_pix"])), u_plot=float(np.median(g["u_plot"])), F_median=float(np.median(g["F"])),
                                         ratio_to_project1_pixel=float(np.median(g["u_pix"]) / p1b["total_pixel"]),
                                         ratio_to_project1_plot=float(np.median(g["u_plot"]) / p1b["total_plot"]),
                                         mc_over_normal=float(np.median(half_mc / (KP * g["u_plot"]))), coverage_factor_mc=float(np.median(half_mc / g["u_plot"])))
        print(f"{kind:9s}: u(F) per pixel {r_['u_pixel']:.4f} ({r_['ratio_to_project1_pixel']:.3f} of Project 1), per plot {r_['u_plot']:.4f}"
              f" ({r_['ratio_to_project1_plot']:.3f}); MC half-width over 1.645 u: {r_['mc_over_normal']:.3f}")
        if T_R is not None:
            r_["truth_pixel"], r_["truth_plot"] = cover(g["F"], g["u_pix"], T_R), cover(g["F_plot"], g["u_plot"], g["P"] @ T_R.ravel())
            print(f"{'':11s}against the truth map: pixels {r_['truth_pixel']['coverage']:.3f}, plots {r_['truth_plot']['k']}/{r_['truth_plot']['n']}")
else:
    print("no flight with a reference: M1 to M3 on data cannot run. See brief.md, section 6.")

# %% [markdown]
# **Checkpoint.** The full budget is led per plot by a rectangular distribution, and the Monte Carlo interval is hardly different from $\pm 1.645\,u$. Would that also hold for a 99 % interval? What does the coverage of the exercised budget on this frame say about the full one?

# %% [markdown] solution
# **Answer.** At 90 % the two distributions happen to have similar quantiles: $0.9\sqrt 3 = 1.56$ standard deviations for a rectangular one, 1.645 for a normal one. The sum of a rectangular term with 72 % of the variance and normal terms with the rest has a coverage factor of 1.61; the Monte Carlo run gives 1.63, with a Monte Carlo error of about 1 %. At 99 % the agreement is gone: 1.71 for the rectangular distribution, 2.58 for the normal one and 2.28 for the sum, so $\pm 2.58\,u$ would be too wide. The exercised budget covers 90.4 % of the pixels and 19 of 20 plots, as it should. That is evidence for the rows that the frames contain and none for the five assumed rows, one of which carries most of the plot-level variance. The full budget covers 93.3 % of the pixels: it contains variance that the frames do not.
#
# %% [markdown]
# ## M2. The Bayesian interval
#
# **Optimal estimation (Week 2.4).** State per pixel $\mathbf x = (R, F)$, with $R$ the reflected radiance on the continuum; measurement $\mathbf y = (S'_\text{in}, S'_\text{out})$; forward model
# $$S'_\text{in} = \rho\,\beta_\text{out}R + \beta_\text{in}F, \qquad S'_\text{out} = \beta_\text{out}(R + F) .$$
# $\mathbf b = (\boldsymbol\alpha, \boldsymbol\beta, e_\text{session}, e_\text{time}, dh, \text{surface coefficients})$ are model parameters: the band depth enters through $\rho$, the path through $dh$. With a flat prior on $R$, two bands and two unknowns, the FLD estimate is sufficient for $F$ and the update is scalar. With noise variance $\sigma^2$ of the FLD estimate (everything independent between pixels), prior $F \sim \mathcal N(1, 1^2)$ (assumed):
# $$A = \frac{\sigma_a^2}{\sigma_a^2 + \sigma^2}, \qquad \hat F = 1 + A\,(\hat F_\text{FLD} - 1), \qquad \hat S = A\,\sigma^2, \qquad S_f = A^2\,u_\mathbf b^2 ,$$
# where $u_\mathbf b^2$ is the variance that the GUM budget attributes to the entries of $\mathbf b$. For the plot means the same holds with matrices.
#
# Three intervals: **conditional** ($\hat S$: given $\hat{\mathbf b}$), **with model-parameter error** ($\hat S + S_f$), and **marginal**, in which $\mathbf b$ is integrated out before the update: noise covariance $S_\epsilon + U_\mathbf b$ in place of $S_\epsilon$.
#
# **Acceptance.** The scalar form agrees with the $2 \times 2$ matrix form of Week 2.4 for one pixel; $A$, $\hat S$, $S_f$ per pixel and per plot.

# %%
INDEPENDENT = ("frame noise", "flat-field residual")


def oe_matrix(y, K, S_e, x_a, S_a):
    """Linear optimal estimation: posterior mean, covariance, averaging kernel (Week 2.4, Results 1 and 2)."""
    # >>> SOLUTION
    S_hat = np.linalg.inv(K.T @ np.linalg.inv(S_e) @ K + np.linalg.inv(S_a))
    G = S_hat @ K.T @ np.linalg.inv(S_e)
    return x_a + G @ (y - K @ x_a), S_hat, G @ K
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def posterior_plots(y, C_eps, U_b, prior=F_PRIOR):
    """Posteriors of a vector of plot means from their FLD estimates y.

    Returns {"conditional", "with_Sf", "marginal"}: (mean, covariance) each, and A, the averaging kernel of the first two.
    """
    n, x_a, S_a = len(y), np.full(len(y), prior[0]), prior[1] ** 2 * np.eye(len(y))
    # >>> SOLUTION
    m, S_hat, A = oe_matrix(y, np.eye(n), C_eps, x_a, S_a)
    mm, Sm, _ = oe_matrix(y, np.eye(n), C_eps + U_b, x_a, S_a)
    return dict(conditional=(m, S_hat), with_Sf=(m, S_hat + A @ U_b @ A.T), marginal=(mm, Sm)), A
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


if G1:
    results["bayes"] = {}
    for kind, g in G1.items():
        s2 = sum(g["var"][n] for n in INDEPENDENT).reshape(g["F"].shape)
        ub2 = sum(v for n, v in g["var"].items() if n not in INDEPENDENT).reshape(g["F"].shape)
        # >>> SOLUTION
        A = F_PRIOR[1] ** 2 / (F_PRIOR[1] ** 2 + s2)
        F_b, S_hat, S_f = F_PRIOR[0] + A * (g["F"] - F_PRIOR[0]), A * s2, A**2 * ub2
        # === STUB
        #| A = F_b = S_hat = S_f = ...      # TODO: averaging kernel, posterior mean, posterior variance, model-parameter variance per pixel
        # <<< END
        C_eps = sum(g["cov"][n] for n in INDEPENDENT)
        post, A_plot = posterior_plots(g["F_plot"], C_eps, g["C"] - C_eps)
        b = results["bayes"][kind] = dict(A_pixel=float(np.median(A)), sd_pixel_conditional=float(np.median(np.sqrt(S_hat))), sd_pixel=float(np.median(np.sqrt(S_hat + S_f))),
                                          A_plot=float(np.median(np.diag(A_plot))),
                                          **{f"sd_plot_{k}": float(np.median(np.sqrt(np.diag(C)))) for k, (_, C) in post.items()})
        print(f"{kind:9s}: A per pixel {b['A_pixel']:.3f}, per plot {b['A_plot']:.5f}; sd per pixel: conditional {b['sd_pixel_conditional']:.4f}, with S_f {b['sd_pixel']:.4f};"
              f" per plot: {b['sd_plot_conditional']:.4f}, {b['sd_plot_with_Sf']:.4f}, marginal {b['sd_plot_marginal']:.4f} (GUM {results['gum'][kind]['u_plot']:.4f})")
        if T_R is not None:
            T_plot = g["P"] @ T_R.ravel()
            b["truth_pixel"] = cover(F_b, np.sqrt(S_hat + S_f), T_R)
            b["truth_plot"] = {k: cover(m, np.sqrt(np.diag(C)), T_plot) for k, (m, C) in post.items()}
            # a plot mean formed by averaging the pixels' posterior means, each of which was pulled towards the prior
            shrink = g["P"] @ (F_b - g["F"]).ravel()
            b["averaged_posteriors_shift_max"] = float(np.abs(shrink).max())
            print(f"{'':11s}truth: pixels {b['truth_pixel']['coverage']:.3f}; plots " + ", ".join(f"{k} {v['k']}/{v['n']}" for k, v in b["truth_plot"].items())
                  + f"; averaging pixel posteriors moves a plot mean by up to {b['averaged_posteriors_shift_max']:.3f}")
    # check of the scalar form: one pixel, matrix form, a prior on R wide enough to be flat
    g, m = G1["exercised"], CAL["exercised"]["m"]
    p = np.unravel_index(g["F"].size // 2 + 7, g["F"].shape)
    rho_p = float((g["rm"]["X"] @ g["rm"]["coef"]).reshape(g["F"].shape)[p])
    y_p = np.array([S_R["in"][p] - m[0], S_R["out"][p] - m[2]])
    K_p = np.array([[rho_p * m[3], m[1]], [m[3], m[3]]])
    Se_p = np.diag([noise_var(c, S_R[c][p]) / N_R for c in CAMS])
    x_p, Sx_p, A_p = oe_matrix(y_p, K_p, Se_p, np.array([y_p[1] / m[3], F_PRIOR[0]]), np.diag([1e8, F_PRIOR[1] ** 2]))
    s2_p = float(g["var"]["frame noise"].reshape(g["F"].shape)[p])
    a_p = 1 / (1 + s2_p / F_PRIOR[1] ** 2)
    results["bayes"]["matrix_check"] = dict(mean_matrix=float(x_p[1]), mean_scalar=float(F_PRIOR[0] + a_p * (g["F"][p] - F_PRIOR[0])),
                                            sd_matrix=float(np.sqrt(Sx_p[1, 1])), sd_scalar=float(np.sqrt(a_p * s2_p)), A_matrix=float(A_p[1, 1]), A_scalar=float(a_p))
    print("one pixel, matrix form against scalar form:", {k: round(v, 5) for k, v in results["bayes"]["matrix_check"].items()})

# %% [markdown]
# **A posterior that learns the band depth from the scene.** Suppose the flight had no reference and no measured irradiance. Within a plot the reflectance varies, so $L_\text{in}$ against $L_\text{out}$ is a line with slope $d$ and intercept $(1 - d)F$: a Bayesian model can infer $F$ **and** $d$ from the plot itself, if it assumes that $F$ is the same for all its pixels. Fit that model to the flight with a known uniform band depth (`flight_demo` on the stand-in), with the prior $d \sim \mathcal N(d_0, (1\,\%\,d_0)^2)$ of Project 1, and compare its interval for the plot mean of $F$ with the truth. Then fit the whole frame as if it were one plot.
#
# With a flat prior on each pixel's reflected radiance, the likelihood of pixel $i$ is normal in the residual $L_{\text{in},i} - d\,L_{\text{out},i} - (1 - d)F$ with the effective variance $v_i(d) = s_{\text{in},i}^2 + d^2 s_{\text{out},i}^2$ (Week 2.14, Result 3). Given $d$ everything is Gaussian in $F$; do $d$ on a grid.

# %%
def scene_posterior(L_in, L_out, v_in, v_out, d0, u_d0, prior=F_PRIOR, n_grid=1601):
    """Posterior of a common F and a common band depth d from the pixels of one plot.

    Returns dict(mean, sd, lower, upper) of F (90 % interval), d_mean, d_sd, and chi2_red of the residuals at the posterior mean.
    """
    d = d0 + u_d0 * np.linspace(-8, 8, n_grid)
    # >>> SOLUTION
    w = 1 / (v_in + d[:, None] ** 2 * v_out)                                  # (grid, pixels)
    e = L_in - d[:, None] * L_out
    h = 1 - d
    prec = h**2 * w.sum(axis=1) + 1 / prior[1] ** 2
    mu = (h * (w * e).sum(axis=1) + prior[0] / prior[1] ** 2) / prec           # F | d
    log_ev = 0.5 * np.log(w).sum(axis=1) - 0.5 * (w * e**2).sum(axis=1) + 0.5 * prec * mu**2 - 0.5 * np.log(prec) - 0.5 * ((d - d0) / u_d0) ** 2
    pr = np.exp(log_ev - log_ev.max())
    pr /= pr.sum()
    mean, d_mean = pr @ mu, pr @ d
    sd = np.sqrt(pr @ (1 / prec + mu**2) - mean**2)
    fine = np.linspace(mean - 6 * sd, mean + 6 * sd, 2001)
    cdf = pr @ stats.norm.cdf((fine - mu[:, None]) * np.sqrt(prec)[:, None])
    lo, hi = np.interp([ALPHA / 2, 1 - ALPHA / 2], cdf, fine)
    res = L_in - d_mean * L_out - (1 - d_mean) * mean
    chi2 = float(np.sum(res**2 / (v_in + d_mean**2 * v_out)) / (len(L_in) - 2))
    return dict(mean=float(mean), sd=float(sd), lower=float(lo), upper=float(hi), d_mean=float(d_mean), d_sd=float(np.sqrt(pr @ d**2 - d_mean**2)), chi2_red=chi2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


NAME_K = next((n for n, f in flights.items() if f.get("irradiance") and n not in REF_FLIGHTS), None)
if NAME_K:
    shape_K = data.load_flight_frames(NAME_K, manifest, limit=1)["in"].shape[-2:]
    WIN_K = central(shape_K)
    S_K, N_K = target_signals(NAME_K, WIN_K)
    mk = calibration_for(NAME_K, "exercised")["m"]
    L_K = {c: ((S_K[c] - mk[2 * i]) / mk[2 * i + 1]).ravel() for i, c in enumerate(CAMS)}
    v_K = {c: (noise_var(c, S_K[c]) / N_K / mk[2 * i + 1] ** 2).ravel() for i, c in enumerate(CAMS)}
    irr = flights[NAME_K]["irradiance"]
    d0 = irr["E_in"] / irr["E_out"]
    u_d0 = A1["u_depth_model"] * d0
    P_K, T_K = plot_matrix(S_K["in"].shape), truth_map(NAME_K, WIN_K)
    sel = [np.flatnonzero(row) for row in P_K] + [np.arange(P_K.shape[1])]                # the plots, then the whole window
    fits = [scene_posterior(L_K["in"][s], L_K["out"][s], v_K["in"][s], v_K["out"][s], d0, u_d0) for s in sel]
    plots, frame = fits[:-1], fits[-1]
    sc = results["scene_posterior"] = dict(flight=NAME_K, d0=d0, sd_plot_median=float(np.median([f["sd"] for f in plots])), sd_prior_route=float(u_d0 * np.median(L_K["out"] - 1) / (1 - d0)),
                                           chi2_red_max=max(f["chi2_red"] for f in plots), n_chi2_rejected=int(sum(stats.chi2.sf(f["chi2_red"] * (PLOT**2 - 2), PLOT**2 - 2) < 0.01 for f in plots)),
                                           chi2_red_frame=frame["chi2_red"], frame=frame, n_plots=len(plots))
    print(f"{NAME_K}: posterior sd of a plot's F: median {sc['sd_plot_median']:.3f} (with the 1 % depth prior alone {sc['sd_prior_route']:.3f});"
          f" residual chi-square rejects the model in {sc['n_chi2_rejected']} of {len(plots)} plots")
    print(f"whole window as one plot: F = {frame['mean']:.3f} +- {frame['sd']:.3f}, d = {frame['d_mean']:.5f} +- {frame['d_sd']:.5f}, reduced chi-square {frame['chi2_red']:.2f}")
    if T_K is not None:
        T_p = P_K @ T_K.ravel()
        err = np.array([f["mean"] for f in plots]) - T_p
        inside = np.array([f["lower"] <= t <= f["upper"] for f, t in zip(plots, T_p)])
        passed = np.array([stats.chi2.sf(f["chi2_red"] * (PLOT**2 - 2), PLOT**2 - 2) >= 0.01 for f in plots])
        sc.update(covered=int(inside.sum()), rmse=float(np.sqrt(np.mean(err**2))), err_max=float(np.abs(err).max()), z_sd=float(np.sqrt(np.mean((err / [f["sd"] for f in plots]) ** 2))),
                  n_passed=int(passed.sum()), covered_passed=int(inside[passed].sum()), frame_truth=float(T_K.mean()), frame_error=float(frame["mean"] - T_K.mean()),
                  frame_z=float((frame["mean"] - T_K.mean()) / frame["sd"]))
        # the same model on data that obey it: F constant in each plot, band depth drawn from the prior, same reflectances and noise
        r_rng = np.random.default_rng(1)
        ok = []
        for s, t in zip(sel[:-1], T_p):
            for _ in range(10):
                Ro = L_K["out"][s] - T_K.ravel()[s]
                d_true = d0 + u_d0 * r_rng.standard_normal()
                f_ = scene_posterior(d_true * Ro + t + np.sqrt(v_K["in"][s]) * r_rng.standard_normal(len(s)), Ro + t + np.sqrt(v_K["out"][s]) * r_rng.standard_normal(len(s)),
                                     v_K["in"][s], v_K["out"][s], d0, u_d0, n_grid=401)
                ok.append(f_["lower"] <= t <= f_["upper"])
        sc["coverage_when_model_holds"], sc["n_when_model_holds"] = float(np.mean(ok)), len(ok)
        print(f"  against the truth: {sc['covered']} of {len(plots)} plots covered; rmse {sc['rmse']:.3f}, largest error {sc['err_max']:.2f}, rms of z {sc['z_sd']:.1f};"
              f" among the {sc['n_passed']} plots that pass the residual test {sc['covered_passed']} are covered")
        print(f"  whole window: error {sc['frame_error']:+.3f}, {sc['frame_z']:+.1f} posterior standard deviations")
        print(f"  the same model on simulated plots in which F is constant: coverage {sc['coverage_when_model_holds']:.3f} of {len(ok)}")
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.errorbar(np.arange(len(plots)), [f["mean"] for f in plots], yerr=[[f["mean"] - f["lower"] for f in plots], [f["upper"] - f["mean"] for f in plots]],
                    fmt="o", ms=3, capsize=2, label="posterior, 90 % interval")
        ax.plot(np.arange(len(plots)), T_p, "k_", ms=9, label="truth"); ax.set_xlabel("plot"); ax.set_ylabel("plot mean of F"); ax.legend(fontsize=8)
        ax.set_title("band depth learned from the scene, F assumed constant per plot", fontsize=10); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) Per plot, the interval with $S_f$ and the GUM interval are the same to three digits. What, then, is Bayesian about it, and where do the two differ? (ii) The scene-based posterior is narrower than the 1 % prior on the depth allows. Where does the information come from, and why is the posterior wrong although every step of the inference is correct?

# %% [markdown] solution
# **Answer.** (i) The problem is exactly determined, the prior is weak at plot scale ($A = 0.9998$) and the inputs are the same numbers, so posterior and budget must agree: 0.0275 in both for the exercised effects, 0.0557 for all. The difference is in the statement: the posterior is a probability for $F$ given the data, the prior and the model, the budget a statement about the dispersion of the estimate. Numerically they part in three places. *Per pixel* the prior matters: $A = 0.94$, the standard deviation falls from 0.249 to 0.241, and every pixel is pulled towards 1. That pull does not average out: a plot mean formed from the pixels' posterior means moves by up to 0.042, more than the 0.0275 stated for the plot. Retrieve at the scale of the product. *Conditionally on* $\hat{\mathbf b}$ the posterior of a plot has a standard deviation of 0.015 (0.017 with the flat field), about a third of the full budget. On the stand-in 16 of 20 plots are covered, where the ratio 0.0154/0.0275 lets one expect 64 %: twenty plots of one frame cannot settle it, and M5 does. *With* $\mathbf b$ *marginalised* the full budget gives 0.0543 instead of 0.0557: twenty plots with independent priors of standard deviation 1 have a mean known a priori to 0.22, and that constrains the error they share. The gain is small, and it comes from an assumption about the scene, not from the measurement.
#
# (ii) The information comes from the reflectance pattern: with $F$ constant, the points of a plot lie on a line whose slope is $d$. This reduces the posterior standard deviation from 1.02 (depth prior alone) to 0.36 per plot, and to 0.06 when the whole window is treated as one plot. The assumption is false where $F$ varies together with the reflectance: that covariance is read as a change of slope. For the whole window the inferred depth is 0.40168 instead of 0.40000, and the sensitivity of about 254.6 (reflectance 0.40) turns the difference into $-0.43$ in $F$: nearly seven posterior standard deviations. Per plot, 11 of 20 intervals contain the truth, with a largest error of 3.2. On simulated plots that obey the model the same code covers 90.5 %. The residual test rejects the model in 5 plots; of the 15 that pass, 9 are covered. More pixels make the posterior narrower around the wrong value (Week 1.9, misspecification), and residuals that look right do not certify it, because the error lies in a direction that the residuals cannot see.

# %% [markdown]
# ## M3. The conformal interval on one flight
#
# **Score** (Week 2.11, section 8): $s = |\hat F - y|/u$ with $u$ from the budget, so that the interval is $\hat F \pm \hat q\,u$: an expanded uncertainty whose coverage factor comes from labelled data.
#
# **Labels.** No vegetation pixel has a known $F$. Two substitutes:
# - *zero-fluorescence target*: the reference itself. Fit $\rho$ to half of its frames, retrieve $F$ on the other half; the label is $y = 0$;
# - *injected fluorescence*: add $\beta_\text{in}F_\text{inj}$ and $\beta_\text{out}F_\text{inj}$ (in DN, with the shot noise of the added light) to those frames; the label is $y = F_\text{inj}$.
#
# **Step 1.** Random split of the injected pixels into calibration and test. Then apply the same $\hat q$ to the pixels of the field, whose truth is known on the stand-in.
#
# **Step 2, the failure.** The panel usually fills only a part of the frame. Use the irradiance route with one band depth for the frame ($d_0$ of the manifest), whose errors differ across the field because the filters shift with angle. Calibrate on a centred panel of $24 \times 24$ pixels, and test on the remaining pixels of the same frames. Compare with a random split over the whole frame.

# %%
def conformal_quantile(scores, alpha=ALPHA):
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score, infinite if that exceeds n."""
    # >>> SOLUTION
    s = np.sort(np.ravel(scores))
    k = int(np.ceil((len(s) + 1) * (1 - alpha) - 1e-9))
    return float(s[k - 1]) if k <= len(s) else float("inf")
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def inject(S, F_inj, cal, n_frames, rng):
    """Signals S with the light of fluorescence F_inj added through the calibration's gains, with its shot noise."""
    # >>> SOLUTION
    add = {c: cal["m"][2 * i + 1] * F_inj for i, c in enumerate(CAMS)}
    return {c: S[c] + add[c] + np.sqrt(NOISE[c][1] * add[c] / n_frames) * rng.standard_normal(S[c].shape) for c in CAMS}
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def irradiance_route(S, cal, d, n_frames):
    """F with one band depth for the frame, and its noise-plus-scale uncertainty (the rows the stand-in realises)."""
    m = cal["m"]
    L = {c: (S[c] - m[2 * i]) / m[2 * i + 1] for i, c in enumerate(CAMS)}
    F = (L["in"] - d * L["out"]) / (1 - d)
    v = noise_var("in", S["in"]) / m[1] ** 2 + d**2 * noise_var("out", S["out"]) / m[3] ** 2
    return F, np.sqrt(v / n_frames / (1 - d) ** 2 + (U_SCALE * F) ** 2)


def zero_target(name, kind):
    """Null test of one flight: ratio map from the first half of its reference frames, signals from the second half.

    Returns (signals, number of frames behind them, reference map, calibration), or None with fewer than 4 frames.
    """
    rf = data.load_reference_frames(name, manifest)
    win = central(rf["frames"]["in"].shape[-2:], rf["roi"])
    fr, n = {c: rf["frames"][c][(slice(None),) + win].astype(float) for c in CAMS}, len(rf["frames"]["in"])
    if n < 4:
        return None
    cal = calibration_for(name, kind)
    return {c: fr[c][n // 2:].mean(axis=0) - DARK[c] for c in CAMS}, n - n // 2, fit_reference({c: fr[c][:n // 2] for c in CAMS}, cal, DEGREE), cal


KIND = "exercised" if STANDIN else "full"              # the budget that the data at hand can be compared with
ZERO = zero_target(NAME_R, KIND) if REF else None
if ZERO:
    S_zero, n_test, rm_half, cal = ZERO
    F_inj = rng.uniform(0.5, 2.5, S_zero["in"].shape)
    S_inj = inject(S_zero, F_inj, cal, n_test, rng)
    g_zero, g_inj = (gum(S_, n_test, rm_half, cal, KIND == "full") for S_ in (S_zero, S_inj))
    s_zero, s_inj = np.abs(g_zero["F"]) / g_zero["u_pix"], np.abs(g_inj["F"] - F_inj) / g_inj["u_pix"]
    half = rng.permutation(s_inj.size) < s_inj.size // 2
    q_inj, q_zero = conformal_quantile(s_inj.ravel()[half]), conformal_quantile(s_zero)
    cf = results["conformal_one_flight"] = dict(q_injected=q_inj, q_zero=q_zero, n_calibration=int(half.sum()),
                                               coverage_same_frames=float(np.mean(s_inj.ravel()[~half] <= q_inj)))
    print(f"pixel scores: q = {q_inj:.3f} from injected labels, {q_zero:.3f} from zero labels (normal factor {KP:.3f}); coverage on held-out pixels of the same frames {cf['coverage_same_frames']:.3f}")
    if T_R is not None:
        g = G1[KIND]
        cf["coverage_field_pixels"] = cover(g["F"], g["u_pix"], T_R, q_inj)["coverage"]
        print(f"  applied to the field's pixels (truth map): {cf['coverage_field_pixels']:.3f}")
    irr_R = flights[NAME_R].get("irradiance")
    if irr_R:
        d_frame = irr_R["E_in"] / irr_R["E_out"]
        F_1, u_1 = irradiance_route(S_inj, cal, d_frame, n_test)
        s_1 = np.abs(F_1 - F_inj) / u_1
        centre = np.zeros(s_1.shape, bool)
        cy, cx = s_1.shape[0] // 2, s_1.shape[1] // 2
        centre[cy - 12:cy + 12, cx - 12:cx + 12] = True
        q_c, q_r = conformal_quantile(s_1[centre]), conformal_quantile(s_1.ravel()[half])
        cf["one_depth"] = dict(depth=d_frame, n_panel=int(centre.sum()), q_panel=q_c, q_random=q_r, gum_coverage=float(np.mean(s_1 <= KP)),
                               coverage_panel_to_rest=float(np.mean(s_1[~centre] <= q_c)), coverage_random_split=float(np.mean(s_1.ravel()[~half] <= q_r)),
                               half_width_random=float(np.median(q_r * u_1)), bias_outside=float((F_1 - F_inj)[~centre].mean()))
        o = cf["one_depth"]
        print(f"one band depth for the frame: calibrated on the central panel ({o['n_panel']} pixels) q = {q_c:.2f}, coverage on the rest of the frame {o['coverage_panel_to_rest']:.3f};")
        print(f"  random split over the whole frame q = {q_r:.1f}, coverage {o['coverage_random_split']:.3f}; GUM with the same model, k = 1.645: {o['gum_coverage']:.3f}; mean error outside the panel {o['bias_outside']:+.2f}")
        fig, ax = plt.subplots(figsize=(4.6, 3))
        im = ax.imshow(F_1 - F_inj); plt.colorbar(im, ax=ax, fraction=0.04); ax.contour(centre, [0.5], colors="w")
        ax.set_title("error of F with one band depth; calibration panel outlined", fontsize=9); plt.tight_layout(); plt.show()
# %% [markdown]
# **Step 3, the unit is the flight.** For a statement about plot means of the **next** flight, every flight with a reference contributes the plot scores of its null test, and the rule of M5 turns them into a quantile. `flight_quantile` is derived in `brief.md`, section 5C, and written here.

# %%
def flight_quantile(s, alpha=ALPHA):
    """Conformal quantile over flights. s: (..., K, m) scores; returns an array of shape (...)."""
    K, m = s.shape[-2:]
    # >>> SOLUTION
    k = int(np.ceil((1 - alpha) * (K + 1) * m - 1e-9))
    if k > K * m:
        return np.full(s.shape[:-2], np.inf)
    return np.sort(s.reshape(*s.shape[:-2], K * m), axis=-1)[..., k - 1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


own = []
for name in REF_FLIGHTS:
    zt = zero_target(name, KIND)
    if zt:
        g = gum(zt[0], zt[1], zt[2], zt[3], KIND == "full")
        own.append(np.abs(g["F_plot"]) / g["u_plot"])
if own:
    m_own = min(len(z) for z in own)
    q_own = float(flight_quantile(np.array([z[:m_own] for z in own])))
    results["own_flights"] = dict(n_flights=len(own), plots_per_flight=m_own, flights_needed=int(np.ceil(1 / ALPHA)) - 1, q=q_own if np.isfinite(q_own) else "infinite")
    print("conformal statement about plot means of the next flight, zero labels:", results["own_flights"])

# %% [markdown]
# **Checkpoint.** (i) The random split covers 90 % with the one-depth retrieval although that retrieval is wrong by several units of $F$. Is the interval useful, and what is it about? (ii) Which step of the coverage proof fails for the central panel? (iii) The injected light was added with the gains of the calibration. Which errors can these labels not contain?

# %% [markdown] solution
# **Answer.** (i) The interval is valid for its question: a pixel chosen at random from these frames. To reach 89 % on the held-out half the coverage factor had to be 23.5 and the half-width 7.6, five times the mean injected $F$. The calibration reveals that something is missing and does not say what or where; near the optical axis the interval is far too wide. Nothing follows for another flight.
#
# (ii) Exchangeability of calibration and test scores (S1 of Week 2.11). The assignment is by position, and the error depends on position: the band depth is that of the optical axis under the panel and up to 6 % lower in the corners. The quantile from the panel is 4.5, already a warning against 1.645, and the coverage on the rest of the frame is 1.7 %. The 576 pixels of the panel share one narrow range of band depths; their number does not help.
#
# (iii) Every error of the gains. The label was built with the same $\beta_k$ that the retrieval divides by, so a scale error cancels exactly, and so does a session error. The path between canopy and sensor is not in them either, nor anything that distinguishes vegetation from the panel. What they do test is the noise, the ratio map and, over several flights, the time since the reference.

# %% [markdown]
# ## M4. A campaign of many flights, drawn from the budget
#
# One flight cannot show what happens in the next one. The cell below is a **simulation** at plot scale: campaigns of many flights over plots with $r \sim U(0.3, 0.5)$ and $F \sim U(0.5, 2.5)$, band depth 0.40, six frames. Every error has the size and the structure that Project 1's table gives it:
#
# | Drawn once per | Effects |
# |---|---|
# | campaign | spectrometer scale, session differential |
# | flight | time since reference (rectangular), path height |
# | plot | reference map (averaged to a plot), flat-field residual, frame noise |
#
# The calibration line's own uncertainty (0.3 % of the plot variance in Project 1) is left out. `world` changes the truth without telling the analyst: an entry `scale=3` makes the true scale error three times the stated one; `slope` gives the vegetation a reflectance slope per nm that grey panels do not have.
#
# The analyst's side is `analyse`: the estimate and the variance per row of the budget, evaluated at the estimates.

# %%
E_OUT, D0, DLAM = 1200.0, 0.40, 2.8                   # default scene of the course; distance between the bands in nm
B_IN, B_OUT = P1["calibration"]["exercised"]["mean"][1], P1["calibration"]["exercised"]["mean"][3]
KAPPA_F = A1["kappa_F"]
_rows = P1["budget"]["reference"]["full"]["effects"] if "reference" in P1["budget"] else None
# relative uncertainty of the ratio map averaged over a plot, from the ratio of two rows of Project 1 that share the sensitivity
U_MAP = float(_rows["reference ratio map"]["u_plot"] / _rows["time since reference"]["u_plot"] * HALF_TIME / np.sqrt(3)) if _rows else 2e-4
N_FRAMES, N_PIX = 6, PLOT**2


def draw_errors(n_camp, n_flights, n_plots, rng, world=None):
    """True errors of a set of campaigns, arrays broadcastable to (n_camp, n_flights, n_plots)."""
    w = dict(scale=1.0, session=1.0, time=1.0, height=1.0) | (world or {})
    c, f = (n_camp, 1, 1), (n_camp, n_flights, 1)
    return dict(scale=w["scale"] * U_SCALE * rng.standard_normal(c), session=w["session"] * U_SESSION * rng.standard_normal(c),
                time=w["time"] * HALF_TIME * rng.uniform(-1, 1, f), dh=w["height"] * A1["u_height_m"] * rng.standard_normal(f),
                map=U_MAP * rng.standard_normal((n_camp, n_flights, n_plots)))


def observe(r, F, e, rng, slope=0.0, injected=None):
    """What the analyst has for each plot: mean signals S_in, S_out and the estimated ratio and gains.

    `injected`: fluorescence added numerically, through the analyst's own gains (not through the optics).
    """
    R = r * E_OUT / np.pi
    F_sensor = F * (1 - KAPPA_F * e["dh"] / (1 - D0))
    S_in, S_out = B_IN * (D0 * R + F_sensor), B_OUT * (R * (1 - slope * DLAM / r) + F_sensor)
    b_in, b_out = B_IN * (1 + e["scale"] + e["session"] / 2), B_OUT * (1 + e["scale"] - e["session"] / 2)
    if injected is not None:
        S_in, S_out = S_in + b_in * injected, S_out + b_out * injected
    rho = D0 * B_IN / B_OUT * (1 + e["time"] + e["map"])
    S_in, S_out = (S + np.sqrt((noise_var(c, S) / N_FRAMES + (A1["u_flat"] * S) ** 2) / N_PIX) * rng.standard_normal(S.shape) for c, S in (("in", S_in), ("out", S_out)))
    return S_in, S_out, rho, b_in, b_out


def analyse(obs, minutes=None):
    """Estimate of F and the variance of each row of the budget (`minutes`: actual time since the reference)."""
    S_in, S_out, rho, b_in, b_out = obs
    half = HALF_TIME if minutes is None else A1["drift_rel_per_min"] * minutes
    # >>> SOLUTION
    D = b_in - rho * b_out
    F = (S_in - rho * S_out) / D
    d = rho * b_out / b_in
    G = d * (S_out / b_out - F) / (1 - d)                                         # dF for a unit relative error of the ratio
    var = {"frame noise": (noise_var("in", S_in) + rho**2 * noise_var("out", S_out)) / D**2 / (N_FRAMES * N_PIX),
           "flat-field residual": A1["u_flat"] ** 2 * (S_in**2 + (rho * S_out) ** 2) / D**2 / N_PIX,
           "time since reference": G**2 * half**2 / 3, "reference ratio map": G**2 * U_MAP**2,
           "spectrometer scale": (F * U_SCALE) ** 2, "session differential": (F * U_SESSION * (1 + d) / (2 * (1 - d))) ** 2,
           "path height": (F * KAPPA_F * A1["u_height_m"] / (1 - d)) ** 2}
    # === STUB
    #| F = ...; var = {}      # TODO: the reference route, and the variance of each row from its analytic sensitivity (Weeks 1.6 to 1.8)
    # <<< END
    return F, var


EXERCISED = ("frame noise", "reference ratio map", "spectrometer scale")           # the rows that the stand-in's flight realises


def u_of(var, rows=None):
    return np.sqrt(sum(v for n, v in var.items() if rows is None or n in rows))


def plots_of(n_camp, n_flights, n_plots, rng):
    return rng.uniform(0.3, 0.5, (n_camp, n_flights, n_plots)), rng.uniform(0.5, 2.5, (n_camp, n_flights, n_plots))


# the budget evaluated in the simulation, and its check against the scatter of the simulated errors
chk = np.random.default_rng(1)
r_, F_ = plots_of(4000, 1, 6, chk)
Fh, var = analyse(observe(r_, F_, draw_errors(4000, 1, 6, chk), chk))
u_full = u_of(var)
results["campaign"] = dict(u_map=U_MAP, u_plot_median=float(np.median(u_full)), z_sd=float(np.sqrt(np.mean(((Fh - F_) / u_full) ** 2))), mean_error=float((Fh - F_).mean()),
                           shares={n: float(np.mean(v / u_full**2)) for n, v in var.items()})
print(f"simulated plots: median u(F) {results['campaign']['u_plot_median']:.4f}, rms of error / u {results['campaign']['z_sd']:.3f}, mean error {results['campaign']['mean_error']:+.4f}")
print("shares of the variance:", {n: round(v, 3) for n, v in results["campaign"]["shares"].items()})

# %% [markdown]
# ## M5. Three intervals in a new flight, and how many calibration units there are
#
# **Conformal calibration over flights.** Calibration: $K$ flights with $m$ labelled plots each, scores $s_{ki}$. The $m$ scores of a flight share its errors, so they are not exchangeable with the scores of a new flight one by one. The **flights** are exchangeable. Take
# $$\hat q = \text{the } \lceil (1 - \alpha)(K + 1)\,m \rceil\text{-th smallest of the } Km \text{ calibration scores}, \quad \infty \text{ if the rank exceeds } Km .$$
# `brief.md`, section 5C, proves that a new flight's plots are then covered with probability at least $1 - \alpha$, on average over its plots. It needs $K + 1 \ge 1/\alpha$.
#
# **Compare, for plot means of a new flight of the same campaign**:
#
# | Key | Interval |
# |---|---|
# | `gum_full` | $\hat F \pm 1.645\,u$, full budget |
# | `gum_missing` | the same without the assumed rows (the budget that passed the truth test in M1) |
# | `bayes_conditional` | posterior given $\hat{\mathbf b}$: noise and flat field only, prior $\mathcal N(1, 1^2)$ |
# | `bayes_with_b` | posterior with $\mathbf b$ marginalised |
# | `conformal_one_flight` | $\hat q$ from 20 plots of **one** flight, treated as 20 exchangeable scores |
# | `conformal_flights` | $\hat q$ from 20 flights of 6 plots, rank as above |
# | `conformal_repair` | as the previous row, with the **incomplete** budget of `gum_missing` in the score |
#
# Report the coverage averaged over 2000 campaigns, the mean width, the interval score (Week 1.11), and the spread of the coverage between campaigns: a user has one campaign.

# %%
def pixel_style_quantile(s, alpha=ALPHA):
    """The same scores treated as K m exchangeable ones: rank ceil((n + 1)(1 - alpha)) with n = K m."""
    n = s.shape[-2] * s.shape[-1]
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return np.sort(s.reshape(*s.shape[:-2], n), axis=-1)[..., k - 1]


def run_campaigns(n_camp, K, m, rng, n_new=100, m_new=6, world=None):
    """Calibration flights (labels = truth) and new flights of the same campaigns: (F_hat, F, var) for each."""
    e = draw_errors(n_camp, K + n_new, max(m, m_new), rng, world)
    r, F = plots_of(n_camp, K + n_new, max(m, m_new), rng)
    Fh, var = analyse(observe(r, F, e, rng))
    cut = lambda a, new: np.broadcast_to(a, F.shape)[:, K:, :m_new] if new else np.broadcast_to(a, F.shape)[:, :K, :m]
    return tuple((cut(Fh, new), cut(F, new), {n: cut(v, new) for n, v in var.items()}) for new in (False, True))


def judge(centre, half, F):
    """Coverage over everything, spread between campaigns, mean width and interval score."""
    half = np.broadcast_to(half, F.shape)
    per = np.mean(np.abs(centre - F) <= half, axis=(1, 2))
    finite = bool(np.isfinite(half).all())
    return dict(coverage=float(per.mean()), se=float(per.std() / np.sqrt(len(per))), sd_between=float(per.std()), p05=float(np.quantile(per, 0.05)),
                width=float(2 * half.mean()) if finite else None, score=interval_score(centre - half, centre + half, F, ALPHA) if finite else None)


sim = np.random.default_rng(2150)
N_CAMP, K_CAL, M_CAL = 2000, 20, 6
(Fc, yc, vc), (Fn, yn, vn) = run_campaigns(N_CAMP, K_CAL, M_CAL, sim)
(Fa, ya, va), (Fb, yb, vb) = run_campaigns(N_CAMP, 1, 20, np.random.default_rng(2152), n_new=50)        # one calibration flight with 20 plots


def bayes_plot(F, var, rows_eps):
    """Scalar posterior of a plot mean with noise variance = the sum of `rows_eps` (None: all rows, b marginalised)."""
    s2 = u_of(var, rows_eps) ** 2
    A = F_PRIOR[1] ** 2 / (F_PRIOR[1] ** 2 + s2)
    return F_PRIOR[0] + A * (F - F_PRIOR[0]), np.sqrt(A * s2)


three = results["three_ways"] = {}
# >>> SOLUTION
three["gum_full"] = judge(Fn, KP * u_of(vn), yn)
three["gum_missing"] = judge(Fn, KP * u_of(vn, EXERCISED), yn)
for key, rows_eps in (("bayes_conditional", INDEPENDENT), ("bayes_with_b", None)):
    m_, s_ = bayes_plot(Fn, vn, rows_eps)
    three[key] = judge(m_, KP * s_, yn)
q_one = pixel_style_quantile(np.abs(Fa - ya) / u_of(va))
three["conformal_one_flight"] = judge(Fb, q_one[:, None, None] * u_of(vb), yb)
q_fl = flight_quantile(np.abs(Fc - yc) / u_of(vc))
three["conformal_flights"] = judge(Fn, q_fl[:, None, None] * u_of(vn), yn)
q_rep = flight_quantile(np.abs(Fc - yc) / u_of(vc, EXERCISED))
three["conformal_repair"] = judge(Fn, q_rep[:, None, None] * u_of(vn, EXERCISED), yn)
# === STUB
#| ...      # TODO: fill three[key] = judge(centre, half_width, truth) for the seven rows of the table; keep the quantiles q_one, q_fl, q_rep
# <<< END
for key, q_ in (("conformal_one_flight", q_one), ("conformal_flights", q_fl), ("conformal_repair", q_rep)):
    three[key]["q_median"] = float(np.median(q_))
results["settings"].update(n_campaigns=N_CAMP, K=K_CAL, m=M_CAL, m_one_flight=20)
print(f"{'interval':22s} {'coverage':>8s} {'sd between':>10s} {'5 % of campaigns below':>23s} {'width':>7s} {'score':>7s} {'q':>6s}")
for key, t in three.items():
    print(f"{key:22s} {t['coverage']:8.3f} {t['sd_between']:10.3f} {t['p05']:23.3f} {t['width']:7.3f} {t['score']:7.3f} {t.get('q_median', KP):6.2f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
for i, (key, t) in enumerate(three.items()):
    ax.errorbar(t["coverage"], i, xerr=t["sd_between"], fmt="o", capsize=3, color="C0")
ax.axvline(1 - ALPHA, color="k", lw=0.6); ax.set_yticks(range(len(three))); ax.set_yticklabels(list(three), fontsize=8); ax.invert_yaxis()
ax.set_xlabel("coverage of plot means in new flights (bar: sd between campaigns)"); ax.set_title("simulated campaigns", fontsize=10); plt.tight_layout(); plt.show()

# %% [markdown]
# **How many calibration units?** For $n$ independent scores the coverage given the calibration set has variance $\alpha(1 - \alpha)/(n + 2)$ (Week 2.11, Result 3). Turn that around: measure the variance of the coverage over calibration sets and report the $n$ it corresponds to, $n_\text{eff} = \alpha(1 - \alpha)/\mathbb V[\text{coverage}] - 2$. Do it for one campaign (scale and session fixed at zero, so that only the calibration set varies), for several $K$ and $m$, with the coverage of each $\hat q$ computed from one large common set of scores of new flights.

# %%
pool = np.random.default_rng(3)
fixed = dict(scale=0.0, session=0.0)
_, (Fp, yp, vp) = run_campaigns(1, 1, 6, pool, n_new=60_000, world=fixed)
ref_scores = np.sort((np.abs(Fp - yp) / u_of(vp)).ravel())
# intraclass correlation of "this plot is missed" within a flight, at the ideal quantile: the covariance of two plots of one flight over the variance
miss = ((np.abs(Fp - yp) / u_of(vp))[0] > np.quantile(ref_scores, 1 - ALPHA)).astype(float)
n_p = miss.shape[1]
RHO_MISS = float((miss.mean(axis=1).var() - miss.var(axis=1, ddof=1).mean() / n_p) / (ALPHA * (1 - ALPHA)))
results["miss_correlation"] = RHO_MISS
coverage_of = lambda q: np.searchsorted(ref_scores, q, side="right") / len(ref_scores)
units = results["calibration_units"] = {}
print(f"{'K':>4s} {'m':>4s} {'K m':>6s} {'coverage (rank for flights)':>28s} {'coverage (rank for K m scores)':>31s} {'sd':>7s} {'n_eff':>7s}")
for K, m in ((1, 20), (1, 200), (8, 6), (9, 6), (20, 6), (20, 60), (60, 6)):
    (Fu, yu, vu), _ = run_campaigns(3000 if K * m <= 400 else 1000, K, m, pool, n_new=1, world=fixed)
    s = np.abs(Fu - yu) / u_of(vu)
    # >>> SOLUTION
    cov_f, cov_n = coverage_of(flight_quantile(s)), coverage_of(pixel_style_quantile(s))
    n_eff = ALPHA * (1 - ALPHA) / cov_n.var() - 2
    # === STUB
    #| cov_f = cov_n = ...      # TODO: coverage of the two quantiles for every calibration set (arrays), using coverage_of
    #| n_eff = ...              # TODO: effective number of independent scores from the variance of cov_n
    # <<< END
    units[f"{K}x{m}"] = dict(K=K, m=m, coverage_flights=float(cov_f.mean()), coverage_pooled=float(cov_n.mean()), sd_pooled=float(cov_n.std()), n_eff=float(n_eff), n_sets=len(cov_n))
    print(f"{K:4d} {m:4d} {K * m:6d} {cov_f.mean():28.3f} {cov_n.mean():31.3f} {cov_n.std():7.3f} {n_eff:7.1f}")
print(f"intraclass correlation of a miss within a flight: {RHO_MISS:.2f}; first-order limit of n_eff for many flights with many plots each: K / rho = {1 / RHO_MISS:.1f} K")

# %% [markdown]
# **Checkpoint.** (i) Order the seven intervals by what they assume. Which two fail for the same reason? (ii) `conformal_repair` covers with a budget that lacks its leading row. What does it cost, and what does the analyst not learn? (iii) From 120 to 1200 scores at $K = 20$: what changes?

# %% [markdown] solution
# **Answer.** (i) From most to least assumed: `bayes_conditional` (model, prior, exact $\mathbf b$), `gum_missing` (model, an incomplete table), `gum_full` and `bayes_with_b` (model and complete table; the two are the same to three digits), `conformal_repair` and `conformal_flights` (exchangeable flights). `gum_missing` and `bayes_conditional` fail for the same reason: the error common to all pixels of a flight, mainly the time since the reference, is not in them. Coverage is 0.60 and 0.32. `conformal_one_flight` fails for a different one: its calibration contains a single draw of that error. If the draw was small, the interval is short in every later flight; the average coverage is 0.73, and it varies between campaigns with a standard deviation of 0.20.
#
# The complete budget covers 0.905 on average over campaigns and below 0.74 in one campaign of twenty: the scale error is drawn once and stays. Conformal calibration inside the campaign contains that error in its labels, and its coverage varies half as much. That holds for labels equal to the true $F$; M6 asks what happens with the labels one can really have.
#
# (ii) The coverage factor becomes 3.4 and the interval 12 % wider on average than with the complete budget, because the missing row grows with the brightness of the plot and the incomplete $u$ hardly does. The interval score is 0.272 against 0.243. The analyst learns that the budget is short, and not which row is missing.
#
# (iii) Almost nothing. The spread of the coverage falls from 0.044 to 0.039 and the effective number of scores rises from 45 to 57, while 360 scores from 60 flights reach 0.024. The number of effective scores is a small multiple of the number of flights, whatever the number of plots: the multiple is larger than one because two plots of a flight are not missed together every time (intraclass correlation of a miss 0.24). By this measure one flight is worth less than one independent score. Eight flights give an infinite interval by the rank rule, however many plots each has.

# %% [markdown]
# ## M6. What the labels cannot see, and what a shift does
#
# **Labels.** Calibrate over 20 flights with three kinds of label on grey panels, then test on vegetation plots with their true $F$:
# - `zero`: $F = 0$ on the panel;
# - `injected`: fluorescence added numerically, through the analyst's own gains;
# - `optical`: a source of known radiance (an LED) in the scene, seen through the optics, whose scale is known to 3 % (one draw per campaign; the value of Week 2.14, assumed).
#
# Three worlds: the budget is right; the true **scale** error is three times the stated 2 %; the vegetation has a reflectance **slope** of 0.0002 per nm (the value of Week 2.4, assumed), which the panels do not.
#
# **Shift.** In the calibration flights the reference was seen within 1 minute. In the new flight the interval is 3 minutes. Compare the score $|\hat F - y|$ (constant width), the score normalised by the budget for 1 minute, and the score normalised by the budget evaluated with the actual time.

# %%
LED_SCALE = 0.03
WORLDS = {"as stated": dict(), "scale x3": dict(scale=3.0), "slope": dict(slope=2e-4)}


def label_experiment(world, rng, n_camp=1500, K=20, m=6, n_new=40):
    """q for each label type and the coverage on vegetation in new flights of the same campaigns."""
    w = {k: v for k, v in world.items() if k != "slope"}
    e = draw_errors(n_camp, K + n_new, m, rng, w)
    first, new = ({k: (v[:, sl] if v.shape[1] > 1 else v) for k, v in e.items()} for sl in (slice(0, K), slice(K, None)))
    r_p, F_p = np.full((n_camp, K, m), 0.5), rng.uniform(0.5, 2.5, (n_camp, K, m))                     # grey panels
    zero = np.zeros_like(F_p)
    led = F_p / (1 + LED_SCALE * rng.standard_normal((n_camp, 1, 1)))                                   # the radiance really emitted when F_p is stated
    # >>> SOLUTION
    obs = {"zero": (observe(r_p, zero, first, rng), zero), "injected": (observe(r_p, zero, first, rng, injected=F_p), F_p),
           "optical": (observe(r_p, led, first, rng), F_p)}
    # === STUB
    #| obs = {...}      # TODO: {"zero": (observation, label), "injected": ..., "optical": ...} on the panels
    # <<< END
    r_v, F_v = plots_of(n_camp, n_new, m, rng)
    Fv, vv = analyse(observe(r_v, F_v, new, rng, slope=world.get("slope", 0.0)))
    u_v, high, out = u_of(vv), F_v > 2.0, {}
    for name, (ob, y) in obs.items():
        Fh, v = analyse(ob)
        q = flight_quantile(np.abs(Fh - y) / u_of(v))
        hit = np.abs(Fv - F_v) <= q[:, None, None] * u_v
        out[name] = dict(q=float(np.median(q)), coverage=float(hit.mean()), coverage_high_F=float(hit[high].mean()))
    out["bias"] = float((Fv - F_v).mean())
    return out


lab_rng = np.random.default_rng(6)
results["labels"] = {name: label_experiment(w, lab_rng) for name, w in WORLDS.items()}
print(f"{'world':12s} {'labels':10s} {'q':>6s} {'coverage on vegetation':>23s} {'where F > 2':>12s}")
for name, o in results["labels"].items():
    for lab in ("zero", "injected", "optical"):
        print(f"{name:12s} {lab:10s} {o[lab]['q']:6.2f} {o[lab]['coverage']:23.3f} {o[lab]['coverage_high_F']:12.3f}")
print(f"mean error on vegetation with the slope: {results['labels']['slope']['bias']:+.3f}")

# the shift: 1 minute in the calibration flights, 3 minutes in the new one
sh = np.random.default_rng(7)
n_c, K, m = 1500, 20, 6
e_ = draw_errors(n_c, K + 40, m, sh)
e_["time"][:, K:] *= 3.0
r_, F_ = plots_of(n_c, K + 40, m, sh)
ob = observe(r_, F_, e_, sh)
Fh, v_1 = analyse(ob)
_, v_3 = analyse(ob, minutes=3.0 * A1["dt_max_min"])
err, u1, u3 = np.abs(Fh - F_), u_of(v_1), u_of(v_3)
# >>> SOLUTION
q_abs, q_norm = flight_quantile(err[:, :K]), flight_quantile(err[:, :K] / u1[:, :K])
shift = dict(absolute=float(np.mean(err[:, K:] <= q_abs[:, None, None])), normalised_old_time=float(np.mean(err[:, K:] <= q_norm[:, None, None] * u1[:, K:])),
             normalised_actual_time=float(np.mean(err[:, K:] <= q_norm[:, None, None] * u3[:, K:])), gum_actual_time=float(np.mean(err[:, K:] <= KP * u3[:, K:])))
# === STUB
#| shift = dict(absolute=..., normalised_old_time=..., normalised_actual_time=..., gum_actual_time=...)      # TODO: coverage in the new flights
# <<< END
results["shift"] = shift
print("3 minutes instead of 1 in the new flight:", {k: round(v, 3) for k, v in shift.items()})

# %% [markdown]
# **Checkpoint.** (i) In the world with the threefold scale error, which labels notice, and why not the others? (ii) No label type notices the slope. What kind of measurement would? (iii) After the shift the normalised score with the actual time still covers about 90 %. Is that the conformal guarantee?

# %% [markdown] solution
# **Answer.** (i) Only the optical source. Its light passes through the true gains, so the scores see the scale error: $\hat q$ rises from 1.88 to 2.30 and the coverage stays at 0.90, with 0.83 for plots with $F > 2$. A zero target multiplies the scale error by zero. Numerical injection uses the analyst's own gains and cancels it. Both report the same $\hat q$ as in the world where the budget is right, and their coverage on vegetation falls to 0.70 and 0.66. Even in the first world the injected labels give 0.88 and not 0.90: the scale error is in the vegetation's retrieval and not in their scores. The optical labels give 0.95 there, against 0.93 for true labels in M5: their intervals also pay for the 3 % of the source.
#
# (ii) The slope is a property of the vegetation. It shifts the retrieval by $+0.143$, more than twice the stated uncertainty of a plot, and the coverage is between 0.28 and 0.41 for all three. It takes a reference over vegetation from a method with different assumptions (a spectrometer that resolves the band, with its own budget, Week 2.14), or a non-fluorescent target with the spectral slope of a leaf. The general statement: a conformal interval covers **labels of the kind it was calibrated with**, on **targets of the kind it was calibrated on**.
#
# (iii) No. The theorem needs exchangeable scores, and the calibration and test flights differ in a known way. The normalised score remains nearly exchangeable because the budget describes correctly how the error grows with time. This is a model assumption, the same one that gives the GUM interval its coverage (0.93 for both). Without it, the coverage is 0.42 to 0.44.

# %% [markdown]
# ## M7. Validation against references, and the statement table
#
# **Scores (Week 2.14).** $\zeta = (\hat F - y)/\sqrt{u^2 + u_y^2}$ and $E_n = (\hat F - y)/\sqrt{U^2 + U_y^2}$ with $k = 2$.
#
# 1. *On the data*: the null test at plot scale, $\zeta$ of the 20 plots of the reference, and the truth map.
# 2. *In simulation*: a validation campaign of 6 flights with 5 zero-fluorescence panels each, 30 comparisons. Test "the mean of $\zeta$ is zero" in two ways: with 30 independent comparisons ($|\bar\zeta|\sqrt{30} > 1.96$), and with the flight as the unit ($t$ test on 6 flight means, 5 degrees of freedom). The budget is right, so each test should reject in 5 % of the campaigns. Report also the effective number of comparisons, $1/\mathbb V[\bar\zeta]$ for unit-variance scores.
# 3. *Power*: the same campaign analysed with the budget that lacks the assumed rows.
#
# The zero targets are used because the scale and session errors, which the whole campaign shares, vanish at $F = 0$; with a fluorescent reference even the flights would not be independent.

# %%
val = results["validation"] = {}
if ZERO:
    z_null = g_zero["F_plot"] / g_zero["u_plot"]
    val["null_plots"] = dict(n=len(z_null), sd=float(np.sqrt(np.mean(z_null**2))), mean=float(z_null.mean()), covered=int(np.sum(np.abs(z_null) <= KP)),
                             En_pass=int(np.sum(np.abs(z_null) / 2 <= 1)), u_plot=float(np.median(g_zero["u_plot"])))
    print(f"null test on the data ({KIND} budget): {len(z_null)} plots of one flight, rms of zeta {val['null_plots']['sd']:.2f}, mean {val['null_plots']['mean']:+.2f}, |E_n| <= 1 in {val['null_plots']['En_pass']}")

vr = np.random.default_rng(8)
n_c, n_fl, n_pan = 20_000, 6, 5
ob = observe(np.full((n_c, n_fl, n_pan), 0.5), np.zeros((n_c, n_fl, n_pan)), draw_errors(n_c, n_fl, n_pan, vr), vr)
Fz, vz = analyse(ob)


def mean_tests(z):
    """Rejection rates at 5 % of 'mean zeta = 0' with comparisons and with flights as units; effective number of comparisons."""
    # >>> SOLUTION
    n = z.shape[1] * z.shape[2]
    m, fm = z.mean(axis=(1, 2)), z.mean(axis=2)
    t = m / (fm.std(axis=1, ddof=1) / np.sqrt(z.shape[1]))
    return dict(naive=float(np.mean(np.abs(m) * np.sqrt(n) > 1.96)), by_flight=float(np.mean(np.abs(t) > stats.t.ppf(0.975, z.shape[1] - 1))),
                n_eff=float(np.mean(z**2) / m.var()), zeta_sd=float(np.sqrt(np.mean(z**2))), En_pass=float(np.mean(np.abs(z) <= 2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


val["zero_targets"] = dict(n_flights=n_fl, n_panels=n_pan, full=mean_tests(Fz / u_of(vz)), missing=mean_tests(Fz / u_of(vz, EXERCISED)))
for name in ("full", "missing"):
    t = val["zero_targets"][name]
    print(f"6 flights x 5 zero targets, {name:7s} budget: rms of zeta {t['zeta_sd']:.2f}, |E_n| <= 1 in {100 * t['En_pass']:.1f} %; mean zeta rejected: {100 * t['naive']:.1f} % counting comparisons,"
          f" {100 * t['by_flight']:.1f} % by flight; effective comparisons {t['n_eff']:.1f} of 30")

# sensitivity: the stated time since the reference, varied by three in each direction, when the truth stays as it was
results["sensitivity"] = {}
sr = np.random.default_rng(9)
F_s = np.full((4000, 1, 6), 1.5)
obs_s = observe(np.full_like(F_s, 0.4), F_s, draw_errors(4000, 1, 6, sr), sr)
for factor in (1 / 3, 1.0, 3.0):
    Fh, v = analyse(obs_s, minutes=factor * A1["dt_max_min"])
    o = results["sensitivity"][f"{factor:.3f}"] = dict(u_plot=float(np.median(u_of(v))), coverage=float(np.mean(np.abs(Fh - F_s) <= KP * u_of(v))))
    print(f"stated time x{factor:5.2f}: u(F) per plot {o['u_plot']:.4f}, GUM coverage when the truth is x1: {o['coverage']:.3f}")

# %% [markdown]
# **The statement table.** The heart of the report. For each interval: what it conditions on, under what assumption it covers, over what it averages, what breaks it, and the failure you demonstrated with its number. One entry per cell, no cell empty.

# %%
COLUMNS = ("conditions_on", "covers_if", "averages_over", "broken_by", "demonstrated")
# >>> SOLUTION
n_sc = results.get("scene_posterior", {})
one = results.get("conformal_one_flight", {}).get("one_depth", {})
STATEMENTS = {
    "GUM / Monte Carlo": dict(
        conditions_on="the measurement model, the effects table with its sizes, distributions and correlation forms, and the estimates of the inputs",
        covers_if="the table is complete, its sizes are the standard deviations of the actual errors, and the output distribution is the one used for the coverage factor",
        averages_over="repetitions in which every effect is drawn again, including the calibration and the session, which one user never repeats",
        broken_by="an effect missing from the table or understated; a wrong correlation form when pixels are averaged",
        demonstrated=f"without the assumed rows: coverage {three['gum_missing']['coverage']:.2f} per plot in new flights; one band depth for a wide field: {one.get('gum_coverage', float('nan')):.2f} per pixel"),
    "Bayesian, given b": dict(
        conditions_on="the data of this pixel or plot, the prior, the forward model, and the model parameters b (band depth, calibration, path) at their estimates",
        covers_if="truths are drawn from the prior, and the forward model and b are exact",
        averages_over="truths from the prior and noise, with b held fixed",
        broken_by="any error of b; it does not shrink with the number of pixels, and the posterior does",
        demonstrated=f"coverage {three['bayes_conditional']['coverage']:.2f} per plot in new flights"),
    "Bayesian, b marginalised": dict(
        conditions_on="the data, the priors of F and of b, and the form of the forward model",
        covers_if="truths and model parameters are drawn from their priors and the forward model has the right form",
        averages_over="truths, model parameters and noise, drawn from the model",
        broken_by="a wrong form of the model: the data then update the parameters towards wrong values, with confidence",
        demonstrated=f"F assumed constant within a plot, depth learned from the scene: {n_sc.get('covered', 'n/a')} of {n_sc.get('n_plots', 'n/a')} plots covered"),
    "Conformal": dict(
        conditions_on="nothing about the model; on the way the calibration units and the new unit were collected",
        covers_if="the new flight is exchangeable with the calibration flights, labels included, and K + 1 >= 1 / alpha",
        averages_over="calibration sets, new flights and the plots within them: marginal, not for this plot, this flight or this value of F",
        broken_by="calibration and test units that are not exchangeable: pixels or plots of one flight, another place in the frame, a longer time since the reference, vegetation in place of a panel",
        demonstrated=f"20 plots of one flight: coverage {three['conformal_one_flight']['coverage']:.2f} in new flights; central panel to the rest of the frame: {one.get('coverage_panel_to_rest', float('nan')):.2f}"),
}
# === STUB
#| STATEMENTS = {m: {c: "" for c in COLUMNS} for m in ("GUM / Monte Carlo", "Bayesian, given b", "Bayesian, b marginalised", "Conformal")}      # TODO: one sentence per cell
# <<< END
results["statements"] = STATEMENTS
for m_, row in STATEMENTS.items():
    print(f"\n{m_}")
    for c in COLUMNS:
        print(f"  {c:14s} {row[c]}")

# %% [markdown]
# **For your notes on your own instrument** (they become the discussion of the report).
# - How many flights with labels do you have, and how many could you have by the end of the season? What does that allow as a level?
# - Which of your labels pass through the optics? Which errors do they share with the calibration?
# - Which row of your budget would no measurement in your plan detect if it were three times larger?
# - Which of the three statements would you put next to a map of $F$ in a paper, and which sentence would have to stand beside it?

# %% [markdown] solution
# **Pointers.**
# - The usual answer is one to five flights, and then the 90 % conformal statement about a new flight does not exist: nine labelled flights are the minimum, and with exactly nine the interval is the largest score. Five flights allow a level of $5/6 = 83\,\%$.
# - Zero targets and numerical injection test the offset-like errors: noise, ratio map, time since the reference. They say nothing about errors proportional to $F$. A source in the scene tests the gains as well as its own radiance is known.
# - Common candidates: the scale (if all labels are made with your own calibration), the session term (one calibration session), everything specific to vegetation.
# - A defensible combination for a map: the GUM interval with its effects table; the null-test $\zeta$ per flight as evidence for the rows it exercises; the list of rows that no label has tested. The conformal factor is a check of the budget on average once there are enough flights. A posterior is the right product when prior information matters, which for this retrieval is at pixel scale, and it must contain the model-parameter error.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
