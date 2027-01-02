# %% [markdown]
# # Project 3 — A learned retrieval under shift
#
# **Two weeks, about 20 h.** The question: *when is a network that retrieves $F$ worth using in place of the FLD with its budget, and what may be claimed for it in a flight it has not seen?* `brief.md` states the required analyses and their acceptance criteria; this notebook is a scaffold organised by the milestones M0 to M7 of the brief. It runs end to end without any data of your own; M7 uses your data if `UQCOURSE_DATA` is set.
#
# How to work with it:
#
# 1. Read `brief.md`. Write down the decision rule and your version of the two tables of M0 before running anything.
# 2. Write every block marked `TODO`. Restructure freely, as long as `results.json` keeps the keys that `tests/test_lab.py` reads.
# 3. The last cell writes `results.json`; `python -m pytest semester3/3.15_project/tests/test_lab.py -q` marks it.
#
# **Three kinds of evidence, kept apart.**
# - *Simulated campaigns* (M1 to M6): many flights drawn from a stated budget. A teaching model. It shows what a method does under stated conditions and is no evidence about an instrument. It is also generous: every simulated flight has twelve labelled patches, spread over the time since the reference.
# - *The stand-in's flights* (M7): generated frames with known truth, **one** flight with a reference.
# - *Your data*, if `UQCOURSE_DATA` is set (M7).

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from uqcourse import data, spectra
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=4, suppress=True)
results = {}

ALPHA = 0.10                                  # all intervals of the project are 90 % intervals
KP = float(stats.norm.ppf(1 - ALPHA / 2))     # 1.645
STANDIN = data.using_standin()
print("M7 will use", "the synthetic stand-in" if STANDIN else f"your data at {data.data_root()}")

# %% [markdown]
# ## M0. Inputs, and two tables before the numbers
#
# **Inputs.** The sizes below are those of Project 1 (stand-in), rounded, typed in so that this notebook runs without any other. Replace them by yours. New here and assumed: the haze term, the season, the time after the reference and the size of a patch.
#
# **On paper, before any number.**
# 1. *The decision rule.* In which sense must the learned retrieval beat the FLD? The brief proposes one (section 2); adopt it or write your own, now.
# 2. *The component table.* For each of network spread, learned noise, propagated budget and conformal factor: what does it measure, and what is missing from it?
# 3. *The blindness table.* For each row of the budget: does an injected label contain it?

# %%
GAIN = (298.8, 288.8)           # DN per radiance unit, in-band and continuum camera (Project 1, calibration)
GAIN_E, READ = 0.5, 4.0         # DN per electron; read noise in DN (Week 1.5, Project 1)
N_FRAMES, N_PIX = 6, 64         # a patch is the mean of 8 x 8 pixels over 6 frames
U_FLAT = 7.87e-4                # flat-field residual, relative, per pixel (Project 1)
U_MAP = 8.7e-5                  # reference ratio map, relative (Project 1, derived from two rows of its budget)
SUN_30 = 8.65e-4                # largest relative drift of the band depth per minute since the reference, at a sun angle of 30 degrees (Project 1)
U_SCALE = 0.02                  # spectrometer scale, relative, common to both bands (Project 1)
U_SESSION = 0.0015 * 2**0.5     # session term, relative, differential (Project 1)
U_HEIGHT, KAPPA_F = 5.0, 4e-4   # m; absorption of fluorescence per metre (Project 1, Week 1.8)
U_HAZE = 3e-4                   # relative drift of the depth per minute from haze and thin cloud, one value per flight. ASSUMED, new here

WL = spectra.grid()
SZA = np.arange(15.0, 72.1, 0.5)
DEPTH = np.array([spectra.band_depth(WL, spectra.irradiance(WL, a)) for a in SZA])        # band depth against sun angle, the course's synthetic spectrum


def depth(sza):
    return np.interp(sza, SZA, DEPTH)


SLOPE = {a: float((np.log(depth(a + 1)) - np.log(depth(a - 1))) / 2) for a in (20, 30, 45, 60)}        # relative change of d per degree
RATE = SUN_30 / abs(SLOPE[30])                # largest rate of the sun angle, degrees per minute, that gives SUN_30 at 30 degrees
TRAIN_SZA, TRAIN_MIN = (20.0, 45.0), (0.0, 3.0)        # the season in which labels were collected. ASSUMED
_a = np.linspace(*TRAIN_SZA, 251)
SUN = float(RATE * np.sqrt(np.mean(np.gradient(np.log(depth(_a)), _a) ** 2)))        # the same row for the whole season: a fair baseline states the right size
ROWS_VISIBLE = ("frame noise", "flat field", "ratio map", "sun drift", "haze drift")
ROWS_HIDDEN = ("scale", "session", "path height")

results["settings"] = dict(alpha=ALPHA, n_frames=N_FRAMES, n_pix=N_PIX, u_scale=U_SCALE, u_session=U_SESSION, u_flat=U_FLAT, u_map=U_MAP, sun=SUN, sun_30=SUN_30, u_haze=U_HAZE, u_height=U_HEIGHT, kappa_F=KAPPA_F,
                           gain=list(GAIN), rate=RATE, slope={str(k): v for k, v in SLOPE.items()}, depth_30=float(depth(30)), depth_60=float(depth(60)))
print("relative change of the band depth per degree of sun angle:", {k: f"{100 * v:.2f} %" for k, v in SLOPE.items()}, f"; sun angle moves by up to {RATE:.3f} deg/min; drift row {SUN:.6f} per minute")

# %% [markdown]
# ## M1. Simulated campaigns, and the FLD with its budget
#
# **The simulation.** One campaign has one calibration; each flight has one sun angle $\theta$, one rate $q$ of the sun angle (known from the clock), one haze drift $w$, one height error. Before the flight the reference is seen and gives the band depth $\hat d$. A patch is seen $t$ minutes later, when the depth is
# $$d = d\big(\theta + q\,t\big)\,(1 + w\,t).$$
# The analyst has six numbers per patch, $\mathbf x = (\hat L_\text{in}, \hat L_\text{out}, \hat d, \theta, q, t)$.
#
# | Drawn once per | Effects |
# |---|---|
# | campaign | spectrometer scale, session differential |
# | flight | $\theta$, $q$, haze drift, path height |
# | patch | $t$, reflectance, $F$; frame noise, flat field, ratio map |
#
# **Two kinds of patch.** `panel`: a grey, non-fluorescent target with fluorescence $\iota$ injected numerically after the calibration; the label is $\iota$. `field`: vegetation; its true $F$ is known to the simulation and to nobody else. Only panels may be used for training and calibration.
#
# **The baseline.** The FLD with $\hat d$, and its budget as Project 1 writes it. The drift of the sun is treated there as an unknown of either sign, rectangular with half-width `SUN` $\cdot\,t$ (the value of Project 1, scaled from 30° to the season), although $\theta$, $q$ and $t$ are known. Propagate each row through $F = (L_\text{in} - d L_\text{out})/(1 - d)$.
#
# **Acceptance.** On field patches of the training season the root mean square of error over $u$ is 1 within 10 %.

# %%
IN, OUT, D, TH, Q, T = range(6)               # the columns of x


def campaign_errors(n_camp, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return dict(scale=scale * U_SCALE * rng.standard_normal((n_camp, 1, 1)), session=U_SESSION * rng.standard_normal((n_camp, 1, 1)))


def band_noise_var(L, g):
    """Variance of the radiance of a patch from photon and read noise."""
    return (GAIN_E * g * np.clip(L, 0, None) + READ**2) / g**2 / (N_FRAMES * N_PIX)


def flights(err, K, m, seed, kind="field", sza=TRAIN_SZA, minutes=TRAIN_MIN, haze=1.0, height=1.0, slope=0.0):
    """K flights of m patches in each campaign of `err`. Returns x of shape (C, K, m, 6) and the label or truth (C, K, m).

    A third of the patches of every flight falls into each third of `minutes`. `haze`, `height`, `slope` change the truth without telling the analyst.
    """
    rng, C = np.random.default_rng(seed), len(err["scale"])
    f, p = (C, K, 1), (C, K, m)
    th, q = rng.uniform(*sza, f), rng.uniform(-RATE, RATE, f)
    w, dh = haze * U_HAZE * rng.standard_normal(f), height * U_HEIGHT * rng.standard_normal(f)
    t = minutes[0] + (minutes[1] - minutes[0]) * (np.arange(m) % 3 + rng.uniform(size=p)) / 3
    d0, d = depth(th), depth(th + q * t) * (1 + w * t)
    E_out = 1200 * np.cos(np.radians(th)) / np.cos(np.radians(30))
    u_r, u_F = rng.uniform(size=p), rng.uniform(size=p)
    g_in, g_out = 1 / (1 + err["scale"] + err["session"] / 2), 1 / (1 + err["scale"] - err["session"] / 2)        # true over stated radiance, inverted
    if kind == "panel":
        R, F, y = (0.2 + 0.3 * u_r) * E_out / np.pi, 0.0, 3.0 * u_F
        L_in, L_out = d * R * g_in + y, R * g_out + y                          # injection acts after the calibration
    else:
        r, F = 0.3 + 0.2 * u_r, 0.5 + 2.0 * u_F
        R, y, F_sensor = r * E_out / np.pi, F, F * (1 - KAPPA_F * dh / (1 - d))
        L_in, L_out = (d * R + F_sensor) * g_in, (R * (1 - slope * 2.8 / r) + F_sensor) * g_out        # slope per nm over the 2.8 nm between the bands
    L_in, L_out = (L + np.sqrt(band_noise_var(L, g) + (U_FLAT * L) ** 2 / N_PIX) * rng.standard_normal(p) for L, g in ((L_in, GAIN[0]), (L_out, GAIN[1])))
    d_hat = d0 * g_in / g_out * (1 + U_MAP * rng.standard_normal(p))
    return np.stack([L_in, L_out, d_hat, np.broadcast_to(th, p), np.broadcast_to(q, p), t], axis=-1), y


def fld_budget(x):
    """FLD estimate, its gain G = dF per unit relative error of the depth (sign dropped), and the variance of every row."""
    L_in, L_out, d, t = x[..., IN], x[..., OUT], x[..., D], x[..., T]
    # >>> SOLUTION
    F = (L_in - d * L_out) / (1 - d)
    G = d * (L_out - F) / (1 - d)
    var = {"frame noise": (band_noise_var(L_in, GAIN[0]) + d**2 * band_noise_var(L_out, GAIN[1])) / (1 - d) ** 2,
           "flat field": U_FLAT**2 / N_PIX * (L_in**2 + (d * L_out) ** 2) / (1 - d) ** 2,
           "ratio map": (G * U_MAP) ** 2, "sun drift": (G * SUN * t) ** 2 / 3, "haze drift": (G * U_HAZE * t) ** 2,
           "scale": (F * U_SCALE) ** 2, "session": (F * U_SESSION * (1 + d) / (2 * (1 - d))) ** 2, "path height": (F * KAPPA_F * U_HEIGHT / (1 - d)) ** 2}
    # === STUB
    #| F = G = ...      # TODO: the FLD and |dF / d ln d|
    #| var = {}         # TODO: one entry per name in ROWS_VISIBLE + ROWS_HIDDEN
    # <<< END
    return F, G, var


def total(var, rows):
    return sum(var[r] for r in rows)


def judge(F, u, y):
    """Coverage, rms error, mean width and interval score of F +- 1.645 u. The score is kept per campaign as well."""
    e, h = np.abs(F - y), KP * u
    score = (2 * h + 2 / ALPHA * np.clip(e - h, 0, None)).mean(axis=(1, 2))
    return dict(coverage=float((e <= h).mean()), rmse=float(np.sqrt((e**2).mean())), width=float(2 * h.mean()), score=float(score.mean()), score_by_campaign=score.tolist())


N_CAMP, M_PATCH, N_NEW = 12, 12, 100
K_TRAIN, K_CAL = 24, 20
ERR = campaign_errors(N_CAMP, 315)
x_f, y_f = flights(ERR, N_NEW, M_PATCH, 1, "field")
F_f, G_f, v_f = fld_budget(x_f)
u_f = np.sqrt(total(v_f, ROWS_VISIBLE + ROWS_HIDDEN))
results["baseline"] = dict(G_median=float(np.median(G_f)), u_median=float(np.median(u_f)), z_rms=float(np.sqrt(np.mean(((F_f - y_f) / u_f) ** 2))),
                           shares={r: float(np.mean(v_f[r] / u_f**2)) for r in ROWS_VISIBLE + ROWS_HIDDEN})
results["settings"].update(n_campaigns=N_CAMP, m=M_PATCH, n_new=N_NEW, K_train=K_TRAIN, K_cal=K_CAL)
b = results["baseline"]
print(f"FLD on field patches: median u(F) {b['u_median']:.4f}, rms of error / u {b['z_rms']:.3f}, median gain G {b['G_median']:.1f}")
print("shares of the variance:", {k: round(v, 3) for k, v in b["shares"].items()})

# %% [markdown]
# **Checkpoint.** (i) Which row of the budget could a learned retrieval remove, and which could it not? (ii) Which rows are absent from the panel patches? Read it from `flights`.

# %% [markdown] solution
# **Answer.** (i) The sun drift, 54 % of the variance on average: it is a function of $\theta$, $q$ and $t$, all known. The haze drift has the same form and a coefficient that nobody knows before the flight is labelled. Noise, flat field and map are random. (ii) Scale, session and path height. They multiply $F$, and the light of the panel contains no $F$: the injected radiance is added after the calibration, in the analyst's own units.

# %% [markdown]
# ## M2. Two learned retrievals, and the smallest physical repair
#
# **Hybrid.** A network with inputs $(\theta, q, t)$ corrects the band depth, and the FLD does the rest:
# $$\tilde d = \hat d\,\big(1 + 0.002\,h_\theta(\theta, q, t)\big), \qquad \mu = \frac{\hat L_\text{in} - \tilde d\,\hat L_\text{out}}{1 - \tilde d}, \qquad \log\sigma = \log\frac{G}{100} - 3 + s_\theta(\theta, q, t, \hat L_\text{out}).$$
# An injected $\iota$ passes through $\mu$ unchanged, whatever the weights are (Week 3.1, section 7; the correction $h$ does not see the radiances).
#
# **Direct.** The same six numbers, standardised, go into a network that returns $\mu$ and $\log\sigma$. Nothing tells it that two products of size 100 have to cancel (Week 3.2).
#
# **Loss.** β-NLL with $\beta = \tfrac12$ (Week 3.1), ensembles of five members (Week 3.5). All campaigns and members are trained at once as one batch of small networks.
#
# **Repair.** The FLD with two fitted coefficients: $\tilde d = \hat d\,\big[1 + q t\,(c_0 + c_1(\theta - 32.5))\big]$, by weighted least squares on the same labels, with a covariance from the scatter between flights. It is the control that a learned retrieval must face: if two numbers do as well, the network has no case.
#
# **Choosing the weight decay.** Four pilot campaigns, used for nothing else. Compare three values by the log score (i) on held-out *patches* of the training flights and (ii) on held-out *flights*.

# %%
N_MEMBERS, HIDDEN, STEPS = 5, 24, 800


class Hybrid:
    """Mean and log-sd networks around the FLD. centre, width: standardisation of the last three columns; gain: size of the depth correction."""

    def __init__(self, centre=(32.5, 0.0, 1.5), width=(7.2, 0.092, 0.87), gain=2e-3, bright=(130.0, 40.0)):
        self.c, self.w, self.gain, self.bright = centre, width, gain, bright
        self.sizes = ((3, HIDDEN, HIDDEN, 1), (4, 16, 1))

    def inputs(self, x):
        return torch.stack([(x[..., 3 + i] - c) / w for i, (c, w) in enumerate(zip(self.c, self.w))], dim=-1)

    def forward(self, nets, x):
        """nets = (mean net, sd net); x: (batch, n, 6). Returns mu and log sigma, each (batch, n)."""
        a = self.inputs(x)
        L_in, L_out, d = x[..., IN], x[..., OUT], x[..., D]
        b = torch.cat([a, ((L_out - self.bright[0]) / self.bright[1])[..., None]], dim=-1)
        # >>> SOLUTION
        d = d * (1 + self.gain * mlp(nets[0], a))
        mu = (L_in - d * L_out) / (1 - d)
        G = d * (L_out - mu) / (1 - d)
        return mu, torch.log(G / 100) - 3 + mlp(nets[1], b).clamp(-4, 4)
        # === STUB
        #| raise NotImplementedError("TODO")      # the three formulas above; clamp the output of the sd net to [-4, 4]
        # <<< END


class Direct(Hybrid):
    def __init__(self):
        super().__init__()
        self.sizes = ((6, HIDDEN, HIDDEN, 1), (6, 16, 1))

    def forward(self, nets, x):
        z = torch.cat([((x[..., :3] - torch.tensor([52.0, 130.0, 0.39], dtype=x.dtype)) / torch.tensor([15.0, 40.0, 0.017], dtype=x.dtype)), self.inputs(x)], dim=-1)
        return 1.5 + mlp(nets[0], z), -2 + mlp(nets[1], z).clamp(-6, 6)


def init(batch, sizes, gen):
    """Weights and biases of `batch` independent networks; the last layer starts small."""
    out = []
    for k, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        w = torch.randn(batch, i, o, generator=gen) / i**0.5 * (0.1 if k == len(sizes) - 2 else 1.0)
        out += [w.requires_grad_(), torch.zeros(batch, 1, o).requires_grad_()]
    return out


def mlp(par, x):
    for k in range(0, len(par), 2):
        x = x @ par[k] + par[k + 1]
        if k < len(par) - 2:
            x = torch.tanh(x)
    return x[..., 0]


def beta_nll(mu, log_sd, y):
    """beta-NLL with beta = 1/2 per case: NLL times sigma, the factor not differentiated (Week 3.1)."""
    # >>> SOLUTION
    return torch.exp(log_sd.detach()) * (log_sd + 0.5 * (y - mu) ** 2 * torch.exp(-2 * log_sd))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def train(model, x, y, seed, members=N_MEMBERS, decay=1e-3, steps=STEPS):
    """One ensemble per campaign. x: (C, K, m, 6). Returns the networks, batch = C * members."""
    flat = lambda a: torch.tensor(np.array(a), dtype=torch.float32).flatten(1, 2).repeat_interleave(members, 0)
    X, Y, gen = flat(x), flat(y), torch.Generator().manual_seed(seed)
    nets = [init(len(X), s, gen) for s in model.sizes]
    par = nets[0] + nets[1]
    opt = torch.optim.Adam(par, 1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = beta_nll(*model.forward(nets, X), Y).mean(dim=1).sum() + decay * sum((w**2).sum() for w in par[::2])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return [[w.detach().double() for w in n] for n in nets]


def predict(model, nets, x, members=N_MEMBERS):
    """Ensemble mean F, learned variance, variance of the members' means, and the Jacobian dF/dx of the ensemble mean."""
    X = torch.tensor(np.array(x), dtype=torch.float64).flatten(1, 2).requires_grad_()
    mu, log_sd = (a.reshape(len(x), members, -1) for a in model.forward(nets, X.repeat_interleave(members, 0)))
    back = lambda a: a.detach().numpy().reshape(x.shape[:-1])
    # >>> SOLUTION
    F = mu.mean(dim=1)
    J = torch.autograd.grad(F.sum(), X)[0]
    return dict(F=back(F), noise=back(torch.exp(2 * log_sd).mean(dim=1)), spread=back(mu.var(dim=1)), J=J.numpy().reshape(x.shape))
    # === STUB
    #| raise NotImplementedError("TODO")      # dict(F, noise, spread, J); one backward pass gives the Jacobian of every patch (Week 3.2)
    # <<< END


def log_score(o, y):
    v = o["noise"] + o["spread"]
    return float(np.mean(0.5 * np.log(2 * np.pi * v) + (o["F"] - y) ** 2 / (2 * v)))


def split(x, y, sl):
    return x[:, :, sl], y[:, :, sl]


hybrid, direct = Hybrid(), Direct()
pilot = campaign_errors(4, 99)
xp, yp = flights(pilot, K_TRAIN, 2 * M_PATCH, 98, "panel")
xq, yq = flights(pilot, N_NEW, M_PATCH, 97, "panel")
results["weight_decay"] = {}
for decay in (1e-4, 1e-3, 1e-2):
    nets = train(hybrid, *split(xp, yp, slice(0, M_PATCH)), seed=0, decay=decay)
    held = split(xp, yp, slice(M_PATCH, None))
    results["weight_decay"][f"{decay:g}"] = r = dict(patches=log_score(predict(hybrid, nets, held[0]), held[1]), flights=log_score(predict(hybrid, nets, xq), yq))
    print(f"weight decay {decay:g}: log score on held-out patches {r['patches']:+.3f}, on held-out flights {r['flights']:+.3f}")
DECAY = float(min(results["weight_decay"], key=lambda k: results["weight_decay"][k]["flights"]))
results["settings"].update(decay=DECAY, members=N_MEMBERS, steps=STEPS, hidden=HIDDEN)
print("chosen by flights:", DECAY, "; by patches it would have been", min(results["weight_decay"], key=lambda k: results["weight_decay"][k]["patches"]))

# %% [markdown]
# Now the campaigns of the project: 24 training flights with 12 labelled patches each, and 12 further patches in the *same* flights that are kept for a test within the flights.

# %%
def repair_basis(x):
    qt = x[..., Q] * x[..., T]
    return np.stack([qt, qt * (x[..., TH] - 32.5)], axis=-1)


def fit_repair(x, y):
    """Coefficients (C, 2) of the relative depth correction, and their covariance from the scatter between flights."""
    F, G, v = fld_budget(x)
    A, e, w = G[..., None] * repair_basis(x), F - y, 1 / total(v, ("frame noise", "flat field", "ratio map", "haze drift"))
    # >>> SOLUTION
    H = np.einsum("ckmi,ckm,ckmj->cij", A, w, A)                                # F_hat - F = G * correction, because d_hat is too small by it
    c = np.linalg.solve(H, np.einsum("ckmi,ckm,ckm->ci", A, w, e)[..., None])[..., 0]
    s = np.einsum("ckmi,ckm,ckm->cki", A, w, e - np.einsum("ckmi,ci->ckm", A, c))         # score of each flight
    Hi, K = np.linalg.inv(H), x.shape[1]
    return c, K / (K - 2) * Hi @ np.einsum("cki,ckj->cij", s, s) @ Hi
    # === STUB
    #| raise NotImplementedError("TODO")      # weighted least squares of e on A per campaign; covariance with the flight as the unit (sandwich)
    # <<< END


def repaired_budget(x, c, V):
    """FLD with the corrected depth; the row 'sun drift' becomes the uncertainty of the two coefficients."""
    B, x2 = repair_basis(x), x.copy()
    x2[..., D] = x[..., D] * (1 + np.einsum("ckmi,ci->ckm", B, c))
    F, G, v = fld_budget(x2)
    v["sun drift"] = G**2 * np.einsum("ckmi,cij,ckmj->ckm", B, V, B)
    return F, G, v


pool, y_pool = flights(ERR, 48, 2 * M_PATCH, 2, "panel")
x_tr, y_tr = pool[:, :K_TRAIN, :M_PATCH], y_pool[:, :K_TRAIN, :M_PATCH]
NETS = {"hybrid": train(hybrid, x_tr, y_tr, seed=1, decay=DECAY), "direct": train(direct, x_tr, y_tr, seed=2, decay=DECAY)}
MODELS = {"hybrid": hybrid, "direct": direct}
COEF, COEF_V = fit_repair(x_tr, y_tr)
results["repair"] = dict(c0=float(COEF[:, 0].mean()), c1=float(COEF[:, 1].mean()), u_c0=float(np.sqrt(COEF_V[:, 0, 0]).mean()), sd_c0=float(COEF[:, 0].std(ddof=1)), slope_30=SLOPE[30])

SETS = {"within": (pool[:, :K_TRAIN, M_PATCH:], y_pool[:, :K_TRAIN, M_PATCH:]), "new flights, panels": flights(ERR, N_NEW, M_PATCH, 3, "panel"), "new flights, field": (x_f, y_f)}
results["rmse"] = {}
print(f"two-coefficient repair: c0 = {results['repair']['c0']:.5f} per degree (true slope at 30 deg {SLOPE[30]:.5f}), c1 = {results['repair']['c1']:.6f}")
print(f"{'rms error of F':22s}" + "".join(f"{n:>10s}" for n in ("FLD", "repair", "hybrid", "direct")))
for name, (x, y) in SETS.items():
    est = dict(FLD=fld_budget(x)[0], repair=repaired_budget(x, COEF, COEF_V)[0], **{k: predict(MODELS[k], NETS[k], x)["F"] for k in NETS})
    results["rmse"][name] = {k: float(np.sqrt(np.mean((F - y) ** 2))) for k, F in est.items()}
    print(f"{name:22s}" + "".join(f"{v:10.4f}" for v in results["rmse"][name].values()))

# what the hybrid has learned: the relative depth correction at q = +0.1 deg/min, t = 2 min, against the sun angle
th = np.linspace(18, 68, 101)
probe = np.zeros((N_CAMP, 1, len(th), 6))
probe[..., TH], probe[..., Q], probe[..., T] = th, 0.1, 2.0
with torch.no_grad():
    h = mlp(NETS["hybrid"][0], hybrid.inputs(torch.tensor(probe).flatten(1, 2)).repeat_interleave(N_MEMBERS, 0)).numpy().reshape(N_CAMP, N_MEMBERS, -1)
net_c, rep_c, true_c = 100 * 2e-3 * h.mean(axis=1), 100 * np.einsum("ckmi,ci->cm", repair_basis(probe), COEF), 100 * (depth(th + 0.2) / depth(th) - 1)
results["correction_at_60"] = dict(true=float(np.interp(60, th, true_c)), hybrid=float(np.interp(60, th, net_c.mean(axis=0))), repair=float(np.interp(60, th, rep_c.mean(axis=0))))
print("relative depth correction at 60 deg, in %:", {k: round(v, 3) for k, v in results["correction_at_60"].items()})
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(th, true_c, "k", label="true")
for c_, col, lab in ((net_c, "C0", "hybrid network"), (rep_c, "C1", "two coefficients")):
    ax.plot(th, c_.mean(axis=0), col, label=lab)
    ax.fill_between(th, c_.min(axis=0), c_.max(axis=0), color=col, alpha=0.2)
ax.axvspan(*TRAIN_SZA, color="0.9", zorder=0); ax.set_xlabel("sun zenith angle (deg); grey: training range"); ax.set_ylabel("depth correction (%)")
ax.set_title("correction at 0.1 deg/min, 2 min (band: range over campaigns); simulated", fontsize=9); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) The two ways of holding data out prefer different weight decays. Why, and what does the network use to do well on held-out patches? (ii) The hybrid's error within the flights is smaller than in new flights, the FLD's is not. What did it learn that it should not have? (iii) Why does the direct network do so much worse with the same inputs?

# %% [markdown] solution
# **Answer.** (i) Held-out patches of the training flights prefer the weakest decay (log score $-1.68$), held-out flights reject it ($+1.46$, against $-1.32$ for 0.001 and $-1.29$ for 0.01). $\theta$ and $q$ are constant within a flight, so 24 flights are 24 points in the plane of these two inputs, and a flexible network can attach a correction of its own to each. That helps on other patches of the same flight and harms in the next one. A random split by patch selects for it.
#
# (ii) The haze drift of each training flight. Its coefficient is not a function of anything known, but it is constant in a flight, and the network reads the flight from $(\theta, q)$. The error is 0.051 within the flights and 0.068 on panels of new ones. The repair, with two coefficients for 24 flights, goes from 0.056 to 0.061; the FLD has learned nothing and has 0.107 and 0.104. On the field the FLD, the repair and the hybrid have a larger error than on panels, because scale, session and path act there.
#
# (iii) It has to learn that $\hat L_\text{in}$ and $\hat d\hat L_\text{out}$ cancel. The median gain is 94: a relative error of 0.1 % in the learned cancellation costs 0.09 in $F$. Its error of 0.11 in new flights is therefore a good fit by the standards of networks and a poor retrieval. The FLD layer supplies the cancellation exactly. At low sun (M5) the direct network is wrong by 1.7.

# %% [markdown]
# ## M3. The budget through the network, and the ablation
#
# **Propagation (Week 3.2).** With $\mathbf J = \partial\mu/\partial\mathbf x$ of the ensemble mean, each effect of the budget has an error direction in $\mathbf x$: the scale moves $(\hat L_\text{in}, \hat L_\text{out})$ by a common factor, the session term by $\pm\tfrac12$ and $\hat d$ by the full amount, haze moves $\hat d$ by $u_\text{haze}\,t$, noise moves each band on its own. The path height acts on the true $F$ and multiplies the output.
#
# **Which rows to add.** The learned variance is the scatter of the *labels* around the network. Every effect that the labelled patches contain is already in it. Only the rows that they do not contain (`ROWS_HIDDEN`) may be added.
#
# | Key | Variance |
# |---|---|
# | `spread` | variance of the five members' means |
# | `learned noise` | mean of the members' $\sigma^2$ |
# | `propagated budget` | all rows through $\mathbf J$, nothing learned |
# | `spread + noise` | the deep ensemble as published |
# | `spread + noise + hidden rows` | the proposal |
# | `counted twice` | spread + noise + all rows |
#
# **Report** coverage and interval score of $\mu \pm 1.645\,u$ for each, within the training flights, in new flights on panels, and in new flights on the field.

# %%
def propagate(x, o):
    """Variance of each row of the budget at the output of a learned retrieval with Jacobian o['J']."""
    J, d = o["J"], x[..., D]
    along = lambda a, b, c: (J[..., IN] * a + J[..., OUT] * b + J[..., D] * c) ** 2                # variance from one fully correlated error with these components
    L_in, L_out = x[..., IN], x[..., OUT]
    # >>> SOLUTION
    return {"frame noise": J[..., IN] ** 2 * band_noise_var(L_in, GAIN[0]) + J[..., OUT] ** 2 * band_noise_var(L_out, GAIN[1]),
            "flat field": U_FLAT**2 / N_PIX * ((J[..., IN] * L_in) ** 2 + (J[..., OUT] * L_out) ** 2),
            "ratio map": along(0, 0, d * U_MAP), "sun drift": 0 * d, "haze drift": along(0, 0, d * U_HAZE * x[..., T]),
            "scale": along(L_in * U_SCALE, L_out * U_SCALE, 0), "session": along(L_in * U_SESSION / 2, -L_out * U_SESSION / 2, d * U_SESSION),
            "path height": (o["F"] * KAPPA_F * U_HEIGHT / (1 - d)) ** 2}
    # === STUB
    #| raise NotImplementedError("TODO")      # one entry per row; 'sun drift' is zero: the network has corrected it
    # <<< END


def ablation_variances(x, o):
    w = propagate(x, o)
    hidden, every = total(w, ROWS_HIDDEN), total(w, ROWS_VISIBLE + ROWS_HIDDEN)
    # >>> SOLUTION
    return {"spread": o["spread"], "learned noise": o["noise"], "propagated budget": every, "spread + noise": o["spread"] + o["noise"],
            "spread + noise + hidden rows": o["spread"] + o["noise"] + hidden, "counted twice": o["spread"] + o["noise"] + every}
    # === STUB
    #| return {}      # TODO: the six variances of the table
    # <<< END


results["ablation"], results["component_sd"] = {}, {}
for name, (x, y) in SETS.items():
    o = predict(hybrid, NETS["hybrid"], x)
    w = propagate(x, o)
    results["component_sd"][name] = {"spread": float(np.sqrt(np.median(o["spread"]))), "learned noise": float(np.sqrt(np.median(o["noise"]))), "hidden rows": float(np.sqrt(np.median(total(w, ROWS_HIDDEN)))),
                                     "visible rows": float(np.sqrt(np.median(total(w, ROWS_VISIBLE)))), "rmse": float(np.sqrt(np.mean((o["F"] - y) ** 2)))}
    results["ablation"][name] = {k: judge(o["F"], np.sqrt(v), y) for k, v in ablation_variances(x, o).items()}
    F, _, v = fld_budget(x)
    results["ablation"][name]["FLD with its budget"] = judge(F, np.sqrt(total(v, ROWS_VISIBLE + ROWS_HIDDEN)), y)
print("hybrid: median standard deviations", {n: {k: round(v, 4) for k, v in c.items()} for n, c in results["component_sd"].items()})
print(f"\n{'coverage / interval score':32s}" + "".join(f"{n:>24s}" for n in SETS))
for k in results["ablation"]["within"]:
    print(f"{k:32s}" + "".join(f"{results['ablation'][n][k]['coverage']:15.3f} / {results['ablation'][n][k]['score']:.3f}" for n in SETS))

# the mean of a flight's patches: the learned variance does not say which part of it the patches share
x, y = SETS["new flights, field"]
o, n = predict(hybrid, NETS["hybrid"], x), M_PATCH
w, J = propagate(x, o), o["J"]
err_mean = np.abs((o["F"] - y).mean(axis=2))
root_mean = lambda v: np.sqrt(v).mean(axis=2) ** 2                       # an effect with the same sign in all patches: add linearly
shared = sum(root_mean(w[r]) for r in ("haze drift",) + ROWS_HIDDEN)
private = sum(w[r].mean(axis=2) / n for r in ("frame noise", "flat field", "ratio map"))
u_means = {"learned noise as independent": ((o["noise"] + o["spread"]).mean(axis=2)) / n + sum(root_mean(w[r]) for r in ROWS_HIDDEN), "rows with their correlation": private + shared}
results["flight_mean"] = {k: dict(coverage=float(np.mean(err_mean <= KP * np.sqrt(v))), u=float(np.sqrt(np.median(v)))) for k, v in u_means.items()}
results["flight_mean"]["rmse"] = float(np.sqrt(np.mean(err_mean**2)))
print("\nmean of the 12 patches of a flight:", {k: (v if isinstance(v, float) else {a: round(c, 3) for a, c in v.items()}) for k, v in results["flight_mean"].items()})

fig, ax = plt.subplots(figsize=(6.4, 3))
keys = list(results["ablation"]["within"])
for i, (name, mk) in enumerate(zip(SETS, "osD")):
    ax.plot([results["ablation"][name][k]["coverage"] for k in keys], np.arange(len(keys)) + 0.15 * (i - 1), mk, ms=5, label=name)
ax.axvline(1 - ALPHA, color="k", lw=0.6); ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("coverage of 90 % intervals"); ax.set_title("ablation of the hybrid's uncertainty; simulated campaigns", fontsize=9); ax.legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) What does each of the three components measure, and which of them knows about the haze? (ii) `counted twice` has the best coverage in new flights of all rows that use the learned noise. Is it the right total? (iii) Why does the interval for the flight mean fail when the learned variance is divided by 12?

# %% [markdown] solution
# **Answer.** (i) The spread measures how repeatable the training is (Week 3.5): 0.003 to 0.005 here, against errors of 0.05 to 0.08. The members see the same flights, learn the same haze drifts, and agree. The learned noise measures the scatter of the labels around the fit in the training flights: 0.042, with the part of the haze that was fitted as signal missing. It covers 88 % within those flights, 76 % on panels of new ones and 68 % on the field. The propagated budget contains haze at the stated size, whether or not a network has absorbed it, and the three hidden rows, and it knows nothing of the network's own errors: 96 %, 90 % and 84 %.
#
# (ii) No. It covers 92 % in new flights because two mistakes compensate: the between-flight error that the learned noise misses, and the rows that are added a second time. Within the training flights, where the learned noise is right, the same total covers 99.6 %. Nothing makes the two mistakes equal in another campaign. Its score in new flights (0.337) is nevertheless better than that of the proposal without calibration (0.377), which covers 79 %. The remedy is to measure the between-flight error, which M4 does with flights that were not used for training.
#
# (iii) The learned variance is one number per patch and does not say which part is shared. Divided by 12 it treats the haze drift, the same in all patches of the flight, as if it averaged out: $u = 0.034$ where the rms error is 0.068, and a coverage of 58 %. With each row carried with its own correlation form the coverage is 81 %. What is still missing is the error of the network's correction in a new flight, which no row describes. An effects table has a column for the correlation; a variance head has not.

# %% [markdown]
# ## M4. Calibration over flights, and the decision
#
# **Calibration.** Score $|\hat F - \iota| / u_\text{vis}$ on injected panels, with $u_\text{vis}^2$ the part of the variance that the labels contain (for the networks: spread + learned noise; for the FLD: `ROWS_VISIBLE`). The flight is the unit (Project 2, section 5C of its brief): $\hat q$ is the $\lceil(1 - \alpha)(K + 1)m\rceil$-th smallest of the $Km$ scores of $K = 20$ calibration flights that were not used for training. The final interval is
# $$\hat F \pm \sqrt{\hat q^2 u_\text{vis}^2 + 1.645^2\,u_\text{hid}^2}.$$
# The theorem covers $\hat q\,u_\text{vis}$ on injected labels of a new flight. The second term rests on the budget alone.
#
# **Compare with** the shortcut: $\hat q$ from the held-out patches of the *training* flights, treated as exchangeable.
#
# **Decision rule** (brief, section 2), fixed in M0. The learned retrieval is *worth using* under stated conditions if, in new flights on the field, (a) its interval score is lower than that of the FLD with its budget, the 95 % $t$ interval of the paired difference over campaigns lying below zero, and (b) its coverage is at least 0.85. The same comparison is then made against the repaired FLD.

# %%
def flight_quantile(s, alpha=ALPHA):
    """Conformal quantile with the flight as the unit. s: (..., K, m); returns (...), infinite if the rank exceeds K m."""
    K, m = s.shape[-2:]
    # >>> SOLUTION
    k = int(np.ceil((1 - alpha) * (K + 1) * m - 1e-9))
    if k > K * m:
        return np.full(s.shape[:-2], np.inf)
    return np.sort(s.reshape(*s.shape[:-2], K * m), axis=-1)[..., k - 1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def estimate(name, x, nets=None, coef=None):
    """F, variance that injected labels contain, variance that they do not, for one of the four retrievals."""
    if name in MODELS:
        o = predict(MODELS[name], (nets or NETS)[name], x)
        return o["F"], o["noise"] + o["spread"], total(propagate(x, o), ROWS_HIDDEN)
    F, _, v = fld_budget(x) if name == "FLD" else repaired_budget(x, *(coef or (COEF, COEF_V)))
    return F, total(v, ROWS_VISIBLE), total(v, ROWS_HIDDEN)


def paired(a, b):
    """Mean difference of two lists of campaign scores with its 95 % t interval: a - b."""
    diff = np.array(a) - np.array(b)
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return dict(mean=float(diff.mean()), lower=float(diff.mean() - half), upper=float(diff.mean() + half))


METHODS = ("FLD", "repair", "hybrid", "direct")
x_cal, y_cal = flights(ERR, K_CAL, M_PATCH, 4, "panel")
SCORES = {}
for name in METHODS:
    F, vis, hid = estimate(name, x_cal)
    SCORES[name] = np.abs(F - y_cal) / np.sqrt(vis)
QHAT = {name: flight_quantile(s)[:, None, None] for name, s in SCORES.items()}


def final(name, x, q=None, **kw):
    """Centre and standard uncertainty such that centre +- 1.645 u is the final interval."""
    F, vis, hid = estimate(name, x, **kw)
    return F, np.sqrt(((QHAT[name] if q is None else q) / KP) ** 2 * vis + hid)


def verdict(new, base):
    """The decision rule."""
    # >>> SOLUTION
    diff = paired(new["score_by_campaign"], base["score_by_campaign"])
    return dict(difference=diff, better=bool(diff["upper"] < 0), covers=bool(new["coverage"] >= 0.85), worth_using=bool(diff["upper"] < 0 and new["coverage"] >= 0.85))
    # === STUB
    #| raise NotImplementedError("TODO")      # dict(difference=paired(...), better, covers, worth_using)
    # <<< END


def compare(x, y, **kw):
    """The FLD with its budget as it stands (k = 1.645), and the four retrievals after calibration over flights."""
    F, vis, hid = estimate("FLD", x)
    out = {"FLD, budget": judge(F, np.sqrt(vis + hid), y)}
    for name in METHODS:
        out[f"{name}, calibrated"] = judge(*final(name, x, **kw), y)
    return out


def show(table):
    for k, t in table.items():
        d = paired(t["score_by_campaign"], table["FLD, budget"]["score_by_campaign"])
        print(f"  {k:20s} coverage {t['coverage']:.3f}  rms error {t['rmse']:.4f}  width {t['width']:.3f}  score {t['score']:.3f}" + ("" if k == "FLD, budget" else f"  against the FLD {d['mean']:+.3f} [{d['lower']:+.3f}, {d['upper']:+.3f}]"))


results["q_median"] = {k: float(np.median(v)) for k, v in QHAT.items()}
print("calibration factors (median over campaigns; 1.645 if the stated variance were right):", {k: round(v, 2) for k, v in results["q_median"].items()})
results["comparison"] = compare(x_f, y_f)
print("new flights of the training season, field patches:")
show(results["comparison"])
results["verdict"] = {"against FLD": verdict(results["comparison"]["hybrid, calibrated"], results["comparison"]["FLD, budget"]),
                      "against repair": verdict(results["comparison"]["hybrid, calibrated"], results["comparison"]["repair, calibrated"]),
                      "direct against FLD": verdict(results["comparison"]["direct, calibrated"], results["comparison"]["FLD, budget"])}
for k, v in results["verdict"].items():
    print(f"  {k}: worth using = {v['worth_using']} (difference of scores {v['difference']['mean']:+.3f} [{v['difference']['lower']:+.3f}, {v['difference']['upper']:+.3f}])")

# the shortcut: calibration on held-out patches of the training flights
x_w, y_w = SETS["within"]
F, vis, _ = estimate("hybrid", x_w)
s_w = np.sort((np.abs(F - y_w) / np.sqrt(vis)).reshape(N_CAMP, -1), axis=1)
q_w = s_w[:, int(np.ceil((1 - ALPHA) * (s_w.shape[1] + 1))) - 1][:, None, None]
results["split"] = dict(q_patches=float(np.median(q_w)), q_flights=results["q_median"]["hybrid"], n_patches=int(s_w.shape[1]))
x_n, y_n = SETS["new flights, panels"]
F, vis, _ = estimate("hybrid", x_n)
for key, q in (("patches", q_w), ("flights", QHAT["hybrid"])):
    results["split"][f"coverage_{key}"] = float(np.mean(np.abs(F - y_n) <= q * np.sqrt(vis)))
F, vis, _ = estimate("hybrid", x_w)
results["split"]["coverage_within"] = float(np.mean(np.abs(F - y_w) <= q_w * np.sqrt(vis)))
print("injected panels of new flights, visible part only:", {k: round(v, 3) for k, v in results["split"].items()})

# %% [markdown]
# **How many labelled flights does the network need?** Train on the first 6, 12, 24 and 48 flights of the pool; calibrate on the same 20 flights. The repair is fitted to the same labels.

# %%
results["learning_curve"] = {}
for K in (6, 12, 24, 48):
    xk, yk = pool[:, :K, :M_PATCH], y_pool[:, :K, :M_PATCH]
    nets_k = NETS if K == K_TRAIN else {"hybrid": train(hybrid, xk, yk, seed=1, decay=DECAY)}
    coef_k, row = fit_repair(xk, yk), {}
    for name, kw in (("hybrid", dict(nets=nets_k)), ("repair", dict(coef=coef_k))):
        Fc, vc, _ = estimate(name, x_cal, **kw)
        q = flight_quantile(np.abs(Fc - y_cal) / np.sqrt(vc))[:, None, None]
        t = judge(*final(name, x_f, q=q, **kw), y_f)
        row[name] = dict(coverage=t["coverage"], score=t["score"], q=float(np.median(q)), **{"against FLD": paired(t["score_by_campaign"], results["comparison"]["FLD, budget"]["score_by_campaign"])})
    results["learning_curve"][str(K)] = row
    print(f"{K:3d} training flights: " + "; ".join(f"{n} q {r['q']:.2f}, coverage {r['coverage']:.3f}, score {r['score']:.3f}, against the FLD {r['against FLD']['mean']:+.3f} [{r['against FLD']['lower']:+.3f}, {r['against FLD']['upper']:+.3f}]" for n, r in row.items()))
fig, ax = plt.subplots(figsize=(5.2, 3))
for name, col in (("hybrid", "C0"), ("repair", "C1")):
    lc = [results["learning_curve"][str(K)][name]["against FLD"] for K in (6, 12, 24, 48)]
    ax.errorbar([6, 12, 24, 48], [r["mean"] for r in lc], yerr=[[r["mean"] - r["lower"] for r in lc], [r["upper"] - r["mean"] for r in lc]], fmt="o-", capsize=3, color=col, label=name)
ax.axhline(0, color="k", lw=0.6); ax.set_xscale("log"); ax.set_xticks([6, 12, 24, 48], ["6", "12", "24", "48"]); ax.minorticks_off(); ax.set_xlabel("labelled training flights")
ax.set_ylabel("interval score minus FLD's"); ax.set_title("below zero: better than the FLD with its budget; simulated", fontsize=9); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Checkpoint.** (i) State the decision in one sentence with its conditions. (ii) The network and the two coefficients are fitted to the same labels. What does the network pay for not knowing the form of the correction? (iii) Why does calibration make the FLD's interval worse?

# %% [markdown] solution
# **Answer.** (i) For patches in new flights of the same season, with sizes of the effects as stated, and trained on 24 and calibrated on 20 labelled flights, the hybrid retrieval is worth using in place of the FLD with its budget: the interval score is 0.346 against 0.463, the paired difference $-0.118$ with a 95 % interval from $-0.144$ to $-0.091$, at a coverage of 93 %. It is not worth using in place of the FLD with two fitted coefficients, whose score is 0.303: the difference is $+0.043$ with an interval from 0.016 to 0.070. The direct network does not pass against either.
#
# (ii) Flights. With 6 training flights the repair is already better than the FLD ($-0.133$); the network is not distinguishable from it with 6 or 12, and passes with 24. At 48 flights the two scores are 0.321 and 0.300. The repair contains the facts that the correction vanishes at $t = 0$, is proportional to $q\,t$ and varies slowly with $\theta$. The network has to find them, and until it has, it stores flights instead.
#
# (iii) The budget of the FLD is nearly right in this simulation (rms of error over $u$ 1.02). Calibration replaces 1.645 by an estimate from 20 flights, conservative by construction (Project 2), median 2.09. The interval becomes 19 % wider, the coverage rises from 89 % to 93 %, and the score worsens by 0.032. Calibration pays where the stated variance is wrong: the factor of the hybrid is 2.62.

# %% [markdown]
# ## M5. Shift from flight to flight
#
# Three changes, nothing retrained and nothing recalibrated:
#
# | World | Change | Visible in the inputs? |
# |---|---|---|
# | `late` | all patches are seen 2 to 3 minutes after the reference | yes, inside the training range |
# | `low sun` | sun angle 55° to 65° instead of 20° to 45° | yes, outside the training range |
# | `haze` | the haze drift is four times the assumed one | no |
#
# For each: the table of M4; then three defences.
# 1. **Recalibration for a known shift (Week 2.12).** For `late`, use only the calibration patches with $t > 2$: every calibration flight has four, so the flights remain exchangeable units. For `low sun` the same idea needs calibration flights at that sun angle.
# 2. **Support check.** Flag a flight if its $\theta$, or any of its $t$, lies outside the training range.
# 3. **In-flight null test.** Twelve injected panel patches *in the new flight*: statistic $T = $ mean of the scores; alarm if $T$ exceeds the largest $T$ of the 20 calibration flights. For exchangeable flights the false-alarm rate is $1/21$.
#
# Then **abstention (Week 3.7)**: pool equal numbers of ordinary and low-sun flights, keep the half of the patches with the smallest stated uncertainty, and ask what was kept.

# %%
WORLDS = {"late": dict(minutes=(2.0, 3.0)), "low sun": dict(sza=(55.0, 65.0)), "haze": dict(haze=4.0)}
T_cal = SCORES["hybrid"].mean(axis=2)                                        # (C, K)
results["shift"], results["alarms"], SHIFTED = {}, {}, {}


def alarms(x_panel, y_panel):
    """Share of flights flagged by the support check and by the in-flight null test."""
    F, vis, _ = estimate("hybrid", x_panel)
    # >>> SOLUTION
    T_new = (np.abs(F - y_panel) / np.sqrt(vis)).mean(axis=2)
    outside = np.any([(x_panel[..., c] < lo) | (x_panel[..., c] > hi) for c, (lo, hi) in ((TH, TRAIN_SZA), (T, TRAIN_MIN))], axis=(0, 3))
    return dict(support=float(outside.mean()), null_test=float(np.mean(T_new > T_cal.max(axis=1, keepdims=True))))
    # === STUB
    #| raise NotImplementedError("TODO")      # dict(support, null_test)
    # <<< END


results["alarms"]["same season"] = alarms(x_n, y_n)
for i, (world, kw) in enumerate(WORLDS.items()):
    x, y = SHIFTED[world] = flights(ERR, N_NEW, M_PATCH, 10 + i, "field", **kw)
    print(world)
    results["shift"][world] = compare(x, y)
    show(results["shift"][world])
    results["shift"][world]["verdict"] = verdict(results["shift"][world]["hybrid, calibrated"], results["shift"][world]["FLD, budget"])
    print("   worth using:", results["shift"][world]["verdict"]["worth_using"])
    results["alarms"][world] = alarms(*flights(ERR, N_NEW, M_PATCH, 20 + i, "panel", **kw))
print("share of flights flagged:", {k: {a: round(c, 3) for a, c in v.items()} for k, v in results["alarms"].items()})

# defence 1: recalibration on the stratum t > 2 (patches 2, 5, 8, 11 of every calibration flight)
x, y = SHIFTED["late"]
late = np.arange(M_PATCH) % 3 == 2
assert (x_cal[:, :, late, T] >= 2).all() and (x_cal[:, :, ~late, T] <= 2).all()
# >>> SOLUTION
q_late = flight_quantile(SCORES["hybrid"][:, :, late])[:, None, None]
# === STUB
#| q_late = ...      # TODO: conformal quantile over flights from the late patches only, shape (C, 1, 1)
# <<< END
t_ = judge(*final("hybrid", x, q=q_late), y)
n_low = int(((x_cal[..., 0, TH] >= 55) & (x_cal[..., 0, TH] <= 65)).sum(axis=1).max())
results["recalibrated"] = dict(late=t_ | dict(q=float(np.median(q_late))), low_sun_calibration_flights=n_low, low_sun_q="infinite" if n_low < 9 else "finite")
F_, vis_, _ = estimate("hybrid", flights(ERR, N_NEW, M_PATCH, 20, "panel", minutes=(2.0, 3.0))[0])
y_ = flights(ERR, N_NEW, M_PATCH, 20, "panel", minutes=(2.0, 3.0))[1]
results["recalibrated"]["late_panels"] = {k: float(np.mean(np.abs(F_ - y_) <= q * np.sqrt(vis_))) for k, q in (("before", QHAT["hybrid"]), ("after", q_late))}
print(f"late, recalibrated on t > 2: factor {np.median(q_late):.2f}, coverage {t_['coverage']:.3f}, score {t_['score']:.3f}; injected panels, visible part: {results['recalibrated']['late_panels']}")
print(f"calibration flights with a sun angle of 55 to 65 degrees: {n_low}; factor {results['recalibrated']['low_sun_q']}")

# abstention
(xa, ya), (xb, yb) = (x_f, y_f), SHIFTED["low sun"]
oa, ob = predict(hybrid, NETS["hybrid"], xa), predict(hybrid, NETS["hybrid"], xb)
e2 = np.concatenate([((o["F"] - y) ** 2).ravel() for o, y in ((oa, ya), (ob, yb))])
is_low = np.repeat([False, True], oa["F"].size)
RANKS = {"learned noise": [o["noise"] for o in (oa, ob)], "spread": [o["spread"] for o in (oa, ob)], "calibrated total": [final("hybrid", x)[1] for x in (xa, xb)],
         "distance from the training range": [np.clip(x[..., TH] - TRAIN_SZA[1], 0, None) + 1e-6 * o["noise"] for x, o in ((xa, oa), (xb, ob))]}
results["abstention"] = dict(all=float(np.sqrt(e2.mean())))
for k, v in RANKS.items():
    v = np.concatenate([a.ravel() for a in v])
    keep = v <= np.median(v)
    results["abstention"][k] = dict(rmse_kept=float(np.sqrt(e2[keep].mean())), low_sun_kept=float(is_low[keep].mean()))
print("keep the half with the smallest score; rms error of all", round(results["abstention"]["all"], 4), {k: {a: round(c, 4) for a, c in v.items()} for k, v in results["abstention"].items() if k != "all"})

# %% [markdown]
# **Checkpoint.** (i) Which of the three shifts can be repaired by calibration, which can only be refused, and which is not noticed without labels in the flight? (ii) At low sun the learned noise and the propagated budget both fall. Why, and why is that fatal for abstention? (iii) In which worlds may the learned retrieval be used under the rule of M4?

# %% [markdown] solution
# **Answer.** (i) `late` is a covariate shift inside the training range. The calibrated interval already covers 90 %; with the stratum $t > 2$ the factor becomes 2.96 and the coverage 93 %, and on injected panels the visible part alone goes from 92 % to 95 %. `low sun` lies outside the range: no calibration flight is there, the factor is infinite, and the support check flags every flight. The right action is to refuse, or to fall back on a method whose error there is known. `haze` changes no input. The support check flags nothing, coverage falls to 61 %, and only the panels in the flight notice: the null test flags 47 % of the flights, against a false-alarm rate of 5 % (1/21 in theory).
#
# (ii) With the sun low the scene is darker, and both follow the gain $G$ or the signal. The error rises, because the correction at 60° is $-0.19\,\%$ where $-0.44\,\%$ is needed. Kept by the smallest learned noise, the accepted half consists of low-sun patches for 87 %, and its rms error (0.101) is larger than that of all patches (0.097). The members' spread ranks better (26 % low sun, 0.083), and the distance from the training range removes them altogether (0.084). A score for abstention has to rank the conditional risk (Week 3.7, Result 3), and here neither the learned noise nor the total does.
#
# (iii) In the same season and in `late`: better than the FLD with its budget and covering at least 85 %. At low sun it is still better than the FLD in score ($-0.221$), and it covers 65 %: condition (b) fails. The FLD covers 52 % there, since its drift row was sized for the season; that the baseline is worse does not make an interval usable. Under haze both conditions fail. The repair keeps the smallest error at low sun (0.067) and covers 77 %, which is not enough either.

# %% [markdown]
# ## M6. What no injected label can reveal
#
# `brief.md`, section 5E, proves it: if two worlds give the calibrated signals of the panel the same distribution, then training, calibration and every coverage estimated from injected labels have the same distribution in both. The worlds below differ in the vegetation or in the units. For each, compare
# - the **apparent** coverage: final interval on injected panels of new flights, which a user can compute;
# - the **true** coverage: the same interval on the field, which only the simulation knows.
#
# | World | Change |
# |---|---|
# | `path x10` | height errors of 50 m instead of 5 m |
# | `slope` | the vegetation's reflectance rises by 0.0002 per nm, the panel's does not (Week 2.4, assumed) |
# | `scale x3` | the true scale error is three times the stated one; here the networks are trained and calibrated again, because the whole campaign has it |
#
# The same random numbers are used in every world, so that an unchanged distribution shows up as unchanged numbers.

# %%
ERR3 = campaign_errors(N_CAMP, 315, scale=3.0)
HIDDEN_WORLDS = {"as stated": {}, "path x10": dict(height=10.0), "slope": dict(slope=2e-4), "scale x3": {}, "haze x4": dict(haze=4.0)}
results["blind"] = {}
pool3, y_pool3 = flights(ERR3, 48, 2 * M_PATCH, 2, "panel")
nets3 = {"hybrid": train(hybrid, pool3[:, :K_TRAIN, :M_PATCH], y_pool3[:, :K_TRAIN, :M_PATCH], seed=1, decay=DECAY)}
xc3, yc3 = flights(ERR3, K_CAL, M_PATCH, 4, "panel")
Fc, vc, _ = estimate("hybrid", xc3, nets=nets3)
q3 = flight_quantile(np.abs(Fc - yc3) / np.sqrt(vc))[:, None, None]
print(f"{'world':10s} {'factor':>7s} {'apparent':>9s} {'true':>7s} {'mean error':>11s} {'FLD true':>9s}")
for world, kw in HIDDEN_WORLDS.items():
    err, sel = (ERR3, dict(nets=nets3, q=q3)) if world == "scale x3" else (ERR, {})
    (xp_, yp_), (xv_, yv_) = (flights(err, N_NEW, M_PATCH, seed, kind, **kw) for seed, kind in ((3, "panel"), (1, "field")))
    a, t_ = judge(*final("hybrid", xp_, **sel), yp_), judge(*final("hybrid", xv_, **sel), yv_)
    F, vis, hid = estimate("FLD", xv_)
    results["blind"][world] = r = dict(q=float(np.median(sel.get("q", QHAT["hybrid"]))), apparent=a["coverage"], true=t_["coverage"], true_score=t_["score"], mean_error=float((final("hybrid", xv_, **sel)[0] - yv_).mean()),
                                       fld_true=judge(F, np.sqrt(vis + hid), yv_)["coverage"])
    print(f"{world:10s} {r['q']:7.2f} {r['apparent']:9.3f} {r['true']:7.3f} {r['mean_error']:+11.3f} {r['fld_true']:9.3f}")

# the response to real and to injected light: dF/d(iota) for a common increment of both radiances
for k in MODELS:
    o = predict(MODELS[k], NETS[k], x_n)
    g_ = o["J"][..., IN] + o["J"][..., OUT]
    results["blind"].setdefault("increment_response", {})[k] = dict(mean=float(g_.mean()), sd=float(g_.std()))
print("response to a unit increment in both bands:", {k: {a: round(c, 4) for a, c in v.items()} for k, v in results["blind"]["increment_response"].items()})

# %% [markdown]
# **The two tables of the report.** One sentence per cell, no cell empty. In `BLIND`, the second entry says what measurement *would* reveal the row.

# %%
COLUMNS = ("measures", "missing_from_it", "needs", "demonstrated")
# >>> SOLUTION
ab_w, ab_n = results["ablation"]["within"], results["ablation"]["new flights, field"]
COMPONENTS = {
    "network spread": dict(measures="how much the prediction depends on the initialisation, given these training flights",
                           missing_from_it="everything the members share: the flights they were trained on, the noise, every row of the budget",
                           needs="several trainings; no labels beyond those of training",
                           demonstrated=f"alone it covers {ab_n['spread']['coverage']:.2f} in new flights"),
    "learned noise": dict(measures="the scatter of the labels around the network in the training flights",
                          missing_from_it="what differs between flights and was fitted as signal, which part is shared by the patches of a flight, every effect absent from the labels",
                          needs="training flights that resemble the flights of use",
                          demonstrated=f"alone it covers {ab_w['learned noise']['coverage']:.2f} within the training flights and {ab_n['learned noise']['coverage']:.2f} in new ones"),
    "propagated budget": dict(measures="the effect of the stated input errors on the output, by row, through the Jacobian",
                              missing_from_it="errors of the network itself, and every row that is missing or understated",
                              needs="an effects table; no labels",
                              demonstrated=f"haze four times the stated size: coverage of the calibrated interval {results['shift']['haze']['hybrid, calibrated']['coverage']:.2f}"),
    "conformal factor": dict(measures="by how much the visible part must be stretched to cover the injected labels of a new flight",
                             missing_from_it="rows that injected labels do not contain, and flights unlike the calibration flights",
                             needs="at least 9 labelled flights that were not used for training",
                             demonstrated=f"low sun: coverage {results['shift']['low sun']['hybrid, calibrated']['coverage']:.2f} after calibration at 20 to 45 degrees"),
}
BLIND = {"scale": ("no: the label is made in the units of the calibration", "a source of known radiance seen through the optics, with its own uncertainty"),
         "session": ("no: same reason", "a second calibration session"),
         "path height": ("no: the panel emits nothing that the path could absorb", "a fluorescent or active source on the ground, seen from flight height"),
         "reflectance slope of vegetation": ("no: the panel is grey", "a retrieval over vegetation from a spectrometer that resolves the band"),
         "haze drift": ("yes, in the flights that are labelled", "panels in the flight itself"),
         "frame noise": ("yes", "the same frames")}
# === STUB
#| COMPONENTS = {c: {k: "" for k in COLUMNS} for c in ("network spread", "learned noise", "propagated budget", "conformal factor")}      # TODO
#| BLIND = {}      # TODO: {effect: ("yes/no: why", "measurement that would reveal it")} for at least the three hidden rows, the slope, and two visible effects
# <<< END
results["components"], results["blind_table"] = COMPONENTS, {k: list(v) for k, v in BLIND.items()}
for c, row in COMPONENTS.items():
    print(f"\n{c}")
    for k in COLUMNS:
        print(f"  {k:16s} {row[k]}")
print("\ncontained in an injected label?")
for k, v in BLIND.items():
    print(f"  {k:32s} {v[0]}. Revealed by: {v[1]}.")

# %% [markdown]
# **Checkpoint.** (i) Two of the worlds leave the apparent coverage unchanged to the last digit and one changes it slightly. Why? (ii) The apparent coverage is above 0.9. Does that leave a margin for the hidden rows? (iii) Is the direct network blind to the same errors?

# %% [markdown] solution
# **Answer.** (i) Path height and the slope of the vegetation do not enter the signals of the panel. With the same random numbers the training data, the networks, the factor and the apparent coverage (0.959) are identical, while the true coverage falls from 0.927 to 0.862 and 0.452. The scale error multiplies the panel's radiance as well, by a few per cent. The networks see slightly brighter or darker panels and are trained to slightly different weights, hence a factor of 2.74 instead of 2.62. The error that matters, proportional to $F$, is absent from the label, and the true coverage is 0.720.
#
# (ii) No. It is above 0.9 because the final interval contains a variance for the hidden rows that the panels do not exercise. That variance is their stated size. It protects against the rows that are in the budget at the right size: 0.927 on the field. It does not protect against a row that is understated or missing, and the apparent coverage is the same whether that is so or not.
#
# (iii) To path and slope, yes, by the same proof: it was trained on the same labels. It also has a fault of its own that injection does show: its response to a unit of light in both bands is $0.97 \pm 0.05$ (standard deviation over patches) instead of 1. For the hybrid and the FLD the response is 1 by construction, so the injected amount tests nothing in them, and a zero target would serve as well.

# %% [markdown]
# ## M7. On frames: one labelled flight
#
# The stand-in has one flight with a reference, and there the band depth differs across the field because the filters shift with angle. The network gets the position in the frame instead of sun angle and time, and the same `Hybrid` learns the depth map from injected panels:
# - **training:** patches of $4 \times 4$ pixels of the first half of the reference frames, two thirds of the positions, with injected $\iota$;
# - **within the flight:** the other third of the positions, in the second half of the reference frames;
# - **field of the same flight:** against the truth map, where there is one;
# - **across flights:** every other flight that has a reference (leave one flight out), and a flight without reference if it has a measured irradiance and a truth map.
#
# Baselines: the FLD with one depth for the frame, and the FLD with a polynomial map of the reference's signal ratio (Project 1), fitted to the same training patches.
#
# The cell runs on any manifest. Without a reference there is no label, and it says so.

# %%
PATCH_OWN, MAX_WINDOW, DEGREE = 4, (96, 128), 6
manifest = data.load_manifest()
FL = {f["name"]: f for f in manifest.get("flights", [])}
REFS = [n for n, f in FL.items() if f.get("reference")]
levels = data.load_calibration(manifest)


def own_calibration():
    """Per camera: dark level, DN per radiance unit, DN per electron, read variance; the scale uncertainty; the exposure of the calibration."""
    cal = {}
    for c in ("in", "out"):
        lv = [v for v in levels if v.camera == c]
        dark = float(np.mean([v.dark_level() for v in lv]))
        S, L = np.array([v.roi_means().mean() - dark for v in lv]), np.array([v.radiance_ref for v in lv])
        var = np.array([v.frames.astype(float).var(axis=0, ddof=1).mean() if len(v.frames) > 1 else np.nan for v in lv])
        read = [v.dark.astype(float).var(axis=0, ddof=1).mean() for v in lv if v.dark is not None and len(v.dark) > 1]
        read, ok = float(np.mean(read)) if read else READ**2, np.isfinite(var)
        cal[c] = dict(dark=dark, gain=float(S @ L / (L @ L)), K=float(S[ok] @ (var[ok] - read) / (S[ok] @ S[ok])) if ok.any() else GAIN_E, read=read)
    u = [v.u_rel_radiance_ref for v in levels if np.isfinite(v.u_rel_radiance_ref)]
    return cal, float(np.median(u)) if u else U_SCALE, next((v.exposure_s for v in levels if v.exposure_s), None)


CAL, U_SCALE_OWN, T_CAL = own_calibration()


def patch_means(frames, name, roi=(slice(None), slice(None))):
    """Radiances of patches inside the central window of `roi`: dict(L_in, L_out, v_in, v_out, y, x), each of length n, and the index array of the window."""
    ny, nx = frames["in"].shape[-2:]
    win = []
    for n, sl, big in zip((ny, nx), roi, MAX_WINDOW):
        lo, hi, _ = sl.indices(n)
        size = min(hi - lo, big) // PATCH_OWN * PATCH_OWN
        win.append(slice(lo + (hi - lo - size) // 2, lo + (hi - lo - size) // 2 + size))
    block = lambda a: a[win[0], win[1]].reshape((win[0].stop - win[0].start) // PATCH_OWN, PATCH_OWN, -1, PATCH_OWN).mean(axis=(1, 3)).ravel()
    t, out = FL[name].get("exposure_s"), {}
    for c in ("in", "out"):
        g = CAL[c]["gain"] * (t / T_CAL if t and T_CAL else 1.0)
        S = block(frames[c].astype(float).mean(axis=0)) - CAL[c]["dark"]
        out[f"L_{c}"], out[f"v_{c}"] = S / g, (CAL[c]["K"] * np.clip(S, 0, None) + CAL[c]["read"]) / g**2 / (len(frames[c]) * PATCH_OWN**2)
    yy, xx = np.mgrid[0:ny, 0:nx]
    out["y"], out["x"] = block(2 * yy / (ny - 1) - 1), block(2 * xx / (nx - 1) - 1)
    out["block"] = block
    return out


def as_x(p, d, iota=0.0, idx=slice(None)):
    """Patches as the (1, 1, n, 6) array that Hybrid reads: position in the frame in place of sun angle and rate."""
    inj = np.broadcast_to(iota, p["L_in"].shape)
    return np.stack([p["L_in"] + inj, p["L_out"] + inj, np.broadcast_to(d, inj.shape), p["y"], p["x"], np.zeros(inj.shape)], axis=-1)[idx][None, None]


def surface(p):
    return np.stack([p["x"] ** i * p["y"] ** j for i in range(DEGREE + 1) for j in range(DEGREE + 1 - i)], axis=1)


def own_interval(F, v, d, y):
    """Coverage and rms error with the variance v plus the hidden rows at F."""
    hid = (F * U_SCALE_OWN) ** 2 + (F * U_SESSION * (1 + d) / (2 * (1 - d))) ** 2 + (F * KAPPA_F * U_HEIGHT / (1 - d)) ** 2
    u = np.sqrt(v + hid)
    return dict(rmse=float(np.sqrt(np.mean((F - y) ** 2))), coverage=float(np.mean(np.abs(F - y) <= KP * u)), u_median=float(np.median(u)), n=int(np.size(F)))


def own_fld(p, d, y, iota=0.0, u_d=0.0):
    """FLD with depth d (a number or one per patch) of relative uncertainty u_d."""
    F = (p["L_in"] - d * p["L_out"]) / (1 - d) + iota
    return own_interval(F, (p["v_in"] + d**2 * p["v_out"] + (d * u_d * (p["L_out"] - F + iota)) ** 2) / (1 - d) ** 2, d, y)


def truth_patches(name, p):
    path = data.data_root() / name / "truth_fluorescence.npy"
    return p["block"](np.load(path)) if path.exists() else None


OWN_MODEL = Hybrid(centre=(0.0, 0.0, 0.0), width=(0.58, 0.58, 1.0), gain=2e-2, bright=(0.0, 1e9))        # one panel, one brightness: the sd net must not see L_out
results["standin"] = STANDIN
own = results["own"] = dict(n_flights=len(FL), n_reference_flights=len(REFS), flights_needed=int(np.ceil(1 / ALPHA)) - 1, largest_level=len(REFS) / (len(REFS) + 1),
                            calibration={c: {k: v for k, v in q.items()} for c, q in CAL.items()}, u_scale=U_SCALE_OWN)
rng = np.random.default_rng(7)
PANELS = {}
for name in REFS:
    ref = data.load_reference_frames(name, manifest)
    n = len(ref["frames"]["in"])
    if n < 4:
        print(f"{name}: fewer than four reference frames, skipped")
        continue
    first, second = ({c: ref["frames"][c][sl] for c in ("in", "out")} for sl in (slice(0, n // 2), slice(n // 2, None)))
    a, b_ = patch_means(first, name, ref["roi"]), patch_means(second, name, ref["roi"])
    PANELS[name] = dict(first=a, second=b_, d=float(np.median(a["L_in"] / a["L_out"])), roi=ref["roi"], train=rng.permutation(len(a["L_in"])) < 2 * len(a["L_in"]) // 3,
                        iota=rng.uniform(0, 3, len(a["L_in"])), iota2=rng.uniform(0, 3, len(a["L_in"])))


def fit_own(names, seed):
    """Ensemble trained on the first-half patches of the named flights."""
    xs = [as_x(PANELS[n]["first"], PANELS[n]["d"], PANELS[n]["iota"], PANELS[n]["train"]) for n in names]
    ys = [PANELS[n]["iota"][PANELS[n]["train"]][None, None] for n in names]
    return train(OWN_MODEL, np.concatenate(xs, axis=2), np.concatenate(ys, axis=2), seed=seed, decay=1e-4, steps=3000)


def apply_own(nets, x, y, d):
    o = predict(OWN_MODEL, nets, x)
    F, v = o["F"].ravel(), (o["noise"] + o["spread"]).ravel()
    return own_interval(F, v, d, y) | dict(u_visible=float(np.sqrt(np.median(v)))), F, v


if not PANELS:
    print("no flight with a usable reference: there is no label, so nothing can be trained, calibrated or tested. See brief.md, section 6.")
else:
    home = next(iter(PANELS))
    P, nets_own = PANELS[home], fit_own([home], 70)
    test = ~P["train"]
    own["home"] = home
    own["within"] = {"hybrid": apply_own(nets_own, as_x(P["second"], P["d"], P["iota2"], test), P["iota2"][test], P["d"])[0]}
    pt = {k: (v[test] if isinstance(v, np.ndarray) else v) for k, v in P["second"].items()}
    own["within"]["one depth"] = own_fld(pt, P["d"], P["iota2"][test], P["iota2"][test])
    A_, rho_ = surface(P["first"])[P["train"]], (P["first"]["L_in"] / P["first"]["L_out"])[P["train"]]
    coef = np.linalg.lstsq(A_, rho_, rcond=None)[0]
    C_ = np.linalg.pinv(A_.T @ A_) * np.sum((rho_ - A_ @ coef) ** 2) / (len(rho_) - A_.shape[1])
    ratio_map = lambda p: (surface(p) @ coef, np.sqrt(np.einsum("ni,ij,nj->n", surface(p), C_, surface(p))) / (surface(p) @ coef))        # depth and its relative uncertainty
    own["within"]["ratio map"] = own_fld(pt, ratio_map(pt)[0], P["iota2"][test], P["iota2"][test], ratio_map(pt)[1])
    field = patch_means(data.load_flight_frames(home, manifest), home, P["roi"])
    truth = truth_patches(home, field)
    if truth is not None:
        own["field"] = {"hybrid": apply_own(nets_own, as_x(field, P["d"]), truth, P["d"])[0], "one depth": own_fld(field, P["d"], truth), "ratio map": own_fld(field, ratio_map(field)[0], truth, u_d=ratio_map(field)[1])}
    other = next((n for n, f in FL.items() if f.get("irradiance") and n not in PANELS), None)
    if other:
        d_o = FL[other]["irradiance"]["E_in"] / FL[other]["irradiance"]["E_out"]
        fo = patch_means(data.load_flight_frames(other, manifest), other)
        t_o = truth_patches(other, fo)
        if t_o is not None:
            own["other flight"] = {"name": other, "hybrid": apply_own(nets_own, as_x(fo, d_o), t_o, d_o)[0], "one depth": own_fld(fo, d_o, t_o)}
    if len(PANELS) > 1:
        lofo, out = [], []
        for i, name in enumerate(PANELS):
            A = PANELS[name]
            r, F, v = apply_own(fit_own([n for n in PANELS if n != name], 80 + i), as_x(A["second"], A["d"], A["iota2"]), A["iota2"], A["d"])
            lofo.append(np.abs(F - A["iota2"]) / np.sqrt(v))
            out.append(r)
        m_ = min(map(len, lofo))
        q = float(flight_quantile(np.array([s[:m_] for s in lofo])))
        own["leave one flight out"] = dict(rmse=[r["rmse"] for r in out], coverage=[r["coverage"] for r in out], q=q if np.isfinite(q) else "infinite")
    for key in ("within", "field", "other flight", "leave one flight out"):
        if key in own:
            print(f"{key}:")
            for k, r in own[key].items():
                print(f"   {k:10s} " + (", ".join(f"{a} {c:.3f}" if isinstance(c, float) else f"{a} {c}" for a, c in r.items()) if isinstance(r, dict) else str(r)))
print(f"flights with labels: {len(PANELS)}; a 90 % statement about the next flight needs {own['flights_needed']} besides those used for training; largest level available from {len(REFS)}: {own['largest_level']:.2f}")

# %% [markdown]
# **Checkpoint.** (i) Within its flight the network is as good as the ratio map. What is the coverage in the other flight, and what did the network carry over? (ii) With one labelled flight, which of the results of M1 to M6 can be repeated on your data, and which cannot?

# %% [markdown] solution
# **Answer.** (i) On the stand-in, 2.5 % of the patches at a stated uncertainty of 0.08 and an rms error of 2.1. The network has learned the depth map of a wide field from the panel, and applies it to a flight whose depth is uniform (the stand-in generates it so). There the FLD with the measured depth has an error of 0.067 and covers 92 %. Within its flight the network replaces the one-depth FLD (2.4) by an error of 0.076. The polynomial ratio map, 28 coefficients fitted to the same patches, reaches 0.065; on the field the two have 0.076 and 0.070, and cover 85 % and 90 %. The network did not earn its place here.
#
# (ii) The training, the test within the flight, and the propagation of the budget can be repeated. Nothing about the next flight can: no leave-one-flight-out error, no conformal factor (infinite below nine calibration flights), no choice of the weight decay by flights. The result within the flight may not be reported without that sentence.

# %% [markdown]
# **For your notes on your own instrument** (they become the discussion of the report).
# - How many flights with a reference do you have, and how many of them contain panels at several times after the reference?
# - Which known quantities (sun angle, time, position, temperature) could explain a row of your budget that you now treat as random? Would one or two coefficients do?
# - Which inputs are constant within a flight? With how many flights could a network recognise a flight by them?
# - What would your program do with a flight outside the training range?

# %% [markdown] solution
# **Pointers.**
# - Count flights, not patches. Training, calibration and test each need their own; with fewer than about ten in total, fit coefficients with a physical form, keep the budget, and plan flights.
# - Start with the row that leads the budget. If its cause is known and measured, model it; a regression on the cause is the baseline of any network.
# - Sun angle, date, exposure time, temperature and camera settings are constant or nearly so. A network with two such inputs can tell 24 flights apart. Hold out flights when choosing anything.
# - Refuse, or fall back to the FLD with a widened budget, and say so in the product. The FLD's budget may itself be wrong there, as at low sun in M5.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
