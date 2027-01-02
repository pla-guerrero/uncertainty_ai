# %% [markdown]
# # Lab 3.1 — A mean–variance network on the case study
#
# **Practice, 6.5 h.** Part A (from scratch, numpy): superpixels of the Week 1.5 camera along a transect, with the noise of the retrieved fluorescence known from the photon-transfer relation; the gradients of the Gaussian NLL and of β-NLL by hand; what the $1/\sigma^2$ weight does when the variance is right and when it has absorbed a misfit. Part B (torch): a mean–variance network trained with the NLL fails on the canopy rows and reports the failure as noise; β-NLL repairs it; the decomposition of Kendall & Gal on an ensemble; a classifier whose softmax output is not a probability of being right. Part C (own data): labelled tests made by injecting a known fluorescence into real frames.
#
# The transect, the crop rows and the two classes of Part B are **teaching scenes**: plausible round numbers, not a field. The camera is the linear Poisson–Gaussian model of Week 1.5 (gain 0.5 DN per electron, read noise 4 DN), so the true noise of every label is known, which is the point of using it.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.1` marks it.
#
# All networks are small and run on one CPU thread. The solved notebook takes one to two minutes.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import integrate, optimize, stats

from uqcourse import data, metrics
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

torch.set_num_threads(1)
rng = np.random.default_rng(31)
np.set_printoptions(precision=4, suppress=True)
results = {}

scene, cam = Scene(), Camera()
D0 = scene.depth
T_EXP = 0.002                                  # exposure, s
N_PIX = 64                                     # pixels averaged into one superpixel (8 x 8)
C_RAD = 1.0 / (cam.response * T_EXP)           # radiance per DN above dark, the same for both bands here

# %% [markdown]
# ## A1. The data, and the noise that is known
#
# A transect of unit length runs from a dark, shaded strip with little vegetation ($r = 0.08$) into a bright canopy ($r = 0.50$). In the canopy the fluorescence carries a row structure: eight rows per unit length with an amplitude of 0.6. One **superpixel** is the mean of 64 pixels of one frame; its fluorescence is retrieved with the FLD from the two band means.
#
# The label of the regression problem is the retrieved $\hat F$ of a superpixel; the input is its position $x$. The label noise comes from the camera alone, so its variance follows from Week 1.5: a pixel with mean signal $S$ above dark has variance $KS + \sigma_r^2$ in DN².
#
# Write `sigma_F`, the standard deviation of the retrieved fluorescence of a superpixel at position $x$: photon-transfer variance per pixel, divided by the number of pixels, converted to radiance, and propagated through $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with independent bands.

# %%
ROWS = 8.0

def canopy(x):
    return 1.0 / (1.0 + np.exp(-(x - 0.35) / 0.06))

def r_true(x):
    return 0.08 + 0.42 * canopy(x)

def F_true(x):
    return 0.2 + canopy(x) * (1.3 + 0.6 * np.sin(2 * np.pi * ROWS * x))

def band_radiances(r, F):
    return r * scene.E_in / np.pi + F, r * scene.E_out / np.pi + F

def superpixel_dn(L, rng):
    """Mean DN of N_PIX pixels of the Week 1.5 camera looking at radiance L (array).

    The sum of N_PIX independent Poisson counts is one Poisson count, so one draw per superpixel is exact.
    """
    S = cam.response * np.asarray(L, float) * T_EXP
    electrons = rng.poisson(N_PIX * S / cam.gain)
    return cam.dark + cam.gain * electrons / N_PIX + rng.normal(0.0, cam.read_noise / np.sqrt(N_PIX), np.shape(S))

def observe(r, F, rng):
    """Retrieved fluorescence of superpixels with reflectance r and fluorescence F (arrays)."""
    L_in, L_out = band_radiances(r, F)
    return fld(C_RAD * (superpixel_dn(L_in, rng) - cam.dark), C_RAD * (superpixel_dn(L_out, rng) - cam.dark), scene.E_in, scene.E_out)

def sigma_F_of(r, F):
    """Standard deviation of the retrieved F of one superpixel, from the photon-transfer relation."""
    # >>> SOLUTION
    L_in, L_out = band_radiances(r, F)
    v_in = C_RAD**2 * (cam.gain * cam.response * L_in * T_EXP + cam.read_noise**2) / N_PIX
    v_out = C_RAD**2 * (cam.gain * cam.response * L_out * T_EXP + cam.read_noise**2) / N_PIX
    return np.sqrt(v_in + D0**2 * v_out) / (1 - D0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def sigma_F(x):
    return sigma_F_of(r_true(x), F_true(x))

N_TRAIN, N_TEST = 1000, 4000
x_train = rng.uniform(0, 1, N_TRAIN); y_train = observe(r_true(x_train), F_true(x_train), rng)
x_test = rng.uniform(0, 1, N_TEST);   y_test = observe(r_true(x_test), F_true(x_test), rng)
DARK, CANOPY = x_test < 0.2, x_test > 0.5

z = (y_test - F_true(x_test)) / sigma_F(x_test)
# the one-draw superpixel against 64 separate pixels of the simulator's camera
pix = cam.expose(np.full((2000, N_PIX), 100.0), T_EXP, rng).mean(axis=1)
one = superpixel_dn(np.full(2000, 100.0), rng)
results["a1"] = dict(sigma_dark=float(sigma_F(np.array(0.05))), sigma_canopy=float(sigma_F(x_test[CANOPY]).mean()),
                     sigma_min=float(sigma_F(np.linspace(0, 1, 1001)).min()), sigma_max=float(sigma_F(np.linspace(0, 1, 1001)).max()),
                     z_sd=float(z.std()), z_mean=float(z.mean()), sd_pixels=float(pix.std()), sd_one_draw=float(one.std()))
a = results["a1"]
print(f"sigma_F of a superpixel: {a['sigma_dark']:.4f} in the dark strip (x = 0.05), {a['sigma_canopy']:.4f} on average in the canopy;"
      f" range {a['sigma_min']:.4f} to {a['sigma_max']:.4f}")
print(f"standardised errors of {N_TEST} test labels: mean {a['z_mean']:+.3f}, sd {a['z_sd']:.3f}")
print(f"superpixel at L = 100: sd of the mean of 64 simulated pixels {a['sd_pixels']:.2f} DN, of the one-draw form {a['sd_one_draw']:.2f} DN")

xg = np.linspace(0, 1, 501)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(x_train, y_train, ".", ms=2, color="0.6"); ax[0].plot(xg, F_true(xg), "k", lw=1); ax[0].set_xlabel("position x"); ax[0].set_ylabel("retrieved F")
ax[1].plot(xg, sigma_F(xg)); ax[1].set_xlabel("position x"); ax[1].set_ylabel("true sd of the label"); ax[1].set_ylim(0)
plt.tight_layout(); plt.show()

# %% [markdown]
# **First checkpoint.** The standardised errors must have standard deviation 1 within 3 %. If they do not, `sigma_F` is wrong, and everything after this compares a network with a wrong reference.

# %% [markdown]
# ## A2. The gradients by hand
#
# The network of Part B has two outputs per input: a mean $\mu$ and $s = \log\sigma^2$. Per observation, without the constant,
#
# $$\ell = \tfrac12 s + \tfrac12 (y - \mu)^2 e^{-s}, \qquad \ell_\beta = \lfloor \sigma^{2\beta} \rfloor\,\ell ,$$
#
# where $\lfloor\cdot\rfloor$ means "treated as a constant when differentiating" (a stop-gradient).
#
# 1. Write the loss and the two gradients, $\partial/\partial\mu$ and $\partial/\partial s$, for the NLL and for β-NLL. Check them against finite differences.
# 2. Write `profile_gradient`: the expected gradient with respect to $\mu$ for a point whose mean is off by $b$ and whose variance output has settled at the value that minimises the expected loss for that $b$ (the notes call this assumption E). Check it by Monte Carlo.
# 3. Write `time_to_fit`: under assumption E, with time counted in units of the time constant of a point that is already fitted, the time for a misfit to shrink from $u_0 = b_0/\sigma_t$ to $u = 1$ is $\int_1^{u_0} (1 + u^2)^{1 - \beta}\,u^{-1}\,du$.

# %%
def nll(mu, s, y):
    """Gaussian negative log-likelihood per point without the constant; s = log sigma^2."""
    # >>> SOLUTION
    return 0.5 * (s + (y - mu) ** 2 * np.exp(-s))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def grad_nll(mu, s, y):
    """(d nll / d mu, d nll / d s)."""
    # >>> SOLUTION
    return (mu - y) * np.exp(-s), 0.5 * (1 - (y - mu) ** 2 * np.exp(-s))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def grad_beta_nll(mu, s, y, beta):
    """Gradients of the beta-NLL pseudo-loss: the weight sigma^(2 beta) is not differentiated."""
    # >>> SOLUTION
    g_mu, g_s = grad_nll(mu, s, y)
    w = np.exp(beta * s)
    return w * g_mu, w * g_s
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def profile_gradient(b, sigma_t, beta):
    """Expected d/d mu when the mean is off by b and the variance output equals sigma_t^2 + b^2."""
    # >>> SOLUTION
    return b * (sigma_t**2 + b**2) ** (beta - 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def time_to_fit(u0, beta):
    """Time, in units of the time constant of a fitted point, for the misfit to fall from u0 to 1 noise sd."""
    # >>> SOLUTION
    return integrate.quad(lambda u: (1 + u**2) ** (1 - beta) / u, 1.0, u0)[0]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# 1. finite differences at random points
mu0, s0, y0 = rng.normal(1.0, 0.5, 50), rng.normal(-3.0, 1.0, 50), rng.normal(1.0, 0.5, 50)
h = 1e-6
fd_mu = (nll(mu0 + h, s0, y0) - nll(mu0 - h, s0, y0)) / (2 * h)
fd_s = (nll(mu0, s0 + h, y0) - nll(mu0, s0 - h, y0)) / (2 * h)
g_mu, g_s = grad_nll(mu0, s0, y0)
gb_mu, gb_s = grad_beta_nll(mu0, s0, y0, 0.5)
results["a2"] = dict(fd_error=float(max(np.abs(fd_mu - g_mu).max(), np.abs(fd_s - g_s).max())),
                     beta_error=float(max(np.abs(gb_mu - np.exp(0.5 * s0) * fd_mu).max(), np.abs(gb_s - np.exp(0.5 * s0) * fd_s).max())))
print(f"largest difference from finite differences: NLL {results['a2']['fd_error']:.1e}, beta-NLL with the weight held fixed {results['a2']['beta_error']:.1e}")

# 2. Monte Carlo at the settled variance, for a canopy superpixel
SIG_T = float(sigma_F(np.array(0.9)))
results["a2"]["sigma_t"] = SIG_T
results["a2"]["profile"] = {}
print(f"\ncanopy superpixel, sigma_t = {SIG_T:.4f}. Expected gradient with respect to mu, times sigma_t:")
print(f"{'b/sigma_t':>10s} {'settled sd':>11s} {'NLL':>8s} {'formula':>8s} {'beta 0.5':>9s} {'formula':>8s} {'beta 1':>10s} {'formula':>9s}")
for u in (0.5, 1.0, 2.0, 5.0, 10.0):
    b = u * SIG_T
    y = 1.5 + SIG_T * rng.standard_normal(400_000)
    mu = 1.5 + b
    s_star = np.log(np.mean((y - mu) ** 2))                  # the variance output that makes the expected d/ds vanish
    row = dict(settled_sd=float(np.exp(0.5 * s_star) / SIG_T), grad_s=float(grad_nll(mu, s_star, y)[1].mean()))
    for beta in (0.0, 0.5, 1.0):
        scale = SIG_T ** (1 - 2 * beta)                       # makes the number dimensionless
        row[f"mc_{beta}"] = float(grad_beta_nll(mu, s_star, y, beta)[0].mean() * scale)
        row[f"formula_{beta}"] = float(profile_gradient(b, SIG_T, beta) * scale)
    results["a2"]["profile"][str(u)] = row
    print(f"{u:10.1f} {row['settled_sd']:11.3f} {row['mc_0.0']:8.4f} {row['formula_0.0']:8.4f} {row['mc_0.5']:9.4f} {row['formula_0.5']:8.4f}"
          f" {row['mc_1.0']:10.4f} {row['formula_1.0']:9.4f}")

# 3. time to remove a misfit of ten noise standard deviations
results["a2"]["time"] = {str(beta): float(time_to_fit(10.0, beta)) for beta in (0.0, 0.5, 1.0)}
print("\ntime for a misfit of 10 sigma_t to fall to 1 sigma_t, in time constants of a fitted point:",
      {k: round(v, 2) for k, v in results["a2"]["time"].items()})

# %% [markdown]
# **Stop and explain.** Under the NLL the pull on the mean of a point is largest when the point is off by exactly one noise standard deviation, and falls as $1/b$ beyond that. What kind of loss in $b$ has a gradient of that shape, and what does such a loss usually do in statistics? What do $\beta = \tfrac12$ and $\beta = 1$ turn it into?

# %% [markdown] solution
# **Answer.** With the variance output settled at $\sigma_t^2 + b^2$ the expected loss of the point is $\tfrac12\log(\sigma_t^2 + b^2) + \tfrac12$, whose derivative is $b/(\sigma_t^2 + b^2)$. That is the Cauchy (Lorentzian) loss of robust statistics: a *redescending* loss, designed so that observations far from the fit stop influencing it. Robust regression uses it to ignore outliers. Here nobody chose it: the variance head created it, and the "outliers" it discounts are the points the mean has not yet learned. The misfit is treated as noise, and the treatment sustains itself. With $\beta = 1$ the weight $\sigma^2$ cancels the factor $1/\sigma^2$ and the gradient is $b$, that of the squared error. With $\beta = \tfrac12$ it is $b/\sqrt{\sigma_t^2 + b^2}$, the gradient of the pseudo-Huber loss $\sqrt{\sigma_t^2 + b^2}$: quadratic for small misfits, linear for large ones, never redescending. The times follow: 52, 9.4 and 2.3 time constants for a misfit of ten noise standard deviations.

# %% [markdown]
# ## A3. What the weight is for when the variance is right
#
# The factor $1/\sigma^2$ is not a defect. With the true variances it is the inverse-variance weight of Week 1.1, the best linear weight there is. β-NLL gives some of that up.
#
# A uniform target ($F = 1.5$) is seen by 200 superpixels whose reflectance is spread evenly from 0.08 to 0.50, so their noise differs. Estimate $F$ by the weighted mean with weights $w_i \propto \sigma_i^{2\beta - 2}$: these are the weights with which β-NLL fits a constant mean when the variances are right. Compute the standard deviation of the estimate from the formula $\mathbb V = \sum w_i^2\sigma_i^2/(\sum w_i)^2$ and from 4000 simulated repetitions, and the efficiency relative to $\beta = 0$.

# %%
r_u = np.linspace(0.08, 0.50, 200)
sig_u = sigma_F_of(r_u, 1.5)
y_u = observe(np.broadcast_to(r_u, (4000, 200)), np.full((4000, 200), 1.5), rng)

def weighted_mean_sd(sig, beta):
    """Standard deviation of the weighted mean with weights sigma^(2 beta - 2)."""
    # >>> SOLUTION
    w = sig ** (2 * beta - 2)
    return float(np.sqrt(np.sum(w**2 * sig**2)) / np.sum(w))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a3"] = dict(sigma_ratio=float(sig_u.max() / sig_u.min()))
print(f"noise of the superpixels: {sig_u.min():.4f} to {sig_u.max():.4f} (ratio {sig_u.max() / sig_u.min():.2f})")
print(f"{'beta':>5s} {'sd, formula':>12s} {'sd, simulated':>14s} {'efficiency':>11s}")
for beta in (0.0, 0.5, 1.0):
    w = sig_u ** (2 * beta - 2)
    est = y_u @ w / w.sum()
    sd_formula = weighted_mean_sd(sig_u, beta)
    eff = (weighted_mean_sd(sig_u, 0.0) / sd_formula) ** 2
    results["a3"][str(beta)] = dict(sd_formula=sd_formula, sd_sim=float(est.std()), efficiency=float(eff), mean=float(est.mean()))
    print(f"{beta:5.1f} {sd_formula:12.5f} {est.std():14.5f} {eff:11.3f}")

# %% [markdown]
# **Stop and explain.** If $\beta = 1$ costs a fifth of the data here, why would anyone use it? State the condition under which the NLL's weights are the right ones, and why a network in the middle of training does not meet it.

# %% [markdown] solution
# **Answer.** The inverse-variance weight is optimal when the variances are the true noise variances: then it is generalised least squares, and the Gauss–Markov theorem says no linear unbiased estimate does better. A network in training does not know the noise. Its variance output is fitted to the current squared residuals, which contain the noise **and the current misfit of the mean**. Where the mean is still wrong the variance output is too large, the weight too small, and the weighting that was optimal with the truth becomes a mechanism that withholds gradient from exactly the points that need it. β-NLL trades efficiency at the end of training (6 % at $\beta = \tfrac12$, 20 % at $\beta = 1$ for this spread of noise) against getting there at all. Whether that trade is needed depends on whether the mean is hard to fit, which Part B decides for this transect.

# %% [markdown]
# ## Part B — The network (torch)
#
# ## B1. A mean–variance network and its loss
#
# Two hidden layers of 64 tanh units, then two linear heads: the mean and the log-variance. Write `beta_nll_loss`. For $\beta = 0$ it must equal `torch.nn.GaussianNLLLoss`, and its gradient with respect to the mean output, obtained by automatic differentiation, must equal your hand-written `grad_beta_nll` divided by the number of points.

# %%
class MeanVarianceNet(torch.nn.Module):
    def __init__(self, n_in=1, width=64):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(n_in, width), torch.nn.Tanh(), torch.nn.Linear(width, width), torch.nn.Tanh())
        self.mean_head = torch.nn.Linear(width, 1)
        self.logvar_head = torch.nn.Linear(width, 1)

    def forward(self, x):
        h = self.body(x)
        return self.mean_head(h).squeeze(-1), self.logvar_head(h).squeeze(-1)

def beta_nll_loss(mu, log_var, y, beta):
    """Mean over the batch of sigma^(2 beta), held constant, times the Gaussian NLL without its constant."""
    # >>> SOLUTION
    var = torch.exp(log_var)
    return (var.detach() ** beta * 0.5 * (log_var + (y - mu) ** 2 / var)).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def to_t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)

mu_t = to_t(mu0).requires_grad_(True); s_t = to_t(s0).requires_grad_(True)
lib = torch.nn.GaussianNLLLoss()(mu_t, to_t(y0), torch.exp(s_t))
loss_half = beta_nll_loss(mu_t, s_t, to_t(y0), 0.5)
auto_mu, auto_s = torch.autograd.grad(loss_half, (mu_t, s_t))
results["b1"] = dict(vs_library=float(abs(beta_nll_loss(mu_t, s_t, to_t(y0), 0.0) - lib).detach()),
                     vs_hand=float(max(np.abs(auto_mu.numpy() * len(mu0) - gb_mu).max() / np.abs(gb_mu).max(),
                                       np.abs(auto_s.numpy() * len(mu0) - gb_s).max() / np.abs(gb_s).max())))
print(f"beta = 0 against torch.nn.GaussianNLLLoss: difference {results['b1']['vs_library']:.1e}")
print(f"autograd against the hand-written beta-NLL gradient: largest relative difference {results['b1']['vs_hand']:.1e}")

# %% [markdown]
# ## B2. Reproduce the failure, and fix it
#
# Train the same network from the same initial weights with $\beta = 0$ (the NLL), $\beta = \tfrac12$ and $\beta = 1$: Adam, full batch, 3000 steps, the learning rate divided by ten for the last fifth so that the final weights do not depend on where an oscillation happened to stop. Then score each on 4000 fresh superpixels with the rules of Week 1.11, overall and separately in the dark strip ($x < 0.2$) and in the canopy ($x > 0.5$). The **oracle** is the forecaster that knows the truth: $\mathcal N(F(x), \sigma_F(x)^2)$.
#
# Write `score_gaussian`.

# %%
STEPS, LR = 3000, 5e-3
xt_train, yt_train = to_t(2 * x_train - 1)[:, None], to_t(y_train)
xg_t = to_t(2 * xg - 1)[:, None]
CAN_G = xg > 0.5

def train(beta, seed, steps=STEPS, lr=LR):
    """Train one network; returns it with the canopy RMSE of its mean every 250 steps."""
    torch.manual_seed(seed)
    net = MeanVarianceNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.8 * steps)], 0.1)
    history = []
    for step in range(steps):
        mu, log_var = net(xt_train)
        loss = beta_nll_loss(mu, log_var, yt_train, beta)
        opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                history.append(float(np.sqrt(np.mean((net(xg_t)[0].numpy() - F_true(xg))[CAN_G] ** 2))))
    return net, history

def predict(net, x):
    """Mean and standard deviation at positions x (numpy)."""
    with torch.no_grad():
        mu, log_var = net(to_t(2 * np.asarray(x) - 1)[:, None])
    return mu.numpy().astype(float), np.exp(0.5 * log_var.numpy().astype(float))

def score_gaussian(mu, sd, y):
    """Mean log score (with its constant), mean CRPS, coverage of the central 95 % interval,
    Kolmogorov distance of the PIT values from uniform, and the mean squared standardised error."""
    # >>> SOLUTION
    zz = (y - mu) / sd
    return dict(log=float(np.mean(0.5 * np.log(2 * np.pi * sd**2) + 0.5 * zz**2)),
                crps=float(np.mean(metrics.crps_gaussian(mu, sd, y))),
                cover95=metrics.empirical_coverage(mu - 1.959964 * sd, mu + 1.959964 * sd, y),
                ks=float(stats.kstest(metrics.pit_gaussian(mu, sd, y), "uniform").statistic),
                z2=float(np.mean(zz**2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def evaluate(mu, sd):
    f, s = F_true(x_test), sigma_F(x_test)
    out = dict(rmse_dark=float(np.sqrt(np.mean((mu - f)[DARK] ** 2))), rmse_canopy=float(np.sqrt(np.mean((mu - f)[CANOPY] ** 2))),
               sd_ratio_dark=float(np.mean(sd[DARK] / s[DARK])), sd_ratio_canopy=float(np.mean(sd[CANOPY] / s[CANOPY])))
    out["all"], out["dark"], out["canopy"] = score_gaussian(mu, sd, y_test), score_gaussian(mu[DARK], sd[DARK], y_test[DARK]), score_gaussian(mu[CANOPY], sd[CANOPY], y_test[CANOPY])
    return out

nets, results["b2"] = {}, {}
results["b2"]["oracle"] = evaluate(F_true(x_test), sigma_F(x_test))
for name, beta in (("nll", 0.0), ("beta_half", 0.5), ("beta_one", 1.0)):
    nets[name], hist = train(beta, seed=0)
    results["b2"][name] = evaluate(*predict(nets[name], x_test))
    results["b2"][name]["history"] = hist

print(f"{'':>10s} {'RMSE of the mean':>18s} {'sd / true sd':>16s} {'canopy: log score':>18s} {'CRPS':>7s} {'coverage':>9s} {'PIT dist.':>10s} {'mean z^2':>9s}")
print(f"{'':>10s} {'dark':>8s} {'canopy':>9s} {'dark':>8s} {'canopy':>7s}")
for name in ("oracle", "nll", "beta_half", "beta_one"):
    e = results["b2"][name]; c = e["canopy"]
    print(f"{name:>10s} {e['rmse_dark']:8.3f} {e['rmse_canopy']:9.3f} {e['sd_ratio_dark']:8.2f} {e['sd_ratio_canopy']:7.2f} {c['log']:18.3f} {c['crps']:7.4f}"
          f" {c['cover95']:9.3f} {c['ks']:10.3f} {c['z2']:9.2f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
for name, col in (("nll", "C3"), ("beta_half", "C0")):
    m, s = predict(nets[name], xg)
    ax[0].plot(xg, m, col, lw=1, label=name); ax[0].fill_between(xg, m - 1.96 * s, m + 1.96 * s, color=col, alpha=0.15)
    ax[1].plot(xg, s, col, label=name)
    ax[2].plot(250 * np.arange(1, len(results["b2"][name]["history"]) + 1), results["b2"][name]["history"], col, label=name)
ax[0].plot(xg, F_true(xg), "k", lw=0.6); ax[0].set_xlabel("position x"); ax[0].set_ylabel("F: mean and 95 % band"); ax[0].legend()
ax[1].plot(xg, sigma_F(xg), "k", lw=0.8, label="true"); ax[1].set_yscale("log"); ax[1].set_xlabel("position x"); ax[1].set_ylabel("sd"); ax[1].legend()
ax[2].plot(250 * np.arange(1, 13), results["b2"]["beta_one"]["history"], "C2", label="beta_one"); ax[2].set_yscale("log")
ax[2].set_xlabel("step"); ax[2].set_ylabel("RMSE of the mean in the canopy"); ax[2].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **The settled variance.** Assumption E of the notes says that the variance output tracks the current squared residual: $\hat\sigma^2 \approx \sigma_t^2 + b^2$. Check it on the failed network: compare the mean of $\hat\sigma^2$ over the canopy of the test set with the mean of $\sigma_F^2 + (\hat\mu - F)^2$, and compute the weight per unit residual, $1/\hat\sigma^2$, that a canopy superpixel receives relative to one in the dark strip.

# %%
mu_n, sd_n = predict(nets["nll"], x_test)
# >>> SOLUTION
var_reported = float(np.mean(sd_n[CANOPY] ** 2))
var_noise_plus_misfit = float(np.mean(sigma_F(x_test[CANOPY]) ** 2 + (mu_n - F_true(x_test))[CANOPY] ** 2))
weight_ratio = float(np.mean(1 / sd_n[CANOPY] ** 2) / np.mean(1 / sd_n[DARK] ** 2))
# === STUB
#| var_reported = ...            # TODO: mean reported variance in the canopy
#| var_noise_plus_misfit = ...   # TODO: mean of true noise variance plus squared error of the mean, in the canopy
#| weight_ratio = ...            # TODO: mean of 1/sd^2 in the canopy over mean of 1/sd^2 in the dark strip
# <<< END
true_ratio = float(np.mean(1 / sigma_F(x_test[CANOPY]) ** 2) / np.mean(1 / sigma_F(x_test[DARK]) ** 2))
mu_tr, sd_tr = predict(nets["nll"], x_train)
z2_train = float(np.mean(((y_train - mu_tr) / sd_tr) ** 2))
results["b2"]["settled"] = dict(z2_train=z2_train, var_reported=var_reported, var_noise_plus_misfit=var_noise_plus_misfit, weight_ratio=weight_ratio,
                                weight_ratio_true=true_ratio, noise_share=float(np.mean(sigma_F(x_test[CANOPY]) ** 2) / var_reported))
print(f"canopy, NLL network: mean reported variance {var_reported:.4f}; noise plus squared misfit {var_noise_plus_misfit:.4f};"
      f" the true noise is {100 * results['b2']['settled']['noise_share']:.0f} % of what is reported")
print(f"weight of a canopy superpixel relative to a dark one: {weight_ratio:.4f} (with the true variances it would be {true_ratio:.3f})")
print(f"mean squared standardised error of the NLL network over its own training set: {z2_train:.3f}")

# %% [markdown]
# **Stop and explain.** Look at the canopy columns for the NLL network: the coverage, the mean squared standardised error, and the two proper scores. Which of them would have told you that the network failed, and which would have passed it? What does the network call the crop rows?

# %% [markdown] solution
# **Answer.** The mean of the NLL network misses the rows entirely: its error in the canopy is the size of the row signal itself. Its variance head has absorbed that misfit, so the reported variance equals noise plus squared misfit within a few percent, and the mean squared standardised error is 1 (0.999 over the training set, 1.03 in the canopy of the test set): the stationarity condition of the variance head, which holds whatever the mean does. The 95 % interval even over-covers (99 %), because a sinusoidal error has no tails. A check of coverage or of the spread of standardised errors passes this network. The proper scores do not: the log score and the CRPS in the canopy are far worse than the oracle's, because the forecast is wide where a sharp one was possible: 1.3 nats per superpixel in the log score and a CRPS four times the oracle's (Week 1.11: calibration is necessary and not sufficient; the gap in log score is the information the forecaster failed to use). The PIT distance is also raised, since the error is not Gaussian, but that is a property of this error shape and cannot be relied on.
#
# The network calls the rows noise. Its "aleatoric" standard deviation in the canopy is four times the true noise, and the true noise is 5 % of the reported variance. A canopy superpixel therefore enters the gradient of the mean with a thirtieth of the weight of a dark one, where the true variances would give it a fifth. Nothing in the output distinguishes "the camera is noisy here" from "I did not learn this". β-NLL with $\beta = \tfrac12$ or $1$ fits the rows in the same number of steps, and its variance then agrees with the photon-transfer value within a few percent in both regions.

# %% [markdown]
# ## B3. Seeds, an ensemble, and the decomposition of Kendall & Gal
#
# One run is an anecdote. Train the NLL network from three seeds and the $\beta = \tfrac12$ network from five. Then treat each group as an ensemble and split its predictive variance by the law of total variance:
#
# $$\mathbb V[y \mid x] = \underbrace{\tfrac1M\textstyle\sum_m \hat\sigma_m^2(x)}_{\text{"aleatoric"}} + \underbrace{\tfrac1M\textstyle\sum_m \big(\hat\mu_m(x) - \bar\mu(x)\big)^2}_{\text{"epistemic"}} .$$
#
# Write `decompose`. Evaluate it in the canopy, and beyond the end of the transect ($1.02 < x < 1.15$), where there was no training data but the scene continues.

# %%
def decompose(members, x):
    """Ensemble mean, 'aleatoric' variance and 'epistemic' variance at x, from a list of networks."""
    # >>> SOLUTION
    preds = [predict(net, x) for net in members]
    mus, sds = np.array([p[0] for p in preds]), np.array([p[1] for p in preds])
    return mus.mean(axis=0), (sds**2).mean(axis=0), mus.var(axis=0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ens = {"nll": [nets["nll"]], "beta_half": [nets["beta_half"]]}
seed_rmse = {"nll": [results["b2"]["nll"]["rmse_canopy"]], "beta_half": [results["b2"]["beta_half"]["rmse_canopy"]]}
for name, beta, seeds in (("nll", 0.0, (1, 2)), ("beta_half", 0.5, (1, 2, 3, 4))):
    for seed in seeds:
        net, _ = train(beta, seed)
        ens[name].append(net)
        m, _ = predict(net, x_test)
        seed_rmse[name].append(float(np.sqrt(np.mean((m - F_true(x_test))[CANOPY] ** 2))))

x_out = rng.uniform(1.02, 1.15, 1000)
y_out = observe(r_true(x_out), F_true(x_out), rng)
results["b3"] = dict(rmse_canopy_by_seed=seed_rmse)
print("RMSE of the mean in the canopy, by seed:", {k: np.round(v, 3).tolist() for k, v in seed_rmse.items()})
print(f"\n{'ensemble':>10s} {'region':>8s} {'aleatoric sd':>13s} {'epistemic sd':>13s} {'true noise':>11s} {'RMSE of mean':>13s} {'coverage':>9s}")
for name in ("nll", "beta_half"):
    for region, xx, yy in (("canopy", x_test[CANOPY], y_test[CANOPY]), ("beyond", x_out, y_out)):
        m, v_al, v_ep = decompose(ens[name], xx)
        tot = np.sqrt(v_al + v_ep)
        row = dict(aleatoric_sd=float(np.sqrt(v_al.mean())), epistemic_sd=float(np.sqrt(v_ep.mean())), true_noise=float(np.sqrt(np.mean(sigma_F(xx) ** 2))),
                   rmse=float(np.sqrt(np.mean((m - F_true(xx)) ** 2))), cover95=metrics.empirical_coverage(m - 1.959964 * tot, m + 1.959964 * tot, yy))
        results["b3"][f"{name}_{region}"] = row
        print(f"{name:>10s} {region:>8s} {row['aleatoric_sd']:13.3f} {row['epistemic_sd']:13.3f} {row['true_noise']:11.3f} {row['rmse']:13.3f} {row['cover95']:9.3f}")

# %% [markdown]
# **Stop and explain.** (a) The three NLL networks are wrong in the canopy by far more than their epistemic term. Why is the epistemic term small, and where did the error go? (b) Beyond the end of the transect the $\beta = \tfrac12$ ensemble's epistemic term rises. Is the total interval then trustworthy there? (c) What, precisely, do the two terms of the decomposition measure?

# %% [markdown] solution
# **Answer.** (a) The three networks fail in the same way: each fits the smooth part and none fits the rows, so they differ by 0.08 where their common mean is wrong by 0.35, and disagreement is all the epistemic term measures (Week 1.11: members that agree and are wrong give zero). The error sits in the "aleatoric" term, which each network inflated by its own squared misfit. The decomposition is an identity for the ensemble's variance; it does not certify that either term means what its label says. (b) The epistemic term rises by more than an order of magnitude beyond the data (from 0.007 to 0.12), which is the behaviour one hopes for, but the error of the mean there is four times larger still (0.5), and the 95 % interval covers less than half of the new superpixels. The members extrapolate smoothly and similarly where the truth keeps oscillating, and the variance head extrapolates to whatever its weights imply; no data constrained either. Disagreement is a warning light, not a calibrated width. (c) "Aleatoric": the average of what each member reports as residual spread around its own mean, which equals the noise only where the mean is right. "Epistemic": the spread of the members' means, which reflects only the sources of difference between members: here the initial weights.

# %% [markdown]
# ## B4. Softmax is not a probability of being right
#
# A classification task from the same camera: single pixels (no averaging) of two classes, **stressed** ($F = 0.8$) and **healthy** ($F = 1.6$), with reflectance between 0.3 and 0.5. The features are the retrieved $\hat F$ of the pixel and its continuum radiance. The per-pixel noise of $\hat F$ is about 0.6, comparable with the separation of the classes, so no classifier can be right much more than three times in four.
#
# A ReLU network with two hidden layers is trained on 300 pixels by cross-entropy, without regularisation, for 3000 steps.
#
# 1. Write `ece`: the expected calibration error of the top-label confidence with 15 equal-width bins (Week 2.8).
# 2. Report accuracy and mean confidence on 4000 test pixels after 300 and after 3000 steps.
# 3. Fit one temperature $T$ on 1000 validation pixels by minimising the log score of $\mathrm{softmax}(z/T)$, and report the calibration error before and after.
# 4. Move the test inputs twenty times further from the centre of the training data and report the mean confidence there.

# %%
def make_pixels(n, rng):
    label = rng.integers(0, 2, n)
    F = np.where(label == 1, 1.6, 0.8)
    L_in, L_out = band_radiances(rng.uniform(0.3, 0.5, n), F)
    l_in, l_out = C_RAD * (cam.expose(L_in, T_EXP, rng) - cam.dark), C_RAD * (cam.expose(L_out, T_EXP, rng) - cam.dark)
    return np.column_stack([fld(l_in, l_out, scene.E_in, scene.E_out), l_out]), label

rng_c = np.random.default_rng(5)
X_tr, c_tr = make_pixels(300, rng_c); X_va, c_va = make_pixels(1000, rng_c); X_te, c_te = make_pixels(4000, rng_c)
X_MEAN, X_SD = X_tr.mean(axis=0), X_tr.std(axis=0)

def softmax(zz, T=1.0):
    zz = zz / T
    return np.exp(zz - np.logaddexp.reduce(zz, axis=1, keepdims=True))

def ece(conf, correct, n_bins=15):
    """Expected calibration error: bin-weighted mean of |mean confidence - accuracy| over equal-width bins."""
    # >>> SOLUTION
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1], right=True), 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        k = idx == b
        if k.any():
            out += k.mean() * abs(conf[k].mean() - correct[k].mean())
    return float(out)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def confidence(zz, label, T=1.0):
    p = softmax(zz, T)
    return p.max(axis=1), (p.argmax(axis=1) == label).astype(float)

def logits(net, X):
    with torch.no_grad():
        return net(to_t((X - X_MEAN) / X_SD)).numpy().astype(float)

torch.manual_seed(0)
clf = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
Xt, ct = to_t((X_tr - X_MEAN) / X_SD), torch.as_tensor(c_tr)
results["b4"] = dict(threshold_accuracy=float(np.mean((X_te[:, 0] > 1.2) == c_te)))
print(f"{'steps':>6s} {'train loss':>11s} {'train acc.':>11s} {'test acc.':>10s} {'test confidence':>16s} {'ECE':>7s}")
for step in range(1, 3001):
    loss = torch.nn.functional.cross_entropy(clf(Xt), ct)
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (300, 3000):
        conf, correct = confidence(logits(clf, X_te), c_te)
        results["b4"][str(step)] = dict(train_loss=float(loss.detach()), train_acc=float(confidence(logits(clf, X_tr), c_tr)[1].mean()),
                                        test_acc=float(correct.mean()), test_conf=float(conf.mean()), ece=ece(conf, correct))
        r_ = results["b4"][str(step)]
        print(f"{step:6d} {r_['train_loss']:11.3f} {r_['train_acc']:11.3f} {r_['test_acc']:10.3f} {r_['test_conf']:16.3f} {r_['ece']:7.3f}")

z_va, z_te = logits(clf, X_va), logits(clf, X_te)
# >>> SOLUTION
val_log_score = lambda log_T: -np.mean(np.log(softmax(z_va, np.exp(log_T))[np.arange(len(c_va)), c_va]))
T_hat = float(np.exp(optimize.minimize_scalar(val_log_score, bounds=(-3, 6), method="bounded").x))
# === STUB
#| T_hat = ...   # TODO: the temperature that minimises the mean log score on the validation pixels
# <<< END
conf_T, correct_T = confidence(z_te, c_te, T_hat)
conf_far, _ = confidence(logits(clf, X_MEAN + 20 * (X_te - X_MEAN)), c_te)
results["b4"].update(T=T_hat, ece_after=ece(conf_T, correct_T), conf_after=float(conf_T.mean()), conf_far=float(conf_far.mean()),
                     conf_far_after=float(confidence(logits(clf, X_MEAN + 20 * (X_te - X_MEAN)), c_te, T_hat)[0].mean()))
b4 = results["b4"]
print(f"\na threshold on the retrieved F alone is right {b4['threshold_accuracy']:.3f} of the time")
print(f"temperature T = {T_hat:.1f}: mean confidence {b4['conf_after']:.3f}, ECE {b4['ece_after']:.3f} (before: {b4['3000']['ece']:.3f})")
print(f"inputs twenty times further out: mean confidence {b4['conf_far']:.4f}; with the fitted temperature {b4['conf_far_after']:.3f}")

# %% [markdown]
# **Stop and explain.** Between step 300 and step 3000 the confidence rose and the accuracy fell. What was the optimiser doing? Why does one scalar repair most of the calibration error inside the data, and what does it not repair?

# %% [markdown] solution
# **Answer.** Cross-entropy on a training set that the network can classify (almost) perfectly has no finite minimum: multiplying the logits by a factor larger than one lowers the loss of every correctly classified point, so the optimiser keeps enlarging the logits, and fits the noise of the 300 labels on the way. Training confidence tends to 1, test confidence follows because the function is continuous, and test accuracy is untouched by a scaling (the ranking of the logits does not change) and degraded by the memorised noise. The softmax output therefore records how long and how hard the network was trained, not how often it is right. Because the dominant error is a common scale of the logits, dividing by one temperature fitted on held-out data removes most of it: the calibration error falls from about 0.27 to a few hundredths. It leaves the ranking, and hence the accuracy, exactly as it was, below what a single threshold on $\hat F$ achieves; and it is a statement about inputs like the validation set. Twenty times further out, a piecewise-linear network's logits grow linearly with the distance, so the raw confidence is 1 to three decimals where there was never any data. The fitted temperature leaves it at 0.99: a temperature fitted inside the data has no claim to be right outside it.

# %% [markdown]
# ## Part C — Labelled tests on your own frames, by injection
#
# **Own data, about 2 h.** Flight frames carry no per-pixel truth for $F$. A labelled test can still be made: add a **known** fluorescence radiance $\iota$ to the raw frames of both bands, in DN, through the calibration coefficients, run the retrieval, and score its predictive distribution for $\iota$.
#
# The design used here needs one frame and no registration between frames:
#
# - The frame is cut into blocks of $4 \times 4$ pixels. In each block the pixels of one colour of a checkerboard receive the injection $\iota_b$, drawn for that block from $U(0, 3)$; the other eight are left alone.
# - The estimate of the injected amount is the difference of the two means of retrieved fluorescence, $z_b = \bar F_\text{injected} - \bar F_\text{untouched}$. The natural fluorescence of the block, which is unknown, cancels to the extent that the scene is smooth over four pixels.
# - The predictive distribution for $\iota_b$ is $\mathcal N(z_b, s_b^2)$ with $s_b^2$ from the photon-transfer variances of the sixteen pixels.
#
# Two things are **assumed**, and flagged in the results: the gain $K$ and read noise of your camera (replace the Week 1.5 defaults below with the values you measured), and, if the manifest gives no irradiances for the flight, the band depth of the default scene. The injected electrons bring their own shot noise, added here in its normal approximation.
#
# Write `retrieve`, `inject` and `pixel_variance_F`.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
K_GAIN, READ_NOISE, FULL_SCALE = 0.5, 4.0, 65535.0     # ASSUMED: replace with your Week 1.5 values and your camera's full scale
BLOCK = 4
manifest = data.load_manifest()
flight = manifest["flights"][0]
frames = data.load_flight_frames(flight["name"])
levels = data.load_calibration()
coef, dark = {}, {}
for c in ("in", "out"):
    lv = [l for l in levels if l.camera == c]
    dark[c] = lv[0].dark_level()
    coef[c] = float(sum(l.radiance_ref for l in lv) / sum(l.roi_means().mean() - l.dark_level() for l in lv))   # radiance per DN
    if lv[0].exposure_s and flight.get("exposure_s"):
        coef[c] *= lv[0].exposure_s / flight["exposure_s"]
E_flight = flight.get("irradiance")
d_assumed = E_flight is None
d_own = D0 if d_assumed else E_flight["E_in"] / E_flight["E_out"]

def retrieve(dn_in, dn_out, d, coef):
    """Per-pixel fluorescence from raw DN of the two bands."""
    # >>> SOLUTION
    return (coef["in"] * (dn_in - dark["in"]) - d * coef["out"] * (dn_out - dark["out"])) / (1 - d)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def inject(dn, iota, c, rng):
    """Add the fluorescence radiance iota (array, same shape as dn) to raw frames of one camera with coefficient c.

    Mean iota / c in DN, plus the shot noise of the added electrons (variance K times the added DN), then
    rounded and clipped like a raw frame.
    """
    # >>> SOLUTION
    add = iota / c
    return np.clip(np.round(dn + add + np.sqrt(K_GAIN * add) * rng.standard_normal(dn.shape)), 0, FULL_SCALE)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pixel_variance_F(dn_in, dn_out, d, coef):
    """Photon-transfer variance of the per-pixel retrieval, with each pixel's own DN as its mean signal."""
    # >>> SOLUTION
    v_in = coef["in"] ** 2 * (K_GAIN * np.clip(dn_in - dark["in"], 0, None) + READ_NOISE**2)
    v_out = coef["out"] ** 2 * (K_GAIN * np.clip(dn_out - dark["out"], 0, None) + READ_NOISE**2)
    return (v_in + d**2 * v_out) / (1 - d) ** 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def block_means(a, mask):
    """Mean of a over the pixels of each block where mask is true. a: (n, ny, nx); returns (n, ny/B, nx/B)."""
    n, ny, nx = a.shape
    shape = (n, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    return (a * mask).reshape(shape).sum(axis=(2, 4)) / np.broadcast_to(mask, a.shape).reshape(shape).sum(axis=(2, 4))

n_fr = min(len(frames["in"]), len(frames["out"]))
ny, nx = (s // BLOCK * BLOCK for s in frames["in"].shape[-2:])
raw = {c: frames[c][:n_fr, :ny, :nx] for c in ("in", "out")}
checker = (np.add.outer(np.arange(ny), np.arange(nx)) % 2 == 0)

def injection_test(d, coef, seed=3):
    """Inject, retrieve, and return per block: injected amount, estimate, predictive sd, brightness; and the frame index."""
    rng_i = np.random.default_rng(seed)
    iota_b = rng_i.uniform(0.0, 3.0, (n_fr, ny // BLOCK, nx // BLOCK))
    iota = np.repeat(np.repeat(iota_b, BLOCK, axis=1), BLOCK, axis=2) * checker
    inj = {c: inject(raw[c], iota, coef[c], rng_i) for c in ("in", "out")}
    F_pix = retrieve(inj["in"], inj["out"], d, coef)
    v_pix = pixel_variance_F(inj["in"], inj["out"], d, coef)
    n_half = BLOCK * BLOCK / 2
    z_b = block_means(F_pix, checker) - block_means(F_pix, ~checker)
    s_b = np.sqrt((block_means(v_pix, checker) + block_means(v_pix, ~checker)) / n_half)
    bright = block_means(raw["out"], np.ones_like(checker))
    frame_index = np.broadcast_to(np.arange(n_fr)[:, None, None], iota_b.shape)
    saturated = float(np.mean((inj["in"] >= FULL_SCALE) | (inj["out"] >= FULL_SCALE)))
    return iota_b.ravel(), z_b.ravel(), s_b.ravel(), bright.ravel(), frame_index.ravel(), saturated

def summarise(iota_b, z_b, s_b):
    out = score_gaussian(z_b, s_b, iota_b)
    slope, intercept = np.polyfit(iota_b, z_b, 1) if np.ptp(iota_b) > 0 else (0.0, np.mean(z_b))
    slope_se = np.std(z_b - iota_b) / (np.std(iota_b) * np.sqrt(len(z_b))) if np.ptp(iota_b) > 0 else 0.0
    out.update(slope=float(slope), intercept=float(intercept), slope_se=float(slope_se), mean_s=float(s_b.mean()), sd_error=float(np.std(z_b - iota_b)))
    return out

own = dict(standin=data.using_standin(), n_frames=int(n_fr), d=float(d_own), d_assumed=bool(d_assumed), noise_assumed=True, coef=coef)
iota_b, z_b, s_b, bright_b, frame_b, saturated = injection_test(d_own, coef)
own.update(n_blocks=int(len(z_b)), saturated=saturated, injected=summarise(iota_b, z_b, s_b))

# the same blocks without any injection: the two halves of the checkerboard should agree
F0 = retrieve(raw["in"], raw["out"], d_own, coef)
z_null = (block_means(F0, checker) - block_means(F0, ~checker)).ravel()
s_null = np.sqrt((block_means(pixel_variance_F(raw["in"], raw["out"], d_own, coef), checker)
                  + block_means(pixel_variance_F(raw["in"], raw["out"], d_own, coef), ~checker)) / (BLOCK * BLOCK / 2)).ravel()
own["null"] = summarise(np.zeros_like(z_null), z_null, s_null)
own["F_mean"] = float(F0.mean())
i_ = own["injected"]
print(f"{n_fr} frames, {own['n_blocks']} blocks; band depth {d_own:.4f}{' (ASSUMED)' if d_assumed else ''}; gain and read noise ASSUMED; saturated pixels {100 * saturated:.2f} %")
print(f"no injection: mean difference of the two halves {own['null']['intercept']:+.4f}, coverage of zero {own['null']['cover95']:.3f}, mean z^2 {own['null']['z2']:.2f}")
print(f"injection:    response slope {i_['slope']:.4f} +- {i_['slope_se']:.4f}, mean predictive sd {i_['mean_s']:.3f}, sd of the error {i_['sd_error']:.3f}")
print(f"              log score {i_['log']:.3f}, CRPS {i_['crps']:.4f}, coverage {i_['cover95']:.3f}, PIT distance {i_['ks']:.3f}, mean z^2 {i_['z2']:.2f}")

# %% [markdown]
# **What the test cannot see.** Repeat the whole test twice with a retrieval that is deliberately wrong: once with the band depth 2 % too large, once with the in-band calibration coefficient 5 % too large (used, as it would be in practice, both to inject and to retrieve). Report the mean retrieved fluorescence of the untouched frames and the scores of the injection test.

# %%
own["wrong"] = {}
print(f"{'retrieval':>26s} {'mean F of the frames':>21s} {'slope':>8s} {'coverage':>9s} {'mean z^2':>9s} {'log score':>10s}")
print(f"{'as calibrated':>26s} {own['F_mean']:21.3f} {i_['slope']:8.4f} {i_['cover95']:9.3f} {i_['z2']:9.2f} {i_['log']:10.3f}")
for label, d_w, coef_w in (("band depth + 2 %", 1.02 * d_own, coef), ("in-band coefficient + 5 %", d_own, dict(coef, **{"in": 1.05 * coef["in"]}))):
    # >>> SOLUTION
    iw, zw, sw, _, _, _ = injection_test(d_w, coef_w)
    row = summarise(iw, zw, sw)
    row["F_mean"] = float(retrieve(raw["in"], raw["out"], d_w, coef_w).mean())
    # === STUB
    #| row = ...   # TODO: summarise(...) of the injection test with the wrong retrieval, plus row["F_mean"] of the untouched frames
    # <<< END
    own["wrong"][label] = row
    print(f"{label:>26s} {row['F_mean']:21.3f} {row['slope']:8.4f} {row['cover95']:9.3f} {row['z2']:9.2f} {row['log']:10.3f}")
truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
if truth_path.exists():
    own["F_truth_mean"] = float(np.load(truth_path)[:ny, :nx].mean())
    print(f"true mean fluorescence of the scene (known for the stand-in only): {own['F_truth_mean']:.3f}")

# %% [markdown]
# **A learned noise model.** The photon-transfer variance is a model. A variance head can be trained on the injection errors instead: input the brightness of the block (its mean continuum DN, standardised), target the error $z_b - \iota_b$, loss β-NLL with $\beta = \tfrac12$. Train on the first half of the frames and score $\mathcal N(z_b - \hat\mu, \hat\sigma^2)$ for $\iota_b$ on the second half, next to the photon-transfer predictive on the same blocks.

# %%
split = frame_b < max(n_fr // 2, 1) if n_fr >= 2 else (np.arange(len(z_b)) % 2 == 0)
feat = (bright_b - bright_b[split].mean()) / (bright_b[split].std() + 1e-12)
err = z_b - iota_b
torch.manual_seed(0)
noise_net = MeanVarianceNet(n_in=1, width=16)
opt = torch.optim.Adam(noise_net.parameters(), lr=5e-3)
f_tr, e_tr = to_t(feat[split])[:, None], to_t(err[split])
for step in range(1500):
    # >>> SOLUTION
    loss = beta_nll_loss(*noise_net(f_tr), e_tr, 0.5)
    # === STUB
    #| loss = ...   # TODO: beta-NLL with beta = 0.5 of the error given the brightness
    # <<< END
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    m_hat, lv_hat = noise_net(to_t(feat[~split])[:, None])
m_hat, sd_hat = m_hat.numpy().astype(float), np.exp(0.5 * lv_hat.numpy().astype(float))
own["learned"] = summarise(iota_b[~split], z_b[~split] - m_hat, sd_hat)
own["photon_same_blocks"] = summarise(iota_b[~split], z_b[~split], s_b[~split])
own["learned"]["sd_ratio"] = float(np.mean(sd_hat / s_b[~split]))
own["learned"]["mean_offset"] = float(np.mean(m_hat))
l_, p_ = own["learned"], own["photon_same_blocks"]
print(f"held-out blocks: {int((~split).sum())}")
print(f"photon-transfer predictive: log score {p_['log']:.3f}, CRPS {p_['crps']:.4f}, coverage {p_['cover95']:.3f}, mean z^2 {p_['z2']:.2f}")
print(f"learned noise model:        log score {l_['log']:.3f}, CRPS {l_['crps']:.4f}, coverage {l_['cover95']:.3f}, mean z^2 {l_['z2']:.2f}")
print(f"learned sd over photon-transfer sd: {l_['sd_ratio']:.3f}; learned mean error {l_['mean_offset']:+.4f}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Replace `K_GAIN` and `READ_NOISE` by your Week 1.5 values. Is the mean squared standardised error of the injection test near 1? If it is well above 1, which of these is responsible: fixed-pattern noise, scene texture inside the blocks, or the two bands not seeing the same ground in the same pixel?
# - The ratio of the learned to the photon-transfer standard deviation: what does a value of 1.5 tell you, and what does it not?
# - The test with the wrong band depth passed. Write down, for your processing chain, every quantity that enters injection and retrieval alike.
# - Your Project 3 will test a *learned* retrieval by injection. Why is the response slope no longer guaranteed to be 1 there?

# %% [markdown] solution
# **Pointers.** The injected amount passes through the chain as $\iota \to \iota/\hat c \to \hat c\,\iota/\hat c$ in each band, and the retrieval returns $(\iota - \hat d\,\iota)/(1 - \hat d) = \iota$ for **any** $\hat d$ and any $\hat c$. So the test exercises two things only: the noise model at the scale of the blocks, and the additivity (linear response) of everything between the raw frame and the retrieved value, including rounding, clipping and any resampling. It shares every bias of the real frames: the band depth, both calibration coefficients, the path to the sensor, the shape of the reflectance and of the fluorescence spectrum. On the stand-in the retrieval with the band depth 2 % too large returns a mean fluorescence two units too low, more than the fluorescence itself, and the in-band coefficient 5 % too large returns one five units too high; both pass the injection test with the same slope, coverage and standardised error as the correct retrieval. The injection is also added *after* the detector: the real sensor's non-linearity and pixel response non-uniformity act on the scene's light and not on the injected signal unless you model them.
#
# On real frames expect the mean squared standardised error to exceed 1. Pixel response non-uniformity of 1 % (Week 1.5) is a differential error between neighbouring pixels worth about 1.5 units of $F$ per pixel (Week 1.6: $103.6 \times \sqrt2 \times 0.01$), larger than the shot noise, and it does not cancel between the two colours of the checkerboard unless the frames are flat-fielded; texture finer than a block adds to it; bands that are not registered to the pixel add more (Week 3.9). The learned variance absorbs all of these, which makes its intervals honest for the injection test and tells you by the ratio how much of the block-scale scatter the photon-transfer model leaves out; it does not tell you which cause it is, and it calls all of it noise, exactly as the network of Part B called the rows noise. A learned retrieval is not additive by construction: a network trained on a range of fluorescence shrinks its output towards the values it was trained on, so its response to an injected signal has a slope below 1 that depends on the signal and on the noise. There the injection test has something to find, which is why Project 3 uses it.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
