# %% [markdown]
# # Lab 2.6 — Model discrepancy and simulation-based inference
#
# **Practice, 5.5 h.** Part A, from scratch (about 2 h): a simulator of one FLD observation, its posterior on a grid, rejection ABC, and simulation-based calibration (SBC). Part B, with `sbi` (about 2.5 h): neural posterior estimation, SBC and coverage, a simulator that is wrong in a way SBC cannot see, and the two repairs (a discrepancy term, and a reference that anchors it). Part C (about 1 h): the discrepancy between simulator and flight on your own reference target.
#
# **What is assumed here.** The oxygen band in `uqcourse.spectra` is a teaching model, not a line list. The camera is `uqcourse.simulator.Camera` with its default (assumed) gain and read noise. The 2 % calibration error common to both bands and the 20 pm tolerance of the filter centre are assumptions chosen for the exercise. The simulator is deliberately small, so that its posterior can be computed exactly and every approximate method can be marked against it. The methods are for simulators where that is not possible.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.6` marks it.

# %%
import tempfile
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import stats
from scipy.spatial import cKDTree

from uqcourse import data, spectra
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene

warnings.filterwarnings("ignore")             # sbi is talkative about defaults; nothing below depends on a warning
torch.set_num_threads(1)
torch.manual_seed(26)
rng = np.random.default_rng(26)
np.set_printoptions(precision=4, suppress=True)
results = {}
T_START = time.process_time()

# %% [markdown]
# ## A1. A simulator of one observation
#
# One observation is a block of $n = 25$ pixels seen by both cameras. From the dark-corrected mean signals $S_\text{in}$, $S_\text{out}$ two summaries are formed:
#
# $$\rho = \frac{S_\text{in}}{S_\text{out}}, \qquad a = \frac{\pi\,c\,S_\text{out}}{E_\text{out}},$$
#
# the signal ratio of Week 1.7 and the apparent reflectance of the continuum band. The radiometric coefficient $c$ carries one relative error $g \sim \mathcal N(1, 0.02^2)$ common to both bands (the spectrometer behind the calibration, Week 1.6). It cancels in $\rho$ and not in $a$.
#
# **Parameters** $\theta = (F, r)$, with prior $F \sim \mathcal U(0, 4)$, $r \sim \mathcal U(0.25, 0.50)$.
#
# **Settings of the simulator** (not inferred): the band depth $d$, and the in-band transmittances of the path to the sensor, $t_r$ for reflected light and $t_F$ for fluorescence (Week 1.8). The true band radiances are
#
# $$L_\text{in} = \frac{r\,d\,E_\text{out}}{\pi}\,t_r + F\,t_F, \qquad L_\text{out} = \frac{r\,E_\text{out}}{\pi} + F .$$
#
# **Latent variables** (drawn afresh in every run, never inferred): the photon and read noise of $2 \times 25$ pixels, and $g$. The likelihood $p(x \mid \theta)$ is the integral over all of them. A simulator gives draws from it without ever writing it down.
#
# Write `simulate`. Use `CAM.expose(L, T_EXP, rng, shape)` for the pixels; it takes radiances of shape `(n, 1)` and returns DN of shape `(n, n_pix)`.

# %%
CAM = Camera()                                 # assumed: gain 0.5 DN per electron, read noise 4 DN, dark level 100 DN
T_EXP = 0.002
K_DN = CAM.response * T_EXP                    # DN per unit of radiance
E_OUT = Scene().E_out
N_PIX = 25
U_COMMON = 0.02                                # assumed relative standard uncertainty of the calibration, common to both bands
PRIOR_LO, PRIOR_HI = np.array([0.0, 0.25]), np.array([4.0, 0.50])
THETA_TRUE = np.array([1.5, 0.40])

WL = spectra.grid()
E_SPEC = spectra.irradiance(WL)                # teaching model of the oxygen band, solar zenith angle 30 degrees
R_IN = spectra.gaussian_response(WL, spectra.IN_CENTRE)


def depth_for_shift(shift_pm):
    """Band depth when the in-band filter sits `shift_pm` picometres from its nominal centre."""
    return spectra.band_depth(WL, E_SPEC, spectra.IN_CENTRE + shift_pm / 1000.0)


def path_terms(height_m):
    """In-band transmittance of the path to the sensor for reflected sunlight and for fluorescence (Week 1.8)."""
    T = spectra.transmittance_path(WL, height_m)
    return (spectra.band_mean(WL, E_SPEC * T, R_IN) / spectra.band_mean(WL, E_SPEC, R_IN),
            spectra.band_mean(WL, T, R_IN))


D0 = depth_for_shift(0.0)


def sample_prior(n, rng):
    return PRIOR_LO + (PRIOR_HI - PRIOR_LO) * rng.random((n, 2))


def simulate(theta, rng, d=D0, t_r=1.0, t_F=1.0, n_pix=N_PIX):
    """One observation x = (rho, a) for each row of theta = (F, r). `d` may be a scalar or one value per row."""
    # >>> SOLUTION
    F, r = theta[:, 0], theta[:, 1]
    n = len(F)
    L_in = r * d * E_OUT / np.pi * t_r + F * t_F
    L_out = r * E_OUT / np.pi + F
    S_in = CAM.expose(L_in[:, None], T_EXP, rng, (n, n_pix)).mean(axis=1) - CAM.dark
    S_out = CAM.expose(L_out[:, None], T_EXP, rng, (n, n_pix)).mean(axis=1) - CAM.dark
    g = 1.0 + U_COMMON * rng.standard_normal(n)
    return np.column_stack([S_in / S_out, np.pi * g * S_out / K_DN / E_OUT])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


x_o = simulate(THETA_TRUE[None, :], np.random.default_rng(1))[0]        # the observation used throughout
print(f"band depth of the simulator d0 = {D0:.4f}")
print(f"observation x_o: rho = {x_o[0]:.5f}, a = {x_o[1]:.4f}")

# %% [markdown]
# **Checkpoint: the moments of the simulator.** With $v = (K\,S + \sigma_\text{read}^2)/n$ the variance of a mean signal ($K$ the gain in DN per electron; photon-transfer relation of Week 1.5), first-order propagation gives
#
# $$\mathbb V[\rho] = \rho^2\Big(\frac{v_\text{in}}{S_\text{in}^2} + \frac{v_\text{out}}{S_\text{out}^2}\Big), \qquad \mathbb V[a] = a^2\Big(u_c^2 + \frac{v_\text{out}}{S_\text{out}^2}\Big), \qquad \mathrm{Cov}(\rho, a) = -\rho\,a\,\frac{v_\text{out}}{S_\text{out}^2} .$$
#
# Write `moments` and compare with 100 000 runs of the simulator at the default scene.

# %%
def moments(F, r, d=D0, n_pix=N_PIX):
    """Mean of rho, mean of a, var(rho), var(a), cov(rho, a) of the simulator at (F, r); works on arrays."""
    # >>> SOLUTION
    L_in = r * d * E_OUT / np.pi + F
    L_out = r * E_OUT / np.pi + F
    S_in, S_out = K_DN * L_in, K_DN * L_out
    rel_in = (CAM.gain * S_in + CAM.read_noise**2) / n_pix / S_in**2
    rel_out = (CAM.gain * S_out + CAM.read_noise**2) / n_pix / S_out**2
    rho, a = L_in / L_out, np.pi * L_out / E_OUT
    return rho, a, rho**2 * (rel_in + rel_out), a**2 * (U_COMMON**2 + rel_out), -rho * a * rel_out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


x_rep = simulate(np.tile(THETA_TRUE, (100_000, 1)), rng)
m_rho, m_a, v_rho, v_a, c_ra = moments(*THETA_TRUE)
results["a1"] = dict(
    d0=float(D0), x_o=x_o.tolist(),
    mean_formula=[float(m_rho), float(m_a)], mean_sim=x_rep.mean(axis=0).tolist(),
    sd_formula=[float(np.sqrt(v_rho)), float(np.sqrt(v_a))], sd_sim=x_rep.std(axis=0).tolist(),
    corr_formula=float(c_ra / np.sqrt(v_rho * v_a)), corr_sim=float(np.corrcoef(x_rep.T)[0, 1]))
print(f"rho: mean {m_rho:.5f} (simulated {x_rep[:, 0].mean():.5f}), sd {np.sqrt(v_rho):.6f} ({x_rep[:, 0].std():.6f})")
print(f"a:   mean {m_a:.5f} (simulated {x_rep[:, 1].mean():.5f}), sd {np.sqrt(v_a):.6f} ({x_rep[:, 1].std():.6f})")
print(f"correlation {results['a1']['corr_formula']:+.4f} (simulated {results['a1']['corr_sim']:+.4f})")

# %% [markdown]
# ## A2. The posterior, exactly
#
# The photon counts are large and the relative noise small, so $p(x \mid \theta)$ is a bivariate normal with the moments above to very good accuracy. That makes the posterior computable on a grid. This is the **reference** against which ABC and the neural estimator are marked.
#
# Write the log-likelihood. Then compare the posterior standard deviation of $F$ with a two-line budget: the noise of $\rho$ through $\partial F/\partial\rho = L_\text{out}/(1 - d)$, and the common calibration error through $F\,u_c$.

# %%
def log_likelihood(x, F, r):
    """Log of the bivariate normal density of x = (rho, a) given (F, r), up to a constant; F and r may be arrays."""
    # >>> SOLUTION
    rho, a, v_r, v_a, c = moments(F, r)
    det = v_r * v_a - c**2
    dr, da = x[0] - rho, x[1] - a
    return -0.5 * (v_a * dr**2 - 2 * c * dr * da + v_r * da**2) / det - 0.5 * np.log(det)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


F_GRID = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 801)
R_GRID = np.linspace(PRIOR_LO[1], PRIOR_HI[1], 1001)


def grid_posterior(x):
    """Posterior mean and sd of F and r, and their correlation, with the uniform prior."""
    FF, RR = np.meshgrid(F_GRID, R_GRID, indexing="ij")
    ll = log_likelihood(x, FF, RR)
    p = np.exp(ll - ll.max())
    p /= p.sum()
    mF, mr = float((FF * p).sum()), float((RR * p).sum())
    sF, sr = float(np.sqrt(((FF - mF) ** 2 * p).sum())), float(np.sqrt(((RR - mr) ** 2 * p).sum()))
    return dict(mean=[mF, mr], sd=[sF, sr], corr=float(((FF - mF) * (RR - mr) * p).sum() / sF / sr))


ref = grid_posterior(x_o)
L_OUT_TRUE = THETA_TRUE[1] * E_OUT / np.pi + THETA_TRUE[0]
DF_DRHO = L_OUT_TRUE / (1 - D0)
# >>> SOLUTION
budget_noise = DF_DRHO * np.sqrt(v_rho)
budget_common = THETA_TRUE[0] * U_COMMON
# === STUB
#| budget_noise = ...    # TODO: contribution of the noise of rho to u(F)
#| budget_common = ...   # TODO: contribution of the common calibration error to u(F)
# <<< END
ref["budget"] = [float(budget_noise), float(budget_common), float(np.hypot(budget_noise, budget_common))]
results["a2"] = ref
print(f"reference posterior: F = {ref['mean'][0]:.3f} +- {ref['sd'][0]:.3f}, r = {ref['mean'][1]:.4f} +- {ref['sd'][1]:.4f}, correlation {ref['corr']:+.2f}")
print(f"budget by hand: noise {budget_noise:.3f}, common calibration {budget_common:.3f}, combined {ref['budget'][2]:.3f}")

# %% [markdown]
# ## A3. Rejection ABC
#
# Approximate Bayesian computation needs only the simulator:
#
# 1. draw $\theta$ from the prior and simulate $x$;
# 2. keep $\theta$ if $\lVert x - x_o\rVert \le \varepsilon$.
#
# The distance is Euclidean after dividing each summary by its standard deviation over the prior predictive. A bank of 300 000 simulations is made once and reused.
#
# Write `abc_reject`. For $\varepsilon = 0.4, 0.2, 0.1, 0.05$ report the acceptance rate and the posterior of $F$. The notes derive what to expect: the accepted $x$ fill a disc of radius $\varepsilon$, whose variance along one axis is $\varepsilon^2/4$, so
#
# $$\mathbb V_\text{ABC}[F] \approx \mathbb V_\text{post}[F] + \Big(\frac{\partial F}{\partial\rho}\Big)^2\frac{(\varepsilon\,s_\rho)^2}{4},$$
#
# with $s_\rho$ the scale of $\rho$. Compute that prediction next to each result.

# %%
N_BANK = 300_000
theta_bank = sample_prior(N_BANK, rng)
x_bank = simulate(theta_bank, rng)
SCALE = x_bank.std(axis=0)
print(f"scales of the summaries over the prior predictive: rho {SCALE[0]:.5f}, a {SCALE[1]:.4f}")
NOISE_SCALED = [float(np.sqrt(v_rho) / SCALE[0]), float(np.sqrt(v_a) / SCALE[1])]
print(f"noise of one observation in those units: rho {NOISE_SCALED[0]:.3f}, a {NOISE_SCALED[1]:.3f}")


def abc_reject(x_obs, theta_sim, x_sim, scale, eps):
    """Rows of theta_sim whose simulated x lies within eps of x_obs in scaled Euclidean distance."""
    # >>> SOLUTION
    dist = np.sqrt((((x_sim - x_obs) / scale) ** 2).sum(axis=1))
    return theta_sim[dist <= eps]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


results["a3"] = {}
print(f"\n{'eps':>5s} {'accepted':>9s} {'rate':>9s} {'mean F':>8s} {'sd F':>7s} {'predicted sd':>13s}")
for eps in (0.4, 0.2, 0.1, 0.05):
    acc = abc_reject(x_o, theta_bank, x_bank, SCALE, eps)
    # >>> SOLUTION
    predicted = np.sqrt(ref["sd"][0] ** 2 + (DF_DRHO * eps * SCALE[0]) ** 2 / 4)
    # === STUB
    #| predicted = ...   # TODO: the standard deviation of F that the formula above predicts
    # <<< END
    results["a3"][str(eps)] = dict(n=int(len(acc)), rate=float(len(acc) / N_BANK), mean=float(acc[:, 0].mean()),
                                   sd=float(acc[:, 0].std()), predicted=float(predicted))
    print(f"{eps:5.2f} {len(acc):9d} {len(acc) / N_BANK:9.5f} {acc[:, 0].mean():8.3f} {acc[:, 0].std():7.3f} {predicted:13.3f}")
print(f"reference: F = {ref['mean'][0]:.3f} +- {ref['sd'][0]:.3f}")

# %% [markdown]
# **The choice of summaries is part of the method.** The same information is in the two band radiances $(L_\text{in}, L_\text{out})$, calibrated with the common error $g$. Repeat ABC with those as summaries, each scaled by its prior-predictive standard deviation, keeping the 300 nearest simulations in both cases.

# %%
def to_radiances(x):
    """The same observation expressed as the two calibrated band radiances."""
    L_out = x[..., 1] * E_OUT / np.pi
    return np.stack([x[..., 0] * L_out, L_out], axis=-1)


def nearest(x_obs, x_sim, k):
    z = (x_sim - x_obs) / x_sim.std(axis=0)
    return np.argsort((z**2).sum(axis=1))[:k]


idx_ratio = nearest(x_o, x_bank, 300)
idx_raw = nearest(to_radiances(x_o), to_radiances(x_bank), 300)
sd_ratio, sd_raw = theta_bank[idx_ratio, 0].std(), theta_bank[idx_raw, 0].std()
# how far the accepted simulations spread in rho, in units of the noise of rho
spread_ratio, spread_raw = x_bank[idx_ratio, 0].std() / np.sqrt(v_rho), x_bank[idx_raw, 0].std() / np.sqrt(v_rho)
results["a3"]["sd_nearest_ratio"] = float(sd_ratio)
results["a3"]["sd_nearest_radiances"] = float(sd_raw)
results["a3"]["rho_spread_ratio"] = float(spread_ratio)
results["a3"]["rho_spread_radiances"] = float(spread_raw)
results["a3"]["noise_scaled"] = NOISE_SCALED
# noise of the combination L_in - d L_out that carries F, relative to the prior-predictive spread of L_in
results["a3"]["noise_scaled_radiance"] = float(np.sqrt(v_rho) * L_OUT_TRUE / to_radiances(x_bank)[:, 0].std())
print(f"sd of F from the 300 nearest of {N_BANK}: with (rho, a) {sd_ratio:.3f}; with (L_in, L_out) {sd_raw:.3f}; reference {ref['sd'][0]:.3f}")
print(f"spread of rho among the accepted simulations, in noise standard deviations: with (rho, a) {spread_ratio:.2f}; with (L_in, L_out) {spread_raw:.2f}")
print(f"noise of L_in - d L_out relative to the spread of L_in over the prior: {100 * results['a3']['noise_scaled_radiance']:.2f} %")

# %% [markdown]
# **Stop and explain.**
# - Halving $\varepsilon$ divides the acceptance rate by four. Why four, and what would it be with ten summaries?
# - For $\varepsilon > 0$, ABC samples exactly from the posterior of *some* model. Which one?
# - Why do the two radiances, which contain the same information as $(\rho, a)$, give a far worse answer at the same cost?

# %% [markdown] solution
# **Answers.** The accepted region is a disc in the space of the summaries, and its area goes as $\varepsilon^2$. With $k$ summaries the volume goes as $\varepsilon^k$: halving the tolerance costs a factor of $2^k$, about a thousand for ten summaries. This is why ABC needs few, well-chosen summaries, and why it stops being practical beyond a handful of them.
#
# Accepting when $\lVert x - x_o\rVert \le \varepsilon$ is the same as observing $x_o = x + \xi$ with $\xi$ uniform on the disc, and conditioning exactly. ABC is exact for a model whose observations carry an additional error of size $\varepsilon$ (Wilkinson 2013). The posterior is therefore too wide, by the amount the formula predicts: the tolerance adds to the noise in quadrature. Read the other way round, a tolerance is a crude discrepancy term: it tells the inference not to trust the simulator below the scale $\varepsilon$.
#
# In $(L_\text{in}, L_\text{out})$ the fluorescence sits in the combination $L_\text{in} - d\,L_\text{out}$. Its noise is 0.7 % of the spread of $L_\text{in}$ over the prior, so a disc in scaled radiances that holds 300 simulations is several noise widths across in the one direction that matters: the accepted simulations spread over 1.65 noise standard deviations of $\rho$, and the posterior of $F$ is nearly twice too wide. In $(\rho, a)$ the noise is about a tenth of the prior-predictive spread in both coordinates, the same 300 simulations spread over 0.32 noise standard deviations, and the answer is close to the reference (0.139 against 0.131). The summaries were chosen with the physics of Weeks 1.6 and 1.7: form the ratio in which the common mode cancels and the informative direction becomes a coordinate. A neural estimator faces the same conditioning problem, less visibly.

# %% [markdown]
# ## A4. Simulation-based calibration, from scratch
#
# SBC tests an inference *algorithm* against the simulator it was built for:
#
# 1. draw $\theta^\ast$ from the prior and $x^\ast$ from the simulator;
# 2. draw $L$ posterior samples $\theta_1, \dots, \theta_L$ given $x^\ast$ with the algorithm under test;
# 3. record the rank of $\theta^\ast$ among them, $R = \#\{l : \theta_l < \theta^\ast\}$.
#
# If the algorithm samples from the true posterior, $R$ is uniform on $\{0, \dots, L\}$ (the derivation of this week). Write `sbc_ranks` and `rank_uniformity` (a chi-square test on `n_bins` equal bins of the ranks).
#
# Algorithms under test, each with $L = 99$ samples per replicate:
#
# - the grid posterior of A2, sampled by inverting the distribution function of each marginal (this also tests your `log_likelihood`);
# - ABC that keeps the 99 nearest of a bank, for banks of 3 000, 30 000 and 300 000 simulations;
# - a "posterior" that ignores the data and returns draws from the prior.
#
# The test is run with 1 000 replicates. To see what a smaller run would have concluded, it is repeated on each fifth of them: five runs of 200 replicates.

# %%
N_SBC = 1000
rng_sbc = np.random.default_rng(264)
theta_sbc = sample_prior(N_SBC, rng_sbc)
x_sbc = simulate(theta_sbc, rng_sbc)


def sbc_ranks(theta_true, post_samples):
    """Rank of each true value among its posterior samples. theta_true: (N,), post_samples: (N, L)."""
    # >>> SOLUTION
    return (post_samples < theta_true[:, None]).sum(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def rank_uniformity(ranks, L, n_bins=10):
    """Counts per bin, and the p-value of a chi-square test of uniformity of ranks in {0, ..., L}."""
    # >>> SOLUTION
    counts = np.bincount(ranks * n_bins // (L + 1), minlength=n_bins)
    expected = len(ranks) / n_bins
    chi2 = ((counts - expected) ** 2 / expected).sum()
    return counts, float(stats.chi2.sf(chi2, n_bins - 1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def central_fraction(ranks, L, level=0.5):
    """Share of the ranks in the central `level` of their range: the coverage of the central credible interval."""
    lo, hi = (1 - level) / 2 * (L + 1), (1 + level) / 2 * (L + 1)
    return float(np.mean((ranks >= lo) & (ranks < hi)))


F_COARSE, R_COARSE = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 401), np.linspace(PRIOR_LO[1], PRIOR_HI[1], 251)
FF_COARSE, RR_COARSE = np.meshgrid(F_COARSE, R_COARSE, indexing="ij")


def grid_samples(x_obs, n, rng):
    """n draws of F and n draws of r from the grid posterior, for each row of x_obs: shape (N, n, 2).

    Each marginal is sampled by inverting its distribution function; SBC of single parameters needs no more.
    """
    out = np.empty((len(x_obs), n, 2))
    for i, x in enumerate(x_obs):
        ll = log_likelihood(x, FF_COARSE, RR_COARSE)
        p = np.exp(ll - ll.max())
        for j, (grid, marginal) in enumerate(((F_COARSE, p.sum(axis=1)), (R_COARSE, p.sum(axis=0)))):
            cdf = (np.cumsum(marginal) - 0.5 * marginal) / marginal.sum()
            out[i, :, j] = np.interp(rng.random(n), cdf, grid)
    return out


def abc_nearest(x_obs, n_bank, k):
    """ABC with a quantile tolerance: for each row of x_obs, the k nearest of the first n_bank simulations."""
    dist, idx = cKDTree(x_bank[:n_bank] / SCALE).query(x_obs / SCALE, k=k)
    return theta_bank[:n_bank][idx], dist[:, -1]


L_ABC, N_SMALL = 99, 200
algorithms = {"grid": (grid_samples(x_sbc, L_ABC, rng_sbc), None)}
for n_bank in (3_000, 30_000, 300_000):
    algorithms[str(n_bank)] = abc_nearest(x_sbc, n_bank, L_ABC)
algorithms["prior"] = (sample_prior(N_SBC * L_ABC, rng_sbc).reshape(N_SBC, L_ABC, 2), None)
LABELS = {"grid": "grid posterior", "3000": "ABC, bank 3000", "30000": "ABC, bank 30000", "300000": "ABC, bank 300000",
          "prior": "the prior, data ignored"}

results["a4"] = {}
fig, ax = plt.subplots(1, 5, figsize=(15, 2.6), sharey=True)
print(f"{'algorithm':>24s} {'median eps':>11s} {'rejected, 200':>14s} {'p (F), 1000':>12s} {'p (r), 1000':>12s} {'central 50 %, F':>16s} {'mean sd F':>10s}")
for a_, (key, (post, radius)) in zip(ax, algorithms.items()):
    ranks_F, ranks_r = sbc_ranks(theta_sbc[:, 0], post[:, :, 0]), sbc_ranks(theta_sbc[:, 1], post[:, :, 1])
    counts, p_F = rank_uniformity(ranks_F, L_ABC)
    p_small = [rank_uniformity(ranks_F[i:i + N_SMALL], L_ABC)[1] for i in range(0, N_SBC, N_SMALL)]
    row = dict(p_F=p_F, p_F_small=p_small, rejected_small=int(np.sum(np.array(p_small) < 0.05)), p_r=rank_uniformity(ranks_r, L_ABC)[1],
               central_F=central_fraction(ranks_F, L_ABC), mean_sd_F=float(post[:, :, 0].std(axis=1).mean()), counts=counts.tolist())
    if radius is not None:
        row["eps"] = float(np.median(radius))
    results["a4"][key] = row
    eps_text = f"{row['eps']:.3f}" if "eps" in row else "-"
    small_text = f"{row['rejected_small']} of {len(p_small)}"
    print(f"{LABELS[key]:>24s} {eps_text:>11s} {small_text:>14s} {p_F:12.2g} {row['p_r']:12.2g} {row['central_F']:16.3f} {row['mean_sd_F']:10.3f}")
    a_.bar(np.arange(10), counts); a_.axhline(N_SBC / 10, color="k", lw=0.6); a_.set_title(LABELS[key]); a_.set_xlabel("rank of F, decile")
ax[0].set_ylabel("count"); plt.tight_layout(); plt.show()
se50 = 0.5 / np.sqrt(N_SBC)
results["a4"]["se_central"] = float(se50)
print(f"'rejected, 200': runs of {N_SMALL} replicates, out of {N_SBC // N_SMALL}, in which the chi-square test of the ranks of F gives p < 0.05")
print(f"standard error of a central-50 % share with {N_SBC} replicates: {se50:.3f}; with {N_SMALL}: {0.5 / np.sqrt(N_SMALL):.3f}")

# %% [markdown]
# **Stop and explain.**
# - What shape does the histogram of the smallest bank have, and what does the shape say about its posteriors?
# - The middle bank is wrong too (its tolerance equals the noise). How often did a run of 200 replicates see it, and why not always?
# - The prior passes. What does that say about what SBC certifies?

# %% [markdown] solution
# **Answers.** The smallest bank gives a hump: the true value sits too often in the middle of the samples, so the samples are spread too widely. With 99 neighbours out of 3 000 the tolerance is three to four times the noise, and the ABC posterior is twice as wide as the grid posterior (0.26 against 0.13); a central 50 % interval that is twice too wide contains the truth 82 % of the time, as observed. Too narrow a posterior would give a U, a biased one a slope. The grid posterior and the largest bank pass, with central shares within one or two standard errors of 50 %.
#
# The middle bank over-disperses by 15 %. Its central 50 % interval should then cover $2\Phi(1.15 \times 0.674) - 1 = 56\,\%$, and it does (0.565). With 200 replicates the standard error of that share is 3.5 points, the fault is a two-standard-error effect, and the chi-square test rejects in two of the five runs. With 1 000 replicates the standard error is 1.6 points and the test rejects ($p \approx 10^{-5}$). One small run also rejects the grid posterior, which is exact: among the fifteen small runs of the three correct algorithms, 0.75 false alarms are expected at the 5 % level. SBC has a resolution, set by the number of replicates, and it measures an average over the prior, not the quality of any single posterior. "SBC passed" is incomplete without the number of replicates.
#
# The prior passes exactly, by the same theorem: if $\theta^\ast$ and the samples are all drawn from the prior, they are exchangeable. Uniform ranks certify that the algorithm's posteriors are *consistent with the joint distribution of the simulator*, on average. They say nothing about how informative the posteriors are (compare the last column: 1.15 against 0.13), and the real world never enters the test.

# %% [markdown]
# ## Part B — Neural posterior estimation with `sbi`
#
# ## B1. Train once, infer everywhere
#
# Neural posterior estimation (NPE) fits a conditional density $q_\phi(\theta \mid x)$ to simulated pairs by minimising $-\log q_\phi(\theta \mid x)$ averaged over the joint distribution of the simulator. After training, a posterior for any $x$ costs one pass through the network: the inference is **amortised**.
#
# The calls, for the installed version of `sbi` (0.28):
#
# ```python
# from sbi.inference import NPE
# from sbi.neural_nets import posterior_nn
# from sbi.utils import BoxUniform
#
# prior = BoxUniform(low=..., high=...)                       # float32 tensors
# trainer = NPE(prior=prior, density_estimator=posterior_nn("nsf", hidden_features=40, num_transforms=2),
#               tracker=quiet_tracker(), show_progress_bars=False)
# trainer.append_simulations(theta, x)
# trainer.train(training_batch_size=500, learning_rate=2e-3, max_num_epochs=20, stop_after_epochs=1000)
# trainer.train(training_batch_size=500, learning_rate=2e-4, max_num_epochs=40, stop_after_epochs=1000,
#               resume_training=True)                         # twenty more epochs at a tenth of the step
# posterior = trainer.build_posterior()
# posterior.sample((n,), x=x_o, show_progress_bars=False)              # one observation: (n, 2)
# posterior.sample_batched((L,), x=xs, show_progress_bars=False)       # many observations: (L, N, 2)
# ```
#
# Write `train_npe`. The density estimator is a neural spline flow, small on purpose: the whole notebook has to run in minutes on one CPU thread. `stop_after_epochs=1000` switches early stopping off, so that every run trains for the same 40 epochs; `sbi` still returns the weights of the epoch with the best validation loss. Train on 24 000 simulations and compare the posterior at $x_o$ with the reference and with ABC.

# %%
from sbi.diagnostics import check_sbc, run_sbc
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform
from sbi.utils.tracking import TensorBoardTracker
from torch.utils.tensorboard import SummaryWriter

f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
PRIOR_T = BoxUniform(low=f32(PRIOR_LO), high=f32(PRIOR_HI))
N_TRAIN = 24_000
LOG_DIR = tempfile.mkdtemp(prefix="sbi-logs-")


def quiet_tracker():
    """Send the training curves of `sbi` to a temporary folder instead of the week's folder."""
    return TensorBoardTracker(SummaryWriter(LOG_DIR))


def train_npe(theta, x, seed):
    """Train NPE on the pairs (theta, x) and return the sbi posterior object."""
    torch.manual_seed(seed)
    # >>> SOLUTION
    trainer = NPE(prior=PRIOR_T, density_estimator=posterior_nn("nsf", hidden_features=40, num_transforms=2),
                  tracker=quiet_tracker(), show_progress_bars=False)
    trainer.append_simulations(f32(theta), f32(x))
    trainer.train(training_batch_size=500, learning_rate=2e-3, max_num_epochs=20, stop_after_epochs=1000)
    trainer.train(training_batch_size=500, learning_rate=2e-4, max_num_epochs=40, stop_after_epochs=1000, resume_training=True)
    return trainer.build_posterior()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def npe_samples(posterior, x, n):
    """Posterior samples for one observation, shape (n, 2), or for many, shape (N, n, 2)."""
    x = np.asarray(x)
    if x.ndim == 1:
        return posterior.sample((n,), x=f32(x), show_progress_bars=False).numpy().astype(float)
    return posterior.sample_batched((n,), x=f32(x), show_progress_bars=False).numpy().astype(float).transpose(1, 0, 2)


t0 = time.process_time()
theta_train = theta_bank[:N_TRAIN]
npe_nominal = train_npe(theta_train, x_bank[:N_TRAIN], seed=1)
print(f"trained on {N_TRAIN} simulations in {time.process_time() - t0:.0f} s of CPU time")
torch.manual_seed(11)
s_o = npe_samples(npe_nominal, x_o, 5000)
abc_o = abc_reject(x_o, theta_bank, x_bank, SCALE, 0.05)
results["b1"] = dict(n_train=N_TRAIN, mean=s_o.mean(axis=0).tolist(), sd=s_o.std(axis=0).tolist(), sd_ratio_F=float(s_o[:, 0].std() / ref["sd"][0]),
                     corr=float(np.corrcoef(s_o.T)[0, 1]), abc_mean=abc_o.mean(axis=0).tolist(), abc_sd=abc_o.std(axis=0).tolist(),
                     abc_n=int(len(abc_o)))
print(f"{'':>24s} {'F':>16s} {'r':>20s}")
print(f"{'reference (grid)':>24s} {ref['mean'][0]:8.3f} +- {ref['sd'][0]:.3f} {ref['mean'][1]:10.4f} +- {ref['sd'][1]:.4f}")
print(f"{'ABC, eps 0.05 (' + str(len(abc_o)) + ')':>24s} {abc_o[:, 0].mean():8.3f} +- {abc_o[:, 0].std():.3f} {abc_o[:, 1].mean():10.4f} +- {abc_o[:, 1].std():.4f}")
print(f"{'NPE (' + str(N_TRAIN) + ' simulations)':>24s} {s_o[:, 0].mean():8.3f} +- {s_o[:, 0].std():.3f} {s_o[:, 1].mean():10.4f} +- {s_o[:, 1].std():.4f}")

# %% [markdown]
# ## B2. SBC and expected coverage of the neural posterior
#
# Because the posterior is amortised, SBC is cheap: 1 000 posteriors in one call. Use your own `sbc_ranks` with $L = 199$ samples on the replicates of A4, then the library's `run_sbc` and `check_sbc` on the same replicates, and read off the coverage of the central 50 % and 90 % intervals.

# %%
L_NPE = 199
torch.manual_seed(12)
# >>> SOLUTION
post_sbc = npe_samples(npe_nominal, x_sbc, L_NPE)                       # (N_SBC, L, 2)
ranks_npe = np.column_stack([sbc_ranks(theta_sbc[:, j], post_sbc[:, :, j]) for j in range(2)])
# === STUB
#| post_sbc = ...    # TODO: posterior samples for all SBC replicates, shape (N_SBC, L_NPE, 2)
#| ranks_npe = ...   # TODO: ranks of F and of r, shape (N_SBC, 2)
# <<< END
torch.manual_seed(2)
ranks_lib, dap = run_sbc(f32(theta_sbc), f32(x_sbc), npe_nominal, num_posterior_samples=L_NPE, show_progress_bar=False)
checks = check_sbc(ranks_lib, f32(theta_sbc), dap, num_posterior_samples=L_NPE)
z = (post_sbc.mean(axis=1) - theta_sbc) / post_sbc.std(axis=1)
results["b2"] = dict(
    p_F=rank_uniformity(ranks_npe[:, 0], L_NPE)[1], p_r=rank_uniformity(ranks_npe[:, 1], L_NPE)[1],
    se50=float(0.5 / np.sqrt(N_SBC)), se90=float(np.sqrt(0.09 / N_SBC)),
    counts_F=rank_uniformity(ranks_npe[:, 0], L_NPE)[0].tolist(),
    cover50=[central_fraction(ranks_npe[:, j], L_NPE, 0.5) for j in range(2)],
    cover90=[central_fraction(ranks_npe[:, j], L_NPE, 0.9) for j in range(2)],
    z_mean=z.mean(axis=0).tolist(), z_sd=z.std(axis=0).tolist(), se_z_mean=float(1 / np.sqrt(N_SBC)),
    mean_sd_F=float(post_sbc[:, :, 0].std(axis=1).mean()),
    ks_lib=[float(v) for v in checks["ks_pvals"]], c2st_dap=[float(v) for v in checks["c2st_dap"]])
b2 = results["b2"]
print(f"chi-square p-values of the ranks: F {b2['p_F']:.2f}, r {b2['p_r']:.2f}   (library, Kolmogorov-Smirnov: {b2['ks_lib'][0]:.2f}, {b2['ks_lib'][1]:.2f})")
print(f"coverage of the central 50 % interval: F {b2['cover50'][0]:.3f}, r {b2['cover50'][1]:.3f}")
print(f"coverage of the central 90 % interval: F {b2['cover90'][0]:.3f}, r {b2['cover90'][1]:.3f}")
print(f"standard errors of those shares with {N_SBC} replicates: {b2['se50']:.3f} and {b2['se90']:.3f}")
print(f"z = (posterior mean - truth) / posterior sd:  mean F {b2['z_mean'][0]:+.3f}, r {b2['z_mean'][1]:+.3f} (standard error {b2['se_z_mean']:.3f});"
      f"  sd F {b2['z_sd'][0]:.2f}, r {b2['z_sd'][1]:.2f};  mean posterior sd of F {b2['mean_sd_F']:.3f}")
print(f"library check that the data-averaged posterior equals the prior (0.5 is ideal): {b2['c2st_dap'][0]:.2f}, {b2['c2st_dap'][1]:.2f}")

# %% [markdown]
# **Stop and explain.** The neural posterior of $F$ at $x_o$ is 5 % wider than the reference, and SBC passes. Is that a contradiction? What would you do before trusting a single neural posterior on an observation that matters?

# %% [markdown] solution
# **Answer.** No. SBC is an average over the prior predictive with the resolution of 1 000 replicates: one to two points of coverage, and 0.03 posterior standard deviations in the mean of $z$. A posterior that is a few per cent too narrow in one place and too wide in another passes. It bounds the *typical* miscalibration. A network trained for twenty seconds has local errors of this size, and they differ from one training seed to the next. For one observation that matters: compare with a local check that does not rely on the network, such as ABC or importance weights around $x_o$ when the likelihood or a cheap simulator allows, repeat the training with another seed or an ensemble and look at the spread, and train on more simulations until the answer stops moving. Here the reference is available and the comparison is direct. In general none of these checks says anything about the simulator itself. That is the next part.

# %% [markdown]
# ## B3. A simulator that is wrong
#
# The network now meets data that the nominal simulator did not produce. Three "realities", all with the same truth $F = 1.5$, $r = 0.40$:
#
# - the in-band filter sits 20 pm to the red of its nominal centre (Week 1.7);
# - the camera flies 30 m above the canopy, and the simulator has no path (Week 1.8);
# - both.
#
# For each, simulate 300 observations and pass them through the nominal network. Before running, predict the two biases from the sensitivities of Weeks 1.7 and 1.8: $\delta F = \delta d\,(L_\text{out} - F)/(1 - d)$ for the filter, and $\delta F = \delta L_\text{in}/(1 - d)$ with $\delta L_\text{in} = -(1 - t_r)\,r\,d\,E_\text{out}/\pi - (1 - t_F)\,F$ for the path. Report the mean of the posterior means, the mean posterior standard deviation, and the share of central 90 % intervals that contain $F = 1.5$. Two checks are reported alongside: the SBC p-value of this network, and whether the observations look unusual to the simulator (the distance to the 10th nearest simulated $x$ in the bank, compared with its 99th percentile over simulated observations).

# %%
N_REAL = 300
SHIFT_PM, HEIGHT_M = 20.0, 30.0
T_R, T_F = path_terms(HEIGHT_M)
REALITIES = {
    "nominal": dict(d=D0),
    "filter +20 pm": dict(d=depth_for_shift(SHIFT_PM)),
    "path 30 m": dict(d=D0, t_r=T_R, t_F=T_F),
    "both": dict(d=depth_for_shift(SHIFT_PM), t_r=T_R, t_F=T_F),
}
print(f"band depth with the shifted filter: {depth_for_shift(SHIFT_PM):.5f} ({100 * (depth_for_shift(SHIFT_PM) / D0 - 1):+.2f} %);"
      f" path of {HEIGHT_M:.0f} m: 1 - t_r = {1 - T_R:.4f}, 1 - t_F = {1 - T_F:.4f}")
tree_bank = cKDTree(x_bank / SCALE)
nn_threshold = float(np.quantile(tree_bank.query(x_sbc / SCALE, k=10)[0][:, -1], 0.99))


def coverage_of_truth(samples_F, truth, level=0.9):
    """Share of central credible intervals that contain the truth. samples_F: (N, L)."""
    # >>> SOLUTION
    lo, hi = np.quantile(samples_F, [(1 - level) / 2, (1 + level) / 2], axis=1)
    return float(np.mean((lo <= truth) & (truth <= hi)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


rng_real = np.random.default_rng(263)
torch.manual_seed(13)
theta_real = np.tile(THETA_TRUE, (N_REAL, 1))
x_real = {name: simulate(theta_real, rng_real, **kw) for name, kw in REALITIES.items()}
results["b3"] = dict(d_shift=float(depth_for_shift(SHIFT_PM)), t_r=float(T_R), t_F=float(T_F), sbc_p_F=results["b2"]["p_F"], realities={})
print(f"\n{'reality':>14s} {'mean F':>8s} {'sd':>7s} {'bias / sd':>10s} {'coverage 90 %':>14s} {'flagged unusual':>16s} {'SBC p':>7s}")
for name, xr in x_real.items():
    post = npe_samples(npe_nominal, xr, L_NPE)[:, :, 0]
    row = dict(mean=float(post.mean()), sd=float(post.std(axis=1).mean()), coverage90=coverage_of_truth(post, THETA_TRUE[0]),
               flagged=float(np.mean(tree_bank.query(xr / SCALE, k=10)[0][:, -1] > nn_threshold)))
    row["bias_in_sd"] = (row["mean"] - THETA_TRUE[0]) / row["sd"]
    results["b3"]["realities"][name] = row
    print(f"{name:>14s} {row['mean']:8.3f} {row['sd']:7.3f} {row['bias_in_sd']:+10.1f} {row['coverage90']:14.2f} {row['flagged']:16.2f} {results['b2']['p_F']:7.2f}")
# >>> SOLUTION
predicted_bias = (depth_for_shift(SHIFT_PM) - D0) * (L_OUT_TRUE - THETA_TRUE[0]) / (1 - D0)
dL_in = -(1 - T_R) * THETA_TRUE[1] * D0 * E_OUT / np.pi - (1 - T_F) * THETA_TRUE[0]
predicted_bias_path = dL_in / (1 - D0)
# === STUB
#| predicted_bias = ...        # TODO: the bias of F that the shifted band depth causes, from the sensitivity of Week 1.7
#| predicted_bias_path = ...   # TODO: the bias of F that the missing path causes
# <<< END
results["b3"]["predicted_bias_shift"] = float(predicted_bias)
results["b3"]["predicted_bias_path"] = float(predicted_bias_path)
observed = {k: results["b3"]["realities"][k]["mean"] - results["b3"]["realities"]["nominal"]["mean"] for k in ("filter +20 pm", "path 30 m", "both")}
results["b3"]["observed_shift"] = {k: float(v) for k, v in observed.items()}
print(f"shift of the posterior mean against the nominal row: filter {observed['filter +20 pm']:+.3f} (predicted {predicted_bias:+.3f}),"
      f" path {observed['path 30 m']:+.3f} (predicted {predicted_bias_path:+.3f}), both {observed['both']:+.3f} (sum of the predictions {predicted_bias + predicted_bias_path:+.3f})")

# %% [markdown]
# **Stop and explain.**
# - The last column is the same in every row. Why can it not be otherwise?
# - Why does no check on the observation itself flag the shifted filter?
# - In the last row the two errors have opposite signs and partly cancel. What is that worth?

# %% [markdown] solution
# **Answers.** SBC draws its "truths" from the prior and its "data" from the simulator. It tests whether the network inverts the simulator. No flight datum enters the computation, so nothing about the flight can change its result. A perfect SBC is a statement about software.
#
# The model has two parameters and the observation two numbers. Every observation in the range of the simulator is reproduced exactly by some $(F, r)$: the same $\rho$ is produced by a smaller $d$ with more fluorescence and by a larger $d$ with less. A true band depth that exceeds the simulator's by $\delta d$ is absorbed as $\delta F = \delta d\,(L_\text{out} - F)/(1 - d)$, the sensitivity of Week 1.7 with the sign of an error in the truth: $+0.77$ predicted, $+0.75$ found. The posterior has the same width as before and sits somewhere else. There are no residuals to look at, and none of the 300 observations is unusual for the simulator. The discrepancy is not identifiable from the target alone. It would show only where it pushes the data outside what the simulator can produce at all, for instance a true band depth so far below the simulator's that $F$ would have to be negative; Part C meets that case.
#
# Nothing. The filter adds 0.75 and the path removes 0.26; the sum, $+0.48$, is still 3.5 posterior standard deviations, and the 90 % interval covers 3 % of the time. Even where two such terms cancelled completely, the cancellation would hold at one height, one filter and one sun angle, and the stated uncertainty would be wrong while the value was close. An error budget cannot contain "two unmodelled effects of opposite sign".

# %% [markdown]
# ## B4. A discrepancy term, and an anchor
#
# **Repair 1: put the doubt into the simulator.** The filter centre is known to $\pm 20$ pm (an assumed tolerance). Draw a shift $\delta\lambda \sim \mathcal N(0, 20^2)$ pm inside every run, as one more latent variable, and train a second network. This is the Kennedy–O'Hagan idea in simulation form: reality = simulator + a discrepancy with a prior.
#
# **Repair 2: measure the discrepancy.** A non-fluorescent reference seen through the same filter and the same path gives $\rho_\text{ref} = d\,t_r$ directly, because its $F$ is known to be zero (Week 1.7). Add $\rho_\text{ref}$, from 250 pixel-frames, as a third summary and train a third network.
#
# Write `simulate_with_discrepancy`. Before running, predict the posterior standard deviation of $F$ for repair 1 from the floor $\lvert\partial F/\partial d\rvert\,\tau_d$, with $\tau_d$ the standard deviation of the band depth that the tolerance implies. The model with the discrepancy term still has a posterior that a grid can compute (three dimensions: $F$, $r$ and the shift); `grid_posterior_with_discrepancy` does it and serves as the reference for the second network.

# %%
TAU_PM = 20.0
N_REF, R_REF = 250, 0.50
SHIFT_GRID = np.linspace(-120.0, 120.0, 49)
D_GRID = np.array([depth_for_shift(s) for s in SHIFT_GRID])
TAU_D = float((depth_for_shift(TAU_PM) - depth_for_shift(-TAU_PM)) / 2)


def simulate_reference(d, rng, t_r=1.0, n_pix=N_REF):
    """Signal ratio of a non-fluorescent reference of reflectance R_REF, for each band depth in `d`."""
    d = np.atleast_1d(d)
    L_out = np.full(len(d), R_REF * E_OUT / np.pi)
    S_in = CAM.expose((d * t_r * L_out)[:, None], T_EXP, rng, (len(d), n_pix)).mean(axis=1) - CAM.dark
    S_out = CAM.expose(L_out[:, None], T_EXP, rng, (len(d), n_pix)).mean(axis=1) - CAM.dark
    return S_in / S_out


def simulate_with_discrepancy(theta, rng, with_reference):
    """The simulator with an uncertain filter centre; optionally with the reference's ratio as a third summary."""
    # >>> SOLUTION
    d = np.interp(TAU_PM * rng.standard_normal(len(theta)), SHIFT_GRID, D_GRID)
    x = simulate(theta, rng, d=d)
    return np.column_stack([x, simulate_reference(d, rng)]) if with_reference else x
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


# >>> SOLUTION
floor = (L_OUT_TRUE - THETA_TRUE[0]) / (1 - D0) * TAU_D
predicted_sd_delta = float(np.hypot(ref["sd"][0], floor))
# === STUB
#| floor = ...                # TODO: |dF/dd| times TAU_D
#| predicted_sd_delta = ...   # TODO: floor and the reference posterior's sd, in quadrature
# <<< END
print(f"tolerance of {TAU_PM:.0f} pm -> tau_d = {TAU_D:.5f} ({100 * TAU_D / D0:.2f} % of d); floor of u(F) = {floor:.3f}; predicted sd {predicted_sd_delta:.3f}")


def grid_posterior_with_discrepancy(x, n_shift=81):
    """Posterior mean and sd of F under the simulator with an uncertain filter centre, by summing over a grid of shifts."""
    log_terms = []
    for shift in np.linspace(-4 * TAU_PM, 4 * TAU_PM, n_shift):
        rho, a, v_r, v_a, c = moments(FF_COARSE, RR_COARSE, d=np.interp(shift, SHIFT_GRID, D_GRID))
        det = v_r * v_a - c**2
        dr, da = x[0] - rho, x[1] - a
        log_terms.append(-0.5 * (v_a * dr**2 - 2 * c * dr * da + v_r * da**2) / det - 0.5 * np.log(det) - 0.5 * (shift / TAU_PM) ** 2)
    log_terms = np.array(log_terms)
    p_F = np.exp(log_terms - log_terms.max()).sum(axis=(0, 2))
    p_F /= p_F.sum()
    mean = float((F_COARSE * p_F).sum())
    return mean, float(np.sqrt(((F_COARSE - mean) ** 2 * p_F).sum()))


ref_delta = grid_posterior_with_discrepancy(x_o)
print(f"reference posterior of F at x_o under the simulator with the discrepancy term: {ref_delta[0]:.3f} +- {ref_delta[1]:.3f}")

t0 = time.process_time()
rng_delta = np.random.default_rng(265)
x_train_delta = simulate_with_discrepancy(theta_train, rng_delta, with_reference=True)
npe_delta = train_npe(theta_train, x_train_delta[:, :2], seed=2)
npe_anchor = train_npe(theta_train, x_train_delta, seed=3)
print(f"two more networks trained in {time.process_time() - t0:.0f} s of CPU time")

x_o_ref = simulate_reference(D0, np.random.default_rng(2))[0]
torch.manual_seed(14)
sd_at_xo = dict(nominal=float(s_o[:, 0].std()), discrepancy=float(npe_samples(npe_delta, x_o, 5000)[:, 0].std()),
                anchored=float(npe_samples(npe_anchor, np.append(x_o, x_o_ref), 5000)[:, 0].std()))
results["b4"] = dict(tau_d=TAU_D, floor=float(floor), predicted_sd_delta=predicted_sd_delta, reference_delta=list(ref_delta),
                     u_ref_rel=float(simulate_reference(np.full(4000, D0), np.random.default_rng(3)).std() / D0),
                     anchored_path_factor=float((T_F - D0 * T_R) / (1 - D0 * T_R)),
                     sd_at_xo=sd_at_xo, table={})
print(f"posterior sd of F at x_o: nominal {sd_at_xo['nominal']:.3f}, with discrepancy {sd_at_xo['discrepancy']:.3f}, anchored {sd_at_xo['anchored']:.3f}")
print(f"relative noise of the reference's ratio from {N_REF} pixel-frames: {100 * results['b4']['u_ref_rel']:.3f} %")

# %% [markdown]
# Now the three networks on the realities of B3, and on a fourth in which the filter is 60 pm off: three standard deviations of the tolerance that the discrepancy prior assumed.

# %%
REALITIES_B4 = dict(REALITIES)
del REALITIES_B4["both"]
REALITIES_B4["filter +60 pm"] = dict(d=depth_for_shift(60.0))
print(f"{'':>14s} | {'nominal':^22s} | {'with discrepancy':^22s} | {'anchored':^22s}")
print(f"{'reality':>14s} | {'mean':>6s} {'sd':>6s} {'cover':>7s} | {'mean':>6s} {'sd':>6s} {'cover':>7s} | {'mean':>6s} {'sd':>6s} {'cover':>7s}")
for name, kw in REALITIES_B4.items():
    xr = x_real[name] if name in x_real else simulate(theta_real, rng_delta, **kw)
    x_ref = simulate_reference(np.full(N_REAL, kw["d"]), rng_delta, t_r=kw.get("t_r", 1.0))
    row = {}
    for label, net, xin in (("nominal", npe_nominal, xr), ("discrepancy", npe_delta, xr), ("anchored", npe_anchor, np.column_stack([xr, x_ref]))):
        post = npe_samples(net, xin, L_NPE)[:, :, 0]
        row[label] = dict(mean=float(post.mean()), sd=float(post.std(axis=1).mean()), coverage90=coverage_of_truth(post, THETA_TRUE[0]))
    results["b4"]["table"][name] = row
    print(f"{name:>14s} | " + " | ".join(f"{row[k]['mean']:6.2f} {row[k]['sd']:6.3f} {row[k]['coverage90']:7.2f}" for k in ("nominal", "discrepancy", "anchored")))

# SBC of the two new networks, each against its own simulator
theta_s = sample_prior(N_SBC, rng_delta)
x_s = simulate_with_discrepancy(theta_s, rng_delta, with_reference=True)
results["b4"]["sbc_p_F"] = {}
for label, net, xin in (("discrepancy", npe_delta, x_s[:, :2]), ("anchored", npe_anchor, x_s)):
    post = npe_samples(net, xin, L_NPE)
    results["b4"]["sbc_p_F"][label] = rank_uniformity(sbc_ranks(theta_s[:, 0], post[:, :, 0]), L_NPE)[1]
    results["b4"][f"cover90_sbc_{label}"] = central_fraction(sbc_ranks(theta_s[:, 0], post[:, :, 0]), L_NPE, 0.9)
print(f"SBC p-values for F, each network against its own simulator: with discrepancy {results['b4']['sbc_p_F']['discrepancy']:.2f},"
      f" anchored {results['b4']['sbc_p_F']['anchored']:.2f}")
print(f"coverage of the 90 % interval when the shift is drawn from its prior: with discrepancy {results['b4']['cover90_sbc_discrepancy']:.3f},"
      f" anchored {results['b4']['cover90_sbc_anchored']:.3f}")

# %% [markdown]
# **Stop and explain.**
# - The network with the discrepancy term has a posterior five times wider than the nominal one. Could more pixels narrow it?
# - Its 90 % interval covers 100 % of the time in the first rows, 0 % in the last, and 91 % in the SBC line. Which coverage is that, in the language of Week 1.9?
# - What did the reference change, and what does it still not measure?

# %% [markdown] solution
# **Answers.** No. More pixels shrink the noise term, 0.13, and leave the floor $\lvert\partial F/\partial d\rvert\,\tau_d = 0.75$ untouched, because the target's data cannot tell a larger band depth from more fluorescence. The posterior of $F$ is the prior of the discrepancy, mapped through the sensitivity: 0.76 predicted, 0.71 on the grid (the prior $F \ge 0$ cuts the lower tail), 0.70 from the network. That is the identifiability problem of Kennedy and O'Hagan's model: what the data cannot separate, the priors decide. The wide posterior is honest and nearly useless: it says that a filter known to 20 pm does not support a fluorescence retrieval from the target alone.
#
# It is coverage averaged over the prior, here the prior of the discrepancy. For shifts drawn from $\mathcal N(0, 20^2)$ pm the intervals cover 91 % (nominal 90 %, standard error one point). For one fixed instrument the coverage is whatever its shift implies: 100 % if the shift is well inside the tolerance, 0 % if the tolerance was optimistic. A discrepancy prior is a model too, and the 60 pm row shows what happens when it is wrong.
#
# The reference measures the band depth at the sensor, $d\,t_r$, through the same filter and path, so the discrepancy is no longer a prior but a datum with its own noise (250 pixel-frames: 0.035 % of $d$). The posterior returns to the nominal width, and the truth is inside the 90 % interval in 83 to 86 % of the cases in every row, including the shift that the prior had called a three-sigma event. Two things are left. The shortfall against 90 % is there in the nominal row as well: at this truth the network sits 0.02 low, a local error of a small network which the average over the prior does not resolve (its SBC passes, with 89 % coverage). And the reference does not measure $t_F$: on the 30 m path the fluorescence loses 1.2 %, and a retrieval anchored on $d\,t_r$ returns $F\,(t_F - d\,t_r)/(1 - d\,t_r) = 0.98\,F$, a bias of 0.03 that is far inside the noise here (Week 1.8). The anchor also rests on its own assumptions: non-fluorescent, same reflectance in both bands, same pixels, same illumination and path as the target.

# %% [markdown]
# ## Part C — The discrepancy between simulator and flight, on your reference
#
# **Own data, about 1 h.** If your flight contains frames of a non-fluorescent target, list them under `reference:` in the manifest (`uqcourse/data/README.md`). Without own data the stand-in provides a wide-field flight in which the filters shift with the angle of incidence, so that the band depth differs across the frame, and a pass over a grey reference.
#
# **C1. The discrepancy, measured where $F$ is known.** In blocks of $5 \times 5$ pixels:
#
# 1. the simulator's band depth $d_\text{sim}$: the ratio of the irradiances in the manifest if it lists them, otherwise the teaching model at your band centres (an assumption to replace);
# 2. the depth seen on the reference, $d_\text{ref} = (S_\text{in}/S_\text{out})(c_\text{in}/c_\text{out})$, with its standard uncertainty from the scatter between frames, pooled over blocks (with a single reference frame there is no such scatter: the function returns `nan`, and the chi-squares below are undefined);
# 3. the relative discrepancy $\delta = d_\text{ref}/d_\text{sim} - 1$, and two reduced chi-squares: against "no discrepancy" and against "one constant discrepancy".

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
BLOCK = 5
ref_frames = data.load_reference_frames()
own = dict(standin=data.using_standin(), has_reference=bool(ref_frames), block=BLOCK)


def block_mean(frames, block=BLOCK):
    """Mean over non-overlapping blocks of each frame: (n, ny, nx) -> (n, ny // block, nx // block)."""
    n, ny, nx = frames.shape
    by, bx = ny // block, nx // block
    y0, x0 = (ny - by * block) // 2, (nx - bx * block) // 2
    return frames[:, y0:y0 + by * block, x0:x0 + bx * block].reshape(n, by, block, bx, block).mean(axis=(2, 4))


def depth_on_reference(S_in, S_out, coef_ratio):
    """Band depth seen on a non-fluorescent reference per block, and its pooled relative standard uncertainty.

    S_in, S_out: dark-corrected block means per frame, (n_frames, by, bx). coef_ratio: c_in / c_out.
    """
    # >>> SOLUTION
    m_in, m_out = S_in.mean(axis=0), S_out.mean(axis=0)
    if len(S_in) < 2:                              # one frame: no scatter between frames to estimate the noise from
        return m_in / m_out * coef_ratio, float("nan")
    rel_var = S_in.var(axis=0, ddof=1) / len(S_in) / m_in**2 + S_out.var(axis=0, ddof=1) / len(S_out) / m_out**2
    return m_in / m_out * coef_ratio, float(np.sqrt(rel_var.mean()))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


if ref_frames:
    manifest = data.load_manifest()
    entry = next(f for f in manifest["flights"] if f["name"] == ref_frames["flight"])
    levels = data.load_calibration(manifest)
    top = {lv.camera: lv for lv in levels if lv.level == levels[-1].level}
    dark = {cam: top[cam].dark_level() for cam in ("in", "out")}
    coef = {cam: top[cam].radiance_ref / (top[cam].roi_means().mean() - dark[cam]) for cam in ("in", "out")}
    u_cal = float(top["in"].u_rel_radiance_ref) if np.isfinite(top["in"].u_rel_radiance_ref) else 0.0
    if entry.get("irradiance"):
        d_sim, e_out_flight, d_source = entry["irradiance"]["E_in"] / entry["irradiance"]["E_out"], float(entry["irradiance"]["E_out"]), "manifest"
    else:                                          # assumption: the teaching model of the band at the manifest's band centres
        cams = manifest["cameras"]
        d_sim = spectra.band_depth(WL, E_SPEC, cams["in"]["band_centre_nm"], cams["out"]["band_centre_nm"], cams["in"]["band_fwhm_nm"])
        e_out_flight, d_source = E_OUT, "teaching model"
    roi = ref_frames["roi"]
    S_ref = {cam: block_mean(ref_frames["frames"][cam][(slice(None),) + roi].astype(float) - dark[cam]) for cam in ("in", "out")}
    d_ref, u_rel_d = depth_on_reference(S_ref["in"], S_ref["out"], coef["in"] / coef["out"])
    # >>> SOLUTION
    delta = d_ref / d_sim - 1
    chi2_zero = float(np.mean((delta / u_rel_d) ** 2))
    chi2_const = float(np.sum(((delta - delta.mean()) / u_rel_d) ** 2) / (delta.size - 1))
    # === STUB
    #| delta = ...        # TODO: relative discrepancy per block
    #| chi2_zero = ...    # TODO: reduced chi-square of "delta = 0 everywhere"
    #| chi2_const = ...   # TODO: reduced chi-square of "delta is one constant"
    # <<< END
    cy, cx = delta.shape[0] // 2, delta.shape[1] // 2
    own.update(d_sim=float(d_sim), d_source=d_source, n_ref_frames=int(S_ref["in"].shape[0]), n_blocks=int(delta.size),
               delta_centre=float(delta[cy - 1:cy + 1, cx - 1:cx + 1].mean()), delta_min=float(delta.min()), delta_max=float(delta.max()),
               delta_rms=float(np.sqrt(np.mean(delta**2))), u_delta=u_rel_d, chi2_zero=chi2_zero, chi2_const=chi2_const)
    print(f"simulator's band depth {d_sim:.4f} (from the {d_source}); {own['n_ref_frames']} reference frames, {delta.size} blocks")
    print(f"discrepancy: {100 * own['delta_centre']:+.2f} % at the centre, from {100 * delta.min():+.2f} % to {100 * delta.max():+.2f} %;"
          f" noise of one block {100 * u_rel_d:.3f} %")
    print(f"reduced chi-square: against no discrepancy {chi2_zero:.0f}; against a constant discrepancy {chi2_const:.0f}")
    plt.figure(figsize=(4.5, 3)); plt.imshow(100 * delta); plt.colorbar(label="discrepancy of the band depth (%)"); plt.title("reference against simulator"); plt.show()
else:
    print("no reference frames in the manifest: Part C needs a target of known fluorescence. See the pointers at the end.")

# %% [markdown]
# **C2. What the discrepancy does to the flight, and what the anchor repairs.** Retrieve $F$ per block from the flight frames twice: with the simulator's depth, and with the depth measured on the reference. The standard uncertainty combines the noise (scatter between frames, pooled), the noise of the reference through $\partial F/\partial d$, and the common calibration error. With the stand-in the truth is known.

# %%
def retrieve(L_in, L_out, d):
    return (L_in - d * L_out) / (1 - d)


if ref_frames:
    flight = data.load_flight_frames(ref_frames["flight"])
    L = {cam: coef[cam] * block_mean(flight[cam][(slice(None),) + roi].astype(float) - dark[cam]) for cam in ("in", "out")}
    n_fl = L["in"].shape[0]
    F_nom_frames, F_anc_frames = retrieve(L["in"], L["out"], d_sim), retrieve(L["in"], L["out"], d_ref)
    F_nom, F_anc = F_nom_frames.mean(axis=0), F_anc_frames.mean(axis=0)
    u_noise = float(np.sqrt(F_anc_frames.var(axis=0, ddof=1).mean() / n_fl)) if n_fl > 1 else float("nan")
    # >>> SOLUTION
    dF_dd = (F_anc - L["out"].mean(axis=0)) / (1 - d_ref)
    u_anc = np.sqrt(u_noise**2 + (dF_dd * d_ref * u_rel_d) ** 2 + (u_cal * F_anc) ** 2)
    u_nom = np.sqrt(u_noise**2 + (u_cal * F_nom) ** 2)
    # === STUB
    #| dF_dd = ...   # TODO: sensitivity of F to the band depth, per block
    #| u_anc = ...   # TODO: noise, reference noise through dF_dd, and common calibration error, in quadrature
    #| u_nom = ...   # TODO: what the nominal simulator would state: noise and common calibration error
    # <<< END
    impossible = F_nom + 2 * u_nom < 0
    own.update(n_flight_frames=int(n_fl), u_noise=u_noise, u_anchored=float(np.median(u_anc)), u_nominal=float(np.median(u_nom)),
               F_nominal_median=float(np.median(F_nom)), F_anchored_median=float(np.median(F_anc)),
               share_impossible=float(impossible.mean()), shift_rms=float(np.sqrt(np.mean((F_nom - F_anc) ** 2))))
    print(f"{n_fl} flight frames; standard uncertainty per block: stated by the nominal simulator {own['u_nominal']:.3f}, anchored {own['u_anchored']:.3f}")
    print(f"median F: nominal {own['F_nominal_median']:+.2f}, anchored {own['F_anchored_median']:+.2f}; rms difference {own['shift_rms']:.2f}")
    print(f"blocks the nominal simulator cannot explain at all (F significantly negative): {100 * own['share_impossible']:.0f} %")
    truth_path = data.data_root() / ref_frames["flight"] / "truth_fluorescence.npy"
    if truth_path.exists():
        F_true = block_mean(np.load(truth_path)[roi][None])[0]
        z_nom, z_anc = (F_nom - F_true) / u_nom, (F_anc - F_true) / u_anc
        silent = ~impossible & (np.abs(z_nom) > 2)
        own.update(bias_nominal=float(np.mean(F_nom - F_true)), bias_anchored=float(np.mean(F_anc - F_true)),
                   rmse_nominal=float(np.sqrt(np.mean((F_nom - F_true) ** 2))), rmse_anchored=float(np.sqrt(np.mean((F_anc - F_true) ** 2))),
                   coverage90_nominal=float(np.mean(np.abs(z_nom) < 1.645)), coverage90_anchored=float(np.mean(np.abs(z_anc) < 1.645)),
                   z_sd_anchored=float(z_anc.std()), share_silent=float(silent.mean()))
        print(f"against the truth of the stand-in:  rmse  nominal {own['rmse_nominal']:.2f}, anchored {own['rmse_anchored']:.3f};"
              f"  coverage of 90 % intervals  nominal {own['coverage90_nominal']:.2f}, anchored {own['coverage90_anchored']:.2f}")
        print(f"blocks where the nominal result is not significantly negative and yet wrong by more than two of its standard uncertainties: {100 * own['share_silent']:.0f} %")

# %% [markdown]
# **C3. The amortised posterior on the flight (stand-in only).** The network of B1 was trained on a simulator that is close to the stand-in's cameras, exposure and irradiance, with blocks of 25 pixels in one frame. It knows one band depth, $d_\text{sim}$. The reference maps each block of the flight into that world. The map has to leave the fluorescence unchanged: from $F = L_\text{out}(\rho - d)/(1 - d)$,
#
# $$\rho' = d_\text{sim} + (\rho - d_\text{ref})\,\frac{1 - d_\text{sim}}{1 - d_\text{ref}} .$$
#
# (Rescaling the ratio, $\rho\,d_\text{sim}/d_\text{ref}$, would be wrong: it rescales the fluorescence term of $\rho$ as well as the reflected one.) One pass of the network then gives a posterior for every block of the first flight frame. For your own data this step needs a simulator of *your* camera, trained over *your* range of signals; it is skipped.

# %%
if ref_frames and own["standin"]:
    S1 = {cam: block_mean(flight[cam][(slice(None),) + roi].astype(float)[:1] - dark[cam])[0] for cam in ("in", "out")}
    rho_mapped = d_sim + ((S1["in"] / S1["out"]) * (coef["in"] / coef["out"]) - d_ref) * (1 - d_sim) / (1 - d_ref)
    torch.manual_seed(15)
    a_obs = np.pi * coef["out"] * S1["out"] / e_out_flight
    x_blocks = np.column_stack([rho_mapped.ravel(), a_obs.ravel()])
    inside = np.all((x_blocks > x_bank.min(axis=0)) & (x_blocks < x_bank.max(axis=0)), axis=1)      # never extrapolate a network
    post_blocks = npe_samples(npe_nominal, x_blocks[inside], L_NPE)[:, :, 0]
    own["npe"] = dict(n_blocks=int(inside.sum()), share_inside=float(inside.mean()), mean_sd=float(post_blocks.std(axis=1).mean()),
                      coverage90=float(np.mean([coverage_of_truth(post_blocks[i:i + 1], t) for i, t in enumerate(F_true.ravel()[inside])])),
                      rmse=float(np.sqrt(np.mean((post_blocks.mean(axis=1) - F_true.ravel()[inside]) ** 2))),
                      closed_form_sd=float(np.sqrt(n_fl * u_noise**2 + (u_cal * 1.5) ** 2)))
    print(f"{own['npe']['n_blocks']} blocks inside the range of the training simulations ({100 * own['npe']['share_inside']:.0f} %)")
    print(f"neural posterior after mapping with the reference: mean sd {own['npe']['mean_sd']:.3f} (closed form for one frame {own['npe']['closed_form_sd']:.3f}),"
          f" rmse {own['npe']['rmse']:.3f}, coverage of 90 % intervals {own['npe']['coverage90']:.2f}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Is your discrepancy consistent with zero, with a constant, or structured across the frame? What physical effect has that structure?
# - Which of the reference's assumptions (non-fluorescent, spectrally flat between the two bands, same pixels, same illumination and path) can you verify for your target, and how?
# - List what your simulator of the instrument leaves out. For each item: would the reference reveal it, or would it be absorbed into $F$ without trace?
# - What in your campaign plays the role of a *second* anchor, with known non-zero $F$ or at another radiance level?

# %% [markdown] solution
# **Pointers.** In the stand-in the discrepancy is close to zero on the optical axis and reaches several per cent in the corners: the filters shift with the angle of incidence (Week 1.7), which a simulator with one band depth does not contain. It is far from constant, so a single correction factor would not do; the anchor has to be a map, or the simulator has to contain the angle. Over most of the frame the nominal retrieval is so negative that no fluorescence could explain it, and a check of the data against the simulator's range would flag it. In a ring around the centre it gives values that no such check would reject, with a small stated uncertainty, and they are wrong by more than two of those uncertainties. Nothing but the reference shows it.
#
# A reference with $F = 0$ anchors the additive part of the discrepancy in $F$, the part with the large gain. It does not anchor a scale error of $F$ ($t_F$, the fluorescence spectrum across the filter, the absolute calibration): that needs a target of known non-zero fluorescence, such as an active light source or a second instrument over the same canopy, which is the subject of Week 2.14. Effects that differ between target and reference (reflectance slope, shade, a different height or time) remain discrepancies of the anchor itself and belong in the budget as Type B terms.

# %% [markdown]
# ## Save the results

# %%
print(f"CPU time of this notebook: {time.process_time() - T_START:.0f} s")
save_results(results)
