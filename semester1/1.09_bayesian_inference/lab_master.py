# %% [markdown]
# # Lab 1.9 — Bayesian inference on a calibration line
#
# **Practice, 4.5 h.** Part A: a conjugate update for the band depth; Bayesian linear regression from scratch; what a credible interval promises and what it does not; misspecification; the evidence and Occam's razor. Part B: the Bayesian calibration line of your own cameras.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.9` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results

rng = np.random.default_rng(19)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Warm-up: prior and data for the band depth
#
# A model of the atmosphere gives the band depth as $d \sim \mathcal N(0.400, 0.004^2)$: good to 1 %. A reference panel gives a measurement $y$ of $d$ with standard uncertainty $s$.
#
# Implement the normal–normal update and answer: with a per-pixel-frame uncertainty of 0.556 % of $d$ (Week 1.7), how many pixel-frames of the panel are needed before the posterior uncertainty meets the requirement of 0.147 %? And how much does the prior help at that point?

# %%
def normal_update(m0, s0, y, s):
    """Posterior mean and standard deviation for a normal prior N(m0, s0^2) and one observation y with sd s."""
    # >>> SOLUTION
    prec = 1 / s0**2 + 1 / s**2
    return (m0 / s0**2 + y / s**2) / prec, prec**-0.5
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

M0, S0, D_TRUE = 0.400, 0.004, 0.4032
S_ONE = 0.00556 * D_TRUE                      # one pixel-frame
results["a1"] = {}
print(f"{'pixel-frames':>13s} {'data alone %':>13s} {'posterior %':>12s} {'weight of prior':>16s}")
for n in (1, 4, 15, 100):
    s_n = S_ONE / np.sqrt(n)
    y = D_TRUE + s_n * rng.standard_normal()
    m, s_post = normal_update(M0, S0, y, s_n)
    w_prior = (1 / S0**2) / (1 / S0**2 + 1 / s_n**2)
    results["a1"][str(n)] = dict(s_data=float(s_n / D_TRUE), s_post=float(s_post / D_TRUE), w_prior=float(w_prior))
    print(f"{n:13d} {100 * s_n / D_TRUE:13.3f} {100 * s_post / D_TRUE:12.3f} {w_prior:16.3f}")
# >>> SOLUTION
n_needed = int(np.ceil((1 / (0.00147 * D_TRUE) ** 2 - 1 / S0**2) * S_ONE**2))
# === STUB
#| n_needed = ...   # TODO: smallest n for which the posterior sd is below 0.147 % of d
# <<< END
results["a1"]["n_needed"] = n_needed
print(f"pixel-frames needed with the prior: {n_needed}; without it: {int(np.ceil((0.556 / 0.147) ** 2))}")

# %% [markdown]
# ## A2. Bayesian linear regression from scratch
#
# Calibration of one camera: signal $S = \alpha + \beta L + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma^2)$ with known $\sigma$. Prior $\mathbf w = (\alpha, \beta) \sim \mathcal N(\mathbf m_0, V_0)$. The notes derive
#
# $$V_N = \big(V_0^{-1} + X^\top \Sigma^{-1} X\big)^{-1}, \qquad \mathbf m_N = V_N\big(V_0^{-1}\mathbf m_0 + X^\top \Sigma^{-1}\mathbf y\big),$$
#
# with $\Sigma = \mathrm{diag}(\sigma_i^2)$, and the predictive $S_\ast \sim \mathcal N(\mathbf x_\ast^\top \mathbf m_N,\ \sigma^2 + \mathbf x_\ast^\top V_N \mathbf x_\ast)$.
#
# Implement the posterior (accept a scalar or a vector `sigma`) and the predictive. Then, for four levels:
# 1. the posterior of offset and gain, and their correlation;
# 2. the same after centring $L$ on its mean: what happens to the correlation, and what does the "offset" now mean?

# %%
def blr_posterior(X, y, sigma, m0, V0):
    """Posterior mean and covariance of the weights; sigma is a scalar or one value per observation."""
    # >>> SOLUTION
    w = 1 / (np.broadcast_to(np.asarray(sigma, float), y.shape) ** 2)
    V0_inv = np.linalg.inv(V0)
    VN = np.linalg.inv(V0_inv + (X.T * w) @ X)
    return VN @ (V0_inv @ m0 + X.T @ (w * y)), VN
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def blr_predict(x_new, mN, VN, sigma):
    """Predictive mean and standard deviation at the rows of x_new."""
    # >>> SOLUTION
    x_new = np.atleast_2d(x_new)
    return x_new @ mN, np.sqrt(sigma**2 + np.einsum("ij,jk,ik->i", x_new, VN, x_new))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def design(L):
    return np.column_stack([np.ones_like(L), L])

ALPHA, BETA, SIGMA = 20.0, 306.0, 30.0                 # truth: a small offset error, gain 2 % above the design value
LEVELS = np.array([60.0, 90.0, 120.0, 150.0])
M_PRIOR, V_PRIOR = np.array([0.0, 300.0]), np.diag([50.0**2, 30.0**2])
y4 = ALPHA + BETA * LEVELS + SIGMA * rng.standard_normal(4)

mN, VN = blr_posterior(design(LEVELS), y4, SIGMA, M_PRIOR, V_PRIOR)
sd = np.sqrt(np.diag(VN))
corr = VN[0, 1] / sd[0] / sd[1]
mC, VC = blr_posterior(design(LEVELS - LEVELS.mean()), y4, SIGMA, np.array([300.0 * LEVELS.mean(), 300.0]),
                       np.diag([50.0**2 + (30.0 * LEVELS.mean()) ** 2, 30.0**2]))
corr_c = VC[0, 1] / np.sqrt(VC[0, 0] * VC[1, 1])
results["a2"] = dict(m=mN.tolist(), sd=sd.tolist(), corr=float(corr), corr_centred=float(corr_c), sd_centred=np.sqrt(np.diag(VC)).tolist())
print(f"offset {mN[0]:7.1f} +- {sd[0]:.1f} DN   gain {mN[1]:.3f} +- {sd[1]:.3f} DN per unit   correlation {corr:+.3f}")
print(f"centred: signal at the mean level {mC[0]:.1f} +- {np.sqrt(VC[0, 0]):.1f} DN, gain +- {np.sqrt(VC[1, 1]):.3f}, correlation {corr_c:+.3f}")

# %% [markdown]
# **Using the line backwards.** In flight the camera reads $S_\ast = 30\,620$ DN (single value, same noise). The radiance is $L = (S_\ast - \alpha)/\beta$. Sample the posterior and compute the relative uncertainty of $L$ due to the calibration alone (no noise on $S_\ast$): once with the full posterior, once with the correlation between offset and gain set to zero.

# %%
S_STAR = 30_620.0
# >>> SOLUTION
w_full = rng.multivariate_normal(mN, VN, 200_000)
w_indep = rng.multivariate_normal(mN, np.diag(np.diag(VN)), 200_000)
L_full = (S_STAR - w_full[:, 0]) / w_full[:, 1]
L_indep = (S_STAR - w_indep[:, 0]) / w_indep[:, 1]
# === STUB
#| L_full = ...    # TODO: samples of L from the full posterior of (alpha, beta)
#| L_indep = ...   # TODO: the same with the off-diagonal element of VN set to zero
# <<< END
results["a2"].update(u_L_full=float(L_full.std() / L_full.mean()), u_L_indep=float(L_indep.std() / L_indep.mean()))
print(f"relative uncertainty of the radiance from the calibration: {100 * results['a2']['u_L_full']:.3f} % with the correlation,"
      f" {100 * results['a2']['u_L_indep']:.3f} % without")

# %% [markdown]
# **Stop and explain.** Offset and gain are almost perfectly anti-correlated. Why? Why does ignoring that overstate the uncertainty of the radiance more than three-fold here, and where would it *under*state it?

# %% [markdown] solution
# **Answer.** The data pin down the line where the data are: near the mean level, the fitted signal is known to $\sigma/\sqrt n$. A steeper line must have a lower intercept to still pass through that point, so the two parameters move together along a narrow ridge. At a radiance inside the calibrated range, the errors of offset and gain largely cancel; treating them as independent adds them in quadrature instead. Far outside the range (extrapolating to a dark target, say) the two contributions no longer cancel, and a calculation that used only the gain's uncertainty would be too optimistic. The covariance matrix is part of the calibration result; a calibration reported as "gain ± and offset ±" has lost it.

# %% [markdown]
# ## A3. What a credible interval promises
#
# A 95 % credible interval contains the parameter with probability 0.95 **given the data and the prior**. Two different repeated-sampling questions can be asked of it:
#
# - **fixed truth**: the gain is 301; the experiment is repeated with new noise. How often does the interval contain 301?
# - **truth drawn from the prior**: each repetition first draws a gain from the prior, then data.
#
# Compare a weak prior on the gain, $\mathcal N(300, 30^2)$, with a strong one from a data sheet, $\mathcal N(300, 0.5^2)$, for $n = 4, 16, 64, 256$ levels spread over the same range. The offset has a wide prior here, $\mathcal N(0, 500^2)$, so that only the prior on the gain is at work. Implement the coverage simulation.

# %%
OFFSET_SD_A3 = 500.0      # a wide prior on the offset, so that only the prior on the gain matters here

def coverage_of_gain(n, prior_sd_gain, beta_true=None, reps=4000):
    """Coverage of the central 95 % credible interval for the gain.

    beta_true=None draws the gain from the prior in every repetition; otherwise it is fixed.
    """
    # >>> SOLUTION
    L = np.linspace(60.0, 150.0, n)
    X = design(L)
    V0 = np.diag([OFFSET_SD_A3**2, prior_sd_gain**2])
    V0_inv = np.linalg.inv(V0)
    VN = np.linalg.inv(V0_inv + X.T @ X / SIGMA**2)
    betas = 300.0 + prior_sd_gain * rng.standard_normal(reps) if beta_true is None else np.full(reps, beta_true)
    alphas = OFFSET_SD_A3 * rng.standard_normal(reps) if beta_true is None else np.full(reps, ALPHA)
    Y = alphas[:, None] + betas[:, None] * L[None, :] + SIGMA * rng.standard_normal((reps, n))
    M = (V0_inv @ np.array([0.0, 300.0]))[None, :] + Y @ X / SIGMA**2
    m_gain = (M @ VN)[:, 1]
    return float(np.mean(np.abs(m_gain - betas) < 1.959964 * np.sqrt(VN[1, 1])))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a3"] = {}
print(f"{'n':>4s} {'weak, fixed':>12s} {'strong, fixed':>14s} {'strong, from prior':>19s}")
for n in (4, 16, 64, 256):
    row = dict(weak_fixed=coverage_of_gain(n, 30.0, 301.0), strong_fixed=coverage_of_gain(n, 0.5, 301.0),
               strong_prior=coverage_of_gain(n, 0.5, None))
    results["a3"][str(n)] = row
    print(f"{n:4d} {row['weak_fixed']:12.3f} {row['strong_fixed']:14.3f} {row['strong_prior']:19.3f}")

# %% [markdown]
# **Stop and explain.** The strong prior gives 95 % coverage in one column and far less in another, with the same intervals. Which column answers which question? What does the column for fixed truth converge to, and what is that result called?

# %% [markdown] solution
# **Answer.** "From the prior" asks: over all the cameras this prior describes, how often is the interval right? The answer is 95 % by construction, for any $n$: that is what Bayesian calibration means. "Fixed" asks about one particular camera whose gain is two prior standard deviations from the prior mean: for it, the posterior is pulled towards 300 and the interval misses too often. Nobody knows in advance which camera they have, so both statements are true at once. As $n$ grows the likelihood overwhelms any fixed prior, the posterior approaches a normal distribution centred on the maximum-likelihood estimate with the sampling covariance, and the fixed-truth coverage tends to 95 %: the Bernstein–von Mises theorem. With a weak prior that regime is reached at $n = 4$.

# %% [markdown]
# ## A4. When the model is wrong
#
# Bernstein–von Mises assumes the model contains the truth. Two ways to break it:
#
# 1. **Wrong noise level.** The analyst assumes $\sigma = 30$ DN; the true noise is 60 DN.
# 2. **Wrong mean.** The response is compressed, $S = \alpha + \beta L\,(1 - 0.02\,L/150)$, and a straight line is fitted. The quantity wanted is the small-signal gain $\beta$.
#
# For each, with the weak prior, compute for $n = 4, 64, 1024$: the posterior standard deviation of the gain, the actual standard deviation of the posterior mean over repetitions, the bias, and the coverage of $\beta = 306$.

# %%
def misspecified(n, true_sigma=SIGMA, compression=0.0, reps=3000):
    """Return (posterior sd of gain, sampling sd of posterior mean, bias, coverage of BETA)."""
    # >>> SOLUTION
    L = np.linspace(60.0, 150.0, n)
    X = design(L)
    V0_inv = np.linalg.inv(V_PRIOR)
    VN = np.linalg.inv(V0_inv + X.T @ X / SIGMA**2)           # the analyst's sigma
    mean = ALPHA + BETA * L * (1 - compression * L / 150.0)
    Y = mean[None, :] + true_sigma * rng.standard_normal((reps, n))
    m_gain = (((V0_inv @ M_PRIOR)[None, :] + Y @ X / SIGMA**2) @ VN)[:, 1]
    post_sd = float(np.sqrt(VN[1, 1]))
    return post_sd, float(m_gain.std()), float(m_gain.mean() - BETA), float(np.mean(np.abs(m_gain - BETA) < 1.959964 * post_sd))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a4"] = {"noise": {}, "mean": {}}
for label, kwargs in (("noise", dict(true_sigma=60.0)), ("mean", dict(compression=0.02))):
    print(f"\nwrong {label}:   n   posterior sd   sampling sd      bias   coverage")
    for n in (4, 64, 1024):
        post_sd, samp_sd, bias, cov = misspecified(n, **kwargs)
        results["a4"][label][str(n)] = dict(post_sd=post_sd, samp_sd=samp_sd, bias=bias, coverage=cov)
        print(f"            {n:5d} {post_sd:14.4f} {samp_sd:13.4f} {bias:9.3f} {cov:10.3f}")

# %% [markdown]
# **Stop and explain.** In which of the two cases does more data help, and in which does it make the answer worse? What does the posterior converge to when the mean is wrong?

# %% [markdown] solution
# **Answer.** With the wrong noise level the posterior is centred correctly but is too narrow by the ratio of assumed to true noise, here a factor of two, for every $n$: coverage stays near 67 %. More data does not repair it, but the residuals reveal it (their scatter is twice the assumed $\sigma$), and estimating $\sigma$ fixes it. With the wrong mean, the posterior concentrates, with shrinking width, on the straight line closest to the curved truth in the Kullback–Leibler sense: the "pseudo-true" parameter, whose slope is about 3 % below the small-signal gain. The bias stays and the interval shrinks around it, so coverage falls to zero. More data makes the statement more confident and no less wrong. A posterior describes uncertainty within the model; it carries no allowance for the model being wrong.

# %% [markdown]
# ## A5. The evidence and Occam's razor
#
# The marginal likelihood of a linear-Gaussian model is available in closed form: $\mathbf y \sim \mathcal N\big(X\mathbf m_0,\ \sigma^2 I + XV_0X^\top\big)$.
#
# The data now come from a camera with a **mild** compression of 0.4 % at the top level. Candidate models are polynomials in $u = L/150$, with priors: constant term $\mathcal N(0, 50^2)$, linear term $\mathcal N(45\,000, 5000^2)$, higher terms $\mathcal N(0, 2000^2)$.
#
# 1. Implement the log evidence.
# 2. For $n = 4$ and $n = 400$ levels, generate 40 data sets each and compare the straight line with the quadratic: the mean log Bayes factor, and how often each wins. For the first data set of each $n$, print the log evidence of degrees 0 to 4.
# 3. Evidence maximisation: for the straight line and 40 levels generated **without** compression, compute the log evidence on a grid of assumed $\sigma$ and find its maximum.

# %%
def log_evidence(X, y, sigma, m0, V0):
    # >>> SOLUTION
    cov = sigma**2 * np.eye(len(y)) + X @ V0 @ X.T
    return float(stats.multivariate_normal(X @ m0, cov).logpdf(y))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def poly_model(L, degree):
    u = L / 150.0
    X = np.column_stack([u**k for k in range(degree + 1)])
    m0 = np.array([0.0, 45_000.0, 0.0, 0.0, 0.0])[: degree + 1]
    sd0 = np.array([50.0, 5000.0, 2000.0, 2000.0, 2000.0])[: degree + 1]
    return X, m0, np.diag(sd0**2)

def evidence_of_degree(L, y, degree):
    X, m0, V0 = poly_model(L, degree)
    return log_evidence(X, y, SIGMA, m0, V0)

MILD = 0.004
results["a5"] = {}
for n in (4, 400):
    L = np.linspace(60.0, 150.0, n)
    log_bf = []
    for k in range(40):
        y = ALPHA + BETA * L * (1 - MILD * L / 150.0) + SIGMA * rng.standard_normal(n)
        if k == 0:
            first = [evidence_of_degree(L, y, deg) for deg in range(5)]
        # >>> SOLUTION
        log_bf.append(evidence_of_degree(L, y, 2) - evidence_of_degree(L, y, 1))
        # === STUB
        #| log_bf.append(...)   # TODO: log evidence of the quadratic minus that of the line
        # <<< END
    log_bf = np.array(log_bf)
    results["a5"][str(n)] = dict(mean_log_bf=float(log_bf.mean()), quadratic_wins=float(np.mean(log_bf > 0)), first=first)
    print(f"n = {n:3d}: first data set, log evidence by degree {np.round(first, 1)}")
    print(f"         quadratic against line over 40 data sets: mean log Bayes factor {log_bf.mean():+.2f}, quadratic wins {np.mean(log_bf > 0):.0%}")

L40 = np.linspace(60.0, 150.0, 40)
y40 = ALPHA + BETA * L40 + SIGMA * rng.standard_normal(40)
X1, m1, V1 = poly_model(L40, 1)
# >>> SOLUTION
sigmas = np.linspace(15, 60, 91)
curve = np.array([log_evidence(X1, y40, s, m1, V1) for s in sigmas])
sigma_hat = float(sigmas[np.argmax(curve)])
# === STUB
#| sigmas = np.linspace(15, 60, 91)
#| curve = ...       # TODO: log evidence for each assumed sigma
#| sigma_hat = ...   # TODO: the sigma that maximises it
# <<< END
resid = y40 - X1 @ np.linalg.lstsq(X1, y40, rcond=None)[0]
results["a5"]["sigma_hat"] = sigma_hat
results["a5"]["sigma_residual"] = float(np.sqrt(resid @ resid / (40 - 2)))
print(f"sigma that maximises the evidence: {sigma_hat:.1f} DN; from the residuals with n - 2: {results['a5']['sigma_residual']:.1f} DN; truth {SIGMA:.0f}")
plt.figure(figsize=(5, 3)); plt.plot(sigmas, curve); plt.axvline(SIGMA, color="k", lw=0.6)
plt.xlabel("assumed sigma (DN)"); plt.ylabel("log evidence"); plt.show()

# %% [markdown]
# **Stop and explain.** The quadratic model contains the straight line as a special case and always fits at least as well. Why does the evidence prefer the line for four levels? And why does the maximum-evidence $\sigma$ agree with the residual estimate that divides by $n - 2$, not by $n$?

# %% [markdown] solution
# **Answer.** The evidence is the probability the model assigned to the data before seeing them. A model with an extra coefficient of prior width 2000 DN spreads its predictions over a large family of curves, most of them far from any plausible data, so each particular data set receives less probability. It wins only if the improvement in fit outweighs that dilution (the Occam factor: roughly the ratio of posterior to prior width of the extra coefficient). With four levels the curvature is far below the noise and does not pay; with four hundred it does. Two cautions: the result depends on the prior width of the extra terms, which is why vague priors must not be used for model comparison; and the evidence compares the models offered, all of which may be wrong.
#
# The evidence integrates over the coefficients instead of fixing them at their best values. Two directions of the data space are used up by fitting offset and gain, and the marginal likelihood knows it: maximising it over $\sigma$ gives the residual sum of squares divided by $n$ minus the number of well-determined parameters. Maximum likelihood with the coefficients plugged in divides by $n$ and is biased low.

# %% [markdown]
# ## Part B — The Bayesian calibration line of your cameras
#
# **Own data, about 1 h.** For each camera, regress the dark-corrected signal on the reference radiance over your calibration levels.
#
# - **Noise model.** Per level, $\sigma_i^2$ = (scatter of the frame means)$^2/n_\text{frames}$ + $(\beta_0 L_i\,u_\text{indep})^2$. The second term is the part of the reference's error that differs from level to level, which Week 1.6 showed cannot be estimated from three levels; `U_INDEP` below is an **assumption** to replace with your own figure. The common part of the reference's error is not in this model at all: it rescales the gain, whatever the fit says.
# - **Prior.** Offset $\mathcal N(0, 5^2)$ DN (dark subtraction is trusted to a few DN); gain within 10 % of the ratio estimate.
#
# Report the posterior of offset and gain, their correlation, and the probability that the offset exceeds 2 DN in magnitude.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
U_INDEP = 0.002
levels = data.load_calibration()
own = dict(standin=data.using_standin(), u_indep=U_INDEP, cameras={})
for cam in sorted({lv.camera for lv in levels}):
    lv_cam = [lv for lv in levels if lv.camera == cam]
    L = np.array([lv.radiance_ref for lv in lv_cam])
    S = np.array([lv.roi_means().mean() - lv.dark_level() for lv in lv_cam])
    s_frames = np.array([lv.roi_means().std(ddof=1) / np.sqrt(len(lv.roi_means())) for lv in lv_cam])
    beta0 = float(np.sum(S) / np.sum(L))
    # >>> SOLUTION
    sig = np.sqrt(s_frames**2 + (beta0 * L * U_INDEP) ** 2)
    m, V = blr_posterior(design(L), S, sig, np.array([0.0, beta0]), np.diag([5.0**2, (0.1 * beta0) ** 2]))
    sd_ = np.sqrt(np.diag(V))
    p_offset = float(stats.norm.sf(2.0, m[0], sd_[0]) + stats.norm.cdf(-2.0, m[0], sd_[0]))
    # === STUB
    #| sig = ...        # TODO: per-level standard deviation from the noise model above
    #| m, V = ...       # TODO: posterior with the stated prior
    #| sd_ = ...        # TODO: posterior standard deviations
    #| p_offset = ...   # TODO: posterior probability that |offset| > 2 DN
    # <<< END
    own["cameras"][cam] = dict(n_levels=len(L), offset=float(m[0]), sd_offset=float(sd_[0]), gain=float(m[1]), sd_gain=float(sd_[1]),
                               corr=float(V[0, 1] / sd_[0] / sd_[1]), p_offset_gt_2=p_offset, rel_sd_gain=float(sd_[1] / m[1]),
                               prior_to_posterior_offset=float(5.0 / sd_[0]))
    print(f"camera {cam}: offset {m[0]:+.2f} +- {sd_[0]:.2f} DN, gain {m[1]:.3f} +- {sd_[1]:.3f} ({100 * sd_[1] / m[1]:.3f} %),"
          f" correlation {V[0, 1] / sd_[0] / sd_[1]:+.3f}, P(|offset| > 2 DN) = {p_offset:.2f}")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - By what factor did the data narrow the prior of the offset? If the factor is near 1, the statement about the offset is your prior, not a measurement.
# - Change `U_INDEP` by a factor of 3 in each direction. Which conclusions survive?
# - What would you need to measure to replace the assumption by data?

# %% [markdown] solution
# **Pointers.** With three levels between 40 % and 100 % of full signal and a reference that scatters by 0.2 % from level to level, the offset is known no better after the calibration than before: the posterior width is close to the prior's 5 DN, and the probability of a relevant offset mostly restates the prior. The gain is determined to a fraction of a percent relative to the reference, and that figure scales almost directly with `U_INDEP`. What replaces the assumption: more levels, in particular low ones (which give leverage on the offset); repeated sessions (Week 1.10 treats them as a hierarchy); and a dark-target measurement that pins the offset directly.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
