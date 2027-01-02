# %% [markdown]
# # Lab 1.12 — Decisions under retrieval uncertainty
#
# **Practice, 4.5 h.** Part A (about 4 h): Bayes estimators as minimisers of expected loss; an abstention rule; an exposure setting chosen by expected loss, by CVaR and by minimax; the value of one more look at the reference panel; a small Markov decision process for the flight. Part B (about 30 min, optional): the abstention rule applied per pixel to a flight.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=1.12` marks it.
#
# Every cost in this lab (the price of abstaining, of a saturated pixel, of a re-flown line) is an **illustrative** number, and so are the distributions of the brightness and of the drift rate. Decision theory does not supply them; you do. The lab shows how the decision follows once they are stated, and how it moves when they change. All data in Part A are simulated from the teaching models of `uqcourse.simulator`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene, fld

rng = np.random.default_rng(112)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. A point estimate is a decision
#
# A shaded pixel: the retrieval returned $0.5 \pm 1.0$, and fluorescence cannot be negative. With a flat prior on $F \ge 0$ the posterior is the normal distribution $\mathcal N(0.5, 1.0^2)$ truncated at zero: skewed to the right.
#
# Which single number should be reported? That depends on what an error costs. Implement the three losses for an estimate $a$ and a true value $f$,
#
# - quadratic $(a - f)^2$,
# - absolute $|a - f|$,
# - pinball at level $\tau$: $(f - a)\,\big(\tau - \mathbb 1\{f < a\}\big)$, which charges $\tau$ per unit of underestimate and $1 - \tau$ per unit of overestimate,
#
# and a function that finds the estimate minimising the posterior expected loss over samples. Compare the three minimisers with the posterior mean, median and 0.9 quantile.

# %%
MU1, S1 = 0.5, 1.0
posterior = stats.truncnorm(-MU1 / S1, np.inf, loc=MU1, scale=S1)
f_samples = posterior.rvs(200_000, random_state=rng)

def quadratic(a, f):
    # >>> SOLUTION
    return (a - f) ** 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def absolute(a, f):
    # >>> SOLUTION
    return np.abs(a - f)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pinball(a, f, tau):
    # >>> SOLUTION
    return (f - a) * (tau - (f < a))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def bayes_action(loss, samples, **kwargs):
    """The estimate a that minimises the mean of loss(a, samples); returns (a, minimal expected loss)."""
    # >>> SOLUTION
    res = optimize.minimize_scalar(lambda a: np.mean(loss(a, samples, **kwargs)),
                                   bounds=(samples.min(), samples.max()), method="bounded", options=dict(xatol=1e-8))
    return float(res.x), float(res.fun)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

a_quad, min_quad = bayes_action(quadratic, f_samples)
a_abs, min_abs = bayes_action(absolute, f_samples)
a_pin, min_pin = bayes_action(pinball, f_samples, tau=0.9)
a_75, _ = bayes_action(pinball, f_samples, tau=0.75)
a_25, _ = bayes_action(pinball, f_samples, tau=0.25)
eps = 0.05                                    # 0-1 loss with a window: maximise the posterior probability of [a - eps, a + eps]
grid = np.linspace(0.0, 3.0, 3001)
a_mode = float(grid[np.argmax(posterior.cdf(grid + eps) - posterior.cdf(grid - eps))])
results["a1"] = dict(a_quadratic=a_quad, a_absolute=a_abs, a_pinball90=a_pin, a_pinball75=a_75, a_pinball25=a_25, a_window=a_mode,
                     mean=float(posterior.mean()), median=float(posterior.median()), q90=float(posterior.ppf(0.9)),
                     q75=float(posterior.ppf(0.75)), q25=float(posterior.ppf(0.25)), min_quadratic=min_quad, variance=float(posterior.var()),
                     min_absolute=min_abs, abs_loss_of_mean=float(np.mean(absolute(posterior.mean(), f_samples))),
                     min_pinball90=min_pin, pinball90_of_mean=float(np.mean(pinball(posterior.mean(), f_samples, 0.9))))
a = results["a1"]
print(f"{'loss':>22s} {'minimiser':>10s} {'posterior summary':>24s}")
print(f"{'quadratic':>22s} {a_quad:10.3f} {'mean':>17s} {a['mean']:6.3f}")
print(f"{'absolute':>22s} {a_abs:10.3f} {'median':>17s} {a['median']:6.3f}")
print(f"{'pinball, tau = 0.9':>22s} {a_pin:10.3f} {'0.9 quantile':>17s} {a['q90']:6.3f}")
print(f"{'pinball, tau = 0.75':>22s} {a_75:10.3f} {'0.75 quantile':>17s} {a['q75']:6.3f}")
print(f"{'pinball, tau = 0.25':>22s} {a_25:10.3f} {'0.25 quantile':>17s} {a['q25']:6.3f}")
print(f"{'0-1 with window 0.05':>22s} {a_mode:10.3f} {'mode':>17s} {MU1:6.3f}")
print(f"minimal quadratic loss {min_quad:.4f} = posterior variance {a['variance']:.4f}")
print(f"pinball(0.9) loss of the 0.9 quantile {min_pin:.4f}, of the mean {a['pinball90_of_mean']:.4f}:"
      f" reporting the mean costs {a['pinball90_of_mean'] / min_pin:.2f} times more")

# %% [markdown]
# **Stop and explain.** The retrieval's own number, 0.5, is none of the first five answers. Which loss is it the answer to? A user will compare the reported value with a stress threshold and act if it is *below*; missing a stressed plot costs three times as much as a false alarm. Which summary do you report?

# %% [markdown] solution
# **Answer.** 0.5 is the mode of the posterior: the Bayes action for a loss that charges the same for every error larger than a small window, however large the error. That loss is rarely anyone's. The mean (1.01) answers quadratic loss, the median (0.90) absolute loss, and the $\tau$ quantile answers a linear loss whose slopes for under- and overestimates are in the ratio $\tau : (1 - \tau)$. Reporting the mean to a user whose loss is the pinball loss at 0.9 costs twice the attainable minimum.
#
# For the user with the threshold $F_0$, work out their decision directly. With $p = P(F < F_0 \mid y)$, acting costs $1 - p$ in expectation (a false alarm, cost 1) and not acting costs $3p$ (a missed stressed plot, cost 3): they should act if and only if $p > \tfrac14$. They act when the reported value is below $F_0$, and the 0.25 quantile $q_{0.25}$ is below $F_0$ exactly when $P(F < F_0 \mid y) > 0.25$. So reporting the **lower quartile** makes their rule the Bayes rule, for every threshold, without their seeing the posterior. The same answer follows from the pinball loss: an overestimate (the miss) charged $1 - \tau$ and an underestimate charged $\tau$ with $(1 - \tau)/\tau = 3$ gives $\tau = 0.25$. The posterior is the result; each point estimate is a decision taken on someone's behalf, and it should be taken with their loss.

# %% [markdown]
# ## A2. Report or abstain
#
# A map of $F$ may contain a third kind of pixel: "no value". Two versions of the rule.
#
# **Estimate or abstain.** Reporting costs the squared error; abstaining costs a fixed $c$. The expected cost of reporting the posterior mean is the posterior variance, so the Bayes rule is: **report if and only if the posterior standard deviation is below $\sqrt c$.**
#
# **Classify or abstain.** The user wants to know whether $F$ exceeds a threshold $F_0$. A wrong answer costs 1, abstaining costs $c_a < \tfrac12$. With $p = P(F > F_0 \mid y)$, answering costs $\min(p, 1 - p)$ in expectation, so: **abstain if and only if $\min(p, 1 - p) > c_a$.**
#
# Test both on simulated pixels where the model is true: $F \sim \mathcal N(1.5, 0.5^2)$ across pixels, observation $y = F + s\,\varepsilon$ with a noise level $s$ that differs from pixel to pixel (bright pixels are noisier). For each rule, sweep the threshold and find the one with the lowest realised average cost.

# %%
MU_F, TAU_F = 1.5, 0.5
C_ABSTAIN = 0.09          # illustrative: an empty pixel costs as much as an error of 0.3, 20 % of F
F0, C_A = 1.0, 0.2        # illustrative: threshold of interest, and the cost of "don't know" relative to a wrong answer
N_PIX = 400_000
F_true = MU_F + TAU_F * rng.standard_normal(N_PIX)
s_pix = 0.3 * np.exp(0.5 * rng.standard_normal(N_PIX))
y_pix = F_true + s_pix * rng.standard_normal(N_PIX)

def pixel_posterior(y, s):
    """Posterior mean and standard deviation of F for the prior N(MU_F, TAU_F^2) and noise sd s (Week 1.10)."""
    # >>> SOLUTION
    B = s**2 / (s**2 + TAU_F**2)
    return (1 - B) * y + B * MU_F, np.sqrt((1 - B) * s**2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cost_estimate_or_abstain(m, sd, truth, sd_max, c=C_ABSTAIN):
    """Realised average cost when pixels with posterior sd below sd_max are reported and the rest are left empty."""
    # >>> SOLUTION
    return float(np.mean(np.where(sd < sd_max, (m - truth) ** 2, c)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cost_classify_or_abstain(m, sd, truth, p_err_max, c_a=C_A):
    """Realised average cost when pixels whose posterior error probability is below p_err_max are classified."""
    # >>> SOLUTION
    p = stats.norm.cdf((m - F0) / sd)
    wrong = (p > 0.5) != (truth > F0)
    return float(np.mean(np.where(np.minimum(p, 1 - p) < p_err_max, wrong, c_a)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def abstention_summary(m, sd, truth):
    sd_grid, p_grid = np.linspace(0.05, 0.50, 91), np.linspace(0.02, 0.50, 97)
    cost_e = np.array([cost_estimate_or_abstain(m, sd, truth, t) for t in sd_grid])
    cost_c = np.array([cost_classify_or_abstain(m, sd, truth, t) for t in p_grid])
    rep = sd < np.sqrt(C_ABSTAIN)
    p = stats.norm.cdf((m - F0) / sd)
    p_err = np.minimum(p, 1 - p)
    ans = p_err < C_A
    wrong = (p > 0.5) != (truth > F0)
    return dict(
        sd_best=float(sd_grid[cost_e.argmin()]), cost_rule=cost_estimate_or_abstain(m, sd, truth, np.sqrt(C_ABSTAIN)),
        cost_report_all=float(np.mean((m - truth) ** 2)), frac_reported=float(rep.mean()),
        rmse_reported=float(np.sqrt(np.mean((m - truth)[rep] ** 2))), rmse_claimed=float(np.sqrt(np.mean(sd[rep] ** 2))),
        p_best=float(p_grid[cost_c.argmin()]), cost_classify_rule=cost_classify_or_abstain(m, sd, truth, C_A),
        cost_answer_all=float(wrong.mean()), frac_answered=float(ans.mean()), error_answered=float(wrong[ans].mean()),
        error_claimed=float(p_err[ans].mean()), curves=(sd_grid, cost_e, p_grid, cost_c))

m_pix, sd_pix = pixel_posterior(y_pix, s_pix)
summ = abstention_summary(m_pix, sd_pix, F_true)
curves = summ.pop("curves")
results["a2"] = dict(calibrated=summ)
print(f"estimate or abstain: best threshold on the posterior sd {summ['sd_best']:.3f} (theory {np.sqrt(C_ABSTAIN):.3f});"
      f" cost {summ['cost_rule']:.4f} against {summ['cost_report_all']:.4f} when everything is reported")
print(f"   reported {summ['frac_reported']:.1%}; their RMSE {summ['rmse_reported']:.3f}, claimed {summ['rmse_claimed']:.3f}")
print(f"classify or abstain: best threshold on the error probability {summ['p_best']:.3f} (theory {C_A:.3f});"
      f" cost {summ['cost_classify_rule']:.4f} against {summ['cost_answer_all']:.4f} when everything is answered")
print(f"   answered {summ['frac_answered']:.1%}; their error rate {summ['error_answered']:.3f}, claimed {summ['error_claimed']:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(curves[0], curves[1]); ax[0].axvline(np.sqrt(C_ABSTAIN), color="k", lw=0.6)
ax[0].set_xlabel("report if posterior sd below"); ax[0].set_ylabel("average cost")
ax[1].plot(curves[2], curves[3]); ax[1].axvline(C_A, color="k", lw=0.6)
ax[1].set_xlabel("answer if error probability below"); plt.tight_layout(); plt.show()

# %% [markdown]
# **An overconfident posterior.** The same pixels, but the analyst believes the noise is half of what it is (a budget that left out a term). Apply the same two rules with the analyst's posterior.

# %%
m_over, sd_over = pixel_posterior(y_pix, 0.5 * s_pix)
summ_over = abstention_summary(m_over, sd_over, F_true)
summ_over.pop("curves")
results["a2"]["overconfident"] = summ_over
print(f"estimate or abstain: reported {summ_over['frac_reported']:.1%}; their RMSE {summ_over['rmse_reported']:.3f}, claimed {summ_over['rmse_claimed']:.3f};"
      f" cost {summ_over['cost_rule']:.4f}; the threshold that would have been best: {summ_over['sd_best']:.3f}")
print(f"classify or abstain: answered {summ_over['frac_answered']:.1%}; their error rate {summ_over['error_answered']:.3f}, claimed {summ_over['error_claimed']:.3f};"
      f" cost {summ_over['cost_classify_rule']:.4f}; the threshold that would have been best: {summ_over['p_best']:.3f}")

# %% [markdown]
# **Stop and explain.** With the calibrated posterior the best thresholds are the derived ones. With the overconfident posterior the rules still run, and nothing in their output says that anything is wrong. What went wrong, in terms of the cost, and what is the abstention rule actually a function of?

# %% [markdown] solution
# **Answer.** The rule compares a *stated* uncertainty with a cost. With a posterior that is too narrow by a factor of two, 97 % of the pixels pass the test instead of 67 %; the reported pixels have an error of 0.30 where 0.16 was claimed, and the average cost is 0.090, worse than reporting everything with the correct posterior (0.075) and far from the 0.062 the rule achieves when the uncertainties are right. The threshold that would repair it (0.155 on the stated standard deviation) can only be found with the truth in hand. Abstention is a decision taken on the predictive distribution, so it inherits every defect of that distribution: a selective map is only as good as the calibration of its uncertainties, which is what the scores of Week 1.11 test. Note also what the rule does when it works: among the reported pixels the realised error equals the claimed one (0.220), and among the answered pixels the error rate equals the claimed probability (0.038).

# %% [markdown]
# ## A3. An exposure setting under uncertain brightness
#
# The exposure time $t$ is set before the flight. A longer exposure collects more electrons and lowers the shot noise of $F$; too long, and the continuum camera saturates over the brightest targets. The scene's brightness on the day is not known in advance.
#
# **Model.** Radiances are $b$ times those of the default scene, with $\ln b \sim \mathcal N(0, 0.15^2)$ (illustrative: illumination and reflectance together). Both cameras are `uqcourse.simulator.Camera()`: response $R = 1.5 \times 10^5$ DN per radiance unit and second, gain $K = 0.5$ DN/e⁻, read noise $\sigma_r = 4$ DN, dark level 100 DN, full well 65 535 DN. With signals $S_k = R\,b\,L_k\,t$ above dark, the variance of $F$ from one pixel-frame is (Weeks 1.5 and 1.7)
#
# $$u^2(F) = \frac{(KS_\text{in} + \sigma_r^2) + d^2\,(KS_\text{out} + \sigma_r^2)}{(1 - d)^2\,(R\,t)^2} .$$
#
# **Loss** of an exposure $t$ when the brightness turns out to be $b$: $u^2(F)$ if the continuum camera stays below full well; a fixed $\ell_\text{sat} = 2.25$ if it saturates (illustrative: the pixel is flagged and lost, charged as an error of 100 % of $F$). Saturation is decided on the mean signal; the few DN of noise around the full well are ignored.
#
# In the vocabulary of the notes the unknown state is the brightness $b$, the action is $t$, and $\ell(t, b)$ is already a *risk*: the squared error averaged over the camera noise of that day. Every criterion below (expectation, CVaR, worst case) is taken over $b$, the day, and not over the noise of a single frame.
#
# First implement $u^2(F)$ and check it against the simulator at $t = 2$ ms, $b = 1$. Then look at what the retrieval returns when the continuum camera saturates and nobody flags it ($b = 1.5$).

# %%
scene, cam = Scene(), Camera()
L_IN, L_OUT = scene.radiances()
D = scene.depth
L_SAT = 2.25
SIGMA_B = 0.15

def u2_F(t, b):
    """Variance of F from one pixel-frame at exposure t (s) and brightness factor b, without saturation."""
    # >>> SOLUTION
    S_in, S_out = cam.response * b * L_IN * t, cam.response * b * L_OUT * t
    return ((cam.gain * S_in + cam.read_noise**2) + D**2 * (cam.gain * S_out + cam.read_noise**2)) / ((1 - D) * cam.response * t) ** 2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def exposure_loss(t, b):
    """Loss of exposure t under brightness b: u2_F, or L_SAT where the continuum camera's mean signal exceeds full well."""
    # >>> SOLUTION
    saturated = cam.dark + cam.response * b * L_OUT * t > cam.full_well
    return np.where(saturated, L_SAT, u2_F(t, b))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def simulate_F(t, b, n=40_000):
    """F retrieved from n simulated pixel-frames, with an exact calibration and exact irradiances."""
    coef = 1.0 / (cam.response * t)
    dn_in, dn_out = cam.expose(b * L_IN, t, rng, (n,)), cam.expose(b * L_OUT, t, rng, (n,))
    return fld(coef * (dn_in - cam.dark), coef * (dn_out - cam.dark), scene.E_in, scene.E_out)

T_SAT = (cam.full_well - cam.dark) / (cam.response * L_OUT)      # exposure at which b = 1 just saturates
F_sim = simulate_F(0.002, 1.0)
F_clip = simulate_F(0.002, 1.5)
results["a3"] = dict(u_F_formula=float(np.sqrt(u2_F(0.002, 1.0))), u_F_sim=float(F_sim.std()), t_sat_ms=float(1e3 * T_SAT),
                     F_saturated=float(F_clip.mean()), F_saturated_truth=1.5 * scene.F)
print(f"u(F) per pixel-frame at 2 ms: formula {results['a3']['u_F_formula']:.3f}, simulator {F_sim.std():.3f}"
      f" ({results['a3']['u_F_formula'] / scene.F:.0%} of F); b = 1 saturates at {1e3 * T_SAT:.2f} ms")
print(f"b = 1.5 at 2 ms, continuum camera clipped: retrieved F = {F_clip.mean():.1f} with scatter {F_clip.std():.2f}; the FLD of the true radiances is {1.5 * scene.F:.2f}")

# %% [markdown]
# **Two ways to compute CVaR.** For a loss $X$ and a level $\alpha$, $\mathrm{CVaR}_\alpha$ is the mean of the worst $1 - \alpha$ share of outcomes. Implement it
#
# 1. by sorting the samples and averaging the largest $(1 - \alpha)\,n$;
# 2. by the Rockafellar–Uryasev minimisation, $\mathrm{CVaR}_\alpha(X) = \min_c\big\{c + \mathbb E[(X - c)_+]/(1 - \alpha)\big\}$, returning the value and the minimiser.
#
# Check both on a normal sample, where $\mathrm{CVaR}_\alpha = \mu + \sigma\,\phi(z_\alpha)/(1 - \alpha)$ and the minimiser is the $\alpha$ quantile (the value-at-risk).

# %%
def cvar_sort(x, alpha):
    # >>> SOLUTION
    x = np.sort(np.asarray(x, float))
    return float(x[int(np.ceil(alpha * len(x))):].mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def cvar_ru(x, alpha):
    """Return (CVaR, minimiser c) from the Rockafellar-Uryasev objective."""
    # >>> SOLUTION
    x = np.asarray(x, float)
    res = optimize.minimize_scalar(lambda c: c + np.mean(np.clip(x - c, 0, None)) / (1 - alpha),
                                   bounds=(x.min(), x.max()), method="bounded", options=dict(xatol=1e-9))
    return float(res.fun), float(res.x)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

ALPHA = 0.9
z = 2.0 + 0.5 * rng.standard_normal(200_000)
cv_ru, c_ru = cvar_ru(z, ALPHA)
results["a3"].update(cvar_normal_sort=cvar_sort(z, ALPHA), cvar_normal_ru=cv_ru, var_normal_ru=c_ru,
                     cvar_normal_exact=float(2.0 + 0.5 * stats.norm.pdf(stats.norm.ppf(ALPHA)) / (1 - ALPHA)),
                     var_normal_exact=float(2.0 + 0.5 * stats.norm.ppf(ALPHA)))
print(f"N(2, 0.5^2): CVaR_0.9 by sorting {results['a3']['cvar_normal_sort']:.4f}, by minimisation {cv_ru:.4f}, exact {results['a3']['cvar_normal_exact']:.4f};"
      f" minimiser {c_ru:.4f}, 0.9 quantile {results['a3']['var_normal_exact']:.4f}")

# %% [markdown]
# **The exposure.** Represent the brightness by 400 000 equally probable values (the quantiles of its distribution at the mid-points $(i + \tfrac12)/n$: a sample without sampling noise), evaluate the loss on a grid of exposures from 1.0 to 2.8 ms, and find
#
# - the exposure with the smallest **expected** loss,
# - the exposure with the smallest **CVaR at 0.9**,
# - for comparison, the CVaR-optimal exposure at $\alpha = 0$ (which is the expectation), 0.5, 0.9, 0.99,
# - the **minimax** exposure if the brightness is only known to lie in $[0.6, b_\text{max}]$, for $b_\text{max} = 1.3, 1.5, 2.0$.

# %%
b_samples = np.exp(SIGMA_B * stats.norm.ppf((np.arange(400_000) + 0.5) / 400_000))
t_grid = np.linspace(1.0e-3, 2.8e-3, 181)
# >>> SOLUTION
alphas = (0.0, 0.5, 0.9, 0.99)
exp_loss, p_sat = np.empty(len(t_grid)), np.empty(len(t_grid))
cvar_curves = np.empty((len(alphas), len(t_grid)))
for i, t in enumerate(t_grid):
    loss = np.sort(exposure_loss(t, b_samples))
    exp_loss[i] = loss.mean()
    p_sat[i] = np.mean(loss == L_SAT)
    for j, al in enumerate(alphas):
        cvar_curves[j, i] = loss[int(np.ceil(al * len(loss))):].mean()
cvar90 = cvar_curves[2]
t_by_alpha = {str(al): float(1e3 * t_grid[cvar_curves[j].argmin()]) for j, al in enumerate(alphas)}
t_minimax = {}
for b_max in (1.3, 1.5, 2.0):
    b_range = np.linspace(0.6, b_max, 2001)
    worst = np.array([exposure_loss(t, b_range).max() for t in t_grid])
    t_minimax[str(b_max)] = float(1e3 * t_grid[worst.argmin()])
# === STUB
#| alphas = (0.0, 0.5, 0.9, 0.99)
#| exp_loss = ...     # TODO: expected loss for each exposure of t_grid
#| p_sat = ...        # TODO: probability of saturation for each exposure
#| cvar90 = ...       # TODO: CVaR at 0.9 for each exposure
#| t_by_alpha = ...   # TODO: {str(alpha): CVaR-optimal exposure in ms}
#| t_minimax = ...    # TODO: {str(b_max): minimax exposure in ms} for b in [0.6, b_max]
# <<< END
i_e, i_c = int(exp_loss.argmin()), int(cvar90.argmin())
results["a3"].update(t_expected_ms=float(1e3 * t_grid[i_e]), t_cvar_ms=float(1e3 * t_grid[i_c]),
                     at_expected=dict(expected=float(exp_loss[i_e]), cvar=float(cvar90[i_e]), p_sat=float(p_sat[i_e])),
                     at_cvar=dict(expected=float(exp_loss[i_c]), cvar=float(cvar90[i_c]), p_sat=float(p_sat[i_c])),
                     t_by_alpha=t_by_alpha, t_minimax=t_minimax)
print(f"{'criterion':>16s} {'t (ms)':>7s} {'expected loss':>14s} {'CVaR 0.9':>9s} {'P(saturated)':>13s}")
for name, i in (("expected loss", i_e), ("CVaR at 0.9", i_c)):
    print(f"{name:>16s} {1e3 * t_grid[i]:7.2f} {exp_loss[i]:14.3f} {cvar90[i]:9.3f} {p_sat[i]:13.4f}")
print("CVaR-optimal exposure by level:", {k: round(v, 2) for k, v in t_by_alpha.items()})
print("minimax exposure by assumed upper bound of b:", {k: round(v, 2) for k, v in t_minimax.items()})
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(1e3 * t_grid, exp_loss, label="expected loss"); ax.plot(1e3 * t_grid, cvar90, label="CVaR at 0.9")
ax.set_xlabel("exposure (ms)"); ax.set_ylabel("loss (variance of F)"); ax.set_ylim(0.3, 1.5); ax.legend(); plt.show()

# %% [markdown]
# **Value-at-risk or CVaR.** The value-at-risk at level $\alpha$ is the $\alpha$ quantile of the loss: "the loss is not exceeded on a share $\alpha$ of days". Take the exposure with the smallest expected loss and compare one day's loss $X$ with the average $\tfrac12(X + Y)$ over two days with independent brightness. Averaging two independent days cannot be the riskier plan. Compute the value-at-risk and the CVaR of both at $\alpha = 0.98$.

# %%
ALPHA_2 = 0.98
loss_x = exposure_loss(t_grid[i_e], b_samples)
loss_y = rng.permutation(loss_x)               # an independent day with the same distribution
# >>> SOLUTION
var_one, var_two = float(np.quantile(loss_x, ALPHA_2)), float(np.quantile(0.5 * (loss_x + loss_y), ALPHA_2))
cvar_one, cvar_two = cvar_sort(loss_x, ALPHA_2), cvar_sort(0.5 * (loss_x + loss_y), ALPHA_2)
p_any_sat = float(np.mean((loss_x == L_SAT) | (loss_y == L_SAT)))
# === STUB
#| var_one, var_two = ...     # TODO: 0.98 quantile of loss_x, and of the two-day average
#| cvar_one, cvar_two = ...   # TODO: CVaR at 0.98 of the same two
#| p_any_sat = ...            # TODO: probability that at least one of the two days saturates
# <<< END
results["a3"]["two_days"] = dict(var_one=var_one, var_two=var_two, cvar_one=cvar_one, cvar_two=cvar_two, p_any_sat=p_any_sat)
print(f"one day:       VaR_0.98 = {var_one:.3f}, CVaR_0.98 = {cvar_one:.3f}   (P(saturated) = {p_sat[i_e]:.4f})")
print(f"two-day mean:  VaR_0.98 = {var_two:.3f}, CVaR_0.98 = {cvar_two:.3f}   (P(at least one saturated) = {p_any_sat:.4f})")

# %% [markdown]
# **One optimisation instead of two.** The point of the Rockafellar–Uryasev form is that the exposure and the auxiliary $c$ can be optimised together: $\min_{t,\,c}\ c + \mathbb E\big[(\ell(t, b) - c)_+\big]/(1 - \alpha)$. Minimise it over $(t, c)$ with a derivative-free method and compare with the grid.

# %%
# >>> SOLUTION
b_small = b_samples[::4]
joint = optimize.minimize(lambda v: v[1] + np.mean(np.clip(exposure_loss(1e-3 * v[0], b_small) - v[1], 0, None)) / (1 - ALPHA),
                          x0=[1.6, 0.5], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7))
t_joint, c_joint, cvar_joint = float(joint.x[0]), float(joint.x[1]), float(joint.fun)
# === STUB
#| t_joint, c_joint, cvar_joint = ...   # TODO: minimiser (t in ms, c) and the minimal value
# <<< END
results["a3"].update(t_joint_ms=t_joint, c_joint=c_joint, cvar_joint=cvar_joint)
print(f"joint minimisation: t = {t_joint:.2f} ms, c = {c_joint:.3f} (the value-at-risk at that exposure), CVaR = {cvar_joint:.3f}")

# %% [markdown]
# **Stop and explain.** The CVaR-optimal exposure is shorter than the one with the lowest expected loss. What is bought and what is paid? Why does the minimax answer depend entirely on $b_\text{max}$, and what is the minimax exposure for the lognormal brightness of the model, which has no upper bound?

# %% [markdown] solution
# **Answer.** Going from 2.03 ms to 1.82 ms raises the expected loss by 6 % (0.426 to 0.452: shorter exposure, more shot noise in every frame) and lowers the mean of the worst tenth of outcomes by 19 % (0.746 to 0.605), mostly by cutting the probability of saturation from 1.4 % to 0.2 %. Expected loss weighs saturation by its probability; CVaR at 0.9 looks only at the worst tenth, where saturation weighs ten times more. Neither is "right": the level $\alpha$ states how much of the average one gives up to protect the bad days, and it is as much a statement of preference as the loss itself. As $\alpha$ goes from 0 to 1 the CVaR answer moves from the expected-loss answer towards the worst case.
#
# The minimax exposure guards against the single worst brightness allowed, so it sits just below saturation at $b_\text{max}$ ($2.827/b_\text{max}$ ms) and ignores how likely that brightness is: all of the decision is in the bound. With an unbounded brightness every exposure saturates for some $b$, every exposure has the same worst case $\ell_\text{sat}$, and minimax has no preference at all. A prior, even a rough one, is what makes the problem answerable; CVaR is the controlled way to be pessimistic about it.
#
# The two-day comparison shows why the tail is summarised by CVaR and not by a quantile. One day saturates with probability 1.4 %, below the 2 % that the 0.98 quantile looks at, so the value-at-risk of one day (0.54) does not see saturation at all. Of two days at least one saturates with probability 2.7 %, so the value-at-risk of their average (1.31) does: by this measure, spreading the campaign over two independent days more than doubles the risk. A risk measure that penalises diversification is not **coherent** (it is not subadditive). CVaR averages the whole tail and falls from 1.71 to 1.35, as it must.
#
# The simulator check at the top is the reason for the penalty: a clipped continuum signal does not add noise, it produces a confident and grossly wrong $F$ (about 11 instead of 2.25). A saturated pixel must be flagged and abstained from (A2); $\ell_\text{sat}$ is the cost of that abstention.

# %% [markdown]
# ## A4. Is one more look at the reference worth its flight time?
#
# A line was flown for $T$ minutes with the band depth of the last look at the reference panel. The depth drifts (Week 1.8, stand-in): 0.087 % per minute on average. The rate on a given day is uncertain; take a rate $v \sim \mathcal N(0.087, 0.03^2)$ % per minute (the spread is illustrative). The depth error at the end of the line is $\theta = v\,T$, and the line is **bad** if $|\theta|$ exceeds the tolerance of 0.147 % (10 % of $F$). A depth error of $\theta$ per cent is an error of $1.02\,\theta$ in $F$ (Week 1.7), so this is a decision on the posterior of the error of $F$ over the line.
#
# Two actions, costs in minutes of flight time (illustrative): **accept** the line (cost 20 if it is bad: a return to the site; 0 if good) or **fly it again** behind a fresh look (cost 5). Before choosing, one may take **a look** at the panel (1 minute), which measures $\theta$ with noise $s$.
#
# Implement
# - the prior probability that the line is bad;
# - the expected value of perfect information, $\mathrm{EVPI} = \min_a\mathbb E[\ell(\theta, a)] - \mathbb E[\min_a \ell(\theta, a)]$;
# - the expected value of sample information: the same with the inner expectation conditional on the look's result $y$, averaged over $y$ (integrate numerically over $y$).
#
# The look also allows the depth to be interpolated along the line (Week 1.8); that benefit is not counted here, so the value below is a lower bound.

# %%
RATE, U_RATE, TOL = 0.087, 0.03, 0.147          # % per minute, % per minute, %
COST_BAD, COST_FLY, COST_LOOK = 20.0, 5.0, 1.0  # minutes of flight time, illustrative
S_PIXEL_FRAME = 0.556                           # % of d from one pixel-frame of the panel (Week 1.7)

def p_bad(m, sd):
    """P(|theta| > TOL) for theta ~ N(m, sd^2); works on arrays."""
    # >>> SOLUTION
    return stats.norm.sf((TOL - m) / sd) + stats.norm.cdf((-TOL - m) / sd)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def evpi(p):
    """Expected value of perfect information for the accept / fly-again decision, given P(bad) = p."""
    # >>> SOLUTION
    return min(p * COST_BAD, COST_FLY) - p * min(COST_BAD, COST_FLY)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def evsi(m, sd, s):
    """Expected value of a look with noise sd s, for the prior theta ~ N(m, sd^2)."""
    # >>> SOLUTION
    prior_loss = min(p_bad(m, sd) * COST_BAD, COST_FLY)
    sd_y = np.hypot(sd, s)
    y = m + sd_y * np.linspace(-8, 8, 8001)
    w = sd**2 / (sd**2 + s**2)
    post_loss = np.minimum(p_bad(m + w * (y - m), np.sqrt(1 - w) * sd) * COST_BAD, COST_FLY)
    dens = stats.norm.pdf(y, m, sd_y)
    return float(prior_loss - np.sum(post_loss * dens) * (y[1] - y[0]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

S_PANEL = S_PIXEL_FRAME / np.sqrt(768)          # a panel of 256 pixels in 3 frames
results["a4"] = dict(by_T={}, by_n={})
print(f"{'T (min)':>8s} {'P(bad)':>7s} {'without a look':>15s} {'its cost':>9s} {'EVPI':>6s} {'EVSI':>6s} {'look pays':>10s}")
for T in (0.5, 1.0, 1.5, 2.0, 3.0):
    p = float(p_bad(RATE * T, U_RATE * T))
    row = dict(p_bad=p, action="accept" if p * COST_BAD < COST_FLY else "fly again", prior_loss=min(p * COST_BAD, COST_FLY),
               evpi=float(evpi(p)), evsi=evsi(RATE * T, U_RATE * T, S_PANEL))
    results["a4"]["by_T"][str(T)] = row
    print(f"{T:8.1f} {p:7.3f} {row['action']:>15s} {row['prior_loss']:9.2f} {row['evpi']:6.2f} {row['evsi']:6.2f} {str(row['evsi'] > COST_LOOK):>10s}")

T0 = 1.5
print(f"\nT = {T0} min: value of the look against the size of the panel")
for n in (1, 15, 100, 768):
    results["a4"]["by_n"][str(n)] = evsi(RATE * T0, U_RATE * T0, S_PIXEL_FRAME / np.sqrt(n))
    print(f"   {n:4d} pixel-frames: noise {S_PIXEL_FRAME / np.sqrt(n):.3f} %, EVSI {results['a4']['by_n'][str(n)]:.2f} min")

# a Monte Carlo check of the numerical integration, and the range of T over which the look pays
# >>> SOLUTION
theta = RATE * T0 + U_RATE * T0 * rng.standard_normal(400_000)
y_look = theta + S_PANEL * rng.standard_normal(theta.size)
w = (U_RATE * T0) ** 2 / ((U_RATE * T0) ** 2 + S_PANEL**2)
fly = p_bad(RATE * T0 + w * (y_look - RATE * T0), np.sqrt(1 - w) * U_RATE * T0) * COST_BAD > COST_FLY
loss_with_look = np.where(fly, COST_FLY, COST_BAD * (np.abs(theta) > TOL))
evsi_mc = float(min(p_bad(RATE * T0, U_RATE * T0) * COST_BAD, COST_FLY) - loss_with_look.mean())
T_fine = np.linspace(0.3, 4.0, 741)
pays = np.array([evsi(RATE * T, U_RATE * T, S_PANEL) > COST_LOOK for T in T_fine])
T_window = [float(T_fine[pays][0]), float(T_fine[pays][-1])]
p_fine = p_bad(RATE * T_fine, U_RATE * T_fine)
evpi_fine = np.array([evpi(p) for p in p_fine])
T_tie = float(T_fine[np.argmin(np.abs(p_fine - COST_FLY / COST_BAD))])
T_window_perfect = [float(T_fine[evpi_fine > COST_LOOK][0]), float(T_fine[evpi_fine > COST_LOOK][-1])]
# === STUB
#| evsi_mc = ...            # TODO: EVSI at T0 with S_PANEL by simulation: draw theta and y, decide on the posterior, average the realised loss
#| T_window = ...           # TODO: [first, last] T between 0.3 and 4 min for which the EVSI with S_PANEL exceeds COST_LOOK
#| T_tie = ...              # TODO: the T at which accepting and flying again cost the same without a look
#| T_window_perfect = ...   # TODO: [first, last] T for which the EVPI exceeds COST_LOOK
# <<< END
results["a4"].update(evsi_mc=evsi_mc, T_window=T_window, T_tie=T_tie, T_window_perfect=T_window_perfect,
                     evpi_max=float(evpi(COST_FLY / COST_BAD)))
print(f"\nEVSI at {T0} min by simulation: {evsi_mc:.2f} min; the look pays for lines between {T_window[0]:.2f} and {T_window[1]:.2f} min")
print(f"the two actions tie at {T_tie:.2f} min, where perfect information is worth {evpi(COST_FLY / COST_BAD):.2f} min;"
      f" it is worth more than a minute between {T_window_perfect[0]:.2f} and {T_window_perfect[1]:.2f} min")

# %% [markdown]
# **Stop and explain.** The look is worth nothing after a short line and nothing after a long one. Why? And why is a look with one pixel-frame worthless although it is an unbiased measurement of $\theta$?

# %% [markdown] solution
# **Answer.** Information has value only through the decisions it can change. After half a minute the line is almost surely good and is accepted whatever a look could plausibly show; after three minutes it is probably bad (0.90) and is flown again. In both cases the look would confirm what will be done anyway, and its expected value is below its cost of one minute. The value peaks where the two actions are nearly tied (P(bad) $= 5/20$, at 1.37 minutes), at $5 \times 0.75 = 3.75$ minutes for perfect information. Perfect information would be worth its minute for lines between 1.11 and 2.38 minutes; the real look, with its noise of 0.02 %, for lines between 1.20 and 1.96 minutes, with these costs.
#
# One pixel-frame measures $\theta$ to 0.556 %, against a prior spread of 0.045 %: the posterior is the prior, practically no outcome moves P(bad) across the decision boundary, and the expected value is 0.00001 minutes. "Unbiased" is not "informative". What counts is the noise against the prior spread, not against the tolerance: fifteen pixel-frames, which meet the 0.147 % requirement, are worth 0.17 minutes; a hundred are worth the minute the look costs; the full panel of 768 delivers 2.18 of the 3.22 minutes that a perfect measurement would. The value of information is never negative (one can ignore it), it is bounded above by the EVPI, and it must be compared with its price.

# %% [markdown]
# ## A5. The flight as a Markov decision process
#
# A4 asked one question once. During a flight the question returns every minute, and looking now changes what is worth doing later. Model:
#
# - **State** $k$: minutes since the last look at the reference (0, 1, "2 or more"), plus a terminal state "landed". The state is observable: it is a clock.
# - **Actions**: **continue** (fly a one-minute line, $k \to k + 1$), **revisit** the reference (one minute, no data, $k \to 0$), **land**.
# - **Reward** of a line flown at staleness $k$ (illustrative utility): $1 - \overline{\theta^2}/\text{tol}^2$, where $\overline{\theta^2} = \mathbb E[v^2]\,(k^2 + k + \tfrac13)$ is the mean squared depth error during that minute. A line at the tolerance is worth nothing; a worse one does harm. Revisiting costs 0.1 besides its minute; landing is worth 0.
# - **Battery**: after each minute the flight ends with probability 0.05 (a mean flight of 20 minutes). This is the discount factor $\gamma = 0.95$.
#
# `flight_mdp` builds the transition array `P[a, s, s']` and the reward array `R[a, s]`. Implement value iteration, $V \leftarrow \max_a\big(R_a + \gamma P_aV\big)$, and the exact value of a fixed policy from the linear system $(I - \gamma P_\pi)V = R_\pi$.

# %%
ACTIONS = ("continue", "revisit", "land")
GAMMA, C_REVISIT = 0.95, 0.1

def line_rewards(mean_sq_rate, n_states):
    """Reward of a one-minute line at staleness k = 0 .. n_states - 1, for a given E[v^2] (in %^2 per min^2)."""
    k = np.arange(n_states)
    return 1.0 - mean_sq_rate * (k**2 + k + 1 / 3) / TOL**2

def flight_mdp(r_line):
    """P[a, s, s'] and R[a, s] for staleness states 0 .. K-1 and a terminal state K."""
    K = len(r_line)
    P, R = np.zeros((3, K + 1, K + 1)), np.zeros((3, K + 1))
    for k in range(K):
        P[0, k, min(k + 1, K - 1)] = 1.0          # continue: one minute older
        P[1, k, 0] = 1.0                          # revisit: fresh again
        P[2, k, K] = 1.0                          # land
        R[0, k], R[1, k] = r_line[k], -C_REVISIT
    P[:, K, K] = 1.0                              # landed stays landed, with reward 0
    return P, R

def value_iteration(P, R, gamma, tol=1e-10, max_iter=10_000):
    """Return (V, greedy policy as action indices, list of sup-norm changes per sweep)."""
    # >>> SOLUTION
    V, changes = np.zeros(P.shape[1]), []
    for _ in range(max_iter):
        Q = R + gamma * P @ V
        V_new = Q.max(axis=0)
        changes.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if changes[-1] < tol:
            break
    return V, (R + gamma * P @ V).argmax(axis=0), changes
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def policy_value(P, R, gamma, policy):
    """Exact value of a stationary policy (array of action indices, one per state)."""
    # >>> SOLUTION
    idx = np.arange(P.shape[1])
    return np.linalg.solve(np.eye(P.shape[1]) - gamma * P[policy, idx], R[policy, idx])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

MEAN_SQ_RATE = RATE**2 + U_RATE**2                      # the drift is not corrected: E[v^2]
r3 = line_rewards(MEAN_SQ_RATE, 3)
P3, R3 = flight_mdp(r3)
V3, pol3, changes = value_iteration(P3, R3, GAMMA)
names = lambda pol: [ACTIONS[a] for a in pol[:-1]]
print("reward of a line at staleness 0, 1, 2:", np.round(r3, 3))
print("optimal values:", np.round(V3[:-1], 3), " policy:", names(pol3), f" ({len(changes)} sweeps)")
print(f"ratio of successive changes, late sweeps: {changes[-1] / changes[-2]:.3f}")

# the greedy action with n minutes to go is the greedy action of the n-th sweep
greedy_n = {}
V = np.zeros(4)
for n in range(1, 5):
    Q = R3 + GAMMA * P3 @ V
    greedy_n[str(n)] = names(Q.argmax(axis=0))
    V = Q.max(axis=0)
    print(f"   {n} minute(s) to go: {greedy_n[str(n)]}")

# fixed policies, evaluated exactly
policies = {"optimal": pol3, "never revisit, land when stale": np.array([0, 0, 2, 2]), "revisit only when stale": np.array([0, 0, 1, 2])}
v_fixed = {name: float(policy_value(P3, R3, GAMMA, pol)[0]) for name, pol in policies.items()}
for name, v in v_fixed.items():
    print(f"   value from a fresh start, {name}: {v:.3f}")

# %% [markdown]
# **A check by simulation.** Fly many flights under the optimal policy, ending each minute with probability $1 - \gamma$, and average the **undiscounted** sum of rewards. It must agree with $V(0)$.

# %%
def simulate_flights(P, R, gamma, policy, n_flights=100_000):
    """Mean and standard error of the total undiscounted reward when each step is survived with probability gamma."""
    # >>> SOLUTION
    K = P.shape[1] - 1
    nxt = P[policy, np.arange(K + 1)].argmax(axis=1)       # transitions are deterministic given the action
    rew = R[policy, np.arange(K + 1)]
    state, total, alive = np.zeros(n_flights, int), np.zeros(n_flights), np.ones(n_flights, bool)
    while alive.any():
        total[alive] += rew[state[alive]]
        state[alive] = nxt[state[alive]]
        alive &= (rng.random(n_flights) < gamma) & (state != K)
    return float(total.mean()), float(total.std() / np.sqrt(n_flights))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

v_mc, v_mc_se = simulate_flights(P3, R3, GAMMA, pol3)
print(f"V(0): value iteration {V3[0]:.3f}, linear system {v_fixed['optimal']:.3f}, simulation {v_mc:.3f} +- {v_mc_se:.3f}")

# %% [markdown]
# **If the expected drift is corrected.** The pipeline can advance the depth by the mean rate, 0.087 % per minute, between looks. What remains is the rate's uncertainty: $\mathbb E[v^2]$ is replaced by $0.03^2$. Solve the same problem with six staleness states. How often is the reference revisited now, and what is the correction worth?

# %%
# >>> SOLUTION
r6 = line_rewards(U_RATE**2, 6)
P6, R6 = flight_mdp(r6)
V6, pol6, _ = value_iteration(P6, R6, GAMMA)
revisit_at = int(np.argmax(pol6[:-1] == 1))
# === STUB
#| r6 = ...           # TODO: line rewards for six staleness states when only the rate's uncertainty remains
#| V6, pol6 = ...     # TODO: optimal values and policy
#| revisit_at = ...   # TODO: the smallest staleness at which the optimal action is "revisit"
# <<< END
results["a5"] = dict(r_line=r3.tolist(), V=V3[:-1].tolist(), policy=names(pol3), sweeps=len(changes),
                     contraction=float(changes[-1] / changes[-2]), greedy_n=greedy_n, v_fixed=v_fixed, v_mc=v_mc, v_mc_se=v_mc_se,
                     corrected=dict(r_line=r6.tolist(), V0=float(V6[0]), policy=names(pol6), revisit_at=revisit_at,
                                    share_on_reference=1 / (revisit_at + 1)))
print("drift corrected: reward of a line at staleness 0..5:", np.round(r6, 3))
print(f"   policy {names(pol6)}; revisit after {revisit_at} lines: {1 / (revisit_at + 1):.0%} of the flight on the reference")
print(f"   V(0) = {V6[0]:.2f} against {V3[0]:.2f} without the correction (upper limit 1/(1 - gamma) = {1 / (1 - GAMMA):.0f})")

# %% [markdown]
# **Stop and explain.** In A4 a look paid only between 1.2 and 2.0 minutes. Here, without the drift correction, the optimal policy looks after every single line. Reconcile the two. Then: with one minute to go the policy lands instead of revisiting, and continues at staleness 1 instead of revisiting. Why does the horizon matter?

# %% [markdown] solution
# **Answer.** A4 valued a look as information for one decision about a line already flown. Here a look is an investment: it resets the clock, and every later line is worth more because of it. A line flown right after a look is worth 0.87, the next one 0.09, and anything later does harm (−1.48). Revisiting costs a minute and 0.1, and buys another 0.87: alternating is worth 7.94 from a fresh start, against 0.95 for never revisiting and 6.03 for revisiting only after two lines. The price is that half of the flight is spent over the panel. That is the decision-theoretic form of Week 1.8's "one determination of the depth is valid for one to three minutes", and it shows where the real gain is: correcting for the expected drift makes the lines at staleness 0 to 4 all worth something, cuts the share of the flight spent on the reference to a quarter (a look after every three lines), and raises the value from 7.9 to 13.1.
#
# An investment needs time to pay back. With one minute left, a revisit costs 0.1 and returns nothing, a line at staleness 1 still yields 0.09, and a line at staleness 2 yields −1.48, so the best actions are continue, continue, land. From two minutes to go onwards the stationary policy appears. Value iteration computes exactly this: its $n$-th sweep is the optimal value with $n$ steps to go, and the sweeps converge geometrically, with ratio $\gamma$, to the value of the unbounded problem.
#
# What this model leaves out: the true state of the atmosphere is not a clock. If the rate of drift is itself uncertain and learned from the looks, the state is a belief, and the problem is a partially observable Markov decision process.

# %% [markdown]
# ## Part B — Abstention on your flight
#
# **Own data or the stand-in, about 30 min, optional.** Apply the rule of A2 per pixel to the first flight of the manifest: report the mean of the frames if its standard error is below a tolerance, otherwise leave the pixel empty. The standard error comes from the frame-to-frame scatter, in two versions:
#
# - **per pixel**: the sample standard deviation of that pixel's $F$ over the frames, divided by $\sqrt n$;
# - **smoothed**: a straight line fitted to the per-pixel variance of $F$ against the continuum signal over the whole image (shot noise grows with signal), evaluated at each pixel.
#
# The frames are treated as repeated looks at the same scene, pixel for pixel, which holds for the stand-in and for a hovering or co-registered stack, not for raw frames of a moving platform. If a truth map exists (the synthetic stand-in has one; real data have none, and nothing below is then checked against a truth), report the error of the reported pixels against it. Then classify each pixel as above or below `F_HOT` with the smoothed standard error, abstaining when the error probability exceeds `C_A`.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
F_HOT = 1.5               # threshold for "hot spot"; set your own
own = dict(standin=data.using_standin())
try:
    manifest = data.load_manifest()
    flight = manifest["flights"][0]
    frames = data.load_flight_frames(flight["name"])
    cal_levels = data.load_calibration()
    cal = {lv.camera: lv for lv in cal_levels if lv.level == cal_levels[-1].level}
    coef = {c: cal[c].radiance_ref / (cal[c].roi_means().mean() - cal[c].dark_level()) for c in ("in", "out")}
    E = flight.get("irradiance")
    if E is None:                                  # no irradiance in the manifest: the default scene's values, an assumption
        E = {"E_in": scene.E_in, "E_out": scene.E_out}
        print("the manifest gives no irradiance for this flight: the default scene's band depth of 0.40 is ASSUMED;"
              " the scatter of F is still meaningful, its level is not")
    own["irradiance_assumed"] = "irradiance" not in flight
    F_frames = fld(coef["in"] * (frames["in"] - cal["in"].dark_level()), coef["out"] * (frames["out"] - cal["out"].dark_level()),
                   E["E_in"], E["E_out"])
    signal_out = frames["out"].mean(axis=0) - cal["out"].dark_level()
except (FileNotFoundError, KeyError, IndexError, StopIteration, ValueError) as exc:
    F_frames = None
    print(f"no flight with a calibration found ({type(exc).__name__}: {exc}); Part B skipped")

if F_frames is not None and F_frames.shape[0] >= 3:
    n_fr = F_frames.shape[0]
    F_mean = F_frames.mean(axis=0)
    # >>> SOLUTION
    var_pix = F_frames.var(axis=0, ddof=1)
    se_pixel = np.sqrt(var_pix / n_fr)
    line = np.polyfit(signal_out.ravel(), var_pix.ravel(), 1)
    se_smooth = np.sqrt(np.clip(np.polyval(line, signal_out), 1e-12, None) / n_fr)
    # === STUB
    #| se_pixel = ...    # TODO: per-pixel standard error of F_mean from the scatter over frames
    #| se_smooth = ...   # TODO: the same from a straight line fitted to the per-pixel variance against signal_out
    # <<< END
    TOL_B = 0.25 if data.using_standin() else float(np.sqrt(np.mean(se_pixel**2)))   # with your own data: your requirement, in units of F
    truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
    truth = np.load(truth_path) if truth_path.exists() else None
    own.update(n_frames=int(n_fr), tolerance=TOL_B, has_truth=truth is not None,
               rms_se=float(np.sqrt(np.mean(se_pixel**2))), se_smooth_range=[float(se_smooth.min()), float(se_smooth.max())])
    for name, se in (("pixel", se_pixel), ("smooth", se_smooth)):
        report = se < TOL_B
        row = dict(frac_abstained=float(1 - report.mean()))          # keys are left out, not set to None, when a group is empty
        if report.any():
            row["claimed"] = float(np.sqrt(np.mean(se[report] ** 2)))
        if truth is not None and report.any():
            row["rmse_reported"] = float(np.sqrt(np.mean((F_mean - truth)[report] ** 2)))
        if truth is not None and (~report).any():
            row["rmse_abstained"] = float(np.sqrt(np.mean((F_mean - truth)[~report] ** 2)))
        own[name] = row
        print(f"standard error {name:>6s}: abstained {row['frac_abstained']:.1%}"
              + (f"; reported pixels claim {row['claimed']:.3f}" if "claimed" in row else "")
              + (f", their RMSE against the truth is {row['rmse_reported']:.3f}" if "rmse_reported" in row else "")
              + (f"; RMSE of the abstained pixels {row['rmse_abstained']:.3f}" if "rmse_abstained" in row else ""))
    if truth is not None:
        own["rmse_all"] = float(np.sqrt(np.mean((F_mean - truth) ** 2)))
        print(f"RMSE of all pixels {own['rmse_all']:.3f}; per-pixel standard errors range from {se_pixel.min():.2f} to {se_pixel.max():.2f},"
              f" smoothed ones from {se_smooth.min():.3f} to {se_smooth.max():.3f}")
    # >>> SOLUTION
    p_hot = stats.norm.cdf((F_mean - F_HOT) / se_smooth)
    p_err = np.minimum(p_hot, 1 - p_hot)
    answered = p_err < C_A
    # === STUB
    #| p_hot = ...      # TODO: probability that F exceeds F_HOT, per pixel, with se_smooth
    #| p_err = ...      # TODO: probability that the more probable class is wrong
    #| answered = ...   # TODO: boolean map of the pixels that are classified
    # <<< END
    hot = dict(frac_abstained=float(1 - answered.mean()))
    if answered.any():
        hot["error_claimed"] = float(p_err[answered].mean())
    if truth is not None and answered.any():
        wrong = (p_hot > 0.5) != (truth > F_HOT)
        hot.update(error_all=float(wrong.mean()), error_answered=float(wrong[answered].mean()),
                   cost_rule=float(np.mean(np.where(answered, wrong, C_A))))
        print(f"hot spot (F > {F_HOT}): abstained {hot['frac_abstained']:.1%}; error rate of all pixels {hot['error_all']:.3f},"
              f" of the answered ones {hot['error_answered']:.3f} (claimed {hot['error_claimed']:.3f}); cost {hot['cost_rule']:.3f} against {hot['error_all']:.3f}")
    else:
        print(f"hot spot (F > {F_HOT}): abstained {hot['frac_abstained']:.1%}; nothing to score against")
    own["hot"] = hot
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - With the per-pixel standard error, do the reported pixels have the error they claim? Explain what the rule selected.
# - How many frames see each ground point in your flights? What does that say about a per-pixel uncertainty map estimated from the scatter alone?
# - Which of your pixels should be abstained from for reasons no frame-to-frame scatter can show (saturation, shadow, the edge of the field of view)?

# %% [markdown] solution
# **Pointers.** In the stand-in every pixel has nearly the same true standard error (0.25 to 0.28: the scene is almost uniformly bright), and six frames estimate a standard deviation to about 30 %. A rule that keeps the pixels with a small *estimated* standard error therefore keeps the pixels whose scatter happened to come out low: 53 % are reported with a claimed error of 0.19, and their actual error is 0.26, the same as that of the pixels left out. The rule selected on the noise of the uncertainty estimate, and the selection made the reported uncertainties too small by a quarter. This is the overconfident posterior of A2, produced by selection instead of by a missing budget term. With the smoothed standard error the claim and the error agree, and the honest finding is that abstaining at 0.25 removes 93 % of the map: with six frames the tolerance is met almost nowhere, and no pixel-picking changes that. Fitting one variance model to all pixels is the pooling of Week 1.10 applied to variances.
#
# For the hot spot the rule does what it should: about a quarter of the pixels, those near the edge of the spot, are left undecided, and the error rate of the rest falls from 7.5 % to below 2 %. The claimed error probability (4.9 %) is larger than the realised rate (1.8 %). The probability $\Phi\big((\bar F - F_\text{hot})/\text{se}\big)$ is a posterior under a flat prior, and it is calibrated only for truths spread evenly around the threshold. Most of the stand-in map is background at $F = 1.0$, two standard errors below the threshold: a background pixel whose mean lands near 1.5 is a noise excursion, not a truth near 1.5, and the flat prior cannot know that. A prior fitted to the map (Week 1.10) would sharpen the rule and abstain less. Causes of abstention that the scatter cannot show (a clipped continuum signal, a shadow edge moving between frames, the corners where the band depth is least certain) need their own flags: they are gross errors or biases, not variance.
#
# All numbers in this cell are those of the synthetic stand-in. With your own frames there is no truth map, the comparison of claimed and realised error is not available, and the first prompt has to be answered from a surface whose $F$ you know (bare soil, a panel).

# %% [markdown]
# ## Save the results

# %%
save_results(results)
