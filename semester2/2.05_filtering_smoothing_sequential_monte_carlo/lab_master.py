# %% [markdown]
# # Lab 2.5 — Filtering, smoothing and sequential Monte Carlo on a drifting band depth
#
# **Practice, 5.5 h.** Part A, from scratch in numpy: the Kalman filter as recursive regression; the band depth tracked between looks at a reference; the Rauch–Tung–Striebel smoother and what it recovers after the flight; a bootstrap particle filter, its weight degeneracy and what resampling does; an ensemble Kalman filter; looks at the reference that are sometimes wrong. Then the library, `dynamax`: the same filter and smoother, and an extended and an unscented filter on the raw signals of the two cameras. Part B: your own reference series, illumination and dark frames.
#
# The flight of Part A is a **teaching model**: the band depth follows a straight line whose slope wanders, with a process noise that is **assumed**, and the reference is seen every five minutes. The structure carries over to a real flight; the numbers (process noise above all) have to come from your own reference series.
#
# **Sprint week.** The minimum viable week ends at the first checkpoint (A1). A4 to A6 can be read in the solved notebook if time is short; A2, A3 and Part B are the parts that matter for your own flights.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.5` marks it.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results

rng = np.random.default_rng(25)
np.set_printoptions(precision=4, suppress=True)
results = {}

# Units of Part A. The state is x = (delta, v): delta is the deviation of the band depth from its nominal
# value, in percent of the depth (delta = 100 (d / 0.40 - 1)); v is its rate in percent per minute.
REQ = 0.147          # requirement on the band depth, percent (Week 1.7)
RATE = 0.09          # drift of the reference ratio, percent per minute (Week 1.8)
S_LOOK = 0.05        # standard uncertainty of one look at the reference, percent (about 120 pixel-frames at 0.556 %)
DT = 1.0 / 6.0       # time step, minutes (one frame of the canopy every 10 s)
T_END = 20.0         # length of the flight, minutes
K = int(round(T_END / DT)) + 1
TIME = DT * np.arange(K)
LOOK_EVERY = 30      # the reference is in view every 30 steps: every 5 minutes
LOOKS = np.arange(0, K, LOOK_EVERY)
QC = 4e-4            # ASSUMED spectral density of the rate's random walk, (percent per minute)^2 per minute

def trend_model(dt, qc):
    """Local linear trend: delta' = delta + dt v, v' = v, driven by white noise of density qc on the rate."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = qc * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    return F, Q

F_TREND, Q_TREND = trend_model(DT, QC)
H_DEPTH = np.array([[1.0, 0.0]])                       # a look observes the depth, not the rate
R_LOOK = np.array([[S_LOOK**2]])
M_INIT = np.array([0.0, RATE])                         # prior: the atmospheric model, good to 1 % (Week 1.9),
P_INIT = np.diag([1.0**2, 0.05**2])                    # and the sun-angle rate of Week 1.8, good to 0.05 % per minute

def simulate_flights(n_flights, rng, looks=LOOKS, F=F_TREND, Q=Q_TREND, m0=M_INIT, P0=P_INIT, s=S_LOOK):
    """Truth x (K, n_flights, 2) drawn from the model, and looks y (K, n_flights, 1) with nan where no look."""
    Lq = np.linalg.cholesky(Q)
    x = np.empty((K, n_flights, 2))
    x[0] = m0 + rng.standard_normal((n_flights, 2)) @ np.linalg.cholesky(P0).T
    for k in range(1, K):
        x[k] = x[k - 1] @ F.T + rng.standard_normal((n_flights, 2)) @ Lq.T
    y = np.full((K, n_flights, 1), np.nan)
    y[looks, :, 0] = x[looks, :, 0] + s * rng.standard_normal((len(looks), n_flights))
    return x, y

print(f"{K} steps of {60 * DT:.0f} s; looks at minutes {TIME[LOOKS]}; rate wanders by {np.sqrt(QC * 5):.3f} % per minute in 5 minutes")

# %% [markdown]
# ## A1. The Kalman filter is recursive Bayesian regression
#
# Week 1.9, for weights $\mathbf w \sim \mathcal N(\mathbf m, P)$ and data $\mathbf y = X\mathbf w + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, R)$:
#
# $$P_\text{new} = \big(P^{-1} + X^\top R^{-1}X\big)^{-1}, \qquad \mathbf m_\text{new} = P_\text{new}\big(P^{-1}\mathbf m + X^\top R^{-1}\mathbf y\big) .$$
#
# The notes turn this into the **gain form**, which inverts a matrix of the size of the observation instead of the size of the state:
#
# $$\mathbf v = \mathbf y - H\mathbf m, \quad S = HPH^\top + R, \quad K = PH^\top S^{-1}, \quad \mathbf m_\text{new} = \mathbf m + K\mathbf v, \quad P_\text{new} = (I - KH)P .$$
#
# Between two observations the state moves: $\mathbf x_k = F\mathbf x_{k-1} + \mathbf q$, $\mathbf q \sim \mathcal N(0, Q)$, so $\mathbf m^- = F\mathbf m$, $P^- = FPF^\top + Q$.
#
# 1. Implement `kf_predict` and `kf_update`. Write them so that `m` may be one state `(nx,)` or a batch `(M, nx)` (use `m @ F.T`); the update also returns the innovation $\mathbf v$, its covariance $S$ and the log density $\log\mathcal N(\mathbf v; 0, S)$.
# 2. **Checkpoint 1.** Eleven looks at the reference, one every two minutes, and a straight line $\delta(t) = a + bt$: static state $\mathbf w = (a, b)$, $F = I$, $Q = 0$, $H_k = (1, t_k)$. Run the filter over the looks and compare with the batch posterior of Week 1.9 computed from all eleven at once.

# %%
def kf_predict(m, P, F, Q):
    """Push N(m, P) through x' = F x + q, q ~ N(0, Q)."""
    # >>> SOLUTION
    return m @ F.T, F @ P @ F.T + Q
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kf_update(m, P, y, H, R):
    """Condition N(m, P) on y = H x + r, r ~ N(0, R). Returns (m_new, P_new, v, S, log N(v; 0, S))."""
    # >>> SOLUTION
    v = y - m @ H.T
    S = H @ P @ H.T + R
    S_inv = np.linalg.inv(S)
    gain = P @ H.T @ S_inv
    A = np.eye(len(P)) - gain @ H
    P_new = A @ P @ A.T + gain @ R @ gain.T            # Joseph form: equal to (I - KH) P, and symmetric by construction
    log_lik = -0.5 * (np.sum((v @ S_inv) * v, axis=-1) + np.linalg.slogdet(2 * np.pi * S)[1])
    return m + v @ gain.T, P_new, v, S, log_lik
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kalman_filter(y, F, Q, H, R, m0, P0):
    """Kalman filter over y of shape (K, ny) or (K, M, ny); rows of nan are steps without an observation.

    N(m0, P0) is the prior of the state at step 0, before y[0]. H and R may carry a leading time axis.
    Returns a dict: mf, Pf (filtered), mp, Pp (predicted, before the update of the same step), ll (log likelihood),
    nis (normalised innovation squared, v' S^-1 v, at the steps with an observation).
    """
    n_steps, nx = len(y), len(m0)
    at = lambda A, k: A[k] if A.ndim == 3 else A
    m, P = np.broadcast_to(m0, y.shape[1:-1] + (nx,)).astype(float), np.array(P0, float)
    out = dict(mf=np.empty((n_steps,) + m.shape), Pf=np.empty((n_steps, nx, nx)), mp=np.empty((n_steps,) + m.shape),
               Pp=np.empty((n_steps, nx, nx)), ll=np.zeros(m.shape[:-1]), nis=[])
    for k in range(n_steps):
        if k > 0:
            m, P = kf_predict(m, P, F, Q)
        out["mp"][k], out["Pp"][k] = m, P
        if not np.isnan(y[k]).all():
            m, P, v, S, ll = kf_update(m, P, y[k], at(H, k), at(R, k))
            out["ll"] = out["ll"] + ll
            out["nis"].append(np.sum((v @ np.linalg.inv(S)) * v, axis=-1))
        out["mf"][k], out["Pf"][k] = m, P
    out["nis"] = np.array(out["nis"])
    return out

def blr_posterior(X, y, sigma, m0, V0):
    """Week 1.9: batch posterior of the weights for y = X w + noise of standard deviation sigma."""
    V0_inv = np.linalg.inv(V0)
    VN = np.linalg.inv(V0_inv + X.T @ X / sigma**2)
    return VN @ (V0_inv @ m0 + X.T @ y / sigma**2), VN

t_line = 2.0 * np.arange(11)
X_line = np.column_stack([np.ones(11), t_line])
y_line = 0.30 + RATE * t_line + S_LOOK * rng.standard_normal(11)
m0_line, P0_line = np.array([0.0, 0.0]), np.diag([1.0**2, 0.2**2])

m_batch, V_batch = blr_posterior(X_line, y_line, S_LOOK, m0_line, P0_line)
# >>> SOLUTION
rec = kalman_filter(y_line[:, None], np.eye(2), np.zeros((2, 2)), X_line[:, None, :], R_LOOK, m0_line, P0_line)
# === STUB
#| rec = ...   # TODO: the Kalman filter over y_line with F = I, Q = 0 and H_k = (1, t_k)
# <<< END
m_rec, V_rec = rec["mf"][-1], rec["Pf"][-1]
sd_slope = np.sqrt(rec["Pf"][:, 1, 1])
results["a1"] = dict(diff_mean=float(np.max(np.abs(m_rec - m_batch))), diff_cov=float(np.max(np.abs(V_rec - V_batch))),
                     slope=float(m_rec[1]), sd_slope_after=[float(sd_slope[i]) for i in (1, 4, 10)],
                     sd_slope_batch=float(np.sqrt(V_batch[1, 1])), sd_level_end=float(np.sqrt(X_line[-1] @ V_rec @ X_line[-1])))
print(f"recursive against batch: largest difference of the mean {results['a1']['diff_mean']:.1e}, of the covariance {results['a1']['diff_cov']:.1e}")
print(f"slope {m_rec[1]:.4f} % per minute; its sd after 2, 5 and 11 looks: {sd_slope[1]:.4f}, {sd_slope[4]:.4f}, {sd_slope[10]:.4f}")
print(f"sd of the fitted depth at the last look: {results['a1']['sd_level_end']:.4f} %")

# %% [markdown]
# **Stop and explain.** The recursive result equals the batch result to rounding. Which property of the model makes that possible, and what is the state of the filter after the fifth look, in the vocabulary of Week 1.9?

# %% [markdown] solution
# **Answer.** The observations are conditionally independent given the weights, so the likelihood factorises and Bayes' rule can be applied one factor at a time: the posterior after five looks is the prior for the sixth. Because prior and likelihood are Gaussian, that posterior is described completely by a mean and a covariance, and nothing else about the first five looks needs to be kept: $(\mathbf m, P)$ is a sufficient statistic. The Kalman update is the regression update of Week 1.9 with $X = H_k$ (one row), rewritten with the matrix inversion lemma so that the matrix inverted is $S$ (here a number) instead of the $2\times2$ precision. Nothing is approximated; the order of the looks does not matter either.

# %% [markdown]
# ## A2. Tracking the depth between looks
#
# Now the depth moves between the looks. Model (assumed, see the top of the lab): local linear trend with process noise `QC` on the rate, a look of standard uncertainty 0.05 % every five minutes, and a frame of the canopy that needs a depth every 10 s.
#
# 1. Run the filter on one flight. Report the standard deviation of the depth just after and just before a look, and the fraction of the flight in which it exceeds the requirement of 0.147 %.
# 2. Over 1000 flights drawn from the model: the coverage of the filter's 95 % interval for the depth, the root-mean-square error just before a look, the same for the rule "hold the last look", and the mean normalised innovation squared (NIS), $\mathbf v^\top S^{-1}\mathbf v$.
# 3. Repeat with the wrong process noise: $Q = 0$ (the straight line of A1) and $100\,Q$.
# 4. The likelihood of the process noise: $\log p(y_{1:K} \mid q_c) = \sum_k \log\mathcal N(\mathbf v_k; 0, S_k)$. Evaluate it on a grid for every flight, and summed over the 1000.

# %%
N_FLIGHTS = 1000
x_true, y_obs = simulate_flights(N_FLIGHTS, rng)
Z95 = 1.959964

def track(y, qc):
    """Filter with the local linear trend of process-noise density qc."""
    # >>> SOLUTION
    F, Q = trend_model(DT, qc)
    return kalman_filter(y, F, Q, H_DEPTH, R_LOOK, M_INIT, P_INIT)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

kf = track(y_obs, QC)
sd_f = np.sqrt(kf["Pf"][:, 0, 0])                       # the same for every flight: it does not depend on the data
last_gap = np.arange(LOOKS[-2] + 1, LOOKS[-1])
before = LOOKS[1:] - 1                                  # the step just before each later look
err = kf["mf"][:, :, 0] - x_true[:, :, 0]
hold = np.empty_like(err)                               # "hold the last look"
for k in range(K):
    hold[k] = y_obs[LOOKS[LOOKS <= k][-1], :, 0] - x_true[k, :, 0]

def summary(f, x=x_true):
    e = f["mf"][:, :, 0] - x[:, :, 0]
    sd = np.sqrt(f["Pf"][:, 0, 0])
    return dict(coverage=float(np.mean(np.abs(e) < Z95 * sd[:, None])), nis=float(np.mean(f["nis"][1:])),
                sd_before_look=float(sd[before[-1]]), rmse_before_look=float(np.sqrt(np.mean(e[before[-1]] ** 2))))

results["a2"] = dict(sd_after_look=float(sd_f[LOOKS[-2]]), sd_before_look=float(sd_f[before[-1]]),
                     frac_over_req=float(np.mean(sd_f[LOOKS[1]:] > REQ)), minutes_within_req=float(DT * np.sum(sd_f[last_gap] <= REQ)),
                     right=summary(kf), hold_rmse_before_look=float(np.sqrt(np.mean(hold[before[-1]] ** 2))),
                     sd_rate_end=float(np.sqrt(kf["Pf"][-1, 1, 1])))
# >>> SOLUTION
results["a2"]["q_zero"] = summary(track(y_obs, 0.0))
results["a2"]["q_times_100"] = summary(track(y_obs, 100 * QC))
# === STUB
#| results["a2"]["q_zero"] = ...        # TODO: summary of the filter with qc = 0
#| results["a2"]["q_times_100"] = ...   # TODO: summary of the filter with qc = 100 QC
# <<< END
a = results["a2"]
print(f"sd of the depth: {a['sd_after_look']:.3f} % after a look, {a['sd_before_look']:.3f} % just before the next;"
      f" above {REQ} % for {100 * a['frac_over_req']:.0f} % of the flight (after the first gap)")
print(f"a look stays within the requirement for {a['minutes_within_req']:.1f} minutes; sd of the rate at the end {a['sd_rate_end']:.4f} % per minute")
print(f"hold the last look: rms error just before the last look {a['hold_rmse_before_look']:.3f} %")
print(f"{'process noise':>14s} {'coverage':>9s} {'mean NIS':>9s} {'sd before last look':>20s} {'rms error there':>16s}")
for label, key in (("right", "right"), ("zero", "q_zero"), ("100 x", "q_times_100")):
    r = a[key]
    print(f"{label:>14s} {r['coverage']:9.3f} {r['nis']:9.2f} {r['sd_before_look']:20.3f} {r['rmse_before_look']:16.3f}")

QC_GRID = QC * 10.0 ** np.linspace(-2, 2, 17)
# >>> SOLUTION
ll_grid = np.array([track(y_obs, q)["ll"] for q in QC_GRID])            # (grid, flights)
# === STUB
#| ll_grid = ...   # TODO: array (len(QC_GRID), N_FLIGHTS) of log likelihoods
# <<< END
i_true = int(np.argmin(np.abs(QC_GRID - QC)))
qc_hat_each = QC_GRID[np.argmax(ll_grid, axis=0)]
results["a2"].update(qc_hat_pooled=float(QC_GRID[np.argmax(ll_grid.sum(axis=1))]),
                     frac_flights_within_factor_3=float(np.mean(np.abs(np.log10(qc_hat_each / QC)) < 0.5)),
                     ll_drop_tenth_one_flight=float(np.median(ll_grid[i_true] - ll_grid[i_true - 4])),
                     ll_drop_tenfold_one_flight=float(np.median(ll_grid[i_true] - ll_grid[i_true + 4])))
print(f"\nmaximum-likelihood qc from {N_FLIGHTS} flights pooled: {results['a2']['qc_hat_pooled']:.1e} (truth {QC:.1e})")
print(f"from single flights: within a factor of 3 of the truth in {100 * results['a2']['frac_flights_within_factor_3']:.0f} % of flights;"
      f" median log-likelihood lost by a tenth of qc {results['a2']['ll_drop_tenth_one_flight']:.2f}, by ten times qc {results['a2']['ll_drop_tenfold_one_flight']:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(TIME, x_true[:, 0, 0], "k", lw=1, label="truth")
ax[0].fill_between(TIME, kf["mf"][:, 0, 0] - Z95 * sd_f, kf["mf"][:, 0, 0] + Z95 * sd_f, alpha=0.3, label="filter, 95 %")
ax[0].plot(TIME[LOOKS], y_obs[LOOKS, 0, 0], "o", ms=4, label="looks")
ax[0].set_xlabel("minutes"); ax[0].set_ylabel("depth deviation (%)"); ax[0].legend()
ax[1].plot(TIME, sd_f, label="filter"); ax[1].axhline(REQ, color="k", lw=0.6, ls="--")
ax[1].set_xlabel("minutes"); ax[1].set_ylabel("sd of the depth (%)"); ax[1].set_ylim(0, 0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) The filter's standard deviation is the same in all 1000 flights. Why, and what does that allow before the flight? (b) With $Q = 0$ the filter is the recursive regression of A1 and its intervals fail. Which result of Week 1.9 is this, and which printed number would have warned you on a real flight, where the truth is not available? (c) What does a single flight say about the process noise?

# %% [markdown] solution
# **Answer.** (a) In the linear-Gaussian model the covariance recursion contains $F$, $Q$, $H$, $R$ and the times of the looks, but not the observations. The uncertainty of the depth at every moment of a planned flight can therefore be computed at the desk: here a look is good for 3.3 minutes, and a plan with a look every five minutes leaves the last minute and a half of each gap above the requirement in real time. (b) It is misspecification: the model says the rate never changes, every look makes the filter more certain of the line, the gain falls towards zero and the filter stops listening to the data while the true rate wanders away. The width follows the model's own information, not the actual errors: it states 0.06 % where the error is 0.32 %, and the coverage is 70 %. The warning that needs no truth is the normalised innovation squared: the look just taken is compared with its own prediction, and a mean of 7.6 where 1 is expected (one observed component) says the predictions are worse than claimed. With a process noise a hundred times too large the filter is safe and wasteful: the coverage is too high, the depth before a look is stated eight times less precisely than it is known, and the error itself is only slightly larger, because a filter that distrusts its model still follows the looks. (c) Little. Five looks give four innovations that carry information on the process noise; a tenth of the true value costs 1.4 units of log likelihood in the median flight and ten times the true value 2.0 (with other seeds for the 1000 flights the first of these medians lies between 1.0 and 1.4), and only half of the single flights put the maximum within a factor of three of the truth. The process noise is the number in this model that most needs pooling over flights (Week 1.10) or a denser reference series.

# %% [markdown]
# ## A3. The smoother: what the flight knows afterwards
#
# After landing, every look is available for every frame. The Rauch–Tung–Striebel smoother runs backwards over the stored filter output:
#
# $$G_k = P_kF^\top\big(P^-_{k+1}\big)^{-1}, \qquad \mathbf m^s_k = \mathbf m_k + G_k\big(\mathbf m^s_{k+1} - \mathbf m^-_{k+1}\big), \qquad P^s_k = P_k + G_k\big(P^s_{k+1} - P^-_{k+1}\big)G_k^\top .$$
#
# 1. Implement `rts_smoother` (batch-friendly in the mean, as before).
# 2. Check it on one flight against `batch_posterior`, which conditions the joint normal distribution of the whole path on the five looks in one step (the evidence form of Week 1.9).
# 3. Over the 1000 flights: the largest standard deviation inside a gap, the coverage, and the root-mean-square error in the middle of a gap for filter and smoother.
# 4. **The dark level.** Assumed: the dark level of a camera is a random walk with density $q_b = 0.2$ DN$^2$ per minute (it follows the sensor temperature), measured to 0.06 DN with the lens covered before take-off and after landing. Use the same two functions with a one-dimensional state and report the standard deviation in mid-flight, filtered and smoothed.

# %%
def rts_smoother(f, F):
    """Rauch-Tung-Striebel smoother over the output of kalman_filter. Returns (ms, Ps)."""
    # >>> SOLUTION
    ms, Ps = f["mf"].copy(), f["Pf"].copy()
    for k in range(len(ms) - 2, -1, -1):
        G = f["Pf"][k] @ F.T @ np.linalg.inv(f["Pp"][k + 1])
        ms[k] = f["mf"][k] + (ms[k + 1] - f["mp"][k + 1]) @ G.T
        Ps[k] = f["Pf"][k] + G @ (Ps[k + 1] - f["Pp"][k + 1]) @ G.T
    return ms, Ps
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def batch_posterior(y, F, Q, H, R, m0, P0):
    """Posterior of the whole path at once: the joint prior of (x_0 .. x_K-1) conditioned on the looks in y (K, 1)."""
    n_steps, nx = len(y), len(m0)
    mean = np.empty((n_steps, nx)); C = np.zeros((n_steps, nx, n_steps, nx))
    mean[0], C[0, :, 0, :] = m0, P0
    for k in range(1, n_steps):
        mean[k] = F @ mean[k - 1]
        C[k, :, k, :] = F @ C[k - 1, :, k - 1, :] @ F.T + Q
    for j in range(n_steps):                       # Cov(x_j, x_k) = Cov(x_j, x_j) (F^T)^(k - j)
        for k in range(j + 1, n_steps):
            C[j, :, k, :] = C[j, :, k - 1, :] @ F.T
            C[k, :, j, :] = C[j, :, k, :].T
    C = C.reshape(n_steps * nx, n_steps * nx)
    seen = np.flatnonzero(~np.isnan(y[:, 0]))
    A = np.zeros((len(seen), n_steps * nx))
    for i, k in enumerate(seen):
        A[i, k * nx:(k + 1) * nx] = H[0]
    S = A @ C @ A.T + R[0, 0] * np.eye(len(seen))  # covariance of the looks: the "evidence" of Week 1.9
    gain = C @ A.T @ np.linalg.inv(S)
    m_post = mean.ravel() + gain @ (y[seen, 0] - A @ mean.ravel())
    return m_post.reshape(n_steps, nx), (C - gain @ A @ C).reshape(n_steps, nx, n_steps, nx)

ms, Ps = rts_smoother(kf, F_TREND)
sd_s = np.sqrt(Ps[:, 0, 0])
one = track(y_obs[:, 0], QC)
ms_one, Ps_one = rts_smoother(one, F_TREND)
m_b, C_b = batch_posterior(y_obs[:, 0], F_TREND, Q_TREND, H_DEPTH, R_LOOK, M_INIT, P_INIT)
mid = LOOKS[:-1] + LOOK_EVERY // 2                        # the middle of each gap
err_s = ms[:, :, 0] - x_true[:, :, 0]
results["a3"] = dict(diff_mean=float(np.max(np.abs(ms_one - m_b))),
                     diff_cov=float(np.max(np.abs(Ps_one - np.einsum("kakb->kab", C_b)))),
                     sd_max_in_gaps=float(sd_s[LOOKS[0]:LOOKS[-1]].max()), sd_at_look=float(sd_s[LOOKS[2]]),
                     sd_end=float(sd_s[-1]), sd_filter_end=float(sd_f[-1]), frac_over_req=float(np.mean(sd_s > REQ)),
                     coverage=float(np.mean(np.abs(err_s) < Z95 * sd_s[:, None])),
                     rmse_mid_filter=float(np.sqrt(np.mean(err[mid] ** 2))), rmse_mid_smoother=float(np.sqrt(np.mean(err_s[mid] ** 2))),
                     sd_rate_mid_filter=float(np.sqrt(kf["Pf"][mid[2], 1, 1])), sd_rate_mid_smoother=float(np.sqrt(Ps[mid[2], 1, 1])))
a = results["a3"]
print(f"smoother against the batch posterior of the whole path: mean {a['diff_mean']:.1e}, covariance {a['diff_cov']:.1e}")
print(f"smoother: largest sd inside the gaps {a['sd_max_in_gaps']:.3f} %, at an interior look {a['sd_at_look']:.3f} %, at the last step {a['sd_end']:.3f} %"
      f" (filter there {a['sd_filter_end']:.3f} %)")
print(f"fraction of the flight above {REQ} %: {a['frac_over_req']:.2f};  coverage over {N_FLIGHTS} flights {a['coverage']:.3f}")
print(f"rms error in the middle of a gap: filter {a['rmse_mid_filter']:.3f} %, smoother {a['rmse_mid_smoother']:.3f} %")
print(f"sd of the rate in the middle of the third gap: filter {a['sd_rate_mid_filter']:.4f}, smoother {a['sd_rate_mid_smoother']:.4f} % per minute")

Q_DARK, S_DARK = 0.2, 0.06
# >>> SOLUTION
y_dark = np.full((K, 1), np.nan)
y_dark[[0, K - 1], 0] = 100.0                              # the values do not matter for the covariances
f_dark = kalman_filter(y_dark, np.eye(1), np.array([[Q_DARK * DT]]), np.eye(1), np.array([[S_DARK**2]]), np.array([100.0]), np.array([[25.0]]))
_, Ps_dark = rts_smoother(f_dark, np.eye(1))
sd_dark_filter, sd_dark_smoother = float(np.sqrt(f_dark["Pf"][K // 2, 0, 0])), float(np.sqrt(Ps_dark[K // 2, 0, 0]))
# === STUB
#| sd_dark_filter = ...     # TODO: filtered sd of the dark level in mid-flight (prior N(100, 5^2) DN, looks at the first and last step)
#| sd_dark_smoother = ...   # TODO: the smoothed sd there
# <<< END
results["a3"].update(sd_dark_filter=sd_dark_filter, sd_dark_smoother=sd_dark_smoother)
print(f"dark level in mid-flight: filter {sd_dark_filter:.3f} DN, smoother {sd_dark_smoother:.3f} DN")

plt.figure(figsize=(5.5, 3.2))
plt.plot(TIME, sd_f, label="filter"); plt.plot(TIME, sd_s, label="smoother"); plt.axhline(REQ, color="k", lw=0.6, ls="--")
plt.xlabel("minutes"); plt.ylabel("sd of the depth (%)"); plt.ylim(0, 0.3); plt.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** (a) Where does the smoother gain most, where nothing, and why? (b) The smoothed standard deviation of the dark level in mid-flight is $1/\sqrt2$ of the filtered one. Derive both numbers by hand. (c) Which of the two curves belongs in the uncertainty budget of a fluorescence map processed after the flight?

# %% [markdown] solution
# **Answer.** (a) At the last step the smoother and the filter are the same thing: there is no later observation. The gain is largest just before a look, where the filter has been extrapolating for five minutes and the smoother interpolates between two looks and knows the rate on both sides. The rate itself gains most of all: the filter learns the rate over a gap only when the gap closes. (b) A random walk with density $q_b$ has variance $q_bt$ after a time $t$: at 10 minutes, $\sqrt{0.2\times10} = 1.41$ DN, plus the negligible 0.06 DN of the first measurement. Smoothed, the walk is pinned at both ends, a Brownian bridge with variance $q_b\,t(T - t)/T$: at mid-flight $q_bT/4$, $\sqrt{0.2\times20/4} = 1.00$ DN. The same follows from combining two independent estimates of the mid-flight level, one extrapolated forwards from take-off and one backwards from landing, each with variance 2 DN$^2$: precisions add. (c) The smoother's, if the map is made after the flight from all the data, which is the normal case. The filter's curve is the budget of a product delivered in real time, and of any decision taken during the flight.

# %% [markdown]
# ## A4. A particle filter, and why its weights degenerate
#
# A particle filter represents the filtering distribution by $N$ weighted samples and needs nothing of the model except the ability to simulate the dynamics and to evaluate the likelihood of a look. The **bootstrap** filter proposes from the dynamics:
#
# 1. move every particle: $\mathbf x^{(i)}_k \sim p(\mathbf x_k \mid \mathbf x^{(i)}_{k-1})$;
# 2. at a look, multiply the weights by the likelihood, $w^{(i)}_k \propto w^{(i)}_{k-1}\,p(y_k \mid \mathbf x^{(i)}_k)$, and normalise;
# 3. if the effective sample size $N_\text{eff} = 1/\sum_i (w^{(i)})^2$ (Kish, Week 1.13) is below $N/2$: resample $N$ particles with probabilities $w^{(i)}$ and set all weights to $1/N$.
#
# Implement `systematic_resample` and `bootstrap_pf`. On the first flight of A2, where the Kalman filter is exact:
# - without resampling ($N = 2000$): the effective sample size after each of the five looks;
# - with resampling: the same, and the number of distinct ancestors at step 0 of the particles alive at the end;
# - the notes derive, for particles drawn from $\mathcal N(m, P)$ and a look of standard deviation $s$ with innovation $v = y - m$: $N_\text{eff}/N \to \dfrac{s\sqrt{2P + s^2}}{P + s^2}\exp\Big(-\dfrac{v^2P}{(P + s^2)(2P + s^2)}\Big)$. Implement it as `ess_fraction` and evaluate it with the Kalman filter's predicted variance and innovation at each look;
# - the error of the particle filter's mean of the depth at the last step, in units of the Kalman standard deviation there, for $N = 100$, 1000 and 10 000 (root mean square over 20 runs).

# %%
def systematic_resample(w, rng):
    """Indices of the resampled particles: one uniform number, N evenly spaced points on the cumulative weights."""
    # >>> SOLUTION
    n = len(w)
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def gaussian_loglik(y, x, s=S_LOOK):
    """Log likelihood of one look y for particles x (N, 2), up to a constant."""
    return -0.5 * ((y - x[:, 0]) / s) ** 2

def bootstrap_pf(y, n_particles, rng, resample=True, loglik=gaussian_loglik, F=F_TREND, Q=Q_TREND, m0=M_INIT, P0=P_INIT):
    """Bootstrap particle filter over y (K, 1). Returns a dict: mean (K, 2), sd (K, 2), ess (at the looks, before
    resampling), ancestors (index at step 0 of each final particle)."""
    n_steps = len(y)
    Lq = np.linalg.cholesky(Q)
    x = m0 + rng.standard_normal((n_particles, 2)) @ np.linalg.cholesky(P0).T
    logw = np.full(n_particles, -np.log(n_particles))
    ancestors = np.arange(n_particles)
    out = dict(mean=np.empty((n_steps, 2)), sd=np.empty((n_steps, 2)), ess=[])
    for k in range(n_steps):
        # >>> SOLUTION
        if k > 0:
            x = x @ F.T + rng.standard_normal((n_particles, 2)) @ Lq.T
        if not np.isnan(y[k, 0]):
            logw = logw + loglik(y[k, 0], x)
            logw = logw - (logw.max() + np.log(np.sum(np.exp(logw - logw.max()))))
            w = np.exp(logw)
            ess = 1.0 / np.sum(w**2)
            out["ess"].append(float(ess))
            if resample and ess < n_particles / 2:
                idx = systematic_resample(w, rng)
                x, ancestors = x[idx], ancestors[idx]
                logw = np.full(n_particles, -np.log(n_particles))
        # === STUB
        #| # TODO: move the particles (k > 0); at a look: update and normalise logw, append the effective sample
        #| #       size to out["ess"], and resample x and ancestors if asked for and if it is below n_particles / 2
        #| raise NotImplementedError("TODO")
        # <<< END
        w = np.exp(logw)
        out["mean"][k] = w @ x
        out["sd"][k] = np.sqrt(w @ (x - out["mean"][k]) ** 2)
    out["ancestors"] = ancestors
    return out

def ess_fraction(P, s, v):
    """Large-N limit of N_eff / N after one look: prior variance P of the observed component, look sd s, innovation v."""
    # >>> SOLUTION
    return s * np.sqrt(2 * P + s**2) / (P + s**2) * np.exp(-v**2 * P / ((P + s**2) * (2 * P + s**2)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

y_one = y_obs[:, 0]
N_PF = 2000
pf_sis = bootstrap_pf(y_one, N_PF, rng, resample=False)
pf = bootstrap_pf(y_one, N_PF, rng)
P_pred_look = one["Pp"][LOOKS, 0, 0]                      # Kalman: variance of the depth predicted for each look
v_look = y_one[LOOKS, 0] - one["mp"][LOOKS, 0]            # and the innovation there
ess_theory = N_PF * ess_fraction(P_pred_look, S_LOOK, v_look)
results["a4"] = dict(ess_no_resampling=pf_sis["ess"], ess_resampling=pf["ess"], n_ancestors=int(len(np.unique(pf["ancestors"]))),
                     ess_theory=ess_theory.tolist(), ess_frac_best_first=float(ess_fraction(P_pred_look[0], S_LOOK, 0.0)),
                     ess_frac_best_later=float(ess_fraction(P_pred_look[-1], S_LOOK, 0.0)),
                     err_sis_end=float(abs(pf_sis["mean"][-1, 0] - one["mf"][-1, 0]) / sd_f[-1]), err_by_n={})
print(f"effective sample size after each look, N = {N_PF}")
print("  without resampling:", np.round(pf_sis["ess"], 1))
print("  with resampling:   ", np.round(pf["ess"], 1))
print("  formula, per look: ", np.round(ess_theory, 1), f"  (at best, v = 0: {N_PF * results['a4']['ess_frac_best_first']:.0f} at the first look,"
      f" {N_PF * results['a4']['ess_frac_best_later']:.0f} at a later one)")
print(f"  distinct ancestors at step 0 of the final particles: {results['a4']['n_ancestors']}")
print(f"  without resampling, the final mean is off by {results['a4']['err_sis_end']:.2f} Kalman sd")
for n in (100, 1000, 10_000):
    # >>> SOLUTION
    dev = [(bootstrap_pf(y_one, n, rng)["mean"][-1, 0] - one["mf"][-1, 0]) / sd_f[-1] for _ in range(20)]
    # === STUB
    #| dev = ...   # TODO: 20 runs; (particle mean - Kalman mean) of the depth at the last step, over the Kalman sd there
    # <<< END
    results["a4"]["err_by_n"][str(n)] = float(np.sqrt(np.mean(np.square(dev))))
    print(f"  N = {n:6d}: rms deviation of the mean from the Kalman filter {results['a4']['err_by_n'][str(n)]:.3f} sd")

# %% [markdown]
# **An ensemble Kalman filter for comparison.** Same particles, different update: instead of weighting, every member is *moved* by a Kalman gain computed from the ensemble's own sample covariance, towards a perturbed copy of the observation:
#
# $$\mathbf x^{(i)} \leftarrow \mathbf x^{(i)} + \hat K\big(y + \varepsilon^{(i)} - H\mathbf x^{(i)}\big), \qquad \hat K = \hat CH^\top\big(H\hat CH^\top + R\big)^{-1}, \quad \varepsilon^{(i)} \sim \mathcal N(0, R) .$$
#
# Implement the update and compare, for $N = 30$ and 200 runs: the deviation of the final mean from the Kalman filter for both filters, and the ratio of the ensemble's final variance to the Kalman variance (its mean and its scatter over the runs).

# %%
def enkf(y, n_members, rng, F=F_TREND, Q=Q_TREND, H=H_DEPTH, R=R_LOOK, m0=M_INIT, P0=P_INIT):
    """Stochastic (perturbed-observation) ensemble Kalman filter. Returns the final ensemble (N, 2)."""
    Lq = np.linalg.cholesky(Q)
    x = m0 + rng.standard_normal((n_members, 2)) @ np.linalg.cholesky(P0).T
    for k in range(len(y)):
        if k > 0:
            x = x @ F.T + rng.standard_normal((n_members, 2)) @ Lq.T
        if not np.isnan(y[k, 0]):
            # >>> SOLUTION
            C = np.cov(x.T)
            gain = C @ H.T @ np.linalg.inv(H @ C @ H.T + R)
            y_pert = y[k] + np.sqrt(R[0, 0]) * rng.standard_normal((n_members, 1))
            x = x + (y_pert - x @ H.T) @ gain.T
            # === STUB
            #| raise NotImplementedError("TODO: sample covariance, gain, perturbed observations, shift of the members")
            # <<< END
    return x

N_SMALL, RUNS = 30, 200
dev_pf, dev_en, var_ratio = [], [], []
for _ in range(RUNS):
    dev_pf.append((bootstrap_pf(y_one, N_SMALL, rng)["mean"][-1, 0] - one["mf"][-1, 0]) / sd_f[-1])
    ens = enkf(y_one, N_SMALL, rng)
    dev_en.append((ens[:, 0].mean() - one["mf"][-1, 0]) / sd_f[-1])
    var_ratio.append(ens[:, 0].var(ddof=1) / sd_f[-1] ** 2)
results["a4"].update(err_pf_30=float(np.sqrt(np.mean(np.square(dev_pf)))), err_enkf_30=float(np.sqrt(np.mean(np.square(dev_en)))),
                     enkf_var_ratio_30=float(np.mean(var_ratio)), enkf_var_ratio_sd_30=float(np.std(var_ratio)))
print(f"N = {N_SMALL}: rms deviation from the Kalman mean: particle filter {results['a4']['err_pf_30']:.2f} sd, ensemble Kalman filter {results['a4']['err_enkf_30']:.2f} sd")
print(f"         ensemble variance over Kalman variance: mean {results['a4']['enkf_var_ratio_30']:.2f}, scatter from run to run {results['a4']['enkf_var_ratio_sd_30']:.2f}")

# %% [markdown]
# **Stop and explain.** (a) Without resampling one particle ends with nearly all the weight. Why is that unavoidable, and why is it worst when the looks are *good*? (b) Resampling restores the effective sample size. What does it cost? (c) Thirty ensemble members track the depth, thirty particles do not. What did the ensemble filter assume to achieve that?

# %% [markdown] solution
# **Answer.** (a) Without resampling the particles are draws from the *prior* of the whole path, and the weights are the likelihood of all looks so far: importance sampling with the prior as proposal, in a space whose dimension grows with every look. Each look multiplies the weights by a factor that varies strongly across particles, and the variance of a product of such factors grows geometrically. A look of 0.05 % against a prior of 1 % keeps a fraction $\sqrt2\,s/\sigma \approx 7\,\%$ of the particles at best (141 of 2000); the second look divides what is left again, and after five looks one particle is left. The better the look relative to the prediction, the fewer particles survive it: the bootstrap filter is at its worst with precise observations, which is the opposite of the Kalman filter. (b) Resampling discards the particles that the data have ruled out and duplicates the others, so that the computation is spent where the posterior is; each look then costs what the formula says for the *predictive* spread of 0.2 %: a factor of three at best, and more when the look falls far from its prediction (about nine at the fifth look of this flight, by the formula), instead of fourteen at best from the prior and a product of such factors without resampling. It adds Monte Carlo noise at the moment it is done (hence only when the effective sample size is low), and it destroys the past: the 2000 final particles descend from a few dozen of the initial ones, so the particle filter is a poor smoother and a poor estimator of anything that does not change, such as a fixed parameter. (c) That the update is linear and the distributions are described by mean and covariance. It never computes a weight, so it cannot degenerate, and thirty members are enough to estimate a $2\times2$ covariance. The price: it converges to the Kalman filter, not to the true posterior, when the model is not linear and Gaussian; and the sample covariance of a small ensemble is noisy. Here the variance stated by one run scatters by a quarter around the Kalman value. Its mean over the 200 runs is within a few percent of the Kalman value, and with a scatter of a quarter the mean of 200 runs is itself uncertain by 2 %, so this experiment cannot tell a deficit of that size from none. In systems where the ensemble is far smaller than the state the sampling error of the covariance makes the ensemble systematically too narrow, and that is corrected by inflation and localisation (Evensen, Vossepoel & van Leeuwen).

# %% [markdown]
# ## A5. Looks that are sometimes wrong
#
# Now the model leaves the Gaussian family. **Assumed:** one look in five is spoiled (a shadow edge on the panel, a person next to it), and a spoiled look has an error of standard deviation 2 % instead of 0.05 %. The likelihood is a mixture:
#
# $$p(y \mid \delta) = 0.8\,\mathcal N(y; \delta, 0.05^2) + 0.2\,\mathcal N(y; \delta, 2^2) .$$
#
# Compare, over 200 flights:
# - the Kalman filter that believes every look;
# - the Kalman filter told the right variance of a look, $0.8 \times 0.05^2 + 0.2 \times 2^2$, but not its shape;
# - the Kalman filter with a **gate**: a look whose normalised innovation squared exceeds 9 is rejected;
# - the bootstrap particle filter ($N = 2000$) with the mixture likelihood.
#
# Report the root-mean-square error just after a look (looks two to five), the standard deviation the filter states there, and the coverage of mean $\pm 1.96$ sd over all steps after the first look. Separately, for the flights whose first look was spoiled and for the others: the error of the gated filter and of the particle filter at the end of the flight.

# %%
P_BAD, S_BAD = 0.2, 2.0
N_MIX = 200
x_mix, y_mix = simulate_flights(N_MIX, rng)
bad = rng.random((len(LOOKS), N_MIX)) < P_BAD
y_mix[LOOKS, :, 0] = x_mix[LOOKS, :, 0] + np.where(bad, S_BAD, S_LOOK) * rng.standard_normal((len(LOOKS), N_MIX))

def mixture_loglik(y, x):
    """Log likelihood of one look under the two-component mixture, for particles x (N, 2)."""
    # >>> SOLUTION
    r = y - x[:, 0]
    return np.logaddexp(np.log(1 - P_BAD) + stats.norm.logpdf(r, 0, S_LOOK), np.log(P_BAD) + stats.norm.logpdf(r, 0, S_BAD))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def gated_filter(y, gate=9.0):
    """Kalman filter for one flight that rejects a look if its normalised innovation squared exceeds `gate`."""
    m, P = M_INIT.copy(), P_INIT.copy()
    mf, sd, rejected = np.empty(K), np.empty(K), 0
    for k in range(K):
        if k > 0:
            m, P = kf_predict(m, P, F_TREND, Q_TREND)
        if not np.isnan(y[k, 0]):
            # >>> SOLUTION
            m_new, P_new, v, S, _ = kf_update(m, P, y[k], H_DEPTH, R_LOOK)
            if v[0] ** 2 / S[0, 0] <= gate:
                m, P = m_new, P_new
            else:
                rejected += 1
            # === STUB
            #| raise NotImplementedError("TODO: update only if the normalised innovation squared is within the gate; count rejections")
            # <<< END
        mf[k], sd[k] = m[0], np.sqrt(P[0, 0])
    return mf, sd, rejected

def score(mean, sd, truth):
    """Rms error and mean stated sd just after looks two to five; coverage of mean +- 1.96 sd over all steps after the first look."""
    e, sd = mean - truth, np.broadcast_to(sd, mean.shape)
    return dict(rmse_after_look=float(np.sqrt(np.mean(e[LOOKS[1:]] ** 2))), sd_after_look=float(np.mean(sd[LOOKS[1:]])),
                coverage=float(np.mean(np.abs(e[1:]) < Z95 * sd[1:])))

truth_mix = x_mix[:, :, 0]
plain = kalman_filter(y_mix, F_TREND, Q_TREND, H_DEPTH, R_LOOK, M_INIT, P_INIT)
R_INFLATED = np.array([[(1 - P_BAD) * S_LOOK**2 + P_BAD * S_BAD**2]])
inflated = kalman_filter(y_mix, F_TREND, Q_TREND, H_DEPTH, R_INFLATED, M_INIT, P_INIT)
gated = [gated_filter(y_mix[:, j]) for j in range(N_MIX)]
mean_g, sd_g = np.array([g[0] for g in gated]).T, np.array([g[1] for g in gated]).T
pf_runs = [bootstrap_pf(y_mix[:, j], N_PF, rng, loglik=mixture_loglik) for j in range(N_MIX)]
mean_p, sd_p = np.array([p["mean"][:, 0] for p in pf_runs]).T, np.array([p["sd"][:, 0] for p in pf_runs]).T

first_bad = bad[0]
end_rmse = lambda mean, which: float(np.sqrt(np.mean((mean[-1] - truth_mix[-1])[which] ** 2)))
sd_innovation = np.sqrt(one["Pp"][LOOKS[-1], 0, 0] + S_LOOK**2)            # what the gate compares a later look with
results["a5"] = dict(plain=score(plain["mf"][:, :, 0], np.sqrt(plain["Pf"][:, 0, 0])[:, None], truth_mix),
                     inflated=score(inflated["mf"][:, :, 0], np.sqrt(inflated["Pf"][:, 0, 0])[:, None], truth_mix),
                     gated=score(mean_g, sd_g, truth_mix), particle=score(mean_p, sd_p, truth_mix),
                     n_first_bad=int(first_bad.sum()),
                     gated_rejections_first_bad=float(np.mean([gated[j][2] for j in np.flatnonzero(first_bad)])),
                     gated_rejections_first_good=float(np.mean([gated[j][2] for j in np.flatnonzero(~first_bad)])),
                     gated_rmse_end_first_bad=end_rmse(mean_g, first_bad), gated_rmse_end_first_good=end_rmse(mean_g, ~first_bad),
                     particle_rmse_end_first_bad=end_rmse(mean_p, first_bad), particle_rmse_end_first_good=end_rmse(mean_p, ~first_bad),
                     sd_inflated_look=float(np.sqrt(R_INFLATED[0, 0])), gate_halfwidth=float(3 * sd_innovation),
                     frac_spoiled_passing_gate=float(2 * stats.norm.cdf(3 * sd_innovation / np.sqrt(S_BAD**2 + sd_innovation**2 - S_LOOK**2)) - 1))
print(f"{'filter':>34s} {'rms error after a look %':>25s} {'stated sd there %':>18s} {'coverage':>9s}")
for label, key in (("Kalman, believes every look", "plain"), ("Kalman, right variance of a look", "inflated"),
                   ("Kalman with a gate at 3 sd", "gated"), ("particle filter, mixture", "particle")):
    r = results["a5"][key]
    print(f"{label:>34s} {r['rmse_after_look']:25.3f} {r['sd_after_look']:18.3f} {r['coverage']:9.3f}")
a = results["a5"]
print(f"\nthe gate at a later look is +-{a['gate_halfwidth']:.2f} %: {100 * a['frac_spoiled_passing_gate']:.0f} % of spoiled looks pass it")
print(f"{a['n_first_bad']} flights began with a spoiled look: the gated filter then rejected {a['gated_rejections_first_bad']:.1f} of the four later looks"
      f" on average ({a['gated_rejections_first_good']:.1f} in the other flights)")
print(f"  rms error at the end of the flight, first look spoiled: gated {a['gated_rmse_end_first_bad']:.3f} %, particle filter {a['particle_rmse_end_first_bad']:.3f} %")
print(f"  rms error at the end of the flight, first look good:    gated {a['gated_rmse_end_first_good']:.3f} %, particle filter {a['particle_rmse_end_first_good']:.3f} %")

# %% [markdown]
# **Stop and explain.** (a) Rank the four filters and say what each one got wrong or right. (b) The gate is the standard engineering remedy. Why does it fail precisely when the first look is spoiled? (c) For your own flights, is it non-linearity or non-Gaussian errors that would make you leave the Kalman filter?

# %% [markdown] solution
# **Answer.** (a) The filter that believes every look is pulled by a spoiled one by almost its full error and still states 0.05 %: its intervals cover two times in three. Giving it the right variance of a look makes its statements nearly honest and throws away the good looks' precision, because a Gaussian with a standard deviation of 0.9 % cannot say "usually very good, sometimes bad": it states 0.6 % after every look. The particle filter with the mixture likelihood has the smallest error, states on average 0.25 % (0.05 % after most looks, much more when a look disagrees with the prediction), and its intervals cover. The gate comes third, behind the filter that merely inflates the variance. (b) A gate compares a look with the filter's own prediction, and needs that prediction to be much sharper than the outliers. Two things go wrong here. Before a later look the prediction is good to 0.2 %, so the gate is $\pm0.66$ %, and a quarter of the spoiled looks (standard deviation 2 %) fall inside it and are then believed to 0.05 %. And at the first look the prediction is the prior, 1 % wide: most spoiled looks pass. The good looks that follow disagree with the resulting state by many of its standard deviations and are rejected *as outliers*: two of the four on average. The gate protects the error, and the flight ends 1.7 % off. A filter that can only say yes or no cannot revise an earlier yes; the particle filter keeps particles under the wide component and recovers at the next look. (c) Non-Gaussian errors. The dynamics of depth and dark level are linear and the observations nearly so (A6 puts a number on "nearly"); what the Gaussian family cannot represent is a reference that is occasionally not what it is assumed to be.

# %% [markdown]
# ## A6. The library: `dynamax`
#
# `dynamax` implements state-space models in JAX. Two uses here.
#
# **1. The same filter and smoother.** `lgssm_smoother` (which also returns the filtered moments) takes the parameters made by `make_lgssm_params` and an array of emissions. The library has no notion of a missing observation, but its parameters may vary in time: give the steps without a look an emission matrix of zero (and any emission, with unit variance), so that they carry no information. Each such step then adds $\log\mathcal N(0; 0, 1) = -\tfrac12\log 2\pi$ to the library's log likelihood. Compare means, covariances and log likelihood with A2 and A3. Expect agreement to about $10^{-6}$, not to rounding: the library adds $10^{-9}$ to the diagonal of every matrix it solves with.
#
# **2. The raw signals of the two cameras.** The ratio of A2 was formed by hand. The cameras record two signals, each proportional to the illumination, and the in-band one also to the depth. With $e$ the deviation of the illumination in percent and both signals normalised to their nominal values,
#
# $$y_\text{in} = \delta + e + \frac{\delta e}{100}, \qquad y_\text{out} = e \qquad \text{(percent)},$$
#
# each with noise $0.05/\sqrt2$ %. This is not linear in the state $(\delta, v, e)$. The **extended** filter linearises $h$ at the predicted mean; the **unscented** filter propagates $2n + 1$ sigma points through $h$. Run both on the five looks of one flight (time step 5 minutes; illumination a random walk, assumed density 0.01 %$^2$ per minute), twice: with the illumination known to 1 % beforehand, and from a **cold start** in which it is known to 30 % only (the exposure was set on site). The depth has its prior of 1 % in both. The truth is one prior standard deviation from the prior mean in depth and in illumination. Report the error of the depth after the first look in units of its stated standard deviation. A third update is given for comparison: `iterated_update` repeats the linearisation at the current estimate until it stops moving (Gauss–Newton), always starting from the same prior.
#
# If `dynamax` is not installed (`pip install dynamax`), this part is skipped and the checkpoints skip it too.

# %%
try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from dynamax.linear_gaussian_ssm.inference import lgssm_smoother, make_lgssm_params
    from dynamax.nonlinear_gaussian_ssm import ParamsNLGSSM, UKFHyperParams, extended_kalman_filter, unscented_kalman_filter
    HAVE_DYNAMAX = True
except ImportError as exc:                                  # the rest of the lab does not need the library
    HAVE_DYNAMAX = False
    print("dynamax is not available:", exc)

results["a6"] = dict(library="dynamax" if HAVE_DYNAMAX else "none")
if HAVE_DYNAMAX:
    seen = ~np.isnan(y_one[:, 0])
    # >>> SOLUTION
    H_t = np.where(seen[:, None, None], H_DEPTH[None], 0.0)
    R_t = np.where(seen[:, None, None], R_LOOK[None], 1.0)
    params = make_lgssm_params(jnp.array(M_INIT), jnp.array(P_INIT), jnp.array(F_TREND), jnp.array(Q_TREND), jnp.array(H_t), jnp.array(R_t))
    post = lgssm_smoother(params, jnp.array(np.nan_to_num(y_one)))
    ll_lib = float(post.marginal_loglik) + 0.5 * np.log(2 * np.pi) * np.sum(~seen)
    # === STUB
    #| H_t = ...      # TODO: (K, 1, 2): H_DEPTH at the looks, zero elsewhere
    #| R_t = ...      # TODO: (K, 1, 1): R_LOOK at the looks, one elsewhere
    #| params = ...   # TODO: make_lgssm_params(initial mean, initial covariance, F, Q, H_t, R_t), as jax arrays
    #| post = ...     # TODO: lgssm_smoother(params, emissions) with the nan replaced by zero
    #| ll_lib = ...   # TODO: the library's marginal_loglik, corrected for the steps without a look
    # <<< END
    results["a6"].update(diff_filter_mean=float(np.max(np.abs(np.asarray(post.filtered_means) - one["mf"]))),
                         diff_filter_cov=float(np.max(np.abs(np.asarray(post.filtered_covariances) - one["Pf"]))),
                         diff_smoother_mean=float(np.max(np.abs(np.asarray(post.smoothed_means) - ms_one))),
                         diff_smoother_cov=float(np.max(np.abs(np.asarray(post.smoothed_covariances) - Ps_one))),
                         ll_scratch=float(one["ll"]), ll_library=ll_lib)
    a = results["a6"]
    print(f"dynamax against the filter of A2: mean {a['diff_filter_mean']:.1e}, covariance {a['diff_filter_cov']:.1e}")
    print(f"dynamax against the smoother of A3: mean {a['diff_smoother_mean']:.1e}, covariance {a['diff_smoother_cov']:.1e}")
    print(f"log likelihood: from scratch {a['ll_scratch']:.6f}, library (corrected) {a['ll_library']:.6f}")

# %%
TAU = DT * LOOK_EVERY                                   # one step per look: 5 minutes
Q_E = 0.01                                              # ASSUMED density of the illumination's random walk, %^2 per minute
F3 = np.eye(3); F3[:2, :2] = trend_model(TAU, QC)[0]
Q3 = np.zeros((3, 3)); Q3[:2, :2] = trend_model(TAU, QC)[1]; Q3[2, 2] = Q_E * TAU
R2 = (S_LOOK**2 / 2) * np.eye(2)

def h_raw(z, xp=np):
    """Normalised signals of the two cameras, in percent, for the state z = (delta, v, e). xp is numpy or jax.numpy."""
    # >>> SOLUTION
    return xp.array([z[0] + z[2] + z[0] * z[2] / 100.0, z[2]])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def jac_raw(z):
    """Jacobian of h_raw at z."""
    # >>> SOLUTION
    return np.array([[1 + z[2] / 100.0, 0.0, 1 + z[0] / 100.0], [0.0, 0.0, 1.0]])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def iterated_update(m, P, y, R, n_iter=20):
    """Iterated extended update (Gauss-Newton on the posterior mode), always from the prior N(m, P)."""
    z = m.copy()
    for _ in range(n_iter):
        Hz = jac_raw(z)
        gain = P @ Hz.T @ np.linalg.inv(Hz @ P @ Hz.T + R)
        z = m + gain @ (y - h_raw(z) - Hz @ (m - z))
    Hz = jac_raw(z)
    gain = P @ Hz.T @ np.linalg.inv(Hz @ P @ Hz.T + R)
    return z, P - gain @ Hz @ P

def raw_flight(sd_e, rng):
    """One flight of five looks at the raw signals; depth and illumination start one prior sd from the prior mean."""
    z = np.array([1.0, RATE, -1.0 * sd_e])
    Lq = np.linalg.cholesky(Q3)
    truth, y = [], []
    for k in range(len(LOOKS)):
        if k > 0:
            z = F3 @ z + Lq @ rng.standard_normal(3)
        truth.append(z.copy())
        y.append(h_raw(z) + np.sqrt(R2[0, 0]) * rng.standard_normal(2))
    return np.array(truth), np.array(y)

results["a6"]["raw"] = {}
for label, sd_e in (("informative", 1.0), ("cold", 30.0)):
    truth3, y3 = raw_flight(sd_e, rng)
    m3, P3 = np.array([0.0, RATE, 0.0]), np.diag([1.0**2, 0.05**2, sd_e**2])
    row = dict(second_order_term=float(1.0 * sd_e / 100.0), noise=float(np.sqrt(R2[0, 0])))
    first = {"iterated": iterated_update(m3, P3, y3[0], R2)}
    if HAVE_DYNAMAX:
        F3_j = jnp.array(F3)
        p3 = ParamsNLGSSM(initial_mean=jnp.array(m3), initial_covariance=jnp.array(P3),
                          dynamics_function=lambda z: F3_j @ z, dynamics_covariance=jnp.array(Q3),
                          emission_function=lambda z: h_raw(z, jnp), emission_covariance=jnp.array(R2))
        # >>> SOLUTION
        ekf = extended_kalman_filter(p3, jnp.array(y3))
        ukf = unscented_kalman_filter(p3, jnp.array(y3), UKFHyperParams())
        # === STUB
        #| ekf = ...   # TODO: extended_kalman_filter(params, emissions)
        #| ukf = ...   # TODO: unscented_kalman_filter(params, emissions, UKFHyperParams())
        # <<< END
        for name, r in (("ekf", ekf), ("ukf", ukf)):
            first[name] = (np.asarray(r.filtered_means)[0], np.asarray(r.filtered_covariances)[0])
            row[f"z_last_{name}"] = float((np.asarray(r.filtered_means)[-1, 0] - truth3[-1, 0]) / np.sqrt(np.asarray(r.filtered_covariances)[-1, 0, 0]))
    for name, (m1, P1) in first.items():
        row[name] = dict(err=float(m1[0] - truth3[0, 0]), sd=float(np.sqrt(P1[0, 0])), z=float((m1[0] - truth3[0, 0]) / np.sqrt(P1[0, 0])),
                         minus_iterated=float(m1[0] - first["iterated"][0][0]))
    results["a6"]["raw"][label] = row
    print(f"\nillumination known to {sd_e:g} % beforehand: size of the neglected product term {row['second_order_term']:.2f} %, noise of a signal {row['noise']:.3f} %")
    print(f"{'after the first look':>24s} {'error of depth %':>17s} {'stated sd %':>12s} {'error / sd':>11s} {'minus iterated %':>17s}")
    for name, text in (("ekf", "extended (dynamax)"), ("ukf", "unscented (dynamax)"), ("iterated", "iterated, from scratch")):
        if name in row:
            print(f"{text:>24s} {row[name]['err']:17.4f} {row[name]['sd']:12.4f} {row[name]['z']:11.1f} {row[name]['minus_iterated']:17.4f}")
    if HAVE_DYNAMAX:
        print(f"{'after the fifth look':>24s} error / sd: extended {row['z_last_ekf']:.1f}, unscented {row['z_last_ukf']:.1f}")

# %% [markdown]
# **Stop and explain.** (a) The extended filter is excellent with one prior and wrong by many standard deviations with the other, on the same model. State the rule that separates the two cases in numbers. (b) The unscented filter, which is supposed to handle non-linearity better, gives the same wrong answer after the first look. Where are its sigma points? (c) What does the iteration do that the other two do not?

# %% [markdown] solution
# **Answer.** (a) Linearisation replaces $h$ by its tangent at the predicted mean. The error of that is the second-order term, here $\delta e/100$, whose size over the prior is $\sigma_\delta\sigma_e/100$; the tangent is adequate when this is small compared with the noise of the observation. With the illumination known to 1 % the term is 0.01 % against a noise of 0.035 %: the extended filter differs from the iterated update by 0.011 %, a fifth of the stated standard deviation. From the cold start it is 0.30 %, eight times the noise: the extended filter solves the linearised equations exactly, states the precision that a linear observation would have given, and is wrong by more than five of its own standard deviations. The rule is the one of Week 1.1 for the law of propagation: curvature times spread, against the scale that matters. (b) On the axes. The prior covariance is diagonal, so the sigma points are the mean and the mean displaced along $\delta$, $v$ or $e$ alone, and the product $\delta e$ is zero at every one of them (the prior means of $\delta$ and $e$ are zero). A sigma-point rule of this kind sees the curvature of $h$ along each principal axis of the covariance and no mixed term between uncorrelated components: here it reproduces the extended filter to every printed digit. "Unscented" is not a synonym for "safe with non-linearity". (c) It moves the point of linearisation to where the observation says the state is. The continuum signal fixes $e$ to 0.035 %; given $e$, the in-band signal is linear in $\delta$, and the tangent taken at the right $e$ is exact. Its stated standard deviation is also larger, 0.072 % against 0.050 %: with 30 % less light the in-band signal responds 30 % less to the depth, which the tangent at the prior mean does not know. Both library filters are back within one standard deviation at the fifth look for the same reason: after the first look $e$ is known and the next linearisation is taken in the right place. But the first statement they made was wrong, and a smoother run over their output would inherit it. A caution on the library: its extended filter has an option `num_iter`, which in the version used here (1.0.3) feeds the updated mean *and covariance* back as the prior of the next pass and so counts the look once per pass; it is not the iteration above. The practical conclusion for the two-camera system: once the exposure is known, the ratio filter of A2 loses nothing against the raw signals, and the extended filter would do; neither is to be started blind.

# %% [markdown]
# ## Part B — Your reference series, illumination and dark frames
#
# **Own data, about 1 h.** Needs `reference_series:` in the manifest (Week 1.8): repeated looks at a non-fluorescent reference with their times. The stand-in has eleven looks at one height over 20 minutes, one every two minutes. Each step degrades gracefully: without a series, or without dark frames, the corresponding results are absent.
#
# 1. **Process noise from your series.** The signal ratio $\rho$ of each look at the most common height and its standard uncertainty, in percent of the series mean. Profile the likelihood of $q_c$ on a grid with the filter of A2 (vague prior, stated in the code). Report the maximum and the largest $q_c$ whose log likelihood is within 1.92 of the maximum (an approximate 95 % upper limit).
# 2. **Validation on looks held out.** Keep every third look and hide the rest. With $q_c$ at its upper limit (the cautious choice), predict the hidden looks with the filter and with the smoother, and compare the errors with the stated uncertainties: $z = (y - \hat\delta)/\sqrt{P_{\delta\delta} + u_y^2}$.
# 3. **Illumination.** The same filter on the dark-corrected signal of the continuum camera: its rate at the end of the series.
# 4. **Dark level.** The dark frames of the calibration in file order, as a local-level model (random walk plus noise) per camera: the maximum-likelihood process noise and the smoothed level. Without time stamps, "per frame" is the only unit available.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
own = dict(standin=data.using_standin())
try:
    series = data.load_reference_series()
except Exception as exc:
    series = []
    print("no reference series:", exc)
try:
    levels = data.load_calibration()
except Exception as exc:
    levels = []
    print("no calibration:", exc)
dark_stacks = {}
for lv in levels:
    if lv.dark is not None and lv.camera not in dark_stacks:
        dark_stacks[lv.camera] = lv.dark
dark_mean = {cam: float(stack.mean()) for cam, stack in dark_stacks.items()}

def ratio_and_uncertainty(frames_in, frames_out, dark_in, dark_out):
    """Signal ratio of the panel and its standard uncertainty from the scatter over pixels and frames (Week 1.8)."""
    a, b = frames_in.astype(float) - dark_in, frames_out.astype(float) - dark_out
    rho = a.mean() / b.mean()
    return rho, rho * np.sqrt(a.var(ddof=1) / a.size / a.mean() ** 2 + b.var(ddof=1) / b.size / b.mean() ** 2)

def on_grid(t_min, y, u, dt=DT):
    """Place looks at times t_min (minutes) on a grid of step dt. Returns (times, y (K, 1) with nan, R (K, 1, 1), index of each look)."""
    idx = np.round((t_min - t_min[0]) / dt).astype(int)
    n = idx[-1] + 1
    y_grid, R_grid = np.full((n, 1), np.nan), np.ones((n, 1, 1))
    y_grid[idx, 0], R_grid[idx, 0, 0] = y, u**2
    return t_min[0] + dt * np.arange(n), y_grid, R_grid, idx

M_VAGUE, P_VAGUE = np.array([0.0, 0.0]), np.diag([5.0**2, 0.5**2])   # ASSUMED prior: within 5 % of the series mean, rate within 0.5 % per minute

def trend_filter(y_grid, R_grid, qc):
    F, Q = trend_model(DT, qc)
    return kalman_filter(y_grid, F, Q, H_DEPTH, R_grid, M_VAGUE, P_VAGUE), F

usable = False
if series:
    heights = np.array([e["height_m"] for e in series])
    values, counts = np.unique(heights[~np.isnan(heights)], return_counts=True) if np.any(~np.isnan(heights)) else (np.array([np.nan]), np.array([len(series)]))
    same = np.ones(len(series), bool) if np.isnan(values[0]) else heights == values[np.argmax(counts)]
    sel = [e for e, keep in zip(series, same) if keep and {"in", "out"} <= set(e["frames"])]
    t_look = np.array([e["time_s"] for e in sel]) / 60.0
    usable = len(sel) >= 6 and not np.any(np.isnan(t_look)) and np.all(np.diff(np.round((t_look - t_look[0]) / DT)) > 0)
    own["n_looks"] = len(sel)
if usable:
    d_in, d_out = dark_mean.get("in", 0.0), dark_mean.get("out", 0.0)
    if not dark_mean:
        print("no dark frames: the signals are used without dark correction")
    rho, u_rho = np.array([ratio_and_uncertainty(e["frames"]["in"], e["frames"]["out"], d_in, d_out) for e in sel]).T
    y_look, u_look = 100 * (rho / rho.mean() - 1), 100 * u_rho / rho.mean()
    t_grid, y_grid, R_grid, idx = on_grid(t_look, y_look, u_look)

    # 1. the likelihood of the process noise
    QC_OWN = 10.0 ** np.linspace(-7, -1, 25)
    # >>> SOLUTION
    ll_own = np.array([float(trend_filter(y_grid, R_grid, q)[0]["ll"]) for q in QC_OWN])
    qc_hat = float(QC_OWN[np.argmax(ll_own)])
    qc_up = float(QC_OWN[np.flatnonzero(ll_own >= ll_own.max() - 1.92)[-1]])
    # === STUB
    #| ll_own = ...   # TODO: log likelihood for each qc of QC_OWN
    #| qc_hat = ...   # TODO: the qc with the largest log likelihood
    #| qc_up = ...    # TODO: the largest qc whose log likelihood is within 1.92 of the maximum
    # <<< END
    full, F_own = trend_filter(y_grid, R_grid, qc_up)
    ms_full, Ps_full = rts_smoother(full, F_own)
    own.update(u_look=float(np.median(u_look)), minutes=float(t_look[-1] - t_look[0]), qc_hat=qc_hat, qc_upper=qc_up,
               qc_hat_at_grid_edge=bool(np.argmax(ll_own) == 0), ll_gain_over_smallest=float(ll_own.max() - ll_own[0]), ll_drop_at_part_a=float(ll_own.max() - np.interp(np.log10(QC), np.log10(QC_OWN), ll_own)),
               nis_mean=float(np.mean(full["nis"][2:])), rate_end=float(full["mf"][-1, 1]), sd_rate_end=float(np.sqrt(full["Pf"][-1, 1, 1])),
               rate_smoothed_mid=float(ms_full[len(ms_full) // 2, 1]))
    print(f"{len(sel)} looks over {own['minutes']:.0f} minutes; one look is good to {own['u_look']:.3f} %")
    print(f"process noise: maximum likelihood {qc_hat:.1e}{' (lower edge of the grid)' if own['qc_hat_at_grid_edge'] else ''},"
          f" better than the smallest value of the grid by {own['ll_gain_over_smallest']:.2f} in log likelihood; 95 % upper limit {qc_up:.1e}")
    print(f"  the value assumed in Part A ({QC:.0e}) loses {own['ll_drop_at_part_a']:.1f} in log likelihood")
    print(f"rate at the end of the series {own['rate_end']:+.4f} +- {own['sd_rate_end']:.4f} % per minute; mean NIS {own['nis_mean']:.2f}")

    # 2. hold looks out
    keep = np.zeros(len(sel), bool); keep[::3] = True
    y_thin, R_thin = y_grid.copy(), R_grid.copy()
    y_thin[idx[~keep]] = np.nan
    # >>> SOLUTION
    thin, _ = trend_filter(y_thin, R_thin, qc_up)
    ms_thin, Ps_thin = rts_smoother(thin, F_own)
    hid = np.flatnonzero(~keep)
    hid = hid[idx[hid] > idx[keep][1]]                         # the filter needs two looks before it knows a rate
    hidden = idx[hid]
    e_f, e_s = y_look[hid] - thin["mf"][hidden, 0], y_look[hid] - ms_thin[hidden, 0]
    z_f = e_f / np.sqrt(thin["Pf"][hidden, 0, 0] + u_look[hid] ** 2)
    z_s = e_s / np.sqrt(Ps_thin[hidden, 0, 0] + u_look[hid] ** 2)
    # === STUB
    #| thin, _ = ...            # TODO: filter on the thinned looks with qc_up
    #| ms_thin, Ps_thin = ...   # TODO: smoother
    #| hid = ...                # TODO: which looks are hidden and come after the second kept look
    #| hidden = idx[hid]        # their grid indices
    #| e_f, e_s = ..., ...      # TODO: errors of filter and smoother at the hidden looks, in percent
    #| z_f, z_s = ..., ...      # TODO: the same, standardised
    # <<< END
    after = np.arange(idx[keep][1], len(y_thin))
    own.update(n_kept=int(keep.sum()), n_hidden=int(len(hidden)), gap_minutes=float(np.median(np.diff(t_look[keep]))),
               z_rms_filter=float(np.sqrt(np.mean(z_f**2))), z_rms_smoother=float(np.sqrt(np.mean(z_s**2))),
               err_max_filter=float(np.max(np.abs(e_f))), err_max_smoother=float(np.max(np.abs(e_s))),
               err_rms_filter=float(np.sqrt(np.mean(e_f**2))), err_rms_smoother=float(np.sqrt(np.mean(e_s**2))),
               sd_max_filter=float(np.sqrt(thin["Pf"][after, 0, 0]).max()), sd_max_smoother=float(np.sqrt(Ps_thin[after[0]:idx[keep][-1] + 1, 0, 0]).max()),
               hold_err_max=float(np.max(np.abs(np.diff(y_look[keep])))))
    print(f"\n{own['n_kept']} looks kept (one every {own['gap_minutes']:.0f} minutes), {own['n_hidden']} hidden looks predicted")
    print(f"  filter:   rms error {own['err_rms_filter']:.3f} %, largest {own['err_max_filter']:.3f} %, rms of z {own['z_rms_filter']:.2f}, largest stated sd {own['sd_max_filter']:.3f} %")
    print(f"  smoother: rms error {own['err_rms_smoother']:.3f} %, largest {own['err_max_smoother']:.3f} %, rms of z {own['z_rms_smoother']:.2f}, largest stated sd between kept looks {own['sd_max_smoother']:.3f} %")
    print(f"  holding a look until the next would be off by up to {own['hold_err_max']:.3f} %; requirement {REQ} %")

    # 3. illumination: the continuum signal of the reference
    s_out = np.array([e["frames"]["out"].astype(float).mean() - d_out for e in sel])
    u_out = np.array([e["frames"]["out"].astype(float).std(ddof=1) / np.sqrt(e["frames"]["out"].size) for e in sel])
    _, y_e, R_e, _ = on_grid(t_look, 100 * (s_out / s_out.mean() - 1), 100 * u_out / s_out.mean())
    ll_e = np.array([float(trend_filter(y_e, R_e, q)[0]["ll"]) for q in QC_OWN])
    illum, F_e = trend_filter(y_e, R_e, float(QC_OWN[np.flatnonzero(ll_e >= ll_e.max() - 1.92)[-1]]))
    own.update(illum_rate_end=float(illum["mf"][-1, 1]), illum_sd_rate_end=float(np.sqrt(illum["Pf"][-1, 1, 1])),
               illum_range=float(100 * (s_out.max() / s_out.min() - 1)))
    print(f"\nillumination (continuum signal of the reference): range over the series {own['illum_range']:.3f} %,"
          f" rate at the end {own['illum_rate_end']:+.4f} +- {own['illum_sd_rate_end']:.4f} % per minute")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    sd_thin_f, sd_thin_s = np.sqrt(thin["Pf"][:, 0, 0]), np.sqrt(Ps_thin[:, 0, 0])
    ax[0].fill_between(t_grid, ms_thin[:, 0] - Z95 * sd_thin_s, ms_thin[:, 0] + Z95 * sd_thin_s, alpha=0.3, label="smoother, 95 %")
    ax[0].errorbar(t_look[keep], y_look[keep], u_look[keep], fmt="o", ms=4, label="kept"); ax[0].plot(t_look[~keep], y_look[~keep], "x", label="hidden")
    ax[0].set_xlabel("minutes"); ax[0].set_ylabel("reference ratio, % of its mean"); ax[0].legend()
    ax[1].plot(t_grid[after], sd_thin_f[after], label="filter"); ax[1].plot(t_grid[after], sd_thin_s[after], label="smoother"); ax[1].axhline(REQ, color="k", lw=0.6, ls="--")
    ax[1].set_xlabel("minutes"); ax[1].set_ylabel("stated sd (%)"); ax[1].legend()
    plt.tight_layout(); plt.show()
else:
    print("no usable reference series (at least six looks at one height, with times): steps 1 to 3 skipped")
own["has_series"] = bool(usable)

# 4. the dark level, frame by frame
own["dark"] = {}
Q_DARK_GRID = np.concatenate([[0.0], 10.0 ** np.linspace(-6, 0, 19)])
for cam, stack in dark_stacks.items():
    if len(stack) < 4:
        continue
    y_d = stack.reshape(len(stack), -1).mean(axis=1)
    r_d = float(np.mean(stack.reshape(len(stack), -1).var(axis=1, ddof=1)) / stack[0].size)      # variance of a frame mean
    # >>> SOLUTION
    run = lambda q: kalman_filter(y_d[:, None], np.eye(1), np.array([[q]]), np.eye(1), np.array([[r_d]]), np.array([y_d.mean()]), np.array([[25.0]]))
    ll_d = np.array([float(run(q)["ll"]) for q in Q_DARK_GRID])
    q_hat = float(Q_DARK_GRID[np.argmax(ll_d)])
    f_d = run(q_hat)
    ms_d, Ps_d = rts_smoother(f_d, np.eye(1))
    # === STUB
    #| ll_d = ...          # TODO: log likelihood of the local-level model for each q of Q_DARK_GRID (prior N(mean, 5^2) DN)
    #| q_hat = ...         # TODO: its maximiser
    #| ms_d, Ps_d = ...    # TODO: the smoothed level for q_hat
    # <<< END
    own["dark"][cam] = dict(n_frames=int(len(y_d)), sd_frame_mean=float(np.sqrt(r_d)), scatter_of_means=float(y_d.std(ddof=1)),
                            q_hat=q_hat, ll_gain_over_constant=float(ll_d.max() - ll_d[0]),
                            level=float(ms_d[-1, 0]), sd_level=float(np.sqrt(Ps_d[-1, 0, 0])), range_smoothed=float(np.ptp(ms_d[:, 0])))
    c = own["dark"][cam]
    print(f"dark level, camera {cam}: {c['n_frames']} frames; a frame mean is good to {c['sd_frame_mean']:.3f} DN, the means scatter by {c['scatter_of_means']:.3f} DN;"
          f" random-walk variance per frame {q_hat:.1e} (gain in log likelihood over a constant {c['ll_gain_over_constant']:.2f});"
          f" level {c['level']:.3f} +- {c['sd_level']:.3f} DN")
if not own["dark"]:
    print("no dark frames in the calibration: step 4 skipped")
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - How often does your flight plan see a reference, and what does the covariance recursion of A2, run with your look uncertainty and your process noise, say about the gaps? It needs no data: do it before the next campaign.
# - Is your process noise an estimate or an upper limit? How many looks, or how many flights pooled, would make it an estimate?
# - Were the hidden looks predicted within their stated uncertainty? If the rms of $z$ is well above 1, which assumption do you suspect first: the look uncertainty, the process noise, or looks that are sometimes spoiled?
# - Do you have dark frames before *and* after a flight, with times and a sensor temperature? Without them the dark level in mid-flight is an extrapolation.
# - Is your fluorescence product made in real time or after the flight? That decides between the filter's and the smoother's uncertainty.

# %% [markdown] solution
# **Pointers.** On the stand-in the drift of the ratio is very nearly a straight line (the sun rises at a constant rate and nothing else changes), so the likelihood of the process noise is flat below about $10^{-5}$: its maximum is better than the smallest value of the grid by a tenth of a unit of log likelihood, and only the upper limit means anything. That limit, $5.6\times10^{-5}$, is seven times below the value assumed in Part A, which the series rejects by 5 units. A real atmosphere will not be so kind, and eleven looks on one morning say nothing about another day. Running the filter at the upper limit is the cautious choice: its intervals are then somewhat too wide on the stand-in (rms of $z$ about 0.7, mean NIS 0.4), which is the right side to err on. The hidden looks are the only check in this lab that uses data the filter did not see; keep doing it on every flight that has more looks than it needs. The last hidden look lies after the last kept one, where the smoother has nothing the filter lacks: the two make the same error there, and it is the largest of the five. With a look every six minutes and a look uncertainty of 0.02 %, the filter stays within 0.1 % and the smoother within 0.02 %, against 0.5 % for holding a look until the next. The stand-in's continuum signal is flat because its irradiance model has a constant continuum; on real data the illumination changes with the sun's elevation and with haze, by far more than the depth does, and the ratio removes it only because both cameras see the same change. The stand-in's dark frames are a constant plus read noise, so the random-walk variance comes out at zero or indistinguishable from it, and the local-level model reduces to the running mean of Week 1.9; on a real camera, repeat the analysis with dark frames taken before and after a flight and with the time between them as the unit.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
