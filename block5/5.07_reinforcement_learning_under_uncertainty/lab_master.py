# %% [markdown]
# # Lab 5.7 — Reinforcement learning under uncertainty
#
# **Practice, 6 h.** A (1.5 h): the theory on problems with known answers. B (2.5 h): PETS from scratch on a MuJoCo pendulum, and the calibration of its dynamics ensemble. C (2 h): offline RL, conservative against model-based, and the reproduction of one claim of Kumar et al.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.7` marks it.
#
# **Everything here is simulated.** The pendulum, its actuator noise and the data sets are teaching values. The networks are small (two layers of 32 units) and the training runs short, so that the lab runs on a laptop. Conclusions are about this task.
#
# Needs the `mujoco` package (`pip install mujoco`); the model is written in the lab, no model file is loaded.

# %%
import numpy as np
import matplotlib.pyplot as plt
import mujoco
import torch
import torch.nn.functional as tF
from scipy import stats

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)
results = {}

def t_mean(x):
    """Mean of independent units with the half-width of its 95 % t interval (Week 4.13)."""
    x = np.asarray(x, float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))

# %% [markdown]
# ## A1. The distributional Bellman operator
#
# A distribution with finitely many atoms is a pair `(x, w)`: values and weights. A collection is a list with one distribution per state. The process (a policy is already fixed): from state $s$, outcome $k$ has probability `P[s][k]`, pays `r` and leads to `s2`.

# %%
GAMMA_A = 0.8
# outcomes of each state: (probability, reward, next state)
MRP = [[(0.5, 0.0, 1), (0.5, 1.0, 2)], [(0.3, -1.0, 0), (0.7, 0.5, 1)], [(0.6, 2.0, 2), (0.4, 0.0, 0)]]

def bellman(eta, mrp, gamma):
    """One application of the distributional operator: the law of R + gamma * G(S')."""
    # >>> SOLUTION
    out = []
    for rows in mrp:
        x = np.concatenate([r + gamma * eta[s2][0] for _, r, s2 in rows])
        w = np.concatenate([p * eta[s2][1] for p, _, s2 in rows])
        out.append((x, w))
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def wasserstein(a, b, p):
    """W_p of two atomic distributions on the line: the L_p distance of their quantile functions."""
    # >>> SOLUTION
    ia, ib = np.argsort(a[0]), np.argsort(b[0])
    xa, xb = a[0][ia], b[0][ib]
    ca, cb = np.cumsum(a[1][ia]), np.cumsum(b[1][ib])
    levels = np.unique(np.concatenate([[0.0], ca, cb]))
    du, mid = np.diff(levels), 0.5 * (levels[1:] + levels[:-1])
    qa = xa[np.minimum(np.searchsorted(ca, mid), len(xa) - 1)]
    qb = xb[np.minimum(np.searchsorted(cb, mid), len(xb) - 1)]
    return float(np.sum(du * np.abs(qa - qb) ** p) ** (1 / p))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# check against scipy for p = 1
rng = np.random.default_rng(1)
u_, v_ = (rng.normal(size=7), rng.dirichlet(np.ones(7))), (rng.normal(size=5), rng.dirichlet(np.ones(5)))
err = abs(wasserstein(u_, v_, 1) - stats.wasserstein_distance(u_[0], v_[0], u_[1], v_[1]))
print(f"difference from scipy.stats.wasserstein_distance: {err:.1e}")

eta = [(np.array([0.0]), np.array([1.0]))] * 3
nu = [(np.array([-3.0, 5.0]), np.array([0.5, 0.5])), (np.array([2.0]), np.array([1.0])), (np.array([0.0, 1.0, 9.0]), np.array([0.2, 0.5, 0.3]))]
ratios = {"1": [], "2": []}
dist = {q: [max(wasserstein(a, b, int(q)) for a, b in zip(eta, nu))] for q in ratios}
for k in range(8):
    eta, nu = bellman(eta, MRP, GAMMA_A), bellman(nu, MRP, GAMMA_A)
    for q in ratios:
        dist[q].append(max(wasserstein(a, b, int(q)) for a, b in zip(eta, nu)))
        ratios[q].append(dist[q][-1] / dist[q][-2])
P_ = np.zeros((3, 3)); r_ = np.zeros(3)
for s, rows in enumerate(MRP):
    for p, r, s2 in rows:
        P_[s, s2] += p; r_[s] += p * r
V_ = np.linalg.solve(np.eye(3) - GAMMA_A * P_, r_)
m_iter = np.array([np.sum(x * w) for x, w in nu])
results["a1"] = dict(scipy_err=float(err), gamma=GAMMA_A, ratios=ratios, dist=dist, mean_gap=float(np.abs(m_iter - V_).max()))
for q in ratios:
    print(f"p = {q}: distance {np.array(dist[q])}\n       ratio    {np.array(ratios[q])}")

# one state, reward 0 or 1, gamma 1/2: the worked example of the notes
coin = [[(0.5, 0.0, 0), (0.5, 1.0, 0)]]
e = [(np.array([0.0]), np.array([1.0]))]
grid = [((np.arange(2**14) + 0.5) * 2 / 2**14, np.full(2**14, 2.0**-14))]
results["a1"]["coin"] = []
for k in range(6):
    results["a1"]["coin"].append(wasserstein(e[0], grid[0], 1)); e = bellman(e, coin, 0.5)
print("coin: W_1 to the uniform law on [0, 2] after k steps", np.array(results["a1"]["coin"]))

# %% [markdown]
# **Control.** State 1 leads to state 2 with reward 0. In state 2, action $a$ pays 0 and action $b$ pays $\epsilon \pm 1$ with probability one half each; then the episode ends. The true law of $b$ has mean $\epsilon$; the estimate $\nu$ is right everywhere except for $b$, where it is shifted to mean $-\epsilon$. Apply the operator that acts greedily with respect to the mean of its input, and compare state 1.

# %%
def greedy_backup(dists, gamma):
    """Law at state 1 after one application: gamma times the law of the action with the largest mean."""
    # >>> SOLUTION
    x, w = max(dists, key=lambda d: np.sum(d[0] * d[1]))
    return gamma * x, w
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a1"]["control"] = {}
half, zero = np.array([0.5, 0.5]), (np.array([0.0]), np.array([1.0]))
for eps in (0.5, 0.1, 0.01):
    true_b, est_b = (np.array([eps - 1, eps + 1]), half), (np.array([-eps - 1, -eps + 1]), half)
    before = wasserstein(true_b, est_b, 1)
    after = wasserstein(greedy_backup([zero, true_b], 0.9), greedy_backup([zero, est_b], 0.9), 1)
    results["a1"]["control"][str(eps)] = dict(before=before, after=after)
    print(f"eps {eps}: distance before {before:.3f}, after {after:.3f}, ratio {after / before:.1f}")

# %% [markdown]
# **Stop and explain.** (i) The ratio of the first process stays below $\gamma$, the coin attains it exactly. Which step of the derivation loses something in the first case? (ii) In the control example the two inputs are arbitrarily close. What jumps?

# %% [markdown] solution
# **Answer.** (i) The bound replaces an average over next states of $W_p^p$ by its maximum. With three states at different distances the average is smaller. With one state there is nothing to average. (ii) The greedy action. The mean of $b$ passes through zero, the law that is backed up changes from $\pm 1$ to a point mass at 0, and the distance between these does not depend on $\epsilon$. The mean backs up continuously (its maximum over actions is a contraction), the law does not.

# %% [markdown]
# ## A2. A model error that stays, and one that is redrawn
#
# $s_{t+1} = s_t + \theta + \varepsilon_t$, $\varepsilon_t \sim \mathcal N(0, \sigma^2)$. The drift $\theta$ is a property of the world, the same at every step; the model knows it with standard deviation $\tau$. A member of the ensemble is one value of $\theta$. **TS$\infty$**: each particle keeps its member for the whole trajectory. **TS1**: each particle draws a member anew at every step.

# %%
TAU, SIG, H_A = 0.10, 0.30, 20

def trajectory_sampling(theta_members, H, sigma, n_particles, persistent, rng):
    """Final positions of n_particles started at 0."""
    # >>> SOLUTION
    M = len(theta_members)
    if persistent:
        drift = H * theta_members[rng.integers(0, M, n_particles)]
    else:
        drift = theta_members[rng.integers(0, M, (n_particles, H))].sum(1)
    return drift + sigma * np.sqrt(H) * rng.standard_normal(n_particles)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(2)
members = TAU * rng.standard_normal(4000)
results["a2"] = {}
truth = TAU * H_A * rng.standard_normal(20_000) + SIG * np.sqrt(H_A) * rng.standard_normal(20_000)   # worlds drawn from the same belief
for name, pers in (("TSinf", True), ("TS1", False)):
    x = trajectory_sampling(members, H_A, SIG, 40_000, pers, rng)
    lo, hi = np.quantile(x, [0.05, 0.95])
    results["a2"][name] = dict(sd=float(x.std()), cover=float(np.mean((truth > lo) & (truth < hi))))
    print(f"{name}: sd of the forecast {x.std():.3f}, its 90 % interval covers {results['a2'][name]['cover']:.3f} of the worlds")

# %% [markdown]
# ## A3. Optimism on a chain
#
# States $0, \dots, N-1$, start at 0, $N - 1$ steps per episode. *Right* moves up by one, *left* moves down by one (or stays at 0). The only reward, 1, is paid on reaching the last state. Both agents remember what they have seen and plan exactly with it. They differ in the value they give to a pair (state, action) never tried: 0 for the **neutral** agent, 1 (the largest possible) for the **optimistic** one. Ties are broken at random, separately at each step.

# %%
def episodes_to_goal(N, optimistic, rng, max_episodes=100_000):
    """Number of the first episode that reaches the goal."""
    known = np.zeros((N, 2), bool)
    T = N - 1
    for ep in range(1, max_episodes + 1):
        # >>> SOLUTION
        # the goal has never been seen, so known pairs pay nothing: plan backwards over the time to go
        V = np.zeros((T + 1, N)); Q = np.zeros((T + 1, N, 2))
        for h in range(1, T + 1):
            for s in range(N - 1):
                for a, s2 in enumerate((max(s - 1, 0), s + 1)):
                    Q[h, s, a] = V[h - 1, s2] if known[s, a] else float(optimistic)
                V[h, s] = Q[h, s].max()
        # === STUB
        #| raise NotImplementedError("TODO: Q[h, s, a] with h steps to go")
        # <<< END
        if not optimistic:          # without reward seen and without bonus every Q is zero: play all episodes as random walks
            steps = np.where(rng.random((max_episodes, T)) < 0.5, 1, 0)
            return int(np.argmax(steps.all(1))) + 1
        s = 0
        for h in range(T, 0, -1):
            a = int(rng.random() < 0.5) if Q[h, s, 0] == Q[h, s, 1] else int(Q[h, s].argmax())
            known[s, a] = True
            s = s + 1 if a else max(s - 1, 0)
            if s == N - 1:
                return ep
    return max_episodes

rng = np.random.default_rng(3)
results["a3"] = {}
for N in (4, 6, 8, 10):
    o = [episodes_to_goal(N, True, rng) for _ in range(100)]
    n = [episodes_to_goal(N, False, rng, 20_000) for _ in range(400)]
    results["a3"][str(N)] = dict(optimistic=float(np.mean(o)), optimistic_max=int(max(o)), neutral=float(np.mean(n)))
    print(f"N = {N:2d}: episodes to the goal, optimistic {np.mean(o):5.1f} (largest {max(o)}, pairs {2 * (N - 1)}), neutral {np.mean(n):6.1f} (theory {2**(N - 1)})")

# %% [markdown]
# ## A4. Pessimism where the bound can be checked
#
# 400 random processes with 5 states and 2 actions, rewards in $[0, 1]$ and known, $\gamma = 0.9$. In each state one action has 200 recorded transitions and the other 2. Two cases: the frequent actions are those of the **best** policy, or those of the **worst**. Three ways to choose a policy from the same estimated model: maximise the estimated value (**naive**); maximise the value with the reward $r - \lambda u$, $\lambda = \gamma/(1 - \gamma)$, where $u$ is the true total variation error (**oracle**, never available); the same with $u$ from the concentration bound of the notes, section 5, at $\delta = 0.05$ (**count**). With 32 deterministic policies everything can be enumerated.

# %%
S_, A_, G_ = 5, 2, 0.9
POLICIES = np.array([[(i >> s) & 1 for s in range(S_)] for i in range(2**S_)])

def value_all(P, R):
    """Value from a uniform start of every deterministic policy, by linear solves."""
    idx = np.arange(S_)
    return np.array([np.linalg.solve(np.eye(S_) - G_ * P[idx, pi], R[idx, pi]).mean() for pi in POLICIES])

def tv_bound(n, n_states, n_pairs, delta):
    """u(s, a) with TV(P_hat, P) <= u for all pairs at once, with probability 1 - delta."""
    # >>> SOLUTION
    return np.minimum(1.0, np.sqrt(np.log(n_pairs * (2.0**n_states - 2) / delta) / (2 * n)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

LAM = G_ / (1 - G_)
results["a4"] = {}
for coverage in ("best", "worst"):
    rng = np.random.default_rng(4)
    rec = {k: dict(regret=[], surprise=[], violated=[]) for k in ("naive", "oracle", "count")}
    for rep in range(400):
        P, R = rng.dirichlet(np.full(S_, 0.5), size=(S_, A_)), rng.random((S_, A_))
        J = value_all(P, R)
        N_ = np.full((S_, A_), 2); N_[np.arange(S_), POLICIES[J.argmax() if coverage == "best" else J.argmin()]] = 200
        P_hat = np.array([[rng.multinomial(N_[s, a], P[s, a]) / N_[s, a] for a in range(A_)] for s in range(S_)])
        tv = 0.5 * np.abs(P_hat - P).sum(-1)
        for name, u in (("naive", 0 * tv), ("oracle", tv), ("count", tv_bound(N_, S_, S_ * A_, 0.05))):
            J_low = value_all(P_hat, R - LAM * u)
            k = J_low.argmax()
            rec[name]["regret"].append(J.max() - J[k]); rec[name]["surprise"].append(J_low[k] - J[k])
            rec[name]["violated"].append(bool(np.any(J_low > J + 1e-9)))
    results["a4"][coverage] = {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in rec.items()}
    print(f"data from the {coverage} policy")
    for k, a in results["a4"][coverage].items():
        print(f"   {k:7s} mean regret {a['regret']:.3f}; stated minus true value of the chosen policy {a['surprise']:+.2f}; some policy overvalued in {a['violated']:.3f} of the cases")
results["a4"]["u_count"] = tv_bound(np.array([200, 2]), S_, S_ * A_, 0.05).tolist()
print(f"u from counts: {results['a4']['u_count'][0]:.2f} (200 transitions), {results['a4']['u_count'][1]:.2f} (2)")

# %% [markdown]
# **Stop and explain.** (i) The naive policy is chosen because its estimated value is high. What does that do to the estimate? (ii) For which data does pessimism help, and for which does it hurt? (iii) The bound from counts was never violated. Is the stated value useful?

# %% [markdown] solution
# **Answer.** (i) It is selected among 32 noisy numbers, so its error is positive on average: the flattered winner of Week 4.13. (ii) It helps when the data cover a good policy: the regret is bounded by the model error met *by the policy one compares with*, and for the best policy this is then small. When the data cover a bad policy, pessimism prefers the known bad to the unknown good and does far worse than the naive choice. The bound is not contradicted; it allows this. (iii) As a number, no: it lies far below zero although all rewards are positive, because $\lambda$ multiplies a loose bound at every step. As a ranking it says "stay with what was recorded".

# %% [markdown]
# ## B1. The task
#
# A pendulum with a motor that is too weak to lift it directly (torque limit 5 N m against 10.3 N m of gravity at the horizontal): it has to swing. State $(\theta, \omega)$ with $\theta = 0$ upright; one control step is 0.1 s; an episode is 4 s. The applied torque is the command plus noise with a standard deviation of 20 % of the limit, drawn once per step: this is the **aleatoric** part, and we know its size. The reward of a step lies in $[0, 1]$ and is largest upright and at rest.

# %%
XML = """<mujoco model="pendulum">
  <option timestep="0.05" integrator="RK4" gravity="0 0 -9.81"/>
  <worldbody><body><joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
    <geom type="capsule" fromto="0 0 0 0 0 1" size="0.02" mass="0.1"/>
    <geom type="sphere" pos="0 0 1" size="0.05" mass="1"/></body></worldbody>
  <actuator><motor joint="hinge" gear="1"/></actuator>
</mujoco>"""
TORQUE, NOISE, DT, SUBSTEPS = 5.0, 0.20, 0.1, 2
mj_model = mujoco.MjModel.from_xml_string(XML)
mj_data = mujoco.MjData(mj_model)

def env_step(s, a, rng):
    """s (n, 2), command a (n,) in [-1, 1] -> next states (n, 2)."""
    s = np.atleast_2d(s)
    torque = TORQUE * (np.clip(np.atleast_1d(a), -1, 1) + NOISE * rng.standard_normal(len(s)))
    out = np.empty_like(s)
    for i in range(len(s)):
        mj_data.qpos[0], mj_data.qvel[0] = s[i]
        mj_data.ctrl[0] = torque[i]
        mujoco.mj_step(mj_model, mj_data, SUBSTEPS)
        out[i] = mj_data.qpos[0], mj_data.qvel[0]
    return out

def reward(s):
    """Reward of the state reached, in [0, 1]."""
    return ((1 + np.cos(s[..., 0])) / 2) ** 2 * np.exp(-s[..., 1] ** 2 / 50)

def start_states(n, rng):
    return np.column_stack([np.pi + 0.1 * rng.standard_normal(n), 0.1 * rng.standard_normal(n)])

INERTIA, MGL = 0.1 / 3 + 1 + 0.4 * 0.05**2, 9.81 * 1.05
SD_OMEGA = TORQUE * NOISE * DT / INERTIA      # noise of one step in omega, for small DT

def scripted(s):
    """A hand-written controller: pump energy, then a saturated linear law near the top."""
    th, w = np.angle(np.exp(1j * s[:, 0])), s[:, 1]
    energy = 0.5 * INERTIA * w**2 + MGL * (np.cos(th) - 1)
    return np.clip(np.where((np.cos(th) > 0.9) & (np.abs(w) < 2.5), -(16 * th + 5 * w) / TORQUE, np.sign(w + 1e-9) * np.clip(-energy, -1, 1)), -1, 1)

def collect(policy, s, T, rng):
    """Roll out policy(s, rng) for T steps; transitions as arrays (T * n, .)."""
    out = [[], [], []]
    for _ in range(T):
        a = policy(s, rng); n = env_step(s, a, rng)
        for l, x in zip(out, (s, a, n)):
            l.append(x)
        s = n
    return [np.concatenate(x) for x in out]

rng = np.random.default_rng(5)
# MuJoCo against the equation of motion: I w' = m g l sin(theta) - b w + torque, one noise-free step
s0 = np.array([[0.7, -1.2]]); keep, NOISE = NOISE, 0.0
mj1 = env_step(s0, [0.4], rng)[0]; NOISE = keep
x = s0[0].copy()
for _ in range(1000):
    x = x + DT / 1000 * np.array([x[1], (MGL * np.sin(x[0]) - 0.05 * x[1] + TORQUE * 0.4) / INERTIA])
rep = env_step(np.repeat(s0, 2000, 0), np.full(2000, 0.4), rng)
S, A, S2 = collect(lambda s, rng: scripted(s), start_states(20, rng), 40, rng)
results["b1"] = dict(eom_gap=float(np.abs(mj1 - x).max()), sd_omega=float(rep[:, 1].std()), sd_omega_theory=SD_OMEGA, scripted=float(reward(S2).sum() / 20), torque_ratio=TORQUE / MGL)
print(f"MuJoCo against the equation of motion: {results['b1']['eom_gap']:.1e}; noise of omega per step {rep[:, 1].std():.4f} (theory {SD_OMEGA:.4f})")
print(f"return of the scripted controller in 4 s: {results['b1']['scripted']:.1f} of at most 40")

# %% [markdown]
# ## B2. A probabilistic ensemble
#
# `Nets` holds `B` independent networks and evaluates them in one batched product. Each maps (sin θ, cos θ, ω/5, a) to a mean and a log-variance of the scaled change of state. Members see bootstrap resamples. Write the loss.

# %%
SCALE = np.array([0.3, 1.0])

def features(s, a):
    return np.stack([np.sin(s[..., 0]), np.cos(s[..., 0]), s[..., 1] / 5, a], -1)

class Nets:
    """B independent networks with two hidden layers."""
    def __init__(self, B, sizes, seed, act=tF.silu):
        g = torch.Generator().manual_seed(seed)
        self.B, self.act, self.W = B, act, []
        for i in range(3):
            self.W += [torch.randn(B, sizes[i], sizes[i + 1], generator=g) / sizes[i] ** 0.5 * (1 if i < 2 else 0.1),
                       torch.randn(B, 1, sizes[i + 1], generator=g) * (0.5 if i < 2 else 0)]
        for w in self.W:
            w.requires_grad_()
    def __call__(self, x, W=None):
        W = W or self.W
        for i in range(3):
            x = torch.baddbmm(W[2 * i + 1], x, W[2 * i])
            x = self.act(x) if i < 2 else x
        return x

def squash_logvar(lv, lib=tF.softplus):
    """Keep the log-variance between -8 and 1, smoothly (Chua et al. bound it for the same reason)."""
    lv = 1 - lib(1 - lv)
    return -8 + lib(lv + 8)

def gaussian_nll(out, y, probabilistic=True):
    """Negative log-likelihood per network (up to a constant), or half the squared error if not probabilistic. out (B, n, 4), y (B, n, 2)."""
    mu, lv = out[..., :2], squash_logvar(out[..., 2:])
    # >>> SOLUTION
    if not probabilistic:
        return 0.5 * ((y - mu) ** 2).mean((1, 2))
    return (0.5 * (y - mu) ** 2 * torch.exp(-lv) + 0.5 * lv).mean((1, 2))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

class Ensemble:
    """M members for each of B data sets. Data arrays have shape (B, n, .)."""
    def __init__(self, B, M, seed, probabilistic=True):
        self.B, self.M, self.prob, self.net = B, M, probabilistic, Nets(B * M, (4, 32, 32, 4), seed)
    def fit(self, S, A, S2, steps, rng, bs=64, lr=3e-3):
        B, M, n = self.B, self.M, A.shape[1]
        X = torch.tensor(features(S, A), dtype=torch.float32); Y = torch.tensor((S2 - S) / SCALE, dtype=torch.float32)
        boot, b = rng.integers(0, n, (B, M, n)), torch.arange(B)[:, None, None]
        opt = torch.optim.Adam(self.net.W, lr=lr)
        for k in range(steps):
            opt.param_groups[0]["lr"] = lr * (1 - 0.9 * k / steps)
            i = torch.as_tensor(np.take_along_axis(boot, rng.integers(0, n, (B, M, bs)), 2))
            loss = gaussian_nll(self.net(X[b, i].reshape(B * M, bs, 4)), Y[b, i].reshape(B * M, bs, 2), self.prob).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        self.N = [w.detach().numpy().astype(np.float32).reshape((B, M) + w.shape[1:]) for w in self.net.W]
        return self
    def predict(self, s, a):
        """Mean and sd of the change of state. s (B, M or 1, n, 2), a (B, M or 1, n) -> (B, M, n, 2) each. NumPy, for speed."""
        x = features(s, a).astype(np.float32)
        for i in range(3):
            x = x @ self.N[2 * i] + self.N[2 * i + 1]
            x = x / (1 + np.exp(-x)) if i < 2 else x
        sd = np.exp(0.5 * squash_logvar(x[..., 2:], lambda z: np.logaddexp(0, z)))
        return x[..., :2] * SCALE, sd * SCALE * (1.0 if self.prob else 0.0)

# %% [markdown]
# ## B3. Planning with trajectory sampling: PETS
#
# At each step: draw `pop` action sequences, roll each through the ensemble with TS∞ (here one particle per member: particle $m$ stays with member $m$), average the summed reward over the particles, refit the sampling normal to the best ten (the cross-entropy method), repeat three times, apply the first action, and start the next step from the shifted plan. After each episode, refit the ensemble to all data so far. The first episode is random.

# %%
H_PLAN, POP, ELITE, EP_LEN = 15, 60, 10, 40

def rollout_return(ens, s0, actions, rng):
    """Mean over the particles of the summed predicted reward of each action sequence. actions (pop, H)."""
    M = ens.M if ens.M > 1 else 5            # a single network still gets five particles
    s = np.broadcast_to(s0, (1, M, len(actions), 2)).copy()
    total = np.zeros((M, len(actions)))
    for h in range(actions.shape[1]):
        # >>> SOLUTION
        mu, sd = ens.predict(s, np.broadcast_to(actions[:, h], s.shape[:-1]))
        s = s + mu + sd * rng.standard_normal(mu.shape)
        s[..., 1] = np.clip(s[..., 1], -15, 15)
        total += reward(s)[0]
        # === STUB
        #| raise NotImplementedError("TODO: one step of every particle with its own member, then add the reward")
        # <<< END
    return total.mean(0)

def cem_plan(ens, s0, mean, rng, iterations=3):
    sd = np.full(H_PLAN, 0.5)
    for _ in range(iterations):
        # >>> SOLUTION
        acts = np.clip(mean + sd * rng.standard_normal((POP, H_PLAN)), -1, 1)
        best = acts[np.argsort(-rollout_return(ens, s0, acts, rng))[:ELITE]]
        mean, sd = best.mean(0), np.maximum(best.std(0), 0.05)
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END
    return mean

def pets(seed, M=5, probabilistic=True, trials=7):
    rng = np.random.default_rng(seed)
    data, returns, ens = [[], [], []], [], Ensemble(1, M, seed, probabilistic)
    for trial in range(trials):
        s, plan, total = start_states(1, rng)[0], np.zeros(H_PLAN), 0.0
        for t in range(EP_LEN):
            if trial == 0:
                a = rng.uniform(-1, 1)
            else:
                plan = cem_plan(ens, s, plan, rng); a = plan[0]; plan = np.append(plan[1:], 0.0)
            n = env_step(s, a, rng)[0]
            for l, x in zip(data, (s, a, n)):
                l.append(x)
            total += reward(n); s = n
        returns.append(float(total))
        ens.fit(*[np.array(x)[None] for x in data], steps=200, rng=rng)
    return returns, [np.array(x) for x in data], ens

SEEDS = range(50, 55)
runs = {"PETS": [pets(k) for k in SEEDS], "one deterministic network": [pets(k, M=1, probabilistic=False) for k in SEEDS]}
results["b3"] = {k: [r[0] for r in v] for k, v in runs.items()}
for k, v in results["b3"].items():
    print(k); print(np.array(v).round(1))
late = {k: np.array(v)[:, 1:].mean(1) for k, v in results["b3"].items()}
d = late["PETS"] - late["one deterministic network"]
m, hw = t_mean(d)
se = d.std(ddof=1) / np.sqrt(len(d))
mdd = float((stats.t.ppf(0.975, len(d) - 1) + stats.t.ppf(0.8, len(d) - 1)) * se)
results["b3_diff"] = dict(per_seed=d.tolist(), mean=m, half=hw, mdd=mdd, late={k: float(v.mean()) for k, v in late.items()})
print(f"mean return of trials 1-6: PETS {late['PETS'].mean():.1f}, one network {late['one deterministic network'].mean():.1f}; paired difference {m:+.2f} ± {hw:.2f} (95 %, {len(d)} seeds); detectable with 80 % power: {mdd:.1f}")

fig, ax = plt.subplots(figsize=(6, 3.4))
for (k, v), c in zip(results["b3"].items(), ("C0", "C1")):
    v = np.array(v); ax.plot(v.T * 1.0, color=c, lw=0.7, alpha=0.5); ax.plot(v.mean(0), color=c, lw=2.5, label=k)
ax.axhline(results["b1"]["scripted"], color="k", ls=":", label="scripted controller")
ax.set(xlabel="trial (40 steps each; trial 0 is random)", ylabel="return"); ax.legend(); plt.show()

# %% [markdown]
# **Stop and explain.** (i) How many seconds of experience did the pendulum need? (ii) Chua et al. report that ensembles of probabilistic networks do better than deterministic networks on their tasks. What can this experiment say about that claim?

# %% [markdown] solution
# **Answer.** (i) A trial is 4 s. A return of 19 or more (the scripted controller has 20) first appears in trial 3, 4 or 5 in four of the five runs, that is within 16 to 24 s of experience; the fifth run stays at 16. A model makes each transition count for every plan. (ii) Little. The interval of the difference contains zero, the sign favours the single network, and only a large difference could have been detected (the last number printed). The task has two state variables and nearly linear dynamics in the chosen inputs, so one network learns it from a few episodes; the tasks of the paper are larger. The claim is **not reproduced** here, and this experiment is too small and too easy to count against it.

# %% [markdown]
# ## B4. Is the ensemble calibrated, and where?
#
# Train on five random episodes: the pendulum hangs and sways. Test the one-step forecast of $\omega$ **in** the data (new random episodes) and **out** of it (states visited by the scripted controller: fast swings and balancing). Repeat with six independent training sets, which are the units of the intervals. The forecast is $\mathcal N(\bar\mu, \overline{\sigma^2} + s^2)$, with $s^2$ the variance of the members' means.

# %%
def split_forecast(ens, S, A):
    """Mean, aleatoric sd and epistemic sd of the next omega. S (B, n, 2), A (B, n)."""
    mu, sd = ens.predict(S[:, None], A[:, None])
    # >>> SOLUTION
    return S[..., 1] + mu[..., 1].mean(1), np.sqrt((sd[..., 1] ** 2).mean(1)), mu[..., 1].std(1, ddof=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def score(ens, S, A, S2):
    m, al, ep = split_forecast(ens, S, A)
    tot = np.sqrt(al**2 + ep**2); e = S2[..., 1] - m
    return dict(rmse=np.sqrt((e**2).mean(1)), aleatoric=np.sqrt((al**2).mean(1)), epistemic=np.sqrt((ep**2).mean(1)),
                ratio=np.sqrt((tot**2).mean(1)) / np.sqrt((e**2).mean(1)), cover90=(np.abs(e) < 1.645 * tot).mean(1),
                logscore=np.array([ev.log_score_gaussian(m[b], tot[b], S2[b, :, 1]).mean() for b in range(len(S))]))

B_CAL = 6
uniform = lambda s, rng: rng.uniform(-1, 1, len(s))
script = lambda s, rng: scripted(s)
batch = lambda f: [np.stack(x) for x in zip(*[f() for _ in range(B_CAL)])]
rng = np.random.default_rng(6)
train = batch(lambda: collect(uniform, start_states(5, rng), EP_LEN, rng))
tests = {"in": batch(lambda: collect(uniform, start_states(12, rng), EP_LEN, rng)), "out": batch(lambda: collect(script, start_states(12, rng), EP_LEN, rng))}
ens_rand = Ensemble(B_CAL, 5, 60).fit(*train, steps=800, rng=rng)
results["b4"] = {}
for where, T_ in tests.items():
    sc = score(ens_rand, *T_)
    results["b4"][where] = {k: list(t_mean(v)) for k, v in sc.items()}
    print(f"{where:3s}", "  ".join(f"{k} {t_mean(v)[0]:.3f} ± {t_mean(v)[1]:.3f}" for k, v in sc.items()))
print(f"(known noise of omega per step: {SD_OMEGA:.3f})")
near = (np.cos(tests["out"][0][..., 0]) > 0.5) & (np.abs(tests["out"][0][..., 1]) < 2)          # the balancing region
m, al, ep = split_forecast(ens_rand, tests["out"][0], tests["out"][1])
e = tests["out"][2][..., 1] - m
rms = lambda x: np.array([np.sqrt(np.mean(x[b][near[b]] ** 2)) for b in range(B_CAL)])
results["b4"]["upright"] = dict(rmse=list(t_mean(rms(e))), aleatoric=list(t_mean(rms(al))), epistemic=list(t_mean(rms(ep))),
                                cover90=float(np.mean((np.abs(e) < 1.645 * np.sqrt(al**2 + ep**2))[near])), n=int(near.sum()))
print("near upright and slow:", "  ".join(f"{k} {v[0]:.3f} ± {v[1]:.3f}" for k, v in results["b4"]["upright"].items() if isinstance(v, list)), f" cover90 {results['b4']['upright']['cover90']:.3f}")
# after PETS: the same out-of-data test for the five final ensembles, each trained on its own 280 transitions
sc = [score(r[2], *[x[:1] for x in tests["out"]]) for r in runs["PETS"]]
results["b4"]["after_pets"] = {k: list(t_mean([s[k][0] for s in sc])) for k in sc[0]}
print("after PETS, on the scripted controller's states:", "  ".join(f"{k} {v[0]:.3f} ± {v[1]:.3f}" for k, v in results["b4"]["after_pets"].items()))
ss = ev.spread_skill(np.sqrt(al**2 + ep**2).ravel(), e.ravel(), 8)
results["b4"]["out_slope"] = ss["slope"]
print(f"out of the data, slope of log error on log spread: {ss['slope']:.2f}")

# %% [markdown]
# **Ten steps ahead.** Start in the data, apply random actions, and forecast $\omega$ ten steps later with TS∞ and with TS1 (200 particles). Then do the same from the scripted controller's states. The outcome is one real trajectory per start.

# %%
def ts_forecast(ens, S0, acts, persistent, rng, particles=200):
    """omega after acts.shape[-1] steps; S0 (B, n, 2), acts (B, n, H) -> samples (B, n, particles)."""
    B, n, H = acts.shape
    s = np.repeat(S0, particles, 1)                                    # (B, n * particles, 2)
    member = rng.integers(0, ens.M, s.shape[:2])
    for h in range(H):
        a = np.repeat(acts[..., h], particles, 1)
        mu, sd = ens.predict(s[:, None], a[:, None])
        # >>> SOLUTION
        if not persistent:
            member = rng.integers(0, ens.M, member.shape)
        pick = member[:, None, :, None]
        s = s + np.take_along_axis(mu, pick, 1)[:, 0] + np.take_along_axis(sd, pick, 1)[:, 0] * rng.standard_normal(s.shape)
        # === STUB
        #| raise NotImplementedError("TODO: draw members anew if not persistent, then move every particle with its member")
        # <<< END
        s[..., 1] = np.clip(s[..., 1], -15, 15)
    return s[..., 1].reshape(B, n, particles)

rng = np.random.default_rng(7)
H_F, n_F = 10, 100
results["b4_multi"] = {}
for where in ("in", "out"):
    pickS = np.stack([tests[where][0][b][rng.choice(tests[where][0].shape[1], n_F, replace=False)] for b in range(B_CAL)])
    acts = rng.uniform(-1, 1, (B_CAL, n_F, H_F))
    s = pickS.reshape(-1, 2)
    for h in range(H_F):
        s = env_step(s, acts[..., h].ravel(), rng)
    y = s[:, 1].reshape(B_CAL, n_F)
    cov = {}
    for name, pers in (("TSinf", True), ("TS1", False)):
        x = ts_forecast(ens_rand, pickS, acts, pers, rng)
        lo, hi = np.quantile(x, [0.05, 0.95], axis=-1)
        c, r = ((y > lo) & (y < hi)).mean(1), np.sqrt(x.var(-1).mean(1)) / np.sqrt(((y - x.mean(-1)) ** 2).mean(1))
        cov[name] = c
        results["b4_multi"][f"{where}_{name}"] = dict(cover90=list(t_mean(c)), ratio=list(t_mean(r)))
        print(f"{where:3s} {name:5s} ten steps: 90 % interval covers {t_mean(c)[0]:.2f} ± {t_mean(c)[1]:.2f}; spread / error {t_mean(r)[0]:.2f} ± {t_mean(r)[1]:.2f}")
    results["b4_multi"][f"{where}_diff"] = list(t_mean(cov["TSinf"] - cov["TS1"]))
    print(f"{where:3s} coverage of TS∞ minus TS1, paired: {t_mean(cov['TSinf'] - cov['TS1'])[0]:+.3f} ± {t_mean(cov['TSinf'] - cov['TS1'])[1]:.3f}")

# %% [markdown]
# **Stop and explain.** (i) In the data, which part of the forecast dominates, and is it right? (ii) Out of the data the forecast is too wide. Which of the two parts is responsible, and is its name still right there? (iii) Does the spread say where the errors are large?

# %% [markdown] solution
# **Answer.** (i) The aleatoric part, close to the known noise: the networks learned the size of the actuator noise from residuals alone. (ii) Both grow, and the larger one is the "aleatoric" output: several times the actuator noise, which is the same everywhere. Where there were no residuals to learn from, the variance head extrapolates like any other output. Its value there is not noise and not knowledge; the label "aleatoric" is earned only in the data. The mean extrapolates well, because the physics is nearly linear in $\sin\theta$ and $a$, which are inputs. So here the ensemble is **under**confident out of its data. The opposite, overconfidence, is the common finding and was ours in Week 3.5. Neither follows from the construction (Week 3.5, Result 2): it has to be measured. (iii) Hardly: the slope is near zero. The spread says "not in the data", and it does not say how wrong the forecast is. As the bound $u$ that the theory of pessimism asks for it happens to be large enough here, and nothing guaranteed that.

# %% [markdown]
# ## C1. Offline RL: the data and the learners
#
# Five torques, $\gamma = 0.95$, 1600 transitions per data set, and no further contact with the pendulum. Three kinds of data: **wide** (random actions from starts all over the state space, 10 steps each), **mixed** (the scripted controller with half of its actions random), **narrow** (the same with 5 % random). For each kind: six independent data sets, two training seeds each. All 36 runs of a method train together in one batch.
#
# All methods use the same Q-network, optimiser and number of updates, and act greedily:
#
# - **naive**: Q-learning on the fixed data;
# - **conservative** (CQL, the form with the log-sum-exp): the same with the penalty $\alpha\big(\log\sum_a e^{Q(s,a)} - Q(s, a_\text{data})\big)$;
# - **model**: 80 % of each batch comes from rollouts of five steps in a learned ensemble, started at states of the data (in the manner of MBPO);
# - **model + penalty**: the same with the reward $r - \lambda u(s, a)$, $u$ the largest distance of a member's mean from the ensemble mean, in scaled units (in the manner of MOPO, which uses the largest predicted standard deviation instead);
# - **cloning**: imitate the actions in the data. The baseline that needs no RL.
#
# $\alpha = 1$ and $\lambda = 5$ were chosen in a pilot on other data sets, by true return. That is a use of the real system which a true offline problem does not allow; the search is one draw and its variance is not in the intervals below.

# %%
GAM, ACTIONS = 0.95, np.linspace(-1, 1, 5)
nearest = lambda u: np.abs(u[:, None] - ACTIONS).argmin(1)
KINDS, N_SETS, N_SEEDS, EPS = ("wide", "mixed", "narrow"), 6, 2, dict(wide=1.0, mixed=0.5, narrow=0.05)

def offline_data(kind, rng):
    n, T = (160, 10) if kind == "wide" else (20, 80)
    s = np.column_stack([rng.uniform(-np.pi, np.pi, n), rng.uniform(-6, 6, n)]) if kind == "wide" else start_states(n, rng)
    def behaviour(s, rng):
        a = nearest(scripted(s)); flip = rng.random(len(s)) < EPS[kind]
        a[flip] = rng.integers(0, 5, flip.sum())
        return ACTIONS[a]
    S, A, S2 = collect(behaviour, s, T, rng)
    return S, nearest(A), S2

sets = [offline_data(k, np.random.default_rng([7, i, r])) for i, k in enumerate(KINDS) for r in range(N_SETS)]
OFF = [np.repeat(np.stack(x), N_SEEDS, 0) for x in zip(*sets)]          # (36, 1600, .): each set twice, once per seed
results["c1"] = dict(behaviour={k: float(np.mean([reward(sets[i * N_SETS + r][2]).mean() for r in range(N_SETS)])) for i, k in enumerate(KINDS)})
print("mean reward per step in the data:", results["c1"]["behaviour"])
obs = lambda s: torch.tensor(np.stack([np.sin(s[..., 0]), np.cos(s[..., 0]), s[..., 1] / 5], -1), dtype=torch.float32)

def penalty_u(mu):
    """Largest distance of a member's mean from the ensemble mean, in scaled units. mu (B, M, n, 2) -> (B, n)."""
    # >>> SOLUTION
    z = mu / SCALE
    return np.sqrt(((z - z.mean(1, keepdims=True)) ** 2).sum(-1)).max(1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def q_loss(v, a, y, n_real, alpha):
    """v (B, n, 5) values, a (B, n) actions, y (B, n) targets; the conservative term uses the first n_real (real) samples. Loss summed over runs."""
    qa = v.gather(-1, a[..., None])[..., 0]
    # >>> SOLUTION
    gap = (torch.logsumexp(v, -1) - qa)[:, :n_real]
    return (0.5 * (qa - y) ** 2).mean(1).sum() + alpha * gap.mean(1).sum()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def model_rollout(ens, q, s, lam, rng, H=5):
    """Branches of H steps from states s (B, m, 2), acting greedily with 20 % random actions."""
    member, out = rng.integers(0, ens.M, s.shape[:2])[:, None, :, None], []
    for h in range(H):
        with torch.no_grad():
            a = q(obs(s)).argmax(-1).numpy()
        flip = rng.random(a.shape) < 0.2; a[flip] = rng.integers(0, 5, flip.sum())
        mu, sd = ens.predict(s[:, None], ACTIONS[a][:, None])
        n = s + np.take_along_axis(mu, member, 1)[:, 0] + np.take_along_axis(sd, member, 1)[:, 0] * rng.standard_normal(s.shape)
        n[..., 1] = np.clip(n[..., 1], -12, 12)
        out.append((s, a, n, reward(n) - lam * penalty_u(mu))); s = n
    return [np.concatenate(x, 1) for x in zip(*out)]

def train_q(data, seed, alpha=0.0, ens=None, lam=0.0, clone=False, soft=False, steps=2000, bs=64, lr=3e-3):
    """Q-networks for all runs at once. soft: evaluate the softmax policy of Q instead of the greedy one (used in C3)."""
    rng = np.random.default_rng(seed); S, A, S2 = data; B, n = A.shape
    q = Nets(B, (3, 32, 32, 5), seed, torch.relu); target = [w.detach().clone() for w in q.W]
    opt = torch.optim.Adam(q.W, lr=lr); b, buf = torch.arange(B)[:, None], None
    real = [obs(S), torch.tensor(A), torch.tensor(reward(S2), dtype=torch.float32), obs(S2)]
    for k in range(steps):
        opt.param_groups[0]["lr"] = lr * (1 - 0.9 * k / steps)
        if ens is not None and k >= 200 and k % 100 == 0:
            s, a, s2, r = model_rollout(ens, q, S[np.arange(B)[:, None], rng.integers(0, n, (B, 256))], lam, rng)
            new = [obs(s), torch.tensor(a), torch.tensor(r, dtype=torch.float32), obs(s2)]
            buf = new if buf is None else [torch.cat([p, x], 1)[:, -6400:] for p, x in zip(buf, new)]
        n_real = bs if buf is None else int(0.2 * bs)
        i = torch.as_tensor(rng.integers(0, n, (B, n_real))); o, a, r, o2 = [x[b, i] for x in real]
        if buf is not None:
            j = torch.as_tensor(rng.integers(0, buf[1].shape[1], (B, bs - n_real)))
            o, a, r, o2 = [torch.cat([x, y[b, j]], 1) for x, y in zip((o, a, r, o2), buf)]
        v = q(o)
        if clone:
            loss = (torch.logsumexp(v, -1) - v.gather(-1, a[..., None])[..., 0]).mean(1).sum()
        else:
            with torch.no_grad():
                nxt = q(o2, target)
                y = r + GAM * ((torch.softmax(q(o2), -1) * nxt).sum(-1) if soft else nxt.max(-1).values)
            loss = q_loss(v, a, y, n_real, alpha)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for w, t in zip(q.W, target):
                t.lerp_(w, 0.05)
    return q

def evaluate(q, seed, soft=False, n=10, T=80):
    """Per run: value stated at the start states, and mean discounted return of n real episodes (0.95^80 = 0.017 of the value scale is cut off)."""
    B = q.B; rng = np.random.default_rng(seed); s = start_states(B * n, rng).reshape(B, n, 2); G = np.zeros((B, n))
    with torch.no_grad():
        v = q(obs(s)); stated = ((torch.softmax(v, -1) * v).sum(-1) if soft else v.max(-1).values).mean(1).numpy()
        for t in range(T):
            v = q(obs(s)).numpy().astype(float)
            a = (v + rng.gumbel(size=v.shape) if soft else v).argmax(-1)
            s = env_step(s.reshape(-1, 2), ACTIONS[a].ravel(), rng).reshape(B, n, 2); G += GAM**t * reward(s)
    return stated, G.mean(1)

ens_off = Ensemble(36, 5, 70).fit(OFF[0], ACTIONS[OFF[1]], OFF[2], steps=1000, rng=np.random.default_rng(70))
METHODS = {"naive": {}, "conservative": dict(alpha=1.0), "model": dict(ens=ens_off), "model + penalty": dict(ens=ens_off, lam=5.0), "cloning": dict(clone=True)}
qnets, table = {}, {}
for name, kw in METHODS.items():
    qnets[name] = train_q(OFF, 71, **kw)
    V, G = evaluate(qnets[name], 72)
    table[name] = dict(stated=V.reshape(3, N_SETS, N_SEEDS).tolist(), true=G.reshape(3, N_SETS, N_SEEDS).tolist())
results["c1"]["table"] = table
print("true discounted return, mean over six data sets ± 95 % half-width (two seeds averaged first)")
for name in METHODS:
    row = [t_mean(np.array(table[name]["true"])[i].mean(1)) for i in range(3)]
    print(f"{name:16s}", "  ".join(f"{k} {m:5.2f} ± {h:4.2f}" for k, (m, h) in zip(KINDS, row)))

# %% [markdown]
# ## C2. What the comparison supports
#
# The unit is the data set; the two seeds are averaged. The family, fixed before the final run: model + penalty against each of the other four methods, on each kind of data: twelve paired $t$ tests, corrected with Holm. Split the variance of the difference between *model + penalty* and *model* into data set and seed (Week 4.13, Result 4).

# %%
def holm(p):
    """Adjusted p-values."""
    # >>> SOLUTION
    p = np.asarray(p); order = np.argsort(p); M = len(p)
    adj = np.minimum(1, np.maximum.accumulate((M - np.arange(M)) * p[order]))
    out = np.empty(M); out[order] = adj
    return out
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

G = {k: np.array(v["true"]) for k, v in table.items()}
rows = []
for other in ("naive", "conservative", "model", "cloning"):
    for i, kind in enumerate(KINDS):
        D = (G["model + penalty"][i] - G[other][i]).mean(1)
        m, hw = t_mean(D)
        rows.append(dict(other=other, kind=kind, mean=m, half=hw, p=float(stats.ttest_1samp(D, 0).pvalue), worst=float(D.min()), best=float(D.max())))
for r, a in zip(rows, holm([r["p"] for r in rows])):
    r["holm"] = float(a)
    print(f"model + penalty minus {r['other']:13s} {r['kind']:6s} {r['mean']:+5.2f} ± {r['half']:4.2f}  (sets {r['worst']:+5.2f} to {r['best']:+5.2f})  Holm p {r['holm']:.3f}")
results["c2"] = dict(rows=rows, components={})
for i, kind in enumerate(KINDS):
    D = G["model + penalty"][i] - G["model"][i]
    v_init = float(D.var(axis=1, ddof=1).mean()); v_data = float(D.mean(1).var(ddof=1) - v_init / N_SEEDS)
    worst = {k: float(G[k][i].min()) for k in G}
    results["c2"]["components"][kind] = dict(v_init=v_init, v_data=v_data, worst=worst)
    print(f"{kind:6s} variance of a difference: seed {v_init:.2f}, data set {v_data:.2f}; worst of 12 runs:", "  ".join(f"{k} {v:.1f}" for k, v in worst.items()))

# %% [markdown]
# **Stop and explain.** (i) Which conclusions survive the correction? (ii) On which data does conservatism hurt, and why? (iii) Is cloning beaten where the data come from a good controller?

# %% [markdown] solution
# **Answer.** (i) Model + penalty is better than naive Q-learning on the mixed and narrow data, better than conservative Q-learning on the wide and mixed data, and better than cloning on the wide data. Everything else is unresolved with six data sets, including the gain of the penalty over the plain model on all three kinds. Its worst run is better on the mixed and narrow data, which is suggestive and was not in the family. (ii) On the wide data. The behaviour there is random, and the conservative term pulls the policy towards the behaviour. It protects against actions the data do not contain, which is not the problem of these data. (iii) No. When the behaviour is good, imitation is hard to improve on, and on the mixed data too it is not shown to be worse. Report it in every offline comparison. The components say that here the *seed* (initialisation of the networks and the model) matters more than the data set: 1600 transitions of one kind resemble another 1600. That is a property of this experiment, not a rule.

# %% [markdown]
# ## C3. Reproduction: does the conservative value lie below the true one?
#
# **Claim** (Kumar et al.): Q-learning on a fixed data set overestimates the value of the policy it learns, and CQL underestimates it. The theory (notes, section 7) gives the bound for the value of the policy $\pi = \mu$ that the penalty uses, here the softmax of $Q$. Our learner acts greedily, as discrete Q-learning does. Compare the stated value at the start with the true discounted return, and train CQL a second time with the policy of the theory: targets, stated value and actions all from the softmax policy.

# %%
q_soft = train_q(OFF, 73, alpha=1.0, soft=True)
V, G_ = evaluate(q_soft, 74, soft=True)
table["conservative, softmax policy"] = dict(stated=V.reshape(3, N_SETS, N_SEEDS).tolist(), true=G_.reshape(3, N_SETS, N_SEEDS).tolist())
results["c3"] = {}
for name in ("naive", "conservative", "conservative, softmax policy", "model", "model + penalty"):
    v, g = np.array(table[name]["stated"]), np.array(table[name]["true"])
    results["c3"][name] = {k: dict(stated=float(np.median(v[i])), true=float(np.median(g[i])), over=int((v[i] > g[i]).sum()),
                                   gap=float(np.median(v[i] - g[i]))) for i, k in enumerate(KINDS)}
    print(f"{name:29s}", "   ".join(f"{k}: stated {r['stated']:6.1f}, true {r['true']:4.1f}, over in {r['over']:2d}/12" for k, r in results["c3"][name].items()))

# the term the fixed point adds at the greedy action: alpha (1 - mu/beta); beta is known because the behaviour is scripted
q = qnets["conservative"]
with torch.no_grad():
    v = q(obs(OFF[0])).numpy().astype(float)
mu = np.exp(v - v.max(-1, keepdims=True)); mu /= mu.sum(-1, keepdims=True); greedy = v.argmax(-1)
results["c3_push"] = {}
for i, kind in enumerate(KINDS):
    sl = slice(i * 12, (i + 1) * 12)
    base = np.array([nearest(scripted(s)) for s in OFF[0][sl]])
    beta = EPS[kind] / 5 + (1 - EPS[kind]) * (greedy[sl] == base)
    mug = np.take_along_axis(mu[sl], greedy[sl][..., None], -1)[..., 0]
    push = 1.0 * (1 - mug / beta)
    results["c3_push"][kind] = dict(positive=float((push > 0).mean()), median=float(np.median(push)), mu=float(np.median(mug)), beta=float(np.median(beta)))
    print(f"{kind:6s} at the states of the data: median mu(greedy) {np.median(mug):.2f}, beta {np.median(beta):.2f}; added term median {np.median(push):+.2f}, positive in {np.mean(push > 0):.2f}")

# %% [markdown]
# **Stop and explain.** (i) Which half of the claim is reproduced? (ii) The term that is added to the backup at action $a$ is $\alpha(1 - \mu(a)/\beta(a))$. Use the last three lines to explain the sign of the error of greedy CQL. (iii) Does a stated value below the true one mean a good policy?

# %% [markdown] solution
# **Answer.** (i) Overestimation by naive Q-learning is reproduced on mixed and narrow data, drastically, and not on the wide data, which contain all actions: values above 20 are impossible here (rewards in $[0, 1]$, $\gamma = 0.95$). Underestimation by CQL is reproduced for the policy of the theory, and **not** for the greedy policy on mixed and narrow data, where the stated value is too high. (ii) For the greedy action in those data $\beta$ is large, because the scripted controller takes it most of the time, and the softmax $\mu$ is flatter than $\beta$. So $\mu/\beta < 1$ and the term is a bonus, paid at every step. The theorem averages the term over $\pi = \mu$, where the sum is never positive; the greedy policy collects only the favourable part of the sum. This does not contradict the theorem; its condition $\pi = \mu$ is not met. (iii) No. The softmax policy of CQL has the safe statement and much lower returns than the greedy one on all three kinds of data. A likely reason, not tested here: at temperature 1 a softmax stays random unless the values of two actions differ by several units, and one step of 0.1 s rarely makes such a difference. A lower bound says that the value is not less than stated. It does not say that the value is high.

# %% [markdown]
# ## For your notes (write in `attempt.md`)
#
# - Your master's thesis trained a controller in a simulator. Which of its uncertainties were aleatoric, which epistemic, and did the policy ever see the second kind?
# - A retrieval trained on last year's flights and applied this year is an offline problem. What are the "actions" that your data do not contain?
# - Libraries to run on your own machine, **not tested here**: `gymnasium[mujoco]` for standard tasks, `d3rlpy` for CQL and other offline methods, `mbrl` for PETS.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
