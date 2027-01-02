# %% [markdown]
# # Lab 5.8 — Imitation, a diffusion policy with an alarm, and a simulator that is fitted
#
# **Practice, 6 h.** Part A, from scratch (about 2 h): compounding error, exactly and in a steering task with DAgger. Part B (about 2.5 h): a diffusion policy trained on two-mode demonstrations, compared with mean-squared-error cloning, and a conformal failure alarm on whole episodes. Part C, with `sbi` (about 1.5 h): a posterior over simulator parameters, its calibration, and a simulator that lacks a term.
#
# 1. Commit `predictions.md` first.
# 2. Write every block marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.8` marks it.
#
# **What this is and is not.** Everything is synthetic. No pretrained policy is used: the networks are small, are trained here on scripted demonstrations, and see the position of the robot, not images. The policy task is reaching around an obstacle in the plane; pushing appears in Part C only, as a sliding block. Two claims of the reading list are tried in small (practice code P4): that a diffusion policy copes with several modes of action where regression does not (Chi et al.), and that disagreement between velocity fields detects failures (Römer et al.). A small result neither confirms nor refutes the papers' experiments.

# %%
import tempfile
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

warnings.filterwarnings("ignore")             # sbi is talkative about defaults; nothing below depends on a warning
torch.set_num_threads(1)
results = {}
T_START = time.time()

# %% [markdown]
# ## A1. Compounding, exactly
#
# States *on* (0) and *off* (1) the track, start on it, horizon $T$. The step cost is 1 if the robot is off the track **after** the step. The expert never leaves it. A learner leaves with probability $\epsilon$ at every step that starts on the track. From off the track it returns with probability $q$:
#
# - $q = 0$: cloning. The demonstrations never show the off state, and the clone does nothing useful there. Or a **cliff**, where nobody can return.
# - $q = 1 - \epsilon$: a learner that was also shown what to do off the track, in a world where that is possible.
#
# Write `expected_cost`, the exact expected total cost by recursion on $P(\text{off})$.

# %%
def expected_cost(T, eps, q):
    """Expected number of steps that end off the track."""
    # >>> SOLUTION
    p_off, total = 0.0, 0.0
    for _ in range(T):
        p_off = (1 - p_off) * eps + p_off * (1 - q)
        total += p_off
    return total
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


EPS = 0.001
a1 = {"T": [10, 30, 100, 300, 1000, 10_000], "clone": [], "recover": [], "bound": []}
for T in a1["T"]:
    a1["clone"].append(expected_cost(T, EPS, 0.0))
    a1["recover"].append(expected_cost(T, EPS, 1 - EPS))
    a1["bound"].append(EPS * T * (T + 1) / 2)
    print(f"T {T:6d}   no return {a1['clone'][-1]:9.3f}   returns {a1['recover'][-1]:7.3f}   eps T(T+1)/2 {a1['bound'][-1]:10.3f}   eps T {EPS * T:6.2f}")
results["a1"] = a1

# %% [markdown]
# ## A2. The bound and the performance-difference identity on random problems
#
# Write `evaluate(P, c, pi, d0, T)`, which returns the state distributions $d_t$ under the policy and the value functions $V_t$, $Q_t$ (backwards). `P[a, s, s']`, `c[s, a]` in $[0, 1]$, `pi[s, a]`. Then check for 300 random problems, with a deterministic expert and a random stochastic learner, that
#
# $$J(\hat\pi) - J(\pi^\ast) \le \sum_t (T - t + 1)\,\epsilon_t \qquad\text{and}\qquad J(\hat\pi) - J(\pi^\ast) = \sum_t\mathbb E_{s \sim d_t^{\hat\pi}}\Big[\sum_a\hat\pi(a \mid s)\,Q_t^\ast(s, a) - V_t^\ast(s)\Big] .$$

# %%
def evaluate(P, c, pi, d0, T):
    """d[t], V[t], Q[t] for t = 0..T-1 (V[T] = 0)."""
    nS, nA = c.shape
    d, V, Q = np.zeros((T, nS)), np.zeros((T + 1, nS)), np.zeros((T, nS, nA))
    # >>> SOLUTION
    d[0] = d0
    for t in range(1, T):
        d[t] = np.einsum("s,sa,ast->t", d[t - 1], pi, P)
    for t in range(T - 1, -1, -1):
        Q[t] = c + np.einsum("ast,t->sa", P, V[t + 1])
        V[t] = (pi * Q[t]).sum(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END
    return d, V, Q


rng = np.random.default_rng(58)
ratio, pdl_err = [], []
for _ in range(300):
    nS, nA, T = rng.integers(2, 7), rng.integers(2, 5), int(rng.integers(3, 25))
    P = rng.dirichlet(np.full(nS, 0.3), size=(nA, nS))
    c = rng.random((nS, nA))
    expert_pi = np.eye(nA)[rng.integers(0, nA, nS)]
    learner = (1 - 0.1) * expert_pi + 0.1 * rng.dirichlet(np.ones(nA), size=nS)
    d0 = rng.dirichlet(np.ones(nS))
    d_e, V_e, Q_e = evaluate(P, c, expert_pi, d0, T)
    d_l, V_l, _ = evaluate(P, c, learner, d0, T)
    gap = d0 @ (V_l[0] - V_e[0])
    eps_t = np.array([d_e[t] @ (1 - (learner * expert_pi).sum(axis=1)) for t in range(T)])
    ratio.append(gap / np.sum((T - np.arange(T)) * eps_t))
    pdl = sum(d_l[t] @ ((learner * Q_e[t]).sum(axis=1) - V_e[t]) for t in range(T))
    pdl_err.append(abs(pdl - gap))
results["a2"] = dict(max_ratio=float(max(ratio)), pdl_err=float(max(pdl_err)), n=len(ratio))
print(f"largest gap / bound over {len(ratio)} random problems: {max(ratio):.3f};  largest error of the identity: {max(pdl_err):.1e}")

# %% [markdown]
# **Stop and explain.** In the random problems the gap is far below the bound. Which two properties of the two-state example make the bound tight there?

# %% [markdown] solution
# **Answer.** First, a single mistake costs the maximum, 1 per step, for all remaining steps: nothing leads back. Second, the expert pays nothing. In a random problem the costs of the states differ by less than 1, and the chain forgets within a few steps where it was, so a mistake costs a bounded amount. That is the quantity $u$ of the notes, and it is small there although nobody asked for it. The quadratic law is a worst case over problems, not a description of all of them.

# %% [markdown]
# ## A3. Cloning a steering expert, and DAgger
#
# A vehicle follows a winding road. State: lateral offset $y$ and heading error $\psi$. With $\Delta = 0.1$,
#
# $$\psi_{t+1} = \psi_t + \Delta\,(a_t - \kappa_t) + \sigma\xi_t, \qquad y_{t+1} = y_t + \Delta\sin\psi_{t+1}, \qquad \kappa_t = \sin(2\pi t/40),$$
#
# and the expert steers $a = \kappa_t - 4y - 4\psi$. He is so good that his own recordings contain offsets of millimetres only. His recorded commands have a scatter of 0.3 (he does not steer exactly twice the same way; the scatter is not executed, an assumption that keeps the recordings clean). The clone is ridge regression on random Fourier features of $(t, y, \psi)$. Step cost: 1 if $\lvert y\rvert > 0.3$.
#
# DAgger: run the current policy, ask the expert for the command in every state **visited by the policy**, add the pairs to the data, refit on everything. Write `dagger`. Both methods get the same 10 recordings of 100 steps, and the whole comparison is averaged over 30 data sets.

# %%
SIG, LAB_SD, T_DEMO, N_DEMO, LAM = 0.003, 0.3, 100, 10, 0.1
g = np.random.default_rng(0)
W_RFF, B_RFF = g.normal(size=(4, 200)), g.uniform(0, 2 * np.pi, 200)

def steer_expert(t, y, psi): return np.clip(np.sin(2 * np.pi * t / 40) - 4 * y - 4 * psi, -3, 3)

def features(t, y, psi):
    ph = 2 * np.pi * t / 40 * np.ones_like(y)
    return np.sqrt(2 / 200) * np.cos(np.stack([np.sin(ph), np.cos(ph), y / 0.1, psi / 0.1], -1) @ W_RFF + B_RFF)

def drive(policy, T, n, rng):
    """n runs of T steps: offsets and headings before each step, and the step costs."""
    y, psi, Y, PSI, C = np.zeros(n), np.zeros(n), [], [], []
    for t in range(T):
        Y.append(y); PSI.append(psi)
        a = np.clip(policy(t, y, psi), -3, 3)
        psi = np.clip(psi + 0.1 * (a - np.sin(2 * np.pi * t / 40)) + SIG * rng.normal(size=n), -1.5, 1.5)
        y = y + 0.1 * np.sin(psi)
        C.append(np.abs(y) > 0.3)
    return np.array(Y), np.array(PSI), np.array(C)

class Ridge:
    """Ridge regression on the features that keeps its normal equations, so that data can be added."""
    def __init__(self): self.A, self.b = LAM * np.eye(200), np.zeros(200)
    def add(self, Y, PSI, rng):
        """Label the visited states with the expert's (scattered) command and add them."""
        for t in range(len(Y)):
            F = features(t, Y[t], PSI[t])
            self.A += F.T @ F
            self.b += F.T @ (steer_expert(t, Y[t], PSI[t]) + LAB_SD * rng.normal(size=Y.shape[1]))
    def policy(self):
        w = np.linalg.solve(self.A, self.b)
        return lambda t, y, psi: features(t, y, psi) @ w

def clone(rng):
    r = Ridge()
    Y, PSI, _ = drive(steer_expert, T_DEMO, N_DEMO, rng)
    r.add(Y, PSI, rng)
    return r.policy()

def dagger(rng):
    """N_DEMO rounds of one run each; the first run is the expert's."""
    # >>> SOLUTION
    r, policy = Ridge(), steer_expert
    for _ in range(N_DEMO):
        Y, PSI, _ = drive(policy, T_DEMO, 1, rng)
        r.add(Y, PSI, rng)
        policy = r.policy()
    return policy
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


HORIZONS = [25, 50, 100, 200, 400]
N_SETS, N_RUNS = 30, 50
a3 = {"T": HORIZONS}
for name, learn in (("clone", clone), ("dagger", dagger)):
    J, err_expert, err_own, frac_bad = np.zeros(400), 0.0, 0.0, 0
    for s in range(N_SETS):
        pol = learn(np.random.default_rng(1000 + s))
        ev_rng = np.random.default_rng(5000 + s)
        Y, PSI, C = drive(pol, 400, N_RUNS, ev_rng)
        Ye, PSIe, _ = drive(steer_expert, 400, N_RUNS, ev_rng)
        J += C.mean(axis=1).cumsum() / N_SETS
        frac_bad += C[:100].any(axis=0).mean() / N_SETS
        for t in range(100):
            err_expert += np.mean((pol(t, Ye[t], PSIe[t]) - steer_expert(t, Ye[t], PSIe[t])) ** 2) / 100 / N_SETS
            err_own += np.mean((np.clip(pol(t, Y[t], PSI[t]), -3, 3) - steer_expert(t, Y[t], PSI[t])) ** 2) / 100 / N_SETS
    a3[name] = dict(J=[float(J[T - 1]) for T in HORIZONS], rmse_expert=float(np.sqrt(err_expert)), rmse_own=float(np.sqrt(err_own)), left_by_100=float(frac_bad))
    print(f"{name:7s} cost to T = {HORIZONS}: {np.round(a3[name]['J'], 2)}   command rmse in the expert's states {a3[name]['rmse_expert']:.3f}, in its own {a3[name]['rmse_own']:.3f}   runs off the road by T = 100: {frac_bad:.2f}")
a3["J_expert"] = float(drive(steer_expert, 400, 200, np.random.default_rng(1))[2].sum(axis=0).mean())
results["a3"] = a3
print("expert cost to T = 400:", a3["J_expert"])

# %% [markdown]
# **Stop and explain.** Compare the two learners' command errors in the expert's states with their costs. Which number would a validation split of the demonstrations have shown you?

# %% [markdown] solution
# **Answer.** In the expert's states the clone is as good as the DAgger policy or better: all its data are there. A validation split measures that number, the $\epsilon$ of the theorem, and it is silent about the failure. The clone's data contain offsets of millimetres under a command scatter of 0.3, so the feedback gain on $y$ and $\psi$ is hardly determined; for about half of the data-set and run pairs the vehicle drifts away, and no data say what to do there. DAgger's drifting early policies visit offsets that are large compared with the scatter, and the expert's labels there determine the gain. The error that matters is the one in the learner's own states.

# %% [markdown]
# ## B1. Demonstrations with two modes, and two ways to clone them
#
# The robot is a point in the plane. It starts at $(x_0, 0)$, $x_0 \sim \mathcal U(-0.1, 0.1)$, and has to reach $(0, 1)$ without touching a disc of radius 0.22 around $(0, 0.4)$. The scripted demonstrator passes left or right with probability ½ each, whatever $x_0$ is. The policy sees its position and returns a **chunk** of the next $H = 8$ displacements.
#
# - **Regression**: minimise $\mathbb E\lVert\pi(s) - a\rVert^2$.
# - **Diffusion policy**: a velocity field $v(a_t, t, s)$ trained by flow matching (Weeks 3.10 and 3.11; straight path $a_t = t\,a + (1 - t)\varepsilon$), sampled with 16 Euler steps.
#
# Write `flow_loss` and `sample_flow`.

# %%
CENTRE, GOAL, R_OBS, STEP, H = np.array([0.0, 0.4]), np.array([0.0, 1.0]), 0.22, 0.04, 8
N_DEMOS, T_REC, T_MAX = 300, 60, 64

def demonstrations(n, rng):
    side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    x = np.stack([rng.uniform(-0.1, 0.1, n), np.zeros(n)], axis=1)
    X, A = [x], []
    for _ in range(T_REC):
        target = np.where((x[:, 1] > CENTRE[1] - 0.03)[:, None], GOAL, np.stack([0.45 * side, np.full(n, CENTRE[1])], axis=1))
        d = target - x
        L = np.linalg.norm(d, axis=1, keepdims=True)
        a = d / np.maximum(L, 1e-9) * np.minimum(L, STEP) + 0.004 * rng.normal(size=x.shape)
        x = x + a
        X.append(x); A.append(a)
    return np.array(X), np.array(A), side

X_demo, A_demo, side_demo = demonstrations(N_DEMOS, np.random.default_rng(0))
f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
observe = lambda x: f32((x - CENTRE) / np.array([0.3, 0.35]))
S_tr = torch.cat([observe(X_demo[t]) for t in range(T_REC - H)])
A_tr = f32(np.concatenate([A_demo[t:t + H].transpose(1, 0, 2).reshape(N_DEMOS, -1) for t in range(T_REC - H)]) / STEP)
print(f"{len(S_tr)} pairs (state, chunk of {H} steps);  passes left: {np.mean(side_demo < 0):.2f};  closest approach of a demonstration: {np.linalg.norm(X_demo - CENTRE, axis=2).min():.3f}")

def mlp(d_in, d_out, width=128):
    layers, d = [], d_in
    for _ in range(3):
        layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]
        d = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, d_out))

def embed(t): return torch.cat([t, torch.sin(np.pi * t), torch.cos(np.pi * t), torch.sin(4 * t), torch.cos(4 * t)], dim=-1)

def velocity(net, a_t, t, s): return net(torch.cat([a_t, embed(t), s], dim=-1))

def flow_loss(net, a, s):
    """Conditional flow-matching loss for a batch of chunks a and states s."""
    # >>> SOLUTION
    t, noise = torch.rand(len(a), 1), torch.randn_like(a)
    return ((velocity(net, t * a + (1 - t) * noise, t, s) - (a - noise)) ** 2).mean()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def train(kind, seed, n_steps):
    torch.manual_seed(seed)
    net = mlp(2 + 2 * H + 5, 2 * H) if kind == "flow" else mlp(2, 2 * H)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    for _ in range(n_steps):
        j = torch.randint(len(S_tr), (256,))
        loss = flow_loss(net, A_tr[j], S_tr[j]) if kind == "flow" else ((net(S_tr[j]) - A_tr[j]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()

N_FLOW = 16

@torch.no_grad()
def sample_flow(net, s, gen):
    """One chunk per state: integrate the velocity field from noise (t = 0) to data (t = 1)."""
    a = torch.randn(len(s), 2 * H, generator=gen)
    # >>> SOLUTION
    for k in range(N_FLOW):
        a = a + velocity(net, a, torch.full((len(s), 1), k / N_FLOW), s) / N_FLOW
    return a
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


t0 = time.time()
net_mse = train("mse", 0, 3000)
nets = [train("flow", k, 3000) for k in range(4)]                       # member 0 is the policy; the others serve in B3
print(f"training: {time.time() - t0:.0f} s")

# %% [markdown]
# ## B2. Rollouts
#
# `rollout` executes the first $h$ displacements of each chunk, then asks for a new one. An episode ends at the goal (success) or in the obstacle (failure); running out of time is a failure too. The comparison is run for $h = 1, 4, 8$.

# %%
def rollout(policy, n, seed, h=4, perturb=None, r_obs=R_OBS, x0=None, monitor=None):
    """Episodes of T_MAX steps. Returns paths, success flag, step of the end, and the monitor's scores per decision (nan after the end)."""
    rng = np.random.default_rng(seed)
    x = np.stack([rng.uniform(-0.1, 0.1, n), np.zeros(n)], axis=1) if x0 is None else x0(rng, n)
    hit, reached, end = np.zeros(n, bool), np.zeros(n, bool), np.full(n, T_MAX)
    path, scores = [x], []
    for k in range(T_MAX // h):
        s = observe(x)
        if monitor is not None:
            m = monitor(s)
            scores.append({key: np.where(hit | reached, np.nan, v) for key, v in m.items()})
        chunk = policy(s).detach().numpy().reshape(n, H, 2) * STEP
        for i in range(h):
            active = ~(hit | reached)
            x = x + chunk[:, i] * active[:, None]
            if perturb is not None:
                x = np.where(active[:, None], perturb(k * h + i, x, rng), x)
            hit |= active & (np.linalg.norm(x - CENTRE, axis=1) < r_obs)
            reached |= active & ~hit & (np.linalg.norm(x - GOAL, axis=1) < 0.05)
            end = np.where(active & (hit | reached), k * h + i + 1, end)
            path.append(x)
    scores = {key: np.stack([m[key] for m in scores], axis=1) for key in scores[0]} if scores else None
    return dict(path=np.array(path), ok=reached, hit=hit, end=end, scores=scores)


gen = torch.Generator().manual_seed(1)
policy_flow = lambda s: sample_flow(nets[0], s, gen)
policy_mse = lambda s: net_mse(s)
b2 = {}
for name, pol in (("mse", policy_mse), ("flow", policy_flow)):
    for h in (1, 4, 8):
        r = rollout(pol, 2000, seed=7, h=h)
        b2[f"{name}_{h}"] = dict(success=float(r["ok"].mean()), hit=float(r["hit"].mean()), left=float((r["path"][10, :, 0] < 0).mean()))
        if (name, h) == ("flow", 8):                                    # where do the collisions begin?
            between = np.abs(r["path"][8, :, 0] - r["path"][0, :, 0]) < 0.18
            b2["between_hit"], b2["between_ok"] = float(between[r["hit"]].mean()), float(between[r["ok"]].mean())
        print(f"{name:5s} h = {h}   success {b2[f'{name}_{h}']['success']:.3f}   collisions {b2[f'{name}_{h}']['hit']:.3f}   left after 10 steps {b2[f'{name}_{h}']['left']:.2f}")
with torch.no_grad():
    s0 = observe(np.zeros((2000, 2)))
    end_flow = sample_flow(nets[0], s0, gen).numpy().reshape(-1, H, 2)[:, :, 0].sum(axis=1) * STEP
    end_mse = float(net_mse(s0[:1]).numpy().reshape(H, 2)[:, 0].sum() * STEP)
b2["chunk"] = dict(mse=end_mse, flow_abs=float(np.median(np.abs(end_flow))), flow_left=float(np.mean(end_flow < 0)), flow_gap=float(np.mean(np.abs(end_flow) < 0.08)),
                   demo_abs=float(np.median(np.abs(X_demo[H, :, 0] - X_demo[0, :, 0]))))
results["b2"] = b2
print(f"diffusion, h = 8: first chunk moves less than 0.18 sideways in {b2['between_hit']:.2f} of the collisions and {b2['between_ok']:.3f} of the successes")
print(f"first chunk from x0 = 0, sideways displacement: regression {end_mse:+.3f};  diffusion median |.| {b2['chunk']['flow_abs']:.3f}, left {b2['chunk']['flow_left']:.2f}, "
      f"between the modes (|.| < 0.08) {b2['chunk']['flow_gap']:.3f};  demonstrations {b2['chunk']['demo_abs']:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for ax, title, paths in zip(axes, ("Demonstrations", "Regression, h = 8", "Diffusion policy, h = 8"),
                            (X_demo[:, :60], rollout(policy_mse, 60, 7, h=8)["path"], rollout(policy_flow, 60, 7, h=8)["path"])):
    ax.add_patch(plt.Circle(CENTRE, R_OBS, color="0.8"))
    ax.plot(paths[:, :, 0], paths[:, :, 1], color="tab:blue", lw=0.7, alpha=0.5)
    ax.plot(*GOAL, "k+", ms=10); ax.set(title=title, xlabel="x", aspect="equal", xlim=(-0.6, 0.6))
axes[0].set_ylabel("y"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (i) Regression does much better when it replans after every step. Why, if the network is the same? (ii) Where do the collisions of the diffusion policy come from?

# %% [markdown] solution
# **Answer.** (i) At the start the conditional mean of the sideways motion is near zero, and the chunk points straight at the obstacle. But the symmetry holds only near the middle. After one step the robot is slightly left or right, the demonstrations there favour one side, and the mean acquires that side's sign. The middle is an unstable point of the closed loop, and frequent replanning lets the robot fall off it in time. With $h = 8$ it has gone eight steps straight ahead before it looks again. The failure of regression is the averaging; how much it costs depends on the loop around it. (ii) Mostly from the first decision: the printed shares compare the first chunk of episodes that collide with that of episodes that succeed. A velocity field that is smooth in its input must send some of the noise between the modes (Week 3.10, section 9), and a chunk from between the modes leads towards the disc. More training steepens the field and reduces the share; it does not reach zero.

# %% [markdown]
# **On your own machine (untested here, written from memory).** The README asks for a pretrained diffusion policy on a pushing task. Hugging Face's `lerobot` library distributes one for the PushT task of Chi et al. (`lerobot/diffusion_pusht`) together with the simulated environment. Check the library's current documentation for loading and rollout. Everything from B4 on carries over: one score per decision, the maximum per episode, a calibration on successful nominal episodes.

# %% [markdown]
# ## B3. Two uncertainty signals: spread and disagreement
#
# At a decision the policy's own flow is integrated, and along the same path two things are recorded:
#
# - **disagreement**: the variance over the four networks of the velocity at the same $(a_t, t, s)$, averaged over the 16 times and the components (the idea of velocity-field disagreement of Römer et al., in a minimal form);
# - **spread**: draw 8 chunks from member 0 and take the variance over the draws, averaged over the components.
#
# Write `disagreement`.

# %%
mon_gen = torch.Generator().manual_seed(2)

@torch.no_grad()
def disagreement(s, gen):
    # >>> SOLUTION
    a, total = torch.randn(len(s), 2 * H, generator=gen), 0.0
    for k in range(N_FLOW):
        t = torch.full((len(s), 1), k / N_FLOW)
        v = torch.stack([velocity(net, a, t, s) for net in nets])
        total = total + v.var(dim=0, unbiased=True).mean(dim=1) / N_FLOW
        a = a + v[0] / N_FLOW
    return total.numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

@torch.no_grad()
def spread(s, gen, m=8):
    draws = sample_flow(nets[0], s.repeat_interleave(m, dim=0), gen).reshape(len(s), m, -1)
    return draws.var(dim=1, unbiased=True).mean(dim=1).numpy()

monitor = lambda s: dict(disagreement=np.log(disagreement(s, mon_gen)), spread=np.log(spread(s, mon_gen)))

places = {"start, x = 0 (two modes)": [0.0, 0.0], "beside the disc, on a path": [0.42, 0.38], "far outside the data": [0.8, 0.3]}
b3 = {}
for name, xy in places.items():
    m = monitor(observe(np.tile(xy, (400, 1))))
    b3[name] = dict(disagreement=float(np.exp(m["disagreement"]).mean()), spread=float(np.exp(m["spread"]).mean()))
    print(f"{name:28s} disagreement {b3[name]['disagreement']:.4f}   spread {b3[name]['spread']:.4f}")
results["b3"] = b3

# %% [markdown]
# **Stop and explain.** Which of the two signals is large at the start, and should it raise an alarm there?

# %% [markdown] solution
# **Answer.** The spread is at its largest at the start, because there are two correct ways to go. That is a property of the demonstrations, it is known to the policy, and no amount of data removes it. It is no reason to stop. The disagreement measures what the four networks have not learned in common. It is much larger far outside the data than on a demonstrated path, and at the start, where the spread is large, it stays close to its value on the path. For an alarm, the second is the better candidate.

# %% [markdown]
# ## B4. A conformal alarm with the episode as the unit
#
# Score of an episode: $S = \max_k m_k$ over its decisions up to the end. Calibrate on $n$ **successful nominal** episodes, threshold $\hat q = S_{(\lceil(n+1)(1-\alpha)\rceil)}$, alarm when a score exceeds $\hat q$. The guarantee is about false alarms: a new successful nominal episode raises one with probability at most $\alpha$.
#
# Write `conformal_threshold`. Then compare with the tempting shortcut: pool all *decisions* of the calibration episodes and take their 90 % quantile.

# %%
ALPHA, N_CAL = 0.10, 199

def conformal_threshold(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score, or infinity."""
    # >>> SOLUTION
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.inf if k > len(scores) else float(np.sort(scores)[k - 1])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


nominal = rollout(policy_flow, 4000, seed=11, monitor=monitor)
ok = nominal["ok"]
b4 = dict(success=float(ok.mean()), n_success=int(ok.sum()), mean_decisions=float(np.isfinite(nominal["scores"]["spread"][ok]).sum(axis=1).mean()))
split_rng = np.random.default_rng(3)
for key in ("disagreement", "spread"):
    M = nominal["scores"][key][ok]
    S = np.nanmax(M, axis=1)
    fa, fa_naive = [], []
    for _ in range(500):
        idx = split_rng.permutation(len(S))
        cal, test = idx[:N_CAL], idx[N_CAL:]
        fa.append(np.mean(S[test] > conformal_threshold(S[cal], ALPHA)))
        pooled = M[cal][np.isfinite(M[cal])]
        fa_naive.append(np.mean(S[test] > np.quantile(pooled, 1 - ALPHA)))
    b4[key] = dict(false_alarm=float(np.mean(fa)), fa_5=float(np.quantile(fa, 0.05)), fa_95=float(np.quantile(fa, 0.95)), naive=float(np.mean(fa_naive)),
                   detect_nominal=float(np.mean(np.nanmax(nominal["scores"][key][~ok], axis=1) > conformal_threshold(S, ALPHA))))
    print(f"{key:13s} false alarms per successful episode: {b4[key]['false_alarm']:.3f} (between {b4[key]['fa_5']:.3f} and {b4[key]['fa_95']:.3f} over calibration sets); "
          f"pooled decisions {b4[key]['naive']:.3f};  alarms on the nominal failures {b4[key]['detect_nominal']:.2f}")
results["b4"] = b4
print(f"nominal success {b4['success']:.3f}; decisions per successful episode {b4['mean_decisions']:.1f}")

# %% [markdown]
# ## B5. Under perturbation
#
# Four changes that the demonstrations did not contain, chosen to show different situations. The policy and the alarm see the position only.
#
# | Name | Change |
# |---|---|
# | start | the episode begins to the right of all demonstrations, $x_0 \sim \mathcal U(0.3, 0.5)$ |
# | wind | a steady drift of 0.02 per step to the right |
# | headwind | a steady drift of 0.02 per step against the direction of travel, $-y$ |
# | hidden | the disc has radius 0.27 in place of 0.22; nothing in the observation says so |
#
# One calibration set of 199 successful nominal episodes, thresholds as in B4. For each case: success rate, share of failed episodes with an alarm, share of successful episodes with an alarm, and the area under the ROC curve (AUC: the probability that a failed episode has the larger score; 0.5 is useless) where both outcomes occur often enough.

# %%
cases = {
    "nominal": {},
    "start": dict(x0=lambda rng, n: np.stack([rng.uniform(0.3, 0.5, n), np.zeros(n)], axis=1)),
    "wind": dict(perturb=lambda t, x, rng: x + np.array([0.02, 0.0])),
    "headwind": dict(perturb=lambda t, x, rng: x + np.array([0.0, -0.02])),
    "hidden": dict(r_obs=0.27),
}
cal = np.flatnonzero(ok)[:N_CAL]
thresholds = {key: conformal_threshold(np.nanmax(nominal["scores"][key][cal], axis=1), ALPHA) for key in ("disagreement", "spread")}
b5 = {}
for name, kw in cases.items():
    r = rollout(policy_flow, 2000, seed=21, monitor=monitor, **kw)
    fail = ~r["ok"]
    row = dict(success=float(r["ok"].mean()), hit=float(r["hit"].mean()))
    for key, q in thresholds.items():
        S = np.nanmax(r["scores"][key], axis=1)
        alarm, both = S > q, min(fail.sum(), (~fail).sum()) >= 50
        row[key] = dict(detected=float(alarm[fail].mean()) if fail.sum() >= 50 else None, false_alarm=float(alarm[~fail].mean()) if (~fail).sum() >= 50 else None,
                        auc=float(stats.mannwhitneyu(S[fail], S[~fail]).statistic / (fail.sum() * (~fail).sum())) if both else None)
    b5[name] = row
    fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
    print(f"{name:9s} success {row['success']:.3f} (collisions {row['hit']:.3f})   " + "   ".join(
        f"{key}: detected {fmt(row[key]['detected'])}, false alarms {fmt(row[key]['false_alarm'])}, AUC {fmt(row[key]['auc'])}" for key in thresholds))
results["b5"] = b5

# %% [markdown]
# **Stop and explain.** (i) Which numbers does the guarantee of B4 cover? (ii) The case "start" has no failures and nearly every episode raises an alarm. Is the detector broken? (iii) Why can no threshold and no calibration set help in the case "hidden"? (iv) Did the claim that disagreement detects failures reproduce?

# %% [markdown] solution
# **Answer.** (i) One: the false alarms in the nominal row, and that on average over calibration sets and new episodes. Detection rates are not covered in any row, not even the nominal one, because failed episodes were never part of the calibration. The false-alarm rates of the other rows are not covered, since those episodes are not exchangeable with the calibration episodes. (ii) It does what it measures. The networks disagree because the input is new; the policy copes all the same. Novelty is not failure. (iii) Every score is a function of the observed positions. The larger disc changes the outcome of an episode and not the observations before it, so up to the collision the scores have the nominal distribution. A detector can report that its input is unusual. It cannot report what its input does not contain. (iv) In part. Failures caused by an input outside the demonstrations (wind, headwind) are detected in the majority of cases. The failures of the nominal task, chunks from between the modes, are not. Their AUC is even below one half: a collision ends the episode early, and the maximum over fewer decisions is smaller. The networks share their architecture, data and smoothness, so they make this error together, and disagreement cannot show an error that is shared. This toy does not reproduce a general failure detector, and it was not built like the systems of the paper.

# %% [markdown]
# ## C1. A sliding block: simulator, and a reference posterior
#
# A block is pushed to speed $v = \kappa u$ ($u$ commanded, $\kappa$ the unknown gain of the pusher) and slides to rest under Coulomb friction. Distance and duration:
#
# $$s = \frac{v^2}{2\mu_jg}, \qquad \tau = \frac{v}{\mu_jg}, \qquad \mu_j = \mu\,e^{0.05\,\xi_j},$$
#
# where $\xi_j \sim \mathcal N(0, 1)$ is the local state of the floor in push $j$. Measured with noise 5 mm and 10 ms. Four pushes at $u = 0.4, 0.4, 0.8, 0.8$ m/s give $x \in \mathbb R^8$. Prior: $\mu \sim \mathcal U(0.1, 0.6)$, $\kappa \sim \mathcal U(0.7, 1.2)$. All numbers are assumptions.
#
# The "real" world of C3 has an additional viscous drag, $\dot v = -\mu_jg - cv$, for which `slide` is already written. Write `simulate`. The reference posterior (`grid_posterior`, given) integrates over $\xi_j$ numerically; it exists only because the simulator is this small.

# %%
G, U_CAL = 9.81, np.array([0.4, 0.4, 0.8, 0.8])
LO, HI = np.array([0.1, 0.7]), np.array([0.6, 1.2])
SD_S, SD_T, SD_MU = 0.005, 0.010, 0.05

def slide(v, mu, c):
    """Distance and duration of a slide with deceleration mu g + c v (c = 0 allowed)."""
    b = mu * G
    z = c * v / b
    small = z < 1e-3
    zs = np.where(small, 1.0, z)
    dist = np.where(small, 0.5 - z / 3, (zs - np.log1p(zs)) / zs**2) * v**2 / b
    dur = np.where(small, 1 - z / 2, np.log1p(zs) / zs) * v / b
    return dist, dur

def simulate(theta, rng, c=0.0, u=U_CAL):
    """theta (n, 2) = (mu, kappa); c scalar or (n,). Returns x (n, 2 len(u)): distances, then durations."""
    theta, c = np.atleast_2d(theta), np.broadcast_to(c, len(np.atleast_2d(theta)))[:, None]
    # >>> SOLUTION
    mu_j = theta[:, :1] * np.exp(SD_MU * rng.normal(size=(len(theta), len(u))))
    s, tau = slide(theta[:, 1:] * u, mu_j, c)
    return np.hstack([s + SD_S * rng.normal(size=s.shape), tau + SD_T * rng.normal(size=s.shape)])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def grid_posterior(x, u=U_CAL, n=120):
    """Posterior of (mu, kappa) under the simulator without drag, on a grid over the prior box."""
    mu, ka = (LO[j] + (HI[j] - LO[j]) * (np.arange(n) + 0.5) / n for j in range(2))
    xi = np.linspace(-4, 4, 41)
    w = stats.norm.pdf(xi); w /= w.sum()
    logp = np.zeros((n, n))
    for j, uj in enumerate(u):
        s, tau = slide((ka * uj)[None, :, None], (mu[:, None] * np.exp(SD_MU * xi))[:, None, :], 0.0)
        e = -0.5 * ((x[j] - s) / SD_S) ** 2 - 0.5 * ((x[len(u) + j] - tau) / SD_T) ** 2
        top = e.max(axis=2, keepdims=True)
        logp += top[..., 0] + np.log((np.exp(e - top) * w).sum(axis=2))
    p = np.exp(logp - logp.max()); p /= p.sum()
    return mu, ka, p

def grid_draws(x, n_draws, rng, **kw):
    mu, ka, p = grid_posterior(x, **kw)
    idx = rng.choice(p.size, size=n_draws, p=p.ravel())
    return np.column_stack([mu[idx // p.shape[1]], ka[idx % p.shape[1]]])

rng = np.random.default_rng(580)
theta_o = np.array([[0.30, 1.0]])
x_o = simulate(theta_o, rng)[0]
d_ref = grid_draws(x_o, 20_000, rng)
q_of = lambda th: th[:, 1] ** 2 / th[:, 0]
c1 = dict(mean=d_ref.mean(axis=0).tolist(), sd=d_ref.std(axis=0).tolist(), corr=float(np.corrcoef(d_ref.T)[0, 1]),
          rel_mu=float(d_ref[:, 0].std() / d_ref[:, 0].mean()), rel_kappa=float(d_ref[:, 1].std() / d_ref[:, 1].mean()), rel_q=float(q_of(d_ref).std() / q_of(d_ref).mean()))
results["c1"] = c1
print("observation: distances", np.round(x_o[:4], 4), " durations", np.round(x_o[4:], 3))
print(f"reference posterior: mu {c1['mean'][0]:.3f} +- {c1['sd'][0]:.3f}, kappa {c1['mean'][1]:.3f} +- {c1['sd'][1]:.3f}, correlation {c1['corr']:.2f};  relative: mu {c1['rel_mu']:.3f}, kappa {c1['rel_kappa']:.3f}, kappa^2/mu {c1['rel_q']:.3f}")

# %% [markdown]
# ## C2. Neural posterior estimation and simulation-based calibration
#
# As in Week 2.6: `sbi`'s `NPE` with a small neural spline flow, 20 000 simulations. The network is given four summaries, the mean distance and the mean duration at each commanded speed (`summarise`); little is lost, as the comparison with the reference shows. Write `train_npe` and the ranks. Check with 1000 replicates and 99 posterior draws each. The result belongs to one trained network: on another processor the training ends elsewhere, and there the same recipe has failed this check for one quantity (p = 0.00001). If yours fails, do not use the posterior; train on more simulations or for longer and check again.

# %%
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform
from sbi.utils.tracking import TensorBoardTracker
from torch.utils.tensorboard import SummaryWriter

LOG_DIR = tempfile.mkdtemp(prefix="sbi-logs-")

def summarise(x): return 0.5 * (x[..., [0, 2, 4, 6]] + x[..., [1, 3, 5, 7]])

def train_npe(theta, x, low, high, seed):
    torch.manual_seed(seed)
    # >>> SOLUTION
    trainer = NPE(prior=BoxUniform(low=f32(low), high=f32(high)), density_estimator=posterior_nn("nsf", hidden_features=40, num_transforms=2),
                  tracker=TensorBoardTracker(SummaryWriter(LOG_DIR)), show_progress_bars=False)
    trainer.append_simulations(f32(theta), f32(summarise(x)))
    trainer.train(training_batch_size=500, learning_rate=2e-3, max_num_epochs=15, stop_after_epochs=1000)
    trainer.train(training_batch_size=500, learning_rate=2e-4, max_num_epochs=25, stop_after_epochs=1000, resume_training=True)
    return trainer.build_posterior()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def npe_draws(post, x, n):
    """(N, n, dim) posterior draws for N observations."""
    return post.sample_batched((n,), x=f32(summarise(np.atleast_2d(x))), show_progress_bars=False).numpy().transpose(1, 0, 2)

def ranks(truth, draws):
    """Rank of truth (N,) among draws (N, L)."""
    # >>> SOLUTION
    return (draws < truth[:, None]).sum(axis=1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def rank_p(r, L=99, bins=20):
    """Chi-square p-value for uniformity."""
    return float(stats.chisquare(np.bincount(r * bins // (L + 1), minlength=bins)).pvalue)

t0 = time.time()
sim_rng = np.random.default_rng(581)
N_SIM, N_SBC = 20_000, 1000
th_tr = sim_rng.uniform(LO, HI, size=(N_SIM, 2))
npe = train_npe(th_tr, simulate(th_tr, sim_rng), LO, HI, seed=0)
torch.manual_seed(1)
d_npe = npe_draws(npe, x_o, 5000)[0]
th_sbc = sim_rng.uniform(LO, HI, size=(N_SBC, 2))
d_sbc = npe_draws(npe, simulate(th_sbc, sim_rng), 99)
quantities = {"mu": lambda th: th[..., 0], "kappa": lambda th: th[..., 1], "q": lambda th: th[..., 1] ** 2 / th[..., 0]}
cover90 = lambda truth, dr: float(np.mean(np.abs(ranks(truth, dr) - 49.5) < 45))      # 90 of the 100 possible ranks
c2 = dict(mean=d_npe.mean(axis=0).tolist(), sd=d_npe.std(axis=0).tolist(), corr=float(np.corrcoef(d_npe.T)[0, 1]))
for name, f in quantities.items():
    c2[name] = dict(p=rank_p(ranks(f(th_sbc), f(d_sbc))), cover90=cover90(f(th_sbc), f(d_sbc)))
results["c2"] = c2
print(f"NPE at x_o: mu {c2['mean'][0]:.3f} +- {c2['sd'][0]:.3f}, kappa {c2['mean'][1]:.3f} +- {c2['sd'][1]:.3f}, correlation {c2['corr']:.2f}   ({time.time() - t0:.0f} s)")
print("SBC on the simulator:", {k: (round(c2[k]["p"], 3), round(c2[k]["cover90"], 3)) for k in quantities}, " (p-value, coverage of the central 90 %)")

# %% [markdown]
# ## C3. The real floor has drag
#
# The 1000 test worlds now have drag $c = 1$ s$^{-1}$, which the simulator does not contain. Infer $(\mu, \kappa)$ as before. Two questions: is the posterior right about the parameters, and would the data have told you? For the second use the eight residuals: $n - p = 6$ directions are free. The statistic is the apparent loss of friction with speed,
#
# $$D = \log\frac{s_3 + s_4}{s_1 + s_2} - \log 4,$$
#
# which is zero on average (up to noise) without drag and negative with it. Its reference distribution is the posterior predictive of the fitted simulator.

# %%
stat_D = lambda x: np.log(np.maximum(x[..., 2] + x[..., 3], 1e-4) / np.maximum(x[..., 0] + x[..., 1], 1e-4)) - np.log(4)
C_REAL = 1.0
x_real = simulate(th_sbc, sim_rng, c=C_REAL)
torch.manual_seed(2)
d_real = npe_draws(npe, x_real, 99)

def ppc_p(x, draws, rng):
    """One-sided posterior predictive p-value of D for each observation."""
    N, L, _ = draws.shape
    # >>> SOLUTION
    rep = stat_D(simulate(draws.reshape(N * L, 2), rng)).reshape(N, L)
    return (1 + (rep <= stat_D(x)[:, None]).sum(axis=1)) / (L + 1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

c3 = {name: dict(p=rank_p(ranks(f(th_sbc), f(d_real))), cover90=cover90(f(th_sbc), f(d_real)),
                 bias=float(np.median(np.median(f(d_real), axis=1) / f(th_sbc) - 1))) for name, f in quantities.items()}
c3["ppc_reject"] = float(np.mean(ppc_p(x_real, d_real, sim_rng) < 0.05))
results["c3"] = c3
print("real floor:", {k: (round(c3[k]["cover90"], 3), round(c3[k]["bias"], 3)) for k in quantities}, " (coverage of the central 90 %, median relative bias)")
print(f"posterior predictive check on D rejects at 5 %: {c3['ppc_reject']:.2f} of the worlds")

# %% [markdown]
# ## C4. From the posterior to an action
#
# Task: one push that slides the block 1 m. Choose $u$ to minimise the mean squared miss over a cloud of parameter values (domain randomisation): the uniform prior, or the posterior of this world. Without drag, $s = Qu^2$ with $Q = \kappa^2/(2\mu_jg)$. Derive the minimiser and write `best_u`.
#
# Then three repairs for the floor with drag: (a) a simulator with $c \sim \mathcal U(0, 1.5)$ as a third unknown, trained anew; (b) the *wrong* simulator, calibrated with pushes at $u = 1.6$ and 2.4 m/s, close to the speeds the task needs. (For (b) the grid posterior is used, on the first 200 worlds.)

# %%
TARGET = 1.0

def best_u(draws, rng):
    """Commanded speed per world, draws (N, L, 2): minimise the average of (Q u^2 - TARGET)^2 over the cloud."""
    # >>> SOLUTION
    Q = draws[..., 1] ** 2 / (2 * G * draws[..., 0] * np.exp(SD_MU * rng.normal(size=draws.shape[:2])))
    return np.sqrt(TARGET * Q.mean(axis=1) / (Q**2).mean(axis=1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def best_u_drag(draws, rng, grid=np.linspace(0.8, 6, 105)):
    """The same by search, for clouds (N, L, 3) that contain the drag."""
    mu_j = draws[..., 0] * np.exp(SD_MU * rng.normal(size=draws.shape[:2]))
    loss = np.stack([((slide(draws[..., 1] * u, mu_j, draws[..., 2])[0] - TARGET) ** 2).mean(axis=1) for u in grid], axis=1)
    return grid[loss.argmin(axis=1)]

def miss(u, theta, c, rng):
    """Distance minus target when u (N,) is executed in the worlds theta."""
    return slide(theta[:, 1] * u, theta[:, 0] * np.exp(SD_MU * rng.normal(size=len(theta))), c)[0] - TARGET

rms = lambda e: float(np.sqrt(np.mean(e**2)))
act = np.random.default_rng(582)
prior_cloud = np.broadcast_to(act.uniform(LO, HI, size=(1, 4000, 2)), (1, 4000, 2))
u_prior = np.repeat(best_u(prior_cloud, act), N_SBC)
u_post, u_real = best_u(d_sbc, act), best_u(d_real, act)
c4 = {"sim_prior": rms(miss(u_prior, th_sbc, 0.0, act)), "sim_posterior": rms(miss(u_post, th_sbc, 0.0, act)),
      "sim_known": rms(miss(np.sqrt(2 * G * th_sbc[:, 0] * TARGET) / th_sbc[:, 1], th_sbc, 0.0, act)),
      "real_prior": rms(miss(u_prior, th_sbc, C_REAL, act)), "real_posterior": rms(miss(u_real, th_sbc, C_REAL, act)),
      "real_posterior_mean": float(np.mean(miss(u_real, th_sbc, C_REAL, act)))}

# (a) drag inside the simulator
LO3, HI3 = np.append(LO, 0.0), np.append(HI, 1.5)
th3 = sim_rng.uniform(LO3, HI3, size=(N_SIM, 3))
npe3 = train_npe(th3, simulate(th3[:, :2], sim_rng, c=th3[:, 2]), LO3, HI3, seed=3)
torch.manual_seed(4)
d3 = npe_draws(npe3, x_real, 99)
c4["cover90_mu_extended"] = cover90(th_sbc[:, 0], d3[:, :, 0])
c4["sd_c_ratio"] = float(d3[:, :, 2].std(axis=1).mean() / (1.5 / np.sqrt(12)))
e3 = miss(best_u_drag(d3, act), th_sbc, C_REAL, act)
c4["real_extended"], c4["real_extended_mean"] = rms(e3), float(e3.mean())

# (b) the wrong simulator, calibrated where the task is
U_NEAR, n_b = np.array([1.6, 1.6, 2.4, 2.4]), 200
x_near = simulate(th_sbc[:n_b], sim_rng, c=C_REAL, u=U_NEAR)
d_near = np.stack([grid_draws(x, 99, act, u=U_NEAR, n=60) for x in x_near])
c4["real_near"] = rms(miss(best_u(d_near, act), th_sbc[:n_b], C_REAL, act))
c4["cover90_mu_near"] = cover90(th_sbc[:n_b, 0], d_near[:, :, 0])
c4["u_needed"] = float(np.median(u_real))
results["c4"] = c4
for k, v in c4.items():
    print(f"{k:22s} {v:+.3f}")

# %% [markdown]
# **Stop and explain.** Simulation-based calibration passed in C2. What did it certify, and which of the later numbers does it say nothing about? Why does repair (b) help the push although its friction coefficient is wrong?

# %% [markdown] solution
# **Answer.** It certified that the network inverts the *simulator* well, on average over the prior. The floor with drag never entered, so neither the coverage of C3 nor any "real" row of C4 follows. Repair (b) fits an effective friction at speeds close to those of the task. The fitted $\mu$ is not the Coulomb coefficient, and its interval misses it, but the distance at similar speeds is reproduced, because the error of the simulator has been absorbed where it matters. The same calibration would be wrong for a slow push. Repair (a) gives parameters that mean what they say and pays with a wider posterior: pushes at 0.4 and 0.8 m/s say little about the drag. Adequacy is a relation between a simulator, its calibration data and a purpose.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
save_results(results)
