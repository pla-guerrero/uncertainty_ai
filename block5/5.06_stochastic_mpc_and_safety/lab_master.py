# %% [markdown]
# # Lab 5.6 — Stochastic MPC and safety
#
# **Practice, 6 h** (Part A about 2.5 h, Part B about 3.5 h). Part A, from scratch: the weights of path-integral control, two tightenings of a chance constraint, a barrier-function filter and its failures, and the unit of a conformal margin. Part B, with MuJoCo: a quadrotor flown by MPPI past a mast in wind, with a filter, a learned residual and four margins; nominal against empirical violation rates.
#
# **This is a teaching simulation. Nothing in it is evidence that a controller is safe to fly.** The vehicle, the wind, the controller gains and the keep-out radius are invented; state is known without error; there are no delays, no contacts, no motor dynamics and no failures.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.6` marks it.
#
# Part B needs `pip install mujoco` (about 60 MB installed; the lab was written with version 4.2.0).

# %%
import time

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy import optimize, stats

from uqcourse.evaluation import clopper_pearson
from uqcourse.labs import save_results

np.set_printoptions(precision=3, suppress=True)
results = {}
t_start = time.time()

# %% [markdown]
# ## A1. The MPPI weights
#
# Notes, section 2: with prior controls $V \sim p = \mathcal N(0, \Sigma)$ and cost $S(V)$, the distribution that minimises $\mathbb E_q S + \lambda\,\mathrm{KL}(q\,\|\,p)$ is $q^\ast \propto p\,e^{-S/\lambda}$. Samples are drawn around the current plan, $V_k = \hat U + \varepsilon_k$, and weighted with
#
# $$w_k \propto \exp\!\big(-\tfrac1\lambda\big[S(V_k) + \lambda\,\hat U^\top\Sigma^{-1}\varepsilon_k\big]\big), \qquad U \leftarrow \hat U + \textstyle\sum_k w_k\varepsilon_k .$$
#
# Implement the weights (subtract the smallest exponent before taking the exponential) and the effective sample size $1/\sum w_k^2$. Test on one control with $S(v) = \tfrac12(v - 2)^2$ and $\Sigma = 1$, where $q^\ast$ is normal with mean $2/(1 + \lambda)$.

# %%
def mppi_weights(S, cross, lam):
    """Normalised weights along axis 0. S: cost of each sample; cross: U^T Sigma^-1 eps of each sample."""
    # >>> SOLUTION
    c = S + lam * cross
    w = np.exp(-(c - c.min(axis=0)) / lam)
    return w / w.sum(axis=0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def ess(w):
    """Effective sample size along axis 0."""
    # >>> SOLUTION
    return 1 / (w**2).sum(axis=0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(561)
K = 20_000
eps = rng.standard_normal(K)
results["a1"] = {}
print(f"{'lambda':>7s} {'exact mean':>11s} {'from U=0':>9s} {'from U=1.5':>11s} {'no cross term':>14s} {'ESS/K, U=0':>11s} {'ESS/K, U=1.5':>13s} {'free energy':>12s} {'exact':>7s}")
for lam in (0.1, 1.0, 10.0):
    cost = lambda v: 0.5 * (v - 2) ** 2
    w0 = mppi_weights(cost(eps), 0 * eps, lam)
    w1 = mppi_weights(cost(1.5 + eps), 1.5 * eps, lam)
    wx = mppi_weights(cost(1.5 + eps), 0 * eps, lam)
    free = float(-lam * np.log(np.mean(np.exp(-cost(eps) / lam))))
    exact = lam / 2 * np.log(1 + 1 / lam) + lam * 4 / (2 * (1 + lam))
    r = dict(exact=2 / (1 + lam), m0=float(w0 @ eps), m1=float(1.5 + w1 @ eps), no_cross=float(1.5 + wx @ eps),
             ess0=float(ess(w0) / K), ess1=float(ess(w1) / K), free=free, free_exact=float(exact))
    results["a1"][str(lam)] = r
    print(f"{lam:7.1f} {r['exact']:11.3f} {r['m0']:9.3f} {r['m1']:11.3f} {r['no_cross']:14.3f} {r['ess0']:11.3f} {r['ess1']:13.3f} {free:12.3f} {exact:7.3f}")

# %% [markdown]
# **Stop and explain.** (1) Why do the plans $\hat U = 0$ and $\hat U = 1.5$ lead to the same answer, and what is the answer without the cross term an answer to? (2) What does a small $\lambda$ buy, and what does it cost?

# %% [markdown] solution
# **Answer.** (1) $q^\ast$ does not depend on where the samples come from; the cross term is the ratio $p/q_{\hat U}$ that corrects for it. Without it the prior is centred on the current plan: the control effort is forgiven, and repeated updates creep towards the unpenalised optimum 2. (2) $\lambda$ is both the temperature and the price of control, $\tfrac\lambda2U^\top\Sigma^{-1}U$. A small value gives a plan close to the optimum of $S$ and concentrates the weight on few samples. Starting near $q^\ast$ raises the effective sample, which is why MPPI warm-starts; starting far from it lowers it, as $\hat U = 1.5$ does at $\lambda = 10$. In one dimension the loss looks harmless; in the flight of Part B the plan has ten numbers.

# %% [markdown]
# ## A2. Two tightenings of a chance constraint
#
# The requirement $P(\mathbf a^\top\mathbf x \le b) \ge 1 - \delta$ becomes $\mathbf a^\top\boldsymbol\mu \le b - \kappa\sqrt{\mathbf a^\top\Sigma\mathbf a}$, with $\kappa = \Phi^{-1}(1-\delta)$ if the error is normal and $\kappa = \sqrt{(1-\delta)/\delta}$ for any error with that mean and variance. Implement both. Then put the mean exactly on the tightened bound and count violations for errors of unit variance: normal, Student-$t$ with 3 degrees of freedom, a shifted exponential, and the two-point distribution that is extremal for the Gaussian margin.

# %%
def kappa_gauss(delta):
    # >>> SOLUTION
    return stats.norm.ppf(1 - delta)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def kappa_cantelli(delta):
    # >>> SOLUTION
    return np.sqrt((1 - delta) / delta)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def two_point(kappa, size, rng):
    """Mean 0, variance 1, with P(Z >= kappa) = 1/(1 + kappa^2): the largest value Cantelli's inequality allows."""
    p = 1 / (1 + kappa**2)
    return np.where(rng.random(size) < p, kappa, -1 / kappa)

rng = np.random.default_rng(562)
M = 1_000_000
draw = {"normal": rng.standard_normal(M), "student_t3": rng.standard_t(3, M) / np.sqrt(3), "exponential": rng.exponential(1, M) - 1}
results["a2"] = {}
print(f"{'delta':>6s} {'margin':>9s} {'kappa':>7s} " + " ".join(f"{k:>12s}" for k in (*draw, "two_point")))
for delta in (0.1, 0.05, 0.01):
    for name, kap in (("gauss", kappa_gauss(delta)), ("cantelli", kappa_cantelli(delta))):
        rate = {k: float(np.mean(z >= kap)) for k, z in draw.items()}
        rate["two_point"] = float(np.mean(two_point(kap, M, rng) >= kap))
        results["a2"][f"{name}_{delta}"] = dict(kappa=float(kap), **rate)
        print(f"{delta:6.2f} {name:>9s} {kap:7.3f} " + " ".join(f"{v:12.4f}" for v in rate.values()))

# %% [markdown]
# **Stop and explain.** (1) The heavy-tailed Student distribution violates the 5 % Gaussian margin *less* often than promised and the 1 % margin more often. Why? (2) At $\delta = 0.01$ Cantelli's margin is more than four times the Gaussian one. When is paying it justified, and which assumption does it still make?

# %% [markdown] solution
# **Answer.** (1) At fixed variance, heavy tails are paid for by a narrower centre. The two distribution functions cross: beyond the crossing the Student tail is larger, inside it is smaller. A check of a safety margin at 5 % says nothing about 1 %. (2) When only a mean and a variance are known, and the shape is not: no smaller margin that depends on these two numbers alone is valid for every shape. It still assumes that the mean and the variance are the true ones for the situation at hand. An estimated variance, or a mean learned elsewhere, is outside the theorem; that is what fails in Part B.

# %% [markdown]
# ## A3. A barrier-function filter
#
# The filter changes the planned control as little as possible: $\min_{\mathbf u}\tfrac12\lVert\mathbf u - \mathbf u_0\rVert^2$ subject to $\mathbf a^\top\mathbf u \ge c$. Implement the closed form for one constraint per row, and check it against a numerical solver.

# %%
def safety_filter(u0, a, c):
    """Closest u to u0 with a.u >= c; u0, a of shape (n, m), c of shape (n,)."""
    # >>> SOLUTION
    gap = np.maximum(0.0, c - (a * u0).sum(-1))
    return u0 + (gap / (a**2).sum(-1))[:, None] * a
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

rng = np.random.default_rng(563)
U0, A, Cc = rng.standard_normal((100, 2)), rng.standard_normal((100, 2)), rng.standard_normal(100)
U = safety_filter(U0, A, Cc)
ref = np.array([optimize.minimize(lambda u: 0.5 * np.sum((u - u0) ** 2), u0, jac=lambda u: u - u0, method="SLSQP",
                                  constraints=dict(type="ineq", fun=lambda u: a @ u - c, jac=lambda u: a)).x
                for u0, a, c in zip(U0, A, Cc)])
results["a3"] = dict(max_diff=float(np.abs(U - ref).max()), active=float(np.mean(np.abs(U - U0).sum(1) > 0)))
print(f"largest difference from the solver {results['a3']['max_diff']:.1e}; filter active in {results['a3']['active']:.0%} of cases")

# %% [markdown]
# Now the sampled system. A vehicle in front of a wall, $h = x \ge 0$, with the planner always pushing into the wall.
#
# - **Velocity control**, $\dot x = u$: the filter demands $u \ge -\gamma x$ and holds the value for $T$.
# - **Acceleration control**, $\ddot x = u + e$: the input appears only in $\ddot h$. With $\psi = \dot h + k_1h$ the condition $\dot\psi + k_2\psi \ge 0$ reads $u \ge -(k_1 + k_2)\dot x - k_1k_2x$ (the filter knows nothing of $e$).
#
# Complete the two simulations, with the exact motion over one period, and record the deepest penetration.

# %%
def wall_velocity(gamma_T, steps=40):
    """Smallest x for x(0) = 1 when the filter is always active (gamma = 1)."""
    x, low = 1.0, 1.0
    for _ in range(steps):
        # >>> SOLUTION
        x = x + gamma_T * (-x)
        # === STUB
        #| x = ...   # TODO: one period of the velocity-controlled vehicle
        # <<< END
        low = min(low, x)
    return low

def wall_acceleration(T, e=0.0, k=2.0, t_end=20.0, push=-3.0):
    """Smallest and final x for k1 = k2 = k, start x = 2, v = 0, planner u0 = push, disturbance e."""
    x, v, low = 2.0, 0.0, 2.0
    for _ in range(round(t_end / T)):
        # >>> SOLUTION
        u = max(push, -2 * k * v - k * k * x)
        # === STUB
        #| u = ...   # TODO: filtered acceleration
        # <<< END
        s = np.linspace(0, T, 11)
        low = min(low, float(np.min(x + v * s + 0.5 * (u + e) * s**2)))
        x, v = x + v * T + 0.5 * (u + e) * T**2, v + (u + e) * T
    return low, x

results["a3"]["velocity"] = {str(g): float(wall_velocity(g)) for g in (0.5, 1.0, 1.5, 2.5)}
print("velocity control, lowest x by gamma*T:", {k: float(f"{v:.3g}") for k, v in results["a3"]["velocity"].items()})
results["a3"]["period"] = {str(T): float(wall_acceleration(T)[0]) for T in (0.01, 0.05, 0.2, 0.5)}
print("acceleration control, lowest x by period T:", {k: round(v, 4) for k, v in results["a3"]["period"].items()})
results["a3"]["error"] = {str(e): [float(q) for q in wall_acceleration(0.05, e)] for e in (0.0, -0.5, -1.0, -2.0)}
print("model error e, lowest and final x at T = 0.05:", {k: [round(q, 3) for q in v] for k, v in results["a3"]["error"].items()})

# %% [markdown]
# **Stop and explain.** (1) In continuous time the filter keeps $x \ge 0$ for every $\gamma$. Where did the proof use continuous time? (2) Explain the final positions under model error from $k_1k_2$.

# %% [markdown] solution
# **Answer.** (1) It used that the inequality holds at *every* instant. Between samples the control is frozen while $h$ moves, so the condition is enforced with an old state. For velocity control $x \to (1 - \gamma T)x$, which changes sign as soon as $\gamma T > 1$ and diverges for $\gamma T > 2$. (2) At rest against the constraint $u = -k_1k_2x$ and $u + e = 0$, so $x = e/(k_1k_2) = e/4$: the vehicle settles inside the forbidden zone by the size of the model error over $k_1k_2$. Stiffer gains reduce it and need faster sampling.

# %% [markdown]
# ## A4. The unit of a conformal margin
#
# A margin is meant to hold for a whole flight. Flight $i$ has scores $s_{it} = B_i + G_{it}$, $t = 1, \dots, 70$: a shared part $B_i \sim \mathcal N(0, 0.8^2)$ (the wind of that flight) and a correlated part $G$ (standard deviation 0.6, lag-one correlation 0.9). With 200 calibration flights compute three thresholds at $\alpha = 0.1$:
#
# 1. **steps**: conformal quantile of all $200 \times 70$ steps;
# 2. **steps, Boole**: the same at $\alpha/70$;
# 3. **flights**: conformal quantile of the 200 values $\max_ts_{it}$.
#
# Repeat for 300 calibration sets, each judged on a fixed set of 5000 flights.

# %%
def conformal_quantile(s, alpha):
    """S_(k), k = ceil((n + 1)(1 - alpha)); infinity if k > n."""
    # >>> SOLUTION
    s = np.sort(np.ravel(s)); n = len(s)
    k = int(np.ceil(round((n + 1) * (1 - alpha), 9)))
    return float(s[k - 1]) if k <= n else float("inf")
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def toy_flights(n, rng, T=70, sB=0.8, sG=0.6, phi=0.9):
    G = np.empty((n, T)); G[:, 0] = sG * rng.standard_normal(n)
    for t in range(1, T):
        G[:, t] = phi * G[:, t - 1] + sG * np.sqrt(1 - phi**2) * rng.standard_normal(n)
    return sB * rng.standard_normal((n, 1)) + G

rng = np.random.default_rng(564)
test = toy_flights(5000, rng)
step_ok = {k: [] for k in ("steps", "boole", "flights")}; flight_ok = {k: [] for k in step_ok}
for _ in range(300):
    cal = toy_flights(200, rng)
    # >>> SOLUTION
    q = dict(steps=conformal_quantile(cal, 0.1), boole=conformal_quantile(cal, 0.1 / 70), flights=conformal_quantile(cal.max(1), 0.1))
    # === STUB
    #| q = dict(steps=..., boole=..., flights=...)   # TODO
    # <<< END
    for k in q:
        step_ok[k].append(np.mean(test <= q[k])); flight_ok[k].append(np.mean(test.max(1) <= q[k]))
results["a4"] = {k: dict(step=float(np.mean(step_ok[k])), step_sd=float(np.std(step_ok[k])), flight=float(np.mean(flight_ok[k])), flight_sd=float(np.std(flight_ok[k]))) for k in step_ok}
results["a4"]["beta_sd_steps"] = float(np.sqrt(0.09 / (200 * 70 + 2))); results["a4"]["beta_sd_flights"] = float(np.sqrt(0.09 / 202))
print(f"{'unit':>8s} {'step coverage':>14s} {'sd over sets':>13s} {'flight coverage':>16s} {'sd over sets':>13s}")
for k in step_ok:
    r = results["a4"][k]; print(f"{k:>8s} {r['step']:14.3f} {r['step_sd']:13.4f} {r['flight']:16.3f} {r['flight_sd']:13.4f}")
print(f"sd expected for independent units: steps {results['a4']['beta_sd_steps']:.4f}, flights {results['a4']['beta_sd_flights']:.4f}")

# %% [markdown]
# **Stop and explain.** (1) Which promise does each threshold keep? (2) The step coverage scatters over calibration sets far more than 14 000 independent scores would allow. How many independent scores is a calibration set worth here?

# %% [markdown] solution
# **Answer.** (1) The step quantile covers 90 % of steps and only six flights in ten. Boole's correction keeps the promise for flights and is conservative; it also rests on a tail quantile of 20 or so steps from a few flights. The flight maximum keeps it with equality, because flights are the exchangeable units. (2) Variance $0.09/n_\text{eff}$ equal to the observed squared scatter gives $n_\text{eff}$ of a few hundred, the order of the number of flights, not 14 000. The steps of one flight are not exchangeable with the steps of another flight one by one; the flights are.

# %% [markdown]
# ## B1. A quadrotor in MuJoCo
#
# The model is written below in XML: a free body of 1 kg with four vertical motors. To fly many vehicles at once, one MuJoCo model holds $n$ of them, without contacts, so they cannot interact. Each is one independent flight.
#
# Conventions of Week 5.1: world axes east, north, up; body $x$ towards the nose, $z$ up; $T = (R, \mathbf p)$ takes body to world. MuJoCo's free joint stores position and the quaternion $(w, x, y, z)$ of the same $R$; its velocity holds $\dot{\mathbf p}$ in world axes and $\boldsymbol\omega$ in **body** axes.
#
# Control is layered. MPPI and the filter choose a horizontal acceleration $\mathbf u$; an inner loop tilts the vehicle to produce it. The attitude error is on the right, $\mathbf e_R = \tfrac12(R_d^\top R - R^\top R_d)^\vee \approx \mathrm{Log}(R_d^\top R)$. This code is given; read it, then check the step response.

# %%
GRAV, MASS, ARM, KM = 9.81, 1.0, 0.15, 0.016           # teaching values
INERTIA = np.array([0.010, 0.010, 0.018])
DT, DT_SIM = 0.05, 0.01                                # filter period, physics step

def quad_xml(n):
    """n free bodies with four motors each; contacts are switched off."""
    arms = [(ARM, ARM), (-ARM, ARM), (-ARM, -ARM), (ARM, -ARM)]
    bodies = "".join(
        f'<body name="q{i}" pos="0 0 2"><freejoint/>'
        f'<inertial pos="0 0 0" mass="{MASS}" diaginertia="{INERTIA[0]} {INERTIA[1]} {INERTIA[2]}"/>'
        f'<geom type="box" size="0.1 0.1 0.03" contype="0" conaffinity="0"/>'
        + "".join(f'<site name="m{i}_{k}" pos="{x} {y} 0"/>' for k, (x, y) in enumerate(arms)) + "</body>" for i in range(n))
    motors = "".join(f'<motor site="m{i}_{k}" gear="0 0 1 0 0 {KM * (-1) ** k}" ctrllimited="true" ctrlrange="0 6"/>' for i in range(n) for k in range(4))
    return (f'<mujoco><option timestep="{DT_SIM}" gravity="0 0 {-GRAV}" integrator="implicitfast"/>'
            f"<worldbody>{bodies}</worldbody><actuator>{motors}</actuator></mujoco>")

MIX = np.array([[1, 1, 1, 1], [ARM, ARM, -ARM, -ARM], [-ARM, ARM, ARM, -ARM], [KM, -KM, KM, -KM]])   # motors -> thrust, torque
MIX_INV = np.linalg.inv(MIX)

def rotation(q):
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)

def inner_loop(R, omega, acc):
    """Motor forces that turn the thrust axis towards the commanded world acceleration (n, 3)."""
    f = acc + np.array([0, 0, GRAV]); b3 = f / np.linalg.norm(f, axis=1, keepdims=True)
    b2 = np.cross(b3, np.array([1.0, 0, 0])); b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    Rd = np.stack([np.cross(b2, b3), b2, b3], -1)
    E = np.einsum("nji,njk->nik", Rd, R); E = 0.5 * (E - E.transpose(0, 2, 1))
    e_R = np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
    torque = INERTIA * (-np.array([1600.0, 1600, 25]) * e_R - np.array([64.0, 64, 8]) * omega) + np.cross(omega, INERTIA * omega)
    thrust = MASS * (f * R[:, :, 2]).sum(1)
    return np.clip(np.column_stack([thrust, torque]) @ MIX_INV.T, 0, 6)

m = mujoco.MjModel.from_xml_string(quad_xml(1)); d = mujoco.MjData(m); d.qpos[2] = 2
acc = []
for k in range(60):
    v0 = d.qvel[0]
    d.ctrl[:] = inner_loop(rotation(d.qpos[None, 3:]), d.qvel[None, 3:], np.array([[2.0, 0, 0]])).ravel()
    mujoco.mj_step(m, d); acc.append((d.qvel[0] - v0) / DT_SIM)
acc = np.array(acc); t63 = DT_SIM * (1 + int(np.argmax(acc > 2 * (1 - np.exp(-1)))))
results["b1"] = dict(t63=float(t63), first_period=float(acc[:5].mean() / 2), final=float(acc[-5:].mean()), mujoco=mujoco.__version__)
print(f"command 2 m/s2: 63 % reached after {t63:.2f} s; mean over the first filter period {results['b1']['first_period']:.0%} of the command; final {acc[-5:].mean():.3f}")

# %% [markdown]
# The planner treats the vehicle as $\ddot{\mathbf p} = \mathbf u$. The step response shows what this leaves out: the acceleration arrives late. B3 measures how much that matters in flight.
#
# ## B2. MPPI and the filter in calm air
#
# **Mission.** Fly east at 2 m/s along the line $y = 1.2$ m, past a mast at the origin with a keep-out circle of radius 1 m (a vertical cylinder). $h = \lVert\mathbf p\rVert - 1$. Height is held by a separate loop.
#
# **Planner.** Every 0.1 s, 64 samples over 1.5 s. The plan is a polygon with 5 knots per axis, and the noise is drawn at the knots ($\sigma = 1$ m/s², $\lambda = 2$): ten numbers, and smooth commands. Cost: speed error, distance from the line, a penalty inside the circle.
#
# **Filter.** Every 0.05 s. With $\mathbf n$ the outward unit vector, $\dot h = \mathbf n^\top\mathbf v$ and $\ddot h = (\lVert\mathbf v\rVert^2 - \dot h^2)/\lVert\mathbf p\rVert + \mathbf n^\top\ddot{\mathbf p}$. Write `barrier`, which returns $\mathbf n$, the bound $c$ in $\mathbf n^\top\ddot{\mathbf p} \ge c$ for $k_1 = k_2 = 2$, and $h$; and the weighting step in `mppi`.

# %%
R_KEEP, LINE, K1, K2, A_MAX = 1.0, 1.2, 2.0, 2.0, 6.0
N_KNOT, HORIZON, H_PLAN, N_SAMPLE, SIG_U, LAM = 5, 15, 0.1, 64, 1.0, 2.0
TAU = np.linspace(0, HORIZON * H_PLAN, N_KNOT)
at_times = lambda t: np.stack([np.interp(t, TAU, np.eye(N_KNOT)[j]) for j in range(N_KNOT)], -1)
TO_STEPS, SHIFT = at_times(np.arange(HORIZON) * H_PLAN), at_times(TAU + H_PLAN)

def barrier(p, v):
    """Outward normal n, lower bound c on n.acceleration, and h, for each vehicle."""
    # >>> SOLUTION
    r = np.linalg.norm(p, axis=1); n = p / r[:, None]; h = r - R_KEEP
    hd = (n * v).sum(1)
    return n, -((v**2).sum(1) - hd**2) / r - (K1 + K2) * hd - K1 * K2 * h, h
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def mppi(p0, v0, U, line, mean_residual, rng):
    """One update of the plans U (n, knots, 2); returns the plans and the effective sample sizes."""
    n = len(p0)
    e = SIG_U * rng.standard_normal((N_SAMPLE // 2, n, N_KNOT, 2), dtype=np.float32); e = np.concatenate([e, -e])
    acc = np.einsum("tj,knji->tkni", TO_STEPS, U[None] + e).astype(np.float32)
    p = np.broadcast_to(p0, (N_SAMPLE, n, 2)).astype(np.float32); v = np.broadcast_to(v0, (N_SAMPLE, n, 2)).astype(np.float32)
    S = np.zeros((N_SAMPLE, n))
    for t in range(HORIZON):
        a = acc[t] + mean_residual(p[..., 1], v)
        p = p + H_PLAN * v + 0.5 * H_PLAN**2 * a; v = v + H_PLAN * a
        S += H_PLAN * (5 * ((v[..., 0] - 2) ** 2 + 0.3 * v[..., 1] ** 2) + 10 * (p[..., 1] - line) ** 2 + 200 * ((p**2).sum(-1) < R_KEEP**2))
    # >>> SOLUTION
    w = mppi_weights(S, (U[None] * e).sum((-1, -2)) / SIG_U**2, LAM)
    U = U + np.einsum("kn,knji->nji", w, e)
    # === STUB
    #| w = ...   # TODO: weights, shape (samples, n)
    #| U = ...   # TODO: updated plans
    # <<< END
    return np.clip(U, -A_MAX, A_MAX), ess(w)

# %% [markdown]
# The wind and the flight loop are given. The wind has a part that is constant over a flight (mean $-2$ m/s towards the mast, standard deviation 0.8 m/s between flights), gusts, and a hedge: it is weaker close to the mast and up to 1.8 times stronger beyond $y \approx 1.2$ m. It acts through a linear drag of 0.35 s⁻¹. All of this is invented.
#
# `fly` takes the residual model (`None` at first) and the margin factor $\kappa$, and applies the filter with the bound $c - \mu + \kappa s$: $\mu$ and $s$ are the predicted mean and standard deviation of $\mathbf n^\top\mathbf d$, where $\mathbf d = \ddot{\mathbf p} - \mathbf u$ is everything the double integrator does not know.

# %%
CD = 0.35
hedge = lambda y: 1 + 0.8 / (1 + np.exp(-(y - 1.2) / 0.15))

def fly(n, seed, use_filter=True, model=None, kappa=0.0, wind=True, line=LINE, t_end=3.5):
    """n independent flights. Returns arrays (n, steps, ...) at the filter times and the smallest h of each flight."""
    rng = np.random.default_rng(seed); m = mujoco.MjModel.from_xml_string(quad_xml(n)); d = mujoco.MjData(m)
    Q, V = d.qpos.reshape(n, 7), d.qvel.reshape(n, 6)                      # views into MuJoCo's state
    Q[:, 0] = -3; Q[:, 1] = line + 0.1 * rng.standard_normal(n); Q[:, 2] = 2; V[:, 0] = 2
    W = wind * (np.array([0.0, -2.0]) + np.array([0.5, 0.8]) * rng.standard_normal((n, 2)))
    gust = wind * 0.7 * rng.standard_normal((n, 2))
    U = np.zeros((n, N_KNOT, 2)); log = []; h_min = np.full(n, np.inf); n_eff = []
    no_residual = lambda y, v: 0.0
    for k in range(round(t_end / DT)):
        p, v = Q[:, :2].copy(), V[:, :2].copy()
        if k % 2 == 0:
            U, ne = mppi(p, v, np.einsum("ij,njk->nik", SHIFT, U) if k else U, line, model.mean if model else no_residual, rng); n_eff.append(ne)
            u0 = U[:, 0].copy()
        else:
            u0 = U[:, 0] + (U[:, 1] - U[:, 0]) * DT / TAU[1]
        nrm, c, h = barrier(p, v)
        mu, s = np.zeros(n), np.ones(n)
        if model:
            mu = (nrm * model.mean(p[:, 1], v)).sum(1); s = np.sqrt((nrm**2 * model.sd(p[:, 1], v) ** 2).sum(1))
        u = safety_filter(u0, nrm, c - mu + kappa * s) if use_filter else u0
        u = u * np.minimum(1, A_MAX / np.maximum(np.linalg.norm(u, axis=1), 1e-9))[:, None]
        drag = np.zeros((n, 2))
        for _ in range(round(DT / DT_SIM)):
            gust = gust - gust * DT_SIM / 0.7 + wind * 0.7 * np.sqrt(2 * DT_SIM / 0.7) * rng.standard_normal((n, 2))
            f = wind * CD * ((W + gust) * hedge(Q[:, 1])[:, None] - V[:, :2]); drag += f * DT_SIM / DT
            d.xfrc_applied[1:, :2] = MASS * f
            d.ctrl[:] = inner_loop(rotation(Q[:, 3:]), V[:, 3:], np.column_stack([u, 4 * (2 - Q[:, 2]) - 3 * V[:, 2]])).ravel()
            mujoco.mj_step(m, d)
            h_min = np.minimum(h_min, np.linalg.norm(Q[:, :2], axis=1) - R_KEEP)
        log.append(dict(p=p, v=v, u0=u0, u=u, a=(V[:, :2] - v) / DT, drag=drag, nrm=nrm, h=h, mu=mu, s=s))
    out = {key: np.stack([r[key] for r in log], 1) for key in log[0]}
    out.update(wind_y=W[:, 1], h_min=h_min, n_eff=np.concatenate(n_eff), x_end=Q[:, 0].copy())
    return out

t0 = time.time()
calm = {name: fly(40, 5600, use_filter=f, wind=False) for name, f in (("planner only", False), ("with filter", True))}
results["b2"] = {}
for name, o in calm.items():
    near = o["h"] < 1.2; act = np.abs(o["u"] - o["u0"]).sum(-1) > 1e-9
    results["b2"][name] = dict(h_min=float(o["h_min"].min()), h_med=float(np.median(o["h_min"])), active=float(act[near].mean()), n_eff=float(np.median(o["n_eff"])), x_end=float(np.median(o["x_end"])))
    r = results["b2"][name]; print(f"{name:13s} smallest clearance {r['h_min']:.3f} m, median {r['h_med']:.3f} m; filter active in {r['active']:.0%} of near steps; median effective samples {r['n_eff']:.0f} of {N_SAMPLE}; median final x {r['x_end']:.1f} m")
print(f"({time.time() - t0:.0f} s)")

# %% [markdown]
# **Stop and explain.** No flight of the planner alone enters the circle in calm air, and still the filter intervenes. On what grounds, and what does it do to the flight?

# %% [markdown] solution
# **Answer.** The filter does not ask whether the circle will be entered. It limits how fast $h$ may shrink at each instant, $\dot\psi + k_2\psi \ge 0$, and a planner that approaches the mast at speed breaks this limit long before the circle. The filter is sufficient for safety and not necessary; the intervention pushes the vehicle outwards and costs clearance that the mission did not ask for. Smaller $k_1, k_2$ intervene earlier, larger ones later and harder.

# %% [markdown]
# ## B3. Wind, and a learned residual with uncertainty
#
# 40 training flights in wind, with the filter and no residual model, on lines between $y = 0.9$ and 1.35 m. From them learn $\mathbf d$ as a function of $y$ and $\mathbf v$, one Gaussian process per axis (Week 2.1) with kernel $c_v^2vv' + c_y^2e^{-(y-y')^2/2\ell^2}$ and white noise, on 300 steps drawn at random. The class is given. `sd` is the predictive standard deviation of one new $d$, noise included.

# %%
class ResidualGP:
    def __init__(self, y, v, d, noise, cv=0.5, cy=1.5, ell=0.7):
        self.y, self.v, self.noise, self.cv, self.cy, self.ell = y, v, np.asarray(noise), cv, cy, ell
        self.Kinv = [np.linalg.inv(self.k(y, v[:, i], y, v[:, i]) + self.noise[i] ** 2 * np.eye(len(y))) for i in range(2)]
        alpha = np.stack([self.Kinv[i] @ d[:, i] for i in range(2)], -1)
        self.slope = np.array([cv**2 * v[:, i] @ alpha[:, i] for i in range(2)], dtype=np.float32)
        self.y0, self.dy = -4.0, 0.01                                          # the mean is tabulated in y for speed
        self.table = (self.ky(self.y0 + self.dy * np.arange(1001), y) @ alpha).astype(np.float32)
    def ky(self, a, b): return self.cy**2 * np.exp(-0.5 * ((a[:, None] - b[None]) / self.ell) ** 2)
    def k(self, a, va, b, vb): return self.cv**2 * va[:, None] * vb[None] + self.ky(a, b)
    def mean(self, y, v):
        i = np.clip(np.rint((y - self.y0) / self.dy), 0, 1000).astype(np.int32)
        return self.table[i] + self.slope * v
    def sd(self, y, v):
        out = []
        for i in range(2):
            k = self.k(y, v[:, i], self.y, self.v[:, i])
            out.append(self.cy**2 + self.cv**2 * v[:, i] ** 2 + self.noise[i] ** 2 - ((k @ self.Kinv[i]) * k).sum(1))
        return np.sqrt(np.stack(out, -1))

rng = np.random.default_rng(565)
train = fly(40, 5601, line=rng.uniform(0.9, 1.35, 40))
near = (train["h"] < 1.2) & (train["h"] > -0.2)
pick = rng.permutation(near.sum())[:300]
y_tr, v_tr, d_tr = train["p"][..., 1][near][pick], train["v"][near][pick], (train["a"] - train["u"])[near][pick]
noise = np.array([0.3, 0.3])
for _ in range(3):                                                             # noise level from the residuals, iterated
    gp = ResidualGP(y_tr, v_tr, d_tr, noise); noise = (d_tr - gp.mean(y_tr, v_tr)).std(0)
gp = ResidualGP(y_tr, v_tr, d_tr, noise)
grid = np.array([0.5, 1.0, 1.25, 1.5, 2.0, 3.0]); vv = np.tile([2.0, 0.0], (6, 1))
mu_g, sd_g = gp.mean(grid, vv)[:, 1], gp.sd(grid, vv)[:, 1]
wind_g = CD * (-2.0) * hedge(grid)
results["b3"] = dict(noise=noise, y_range=np.quantile(y_tr, [0.05, 0.95]), grid=grid, mean=mu_g, sd=sd_g, wind=wind_g)
print(f"noise level (x, y): {noise}; 90 % of the training steps at y between {results['b3']['y_range'][0]:.2f} and {results['b3']['y_range'][1]:.2f} m")
print(f"{'y':>5s} {'learned d_y':>12s} {'sd':>6s} {'mean wind force':>16s}")
for row in zip(grid, mu_g, sd_g, wind_g): print("{:5.2f} {:12.2f} {:6.2f} {:16.2f}".format(*row))

# %% [markdown]
# In the simulation the true drag is known, so the radial residual $\mathbf n^\top\mathbf d$ can be split into the wind and the rest (attitude lag: the acceleration commanded now arrives later). Define the **score** of a step as the shortfall in units of the predicted standard deviation,
#
# $$s = \frac{\mu - \mathbf n^\top\mathbf d}{s_\text{pred}},$$
#
# positive if the vehicle is pushed towards the mast more than predicted. Write `scores`: the score of every step, and a mask of the **near** steps ($h < 1.2$ m). The barrier condition with margin $\kappa$ is broken at a step exactly if $s > \kappa$ there, provided that the filter is at its bound and the command is not limited; we call $s > \kappa$ an **exceedance**.

# %%
def scores(o):
    """Score of each step, shape (n, steps), and the mask of near steps."""
    # >>> SOLUTION
    d_r = (o["nrm"] * (o["a"] - o["u"])).sum(-1)
    return (o["mu"] - d_r) / o["s"], o["h"] < 1.2
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def flight_max(o):
    """Largest score over the near steps of each flight."""
    # >>> SOLUTION
    s, near = scores(o)
    return np.where(near, s, -np.inf).max(1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def parts(o):
    """Wind and lag contributions to n.d over the near steps, the predicted mean, and the mean position."""
    near = o["h"] < 1.2
    wind_r = (o["nrm"] * o["drag"]).sum(-1)[near]; lag_r = (o["nrm"] * (o["a"] - o["u"] - o["drag"])).sum(-1)[near]
    return dict(wind_mean=float(wind_r.mean()), wind_sd=float(wind_r.std()), lag_mean=float(lag_r.mean()), lag_sd=float(lag_r.std()),
                d_mean=float((wind_r + lag_r).mean()), mu_mean=float(o["mu"][near].mean()), y_mean=float(o["p"][..., 1][near].mean()))

results["b3"]["parts_train"] = parts(train)
pt = results["b3"]["parts_train"]
print(f"training flights, n.d: wind {pt['wind_mean']:.2f} +- {pt['wind_sd']:.2f} m/s2, lag {pt['lag_mean']:.2f} +- {pt['lag_sd']:.2f} m/s2")
near = train["h"] < 1.2
y_flight = np.array([y[q].mean() for y, q in zip(train["p"][..., 1], near)])
results["b3"]["corr_wind_y"] = float(np.corrcoef(train["wind_y"], y_flight)[0, 1])
print(f"correlation over training flights between the flight's wind (y component) and its mean y: {results['b3']['corr_wind_y']:.2f}")

# %% [markdown]
# **Stop and explain.** The mean wind force grows with $y$ in magnitude (last column of the first table). The learned residual says the opposite between $y = 1.0$ and 1.5 m. What went wrong, and why does the predicted standard deviation give no warning at $y = 1.25$ m?

# %% [markdown] solution
# **Answer.** The position was not set by the experimenter; it was a result of the wind. Flights with little wind stay near the line, flights with much wind are pushed in, so a large $y$ in the data means a calm flight (the correlation above). The model learned "calm where $y$ is large", a correct prediction *for flights flown by that controller* and a wrong one for a controller that moves the vehicle outwards in strong wind. This is confounding, and the predictive standard deviation knows nothing of it: there are data near 1.25 m, so the variance is small. It also counts the steps of one flight as independent. Randomising the line, as the training flights did over 0.45 m, helps only if it dominates the wind's effect.

# %% [markdown]
# ## B4. Nominal against empirical
#
# Six controllers, 300 flights each, independent of each other. For each controller report
#
# 1. the share of near **steps** with an exceedance, with a 95 % interval from a bootstrap over flights;
# 2. the share of **flights** with at least one exceedance, with an exact binomial interval;
# 3. the share of flights that **enter the circle**, with an exact binomial interval.
#
# The step margins are nominal at $\delta = 0.05$ per step. The conformal margin is the quantile of `flight_max` over the 300 flights of the controller with the residual mean and $\kappa = 0$, at $\alpha = 0.10$ per flight.

# %%
N_FLY = 300

def bootstrap_steps(bad, near, rng, B=2000):
    """95 % interval of the step rate; flights are resampled, not steps."""
    # >>> SOLUTION
    i = rng.integers(0, len(bad), (B, len(bad)))
    b, m = (bad & near).sum(1), near.sum(1)
    return np.quantile(b[i].sum(1) / m[i].sum(1), [0.025, 0.975])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def report(o, kappa, nominal=""):
    s, near = scores(o); bad = s > kappa
    # >>> SOLUTION
    k_flight = int((bad & near).any(1).sum()); k_enter = int((o["h_min"] < 0).sum())
    # === STUB
    #| k_flight = ...   # TODO: flights with at least one exceedance among the near steps
    #| k_enter = ...    # TODO: flights that enter the circle
    # <<< END
    n = len(s); act = np.abs(o["u"] - o["u0"]).sum(-1) > 1e-9
    return dict(kappa=float(kappa), step=float(bad[near].mean()), step_ci=bootstrap_steps(bad, near, np.random.default_rng(1)),
                flight=k_flight / n, flight_ci=clopper_pearson(k_flight, n), enter=k_enter / n, enter_ci=clopper_pearson(k_enter, n),
                h_med=float(np.median(o["h_min"])), h_low=float(o["h_min"].min()), x_end=float(np.median(o["x_end"])),
                active=float(act[near].mean()), nominal=nominal, limited=float((np.linalg.norm(o["u"], axis=-1)[near] > A_MAX - 1e-6).mean()), **parts(o))

def show(name, r):
    ci = lambda q: f"[{q[0]:.3f}, {q[1]:.3f}]"
    print(f"{name:20s} {r['kappa']:5.2f} {r['nominal']:>13s} {r['step']:6.3f} {ci(r['step_ci'])} {r['flight']:6.3f} {ci(r['flight_ci'])} {r['enter']:6.3f} {ci(r['enter_ci'])} {r['h_med']:6.2f} {r['x_end']:6.1f}")

t0 = time.time()
base = fly(N_FLY, 5613, model=gp)
q1 = conformal_quantile(flight_max(base), 0.10)
runs = {"planner only": (fly(N_FLY, 5611, use_filter=False), 0.0, ""), "filter, no residual": (fly(N_FLY, 5612), 0.0, ""), "filter + mean": (base, 0.0, "")}
for name, kap, seed, nominal in (("+ Gaussian", kappa_gauss(0.05), 5614, "0.05/step"), ("+ Cantelli", kappa_cantelli(0.05), 5615, "0.05/step"), ("+ conformal", q1, 5616, "0.10/flight")):
    runs[name] = (fly(N_FLY, seed, model=gp, kappa=kap), kap, nominal)
results["b4"] = {name: report(*r) for name, r in runs.items()}
print(f"{'controller':20s} {'kappa':>5s} {'nominal':>13s} {'steps':>6s} {'95 %':16s} {'flight':>6s} {'95 %':14s} {'enter':>6s} {'95 %':16s} {'median h':>6s} {'x end':>6s}")
for name, r in results["b4"].items(): show(name, r)
print(f"share of near steps with a limited command: {max(r['limited'] for r in results['b4'].values()):.4f} at most;  ({time.time() - t0:.0f} s)")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
circle = np.linspace(0, 2 * np.pi, 200)
for j, name in enumerate(("planner only", "+ conformal")):
    o = runs[name][0]
    ax[j].plot(o["p"][:60, :, 0].T, o["p"][:60, :, 1].T, color="C0" if j else "C1", lw=0.6, alpha=0.6)
    ax[j].plot(np.cos(circle), np.sin(circle), "k"); ax[j].axhline(LINE, color="0.6", ls=":")
    ax[j].set(title=f"{name}: 60 of {N_FLY} flights", xlabel="x (m)", ylabel="y (m)", xlim=(-3, 3), ylim=(0, 2)); ax[j].set_aspect("equal")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (1) Compare each nominal rate with its interval. (2) With the learned mean, exceedances are frequent and entries rare. Why is that not a contradiction, and which of the three rates would you report to someone who asks about safety? (3) Why would a binomial interval on the steps be wrong?

# %% [markdown] solution
# **Answer.** (1) The Gaussian margin promises 5 % of steps and is exceeded several times as often; its interval is far from 0.05. Cantelli's margin meets its step rate with room to spare, and not because its theorem applies: the mean and variance are estimates from other flights. The conformal margin promises 10 % of flights and fails for several times as many (B5). (2) An exceedance is a breach of the *condition* at one step; the condition is a speed limit on $h$ with slack behind it. By the error bound of the notes a shortfall $\epsilon$ that persists costs at most $\epsilon/(k_1k_2)$ of clearance. Entering the circle is the event that matters, and it is the one to report, with its interval: no entry in 300 flights is compatible with a rate of up to 1.2 %. (3) Steps of one flight share the wind and follow each other; they are not independent trials. The flights are.

# %% [markdown]
# ## B5. Closing the loop
#
# The conformal margin was computed on flights with $\kappa = 0$ and then *used*, which changes the flights. Repeat: take the quantile of the flights just flown, install it, fly again. Two more rounds. Then **freeze** the last controller and fly 300 new flights that are not used for anything but the final statement.

# %%
t0 = time.time()
rounds = [dict(kappa=0.0, q_after=q1, **{k: results["b4"]["filter + mean"][k] for k in ("lag_mean", "lag_sd", "wind_mean", "wind_sd", "d_mean", "mu_mean", "y_mean", "h_med", "active", "flight")})]
last, kap = runs["+ conformal"][0], q1
for j in range(3):
    # >>> SOLUTION
    q_next = conformal_quantile(flight_max(last), 0.10)
    # === STUB
    #| q_next = ...   # TODO: conformal quantile of the flights just flown
    # <<< END
    rounds.append(dict(q_after=q_next, **report(last, kap)))
    if j < 2:
        kap = q_next; last = fly(N_FLY, 5620 + j, model=gp, kappa=kap)
final = fly(N_FLY, 5630, model=gp, kappa=kap)
results["b5"] = dict(rounds=rounds, final=report(final, kap), final_quantile=conformal_quantile(flight_max(final), 0.10),
                     clearance_bound=-conformal_quantile(-final["h_min"], 0.05))
print(f"{'margin flown':>12s} {'quantile found':>15s} {'flights beyond':>15s} {'mean y':>7s} {'mean n.d':>9s} {'predicted':>10s} {'bias':>6s} {'filter active':>14s}")
for r in rounds:
    print(f"{r['kappa']:12.2f} {r['q_after']:15.2f} {r['flight']:15.3f} {r['y_mean']:7.2f} {r['d_mean']:9.2f} {r['mu_mean']:10.2f} {r['mu_mean'] - r['d_mean']:6.2f} {r['active']:13.0%}")
f = results["b5"]["final"]
print(f"\nfrozen controller, kappa = {kap:.2f}, {N_FLY} new flights:")
print(f"  flights with an exceedance {f['flight']:.3f} [{f['flight_ci'][0]:.3f}, {f['flight_ci'][1]:.3f}]")
print(f"  flights entering the circle {f['enter']:.3f} [{f['enter_ci'][0]:.3f}, {f['enter_ci'][1]:.3f}]")
print(f"  conformal lower bound on the clearance of the next flight, 95 %: {results['b5']['clearance_bound']:.3f} m;  ({time.time() - t0:.0f} s)")

# %% [markdown]
# **Stop and explain.** (1) Why does the quantile move when the margin is installed, and why does nothing in the theory say in which direction? (2) The rounds approach a fixed point. What may be claimed for the margin of the last round before the final 300 flights, and what after them? (3) Name three reasons why even the final statement is not evidence that the controller is safe to fly.

# %% [markdown] solution
# **Answer.** (1) The score is a property of the closed loop. A margin moves the vehicle outwards. There the residual model predicts less wind than there is (the confounding of B3), so the bias in the table grows and with it the score. Another system can react the other way: in an earlier version of this lab, with a noisier planner and another wind profile, the filter smoothed the commands and exceedances fell below the nominal rate (a remark, not reproduced here). (2) Before: nothing with a guarantee, since each round was calibrated on the flights of another controller, and stopping when the numbers look right is a choice made on the data. After: the 300 flights and the next one are exchangeable, so the quantile of *their* scores, the binomial interval of entries and the lower bound on clearance hold for this frozen controller in this wind. (3) Same simulator for design and test, with perfect state and no faults; 300 flights resolve entry rates of a per cent or two, not those that airworthiness is about; the statement is an average over the simulated wind, and a windier day is another distribution.

# %% [markdown]
# ## For your notes on your own flights
#
# The README has no own-data line for this week. In three sentences each: what would be one exchangeable unit in your campaigns (a frame, a flight line, a flight, a day)? How many such units do you have? Which change to the flight plan would make the old ones useless for a margin?

# %% [markdown] solution
# **Pointers.** Frames of one flight share wind, sun angle and calibration, so the flight is the smallest defensible unit, and the day if the weather sets the error. A 90 % statement needs at least nine units and a 95 % statement nineteen (Week 2.11). A new speed, height, airframe, payload or controller gain changes the closed loop, and with it the distribution of tracking errors.

# %%
print(f"whole notebook: {time.time() - t_start:.0f} s")
save_results(results)
