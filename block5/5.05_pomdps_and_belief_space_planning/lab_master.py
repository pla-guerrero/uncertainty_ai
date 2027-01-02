# %% [markdown]
# # Lab 5.5 — Deciding what to look at before deciding what to do
#
# **Practice, 6 h.** Part A, from scratch: exact value iteration on a two-state problem with four actions; a UAV that may descend to sense better before it decides whether to treat a plot, with the exact optimum as a reference; online tree search on the same problem; a light–dark navigation problem; and what an error shared by all looks does to the plan. Part B, with a library: the linear programmes that prune alpha-vectors in any number of states.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=5.5` marks it.
#
# **Every problem here is a teaching model.** Costs, sensor accuracies and priors are invented, in arbitrary units. Values are *negative costs*: larger is better, and 0 is the best possible. Suggested time: A1–A2 1.5 h, A3 1 h, A4 1.5 h, A5 1 h, A6 and B 1 h. The minimum viable week stops after A2.

# %%
import math
import random
import time
from bisect import bisect_left

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.optimize import linprog

from uqcourse.evaluation import clopper_pearson
from uqcourse.labs import save_results

np.set_printoptions(precision=3, suppress=True)
results = {}

# %% [markdown]
# # Part A — from scratch
#
# ## A1. Belief update and alpha-vectors on a two-state problem
#
# A plot is stressed ($s = 1$) or healthy ($s = 0$); $b = P(s = 1)$. Four actions:
#
# | Action | Reward if stressed | Reward if healthy | Then |
# |---|---|---|---|
# | leave | $-30$ | 0 | end |
# | treat | 0 | $-10$ | end |
# | look | $-1$ | $-1$ | a reading, right with probability 0.8 |
# | hover | $-0.5$ | $-0.5$ | no reading |
#
# At most $n$ waiting actions (look or hover) are allowed before one must leave or treat. Represent $V_n(b) = \max_{\alpha \in \Gamma_n} \alpha \cdot (1 - b, b)$ by an array with one row $(\alpha(0), \alpha(1))$ per vector.
#
# Implement the belief update, the backup that builds $\Gamma_n$ from $\Gamma_{n-1}$ (notes, section 4), and the pruning for two states, where the surviving vectors are those on the upper envelope of a set of lines.

# %%
R_END = np.array([[0.0, -30.0], [-10.0, 0.0]])          # rows: leave, treat; columns: healthy, stressed
WAIT = {"look": (-1.0, np.array([[0.8, 0.2], [0.2, 0.8]])),       # price, O[s, o] = P(o | s)
        "hover": (-0.5, np.array([[1.0], [1.0]]))}                # one uninformative observation

def update(b, O, o):
    """Posterior P(s = 1) after observation o, and the probability of that observation. The state does not change."""
    # >>> SOLUTION
    joint1, joint0 = b * O[1, o], (1 - b) * O[0, o]
    return joint1 / (joint1 + joint0), joint1 + joint0
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def backup(Gamma):
    """All vectors of stage n, unpruned, from the (pruned) vectors of stage n - 1."""
    # >>> SOLUTION
    new = [R_END]
    for price, O in WAIT.values():
        cross = np.full((1, 2), price)
        for o in range(O.shape[1]):                     # choose a continuation vector separately for each observation
            g = Gamma * O[:, o]
            cross = (cross[:, None, :] + g[None, :, :]).reshape(-1, 2)
        new.append(cross)
    return np.vstack(new)
    # === STUB
    #| raise NotImplementedError("TODO: leave, treat, and for each waiting action the cross-sum over observations")
    # <<< END

def prune2(Gamma):
    """Vectors that are strictly best somewhere on 0 <= b <= 1 (two states only)."""
    # >>> SOLUTION
    keep, b = [], 0.0
    icpt, slope = Gamma[:, 0], Gamma[:, 1] - Gamma[:, 0]
    i = np.lexsort((-slope, -icpt))[0]                  # best at b = 0; ties go to the steepest
    while True:
        keep.append(i)
        steeper = slope > slope[i] + 1e-12
        if not steeper.any():
            break
        cross = np.full(len(Gamma), np.inf)
        cross[steeper] = (icpt[i] - icpt[steeper]) / (slope[steeper] - slope[i])
        b_next = cross.min()
        if b_next >= 1 - 1e-12:
            break
        ties = np.where(cross < b_next + 1e-12)[0]
        i, b = ties[np.argmax(slope[ties])], b_next
    return Gamma[keep]
    # === STUB
    #| raise NotImplementedError("TODO: walk along the upper envelope from b = 0 to b = 1")
    # <<< END

def value(Gamma, b):
    b = np.asarray(b, float)
    return (Gamma[:, 0, None] * (1 - b.ravel()) + Gamma[:, 1, None] * b.ravel()).max(0).reshape(b.shape)

results["a1"] = {}
b_s, p_s = update(0.25, WAIT["look"][1], 1)
b_h, p_h = update(0.25, WAIT["look"][1], 0)
results["a1"].update(b_s=b_s, p_s=p_s, b_h=b_h, p_h=p_h)
print(f"b = 0.25: reading 'stressed' with probability {p_s:.2f} -> b = {b_s:.3f}; 'healthy' {p_h:.2f} -> {b_h:.3f}")

N_MAX = 6
GAMMA, n_raw = [prune2(R_END)], [len(R_END)]
for n in range(1, N_MAX + 1):
    raw = backup(GAMMA[-1])
    n_raw.append(len(raw))
    GAMMA.append(prune2(raw))
n_kept = [len(g) for g in GAMMA]
v25 = [float(value(g, 0.25)) for g in GAMMA]
results["a1"].update(n_raw=n_raw, n_kept=n_kept, v25=v25, gamma1=GAMMA[1].tolist())
print(f"{'n':>2s} {'vectors built':>14s} {'kept':>5s} {'V_n(0.25)':>10s}")
for n in range(N_MAX + 1):
    print(f"{n:2d} {n_raw[n]:14d} {n_kept[n]:5d} {v25[n]:10.4f}")
print("stage 1, rows (healthy, stressed):\n", GAMMA[1])

# %% [markdown]
# **Check without alpha-vectors.** The same value follows from recursion over the tree of beliefs: at each belief take the best action, and for a look average over the two posteriors. Implement it and compare on a grid of beliefs. Then count: how many nodes does the recursion visit for $n = 6$, and how many vectors does the other method hold?

# %%
def tree_value(b, n):
    """Optimal value with n waiting actions left, by brute force over the belief tree."""
    # >>> SOLUTION
    best = max(-30.0 * b, -10.0 * (1 - b))
    if n > 0:
        for price, O in WAIT.values():
            total = price
            for o in range(O.shape[1]):
                b2, p = update(b, O, o)
                total += p * tree_value(b2, n - 1)
            best = max(best, total)
    return best
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

grid = np.linspace(0, 1, 21)
err = max(abs(tree_value(b, n) - float(value(GAMMA[n], b))) for b in grid for n in range(5))
results["a1"]["tree_err"] = float(err)
print(f"largest difference between belief tree and alpha-vectors, n <= 4: {err:.1e}")

# %% [markdown]
# **Stop and explain.** Each stage builds many vectors and keeps few. What does a vector that is kept stand for, in words? Why can a vector be dropped at stage $n$ without any risk for stage $n + 1$?

# %% [markdown] solution
# **Answer.** A vector is a complete conditional plan: a first action and, for every possible reading, a plan for the rest. Its two entries are the expected return of that plan if the plot is healthy and if it is stressed; the belief only weights them. $V_n$ is the best plan for each belief. A plan that is nowhere best at stage $n$ would enter stage $n + 1$ as the continuation after some reading, and at the belief that holds after that reading another plan is at least as good. Replacing it never lowers the value, so it can be dropped for good. Without pruning, the number of vectors roughly squares at each stage, because every reading can be followed by any plan.

# %% [markdown]
# ## A2. What a look is worth, and what QMDP thinks it is worth
#
# For stage 1 (one waiting action allowed):
#
# - the **gross value of a look** at $b$ is $\sum_o P(o \mid b)\,V_0(b_o) - V_0(b)$;
# - **QMDP** computes the optimal values of the *observed* problem, $Q_n^\text{MDP}(s, a)$, and acts on $\sum_s b(s)\,Q_n^\text{MDP}(s, a)$.
#
# Implement both. `qmdp_q(b, n)` returns the four QMDP values (leave, treat, look, hover). `qmdp_return(b, n)` is the *true* expected return of following QMDP, by recursion over the belief tree.

# %%
V0 = lambda b: max(-30.0 * b, -10.0 * (1 - b))

def gross_value_of_look(b):
    # >>> SOLUTION
    return sum(p * V0(b2) for b2, p in (update(b, WAIT["look"][1], o) for o in (0, 1))) - V0(b)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def qmdp_q(b, n):
    """QMDP values of leave, treat, look, hover. In the observed problem the right final action costs nothing."""
    # >>> SOLUTION
    q = [-30.0 * b, -10.0 * (1 - b)]
    return q + ([-1.0, -0.5] if n > 0 else [])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def qmdp_return(b, n):
    # >>> SOLUTION
    a = int(np.argmax(qmdp_q(b, n)))
    if a < 2:
        return qmdp_q(b, n)[a]
    price, O = WAIT["look" if a == 2 else "hover"]
    return price + sum(p * qmdp_return(b2, n - 1) for b2, p in (update(b, O, o) for o in range(O.shape[1])))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"] = dict(gross_025=gross_value_of_look(0.25), gross_005=gross_value_of_look(0.05),
                     bound=[max(qmdp_q(0.25, n)) for n in range(5)], ret=[qmdp_return(0.25, n) for n in range(5)])
print(f"gross value of a look: {results['a2']['gross_025']:.3f} at b = 0.25, {results['a2']['gross_005']:.3f} at b = 0.05")
print(f"{'n':>2s} {'optimal':>9s} {'QMDP believes':>14s} {'QMDP obtains':>13s}   (b = 0.25)")
for n in range(5):
    print(f"{n:2d} {v25[n]:9.3f} {results['a2']['bound'][n]:14.3f} {results['a2']['ret'][n]:13.3f}")

bb = np.linspace(0, 1, 401)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for n, c in zip((0, 1, 4), ("0.6", "tab:blue", "tab:green")):
    ax[0].plot(bb, value(GAMMA[n], bb), color=c, label=f"$V_{n}$")
ax[0].plot(bb, [max(qmdp_q(b, 1)) for b in bb], "r--", label="QMDP value, $n=1$")
ax[0].set(xlabel="belief $b$ that the plot is stressed", ylabel="value", title="Piecewise linear, convex"); ax[0].legend()
ax[1].plot(bb, [gross_value_of_look(b) for b in bb]); ax[1].axhline(1, color="0.5", ls=":")
ax[1].set(xlabel="belief $b$", ylabel="gross value of one look", title="Worth its price of 1 only in between")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** QMDP hovers, and the more waiting it is allowed, the worse it does. Trace the error to one sentence in its derivation. If hovering were removed from the action set, would QMDP look?

# %% [markdown] solution
# **Answer.** QMDP replaces the value of the next belief by the average of the values of the next *states*, which is the value if the state were revealed after one step whatever the action. So "look" and "hover" have the same future in its accounts, namely 0, and hover is 0.5 cheaper. It expects to be told the answer, is not, and expects it again at the next step. Without the hover action QMDP would look, and repeatedly: not because it values the reading but because a look is then the cheapest way to let a step pass. Looking and being paid for information are different things; the test is whether the choice reacts to the sensor's accuracy, and QMDP's values do not contain it.

# %% [markdown]
# ## A3. Descend to sense better: the exact reference
#
# A UAV is at 40 m above a plot with $P(\text{stressed}) = 0.3$ from an earlier map. Fluorescence is 1.5 in a healthy and 1.0 in a stressed plot (illustrative), and one look at height $h$ reads it with independent normal noise $\sigma = 1.0,\ 0.5,\ 0.25$ at 40, 20, 10 m: the number of pixels on the plot grows as $1/h^2$, so the noise of the mean falls as $h$ if pixel errors are independent. (A6 removes this assumption.)
#
# Actions: **leave** (costs 100 if stressed), **treat** (30 if healthy), **hold** (another look at this height, 1), **down** (go one level lower and look, 3). At most 12 looks.
#
# The log-odds $\ell = \ln\frac{b}{1 - b}$ make the update an addition: a look adds $\Lambda \sim \mathcal N(+D/2, D)$ if stressed, $\mathcal N(-D/2, D)$ if healthy, with $D = (0.5/\sigma)^2$. The state of the decision problem is (height, $\ell$, looks left), so dynamic programming on a grid of $\ell$ gives the optimum to numerical accuracy. Implement the expected value after a look, and the recursion.

# %%
MU, SIG = (1.5, 1.0), (1.0, 0.5, 0.25)
C_FN, C_FP, C_HOLD, C_DOWN, T_LOOK, B0 = 100.0, 30.0, 1.0, 3.0, 12, 0.3
L0 = math.log(B0 / (1 - B0))
I0 = 700                                                 # index of the starting belief
LGRID = L0 + 0.02 * np.arange(-I0, I0 + 1)               # log-odds, about -15 to 13
BGRID = 1 / (1 + np.exp(-LGRID))
DP2 = [((MU[0] - MU[1]) / s) ** 2 for s in SIG]
GX = np.linspace(-6, 6, 121)                             # nodes of a standard normal variable: many equal steps, because
GW = np.exp(-0.5 * GX**2); GW /= GW.sum()                # V has kinks, on which a Gauss rule of moderate order loses accuracy
END = np.stack([-C_FN * BGRID, -C_FP * (1 - BGRID)])
LEAVE, TREAT, HOLD, DOWN = range(4)

def expect_after_look(V, k):
    """E[V(next log-odds)] on LGRID, for a look at height level k. nodes GX of a standard normal variable, weights GW."""
    # >>> SOLUTION
    out = np.zeros_like(LGRID)
    for p, sign in ((BGRID, 1), (1 - BGRID, -1)):
        lam = sign * DP2[k] / 2 + math.sqrt(DP2[k]) * GX
        out += p * sum(w * np.interp(LGRID + x, LGRID, V) for w, x in zip(GW, lam))
    return out
    # === STUB
    #| raise NotImplementedError("TODO: average over both states, weighted with the belief")
    # <<< END

def solve(c_down=C_DOWN, c_hold=C_HOLD):
    """Lists V[n][k], Q[n][k] (4 x grid) with n looks left at height level k (0 = 40 m, 2 = 10 m)."""
    none = np.full(len(LGRID), -1e9)
    V, Q = [], []
    for n in range(T_LOOK + 1):
        # >>> SOLUTION
        q = [np.stack([END[0], END[1],
                       -c_hold + expect_after_look(V[-1][k], k) if n else none,
                       -c_down + expect_after_look(V[-1][k + 1], k + 1) if n and k < 2 else none]) for k in range(3)]
        # === STUB
        #| q = ...   # TODO: for k = 0, 1, 2 an array (4, grid): leave, treat, hold, down ('none' where not allowed)
        # <<< END
        Q.append(q)
        V.append([x.max(0) for x in q])
    return V, Q

V_OPT, Q_OPT = solve()
POL_OPT = [[x.argmax(0).tolist() for x in q] for q in Q_OPT]
q0 = Q_OPT[T_LOOK][0][:, I0]
results["a3"] = dict(v_opt=float(V_OPT[T_LOOK][0][I0]), q_hold=float(q0[HOLD]), q_down=float(q0[DOWN]), v_now=float(max(q0[:2])))
print(f"at 40 m, b = 0.3: decide now {max(q0[:2]):.2f}, hold then optimal {q0[HOLD]:.2f}, descend then optimal {q0[DOWN]:.2f}")
NAMES = ("leave", "treat", "hold", "down")
bounds = {}
for k, h in enumerate((40, 20, 10)):
    a = np.array(POL_OPT[T_LOOK][k])
    cut = [0] + (np.where(np.diff(a))[0] + 1).tolist()
    bounds[str(h)] = [[NAMES[a[i]], float(BGRID[i]) if i else 0.0] for i in cut]
    print(f"{h:3d} m:", ", ".join(f"{name} from b = {b:.3f}" for name, b in bounds[str(h)]))
results["a3"]["bounds"] = bounds

# %% [markdown]
# **QMDP on the same problem.** Write its policy (the observed problem is trivial: with the state known, the right final action costs 0), and evaluate it exactly with the same recursion. Then find the highest price of a descent for which descending is still optimal at $b = 0.3$ and 40 m, by bisection on `solve(c_down=...)`.

# %%
# >>> SOLUTION
def qmdp_policy(n, k):
    q = [END[0], END[1]]
    if n:
        q += [np.full(len(LGRID), -C_HOLD), np.full(len(LGRID), -C_DOWN if k < 2 else -1e9)]
    return np.argmax(q, 0)
# === STUB
#| def qmdp_policy(n, k):
#|     """Action index on LGRID with n looks left at height level k."""
#|     raise NotImplementedError("TODO")
# <<< END

def evaluate(policy):
    """Exact expected return of a policy(n, k) -> action index on LGRID."""
    V = None
    for n in range(T_LOOK + 1):
        new = []
        for k in range(3):
            q = [END[0], END[1]]
            if n:
                q += [-C_HOLD + expect_after_look(V[k], k), -C_DOWN + expect_after_look(V[k + 1], k + 1) if k < 2 else END[0]]
            new.append(np.choose(policy(n, k), q))
        V = new
    return V

v_qmdp = float(evaluate(qmdp_policy)[0][I0])
# >>> SOLUTION
lo, hi = 3.0, 30.0
while hi - lo > 0.05:
    mid = (lo + hi) / 2
    q = solve(c_down=mid)[1][T_LOOK][0][:, I0]
    lo, hi = (mid, hi) if q[DOWN] >= q[:3].max() else (lo, mid)
price_max = (lo + hi) / 2
# === STUB
#| price_max = ...   # TODO
# <<< END
# the same descent if only ONE look were allowed in total: the value of sample information of Weeks 1.12 and 4.14
one = Q_OPT[1][0][:, I0]
results["a3"].update(v_qmdp=v_qmdp, price_max=float(price_max), evsi_hold=float(one[HOLD] + C_HOLD - max(one[:2])), evsi_down=float(one[DOWN] + C_DOWN - max(one[:2])))
print(f"expected return at b = 0.3, 40 m: optimal {results['a3']['v_opt']:.2f}, decide now {results['a3']['v_now']:.2f}, QMDP {v_qmdp:.2f} (it believes {-C_HOLD:.0f})")
print(f"descending stays optimal up to a price of about {price_max:.1f} per level")
print(f"value of a single look before the decision: {results['a3']['evsi_hold']:.2f} at 40 m, {results['a3']['evsi_down']:.2f} at 20 m")

# %% [markdown]
# **Stop and explain.** QMDP takes up to twelve looks and returns slightly less than deciding on the spot. Where does the value of its looks go? Why does it never descend, at any belief and for any quality of the sensor at 10 m?

# %% [markdown] solution
# **Answer.** Its looks are at 40 m, where one reading moves the log-odds by 0.125 on average in the right direction, with a random part of standard deviation 0.5, and they cost 1 each. It collects information by accident and spends slightly more than the information saves. It never descends because "down" and "hold" have the same future in the observed problem (the state is known and the right action costs 0), and down costs 3 instead of 1. The noise levels appear nowhere in its values, so a perfect sensor at 10 m would change nothing. This is the precise form of "QMDP does not pay for information": of two actions that affect the state in the same way it takes the cheaper, however different their observations are. (Height is a known part of the state here; lower height is worth nothing to a planner that expects to be told the truth.)

# %% [markdown]
# ## A4. Online tree search
#
# For most problems the exact solution is out of reach, and the plan is computed only for the belief at hand, by simulation. Implement one simulation of **POMCPOW** (notes, section 7). A belief node `h` has, per action, a visit count, a value, and a list of observation children; every child holds the observation, a weighted list of states, and its own statistics.
#
# `simulate(model, node, s, left)`:
# 1. choose an untried action if there is one, else the action with the largest $Q(h,a) + c\sqrt{\ln(N(h) + 1)/N(h,a)}$;
# 2. draw $(s', o, r)$ from the model; if the action ends the episode, the total is $r$;
# 3. if the action node has at most $k_o N(h,a)^{\alpha_o}$ children, add a child for $o$, insert $s'$ with weight $p(o \mid s', a)$, and take as total $r$ plus a **leaf value**: the return of a simple policy run from there;
# 4. otherwise pick one of the existing children, insert $s'$ with weight $p(o_\text{child} \mid s', a)$, **draw a state from that child's weighted list**, and continue the simulation from it;
# 5. update counts and the running mean $Q(h,a)$.
#
# Two switches:
#
# - `weighted=False` skips the insertion in step 4: a child keeps the one state that created it. This is what happens when POMCP is given continuous observations, each of which occurs once.
# - `backup="mean"` passes up the sampled total, as POMCP and POMCPOW do. `backup="max"` passes up $r + \max_a Q(h', a)$ of the child instead. The second is a modification for this lab, not part of the published algorithms; it forgets the cost of exploration faster.
#
# The leaf value must itself be obtained by a policy that only uses what a flyer would know. Here: decide on the last reading alone, starting from the belief at the root.

# %%
class Node:
    __slots__ = ("n", "na", "q", "kids", "states", "cumw", "obs")
    def __init__(self, n_actions, obs=None):
        self.n, self.na, self.q = 0, [0] * n_actions, [0.0] * n_actions
        self.kids = [[] for _ in range(n_actions)]
        self.states, self.cumw, self.obs = [], [], obs

class TreeSearch:
    def __init__(self, model, c, k_o=3.0, alpha_o=0.1, weighted=True, backup="max"):
        self.m, self.c, self.k_o, self.alpha_o, self.weighted, self.backup = model, c, k_o, alpha_o, weighted, backup
        self.calls = 0                                   # calls of the generative model: the unit of computation

    def simulate(self, node, s, left, rnd):
        m = self.m
        # >>> SOLUTION
        acts, log_n = m.actions(s, left), math.log(node.n + 1)
        best, a = -math.inf, acts[0]
        for i in acts:
            if node.na[i] == 0:
                a = i
                break
            ucb = node.q[i] + self.c * math.sqrt(log_n / node.na[i])
            if ucb > best:
                best, a = ucb, i
        s2, o, r, done = m.step(s, a, rnd)
        self.calls += 1
        if done:
            total = r
        else:
            kids = node.kids[a]
            if len(kids) <= self.k_o * node.na[a] ** self.alpha_o:
                kid = Node(m.n_actions, o)
                kid.states.append(s2)
                kid.cumw.append(m.likelihood(o, s2) if self.weighted else 1.0)
                kids.append(kid)
                total = r + m.leaf(s2, o, left - 1)
            else:
                kid = kids[int(rnd.random() * len(kids))]
                if self.weighted:
                    kid.states.append(s2)
                    kid.cumw.append(kid.cumw[-1] + m.likelihood(kid.obs, s2))
                s2 = kid.states[min(bisect_left(kid.cumw, rnd.random() * kid.cumw[-1]), len(kid.states) - 1)]
                sampled = self.simulate(kid, s2, left - 1, rnd)
                total = r + (sampled if self.backup == "mean" else max(q for q, n in zip(kid.q, kid.na) if n))
        node.n += 1
        node.na[a] += 1
        node.q[a] += (total - node.q[a]) / node.na[a]
        return total
        # === STUB
        #| raise NotImplementedError("TODO: steps 1 to 5; count every call of m.step in self.calls")
        # <<< END

    def plan(self, draw_state, left, n_sim, rnd):
        """Root node after n_sim simulations from states drawn from the current belief."""
        root = Node(self.m.n_actions)
        for _ in range(n_sim):
            self.simulate(root, draw_state(rnd), left, rnd)
        return root

def best_action(root):
    return max((i for i, n in enumerate(root.na) if n), key=lambda i: root.q[i])

class Descend:
    """Generative model of A3. State: (stressed, height level). l0 is the log-odds at the root."""
    n_actions = 4
    L_TIE = math.log(C_FP / C_FN)
    def __init__(self, l0=math.log(B0 / (1 - B0))):
        self.l0 = l0
    def actions(self, s, left):
        return (LEAVE, TREAT) if left == 0 else (LEAVE, TREAT, HOLD, DOWN) if s[1] < 2 else (LEAVE, TREAT, HOLD)
    def step(self, s, a, rnd):
        S, k = s
        if a == LEAVE: return s, None, -C_FN * S, True
        if a == TREAT: return s, None, -C_FP * (1 - S), True
        k += a == DOWN
        return (S, k), MU[S] + SIG[k] * rnd.gauss(0, 1), -(C_HOLD if a == HOLD else C_DOWN), False
    def likelihood(self, o, s):
        z = (o - MU[s[0]]) / SIG[s[1]]
        return math.exp(-0.5 * z * z) + 1e-300
    def leaf(self, s, o, left):
        """Return of 'decide on this reading alone'."""
        l = self.l0 + (MU[0] - MU[1]) * ((MU[0] + MU[1]) / 2 - o) / SIG[s[1]] ** 2
        return -C_FN * s[0] if l < self.L_TIE else -C_FP * (1 - s[0])

# %% [markdown]
# **What the tree believes at the root.** For $b = 0.3$ at 40 m the exact values of holding and descending are known from A3. Compare the search's values as the number of simulations grows, for the variants below (five random seeds each). The exploration constant is 100, the largest cost.

# %%
VARIANTS = {"weighted, max": (True, "max"), "weighted, mean": (True, "mean"), "one state per node, max": (False, "max"), "one state per node, mean": (False, "mean")}
results["a4"] = dict(root={})
print(f"exact: hold {q0[HOLD]:.2f}, down {q0[DOWN]:.2f};   QMDP: hold {-C_HOLD:.0f}, down {-C_DOWN:.0f}")
for name, (w, bk) in VARIANTS.items():
    results["a4"]["root"][name] = {}
    for n_sim in (300, 3000, 20000):
        qs = []
        for seed in range(5):
            rnd = random.Random(seed)
            root = TreeSearch(Descend(), 100.0, weighted=w, backup=bk).plan(lambda r: (int(r.random() < B0), 0), T_LOOK, n_sim, rnd)
            qs.append(root.q)
        qm, qsd = np.mean(qs, 0), np.std(qs, 0, ddof=1)
        results["a4"]["root"][name][str(n_sim)] = dict(hold=float(qm[HOLD]), down=float(qm[DOWN]), sd_hold=float(qsd[HOLD]), sd_down=float(qsd[DOWN]))
        print(f"{name:26s} {n_sim:6d} simulations: hold {qm[HOLD]:7.2f} (sd {qsd[HOLD]:4.2f}), down {qm[DOWN]:7.2f} (sd {qsd[DOWN]:4.2f})")

# %% [markdown]
# **Stop and explain.** With one state per observation node the value of holding approaches a familiar number as the computation grows. Which, and why? What does this say about the remedy "give the planner more time"?

# %% [markdown] solution
# **Answer.** It approaches $-1$, the QMDP value of holding (and descending approaches $-3$). A node that holds a single state is a belief in which the truth is known: below it the search finds the action that is right for that state and a cost of 0. Every observation node is such a node, so the tree plans as if the first reading revealed the plot. More simulations make this estimate more precise, and worse as a plan: at 300 simulations the noise and the leaf values still hide the error. Sunberg and Kochenderfer make this point for POMCP with progressive widening and introduce the weights to cure it. With weights, each child holds a belief, and its value includes the risk of being wrong. With the max backup the values come to within about 1 of the exact ones, in the right order, but not exactly: a handful of readings per action stands for a continuum. The plain mean backup is pessimistic for a different reason: it averages in the costly actions tried during exploration, and with these costs 20 000 simulations do not wash them out.

# %% [markdown]
# **Fly it.** Run complete episodes: draw the plot's state, plan, act, read, update the log-odds exactly, plan again. All policies face the *same* plots and the same noise stream. Report the mean return, the mean difference from the optimal policy with a 95 % interval, and the computation per decision.
#
# The unit for the interval is the **episode**. Implement the paired interval.

# %%
def paired_interval(r, r_ref):
    """Mean difference r - r_ref and its 95 % Student-t half-width, one value per independent unit."""
    # >>> SOLUTION
    d = np.asarray(r, float) - np.asarray(r_ref, float)
    return float(d.mean()), float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def from_table(policy):
    return lambda n, k, l, rnd: policy[n][k][min(max(round((l - L0) / 0.02) + I0, 0), 2 * I0)]

def search_policy(n_sim, counter, **kw):
    def act(n, k, l, rnd):
        b = 1 / (1 + math.exp(-l))
        if n == 0:
            return LEAVE if l < Descend.L_TIE else TREAT
        ts, t0 = TreeSearch(Descend(l), 100.0, **kw), time.perf_counter()
        root = ts.plan(lambda r: (int(r.random() < b), k), n, n_sim, rnd)
        counter.append((ts.calls, time.perf_counter() - t0))
        return best_action(root)
    return act

def fly(act, seed, bias=0.0, b0=B0):
    """One plot. Returns total return, looks taken, lowest level reached."""
    rng, rnd = np.random.default_rng([55, seed]), random.Random(seed)
    S, z = int(rng.random() < b0), rng.standard_normal(T_LOOK)
    l, k, total = math.log(b0 / (1 - b0)), 0, 0.0
    for t in range(T_LOOK + 1):
        a = act(T_LOOK - t, k, l, rnd)
        if a == LEAVE: return total - C_FN * S, t, k
        if a == TREAT: return total - C_FP * (1 - S), t, k
        total -= C_HOLD if a == HOLD else C_DOWN
        k += a == DOWN
        y = MU[S] + bias + SIG[k] * z[t]
        l += (MU[0] - MU[1]) * ((MU[0] + MU[1]) / 2 - y) / SIG[k] ** 2

N_EP = 150
POL_QMDP = [[qmdp_policy(n, k).tolist() for k in range(3)] for n in range(T_LOOK + 1)]
runs, cost = {}, {}
plan_list = [("optimal", from_table(POL_OPT), None), ("QMDP", from_table(POL_QMDP), None)]
for label, n_sim, kw in (("search 100", 100, {}), ("search 1000", 1000, {}), ("one state per node 1000", 1000, dict(weighted=False))):
    cnt = []
    plan_list.append((label, search_policy(n_sim, cnt, **kw), cnt))
for label, act, cnt in plan_list:
    runs[label] = np.array([fly(act, e) for e in range(N_EP)], float)
    cost[label] = np.mean(cnt, 0) if cnt else (0, 0)
results["a4"]["fly"] = {}
print(f"{'policy':26s} {'return':>8s} {'difference from optimal':>25s} {'looks':>6s} {'model calls':>12s} {'ms/decision':>12s}")
for label, R in runs.items():
    d, hw = paired_interval(R[:, 0], runs["optimal"][:, 0])
    results["a4"]["fly"][label] = dict(mean=float(R[:, 0].mean()), diff=d, hw=hw, looks=float(R[:, 1].mean()), level=float(R[:, 2].mean()),
                                       calls=float(cost[label][0]), ms=float(1e3 * cost[label][1]))
    print(f"{label:26s} {R[:, 0].mean():8.2f} {d:14.2f} +- {hw:5.2f} {R[:, 1].mean():11.1f} {cost[label][0]:12.0f} {1e3 * cost[label][1]:12.1f}")
un = math.sqrt(runs["QMDP"][:, 0].var(ddof=1) / N_EP + runs["optimal"][:, 0].var(ddof=1) / N_EP) * 1.976
results["a4"]["hw_unpaired_qmdp"] = float(un)
d, hw = paired_interval(runs["search 1000"][:, 0], runs["search 100"][:, 0])
results["a4"]["d_1000_100"], results["a4"]["hw_1000_100"] = d, hw
print(f"1000 against 100 simulations: {d:.2f} +- {hw:.2f};  QMDP against optimal without pairing: half-width {un:.2f}")

# %% [markdown]
# **Stop and explain.** Which of the differences in the table are established by these episodes, and which are not? The returns are strongly skewed (most episodes cost a few units, a few cost 30 or 100): what does that do to a Student-$t$ interval?

# %% [markdown] solution
# **Answer.** QMDP and the search with one state per node are worse than the optimum by about 15, more than four times the half-width. The weighted search with 1000 simulations is also worse than the optimum, by about 3 with a half-width of 1. The gain from ten times more simulations has to be read from its own paired interval, which here only just excludes zero. Pairing QMDP with the optimum narrows the interval very little (3.4 to 3.3), because the two policies make their rare, expensive errors on different plots. With skewed returns the interval leans on a handful of bad episodes: if none happened in the sample, the interval is too narrow and centred too high. The exact policy evaluation of A3 is free of this, which is the reason for having a small problem with a known answer.

# %% [markdown]
# ## A5. Light–dark navigation
#
# A UAV without satellite positioning must land within 1 m of a pad at $x = 0$ on a line. It starts at about $x = 2$, with a position belief of standard deviation 3. Every step gives a position reading whose noise is small only near a landmark at $x = 10$: $\sigma(x) = 0.5 + 0.7\,\lvert x - 10\rvert$. Moves of $\pm1$ and $\pm5$ cost 1; landing off the pad costs 100. At most 15 actions, the last of which must be a landing.
#
# The belief is a histogram over integer positions, so the filter is exact. Implement one filter step and the QMDP action. The optimum is not known here; the reference is a **script** written by somebody who knows the answer: fly towards the landmark until some 3 m window holds 95 % of the belief, then fly home, and land when the pad window holds 95 %.

# %%
XS = np.arange(-40, 41)
MOVES = (-5, -1, 1, 5)
LAND, T_LD, C_MISS, X_LIGHT = 4, 15, 100.0, 10

def sigma_x(x):
    return 0.5 + 0.7 * np.abs(x - X_LIGHT)

class LightDark:
    """State: integer position. Also holds the optimal values V[n] of the observed problem with n actions left."""
    n_actions = 5
    def __init__(self):
        miss = -C_MISS * (np.abs(XS) > 1)
        self.V = [None, miss]
        for n in range(2, T_LD + 1):
            self.V.append(np.max([-1 + self.shifted(self.V[-1], mv) for mv in MOVES] + [miss], 0))
        self.sig = {x: float(sigma_x(x)) for x in range(-120, 121)}
        self.home = {}                                   # from a position fix g: number of moves to the pad window, and displacement
        for g in range(-40, 41):
            x, k = g, 0
            while abs(x) > 1:
                x, k = min((x + mv for mv in MOVES), key=lambda u: (-self.V[T_LD][min(max(u, -40), 40) + 40], abs(u))), k + 1
            self.home[g] = (k, x - g)
    @staticmethod
    def shifted(v, mv):
        return v[np.clip(XS + mv, -40, 40) + 40]
    def actions(self, s, left):
        return (LAND,) if left == 1 else (0, 1, 2, 3, LAND)
    def step(self, x, a, rnd):
        if a == LAND:
            return x, None, 0.0 if abs(x) <= 1 else -C_MISS, True
        x += MOVES[a]
        return x, x + self.sig[x] * rnd.gauss(0, 1), -1.0, False
    def likelihood(self, o, x):
        z = (o - x) / self.sig[x]
        return math.exp(-0.5 * z * z) / self.sig[x] + 1e-300
    def leaf(self, x, o, left):
        """Return of 'take this reading at face value, fly to the pad, land'."""
        k, disp = self.home[min(max(round(o), -40), 40)]
        if k > left - 1:
            return -C_MISS
        return -k - (0.0 if abs(x + disp) <= 1 else C_MISS)

LD = LightDark()

def filter_step(b, a, y):
    """Belief over XS after move a and reading y."""
    # >>> SOLUTION
    mv, pred = MOVES[a], np.zeros_like(b)
    if mv > 0:
        pred[mv:] = b[:-mv]
    else:
        pred[:mv] = b[-mv:]
    post = pred * np.exp(-0.5 * ((y - XS) / sigma_x(XS)) ** 2) / sigma_x(XS)
    return post / post.sum()
    # === STUB
    #| raise NotImplementedError("TODO: shift the histogram by the move, multiply by the likelihood, normalise")
    # <<< END

def pad(b):
    return b[39:42].sum()

def act_qmdp(b, left, rnd):
    # >>> SOLUTION
    if left == 1:
        return LAND
    return int(np.argmax([-1 + b @ LD.shifted(LD.V[left - 1], mv) for mv in MOVES] + [-C_MISS * (1 - pad(b))]))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def act_script(b, left, rnd):
    if left == 1 or pad(b) > 0.95:
        return LAND
    sure = np.convolve(b, np.ones(3), "valid").max() > 0.95
    d = (0 if sure else X_LIGHT) - round(float(b @ XS))
    return (3 if d > 0 else 0) if abs(d) >= 3 else (2 if d > 0 else 1)

def act_search(n_sim, counter, **kw):
    def act(b, left, rnd):
        if left == 1:
            return LAND
        cum, xs = np.cumsum(b).tolist(), XS.tolist()
        ts, t0 = TreeSearch(LD, C_MISS, **kw), time.perf_counter()
        root = ts.plan(lambda r: xs[min(bisect_left(cum, r.random() * cum[-1]), 80)], left, n_sim, rnd)
        counter.append((ts.calls, time.perf_counter() - t0))
        return best_action(root)
    return act

def navigate(act, seed):
    """One landing. Returns (return, missed, moves, furthest position) and the track."""
    rng, rnd = np.random.default_rng([505, seed]), random.Random(seed)
    b = stats.norm.pdf(XS, 2, 3); b /= b.sum()
    x, z, track = int(rng.choice(XS, p=b)), rng.standard_normal(T_LD), []
    track.append(x)
    for t in range(T_LD):
        a = act(b, T_LD - t, rnd)
        if a == LAND:
            miss = abs(x) > 1
            return (-t - C_MISS * miss, miss, t, max(track)), track
        x += MOVES[a]
        track.append(x)
        b = filter_step(b, a, x + sigma_x(x) * z[t])

N_LD = 100
LDRUNS, tracks, LDCOST = {}, {}, {}
plan_list = [("QMDP", act_qmdp, None), ("script", act_script, None)]
for label, n_sim, kw in (("search 30", 30, {}), ("search 100", 100, {}), ("search 400", 400, {}), ("one state per node 400", 400, dict(weighted=False))):
    cnt = []
    plan_list.append((label, act_search(n_sim, cnt, **kw), cnt))
for label, act, cnt in plan_list:
    out = [navigate(act, e) for e in range(N_LD)]
    LDRUNS[label] = np.array([o[0] for o in out], float)
    tracks[label] = [o[1] for o in out]
    LDCOST[label] = np.mean(cnt, 0) if cnt else (0, 0)
results["a5"] = {}
print(f"{'policy':24s} {'return':>8s} {'against QMDP':>18s} {'missed (95 % interval)':>26s} {'moves':>6s} {'reaches':>8s} {'calls':>7s} {'ms':>6s}")
for label, R in LDRUNS.items():
    d, hw = paired_interval(R[:, 0], LDRUNS["QMDP"][:, 0])
    k = int(R[:, 1].sum()); lo_, hi_ = clopper_pearson(k, N_LD)
    results["a5"][label] = dict(mean=float(R[:, 0].mean()), diff=d, hw=hw, missed=k, miss_lo=lo_, miss_hi=hi_, moves=float(R[:, 2].mean()),
                                reach=float(np.median(R[:, 3])), calls=float(LDCOST[label][0]), ms=float(1e3 * LDCOST[label][1]))
    print(f"{label:24s} {R[:, 0].mean():8.1f} {d:9.1f} +- {hw:4.1f} {k:8d} ({lo_:.3f} to {hi_:.3f}) {R[:, 2].mean():9.1f} {np.median(R[:, 3]):8.0f} {LDCOST[label][0]:7.0f} {1e3 * LDCOST[label][1]:6.1f}")
for a_, b_ in (("search 400", "script"), ("search 400", "one state per node 400"), ("search 400", "search 100")):
    d, hw = paired_interval(LDRUNS[a_][:, 0], LDRUNS[b_][:, 0])
    results["a5"][f"{a_} - {b_}"] = dict(diff=d, hw=hw)
    print(f"{a_} minus {b_}: {d:.1f} +- {hw:.1f}")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for a_, label in zip(ax, ("QMDP", "script", "search 400")):
    for tr in tracks[label][:12]:
        a_.plot(tr, lw=1, alpha=0.7)
    a_.axhspan(-1, 1, color="0.85"); a_.axhline(X_LIGHT, color="goldenrod", ls="--")
    a_.set(title=label, xlabel="step")
ax[0].set_ylabel("true position / m"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** The pad is at 0 and the search flies the other way first. Nothing in the reward mentions the landmark. Where does the incentive come from? Look at the number of moves as well as the misses: what does the search do differently from the script, and what would you check before calling it better?

# %% [markdown] solution
# **Answer.** From the leaf values and the nodes below: after a move towards the landmark the readings are sharp, the children of that action hold narrow beliefs, and in them landing costs little; after a move in the dark the children hold wide beliefs, in which landing costs most of 100. The belief update turned a statement about sensors into a difference in value. The search makes few misses but uses nearly all its moves, 13 against 7 for the script: the gain from landing one step earlier is 1, far below the noise of values that are averages over costs of 0 and 100 with an exploration constant of 100. The script lands earlier, and its return is better by about 5 with a half-width of 3; the numbers of misses, 1 and 2 in 100, cannot be told apart. The search beats QMDP clearly and does not beat a person who knows the answer; its merit is that nobody had to. With 30 simulations it is worse than QMDP: search is not automatically an improvement.
#
# One state per node does no visible harm here, unlike in A4 (the paired interval contains zero). The defect of its values is the same, but a return is only affected if the defect changes the chosen action, and here the leaf policy, which trusts a single reading, already favours the landmark. That is a plausible reason, not one tested here; whether the defect would hurt with far more simulations is not shown either.

# %% [markdown]
# ## A6. When the looks share an error
#
# A3 to A5 assumed that every reading has independent noise. Week 4.14 split the error of $F$ into a part that a repeat redraws and a part that it does not. Let all looks of one **flight** share a calibration error $C \sim \mathcal N(0, 0.2^2)$ in the units of $F$ (assumed), whatever the height, and let a flight visit 25 plots. The planner does not know: it uses the optimal policy of A3.
#
# Compare the return the planner states with the return it gets over 80 flights, and compute the interval for the mean twice: with the plot as the unit, and with the flight as the unit.

# %%
SHARED, N_FLIGHTS, N_PLOTS = 0.2, 80, 25
rng = np.random.default_rng(556)
bias = SHARED * rng.standard_normal(N_FLIGHTS)
act = from_table(POL_OPT)
R6 = np.array([[fly(act, 100_000 + 1000 * f + p, bias=bias[f])[0] for p in range(N_PLOTS)] for f in range(N_FLIGHTS)])
R6_0 = np.array([[fly(act, 100_000 + 1000 * f + p)[0] for p in range(N_PLOTS)] for f in range(N_FLIGHTS)])
# >>> SOLUTION
hw_plot = stats.t.ppf(0.975, R6.size - 1) * R6.std(ddof=1) / math.sqrt(R6.size)
hw_flight = stats.t.ppf(0.975, N_FLIGHTS - 1) * R6.mean(1).std(ddof=1) / math.sqrt(N_FLIGHTS)
# === STUB
#| hw_plot = ...     # TODO: 95 % half-width, plots as independent units
#| hw_flight = ...   # TODO: 95 % half-width, flights as independent units
# <<< END
results["a6"] = dict(stated=results["a3"]["v_opt"], no_shared=float(R6_0.mean()), got=float(R6.mean()), hw_plot=float(hw_plot), hw_flight=float(hw_flight),
                     worst_flight=float(R6.mean(1).min()))
print(f"stated {results['a3']['v_opt']:.2f}; simulated without shared error {R6_0.mean():.2f}; with shared error {R6.mean():.2f}")
print(f"95 % half-width with plots as units {hw_plot:.2f}, with flights as units {hw_flight:.2f}; worst flight mean {R6.mean(1).min():.1f}")

# %% [markdown]
# **Stop and explain.** Would a larger price of a wrong decision make this planner safer? How would you change the state of the decision problem so that it knows about the shared error, and which new action would then acquire a value?

# %% [markdown] solution
# **Answer.** It does not address the cause: the planner would take more looks, and looks that share the error add confidence without adding the missing information. The repair is in the model: make $C$ part of the hidden state. The belief is then joint over the plot and $C$; repeated looks stop narrowing at the level set by $C$; and a visit to a reference panel, which says nothing about any plot, acquires a value, because it narrows the belief about $C$. One panel visit serves all plots of the flight, so its value adds over plots (Week 4.14). The flight is the independent unit for the same reason: its plots share one draw of $C$.

# %% [markdown]
# # Part B — with a library
#
# ## B1. Pruning by linear programming
#
# For more than two states there is no walk along an envelope. A vector $\alpha$ is kept if some belief $b$ gives it a margin $\delta > 0$ over all others:
#
# $$\max_{b, \delta}\ \delta \quad \text{s.t.} \quad (\alpha - \alpha') \cdot b \ge \delta\ \ \forall \alpha' \ne \alpha, \qquad b \ge 0,\ \ \textstyle\sum_s b(s) = 1 .$$
#
# Implement the test with `scipy.optimize.linprog`. Check it against `prune2`, then use it on a problem with three states.

# %%
def prune_lp(Gamma, tol=1e-9):
    """Keep the vectors with a positive margin somewhere on the simplex (any number of states)."""
    Gamma = np.unique(np.round(Gamma, 10), axis=0)
    keep = list(range(len(Gamma)))
    for i in range(len(Gamma)):
        others = [j for j in keep if j != i]
        if not others:
            break
        # >>> SOLUTION
        S = Gamma.shape[1]
        A = np.column_stack([Gamma[others] - Gamma[i], np.ones(len(others))])      # (a' - a) b + delta <= 0
        sol = linprog(np.r_[np.zeros(S), -1.0], A_ub=A, b_ub=np.zeros(len(others)),
                      A_eq=np.r_[np.ones(S), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * S + [(None, None)])
        margin = -sol.fun
        # === STUB
        #| margin = ...   # TODO: the largest delta
        # <<< END
        if margin <= tol:
            keep.remove(i)
    return Gamma[keep]

same = []
for n in range(1, 4):
    lp = prune_lp(backup(GAMMA[n - 1]))
    same.append(len(lp) == n_kept[n] and float(np.abs(value(lp, bb) - value(GAMMA[n], bb)).max()) < 1e-9)
print("LP pruning agrees with the envelope for n = 1, 2, 3:", same)

# three states: healthy, dry, diseased; actions: leave, irrigate, spray, look (reading right with probability 0.7, else one of the two others)
R3 = np.array([[0.0, -30.0, -30.0], [-10.0, 0.0, -30.0], [-10.0, -30.0, 0.0]])
O3 = np.full((3, 3), 0.15) + 0.55 * np.eye(3)
G3, raw3, kept3 = prune_lp(R3), [3], [3]
for n in (1, 2):
    cross = np.full((1, 3), -1.0)
    for o in range(3):
        cross = (cross[:, None, :] + (G3 * O3[:, o])[None]).reshape(-1, 3)
    raw = np.vstack([R3, cross])
    G3 = prune_lp(raw)
    raw3.append(len(raw)); kept3.append(len(G3))
    if kept3[-1] > 12: break
b3 = np.array([0.6, 0.2, 0.2])
results["b1"] = dict(same=all(same), raw3=raw3, kept3=kept3, v3_0=float((R3 @ b3).max()), v3_n=float((G3 @ b3).max()))
print(f"three states: built {raw3}, kept {kept3}; value at b = (0.6, 0.2, 0.2): {results['b1']['v3_0']:.2f} -> {results['b1']['v3_n']:.2f}")

# %% [markdown]
# **Libraries to know.** `POMDPs.jl` (Julia) has solvers for discrete problems (SARSOP, QMDP, incremental pruning) and online ones (`BasicPOMCP`, `POMCPOW`); `pomdp_py` is a Python package with POMCP. Neither is installed here and no call to them has been tested for this lab. To repeat A5 with one of them you supply what the class `LightDark` has: actions, a generative step, an observation density, and a leaf estimate.
#
# **Stop and explain.** The three-state problem builds far more vectors than the two-state one. Write the number of vectors built at stage $n$ in terms of the number kept at stage $n - 1$ and the number of observations. What does this imply for a map with 100 plots?

# %% [markdown] solution
# **Answer.** One vector per terminal action plus, for each sensing action, one for every assignment of a kept vector to an observation: $\lvert\Gamma_{n-1}\rvert^{\lvert O\rvert}$. The belief itself is the harder limit: 100 plots with two states each have $2^{100}$ joint states. Exact solutions then need structure (independent plots, a Gaussian belief), and online search needs only samples and a leaf estimate, which is why it is used. Its answer comes without a bound on the error.

# %%
save_results(results)
