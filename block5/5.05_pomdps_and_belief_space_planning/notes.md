# Week 5.5 — POMDPs and belief-space planning

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $s \in \mathcal S$ a hidden state, $a \in \mathcal A$ an action, $o \in \mathcal O$ an observation; $T(s' \mid s, a)$ the transition probability; $O(o \mid s', a)$ the probability of reading $o$ after action $a$ led to $s'$; $r(s, a)$ the reward; $\gamma \in [0, 1]$ the discount factor; $b$ a belief, a vector of probabilities over $\mathcal S$; $\alpha \cdot b = \sum_s \alpha(s)b(s)$; $V_n(b)$ the optimal value with $n$ steps to go; $V^\text{MDP}_n(s)$, $Q^\text{MDP}_n(s, a)$ the optimal values if the state were observed. Rewards are maximised, as in Week 1.12, section 8; here they are negative costs.

**All costs, accuracies and priors in this week are invented teaching values.**

## 1. The problem

Week 1.12 solved two problems separately: whether one more observation is worth its price, and how to act over time when the state is known. Week 4.14 put numbers on a further measurement of a plot. A UAV has both problems at once. It does not see the state it cares about (the condition of a plot, its own position), its actions change what it will see, and looking costs time that could be spent otherwise. The model is a **partially observable Markov decision process** (POMDP). This week shows that it can be solved as an ordinary decision process whose state is the belief, that the value function over beliefs is convex, that this convexity *is* the value of information, and that a popular approximation is blind to it.

## 2. Result 1: the belief update

**Assumptions.** **M1** $\mathcal S$, $\mathcal A$, $\mathcal O$ finite. **M2** Given $s_t$ and $a_t$, the next state has probabilities $T(\cdot \mid s_t, a_t)$ and is independent of everything earlier; given $s_{t+1}$ and $a_t$, the observation has probabilities $O(\cdot \mid s_{t+1}, a_t)$ and is independent of everything else. **M3** Actions are chosen from the history $h_t = (b_0, a_0, o_1, \dots, a_{t-1}, o_t)$, possibly with independent randomisation.

**Claim.** Let $b_t(s) = P(s_t = s \mid h_t)$. Then, with $a = a_t$ and $o = o_{t+1}$,

$$b_{t+1}(s') = \frac{O(o \mid s', a)\sum_s T(s' \mid s, a)\,b_t(s)}{P(o \mid b_t, a)}, \qquad P(o \mid b, a) = \sum_{s'} O(o \mid s', a)\sum_s T(s' \mid s, a)\,b(s),$$

for every $o$ with $P(o \mid b_t, a) > 0$, whatever the policy. Write $b_{t+1} = \tau(b_t, a, o)$.

*Derivation.* By M3 the action carries no information on $s_t$ beyond $h_t$: $P(s_t = s \mid h_t, a) = b_t(s)$. By M2, $P(s_{t+1} = s', o \mid h_t, a) = \sum_s b_t(s)\,T(s' \mid s, a)\,O(o \mid s', a)$. Summing over $s'$ gives $P(o \mid h_t, a)$; dividing gives the conditional probability of $s'$. The policy appears nowhere. $\qquad\blacksquare$

It is the predict–correct recursion of Week 2.5 with an action in it.

## 3. Result 2: the belief is a sufficient statistic

**Claim.** Among all policies that use the whole history, there is an optimal one that uses only $(b_t, \text{steps to go})$. Its value satisfies, with a given terminal value $V_0(b) = \max_{\alpha \in \Gamma_0}\alpha \cdot b$ ($\Gamma_0$ finite; $\Gamma_0 = \{0\}$ if nothing is paid at the end),

$$V_n(b) = \max_a\Big[\sum_s b(s)\,r(s, a) + \gamma\sum_o P(o \mid b, a)\,V_{n-1}\big(\tau(b, a, o)\big)\Big] .$$

*Derivation.* Let $W_n(h)$ be the best expected return with $n$ steps to go after history $h$, over all history-dependent policies. Induction on $n$: $W_n(h) = V_n(b_h)$, $b_h$ the belief after $h$. For $n = 0$ the terminal value depends on $h$ through $b_h$ by definition. Step: the best that can be done from $h$ is to choose $a$ and then continue optimally after each $o$, so

$$W_n(h) = \max_a\Big[\mathbb E[r(s_t, a) \mid h] + \gamma\sum_o P(o \mid h, a)\,W_{n-1}(h, a, o)\Big] .$$

By Result 1 the first term is $\sum_s b_h(s)r(s, a)$, the probability is $P(o \mid b_h, a)$, and the belief after $(h, a, o)$ is $\tau(b_h, a, o)$. By the induction hypothesis $W_{n-1}(h, a, o) = V_{n-1}(\tau(b_h, a, o))$. The bracket depends on $h$ through $b_h$ only, and so do its maximum and a maximising action. $\qquad\blacksquare$

**What it means.** The partially observed problem is a *fully observed* one on a larger state space: the simplex of beliefs. Two different sequences of readings that lead to the same belief call for the same action. The statement is relative to the model: if the looks share an error that the model leaves out, the quantity computed is not the belief (section 9).

## 4. Result 3: the finite-horizon value function is piecewise linear and convex

**Claim.** Under M1, for every $n$ there is a finite set $\Gamma_n$ of vectors with $V_n(b) = \max_{\alpha \in \Gamma_n}\alpha \cdot b$.

*Derivation.* Induction. $n = 0$ by definition. Suppose it holds for $n - 1$. Put the update into the Bellman equation. For $P(o \mid b, a) > 0$,

$$P(o \mid b, a)\,V_{n-1}(\tau(b, a, o)) = P(o \mid b, a)\max_{\alpha}\sum_{s'}\alpha(s')\,\frac{O(o \mid s', a)\sum_s T(s' \mid s, a)b(s)}{P(o \mid b, a)} = \max_{\alpha \in \Gamma_{n-1}}\sum_s b(s)\,g_{a,o}^{\alpha}(s),$$

$$g_{a,o}^{\alpha}(s) = \sum_{s'}T(s' \mid s, a)\,O(o \mid s', a)\,\alpha(s') .$$

**The normaliser cancels**, and with it the only non-linear dependence on $b$. (If $P(o \mid b, a) = 0$, both sides are zero.) The maximum is taken for each $o$ separately. A sum over $o$ of separate maxima is the maximum over all functions $\kappa: \mathcal O \to \Gamma_{n-1}$ that assign a vector to each observation, so

$$V_n(b) = \max_a\max_\kappa\ \sum_s b(s)\,\alpha_{a,\kappa}(s), \qquad \alpha_{a,\kappa}(s) = r(s, a) + \gamma\sum_o g_{a,o}^{\kappa(o)}(s) .$$

There are finitely many pairs $(a, \kappa)$; they form $\Gamma_n$. A maximum of finitely many linear functions is piecewise linear and convex. $\qquad\blacksquare$

**What it means.**

- **A vector is a plan.** $(a, \kappa)$ says what to do now and which plan to follow after each reading; $\alpha_{a,\kappa}(s)$ is the expected return of that plan if the state is $s$. Uncertainty enters only through the weights $b$.
- **Growth.** $\lvert\Gamma_n\rvert = \lvert\mathcal A\rvert\,\lvert\Gamma_{n-1}\rvert^{\lvert\mathcal O\rvert}$ before pruning (fewer if some actions end the problem). Vectors that are nowhere maximal can be dropped at each stage. In the lab's two-state problem stage 6 builds 212 vectors from the pruned stage 5 and keeps 17.
- **Limits of the statement.** With continuous observations the same argument gives a supremum over infinitely many plans: still convex, in general not piecewise linear. With $\gamma < 1$ and an infinite horizon, $V^\ast$ is the uniform limit of the $V_n$ (the contraction of Week 1.12): convex, but it need not be piecewise linear.

> **Why?** The posterior is a non-linear function of the belief, and yet each plan's value is linear in it. Explain this without the algebra.

## 5. Result 4: information has a non-negative gross value

Let an action $a$ lead to the predicted belief $\bar b(s') = \sum_s T(s' \mid s, a)b(s)$. Compare continuing with the observation and continuing without it. The **gross value of the observation** is

$$G_n(b, a) = \gamma\Big[\sum_o P(o \mid b, a)\,V_{n-1}(\tau(b, a, o)) - V_{n-1}(\bar b)\Big] .$$

**Claim.** $G_n(b, a) \ge 0$. For $\gamma > 0$ it is zero if and only if one vector $\alpha \in \Gamma_{n-1}$ is optimal at every posterior $\tau(b, a, o)$ that can occur.

*Derivation.* Multiplying the update by $P(o \mid b, a)$ and summing over $o$ gives $\sum_o P(o \mid b, a)\,\tau(b, a, o) = \bar b$, because $\sum_o O(o \mid s', a) = 1$: the posteriors average to the prediction. $V_{n-1}$ is convex, so Jensen's inequality gives $G_n \ge 0$. For the equality, let $\alpha$ be optimal at $\bar b$. By the same average $V_{n-1}(\bar b) = \sum_o P(o \mid b, a)\,\alpha \cdot \tau(b, a, o)$, so

$$G_n(b, a) = \gamma\sum_o P(o \mid b, a)\big[V_{n-1}(\tau(b, a, o)) - \alpha \cdot \tau(b, a, o)\big] .$$

Every bracket is $\ge 0$; the sum is zero exactly if all brackets with positive probability are, that is, if $\alpha$ is optimal at every posterior. Conversely, a vector optimal at every posterior is optimal at their average, since there $V_{n-1}(\bar b) \le \sum_o P\,V_{n-1}(\tau) = \alpha \cdot \bar b \le V_{n-1}(\bar b)$. $\qquad\blacksquare$

**What it means.**

- **Week 1.12** is the case of one look and then a final decision: $G_1$ with $\gamma = 1$ and losses instead of rewards is the EVSI, and the inequality used there (the mean of a minimum is at most the minimum of means) is this convexity. **Week 4.14** evaluates the same $G_1$ for a normal $F$ and two actions.
- **New here: $V_{n-1}$ replaces $V_0$.** The value of a look includes the looks it makes worthwhile. Values of looks do not add, and a look whose one-step value is zero can be the right first step of two (problem P5).
- *Gross* means before the price. An action is chosen on $r(s, a)$ plus the continuation, so a look can still be a bad idea. The claim also assumes that the reading is then used optimally under the right model. A policy that misreads its data can lose from being given more.

## 6. Result 5: QMDP is an upper bound that ignores the sensor

QMDP solves the observed problem and averages: $V_n^\text{Q}(b) = \max_a\sum_s b(s)\,Q_n^\text{MDP}(s, a)$, and it takes the maximising action.

**Claim.** (a) $V_n(b) \le V_n^\text{Q}(b) \le \sum_s b(s)\,V_n^\text{MDP}(s)$. (b) Let two actions $a$, $a'$ have the same transitions, and let $r(s, a') \le r(s, a)$ for all $s$, strictly for some $s$ with $b(s) > 0$. Then QMDP does not choose $a'$ at $b$, however much better the observations of $a'$ are.

*Derivation.* (a) Induction, with equal terminal vectors: $V_0(b) = \max_\alpha\alpha \cdot b \le \sum_s b(s)\max_\alpha\alpha(s) = \sum_s b(s)V_0^\text{MDP}(s)$. Suppose $V_{n-1}(b) \le \sum_s b(s)V_{n-1}^\text{MDP}(s)$ for all $b$. Then

$$\sum_o P(o \mid b, a)\,V_{n-1}(\tau(b, a, o)) \le \sum_o\sum_{s'}P(o \mid b, a)\,\tau(b, a, o)(s')\,V_{n-1}^\text{MDP}(s') = \sum_{s'}\bar b(s')\,V_{n-1}^\text{MDP}(s') .$$

Insert this in the Bellman equation: the bracket for $a$ is at most $\sum_s b(s)\big[r(s, a) + \gamma\sum_{s'}T(s' \mid s, a)V_{n-1}^\text{MDP}(s')\big] = \sum_s b(s)\,Q_n^\text{MDP}(s, a)$. Maximise over $a$: the first inequality. A maximum of averages is at most the average of maxima: the second, which completes the induction. (b) $Q^\text{MDP}$ contains $T$ and $r$ but not $O$. With equal transitions, $Q^\text{MDP}(s, a) - Q^\text{MDP}(s, a') = r(s, a) - r(s, a') \ge 0$; the average over $b$ is positive. $\qquad\blacksquare$

**What it means.**

- QMDP behaves as if the state were revealed after the next step, whatever that step is. Its value is that of free, perfect information from then on, hence the bound. **The bound is on the value, not a guarantee for the policy**: the policy can be worse than deciding at once.
- "QMDP never pays for information" is short for (b). It can choose a look, if that is the cheapest way to let a step pass, and it may then look for the wrong reason. The test is that its choice does not react to $O$. The proof of (b) only needs the two actions to lead to the same expected $V_{n-1}^\text{MDP}$; this covers "descend" against "look again", where the height changes but is worth nothing once the state is known.
- It is a good approximation when uncertainty resolves by itself whatever one does, and a bad one when sensing is a choice.

> **Why?** A colleague finds that QMDP's computed value is higher than that of every other planner he tried, and concludes that it is the best of them. What did he compare?

## 7. Online tree search

Exact backups need all beliefs. A flying vehicle needs the action for one. **POMCP** (Silver & Veness) grows a tree of actions and observations from the current belief by simulation: draw $s \sim b$; in each node take the action with the largest $Q(h, a) + c\sqrt{\ln N(h)/N(h, a)}$; draw $s'$, $o$, $r$ from a simulator; at a new node estimate the rest by running a simple policy; average the returns upwards. It needs a simulator, not the tables $T$ and $O$, and the states that arrive in a node are samples of its belief.

**Continuous observations break this.** Each simulated $o$ is new, so each node receives one state. Limiting the number of children per action (**progressive widening**, at most $k_oN^{\alpha_o}$) makes simulations revisit nodes, but a node that keeps only the state that created it represents a belief with no uncertainty.

**Claim.** In a tree whose observation nodes each hold one state, and whose values below them are optimal for what they hold, the value of an action $a$ at the root tends to $\sum_s b(s)\,Q^\text{MDP}(s, a)$ as the number of its children grows. *Derivation.* A node with the single state $s'$ is a belief concentrated on $s'$. If the state evolves deterministically, as in this week's lab, every belief below it is again concentrated, and its optimal value is $V^\text{MDP}(s')$. The children are independent draws of $s'$ given $b$ and $a$, so the average of $r + \gamma V^\text{MDP}(s')$ converges to the stated sum. $\qquad\blacksquare$ (For random transitions the single chain of states stored at each node needs more care. Sunberg & Kochenderfer treat the general case for a slightly modified algorithm.)

**POMCPOW** (Sunberg & Kochenderfer) repairs it: every state $s'$ that arrives at action node $(h, a)$ is inserted into an existing child $o$ with **weight** $O(o \mid s', a)$, and the simulation continues from a state drawn from that weighted list. This is importance sampling (Week 1.13) inside the tree: each child holds a weighted sample of its posterior.

- The search has settings ($c$, $k_o$, $\alpha_o$, number of simulations, leaf policy), and a finite search gives no bound on its error.
- **The leaf policy must act on what a flyer would know.** A leaf value computed with the true state, such as $V^\text{MDP}$, is clairvoyant and carries the optimism of section 6 into the tree.
- With rare costs of 100, averages in the tree converge slowly because they include the costly actions tried for exploration. The lab also passes up the best child value instead of the sampled return. That is a modification made for this course, not part of POMCPOW.

## 8. Worked example by hand

A plot, stressed with probability $b$. Leave: $-30$ if stressed. Treat: $-10$ if healthy. Look: $-1$, right with probability 0.8. Hover: $-0.5$, no reading. At most one look or hover, then decide; $\gamma = 1$. Vectors are written $(\alpha(\text{healthy}), \alpha(\text{stressed}))$.

1. **Stage 0.** $\Gamma_0 = \{(0, -30), (-10, 0)\}$; the two tie at $b = 0.25$, where $V_0 = -7.5$.
2. **Update.** At $b = 0.25$: "stressed" has probability $0.25 \times 0.8 + 0.75 \times 0.2 = 0.35$ and gives $b = 0.20/0.35 = 0.571$; "healthy" has probability 0.65 and gives $0.05/0.65 = 0.077$. Check: $0.35 \times 0.571 + 0.65 \times 0.077 = 0.25$.
3. **Look, then follow the reading.** Healthy plot: $-1 + 0.2 \times (-10) = -3$. Stressed plot: $-1 + 0.2 \times (-30) = -7$. The vector is $(-3, -7)$. Of the eight vectors of stage 1, three survive: this one and the two of stage 0.
4. **When to look.** $3 + 4b < 30b$ for $b > 3/26 = 0.115$; $3 + 4b < 10(1 - b)$ for $b < 0.5$. Look between them.
5. **Value.** $V_1(0.25) = -4$. Gross value of the look $7.5 - 3.0 = 4.5$; net 3.5. The gross value is positive for $1/13 < b < 4/7$, a wider range than the one in which it exceeds the price.
6. **QMDP.** With the state known the right decision costs nothing, so QMDP rates look at $-1$, hover at $-0.5$, leave and treat at $-7.5$. It **hovers**, and then has to decide with $b = 0.25$ unchanged: $-0.5 - 7.5 = -8$. Order: believed $-0.5$, optimal $-4$, decide at once $-7.5$, QMDP obtained $-8$. Two waiting steps make it $-8.5$.

**The lab in numbers.** *Descend to sense better*: $b = 0.3$ at 40 m, single-look noise 1.0, 0.5, 0.25 at 40, 20, 10 m, costs 100 (missed stress), 30 (needless treatment), 1 (another look), 3 (descend one level and look). Deciding at once: $-21.0$. Optimal: $-7.77$, by descending. QMDP: $-21.38$, all looks taken at 40 m. Descending remains optimal up to a price of about 9.7 per level. *Tree search* with 1000 simulations per decision loses $2.8 \pm 1.0$ against the optimum, with one state per node $15.2 \pm 3.4$ (95 % intervals over 150 paired episodes). *Light–dark*: over 100 landings QMDP misses the pad 25 times, a search with 400 simulations once; the search still returns $4.9 \pm 3.4$ less than a script written by someone who knows the answer.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| Readings independent given the state (M2) | A shared error is a hidden state that was left out. In the lab an error common to a flight turns a stated $-7.8$ into $-12.2$. Add it to $s$; then visits to a reference acquire a value |
| $T$, $O$ and costs known | The plan is optimal for the model. If the assumed noise is too small, the looking can stop too early |
| Small state space | Beliefs over many plots have exponentially many entries; use structure (independence, Gaussian beliefs) or samples |
| Finite observations | Still convex, no finite set of vectors; discretise or sample |
| Enough simulations | The search can be worse than QMDP: with 30 simulations it is, in the lab |
| The average return is the criterion | Rare costs of 100 are averaged away; see CVaR in Week 1.12 |

## 10. Common misconceptions

1. *"The most probable state is enough to act on."* It removes the reason to look. Two beliefs with the same most probable state can call for different actions.
2. *"Information is always worth having."* Its gross value is non-negative under the right model. Its net value is not.
3. *"If one look cannot change the decision, looking is pointless."* True for one look, not for the first of several.
4. *"QMDP is cautious because it averages over the states."* It averages over states that it expects to be told.
5. *"More computing time makes any planner better."* It brings the estimate closer to what the tree represents. With one state per node that is the wrong quantity (lab A4).
6. *"The return was averaged over 2000 plots, so the interval is narrow."* The unit is whatever was drawn independently: an episode, or a flight if its plots share an error.

## 11. Gaussian beliefs

If the state is a position with a Gaussian belief, $b$ is a mean and a covariance, and "belief-space planning" means planning a path for both. With linear dynamics, quadratic costs and sensor noise that does not depend on the state or the action, the covariances do not depend on what one does, and the optimal control is that of the known state applied to the estimated mean (the separation principle; stated here, not derived). There is then nothing to gain from sensing actively. Noise that depends on where one is, as in the light–dark problem, removes this property, and the detour to the landmark becomes worth its price.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Belief update | $b' \propto O(o \mid s', a)\sum_s T(s' \mid s, a)b(s)$ | M1–M3 |
| Sufficiency | an optimal policy uses $(b, n)$ only | the model is right |
| Convexity | $V_n(b) = \max_{\alpha \in \Gamma_n}\alpha \cdot b$, $\Gamma_n$ finite | finite $\mathcal S$, $\mathcal A$, $\mathcal O$ and horizon |
| Value of information | $G_n \ge 0$; zero iff one vector is optimal at all posteriors | optimal use afterwards |
| QMDP | $V_n \le V_n^\text{Q}$; its choice does not depend on $O$ | — |
| One state per node | root values tend to the QMDP values | optimal values below; deterministic states for the proof given |

- Beliefs, alpha-vectors, QMDP and other bounds, online methods: Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making*, chapters 19–22. Convexity and exact solution: Kaelbling, Littman & Cassandra, Artificial Intelligence 101 (1998); original: Smallwood & Sondik, Operations Research 21 (1973).
- QMDP: Littman, Cassandra & Kaelbling, ICML 1995. POMCP: Silver & Veness, "Monte-Carlo planning in large POMDPs" (2010). POMCPOW, and the failure of unweighted nodes: Sunberg & Kochenderfer (arXiv:1709.06196). Light–dark problem: Platt, Tedrake, Kaelbling & Lozano-Pérez (2010); this week's version is simplified and its numbers are its own. Separation principle: Åström, *Introduction to Stochastic Control Theory*.
- Numbers of this week: `tests/test_solutions.py` and, for the lab, `tests/test_lab.py` in this folder.
