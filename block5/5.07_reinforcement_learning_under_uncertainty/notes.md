# Week 5.7 — Reinforcement learning under uncertainty

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W. Weeks 5.4 (active perception), 5.5 (POMDPs) and 5.6 (stochastic MPC) treat neighbouring questions; nothing here depends on them.

Additional symbols: states $s$, actions $a$, policy $\pi(a \mid s)$, transition law $P(s' \mid s, a)$ and its estimate $\hat P$; reward $r$ with range $\varrho = r_\text{max} - r_\text{min}$; discount $\gamma < 1$. Here $r$ is a reward, not a reflectance. $G$ **return**, $G = \sum_t\gamma^tR_t$; $\eta(s, a)$ its law; $Q^\pi, V^\pi$ its means. $J(\pi; P, r)$ value of $\pi$ from the start distribution. $\hat d^\pi$ discounted occupancy of $\pi$ in $\hat P$, $\hat d^\pi(s, a) = (1 - \gamma)\sum_t\gamma^t\hat P(s_t = s, a_t = a)$. $\mathrm{TV}(p, q) = \tfrac12\sum\lvert p - q\rvert$. $\beta$ the behaviour policy that produced a data set.

## 1. The problem

A controller trained by reinforcement learning returns one number per state and action. Two different things are missing from it. The return itself is random, even in a world that is known exactly. And the world is not known exactly: the value was computed from finitely many transitions, or in a model fitted to them. The first is a property of the task and needs a distribution in place of a mean (sections 2 and 3). The second can be reduced by data, and it changes what the agent should *do*: seek the unknown while it may still experiment, avoid it when the data are fixed (sections 5 to 7).

## 2. Result 1: the distributional Bellman operator is a contraction

For a fixed policy the return satisfies $G(s, a) \overset{d}{=} R + \gamma\,G(S', A')$, with $(R, S') \sim P(\cdot \mid s, a)$ and $A' \sim \pi(\cdot \mid S')$. Define $\mathcal T^\pi$ on collections $\eta = (\eta(s, a))_{s,a}$ of distributions:

$$(\mathcal T^\pi\eta)(s, a) = \text{law of } R + \gamma\,X, \qquad X \mid (R, S', A') \sim \eta(S', A') .$$

The **Wasserstein distance** is $W_p(\mu, \nu) = \inf\big(\mathbb E\lvert X - Y\rvert^p\big)^{1/p}$ over all joint laws (**couplings**) of $X \sim \mu$ and $Y \sim \nu$. On the line the infimum is attained by $X = F_\mu^{-1}(U)$, $Y = F_\nu^{-1}(U)$ with one uniform $U$. For collections take the **maximal** form $\bar d_p(\eta, \nu) = \sup_{s,a}W_p(\eta(s, a), \nu(s, a))$.

**Assumptions.** **D1** The policy is fixed. **D2** $1 \le p < \infty$, and rewards and the distributions in the collections have $p$-th absolute moments bounded uniformly in $(s, a)$. **D3** $0 \le \gamma < 1$.

**Claim.** (a) $\bar d_p(\mathcal T^\pi\eta, \mathcal T^\pi\nu) \le \gamma\,\bar d_p(\eta, \nu)$. (b) The law $\eta^\pi$ of the return is the only fixed point with bounded moments, and $\bar d_p\big((\mathcal T^\pi)^k\eta, \eta^\pi\big) \le \gamma^k\,\bar d_p(\eta, \eta^\pi)$.

*Derivation.* (a) Fix $(s, a)$. Draw $(R, S', A')$ **once** and use it for both sides. Given $S' = s'$ and $A' = a'$, draw $(X, Y)$ from the optimal coupling of $\eta(s', a')$ and $\nu(s', a')$, through one uniform $U$ independent of the rest. Then $R + \gamma X$ has law $(\mathcal T^\pi\eta)(s, a)$ and $R + \gamma Y$ has law $(\mathcal T^\pi\nu)(s, a)$: this is a coupling of the two, perhaps not the best one. Since $W_p$ is an infimum,
$$W_p^p\big((\mathcal T^\pi\eta)(s, a), (\mathcal T^\pi\nu)(s, a)\big) \le \mathbb E\lvert R + \gamma X - R - \gamma Y\rvert^p = \gamma^p\,\mathbb E\big[\mathbb E[\lvert X - Y\rvert^p \mid S', A']\big] = \gamma^p\,\mathbb E\big[W_p^p(\eta(S', A'), \nu(S', A'))\big] .$$
The last average is at most its largest term, $\bar d_p(\eta, \nu)^p$. Take the $p$-th root and the supremum over $(s, a)$.

(b) $\mathcal T^\pi$ maps the set of D2 into itself: by Minkowski's inequality the $p$-norm of $R + \gamma X$ is at most that of $R$ plus $\gamma$ times that of $X$. $\eta^\pi$ is a fixed point by the recursion of the return. If $\eta$ and $\nu$ are both fixed points, $\bar d_p(\eta, \nu) \le \gamma\bar d_p(\eta, \nu)$ with a finite distance, hence zero. Apply (a) $k$ times with $\nu = \eta^\pi$. $\qquad\blacksquare$

**What it means.**

- The reward cancels because both sides receive the *same* reward and the same next state. What is left is the discount.
- The bound is attained. One state, reward 0 or 1 with probability one half, $\gamma = \tfrac12$: the return is uniform on $[0, 2]$. From a point mass at 0 the $k$-th iterate sits on $2^k$ equally spaced points, and $W_1$ to the limit is exactly $2^{-k}$.
- The metric matters. With reward 0 and one state, two point masses at 0 and 1 stay at total variation distance 1 for ever: scaling by $\gamma$ brings them closer and does not make them overlap. Bellemare, Dabney & Munos train on a fixed grid of atoms with a projection and a Kullback–Leibler loss. The theorem above does not cover that algorithm.

**Variance.** Condition on $(R, S')$ and use the law of total variance (Week 1.1). For the state values of a fixed policy,
$$\mathbb V[G(s)] = \mathbb V\big[R + \gamma V^\pi(S') \mid s\big] + \gamma^2\,\mathbb E\big[\mathbb V[G(S')] \mid s\big] .$$
For the coin: $v = \tfrac14 + \tfrac14v$, so $v = \tfrac13$, the variance of the uniform law on $[0, 2]$.

## 3. Why it fails for control

For control the next action is greedy: $A' = \arg\max_{a'}\mathbb E[X(S', a')]$, a function of the collection itself. The coupling above needs the same $A'$ on both sides, and two collections may have different greedy actions.

**Counterexample** (of the kind given by Bellemare, Dabney & Munos). State 1 leads to state 2 with reward 0. In state 2, action $a$ pays 0, and action $b$ pays $\epsilon \pm 1$ with probability one half each, $0 < \epsilon < 1$; then the episode ends. Let $\nu$ equal the true $\eta$ except that $b$ is $-\epsilon \pm 1$. Then $\bar d_p(\eta, \nu) = 2\epsilon$. Backed up to state 1, $\eta$ gives $\gamma(\epsilon \pm 1)$ and $\nu$ gives a point mass at 0. Their distance is $W_1 = \gamma\,\tfrac12[(1 + \epsilon) + (1 - \epsilon)] = \gamma$, and $W_p \ge W_1$. The ratio is at least $\gamma/2\epsilon$, without bound as $\epsilon \to 0$. No constant works. $\qquad\blacksquare$

What survives:

- **The means still contract**, because $\lvert\max_ax_a - \max_ay_a\rvert \le \max_a\lvert x_a - y_a\rvert$. So $Q_k \to Q^\ast$ uniformly.
- **With finitely many states and actions and a unique optimal action in every state**, the distributions converge too: once $\lVert Q_k - Q^\ast\rVert_\infty$ is below half the smallest gap, the greedy action is the optimal one for good, and from then on Result 1 applies to $\pi^\ast$. The theorem gives no bound on how long that takes unless the gap is known.
- **With ties** nothing forces convergence. Two optimal actions with the same mean and different laws may be chosen in turn, and the law alternates while the mean is constant.

> **Why?** The means contract under the greedy operator and the distributions do not. Which property of the map "take the better of two" makes the difference, and when would it matter to a user of the distribution?

## 4. Two uncertainties, and how a model keeps them apart

Let $M$ be the unknown world, with a belief given the data. For the return of a fixed policy
$$\mathbb V[G] = \underbrace{\mathbb E_M\,\mathbb V[G \mid M]}_{\text{aleatoric: spread of the return}} + \underbrace{\mathbb V_M\big[\mathbb E[G \mid M]\big]}_{\text{epistemic: uncertainty of the value}} .$$

- The distribution of Result 1 is the law of $G$ for **one** $M$. A wide $\eta^\pi$ says that the outcome varies. It does not say that the agent is ignorant, and it does not shrink with data. Using it as a bonus for exploration rewards noise.
- **The second term is common to all episodes.** Ten test runs with eight successes and a flat prior give a success probability with law Beta(9, 3): mean 0.75, and $0.1875 = 0.1731 + 0.0144$. For the success *rate* of the next 100 runs the first term is divided by 100 and the second is not: standard deviation 0.127. Treating the runs as independent with probability 0.75 gives 0.043. This is the common effect of Week 1.6 once more.

**Ensembles of dynamics.** PETS (Chua et al.) trains $M$ networks on bootstrap samples. Each returns a mean and a variance of the next state, fitted by likelihood. Plans are scored by particles. In **TS1** a particle draws a member anew at each step; in **TS∞** it keeps one member for the whole trajectory.

**Claim.** Let $s_{t+1} = s_t + \theta + \varepsilon_t$, with independent noise of variance $\sigma^2$ and a constant unknown $\theta$ of variance $\tau^2$, and let the members be draws of $\theta$ from that belief (many of them). After $H$ steps the forecast variance is $H^2\tau^2 + H\sigma^2$ under TS∞ and $H\tau^2 + H\sigma^2$ under TS1. The first is the variance of the truth under the belief.

*Derivation.* Under TS∞ the drift adds $H\theta$ with one $\theta$: variance $H^2\tau^2$. Under TS1 it adds $\theta_1 + \dots + \theta_H$, independent: $H\tau^2$. The noise adds $H\sigma^2$ in both. In the world there is one $\theta$. $\qquad\blacksquare$

With $\tau = 0.1$, $\sigma = 0.3$, $H = 20$: standard deviations 2.41 and 1.41, and the 90 % interval of TS1 covers 67 %. The model error overtakes the noise at $H = \sigma^2/\tau^2 = 9$ steps. TS1 treats a systematic effect as random; what justifies TS∞ is the assumption that the error is constant in time.

## 5. Result 2: a pessimistic bound for a learned model

**Assumptions.** **P1** $r$ is known and takes values in an interval of length $\varrho$. **P2** An **admissible error estimate** $u$ is available: $\mathrm{TV}\big(\hat P(\cdot \mid s, a), P(\cdot \mid s, a)\big) \le u(s, a)$ for **all** $(s, a)$. **P3** Finite states for the notation; $\gamma < 1$.

Put $\lambda = \dfrac{\gamma\varrho}{1 - \gamma}$, $\ \tilde r = r - \lambda u$, and $\mathcal E(\pi) = \dfrac1{1 - \gamma}\,\mathbb E_{(s,a)\sim\hat d^\pi}[u(s, a)]$, the discounted sum of $u$ that $\pi$ meets *in the model*.

**Claim.** (a) For every policy $\big\lvert J(\pi; \hat P, r) - J(\pi; P, r)\big\rvert \le \lambda\,\mathcal E(\pi)$. Hence $J(\pi; \hat P, \tilde r) \le J(\pi; P, r)$ for all policies at once. (b) Let $\hat\pi$ maximise $J(\cdot\,; \hat P, \tilde r)$. Then for every policy $\pi$, in particular the optimal one,
$$J(\hat\pi; P, r) \ \ge\ J(\pi; P, r) - 2\lambda\,\mathcal E(\pi) .$$

*Derivation.* (a) Write $P^\pi$ for the transition matrix under $\pi$. From $V = r^\pi + \gamma P^\pi V$ and $\hat V = r^\pi + \gamma\hat P^\pi\hat V$,
$$\hat V - V = \gamma\hat P^\pi(\hat V - V) + \gamma(\hat P^\pi - P^\pi)V \quad\Rightarrow\quad \hat V - V = \sum_{t \ge 0}\gamma^t(\hat P^\pi)^t\;\gamma(\hat P^\pi - P^\pi)V .$$
Average over the start distribution: the sum becomes the occupancy, and
$$J(\pi; \hat P, r) - J(\pi; P, r) = \frac\gamma{1 - \gamma}\,\mathbb E_{\hat d^\pi}\Big[\sum_{s'}\big(\hat P - P\big)(s' \mid s, a)\,V^\pi(s')\Big] .$$
This is the **simulation identity**; it is exact. For the bracket subtract $\min V^\pi$ (the differences of probabilities sum to zero) and keep the positive ones: it is at most $\mathrm{TV}(\hat P, P)\,(\max V^\pi - \min V^\pi) \le u\,\varrho/(1 - \gamma)$ in absolute value. This gives $\lambda\mathcal E(\pi)$. Since $J(\pi; \hat P, \tilde r) = J(\pi; \hat P, r) - \lambda\mathcal E(\pi)$, the lower bound follows.

(b) Use the lower bound for $\hat\pi$, then that $\hat\pi$ is the maximiser, then (a) for $\pi$:
$$J(\hat\pi; P, r) \ge J(\hat\pi; \hat P, \tilde r) \ge J(\pi; \hat P, \tilde r) = J(\pi; \hat P, r) - \lambda\mathcal E(\pi) \ge J(\pi; P, r) - 2\lambda\mathcal E(\pi) . \qquad\blacksquare$$

This is the argument of Yu et al. (MOPO). **What it means.**

- **The price is paid along the policy one compares with.** If the data cover a good policy, $\hat\pi$ is nearly as good as it. If they cover a bad one, the bound promises little, and the lab shows that this is not an artefact: with data from the best policy, pessimism with the true error as $u$ brings the mean regret from 0.054 to 0.002; with data from the worst, from 0.166 to 3.50.
- **The bound holds for the chosen policy** because it holds for all policies at once. The naive maximiser has no such statement: it is selected for errors in its favour (Week 4.13).
- **The constants are large.** With $\gamma = 0.95$ and $\varrho = 1$, $\lambda = 19$. A uniform $u = 0.02$ costs $19 \times 0.02 \times 20 = 7.6$ on a value scale of 20. In practice $\lambda$ is tuned, and then the inequality is no longer a guarantee.
- **P2 is the whole difficulty.** For finitely many states it can be had from counts. $\mathrm{TV}(\hat p, p)$ is the largest of $\hat p(B) - p(B)$ over sets $B$ of states; Hoeffding's inequality (Week 1.2) for each of the $2^S - 2$ non-trivial sets and a union bound over $SA$ pairs give, with probability $1 - \delta$ and for $n(s, a)$ fixed in advance, $u = \sqrt{\ln\big(SA(2^S - 2)/\delta\big)/2n}$. For networks, $u$ is replaced by the spread of an ensemble or its predicted standard deviation. Nothing makes that a bound (Week 3.5, Result 2).
- If the reward is estimated too, with $\lvert\hat r - r\rvert \le u_r$, subtract $u_r$ as well.

> **Why?** The bound charges a policy for model errors on the path it takes *in the model*, not in the world. Why is that the useful form for offline data, and why is it still safe if the model is wrong about where the policy goes?

## 6. Result 3: optimism when the agent may experiment

**Claim.** Under P1–P3 let $\pi^+$ maximise $J(\cdot\,; \hat P, r + \lambda u)$. Then $J(\pi^\ast; P, r) - J(\pi^+; P, r) \le 2\lambda\,\mathcal E(\pi^+)$.

*Derivation.* By (a) of Result 2, $J(\pi; \hat P, r + \lambda u) \ge J(\pi; P, r)$ for every $\pi$. So $J(\pi^\ast; P, r) \le J(\pi^\ast; \hat P, r + \lambda u) \le J(\pi^+; \hat P, r + \lambda u) = J(\pi^+; \hat P, r) + \lambda\mathcal E(\pi^+) \le J(\pi^+; P, r) + 2\lambda\mathcal E(\pi^+)$. $\qquad\blacksquare$

The two bounds differ in one place. Pessimism pays for the errors along $\pi^\ast$, which the agent cannot influence. Optimism pays for the errors along the policy **it plays itself**. So either the regret is small, or the agent goes where $u$ is large, collects data there and reduces $u$. Offline the second branch is missing, and optimism has no such excuse.

**Worked example.** A chain of $N = 10$ states, $N - 1 = 9$ steps per episode, actions left and right, reward 1 on reaching the end. An agent without any bonus sees only zeros and moves at random: it arrives with probability $2^{-9}$ per episode, after 512 episodes on average. The optimist gives every untried pair the largest possible value, 1. With deterministic transitions each of its episodes either follows known pairs only, in which case its forecast is right and, being an upper bound, optimal; or it tries a new pair. There are $2 \times 9 = 18$ pairs, so at most 18 episodes are suboptimal. In the lab it needs 9.2 on average.

- The bonus must be epistemic. A bonus from the total predictive spread sends the agent to a noisy source for ever (problem P6).
- PETS averages the predicted reward over its particles. That is neither optimism nor pessimism: its exploration comes from wrong models and from noise.

## 7. Result 4: conservatism without a model

Kumar et al. (CQL) add to the squared Bellman error a term that pushes $Q$ down under a policy $\mu$ and up under the behaviour $\beta$.

**Assumptions.** **K1** Tabular $Q$, exact expectations (no sampling error). **K2** $\beta(a \mid s) > 0$ for all actions. **K3** At each iteration $Q$ minimises, at every $s$, $\ \alpha\sum_a(\mu - \beta)(a \mid s)\,Q(s, a) + \tfrac12\sum_a\beta(a \mid s)\big(Q(s, a) - y(s, a)\big)^2$ with $y = \mathcal T^\pi Q_\text{old}$, and the iteration has a fixed point $\hat Q$.

**Claim.** (a) $\hat Q = \mathcal T^\pi\hat Q - \alpha\big(\tfrac\mu\beta - 1\big)$. (b) If $\pi = \mu$, then $\hat V = V^\pi - \alpha\,(I - \gamma P^\pi)^{-1}\chi^2 \le V^\pi$ at every state, with $\chi^2(s) = \sum_a(\pi - \beta)^2/\beta$.

*Derivation.* (a) Set the derivative to zero: $\alpha(\mu - \beta) + \beta(Q - y) = 0$. (b) Average (a) over $\pi = \mu$: $\sum_a\pi(\pi/\beta - 1) = \sum_a\pi^2/\beta - 1 = \sum_a(\pi - \beta)^2/\beta$. So $\hat V = r^\pi - \alpha\chi^2 + \gamma P^\pi\hat V$. Solve; the inverse is $\sum\gamma^t(P^\pi)^t$, which has no negative entries. $\qquad\blacksquare$

- With $\log\sum_ae^{Q(s,a)}$ in place of $\sum_a\mu Q$, as in the lab, the derivative is the softmax of $Q$: the same equations hold with $\mu = \mathrm{softmax}(\hat Q)$.
- The bound concerns the **value of $\pi$**, not each $Q(s, a)$: where $\mu < \beta$ the term in (a) is positive.
- **If the policy is greedy and not $\mu$, (b) does not apply.** The greedy action $a^\ast$ collects $\alpha(1 - \mu(a^\ast)/\beta(a^\ast))$ at every step, a *bonus* when the data contain $a^\ast$ more often than the softmax would. With $\mu = 0.60$, $\beta = 0.96$, $\alpha = 1$ it is 0.375, and up to 7.5 over the horizon for $\gamma = 0.95$.
- No model and no estimate of its error are needed. The price is the pull towards $\beta$, whatever $\beta$ was.

## 8. What the lab finds

A MuJoCo pendulum with a weak motor, networks of 32 units, short runs: a teaching task. Intervals are 95 % over independent units.

| Question | Result |
|---|---|
| PETS against one deterministic network (Chua et al. report that ensembles of probabilistic networks do better) | $-1.8 \pm 3.8$ in return (five seeds): **not reproduced**; only a difference of about 5 was detectable |
| Ensemble calibration in its data | spread/error $0.99 \pm 0.03$; 90 % interval covers 0.89; aleatoric output 0.092 against a known noise of 0.097 |
| … out of its data | spread/error $3.0 \pm 0.4$: **under**confident. Near upright the "aleatoric" output is 0.49, five times the noise, which is the same everywhere |
| Persistent against redrawn members, ten steps, out of the data | coverage higher by $0.08 \pm 0.05$ |
| Model + penalty against naive Q-learning | $+4.8 \pm 0.6$ (mixed data), $+4.9 \pm 0.9$ (narrow); Holm $p < 0.001$ |
| … against conservative Q-learning | $+2.9 \pm 1.2$ (wide), $+1.4 \pm 0.4$ (mixed), $+1.0 \pm 0.7$ (narrow, Holm 0.14: not resolved) |
| … against the model without penalty | not resolved on any of the three |
| … against cloning | $+6.1 \pm 0.7$ (wide); not resolved on mixed and narrow |
| Kumar et al.: naive Q overestimates, CQL underestimates | first half reproduced on mixed and narrow data (stated 116 against 2.3 true on mixed); second half only for $\pi = \mu$; greedy CQL states **too high** in 24 of 24 runs there |

An aleatoric output is an extrapolation like any other. It deserves its name where residuals were available to fit it.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| D1, fixed policy | Section 3: no contraction; convergence with a unique optimal policy, no rate without the gap |
| D2, moments | Heavy-tailed rewards: $W_p$ may be infinite; choose a smaller $p$ |
| P2, $u$ is a bound | The stated value can exceed the true one, and the maximiser looks for the places where it does |
| P2, $n(s, a)$ fixed in advance | Adaptive data make counts random: use bounds that hold at all times (Week 1.4) |
| Model error constant in time | TS∞ is too wide if errors change sign along the path |
| K1, tabular | A network couples states and actions; the pointwise equation is a guide, not a theorem |
| K2, $\beta > 0$ | The penalty for an action never taken is unbounded in the formula |

## 10. Common misconceptions

1. *"Distributional RL gives the uncertainty of the value."* It gives the law of the return in one world. An agent that has seen nothing can hold a narrow one.
2. *"The ensemble splits aleatoric and epistemic, so the split is right."* Only as far as each part was fitted to something.
3. *"Pessimism is always the safe choice offline."* It makes the statement safe. The policy is as good as the data's coverage of a good policy.
4. *"CQL gives a lower bound of Q."* Of the value of the policy in the penalty, without sampling error.
5. *"The method beats the baseline on offline data."* Ask for cloning among the baselines, for the unit of repetition, and for how $\alpha$ and $\lambda$ were chosen.

## 11. Summary

| Result | Statement | Needs |
|---|---|---|
| Evaluation contracts | $\bar d_p(\mathcal T^\pi\eta, \mathcal T^\pi\nu) \le \gamma\bar d_p(\eta, \nu)$ | fixed policy, $p$-th moments |
| Control does not | ratio $\ge \gamma/2\epsilon$ | the greedy action changes at a tie |
| Persistent error | $H^2\tau^2 + H\sigma^2$ against $H\tau^2 + H\sigma^2$ | error constant in time |
| Pessimism | $J(\hat\pi) \ge J(\pi) - 2\lambda\mathcal E(\pi)$, $\lambda = \gamma\varrho/(1 - \gamma)$ | admissible $u$ everywhere |
| Optimism | regret $\le 2\lambda\mathcal E(\pi^+)$ | the same |
| CQL | $\hat V = V^\pi - \alpha(I - \gamma P^\pi)^{-1}\chi^2$ | $\pi = \mu$, tabular, exact |

## 12. Cross-checks

- Contraction, the failure for control and the categorical algorithm: Bellemare, Dabney & Munos (arXiv:1707.06887); the textbook is Bellemare, Dabney & Rowland, *Distributional Reinforcement Learning* (2023).
- PETS, TS1 and TS∞: Chua et al. (arXiv:1805.12114). Short model rollouts branched from real states: Janner et al. (arXiv:1906.08253). The penalised model: Yu et al. (arXiv:2005.13239). CQL: Kumar et al. (arXiv:2006.04779). Offline RL in general: Levine et al. (arXiv:2005.01643).
- Optimism with a model in finite processes: Brafman & Tennenholtz, *R-max*, Journal of Machine Learning Research (2002).
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab results).
