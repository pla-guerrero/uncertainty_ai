# Week 1.12 — Decision theory and risk

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta$ the unknown state; $a$ an action from a set $\mathcal A$; $\ell(\theta, a)$ the loss of action $a$ when the state is $\theta$; $\bar\ell(a \mid y) = \mathbb E[\ell(\theta, a) \mid y]$ the posterior expected loss; $\delta$ a decision rule, a function from data $y$ to actions; $R(\theta, \delta) = \mathbb E_{y \mid \theta}\,\ell(\theta, \delta(y))$ its risk; $r(\pi, \delta) = \int R(\theta, \delta)\,\pi(\theta)\,d\theta$ its Bayes risk under the prior $\pi$; $(x)_+ = \max(x, 0)$; $q_\tau$ the $\tau$ quantile; $\ell_\tau$ the pinball loss; $\mathrm{VaR}_\alpha$, $\mathrm{CVaR}_\alpha$ value-at-risk and conditional value-at-risk at level $\alpha$; $\gamma$ a discount factor; $V(s)$ the value of a state $s$. Losses are minimised; in section 8 rewards are maximised, following the literature.

## 1. The problem

Weeks 1.9 to 1.11 produced posteriors and predictive distributions and showed how to score them. A distribution is not yet anything a flight plan or a map can use: someone has to report one number per pixel, leave a pixel empty, accept a flight line, set an exposure, return to the reference panel. Each of these is an action whose consequence depends on a quantity that is not known. Decision theory is the statement that the action should follow from two things that must both be written down: the distribution of the unknown, and the loss of each action under each value of the unknown. This week derives the actions for the losses that occur in practice, says what information is worth, and says what to optimise when the average is not the concern but the bad days are.

## 2. Result 1: the Bayes rule is found one data set at a time

**Assumptions.** **D1** A loss $\ell(\theta, a)$, bounded below, with finite expectations. **D2** A joint distribution $p(y \mid \theta)\,\pi(\theta)$ of state and data.

**Claim.** The rule $\delta^\ast(y) = \arg\min_a \bar\ell(a \mid y)$, which minimises the posterior expected loss for the data actually observed, minimises the Bayes risk $r(\pi, \delta)$ over all rules.

*Derivation.* Write the joint distribution as $p(\theta \mid y)\,p(y)$ and exchange the order of integration (allowed by D1):

$$r(\pi, \delta) = \int\!\!\int \ell(\theta, \delta(y))\,p(y \mid \theta)\,\pi(\theta)\,dy\,d\theta = \int p(y)\,\Big[\int \ell(\theta, \delta(y))\,p(\theta \mid y)\,d\theta\Big]dy = \int p(y)\,\bar\ell(\delta(y) \mid y)\,dy .$$

For every $y$ the bracket is at least $\min_a\bar\ell(a \mid y)$, with equality for $\delta^\ast$. $\qquad\blacksquare$

A search over functions has become a search over actions, separately for each $y$. The posterior is all that is needed from the data; the loss is all that is needed from the user. The three functions of $\theta$ and $\delta$ should be kept apart: the **loss** (state and action), the **risk** (state and rule, averaged over data), the **Bayes risk** (rule only, averaged over both).

## 3. Result 2: Bayes estimators under quadratic, absolute and pinball loss

The action is a reported value $a$ for a scalar quantity $F$ with posterior distribution function $P(f) = P(F \le f \mid y)$.

**Assumptions.** **Q1** The posterior has a finite mean (for the quadratic loss, a finite variance). **Claim.**

| Loss | $\ell(f, a)$ | Bayes estimate | Minimal expected loss |
|---|---|---|---|
| Quadratic | $(a - f)^2$ | posterior mean | posterior variance |
| Absolute | $\lvert a - f\rvert$ | posterior median | mean absolute deviation from the median |
| Pinball, level $\tau$ | $\ell_\tau(f, a) = \tau\,(f - a)_+ + (1 - \tau)\,(a - f)_+$ | posterior $\tau$ quantile: $P(a^\ast) = \tau$ | — |

*Derivation.* **Quadratic.** With $m = \mathbb E[F \mid y]$, $\mathbb E[(a - F)^2 \mid y] = \mathbb E[(F - m)^2 \mid y] + 2(m - a)\,\mathbb E[F - m \mid y] + (m - a)^2 = \mathbb V[F \mid y] + (m - a)^2$, since the middle term vanishes. The minimum is at $a = m$ and equals the variance.

**Pinball.** For any $f$, $(f - a)_+ = \int_a^\infty \mathbb 1\{f > t\}\,dt$ and $(a - f)_+ = \int_{-\infty}^a \mathbb 1\{f \le t\}\,dt$. Taking the posterior expectation inside the integrals,

$$L(a) = \mathbb E[\ell_\tau(F, a) \mid y] = \tau\int_a^\infty\big(1 - P(t)\big)\,dt + (1 - \tau)\int_{-\infty}^a P(t)\,dt .$$

Where $P$ is continuous, $L'(a) = -\tau\big(1 - P(a)\big) + (1 - \tau)P(a) = P(a) - \tau$. Since $P$ is non-decreasing, $L'$ is non-decreasing: $L$ is convex, it falls while $P(a) < \tau$ and rises once $P(a) > \tau$. The minimum is where $P(a^\ast) = \tau$. No density was used. If $P$ jumps across $\tau$ the minimiser is the point of the jump; if $P$ is flat at the value $\tau$, every point of the flat stretch is a minimiser. **Absolute.** $\lvert a - f\rvert = 2\,\ell_{1/2}(f, a)$, so the minimiser is the $\tfrac12$ quantile. $\qquad\blacksquare$

**Reading it.**

- The pinball loss charges $\tau$ per unit of underestimate and $1 - \tau$ per unit of overestimate. The quantile to report follows from the ratio of the two unit costs: if an underestimate is nine times as costly as an overestimate, $\tau = 0.9$.
- A loss that charges the same for every error beyond a small window, however large, is minimised by the **mode**. A retrieval that maximises the likelihood reports this estimate when the prior is flat.
- For a symmetric unimodal posterior mean, median and mode coincide, which is why the question is often not asked. It matters for a skewed posterior, such as that of a small $F$ that cannot be negative (section 9).
- The interval score of Week 1.11 is $\tfrac2\alpha\big[\ell_{\alpha/2}(y, l) + \ell_{1-\alpha/2}(y, u)\big]$: two pinball losses. That is why it is minimised by the quantiles at $\alpha/2$ and $1 - \alpha/2$ (problem C1).

> **Why?** A colleague reports the posterior mean for every pixel "because it is unbiased and has the smallest error". Both halves of that sentence need a qualification. Supply them.

## 4. Result 3: when to abstain

Add one action to the set: "no value". It costs a fixed amount $c$, in the units of the loss.

**Claim.** (a) *Estimate or abstain.* With quadratic loss for a reported value, report the posterior mean if $\mathbb V[F \mid y] \le c$, and abstain otherwise. (b) *Classify or abstain.* For a yes-or-no question with $p = P(\text{yes} \mid y)$, a wrong answer costing 1 and abstention costing $c$: give the more probable answer if $\min(p, 1 - p) \le c$, and abstain otherwise. For $c \ge \tfrac12$ abstention is never chosen.

*Derivation.* By Result 1, compare posterior expected losses. (a) The best report costs $\mathbb V[F \mid y]$ by Result 2; abstaining costs $c$. (b) "Yes" costs $1 - p$, "no" costs $p$, abstaining costs $c$; choose the smallest of the three, and $\min(p, 1 - p) \le \tfrac12$. $\qquad\blacksquare$

The threshold on the uncertainty is not a free tuning parameter: it is the price of an empty pixel. The rule is a function of the *stated* posterior. If the stated standard deviation is half the true one, the rule reports pixels it should withhold, and nothing in its output shows it (lab A2). Unequal costs for the two kinds of wrong answer move the boundaries (problem P3).

## 5. Result 4: Bayes and minimax

Without a prior, rules are compared through their risk functions $R(\theta, \delta)$, and two risk functions usually cross. Two ways to reduce a function to a number: average it over a prior (Bayes), or take its largest value. A rule is **minimax** if it minimises $\sup_\theta R(\theta, \delta)$.

**Claim.** If $\delta_\pi$ is a Bayes rule for a prior $\pi$ and its risk is constant in $\theta$, then $\delta_\pi$ is minimax.

*Derivation.* For any rule $\delta$: $\sup_\theta R(\theta, \delta) \ge \int R(\theta, \delta)\,\pi(\theta)\,d\theta = r(\pi, \delta) \ge r(\pi, \delta_\pi) = \sup_\theta R(\theta, \delta_\pi)$. The first step holds because a maximum is at least an average, the second because $\delta_\pi$ is Bayes, the third because a constant equals its average. $\qquad\blacksquare$

Such a prior is called **least favourable**: the minimax rule is then the Bayes rule for the prior an adversary would choose.

- A fraction $p$ estimated from $x$ successes in $n$ trials under quadratic loss: the estimate $(x + \sqrt n/2)/(n + \sqrt n)$ is Bayes for a $\mathrm{Beta}(\sqrt n/2, \sqrt n/2)$ prior and has the constant risk $1/\big(4(1 + \sqrt n)^2\big)$. For $n = 16$: $0.0100$, against a largest risk of $1/64 = 0.0156$ for $x/n$. But $x/n$ is the better estimate for $p < 0.2$ and $p > 0.8$ (problem P4).
- Minimax protects against the least favourable state whether or not it is plausible, and it depends entirely on the set of states allowed. If the brightness of a scene has no upper bound, every exposure saturates for some brightness, all exposures have the same worst case, and minimax has no preference (lab A3).
- Minimax and admissible are different properties. The sample mean of a normal vector is minimax in every dimension and inadmissible in three or more (Week 1.10; problem C2).

## 6. Result 5: the value of information

Before acting, one more observation $y$ can be bought. Let $\bar\ell_0 = \min_a \mathbb E[\ell(\theta, a)]$ be the expected loss of acting now. Define the expected value of sample information and of perfect information:

$$\mathrm{EVSI} = \bar\ell_0 - \mathbb E_y\big[\min_a \mathbb E[\ell(\theta, a) \mid y]\big], \qquad \mathrm{EVPI} = \bar\ell_0 - \mathbb E_\theta\big[\min_a \ell(\theta, a)\big] .$$

**Claim.** $0 \le \mathrm{EVSI} \le \mathrm{EVPI}$.

*Derivation.* For each fixed $a$, $\mathbb E_y\,\mathbb E[\ell(\theta, a) \mid y] = \mathbb E[\ell(\theta, a)]$. The mean of a minimum is at most the minimum of the means, so $\mathbb E_y[\min_a \mathbb E[\ell(\theta, a) \mid y]] \le \min_a \mathbb E_y\,\mathbb E[\ell(\theta, a) \mid y] = \bar\ell_0$: the lower bound. By the same inequality inside the posterior, $\min_a \mathbb E[\ell(\theta, a) \mid y] \ge \mathbb E[\min_a \ell(\theta, a) \mid y]$; averaging over $y$ gives the upper bound. $\qquad\blacksquare$

- Equality on the left holds when the same action is optimal for every $y$. **Information has value only through the decisions it can change.** An unbiased measurement that cannot move the posterior across a decision boundary is worth nothing.
- Two actions and a binary state (a line is bad with probability $p$; accepting a bad line costs $c_\text{bad}$, flying again costs $c_\text{fly} < c_\text{bad}$): $\mathrm{EVPI}(p) = \min(p\,c_\text{bad},\ c_\text{fly}) - p\,c_\text{fly}$. It is zero at $p = 0$ and $p = 1$ and largest where the two actions tie, at $p^\ast = c_\text{fly}/c_\text{bad}$.
- The value is in the units of the loss, so it can be compared with the price of the observation.

## 7. Result 6: CVaR as a minimisation

The expected loss is the right criterion if the same decision is taken many times and the losses add. A campaign with three flight days does not average. For a loss $X$ with distribution function $P_X$ and a level $\alpha \in (0, 1)$:

$$\mathrm{VaR}_\alpha(X) = q_\alpha = \inf\{c : P_X(c) \ge \alpha\}, \qquad \mathrm{CVaR}_\alpha(X) = \frac{1}{1 - \alpha}\int_\alpha^1 q_u\,du .$$

The value-at-risk is the $\alpha$ quantile of the loss. The conditional value-at-risk is the mean of the worst $1 - \alpha$ share of outcomes; for a continuous distribution it is $\mathbb E[X \mid X \ge q_\alpha]$.

**Assumptions.** **R1** $\mathbb E\lvert X\rvert < \infty$. **Claim (Rockafellar–Uryasev).**

$$\mathrm{CVaR}_\alpha(X) = \min_c\ g(c), \qquad g(c) = c + \frac{\mathbb E[(X - c)_+]}{1 - \alpha},$$

and $c = \mathrm{VaR}_\alpha(X)$ is a minimiser.

*Derivation.* *Step 1: the objective is a pinball loss.* Since $(c - x)_+ = (x - c)_+ - (x - c)$,

$$\ell_\alpha(x, c) = \alpha\,(x - c)_+ + (1 - \alpha)\,(c - x)_+ = (x - c)_+ - (1 - \alpha)(x - c) .$$

Taking expectations and dividing by $1 - \alpha$: $g(c) = \mathbb E[X] + \mathbb E[\ell_\alpha(X, c)]/(1 - \alpha)$. *Step 2: the minimiser.* $g$ differs from the expected pinball loss by a constant and a positive factor. By Result 2 it is convex with $g'(c) = \big(P_X(c) - \alpha\big)/(1 - \alpha)$, and it is minimised at the $\alpha$ quantile.

*Step 3: the value.* If $U$ is uniform on $(0, 1)$, $q_U$ has the distribution of $X$. The quantile function is non-decreasing, so $q_u - q_\alpha$ is non-negative for $u \ge \alpha$ and non-positive for $u < \alpha$, and

$$\mathbb E[(X - q_\alpha)_+] = \int_0^1 (q_u - q_\alpha)_+\,du = \int_\alpha^1 q_u\,du - (1 - \alpha)\,q_\alpha .$$

Hence $g(q_\alpha) = q_\alpha + \frac{1}{1 - \alpha}\int_\alpha^1 q_u\,du - q_\alpha = \mathrm{CVaR}_\alpha(X)$. $\qquad\blacksquare$

**Reading it.**

- *One optimisation instead of two.* If the loss $\ell(t, b)$ depends on a setting $t$ and a random $b$, then $\min_t \mathrm{CVaR}_\alpha = \min_{t, c}\big\{c + \mathbb E[(\ell(t, b) - c)_+]/(1 - \alpha)\big\}$: the tail never has to be located before it is averaged, and the expectation can be a sample mean. If $\ell$ is convex in $t$ the joint problem is convex. A loss that jumps at saturation is not convex in $t$; the identity still holds, the guarantee of a single minimum does not.
- $\mathrm{CVaR}_\alpha - \mathbb E[X]$ is the minimal expected pinball loss divided by $1 - \alpha$. $\mathrm{CVaR}_0$ is the mean; as $\alpha \to 1$, CVaR tends to the worst case. The level $\alpha$ is a stated preference, like the loss.
- For $X \sim \mathcal N(\mu, \sigma^2)$ with $z_\alpha = \Phi^{-1}(\alpha)$: $\mathrm{CVaR}_\alpha = \mu + \sigma\,\phi(z_\alpha)/(1 - \alpha)$. At $\alpha = 0.9$: $\mu + 1.755\,\sigma$, against $\mathrm{VaR}_{0.9} = \mu + 1.282\,\sigma$.

**Coherence.** A risk measure $\mathcal R$ is **coherent** if it is monotone ($X \le Y$ implies $\mathcal R(X) \le \mathcal R(Y)$), translation-equivariant ($\mathcal R(X + k) = \mathcal R(X) + k$), positively homogeneous ($\mathcal R(\lambda X) = \lambda\mathcal R(X)$ for $\lambda > 0$) and **subadditive** ($\mathcal R(X + Y) \le \mathcal R(X) + \mathcal R(Y)$: combining two exposures cannot create risk). **Claim.** CVaR is coherent. VaR is not subadditive.

*Derivation.* Let $c_X$, $c_Y$ minimise $g_X$, $g_Y$. Since $(x + y - c_X - c_Y)_+ \le (x - c_X)_+ + (y - c_Y)_+$, $\mathrm{CVaR}_\alpha(X + Y) \le g_{X+Y}(c_X + c_Y) \le g_X(c_X) + g_Y(c_Y)$. The other three properties follow by substituting $c + k$ or $\lambda c$ for $c$ in $g$, and from the monotonicity of $(x - c)_+$ in $x$. Counterexample for VaR: two flight lines are each lost (loss 1, otherwise 0) with probability 0.04, independently. Each has $\mathrm{VaR}_{0.95} = 0$. The sum is positive with probability $1 - 0.96^2 = 0.0784 > 0.05$, so $\mathrm{VaR}_{0.95}$ of the sum is 1. The CVaR values are 0.8 each and 1.032 for the sum. $\qquad\blacksquare$

> **Why?** $\mathrm{CVaR}_\alpha(X)$ is never smaller than $\mathrm{VaR}_\alpha(X)$ and never smaller than $\mathbb E[X]$. Obtain both from the function $g$, without computing any tail integral.

## 8. Result 7: sequential choices as a Markov decision process

When a decision changes the situation in which the next one is taken, the unit of analysis is the **policy**. A Markov decision process has states $s$, actions $a$, transition probabilities $P(s' \mid s, a)$, rewards $r(s, a)$ and a discount factor $\gamma \in [0, 1)$. The value of a policy is the expected sum of rewards discounted by $\gamma^t$ at step $t$. The optimal value satisfies the **Bellman equation**

$$V^\ast(s) = \max_a\Big[r(s, a) + \gamma\sum_{s'}P(s' \mid s, a)\,V^\ast(s')\Big] = (TV^\ast)(s) .$$

**Assumptions.** **M1** The state is observed and contains all that matters for the future (the Markov property). **M2** Rewards are bounded and $\gamma < 1$.

**Claim.** $T$ is a contraction with modulus $\gamma$ in the maximum norm. Hence $V^\ast$ is the unique solution, and value iteration $V_{n+1} = TV_n$ converges to it from any start with $\lVert V_n - V^\ast\rVert_\infty \le \gamma^n\lVert V_0 - V^\ast\rVert_\infty$.

*Derivation.* For any two functions $f$, $h$ of the action, $\lvert\max_a f(a) - \max_a h(a)\rvert \le \max_a\lvert f(a) - h(a)\rvert$. Therefore $\lvert(TV)(s) - (TW)(s)\rvert \le \max_a \gamma\sum_{s'}P(s' \mid s, a)\,\lvert V(s') - W(s')\rvert \le \gamma\,\lVert V - W\rVert_\infty$, because the transition probabilities sum to one. The rest is Banach's fixed-point theorem. $\qquad\blacksquare$

- The action that attains the maximum in the Bellman equation is an optimal policy, and it depends on the state only.
- Started from $V_0 = 0$, the $n$-th iterate is the optimal value with $n$ steps to go. With one step left an investment (a return to the reference panel) cannot pay back; the stationary policy appears a few steps from the end.
- A discount factor has a physical reading here: if the flight ends after each minute with probability $1 - \gamma$, the expected undiscounted sum of rewards is the discounted sum.
- The value of a fixed policy solves a linear system, $V = r_\pi + \gamma P_\pi V$. For "fly one line, revisit the reference, repeat" with a line worth $r_0$ and a revisit costing $c$: $V(0) = (r_0 - \gamma c)/(1 - \gamma^2)$.
- If the state is not observed (the drift rate of the atmosphere is learned from the looks), the state of the decision problem is the belief about it: a partially observable process. The value of information of section 6 is then inside the value function.

## 9. Worked example

All costs are illustrative; the models are the teaching models of the course.

**A shaded pixel.** The retrieval gives $0.5 \pm 1.0$ and $F \ge 0$. With a flat prior on $F \ge 0$ the posterior is $\mathcal N(0.5, 1)$ truncated at zero; a share $\Phi(0.5) = 0.691$ of the untruncated normal survives.

| Report | Value | Computation |
|---|---|---|
| Mode | 0.500 | maximum of the density |
| Lower quartile | 0.453 | $0.5 + \Phi^{-1}(0.309 + 0.25 \times 0.691)$ |
| Median | 0.897 | $0.5 + \Phi^{-1}(0.309 + 0.5 \times 0.691)$ |
| Mean | 1.009 | $0.5 + \phi(0.5)/\Phi(0.5) = 0.5 + 0.352/0.691$ |
| 0.9 quantile | 1.982 | $0.5 + \Phi^{-1}(0.309 + 0.9 \times 0.691)$ |

The posterior standard deviation is 0.697. The five reports differ by more than two posterior standard deviations end to end; none is wrong, and each answers a different loss.

**Accept a line or fly it again.** After 1.5 minutes without a look at the reference, the relative error of the band depth is $\theta \sim \mathcal N(0.1305, 0.045^2)$ in per cent (drift $0.087 \pm 0.03$ per cent per minute; the spread is assumed). The line is bad if $\lvert\theta\rvert > 0.147$, which is 10 % of $F$ (Week 1.7). $P(\text{bad}) = 1 - \Phi(0.367) = 0.357$. Accepting a bad line costs 20 minutes, flying again costs 5. Accepting costs $0.357 \times 20 = 7.1$ minutes in expectation: fly again. $\mathrm{EVPI} = 5 - 0.357 \times 5 = 3.2$ minutes, so a look at the panel that takes one minute is worth considering; the lab finds 2.2 minutes for a panel of 768 pixel-frames.

**Abstain.** An empty pixel is priced at $c = 0.09$ (an error of 0.3, 20 % of $F$). Report if the posterior standard deviation is below 0.3. With the prior $\mathcal N(1.5, 0.5^2)$ across pixels, that is a noise level below $s = 0.375$.

**An exposure time.** Continuum camera, default scene: 46 287 DN above dark at 2 ms, full well reached at 2.83 ms. Brightness on the day: $b$ times the default with $\ln b \sim \mathcal N(0, 0.15^2)$ (assumed). Loss: the variance of $F$ per pixel-frame (0.405 at 2 ms and $b = 1$, $u(F) = 0.636$), or 2.25 if the continuum camera saturates. The expected loss is smallest at 2.03 ms (saturation on 1.4 % of days, expected loss 0.426, $\mathrm{CVaR}_{0.9} = 0.746$); $\mathrm{CVaR}_{0.9}$ is smallest at 1.82 ms (0.2 %, 0.452, 0.605). The shorter exposure costs 6 % in expected loss and lowers the mean of the worst tenth of days by 19 %.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| The loss is known | The decision is arbitrary to the same degree. State the costs, and report how far they can move before the action changes |
| The posterior is calibrated | Abstention, acceptance and the value of information all inherit the error, silently (lab A2; Week 1.11 supplies the checks) |
| Finite mean or variance (Q1, R1) | Mean and CVaR do not exist; quantile-based reports and VaR still do |
| A prior is available | Minimax, which needs a bounded set of states to say anything; or a range of priors |
| The loss is convex in the setting | The joint minimisation over $(t, c)$ can have several local minima |
| The state is observed (M1) | Partially observable process: plan on the belief |
| Many samples in the tail | A sample CVaR at level $\alpha$ rests on $(1 - \alpha)n$ samples, and is noisy and biased low for small $n$ |

## 11. Common misconceptions

1. *"The posterior mean is the best estimate."* For quadratic loss. For a user who acts on a threshold with unequal costs, it is a quantile.
2. *"Decision theory tells me what to do."* It tells what follows from a loss. The loss is an input and belongs in the report.
3. *"An unbiased measurement is always worth taking."* It is worth what it changes in the decision, minus its price.
4. *"Minimax is the safe choice."* It is typically the Bayes rule for a least favourable prior, which can be a prior nobody holds, and it depends on where the set of states was cut off.
5. *"The 95 % value-at-risk says how bad the bad days are."* It says where they begin. CVaR says how bad they are on average and, unlike VaR, never penalises spreading a risk.
6. *"Leaving out uncertain pixels makes the map more reliable."* Only if the uncertainties are calibrated. Selecting on a noisy uncertainty estimate keeps the pixels whose uncertainty was underestimated (lab Part B).

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Bayes rule | minimise $\bar\ell(a \mid y)$ for the observed $y$ | a loss and a posterior |
| Point estimates | quadratic: mean; absolute: median; pinball: $\tau$ quantile | finite mean (variance) |
| Abstention | report if $\mathbb V[F \mid y] \le c$; answer if $\min(p, 1 - p) \le c$ | calibrated posterior |
| Minimax | a Bayes rule with constant risk is minimax | a bounded set of states, to be useful |
| Value of information | $0 \le \mathrm{EVSI} \le \mathrm{EVPI}$; zero if no outcome changes the action | same loss before and after |
| CVaR | $\min_c\{c + \mathbb E[(X - c)_+]/(1 - \alpha)\}$, minimiser $\mathrm{VaR}_\alpha$; coherent | finite mean |
| Bellman | $V^\ast = TV^\ast$, $T$ a $\gamma$-contraction | observed Markov state, $\gamma < 1$ |

- Loss, risk, Bayes rules and Bayes estimators: Berger, *Statistical Decision Theory and Bayesian Analysis*, chapters 1, 2 and 4. Minimax rules, least favourable priors and the binomial example: Berger, chapter 5; Lehmann & Casella, *Theory of Point Estimation*, chapter 5.
- Quantiles as minimisers of the pinball loss: Koenker & Bassett, "Regression quantiles", Econometrica 46 (1978). Abstention: Chow, "On optimum recognition error and reject tradeoff", IEEE Transactions on Information Theory 16 (1970).
- Value of information: Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making*, chapter 6; Raiffa & Schlaifer, *Applied Statistical Decision Theory* (1961). Markov decision processes and value iteration: Kochenderfer, Wheeler & Wray, chapter 7.
- CVaR: Rockafellar & Uryasev, "Optimization of conditional value-at-risk", Journal of Risk 2 (2000); for distributions with atoms, Rockafellar & Uryasev, Journal of Banking & Finance 26 (2002). Coherence: Artzner, Delbaen, Eber & Heath, "Coherent measures of risk", Mathematical Finance 9 (1999).
- Numbers of this week: `tests/test_solutions.py` in this folder.
