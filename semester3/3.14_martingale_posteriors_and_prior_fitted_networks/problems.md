# Problems — Week 3.14

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.14`. **The budget is 1 h, derivation included: do the core, P1–P3.** P2 is the derivation of the week (about 25 minutes); P1 and P3 take about 15 minutes each. P4–P6 and section C are optional practice, about 10 minutes each; take them in later weeks as spaced repetition.

All values are illustrative.

---

## Section A — this week

### P1. Four plots (completion) — core

Retrieved values $y = 1.0, 1.4, 1.6, 2.4$. New values are drawn with the empirical predictive.

(a) Complete: the probability that the next three draws copy the plots 4, 4, 1 in this order is $\tfrac14 \times \underline{\quad} \times \underline{\quad} = \underline{\quad}$. The formula $(n-1)!\prod_jt_j!/(n+T-1)!$ gives $\underline{\quad}/\underline{\quad}$. For the order 4, 1, 4 the probability is $\underline{\quad}$.
(b) Complete: in the limit each weight has mean $\underline{\quad}$ and standard deviation $\underline{\quad}$; the weight of plot 4 has the distribution Beta$(\underline{\quad}, \underline{\quad})$ and exceeds ½ with probability $\underline{\quad}$.
(c) Complete: $s_n = \underline{\quad}$. Sd of the mean: $\underline{\quad}$ in the limit, $\underline{\quad}$ when the population is stopped at $N = 8$, $\underline{\quad}$ for the ordinary bootstrap.

### P2. From the urn to the Dirichlet distribution (goal and hint) — core

(a) Derive that the shares of the observed values under predictive resampling with the empirical predictive converge to Dirichlet$(1, \dots, 1)$ weights.
(b) Derive the variance of the resulting posterior of the mean.
(c) Show that the empirical predictive satisfies the martingale condition.

*Hint.* Write down the probability of a sequence of copied indices, recognise it as an integral over the simplex, and use the law of large numbers on the other side of the equality.

### P3. The gap of a trained network (bare) — core

(a) Prove that the expected log loss of a network, averaged over datasets from a prior, exceeds that of the posterior predictive by an expected KL divergence. State where the prior enters.
(b) On one dataset the exact predictive is $\mathcal N(m, s^2)$ and the network returns mean $m + 0.15\,s$ and sd $1.08\,s$. Compute the divergence.
(c) The average gap is 0.020 nats. Bound the average difference between the network's coverage and that of the exact predictive, for intervals of your choice.

### P4. Drift (bare) — optional

The next value is drawn from $\mathcal N(\bar y_i, \kappa^2\hat\sigma_i^2)$, with $\hat\sigma_i^2$ the running variance with divisor $i$.

(a) Derive $\mathbb E[\hat\sigma_{i+1}^2 \mid y_{1:i}]$.
(b) For $\kappa = 1$ find the product from $n$ to $N$ and its limit. Evaluate for $n = 10$.
(c) Which $\kappa_i$ makes the running variance a martingale?
(d) A colleague uses $\kappa = 0.9$. By what factor does the reported variance change when $N$ is raised from 1000 to 100 000?

### P5. A rule without a likelihood (bare) — optional

Let $P_i$ also denote the distribution function of a continuous predictive, $\alpha_i \in [0, 1]$, $0 < \rho < 1$ and

$$P_{i+1}(y) = (1 - \alpha_i)\,P_i(y) + \alpha_i\,H_\rho\big(P_i(y),\ P_i(y_{i+1})\big), \qquad H_\rho(u, v) = \Phi\Big(\frac{\Phi^{-1}(u) - \rho\,\Phi^{-1}(v)}{\sqrt{1 - \rho^2}}\Big) .$$

(a) What is the distribution of $v = P_i(y_{i+1})$ when $y_{i+1}$ is drawn from $P_i$?
(b) Show $\int_0^1H_\rho(u, v)\,dv = u$, and conclude that the rule is a martingale.
(c) What does the rule become for $\rho \to 1$ and $\alpha_i = 1/(i + 1)$?

### P6. The noise the prior never saw (bare) — optional

(a) The training prior has a known noise of 0.3; your task has 0.6. The context has determined the function. What do the 90 % intervals cover?
(b) The prior is changed: noise 0.3 or 0.6 with equal probability. The function is known and 40 residuals with true noise 0.6 are in the context. Compute the expected log odds in favour of 0.6.
(c) Two per cent of the training tasks are like yours, and the average gap over all training tasks is 0.020 nats. What is the largest average gap compatible with this on tasks like yours? What do you conclude?

---

## Section C — cumulative (unlabelled)

### C1.

The retrieved fluorescence of 25 plots has $s_n = 0.53$. All were measured in one flight with the two cameras, whose relative gain is known to 0.10 %. Reflectance and light are those of the default scene. State the uncertainty of the mean fluorescence of the population of plots, and say which part a bootstrap of any kind can see.

### C2.

You have 40 plots and a pretrained tabular model. You keep 20 as context and use 20 for split conformal prediction at 90 %. Which residual sets the interval, what is the exact marginal coverage for continuous scores, and how much does the coverage vary from one calibration set to the next? Could you ask for 99 %?

### C3.

A network is trained on synthetic calibrations in which the gain of the camera is drawn from $\mathcal N(300, 0.5^2)$. Each calibration on its own determines the gain to 0.447, and the network reproduces the exact posterior. Your camera has a gain of 301. What is the coverage of its 95 % interval for cameras like those in the training set, and for yours over repeated calibrations?
