# Week 3.14 — Martingale posteriors and prior-fitted networks

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $y_{1:n}$ the observed values; $P_i$ the predictive distribution of $y_{i+1}$ given $y_{1:i}$; $N$ the size of a completed population, $T = N - n$ the number of values drawn; $w_j$ the weight of the $j$-th observed value; $s_n^2 = \tfrac1n\sum(y_i - \bar y)^2$ (divisor $n$); $\mathcal D$ a dataset of pairs $(x_i, y_i)$; $\Pi$ a prior over data-generating processes $\varphi$; $p(y_\ast \mid x_\ast, \mathcal D)$ its posterior predictive; $q$ the predictive of a network.

## 1. The problem

Bayesian inference as set up in Week 1.9 goes from prior and likelihood to posterior, and from there to the predictive. This week reverses the direction twice. First: if a rule for predicting the next observation is given, and nothing else, a posterior for any quantity of interest follows by completing the population with predictions. Second: a network that is trained to predict the next observation on datasets drawn from a prior becomes an approximation of that prior's posterior predictive, and then needs no fitting for a new dataset. Tabular foundation models are built on the second idea. The questions for the user are the same in both cases: what was assumed, and where does the statement stop being valid?

**TabPFN itself was not run for this week.** Its weights could not be downloaded where the lab was written. The lab trains two small networks by the same principle, on priors whose exact predictive is known. Statements about them are not statements about TabPFN. An untested snippet for your own machine is in lab part C3.

## 2. Inference from predictions alone

If the whole population $y_1, y_2, \dots$ were observed, a quantity such as its mean would be known. Uncertainty about it is uncertainty about the values that are missing. **Predictive resampling** makes this operational:

1. draw $y_{n+1} \sim P_n$, then $y_{n+2} \sim P_{n+1}$, where $P_{n+1}$ is the predictive updated with the drawn value, and so on to $y_N$;
2. compute the quantity of interest $\theta(y_{1:N})$;
3. repeat. The distribution of $\theta(y_{1:N})$ over repetitions, for $N \to \infty$, is the **martingale posterior** (Fong, Holmes and Walker).

The input is the sequence of rules $P_n, P_{n+1}, \dots$. A prior with a likelihood is one way to produce such rules. Section 3 uses the simplest rule without either, section 4 shows that the conjugate rule gives back the ordinary posterior, and section 5 states which rules are admissible.

## 3. Result 1: the empirical predictive gives the Bayesian bootstrap

**Assumptions.** **U1** $y_1, \dots, y_n$ are distinct (otherwise label them by index). **U2** $P_i$ is the empirical distribution of $y_{1:i}$, original and drawn values alike: $y_{i+1}$ copies a uniformly chosen earlier entry.

**Claim.** (a) The shares of the $n$ observed values in $y_{1:N}$ converge almost surely as $N \to \infty$ to weights $(w_1, \dots, w_n) \sim \text{Dirichlet}(1, \dots, 1)$. (b) The martingale posterior of the mean is the distribution of $\sum_j w_jy_j$, with mean $\bar y$ and variance $s_n^2/(n + 1)$. (c) Stopped at $N$, the variance is $\dfrac{s_n^2}{n + 1}\cdot\dfrac{N - n}{N}$.

*Derivation.*

*Step 1: probability of a sequence.* Let $J_1, \dots, J_T$ be the indices copied. Before a draw at population size $i$, value $j$ is present $1 + (\text{copies so far})$ times, and is drawn with that number divided by $i$. For a sequence in which $j$ occurs $t_j$ times, $\sum_jt_j = T$, the numerators contributed by $j$ are $1, 2, \dots, t_j$ in whatever order the draws come, and the denominators are $n, n + 1, \dots, n + T - 1$:

$$P(J_1, \dots, J_T) = \frac{\prod_jt_j!}{n(n+1)\cdots(n+T-1)} = \frac{(n-1)!\,\prod_jt_j!}{(n+T-1)!} .$$

It depends on the counts only: the sequence is exchangeable.

*Step 2: the same law from random weights.* The Dirichlet$(1, \dots, 1)$ density on the simplex is the constant $(n-1)!$, and the Dirichlet integral is $\int\prod_jw_j^{t_j}\,d\mathbf w = \prod_jt_j!/(n + T - 1)!$. Therefore

$$P(J_1, \dots, J_T) = \int\Big(\prod_jw_j^{t_j}\Big)(n-1)!\,d\mathbf w .$$

The right-hand side is the probability of the sequence when $\mathbf w$ is drawn once from Dirichlet$(1, \dots, 1)$ and the indices are then independent with $P(J = j) = w_j$. The two constructions agree for every $T$, hence as laws of the infinite sequence.

*Step 3: the limit.* In the second construction the share of $j$ is $(1 + t_j)/(n + T)$, which converges to $w_j$ almost surely by the strong law of large numbers given $\mathbf w$. Convergence and the law of the limit are properties of the law of the sequence, so they hold for the urn. This is (a).

*Step 4: moments.* For Dirichlet$(1, \dots, 1)$, $\mathbb E w_j = 1/n$ and $\mathrm{Cov}(w_j, w_k) = \big(\delta_{jk}/n - 1/n^2\big)/(n + 1)$. Hence $\mathbb V\big[\sum w_jy_j\big] = s_n^2/(n + 1)$. For (c), the running mean is $\big(n\bar y + \sum_t y_{J_t}\big)/N$. Given $\mathbf w$, the $T$ draws are independent with variance $V_w$, and $\mathbb E V_w = s_n^2 - s_n^2/(n+1) = s_n^2\,n/(n + 1)$. By the law of total variance the variance of the running mean is $\big[T\,s_n^2\tfrac{n}{n+1} + T^2\tfrac{s_n^2}{n+1}\big]/N^2 = \tfrac{s_n^2}{n+1}\cdot\tfrac{T(n + T)}{N^2}$, which is (c). $\qquad\blacksquare$

**Reading it.**

- Drawing Dirichlet weights directly is Rubin's **Bayesian bootstrap**. The urn is never needed in practice; it shows what the weights mean.
- The ordinary bootstrap (Week 1.3) draws the weights from Multinomial$(n; 1/n)/n$ and has variance $s_n^2/n$. The two differ by the factor $n/(n+1)$ in variance, and both fall short of $s^2/n$ with the unbiased $s^2$: the sd of the Bayesian bootstrap is $\sqrt{(n-1)/(n+1)}$ of $s/\sqrt n$.
- Half of the variance is created by the first $n$ draws, and the rest decays as $n/N$. This gives the truncation error for a chosen $N$.
- The posterior is supported on the observed values. It carries what varied in the sample and nothing else. If 25 plot values of $F$ share one calibration error $\varepsilon_d$ of the two cameras, no resampling of plots reveals it: for the default scene, $103.61\,\varepsilon_d$ has to be added from the budget (Week 1.6).

> **Why?** The ordinary bootstrap draws $n$ values from the fixed $\hat F_n$; the urn draws infinitely many from a distribution that changes with every draw. Why does drawing infinitely many values from the *fixed* $\hat F_n$ give no uncertainty at all?

## 4. Result 2: the posterior predictive gives back the posterior

**Assumptions.** **M1** Given $\theta$, the $y_i$ are independent with density $p(y \mid \theta)$; $\theta \sim \pi$. **M2** $P_i$ is the posterior predictive, $p(y_{i+1} \mid y_{1:i}) = \int p(y_{i+1} \mid \theta)\,\pi(\theta \mid y_{1:i})\,d\theta$. **M3** There is a consistent estimator: $T_N(y_{1:N}) \to \theta$ almost surely when the data come from $p(\cdot \mid \theta)$.

**Claim.** Under predictive resampling from $y_{1:n}$, $T_N(y_{1:N})$ converges almost surely, and its limit has the distribution $\pi(\theta \mid y_{1:n})$ (for almost every $y_{1:n}$ under the model).

*Derivation.* The density of the drawn values is the product of the successive predictives. By the chain rule of probability and M1,

$$\prod_{i=n}^{N-1}p(y_{i+1} \mid y_{1:i}) = p(y_{n+1:N} \mid y_{1:n}) = \int\Big(\prod_{i=n+1}^Np(y_i \mid \theta)\Big)\pi(\theta \mid y_{1:n})\,d\theta .$$

The right-hand side is the density obtained by drawing one $\theta$ from the posterior and then independent values given $\theta$. The laws agree for every $N$. In the second construction $T_N \to \theta$ by M3, and $\theta$ has the posterior distribution. The same therefore holds in the first, where no $\theta$ was ever drawn. $\qquad\blacksquare$

**The normal case, step by step.** Known $\sigma$, posterior $\mathcal N(m_i, s_i^2)$ with $1/s_i^2 = 1/s_0^2 + i/\sigma^2$ (here $s_i^2$ is the posterior variance), predictive $\mathcal N(m_i, \sigma^2 + s_i^2)$. The update is $m_{i+1} = m_i + g_i(y_{i+1} - m_i)$ with $g_i = s_i^2/(s_i^2 + \sigma^2)$. The increments are independent, normal, of mean zero, and of variance

$$g_i^2(\sigma^2 + s_i^2) = \frac{s_i^4}{s_i^2 + \sigma^2} = s_i^2 - s_{i+1}^2 .$$

The sum telescopes: $m_N \sim \mathcal N(m_n,\ s_n^2 - s_N^2)$ given $y_{1:n}$, which tends to $\mathcal N(m_n, s_n^2)$. **The width of the posterior is the total of the revisions still to come.**

## 5. Which predictive rules are admissible

**The martingale condition.** For every set $A$ and every $i \ge n$, when $y_{i+1}$ is drawn from $P_i$,

$$\mathbb E\big[P_{i+1}(A) \mid y_{1:i}\big] = P_i(A) .$$

Averaged over what the next observation may be, the forecast does not change: no revision is foreseeable.

**Claim.** The condition secures (a) almost sure convergence of $P_i(A)$ to a limit $P_\infty(A)$; (b) $\mathbb E[P_\infty(A) \mid y_{1:n}] = P_n(A)$; (c) every future value $y_{n+k}$, $k \ge 1$, has the distribution $P_n$ given $y_{1:n}$.

*Derivation.* (a) $P_i(A)$ is a martingale with values in $[0, 1]$; bounded martingales converge almost surely and in mean (Doob). (b) The expectation is constant along the sequence and passes to the limit because the sequence is bounded. (c) $P(y_{n+k} \in A \mid y_{1:n}) = \mathbb E[P_{n+k-1}(A) \mid y_{1:n}] = P_n(A)$. $\qquad\blacksquare$

- Any Bayesian predictive satisfies it, by the tower rule: $P_i(A) = P(y_{i+2} \in A \mid y_{1:i}) = \mathbb E[P_{i+1}(A) \mid y_{1:i}]$.
- The empirical predictive satisfies it: $\mathbb E\big[(i\hat F_i(A) + \mathbf 1\{y_{i+1} \in A\})/(i + 1)\big] = \hat F_i(A)$.
- Property (c) is called *conditionally identically distributed*. It is weaker than exchangeability, so the family of rules is larger than the Bayesian one. Problem P5 gives the copula rule as an example.
- It does **not** secure that $P_n$ is a good forecast, that the intervals cover, or that a particular functional of $P_i$ converges. A bad rule can be a perfect martingale.

**Two rules that fail it.** *Plug-in mean:* $P_i = \mathcal N(\bar y_i, \sigma^2)$. Averaging $P_{i+1}$ over $y_{i+1}$ gives $\mathcal N\big(\bar y_i,\ \sigma^2(1 + (i+1)^{-2})\big) \ne P_i$. The running mean is nevertheless a martingale and converges with variance $\sigma^2\sum_{i \ge n}(i+1)^{-2} \approx \sigma^2/(n + \tfrac12)$, slightly too small. *Plug-in variance:* draw $y_{i+1} \sim \mathcal N(\bar y_i, \kappa^2\hat\sigma_i^2)$ with $\hat\sigma_i^2$ the running variance (divisor $i$). From $\hat\sigma_{i+1}^2 = \tfrac{i}{i+1}\big(\hat\sigma_i^2 + \tfrac{(y_{i+1} - \bar y_i)^2}{i+1}\big)$,

$$\mathbb E\big[\hat\sigma_{i+1}^2 \mid y_{1:i}\big] = \hat\sigma_i^2\,\frac{i}{i+1}\Big(1 + \frac{\kappa^2}{i+1}\Big) .$$

For $\kappa = 1$ the product telescopes to $n(N+1)/\big((n+1)N\big)$: a finite loss, $n/(n+1)$ in the limit. For $\kappa \ne 1$ the expected variance behaves as $N^{\kappa^2 - 1}$. With $\kappa = 0.8$ and $n = 10$ it has fallen to 0.417 at $N = 100$ and to 0.141 at $N = 2000$. A moderate error of a single forecast becomes an arbitrarily large one when the forecast is iterated, and the answer depends on where one stops.

## 6. Result 3: a network trained on a prior learns its posterior predictive

**Training.** Draw a process $\varphi \sim \Pi$, draw a dataset $\mathcal D = \{(x_i, y_i)\}_{i \le n}$ and a further pair $(x_\ast, y_\ast)$ from it, and minimise over networks $q$ the loss

$$\mathcal L(q) = \mathbb E\big[-\log q(y_\ast \mid x_\ast, \mathcal D)\big] .$$

The dataset is an *input* of the network. Each training step uses fresh datasets; at test time a new dataset is passed through once. Such a network is a **prior-data fitted network** (PFN; Müller et al.).

**Assumptions.** **P1** Given $\varphi$, the outcomes are independent of each other given their inputs, and the inputs do not depend on $\varphi$. **P2** Under the joint distribution of $(\mathcal D, x_\ast, y_\ast)$ the exact predictive has finite expected log density.

**Claim.** With $p(y_\ast \mid x_\ast, \mathcal D) = \int p(y_\ast \mid x_\ast, \varphi)\,\Pi(d\varphi \mid \mathcal D)$,

$$\mathcal L(q) - \mathcal L(p) = \mathbb E_{x_\ast, \mathcal D}\Big[\mathrm{KL}\big(p(\cdot \mid x_\ast, \mathcal D)\,\big\|\,q(\cdot \mid x_\ast, \mathcal D)\big)\Big] \ge 0,$$

with equality if and only if $q = p$ for almost every $(x_\ast, \mathcal D)$ under the prior.

*Derivation.* Condition on $(x_\ast, \mathcal D)$. Under the training distribution, $y_\ast$ then has the density $\int p(y_\ast \mid x_\ast, \varphi, \mathcal D)\,\Pi(d\varphi \mid x_\ast, \mathcal D)$. By P1 the first factor does not depend on $\mathcal D$ and the second not on $x_\ast$, so this is $p(y_\ast \mid x_\ast, \mathcal D)$. Therefore

$$\mathcal L(q) - \mathcal L(p) = \mathbb E_{x_\ast, \mathcal D}\,\mathbb E_{y_\ast \sim p(\cdot \mid x_\ast, \mathcal D)}\Big[\log\frac{p(y_\ast \mid x_\ast, \mathcal D)}{q(y_\ast \mid x_\ast, \mathcal D)}\Big],$$

and the inner expectation is the KL divergence, non-negative and zero only for equal densities (Week 1.11). $\qquad\blacksquare$

**The ideal case and the gap.** If training drives $\mathcal L(q_t)$ to its infimum over a class that contains $p$ (enough capacity, unlimited fresh datasets, successful optimisation), the expected KL divergence tends to zero, and by Pinsker's inequality the expected total variation distance is at most $\sqrt{\mathbb E\,\mathrm{KL}/2}$. None of the three conditions is guaranteed. With a restricted output family the best network is the KL projection of $p$: for a Gaussian output, the **mean and variance of the posterior predictive**, since $\mathbb E_p[-\log\mathcal N(y; \mu, v^2)] = \tfrac12\log 2\pi v^2 + \big(s^2 + (m - \mu)^2\big)/2v^2$ is minimal at $\mu = m$, $v = s$.

**What it means.**

- No posterior is computed, no parameter is sampled, and no step of training refers to the exact answer. Conditioning is done by attention over the context: this is *in-context learning* with a definite target. Whether in-context learning in large language models has a comparable reading is a separate and open question.
- The bound is an average over the training prior. It says nothing about one dataset, and nothing about datasets the prior hardly ever produces.
- The exact $p$ covers on average over the prior (Week 1.9), for every $n$. For a fixed process it has no such guarantee. The network inherits both, blurred by its gap.
- The exact predictives for all $n$ come from one joint distribution, so they satisfy the martingale condition. A trained network satisfies it only approximately, even though its output is invariant to the order of the context.

> **Why?** The network is trained on outcomes $y_\ast$, never on functions or parameters. How can its predictive standard deviation nevertheless shrink correctly as the context grows?

## 7. When the task is not a draw from the prior

Let the datasets of interest come from a prior $\Pi'$ with exact predictive $p'$. Inserting $p$ into the logarithm of $p'/q$,

$$\underbrace{\mathbb E_{\Pi'}\log\frac{p'}{q}}_{\text{excess log score}} = \underbrace{\mathbb E_{\Pi'}\,\mathrm{KL}(p'\,\|\,p)}_{\text{wrong prior}} + \underbrace{\mathbb E_{\Pi'}\log\frac{p}{q}}_{\text{imperfect network}} .$$

The first term remains with a perfect network. If noise $\sigma'$ is presented to a prior with known noise $\sigma$, and the context has determined the function, 90 % intervals cover $2\Phi(1.645\,\sigma/\sigma') - 1$: 0.59 for $\sigma' = 2\sigma$. More context does not help, because the prior has no doubt about $\sigma$: this is the misspecification of Week 1.9. The second term is also not controlled by the training loss. If the density ratio of $\Pi'$ to $\Pi$ for $(x_\ast, \mathcal D)$ is at most $C$, the expected KL of $q$ from $p$ under $\Pi'$ is at most $C$ times the training gap; for rare tasks $C$ is large and the bound is empty.

**What the lab found** (synthetic tasks, 90 % intervals, 40 plots; section C1). The narrow network was trained on a GP prior with fixed length scale 1.5 and noise 0.3, the broad one on a range of both.

| Method | smooth: coverage, interval score | noisy reference | sharp step |
|---|---|---|---|
| narrow network | 0.905, 0.60 | 0.510, 4.09 | 0.862, 0.89 |
| exact predictive of the narrow prior | 0.877, 0.60 | 0.462, 4.45 | 0.829, 0.92 |
| broad network | 0.929, 0.65 | 0.888, 2.40 | 0.948, 0.95 |
| GP, fitted hyperparameters | 0.882, 0.58 | 0.860, 2.40 | 0.879, 0.91 |
| split conformal around a GP | 0.901, 0.68 | 0.886, 2.62 | 0.898, 1.07 |
| split conformal around the narrow network | 0.899, 0.69 | 0.896, 2.59 | 0.906, 1.02 |

Three readings. The exact row fails where the narrow network fails, so the failure belongs to the prior. Widening the prior repairs the noisy task at a cost of about 8 % in interval score on the smooth one, part of which is the broad network's larger training gap. Split conformal stays within 0.02 of its nominal $19/21 = 0.905$ in all three tasks, for a new plot drawn like the calibration plots, and pays with half of the plots: its interval score is the worse one wherever the other predictor was adequate.

**Tabular foundation models.** TabPFN (Hollmann et al.) applies the same principle with a large transformer and a prior over synthetic tables generated from random structural causal models; for regression it outputs a distribution over bins of the target, which can represent skewness and several modes. Its prior is a program, not a formula, so the exact predictive is not available and the decomposition above cannot be evaluated. It can be probed: generate tables that resemble yours with known truth, and measure coverage. Rows are treated as exchangeable. Plots from a few flights are not (Week 2.13).

## 8. Worked example

Five plots, $F = 0.8, 1.1, 1.3, 2.0, 2.8$: $\bar y = 1.6$, $s_n = 0.718$.

1. Probability that the first two draws both copy the 2.8: $\tfrac15\cdot\tfrac26 = 1/15$ in the urn, against $1/25$ in the ordinary bootstrap. The urn reinforces.
2. Sd of the mean: Bayesian bootstrap $0.718/\sqrt6 = 0.293$; ordinary bootstrap $0.718/\sqrt5 = 0.321$; $s/\sqrt n = 0.359$. With five values both bootstraps are too confident, the Bayesian one by a factor 0.816.
3. The weight of the largest value is Beta$(1, 4)$. $P(w > \tfrac12) = (1/2)^4 = 0.0625$.
4. A network whose mean is off by 0.2 predictive sd and whose sd is right has a divergence of $0.2^2/2 = 0.020$ nats. An sd 10 % too large costs 0.0085 nats, 10 % too small 0.0119. In the lab the narrow network reached 0.018 nats at $n = 20$, with an rms error of the mean of 0.18 sd, which alone accounts for 0.016.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| Independent units (U2) | Copying single plots ignores clustering; resample flights, not plots |
| Functional determined by observed values | Maximum and tails: the Bayesian bootstrap puts no mass beyond the sample |
| Martingale condition | The answer drifts with $N$; for $\kappa \ne 1$ as a power law |
| $N \to \infty$ | Share $n/N$ of the variance is missing |
| Network equals exact predictive | Iterating it accumulates defects: in the lab, 20 forward draws gave 1.09 times the exact spread (median) and moved the centre by 0.46 exact sd |
| Task is a draw from the prior | Section 7 |
| Independent rows given $\varphi$ (P1) | Autocorrelated plots look like more information than they are |

## 10. Common misconceptions

1. *"The Bayesian bootstrap has no prior."* It is the limit of a Dirichlet-process prior with concentration zero: a strong statement that only observed values can occur.
2. *"A prior-fitted network learns from my data."* Its weights do not change. Your data are conditioned on. What it can conclude from them was fixed by the training prior.
3. *"Trained on millions of datasets, hence calibrated."* Calibrated on average over those datasets, up to its gap.
4. *"Permutation invariance makes it Bayesian."* Invariance is a property of one predictive; coherence relates the predictives at $n$ and $n + 1$.
5. *"Conformal makes the prior irrelevant."* It makes marginal coverage independent of the prior. Width, centre and local coverage still depend on it.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Urn | shares $\to$ Dirichlet$(1, \dots, 1)$; variance of the mean $\tfrac{s_n^2}{n+1}\tfrac{N-n}{N}$ | U1, U2 |
| Conjugate resampling | limit has the posterior distribution; normal case $s_n^2 - s_N^2$ | M1–M3 |
| Martingale condition | limit exists, mean is $P_n$, future values distributed as $P_n$ | $y_{i+1} \sim P_i$ |
| PFN | excess loss $= \mathbb E\,\mathrm{KL}(p\,\|\,q)$ | P1, P2, average over the prior |
| Outside the prior | excess score = wrong prior + imperfect network | $p'$, $p$, $q$ positive |

- Predictive resampling, martingale posterior and copula updates: Fong, Holmes & Walker, *Martingale posterior distributions* (arXiv:2103.15671).
- Bayesian bootstrap: Rubin, *The Bayesian bootstrap*, Annals of Statistics 9 (1981). Conditionally identically distributed sequences: Berti, Pratelli & Rigo, Annals of Probability 32 (2004).
- Prior-data fitted networks: Müller et al., *Transformers can do Bayesian inference* (arXiv:2112.10510). TabPFN: Hollmann et al., *Accurate predictions on small data with a tabular foundation model*, Nature (2025).
- Martingale convergence: Williams, *Probability with Martingales*. Dirichlet distribution: Gelman et al., *Bayesian Data Analysis*.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab).
