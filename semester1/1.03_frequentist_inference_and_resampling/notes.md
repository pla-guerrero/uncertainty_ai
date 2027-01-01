# Week 1.3 — Frequentist inference and resampling

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

## 1. The problem

Twenty frames of one target give twenty noisy pairs of radiances. From them you want an estimate of $F$ and an interval. There are at least three routes (an analytic standard error, resampling the frames, a parametric model of the noise), and they do not always agree. This week is about what each route assumes, how good the best possible estimator can be, and what the resulting interval does and does not cover.

The frequentist stance for the week: the parameter $\theta$ is a fixed unknown number, the data are random, and every probability statement is about what would happen over repetitions of the data collection.

## 2. Likelihood, score, information

A **statistical model** is a family of densities $\{p(x; \theta)\}$. For observed data the **likelihood** is $\theta \mapsto p(x; \theta)$, and the **score** is

$$s(\theta; x) = \frac{\partial}{\partial \theta} \log p(x; \theta) .$$

**Regularity assumptions (R).** The support of $p(\cdot\,; \theta)$ does not depend on $\theta$, and differentiation with respect to $\theta$ can be exchanged with integration over $x$.

**The score has mean zero.** Under R, evaluated at the true $\theta$,

$$\mathbb E[s] = \int \frac{\partial_\theta p}{p}\, p\, dx = \partial_\theta \int p\, dx = \partial_\theta 1 = 0 .$$

**Fisher information** is the variance of the score, and equals the expected curvature of the log-likelihood:

$$I(\theta) = \mathbb E[s^2] = -\mathbb E\big[\partial_\theta^2 \log p\big] .$$

*Proof of the second equality.* $\partial_\theta^2 \log p = \partial_\theta^2 p / p - (\partial_\theta p / p)^2$. The expectation of the first term is $\partial_\theta^2 \int p\, dx = 0$; the second term is $-s^2$. $\qquad\blacksquare$

For $n$ independent observations the scores add and are independent, so the information is $n\,I(\theta)$.

Two examples to carry around:

| Model | Score for one observation | $I$ |
|---|---|---|
| $\mathcal N(\mu, \sigma^2)$, $\sigma$ known | $(x - \mu)/\sigma^2$ | $1/\sigma^2$ |
| $\mathrm{Poisson}(\lambda)$ | $x/\lambda - 1$ | $1/\lambda$ |

> **Why?** The uniform distribution on $[0, \theta]$ violates R. Which part, and what happens to $\mathbb E[s]$?

## 3. Result 1: the Cramér–Rao bound

**Theorem.** Under R, any unbiased estimator $T$ of $\theta$ from $n$ independent observations satisfies

$$\mathbb V[T] \ge \frac{1}{n\, I(\theta)} .$$

*Proof.* Let $S_n$ be the total score, with $\mathbb E[S_n] = 0$ and $\mathbb V[S_n] = n I$. Unbiasedness says $\int T\, p_n\, dx = \theta$ for all $\theta$. Differentiating under the integral,

$$1 = \int T\, \partial_\theta p_n\, dx = \int T\, S_n\, p_n\, dx = \mathbb E[T S_n] = \mathrm{Cov}(T, S_n),$$

the last step because $\mathbb E[S_n] = 0$. By Cauchy–Schwarz, $1 = \mathrm{Cov}(T, S_n)^2 \le \mathbb V[T]\, \mathbb V[S_n] = \mathbb V[T]\, n I$. $\qquad\blacksquare$

Equality holds exactly when $T - \theta$ is proportional to the score. For the normal mean and the Poisson mean the sample mean does this, so no unbiased estimator beats it.

Two extensions. For a biased estimator with bias $b(\theta)$ the bound becomes $(1 + b'(\theta))^2 / (nI)$, which can be below $1/(nI)$: bias can buy variance. For a vector parameter, $\mathrm{Cov}(T) - (nI)^{-1}$ is positive semidefinite, with $I$ the information matrix.

The bound is a statement about the model. If the model is wrong, it bounds nothing.

## 4. The maximum likelihood estimator

The MLE $\hat\theta$ maximises $\sum_i \log p(x_i; \theta)$. Under R and identifiability it is consistent, and

$$\sqrt n\,(\hat\theta - \theta_0) \xrightarrow{d} \mathcal N\big(0,\ I(\theta_0)^{-1}\big) .$$

*Sketch.* The total score vanishes at $\hat\theta$. Expanding around $\theta_0$: $0 = S_n(\hat\theta) \approx S_n(\theta_0) + S_n'(\theta_0)(\hat\theta - \theta_0)$, so

$$\sqrt n\,(\hat\theta - \theta_0) \approx \Big[-\tfrac1n S_n'(\theta_0)\Big]^{-1} \tfrac{1}{\sqrt n} S_n(\theta_0) .$$

The bracket tends to $I$ by the law of large numbers, and $S_n/\sqrt n$ tends to $\mathcal N(0, I)$ by the central limit theorem. $\qquad\square$

So the MLE attains the Cramér–Rao bound asymptotically. The statement is a limit: at $n = 20$ it is an approximation whose quality has to be checked, which is what the lab does.

## 5. Result 2: the delta method is the law of propagation

**Theorem.** If $\sqrt n\,(\hat\theta - \theta) \xrightarrow{d} \mathcal N(0, \Sigma)$ and $g$ is differentiable at $\theta$ with gradient $\nabla g \ne 0$, then

$$\sqrt n\,\big(g(\hat\theta) - g(\theta)\big) \xrightarrow{d} \mathcal N\big(0,\ \nabla g^\top \Sigma\, \nabla g\big) .$$

*Sketch.* $g(\hat\theta) - g(\theta) = \nabla g^\top (\hat\theta - \theta) + o(\lVert\hat\theta - \theta\rVert)$, and the remainder is negligible at the $\sqrt n$ scale. $\qquad\square$

With $\mathbf c = \nabla g$ and $\Sigma/n$ the covariance of the estimates, this is $u_c^2 = \mathbf c^\top \Sigma\, \mathbf c$ of Week 1.1. The two statements differ in what they are about. The delta method describes the sampling variability of an estimator computed from data. The GUM law propagates whatever is in $\Sigma$, including Type B components that no amount of sampling reveals. An interval from the delta method is therefore a statement about repeatability, and it is the whole uncertainty only if nothing else is uncertain.

## 6. Intervals: three kinds, three meanings

- **Confidence interval.** A random interval $C(X)$ with $P_\theta(\theta \in C(X)) \ge 1 - \alpha$ for every $\theta$. For a normal mean with unknown variance, $(\bar X - \mu)/(s/\sqrt n)$ follows Student's $t$ with $n - 1$ degrees of freedom whatever $\mu$ and $\sigma$ are (a *pivot*), which gives the exact interval $\bar x \pm t_{1 - \alpha/2,\, n - 1}\, s/\sqrt n$.
- **Prediction interval.** An interval for a *future observation*: $\bar x \pm t_{1 - \alpha/2,\, n - 1}\, s \sqrt{1 + 1/n}$. It contains the noise of the new observation and does not shrink to zero.
- **Credible interval.** A posterior probability statement about $\theta$ (Week 1.9). Different object, different guarantee.

At $n = 20$, using $1.96$ in place of $t_{0.975, 19} = 2.093$ gives an interval with 93.5 % coverage instead of 95 %.

## 7. Bias and variance

For any estimator, $\mathbb E[(T - \theta)^2] = (\mathbb E T - \theta)^2 + \mathbb V[T]$. Unbiasedness is not a virtue in itself: the estimator $\frac{1}{n + 1}\sum (x_i - \bar x)^2$ of a normal variance is biased and has smaller mean squared error than the unbiased $s^2$. The shrinkage estimator of Week 1.2, problem P5, is the same phenomenon, and Week 1.10 makes a method of it.

## 8. Result 3: the bootstrap

**Idea (plug-in principle).** The sampling distribution of a statistic $T = t(X_1, \dots, X_n)$ depends on the unknown $F$. Replace $F$ by the empirical distribution $\hat F_n$, which puts mass $1/n$ on each observation, and compute the sampling distribution under $\hat F_n$ by simulation.

**Algorithm.** For $b = 1, \dots, B$: draw $n$ observations with replacement from the data, compute $T^\ast_b$. The spread of the $T^\ast_b$ estimates the spread of $T$.

**Three intervals** from the same resamples, in increasing order of accuracy:

| Interval | Construction | Comment |
|---|---|---|
| Percentile | quantiles $\big[T^\ast_{(\alpha/2)},\ T^\ast_{(1 - \alpha/2)}\big]$ | simple; too short at small $n$ |
| Basic | $\big[2T - T^\ast_{(1 - \alpha/2)},\ 2T - T^\ast_{(\alpha/2)}\big]$ | treats $T^\ast - T$ as a copy of $T - \theta$ |
| Studentised | resample the pivot $(T^\ast - T)/\mathrm{se}^\ast$ and invert it | mimics the $t$-interval; needs a standard error inside each resample |

Why the percentile interval is too short at small $n$: for the mean, the bootstrap standard deviation is $\sqrt{(n - 1)/n}\; s/\sqrt n$, and its quantiles are close to normal ones. It makes both of the errors that the $t$-interval corrects. At $n = 20$ its coverage is about 93 %.

**When it works.** For statistics that are smooth functionals of the distribution (means, smooth functions of means, quantiles away from the extremes), with independent observations.

**When it fails.**

| Situation | Why | Remedy |
|---|---|---|
| Extremes (maximum, minimum) | The resample maximum equals the sample maximum with probability $1 - (1 - 1/n)^n \to 1 - e^{-1} = 0.632$; the bootstrap distribution has an atom where the true one is continuous | extreme-value methods, subsampling |
| Dependent observations | Resampling single points destroys the dependence and understates the variance | block bootstrap: resample contiguous blocks longer than the correlation length |
| Very small $n$, heavy tails | $\hat F_n$ is a poor stand-in for $F$ | parametric bootstrap, or a different statistic |
| Components that did not vary in the sample | The bootstrap resamples what varied. A calibration error common to all frames is invisible to it | Type B evaluation and propagation |

**Jackknife.** Leave out one observation at a time: with $T_{(i)}$ the statistic without observation $i$ and $\bar T_{(\cdot)}$ their mean,

$$\widehat{\mathbb V}_\text{jack} = \frac{n - 1}{n} \sum_i \big(T_{(i)} - \bar T_{(\cdot)}\big)^2 .$$

The differences $T_{(i)} - T$ measure the influence of each observation; Week 4.5 returns to them as influence functions.

## 9. Result 4: when the model is wrong

Let the data come from a density $g$ outside the model. The MLE then converges to $\theta^\ast$, the parameter whose density is closest to $g$ in Kullback–Leibler divergence, and

$$\sqrt n\,(\hat\theta - \theta^\ast) \xrightarrow{d} \mathcal N\big(0,\ A^{-1} B A^{-1}\big), \qquad A = -\mathbb E_g\big[\partial_\theta^2 \log p\big], \quad B = \mathbb E_g\big[s^2\big] .$$

When the model is right, $A = B = I$ and the "sandwich" collapses to $I^{-1}$. When it is wrong, the curvature $A$ and the score variance $B$ differ, and the model-based standard error $1/\sqrt{nA}$ is wrong even though the estimate may be perfectly good.

**Example with a camera.** Photon counts are Poisson, but a camera reports digital numbers $\mathrm{DN} = K \times \text{electrons}$, so $\mathbb V[\mathrm{DN}] = K\, \mathbb E[\mathrm{DN}]$. Treating DN as Poisson gives the right estimate of the mean (the sample mean) and a standard error wrong by $\sqrt K$. With $K = 2$ a nominal 95 % interval covers 83.4 %; with $K = 0.5$ it covers 99.4 %. The sandwich, which here reduces to using the sample variance, is right in both cases.

> **Why?** In this example $A^{-1} B A^{-1}$ equals the variance of one observation. Derive $A$ and $B$ for the Poisson model with data of mean $\lambda$ and variance $K\lambda$.

## 10. Worked example: twenty frames

Per-frame noise of 0.5 % on each radiance, independent between cameras, irradiances exact. The retrieval is linear in the radiances, so $\hat F = F(\bar L_\text{in}, \bar L_\text{out})$ is the mean of the per-frame retrievals $F_i$.

- Standard deviation of one $F_i$: $\sqrt{0.5218^2 + 0.5143^2} = 0.7327$ (the two radiance contributions of Week 1.1).
- Standard error of $\hat F$: $0.7327/\sqrt{20} = 0.1638$.
- 95 % interval: $\hat F \pm 2.093 \times 0.1638 = \hat F \pm 0.343$, which is 23 % of $F$.

Because the model is linear and normal, the sample mean attains the Cramér–Rao bound: no unbiased estimator from these frames does better, and the $t$-interval is exact. The lab checks the second claim over 10 000 repetitions and measures how far the bootstrap intervals fall short at this $n$.

What the interval leaves out is everything that was the same in all twenty frames: the calibration coefficients, the irradiances, the band depth. By Week 1.1, those terms can dominate.

## 11. What breaks, and common misconceptions

| Assumption dropped | Consequence |
|---|---|
| Regularity R | Cramér–Rao does not apply; estimators can converge faster than $1/\sqrt n$ (uniform endpoint: $1/n$) |
| Correct model | Cramér–Rao bounds nothing; model-based standard errors are wrong; use the sandwich or the bootstrap |
| Independence between observations | Every standard error here is too small under positive dependence; use blocks |
| Large $n$ | Asymptotic normality is an approximation; prefer exact pivots or the studentised bootstrap |

1. *"The true value lies in this interval with 95 % probability."* In the frequentist reading the probability belongs to the procedure.
2. *"The bootstrap needs no assumptions."* It assumes independent observations and a smooth statistic, and it sees only what varied.
3. *"The MLE is unbiased."* Only asymptotically in general.
4. *"Unbiased is best."* Mean squared error is what matters, and bias can reduce it.
5. *"A small standard error means a small uncertainty."* It means good repeatability.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Score | $\mathbb E[s] = 0$, $\mathbb V[s] = I = -\mathbb E[\partial^2 \log p]$ | R |
| Cramér–Rao | $\mathbb V[T] \ge 1/(nI)$ for unbiased $T$ | R, correct model |
| MLE | $\sqrt n(\hat\theta - \theta_0) \to \mathcal N(0, I^{-1})$ | R, identifiability, correct model |
| Delta method | variance $\nabla g^\top \Sigma \nabla g / n$ | differentiable $g$, asymptotic normality |
| $t$-interval | $\bar x \pm t_{n-1} s/\sqrt n$, exact | normal observations |
| Bootstrap | sampling distribution under $\hat F_n$ | independence, smooth statistic |
| Sandwich | $A^{-1} B A^{-1}/n$ | R, any data distribution |

- Score, information, Cramér–Rao: Casella & Berger, *Statistical Inference*, 7.3; Wasserman, *All of Statistics*, 9.7–9.8.
- MLE asymptotics and the delta method: van der Vaart, *Asymptotic Statistics*, chapters 3 and 5; Wasserman 9.9.
- Bootstrap and jackknife: Efron & Hastie, *Computer Age Statistical Inference*, chapters 10–11; Davison & Hinkley, *Bootstrap Methods and their Application*, chapter 5 for the intervals.
- Misspecification and the sandwich: White, Econometrica 50 (1982).
- Numbers of sections 6, 8, 9 and 10: `tests/test_solutions.py` in this folder.
