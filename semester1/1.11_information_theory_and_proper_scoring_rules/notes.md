# Week 1.11 — Information theory and proper scoring rules

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $q$ the true distribution of the outcome $Y$; $p$ the forecast, with distribution function $F$; $S(p, y)$ a score, **negatively oriented** (smaller is better); $S(p, q) = \mathbb E_{Y \sim q}\,S(p, Y)$ its expectation; $H$ entropy; $\mathrm{KL}$ Kullback–Leibler divergence; $I$ mutual information. Logarithms are natural; units are nats.

## 1. The problem

Every week so far produced a predictive distribution: a budget, a posterior, a predictive for the next session. None said how to tell a good one from a bad one when the truth becomes available. This week supplies the measures. The central requirement is that the measure cannot be improved by reporting something other than what one believes.

## 2. Entropy, divergence, mutual information

$$H(q) = -\sum_y q(y)\log q(y), \qquad \mathrm{KL}(q\,\|\,p) = \sum_y q(y)\log\frac{q(y)}{p(y)}, \qquad I(X; Y) = \mathrm{KL}\big(p(x, y)\,\|\,p(x)p(y)\big) .$$

- $H$ is the expected surprise $-\log q(Y)$ under $q$. For $\mathcal N(m, s^2)$ the differential entropy is $\tfrac12\log(2\pi e s^2)$.
- **Gibbs' inequality:** $\mathrm{KL}(q\,\|\,p) \ge 0$, with equality only for $p = q$. *Derivation.* $-\mathrm{KL} = \sum q\log(p/q) \le \log\sum q\,(p/q) = \log 1 = 0$ by Jensen's inequality for the concave logarithm. $\qquad\blacksquare$
- The divergence is **not symmetric**. For normal distributions, $\mathrm{KL}\big(\mathcal N(m_1, s_1^2)\,\|\,\mathcal N(m_2, s_2^2)\big) = \log\frac{s_2}{s_1} + \frac{s_1^2 + (m_1 - m_2)^2}{2s_2^2} - \frac12$. From the truth $\mathcal N(0, 1)$ to a forecast half as wide: 0.807; to one twice as wide: 0.318.
- $I(X; Y) = H(Y) - H(Y \mid X)$: the reduction of uncertainty about $Y$ from knowing $X$. For a bivariate normal with correlation $\rho$, $I = -\tfrac12\log(1 - \rho^2)$.

## 3. Proper scoring rules

**Definition.** $S$ is **proper** if $S(q, q) \le S(p, q)$ for all $p$ and $q$: reporting the truth is optimal in expectation. It is **strictly proper** if equality holds only for $p = q$.

**Entropy and divergence of a score.** For any proper score define

$$H_S(q) = S(q, q), \qquad d_S(p, q) = S(p, q) - S(q, q) \ge 0 .$$

The expected score of a forecast is the unavoidable part $H_S(q)$ plus a penalty $d_S(p, q)$ for differing from the truth.

| Score | $S(p, y)$ | $H_S(q)$ | $d_S(p, q)$ |
|---|---|---|---|
| Logarithmic | $-\log p(y)$ | Shannon entropy | $\mathrm{KL}(q\,\|\,p)$ |
| Brier (binary event $o$, probability $p$) | $(p - o)^2$ | $q(1 - q)$ | $(p - q)^2$ |
| CRPS | $\int\big(F(t) - \mathbb 1\{y \le t\}\big)^2dt$ | $\tfrac12\mathbb E\lvert Y - Y'\rvert$ | $\int\big(F(t) - G(t)\big)^2dt$ |
| Interval score, level $1 - \alpha$ | $(u - l) + \tfrac2\alpha(l - y)_+ + \tfrac2\alpha(y - u)_+$ | — | — |
| Energy score (vectors) | $\mathbb E\lVert X - y\rVert - \tfrac12\mathbb E\lVert X - X'\rVert$ | $\tfrac12\mathbb E\lVert Y - Y'\rVert$ | energy distance |

The logarithmic score is proper by Gibbs' inequality. The interval score is proper for the pair of quantiles at levels $\alpha/2$ and $1 - \alpha/2$; it is the sum of two pinball losses (Week 1.12).

## 4. Result 1: the logarithmic score is the only local proper score

A score is **local** if it depends on the forecast only through the probability assigned to the outcome that occurred: $S(p, i) = f(p_i)$.

**Claim.** For three or more outcomes, a differentiable local score is proper only if $f(x) = -c\log x + k$ with $c > 0$.

*Derivation.* The expected score under $q$ is $\sum_i q_if(p_i)$. Propriety requires it to be stationary at $p = q$ on the simplex $\sum_i p_i = 1$: with a Lagrange multiplier, $q_if'(q_i) = \lambda$ for every $i$. With three or more outcomes, any two values $a, b > 0$ with $a + b < 1$ occur as $q_1 = a$, $q_2 = b$ of some distribution, so $a\,f'(a) = b\,f'(b)$ for all such pairs: $x\,f'(x)$ is a constant, $-c$. Integrating, $f(x) = -c\log x + k$. The stationary point is a minimum only for $c > 0$. $\qquad\blacksquare$

Consequences. "The probability you gave to what happened" is a natural quantity to score, and there is exactly one honest way to do it. The **linear score** $-p(y)$ is local and not logarithmic, hence improper: it is optimised by concentrating all probability on the mode. The price of locality is severity: the log score is unbounded, and one confident miss can dominate a sum.

## 5. Result 2: the CRPS as an integral of Brier scores

For each threshold $t$, the forecast implies a probability $F(t)$ for the event $\{Y \le t\}$, with Brier score $\big(F(t) - \mathbb 1\{y \le t\}\big)^2$. The CRPS integrates these over all thresholds. Being an integral of proper scores, it is proper.

**Claim.** $\mathrm{CRPS}(F, y) = \mathbb E\lvert X - y\rvert - \tfrac12\mathbb E\lvert X - X'\rvert$ with $X, X'$ independent draws from $F$.

*Derivation.* For any $y$, $\mathbb E\lvert X - y\rvert = \int_{-\infty}^{y}F(t)\,dt + \int_y^\infty\big(1 - F(t)\big)dt$, and $\mathbb E\lvert X - X'\rvert = 2\int F(t)\big(1 - F(t)\big)dt$. Subtracting half the second from the first, the integrand is $F - F(1 - F) = F^2$ for $t < y$ and $(1 - F) - F(1 - F) = (1 - F)^2$ for $t \ge y$: exactly $\big(F(t) - \mathbb 1\{y \le t\}\big)^2$. $\qquad\blacksquare$

- The CRPS has the units of the outcome and reduces to the absolute error for a point forecast.
- For $\mathcal N(\mu, \sigma^2)$: $\sigma\big[z(2\Phi(z) - 1) + 2\phi(z) - 1/\sqrt\pi\big]$, $z = (y - \mu)/\sigma$.
- It is not local: it rewards probability near the outcome, and is bounded for bounded errors.

**The two scores disagree about which mistake is worse.** Truth $\mathcal N(0, 1)$, forecast $\mathcal N(0, s^2)$:

| $s$ | Expected log score | Excess | Expected CRPS | Excess |
|---|---|---|---|---|
| 0.5 | 2.226 | 0.807 | 0.610 | 0.046 |
| 1 | 1.419 | 0 | 0.564 | 0 |
| 2 | 1.737 | 0.318 | 0.656 | 0.092 |

The log score punishes overconfidence harder; the CRPS punishes underconfidence harder. Both are proper: they agree on the best forecast and differ in how they rank imperfect ones. Choose the score whose penalties match the cost of the errors in the application.

> **Why?** Under the log score a single outcome at $6\sigma$ costs as much as hundreds of ordinary ones. Is that a defect of the score?

## 6. Calibration and sharpness

**Probability integral transform.** If $Y$ has continuous distribution function $F$, then $U = F(Y)$ is uniform on $(0, 1)$. *Derivation.* $P(F(Y) \le u) = P(Y \le F^{-1}(u)) = F(F^{-1}(u)) = u$. $\qquad\blacksquare$

A forecaster is **probabilistically calibrated** if the PIT values of their forecasts are uniform. Shapes of the PIT histogram diagnose the failure: U-shaped for overconfidence, hump-shaped for underconfidence, sloped for bias.

**Calibration is necessary and not sufficient.** Take $Y = X + \varepsilon$, $X \sim \mathcal N(0, 1)$, $\varepsilon \sim \mathcal N(0, 0.25)$. The forecaster who ignores $X$ and always reports the marginal $\mathcal N(0, 1.25)$ is perfectly calibrated. So is the one who reports $\mathcal N(x, 0.25)$. Their expected log scores are 1.531 and 0.726. The difference, $\tfrac12\log 5 = 0.805$, is exactly the mutual information $I(X; Y)$: **the score gap between two calibrated forecasters is the information one of them uses and the other does not.**

The principle: maximise sharpness subject to calibration. A proper score enforces both at once.

## 7. Result 3: the entropy decomposition of an ensemble

For a model with parameters $\theta \sim \pi$ and predictive $p(y \mid \theta)$, with $\bar p = \mathbb E_\pi\,p(\cdot \mid \theta)$:

$$\underbrace{H(\bar p)}_{\text{total}} = \underbrace{\mathbb E_\pi H\big(p(\cdot \mid \theta)\big)}_{\text{"aleatoric"}} + \underbrace{I(Y; \theta)}_{\text{"epistemic"}}, \qquad I(Y; \theta) = \mathbb E_\pi\,\mathrm{KL}\big(p(\cdot \mid \theta)\,\|\,\bar p\big) .$$

*Derivation.* $\mathbb E_\pi\mathrm{KL}(p_\theta\,\|\,\bar p) = \mathbb E_\pi\sum_y p_\theta(y)\log p_\theta(y) - \sum_y\bar p(y)\log\bar p(y) = -\mathbb E_\pi H(p_\theta) + H(\bar p)$. $\qquad\blacksquare$

The identity is exact. The labels are an interpretation, and it has limits:

- The epistemic term measures **disagreement** among the members. Members that agree and are wrong give zero.
- It is only as good as $\pi$. Five networks trained on the same data are not a posterior.
- Each member's entropy is that member's opinion of the noise; a member wrong about the mean is usually wrong about it too.
- For continuous outcomes, differential entropy can be negative and changes with units; the variance decomposition (law of total variance) is the better-behaved analogue.

> **Why?** The budget of Week 1.6 also separates kinds of uncertainty (noise, band-specific, common). In what respect is that separation on firmer ground than the entropy decomposition of an ensemble?

## 8. Worked example

Forecast $\mathcal N(1, 2^2)$, outcome 2.5 ($z = 0.75$).

| Score | Value |
|---|---|
| Logarithmic | $\tfrac12\log(8\pi) + 0.75^2/2 = 1.893$ |
| CRPS | $2\,[0.75(2\Phi(0.75) - 1) + 2\phi(0.75) - 0.564] = 0.896$ |
| PIT | $\Phi(0.75) = 0.773$ |
| 95 % interval score | width $7.84$; outcome inside, no penalty |
| Same, outcome 7.0 | $7.84 + 40 \times (7.0 - 4.92) = 91.0$ |

Six frames per pixel, predictive from the sample mean and standard error: a normal 95 % interval covers 89 %, because the standard error has five degrees of freedom; the Student-$t$ predictive covers 95 % and has the better log score (lab, Part B).

## 9. What breaks

| Situation | Consequence |
|---|---|
| The "truth" is itself uncertain | Scores are biased against honest forecasters: the reference's error must be part of the comparison (Semester 2, validation with imperfect references) |
| Scores averaged over dependent cases | The average is still meaningful; its uncertainty is larger than the naive standard error |
| Few cases | Score differences are noisy: test them (paired differences, Week 1.4) |
| Density forecasts with a wrong support | The log score is infinite; the CRPS remains finite |
| Multivariate outcomes scored marginally | Dependence between components is not assessed; use the energy or variogram score |

## 10. Common misconceptions

1. *"Our intervals have 95 % coverage, so the uncertainty is validated."* Coverage with width; or a proper score.
2. *"Higher likelihood of the test data means a better model."* Log likelihood, yes. The mean of the likelihoods rewards overconfidence.
3. *"Calibrated means accurate."* The marginal distribution is calibrated.
4. *"The log score and the CRPS are interchangeable."* They rank imperfect forecasts differently.
5. *"Epistemic uncertainty is what the model does not know."* In the ensemble decomposition it is what the members disagree about.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Gibbs | $\mathrm{KL}(q\,\|\,p) \ge 0$ | Jensen |
| Proper score | $S(p, q) = H_S(q) + d_S(p, q)$, $d_S \ge 0$ | definition |
| Locality | local and proper implies logarithmic | three or more outcomes, differentiable |
| CRPS | $\int$ Brier $= \mathbb E\lvert X - y\rvert - \tfrac12\mathbb E\lvert X - X'\rvert$ | finite mean |
| PIT | $F(Y) \sim U(0, 1)$ | continuous $F$ |
| Score gap | between calibrated forecasters: mutual information (log score) | nested information |
| Decomposition | $H(\bar p) = \mathbb E H(p_\theta) + I(Y; \theta)$ | a distribution over $\theta$ |

- Proper scores, their entropy and divergence, the interval and energy scores: Gneiting & Raftery, JASA 102 (2007).
- Calibration and sharpness, PIT: Gneiting, Balabdaoui & Raftery, JRSS B 69 (2007).
- Limits of the aleatoric/epistemic entropy decomposition: Wimmer et al. (2023), listed in the README.
- Entropy and divergence: Cover & Thomas, *Elements of Information Theory*, chapter 2; MacKay, *Information Theory, Inference, and Learning Algorithms*, chapter 2.
- Numbers of this week: `tests/test_solutions.py` in this folder.
