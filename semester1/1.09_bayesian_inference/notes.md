# Week 1.9 — Bayesian inference

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta$ parameter; $y$ data; $p(\theta)$ prior; $p(y \mid \theta)$ likelihood; $p(y)$ evidence; $\mathbf w$ regression weights with prior $\mathcal N(\mathbf m_0, V_0)$ and posterior $\mathcal N(\mathbf m_N, V_N)$; $X$ design matrix; $\sigma$ noise standard deviation.

## 1. The problem

Parts A and B produced uncertainty budgets: lists of effects, propagated. Some of the numbers in those lists were estimated from data (a gain, a band depth), some were believed (a data sheet, a model). Bayesian inference is the calculus that combines the two: it turns a belief and data into an updated belief, and it says how to predict with what remains uncertain. This week sets up the machinery on the model where everything is available in closed form, and establishes what its intervals do and do not promise.

## 2. Bayes' rule and what each part is for

$$p(\theta \mid y) = \frac{p(y \mid \theta)\,p(\theta)}{p(y)}, \qquad p(y) = \int p(y \mid \theta)\,p(\theta)\,d\theta .$$

- The **likelihood** is the measurement model of Week 1.1, read as a function of the unknown.
- The **prior** is a Type B evaluation: a distribution for the quantity before these data. It is part of the model and must be stated like any other assumption.
- The **posterior** is the complete result. Estimates and intervals are summaries of it.
- The **evidence** is the probability the model gave to the data. It normalises the posterior and compares models (section 6).
- The **posterior predictive**, $p(y_\ast \mid y) = \int p(y_\ast \mid \theta)\,p(\theta \mid y)\,d\theta$, is what the model says about a new observation: noise plus remaining parameter uncertainty.

## 3. Result 1: conjugate updating

A prior is **conjugate** to a likelihood if the posterior is in the same family. For an exponential-family likelihood $p(y \mid \eta) = h(y)\exp\big(\eta^\top T(y) - A(\eta)\big)$ and prior $p(\eta) \propto \exp\big(\eta^\top \chi - \nu A(\eta)\big)$,

$$p(\eta \mid y_{1:n}) \propto \exp\Big(\eta^\top\big(\chi + \textstyle\sum_i T(y_i)\big) - (\nu + n)A(\eta)\Big) .$$

*Derivation.* Multiply the prior by the $n$ likelihood factors; the exponents add. $\qquad\blacksquare$

The prior acts as $\nu$ earlier observations with summed statistic $\chi$. Updating is addition.

**Normal mean with known variance.** Prior $\mathcal N(m_0, s_0^2)$, observation $y$ with standard deviation $s$:

$$\frac{1}{s_N^2} = \frac{1}{s_0^2} + \frac{1}{s^2}, \qquad m_N = s_N^2\Big(\frac{m_0}{s_0^2} + \frac{y}{s^2}\Big) .$$

Precisions add; the mean is the precision-weighted average. This is the inverse-variance weighting of Week 1.1 with the prior as one more measurement.

## 4. Result 2: Bayesian linear regression

**Assumptions.** **B1** $\mathbf y = X\mathbf w + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \Sigma)$ with known $\Sigma$. **B2** $\mathbf w \sim \mathcal N(\mathbf m_0, V_0)$. **B3** $X$ is known exactly.

**Claim.**

$$V_N = \big(V_0^{-1} + X^\top\Sigma^{-1}X\big)^{-1}, \qquad \mathbf m_N = V_N\big(V_0^{-1}\mathbf m_0 + X^\top\Sigma^{-1}\mathbf y\big),$$

and a new observation at $\mathbf x_\ast$ with noise variance $\sigma_\ast^2$ has predictive distribution $\mathcal N\big(\mathbf x_\ast^\top\mathbf m_N,\ \sigma_\ast^2 + \mathbf x_\ast^\top V_N\mathbf x_\ast\big)$.

*Derivation.* The log posterior is, up to a constant,

$$-\tfrac12(\mathbf y - X\mathbf w)^\top\Sigma^{-1}(\mathbf y - X\mathbf w) - \tfrac12(\mathbf w - \mathbf m_0)^\top V_0^{-1}(\mathbf w - \mathbf m_0) .$$

Collect the terms in $\mathbf w$: quadratic $-\tfrac12\mathbf w^\top\big(X^\top\Sigma^{-1}X + V_0^{-1}\big)\mathbf w$, linear $\mathbf w^\top\big(X^\top\Sigma^{-1}\mathbf y + V_0^{-1}\mathbf m_0\big)$. A normal density $\mathcal N(\mathbf m_N, V_N)$ has quadratic term $-\tfrac12\mathbf w^\top V_N^{-1}\mathbf w$ and linear term $\mathbf w^\top V_N^{-1}\mathbf m_N$. Matching gives both formulas. For the predictive, $y_\ast = \mathbf x_\ast^\top\mathbf w + \varepsilon_\ast$ is a sum of two independent normal variables. $\qquad\blacksquare$

**Reading it.**

- As $V_0^{-1} \to 0$: $\mathbf m_N$ is the weighted least-squares estimate and $V_N$ its sampling covariance. With a flat prior, credible and confidence intervals coincide for this model.
- $V_N$ is a full matrix. For a line through levels with mean $\bar x$, the correlation of offset and gain under a flat prior is $-\bar x/\sqrt{\overline{x^2}}$: for levels 60 to 150, $-0.95$. Centring $x$ makes it zero, and the "offset" becomes the signal at the mean level.
- The predictive variance has two parts: noise, which stays, and parameter uncertainty, which shrinks with data and grows away from the data.

> **Why?** A calibration certificate states "gain $306.0 \pm 0.33$, offset $16 \pm 35$". What has been lost, and what does it cost the user?

## 5. Result 3: two meanings of coverage, and Bernstein–von Mises

A 95 % credible interval satisfies $P(\theta \in I \mid y) = 0.95$ under the model and prior. Two repeated-sampling statements follow or fail to follow:

- **Averaged over the prior** (draw $\theta$ from the prior, then data): the interval covers in 95 % of cases, exactly, for any sample size. This is calibration in the Bayesian sense.
- **For a fixed $\theta$**: no guarantee. If $\theta$ is far from the prior mean, the posterior is pulled away from it and the interval under-covers; if $\theta$ is near the prior mean, it over-covers.

**Bernstein–von Mises (statement).** If the model is correct, the parameter is finite-dimensional and interior, the likelihood is regular and the prior has positive continuous density at the true $\theta_0$, then as $n \to \infty$ the posterior approaches $\mathcal N\big(\hat\theta_\text{ML},\ I_n(\theta_0)^{-1}\big)$ in total variation. Credible intervals then have asymptotically correct frequentist coverage, and the prior no longer matters.

In the linear-Gaussian model this can be seen directly: $V_N^{-1} = V_0^{-1} + X^\top\Sigma^{-1}X$, and the second term grows with $n$ while the first is fixed.

**Worked case.** Prior $\beta \sim \mathcal N(300, 0.5^2)$; four levels give $\beta$ to 0.447 from the data alone. Truth 301. Prior weight $4/(4 + 5) = 0.44$; the posterior mean is biased by $-0.44$ with a posterior standard deviation of 0.33. Coverage of the 95 % interval for this camera: 80 %. Averaged over cameras drawn from the prior: 95 %.

## 6. Result 4: the evidence, Occam's razor and evidence maximisation

For the linear-Gaussian model, $\mathbf y \sim \mathcal N\big(X\mathbf m_0,\ \Sigma + XV_0X^\top\big)$: the prior uncertainty of the weights appears as correlated "noise" in data space.

**Occam's razor.** For one parameter with a posterior much narrower than the prior,

$$p(y \mid M) \approx \underbrace{p(y \mid \hat\theta, M)}_{\text{best fit}} \times \underbrace{\frac{\sigma_\text{post}\sqrt{2\pi}}{\sigma_\text{prior}\sqrt{2\pi}}\,e^{-(\hat\theta - m_0)^2/2\sigma_\text{prior}^2}}_{\text{Occam factor}} .$$

A more flexible model fits better and pays a factor for each parameter the data had to determine. The factor depends on the prior width: with a vague prior it tends to zero, and the simpler model always wins. Priors that are harmless for estimation are not harmless for model comparison.

**Evidence maximisation.** Hyperparameters such as $\sigma^2$ or the prior precision $a$ (for $V_0 = a^{-1}I$, $\mathbf m_0 = 0$) can be set by maximising $\log p(\mathbf y \mid \sigma^2, a)$.

**Claim.** At the maximum, with $\lambda_i$ the eigenvalues of $X^\top X/\sigma^2$ and $\gamma = \sum_i \lambda_i/(\lambda_i + a)$,

$$a = \frac{\gamma}{\mathbf m_N^\top\mathbf m_N}, \qquad \sigma^2 = \frac{\lVert\mathbf y - X\mathbf m_N\rVert^2}{N - \gamma} .$$

*Derivation.* $\log p(\mathbf y) = \tfrac{M}{2}\log a - \tfrac{N}{2}\log\sigma^2 - E(\mathbf m_N) - \tfrac12\log\lvert A\rvert + \text{const}$, with $A = aI + X^\top X/\sigma^2$ and $E(\mathbf m_N) = \lVert\mathbf y - X\mathbf m_N\rVert^2/2\sigma^2 + a\,\mathbf m_N^\top\mathbf m_N/2$. Since $\mathbf m_N$ minimises $E$, its derivative with respect to $\mathbf m_N$ vanishes and only the explicit dependence counts. $\log\lvert A\rvert = \sum_i\log(\lambda_i + a)$. Setting $\partial/\partial a = 0$: $M/a - \mathbf m_N^\top\mathbf m_N - \sum_i 1/(\lambda_i + a) = 0$, and $M - \sum_i a/(\lambda_i + a) = \gamma$. Setting $\partial/\partial\sigma^2 = 0$, with $\partial\lambda_i/\partial\sigma^2 = -\lambda_i/\sigma^2$: $-N/\sigma^2 + \lVert\mathbf y - X\mathbf m_N\rVert^2/\sigma^4 + \gamma/\sigma^2 = 0$. $\qquad\blacksquare$

$\gamma$ counts the parameters the data determined (each contributes between 0 and 1). The noise estimate divides by $N - \gamma$: the Bayesian origin of "divide by $n - p$".

## 7. Misspecification

Bernstein–von Mises assumes the model contains the truth. When it does not:

- The posterior concentrates on the parameter $\theta^\ast$ that minimises the Kullback–Leibler divergence from the truth to the model: the **pseudo-true** value. For a line fitted to a curved response, this is the best straight line over the design, and its slope is not the small-signal gain.
- The posterior's width follows the model's own Fisher information, not the actual sampling variability. If the assumed noise is half the true noise, intervals are half as wide as they should be, at every $n$: coverage $2\Phi(1.96/2) - 1 = 67\,\%$.
- With a wrong mean function the bias stays while the width shrinks, and coverage of the intended quantity tends to zero.

A posterior is conditional on the model. It contains no allowance for the model being wrong. Checks against data the model did not see (Week 1.11) and explicit discrepancy terms (Semester 2) are the remedies, and assumption B3 is a case in point: a noisy reference biases the gain whatever the prior (Week 1.6).

> **Why?** More data makes a wrong model's intervals worse, not better. Explain why this is not a paradox.

## 8. Worked example

Four levels, $\sigma = 30$ DN, prior offset $0 \pm 50$ DN and gain $300 \pm 30$.

1. $X^\top X/\sigma^2$ has entries $4/900$, $420/900$, $48\,600/900$. Adding the prior precisions $1/2500$ and $1/900$ and inverting: $\mathrm{sd}(\alpha) = 35.1$ DN, $\mathrm{sd}(\beta) = 0.332$, correlation $-0.912$.
2. The prior on the offset matters (35 against 49 without it); the prior on the gain does not (30 against 0.45 from the data).
3. Radiance from a flight signal of 30 620 DN, $L \approx 100$: $u^2(L) = \big(V_{\alpha\alpha} + 2LV_{\alpha\beta} + L^2V_{\beta\beta}\big)/\beta^2 = (1232 - 2130 + 1106)/306^2$, so $u(L) = 0.047$, or 0.047 %. Without the covariance term: 0.158 %.
4. Band depth: prior 1 % from a model, one pixel-frame of a panel 0.556 %. The requirement of 0.147 % needs 14 pixel-frames with the prior and 15 without: the prior is worth one pixel-frame.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| B1, known noise | Estimate it (section 6) or give it a prior: Student-$t$ predictive |
| B1, Gaussian noise | Outliers pull the line; heavy-tailed likelihoods lose conjugacy (Part D) |
| B2, prior right on average | Fixed-truth coverage suffers in proportion to the prior's weight |
| B3, exact regressor | Attenuation (Week 1.6); more data does not help |
| Model contains the truth | Section 7 |

## 10. Common misconceptions

1. *"A prior makes the result subjective, a flat prior makes it objective."* A flat prior is a choice too, and flat in one parametrisation is not flat in another.
2. *"The posterior probability that the model is right is…"* The evidence compares the models on the table; all may be wrong.
3. *"A 95 % credible interval covers the true value 95 % of the time."* On average over the prior. For one fixed truth, only asymptotically and only if the model is right.
4. *"With enough data the prior does not matter."* For estimation, under regularity. For model comparison the prior width always matters.
5. *"The gain is 306 ± 0.33 and the offset 16 ± 35."* Without the correlation of $-0.91$ that statement overstates the radiance uncertainty three-fold in the calibrated range.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Conjugate update | natural parameters add | exponential family, conjugate prior |
| Normal–normal | precisions add; precision-weighted mean | known variance |
| Linear regression | $V_N^{-1} = V_0^{-1} + X^\top\Sigma^{-1}X$; $\mathbf m_N = V_N(V_0^{-1}\mathbf m_0 + X^\top\Sigma^{-1}\mathbf y)$ | B1–B3 |
| Predictive | variance $\sigma_\ast^2 + \mathbf x_\ast^\top V_N\mathbf x_\ast$ | same |
| Evidence | $\mathbf y \sim \mathcal N(X\mathbf m_0, \Sigma + XV_0X^\top)$ | same |
| Evidence maximisation | $a = \gamma/\mathbf m_N^\top\mathbf m_N$, $\sigma^2 = \text{RSS}/(N - \gamma)$ | isotropic prior and noise |
| Bernstein–von Mises | posterior $\to \mathcal N(\hat\theta_\text{ML}, I_n^{-1})$ | correct, regular, finite-dimensional model |

- Linear regression, evidence and its maximisation: Bishop, *Pattern Recognition and Machine Learning*, sections 3.3–3.5; Murphy, *Probabilistic Machine Learning: An Introduction*, chapter 11.
- Occam factor: MacKay, *Information Theory, Inference, and Learning Algorithms*, chapter 28.
- Bernstein–von Mises and misspecification: van der Vaart, *Asymptotic Statistics*, chapter 10; Kleijn & van der Vaart, Electronic Journal of Statistics 6 (2012).
- Numbers of this week: `tests/test_solutions.py` in this folder.
