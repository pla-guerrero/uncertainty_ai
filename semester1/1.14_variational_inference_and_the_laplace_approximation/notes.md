# Week 1.14 — Variational inference and the Laplace approximation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta \in \mathbb R^d$ all unknowns (parameters and latent variables); $y$ data; $p(y, \theta)$ the joint density; $q(\theta)$ an approximating density from a family $\mathcal Q$, with parameters $\lambda$; $\mathcal L(q)$ the evidence lower bound (ELBO); $\mathbb H[q] = -\mathbb E_q\log q$ the entropy; $\Lambda$ a precision matrix; $f(\theta) = -\log p(y, \theta)$; $\hat\theta$ its minimiser (the mode); $H = \nabla^2 f(\hat\theta)$ the Hessian there; $\mathcal I(\theta)$ the Fisher information; $J$ a Jacobian; $\ell = \log p(y, \cdot)$. Logarithms are natural; units are nats.

## 1. The problem

The posterior $p(\theta \mid y) = p(y, \theta)/p(y)$ needs the evidence $p(y) = \int p(y, \theta)\,d\theta$, an integral that is available in closed form only for conjugate models (Week 1.9). Sampling (Week 1.13) avoids the integral and is exact in the limit of many draws. This week replaces integration by optimisation: choose a family of tractable densities and find the member closest to the posterior, or expand the log density around its maximum. Both are fast and deterministic, and both are biased. The bias has a structure that can be derived, and the purpose of the week is to know, before running anything, what each approximation will get wrong.

## 2. Result 1: the evidence lower bound and its three forms

**Assumptions.** **V1** $q(\theta) = 0$ wherever $p(\theta \mid y) = 0$. **V2** The expectations below exist.

**Claim.** For every such $q$, with $\mathcal L(q) = \mathbb E_q\big[\log p(y, \theta) - \log q(\theta)\big]$,

$$\mathcal L(q) \;=\; \underbrace{\log p(y) - \mathrm{KL}\big(q \,\|\, p(\theta \mid y)\big)}_{\text{(a) evidence minus gap}} \;=\; \underbrace{\mathbb E_q\big[\log p(y \mid \theta)\big] - \mathrm{KL}\big(q \,\|\, p(\theta)\big)}_{\text{(b) fit minus complexity}} \;=\; \underbrace{\mathbb E_q\big[\log p(y, \theta)\big] + \mathbb H[q]}_{\text{(c) energy plus entropy}} .$$

Hence $\mathcal L(q) \le \log p(y)$, with equality only for $q = p(\theta \mid y)$, and maximising $\mathcal L$ over $\mathcal Q$ is minimising $\mathrm{KL}(q \,\|\, p(\theta \mid y))$ over $\mathcal Q$.

*Derivation.* Start from the divergence that cannot be computed and insert $p(\theta \mid y) = p(y, \theta)/p(y)$:

$$\mathrm{KL}\big(q \,\|\, p(\theta \mid y)\big) = \mathbb E_q\big[\log q(\theta) - \log p(y, \theta)\big] + \log p(y) = -\mathcal L(q) + \log p(y),$$

because $\log p(y)$ does not depend on $\theta$. This is (a). In the definition of $\mathcal L$ write $\log p(y, \theta) = \log p(y \mid \theta) + \log p(\theta)$ and collect $\mathbb E_q[\log p(\theta) - \log q(\theta)] = -\mathrm{KL}(q \,\|\, p(\theta))$: this is (b). Separate $-\mathbb E_q\log q = \mathbb H[q]$ instead: this is (c). The bound and the condition for equality are Gibbs' inequality (Week 1.11). $\qquad\blacksquare$

**Reading it.**

- (a) says what is being optimised. The evidence does not depend on $q$, so for one model and one data set a higher ELBO is a smaller divergence. The ELBO ranks families without a reference solution; it does not say how large the remaining gap is.
- (b) is a regularised fit: explain the data, and pay for every nat by which $q$ departs from the prior. The same expression returns as the training loss of Bayesian neural networks and variational autoencoders.
- (c) is what is computed: it needs only the unnormalised joint density.
- The same bound follows in one line from Jensen's inequality: $\log p(y) = \log\mathbb E_q[p(y, \theta)/q(\theta)] \ge \mathbb E_q[\log(p(y, \theta)/q(\theta))]$.

> **Why?** Maximise only the first term of form (c) over all densities $q$. What is the result? What does the entropy term change, and why is there no free coefficient in front of it?

## 3. Result 2: the direction of the divergence

The divergence is not symmetric (Week 1.11). $\mathrm{KL}(q \,\|\, p)$ averages $\log(q/p)$ under $q$: it is infinite if $q$ has mass where $p$ has none, and indifferent to regions of $p$ that $q$ does not reach. $\mathrm{KL}(p \,\|\, q)$ averages under $p$: every region where $p$ has mass must be covered.

**Claim.** Among normal densities $q = \mathcal N(m, S)$, $\mathrm{KL}(p \,\|\, q)$ is minimal for $m = \mathbb E_p[\theta]$ and $S = \mathrm{Cov}_p(\theta)$: moment matching.

*Derivation.* $\mathrm{KL}(p \,\|\, q) = -\mathbb H[p] - \mathbb E_p\log q$, and with $\bar m$, $C$ the mean and covariance of $p$,

$$-\mathbb E_p\log q = \tfrac12\log\lvert 2\pi S\rvert + \tfrac12\,\mathrm{tr}\Big(S^{-1}\big[C + (\bar m - m)(\bar m - m)^\top\big]\Big) .$$

The second term is smallest at $m = \bar m$. Then the derivative with respect to $S^{-1}$ is $-\tfrac12 S + \tfrac12 C$, which vanishes at $S = C$. $\qquad\blacksquare$

The forward direction gives the right moments, but needs expectations under the posterior, which are the unknown. Variational inference uses the reverse direction because form (c) needs expectations under $q$ only. The price is the subject of the next section. For the posterior of $\log\tau$ in the lab (skewed, with a long lower tail) the three normals have standard deviations 0.43 (Laplace), 0.49 (reverse) and 0.65 (forward, the true value).

## 4. Result 3: mean-field, and why it underestimates variance

The **mean-field** family is the set of products $q(\theta) = \prod_i q_i(\theta_i)$.

**Claim (coordinate update).** With the other factors fixed, $\mathcal L$ is maximal over $q_i$ at

$$\log q_i^\ast(\theta_i) = \mathbb E_{-i}\big[\log p(y, \theta)\big] + \text{const},$$

where $\mathbb E_{-i}$ is the expectation over all factors except the $i$-th.

*Derivation.* As a function of $q_i$, form (c) is $\int q_i(\theta_i)\,\mathbb E_{-i}[\log p(y, \theta)]\,d\theta_i + \mathbb H[q_i] + \text{const}$. Define $\tilde q_i \propto \exp\mathbb E_{-i}[\log p(y, \theta)]$. Then $\mathcal L = -\mathrm{KL}(q_i \,\|\, \tilde q_i) + \text{const}$, which is maximal at $q_i = \tilde q_i$. $\qquad\blacksquare$

**Claim (normal target).** For $p(\theta \mid y) = \mathcal N(\mu, \Lambda^{-1})$ the update gives

$$q_i^\ast = \mathcal N\Big(m_i,\ \frac{1}{\Lambda_{ii}}\Big), \qquad m_i = \mu_i - \frac{1}{\Lambda_{ii}}\sum_{j \ne i}\Lambda_{ij}\,(m_j - \mu_j),$$

with fixed point $m = \mu$. The variance $1/\Lambda_{ii}$ is the **conditional** variance of $\theta_i$ given the others; it is never larger than the marginal variance $\Sigma_{ii}$, and in two dimensions $\dfrac{1/\Lambda_{ii}}{\Sigma_{ii}} = 1 - \rho^2$.

*Derivation.* The terms of $-\tfrac12(\theta - \mu)^\top\Lambda(\theta - \mu)$ that contain $\theta_i$ are $-\tfrac12\Lambda_{ii}\theta_i^2 + \theta_i\big[\Lambda_{ii}\mu_i - \sum_{j \ne i}\Lambda_{ij}(\theta_j - \mu_j)\big]$. The expectation over the other factors replaces $\theta_j$ by $m_j$. The result is quadratic in $\theta_i$ with coefficient $-\tfrac12\Lambda_{ii}$: a normal density with precision $\Lambda_{ii}$ and the stated mean. For $d = 2$, $\Sigma_{11} = \Lambda_{22}/\lvert\Lambda\rvert$, so $(1/\Lambda_{11})/\Sigma_{11} = \lvert\Lambda\rvert/(\Lambda_{11}\Lambda_{22}) = 1 - \Lambda_{12}^2/(\Lambda_{11}\Lambda_{22}) = 1 - \rho^2$. In general $1/\Lambda_{ii} = \Sigma_{ii} - \Sigma_{i,-i}\Sigma_{-i,-i}^{-1}\Sigma_{-i,i}$, the Schur complement, which is the conditional variance. $\qquad\blacksquare$

**Reading it.**

- The product family cannot represent correlation, and the reverse divergence forbids mass outside the posterior's ridge. The optimum fits inside the ridge: right means, conditional widths.
- The gap is $\mathrm{KL}(q^\ast \,\|\, p) = \tfrac12\log\big(\prod_i\Lambda_{ii}/\lvert\Lambda\rvert\big)$; in two dimensions $-\tfrac12\log(1 - \rho^2)$.
- Each sweep of the update multiplies the error of the means by $\rho^2$ in two dimensions: strong correlation makes mean-field both wrong and slow.
- The statement is about marginals. A function of several parameters can come out too wide: the product is too narrow along the ridge and too wide across it (section 9).
- The result depends on the coordinates. A linear change of variables that removes the correlation makes the product family exact.

**A hierarchy with known $\tau$.** In the model of Week 1.10, $y_j \sim \mathcal N(\theta_j, s^2)$, $\theta_j \sim \mathcal N(\mu, \tau^2)$, $j = 1, \dots, J$, flat prior on $\mu$, the true posterior variance of $\mu$ is $(s^2 + \tau^2)/J$. In the coordinates $(\mu, \theta_1, \dots, \theta_J)$ the precision of $\mu$ is $\Lambda_{\mu\mu} = J/\tau^2$, so mean-field gives $\tau^2/J$: a variance ratio of $1 - B$ with $B = s^2/(s^2 + \tau^2)$. In the **non-centred** coordinates $(\mu, \eta_1, \dots, \eta_J)$, $\theta_j = \mu + \tau\eta_j$, the likelihood $\mathcal N(y_j; \mu + \tau\eta_j, s^2)$ gives $\Lambda_{\mu\mu} = J/s^2$ and mean-field gives $s^2/J$: a ratio of $B$. The standard deviation of $\mu$ is too small by $\sqrt{1 - B}$ in one set of coordinates and by $\sqrt B$ in the other. Precisely measured groups ($B \to 0$) suit the first, noisy groups ($B \to 1$) the second.

## 5. Result 4: gradients of the ELBO

Outside conjugate models the coordinate update has no closed form, and $\mathcal L(\lambda)$ is maximised by stochastic gradient ascent. The difficulty is that the parameters sit in the distribution over which the expectation is taken.

**Claim.** For a function $g$ that does not depend on $\lambda$:

- **score function**: $\nabla_\lambda\,\mathbb E_{q_\lambda}[g(\theta)] = \mathbb E_{q_\lambda}\big[g(\theta)\,\nabla_\lambda\log q_\lambda(\theta)\big]$;
- **reparametrisation**: if $\theta = T(\varepsilon, \lambda)$ with $\varepsilon \sim p_0$ free of $\lambda$ and $T$, $g$ differentiable, then $\nabla_\lambda\,\mathbb E_{q_\lambda}[g(\theta)] = \mathbb E_{p_0}\big[(\partial T/\partial\lambda)^\top\nabla_\theta g\big(T(\varepsilon, \lambda)\big)\big]$.

*Derivation.* First: differentiate under the integral and use $\nabla_\lambda q_\lambda = q_\lambda\nabla_\lambda\log q_\lambda$. Second: $\mathbb E_{q_\lambda}[g(\theta)] = \mathbb E_{p_0}[g(T(\varepsilon, \lambda))]$; the distribution no longer depends on $\lambda$, so the derivative passes inside, and the chain rule gives the integrand. $\qquad\blacksquare$

For $q = \mathcal N(m, s^2)$ and $\theta = m + s\varepsilon$, with $\mathcal L = \mathbb E[\ell(m + s\varepsilon)] + \tfrac12\log(2\pi e s^2)$:

$$\frac{\partial\mathcal L}{\partial m} = \mathbb E\big[\ell'(m + s\varepsilon)\big], \qquad \frac{\partial\mathcal L}{\partial\log s} = \mathbb E\big[\ell'(m + s\varepsilon)\,s\varepsilon\big] + 1 .$$

By Stein's lemma (Week 1.10), $\mathbb E[\varepsilon\,\ell'(m + s\varepsilon)] = s\,\mathbb E[\ell''(m + s\varepsilon)]$, so the optimum satisfies

$$\mathbb E_q[\ell'(\theta)] = 0, \qquad \frac{1}{s^2} = -\mathbb E_q[\ell''(\theta)] .$$

The variational normal matches the gradient and the curvature of the log joint **on average over its own width**.

- Both estimators are unbiased. The reparametrisation estimator uses the derivative of the log joint and usually has the lower variance (18 times lower at the starting point of the lab's optimisation); it needs a continuous $\theta$ and a differentiable model. The score-function estimator needs neither, and needs variance reduction to be usable (problem P5).
- The log likelihood in $\ell$ is a sum over observations and can be replaced by a rescaled random subset. Variational inference then costs a few observations per step, which is why it is the method that scales to large data and large models.

## 6. Result 5: the Laplace approximation and the Laplace evidence

**Assumptions.** **L1** $f(\theta) = -\log p(y, \theta)$ has a minimum $\hat\theta$ in the interior of the parameter space. **L2** $f$ is twice continuously differentiable near $\hat\theta$ and $H = \nabla^2 f(\hat\theta)$ is positive definite. **L3** The posterior mass lies where the quadratic expansion is accurate.

**Claim.**

$$p(\theta \mid y) \approx \mathcal N\big(\hat\theta, H^{-1}\big), \qquad \log p(y) \approx \log p(y \mid \hat\theta) + \log p(\hat\theta) + \frac d2\log 2\pi - \frac12\log\lvert H\rvert .$$

*Derivation.* The gradient vanishes at $\hat\theta$, so $f(\theta) = f(\hat\theta) + \tfrac12(\theta - \hat\theta)^\top H(\theta - \hat\theta) + O(\lVert\theta - \hat\theta\rVert^3)$. Dropping the remainder, $p(y, \theta) \approx e^{-f(\hat\theta)}\exp\big[-\tfrac12(\theta - \hat\theta)^\top H(\theta - \hat\theta)\big]$. The Gaussian integral gives $p(y) \approx e^{-f(\hat\theta)}(2\pi)^{d/2}\lvert H\rvert^{-1/2}$; its logarithm is the second formula, and the ratio $p(y, \theta)/p(y)$ is the first. $\qquad\blacksquare$

**Reading it.**

- The last two terms are the Occam factor of Week 1.9, $\log(\text{posterior volume}/\text{prior volume})$ once $\log p(\hat\theta)$ is added. With $n$ independent observations $H$ grows like $n$, so $\log p(y) \approx \log p(y \mid \hat\theta) - \tfrac d2\log n + O(1)$: the Bayesian information criterion.
- Bernstein–von Mises (Week 1.9) is the guarantee: for a regular model the posterior becomes normal as $n$ grows, and the relative error of the Laplace evidence is of order $1/n$. For small $n$ there is no guarantee.
- Compare with section 5: Laplace takes $1/s^2 = -\ell''(\hat\theta)$ at one point, the variational normal takes the average of $-\ell''$ under $q$. Laplace is local.
- It is not invariant. Under $\phi = g(\theta)$ the density is multiplied by $\lvert d\theta/d\phi\rvert$, which moves the mode and changes the curvature. For a Gamma posterior the Laplace evidence in $x$ is Stirling's formula for $\Gamma(a)$ and in $\log x$ a different, better one (problems P2, P4).

> **Why?** The posterior of $\tau$ has one Laplace approximation in $\tau$ and another in $\log\tau$; the mean-field fit of the calibration line changed when the levels were centred. The exact posterior does not care about coordinates. What, precisely, is not invariant in each case?

## 7. Result 6: Hessian, Fisher information and Gauss–Newton

Let the likelihood depend on $\theta$ through model outputs $\mathbf f(\theta) \in \mathbb R^n$ (a forward model, a network): $-\log p(y \mid \theta) = c\big(\mathbf f(\theta)\big)$. Write $J = \partial\mathbf f/\partial\theta$, $\mathbf r = \partial c/\partial\mathbf f$ and $\Lambda_f = \partial^2 c/\partial\mathbf f\,\partial\mathbf f^\top$.

**Claim.**

$$\nabla^2_\theta\big(-\log p(y \mid \theta)\big) = \underbrace{J^\top\Lambda_f\,J}_{G:\ \text{generalised Gauss–Newton}} + \sum_{k=1}^n r_k\,\nabla^2_\theta f_k, \qquad \mathcal I(\theta) = J^\top\,\mathbb E_y[\Lambda_f]\,J .$$

If $\Lambda_f$ does not depend on $y$ (normal noise with known covariance, $\Lambda_f = \Sigma^{-1}$; any exponential family with $\mathbf f$ as natural parameter), then $G = \mathcal I(\theta)$ exactly.

*Derivation.* By the chain rule $\partial c/\partial\theta_a = \sum_k r_k\,\partial f_k/\partial\theta_a$. Differentiating again, the derivative of $r_k$ gives $\sum_{k,l}(\partial f_k/\partial\theta_a)(\Lambda_f)_{kl}(\partial f_l/\partial\theta_b)$ and the derivative of $\partial f_k/\partial\theta_a$ gives $\sum_k r_k\,\partial^2 f_k/\partial\theta_a\partial\theta_b$. The Fisher information is the expectation of this Hessian over $y \sim p(\cdot \mid \theta)$; $\mathbb E_y[r_k] = 0$ because $\mathbf r$ is minus the score with respect to $\mathbf f$, which has mean zero. $\qquad\blacksquare$

- $G$ is positive semi-definite whenever $\Lambda_f$ is; the full Hessian need not be, away from the mode. $G$ needs first derivatives of the model only.
- The term dropped is the residuals times the curvature of the model. It vanishes for a linear model, and it is small when the fit is good.
- Laplace with $G$ plus the prior precision is the exact posterior of the model **linearised** at $\hat\theta$: the formula $V_N = (V_0^{-1} + X^\top\Sigma^{-1}X)^{-1}$ of Week 1.9 with $X = J$. It is also the retrieval covariance of optimal estimation in atmospheric sounding, and the law of propagation of Week 1.1 read backwards.

## 8. Flexible families

The restriction to a product can be lifted at a cost. A full-covariance normal has $d(d + 3)/2$ parameters and removes the correlation error of section 4, but it is still one covariance for the whole space and cannot follow a funnel. Mixtures add modes. A **normalising flow** pushes a simple draw $\varepsilon$ through an invertible differentiable map $T_\lambda$; the density follows from the change of variables and the entropy is $\mathbb H[p_0] + \mathbb E\log\lvert\det\partial T/\partial\varepsilon\rvert$, so form (c) and the reparametrisation gradient apply unchanged. In the lab, two extra parameters (skewness and tail weight) reduce the gap for $\log\tau$ from 0.040 to 0.012 nats. A richer family narrows the gap and makes the optimisation harder; the draws of any $q$ can also be reweighted towards the posterior by importance sampling (Week 1.13), and the spread of the weights is a diagnostic.

## 9. Worked example

**The calibration line of Week 1.9** (levels 60 to 150, $\sigma = 30$ DN, prior offset $0 \pm 50$ DN, gain $300 \pm 30$).

1. $\Lambda_{\alpha\alpha} = 4/900 + 1/2500 = 0.004844$ and $\Lambda_{\beta\beta} = 48\,600/900 + 1/900 = 54.001$. Mean-field standard deviations: $0.004844^{-1/2} = 14.4$ DN and $54.001^{-1/2} = 0.136$, against 35.1 DN and 0.332. The ratio is $\sqrt{1 - 0.912^2} = 0.41$ for both.
2. Radiance near $L = 100$, $u^2(L) = (V_{\alpha\alpha} + 2LV_{\alpha\beta} + L^2V_{\beta\beta})/\beta^2$: exact $(1232 - 2130 + 1105)/306^2$, $u(L) = 0.047\,\%$. Mean-field: $(206 + 0 + 185)/306^2$, $u(L) = 0.065\,\%$. The true marginals without the covariance: 0.158 %. Mean-field is 2.4 times too narrow in each parameter and 37 % too wide in the radiance.
3. Convergence: the error of the means shrinks by $\rho^2 = 0.83$ per sweep; from two standard deviations to 1 % of one takes 29 sweeps.

**The between-session standard deviation** (eight simulated sessions of the lab; exact posterior of $\tau$ on a grid: mean 0.221 %, standard deviation 0.112 %, 95 % quantile 0.425 %).

4. Laplace in $\tau$: $\mathcal N(0.182, 0.085^2)$. It puts 1.6 % of its mass at $\tau < 0$, its 95 % quantile is 0.322, and its evidence is 0.89 of the exact value.
5. Laplace in $\log\tau$: mode at $\tau = 0.221$, standard deviation 0.426 in the logarithm, 95 % quantile 0.447, evidence 0.90 of the exact value.
6. Variational normal in $\log\tau$: $m = -1.598$, $s = 0.485$, gap 0.040 nats, 95 % quantile 0.449. The moment-matched normal ($-1.668$, $0.648$) gives 0.548: the right variance of $\log\tau$ and the worst upper quantile of $\tau$.
7. All ten unknowns. The mean-field optimum has a standard deviation of $\tau$ that is 0.60 of the exact one and of $\mu$ 0.77, with a gap of 0.85 nats. The joint density in non-centred coordinates has its mode at $\tau = 0.68$; the Laplace approximation there gives standard deviations of $\log\tau$ and $\mu$ of 0.44 and 0.24 (exact: 0.65 and 0.107) and an evidence forty times too small. In centred coordinates the joint density grows like $\tau^{-7}$ as $\tau \to 0$ along $\theta_j = \mu$: there is no mode.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| The family contains something close to the posterior | A gap remains; compare families by their ELBO, and check the summaries that matter against a sampler |
| Posterior close to a product in the chosen coordinates | Conditional instead of marginal widths; change coordinates or use a full covariance |
| One covariance fits the whole posterior | Funnels: the spread of a scale parameter is lost (0.60 in the lab), with either normal family |
| L1, an interior mode exists | Centred hierarchies have none; scale parameters pile up at the boundary |
| L3, the mass is near the mode | In many dimensions the mode can be far from the mass; the Laplace evidence can be wrong by orders of magnitude |
| Differentiable log joint, continuous unknowns | No reparametrisation gradient; sum the discrete unknowns out or use the score-function estimator |
| The model is right | All of the above approximate a posterior that is itself conditional on the model (Week 1.9) |

## 11. Common misconceptions

1. *"Variational inference underestimates uncertainty."* It underestimates marginal variances of correlated parameters. A derived quantity can come out too wide (the radiance, by 37 %) or right by the compensation of two errors (the next session's predictive standard deviation in the lab).
2. *"The ELBO is the evidence."* It is smaller by an unknown gap that differs between models: 0.89 nats for the two-parameter line under mean-field. Differences of ELBOs are not log Bayes factors.
3. *"The Laplace approximation is the closest normal."* It is closest in no divergence. It matches one point and its curvature, in one set of coordinates.
4. *"Mode and Hessian are a cheap posterior for any model."* Not for hierarchical models: the joint mode may not exist, or may sit where almost no mass is.
5. *"A full covariance matrix fixes mean-field."* It fixes linear correlation. The dependence of a width on a scale parameter is not linear correlation.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| ELBO | $\mathcal L = \log p(y) - \mathrm{KL}(q\,\|\,\text{post}) = \mathbb E_q\log p(y \mid \theta) - \mathrm{KL}(q\,\|\,\text{prior}) = \mathbb E_q\log p(y, \theta) + \mathbb H[q]$ | V1, V2 |
| Forward direction | $\min_q\mathrm{KL}(p\,\|\,q)$ over normals matches mean and covariance | moments of $p$ exist |
| Mean-field update | $\log q_i^\ast = \mathbb E_{-i}\log p(y, \theta) + \text{const}$ | product family |
| Mean-field on a normal | variance $1/\Lambda_{ii}$; ratio $1 - \rho^2$ in two dimensions; gap $\tfrac12\log(\prod\Lambda_{ii}/\lvert\Lambda\rvert)$ | normal target |
| Hierarchy, known $\tau$ | variance of $\mu$ too small by $1 - B$ (centred), $B$ (non-centred) | normal–normal model |
| Gradients | score function; reparametrisation $\theta = T(\varepsilon, \lambda)$ | differentiable $T$, $\ell$ for the second |
| Variational normal | $\mathbb E_q\ell' = 0$, $1/s^2 = -\mathbb E_q\ell''$ | Stein's lemma |
| Laplace | $\mathcal N(\hat\theta, H^{-1})$; $\log p(y) \approx -f(\hat\theta) + \tfrac d2\log 2\pi - \tfrac12\log\lvert H\rvert$ | L1–L3 |
| Curvature | Hessian $= J^\top\Lambda_f J + \sum_k r_k\nabla^2 f_k$; first term $=$ Fisher if $\Lambda_f$ is free of $y$ | chain rule |

## 13. Cross-checks

- ELBO, mean-field, the two directions of the divergence: Blei, Kucukelbir & McAuliffe, *Variational inference: a review for statisticians* (arXiv:1601.00670); Bishop, *Pattern Recognition and Machine Learning*, chapter 10; Krause & Hübotter, *Probabilistic Artificial Intelligence* (arXiv:2502.05244), chapter 5.
- Laplace approximation and Laplace evidence: Bishop, chapter 4 (the section on the Laplace approximation); MacKay, *Information Theory, Inference, and Learning Algorithms*, chapters 27 and 28. Nested Laplace approximations for latent Gaussian models: Rue, Martino & Chopin, Journal of the Royal Statistical Society B 71 (2009).
- Reparametrisation gradient: Kingma & Welling, *Auto-encoding variational Bayes* (arXiv:1312.6114). Automatic guides in unconstrained coordinates: Kucukelbir et al., Journal of Machine Learning Research 18 (2017). The stationarity conditions of the variational normal: Opper & Archambeau, Neural Computation 21 (2009).
- Fisher information, Gauss–Newton and their relation: Martens, Journal of Machine Learning Research 21 (2020). The linearised retrieval covariance: Rodgers, *Inverse Methods for Atmospheric Sounding* (2000).
- Numbers of this week: `tests/test_solutions.py` in this folder.
