# Week 2.7 — Generalised Bayes, misspecification, PAC-Bayes

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\pi$ prior; $\rho$ any probability distribution on the parameter $\theta$; $\ell(\theta, y)$ loss of $\theta$ on one observation; $L_n(\theta) = \sum_{i \le n}\ell(\theta, y_i)$ total loss, $r_n = L_n/n$ empirical risk; $R(\theta) = \mathbb E\,\ell(\theta, Y)$ risk, $\theta^\ast$ its minimiser; $\eta > 0$ learning rate, $\lambda = \eta n$; $Z$ normalising constant; $A$, $B$ curvature and score variance (Week 1.3); $\mathrm{KL}$ Kullback–Leibler divergence, $\mathrm{kl}(q\,\|\,p)$ the same between Bernoulli distributions; $\delta$ the probability with which a bound may fail; $z = 1.96$. In this week $r_n$ and $R$ are risks; the reflectance appears only inside $rE_\text{in}/\pi$.

The flight of sections 4, 5 and 7 uses the teaching model of `uqcourse.spectra` and assumed noise levels and heights. Its numbers show the structure of the problem and are not those of an instrument.

## 1. The problem

Week 1.9 ended with a warning: the posterior of a wrong model concentrates on the best-fitting parameter, the pseudo-true value, with a width that comes from the model and not from the data. Week 2.6 answered by enlarging the model. This week asks what can be done, and what can be promised, when the model stays wrong.

1. Which problem does Bayes' rule solve? Once it is written as an optimisation, its parts can be changed on purpose (section 2).
2. What does one extra number, the learning rate, repair, and how is it chosen (sections 3 to 5)?
3. Is there any frequentist statement about a posterior that assumes nothing about the model (section 6)?

## 2. Result 1: the Donsker–Varadhan formula and the Gibbs posterior

**Assumptions.** **D1** $\pi$ is a probability distribution on $\Theta$. **D2** $h: \Theta \to \mathbb R$ is measurable and bounded above. Then $e^h$ and $|h|e^h$ are bounded, and $Z = \int e^h\,d\pi \in (0, \infty)$. Below, $\rho$ ranges over probability distributions with $\mathrm{KL}(\rho\,\|\,\pi) < \infty$ and $\mathbb E_\rho|h| < \infty$; a $\rho$ that puts mass where $\pi$ puts none has infinite divergence and never wins.

**Claim.**

$$\log\int e^{h}\,d\pi = \sup_\rho\Big\{\mathbb E_\rho[h] - \mathrm{KL}(\rho\,\|\,\pi)\Big\},$$

and the supremum is attained by exactly one distribution, $\rho_h$ with density $d\rho_h/d\pi = e^{h}/Z$.

*Derivation.* Let $g = d\rho/d\pi$ be the density of $\rho$ with respect to the prior, so that $\mathrm{KL}(\rho\,\|\,\pi) = \mathbb E_\rho[\log g]$. The density of $\rho_h$ with respect to $\pi$ is $e^h/Z$, which is positive everywhere; hence $\rho$ has the density $g\,Z\,e^{-h}$ with respect to $\rho_h$, and

$$\mathrm{KL}(\rho\,\|\,\rho_h) = \mathbb E_\rho\big[\log g + \log Z - h\big] = \mathrm{KL}(\rho\,\|\,\pi) - \mathbb E_\rho[h] + \log Z .$$

The expectation may be split because each of the three terms is finite. Rearranged,

$$\mathbb E_\rho[h] - \mathrm{KL}(\rho\,\|\,\pi) = \log Z - \mathrm{KL}(\rho\,\|\,\rho_h) .$$

By Gibbs' inequality (Week 1.11) the last term is non-negative and vanishes only for $\rho = \rho_h$. So the left side is at most $\log Z$ for every $\rho$, and equals it only at $\rho_h$. The distribution $\rho_h$ is itself admitted: $\mathbb E_{\rho_h}|h| = \int |h|e^h d\pi/Z < \infty$ by D2, and its divergence from the prior, $\mathbb E_{\rho_h}[h] - \log Z$, is finite. $\qquad\blacksquare$

**Corollary (Gibbs posterior).** Let the loss be bounded below and put $h = -\eta L_n$. Multiplying the identity by $-1/\eta$:

$$\rho_\eta = \arg\min_\rho\underbrace{\Big\{\mathbb E_\rho\big[L_n(\theta)\big] + \frac1\eta\,\mathrm{KL}(\rho\,\|\,\pi)\Big\}}_{J_\eta(\rho)}, \qquad \rho_\eta(d\theta) = \frac{e^{-\eta L_n(\theta)}\,\pi(d\theta)}{Z_\eta},$$

$$\min_\rho J_\eta = -\frac1\eta\log Z_\eta, \qquad J_\eta(\rho) - J_\eta(\rho_\eta) = \frac1\eta\,\mathrm{KL}(\rho\,\|\,\rho_\eta) .$$

**What it means.**

- With $\ell = -\log p(y \mid \theta)$ and $\eta = 1$, $\rho_\eta$ is the Bayes posterior and the minimum is $-\log p(y_{1:n})$, minus the log evidence. Bayes' rule is the solution of an optimisation problem: fit the data on average, and pay for every nat of divergence from the prior.
- The problem has three parts that can be set separately (Knoblauch, Jewson & Damoulas): the **loss**, the **divergence** with its weight $1/\eta$, and the **set of distributions** searched. Bayes' rule is the setting log loss, $\mathrm{KL}$ with weight 1, all distributions. Restricting the set gives variational inference (Week 1.14). This week changes the weight and the loss.
- $\eta \ne 1$ with the log loss is the **power likelihood** or **tempered posterior**, $\propto \pi(\theta)\,p(y \mid \theta)^\eta$. As $\eta \to 0$ the prior is returned; as $\eta \to \infty$, a point mass at the minimiser of the loss.
- With any other loss there is no likelihood at all. The posterior then concentrates on $\theta^\ast = \arg\min R(\theta)$: the pseudo-true value is defined by the loss. For the log score it is the Kullback–Leibler projection of Week 1.9; for another proper score $S$ of Week 1.11 it is the model closest to the truth in the divergence $d_S$.
- Losses add over observations and exponentials multiply, so updating with one data set and then, with the result as prior, with a second gives the same as updating with both. Bissiri, Holmes & Walker argue that this requirement of coherence singles out the exponential form.
- If the loss is not a log likelihood, $\eta$ has the unit of one over the loss. There is then no default value, and $\eta = 1$ means nothing.

> **Why?** The derivation never used that the model is right, nor that the loss is a log likelihood. What, then, is given up when Bayes' rule is replaced by a Gibbs posterior with another loss or another $\eta$?

## 3. Result 2: the learning rate in the normal model

**Claim.** For $f_i \sim \mathcal N(F, s^2)$, $i \le n$, prior $F \sim \mathcal N(m_0, s_0^2)$ and learning rate $\eta$,

$$\rho_\eta = \mathcal N(m_\eta, v_\eta), \qquad \frac1{v_\eta} = \frac1{s_0^2} + \frac{\eta n}{s^2}, \qquad m_\eta = v_\eta\Big(\frac{m_0}{s_0^2} + \frac{\eta n\bar f}{s^2}\Big) .$$

*Derivation.* The exponent of $\pi\,e^{-\eta L_n}$ is $-\eta\sum_i(f_i - F)^2/2s^2 - (F - m_0)^2/2s_0^2$. This is the exponent of Week 1.9 with $s^2$ replaced by $s^2/\eta$; precisions add. $\qquad\blacksquare$

- The learning rate multiplies the number of observations: $n_\text{eff} = \eta n$.
- For the parameter, tempering a normal likelihood is the same as declaring the noise to be $s/\sqrt\eta$. For **prediction** it is not: the predictive of a new frame is $\mathcal N(m_\eta,\ s^2 + v_\eta)$, and the noise term $s^2$ is not touched by $\eta$.
- With a flat prior the centre is $\bar f$ for every $\eta$. Tempering moves no estimate. It changes widths only.

## 4. Result 3: the learning rate that restores coverage, and what it restores

**Assumptions.** **S1** observations independent and identically distributed, from any distribution. **S2** scalar $\theta$; the loss is smooth in $\theta$, and $R$ has a unique interior minimum $\theta^\ast$ with $A = R''(\theta^\ast) > 0$. **S3** $B = \mathbb V\big[\partial_\theta\ell(\theta^\ast, Y)\big] < \infty$. **S4** the prior has a positive continuous density at $\theta^\ast$.

**Claim.** For large $n$: (i) $\hat\theta = \arg\min L_n$ is approximately $\mathcal N\big(\theta^\ast,\ B/(nA^2)\big)$; (ii) $\rho_\eta$ is approximately $\mathcal N\big(\hat\theta,\ 1/(\eta nA)\big)$; (iii) the central 95 % interval of $\rho_\eta$ contains $\theta^\ast$ with probability

$$2\,\Phi\Big(z\sqrt{\eta^\ast/\eta}\Big) - 1, \qquad \eta^\ast = \frac AB .$$

*Derivation.* (i) is the sandwich of Week 1.3: $0 = L_n'(\hat\theta) \approx L_n'(\theta^\ast) + nA(\hat\theta - \theta^\ast)$, and $L_n'(\theta^\ast)$ is a sum of $n$ independent terms with mean $R'(\theta^\ast) = 0$ and variance $B$. (ii) Around its minimum $L_n(\theta) \approx L_n(\hat\theta) + \tfrac12nA(\theta - \hat\theta)^2$, so $e^{-\eta L_n}$ is proportional to a normal density with variance $1/(\eta nA)$; on that scale the prior is constant (S4). (iii) The interval $\hat\theta \pm z/\sqrt{\eta nA}$ contains $\theta^\ast$ when $|\hat\theta - \theta^\ast| \le z/\sqrt{\eta nA}$. Dividing by the standard deviation $\sqrt{B/n}/A$ of (i) turns this into $|Z| \le z\sqrt{A/(\eta B)}$ for a standard normal $Z$. $\qquad\blacksquare$

The steps are heuristic as written; Kleijn & van der Vaart make (ii) rigorous. In the normal model with a flat prior all three are exact, with $A = 1/s^2$, $B = \sigma^2/s^4$ for a true scatter $\sigma$, and

$$\eta^\ast = \frac{s^2}{\sigma^2} = \frac{\text{variance assumed}}{\text{variance present}} .$$

- The camera of Week 1.3 (variance twice the model's) has $\eta^\ast = 1/2$, and 83.4 % at $\eta = 1$. The wrong noise of Week 1.9 (true noise twice the assumed) has $\eta^\ast = 1/4$, and 67 % at $\eta = 1$.
- The tempered posterior with $\eta^\ast$ is the estimate with its sandwich standard error, in Bayesian dress.
- For a vector parameter the posterior covariance is $(\eta nA)^{-1}$ and the sandwich is $A^{-1}BA^{-1}/n$. One number matches a matrix only if $B \propto A$. Otherwise it can match one direction, or a scalar summary.

**What is restored is the coverage of $\theta^\ast$.** Let the quantity wanted be $\theta_0 = \theta^\ast - b$: the wrong model has a bias $b$. With half-width $w = z/\sqrt{\eta nA}$ and $\mathrm{sd} = \sqrt{B/n}/A$, the coverage of $\theta_0$ is $\Phi\big((|b| + w)/\mathrm{sd}\big) - \Phi\big((|b| - w)/\mathrm{sd}\big)$. For 95 % the interval must reach across the bias: $w \approx |b| + 1.645\,\mathrm{sd}$, that is

$$\eta n \approx \frac{z^2}{A\,\big(|b| + 1.645\,\mathrm{sd}\big)^2} \;\longrightarrow\; \frac{z^2}{A\,b^2} \quad (n \to \infty) .$$

The learning rate must fall as $1/n$, and the whole data set counts as a fixed number of observations. In the vocabulary of measurement: the learning rate corrects the statement of **precision**, and has no access to **trueness**.

**The flight.** Frames from 20 to 60 m above the canopy, path omitted from the forward model, assumed frame noise $s = 0.10$ (lab, A3). The omitted absorption shifts every retrieval and, because the height varies, scatters them:

| Quantity | Value |
|---|---|
| Pseudo-true $F^\ast$; bias | 1.135; $-0.365$, or $-24.3\,\%$ of $F$ |
| Scatter from the height; true scatter $\sigma$ of one frame | 0.105; 0.145 |
| $\eta^\ast = s^2/\sigma^2$ | 0.476 |
| Coverage of $F^\ast$ at $\eta = 1$; at $\eta^\ast$ | 82.4 %; 95 % |
| Bias in standard deviations of the mean, $n = 10, 40, 160$ | 8.0, 15.9, 31.9 |
| Coverage of the true $F$ at $\eta = 1$ and at $\eta^\ast$ | 0 |
| $\eta n$ for 95 % coverage of $F$, $n = 10, 40, 160$; limit | 0.198, 0.237, 0.261; 0.288 |

To cover the truth, a flight of any length must be counted as less than a third of one frame. (The lab, with its proper prior, finds 0.19, 0.22 and 0.24.)

> **Why?** A colleague proposes to find, by simulation, the $\eta$ at which the interval covers the true $F$ in 95 % of simulated flights, and to use that $\eta$ on real flights. What has been assumed?

## 5. Choosing the learning rate

| Method | Criterion | What it calibrates |
|---|---|---|
| Information matching (Holmes & Walker; Lyddon, Holmes & Walker) | posterior variance equal to the sandwich variance: $\hat\eta = \hat A/\hat B$ | interval for $\theta^\ast$ |
| Bootstrap calibration (Syring & Martin) | over resamples, the $\eta$-interval contains $\hat\theta$ with the nominal frequency | interval for $\theta^\ast$ |
| Birge ratio (metrology) | $\chi^2$ per degree of freedom equal to 1: $\hat\eta = \nu/\chi^2$ | the same, for a weighted mean |
| Prediction (SafeBayes of Grünwald & van Ommen; leave-one-out) | log score of predictions of held-out data | predictive of the next observation |
| Minimising a PAC-Bayes bound (section 6) | guaranteed risk | worst-case risk; $\lambda \propto \sqrt n$ |

In the normal model the first three give $\hat\eta = s^2/\hat\sigma^2$ and agree. The fourth does not.

**Claim.** In the normal model with a flat prior and $R_\sigma = \sigma^2/s^2 > 1$, the expected logarithmic score of the tempered predictive is best at

$$\eta_\text{pred} = \frac{1}{n(R_\sigma - 1) + R_\sigma} .$$

*Derivation.* The predictive is $\mathcal N(\bar f, v)$ with $v = s^2\big(1 + 1/(\eta n)\big)$. A new frame and $\bar f$ are independent with variances $\sigma^2$ and $\sigma^2/n$, so $\mathbb E(f - \bar f)^2 = \sigma^2(1 + 1/n)$. The expected score $\tfrac12\log(2\pi v) + \sigma^2(1 + 1/n)/(2v)$ is smallest at $v = \sigma^2(1 + 1/n)$. Equating the two expressions for $v$: $1/(\eta n) = R_\sigma(1 + 1/n) - 1$. $\qquad\blacksquare$

For the flight with $n = 40$: $\eta_\text{pred} = 0.0217$ (0.0222 for leave-one-out, which fits 39 frames), against $\eta^\ast = 0.476$. Both are correct. The predictive has a noise term fixed at $s^2$, less than half of what is present, and the only way $\eta$ can supply the rest is by inflating the parameter term until it stands in for the missing scatter. The interval for $F^\ast$ is then 4.7 times wider than needed. **A learning rate is defined relative to a purpose**, and one number cannot repair the width of the parameter and the width of the predictive at once. A scale parameter in the model can.

Every method in the table sees the data and nothing else. The data contain the scatter that the omitted physics causes and no trace of the shift it causes. All of them calibrate against $\theta^\ast$; none sees $b$.

## 6. Result 4: a PAC-Bayes bound

**Assumptions.** **P1** $y_1, \dots, y_n$ independent and identically distributed, from any distribution. **P2** $0 \le \ell \le 1$. **P3** the prior $\pi$ does not depend on the sample. **P4** $\lambda > 0$ is fixed before the sample is seen.

**Claim (Catoni's form).** With probability at least $1 - \delta$ over the sample, simultaneously for all distributions $\rho$ on $\Theta$,

$$\mathbb E_\rho\big[R(\theta)\big] \le \mathbb E_\rho\big[r_n(\theta)\big] + \frac{\lambda}{8n} + \frac{\mathrm{KL}(\rho\,\|\,\pi) + \log(1/\delta)}{\lambda} .$$

*Derivation.* Four steps.

1. *One parameter.* Fix $\theta$. The variables $U_i = R(\theta) - \ell(\theta, y_i)$ are independent, have mean zero and lie in an interval of length 1 (P1, P2). By Hoeffding's lemma (Week 1.2), $\mathbb E\,e^{tU_i} \le e^{t^2/8}$. With $t = \lambda/n$ and independence, $\mathbb E\,e^{\lambda(R(\theta) - r_n(\theta))} = \prod_i\mathbb E\,e^{(\lambda/n)U_i} \le e^{\lambda^2/(8n)}$.
2. *All parameters, weighted by the prior.* Integrate over $\pi$ and exchange the two integrals. The integrand is non-negative (Tonelli), and $\pi$ is the same for every sample (P3): $\ \mathbb E\int e^{\lambda(R - r_n) - \lambda^2/(8n)}\,d\pi \le 1$.
3. *Change of measure.* By Result 1 with $h = \lambda(R - r_n)$, which is bounded, the integral equals $\exp\sup_\rho\{\lambda\,\mathbb E_\rho[R - r_n] - \mathrm{KL}(\rho\,\|\,\pi)\}$, up to the constant factor $e^{-\lambda^2/(8n)}$. So the random variable $X = \exp\big(\sup_\rho\{\lambda\,\mathbb E_\rho[R - r_n] - \mathrm{KL}(\rho\,\|\,\pi)\} - \lambda^2/(8n)\big)$ has $\mathbb E X \le 1$.
4. *Markov.* $P(X \ge 1/\delta) \le \delta\,\mathbb E X \le \delta$. On the complement, $\lambda\,\mathbb E_\rho[R - r_n] - \mathrm{KL}(\rho\,\|\,\pi) - \lambda^2/(8n) < \log(1/\delta)$ for every $\rho$, because the supremum is. Divide by $\lambda$. $\qquad\blacksquare$

**What it means.**

- The right side is computed from the sample. The left side is the true risk of the predictor that draws $\theta$ from $\rho$. Nothing was assumed about the distribution of the data beyond P1, and nothing about the prior being "right": a poor prior makes the bound large, not false.
- "For all $\rho$" allows $\rho$ to be chosen after seeing the sample. Minimising the right side over $\rho$ is Result 1 again, with $h = -\lambda r_n$: the minimiser is the Gibbs posterior $\rho_\lambda \propto \pi\,e^{-\lambda r_n}$. Generalised Bayes with learning rate $\eta = \lambda/n$ is the procedure with the best guarantee of this form.
- $\mathrm{KL}(\rho\,\|\,\pi)$ is the price of having learnt. For a point mass on one of $K$ candidates with a uniform prior it is $\log K$, and the bound becomes the union bound over $K$ applications of Hoeffding's inequality.
- For a given $\rho$ the right side is smallest at $\lambda = \sqrt{8n(\mathrm{KL} + \log(1/\delta))}$, of order $\sqrt n$: $\eta \propto 1/\sqrt n$. With $\lambda = n$, the analogue of plain Bayes, the term $\lambda/(8n) = 1/8$ never shrinks. Since $\mathrm{KL}$ depends on the sample, the best $\lambda$ may not be picked afterwards (P4); a grid of $M$ values, each with $\delta/M$, costs $\log M/\lambda$.
- Two sharper forms, stated without proof, need no $\lambda$. **Maurer–Seeger:** $\mathrm{kl}\big(\mathbb E_\rho r_n\,\|\,\mathbb E_\rho R\big) \le \big(\mathrm{KL}(\rho\,\|\,\pi) + \log(2\sqrt n/\delta)\big)/n$ for $n \ge 8$. **McAllester**, from it by Pinsker's inequality $\mathrm{kl}(q\,\|\,p) \ge 2(q - p)^2$: $\ \mathbb E_\rho R \le \mathbb E_\rho r_n + \sqrt{\big(\mathrm{KL} + \log(2\sqrt n/\delta)\big)/(2n)}$.
- It is a bound on a **risk**. It is not a statement that an interval covers a parameter, and it says nothing about a quantity whose loss cannot be evaluated on the sample. For the flight, the frames all carry the same bias, and a guarantee on predicting the next biased frame is of no use for $F$.

## 7. Worked example: a bound by hand

A thousand labelled pixels, a Gibbs posterior over thresholds with $\mathrm{KL}(\rho\,\|\,\pi) = 2.7$ and empirical risk 0.12, $\delta = 0.05$ (the lab's A6 has almost these values).

| Bound | Computation | Value |
|---|---|---|
| Catoni, $\lambda = 253$ ($8\sqrt n$) | $0.12 + 253/8000 + (2.7 + 3.00)/253$ | 0.174 |
| Catoni, $\lambda = n$ | $0.12 + 0.125 + 5.70/1000$ | 0.251 |
| McAllester | $0.12 + \sqrt{(2.7 + 7.14)/2000}$ | 0.190 |
| Maurer–Seeger | largest $p$ with $\mathrm{kl}(0.12\,\|\,p) \le 0.00984$ | 0.170 |

The true risk in the lab is 0.127. The bounds are valid and loose by about 0.05; the $\mathrm{kl}$ form is the tightest because it uses the small variance of a rare error, where Hoeffding's lemma uses the range only.

## 8. What breaks

| Assumption | If it fails |
|---|---|
| S1, P1: independent observations | $B$ must include the correlations (neighbouring pixels, overlapping frames); resample blocks (Week 1.3). The bound of section 6 does not hold as stated |
| S2: scalar parameter | one $\eta$ cannot match a matrix; calibrate for the quantity of interest |
| $\hat\eta$ treated as known | plug-in: intervals slightly short, as for a $z$-interval with an estimated standard deviation |
| The target is $\theta^\ast$ | a bias is invisible to every data-driven $\eta$; it needs physics or a reference (Weeks 1.7, 2.6) |
| P2: bounded loss | the log loss of a normal model is unbounded; extensions need moment conditions on the loss (Alquier) |
| P3: prior fixed before the data | a prior tuned on the same sample voids the bound; tune it on a separate part |

## 9. Common misconceptions

1. *"Tempering makes Bayesian inference robust to a wrong model."* It makes the width honest about repeatability. The location is untouched.
2. *"A small learning rate is the cautious choice."* It is an overstated uncertainty, and still centred on the wrong value: at the $\eta$ that covers the true $F$ the interval is twelve times wider than that of the repaired model (problem P3).
3. *"The learning rate is a property of model and data."* It depends on the purpose: 0.48 for the parameter and 0.022 for prediction, from the same frames.
4. *"$\hat\eta \approx 1$ shows that the model is right."* A pure bias with the right scatter gives $\hat\eta = 1$.
5. *"A PAC-Bayes bound is a credible interval with a frequentist guarantee."* It bounds an expected loss.
6. *"A Gibbs posterior is a posterior probability."* Without a likelihood it is a weighting of parameters by fit and prior. Its probabilities mean what a calibration shows them to mean.

## 10. Further threads

- Robustness by changing the loss (divergences that discount outliers) and by changing the divergence from the prior: Knoblauch, Jewson & Damoulas. PAC-Bayes bounds as training objectives, and data-dependent priors: Alquier.
- Guarantees on coverage without a model are the subject of Part G (conformal prediction, Weeks 2.11 to 2.13).

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Donsker–Varadhan | $\log\int e^h d\pi = \sup_\rho\{\mathbb E_\rho h - \mathrm{KL}(\rho\,\|\,\pi)\}$, at $\rho_h \propto e^h\pi$ | D1, D2 |
| Gibbs posterior | $\rho_\eta \propto \pi e^{-\eta L_n}$ minimises $\mathbb E_\rho L_n + \mathrm{KL}(\rho\,\|\,\pi)/\eta$; value $-\log Z_\eta/\eta$ | loss bounded below |
| Tempered normal | $1/v_\eta = 1/s_0^2 + \eta n/s^2$ | normal model |
| Coverage of $\theta^\ast$ | $2\Phi\big(z\sqrt{\eta^\ast/\eta}\big) - 1$, $\eta^\ast = A/B$ | S1–S4 |
| Coverage of a biased target | needs $\eta n \to z^2/(Ab^2)$ | same |
| Predictive learning rate | $\eta_\text{pred} = 1/\big(n(R_\sigma - 1) + R_\sigma\big)$ | normal model, flat prior |
| Catoni | $\mathbb E_\rho R \le \mathbb E_\rho r_n + \lambda/(8n) + (\mathrm{KL} + \log(1/\delta))/\lambda$ | P1–P4 |

- The variational formula: Donsker & Varadhan, Communications on Pure and Applied Mathematics 28 (1975); Boucheron, Lugosi & Massart, *Concentration Inequalities*, chapter 4. Bayes' rule as the solution of an optimisation problem: Zellner, The American Statistician 42 (1988); Knoblauch, Jewson & Damoulas (README).
- General Bayesian updating with a loss, and coherence: Bissiri, Holmes & Walker (README).
- Learning rates: Holmes & Walker, Biometrika 104 (2017); Lyddon, Holmes & Walker, Biometrika 106 (2019); Syring & Martin, Biometrika 106 (2019); Grünwald & van Ommen, Bayesian Analysis 12 (2017). The Birge ratio: Birge, Physical Review 40 (1932).
- Posteriors under misspecification: Kleijn & van der Vaart, Electronic Journal of Statistics 6 (2012).
- PAC-Bayes: Alquier (README), the opening sections, for Catoni's bound and its proof; McAllester, *PAC-Bayesian model averaging* (COLT 1999); Seeger, Journal of Machine Learning Research 3 (2002); Maurer, *A note on the PAC-Bayesian theorem* (2004); Catoni, *PAC-Bayesian Supervised Classification* (IMS Lecture Notes, 2007).
- Numbers of this week: `tests/test_solutions.py` in this folder.
