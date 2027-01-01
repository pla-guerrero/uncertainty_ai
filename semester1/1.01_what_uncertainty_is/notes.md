# Week 1.1 — What uncertainty is

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks for every result are listed in section 13.

*Why?* prompts are for you to answer in writing before reading on. Their answers are in `solutions/problems_solutions.md`, section W.

## 1. The problem

Fluorescence $F \approx 1.5$ is retrieved from two radiances near 60 and 150 and two irradiances near 500 and 1200, each known to 0.5 %. How well is $F$ known?

The answer is somewhere between 0.5 % and 68 %, and the four numbers "0.5 %" do not say where. What decides it is how the errors of the inputs are related to each other. This week builds the language to say that precisely and the one formula that turns it into a number.

## 2. What a probability is

### 2.1 The calculus: Kolmogorov

A probability measure $P$ on a set of events satisfies

- **K1** $P(A) \ge 0$,
- **K2** $P(\Omega) = 1$ for the sure event $\Omega$,
- **K3** $P(\bigcup_i A_i) = \sum_i P(A_i)$ for countably many mutually exclusive events.

Conditional probability is defined by $P(A \mid B) = P(A \cap B)/P(B)$ for $P(B) > 0$, and Bayes' theorem is that definition written twice.

The axioms fix how probabilities combine. They say nothing about what a probability refers to. Two readings matter for this course.

- **Frequency.** $P(A)$ is the limiting relative frequency of $A$ in repetitions of an experiment. This gives meaning to the noise of a camera frame. It gives no meaning to "the probability that the calibration coefficient of this camera lies between two values", because there is one camera and one coefficient.
- **State of knowledge.** $P(A \mid I)$ is a degree of plausibility of $A$ given information $I$. This covers the calibration coefficient. It needs a reason why degrees of plausibility should obey K1–K3 at all. There are two classical reasons.

### 2.2 Why plausibility must obey the same calculus: Cox

Suppose plausibilities are real numbers, that they depend on the information in a consistent way (equivalent states of knowledge get equal numbers, and a conclusion reachable by two routes gets the same number by both), and that they agree with ordinary logic in the limit of certainty. Cox's theorem states that, up to a monotonic rescaling, such plausibilities satisfy

$$p(A, B \mid I) = p(A \mid B, I)\,p(B \mid I), \qquad p(A \mid I) + p(\bar A \mid I) = 1 .$$

These are the product and sum rules, from which K1–K3 for finitely many events follow. The theorem needs regularity conditions on the functions involved that are not innocent; it is best read as showing that any system of plausible reasoning that is *not* equivalent to probability theory must give up one of the consistency requirements.

### 2.3 Why a prior over a parameter is not an extra assumption: de Finetti

A sequence $X_1, X_2, \dots$ is **exchangeable** if its joint distribution is unchanged by any permutation of finitely many indices. Exchangeability is a statement of symmetry in your knowledge: the order carries no information. It is weaker than independence.

**Theorem (de Finetti, binary case).** An infinite binary sequence is exchangeable if and only if there is a distribution $\mu$ on $[0, 1]$ such that for every $n$

$$p(x_1, \dots, x_n) = \int_0^1 \theta^{s} (1 - \theta)^{n - s}\, d\mu(\theta), \qquad s = \sum_i x_i .$$

Read from left to right: if you judge a sequence exchangeable, you are acting *as if* there were an unknown parameter $\theta$, a prior $\mu$ over it, and independent draws given $\theta$. The parameter and the prior are consequences of the symmetry judgement, not additions to it.

> **Why?** Exchangeable variables are in general not independent. What does observing $X_1$ tell you about $X_2$ in the representation above?

## 3. Two kinds of uncertainty, and why the split is relative

For any $Y$ and any conditioning variable $\theta$, the law of total variance gives

$$\mathbb{V}[Y] = \underbrace{\mathbb{E}\big[\mathbb{V}[Y \mid \theta]\big]}_{\text{aleatoric, given } \theta} + \underbrace{\mathbb{V}\big[\mathbb{E}[Y \mid \theta]\big]}_{\text{epistemic, about } \theta}.$$

The first term is what remains when $\theta$ is known; the second is what knowing $\theta$ would remove. The decomposition is exact, and it is relative to the choice of $\theta$. Change what you condition on, and variance moves from one term to the other. A coin flip is aleatoric given only "a fair coin was flipped" and almost entirely epistemic given the initial conditions of the throw.

In a measurement the same split appears under other names. The noise of a single frame varies from frame to frame: it is aleatoric at the level of the frame and averages down. The error of a calibration coefficient is a single unknown number, the same in every frame: it is epistemic and does not average down. Metrology calls the effects behind these **random** and **systematic**.

## 4. The vocabulary of measurement (GUM)

- **Measurand** $Y$: the quantity intended to be measured. **Measurement model:** $Y = f(X_1, \dots, X_N)$.
- **Error:** estimate minus true value. Unknown, by definition.
- **Uncertainty:** a parameter that characterises the dispersion of the values that could reasonably be attributed to the measurand. It is stated, not unknown.
- **Standard uncertainty** $u(x_i)$: uncertainty expressed as a standard deviation.
- **Type A evaluation:** from the statistics of repeated observations. For the mean $\bar q$ of $n$ independent readings with sample standard deviation $s$,

  $$u(\bar q) = \frac{s}{\sqrt n}, \qquad \text{because} \quad \mathbb{V}\Big[\tfrac1n \sum_k q_k\Big] = \tfrac{1}{n^2} \sum_k \mathbb{V}[q_k] = \tfrac{\sigma^2}{n} .$$

- **Type B evaluation:** by any other means. If all that is known is that a quantity lies within $\pm a$ of its estimate, a rectangular distribution gives

  $$u = \frac{a}{\sqrt 3}, \qquad \text{because} \quad \int_{-a}^{a} \frac{x^2}{2a}\, dx = \frac{a^2}{3} .$$

  A certificate stating "$\pm U$ with coverage factor $k = 2$" gives $u = U/2$.
- **Combined standard uncertainty** $u_c(y)$: the result of propagating all components to $y$.
- **Expanded uncertainty** $U = k\,u_c(y)$: half-width of an interval intended to contain a stated fraction of the plausible values. $k = 1.96$ gives 95 % only if $y$ is normally distributed.

Two points that are often confused.

1. **Type A and Type B classify how a component was evaluated, not what kind of effect it is.** A systematic effect can be evaluated by Type A (repeat the calibration on several days) and a random effect by Type B (take the read noise from the data sheet). After evaluation both are standard deviations and are treated identically.
2. **What matters for propagation is the correlation structure of the errors**, across repeated frames, across pixels, across bands. Earth-observation metrology sorts effects into *independent* (different in every measured value), *structured* (correlated over some range, such as neighbouring pixels) and *common* (the same for all values). This is the information that section 1 said was missing.

## 5. Result 1: the law of propagation of uncertainty

**Assumptions.**
- **A1** $f$ is differentiable at the estimates $x = (x_1, \dots, x_N)$, and well approximated by its tangent plane over the region where the inputs plausibly lie.
- **A2** The inputs have finite variances, collected with their covariances in $\Sigma$, where $\Sigma_{ij} = u(x_i, x_j)$ and $\Sigma_{ii} = u^2(x_i)$.

No distributional shape is assumed.

**Derivation.** Let $X = x + \delta$ with $\mathbb{E}[\delta] = 0$ and $\mathbb{E}[\delta\delta^\top] = \Sigma$. By A1,

$$Y = f(x + \delta) \approx f(x) + \sum_i c_i \delta_i, \qquad c_i = \left.\frac{\partial f}{\partial x_i}\right|_{x} .$$

Taking the expectation, $\mathbb{E}[Y] \approx f(x)$, since $\mathbb{E}[\delta_i] = 0$ and expectation is linear. Then

$$u_c^2(y) = \mathbb{E}\big[(Y - \mathbb{E}Y)^2\big] \approx \mathbb{E}\Big[\sum_i c_i \delta_i \sum_j c_j \delta_j\Big] = \sum_i \sum_j c_i c_j\, \mathbb{E}[\delta_i \delta_j] = \mathbf{c}^\top \Sigma\, \mathbf{c} .$$

Writing the covariances with correlation coefficients $r_{ij} = u(x_i, x_j)/(u(x_i) u(x_j))$ and separating the diagonal,

$$\boxed{\,u_c^2(y) = \sum_i c_i^2 u^2(x_i) + 2 \sum_{i<j} c_i c_j\, r_{ij}\, u(x_i) u(x_j)\,}$$

> **Why?** Which step used A1 and which used A2? Where would a non-zero mean error (a known bias) enter?

**Special cases.** With independent inputs only the first sum survives: contributions add in quadrature. With two inputs and $r = \pm 1$, $u_c = |c_1 u_1 \pm c_2 u_2|$: the contributions add linearly, with their signs. If $c_1 u_1$ and $c_2 u_2$ have opposite signs and $r = +1$, they cancel.

## 6. Result 2: products, quotients and common factors

For $y = \prod_i x_i^{p_i}$, $c_i = p_i\, y / x_i$, and dividing Result 1 by $y^2$ gives the relative form

$$\left(\frac{u_c(y)}{y}\right)^2 = \sum_i \sum_j p_i p_j\, r_{ij}\, \frac{u(x_i)}{x_i} \frac{u(x_j)}{x_j} .$$

**Corollary (a common factor cancels in a ratio).** Let $x_1 = g\,a$ and $x_2 = g\,b$ with $g$, $a$, $b$ independent. To first order the relative variances are $u_g^2 + u_a^2$ and $u_g^2 + u_b^2$ and the relative covariance is $u_g^2$. For $y = x_1/x_2$ ($p = (1, -1)$):

$$\left(\frac{u_c(y)}{y}\right)^2 = (u_g^2 + u_a^2) + (u_g^2 + u_b^2) - 2 u_g^2 = u_a^2 + u_b^2 .$$

The common factor has vanished. Treating $x_1$ and $x_2$ as independent would have added $2u_g^2$ that is not there.

## 7. Result 3: when first order is not enough

Keep the second-order term: $Y \approx f(x) + \mathbf{c}^\top \delta + \tfrac12 \delta^\top H \delta$, with $H$ the Hessian of $f$ at $x$. Then, for any distribution with covariance $\Sigma$,

$$\mathbb{E}[Y] \approx f(x) + \tfrac12 \operatorname{tr}(H \Sigma),$$

so the estimate $f(x)$ is biased by $\tfrac12 \operatorname{tr}(H\Sigma)$.

**The variance to the same order needs the third derivative as well.** This is easy to get wrong, so take one normally distributed input and keep terms up to $\delta^3$: $Y \approx f + c\,\delta + \tfrac12 H \delta^2 + \tfrac16 T \delta^3$ with $T = f'''(x)$. Using $\mathbb{V}[\delta^2] = 2u^4$, $\mathrm{Cov}(\delta, \delta^2) = 0$ and $\mathrm{Cov}(\delta, \delta^3) = \mathbb{E}[\delta^4] = 3u^4$,

$$u_c^2(y) \approx c^2 u^2 + \tfrac14 H^2 \cdot 2u^4 + 2 \cdot c \cdot \tfrac16 T \cdot 3u^4 = c^2 u^2 + \big(\tfrac12 H^2 + c\,T\big) u^4 .$$

The term $\tfrac12 H^2 u^4$ is the variance of the quadratic term. The term $c\,T u^4$ is the covariance between the linear and the cubic term, and it is of the same order. Truncating the Taylor series at second order and taking the variance drops it. For several independent normal inputs the correction is $\sum_{i,j} \big[\tfrac12 (\partial_{ij} f)^2 + \partial_i f\, \partial_{ijj} f\big] u_i^2 u_j^2$.

> **Why?** The bias needed only second derivatives and no distributional assumption. Why does the variance correction need both a third derivative and normality?

**Criterion.** First order is adequate when the bias is much smaller than $u_c(y)$ and the $u^4$ terms are much smaller than $c^2u^2$. When it is not, propagate distributions by Monte Carlo (section 9).

**Example.** $y = 1/x$: $c = -1/x^2$, $H = 2/x^3$, $T = -6/x^4$. The bias is $u^2/x^3$, which relative to $y$ is $(u/x)^2$: one percent when $x$ is known to ten percent. The variance is $\frac{u^2}{x^4}\big[1 + 8 (u/x)^2\big]$, where 2 of the 8 come from $\tfrac12 H^2$ and 6 from $c\,T$.

## 8. Worked example: the case study

Scene: $E_\text{out} = 1200$, $E_\text{in} = 480$, $r = 0.40$, $F = 1.5$, so $L_\text{in} = 62.615$ and $L_\text{out} = 154.289$. Every input has a relative standard uncertainty of 0.5 %.

**Sensitivity coefficients.** With $D = E_\text{out} - E_\text{in} = 720$ and $F = (E_\text{out} L_\text{in} - E_\text{in} L_\text{out})/D$:

| Input | $c_i$ | Value | $u(x_i)$ | $\lvert c_i\rvert u(x_i)$ |
|---|---|---|---|---|
| $L_\text{in}$ | $E_\text{out}/D$ | $+1.6667$ | 0.3131 | 0.5218 |
| $L_\text{out}$ | $-E_\text{in}/D$ | $-0.6667$ | 0.7714 | 0.5143 |
| $E_\text{in}$ | $E_\text{out}(L_\text{in} - L_\text{out})/D^2$ | $-0.2122$ | 2.4000 | 0.5093 |
| $E_\text{out}$ | $E_\text{in}(L_\text{out} - L_\text{in})/D^2$ | $+0.0849$ | 6.0000 | 0.5093 |

Each input alone contributes about 0.51, a third of the signal.

**Three correlation structures.** Let $\rho_L = r(L_\text{in}, L_\text{out})$ and $\rho_E = r(E_\text{in}, E_\text{out})$, all other pairs uncorrelated.

| Scenario | $\rho_L = \rho_E$ | $u_c(F)$ | relative to $F$ |
|---|---|---|---|
| S1 independent | 0 | $\sqrt{0.5218^2 + 0.5143^2 + 0.5093^2 + 0.5093^2} = 1.0274$ | 68 % |
| S2 fully correlated | 1 | $\sqrt{(0.5218 - 0.5143)^2 + (0.5093 - 0.5093)^2} = 0.0075$ | 0.5 % |
| S3 partly correlated | 0.95 | $\sqrt{1.0556 - 2(0.95)(0.5218 \cdot 0.5143 + 0.5093 \cdot 0.5093)} = 0.2298$ | 15 % |

**Why the cancellation is exact.** $F$ is homogeneous of degree one in $(L_\text{in}, L_\text{out})$ and of degree zero in $(E_\text{in}, E_\text{out})$: scaling both radiances by $\lambda$ scales $F$ by $\lambda$, and scaling both irradiances leaves $F$ unchanged. Euler's theorem for homogeneous functions then gives

$$c_{L_\text{in}} L_\text{in} + c_{L_\text{out}} L_\text{out} = F, \qquad c_{E_\text{in}} E_\text{in} + c_{E_\text{out}} E_\text{out} = 0 .$$

Numerically: $104.36 - 102.86 = 1.50$ and $-101.86 + 101.86 = 0$. A common relative error $\varepsilon$ on both radiances therefore changes $F$ by $\varepsilon F$, and a common relative error on both irradiances does nothing.

The same identities show why the independent case is so bad. $F$ is the small difference of two terms of size about 100. An independent relative error $\varepsilon$ on one input moves $F$ by about $100\,\varepsilon$, which is 68 times $\varepsilon F$.

**What this means for the instrument.** The uncertainty of the retrieval is set less by how accurately each camera is calibrated than by how much of the calibration error the two cameras share. Calibrating both against the same spectrometer reading creates exactly such a shared error. Week 1.6 quantifies it for your instrument.

> **Why?** S2 assumes equal relative uncertainties and $r = 1$. If the two radiances were fully correlated but had relative uncertainties of 0.5 % and 0.6 %, would the cancellation survive? Work it out from the table before reading the solution.

## 9. Monte Carlo propagation (GUM Supplement 1)

Instead of moments, propagate distributions: draw $M$ input vectors from their joint distribution, evaluate $f$ on each, and summarise the outputs (mean, standard deviation, shortest interval containing 95 % of the draws). This needs the joint distribution, not only $\Sigma$, and it needs no linearisation. Its numerical error falls as $1/\sqrt M$; for $M = 10^6$ the computed standard deviation is good to about 0.1 %. More draws sharpen the computed number. They do not make the measurement better.

Use the first-order law when A1 holds: it is transparent and gives the budget table. Use Monte Carlo to check A1, and in its place when it fails.

## 10. What breaks when an assumption is dropped

| Dropped | Consequence |
|---|---|
| A1, curvature over the plausible range | Bias $\tfrac12\operatorname{tr}(H\Sigma)$ and a skewed output distribution; symmetric intervals mis-cover |
| A2, infinite variance (heavy tails, ratio with denominator near zero) | $u_c$ undefined; report quantile intervals from Monte Carlo |
| Correlations ignored | Error in either direction: overestimate for differences and ratios of positively correlated quantities, underestimate for sums |
| Normality assumed for the output when choosing $k$ | Wrong coverage of $y \pm k u_c$ even when $u_c$ is right |
| A known bias left uncorrected | It is not an uncertainty component. Correct it, and carry the uncertainty of the correction |

## 11. Common misconceptions

1. *"Type B means systematic."* No: the types are methods of evaluation.
2. *"Uncorrelated is the conservative assumption."* Only for sums. For the FLD difference it overestimates by a factor of up to 137.
3. *"More frames reduce the uncertainty."* Only the independent part. The common calibration error is untouched.
4. *"A 95 % interval is $\pm 2u$."* Only for a normal output.
5. *"More Monte Carlo draws mean a better measurement."* They mean a better computation.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| Type A | $u(\bar q) = s/\sqrt n$ | independent readings |
| Type B, rectangular | $u = a/\sqrt 3$ | only bounds known |
| Propagation | $u_c^2 = \mathbf{c}^\top \Sigma\, \mathbf{c}$ | A1, A2 |
| Relative form | $(u_c/y)^2 = \sum_{ij} p_i p_j r_{ij} (u_i/x_i)(u_j/x_j)$ | $y = \prod x_i^{p_i}$ |
| Second-order bias | $\tfrac12 \operatorname{tr}(H\Sigma)$ | $f$ twice differentiable, any distribution with covariance $\Sigma$ |
| Variance to order $u^4$, one input | $c^2u^2 + (\tfrac12 H^2 + c\,T)\,u^4$ | normal input, three derivatives |
| FLD identities | $\sum_L c_i x_i = F$, $\sum_E c_i x_i = 0$ | homogeneity |

## 13. Cross-checks

- Law of propagation: JCGM 100:2008 (GUM), 5.1.2 for uncorrelated and 5.2.2 for correlated inputs; the higher-order terms, including the third-derivative term of section 7, are in the note under 5.1.2.
- Type A and Type B: GUM 4.2 and 4.3 (rectangular distribution in 4.3.7). Expanded uncertainty: GUM 6.2.
- Monte Carlo and the shortest coverage interval: JCGM 101:2008, clauses 5 and 7.
- Cox's theorem: Jaynes, *Probability Theory*, ch. 2. De Finetti's theorem: Bernardo & Smith, *Bayesian Theory*, 4.3.
- Numbers of section 8: asserted in `tests/test_package.py::test_week_1_1_headline_numbers` and `::test_sensitivities_match_finite_differences`.
