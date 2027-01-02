# Week 3.2 — Errors in variables and data-centric uncertainty

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\boldsymbol\xi$ true inputs and $\mathbf x = \boldsymbol\xi + \boldsymbol\delta$ observed inputs, with covariances $\Sigma_\xi$ and $\Sigma_\delta$; $\Lambda = (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi$ reliability matrix; $f_\theta$ a network with fixed weights and $\mathbf J = \partial f_\theta/\partial\mathbf x$ its Jacobian (a row vector for a scalar output; $\mathbf J\Sigma\mathbf J^\top$ is then a scalar); $\mathbf m(\mathbf x) = \mathbb E[\boldsymbol\xi \mid \mathbf x]$; $y^\ast$ true class and $\tilde y$ given label, with $T_{jk} = P(\tilde y = k \mid y^\ast = j)$; $\sigma_F^2 = \boldsymbol\beta^\top\Sigma_\delta\boldsymbol\beta$ the input noise expressed in $F$.

The population of scenes, the networks and the label-noise example are teaching models. The effect sizes are those of Week 1.6.

## 1. The problem

Semester 1 ended with a budget: a covariance matrix for the two band radiances of a pixel, built from an effects table. A learned model takes those radiances as inputs. Two questions follow, and they have different answers. **At training time**: what does a model learn when its training inputs carry errors? **At prediction time**: how does the budget of the inputs pass through a trained model to its output? The rest of the week is the same question asked of the other parts of a data set: labels that are wrong, annotators who disagree, inputs that are missing. In all of these the uncertainty sits in the data and not in the weights, and more data of the same kind does not remove it.

Case-study numbers used throughout: population $r \sim U(0.30, 0.50)$, $F \sim U(0, 3)$, so $\boldsymbol\xi = r\,\mathbf g + F\,\mathbf 1$ with $\mathbf g = (E_\text{in}, E_\text{out})/\pi = (152.79, 381.97)$; the retrieval is the linear map $F = \boldsymbol\beta^\top\boldsymbol\xi$, $\boldsymbol\beta = (1, -d)/(1 - d) = (1.667, -0.667)$; pixel noise 0.5 % of the default radiances, $\Sigma_\delta = \mathrm{diag}(0.313^2, 0.771^2)$, so $\sigma_F = 0.733$ against a population standard deviation of $F$ of 0.866.

## 2. Result 1: attenuation in linear regression

**Assumptions.** **V1** $y = \alpha + \boldsymbol\beta^\top\boldsymbol\xi + \epsilon$. **V2** The inputs are observed with classical error: $\mathbf x = \boldsymbol\xi + \boldsymbol\delta$, with $\boldsymbol\delta$ of mean zero and covariance $\Sigma_\delta$, uncorrelated with $\boldsymbol\xi$ and $\epsilon$. **V3** Second moments are finite. No normality is assumed.

**Claim.** Least squares of $y$ on $\mathbf x$ with intercept converges to

$$\hat{\boldsymbol\beta} \to \Lambda\boldsymbol\beta, \qquad \Lambda = (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi; \qquad \text{one input:}\quad \hat\beta \to \lambda\beta,\quad \lambda = \frac{\sigma_\xi^2}{\sigma_\xi^2 + \sigma_\delta^2} .$$

*Derivation.* The least-squares slopes are $S_{xx}^{-1}\mathbf s_{xy}$, with $S_{xx}$ the sample covariance of $\mathbf x$ and $\mathbf s_{xy}$ the sample covariance of $\mathbf x$ with $y$. By V3 they converge to their population values. By V2, $\mathrm{Cov}(\mathbf x) = \Sigma_\xi + \Sigma_\delta$, and $\mathrm{Cov}(\mathbf x, y) = \mathrm{Cov}(\boldsymbol\xi + \boldsymbol\delta,\ \boldsymbol\beta^\top\boldsymbol\xi + \epsilon) = \Sigma_\xi\boldsymbol\beta$, because $\boldsymbol\delta$ is uncorrelated with everything else. Hence $\hat{\boldsymbol\beta} \to (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi\boldsymbol\beta$. $\qquad\blacksquare$

**What it means.**

- The noise enters the denominator and not the numerator. More training examples make $S_{xx}$ a better estimate of the wrong matrix: the bias does not shrink with $n$.
- **Noise in $y$ does not bias.** $\epsilon$ drops out of $\mathrm{Cov}(\mathbf x, y)$; it only widens the scatter. Errors in inputs and errors in labels are not symmetric.
- With one input the slope shrinks towards zero. With several, $\Lambda$ is a full matrix: coefficients are mixed, and the coefficient of an exactly known input is biased too if it is correlated with a noisy one.
- **Berkson error** is the opposite case: $\mathbf x$ is a nominal value and the truth scatters around it, $\boldsymbol\xi = \mathbf x + \boldsymbol\delta$ with $\boldsymbol\delta$ uncorrelated with $\mathbf x$. Then $\mathrm{Cov}(\mathbf x, y) = \mathrm{Cov}(\mathbf x)\boldsymbol\beta$ and there is no attenuation. Which case applies is a statement about how the data were produced.
- **Correction.** Since $S_{xx} - \Sigma_\delta \to \Sigma_\xi$, the estimator $(S_{xx} - \Sigma_\delta)^{-1}\mathbf s_{xy}$ converges to $\boldsymbol\beta$. It needs $\Sigma_\delta$, and second moments alone cannot supply it: $S_{xx}$ and $\mathbf s_{xy}$ are explained equally well by a steep relation with noisy inputs and a flat one with exact inputs. The measurement budget is the extra information.

**Case study.** $\Lambda\boldsymbol\beta = (0.971, -0.387)$: both coefficients 42 % too small. The fitted model answers a unit change of $F$ at fixed reflectance with $\mathbf 1^\top\Lambda\boldsymbol\beta = 0.584$, close to the one-input value $\lambda = 0.75/(0.75 + 0.537) = 0.583$, because the noise matters only in the direction that carries $F$. It also answers a change of reflectance, with 0.43 per unit of $r$, where the retrieval's answer is zero.

## 3. Result 2: what a flexible model learns, and Tweedie's formula

A network is not restricted to a straight line. With enough capacity and data, minimising the squared error on pairs $(\mathbf x, y)$ gives the conditional expectation $f^\ast(\mathbf x) = \mathbb E[y \mid \mathbf x]$.

**Assumptions.** **T1** $\mathbf x = \boldsymbol\xi + \boldsymbol\delta$ with $\boldsymbol\delta \sim \mathcal N(0, \Sigma_\delta)$ independent of $\boldsymbol\xi$. **T2** $\boldsymbol\xi$ has any distribution; $p(\mathbf x)$ is the density of the observed inputs.

**Claim.**

$$\mathbf m(\mathbf x) = \mathbb E[\boldsymbol\xi \mid \mathbf x] = \mathbf x + \Sigma_\delta\nabla\log p(\mathbf x), \qquad \mathrm{Cov}(\boldsymbol\xi \mid \mathbf x) = \frac{\partial\mathbf m}{\partial\mathbf x}\,\Sigma_\delta .$$

*Derivation.* $p(\mathbf x) = \int p(\boldsymbol\xi)\,\mathcal N(\mathbf x; \boldsymbol\xi, \Sigma_\delta)\,d\boldsymbol\xi$. Differentiating the normal density under the integral, $\nabla p(\mathbf x) = \int p(\boldsymbol\xi)\,\mathcal N(\mathbf x; \boldsymbol\xi, \Sigma_\delta)\,\Sigma_\delta^{-1}(\boldsymbol\xi - \mathbf x)\,d\boldsymbol\xi = p(\mathbf x)\,\Sigma_\delta^{-1}\big(\mathbf m(\mathbf x) - \mathbf x\big)$, which is the first formula. Differentiating once more, $\nabla\nabla^\top p/p = \Sigma_\delta^{-1}\,\mathbb E[(\boldsymbol\xi - \mathbf x)(\boldsymbol\xi - \mathbf x)^\top \mid \mathbf x]\,\Sigma_\delta^{-1} - \Sigma_\delta^{-1}$, and $\nabla\nabla^\top\log p = \nabla\nabla^\top p/p - (\nabla\log p)(\nabla\log p)^\top$. The last term removes the square of the mean, leaving $\nabla\nabla^\top\log p = \Sigma_\delta^{-1}\mathrm{Cov}(\boldsymbol\xi \mid \mathbf x)\Sigma_\delta^{-1} - \Sigma_\delta^{-1}$. From the first formula $\partial\mathbf m/\partial\mathbf x = I + \Sigma_\delta\nabla\nabla^\top\log p = \mathrm{Cov}(\boldsymbol\xi \mid \mathbf x)\,\Sigma_\delta^{-1}$. $\qquad\blacksquare$

**For a linear relation** $y = \boldsymbol\beta^\top\boldsymbol\xi + \epsilon$, the learned function is $f^\ast = \boldsymbol\beta^\top\mathbf m(\mathbf x)$, its Jacobian is $\mathbf J = \boldsymbol\beta^\top\,\partial\mathbf m/\partial\mathbf x$, and

$$\mathrm{Var}[\boldsymbol\beta^\top\boldsymbol\xi \mid \mathbf x] = \mathbf J\,\Sigma_\delta\,\boldsymbol\beta .$$

- **Gaussian population.** $\mathbf m$ is linear with $\partial\mathbf m/\partial\mathbf x = \Sigma_\xi(\Sigma_\xi + \Sigma_\delta)^{-1} = \Lambda^\top$, so $\mathbf J^\top = \Lambda\boldsymbol\beta$: Result 1, now as the exact conditional mean. Attenuation is shrinkage towards the population mean, the partial pooling of Week 1.10.
- **Bounded population.** For $F \sim U(0, 3)$, and away from the ends of the reflectance range, the posterior of $F$ is $\mathcal N(\boldsymbol\beta^\top\mathbf x, \sigma_F^2)$ truncated to $[0, 3]$, and the learned function is a sigmoid in the FLD value. Its slope is the posterior variance over $\sigma_F^2$: 0.79 at the centre, 0.36 at either bound, where the learned output for a true $F = 0$ is 0.58. A constant attenuation factor is the Gaussian special case.
- **Three variances**, in the one-input Gaussian case with attenuation $\lambda$ and input noise $\sigma^2$ in units of the output:

| Quantity | Formula | Value |
|---|---|---|
| error variance of the structural estimate $\boldsymbol\beta^\top\mathbf x$ | $\boldsymbol\beta^\top\Sigma_\delta\boldsymbol\beta = \sigma^2$ | $0.733^2$ |
| error variance of the learned predictor (posterior variance) | $\mathbf J\Sigma_\delta\boldsymbol\beta = \lambda\sigma^2$ | $0.559^2$ |
| spread of the learned predictor's output under the input noise | $\mathbf J\Sigma_\delta\mathbf J^\top = \lambda^2\sigma^2$ | $0.427^2$ |

Propagating the training noise through a model that was trained on it gives the third line, which is too small by $\sqrt\lambda$: 95 % intervals built from it cover $2\Phi(1.96\sqrt\lambda) - 1 = 86.5\,\%$.

**A predictor is not a measurement.** The learned model has the smaller error on single pixels (0.559 against 0.733). It is tied to its training noise level and population: on means of $N$ pixels its error is $\sqrt{0.361^2 + 0.426^2/N}$, which exceeds the retrieval's $0.733/\sqrt N$ for $N > 2.7$ and never falls below 0.361; and it shrinks towards the mean of the training population, whatever the field in front of it.

> **Why?** The attenuated model has the smaller error on single pixels. Give two situations in which you would still refuse to use it, and one in which you would prefer it.

## 4. Result 3: first-order propagation through a network Jacobian

**Assumptions.** **N1** $f_\theta$ is differentiable at $\mathbf x$ and well approximated by its tangent plane over the region where the input plausibly lies. **N2** The input errors have mean zero and covariance $\Sigma$. **N3** The weights are fixed; their uncertainty is a separate term and is not treated this week.

**Claim.** For a network with layers $\mathbf a_l = W_l\mathbf h_{l-1} + \mathbf b_l$, $\mathbf h_l = \varphi(\mathbf a_l)$, $\mathbf h_0 = \mathbf x$ and output $f = \mathbf a_L$,

$$\mathbf J = W_L D_{L-1} W_{L-1} \cdots D_1 W_1, \quad D_l = \mathrm{diag}\big(\varphi'(\mathbf a_l)\big); \qquad \mathrm{Cov}(f) \approx \mathbf J\,\Sigma\,\mathbf J^\top .$$

*Derivation.* Each layer is a composition of an affine map, with Jacobian $W_l$, and an element-wise function, with Jacobian $D_l$. The chain rule multiplies them: $\partial\mathbf h_l/\partial\mathbf h_{l-1} = D_lW_l$, and the last layer contributes $W_L$. With $\mathbf x = \bar{\mathbf x} + \boldsymbol\delta$, N1 gives $f(\mathbf x) \approx f(\bar{\mathbf x}) + \mathbf J\boldsymbol\delta$, so $\mathbb E[f] \approx f(\bar{\mathbf x})$ by N2 and $\mathrm{Cov}(f) \approx \mathbb E[\mathbf J\boldsymbol\delta\boldsymbol\delta^\top\mathbf J^\top] = \mathbf J\Sigma\mathbf J^\top$. Equivalently, the covariance is carried layer by layer, $\Sigma_l = D_lW_l\,\Sigma_{l-1}\,W_l^\top D_l$: the law of propagation of Week 1.1 applied $L$ times. $\qquad\blacksquare$

**What it means.**

- It is the law of propagation with sensitivity coefficients obtained by automatic differentiation. Reverse mode returns $\mathbf v^\top\mathbf J$ in one backward pass, hence the whole Jacobian of a scalar output. For a batch whose outputs depend only on their own rows, the gradient of the sum of the outputs holds every row's Jacobian.
- **The budget passes through by effect.** If $\Sigma = \sum_k\Sigma^{(k)}$ for independent effects (Week 1.6), then $u^2 = \sum_k\mathbf J\Sigma^{(k)}\mathbf J^\top$: the network's output has an effects table.
- **Cross terms carry the sign of $J_iJ_j\,\mathrm{Cov}(x_i, x_j)$.** A network that has learned the FLD has $\mathbf J \approx (1.67, -0.67)$. Between the bands the product is negative and the common calibration error cancels; dropping the covariance overstates $u(F)$. Between pixels, for a field mean, the products are positive and shared errors do not average; dropping the covariance understates it.
- **The network must have learned the cancellation.** The FLD satisfies $\sum_ic_ix_i = F$ (Euler's identity, Week 1.1): $104.36 - 102.86$. With $\mathbf x = r\,\mathbf g + F\,\mathbf 1$ the sum is $r\,\mathbf J\mathbf g + F\,\mathbf J\mathbf 1$: a learned Jacobian reproduces it only if $\mathbf J\mathbf g$, the difference of two products of size 250, vanishes, which needs the ratio of its two entries right to about one part in a thousand. $\mathbf J\mathbf x$ is the network's response to a common relative error; it tests the derivatives, which the fit error does not.
- **Saturation is visible in the formula.** Where a unit saturates, its entry of $D_l$ goes to zero and removes a path from the product. Far from the training data the Jacobian of a tanh network decays, and the propagated uncertainty decays with it.
- **At training time** the same first-order term can be put into the likelihood: input noise referred to the output is $\mathbf J\Sigma_x\mathbf J^\top$, larger where the function is steep. That is the idea of the Gaussian process with input noise of McHutchon & Rasmussen.

> **Why?** At a bright target, far outside the training range, Jacobian propagation and sampling through the network agree to 1 %. What has been verified, and what has not?

## 5. Result 4: beyond first order

Week 1.1 gave the corrections: the mean shifts by $\tfrac12\operatorname{tr}(H\Sigma)$ with $H$ the Hessian, and for one normal input the variance is $c^2u^2 + (\tfrac12H^2 + cT)u^4$ with $T$ the third derivative. Both are available from automatic differentiation. For the sigmoid of section 3 with input spread $\sigma_F$:

| Centre | Slope | First-order sd | Actual sd | Ratio | Mean shift | $\tfrac12H\sigma_F^2$ |
|---|---|---|---|---|---|---|
| $F = 1.5$ | 0.791 | 0.579 | 0.489 | 1.18 | 0 | 0 |
| $F = 0.2$ | 0.426 | 0.312 | 0.341 | 0.92 | $+0.079$ | $+0.090$ |

At the centre the curvature vanishes by symmetry and the whole error comes from $cT < 0$. Rule: compare $\tfrac12\operatorname{tr}(H\Sigma)$ with $u$; if it is not small, sample.

Sampling removes the linearisation error and nothing else. It propagates through the same function. If the function is wrong at $\mathbf x$, as outside the training range, sampling and Jacobian agree on a wrong answer.

## 6. Label noise

**Model.** Class-conditional noise: the given label depends on the true class only, $T_{jk} = P(\tilde y = k \mid y^\ast = j)$, not on the features.

**Claim.** $p(\tilde y = k \mid \mathbf x) = \sum_jT_{jk}\,p(y^\ast = j \mid \mathbf x)$: the posterior over given labels is $T^\top$ applied to the posterior over true classes.

*Derivation.* Sum over the true class and use that $\tilde y$ is independent of $\mathbf x$ given $y^\ast$. $\qquad\blacksquare$

- A classifier trained on noisy labels estimates the left-hand side. **Symmetric** binary noise with flip rate $\rho$: $\tilde p = \rho + (1 - 2\rho)p$. The boundary $p = \tfrac12$ stays; the probabilities are compressed into $[\rho, 1 - \rho]$. This is attenuation on the output side.
- **Asymmetric** noise moves the boundary. With flip rates $\rho_{12}$ and $\rho_{21}$, class 2 is predicted where $p_2(1 - 2\rho_{21}) > p_1(1 - 2\rho_{12})$. For $\rho_{12} = 0.35$, $\rho_{21} = 0.05$: where $p_2 > 0.25$.
- If $T$ is known or estimated and invertible, the true posterior is recovered as $T^{-\top}\tilde{\mathbf p}$, or the loss is corrected with $T$.
- **Confident learning** estimates the joint distribution of given and true label from out-of-sample probabilities and per-class thresholds, and flags the off-diagonal examples (lab, A5). Its limit is class overlap: where $p(y^\ast \mid \mathbf x)$ is not near 0 or 1, a wrong label and a correct label of a hard case cannot be told apart.
- **Noisy test labels bound the measured accuracy.** A classifier that is always right about the true class agrees with the given labels in a fraction $\sum_j\pi_jT_{jj}$ of cases; for the lab's $T$ and class proportions $\pi = (0.30, 0.35, 0.35)$ that is 0.845.
- In regression, independent label noise costs variance and no bias (Result 1). An error of the reference that is common to all labels is learned as truth and is invisible in the fit, as in Week 1.6.

## 7. Annotator disagreement

When several annotators label each item, disagreement has two sources: annotator error, which more annotators reduce, and ambiguity of the item, which they do not. For $R$ annotators with independent errors and accuracy $q$ on a binary task, the majority is right with probability 0.896 for $R = 3$ and 0.942 for $R = 5$ at $q = 0.8$. The independence is the assumption to check: a bias that annotators share is a common-mode error and survives any vote. The model of Dawid and Skene treats the true class as latent and gives each annotator a confusion matrix, estimated by expectation–maximisation; it weights annotators by their reliability and returns a posterior over the true class. Where the item itself is ambiguous, the distribution of votes is the target: the cross-entropy against soft labels is a proper score (Week 1.11), minimised by the vote distribution.

## 8. Missing data

Rubin's classes: missing completely at random (the missingness is independent of all values), missing at random (it depends only on observed values), and missing not at random (it depends on the missing value itself). Under the first two, and a Gaussian description of the inputs with mean $\boldsymbol\mu$ and covariance $\Sigma_\xi$, the missing part given the observed part is

$$\mathbf x_m \mid \mathbf x_o \sim \mathcal N\big(\boldsymbol\mu_m + \Sigma_{mo}\Sigma_{oo}^{-1}(\mathbf x_o - \boldsymbol\mu_o),\ \ \Sigma_{mm} - \Sigma_{mo}\Sigma_{oo}^{-1}\Sigma_{om}\big) .$$

**A missing input is an input with a covariance.** Impute the conditional mean and propagate the conditional covariance by Result 3, or draw several imputations and pass each through the model (multiple imputation, the sampling form). For a pixel with $L_\text{in}$ missing, the conditional standard deviation is 0.519 and $u(F) = 1.667 \times 0.519 = 0.865$: the population standard deviation of $F$, as it must be, since $L_\text{out}$ alone says almost nothing about $F$. Filling in the population mean of $L_\text{in}$ for the scene $r = 0.45$, $F = 2.5$ gives $F = -11.9$ with no uncertainty attached. If the value is missing because of what it is (a saturated reading), the conditional distribution above is the wrong one and the mechanism has to be modelled.

## 9. Worked example: the budget through the retrieval

1. **Population.** $\Sigma_\xi = 0.00333\,\mathbf g\mathbf g^\top + 0.75\,\mathbf 1\mathbf 1^\top$: correlation 0.9983 between the radiances, principal variances in the ratio 2435:1. The information about $F$ is in the small direction, which is why the regression is badly conditioned and why the lab whitens the inputs.
2. **One pixel.** From the effects table (noise 0.50 %, band-specific 0.15 %, common 2.00 %) at the default scene, $\Sigma = \begin{pmatrix}1.675 & 3.864\\ 3.864 & 10.171\end{pmatrix}$; correlation 0.936, and 0.9944 for the calibration alone.
3. **By effect**, with $\mathbf J = \boldsymbol\beta$: 0.733, 0.220, 0.030; calibration 0.222; total 0.765. With the off-diagonal element dropped the calibration gives 2.94, a factor of 13.2.
4. **Mean of 100 such pixels.** $\sqrt{0.733^2/100 + 0.220^2 + 0.030^2} = 0.234$. With the pixels treated as independent: $0.765/10 = 0.077$, a factor of 3.1 too small.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| V2, classical error | Berkson error: no attenuation. Error that grows with the signal: the attenuation differs across the range and one correction does not fit all of it |
| $\Sigma_\delta$ known | No correction; the structural relation is not identified from second moments |
| T1, Gaussian input noise | The conditional mean is still what is learned; the slope and variance formulas no longer hold |
| N1, tangent plane over the input spread | Section 5: bias, and a variance wrong in either direction |
| Input inside the training range | The Jacobian is not the retrieval's; independently trained networks disagree |
| N3, fixed weights | An epistemic term is missing; it dominates outside the training range |
| Class-conditional label noise | Noise that depends on the features (hard cases mislabelled more often) is confounded with class overlap |
| Missing at random | The conditional distribution is wrong; model the mechanism |

## 11. Common misconceptions

1. *"With enough training data the input noise averages out."* The attenuation is a limit, not a fluctuation.
2. *"The learned model has the lower test error, so it is the better retrieval."* It is the better predictor at that noise level for that population.
3. *"Treating inputs as independent is conservative."* Thirteen times too large between bands, three times too small between pixels.
4. *"Sampling agrees with the Jacobian, so the uncertainty is right."* The linearisation is right. The function may not be.
5. *"Propagating the input noise through the trained model gives its predictive uncertainty."* It gives the spread of the output, $\lambda^2\sigma^2$, not the error, $\lambda\sigma^2$.
6. *"Label noise only adds scatter."* Asymmetric noise moves the boundary, and noisy test labels cap the measurable accuracy.
7. *"A missing value can be filled in with the mean."* Then a value that was not measured is treated as measured exactly.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| Attenuation | $\hat{\boldsymbol\beta} \to (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi\boldsymbol\beta$ | classical error, V1–V3 |
| Moment correction | $(S_{xx} - \Sigma_\delta)^{-1}\mathbf s_{xy} \to \boldsymbol\beta$ | $\Sigma_\delta$ known |
| Tweedie | $\mathbf m = \mathbf x + \Sigma_\delta\nabla\log p$; $\mathrm{Cov}(\boldsymbol\xi \mid \mathbf x) = (\partial\mathbf m/\partial\mathbf x)\Sigma_\delta$ | Gaussian input noise |
| Error of a model trained on noise | $\mathbf J\Sigma_\delta\boldsymbol\beta$, not $\mathbf J\Sigma_\delta\mathbf J^\top$ | same, linear structural relation |
| Jacobian propagation | $\mathbf J = W_LD_{L-1}\cdots D_1W_1$; $\mathrm{Cov}(f) \approx \mathbf J\Sigma\mathbf J^\top$ | N1–N3 |
| Label noise | $\tilde{\mathbf p} = T^\top\mathbf p$ | class-conditional noise |
| Missing input | conditional mean and covariance, then Result 3 | missing at random, Gaussian description |

## 13. Cross-checks

- Attenuation, classical and Berkson error, moment correction: Fuller, *Measurement Error Models*, chapter 1; Carroll, Ruppert, Stefanski & Crainiceanu, *Measurement Error in Nonlinear Models* (2nd edition), opening chapters.
- Tweedie's formula: Efron, "Tweedie's formula and selection bias", Journal of the American Statistical Association 106 (2011).
- Propagation in matrix form: JCGM 100:2008 (GUM) and JCGM 102:2011 (Supplement 2). Input noise referred to the output at training time: McHutchon & Rasmussen (reading list).
- Label noise: Northcutt, Jiang & Chuang (reading list) for confident learning; Kondylatos et al. (reading list) for noisy labels in Earth observation. Annotators: Dawid & Skene, Applied Statistics 28 (1979).
- Missing data: Rubin, "Inference and missing data", Biometrika 63 (1976); Little & Rubin, *Statistical Analysis with Missing Data*.
- Numbers of this week: `tests/test_solutions.py` in this folder.
