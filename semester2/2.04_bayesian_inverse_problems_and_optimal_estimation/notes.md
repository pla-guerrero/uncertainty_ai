# Week 2.4 — Bayesian inverse problems and optimal estimation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols (Rodgers' notation): $\mathbf x$ state, $n$ elements; $\mathbf y$ measurement, $m$ elements; $\mathbf f(\mathbf x, \mathbf b)$ forward model; $K = \partial\mathbf f/\partial\mathbf x$ Jacobian; $\mathbf b$ model parameters, which the forward model needs and the retrieval does not estimate, with best estimate $\hat{\mathbf b}$, covariance $S_b$ and $K_b = \partial\mathbf f/\partial\mathbf b$; $\boldsymbol\epsilon$ measurement noise with covariance $S_\epsilon$; $\mathbf x_a$, $S_a$ prior (a priori) mean and covariance; $\hat{\mathbf x}$ retrieval with covariance $\hat S$; $G$ gain; $A = GK$ averaging kernel; $d_s$ degrees of freedom for signal; $\lambda_i$ singular values of $\tilde K = S_\epsilon^{-1/2}KS_a^{1/2}$; $S_s$, $S_m$, $S_f$ covariances of smoothing, measurement and model-parameter error; $S_\text{ens}$ covariance of the ensemble of true states.

Dictionary to Week 1.9: $X \to K$, $\mathbf w \to \mathbf x$, $\mathbf m_0 \to \mathbf x_a$, $V_0 \to S_a$, $\Sigma \to S_\epsilon$, $\mathbf m_N \to \hat{\mathbf x}$, $V_N \to \hat S$.

Numbers that involve the oxygen band come from the teaching model in `uqcourse.spectra`; the prior $F \sim \mathcal N(1, 1^2)$ and the uncertainties of the model parameters (depth 0.1 %, shift 2 pm, height 5 m) are **assumed values**. The noise is that of the course's camera (Week 1.5): $\sigma_L = \sqrt{150L + 16}/300$ for one pixel in one frame.

## 1. The problem

Semester 1 propagated uncertainty forwards through a formula, $F = (L_\text{in} - dL_\text{out})/(1 - d)$. A formula exists because two bands and two unknowns happen to give a square system. In general a measurement is related to the wanted quantities by a forward model $\mathbf y = \mathbf f(\mathbf x, \mathbf b) + \boldsymbol\epsilon$ that cannot be solved for $\mathbf x$: there are fewer independent measurements than unknowns, or noise is amplified beyond use. This week treats the retrieval as Bayesian inference on $\mathbf x$. The linear-Gaussian case is the regression of Week 1.9 in the notation of atmospheric sounding; what is new is the vocabulary for reading it (gain, averaging kernel, degrees of freedom) and an error analysis that separates what the posterior covariance contains from what it does not.

## 2. Ill-posedness, and regularisation as a prior

A problem is **well-posed** (Hadamard) if a solution exists, is unique and depends continuously on the data. For $\mathbf y = K\mathbf x$ all three are read off the singular value decomposition $K = U\Lambda V^\top$: data components outside the range of $K$ have no solution; directions $\mathbf v_i$ with zero singular value are invisible; and the least-squares solution $\sum_i (\mathbf u_i^\top\mathbf y/\Lambda_i)\,\mathbf v_i$ multiplies noise by $1/\Lambda_i$.

**The two-band camera.** State $(r, F)$, $K = \begin{pmatrix} E_\text{in}/\pi & 1 \\ E_\text{out}/\pi & 1 \end{pmatrix} = \begin{pmatrix} 152.8 & 1 \\ 382.0 & 1 \end{pmatrix}$. Its singular values are 411.4 and 0.557, a condition number of 738. The solution is unique, and the problem is ill-conditioned: $1/0.557 = 1.795$ is, to four digits, the length of the $F$-row of $K^{-1}$, $(1, -d)/(1 - d) = (1.667, -0.667)$. A relative difference between the two radiances is amplified by $1.667 \times 62.6/2 + 0.667 \times 154.3/2 = 103.6$, the differential-mode gain of Week 1.6. Add a reflectance slope as a third unknown and $K$ has two rows and three columns: one direction of the state leaves the measurement unchanged, and the problem is under-determined.

**Regularisation.** The classical remedy (Tikhonov) minimises $\lVert\mathbf y - K\mathbf x\rVert^2 + \alpha\lVert\mathbf x - \mathbf x_a\rVert^2$. More generally,

$$J(\mathbf x) = (\mathbf y - K\mathbf x)^\top S_\epsilon^{-1}(\mathbf y - K\mathbf x) + (\mathbf x - \mathbf x_a)^\top S_a^{-1}(\mathbf x - \mathbf x_a) = -2\log p(\mathbf x \mid \mathbf y) + \text{const}$$

for Gaussian noise and the prior $\mathcal N(\mathbf x_a, S_a)$. The penalty is a prior, the minimiser is the maximum of the posterior (MAP), and $\alpha = \sigma^2/\sigma_a^2$ is a ratio of noise variance to prior variance. Choosing a regularisation parameter is choosing a prior variance; the Bayesian reading adds the rest of the posterior, and a meaning for $\alpha$ that can be argued about.

## 3. Result 1: the linear-Gaussian solution

**Assumptions.** **O1** $\mathbf y = K\mathbf x + \boldsymbol\epsilon$, $\boldsymbol\epsilon \sim \mathcal N(0, S_\epsilon)$, independent of $\mathbf x$. **O2** $\mathbf x \sim \mathcal N(\mathbf x_a, S_a)$. **O3** $K$ is known exactly: the forward model and its parameters $\mathbf b$ are right.

**Claim.** $\mathbf x \mid \mathbf y \sim \mathcal N(\hat{\mathbf x}, \hat S)$ with

$$\hat S = \big(K^\top S_\epsilon^{-1}K + S_a^{-1}\big)^{-1}, \qquad \hat{\mathbf x} = \mathbf x_a + G(\mathbf y - K\mathbf x_a), \qquad G = \hat SK^\top S_\epsilon^{-1} = S_aK^\top\big(KS_aK^\top + S_\epsilon\big)^{-1} .$$

*Derivation.* By the dictionary, O1–O3 are B1–B3 of Week 1.9, so $\hat S = V_N$ and $\hat{\mathbf x} = \hat S\big(S_a^{-1}\mathbf x_a + K^\top S_\epsilon^{-1}\mathbf y\big)$. From the definition of $\hat S$, $\hat SS_a^{-1} = I - \hat SK^\top S_\epsilon^{-1}K$; inserting this, $\hat{\mathbf x} = \mathbf x_a + \hat SK^\top S_\epsilon^{-1}(\mathbf y - K\mathbf x_a)$, which is the first form of $G$. For the second, expand both sides of

$$K^\top S_\epsilon^{-1}\big(KS_aK^\top + S_\epsilon\big) = \big(K^\top S_\epsilon^{-1}K + S_a^{-1}\big)S_aK^\top$$

(each is $K^\top S_\epsilon^{-1}KS_aK^\top + K^\top$), then multiply by $\hat S$ from the left and by $(KS_aK^\top + S_\epsilon)^{-1}$ from the right. $\qquad\blacksquare$

The retrieval is the prior mean plus the gain times the part of the measurement the prior did not predict. The first form inverts an $n \times n$ matrix and needs $S_a^{-1}$; the second inverts an $m \times m$ matrix and works when $S_a$ is singular or $n$ is large. The second is the Kalman gain of Week 2.5 and the Gaussian-process formula of Week 2.1.

## 4. Result 2: averaging kernel, degrees of freedom, information

**Claim.** Under O1–O3, with the true state $\mathbf x$:

(i) $\hat{\mathbf x} - \mathbf x_a = A(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon$, with $A = GK = I - \hat SS_a^{-1}$.
(ii) $d_s = \operatorname{tr}A = \sum_i \lambda_i^2/(1 + \lambda_i^2)$.
(iii) The information gained, $H = \tfrac12\log_2\lvert S_a\hat S^{-1}\rvert$, equals $\tfrac12\sum_i\log_2(1 + \lambda_i^2)$ bits.

*Derivation.* (i) Insert $\mathbf y = K\mathbf x + \boldsymbol\epsilon$ into $\hat{\mathbf x} = \mathbf x_a + G(\mathbf y - K\mathbf x_a)$; and $GK = \hat SK^\top S_\epsilon^{-1}K = \hat S(\hat S^{-1} - S_a^{-1})$. (ii), (iii) Write $\hat S^{-1} = S_a^{-1/2}\big(I + \tilde K^\top\tilde K\big)S_a^{-1/2}$. Then $A = S_a^{1/2}\big(I + \tilde K^\top\tilde K\big)^{-1}\tilde K^\top\tilde K\,S_a^{-1/2}$ is similar to a matrix with eigenvalues $\lambda_i^2/(1 + \lambda_i^2)$, and $\lvert S_a\hat S^{-1}\rvert = \lvert I + \tilde K^\top\tilde K\rvert = \prod_i(1 + \lambda_i^2)$. $\qquad\blacksquare$

**Reading it.**

- $A = \partial\hat{\mathbf x}/\partial\mathbf x$. Row $i$ says how the retrieved element $i$ responds to each element of the true state: the diagonal is the fraction of a true departure from the prior that is returned, the off-diagonal entries are cross-talk. For a profile or a map the row is the point-spread function of the product.
- $\lambda_i$ is a signal-to-noise ratio: the prior standard deviation of one independent pattern of the state over the noise standard deviation of its measurement. A pattern with $\lambda \gg 1$ is measured, and counts 1; with $\lambda \ll 1$ it is returned as the prior, and counts 0.
- $d_s$ is the number of independent quantities measured. It is $\gamma$ of Week 1.9, the number of well-determined parameters, and the trace of the smoother matrix of a Gaussian process.
- **Exactly determined limit.** If $K$ is square and invertible and $S_a^{-1} \to 0$, then $G \to K^{-1}$, $A \to I$, $d_s \to n$ and $\hat S \to K^{-1}S_\epsilon K^{-\top}$. For the two-band camera $G$ is the FLD and $\hat S$ is the law of propagation of Week 1.1: $u(F) = 0.636$, $u(r) = 0.0026$, correlation $-0.90$ for one pixel-frame.
- In the teaching model, eight channels across the band and the state (reflectance, slope, fluorescence) give $\lambda = (278, 13.1, 2.36)$ for one pixel-frame: $d_s = 2.84$, and 85 % of a departure of $F$ from the prior mean is returned.

> **Why?** For the two-band camera with a flat prior, $A = I$. Explain why that is a statement about the prior and not about the quality of the retrieval.

## 5. Result 3: Rodgers' error decomposition

The retrieval is now applied to the world, where O2 and O3 need not hold.

**Assumptions.** **E1** The measurement is $\mathbf y = \mathbf f(\mathbf x, \mathbf b) + \boldsymbol\epsilon$ with true state $\mathbf x$, true model parameters $\mathbf b$ and $\mathbb E[\boldsymbol\epsilon] = 0$, $\mathrm{Cov}(\boldsymbol\epsilon) = S_\epsilon$. **E2** The retrieval is $\hat{\mathbf x} = \mathbf x_a + G\big[\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b})\big]$ for some gain $G$ (the optimal one or any other). **E3** $\mathbf f$ is linear in $\mathbf x$ and $\mathbf b$ between $(\mathbf x_a, \hat{\mathbf b})$ and $(\mathbf x, \mathbf b)$, with Jacobians $K$ and $K_b$. **E4** $\mathbf x$, $\mathbf b$ and $\boldsymbol\epsilon$ are mutually independent; over the ensemble considered, $\mathbb E[\mathbf x] = \mathbf x_a$, $\mathrm{Cov}(\mathbf x) = S_\text{ens}$, $\mathbb E[\mathbf b] = \hat{\mathbf b}$, $\mathrm{Cov}(\mathbf b) = S_b$.

**Claim.** (i) Under E1–E3,

$$\hat{\mathbf x} - \mathbf x = \underbrace{(A - I)(\mathbf x - \mathbf x_a)}_{\text{smoothing error}} + \underbrace{G\boldsymbol\epsilon}_{\text{measurement error}} + \underbrace{GK_b(\mathbf b - \hat{\mathbf b})}_{\text{model-parameter error}}, \qquad A = GK .$$

(ii) With E4 the error has mean zero and covariance $S_s + S_m + S_f$, where

$$S_s = (A - I)S_\text{ens}(A - I)^\top, \qquad S_m = GS_\epsilon G^\top, \qquad S_f = GK_bS_bK_b^\top G^\top .$$

(iii) For the optimal gain of Result 1 and $S_\text{ens} = S_a$: $S_s + S_m = \hat S$.

*Derivation.* (i) By E1 and E3,

$$\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b}) = \mathbf f(\mathbf x, \mathbf b) - \mathbf f(\mathbf x_a, \hat{\mathbf b}) + \boldsymbol\epsilon = K(\mathbf x - \mathbf x_a) + K_b(\mathbf b - \hat{\mathbf b}) + \boldsymbol\epsilon .$$

Insert into E2 and subtract $\mathbf x$:

$$\hat{\mathbf x} - \mathbf x = (\mathbf x_a - \mathbf x) + GK(\mathbf x - \mathbf x_a) + GK_b(\mathbf b - \hat{\mathbf b}) + G\boldsymbol\epsilon = (GK - I)(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon + GK_b(\mathbf b - \hat{\mathbf b}) .$$

(ii) Each term is a fixed matrix times a zero-mean vector, and the three vectors are independent by E4; the covariance of $M\mathbf v$ is $M\,\mathrm{Cov}(\mathbf v)M^\top$, and covariances of independent terms add. (iii) From Result 2, $A - I = -\hat SS_a^{-1}$, and $G = \hat SK^\top S_\epsilon^{-1}$. Hence

$$S_s + S_m = \hat SS_a^{-1}\,S_a\,S_a^{-1}\hat S + \hat SK^\top S_\epsilon^{-1}\,S_\epsilon\,S_\epsilon^{-1}K\hat S = \hat S\big(S_a^{-1} + K^\top S_\epsilon^{-1}K\big)\hat S = \hat S\hat S^{-1}\hat S = \hat S . \qquad\blacksquare$$

**What it means.**

- **Smoothing error.** For one scene it is a bias, $(A - I)(\mathbf x - \mathbf x_a)$: the part of the scene's departure from the prior that the retrieval withholds. Over an ensemble of scenes it is a variance. These are the two coverages of Week 1.9. To evaluate $S_s$ the covariance of the real ensemble is needed, and $S_a$ is often only a convenient constraint.
- **Measurement error** is the only term that falls as $1/\sqrt n$ when pixels or frames are averaged.
- **Model-parameter error** is the same for every pixel and frame that shares $\mathbf b$. It does not average, and it is the floor of Week 2.2.
- **$\hat S$ contains the first two and only them**, and the first only if the prior describes the ensemble. The covariance to report is $\hat S + S_f$ at best.
- A fourth term belongs to the list: if the forward model used differs from the real physics by $\Delta\mathbf f$, the error has a further part $G\Delta\mathbf f$. It can only be evaluated with a better model (Week 2.6).

> **Why?** $\hat S$ is often delivered as "the retrieval error covariance". List the conditions under which it is the covariance of $\hat{\mathbf x} - \mathbf x$, and say which of them can be checked from the data of a two-band camera.

## 6. The two-band camera in these terms

With a flat prior, $G = K^{-1}$: $S_s = 0$ and $S_m$ is the propagated noise. Everything else the earlier weeks found is $S_f$, with one row of $GK_b$ per effect:

| Model parameter | $F$-row of $GK_b$ (magnitude) | Assumed $u(b)$ | Contribution to $F$ |
|---|---|---|---|
| $\ln d$ (band depth as determined) | 101.86 (the gain $G$ of Week 1.7) | 0.1 % | 0.102 |
| spectral shift since then | $101.86 \times 0.37$ per nm | 2 pm | 0.075 |
| height above the target | 0.0092 per m (Week 1.8) | 5 m | 0.046 |
| reflectance slope (assumed zero) | 713 per nm$^{-1}$ | — | $+0.143$ for 0.0002 |
| **total of the first three** | | | **0.135** |

The noise of one pixel-frame is 0.636; it equals 0.135 after 22 pixel-frames. For the mean of a plot of 1000 pixels in six frames the noise is 0.008 and $\hat S$ reports that; the model-parameter term is 16 times larger. The reflectance slope is the null direction of section 2: it cannot be retrieved from two bands, so it must be a model parameter, and fixing it at zero is a prior of zero width.

## 7. Non-linear forward models: the MAP and the posterior

For a non-linear $\mathbf f$ the posterior is not Gaussian. Optimal estimation finds its maximum by Gauss–Newton iteration, with $K_i = K(\mathbf x_i)$:

$$\mathbf x_{i+1} = \mathbf x_a + \big(K_i^\top S_\epsilon^{-1}K_i + S_a^{-1}\big)^{-1}K_i^\top S_\epsilon^{-1}\big[\mathbf y - \mathbf f(\mathbf x_i) + K_i(\mathbf x_i - \mathbf x_a)\big],$$

and reports $\hat S$ from the last Jacobian: a Laplace approximation with the Gauss–Newton matrix in place of the Hessian (Week 1.14).

- The approximation is good when $\mathbf f$ is linear across the width of the posterior (Rodgers: *moderately non-linear*). Iteration is needed to find the solution; linear error analysis is valid at it.
- It fails when the curvature matters inside the posterior. Then mode, mean and median differ. The MAP is the Bayes estimate for a loss that rewards only exact hits; the posterior mean minimises the mean squared error (Week 1.12). The MAP also moves under a change of variables, and posterior probabilities do not.
- **A case that no first-order budget sees.** Put the in-band filter at the depth minimum (Week 1.7), where $\partial d/\partial\delta = 0$ for a spectral shift $\delta$. The linearised retrieval has the error $c\,\delta^2 + G\epsilon$, with $c = 88$ nm$^{-2}$ in the teaching model. For $\delta \sim \mathcal N(0, \sigma_\delta^2)$, $\sigma_\delta = 0.03$ nm, and noise $s = 0.062$ (a hundred pixel-frames): a bias of $c\sigma_\delta^2 = 0.079$, a standard deviation of $\sqrt{2c^2\sigma_\delta^4 + s^2} = 0.128$, twice the reported one, and a one-sided tail. $K_b$ is zero, so $S_f$ is zero. Sampling the posterior (Week 1.13) or expanding to second order is the remedy.

## 8. The function-space view

A map of $F$ is a discretised function $F(s)$. Treating it as $n$ unrelated unknowns makes the result depend on the grid.

- **White prior**, $S_a = \sigma_a^2I$, with $K = I$ and noise $\sigma^2$ per pixel: $d_s = n\,\sigma_a^2/(\sigma_a^2 + \sigma^2)$. Divide each pixel into $k$ (noise variance $k\sigma^2$ each): $d_s = nk\,\sigma_a^2/(\sigma_a^2 + k\sigma^2)$. For $n = 200$, $\sigma_a = 0.4$, $\sigma = 0.26$: 141 at $k = 1$, 297 at $k = 4$, towards 473 as $k \to \infty$. The data are the same light; the prior has changed, because the variance it gives to the mean over a fixed area is $\sigma_a^2/k$.
- **A prior on the function**, a Gaussian process with a variance and a correlation length in physical units (Weeks 2.1 and 2.2), gives the same statement about every area on every grid: $d_s$ is 13.3 on both grids in the lab. With $K = I$ the optimal estimate is Gaussian-process regression, $A = S_a(S_a + S_\epsilon)^{-1}$, and its rows are the smoothing kernel.
- This is the programme of Stuart's article: define prior and posterior on the function space, show that the posterior depends continuously on the data there, and discretise last. An algorithm built that way does not degrade as the grid is refined, and a regularisation parameter "per pixel" does.
- A spatial prior trades measurement error for smoothing error. When the level of the field is left free, the rows of $A$ sum to one, so an error common to all pixels passes through unchanged: a prior on the scene cannot remove an error of the forward model.

## 9. Worked example

One pixel, one frame, default scene; flat prior on $r$, assumed prior $F \sim \mathcal N(1, 1^2)$.

1. **Noise.** $\sigma_\text{in} = 0.323$, $\sigma_\text{out} = 0.507$; FLD: $u^2(F) = 1.667^2 \times 0.323^2 + 0.667^2 \times 0.507^2 = 0.290 + 0.114$, so $\sigma = 0.636$.
2. **Retrieval of $F$.** $\lambda = 1/0.636 = 1.57$; $A = G = \lambda^2/(1 + \lambda^2) = 0.712$; $\hat S = 0.712 \times 0.405 = 0.288$, a standard deviation of 0.537; $H = \tfrac12\log_2(1 + \lambda^2) = 0.90$ bits.
3. **A reading.** The FLD gives 1.9: $\hat F = 1 + 0.712 \times 0.9 = 1.641$.
4. **Errors.** For the scene $F = 1.5$: smoothing error $(0.712 - 1) \times 0.5 = -0.144$, measurement error with standard deviation $0.712 \times 0.636 = 0.453$. Over scenes from the prior: $S_s = 0.288^2 = 0.083$, $S_m = 0.453^2 = 0.205$, sum $0.288 = \hat S$.
5. **Six frames.** $\sigma = 0.260$, $A = 0.937$, posterior standard deviation 0.251. The prior now matters little, and the model-parameter term of section 6, 0.135, is half the noise.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| O1, linear model | Gauss–Newton; a non-Gaussian posterior when the curvature matters within its width (section 7) |
| O1, noise covariance | $\hat S$ scales with it. With $m > n$ the residuals test it; two bands and two unknowns leave no residuals |
| O2, prior describes the ensemble | $\hat S$ misstates the smoothing error; atypical scenes are biased towards $\mathbf x_a$ |
| O3, model parameters exact | $S_f$: common to pixels, absent from $\hat S$ |
| Forward model is the physics | $G\Delta\mathbf f$: absent from every term above |
| Prior stated per pixel | The result depends on the grid (section 8) |

## 11. Common misconceptions

1. *"Optimal estimation is an alternative to Bayesian inference."* It is the Gaussian posterior of Week 1.9, with a vocabulary for reading it.
2. *"Regularisation is a numerical device without assumptions."* It is a prior, and the regularisation parameter is a variance ratio.
3. *"$A = I$ means an ideal retrieval."* It means the prior contributes nothing. Noise and model-parameter errors are untouched.
4. *"$\hat S$ is the error covariance of the product."* Only if the prior describes the ensemble and the forward model and its parameters are exact.
5. *"Averaging pixels reduces the retrieval error as $1/\sqrt N$."* Only $S_m$.
6. *"The MAP is the best estimate."* For one loss function. In a skewed posterior it can be the least representative point.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| Posterior | $\hat S = (K^\top S_\epsilon^{-1}K + S_a^{-1})^{-1}$, $\hat{\mathbf x} = \mathbf x_a + G(\mathbf y - K\mathbf x_a)$ | O1–O3 |
| Gain | $G = \hat SK^\top S_\epsilon^{-1} = S_aK^\top(KS_aK^\top + S_\epsilon)^{-1}$ | same |
| Averaging kernel | $A = GK = I - \hat SS_a^{-1}$ | same |
| Degrees of freedom, information | $d_s = \sum\lambda_i^2/(1 + \lambda_i^2)$; $H = \tfrac12\sum\log_2(1 + \lambda_i^2)$ | same |
| Exactly determined | $G = K^{-1}$, $A = I$, $\hat S = K^{-1}S_\epsilon K^{-\top}$ | square $K$, flat prior |
| Error decomposition | $\hat{\mathbf x} - \mathbf x = (A - I)(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon + GK_b(\mathbf b - \hat{\mathbf b})$ | E1–E3 |
| Consistency | $S_s + S_m = \hat S$ | optimal $G$, $S_\text{ens} = S_a$ |
| Non-linear | Gauss–Newton to the MAP; $\hat S$ from the last Jacobian | near-linear within the posterior |

## 13. Cross-checks

- Rodgers, *Inverse Methods for Atmospheric Sounding*, chapters 2 to 5: information content and degrees of freedom, error analysis and characterisation, optimal linear methods, non-linear problems. His $S_e$ for the ensemble is $S_\text{ens}$ here.
- Stuart, "Inverse problems: a Bayesian perspective", Acta Numerica 19 (2010): the function-space formulation and well-posedness of the posterior.
- The regression posterior and $\gamma$: Week 1.9 and Bishop, *Pattern Recognition and Machine Learning*, chapter 3.
- Numbers of this week: `tests/test_solutions.py` in this folder.
