# Week 3.11 — Generative models as posterior samplers

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf x_0 \in \mathbb R^k$ the unknown, in standardised units; $\mathbf x_t$ its noisy version at time $t$; $a = a(t)$, $s = s(t)$ with $a^2 + s^2 = 1$; $\hat{\mathbf x}_0(\mathbf x_t) = \mathbb E[\mathbf x_0 \mid \mathbf x_t]$; $C_t = \mathrm{Cov}(\mathbf x_0 \mid \mathbf x_t)$; $J_t = \partial\hat{\mathbf x}_0/\partial\mathbf x_t$; $\mathbf y = f(\mathbf x_0) + \mathbf n$, $\mathbf n \sim \mathcal N(0, R)$; $H = \partial f/\partial\mathbf x_0$; $\mathbf g$ the guidance; $\lambda$ prior variance over noise variance of one measured direction; $M$ ensemble size.

## 1. The problem

Markov chain Monte Carlo (Week 1.13) needs a likelihood and starts afresh for every pixel. Neural posterior estimation (Week 2.6) needs a density model that can be normalised. A diffusion model is a third route: it learns to remove noise, and sampling runs that operation backwards. For an inverse problem there are two ways to bring in the measurement. Either the network is trained on pairs and sees $\mathbf y$ as an input (section 4), or it is trained on the population alone and the likelihood is added while sampling (section 5). The first is a regression with a clean guarantee. The second contains an approximation, which this week locates, evaluates in closed form (section 6) and repairs as far as possible (section 7). What comes out is an ensemble of $M$ members, and section 8 says how to score one.

## 2. Forward process, score, reverse process

This section restates what is needed from the week *Generative density models*.

- **Forward.** $d\mathbf x = -\tfrac12\beta(t)\,\mathbf x\,dt + \sqrt{\beta(t)}\,d\mathbf W$ from $t = 0$ to $T$. Its solution is $\mathbf x_t = a\,\mathbf x_0 + s\,\boldsymbol\varepsilon$ with $\boldsymbol\varepsilon \sim \mathcal N(0, I)$ independent of $\mathbf x_0$ and $a^2 = \exp\big(-\int_0^t\beta\big)$. At $T$, $a \approx 0$ and $\mathbf x_T$ is nearly standard normal.
- **Score.** $\nabla\log p_t(\mathbf x_t)$, the gradient of the log density of $\mathbf x_t$.
- **Reverse.** Starting from $\mathbf x_T$ and running time backwards, both the stochastic equation $d\mathbf x = \big[-\tfrac12\beta\mathbf x - \beta\nabla\log p_t\big]dt + \sqrt\beta\,d\bar{\mathbf W}$ and the ordinary equation $d\mathbf x = \big[-\tfrac12\beta\mathbf x - \tfrac12\beta\nabla\log p_t\big]dt$ (the probability-flow ODE) pass through the marginals $p_t$ and end in $p_0$.

If $\nabla\log p_t(\mathbf x_t)$ is replaced by $\nabla\log p_t(\mathbf x_t \mid \mathbf y)$, the same two equations end in $p(\mathbf x_0 \mid \mathbf y)$: conditioning on $\mathbf y$ changes the initial distribution of the forward process and nothing else, because the noise does not know $\mathbf y$. The whole task is to obtain the conditional score.

## 3. Result 1: Tweedie's formula

**Assumptions.** **T1** $\mathbf x_t = a\mathbf x_0 + s\boldsymbol\varepsilon$, $a, s > 0$, $\boldsymbol\varepsilon \sim \mathcal N(0, I)$ independent of $\mathbf x_0$. **T2** $\mathbf x_0$ has any distribution, with or without a density. **T3** (for the last formula) $\mathbf y$ depends on $\mathbf x_t$ only through $\mathbf x_0$: $p(\mathbf y \mid \mathbf x_0, \mathbf x_t) = p(\mathbf y \mid \mathbf x_0)$.

**Claim.**

$$\hat{\mathbf x}_0(\mathbf x_t) = \frac{\mathbf x_t + s^2\nabla\log p_t(\mathbf x_t)}{a}, \qquad C_t = \frac{s^2}{a^2}\big(I + s^2\nabla\nabla^\top\log p_t(\mathbf x_t)\big) = \frac{s^2}{a}\,J_t, \qquad \mathbb E[\mathbf x_0 \mid \mathbf x_t, \mathbf y] = \frac{\mathbf x_t + s^2\nabla\log p_t(\mathbf x_t \mid \mathbf y)}{a} .$$

*Derivation.* Write $\phi_t(\mathbf x_t; \mathbf x_0) = \mathcal N(\mathbf x_t; a\mathbf x_0, s^2I)$, so that $p_t(\mathbf x_t) = \int\phi_t(\mathbf x_t; \mathbf x_0)\,dP(\mathbf x_0)$.

*First order.* The normal density and its derivatives are bounded, so the gradient may be taken inside the integral. With $\nabla\phi_t = \phi_t\,(a\mathbf x_0 - \mathbf x_t)/s^2$,

$$\frac{\nabla p_t}{p_t} = \frac{1}{s^2}\int(a\mathbf x_0 - \mathbf x_t)\,\frac{\phi_t\,dP(\mathbf x_0)}{p_t} = \frac{a\,\mathbb E[\mathbf x_0 \mid \mathbf x_t] - \mathbf x_t}{s^2},$$

because $\phi_t\,dP/p_t$ is the distribution of $\mathbf x_0$ given $\mathbf x_t$ (Bayes). Solving for the mean gives the first formula.

*Second order.* Differentiate $\nabla\phi_t$ once more: $\nabla\nabla^\top\phi_t = \phi_t\big[(a\mathbf x_0 - \mathbf x_t)(a\mathbf x_0 - \mathbf x_t)^\top/s^4 - I/s^2\big]$. Dividing by $p_t$ and integrating, $\nabla\nabla^\top p_t/p_t = \mathbb E\big[(a\mathbf x_0 - \mathbf x_t)(a\mathbf x_0 - \mathbf x_t)^\top \mid \mathbf x_t\big]/s^4 - I/s^2$. Since $\nabla\nabla^\top\log p_t = \nabla\nabla^\top p_t/p_t - (\nabla p_t/p_t)(\nabla p_t/p_t)^\top$, and the last product is the outer product of the conditional mean of $(a\mathbf x_0 - \mathbf x_t)/s^2$, the second moment becomes a covariance: $\nabla\nabla^\top\log p_t = a^2C_t/s^4 - I/s^2$. Solving for $C_t$ gives the second formula. Differentiating the first formula, $J_t = (I + s^2\nabla\nabla^\top\log p_t)/a$, which is $(a/s^2)\,C_t$.

*Conditional.* Repeat the first step with $dP(\mathbf x_0 \mid \mathbf y)$ in place of $dP(\mathbf x_0)$. By T3, $\mathbf x_t$ given $\mathbf x_0$ and $\mathbf y$ still has density $\phi_t$, so nothing else changes. $\qquad\blacksquare$

**What it means.** A denoiser and a score are the same object in two notations, and the derivative of a denoiser is a posterior covariance. Week 3.2 met the case $a = 1$ as attenuation. For $\mathbf x_0 \sim \mathcal N(0, I)$: $\nabla\log p_t = -\mathbf x_t$, $\hat{\mathbf x}_0 = a\mathbf x_t$, $C_t = s^2I$.

## 4. Result 2: the conditional model

**Assumptions.** **N1** Pairs $(\mathbf x_0, \mathbf y)$ are drawn from the joint distribution, by simulation or from matched data. **N2** The network class contains the minimiser and training finds it. **N3** Every $t$ has positive weight $w(t)$.

**Claim.** The minimiser of $\mathbb E\,w(t)\lVert D(\mathbf x_t, t, \mathbf y) - \mathbf x_0\rVert^2$ over functions $D$ is $\mathbb E[\mathbf x_0 \mid \mathbf x_t, \mathbf y]$, and $\big(aD - \mathbf x_t\big)/s^2$ is then the conditional score.

*Derivation.* For fixed $(\mathbf x_t, t, \mathbf y)$, $\mathbb E[\lVert D - \mathbf x_0\rVert^2 \mid \mathbf x_t, t, \mathbf y] = \lVert D - \mathbb E[\mathbf x_0 \mid \mathbf x_t, \mathbf y]\rVert^2 + \operatorname{tr}\mathrm{Cov}(\mathbf x_0 \mid \mathbf x_t, \mathbf y)$, and only the first term depends on $D$. Insert the minimiser into the conditional formula of Result 1. $\qquad\blacksquare$

- **No likelihood is evaluated**, only simulated. What Week 2.6 said of amortised inference applies: the guarantee is an average over the simulator's $p(\mathbf y)$, and the model is tied to the noise level, prior and observation operator it was trained with.
- **Flow matching is the same regression.** On the path $\mathbf x_\varphi = \cos\varphi\,\mathbf x_0 + \sin\varphi\,\boldsymbol\varepsilon$ the velocity target is $\dot{\mathbf x}_\varphi = a\boldsymbol\varepsilon - s\mathbf x_0 = (a\mathbf x_\varphi - \mathbf x_0)/s$. Its conditional mean is $\mathbf v = (a\mathbf x_\varphi - \mathbb E[\mathbf x_0 \mid \mathbf x_\varphi, \mathbf y])/s$: an affine function of the denoiser. Solving $d\mathbf x/d\varphi = \mathbf v$ from $\pi/2$ to 0 is the probability-flow ODE. The lab trains one network this way. The package `sbi` offers both as `NPSE` (score) and `FMPE` (flow matching); the lab does not use them.

## 5. Result 3: guidance, and the step that is an approximation

Bayes' rule for $\mathbf x_t$ gives the **exact** identity

$$\nabla\log p_t(\mathbf x_t \mid \mathbf y) = \nabla\log p_t(\mathbf x_t) + \nabla\log p_t(\mathbf y \mid \mathbf x_t), \qquad p_t(\mathbf y \mid \mathbf x_t) = \int p(\mathbf y \mid \mathbf x_0)\,p(\mathbf x_0 \mid \mathbf x_t)\,d\mathbf x_0 \tag{1}$$

(the integral uses T3). The first term is the unconditional model. The second would require the distribution of $\mathbf x_0$ given $\mathbf x_t$, and the network supplies only its mean.

**The approximation of diffusion posterior sampling (DPS, Chung et al.).**

$$p_t(\mathbf y \mid \mathbf x_t) = \mathbb E\big[p(\mathbf y \mid \mathbf x_0) \mid \mathbf x_t\big] \ \approx\ p\big(\mathbf y \mid \mathbb E[\mathbf x_0 \mid \mathbf x_t]\big) = p(\mathbf y \mid \hat{\mathbf x}_0) . \tag{2}$$

In the formula for the score this exchange of expectation and function is the only approximation; the errors of training and of finite steps come on top. It replaces $p(\mathbf x_0 \mid \mathbf x_t)$ by a point mass at its mean. With Gaussian noise and the chain rule the guidance becomes

$$\mathbf g_\text{DPS} = \nabla_{\mathbf x_t}\log p(\mathbf y \mid \hat{\mathbf x}_0) = J_t^\top H^\top R^{-1}\big(\mathbf y - f(\hat{\mathbf x}_0)\big) .$$

**Claim A (size of the exchange, one datum).** For scalar $y$ with noise $\sigma$ and a function $f$ with Lipschitz constant $\ell$, $\big\lvert p_t(y \mid \mathbf x_t) - p(y \mid \hat{\mathbf x}_0)\big\rvert \le \dfrac{e^{-1/2}\,\ell}{\sqrt{2\pi}\,\sigma^2}\,\mathbb E\big[\lVert\mathbf x_0 - \hat{\mathbf x}_0\rVert \mid \mathbf x_t\big]$.

*Derivation.* The left side is $\lvert\mathbb E[h(\mathbf x_0) - h(\hat{\mathbf x}_0)]\rvert \le \mathbb E\lvert h(\mathbf x_0) - h(\hat{\mathbf x}_0)\rvert$ with $h(\mathbf x) = \mathcal N(y; f(\mathbf x), \sigma^2)$. The slope of a normal density is largest one standard deviation from its centre, where it is $e^{-1/2}/(\sqrt{2\pi}\,\sigma^2)$; multiply by $\ell$. $\qquad\blacksquare$

**Claim B (linear-Gaussian case).** Let $\mathbf x_0 \sim \mathcal N(\boldsymbol\mu, \Sigma)$ and $f(\mathbf x) = H\mathbf x$. Then $C_t$ does not depend on $\mathbf x_t$ and

$$p_t(\mathbf y \mid \mathbf x_t) = \mathcal N\big(\mathbf y;\ H\hat{\mathbf x}_0,\ R + HC_tH^\top\big), \qquad \mathbf g_\text{exact} = J_t^\top H^\top\big(R + HC_tH^\top\big)^{-1}\big(\mathbf y - H\hat{\mathbf x}_0\big) .$$

For $\mathbf x_0 \sim \mathcal N(0, 1)$, $y = x_0 + n$ and $\lambda = 1/\sigma^2$: $\mathbf g_\text{DPS}/\mathbf g_\text{exact} = 1 + \lambda s^2$.

*Derivation.* Given $\mathbf x_t$, $\mathbf x_0$ is normal with mean $\hat{\mathbf x}_0$ and a covariance that is the same for every $\mathbf x_t$; $\mathbf y$ is a linear function of it plus independent noise, so means and covariances add. Only the mean depends on $\mathbf x_t$, with derivative $HJ_t$. In the scalar case $C_t = s^2$ and the ratio is $(1/\lambda + s^2)/(1/\lambda)$. $\qquad\blacksquare$

**What it means.** For linear $f$, DPS has the right mean and forgets a variance: the uncertainty that $\mathbf x_0$ still has at time $t$. The measurement is trusted as if the current estimate were certain, so the pull towards the data is too strong, by $1 + \lambda$ at the noise end and by nothing at the data end.

**On the size of the error.** Chung et al. bound the gap in the density (2) and remark that it can approach zero as $\sigma \to \infty$. Claim A shows the same. A small absolute gap between densities is a weak statement, since both densities then tend to zero; Claim B gives the relevant ratio, and it confirms the remark: $\lambda s^2 \to 0$. At the other end the bound of Claim A diverges. The constant printed in the arXiv version consulted (compare the published one) contains $e^{-1/(2\sigma^2)}$ and would vanish as $\sigma \to 0$, which the true gap does not: for $\hat x_0 = 0$, $s^2 = 0.5$, $y = 0.5$, $\sigma = 0.1$ it is 0.437. The small-noise limit is where the approximation is worst.

> **Why?** Early in the sampling $\hat{\mathbf x}_0$ is a poor estimate, and the DPS guidance is at its most overconfident. Why does the error not simply wash out in the later steps, where the guidance is nearly right?

## 6. Result 4: the distribution that DPS samples

**Assumptions.** **G1** $x_0 \sim \mathcal N(0, 1)$, $y = x_0 + n$, $n \sim \mathcal N(0, 1/\lambda)$. **G2** The exact unconditional score and guidance (2) with weight one. **G3** The reverse equation is solved without discretisation error, from $a = 0$.

**Claim.** The stochastic sampler ends in $\mathcal N(m, V)$ with

$$m = (1 - e^{-\lambda})\,y, \qquad V = \frac{1 - e^{-2\lambda}}{2\lambda}, \qquad\text{against the posterior}\quad \frac{\lambda}{1 + \lambda}\,y, \quad \frac{1}{1 + \lambda} .$$

For every $\lambda > 0$, $V$ is smaller than the posterior variance, and the ratio tends to ½ as $\lambda \to \infty$. The probability-flow ODE with the same guidance ends with variance $e^{-\lambda}$.

*Derivation.* The guided score is $-x + a\lambda(y - ax)$. Use $u = a^2$ as clock: it runs from 0 to 1 during sampling, and since $a^2 = e^{-\int\beta}$, a backward step $d\tau$ has $du = \beta u\,d\tau$. The reverse equation becomes

$$dx = -\Big(\frac{1}{2u} + \lambda\Big)x\,du + \frac{\lambda y}{\sqrt u}\,du + \frac{1}{\sqrt u}\,dW_u .$$

It is linear, so $x$ stays normal. *Mean:* $\dfrac{d}{du}\big(\sqrt u\,e^{\lambda u}m\big) = \lambda y\,e^{\lambda u}$, hence $m(1) = y(1 - e^{-\lambda})$. *Variance:* $V' = -(1/u + 2\lambda)V + 1/u$, so $\dfrac{d}{du}\big(u\,e^{2\lambda u}V\big) = e^{2\lambda u}$ and $V(1) = (1 - e^{-2\lambda})/(2\lambda)$. The initial values drop out because $\sqrt u$ and $u$ vanish at 0.

*Comparison.* $V < 1/(1 + \lambda)$ is equivalent to $(1 - \lambda)e^{2\lambda} < 1 + \lambda$. For $\lambda \ge 1$ the left side is not positive. For $\lambda < 1$ it reads $2\lambda < \log\frac{1 + \lambda}{1 - \lambda} = 2(\lambda + \lambda^3/3 + \dots)$.

*ODE.* With half the score and no noise, $dx/du = -\tfrac12\lambda x + \lambda y/(2\sqrt u)$: an initial spread of 1 is multiplied by $e^{-\lambda/2}$. $\qquad\blacksquare$

| $\lambda$ | posterior sd | DPS sd (stochastic) | ratio | DPS sd (ODE) | coverage of the stochastic 95 % interval |
|---|---|---|---|---|---|
| 0.25 | 0.894 | 0.887 | 0.99 | 0.882 | 0.948 |
| 1 | 0.707 | 0.658 | 0.93 | 0.607 | 0.922 |
| 4 | 0.447 | 0.353 | 0.79 | 0.135 | 0.842 |
| 16 | 0.243 | 0.177 | 0.73 | 0.0003 | 0.834 |

- **The schedule $\beta(t)$ has dropped out.** In this model no choice of noise schedule repairs the bias.
- **Several data.** For $\mathbf x_0 \sim \mathcal N(0, I)$ and any $H$, the singular value decomposition of $R^{-1/2}H$ splits the problem into scalar ones with $\lambda_i$ the squared singular values. Measured directions shrink by up to half in variance, and unmeasured ones ($\lambda_i = 0$) are exact.
- **Two samplers that should agree do not.** The stochastic and the ordinary equation share their marginals if they are driven by the score of a diffused distribution. They end differently here, so the DPS score is not one. Disagreement between the two is evidence against a guidance rule that needs no reference posterior.

> **Why?** DPS is harmless when the data say little and worst when they say much. Explain this without the formulas.

## 7. Repairs, and what each assumes

| Method | $p(\mathbf x_0 \mid \mathbf x_t)$ taken as | Exact if |
|---|---|---|
| DPS | point mass at $\hat{\mathbf x}_0$ | $\mathbf x_0$ is determined by $\mathbf x_t$, or the data say nothing |
| Isotropic covariance (ΠGDM, in the survey of Daras et al.) | $\mathcal N(\hat{\mathbf x}_0, r_t^2I)$, $r_t$ chosen by hand | linear $f$, prior $\mathcal N(0, \tau^2I)$, matching $r_t$ |
| Full covariance (moment matching, in the same survey) | $\mathcal N(\hat{\mathbf x}_0, C_t)$ with $C_t = (s^2/a)J_t$ | linear $f$, Gaussian prior |
| Correction by weights or by extra MCMC steps | nothing in closed form | only in the limit of much computation |
| Conditional model (section 4) | not needed | N1–N3 |

The third line costs one Jacobian per step, which Result 1 supplies. It is an approximation again when the population is not Gaussian: in the lab, with two canopy classes, it gives 0.98 of the correct variance in the measured direction and 1.07 in $F$.

**A constant weight is not a repair.** Multiplying $\mathbf g_\text{DPS}$ by $\zeta$ replaces $\lambda$ by $\zeta\lambda$ in Result 4. The spread is right for $\zeta = 0.80$ at $\lambda = 1$ and for $\zeta = 0.53$ at $\lambda = 16$. A weight tuned on one instrument is wrong for another. The implementation published with DPS divides the step by the norm of the residual; the strength of the guidance then does not contain $\sigma$ at all, and the spread of the samples cannot be read as an uncertainty without a check such as those of the next section.

## 8. Result 5: scoring an ensemble

**Assumptions.** **E1** The members $X_1, \dots, X_M$ are independent draws from $F$ with finite mean. **E2** The outcome $y$ is independent of them.

The CRPS of Week 1.11 applied to the empirical distribution of the members is $\mathrm{eCRPS} = \frac1M\sum_i\lvert X_i - y\rvert - \frac{1}{2M^2}\sum_{i,j}\lvert X_i - X_j\rvert$. The **fair** version divides the double sum by $2M(M - 1)$.

**Claim.** $\mathbb E[\mathrm{fCRPS}] = \mathrm{CRPS}(F, y)$ for every $M \ge 2$, and $\mathbb E[\mathrm{eCRPS}] = \mathrm{CRPS}(F, y) + \dfrac{1}{2M}\mathbb E\lvert X - X'\rvert$. If members are $\mathcal N(0, c^2)$ and the outcome $\mathcal N(0, 1)$, the ordinary version is smallest at $c^2 = q^2/(2 - q^2)$ with $q = 1 - 1/M$, and the fair one at $c = 1$.

*Derivation.* Of the $M^2$ terms of the double sum, the $M$ with $i = j$ are zero and the other $M(M - 1)$ have expectation $\mathbb E\lvert X - X'\rvert$. Dividing by $2M(M - 1)$ gives $\tfrac12\mathbb E\lvert X - X'\rvert$; dividing by $2M^2$ gives $(1 - \tfrac1M)$ times that. For the normal case, $\mathbb E\lvert cX - Y\rvert = \sqrt{2/\pi}\sqrt{1 + c^2}$ and $\tfrac12\mathbb E\lvert cX - cX'\rvert = c/\sqrt\pi$. Minimising $\sqrt2\sqrt{1 + c^2} - qc$ gives $\sqrt2\,c = q\sqrt{1 + c^2}$; the fair score has $q = 1$. $\qquad\blacksquare$

A perfect normal ensemble is charged a factor $1 + 1/M$ by the ordinary score. With $M = 10$ that score prefers members with 0.825 of the correct spread, with $M = 50$ 0.961: **selecting samplers by the ordinary CRPS of small ensembles selects narrow ones**, which is the error of section 6.

Three further tools:

- **Ranks** (Weeks 2.6 and 2.8). The truth is outside all $M$ members with probability $2/(M + 1)$ if it is exchangeable with them: 39 members make an exact 95 % interval. If the truths come from the simulator, the rank histogram is simulation-based calibration.
- **Energy score**, $\mathbb E\lVert\mathbf X - \mathbf y\rVert - \tfrac12\mathbb E\lVert\mathbf X - \mathbf X'\rVert$, in the fair version with the same divisor: proper for the joint distribution. It depends on the units of the components and is not very sensitive to dependence: in the lab, destroying a correlation of $-0.75$ raises it by 2.5 %.
- **Ranks of a functional.** The same destruction nearly empties the outer bins of the rank histogram of the *sum* of the components. Rank the quantities the application uses, and the combinations the instrument measures.

Near its minimum the CRPS is flat: a relative error $\eta$ in the spread costs $O(\eta^2)$, while ranks and coverage respond in first order. Scores rank forecasters; ranks diagnose them.

**GenCast** (Price et al.) is this programme at scale. A diffusion model conditioned on the two previous states of the atmosphere produces the next one 12 hours later; fed back 30 times, and with fresh noise for each member, it gives an ensemble for 15 days. It is the conditional route of section 4, trained on reanalysis and not on a simulator with known truth. The paper evaluates 50 members with the CRPS (the ordinary estimator), the error of the ensemble mean, spread against skill with the factor $(M + 1)/M$ of Week 2.8, and rank histograms.

## 9. Worked example

Fluorescence of a plot, prior $\mathcal N(1.5, 0.5^2)$ (assumed). One pixel of the FLD retrieval has noise 0.733 (0.5 % on both radiances, Week 3.2).

1. *One pixel.* $\lambda = (0.5/0.733)^2 = 0.465$. Posterior sd $0.5/\sqrt{1.465} = 0.413$; DPS 0.403, a ratio of 0.98. Guidance too strong by 1.47 at the noise end.
2. *Mean of 25 pixels.* Noise 0.147, $\lambda = 11.6$. Posterior sd 0.141; DPS 0.104, a ratio of 0.74; coverage of the 95 % interval 83 %.
3. *The estimate.* If the 25-pixel mean reads 2.50, the posterior mean is 2.42 and DPS gives 2.50: the prior has been forgotten.
4. *Detecting it.* With 1000 simulated plots the standard error of the coverage is 1.2 points, so 83 % against 95 % is ten standard errors. The same check with 20 plots expects 17 inside against 19.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| N1, joint draws from the right simulator | the posterior of the wrong simulator; no rank histogram on simulated data notices (Week 2.6) |
| N2, trained network | errors of width and centre, found by ranks only above their resolution |
| Fixed noise level (conditional model) | noise doubled and not told: 0.30 of the variance of the measured direction, 71 % coverage (lab) |
| T3, noise independent of $\mathbf x_t$ | identity (1) fails |
| Weight one, small steps | a stiff guidance term ($\lambda\,\Delta u$ not small) adds its own error or diverges |
| E1, independent members | fair score biased; members sharing a random seed or a training error are not independent draws |
| $M$ small | the interval of the extremes has level $(M - 1)/(M + 1)$, not 95 % |

## 11. Common misconceptions

1. *"DPS samples the posterior, as the name says."* It samples a distribution that depends on the sampler (section 6).
2. *"The approximation is good when the measurement is good."* The reverse.
3. *"The samples fit the data and look right, so the uncertainty is right."* Overconfident samples fit the data better.
4. *"The CRPS of my ensemble is the lowest, so its spread is the best."* With few members, the ordinary CRPS prefers a spread that is too small.
5. *"The variable of interest is calibrated, so the sampler is."* In the lab the ranks of $F$ pass and those of the measured combination fail.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Tweedie | $a\hat{\mathbf x}_0 = \mathbf x_t + s^2\nabla\log p_t$; $C_t = (s^2/a)J_t$ | T1, T2 |
| Conditional model | regression on $\mathbf x_0$ given $(\mathbf x_t, \mathbf y)$ gives the conditional score | N1–N3 |
| Guidance | score = prior score $+ \nabla\log p_t(\mathbf y \mid \mathbf x_t)$, exact | T3 |
| DPS | $p_t(\mathbf y \mid \mathbf x_t) \approx p(\mathbf y \mid \hat{\mathbf x}_0)$; too strong by $1 + \lambda s^2$ | ratio: scalar Gaussian case |
| Law of DPS | $\mathcal N\big((1 - e^{-\lambda})y,\ (1 - e^{-2\lambda})/2\lambda\big)$ | G1–G3 |
| Fair CRPS | expectation independent of $M$ | E1, E2 |

- DPS, its bound and the normalised step: Chung et al., arXiv:2209.14687. Point mass, isotropic and full covariance compared: Daras et al., arXiv:2410.00083. Result 4 is derived here and checked by simulation in the lab, not quoted.
- Tweedie's formula: Efron, JASA 106 (2011). Reverse equations: Song et al., arXiv:2011.13456. Flow matching: Lipman et al., arXiv:2210.02747.
- Fair scores: Ferro, Quarterly Journal of the Royal Meteorological Society 140 (2014). Energy score: Gneiting & Raftery, JASA 102 (2007).
- GenCast: Price et al., arXiv:2312.15796.
- Numbers of this week: `tests/test_solutions.py` in this folder.
