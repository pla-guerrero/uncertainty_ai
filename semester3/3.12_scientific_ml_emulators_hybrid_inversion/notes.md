# Week 3.12 — Scientific ML, emulators, hybrid inversion

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols (those of Week 2.4, and): $\mathbf f$ the simulator, a deterministic forward model; $\mathcal D$ its training runs; $\mathbf m(\mathbf x)$, $S_\text{em}(\mathbf x)$ mean and covariance of the emulator at the state $\mathbf x$; $S_\text{em}(\mathbf x, \mathbf x')$ the covariance of its errors at two states; $\mathbf b_j$ output patterns, $v_j(\mathbf x)$ variance of the score of pattern $j$; $C = S_\epsilon + S_\text{em}$; $\mathbf e = \mathbf y - \mathbf m(\mathbf x)$; $t_k = \operatorname{tr}(C^{-1}\partial_kC)$ with $\partial_k = \partial/\partial x_k$; $P(G)$ error covariance of a retrieval with gain $G$; $\mathbf g$ the $F$-row of $G$; $\boldsymbol\Delta$ an effect in the spectrum that the simulator lacks; $\kappa(z)$ an attenuation coefficient; $\rho(z)$ the residual of a differential equation.

Numbers marked *lab* come from the teaching model built on `uqcourse.spectra`, with an **assumed** prior, design box and noise. No radiative-transfer code and no flight data were used.

## 1. The problem

A radiative-transfer code is too slow to sit inside a retrieval that visits every pixel. Two replacements are in use. A **hybrid inversion** fits an emulator to a few runs and inverts the emulator. An **amortised retrieval** trains a network on many runs to return the state directly (Week 2.6). Both put a learned function where the physics was. Three errors must then be kept apart:

| Error | Difference between | Seen by |
|---|---|---|
| measurement | instrument and band radiance | repeated frames |
| emulator, $\mathbf f - \mathbf m$ | simulator and its replacement | further runs of the simulator |
| simulator, $\boldsymbol\Delta$ | world and simulator | only measurements with known truth, or residuals |

Sections 2 to 6 treat the second as a budget term, section 9 the third. Sections 7 and 8 ask what physics-informed networks and neural operators add.

## 2. An emulator with an output covariance

Compress the training spectra by principal components and fit one Gaussian process (Week 2.1) per score. Then

$$\mathbf m(\mathbf x) = \bar{\mathbf y} + \sum_j m_j(\mathbf x)\,\mathbf b_j, \qquad S_\text{em}(\mathbf x, \mathbf x') = \sum_j k_j(\mathbf x, \mathbf x')\,\mathbf b_j\mathbf b_j^\top + S_\text{tr},$$

with $k_j$ the posterior covariance function of score $j$, $v_j(\mathbf x) = k_j(\mathbf x, \mathbf x)$, and $S_\text{tr}$ the covariance of what the truncation dropped. The off-diagonal elements matter: a retrieval lives on differences of channels, and an emulator error common to the bands costs far less than one that differs between them (section 10).

## 3. Result 1: optimal estimation with the emulator covariance

**Assumptions.** **D1** $\mathbf y = \mathbf f(\mathbf x) + \boldsymbol\epsilon$ with $\boldsymbol\epsilon \sim \mathcal N(0, S_\epsilon)$. **D2** Given the runs, $\mathbf f(\mathbf x) \sim \mathcal N\big(\mathbf m(\mathbf x), S_\text{em}(\mathbf x)\big)$ at every $\mathbf x$. **D3** $\mathbf x$, $\boldsymbol\epsilon$ and the function $\mathbf f$ are independent given $\mathcal D$; the prior is $\mathbf x \sim \mathcal N(\mathbf x_a, S_a)$. **D4** One pixel is retrieved.

**Claim.** (a) With $C(\mathbf x) = S_\epsilon + S_\text{em}(\mathbf x)$, $\;p(\mathbf x \mid \mathbf y, \mathcal D) \propto p(\mathbf x)\,\mathcal N\big(\mathbf y;\ \mathbf m(\mathbf x),\ C(\mathbf x)\big)$, that is, $-2\log p = J$ + const with

$$J(\mathbf x) = \mathbf e^\top C^{-1}\mathbf e + \log\lvert C\rvert + (\mathbf x - \mathbf x_a)^\top S_a^{-1}(\mathbf x - \mathbf x_a) .$$

(b) If, in addition, **D5** $\mathbf m(\mathbf x) = \mathbf m(\mathbf x_a) + K(\mathbf x - \mathbf x_a)$ and $S_\text{em}$ is constant where the posterior has mass, the posterior is normal with

$$\hat S = \big(K^\top C^{-1}K + S_a^{-1}\big)^{-1}, \qquad \hat{\mathbf x} = \mathbf x_a + G\big(\mathbf y - \mathbf m(\mathbf x_a)\big), \qquad G = \hat SK^\top C^{-1} = S_aK^\top(KS_aK^\top + C)^{-1} .$$

(c) Under D1–D3 and D5, any gain $G$ has the error covariance $P(G) = (GK - I)S_a(GK - I)^\top + GS_\epsilon G^\top + GS_\text{em}G^\top$. It is smallest, in the sense that $P(G) - \hat S$ is positive semi-definite, for the gain of (b), where $P = \hat S$.

(d) The **naive** retrieval, which uses $C = S_\epsilon$, states $\hat S_\text{n} = (K^\top S_\epsilon^{-1}K + S_a^{-1})^{-1}$ and has the error covariance $\hat S_\text{n} + G_\text{n}S_\text{em}G_\text{n}^\top$.

*Derivation.* (a) Given $\mathbf x$, the measurement depends on the unknown function only through its value $\mathbf f(\mathbf x)$. So $p(\mathbf y \mid \mathbf x, \mathcal D) = \int\mathcal N(\mathbf y; \mathbf u, S_\epsilon)\,\mathcal N(\mathbf u; \mathbf m(\mathbf x), S_\text{em}(\mathbf x))\,d\mathbf u$, the density of the sum of two independent normal vectors: mean $\mathbf m(\mathbf x)$, covariance $S_\epsilon + S_\text{em}(\mathbf x)$. The normalising factor $\lvert C(\mathbf x)\rvert^{-1/2}$ depends on $\mathbf x$ and must be kept. Multiply by the prior (D3) and take $-2\log$.

(b) With $C$ constant, $\log\lvert C\rvert$ is a constant and this is Result 1 of Week 2.4 with $S_\epsilon$ replaced by $C$.

(c) $\mathbf y - \mathbf m(\mathbf x_a) = K(\mathbf x - \mathbf x_a) + \mathbf e_\text{em} + \boldsymbol\epsilon$ with $\mathbf e_\text{em} = \mathbf f(\mathbf x) - \mathbf m(\mathbf x)$. Hence $\hat{\mathbf x} - \mathbf x = (GK - I)(\mathbf x - \mathbf x_a) + G\mathbf e_\text{em} + G\boldsymbol\epsilon$, three uncorrelated terms, and their covariances add. For the minimum write $M = KS_aK^\top + C$ and $G_\ast = S_aK^\top M^{-1}$. Expanding, $P(G) = S_a - GKS_a - S_aK^\top G^\top + GMG^\top$, and since $S_aK^\top = G_\ast M$,

$$P(G) = (G - G_\ast)M(G - G_\ast)^\top + S_a - G_\ast MG_\ast^\top .$$

The first term is positive semi-definite and vanishes at $G = G_\ast$. There $P(G_\ast) = S_a - S_aK^\top M^{-1}KS_a = (I - G_\ast K)S_a = \hat S$ by Week 2.4, Result 2(i).

(d) Put $G_\text{n}$ into (c). Its first two terms are the error covariance of the naive retrieval in a world without emulator error, where that retrieval is optimal: they sum to $\hat S_\text{n}$. $\qquad\blacksquare$

**What it means.**

- The emulator covariance does two things. It **re-weights** channels and combinations of channels, and it **widens** the statement. Adding $G_\text{n}S_\text{em}G_\text{n}^\top$ to a finished naive retrieval does only the second: an honest report of a suboptimal estimate.
- With as many channels as unknowns, $K$ invertible and a flat prior, $G = K^{-1}$ for every $C$. The two-band camera cannot re-weight; for it the emulator term is purely a budget term.
- Part (a) needs no linearity, and no uncertainty of the emulator's Jacobian: only the value $\mathbf f(\mathbf x)$ enters the likelihood. The Jacobian of $\mathbf m$ is a tool for finding the maximum.
- D2 is where the result can fail. A Gaussian process with fitted hyperparameters on few runs is often too confident (Week 2.1, lab), and then so is $\hat S$. *Lab*, mean of three designs, 95 % intervals for $F$:

| Runs | Naive: rmse, coverage | Report only | Full $S_\text{em}$ | True model |
|---|---|---|---|---|
| 20 | 0.179, 0.38 | 0.179, 0.84 | 0.081, 0.89 | 0.035, 0.95 |
| 30 | 0.062, 0.74 | 0.062, 0.94 | 0.053, 0.93 | |
| 60 | 0.035, 0.94 | 0.035, 0.95 | 0.035, 0.95 | |

> **Why?** The derivation of (a) integrates over the unknown value $\mathbf f(\mathbf x)$ separately for each $\mathbf x$, although $\mathbf f$ is one function. Why is that exact for one pixel, and where does it go wrong for two?

## 4. Result 2: the log determinant

Software that minimises "misfit over total variance" often omits $\log\lvert C(\mathbf x)\rvert$.

**Assumptions.** D1–D3. **L1** $C$ is differentiable. **L2** For (b): over the displacement, $J$ without its log determinant is quadratic with Hessian $2\hat S^{-1}$, and $\mathbf t$ is constant. **L3** For (c): only the $v_j$ depend on $\mathbf x$, $S_\epsilon$ is positive definite and $v_j > 0$.

**Claim.** (a) At the true state, averaged over measurements, $\mathbb E\big[\partial_k(\mathbf e^\top C^{-1}\mathbf e)\big] = -t_k$ and $\partial_k\log\lvert C\rvert = +t_k$: the two cancel. (b) Dropping the log determinant moves the minimiser by $\;\mathbf x_\text{drop} - \hat{\mathbf x} = \tfrac12\hat S\,\mathbf t$. (c) $\lvert t_k\rvert \le \sum_j\lvert\partial_k\log v_j\rvert$; for a scalar state the displacement in units of the posterior standard deviation $\hat s$ is at most $\tfrac12\sum_j\hat s\,\lvert\partial\log v_j\rvert$.

*Derivation.* (a) With $\partial_kC^{-1} = -C^{-1}(\partial_kC)C^{-1}$,

$$\partial_k(\mathbf e^\top C^{-1}\mathbf e) = -2\,(\partial_k\mathbf m)^\top C^{-1}\mathbf e - \mathbf e^\top C^{-1}(\partial_kC)C^{-1}\mathbf e .$$

At the true state $\mathbf e \sim \mathcal N(0, C)$: the first term averages to zero, and the second to $-\operatorname{tr}\big(C^{-1}(\partial_kC)C^{-1}C\big) = -t_k$. Jacobi's formula gives $\partial_k\log\lvert C\rvert = \operatorname{tr}(C^{-1}\partial_kC)$. (b) At $\hat{\mathbf x}$ the gradient of $J$ is zero, so that of $J - \log\lvert C\rvert$ is $-\mathbf t$. One Newton step with the Hessian $2\hat S^{-1}$ reaches the minimum of a quadratic: $-(2\hat S^{-1})^{-1}(-\mathbf t) = \tfrac12\hat S\mathbf t$. (c) $t_k = \sum_j(\partial_kv_j)\,\mathbf b_j^\top C^{-1}\mathbf b_j$. Since $C - (S_\epsilon + v_j\mathbf b_j\mathbf b_j^\top)$ is positive semi-definite, $\mathbf b_j^\top C^{-1}\mathbf b_j \le \mathbf b_j^\top(S_\epsilon + v_j\mathbf b_j\mathbf b_j^\top)^{-1}\mathbf b_j = s_j/(1 + v_js_j)$ with $s_j = \mathbf b_j^\top S_\epsilon^{-1}\mathbf b_j$ (Sherman–Morrison), which is smaller than $1/v_j$. Insert. For a scalar state divide $\tfrac12\hat s^2t$ by $\hat s$. $\qquad\blacksquare$

**What it means.**

- Without the log determinant the retrieval drifts towards states where the emulator is *less* certain, because there a given misfit costs less. The mean misfit gradient does not vanish at the truth, so this is a bias, and averaging pixels does not remove it.
- The size is set by how much the emulator variance changes across one posterior width. *Lab*: 4 % of a posterior standard deviation with 30 runs, 9 % with 20, and the formula of (b) predicts the displacement pixel by pixel (correlation 0.999). In a toy with twenty independent channel errors that grow together, it exceeds one standard deviation and coverage falls from 95 % to 80 %. Compute $\mathbf t$ before deciding that the term is negligible; then include it, since $C$ is factorised anyway.
- With the term, the information matrix gains $\tfrac12\operatorname{tr}(C^{-1}\partial_jC\,C^{-1}\partial_kC)$: the *size* of the residuals is now evidence about the state. That evidence relies on the emulator variance being right in detail. If this contribution is not small, treat it with suspicion.
- The correct objective has poor local minima outside the design. *Lab*: started from the prior mean, 71 % of the inversions left the design box and ended at a larger $J$. Start from the naive solution and reject results outside the box.

## 5. Result 3: why the emulator error does not average down

**Assumptions.** D1–D3 and D5 for each of $N$ pixels with states $\mathbf x_p$. **N1** The same emulator and the same gain $G$ are used for all. **N2** The noise is independent between pixels.

**Claim.** The mean of the retrieved states has the error covariance

$$\frac1N\,GS_\epsilon G^\top + G\,\bar S_\text{em}\,G^\top + \text{smoothing}, \qquad \bar S_\text{em} = \frac1{N^2}\sum_{p,q}S_\text{em}(\mathbf x_p, \mathbf x_q) .$$

If all states are equal, $\bar S_\text{em} = S_\text{em}(\mathbf x)$ for every $N$.

*Derivation.* By Result 1(c) the error of pixel $p$ is $(GK - I)(\mathbf x_p - \mathbf x_a) + G\mathbf e_\text{em}(\mathbf x_p) + G\boldsymbol\epsilon_p$. Average over $p$. The noise terms are independent: $GS_\epsilon G^\top/N$. The emulator terms are values of *one* function at $N$ points, with $\mathrm{Cov}\big(\mathbf e_\text{em}(\mathbf x_p), \mathbf e_\text{em}(\mathbf x_q)\big) = S_\text{em}(\mathbf x_p, \mathbf x_q)$ and not zero for $p \ne q$; the covariance of their mean is the double sum. If $\mathbf x_p = \mathbf x$ for all $p$, each of the $N^2$ terms equals $S_\text{em}(\mathbf x)$. $\qquad\blacksquare$

**What it means.**

- Pixels with the same state receive the *same* emulator error, whatever its size. A plot occupies a small part of the state space compared with the length-scales of the emulator, so its pixels behave as one sample. *Lab*, 64 pixels per plot: root-mean-square error of the plot mean 0.023; stated 0.006 if the pixels are treated as independent (coverage 42 %), 0.025 with the common term (95 %).
- Averages over states spread across the design box do fall, because they sample different parts of the function.
- For the difference of two groups the variance is $\mathbf g^\top\big[S_\text{em}(\mathbf x_p, \mathbf x_p) + S_\text{em}(\mathbf x_q, \mathbf x_q) - 2S_\text{em}(\mathbf x_p, \mathbf x_q)\big]\mathbf g$: it cancels if the two states are close and not if the treatment has moved the state.
- In the effects table of Week 1.6 the emulator is an effect whose correlation is a function of the distance *in state space*, not in the image. A spatial model of the residuals (Week 2.2) does not describe it.
- A joint retrieval of $N$ equal pixels has $C_N = S_\epsilon/N + S_\text{em}$: for invertible $S_\text{em}$ the covariance has the floor $(K^\top S_\text{em}^{-1}K + S_a^{-1})^{-1}$. More pixels do not help; more runs do.

## 6. Designing the emulator

1. **Emulate only what is unknown.** Radiance is linear in the incident irradiance and in the emitted fluorescence; compute such dependences. *Lab*, 30 runs each: the emulator error of $F$ is 0.044 to 0.058 for a black box in four inputs, and 0.003 to 0.006 if $r$ and $F$ are treated exactly and only the two non-linear inputs are emulated. Multiple scattering is non-linear in leaf properties, so those inputs do need emulation.
2. **Box.** Choose ranges that contain the states *and* conditions of all flights, with a margin: a posterior near the edge needs runs on both sides. Fill it with a space-filling design such as a Latin hypercube.
3. **Nugget.** A deterministic code needs a tiny nugget. A code that traces rays by Monte Carlo returns noisy spectra, and the nugget is then the variance of that noise. Estimate it from repeated runs with different random seeds.
4. **Validate in units of the product.** On held-out runs report $\mathbf g^\top(\mathbf f - \mathbf m)$, the emulator error *of $F$*, its stated standard deviation, and the mean of $\mathbf e^\top C^{-1}\mathbf e$, which should equal the number of channels. Errors per channel in per cent hide the combination that matters. Four principal components left $2\times10^{-6}$ of the variance in the lab, and without $S_\text{tr}$ the chi-square was 21 instead of 8.
5. **Stop** when the emulator part of $F$ is small against the other terms of the *final* product. Below one fifth of the rest it adds less than 2 % in quadrature. For plot means the rest is the common-mode part of the budget, not the pixel noise.
6. **Guard.** Reject inputs outside the box, and flag inputs whose stated emulator uncertainty exceeds the largest found in validation. The second test alone is not enough: with long length-scales the variance grows slowly outside the design. *Lab*: at a sun angle of 65°, 5° outside the box, 5 % of the inputs passed it, and at 70° the error was about twice the stated one.

A network ensemble can replace the Gaussian process when runs are many or inputs high-dimensional. With 30 runs its in-band error in the lab was 16 times larger. Result 1 does not ask where $S_\text{em}$ comes from, only that it be right.

## 7. Result 4: what a physics residual guarantees

A **physics-informed network** represents the solution of a differential equation by a network $\hat u$ and penalises the residual of the equation at collocation points, together with boundary data. A Bayesian version (Yang, Meng & Karniadakis) treats the residuals as data, "$0 \pm \sigma_f$", next to noisy measurements, puts a prior on the weights and samples or approximates the posterior. Take attenuation along a path as the example.

**Assumptions.** **P1** The true $u$ satisfies $u' = -\kappa(z)u$ on $[0, Z]$ with continuous $\kappa \ge 0$. **P2** $\hat u$ is continuously differentiable with residual $\rho(z) = \hat u'(z) + \kappa(z)\hat u(z)$.

**Claim.** With $T(z) = \exp\big(-\int_0^z\kappa\big)$ and $e = \hat u - u$,

$$e(z) = T(z)\,e(0) + \int_0^z\frac{T(z)}{T(s)}\,\rho(s)\,ds, \qquad \lvert e(z)\rvert \le T(z)\lvert e(0)\rvert + \int_0^z\lvert\rho(s)\rvert\,ds .$$

*Derivation.* Subtract the two equations: $e' + \kappa e = \rho$. Since $(1/T)' = \kappa/T$, $(e/T)' = \rho/T$. Integrate from 0, multiply by $T(z)$. For $s \le z$ and $\kappa \ge 0$, $T(z)/T(s) \le 1$. $\qquad\blacksquare$

**What the residual does not guarantee.**

- *Between the collocation points.* The bound needs $\rho$ on the whole interval. *Lab*: with four points the residual is below $10^{-6}$ at the points, 1.2 between them, and the error reaches 0.14.
- *At the boundary.* A zero residual leaves $T(z)\,e(0)$: the noise of the boundary datum is part of the answer.
- *With the wrong equation.* $\rho$ is computed with the $\kappa$ that was put in. If that is wrong by $-0.3$ the network solves the wrong equation well: an error of 0.048 at $z = 1$ with a stated standard deviation of 0.002, and a residual as small as in the correct case. This is the simulator error of section 1.
- *In other problems.* The factor $T(z)/T(s) \le 1$ comes from decay. Integrated backwards, the same equation amplifies errors by $T(z)^{-1}$. A small residual implies a small error only for equations that are stable in the norm used.
- *About its width.* $\sigma_f$ is usually assumed. It acts as a discrepancy prior (Week 2.6): a posterior band obtained with it reports that assumption where no measurement constrains the solution.

> **Why?** A colleague validates a physics-informed network by the residual on a dense grid of new points, a thousand times denser than the collocation points. Which of the failures listed above does that exclude?

## 8. Result 5: neural operators

A **neural operator** learns the map from an input function (a profile $\kappa(z)$, a leaf-angle distribution) to an output function (the radiance), from $N$ pairs of functions. It is an emulator with a function as its input, and one pair is one training case, however many grid points it has.

**Claim.** Let the input functions be given on a grid with $p$ points and let the true operator be a linear map $\mathcal G$. If the training inputs span a subspace $V$ of dimension less than $p$, then for every linear $H$ that vanishes on $V$, $\mathcal G + H$ reproduces all training pairs, and its prediction for an input with a component outside $V$ differs from that of $\mathcal G$ by $H$ applied to that component.

*Derivation.* For a training input $\mathbf a \in V$, $(\mathcal G + H)\mathbf a = \mathcal G\mathbf a$. For $\mathbf a = \mathbf a_V + \mathbf a_\perp$ with $\mathbf a_\perp \in V^\perp$, $(\mathcal G + H)\mathbf a - \mathcal G\mathbf a = H\mathbf a_\perp$, and $H$ on $V^\perp$ is arbitrary. $\qquad\blacksquare$

Data alone say nothing about input shapes that were never simulated; architecture and prior fill the gap. Without the assumption of linearity the class of operators that fit is larger still. Refining the grid raises $p$ and not $N$. A residual loss can constrain $H$ on unseen inputs, subject to section 7. Uncertainties come from the methods of this semester: ensembles and last-layer Laplace (Week 3.5) for the spread, conformal prediction (Week 2.11) for a band with a guarantee, with the *function* as the exchangeable unit. None of them describes an input outside the simulated family.

## 9. Result 6: trained on simulations, used in the world

Let the world contain an effect that adds $\boldsymbol\Delta$ to the spectrum. In the linear case the retrieval error gains the bias $G\boldsymbol\Delta$. Is it visible?

**Claim.** Under D1–D3 and D5, with $\boldsymbol\Delta$ added to $\mathbf y$, the minimum over $\mathbf x$ of misfit plus prior term, $J_{\min}$, has a non-central $\chi^2_m$ distribution ($m$ channels) with non-centrality $\lambda = \boldsymbol\Delta^\top M^{-1}\boldsymbol\Delta$, $M = KS_aK^\top + S_\epsilon + S_\text{em}$. Adding emulator covariance never increases $\lambda$.

*Derivation.* As a function of $\mathbf x$, $\exp(-J/2)$ is, up to constants, the joint density of $\mathbf x$ and $\mathbf y$, which factors into $p(\mathbf x \mid \mathbf y)\,p(\mathbf y)$. The first factor is normal with constant covariance and contributes zero to the exponent at its maximum. What remains is the exponent of $p(\mathbf y)$: $J_{\min} = \mathbf r^\top M^{-1}\mathbf r$ with $\mathbf r = \mathbf y - \mathbf m(\mathbf x_a)$, whose covariance over states, emulator and noise is $M$. With mean $\boldsymbol\Delta$ this is the definition of the non-central $\chi^2_m$. If $M' - M$ is positive semi-definite, so is $M^{-1} - M'^{-1}$. $\qquad\blacksquare$

- *Lab*, a path of 30 m that the simulator lacks: bias of $F$ $-0.19$ with the simulator's own code, coverage 1 %. The residual test (5 % false alarms) flags 52 % of the pixels; with the 30-run emulator 44 %, with the 20-run emulator 15 %. The linear theory gives 51, 48 and 11 %. **A poor emulator hides a wrong simulator.**
- At 10 m the bias is 1.8 stated standard deviations and 90 % of the pixels pass. The test sees the part of $\boldsymbol\Delta$ that no state can imitate. Two bands with two unknowns and a flat prior have no such part (Week 2.6).
- A network trained on simulations has no residual. *Lab*: coverage 94 % on simulations, 10 % at 30 m, with the stated width unchanged at 0.039.
- Remedies: draw the unknown quantity in each simulation (*domain randomisation*, the latent variable of Week 2.6), which gives coverage on average over what was drawn, at the price of width (0.066 instead of 0.039); give it as an input if it is measured in flight (0.040); or measure $\boldsymbol\Delta$ on a target of known $F$. The first two need the effect to be known.

## 10. Worked example: two bands

Default scene, flat prior, 100 averaged pixel-frames: $\mathbf g = (1.667, -0.667)$; noise 0.0323 and 0.0507, so $u_\epsilon(F) = 0.0636$. The emulator of both radiances has a standard deviation of 0.05 (0.08 % and 0.03 % of the radiances), with error correlation $\varrho$.

1. $u_\text{em}^2(F) = 0.05^2\,(1.667^2 + 0.667^2 - 2\varrho \times 1.667 \times 0.667)$: 0.050 for $\varrho = 1$, 0.090 for $\varrho = 0$, 0.117 for $\varrho = -1$.
2. For $\varrho = 0$ the total is $\sqrt{0.0636^2 + 0.0898^2} = 0.110$. An interval that omits the emulator covers $2\Phi(1.96 \times 0.0636/0.110) - 1 = 74\,\%$.
3. Mean over 1000 pixels of the same state: noise 0.0020, emulator still 0.090. Treating the pixels as independent would give $0.110/\sqrt{1000} = 0.0035$, a factor 26 too small.
4. To keep the emulator below 0.03, a fifth of the 10 % requirement of 0.15, with $\varrho = 0$: a standard deviation of 0.017 per band, 0.027 % of $L_\text{in}$.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| D2, stated covariance right | $\hat S$ inherits the error; validate with $\mathbf e^\top C^{-1}\mathbf e$ on held-out runs |
| D4, one pixel | Result 3: joint covariance over pixels |
| D5, constant $S_\text{em}$ | Full objective with $\log\lvert C\rvert$ |
| N1, one gain | Use the gains of the pixels in the double sum |
| State inside the box | The stated variance is an extrapolation too |
| P1, right equation | Small residual, wrong solution, narrow band |
| Simulator is the world | Bias $G\boldsymbol\Delta$; visible only in residuals or on a reference |

**Common misconceptions.** (1) *"The emulator is accurate to 0.1 %, so it can be neglected."* A relative error that differs between the two bands is amplified about a hundredfold in the FLD (Week 1.6). (2) *"Emulator uncertainty is epistemic, so it goes into a separate report."* It goes into $C$, because it changes the optimal weights. (3) *"Pixels are many, so the emulator error averages out."* Result 3. (4) *"A network that satisfies the physics is right."* It satisfies the equation it was given, where it was checked. (5) *"Good coverage on held-out simulations validates the retrieval."* It validates the inversion of the simulator.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| Hybrid posterior | prior $\times\ \mathcal N(\mathbf y; \mathbf m(\mathbf x), S_\epsilon + S_\text{em}(\mathbf x))$ | D1–D4 |
| Linear form | $\hat S = (K^\top C^{-1}K + S_a^{-1})^{-1}$, $G = \hat SK^\top C^{-1}$ | and D5 |
| Naive retrieval | states $\hat S_\text{n}$, has $\hat S_\text{n} + G_\text{n}S_\text{em}G_\text{n}^\top$ | D1–D3, D5 |
| Log determinant dropped | displacement $\tfrac12\hat S\mathbf t$, $t_k = \operatorname{tr}(C^{-1}\partial_kC)$ | L1, L2 |
| Mean of $N$ pixels | noise$/N$ + $G\bar S_\text{em}G^\top$ | N1, N2 |
| Residual bound | $\lvert e(z)\rvert \le T\lvert e(0)\rvert + \int\lvert\rho\rvert$ | P1, P2 |
| Detection | $J_{\min} \sim \chi'^2_m(\boldsymbol\Delta^\top M^{-1}\boldsymbol\Delta)$ | linear case |

## 13. Cross-checks

- Optimal estimation and error analysis: Rodgers, *Inverse Methods for Atmospheric Sounding*, chapters 2 and 3; Week 2.4. Simulator, emulator and discrepancy as separate terms: Kennedy & O'Hagan, JRSS B 63 (2001); Week 2.6.
- Gaussian-process emulators: Rasmussen & Williams, *Gaussian Processes for Machine Learning*, chapters 2 and 5; emulators of radiative-transfer models: Verrelst et al., Remote Sensing (2016), on the reading list.
- Bayesian physics-informed networks: Yang, Meng & Karniadakis, arXiv:2003.06097. Survey of uncertainty methods for physics-informed networks and neural operators: Psaros et al., arXiv:2201.07766.
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
