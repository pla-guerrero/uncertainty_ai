# Week 3.5 — Ensembles, SWAG and Laplace in practice

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 14. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f_m(x)$, $m = 1, \dots, M$, the members of an ensemble and $\bar f = \sum_mw_mf_m$ their weighted mean (equal weights $1/M$ unless stated); $g(x)$ the noise-free target and $y = g + \varepsilon$ an observation with noise $\sigma$; $\mathcal A = \sum_mw_m(f_m - \bar f)^2$ the **ambiguity**; $b$, $v_\text{data}$, $v_\text{init}$ bias and the two parts of a member's variance; $s^2$ the variance of the members with divisor $M - 1$; $\bar p$ a pooled forecast; $\eta$ the step of SGD, $B$ the batch size, $h_k$ and $c_k$ the eigenvalues of the Hessian of the loss per pixel and the variance of the minibatch gradient along the same direction; $\theta_i$, $i = 1, \dots, T$, snapshots of the weights, $D$ the matrix of their last $K$ deviations from the mean; $\boldsymbol\phi(x)$ the activations of the last hidden layer with a 1 appended, $\Phi$ their matrix on the training set; $a$ prior precision, $J$, $\Sigma$ and "GLM predictive" as in Week 3.4. Scores are negatively oriented.

## 1. The problem

Weeks 3.3 and 3.4 described what a posterior over networks is and why it is hard to reach. This week treats the three approximations that are used when a network has to be deployed: train several networks (deep ensembles), read a Gaussian off the path of SGD (SWAG), or do exact Bayesian linear regression on the last layer (last-layer Laplace). For each one the questions are the same. What does its spread measure? What does it leave out? What does it cost? The first two have answers that can be derived. The third requires that comparisons be made at a stated training cost, which the lab does on a synthetic retrieval task.

## 2. Result 1: the ambiguity decomposition

**Assumptions.** **E1** $f_1, \dots, f_M$ are any $M$ numbers (the members' outputs at one $x$), with weights $w_m \ge 0$, $\sum_mw_m = 1$. **E2** $y$ is any number.

**Claim.**
$$(\bar f - y)^2 = \sum_mw_m(f_m - y)^2 - \sum_mw_m(f_m - \bar f)^2 .$$

*Derivation.* Write $f_m - y = (f_m - \bar f) + (\bar f - y)$, square, and average with the weights:
$$\sum_mw_m(f_m - y)^2 = \sum_mw_m(f_m - \bar f)^2 + 2(\bar f - y)\sum_mw_m(f_m - \bar f) + (\bar f - y)^2\sum_mw_m .$$
The middle sum is $\bar f - \bar f = 0$ and the last is 1. $\qquad\blacksquare$

**What it means.**

- The statement is about one pixel and one set of members. It needs no probability, no independence, and no knowledge of how the members were made.
- Since $\mathcal A \ge 0$, the error of the mean is never larger than the *average* error of the members. It can be larger than the error of the best member.
- The ambiguity does not contain $y$: it is known without labels. The average error is not. A large ambiguity therefore shows that the members are bad on average (their mean squared error is at least $\mathcal A$); a small one shows nothing.
- Making members more diverse lowers the error of the mean only if it raises their average error by less.

## 3. Result 2: bias, variance, covariance

**Assumptions.** **E3** Members are random functions, through the training data $\mathcal D$ and through the initialisation and minibatch order, with finite variance. Equal weights. $g(x)$ is fixed.

**Claim.** (a) With $\bar b = \tfrac1M\sum_m(\mathbb E f_m - g)$, $\bar v = \tfrac1M\sum_m\mathbb V[f_m]$ and $\bar c = \tfrac1{M(M-1)}\sum_{m \ne l}\mathrm{Cov}(f_m, f_l)$,
$$\mathbb E(\bar f - g)^2 = \bar b^2 + \frac{\bar v}M + \Big(1 - \frac1M\Big)\bar c .$$
(b) If all members are trained by the same procedure on the same $\mathcal D$ with independent initialisations, then with $v_\text{data} = \mathbb V_{\mathcal D}\big[\mathbb E[f_m \mid \mathcal D]\big]$ and $v_\text{init} = \mathbb E_{\mathcal D}\big[\mathbb V[f_m \mid \mathcal D]\big]$,
$$\mathbb E(\bar f - g)^2 = b^2 + v_\text{data} + \frac{v_\text{init}}M, \qquad \mathbb E[s^2] = v_\text{init} .$$

*Derivation.* (a) $\mathbb E(\bar f - g)^2 = (\mathbb E\bar f - g)^2 + \mathbb V[\bar f]$. The first term is $\bar b^2$. The second is $M^{-2}\big(\sum_m\mathbb V[f_m] + \sum_{m \ne l}\mathrm{Cov}(f_m, f_l)\big) = M^{-2}\big(M\bar v + M(M - 1)\bar c\big)$. (b) By the law of total variance $\bar v = v_\text{data} + v_\text{init}$. Given $\mathcal D$ the members are independent and identically distributed, so the law of total covariance leaves $\mathrm{Cov}(f_m, f_l) = \mathbb V_{\mathcal D}\big[\mathbb E[f_m \mid \mathcal D]\big] = v_\text{data}$. Insert into (a): $b^2 + (v_\text{data} + v_\text{init})/M + (1 - 1/M)v_\text{data}$. Given $\mathcal D$, $s^2$ is the unbiased estimate of $\mathbb V[f_m \mid \mathcal D]$; take the expectation over $\mathcal D$. $\qquad\blacksquare$

Results 1 and 2 agree: $\mathbb E(f_m - g)^2 = b^2 + v_\text{data} + v_\text{init}$, and $\mathbb E\mathcal A = (1 - 1/M)v_\text{init}$.

**What it means.**

- The ensemble removes $v_\text{init}$ and nothing else. In the lab, where there are twelve independent training sets, $b^2 + v_\text{data}$ is 75 to 82 % of one network's mean squared error.
- The spread of the members estimates $v_\text{init}$: how repeatable the training is. The error of their mean is $b^2 + v_\text{data} + v_\text{init}/M$. The two share one term, with different factors, and no general relation orders them. In the lab the spread is about half the error, in distribution and under both shifts.
- This is the camera problem of Week 1.5 again. Averaging frames removes read noise and leaves the fixed pattern; the scatter of the frames does not show the pattern.
- To move $v_\text{data}$ into the spread, let the data differ between members: bootstrap samples, or noisy copies of the targets with a pull towards the initial weights (Week 3.4, Result 6, where for a linear model the members become exact posterior samples).

> **Why?** An ensemble of five is enlarged to fifty. The reported spread hardly changes and the error of the mean falls by 2 %. A colleague concludes that the spread is now converged and can be trusted. What has converged?

## 4. Result 3: what this implies for the logarithmic score and for calibration

**Claim.** (a) For any predictive densities $p_m$ and weights, $-\log\sum_mw_mp_m(y) \le -\sum_mw_m\log p_m(y)$ for every $y$. (b) For normal members with a common $\sigma$ and the forecast $\mathcal N(\bar f, \sigma^2)$, the gain in logarithmic score over the average member is exactly $\mathcal A/2\sigma^2$, for every $y$. (c) Let $P_1, \dots, P_M$ be forecasts of $Y$ that are each calibrated in the mean, $\mathbb E[Y \mid P_m] = P_m$, with finite variance and $w_m > 0$, and $\bar P = \sum_mw_mP_m$ with $\mathbb V[\bar P] > 0$. The slope of the linear regression of $Y$ on $\bar P$ is
$$\frac{\mathrm{Cov}(Y, \bar P)}{\mathbb V[\bar P]} = 1 + \frac{\mathbb E\mathcal A}{\mathbb V[\bar P]} .$$
If the members differ with positive probability, the slope exceeds 1 and the pool is not calibrated: it is under-confident.

*Derivation.* (a) $-\log$ is convex; this is Jensen's inequality. (b) The score of $\mathcal N(f, \sigma^2)$ at $y$ is $\tfrac12\log2\pi\sigma^2 + (y - f)^2/2\sigma^2$. Subtract the score of $\bar f$ from the weighted average over $f_m$ and use Result 1. (c) Calibration gives $\mathbb E Y = \mathbb E P_m$ for each $m$, hence $\mathbb E\bar P = \mathbb EY$, and $\mathbb E[YP_m] = \mathbb E\big[P_m\,\mathbb E[Y \mid P_m]\big] = \mathbb E[P_m^2]$. So
$$\mathbb E[Y\bar P] = \sum_mw_m\mathbb E[P_m^2] = \mathbb E\Big[\sum_mw_m(P_m - \bar P)^2 + \bar P^2\Big] = \mathbb E\mathcal A + \mathbb E[\bar P^2],$$
and $\mathrm{Cov}(Y, \bar P) = \mathbb E[Y\bar P] - (\mathbb E\bar P)^2 = \mathbb E\mathcal A + \mathbb V[\bar P]$. If $\bar P$ were calibrated, the same steps applied to it alone would give slope 1. $\qquad\blacksquare$

The claim covers event probabilities ($Y \in \{0, 1\}$) and predictive means ($Y$ real). It is the known defect of linear pools (Ranjan & Gneiting).

**What is implied, and what is not.**

| | Squared error | Logarithmic score |
|---|---|---|
| Pool at least as good as the *average* member, pixel by pixel | yes, by exactly $\mathcal A$ | yes; by exactly $\mathcal A/2\sigma^2$ in case (b), by an amount that depends on $y$ for a mixture |
| Pool at least as good as the best member | no | no |
| Pool at least as good as *one network trained at the same total cost* | no | no: in the lab, $5 \times 12$ epochs score worse than $1 \times 60$ by 0.137 nats in distribution |
| Spread equals the error of the mean | no (Result 2) | no |
| Pooling improves calibration | not a statement about squared error | not in general: it makes forecasts less confident, which helps over-confident members and harms calibrated ones |

The forecast used in practice, $\mathcal N(\bar f, \sigma^2 + s^2)$, is covered by neither (a) nor (b): for two members at $\bar f \pm \sigma$ and $y = \bar f$ it scores worse than the average member, by 0.05 nats. For a normal forecast $\mathcal N(\bar f, \sigma^2 + u^2)$ the expected score is best at $u^2 = \mathbb E(\bar f - g)^2$ (the one-line calculation of Week 3.3, Result 5). The ensemble supplies $u^2 = s^2$. Whether that is near is an empirical question, and by Result 2 there is no reason why it should be.

## 5. Ensembles as an average over modes

The Bayesian prediction is $\int p(y \mid x, \theta)\,p(\theta \mid \mathcal D)\,d\theta$. The posterior of a network has many separated regions of high density. Split the integral by region $k$ with mass $\pi_k$: by the law of total variance,
$$\mathbb V[f] = \sum_k\pi_k\mathbb V_k[f] + \sum_k\pi_k\big(\mathbb E_k f - \mathbb E f\big)^2 .$$
A Gaussian around one solution (SWAG, Laplace, mean-field) has the first term for one $k$. An ensemble has the second term, with equal weights in place of $\pi_k$ and points in place of regions. Wilson & Izmailov argue from this that an ensemble is a fair approximation to the Bayesian average, since functions differ more between regions than within one, and propose to combine the two: a Gaussian around each member (MultiSWAG). Limits of the argument: the weights are those of the optimiser's basins, not of posterior mass; and in the lazy limit of Week 3.4, where everything is computable, the plain ensemble is not the posterior of any prior.

**Loss landscape.** Fort, Hu & Lakshminarayanan examined the premise. Independently trained networks disagree in their predictions far more than samples around one solution do at equal accuracy, and the loss along the straight line between them rises. Two qualifications. First, curved paths of low loss between solutions have been found (Garipov et al.; Draxler et al.), so "separate valleys" describes straight lines. Secondly, part of the distance in weight space is the permutation symmetry of Week 3.3: in the lab, matching the hidden units of two networks raises the cosine similarity of their weights from 0 to 0.37 and halves the barrier on one task, and removes most of it on the other, without changing any output. Disagreement between predictions is unaffected by such relabelling and is the quantity to measure.

**The reproduction in the lab.** On a texture task, independent networks disagree on 1.16 times their error rate against at most 0.48 for samples that stay in one basin, and pooling raises accuracy from 0.846 to 0.906 against 0.852. On a task limited by overlapping classes the excess diversity is absent (0.19) and pooling gains nothing. The claim is an observation about tasks where the data leave many functions open, not a property of networks.

## 6. Result 4: what constant-step SGD samples

**Assumptions.** **G1** The loss per pixel $\mathcal L(\mathbf w)$ is quadratic with minimum $\hat{\mathbf w}$ and Hessian $H$; $h > 0$ is an eigenvalue. **G2** The error of the minibatch gradient along that eigenvector has mean 0 and variance $c$, independent from step to step and of $\mathbf w$. **G3** $0 < \eta h < 2$; no momentum.

**Claim.** The variance of the iterates along that direction tends to $V = \dfrac{\eta c}{h(2 - \eta h)}$.

*Derivation.* With $x$ the deviation from the minimum, $x_{t+1} = (1 - \eta h)x_t - \eta\zeta_t$. The two terms are independent, so $V_{t+1} = (1 - \eta h)^2V_t + \eta^2c$. The factor is below 1 by G3, and the fixed point satisfies $V\,\eta h(2 - \eta h) = \eta^2c$. $\qquad\blacksquare$

This is Result 3 of Week 3.3 without the injected noise ($T = 0$, $\eta = \epsilon/2$).

**Against the posterior.** For $\mathcal L = (-\log\text{posterior}) \cdot \sigma^2/N$ the posterior variance along the direction is $\sigma^2/(Nh)$. The two agree only if $\eta c = (2 - \eta h)\sigma^2/N$: the same noise $c$ in all directions (for small $\eta h$) and the right step. For least squares with residuals of variance $s_r^2$ that do not depend on the features, the gradient noise is $c \approx hs_r^2/B$: it follows the curvature, because both are made of the same features. Then

$$V \approx \frac{\eta s_r^2}{B(2 - \eta h)} \approx \frac{\eta s_r^2}{2B} \quad (\eta h \ll 1):$$

a **round** cloud, where the posterior is long in the directions of small $h$. In the lab, over directions whose posterior variance differs by a factor of 280, the variance of SGD stays within a factor of 1.5 and agrees with the formula. With the usual reshuffling of each epoch G2 fails (the gradient errors of one epoch nearly cancel), and in the lab the cloud is smaller still.

Mandt, Hoffman & Blei derive the step, and the preconditioner, for which constant-step SGD approximates a posterior. SWAG as used does not apply them.

> **Why?** Inputs unlike the training data make the prediction depend on weight directions that the training data hardly touched. Explain with Result 4 why the spread of SWAG responds little to such inputs, although its size in distribution was tuned correctly.

## 7. Result 5: the SWAG distribution

**Recipe** (Maddox et al.). (i) Train to a solution. (ii) Continue at constant step $\eta$ and store $\theta_i$ after each epoch. (iii) $\theta_\text{SWA} = \tfrac1T\sum_i\theta_i$; $\Sigma_\text{diag} = \mathrm{diag}\big(\tfrac1T\sum_i\theta_i^2 - \theta_\text{SWA}^2\big)$; $D$ has the columns $\theta_i - \theta_\text{SWA}$ for the last $K$ snapshots. (iv) Draw $\mathbf z_1 \sim \mathcal N(0, I_P)$, $\mathbf z_2 \sim \mathcal N(0, I_K)$ and set
$$\tilde\theta = \theta_\text{SWA} + \tfrac1{\sqrt2}\Sigma_\text{diag}^{1/2}\mathbf z_1 + \tfrac1{\sqrt{2(K - 1)}}D\mathbf z_2 .$$
(v) Predict with the network at each draw and average. (The paper takes each deviation from the running mean at that time; the final mean is used here because the next claim is then exact.)

**Assumptions named.** **W1** The iterates are in a stationary state in one basin. **W2** Their distribution is normal. **W3** Their covariance is that of the posterior. W1 can be checked; W2 is an approximation; W3 is false in general (Result 4), and $\eta$ is in practice tuned on held-out data, which makes the size of the spread an input.

**Claim.** $\mathbb E\tilde\theta = \theta_\text{SWA}$ and $\mathrm{Cov}(\tilde\theta) = \tfrac12\Sigma_\text{diag} + \tfrac1{2(K - 1)}DD^\top$. For $K = T$, with $S$ the sample covariance of the snapshots (divisor $T - 1$), this is $\tfrac12\tfrac{T-1}T\mathrm{diag}(S) + \tfrac12S$: every weight keeps its variance up to the factor $1 - 1/2T$, and every covariance between weights is halved.

*Derivation.* $\mathbf z_1$ and $\mathbf z_2$ are independent with unit covariance, so the covariance is $\tfrac12\Sigma_\text{diag}^{1/2}\Sigma_\text{diag}^{1/2} + \tfrac1{2(K-1)}DD^\top$. For $K = T$, $DD^\top = (T - 1)S$ and $\Sigma_\text{diag}$ is the diagonal of $S$ with divisor $T$. The diagonal entries are $S_{ii}\big(\tfrac{T-1}{2T} + \tfrac12\big)$, the others $\tfrac12S_{ij}$. $\qquad\blacksquare$

**What it means.** $DD^\top$ has rank at most $K$; the diagonal part gives the rest of weight space some variance. SWAG is the sample covariance shrunk halfway to its diagonal. The price is the one of Week 3.3, Result 2: where weights are correlated so that their effects on the function cancel, halving the correlation creates spread that the iterates did not have (problem P5).

## 8. Result 6: last-layer Laplace

**Assumptions.** **P1** The hidden layers are fixed after training, so $f(x) = \boldsymbol\phi(x)^\top\mathbf w$ with known $\boldsymbol\phi$. **P2** $y_i = f(x_i) + \varepsilon_i$ with known normal noise $\sigma$. **P3** $\mathbf w \sim \mathcal N(0, a^{-1}I)$.

**Claim.** (a) The posterior and predictive are those of Week 1.9 with $X = \Phi$, $V_0 = a^{-1}I$:
$$V_N = \Big(aI + \frac{\Phi^\top\Phi}{\sigma^2}\Big)^{-1}, \quad \mathbf m_N = \frac{V_N\Phi^\top\mathbf y}{\sigma^2}, \quad y_\ast \sim \mathcal N\big(\boldsymbol\phi_\ast^\top\mathbf m_N,\ \sigma^2 + \boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast\big) .$$
(b) With the same $a$, $\sigma$ and trained weights, $\boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast \le J_\ast\Sigma J_\ast^\top$, the GLM variance over all weights (Week 3.4). (c) $\boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast \le a^{-1}\lVert\boldsymbol\phi_\ast\rVert^2$; for $H$ tanh units this is at most $(H + 1)/a$ for every input.

*Derivation.* (a) Under P1 the model is linear in $\mathbf w$, and P2, P3 are B1, B2 of Week 1.9. Nothing is expanded, so there is no Laplace error: the approximation is P1. (b) Split $J(x) = (\boldsymbol\phi(x)^\top, J_\text{low}(x))$. The prior kernel of the linearised network is $c = c_1 + c_2$ with $c_1 = a^{-1}\boldsymbol\phi^\top\boldsymbol\phi'$ and $c_2 = a^{-1}J_\text{low}J_\text{low}'^\top$, both positive semi-definite. The posterior variance of a Gaussian process is the smallest mean squared error of a linear predictor of $f_\ast$ from $\mathbf y$ under the prior,
$$\min_{\mathbf u}\ \mathbb E(f_\ast - \mathbf u^\top\mathbf y)^2 = \min_{\mathbf u}\big[c_{\ast\ast} - 2\mathbf u^\top\mathbf c_\ast + \mathbf u^\top(C + \sigma^2I)\mathbf u\big]$$
(minimising gives $c_{\ast\ast} - \mathbf c_\ast^\top(C + \sigma^2I)^{-1}\mathbf c_\ast$). For each $\mathbf u$ the contribution of $c_2$ is the variance of $f_{2\ast} - \mathbf u^\top\mathbf f_2$ for $f_2 \sim \mathcal{GP}(0, c_2)$, which is not negative. So the bracket for $c$ is at least that for $c_1$ at every $\mathbf u$, and so are the minima. (c) $V_N \preceq a^{-1}I$; each tanh feature is at most 1 in size. $\qquad\blacksquare$

**What it means.**

- It costs one pass over the training set and the inverse of a matrix of the size of the last layer. Prediction needs one forward pass and a quadratic form.
- **It sees what the features see.** If a new input differs from the training data in a way the hidden layers do not pass on, $\boldsymbol\phi_\ast$ lies among the training features and the variance is small. By (c) it also saturates. The lab's ray through the shifted season gives standard deviations of 0.35, 0.62, 0.76, 0.81 and 0.81 at 1, 3, 10, 100 and 1000 times its distance.
- **Where the data are silent, $a$ speaks.** In the lab the precision used in training ($a = 1$) gives 0.357 under the strong shift, where the error is 0.426. The precision that maximises the evidence ($a \approx 29$, Week 1.9) gives 0.148. Both are about equally good in distribution.
- The trained output weights equal $\mathbf m_N$ only if the last layer is at its optimum given the features (Week 3.4, L3). The common practice, followed in the lab, keeps the network's own output as the mean and takes only the variance from (a).
- By (b) the last layer is the more confident choice. That does not make it the worse one: in the lab the standard deviation over all weights is 2.6 times the error in distribution.

**Kronecker-factored Laplace.** For a layer with inputs $\mathbf h_n$ (including a 1) and weight matrix $W$, the block of $J^\top\Lambda J$ is $\sum_n(\mathbf h_n\mathbf h_n^\top) \otimes G_n$, with $G_n$ the curvature with respect to the layer's output. The approximation replaces the mean of products by the product of means, $N\,\overline{\mathbf h\mathbf h^\top} \otimes \bar G$, and ignores blocks between layers. It is exact if $G_n$ does not depend on $n$, which holds for a last layer with constant normal noise. With eigenvalues $\alpha_i$ and $\gamma_j$ of the factors, the posterior precision has eigenvalues $N\alpha_i\gamma_j + a$. For a layer with 51 inputs and 50 outputs the block has $2550^2 = 6.5$ million entries and the factors 5101. This makes Laplace over all layers possible for large networks (Ritter, Botev & Barber; Daxberger et al.).

## 9. Cost, and cheaper ensembles

Costs relative to one network trained for $E$ epochs, with $T$ collection epochs and $S$ samples:

| Method | Training epochs | Stored | Forward passes per input |
|---|---|---|---|
| Ensemble | $ME$ (parallel) | $M$ networks | $M$ |
| SWAG | $E + T$ | $K + 2$ networks | $S$ |
| Last-layer Laplace | $E$ + one pass | 1 network and one matrix | 1 |
| MultiSWAG | $M(E + T)$ | $M(K + 2)$ | $MS$ |

Shortcuts: **snapshot ensembles** (Huang et al.) take members from one run with a cyclic step; **BatchEnsemble** (Wen, Tran & Ba) shares a weight matrix and gives each member rank-one factors; several heads on a shared trunk. They reduce cost by making members share something, which tends to raise the covariance $\bar c$ of Result 2(a). Whether the saving is worth it is decided at equal cost on held-out data. Abe et al. ask the same question of ensembles in general and find that a single larger network can often match their accuracy and behaviour under shift.

## 10. Worked example

One pixel, members 1.42, 1.60 and 1.48, observation $y = 1.60$, $\sigma = 0.1$.

1. $\bar f = 1.50$. Average squared error $(0.0324 + 0 + 0.0144)/3 = 0.0156$; ambiguity $(0.0064 + 0.0100 + 0.0004)/3 = 0.0056$; error of the mean $0.0100$. The best member has error 0.
2. Logarithmic score: average member $-0.604$, $\mathcal N(1.50, \sigma^2)$ $-0.884$. The gain is $0.0056/0.02 = 0.28$.
3. $s^2 = 0.0168/2 = 0.0084$. With $\mathcal N(1.50, \sigma^2 + s^2)$ the score is $-0.807$: here the wider forecast is the worse one, because $y$ fell within one $\sigma$ of the mean. One pixel does not judge a spread.

**The lab's task in distribution** (rounded estimates $b^2 = 0.00060$, $v_\text{data} = 0.00289$, $v_\text{init} = 0.00076$):

4. Root mean squared error of one network $\sqrt{0.00425} = 0.065$, of five $\sqrt{0.00364} = 0.060$, of infinitely many $\sqrt{0.00349} = 0.059$.
5. A forecast needs the standard deviation $\sqrt{0.01 + 0.00364} = 0.1168$; the ensemble states $\sqrt{0.01 + 0.00076} = 0.1037$. If errors were normal with one variance, 95 % intervals would cover $2\Phi(1.96 \times 0.1037/0.1168) - 1 = 91.8\,\%$. The lab finds 92.8 %. The loss in expected logarithmic score is 0.015 nats per pixel: in distribution the noise dominates, and a spread that is wrong by half is a small matter. Under the strong shift it is not.

## 11. What the lab finds at equal cost

Mean over 12 training sets; logarithmic score in nats per pixel; cost in epochs. Synthetic task.

| Cost | Method | In distribution: score | Strong shift: score | error of the mean | spread | coverage of 95 % |
|---|---|---|---|---|---|---|
| 300 | one network | $-0.698$ | 8.23 | 0.426 | 0 | 0.32 |
| 300 | ensemble $5 \times 60$ | $-0.704$ | 2.01 | 0.363 | 0.124 | 0.44 |
| 300 | SWAG $200 + 100$ | $-0.744$ | 4.31 | 0.411 | 0.085 | 0.36 |
| 300 | last-layer Laplace, $a = 1$ | $-0.737$ | 0.59 | 0.426 | 0.357 | 0.89 |
| 300 | the same, $a$ from the evidence | $-0.729$ | 1.99 | 0.426 | 0.148 | 0.54 |
| 1500 | ensemble $5 \times 300$ | $-0.750$ | 1.05 | 0.342 | 0.172 | 0.66 |
| 1500 | ensemble with last-layer Laplace | $-0.758$ | 0.35 | 0.342 | 0.399 | 1.00 |

What to take from it: in distribution the methods of the table are within 0.06 nats; the ensemble improves the mean under shift and states a third to a half of its error; SWAG behaves as Result 4 predicts; the width of last-layer Laplace under shift is the prior's. A scale factor fitted in distribution does not repair any of them under shift. The ranking under shift belongs to this task and this prior.

## 12. What breaks

| Assumption | If it fails |
|---|---|
| Members independent given the data (Result 2b) | Shared trunk, shared pretrained encoder, snapshots: covariance rises, spread and gain shrink |
| Members trained long enough | All are wrong in similar ways: cutting the cost per member trades $v_\text{init}$ against $b^2$ |
| Same reference data for all members | An error of the reference is a common bias, absent from every spread of this week |
| G2, independent gradient noise | With reshuffling the formula over-states the cloud (by a factor of 5 to several hundred in variance in the lab) |
| W1, one basin, stable step | A large step leaves the basin (then it is a snapshot ensemble) or diverges |
| P1, fixed features | Uncertainty of the features is missing; Result 6(b) |
| Known $\sigma$ | A $\sigma$ estimated from training residuals of an over-fitted network is too small; estimate it from repeats or held-out data |
| Shift resembles the validation data | Nothing tuned in distribution carries over |

## 13. Common misconceptions

1. *"The ensemble is always better than a single network."* Better than its average member. At the same total cost it can be worse.
2. *"The ensemble's spread is its error."* It estimates $v_\text{init}$.
3. *"Calibrated members make a calibrated ensemble."* Not if they differ (Result 3c).
4. *"SWAG samples the posterior."* It samples a Gaussian with the covariance of SGD noise, half of it with correlations removed.
5. *"Last-layer Laplace is cheap because it is crude."* Given the features it is exact. What it omits is the uncertainty of the features.
6. *"More diversity is better."* Only at equal average error (Result 1).

## 14. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Ambiguity | $(\bar f - y)^2 = \overline{(f_m - y)^2} - \overline{(f_m - \bar f)^2}$ | nothing |
| Bias–variance–covariance | $\bar b^2 + \bar v/M + (1 - 1/M)\bar c$; same data: $b^2 + v_\text{data} + v_\text{init}/M$; $\mathbb Es^2 = v_\text{init}$ | finite variance; independence given the data |
| Logarithmic score | gain over the average member $\ge 0$; $\mathcal A/2\sigma^2$ for normal members | common $\sigma$ for the equality |
| Pool of calibrated forecasts | slope $1 + \mathbb E\mathcal A/\mathbb V[\bar P]$ | each calibrated in the mean |
| Constant-step SGD | $V = \eta c/\big(h(2 - \eta h)\big)$ | G1–G3 |
| SWAG | covariance $\tfrac12\Sigma_\text{diag} + DD^\top/2(K - 1)$ | final mean; W1–W3 for its use as a posterior |
| Last-layer Laplace | $V_N = (aI + \Phi^\top\Phi/\sigma^2)^{-1}$; below the full GLM variance; bounded for bounded features | P1–P3 |

- Deep ensembles: Lakshminarayanan, Pritzel & Blundell (arXiv:1612.01474). Ensembles as marginalisation, MultiSWAG: Wilson & Izmailov (arXiv:2002.08791). Diversity and landscape: Fort, Hu & Lakshminarayanan (arXiv:1912.02757). SWAG: Maddox et al. (arXiv:1902.02476). Laplace in practice: Daxberger et al. (arXiv:2106.14806).
- Ambiguity decomposition: Krogh & Vedelsby, *Neural network ensembles, cross validation, and active learning* (NIPS 1994). Bias–variance–covariance: Ueda & Nakano (ICNN 1996). Linear pools: Ranjan & Gneiting, *Combining probability forecasts*, JRSS B 72 (2010).
- SGD as a sampler: Mandt, Hoffman & Blei, *Stochastic gradient descent as approximate Bayesian inference*, JMLR 18 (2017). Kronecker-factored Laplace: Ritter, Botev & Barber (ICLR 2018). Connected solutions: Garipov et al. (NeurIPS 2018); Draxler et al. (ICML 2018). Snapshot ensembles: Huang et al. (ICLR 2017). BatchEnsemble: Wen, Tran & Ba (ICLR 2020). Necessity of ensembles: Abe et al. (NeurIPS 2022).
- Bayesian linear regression: Week 1.9. GLM predictive, sample-then-optimise: Week 3.4. Langevin recursion, permutation symmetry: Week 3.3.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab results). The README names TorchGeo; the lab uses a synthetic equivalent, since no data set could be downloaded where it was built. `laplace-torch` was not installed and the snippet in the lab is untested.
