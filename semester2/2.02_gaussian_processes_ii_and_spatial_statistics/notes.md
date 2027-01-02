# Week 2.2 — Gaussian processes II and spatial statistics

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 14. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $s$ location (pixel centre); $h$ lag, the separation of two locations; $C(h)$ covariance function and $\rho(h) = C(h)/C(0)$ correlation function of a stationary field; $\gamma(h)$ semivariogram; $e_i$ error of pixel $i$, $\bar e$ its mean over a plot of $N$ pixels; $\sigma_n, \sigma_s, \sigma_c$ standard deviations of the independent, structured and common components; $a$ range parameter; $\bar\rho$ mean correlation over all ordered pairs of pixels of a plot; $N_\text{eff}$ effective number of independent pixels; $B$ a block (plot) and $T$ the mean of a field over it; $K_y = K_{ff} + \Sigma$ data covariance with noise covariance $\Sigma$; $P = K_y^{-1}$ precision matrix; $\mathbf u$ the values of the field at $M$ inducing locations, $Q_{ff} = K_{fu}K_{uu}^{-1}K_{uf}$.

All error sizes are the **illustrative values** of the lab: $\sigma_n = 0.30$, $\sigma_s = 0.15$ with $\rho(h) = e^{-h/a}$ and $a = 6$ pixels, $\sigma_c = 0.03$. They are tied to the budget of Week 1.6 (noise 0.733 per frame over six frames; 0.10 % per band; 2 % of $F$) and are not properties of an instrument.

## 1. The problem

Semester 1 ended with a standard uncertainty for every pixel of a map of $F$. Nobody uses single pixels. The quantity that is reported is the mean over a plot, and its uncertainty is not the pixel's divided by $\sqrt N$: for a plot of 400 pixels that rule is wrong by a factor of five with the values above. What decides the answer is the covariance of the errors between pixels, which a per-pixel uncertainty map does not contain. This week derives how a covariance aggregates, shows which part of it one map reveals (the variogram) and which part it cannot, extends the Gaussian process of Week 2.1 to the mean over a block and to more pixels than a Cholesky factorisation can take, and shows why validation by leaving out single pixels flatters a map.

## 2. What is taken from Week 2.1

For a zero-mean Gaussian process with kernel $k$, observations $\mathbf y = \mathbf f + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \Sigma)$, and $K_y = K_{ff} + \Sigma$:

$$\mathbf f_\ast \mid \mathbf y \sim \mathcal N\big(K_{\ast f}K_y^{-1}\mathbf y,\ K_{\ast\ast} - K_{\ast f}K_y^{-1}K_{f\ast}\big), \qquad \log p(\mathbf y) = -\tfrac12\mathbf y^\top K_y^{-1}\mathbf y - \tfrac12\log\lvert K_y\rvert - \tfrac N2\log 2\pi .$$

Both are used below and neither is derived again. An unknown constant mean with prior $\mathcal N(0, b^2)$ adds $b^2$ to every entry of every $K$.

## 3. Result 1: the variance of a plot mean

**Assumptions.** **M1** The errors $e_1, \dots, e_N$ of the pixels of a plot have finite covariances $C_{ij} = \mathrm{Cov}(e_i, e_j)$. Nothing else: no normality, no stationarity. **M2** (for the second form) $e_i = \varepsilon_i + g_i + c$ with the three parts mutually independent; $\varepsilon_i$ independent between pixels with variance $\sigma_n^2$; $g_i$ with covariance $\sigma_s^2\rho_{ij}$; $c$ the same for all pixels, with variance $\sigma_c^2$.

**Claim.**

$$\mathbb V[\bar e] = \frac{1}{N^2}\sum_{i=1}^N\sum_{j=1}^N C_{ij}, \qquad\text{and under M2}\qquad \mathbb V[\bar e] = \frac{\sigma_n^2}{N} + \sigma_s^2\,\bar\rho + \sigma_c^2, \quad \bar\rho = \frac{1}{N^2}\sum_i\sum_j\rho_{ij} .$$

Hence $\mathbb V[\bar e] \ge \sigma_c^2$ for every plot, and $\mathbb V[\bar e] \to \sigma_c^2$ as the plot grows, provided $\rho(h) \to 0$ with distance.

*Derivation.* Write $\tilde e_i = e_i - \mathbb E[e_i]$. Then $\bar e - \mathbb E[\bar e] = \frac1N\sum_i\tilde e_i$, and

$$\mathbb V[\bar e] = \mathbb E\Big[\Big(\frac1N\sum_i\tilde e_i\Big)\Big(\frac1N\sum_j\tilde e_j\Big)\Big] = \frac{1}{N^2}\sum_i\sum_j\mathbb E[\tilde e_i\tilde e_j] = \frac{1}{N^2}\sum_i\sum_j C_{ij} = \frac{\mathbf 1^\top C\,\mathbf 1}{N^2} .$$

The only step is the linearity of the expectation; the square of a sum has $N^2$ terms and every one of them is kept. Under M2 the covariance of sums of independent parts is the sum of their covariances, so $C = \sigma_n^2 I + \sigma_s^2 R + \sigma_c^2\,\mathbf 1\mathbf 1^\top$ with $R_{ij} = \rho_{ij}$. The three quadratic forms are $\mathbf 1^\top I\,\mathbf 1 = N$, $\mathbf 1^\top R\,\mathbf 1 = N^2\bar\rho$ and $\mathbf 1^\top\mathbf 1\mathbf 1^\top\mathbf 1 = N^2$. Dividing by $N^2$ gives the second form. Each term is non-negative ($R$ is a correlation matrix), which gives the bound. For the limit, let the plot grow in extent. Fix $\epsilon > 0$ and a distance $D$ beyond which $\lvert\rho(h)\rvert < \epsilon$. Each pixel has at most $n_D$ pixels within $D$, a number that does not depend on $N$, so $N^2\bar\rho \le N n_D + N^2\epsilon$ and $\bar\rho \le n_D/N + \epsilon$, which is below $2\epsilon$ for large $N$. So $\bar\rho \to 0$, as does $\sigma_n^2/N$. If in addition $\rho \ge 0$ and $A_c = \sum_h\rho(h)$, the sum over all lag vectors, is finite, every row sum of $R$ is at most $A_c$ and $\bar\rho \le A_c/N$. $\qquad\blacksquare$

**What it means.**

- It is the law of propagation of Week 1.1 with all sensitivities equal to $1/N$. For other weights, $\mathbb V[\mathbf w^\top\mathbf e] = \mathbf w^\top C\,\mathbf w$.
- There are $N$ variances and $N(N-1)$ covariances in the sum. A covariance that is a small fraction of a variance is therefore not small in the aggregate.
- Three components, three behaviours. The independent part falls as $1/N$. The structured part falls as $\bar\rho$, that is as $A_c/N$ once the plot is much larger than the range: $A_c$ is the **correlation area**, close to $\int e^{-h/a}\,d^2h = 2\pi a^2 = 226$ pixels for $e^{-h/a}$ in the plane. The common part does not fall. It is the **floor**: here 0.03, which is 2 % of $F$.
- "More pixels" has two meanings. A larger plot reduces the first two terms. Finer pixels on the same ground reduce only the first: $\bar\rho$ tends to the average of $\rho$ over the plot's area, not to zero.

> **Why?** Averaging more frames of the same ground and averaging more pixels of the same frame both "reduce noise". For each of the three terms of Result 1, say which of the two reduces it, and name one term that neither touches.

## 4. Effective sample size

For equal variances $\sigma^2$ and mean correlation $\bar r$ over the $N(N-1)$ distinct pairs, Result 1 reads $\mathbb V[\bar e] = \frac{\sigma^2}{N}\big(1 + (N-1)\bar r\big)$. The **effective sample size** is the number of independent values with the same variance of the mean,

$$N_\text{eff} = \frac{\sigma^2}{\mathbb V[\bar e]} = \frac{N}{1 + (N-1)\,\bar r} .$$

- **Equal correlation $r$ between all pairs:** $N_\text{eff} \to 1/r$ as $N \to \infty$. The common component is 0.79 % of the variance of a pixel ($0.03^2/0.1134$), so $r \ge 0.0079$ between any two pixels and no plot is worth more than 126 independent pixels.
- **A transect with $\rho(k) = \phi^k$:** $N_\text{eff} \approx N(1 - \phi)/(1 + \phi)$ for $N \gg 1/(1-\phi)$ (problem P3).
- **A plot with a structured component alone:** $N_\text{eff} = 1/\bar\rho \approx N/A_c$, the number of correlation areas in the plot. The approximation is low near the border: for $50 \times 50$ pixels, $N/A_c = 11$ against $1/\bar\rho = 15$.

## 5. Result 2: the variogram, and what one map cannot show

From one map the covariance function cannot be estimated directly, because the mean is not known. The **semivariogram** uses differences only:

$$\gamma(h) = \tfrac12\,\mathbb E\big[(Z(s + h) - Z(s))^2\big], \qquad \hat\gamma(h) = \frac{1}{2N(h)}\sum_{(i,j):\,s_i - s_j \approx h}(z_i - z_j)^2 .$$

**Assumptions.** **V1** $Z$ is second-order stationary: constant mean, $\mathrm{Cov}(Z(s), Z(s+h)) = C(h)$.

**Claim.** (i) $\gamma(h) = C(0) - C(h)$. (ii) Adding to $Z$ any random variable that is the same at all locations leaves $\gamma$ unchanged. (iii) For $N$ values in a region with sample variance $S^2 = \frac1N\sum_i(Z_i - \bar Z)^2$: $\ \mathbb E[S^2] = C(0) - \bar C$ with $\bar C = N^{-2}\sum_i\sum_jC_{ij} = \mathbb V[\bar Z]$.

*Derivation.* (i) $\tfrac12\mathbb E[(Z(s+h) - Z(s))^2] = \tfrac12\big(C(0) + C(0) - 2C(h)\big)$, the means cancelling. (ii) $(Z(s+h) + c) - (Z(s) + c) = Z(s+h) - Z(s)$. (iii) $\sum_i(Z_i - \bar Z)^2 = \sum_i\tilde Z_i^2 - N\tilde{\bar Z}^2$ with $\tilde Z = Z - \mu$; taking expectations, $N\,C(0) - N\,\mathbb V[\bar Z]$, and $\mathbb V[\bar Z] = \bar C$ by Result 1. $\qquad\blacksquare$

**Vocabulary.** For the error model of the lab and $h > 0$, $\gamma(h) = \sigma_n^2 + \sigma_s^2(1 - e^{-h/a})$. The limit at small lags is the **nugget** $\sigma_n^2$ (noise, and any variation below the pixel spacing); the plateau is the **sill**; $\sigma_s^2$ is the **partial sill**; $a$ is the range parameter (the exponential model reaches 95 % of its sill at $3a$).

**What it means.**

- (ii) is the central limitation. A common error is invisible in the variogram of the map that carries it, and so is the part of a structured error with a range longer than the map. The sill is $\sigma_n^2 + \sigma_s^2 = 0.1125$, not the variance of a pixel, 0.1134. The common term has to come from the calibration budget.
- (iii) says the same for the sample variance: point variance = expected variance within the region + variance of the region's mean. The scatter inside a plot is blind to exactly the quantity wanted, the error of the plot's mean.
- A variogram does not know whether the structure it shows is error of the instrument or variation of the canopy. That comes from the effects table, or from repeated flights.

> **Why?** A colleague proposes to estimate the common calibration error from the scatter of the plot means within one mosaic. Why can this not work, and what measurement could?

## 6. Result 3: block kriging and change of support

The plot is now only partly observed, and the correlated field is the quantity of interest: $Z(s) = \mu + g(s)$, readings $\mathbf y = Z(\mathbf s_o) + \boldsymbol\varepsilon$ at the usable pixels $o$, target $T = \mathbf a^\top\mathbf Z_B$ with $\mathbf a = \mathbf 1/\lvert B\rvert$, the mean over all pixels of the block.

**Assumptions.** **G1** $Z$ is a Gaussian process with known kernel (including $b^2$ for the mean). **G2** $\boldsymbol\varepsilon \sim \mathcal N(0, \Sigma)$, independent of $Z$.

**Claim.** With $\bar{\mathbf k} = K_{oB}\,\mathbf a$ and $\bar k_{BB} = \mathbf a^\top K_{BB}\,\mathbf a$,

$$T \mid \mathbf y \sim \mathcal N\big(\bar{\mathbf k}^\top K_y^{-1}\mathbf y,\ \ \bar k_{BB} - \bar{\mathbf k}^\top K_y^{-1}\bar{\mathbf k}\big) .$$

*Derivation.* $(T, \mathbf y)$ is a linear map of the jointly Gaussian $(\mathbf Z_B, \mathbf Z_o, \boldsymbol\varepsilon)$ and is therefore jointly Gaussian, with $\mathbb V[T] = \mathbf a^\top K_{BB}\mathbf a$, $\mathrm{Cov}(\mathbf y, T) = K_{oB}\mathbf a$ and $\mathbb V[\mathbf y] = K_y$. The conditioning formula of section 2, with $T$ in place of $\mathbf f_\ast$, gives the claim. $\qquad\blacksquare$

**What it means.**

- The same number is obtained in two steps: the posterior covariance $S$ of $\mathbf Z_B$ from section 2, then Result 1 applied to it, $\mathbf a^\top S\,\mathbf a$. The variance of a block mean is the mean of **all** entries of the posterior covariance. The diagonal alone, divided by $\lvert B\rvert$, is the naive rule again.
- **Ordinary kriging** is the limit $b \to \infty$: the weights $K_y^{-1}\bar{\mathbf k}$ then sum to one, and the estimate no longer depends on a prior mean.
- **Support.** A statement about a field holds for a support: the area over which the value is an average. The variance of the field itself at block support is $\bar k_{BB} < C(0)$; a pixel value is already an average over its footprint. Two instruments with different footprints do not measure the same quantity, and the variance of their difference contains the within-footprint variation even if both are perfect.
- In Result 1 the correlated field was an error and every pixel carried it. Here it is the signal and only the unobserved part of it is uncertain. The algebra is the same; the meaning is opposite.

## 7. Result 4: leave-one-out in closed form, and why it leaks

**Claim.** For $\mathbf y \sim \mathcal N(0, K_y)$ with precision $P = K_y^{-1}$,

$$\mathbb E[y_i \mid \mathbf y_{-i}] = y_i - \frac{[P\mathbf y]_i}{P_{ii}}, \qquad \mathbb V[y_i \mid \mathbf y_{-i}] = \frac{1}{P_{ii}} .$$

*Derivation.* The joint density is proportional to $\exp(-\tfrac12\mathbf y^\top P\,\mathbf y)$. As a function of $y_i$ with the other values fixed, the exponent is $-\tfrac12P_{ii}y_i^2 - y_i\sum_{j \ne i}P_{ij}y_j$ plus terms without $y_i$. That is a normal density with precision $P_{ii}$ and mean $-\sum_{j\ne i}P_{ij}y_j/P_{ii} = y_i - [P\mathbf y]_i/P_{ii}$. $\qquad\blacksquare$

One inverse gives all $N$ leave-one-out predictions. Two facts follow for a map.

- **It measures interpolation.** $1/P_{ii}$ is the variance of a pixel given its neighbours at one pixel's distance. In the lab the structured part of a pixel is predicted to 0.09 from the other 399 pixels of its plot, to 0.13 if everything within one range parameter is withheld, and not at all (0.15) in another plot.
- **It is scored against readings, not against the truth.** A held-out reading shares the structured error with its neighbours and the common error with all pixels. A predictor that follows the structure scores better, whether the structure is canopy or error; if it is error, the better-scoring map is the worse one against the truth (0.13 against 0.08 in the lab).

What is left out must match the use: single pixels for filling gaps, whole plots with a buffer for new plots, and an independent reference for accuracy against the truth.

## 8. Result 5: inducing points

Exact GP regression costs $O(N^3)$. Summarise the field by $\mathbf u = Z(X_u)$ at $M \ll N$ locations.

**Claim (Titsias's bound).** For any inducing locations, $\ \log p(\mathbf y) \ \ge\ \mathcal L = \log\mathcal N\big(\mathbf y \mid 0,\ Q_{ff} + \Sigma\big) - \tfrac12\,\mathrm{tr}\big(\Sigma^{-1}(K_{ff} - Q_{ff})\big)$.

*Derivation.* Take the variational family $q(\mathbf f, \mathbf u) = p(\mathbf f \mid \mathbf u)\,q(\mathbf u)$. Jensen's inequality gives $\log p(\mathbf y) \ge \mathbb E_{q(\mathbf u)}\big[\mathbb E_{p(\mathbf f\mid\mathbf u)}\log p(\mathbf y \mid \mathbf f)\big] - \mathrm{KL}\big(q(\mathbf u)\,\Vert\,p(\mathbf u)\big)$, the factors $p(\mathbf f\mid\mathbf u)$ cancelling. Given $\mathbf u$, $\mathbf f \sim \mathcal N(\boldsymbol\mu_u, K_{ff} - Q_{ff})$ with $\boldsymbol\mu_u = K_{fu}K_{uu}^{-1}\mathbf u$, and the expectation of a Gaussian log density over its mean is $\log\mathcal N(\mathbf y \mid \boldsymbol\mu_u, \Sigma) - \tfrac12\mathrm{tr}\big(\Sigma^{-1}(K_{ff} - Q_{ff})\big)$. The maximum over $q$ of $\mathbb E_q[\log g] - \mathrm{KL}(q\Vert p)$ is $\log\mathbb E_p[g]$, attained at $q \propto g\,p$. Here $\mathbb E_{p(\mathbf u)}\big[\mathcal N(\mathbf y\mid\boldsymbol\mu_u, \Sigma)\big] = \mathcal N(\mathbf y \mid 0, Q_{ff} + \Sigma)$, because $\boldsymbol\mu_u$ has covariance $Q_{ff}$. $\qquad\blacksquare$

**What it means.** The first term is the evidence of a model whose field has rank $M$. The second charges for what that model cannot represent: the diagonal of $K_{ff} - Q_{ff}$ is the variance of each pixel given the inducing values. The cost is $O(NM^2)$, and the same bound selects hyperparameters and inducing locations. The uncollapsed form is a sum over observations, which allows stochastic optimisation in minibatches (Hensman, Fusi and Lawrence). It works when the field is smooth at the spacing of the inducing points: in the lab, 100 points on 2500 pixels are within 1.5 nats of the exact evidence for a squared-exponential field and 119 nats short for an exponential field with the same variance and range parameter.

## 9. Heteroscedastic and multi-output Gaussian processes

**Heteroscedastic noise.** If the noise variances differ and are known, $\Sigma = \mathrm{diag}(\sigma_i^2)$ and nothing else changes in sections 2, 6 and 8. A ground pixel seen in $n_i$ frames has $\sigma_i^2 = \sigma^2/n_i$, and the weights favour the pixels that were seen often. If the variances are unknown, a second process models $\log\sigma^2(s)$; the posterior is then no longer Gaussian and needs the approximations of Weeks 1.13 and 1.14.

**Several outputs.** For $p$ fields the kernel is matrix-valued. The simplest model is **intrinsic coregionalisation**, $\mathrm{Cov}\big(f_\alpha(s), f_\beta(s')\big) = \Lambda_{\alpha\beta}\,k(s, s')$ with $\Lambda$ positive semi-definite, so that the covariance of all values is $\Lambda \otimes K$. For the relative errors $e_\text{in}, e_\text{out}$ of the two bands with $\Lambda = u^2\begin{pmatrix}1 & r\\ r & 1\end{pmatrix}$, the structured error of $F$ is $A\,e_\text{in} - B\,e_\text{out}$ with the radiance terms $A = 104.36$ and $B = 102.86$ of Week 1.6 (this $B$ is not the block of section 6), and its standard deviation is $u\sqrt{A^2 + B^2 - 2rAB}$: for $u = 0.10\,\%$, 0.147 at $r = 0$, 0.033 at $r = 0.95$ and 0.0015 at $r = 1$. The correlation between the outputs matters as much as the correlation in space. A two-output process for the band errors is the spatial form of the common-mode and differential-mode split.

## 10. Result 6: the Matérn–SPDE link, in one dimension

**Statement (Whittle; Lindgren, Rue and Lindström).** The stationary solutions of $(\kappa^2 - \Delta)^{\alpha/2}\big(\tau\,x(s)\big) = \mathcal W(s)$ on $\mathbb R^d$, with $\mathcal W$ Gaussian white noise, have the Matérn covariance with smoothness $\nu = \alpha - d/2$ and scale $1/\kappa$. For integer $\alpha$ the field is Markov and a discretisation has a **sparse precision matrix**. A dense covariance with $N^2$ entries is replaced by a precision with $O(N)$ non-zero entries. In the plane $\alpha = 2$ gives $\nu = 1$; the exponential covariance ($\nu = \tfrac12$) is the Markov case in one dimension ($\alpha = 1$), not in two.

**Claim (the case $d = 1$, $\alpha = 1$).** Let $x_1, \dots, x_N$ have $\mathrm{Cov}(x_i, x_j) = \sigma^2\phi^{\lvert i-j\rvert}$, the exponential covariance on a regular grid with $\phi = e^{-\Delta/a}$. Then the precision matrix is tridiagonal:

$$P = \frac{1}{\sigma^2(1-\phi^2)}\begin{pmatrix} 1 & -\phi & & \\ -\phi & 1+\phi^2 & -\phi & \\ & \ddots & \ddots & \ddots \\ & & -\phi & 1\end{pmatrix} .$$

*Derivation.* The recursion $x_1 \sim \mathcal N(0, \sigma^2)$, $x_{i+1} = \phi x_i + w_i$ with independent $w_i \sim \mathcal N(0, \sigma^2(1-\phi^2))$ has $\mathbb V[x_i] = \sigma^2$ and $\mathrm{Cov}(x_i, x_{i+k}) = \phi^k\sigma^2$: it is the process of the claim. Its joint density is the product of the factors, so $-2\log p = x_1^2/\sigma^2 + \sum_{i=1}^{N-1}(x_{i+1} - \phi x_i)^2/\big(\sigma^2(1-\phi^2)\big) + \text{const}$. Collect coefficients. An interior $x_i^2$ appears once as $x_{i+1}$ and once as $\phi x_i$: $(1 + \phi^2)/(\sigma^2(1-\phi^2))$. For $x_1^2$: $1/\sigma^2 + \phi^2/(\sigma^2(1-\phi^2)) = 1/(\sigma^2(1-\phi^2))$, and the same for $x_N^2$. Each product $x_ix_{i+1}$ has coefficient $-2\phi/(\sigma^2(1-\phi^2))$, that is $P_{i,i+1} = -\phi/(\sigma^2(1-\phi^2))$. No other products occur. $\qquad\blacksquare$

**What it means.** A zero of $P$ is a conditional independence: given its two neighbours, a pixel is independent of all others. Result 4 then reads $\mathbb E[x_i \mid \text{rest}] = \phi(x_{i-1} + x_{i+1})/(1 + \phi^2)$ with variance $\sigma^2(1-\phi^2)/(1+\phi^2)$. This is the structure that the Kalman smoother of Week 2.1 exploits in time; the SPDE construction carries it to the plane, where no ordering exists.

## 11. Worked example

A plot of $20 \times 20$ pixels with the error model above; $\bar\rho = 0.2411$ from the lag-count sum of the lab.

1. **Terms.** Independent $0.30/20 = 0.0150$. Structured $0.15\sqrt{0.2411} = 0.0737$. Common $0.0300$. Combined $\sqrt{0.000225 + 0.005425 + 0.0009} = 0.0809$, or 5.4 % of $F = 1.5$.
2. **Naive.** $u_\text{pixel} = \sqrt{0.09 + 0.0225 + 0.0009} = 0.3367$; divided by 20: 0.0168. The correct figure is 4.8 times larger. A 95 % interval built on the naive figure covers 32 % of the time.
3. **Effective numbers.** The structured component has $1/\bar\rho = 4.1$ independent values in the plot. The plot as a whole is worth $(0.3367/0.0809)^2 = 17$ independent pixels out of 400.
4. **Larger plots.** At $50 \times 50$: 0.0060, 0.0384, 0.0300, combined 0.0491. The common term is the largest from $67 \times 67$ pixels upwards.
5. **A difference of two plots in the same mosaic,** farther apart than the range: the common term cancels, and $u = \sqrt2\,\sqrt{0.0150^2 + 0.0737^2} = 0.106$. Comparisons within a flight do not suffer from the floor. Absolute values do.

## 12. What breaks

| Assumption | If it fails |
|---|---|
| Stationary covariance (V1, G1) | The variogram pools unlike regions. Stratify or detrend; in lab B2 a stationary kernel on a non-stationary map states uncertainties a fifth too small |
| The trend was separated correctly | What the smoother absorbs is declared signal and vanishes from the variogram; what it leaves makes a variogram without a sill |
| The structure is error, not canopy | If it is canopy, the structured term is no error of the plot mean and Result 1 gives an upper bound. Repeated flights separate the two |
| Covariance parameters known | From one field they are poorly determined: in the lab the plot-level figure from one variogram lies between 0.043 and 0.129 (5 % to 95 %) for a truth of 0.075 |
| The common term is in the budget | Nothing within a flight can check it |
| Pixels are the sensor's pixels | Resampling and blending add correlation: a half-pixel bilinear shift halves the per-pixel scatter and leaves the error of a plot mean almost unchanged |
| Normality | Result 1 does not need it. Kriging stays the best linear predictor, but its intervals need it |

## 13. Common misconceptions

1. *"The uncertainty of a mean is the pixel's over $\sqrt N$."* Only the independent part behaves so.
2. *"A correlation of 0.01 can be neglected."* It caps $N_\text{eff}$ at 100, whatever $N$.
3. *"The scatter within the plot shows how well its mean is known."* It is blind to precisely the variance of the mean (Result 2, iii), and to anything common.
4. *"A per-pixel uncertainty layer lets the user aggregate."* Aggregation needs covariances, or a model of them: components with their correlation structure, as in the effects table of Week 1.6.
5. *"The cross-validated error is the accuracy of the map."* It is the error of interpolation against readings that share the map's errors.
6. *"Smoothing the map reduced the pixel uncertainty tenfold, so plot means improved tenfold."* Smoothing turns independent error into correlated error; the plot mean hardly changes (lab B2).

## 14. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Plot mean | $\mathbb V[\bar e] = N^{-2}\sum\sum C_{ij} = \sigma_n^2/N + \sigma_s^2\bar\rho + \sigma_c^2$; floor $\sigma_c^2$ | finite covariances; M2 for the second form |
| Effective sample size | $N/(1 + (N-1)\bar r)$; at most $1/r$; $N/A_c$ for a structured field | equal variances |
| Variogram | $\gamma(h) = C(0) - C(h)$; blind to common terms; $\mathbb E[S^2] = C(0) - \bar C$ | stationarity |
| Block kriging | $T \mid \mathbf y \sim \mathcal N(\bar{\mathbf k}^\top K_y^{-1}\mathbf y,\ \bar k_{BB} - \bar{\mathbf k}^\top K_y^{-1}\bar{\mathbf k})$ | Gaussian process, known kernel |
| Leave-one-out | mean $y_i - [P\mathbf y]_i/P_{ii}$, variance $1/P_{ii}$ | Gaussian |
| Inducing points | $\log p(\mathbf y) \ge \log\mathcal N(\mathbf y\mid 0, Q_{ff} + \Sigma) - \tfrac12\mathrm{tr}(\Sigma^{-1}(K_{ff} - Q_{ff}))$ | any inducing locations |
| Markov precision | exponential covariance on a line $\Leftrightarrow$ tridiagonal $P$ | regular grid, $d = 1$ |

- Variance of spatial means and the role of the covariance model: Wadoux & Heuvelink, Methods in Ecology and Evolution (2023).
- Variograms, kriging, block kriging and change of support: Cressie, *Statistics for Spatial Data*, chapters 2 and 3; Wikle, Zammit-Mangion & Cressie, *Spatio-Temporal Statistics with R*.
- Leave-one-out identities for Gaussian processes: Rasmussen & Williams, *Gaussian Processes for Machine Learning*, chapter 5. Cross-validation under dependence: Roberts et al., Ecography 40 (2017).
- Inducing points: Rasmussen & Williams, chapter 8; Titsias, *Variational learning of inducing variables in sparse Gaussian processes* (AISTATS 2009); Hensman, Fusi & Lawrence (arXiv:1309.6835).
- Several outputs: Álvarez, Rosasco & Lawrence, *Kernels for vector-valued functions: a review* (Foundations and Trends in Machine Learning, 2012).
- Sparse precisions: Lindgren, Rue & Lindström, JRSS-B (2011); Rue & Held, *Gaussian Markov Random Fields* (2005).
- Numbers of this week: `tests/test_solutions.py` in this folder; lab figures: `tests/test_lab.py`.
