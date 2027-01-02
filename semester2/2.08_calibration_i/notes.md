# Week 2.8 — Calibration I

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $P = f(X) \in [0, 1]$ a forecast probability of the event $Y = 1$; $\mu(p) = \mathbb E[Y \mid P = p]$ the **reliability function**; $\mathrm{CE}_1$, $\mathrm{CE}_2$ calibration errors; $I_b$ bin $b$ of $B$, with probability $w_b$, count $n_b$, mean forecast $\bar p_b$ and observed frequency $\bar y_b$; $\mathbf z \in \mathbb R^K$ the logits of a classifier and $z$ the log-odds of a binary one; $T$ temperature, $\beta = 1/T$; $F$ a predictive distribution function and $U = F(Y)$ its PIT value; $M$ the size of an ensemble. Scores are negatively oriented, logarithms natural.

## 1. The problem

A forecast probability of 0.9 and a predictive standard deviation of 0.3 are claims about frequencies. Week 1.11 gave the tools to score such claims when the truth arrives. This week asks two narrower questions. How is the claim "my probabilities are frequencies" measured with a finite test set, and what do the usual numbers (reliability diagram, ECE, PIT histogram) actually estimate? And when the claim fails, how much of the failure can be repaired afterwards with a held-out **calibration set**, without retraining?

## 2. What calibration is, and what it is not

**Binary forecasts.** The forecaster is **calibrated** if $\mu(p) = p$ for every $p$ it issues: among the cases given probability $p$, a fraction $p$ occur. The **calibration error** of order $q$ is $\mathrm{CE}_q = \big(\mathbb E\lvert\mu(P) - P\rvert^q\big)^{1/q}$; $\mathrm{CE}_1$ is the quantity the ECE tries to estimate.

**Several classes.** Three notions: *full* calibration, $\mathbb P(Y = k \mid \mathbf p(X) = \mathbf q) = q_k$ for all $k$, which implies the other two; *class-wise*, the binary definition for each class separately; *confidence* (top-label), $\mathbb P(\hat Y = Y \mid \max_k p_k = c) = c$. Neither of the last two implies the other. The ECE of Guo et al. is the confidence version. All the estimators below take a pair (probability, indicator) and apply to any of the three.

**Calibration plus refinement.** For the Brier score,

$$\mathbb E(P - Y)^2 = \underbrace{\mathbb E\big(P - \mu(P)\big)^2}_{\mathrm{CE}_2^2} + \underbrace{\mathbb E\big[\mu(P)\big(1 - \mu(P)\big)\big]}_{\text{refinement}}, \qquad \text{refinement} = \bar y(1 - \bar y) - \mathbb V[\mu(P)] .$$

*Derivation.* Write $P - Y = (P - \mu(P)) + (\mu(P) - Y)$. The cross term vanishes because $\mathbb E[\mu(P) - Y \mid P] = 0$. Given $P$, $Y$ is Bernoulli with mean $\mu(P)$, which gives the second term; the law of total variance gives its other form. $\qquad\blacksquare$

The first term is removed by replacing $P$ with $\mu(P)$: a one-dimensional map. The second depends only on how well $P$ sorts the cases ($\mathbb V[\mu(P)]$ is the **resolution**, or sharpness of the calibrated forecast) and no map of $P$ can improve it. Recalibration repairs the first term and leaves the second as it was, at best. The forecaster who always reports the base rate has calibration error zero and no resolution: calibration error is not a score.

**Regression.** A predictive distribution is **probabilistically calibrated** if its PIT values are uniform (Week 1.11): every central interval has its nominal coverage on average. This is a statement about the average over cases. Section 6 adds the checks that look inside the average.

## 3. Result 1: the bias of the binned ECE estimator

The estimator sorts $n$ test cases into $B$ bins by forecast and computes

$$\widehat{\mathrm{ECE}} = \sum_{b=1}^{B}\frac{n_b}{n}\,\lvert\hat\Delta_b\rvert, \qquad \hat\Delta_b = \bar y_b - \bar p_b = \frac{1}{n_b}\sum_{i \in b}(Y_i - P_i) .$$

**Assumptions.** **E1** the cases $(P_i, Y_i)$ are independent draws. **E2** the bin edges are fixed (for equal-mass bins they are sample quantiles, and the results hold to leading order). **E3** for the closed form only: $n_b$ large enough for a normal approximation of $\hat\Delta_b$.

**Claim.** With $\Delta_b = \mathbb E[Y - P \mid P \in I_b]$ and $s_b^2 = \mathbb V[Y - P \mid P \in I_b]$:

1. (*binning, downwards*) $\mathrm{ECE}_B = \sum_b w_b\lvert\Delta_b\rvert \le \mathrm{CE}_1$, with equality only if $\mu(p) - p$ keeps one sign inside every bin.
2. (*sampling, upwards*) $\mathbb E\lvert\hat\Delta_b\rvert \ge \lvert\Delta_b\rvert$, and under E3, with $\tau_b = s_b/\sqrt{n_b}$,
$$\mathbb E\lvert\hat\Delta_b\rvert = \tau_b\sqrt{\tfrac{2}{\pi}}\,e^{-\Delta_b^2/2\tau_b^2} + \Delta_b\big(1 - 2\Phi(-\Delta_b/\tau_b)\big) .$$
3. (*calibrated forecaster*) if $\mu(p) = p$, then with $\sigma_b^2 = \mathbb E[P(1 - P) \mid P \in I_b]$
$$\mathbb E\,\widehat{\mathrm{ECE}} \approx \sqrt{\frac{2}{\pi n}}\,\sum_b\sqrt{w_b}\,\sigma_b, \qquad\text{for equal-mass bins}\quad \sqrt{\frac{2B}{\pi n}}\;\bar\sigma, \quad \bar\sigma = \frac1B\sum_b\sigma_b \le \frac12 .$$
4. (*squares*) $\mathbb E\,\hat\Delta_b^2 = \Delta_b^2 + s_b^2/n_b$ exactly, so $\sum_b\frac{n_b}{n}\big(\hat\Delta_b^2 - \hat s_b^2/n_b\big)$, with $\hat s_b^2$ the sample variance of $Y - P$ in the bin, is an unbiased estimator of $\sum_b w_b\Delta_b^2$.

*Derivation.* (1) $\Delta_b = \mathbb E[\mu(P) - P \mid I_b]$ by the tower rule. The absolute value is convex, so $\lvert\Delta_b\rvert \le \mathbb E[\lvert\mu(P) - P\rvert \mid I_b]$ (Jensen); multiply by $w_b$ and sum. Equality in Jensen requires the integrand to keep its sign. (2) Given the counts, $\hat\Delta_b$ is a mean of $n_b$ independent terms with mean $\Delta_b$ and variance $s_b^2$, so $\mathbb E\hat\Delta_b = \Delta_b$ and Jensen again gives $\mathbb E\lvert\hat\Delta_b\rvert \ge \lvert\Delta_b\rvert$. Under E3, $\hat\Delta_b \sim \mathcal N(\Delta_b, \tau_b^2)$, and for $X \sim \mathcal N(\Delta, \tau^2)$, $\mathbb E\lvert X\rvert = \int_0^\infty x\,[\phi_\tau(x - \Delta) + \phi_\tau(x + \Delta)]\,dx$, which evaluates to the stated expression (the mean of a folded normal). (3) For a calibrated forecaster $\Delta_b = 0$, and by the law of total variance $s_b^2 = \mathbb E[\mathbb V(Y \mid P) \mid I_b] + \mathbb V[\mathbb E(Y - P \mid P) \mid I_b] = \sigma_b^2 + 0$. Then $\mathbb E\lvert\hat\Delta_b\rvert = \sqrt{2/\pi}\,\sigma_b/\sqrt{n_b}$ and, with $n_b \approx nw_b$,
$$\mathbb E\,\widehat{\mathrm{ECE}} \approx \sum_b\frac{n_b}{n}\sqrt{\frac2\pi}\frac{\sigma_b}{\sqrt{n_b}} = \sqrt{\frac{2}{\pi n}}\sum_b\sqrt{w_b}\,\sigma_b .$$
For $w_b = 1/B$ the sum is $\sqrt B\,\bar\sigma$. (4) $\mathbb E\hat\Delta_b^2 = (\mathbb E\hat\Delta_b)^2 + \mathbb V\hat\Delta_b$, and the sample variance is unbiased for $s_b^2$. $\qquad\blacksquare$

**What it means.**

- The two biases have opposite signs and different cures. The binning bias is removed by more bins and is indifferent to $n$. The sampling bias is removed by more cases per bin. With one bin the estimator is $\lvert\bar y - \bar p\rvert$, the **calibration in the large**.
- The sampling bias is largest where it matters most. At $\Delta_b = 0$ it is $0.80\,\tau_b$; at $\Delta_b = \tau_b$ it is $0.17\,\tau_b$; at $\Delta_b = 2\tau_b$ it is $0.017\,\tau_b$. A badly calibrated model is measured almost without bias, a well calibrated one is not.
- **A calibrated forecaster does not score zero.** For forecasts uniform on $(0, 1)$, $\bar\sigma \to \int_0^1\sqrt{p(1 - p)}\,dp = \pi/8$ and $\mathbb E\,\widehat{\mathrm{ECE}} \approx \sqrt{\pi B/(32n)}$: 0.038 for $B = 15$ and $n = 1000$, and about 15 000 cases are needed to bring it under 0.01.
- ECE values are comparable only at equal $n$, equal $B$ and similar sharpness. The honest report is the value together with what a calibrated forecaster would have scored: draw outcomes from the forecasts themselves and recompute (consistency resampling), or use claim 3.
- The absolute value has no exact correction. The square has one (claim 4), at the price of estimating an $L_2$ error, which is larger than the $L_1$ error, and of needing two cases in every bin.

> **Why?** After recalibration the ECE of a classifier falls from 0.065 to 0.020, measured with 15 equal-mass bins on 2000 test cases. A colleague concludes that two thirds of the miscalibration were removed and one third is left. What is wrong with this arithmetic?

## 4. Result 2: temperature scaling is a one-parameter maximum-likelihood problem

A classifier issues $\mathbf p = \mathrm{softmax}(\mathbf z)$. **Temperature scaling** keeps the logits and replaces the forecast by the member of the family

$$q_\beta(k \mid \mathbf z) = \frac{e^{\beta z_k}}{\sum_j e^{\beta z_j}}, \qquad \beta = 1/T > 0,$$

that minimises the mean logarithmic score on a calibration set $(\mathbf z_i, y_i)$, $i = 1, \dots, n$.

**Assumptions.** **T1** the calibration cases are independent draws from the population the classifier will be used on, and were not used to train it. **T2** the logits are fixed.

**Claim.** Let $L(\beta) = \frac1n\sum_i\big[\log\sum_j e^{\beta z_{ij}} - \beta z_{i y_i}\big]$. Then

$$L'(\beta) = \frac1n\sum_i\Big(\mathbb E_{q_\beta}[z \mid \mathbf z_i] - z_{i y_i}\Big), \qquad L''(\beta) = \frac1n\sum_i\mathbb V_{q_\beta}[z \mid \mathbf z_i] \ge 0 .$$

$L$ is convex, strictly unless every logit vector is constant. Its minimiser $\hat\beta$ is the unique solution of

$$\frac1n\sum_i z_{i y_i} = \frac1n\sum_i\sum_k q_{\hat\beta}(k \mid \mathbf z_i)\,z_{ik},$$

the mean logit of the classes that occurred equals its expectation under the rescaled forecasts. A finite positive solution exists if and only if $L'(0) < 0$ (the logit of the true class exceeds the average logit, on average) and at least one case is misclassified. For two classes with log-odds $z$ and $q_i = \mathrm{sigmoid}(\beta z_i)$ the equation reads $\sum_i z_i\,(y_i - q_i) = 0$.

*Derivation.* For one case, $q_\beta(y \mid \mathbf z) = \exp\big(\beta z_y - A(\beta)\big)$ with $A(\beta) = \log\sum_j e^{\beta z_j}$: a one-parameter exponential family in $y$ with natural parameter $\beta$ and sufficient statistic $z_y$ (Week 1.9, Result 1). Differentiating the log-partition function, $A'(\beta) = \sum_j z_je^{\beta z_j}/\sum_j e^{\beta z_j} = \mathbb E_{q_\beta}[z]$ and $A''(\beta) = \mathbb E_{q_\beta}[z^2] - \mathbb E_{q_\beta}[z]^2 = \mathbb V_{q_\beta}[z]$. The score of the case is $A(\beta) - \beta z_y$; averaging gives $L'$ and $L''$. A variance is non-negative and is zero only if all $z_j$ are equal. A convex function has its minimum where the derivative vanishes, which is the stated equation. As $\beta \to \infty$, $\mathbb E_{q_\beta}[z] \to \max_j z_j$, so $L'(\infty) = \frac1n\sum_i(\max_j z_{ij} - z_{iy_i})$, positive exactly when some case is misclassified; together with $L'(0) < 0$ and monotonicity of $L'$ this gives one root in $(0, \infty)$. For $K = 2$ with logits $(0, z)$: $\mathbb E_{q_\beta}[z] = zq$ and $z_y = zy$. $\qquad\blacksquare$

**What it means.**

- **Newton's method** in $\beta$, $\beta \leftarrow \beta - L'/L''$, converges in a handful of steps. The binary problem is a logistic regression of $y$ on $z$ without intercept.
- The order of the logits is unchanged, so the predicted class and the accuracy are unchanged. $T > 1$ moves every forecast towards the uniform distribution and raises its entropy.
- If every calibration case is classified correctly the likelihood has no maximum: $\hat\beta \to \infty$.
- **One parameter satisfies one equation.** $\sum_i z_i(y_i - q_i) = 0$ says that the residuals are uncorrelated with the log-odds. It does not say $\sum_i(y_i - q_i) = 0$, and it does not say $\mu(q) = q$. Temperature scaling calibrates a classifier exactly if and only if the true conditional distribution lies in the family, that is if the true logits are the classifier's divided by a constant. Otherwise, as $n \to \infty$, $\hat\beta$ tends to the member closest to the truth in Kullback–Leibler divergence: the pseudo-true value of Week 1.9, with a calibration error that no amount of calibration data removes.
- The regression analogue is a scale factor for the predictive standard deviation, $\mathcal N(m, s^2\sigma^2)$: the likelihood equation is $\hat s^2 = \frac1n\sum_i(y_i - m_i)^2/\sigma_i^2$.

> **Why?** Temperature scaling is fitted by minimising the logarithmic score on the calibration set. The quantity reported afterwards is the ECE. Why is $T$ not chosen to minimise the ECE directly?

## 5. More flexible maps: Platt scaling and isotonic regression

A recalibration map $g$ turns the score into a probability. Three families form a ladder.

| Map | Parameters | Equations its fit satisfies on the calibration set |
|---|---|---|
| Temperature, $\mathrm{sigmoid}(z/T)$ | 1 | $\sum_i z_i(y_i - q_i) = 0$ |
| Platt, $\mathrm{sigmoid}(az + c)$ | 2 | the same, and $\sum_i(y_i - q_i) = 0$ |
| Isotonic, any non-decreasing $g$ | one per block | $\sum_{i \in \text{block}}(y_i - q_i) = 0$ for every block |

**Isotonic regression** minimises $\sum_i w_i(y_i - g_i)^2$ over $g_1 \le \dots \le g_n$, the cases being ordered by score. The **pool-adjacent-violators** algorithm solves it: whenever a block mean is smaller than the one before it, the two blocks are replaced by their weighted mean.

**Claim (the pooling step).** If $y_1 > y_2$, the minimiser of $w_1(y_1 - g_1)^2 + w_2(y_2 - g_2)^2$ subject to $g_1 \le g_2$ is $g_1 = g_2 = (w_1y_1 + w_2y_2)/(w_1 + w_2)$.

*Derivation.* The unconstrained minimiser $(y_1, y_2)$ violates the constraint, and the objective is convex, so the constrained minimum lies on the boundary $g_1 = g_2 = g$. There the objective is $w_1(y_1 - g)^2 + w_2(y_2 - g)^2$, minimal at the weighted mean. $\qquad\blacksquare$

Three consequences. On every block the fitted value is the block's observed frequency, so the fit is **calibrated on its own data**: its ECE on the calibration set is exactly zero for every binning, which therefore measures nothing. The first and last blocks usually have frequency 0 and 1, so new cases beyond them are declared certain and the logarithmic score of the recalibrated forecast can be infinite. And the fit has as many parameters as blocks: no bias floor, but a variance that makes it the worst of the three on small calibration sets. All three maps are monotone: none changes the ranking of the cases, and none can add resolution (section 2).

## 6. Checks for regression: PIT, spread against skill, ranks

**PIT and quantile recalibration.** If the PIT values of a calibration set have empirical distribution $R$ instead of the uniform one, the recalibrated distribution function is $R(F(y))$, and its quantile at level $p$ is the original quantile at level $R^{-1}(p)$ (Kuleshov, Fenner & Ermon). This makes the PIT values of the calibration set uniform by construction. A scale factor is the one-parameter version: it corrects the second moment of the standardised errors and nothing else.

**Spread against skill.** Group the cases by predicted standard deviation and compare, in each group, the root mean predicted variance with the root mean squared error. Calibration of the second moment *conditional on the spread* requires the two to agree in every group. A forecaster with one constant spread that is correct on average has a nearly flat PIT histogram and close to nominal coverage, and fails this check wherever the error varies.

**Ranks.** For an ensemble of $M$ members the rank of the outcome is the number of members below it.

**Claim.** If the outcome and the members are exchangeable and continuous, the rank is uniform on $\{0, \dots, M\}$; the outcome lies outside the ensemble with probability $2/(M + 1)$. If the members are independent draws with variance $\sigma^2$ and the outcome is one more, then $\mathbb E(Y - \bar X)^2 = \sigma^2(1 + 1/M)$.

*Derivation.* Under exchangeability each of the $M + 1$ values is equally likely to occupy each position in the sorted order. For the second part, $Y$ and $\bar X$ are independent with the same mean, so the variance of the difference is $\sigma^2 + \sigma^2/M$. $\qquad\blacksquare$

The rank histogram is the PIT histogram of an ensemble: U-shaped if the ensemble is too narrow, humped if too wide, sloped if biased. An ensemble of *mean predictions* is exchangeable with other mean predictions, not with outcomes; its spread is parameter uncertainty (Week 1.11, section 7), and ranking outcomes among its members tests a claim it never made.

## 7. Where recalibration stops

Recalibration fits a function of the forecast alone. It can repair errors that are functions of the forecast: overconfidence, a wrong scale. It cannot repair an error that depends on something else. In the lab, a regressor trained on a simulation is used in the field, where an error proportional to the brightness was left out. One scale factor restores the coverage of the 90 % interval and leaves the spread 26 % too large for the darkest tenth of the pixels and 12 % too small for the brightest. That is a defect of the variance model, and the remedy is a modelling step. Calibration within groups is the subject of Week 2.9.

## 8. Worked example: two bands and naive Bayes

Shaded ($y = 1$, prior probability $\pi$) against sunlit pixels from the log radiances in two bands. Within a class the features have variance $\sigma^2 = 0.40$ and correlation $\rho = 0.9$; shade lowers both means by $\delta = 1.2$ (teaching model, as in the lab).

1. *Truth.* For Gaussian classes with a common covariance $\Sigma$, the log-odds are $z^\ast = b + (\mathbf m_1 - \mathbf m_0)^\top\Sigma^{-1}(\mathbf x - \bar{\mathbf m})$ with $b = \log\frac{\pi}{1 - \pi}$. Here $\mathbf m_1 - \mathbf m_0 = -\delta\mathbf 1$ and $\Sigma^{-1}\mathbf 1 = \mathbf 1/\big(\sigma^2(1 + \rho)\big)$.
2. *Naive Bayes* replaces $\Sigma$ by its diagonal: $z = b - (\delta/\sigma^2)\,\mathbf 1^\top(\mathbf x - \bar{\mathbf m})$. Hence $z - b = (1 + \rho)(z^\ast - b)$: the evidence is counted $1.9$ times, the prior once.
3. *The true map* is $z^\ast = z/1.9 + b\,\rho/(1 + \rho)$. With $\pi = 0.3$: $b = -0.847$, slope $0.526$, intercept $-0.401$. A forecast of 0.95 means 0.76; a forecast of 0.02 means 0.08; the forecast is right only at $p = 0.30$.
4. *Size.* The evidence $z^\ast - b$ is $\mathcal N(\pm d'^2/2, d'^2)$ in the two classes with $d'^2 = 2\delta^2/(\sigma^2(1 + \rho)) = 3.79$. Integrating: $\mathrm{CE}_1 = 0.069$, $\mathrm{CE}_2 = 0.095$, mean forecast 0.322 against 0.300. Accuracy 0.851 against the best possible 0.856. Brier score $0.112 = 0.103 + 0.095^2$: refinement plus squared calibration error.
5. *Temperature.* If $\pi = \tfrac12$, then $b = 0$, the truth is $z/1.9$ and $T = 1 + \rho$ calibrates exactly. If $\pi = 0.3$ the family misses the intercept: the pseudo-true value is $T = 1.82$, after which $\mathrm{CE}_1 = 0.041$ and the mean forecast is 0.341, further from 0.300 than before. Platt scaling contains the true map.
6. *Measuring it.* With 1000 test pixels and 15 equal-mass bins, a calibrated forecaster on this scene ($\bar\sigma = 0.29$) has expected ECE $\sqrt{30/(1000\pi)} \times 0.29 = 0.028$: two fifths of the error of the uncorrected classifier, and two thirds of what remains after temperature scaling.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| T1, calibration set from the population of use | The map is fitted to the wrong population: another shade fraction, sun angle or sensor moves the intercept (Weeks 1.8, 2.12) |
| T1, independent cases | Neighbouring pixels share errors: the effective $n$ is smaller, the ECE bias larger than claim 3 and binomial intervals too narrow (Week 2.2) |
| The family contains the true map | A bias floor that more calibration data does not remove (sections 4 and 8) |
| Enough calibration cases for the map | Isotonic regression overfits and issues probabilities of 0 and 1 |
| E3, several cases per bin | The ECE is dominated by its sampling bias; the debiased square cannot be formed |
| The error depends on the forecast only | Marginal calibration with conditional errors (section 7, Week 2.9) |
| The reference is exact | The "outcomes" carry their own error, which is counted as miscalibration (Week 2.14) |

## 10. Common misconceptions

1. *"An ECE of 0.02 means the model is nearly calibrated."* A perfectly calibrated model scores about that much on 2000 cases with 15 bins.
2. *"The model with the lower ECE has the better probabilities."* The base rate has calibration error zero. The ECE is not a proper score and says nothing about resolution.
3. *"Temperature scaling calibrates a classifier."* It satisfies one moment condition. It shrinks towards the uniform distribution, which is the wrong centre when classes are unbalanced.
4. *"The recalibrated model has zero ECE on the calibration set, so it worked."* For isotonic regression this is an identity.
5. *"A flat PIT histogram validates the per-pixel uncertainties."* It validates their average.
6. *"The spread of an ensemble is its uncertainty."* Of an ensemble of means, it is the uncertainty of the mean function.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Decomposition | Brier $= \mathrm{CE}_2^2 +$ refinement; maps of $P$ change only the first | — |
| ECE, binning | $\sum_b w_b\lvert\Delta_b\rvert \le \mathrm{CE}_1$ | Jensen |
| ECE, sampling | calibrated: $\mathbb E\,\widehat{\mathrm{ECE}} \approx \sqrt{2/(\pi n)}\sum_b\sqrt{w_b}\,\sigma_b \propto \sqrt{B/n}$ | E1–E3 |
| Debiased square | $\mathbb E\hat\Delta_b^2 = \Delta_b^2 + s_b^2/n_b$ | E1, E2, $n_b \ge 2$ |
| Temperature | convex in $\beta$; $\overline{z_y} = \overline{\mathbb E_{q_\beta}z}$; binary $\sum z_i(y_i - q_i) = 0$ | T1, T2 |
| Isotonic | block means; in-sample ECE $= 0$ | monotone truth |
| Ranks | uniform on $M + 1$ values; $\mathbb E(Y - \bar X)^2 = \sigma^2(1 + 1/M)$ | exchangeability |

- Confidence calibration, ECE and temperature scaling: Guo et al. (arXiv:1706.04599). The binning and estimation problems of the ECE: Nixon et al. (arXiv:1904.01685). Quantile recalibration in regression: Kuleshov, Fenner & Ermon (arXiv:1807.00263).
- The debiased squared estimator: Kumar, Liang & Ma, *Verified uncertainty calibration* (NeurIPS 2019). Consistency resampling: Bröcker & Smith, Weather and Forecasting 22 (2007).
- Calibration–refinement decomposition: Murphy, Journal of Applied Meteorology 12 (1973). Isotonic regression and pool-adjacent-violators: Barlow, Bartholomew, Bremner & Brunk, *Statistical Inference under Order Restrictions* (1972); its use for classifiers: Zadrozny & Elkan (KDD 2002). Platt scaling: Platt, in *Advances in Large Margin Classifiers* (1999).
- PIT, calibration and sharpness: Gneiting, Balabdaoui & Raftery, JRSS B 69 (2007). Rank histograms: Hamill, Monthly Weather Review 129 (2001). Spread and skill of ensembles: Fortin et al., Journal of Hydrometeorology 15 (2014).
- Numbers of this week: `tests/test_solutions.py` in this folder; the module `evaluation.py` and its tests `tests/test_evaluation.py`.
