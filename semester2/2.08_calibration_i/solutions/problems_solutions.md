# Solutions — Week 2.8

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The two values do not carry the same bias, so they cannot be subtracted or divided. Before recalibration the gaps of the bins are several standard errors wide, the sampling bias is negligible and 0.065 is close to the true error. After recalibration the gaps are of the size of their noise, and the estimator is at its most biased. A perfectly calibrated forecaster has expected ECE $\sqrt{2B/(\pi n)}\,\bar\sigma = 0.069\,\bar\sigma$ with 15 equal-mass bins and 2000 cases: 0.020 for $\bar\sigma = 0.29$ (the scene of section 8), 0.027 for forecasts uniform on $(0, 1)$. An observed 0.020 is what a calibrated model produces. The data are compatible with all of the miscalibration having been removed; they do not measure "one third left". What is needed is the reference distribution (resample outcomes from the recalibrated forecasts and recompute), a debiased estimate, or a much larger test set.

**Section 4.** Four reasons. (1) The logarithmic score is smooth and convex in $\beta$, with one minimum found by Newton's method. The binned ECE as a function of $T$ contains absolute values and, for bins of equal width, cases that jump between bins: it is neither smooth nor convex, and can have several minima. (2) The logarithmic score is proper. Its sample mean is an unbiased estimate of an expected score whose minimiser is a defined target, the member of the family closest to the truth in Kullback–Leibler divergence. The ECE estimate is biased by an amount that depends on $B$, $n$ and the sharpness of the forecasts, so its minimiser depends on those choices. (3) The likelihood uses the outcome of every case; the ECE uses bin averages and is the noisier criterion for the same data. (4) As a general principle, calibration error is not a score: it is zero for the forecaster who reports the base rate. Within temperature scaling the ranking is fixed and this cannot happen, but a criterion that fails for richer families is a poor habit.

---

## P1

(a) $+0.03, -0.03, +0.06, -0.06$; $\widehat{\mathrm{ECE}} = \tfrac14(0.03 + 0.03 + 0.06 + 0.06) = 0.045$.

(b) $\lvert 0.475 - 0.475\rvert = 0$. With one bin the positive and negative gaps are averaged before the absolute value is taken and cancel exactly: the classifier is calibrated in the large. The binning bias is downwards and here removes everything.

(c) $0.030, 0.046, 0.049, 0.030$, sum $0.155$; expected ECE $0.798 \times \tfrac14 \times 0.155 = 0.031$.

(d) Mean squared gap $\tfrac14(0.0009 + 0.0009 + 0.0036 + 0.0036) = 0.00225$; mean variance $\tfrac14(0.0009 + 0.0021 + 0.0024 + 0.0009) = 0.001575$; debiased square $0.000675$, root $0.026$, against a plug-in root of $\sqrt{0.00225} = 0.047$. (The variances in (c) assume calibration. With the observed frequencies in their place, $\bar y_b(1 - \bar y_b)/n_b$, the mean variance is $0.00167$ and the root $0.024$: the conclusion does not depend on the choice.)

(e) Very little: the gaps are 1.0, 0.65, 1.2 and 2.0 standard errors, and the observed 0.045 is one and a half times what a calibrated classifier would show (0.031); if there is a calibration error, the debiased estimate puts it nearer 0.03 than 0.05.

## P2

(a) Given the bin counts (assumption E2: fixed edges), the gap $\hat\Delta_b$ is the mean of $n_b$ independent terms $Y_i - P_i$ (E1). For a calibrated forecaster $\mathbb E[Y - P \mid P] = 0$, so the mean is zero, and $\mathbb V[Y - P \mid I_b] = \mathbb E[\mathbb V(Y \mid P) \mid I_b] + \mathbb V[\mathbb E(Y - P \mid P) \mid I_b] = \mathbb E[P(1 - P) \mid I_b] = \sigma_b^2$. By the central limit theorem (E3) $\hat\Delta_b \approx \mathcal N(0, \sigma_b^2/n_b)$, hence $\mathbb E\lvert\hat\Delta_b\rvert = \sqrt{2/\pi}\,\sigma_b/\sqrt{n_b}$. Then

$$\mathbb E\,\widehat{\mathrm{ECE}} = \sum_b\frac{n_b}{n}\sqrt{\frac2\pi}\frac{\sigma_b}{\sqrt{n_b}} = \sqrt{\frac2\pi}\,\frac1n\sum_b\sqrt{n_b}\,\sigma_b \approx \sqrt{\frac{2}{\pi n}}\sum_b\sqrt{w_b}\,\sigma_b ,$$

using $n_b \approx nw_b$.

(b) $w_b = 1/B$ gives $\sqrt{2/(\pi n)}\cdot\sqrt B\cdot\frac1B\sum_b\sigma_b$. In a narrow bin $\sigma_b \approx \sqrt{p_b(1 - p_b)}$, so the average tends to $\int_0^1\sqrt{p(1 - p)}\,dp = \pi/8$, and $\sqrt{2B/(\pi n)}\cdot\pi/8 = \sqrt{\pi B/(32n)}$. For $B = 15$, $n = 1000$: $0.038$. Below 0.01 requires $n > \pi B/(32 \times 10^{-4}) = 14\,726$.

(c) With $a = \Delta/\tau$ and $u = (x - \Delta)/\tau$: $\mathbb E\lvert X\rvert = \tau\int\lvert u + a\rvert\phi(u)\,du = \tau\big[\int_{-a}^{\infty}(u + a)\phi\,du - \int_{-\infty}^{-a}(u + a)\phi\,du\big]$. The four pieces are $\phi(a)$, $a(1 - \Phi(-a))$, $\phi(a)$ and $-a\Phi(-a)$, so $\mathbb E\lvert X\rvert = \tau\big[2\phi(a) + a(1 - 2\Phi(-a))\big]$, and $2\phi(a) = \sqrt{2/\pi}\,e^{-a^2/2}$. Bias: $0.798\,\tau$ at $\Delta = 0$; $0.167\,\tau$ at $\Delta = \tau$; $0.017\,\tau$ at $\Delta = 2\tau$. It falls off so fast that only bins whose gap is within about one standard error of zero contribute.

(d) Given the counts, $\mathbb E\hat\Delta_b^2 = \Delta_b^2 + s_b^2/n_b$. Weighting by $n_b/n$ and summing, the excess over $\sum_b\frac{n_b}{n}\Delta_b^2$ is $\sum_b\frac{n_b}{n}\cdot\frac{s_b^2}{n_b} = \frac1n\sum_b s_b^2$. For the calibrated uniform forecaster $s_b^2 = \sigma_b^2$ and $\sum_b\sigma_b^2 = B\int_0^1p(1 - p)\,dp = B/6$: bias $B/(6n) = 0.0025$ for $B = 15$, $n = 1000$. The plug-in root is then about $0.05$ for a forecaster whose true error is zero. Unlike the absolute value, this bias is the same whatever $\Delta_b$ is, which is why it can be subtracted.

## P3

(a) The score of one case is $A(\beta) - \beta z_y$ with $A(\beta) = \log\sum_j e^{\beta z_j}$. $A'(\beta) = \sum_j z_je^{\beta z_j}/\sum_j e^{\beta z_j} = \mathbb E_{q_\beta}[z]$; differentiating again, $A''(\beta) = \mathbb E_{q_\beta}[z^2] - \mathbb E_{q_\beta}[z]^2 = \mathbb V_{q_\beta}[z] \ge 0$. Averaging over cases, $L' = \frac1n\sum_i(\mathbb E_{q_\beta}[z \mid \mathbf z_i] - z_{iy_i})$ and $L'' = \frac1n\sum_i\mathbb V_{q_\beta}[z \mid \mathbf z_i] \ge 0$: convex. At the optimum $L' = 0$: the mean logit of the observed classes equals the mean of the expected logit under the rescaled forecasts.

(b) Logits $(0, z)$, $q = \mathrm{sigmoid}(\beta z)$: $\mathbb E_q[z] = zq$, $z_y = zy$, $\mathbb V_q[z] = z^2q(1 - q)$. So $L' = \frac1n\sum_i z_i(q_i - y_i)$, $L'' = \frac1n\sum_i z_i^2q_i(1 - q_i)$, and the likelihood equation is $\sum_i z_i(y_i - q_i) = 0$.

(c) For the cases with $z = +2$: $q = \mathrm{sigmoid}(2\beta)$ and the mean of $y$ is 0.75, contributing $2\,(0.75 - \mathrm{sigmoid}(2\beta))$ each. For $z = -2$: $q = 1 - \mathrm{sigmoid}(2\beta)$ and the mean of $y$ is 0.25, contributing $-2\,(0.25 - 1 + \mathrm{sigmoid}(2\beta))$, the same. Hence $\mathrm{sigmoid}(2\hat\beta) = 0.75$, $2\hat\beta = \log 3$, $\hat T = 2/\log 3 = 1.82$. The classifier claimed a confidence of $\mathrm{sigmoid}(2) = 0.88$; the rescaled confidence is 0.75, the accuracy. With a single confidence level the one equation is enough and temperature scaling calibrates exactly.

(d) All correct: $z_{iy_i}$ is the largest logit of every case, so $L' < 0$ for every $\beta$ and the score decreases without bound in $\beta$: $\hat\beta \to \infty$, $T \to 0$, forecasts of 0 and 1. The calibration set contains no evidence of any error, and maximum likelihood takes that literally. Half correct: $\mathrm{sigmoid}(2\hat\beta) = 0.5$, $\hat\beta = 0$, $T = \infty$: every forecast becomes $\tfrac12$, which for such a classifier is the right answer. Below one half the optimum would be at $\beta < 0$, outside the family.

(e) For $\beta > 0$ the order of the logits is preserved, so the largest probability belongs to the same class. Accuracy, and any quantity that depends only on the ranking, is unchanged.

## P4

(a) For a common covariance the log-odds are $z^\ast = b + (\mathbf m_1 - \mathbf m_0)^\top\Sigma^{-1}(\mathbf x - \bar{\mathbf m})$, with $\bar{\mathbf m}$ the midpoint of the class means. Here $\mathbf m_1 - \mathbf m_0 = -\delta\mathbf 1$ and $\Sigma\mathbf 1 = \sigma^2(1 + \rho)\mathbf 1$, so $z^\ast - b = -\delta\,\mathbf 1^\top(\mathbf x - \bar{\mathbf m})/\big(\sigma^2(1 + \rho)\big)$. Naive Bayes adds the log likelihood ratios of the features one by one, each $(m_{1k} - m_{0k})(x_k - \bar m_k)/\sigma^2$: $z - b = -\delta\,\mathbf 1^\top(\mathbf x - \bar{\mathbf m})/\sigma^2$. The ratio is $1 + \rho$.

(b) $\mathbf 1$ is an eigenvector of the equicorrelation matrix with eigenvalue $\sigma^2\big(1 + (K - 1)\rho\big)$, so $z - b = \big(1 + (K - 1)\rho\big)(z^\ast - b)$. For $K = 4$, $\rho = 0.9$: a factor of 3.7. Every added band that repeats the others makes the classifier more overconfident.

(c) $z^\ast = z/1.9 + b \times 0.9/1.9$ with $b = \log(0.3/0.7) = -0.847$: slope 0.526, intercept $-0.401$. Forecast 0.95: $z = 2.944$, $z^\ast = 1.148$, true probability 0.76. Forecast 0.02: $z = -3.892$, $z^\ast = -2.450$, true probability 0.08. The forecast is right where $z = z^\ast$, that is at $z = b$: $p = 0.30$, the base rate.

(d) Every map $z/T$ sends $z = 0$ to a probability of $\tfrac12$. The truth at $z = 0$ is $\mathrm{sigmoid}\big(b\rho/(1 + \rho)\big) = \mathrm{sigmoid}(-0.401) = 0.40$. No $T$ can match it. The calibrating map is $\mathrm{sigmoid}(az + c)$ with $a = 1/(1 + \rho)$ and $c = b\rho/(1 + \rho)$: Platt scaling.

(e) $\mathrm{sigmoid}(b/T) = \mathrm{sigmoid}(-0.847/1.82) = \mathrm{sigmoid}(-0.466) = 0.39$ instead of 0.30. Pixels without evidence, which the raw classifier had right, are pulled towards $\tfrac12$. The mean forecast moves from 0.322 to 0.341, away from the base rate of 0.300. Temperature scaling shrinks towards the uniform distribution; the correct shrinkage is towards the prior.

## P5

(a) Blocks after each step: $\{0\}$; $\{0\},\{1\}$; the third value 0 violates and is pooled with the 1: $\{0\},\{1, 0\}$ with mean $\tfrac12$; the fourth value 0 violates again: $\{0\},\{1, 0, 0\}$ with mean $\tfrac13$; then $\{1\}$, $\{1\}$; the seventh value 0 is pooled with the block before it to $\{1, 0\}$ with mean $\tfrac12$, which violates against the $\{1\}$ before it: $\{1, 1, 0\}$ with mean $\tfrac23$; then $\{1\}$, $\{1\}$, which are equal and need no pooling. Fitted values: $0, \tfrac13, \tfrac13, \tfrac13, \tfrac23, \tfrac23, \tfrac23, 1, 1$.

(b) In each group of equal fitted value the observed frequency equals the fitted value: $0/1$, $1/3$, $2/3$, $2/2$. The fitted value of a block is the mean of its outcomes by construction, and any bin of the fitted values is a union of whole blocks, so the mean forecast of a bin equals its observed frequency. This holds for any data: the in-sample ECE of an isotonic fit is zero and carries no information.

(c) Below the lowest score: 0. Above the highest: 1. These certainties rest on one and on two pixels. A Beta(1, 1) prior on each block's frequency gives $(k + 1)/(n_b + 2)$: $\tfrac34$ for the last block and $\tfrac13$ for the first. Clipping to $[\epsilon, 1 - \epsilon]$ is the cruder alternative. Either keeps the logarithmic score finite.

(d) The objective is strictly convex and its unconstrained minimiser $(y_1, y_2)$ is infeasible because $y_1 > y_2$. The constrained minimiser therefore lies on the boundary of the feasible set, $g_1 = g_2 = g$. (If it were interior, it would be a local and hence the global minimiser of the unconstrained problem.) On the boundary the objective is $(y_1 - g)^2 + (y_2 - g)^2$, minimal at $g = (y_1 + y_2)/2$.

## P6

(a) The logarithmic score of case $i$ is $\log s + z_i^2/(2s^2)$ plus terms free of $s$. The derivative of the sum, $n/s - \sum_iz_i^2/s^3$, vanishes at $\hat s^2 = \frac1n\sum_iz_i^2$; the second derivative there is $2n/\hat s^2 > 0$. Here $\hat s = 1.39$.

(b) The interval has half-width $1.645\,\sigma$ and the error a standard deviation of $1.39\,\sigma$: coverage $2\Phi(1.645/1.39) - 1 = 2\Phi(1.18) - 1 = 0.76$.

(c) Darkest tenth: $2\Phi(1.645 \times 1.26) - 1 = 0.96$. Brightest tenth: $2\Phi(1.645 \times 0.88) - 1 = 0.85$. Over all pixels the coverage is close to 0.90, because $\hat s$ was chosen to make the average right. A nominal coverage on average is composed of intervals that are too wide where the scene is dark and too narrow where it is bright; the user of a bright pixel is told 90 % and gets 85 %.

(d) Exchangeable: each of the 20 positions is equally likely, so $2/20 = 0.10$. Otherwise, given the outcome $y$, each member lies above it with probability $1 - \Phi(sy)$ independently, so all 19 do with probability $(1 - \Phi(sy))^{19}$; by symmetry $\mathbb P(\text{outside}) = 2\int\phi(y)\,(1 - \Phi(sy))^{19}\,dy$. For $s = 1$ the substitution $u = \Phi(y)$ gives $2/20$. For $s = 1.39$ the members are narrower than the distribution of the outcome, which therefore falls outside more often: the integral is 0.21 numerically, as the lab found for the unscaled ensemble.

(e) $\mathbb E(Y - \bar X)^2 = \sigma^2(1 + 1/M)$, so the factor is $\sqrt{20/19} = 1.026$. It matters for small ensembles: $\sqrt{6/5} = 1.10$ for five members.

---

## C1

The forecast is 0.3 and the frequency of shade among the pixels given 0.3 is 0.3: calibration error zero. Brier score $0.3 \times 0.7 = 0.21$. Expected logarithmic score: the entropy $-0.3\log0.3 - 0.7\log0.7 = 0.611$ nats. The true posterior is also calibrated, with scores 0.103 and 0.330. The gap of the logarithmic scores, $0.611 - 0.330 = 0.281$ nats, is the mutual information between the two radiances and the class (Week 1.11: the score gap between two calibrated forecasters is the information one of them uses). The gap of the Brier scores, 0.107, is the variance of the true posterior: the resolution. The calibration error does not see any of this. It is not a proper score: it is minimised by many forecasters, including one who has not looked at the pixel.

## C2

At least one miss: $1 - 0.95^{15} = 0.54$. At least two: $1 - 0.95^{15} - 15 \times 0.05 \times 0.95^{14} = 0.17$. Two intervals missing the diagonal happens to a calibrated classifier about one time in six and is not evidence against it. For a 5 % error rate over the whole diagram, Bonferroni (Week 1.4) asks for intervals at level $1 - 0.05/15 = 99.67\,\%$.

## C3

$\delta F = \tfrac{A + B}{2}\varepsilon_d = 103.61 \times 0.003 = 0.311$. Total $\sqrt{0.30^2 + 0.311^2} = 0.432$, a factor of 1.44 over the simulated value. (The lab's fitted $\hat s = 1.39$ is an average over a scene in which the factor runs from 1.12 for a typical shaded pixel, $L_\text{out} \approx 47$, to 1.68 at $L_\text{out} = 250$.) For a factor of 1.05: $x = 0.30\sqrt{1.05^2 - 1} = 0.096$, that is $\varepsilon_d = 0.096/103.61 = 0.093\,\%$. The requirement of Week 1.6 for the *accuracy* of $F$ was $u_d \le 0.145\,\%$; at that value the factor would be 1.12. An uncertainty trained on a simulation stays honest to 5 % only if the effects missing from the simulation are smaller than what the accuracy requirement itself allows. Otherwise the missing effect has to enter the simulation, or the uncertainty has to be recalibrated on field data.
