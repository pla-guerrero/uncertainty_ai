# Solutions — Week 2.11

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** In the size of the sets and in how the width is spread over $x$. A better model has smaller scores on the calibration set, so $\hat q$ is smaller and the sets are narrower at the same coverage. A worse model pays for its validity with width, up to the limit of sets so wide that they say nothing; the statement "90 %" is equally true of both. A better model of the *spread* (a budget that follows the noise, quantile regressors close to the true quantiles, calibrated class probabilities) makes the score closer to a pivot, and then the coverage is near 90 % within groups of $x$ as well, which the guarantee does not promise. The model also shows in the value of $\hat q$ itself: a coverage factor of 2.0 where 1.645 was expected is a measurement of what the model left out. Validity comes from the calibration data; informativeness comes from the model.

**Section 6.** Shown: the coverage of the intervals built from *this* calibration set is below 0.90. The exact interval for 1770 of 2000 is $[0.870, 0.899]$, and it is a correct statement about one number, $G(\hat q)$. Not shown: that the conformal procedure failed. Its guarantee is the average of $G(\hat q)$ over calibration sets, $901/1001$, and the individual values scatter as $\text{Beta}(901, 100)$ with standard deviation 0.0095. Adding the binomial scatter of 2000 test points, the measured coverage has standard deviation 0.0116, and 0.885 is 1.3 standard deviations below expectation: a result at least this low occurs with probability 0.10. The colleague tested the hypothesis "this calibration has coverage 0.90", which is false for almost every calibration and was never claimed. If a statement about the calibration at hand is needed, use the rank $k' = 916$, which gives coverage of at least 0.90 for 95 % of calibration sets.

---

## P1

(a) $k = \lceil 20 \times 0.9 \rceil = 18$ and $\hat q = 0.47$. Interval $[0.93, 1.87]$.

(b) $18/20 = 0.90$ exactly. With $n = 20$: $k = \lceil 18.9 \rceil = 19$, coverage $19/21 = 0.905$, below the bound $0.9 + 1/21 = 0.948$.

(c) $\alpha = 0.05$: $k = \lceil 19 \rceil = 19$, $\hat q = 0.62$, the largest score. $\alpha = 0.01$: $k = \lceil 19.8 \rceil = 20 > 19$, and the interval is the whole line. A finite interval needs $n + 1 \ge 1/\alpha = 100$: $n = 99$.

## P2

(a) Exchangeable: the joint distribution of $(S_{\sigma(1)}, \dots, S_{\sigma(n+1)})$ is the same for every permutation $\sigma$.

Let $T_{(k)}$ be the $k$-th smallest of all $n + 1$ scores.

*The two comparisons agree.* If $S_{n+1} > S_{(k)}$: the $k$ scores $S_{(1)}, \dots, S_{(k)}$ are all strictly below $S_{n+1}$, so the $k$ smallest of the $n + 1$ are the $k$ smallest of the first $n$, and $T_{(k)} = S_{(k)} < S_{n+1}$. If $S_{n+1} \le S_{(k)}$: the $n - k + 1$ scores $S_{(k)}, \dots, S_{(n)}$ are not below $S_{n+1}$, so at most $k - 1$ of the first $n$ are strictly below it; $S_{n+1}$ is therefore among the $k$ smallest of all, $S_{n+1} \le T_{(k)}$. Hence $\{S_{n+1} \le S_{(k)}\} = \{S_{n+1} \le T_{(k)}\}$.

*Symmetry.* $T_{(k)}$ is unchanged by any permutation of the scores, and so is their joint distribution. Exchanging $S_i$ and $S_{n+1}$ therefore gives $P(S_i \le T_{(k)}) = P(S_{n+1} \le T_{(k)}) = p$ for all $i$.

*Counting.* The scores at or below $T_{(k)}$ number at least $k$ (the $k$ smallest), and exactly $k$ if all are distinct. So $\sum_{i=1}^{n+1}\mathbf 1\{S_i \le T_{(k)}\} \ge k$, and taking expectations, $(n+1)\,p \ge k$, with equality when ties have probability zero.

(b) $Y_{n+1} \in C(X_{n+1})$ if and only if $s(X_{n+1}, Y_{n+1}) \le \hat q$, that is $S_{n+1} \le \hat q$. If $k > n$, $\hat q = \infty$ and the coverage is 1. Otherwise $\hat q = S_{(k)}$. The score function is fixed (it does not depend on the calibration or test points) and those points are exchangeable, so the scores are exchangeable and (a) gives coverage $\ge k/(n+1) \ge (n+1)(1-\alpha)/(n+1) = 1 - \alpha$. This lower bound needs exchangeability and the fixed score only. If in addition the scores are almost surely distinct and $k \le n$, the coverage equals $k/(n+1)$, and since $\lceil t \rceil < t + 1$, it is below $\big((n+1)(1-\alpha) + 1\big)/(n+1) = 1 - \alpha + 1/(n+1)$. The upper bound needs distinct scores.

(c) Over the joint draw of the $n$ calibration points and the test point (given the training data). It is not conditional on the test input $x$, and not conditional on the calibration set.

## P3

(a) Given the calibration set, $\hat q = S_{(k)}$ is fixed and $S_{n+1}$ is independent of it, so the coverage is $P(S_{n+1} \le \hat q \mid \hat q) = G(\hat q)$. $U_i = G(S_i)$ are independent and uniform on $(0, 1)$, and $G$ preserves order, so $G(S_{(k)}) = U_{(k)}$. The probability that $U_{(k)}$ lies in $[u, u + du]$: choose which variable lies there ($n$ ways), which $k - 1$ of the remaining $n - 1$ lie below ($\binom{n-1}{k-1}$ ways), with probability $u^{k-1}(1-u)^{n-k}\,du$. The density $\dfrac{n!}{(k-1)!\,(n-k)!}\,u^{k-1}(1-u)^{n-k}$ is that of $\text{Beta}(k, n + 1 - k)$.

(b) $n = 100$: $k = \lceil 90.9 \rceil = 91$, $\text{Beta}(91, 10)$, mean $91/101 = 0.9010$, standard deviation $\sqrt{91 \times 10/(101^2 \times 102)} = 0.0296$. $n = 1000$: $k = 901$, $\text{Beta}(901, 100)$, mean 0.9001, standard deviation 0.0095. For 0.005: $\alpha(1-\alpha)/(n+2) = 0.005^2$ gives $n \approx 3600$.

(c) Variance $\approx 0.09\,(1/2000 + 1/1002)$: standard deviation 0.0116, against 0.0067 for the binomial alone. The calibration's own scatter is the larger part. The observation 0.885 is $(0.885 - 0.9001)/0.0116 = -1.3$ standard deviations from the expectation; by the binomial reckoning it would be $(0.885 - 0.90)/0.0067 = -2.2$.

(d) $P\big(\text{Beta}(901, 100) < 0.88\big) = 0.021$.

## P4

(a) For large $n$, $\hat q$ is the 0.9 quantile of $|e|$ in the mixed population: $\tfrac12\big(2\Phi(q) - 1\big) + \tfrac12\big(2\Phi(q/3) - 1\big) = 0.9$, or $\Phi(q) + \Phi(q/3) = 1.9$. Solution $\hat q = 3.85$. Coverage of the dark group $2\Phi(3.85) - 1 = 0.9999$, of the bright group $2\Phi(1.28) - 1 = 0.80$.

(b) The normalised error is $\mathcal N(0, 1)$ in both groups, so $\hat q = 1.645$ and each group is covered with probability 0.90. Widths $2 \times 1.645 = 3.29$ and $2 \times 1.645 \times 3 = 9.87$.

(c) Mean width 7.69 for (a), 6.58 for (b): the normalised score is conditionally correct *and* 14 % narrower on average. Marginal coverage is the same for both and cannot tell them apart; the choice of score decides how the width is allocated, and a score that is a pivot allocates it where the noise is.

(d) The marginal coverage is still at least 90 %: any positive $u$ gives a valid score. The groups are not covered equally: the normalised errors have standard deviations 1 and 1.5, $\hat q = 2.09$, and the coverages are 0.963 and 0.837. A normaliser that is partly right helps partly.

## P5

(a) Scores $\max\{\hat q_\text{lo} - y,\ y - \hat q_\text{hi}\}$: $-0.30, -0.22, -0.18, -0.15, -0.12, -0.08, -0.05, -0.02, 0.10$ (already in increasing order). $\alpha = 0.2$: $k = \lceil 8 \rceil = 8$, $\hat q = -0.02$, interval $[1.12, 1.88]$. $\alpha = 0.1$: $k = 9$, $\hat q = 0.10$, interval $[1.00, 2.00]$. The raw band contained 8 of the 9 outcomes. For 80 % that is more than needed and the band is trimmed by 0.02 on each side; for 90 % with nine points the band must include even the worst miss, and is widened by 0.10.

(b) LAC keeps labels with $\hat\pi \ge 1 - 0.655 = 0.345$: {stressed, healthy}. APS with $U = 0.5$: healthy $0 + 0.5 \times 0.60 = 0.30$; stressed $0.60 + 0.5 \times 0.35 = 0.775$; soil $0.95 + 0.5 \times 0.05 = 0.975$. Scores at most 0.91: {healthy, stressed}. "Stressed" is left out when $0.60 + 0.35\,U > 0.91$, $U > 0.886$: probability 0.114.

(c) LAC: {healthy}. APS: "healthy" is included when $0.995\,U \le 0.91$; the other labels have scores of at least 0.995 and are never included. The set is empty with probability $1 - 0.91/0.995 = 0.085$. A set that always contained the top label would cover this patch with probability 0.995. Coverage of 0.91 at this $x$ means missing the true label 9 % of the time, and the only label whose removal achieves that is the top one.

## P6

(a) Mean of the augmented sample: $(7 + y)/4$. Scores: $|1 - (7+y)/4| = |y + 3|/4$, $|2 - (7+y)/4| = |y - 1|/4$, $|4 - (7+y)/4| = |9 - y|/4$, and for the candidate $|y - (7+y)/4| = |3y - 7|/4$.

(b) $k = \lceil 4 \times 0.75 \rceil = 3$: $y$ is in the set if its score is at most the third smallest, that is the largest, of the other three: $|3y - 7| \le \max\{|y + 3|, |y - 1|, |9 - y|\}$. For $y \ge 3$ the maximum is $y + 3$ and $3y - 7 \le y + 3$ gives $y \le 5$. For $y < 7/3$ the maximum is $9 - y$ and $7 - 3y \le 9 - y$ gives $y \ge -1$. Between $7/3$ and 3 the condition holds. The set is $[-1, 5]$. It guarantees coverage of at least 0.75, and exactly 0.75 for continuous exchangeable data: the candidate is excluded exactly when its score is the strict largest of four, which has probability $1/4$.

(c) The first three scores would be in-sample residuals of a mean that used them, and the fourth an out-of-sample residual of a mean that did not use it. Permuting the four observations no longer permutes the four scores, so they are not exchangeable and the lemma does not apply; the fourth score tends to be the largest. Full conformal restores the symmetry by letting the candidate take part in the fit. Split conformal restores it the other way: none of the scored points takes part in the fit.

---

## C1

Clopper–Pearson for 340 of 400: $[0.811, 0.884]$. It excludes 0.90: the coverage of this calibration is, with 95 % confidence, below 0.90. That is not evidence against the procedure. With $n = 100$ the coverage of one calibration is $\text{Beta}(91, 10)$, $0.901 \pm 0.030$, and the measured coverage on 400 points has standard deviation $\sqrt{0.09\,(1/400 + 1/102)} = 0.033$, against 0.015 for the binomial alone. The observed 0.85 is 1.5 standard deviations low; a count of 340 or fewer has probability 0.078. The remedy for a calibration that may be this far off is more calibration points, or the rank $k'$, not another method. (The 400 pixels were taken as independent; pixels of one frame are not, and the design effect of Week 1.2 would widen the interval further.)

## C2

Constant half-width 3.85: dark group $7.69 + 0.00$, bright group $7.69 + 5.68 = 13.37$; mean 10.53. Normalised, $h = 1.645\,\sigma$: the formula reduces to $(4/\alpha)\,\varphi(1.645)\,\sigma = 4.125\,\sigma$, so 4.13 and 12.38; mean 8.25, lower by 22 %. The interval score is proper for the pair of quantiles at levels $\alpha/2$ and $1 - \alpha/2$: its expectation is smallest when the bounds are the true conditional quantiles, which the normalised construction delivers in each group and the constant width in neither. Equal marginal coverage left this difference invisible; the score does not.

## C3

225 DN per unit radiance. Signals above dark: $225 \times 62.62 = 14\,088$ DN and $225 \times 154.29 = 34\,715$ DN. Variance per pixel $0.5 \times 14\,088 + 16 = 7060$ and $0.5 \times 34\,715 + 16 = 17\,373$ DN$^2$; for the mean of 16 pixels the standard deviations are 21.0 and 33.0 DN, that is $u(L_\text{in}) = 0.0934$ and $u(L_\text{out}) = 0.1465$. Then $u_F = \sqrt{0.0934^2 + 0.4^2 \times 0.1465^2}/0.6 = 0.184$, 12 % of $F$.

$\hat q/1.645 = 1.24$. If the total error is Gaussian with standard deviation $1.24\,u_F$, the missing independent term is $u_F\sqrt{1.24^2 - 1} = 0.135$. With $|\partial F/\partial d| = 254.6$ this is a scatter of $d$ of 0.00053, or 0.13 % of $d$: just inside the tolerance of 0.147 % from Week 1.7, and enough to raise the coverage factor by a quarter. Three cautions. $\hat q$ is an average over the calibration population, and the band-depth term grows with brightness, so the figure is an equivalent at this scene, not a measurement. The attribution to one effect is a hypothesis; conformal calibration says that something is missing, not what. And the Gaussian factor is itself an assumption.
