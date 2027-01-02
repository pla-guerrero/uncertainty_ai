# Problems — Week 2.11

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.11`. Suggested time 1.5 h, of which 30 minutes for P2.

Throughout, $k = \lceil (n+1)(1-\alpha) \rceil$ and $S_{(k)}$ is the $k$-th smallest of the $n$ calibration scores.

---

## Section A — this week

### P1. Ranks and guarantees (completion)

Nineteen calibration scores $|F - \hat F|$, sorted:
0.02, 0.04, 0.05, 0.07, 0.09, 0.11, 0.12, 0.14, 0.15, 0.18, 0.19, 0.21, 0.24, 0.26, 0.29, 0.33, 0.38, 0.47, 0.62.

(a) Complete: for $\alpha = 0.1$, $k = \lceil \underline{\quad} \times \underline{\quad} \rceil = \underline{\quad}$ and $\hat q = \underline{\quad}$. For a prediction $\hat F = 1.40$ the interval is $[\underline{\quad}, \underline{\quad}]$.
(b) Complete: if the scores are exchangeable and distinct, the coverage is exactly $\underline{\quad}/\underline{\quad} = \underline{\quad}$. With one more calibration point, $n = 20$: $k = \underline{\quad}$ and the coverage is $\underline{\quad}/\underline{\quad} = \underline{\quad}$, below the upper bound $1 - \alpha + 1/(n+1) = \underline{\quad}$.
(c) Complete: for $\alpha = 0.05$, $k = \underline{\quad}$ and $\hat q = \underline{\quad}$. For $\alpha = 0.01$, $k = \underline{\quad}$ and the interval is $\underline{\quad}$. The smallest $n$ that gives a finite interval at $\alpha = 0.01$ is $\underline{\quad}$.

### P2. The lemma and the coverage of split conformal (goal and hint)

(a) State what it means for $S_1, \dots, S_{n+1}$ to be exchangeable. Prove that then $P(S_{n+1} \le S_{(k)}) \ge k/(n+1)$ for $k \le n$, with equality if the scores are almost surely distinct.
(b) Deduce that the split-conformal set $C(x) = \{y : s(x, y) \le \hat q\}$ satisfies $1 - \alpha \le P\big(Y_{n+1} \in C(X_{n+1})\big) < 1 - \alpha + 1/(n+1)$, and say which assumption each inequality needs.
(c) Over what is the probability in (b) taken? Name two things it is not conditional on.

*Hint.* Compare $S_{n+1}$ with the $k$-th smallest of all $n + 1$ scores, which is a symmetric function of them. Show first that this comparison is equivalent to the one you want; then count how many of the $n + 1$ scores can be at or below it.

### P3. One calibration set (bare)

The scores are independent with a continuous distribution function $G$.

(a) Show that the coverage given the calibration set is $G(S_{(k)})$, and derive its distribution.
(b) For $\alpha = 0.1$ give $k$, the mean and the standard deviation of that coverage for $n = 100$ and $n = 1000$. About how many calibration points make the standard deviation 0.005?
(c) After calibrating on $n = 1000$ you measure the coverage on $m = 2000$ test points. Give the standard deviation of the measured coverage over repetitions of the whole experiment, and compare with the binomial value for a fixed coverage of 0.90. You observe 0.885. How many standard deviations is that from the expectation, by either reckoning?
(d) For $n = 1000$: what is the probability that the calibration you happen to have covers less than 88 % of future points?

### P4. Marginal is not conditional (bare)

Half of all pixels are dark, with prediction error $\mathcal N(0, 1)$; half are bright, with error $\mathcal N(0, 3^2)$ (in units of your choice). Take $n$ large and $\alpha = 0.1$.

(a) With the score $|y - \hat\mu(x)|$, write the equation for $\hat q$, solve it numerically to two decimals, and give the coverage of each group.
(b) With the score $|y - \hat\mu(x)|/u(x)$, $u = 1$ for dark and $3$ for bright, give $\hat q$, the coverage of each group and the width of each group's interval.
(c) Compare the mean widths of (a) and (b). Which statement of the notes does the comparison illustrate?
(d) The analyst does not know the factor 3 and uses $u = 1$ and $2$. Without calculation: is the marginal coverage still 90 %? Is the coverage of each group?

### P5. Quantiles and sets (bare)

(a) Nine calibration points with raw quantile band $[\hat q_\text{lo}, \hat q_\text{hi}]$ and outcome $y$:
(0.8, 1.6; 1.10), (1.0, 2.0; 1.78), (0.5, 1.1; 0.68), (1.2, 2.2; 2.05), (0.9, 1.7; 1.02), (1.1, 1.9; 1.82), (0.6, 1.4; 0.65), (1.3, 2.3; 2.28), (0.7, 1.5; 1.60).
Compute the nine CQR scores. For a new input with raw band $[1.10, 1.90]$ give the CQR interval at $\alpha = 0.2$ and at $\alpha = 0.1$. What does the sign of $\hat q$ tell you in each case?
(b) A classifier gives a patch the probabilities (soil, stressed, healthy) = (0.05, 0.35, 0.60). The calibrated thresholds are $\hat q_\text{LAC} = 0.655$ and $\hat q_\text{APS} = 0.91$. Give the LAC set. Give the APS set for $U = 0.5$, and the probability over $U$ that "stressed" is left out.
(c) A second patch has probabilities (0.001, 0.004, 0.995). Give the LAC set and the probability that the APS set is empty. Why must a method with exact conditional coverage produce empty sets here?

### P6. Full conformal, by hand (bare)

Three observations without covariates, $y = 1, 2, 4$. The "model" is the mean of the data it is given, and the score of a point is its distance to that mean.

(a) For a candidate value $y$ of the fourth observation, write the four scores computed from the augmented sample.
(b) With $\alpha = 0.25$, find the full-conformal prediction set. What coverage does it guarantee, and what is its exact coverage for continuous exchangeable data?
(c) Where would the argument fail if the mean were computed from the first three observations only, and the first three scores from that mean? What does split conformal do about it?

---

## Section C — cumulative (unlabelled)

### C1.

A conformal interval at 90 %, calibrated on 100 pixels, is checked on 400 independent test pixels; 340 are covered. Give the exact 95 % interval for the coverage of this calibration. Is the result evidence that the conformal procedure is at fault?

### C2.

For $Y \sim \mathcal N(0, \sigma^2)$ and the interval $[-h, h]$, the expected interval score at level $\alpha$ is $2h + \dfrac{4\sigma}{\alpha}\Big[\varphi\big(\tfrac{h}{\sigma}\big) - \tfrac{h}{\sigma}\big(1 - \Phi\big(\tfrac{h}{\sigma}\big)\big)\Big]$. Evaluate it for the two constructions of P4, averaged over the two groups. Both have 90 % coverage. Which does the score prefer, and why is it entitled to?

### C3.

A patch of 16 pixels of the default scene is exposed for 1.5 ms (camera response $1.5 \times 10^5$ DN per unit radiance and second, gain 0.5 DN per electron, read noise 4 DN). Compute the standard uncertainty of each band radiance from shot and read noise, and of the retrieved $F$. A conformal calibration with this budget as normaliser returns $\hat q = 2.04$ at 90 %. If the excess over the Gaussian factor came from one independent effect missing from the budget, how large is it at this scene, and what scatter of the band depth would produce it?
