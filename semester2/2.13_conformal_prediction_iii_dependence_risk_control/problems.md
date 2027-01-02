# Problems — Week 2.13

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.13`. Suggested time 1.5 h.

**Core set (fits the 1.5 h):** P1, P2 (30 min), P3, P4, P6, C1, C2. **Optional:** P5 and C3; they carry no points.

---

## Section A — this week

### P1. Choosing a mask by risk control (completion)

The loss of a tile is the fraction of its shaded pixels that the mask misses; it lies in $[0, 1]$ and falls with $\lambda$. On $n = 19$ calibration tiles the losses sum to:

| $\lambda$ | 0.4 | 0.5 | 0.6 | 0.7 | 1 |
|---|---|---|---|---|---|
| sum of the 19 losses | 2.6 | 1.7 | 1.0 | 0.5 | 0 |

(a) Complete: for $\alpha = 0.1$ conformal risk control accepts $\lambda$ if (sum $+\ \underline{\quad}$)$/\underline{\quad} \le 0.1$, that is if the sum is at most $\underline{\quad}$. Hence $\hat\lambda = \underline{\quad}$.
(b) Complete: the plug-in rule (mean loss at most 0.1) accepts a sum up to $\underline{\quad}$ and chooses $\underline{\quad}$.
(c) Complete: for $\alpha = 0.05$ and the same tiles the sum may be at most $\underline{\quad}$, so $\hat\lambda = \underline{\quad}$. The smallest $n$ for which a rule other than "flag everything" is possible at $\alpha = 0.05$ is $\underline{\quad}$.

### P2. The risk-control guarantee (goal and hint)

(a) State the rule $\hat\lambda$ and the five conditions on the losses, and prove that $\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$.
(b) For each condition, name the step that uses it.
(c) Show that for the loss $L_i(\lambda) = \mathbf 1\{S_i > \lambda\}$ the rule returns the conformal quantile $S_{(k)}$, $k = \lceil (n+1)(1-\alpha) \rceil$, if $k \le n$.

*Hint.* Introduce the setting $\hat\lambda'$ that would be chosen if the test case were known and included in the average. Compare it with $\hat\lambda$, then use that it treats all $n + 1$ cases alike.

### P3. How many observations? (bare)

Reference values exist for 12 plots of 400 pixels each. Within a plot the errors of the map are strongly correlated.

(a) One pixel is drawn at random in each plot. Give the rank $k$ for $\alpha = 0.1$ and the exact coverage for a random pixel of a new, exchangeable plot.
(b) All pixels are used, with mass $1/(13 \times 400)$ each and $1/13$ at infinity. Which order statistic of the 4800 scores is $\hat q$? Which one would pooling use?
(c) What is the smallest number of plots for a finite interval at 90 %, and at 95 %?
(d) The 12 plots come from three flights, four plots each. What can be promised at 90 % for a plot of a fourth flight, without assumptions on the distribution? How many flights are needed?

### P4. Certified settings (bare)

Mean losses on $n = 200$ independent tiles, $B = 1$, $\alpha = \delta = 0.1$:

| $\lambda$ | 1 | 0.9 | 0.8 | 0.7 | 0.6 |
|---|---|---|---|---|---|
| $\hat R_n(\lambda)$ | 0 | 0.005 | 0.020 | 0.030 | 0.050 |

(a) Compute Hoeffding's p-values. Which settings does Bonferroni certify, and which does the fixed sequence $1, 0.9, \dots$ certify?
(b) Prove that the fixed sequence certifies an unacceptable setting with probability at most $\delta$, and say why the order must not depend on these data.
(c) Which of the five settings does conformal risk control choose? State in one sentence each what the two results promise.
(d) What is the smallest $n$ at which Hoeffding's p-value can certify anything at a single setting?

### P5. A distribution from five residuals (bare, optional)

Signed residuals $-0.2, -0.1, -0.1, 0.1, 0.3$ (rounded to 0.1, hence the tie); constant $u$; prediction 1.5.

(a) Give $Q(y, \tau)$ at $y = 1.4$ and at $y = 1.5$, as functions of $\tau$.
(b) A new outcome is exchangeable with the five and equals 1.4. Over which interval is $Q$ uniform? Explain with the multiset of the six residuals why $Q$ is uniform on $(0, 1)$ overall.
(c) What can be said about $P(F > 2.5)$?

### P6. When a map helps (bare)

Target: the mean of $Y$. $n$ labelled plots, $N$ further plots with predictions $f$ only, all independent draws from one distribution.

(a) Derive the variance of $\hat\theta = \frac1N\sum f(\tilde X_i) + \frac1n\sum(Y_i - f(X_i))$ and the condition on $c = \mathrm{Cov}(Y, f)$ under which it beats the labelled mean.
(b) $\sigma_y = 0.40$, $\sigma_f = 0.50$, $\rho = 0.8$, $n = 25$, $N = 2500$. Compute the standard error of the labelled mean, of $\hat\theta$, and of the estimate with the best weight $\omega^\ast$.
(c) Repeat for $\rho = 0.5$. What do you conclude about using a map at $\omega = 1$?
(d) The 25 plots are all in one corner of the field. Which of your numbers survive?

---

## Section C — cumulative (unlabelled)

### C1.

Map errors on a line of plots have a structured part of variance 0.04 with correlation $e^{-h/5}$ at a distance of $h$ plots and an independent part of variance 0.01. Six strips of five adjacent plots, far from each other, are used as reference. Compute the average correlation of two plots of a strip, the effective number of independent plots among the 30, and the standard error of their mean error. By what factor does the naive $\sigma/\sqrt{30}$ fall short?

### C2.

Fifty versions of a mask are all unacceptable: each misclassifies 15 % of cases. A colleague tests all of them on the same 100 cases and accepts a version if at most 9 cases are wrong. Assume that the versions err independently of each other. What is the probability that at least one is accepted? What threshold on the number of errors would keep that probability below 10 % for *any* error rate above 10 %?

### C3. (optional)

Across a field $F \sim \mathcal N(1.5, 0.7^2)$. Forecaster A issues this distribution for every pixel. Forecaster B knows a covariate and issues $\mathcal N(\mu(x), 0.2^2)$, which is correct given $x$. Show that both have uniform PIT values, and compute their expected CRPS. What does this say about a conformal predictive distribution?
