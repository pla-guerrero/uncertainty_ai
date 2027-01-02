# Problems — Week 3.5

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.5`. **Core, to fit the half hour of the time budget: P1, P2 and C1.** P2 is the derivation of the week. P3–P6, C2 and C3 are optional this week (about an hour more) and suit the review slots of the next two weeks.

Notation as in the notes: members $f_m$, mean $\bar f$, ambiguity $\mathcal A$, noise-free target $g$, noise $\sigma$, $s^2$ the members' variance with divisor $M - 1$.

---

## Section A — this week

### P1. One pixel (completion)

Members 1.42, 1.60, 1.48; observation $y = 1.60$; $\sigma = 0.1$.

(a) Complete: $\bar f = \underline{\quad}$; average squared error $\underline{\quad}$; ambiguity $\underline{\quad}$; so the squared error of the mean is $\underline{\quad} - \underline{\quad} = \underline{\quad}$.
(b) Complete: the forecast $\mathcal N(\bar f, \sigma^2)$ beats the average member's logarithmic score by $\mathcal A/\underline{\quad} = \underline{\quad}$ nats.
(c) Complete: $s^2 = \underline{\quad}$, and the forecast $\mathcal N(\bar f, \sigma^2 + s^2)$ has standard deviation $\underline{\quad}$.
(d) Which member is better than the ensemble here? Does that contradict (a)?

### P2. Ambiguity and bias–variance–covariance (goal and hint)

(a) Derive $(\bar f - y)^2 = \sum_mw_m(f_m - y)^2 - \sum_mw_m(f_m - \bar f)^2$ for weights that sum to 1.
(b) Equal weights, random members. Derive $\mathbb E(\bar f - g)^2 = \bar b^2 + \bar v/M + (1 - 1/M)\bar c$.
(c) All members are trained on the same data $\mathcal D$ with independent initialisations. Show that $\mathbb E(\bar f - g)^2 = b^2 + v_\text{data} + v_\text{init}/M$ and $\mathbb E[s^2] = v_\text{init}$.
(d) $b^2 = 0.00060$, $v_\text{data} = 0.00289$, $v_\text{init} = 0.00076$. Give the root mean squared error for $M = 1$, $5$, $\infty$, and the spread the ensemble reports.

*Hint.* (a) Insert $\bar f$ and expand. (b) Mean squared error is squared bias plus variance; the variance of a sum has $M$ variances and $M(M - 1)$ covariances. (c) Condition on $\mathcal D$.

### P3. Pooling calibrated forecasts (bare)

(a) $P_1, \dots, P_M$ are each calibrated, $\mathbb E[Y \mid P_m] = P_m$. Show that the slope of the regression of $Y$ on $\bar P = \tfrac1M\sum_mP_m$ is $1 + \mathbb E\mathcal A/\mathbb V[\bar P]$.
(b) The $P_m$ are independent with the same variance. Evaluate the slope.
(c) Two such forecasters with $\mathbb V[P_m] = 0.0541$: give $\mathbb V[\bar P]$ and $\mathbb E\mathcal A$.
(d) The members of a deep ensemble are over-confident. Why can pooling improve their calibration, when (a) says it spoils that of calibrated members?

### P4. What SGD samples (bare)

Quadratic loss per pixel, eigenvalue $h$ of its Hessian, step $\eta$, minibatch-gradient variance $c$, independent between steps.

(a) Derive the stationary variance $V = \eta c/\big(h(2 - \eta h)\big)$ and the condition for it to exist.
(b) Take $c = h\sigma^2/B$. At which $h$ does $V$ equal the posterior variance $\sigma^2/(Nh)$? Evaluate for $\eta = 0.05$, $B = 25$, $N = 150$.
(c) For $h = 5$ and $h = 0.05$, give the ratio of the standard deviations, SGD over posterior.
(d) Can another step $\eta$ repair both directions at once?

### P5. SWAG and cancelling weights (bare)

Two weights with snapshots of equal variance $v$ and correlation $-1$. The output at $x$ is $f = w_1 + w_2$. Take $T = K$ large, so that $(T - 1)/T \approx 1$.

(a) Write the covariance of the SWAG samples.
(b) Compute the variance of $f$ under the snapshots and under SWAG.
(c) Repeat for $f = w_1 - w_2$.
(d) Relate the result to the factorised posterior of Week 3.3, Result 2.

### P6. What the last layer cannot see (bare)

A network has one hidden feature, $\phi(x)$, no bias, and is trained on $N = 150$ pixels with $\overline{\phi^2} = 0.5$; $\sigma = 0.1$, $a = 1$.

(a) Compute the last-layer variance and standard deviation of $f$ at an input with $\phi_\ast = 1$.
(b) The derivative of $f$ with respect to one weight of the lower layer is zero at every training input and 0.4 at $x_\ast$. Give the GLM standard deviation with the output weight and this weight included.
(c) Show that for equal $a$ the last-layer variance is never above the GLM variance over all weights. Use that a posterior variance is the smallest mean squared error of a linear predictor.
(d) Which of the two numbers would you report, and what would you have to know to decide?

---

## Section C — cumulative (unlabelled)

### C1.

Five networks are trained to retrieve $F$ from the same reference data. The reference instrument's calibration factor is wrong by 2 %. True $F = 1.5$. The ensemble reports a spread of 0.028. What does the calibration error add to the error of the ensemble mean, where does it show in the spread, and how do you state the uncertainty of the retrieval?

### C2.

$v_\text{data}/(v_\text{data} + v_\text{init}) = 0.79$ is the correlation between two members. How many members bring the variance of the mean within 10 % of its limit? Name the parallel in the averaging of camera frames.

### C3.

A network states $\mathcal N(f, 0.1^2)$; its function is wrong with root mean square 0.0666 in distribution and 0.426 after a shift. Treat all errors as normal with one variance. Compute the coverage of its 95 % intervals in distribution, the scale factor that recalibration would give, and the coverage after the shift with and without that factor.
