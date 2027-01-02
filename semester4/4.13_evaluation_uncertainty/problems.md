# Problems — Week 4.13

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.13`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2(a)–(b); add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Six flights (completion) — core

Six flights of 50 plots. The paired difference of two retrievals varies between flights with $\sigma_b = 0.03$ and within a flight with $\sigma_w = 0.12$ (assumed).

(a) Complete: $\sigma_D^2 = \underline{\quad} + \underline{\quad} = \underline{\quad}$; intraclass correlation $\rho_I = \underline{\quad}$; design effect $1 + \underline{\quad} \times \underline{\quad} = \underline{\quad}$.
(b) Complete: standard error by plots $\underline{\quad}$, with flights as clusters $\underline{\quad}$; effective number of plots $\underline{\quad}$ of 300.
(c) Half-width of the 95 % interval, by plots with 1.96 and by flights with the $t$ quantile (2.571).
(d) What is the largest effective number of plots that six flights can supply?

### P2. The variance and its estimate (goal and hint) — (a) and (b) core

(a) Differences in different clusters are independent and have a common mean. Derive $\mathbb V[\bar D]$ for clusters of sizes $m_g$, first in terms of the variances $v_g$ of the cluster sums, then for a common variance $\sigma_D^2$ and correlation $\rho_I$ within clusters.
(b) Derive the expectation of $\hat V_0 = n^{-2}\sum_g\big(\sum_i(D_{gi} - \bar D)\big)^2$, and the factor that makes it unbiased for equal sizes.
(c) Sizes 10, 10, 10 and 70, $\rho_I = 0.2$. What fraction of the variance do $\hat V_0$ and $\frac43\hat V_0$ report on average?
(d) Show that for equal sizes the variance of the mean under resampling of clusters is $\hat V_0$.

*Hint.* The sum of residuals of cluster $g$ is $T_g - m_g\bar D$. What is its mean?

### P3. Flights or plots (bare)

$\sigma_b = 0.02$, $\sigma_w = 0.10$, $\Delta = 0.02$, 5 % two-sided, 80 % power. A flight costs as much as annotating 60 plots.

(a) Number of flights by the normal formula for 10, 40 and 200 plots per flight, and the total cost in plots for each.
(b) Derive the number of plots per flight that minimises the cost, and evaluate it.
(c) Why does the answer not depend on $\Delta$?

### P4. Twenty trainings (bare)

For a difference of scores, $\sqrt{v_\text{data}} = 0.050$, $\sqrt{v_\text{init}} = 0.046$; the test sample contributes a standard error of 0.012 (values of the kind found in the lab, B3).

(a) One training set, ten seeds: what standard error do the seeds state, what is the true one without the test sample, and what does the 95 % $t$ interval over seeds cover?
(b) Twenty trainings: compare $1 \times 20$, $10 \times 2$ and $20 \times 1$ (training sets × seeds), without the test sample.
(c) You want a total standard error of 0.010. How many training sets with one seed are needed?

### P5. A family of six (bare)

Four methods, six pairs, p-values 0.004, 0.011, 0.019, 0.030, 0.24, 0.62.

(a) Which survive Holm at 5 %? Give the adjusted values.
(b) Prove that Holm controls the probability of any false rejection.
(c) The 0.004 belongs to A against D (A better). Give the rank sets of all four methods by Bonferroni.
(d) The author had planned only the comparison with $p = 0.011$. What may be said?

### P6. Five flights (bare)

Differences per flight: $-0.031, -0.012, -0.027, +0.004, -0.019$.

(a) Mean, standard error, $t$ interval ($t_{0.975,4} = 2.776$).
(b) The two-sided sign-flip test: under the null that each difference is symmetric about zero, all $2^5$ sign patterns are equally likely. Its p-value here, and the smallest it can give with five flights.
(c) Write the sentence that belongs in the paper.

---

## Section C — cumulative (unlabelled)

### C1.

Two retrievals use the same radiances. Each has an error of 0.10 from the calibration, and the two errors have correlation 0.95. What is the standard uncertainty of their difference, and what would it be if the correlation were ignored?

### C2.

Apply Benjamini–Hochberg at $q = 5\,\%$ to the six p-values of P5. How many are rejected, and what is promised about them?

### C3.

Five networks trained on one data set have predictions at a pixel that scatter with variance $s^2$. Someone gives $s/\sqrt5$ as the standard uncertainty of their mean. Say what this number is the uncertainty of, and name the two terms it omits.
