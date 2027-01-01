# Problems — Week 1.4

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.4`. Suggested time 2.5 h.

---

## Section A — this week

### P1. p-values are uniform under the null (completion)

Let $T$ have continuous, strictly increasing distribution function $G$ under $H_0$, and let $P = 1 - G(T)$.

(a) Complete: $P_{H_0}(P \le u) = P_{H_0}\big(G(T) \ge \underline{\quad}\big) = P_{H_0}\big(T \ge \underline{\quad}\big) = \underline{\quad}$.
(b) If $T$ is discrete, show by a two-point example that $P_{H_0}(P \le u) \le u$ can hold with strict inequality. Is such a p-value still valid?
(c) A colleague reports $p = 0.03$ and concludes "there is a 97 % chance the effect is real". Write the two sentences you would reply with.

### P2. Bonferroni (goal and hint)

(a) Prove that rejecting when $p_i \le \alpha/m$ controls the family-wise error rate at $\alpha$ under arbitrary dependence.
(b) For $m = 5120$ one-sided $z$-tests at family-wise level 5 %, what is the threshold on $z$?
(c) A pixel is elevated by four standard deviations. What is the probability that Bonferroni detects it?

*Hint.* For (a), the union bound; note where you sum over true nulls only.

### P3. Benjamini–Hochberg by hand (bare)

Eight p-values: $0.001,\ 0.008,\ 0.012,\ 0.030,\ 0.040,\ 0.200,\ 0.500,\ 0.900$.

(a) Which hypotheses does BH reject at $q = 0.05$?
(b) Which does Bonferroni reject at $\alpha = 0.05$?
(c) Change the fourth p-value from 0.030 to 0.024. What does BH reject now? Explain in one sentence why a change in one p-value changed the fate of another.

### P4. The most powerful test

A pixel's retrieved fluorescence averaged over $n$ frames is $\bar F \sim \mathcal N(\mu, \sigma^2/n)$ with $\sigma = 0.25$ known. Test $H_0: \mu = 1.0$ against $H_1: \mu = 1.3$.

(a) Show that the likelihood-ratio test rejects for large $\bar F$.
(b) Give the rejection threshold for level 5 % and the power, as functions of $n$.
(c) How many frames give 80 % power?

### P5. e-values

(a) Show that the product of two independent e-values is an e-value.
(b) Show that $1/P$ is not an e-value when $P$ is uniform, and that $\kappa P^{\kappa - 1}$ is one for any $\kappa \in (0, 1)$.
(c) For $\kappa = \tfrac12$, which e-value corresponds to $p = 0.05$ and to $p = 0.01$? Does $p = 0.01$ let you reject at level 5 % through this calibrator?
(d) Show that the arithmetic mean of $m$ e-values is an e-value whatever their dependence. Why does the analogous statement fail for p-values?

### P6. Ville's inequality (bare)

State and prove Ville's inequality for a non-negative supermartingale, including the optional-stopping step for bounded stopping times. Mark the line where non-negativity is used and the line where the stopping-time property is used.

### P7. Two looks

A $z$-statistic is computed after $n$ observations and again after $2n$, and the null is rejected if either exceeds 1.96 in absolute value.

(a) Show that the two statistics have correlation $1/\sqrt2$ under the null.
(b) Without computing it, bound the type I error from below and above.
(c) What single threshold applied at both looks would restore 5 % by the union bound? Is that exact or conservative?

---

## Section C — cumulative

### C1.

During a campaign, 400 reference measurements are collected and 368 of your nominal 95 % intervals cover. You had planned to analyse after 400. Separately, a colleague monitored the same stream continuously and stopped at 400 "because it looked bad". Each of you wants an interval for the coverage. Which interval is each entitled to, and why are they different?

### C2.

A per-pixel fluorescence estimate from 20 frames has a $t$-interval of $1.52 \pm 0.34$ that excludes the background value 1.0. Over 5120 pixels, 430 such intervals exclude 1.0. Name three separate reasons, drawn from different weeks, why "430 pixels show elevated fluorescence" does not follow.

### C3.

In the per-pixel test above, the test statistic uses a noise standard deviation that is too small by 20 %. What does the histogram of p-values on pixels known to be background look like, and what happens to the false discovery rate of BH?
