# Problems — Week 1.11

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.11`. Suggested time 2.5 h.

Scores are negatively oriented. Logarithms are natural.

---

## Section A — this week

### P1. The logarithmic score is proper (completion)

(a) Complete: $S(p, q) - S(q, q) = \sum_y q(y)\log\underline{\quad} = \underline{\quad} \ge 0$.
(b) Complete the proof of non-negativity: $-\mathrm{KL}(q\,\|\,p) = \sum q\log(p/q) \le \log\underline{\quad} = \underline{\quad}$, by $\underline{\quad}$'s inequality.
(c) The truth is $\mathcal N(0, 1)$. Compute the expected log score of the forecasts $\mathcal N(0, s^2)$ for $s = 0.5, 1, 2$ from $\tfrac12\log(2\pi s^2) + 1/(2s^2)$, and the excess over the honest forecast.
(d) Check the two excesses against the normal KL formula.

### P2. Local and proper means logarithmic (goal and hint)

A score for $K \ge 3$ outcomes has the form $S(p, i) = f(p_i)$ with $f$ differentiable.

(a) Write the condition for the expected score under $q$ to be stationary at $p = q$ on the simplex.
(b) Deduce that $x\,f'(x)$ is constant and hence $f(x) = -c\log x + k$.
(c) Where does the argument use $K \ge 3$? Exhibit a non-logarithmic local proper score for $K = 2$, or explain why the restriction is needed.

*Hint.* Lagrange multiplier for $\sum_i p_i = 1$. For (c): with two outcomes $p_2 = 1 - p_1$, so a function of $p_i$ alone can depend on the whole forecast.

### P3. The CRPS (bare)

(a) Show that $\int\big(F(t) - \mathbb 1\{y \le t\}\big)^2dt = \mathbb E\lvert X - y\rvert - \tfrac12\mathbb E\lvert X - X'\rvert$.
(b) What is the CRPS of a point forecast?
(c) For truth $\mathcal N(0, 1)$ and forecast $\mathcal N(0, s^2)$, use the kernel form to show that the expected CRPS is $\sqrt{2(1 + s^2)/\pi} - s/\sqrt\pi$, and evaluate it for $s = 0.5, 1, 2$.
(d) Compare the ranking of $s = 0.5$ and $s = 2$ with that of P1. What follows for the choice of score?

### P4. Binary forecasts (bare)

An event has probability $q = 0.7$.

(a) Show that the Brier score $(p - o)^2$ is strictly proper and compute the honest forecaster's expected score.
(b) Compute the expected Brier score of a forecaster who always reports $p = 1$.
(c) The linear score is $-p_o$, minus the probability given to what happened. Compute its expectation for the honest forecaster and for $p = 1$. Which report minimises it in general?
(d) Accuracy, "the fraction of cases where the more probable class occurred", is what kind of score?

### P5. Calibrated and useless (bare)

$Y = X + \varepsilon$, $X \sim \mathcal N(0, 1)$, $\varepsilon \sim \mathcal N(0, 0.25)$, independent. Forecaster I reports $\mathcal N(x, 0.25)$; forecaster C reports $\mathcal N(0, 1.25)$.

(a) Show that both have uniform PIT values.
(b) Compute both expected log scores and their difference.
(c) Compute the mutual information $I(X; Y)$ and compare.
(d) Compute both expected CRPS values.

### P6. Disagreement (bare)

(a) Prove $H(\bar p) = \tfrac1M\sum_m H(p_m) + \tfrac1M\sum_m\mathrm{KL}(p_m\,\|\,\bar p)$ for an ensemble of $M$ probability vectors.
(b) Evaluate the three terms for the members $(0.7, 0.3)$ and $(0.4, 0.6)$.
(c) Two members both report $(0.99, 0.01)$ and the true class is the second. Evaluate the three terms and the log score of the ensemble's forecast. What does the pair of numbers tell a user?

---

## Section C — cumulative (unlabelled)

### C1.

Express the log evidence of a model as a score. Is it a proper score of something? What does that say about comparing models by evidence and by leave-one-out?

### C2.

A per-pixel mean over six frames is reported with a normal 95 % interval built from the sample standard error. Compute the actual coverage. Repeat for three frames.

### C3.

The two radiances have a calibration correlation of 0.9944. Compute their mutual information in nats. What would the number be for a correlation of 1, and why is that no more useful a summary than the correlation coefficient was in Week 1.6?
