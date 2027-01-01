# Problems — Week 1.10

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.10`. Suggested time 2.5 h.

---

## Section A — this week

### P1. Shrinkage (completion)

$y_j \sim \mathcal N(\theta_j, s_j^2)$ and $\theta_j \sim \mathcal N(\mu, \tau^2)$ with $\mu = 0.05$, $\tau = 0.15$ (percent).

(a) Complete: the posterior mean of $\theta_j$ is $(1 - B_j)\,\underline{\quad} + B_j\,\underline{\quad}$ with $B_j = \underline{\quad}$, and its variance is $\underline{\quad}$.
(b) A session gives $y = 0.30$ with $s = 0.10$. Compute $B$, the posterior mean and the posterior standard deviation.
(c) The same reading with $s = 0.30$.
(d) Which session's estimate moved more, and is that reasonable?

### P2. Stein's lemma and the James–Stein risk (goal and hint)

(a) Prove that $\mathbb E[(X - \theta)g(X)] = \mathbb E[g'(X)]$ for $X \sim \mathcal N(\theta, 1)$.
(b) Use it to show that the risk of $\big(1 - \tfrac{p - 2}{\lVert X\rVert^2}\big)X$ is $p - (p - 2)^2\,\mathbb E[1/\lVert X\rVert^2]$.
(c) Evaluate the risk at $\boldsymbol\theta = 0$.

*Hint.* For (b), apply the lemma to $g_i(X) = X_i/\lVert X\rVert^2$, holding the other coordinates fixed.

### P3. James–Stein as empirical Bayes (bare)

Let $\theta_i \sim \mathcal N(0, \tau^2)$ independently and $X_i \mid \theta_i \sim \mathcal N(\theta_i, 1)$, $i = 1, \dots, p$.

(a) Give the Bayes estimator of $\boldsymbol\theta$ and its total risk.
(b) Show that $(p - 2)/\lVert X\rVert^2$ is an unbiased estimate of $B = 1/(1 + \tau^2)$.
(c) Compute, for $p = 10$ and $\tau^2 = 1$, the risks of $X$, of the Bayes rule and of James–Stein. What does estimating $B$ cost?

### P4. The boundary (bare)

Eight sessions, all with $s = 0.20$, true $\tau = 0.15$.

(a) The moment estimate is $\hat\tau^2 = \max(0, S^2 - s^2)$ with $S^2$ the sample variance of the $y_j$. Compute the probability that $\hat\tau = 0$.
(b) If $\tau$ were known, what is the predictive standard deviation of a new session's true value? What does the plug-in give when $\hat\tau = 0$?
(c) The budget of $F$ multiplies this number by 103.6. State both results as a percentage of $F = 1.5$.

### P5. Evidence and leave-one-out (bare)

$y_i \sim \mathcal N(\theta, 1)$, prior $\theta \sim \mathcal N(0, \tau^2)$, data $y = (1.0, 1.4)$.

(a) Show that $\log p(y_1, y_2) = \log p(y_1) + \log p(y_2 \mid y_1)$ and evaluate both terms for $\tau^2 = 100$.
(b) Evaluate the leave-one-out sum $\log p(y_2 \mid y_1) + \log p(y_1 \mid y_2)$.
(c) What happens to each of the two quantities as $\tau^2 \to \infty$? Which term is responsible?

### P6. Stacking a toy (bare)

Two models give these leave-one-out densities for four observations: $p_1 = (0.40, 0.40, 0.05, 0.05)$ and $p_2 = (0.05, 0.05, 0.30, 0.30)$.

(a) Compute each model's mean log score.
(b) Compute the evidence weights, taking the product of the four densities as each model's evidence and equal prior probabilities. What would they be with ten times as many observations of the same pattern?
(c) Find the stacking weight of model 1 and the mean log score of the stacked mixture.
(d) In one sentence: why do the stacking weights not change when the data are replicated, while the evidence weights do?

---

## Section C — cumulative (unlabelled)

### C1.

A flat field is estimated per pixel with a relative noise of 0.67 %; the true response non-uniformity is 0.98 %. Compute the shrinkage factor, the remaining per-pixel error of the response after shrinkage, and the resulting per-pixel error of $F$ if both cameras are treated this way. Compare with using the raw flat field and with using none.

### C2.

The session with the largest reading among eight is singled out as "the bad session", and its reading is reported. What is wrong with that number, and what does the hierarchical model do about it?

### C3.

In Week 1.9 a strong prior gave 80 % coverage for a camera two prior standard deviations from the prior mean. Restate that finding in the vocabulary of this week.
