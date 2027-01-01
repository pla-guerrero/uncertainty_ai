# Problems — Week 1.2

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.2`. Suggested time 2.5 h.

Section A fades from a partly worked problem to bare ones. Section C mixes in earlier material without saying which week it comes from: deciding which tool applies is part of the problem.

---

## Section A — this week

### P1. From Markov to Chebyshev to a confidence interval (completion)

(a) Prove Markov's inequality for $X \ge 0$ by completing: "For $t > 0$, pointwise $t\,\mathbf 1\{X \ge t\} \le \underline{\quad}$. Taking expectations, …"
(b) Derive Chebyshev's inequality from (a).
(c) Use Chebyshev to give a distribution-free $1 - \alpha$ interval for the mean of $n$ independent variables with known variance $\sigma^2$. For $\alpha = 0.05$, by what factor is its half-width larger than the normal-theory $1.96\,\sigma/\sqrt n$?

### P2. Hoeffding's lemma (goal and hint)

Let $\mathbb E[X] = 0$ and $a \le X \le b$. Prove $\mathbb E[e^{sX}] \le \exp\big(s^2 (b - a)^2 / 8\big)$.

*Hint.* Bound $e^{sx}$ on $[a, b]$ by its chord, take expectations, write the result as $e^{\phi(h)}$ with $h = s(b - a)$, and bound $\phi''$.

### P3. Hoeffding's inequality and sample size (bare)

(a) From the lemma, derive $P(\bar X - \mu \ge \varepsilon) \le \exp\big(-2n\varepsilon^2/(b - a)^2\big)$ for independent $X_i \in [a, b]$, including the optimisation over $s$.
(b) How many independent cases guarantee that an observed coverage is within $\pm 0.01$ of the true coverage with probability at least 0.95, whatever the true coverage is?
(c) The normal approximation at $p = 0.95$ needs about $1.96^2 \times 0.0475 / 0.01^2 \approx 1825$ cases for the same half-width. Explain the factor of ten between (b) and this number. Is either figure wrong?

### P4. The exact binomial interval

Let $K \sim \mathrm{Bin}(n, p)$.

(a) Show that $\dfrac{d}{dp} P_p(K \ge k) = \dfrac{n!}{(k - 1)!\,(n - k)!}\, p^{k - 1} (1 - p)^{n - k}$ for $1 \le k \le n$, and conclude that $P_p(K \ge k)$ is the distribution function of $\mathrm{Beta}(k, n - k + 1)$ at $p$.
(b) For $k = 0$ give the two-sided Clopper–Pearson upper limit in closed form and evaluate it for $n = 10$, $\alpha = 0.05$.
(c) The "rule of three": if no failures are seen in $n$ trials, a one-sided 95 % upper bound for the failure probability is about $3/n$. Derive it.

### P5. Projection

Using only the definition of $\mathbb E[X \mid \mathcal G]$ as an orthogonal projection in $L^2$:

(a) Prove the tower property for $\mathcal H \subseteq \mathcal G$.
(b) Prove the law of total variance.
(c) Let $Y = \theta + \varepsilon$ with $\theta$ and $\varepsilon$ independent, zero-mean, variances $\tau^2$ and $\sigma^2$. Among estimators of $\theta$ of the form $cY$, find the one with the smallest mean squared error and interpret it as a projection.

### P6. A likelihood ratio is a martingale

Let $X_1, X_2, \dots$ be independent with density $p$, let $q$ be another density with $q = 0$ wherever $p = 0$, and $L_n = \prod_{i \le n} q(X_i)/p(X_i)$ with $L_0 = 1$.

(a) Show that $(L_n)$ is a martingale with respect to $\mathcal F_n = \sigma(X_1, \dots, X_n)$ and that $\mathbb E[L_n] = 1$.
(b) Use Markov's inequality to bound $P(L_n \ge 20)$.
(c) If the data come from $q$ instead, what is the typical growth rate of $\log L_n$ per observation? Evaluate it for Bernoulli data with $p = 0.95$ and $q = 0.90$.

---

## Section C — cumulative

### C1.

A colleague validates nominal 95 % intervals on 5000 pixels of one orthomosaic and finds that 4600 contain the reference value. They report "coverage $92.0 \pm 0.8\,\%$, so the intervals are too narrow". Give two independent reasons why this statement cannot be accepted as it stands, and say what you would ask for.

### C2.

A vegetation index is computed as $y = (x_1 - x_2)/(x_1 + x_2)$ from two band reflectances $x_1 = 0.50$ and $x_2 = 0.10$, each with a relative standard uncertainty of 2 %.

(a) Find $u(y)$ if the two errors are independent.
(b) Find $u(y)$ if the two errors are one common multiplicative factor. Do this without computing any derivative.

### C3.

Twenty-five independent readings have mean 12.40 and sample standard deviation 2.0.

(a) Give the standard uncertainty of the mean and say how it was evaluated.
(b) Give a 95 % interval for the underlying mean assuming normal readings. Why is the coverage factor not 1.96?
(c) Without assuming normality but knowing the readings lie in $[0, 25]$, give an interval with guaranteed 95 % coverage. Compare its width with (b) and say what you bought.
