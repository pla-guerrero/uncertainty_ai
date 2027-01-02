# Problems — Week 5.4

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.4`.

**Core (fits the hour, together with the closed-book derivation of Result 1): P1, P2, P3.** P4–P6 and section C are optional; do one of them per later review session.

---

## Section A — this week

### P1. Two plots and one look (completion) — core

Two neighbouring plots have prior variance 1 and correlation 0.8. Plot 1 is read once from 10 m with noise variance 0.25.

(a) Complete: the variance of plot 2 after the look is $\underline{\quad} - \underline{\quad}^2/(\underline{\quad} + \underline{\quad}) = \underline{\quad}$.
(b) Complete: the posterior mean of plot 2 is $\underline{\quad} \times y$. Which of (a) and (b) do you know before take-off?
(c) From 20 m one image reads both plots, each with noise variance 0.52, independent. Complete the posterior precision matrix $\begin{pmatrix}1 & 0.8\\0.8 & 1\end{pmatrix}^{-1} + \underline{\quad}\,I$ and give the variance of each plot.
(d) Which image is better for the sum of the two variances? Would your answer change after seeing the first reading?

### P2. The greedy bound (goal and hint) — core

(a) Let $g$ be normalised, monotone and submodular, $O$ the best set of size $k$, $A_i$ the greedy set after $i$ picks. Show $g(O) - g(A_i) \le k\,[g(A_{i+1}) - g(A_i)]$, naming the property used in each step, and conclude the bound for $l$ picks.
(b) How many greedy picks guarantee 90 % of the best set of size $k = 5$? Use the sharper form with $(1 - 1/k)^l$.
(c) Which step of (a) fails if the looks have different costs and the budget is a sum of costs?

*Hint.* Add the elements of $O$ to $A_i$ one at a time.

### P3. Noise that depends on the value (bare) — core

Counts from two plots: $y \mid \lambda_i \sim \mathrm{Poisson}(\lambda_i)$ for a look at plot $i$, with independent priors $\lambda_i \sim \mathrm{Gamma}(\alpha = 1, \beta = 1)$ (mean 1). The loss is the sum of the two posterior variances. Each plot is read once. A third look is available.

(a) Show that the posterior variance after $n$ looks with total count $s$ is $(1 + s)/(1 + n)^2$. Which assumption of Result 1 does this violate?
(b) Show that a further look at a plot with posterior $\mathrm{Gamma}(\alpha', \beta')$ reduces its variance on average by $\alpha'/[\beta'^2(\beta' + 1)]$.
(c) Compute the expected loss after three looks for the best fixed plan and for the adaptive one.

### P4. The value of a look for a label (bare)

(a) Derive $e(0, \rho) = \arccos(\rho)/\pi$.
(b) A plot has $a = 0$, $v = 1$. One look with noise variance $\sigma^2$: show that the error is $\arctan(\sigma)/\pi$.
(c) Evaluate (b) for one image from 10, 20 and 40 m with the noise of section 6 of the notes. An image from 40 m reads 16 such plots. Ignoring correlations between plots, which altitude gains most correct labels *per image*?

### P5. Budgets (bare)

(a) Looks with independent gains and fixed costs, budget $T$. Give an instance where "largest gain first" collects a fraction $1/n$ or less of the best, for any $n$, and one where "largest gain per cost first" does.
(b) Suppose every look costs at most $\epsilon T$. Argue without a full proof why "gain per cost" can no longer fail as in your second example.
(c) Name two reasons why the cost of a set of looks on a flight is not a sum over the looks.

### P6. Altitude (bare)

(a) Pixel noise only. Show that the total precision delivered by one image does not depend on altitude.
(b) With $\sigma^2(z) = (0.3u)^2 + (0.1u^2)^2$, $u = z/10$ m, and $u^2$ plots per image, at which altitude has the total precision fallen to half its low-altitude limit?
(c) What would you measure, on one flight day, to replace the assumed $\sigma(z)$?

---

## Section C — cumulative (unlabelled)

### C1.

The paired difference between two flight strategies has a mean of $-0.62$ points and a standard deviation of 2.21 points between fields. How many fields does a trial need for 80 % power at the 5 % level? Somebody tries it on six fields. What is the standard error, and how likely is it that the mean has the wrong sign?

### C2.

Readings from 20 m have an independent noise of standard deviation 0.72 per image and an error of 0.20 shared by the whole flight. What is the standard uncertainty of a plot after 10 images, and what does a planner believe that knows only the first number? Where is the limit for many images?

### C3.

A colleague averages all readings of an adaptive level-set flight to estimate the mean stress of the field, and uses the scatter of the residuals at the visited plots as the accuracy of the map. Comment on both, and on whether the posterior mean of the field average is affected.
