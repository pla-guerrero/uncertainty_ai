# Problems — Week 2.2

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.2`. Suggested time 2 h.

Error model unless told otherwise (illustrative values): per pixel, independent noise $\sigma_n = 0.30$; a structured component $\sigma_s = 0.15$ with correlation $e^{-h/a}$, $a = 6$ pixels; a common component $\sigma_c = 0.03$. $\bar\rho$ denotes the mean of $e^{-h/a}$ over all ordered pairs of pixels of a plot, the pairs $i = j$ included.

---

## Section A — this week

### P1. The budget of a plot mean (completion)

A plot of $10 \times 10$ pixels has $\bar\rho = 0.4573$.

(a) Complete: $\mathbb V[\bar e] = \underline{\quad}/100 + \underline{\quad} \times 0.4573 + \underline{\quad} = \underline{\quad} + \underline{\quad} + \underline{\quad} = \underline{\quad}$, so $u(\bar e) = \underline{\quad}$.
(b) Complete: the per-pixel standard uncertainty is $\sqrt{\underline{\quad} + \underline{\quad} + \underline{\quad}} = \underline{\quad}$; the naive figure for the plot is $\underline{\quad}$, too small by a factor of $\underline{\quad}$.
(c) How many independent values of the structured component does the plot contain? How many independent pixels is the whole plot worth?
(d) For $50 \times 50$ pixels $\bar\rho = 0.0654$. Give the three variance terms, $u(\bar e)$, and the share of the common term in the variance. What does $u(\bar e)$ tend to for ever larger plots?

### P2. The variance of a mean of correlated errors (goal and hint)

(a) Derive $\mathbb V[\bar e] = N^{-2}\sum_i\sum_j C_{ij}$ for errors with an arbitrary covariance matrix $C$.
(b) Let all variances equal $\sigma^2$ and all correlations between different pixels equal $r$. Show that $\mathbb V[\bar e] = \frac{\sigma^2}{N}\big(1 + (N-1)r\big)$, give $N_\text{eff}$ and its limit for $N \to \infty$, and show that $r \ge -1/(N-1)$.
(c) Take a pixel error that consists of independent noise and the common component only, with the per-pixel variance of the full model, 0.1134. Evaluate $r$, the limit of $N_\text{eff}$, and $N_\text{eff}$ for $N = 400$ and $N = 2500$. State the floor of $u(\bar e)$.

*Hint.* The square of a sum of $N$ terms has $N^2$ terms: $N$ with $i = j$ and $N(N-1)$ with $i \ne j$. Keep all of them.

### P3. A transect (bare)

$N$ pixels along a line have errors with variance $\sigma^2$ and correlation $\phi^{\lvert i-j\rvert}$.

(a) Show that $\mathbb V[\bar e] = \dfrac{\sigma^2}{N}\Big[\dfrac{1+\phi}{1-\phi} - \dfrac{2\phi(1-\phi^N)}{N(1-\phi)^2}\Big]$.
(b) Evaluate $N_\text{eff}$ for $N = 100$ and $\phi = e^{-1/6}$, and compare with $N(1-\phi)/(1+\phi)$.
(c) The same stretch of ground is sampled with 50 pixels of twice the spacing (same variance per pixel). Evaluate $N_\text{eff}$ again. What does the comparison say about finer pixels?

### P4. The variogram (bare)

(a) Show that $\gamma(h) = C(0) - C(h)$ for a second-order stationary field, and that a component common to all locations does not appear in $\gamma$.
(b) For the error model, give $\gamma(1)$, $\gamma(6)$, the sill, and the variance of a pixel.
(c) A fit to one field returns nugget 0.0920, partial sill 0.0197 and $a = 5.53$, for which $\bar\rho = 0.2191$ on a $20 \times 20$ plot. Give the standard uncertainty of the plot mean from the variogram alone, and with the common term added. The true value is 0.0809.
(d) Show that the sample variance $S^2 = \frac1N\sum(Z_i - \bar Z)^2$ of $N$ values has $\mathbb E[S^2] = C(0) - \bar C$, where $\bar C$ is the mean of all entries of their covariance matrix. Evaluate it for the $50 \times 50$ field of P1(d), and say what the missing part is.

### P5. Block kriging by hand (bare)

Three pixels in a row form a plot. The field has zero mean, unit variance, correlation 0.5 between neighbours and 0.25 between the outer two. Pixels 1 and 2 are observed without noise; pixel 3 is missing. The target is the mean $T$ of the three.

(a) Give the variance of the error of the plain mean of the two observed pixels.
(b) Compute the kriging weights and the posterior variance of $T$ with the mean known to be zero.
(c) Now the mean is unknown: find the weights that sum to one and minimise the error variance, and that variance.
(d) Why does pixel 2 get the larger weight in (b) and (c)? Why do the weights in (b) not sum to one? Order the three variances and explain the order.

### P6. One chain, three questions (bare)

A chain of pixels has unit variance and correlation $\phi^{\lvert i-j\rvert}$ with $\phi = e^{-1/6}$ (range parameter 6 pixels). Use the tridiagonal precision of Result 6.

(a) Use Result 4 to give the leave-one-out prediction of an interior pixel and its standard deviation.
(b) The pixel is now predicted from the pixels at least $k$ steps away on either side. Show that the variance is $(1 - \phi^{2k})/(1 + \phi^{2k})$ and evaluate the standard deviation for $k = 6$ and $k = 12$.
(c) Inducing points are placed at every sixth pixel. What is the entry of the diagonal of $K_{ff} - Q_{ff}$ for a pixel midway between two of them? With a noise variance of 4 (in units of the field's variance), how much does that pixel subtract from the bound of Result 5?
(d) In one sentence each: which question do the numbers of (a), (b) and (c) answer?

---

## Section C — cumulative (unlabelled)

### C1.

Each of the two bands carries a relative error with standard deviation 0.10 % that varies smoothly across the mosaic. At any one pixel the errors of the two bands have correlation $r$. Give the standard deviation of the resulting error of $F$ for $r = 0$, $r = 0.95$ and $r = 1$. Which kind of instrumental cause produces an $r$ near 1, and which an $r$ near 0?

### C2.

A report states the mean of a $20 \times 20$ plot with the naive standard uncertainty 0.0168; the correct value is 0.0809, and the errors are normal. What is the actual coverage of the stated 95 % interval? By how much, per plot and on average, does the logarithmic score of the stated predictive distribution fall short of that of the correct one?

### C3.

A colleague resamples the 400 pixels of one plot with replacement, a thousand times, and takes the standard deviation of the resampled means as the uncertainty of the plot mean. What number does this converge to? What would have to be resampled to capture each of the three components?
