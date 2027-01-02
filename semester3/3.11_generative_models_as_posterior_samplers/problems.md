# Problems — Week 3.11

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.11`.

**Core: P1 and P2, 1 h.** This is what the time budget covers. P2 is the closed-book derivation. Everything else is optional: P3 to P6 take about 15 minutes each, the cumulative section 20 minutes.

Notation throughout: $x_t = a\,x_0 + s\,\varepsilon$, $a^2 + s^2 = 1$, $\varepsilon \sim \mathcal N(0, 1)$; $\lambda$ is prior variance over noise variance.

---

## Section A — this week

### P1. One step of guided sampling (completion)

Prior $x_0 \sim \mathcal N(0, 1)$, datum $y = 1.2$ with noise $\sigma = 0.25$. The sampler stands at $x_t = 0.8$ with $a = 0.6$, $s = 0.8$.

(a) Prior score: $\underline{\quad}$. Tweedie: $\hat x_0 = \big(\underline{\quad} + \underline{\quad} \times \underline{\quad}\big)/0.6 = \underline{\quad}$. Posterior variance of $x_0$ given $x_t$: $\underline{\quad}$.
(b) DPS guidance: $a\,(y - \hat x_0)/\underline{\quad} = \underline{\quad}$. Exact guidance: $a\,(y - \hat x_0)/\underline{\quad} = \underline{\quad}$. Ratio: $\underline{\quad} = 1 + \lambda s^2$ with $\lambda = \underline{\quad}$.
(c) Guided estimate $\hat x_0 + (s^2/a)\,g$: DPS $\underline{\quad}$, exact $\underline{\quad}$. The datum is 1.2. What is absurd about the first number?
(d) The true $\mathbb E[x_0 \mid x_t, y]$, computed by weighting two sources of information on $x_0$: precision $\underline{\quad}$ at $\hat x_0$ and precision $\underline{\quad}$ at $y$, gives $\underline{\quad}$.

### P2. The derivation (goal and hint)

(a) Derive Tweedie's formula for the mean of $\mathbf x_0$ given $\mathbf x_t$, for any population.
(b) Write the exact decomposition of the conditional score, and mark the one step at which DPS departs from it. State the assumption on $\mathbf y$, $\mathbf x_0$, $\mathbf x_t$ that the exact part needs.
(c) For $x_0 \sim \mathcal N(0, 1)$, $y = x_0 + n$, derive the exact $p_t(y \mid x_t)$ and the ratio of the two guidances.

*Hint.* Differentiate $p_t(\mathbf x_t) = \int\mathcal N(\mathbf x_t; a\mathbf x_0, s^2I)\,dP(\mathbf x_0)$ under the integral and recognise a conditional mean.

### P3. What DPS samples (bare)

Stochastic sampler, prior $\mathcal N(0, 1)$, $y = x_0 + n$.

(a) With the clock $u = a^2$, derive mean and variance of the samples.
(b) Repeat the calculation with the exact guidance and confirm that the posterior comes out.
(c) Show that the samples are narrower than the posterior for every $\lambda$, and give the limit of the coverage of their 95 % interval as $\lambda \to \infty$.

### P4. Tuning (bare)

The DPS guidance is multiplied by a constant $\zeta$.

(a) Give mean and variance of the samples.
(b) Find the $\zeta$ that makes the variance right in the limits $\lambda \to 0$ and $\lambda \to \infty$.
(c) A colleague has tuned $\zeta = 0.80$ on single pixels, where $\lambda = 1$, and applies it to means over 16 pixels. By what factor is the standard deviation wrong?

### P5. Two samplers (bare)

(a) With DPS guidance, show that the probability-flow ODE returns the variance $e^{-\lambda}$.
(b) Stochastic and ordinary sampler return standard deviations of 0.35 and 0.14 for the same pixel. What follows, and what does not follow if they agree?
(c) Does the disagreement tell you which of the two is closer to the posterior?

### P6. Small ensembles (bare)

(a) Show that the ordinary ensemble CRPS exceeds the CRPS of the sampled distribution by $\mathbb E\lvert X - X'\rvert/2M$ on average.
(b) Members $\mathcal N(0, c^2)$, outcome $\mathcal N(0, 1)$. Find the $c$ preferred by the ordinary score, and evaluate it for $M = 2$, 10 and 50.
(c) How many members make the interval from the smallest to the largest an exact 90 % interval?
(d) Sampler A (10 members) has an ordinary CRPS of 0.62, sampler B (50 members) 0.58. Both are believed to be normal and calibrated for an outcome of unit variance. Is B the better sampler?

---

## Section C — cumulative (unlabelled)

### C1.

A generator ignores the measurement and returns draws from the population. Which of these detect it: the rank histogram of $F$ over simulated pairs; the coverage of the interval of the extremes; the mean fair CRPS compared with that of a reference? By how much does the last one change for $x_0 \sim \mathcal N(0, 1)$ and $\lambda = 4$?

### C2.

A block retrieval has a noise of 0.10 in $F$ and a band-depth error common to the scene, $u(d) = 0.15\,\%$ of $d = 0.40$, at the default scene with reflectance 0.40. The DPS likelihood contains only the noise, and the prior of $F$ has standard deviation 0.5. Compare the two causes of overconfidence: the omitted term, and the guidance approximation.

### C3.

An HMC run of 8000 draws is the reference for a diffusion sampler. Its mean of $F$ differs from the sampler's by 0.027, the posterior standard deviation is 0.53. What do you need to know before you blame the sampler?
