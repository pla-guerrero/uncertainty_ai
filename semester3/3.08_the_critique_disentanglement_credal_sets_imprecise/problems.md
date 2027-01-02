# Problems — Week 3.8

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.8`. **Core, 0.5 h: P2 (the derivation) and P1.** The time budget of this week covers these two; P3–P6 and Section C are optional, about 1 h in all, and worth doing before the gate.

---

## Section A — this week

### P1. Two numbers from four networks (completion)

A canopy superpixel has true fluorescence 1.50 and label noise variance 0.0079. Four networks trained on the same data give means 1.10, 1.20, 1.05, 1.25. Each variance output has settled. Use divisor 4 for the variance over members.

(a) Complete: the misfits are $\underline{\quad}, \underline{\quad}, \underline{\quad}, \underline{\quad}$; their mean is $\bar b = \underline{\quad}$, their mean square $\underline{\quad}$.
(b) Complete: aleatoric output $= 0.0079 + \underline{\quad} = \underline{\quad}$; epistemic output $= \underline{\quad}$; share of the epistemic output in the total: $\underline{\quad}\,\%$.
(c) Complete: the expected squared error of the ensemble mean against a new label is $\underline{\quad} + \underline{\quad} = \underline{\quad}$. The reported total is larger by $\underline{\quad}$, because $\underline{\qquad}$.
(d) Which of the four numbers 0.0079, $\bar b^2$, aleatoric and epistemic could you obtain on flight data without truth, and how?

### P2. Bias, capacity and the two terms (goal and hint)

Least squares on a fixed design, $\mathbf y = \mathbf m + \boldsymbol\varepsilon$, noise covariance $\sigma^2I$, $\hat\sigma^2 = \lVert(I - H)\mathbf y\rVert^2/(N - p)$.

(a) Show $\mathbb E\,\hat\sigma^2 = \sigma^2 + \lVert(I - H)\mathbf m\rVert^2/(N - p)$.
(b) Show that the variance of $\hat\mu(x)$ over replicates of the noise does not contain $\mathbf m$, and that it cannot increase when the class is reduced to a subspace.
(c) For a mean–variance model with a free variance function, in the population limit, show that the variance output is $\sigma^2 + b_w^2$ and that its average excess is at least that of the squared-error fit.
(d) $N = 64$, $\sigma^2 = 0.09$, orthonormal columns, $p = 3$, missed structure of mean square 0.18. Evaluate $\mathbb E\,\hat\sigma^2$, the variance of the mean over replicates, and its true mean squared error.
(e) Name one epistemic estimate that the misfit inflates, and say why this does not rescue it.

*Hint.* $I - H$ is a projection: use its trace. For (b), write the variance as a maximum over coefficient vectors.

### P3. A decision under a credal set (bare)

Extreme points over (healthy, drought, disease): $(0.7, 0.2, 0.1)$, $(0.5, 0.4, 0.1)$, $(0.6, 0.1, 0.3)$. Irrigating costs 1; not irrigating costs 4 under drought and nothing otherwise.

(a) Give the lower and upper probability of each class.
(b) Give the interval of expected loss without irrigation. Which action does $\Gamma$-minimax choose? Which fact would change it?
(c) Is $(0.7, 0.1, 0.2)$ in the credal set? It respects all three intervals of (a). What does that say about reporting intervals per class?

### P4. Combining sources (bare)

(a) $m_1(\{\text{drought}\}) = 0.6$, $m_1(\Omega) = 0.4$; $m_2(\{\text{drought, disease}\}) = 0.7$, $m_2(\Omega) = 0.3$. Combine them and give belief and plausibility of drought and of disease.
(b) Do the same for Zadeh's example, with $\kappa$.
(c) Show that Bayes' rule with a uniform prior and likelihoods $(0.99, 0, 0.01)$ and $(0, 0.99, 0.01)$ for (drought, healthy, disease) gives the same answer as (b). What does this say about the objection?

### P5. The budget with bounds (bare)

Radiance terms $A + B = 207.22$, $F = 1.5$, band bound $a = 0.2598\,\%$ per band, common bound $a_c = 3.464\,\%$.

(a) Mean of 900 pixels, 0.733 noise per pixel. Compute the GUM half-width $1.96\,u$ and the credal half-width.
(b) How small must $a$ be for the largest systematic error to stay within 0.15 (10 % of $F$)?
(c) Two errors are each bounded by $\pm a$. With independent rectangular distributions, what is the probability that their difference is at most $a$ in magnitude? What do the bounds alone say about that event?

### P6. Dilation, and a contour (bare)

(a) $Y$ is a fair coin. $X$ is an independent coin with unknown probability $q \in [0, 1]$ of heads. You are told $Z = 1$ if $X$ and $Y$ agree and 0 otherwise. Compute $P(Y = \text{heads} \mid Z = 1)$ as a function of $q$, and its lower and upper value. Compare with those before $Z$ was known.
(b) For $\hat F = 1.5$, $u = 0.234$, give the contour $\pi(1.0)$, the possibility and the necessity of $F < 1$, and the probability of $F < 1$ under a normal distribution centred on $\hat F$.

---

## Section C — cumulative (unlabelled)

### C1.

Of the error of $\bar F$ only the standard uncertainty is known, $u = 0.234$; the shape of the distribution is not, and the mean is zero. Describe the credal set. What half-width has lower probability 0.95, and which inequality is this?

### C2.

The band depth has prior $\mathcal N(m_0, 0.004^2)$ and the reference panel gives $0.4035$ with standard uncertainty 0.0012. The model behind the prior only supports $m_0 \in [0.396, 0.404]$. Give the set of posterior means and its width as a percentage of $d = 0.40$. Compare with the requirement of 0.147 %.

### C3.

You hold the camera still over a static target and take 50 frames. The scatter within each pixel is used as "the aleatoric term". Which effects of the camera model are in it, which are not, and where do the others appear when a smooth model is fitted across pixels?
