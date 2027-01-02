# Problems — Week 3.13

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.13`. **Core, 1 h: P2 (the derivation) and P1.** The time budget of this week covers these two. P3–P6 and Section C are optional, about 2 h in all; if you do one more, take P5.

Entropies and information in nats.

---

## Section A — this week

### P1. Three pixels, two hypotheses (completion) — core

The posterior consists of two equally probable parameter values, $\theta_1$ and $\theta_2$. The probabilities of the label 1 are

| Pixel | under $\theta_1$ | under $\theta_2$ |
|---|---|---|
| a | 0.50 | 0.50 |
| b | 0.90 | 0.10 |
| c | 0.99 | 0.95 |

Binary entropies: $h(0.5) = 0.693$, $h(0.1) = 0.325$, $h(0.01) = 0.056$, $h(0.05) = 0.199$, $h(0.03) = 0.135$.

(a) Complete the predictive form. Pixel a: $\underline{\quad} - \underline{\quad} = \underline{\quad}$. Pixel b: $\underline{\quad} - \underline{\quad} = \underline{\quad}$. Pixel c: $\underline{\quad} - \underline{\quad} = \underline{\quad}$.
(b) Complete the parameter form for pixel b: the entropy of $\theta$ before is $\underline{\quad}$; after the label 1 the probabilities of $\theta_1, \theta_2$ are $\underline{\quad}, \underline{\quad}$, with entropy $\underline{\quad}$; after the label 0 the entropy is $\underline{\quad}$; the expected reduction is $\underline{\quad}$.
(c) Rank the pixels by predictive entropy and by BALD.

### P2. BALD in both forms (goal and hint) — core

(a) Derive $H[\theta \mid \mathcal D] - \mathbb E_y H[\theta \mid \mathcal D, x, y] = H[y \mid x, \mathcal D] - \mathbb E_\theta H[y \mid x, \theta]$. State where you use that choosing $x$ is not itself informative about $\theta$.
(b) Evaluate it for $y = f(x) + \varepsilon$ with $f(x) \mid \mathcal D \sim \mathcal N(\mu, v)$ and noise variance $\sigma^2(x)$.
(c) Under which condition does BALD rank candidates like the posterior variance $v$? Give two candidates for which it does not.

*Hint.* Write both sides as an expectation over the joint distribution of $y$ and $\theta$ and use Bayes' rule inside the logarithm.

### P3. Expected improvement (bare)

You minimise; the best value so far is $-3.2$. Candidate A has $\mu = -3.1$, $s = 0.05$; candidate B has $\mu = -2.8$, $s = 0.5$.

(a) Derive the closed form of $\mathbb E[(y_\text{best} - f)_+]$.
(b) Compute it for A and B. Which is evaluated next?
(c) What does EI tend to as $s \to 0$? What does that say about a point already evaluated without noise?

### P4. Information about fluorescence (bare)

One pixel-frame measures $F$ with standard deviation 0.636; prior $F \sim \mathcal N(1, 1^2)$.

(a) Compute the EIG for one and for six pixel-frames, in nats and bits.
(b) Show that for $n$ repetitions $d\,\mathrm{EIG}/d\ln n = d_s/2$, and use it to estimate the gain of going from six to twelve frames. Compare with the exact value.
(c) Show that under quadratic loss the value of information is $\mathbb V_\text{prior}\,(1 - e^{-2\,\mathrm{EIG}})$, and evaluate the factor for one pixel-frame.
(d) The in-band image alone carries 0.002 nat about $F$, the continuum image 0.0003, both together 0.622. Which step of the proof of submodularity fails?

### P5. Calibrating on chosen points (bare)

Half of the target inputs are quiet and half are noisy. The residual is $\mathcal N(0, \sigma_q^2)$ or $\mathcal N(0, \sigma_n^2)$ with $\sigma_n = 10\,\sigma_q$. A 90 % interval of constant half-width is calibrated on a large set of chosen points.

(a) Compute the coverage over the target if only noisy points were chosen, and if only quiet points were chosen.
(b) Which rule of this week tends to do which, and why is the asymmetry of the two errors important?
(c) Show that with intervals $\pm q\,\sigma(x)$ and standardised scores the choice does no harm. What has to be true?

### P6. The nested estimator (bare)

(a) Prove that the nested Monte Carlo estimator of the EIG is biased upwards for every $M$.
(b) Use the leading term $(e^{2\,\mathrm{EIG}} - 1)/2M$ to find the $M$ needed for a bias of 0.05 nat with one pixel-frame ($\lambda^2 = 2.47$) and with a hundred ($\lambda^2 = 247$).
(c) You have a budget of $NM = 10^6$ likelihood evaluations. Explain why $N = 10^5$, $M = 10$ is a poor choice for the second case although its error bar is small.

---

## Section C — cumulative (unlabelled)

### C1.

A look at the reference panel would carry 1.5 nat about the band depth. The line just flown will be accepted whatever the look shows, because there is no time to fly it again. What is the look worth, and how would you change the utility?

### C2.

A calibration has four exposures. Design 1 places them at 60, 90, 120 and 150; design 2 places two at 60 and two at 150. Compare the determinants of $X^\top X$, the information about offset and gain under a flat prior, and the standard deviation of the gain (noise 30 DN). Why might you still fly design 1?

### C3.

Ten filter designs are in fact equally good. Each is evaluated once with a noise of 0.1 in $\ln u(F)$, and the best result is reported. By how much is its $u(F)$ understated on average? What is the remedy?
