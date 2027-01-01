# Problems — Week 1.3

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.3`. Suggested time 2.5 h.

---

## Section A — this week

### P1. Two faces of the Fisher information (completion)

Assume the regularity conditions R.

(a) Complete: $\mathbb E[s] = \int \dfrac{\partial_\theta p}{p}\, p\, dx = \underline{\qquad} = 0$. State where R was used.
(b) Show that $\mathbb E[s^2] = -\mathbb E[\partial_\theta^2 \log p]$.
(c) Verify both expressions for $X \sim \mathcal N(\mu, \sigma^2)$ with $\sigma$ known and parameter $\mu$.

### P2. Photon counting (goal and hint)

$N_1, \dots, N_n$ are independent $\mathrm{Poisson}(\lambda)$ photon counts.

(a) Find the Fisher information for $\lambda$ in one observation and the Cramér–Rao bound for $n$ observations.
(b) Show that the sample mean is unbiased and attains the bound.
(c) State the bound in terms of the relative uncertainty of $\hat\lambda$ and the total number of photons collected. What does it say about improving a radiance measurement?

*Hint.* $\log p(N; \lambda) = N \log \lambda - \lambda - \log N!$.

### P3. Cramér–Rao (bare)

Prove the Cramér–Rao bound for an unbiased estimator from $n$ independent observations, stating each assumption where it is used. Then say exactly when equality holds.

### P4. Two parameters

For $X \sim \mathcal N(\mu, \sigma^2)$ with both parameters unknown, take $\theta = (\mu, \sigma^2)$.

(a) Compute the $2 \times 2$ information matrix for one observation.
(b) Give the Cramér–Rao bound for unbiased estimation of $\sigma^2$ from $n$ observations.
(c) The unbiased $s^2$ has variance $2\sigma^4/(n - 1)$. Does it attain the bound? Does any unbiased estimator?
(d) Among estimators $c \sum (x_i - \bar x)^2$, which $c$ minimises the mean squared error? (Use that $\sum (x_i - \bar x)^2/\sigma^2 \sim \chi^2_{n - 1}$, with mean $n - 1$ and variance $2(n - 1)$.)

### P5. The delta method on the case study

Twenty frames; per-frame noise standard deviations $\sigma_\text{in} = 0.3131$ and $\sigma_\text{out} = 0.7714$, independent; irradiances exact with $E_\text{in} = 480$, $E_\text{out} = 1200$.

(a) Give the standard error of $\hat F$ and a 95 % confidence interval half-width.
(b) The two cameras are now triggered together and share a fluctuation of the light source, so that the frame-to-frame correlation between $L_\text{in}$ and $L_\text{out}$ is $+0.8$. Recompute the standard error.
(c) An analyst computes the standard error from the two marginal standard deviations, ignoring the correlation in (b). By what factor are they wrong, and how would resampling have protected them if done correctly? What is "correctly" here?

### P6. A bootstrap by hand

The sample is $\{1, 2, 6\}$ and the statistic is the mean.

(a) How many ordered resamples are there, and what is the probability that a resample contains all three values?
(b) Compute the exact bootstrap standard deviation of the mean without enumerating, and compare it with $s/\sqrt n$.
(c) For a sample of size $n$ with distinct values, what is the probability that the resample maximum equals the sample maximum? Evaluate for $n = 20$ and as $n \to \infty$, and say why this breaks the bootstrap for the maximum.

### P7. The wrong noise model

A camera reports $\mathrm{DN} = K \times (\text{electrons})$ with Poisson electrons, so $\mathbb E[\mathrm{DN}] = \lambda$ and $\mathbb V[\mathrm{DN}] = K\lambda$. An analyst fits a Poisson model to the DN values.

(a) What does the analyst's MLE of $\lambda$ converge to? Is it a good estimate?
(b) Compute $A$ and $B$ of the sandwich formula and the true asymptotic variance of $\hat\lambda$. Compare with the model-based variance.
(c) Give the actual coverage of the analyst's nominal 95 % interval for $K = 2$ and for $K = 0.5$.

---

## Section C — cumulative

### C1.

Over 10 000 independent repetitions, nominal 95 % intervals contained the truth 9436 times. Is the method miscalibrated? Answer once as a scientist deciding whether to investigate, and once as the author of an automated test that must not raise false alarms. Are the two answers in conflict?

### C2.

From 20 frames a delta-method interval for $F$ is $1.52 \pm 0.34$. The radiometric coefficients of both cameras come from one spectrometer reading with a relative standard uncertainty of 2 %, and the irradiances are exact. Give the combined standard uncertainty of $F$. Which part would shrink with 2000 frames, and to what?

### C3.

You need an interval for the mean of $n = 50$ independent readings known to lie in $[0, 1]$, with sample mean 0.30 and sample standard deviation 0.10. Give (a) the $t$-interval and (b) an interval with a finite-sample guarantee. Under what circumstances would you report (b) despite its width?
