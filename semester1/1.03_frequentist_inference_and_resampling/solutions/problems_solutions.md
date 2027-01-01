# Solutions — Week 1.3

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The support $[0, \theta]$ depends on $\theta$, so differentiation cannot be exchanged with integration: the boundary moves. Directly, $\log p = -\log\theta$ on the support, so $s = -1/\theta$ for every observation and $\mathbb E[s] = -1/\theta \ne 0$. Consequently the Cramér–Rao bound does not apply, and indeed the maximum of the sample estimates $\theta$ with an error of order $1/n$, faster than any regular problem allows.

**Section 9.** For the Poisson model $s = x/\lambda - 1$ and $\partial_\lambda s = -x/\lambda^2$. Under the true distribution, at $\lambda^\ast = \mathbb E[X] = \lambda$: $A = \mathbb E[X]/\lambda^2 = 1/\lambda$ and $B = \mathbb V[X]/\lambda^2 = K\lambda/\lambda^2 = K/\lambda$. So $A^{-1} B A^{-1} = \lambda \cdot (K/\lambda) \cdot \lambda = K\lambda = \mathbb V[X]$.

---

## P1

(a) The blank is $\int \partial_\theta p\, dx = \partial_\theta \int p\, dx = \partial_\theta 1$. R is used twice: the support does not move with $\theta$, and the derivative passes through the integral.

(b) $\partial_\theta^2 \log p = \dfrac{\partial_\theta^2 p}{p} - \left(\dfrac{\partial_\theta p}{p}\right)^2$. Taking expectations, $\mathbb E[\partial_\theta^2 p / p] = \int \partial_\theta^2 p\, dx = \partial_\theta^2 1 = 0$, so $\mathbb E[\partial_\theta^2 \log p] = -\mathbb E[s^2]$.

(c) $\log p = -\tfrac12 \log(2\pi\sigma^2) - (x - \mu)^2/(2\sigma^2)$. $s = (x - \mu)/\sigma^2$, so $\mathbb E[s^2] = \sigma^2/\sigma^4 = 1/\sigma^2$. And $\partial_\mu^2 \log p = -1/\sigma^2$, whose negative expectation is $1/\sigma^2$.

## P2

(a) $s = N/\lambda - 1$ and $\partial_\lambda s = -N/\lambda^2$, so $I(\lambda) = \mathbb E[N]/\lambda^2 = 1/\lambda$. The bound for $n$ observations is $\lambda/n$.

(b) $\mathbb E[\bar N] = \lambda$ and $\mathbb V[\bar N] = \lambda/n$, equal to the bound. Consistent with the equality condition: $\bar N - \lambda = (\lambda/n) S_n$ is proportional to the total score.

(c) $\mathbb V[\hat\lambda]/\lambda^2 = 1/(n\lambda)$: the relative standard uncertainty is at best $1/\sqrt{N_\text{total}}$, where $N_\text{total} = n\lambda$ is the expected number of photons collected. No processing of the same photons does better. The only ways to improve a shot-noise-limited radiance are to collect more photons (exposure, aperture, binning, frames) or to stop losing them (quantum efficiency).

## P3

Let $p_n$ be the joint density and $S_n = \partial_\theta \log p_n$ the total score.

1. Unbiasedness, for all $\theta$: $\int T\, p_n\, dx = \theta$.
2. Differentiate under the integral (R): $\int T\, \partial_\theta p_n\, dx = 1$, that is $\mathbb E[T S_n] = 1$.
3. $\mathbb E[S_n] = 0$ (R), so $\mathrm{Cov}(T, S_n) = 1$.
4. Cauchy–Schwarz: $1 \le \mathbb V[T]\, \mathbb V[S_n]$.
5. Independence: $\mathbb V[S_n] = n I(\theta)$. Hence $\mathbb V[T] \ge 1/(nI)$.

Equality in step 4 holds if and only if $T - \theta = a(\theta)\, S_n$ almost surely for some function $a$. Integrating that relation shows the model must be an exponential family with $T$ its sufficient statistic, estimating its mean parameter. Outside that case the bound is not attained at any finite $n$, only asymptotically by the MLE.

## P4

(a) With $v = \sigma^2$: $\partial_\mu \log p = (x - \mu)/v$, $\partial_v \log p = -\dfrac{1}{2v} + \dfrac{(x - \mu)^2}{2v^2}$.

Second derivatives: $\partial_\mu^2 = -1/v$; $\partial_\mu \partial_v = -(x - \mu)/v^2$, expectation 0; $\partial_v^2 = \dfrac{1}{2v^2} - \dfrac{(x - \mu)^2}{v^3}$, expectation $\dfrac{1}{2v^2} - \dfrac{1}{v^2} = -\dfrac{1}{2v^2}$.

$$I(\mu, \sigma^2) = \begin{pmatrix} 1/\sigma^2 & 0 \\ 0 & 1/(2\sigma^4) \end{pmatrix} .$$

(b) The matrix is diagonal, so the bound for $\sigma^2$ is $2\sigma^4/n$.

(c) $2\sigma^4/(n - 1) > 2\sigma^4/n$: not attained. No unbiased estimator attains it, because the score for $v$ is an affine function of $(x - \mu)^2$ with the unknown $\mu$, not of any statistic. $s^2$ is nevertheless the best unbiased estimator; the bound is simply not sharp here.

(d) Let $Q = \sum (x_i - \bar x)^2$, with $\mathbb E[Q] = (n - 1)\sigma^2$ and $\mathbb V[Q] = 2(n - 1)\sigma^4$. The estimator $cQ$ has variance $2(n - 1) c^2 \sigma^4$ and bias $(c(n - 1) - 1)\sigma^2$, so

$$\mathrm{MSE}(c) = \sigma^4 \big[ 2(n - 1) c^2 + (c(n - 1) - 1)^2 \big],$$

and setting the derivative to zero gives $c = 1/(n + 1)$. The divisors $n - 1$ (unbiased), $n$ (maximum likelihood) and $n + 1$ (minimum mean squared error) are three answers to three different questions.

## P5

(a) $c_1 = E_\text{out}/D = 5/3$, $c_2 = -E_\text{in}/D = -2/3$.

$$\mathbb V[F_i] = (1.6667 \times 0.3131)^2 + (0.6667 \times 0.7714)^2 = 0.2723 + 0.2645 = 0.5368, \qquad \sigma_F = 0.7327 .$$

Standard error $0.7327/\sqrt{20} = 0.1638$; half-width $t_{0.975, 19} \times 0.1638 = 2.093 \times 0.1638 = 0.343$.

(b) Add $2 c_1 c_2 \rho\, \sigma_1 \sigma_2 = 2 \times 1.6667 \times (-0.6667) \times 0.8 \times 0.3131 \times 0.7714 = -0.4294$:

$$\mathbb V[F_i] = 0.5368 - 0.4294 = 0.1074, \qquad \sigma_F = 0.3277, \qquad \text{standard error } 0.0733 .$$

(c) Ignoring the correlation gives $0.1638$ instead of $0.0733$: too large by a factor of 2.24. Resampling protects against this only if the resampled unit is the *frame pair*: draw frame indices and take both cameras' values for each drawn index, so that the pairing, and with it the correlation, is preserved. Resampling the two cameras' frames separately reproduces the analyst's error exactly. The unit of resampling must be the unit that is independent.

## P6

(a) $3^3 = 27$ ordered resamples. All three values appear in $3! = 6$ of them: probability $6/27 = 2/9$.

(b) Under $\hat F_n$ each draw has mean 3 and variance $\tfrac13[(1 - 3)^2 + (2 - 3)^2 + (6 - 3)^2] = 14/3$. The mean of three independent draws has variance $14/9$, standard deviation $1.247$. The usual estimate is $s/\sqrt n = \sqrt{7}/\sqrt{3} = 1.528$. Their ratio is $\sqrt{(n - 1)/n} = \sqrt{2/3} = 0.816$: the bootstrap uses the divisor $n$.

(c) The resample contains the sample maximum unless all $n$ draws miss it: $1 - (1 - 1/n)^n$. For $n = 20$ this is $0.6415$, and the limit is $1 - e^{-1} = 0.632$. The bootstrap distribution of the maximum therefore has an atom of about 63 % at the observed maximum and can never exceed it, whereas the true sampling distribution of the maximum is continuous and the true parameter lies above every observed maximum. The bootstrap fails because the maximum is not a smooth functional of the distribution.

## P7

(a) The Poisson score equation $\sum (x_i/\lambda - 1) = 0$ gives $\hat\lambda = \bar x$, which converges to $\mathbb E[\mathrm{DN}] = \lambda$ whatever the distribution. The estimate is good. Only its claimed precision is wrong.

(b) From section W: $A = 1/\lambda$, $B = K/\lambda$, so the asymptotic variance of $\hat\lambda$ is $A^{-1} B A^{-1}/n = K\lambda/n$. The model-based variance is $1/(nA) = \lambda/n$, wrong by the factor $K$.

(c) The analyst's interval is $\hat\lambda \pm 1.96 \sqrt{\lambda/n}$ while $\hat\lambda$ has standard deviation $\sqrt{K\lambda/n}$. Coverage $= P(|Z| \le 1.96/\sqrt K)$: for $K = 2$, $2\Phi(1.386) - 1 = 83.4\,\%$; for $K = 0.5$, $2\Phi(2.772) - 1 = 99.4\,\%$.

---

## C1

Standard error of the observed coverage under the null: $\sqrt{0.95 \times 0.05/10\,000} = 0.00218$. The deviation is $(0.9436 - 0.95)/0.00218 = -2.94$ standard errors; two-sided $p = 0.0033$.

*As a scientist:* yes, investigate. The shortfall of 0.6 points is small but the evidence for it is strong at conventional levels, and an exact 95 % interval for the coverage, $[0.9389, 0.9480]$, excludes 0.95.

*As the author of an automated test at $\alpha = 0.001$:* the exact 99.9 % interval is $[0.9356, 0.9509]$, which contains 0.95, so the test passes.

No conflict. The two roles weigh the errors differently. The test guards a suite of many checks against false alarms and accepts that it will miss small defects at this $n$; the scientist looking at one result can afford to follow a lead. A defect of 0.6 points that matters should be given a test with enough cases to see it: by the sample-size formula of Week 1.2, about 11 000 for 80 % power at the 5 % level, and more at the test's stricter level.

## C2

The frame-based standard error is $0.34/2.093 = 0.162$. The calibration error is common to both radiances, so it acts as one relative factor on $F$ (Week 1.1): $0.02 \times 1.52 = 0.030$. These are independent:

$$u_c(F) = \sqrt{0.162^2 + 0.030^2} = 0.165 .$$

With 2000 frames the first term falls by $\sqrt{100}$ to $0.016$ and the total becomes $\sqrt{0.016^2 + 0.030^2} = 0.034$. The calibration term is then the floor. This is the favourable case; any part of the calibration error that is *not* common to the two bands is amplified by about 70 and would dominate long before.

## C3

(a) $0.30 \pm t_{0.975, 49} \times 0.10/\sqrt{50} = 0.30 \pm 2.010 \times 0.01414 = 0.30 \pm 0.028$.

(b) Hoeffding, range 1: $0.30 \pm \sqrt{\log(40)/100} = 0.30 \pm 0.192$.

Report (b) when the guarantee has to hold without trust in the distribution: an automated accept/reject decision, a safety argument, data that may contain a few extreme values that a sample of 50 has not yet shown, or a regulator who will not accept "approximately normal". Otherwise (a), with a check of its assumptions, is the informative answer. An interval using the observed variance with a finite-sample guarantee lies in between and is often the right compromise.
