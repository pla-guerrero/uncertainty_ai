# Solutions — Week 3.11

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 5.** Take large $\lambda$ and the clock $u = a^2$. Near the data end both samplers add noise at unit rate, and a pull of strength $\lambda$ balances that noise at the variance $1/(2\lambda)$. DPS applies the pull $\lambda$ throughout, so its samples settle into this balance and stay there. The exact guidance has the strength $\lambda/(1 + \lambda(1 - u))$, which reaches $\lambda$ only at the last moment: with $1 - u = c/\lambda$ left to run its samples still have the variance $(1 + c)/\lambda$, and they contract to $1/\lambda$ exactly when the clock stops. In the last stretch the two pulls are nearly the same, but the two populations of samples are not: one comes from a wider distribution and is stopped in time, the other has already settled. Nothing in the late steps widens the second one. An error in a sampler acts through the history of the samples, not through the quality of the last step.

**Section 6.** DPS forgets that $\mathbf x_0$ is still uncertain given $\mathbf x_t$. What it forgets has the size $HC_tH^\top$, and it matters only in comparison with the noise $R$ to which it should have been added. With a poor instrument $R$ is large and the forgotten term is a small correction; in addition the guidance is weak and the samples are essentially draws from the prior, which the network produces correctly. With a good instrument the forgotten term is the larger of the two. This is the opposite of the usual experience that better data make the choice of method less important.

---

## P1

(a) Prior score $-0.8$. $\hat x_0 = (0.8 + 0.64 \times (-0.8))/0.6 = 0.48$, which is $a\,x_t$. Variance $s^2 = 0.64$.

(b) $y - \hat x_0 = 0.72$. DPS: $0.6 \times 0.72/0.0625 = 6.91$. Exact: $0.432/(0.0625 + 0.64) = 0.615$. Ratio $11.24 = 1 + 16 \times 0.64$, with $\lambda = 16$.

(c) DPS: $0.48 + 1.0667 \times 6.912 = 7.85$. Exact: $0.48 + 1.0667 \times 0.6149 = 1.136$. A compromise between a prior guess of 0.48 and a datum of 1.2 cannot lie outside the interval between them. The DPS value of 7.85 is no estimate of anything; the sampler survives it only because one small step follows it with a small weight, and because the next step pulls back.

(d) Precisions $1/0.64 = 1.5625$ at 0.48 and 16 at 1.2: $(0.75 + 19.2)/17.5625 = 1.136$. It agrees with the exact guidance, as the conditional version of Tweedie's formula demands.

## P2

(a) $p_t(\mathbf x_t) = \int\phi_t\,dP(\mathbf x_0)$ with $\phi_t = \mathcal N(\mathbf x_t; a\mathbf x_0, s^2I)$. The normal density has a bounded gradient, so $\nabla p_t = \int\phi_t\,(a\mathbf x_0 - \mathbf x_t)/s^2\,dP(\mathbf x_0)$. Divide by $p_t$: $\phi_t\,dP/p_t$ is the conditional distribution of $\mathbf x_0$, so $\nabla\log p_t = \big(a\,\mathbb E[\mathbf x_0 \mid \mathbf x_t] - \mathbf x_t\big)/s^2$, and $\mathbb E[\mathbf x_0 \mid \mathbf x_t] = \big(\mathbf x_t + s^2\nabla\log p_t\big)/a$. Nothing was assumed about $P$.

(b) $\nabla\log p_t(\mathbf x_t \mid \mathbf y) = \nabla\log p_t(\mathbf x_t) + \nabla\log p_t(\mathbf y \mid \mathbf x_t)$, exact, since $p(\mathbf y)$ does not depend on $\mathbf x_t$. $p_t(\mathbf y \mid \mathbf x_t) = \int p(\mathbf y \mid \mathbf x_0)\,p(\mathbf x_0 \mid \mathbf x_t)\,d\mathbf x_0$, exact if $\mathbf y$ depends on $\mathbf x_t$ only through $\mathbf x_0$. DPS then replaces $\mathbb E[p(\mathbf y \mid \mathbf x_0) \mid \mathbf x_t]$ by $p(\mathbf y \mid \mathbb E[\mathbf x_0 \mid \mathbf x_t])$. This is the approximation. Differentiating the result through the denoiser is exact again.

(c) For the standard normal prior $p_t$ is standard normal, the score is $-x_t$, $\hat x_0 = ax_t$ and $\mathbb V[x_0 \mid x_t] = s^2$. So $y \mid x_t \sim \mathcal N(ax_t, \sigma^2 + s^2)$ and $g_\text{exact} = a(y - ax_t)/(\sigma^2 + s^2)$. DPS has $\mathcal N(ax_t, \sigma^2)$ and $g_\text{DPS} = a(y - ax_t)/\sigma^2$. Ratio $1 + s^2/\sigma^2 = 1 + \lambda s^2$: from $1 + \lambda$ at the noise end to 1 at the data end.

## P3

(a) Section 6 of the notes. The two lines to have: $\frac{d}{du}(\sqrt u\,e^{\lambda u}m) = \lambda y\,e^{\lambda u}$ and $\frac{d}{du}(u\,e^{2\lambda u}V) = e^{2\lambda u}$, giving $m = (1 - e^{-\lambda})y$ and $V = (1 - e^{-2\lambda})/2\lambda$.

(b) Replace $\lambda$ by $\lambda_u = \lambda/(1 + \lambda(1 - u))$. Since $\int\lambda_u\,du = -\log(1 + \lambda(1 - u))$, the integrating factors are $\sqrt u/(1 + \lambda(1 - u))$ and $u/(1 + \lambda(1 - u))^2$. Mean: $\int_0^1\lambda y\,(1 + \lambda(1 - u))^{-2}du = y\big(1 - \tfrac{1}{1 + \lambda}\big) = \lambda y/(1 + \lambda)$. Variance: $\int_0^1(1 + \lambda(1 - u))^{-2}du = \tfrac1\lambda\big(1 - \tfrac1{1 + \lambda}\big) = 1/(1 + \lambda)$. Both factors equal 1 at $u = 1$, so these are the final values: the posterior.

(c) $V < 1/(1 + \lambda) \iff (1 - \lambda)e^{2\lambda} < 1 + \lambda$. True for $\lambda \ge 1$ because the left side is not positive; for $\lambda < 1$ it is $2\lambda < \log\frac{1 + \lambda}{1 - \lambda}$, whose series is $2(\lambda + \lambda^3/3 + \dots)$. For large $\lambda$ both means tend to $y$ and the sd ratio to $1/\sqrt2$; the difference of the means, $y/(1 + \lambda)$ up to an exponentially small term, is negligible against the posterior sd $1/\sqrt{1 + \lambda}$. Coverage $2\Phi(1.96/\sqrt2) - 1 = 0.834$.

## P4

(a) $\zeta$ multiplies $\lambda$ wherever it occurs: $m = (1 - e^{-\zeta\lambda})y$, $V = (1 - e^{-2\zeta\lambda})/(2\zeta\lambda)$.

(b) Small $\lambda$: $V \approx 1 - \zeta\lambda$ against $1 - \lambda$, so $\zeta \to 1$. Large $\lambda$: $1/(2\zeta\lambda)$ against $1/\lambda$, so $\zeta \to \tfrac12$. No constant serves both.

(c) Averaging 16 pixels makes $\lambda = 16$. $V = (1 - e^{-25.6})/25.6 = 0.0391$ against $1/17 = 0.0588$: standard deviation too small by the factor 0.81. The tuned method has returned to overconfidence exactly where the data became good.

## P5

(a) Half the score and no noise: $dx/d\tau = \tfrac12\beta x + \tfrac12\beta\big(-x + a\lambda(y - ax)\big)$, so with $du = \beta u\,d\tau$, $dx/du = -\tfrac12\lambda x + \lambda y/(2\sqrt u)$. Two solutions with different starting values differ by the factor $e^{-\lambda/2}$ at $u = 1$; the initial variance 1 becomes $e^{-\lambda}$.

(b) The guided score (or its discretisation) is not the score of a diffused distribution: with the correct score both samplers end in the same distribution. So at least one is wrong, and in general both are. Check first that the steps are small enough. Agreement proves nothing about the posterior: the unguided sampler agrees with itself in both versions and returns the prior.

(c) No. Here theory says that the stochastic one is closer (0.353 and 0.135 against 0.447 for $\lambda = 4$), but the disagreement alone does not.

## P6

(a) Section 8: the diagonal terms are zero, so $\mathbb E\big[\tfrac{1}{2M^2}\sum_{i,j}\lvert X_i - X_j\rvert\big] = \tfrac12(1 - \tfrac1M)\mathbb E\lvert X - X'\rvert$, which is smaller than it should be by $\mathbb E\lvert X - X'\rvert/2M$; it enters with a minus sign.

(b) $c = q/\sqrt{2 - q^2}$, $q = 1 - 1/M$: 0.378, 0.825 and 0.961.

(c) $2/(M + 1) = 0.10$: 19 members.

(d) No. Divided by $1 + 1/M$ the scores are $0.62/1.1 = 0.564$ and $0.58/1.02 = 0.569$; the CRPS of the correct standard normal is $1/\sqrt\pi = 0.564$. The difference of the raw scores is the ensemble size. To a user who receives the members as they are, B is nevertheless the better product.

---

## C1

The rank histogram is flat and the coverage nominal: truth and members are exchangeable draws from the population (Week 2.6). The CRPS detects it, because it also rewards sharpness. Expected CRPS of a calibrated normal forecast: $s/\sqrt\pi$. Posterior: $0.447/\sqrt\pi = 0.252$; prior: $0.564$. The difference of 0.312 is large, while the DPS error of this week changes the CRPS by a few per cent and the ranks strongly. The two tools are complementary.

## C2

The band-depth error is $254.6 \times 0.0006 = 0.153$ in $F$, so the correct noise of one block is $\sqrt{0.10^2 + 0.153^2} = 0.183$. Posterior standard deviation with it: $(0.5^{-2} + 0.183^{-2})^{-1/2} = 0.172$. With the noise alone: 0.098, a factor 0.57. The guidance approximation with $\lambda = 25$ takes another factor 0.72 and returns 0.071: 0.41 of the correct value in total. The larger error is the omitted term, and no improvement of the sampler touches it. Had the likelihood contained both terms, $\lambda$ would be 7.5 and DPS would return 0.129, which is 0.75 of the correct value. The sensitivity $-254.6$ belongs to reflectance 0.40.

## C3

The effective sample size of the chain for $F$, and the number of independent members of the sampler. A standard error of 0.027 corresponds to $(0.53/0.027)^2 = 385$ independent draws, which 8000 correlated draws between two humps of a posterior may or may not be worth. Also the split $\hat R$ of several chains. If the chain's standard error is much smaller than 0.027, and the sampler's as well, the difference is real. For two unknowns a grid settles it, as in the lab.
