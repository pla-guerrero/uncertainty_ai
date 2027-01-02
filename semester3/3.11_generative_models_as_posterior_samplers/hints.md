# Hints — Week 3.11

## P1
1. For a standard normal population $p_t$ is standard normal too.
2. The exact guidance divides by $\sigma^2 + s^2$, DPS by $\sigma^2$.
3. For (d): given $x_t$, $x_0$ has mean 0.48 and variance 0.64; the datum adds precision 16.

## P2
1. $\nabla_{\mathbf x_t}\mathcal N(\mathbf x_t; a\mathbf x_0, s^2I)$ is the density times $(a\mathbf x_0 - \mathbf x_t)/s^2$.
2. Bayes' rule for $p_t(\mathbf x_t \mid \mathbf y)$; then write $p_t(\mathbf y \mid \mathbf x_t)$ as an integral over $\mathbf x_0$. Where would you need more than the mean of $\mathbf x_0$?
3. For (c): $y = x_0 + n$ with $x_0 \mid x_t \sim \mathcal N(ax_t, s^2)$.

## P3
1. The guided score is $-x + a\lambda(y - ax)$; $du = \beta u\,d\tau$.
2. Integrating factors $\sqrt u\,e^{\lambda u}$ for the mean and $u\,e^{2\lambda u}$ for the variance. In (b), replace $\lambda$ by $\lambda/(1 + \lambda(1 - u))$.
3. In (b) the integral of $\lambda/(1 + \lambda(1 - u))$ is $-\log(1 + \lambda(1 - u))$. In (c) compare $e^{2\lambda}$ with $(1 + \lambda)/(1 - \lambda)$.

## P4
1. The weight enters only through $\zeta\lambda$.
2. Expand $(1 - e^{-2\zeta\lambda})/(2\zeta\lambda)$ to first order for small $\lambda$; drop the exponential for large $\lambda$.
3. Averaging 16 pixels multiplies $\lambda$ by 16.

## P5
1. The ordinary equation has half the score and no noise term.
2. In the clock $u$: $dx/du = -\tfrac12\lambda x + \lambda y/(2\sqrt u)$.
3. Both share their marginals under what condition on the score?

## P6
1. How many of the $M^2$ pairs are a member with itself?
2. $\mathbb E\lvert cX - Y\rvert = \sqrt{2/\pi}\sqrt{1 + c^2}$ and $\mathbb E\lvert X - X'\rvert = 2c/\sqrt\pi$.
3. Under exchangeability the outcome is outside with probability $2/(M + 1)$. For (d), divide each score by $1 + 1/M$.

## C1
1. Week 2.6: what does the prior do in simulation-based calibration?
2. Calibration and sharpness are different (Week 1.11).
3. The expected CRPS of a calibrated normal forecast with standard deviation $s$ is $s/\sqrt\pi$.

## C2
1. $\partial F/\partial d = -254.6$ holds for this reflectance.
2. Posterior variance with the full noise, with the noise alone, and the DPS variance with the noise alone.
3. $\lambda = (0.5/0.10)^2 = 25$.

## C3
1. Draws of a chain are not independent (Week 1.13).
2. Standard error of a mean: standard deviation over the root of the effective sample size.
3. An effective sample size near 400 would give 0.027.
