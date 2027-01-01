# Hints — Week 1.3

## P1
1. What is $\int p(x; \theta)\,dx$ for every $\theta$?
2. Exchange $\partial_\theta$ and $\int$: the blank is $\partial_\theta \int p\,dx = \partial_\theta 1$.
3. For (b): $\partial_\theta^2 \log p = \partial_\theta^2 p/p - (\partial_\theta p/p)^2$, and $\mathbb E[\partial_\theta^2 p/p] = \partial_\theta^2 \int p\,dx = 0$.

## P2
1. Differentiate the log-likelihood once for the score and once more for the information.
2. $s = N/\lambda - 1$; $-\partial_\lambda s = N/\lambda^2$, with expectation $1/\lambda$.
3. For (c): $\mathbb V[\hat\lambda]/\lambda^2 = 1/(n\lambda)$, and $n\lambda$ is the expected total count.

## P3
1. Differentiate the unbiasedness condition $\mathbb E_\theta[T] = \theta$ with respect to $\theta$.
2. You should obtain $\mathrm{Cov}(T, S_n) = 1$. Which inequality bounds a covariance by variances?
3. Cauchy–Schwarz is an equality exactly when one variable is an affine function of the other.

## P4
1. Work with $v = \sigma^2$ as the parameter: $\log p = -\tfrac12 \log(2\pi v) - (x - \mu)^2/(2v)$.
2. $\partial_\mu \partial_v \log p$ has expectation zero; $-\mathbb E[\partial_v^2 \log p] = 1/(2v^2)$.
3. For (d): MSE$(c) = c^2 \cdot 2(n - 1)\sigma^4 + \big(c(n - 1) - 1\big)^2 \sigma^4$; differentiate in $c$.

## P5
1. The retrieval is linear in the radiances, so the delta method is exact.
2. $\mathbb V[\hat F] = (c_1^2 \sigma_1^2 + c_2^2 \sigma_2^2 + 2 c_1 c_2 \rho\, \sigma_1 \sigma_2)/n$ with $c_1 = 5/3$, $c_2 = -2/3$.
3. For (c): which unit must be resampled so that the pairing of the two cameras' frames is kept?

## P6
1. Each of the three draws has three possibilities.
2. Under $\hat F_n$ the draws are independent with variance $\frac1n \sum (x_i - \bar x)^2$; the variance of their mean is that divided by $n$.
3. The resample misses the largest value with probability $(1 - 1/n)^n$.

## P7
1. The Poisson score equation is $\sum (x_i/\lambda - 1) = 0$ whatever the data are.
2. $A = -\mathbb E[\partial_\lambda s] = \mathbb E[X]/\lambda^2$ and $B = \mathbb E[s^2] = \mathbb V[X]/\lambda^2$, with expectations under the true distribution.
3. The analyst's half-width is $1.96\sqrt{\lambda/n}$ while the true standard error is $\sqrt{K\lambda/n}$.

## C1
1. Compute how many standard errors 0.9436 is from 0.95.
2. $z = -2.94$. At which levels is that significant?
3. The course's test tolerance is $\alpha = 0.001$. Think about what each decision-maker pays for each kind of error.

## C2
1. Which components vary between frames and which do not?
2. A calibration error common to both radiances acts as one relative factor on $F$.
3. Combine $0.34/2.093$ with $0.02 \times 1.52$ in quadrature.

## C3
1. Which intervals from the last two weeks need which assumption?
2. (a) $t_{0.975, 49} = 2.010$. (b) Hoeffding with range 1.
3. Think of automated decisions, adversarial or unknown distributions, and small $n$.
