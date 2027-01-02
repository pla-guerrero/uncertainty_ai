# Hints — Week 2.6

## P1
1. Factorise the joint density the other way round: $p(x)\,p(\theta \mid x)$.
2. $L + 1$ independent draws from one distribution are exchangeable; $(L + 1)!$ orders, of which $L!$ have $\theta^\ast$ in a given position. Second route: $U$ is uniform, $R \mid U$ is binomial $(L, U)$, and $\int_0^1 u^j(1 - u)^{L - j}\,du = j!\,(L - j)!/(L + 1)!$.
3. (c) Binomial with $n = 1000$, $p = 0.1$. (d) $0.5/\sqrt{1000}$; then solve $2\Phi(0.6745\,s) - 1 = 0.5 + 2 \times 0.0158$.

## P2
1. Write the joint density of an accepted pair $(\theta, x)$, including the indicator.
2. With a flat prior the posterior density of $\theta$ is the density of the total error, $\sigma\epsilon + \xi$, at $x_o - \theta$. Variances of independent errors add.
3. (b) $\sigma^2 + \varepsilon^2/3 = 1.05^2\sigma^2$. (c) Added standard deviation $257.1 \times 0.4 \times 0.00528/2$; acceptance $\propto \varepsilon^2$.

## P3
1. Least squares through the origin: $\hat\theta = \sum x_iy_i/\sum x_i^2$. Integrating the discrepancy out gives noise covariance $\Sigma = \Sigma_\delta + s^2I$ and variance $1/(\mathbf x^\top\Sigma^{-1}\mathbf x)$.
2. For $\Sigma = \tau^2\mathbf u\mathbf u^\top + s^2I$: $\Sigma^{-1} = s^{-2}\big(I - \tau^2\mathbf u\mathbf u^\top/(s^2 + \tau^2\mathbf u^\top\mathbf u)\big)$.
3. $\sum x = 6$, $\sum x^2 = 14$. (b) $\mathbf u = (1, 1, 1)$; (c) $\mathbf u = \mathbf x$; (d) $\Sigma = (\tau^2 + s^2)I$.

## P4
1. $a$ fixes $L_\text{out}$, whatever the band depth. Then $F = L_\text{out}(\rho - d)/(1 - d)$.
2. (b) Floor $= 254.6\,\tau_d$; the noise of $n$ blocks is $0.128/\sqrt n$, the calibration error 0.030 does not average, the floor does not either. (c) The floor is proportional to the tolerance.
3. (d) $254.6 \times 0.4 \times 0.00035$ in quadrature with 0.131. (e) $L_\text{in} = r\,d\,t_r\,E_\text{out}/\pi + F\,t_F$; retrieve with band depth $d\,t_r$.

## P5
1. Take the derivative of $\mathbb E\big[(\theta - \alpha x - \beta)^2\big]/2s^2 + \log s$; the best linear predictor of $\theta$ from $x$ has slope $\mathrm{Cov}(\theta, x)/\mathbb V[x]$.
2. Posterior mean minus $\theta$ equals $-(1 - \alpha)\theta + \alpha c + \alpha\sigma\epsilon$. Its variance over prior and noise is $s^2$.
3. (b) $z \sim \mathcal N(\alpha c/s, 1)$. (c) Where does SBC take its data from? (d) The prior predictive of $x$ is $\mathcal N(0, 1.01)$.

## P6
1. The interval is $\mu \pm z_c\,s\,\sigma$ and $\theta^\ast \sim \mathcal N(\mu, \sigma^2)$.
2. (b) $\Phi(1.645 - b) - \Phi(-1.645 - b)$. (c) Shift of the share: $2\Phi(0.6745 \times 1.05) - 1 - 0.5$; standard error $0.5/\sqrt N$.
3. (d) Consider the limit in which all $L$ draws are equal.

## C1
1. Week 1.13: importance sampling with the prior as proposal, and the effective sample size.
2. $N_\text{eff}/N = 1/\mathbb E_q[w^2]$ with $\mathbb E_q[w] = 1$; here $\mathbb E_q[w^2] = A\int\pi^2$, with $A$ the area of the box.
3. For a bivariate normal $\int\pi^2 = 1/(4\pi\sqrt{\lvert\Sigma\rvert})$, and $\sqrt{\lvert\Sigma\rvert} = \sigma_1\sigma_2\sqrt{1 - \rho^2}$.

## C2
1. Week 1.9: two meanings of coverage.
2. SBC draws the truth from the prior.
3. The fixed-truth coverage was computed there: the interval covers when $\lvert 0.248\,Z - 0.444\rvert < 0.653$.

## C3
1. Week 1.4: family-wise error rate.
2. $1 - 0.95^{10}$; Bonferroni divides the level by the number of tests.
3. All rows use the same replicates $(\theta^\ast, x^\ast)$.
