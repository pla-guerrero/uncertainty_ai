# Hints — Week 3.5

## P1
1. Deviations from $y$: $-0.18$, $0$, $-0.12$. Deviations from the mean: $-0.08$, $0.10$, $-0.02$.
2. The score difference of two normal forecasts with the same $\sigma$ is the difference of the squared errors over $2\sigma^2$.
3. $s^2 = M\mathcal A/(M - 1)$.

## P2
1. $f_m - y = (f_m - \bar f) + (\bar f - y)$; what is $\sum_mw_m(f_m - \bar f)$?
2. $\mathbb V[\bar f] = M^{-2}\sum_{m,l}\mathrm{Cov}(f_m, f_l)$; count the terms with $m = l$ and with $m \ne l$.
3. Law of total covariance: $\mathrm{Cov}(f_m, f_l) = \mathbb E[\mathrm{Cov}(f_m, f_l \mid \mathcal D)] + \mathrm{Cov}(\mathbb E[f_m \mid \mathcal D], \mathbb E[f_l \mid \mathcal D])$. The first term is zero for $m \ne l$.

## P3
1. What is $\mathbb E[YP_m]$ if you condition on $P_m$ first?
2. Use the ambiguity decomposition with $y = 0$: $\overline{P_m^2} = \mathcal A + \bar P^2$.
3. Independent, equal variances $v$: $\mathbb V[\bar P] = v/M$ and $\mathbb E\mathcal A = v(1 - 1/M)$.

## P4
1. $x_{t+1} = (1 - \eta h)x_t - \eta\zeta_t$.
2. Set $V_{t+1} = V_t$. For (b), $h$ cancels in $V$.
3. $\eta Nh = B(2 - \eta h)$.

## P5
1. Half the diagonal plus half the covariance.
2. For $f = \mathbf j^\top\mathbf w$ the variance is $\mathbf j^\top C\mathbf j$ with $\mathbf j = (1, 1)$.
3. Compare with the stiff and soft combinations of Week 3.3.

## P6
1. $V_N = 1/(a + N\overline{\phi^2}/\sigma^2)$.
2. A direction with zero derivative at all training inputs keeps its prior variance $1/a$, and is uncorrelated with the output weight in the posterior.
3. Split the kernel, $c = c_1 + c_2$, and look at the contribution of $c_2$ for a fixed vector of prediction weights.

## C1
1. Is the error common to all members?
2. Result 2: in which term does it sit?
3. Week 1.6: effects listed separately, common terms not reduced by averaging.

## C2
1. Variance of the mean: $v\big(\rho + (1 - \rho)/M\big)$.
2. Require $(1 - \rho)/M \le 0.1\,\rho$.
3. Week 1.5: read noise and fixed pattern.

## C3
1. Total standard deviation of $y - f$: $\sqrt{\sigma^2 + \text{rms}^2}$.
2. Coverage $2\Phi(1.96 \times \text{stated}/\text{actual}) - 1$.
3. The factor is the ratio actual over stated in distribution.
