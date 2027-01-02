# Hints — Week 4.13

Use one at a time.

## P1
1. $\sigma_D^2$ is the sum of the two variances; $\rho_I$ is the share of the first.
2. The design effect multiplies the variance, its square root the standard error.
3. For (d), let the number of plots per flight go to infinity in $n/[1 + (m - 1)\rho_I]$.

## P2
1. $n\bar D$ is a sum of independent cluster sums $T_g$.
2. $\mathbb E[T_g - m_g\bar D] = 0$ because the mean is common, so the expected square is a variance; you need $\mathrm{Cov}(T_g, \bar D)$.
3. (c): $v_g \propto m_g[1 + (m_g - 1)\rho_I]$: 28 for the small clusters, 1036 for the large one. (d): a bootstrap mean is the mean of $G$ independent draws from the $G$ observed cluster means.

## P3
1. The factor is 7.85.
2. Cost $= G(60 + m)$, with $G$ proportional to $\sigma_b^2 + \sigma_w^2/m$. Multiply out and keep the terms that contain $m$.
3. Where does $\Delta$ enter the product?

## P4
1. The seeds state $\sqrt{v_\text{init}/S}$.
2. The true variance with one set is $v_\text{data} + v_\text{init}/S$. The coverage is $P(\lvert t_9\rvert < 2.262/\sqrt{1 + 10\lambda})$.
3. (c): compare the target with the contribution of the test sample first.

## P5
1. Multiply the sorted p-values by 6, 5, 4, 3, 2, 1, and do not let the result decrease.
2. Look at the first true null that is rejected. How many rejections can have come before it?
3. Bonferroni compares each p-value with $0.05/6 = 0.0083$.

## P6
1. Treat the five values as the data. The plots have done their work.
2. Count the sign patterns whose mean is at least as far from zero as the observed one.
3. The two most extreme patterns are all plus and all minus.

## C1
1. Variance of a difference with a covariance.
2. $2u^2(1 - r)$.
3. Which assumption makes it $2u^2$?

## C2
1. Compare the $k$-th smallest with $0.05\,k/6$.
2. Take the largest $k$ that passes; reject all up to it.
3. The false discovery rate is an expected share.

## C3
1. Week 3.5: what does the spread of members estimate?
2. The mean of five has variance $v_\text{data} + v_\text{init}/5$ around its expectation.
3. And its expectation need not be the truth.
