# Hints — Week 2.13

## P1
1. The test tile is added with its worst possible loss.
2. $B = 1$ and $n + 1 = 20$: the sum may be at most $20\alpha - 1$.
3. For (c): $20 \times 0.05 = 1$, all of it used by the worst case. In general $B/(n+1) \le \alpha$.

## P2
1. Define $\hat R_{n+1}$ with the test case included, and $\hat\lambda'$ as the smallest $\lambda$ with $\hat R_{n+1}(\lambda) \le \alpha$.
2. Show $\hat R_{n+1} \le (n\hat R_n + B)/(n+1)$ for every $\lambda$. What does this say about the order of $\hat\lambda$ and $\hat\lambda'$?
3. $\mathbb E[L_i(\hat\lambda')]$ is the same for all $i$; their average is $\mathbb E[\hat R_{n+1}(\hat\lambda')]$.

## P3
1. The plots are the exchangeable units: there are 13 with the new one.
2. (b) Count how many pixels are needed to collect a mass of 0.9.
3. (d) Which units are exchangeable with the new one: plots or flights?

## P4
1. $p = \exp\{-400\,(0.1 - \hat R)^2\}$.
2. (b) Consider the first unacceptable setting in the order. What must happen before any unacceptable setting is certified?
3. (d) The smallest possible p-value is the one for $\hat R_n = 0$.

## P5
1. $C_i = 1.5 + S_i$: 1.3, 1.4, 1.4, 1.6, 1.8.
2. At $y = 1.4$: one value below, two equal.
3. With the new outcome the residual $-0.1$ occurs three times among six.

## P6
1. Two independent means; add their variances.
2. $\mathbb V[Y - f] = \sigma_y^2 + \sigma_f^2 - 2c$.
3. $\omega^\ast = c/(\sigma_f^2(1 + n/N))$; the variance is reduced by the factor $1 - \rho^2/(1 + n/N)$.

## C1
1. Intraclass correlation and design effect, or the double sum over the covariance matrix.
2. In a strip of five there are 4, 3, 2, 1 pairs at distances 1, 2, 3, 4.
3. Design effect $1 + 4\rho_I$.

## C2
1. Binomial distribution for one version, then the probability that none passes.
2. $P(\text{Bin}(100, 0.15) \le 9) = 0.055$.
3. Bonferroni at the boundary, error rate 0.10: $P(\text{Bin}(100, 0.1) \le c) \le 0.1/50$.

## C3
1. Apply the probability integral transform given $x$, then average.
2. The expected CRPS of a correct normal forecast is $\sigma/\sqrt\pi$.
3. What is fixed by construction, and what is not?
