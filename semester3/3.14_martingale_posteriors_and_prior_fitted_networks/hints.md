# Hints — Week 3.14

## P1
1. At population size $i$ a plot is copied with probability (number of its copies so far, itself included)$/i$.
2. After one copy of plot 4, the population has five entries and two of them are plot 4.
3. Dirichlet$(1,1,1,1)$: each weight is Beta$(1, 3)$, with variance $3/(16 \times 5)$. The factor for stopping at $N$ is $\sqrt{(N - n)/N}$.

## P2
1. Plot $j$ contributes the numerators $1, 2, \dots, t_j$, whatever the order. The denominators are $n, \dots, n + T - 1$.
2. $\int\prod w_j^{t_j}\,d\mathbf w = \prod t_j!/(n + T - 1)!$ over the simplex, and the uniform density there is $(n-1)!$.
3. Equal probabilities for every $T$ mean equal laws of the whole sequence. In the representation with weights, apply the law of large numbers given $\mathbf w$. For (b), $\mathrm{Cov}(w_j, w_k) = (\delta_{jk}/n - 1/n^2)/(n+1)$.

## P3
1. Condition on the dataset and the query. What is the distribution of $y_\ast$ then?
2. It is the posterior predictive, because process and dataset were drawn jointly from the prior. Subtract the two losses inside the conditional expectation.
3. $\mathrm{KL} = \log(v/s) + (s^2 + (m - \mu)^2)/2v^2 - \tfrac12$. For (c): a coverage is the probability of a set, and Pinsker gives $\mathrm{TV} \le \sqrt{\mathrm{KL}/2}$; then Jensen.

## P4
1. $\hat\sigma_{i+1}^2 = \tfrac{i}{i+1}\big(\hat\sigma_i^2 + (y_{i+1} - \bar y_i)^2/(i+1)\big)$.
2. For $\kappa = 1$ the factor is $i(i+2)/(i+1)^2$; write out a few terms.
3. For large $i$ the factor is about $1 + (\kappa^2 - 1)/i$, and $\sum 1/i \approx \log N$.

## P5
1. Probability integral transform.
2. Write $v = \Phi(Z)$. Then $H_\rho(u, \Phi(Z)) = P\big(\sqrt{1 - \rho^2}\,Z' + \rho Z \le \Phi^{-1}(u) \mid Z\big)$ for an independent normal $Z'$.
3. For $\rho \to 1$ the fraction inside $\Phi$ tends to $+\infty$ or $-\infty$, depending on the sign of $\Phi^{-1}(u) - \Phi^{-1}(v)$.

## P6
1. The interval has half-width $1.645 \times 0.3$; the outcome scatters with 0.6.
2. The expected log odds are $40\,\mathrm{KL}\big(\mathcal N(0, 0.6^2)\,\Vert\,\mathcal N(0, 0.3^2)\big)$.
3. All of the average gap may sit on your 2 %.

## C1
1. Two contributions: what differs between plots, and what is common to all.
2. Differential sensitivity of the default scene: 103.61 (Week 1.6).
3. Add in quadrature.

## C2
1. $k = \lceil (n + 1)(1 - \alpha)\rceil$.
2. Given the calibration set, the coverage is Beta$(k, n + 1 - k)$.
3. $k \le n$ needs $n \ge 1/\alpha - 1$.

## C3
1. Week 1.9 has this case.
2. Averaged over the prior, the exact posterior covers exactly.
3. For a fixed gain: prior weight $4/9$, bias $-0.44$, posterior sd 0.333, sampling sd of the posterior mean 0.248.
