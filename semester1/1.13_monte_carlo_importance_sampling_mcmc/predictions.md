# Predictions — Week 1.13

Commit your numbers before opening the lab. Case study: radiances with 0.3 % independent errors, $d = 0.40$ known, $F = 1.5$, so that $\hat F < 0$ has probability $3.2 \times 10^{-4}$. The banana is $x_1 \sim \mathcal N(0, 1)$, $x_2 \mid x_1 \sim \mathcal N(x_1^2 - 1, 0.5^2)$, with $\mathbb V[x_2] = 2.25$.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Plain Monte Carlo, $10^4$ retrievals, for $P(\hat F < 0)$: relative standard deviation of the estimate, and the fraction of runs that return exactly zero | | |
| 2 | Importance sampling centred on the most probable failure point: factor by which the variance falls, and the effective sample size of the weights out of $10^4$ | | |
| 3 | Target $\mathcal N(0, 1)$, proposal $\mathcal N(0, 0.6^2)$, 1000 draws: median effective sample size, and the fraction of estimates of $\mathbb E[x^2]$ within 10 %. Then a proposal 20 % too wide in each of 100 dimensions: $N_\text{eff}/N$ | | |
| 4 | Random-walk Metropolis on the banana, step 0.1, 4 chains of 10 000: acceptance rate, $\hat R$, and the estimate of $\mathbb V[x_2]$ | | |
| 5 | Thirty leapfrog steps of 0.1 on the banana: Jacobian determinant of the map; the same for explicit Euler; factor by which the energy error falls when the step is halved | | |
| 6 | HMC with a step of 0.3 instead of 0.1: divergent iterations out of 4000, $\hat R$, and the estimate of $\mathbb V[x_2]$ | | |
| 7 | Effective sample size per evaluation, HMC divided by random walk, for 1 banana ($D = 2$) and for 50 bananas ($D = 100$) | | |
| 8 | Retrieval posterior with $d \sim \mathcal N(0.400, 0.004^2)$ and $F \ge 0$: posterior standard deviation of $d$ as a fraction of its prior's, and the effective sample size of importance sampling from the prior, out of 20 000 | | |
| 9 | Eight sessions, NUTS, centred against non-centred: number of divergences, and the fraction of draws with $\tau < 0.01$ (exact: 7.4 %) | | |
| 10 | Own data or stand-in: three entries that agree to 0.005 %, each known to 0.05 %. The 95 % upper bound on $\tau$, and the predictive standard deviation for the next session | | |
