# Predictions — Week 3.3

Commit your numbers before opening the lab. One input; 40 training points in $[-2, -0.7] \cup [0.7, 2]$ with known noise $\sigma = 0.1$; a gap between the clusters. Network: 20 tanh units, priors $a_j, b_j \sim \mathcal N(0, 2^2)$, $v_j \sim \mathcal N(0, 1/20)$, $c \sim \mathcal N(0, 1)$. "Sanity case": the first layer frozen at 8 random units, so that the posterior is exact (Week 1.9). Uncertainty is the standard deviation of $f(x)$, "at the data" or "in the gap".

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Sanity case: exact standard deviation of $f$ at the data and in the gap. Prior standard deviation of $f$ of the full network | | |
| 2 | Sanity case, best factorised Gaussian: by what factor is each weight's standard deviation off? And the standard deviation of $f$, at the data and in the gap: too large or too small, by what factor | | |
| 3 | Variance of the score-function estimate of the gradient over that of the reparametrised estimate, at one point of the sanity case (order of magnitude) | | |
| 4 | Langevin dynamics on the sanity case with $\epsilon\lambda_\text{max} = 2$, 2000 steps from the mode: variance over exact variance in the stiffest and in the softest direction | | |
| 5 | MC dropout on the sanity case, $p = 0.1$: ratio of the spread in the gap to the spread at the data. Factor by which the spread at the data shrinks with ten times the data (exact posterior: 2.9) | | |
| 6 | HMC on the network, two chains of 250 draws: largest split-$\hat R$ over the weights, and over the values of $f$ on the grid. Standard deviation of $f$ in the gap | | |
| 7 | Bayes by Backprop on the network: standard deviation of $f$ relative to HMC, at the data and in the gap. Number of the 20 hidden units that are switched off | | |
| 8 | SGLD on the network, four chains from one mode: standard deviation in the gap from single chains of 20 000 steps, as a fraction of the HMC value. $\hat R$ of $f$ in the gap between the chains | | |
| 9 | Held-out logarithmic score in the gap: which is better, the HMC reference or Bayes by Backprop, and by how many nats per observation | | |
| 10 | Optimal temperature $T^\ast$ at the data and in the gap when the likelihood counts four averaged observations as one; and when the prior is three times too wide. Does the temperature scan on the network show a cold-posterior effect | | |
