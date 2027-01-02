# Hints — Week 2.12

## P1
1. The total that counts includes the weight of the test point, placed at $+\infty$.
2. Totals are 9 plus the test weight.
3. Find the first cumulative weight that reaches $(1 - \alpha)$ times the total. If the total of the finite scores is not enough, the quantile is $+\infty$.

## P2
1. The joint distribution has density $w(z_{n+1})$ with respect to $P^{n+1}$, which is symmetric.
2. Multiply by a symmetric function and average over exchanges of position: the test point is value $i$ with probability $w(z_i)/\sum_j w(z_j)$.
3. The mass that $\sum p_i\delta_{S_i}$ puts at or below its own $(1-\alpha)$ quantile is at least $1 - \alpha$. Then show that the events with $S_{n+1}$ and with $+\infty$ in the last place are the same.

## P3
1. Solve $0.8\,(2\Phi(q) - 1) + 0.2\,(2\Phi(q/2) - 1) = 0.9$.
2. Mondrian conditions on the group; the group proportions drop out.
3. $w$ is the ratio of the crop's shares in the two flights.

## P4
1. Replace the distribution of the label inside $B$ by a uniform one on $A$.
2. The two distributions give the same sample unless one of 500 points falls in $B$: probability at most $500 \times 10^{-4}$.
3. For (c), ask which distributions, or which $x$, each method stops caring about.

## P5
1. Everything for $\alpha_t \le 0$, empty for $\alpha_t \ge 1$.
2. Show by induction that $\alpha_t \in [-\gamma, 1 + \gamma]$; then sum the updates.
3. Solve $(0.9 + \gamma)/(T\gamma) \le 0.01$.

## P6
1. For a fixed calibration set the covered test points form a set.
2. Its probabilities under $\hat P$ and $\tilde P$ differ by at most the total variation distance; average over calibration sets.
3. Two normal distributions with equal standard deviation $\sigma$ and means $b$ apart: $d_\text{TV} = 2\Phi(b/2\sigma) - 1$.

## C1
1. Near 30° the band depth changes by $-0.54\,\%$ per degree (Week 1.8).
2. Do not use $-254.6$ for both reflectances. The bias of the retrieval is $rE_\text{out}\,d\,\delta/(\pi(1 - d))$.
3. Is this a change of $P_X$ or of $P_{Y \mid X}$?

## C2
1. Two sources of scatter: the calibration set and the test set.
2. Variance about $\alpha(1-\alpha)\,(1/400 + 1/124)$.
3. Compare the deviation of 354/400 from 0.90 with the square root of that.

## C3
1. Week 1.10: a field's scale estimated from its own 8 patches and from the others.
2. Put the pooled estimate into the score, not in place of the calibration.
3. Which guarantee does a common quantile of a normalised score give, and for which field?
