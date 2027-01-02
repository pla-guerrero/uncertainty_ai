# Hints — Week 5.7

## P1
1. Condition on the first reward.
2. The variance of a reward of 0 or 1 with equal probability is 1/4; the rest of the return enters with $\gamma^2$.
3. $W_1$ from a point mass at 0 to a law on $[0, \infty)$ is its mean. Solve $0.8^k \times m < 0.01$.

## P2
1. Fix one pair $(s, a)$. You need one joint law of the two backed-up variables, not the best one.
2. Draw $(R, S', A')$ once; given $(S', A')$ draw $(X, Y)$ from the optimal coupling. The reward cancels in the difference.
3. An average of $W_p^p(\eta(S', A'), \nu(S', A'))$ is at most its maximum. For (c): an action whose mean is $+\epsilon$ in one input and $-\epsilon$ in the other.

## P3
1. Uniform prior, $k$ successes of $n$: Beta$(k + 1, n - k + 1)$.
2. Total $\bar p(1 - \bar p)$; epistemic $\mathbb V[p] = \bar p(1 - \bar p)/(a + b + 1)$; aleatoric is the rest.
3. Only the aleatoric part is divided by 100. For (c) compare $H^2\tau^2$ with $H\sigma^2$.

## P4
1. $J(\pi; \hat P, r - \lambda u) = J(\pi; \hat P, r) - \lambda\mathcal E(\pi)$.
2. Chain three inequalities: lower bound for $\hat\pi$; $\hat\pi$ is the maximiser; upper error for $\pi$.
3. $\lambda = \gamma/(1 - \gamma)$, and a constant $u$ gives $\mathcal E = u/(1 - \gamma)$.

## P5
1. $\mu/\beta$ is 2/3 for the first action.
2. The average over $\mu$ is a chi-square divergence.
3. A constant added at every step becomes a geometric sum.

## P6
1. The predictive standard deviation of B tends to 1, not to 0.
2. Solve $0.4 + 2/\sqrt n = 0.5$.
3. Which spread belongs to the outcome, and which to the estimate?

## C1
1. Half-width $= t \times$ SE.
2. The standard deviation of one paired difference is SE$\,\times\sqrt5$.
3. $n \ge 7.85\,s^2/\Delta^2$.

## C2
1. Write the expected logarithmic score of $\mathcal N(0, (3\sigma)^2)$ when $y \sim \mathcal N(0, \sigma^2)$.
2. The loss is $\ln 3 + \tfrac1{18} - \tfrac12$.
3. The 90 % interval reaches to $1.645 \times 3$ true standard deviations.

## C3
1. What does averaging remove?
2. Random part divided by 10, fixed part not.
3. TS1 or TS∞: which redraws a constant?
