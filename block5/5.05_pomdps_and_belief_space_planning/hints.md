# Hints — Week 5.5

## P1
1. Joint probabilities first: state times reading.
2. "Stressed": $0.25 \times 0.9 + 0.75 \times 0.1$. For the vector, ask what the plan costs on a healthy plot, then on a stressed plot.
3. The look vector is $(-2, -4)$. Compare $2 + 2b$ with $30b$ and with $10(1 - b)$. QMDP's numbers do not contain the accuracy.

## P2
1. Write the joint probability of $s'$ and $o$ given the history and the action.
2. The posterior has $P(o \mid b, a)$ in the denominator, and the Bellman equation multiplies by it.
3. A sum over $o$ of maxima over $\alpha$ equals the maximum over all assignments of an $\alpha$ to each $o$.

## P3
1. What is the average of the posteriors, weighted with the probabilities of the readings?
2. Jensen; for zero, write the gap as a sum of non-negative terms.
3. The decision flips at $b = 0.25$, odds $1/3$. A reading multiplies the odds by 4 or by $1/4$.

## P4
1. Induction: assume $V_{n-1}(b) \le \sum_s b(s)V^\text{MDP}_{n-1}(s)$.
2. Without hover the cheapest way to let a step pass is to look, as long as both final actions are rated below $-1$.
3. After one reading the beliefs are 0.571 and 0.077, and QMDP still prefers a look at both. Then list the four pairs of readings.

## P5
1. Posterior after one "stressed" reading: odds $\tfrac19 \times 4$.
2. After two: odds $\tfrac19 \times 16$. Only this outcome changes the decision.
3. After a first "healthy" the second look cannot matter, so it is not taken. Expected number of looks: $1 + P(\text{first reading "stressed"})$.

## P6
1. What is the best value below a node that holds the state "stressed" only?
2. The two values are the prices of the two actions.
3. Look for the step in which a child receives states that did not create it.

## C1
1. $D = (0.5)^2/\mathbb V[\bar y]$.
2. The independent part is divided by the number of looks, the shared part is not.
3. Wrong side of the midpoint: $\Phi(-\sqrt D/2)$.

## C2
1. Loss of the best action now, minus the expected loss when the state is known.
2. With the state known the loss is zero.
3. QMDP rates a look as: value now, plus perfect information, minus the price.

## C3
1. Ratio of the squared half-widths.
2. Variance of a mean of $m$ equally correlated values: $\sigma^2[1 + (m - 1)\rho]/m$.
3. Equivalent number: 2000 divided by the variance ratio.
