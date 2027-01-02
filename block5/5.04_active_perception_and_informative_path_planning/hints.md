# Hints — Week 5.4

## P1
1. The conditioning lemma for two scalars.
2. $v_2' = v_2 - c^2/(v_1 + \sigma^2)$ with $c = 0.8$. The reading appears in the mean only.
3. The prior precision is $\frac1{0.36}\begin{pmatrix}1 & -0.8\\-0.8 & 1\end{pmatrix}$; its eigenvectors are $(1, \pm1)$.

## P2
1. Start from $g(O) \le g(A_i \cup O)$.
2. Telescope, then use submodularity on every term, then the definition of greedy.
3. The gap shrinks by the factor $1 - 1/k$ per pick. For (b) solve $(0.8)^l \le 0.1$.

## P3
1. Gamma is conjugate to Poisson: $\alpha' = \alpha + s$, $\beta' = \beta + n$; the variance is $\alpha'/\beta'^2$.
2. $\mathbb E[\alpha' + y] = \alpha' + \alpha'/\beta'$.
3. Before any look, $P(y = k) = 2^{-(k+1)}$. The third look goes to the larger count; $\mathbb E\max(y_1, y_2) = \sum_{k \ge 0}P(\max > k)$.

## P4
1. The label is wrong when $f$ and the posterior mean have opposite signs.
2. Two standard normal variables with correlation $\rho$ are projections of a vector with uniform direction on two axes at the angle $\arccos\rho$.
3. $\rho^2 = 1/(1 + \sigma^2)$ is the cosine squared of an angle whose tangent is $\sigma$.

## P5
1. Make one item that uses the whole budget.
2. Make one tiny item with a high rate that blocks a large one.
3. What is the largest amount of budget that can be left unused when every item is small?

## P6
1. Count pixels per plot and plots per image.
2. Total precision $u^2/\sigma^2 = 1/(0.09 + 0.01u^2)$.
3. Repeated images of the same plots at several altitudes give the independent part; what gives the shared part?

## C1
1. Week 4.13, Result 3, with the field as the cluster.
2. $7.85\,(\mathrm{sd}/\Delta)^2$.
3. $\Phi(-\lvert\Delta\rvert/\mathrm{SE})$.

## C2
1. Week 1.5: averaging does not remove what is common.
2. Independent variance divided by 10, shared variance not.
3. The limit is the shared part.

## C3
1. Where does the flight go?
2. Week 3.13, section 8.
3. Inference given the data may ignore how the points were chosen if the model is right.
