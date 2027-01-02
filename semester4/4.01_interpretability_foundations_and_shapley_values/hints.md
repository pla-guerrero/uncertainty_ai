# Hints — Week 4.1

## P1
1. $v(S)$ is the sum of the dividends of all subsets of $S$.
2. $c_{12} = v(12) - c_1 - c_2$; for three players subtract all six smaller dividends from $v(123)$.
3. Each dividend is shared equally. Half-way needs pair interactions only.

## P2
1. Show that the $2^k - 1$ games $u_T$ are linearly independent: take a smallest set with a non-zero coefficient and evaluate there.
2. Null player and symmetry fix $\phi(c\,u_T)$; additivity does the rest. Then check that the resulting formula satisfies all four axioms.
3. For N and S in the existence part: $c_{R \cup i} = \sum_{S \subseteq R}(-1)^{|R| - |S|}[v(S \cup i) - v(S)]$. For (b): the expansion is unique, so $c_u = S_u \ge 0$.

## P3
1. Work with deviations from the means. $f$ is linear: the marginal attribution is coefficient times deviation.
2. $\mathbb E[F \mid L_\text{in}]$: covariance of $F$ with $L_\text{in}$ is $0.3^2$; the variance of $L_\text{in}$ is $0.16 \times 15.279^2 + 0.09$.
3. Two players: $\phi_\text{in} = \tfrac12(m_\text{in} + f - m_\text{out})$.

## P4
1. The Sobol terms are $x_1$ and $x_1x_2$.
2. $\phi_i = \sum_{u \ni i}f_u/|u|$.
3. $V = 2$; weights 1, 1/4, 1/2 and 1 for the interaction in the four quantities.

## P5
1. Linear: $f - f' = A(e_\text{in} - e_\text{in}')$.
2. $\mathbb V[e_\text{in} \mid e_\text{out}] = \sigma^2(1 - \rho^2)$.
3. $\mathbb E[x_1^2x_2^2] = 1 + 2\rho^2$.

## P6
1. $v(\{2\}) = 1/2$; any set that contains 3, or both 1 and 2, has value 1.
2. $X_1$ gains only in the order 2, 1, 3.
3. With two players there are only two orders.

## C1
1. Both errors fall as one over the square root of the number of draws.
2. $(0.0189/0.002)^2$ and $(0.0123/0.002)^2$.
3. Which scatter does a single run of the estimator see?

## C2
1. Week 1.6: attenuation.
2. $0.446^2/(0.446^2 + 0.34^2)$.
3. What is the spread of $F$ among cells with the same brightness and shade?

## C3
1. $\phi_i = c_i(x_i - \mathbb E X_i)$.
2. Take its variance over the input distribution.
3. One realisation against a distribution.
