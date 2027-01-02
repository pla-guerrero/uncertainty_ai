# Hints — Week 4.3

## P1
1. $\partial_1(x_1x_2) = x_2$, evaluated on the segment.
2. The average of $b_2 + \alpha(x_2 - b_2)$ over $[0, 1]$ is the mid-point.
3. $\phi_1 = (x_1 - b_1)(x_2 + b_2)/2$, and the same with the indices exchanged.

## P2
1. For a function of one feature, a complete method has a single possible attribution.
2. $h(0) = h(0.5) - 0.5s$ and $h(0.5) = 0.5 - 0.1a$.
3. For (c): both models give the same attribution, so any rule gives the same answer $T$ for both. Sensitivity is at most $T$, specificity at most $1 - T$.

## P3
1. Marginal: $x_2$ is never read. Conditional: $v(\{2\}) = \mathbb E[X_1 \mid x_2]$.
2. $\phi_2 = \tfrac12\rho x_2$, $\phi_1 = x_1 - \phi_2$.
3. $D^2 = (x_1^2 - 2\rho x_1x_2 + x_2^2)/(1 - \rho^2)$; the means are 2 and $2/(1 - \rho^2)$.

## P4
1. Write $v_e(S)$ for $S = \varnothing$, for $S = N$ and for everything else.
2. In $\phi_j$ the full coalition and the empty one appear once each. Their weight is $0!\,(p-1)!/p!$.
3. $\phi^\psi$ is $-0.5$ for the decoy and 0 otherwise; add $1/6$ to all. For (c): which unions of blocks are there?

## P5
1. Completeness: $\phi = f(1) - \mathbb E f(X)$.
2. $\phi = a(1 - m) - 1$ and $f'(1) = 2a - 1$. Find the two zeros in $a$.
3. Between the zeros $\tfrac12$ and $1/(1 - m)$ the signs differ.

## P6
1. The attributions are $w_i(x_i - b_i)$ with $\mathbf w = (1, -2)$.
2. Output after deleting $i$: $f(\mathbf x) - w_i(x_i - \text{fill})$.
3. $P = \Phi_\mathcal N(-\Delta\sqrt n/\sigma_D)$; $n = (1.645\,\sigma_D/\Delta)^2$; $7 \times 6/2$ pairs.

## C1
1. Variance of a difference (Week 1.1).
2. $\sigma^2 + \sigma^2 - 2\rho\sigma^2$ with and without the last term.
3. The required $n$ is proportional to that variance.

## C2
1. Section 3, first row of the table.
2. Week 1.1: contribution of an input = sensitivity coefficient times standard uncertainty. For a model linear in the radiances, the zero-baseline attribution is sensitivity coefficient times value.
3. A relative uncertainty refers to the full value, not to the difference from a reference.

## C3
1. Week 1.4. Bonferroni: one threshold, $0.05/21$.
2. Holm: $0.05/21$, $0.05/20$, $0.05/19$, … stop at the first failure.
3. Benjamini–Hochberg: compare $p_{(k)}$ with $0.05k/21$ and take the largest $k$ that passes.
