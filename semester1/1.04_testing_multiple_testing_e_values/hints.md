# Hints — Week 1.4

## P1
1. $P \le u$ is the same event as $G(T) \ge 1 - u$.
2. Apply the inverse of $G$; then $P(T \ge t) = 1 - G(t)$ for continuous $G$.
3. For (b): take $T \in \{0, 1\}$ with $P(T = 1) = 0.3$; the p-value takes the values 1 and 0.3 only.

## P2
1. $\{V \ge 1\}$ is a union of events, one per true null.
2. $P(V \ge 1) \le \sum_{i \in H_0} P(p_i \le \alpha/m) \le m_0\,\alpha/m$.
3. For (b): $z = \Phi^{-1}(1 - 0.05/5120)$. For (c): $P(Z + 4 > z)$.

## P3
1. Write the thresholds $kq/m$ next to the sorted p-values.
2. Find the *largest* $k$ with $p_{(k)} \le kq/m$, not the first failure.
3. Thresholds: 0.00625, 0.0125, 0.01875, 0.025, 0.03125, 0.0375, 0.04375, 0.05.

## P4
1. Write the log likelihood ratio as a function of $\bar F$.
2. It is increasing in $\bar F$ because $\mu_1 > \mu_0$.
3. Threshold $1.0 + 1.645\,\sigma/\sqrt n$; power $\Phi\big(0.3\sqrt n/\sigma - 1.645\big)$.

## P5
1. Expectation of a product of independent variables.
2. $\int_0^1 u^{-1}\,du$ diverges; $\int_0^1 \kappa u^{\kappa - 1}\,du = 1$.
3. For (d): linearity of expectation needs no independence. For p-values, think about what the average of two uniform variables looks like.

## P6
1. Write $M_{\tau \wedge n}$ as $M_0$ plus a sum of increments switched on by $\mathbf 1\{\tau \ge k\}$.
2. $\{\tau \ge k\} \in \mathcal F_{k-1}$; take out what is known and use $\mathbb E[M_k - M_{k-1} \mid \mathcal F_{k-1}] \le 0$.
3. With $\tau$ the first time $M \ge c$: $c\,\mathbf 1\{\tau \le n\} \le M_{\tau \wedge n}$, which needs $M \ge 0$ on $\{\tau > n\}$.

## P7
1. Write $Z_{2n}$ in terms of $Z_n$ and an independent $Z'$ from the second half.
2. $Z_{2n} = (Z_n + Z')/\sqrt2$. Lower bound: one look. Upper bound: union.
3. Union bound: each look at level 2.5 %, threshold $\Phi^{-1}(1 - 0.0125) = 2.24$.

## C1
1. What did each of you fix in advance?
2. One procedure has a fixed sample size; the other had the option to stop at any time.
3. Fixed $n$: Clopper–Pearson. Optional stopping: a confidence sequence. "It looked bad" is a data-dependent stopping rule.

## C2
1. Count the tests; ask what the interval contains; ask whether the pixels are independent.
2. Multiplicity (this week); Type B terms absent from a frame-based interval (Weeks 1.1, 1.3); spatial dependence (Week 1.2).
3. Under the null, $5120 \times 0.05 = 256$ exclusions are expected by chance alone.

## C3
1. What is the distribution of $z$ under the null if the denominator is too small?
2. $z$ has standard deviation 1.25 instead of 1; small p-values are over-represented.
3. Compute $P(1.25\,Z > 1.645)$ and compare with 0.05.
