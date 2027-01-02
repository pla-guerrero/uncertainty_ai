# Hints — Week 4.11

## P1
1. $k = \lceil (n+1)(1-\alpha) \rceil$; the test answer counts as one of $n + 1$.
2. The $k$-th smallest of 29 is the $(30 - k)$-th largest. Keep claims *strictly* above it.
3. (c) The false ones are all among the non-empty answers. (d) $k \le n$ requires $(n + 1)\alpha \ge 1$.

## P2
1. $C_\lambda$: the worlds in which every kept claim is correct. Deleting claims enlarges it.
2. No claim annotated false is kept if and only if $\lambda \ge \max\{v_j : a_j = 0\}$. Call the right side $S$.
3. $S_1, \dots, S_{n+1}$ are exchangeable; the quantile lemma bounds $P(S_{n+1} \le S_{(k)})$. For (c): $L = \mathbf 1\{S > \lambda\}$, $B = 1$.

## P3
1. Fix everything except the annotation of the new answer. Suppose a false claim is kept.
2. At least one such claim is annotated false with probability at least $1 - \eta$.
3. $(1 - \eta)P(G) \le P(A) \le \alpha$. For (d): what does $\eta$ have to hold *given*?

## P4
1. Fréchet: $\max(0, 1 - \sum p)$ and $1 - \max p$. Use one uniform number for all steps.
2. Average $q^{20}$ over the two kinds of task, not $q$.
3. Hazard: weight the two step errors with the probabilities of being of each kind *and* free of errors after 19 steps.

## P5
1. $S$ is the smallest confidence up to and including the first wrong step. Harm if $S > \lambda$.
2. $n + 1 \ge 1/\alpha$ and $n + 1 \ge T/\alpha$.
3. Redone until accepted: condition on acceptance, $hb/\big(hb + (1 - h)a\big)$.

## P6
1. Expected factor for pass probability $\pi$; show it increases in $\pi$ and is 1 at 0.3. Then Ville.
2. Beta–binomial: after $s$ passes in $s$ checks the next passes with probability $(0.6 + s)/(2 + s)$.
3. Of the switchers a share $0.06/0.30$ is accidental.

## C1
1. The rate of the calibrated filter is itself random (Week 2.11).
2. Variance $\alpha(1 - \alpha)\,(1/m + 1/(n + 2))$.
3. The count is beta-binomial with parameters $(200, 50, 451)$.

## C2
1. Week 1.5: which part does averaging reduce?
2. $\sqrt{b^2 + \sigma^2/n}$.
3. The independent version has no $b$.

## C3
1. Week 1.12: compare the expected costs of answering and of silence for one prompt.
2. The rule is a threshold on a probability, and the rates it produces are consequences.
3. A guarantee fixes a rate and lets the threshold follow.
