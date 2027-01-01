# Hints — Week 1.10

## P1
1. Normal–normal update with prior $\mathcal N(\mu, \tau^2)$.
2. $B = s^2/(s^2 + \tau^2)$; posterior variance $(1 - B)s^2$.
3. $0.01/0.0325$ and $0.09/0.1125$.

## P2
1. $\phi'(x - \theta) = -(x - \theta)\phi(x - \theta)$; integrate by parts.
2. $\partial_i\big(x_i/\lVert x\rVert^2\big) = 1/\lVert x\rVert^2 - 2x_i^2/\lVert x\rVert^4$; sum over $i$.
3. $\mathbb E[1/\chi^2_p] = 1/(p - 2)$.

## P3
1. Each coordinate is a normal–normal problem with $B = 1/(1 + \tau^2)$.
2. Marginally $X_i \sim \mathcal N(0, 1 + \tau^2)$, so $\lVert X\rVert^2 = (1 + \tau^2)\chi^2_p$.
3. Bayes risk of James–Stein: $p - (p - 2)^2\,\mathbb E[1/\lVert X\rVert^2] = p - (p - 2)B$.

## P4
1. $(J - 1)S^2/(s^2 + \tau^2) \sim \chi^2_{J-1}$.
2. $P\big(\chi^2_7 < 7 \times 0.04/0.0625\big)$.
3. Predictive variance with known $\tau$: $\tau^2 + (s^2 + \tau^2)/J$.

## P5
1. After $y_1$: posterior variance $v = \tau^2/(1 + \tau^2)$, mean $v\,y_1$. Predictive for $y_2$: $\mathcal N(v\,y_1, 1 + v)$.
2. $p(y_1) = \mathcal N(0, 1 + \tau^2)$.
3. Only one of the terms contains $1 + \tau^2$ without bound.

## P6
1. Mean of the logarithms.
2. Evidence ratio $= \exp(\sum\log p_1 - \sum\log p_2)$.
3. Maximise $2\log(0.05 + 0.35w) + 2\log(0.30 - 0.25w)$.

## C1
1. $B = s^2/(s^2 + \tau^2)$ with the two given numbers.
2. Remaining error $\sqrt{1 - B}\,s$.
3. Both cameras, independent: multiply by $\sqrt2$ and by 103.6.

## C2
1. The largest of several noisy readings is biased upwards.
2. Selection and noise together: the winner's curse.
3. Shrinkage pulls extreme readings back, most for the noisiest.

## C3
1. Which quantity played the role of $B$?
2. The prior's weight of 0.44.
3. Coverage for a fixed group against coverage over the population.
