# Hints — Week 2.9

## P1
1. Mean outcome: share times $p^\ast$, summed. Excess: share times $(0.5 - p^\ast)^2$, summed.
2. The residual of a group is its mean $p^\ast$ minus 0.5; oblique: $0.19/0.3 - 0.5$.
3. Each update lowers the excess by exactly the gain of the set (no clipping occurs here). After the first update, "beet at level 0.50" is a smaller set than "beet".

## P2
1. $(Y - f)^2 - (Y - f - c)^2 = 2c(Y - f) - c^2$; multiply by the indicator of $S$ and take the expectation.
2. $\Phi(f) = \mathbb E(Y - p^\ast)^2 + \mathbb E(f - p^\ast)^2$. For calibrated $f_0$ the second term is a mean conditional variance.
3. For (c): each $\lvert\Delta\rvert$ is below $\sqrt{\varepsilon/\mu_{g,v}}$; then Cauchy–Schwarz over the $m$ levels.

## P3
1. Use $\mu_S(2c\Delta_S - c^2)$ with random $c$.
2. $\mathbb E[c] = \Delta_S$, $\mathbb E[c^2] = \Delta_S^2 + s^2/n_S$. Three standard errors: $\Delta_S \ge 3s/\sqrt{n_S}$.
3. A set holds a fraction $0.01/4$ of the plots. For (d): think of the largest of many noisy numbers.

## P4
1. $Z_b = n_b(\bar y_b - \bar p_b)/\sqrt{n_b\bar p_b(1 - \bar p_b)}$.
2. One bin: add the numerators, add the variances, then divide.
3. For (d): solve $(2\Phi(z) - 1)^{174} = 0.95$.

## P5
1. Only the outcomes 1, 0, 0 at positions 2 to 4 violate the order.
2. Their block mean is $1/3$. UNC is the Brier score of the constant 0.5.
3. For (b): which functions of $p$ compete in the least-squares problem that isotonic regression solves?

## P6
1. Announced: use the mean forecast in the accepted region; realised: the frequency.
2. $\ell(y, \text{refly}) = 5$ does not contain $y$.
3. For (d): in each region the expected loss of any action is linear in the mean of $Y$, which equals the mean of $f$; inside the region the recommended action is at least as good at every $f$.

## C1
1. Week 1.4.
2. Expected number of false rejections: number of tests times level.
3. The union bound needs no independence.

## C2
1. Week 1.10: normal–normal shrinkage.
2. The factor is $\tau^2/(\tau^2 + s^2/n_S)$.
3. Compute $\mathbb E[2b\hat\Delta\Delta - b^2\hat\Delta^2]$ for a factor $b$ and insert the best $b$.

## C3
1. Week 1.7: $\partial F/\partial d = -254.6$ at reflectance 0.40, $d = 0.40$.
2. The posterior mean of $F$ moves by the data weight $0.35^2/(0.35^2 + 0.25^2)$ times the bias.
3. The posterior standard deviation is 0.203; the normal density at the centre is 0.399 per standard deviation.
