# Hints — Week 1.9

## P1
1. Precision is one over variance; precisions add.
2. $1/0.004^2 = 62\,500$ and $1/0.0012^2 = 694\,444$.
3. Prior weight = prior precision over posterior precision. For (d): the error of the posterior mean is the prior's weight times the prior's error.

## P2
1. Expand both quadratic forms of the log posterior.
2. Quadratic term: $-\tfrac12\mathbf w^\top(X^\top X/\sigma^2 + V_0^{-1})\mathbf w$. Linear term: $\mathbf w^\top(X^\top\mathbf y/\sigma^2 + V_0^{-1}\mathbf m_0)$.
3. $X^\top X = \begin{pmatrix} n & n\bar L \\ n\bar L & n\overline{L^2} \end{pmatrix}$, determinant $n\,S_{xx}$.

## P3
1. Predictive variance with a flat prior: $\sigma^2\big(1 + 1/n + (L_\ast - \bar L)^2/S_{xx}\big)$.
2. Backwards, the calibration part is the uncertainty of the fitted line at $L$, divided by $\beta$: $\sigma\sqrt{1/n + (L - \bar L)^2/S_{xx}}/\beta$.
3. Relative uncertainty grows towards low radiance twice: the absolute value grows and $L$ shrinks.

## P4
1. Under $M_0$, $\bar y \sim \mathcal N(0, s^2)$. Under $M_1$, $\bar y \sim \mathcal N(0, s^2 + \tau^2)$.
2. Take the ratio of the two normal densities at $\bar y$.
3. For (d): $\sum(y_i - \theta)^2 = \sum(y_i - \bar y)^2 + n(\bar y - \theta)^2$; the integral over $\theta$ gives a factor $\sigma/\sqrt n$.

## P5
1. Prior precision 4, data precision 5.
2. Posterior mean $= w\,300 + (1 - w)\hat\beta$; its sampling sd is $(1 - w) \times 0.447$.
3. The interval covers when $|(1 - w)\,0.447\,Z - w| < 1.96 \times 0.333$.

## P6
1. Posterior sd uses the assumed noise; the estimate scatters with the true noise.
2. Coverage $= P(|Z| < 1.96 \times 30/60)$. For (b): for evenly spread levels, the best line to a quadratic has the slope of the quadratic at the mid-point.
3. Residuals: their size, and their pattern against $L$.

## C1
1. Week 1.6, errors in the regressor.
2. Attenuation factor: true variance of the levels over true variance plus error variance.
3. It is 0.985 for this design; B3 is violated.

## C2
1. How many degrees of freedom do four points leave after fitting a line?
2. Student-$t$ quantile with 2 degrees of freedom: 4.30.
3. Ratio to 1.96.

## C3
1. The columns of $X$ are the polynomial terms evaluated at each pixel.
2. A prior on the coefficients that shrinks the high-order terms.
3. $\mathbf x_\ast^\top V_N\mathbf x_\ast$ grows where few pixels constrain the surface.
