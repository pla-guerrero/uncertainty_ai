# Hints — Week 2.14

## P1
1. The variance of a difference of independent values is the sum of the variances.
2. $0.15^2 = 0.0225$, $0.10^2 = 0.0100$; expanded uncertainties are twice the standard ones.
3. For (c): $P(|Z| > 2) = 4.55\,\%$. For (d) add $0.17^2$ under the root. For (e) the covariance $0.08^2$ enters with $-2u(x, y)$.

## P2
1. Expand $\mathrm{Cov}(\alpha_j + \beta_jT + \varepsilon_j,\ \alpha_k + \beta_kT + \varepsilon_k)$ into four terms.
2. The off-diagonal elements contain no error variance: $C_{12} = \beta_1\beta_2\sigma_T^2$ and so on. Form $C_{12}C_{13}/C_{23}$.
3. That ratio is $\beta_1^2\sigma_T^2$, the signal part of $C_{11}$. For (d): $0.225 \times 0.300/0.270 = 0.25$.

## P3
1. Only one element of $C$ changes.
2. $C_{23} = \beta_2\beta_3\sigma_T^2 + c$. Insert it into each of the three formulas; in two of them it is in the numerator, in one in the denominator.
3. $\hat\sigma_2^2 = \sigma_2^2 - c\,\beta_2/\beta_3$; with $c = 0.5 \times 0.10 \times 0.25$.

## P4
1. The slope is a ratio of sample moments; find the limits of $\mathbb V[x]$ and $\mathrm{Cov}(x, y)$.
2. $\mathrm{Cov}(\xi + \delta,\ \alpha + \beta\xi + \epsilon) = \beta\sigma_\xi^2$. The intercept follows from the line passing through the means.
3. For (d): the residual variance is $\mathbb V[y] - \mathrm{Cov}(x, y)^2/\mathbb V[x]$, and the standard error of the slope is $\sqrt{\text{residual variance}/(n\,\mathbb V[x])}$. Set 1.96 standard errors equal to the bias.

## P5
1. Find a vector $\mathbf w$ with $\mathbf w^\top\mathbf d$ independent of $\xi$.
2. $\mathbf w = (-b, 1)$. Minimise $\mathbf d^\top\Sigma^{-1}\mathbf d$ subject to $\mathbf w^\top\mathbf d = e$ with a Lagrange multiplier: $\mathbf d = \mu\Sigma\mathbf w$.
3. For (c): with $a = \bar y - b\bar x$, $S \propto (s_{yy} - 2bs_{xy} + b^2s_{xx})/(\sigma_y^2 + b^2\sigma_x^2)$; differentiate the quotient. For (d): insert $s_{xx} \to \sigma_\xi^2 + \sigma_\delta^2$, $s_{xy} \to \beta\sigma_\xi^2$, $s_{yy} \to \beta^2\sigma_\xi^2 + \sigma_\epsilon^2$ and simplify $s_{yy} - \lambda s_{xx}$ first.

## P6
1. The grand mean is the mean of the cluster effects plus the mean of all within-cluster terms.
2. $\mathbb V[\bar D] = \sigma_b^2/K + \sigma_w^2/(Km)$; substitute $\sigma_b^2 = \rho_I\sigma^2$.
3. For (b): the naive test rejects when $|Z| > 1.96 \times$ (naive standard error / true standard deviation). For (d): write out the entries of $\mathbf w_A - \mathbf w_B$ and sum their squares.

## C1
1. Week 1.7: $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$. Insert $L(1 + \varepsilon)$ for both radiances.
2. Collect the terms without $F_\text{LED}$ (the intercept) and those proportional to it (the slope).
3. Intercept $\dfrac{rE_\text{in}}{\pi(1 - d)}(\varepsilon_\text{in} - \varepsilon_\text{out})$; slope $1 + (\varepsilon_\text{in} - d\,\varepsilon_\text{out})/(1 - d)$. Then $\varepsilon_\text{in} = \varepsilon_c + \varepsilon_d/2$, $\varepsilon_\text{out} = \varepsilon_c - \varepsilon_d/2$.

## C2
1. Week 1.4: the probability that none of $n$ independent tests gives a false alarm.
2. $1 - 0.9545^{30}$.
3. Bonferroni: each test at $0.05/30$, two-sided.

## C3
1. Week 1.11: the logarithmic score of a normal forecast $\mathcal N(0, s^2)$ at outcome $D$ is $-\ln s - D^2/2s^2$ plus a constant.
2. Take the expectation over $D \sim \mathcal N(0, \sigma^2)$ with $s = f\sigma$, and subtract the value at $f = 1$.
3. Loss $= \ln f + 1/(2f^2) - 1/2$.
