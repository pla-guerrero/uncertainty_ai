# Hints — Week 2.10

## P1
1. A value above $q$ is underestimated by $y - q$ and costs $\tau$ per unit; a value below $q$ is overestimated by $q - y$ and costs $1 - \tau$ per unit.
2. Between two neighbouring sample values the mean loss is linear with slope $G_n(q) - \tau$, where $G_n$ is the share of the sample at or below $q$.
3. For (d): the level is the cost of an underestimate divided by the sum of the two costs.

## P2
1. Follow the hint in the problem; then take the expectation inside the integral.
2. $G(t) - \tau$ is negative for $t < q_\tau$ and non-negative for $t \ge q_\tau$. Compare $R(a)$ and $R(b)$ with $R(q_\tau)$ for $a < q_\tau < b$.
3. For (b): condition on $X$. For (c): $G_n$ first reaches $\tau$ at the order statistic of rank $\lceil n\tau\rceil$. For (d): $P(h(Y) \le h(q)) = P(Y \le q)$; the mean of a log-normal is $e^{\mu + \sigma^2/2}$.

## P3
1. Differentiate with respect to $\mu$ and $s$; $e^{-2s} = 1/\sigma^2$.
2. $\mathbb E[(Y - \mu)^2 \mid x] = v + (\mu - m)^2$. Minimise $s + \tfrac12 c\,e^{-2s}$ over $s$.
3. For (c): $\sigma^2 = 0.25^2 + 0.25^2$; the outcome is $\mu + 0.25 + 0.25\,Z$. For (d): the bias does not average out; the noise does.

## P4
1. Under the model, $z = (y - \mu)/\sigma$ is standard normal: $\mathbb E z^2 = 1$, $\mathbb E z^3 = 0$, $\mathbb V[z^2] = 2$.
2. Ordinary: $\mu \leftarrow \mu + \eta\,(y - \mu)/\sigma^2$. Write the new residual.
3. The residual is multiplied by $1 - \eta/\sigma^2$ per step; the iteration diverges when that factor is below $-1$.

## P5
1. For (a) treat $y < l$, $l \le y \le u$ and $y > u$ separately.
2. For (b) substitute $\tau = G(t)$ in the integral over $\tau$ and integrate by parts, using $\frac{d}{dt}(G - \mathbb 1\{y \le t\})^2 = 2(G - \mathbb 1\{y \le t\})\,g$ away from $t = y$.
3. For (c): $\mathbb E[(z - Z)\,\mathbb 1\{Z < z\}] = z\,\Phi(z) + \phi(z)$. For (d): the midpoint rule over-estimates the integral of a concave function.

## P6
1. The error of the prediction in a new block is $b + \varepsilon$.
2. Given $b$: $P(-1.645\,\sigma_\varepsilon - b \le \varepsilon \le 1.645\,\sigma_\varepsilon - b)$. Over blocks: $b + \varepsilon \sim \mathcal N(0, \sigma_\varepsilon^2(1 + \lambda))$.
3. For (c) invert $2\Phi(1.645/\sqrt{1 + \lambda}) - 1 = c$. For (d): standard error $= \mathrm{sd}/\sqrt{16}$ and $n_\text{eff} = c(1 - c)/\mathrm{se}^2$.

## C1
1. Week 1.5: the variance of one frame in DN is gain times the signal above dark, plus the read noise squared.
2. Divide by (response $\times$ exposure time) squared to get radiance units: 0.264 and 0.655.
3. Week 1.1: $u^2(F) = \big(u^2(L_\text{in}) + d^2u^2(L_\text{out})\big)/(1 - d)^2$.

## C2
1. Week 1.9: precisions add.
2. The weight of the measurement is its precision over the sum of the two.
3. The prior is the population of cells of *this* field.

## C3
1. Week 1.7: $\partial F/\partial d = (F - L_\text{out})/(1 - d) = -254.6$.
2. The depth error is $0.0103 \times 0.40$; the tolerance was 0.147 % of $d$.
3. Week 1.7 ended with a band depth per pixel.
