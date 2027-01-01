# Hints — Week 1.11

## P1
1. Write both expected scores as sums over $y$ weighted by $q(y)$.
2. The difference is $\sum q\log(q/p)$. Jensen: $\mathbb E\log Z \le \log\mathbb E Z$.
3. For (d): $\log(s) + 1/(2s^2) - 1/2$.

## P2
1. Minimise $\sum_i q_if(p_i) + \lambda(1 - \sum_i p_i)$ over $p$ and set $p = q$.
2. $q_if'(q_i) = \lambda$ for every $i$, whatever the other coordinates are.
3. With $K = 2$ try $f(x) = (1 - x)^2$: what score is that?

## P3
1. $\mathbb E\lvert X - y\rvert = \int_{-\infty}^yF\,dt + \int_y^\infty(1 - F)\,dt$ and $\mathbb E\lvert X - X'\rvert = 2\int F(1 - F)\,dt$.
2. Treat $t < y$ and $t \ge y$ separately.
3. $X - Y \sim \mathcal N(0, 1 + s^2)$ and $X - X' \sim \mathcal N(0, 2s^2)$; $\mathbb E\lvert\mathcal N(0, v)\rvert = \sqrt{2v/\pi}$.

## P4
1. Expected Brier score: $q(1 - p)^2 + (1 - q)p^2$; differentiate in $p$.
2. At $p = q$ it is $q(1 - q)$.
3. The expected linear score is linear in $p$: where is a linear function extreme?

## P5
1. For C: marginally $Y \sim \mathcal N(0, 1.25)$. For I: given $x$, $Y \sim \mathcal N(x, 0.25)$.
2. The expected log score of an honest normal forecast is its differential entropy $\tfrac12\log(2\pi e\,s^2)$.
3. $\rho^2 = 1/1.25$; $I = -\tfrac12\log(1 - \rho^2)$. CRPS of an honest normal forecast: $s/\sqrt\pi$.

## P6
1. Expand the KL terms and use $\tfrac1M\sum_m p_m = \bar p$.
2. $\bar p = (0.55, 0.45)$.
3. Log score of $(0.99, 0.01)$ when the second class occurs: $-\log 0.01$.

## C1
1. Chain rule of Week 1.10.
2. It is the cumulative log score of the one-step-ahead predictions, starting from the prior.
3. Leave-one-out is the log score of predictions made from $n - 1$ observations.

## C2
1. The standardised error follows a Student-$t$ distribution.
2. Degrees of freedom: frames minus one.
3. $P(\lvert t_5\rvert < 1.96)$ and $P(\lvert t_2\rvert < 1.96)$.

## C3
1. $-\tfrac12\log(1 - \rho^2)$.
2. $1 - 0.9944^2 = 0.0112$.
3. What happens as $\rho \to 1$?
