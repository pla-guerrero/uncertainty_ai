# Hints — Week 2.7

## P1
1. Precisions add, and the learning rate multiplies the data's precision only.
2. $1/0.004^2 = 62\,500$ and $1/0.0012^2 = 694\,444$.
3. For (c): a precision of $\eta/u^2$ is that of an uncertainty $u/\sqrt\eta$. For (e): the weight of the divergence is $1/\eta$.

## P2
1. $\rho_h$ has density $e^h/Z$ with respect to $\pi$, so $\rho$ has density $g\,Z\,e^{-h}$ with respect to $\rho_h$.
2. Take the logarithm of that density and the expectation under $\rho$; then use $\mathrm{KL} \ge 0$ with equality only for equal distributions.
3. For (c) put $h = -\eta L_n$ and divide by $-\eta$. For (d): weights proportional to $e^{-1}$ and $e^{-3}$; $\mathrm{KL}$ of a point mass from a prior that gives it probability $\tfrac12$ is $\log 2$.

## P3
1. With a flat prior the tempered posterior is $\mathcal N\big(\bar f, s^2/(\eta n)\big)$, and $\bar f \sim \mathcal N(F^\ast, \sigma^2/n)$.
2. The interval contains a target at distance $b$ from $F^\ast$ when $\bar f - F^\ast$ lies between $b - w$ and $b + w$, with $w = zs/\sqrt{\eta n}$.
3. When the bias is many standard deviations, only the near end of the interval matters: $w = |b| + 1.645\,\sigma/\sqrt n$.

## P4
1. The derivative of $|y - \theta|$ with respect to $\theta$ is $-\mathrm{sign}(y - \theta)$; the risk's derivative is $2G(\theta) - 1$ with $G$ the distribution function.
2. $A = 2g(\theta^\ast)$ with $g$ the density; $B$ is the variance of a sign.
3. The Gibbs posterior has variance $1/(\eta nA)$; the sample median has variance $B/(nA^2)$. Changing the unit of $y$ by a factor $c$ multiplies the loss by $c$.

## P5
1. $U_i = R(\theta) - \ell(\theta, y_i)$ has mean zero and a range of length 1; use the lemma with $t = \lambda/n$ and multiply the $n$ factors.
2. $\mathrm{KL}$ of a point mass from a uniform prior on $K$ points is $\log K$. Minimise $\lambda/(8n) + c/\lambda$: $\lambda = \sqrt{8nc}$, value $\sqrt{c/(2n)}$.
3. For (c): $\delta/5$ in Catoni's bound means $\log(100)$ in place of $\log(20)$. For (d): look at which quantities are fixed when Markov's inequality is applied.

## P6
1. The predictive is $\mathcal N\big(\bar f,\ s^2 + s^2/(\eta n)\big)$.
2. The expected score of $\mathcal N(\bar f, v)$ is $\tfrac12\log(2\pi v) + \mathbb E(f - \bar f)^2/(2v)$, minimal at $v = \mathbb E(f - \bar f)^2 = \sigma^2(1 + 1/n)$.
3. At the optimum the score is $\tfrac12\log\big(2\pi e\,\sigma^2(1 + 1/n)\big)$.

## C1
1. Week 1.8: $\delta F = -\big(G\kappa_r + F\kappa_F/(1 - d)\big)h$.
2. The coefficient is 0.00915 per metre.
3. A uniform distribution of width $W$ has standard deviation $W/\sqrt{12}$.

## C2
1. Week 1.11: the expected excess score is the Kullback–Leibler divergence from the truth to the forecast.
2. For two normal distributions: $\log(s_2/s_1) + \big(s_1^2 + (m_1 - m_2)^2\big)/(2s_2^2) - \tfrac12$.
3. The shift adds $b^2/(2s^2)$ per frame.

## C3
1. Week 1.2: $P(|\bar X - \mu| \ge \varepsilon) \le 2e^{-2n\varepsilon^2}$.
2. Normal approximation: $n = z^2p(1 - p)/\varepsilon^2$.
3. Hoeffding uses the range; the binomial variance at $p = 0.125$ is well below the worst case of $\tfrac14$.
