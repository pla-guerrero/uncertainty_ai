# Hints — Week 1.12

## P1
1. Quadratic loss: mean, and the minimum is the variance. Absolute loss: median.
2. Solve $1 - e^{-a/m} = \tau$: $a = m\ln\big(1/(1 - \tau)\big)$. The level follows from the two unit costs: $\tau/(1 - \tau) = 4$.
3. For (d), $\mathbb E[(F - a)^2] = \mathbb V[F] + (m - a)^2$. For (e): where is an exponential density largest?

## P2
1. $L(a) = \tau\int_a^\infty(1 - P(t))\,dt + (1 - \tau)\int_{-\infty}^a P(t)\,dt$. Differentiate each integral with respect to its limit.
2. For (b): $\alpha(x - c)_+ + (1 - \alpha)(c - x)_+ = (x - c)_+ - (1 - \alpha)(x - c)$. At the minimiser, $\mathbb E[(X - q)_+] = \mathbb E[X\,\mathbb 1\{X > q\}] - q\,(1 - \alpha)$.
3. For (c): $\mathbb E[X\,\mathbb 1\{X > q\}] = \mu(1 - \alpha) + \sigma\phi(z_\alpha)$. For (d): the exponential has no memory. For (e): list the three values of the sum with their probabilities and average the worst 5 %; for the proof, use $(x + y - c_1 - c_2)_+ \le (x - c_1)_+ + (y - c_2)_+$.

## P3
1. Three actions, three expected losses: $1 - p$, $3p$, $c$.
2. Abstain when $c$ is the smallest: $c < 3p$ and $c < 1 - p$. The two lines $3p$ and $1 - p$ cross at $p = \tfrac14$.
3. For (c): $p = \Phi\big((F_0 - m)/0.3\big)$, with $\Phi^{-1}(0.1) = -1.2816$ and $\Phi^{-1}(0.7) = 0.5244$. For (d): posterior variance $s^2\tau^2/(s^2 + \tau^2)$ with $\tau = 0.5$, set equal to 0.09.

## P4
1. $x$ is binomial: mean $np$, variance $np(1 - p)$. Risk is variance plus squared bias.
2. Bias of $(x + a)/(n + a + b)$: $\big(a - (a + b)p\big)/(n + a + b)$.
3. The numerator of the risk is $np(1 - p) + \big(a - (a + b)p\big)^2$. Set the coefficients of $p$ and $p^2$ to zero: $(a + b)^2 = n$ and $2a(a + b) = n$.

## P5
1. Accepting costs $20p$ in expectation, flying again costs 5.
2. With perfect information the cost is 5 if the line is bad and 0 if it is good: $5p$ in expectation.
3. For (c): $P(\text{flag}) = 0.9p + 0.1(1 - p)$; Bayes' rule for the two posteriors; after each outcome take the cheaper action; average over the outcomes. For (f): for each fixed action the posterior expected loss averages to the prior expected loss.

## P6
1. Under the policy the states alternate $0 \to 1 \to 0$: $V(0) = r_0 + \gamma V(1)$, $V(1) = -0.1 + \gamma V(0)$.
2. For (b), in each state compare the three values $r_k + \gamma V(\min(k + 1, 2))$, $-0.1 + \gamma V(0)$ and 0, with $V(2) = V(1)$.
3. For (d): the error after $n$ sweeps is at most $\gamma^n\lVert V^\ast\rVert_\infty$. For (e): the reward of minute $t$ is collected only if the flight has survived $t$ times.

## C1
1. $\ell_{\alpha/2}(y, l) = \tfrac\alpha2(y - l) + (l - y)_+$.
2. Add the corresponding expression for $u$ at level $1 - \alpha/2$ and multiply by $2/\alpha$.
3. $\mathbb E[(Y - u)_+] = \sigma\big[\phi(z) - z\,\alpha/2\big]$ for $u = \mu + z\sigma$, $z = 1.96$.

## C2
1. Week 1.10: the James–Stein estimator.
2. Minimax is a statement about the largest risk only.
3. Two rules can have the same largest risk while one is better everywhere.

## C3
1. Week 1.5: variance in DN² is $K S + \sigma_r^2$.
2. Week 1.6: independent relative errors $\varepsilon_\text{in}$, $\varepsilon_\text{out}$ give $u^2(F) = A^2u^2(\varepsilon_\text{in}) + B^2u^2(\varepsilon_\text{out})$.
3. The in-band camera collects $L_\text{out}/L_\text{in} = 2.46$ times less signal at the same exposure.
