# Solutions — Week 1.12

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`. All costs are illustrative.

---

## W. The *Why?* prompts

**Section 3.** *"Unbiased."* The posterior mean is not unbiased in the repeated-sampling sense: for a fixed true value it is pulled towards the prior (Week 1.9: a bias of $-0.44$ for the camera whose gain was 301; Week 1.10: shrinkage). What is true is that its error averages to zero over the prior and the data together, $\mathbb E[F - \mathbb E[F \mid y]] = 0$, which is a statement about the population of pixels and not about any one of them. *"Smallest error."* It has the smallest expected *squared* error, again averaged over the prior. For the absolute error the median is better (for the exponential posterior of P1 the mean costs 6 % more), and for a user whose two kinds of error have different prices it is a quantile. The sentence is correct once it reads: "because, among all reports, it has the smallest mean squared error on average over pixels like these".

**Section 7.** *At least the value-at-risk.* The minimum of $g$ is attained at $c = q_\alpha$, and $g(q_\alpha) = q_\alpha + \mathbb E[(X - q_\alpha)_+]/(1 - \alpha)$ is $q_\alpha$ plus a non-negative term. *At least the mean.* For every $c$, $(X - c)_+ \ge X - c$ and $1/(1 - \alpha) \ge 1$, so $g(c) \ge c + \mathbb E[(X - c)_+] \ge c + \mathbb E[X] - c = \mathbb E[X]$. A lower bound for every $c$ is a lower bound for the minimum. Both bounds are attained only in degenerate cases: the first when no outcome exceeds $q_\alpha$, the second when $\alpha = 0$ or $X$ is constant.

---

## P1

(a) The mean, $0.8$; the minimal expected loss is the variance, $m^2 = 0.64$.

(b) $P(a) = \tfrac12$, so $a = m\ln 2 = 0.555$.

(c) The pinball loss charges $\tau$ per unit of underestimate and $1 - \tau$ per unit of overestimate: $\tau/(1 - \tau) = 4$, $\tau = 0.8$. The report solves $1 - e^{-a/m} = 0.8$: $a = m\ln 5 = 1.288$.

(d) Absolute loss: the mean costs $2m/e = 0.589$ against $m\ln 2 = 0.555$ for the median, 6.1 % more. Quadratic loss: the median costs $m^2 + (m - m\ln 2)^2 = 0.64 + 0.245^2 = 0.700$, 9.4 % more than the mean.

(e) The density is largest at $f = 0$: the report is zero, the mode. It is the Bayes estimate for a loss that charges the same for every error beyond a small window. Under quadratic loss it costs $m^2 + m^2 = 1.28$, twice the minimum. A retrieval that returns the most probable value of a skewed posterior returns the report that almost no user's loss asks for.

## P2

(a) For any $f$, $(f - a)_+ = \int_a^\infty\mathbb 1\{f > t\}\,dt$ and $(a - f)_+ = \int_{-\infty}^a\mathbb 1\{f \le t\}\,dt$. Taking expectations, $L(a) = \tau\int_a^\infty(1 - P(t))\,dt + (1 - \tau)\int_{-\infty}^aP(t)\,dt$. Differentiating with respect to the limits: $L'(a) = -\tau(1 - P(a)) + (1 - \tau)P(a) = P(a) - \tau$. $P$ is non-decreasing, so $L'$ changes sign once, from negative to positive, where $P(a) = \tau$: $L$ is convex and the $\tau$ quantile minimises it.

(b) $\ell_\alpha(x, c) = \alpha(x - c)_+ + (1 - \alpha)\big[(x - c)_+ - (x - c)\big] = (x - c)_+ - (1 - \alpha)(x - c)$. Hence $\mathbb E[(X - c)_+] = \mathbb E[\ell_\alpha(X, c)] + (1 - \alpha)(\mathbb E[X] - c)$ and $g(c) = \mathbb E[X] + \mathbb E[\ell_\alpha(X, c)]/(1 - \alpha)$. By (a) the minimiser is the $\alpha$ quantile $q = \mathrm{VaR}_\alpha$. For a continuous distribution $P(X > q) = 1 - \alpha$, so $\mathbb E[(X - q)_+] = \mathbb E[X\,\mathbb 1\{X > q\}] - q(1 - \alpha)$ and $g(q) = \mathbb E[X\,\mathbb 1\{X > q\}]/(1 - \alpha) = \mathbb E[X \mid X > q]$.

(c) With $q = \mu + \sigma z_\alpha$: $\mathbb E[X\,\mathbb 1\{X > q\}] = \mu(1 - \alpha) + \sigma\int_{z_\alpha}^\infty t\,\phi(t)\,dt = \mu(1 - \alpha) + \sigma\phi(z_\alpha)$. Dividing by $1 - \alpha$ gives the claim. Numbers: $z_{0.9} = 1.2816$, $\phi(z_{0.9}) = 0.1755$. $\mathrm{VaR}_{0.9} = 2 + 0.5 \times 1.2816 = 2.641$; $\mathrm{CVaR}_{0.9} = 2 + 0.5 \times 1.755 = 2.877$.

(d) $\mathrm{VaR}_\alpha = m\ln\big(1/(1 - \alpha)\big)$. Beyond any level an exponential variable exceeds it by another exponential with the same mean, so $\mathrm{CVaR}_\alpha = \mathrm{VaR}_\alpha + m$. Numbers: $0.8\ln 10 = 1.842$ and $2.642$. For the normal loss CVaR exceeds VaR by $0.47\sigma$; for the exponential by a full standard deviation: the heavier the tail, the less the quantile says about it.

(e) One line: $P(X = 0) = 0.96 \ge 0.95$, so $\mathrm{VaR}_{0.95} = 0$. The worst 5 % of outcomes contain the loss of 1 with probability 0.04 and zero otherwise: $\mathrm{CVaR}_{0.95} = 0.04/0.05 = 0.8$. Sum: $P(0) = 0.9216$, $P(1) = 0.0768$, $P(2) = 0.0016$. $P(\text{sum} \le 0) = 0.9216 < 0.95$, so $\mathrm{VaR}_{0.95} = 1 > 0 + 0$: VaR is not subadditive. The worst 5 %: the value 2 with mass 0.0016 and the value 1 with the remaining 0.0484, so $\mathrm{CVaR}_{0.95} = (0.0032 + 0.0484)/0.05 = 1.032 \le 1.6$. Proof: with $c_1$, $c_2$ the minimisers for $X$ and $Y$, $\mathrm{CVaR}_\alpha(X + Y) \le g_{X+Y}(c_1 + c_2) = c_1 + c_2 + \mathbb E[(X + Y - c_1 - c_2)_+]/(1 - \alpha) \le g_X(c_1) + g_Y(c_2)$, because the positive part of a sum is at most the sum of the positive parts.

## P3

(a) Expected losses: "stressed" $1 - p$; "healthy" $3p$; no statement $c$. Take the smallest. Without abstention the declaration changes where $1 - p = 3p$: at $p = \tfrac14$. A pixel is declared stressed as soon as the probability of stress exceeds a quarter, because the miss is three times as costly as the false alarm.

(b) Abstain when $c < 3p$ and $c < 1 - p$: for $c/3 < p < 1 - c$, which is $0.1 < p < 0.7$. The interval is empty when $c/3 \ge 1 - c$, that is for $c \ge \tfrac34$: the largest useful cost of abstention is the expected loss at the crossing point, $0.75$.

(c) $p = \Phi\big((1.0 - m)/0.3\big)$. $p > 0.1$ gives $m < 1.0 + 0.3 \times 1.2816 = 1.384$; $p < 0.7$ gives $m > 1.0 - 0.3 \times 0.5244 = 0.843$. The rule abstains for $0.843 < m < 1.384$: the undecided zone reaches 0.38 above the threshold and only 0.16 below it. Without abstention the boundary would be at $m = 1.0 + 0.3 \times 0.674 = 1.202$.

(d) The best report costs the posterior variance, $s^2\tau^2/(s^2 + \tau^2)$ with $\tau = 0.5$. Setting it to 0.09: $s^2 = 0.09 \times 0.25/(0.25 - 0.09) = 0.1406$, $s = 0.375$. Pixels with noise below 0.375 are reported. $0.3\,e^{0.5Z} < 0.375$ for $Z < 2\ln 1.25 = 0.446$: a fraction $\Phi(0.446) = 0.672$. (The lab finds 67.2 %.)

## P4

(a) $x/n$ is unbiased with variance $p(1 - p)/n$: that is its risk, largest at $p = \tfrac12$, where it is $1/(4n)$.

(b) The mean of the estimate is $(np + a)/(n + a + b)$, so its bias is $\big(a - (a + b)p\big)/(n + a + b)$; its variance is $np(1 - p)/(n + a + b)^2$. Risk: $\big[np(1 - p) + (a - (a + b)p)^2\big]/(n + a + b)^2$.

(c) The numerator is $a^2 + \big(n - 2a(a + b)\big)p + \big((a + b)^2 - n\big)p^2$. It is constant when $a + b = \sqrt n$ and $a = n/(2\sqrt n) = \sqrt n/2$, so $a = b = \sqrt n/2$, and the risk is $(n/4)/(n + \sqrt n)^2 = 1/\big(4(1 + \sqrt n)^2\big)$. A Bayes rule with constant risk is minimax: no estimator has a smaller largest risk, and $\mathrm{Beta}(\sqrt n/2, \sqrt n/2)$ is a least favourable prior.

(d) $n = 16$: $a = b = 2$, constant risk $1/100 = 0.0100$, against $1/64 = 0.0156$ for $x/n$. $x/n$ is better where $p(1 - p)/16 < 0.01$, that is $p(1 - p) < 0.16$: for $p < 0.2$ and $p > 0.8$. For $x = 0$: $x/n = 0$, minimax estimate $(0 + 2)/20 = 0.10$.

(e) At $p = 0.02$: $0.02 \times 0.98/16 = 0.0012$ against $0.0100$, eight times larger for the minimax estimator, which reports 10 % saturated pixels when none of sixteen was. Use $x/n$, or better a prior concentrated near zero. The least favourable prior, $\mathrm{Beta}(2, 2)$, is centred on $p = \tfrac12$, where the binomial variance is largest; nobody believes that of saturation. Minimax is optimal against an opponent, and the scene is not an opponent.

## P5

(a) Accepting costs $20p$, flying again costs 5: fly again for $p > 0.25$.

(b) Acting now costs $\min(20p, 5)$. With perfect information the cost is 5 for a bad line and 0 for a good one: $5p$. $\mathrm{EVPI}(p) = \min(20p, 5) - 5p$, which is $15p$ below $p = 0.25$ and $5(1 - p)$ above. At $p = 0.357$: $5 \times 0.643 = 3.2$ minutes. Largest at $p = 0.25$: $3.75$ minutes.

(c) $P(\text{flag}) = 0.357 \times 0.9 + 0.643 \times 0.1 = 0.386$. $P(\text{bad} \mid \text{flag}) = 0.321/0.386 = 0.833$: fly again, cost 5. $P(\text{bad} \mid \text{no flag}) = 0.0357/0.614 = 0.058$: accept, expected cost $20 \times 0.058 = 1.16$. Expected cost with the look: $0.386 \times 5 + 0.614 \times 1.16 = 2.64$. Without it: 5. $\mathrm{EVSI} = 2.36$ minutes, 73 % of the EVPI.

(d) Yes: it is worth 2.36 minutes and costs one.

(e) Without the look: accept, at a cost of 0.4. $P(\text{flag}) = 0.018 + 0.098 = 0.116$ and $P(\text{bad} \mid \text{flag}) = 0.018/0.116 = 0.155$: accepting still costs $3.1 < 5$. The line is accepted after either outcome, the expected cost is again $20 \times 0.02 = 0.4$, and the EVSI is zero. A look that cannot change the action is worth nothing, however accurate it is.

(f) Let $\bar\ell(a \mid y)$ be the posterior expected loss. For each fixed $a$, $\mathbb E_y[\bar\ell(a \mid y)] = \mathbb E[\ell(\theta, a)]$. Since $\min_{a'}\bar\ell(a' \mid y) \le \bar\ell(a \mid y)$ for every $y$ and every $a$, $\mathbb E_y[\min_{a'}\bar\ell(a' \mid y)] \le \mathbb E[\ell(\theta, a)]$ for every $a$, in particular for the $a$ that minimises the right side. The decision-maker with the observation can always do what the one without it would have done.

## P6

(a) $V(0) = r_0 + \gamma V(1)$ and $V(1) = -0.1 + \gamma V(0)$ give $V(0) = (r_0 - 0.1\gamma)/(1 - \gamma^2) = (0.869 - 0.095)/0.0975 = 7.94$ and $V(1) = -0.1 + 0.95 \times 7.94 = 7.45$. Also $V(2) = V(1)$, since the action and its consequence are the same.

(b) State 0: continue $0.869 + 0.95 \times 7.445 = 7.94$; revisit $-0.1 + 0.95 \times 7.942 = 7.45$; land 0. Continue is best and reproduces $V(0)$. State 1: continue $0.086 + 0.95 \times 7.445 = 7.16$; revisit $7.45$; land 0. Revisit. State 2: continue $-1.482 + 0.95 \times 7.445 = 5.59$; revisit $7.45$. Revisit. The value of the policy satisfies $V = TV$, and the solution of that equation is unique, so the policy is optimal.

(c) With one minute to go the future is worth nothing, and only the immediate rewards count: continue at 0 (0.869), continue at 1 ($0.086 > 0 > -0.1$), land at 2 ($0 > -0.1 > -1.482$). A revisit is an investment that needs at least one later line to pay back.

(d) $\lVert V_n - V^\ast\rVert_\infty \le \gamma^n\lVert V^\ast\rVert_\infty = 0.95^n \times 7.94$. Below 0.01 for $n \ge \ln(794)/\ln(1/0.95) = 130.2$: 131 sweeps. Without knowing $V^\ast$, bound it by $r_\text{max}/(1 - \gamma) = 17.4$: 146 sweeps.

(e) The reward of minute $t$ is collected if the flight survived the $t$ earlier ends of minutes, with probability $\gamma^t$, independently of the states visited. The expected total is $\sum_t\gamma^t\,\mathbb E[r_t]$, the discounted value.

---

## C1

$\ell_{\alpha/2}(y, l) = \tfrac\alpha2(y - l)_+ + (1 - \tfrac\alpha2)(l - y)_+ = \tfrac\alpha2(y - l) + (l - y)_+$ and $\ell_{1 - \alpha/2}(y, u) = \tfrac\alpha2(u - y) + (y - u)_+$. Their sum is $\tfrac\alpha2(u - l) + (l - y)_+ + (y - u)_+$, which is $\tfrac\alpha2$ times the interval score. Each pinball loss is minimised in expectation by its quantile, so the score is minimised by $l = q_{\alpha/2}$ and $u = q_{1 - \alpha/2}$: this is the sense in which it is proper. For the ideal interval of a normal forecast, $\mathbb E[(Y - u)_+] = \sigma[\phi(z) - z\alpha/2]$ and the same for the lower side, so the expected score is $2z\sigma + \tfrac4\alpha\sigma[\phi(z) - z\alpha/2] = 4\sigma\phi(z)/\alpha$. With $\sigma = 2$, $z = 1.96$: $8 \times 0.0584/0.05 = 9.35$, against a width of 7.84. Even a perfect forecaster pays 1.51 on average for the 5 % of outcomes outside.

## C2

No contradiction. Minimax concerns the largest risk, which for $\hat{\boldsymbol\theta} = \mathbf y$ is 10 and cannot be lowered. The James–Stein estimator (Week 1.10) has risk below 10 for every $\boldsymbol\theta$, tending to 10 as $\lVert\boldsymbol\theta\rVert \to \infty$: its largest risk is also 10, so it is minimax as well, and it dominates $\mathbf y$, which is therefore inadmissible. Minimax rules need not be unique and need not be admissible; the criterion looks at one point of the risk function and is blind to everything below it.

## C3

Variances $0.5 \times 18\,785 + 16 = 9408$ and $0.5 \times 46\,287 + 16 = 23\,159$ DN²: standard deviations 97.0 and 152.2 DN, relative 0.516 % and 0.329 %. Contributions to $u(F)$: $104.36 \times 0.00516 = 0.539$ (in-band) and $102.86 \times 0.00329 = 0.338$ (continuum); $u(F) = 0.636$, of which the in-band camera supplies 72 % of the variance. For $0.15$: $(0.636/0.15)^2 = 18$ pixel-frames, provided nothing fixed is left in the average (Week 1.5). The in-band camera is the noisier one in relative terms and it is far from full well. Its exposure can be lengthened by $L_\text{out}/L_\text{in} = 2.46$ before it saturates any earlier than the continuum camera; its relative noise then equals the continuum camera's, 0.329 %, and $u(F) = \sqrt{0.343^2 + 0.338^2} = 0.482$, 24 % lower, at no additional risk of saturation. The exposure decision of the lab treats one common exposure; with two, the loss function changes and so does the answer.
