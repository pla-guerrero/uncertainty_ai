# Solutions — Week 3.14

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** By the law of large numbers the mean of infinitely many draws from the fixed $\hat F_n$ is $\bar y$, every time. The population has been declared known, and it is $\hat F_n$. The ordinary bootstrap has spread only because it stops at $n$ draws, a number chosen to imitate the sampling of the data. In the urn each drawn value changes the distribution of all later ones. An early surplus of large values is not averaged away but reinforced, and the limit differs from path to path. The spread of the limits is the statement "the population may not look like the sample".

**Section 6.** The loss scores the whole forecast of $y_\ast$. Given a context, the outcomes $y_\ast$ of all training tasks compatible with that context scatter around the network's mean because of noise and because the function at $x_\ast$ is not yet determined. The log score is best when the stated variance equals this total scatter. With few context points the compatible functions differ widely and the scatter is large, with many it approaches the noise. The network sees contexts of every size and must match the scatter for each. Uncertainty about the function thus enters through the outcomes, as in the identity $\mathbb V[y_\ast \mid \mathcal D] = \sigma^2 + \mathbb V[f(x_\ast) \mid \mathcal D]$. For context sizes outside the training range nothing enforces it.

---

## P1

(a) $\tfrac14 \times \tfrac25 \times \tfrac16 = \tfrac1{60}$. Formula: $3!\,(2!\,1!)/6! = 12/720 = 1/60$. Order 4, 1, 4: $\tfrac14 \times \tfrac15 \times \tfrac26 = \tfrac1{60}$, the same.

(b) Mean $1/4$; variance $3/(16 \times 5) = 0.0375$, sd 0.194. Beta$(1, 3)$; $P(w > \tfrac12) = (1/2)^3 = 0.125$.

(c) $\bar y = 1.6$; squared deviations 0.36, 0.04, 0, 0.64, mean 0.26, $s_n = 0.510$. Limit: $0.510/\sqrt5 = 0.228$. Stopped at 8: $0.228 \times \sqrt{4/8} = 0.161$. Ordinary bootstrap: $0.510/\sqrt4 = 0.255$.

## P2

(a) Let value $j$ be copied $t_j$ times in $T$ draws. Its $m$-th copy is drawn with probability $m/i$ at population size $i$. The numerators multiply to $\prod_jt_j!$ and the denominators to $n(n+1)\cdots(n+T-1) = (n+T-1)!/(n-1)!$, for every order. So $P(J_{1:T}) = (n-1)!\prod_jt_j!/(n+T-1)!$. The Dirichlet integral gives $\int\prod_jw_j^{t_j}\,(n-1)!\,d\mathbf w$ the same value. Hence the sequence has the law of: $\mathbf w \sim$ Dirichlet$(1, \dots, 1)$, then independent indices with probabilities $\mathbf w$. Under that law, the share $(1 + t_j)/(n + T) \to w_j$ almost surely. The existence of the limit and its distribution depend on the law of the sequence only, so they hold for the urn.

(b) $\mathbb V\big[\sum_jw_jy_j\big] = \sum_{jk}y_jy_k\big(\delta_{jk}/n - 1/n^2\big)/(n+1) = \big(\overline{y^2} - \bar y^2\big)/(n+1) = s_n^2/(n+1)$.

(c) $P_{i+1}(A) = \big(iP_i(A) + \mathbf 1\{y_{i+1} \in A\}\big)/(i+1)$. With $y_{i+1} \sim P_i$ the indicator has expectation $P_i(A)$, so $\mathbb E[P_{i+1}(A) \mid y_{1:i}] = P_i(A)$.

## P3

(a) Draw $\varphi$, then $\mathcal D$ and $(x_\ast, y_\ast)$. Given $(x_\ast, \mathcal D)$, $y_\ast$ has the density $p(y_\ast \mid x_\ast, \mathcal D) = \int p(y_\ast \mid x_\ast, \varphi)\,\Pi(d\varphi \mid \mathcal D)$: this uses that outcomes are independent given $\varphi$ and that inputs carry no information about $\varphi$. By the tower rule $\mathcal L(q) - \mathcal L(p) = \mathbb E_{x_\ast, \mathcal D}\,\mathbb E_{y_\ast \sim p}\log(p/q) = \mathbb E_{x_\ast, \mathcal D}\,\mathrm{KL}(p\,\|\,q) \ge 0$. The prior enters twice: it defines the target $p$, and it weights the datasets over which the gap is averaged.

(b) $\log 1.08 + (1 + 0.15^2)/(2 \times 1.08^2) - 0.5 = 0.0770 + 0.4383 - 0.5 = 0.0153$ nats.

(c) For an interval that depends on $(x_\ast, \mathcal D)$ only, its probabilities under $p$ and $q$ differ by at most the total variation distance, which is at most $\sqrt{\mathrm{KL}/2}$. By Jensen's inequality the average is at most $\sqrt{0.020/2} = 0.10$. This is a bound: in the lab, at a gap of 0.018 nats, the network's own 90 % intervals covered 0.908.

## P4

(a) $y_{i+1} - \bar y_i$ has mean zero and variance $\kappa^2\hat\sigma_i^2$. From the update, $\mathbb E[\hat\sigma_{i+1}^2] = \hat\sigma_i^2\,\tfrac{i}{i+1}\big(1 + \tfrac{\kappa^2}{i+1}\big)$.

(b) The factor is $\tfrac{i(i+2)}{(i+1)^2} = \tfrac{i}{i+1}\cdot\tfrac{i+2}{i+1}$. The first parts multiply to $n/N$, the second to $(N+1)/(n+1)$. Product $\tfrac{n(N+1)}{(n+1)N} \to \tfrac{n}{n+1}$; for $n = 10$: 0.909.

(c) $\tfrac{i}{i+1}\big(1 + \tfrac{\kappa_i^2}{i+1}\big) = 1$ gives $\kappa_i^2 = (i+1)/i$. The predictive must be slightly wider than the plug-in, to allow for the error of the running mean.

(d) $\kappa^2 - 1 = -0.19$. Factor $100^{-0.19} = 0.417$. The reported variance is a function of the stopping point and has no meaning as a posterior.

## P5

(a) Uniform on $(0, 1)$: the probability integral transform (Week 1.11).

(b) Put $v = \Phi(Z)$, $Z \sim \mathcal N(0, 1)$, $a = \Phi^{-1}(u)$. With $Z'$ independent standard normal, $H_\rho(u, \Phi(Z)) = P\big(Z' \le (a - \rho Z)/\sqrt{1 - \rho^2} \mid Z\big) = P\big(\rho Z + \sqrt{1 - \rho^2}\,Z' \le a \mid Z\big)$. Averaged over $Z$ this is $P(\mathcal N(0, 1) \le a) = u$, because $\rho Z + \sqrt{1 - \rho^2}\,Z'$ is standard normal. With (a), $\mathbb E[P_{i+1}(y) \mid y_{1:i}] = (1 - \alpha_i)P_i(y) + \alpha_iP_i(y) = P_i(y)$, for every $y$. A distribution function determines the distribution, and the identity extends to every Borel set. No prior or likelihood was named.

(c) For $v < u$ the argument of $\Phi$ tends to $+\infty$, for $v > u$ to $-\infty$: $H_\rho \to \mathbf 1\{v < u\} = \mathbf 1\{y_{i+1} < y\}$ almost surely. The rule becomes $P_{i+1}(y) = \big(iP_i(y) + \mathbf 1\{y_{i+1} \le y\}\big)/(i+1)$ up to the single point $y = y_{i+1}$: the update of the empirical predictive. With $\rho < 1$ each value is spread smoothly over its surroundings.

## P6

(a) $2\Phi(1.645 \times 0.3/0.6) - 1 = 0.59$.

(b) Per residual, $\log\tfrac{p_{0.6}}{p_{0.3}} = -\log 2 + \tfrac{e^2}{2}\big(\tfrac1{0.09} - \tfrac1{0.36}\big)$ with $\mathbb E e^2 = 0.36$: $-0.693 + 1.5 = 0.807$. Forty residuals: 32.3 nats. The prior odds are even, so the predictive is the one with noise 0.6 for all practical purposes. A little prior mass in the right place is worth more than any amount of data under a prior without it.

(c) If the gap on all other tasks were zero, the gap on yours could be $0.020/0.02 = 1.0$ nat. The published or measured average says almost nothing about rare tasks. Generate tasks like yours and measure the gap, or the coverage, on them.

## C1

Between plots: $0.53/\sqrt{26} = 0.104$ (Bayesian bootstrap; 0.106 with the ordinary one). Common: $103.61 \times 0.0010 = 0.104$, the same error for all plots of the flight. Together $\sqrt{0.104^2 + 0.104^2} = 0.147$. Any bootstrap sees only the first part, since the second did not vary in the sample. More plots from the same flight reduce the first part and leave the second. The common-mode term $F\varepsilon_c$ is not included here: the question gives no value for it.

## C2

$k = \lceil 21 \times 0.9\rceil = 19$: the second largest of the 20 scores. Coverage $19/21 = 0.905$ exactly, for exchangeable plots, averaged over calibration sets. Given the calibration set it is a draw from Beta$(19, 2)$ with sd 0.063 and central 90 % range 0.78 to 0.98. For 99 % at least 99 calibration plots are needed; with 20 the only valid interval is the whole line.

## C3

For cameras drawn from the training prior: 95 %, since the network returns the exact posterior and its credible intervals cover exactly on average over the prior. For the camera at 301, two prior standard deviations from the prior mean: 80 % over repeated calibrations (Week 1.9, section 5). Training a network on the prior has not changed this: a prior-fitted network is a fast way to obtain a prior's answer. Whether the prior describes your camera remains your question.
