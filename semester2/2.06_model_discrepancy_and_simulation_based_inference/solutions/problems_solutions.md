# Solutions — Week 2.6

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The data see one thing: what the simulator predicts plus the discrepancy. More pixels measure that sum more precisely. They contain nothing about how the sum divides into "the parameter" and "the simulator's error", because moving an amount from one to the other leaves every prediction unchanged. The division is made by the prior of the discrepancy, and the prior is not touched by data that cannot tell the two apart. In the worked example the posterior standard deviation goes from 0.760 with one block to 0.750 with a hundred: the noise term shrinks tenfold and was never the problem.

**Section 5.** The prior satisfies step 2 directly: the generating parameter and the returned draws are independent draws from one distribution, the prior, so they are exchangeable and steps 3 and 4 follow. It never needs step 1, which is where the data enter. Two additions separate it from the true posterior. The first is sharpness (Week 1.11): compare the spread of the returned samples with the spread of the prior; in the lab 1.15 against 0.13. The second stays inside SBC: rank a quantity that depends on the data, for instance the log-likelihood $\log p(x^\ast \mid \theta)$. The derivation holds for any function of $\theta$ that is fixed once $x^\ast$ is given, so the exact posterior still passes. Prior draws explain $x^\ast$ worse than the parameter that generated it, so their ranks pile up at one end.

---

## P1

(a) $p(x) \times p(\theta \mid x)$; the posterior $p(\theta \mid x^\ast)$; exchangeable (independent draws from one distribution); $(L + 1)!$ orders; $P(R = j) = L!/(L + 1)! = 1/(L + 1)$.

(b) Uniform on $(0, 1)$; binomial with parameters $L$ and $U$; $P(R = j) = \int_0^1\binom{L}{j}u^j(1 - u)^{L - j}\,du = \binom{L}{j}\,j!\,(L - j)!/(L + 1)! = 1/(L + 1)$.

(c) $1000/10 = 100$ counts; the standard deviation is $\sqrt{1000 \times 0.1 \times 0.9} = 9.5$.

(d) $0.5/\sqrt{1000} = 0.0158$. The share becomes $2\Phi(0.6745\,s) - 1$; setting it to $0.5 + 2 \times 0.0158 = 0.5316$ gives $s = \Phi^{-1}(0.7658)/0.6745 = 1.075$. A thousand replicates resolve a width error of about 7.5 %, and nothing smaller.

## P2

(a) A pair $(\theta, x)$ is drawn with density $p(\theta)\,p(x \mid \theta)$ and kept with probability $\mathbb 1\{\lVert x_o - x\rVert \le \varepsilon\}$. The density of kept pairs is proportional to the product. The uniform density of $\xi$ on the ball is the indicator divided by the ball's volume, so the product is $p(\theta)\,p(x \mid \theta)\,p_\xi(x_o - x)$ up to a constant: prior, times the simulator's density, times the density of the observation given the simulator's output in the enlarged model. Integrating over the unobserved $x$ gives $p(\theta)\,p(x_o \mid \theta)$ for that model, which is proportional to its posterior.

(b) In the enlarged model $x_o = \theta + \sigma\epsilon + \xi$. With a flat prior the posterior density of $\theta$ is the density of the total error at $x_o - \theta$, so its variance is that of the total error, $\sigma^2 + \varepsilon^2/3$. The acceptance rate is the prior-predictive mass of $[x_o - \varepsilon, x_o + \varepsilon]$, proportional to its length $2\varepsilon$. The standard deviation is 5 % too large when $\varepsilon^2/3 = (1.05^2 - 1)\sigma^2$, that is $\varepsilon = 0.555\,\sigma$.

(c) A disc of radius 0.4 in scaled units has standard deviation $0.4/2$ along each axis; in $\rho$ that is $0.2 \times 0.00528$, and in $F$ it is $257.1 \times 0.2 \times 0.00528 = 0.271$. In quadrature with 0.131: 0.301. The lab finds 0.305. The remainder comes through the second summary: $F = L_\text{out}(\rho - d)/(1 - d)$ is proportional to $L_\text{out}$ and hence to $a$, and the disc's spread in $a$, $0.2 \times 0.0727$, adds $(F/a) \times 0.0145 = 0.054$; all three in quadrature give 0.306. The acceptance rate goes as $\varepsilon^2$: reducing the tolerance from 0.4 to 0.1 costs a factor of 16.

## P3

Integrating the discrepancy out, $\mathbf y \sim \mathcal N(\theta\mathbf x,\ \Sigma_\delta + s^2I)$ and the posterior variance is $1/(\mathbf x^\top\Sigma^{-1}\mathbf x)$, with $\sum x = 6$ and $\sum x^2 = 14$.

(a) $\hat\theta = \sum x_iy_i/\sum x_i^2 \to \sum x_i(2x_i + 0.7)/14 = 2 + 0.7 \times 6/14 = 2.3$: the pseudo-true value, with a posterior width that tends to zero.

(b) $\Sigma = \tau^2\mathbf 1\mathbf 1^\top + s^2I$, so $\mathbf x^\top\Sigma^{-1}\mathbf x = s^{-2}\big(14 - 36\tau^2/(s^2 + 3\tau^2)\big) = (14s^2 + 6\tau^2)/\big(s^2(s^2 + 3\tau^2)\big)$. Variance $0.01 \times 0.76/1.64 = 0.00463$, standard deviation 0.068. As $s \to 0$ the variance tends to $s^2/2$, that is to zero: a constant offset cannot imitate a slope, and $2 = \sum(x_i - \bar x)^2$ is what a fit with a free intercept would give.

(c) $\Sigma = \tau^2\mathbf x\mathbf x^\top + s^2I$, so $\mathbf x^\top\Sigma^{-1}\mathbf x = s^{-2}\big(14 - 196\tau^2/(s^2 + 14\tau^2)\big) = 14/(s^2 + 14\tau^2)$. Variance $\tau^2 + s^2/14 = 0.2507$, standard deviation 0.501, and 0.5 in the limit: the posterior of $\theta$ is the prior of $c$.

(d) $\Sigma = (\tau^2 + s^2)I$. Variance $(\tau^2 + s^2)/14 = 0.01857$, standard deviation 0.136; in the limit $\tau/\sqrt{14} = 0.134$.

(e) Whether the shapes that the discrepancy prior allows include the pattern that a change of the parameter produces in the data: not at all in (b), entirely in (c), as one direction among three in (d).

## P4

(a) $a$ fixes $L_\text{out} = 154.29$ whatever the band depth. The observed ratio is $\rho = (0.4 \times 0.403 \times 1200/\pi + 1.5)/154.29 = 0.40880$. The simulator explains it with $F' = L_\text{out}(\rho - 0.400)/0.600 = 2.264$ and $r' = \pi(L_\text{out} - F')/E_\text{out} = 0.3980$. The first-order prediction is $\delta d\,(L_\text{out} - F)/(1 - d) = 0.003 \times 152.79/0.6 = 0.764$, and here it is exact, because $\rho$ is linear in the true band depth and $F'$ is linear in $\rho$.

(b) Floor: $254.6 \times 0.00294 = 0.749$. One block: $\sqrt{0.128^2 + 0.030^2 + 0.749^2} = 0.760$. A hundred blocks: $\sqrt{0.0128^2 + 0.030^2 + 0.749^2} = 0.750$.

(c) The floor is proportional to the tolerance: $20 \times 0.15/0.749 = 4.0$ pm.

(d) $254.6 \times 0.4 \times 0.00035 = 0.036$; with the 0.131 of the block, 0.136.

(e) $L_\text{in} = r\,d\,t_r\,E_\text{out}/\pi + F\,t_F$ and $L_\text{out} = r\,E_\text{out}/\pi + F$. The retrieval with the measured depth $d\,t_r$ returns $(L_\text{in} - d\,t_rL_\text{out})/(1 - d\,t_r) = F\,(t_F - d\,t_r)/(1 - d\,t_r) = 0.980\,F$: a bias of $-0.030$. The reflected light is anchored exactly; the loss of 1.2 % of the fluorescence on the path is not, and it is amplified by $1/(1 - d\,t_r)$. A reference with $F = 0$ cannot show an error that is proportional to $F$. A target of known non-zero fluorescence, or the same target from two heights, would.

## P5

(a) $-\mathbb E\log q = \mathbb E\big[(\theta - \alpha x - \beta)^2\big]/2s^2 + \log s + \text{const}$. For any $s$ the first term is smallest for the best linear predictor of $\theta$ from $x$: $\alpha = \mathrm{Cov}(\theta, x)/\mathbb V[x] = 1/(1 + \sigma^2) = 0.990$, $\beta = 0$. Then $s^2$ equals the remaining mean squared error, $1 - 1/(1 + \sigma^2) = \sigma^2/(1 + \sigma^2)$, $s = 0.0995$. This is the normal–normal posterior of Week 1.9.

(b) Posterior mean minus truth: $\alpha(\theta + c + \sigma\epsilon) - \theta = -(1 - \alpha)\theta + \alpha c + \alpha\sigma\epsilon$. Over prior and noise its mean is $\alpha c$ and its variance $(1 - \alpha)^2 + \alpha^2\sigma^2 = s^2$. So $z \sim \mathcal N(\alpha c/s, 1) = \mathcal N(2.99, 1)$, and the 90 % interval covers with probability $\Phi(1.645 - 2.985) - \Phi(-1.645 - 2.985) = 0.090$.

(c) Uniform ranks, to any number of replicates. SBC draws its data from the simulator, in which $c = 0$, and for those data $q$ is the exact posterior. The offset exists only in the instrument, and the instrument takes no part in the test.

(d) $\mathcal N(24.75, 0.0995^2)$, stated with the same confidence as everywhere else. The prior predictive of $x$ is $\mathcal N(0, 1.01)$; the observation is 24.9 of its standard deviations out. That check comes before any posterior. Here the family is linear and extrapolates as the formula does; a flow trained on simulations gives no such assurance.

## P6

(a) The interval is $\mu \pm z_c\,s\,\sigma$ and $\theta^\ast \sim \mathcal N(\mu, \sigma^2)$, so the coverage is $2\Phi(s\,z_c) - 1$. With $z_{0.5} = 0.6745$: 0.823 for $s = 2$ (hump), 0.562 for $s = 1.15$ (shallow hump), 0.411 for $s = 0.8$ (U).

(b) $\Phi(1.645 - 0.5) - \Phi(-1.645 - 0.5) = 0.858$. The draws sit too high, $\theta^\ast$ lies below most of them, and the ranks pile up at the low end: a slope.

(c) The share moves by $2\Phi(0.6745 \times 1.05) - 1 - 0.5 = 0.0212$. Three standard errors: $1.5/\sqrt N = 0.0212$, $N \approx 5000$.

(d) A U. In the limit where all $L$ draws coincide the rank is 0 or $L$; with strong positive correlation the draws behave like a few, and $\theta^\ast$ falls outside their range too often. The posterior is right and the sample is not the independent sample the theorem assumes. Thin the chain until its draws are nearly independent.

---

## C1

Importance sampling with the prior as proposal (Week 1.13): $w = A\,\pi(\theta)$ on the box of area $A = 1$, $\mathbb E_q[w] = 1$ and $\mathbb E_q[w^2] = A\int\pi^2 = A/(4\pi\sqrt{\lvert\Sigma\rvert})$. With $\sqrt{\lvert\Sigma\rvert} = 0.131 \times 0.0080 \times \sqrt{1 - 0.19^2} = 0.00103$, $N_\text{eff}/N = 4\pi \times 0.00103 = 0.0129$: the 300 000 simulations are worth 3 880 posterior draws. ABC kept 210, a factor of 18 fewer, and those carry the tolerance's extra width. Not being able to evaluate the likelihood has a price, and it grows with the number of summaries.

## C2

It passes exactly: an exact posterior has uniform ranks whatever the prior's weight, because SBC draws the gain from the prior (the first meaning of coverage in Week 1.9). For this camera, two prior standard deviations from the prior mean, the 95 % interval covers 80 % of the time (the second meaning). The two statements do not conflict. SBC is an average over cameras that the prior describes; it is silent about one camera that the prior describes badly.

## C3

$1 - 0.95^{10} = 0.40$. Bonferroni (Week 1.4): test each at $0.05/10 = 0.005$. The tests are not independent: all rows rank the same thousand pairs $(\theta^\ast, x^\ast)$, and two algorithms that are both close to the exact posterior give nearly the same rank to each pair, so their histograms share their chance fluctuations. A single low p-value in a table of this kind is weak evidence; a repeat with fresh replicates settles it.
