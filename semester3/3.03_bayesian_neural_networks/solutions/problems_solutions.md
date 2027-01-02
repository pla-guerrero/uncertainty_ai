# Solutions — Week 3.3

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The entropy of a density measures its spread, and moving a density along the axis does not change its spread: for the Gaussian family $\mathbb H[q] = \sum_i\log s_i + \text{const}$, with no $\boldsymbol\mu$ in it. Its gradient with respect to the means is zero, and with respect to each width it is $1/s_i$, a number that needs no sampling. Without the entropy term the objective is $\mathbb E_q[U(\theta)]$, the average of the potential under $q$. An average is smallest when all the mass sits at the minimum: the optimiser drives every $s_i$ to zero and $\boldsymbol\mu$ to the mode. In the quadratic case this is visible directly: $\tfrac12\Lambda_{ii}s_i^2$ is minimal at $s_i = 0$. The result is ordinary training with weight decay. The term $-\log s_i$ is the only force that keeps $q$ open, and its balance with the curvature sets the width $1/\sqrt{\Lambda_{ii}}$. A coefficient $T$ in front of the entropy would give the approximation to the tempered posterior of section 8, with variances $T/\Lambda_{ii}$: the coefficient is fixed at 1 by the requirement that the target is the posterior.

**Section 6.** It answers the question of size, on average over inputs like those of the validation set: at this amount of data, $p = 0.1$ happens to give intervals of the right average width. That is objection 5, the tuning of the rate, and the tuning has been done by luck or by hand. It leaves the others untouched. (1) No contraction: with ten times the data the same rate gives nearly the same spread, and the coverage will be wrong again until the rate is retuned. (2) Shape: marginal coverage averages over inputs. Intervals that are too wide where the training data are dense and too narrow where they are sparse can average to 95 %. The test is coverage in bins of distance from the training data, or by scene type. (3) Shift: a validation set drawn like the training set says nothing about a flight over a canopy that was not simulated, which is where the between-data uncertainty was needed. He should also say what the interval is made of: if it contains a noise term, that term may carry the coverage, and the dropout part could be anything.

---

## P1

(a) $w = 0.5 + 0.1 \times 1.2 = 0.62$ and $g = 400 \times 0.62 - 320 = -72$. $\hat\nabla_\mu = -72 + 0.5 = -71.5$. $\hat\nabla_s = -72 \times 1.2 + 0.1 - 10 = -86.4 + 0.1 - 10 = -96.3$.

(b) $\rho = \log(e^{0.1} - 1) = -2.252$; $ds/d\rho = 1 - e^{-0.1} = 0.0952$; $\hat\nabla_\rho = -96.3 \times 0.0952 = -9.16$.

(c) $\Lambda = 401$. $\nabla_\mu\mathcal F = 401 \times 0.5 - 320 = -119.5$ and $\nabla_s\mathcal F = 401 \times 0.1 - 10 = 30.1$. The sample said $-96.3$: the wrong sign. At $s = 0.1$ the width is twice its optimum and should shrink, but one draw of $g\varepsilon$ scatters by more than the expected value. Single-sample gradients are unbiased and noisy; the optimiser averages them over steps.

(d) $\mu = 320/401 = 0.798$ and $s = 401^{-1/2} = 0.0499$. This is the exact posterior, $\mathcal N(0.798, 0.0499^2)$: with one weight there is no correlation to lose and the family contains the posterior.

## P2

(a) With $\theta = \boldsymbol\mu + \mathbf s \odot \boldsymbol\varepsilon$, $\mathcal F = \mathbb E_\varepsilon[\varphi]$ with $\varphi = \log q - \log p(\theta) - \log p(\mathcal D \mid \theta)$, and the expectation is over a distribution free of the parameters, so gradients pass inside. Term by term:

- *Likelihood.* It depends on $(\mu_i, s_i)$ only through $\theta_i$, with $\partial\theta_i/\partial\mu_i = 1$ and $\partial\theta_i/\partial s_i = \varepsilon_i$: contributions $g_i$ and $g_i\varepsilon_i$.
- *Prior.* $-\log p(\theta) = \sum_i\theta_i^2/2s_{0,i}^2 + \text{const}$: contributions $\theta_i/s_{0,i}^2$ and $\theta_i\varepsilon_i/s_{0,i}^2$, with expectations $\mu_i/s_{0,i}^2$ and $s_i/s_{0,i}^2$.
- *Entropy.* See (b): $0$ and $-1/s_i$.

Hence $\nabla_\mu\mathcal F = \mathbb E[\mathbf g] + \boldsymbol\mu/\mathbf s_0^2$ and $\nabla_s\mathcal F = \mathbb E[\mathbf g \odot \boldsymbol\varepsilon] + \mathbf s/\mathbf s_0^2 - 1/\mathbf s$. Finally $ds_i/d\rho_i = e^{\rho_i}/(1 + e^{\rho_i})$, so $\nabla_\rho\mathcal F = \nabla_s\mathcal F \odot (1 + e^{-\boldsymbol\rho})^{-1}$.

(b) $\log q = \sum_i\big[-\log s_i - (\theta_i - \mu_i)^2/2s_i^2\big] + \text{const}$. Through $\theta_i$: $\partial\log q/\partial\theta_i = -(\theta_i - \mu_i)/s_i^2 = -\varepsilon_i/s_i$. Explicitly: $\partial\log q/\partial\mu_i = +\varepsilon_i/s_i$ and $\partial\log q/\partial s_i = -1/s_i + (\theta_i - \mu_i)^2/s_i^3 = -1/s_i + \varepsilon_i^2/s_i$. Total for $\mu_i$: $-\varepsilon_i/s_i + \varepsilon_i/s_i = 0$. Total for $s_i$: $(-\varepsilon_i/s_i)\,\varepsilon_i - 1/s_i + \varepsilon_i^2/s_i = -1/s_i$. Both hold for every draw, not only on average.

(c) Set $\nabla_s\mathcal F = 0$. By Stein's lemma applied to $h = g_i$ as a function of $\theta_i$ (the other coordinates held at their drawn values, then averaged), $\mathbb E[g_i\varepsilon_i] = s_i\,\mathbb E_q[\partial g_i/\partial\theta_i] = s_i\,\mathbb E_q[\mathcal H_{ii}]$. So $s_i\,\mathbb E_q[\mathcal H_{ii}] + s_i/s_{0,i}^2 - 1/s_i = 0$, which is the claim. For a model that is linear in the weights $\mathcal H = \Phi^\top\Phi/\sigma^2$ is constant and the right-hand side is $\Lambda_{ii}$.

(d) $s_\alpha = 0.004844^{-1/2} = 14.4$ DN and $s_\beta = 54.001^{-1/2} = 0.136$: both 0.41 of the exact values, $\sqrt{1 - 0.912^2}$.

At $L = 105$ under $q$: $\sqrt{14.37^2 + 105^2 \times 0.1361^2} = \sqrt{206 + 204} = 20.3$ DN. Exactly: $V_{\alpha\beta} = -0.912 \times 35.1 \times 0.332 = -10.65$, and $\sqrt{1232 - 2236 + 1219} = 14.7$ DN. The factorised posterior is 1.38 times too wide where the data are.

At $L = 0$ the fitted signal is the offset: 14.4 DN under $q$ against 35.1 DN. It is 2.4 times too narrow away from the data. The cancellation between offset and gain, which makes the line certain at the centre of the levels and uncertain at the origin, is what the product family cannot represent.

## P3

(a) At $\mu = m$, $w = m + s\varepsilon$. Reparametrised: $\ell'(w) = \lambda s\varepsilon$, mean zero. Score function: $\ell\,\varepsilon/s = (c + a\varepsilon^2)\,\varepsilon/s$, an odd function of $\varepsilon$, mean zero. The true gradient is zero: $\mu = m$ minimises $\mathbb E_q\ell$.

(b) Reparametrised: $\lambda^2s^2$. Score function: $\mathbb E\big[(c + a\varepsilon^2)^2\varepsilon^2\big]/s^2 = (c^2 + 6ac + 15a^2)/s^2$.

(c) $a = 400 \times 0.0025/2 = 0.5$. Reparametrised: $400^2 \times 0.05^2 = 400$. Score function: $(400 + 60 + 3.75)/0.0025 = 185\,500$. The ratio is 464, and almost all of it is the term $c^2/s^2$: the value of the loss at its minimum, which carries no information about the gradient, multiplied by noise.

(d) With a baseline, $c$ is replaced by $c - b$. For $b = c$: $15a^2/s^2 = 1500$, a ratio of 3.75. In general the numerator is $(c - b)^2 + 6a(c - b) + 15a^2$, minimal at $c - b = -3a$, where it is $6a^2$: variance 600, ratio 1.5. The best baseline is $b = c + 3a$.

(e) Component $i$ of the score-function estimate is $(a\varepsilon_i^2 + aS - b')\,\varepsilon_i/s$ with $S = \sum_{j \ne i}\varepsilon_j^2$ and $b' = b - c$. Write $aS - b' = a(S - (D - 1)) - b''$ with $b'' = b' - a(D - 1)$. $S$ is independent of $\varepsilon_i$ and $S - (D - 1)$ has mean zero and variance $2(D - 1)$, so the cross term vanishes and

$$s^2\,\mathbb V = \mathbb E\big[(a\varepsilon_i^2 - b'')^2\varepsilon_i^2\big] + 2a^2(D - 1) = 15a^2 - 6ab'' + b''^2 + 2a^2(D - 1),$$

minimal at $b'' = 3a$: $6a^2 + 2a^2(D - 1) = 2a^2(D + 2)$. The reparametrised variance is $\lambda^2s^2 = 4a^2/s^2$. Ratio: $(D + 2)/2$. For the 61 weights of the lab, 31.5; for a network with a million weights, half a million. The fluctuation of the loss caused by all the other weights is noise for weight $i$, and no constant baseline removes it. The reparametrised estimate does not see it, because it differentiates with respect to weight $i$.

## P4

(a) $\mathbb V_{k+1} = (1 - \epsilon\lambda/2)^2\,\mathbb V_k + \epsilon$. Fixed point: $\mathbb V_\infty = \epsilon/\big[1 - (1 - \epsilon\lambda/2)^2\big] = 1/\big[\lambda(1 - \epsilon\lambda/4)\big]$. Since the recursion is linear, $\mathbb V_k = \mathbb V_\infty\big(1 - (1 - \epsilon\lambda/2)^{2k}\big)$.

(b) Stiffest: $\epsilon\lambda = 2$, so $\mathbb V_\infty = 2/\lambda$, twice the posterior variance. Softest: $\epsilon\lambda = 0.0005$, and $(1 - 0.00025)^{4000} = e^{-1.000} = 0.368$: it has reached 0.63 of its variance. The time constant $1/\epsilon\lambda_\text{min}$ is 2000 steps, half the condition number.

(c) $1/(1 - \epsilon\lambda_\text{max}/4) = 1.05$ gives $\epsilon\lambda_\text{max} = 0.190$, $\epsilon = 1.19 \times 10^{-5}$. The softest direction needs $(1 - \epsilon\lambda_\text{min}/2)^{2k} = 0.05$, that is $k = \log 20/\epsilon\lambda_\text{min} = 3.0/(4.76 \times 10^{-5}) = 62\,900$ steps. Accuracy at the stiff end was bought with a run ten times longer.

(d) $U = \sum_n(w - y_n)^2/2\sigma^2$, with gradient $\sum_n(w - y_n)/\sigma^2$ and curvature $\lambda = N/\sigma^2$. The estimate is $(N/B)\sum_{b=1}^B(w - y_{n_b})/\sigma^2$. One draw has variance $\mathbb V_n[y_n]/\sigma^4 \approx 1/\sigma^2$ over the data, so the estimate has variance $c = (N/B)^2\,B/\sigma^2 = N^2/B\sigma^2 = \lambda N/B$. The recursion gains the term $\epsilon^2c/4$:

$$\mathbb V_\infty = \frac{1 + \epsilon c/4}{\lambda(1 - \epsilon\lambda/4)} = \frac1\lambda\,\frac{1 + \epsilon\lambda N/4B}{1 - \epsilon\lambda/4} .$$

With $\epsilon\lambda = 0.190$ and $N/B = 4$: $1.190 \times 1.05 = 1.25$. The minibatch noise costs about four times as much as the discretisation (19 % against 5 %). To keep it at 1 % with $N/B = 100$ needs $\epsilon\lambda = 4 \times 10^{-4}$, and a correspondingly long run.

## P5

(a) The unit is on with probability $1 - p$: $\mathbb E_z(y - zwx)^2 = (1 - p)(y - wx)^2 + p\,y^2$. The second term does not contain $w$, so the minimiser is the least-squares estimate $\hat w = \sum x_ny_n/\sum x_n^2$. Mean prediction: $(1 - p)\,\hat wx$, shrunk towards zero. Variance under masks: $p(1 - p)\,\hat w^2x^2$.

(b) Spread over mean: $\sqrt{p(1 - p)}/(1 - p) = \sqrt{p/(1 - p)}$: 0.33 for $p = 0.1$ and 1.00 for $p = 0.5$. It does not depend on $N$ at all. With a million observations MC dropout at $p = 0.1$ still reports a relative uncertainty of 33 %.

(c) The posterior variance of $w$ is $\sigma^2/\sum x_n^2 = 0.0025$ (standard deviation 0.05). Equal spread needs $p(1 - p) = 0.0025/0.64 = 0.0039$, so $p = 0.0039$. With ten times the data $\sum x_n^2 = 40$ and $p = 0.00039$. The rate has to fall like $1/N$.

(d) Any one of: its shape along $x$ follows the activity of the units, not the density of the data (with several features the spread is $p(1 - p)\sum_jw_j^2\phi_j(x)^2$); it is a two-point distribution here, and in general not the conditional distribution of anything given the data; it carries no correlations between weights of the kind that made the line certain at the centre of the levels; the mean prediction is biased by the factor $1 - p$.

## P6

(a) $V_a = (1/\tau_a^2 + 1/\sigma^2)^{-1}$, $m = V_a\bar y/\sigma^2$. Tempered: $\propto\exp\big(-(\theta - m)^2/2TV_a\big)$, that is $\mathcal N(m, TV_a)$.

(b) $\theta - m = (1 - V_a/\sigma^2)\,\theta - (V_a/\sigma^2)\,\bar e = (V_a/\tau_a^2)\,\theta - (V_a/\sigma^2)\,\bar e$. The two terms are independent: $E = V_a^2\big[\tau_0^2/\tau_a^4 + 1/K\sigma^2\big]$.

(c) The error $\theta - m$ is normal with mean zero and variance $E$. The expected logarithmic score of $\mathcal N(m, v')$ is $\tfrac12\log 2\pi v' + E/2v'$, minimal at $v' = E$, so $T^\ast V_a = E$. For $\tau_a = \tau_0$ and $K = 1$: $E = V_a^2(1/\tau_0^2 + 1/\sigma^2) = V_a$ and $T^\ast = 1$.

(d) Case 1: $V_a = 0.5$, $E = 0.25 \times (1 + 0.25) = 0.3125$, $T^\ast = 0.625$. As $\sigma \to 0$ the prior drops out, $V_a \to \sigma^2$, $E \to \sigma^2/K$ and $T^\ast \to 1/K = 0.25$. Case 2: $V_a = 0.9$, $E = 0.81 \times (1/81 + 1) = 0.82$, $T^\ast = 0.91$. As $\sigma \to \infty$ the data drop out, $V_a \to \tau_a^2$, $E \to \tau_0^2$ and $T^\ast \to \tau_0^2/\tau_a^2 = 1/9$.

(e) A bias. Tempering rescales the covariance around the same mean; if the model's mean function is wrong (a curved response fitted by a line, Week 1.9), no $T$ moves the centre. Nor can one temperature repair a width that is wrong in different directions by different factors (here: at the data and away from it).

---

## C1

(a) The scores are $\log s + (y - m)^2/2s^2$ plus a constant. The narrow forecast is better when $\tfrac12(y - m)^2(1/0.22^2 - 1/0.36^2) < \log(0.36/0.22)$, that is $(y - m)^2 < 2 \times 0.4925/12.94 = 0.0761$: $|y - m| < 0.276$, about three quarters of the wide forecast's standard deviation.

(b) $\mathrm{KL}\big(\mathcal N(0, 0.36^2)\,\|\,\mathcal N(0, 0.22^2)\big) = \log(0.22/0.36) + 0.36^2/(2 \times 0.22^2) - \tfrac12 = -0.492 + 1.339 - 0.5 = 0.35$ nats per observation.

(c) Replace $(y - m)^2$ by $0.13^2$: the difference narrow minus wide is $-0.4925 + \tfrac12 \times 0.0169 \times 12.94 = -0.38$. The narrow forecast is better by 0.38 nats. This is the situation of the lab in the gap (0.36 and 0.22 are the predictive standard deviations of the reference and of Bayes by Backprop there, noise included): on a truth that stays close to the mean the narrow band wins, and (b) is what it would lose on truths that the wide band describes.

## C2

The estimate scatters with $\sigma/\sqrt N$ and the half-width is $1.96\,\sigma/\sqrt{40}$, so the coverage is $2\Phi\big(1.96\sqrt{N/40}\big) - 1$: 67 % at $N = 10$, 95 % at $N = 40$, 100.0 % at $N = 400$. At $N = 400$ the interval is $\sqrt{10} = 3.2$ times wider than necessary: it is valid and uninformative. Coverage alone cannot detect that; sharpness can (Week 1.11). It is the signature of a spread that does not contract: right at the sample size where it was tuned, too narrow below it and too wide above.

## C3

(a) The product family takes conditional variances (Week 1.14). Each input is correlated with one partner only, so its conditional variance is $1 - \rho^2 = 0.0975$ of the marginal: each standard uncertainty is multiplied by 0.312, that is 3.2 times too small.

(b) The approximation treats the inputs as independent with 0.312 of their standard uncertainty: $u(F) = 1.03 \times 0.312 = 0.32$, against the correct 0.23. It is 40 % too large.

(c) Mean of the two relative errors: under the approximation $0.5\,\% \times 0.312/\sqrt2 = 0.110\,\%$; correctly $0.5\,\% \times \sqrt{(1 + 0.95)/2} = 0.494\,\%$. It is 4.5 times too small.

$F$ is a differential-mode quantity (Week 1.6): the common part of the errors cancels in it, and the correct distribution knows that through the correlation. Without the correlation the approximation cannot cancel anything; it makes every input narrow, and still ends up too wide. The mean radiance is a common-mode quantity, where correlated errors add; the narrow independent inputs average down and the result is far too small. These are the stiff and the soft direction of Result 2: too wide for what the correlations determine well, too narrow for what they leave open.
