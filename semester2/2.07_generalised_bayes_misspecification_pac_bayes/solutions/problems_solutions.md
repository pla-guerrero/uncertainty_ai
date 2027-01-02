# Solutions — Week 2.7

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The optimality, the coherence across batches of data and a well-defined target $\theta^\ast$ are kept. Three things are given up. First, the meaning of the numbers: with a likelihood and $\eta = 1$ the posterior is the conditional distribution of $\theta$ given the data under a joint model, and its probabilities inherit that model's guarantees, such as exact coverage on average over the prior (Week 1.9). A Gibbs posterior is a weighting by fit and prior, and each probability it states needs its own calibration (section 4). Second, the evidence: $Z_\eta$ is not the probability of anything, it changes with the unit of the loss, and it cannot be used to compare models. Third, the default: $\eta$ must be chosen and the choice defended, and with a loss that is not a likelihood there is no predictive distribution to average. Against this stands one observation: if the model is wrong, the first of these was already lost, since the guarantees of the Bayes posterior hold under the model's own joint distribution only.

**Section 4.** Simulating the truth requires a simulator that contains the path: the right model is on the table. Whoever has it knows the bias and should correct for it, which gives an interval of half-width 0.03 where the tempered one has 0.4. Beyond that, the calibrated $\eta$ is a property of the simulated configuration. The bias is proportional to the reflected radiance and to the height, so it changes with the crop and the terrain; and the $\eta$ that covers it falls as $1/n$, so it changes with the number of frames. Used on a real flight with other heights, it promises 95 % and delivers something else. The proposal treats a known systematic effect as if it were a random one; the rule of measurement is to correct for recognised systematic effects and to state the uncertainty of the correction.

---

## P1

(a) $62\,500 + 0.25 \times 694\,444 = 236\,111$; standard deviation $236\,111^{-1/2} = 0.00206$.

(b) $(62\,500 \times 0.400 + 173\,611 \times 0.4035)/236\,111 = 0.40257$.

(c) $0.0012/\sqrt{0.25} = 0.0024$: for a normal likelihood the learning rate is an inflation of the stated uncertainty by $1/\sqrt\eta$.

(d) $62\,500/236\,111 = 26.5\,\%$. Discounting the data hands weight to the prior, which is the better choice only if the prior deserves more trust than the panel.

(e) $1/\eta = 4$. Four nats of fit are needed to justify one nat of divergence from the prior.

## P2

(a) Let $g = d\rho/d\pi$. Since $d\rho_h/d\pi = e^h/Z > 0$, $\rho$ has density $d\rho/d\rho_h = g\,Z\,e^{-h}$ with respect to $\rho_h$. Therefore
$\mathrm{KL}(\rho\,\|\,\rho_h) = \mathbb E_\rho[\log g + \log Z - h] = \mathrm{KL}(\rho\,\|\,\pi) + \log Z - \mathbb E_\rho[h]$; the expectation splits because $\mathrm{KL}(\rho\,\|\,\pi)$ and $\mathbb E_\rho|h|$ are finite.

(b) Rearranged: $\mathbb E_\rho[h] - \mathrm{KL}(\rho\,\|\,\pi) = \log Z - \mathrm{KL}(\rho\,\|\,\rho_h) \le \log Z$, with equality only for $\rho = \rho_h$ (Gibbs' inequality). Assumptions: $\pi$ a probability distribution and $h$ bounded above make $0 < Z < \infty$, so that $\rho_h$ exists; $h$ bounded above also makes $|h|e^h$ bounded, so that $\rho_h$ has finite $\mathbb E|h|$ and finite divergence from the prior and is among the candidates. A $\rho$ with infinite divergence from $\pi$ gives $-\infty$ on the left (its $\mathbb E_\rho h$ cannot be $+\infty$, because $h$ is bounded above) and cannot attain the supremum.

(c) With $h = -\eta L_n$ (bounded above because the loss is bounded below): $\rho_\eta \propto \pi\,e^{-\eta L_n}$. Multiply the identity of (b) by $-1/\eta$: $J_\eta(\rho) = \mathbb E_\rho L_n + \mathrm{KL}(\rho\,\|\,\pi)/\eta = -\log Z_\eta/\eta + \mathrm{KL}(\rho\,\|\,\rho_\eta)/\eta$. The minimum is $-\log Z_\eta/\eta$, and the excess of any other $\rho$ is $\mathrm{KL}(\rho\,\|\,\rho_\eta)/\eta$.

(d) Weights $\tfrac12e^{-1} = 0.1839$ and $\tfrac12e^{-3} = 0.0249$, sum $Z = 0.2088$: $\rho_1 = (0.881, 0.119)$ and $\min J_1 = -\log 0.2088 = 1.566$. Point mass on the first: loss 1 plus $\mathrm{KL} = \log 2$: $1.693$. Prior: loss 2, no divergence: $2.000$. Excess of the point mass: $1.693 - 1.566 = 0.127 = -\log 0.881$, which is its divergence from $\rho_1$.

(e) After the first data set the posterior is $\propto \pi e^{-\eta L'}$. Used as prior for the second: $\propto \pi e^{-\eta L'}e^{-\eta L''} = \pi e^{-\eta(L' + L'')}$, the posterior of the pooled data. Additive losses and a multiplicative update are what make the order and the grouping of the data irrelevant.

## P3

(a) The exponent is $-\eta\sum_i(f_i - F)^2/2s^2 = -\eta n(F - \bar f)^2/2s^2 + \text{const}$: the tempered posterior is $\mathcal N\big(\bar f, s^2/(\eta n)\big)$, with half-width $w = zs/\sqrt{\eta n}$. The mean of the frames is $\mathcal N(F^\ast, \sigma^2/n)$. The interval contains $F^\ast$ when $|\bar f - F^\ast| \le w$, that is when $|Z| \le w\sqrt n/\sigma = z\,(s/\sigma)/\sqrt\eta = z\sqrt{\eta^\ast/\eta}$.

(b) $\eta^\ast = 0.01/0.021025 = 0.476$. Coverage at $\eta = 1$: $2\Phi(1.352) - 1 = 82.4\,\%$. At $\eta^\ast$: 95 %. At 0.25: $2\Phi(2.703) - 1 = 99.3\,\%$.

(c) With $b = 0.365$ the distance of the target from $F^\ast$, the interval contains $F$ when $b - w \le \bar f - F^\ast \le b + w$:
$$\text{coverage} = \Phi\Big(\frac{b + w}{\sigma/\sqrt n}\Big) - \Phi\Big(\frac{b - w}{\sigma/\sqrt n}\Big), \qquad w = \frac{zs}{\sqrt{\eta n}} .$$
The bias is $0.365\sqrt n/0.145 = 8.0$, 15.9 and 31.8 standard deviations of the mean. At $\eta = 1$ the coverage is zero to many decimal places.

(d) The first term is 1 for any $w$ near $b$, so 95 % needs $(b - w)/(\sigma/\sqrt n) = -1.645$: $w = b + 1.645\,\sigma/\sqrt n$. For $n = 40$: $w = 0.365 + 1.645 \times 0.0229 = 0.403$ and $\eta n = (0.196/0.403)^2 = 0.237$, so $\eta = 0.0059$. For $n \to \infty$: $\eta n \to (0.196/0.365)^2 = 0.288$. The flight is worth less than a third of a frame, however long it is.

(e) $1.135 \pm 0.403$: from 0.73 to 1.54. It contains 1.5, barely, and it also contains 0.8. The repaired model gives $\pm 1.96 \times 0.106/\sqrt{40} = \pm 0.033$ around the right value. The tempered interval is twelve times wider, and most of its width lies on the side away from the truth: an interval can be made to cover by widening it, but only a correction puts it in the right place.

## P4

(a) $R(\theta) = \mathbb E|Y - \theta|$ has derivative $P(Y < \theta) - P(Y > \theta) = 2G(\theta) - 1$ with $G$ the distribution function: zero at the **median**, $\theta^\ast = m$. The second derivative is $A = 2g(m)$ with $g$ the density. The score is $-\mathrm{sign}(Y - \theta^\ast)$, which is $\pm 1$ with equal probability: $B = 1$.

(b) $\eta^\ast = A/B = 2g(m)$. For normal frames $g(m) = 1/(\sigma\sqrt{2\pi})$, so $\eta^\ast = 0.798/\sigma = 5.50$. Its unit is one over the unit of $y$: the learning rate converts loss into nats, and the loss here is a radiance.

(c) Variance $1/(\eta^\ast nA) = B/(nA^2) = \pi\sigma^2/(2n)$: standard deviation $1.2533 \times 0.145/\sqrt{40} = 0.0287$, against $0.145/\sqrt{40} = 0.0229$ for the mean. The median uses $2/\pi = 64\,\%$ of the information when the frames are normal. That is the premium for an estimate that a few spoilt frames cannot move.

(d) At $\eta = 1$ the standard deviation is $1/\sqrt{nA} = 0.0674$, too wide by $\sqrt{\eta^\ast} = 2.35$. In a unit a thousand times smaller the loss is a thousand times larger, $A$ becomes $0.0055$, and the $\eta = 1$ posterior has standard deviation 2.13 in the new unit, 0.0021 in the old: too narrow by a factor of 13.5. "$\eta = 1$" has no meaning for a loss with a unit. The learning rate has to be calibrated, here to $\eta^\ast = 2g(m)$ with the density at the median estimated from the data.

## P5

(a) $U_i = R(\theta) - \ell(\theta, y_i)$ are independent, have mean zero and lie in $[R - 1, R]$, an interval of length 1. Hoeffding's lemma: $\mathbb E\,e^{tU_i} \le e^{t^2/8}$. Since $\lambda(R - r_n) = (\lambda/n)\sum_iU_i$, independence gives $\mathbb E\,e^{\lambda(R - r_n)} = \prod_i\mathbb E\,e^{(\lambda/n)U_i} \le e^{n(\lambda/n)^2/8} = e^{\lambda^2/(8n)}$. Then: integrate over the prior and exchange the integrals (needs a prior that does not depend on the sample, and a non-negative integrand); replace the integral over the prior by the supremum over $\rho$ (Donsker–Varadhan; needs $\pi$ a probability distribution and a bounded exponent); Markov's inequality (needs $\lambda$ and $\delta$ fixed, and turns the bound on an expectation into a statement with probability $1 - \delta$).

(b) $\mathrm{KL} = \log K$, so $R(\hat\theta) \le r_n(\hat\theta) + \lambda/(8n) + \log(K/\delta)/\lambda$. Minimising, $\lambda = \sqrt{8n\log(K/\delta)}$ and the excess is $\sqrt{\log(K/\delta)/(2n)}$. The minimisation is legitimate because $\log K$ does not depend on the sample: this $\lambda$ can be fixed in advance. Numbers: $\log(151/0.05) = 8.01$, excess $\sqrt{8.01/2000} = 0.063$. It is the union bound over 151 uses of Hoeffding's inequality.

(c) $\lambda = 253$. Catoni with $\delta/5$: $0.1204 + 253/8000 + (2.67 + \log 100)/253 = 0.1204 + 0.0316 + 0.0288 = 0.181$. McAllester: $0.1204 + \sqrt{(2.67 + 7.14)/2000} = 0.1204 + 0.0700 = 0.190$. The true risk was 0.127.

(d) The supremum over $\rho$ is taken inside the random variable to which Markov's inequality is applied, so the statement holds for all $\rho$ at once and any data-dependent choice is covered. $\lambda$ enters before that step, through Hoeffding's lemma, and the inequality is proved for one $\lambda$. A $\lambda$ chosen after the fact needs a bound that holds for all candidates at once: a grid of $M$ values with $\delta/M$ each, at a price of $\log M/\lambda$.

(e) The loss there is the log loss of a normal model, which is unbounded. More fundamentally, the bound controls the risk of predicting new observations from the same distribution as the sample, and the frames of the sample all carry the same bias. A guarantee for the next biased frame is not a statement about $F$. (Third: it is a bound on a loss and not on the coverage of an interval.)

## P6

(a) $f \mid \text{data} \sim \mathcal N\big(\bar f,\ v\big)$, $v = s^2 + s^2/(\eta n)$: the noise of the model plus the variance of the tempered posterior. A new frame and $\bar f$ are independent with common mean, so $\mathbb E(f - \bar f)^2 = \sigma^2(1 + 1/n)$. Expected score: $\tfrac12\log(2\pi v) + \sigma^2(1 + 1/n)/(2v)$. Its derivative with respect to $v$ vanishes at $v = \sigma^2(1 + 1/n)$. Hence $1 + 1/(\eta n) = R_\sigma(1 + 1/n)$, $\ \eta n = 1/\big(R_\sigma - 1 + R_\sigma/n\big)$, $\ \eta = 1/\big(n(R_\sigma - 1) + R_\sigma\big)$.

(b) $R_\sigma = 2.1025$: $\eta_\text{pred} = 1/(44.1 + 2.1) = 0.0216$. Half-widths: $0.196/\sqrt{0.0216 \times 40} = 0.211$ at $\eta_\text{pred}$, and $0.196/\sqrt{0.476 \times 40} = 0.045$ at $\eta^\ast$. The first is 4.7 times the second.

(c) $\mathbb E(f - \bar f)^2 = 0.021025 \times 1.025 = 0.02155$. At $\eta = 1$: $v = 0.01025$, score $\tfrac12\log(2\pi \times 0.01025) + 0.02155/0.0205 = -0.320$. At $\eta^\ast$: $v = 0.010526$, score $-0.334$. At $\eta_\text{pred}$: $v = 0.02155$, score $\tfrac12\log(2\pi e \times 0.02155) = -0.500$. (The densities exceed 1, so the scores are negative; smaller is better. The lab reports the log density, with the opposite sign.)

(d) For $R_\sigma < 1$ the optimum lies above 1, and once $n > R_\sigma/(1 - R_\sigma)$ the formula turns negative: there is no finite optimum. The model's noise term alone is then wider than the scatter of a new frame about the mean, and $\eta$ can only add to the predictive variance, so the best choice is $\eta \to \infty$ and the forecast remains too wide. Together, (b) and (c): the learning rate that gives the parameter an honest interval leaves the forecast almost as overconfident as plain Bayes, and the one that repairs the forecast makes the parameter's interval 4.7 times too wide; a learning rate answers one question, and the question has to be named.

---

## C1

$\delta F = -\big(G\kappa_r + F\kappa_F/(1 - d)\big)h = -(0.00815 + 0.00100) \times 40 = -0.366$, a quarter of $F$ (the teaching model, without linearising, gives $-0.365$). Heights uniform over 40 m have standard deviation $40/\sqrt{12} = 11.5$ m, so the path adds a scatter of $0.00915 \times 11.5 = 0.106$ to the retrievals, as much as the frame noise. A spread of $0.10\sqrt{12}/0.00915 = 38$ m equals it exactly. The scatter is visible in the data; the shift of $-0.366$ is not.

## C2

The expected excess score is the Kullback–Leibler divergence from the truth to the model. At $\theta = F^\ast$ only the variances differ: $\tfrac12(R_\sigma - 1 - \log R_\sigma) = \tfrac12(1.1025 - 0.743) = 0.180$ nats per frame. Moving $\theta$ to the true fluorescence adds $b^2/(2s^2) = 0.365^2/0.02 = 6.66$ nats per frame, 266 nats over 40 frames. The data prefer the wrong value by a likelihood factor of $e^{266}$: the posterior sits at $F^\ast$, and no prior of reasonable width will move it. The pseudo-true value is where the score is best, and a proper score rewards agreement with the data, which is not the same as agreement with the physical quantity when the data are biased.

## C3

Hoeffding: $2e^{-2n\varepsilon^2} \le 0.05$ gives $n \ge \log(40)/(2 \times 0.02^2) = 4611$. Normal approximation: $n = 1.96^2 \times 0.125 \times 0.875/0.02^2 = 1050$. Hoeffding's inequality knows only that the loss lies in $[0, 1]$ and must allow for a variance of $\tfrac14$; the actual variance is 0.109, and the tails of a binomial are thinner than the bound. Catoni's and McAllester's forms inherit the range-only behaviour through Hoeffding's lemma. The Maurer–Seeger form works with the binomial divergence $\mathrm{kl}$ and is tighter when the risk is small, which is why it led in the lab.
