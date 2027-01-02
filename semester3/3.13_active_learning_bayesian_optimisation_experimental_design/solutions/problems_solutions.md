# Solutions — Week 3.13

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Result 1 says what BALD computes: the expected information about the whole function $f$. It does that correctly. The score in the table is another quantity, the squared error of $f$ averaged over a target. One nat multiplies a standard deviation by $1/e$ wherever it is gained. At a quiet input the same nat removes a small absolute error, at an input in the band a large one. Random sampling spreads its runs over the target and so, without knowing it, is closer to the utility that is scored. Information remains a good utility if it is information about the right thing: about a scalar target with quadratic loss it ranks designs exactly as the variance does (section 5).

**Section 8.** The posterior conditions on the inputs. It uses each point through its likelihood $p(y_i \mid x_i, \theta)$, which is the same however $x_i$ was chosen, as long as the choice depended only on data that are also conditioned on. What it assumes is the model. The validation error is an average over inputs; it uses the points as a sample from the target distribution, and that is exactly what the choice destroyed. What it would need is exchangeability, and no model. The two uses fail under opposite circumstances, which is why a random hold-out is the natural check on a model trained on chosen points.

---

## P1

(a) a: $0.693 - 0.693 = 0$. b: averaged probability 0.5, $0.693 - 0.325 = 0.368$. c: averaged probability 0.97, $0.135 - \tfrac12(0.056 + 0.199) = 0.135 - 0.127 = 0.007$ (0.0075 without rounding in between).

(b) Before: $\ln 2 = 0.693$. After the label 1: probabilities 0.9 and 0.1, entropy 0.325. After the label 0: 0.1 and 0.9, entropy 0.325. Expected reduction $0.693 - 0.325 = 0.368$, as in (a).

(c) Predictive entropy: a and b tie at the maximum, c last. BALD: b, then c, then a. Pixel a is as uncertain as a label can be and teaches nothing about $\theta$.

## P2

(a) With everything conditional on $\mathcal D$ and $x$:

$$H[\theta] - \mathbb E_yH[\theta \mid y] = \mathbb E_{y,\theta}\ln\frac{p(\theta \mid y)}{p(\theta)} = \mathbb E_{y,\theta}\ln\frac{p(y \mid \theta)}{p(y)} = H[y] - \mathbb E_\theta H[y \mid \theta] .$$

First step: both entropies as expectations over the joint distribution; $\ln p(\theta)$ does not contain $y$, so averaging it over $y$ as well changes nothing. Second step: Bayes' rule. Third step: split the logarithm. That choosing $x$ is uninformative is used when the prior term is written as $p(\theta \mid \mathcal D)$ and not $p(\theta \mid \mathcal D, x)$: the first entropy must not depend on the candidate.

(b) $H[y] = \tfrac12\ln 2\pi e(v + \sigma^2)$ and $H[y \mid f] = \tfrac12\ln 2\pi e\sigma^2$ for every $f$: $\mathrm{BALD} = \tfrac12\ln(1 + v/\sigma^2)$.

(c) If $\sigma^2$ is the same for all candidates: then BALD is an increasing function of $v$. It is the ratio that counts otherwise. With $(\sqrt v, \sigma) = (0.010, 0.002)$ BALD is 1.63, with $(0.030, 0.025)$ it is 0.45, although the second variance is nine times larger.

## P3

(a) $f = \mu + su$, $z = (y_\text{best} - \mu)/s$: $\mathrm{EI} = s\int_{-\infty}^z(z - u)\phi(u)\,du = s\big[z\,\Phi(z) + \phi(z)\big] = (y_\text{best} - \mu)\Phi(z) + s\,\phi(z)$.

(b) A: $z = -2$, $\mathrm{EI} = -0.1 \times 0.0228 + 0.05 \times 0.0540 = 0.00042$. B: $z = -0.8$, $\mathrm{EI} = -0.4 \times 0.2119 + 0.5 \times 0.2897 = 0.0601$. B is evaluated, although its mean is worse by 0.3: it is the only one of the two with a real chance of a large improvement.

(c) $\mathrm{EI} \to (y_\text{best} - \mu)_+$. At an evaluated point without noise $s = 0$ and $\mu \ge y_\text{best}$, so EI is zero: it is never evaluated twice. With noise that property would be a fault.

## P4

(a) $\lambda^2 = 1/0.636^2 = 2.47$. One frame: $\tfrac12\ln 3.47 = 0.622$ nat or 0.90 bit. Six frames: $\lambda^2 = 14.8$, $\tfrac12\ln 15.8 = 1.381$ nat or 1.99 bit.

(b) $\frac{d}{d\ln n}\tfrac12\ln(1 + n\lambda^2) = \tfrac12\frac{n\lambda^2}{1 + n\lambda^2} = \tfrac12d_s$. At six frames $d_s = 0.937$, so the gain is about $\tfrac12 \times 0.937 \times 0.693 = 0.325$ nat. Exact: $\tfrac12\ln(30.7/15.8) = 0.331$.

(c) The Bayes estimate under quadratic loss is the posterior mean and its expected loss the posterior variance (Week 1.12). In the Gaussian case the posterior variance is $\mathbb V_\text{prior}e^{-2\,\mathrm{EIG}}$ for every outcome, so $\mathrm{EVSI} = \mathbb V_\text{prior}(1 - e^{-2\,\mathrm{EIG}})$. One pixel-frame: $1 - e^{-1.244} = 0.712$.

(d) The step that replaces $H[y_j \mid \theta, \mathbf y_A]$ by $H[y_j \mid \theta]$. With $\theta = F$ alone, the two images are not independent given $F$: both contain the reflectance. Knowing the continuum image removes most of the uncertainty of the in-band image at fixed $F$, so the subtracted entropy falls when $A$ grows and the increment can rise. With $\theta = (r, F)$ the step is valid, and the information about the pair is submodular.

## P5

(a) Calibrated on noisy points, the half-width is $1.645\,\sigma_n$: noisy inputs are covered with 0.90, quiet ones with $P(\lvert Z\rvert < 16.45) = 1$. Coverage 0.95. Calibrated on quiet points, $1.645\,\sigma_q$: quiet inputs 0.90, noisy ones $P(\lvert Z\rvert < 0.1645) = 0.131$. Coverage 0.515.

(b) Total variance prefers noisy inputs, BALD quiet ones with $v \gg \sigma^2$. Over-coverage cannot exceed the 10 % that are available; under-coverage can be much larger, as (a) shows. A conservative error wastes interval length, the other one makes a false statement. In the lab the second did not occur, and it cannot be excluded in advance.

(c) The score $\lvert r\rvert/\sigma(x)$ has the distribution of $\lvert Z\rvert$ at every $x$, so its quantile is the same for any set of inputs chosen by $x$, and the interval $\pm q\,\sigma(x)$ covers 90 % at each input. Required: the ratio of residual to stated standard deviation has the same distribution at every input. It may be wrong by a common factor, not by one that varies with $x$. And the choice may depend on inputs and on earlier outcomes, not on the outcomes of the calibration points themselves.

## P6

(a) $\hat p_M(y) = \frac1M\sum_mp(y \mid \theta'_m)$ has expectation $p(y)$. By Jensen $\mathbb E\ln\hat p_M(y) \le \ln p(y)$. The estimator is the average of $\ln p(y_n \mid \theta_n) - \ln\hat p_M(y_n)$, whose expectation is $\mathbb E\ln p(y \mid \theta) - \mathbb E\ln\hat p_M(y) \ge \mathbb E\ln p(y \mid \theta) - \mathbb E\ln p(y) = \mathrm{EIG}$.

(b) $M = \lambda^2/(2 \times 0.05)$: about 25 for one pixel-frame and about 2470 for a hundred.

(c) The error bar falls as $1/\sqrt N$ and is small with $N = 10^5$. The bias does not depend on $N$. At $M = 10$ the relative variance of the inner average is $247/10 \approx 25$, so the expansion is not valid, but the lab shows its scale: at $M = 16$ the estimate is 10.1 against a true 2.76. The budget belongs in $M$ until the bias is comparable with the error bar.

---

## C1

Nothing. The expected value of sample information is zero if no outcome changes the action (Week 1.12), however many nats the look carries about the depth. If the depth is used afterwards, to correct the lines in processing, then that is the decision, and the utility is the reduction of the loss of the reported $F$. Information as a utility is a stand-in for decisions that are not yet specified. When they are, use them.

## C2

$\lvert X^\top X\rvert = n\,S_{xx}$: $4 \times 4500 = 18\,000$ and $4 \times 8100 = 32\,400$. The information differs by $\tfrac12\ln(32\,400/18\,000) = 0.294$ nat in favour of design 2. The gain is known to $30/\sqrt{4500} = 0.447$ and $30/\sqrt{8100} = 0.333$ DN per unit. Design 2 is the better one if the response is a straight line, and it cannot show that it is not: with two levels every line fits. Design 1 pays 0.29 nat for a test of the assumption on which both calculations rest (Week 1.9, misspecification).

## C3

The expected minimum of ten independent $\mathcal N(0, 1)$ values is $-1.54$, so the best reported $\ln u(F)$ is too low by 0.154 on average, which corresponds to $u(F)$ being understated by 14 %. Nothing was found; the best of ten equal designs always looks better than it is. Remedy: evaluate the chosen design again with fresh noise and report that value, or report the posterior mean of a model that shrinks the ten results towards each other (Week 1.10).
