# Week 3.13 — Active learning, Bayesian optimisation, experimental design

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $x$ a candidate input or design, $y$ its outcome; $\mathcal D$ the data so far; $\theta$ the unknown of the model (weights, a function, a state); $H[\cdot]$ entropy, differential for continuous variables, in **nats**; $I(y; \theta)$ mutual information; $v(x) = \mathbb V[f(x) \mid \mathcal D]$ and $C(x, x')$ posterior variance and covariance of an emulator $f$; $\sigma^2(x)$ noise variance of a run; $y_\text{best}$ smallest value observed; $\phi$, $\Phi$ standard normal density and distribution function; EIG expected information gain; $K, S_a, S_\epsilon, \hat S, \lambda_i, d_s$ as in Week 2.4; $N$, $M$ numbers of outer and inner samples; $S$ number of posterior samples.

The radiative transfer is the synthetic oxygen band of `uqcourse.spectra`. Noise, drift and prior widths marked "assumed" are teaching values. No result here was obtained on real data.

## 1. The problem

Simulator runs, labels, filters and minutes of flight are limited. Every earlier week took the data as given and asked what follows. This week chooses the data. Each choice has three ingredients: a model that says what an outcome would teach, a **utility** that says what the teaching is worth, and an optimiser. An **acquisition function** is the expected utility of one more observation under the current posterior. Active learning, Bayesian optimisation and experimental design differ in the utility, not in the principle, and most disappointments come from using the utility of one for the purpose of another.

## 2. Result 1: BALD, in both of its forms

**Assumptions.** **A1** The model gives $p(y \mid x, \theta)$ and a posterior $p(\theta \mid \mathcal D)$. **A2** The choice of $x$ carries no information about $\theta$ beyond $\mathcal D$: $p(\theta \mid x, \mathcal D) = p(\theta \mid \mathcal D)$. **A3** The entropies below are finite.

**Claim.** The expected reduction of the entropy of $\theta$ by the outcome at $x$ is the mutual information of $y$ and $\theta$, and

$$\underbrace{H[\theta \mid \mathcal D] - \mathbb E_{y \mid x, \mathcal D}\,H[\theta \mid \mathcal D, x, y]}_{\text{parameter form}} = I(y; \theta \mid x, \mathcal D) = \underbrace{H[y \mid x, \mathcal D] - \mathbb E_{\theta \mid \mathcal D}\,H[y \mid x, \theta]}_{\text{predictive form (BALD)}} .$$

*Derivation.* All distributions are conditional on $\mathcal D$ and $x$. Start from the parameter form and write both entropies as expectations over the joint distribution $p(y, \theta) = p(\theta \mid y)\,p(y)$:

$$H[\theta] - \mathbb E_y H[\theta \mid y] = -\mathbb E_\theta \ln p(\theta) + \mathbb E_y\mathbb E_{\theta \mid y}\ln p(\theta \mid y) = \mathbb E_{y, \theta}\ln\frac{p(\theta \mid y)}{p(\theta)},$$

where A2 allows the same $p(\theta)$ for every $x$, and $\mathbb E_\theta\ln p(\theta) = \mathbb E_{y, \theta}\ln p(\theta)$ because the integrand does not contain $y$. By Bayes' rule $p(\theta \mid y)/p(\theta) = p(y \mid \theta)/p(y)$, so the same number is

$$\mathbb E_{y, \theta}\ln\frac{p(y \mid \theta)}{p(y)} = -\mathbb E_y\ln p(y) + \mathbb E_\theta\mathbb E_{y \mid \theta}\ln p(y \mid \theta) = H[y] - \mathbb E_\theta H[y \mid \theta] .$$

The middle expression, $\mathbb E\ln\big[p(y, \theta)/p(y)p(\theta)\big]$, is the definition of $I(y; \theta)$. $\qquad\blacksquare$

**Reading it.**

- The parameter form says what is wanted; the predictive form can be computed. It needs entropies of a label or a scalar, not of a million weights, and no retraining per candidate.
- It is the epistemic term of the entropy decomposition of Week 1.11: predictive entropy minus the entropy every parameter value agrees on. A pixel that all members call 50 % scores zero.
- $I \ge 0$, and it does not depend on how $\theta$ is parametrised. The separate differential entropies do.
- With $S$ posterior samples, $H$ of the averaged prediction is biased low, because entropy is concave. For a binary label the bias is about $-\mathbb V_\theta[p]/(2S\,\bar p(1 - \bar p))$. In the lab, a score of 0.294 nat is estimated as 0.241 on average from five samples.
- For a batch, the score is $I(y_1, \dots, y_b; \theta)$, which is at most the sum of the single scores when labels are independent given $\theta$. Taking the $b$ highest single scores can buy the same information $b$ times.

**Gaussian case.** For $y = f(x) + \varepsilon$, $f(x) \mid \mathcal D \sim \mathcal N(\mu, v)$, $\varepsilon \sim \mathcal N(0, \sigma^2(x))$, the entropies are $\tfrac12\ln 2\pi e(v + \sigma^2)$ and $\tfrac12\ln 2\pi e\sigma^2$:

$$\mathrm{BALD}(x) = \tfrac12\ln\Big(1 + \frac{v(x)}{\sigma^2(x)}\Big) .$$

**If the noise is constant**, BALD, $v$ and $v + \sigma^2$ are increasing functions of each other and choose the same point. "BALD against variance sampling" is a comparison only when the noise depends on the input or the likelihood is not Gaussian.

## 3. Result 2: the acquisition that matches an emulator's error

An emulator is judged by its squared error over the inputs where it will be used, a target set $\mathcal T$.

**Assumptions.** **V1** A Gaussian-process posterior with known kernel and noise. **V2** The utility of a run is the reduction of $\sum_{t \in \mathcal T}\mathbb V[f(t) \mid \cdot]$.

**Claim.** A run at $x$ reduces it by $\mathrm{IVR}(x) = \sum_{t \in \mathcal T} C(t, x)^2/\big(v(x) + \sigma^2(x)\big)$, whatever its outcome.

*Derivation.* Given $\mathcal D$, $(f(t), y)$ is jointly normal with covariance $C(t, x)$ and $\mathbb V[y] = v(x) + \sigma^2(x)$. The conditioning lemma of Week 2.1 gives $\mathbb V[f(t) \mid \mathcal D, y] = \mathbb V[f(t) \mid \mathcal D] - C(t, x)^2/(v(x) + \sigma^2(x))$, which does not contain $y$. Sum over $t$. $\qquad\blacksquare$

**Two candidates.** Quiet input: $\sqrt v = 0.010$, $\sigma = 0.002$. Noisy input: $\sqrt v = 0.030$, $\sigma = 0.025$. BALD: $\tfrac12\ln 26 = 1.63$ against $\tfrac12\ln 2.44 = 0.45$ nat, so the quiet one. Reduction of the variance at the point itself, $v^2/(v + \sigma^2)$: $0.96 \times 10^{-4}$ against $5.3 \times 10^{-4}$, so the noisy one. A nat is a fixed ratio of standard deviations wherever it is earned; a squared error is not.

**What the lab finds** (Monte Carlo simulator with noise near 0.002 on the continuum and 0.023 at the median input; 12 starting runs; 12 seeds; RMSE of the emulator, mean over seeds):

| Runs | random | total variance $v + \sigma^2$ | $v$ alone | BALD | IVR |
|---|---|---|---|---|---|
| 30 | 0.039 | 0.032 | 0.033 | 0.057 | 0.030 |
| 50 | 0.030 | 0.027 | 0.028 | 0.036 | 0.022 |
| 72 | 0.026 | 0.024 | 0.023 | 0.026 | 0.020 |

BALD is *worse than random* at 30 runs in every seed: 85 % of its first 18 choices are quiet inputs, which make up a fifth of the target. IVR reaches the error of 72 random runs after 38. The variance rules gain less (at 30 runs their gain is not resolved after a correction for twelve comparisons, Week 4.13), and at 72 runs total variance beats random in 8 of 12 seeds only. Results of this kind without the spread over seeds mean little.

> **Why?** BALD maximises information and loses to random choice. Explain why this contradicts neither Result 1 nor the use of information as a utility.

## 4. Result 3: expected improvement

To *minimise* an expensive function $f$, the emulator needs to be right only near the minimum. Suppose the value that counts at the end is the smallest one observed.

**Assumptions.** **B1** Evaluations are noise-free. **B2** $f(x) \mid \mathcal D \sim \mathcal N(\mu, s^2)$, $s > 0$. **B3** One more evaluation is planned, and the utility is the amount by which the best value improves, $(y_\text{best} - f(x))_+$.

**Claim.** With $z = (y_\text{best} - \mu)/s$,

$$\mathrm{EI}(x) = \mathbb E\big[(y_\text{best} - f(x))_+\big] = (y_\text{best} - \mu)\,\Phi(z) + s\,\phi(z), \qquad \frac{\partial\,\mathrm{EI}}{\partial\mu} = -\Phi(z), \quad \frac{\partial\,\mathrm{EI}}{\partial s} = \phi(z) .$$

*Derivation.* Write $f = \mu + su$ with $u \sim \mathcal N(0, 1)$. The improvement is $s(z - u)$ for $u < z$ and zero otherwise, so $\mathrm{EI} = s\int_{-\infty}^z (z - u)\,\phi(u)\,du = sz\,\Phi(z) - s\int_{-\infty}^z u\,\phi(u)\,du$. Since $\phi'(u) = -u\,\phi(u)$, the last integral is $-\phi(z)$, which gives $s\,[z\,\Phi(z) + \phi(z)]$. For the derivatives, $\frac{d}{dz}[z\Phi + \phi] = \Phi(z)$; with $\partial z/\partial\mu = -1/s$ and $\partial z/\partial s = -z/s$: $\partial_\mu = -\Phi(z)$ and $\partial_s = z\Phi + \phi - z\Phi = \phi(z)$. $\qquad\blacksquare$

- EI rises with a lower mean (exploitation) and with a larger uncertainty (exploration), and the exchange rate follows from the utility, not from a tuning constant.
- It is the value of information of Week 1.12 for the decision "which design do I keep", if only evaluated designs may be kept. It looks one step ahead; with many evaluations left it is a heuristic.
- Common alternatives: a confidence bound $\mu - \kappa s$, with $\kappa$ to be chosen; Thompson sampling, which minimises one draw from the posterior; entropy search, which takes the information about the location or value of the minimum.
- With noisy evaluations B1 fails: the smallest of many noisy values is biased low, and the incumbent has to be defined through the posterior mean or evaluated again (problem C3).

**In the lab**, $u(F)$ is minimised over centre and width of the in-band filter with an assumed spectral uncertainty of 0.02 nm. The best filter reaches 0.029; the course's default filter gives 0.75 under the same assumption, and 0.032 if the spectral uncertainty is set to zero. Designs within a factor of two of the optimum fill 0.8 % of the box. After 40 evaluations the median best value over ten repetitions is 0.033 for Bayesian optimisation and 0.106 for random search, and Bayesian optimisation is better in 8 of 10.

## 5. Result 4: expected information gain of a linear-Gaussian experiment

An experiment $x$ fixes $K$ and $S_\epsilon$ in $\mathbf y = K\mathbf x + \boldsymbol\epsilon$. Its utility is the information about the state.

**Assumptions.** O1–O3 of Week 2.4: linear, Gaussian prior $S_a$ and noise $S_\epsilon$, $K$ known.

**Claim.** (i) $\mathrm{EIG} = \tfrac12\ln\dfrac{\lvert S_a\rvert}{\lvert\hat S\rvert} = \tfrac12\ln\lvert I + S_\epsilon^{-1}KS_aK^\top\rvert = \tfrac12\sum_i\ln(1 + \lambda_i^2)$.
(ii) For a scalar target $\psi = \mathbf c^\top\mathbf x$: $I(\mathbf y; \psi) = \tfrac12\ln\dfrac{\mathbf c^\top S_a\mathbf c}{\mathbf c^\top\hat S\mathbf c}$.
(iii) If the experiment is repeated $n$ times, treated as a continuous variable, $\dfrac{d\,\mathrm{EIG}}{d\ln n} = \tfrac12 d_s(n)$.

*Derivation.* (i) In the parameter form, $H[\mathbf x] = \tfrac12\ln\lvert 2\pi e S_a\rvert$ and $H[\mathbf x \mid \mathbf y] = \tfrac12\ln\lvert 2\pi e\hat S\rvert$ for every $\mathbf y$, because $\hat S$ does not contain $\mathbf y$. Their difference is the first expression. In the predictive form, $H[\mathbf y] = \tfrac12\ln\lvert 2\pi e(KS_aK^\top + S_\epsilon)\rvert$ and $H[\mathbf y \mid \mathbf x] = \tfrac12\ln\lvert 2\pi eS_\epsilon\rvert$: the second. Week 2.4 gave $\lvert S_a\hat S^{-1}\rvert = \prod_i(1 + \lambda_i^2)$. (ii) $\psi$ is normal with variance $\mathbf c^\top S_a\mathbf c$ before and $\mathbf c^\top\hat S\mathbf c$ after. (iii) Repetition divides $S_\epsilon$ by $n$, so $\lambda_i^2 \to n\lambda_i^2$ and $\frac{d}{d\ln n}\tfrac12\sum\ln(1 + n\lambda_i^2) = \tfrac12\sum\frac{n\lambda_i^2}{1 + n\lambda_i^2}$. $\qquad\blacksquare$

**Reading it.**

- **D-optimality.** $S_a$ does not depend on the design, so maximising the EIG is maximising $\lvert K^\top S_\epsilon^{-1}K + S_a^{-1}\rvert$. With a flat prior this is the classical D-optimal design, $\lvert K^\top S_\epsilon^{-1}K\rvert$. Maximising (ii) is c-optimality: minimise the variance of one target.
- This is the information content $H$ of Week 2.4 in nats; divide by $\ln 2$ for bits. $d_s$ counts what is measured, the EIG says how well, and (iii) connects them: multiplying the data by $e$ adds half a nat per measured quantity and nothing for an unmeasured one.
- Because $\hat S$ does not depend on $\mathbf y$, nothing is gained by waiting for early outcomes: the whole design can be fixed before take-off. This fails for non-linear models, non-Gaussian likelihoods and unknown hyperparameters.
- **Value of information.** For the scalar target with quadratic loss, EVSI is the drop in variance, $\mathbf c^\top S_a\mathbf c\,(1 - e^{-2I})$. It increases with $I$: information about the target and value rank designs alike in this case. For several targets, or a decision with a threshold, they need not. Information about all parameters is a third thing again.

## 6. Result 5: when greedy selection is good enough

Choosing $k$ observations out of $n$ is a combinatorial problem. Let $g(A) = I(\mathbf y_A; \theta)$ for a set $A$ of candidates.

**Assumptions.** **S1** The $y_i$ are independent given $\theta$. **S2** $g$ uses the same $\theta$ throughout, and its entropies are finite. **S3** Every candidate has the same cost and the budget is $k$ candidates.

**Claim.** (i) $g(\emptyset) = 0$, $g$ is monotone, and $g$ is **submodular**: $g(A \cup j) - g(A) \ge g(B \cup j) - g(B)$ for $A \subseteq B$, $j \notin B$. (ii) The greedy set $A_k$, built by adding the candidate with the largest increment, satisfies $g(A_k) \ge \big(1 - (1 - \tfrac1k)^k\big)\,g(O) \ge (1 - 1/e)\,g(O)$, with $O$ the best set of size $k$.

*Derivation.* (i) By the chain rule the increment is $I(y_j; \theta \mid \mathbf y_A) = H[y_j \mid \mathbf y_A] - H[y_j \mid \theta, \mathbf y_A]$, which is non-negative. By S1 the last term is $H[y_j \mid \theta]$ and does not depend on $A$. The first does not increase when $A$ is enlarged, because conditioning does not increase entropy. (ii) By monotonicity and submodularity, adding the elements of $O$ to $A_i$ one by one, $g(O) \le g(A_i \cup O) \le g(A_i) + \sum_{o \in O}\big[g(A_i \cup o) - g(A_i)\big] \le g(A_i) + k\big[g(A_{i+1}) - g(A_i)\big]$, the last step because the greedy increment is the largest. Hence $g(O) - g(A_{i+1}) \le (1 - \tfrac1k)\big[g(O) - g(A_i)\big]$. Iterate from $g(A_0) = 0$. $\qquad\blacksquare$

- **S1 is violated by a nuisance parameter.** One pixel-frame, target $F$ alone, assumed priors $r \sim \mathcal N(0.4, 0.1^2)$, $F \sim \mathcal N(1, 1^2)$: the in-band image carries 0.002 nat about $F$, the continuum image 0.0003, both together 0.622. Given $F$ alone the two images are not independent, they share $r$. Increments grow instead of shrinking, and a greedy planner sees two worthless instruments.
- The guarantee does not cover variance-based scores in general, nor candidates of unequal cost (rank by increment per cost, with a modified guarantee).
- The bound holds for every such score and can be far from what happens. For four looks at a reference panel the lab finds greedy 8.26 nat, best 8.37.

## 7. Result 6: nested Monte Carlo is biased

Without closed forms, $\mathrm{EIG} = \mathbb E\ln p(y \mid \theta) - \mathbb E\ln p(y)$ needs the evidence inside a logarithm. The nested estimator draws $(\theta_n, y_n)$, $n \le N$, and for each $M$ fresh prior draws: $\hat p_M(y) = \frac1M\sum_m p(y \mid \theta'_m)$.

**Claim.** (i) $\mathbb E\,\widehat{\mathrm{EIG}} \ge \mathrm{EIG}$ for every $N$ and $M$. (ii) To leading order in $1/M$, when the relative variance of $\hat p_M$ is small, the bias is $\frac{1}{2M}\big(R - 1\big)$ with $R = \mathbb E_y\big[\mathbb E_{\theta'}p(y \mid \theta')^2/p(y)^2\big]$. (iii) In the linear-Gaussian case $R = \prod_i(1 + \lambda_i^2) = e^{2\,\mathrm{EIG}}$.

*Derivation.* (i) $\hat p_M$ is unbiased for $p(y)$ and $\ln$ is concave: $\mathbb E\ln\hat p_M(y) \le \ln p(y)$ (Jensen). It enters with a minus sign, and averaging over $N$ outer draws does not change an expectation. (ii) Put $\hat p_M = p(1 + \delta)$, $\mathbb E\delta = 0$, $\mathbb E\delta^2 = \frac1M\big(\mathbb E_{\theta'}p(y \mid \theta')^2/p(y)^2 - 1\big)$, and $\ln(1 + \delta) \approx \delta - \delta^2/2$. Average over $y$. (iii) In the coordinates of Week 2.4 the components are independent, $y = \lambda\theta + \varepsilon$ with unit variances, and $R$ is a product. For one component $\mathcal N(y; \lambda\theta', 1)^2 = \frac{1}{2\sqrt\pi}\mathcal N(y; \lambda\theta', \tfrac12)$, so the inner expectation is $\frac{1}{2\sqrt\pi}\mathcal N(y; 0, a)$ with $a = \lambda^2 + \tfrac12$; with $p(y) = \mathcal N(y; 0, b)$, $b = \lambda^2 + 1$:

$$R = \frac{1}{2\sqrt\pi}\int\frac{\mathcal N(y; 0, a)}{\mathcal N(y; 0, b)}\,dy = \frac{1}{2\sqrt\pi}\sqrt{\frac ba}\int e^{-y^2/4ab}\,dy = \frac{1}{2\sqrt\pi}\sqrt{\frac ba}\,\sqrt{4\pi ab} = b = 1 + \lambda^2 . \qquad\blacksquare$$

- More outer samples make the wrong number more precise. Only $M$ removes the bias, and the $M$ needed grows like $\tfrac12e^{2\,\mathrm{EIG}}$: **the more informative the experiment, the harder it is to compute how informative it is**.
- One pixel-frame ($\lambda^2 = 2.47$), $M = 16$: predicted bias 0.077, observed 0.071 on an EIG of 0.622. A hundred pixel-frames ($\lambda^2 = 247$) at $M = 16$: the estimate is 10.1 nat and the truth 2.76.
- Adding $\theta_n$ itself to the inner average gives an estimator whose expectation is a lower bound on the EIG (the prior contrastive estimation of Foster et al.). Each of its terms is at most $\ln(M + 1)$, so it cannot report a large information gain with few samples. The two estimators bracket the answer in expectation.

## 8. Chosen data are not a sample

**The posterior is not harmed.** If $x_{i+1}$ depends on the past only through the observed data, the joint density is $p(\theta)\prod_i p(y_i \mid x_i, \theta)\prod_i p(x_i \mid \mathcal D_{i-1})$. The last product does not contain $\theta$ and cancels. Inference may ignore how the points were chosen, *if the model is right*.

**Averages over the chosen points are harmed.** The error on new inputs is an expectation over the target distribution; the chosen points follow another one. They are not exchangeable with a test point, so neither their mean residual nor a conformal quantile (Week 2.11) has its usual meaning.

**Two groups.** Half of the target inputs are quiet and half noisy, with normal residuals whose standard deviations have the ratio 1 : 10. A 90 % interval of constant width calibrated on noisy points only covers $\tfrac12(0.90 + 1.00) = 0.95$; calibrated on quiet points only, $\tfrac12(0.90 + 0.13) = 0.52$. Errors in the two directions are not equally serious.

**In the lab** the leave-one-out RMSE at 30 runs is 1.55 times the RMSE on new noisy runs for total variance and 1.36 times for IVR (random: 0.98). Conformal intervals calibrated on further chosen runs cover 93 to 95 % for the four model-based rules instead of 90. That is a small effect: sets chosen at random gave 88 to 92 % in the same experiment. BALD, which the two-group example makes the suspect, did not under-cover here.

**Remedies.** Keep a random sample from the target distribution out of training and selection. Or choose at random with known, non-zero probabilities and weight by their inverse (Week 2.12). Or standardise residuals, which helps to the extent that the model's variances are right.

> **Why?** The same sixty chosen points give a valid posterior and an invalid validation error. Say what each of the two uses assumes about the points.

**When choosing does not help.** If the emulator is used only in a small part of the box, a rule that ignores this explores the faces of the box: 87 % of the choices of total variance lie in the outer tenth of some input, against 50 % at random. After 72 runs its error in the target box is 0.029, as large as the spread of $d$ there (0.027). Random runs *inside* the box reach 0.006 without any acquisition function.

## 9. Worked example: designing your campaign

1. **Repetition.** One pixel-frame has $\lambda^2 = 2.47$ for $F$: $I = \tfrac12\ln 3.47 = 0.622$ nat, and $1 - e^{-2I} = 0.712$, the averaging kernel of Week 2.4. Six frames: $\lambda^2 = 14.8$, $I = 1.38$ nat, $d_s = 0.937$. Doubling once more adds 0.33 nat, close to the slope estimate $\tfrac12 \times 0.937 \times \ln 2 = 0.32$.
2. **Looks at the panel.** Flight of 21 one-minute slots. Drift as in Week 2.5: initial depth known to 1 %, constant rate $\pm 0.03$ % per minute, $q_c = 4 \times 10^{-4}$, look noise 0.05 % (all **assumed**). A single look is most informative about the path at the last minute (3.44 nat) and best for the mean variance at $t = 12$. Count slots with a line whose depth is known to 0.147 % (10 % of $F$ for the default scene, Week 1.7): one look gives 5, two give 19, three 18, four 17. Two looks, for example at $t = 4$ and $18$, make all 19 remaining slots usable.
3. **How firm is "two"?** With ten times the spectral density $q_c$ the best number is four, with 17 usable lines; with a hundred times it is at least five, with 9. The drift model decides, and a campaign's first design question is how to measure the drift.
4. **The next calibration level** (stand-in, levels near 60, 106 and 151). About all four offsets and gains, a dark level is best: 4.2 nat. It changes $u(F)$ from the calibration at a sunlit canopy from 0.170 to 0.169. The level most informative about sunlit $F$ is at 86, worth 0.14 nat, and gives 0.147. In shade a level near 5 is best, and a dark one improves 0.042 to 0.034. The largest number of nats bought almost nothing for the target.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| The model is right (all results) | It is uncertain in the wrong places, and its choices confirm it. Mix in random or space-filling points |
| Noise known per input | BALD and IVR misjudge candidates; total variance chases noise |
| Target known (V2) | The budget goes to the edge of the pool |
| Noise-free evaluations (B1) | The best observed value is biased low; EI measures improvement from the wrong reference |
| Linear-Gaussian experiment | The EIG depends on the unknown state; adaptive designs gain; estimators are nested and biased |
| S1, independence given the target | No diminishing returns, no greedy guarantee |
| Exchangeable validation set | Section 8 |

## 11. Common misconceptions

1. *"The most uncertain point is the most informative one."* Only after subtracting the noise, and only informative about the whole model.
2. *"BALD is better than variance sampling."* With constant Gaussian noise they are the same rule.
3. *"Active learning needs fewer labels."* Often. The baseline is random sampling from the target distribution, over several seeds, and it can win.
4. *"The residuals of the chosen points give the error."* They give the error at the points chosen.
5. *"A larger EIG is a better experiment."* About that $\theta$. Nuisance parameters count as much as the target unless the target is stated.
6. *"More samples will fix the Monte Carlo estimate of the EIG."* More *inner* samples.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| BALD | $H[\theta] - \mathbb E_yH[\theta \mid y] = H[y] - \mathbb E_\theta H[y \mid \theta]$ | A1–A3 |
| Gaussian BALD | $\tfrac12\ln(1 + v/\sigma^2)$; same ranking as variance if $\sigma$ is constant | Gaussian outcome |
| Variance reduction | $\sum_tC(t, x)^2/(v + \sigma^2)$ | V1, V2 |
| Expected improvement | $(y_\text{best} - \mu)\Phi(z) + s\phi(z)$ | B1–B3 |
| Linear-Gaussian EIG | $\tfrac12\ln\lvert S_a\rvert/\lvert\hat S\rvert = \tfrac12\sum\ln(1 + \lambda_i^2)$; slope $\tfrac12d_s$ per unit of $\ln n$ | O1–O3 |
| Greedy | at least $1 - 1/e$ of the best | S1–S3 |
| Nested Monte Carlo | bias $\approx (e^{2\,\mathrm{EIG}} - 1)/2M$, upwards | leading order; linear-Gaussian for the constant |

## 13. Cross-checks

- BALD: Houlsby, Huszár, Ghahramani & Lengyel (arXiv:1112.5745); with dropout networks on images: Gal, Islam & Ghahramani (arXiv:1703.02910).
- Expected improvement, its one-step meaning and alternatives: Garnett, *Bayesian Optimization*. Active learning and sequential decisions: Krause & Hübotter (arXiv:2502.05244), Part II.
- Experimental design, the EIG and its estimators: Rainforth, Foster, Ivanova & Bickford Smith (arXiv:2302.14545). The contrastive lower bound: Foster et al., "A unified stochastic gradient approach to designing Bayesian-optimal experiments" (AISTATS 2020).
- The greedy guarantee: Nemhauser, Wolsey & Fisher, Mathematical Programming 14 (1978). Bias from chosen data and weighting: Farquhar, Gal & Rainforth, "On statistical bias in active learning" (ICLR 2021).
- Information content: Week 2.4 and Rodgers, *Inverse Methods for Atmospheric Sounding*, chapter 2. Value of information: Week 1.12.
- Numbers of this week: `tests/test_solutions.py` in this folder; lab numbers: `tests/test_lab.py`.
