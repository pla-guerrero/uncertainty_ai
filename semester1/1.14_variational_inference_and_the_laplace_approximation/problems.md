# Problems — Week 1.14

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.14`. Suggested time 2 h, of which P2 is the derivation of the week.

---

## Section A — this week

### P1. The ELBO on a model with a known answer (completion)

$\theta \sim \mathcal N(0, 1)$, $y \mid \theta \sim \mathcal N(\theta, 1)$, observed $y = 2$. Trial density $q = \mathcal N(m, s^2)$ with $m = 0.5$, $s^2 = 0.5$.

(a) Complete: the posterior is $\mathcal N(\underline{\quad}, \underline{\quad})$ and the evidence is the density of $\mathcal N(0, \underline{\quad})$ at 2, so $\log p(y) = \underline{\quad}$.
(b) Complete: $\mathbb E_q[\log p(y \mid \theta)] = -\tfrac12\log 2\pi - \tfrac12\big[(y - m)^2 + \underline{\quad}\big] = \underline{\quad}$, and $\mathrm{KL}(q \,\|\, \text{prior}) = \tfrac12\big(m^2 + s^2 - 1 - \log s^2\big) = \underline{\quad}$, so $\mathcal L(q) = \underline{\quad}$.
(c) Complete: the gap is $\log p(y) - \mathcal L(q) = \underline{\quad}$. Confirm it with the formula for the divergence between two normal densities (Week 1.11).
(d) Complete: $\mathbb E_q[\log p(y, \theta)] = \underline{\quad}$ and $\mathbb H[q] = \underline{\quad}$; their sum is $\underline{\quad}$.
(e) For fixed $m$, which $s^2$ maximises $\mathcal L$? Does the answer depend on $m$?

### P2. The three forms of the ELBO and the Laplace evidence (goal and hint)

(a) Define $\mathcal L(q) = \mathbb E_q[\log p(y, \theta) - \log q(\theta)]$. Derive the three forms: evidence minus gap, fit minus complexity, energy plus entropy. State what makes $\mathcal L$ a lower bound and when it is tight.
(b) Derive the Laplace approximation of $p(\theta \mid y)$ and of $\log p(y)$ for $\theta \in \mathbb R^d$. State the assumptions.
(c) Apply (b) to the integral $\int_0^\infty x^{a-1}e^{-bx}\,dx = \Gamma(a)/b^a$ and show that the result is Stirling's formula $\Gamma(a) \approx \sqrt{2\pi(a - 1)}\,\big((a - 1)/e\big)^{a-1}$. Evaluate the ratio of approximation to truth for $a = 4$.

*Hint.* For (a), start from $\mathrm{KL}(q \,\|\, p(\theta \mid y))$ and insert Bayes' rule. For (b), expand $f = -\log p(y, \theta)$ to second order about its minimum. For (c), $f(x) = bx - (a - 1)\log x$.

### P3. Mean-field on a correlated normal (bare)

$p(\theta \mid y) = \mathcal N(\mu, \Lambda^{-1})$ in two dimensions, with correlation $\rho$; $q(\theta) = q_1(\theta_1)\,q_2(\theta_2)$.

(a) Starting from the coordinate update $\log q_i^\ast = \mathbb E_{-i}[\log p(y, \theta)] + \text{const}$, derive $q_1^\ast$.
(b) Show that its variance is $(1 - \rho^2)$ times the marginal variance. Evaluate the mean-field standard deviations for the calibration line (35.1 DN, 0.332, $\rho = -0.912$).
(c) By what factor does one full sweep reduce the error of the means? How many sweeps from an error of two standard deviations to 1 % of one?
(d) Which factorised normal minimises the other direction, $\mathrm{KL}(p \,\|\, q)$? Show that the two minimal divergences are equal, and evaluate them.

### P4. The Laplace approximation depends on the coordinates (bare)

A precision has the posterior $\text{Gamma}(a = 4,\ \text{rate } b = 2)$: mean 2, standard deviation 1, 95 % quantile 3.88.

(a) Laplace in $x$: give the mode, the standard deviation, the probability it assigns to $x < 0$ and its 95 % quantile.
(b) Laplace in $\phi = \log x$: derive the density of $\phi$, its mode and curvature, the implied 95 % quantile of $x$, and the ratio of the Laplace evidence to the truth.
(c) One quantile is too low and the other too high. What does that suggest about a better coordinate?

### P5. Two gradient estimators (bare)

$\ell(\theta) = c_0 - \tfrac a2(\theta - \theta_0)^2$ (a normal posterior, unnormalised) and $q = \mathcal N(m, s^2)$.

(a) Compute $\partial\mathcal L/\partial m$ and $\partial\mathcal L/\partial\log s$ with the reparametrisation formulas, and find the optimum.
(b) Give the variance of the single-draw reparametrisation estimate of $\partial\mathcal L/\partial m$ at a general $(m, s)$ and at the optimum.
(c) The single-draw score-function estimate is $\big(\ell(\theta) - \log q(\theta)\big)(\theta - m)/s^2$. Show that at the optimum it equals $\log Z\cdot\varepsilon/s$ with $Z = \int e^{\ell}$, and give its variance. Evaluate both variances for $a = 4$, $c_0 = 3$.
(d) The model is rescaled so that $c_0$ becomes 13. What happens to each variance? State the remedy.

### P6. Hessian, Gauss–Newton, Fisher (bare)

A teaching model for the band depth: the observation is $y = e^{-\theta} + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma^2)$ with $\sigma = 0.02$, where $\theta$ is an optical depth with prior $\mathcal N(1.1, 0.05^2)$. Observed: $y = 0.40$. The mode of the posterior is $\hat\theta = 1.0149$.

(a) Write the second derivative of the negative log joint as Gauss–Newton term plus residual term plus prior term.
(b) Evaluate the three terms at $\hat\theta$, and the posterior standard deviation from the Laplace approximation with the full Hessian and with Gauss–Newton.
(c) Show that the Gauss–Newton term is the Fisher information of $\theta$ in this model.
(d) For which observations $y$ is the second derivative of the negative log likelihood negative at this $\theta$? What does Gauss–Newton return there?

---

## Section C — cumulative (unlabelled)

### C1.

Eight sessions, each with $s = 0.20\,\%$; the between-session standard deviation $\tau = 0.15\,\%$ is known; flat prior on $\mu$. Give the posterior standard deviation of $\mu$, and what a mean-field approximation returns for it in the coordinates $(\mu, \theta_j)$ and in the coordinates $(\mu, \eta_j)$ with $\theta_j = \mu + \tau\eta_j$. Which coordinates suit these sessions? What does mean-field return for the standard deviation of one $\theta_j$ in the first coordinates, relative to the truth?

### C2.

A "two-sigma effect" gave a Bayes factor of 2.24 for $M_1$: $\theta \sim \mathcal N(0, 3s^2)$ against $M_0$: $\theta = 0$. Now the evidence of $M_1$ is replaced by the ELBO of a normal $q$ with the right mean and 0.41 times the posterior standard deviation. What does the Bayes factor become? Which kind of model does such a comparison favour?

### C3.

In the default scene the two radiances carry 0.5 % each, with correlation 0.95 from the common calibration; $d$ is exact. Compute $u(F)$ with the full covariance, with the two marginal uncertainties treated as independent, and with a mean-field approximation of the joint posterior of $(L_\text{in}, L_\text{out})$. Rank the three.
