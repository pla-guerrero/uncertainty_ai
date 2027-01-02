# Problems — Week 2.10

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.10`. Suggested time 1.5 h.

Pinball loss: $\rho_\tau(u) = u\,(\tau - \mathbb 1\{u < 0\})$ with $u = y - q$. $\phi$ and $\Phi$ are the standard normal density and distribution function; $\Phi^{-1}(0.95) = 1.645$ and $\phi(1.645) = 0.1031$.

---

## Section A — this week

### P1. The pinball loss on five retrievals (completion)

Retrievals of one cell: $0.8,\ 1.1,\ 1.3,\ 1.6,\ 2.7$. Level $\tau = 0.7$.

(a) Complete, for $q = 1.6$: one value lies above $q$ and contributes $0.7 \times \underline{\quad} = \underline{\quad}$; three values lie below and contribute $0.3 \times (\underline{\quad} + \underline{\quad} + \underline{\quad}) = \underline{\quad}$; the mean loss is $\underline{\quad}$.
(b) Complete: between 1.3 and 1.6 the slope of the mean loss is $G_n - \tau = \underline{\quad} - 0.7 = \underline{\quad}$, so the mean loss at 1.3 is $\underline{\quad}$; between 1.6 and 2.7 the slope is $\underline{\quad}$, so the mean loss at 2.7 is $\underline{\quad}$. The minimiser is $\underline{\quad}$.
(c) For $\tau = 0.8$: give the slope on $(1.6, 2.7)$, the set of minimisers and the minimal mean loss.
(d) An underestimate of the fluorescence costs four times as much per unit as an overestimate. Which level should be reported? And for nine times?

### P2. The minimiser is the conditional quantile (goal and hint)

(a) Show that for $a < b$ and any distribution function $G$ of $Y$: $\mathbb E\,\rho_\tau(Y - b) - \mathbb E\,\rho_\tau(Y - a) = \int_a^b\big(G(t) - \tau\big)\,dt$. Deduce that $q_\tau = \inf\{q : G(q) \ge \tau\}$ minimises the expected loss, and describe all minimisers.
(b) Deduce that the function $x \mapsto q_\tau(x)$ minimises $\mathbb E\,\rho_\tau(Y - f(X))$ over all functions $f$.
(c) Deduce that for a sample of $n$ distinct values the order statistic of rank $\lceil n\tau\rceil$ is a minimiser of the mean loss, and say when it is the only one.
(d) Let $h$ be continuous and strictly increasing. Show that the $\tau$ quantile of $h(Y)$ is $h(q_\tau)$. For $\ln Y \sim \mathcal N(0, 0.6^2)$ give the median, the 0.9 quantile and the mean of $Y$. What does this permit for a quantile model fitted to $\ln Y$ that it does not permit for a mean model?

*Hint.* Prove first, for one fixed outcome $y$, that $\rho_\tau(y - b) - \rho_\tau(y - a) = \int_a^b(\mathbb 1\{y \le t\} - \tau)\,dt$, by treating $y \le a$, $a < y \le b$ and $y > b$ separately.

### P3. What the Gaussian variance absorbs (bare)

Model $Y \mid x \sim \mathcal N(\mu(x), \sigma^2(x))$, $s = \log\sigma$, loss $\ell = s + \tfrac12(y - \mu)^2e^{-2s}$.

(a) Derive $\partial\ell/\partial\mu$ and $\partial\ell/\partial s$.
(b) The data have conditional mean $m(x)$ and variance $v(x)$. For a fixed mean output $\mu(x)$, derive the variance that minimises the expected loss, the value of $\mathbb E[z^2 \mid x]$ there, and the expected loss there.
(c) The noise has standard deviation 0.25 everywhere. At the strip edge the model's mean is too low by 0.25. Compute the $\sigma$ the model fits there, the coverage of its 90 % interval there, and the probabilities of a miss above and of a miss below.
(d) The mean of 100 edge cells is reported with uncertainty $\sigma/\sqrt{100}$. Compute the claimed uncertainty, the actual root-mean-square error of that mean, and their ratio.

### P4. The natural gradient (bare)

(a) Derive the Fisher information of $\mathcal N(\mu, \sigma^2)$ in the parameters $(\mu, s)$ and the natural gradient of $\ell$.
(b) One observation, $\sigma$ held fixed. A gradient step of size $\eta$ is taken on $\mu$. By what factor is the residual $y - \mu$ multiplied with the ordinary gradient, and with the natural gradient? For which $\sigma^2$ does the ordinary iteration diverge?
(c) $\eta = 0.1$. The target has variance 0.194 in its own unit and 19.4 in a unit ten times smaller. For the ordinary gradient with $\sigma^2$ held at these starting values, and for the natural gradient, give the share of the initial residual that remains after 80 steps. Below which $\sigma^2$ does the ordinary iteration diverge?
(d) In the lab, the ordinary-gradient fit in the unit with large numbers ends with a poor mean and a coverage near 90 %. Explain with P3.

### P5. Scores as pinball losses (bare)

(a) Show that the interval score $(u - l) + \tfrac2\alpha(l - y)_+ + \tfrac2\alpha(y - u)_+$ equals $\tfrac2\alpha\big[\rho_{\alpha/2}(y - l) + \rho_{1-\alpha/2}(y - u)\big]$.
(b) Show that $\mathrm{CRPS}(G, y) = \int\big(G(t) - \mathbb 1\{y \le t\}\big)^2dt = 2\int_0^1\rho_\tau\big(y - G^{-1}(\tau)\big)\,d\tau$ for a continuous, strictly increasing $G$ with finite mean.
(c) For $Y \sim \mathcal N(\mu, \sigma^2)$ and its own quantile $q_\tau$, show that $\mathbb E\,\rho_\tau(Y - q_\tau) = \sigma\,\phi(z_\tau)$. Deduce the expected CRPS and the expected 90 % interval score of the ideal forecast.
(d) The lab replaces the integral over $\tau$ by the mean over the ten levels $0.05, 0.15, \dots, 0.95$. With $\phi(z_\tau) = 0.1031,\ 0.2332,\ 0.3178,\ 0.3704,\ 0.3958$ at the first five levels, compute the relative error of this rule for the ideal Gaussian forecast, and explain its sign.
(e) A method has a 90 % interval score of 1.453. To which $\sigma$ of an ideal Gaussian forecaster does that correspond?

### P6. A block that was not in the training set (bare)

$Y = f(x) + b + \varepsilon$ with $\varepsilon \sim \mathcal N(0, \sigma_\varepsilon^2)$ independent between cells and $b \sim \mathcal N(0, \sigma_b^2)$ constant within a block; $\lambda = \sigma_b^2/\sigma_\varepsilon^2$. The model knows $f$ and reports $f(x) \pm 1.645\,\sigma_\varepsilon$.

(a) Derive the coverage in a new block with level $b$, and the coverage averaged over new blocks.
(b) Evaluate the average for $\lambda = 1$, and the coverage in a block with $b = 2\sigma_\varepsilon$.
(c) Under the blocked split of the lab, the linear quantile regression covers 0.846 and the mixture network 0.689. Which $\lambda$ does each correspond to? Why should the more flexible method have the larger one?
(d) Sixteen blocks of 256 cells have coverages with mean 0.846 and standard deviation 0.18. Give the standard error of the mean coverage, the number of independent cells that would give the same standard error, and the binomial standard error for 4096 independent cells.
(e) State how the size of the blocks should be chosen, and which quantity computed from a random split tells you.

---

## Section C — cumulative (unlabelled)

### C1.

A cell of the default scene ($L_\text{in} = 62.6155$, $L_\text{out} = 154.2887$, $d = 0.40$) is recorded with exposure times of 3 ms in the band and 1.2 ms on the continuum by a camera with response $1.5 \times 10^5$ DN per unit radiance and second, gain 0.5 DN per electron and read noise 4 DN. Compute the standard uncertainty of the retrieved $F$ from one frame per camera, and the number of frames needed to bring it below 0.3.

### C2.

Over a field the true fluorescence has standard deviation 0.446 around its mean. A retrieval of one cell has noise 0.338. Treat the field as a normal prior and compute the posterior standard deviation for the cell, the weight the posterior mean gives to the measurement, and the widths of the 90 % intervals with and without the prior. Which assumption makes the narrower interval legitimate, and when does it fail?

### C3.

At the edge of a strip the band depth is 1.03 % smaller than on the optical axis. A retrieval uses the axis value for every cell. Compute the error of $F$ at the strip edge for the default scene, and express the depth error as a multiple of the tolerance established in Semester 1. A regression with a term in the squared field angle removes most of this error. To which remedy of Semester 1 does that correspond, and what does the regression need that the remedy did not?
