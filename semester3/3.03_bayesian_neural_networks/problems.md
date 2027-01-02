# Problems — Week 3.3

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.3`. The derivation (P2) comes first; the time budget of this week covers P1 and P2 closed-book and the rest as far as you get. Suggested time 0.5 h for P1 and P2, and about an hour more if you do all.

Notation as in the notes: $q = \mathcal N(\boldsymbol\mu, \mathrm{diag}(\mathbf s^2))$, $\mathbf s = \log(1 + e^{\boldsymbol\rho})$, $\theta = \boldsymbol\mu + \mathbf s \odot \boldsymbol\varepsilon$, $\mathbf g = -\nabla_\theta\log p(\mathcal D \mid \theta)$, negative ELBO $\mathcal F$.

---

## Section A — this week

### P1. One weight (completion)

Model $y_n = w\,x_n + \text{noise}$ with $\sum_nx_n^2/\sigma^2 = 400$ and $\sum_nx_ny_n/\sigma^2 = 320$; prior $w \sim \mathcal N(0, 1)$. So $g(w) = 400\,w - 320$.

(a) At $\mu = 0.5$, $s = 0.1$ and the draw $\varepsilon = 1.2$: the sampled weight is $\underline{\quad}$ and $g = \underline{\quad}$. The single-sample estimates are $\hat\nabla_\mu = \underline{\quad} + \underline{\quad} = \underline{\quad}$ and $\hat\nabla_s = \underline{\quad} + \underline{\quad} - \underline{\quad} = \underline{\quad}$.
(b) $s = 0.1$ corresponds to $\rho = \underline{\quad}$, the factor $ds/d\rho$ is $\underline{\quad}$, and $\hat\nabla_\rho = \underline{\quad}$.
(c) The exact gradients at this point are $\nabla_\mu\mathcal F = \underline{\quad}$ and $\nabla_s\mathcal F = \underline{\quad}$. Compare the sign of the second with your sample in (a).
(d) The optimum is $\mu = \underline{\quad}$, $s = \underline{\quad}$. How does it compare with the exact posterior, and why?

### P2. The gradient of Bayes by Backprop (goal and hint)

(a) Starting from $\mathcal F = \mathbb E_q\big[\log q(\theta) - \log p(\theta) - \log p(\mathcal D \mid \theta)\big]$ with the factorised Gaussian $q$, the prior $\prod_i\mathcal N(0, s_{0,i}^2)$ and $\mathbf s = \log(1 + e^{\boldsymbol\rho})$, derive $\nabla_\mu\mathcal F$, $\nabla_s\mathcal F$ and $\nabla_\rho\mathcal F$ as expectations over $\boldsymbol\varepsilon$.
(b) Show that the terms that come from $\log q$ cancel exactly for $\boldsymbol\mu$ and reduce to $-1/s_i$ for $s_i$, for every draw.
(c) Show that at the optimum $1/s_i^2 = \mathbb E_q[\mathcal H_{ii}] + 1/s_{0,i}^2$ with $\mathcal H$ the Hessian of $-\log p(\mathcal D \mid \theta)$.
(d) For the calibration line of Week 1.9 ($\Lambda_{\alpha\alpha} = 0.004844$, $\Lambda_{\beta\beta} = 54.001$, $\Lambda_{\alpha\beta} = 0.4667$; exact posterior standard deviations 35.1 DN and 0.332, correlation $-0.912$) give the optimal $\mathbf s$, and the standard deviation of the fitted signal $\alpha + \beta L$ at $L = 105$ and at $L = 0$ under $q$ and under the exact posterior.

*Hint.* Write $\theta_i = \mu_i + s_i\varepsilon_i$ and use the chain rule on each of the three terms separately. For (c), Stein's lemma: $\mathbb E[\varepsilon\,h(\mu + s\varepsilon)] = s\,\mathbb E[h'(\mu + s\varepsilon)]$.

### P3. Two estimators (bare)

One weight, loss $\ell(w) = c + \tfrac12\lambda(w - m)^2$, and $q = \mathcal N(m, s^2)$. Write $a = \lambda s^2/2$.

(a) Show that the reparametrised estimate $\ell'(w)$ and the score-function estimate $\ell(w)\,\varepsilon/s$ of $\partial\,\mathbb E_q[\ell]/\partial\mu$ both have mean zero here.
(b) Compute their variances. ($\mathbb E\varepsilon^4 = 3$, $\mathbb E\varepsilon^6 = 15$.)
(c) Evaluate both for $\lambda = 400$, $s = 0.05$, $c = 20$.
(d) Subtracting a constant $b$ from $\ell$ in the score-function estimate leaves it unbiased. Find the variance for $b = c$ and for the best $b$.
(e) In $D$ dimensions with $\ell = c + a\sum_j\varepsilon_j^2$, show that with the best constant baseline the variance of one component of the score-function estimate is $(D + 2)/2$ times that of the reparametrised one. Evaluate for the network of the lab.

### P4. Langevin dynamics (bare)

(a) For $x_{k+1} = (1 - \epsilon\lambda/2)\,x_k + \sqrt{\epsilon}\,\xi_k$ started at $x_0 = 0$, derive the variance after $k$ steps and its limit.
(b) The posterior precision has eigenvalues from $\lambda_\text{min} = 4$ to $\lambda_\text{max} = 16\,000$, and $\epsilon = 2/\lambda_\text{max}$. By what factor is the stationary variance wrong in the stiffest direction? What fraction of its stationary variance has the softest direction reached after 2000 steps?
(c) Choose $\epsilon$ so that the stiffest direction is 5 % too wide. How many steps does the softest direction then need to reach 95 % of its variance?
(d) Data $y_n = w + \text{noise}$, $n = 1, \dots, N$, noise $\sigma$, flat prior. The gradient of $U$ is estimated from $B$ observations drawn with replacement. Show that the estimate has variance $c \approx \lambda N/B$ with $\lambda = N/\sigma^2$, derive the stationary variance of the chain, and evaluate its ratio to $1/\lambda$ for the step of (c) and $N/B = 4$.

### P5. Dropout on one feature (bare)

Model $f(x) = z\,w\,x$ with $z \sim \text{Bernoulli}(1 - p)$, trained by minimising $\mathbb E_z\sum_n(y_n - z\,w\,x_n)^2$ without a penalty.

(a) Find the minimiser, the mean prediction and the variance of the prediction under random masks.
(b) Give the ratio of the spread to the mean prediction for $p = 0.1$ and $p = 0.5$. How does it depend on the number of observations?
(c) With $\hat w = 0.8$, $\sigma = 0.1$ and $\sum_nx_n^2 = 4$: which rate makes the spread equal to the posterior standard deviation of $wx$ (flat prior)? And with ten times the data?
(d) Suppose the rate is tuned as in (c). Name one property of a posterior that the dropout distribution still does not have.

### P6. Temperature (bare)

One parameter. Truth: $\theta \sim \mathcal N(0, \tau_0^2)$ and $\bar y = \theta + \bar e$ with $\bar e \sim \mathcal N(0, \sigma^2/K)$. The analyst assumes the prior $\mathcal N(0, \tau_a^2)$ and the likelihood $\bar y \sim \mathcal N(\theta, \sigma^2)$, and tempers the posterior.

(a) Give the analyst's posterior mean $m$ and variance $V_a$, and the tempered posterior.
(b) Derive the variance $E$ of $\theta - m$ over repeated draws of $\theta$ and $\bar y$.
(c) Show that the expected logarithmic score of the forecast $\mathcal N(m, TV_a)$ for $\theta$ is minimal at $T^\ast = E/V_a$, and that $T^\ast = 1$ if $\tau_a = \tau_0$ and $K = 1$.
(d) Evaluate $V_a$, $E$ and $T^\ast$ for $\tau_0 = \sigma = 1$ in the two cases ($\tau_a = 1$, $K = 4$) and ($\tau_a = 3$, $K = 1$). Give the limits of $T^\ast$ for $\sigma \to 0$ in the first case and $\sigma \to \infty$ in the second.
(e) Name one error of a model that no temperature can repair.

---

## Section C — cumulative (unlabelled)

### C1.

Two forecasts for an observation in the gap have the same mean. One is $\mathcal N(m, 0.36^2)$, the other $\mathcal N(m, 0.22^2)$. (a) For which distances $|y - m|$ of the outcome from the mean does the narrow forecast have the better logarithmic score? (b) If outcomes are in fact distributed as the wide forecast says, how much does the narrow one lose per observation on average? (c) If the errors $y - m$ have a root-mean-square of 0.13, which forecast is better on average, and by how much?

### C2.

A mean is estimated from $N$ observations with noise $\sigma$. A method reports the interval $\bar y \pm 1.96\,\sigma/\sqrt{40}$ whatever $N$ is. Give its coverage of the true mean for $N = 10$, $40$ and $400$, and say what is wrong with it at $N = 400$ although nothing is under-covered.

### C3.

In the budget of Week 1.1 the four inputs of the retrieval each carry 0.5 %, and $u(F)$ is 1.03 if their errors are independent and 0.23 if the two radiances are correlated with $\rho = 0.95$ and the two irradiances likewise. Suppose that joint normal distribution of the four errors is approximated by a product of normal distributions that minimises $\mathrm{KL}(q\,\|\,p)$. (a) By what factor is each input's standard uncertainty wrong? (b) What $u(F)$ follows from the approximation? (c) What does it give for the relative uncertainty of the mean of $L_\text{in}$ and $L_\text{out}$ (the mean of their relative errors), and what is the correct value? Relate the two signs to common and differential mode.
