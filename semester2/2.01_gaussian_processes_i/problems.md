# Problems — Week 2.1

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.1`. Suggested time 2 h.

Kernels: squared exponential $k = s^2e^{-(x - x')^2/2\ell^2}$; exponential $k = s^2e^{-\lvert x - x'\rvert/\ell}$. Observations $y_i = f(x_i) + \varepsilon_i$ with noise standard deviation $\sigma$; $K_y = K + \sigma^2I$.

---

## Section A — this week

### P1. Conditioning by hand (completion)

Squared-exponential kernel with $s = 1$, $\ell = 1$; noise $\sigma = 0.5$; zero prior mean. One observation, $y_1 = 1.2$ at $x_1 = 0$.

(a) Complete: $k(x_\ast, x_1)$ at $x_\ast = 1$ is $\underline{\quad}$ and $K_y = \underline{\quad}$, so the posterior mean at $x_\ast$ is $\underline{\quad} \times 1.2 = \underline{\quad}$ and the posterior variance is $1 - \underline{\quad} = \underline{\quad}$: standard deviation $\underline{\quad}$.
(b) A second observation, $y_2 = 0.4$ at $x_2 = 2$. Complete: the off-diagonal element of $K_y$ is $\underline{\quad}$. By symmetry both weights at $x_\ast = 1$ are $k(x_\ast, x_1)/(1.25 + \underline{\quad}) = \underline{\quad}$, the posterior mean is $\underline{\quad}$ and the standard deviation $\underline{\quad}$.
(c) Complete: the standard deviation of a new *observation* at $x_\ast = 1$ is $\underline{\quad}$.
(d) The mean in (b) is below the average of the two observations, 0.8. Why?

### P2. The posterior from the joint normal distribution (goal and hint)

(a) Let $(\mathbf a, \mathbf b)$ be jointly normal with means $\boldsymbol\mu_a, \boldsymbol\mu_b$ and covariance blocks $A$, $C$, $C^\top$, $B$. Derive the distribution of $\mathbf a$ given $\mathbf b$.
(b) Derive the posterior mean and covariance of $\mathbf f_\ast$ under assumptions G1–G3 of the notes, and the variance of a new observation.
(c) For $f(x) = \boldsymbol\phi(x)^\top\mathbf w$, $\mathbf w \sim \mathcal N(0, V_0)$, show that the predictive mean of Week 1.9, $\boldsymbol\phi_\ast^\top\mathbf m_N$, equals $\mathbf k_\ast^\top K_y^{-1}\mathbf y$ with $k(x, x') = \boldsymbol\phi(x)^\top V_0\boldsymbol\phi(x')$.

*Hint.* For (a), find the matrix $M$ for which $\mathbf z = \mathbf a - M\mathbf b$ is uncorrelated with $\mathbf b$. For (c), multiply $V_0\Phi^\top$ from the left by $V_N^{-1}$.

### P3. The marginal likelihood (bare)

(a) Derive $\partial\log p(\mathbf y \mid \theta)/\partial\theta_j = \tfrac12\mathrm{tr}\big[(\boldsymbol\alpha\boldsymbol\alpha^\top - K_y^{-1})\,\partial_jK_y\big]$.
(b) Show that at a stationary point with respect to $\sigma^2$, $\sigma^2 = \lVert\mathbf y - \mathbf m\rVert^2/(N - \gamma)$, where $\mathbf m$ is the posterior mean at the training inputs and $\gamma = \mathrm{tr}(KK_y^{-1})$.
(c) Three observations $\mathbf y = (0.8, 1.0, 1.2)$; $s = 1$, $\sigma = 0.2$. Compute the fit term, the complexity term and the total in the limit $\ell \to 0$ (where $K = s^2I$) and in the limit $\ell \to \infty$ (where $K = s^2\mathbf 1\mathbf 1^\top$). Which limit do the data prefer, by what factor, and which term decides?
(d) A marginal-likelihood surface has two local maxima: one at a short length-scale with small noise, one at a long length-scale with large noise. What does each say about the data? What would you report?

### P4. Kriging and the Markov property (bare)

Exponential kernel with $s = 0.30$ (% of the band depth) and $\ell = 30$ min.

(a) Show that for $t_1 < t_2 < t_3$ the values $f(t_1)$ and $f(t_3)$ are independent given $f(t_2)$.
(b) Two noise-free readings $y_a$, $y_b$ are a time $\Delta$ apart. Derive the posterior mean and variance at the mid-point in terms of $a = e^{-\Delta/2\ell}$. Evaluate for $\Delta = 20$ min and $y = (+0.20, -0.10)$.
(c) Do the weights in (b) sum to one? Find the ordinary-kriging weights, prediction and variance at the mid-point, and the ordinary-kriging variance far from both readings.
(d) Give the parameters $a_k$ and $Q_k$ of the state-space recursion for a step of 20 min.

### P5. Leave-one-out without refitting (bare)

(a) Show that the prediction of $y_i$ from all other observations has $y_i - \mu_{-i} = \alpha_i/[K_y^{-1}]_{ii}$ and variance $\sigma_{-i}^2 = 1/[K_y^{-1}]_{ii}$.
(b) Verify both for the two observations of P1(b), by the formula and directly.
(c) The log marginal likelihood is $\sum_i\log p(y_i \mid y_1, \dots, y_{i-1})$. Compare with the leave-one-out log score $\sum_i\log p(y_i \mid \mathbf y_{-i})$. Why can leave-one-out errors computed with fitted hyperparameters look fine when the intervals between the data are too narrow?

### P6. Kernels (bare)

(a) With $k_1$ squared exponential and $k_2$ exponential, both with the same $s$ and $\ell$: which of $k_1 + k_2$, $k_1k_2$, $k_1 - k_2$ and $\cos(x - x')$ are valid kernels? Give a reason for each.
(b) Show that features $e^{-(x - c)^2/\ell^2}$ at every centre $c$, with independent weights of variance $s^2/(\ell\sqrt{\pi/2})$ per unit length, give the squared-exponential kernel.
(c) Find the variance of the derivative of a process with the squared-exponential kernel, and evaluate its standard deviation for $s = 3.5\,\%$, $\ell = 1.6°$. What happens for the exponential kernel?
(d) A kernel matrix has eigenvalues $(40, 8, 1.5, 0.2, 0.02)$ and the noise variance is 0.03. Compute the effective number of parameters $\gamma$. Compute it again for a noise variance of 3, and interpret the change.

---

## Section C — cumulative (unlabelled)

### C1.

A GP gives the band-depth map with a relative standard uncertainty of 0.015 % at a typical pixel and 0.044 % in the corners; the raw per-pixel map has 0.15 %. For the default scene, convert each to a standard uncertainty of $F$, in absolute terms and as a percentage of $F$. Then $F$ is averaged over a plot of $10 \times 10$ pixels. The errors of the raw map are independent from pixel to pixel. Those of the GP map are not: at pixels 5 apart their correlation is 0.63, and the mean of the hundred pixels keeps 0.77 of a single pixel's standard uncertainty. Compare the two maps at the pixel scale and at the plot scale, and explain the difference.

### C2.

The 95 % intervals of one emulator contain 195 of 400 held-out runs; those of another contain all 400. Is either consistent with 95 %? Which numbers would you compute to choose between them, and why is the binomial calculation itself too confident here?

### C3.

Hyperparameters were fitted to 12 points by maximising the marginal likelihood, and a 95 % band was reported. Name this procedure in the terms of an earlier week and state what the band omits. A colleague says that with 500 points on the same interval the band will be right "by Bernstein–von Mises". Comment.
