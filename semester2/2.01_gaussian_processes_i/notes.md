# Week 2.1 — Gaussian processes I

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f$ the unknown function; $k(x, x')$ kernel (covariance function); $s$ its amplitude (a standard deviation), $\ell$ its length-scale; $\sigma$ noise standard deviation; $\theta = (s, \ell, \sigma)$ hyperparameters; $K$ the $N \times N$ kernel matrix of the training inputs, $K_y = K + \sigma^2I$; $\mathbf k_\ast$ the vector of kernel values between a test input $x_\ast$ and the training inputs, $k_{\ast\ast} = k(x_\ast, x_\ast)$; $\boldsymbol\alpha = K_y^{-1}\mathbf y$; $\gamma$ effective number of parameters; $\mathcal H$ the reproducing-kernel Hilbert space of $k$.

## 1. The problem

Three tasks of Semester 1 were regressions with a basis chosen in advance. The band-depth map of Week 1.7 was fitted with a polynomial surface whose degree was picked by a chi-square. The calibration line of Week 1.9 had two basis functions and a prior on their weights. The drift of a panel reading in time (Week 1.8) was a straight line. In each case the basis was a decision taken before the data, and the uncertainty reported was conditional on it.

A Gaussian process puts the prior on the function itself. What has to be stated is how strongly the values at two inputs are related, $k(x, x')$; the basis, possibly infinite, follows from that. This week derives the posterior, shows that it is Week 1.9 in another coordinate system, shows how the data choose the kernel's parameters, and identifies two older methods, kriging and Kalman smoothing, as the same calculation.

## 2. Result 1: from weights to functions

**Definition.** $f$ is a Gaussian process with mean function $m$ and kernel $k$, written $f \sim \mathcal{GP}(m, k)$, if for every finite set of inputs the vector $\big(f(x_1), \dots, f(x_n)\big)$ is normal with mean $\big(m(x_i)\big)$ and covariance matrix $\big(k(x_i, x_j)\big)$. The mean is taken as zero below; a known mean is subtracted from the data first.

**Assumptions.** **W1** $f(x) = \boldsymbol\phi(x)^\top\mathbf w$ with $M$ fixed features. **W2** $\mathbf w \sim \mathcal N(0, V_0)$. **W3** $y_i = f(x_i) + \varepsilon_i$, $\varepsilon_i \sim \mathcal N(0, \sigma^2)$ independent.

**Claim.** $f \sim \mathcal{GP}(0, k)$ with $k(x, x') = \boldsymbol\phi(x)^\top V_0\,\boldsymbol\phi(x')$, and the predictive distribution of Week 1.9 for $f(x_\ast)$ is

$$\boldsymbol\phi_\ast^\top\mathbf m_N = \mathbf k_\ast^\top K_y^{-1}\mathbf y, \qquad \boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast = k_{\ast\ast} - \mathbf k_\ast^\top K_y^{-1}\mathbf k_\ast, \qquad K = \Phi V_0\Phi^\top .$$

*Derivation.* Any finite set of values of $f$ is a linear map of the normal vector $\mathbf w$, hence normal, with $\mathrm{Cov}\big(f(x), f(x')\big) = \boldsymbol\phi(x)^\top\mathbb E[\mathbf w\mathbf w^\top]\boldsymbol\phi(x') = k(x, x')$. For the predictive, Week 1.9 gives $V_N = (V_0^{-1} + \Phi^\top\Phi/\sigma^2)^{-1}$ and $\mathbf m_N = V_N\Phi^\top\mathbf y/\sigma^2$. Multiply out: $(V_0^{-1} + \Phi^\top\Phi/\sigma^2)\,V_0\Phi^\top = \Phi^\top(\sigma^2I + \Phi V_0\Phi^\top)/\sigma^2 = \Phi^\top K_y/\sigma^2$. Multiplying by $V_N$ from the left and $K_y^{-1}$ from the right gives $V_N\Phi^\top/\sigma^2 = V_0\Phi^\top K_y^{-1}$. Hence $\boldsymbol\phi_\ast^\top\mathbf m_N = \boldsymbol\phi_\ast^\top V_0\Phi^\top K_y^{-1}\mathbf y = \mathbf k_\ast^\top K_y^{-1}\mathbf y$. For the variance, the same identity gives $V_N = V_0 - V_N\Phi^\top\Phi V_0/\sigma^2 = V_0 - V_0\Phi^\top K_y^{-1}\Phi V_0$ (the first equality is $V_NV_N^{-1} = I$ multiplied by $V_0$ from the right); sandwiching with $\boldsymbol\phi_\ast$ gives the claim. $\qquad\blacksquare$

**What it means.** The two forms are one model. Weight space inverts an $M \times M$ matrix, function space an $N \times N$ one. The function-space form never refers to the features, only to $k$. That allows $M = \infty$: Gaussian bumps $e^{-(x - c)^2/\ell^2}$ at every centre $c$, with independent weights of variance $s^2/(\ell\sqrt{\pi/2})$ per unit length of $c$, give

$$k(x, x') = \frac{s^2}{\ell\sqrt{\pi/2}}\int e^{-(x - c)^2/\ell^2}\,e^{-(x' - c)^2/\ell^2}\,dc = s^2\,e^{-(x - x')^2/2\ell^2},$$

the **squared-exponential** kernel (problem P6). No finite polynomial degree or number of bumps has to be chosen.

## 3. Result 2: the posterior from the joint normal distribution

**Assumptions.** **G1** $f \sim \mathcal{GP}(0, k)$. **G2** $y_i = f(x_i) + \varepsilon_i$ with $\varepsilon_i \sim \mathcal N(0, \sigma^2)$, independent of each other and of $f$. **G3** $k$ and $\sigma$ are known.

**Lemma (conditioning).** If $\begin{pmatrix}\mathbf a \\ \mathbf b\end{pmatrix} \sim \mathcal N\left(\begin{pmatrix}\boldsymbol\mu_a \\ \boldsymbol\mu_b\end{pmatrix}, \begin{pmatrix} A & C \\ C^\top & B\end{pmatrix}\right)$ with $B$ invertible, then

$$\mathbf a \mid \mathbf b \sim \mathcal N\big(\boldsymbol\mu_a + CB^{-1}(\mathbf b - \boldsymbol\mu_b),\ A - CB^{-1}C^\top\big) .$$

*Derivation.* Define $\mathbf z = \mathbf a - CB^{-1}\mathbf b$. Then $\mathrm{Cov}(\mathbf z, \mathbf b) = C - CB^{-1}B = 0$. $\mathbf z$ and $\mathbf b$ are jointly normal (a linear map of a normal vector) and uncorrelated, hence independent. So conditioning on $\mathbf b$ leaves the distribution of $\mathbf z$ unchanged, and $\mathbf a = \mathbf z + CB^{-1}\mathbf b$ is $\mathbf z$ shifted by a known vector. The mean of $\mathbf z$ is $\boldsymbol\mu_a - CB^{-1}\boldsymbol\mu_b$; its covariance is $A - CB^{-1}C^\top - CB^{-1}C^\top + CB^{-1}BB^{-1}C^\top = A - CB^{-1}C^\top$. $\qquad\blacksquare$

**Claim (GP regression).** Under G1–G3, for test inputs with kernel matrices $K_\ast$ (test against training) and $K_{\ast\ast}$ (test against test),

$$\mathbf f_\ast \mid \mathbf y \sim \mathcal N\big(K_\ast K_y^{-1}\mathbf y,\ K_{\ast\ast} - K_\ast K_y^{-1}K_\ast^\top\big),$$

and a new observation at $x_\ast$ has this mean and the variance increased by $\sigma^2$.

*Derivation.* $\mathbf y = \mathbf f + \boldsymbol\varepsilon$ is a sum of independent normal vectors, so $(\mathbf f_\ast, \mathbf y)$ is jointly normal with zero mean, $\mathrm{Cov}(\mathbf y) = K + \sigma^2I = K_y$, $\mathrm{Cov}(\mathbf f_\ast, \mathbf y) = \mathrm{Cov}(\mathbf f_\ast, \mathbf f) = K_\ast$ (the noise is independent of $f$) and $\mathrm{Cov}(\mathbf f_\ast) = K_{\ast\ast}$. Apply the lemma with $\mathbf a = \mathbf f_\ast$, $\mathbf b = \mathbf y$. $\qquad\blacksquare$

**Reading it.**

- The mean is linear in the data, $\sum_i w_i(x_\ast)\,y_i$ with $\mathbf w = K_y^{-1}\mathbf k_\ast$, and equally a sum of kernels centred on the data, $\sum_i \alpha_i\,k(x_\ast, x_i)$.
- The variance does not contain $\mathbf y$. It depends on where the inputs are, not on what was measured there.
- The variance is the prior variance minus a non-negative term. Far from all data $\mathbf k_\ast \to 0$: the prediction returns to the prior mean with the prior variance.
- As $\sigma \to 0$ the mean interpolates the data and the variance vanishes at the training inputs.
- Computation: factorise $K_y = LL^\top$ once, at a cost of $N^3/3$ operations and $N^2$ numbers of storage; every prediction is then a pair of triangular solves. $K_y^{-1}$ is never formed.

> **Why?** The posterior variance does not depend on the observed values. Explain why that is convenient when planning where to measure, and why it is also a warning about what the variance can know.

## 4. Kernels, smoothness and the function space behind them

A function $k$ is a valid kernel if every matrix $\big(k(x_i, x_j)\big)$ is symmetric and positive semi-definite. Sums and products of kernels are kernels; so is $\boldsymbol\phi(x)^\top V_0\boldsymbol\phi(x')$ for any features. A kernel that depends only on $x - x'$ is **stationary**. With $r = \lvert x - x'\rvert/\ell$:

| Kernel | $k/s^2$ | Near $r = 0$ | Sample paths |
|---|---|---|---|
| squared exponential | $e^{-r^2/2}$ | $1 - r^2/2$ | infinitely differentiable |
| Matérn $\nu = 5/2$ | $(1 + \sqrt5 r + \tfrac53r^2)e^{-\sqrt5 r}$ | $1 - \tfrac56r^2$ | twice differentiable |
| Matérn $\nu = 1/2$ (exponential) | $e^{-r}$ | $1 - r$ | continuous, not differentiable |

The behaviour at the origin sets the roughness: $\mathbb E\big[(f(x + h) - f(x))^2\big] = 2\big(k(0) - k(h)\big)$. If $k$ is twice differentiable at 0 the process has a derivative in mean square, with variance $-k''(0)$: $s^2/\ell^2$ for the squared exponential. The length-scale says how far the correlation reaches; the smoothness says what the function does between neighbouring points. Both are prior assumptions with consequences for the posterior variance.

**The reproducing-kernel Hilbert space.** Let $k(x, x') = \sum_i \lambda_i\,\varphi_i(x)\varphi_i(x')$ with orthonormal eigenfunctions (Mercer). $\mathcal H$ is the set of functions $f = \sum_i f_i\varphi_i$ with $\lVert f\rVert_{\mathcal H}^2 = \sum_i f_i^2/\lambda_i < \infty$. It contains every $k(\cdot, x)$, and $\langle f, k(\cdot, x)\rangle_{\mathcal H} = f(x)$ (the reproducing property).

**Claim (representer).** The posterior mean $m(x) = \sum_i\alpha_i\,k(x, x_i)$ minimises $J[f] = \sigma^{-2}\sum_i\big(y_i - f(x_i)\big)^2 + \lVert f\rVert_{\mathcal H}^2$ over $\mathcal H$.

*Derivation.* Write $f = f_\parallel + f_\perp$ with $f_\parallel$ in the span of the $k(\cdot, x_i)$ and $f_\perp$ orthogonal to it. Then $f_\perp(x_i) = \langle f_\perp, k(\cdot, x_i)\rangle = 0$: the data term does not see $f_\perp$, while the norm grows by $\lVert f_\perp\rVert^2$. So the minimiser is $f = \sum_i c_i\,k(\cdot, x_i)$, with $\lVert f\rVert_{\mathcal H}^2 = \mathbf c^\top K\mathbf c$ by the reproducing property. $J = \lVert\mathbf y - K\mathbf c\rVert^2/\sigma^2 + \mathbf c^\top K\mathbf c$ has gradient $2K\big[(K + \sigma^2I)\mathbf c - \mathbf y\big]/\sigma^2$, which vanishes at $\mathbf c = K_y^{-1}\mathbf y = \boldsymbol\alpha$. $\qquad\blacksquare$

The posterior mean is therefore kernel ridge regression: the ridge estimate of Week 1.9 in the coordinates $f_i/\sqrt{\lambda_i}$, which are the weights of Result 1 with a unit normal prior. The norm penalises components along eigenfunctions with small eigenvalues, which for a stationary kernel are the rapidly oscillating ones. The posterior mean lies in $\mathcal H$; the samples of the process do not when infinitely many $\lambda_i$ are non-zero (their expected squared norm is $\sum_i 1 = \infty$). The mean is smoother than any function the prior considers typical.

## 5. Result 3: the marginal likelihood and what it selects

**Claim.** Under G1 and G2,

$$\log p(\mathbf y \mid \theta) = \underbrace{-\tfrac12\mathbf y^\top K_y^{-1}\mathbf y}_{\text{fit}}\ \underbrace{-\,\tfrac12\log\lvert K_y\rvert}_{\text{complexity}}\ -\ \tfrac N2\log 2\pi, \qquad \frac{\partial\log p}{\partial\theta_j} = \tfrac12\,\mathrm{tr}\Big[\big(\boldsymbol\alpha\boldsymbol\alpha^\top - K_y^{-1}\big)\frac{\partial K_y}{\partial\theta_j}\Big] .$$

At a stationary point with respect to $\sigma^2$, and with respect to an overall scale of $K_y$ respectively,

$$\sigma^2 = \frac{\lVert\mathbf y - \mathbf m\rVert^2}{N - \gamma}, \quad \gamma = \mathrm{tr}\big(KK_y^{-1}\big); \qquad\qquad \mathbf y^\top K_y^{-1}\mathbf y = N .$$

*Derivation.* $\mathbf y \sim \mathcal N(0, K_y)$, which gives the density. For the gradient use $\partial K_y^{-1} = -K_y^{-1}(\partial K_y)K_y^{-1}$ and $\partial\log\lvert K_y\rvert = \mathrm{tr}(K_y^{-1}\partial K_y)$: the fit term gives $\tfrac12\boldsymbol\alpha^\top(\partial K_y)\boldsymbol\alpha = \tfrac12\mathrm{tr}(\boldsymbol\alpha\boldsymbol\alpha^\top\partial K_y)$. For $\sigma^2$, $\partial K_y/\partial\sigma^2 = I$, so the condition is $\boldsymbol\alpha^\top\boldsymbol\alpha = \mathrm{tr}K_y^{-1}$. The residual of the posterior mean at the training inputs is $\mathbf y - KK_y^{-1}\mathbf y = \sigma^2\boldsymbol\alpha$, and $N - \gamma = \mathrm{tr}(I - KK_y^{-1}) = \sigma^2\,\mathrm{tr}K_y^{-1}$. Hence $\lVert\mathbf y - \mathbf m\rVert^2/(N - \gamma) = \sigma^4\boldsymbol\alpha^\top\boldsymbol\alpha/(\sigma^2\mathrm{tr}K_y^{-1}) = \sigma^2$. For a scale, $K_y = c\tilde K$ has $\partial K_y/\partial c = K_y/c$, and the condition is $\boldsymbol\alpha^\top K_y\boldsymbol\alpha - \mathrm{tr}I = 0$. $\qquad\blacksquare$

**Link to Week 1.9.** There the evidence was $\mathbf y \sim \mathcal N(X\mathbf m_0, \Sigma + XV_0X^\top)$: the same density with $K = XV_0X^\top$. The noise estimate $\text{RSS}/(N - \gamma)$ is the same formula, now for any kernel, and $\gamma = \sum_i\kappa_i/(\kappa_i + \sigma^2)$ over the eigenvalues $\kappa_i$ of $K$ counts the directions of data space in which the prior variance exceeds the noise. The condition on the prior precision, $a = \gamma/\mathbf m_N^\top\mathbf m_N$, is the stationarity condition for the scale of $K$ alone, $\boldsymbol\alpha^\top K\boldsymbol\alpha = \gamma$, written in weight space ($\boldsymbol\alpha^\top K\boldsymbol\alpha = a\,\mathbf m_N^\top\mathbf m_N$ for $V_0 = a^{-1}I$).

**What it means.** The fit term rewards kernels under which the observed $\mathbf y$ is a typical vector. The complexity term is, up to a constant, minus the log volume of the region where the model puts its probability (the volume of the ellipsoid of $\mathcal N(0, K_y)$ is proportional to $\lvert K_y\rvert^{1/2}$). A short length-scale can produce almost any data, so its volume is large and each data set gets little density; a long one produces few data sets and gets high density only if the data are among them. Maximising the sum is the Occam factor of Week 1.9, with the length-scale in the role of the polynomial degree.

Three cautions. Maximising over $\theta$ and then conditioning on the maximiser is empirical Bayes (Week 1.10): the uncertainty of $\theta$ is not in the posterior variance. The surface can have several local maxima, each a different reading of the data ("short length-scale, little noise" against "long length-scale, much noise"). And on densely sampled data amplitude and length-scale are partly confounded: the likelihood is nearly flat along a ridge where both grow together, so $\hat s$ and $\hat\ell$ individually can be poorly determined while predictions inside the data hardly change.

> **Why?** At a maximum over an overall scale, $\mathbf y^\top K_y^{-1}\mathbf y = N$ whatever the kernel family. Why does that make the "chi-square of the training data" useless as a check of a GP fitted by marginal likelihood, and which check remains informative?

## 6. Result 4: kriging and Kalman smoothing

**Claim (kriging).** (a) Among all predictors of $f_\ast$ that are linear in the data, $\hat f_\ast = \mathbf w^\top\mathbf y$, the mean squared error is smallest for $\mathbf w = K_y^{-1}\mathbf k_\ast$, and equals $k_{\ast\ast} - \mathbf k_\ast^\top K_y^{-1}\mathbf k_\ast$. Only means and covariances are assumed, not normality. This is *simple kriging*. (b) If the mean is an unknown constant and the predictor is required to be unbiased, $\mathbf 1^\top\mathbf w = 1$, the weights solve $K_y\mathbf w + \lambda\mathbf 1 = \mathbf k_\ast$ (*ordinary kriging*), and they are the limit $b \to \infty$ of the GP weights for the kernel $k + b^2$.

*Derivation.* (a) $\mathbb E\big[(f_\ast - \mathbf w^\top\mathbf y)^2\big] = k_{\ast\ast} - 2\mathbf w^\top\mathbf k_\ast + \mathbf w^\top K_y\mathbf w$, a convex quadratic with gradient $2(K_y\mathbf w - \mathbf k_\ast)$. Substituting the minimiser gives the error. (b) Minimising the same quadratic with a Lagrange term $2\lambda(\mathbf 1^\top\mathbf w - 1)$ gives the stated system, so $\mathbf w = K_y^{-1}(\mathbf k_\ast - \lambda\mathbf 1)$ and, from the constraint, with $\mathbf u = K_y^{-1}\mathbf 1$ and $S = \mathbf 1^\top\mathbf u$: $\mathbf w = K_y^{-1}\mathbf k_\ast + \mathbf u\,(1 - \mathbf u^\top\mathbf k_\ast)/S$. For the kernel $k + b^2$ the GP weights are $(K_y + b^2\mathbf 1\mathbf 1^\top)^{-1}(\mathbf k_\ast + b^2\mathbf 1)$. By the Sherman–Morrison formula the inverse is $K_y^{-1} - b^2\mathbf u\mathbf u^\top/(1 + b^2S)$, and the product is $K_y^{-1}\mathbf k_\ast + \mathbf u\,b^2(1 - \mathbf u^\top\mathbf k_\ast)/(1 + b^2S)$, which tends to the ordinary-kriging weights. $\qquad\blacksquare$

Kriging is GP regression derived as a best linear unbiased predictor. Geostatistics parametrises the same second moments by the semivariogram, $\tfrac12\mathbb E\big[(f(x + h) - f(x))^2\big] = k(0) - k(h)$, estimated from data (Week 2.2). Normality adds the statement that the conditional distribution is normal, so that the kriging variance yields intervals.

**Claim (Kalman smoothing).** For sorted times $t_1 < \dots < t_n$, the recursion $f_1 \sim \mathcal N(0, s^2)$, $f_k = a_kf_{k-1} + q_k$ with $a_k = e^{-(t_k - t_{k-1})/\ell}$ and independent $q_k \sim \mathcal N\big(0, s^2(1 - a_k^2)\big)$ generates exactly the GP with the exponential kernel $s^2e^{-\lvert t - t'\rvert/\ell}$. The Kalman filter and smoother for this recursion therefore return the GP posterior and the marginal likelihood, at a cost proportional to $n$.

*Derivation.* By induction $\mathbb V[f_k] = a_k^2s^2 + s^2(1 - a_k^2) = s^2$. For $i < j$, unrolling gives $f_j = \big(\prod_{m = i+1}^{j}a_m\big)f_i$ plus terms independent of $f_i$, so $\mathrm{Cov}(f_j, f_i) = s^2\prod_m a_m = s^2e^{-(t_j - t_i)/\ell}$. Both constructions are zero-mean normal vectors with the same covariance, hence the same distribution; adding the same independent noise gives the same joint distribution of $(\mathbf f, \mathbf y)$ and the same conditional. The filter and smoother compute that conditional by exact recursive conditioning (Week 2.5 derives them). $\qquad\blacksquare$

The property used is the **Markov** property: given $f_k$, past and future are independent, because $k(t_i, t_j) = k(t_i, t_k)\,k(t_k, t_j)/s^2$ for $t_i < t_k < t_j$. Equivalently $K^{-1}$ is tridiagonal. A Matérn kernel with $\nu = p + \tfrac12$ is Markov in a state of $p + 1$ components (the function and $p$ derivatives); the squared exponential is the limit $\nu \to \infty$ and has no finite state. In two or more dimensions there is no ordering of the inputs and no such recursion: the cubic cost is a property of scattered spatial data, which Week 2.2 addresses.

## 7. Validating a GP

Leave-one-out predictions need no refitting (problem P5): $y_i - \mu_{-i} = \alpha_i/[K_y^{-1}]_{ii}$ and $\sigma_{-i}^2 = 1/[K_y^{-1}]_{ii}$. Together with held-out data, the tools are those of Week 1.11: coverage, PIT, log score and CRPS of the predictive distributions. They test what sections 3 and 5 cannot: whether the kernel family, not just its parameters, suits the function.

## 8. Worked example

A panel is read twice during a flight. After removing the trend with sun angle, the band depth deviates by $y = (+0.20, -0.10)$ % at $t = (0, 20)$ min. **Assumed for illustration:** exponential kernel with $s = 0.30$ %, $\ell = 30$ min; noise $\sigma = 0.05$ %.

1. $k(20) = 0.09\,e^{-2/3} = 0.04621$, so $K_y = \begin{pmatrix}0.0925 & 0.04621\\ 0.04621 & 0.0925\end{pmatrix}$ with determinant 0.006421, and $\boldsymbol\alpha = (3.601, -2.880)$.
2. At $t = 10$: $\mathbf k_\ast = 0.09\,e^{-1/3}(1, 1) = 0.06449\,(1, 1)$. Mean $0.06449 \times (3.601 - 2.880) = 0.046$. Variance $0.09 - 0.06449^2 \times 14.42 = 0.0300$ (14.42 is the sum of the entries of $K_y^{-1}$): standard deviation 0.173 %. Two readings 20 min apart do not keep the depth within the 0.147 % of Week 1.7 between them.
3. At $t = 40$: $\mathbf k_\ast = (0.02372, 0.04621)$, mean $-0.048$, standard deviation 0.259 %: most of the way back to the prior's 0.30.
4. Design, which needs no data (the variance does not contain $\mathbf y$): the mid-point standard deviation is 0.147 % for readings 13.9 min apart. A single reading is good to 0.147 % for 3.7 min.
5. Marginal likelihood: fit $-0.504$, complexity $+2.524$, constant $-1.838$, total $0.182$. A kernel without correlation between the two readings gives 0.272: readings of opposite sign are slightly better explained without it. The difference of 0.09 says that two points carry almost no information about $\ell$; here $\gamma = 1.93$ of 2.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| G1, the kernel family | Too smooth a prior gives intervals that are too narrow between the data; too rough a prior, slow convergence and wide intervals. Neither is visible in the posterior itself (section 7) |
| G1, stationarity | One amplitude and length-scale for the whole domain: under-covers where the function varies most |
| G1, zero mean | Predictions are pulled to zero away from the data: subtract a mean, add a parametric part to the kernel, or use the flat-prior limit of section 6 |
| G2, independent noise of equal variance | Correlated noise is attributed to the function; unequal noise needs $\mathrm{diag}(\sigma_i^2)$ (Week 2.2) |
| G2, normal noise | Outliers pull the mean; no closed form for other likelihoods |
| G3, known hyperparameters | Plug-in intervals are too narrow when the data span few length-scales |
| Size | $N^3$ time, $N^2$ memory: about $10^4$ points for exact inference in more than one dimension |

## 10. Common misconceptions

1. *"A GP is non-parametric, so it makes no assumptions."* The kernel is the assumption: smoothness, length-scale, stationarity. It is a parametric statement about second moments.
2. *"The posterior mean is a typical function under the posterior."* It is smoother than every sample; for plausible functions, draw samples.
3. *"The squared exponential is the safe default."* It asserts infinite differentiability, and with few data its intervals can be far too narrow (lab, A6).
4. *"The predictive variance grows away from the data, so extrapolation is safe."* It grows to the prior variance, which is only as right as the kernel.
5. *"Kriging and GP regression are different methods."* The same predictor and variance; different names for the covariance and different habits for estimating it.
6. *"The fitted length-scale is a property of the function."* It is a property of function, design and kernel family together, and is weakly determined unless the data span many length-scales.

## 11. Summary

| Result | Statement | Needs |
|---|---|---|
| Weight space = function space | $k = \boldsymbol\phi^\top V_0\boldsymbol\phi'$; same predictive | linear-Gaussian model |
| Conditioning | $\mathbf a \mid \mathbf b \sim \mathcal N\big(\boldsymbol\mu_a + CB^{-1}(\mathbf b - \boldsymbol\mu_b), A - CB^{-1}C^\top\big)$ | joint normality |
| GP posterior | mean $\mathbf k_\ast^\top K_y^{-1}\mathbf y$, variance $k_{\ast\ast} - \mathbf k_\ast^\top K_y^{-1}\mathbf k_\ast$ | G1–G3 |
| Representer | posterior mean = kernel ridge regression | same |
| Marginal likelihood | fit $-\tfrac12\mathbf y^\top K_y^{-1}\mathbf y$, complexity $-\tfrac12\log\lvert K_y\rvert$ | G1, G2 |
| At its maximum | $\sigma^2 = \text{RSS}/(N - \gamma)$; $\mathbf y^\top K_y^{-1}\mathbf y = N$ | free noise; free scale |
| Kriging | best linear predictor = GP mean; ordinary kriging = flat prior on a constant | second moments |
| Kalman smoothing | exponential kernel = first-order Markov recursion; cost $\propto n$ | one dimension, Markov kernel |
| Leave-one-out | $y_i - \mu_{-i} = \alpha_i/[K_y^{-1}]_{ii}$, $\sigma_{-i}^2 = 1/[K_y^{-1}]_{ii}$ | fixed hyperparameters |

## 12. Cross-checks

- Weight-space and function-space views, the posterior, the marginal likelihood and its gradient, leave-one-out: Rasmussen & Williams, *Gaussian Processes for Machine Learning*, chapters 2 and 5.
- Kernels, Mercer's theorem, smoothness of sample paths: the same book, chapter 4; the reproducing-kernel Hilbert space and the representer theorem, chapter 6.
- State-space form of Matérn processes: the same book, appendix B; Särkkä, *Bayesian Filtering and Smoothing*, for the filter and smoother.
- Kriging as best linear unbiased prediction, and what dense data can and cannot determine about the kernel: Stein, *Interpolation of Spatial Data: Some Theory for Kriging*; Cressie, *Statistics for Spatial Data*.
- Gaussian processes in Earth observation: Camps-Valls et al., IEEE Geoscience and Remote Sensing Magazine (2016).
- Numbers of this week: `tests/test_solutions.py` in this folder.
