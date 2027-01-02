# Week 3.4 — The function-space view: NNGP, NTK, linearised networks

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 14. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f(x;\theta)$ network output (a scalar), $\theta \in \mathbb R^P$ all weights; $X = (x_1, \dots, x_N)$ training inputs, $\mathbf y$ targets, $\mathbf f(\theta) \in \mathbb R^N$ the outputs at the training inputs; $J(x) = \partial f(x;\theta)/\partial\theta$ a row of $P$ derivatives, $J$ the $N \times P$ Jacobian at the training inputs, $J_\ast$ at test inputs, evaluated at the weights named in the text; $\sigma$ noise standard deviation; prior $\theta \sim \mathcal N(\mu_0, a^{-1}I)$ with precision $a$; $\hat\theta$ the MAP estimate, $\hat{\mathbf f} = \mathbf f(\hat\theta)$; $\Sigma$ the Gauss–Newton Laplace covariance; $m$ width of the hidden layer, $\phi$ activation, $s_w, s_b, s_v$ weight scales; $k(x, x') = s_b^2 + s_w^2\,x\cdot x'$ the covariance of a pre-activation, $k_{11}, k_{22}, k_{12}$ its values at $(x, x)$, $(x', x')$, $(x, x')$, and $\cos\vartheta = k_{12}/\sqrt{k_{11}k_{22}}$; $K(x, x')$ the NNGP kernel and $\Theta(x, x')$ the neural tangent kernel, the same letters for their matrices on the training inputs, with $K_\ast, \Theta_\ast$ (test against training) and $K_{\ast\ast}, \Theta_{\ast\ast}$ (test against test); $\hat\Theta_\theta(x, x') = J(x;\theta)J(x';\theta)^\top$ the empirical tangent kernel; $\theta_0$ initial weights, $f_0 = f(\cdot\,;\theta_0)$; $A = \Theta_\ast(\Theta + \sigma^2I)^{-1}$.

## 1. The problem

A posterior over the weights of a network is an object nobody wants. It lives in a space with symmetries (permute two hidden units, rescale two layers against each other) and with thousands of directions that the data do not touch; Week 3.3 showed how hard it is to approximate. What is wanted is a distribution over the *function*. This week takes the two tools that give one in closed form, Bayesian linear regression (Week 1.9) and Gaussian processes (Week 2.1), and shows where a network is one of them: exactly, when it is replaced by its linearisation in the weights; in a limit, when its width grows. Three objects of current practice are then the same calculation: the linearised Laplace approximation, the neural tangent kernel, and an ensemble of networks trained from different initialisations. The week also keeps a ledger of which statements are identities, which are limit theorems, and which are observations about finite networks (section 9).

## 2. Result 1: the Gauss–Newton Laplace approximation is the posterior of the linearised network

Week 1.14 gave the Hessian of the negative log likelihood of a model with outputs $\mathbf f(\theta)$ and normal noise as $J^\top J/\sigma^2 - \sigma^{-2}\sum_i(y_i - f_i)\nabla^2_\theta f_i$, and called the first term the Gauss–Newton matrix. The **Gauss–Newton Laplace approximation** keeps only that term: $\mathcal N(\hat\theta, \Sigma)$ with $\Sigma = \big(aI + J^\top J/\sigma^2\big)^{-1}$, $J$ evaluated at $\hat\theta$. The **linearised network** at $\hat\theta$ is $f_\text{lin}(x;\theta) = f(x;\hat\theta) + J(x)(\theta - \hat\theta)$.

**Assumptions.** **L1** $y_i = f(x_i;\theta) + \varepsilon_i$ with independent $\varepsilon_i \sim \mathcal N(0, \sigma^2)$, $\sigma$ known. **L2** $\theta \sim \mathcal N(\mu_0, a^{-1}I)$. **L3** $f$ is differentiable in $\theta$ and $\hat\theta$ is a stationary point of the log posterior.

**Claim.** The posterior of the model L1–L2 with $f$ replaced by $f_\text{lin}$ is exactly $\mathcal N(\hat\theta, \Sigma)$.

*Derivation.* With $f_\text{lin}$ the observation equation is $\tilde{\mathbf y} = J\theta + \boldsymbol\varepsilon$ with $\tilde{\mathbf y} = \mathbf y - \hat{\mathbf f} + J\hat\theta$, a vector of known numbers. This is Bayesian linear regression with design matrix $J$ (Week 1.9, B1–B3), so the posterior is normal with

$$V_N = \big(aI + J^\top J/\sigma^2\big)^{-1} = \Sigma, \qquad \mathbf m_N = \Sigma\big(a\mu_0 + J^\top\tilde{\mathbf y}/\sigma^2\big) .$$

The gradient of the network's log posterior, $J^\top(\mathbf y - \mathbf f)/\sigma^2 - a(\theta - \mu_0)$, vanishes at $\hat\theta$ by L3: $J^\top(\mathbf y - \hat{\mathbf f})/\sigma^2 = a(\hat\theta - \mu_0)$. Hence $a\mu_0 + J^\top\tilde{\mathbf y}/\sigma^2 = a\mu_0 + a(\hat\theta - \mu_0) + J^\top J\hat\theta/\sigma^2 = \Sigma^{-1}\hat\theta$, and $\mathbf m_N = \hat\theta$. $\qquad\blacksquare$

**What it means.**

- There are two models, the network and its linearisation. They agree at $\hat\theta$ in value and slope. The Gauss–Newton matrix is not a convenient approximation of the first model's curvature; it is the exact curvature of the second.
- Only the mean used stationarity. If training stopped with gradient $\mathbf g \ne 0$ of the negative log posterior, the linearised model's posterior mean is $\hat\theta - \Sigma\mathbf g$ (lab, Part B).
- For another likelihood replace $1/\sigma^2$ by $\Lambda_i = -\partial^2\log p(y_i \mid f)/\partial f^2$ at $\hat f_i$: the claim then holds for the linearised network with the log likelihood expanded to second order in $f$. The linearised network with the exact likelihood is a generalised linear model in the features $J(x)$, which is where the name **GLM predictive** comes from.
- The effective number of parameters (Week 1.9) is $\gamma = \mathrm{tr}\big(J^\top J\,\Sigma\big)/\sigma^2 = P - a\,\mathrm{tr}\,\Sigma$. Since $J^\top J$ has rank at most $N$, at least $P - N$ directions of weight space have posterior variance exactly $a^{-1}$: the prior's.

## 3. Result 2: the GLM predictive distribution

**Claim.** Under L1–L3, with $\Sigma$ as above:

(a) $f_\text{lin}(x_\ast) \mid \mathbf y \sim \mathcal N\big(f(x_\ast;\hat\theta),\ J_\ast\Sigma J_\ast^\top\big)$, and a new observation has this mean and variance $J_\ast\Sigma J_\ast^\top + \sigma^2$.

(b) With the kernel $c(x, x') = a^{-1}J(x)J(x')^\top = a^{-1}\hat\Theta_{\hat\theta}(x, x')$, its matrix $C$ on the training inputs and $\mathbf c_\ast$, $c_{\ast\ast}$ as in Week 2.1,

$$J_\ast\Sigma J_\ast^\top = c_{\ast\ast} - \mathbf c_\ast^\top\big(C + \sigma^2I\big)^{-1}\mathbf c_\ast .$$

(c) The GLM predictive is the posterior of a Gaussian process with kernel $c$ and prior mean function $m_0(x) = f(x;\hat\theta) - J(x)(\hat\theta - \mu_0)$.

*Derivation.* (a) $f_\text{lin}(x_\ast;\theta) = f(x_\ast;\hat\theta) + J_\ast(\theta - \hat\theta)$ is a linear function of $\theta \sim \mathcal N(\hat\theta, \Sigma)$ (Result 1); the noise of a new observation is independent of it.

(b) Write $D = C + \sigma^2I = a^{-1}JJ^\top + \sigma^2I$. Then

$$\big(aI + J^\top J/\sigma^2\big)\big(a^{-1}I - a^{-2}J^\top D^{-1}J\big) = I + a^{-1}J^\top\Big[\frac{I}{\sigma^2} - D^{-1} - \frac{a^{-1}JJ^\top D^{-1}}{\sigma^2}\Big]J = I + a^{-1}J^\top\Big[\frac{D - \sigma^2I - a^{-1}JJ^\top}{\sigma^2}\Big]D^{-1}J = I,$$

so $\Sigma = a^{-1}I - a^{-2}J^\top D^{-1}J$. Sandwiching with $J_\ast$: $J_\ast\Sigma J_\ast^\top = a^{-1}J_\ast J_\ast^\top - (a^{-1}J_\ast J^\top)D^{-1}(a^{-1}JJ_\ast^\top)$, which is the claim. It is Result 1 of Week 2.1 with features $\boldsymbol\phi(x) = J(x)^\top$ and $V_0 = a^{-1}I$.

(c) Under the prior, $f_\text{lin}(x;\theta) = f(x;\hat\theta) + J(x)(\theta - \hat\theta)$ has mean $m_0(x)$ and covariance $c$, and is a linear map of a normal vector: a Gaussian process. Its posterior variance is (b). For the mean, multiply the stationarity condition by $a^{-1}J$ from the left: $J(\hat\theta - \mu_0) = C(\mathbf y - \hat{\mathbf f})/\sigma^2$, so $\mathbf y - m_0(X) = (\mathbf y - \hat{\mathbf f}) + C(\mathbf y - \hat{\mathbf f})/\sigma^2 = D(\mathbf y - \hat{\mathbf f})/\sigma^2$. The GP posterior mean is $m_0(x_\ast) + \mathbf c_\ast^\top D^{-1}\big(\mathbf y - m_0(X)\big) = m_0(x_\ast) + a^{-1}J_\ast J^\top(\mathbf y - \hat{\mathbf f})/\sigma^2 = m_0(x_\ast) + J_\ast(\hat\theta - \mu_0) = f(x_\ast;\hat\theta)$. $\qquad\blacksquare$

**What it means.**

- The linearised Laplace approximation *is* Gaussian-process regression. Its kernel is the tangent kernel of the trained network, scaled by the prior variance. Everything Week 2.1 said about a GP applies: the variance is the prior variance $a^{-1}\lVert J(x_\ast)\rVert^2$ minus what the data removed, and it is only as right as the kernel.
- Unlike a GP with a fixed kernel, the variance depends on the observed values, through $\hat\theta$.
- Form (a) costs $P^3$ and form (b) $N^3$. Neither is affordable for a large network on a large data set; Week 3.5 deals with that.
- $J_\ast\Sigma J_\ast^\top$ is the law of propagation of Week 1.1 with the weights as input quantities and $J_\ast$ as sensitivity coefficients.

## 4. Linearised against sampled

The other way to use $\mathcal N(\hat\theta, \Sigma)$ is to draw weights from it and evaluate the network itself. In Week 1.1 that was the safer choice: when first-order propagation and Monte Carlo disagreed, Monte Carlo was right. Here it is the wrong one, and the reason is specific. $\Sigma$ is not a covariance that was measured and then propagated; it was *derived* under the linear model. In the directions where $J^\top J$ vanishes it says "prior variance", because in the linear model those directions do nothing at the training inputs. In the network they do: $f(x;\hat\theta + \delta) = \hat f + J\delta + \tfrac12\delta^\top\nabla^2f\,\delta + \dots$, and draws with $\lVert\delta\rVert^2$ of order $P/a$ are far outside the region where the third term is small. The sampled predictive acquires a bias $\tfrac12\mathrm{tr}(\nabla^2 f\,\Sigma)$ and a spread that the data never constrained.

In the lab (50 erf units, 150 weights, $a = 1$, 20 points, $\sigma = 0.2$) the data determine $\gamma = 3.9$ parameters and 144 directions keep their prior variance to within 0.1 %. The linearised predictive has a standard deviation of 0.087 at the training inputs and its mean misses the data by an rms of 0.156. Sampling gives 1.65 and 0.41; the prior's standard deviation there is 1.69. The sampled predictive has nearly returned to the prior. This **under-fitting** of the sampled Gauss–Newton Laplace approximation is the observation of Immer, Korzepa & Bauer; the mechanism above explains it, but it is an observation, with no theorem that says how large it must be.

> **Why?** The Gauss–Newton posterior is as wide as the prior in all but a few directions. The linearised predictive is nevertheless sharp at the training inputs, and the sampled one is not. Explain both from the null space of $J$.

## 5. Result 3: the prior over functions of a wide network (NNGP)

**Assumptions.** **N1** One hidden layer: $f(x;\theta) = \dfrac{s_v}{\sqrt m}\sum_{j=1}^m v_j\,\phi\big(z_j(x)\big)$, $z_j(x) = s_w\,\mathbf w_j\cdot x + s_b b_j$. **N2** All $w$, $b$, $v$ are independent standard normal variables. This is the **NTK parametrisation**; it is the same prior as weights with variances $s_w^2$, $s_b^2$ and $s_v^2/m$. **N3** $\mathbb E[\phi(z)^4] < \infty$ for normal $z$.

**Claim.** (a) For every $m$, $\mathbb E f(x) = 0$ and

$$\mathrm{Cov}\big(f(x), f(x')\big) = K(x, x') = s_v^2\,\mathbb E\big[\phi(z)\phi(z')\big], \qquad (z, z') \sim \mathcal N\left(0, \begin{pmatrix}k_{11} & k_{12}\\ k_{12} & k_{22}\end{pmatrix}\right) .$$

(b) As $m \to \infty$ the joint distribution of $f$ at any finite set of inputs tends to that of $\mathcal{GP}(0, K)$. (c) At finite $m$ the excess kurtosis of $f(x)$ is $\big(3\,\mathbb E[\phi^4]/\mathbb E[\phi^2]^2 - 3\big)/m$: for ReLU, $15/m$. (d) For ReLU, $\mathbb E[\phi(z)\phi(z')] = \dfrac{\sqrt{k_{11}k_{22}}}{2\pi}\big(\sin\vartheta + (\pi - \vartheta)\cos\vartheta\big)$, the **arc-cosine kernel** of order 1.

*Derivation.* (a) $z_j(x)$ is linear in the normal variables $(\mathbf w_j, b_j)$: across inputs the $z_j$ are jointly normal with covariance $s_w^2\,x\cdot x' + s_b^2 = k(x, x')$, and they are independent across $j$. So $f$ is a sum of $m$ independent, identically distributed terms $t_j(x) = (s_v/\sqrt m)\,v_j\phi(z_j(x))$. Each has mean zero, because $v_j$ has mean zero and is independent of $z_j$. For the same reason $\mathbb E[t_j(x)t_l(x')] = 0$ for $j \ne l$, and $\mathbb E[t_j(x)t_j(x')] = (s_v^2/m)\,\mathbb E[v_j^2]\,\mathbb E[\phi(z_j)\phi(z_j')]$. Summing $m$ equal terms removes the $1/m$. (b) For inputs $x_1, \dots, x_n$ and any coefficients $c_i$, $\sum_i c_if(x_i) = m^{-1/2}\sum_j u_j$ with independent, identically distributed $u_j$ of zero mean and finite variance. The central limit theorem makes every such combination normal in the limit, which is joint normality (Cramér–Wold). (c) Fourth cumulants of independent terms add: $m \cdot (s_v^4/m^2)\big(\mathbb E[v^4]\,\mathbb E[\phi^4] - 3\,\mathbb E[\phi^2]^2\big)$ with $\mathbb E[v^4] = 3$; divide by the squared variance $s_v^4\,\mathbb E[\phi^2]^2$. For ReLU and $z \sim \mathcal N(0, k)$, $\mathbb E[\phi^2] = k/2$ and $\mathbb E[\phi^4] = 3k^2/2$: $(3 \cdot 6 - 3)/m$. (d) is quoted (Cho & Saul); at $\vartheta = 0$ it gives $k/2$ and at $\vartheta = \pi/2$ the product of the means, $\sqrt{k_{11}k_{22}}/2\pi$, as it must. $\qquad\blacksquare$

**Deeper networks (statement).** With pre-activation kernels $k^{(1)} = k$ and $k^{(\ell+1)}(x, x') = s_b^2 + s_w^2\,\mathbb E\big[\phi(u)\phi(u')\big]$, $(u, u') \sim \mathcal N(0, k^{(\ell)})$ at the two inputs, the output of a network with $L$ hidden layers tends to a Gaussian process with kernel $s_v^2\,\mathbb E_{k^{(L)}}[\phi\phi']$ as all hidden widths tend to infinity (Neal for one layer; Lee et al. and Matthews et al. for many). Result 3 is one step of this recursion.

**What it means.** For the infinitely wide network the exact Bayesian posterior over functions is GP regression with the kernel $K$ (Week 2.1): no weights, no approximation. The covariance is right at every width; the limit is needed for normality, and without normality conditioning has no closed form. The kernel is fixed by architecture and scales. Nothing in it adapts to the data: the infinitely wide Bayesian network does not learn features.

## 6. Result 4: the neural tangent kernel

**Claim.** Under N1–N3, with $\phi'$ the derivative of the activation and $\mathbb E[\phi'(z)^4] < \infty$:

(a) $\hat\Theta_\theta(x, x') = \dfrac{s_v^2}{m}\sum_{j=1}^m\Big[\phi(z_j)\phi(z_j') + v_j^2\,\phi'(z_j)\phi'(z_j')\,k(x, x')\Big]$.

(b) At a draw $\theta_0$ from the prior, $\mathbb E\,\hat\Theta_{\theta_0} = \Theta$ at every width, and $\hat\Theta_{\theta_0} \to \Theta$ in probability as $m \to \infty$ with fluctuations of order $m^{-1/2}$, where

$$\Theta(x, x') = K(x, x') + s_v^2\,k(x, x')\,\mathbb E\big[\phi'(z)\phi'(z')\big] .$$

(c) For ReLU, $\mathbb E[\phi'(z)\phi'(z')] = (\pi - \vartheta)/2\pi$.

*Derivation.* (a) With $c = s_v/\sqrt m$: $\partial f/\partial v_j = c\,\phi(z_j)$, $\partial f/\partial\mathbf w_j = c\,v_j\phi'(z_j)\,s_w x$, $\partial f/\partial b_j = c\,v_j\phi'(z_j)\,s_b$. The tangent kernel is the sum over all weights of the product of the derivatives at $x$ and at $x'$; the hidden weights and bias of unit $j$ contribute $c^2v_j^2\phi'(z_j)\phi'(z_j')\,(s_w^2\,x\cdot x' + s_b^2)$. (b) The sum in (a) is an average of $m$ independent, identically distributed terms. Its expectation is the expectation of one term, with $\mathbb E[v_j^2] = 1$ and $v_j$ independent of $z_j$; the first part is $K/s_v^2$ by Result 3. Its variance is the variance of one term divided by $m$ (finite by the moment conditions), which is the law of large numbers with its rate. (c) $\phi'$ is the indicator of $z > 0$, so the expectation is the probability that two normal variables with correlation $\cos\vartheta$ are both positive, $\tfrac14 + \arcsin(\cos\vartheta)/2\pi$. $\qquad\blacksquare$

The closed forms for $\phi = \mathrm{erf}$, used in the lab: $\mathbb E[\phi\phi'] = \tfrac2\pi\arcsin\big(2k_{12}/\sqrt{(1 + 2k_{11})(1 + 2k_{22})}\big)$ (Williams) and $\mathbb E[\phi'\phi'] = \tfrac4\pi\big((1 + 2k_{11})(1 + 2k_{22}) - 4k_{12}^2\big)^{-1/2}$ (a Gaussian integral).

**Constancy under training (statement, not derived).** For networks in the NTK parametrisation trained by gradient flow, or gradient descent with a small enough learning rate, on the squared loss: as the widths tend to infinity the empirical tangent kernel stays at its initial value $\Theta$ throughout training, and the network's outputs stay within $O(m^{-1/2})$ of those of its linearisation at $\theta_0$ (Jacot, Gabriel & Hongler; Lee et al. 2019). The reason, measured in the lab's A5: a change of the weights of norm $O(1)$ suffices to fit the data at any width, and it changes each of the $m$ pre-activations by $O(m^{-1/2})$. This is the **lazy** regime.

**What it means.** $\Theta - K$ is positive semi-definite (a product of two kernels). $K$ is the tangent kernel of the output weights alone: it is what training only the last layer can reach. $\Theta$ adds the directions opened by the hidden layer. The GLM kernel of Result 2 is $a^{-1}\hat\Theta_{\hat\theta}$: the same object, at trained weights and finite width, where no theorem says it equals $\Theta$.

## 7. Result 5: training the linearised network, and what an ensemble is

**Assumptions.** **T1** The network is its linearisation at $\theta_0$: $f(x;\theta) = f_0(x) + J_0(x)(\theta - \theta_0)$. **T2** Training minimises $\mathcal L(\theta) = \lVert\mathbf y - \mathbf f(\theta)\rVert^2/2\sigma^2 + \lVert\theta - \theta_0\rVert^2/2$, which under T1 is strictly convex, or follows the gradient flow $\dot\theta = -\nabla_\theta\tfrac12\lVert\mathbf y - \mathbf f(\theta)\rVert^2$ from $\theta_0$.

**Claim.** (a) The minimiser of $\mathcal L$ is the function $f_\star(x) = f_0(x) + \hat\Theta_0(x, X)\big(\hat\Theta_0 + \sigma^2I\big)^{-1}\big(\mathbf y - \mathbf f_0\big)$. (b) For invertible $\hat\Theta_0$, gradient flow gives $f_t(x) = f_0(x) + \hat\Theta_0(x, X)\,\hat\Theta_0^{-1}\big(I - e^{-\hat\Theta_0t}\big)(\mathbf y - \mathbf f_0)$, whose limit $t \to \infty$ is (a) with $\sigma \to 0$. (c) If $f_0 \sim \mathcal{GP}(0, K)$ and $\hat\Theta_0 = \Theta$, then over initialisations $f_\star$ is a Gaussian process with

$$\text{mean } A\mathbf y, \qquad \text{covariance } K_{\ast\ast} - AK_\ast^\top - K_\ast A^\top + AKA^\top, \qquad A = \Theta_\ast(\Theta + \sigma^2I)^{-1} .$$

*Derivation.* (a) Under T1, $\mathcal L$ is the negative log posterior of Bayesian linear regression with design matrix $J_0$, prior mean $\theta_0$ and $a = 1$ (as in the derivation of Result 1): the minimiser is $\mathbf m_N = \theta_0 + \Sigma J_0^\top(\mathbf y - \mathbf f_0)/\sigma^2$, and $\Sigma J_0^\top/\sigma^2 = J_0^\top(J_0J_0^\top + \sigma^2I)^{-1}$ by the identity in Result 2(b). Apply $J_0(x)$. (b) $\dot\theta = J_0^\top(\mathbf y - \mathbf f_t)$, so the residual $\mathbf r_t = \mathbf y - \mathbf f_t$ obeys $\dot{\mathbf r} = -J_0J_0^\top\mathbf r = -\hat\Theta_0\mathbf r$ and $\mathbf r_t = e^{-\hat\Theta_0t}\mathbf r_0$. Integrating, $\theta_t - \theta_0 = J_0^\top\hat\Theta_0^{-1}(I - e^{-\hat\Theta_0t})\mathbf r_0$; apply $J_0(x)$. (c) $f_\star(x_\ast) = f_0(x_\ast) - A\mathbf f_0 + A\mathbf y$ is a linear map of the Gaussian process $f_0$; take its mean and covariance. $\qquad\blacksquare$

**What it means.** The mean of an ensemble of lazily trained networks is the NTK-GP posterior mean, that is, kernel ridge regression with $\Theta$. Its covariance is *not* the NTK-GP posterior covariance $\Theta_{\ast\ast} - A\Theta_\ast^\top$, nor the NNGP's: it mixes the two kernels in a way that no conditioning produces. At the training inputs a member deviates from the mean by $\sigma^2(\Theta + \sigma^2I)^{-1}\mathbf f_0$: what is left of the initial function after the data have overruled it. Combined with the theorem quoted in section 6, (b) and (c) with $\sigma \to 0$ describe an infinite ensemble of infinitely wide networks trained by gradient descent (Lee et al. 2019); that such an ensemble is not a posterior is the starting point of He, Lakshminarayanan & Teh.

## 8. Result 6: when ensemble members are posterior samples

**Assumptions.** **S1** Linear model $\mathbf y = \Phi\theta + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \sigma^2I)$, prior $\theta \sim \mathcal N(0, a^{-1}I)$; posterior $\mathcal N(\mathbf m_N, V_N)$ with $V_N = (aI + \Phi^\top\Phi/\sigma^2)^{-1}$, $\mathbf m_N = V_N\Phi^\top\mathbf y/\sigma^2$ (Week 1.9).

**Claim (sample-then-optimise).** Draw $\theta_0 \sim \mathcal N(0, a^{-1}I)$ and $\tilde{\boldsymbol\varepsilon} \sim \mathcal N(0, \sigma^2I)$ independently and let

$$\theta_\star = \arg\min_\theta\ \frac{\lVert\mathbf y + \tilde{\boldsymbol\varepsilon} - \Phi\theta\rVert^2}{2\sigma^2} + \frac a2\lVert\theta - \theta_0\rVert^2 .$$

Then $\theta_\star \sim \mathcal N(\mathbf m_N, V_N)$: an exact posterior sample. Without the noise on the targets, $\theta_\star \sim \mathcal N(\mathbf m_N, aV_N^2)$, and $aV_N^2 \preceq V_N$.

*Derivation.* Setting the gradient to zero, $\theta_\star = V_N\big(\Phi^\top(\mathbf y + \tilde{\boldsymbol\varepsilon})/\sigma^2 + a\theta_0\big)$: a linear function of independent normal vectors. Its mean is $V_N\Phi^\top\mathbf y/\sigma^2 = \mathbf m_N$. Its covariance is $V_N\big(\Phi^\top\Phi/\sigma^2 + a^2 \cdot a^{-1}I\big)V_N = V_NV_N^{-1}V_N = V_N$. Without $\tilde{\boldsymbol\varepsilon}$ the first term in the bracket is absent. $V_N - aV_N^2 = V_N(\Phi^\top\Phi/\sigma^2)V_N \succeq 0$. $\qquad\blacksquare$

In function space $f_\star = \tilde f_0 + \mathbf c_\ast^\top(C + \sigma^2I)^{-1}\big(\mathbf y + \tilde{\boldsymbol\varepsilon} - \tilde{\mathbf f}_0\big)$ with $\tilde f_0 = \boldsymbol\phi^\top\theta_0$ a draw from the prior process: a prior sample, corrected by the GP update applied to its own simulated data.

**For networks.** By T1 a lazily trained member is a linear model in the features $J_0(x)$, with kernel $\hat\Theta_0 \to \Theta$. It is a sample of the NTK-GP posterior if three things hold: it is pulled towards its own initial weights with strength $a$; it is fitted to its own noisy copy of the targets; and its initial function is a draw from the prior process of that linear model, with covariance $\Theta$. A network's initial function $f_0$ has covariance $K$, the output-layer part only. Adding a fixed random function $\delta(x) = J_{w,b}(x;\theta_0)\mathbf u$, $\mathbf u \sim \mathcal N(0, I)$, built from the Jacobian of the hidden layer supplies the missing $\Theta - K$; this is the construction of He, Lakshminarayanan & Teh. On the lab's data ($\sigma = 0.2$, formulas of Result 5 and Week 2.1) the standard deviations of $f$ are

| | in the gap, $x = 0$ | outside, $x = 2$ | inside the data |
|---|---|---|---|
| NTK-GP posterior | 1.075 | 2.251 | 0.125 |
| NNGP posterior | 0.526 | 0.410 | 0.090 |
| plain ensemble, Result 5(c) | 0.481 | 0.298 | 0.010 |

and fifty trained networks of width 1024 reproduce the third row before the two changes (0.55, 0.30, 0.011) and the first row after them (0.98, 2.26, 0.115).

> **Why?** The members of a plain ensemble agree at the training inputs to 0.010, where the noise is 0.2 and the posterior standard deviation 0.125. Is their spread an estimate of how well $f$ is known there? If not, of what?

## 9. Theorem, limit or observation

| Statement | Status | Needs |
|---|---|---|
| Gauss–Newton Laplace = posterior of the linearised network; GLM predictive; weight space = function space | identity, any width | normal likelihood (else second-order in $f$); stationary $\hat\theta$ for the mean |
| $\mathrm{Cov}(f(x), f(x')) = K$ under the prior | identity, any width | one hidden layer; independent zero-mean output weights of variance $s_v^2/m$ |
| $f \to \mathcal{GP}(0, K)$ | theorem, $m \to \infty$ | central limit theorem; for depth, all hidden widths $\to \infty$ |
| $\mathbb E\,\hat\Theta_{\theta_0} = \Theta$; $\hat\Theta_{\theta_0} \to \Theta$ at rate $m^{-1/2}$ | identity; theorem, $m \to \infty$ | one hidden layer, NTK parametrisation, finite fourth moments |
| $\hat\Theta$ constant in training; network $=$ its linearisation | theorem, $m \to \infty$ (quoted) | NTK parametrisation, squared loss, gradient flow or small learning rate |
| an ensemble is the Gaussian process of Result 5(c) | theorem, $m \to \infty$ and infinitely many members | the row above |
| sample-then-optimise returns posterior samples | identity for linear models | for networks: the two rows above |
| linearisation error 20 % at width 64 and 1 % at 4096; agreement of the ensembles with the formulas at width 1024 | observation (lab) | this network, these 20 points, six or fifty networks |
| sampled Gauss–Newton Laplace under-fits | observation with a mechanism | — |
| networks as trained in practice are lazy | not claimed, and generally false | features move: the lab's MAP has $\lVert\hat\theta\rVert^2 = 20$ against 150 under the prior |

## 10. Worked example

The smallest network that is not linear in its weights: $f(x; w, v) = w\,v\,x$, prior $(w, v) \sim \mathcal N(0, I)$ ($a = 1$), one observation $y = 1.25$ at $x = 1$ with $\sigma = 0.5$.

1. **MAP.** On $w = v = t$ the stationarity condition $(y - t^2)\,t/\sigma^2 = t$ gives $t^2 = y - \sigma^2 = 1$: $\hat\theta = (1, 1)$, $\hat f = 1$.
2. **Gauss–Newton posterior.** $J = (1, 1)$, so $\Sigma^{-1} = I + 4\,\mathbf 1\mathbf 1^\top$ and $\Sigma = I - \tfrac49\mathbf 1\mathbf 1^\top = \tfrac19\begin{pmatrix}5 & -4\\ -4 & 5\end{pmatrix}$. Eigenvalues: $1/9$ along $(1, 1)$, and $1$, the prior's, along $(1, -1)$, the direction in which $J\delta = 0$. $\gamma = 2 - 10/9 = 0.89$.
3. **GLM predictive** at $x_\ast$: $J_\ast = x_\ast(1, 1)$, variance $x_\ast^2(5 + 5 - 8)/9 = \tfrac29x_\ast^2$. In function space $C = JJ^\top = 2$, $c_\ast = 2x_\ast$, $c_{\ast\ast} = 2x_\ast^2$: $2x_\ast^2 - 4x_\ast^2/2.25 = \tfrac29x_\ast^2$. At $x_\ast = 1$: $1.00 \pm 0.47$.
4. **Sampled predictive** at $x_\ast = 1$: $f = (1 + \delta_1)(1 + \delta_2) = 1 + \delta_1 + \delta_2 + \delta_1\delta_2$. Mean $1 + \Sigma_{12} = 5/9 = 0.56$. Variance $\tfrac29 + \Sigma_{11}\Sigma_{22} + \Sigma_{12}^2 = \tfrac29 + \tfrac{41}{81} = 0.728$: $0.56 \pm 0.85$. The product term comes from the direction $(1, -1)$: $(1 + \delta)(1 - \delta) = 1 - \delta^2$, which the linear model counts as no change.
5. **Exact posterior** of $f(1) = wv$ by quadrature: $0.87 \pm 0.51$. The linearised predictive is close in width and centred on the MAP fit; the sampled one has shifted to less than half the observed value, with a standard deviation two-thirds larger than the exact one.
6. The full Hessian here is $\begin{pmatrix}5 & 3\\ 3 & 5\end{pmatrix}$, with eigenvalue 2 where the Gauss–Newton matrix has 1: the network's own log posterior is more sharply curved in the undetermined direction than the linear model's. That is a property of this example, not a rule.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| L3, $\hat\theta$ stationary | Mean and covariance belong to different models; the linearised mean is $f(x;\hat\theta) - J_\ast\Sigma\mathbf g$ |
| L1, known normal noise | Other likelihoods: $\Lambda_i$ in place of $1/\sigma^2$, and the predictive needs an integral of the likelihood over the normal distribution of $f$ (for classification: a probit approximation, or sampling $f$) |
| The posterior of the linearised model is wanted | It is the posterior of *that* model under the prior $a$; it says nothing about other modes, and its width away from the data is $a^{-1}\lVert J(x_\ast)\rVert^2$, set by a prior precision that is usually tuned, not known |
| N2, independent weights with finite variance | Heavy-tailed or correlated weights give other limits (stable processes); the covariance identity needs only zero-mean independent output weights |
| $m \to \infty$ | Non-normal prior (kurtosis $15/m$ for ReLU); kernel fluctuations of order $m^{-1/2}$ |
| Lazy training | Weight decay towards zero, large learning rates, small output scale or modest width: features move, $\hat\Theta_{\hat\theta} \ne \Theta$, and the NTK-GP does not describe the trained network |
| T2, the pull towards $\theta_0$ and noisy targets | A plain ensemble's spread is what survives of the initialisation; it omits the noise of the data and part of the prior |
| $N$ or $P$ small enough | $N^3$ or $P^3$: structured approximations (Week 3.5) |

## 12. Common misconceptions

1. *"The Gauss–Newton matrix is a cheap approximation of the Hessian."* It is the exact curvature of the linearised model. Used with the network itself it mixes two models, and the sampled predictive shows the cost.
2. *"A wide weight posterior means an uncertain prediction."* Only through $J$: in the lab 144 of 150 directions have their prior variance and the linearised standard deviation at the data is 0.087.
3. *"A wide network is a Gaussian process."* Two different ones: $K$ for Bayesian inference over the weights (or training the last layer), $\Theta$ for training all layers lazily. A trained network of ordinary width under ordinary training need be near neither.
4. *"The spread of a deep ensemble is the posterior width."* In the lazy limit it is the Gaussian process of Result 5(c): twelve times too narrow at the data and more than seven times too narrow outside them in the lab, against the NTK-GP.
5. *"The neural tangent kernel explains how networks learn."* It describes the regime in which the features do not move.
6. *"The epistemic uncertainty at $x$ is a property of the data."* Three posteriors for $f(0)$ in the lab (the small network's GLM predictive, NNGP, NTK-GP) have standard deviations 0.23, 0.53 and 1.08. Each is the posterior of a stated prior, and the priors differ.

## 13. Summary

| Result | Statement | Needs |
|---|---|---|
| Linearised network | Gauss–Newton Laplace $\mathcal N(\hat\theta, (aI + J^\top J/\sigma^2)^{-1})$ is its exact posterior | L1–L3 |
| GLM predictive | $\mathcal N\big(f(x_\ast;\hat\theta),\ J_\ast\Sigma J_\ast^\top\big)$; $= c_{\ast\ast} - \mathbf c_\ast^\top(C + \sigma^2I)^{-1}\mathbf c_\ast$ with $c = a^{-1}\hat\Theta_{\hat\theta}$ | same |
| NNGP | $\mathrm{Cov} = K = s_v^2\,\mathbb E[\phi\phi']$ at every $m$; normal as $m \to \infty$; kurtosis $15/m$ (ReLU) | N1–N3 |
| Arc-cosine kernel | $\mathbb E[\phi\phi'] = \sqrt{k_{11}k_{22}}\,(\sin\vartheta + (\pi - \vartheta)\cos\vartheta)/2\pi$ | ReLU |
| NTK | $\hat\Theta_\theta = JJ^\top$; $\Theta = K + s_v^2\,k\,\mathbb E[\phi'\phi']$; $\mathbb E[\phi'\phi'] = (\pi - \vartheta)/2\pi$ for ReLU | N1–N3 |
| Linearised training | $f_\star = f_0 + \hat\Theta_0(\cdot, X)(\hat\Theta_0 + \sigma^2I)^{-1}(\mathbf y - \mathbf f_0)$; flow: residual $e^{-\hat\Theta_0t}\mathbf r_0$ | T1, T2 |
| Plain ensemble | mean $A\mathbf y$; covariance $K_{\ast\ast} - AK_\ast^\top - K_\ast A^\top + AKA^\top$ | lazy limit |
| Sample-then-optimise | noisy targets and a pull towards a prior draw give $\mathcal N(\mathbf m_N, V_N)$; without the noise, $aV_N^2$ | linear model |

## 14. Cross-checks

- Linearised Laplace, the GLM predictive and the under-fitting of the sampled predictive: Immer, Korzepa & Bauer, *Improving predictions of Bayesian neural nets via local linearization* (arXiv:2008.08400). The Gauss–Newton Laplace approximation as a Gaussian process: Khan, Immer, Abedi & Korzepa, *Approximate inference turns deep networks into Gaussian processes* (arXiv:1906.01930).
- Infinite-width priors: Neal, *Bayesian Learning for Neural Networks* (1996), the chapter on priors for infinite networks; Lee et al., *Deep neural networks as Gaussian processes* (arXiv:1711.00165); Matthews et al., *Gaussian process behaviour in wide deep neural networks* (arXiv:1804.11271). The arc-cosine kernels: Cho & Saul, *Kernel methods for deep learning* (NIPS 2009). The erf kernel: Williams, *Computing with infinite networks* (NIPS 1996).
- Tangent kernel and its constancy: Jacot, Gabriel & Hongler (arXiv:1806.07572); Lee et al., *Wide neural networks of any depth evolve as linear models under gradient descent* (arXiv:1902.06720). The lazy regime and its limits: Chizat, Oyallon & Bach, *On lazy training in differentiable programming* (arXiv:1812.07956).
- Ensembles and the NTK-GP: He, Lakshminarayanan & Teh (arXiv:2007.05864). Sampling a linear-Gaussian posterior by perturbing and optimising: Osband, Aslanides & Cassirer, *Randomized prior functions for deep reinforcement learning* (arXiv:1806.03335).
- Gaussian processes and the weight-space identity: Week 2.1 and Rasmussen & Williams, chapter 2. Bayesian linear regression: Week 1.9. Gauss–Newton and Fisher matrices: Week 1.14.
- Numbers of this week: `tests/test_solutions.py` (analytic numbers, recomputed from the seed of the lab's data) and `tests/test_lab.py` (lab results).
