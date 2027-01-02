# Problems — Week 3.4

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.4`. Suggested time 1.5 h, of which P2 is the derivation of the week. The budget of this week gives the derivation and the problem set half an hour: if that is all you have, do P1, P2 and C1, and read the other solutions.

Unless told otherwise: observations $y_i = f(x_i;\theta) + \varepsilon_i$ with independent $\varepsilon_i \sim \mathcal N(0, \sigma^2)$; prior $\theta \sim \mathcal N(0, a^{-1}I)$; $J$ the Jacobian of the outputs at the training inputs with respect to $\theta$; $\Sigma = (aI + J^\top J/\sigma^2)^{-1}$.

---

## Section A — this week

### P1. The smallest non-linear network (completion)

$f(x; w, v) = w\,v\,x$ with prior $(w, v) \sim \mathcal N(0, I)$. One observation, $y = 3.25$ at $x = 1$, with $\sigma = 0.5$.

(a) Complete: on $w = v = t$ the stationarity condition of the log posterior gives $t^2 = \underline{\quad} - \underline{\quad} = \underline{\quad}$, so $\hat\theta = (\underline{\quad}, \underline{\quad})$ and $\hat f = \underline{\quad}$.
(b) Complete: $J = (\underline{\quad}, \underline{\quad})$, $\ \Sigma^{-1} = I + \underline{\quad}\,\mathbf 1\mathbf 1^\top$, $\ \Sigma = I - \underline{\quad}\,\mathbf 1\mathbf 1^\top$, with eigenvalue $\underline{\quad}$ along $(1, 1)$ and $\underline{\quad}$ along $(1, -1)$.
(c) Complete: the GLM variance of $f$ at $x_\ast$ is, in weight space, $\underline{\quad}\,x_\ast^2$; in function space $C = \underline{\quad}$, $c_\ast = \underline{\quad}$, $c_{\ast\ast} = \underline{\quad}$, which gives $\underline{\quad}\,x_\ast^2$.
(d) Complete: the effective number of parameters is $\gamma = \underline{\quad}$, and a new observation at $x_\ast = 1$ has predictive standard deviation $\sqrt{\underline{\quad} + \underline{\quad}} = \underline{\quad}$.

### P2. The GLM predictive from the Gauss–Newton matrix (goal and hint)

Let $\hat\theta$ be a stationary point of the log posterior, $\hat{\mathbf f} = \mathbf f(\hat\theta)$, and $f_\text{lin}(x;\theta) = f(x;\hat\theta) + J(x)(\theta - \hat\theta)$.

(a) Show that the posterior of the model with $f_\text{lin}$ in place of $f$ is exactly $\mathcal N(\hat\theta, \Sigma)$. Mark the step that uses stationarity.
(b) Give the predictive distribution of $f_\text{lin}(x_\ast)$ and of a new observation at $x_\ast$.
(c) Show that $J_\ast\Sigma J_\ast^\top = c_{\ast\ast} - \mathbf c_\ast^\top(C + \sigma^2I)^{-1}\mathbf c_\ast$ for a kernel $c$ that you identify. What is this kernel called?
(d) State in one sentence each: what the result is the posterior *of*, and what it does not say about the network.

*Hint.* Move everything known to the left of the observation equation so that it reads "known vector $= J\theta\ +$ noise", and use Week 1.9. For (c), guess $\Sigma = a^{-1}I - a^{-2}J^\top D^{-1}J$ with $D = a^{-1}JJ^\top + \sigma^2I$ and verify by multiplication.

### P3. Sampling the same posterior (bare)

Continue P1. Draw $\delta \sim \mathcal N(0, \Sigma)$ and evaluate the network itself at $\hat\theta + \delta$.

(a) Compute the mean and the standard deviation of $f(1; \hat\theta + \delta)$. (For zero-mean normal variables $\mathbb E[\delta_1\delta_2] = \Sigma_{12}$, $\mathbb V[\delta_1\delta_2] = \Sigma_{11}\Sigma_{22} + \Sigma_{12}^2$, and third moments vanish.)
(b) The exact posterior of $f(1)$, by quadrature, is $2.96 \pm 0.50$. Compare it with the GLM and the sampled predictive. Which direction of weight space produces the difference, and why does the linearised model not see it?
(c) Show that for any twice-differentiable network the mean of the sampled predictive is $f(x_\ast;\hat\theta) + \tfrac12\mathrm{tr}\big(\nabla^2_\theta f(x_\ast)\,\Sigma\big)$ to second order in $\delta$, and evaluate the correction here.

### P4. The prior over functions (bare)

One hidden layer, $f(x) = \dfrac{s_v}{\sqrt m}\sum_j v_j\,\phi(z_j(x))$ with $z_j(x) = s_w w_jx + s_b b_j$, all weights independent standard normal, $k = s_b^2 + s_w^2x^2$.

(a) Show that $\mathrm{Cov}(f(x), f(x')) = s_v^2\,\mathbb E[\phi(z)\phi(z')]$ for every $m$. Where is the limit $m \to \infty$ needed?
(b) For ReLU show that $K(x, x) = s_v^2k/2$ and that the excess kurtosis of $f(x)$ is $15/m$. How wide must the layer be for the excess kurtosis to be below 0.1?
(c) The arc-cosine kernel is $\mathbb E[\phi(z)\phi(z')] = \sqrt{k_{11}k_{22}}\,\big(\sin\vartheta + (\pi - \vartheta)\cos\vartheta\big)/2\pi$. Compute the correlation of $f(x)$ and $f(x')$ when the pre-activations at the two inputs are uncorrelated ($\vartheta = \pi/2$). Why is it not zero?

### P5. The tangent kernel (bare)

Same network.

(a) Derive the empirical tangent kernel $\hat\Theta_\theta(x, x') = J(x)J(x')^\top$ and its expectation over the prior.
(b) For ReLU show that $\Theta(x, x) = 2K(x, x)$. Evaluate $K(1, 1)$ and $\Theta(1, 1)$ for $s_w = 3$, $s_b = 1$, $s_v = 2$.
(c) The network linearised at $\theta_0$ is trained by gradient flow on $\tfrac12\lVert\mathbf y - \mathbf f\rVert^2$. Show that the residual is $\mathbf r_t = e^{-\hat\Theta_0t}\mathbf r_0$. At the time when the component of the residual along an eigenvector with eigenvalue 10 has fallen to 1 % of its initial value, what fraction is left of the component along an eigenvector with eigenvalue 0.1? What does stopping at that time do, in the language of Week 2.1?

### P6. Ensemble members as posterior samples (bare)

A scalar model: $\theta \sim \mathcal N(0, 1)$, one observation $y = \theta + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma^2)$.

(a) Write down the posterior.
(b) An ensemble member draws $\theta_0 \sim \mathcal N(0, 1)$ and $\tilde\varepsilon \sim \mathcal N(0, \sigma^2)$ and minimises $(y + \tilde\varepsilon - \theta)^2/2\sigma^2 + (\theta - \theta_0)^2/2$. Show that the members are distributed as the posterior.
(c) Without the noise on the target, find the standard deviation of the members and its ratio to the posterior standard deviation. Evaluate both for $\sigma = 0.2$.
(d) A member that minimises $(y - \theta)^2$ alone, from any start, ends where? What is the spread of such an ensemble, and what has it forgotten?

---

## Section C — cumulative (unlabelled)

### C1.

For the FLD retrieval you compared first-order propagation with a Monte Carlo propagation of the same input distribution, and where they disagreed you took the Monte Carlo result as the reference. In this week's lab the first-order result is the one to trust and the Monte Carlo result (sampled weights through the network) is wrong. State precisely what differs between the two situations. Can the same failure occur in a calibration budget, and if so under what circumstances?

### C2.

At a training input the NTK-GP posterior standard deviation of $f$ is 0.125. The members of a plain ensemble scatter about their mean with a standard deviation of 0.010 there, and the ensemble mean equals the posterior mean. Give the standard uncertainty of the ensemble mean as an estimate of $f$ for 50 members and for infinitely many. Which results of Semester 1 have the same structure?

### C3.

The MAP network of the lab leaves residuals with a root mean square of 0.156 on $N = 20$ points; the effective number of parameters is $\gamma = 3.9$ and the noise was assumed to be $\sigma = 0.2$. (a) What noise level does one step of evidence maximisation for the linearised model return? (b) Treating $\text{RSS}/\sigma^2$ as chi-square with $N - \gamma$ degrees of freedom, is the fit evidence against $\sigma = 0.2$? (c) A residual scatter below the noise level is often read as over-fitting. Why is that reading wrong here?
