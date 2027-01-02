# Week 3.3 — Bayesian neural networks

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta \in \mathbb R^P$ all weights of a network and $f(x; \theta)$ its output; $H$ the number of hidden units; $s_{0,i}$ the prior standard deviation of weight $i$; $q = \mathcal N(\boldsymbol\mu, \mathrm{diag}(\mathbf s^2))$ the variational family with $\mathbf s = \log(1 + e^{\boldsymbol\rho})$ (softplus, elementwise); $\boldsymbol\varepsilon \sim \mathcal N(0, I)$ the noise of the reparametrisation; $\mathcal F$ the negative evidence lower bound; $\mathbf g(\theta) = -\nabla_\theta\log p(\mathcal D \mid \theta)$; $\Lambda$ a posterior precision matrix and $\lambda$ one of its eigenvalues; $U(\theta) = -\log p(\mathcal D \mid \theta) - \log p(\theta)$ the potential; $\epsilon$ the step of a Langevin update (not the noise $\boldsymbol\varepsilon$); $T$ a temperature; $\phi_j(x)$ a feature and $\Phi$ the matrix of features at the training inputs. In section 6 only, $p$ is a dropout rate; elsewhere $p$ is a density. Scores are negatively oriented, as in Week 1.11. Products and quotients of vectors ($\mathbf g \odot \boldsymbol\varepsilon$, $\boldsymbol\mu/\mathbf s_0^2$, $1/\mathbf s$) are elementwise.

## 1. The problem

Weeks 3.1 and 3.2 gave a network a variance output and propagated input uncertainty through it. Neither says how uncertain the fitted function itself is: forty points do not determine sixty-one weights. The Bayesian answer is the one of Week 1.9, a prior on the weights, a likelihood, and the posterior predictive $p(y_\ast \mid x_\ast, \mathcal D) = \int p(y_\ast \mid x_\ast, \theta)\,p(\theta \mid \mathcal D)\,d\theta$. For a network the posterior has no closed form, it has an astronomical number of modes, and it lives in a space too large for the samplers of Week 1.13 at realistic sizes. This week takes the three approximations that are used in practice (a factorised Gaussian fitted by stochastic gradients, dropout kept on at test time, and Langevin dynamics with minibatch gradients), derives what each of them computes, and tests each one twice: on a model whose exact posterior is known, and on a small network against a Hamiltonian Monte Carlo reference. The last section treats the observation that "colder" posteriors often predict better, and what can and cannot be concluded from it.

## 2. Priors in weight space, and where to compare

The model of this week is one hidden layer, $f(x; \theta) = \sum_{j=1}^H v_j\tanh(a_jx + b_j) + c$, with independent priors $a_j, b_j \sim \mathcal N(0, s_1^2)$, $v_j \sim \mathcal N(0, s_2^2/H)$, $c \sim \mathcal N(0, s_c^2)$, and known Gaussian noise $\sigma$. Three facts about such a prior are needed.

- **It is a prior over functions, and should be read as one.** The $v_j$ are independent with mean zero, so $\mathbb V[f(x)] = s_2^2\,\mathbb E\big[\tanh^2(ax + b)\big] + s_c^2$, whatever $H$. The scaling $1/H$ of the output variance is what keeps this finite as the layer widens; without it the prior standard deviation of $f$ would grow like $\sqrt H$. With $s_1 = 2$, $s_2 = s_c = 1$ (the lab), $ax + b \sim \mathcal N(0, 4(1 + x^2))$ and the prior standard deviation of $f$ is 1.28 at $x = 0$ and 1.35 at $x = 2$. Whether that is a sensible belief about the function is a modelling question that a statement like "standard normal prior on the weights" hides. As $H \to \infty$ the sum of independent terms becomes Gaussian: the prior over functions tends to a Gaussian process (Neal), which is Week 3.4.
- **The weight posterior is multimodal by symmetry.** Permuting hidden units, or changing the sign of $(a_j, b_j, v_j)$ for one unit ($\tanh$ is odd), leaves $f$ unchanged. Every weight vector with distinct units has $H!\,2^H$ copies with the same likelihood and the same prior density; for $H = 20$ that is $2.6 \times 10^{24}$. Functionally different modes come on top.
- **The object of interest is in function space.** All copies give the same predictive distribution. A statement about the variance of a weight says nothing by itself about the variance of a prediction (Result 2 makes this exact). Every comparison of this week is therefore made on the mean and standard deviation of $f$ on a grid that includes a **gap** in the training inputs: "at the data" and "in the gap".

## 3. Result 1: the reparametrised gradient of Bayes by Backprop

**Assumptions.** **Q1** $q_{\mu,\rho}(\theta) = \prod_i\mathcal N(\theta_i; \mu_i, s_i^2)$ with $s_i = \log(1 + e^{\rho_i})$. **Q2** $p(\theta) = \prod_i\mathcal N(\theta_i; 0, s_{0,i}^2)$. **Q3** $\log p(\mathcal D \mid \theta)$ is differentiable in $\theta$ and its gradient grows at most polynomially, so that derivatives and Gaussian expectations can be exchanged.

The objective is the negative ELBO of Week 1.14, $\mathcal F(\boldsymbol\mu, \boldsymbol\rho) = \mathbb E_q\big[\varphi(\theta)\big]$ with $\varphi = \log q_{\mu,\rho}(\theta) - \log p(\theta) - \log p(\mathcal D \mid \theta)$. It equals $\mathrm{KL}\big(q\,\|\,p(\theta \mid \mathcal D)\big) - \log p(\mathcal D)$, and also $\mathbb E_q[-\log p(\mathcal D \mid \theta)] + \mathrm{KL}(q\,\|\,p(\theta))$.

**Claim.** Write $\theta = \boldsymbol\mu + \mathbf s \odot \boldsymbol\varepsilon$ with $\boldsymbol\varepsilon \sim \mathcal N(0, I)$. Then

$$\nabla_\mu\mathcal F = \mathbb E_\varepsilon\big[\mathbf g(\theta)\big] + \frac{\boldsymbol\mu}{\mathbf s_0^2}, \qquad \nabla_s\mathcal F = \mathbb E_\varepsilon\big[\mathbf g(\theta) \odot \boldsymbol\varepsilon\big] + \frac{\mathbf s}{\mathbf s_0^2} - \frac{1}{\mathbf s}, \qquad \nabla_\rho\mathcal F = \nabla_s\mathcal F \odot \frac{1}{1 + e^{-\boldsymbol\rho}},$$

and the expressions inside the expectations, evaluated at one draw of $\boldsymbol\varepsilon$, are unbiased estimates. Equivalently (the form of Blundell et al.), with all of $\varphi$ evaluated at the draw: $\hat\nabla_\mu = \partial\varphi/\partial\theta + \partial\varphi/\partial\mu$ and $\hat\nabla_\rho = \big(\partial\varphi/\partial\theta \odot \boldsymbol\varepsilon + \partial\varphi/\partial s\big) \odot (1 + e^{-\rho})^{-1}$, which have the same expectations.

*Derivation.* *Step 1, reparametrise.* $\mathcal F = \mathbb E_\varepsilon\big[\varphi(\boldsymbol\mu + \mathbf s \odot \boldsymbol\varepsilon;\ \boldsymbol\mu, \mathbf s)\big]$. The distribution of $\boldsymbol\varepsilon$ does not depend on the parameters, so by Q3 the gradient passes inside the expectation. $\varphi$ depends on $\mu_i$ through $\theta_i$ (with $\partial\theta_i/\partial\mu_i = 1$) and explicitly through $\log q$; on $s_i$ through $\theta_i$ (with $\partial\theta_i/\partial s_i = \varepsilon_i$) and explicitly. The chain rule gives $\partial\varphi/\partial\theta_i + \partial\varphi/\partial\mu_i$ and $\partial\varphi/\partial\theta_i\,\varepsilon_i + \partial\varphi/\partial s_i$: the second form of the claim, once step 5 is applied.

*Step 2, the entropy terms.* $\log q = \sum_i\big[-\log s_i - (\theta_i - \mu_i)^2/2s_i^2\big] + \text{const}$, so at $\theta_i = \mu_i + s_i\varepsilon_i$

$$\frac{\partial\log q}{\partial\theta_i} = -\frac{\varepsilon_i}{s_i}, \qquad \frac{\partial\log q}{\partial\mu_i} = +\frac{\varepsilon_i}{s_i}, \qquad \frac{\partial\log q}{\partial s_i} = -\frac{1}{s_i} + \frac{\varepsilon_i^2}{s_i} .$$

For $\mu_i$ the two contributions cancel exactly, draw by draw. For $s_i$ they sum to $-\varepsilon_i^2/s_i - 1/s_i + \varepsilon_i^2/s_i = -1/s_i$, again without noise. This is the derivative of $\mathbb E_q\log q = -\sum_i\log s_i + \text{const}$, the negative entropy, which does not depend on $\boldsymbol\mu$.

*Step 3, the prior.* $-\log p(\theta) = \sum_i\theta_i^2/2s_{0,i}^2 + \text{const}$ has gradient $\theta_i/s_{0,i}^2$. Its expectation is $\mu_i/s_{0,i}^2$ for $\mu_i$, and $\mathbb E[(\mu_i + s_i\varepsilon_i)\varepsilon_i]/s_{0,i}^2 = s_i/s_{0,i}^2$ for $s_i$. Steps 2 and 3 together are the gradient of the closed-form divergence $\mathrm{KL}(q\,\|\,p(\theta)) = \sum_i\big[\log(s_{0,i}/s_i) + (s_i^2 + \mu_i^2)/2s_{0,i}^2 - \tfrac12\big]$; using it instead of sampled terms removes their noise.

*Step 4, the likelihood.* $-\log p(\mathcal D \mid \theta)$ depends on the parameters only through $\theta$: it contributes $g_i$ to $\mu_i$ and $g_i\varepsilon_i$ to $s_i$.

*Step 5, the softplus.* $ds_i/d\rho_i = e^{\rho_i}/(1 + e^{\rho_i})$. $\qquad\blacksquare$

**What it means.**

- One backward pass through the network at a perturbed weight vector gives $\mathbf g$. The mean receives $\mathbf g$; the width receives $\mathbf g$ times the perturbation that produced it. The cost is that of ordinary training with twice the parameters.
- **Stationarity.** By Stein's lemma (Week 1.10), $\mathbb E[\varepsilon_i\,g_i(\boldsymbol\mu + \mathbf s \odot \boldsymbol\varepsilon)] = s_i\,\mathbb E_q[\partial g_i/\partial\theta_i]$. At the optimum, therefore, $\mathbb E_q[\mathbf g] + \boldsymbol\mu/\mathbf s_0^2 = 0$ and $1/s_i^2 = \mathbb E_q[\mathcal H_{ii}] + 1/s_{0,i}^2$, where $\mathcal H$ is the Hessian of $-\log p(\mathcal D \mid \theta)$. Each weight receives the width of its own diagonal curvature, averaged over $q$: the multi-weight version of the two conditions of Week 1.14.
- **Minibatches.** $\mathbf g$ is a sum over observations and can be replaced by $N/B$ times the sum over a batch of $B$; the estimate stays unbiased. The prior term must then be counted once per pass through the data, not once per batch.
- **Why not the score-function estimator** (Week 1.14). It multiplies the value of the loss by $\boldsymbol\varepsilon/\mathbf s$ and needs no derivative of the model, but its noise is of the order of the loss divided by $s$. At the check point of the lab its variance is 93 000 times that of the reparametrised estimate. Even with the best constant baseline, for an isotropic quadratic loss in $D$ dimensions the ratio is $(D + 2)/2$ (problem P3).

> **Why?** The entropy contributes $-1/s_i$ to the gradient of each width, without noise, and nothing to the gradient of the means. Explain in words why the entropy cannot depend on $\boldsymbol\mu$, and what the optimisation would return if the entropy term were left out of the objective.

## 4. Result 2: what the optimum does in function space

**Assumptions.** **M1** The model is linear in the weights, $f(x) = \boldsymbol\phi(x)^\top\mathbf w$, with Gaussian noise and a Gaussian prior, so the posterior is $\mathcal N(\mathbf m, \Lambda^{-1})$ with $\Lambda = V_0^{-1} + \Phi^\top\Phi/\sigma^2$ (Week 1.9). **M2** $q$ is the factorised Gaussian of Q1.

**Claim.** (i) $\mathcal F$ is minimal at $\boldsymbol\mu = \mathbf m$ and $s_i^2 = 1/\Lambda_{ii}$. (ii) Let $D = \mathrm{diag}(\Lambda)$ and let $c_k$, $\mathbf u_k$ be the eigenvalues and eigenvectors of $C = D^{-1/2}\Lambda D^{-1/2}$. For the linear combination $t_k = (D^{1/2}\mathbf u_k)^\top\mathbf w$ of the weights,

$$\frac{\mathbb V_q[t_k]}{\mathbb V_\text{exact}[t_k]} = c_k, \qquad \frac1P\sum_{k=1}^P c_k = 1 .$$

Unless $\Lambda$ is diagonal, some $c_k$ are above 1 and some below: the factorised posterior is too wide for some functions of the weights and too narrow for others.

*Derivation.* (i) Up to a constant, $-\log p(\mathbf y \mid \mathbf w) - \log p(\mathbf w) = \tfrac12(\mathbf w - \mathbf m)^\top\Lambda(\mathbf w - \mathbf m)$, so $\mathcal F = \tfrac12(\boldsymbol\mu - \mathbf m)^\top\Lambda(\boldsymbol\mu - \mathbf m) + \tfrac12\sum_i\Lambda_{ii}s_i^2 - \sum_i\log s_i + \text{const}$. The first term is minimal at $\boldsymbol\mu = \mathbf m$; the derivative with respect to $s_i$ is $\Lambda_{ii}s_i - 1/s_i$, zero at $s_i^2 = 1/\Lambda_{ii}$. (This is Result 1 with $\mathbf g + \mathbf w/\mathbf s_0^2 = \Lambda(\mathbf w - \mathbf m)$.) (ii) Under $q$ the covariance is $D^{-1}$, so $\mathbb V_q[t_k] = \mathbf u_k^\top D^{1/2}D^{-1}D^{1/2}\mathbf u_k = 1$. Under the exact posterior $\mathbb V[t_k] = \mathbf u_k^\top D^{1/2}\Lambda^{-1}D^{1/2}\mathbf u_k = \mathbf u_k^\top C^{-1}\mathbf u_k = 1/c_k$. $C$ has unit diagonal, so its trace is $P$. $\qquad\blacksquare$

**What it means.**

- Every single weight is too narrow: $1/\Lambda_{ii}$ is its conditional variance, never larger than the marginal one (Week 1.14). That does not carry over to predictions. Directions with $c_k > 1$ are the stiff combinations, those that the data determine well through cancellation between weights: typically the value of the function where the data are. There the factorised posterior is too **wide**. Directions with $c_k < 1$ are the soft combinations, those that the data leave near the prior: the function away from the data. There it is too **narrow**.
- For the calibration line of Week 1.9 the two $c_k$ are $1 \mp 0.912$. The standard deviation of the fitted signal at the centre of the levels, $L = 105$, is 20.3 DN under the factorised posterior against 14.7 DN exactly; at $L = 0$ it is 14.4 DN against 35.1 DN.
- In the lab's sanity case (eight frozen hidden units, nine weights) every weight is too narrow by a factor of 8 to 29, and the standard deviation of $f$ is 0.047 against 0.028 at the data and 0.043 against 0.219 in the gap: an almost flat band in place of one that opens in the gap. On the full network Bayes by Backprop is 2.3 times too wide at the data and reaches 0.58 of the reference in the gap.
- Foong et al. (2020) prove, for one hidden layer of ReLU units, bounds on the predictive variance between two points in terms of the variance at those points, for the factorised Gaussian family and for the MC-dropout family and whatever objective is used: within these families the band cannot open up between two regions of data (the exact conditions are in the paper). For deeper networks there is no such theorem, and their evidence that the optimum still behaves this way is empirical. The lab uses $\tanh$ units: it reproduces the phenomenon, not the theorem.
- A network adds a mechanism that no linear model has. The divergence from the prior is paid per weight, so the optimiser can switch a hidden unit off (output weight at zero, input weights back at the prior) and save its price. In the lab 14 of 20 units end in this state (over-pruning).

## 5. Result 3: Langevin dynamics with a finite step and noisy gradients

Stochastic-gradient Langevin dynamics (Welling & Teh) is gradient descent on $U$ with injected noise, and no accept–reject step:

$$\theta_{k+1} = \theta_k - \tfrac{\epsilon}{2}\big(\nabla U(\theta_k) + \boldsymbol\eta_k\big) + \sqrt{\epsilon T}\,\boldsymbol\xi_k, \qquad \boldsymbol\xi_k \sim \mathcal N(0, I) .$$

$\boldsymbol\eta_k$ is the error of the minibatch gradient. $T = 1$ targets the posterior; other values are used in section 8.

**Assumptions.** **S1** $U$ is quadratic with Hessian $\Lambda$ around its minimum (exact for the sanity case, local otherwise). **S2** Along an eigen-direction of $\Lambda$ with eigenvalue $\lambda$ the gradient noise has mean zero and variance $c$, independent from step to step. **S3** $\epsilon\lambda < 4$.

**Claim.** Along that direction, for a chain started at the minimum, the variance after $k$ steps is

$$\mathbb V_k = \mathbb V_\infty\Big(1 - \big(1 - \tfrac{\epsilon\lambda}{2}\big)^{2k}\Big), \qquad \mathbb V_\infty = \frac{T + \epsilon c/4}{\lambda\,(1 - \epsilon\lambda/4)} .$$

*Derivation.* With $x$ the coordinate along the direction, measured from the minimum, $x_{k+1} = (1 - \epsilon\lambda/2)\,x_k - (\epsilon/2)\,\eta_k + \sqrt{\epsilon T}\,\xi_k$. The three terms are independent, so $\mathbb V_{k+1} = (1 - \epsilon\lambda/2)^2\,\mathbb V_k + \epsilon^2c/4 + \epsilon T$. The fixed point satisfies $\mathbb V_\infty\big[1 - (1 - \epsilon\lambda/2)^2\big] = \epsilon\,(T + \epsilon c/4)$, and $1 - (1 - \epsilon\lambda/2)^2 = \epsilon\lambda\,(1 - \epsilon\lambda/4)$. The recursion is linear: $\mathbb V_k - \mathbb V_\infty = (1 - \epsilon\lambda/2)^{2k}(\mathbb V_0 - \mathbb V_\infty)$ with $\mathbb V_0 = 0$. It converges if $|1 - \epsilon\lambda/2| < 1$, which is S3. $\qquad\blacksquare$

**What it means.** The exact posterior variance along the direction is $1/\lambda$. Three errors are visible.

- **Discretisation**, the factor $1/(1 - \epsilon\lambda/4)$: too wide in the stiff directions. At $\epsilon\lambda = 2$ the variance is doubled (lab: 1.97); at $\epsilon\lambda = 0.1$ it is 2.6 % too large.
- **Gradient noise**, the term $\epsilon c/4$: too wide again. For a direction that the data determine, with batches of $B$ out of $N$, $c \approx \lambda N/B$ and the factor is $1 + \epsilon\lambda N/4B$ (problem P4). It is of the same order in $\epsilon$ as the discretisation error and larger by $N/B$.
- **Finite run**, the factor $1 - (1 - \epsilon\lambda/2)^{2k} \approx 1 - e^{-\epsilon\lambda k}$: too narrow in the soft directions, which need of the order of $1/\epsilon\lambda$ steps.

A smaller step cures the first two and worsens the third. Since the step is limited by the largest eigenvalue and the run by the smallest, the cost of one independent draw is of the order of the condition number of $\Lambda$: 5000 steps in the sanity case of the lab, 67 000 for the calibration line in its raw coordinates and 1000 after centring the levels (with the same prior widths). In function space the signs are those of Result 2 for a different reason: stiff directions are the function at the data (too wide), soft directions the function in the gap (too narrow after a short run). Welling & Teh prove convergence to the posterior for step sizes that decrease with $\sum_k\epsilon_k = \infty$ and $\sum_k\epsilon_k^2 < \infty$; with the constant step used in practice the bias above stays. Momentum (stochastic-gradient HMC) and preconditioning change the constants, not the structure.

## 6. Result 4: MC dropout, and the objections to it

Gal & Ghahramani read a network trained with dropout and an $L_2$ penalty as variational inference with a particular $q$: each weight matrix is a fixed matrix whose rows are switched off by independent Bernoulli masks. Prediction keeps the masks on: several stochastic forward passes give a mean and a spread. No change to training is needed, which explains the method's popularity. What the spread is can be computed exactly for a linear model.

**Assumptions.** **D1** $f(x) = \sum_j z_jw_j\phi_j(x)$ with $z_j \sim \text{Bernoulli}(1 - p)$ independent, in training and in prediction. **D2** The weights minimise $\mathbb E_z\lVert\mathbf y - \Phi(\mathbf z \odot \mathbf w)\rVert^2/2\sigma^2$ plus a fixed penalty.

**Claim.** (i) $\mathbb E_z\lVert\mathbf y - \Phi(\mathbf z \odot \mathbf w)\rVert^2 = \lVert\mathbf y - (1 - p)\Phi\mathbf w\rVert^2 + p(1 - p)\sum_jw_j^2\sum_n\phi_j(x_n)^2$. (ii) $\mathbb V_z[f(x)] = p(1 - p)\sum_jw_j^2\phi_j(x)^2$. (iii) For fixed $p$ and $N \to \infty$ the spread (ii) tends to a fixed function of $x$ that is positive wherever the fitted function uses a feature that is active at $x$. It does not shrink.

*Derivation.* $\mathbf z \odot \mathbf w$ has mean $(1 - p)\mathbf w$ and covariance $p(1 - p)\,\mathrm{diag}(\mathbf w^2)$. For a random vector $\mathbf a$, $\mathbb E\lVert\mathbf y - \mathbf a\rVert^2 = \lVert\mathbf y - \mathbb E\mathbf a\rVert^2 + \mathrm{tr}\,\mathrm{Cov}(\mathbf a)$; with $\mathbf a = \Phi(\mathbf z \odot \mathbf w)$ the trace is $p(1 - p)\sum_jw_j^2\lVert\Phi_{\cdot j}\rVert^2$, which is (i). The same with the single row $\boldsymbol\phi(x)^\top$ is (ii). For (iii), divide the loss by $N$: by the law of large numbers both terms of (i) tend to expectations over the data distribution, the penalty vanishes, and the minimiser tends to the minimiser $\mathbf w_\infty$ of the limit. The spread tends to $p(1 - p)\sum_jw_{\infty,j}^2\phi_j(x)^2$. $\qquad\blacksquare$

**What is established.**

1. *No concentration.* With a fixed rate the spread is a property of the fitted function and of $p$, not of the amount of data (Osband). For one feature the ratio of spread to mean prediction is $\sqrt{p/(1 - p)}$ at every $N$ (problem P5). A posterior contracts (Bernstein–von Mises, Week 1.9). In the lab, ten times the data narrow the exact posterior at the data by a factor of 2.9; the dropout spread changes by factors of 1/0.90 and 1/1.00, that is, it grows slightly or stays.
2. *Shape.* The spread follows $\sum_jw_j^2\phi_j(x)^2$: where units are active, not where data are absent. Ratio of gap to data in the lab: 1.1 to 1.2, against 9.0 for the reference; and the theorem of Foong et al. for one hidden ReLU layer.
3. *The fit changes.* By (i), dropout is a ridge penalty weighted by the energy of each feature. In the sanity case the residual of the mean rises from 0.11 to 0.29 at $p = 0.1$.
4. *The derivation is not exact.* The dropout $q$ puts its mass on finitely many values per weight, and its divergence from a continuous prior is infinite. The published derivation replaces the point masses by narrow Gaussians and approximates the divergence; the $L_2$ penalty is the result. Hron et al. analyse these defects of the variational reading of dropout.

**What is disputed, or empirical.**

5. *Whether tuning the rate rescues it.* If $p$ is learned (Concrete Dropout, Gal, Hron & Kendall) or tuned on held-out data, it falls as the data grow, which repairs the size in (1) and not the shape in (2). Empirical comparisons (for example Ovadia et al., 2019) generally place MC dropout between a single network and a deep ensemble. How much that depends on task and tuning is not settled.
6. *Whether it should be called Bayesian.* That is a matter of definition. The usable position: a cheap ensemble of sub-networks whose spread is a tunable heuristic, to be validated like any other (Week 2.8), and not an uncertainty about the weights.

> **Why?** A colleague reports that MC dropout with $p = 0.1$ gives intervals with 95 % coverage on the validation set of his retrieval network. Which of the objections above does that answer, and which does it leave untouched?

## 7. The reference, and how methods are compared

Hamiltonian Monte Carlo (Week 1.13) is asymptotically exact and feasible for 61 weights. A short run cannot visit $10^{24}$ symmetric copies and does not need to: each copy gives the same distribution of functions. What a short run can and cannot establish:

- Split-$\hat R$ of the weights measures mixing across copies and modes of the weights. In the lab it reaches 1.20: the weight posterior is not sampled.
- Split-$\hat R$ of $f(x)$ on the grid measures agreement of the chains in function space: at most 1.011 in the lab, and the two chains give 0.345 and 0.347 in the gap. This is necessary for a valid reference and not sufficient, since chains that all miss the same region agree with one another (Week 1.13).
- The run is therefore used as a reference with a stated resolution: the disagreement between its own chains.

Distance from the reference is measured per grid point by $\mathrm{KL}(\text{reference}\,\|\,\text{method})$ between normal approximations of the two predictive distributions of a new observation. By Week 1.11 this is the expected excess of the logarithmic score, in nats per observation, if the reference were the truth. The two chains of the reference differ by 0.007 on this measure; SGLD (four chains pooled), Bayes by Backprop and MC dropout at $p = 0.1$ and $0.5$ lie at 0.04, 0.21, 0.68 and 1.50.

Two different questions must be kept apart. *How well does a method approximate the posterior?* is answered against the reference. *How good is the forecast?* is answered against held-out data, and depends on the prior as much as on the approximation. In the lab the two disagree: in the gap, Bayes by Backprop scores better than the reference on the held-out points of one smooth truth, by $0.25 \pm 0.03$ nats per observation, because the prior makes the exact posterior wider there than this truth needed (the reference covers all 73 test points in the gap). Averaged over truths drawn from the prior the order reverses: in the sanity case the factorised band costs 1.29 nats per observation in the gap.

## 8. Result 5: the cold-posterior effect

The tempered posterior is $p_T(\theta) \propto \exp\big(-U(\theta)/T\big)$; in SGLD it is obtained by scaling the injected noise (section 5). Wenzel et al. observed that for deep networks sampled with stochastic-gradient MCMC, $T < 1$ predicts markedly better than $T = 1$. The logic of what such an observation can mean is exact in the linear-Gaussian model.

**Assumptions.** **C1** Truth: $\mathbf w \sim \mathcal N(0, V_0)$, and each training target is the average of $K$ independent observations with noise $\sigma$. **C2** Analyst: prior $\mathcal N(0, V_{0a})$ and a likelihood with noise $\sigma$ for each averaged target, hence posterior $\mathcal N(\mathbf m, V_a)$ with $V_a = (V_{0a}^{-1} + \Phi^\top\Phi/\sigma^2)^{-1}$, tempered to $\mathcal N(\mathbf m, TV_a)$. Both misspecifications are teaching models.

**Claim.** (i) $\mathbf w - \mathbf m$ has mean zero and covariance $E = V_a\big[V_{0a}^{-1}V_0V_{0a}^{-1} + \Phi^\top\Phi/K\sigma^2\big]V_a$. (ii) The expected logarithmic score of the tempered predictive $\mathcal N\big(\boldsymbol\phi^\top\mathbf m,\ \sigma^2 + T\boldsymbol\phi^\top V_a\boldsymbol\phi\big)$ for a new observation at $x$ is minimal at

$$T^\ast(x) = \frac{\boldsymbol\phi(x)^\top E\,\boldsymbol\phi(x)}{\boldsymbol\phi(x)^\top V_a\,\boldsymbol\phi(x)} .$$

(iii) If $V_{0a} = V_0$ and $K = 1$, then $E = V_a$ and $T^\ast = 1$ at every $x$.

*Derivation.* $\mathbf m = V_a\Phi^\top\bar{\mathbf y}/\sigma^2$ with $\bar{\mathbf y} = \Phi\mathbf w + \bar{\mathbf e}$, $\bar{\mathbf e} \sim \mathcal N(0, \sigma^2I/K)$. Since $I - V_a\Phi^\top\Phi/\sigma^2 = V_aV_{0a}^{-1}$, the error is $\mathbf w - \mathbf m = V_aV_{0a}^{-1}\mathbf w - V_a\Phi^\top\bar{\mathbf e}/\sigma^2$: two independent terms of mean zero, with covariances $V_aV_{0a}^{-1}V_0V_{0a}^{-1}V_a$ and $V_a\Phi^\top\Phi V_a/K\sigma^2$. That is (i). A new observation has error $y_\ast - \boldsymbol\phi^\top\mathbf m \sim \mathcal N(0, v)$ with $v = \sigma^2 + \boldsymbol\phi^\top E\boldsymbol\phi$. The expected logarithmic score of a forecast $\mathcal N(\cdot, v')$ is $\tfrac12\log 2\pi v' + v/2v'$, with derivative $(v' - v)/2v'^2$: minimal at $v' = v$, which gives (ii). For (iii), $V_a\big[V_0^{-1} + \Phi^\top\Phi/\sigma^2\big]V_a = V_a$. $\qquad\blacksquare$

**What it means.**

- (iii) holds for every model, not only this one: if parameters and data are drawn as the model says, the posterior predictive at $T = 1$ is the conditional distribution of the new observation, and a strictly proper score cannot be improved on average by any other forecast (Week 1.11). A cold-posterior effect is therefore evidence of misspecification (prior or likelihood) or of a sampler that is not sampling $p_T$. It does not say which.
- Where the data dominate, $T^\ast \to 1/K$: a likelihood that undercounts the information is repaired by cooling. Where the prior dominates, $T^\ast \to$ true over assumed prior variance. In the lab: $T^\ast = 0.33$ at the data and 0.93 in the gap for $K = 4$; 0.93 and 0.22 for a prior three times too wide.
- One temperature is a compromise between regions that need different corrections (0.88 and 0.23, for gains of 0.0007 and 0.074 nats per observation). Tempering is the power likelihood of Week 2.7 applied to likelihood and prior together.

**What is established.** Wenzel et al. (2020) found the effect with stochastic-gradient MCMC on residual and recurrent networks and argued at length that inference error does not explain it. Izmailov et al. (2021), with full-batch HMC at very large cost, found that at $T = 1$ and without data augmentation the Bayesian model average needs no tempering and outperforms SGD and deep ensembles on their in-distribution tests; that it degrades more than they do under covariate shift; that their chains agree better in function space than in weight space; and that the cheaper methods (stochastic-gradient MCMC, deep ensembles, mean-field variational inference) give predictive distributions measurably different from HMC's.

**What is disputed.** The cause where the effect does occur. Candidates with support in the literature: data augmentation, which shows each image in many versions while the likelihood counts it once; curated data sets, whose labels carry the agreement of several annotators (Aitchison, 2021); and priors that are poor as priors over functions (Wenzel et al.; Fortuin et al., 2022). Noci et al. (2021) show that each of these can produce the effect in isolation and that none is necessary. Whether a tempered likelihood is a legitimate model of low label noise or a patch over a wrong one is argued both ways (Kapoor et al., 2022). The lab's scan on a small network with a correct likelihood resolves no effect: pooled over four chains, $T = 0.3$ and $T = 1$ score $-0.721$ and $-0.723$. It also shows that single chains at one temperature differ by more than the temperatures do, so a scan with one short chain per temperature could have shown an optimum anywhere.

## 9. Worked example

**The calibration line** (levels 60 to 150, $\sigma = 30$ DN, prior offset $0 \pm 50$ DN, gain $300 \pm 30$; posterior standard deviations 35.1 DN and 0.332, correlation $-0.912$).

1. *Bayes by Backprop at its optimum.* $\Lambda_{\alpha\alpha} = 0.004844$ and $\Lambda_{\beta\beta} = 54.001$ give $s = (14.4\ \text{DN},\ 0.136)$. The matrix $C$ has off-diagonal element $0.4667/\sqrt{0.004844 \times 54.001} = 0.912$ and eigenvalues $0.088$ and $1.912$. Fitted signal at $L = 105$: $\sqrt{14.37^2 + 105^2 \times 0.1361^2} = 20.3$ DN against 14.7 DN, a ratio of $1.38 = \sqrt{1.912}$ (the centre of the levels is almost exactly the stiff direction). At $L = 0$: 14.4 against 35.1 DN. At $L = 300$: 43.3 against 69.2 DN.
2. *Langevin dynamics.* The eigenvalues of $\Lambda$ are $8.1 \times 10^{-4}$ and $54.0$: condition number 67 000. A step with $\epsilon\lambda_\text{max} = 0.1$ biases the stiff variance by 2.6 % and needs $1/\epsilon\lambda_\text{min} = 670\,000$ steps per time constant of the soft direction. With the levels centred the eigenvalues are $0.0048$ and $5.0$, and the same accuracy costs 10 000 steps.
3. *MC dropout.* Dropping the gain term with $p = 0.1$ at a fitted gain of 306 gives a spread of $\sqrt{0.09} \times 306 \times 105 = 9600$ DN at $L = 105$, against a posterior standard deviation of 15 DN. To produce 15 DN the rate would have to be $2 \times 10^{-7}$. The spread is set by the rate and the size of the weight, and has no relation to what the four levels determined.
4. *Temperature.* One parameter, prior and noise variance both 1 (problem P6). A likelihood that averages $K = 4$ observations and counts them as one: $V_a = 0.5$, $E = 0.3125$, $T^\ast = 0.625$, on its way to $1/K$ as the data grow. A prior three times too wide: $V_a = 0.9$, $E = 0.82$, $T^\ast = 0.91$; with no data it would be $1/9$.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| Q1, factorised Gaussian | It always fails for a network. Result 2: too wide at the data, too narrow between; units pruned |
| Q3, differentiable likelihood | No reparametrised gradient: score-function estimator with baselines, or a relaxation |
| M1, linear model | Results 2 to 4 are exact only there. On the network they held in sign, not in size |
| S3 and a small step | Discretisation and minibatch bias at the data; instability for $\epsilon\lambda > 4$ |
| Run long compared with $1/\epsilon\lambda_\text{min}$ | Soft directions under-dispersed; chains disagree; $\hat R$ of function values far above 1 |
| Fixed dropout rate | No contraction with data; spread set by the analyst |
| Reference chains have found all functional modes | Unverifiable from the chains themselves; the resolution stated is a lower bound on the error |
| The prior describes the truth | The exact posterior is then the best forecast on average. Otherwise an approximation can score better than it, by luck of its error |

## 11. Common misconceptions

1. *"Variational inference underestimates uncertainty."* Of each weight, yes. Of a prediction at the data it overestimates it (2.3 times in the lab).
2. *"A Bayesian neural network knows what it does not know."* The exact posterior under a stated prior does, relative to that prior. The approximations in use lose most of the uncertainty between and beyond the data, which is where it was wanted.
3. *"MC dropout gives the epistemic uncertainty for free."* It gives a spread whose size is the dropout rate and whose shape is the activity of the units.
4. *"SGLD samples the posterior."* In the limit of vanishing step and infinite run. At a fixed step and a finite run it is biased in two opposite directions.
5. *"Cold posteriors show that Bayes fails for deep networks."* They show that something is misspecified or mis-sampled. With HMC and no augmentation the effect was not found.
6. *"The method closest to the HMC reference is the best forecaster."* Only if the prior is right for the problem. The two questions have different answers in the lab.
7. *"$\hat R \approx 1$ for the function values proves the reference."* It shows that the chains agree.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Prior over functions | $\mathbb V[f(x)] = s_2^2\,\mathbb E\tanh^2(ax + b) + s_c^2$; $H!\,2^H$ equivalent weight vectors | output variance $s_2^2/H$ |
| Bayes by Backprop | $\nabla_\mu\mathcal F = \mathbb E[\mathbf g] + \boldsymbol\mu/\mathbf s_0^2$; $\nabla_s\mathcal F = \mathbb E[\mathbf g \odot \boldsymbol\varepsilon] + \mathbf s/\mathbf s_0^2 - 1/\mathbf s$ | Q1–Q3 |
| Its optimum | $1/s_i^2 = \mathbb E_q[\mathcal H_{ii}] + 1/s_{0,i}^2$; linear model: $\boldsymbol\mu = \mathbf m$, $s_i^2 = 1/\Lambda_{ii}$ | Stein's lemma |
| Function space | variance ratio $c_k$ along the eigen-directions of $D^{-1/2}\Lambda D^{-1/2}$; the $c_k$ average to 1 | M1, M2 |
| Langevin | $\mathbb V_\infty = (T + \epsilon c/4)/\lambda(1 - \epsilon\lambda/4)$; approach as $(1 - \epsilon\lambda/2)^{2k}$ | S1–S3 |
| MC dropout | spread $p(1 - p)\sum_jw_j^2\phi_j(x)^2$; ridge penalty weighted by feature energy; no contraction | D1, D2 |
| Temperature | $T^\ast(x) = \boldsymbol\phi^\top E\boldsymbol\phi/\boldsymbol\phi^\top V_a\boldsymbol\phi$; equal to 1 if the model is right | C1, C2 |

- Bayes by Backprop: Blundell et al., *Weight uncertainty in neural networks* (arXiv:1505.05424). The reparametrisation gradient: Kingma & Welling (arXiv:1312.6114); Week 1.14, Result 4. Textbook treatment of variational and sampling methods for networks: Murphy, *Probabilistic Machine Learning: Advanced Topics*, chapter 17.
- Priors and the infinite-width limit: Neal, *Bayesian Learning for Neural Networks* (1996).
- In-between uncertainty: Foong, Li, Hernández-Lobato & Turner, *'In-between' uncertainty in Bayesian neural networks* (2019); Foong, Burt, Li & Turner, *On the expressiveness of approximate inference in Bayesian neural networks* (NeurIPS 2020).
- MC dropout: Gal & Ghahramani (arXiv:1506.02142); Gal, *Uncertainty in Deep Learning* (thesis, 2016). Objections: Osband, *Risk versus uncertainty in deep learning: Bayes, bootstrap and the dangers of dropout* (2016); Hron, Matthews & Ghahramani, *Variational Bayesian dropout: pitfalls and fixes* (ICML 2018). Learned rates: Gal, Hron & Kendall, *Concrete dropout* (2017). Comparison under shift: Ovadia et al. (arXiv:1906.02530).
- Langevin dynamics with stochastic gradients: Welling & Teh, *Bayesian learning via stochastic gradient Langevin dynamics* (ICML 2011); with momentum: Chen, Fox & Guestrin, *Stochastic gradient Hamiltonian Monte Carlo* (ICML 2014).
- Cold posteriors: Wenzel et al. (arXiv:2002.02405); Izmailov et al. (arXiv:2104.14421); Aitchison, *A statistical theory of cold posteriors in deep neural networks* (ICLR 2021); Noci et al., *Disentangling the roles of curation, data-augmentation and the prior in the cold posterior effect* (NeurIPS 2021); Fortuin et al., *Bayesian neural network priors revisited* (ICLR 2022); Kapoor et al., *On uncertainty, tempering, and data augmentation in Bayesian classification* (NeurIPS 2022).
- Numbers of this week: analytic ones in `tests/test_solutions.py`; those quoted from the lab are compared there with `results.json`.
