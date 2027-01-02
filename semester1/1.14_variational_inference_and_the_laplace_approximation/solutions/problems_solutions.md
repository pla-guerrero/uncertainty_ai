# Solutions — Week 1.14

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The expectation of $\log p(y, \theta)$ is largest when all of $q$ sits on the maximiser of the joint density: a point mass at the mode, a "posterior" of zero width. The entropy term rewards spread. Moving mass away from the mode costs energy and gains entropy, and the optimum over all densities is the $q$ for which the two balance everywhere, $q \propto \exp\log p(y, \theta)$: the posterior. If the entropy carried a weight $T$, the optimum would be $q \propto p(y, \theta)^{1/T}$, a tempered posterior that is too wide for $T > 1$ and too narrow for $T < 1$, and $\mathcal L$ would no longer bound the log evidence. The weight is 1 because form (c) is an identity with the divergence to the posterior; it is Bayes' rule and not a tuning constant.

**Section 6.** Invariant: the probability of any event, hence every quantile and expectation, and also the Kullback–Leibler divergence between two distributions (under an invertible change of variables both densities acquire the same Jacobian, which cancels in the ratio). Not invariant, for Laplace: the *density* as a function. Its values are multiplied by the Jacobian, so the place of its maximum and the curvature there belong to the variable, not to the distribution, and "normal in $\tau$" and "normal in $\log\tau$" are different families. Not invariant, for mean-field: the family. The divergence being minimised is the same number in any coordinates, but "a product of independent factors in (offset, gain)" is a different set of distributions from "a product in (signal at the mean level, gain)"; after centring, the posterior itself is nearly a member. In both cases the approximating family is tied to coordinates, and choosing the coordinates is part of choosing the approximation.

---

## P1

(a) Precisions add: $1 + 1 = 2$, mean $y/2$: $\mathcal N(1, 0.5)$. Marginally $y \sim \mathcal N(0, 2)$, so $\log p(y) = -\tfrac12\log 4\pi - y^2/4 = -1.2655 - 1 = -2.2655$.

(b) $\mathbb E_q[\log p(y \mid \theta)] = -0.9189 - \tfrac12(2.25 + 0.5) = -2.2939$. $\mathrm{KL}(q \,\|\, \text{prior}) = \tfrac12(0.25 + 0.5 - 1 + 0.6931) = 0.2216$. $\mathcal L = -2.2939 - 0.2216 = -2.5155$.

(c) $-2.2655 + 2.5155 = 0.2500$. Directly: the two densities have the same variance 0.5 and means 0.5 and 1, so $\mathrm{KL} = (0.5 - 1)^2/(2 \times 0.5) = 0.25$.

(d) $\mathbb E_q[\log p(y, \theta)] = -2.2939 + \big[-0.9189 - \tfrac12(0.25 + 0.5)\big] = -3.5879$; $\mathbb H[q] = \tfrac12\log(2\pi e \times 0.5) = 1.0724$; sum $-2.5155$.

(e) The terms of $\mathcal L$ in $s^2$ are $-\tfrac12 s^2$ (likelihood), $-\tfrac12 s^2$ (prior) and $+\tfrac12\log s^2$ (entropy). The derivative $-1 + 1/(2s^2)$ vanishes at $s^2 = \tfrac12$, whatever $m$: for a quadratic log joint the optimal width is the curvature, independent of where $q$ sits. With $q$ equal to the prior, $\mathcal N(0, 1)$, the ELBO is $-3.4189$: a gap of 1.15 nats.

## P2

(a) $\mathrm{KL}(q \,\|\, p(\theta \mid y)) = \mathbb E_q[\log q(\theta) - \log p(\theta \mid y)] = \mathbb E_q[\log q(\theta) - \log p(y, \theta)] + \log p(y)$, since $\log p(y)$ is a constant under $\mathbb E_q$. Hence $\mathcal L(q) = \log p(y) - \mathrm{KL}(q \,\|\, p(\theta \mid y))$. Writing $\log p(y, \theta) = \log p(y \mid \theta) + \log p(\theta)$: $\mathcal L = \mathbb E_q[\log p(y \mid \theta)] - \mathbb E_q[\log q(\theta) - \log p(\theta)] = \mathbb E_q[\log p(y \mid \theta)] - \mathrm{KL}(q \,\|\, p(\theta))$. Writing $-\mathbb E_q\log q = \mathbb H[q]$: $\mathcal L = \mathbb E_q[\log p(y, \theta)] + \mathbb H[q]$. The divergence is non-negative and zero only for equal distributions (Gibbs), so $\mathcal L \le \log p(y)$ with equality only at $q = p(\theta \mid y)$. It requires $q$ to vanish wherever the posterior does; otherwise the divergence is infinite.

(b) Assumptions: $f = -\log p(y, \theta)$ has an interior minimum $\hat\theta$; it is twice continuously differentiable there with positive definite Hessian $H$; the mass of the posterior lies where the quadratic expansion holds. Since $\nabla f(\hat\theta) = 0$, $f(\theta) \approx f(\hat\theta) + \tfrac12(\theta - \hat\theta)^\top H(\theta - \hat\theta)$. Then $p(y) = \int e^{-f} \approx e^{-f(\hat\theta)}(2\pi)^{d/2}\lvert H\rvert^{-1/2}$, so $\log p(y) \approx \log p(y \mid \hat\theta) + \log p(\hat\theta) + \tfrac d2\log 2\pi - \tfrac12\log\lvert H\rvert$, and $p(\theta \mid y) = e^{-f}/p(y) \approx \mathcal N(\hat\theta, H^{-1})$.

(c) $f(x) = bx - (a - 1)\log x$, $f'(x) = b - (a - 1)/x$, $\hat x = (a - 1)/b$, $f''(\hat x) = (a - 1)/\hat x^2 = b^2/(a - 1)$. So $e^{-f(\hat x)} = \big((a - 1)/b\big)^{a-1}e^{-(a-1)}$ and the Laplace value of the integral is $e^{-f(\hat x)}\sqrt{2\pi/f''} = b^{-a}\sqrt{2\pi(a - 1)}\,\big((a - 1)/e\big)^{a-1}$. Comparing with $\Gamma(a)/b^a$ gives Stirling's formula. For $a = 4$: $\sqrt{6\pi} \times (3/e)^3/6 = 4.342 \times 1.344/6 = 0.973$. Stirling's formula *is* the Laplace approximation of the Gamma integral, and its quality for small $a$ is the quality of a Laplace evidence for a skewed posterior: 3 % low here.

## P3

(a) The terms of $-\tfrac12(\theta - \mu)^\top\Lambda(\theta - \mu)$ containing $\theta_1$ are $-\tfrac12\Lambda_{11}(\theta_1 - \mu_1)^2 - \Lambda_{12}(\theta_1 - \mu_1)(\theta_2 - \mu_2)$. Taking the expectation over $q_2$ replaces $\theta_2$ by $m_2$. Completing the square: $q_1^\ast = \mathcal N\big(\mu_1 - \Lambda_{12}(m_2 - \mu_2)/\Lambda_{11},\ 1/\Lambda_{11}\big)$.

(b) $\Sigma_{11} = \Lambda_{22}/\lvert\Lambda\rvert$ and $\lvert\Lambda\rvert = \Lambda_{11}\Lambda_{22}(1 - \rho^2)$, since the correlation of $\Sigma$ and of $\Lambda$ differ only in sign. So $(1/\Lambda_{11})/\Sigma_{11} = 1 - \rho^2 = 0.1675$, and the standard deviations shrink by $\sqrt{0.1675} = 0.409$: $14.4$ DN and $0.136$.

(c) Writing $e_i = m_i - \mu_i$: $e_1 \leftarrow -(\Lambda_{12}/\Lambda_{11})e_2$, then $e_2 \leftarrow -(\Lambda_{12}/\Lambda_{22})e_1 = \rho^2 e_2$. One sweep multiplies the error by $\rho^2 = 0.832$. From 2 to 0.01 standard deviations: $\log 200/\log(1/0.832) = 28.9$, so 29 sweeps. A correlation of 0.99 would need 264.

(d) For a product $q$, $-\mathbb E_p\log q = -\sum_i\mathbb E_{p_i}\log q_i$, and each term is minimised by $q_i = p_i$, the true marginal: variances $\Sigma_{ii}$. With equal means, $\mathrm{KL}(\mathcal N(S_a) \,\|\, \mathcal N(S_b)) = \tfrac12[\mathrm{tr}(S_b^{-1}S_a) - d + \log\lvert S_b\rvert - \log\lvert S_a\rvert]$. Forward, $S_a = \Sigma$, $S_b = \mathrm{diag}(\Sigma_{ii})$: the trace is $d$ and the result is $\tfrac12\log(\prod\Sigma_{ii}/\lvert\Sigma\rvert) = -\tfrac12\log(1 - \rho^2)$. Reverse, $S_a = \mathrm{diag}(1/\Lambda_{ii})$, $S_b = \Lambda^{-1}$: the trace is again $d$ and the result is $\tfrac12\log(\prod\Lambda_{ii}/\lvert\Lambda\rvert) = -\tfrac12\log(1 - \rho^2)$. Both are 0.893 nats for the calibration line. The two optima lose the same amount of information by different choices: one keeps the marginal widths and puts mass where the posterior has none, the other stays inside the ridge and gives up the widths.

## P4

(a) From P2: mode $(a - 1)/b = 1.5$, standard deviation $\sqrt{a - 1}/b = 0.866$. $P(x < 0) = \Phi(-1.5/0.866) = \Phi(-1.732) = 4.2\,\%$. Quantile: $1.5 + 1.645 \times 0.866 = 2.92$, a quarter below the true 3.88.

(b) $p(\phi) = p(x)\,x \propto e^{a\phi - be^{\phi}}$. The negative logarithm $be^{\phi} - a\phi$ has its minimum at $e^{\phi} = a/b$, that is $x = 2$ (not 1.5), and second derivative $be^{\phi} = a = 4$ there: standard deviation 0.5 in $\phi$. Quantile: $2e^{1.645 \times 0.5} = 4.55$, 17 % above the truth. Evidence: $e^{a\log(a/b) - a}\sqrt{2\pi/a}$ against $\Gamma(a)/b^a$, a ratio of $a^ae^{-a}\sqrt{2\pi/a}/\Gamma(a) = 256 \times 0.01832 \times 1.2533/6 = 0.979$, slightly better than the 0.973 in $x$.

(c) The density is skewed to the right in $x$ and to the left in $\log x$: the logarithm over-corrects. A transformation between the two, a root, should do better. For the cube root (the classical choice for chi-square variables, which this is) the same calculation gives a 95 % quantile of 3.90 and an evidence ratio of 1.008. The Laplace approximation is as good as the coordinates are well chosen, and nothing in the method chooses them.

## P5

(a) $\ell'(\theta) = -a(\theta - \theta_0)$. $\partial\mathcal L/\partial m = \mathbb E[-a(m + s\varepsilon - \theta_0)] = -a(m - \theta_0)$. $\partial\mathcal L/\partial\log s = \mathbb E[-a(m + s\varepsilon - \theta_0)\,s\varepsilon] + 1 = -as^2 + 1$. Optimum: $m = \theta_0$, $s^2 = 1/a$. The family contains the posterior and variational inference returns it.

(b) The estimate is $-a(m - \theta_0) - as\varepsilon$, with variance $a^2s^2$; at the optimum, $a$.

(c) At the optimum $q = e^{\ell}/Z$ with $Z = e^{c_0}\sqrt{2\pi/a}$, so $\ell(\theta) - \log q(\theta) = \log Z$ for every $\theta$. The estimate is $\log Z\,(\theta - m)/s^2 = \log Z\cdot\varepsilon/s$: mean zero, as it must be at an optimum, and variance $a(\log Z)^2$. For $a = 4$, $c_0 = 3$: $\log Z = 3 + \tfrac12\log(\pi/2) = 3.226$; variances 4 (reparametrisation) and $4 \times 10.41 = 41.6$ (score function).

(d) The reparametrisation variance does not change: it sees only the derivative of $\ell$. The score-function variance becomes $4 \times 13.226^2 = 700$: it depends on an additive constant of the log joint, which carries no information about the posterior. Remedy: since $\mathbb E_q[\nabla\log q] = 0$, any constant may be subtracted from $\ell - \log q$ without bias. Subtracting a running estimate of the ELBO (a baseline, the simplest control variate) removes the constant; here it makes the variance at the optimum exactly zero, below that of the reparametrisation estimator. Which estimator is better is not a theorem: one is driven by the curvature of the log joint, the other by the fluctuation of $\ell - \log q$.

## P6

(a) With $f = e^{-\theta}$, $f' = -f$, $f'' = f$: the second derivative of $(y - f)^2/2\sigma^2 + (\theta - 1.1)^2/(2 \times 0.05^2)$ is

$$\underbrace{\frac{f^2}{\sigma^2}}_{\text{Gauss–Newton}} \;-\; \underbrace{\frac{(y - f)\,f}{\sigma^2}}_{\text{residual} \times \text{curvature}} \;+\; \underbrace{\frac{1}{0.05^2}}_{\text{prior}} .$$

(b) $f = e^{-1.0149} = 0.3624$, residual $y - f = 0.0376$. Gauss–Newton term $0.1314/0.0004 = 328.4$; residual term $-0.0376 \times 0.3624/0.0004 = -34.0$; prior 400. Full Hessian 694.4, standard deviation 0.0379. Gauss–Newton 728.4, standard deviation 0.0371, 2.4 % narrower. (The exact posterior, on a grid, has standard deviation 0.0380.) The residual is not small here because the prior pulls the mode away from the data.

(c) The expectation of the likelihood's second derivative over $y \sim \mathcal N(f, \sigma^2)$ is $f^2/\sigma^2 - \mathbb E[y - f]\,f/\sigma^2 = f^2/\sigma^2$: the residual term has mean zero.

(d) The likelihood part is $f(2f - y)/\sigma^2$, negative for $y > 2f = 0.725$. For such an observation the negative log likelihood is concave at this $\theta$: the point lies beyond the inflection of the misfit, and a Newton step would move away from the minimum. Gauss–Newton still returns 328.4, because it does not depend on $y$ at all. That is its robustness (always a valid precision) and its limitation (it reports the curvature of the linearised model, whatever the data say).

---

## C1

$\mathbb V[\mu] = (s^2 + \tau^2)/J = 0.0625/8$: standard deviation 0.088 %. In $(\mu, \theta_j)$ mean-field returns $\tau/\sqrt J = 0.053\,\%$, a ratio of $\sqrt{1 - B} = 0.60$ with $B = 0.04/0.0625 = 0.64$. In $(\mu, \eta_j)$ it returns $s/\sqrt J = 0.071\,\%$, a ratio of $\sqrt B = 0.80$. These sessions are noisier than they differ ($B > \tfrac12$), so the non-centred coordinates are the better of the two, and neither is good. For one $\theta_j$ in the first coordinates mean-field gives the conditional variance $(1 - B)s^2 = 0.0144$, and the truth adds $B^2\,\mathbb V[\mu] = 0.0032$: a ratio of standard deviations of 0.90. The group values suffer least, the population mean most: the same ordering as in the lab.

## C2

The ELBO of $M_1$ is its log evidence minus $\mathrm{KL}(q \,\|\, \text{posterior}) = -\log 0.41 + 0.41^2/2 - \tfrac12 = 0.476$ nats. $M_0$ has no parameter and nothing to approximate. The Bayes factor becomes $2.24 \times e^{-0.476} = 2.24 \times 0.62 = 1.39$. The comparison favours the model whose posterior the family fits best: the one with fewer, or less correlated, parameters. That penalty comes on top of the Occam factor, which is legitimate, and is an approximation error reported as evidence.

## C3

Sensitivities $c_\text{in} = 1/(1 - d) = 1.667$ and $c_\text{out} = -d/(1 - d) = -0.667$; uncertainties $0.005 \times 62.62 = 0.313$ and $0.005 \times 154.29 = 0.771$; contributions $0.522$ and $-0.514$.

- Full covariance: $u^2 = 0.2723 + 0.2645 - 2 \times 0.95 \times 0.522 \times 0.514 = 0.0269$, $u(F) = 0.164$.
- Independent marginals: $u(F) = \sqrt{0.5368} = 0.733$.
- Mean-field: each variance times $1 - 0.95^2 = 0.0975$, no covariance: $u(F) = 0.733 \times 0.312 = 0.229$.

Full < mean-field < independent. Mean-field reports each radiance 3.2 times too precisely and $F$ 40 % too uncertain, because $F$ is the combination of the two radiances that the common calibration error leaves almost untouched: the short axis of the ellipse, where a product distribution is too wide. It is the radiance of the calibration line again, one step further down the chain.
