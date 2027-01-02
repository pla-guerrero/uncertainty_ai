# Solutions — Week 3.4

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The linearised output at the training inputs is $\hat{\mathbf f} + J\delta$. A draw $\delta$ in the null space of $J$ changes it by nothing, however large the draw: the prior-wide directions are invisible there, and the only variance that reaches the training inputs comes from the row space of $J$, where the data have made $\Sigma$ small. (The linearised variance of $f$ at a training input is a GP posterior variance at a point that was observed with noise $\sigma$, and is below $\sigma^2$: 0.087 against 0.2 in the lab.) Away from the data $J(x_\ast)$ has a component in the former null space, and the predictive widens by the prior variance in that component, which is what a predictive should do. The network evaluates the same draw differently: $f(x_i;\hat\theta + \delta) = \hat f_i + J_i\delta + \tfrac12\delta^\top\nabla^2f_i\,\delta + \dots$, and a null-space draw of prior size removes the second term and leaves the third, which is of the size of the prior's own variation because the prior variance is not small on the scale over which $J$ changes. So the sampled predictive spreads at the training inputs by about the prior's amount. Both facts are one fact: "$J\delta = 0$" means "no change" for the linear model and "no first-order change" for the network.

**Section 8.** It is not. A member deviates from the ensemble mean at the training inputs by $\sigma^2(\Theta + \sigma^2I)^{-1}\mathbf f_0$: the part of its initial function that survived the fit. That quantity goes to zero as the fit becomes exact, whatever the noise in the data. All members were given the same twenty numbers, so the error that the noise realisation causes is common to all of them and cannot appear in their disagreement. The spread estimates how sensitive the training outcome is to the initialisation. It becomes an estimate of how well $f$ is known only when everything that is uncertain is redrawn for each member: the noise (a noisy copy of the targets) and the prior (an initial function with the prior covariance, kept in the undetermined directions by the pull towards the initial weights). That is Result 6.

---

## P1

(a) The gradient with respect to $w$ is $-(y - wv)v/\sigma^2 + w$. On $w = v = t \ne 0$: $(y - t^2)/\sigma^2 = 1$, so $t^2 = 3.25 - 0.25 = 3$; $\hat\theta = (1.732, 1.732)$ and $\hat f = 3$. (The other stationary point, $t = 0$, has the larger objective: 21.1 against 3.1.)

(b) $J = (1.732, 1.732)$, $J^\top J/\sigma^2 = 12\,\mathbf 1\mathbf 1^\top$, $\Sigma^{-1} = I + 12\,\mathbf 1\mathbf 1^\top$, $\Sigma = I - \tfrac{12}{25}\mathbf 1\mathbf 1^\top = \begin{pmatrix}0.52 & -0.48\\ -0.48 & 0.52\end{pmatrix}$. Eigenvalue $1 - 0.96 = 0.04$ along $(1, 1)$ and $1$ along $(1, -1)$.

(c) Weight space: $J_\ast\Sigma J_\ast^\top = 3x_\ast^2(0.52 + 0.52 - 0.96) = 0.24\,x_\ast^2$. Function space: $C = JJ^\top = 6$, $c_\ast = 6x_\ast$, $c_{\ast\ast} = 6x_\ast^2$, and $6x_\ast^2 - 36x_\ast^2/6.25 = 0.24\,x_\ast^2$.

(d) $\gamma = 2 - \mathrm{tr}\,\Sigma = 2 - 1.04 = 0.96$. Predictive standard deviation $\sqrt{0.24 + 0.25} = 0.70$.

## P2

(a) With $f_\text{lin}$ the observation equation is $\tilde{\mathbf y} = J\theta + \boldsymbol\varepsilon$, $\tilde{\mathbf y} = \mathbf y - \hat{\mathbf f} + J\hat\theta$. By Week 1.9 the posterior is $\mathcal N(\mathbf m_N, V_N)$ with $V_N = (aI + J^\top J/\sigma^2)^{-1} = \Sigma$ and $\mathbf m_N = \Sigma J^\top\tilde{\mathbf y}/\sigma^2$. **Stationarity** of the network's log posterior, $J^\top(\mathbf y - \hat{\mathbf f})/\sigma^2 - a\hat\theta = 0$, gives $J^\top\tilde{\mathbf y}/\sigma^2 = a\hat\theta + J^\top J\hat\theta/\sigma^2 = \Sigma^{-1}\hat\theta$, hence $\mathbf m_N = \hat\theta$. The covariance did not need it.

(b) $f_\text{lin}(x_\ast) = f(x_\ast;\hat\theta) + J_\ast(\theta - \hat\theta)$ is linear in $\theta \sim \mathcal N(\hat\theta, \Sigma)$: $\mathcal N\big(f(x_\ast;\hat\theta), J_\ast\Sigma J_\ast^\top\big)$. A new observation adds independent noise: variance $J_\ast\Sigma J_\ast^\top + \sigma^2$.

(c) With $D = a^{-1}JJ^\top + \sigma^2I$: $(aI + J^\top J/\sigma^2)(a^{-1}I - a^{-2}J^\top D^{-1}J) = I + a^{-1}J^\top\big[\sigma^{-2}I - D^{-1} - \sigma^{-2}a^{-1}JJ^\top D^{-1}\big]J$, and the bracket is $\sigma^{-2}\big[D - \sigma^2I - a^{-1}JJ^\top\big]D^{-1} = 0$. So $\Sigma = a^{-1}I - a^{-2}J^\top D^{-1}J$ and $J_\ast\Sigma J_\ast^\top = a^{-1}J_\ast J_\ast^\top - (a^{-1}J_\ast J^\top)D^{-1}(a^{-1}JJ_\ast^\top)$: the GP posterior variance for the kernel $c(x, x') = a^{-1}J(x)J(x')^\top$, the empirical neural tangent kernel at $\hat\theta$ times the prior variance.

(d) It is the exact posterior predictive of the model that is linear in the weights with features $J(x;\hat\theta)$, under the prior $\mathcal N(0, a^{-1}I)$ and the stated noise. It says nothing about the network away from $\hat\theta$: not about other modes, not about the weights in the directions where the two models differ, and it is only as good as the tangent features and the prior precision.

## P3

(a) $f = 3 + \sqrt3(\delta_1 + \delta_2) + \delta_1\delta_2$. Mean $3 + \Sigma_{12} = 2.52$. The two random terms are uncorrelated, so the variance is $3 \times (0.52 + 0.52 - 0.96) + (0.52^2 + 0.48^2) = 0.24 + 0.5008 = 0.7408$: standard deviation 0.86.

(b) GLM: $3.00 \pm 0.49$. Exact: $2.96 \pm 0.50$. Sampled: $2.52 \pm 0.86$. The sampled predictive has moved away from the observation of 3.25 by almost one of the exact standard deviations and is 70 % too wide. The direction is $(1, -1)$: it has the prior variance 1 under $\Sigma$, because $J(1, -1)^\top = 0$. The linear model sees no change of $f$ along it. The network sees $(\sqrt3 + \delta)(\sqrt3 - \delta) = 3 - \delta^2$: a change that is always negative and of order one for a draw of order one. The exact posterior knows that the data forbid such a change; $\Sigma$, derived from the linear model, does not.

(c) $f(x_\ast;\hat\theta + \delta) = \hat f_\ast + J_\ast\delta + \tfrac12\delta^\top\nabla^2f\,\delta + O(\lVert\delta\rVert^3)$. The linear term has mean zero and $\mathbb E[\delta^\top H\delta] = \mathrm{tr}(H\,\mathbb E[\delta\delta^\top]) = \mathrm{tr}(H\Sigma)$. Here $\nabla^2f = x_\ast\begin{pmatrix}0 & 1\\ 1 & 0\end{pmatrix}$, so the correction is $x_\ast\Sigma_{12} = -0.48$ at $x_\ast = 1$, exactly (the network is quadratic in its weights).

## P4

(a) $f = \sum_j t_j$ with $t_j = (s_v/\sqrt m)v_j\phi(z_j)$, independent across $j$. $\mathbb E\,t_j = 0$ since $v_j$ is independent of $z_j$ and has mean zero; for $j \ne l$, $\mathbb E[t_j(x)t_l(x')] = \mathbb E[t_j(x)]\,\mathbb E[t_l(x')] = 0$; and $\mathbb E[t_j(x)t_j(x')] = (s_v^2/m)\,\mathbb E[v_j^2]\,\mathbb E[\phi(z_j)\phi(z_j')]$. Summing over $j$ gives $s_v^2\,\mathbb E[\phi\phi']$ for every $m$. The limit is needed for the distribution to be normal, and only a normal prior over functions has a posterior given by the conditioning formula.

(b) $\mathbb E[\phi^2] = \tfrac12\mathbb E[z^2] = k/2$, so $K(x, x) = s_v^2k/2$. $\mathbb E[\phi^4] = \tfrac12 \cdot 3k^2$. The fourth cumulant of one term is $(s_v^4/m^2)\big(3 \cdot \tfrac32k^2 - 3 \cdot \tfrac14k^2\big)$, of the sum $m$ times that, and the squared variance is $s_v^4k^2/4$: excess kurtosis $(18 - 3)/m = 15/m$. Below 0.1 needs $m > 150$.

(c) At $\vartheta = \pi/2$: $K(x, x') = s_v^2\sqrt{k_{11}k_{22}}/2\pi$, and $\sqrt{K(x, x)K(x', x')} = s_v^2\sqrt{k_{11}k_{22}}/2$. The correlation is $1/\pi = 0.318$. Uncorrelated normal pre-activations are independent, so $\mathbb E[\phi(z)\phi(z')] = \mathbb E[\phi(z)]\,\mathbb E[\phi(z')]$, and the mean of a ReLU is not zero: $\sqrt{k/2\pi}$. Every hidden unit carries a positive offset that is common to all inputs. An odd activation such as erf or tanh gives zero.

## P5

(a) With $c = s_v/\sqrt m$: $\partial f/\partial v_j = c\,\phi(z_j)$, $\partial f/\partial w_j = c\,v_j\phi'(z_j)s_wx$, $\partial f/\partial b_j = c\,v_j\phi'(z_j)s_b$. Hence $\hat\Theta_\theta(x, x') = \dfrac{s_v^2}{m}\sum_j\big[\phi(z_j)\phi(z_j') + v_j^2\phi'(z_j)\phi'(z_j')(s_w^2xx' + s_b^2)\big]$. Its terms are identically distributed, $\mathbb E[v_j^2] = 1$ and $v_j$ is independent of $z_j$: $\mathbb E\,\hat\Theta = s_v^2\,\mathbb E[\phi\phi'] + s_v^2\,k(x, x')\,\mathbb E[\phi'(z)\phi'(z')] = K + s_v^2\,k\,\mathbb E[\phi'\phi']$, at every width.

(b) At $x = x'$, $\mathbb E[\phi'(z)^2] = P(z > 0) = \tfrac12$, so $\Theta(x, x) = s_v^2k/2 + s_v^2k/2 = s_v^2k = 2K(x, x)$: half of the tangent kernel's diagonal comes from the hidden layer. With the lab's scales $k = 1 + 9 = 10$ at $x = 1$: $K = 20$ and $\Theta = 40$.

(c) $\dot\theta = -\nabla_\theta\tfrac12\lVert\mathbf y - \mathbf f\rVert^2 = J_0^\top\mathbf r$ and $\dot{\mathbf r} = -\dot{\mathbf f} = -J_0\dot\theta = -\hat\Theta_0\mathbf r$, a linear equation with constant matrix: $\mathbf r_t = e^{-\hat\Theta_0t}\mathbf r_0$. A component along an eigenvector with eigenvalue $\lambda$ decays as $e^{-\lambda t}$. For $\lambda = 10$ it reaches 1 % at $t = \ln 100/10 = 0.46$; then the component with $\lambda = 0.1$ is at $e^{-0.046} = 95.5\,\%$. Stopping at that time fits the directions of data space in which the kernel has large eigenvalues and leaves the others at their initial values. That is what the noise term does in a GP posterior mean, whose filter is $\lambda/(\lambda + \sigma^2)$: early stopping is a regulariser with an effective noise variance of about $1/t$, and the number of fitted directions is an effective number of parameters.

## P6

(a) Precisions add: $\mathcal N\Big(\dfrac{y}{1 + \sigma^2},\ \dfrac{\sigma^2}{1 + \sigma^2}\Big)$.

(b) Setting the derivative to zero: $\theta_\star = (y + \tilde\varepsilon + \sigma^2\theta_0)/(1 + \sigma^2)$. Mean $y/(1 + \sigma^2)$. Variance $(\sigma^2 + \sigma^4)/(1 + \sigma^2)^2 = \sigma^2/(1 + \sigma^2)$. Both are the posterior's, and $\theta_\star$ is normal.

(c) Only $\sigma^2\theta_0/(1 + \sigma^2)$ is random: standard deviation $\sigma^2/(1 + \sigma^2)$, and the ratio to the posterior's $\sigma/\sqrt{1 + \sigma^2}$ is $\sigma/\sqrt{1 + \sigma^2}$ as well. For $\sigma = 0.2$: posterior 0.196, ensemble 0.038, ratio 0.196. The better the data, the more the plain ensemble under-states: its spread falls like $\sigma^2$ where the posterior's falls like $\sigma$.

(d) At $\theta_\star = y$, from any start: spread zero. It has forgotten the prior (nothing holds the member near its initial value) and it never knew the noise (every member saw the same $y$). This is the scalar picture of an unregularised ensemble trained to convergence at its training inputs. The lab's plain ensemble is case (c): 0.010 against 0.125.

---

## C1

In the FLD budget the joint distribution of the inputs was established independently of the propagation model: from calibration, from data sheets, from repeated observations. Monte Carlo then propagates that distribution through the exact measurement model, and the first-order formula is an approximation of the same calculation. In the lab the covariance $\Sigma$ of the weights was itself derived from the linear model. In the directions the data do not determine it reports the prior variance, which is the correct posterior variance only if those directions do nothing at the training inputs, that is, only within the linear model. Pushing draws from $\Sigma$ through the network uses the input distribution with a model it was not derived for. The rule "trust Monte Carlo" presupposes that the input distribution is right for the model being sampled.

The same failure occurs in a calibration budget whenever a non-linear model is fitted by least squares, its parameter covariance is taken from the fit as $\sigma^2(J^\top J)^{-1}$ (a Gauss–Newton matrix), and some combination of parameters is poorly determined: for instance offset, gain and a non-linearity coefficient fitted to levels that span a small range. Sampling that covariance through the non-linear calibration function is then the sampled Laplace approximation. The calibration line of Week 1.9 is linear in its parameters and is safe.

## C2

The error of the ensemble mean is the error of the posterior mean, with standard deviation 0.125, plus the average of the members' own deviations: $\sqrt{0.125^2 + 0.010^2/50} = 0.125$, and 0.125 for infinitely many. A single member has $\sqrt{0.125^2 + 0.010^2} = 0.1254$. The number of members buys nothing, because what limits the result is common to all of them: the twenty noisy points and the finite information in them. The same structure: averaging frames does not remove the fixed pattern (Week 1.5); a common calibration error does not average out over pixels, while the differential part does (Week 1.6); fully correlated inputs in the law of propagation (Week 1.1). In each case the spread among repeats measures only the part that differs between repeats.

## C3

(a) $\text{RSS} = 20 \times 0.156^2 = 0.487$ and $N - \gamma = 16.1$: $\hat\sigma = \sqrt{0.487/16.1} = 0.174$. (One step, because $\gamma$ itself depends on $\sigma$.)

(b) $\text{RSS}/\sigma^2 = 0.487/0.04 = 12.2$ on 16.1 degrees of freedom; $P(\chi^2_{16.1} \le 12.2) = 0.26$. No evidence against $\sigma = 0.2$.

(c) Residuals are smaller than the noise in any fit, because the fitted parameters absorb part of it: with $\gamma$ effective parameters the sum of squares is spread over $N - \gamma$ degrees of freedom, not $N$. Here about four were fitted, and the particular noise drawn had an rms of 0.137, below its expectation. Over-fitting would show as $\gamma$ approaching $N$ and as a loss of test-set score, neither of which happened: the linearised predictive scores 0.07 on the test set against 0.25 for the true function with the true noise.
