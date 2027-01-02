# Hints — Week 1.14

## P1
1. Normal–normal update of Week 1.9: precisions add. The evidence is the marginal of $y$: prior variance plus noise variance.
2. $\mathbb E_q[(y - \theta)^2] = (y - m)^2 + s^2$ and $\mathbb E_q[\theta^2] = m^2 + s^2$.
3. $\log p(y) = -\tfrac12\log 4\pi - 1 = -2.2655$. For (e), differentiate $-\tfrac12 s^2 - \tfrac12 s^2 + \tfrac12\log s^2$.

## P2
1. $\mathrm{KL}(q \,\|\, p(\theta \mid y)) = \mathbb E_q[\log q - \log p(\theta \mid y)]$ and $p(\theta \mid y) = p(y, \theta)/p(y)$.
2. Form (b): split $\log p(y, \theta) = \log p(y \mid \theta) + \log p(\theta)$. Form (c): split off $-\mathbb E_q\log q$. For the Laplace evidence: $\int\exp[-\tfrac12\mathbf u^\top H\mathbf u]\,d\mathbf u = (2\pi)^{d/2}\lvert H\rvert^{-1/2}$.
3. For (c): $f'(x) = b - (a - 1)/x$, so $\hat x = (a - 1)/b$ and $f''(\hat x) = b^2/(a - 1)$.

## P3
1. Keep only the terms of $-\tfrac12(\theta - \mu)^\top\Lambda(\theta - \mu)$ that contain $\theta_1$, then replace $\theta_2$ by its mean under $q_2$.
2. $\Sigma_{11} = \Lambda_{22}/\lvert\Lambda\rvert$ and $\rho^2 = \Lambda_{12}^2/(\Lambda_{11}\Lambda_{22})$.
3. Insert the update of $m_1$ into that of $m_2$: the error is multiplied by $\Lambda_{12}^2/(\Lambda_{11}\Lambda_{22})$. For (d): a product $q$ makes $-\mathbb E_p\log q$ a sum over coordinates, each minimised by the marginal; then use $\mathrm{KL}$ between normals with equal means, $\tfrac12[\mathrm{tr}(S_p^{-1}S_q) - d + \log\lvert S_p\rvert - \log\lvert S_q\rvert]$.

## P4
1. In $x$: $f(x) = bx - (a - 1)\log x$, as in P2.
2. The density of $\phi = \log x$ is $p(x)\,x \propto e^{a\phi - be^{\phi}}$. Its mode is at $e^{\phi} = a/b$ and the second derivative of the negative logarithm there is $a$.
3. Evidence in $\phi$: $e^{a\log(a/b) - a}\sqrt{2\pi/a}$ against $\Gamma(a)/b^a$. For (c): think of a transformation between the identity and the logarithm.

## P5
1. $\ell'(\theta) = -a(\theta - \theta_0)$; insert $\theta = m + s\varepsilon$.
2. $\mathbb E[\ell'(m + s\varepsilon)\,s\varepsilon] = -as^2$. The variance of $-a(m - \theta_0) - as\varepsilon$ is $a^2s^2$.
3. At the optimum $q = e^{\ell}/Z$ exactly, so $\ell - \log q$ is the constant $\log Z = c_0 + \tfrac12\log(2\pi/a)$.

## P6
1. With $f(\theta) = e^{-\theta}$: $f' = -f$, $f'' = f$. The negative log likelihood is $(y - f)^2/2\sigma^2$.
2. Second derivative: $\big[f'^2 - (y - f)f''\big]/\sigma^2 = f(2f - y)/\sigma^2$. At $\hat\theta$, $f = 0.3624$.
3. Fisher information: the expectation of the second derivative over $y \sim \mathcal N(f, \sigma^2)$; the residual has mean zero.

## C1
1. Week 1.10: marginally $y_j \sim \mathcal N(\mu, s^2 + \tau^2)$, so $\mathbb V[\mu] = (s^2 + \tau^2)/J$.
2. Mean-field returns $1/\Lambda_{\mu\mu}$: $\tau^2/J$ in the first coordinates, $s^2/J$ in the second.
3. $B = 0.64$. For $\theta_j$: mean-field gives the conditional variance $(1 - B)s^2$; the truth adds $B^2\,\mathbb V[\mu]$.

## C2
1. The ELBO is the log evidence minus $\mathrm{KL}(q \,\|\, \text{posterior})$; $M_0$ has no parameter and no gap.
2. Week 1.11: $\mathrm{KL}\big(\mathcal N(m, \kappa^2v) \,\|\, \mathcal N(m, v)\big) = -\log\kappa + \kappa^2/2 - \tfrac12$.
3. The gap is 0.476 nats; multiply the Bayes factor by $e^{-0.476}$.

## C3
1. Week 1.1: $c_\text{in} = 1/(1 - d)$, $c_\text{out} = -d/(1 - d)$; the two contributions are $0.522$ and $-0.514$.
2. Full: $u^2 = 0.522^2 + 0.514^2 - 2 \times 0.95 \times 0.522 \times 0.514$.
3. Mean-field: each variance is multiplied by $1 - \rho^2$ and the covariance is dropped.
