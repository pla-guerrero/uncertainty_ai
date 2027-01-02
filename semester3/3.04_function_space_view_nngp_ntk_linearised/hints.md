# Hints — Week 3.4

## P1
1. The gradient of $(y - wv)^2/2\sigma^2 + (w^2 + v^2)/2$ with respect to $w$ is $-(y - wv)v/\sigma^2 + w$.
2. $J = \partial(wvx)/\partial(w, v) = (vx, wx)$ at $\hat\theta$; $J^\top J/\sigma^2 = (t^2/\sigma^2)\,\mathbf 1\mathbf 1^\top$.
3. $(I + c\,\mathbf 1\mathbf 1^\top)^{-1} = I - \dfrac{c}{1 + 2c}\mathbf 1\mathbf 1^\top$ in two dimensions; $\gamma = 2 - \mathrm{tr}\,\Sigma$.

## P2
1. $\mathbf y - \hat{\mathbf f} + J\hat\theta = J\theta + \boldsymbol\varepsilon$ is a linear regression with design matrix $J$.
2. Week 1.9: $V_N^{-1} = aI + J^\top J/\sigma^2$, $\mathbf m_N = V_NJ^\top\tilde{\mathbf y}/\sigma^2$. Stationarity: $J^\top(\mathbf y - \hat{\mathbf f})/\sigma^2 = a\hat\theta$.
3. In the product $(aI + J^\top J/\sigma^2)(a^{-1}I - a^{-2}J^\top D^{-1}J)$ collect everything between $J^\top$ and $J$ and use $D - a^{-1}JJ^\top = \sigma^2I$.

## P3
1. $f = (\sqrt3 + \delta_1)(\sqrt3 + \delta_2) = 3 + \sqrt3(\delta_1 + \delta_2) + \delta_1\delta_2$.
2. The linear and the quadratic term are uncorrelated (third moments vanish), so their variances add; $\mathbb V[\delta_1 + \delta_2] = \Sigma_{11} + \Sigma_{22} + 2\Sigma_{12}$.
3. For (c): $\mathbb E[\delta^\top H\delta] = \mathrm{tr}(H\Sigma)$, and here $\nabla^2f = x\begin{pmatrix}0 & 1\\ 1 & 0\end{pmatrix}$.

## P4
1. $f$ is a sum of $m$ independent terms; $v_j$ has mean zero and is independent of $z_j$.
2. For $z \sim \mathcal N(0, k)$: $\mathbb E[\max(z, 0)^2] = k/2$ and $\mathbb E[\max(z, 0)^4] = 3k^2/2$ (half of the normal moments). Fourth cumulants of independent terms add.
3. At $\vartheta = \pi/2$ the bracket is 1. Divide by $\sqrt{K(x, x)K(x', x')}$. Is the mean of $\phi(z)$ zero?

## P5
1. $\partial f/\partial v_j = c\,\phi(z_j)$, $\partial f/\partial w_j = c\,v_j\phi'(z_j)s_wx$, $\partial f/\partial b_j = c\,v_j\phi'(z_j)s_b$ with $c = s_v/\sqrt m$.
2. At $x = x'$: $\vartheta = 0$ and $\mathbb E[\phi'(z)^2] = P(z > 0) = 1/2$.
3. $\dot\theta = J_0^\top\mathbf r$ and $\dot{\mathbf r} = -J_0\dot\theta$. Each eigen-component decays as $e^{-\lambda t}$; compare with the ridge factor $\sigma^2/(\lambda + \sigma^2)$.

## P6
1. Normal–normal update with prior precision 1 and data precision $1/\sigma^2$.
2. The minimiser is $\theta_\star = (y + \tilde\varepsilon + \sigma^2\theta_0)/(1 + \sigma^2)$; add the variances of the two independent draws.
3. Without $\tilde\varepsilon$ only $\sigma^2\theta_0/(1 + \sigma^2)$ is random.

## C1
1. Where did the input covariance come from in each case?
2. $\Sigma$ was derived under the linear model; in the null space of $J$ it is the prior.
3. A non-linear least-squares fit reports $\sigma^2(J^\top J)^{-1}$: the same object.

## C2
1. Split the error of a member into a part common to all members and a part of its own.
2. Averaging reduces only the second: $\sqrt{0.125^2 + 0.010^2/M}$.
3. Fixed-pattern noise under frame averaging; common and differential errors.

## C3
1. Week 1.9: $\sigma^2 = \text{RSS}/(N - \gamma)$ at the maximum of the evidence.
2. $\text{RSS} = N \times 0.156^2$; compare $\text{RSS}/0.2^2$ with $N - \gamma = 16.1$.
3. How many parameters were fitted, effectively, and what was the noise actually drawn?
