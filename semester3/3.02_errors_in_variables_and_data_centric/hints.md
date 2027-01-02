# Hints — Week 3.2

## P1
1. $\lambda$ is the population variance over the population variance plus the noise variance.
2. $\sigma_F = \sqrt{0.5368}$; $\sqrt\lambda = 0.763$.
3. For (e): set $0.1306 + 0.1816/N = 0.5368/N$.

## P2
1. $\mathrm{Cov}(\mathbf x) = \Sigma_\xi + \Sigma_\delta$.
2. $\mathrm{Cov}(\mathbf x, y) = \mathrm{Cov}(\boldsymbol\xi + \boldsymbol\delta, \boldsymbol\beta^\top\boldsymbol\xi + \epsilon)$: only one of the four terms survives.
3. For (d): now $\mathrm{Cov}(\mathbf x, \boldsymbol\xi) = \mathrm{Cov}(\mathbf x)$, because $\boldsymbol\delta$ is uncorrelated with $\mathbf x$.

## P3
1. $W = \begin{pmatrix}1 & -1\\ \tfrac12 & \tfrac12\end{pmatrix}$, $\mathbf v = (2, 1)$; $\mathbf J = \mathbf v^\top D\,W$ with $D = \mathrm{diag}(1 - \tanh^2(W\mathbf x))$.
2. $\tanh 0.2 = 0.1974$, $\tanh 0.9 = 0.7163$.
3. $u^2 = u_x^2\,(J_1^2 + J_2^2 + 2\rho J_1J_2)$. For (c): $\tanh 2 = 0.9640$, and $\tanh 9$ is 1 to seven digits.

## P4
1. Substitute $\mathbf x = r\,\mathbf g + F\,\mathbf 1$ into $\mathbf J\mathbf x$.
2. $1.650/0.660 = 2.5 = 1/d$: what does that make $\mathbf J\mathbf g$?
3. A common relative error $\varepsilon$ changes the output by $\varepsilon\,\mathbf J\mathbf x$. For (c): $\mathbf J\mathbf g \times \Delta r$, and compare with the sensitivity to the band depth.

## P5
1. Write $p(x) = \int p(\xi)\,\varphi_\sigma(x - \xi)\,d\xi$ and differentiate under the integral.
2. $\varphi_\sigma'(x - \xi) = \varphi_\sigma(x - \xi)\,(\xi - x)/\sigma^2$.
3. For (b): $p(x)$ is normal with variance $\tau^2 + \sigma^2$. For (c): $a = 2.047$, $\varphi(a) = 0.0491$, $2\Phi(a) - 1 = 0.9594$.

## P6
1. (a) $\tilde p = 0.8\,p + 0.2\,(1 - p)$. (b) Compare $\tilde p_2 = 0.35\,p_1 + 0.95\,p_2$ with $\tilde p_1 = 0.65\,p_1 + 0.05\,p_2$.
2. (c) Weight the kept fractions by the class proportions. (d) Majority of three: all three right, or exactly two.
3. (e) Conditional variance $= \mathbb V[L_\text{in}] - \mathrm{Cov}^2/\mathbb V[L_\text{out}]$; multiply the standard deviation by $|\beta_\text{in}|$.

## C1
1. Week 1.9, normal–normal: precisions add.
2. Weight of the data: prior variance over prior plus data variance.
3. Week 1.10: the prior's mean and variance estimated from the ensemble.

## C2
1. For a forecast $\mathcal N(m, s^2)$ whose error has variance $v$: $\mathbb E[-\log p] = \tfrac12\log(2\pi s^2) + v/(2s^2)$.
2. (i) $s^2 = v = 0.5368$. (ii) $s^2 = v = 0.3129$. (iii) $s^2 = 0.1824$, $v = 0.3129$.
3. Week 1.11: calibration against sharpness.

## C3
1. Week 1.7, Result 3.
2. The differential mode of Week 1.6 has gain $(A + B)/2$.
3. With the reference the gain becomes $F\,d/(1 - d)$, and the requirement moves to $\rho$.
