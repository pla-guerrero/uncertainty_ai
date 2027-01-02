# Hints — Week 1.13

## P1
1. $\mathbf c = 0.005\,(62.62, -61.72)$; its norm is the $u(F)$ of Week 1.1 for two inputs.
2. The weight is $p(\mathbf z)/q(\mathbf z)$ for two unit normals whose means differ by $\mathbf z^\ast$: $\exp(-\mathbf z^\top\mathbf z^\ast + \tfrac12\beta^2)$. Only the component of $\mathbf z$ along $\mathbf z^\ast$ matters; call it $t$, so that failure is $t > \beta$ and $w = e^{-\beta t + \beta^2/2}$.
3. $\mathbb E_q[w^2\mathbb 1_A] = \mathbb E_p[w\,\mathbb 1_A] = \int_\beta^\infty e^{-\beta t + \beta^2/2}\phi(t)\,dt$; complete the square to get $e^{\beta^2}\Phi(-2\beta)$. The same integral over all $t$ gives $\mathbb E_q[w^2] = e^{\beta^2}$.

## P2
1. For $x \ne x'$: $K(x, x') = q(x' \mid x)\,\alpha(x, x')$.
2. $\pi(x)q(x' \mid x)\min(1, a/b) = \min(b, a)$ with $b = \pi(x)q(x' \mid x)$, $a = \pi(x')q(x \mid x')$.
3. For (d): $K_{12} = \tfrac12\min(1, 0.3/0.2)$, $K_{21} = \tfrac12\min(1, 0.2/0.3)$, and the diagonal is one minus the rest of the row.

## P3
1. $w = \pi/q = s^D\exp\big(-\tfrac12\lVert x\rVert^2(1 - s^{-2})\big)$, and $\mathbb E_q[w^2] = \int\pi^2/q\,dx$.
2. In one dimension $\pi^2/q \propto \exp\big(-x^2(1 - \tfrac{1}{2s^2})\big)$: a Gaussian integral that converges only if $1 - \tfrac{1}{2s^2} > 0$.
3. For (d): expand $\tfrac12\log(2v - 1) - \log v$ around $v = s^2 = 1$ to second order: $-\tfrac12(v - 1)^2$.

## P4
1. Write the step as kick, drift, kick. Each changes one half of $(x, p)$ by a function of the other half.
2. Jacobian of a kick: lower block triangular with unit diagonal blocks. For reversibility, start from $(x', -p')$ and use the three defining equations in reverse order.
3. For (b): the trace is $2 - \varepsilon^2\omega^2$; a $2 \times 2$ real matrix of determinant 1 has a complex-conjugate pair of eigenvalues on the unit circle if its trace is below 2 in modulus, and a real pair $\lambda, 1/\lambda$ if it is above. For (d): the Hessian is $\begin{pmatrix} 1 + 16x_1^2 & -8x_1 \\ -8x_1 & 4\end{pmatrix}$.

## P5
1. $\tau_\text{int} = 1 + 2\sum_{t \ge 1}\rho^t$: a geometric series.
2. $x_1^{(t+1)} = r\,x_2^{(t+1)} + \text{noise}$ and $x_2^{(t+1)} = r\,x_1^{(t)} + \text{noise}$.
3. Monte Carlo standard error $= \mathrm{sd}/\sqrt{N_\text{eff}}$. For (d): $B/n$ is the sample variance of the four means, and $\hat R^2 \approx 1 + (B/n)/W$.

## P6
1. Centred: $U = \theta^2/2\tau^2 + (y - \theta)^2/2s^2 + \dots$, so $\partial^2U/\partial\theta^2 = 1/\tau^2 + 1/s^2$.
2. Non-centred: $U = z^2/2 + (y - \tau z)^2/2s^2 + \dots$, so $\partial^2U/\partial z^2 = 1 + \tau^2/s^2$.
3. Largest stable step $= 2/\sqrt{\text{curvature}}$. Compare its range over the plausible values of $\tau$.

## C1
1. The fraction of draws below a fixed value $q$ is a binomial proportion (Week 1.2). An error $\delta$ in that fraction moves the sample quantile by $\delta/f(q)$, with $f$ the density: the delta method of Week 1.3.
2. For a normal distribution at the 97.5 % point, $f = \phi(1.96)/\sigma = 0.0584/\sigma$.
3. Set the standard error to $0.01\sigma$ and solve for $N$.

## C2
1. Bernstein–von Mises needs a parameter in the interior of its space and a likelihood that identifies it.
2. How far is the true $F$ from the boundary $F = 0$, in posterior standard deviations?
3. Two data and three unknowns: which parameter's prior never washes out?

## C3
1. $p(\theta \mid y_{-j}) \propto p(\theta \mid y)/p(y_j \mid \theta)$; normalise.
2. $w^2 \propto \exp\big((y_j - \theta_j)^2/s_j^2\big)$; integrate against a normal density of variance $v$.
3. The integral converges iff $1/s_j^2 < 1/(2v)$, that is $v < s_j^2/2$.
