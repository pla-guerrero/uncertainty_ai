# Hints — Week 2.1

## P1
1. $k(x_\ast, x_1) = e^{-1/2}$; $K_y = s^2 + \sigma^2$.
2. One observation: mean $= k_\ast y_1/K_y$, variance $= s^2 - k_\ast^2/K_y$.
3. Two observations at equal distance from $x_\ast$: $K_y^{-1}(1, 1)^\top = (1, 1)^\top/(1.25 + e^{-2})$. For (d): what do the two weights sum to, and what does the remainder multiply?

## P2
1. $\mathrm{Cov}(\mathbf a - M\mathbf b, \mathbf b) = C - MB$.
2. Uncorrelated and jointly normal means independent; then $\mathbf a = \mathbf z + CB^{-1}\mathbf b$ with $\mathbf b$ fixed.
3. $V_N^{-1}V_0\Phi^\top = \Phi^\top + \Phi^\top\Phi V_0\Phi^\top/\sigma^2 = \Phi^\top K_y/\sigma^2$.

## P3
1. $\partial K_y^{-1} = -K_y^{-1}(\partial K_y)K_y^{-1}$ and $\partial\log\lvert K_y\rvert = \mathrm{tr}(K_y^{-1}\partial K_y)$.
2. The residual is $\mathbf y - KK_y^{-1}\mathbf y = \sigma^2\boldsymbol\alpha$; $N - \gamma = \sigma^2\mathrm{tr}K_y^{-1}$.
3. For $\ell \to \infty$, $K_y$ has eigenvalue $\sigma^2 + Ns^2$ along $\mathbf 1$ and $\sigma^2$ otherwise: $\mathbf y^\top K_y^{-1}\mathbf y = \sum(y_i - \bar y)^2/\sigma^2 + N\bar y^2/(\sigma^2 + Ns^2)$.

## P4
1. Conditional covariance: $k_{13} - k_{12}k_{23}/k_{22}$.
2. $\mathbf k_\ast = s^2a\,(1, 1)$ and $K = s^2\begin{pmatrix}1 & a^2\\ a^2 & 1\end{pmatrix}$; $K^{-1}(1, 1)^\top = (1, 1)^\top/\big(s^2(1 + a^2)\big)$.
3. By symmetry the ordinary-kriging weights are $\tfrac12$ each; get $\lambda$ from one row of $K\mathbf w + \lambda\mathbf 1 = \mathbf k_\ast$; variance $k_{\ast\ast} - \mathbf w^\top\mathbf k_\ast - \lambda$. Far away, $\mathbf k_\ast = 0$.

## P5
1. Put observation $i$ first and write $K_y$ in blocks $\kappa$, $\mathbf c^\top$, $\mathbf c$, $B$.
2. The top-left element of the inverse is $1/(\kappa - \mathbf c^\top B^{-1}\mathbf c)$, and the rest of the first row is $-[K_y^{-1}]_{ii}\,\mathbf c^\top B^{-1}$.
3. For (c): which of the two sums equals a quantity that the hyperparameters were chosen to maximise? Where are the left-out points, relative to the gaps between data?

## P6
1. Sums and products of kernels are kernels. For the difference, look at the $2 \times 2$ matrix for two distinct inputs.
2. $(x - c)^2 + (x' - c)^2 = 2\big(c - \tfrac{x + x'}{2}\big)^2 + \tfrac12(x - x')^2$.
3. $\mathbb E\big[(f(x + h) - f(x))^2\big]/h^2 = 2\big(k(0) - k(h)\big)/h^2$; let $h \to 0$. For (d): $\gamma = \sum_i\kappa_i/(\kappa_i + \sigma^2)$.

## C1
1. Week 1.7: $\partial F/\partial d = -254.6$, and $d = 0.40$.
2. $u(F) = 254.6 \times 0.40 \times u_\text{rel}(d)$.
3. Week 1.1: independent errors average down by $\sqrt{100}$; the GP map's by the factor given. Where did the GP's small per-pixel uncertainty come from?

## C2
1. Standard deviation of a binomial proportion at $p = 0.95$, $n = 400$.
2. $0.95^{400}$.
3. Week 1.11: proper scores reward calibration and sharpness together. Are the errors at two nearby test inputs independent?

## C3
1. Week 1.10: estimating the prior from the data and then conditioning on it.
2. Which quantity is infinite-dimensional here?
3. More points on the same interval: does the number of length-scales spanned change?
