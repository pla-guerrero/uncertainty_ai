# Hints — Week 4.5

## P1
1. The gradient of $\ell_i$ is $\theta - y_i$, its Hessian is 1.
2. $H = 3$. Without example $i$ the mean is $(15 - y_i)/2$.
3. $h_i = 1 \cdot H^{-1} \cdot 1 = 1/3$; $s^2 = 26/2$.

## P2
1. (a) $G(\theta, w) = \sum_iw_i\nabla\ell_i + \nabla\Omega$. What must hold at $(\hat\theta, \mathbf 1)$ for the theorem to apply?
2. (b) Insert $U_i = -H^{-1}\mathbf g_i$. Bootstrap weights have covariance $I - \frac1n\mathbf 1\mathbf 1^\top$.
3. (c) $K\hat\theta_{-i} = X^\top\mathbf y - \mathbf x_ir_i$ with the leave-one-out residual $r_i$. Subtract from $K\hat\theta = X^\top\mathbf y$, then multiply by $\mathbf x_i^\top$.

## P3
1. The change of the prediction at $\mathbf x$ from one removal is $he/(1 - h)$.
2. For the pair: $\mathbf x^\top K^{-1}X_S^\top(I - H_{SS})^{-1}\mathbf e_S$ with all elements of $H_{SS}$ equal to $h$.
3. $(I - h\mathbf 1\mathbf 1^\top)^{-1}\mathbf 1 = \mathbf 1/(1 - 2h)$.

## P4
1. With weights: $\theta_T(w) = \big(1 - (1 - \eta W)^T\big)\,\bar y_w$, $W = \sum w_i$. Differentiate both factors.
2. $\partial\bar y_w/\partial w_i = (y_i - \bar y)/n$.
3. $\eta\sum_{t < T}\rho^t = (1 - \rho^T)/n$.

## P5
1. $p = 1/(1 + e^{-f})$.
2. For invertible $\Phi$: $\Phi(\Phi^\top\Phi)^{-1}\Phi^\top = I$.
3. Variance of the projected product: $(\lVert\mathbf a\rVert^2\lVert\mathbf b\rVert^2 + (\mathbf a^\top\mathbf b)^2)/k$.

## P6
1. $\rho_r = 1/(1 + 2.15/r)$.
2. Divide by the ceiling at $r = 5$, multiply by the ceiling at $r = 1$.
3. $1/\sqrt{m - 1}$. For (d): which quantity has the standard error you need?

## C1
1. Week 1.6: an error common to all data.
2. The intercept column lies in the span of $X$: $\hat\theta$ absorbs the offset.
3. Least squares is linear in $\mathbf y$.

## C2
1. Week 1.3. $\ell = \theta - y\log\theta$.
2. $H = n/\hat\theta$ at $\hat\theta = \bar y$.
3. The model-based standard deviation is too small by $\sqrt2$.

## C3
1. Week 2.1: residual $= \alpha_i/[K_y^{-1}]_{ii}$.
2. $\det K_y = 0.4$.
3. $1 - h_i = 0.1\,[K_y^{-1}]_{ii}$.
