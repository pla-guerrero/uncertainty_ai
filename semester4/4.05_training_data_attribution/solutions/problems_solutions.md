# Solutions — Week 4.5

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`; those quoted from the lab by `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 3.** In three places. First, in what $\hat\theta$ estimates: the pseudo-true parameter (Week 1.9), not a true one. Second, in the comparison of the two matrices: for a log-likelihood loss and a right model, $\hat A \approx \hat B$ and the sandwich collapses to the model-based $\hat A^{-1}/n$; for a wrong one they differ, and $V_\text{IJ}$ remains a valid description of the scatter while $\hat A^{-1}/n$ does not. Third, as a pattern in the $U_i$: if the examples with large influence share a property (all shaded, all from one flight), the model lacks that property. What no influence calculation shows is the distance between the pseudo-true value and the quantity wanted.

**Section 6.** In (2) the gradient met at step $t$ is multiplied by all later factors $(I - \eta H_s)$. Early in training there are few of them and they are close to one in most directions: the true derivative is roughly the plain sum of the gradients, which is what TracIn computes (0.76), while the influence function assumes that the sum has run to its limit in every direction, including those of small curvature that have hardly moved (0.72). Near the optimum the factors have damped every old contribution, the sum has converged to $H^{-1}$, and the influence function is right up to the finite size of the step (0.99). TracIn still adds the undamped gradients of every step; it tends towards a multiple of $\nabla\varphi^\top\mathbf g_i$, without the inverse Hessian that distinguishes well-determined from poorly determined directions (0.46).

---

## P1

(a) $\hat\theta = 5$, $H = 3$, $\mathbf g_i = 5 - y_i$, $U_i = (y_i - 5)/3 = (-1, -\tfrac13, \tfrac43)$.

(b) The means without example $i$ are 6.5, 5.5 and 3, so $\hat\theta - \hat\theta_{-i} = (-1.5, -0.5, 2)$. Factor $1.5 = 1/(1 - \tfrac13)$, $h_i = \tfrac13$.

(c) $V_\text{IJ} = (9 + 1 + 16)/9 = 2.889$; $s^2/n = 13/3 = 4.333$. The ratio is $(n - 1)/n$: the infinitesimal jackknife divides by $n$ where the unbiased estimate divides by $n - 1$.

## P2

(a) Conditions: $\ell_i$ and $\Omega$ twice continuously differentiable near $\hat\theta$; $\hat\theta$ stationary; $H = \sum_i\nabla^2\ell_i + \nabla^2\Omega$ invertible. Then $G(\theta, w) = \sum_iw_i\nabla\ell_i(\theta) + \nabla\Omega(\theta)$ satisfies the hypotheses of the implicit-function theorem at $(\hat\theta, \mathbf 1)$, and there is a unique $C^1$ function $\theta(w)$ with $G(\theta(w), w) = 0$ near $\mathbf 1$. Differentiating, $H\,\partial\theta/\partial w_i + \mathbf g_i = 0$, so $\partial\theta/\partial w_i = -H^{-1}\mathbf g_i$.

(b) $\sum_iU_iU_i^\top = H^{-1}\big(\sum_i\mathbf g_i\mathbf g_i^\top\big)H^{-1}$. With $H = n\hat A$ and $\sum_i\mathbf g_i\mathbf g_i^\top = n\hat B$ this is $\hat A^{-1}\hat B\hat A^{-1}/n$. A bootstrap sample is the original objective with random integer weights of mean 1 and covariance $I - \frac1n\mathbf 1\mathbf 1^\top$; the linearised estimate $\hat\theta + \sum_iU_i(W_i - 1)$ has covariance $\sum_iU_iU_i^\top$, because $\sum_iU_i = 0$.

(c) $K\hat\theta = X^\top\mathbf y$ and $(K - \mathbf x_i\mathbf x_i^\top)\hat\theta_{-i} = X^\top\mathbf y - \mathbf x_iy_i$. Hence $K\hat\theta_{-i} = X^\top\mathbf y - \mathbf x_ir_i$ with $r_i = y_i - \mathbf x_i^\top\hat\theta_{-i}$, and $\hat\theta - \hat\theta_{-i} = K^{-1}\mathbf x_ir_i$. Multiplying by $\mathbf x_i^\top$: $r_i - e_i = h_ir_i$, $r_i = e_i/(1 - h_i)$. It needs $h_i < 1$, which holds if $K - \mathbf x_i\mathbf x_i^\top$ is positive definite. From (a), with $\mathbf g_i = -\mathbf x_ie_i$ and $H = K$, the first-order change on removal is $K^{-1}\mathbf x_ie_i$: the same vector without the factor $1/(1 - h_i)$.

(d) High leverage or a large group: the step from weight 1 to 0 is not small. Non-convex training: $H$ singular or indefinite, or retraining ends in another minimum than the one the theorem follows. Training stopped early: the gradient is not zero and the theorem does not apply to $\theta_T$.

## P3

(a) First order $he = 0.4$; exact $he/(1 - h) = 0.667$.

(b) First order $2he = 0.8$. Sum of the exact single removals $2 \times 0.667 = 1.333$. Exact: $H_{SS} = h\mathbf 1\mathbf 1^\top$, $(I - H_{SS})^{-1}\mathbf 1 = \mathbf 1/(1 - 2h)$, so the change is $2he/(1 - 2h) = 4.0$.

(c) Each copy covers for the other. Removing the pair changes the prediction six times as much as removing one, and three times as much as the two single effects added. Neighbouring pixels and overlapping frames are near copies: scores of single ones understate what the whole patch or flight does. The unit of attribution has to be the unit that shares the content, and the error.

## P4

(a) At weights $w$: $\theta_{t+1} = (1 - \eta W)\theta_t + \eta W\bar y_w$ with $W = \sum w_i$ and $\bar y_w$ the weighted mean, so $\theta_T = \big(1 - (1 - \eta W)^T\big)\bar y_w$. At $w = \mathbf 1$ this is $(1 - \rho^T)\bar y$. With $\partial W/\partial w_i = 1$ and $\partial\bar y_w/\partial w_i = (y_i - \bar y)/n$:
$$\frac{\partial\theta_T}{\partial w_i} = (1 - \rho^T)\frac{y_i - \bar y}{n} + \eta T\rho^{T-1}\,\bar y .$$

(b) $\eta\sum_{t < T}(y_i - \theta_t) = \eta T(y_i - \bar y) + \eta\,\bar y\sum_{t < T}\rho^t = \eta T(y_i - \bar y) + (1 - \rho^T)\,\bar y/n$. The first term sums to zero over $i$, the second to $(1 - \rho^T)\bar y = \theta_T$: TracIn divides up the distance travelled. (The $O(\eta^2)$ of Result 4(c) vanishes because $\varphi = \theta$ is linear.)

(c) $\rho = 0.5$, $\rho^3 = 0.125$, $\theta_3 = 4.375$.

| | $y = 2$ | $y = 4$ | $y = 9$ | sum |
|---|---|---|---|---|
| exact derivative | $-0.250$ | $0.333$ | $1.792$ | $1.875$ |
| influence function | $-1.000$ | $-0.333$ | $1.333$ | 0 |
| TracIn | $-0.042$ | $0.958$ | $3.458$ | $4.375$ |

The second example changes sign. It lies below the mean, so at the optimum more weight on it lowers the estimate, but after three steps its main effect is to speed up the descent, $\eta T\rho^{T-1}\bar y = 0.625$.

## P5

(a) $p = 1/(1 + e^{-f})$, so $-\log p = \log(1 + e^{-f})$. First derivative $-(1 - p) = -0.1$, second $p(1 - p) = 0.09$.

(b) $\Phi(\Phi^\top\Phi)^{-1}\Phi^\top = I$. The score of tile $i$ for tile $j \ne i$ is zero, and for itself $1 - p_i$. All information about which tiles resemble each other has gone: an interpolating linear model explains each training tile by itself. Scores for test tiles remain defined, but are those of an interpolator and sensitive to small changes of the features. The lab's score falls from 0.50 at $k = 60$ to 0.22 at $k = 280$ with 300 tiles.

(c) Relative standard deviation $\sqrt{(1 + c^2)/(k\,c^2)}$: 0.18 for $c = 1$ and 0.66 for $c = 0.2$. Large products survive the projection, small ones are mostly noise. Averaging over networks with fresh projections helps with this as well.

## P6

(a) $\rho_r = 1/(1 + 2.15/r)$: 0.317, 0.699, 0.903. Ceilings: 0.563, 0.836, 0.950.

(b) $0.50/0.836 = 0.598$. With $r = 1$: $0.598 \times 0.563 = 0.337$. The attribution is the same; only the reference is noisier. Scores from papers with different $r$ are not comparable. (Exact for Pearson's correlation, approximate for Spearman's.)

(c) $1/\sqrt{m - 1} = 0.02$: $m = 2501$.

(d) It cannot be decided from these numbers. Both methods were scored on the same subsets, so their errors are correlated, and the standard error of the difference can be smaller or, for negative correlation, larger than $\sqrt2 \times 0.01 = 0.014$. Resample the subsets and compute the difference in each resample. If the errors were independent, $0.02/0.014 = 1.4$ standard errors: not established.

## C1

(Week 1.6.) With an unpenalised intercept, $\mathbf y + \delta\mathbf 1$ gives the same slopes and an intercept larger by $\delta$. Residuals are unchanged, hence all $\mathbf g_i$, $U_i$, leverages and self-influences are unchanged; every prediction is wrong by $\delta$. With a common factor and no penalty, $\hat\theta$, the residuals and all $U_i$ are multiplied by 1.03, and the ranking of the examples is the same. Attribution compares examples with one another. An error that all of them share is invisible to it and needs an independent reference.

## C2

(Week 1.3.) $\ell_i = \theta - y_i\log\theta$, $\hat\theta = \bar y$, $\mathbf g_i = 1 - y_i/\bar y$, $H = \sum_iy_i/\bar y^2 = n/\bar y$. So $U_i = (y_i - \bar y)/n$ and $V_\text{IJ} = \sum_i(y_i - \bar y)^2/n^2 \to 2\theta/n$: the actual variance, found without knowing the factor 2. The model-based variance is $H^{-1} = \bar y/n$, half of it. A nominal 95 % interval from the latter covers $2\Phi(1.96/\sqrt2) - 1 = 83.4\,\%$.

## C3

(Week 2.1.) $K_y^{-1} = \frac{1}{0.4}\begin{pmatrix}1.1 & -0.9\\ -0.9 & 1.1\end{pmatrix}$, so $\boldsymbol\alpha = K_y^{-1}\mathbf y = (2.75, -2.25)$ and $[K_y^{-1}]_{ii} = 2.75$. Residuals $(1, -0.818)$. Check: without the second point, the prediction there is $0.9/1.1 \times 1 = 0.818$, and the residual $0 - 0.818$. Leverages: $1 - h_i = 0.1 \times 2.75 = 0.275$, $h_i = 0.725$. Two highly correlated points, and still each determines most of its own fitted value.
