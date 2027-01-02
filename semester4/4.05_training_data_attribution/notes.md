# Week 4.5 — Training-data attribution

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $z_i$ training example, $i \le n$; $w_i$ its weight, 1 in the original training, 0 if removed; $\ell_i(\theta)$ its loss, $\mathbf g_i = \nabla\ell_i(\hat\theta)$; $\Omega$ penalty; $H$ Hessian of the total loss at the optimum $\hat\theta$; $\varphi(\theta)$ the scalar to be explained (a predicted logit, a test loss); $U_i = \partial\hat\theta/\partial w_i$ influence vector; $h_i$ leverage, $e_i$ residual; $\tau_i$ attribution score, positive if having $z_i$ raises $\varphi$; $S$ a subset of the training set. $\mathbf a$ and $\mathbf u$ are adjoint and tangent vectors, unrelated to the uncertainties $u(\cdot)$.

All data of this week are synthetic: generated spectra, generated tiles, a calibration line with an invented reading error.

## 1. The problem

Weeks 4.1 to 4.3 attributed a prediction to the **inputs** of a model. This week attributes it to the **training examples**: which of them made the model predict this, and what would it have predicted without them? The question has a definite answer, unlike most of Weeks 4.1 to 4.3: remove the examples, train again, compare (on average over the randomness of training, or for one fixed run). The methods of this week are approximations of that retraining, and can be scored against it. Three uses follow: finding wrong labels, tracing a prediction to a flight or an instrument, and the uncertainty of an estimate, since the scatter of an estimate over data sets is made of the effects of single examples.

## 2. Result 1: the influence function of an M-estimator

The weighted objective is $\mathcal L(\theta, w) = \sum_iw_i\ell_i(\theta) + \Omega(\theta)$; $\hat\theta$ is obtained at $w = \mathbf 1$.

**Assumptions.** **I1** $\ell_i$ and $\Omega$ are twice continuously differentiable near $\hat\theta$. **I2** $\hat\theta$ is stationary: $\nabla_\theta\mathcal L(\hat\theta, \mathbf 1) = 0$. **I3** $H = \sum_i\nabla^2\ell_i(\hat\theta) + \nabla^2\Omega(\hat\theta)$ is invertible.

**Claim.** In a neighbourhood of $w = \mathbf 1$ there is exactly one continuously differentiable function $\theta(w)$ with $\theta(\mathbf 1) = \hat\theta$ and $\nabla_\theta\mathcal L(\theta(w), w) = 0$, and

$$U_i = \frac{\partial\theta}{\partial w_i}\Big|_{w = \mathbf 1} = -H^{-1}\mathbf g_i, \qquad \frac{\partial\varphi(\theta(w))}{\partial w_i}\Big|_{w = \mathbf 1} = -\nabla\varphi(\hat\theta)^\top H^{-1}\mathbf g_i .$$

If $H$ is positive definite, $\theta(w)$ is a strict local minimum for $w$ near $\mathbf 1$.

*Derivation.* Put $G(\theta, w) = \sum_iw_i\nabla\ell_i(\theta) + \nabla\Omega(\theta)$. By I1, $G$ is continuously differentiable; by I2, $G(\hat\theta, \mathbf 1) = 0$; by I3, $\partial G/\partial\theta = H$ is invertible there. These are the hypotheses of the implicit-function theorem, which gives the unique $C^1$ solution $\theta(w)$. Differentiate $G(\theta(w), w) = 0$ with respect to $w_i$ at $\mathbf 1$: $\ H\,U_i + \mathbf g_i = 0$. Solve for $U_i$; the chain rule gives the statement for $\varphi$. The Hessian along the solution is continuous in $w$, so it stays positive definite near $w = \mathbf 1$ if it is so at $\mathbf 1$. $\qquad\blacksquare$

**Leave-one-out.** Removing the set $S$ is the step $w_i: 1 \to 0$ for $i \in S$. To first order

$$\varphi(\theta_{-S}) - \varphi(\hat\theta) \approx +\sum_{i \in S}\nabla\varphi^\top H^{-1}\mathbf g_i . \tag{1}$$

- The derivative is exact. The approximation is the step of length one. Nothing in the theorem says that $w_i = 0$ lies in the neighbourhood.
- To first order, effects of examples **add**: there are no interactions. Every method in this week that returns one number per example shares this property.
- **Population form.** For a functional $T(P)$ defined by $\mathbb E_P\,\psi(z, T(P)) = 0$ with $\psi = \nabla\ell$, mix a point mass into $P$: $P_\varepsilon = (1 - \varepsilon)P + \varepsilon\,\delta_z$. The same differentiation gives $\mathrm{IF}(z) = -A^{-1}\psi(z, T(P))$, $A = \mathbb E_P\nabla\psi$. At the empirical distribution and without a penalty, $\mathrm{IF}(z_i) = n\,U_i$.
- **Perturbing a label** instead of removing an example replaces $\mathbf g_i$: $\partial\hat\theta/\partial y_i = -H^{-1}\,\partial\mathbf g_i/\partial y_i$.

## 3. Result 2: the infinitesimal jackknife is the sandwich

**Assumptions.** I1–I3, and $H$ symmetric positive definite. Write $\bar U = \frac1n\sum_iU_i$, $\hat A = H/n$, $\hat B = \frac1n\sum_i\mathbf g_i\mathbf g_i^\top$.

**Claim.** (a) Let $W$ be bootstrap weights: how often each example is drawn in $n$ draws with replacement. To first order in $W - \mathbf 1$, the covariance of $\theta(W)$ is

$$V_\text{IJ} = \sum_iU_iU_i^\top - n\,\bar U\bar U^\top .$$

(b) Without a penalty $\bar U = 0$, and $V_\text{IJ} = H^{-1}\Big(\sum_i\mathbf g_i\mathbf g_i^\top\Big)H^{-1} = \hat A^{-1}\hat B\hat A^{-1}/n$.

*Derivation.* (a) $\theta(W) \approx \hat\theta + \sum_iU_i(W_i - 1)$ by Result 1. The weights are multinomial with $\mathbb E W_i = 1$, $\mathbb V W_i = 1 - \frac1n$ and $\mathrm{Cov}(W_i, W_j) = -\frac1n$, so $\mathrm{Cov}(W) = I - \frac1n\mathbf 1\mathbf 1^\top$, and the covariance of the linear form is $\sum_iU_iU_i^\top - \frac1n(\sum_iU_i)(\sum_iU_i)^\top$. (b) $\sum_iU_i = -H^{-1}\sum_i\mathbf g_i = H^{-1}\nabla\Omega(\hat\theta)$ by I2, which is zero without a penalty. Insert $U_i = -H^{-1}\mathbf g_i$. $\qquad\blacksquare$

- This is the sandwich $A^{-1}BA^{-1}/n$ of Week 1.3, whose mismatch with the model-based $A^{-1}/n$ set the learning rate in Week 2.7. The sandwich is the sum of squared effects of single examples.
- The jackknife of Week 1.3 uses the actual leave-one-out changes where $V_\text{IJ}$ uses derivatives. The first is larger where single examples matter.
- In the lab's classifier $\sqrt{V_\text{IJ}}$ is on average 0.98 times the bootstrap standard deviation, the jackknife 1.11 times. All of these assume independent examples; for frames of one flight the units to weight are groups (Week 1.3, block resampling).

> **Why?** Result 1 needs no statement about the model being right, and neither does Result 2(a). Where, then, would a wrong model show up?

## 4. Result 3: exact leave-one-out for ridge regression

**Assumptions.** **R1** $\hat\theta$ minimises $\tfrac12\lVert\mathbf y - X\theta\rVert^2 + \tfrac12\theta^\top\Lambda\theta$ with a fixed symmetric $\Lambda \succeq 0$. **R2** $K = X^\top X + \Lambda$ and $K_{-i} = K - \mathbf x_i\mathbf x_i^\top$ are positive definite.

**Claim.** With $h_i = \mathbf x_i^\top K^{-1}\mathbf x_i$ and $e_i = y_i - \mathbf x_i^\top\hat\theta$: $0 \le h_i < 1$, and

$$\hat\theta - \hat\theta_{-i} = \frac{K^{-1}\mathbf x_i\,e_i}{1 - h_i}, \qquad y_i - \mathbf x_i^\top\hat\theta_{-i} = \frac{e_i}{1 - h_i} .$$

*Derivation.* By Sherman–Morrison, $K^{-1} = K_{-i}^{-1} - \dfrac{K_{-i}^{-1}\mathbf x_i\mathbf x_i^\top K_{-i}^{-1}}{1 + a}$ with $a = \mathbf x_i^\top K_{-i}^{-1}\mathbf x_i \ge 0$; hence $h_i = a/(1 + a) \in [0, 1)$. The normal equations are $K\hat\theta = X^\top\mathbf y$ and $K_{-i}\hat\theta_{-i} = X^\top\mathbf y - \mathbf x_iy_i$. Add $\mathbf x_i\mathbf x_i^\top\hat\theta_{-i}$ to the second: $K\hat\theta_{-i} = X^\top\mathbf y - \mathbf x_i\,(y_i - \mathbf x_i^\top\hat\theta_{-i})$. Subtract from the first and multiply by $K^{-1}$: $\hat\theta - \hat\theta_{-i} = K^{-1}\mathbf x_i\,r_i$ with $r_i = y_i - \mathbf x_i^\top\hat\theta_{-i}$. Multiply by $\mathbf x_i^\top$: $r_i - e_i = h_ir_i$, so $r_i = e_i/(1 - h_i)$. $\qquad\blacksquare$

- **Against the influence function.** Here $\mathbf g_i = -\mathbf x_ie_i$ and $H = K$, so (1) gives $K^{-1}\mathbf x_ie_i$: the exact answer without the factor $1/(1 - h_i)$. For this model the first-order error is known completely. The influence function understates the effect by the factor $1 - h_i$, which matters exactly for the examples with high leverage.
- **Groups.** The same steps give $\hat\theta - \hat\theta_{-S} = K^{-1}X_S^\top(I - H_{SS})^{-1}\mathbf e_S$ with $H_{SS} = X_SK^{-1}X_S^\top$. The off-diagonal elements of $H_{SS}$ are the interactions that (1) lacks (problem P3).
- **Gaussian process.** For $\Lambda = \lambda I$ and $K_y = XX^\top + \lambda I$, the identity $I - XK^{-1}X^\top = \lambda K_y^{-1}$ gives $e_i = \lambda[K_y^{-1}\mathbf y]_i$ and $1 - h_i = \lambda[K_y^{-1}]_{ii}$. Their ratio is the leave-one-out residual $\alpha_i/[K_y^{-1}]_{ii}$ of Week 2.1, and the input of the leave-one-out score of Week 1.10 for this model.
- **Logistic and other generalised linear models.** One Newton step from $\hat\theta$ on the objective without $z_i$ gives $H^{-1}\mathbf g_i/(1 - \tilde h_i)$ with $\tilde h_i = \ell_i''\,\mathbf x_i^\top H^{-1}\mathbf x_i$, where $\ell_i''$ is the second derivative with respect to the linear predictor. In the lab, at penalty 1, the slope of retraining on prediction is 1.50 without this factor and 1.01 with it.

## 5. Where the first-order approximation fails

1. **High leverage, and groups.** Result 3. The removed examples were part of the curvature.
2. **Non-convex training.** I3 may fail: at a saddle, or along the flat directions of a network with more parameters than data, $H$ is singular or indefinite. Koh & Liang add a damping term $\lambda I$, which changes the question to one about a damped quadratic model. Where I3 holds, the theorem follows *one* local minimum, and retraining from another initialisation ends in another.
3. **Training stopped early.** I2 fails: $\nabla\mathcal L(\theta_T) \ne 0$. Formula (1) can be evaluated, and describes the motion of an optimum that the algorithm did not reach.

## 6. Result 4: differentiating the training itself

Gradient descent: $\theta_{t+1} = \theta_t - \eta\,\nabla_\theta\mathcal L(\theta_t, w)$ from a fixed $\theta_0$. Write $H_t$ for the Hessian of $\mathcal L$ and $\mathbf g_{i,t} = \nabla\ell_i$, both at $\theta_t$.

**Claim.** (a) For $\theta_0$ independent of $w$ and losses satisfying I1 along the path, $\mathbf u_{i,t} = \partial\theta_t/\partial w_i$ at $w = \mathbf 1$ obeys

$$\mathbf u_{i,t+1} = (I - \eta H_t)\,\mathbf u_{i,t} - \eta\,\mathbf g_{i,t}, \quad \mathbf u_{i,0} = 0; \qquad \mathbf u_{i,T} = -\eta\sum_{t < T}\Big[\prod_{s = t + 1}^{T - 1}(I - \eta H_s)\Big]\mathbf g_{i,t} . \tag{2}$$

(b) If $\theta_t \to \hat\theta$ with $H$ positive definite there, and $\eta < 2/\lambda_{\max}(H)$, then $\mathbf u_{i,T} \to -H^{-1}\mathbf g_i$.

(c) $\varphi(\theta_T) - \varphi(\theta_0) = \sum_i\Big(-\eta\sum_{t < T}\nabla\varphi(\theta_t)^\top\mathbf g_{i,t}\Big) - \eta\sum_{t < T}\nabla\varphi(\theta_t)^\top\nabla\Omega(\theta_t) + O(T\eta^2)$, if $\varphi$ has bounded second derivatives and the gradients are bounded along the path.

*Derivation.* (a) Differentiate the step with respect to $w_i$; $\mathcal L$ depends on $w_i$ directly through $w_i\ell_i$ and through $\theta_t$. Unroll. (Later factors stand on the left.) (b) $\mathbf u^\ast = -H^{-1}\mathbf g_i$ is the fixed point of $\mathbf u \mapsto (I - \eta H)\mathbf u - \eta\mathbf g_i$. The difference $\mathbf d_t = \mathbf u_{i,t} - \mathbf u^\ast$ obeys $\mathbf d_{t+1} = (I - \eta H_t)\mathbf d_t + \mathbf r_t$ with $\mathbf r_t = -\eta(H_t - H)\mathbf u^\ast - \eta(\mathbf g_{i,t} - \mathbf g_i) \to 0$ by continuity. Since $\lVert I - \eta H\rVert < 1$, there is a $\rho < 1$ with $\lVert I - \eta H_t\rVert \le \rho$ for all large $t$, and $\lVert\mathbf d_{t+1}\rVert \le \rho\lVert\mathbf d_t\rVert + \lVert\mathbf r_t\rVert$ forces $\mathbf d_t \to 0$. (c) Taylor's formula for one step, $\varphi(\theta_{t+1}) - \varphi(\theta_t) = -\eta\nabla\varphi(\theta_t)^\top\nabla\mathcal L(\theta_t) + O(\eta^2)$; sum over the steps and split $\nabla\mathcal L$ into examples. $\qquad\blacksquare$

- **Metagradient.** $\nabla\varphi(\theta_T)^\top\mathbf u_{i,T}$ is the exact derivative of what the algorithm returns. Neither I2 nor I3 is needed. Reverse mode computes it for all $i$ in one backward pass through training: $\mathbf a_T = \nabla\varphi$, $\mathbf a_t = (I - \eta H_t)\mathbf a_{t+1}$, and $\partial\varphi/\partial w_i = -\eta\sum_t\mathbf a_{t+1}^\top\mathbf g_{i,t}$. With momentum and batches the state is larger and the recursion is the same. MAGIC (reading list) builds data attribution on it. It is a derivative for *one* run, with its initialisation and batch order.
- **TracIn** (Pruthi et al.) is the bracket in (c): each step's change of $\varphi$ is credited to the examples in the step. In practice the sum runs over a few checkpoints, weighted with the learning rate. Compared with (2) it deletes the factors $(I - \eta H_s)$, by which later training undoes earlier steps, and evaluates $\nabla\varphi$ along the way.
- So three methods are one formula: the metagradient; its limit at convergence (influence); and the metagradient without propagation (TracIn).

**Example in one dimension.** Mean of $y_1, \dots, y_n$ with $\ell_i = \tfrac12(\theta - y_i)^2$, $\theta_0 = 0$, $\varphi = \theta$, $\rho = 1 - \eta n$ with $\lvert\rho\rvert < 1$. Then $\theta_T = (1 - \rho^T)\,\bar y$ and (problem P4)

$$\text{exact: } (1 - \rho^T)\frac{y_i - \bar y}{n} + \eta T\rho^{T-1}\,\bar y, \qquad \text{influence: } \frac{y_i - \bar y}{n}, \qquad \text{TracIn: } \eta T(y_i - \bar y) + (1 - \rho^T)\frac{\bar y}{n} .$$

The exact derivative has a second term, equal for all examples: for $0 < \rho < 1$ any additional example makes the descent faster. It dies out with convergence, and the influence function remains. TracIn adds up to $\theta_T$ exactly, and for $y_i \ne \bar y$ it grows without bound in $T$. It is a decomposition of the path travelled, not an answer to "what if $z_i$ had been absent".

> **Why?** In the lab the correlation of TracIn with exact retraining falls from 0.76 to 0.46 as training approaches the optimum, while that of the influence function rises from 0.72 to 0.99. Explain both from formula (2).

## 7. Result 5: TRAK, the influence function of a linearised network

**Setting.** A classifier whose loss on the given label is $-\log p$. Output to be explained: the **margin** $f = \log\frac{p}{1 - p}$ of the label's probability $p$. Linearise at the trained parameters, $f(z; \theta) \approx f(z; \hat\theta) + \boldsymbol\phi(z)^\top(\theta - \hat\theta)$ with $\boldsymbol\phi(z) = \nabla_\theta f(z; \hat\theta)$ (Week 3.4).

**Claim.** In the linearised model the training loss is a logistic regression with features $\boldsymbol\phi_i$ and all labels $+1$. If $\hat\theta$ is its optimum and $\Phi^\top R\Phi$ is invertible, one Newton step gives the effect of having $z_i$ on the margin of $z$:

$$f(z; \hat\theta) - f(z; \theta_{-i}) \approx \frac{\boldsymbol\phi(z)^\top(\Phi^\top R\Phi)^{-1}\boldsymbol\phi_i\,(1 - p_i)}{1 - \tilde h_i}, \qquad R = \mathrm{diag}\big(p_i(1 - p_i)\big), \quad \tilde h_i = R_{ii}\,\boldsymbol\phi_i^\top(\Phi^\top R\Phi)^{-1}\boldsymbol\phi_i .$$

*Derivation.* $p = 1/(1 + e^{-f})$, so $-\log p = \log(1 + e^{-f})$: the logistic loss with label $+1$, whatever the number of classes. Its derivatives are $d\ell/df = -(1 - p)$ and $d^2\ell/df^2 = p(1 - p)$. With $f$ linear in $\theta$: $\mathbf g_i = -(1 - p_i)\boldsymbol\phi_i$ and $H = \Phi^\top R\Phi$. Insert in the Newton step of section 4 and multiply by $\boldsymbol\phi(z)^\top$. $\qquad\blacksquare$

**From here to TRAK** (Park et al.) there are four further steps, none of them an identity:

1. **Random projection.** $\boldsymbol\phi$ has as many components as the network has parameters. Replace it by $P^\top\boldsymbol\phi$, $P$ with $k$ columns of independent standard normal entries. For fixed vectors, $\frac1k(P^\top\mathbf a)^\top(P^\top\mathbf b)$ has mean $\mathbf a^\top\mathbf b$ and variance $\big(\lVert\mathbf a\rVert^2\lVert\mathbf b\rVert^2 + (\mathbf a^\top\mathbf b)^2\big)/k$: inner products survive. The inverse of the Gram matrix does not follow from this, and $k$ acts as a regulariser. For $k \ge n$ and generic features the training tiles are interpolated, and for $k > n$ the matrix $\Phi^\top\Phi$ is singular.
2. **$R$ and $1 - \tilde h_i$ are dropped.** The authors report little effect. In the lab keeping $R$ raises the score from 0.51 to 0.57.
3. **Several networks.** $\boldsymbol\phi(z)^\top(\Phi^\top\Phi)^{-1}\Phi^\top$ and $1 - p_i$ are averaged separately over $M$ independently trained networks, and then multiplied. (The paper trains them on random subsets; the lab trains them on the full set.)
4. Small scores may be set to zero (soft thresholding; not used in the lab).

## 8. Datamodels and the linear datamodelling score

Draw subsets $S_1, \dots, S_m$ of the training set, retrain on each, and record the output $Y_j$ for the test example. A **datamodel** is a linear regression of $Y$ on the indicators $\mathbf 1[i \in S]$. If each example is included independently with probability $\alpha$, the population coefficient of $z_i$ is $\mathrm{Cov}(Y, \mathbf 1_i)/\mathbb V[\mathbf 1_i] = \mathbb E[Y \mid i \in S] - \mathbb E[Y \mid i \notin S]$: the average effect of the example over random companions. For $\alpha = \tfrac12$ this is the Banzhaf value, which weights all coalitions equally where the Shapley value of Week 4.1 weights them by size.

The **linear datamodelling score** (LDS) turns this into a test of any attribution: Spearman's correlation over $j$ between $Y_j$ and $\sum_{i \in S_j}\tau_i$, averaged over test examples. Two properties of the score have to be known before it is used.

**Claim (ceiling).** Let $Y = \mu(S) + \bar\varepsilon$ be the mean of $r$ retrainings, $\mathbb E[\bar\varepsilon \mid S] = 0$, and $g(S)$ any prediction that depends on $S$ only. Then for Pearson's correlation

$$\mathrm{Corr}(g, Y) = \mathrm{Corr}(g, \mu)\,\sqrt{\rho_r}, \qquad \rho_r = \frac{\mathbb V[\mu]}{\mathbb V[\mu] + \mathbb V[\bar\varepsilon]} .$$

*Derivation.* $\mathrm{Cov}(g, \bar\varepsilon) = \mathbb E\big[(g - \mathbb Eg)\,\mathbb E[\bar\varepsilon \mid S]\big] = 0$, so $\mathrm{Cov}(g, Y) = \mathrm{Cov}(g, \mu)$, and likewise $\mathbb V[Y] = \mathbb V[\mu] + \mathbb V[\bar\varepsilon]$. Divide. $\qquad\blacksquare$

This is the attenuation of Weeks 1.6 and 3.2, here in the reference of a score. For Spearman's correlation it is an approximation. In the lab $\rho_5 = 0.70$, so the ceiling is about 0.84; with one network per subset the same variances give $\rho_1 = 0.32$ and a ceiling of 0.56. An LDS cannot be read without $r$.

**Sampling error.** For one test example and an attribution without any relation to the truth, Spearman's correlation over $m$ independent subsets has standard deviation $1/\sqrt{m - 1}$: 0.10 for $m = 100$. Averaging over test examples reduces this only as far as their errors are independent, and they share the same subsets. Resample the subsets, and compare two methods on the same resamples. In the lab the standard error of one mean score is about 0.01.

| Lab, 300 tiles, network with 1539 parameters | LDS | | LDS |
|---|---|---|---|
| same class and flight (no network) | 0.30 | TRAK, 1 network | 0.19 |
| gradient product, 20 networks | 0.31 | TRAK, 5 networks | 0.38 |
| TracIn, 5 networks | 0.36 | TRAK, 20 networks | 0.50 |
| influence, 1 network | 0.41 | influence, 20 networks | 0.56 |

Removing tiles from **one fixed run** is another target. There the metagradient scores 0.94 for single tiles, 0.84 for 15 of 300 and 0.57 for 150. The metagradients of two runs correlate at 0.23: most of a tile's effect on one network is a property of that run.

## 9. Self-influence and wrong labels

The derivative of an example's own loss with respect to its own weight is $-\mathbf g_i^\top H^{-1}\mathbf g_i$. Its size is the **self-influence**; in ridge regression it is $h_ie_i^2$, residual squared times leverage. A wrong label produces a large residual *against its neighbours*, which is what the score looks for. Two limits:

- A model flexible enough to fit the wrong label has $e_i \to 0$, and the evidence goes into $h_i \to 1$. The leave-one-out residual $e_i/(1 - h_i)$ keeps it. The out-of-fold probabilities of confident learning (Week 3.2) are its sampled form.
- A correct but rare example looks the same. In the lab 29 % of the correct tiles that were flagged come from the flight with 10 % of the tiles.

Koh & Liang found self-influence better than the training loss on a spam corpus. In the lab (10 % planted errors) there is no difference for the convex model (AUROC 0.936 for both), and a small one for the network (0.967 against 0.955), which the loss averaged over training achieves as well (0.966).

## 10. Worked example: one misread calibration level

The line of Week 1.9, levels 60, 90, 120, 150, gain 306, noise-free except for an invented misreading of 10 DN at 150. Leverage $h_i = \tfrac14 + (L_i - 105)^2/4500$. "Effect" is on the fitted signal at 150.

| Level | $h_i$ | $e_i$ (DN) | influence | exact, $/(1 - h_i)$ | leave-one-out residual |
|---|---|---|---|---|---|
| 60 | 0.7 | $+2$ | $-0.40$ | $-1.33$ | $+6.67$ |
| 90 | 0.3 | $-1$ | $-0.10$ | $-0.14$ | $-1.43$ |
| 120 | 0.3 | $-4$ | $-1.60$ | $-2.29$ | $-5.71$ |
| 150 | 0.7 | $+3$ | $+2.10$ | $+7.00$ | $+10.00$ |

1. The largest residual belongs to an innocent level. The leave-one-out residual is largest at the misread one, and equals the error.
2. The influence function ranks correctly and is too small by the factor 0.3.
3. Standard deviation of the fitted signal at 150: infinitesimal jackknife, which is the sandwich, $\sqrt{0.4^2 + 0.1^2 + 1.6^2 + 2.1^2} = 2.67$ DN; jackknife 6.33 DN; model-based 3.24 DN. With four points these are not estimates to rely on. They show which way leverage acts.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| Small step in $w$ | High leverage or large groups: wrong size, later wrong order. Use Result 3, or retrain |
| I2, optimum reached | Differentiate the algorithm (Result 4) |
| I3, invertible $H$ | Damping or projection; the result then depends on their strength, which has to be chosen |
| One run represents the training procedure | Scores differ between seeds; average over runs, and report the spread |
| Examples act independently | Near copies hide each other (problem P3): attribute to groups |
| The error is in some examples only | An error common to all labels leaves residuals and influences unremarkable (problem C1) |

## 12. Common misconceptions

1. *"Influence functions are exact for convex models."* The derivative is. Removal of an example is a finite step; in the lab its effect is 1.5 times the predicted one at penalty 1.
2. *"The influence of a group is the sum of the influences."* To first order only.
3. *"TracIn estimates what would happen without the example."* It divides up the path actually taken.
4. *"An LDS of 0.5 means that half of the behaviour is explained."* It is a rank correlation with a ceiling set by the seeds and a level that depends on the subset size.
5. *"The training examples with the highest scores caused the prediction."* For one run, to first order, and given all the others.
6. *"High self-influence means a wrong label."* Or a rare right one.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Influence | $\partial\hat\theta/\partial w_i = -H^{-1}\mathbf g_i$ | I1–I3 |
| Infinitesimal jackknife | $\sum_iU_iU_i^\top = \hat A^{-1}\hat B\hat A^{-1}/n$ | no penalty; else centre the $U_i$ |
| Ridge leave-one-out | $\hat\theta - \hat\theta_{-i} = K^{-1}\mathbf x_ie_i/(1 - h_i)$ | quadratic loss, fixed $\Lambda$ |
| Metagradient | recursion (2); tends to the influence function | (b): convergence, $H \succ 0$, $\eta < 2/\lambda_{\max}$ |
| TRAK | $\boldsymbol\phi(z)^\top(\Phi^\top\Phi)^{-1}\boldsymbol\phi_i(1 - p_i)$, projected and averaged | linearisation, and the four steps of section 7 |
| LDS ceiling | $\sqrt{\rho_r}$ | prediction depends on $S$ only |

- Influence functions: Hampel, Journal of the American Statistical Association 69 (1974); van der Vaart, *Asymptotic Statistics*, chapters 5 and 20. Regression diagnostics: Cook & Weisberg, *Residuals and Influence in Regression*. Infinitesimal jackknife: Jaeckel, Bell Laboratories memorandum (1972); Efron, *The Jackknife, the Bootstrap and Other Resampling Plans*.
- In machine learning: Koh & Liang (README); group effects, Koh, Ang, Teo & Liang (NeurIPS 2019); fragility in deep networks, Basu, Pope & Feizi (ICLR 2021).
- TracIn: Pruthi, Liu, Kale & Sundararajan (NeurIPS 2020). Datamodels: Ilyas, Park, Engstrom, Leclerc & Madry (ICML 2022). TRAK and the LDS: Park et al. (README). Metagradients: Ilyas & Engstrom, *MAGIC* (README).
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
