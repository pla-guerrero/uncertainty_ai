# Problems — Week 4.5

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.5`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2; add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. The mean (completion) — core

Data $y = (2, 4, 9)$, loss $\ell_i = \tfrac12(\theta - y_i)^2$, no penalty.

(a) Complete: $\hat\theta = \underline{\quad}$, $H = \underline{\quad}$, $\mathbf g_i = \underline{\quad} - y_i$, so $U_i = (y_i - \hat\theta)/\underline{\quad} = (\underline{\quad}, \underline{\quad}, \underline{\quad})$.
(b) Complete: the exact changes $\hat\theta - \hat\theta_{-i}$ are $(\underline{\quad}, \underline{\quad}, \underline{\quad})$. They are larger by the factor $1/(1 - h_i)$ with $h_i = \underline{\quad}$.
(c) Complete: $V_\text{IJ} = \sum_iU_i^2 = \underline{\quad}$, and the usual $s^2/n = \underline{\quad}$.

### P2. The derivation (goal and hint) — core

(a) State the conditions under which the optimum of $\sum_iw_i\ell_i(\theta) + \Omega(\theta)$ is a differentiable function of the weights, and derive $\partial\hat\theta/\partial w_i$.
(b) Without a penalty, show that $\sum_iU_iU_i^\top$ is the sandwich covariance, and explain in one sentence why it approximates the bootstrap covariance.
(c) For ridge regression with fixed penalty, derive $\hat\theta - \hat\theta_{-i} = K^{-1}\mathbf x_ie_i/(1 - h_i)$ and compare with (a).
(d) Name three situations in which the first-order answer fails, and the condition or step that is at fault in each.

*Hint.* (a) Implicit-function theorem for the gradient. (b) $\sum_iU_i = 0$. (c) Write the normal equations without example $i$ so that $K$ appears on the left.

### P3. Two copies (bare)

A training set for ridge regression contains the same example twice: same $\mathbf x$, same residual $e = 1$, leverage $h = 0.4$ each. Consider the prediction at $\mathbf x$.

(a) Give the change when one copy is removed: first order and exact.
(b) Give the change when both are removed: first order, sum of the two exact single removals, and exact.
(c) What follows for attribution to single pixels or to overlapping frames?

### P4. Descent that stops (bare)

Gradient descent from $\theta_0 = 0$ on $\sum_iw_i\tfrac12(\theta - y_i)^2$, $\rho = 1 - \eta n$.

(a) Show that $\theta_T = (1 - \rho^T)\,\bar y$ at $w = \mathbf 1$, and derive $\partial\theta_T/\partial w_i$.
(b) Derive the TracIn score $\eta\sum_{t < T}(y_i - \theta_t)$, and its sum over $i$.
(c) For $y = (2, 4, 9)$, $\eta = 1/6$, $T = 3$, compute the exact derivative, the influence function and TracIn. Which example has opposite signs in the exact derivative and in the influence function, and where does the difference come from?

### P5. Inside TRAK (bare)

(a) Show that for a classifier with any number of classes, $-\log p$ is a logistic loss in the margin $f = \log\frac{p}{1 - p}$, and give its first two derivatives for $p = 0.9$.
(b) The projected features have $k = n$ and $\Phi$ is invertible. What are the TRAK scores of the training tiles for each other? What has been lost?
(c) Two gradients have cosine $c$. Give the relative standard deviation of their projected inner product for $k = 60$ and $c = 1$, and for $c = 0.2$.

### P6. Reading a score (bare)

The output after training on a subset has variance 1 between subsets and 2.15 between training seeds.

(a) Compute the reliability $\rho_r$ and the ceiling of the LDS for $r = 1, 5, 20$ networks per subset.
(b) An attribution scores 0.50 with $r = 5$. What is its correlation with the noise-free target, and what would it score with $r = 1$?
(c) For one test tile, how many subsets are needed for a standard error of 0.02 if the attribution is unrelated to the truth?
(d) Two methods score 0.50 and 0.48, each with a standard error of 0.01 over subsets. Is the difference established?

---

## Section C — cumulative (unlabelled)

### C1.

A linear retrieval with an unpenalised intercept is trained on reference labels that all carry the same offset $\delta$. What happens to the residuals, the influences $U_i$ and the predictions? Same question for a common factor 1.03 on all labels, without a penalty on the slopes.

### C2.

Digital numbers with $\mathbb V[\mathrm{DN}] = 2\,\mathbb E[\mathrm{DN}]$ are fitted as if they were Poisson counts with mean $\theta$. Compute $U_i$, $V_\text{IJ}$ and the model-based variance. What does a nominal 95 % interval built from the latter cover?

### C3.

A Gaussian process with $K_y = \begin{pmatrix}1.1 & 0.9\\ 0.9 & 1.1\end{pmatrix}$ (noise variance 0.1) is fitted to $\mathbf y = (1, 0)$. Compute both leave-one-out residuals without refitting, check one by refitting, and give the leverages.
