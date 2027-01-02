# Problems — Week 2.3

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.3`. Suggested time 1.5 h (sprint: P2 first, then P4 and P6, then the rest).

Default scene unless told otherwise: $A = L_\text{in}/(1 - d) = 104.36$, $B = d\,L_\text{out}/(1 - d) = 102.86$, $F = 1.5$. Inputs are independent unless a problem says otherwise.

---

## Section A — this week

### P1. A decomposition by hand (completion)

$Y = 2X_1 + X_2 + X_1X_2$ with $X_1$, $X_2$ independent and standard normal.

(a) Complete: $f_0 = \underline{\quad}$, $f_1(x_1) = \underline{\quad}$, $f_2(x_2) = \underline{\quad}$, $f_{12}(x_1, x_2) = \underline{\quad}$.
(b) Complete: $V_1 = \underline{\quad}$, $V_2 = \underline{\quad}$, $V_{12} = \underline{\quad}$, $V = \underline{\quad}$.
(c) Complete: $S_1 = \underline{\quad}$, $S_2 = \underline{\quad}$, $T_1 = \underline{\quad}$, $T_2 = \underline{\quad}$; $\sum S_i = \underline{\quad}$, $\sum T_i = \underline{\quad}$; Shapley effects $\underline{\quad}$ and $\underline{\quad}$.
(d) Now let $X_1 \sim \mathcal N(1, 1)$, with the same function. Complete: $f_0 = \underline{\quad}$, $f_1 = \underline{\quad}$, $f_2 = \underline{\quad}$, $f_{12} = \underline{\quad}$; $V = \underline{\quad}$; $S_1 = \underline{\quad}$, $S_2 = \underline{\quad}$, $S_{12} = \underline{\quad}$.
(e) The function did not change between (c) and (d). State in one sentence what did, and what that implies for a sensitivity analysis of your retrieval.

### P2. The Hoeffding–Sobol decomposition (goal and hint)

(a) For $k = 2$ independent inputs, define $f_0$, $f_1$, $f_2$, $f_{12}$ from conditional means. Show that $f_1$ and $f_2$ have mean zero and that $f_{12}$ integrates to zero over $x_1$ for every $x_2$, and over $x_2$ for every $x_1$.
(b) Show that the terms are mutually orthogonal and that $V = V_1 + V_2 + V_{12}$. Mark every place where independence is used.
(c) For general $k$, taking the decomposition and its orthogonality as given, show that $S_i = \mathbb V[\mathbb E[Y \mid X_i]]/V$, that $T_i = \mathbb E[\mathbb V[Y \mid X_{\sim i}]]/V$, and that $\sum_i S_i \le 1 \le \sum_i T_i$.
(d) Show that replacing $X_i$ by an independent copy changes the output by $2VT_i$ in mean square.

*Hint.* Under independence, $\mathbb E[g(X_1, X_2) \mid X_1 = x_1] = \int g(x_1, x_2)\,p_2(x_2)\,dx_2$. For (b), integrate over the variable that one term has and the other lacks. For (c), sort the terms $f_u$ by whether $u$ contains $i$.

### P3. Estimators and their cost (bare)

(a) With independent sample matrices $A$, $B$ and the hybrid $A_B^{(i)}$, show that $\mathbb E[f(B)(f(A_B^{(i)}) - f(A))] = V_i$ and $\tfrac12\mathbb E[(f(A) - f(A_B^{(i)}))^2] = VT_i$.
(b) An input has no effect on $f$ at all. What does the estimator of (a) return for its first-order index? Show that the product-form estimator $\tfrac1N\sum_j (f(B)_j - f_0)(f(A_B^{(i)})_j - f_0)/V$ returns a random number with standard deviation $1/\sqrt N$, and evaluate it for $N = 1024$.
(c) Count the model runs for first-order and total indices of $k = 10$ inputs with $N = 8192$, and with second-order indices as well. How long would the first take at five minutes per run?
(d) The error of $F$ has a standard deviation of 0.224. How many runs does plain Monte Carlo need to determine its mean to a standard error of 0.001?

### P4. The Ishigami function (bare)

$f(x) = \sin x_1 + a\sin^2x_2 + b\,x_3^4\sin x_1$, with $x_i$ independent and uniform on $(-\pi, \pi)$. For such $x$: $\mathbb E[\sin^2x] = \tfrac12$, $\mathbb E[\sin^4x] = \tfrac38$, $\mathbb E[x^4] = \pi^4/5$, $\mathbb E[x^8] = \pi^8/9$.

(a) Find $f_0$ and all non-zero terms of the decomposition, and their variances.
(b) Evaluate $V$, the first-order indices and the total indices for $a = 7$, $b = 0.1$.
(c) Compute the three Shapley effects.
(d) What are the correlation of $Y$ with $X_3$ and the sensitivity $\partial f/\partial x_3$ at the mean of the inputs? What would a linearised budget say about $x_3$, and what is the correct statement?

### P5. An even response, scaled by reflectance (bare)

$Y = a\,R\,\theta^2$ with $\theta \sim \mathcal U(-h, h)$ and $R \sim \mathcal U(0.5, 1.5)$.

(a) Compute the gradient of $Y$ at the means of the inputs and the covariance of $Y$ with $\theta$.
(b) Compute $\mathbb E[Y]$, the decomposition, and $S_\theta$, $S_R$, $T_\theta$, $T_R$.
(c) Evaluate mean and standard deviation for $a = -1.09$ per square degree and $h = 0.5°$.
(d) The same filter, for a pixel 2° off axis: $\theta \sim \mathcal U(1.5°, 2.5°)$, $R = 1$, and the band depth referred to $\theta = 2°$, so that $Y = a(\theta^2 - 4)$. Compute the standard deviation of $Y$ exactly and from the linearised budget at the mean. What fraction of the variance does the linearisation recover? Explain the difference from (a).

### P6. Two correlated radiance errors (bare)

$Y = A\,e_\text{in} - B\,e_\text{out}$, with $e_\text{in} = \varepsilon_c + \varepsilon_d/2$, $e_\text{out} = \varepsilon_c - \varepsilon_d/2$, and $\varepsilon_c \sim \mathcal N(0, u_c^2)$, $\varepsilon_d \sim \mathcal N(0, u_d^2)$ independent; $u_c = 2\,\%$, $u_d = 0.15\,\%$.

(a) Compute the variance $\sigma^2$ of each radiance error, their correlation $\rho$, and the standard deviation of $Y$.
(b) Derive $c(\{\text{in}\}) = \mathbb V[\mathbb E[Y \mid e_\text{in}]]/V$ for two jointly normal inputs, and evaluate the full first-order index, the total index and the Shapley effect of each radiance error.
(c) Give the first-order indices of $\varepsilon_c$ and $\varepsilon_d$. Which of the two descriptions would you put into a report, and why?
(d) What standard deviation of $Y$ results if $e_\text{in}$ and $e_\text{out}$ are sampled independently? What are the indices in the limit $\rho \to 1$?

---

## Section C — cumulative (unlabelled)

### C1.

The four inputs of the FLD, $L_\text{in}$, $L_\text{out}$, $E_\text{in}$, $E_\text{out}$, each carry 0.5 %. With independent errors the budget has contributions 0.5218, 0.5143, 0.5093 and 0.5093. Give the first-order Sobol indices of the four inputs to first order. Then let the four errors be fully correlated: what are $u(F)$, $c(\{i\})$ for each input, and the Shapley effects?

### C2.

The total indices of ten inputs are each tested against zero at the 5 % level, in order to drop the inputs that do not matter. If in truth none of the ten mattered and the tests were independent, with what probability would at least one input be kept? Which level per test holds that probability at 5 %?

### C3.

A Gaussian-process emulator is validated on 2000 fresh runs; its 95 % predictive intervals contain 84.4 % of them. Is that compatible with a calibrated emulator? Which diagnostic tells you whether the intervals are too narrow or the mean is biased?
