# Problems — Week 4.9

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.9`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2; add P1(a)–(b) and P3(a).** Everything else is optional, about 1.5 h in all, and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. KernelSHAP with three players (completion) — (a), (b) core

$k = 3$, $v(\{1,2\}) = v(\{1,2,3\}) = 1$ and $v = 0$ for all other coalitions.

(a) Complete. $h = 1 + \tfrac12 = \underline{\quad}$; each of the six coalitions has probability $\underline{\quad}$; $\phi = (\underline{\quad}, \underline{\quad}, \underline{\quad})$.
(b) Complete the residuals $r(z) = v(z) - z^\top\phi$: $r(1) = \underline{\quad}$, $r(2) = \underline{\quad}$, $r(3) = \underline{\quad}$, $r(12) = \underline{\quad}$, $r(13) = \underline{\quad}$, $r(23) = \underline{\quad}$. Then $\Omega_{11} = \underline{\quad}$, $\Omega_{33} = \underline{\quad}$, and the standard errors at $M = 100$ are $\underline{\quad}$ and $\underline{\quad}$.
(c) Player 3 is a null player. Why is its standard error not zero?
(d) Compute the limit variance of $\tilde\phi_1$, the estimate with the known matrix. Which estimator is better here, and why does the lab find the opposite?

### P2. The two derivations (goal and hint) — core

(a) Derive $\sqrt M(\hat\phi - \phi) \to \mathcal N\big(0,\ 4h^2\,\mathbb E[r^2\,Pzz^\top P]\big)$ for the constrained regression, with its assumptions. You may use $P\,\mathbb E[zz^\top]P = P/(2h)$.
(b) For $y = J(X - x)$ show that $s_i = J_i(\Sigma J^\top)_i$ sums to $J\Sigma J^\top$, and that it is the Shapley value of $v_\text{on}(S) = J_S\Sigma_{SS}J_S^\top$.

*Hint.* (a) Remove the constraint by writing $\phi = \tfrac\Delta k\mathbf 1 + \eta$. What does the sample normal equation say about $\hat\eta - \eta$? (b) Write $v_\text{on}$ as a sum of terms with one and with two members.

### P3. When is a share negative? (bare) — (a) core

Two radiances, $F$ to first order $A\,e_\text{in} - B\,e_\text{out}$ with $A = 104.36$, $B = 102.86$.

(a) $u_c = 1\,\%$, $u_d = 0.5\,\%$. Compute the correlation, $u(F)$ and the two shares as fractions of the variance.
(b) Show that the share of $L_\text{out}$ is negative exactly when $\rho > B/A$.
(c) For $u_c = 2\,\%$, at which $u_d$ does the share vanish? What is the share of the differential mode there?

### P4. An uncertain explanation of a more certain prediction (bare)

A linear model has attributions $\phi_i = w_i(x_i - \mu_i)$. The posterior covariance of $(w_1, w_2)$ is $\begin{pmatrix}0.04 & -0.03\\-0.03 & 0.04\end{pmatrix}$ and $x - \mu = (1, 0.5)$.

(a) Compute $K$, $u(\phi_1)$, $u(\phi_2)$, the standard uncertainty of the prediction relative to the background, and the shares.
(b) Someone ranks the inputs by $u(\phi_i)$ and concludes that input 2 contributes a quarter as much to the variance as input 1. What is wrong?
(c) For which $x_2 - \mu_2$ (with $x_1 - \mu_1 = 1$) is the prediction most certain? Interpret.

### P5. Complements (bare)

$k = 3$ and $v = u_{\{1,2,3\}}$: the value is 1 for the full coalition and 0 for all others.

(a) Compute $\phi$, the residuals, and $\Omega_{11}$.
(b) Compute $\Omega_{\text{pair},11}$ and the factor gained by pairing.
(c) Why does pairing not give the exact answer here, although it does in P1?

### P6. Spending a budget of model runs (bare)

For $\phi$ of the differential calibration error in the lab, the standard error is $0.0539/\sqrt M$ from $M$ coalitions and $0.164/\sqrt{n_b}$ from $n_b$ background rows. One explanation costs $M\,n_b$ model runs.

(a) With 65 536 runs, compute the total standard error for $M = n_b = 256$.
(b) Find the best split and its standard error.
(c) Which conditions limit how far $M$ can be reduced?

---

## Section C — cumulative (unlabelled)

### C1.

The band-averaged retrieval of 16 × 16 pixels has $u = 0.028$ from all effects visible in the frames. For the default scene ($r = 0.40$, $G = 101.86$), what relative error of the band depth has the same size? Compare it with the tolerance of 0.147 % that earlier weeks used, and say why the two differ.

### C2.

A band for attributions is calibrated on 19 plots at level 90 %. Which order statistic is the factor? What is the exact coverage if the scores have no ties? What happens with 8 plots?

### C3.

In a model with independent inputs, input 3 has first-order index 0.00 and total index 0.24. Give the bracket for its Shapley effect and its value if all interactions are of two inputs. What does the GUM budget report for it, if the gradient at the mean is zero?
