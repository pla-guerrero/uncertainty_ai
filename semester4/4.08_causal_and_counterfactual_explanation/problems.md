# Problems — Week 4.8

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.8`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2(a)–(b); add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Abduction, action, prediction (completion) — core

$W = 0.8Z + U_W$, $R = 0.40 - 0.03W + U_R$, $\hat F = 1.5 - 0.05Z - 0.15W - 2.56R + U_F$. A patch has $(Z, W, R, \hat F) = (0, 1, 0.38, 0.40)$.

(a) Complete. Abduction: $U_R = \underline{\quad}$; the equation for $\hat F$ without noise gives $\underline{\quad}$, so $U_F = \underline{\quad}$.
(b) Complete. Action $W := 0$. Prediction: $R' = \underline{\quad}$, $\hat F' = \underline{\quad}$, and the patch's own effect of stress is $\underline{\quad}$.
(c) Name one number in (b) that would be the same for every patch, one that would not, and the assumption behind the first.

### P2. The Darmois construction (goal and hint) — core

(a) $\mathbf x \in \mathbb R^2$ has a positive continuous density with continuous positive marginals. Define $z_1 = F_1(x_1)$, $z_2 = F_2(x_2 \mid x_1)$. Show that $g: \mathbf x \mapsto \mathbf z$ is one-to-one onto the unit square and that $z_1, z_2$ are independent and uniform.
(b) Conclude that the sources of a non-linear mixture $\mathbf x = f(\mathbf s)$ are not identified by independence, and state the conditions you used.
(c) Let $s_1, s_2$ be independent standard normal, $x_1 = (s_1 + s_2)/\sqrt2$, $x_2 = s_2$. Compute $\xi_i = \Phi^{-1}(z_i)$ in terms of the sources. What geometric operation is it?
(d) For each of these, name the assumption of the argument that it removes: linear mixing of non-Gaussian sources; a label that changes the distribution of the sources and not the mixing.

*Hint.* Condition on $x_1$ and apply the probability integral transform. What does the resulting distribution of $z_2$ depend on?

### P3. A counterfactual with a missing measurement (bare)

Model of P1. For a patch with $Z = 0$, $W = 1$, $\hat F = 0.45$ the reflectance was not recorded. $\mathrm{sd}(U_R) = 0.02$, $\mathrm{sd}(U_F) = 0.05$.

(a) What would $\hat F$ have been with $W = 0$? How certain is the answer?
(b) What would $\hat F$ have been had the reflectance been $R = 0.40$, with $W = 1$? Give mean and standard deviation.
(c) Why does one answer have an uncertainty and the other none?

### P4. Adjustment in a table (bare)

Dry soil $Z \in \{0, 1\}$ with $P(Z = 1) = 0.4$; stress with $P(W = 1 \mid Z = 0) = 0.2$, $P(W = 1 \mid Z = 1) = 0.7$. Mean fluorescence: 1.50 and 1.35 for $W = 0, 1$ at $Z = 0$; 1.20 and 0.95 at $Z = 1$. $Z$ is the only parent of $W$.

(a) Compute the naive contrast $\mathbb E[F \mid W = 1] - \mathbb E[F \mid W = 0]$.
(b) Compute the average effect of stress by back-door adjustment.
(c) Least squares of $F$ on $W$ and an indicator of $Z$ weights the stratum contrasts by $P(z)\,P(w{=}1 \mid z)\,P(w{=}0 \mid z)$. What does it return, and when does it agree with (b)?
(d) Dry plots are always stressed: $P(W = 1 \mid Z = 1) = 1$. What can still be said?

### P5. Nearest counterfactual and recourse (bare)

$f = 0.3 - 0.2x_1 + 0.6x_2$; median absolute deviations $m_1 = 0.15$, $m_2 = 0.30$. In the world $x_2 = 0.4 + 1.1x_1 + u$. The prediction should rise by 0.23.

(a) Give the nearest counterfactual (weighted $\ell_1$) and its distance.
(b) Only $x_1$ can be acted on. By how much must it change if the other column is taken as fixed, and by how much along the graph?
(c) In fact $x_2$ is the cause of $x_1$. What does the action of (b) achieve?

### P6. The treatment effect on a retrieval (bare)

Stress lowers $F$ from 1.50 to 1.35 and $r$ from 0.40 to 0.37. $E_\text{in} = 480$, $d = 0.40$; the depth used is $d(1 + \delta)$.

(a) Derive $\hat F = F + k(\delta)\,r$ and evaluate $k$ for $\delta = 0.5\,\%$. What effect of stress does the retrieval show, and what share of the true one is hidden?
(b) For which $\delta$ does the effect disappear?
(c) Which adjustment recovers the effect on $F$? Give its two assumptions that you consider weakest here, and for each a measurement that would replace the assumption.

---

## Section C — cumulative (unlabelled)

### C1.

In P6 with $\delta = 1\,\%$, the contrast is adjusted for a measured reflectance whose error variance is a quarter of the variance of the true reflectance within strata of $W$ and $Z$. What does the adjusted contrast converge to?

### C2.

Instead of adjusting for reflectance, you correct the band depth with a non-fluorescent reference. How well must $\delta$ be known for the artefact in the *effect* of stress to stay below 10 % of 0.15? Compare with the requirement for 10 % of $F$ itself in a single retrieval, and explain the difference.

### C3.

A colleague computes conditional Shapley values of a regression for $(X_1, X_2)$, jointly normal, and reads $\phi_1$ as the causal effect of $X_1$. Under which graph and for which coalition value is a causal reading right, and can the data tell you that you have that graph?
