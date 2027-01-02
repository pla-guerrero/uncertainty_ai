# Problems — Week 4.4

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.4`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2; add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Repeated runs (completion) — core

A concept set of 100 tiles is scored against $R = 20$ random sets. The mean score is 0.58, the standard deviation over the runs 0.08. From an experiment with random concept sets, the correlation of two runs that share a concept set is $\rho = 0.4$.

(a) Complete: the naive statistic is $t = (0.58 - \underline{\quad})/(0.08/\sqrt{\underline{\quad}}) = \underline{\quad}$, with a two-sided p-value of about $3 \times 10^{-4}$.
(b) Complete: $\kappa = 1 + \underline{\quad} \times \underline{\quad}/\underline{\quad} = \underline{\quad}$.
(c) Complete: under the null hypothesis that the concept set is a random set, $t/\sqrt\kappa = \underline{\quad}$ follows a $\underline{\quad}$ distribution, and the p-value is about $0.25$.
(d) Would $R = 500$ runs help to decide whether the concept matters? One sentence.

### P2. The derivative and its test (goal and hint) — core, the closed-book derivation

(a) Define the concept activation vector and derive $S(\mathbf x) = \nabla h(a(\mathbf x))^\top\mathbf v$. Define the TCAV score.
(b) Show that the expected score is 0.5 when concept set and counter-set are both random, and state the assumptions.
(c) Show that the one-sample $t$ statistic of $R$ runs with a shared concept set is distributed as $\sqrt\kappa\,t_{R-1}$, and give $\kappa$.
(d) Describe a test with the right reference, and name two things that its rejection does not establish.

*Hint.* (b) Exchange the two sets. (c) Write $T_r = 0.5 + A + \varepsilon_r$ and see what $s$ can and cannot notice.

### P3. Filter and pattern (bare)

Two activations as in section 3 of the notes: $a_1 = \delta c + n + e_1$, $a_2 = n + e_2$, $\mathbb V[n] = 1$, $\mathbb V[e_i] = 0.25$. The head is $h = a_1 + \eta a_2$ with $\eta > 0$.

(a) Compute the sign of the sensitivity for the filter and for the pattern as a function of $\eta$. For which $\eta$ do they disagree?
(b) Which of the two agrees with the effect of switching the concept on?
(c) A colleague standardises the activations before fitting the classifier. Which of the two scores can change, and why?

### P4. Leakage in a joint bottleneck (bare)

$y = \beta c + \gamma z$ as in section 7 of the notes.

(a) For $\beta = 2$, $\gamma = 1$, $\lambda = 5$ compute $\theta$, the $R^2$ of the concept and of the label, and compare the latter with the honest ceiling.
(b) Let $\beta = 0$: the concept has nothing to do with the label. Find the optimal $\theta$ as a function of $\lambda$. What does the channel named "$c$" contain for small $\lambda$?
(c) Propose an experiment, based on (b), that reveals leakage in a trained model without knowing the hidden variable.

### P5. Which concept to ask for (bare)

Two concepts with error covariance $P = \begin{pmatrix}0.04 & 0.03\\0.03 & 0.05\end{pmatrix}$ and head $\boldsymbol\beta = (1, -1)$.

(a) Compute the concept part of the mean squared error without intervention, and for a naive correction of concept 1 and of concept 2.
(b) The same with propagation. Which concept would you ask the expert for?
(c) Show that for general $\boldsymbol\beta$ a naive correction of concept 1 is worse than none exactly when $\beta_1^2P_{11} + 2\beta_1\sum_{j \ne 1}\beta_jP_{1j} < 0$.

### P6. The retrieval as a bottleneck (bare)

(a) $L_\text{in}$ and $L_\text{out}$ carry 0.5 % with correlation 0.90, $d$ is exact. Compute $u(F)$ without correction, after a naive correction of $L_\text{in}$, and with propagation ($A = 104.36$, $B = 102.86$).
(b) The reflectance in the absorption band is 0.001 higher than in the continuum band. By how much does the channel "$F$" change, and what would a user conclude who correlates $\hat F$ with canopy structure?
(c) Design a leakage test for your own $\hat F$, with a control.

---

## Section C — cumulative (unlabelled)

### C1.

You test 12 concepts in 5 layers with the rank test and want to control the probability of any false claim at 5 %. How many random sets does each test need at least? Would controlling the false discovery rate be cheaper?

### C2.

A report gives a TCAV score of 1.00 from 200 class tiles, with a bootstrap 95 % interval over the tiles of $[1.00, 1.00]$. What does the interval describe, and which sources of variation does it miss?

### C3.

A two-camera system reports $\hat F$ with $d = 0.404$; a reference panel then gives $d = 0.400$. Using $r = 0.40$ and the default scene, compute the erroneous $\hat F$ and the reflectance derived from it. Is the linear sensitivity good enough here? Could the error have been noticed from the reflectance?
