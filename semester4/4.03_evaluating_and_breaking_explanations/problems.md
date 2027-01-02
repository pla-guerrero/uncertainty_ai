# Problems — Week 4.3

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.3`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2; add P1 and P4(a).** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Baselines (completion) — core

$f(\mathbf x) = x_1x_2$ at $\mathbf x = (2, 3)$.

(a) Complete: on the segment from $\mathbf b$ to $\mathbf x$, $\partial_1 f = z_2(\alpha) = \underline{\quad} + \alpha\,\underline{\quad}$, whose average over $\alpha$ is $\underline{\quad}$. So $\phi_1 = (x_1 - b_1)\,\underline{\quad}$.
(b) Complete: for $\mathbf b = (0, 0)$, $\boldsymbol\phi = (\underline{\quad}, \underline{\quad})$; for $\mathbf b = (1, 0)$, $\boldsymbol\phi = (\underline{\quad}, \underline{\quad})$.
(c) Both attributions sum to 6. Why does completeness not distinguish them?

### P2. The impossibility result (goal and hint) — core

A complete and linear method, baseline $\mathbf b = \mathbf 0$, feature value $x_j = 0.6$, window half-width $\delta = 0.1$.

(a) Inside the window $h(t) = 0.5 + a(t - 0.6)$; to the left of it $h$ is linear with slope $s$ and continuous. Show that the attribution of $j$ is $0.1a + 0.5s$.
(b) Find $s$ for $a = +1$ and for $a = -1$ such that the attribution is 0.2 in both cases.
(c) State the theorem that follows, with its three assumptions, and prove it from the existence of such pairs.
(d) For each statement, say whether the theorem implies it: (i) the IG map of your network is wrong; (ii) no rule based on the map can guarantee better than chance about the sign of the local slope, for all networks of a rich class; (iii) two evaluations of the network cannot answer the question either.

*Hint.* For (a), completeness in one dimension: $h(0.6) - h(0)$. For (c), apply any rule to the two models and add sensitivity and specificity.

### P3. Two ways to remove a feature (bare)

$f(\mathbf x) = x_1$; $X_1, X_2$ standard normal with correlation $\rho = 0.95$; $\mathbf x = (0.5, 1.5)$.

(a) Compute the marginal and the conditional Shapley values.
(b) The conditional value of $x_1$ is negative although $f$ increases in $x_1$ and $x_1 > 0$. Interpret it.
(c) A background row has $x_2 = -1.5$. Compute $D^2$ for the composite point $(0.5, -1.5)$ and compare it with its mean for a real row and for a composite row.

### P4. Fooling SHAP (bare) — part (a) core

(a) Under an ideal detector, show that the hidden model's contribution is spread evenly: $\phi^e_j = \phi^\psi_j + (\Delta_N - \Delta_\varnothing)/p$.
(b) $p = 6$, $f$ and $\psi$ are 0/1 functions of one feature each, both with mean 0.5. For a point with $f = 1$, $\psi = 0$, give all six attributions of $e$ and check efficiency.
(c) The features consist of three independent blocks. How many coalitions can no detector recognise from single points, and why?

### P5. How often is the sign right? (bare)

$f(x) = ax^2 - x$ at $x = 1$, $a \sim \mathcal N(0, 1)$, baseline distribution with $\mathbb E\,X^2 = m$, $\mathbb E\,X = 0$.

(a) Compute $\phi$ and $f'(1)$, and the set of $a$ for which their signs differ, for $\tfrac12 < m < 1$.
(b) Evaluate its probability for $m = 0.6$.
(c) Which statement of the notes does this illustrate, and why is it not an instance of the impossibility theorem?

### P6. Judging the judges (bare)

(a) $f(\mathbf x) = x_1 - 2x_2$ at $(0.8, 0.1)$. Two methods: IG with baseline 0 and IG with baseline 0.45 in both features. Compute the output after one deletion for each method, under fill 0 and under fill 0.45. Which method wins under which fill?
(b) Two methods differ by $\Delta = 0.02$ in mean score, with paired standard deviation 0.15. How probable is the wrong order with 120 tiles? How many tiles for 5 %?
(c) With seven methods, how many pairs, and how many false "significant" differences at 5 % on average if all are equal?

---

## Section C — cumulative (unlabelled)

### C1.

Two methods are scored on the same tiles. Each score has standard deviation 0.20 over tiles and the two are correlated with 0.9. By what factor do the required tiles grow if the methods are instead compared on two independent sets of that size each?

### C2.

Multiply each IG attribution of $F$ for the zero-radiance baseline by 0.5 %. What are the two numbers, where have you met them, and why does the same trick fail with the non-fluorescent reference as baseline?

### C3.

Of 21 paired comparisons the five smallest p-values are 0.0004, 0.0021, 0.0030, 0.011, 0.04; the rest exceed 0.06. How many are rejected at 5 % by Bonferroni, by Holm, and by Benjamini–Hochberg? Which error does each control?
