# Problems — Week 4.1

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.1`. **Core, 0.5 h: P2 (the derivation) and P1.** The time budget of this week covers these two. P3–P6 and Section C are optional, about 1.5 h in all; if you do one more, take P3.

---

## Section A — this week

### P1. Three players (completion) — core

A variance game with independent inputs has $v(1) = 0.3$, $v(2) = 0.2$, $v(3) = 0.1$, $v(12) = 0.6$, $v(13) = 0.4$, $v(23) = 0.3$, $v(123) = 1$.

(a) Complete the dividends: $c_{12} = 0.6 - \underline{\quad} - \underline{\quad} = \underline{\quad}$, $c_{13} = \underline{\quad}$, $c_{23} = \underline{\quad}$, $c_{123} = 1 - \underline{\quad} = \underline{\quad}$.
(b) Complete: $\mathrm{Sh}_1 = 0.3 + \underline{\quad}/2 + \underline{\quad}/3 = \underline{\quad}$, $\mathrm{Sh}_2 = \underline{\quad}$, $\mathrm{Sh}_3 = \underline{\quad}$; sum $\underline{\quad}$.
(c) Give $S_1$ and $T_1$ and check the bracket. Why is $\mathrm{Sh}_1$ not half-way between them?

### P2. Uniqueness, and the link to Sobol indices (goal and hint) — core

(a) Prove that exactly one value satisfies efficiency, symmetry, null player and additivity on all games with $k$ players.
(b) For independent inputs and $v(S) = \mathbb V[\mathbb E[Y \mid X_S]]/V$, express $\mathrm{Sh}_i$ through the Sobol indices $S_u$ and show $S_i \le \mathrm{Sh}_i \le T_i$.

*Hint.* For (a), write a game as a combination of the games "wins if all of $T$ is present". For (b), compare $v(S) = \sum_{u \subseteq S}S_u$ with that combination.

### P3. A bright cell and a fluorescent cell (bare)

Cells of a field have $L_\text{out} = c + F$ and $L_\text{in} = 0.4\,c + F$, with reflected light $c$ (mean 152.789, standard deviation 15.279) and fluorescence $F$ (mean 1.5, standard deviation 0.3) independent and normal. The model is the FLD formula, $f = (L_\text{in} - 0.4\,L_\text{out})/0.6$.

(a) Cell 1 has $c$ one standard deviation above its mean and mean $F$. Cell 2 has mean $c$ and $F$ one standard deviation above its mean. Compute the marginal attributions to $L_\text{in}$ and $L_\text{out}$ for both.
(b) Compute the conditional attributions for both.
(c) Which statement about cell 1 would you give to a plant scientist? Propose coordinates in which the marginal attribution says it.

### P4. From attributions to indices (bare)

$f = x_1 + x_1x_2$ with independent standard normal inputs.

(a) Give $\phi_1(x)$ and $\phi_2(x)$, and their values at $x = (2, -1)$. What is odd about this case?
(b) Compute $S_i$, $\mathbb V[\phi_i]/V$, $\mathrm{Cov}(\phi_i, f)/V$ and $T_i$ for both inputs.

### P5. What shuffling measures (bare)

(a) For $f = A\,e_\text{in} - B\,e_\text{out}$ with the errors of section 6 of the notes ($\sigma^2 = u_c^2 + u_d^2/4$), compute the permutation importance of $e_\text{in}$ and compare it with $V = 0.1583^2$.
(b) Compute the importance when $e_\text{in}$ is instead redrawn given $e_\text{out}$.
(c) For $f = x_1x_2$ and a standard normal pair with correlation 0.8, compute the permutation importance of $x_1$.

### P6. Outside the bracket (bare)

(a) $Y = X_3$, $X_1 = Z$, $X_2 = X_3 + Z$, with $X_3$ and $Z$ independent standard normal. Tabulate $v(S)$ and show $\mathrm{Sh}_1 = 1/12$.
(b) Show that with two inputs the Shapley effect always lies between $v(\{i\})$ and $1 - v(\{j\})$, whatever the dependence.

---

## Section C — cumulative (unlabelled)

### C1.

A sampling estimator gives $\phi$ for the differential error with standard error 0.0189 from 100 orders, against a background of 256 rows. Repeating the *exact* calculation with new backgrounds of 256 rows gives a standard deviation of 0.0123. You want 0.002 for each contribution. How many orders and how many background rows? Which of the two is a Type A evaluation that the software reports to you?

### C2.

$F$ has standard deviation 0.446 over a field and the retrieval $F_0$ adds independent noise of 0.34. What slope does a regression of $F$ on $F_0$ have? A model that also sees brightness and sunlit fraction has slope 0.36 on $F_0$. Why is it smaller still?

### C3.

For a linear measurement model with independent inputs, express the GUM uncertainty budget in terms of the marginal Shapley values of the output. Then say what the budget offers that the attributions of a single measurement do not.
