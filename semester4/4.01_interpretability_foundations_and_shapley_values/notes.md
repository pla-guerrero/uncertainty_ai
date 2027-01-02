# Week 4.1 — Interpretability foundations and Shapley values

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $N = \{1, \dots, k\}$ the players (inputs); $S, T, u \subseteq N$ sets of players; $S \cup i$, $S \setminus i$ for adding and removing one; $\sim S$ the inputs outside $S$; $v$ a **game**, a function on the subsets of $N$ with $v(\emptyset) = 0$; $\phi_i(v)$ the value given to player $i$; $u_T$ the unanimity game of $T$; $c_T$ the coefficients (dividends) of a game; $f$ the model, $x$ the case explained, $X$ a random input; $v_x$ the game of one prediction; $S_i$, $T_i$, $S_u$, $\mathrm{Sh}_i$, $V$ the first-order, total and set Sobol indices, the Shapley effect and the variance of Week 2.3. $S_i$ and $S_u$ (indices) always carry a subscript; $S$ alone is a set.

## 1. The problem

A model predicts $F$ for a cell, and someone asks why. Before any method is chosen, two questions need an answer.

**What is the explanation for, and for whom?** Each purpose has its own test of success.

| Who asks | Purpose | What they need | Test |
|---|---|---|---|
| You, building the model | find a wrong dependence, a leak, a bug | what the *function* does, also where data are thin | the defect is found |
| A plant scientist | learn about the canopy | what the *data* say about a relation | it holds in an experiment or an independent data set |
| The user of one map value | decide whether to act on it | reliability for this cell, what would change the value | decisions get better |
| A reviewer | judge the processing chain | a faithful and complete description | the description predicts the model's behaviour |

Doshi-Velez and Kim order evaluations accordingly: on the real task with real users, on a simplified task with people, or by a formal proxy with no people. An attribution that is recommended by its axioms has passed, at best, the third kind. Lipton separates *transparency* (the mechanism can be followed) from *post-hoc explanation* (something is said about a model that cannot). Rudin's objection to the second: an explanation that is not the model is wrong somewhere, or it would be the model; where an interpretable model predicts as well, use it. Section 9 puts this to a test.

**What quantity is being estimated?** An attribution is a number computed from a function, a distribution and a choice of coordinates. This week derives one family, shows what the number is, and separates it from the three things it is mistaken for: a sensitivity, a share of information, and a cause.

## 2. Axioms

Players form coalitions; $v(S)$ is what $S$ achieves together. A *value* is a rule that assigns to every game on $N$ the payments $\phi_1(v), \dots, \phi_k(v)$.

- **E (efficiency)** $\sum_i\phi_i(v) = v(N)$.
- **S (symmetry)** If $v(S \cup i) = v(S \cup j)$ for every $S$ containing neither $i$ nor $j$, then $\phi_i(v) = \phi_j(v)$.
- **N (null player)** If $v(S \cup i) = v(S)$ for every $S$, then $\phi_i(v) = 0$.
- **A (additivity)** $\phi(v + w) = \phi(v) + \phi(w)$.

## 3. Result 1: there is exactly one such value

**Claim.** Exactly one rule satisfies E, S, N and A for all games on $N$:

$$\phi_i(v) = \sum_{T \ni i}\frac{c_T}{|T|} = \sum_{S \subseteq N \setminus i}\frac{|S|!\,(k - |S| - 1)!}{k!}\,\big[v(S \cup i) - v(S)\big], \qquad c_T = \sum_{S \subseteq T}(-1)^{|T| - |S|}\,v(S). \tag{1}$$

*Derivation.* **Step 1: a basis.** For non-empty $T$ let $u_T(S) = 1$ if $T \subseteq S$ and 0 otherwise: the coalition wins once all of $T$ is in it. The games on $N$ form a vector space of dimension $2^k - 1$, and there are $2^k - 1$ unanimity games. They are linearly independent: suppose $\sum_T a_Tu_T = 0$ with some $a_T \ne 0$, and let $T_0$ be a set of smallest size with $a_{T_0} \ne 0$. Evaluate at $S = T_0$. Only sets $T \subseteq T_0$ contribute, and the proper subsets have $a_T = 0$, so $a_{T_0} = 0$, a contradiction. Hence every game is $v = \sum_Tc_Tu_T$ with unique coefficients, that is

$$v(S) = \sum_{T \subseteq S}c_T \quad\text{for every } S. \tag{2}$$

The $c_T$ in (1) solve (2): $\sum_{T \subseteq S}\sum_{R \subseteq T}(-1)^{|T| - |R|}v(R) = \sum_{R \subseteq S}v(R)\sum_{R \subseteq T \subseteq S}(-1)^{|T| - |R|}$, and the inner sum is $(1 - 1)^{|S| - |R|}$, which is zero unless $R = S$.

**Step 2: the axioms fix the value of one basis game.** Take $c\,u_T$ for any number $c$. A player $i \notin T$ never changes the outcome and gets 0 by N. Two players $i, j \in T$ are symmetric, because without one of them the coalition has value 0 whether the other is present or not; by S all members get the same. By E that is $c/|T|$ each.

**Step 3: uniqueness.** Apply A to $v = \sum_T(c_Tu_T)$: a rule with the four properties must give $\phi_i(v) = \sum_{T \ni i}c_T/|T|$. Homogeneity in $c$ was not assumed; step 2 covers every multiple.

**Step 4: existence.** Define $\phi$ by this formula and check the axioms. *A*: $c_T$ is linear in $v$. *E*: $\sum_i\sum_{T \ni i}c_T/|T| = \sum_Tc_T = v(N)$ by (2). *N and S*: for $R$ not containing $i$, split the sum for $c_{R \cup i}$ by whether the subset contains $i$:

$$c_{R \cup i} = \sum_{S \subseteq R}(-1)^{|R| - |S|}\,\big[v(S \cup i) - v(S)\big].$$

If $i$ is null, all brackets vanish, so $c_T = 0$ for every $T \ni i$ and $\phi_i = 0$. If $i$ and $j$ are symmetric, the formula gives $c_{R \cup i} = c_{R \cup j}$ for every $R$ that contains neither; sets that contain both contribute equally to $\phi_i$ and $\phi_j$; so $\phi_i = \phi_j$.

**Step 5: the second form.** Let the players arrive in a random order, all $k!$ equally likely, and pay each the increase of $v$ at its arrival. By (2), $c_T$ is gained when the last member of $T$ arrives, and each member is last with probability $1/|T|$. So the expected payment is $\sum_{T \ni i}c_T/|T|$. The set $S$ stands exactly before $i$ in $|S|!\,(k - |S| - 1)!$ of the orders, which gives the weights. $\qquad\blacksquare$

**What it means.** A game is a sum of pure joint effects $c_T$, and the Shapley value splits each one equally among its members. Everything debatable is in two places. Axiom S splits an interaction equally because it knows nothing else about the members. And the theorem starts *after* the game has been chosen: it does not say which $v$ belongs to a prediction. "The unique fair attribution" is a statement about games, not about models.

> **Why?** Which axiom fails for the rule "pay player $i$ its last contribution, $v(N) - v(N \setminus i)$"? Which fails for "pay $v(\{i\})$"? Where have you met both rules before?

## 4. Result 2: the variance game, Sobol indices and Shapley effects

The game of Week 2.3 is $v(S) = \mathbb V\big[\mathbb E[Y \mid X_S]\big]/V$. That week obtained its Shapley value by counting orders. The expansion (2) gives it at sight, and more.

**Assumptions.** **H1** independent inputs. **H2** $\mathbb E[f(X)^2] < \infty$ and $V > 0$.

**Claim.** Under H1 and H2 the dividends are the Sobol indices, $c_T = S_T \ge 0$. Hence

$$\mathrm{Sh}_i = \sum_{u \ni i}\frac{S_u}{|u|}, \qquad S_i \le \mathrm{Sh}_i \le T_i, \qquad T_i - \mathrm{Sh}_i = \sum_{u \ni i}\Big(1 - \frac1{|u|}\Big)S_u .$$

Either inequality is an equality exactly when $X_i$ takes part in no interaction. If $X_i$ takes part in pair interactions only, $\mathrm{Sh}_i = \tfrac12(S_i + T_i)$.

*Derivation.* Week 2.3 showed $\mathbb E[Y \mid X_S] - f_0 = \sum_{\emptyset \ne T \subseteq S}f_T$ with orthogonal terms, so $v(S) = \sum_{\emptyset \ne T \subseteq S}S_T$. This is (2); its coefficients are unique, so $c_T = S_T$, and $S_T = V_T/V \ge 0$. Insert in (1). The singleton term of the sum is $S_i$ and the others are non-negative: $\mathrm{Sh}_i \ge S_i$. Since $1/|u| \le 1$, $\mathrm{Sh}_i \le \sum_{u \ni i}S_u = T_i$, with the stated difference. Both gaps vanish if and only if $S_u = 0$ for all $u \ni i$ with $|u| \ge 2$. For pairs, $\mathrm{Sh}_i = S_i + \tfrac12(T_i - S_i)$. $\qquad\blacksquare$

**Without H1 the bracket can fail.** $v$ remains a game, $\mathrm{Sh}_i \ge 0$ and $\sum_i\mathrm{Sh}_i = 1$ still hold, but dividends can be negative (redundancy). Let $Y = X_3$, $X_1 = Z$, $X_2 = X_3 + Z$ with $X_3$, $Z$ independent, normal, of unit variance. $X_1$ is not in the model and is independent of $Y$; $v(\{1\}) = 0$ and $1 - v(\{2, 3\}) = 0$. Yet $\mathrm{Sh}_1 = 1/12$, because $X_1$ cleans $X_2$ in the order $2, 1, 3$ (problem P6). Shapley effects of dependent inputs measure worth as information, not use by the model.

## 5. Result 3: from single predictions to indices

To explain one prediction, take the game

$$v_x(S) = \mathbb E\big[f(x_S, X_{\sim S})\big] - \mathbb E[f(X)], \tag{3}$$

with the inputs outside $S$ drawn from their distribution. Its Shapley values $\phi_i(x)$ are the SHAP values of Lundberg and Lee; by E they satisfy $f(x) = \mathbb E[f(X)] + \sum_i\phi_i(x)$.

**Claim.** Under H1 and H2, $\phi_i(x) = \sum_{u \ni i}f_u(x_u)/|u|$ with $f_u$ the Hoeffding–Sobol terms, and

$$\frac{\mathrm{Cov}\big(\phi_i(X), f(X)\big)}{V} = \mathrm{Sh}_i, \qquad \frac{\mathbb V[\phi_i(X)]}{V} = \sum_{u \ni i}\frac{S_u}{|u|^2}, \qquad S_i \le \frac{\mathbb V[\phi_i(X)]}{V} \le \mathrm{Sh}_i \le T_i .$$

*Derivation.* Under H1, $\mathbb E[f(x_S, X_{\sim S})] = \sum_{u \subseteq S}f_u(x_u)$, because every term with a member outside $S$ integrates to zero. So (3) has the dividends $c_u = f_u(x_u)$, and (1) gives $\phi_i$. The $f_u$ are orthogonal with mean zero: $\mathrm{Cov}(\phi_i, f) = \sum_{u \ni i}V_u/|u|$ and $\mathbb V[\phi_i] = \sum_{u \ni i}V_u/|u|^2$. Compare the weights $1/|u|^2 \le 1/|u| \le 1$; for $|u| = 1$ all are one. $\qquad\blacksquare$

**What it means.** The local and the global analysis are one decomposition read at two scales, and the sensitivity analysis of a fitted model comes free with its attributions. The usual summary, $\mathbb E|\phi_i|$, is neither a Sobol index nor a Shapley effect, and mean squares of attributions do not sum to the variance when there are interactions. For the field of Week 2.10 (boosting on $F_0, L_\text{out}$, sunlit fraction, angle, frames, *with the inputs shuffled independently*), the lab finds for $L_\text{out}$ 0.63, 0.63, 0.66 and 0.73 for $S_i$, $\mathbb V[\phi_i]/V$, $\mathrm{Sh}_i$ and $T_i$. On the real rows the inputs are dependent and the identities do not apply.

## 6. Result 4: two value functions, two meanings

When inputs are dependent, "the other inputs drawn from their distribution" is ambiguous.

- **Marginal** (interventional): (3) as written; $X_{\sim S}$ keeps its own distribution whatever $x_S$ is.
- **Conditional** (observational): $v_x(S) = \mathbb E[f(X) \mid X_S = x_S] - \mathbb E[f(X)]$.

**Worked case.** The retrieval error to first order is $f = A\,e_\text{in} - B\,e_\text{out}$, $A = 104.36$, $B = 102.86$, with $e_\text{in} = \varepsilon_c + \tfrac12\varepsilon_d$, $e_\text{out} = \varepsilon_c - \tfrac12\varepsilon_d$ (Week 1.6), $u_c = 2\,\%$, $u_d = 0.15\,\%$, independent normal modes: equal variances and $\rho = 0.99719$.

*Marginal.* $f$ is additive, so $\phi_\text{in} = A\,e_\text{in}$ and $\phi_\text{out} = -B\,e_\text{out}$: the two terms of the formula.

*Conditional.* With equal variances, $m_\text{in} = \mathbb E[f \mid e_\text{in}] = (A - \rho B)\,e_\text{in}$ and $m_\text{out} = (\rho A - B)\,e_\text{out}$. For two players (1) reads $\phi_\text{in} = \tfrac12(m_\text{in} + f - m_\text{out})$, $\phi_\text{out} = \tfrac12(m_\text{out} + f - m_\text{in})$. Here $A - \rho B = 1.789$ and $\rho A - B = 1.207$.

| Cell | $f$ | marginal $(\phi_\text{in}, \phi_\text{out})$ | conditional | in $(\varepsilon_c, \varepsilon_d)$ |
|---|---|---|---|---|
| common, $\varepsilon_c = 2\,\%$ | 0.030 | $(+2.087, -2.057)$ | $(0.021, 0.009)$ | $(0.030, 0)$ |
| differential, $\varepsilon_d = 0.15\,\%$ | 0.155 | $(0.078, 0.077)$ | $(0.079, 0.077)$ | $(0, 0.155)$ |

**What an attribution to $L_\text{in}$ means here.** The marginal one says: reset $L_\text{in}$ to its error-free value, leave $L_\text{out}$ as it is, and $f$ changes by 2.09. That is correct arithmetic about a state the instrument does not enter: of the hybrids that combine one cell's $e_\text{in}$ with another's $e_\text{out}$, 87 % have a differential error beyond three $u_d$. The conditional one says: learning $e_\text{in}$ moves the expectation of $f$ by little, since $L_\text{out}$ moves with it. Neither names the cause. When $L_\text{in}$ and $L_\text{out}$ move together there is no separate contribution of $L_\text{in}$ to report. In the coordinates $(\varepsilon_c, \varepsilon_d)$ the inputs are independent, both value functions agree by H1, and each row of the table has one entry.

**Claim (no rule has both virtues).** Let $X_1 = X_2$ with probability one, not constant. No attribution rule satisfies, for all models, E (the $\phi_i(x)$ sum to $f(x) - \mathbb E[f(X)]$) together with **(D)** an input that the function does not use gets zero, and **(M)** two functions that agree on the support of $X$ get the same attributions there.

*Derivation.* Take $f(x) = x_1$ and $g(x) = x_2$, which agree on the support. At a point $x$ of the support with $x_1 \ne \mathbb E X_1$: by D, $\phi_2(f) = 0$, so by E $\phi_1(f) = x_1 - \mathbb E X_1 \ne 0$. By D, $\phi_1(g) = 0$. By M, $\phi_1(f) = \phi_1(g)$. Contradiction. $\qquad\blacksquare$

The marginal value function has D and not M: it evaluates $f$ at points $(x_S, X_{\sim S})$ that may have no data near them, so a change of $f$ where there are no data changes the explanation of cells where there are. This is the **off-manifold problem**. The conditional one has M and not D: it gives credit to an unused input that is correlated with a used one. Choose by purpose: the function (debugging, first row of section 1) or the information (second row). A causal reading needs more than either, namely which input moves which.

> **Why?** A colleague finds that sunlit fraction has a large conditional attribution in a model that, as you know from the code, never reads it. Is that an error? What would the marginal attribution be, and which of the two answers the question "should we keep producing the sunlit-fraction map"?

## 7. Result 5: effect plots and permutation importance

For $f$ and input 1, define the **partial dependence** $\mathrm{PD}(z) = \mathbb E[f(z, X_{\sim 1})]$, the **conditional mean** $\mathrm M(z) = \mathbb E[f(X) \mid X_1 = z]$, and the **accumulated local effect** $\mathrm{ALE}(z) = \int_{z_0}^z\mathbb E\big[\partial_1f(X) \mid X_1 = t\big]dt$, each up to a constant. $\mathrm{PD}$ and $\mathrm M$ are the one-player coalitions of the two games of section 6.

**Claim.** (a) If $f(x) = \sum_jh_j(x_j)$ with $h_1$ differentiable and $X_1$ distributed over an interval, $\mathrm{PD}$ and $\mathrm{ALE}$ both return $h_1$ up to a constant, for any dependence; $\mathrm M$ adds $\sum_{j \ne 1}\mathbb E[h_j(X_j) \mid X_1 = z]$. (b) For $f = x_1x_2$ and a standard normal pair with correlation $\rho$: $\mathrm{PD} = 0$, $\mathrm{ALE} = \tfrac12\rho z^2$, $\mathrm M = \rho z^2$.

*Derivation.* (a) $\mathbb E[f(z, X_{\sim 1})] = h_1(z) + \text{const}$; $\partial_1f = h_1'(x_1)$, whose conditional mean is $h_1'(t)$; the third is the definition. (b) $\mathbb E[zX_2] = 0$; $\mathbb E[X_2 \mid X_1 = t] = \rho t$, integrated to $\rho z^2/2$ from $z_0 = 0$; $\mathbb E[zX_2 \mid X_1 = z] = \rho z^2$. $\qquad\blacksquare$

PD asks "if $x_1$ were set by hand, for every cell", ALE "if $x_1$ were nudged where the data are", M "what is predicted for cells with this $x_1$". The finite-difference estimate of ALE evaluates $f$ only within one bin of a data point, so it stays close to the data; PD does not.

**Permutation importance** replaces column $i$ by a shuffled copy and records the increase of the squared error.

**Claim.** If $f(X) = \mathbb E[Y \mid X]$ and $X_i'$ is drawn from the marginal of $X_i$ independently of $(X, Y)$, the increase is $\mathbb E\big[(f(X) - f(X_{\sim i}, X_i'))^2\big]$. Under H1 this is $2VT_i$. For $f = \beta_0 + \boldsymbol\beta^\top x$ it is $2\beta_i^2\,\mathbb V[X_i]$, whatever the correlation.

*Derivation.* Write $f'$ for the shuffled prediction. $\mathbb E[(Y - f')^2] = \mathbb E[(Y - f)^2] + 2\,\mathbb E[(Y - f)(f - f')] + \mathbb E[(f - f')^2]$; given $(X, X_i')$ the factor $f - f'$ is fixed and $Y - f$ has mean zero, so the cross term vanishes. Under H1 use (4) of section 4, Week 2.3. In the linear case $f - f' = \beta_i(X_i - X_i')$, and two independent copies differ by $2\,\mathbb V[X_i]$ in mean square. $\qquad\blacksquare$

If instead $X_i'$ is drawn given $X_{\sim i}$, a normal linear model gives $2\beta_i^2\,\mathbb V[X_i \mid X_{\sim i}]$. For the two radiance errors that is smaller by $1/(1 - \rho^2) = 178$. Shuffling a radiance does not measure its importance; it measures how far the formula goes wrong on cells that do not exist. In the lab, shuffling $L_\text{in}$ over the field gives rows whose implied $F_0$ lies outside the range of the data in 94 % of the cases.

## 8. Estimators

Evaluating (1) takes $2^k$ coalitions, each an average over background rows.

- **Sampling.** Draw an order and a background row, start from the row and switch the inputs to $x$ in that order. By step 5 of section 3 and linearity, the change at input $i$ is an unbiased draw of the marginal $\phi_i$. With $M$ independent draws the standard error is $s_i/\sqrt M$, for $M(k + 1)$ model runs, and every draw sums exactly to $f(x) - f(\text{row})$. The error bar refers to the background sample used: with 256 rows and the seven-input model of the lab, the exact value for $\varepsilon_d$ still varies by 0.012 between backgrounds, as much as the sampling error of about 230 orders.
- **Kernel SHAP** (Lundberg and Lee). The Shapley values are also the coefficients of the weighted least-squares fit $v(S) \approx \sum_{i \in S}\phi_i$ over $0 < |S| < k$, constrained to $\sum_i\phi_i = v(N)$, with weights $(k - 1)\big/\big[\tbinom k{|S|}\,|S|\,(k - |S|)\big]$. This is stated here without proof and checked numerically in `tests/test_solutions.py`. Sampling coalitions turns it into an estimator. It also relates SHAP to **LIME** (Ribeiro, Singh and Guestrin), which fits a local linear surrogate with a proximity weight chosen by the user; other weights give other attributions, without property E in general.
- **Tree SHAP** computes the values for tree ensembles without enumerating coalitions. In the `shap` package, `interventional` needs a background and is the marginal game; `tree_path_dependent` weights the branches by training counts, which is neither game of section 6. Always report which one, and the background.

## 9. What the lab finds

On the synthetic field of Week 2.10 ($\mathrm{sd}(F) = 0.446$; raw variables with $\rho(L_\text{in}, L_\text{out}) = 0.9995$; physical ones with $F_0$ in place of $L_\text{in}$):

- **One function, two explanations.** Linear regression makes identical predictions in both sets. Its mean $|\phi|$ are 5.70 and 5.44 for $L_\text{in}$ and $L_\text{out}$, and 0.17 and 0.22 for $F_0$ and $L_\text{out}$.
- **By design or after the fact.** Root-mean-square errors on random and on spatially blocked folds, physical variables: boosting 0.209 and 0.287; an explainable boosting machine (EBM: a sum of fitted one-variable curves) 0.229 and 0.281; with three pair terms 0.218 and 0.276; linear 0.251 and 0.277. In this one field boosting is ahead only on random folds, where test cells are neighbours of training cells. One field cannot show that the order reverses on blocked folds; Week 4.13 repeats the comparison over twelve fields. For a model without pair terms, $\phi_i$ is the curve itself, centred on the background: by section 3 there is nothing left to share.
- **A faithful explanation of a predictor is not a law.** The EBM's curve for the field angle rises as $0.25\,\theta^2$; the filter shift in this simulation requires 0.76. The curve of $F_0$ has slope 0.36 instead of one, because $F_0$ is noisy and the model shrinks it, and the correction shrinks with it: the ratio is 0.71.
- **Function and information.** The sunlit fraction alone predicts $F$ with $R^2 = 0.22$; its Shapley effect in the fitted function is 0.06; removing it and refitting costs 0.024 of an $R^2$ of 0.78. Three correct numbers for three questions.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| H1 in Results 2 and 3 | No bracket, negative dividends, $\mathrm{Cov}(\phi_i, f)/V$ is not the Shapley effect of the variance game |
| Inputs can be varied separately | The marginal game averages over impossible cells; change the coordinates or use conditional values and say so |
| The conditional expectation is known | It has to be estimated, with its own error; the lab refits the model for each of 32 subsets |
| The background represents "typical" | Attributions are differences from it; another background gives other values and signs |
| The model is good where it is evaluated | Attributions describe the model's errors as faithfully as its successes |
| One fitted model stands for all | Refits change attributions; with correlated inputs they can trade credit at constant prediction |

## 11. Common misconceptions

1. *"SHAP is the only fair explanation, because the Shapley value is unique."* It is unique for a given game. The game, the background and the coordinates are choices.
2. *"$\phi_i$ is the change of the prediction if $x_i$ were removed."* That is $v(N) - v(N \setminus i)$. $\phi_i$ averages it with the gains in all smaller coalitions.
3. *"A large attribution to $L_\text{in}$ means the in-band camera causes the error."* See the first row of the table in section 6.
4. *"Attributions of opposite sign show two effects that cancel."* With strongly correlated inputs they may show one effect in a poor coordinate system.
5. *"An interpretable model explains the process."* It explains itself.
6. *"The attribution tells me how certain the prediction is."* It decomposes the value $f(x) - \mathbb E f$, not the uncertainty of $f(x)$; that is the variance game of section 4 applied to the uncertain inputs.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Uniqueness | $\phi_i = \sum_{T \ni i}c_T/\lvert T\rvert$ | axioms E, S, N, A on all games |
| Variance game | $c_T = S_T$; $S_i \le \mathrm{Sh}_i \le T_i$ | H1, H2 |
| Attributions | $\phi_i = \sum_{u \ni i}f_u/\lvert u\rvert$; $\mathrm{Cov}(\phi_i, f) = V\,\mathrm{Sh}_i$ | H1, H2 |
| Conditional against marginal | D or M, not both | a duplicated input |
| Effects of $x_1x_2$ | PD 0, ALE $\tfrac12\rho z^2$, M $\rho z^2$ | standard normal pair |
| Permutation importance | $2VT_i$; linear $2\beta_i^2\mathbb V[X_i]$ | $f = \mathbb E[Y \mid X]$; H1 for the first |

- Shapley value: Shapley, "A value for $n$-person games" (1953). SHAP and the kernel: Lundberg & Lee (arXiv:1705.07874). LIME: Ribeiro, Singh & Guestrin (arXiv:1602.04938).
- Shapley effects and Sobol indices: Owen (2014); Song, Nelson & Staum (2016), as in Week 2.3.
- Partial dependence, ALE, permutation importance, additive models: Molnar, *Interpretable Machine Learning*, the chapters of those names. ALE: Apley & Zhu, Journal of the Royal Statistical Society B (2020).
- What explanation is for: Doshi-Velez & Kim (arXiv:1702.08608); Lipton (arXiv:1606.03490); Rudin (arXiv:1811.10154).
- Software in the lab: `shap` 0.55.0 and `interpret-core` 0.7.8. Numbers of this week: `tests/` in this folder. All field results are synthetic.
