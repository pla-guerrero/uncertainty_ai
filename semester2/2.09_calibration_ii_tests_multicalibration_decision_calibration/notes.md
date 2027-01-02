# Week 2.9 — Calibration II: tests, multicalibration, decision calibration

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f(x) \in [0, 1]$ the forecast for a case with features $x$; $Y \in \{0, 1\}$ the outcome (section 4 needs only $Y \in [0, 1]$); $p^\ast(x) = \mathbb E[Y \mid x]$ the full-information probability; $\mathcal G$ a finite collection of groups $g$, subsets of feature space that may overlap; $I_1, \dots, I_m$ a partition of $[0, 1]$ into level sets; $S = g \cap \{f \in I_v\}$ a **set** (group and level), with probability $\mu_S$, also $\mu_g = P(g)$, and mean residual $\Delta_S = \mathbb E[Y - f \mid S]$; hats denote averages over a sample; $\Phi$ the potential; $\varepsilon$ the tolerance. Scores are negatively oriented.

## 1. The problem

Week 2.8 measured and repaired calibration averaged over everything that shares a forecast value, and ended with a warning: an error that depends on something other than the forecast survives. A survey mixes crops, illumination and view angles. A retrieval can be calibrated over the survey and wrong in every shaded plot. Four questions follow. When does a finite test set contradict calibration? How is a reliability diagram drawn without an arbitrary choice of bins? Can one forecast be made calibrated in many overlapping groups at once, and what does that cost in data? And how much of this does a given decision need?

## 2. Result 1: testing calibration

**Assumptions.** **C1** The test cases are independent. **C2** The forecasts were not fitted to them. The null hypothesis is $H_0$: $P(Y_i = 1 \mid P_i) = P_i$; for a test of groups, $P(Y_i = 1 \mid P_i, \text{groups of } i) = P_i$.

**Consistency resampling.** Given the forecasts, $H_0$ fixes the joint distribution of the outcomes. Draw $Y_i^{(r)} \sim \mathrm{Bernoulli}(P_i)$, recompute the statistic $T$ (an ECE, a score, a maximum over groups) for $r = 1, \dots, R$, and set

$$\hat p = \frac{1 + \#\{r : T^{(r)} \ge T\}}{R + 1} .$$

**Claim.** Under $H_0$, $P(\hat p \le \alpha) \le \alpha$ for every $n$, every $R$ and every statistic.

*Derivation.* Under $H_0$, conditional on the forecasts, $T, T^{(1)}, \dots, T^{(R)}$ are independent and identically distributed, hence exchangeable. The numerator is the number of the $R + 1$ values that are at least $T$. At most $k$ of the $R + 1$ values can have such a count of $k$ or less, and $T$ is equally likely to be any of them, so $P(\text{count} \le k) \le k/(R + 1)$. Take $k = \lfloor\alpha(R + 1)\rfloor$. $\qquad\blacksquare$

**The binned test and its power.** With fixed bins (given the forecasts) let

$$Q = \sum_{b=1}^B Z_b^2, \qquad Z_b = \frac{\sum_{i \in b}(Y_i - P_i)}{\sqrt{\sum_{i \in b}P_i(1 - P_i)}} .$$

**Claim.** Under $H_0$, $\mathbb E[Q] = B$ exactly, and $Q \to \chi^2_B$ in distribution as the variance sum of every bin grows. Under an alternative with mean residual $\Delta_b$ in bin $b$, small enough that the variance of $Y$ is nearly $P(1 - P)$, $Q$ is approximately non-central $\chi^2_B(\lambda)$ with

$$\lambda = n\sum_b w_b\,\frac{\Delta_b^2}{v_b}, \qquad v_b = \mathbb E[P(1 - P) \mid b] .$$

*Derivation.* Given the forecasts, $\sum_{i \in b}(Y_i - P_i)$ has under $H_0$ mean 0 and variance $\sum_{i \in b}P_i(1 - P_i)$, so $\mathbb E Z_b^2 = 1$. Bins share no case, so the $Z_b$ are independent, and each is asymptotically normal by the Lindeberg central limit theorem for bounded terms. Under the alternative the mean of $Z_b$ is $n_b\Delta_b/\sqrt{n_bv_b}$ and its variance is nearly 1; a sum of squares of independent $\mathcal N(\nu_b, 1)$ variables is $\chi^2_B\big(\sum_b\nu_b^2\big)$, and $\nu_b^2 = n_b\Delta_b^2/v_b$. $\qquad\blacksquare$

**What it means.** $\lambda$ grows linearly in $n$. The $\lambda$ needed for power 0.8 at the 5 % level is 7.8 for one bin, 12.8 for five, 16.2 for ten and 30.2 for fifty: bins cost degrees of freedom. Too few bins lose $\lambda$, because residuals of opposite sign cancel inside a bin. For an overconfident forecaster in the lab the best of the tried numbers is five, with $n = 770$ for power 0.8 by the formula. The formula fails when bins expect few occurrences; the resampled critical value does not.

**Groups.** The natural statistic is $\max_S\lvert Z_S\rvert$ over the sets $g \cap \{f \in I_v\}$. Resampling whole outcome vectors gives its null distribution with the dependence between overlapping groups included. In the lab, with 2000 plots, the global test gives $p = 0.19$ and the group test over 174 sets gives $\max\lvert Z\rvert = 7.4$ against a 95 % point of 3.7. Not rejecting is not evidence of calibration unless the power against the errors that matter is stated.

## 3. Result 2: CORP, a diagram without bins

Sort the test cases by forecast. The **CORP** diagram (Dimitriadis, Gneiting & Jordan) plots the isotonic regression $\hat g$ of $y$ on $p$, computed by pool-adjacent-violators (Week 2.8, section 5), against $p$. The blocks replace the bins; the data choose their number and position, and the only assumption is that the true reliability function is non-decreasing. With a proper score $S$, mean $\bar S$, and base rate $\bar y$,

$$\bar S(p) = \underbrace{\bar S(p) - \bar S(\hat g)}_{\mathrm{MCB}} - \underbrace{\big(\bar S(\bar y) - \bar S(\hat g)\big)}_{\mathrm{DSC}} + \underbrace{\bar S(\bar y)}_{\mathrm{UNC}} :$$

**miscalibration**, **discrimination**, **uncertainty**. The identity is trivial; the signs are not.

**Claim.** $\mathrm{MCB} \ge 0$ and $\mathrm{DSC} \ge 0$ on every sample and for every proper score $S(p, y) = -G(p) - G'(p)(y - p)$ with $G$ convex (and $G'$ finite at the values used).

*Derivation.* Let $h$ be any non-decreasing function of $p$ and write $h_i, \hat g_i$ for values at case $i$. *Two facts about $\hat g$.* (i) On each block $\hat g$ is the mean of $y$, so $\sum_i(y_i - \hat g_i)\,\varphi(\hat g_i) = 0$ for every function $\varphi$. (ii) For $t > 0$, $\hat g + th$ is again non-decreasing, so its squared error is not smaller than that of $\hat g$; the derivative at $t = 0^+$ gives $\sum_i(y_i - \hat g_i)\,h_i \le 0$. Now let $q$ be a non-decreasing function of $p$. Then

$$\sum_i\big[S(q_i, y_i) - S(\hat g_i, y_i)\big] = \sum_i\underbrace{\big[G(\hat g_i) - G(q_i) - G'(q_i)(\hat g_i - q_i)\big]}_{\ge 0,\ \text{convexity}} - \sum_i G'(q_i)(y_i - \hat g_i) + \sum_i G'(\hat g_i)(y_i - \hat g_i) .$$

The last sum is zero by (i). $G'$ is non-decreasing, so $h = G'(q)$ is a non-decreasing function of $p$ and the middle term is non-negative by (ii). Hence $\hat g$ has the smallest mean score among all non-decreasing functions of $p$. Both $q = p$ and the constant $q = \bar y$ are such functions. $\qquad\blacksquare$

The same $\hat g$ serves every proper score: one curve, one decomposition per score. Two cautions. MCB is positive even for a calibrated forecaster, because $\hat g$ also fits the noise; its value must be compared with the mean of MCB under consistency resampling. In the lab MCB is 0.0038 against 0.0028 for all plots, and 0.0735 against 0.0130 in the shade. And MCB measures calibration given the forecast: it does not see groups unless it is computed inside them.

> **Why?** The full-information forecast has the lower Brier score, yet its MCB is not lower than that of the globally calibrated one. Where does the decomposition show its advantage, and why there?

## 4. Result 3: multicalibration by boosting

**Definition.** $f$ is $\varepsilon$-**multicalibrated** on $\mathcal G$ and the partition $I_1, \dots, I_m$ if $\mu_S\Delta_S^2 < \varepsilon$ for every set $S = g \cap \{f \in I_v\}$ with $\mu_S > 0$. The weight $\mu_S$ is unavoidable: errors on sets of vanishing probability can be neither seen nor repaired. (The literature uses several variants of the weighting; the argument is the same.)

**Algorithm.** Start from $f_0$. While some set has $\mu_S\Delta_S^2 \ge \varepsilon$: choose one, replace $f$ by $f + \Delta_S$ on $S$, and clip to $[0, 1]$.

The level sets move with $f$: an update can push cases into other levels and can spoil a group that was in order. That the process ends is not obvious.

**Assumptions.** **M1** $Y \in [0, 1]$. **M2** $\mu_S$ and $\Delta_S$ are exact for the distribution in question.

**Claim.** Let $\Phi(f) = \mathbb E(Y - f)^2$.

1. Each update lowers $\Phi$ by at least $\mu_S\Delta_S^2 \ge \varepsilon$.
2. The algorithm stops after at most $T \le \mathbb E(f_0 - p^\ast)^2/\varepsilon$ updates; if $f_0$ is calibrated, $T \le 1/(4\varepsilon)$.
3. At the end, every group satisfies $\mathrm{err}(g) = \sum_v P(f \in I_v \mid g)\,\lvert\Delta_{g,v}\rvert \le \sqrt{m\varepsilon/\mu_g}$.

*Derivation.* (1) Let $f' = f + c$ on $S$ and $f' = f$ elsewhere. Only cases in $S$ contribute to the change:

$$\Phi(f) - \Phi(f') = \mathbb E\big[\big((Y - f)^2 - (Y - f - c)^2\big)\mathbb 1_S\big] = \mathbb E\big[\big(2c(Y - f) - c^2\big)\mathbb 1_S\big] = \mu_S\,(2c\Delta_S - c^2) = \mu_S\big(\Delta_S^2 - (c - \Delta_S)^2\big) .$$

With $c = \Delta_S$ this is $\mu_S\Delta_S^2$. Clipping replaces $f'$ by the nearest point of $[0, 1]$; since $Y$ lies in that interval, $\lvert Y - f'\rvert$ cannot grow, and $\Phi$ falls further or stays.

(2) $Y - f = (Y - p^\ast) + (p^\ast - f)$, and the cross term vanishes because $f$ depends on $x$ only and $\mathbb E[Y - p^\ast \mid x] = 0$. So

$$\Phi(f) = \mathbb E(Y - p^\ast)^2 + \mathbb E(f - p^\ast)^2 .$$

The first term does not depend on $f$; the second is never negative. The total decrease over all updates is therefore at most $\mathbb E(f_0 - p^\ast)^2$, and each update uses up at least $\varepsilon$. For calibrated $f_0$, $f_0 = \mathbb E[p^\ast \mid f_0]$, so $\mathbb E(f_0 - p^\ast)^2 = \mathbb E\,\mathbb V[p^\ast \mid f_0] \le \tfrac14$, the largest variance of a variable in $[0, 1]$.

(3) At termination $\lvert\Delta_{g,v}\rvert < \sqrt{\varepsilon/\mu_{g,v}}$. Hence $\mathrm{err}(g) \le \frac{1}{\mu_g}\sum_v\sqrt{\mu_{g,v}\,\varepsilon} \le \frac{1}{\mu_g}\sqrt{m\,\varepsilon\,\mu_g}$ by Cauchy–Schwarz, with $\sum_v\mu_{g,v} = \mu_g$. $\qquad\blacksquare$

**What it means.**

- The potential is the Brier score. Multicalibration on the population never costs Brier score: every repair lowers it. The reason $\Phi$ can fall although $f_0$ was calibrated is that the updates use the group, which a map of $f_0$ could not.
- The number of groups does not enter the bound on the rounds. It enters the cost of each round, and the data needed (section 5).
- If the criterion is instead $\lvert\Delta_S\rvert \ge \alpha$ on sets with $\mu_S \ge \beta$, put $\varepsilon = \beta\alpha^2$: at most $1/(4\beta\alpha^2)$ rounds from a calibrated start.
- The promise covers the groups in $\mathcal G$ and no others. Shaded plots and maize plots can both be calibrated while shaded maize is not, unless the intersection is a member of $\mathcal G$. And it is a promise about averages inside level sets, with the binning bias of Week 2.8 inside each.
- The result is no longer a function of the old forecast alone, so two plots with the same $\hat F$ can receive different probabilities. The group labels must be available, and correct, when the forecast is used.

> **Why?** The update for maize changes the forecasts of shaded maize, which had just been repaired. Explain why this cannot go on for ever, and why the same argument would fail if the sum of all group errors were used as the potential.

## 5. Result 4: what a finite sample changes

Run on $n$ calibration cases, the algorithm sees $\hat\mu_S$, $\hat\Delta_S$ and $\hat\Phi$. Result 3 applies to the **empirical distribution** as it stands, with $p^\ast$ read as the empirical conditional mean: the algorithm stops after at most $\hat\Phi(f_0)/\varepsilon$ rounds and is multicalibrated on its own data. Nothing has been said about new cases.

**Claim (one update).** Let $S$ be fixed in advance, with $n_S$ independent cases, residual variance $s_S^2$, and $c = \hat\Delta_S$. Without clipping, the population potential falls in expectation by

$$\mu_S\Big(\Delta_S^2 - \frac{s_S^2}{n_S}\Big) ,$$

which is positive only if $n_S > s_S^2/\Delta_S^2$.

*Derivation.* The identity in step (1) holds for any $c$. Take the expectation over the calibration sample: $\mathbb E(\hat\Delta_S - \Delta_S)^2 = s_S^2/n_S$. $\qquad\blacksquare$

With $s_S^2 = 0.17$, an error of 0.10 is worth repairing from 18 cases on, and an error of 0.03 from 189. The algorithm, however, selects sets *because* their residual looks large; for such sets $\hat\Delta_S$ overstates $\Delta_S$ on average and the true gain is smaller.

**Claim (uniform guarantee).** Let shifts be rounded to a fixed list of $K \ge 2$ values, let $T$ be a cap on the rounds set in advance, and $a = \lvert\mathcal G\rvert\,m\,K$. If $f_0$ does not depend on the calibration sample, then with probability at least $1 - \delta$, for every forecast reachable within $T$ rounds and every one of its sets $S$,

$$\big\lvert\hat{\mathbb E}[(Y - f)\mathbb 1_S] - \mathbb E[(Y - f)\mathbb 1_S]\big\rvert \le \eta = \sqrt{\frac{2}{n}\Big((T + 1)\log a + \log\frac2\delta\Big)} .$$

*Derivation.* An update is one of $a$ triples (group, level, shift), so at most $a^t$ forecasts are reachable in exactly $t$ rounds, each with $\lvert\mathcal G\rvert m = a/K$ sets. The number of (forecast, set) pairs is at most $\frac{a}{K}\sum_{t=0}^T a^t \le a^{T+1}$. Each is fixed before the data are seen; $(Y - f)\mathbb 1_S \in [-1, 1]$, so Hoeffding's inequality (Week 1.2) gives failure probability $2e^{-n\eta^2/2}$ per pair. A union bound gives the claim. $\qquad\blacksquare$

Rounding a shift with an error $\rho$ costs $\mu_S\rho^2$ of the gain (step (1) with $c = \Delta_S + \rho$), so a list fine enough that $\rho^2 \le \varepsilon/2$ at most doubles the bound on the rounds.

Since $\mathbb E[(Y - f)\mathbb 1_S] = \mu_S\Delta_S$, the guaranteed error of a set is of order $\eta/\mu_S$: **the guarantee degrades with the inverse of the set's share**. It is also very loose. For 37 groups, 10 levels, 17 shift values and $T = 21$ rounds, $n = 16\,000$ and $\delta = 0.05$ give $\eta = 0.157$, more than the mass of most sets. The bound explains the scaling; held-out data measure the actual error.

**Practical rules.** Keep a held-out set that the algorithm never sees. Report the number of cases in every group. Admit an update only if its residual is large against its standard error (the lab's guard at $\lvert Z_S\rvert \ge 3$), or shrink it towards zero (Week 1.10; problem C2). In the lab, 500 calibration plots improve the Brier score on those plots by 0.054 and worsen it on the population by 0.033; with 8000 plots both improve. Among groups with fewer than 30 expected calibration plots, 69 % came out worse than before.

## 6. Result 5: decision calibration

Full calibration asks that $f$ be right at every level. A decision uses less. Let a decision maker have actions $a \in \mathcal A$ (finite) and loss $\ell(y, a)$; write $\ell(p, a) = (1 - p)\,\ell(0, a) + p\,\ell(1, a)$ for the expected loss at probability $p$, and $D_a = \ell(1, a) - \ell(0, a)$. The **Bayes action** for a forecast is $\delta(f) = \arg\min_a\ell(f, a)$ (Week 1.12), with a fixed rule for ties.

**Assumption.** **L1** The loss depends on the case only through $Y$.

**Claim.** Suppose $\mathbb E\big[(Y - f)\,\mathbb 1\{\delta(f) = a\}\big] = 0$ for every action $a$. Then

1. (*honest cost*) the announced cost is the realised cost: $\mathbb E\,\ell(f, \delta(f)) = \mathbb E\,\ell(Y, \delta(f))$;
2. (*no relabelling*) for every map $\pi$ of actions to actions, $\mathbb E\,\ell(Y, \delta(f)) \le \mathbb E\,\ell(Y, \pi(\delta(f)))$.

If the condition holds for the two-action decisions "act if $f \ge t$" at every threshold $t$, then $f$ is calibrated.

*Derivation.* $\ell(Y, a) - \ell(f, a) = D_a(Y - f)$, because $\ell$ is linear in its first argument and $Y \in \{0, 1\}$. For any $\pi$,

$$\mathbb E\,\ell(Y, \pi(\delta(f))) - \mathbb E\,\ell(f, \pi(\delta(f))) = \sum_a D_{\pi(a)}\,\mathbb E\big[(Y - f)\,\mathbb 1\{\delta(f) = a\}\big] = 0 .$$

The identity map gives (1). For (2), $\mathbb E\,\ell(Y, \pi(\delta(f))) = \mathbb E\,\ell(f, \pi(\delta(f))) \ge \mathbb E\,\ell(f, \delta(f)) = \mathbb E\,\ell(Y, \delta(f))$; the inequality holds pointwise by the definition of $\delta$. For the last statement, $\mathbb E[(Y - f)\mathbb 1\{f \ge t\}] = 0$ for all $t$ gives zero on every interval $[s, t)$ by subtraction, hence on every Borel set of forecast values, hence $\mathbb E[Y \mid f] = f$ almost surely. $\qquad\blacksquare$

**What it means.**

- Two actions need two conditions, and the thresholds of the decision define the regions. This is the idea of Zhao et al., who treat several classes and whole families of losses; here it is written out for a binary outcome.
- **Accept or refly** (Week 1.12: accepting a bad plot costs 20 minutes, flying again costs 5; refly if $f \ge 0.25$). $D_\text{accept} = 20$ and $D_\text{refly} = 0$: an honest cost needs only the plots that are *accepted* to be right on average. Part 2 needs the other region as well.
- **Answer or abstain** at price $c$: no if $f < c$, yes if $f \ge 1 - c$, otherwise abstain. $D_\text{no} = 1$, $D_\text{yes} = -1$, $D_\text{abstain} = 0$. An overconfident $f$ breaks the two answer regions; miscalibration inside the abstention region leaves the announced cost correct.
- The result does not say that $\delta(f)$ is the best rule available. It says that nobody who sees only the chosen action can improve on it. A forecast that always says $\bar y$ is decision-calibrated and useless: resolution is a separate matter, as in Week 2.8.
- **With groups:** the condition on $g \cap \{\delta(f) = a\}$ makes the cost honest inside each group. This is multicalibration with the decision regions as level sets, and Result 3 holds unchanged, because its derivation used only that $S$ is determined by the group and the current forecast. Thirty-seven groups and the four regions that serve both decisions are 148 conditions, against 370 for ten levels, each estimated from more cases.

In the lab the globally calibrated forecaster announces 2.83 minutes per shaded plot and the planner pays 6.05, more than the 5 minutes of reflying every shaded plot without a forecast. After multicalibration the planner pays 4.79 and is told 4.52; with decision regions, 4.62 and 4.60.

## 7. Worked example: four cells

Two attributes, four cells, one forecast $f_0 = 0.30$ for all. Values assumed.

| Cell | share | $p^\ast$ |
|---|---|---|
| wheat, sun | 0.5 | 0.20 |
| wheat, shade | 0.2 | 0.40 |
| maize, sun | 0.2 | 0.30 |
| maize, shade | 0.1 | 0.60 |

The mean outcome is $0.10 + 0.08 + 0.06 + 0.06 = 0.30$: $f_0$ is calibrated. Excess potential $\mathbb E(f_0 - p^\ast)^2 = 0.005 + 0.002 + 0 + 0.009 = 0.016$. Groups: the four attribute values. Level sets: each distinct forecast value.

1. *Gains.* Wheat $0.7 \times 0.0429^2 = 0.0013$; maize $0.3 \times 0.1^2 = 0.0030$; sun $0.7 \times 0.0714^2 = 0.0036$; shade $0.3 \times 0.1667^2 = 0.0083$.
2. *Shade* is updated: forecast 0.467 in the shade, 0.30 in the sun. Excess $0.0160 - 0.0083 = 0.0077$.
3. *The gains must be recomputed.* Sun and shade now sit at different levels, so wheat or maize at one level is a single cell. The largest gain is no longer that of sun (0.0036) but that of wheat at level 0.30: $\Delta = -0.10$, gain $0.5 \times 0.1^2 = 0.0050$. Update: forecast 0.20, excess 0.0027.
4. *Maize at 0.467*: $\Delta = +0.133$, gain 0.0018, excess 0.0009. Sunlit maize still has its forecast 0.30, which is correct.
5. With $\varepsilon = 0.001$ the algorithm stops here, after three rounds; the bound allows 16. A smaller $\varepsilon$ admits one more, wheat at 0.467 with $\Delta = -0.067$ and gain 0.0009. The four gains add up to 0.016: the whole excess, and $f = p^\ast$.

That the end is $p^\ast$ is luck of this example: the level sets happened to separate the cells. In general an excess remains.

## 8. Where this stands among the tools

Recalibration within disjoint groups (one map per group) needs no new algorithm, and partial pooling (Week 1.10) is its small-sample form. Multicalibration is for *overlapping* groups, where separate maps would contradict each other. It repairs what the group labels explain. If the cause is known, such as a band-depth error that grows with view angle, modelling it uses one parameter where multicalibration uses a shift for each level of each group; the pattern of updates is a hint at the cause. Neither replaces the other when the cause is unknown.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| C1, independent cases | Neighbouring plots share errors (positive correlation): the simulated null distribution is too narrow and the tests reject too often (Week 2.2) |
| C2, forecasts not fitted to the test cases | Typically p-values are too large and MCB too small: calibration looks better than it is |
| Monotone reliability function | CORP smooths a real dip away |
| M2, exact $\mu_S$, $\Delta_S$ | Overfitting, worst in small sets (section 5) |
| The needed group is in $\mathcal G$ | No promise for it, nor for intersections left out |
| Calibration cases from the population of use | The repairs are right for the old mix; a shift *within* groups breaks them |
| L1, loss depends on $Y$ only | If the cost of a wrong answer varies with the case, decision regions must be weighted by it |
| Exact outcomes | An error of the reference that differs between groups is learned as miscalibration (Week 2.14) |

## 10. Common misconceptions

1. *"The test did not reject, so the forecaster is calibrated."* It was not shown to be wrong, by a test with some power against some errors. Groups were not among them unless they were tested.
2. *"Multicalibration is fairness at the expense of accuracy."* On the population each repair lowers the Brier score. On a small sample both can suffer.
3. *"Convergence is proven, so the result is calibrated."* On the calibration sample.
4. *"More groups are safer."* Every added group is a further promise, and the smallest are the ones that overfit.
5. *"MCB greater than zero means miscalibrated."* It is non-negative by construction.
6. *"A decision needs calibrated probabilities."* For an honest cost it needs them right on average over each region where the action is the same.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Resampling test | $P(\hat p \le \alpha) \le \alpha$ for any statistic | C1, C2 |
| Binned test | $\mathbb E Q = B$; power from $\chi^2_B(\lambda)$, $\lambda = n\sum_b w_b\Delta_b^2/v_b$ | enough variance per bin |
| CORP | $\bar S = \mathrm{MCB} - \mathrm{DSC} + \mathrm{UNC}$, $\mathrm{MCB}, \mathrm{DSC} \ge 0$ | proper score |
| Multicalibration | drop $\ge \mu_S\Delta_S^2$; $T \le \mathbb E(f_0 - p^\ast)^2/\varepsilon$; $\mathrm{err}(g) \le \sqrt{m\varepsilon/\mu_g}$ | M1, M2 |
| One noisy update | expected gain $\mu_S(\Delta_S^2 - s_S^2/n_S)$ | $S$ fixed in advance, no clipping |
| Decision calibration | $\mathbb E[(Y - f)\mathbb 1\{\delta(f) = a\}] = 0$ gives honest cost and no profitable relabelling | L1 |

- Multicalibration and its algorithm: Hébert-Johnson et al. (arXiv:1711.08513). The potential argument in squared error, and sample versions: Roth, *Uncertain: Modern Topics in Uncertainty Estimation*. The definition and constants above are this week's own and differ from both.
- Decision calibration: Zhao et al. (arXiv:2107.05719). Stable reliability diagrams and the CORP decomposition: Dimitriadis, Gneiting & Jordan (PNAS 2021).
- Consistency resampling: Bröcker & Smith, Weather and Forecasting 22 (2007). Binned $\chi^2$ tests of calibration go back to Hosmer & Lemeshow; see their *Applied Logistic Regression*, chapter on assessing fit.
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder. All lab numbers are for a synthetic population.
