# Solutions — Week 4.4

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The hit rate says that the projection on the normal separates the two sets. Many directions do that, and the best one is chosen for separation: it adds weight on activations that help to subtract variation which has nothing to do with dryness. Such weights are useful in the classifier and have no meaning as "what changes when a tile becomes dry". In the two-activation example the normal has the component $-0.625$ on an activation that the concept never moves. The direction in which the activations move is $\boldsymbol\Delta$, and it can be computed without any classifier.

**Section 9.** Rounding removes what the soft value says beyond the decision, for example how deep the shade is. What remains: (1) the *errors* of the rounded concept. If tiles with much brown leaf are misclassified as shaded more often, then, given the true label, the prediction still tells something about brown leaf. (2) Combinations of several rounded concepts. (3) The continuous concepts (the indices), which are passed on as they are. Rounding also discards honest information: a probability of 0.5 is a statement of uncertainty that the head could use. Whether the trade is worth it is decided by the leakage test and the label error together.

---

## P1

(a) $t = (0.58 - 0.5)/(0.08/\sqrt{20}) = 4.47$; $p = 2.6 \times 10^{-4}$ with 19 degrees of freedom.

(b) $\kappa = 1 + 20 \times 0.4/0.6 = 14.3$.

(c) $4.47/\sqrt{14.3} = 1.18$, distributed as $t_{19}$; $p = 0.25$. The result is unremarkable for a random set.

(d) No: more runs determine the mean score of *this* set more precisely, and the question is whether another set of meaningless tiles could have given the same. The term $\sigma_A^2$ does not decrease with $R$.

## P2

(a) Collect activations $a(\mathbf x)$ of concept and random examples, train a linear classifier, and let $\mathbf v$ be the unit normal of its boundary on the concept side. With $q(\epsilon) = h(a(\mathbf x) + \epsilon\mathbf v)$, $S = q'(0) = \sum_j\partial_jh\,v_j = \nabla h(a(\mathbf x))^\top\mathbf v$ for $h$ differentiable at $a(\mathbf x)$. $T$ is the fraction of class examples with $S > 0$.

(b) Assumptions: both sets are drawn from the same population and have equal size; exchanging them reverses the normal; $S \ne 0$ almost surely. Then $T(\mathcal P, \mathcal N) = 1 - T(\mathcal N, \mathcal P)$, both orders have the same distribution, so $\mathbb E[T] = 1 - \mathbb E[T]$. For a fixed $\mathcal P$ the argument fails.

(c) $T_r = 0.5 + A + \varepsilon_r$, $A \sim \mathcal N(0, \sigma_A^2)$, $\varepsilon_r \sim \mathcal N(0, \sigma_\varepsilon^2)$ independent. $\mathbb V[\bar T] = \sigma_A^2 + \sigma_\varepsilon^2/R$; $s^2$ contains only the $\varepsilon_r$, so $(R - 1)s^2/\sigma_\varepsilon^2 \sim \chi^2_{R-1}$, independent of $\bar T$. Therefore $t = \sqrt R\,(\bar T - 0.5)/s$ equals $\sqrt{\mathbb V[\bar T]\,R/\sigma_\varepsilon^2}$ times a $t_{R-1}$ variable, and $\kappa = 1 + R\sigma_A^2/\sigma_\varepsilon^2 = 1 + R\rho/(1 - \rho)$.

(d) Compute the same statistic, with the same procedure, for $B$ random sets of the same size in the role of the concept; $p = (1 + \#\{s_b \ge s_C\})/(B + 1)$. Use a statistic that does not saturate. A rejection does not establish, for example, that the named property (and not another shared one) is responsible, that the effect is large, that the network needs the concept, or that the result holds for another layer or training run.

## P3

(a) Filter: $(1, \eta) \cdot (1.25, -1) = 1.25 - \eta$, positive for $\eta < 1.25$. Pattern: $(1, \eta) \cdot (1, 0) = 1$, always positive. They disagree for $\eta > 1.25$: the filter score is 0, the pattern score 1.

(b) Switching the concept on changes $a_1$ by $\delta$ and $a_2$ by nothing, so $h$ changes by $\delta > 0$. The pattern is right.

(c) The filter's. Under $\mathbf a' = M\mathbf a$ the pattern's product with the gradient is unchanged, while the filter's becomes $\nabla h^\top(M^\top M)^{-1}\Sigma^{-1}\boldsymbol\Delta$. Here both activations are divided by their standard deviations. Their within-set variances are equal; over the pooled sets $a_1$ also varies with the concept, so the two factors differ and the threshold of (a) moves.

## P4

(a) $G^2 = 5$, $G^2\sin2\varphi = 2\beta\gamma = 4$, $G^2\cos2\varphi = \beta^2 - \gamma^2 = 3$. $\tan2\theta = 4/(3 + 5) = 0.5$, $\theta = 13.3°$. Concept $\cos^2\theta = 0.947$; $\varphi = 26.6°$, label $\cos^2(\varphi - \theta) = 0.947$ (the two are equal because $\lambda = G^2$). The honest ceiling is $\beta^2/G^2 = 0.8$.

(b) $2\varphi = 180°$: the vectors have lengths $G^2 = \gamma^2$ and $\lambda$ in opposite directions. The sum points along 0 if $\lambda > \gamma^2$ and along 180° if $\lambda < \gamma^2$, so $\theta = 0$ or $\theta = 90°$, with a jump at $\lambda = \gamma^2$ (there every angle is equally good). For small $\lambda$ the channel named $c$ contains nothing but $z$.

(c) Train the same bottleneck with concepts that are known to be irrelevant for the label, for example the concept labels shuffled between examples or pure noise. An honest bottleneck then predicts no better than the mean. If the label is predicted, the channels transport something else. Mahinpei et al. use irrelevant concepts in this spirit.

## P5

(a) Without: $0.04 + 0.05 - 2 \times 0.03 = 0.03$. Concept 1 corrected: $P_{22} = 0.05$. Concept 2 corrected: $P_{11} = 0.04$. Both naive corrections make the result worse.

(b) Concept 1: $0.05 - 0.03^2/0.04 = 0.0275$. Concept 2: $0.04 - 0.03^2/0.05 = 0.022$. Ask for concept 2. Check with the gain formula: $(P\boldsymbol\beta)_2^2/P_{22} = (0.03 - 0.05)^2/0.05 = 0.008 = 0.03 - 0.022$.

(c) $\boldsymbol\beta^\top P\boldsymbol\beta = \beta_1^2P_{11} + 2\beta_1\sum_{j \ne 1}\beta_jP_{1j} + \boldsymbol\beta_O^\top P_{OO}\boldsymbol\beta_O$. The naive error is the last term. It exceeds the whole exactly when the first two add to a negative number.

## P6

(a) Without: $0.005\sqrt{A^2 + B^2 - 2(0.9)AB} = 0.232$. Naive: $0.005B = 0.514$. Propagated: $0.514\sqrt{1 - 0.81} = 0.224$. The common error cancels in the difference, and correcting one radiance removes the cancellation. With propagation the gain is small, because $L_\text{in}$'s error says little about the part that does not cancel.

(b) $0.001 \times 480/(\pi \times 0.6) = 0.255$, or 17 % of 1.5. Reflectance slope near 760 nm varies with canopy structure, so $\hat F$ correlates with structure even if the emission does not. The user would read a reflectance effect as physiology.

(c) One design. Label: a structural trait (plant height, a reflectance slope measured with a spectrometer). True concept: an independent, better measurement of $F$ for the same plots. Regress trait and $\hat F$ on the true $F$; test whether the residual of $\hat F$ predicts the residual of the trait, with permutation of plots as the null. Control: non-fluorescent targets with different reflectance slopes, where the true $F$ is zero and any relation of $\hat F$ with the slope is leakage by construction. Simulated scenes with equal reflectance in both bands are the opposite control: the test has to be silent there.

---

## C1

Sixty tests. Holm (or Bonferroni) compares the smallest p-value with $0.05/60 = 8.3 \times 10^{-4}$. A rank test cannot go below $1/(B + 1)$, so $B + 1 \ge 1200$, $B \ge 1199$ random sets. The random sets can be shared by the 12 concepts within a layer if the sets have the same size; this makes the tests dependent, which Holm tolerates. Benjamini–Hochberg at $q = 0.05$ compares the $k$-th smallest with $0.05k/60$: if 10 of the 60 tests are clear, $p \le 0.0083$ suffices for them, which $B = 120$ sets allow (the smallest p-value is then 0.0083). It is cheaper when many effects exist, and it promises less: an expected fraction of false claims, not the absence of any. Sharing the random sets makes the p-values positively related; whether the condition for BH under dependence holds should then be stated as an assumption.

## C2

All 200 sensitivities are positive, so every resample of tiles gives 1.00. The interval describes the scatter from choosing class tiles, given one concept set, one counter-set, one layer and one network, and even for that source it is degenerate: 200 successes out of 200 are compatible with a true fraction of 0.982 (exact two-sided 95 % interval, Clopper–Pearson). It misses the choice of the concept set, which the lab shows to dominate, the counter-set, and the training run. Since a nearly linear head gives 0 or 1 for any direction, the value 1.00 is also weak evidence of anything.

## C3

$\hat F = (62.6155 - 0.404 \times 154.2887)/0.596 = 0.475$, an error of $-1.03$. The linear sensitivity at $r = 0.40$, $-254.6 \times 0.004 = -1.02$, is good to 1 %. The derived reflectance is $\pi(154.2887 - 0.475)/1200 = 0.4027$ instead of 0.4000: a change of 0.7 %, within the usual uncertainty of a reflectance measurement (an assumption: about 1 % or more). The fluorescence is wrong by 68 % while the reflectance looks normal. Inspecting the concepts of a bottleneck for plausibility can miss errors to which the output is much more sensitive than the concept.
