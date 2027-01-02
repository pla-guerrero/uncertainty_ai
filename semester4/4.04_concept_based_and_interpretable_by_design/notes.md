# Week 4.4 — Concept-based and interpretable-by-design models

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf a = a(\mathbf x) \in \mathbb R^m$ activations of one layer; $h$ the rest of the network, so that the output (a logit, or a difference of logits) is $h(a(\mathbf x))$; $\mathbf v$ concept activation vector; $\mathcal P, \mathcal N$ sets of concept and random examples; $S(\mathbf x)$ directional derivative; $T$ TCAV score; $R$ number of repeated runs; $\mathbf c$ true concepts, $\hat{\mathbf c} = g(\mathbf x)$ predicted concepts, $f$ the head; $P$ covariance of the concept errors $\mathbf c - \hat{\mathbf c}$. $R^2$ is squared correlation or explained variance, never a number of runs.

## 1. The problem

Attributions (*Attribution for deep networks*) speak about pixels and bands. A user thinks in concepts: rows, shade, chlorophyll. There are two ways to close the gap. **Post hoc**: take a trained network and ask how its output responds to a concept (sections 2–5). **By design**: build the model so that it must pass through named quantities (sections 6–10). Both attach a word to a number. The week's question is when the word is earned. All lab numbers come from synthetic tiles and a teaching canopy model; they illustrate the results and do not transfer to other networks.

## 2. Result 1: the TCAV directional derivative

**Setting.** Collect activations of examples that show the concept and of random examples, and train a linear classifier between them. The **concept activation vector (CAV)** $\mathbf v$ is the unit normal of its decision boundary, pointing to the concept side.

**Assumption.** **V1** $h$ is differentiable at $a(\mathbf x)$.

**Claim.** The sensitivity of the output to a small step of the activations along $\mathbf v$ is
$$S(\mathbf x) = \lim_{\epsilon \to 0}\frac{h(a(\mathbf x) + \epsilon\mathbf v) - h(a(\mathbf x))}{\epsilon} = \nabla h(a(\mathbf x))^\top\mathbf v .$$

*Derivation.* Put $q(\epsilon) = h(a(\mathbf x) + \epsilon\mathbf v)$. The limit is $q'(0)$, and the chain rule gives $q'(0) = \sum_j\partial_jh(a(\mathbf x))\,v_j$. $\qquad\blacksquare$

The **TCAV score** for a class with examples $\mathcal X_k$ is the fraction with positive sensitivity,
$$T = \frac{\lvert\{\mathbf x \in \mathcal X_k : S(\mathbf x) > 0\}\rvert}{\lvert\mathcal X_k\rvert} .$$
It does not depend on the length of $\mathbf v$, and it discards the size of $S$.

**Consequence: saturation.** If $h$ is linear, $h = \mathbf w^\top\mathbf a + b$, then $S = \mathbf w^\top\mathbf v$ is the same for every $\mathbf x$, and $T$ is 0 or 1 for *every* direction that is not exactly orthogonal to $\mathbf w$. The closer the head is to linear on $\mathcal X_k$, the less the score can distinguish a strong concept from a weak or a meaningless one. In the lab's network, scores of random "concepts" are exactly 0 or 1 in 88 % of the runs.

## 3. Result 2: a separating direction is not the concept's direction

Model the two sets with means $\boldsymbol\mu_{\mathcal P}, \boldsymbol\mu_{\mathcal N}$ and common covariance $\Sigma$ (invertible); $\boldsymbol\Delta = \boldsymbol\mu_{\mathcal P} - \boldsymbol\mu_{\mathcal N}$ is the mean displacement of the activations when the concept is present. Linear discriminant analysis, the optimal classifier for two normal populations, has the normal $\mathbf w_\text{F} \propto \Sigma^{-1}\boldsymbol\Delta$. Call it the **filter**, and $\mathbf w_\text{P} \propto \boldsymbol\Delta$ the **pattern**.

**Claim.** (a) Let $\mathbf a' = M\mathbf a$ with $M$ invertible and $h'(\mathbf a') = h(M^{-1}\mathbf a')$: the same network in other units. Then $\nabla h'^\top\boldsymbol\Delta' = \nabla h^\top\boldsymbol\Delta$, whereas $\nabla h'^\top\Sigma'^{-1}\boldsymbol\Delta' = \nabla h^\top(M^\top M)^{-1}\Sigma^{-1}\boldsymbol\Delta$, whose sign can differ from that of $\nabla h^\top\Sigma^{-1}\boldsymbol\Delta$. (b) The filter can have either sign of sensitivity when the concept has none.

*Derivation.* (a) $\nabla h' = M^{-\top}\nabla h$, $\boldsymbol\Delta' = M\boldsymbol\Delta$, $\Sigma' = M\Sigma M^\top$. The first product is $\nabla h^\top M^{-1}M\boldsymbol\Delta$. In the second, $\Sigma'^{-1}\boldsymbol\Delta' = M^{-\top}\Sigma^{-1}\boldsymbol\Delta$, and $M^{-1}M^{-\top} = (M^\top M)^{-1}$. (b) Two activations: $a_1 = \delta c + n + e_1$, $a_2 = n + e_2$, with concept indicator $c$, a **distractor** $n$ of variance 1 and noise of variance $0.25$ each. Then $\boldsymbol\Delta = (\delta, 0)$, $\Sigma = \begin{pmatrix}1.25 & 1\\1 & 1.25\end{pmatrix}$ and $\mathbf w_\text{F} \propto (1.25, -1)$, normalised $(0.781, -0.625)$. A head that reads only $a_2$ has $S_\text{F} = -0.625$ for every input: $T = 0$, "the concept always lowers the output". Changing $c$ does not change $a_2$ at all. With the head $-a_2$ the sign is reversed. $\qquad\blacksquare$

A gradient is a covector and a displacement is a vector; their product is a number independent of coordinates. The normal of a boundary is a second covector, and pairing two covectors needs a metric. TCAV with a classifier normal silently uses the Euclidean metric of the activations.

**In the lab.** Concept `dry`: switching it on in the generator changes the row-crop logit by $-3.3$. The filter score is 1.00 (always raises), from the closed form and from logistic regression in Captum alike. The pattern score is 0.24, right for most sets. This is one network; the sign error is possible, not inevitable. For interpretation use $\boldsymbol\Delta$; for detecting the concept use the filter. The distinction is due to Haufe et al. in neuroimaging, and Pahde et al. transfer it to concept vectors.

> **Why?** A colleague argues: "the classifier separates dry tiles with 95 % hit rate, so its normal must be the dry direction". Where does the argument fail?

## 4. The usual significance test

A classifier returns a normal for any two sets, also for meaningless ones. Kim et al. therefore repeat the training (typically 500 runs) with the concept set against many random sets, and apply a two-sided $t$-test of the scores against 0.5, with a Bonferroni correction.

**Claim (why 0.5).** Let $\mathcal P$ and $\mathcal N$ be drawn from the same population with equal size, let the classifier's normal change sign when the two sets are exchanged, and let $S \ne 0$ with probability one. Then $\mathbb E[T] = 0.5$, the expectation being over **both** sets.

*Derivation.* Exchanging the sets maps $S \to -S$, hence $T \to 1 - T$. Both orders are equally probable, so $\mathbb E[T] = \mathbb E[1 - T]$. $\qquad\blacksquare$

The symmetry needs the concept set to be random too. For a *fixed* $\mathcal P$, $\mathbb E[T \mid \mathcal P]$ is in general not 0.5, even if $\mathcal P$ was drawn at random and means nothing.

## 5. Result 3: repeated runs are not independent

Runs $r = 1, \dots, R$ share the concept set, the class examples and the network; only the random set changes. Write $T_r = 0.5 + A + \varepsilon_r$ with $A = \mathbb E[T_r \mid \mathcal P] - 0.5$ common to all runs.

**Assumptions.** **S1** Under the null hypothesis "the concept set is a random set", $A \sim \mathcal N(0, \sigma_A^2)$. **S2** $\varepsilon_r \sim \mathcal N(0, \sigma_\varepsilon^2)$, independent of each other and of $A$. Let $\rho = \sigma_A^2/(\sigma_A^2 + \sigma_\varepsilon^2)$, the correlation of two runs.

**Claim.** The one-sample statistic $t = \sqrt R\,(\bar T - 0.5)/s$ is distributed as $\sqrt\kappa\,t_{R-1}$ with
$$\kappa = 1 + \frac{R\rho}{1 - \rho}, \qquad\text{so that}\qquad P(\text{reject}) = 2P\big(t_{R-1} > t_{R-1,\,0.975}/\sqrt\kappa\big) \to 1 \quad (R \to \infty,\ \rho > 0).$$

*Derivation.* $\bar T - 0.5 = A + \bar\varepsilon \sim \mathcal N(0, \sigma_A^2 + \sigma_\varepsilon^2/R)$. The common term cancels in $T_r - \bar T = \varepsilon_r - \bar\varepsilon$, so $s^2 \sim \sigma_\varepsilon^2\chi^2_{R-1}/(R - 1)$, independent of $\bar\varepsilon$ (normal sample) and of $A$. Hence $t = \sqrt{R(\sigma_A^2 + \sigma_\varepsilon^2/R)/\sigma_\varepsilon^2}$ times a $t_{R-1}$ variable, and $R\sigma_A^2/\sigma_\varepsilon^2 = R\rho/(1 - \rho)$. $\qquad\blacksquare$

| $\rho$ | $R$ | $\kappa$ | Rejection of a true null at nominal 5 % |
|---|---|---|---|
| 0.01 | 500 | 6.1 | 42 % |
| 0.1 | 500 | 56.6 | 79 % |
| 0.4 | 20 | 14.3 | 59 % |
| 0.4 | 500 | 334 | 91 % |

This is Week 1.3 again: a standard error computed as if dependent observations were independent is too small. It is also Week 1.4 in another form: a p-value is valid for the null hypothesis whose randomness it uses. The $t$-test's randomness is the choice of counter-sets, so it tests "$\mathbb E[T \mid \mathcal P, \mathcal X_k, h] = 0.5$", a statement about this particular example set. More runs are computations, not data. (The random sets may also overlap if the pool is small, which adds further dependence.) In the lab $\rho = 0.40$, and 66 % of meaningless concepts are "significant" with $R = 20$, against a prediction of 59 %; S1 and S2 are crude for scores that are mostly 0 or 1.

**A test with the right reference.** Let $s_C$ be any statistic of the concept set and $s_1, \dots, s_B$ the same statistic, computed by the same procedure, for $B$ random sets of the same size.

**Claim.** If under the null hypothesis $s_C, s_1, \dots, s_B$ are exchangeable, then $p = (1 + \#\{b : s_b \ge s_C\})/(B + 1)$ satisfies $P(p \le \alpha) \le \alpha$.

*Derivation.* Rank the $B + 1$ values in descending order, ties resolved at random. By exchangeability the rank of $s_C$ is uniform on $1, \dots, B + 1$. $p$ is at least this rank divided by $B + 1$ (ties count against $s_C$), so $P(p \le \alpha) \le \lfloor\alpha(B + 1)\rfloor/(B + 1) \le \alpha$. $\qquad\blacksquare$

The sets share the network and the class examples; conditional on these they are independent draws, which is all the claim needs.

**In the lab** the test is valid, and with $\lvert\bar T - 0.5\rvert$ as the statistic it is useless: 9 % of random sets reach the maximum of 0.5, so $p \ge 0.09$ whatever the concept. With the **magnitude** $\bar M = \frac1n\sum_i\nabla h(\mathbf a_i)^\top\hat{\boldsymbol\Delta}$, in logit units, the defining concept has $p = 0.003$.

**What a small p-value establishes, and what not.** It establishes that this example set differs from random sets in a way the head's gradient responds to. It does not establish (1) that the *named* property is responsible: whatever the concept examples have in common counts, such as the same field, flight or sun angle; (2) that the effect is large, or has the sign the filter reports (section 3); (3) that the network needs the concept: the test never changes the concept in an input; (4) anything about another layer, another trained network, or inputs outside $\mathcal X_k$.

Nor does a large p-value establish absence. In the lab `dry` and `shade` change the logit by $-3.3$ and $-2.1$ on average and have $p = 0.14$ and $0.94$. Where the concept can be changed in the scene, do that and report the change.

## 6. Concept bottleneck models

$\hat{\mathbf c} = g(\mathbf x)$, $\hat y = f(\hat{\mathbf c})$, trained on triples $(\mathbf x, \mathbf c, y)$. Koh et al. distinguish:

| Training | Concept network | Head |
|---|---|---|
| Independent | $\min_g L_C(g(\mathbf x), \mathbf c)$ | $\min_f L_Y(f(\mathbf c), y)$: fitted on **true** concepts |
| Sequential | the same $g$ | $\min_f L_Y(f(g(\mathbf x)), y)$: fitted on **predicted** concepts |
| Joint | $\min_{f, g}\,L_Y(f(g(\mathbf x)), y) + \lambda L_C(g(\mathbf x), \mathbf c)$ | together |

$\lambda \to \infty$ approaches the sequential model, $\lambda = 0$ is a standard network with a narrow layer. The promise is that the output can be read and corrected through the concepts. It rests on $\hat c_j$ meaning $c_j$.

**Leakage**: $\hat{\mathbf c}$ carries information about $y$ that $\mathbf c$ does not, that is, $y \not\perp \hat{\mathbf c} \mid \mathbf c$.

## 7. Result 4: joint training buys leakage at a small price

**Assumptions.** **J1** One concept $c$ and one variable $z$ outside the concept list, independent, standard normal, both visible in $\mathbf x$. **J2** $y = \beta c + \gamma z$ with $\beta, \gamma > 0$; $G^2 = \beta^2 + \gamma^2$, $\tan\varphi = \gamma/\beta$. **J3** Linear $\hat c = s(\cos\theta\,c + \sin\theta\,z)$, linear head, squared losses, infinite data.

**Claim.** The joint optimum is
$$\tan2\theta = \frac{G^2\sin2\varphi}{G^2\cos2\varphi + \lambda}, \qquad R^2(\hat c, c) = \cos^2\theta, \qquad R^2(\hat y, y) = \cos^2(\varphi - \theta) .$$

*Derivation.* For fixed $\theta$ the head's slope is free, so the product of $s$ and the slope can be optimised separately from $s$. The label loss is the residual of projecting the vector $(\beta, \gamma)$ on the unit vector at angle $\theta$: $G^2\sin^2(\theta - \varphi)$. The concept loss $\lambda(s^2 - 2s\cos\theta + 1)$ is smallest at $s = \cos\theta$: $\lambda\sin^2\theta$. Using $\sin^2u = (1 - \cos2u)/2$, the sum is $\tfrac12(G^2 + \lambda) - \tfrac12\big[G^2\cos(2\theta - 2\varphi) + \lambda\cos2\theta\big]$. The bracket is the component, along direction $2\theta$, of the sum of a vector of length $G^2$ at angle $2\varphi$ and one of length $\lambda$ at angle 0. It is largest when $2\theta$ points along that sum. $\qquad\blacksquare$

For large $\lambda$, $\theta \approx \beta\gamma/\lambda$: leakage decreases as $1/\lambda$ and does not vanish at any finite $\lambda$. With $\beta = \gamma = 1$ the honest ceiling is $R^2(y, c) = 0.5$. For $\lambda = 2$, $\theta = 22.5°$, and concept and label both have $R^2 = 0.854$. For $\lambda = 10$, $\theta = 5.65°$: a concept with $R^2 = 0.990$, which any report would call solved, raises the explained variance of the label by a fifth over the ceiling.

## 8. Result 5: concepts leak without being asked to

**Assumptions.** **Q1** $c$, $y$, $\mathbf x$ jointly normal, $c$ and $y$ standardised with correlation $\rho_{cy}$. **Q2** Staged training has reached $\hat c = \mathbb E[c \mid \mathbf x]$; $R_c^2 = \mathbb V[\hat c] \in (0, 1]$.

**Claim.** (a) If $y$ is a linear function of $\mathbf x$, then $R^2(y, \hat c) = \rho_{cy}^2/R_c^2$, and $\mathrm{Cov}(y, \hat c \mid c) = \rho_{cy}(1 - R_c^2)$. (b) If $y \perp \mathbf x \mid c$, then $R^2(y, \hat c) = \rho_{cy}^2R_c^2$, and $\mathrm{Cov}(y, \hat c \mid c) = 0$.

*Derivation.* $c - \hat c$ is uncorrelated with every function of $\mathbf x$, so $\mathrm{Cov}(\hat c, c) = \mathbb V[\hat c] = R_c^2$. (a) $y$ is a function of $\mathbf x$: $\mathrm{Cov}(y, \hat c) = \mathrm{Cov}(y, c) = \rho_{cy}$. (b) $\mathrm{Cov}(y, \hat c) = \mathbb E\big[\hat c\,\mathbb E[y \mid c, \mathbf x]\big] = \rho_{cy}\mathbb E[\hat cc] = \rho_{cy}R_c^2$. Divide the squares by $\mathbb V[\hat c] = R_c^2$. The conditional covariance is $\mathrm{Cov}(y, \hat c) - \mathrm{Cov}(y, c)\,\mathrm{Cov}(c, \hat c)$: $\rho_{cy} - \rho_{cy}R_c^2$ in (a), 0 in (b). $\qquad\blacksquare$

In (a), a *worse* concept predicts the label *better* than the true concept: with $\rho_{cy} = 0.6$ and $R_c^2 = 0.5$, 0.72 against 0.36. The spectrum does not show $c$ well, shows things correlated with it, and the estimate is made of those. No label was used. The same happens by quantisation: a soft probability of "shaded" reveals how deep the shade is. If $s$ is standard normal, the concept is $c = \mathbb 1[s > 0]$, and $y = s$, the true concept explains $2/\pi = 64\,\%$ of $y$ and a probability that increases strictly with $s$ determines it.

## 9. A leakage test and its control

Section 8 gives the criterion: condition on the true concepts. Regress $y$ and $\hat{\mathbf c}$ on $\mathbf c$, and ask whether the residuals of $\hat{\mathbf c}$ predict the residual of $y$ on new data. The null distribution comes from permuting the residual rows. This detects linear leakage; a silent test does not exclude other forms. Comparing accuracies is not enough: $R^2(y, \hat{\mathbf c}) > R^2(y, \mathbf c)$ proves leakage, but the opposite proves nothing, because imperfect concepts lose accuracy for an honest reason (case b).

The test needs a **control** in which $y$ depends on the concepts alone. Otherwise a positive result may come from the test: if $y$ depends on $\mathbf c$ nonlinearly and the regression on $\mathbf c$ is linear, the residual of $y$ still contains $\mathbf c$.

**In the lab** (five canopy concepts, a hidden brown-leaf fraction), mean over three seeds:

| World | Model | $R^2$ label | Increment | Largest $p$ |
|---|---|---|---|---|
| incomplete (ceiling 0.72) | staged | 0.63 | 0.040 | 0.005 |
| | joint, $\lambda = 1$ | 0.68 | 0.17 | 0.005 |
| | joint, $\lambda = 0.1$ | 0.66 | 0.17 | 0.005 |
| control (ceiling 0.96) | all | 0.75–0.76 | below 0.001 | smallest $p$: 0.09 |

No model exceeds the ceiling in the incomplete world, and all leak.

> **Why?** A user proposes to stop leakage by rounding the land-cover concepts to 0 or 1. What does this remove, and what remains?

## 10. Result 6: how a correction should propagate

An expert supplies the true $\mathbf c_S$; $O$ denotes the other concepts.

**Assumptions.** **P1** $\hat{\mathbf c} = \mathbb E[\mathbf c \mid \mathbf x]$ with $\mathbf c - \hat{\mathbf c} \sim \mathcal N(0, P)$ independent of $\mathbf x$, $P_{SS}$ invertible. **P2** $y = \boldsymbol\beta^\top\mathbf c + \varepsilon$ with $\varepsilon$ independent of $(\mathbf x, \mathbf c)$ and variance $\sigma^2$. **P3** The head uses $\boldsymbol\beta$.

**Claim.** The best update is $\hat{\mathbf c}_O' = \hat{\mathbf c}_O + P_{OS}P_{SS}^{-1}(\mathbf c_S - \hat{\mathbf c}_S)$. The mean squared errors of the label are

| Intervention | MSE $- \sigma^2$ |
|---|---|
| none | $\boldsymbol\beta^\top P\boldsymbol\beta$ |
| naive: set $\mathbf c_S$, leave $\hat{\mathbf c}_O$ | $\boldsymbol\beta_O^\top P_{OO}\boldsymbol\beta_O$ |
| propagated | $\boldsymbol\beta_O^\top(P_{OO} - P_{OS}P_{SS}^{-1}P_{SO})\boldsymbol\beta_O$ |

The propagated error is never larger than either of the others. The naive error can exceed that of doing nothing. For one concept, $S = \{1\}$, propagation gains exactly $(P\boldsymbol\beta)_1^2/P_{11}$ over no intervention.

*Derivation.* Given $\mathbf x$, $\mathbf c \sim \mathcal N(\hat{\mathbf c}, P)$; the update is the conditional mean of a normal vector, and $P_{OO} - P_{OS}P_{SS}^{-1}P_{SO}$ its conditional covariance. The label error is $\varepsilon$ plus $\boldsymbol\beta^\top$ times the remaining concept error, which gives the table. $\boldsymbol\beta^\top\hat{\mathbf c}'$ is the conditional expectation of $y$ given $(\mathbf x, \mathbf c_S)$, which minimises the MSE over all functions of these; the other two predictions are such functions. For the gain: by the law of total variance it is the variance of $\mathbb E[\boldsymbol\beta^\top\mathbf e \mid e_1] = e_1(P\boldsymbol\beta)_1/P_{11}$ with $\mathbf e = \mathbf c - \hat{\mathbf c}$. Example for the naive case: $\boldsymbol\beta = (1, -1)$, $P = \begin{pmatrix}1 & 0.9\\0.9 & 1\end{pmatrix}$: 0.2 without intervention, 1 naive, 0.19 propagated. $\qquad\blacksquare$

- **$P$ is the covariance of the errors, not of the concepts.** The correlation of NDVI and NDRE over the landscape is already used in $\hat{\mathbf c}$; what matters now is whether their *errors* are related, here through the shared NIR band and its noise.
- **Conditioning, not acting.** The expert reports a value. Making the canopy wetter is a different operation and needs a causal model (*Causal and counterfactual explanation*).
- **P3 fails for a leaking model.** Its head expects $\hat c_j$ with its extra content, and a true value is then a wrong input.

**In the lab**, label RMSE from 0 to 5 corrected concepts (naive): independent head, incomplete world, 0.90 to 0.79; joint with $\lambda = 0.1$, 0.87 to 1.09. In the control world 0.72 to 0.30 and 0.74 to 0.57: no leakage there, but a weak concept loss lets the channels hold recoded mixtures of concepts. Correcting NDVI alone raises the error of the independent model from 0.715 to 0.734; propagation returns it to 0.715.

## 11. Worked example: the FLD as a bottleneck

The retrieval is interpretable by design. Its intermediate quantities, band depth $d$, fluorescence $F$ and reflectance $r = \pi(L_\text{out} - F)/E_\text{out}$, have definitions and units outside the model and can be measured separately. The head is an equation, not a fit, so its coefficients do not adapt to errors. The results of this week apply to it.

1. **Naive intervention.** Both radiances carry 0.5 % with correlation 0.95. $u(F) = 0.005\sqrt{A^2 + B^2 - 2(0.95)AB} = 0.164$. Replace $L_\text{in}$ by its true value and leave $L_\text{out}$: $u(F) = 0.005B = 0.514$, three times worse. Updating $L_\text{out}$ with the conditional mean: $0.514\sqrt{1 - 0.95^2} = 0.161$. With correlation 1 the three numbers are 0.0075, 0.514 and 0. Improving the calibration of one camera alone, when the errors of both are common, is this intervention.
2. **Propagating through the equations.** A reference panel shows that $d$ was 1 % too high (0.404 against 0.400, at $r = 0.40$). $F$ was wrong by $-1.03$ (linearised $-1.02$) and $r$ was 0.4027. Correcting $d$ in the report and leaving $F$ and $r$ is the naive intervention; here propagation is a recomputation.
3. **A name is not a guarantee.** If the reflectance is higher by $\Delta r$ in the absorption band than in the continuum band, the output is $F + \Delta r\,E_\text{in}/(\pi(1 - d))$ (Week 1.7). $\Delta r = 0.001$ adds 0.255, or 17 % of $F$. The channel called "fluorescence" carries reflectance slope, which depends on canopy structure. This is the physical form of leakage: an $\hat F$ that predicts a structural trait, given the true $F$, need not do so through physiology. The test of section 9 applies, with a non-fluorescent target as a case where the truth is known.

**The argument for such models** (Rudin): a post hoc explanation of a black box is a second model that cannot agree with the first everywhere, otherwise it would be the first; and for structured features, many different models often reach nearly the same accuracy, so that an interpretable one among them may cost little. The second statement is an empirical expectation for a given problem. It is checked by fitting both.

## 12. Prototype networks

ProtoPNet (Chen et al.) computes a grid of patch vectors $\mathbf z_p(\mathbf x)$, scores each prototype $\mathbf p_j$ by $\max_p\varphi(\lVert\mathbf z_p - \mathbf p_j\rVert^2)$ with $\varphi(t) = \log\frac{t + 1}{t + \epsilon}$, and adds the scores with weights $W_{kj}$. Training pulls patches of a class to its prototypes. Each prototype is then **projected**: replaced by the nearest training patch of its class, so that it can be shown.

**Claim.** Let $\Lambda$ be the largest absolute slope of $\varphi(u^2)$ with respect to $u \ge 0$. If projection moves $\mathbf p_j$ by $\eta_j$, no logit changes by more than $\Lambda\sum_j\lvert W_{kj}\rvert\eta_j$.

*Derivation.* By the triangle inequality every distance $\lVert\mathbf z_p - \mathbf p_j\rVert$ changes by at most $\eta_j$, hence so does their minimum over $p$. $\varphi$ decreases, so the maximum score belongs to the minimum distance and changes by at most $\Lambda\eta_j$. Sum with the weights. $\qquad\blacksquare$

For $\epsilon = 0.1$, $\Lambda = 2.62$. In the lab one prototype moved by 0.83, the largest logit change was 1.23 against a bound of 2.19, and the accuracy stayed at 1.000. The sum of scores is exact; "looks like" is distance in a learned embedding, and what the two patches share is supplied by the reader. Hoffmann et al. show cases where that similarity and human similarity diverge.

## 13. What breaks, misconceptions, summary

| Assumption | If it fails |
|---|---|
| S1, S2, normal scores | $\kappa$ is approximate; the rejection of true nulls remains |
| Exchangeable reference | Concept tiles from one flight against a pool from many: the flight is tested |
| J1, hidden variable visible in $\mathbf x$ | Nothing to leak |
| Q2, $\hat c$ is the conditional mean | Regularisation and finite data add other errors, possibly related to $y$ |
| P1, P2 | If the errors are related to what $y$ uses beyond $\mathbf c$, propagation need not help |

**Misconceptions.** *"500 runs make the test strong."* They make it certain about this example set. *"The concept accuracy is 99 %, so the bottleneck is honest."* Section 7. *"Independent training cannot leak."* The concept network leaks (section 8); only the head, fitted on true concepts, was not trained to exploit it. *"Correcting a concept can only help."* Section 10.

| Result | Statement | Needs |
|---|---|---|
| Directional derivative | $S = \nabla h^\top\mathbf v$; $T$ = fraction positive | V1 |
| Filter and pattern | $\nabla h^\top\boldsymbol\Delta$ is invariant to units, $\nabla h^\top\Sigma^{-1}\boldsymbol\Delta$ is not | $\Sigma$ invertible |
| Naive test | $t \sim \sqrt\kappa\,t_{R-1}$, $\kappa = 1 + R\rho/(1 - \rho)$ | S1, S2 |
| Rank test | $P(p \le \alpha) \le \alpha$ | exchangeability |
| Joint leakage | $\tan2\theta = G^2\sin2\varphi/(G^2\cos2\varphi + \lambda)$ | J1–J3 |
| Staged leakage | $\mathrm{Cov}(y, \hat c \mid c) = \rho_{cy}(1 - R_c^2)$ or 0 | Q1, Q2 |
| Propagation | $\hat{\mathbf c}_O + P_{OS}P_{SS}^{-1}(\mathbf c_S - \hat{\mathbf c}_S)$ | P1–P3 |

- TCAV: Kim et al. (arXiv:1711.11279). Bottlenecks: Koh et al. (arXiv:2007.04612). Interpretable models: Rudin (arXiv:1811.10154).
- Filter and pattern: Haufe et al., NeuroImage 87 (2014); Pahde et al. (arXiv:2202.03482).
- Leakage: Mahinpei et al. (arXiv:2106.13314); Margeloiu et al. (arXiv:2105.04289). Prototypes: Chen et al. (arXiv:1806.10574); Hoffmann et al. (arXiv:2105.02968).
- The derivations of sections 5 and 7–10 are written for this course. Numbers: `tests/` in this folder.
