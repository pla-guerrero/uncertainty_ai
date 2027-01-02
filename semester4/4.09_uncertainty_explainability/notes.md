# Week 4.9 — Uncertainty and explainability together

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $k$ inputs; $v$ a game with $v(\emptyset) = 0$ and $v(N) = \Delta$; $z \in \{0,1\}^k$ the code of a coalition, $|z|$ its size, $\bar z = \mathbf 1 - z$ its complement; $\phi$ the Shapley values of $v$, $\hat\phi$ their estimate from $M$ coalitions; $P = I - \mathbf 1\mathbf 1^\top/k$, the projection that removes the mean; $h = \sum_{j=1}^{k-1}1/j$; $r(z) = v(z) - z^\top\phi$ the residual of a coalition (reflectance is called reflectance here); $J$ the gradient of an output as a row, $\Sigma$ the covariance of its inputs; $s_i$ the share of input $i$ in a variance; $\mathbf w$ model parameters; $K = \mathrm{Cov}_{\mathbf w}(\phi)$. $S_i$, $T_i$, $\mathrm{Sh}_i$ are the Sobol indices and the Shapley effect (Weeks 2.3 and 4.1).

## 1. The problem

Two questions join the halves of this course, and they are often confused.

| | Uncertainty **of** an explanation | Explanation **of** an uncertainty |
|---|---|---|
| Question | How far can I trust this attribution? | Which input is the variance due to? |
| Object explained | a prediction $f(x)$ | a variance $u^2$ |
| Result | $\phi_i \pm u(\phi_i)$ | shares $s_i$ with $\sum_is_i = u^2$ |
| Sources or kinds | coalition sampling, background, model posterior, data | measurement, epistemic, aleatoric |
| Here | sections 2 to 5 | sections 6 to 8 |

Both are computed from one object, the covariance matrix of attributions: its diagonal answers the first question and its row sums the second (section 7).

## 2. Result 1: the Shapley value as a constrained regression

KernelSHAP draws coalitions with probability $p(z) \propto 1/\big[\tbinom k{|z|}\,|z|\,(k - |z|)\big]$ for $0 < |z| < k$. Week 4.1 stated without proof that the regression returns the Shapley value. The proof also supplies the matrix needed for the variance.

**Claim.** The minimiser of $\mathbb E\big[(v(z) - z^\top\phi)^2\big]$ subject to $\mathbf 1^\top\phi = \Delta$ is

$$\phi = \tfrac\Delta k\mathbf 1 + 2h\,P\,\mathbb E[z\,v(z)], \tag{1}$$

and it is the Shapley value of $v$.

*Derivation.* **The matrix.** $p$ does not change under permutations of the inputs, so $\mathbb E[zz^\top] = aI + b\mathbf 1\mathbf 1^\top$ and $P\,\mathbb E[zz^\top]\,P = aP$ with $a = \mathbb E[z_i] - \mathbb E[z_iz_j] = \tfrac12P(z_i \ne z_j)$. Given the size $s$, $P(z_i \ne z_j) = 2s(k - s)/[k(k-1)]$. The size has probability $\big[s(k - s)H\big]^{-1}$ with $H = \sum_{s=1}^{k-1}\tfrac1{s(k-s)} = \tfrac{2h}k$. The factors $s(k - s)$ cancel and the $k - 1$ sizes contribute equally: $P(z_i \ne z_j) = 2/(kH) = 1/h$, so $a = 1/(2h)$.

**The solution.** Write $\phi = \tfrac\Delta k\mathbf 1 + \eta$ with $\eta \perp \mathbf 1$, which satisfies the constraint, and $W = Pz$. Since $z^\top\eta = W^\top\eta$, this is an unconstrained regression of $v - |z|\Delta/k$ on $W$, with normal equations $\tfrac1{2h}\eta = \mathbb E\big[W(v - |z|\Delta/k)\big]$. By symmetry the components of $\mathbb E[W|z|]$ are equal, and they sum to zero, so they vanish. This gives (1).

**It is the Shapley value.** The coefficient of $v(S)$ in $\phi_i$, for $0 < |S| = s < k$, is $2h\,p(S)\,(1_{i \in S} - s/k)$ with $2h\,p(S) = k/\big[\tbinom ks\,s\,(k-s)\big]$. For $i \in S$ it equals $1/\big[\tbinom ks\,s\big] = (s-1)!\,(k-s)!/k!$; for $i \notin S$ it equals $-1/\big[\tbinom ks\,(k-s)\big] = -s!\,(k-s-1)!/k!$; the coefficient of $v(N)$ is $1/k$. These are the coefficients of formula (1) of Week 4.1. $\qquad\blacksquare$

## 3. Result 2: the variance of KernelSHAP

**Assumptions.** **E1** $z_1, \dots, z_M$ are independent draws from $p$. **E2** $v(z)$ is evaluated without error, with the same background for every coalition. **E3** $k$ is fixed, $v$ is finite, and $M$ is large; $\hat\phi$ minimises $\sum_m(v(z_m) - z_m^\top\phi)^2$ subject to $\mathbf 1^\top\phi = \Delta$.

**Claim.** $\sqrt M\,(\hat\phi - \phi)$ converges in distribution to $\mathcal N(0, \Omega)$ with

$$\Omega = 4h^2\;\mathbb E\big[r(z)^2\;Pz\,z^\top P\big], \qquad r(z) = v(z) - z^\top\phi . \tag{2}$$

*Derivation.* With $v(z_m) - |z_m|\Delta/k = W_m^\top\eta + r(z_m)$, the estimate $\hat\eta$ from the sample normal equations satisfies

$$\hat\eta - \eta = \hat A^{+}\,\frac1M\sum_mW_mr(z_m), \qquad \hat A = \frac1M\sum_mW_mW_m^\top ,$$

whenever $\hat A$ has rank $k - 1$. Three facts finish the proof. (i) $\mathbb E[W\,r(z)] = 0$: these are the normal equations solved by $\phi$. The terms $W_mr(z_m)$ are independent, bounded, and have covariance $\mathbb E[r^2WW^\top]$, so their normalised sum converges to a normal vector with this covariance. (ii) By the law of large numbers $\hat A \to P/(2h)$; the rank is $k - 1$ with probability tending to one, and $\hat A^{+} \to 2hP$. (iii) Slutsky's theorem allows the limit to replace $\hat A^{+}$, and $PW = W$. Finally $\hat\phi - \phi = \hat\eta - \eta$, since $\Delta$ is known. $\qquad\blacksquare$

**What it means.**

- The error is governed by the *residual* of the game from additivity. For an additive game $r = 0$, and $\hat\phi$ is exact as soon as the design has full rank. Large attributions are not harder to estimate than small ones; interactions are what costs.
- An input with $\phi_i = 0$ has a standard error like the others. A small estimated attribution is not evidence of use until it is compared with it.
- Replacing $\hat A$ by its known value gives the unbiased estimate $\tilde\phi = \tfrac\Delta k\mathbf 1 + 2hP\,\tfrac1M\sum_mz_mv(z_m)$ with exact covariance $\tfrac{4h^2}M\,P\,\mathrm{Cov}(z\,v(z))\,P$. It contains the additive part of $v$ as well. In the lab it is ten times worse at $M = 256$ (0.0306 against 0.0031). That is not a theorem: problem P1 has a game without additive part where it is better.
- A plug-in estimate of (2) from a single run gives an interval. In the lab its coverage rises from 93 % at $M = 64$ to 95 % at $M = 256$. A Bayesian linear regression with one residual variance for all coalitions, a simple treatment in the spirit of Slack et al., gives intervals too, and they have 80 to 82 % coverage for reflectance at every $M$ of the lab, since the residual is largest in particular coalitions. A credible interval inherits the noise model of its regression.

> **Why?** KernelSHAP reports $\phi_\text{wind} = 0.004 \pm 0.003$. A colleague doubles $M$ until the interval excludes zero and concludes that wind affects fluorescence. Name the two separate errors.

## 4. Result 3: complements cancel the pair interactions

**Claim.** (a) If coalitions are drawn in pairs $(z, \bar z)$, $z$ from $p$, the limit covariance per evaluation is $\Omega_\text{pair} = 2h^2\,\mathbb E\big[(r(z) - r(\bar z))^2\,Pz\,z^\top P\big]$. (b) If all dividends $c_T$ of the game with $|T| \ge 3$ vanish, then $r(z) = r(\bar z)$ for every $z$, and the paired estimate is exact once its design has rank $k - 1$.

*Derivation.* (a) $p(\bar z) = p(z)$ and $P\bar z = -Pz$, so one pair contributes $W\,(r(z) - r(\bar z))/2$ to the mean, and there are $M/2$ independent pairs; repeat Result 2. (b) By linearity take $v = u_T$. For $T = \{i\}$, $r = 0$. For $T = \{i, j\}$, $v(z) = z_iz_j$ and $\phi_i = \phi_j = \tfrac12$, so $v(z) - v(\bar z) = z_iz_j - (1 - z_i)(1 - z_j) = z_i + z_j - 1$ and $(z - \bar z)^\top\phi = \tfrac12(2z_i - 1) + \tfrac12(2z_j - 1) = z_i + z_j - 1$. The difference is zero. With $r(z) = r(\bar z)$ the sum $\sum_mW_mr(z_m)$ vanishes pair by pair, for every sample. $\qquad\blacksquare$

The retrieval is mostly a sum of products of two inputs (an error times the reflectance). With pairs the root-mean-square error at $M = 256$ falls from 0.0031 to 0.00008. Interactions of three inputs remain.

## 5. The other sources

| Source | A statement about | Size | In the lab |
|---|---|---|---|
| Coalitions | repeated sampling in the explainer | $\sqrt{\Omega_{ii}/M}$ | $\varepsilon_d$: 0.0034 at $M = 256$ |
| Background | another draw of $n_b$ reference rows | $s_b/\sqrt{n_b}$, $s_b$ the standard deviation of the exact one-row attributions | $\varepsilon_d$: 0.029 for 32 rows, 0.010 for 256 |
| Model posterior | models plausible given the data, if the model class is right | $\sqrt{K_{ii}}$ | 0.03 to 0.05 on attributions up to 0.10 |
| Training data | another training set | refit | agrees with the posterior there |
| Definition | another game, other coordinates, another baseline | not a variance; report the choice | Weeks 4.1 to 4.3 |

The background formula holds because $v$ is a mean over background rows and the Shapley value is linear in $v$. Of the two sources that belong to the explainer it is the larger one here, and more coalitions do not reduce it.

**Conformal treatment.** If the exact $\phi$ can be computed for $n$ calibration plots, the quantile of $\max_i|\hat\phi_i - \phi_i|/\widehat{se}_i$ gives a simultaneous band with coverage at least $1 - \alpha$ for an exchangeable plot, on average over calibration sets (Week 2.11). In the lab the normal factor with Bonferroni correction (2.58) covers 84 % instead of 90 %, and the conformal factor covers 90 % on average, with a standard deviation of 0.026 between splits. The band covers the value of the exact *calculation* for this model. The effect of an input in nature is never observed, so it cannot be a calibration score.

## 6. Result 4: a variance divided by covariance

**Assumptions.** **U1** For every realisation, $y = \sum_ia_i$ plus a constant: the attributions are complete. **U2** Second moments are finite.

**Claim.** Let $s_i = \mathrm{Cov}(a_i, y)$.

(a) $\sum_is_i = \mathbb V[y]$.
(b) For $y = f(x) + J(X - x)$ with $\mathrm{Cov}(X) = \Sigma$ and $a_i = J_i(X_i - x_i)$, $s_i = J_i(\Sigma J^\top)_i$ and the sum is $J\Sigma J^\top$. The share is negative exactly when $J_i$ and $\mathrm{Cov}(X_i, y)$ have opposite signs.
(c) In (b), $s_i = \tfrac12\,\partial\,\mathbb V[y]/\partial\ln u_i$ at fixed correlations.
(d) In (b), $s_i$ is the Shapley value of the game $v_\text{on}(S) = J_S\Sigma_{SS}J_S^\top$, the variance when only the inputs in $S$ are uncertain.
(e) The Shapley effect, from $v_\text{ex}(S) = \mathbb V\big[\mathbb E[y \mid X_S]\big]$, is non-negative. So it differs from $s_i/\mathbb V[y]$ whenever some share is negative. For independent inputs and the linear $y$ of (b), $s_i = c_i^2u_i^2 = \mathbb V[y]\,S_i = \mathbb V[y]\,T_i = \mathbb V[y]\,\mathrm{Sh}_i$: the squared rows of the GUM budget.

*Derivation.* (a) $\mathbb V[y] = \mathrm{Cov}\big(\sum_ia_i, y\big)$, and covariance is linear. (b) $\mathrm{Cov}\big(J_iX_i, \sum_jJ_jX_j\big) = J_i\sum_j\Sigma_{ij}J_j$, and $(\Sigma J^\top)_i = \mathrm{Cov}(X_i, y)$. (c) $V = \sum_{ij}J_iJ_j\rho_{ij}u_iu_j$; $u_i$ occurs twice, so $u_i\,\partial V/\partial u_i = 2J_iu_i\sum_jJ_j\rho_{ij}u_j = 2s_i$. (d) $v_\text{on}(S) = \sum_{i \in S}J_i^2\Sigma_{ii} + \sum_{\{i,j\} \subseteq S}2J_iJ_j\Sigma_{ij}$, so its dividends are $c_i = J_i^2\Sigma_{ii}$ and $c_{ij} = 2J_iJ_j\Sigma_{ij}$. The Shapley value gives each member half of a pair dividend: $J_i^2\Sigma_{ii} + \sum_{j \ne i}J_iJ_j\Sigma_{ij} = s_i$. (e) $v_\text{ex}$ does not decrease when $S$ grows, by the law of total variance, so every marginal contribution is non-negative. For independent inputs, $(\Sigma J^\top)_i = u_i^2J_i$ and both games are additive with terms $J_i^2u_i^2$. $\qquad\blacksquare$

**What it means.** The law of propagation of Week 1.1 gives a total. The covariance form divides the cross terms equally between the two inputs that cause them. This is again a Shapley value, of a different game from the one in Week 2.3, and axiom S makes the equal split.

*The two radiances* ($u_c = 2\,\%$, $u_d = 0.15\,\%$, $A = 104.36$, $B = 102.86$, $\rho = 0.99719$, $u(F) = 0.158$):

| Division of the variance | $L_\text{in}$ | $L_\text{out}$ | common | differential |
|---|---|---|---|---|
| shares $s_i/V$ | $+2.98$ | $-1.98$ | 0.036 | 0.964 |
| Shapley effects | 0.514 | 0.486 | 0.036 | 0.964 |

By (c), $-1.98$ predicts that *reducing* $u(L_\text{out})$ by a small fraction $\epsilon$, with the correlation unchanged, raises the variance by $3.97\,\epsilon$: the cancellation is spoiled. It is a correct derivative and a bad instruction, because the correlation need not stay the same when one camera is improved. In the coordinates of independent causes the two rows agree by (e), and the answer is the ratio of the two calibrations.

**Non-linear output.** Gradient attributions are not complete, so U1 fails and the shares sum to less than, or more than, the variance. Shapley attributions are complete, and for independent inputs $\mathrm{Cov}(\phi_i, y) = \mathbb V[y]\,\mathrm{Sh}_i$ (Week 4.1). For the ten-input retrieval of Week 2.3 the lab finds

| Input | GUM share | $S_i$ | $\mathrm{Cov}(\phi_i, y)/V$ | $T_i$ |
|---|---|---|---|---|
| differential calibration | 0.502 | 0.418 | 0.435 | 0.454 |
| angle of incidence | 0.000 | 0.111 | 0.116 | 0.121 |
| reflectance | 0.027 | 0.002 | 0.035 | 0.067 |

The gradient budget contains 83 % of the variance. The third column sums to one and lies between its neighbours, as it must for independent inputs.

> **Why?** $u(F)$ is large where the canopy is bright, because every gain is proportional to reflectance. Yet reflectance has a share of 0.035. Are the two statements in conflict, and which method would put reflectance first?

## 7. Result 5: one matrix, two readings

Let $f(x; \mathbf w)$ be a learned model with a posterior (or an ensemble) for $\mathbf w$, and $\phi(x; \mathbf w)$ attributions that sum to $f(x; \mathbf w) - \mathbb E_bf$, the background mean. Apply Result 4(a) with $\mathbf w$ as the random quantity: with $K = \mathrm{Cov}_{\mathbf w}(\phi)$,

$$u(\phi_i) = \sqrt{K_{ii}}, \qquad \mathbb V_{\mathbf w}\big[f(x) - \mathbb E_bf\big] = \mathbf 1^\top K\,\mathbf 1, \qquad s_i = (K\mathbf 1)_i . \tag{3}$$

The explained variance is that of the *difference* from the background. To explain $\mathbb V_{\mathbf w}[f(x)]$ itself, add the background mean as one more term, with its own share. If $f$ is linear in $\mathbf w$, so is $\phi = \Phi(x)\mathbf w$, and $K = \Phi V\Phi^\top$ needs no sampling. Bley et al. compute the uncertainty explanation in the same way, as a covariance over first-order explanations, and turn methods such as LRP and gradient × input into explainers of uncertainty.

**An explanation can be less certain than the prediction.** Let $K = \begin{pmatrix}0.04 & -0.015\\-0.015 & 0.01\end{pmatrix}$: two weights with negatively correlated errors, as correlated training inputs produce them. Then $u(\phi_1) = 0.20$, while the prediction has $u = \sqrt{0.02} = 0.14$, and the shares are $0.025$ and $-0.005$.

**An ensemble is a small sample.** $K$ from $m$ members has $m - 1$ degrees of freedom. At the plot of the lab, with five members the standard deviation of a share is about as large as the share, and the top-ranked input is right in 36 % of the cases.

## 8. Three variances, three meanings of "drives"

| Variance | Method | Question answered | Action |
|---|---|---|---|
| Measurement, $J\Sigma J^\top$ | shares, Result 4 | whose *error* causes it? | measure that input better |
| Epistemic | (3) | along which inputs is the model undetermined at $x$? | training data there |
| Aleatoric, $\sigma^2(x)$ | attribution of the function $\sigma^2(x)$ | which input *values* make this case noisier than the reference? | average more, choose other conditions |

The third explains a function like any other, and everything of Weeks 4.1 to 4.3 applies, including the baseline. In the lab, on one learned model, shaded fraction leads the aleatoric row and squared field angle the measurement row, and the epistemic shares are spread over all five inputs, including wind, which has no effect. The estimated noise law also gives 0.41 of its attribution to the three inputs with no role in the true one: an explanation of an *estimated* uncertainty carries the error of the estimate.

Published methods, from their abstracts: CLUE (Antorán et al.) asks for a change of the input, kept plausible by a generative model, that would make the model more certain; Watson et al. use Shapley values for games built on the conditional entropy of the output; Bley et al. see above; Schiller et al. evaluate uncertainty attributions by several properties and conclude that no single metric suffices. Iversen et al. (read through a summary of their text) add a variance output to a regression model and apply standard explainers to it. Löfström et al. survey the field and find its evaluation fragmented.

**Do the methods agree?** Six attributions of one epistemic variance, rank correlation within a plot, lab A5: 0.73 on average, from 0.53 to 0.97. With 120 training plots one method agrees with itself between two training sets no better than that. With 3000 it does (0.94 or more), and the methods still differ (0.50 to 0.97). Noise goes away with data; the difference of definition does not. Schiller et al. report low agreement between methods on their benchmarks; in this small setting it is moderate.

## 9. Worked example: the dominant effect, pixel by pixel

On the stand-in frames, with a reference pass, $F = (S_\text{in} - q\,S_\text{out})/(k_\text{in} - q\,k_\text{out})$ and $q = R_\text{in}/R_\text{out}$.

1. **Coordinates.** Use the raw frame means (flight, reference, calibration, dark) and the spectrometer scale. Their errors are independent, so shares are squared budget rows and none is negative.
2. **One pixel.** Median $u(F) = 0.30$: flight in-band noise 0.49, reference in-band 0.23, flight out-band 0.19, reference out-band 0.09, scale 0.005. Flight in-band noise dominates at every pixel.
3. **The label is uncertain too.** With the noise variance taken from the six flight and ten reference frames of each pixel instead of a photon-transfer fit, 27 % of the pixels change their label. That pattern is the scatter of variance estimates.
4. **Blocks of 16 × 16.** Noise falls with the number of pixels, the scale does not: it now has a median share of 0.56 and dominates in every block. At 8 × 8 it dominates in 15 %. "What dominates $u(F)$" has no answer without the support.
5. **Radiance coordinates.** At 16 × 16 the median shares of $L_\text{in}$, $L_\text{out}$ and $d$ are $+51$, $-50$ and $+0.14$. Same variance, useless map.
6. **What the frames cannot show.** A relative change $\delta$ of the band depth between reference pass and flight shifts $F$ and leaves no trace in the scatter. At 16 × 16, $\delta^\ast = 0.030\,\%$ equals all visible effects together. In the teaching model the depth moves by 0.54 % per degree of sun angle (Week 1.8); with the 0.15° per minute assumed in Week 2.3 that is 0.08 % per minute, and $\delta^\ast$ is reached in 22 s.

Other effects with share zero in such a map *by omission*: spectrometer error that differs between the bands, slope or fluorescence of the reference, structure of the calibration source, different reflectance in the two bands, misregistration, non-linearity.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| E1, independent coalitions | Pairs: use $\Omega_\text{pair}$ and treat the pair as the unit; enumerated small and large coalitions change the formula |
| E2, exact $v$ | A fresh background per coalition adds noise to $r$; a common one adds an error that no $M$ removes |
| E3, large $M$ | Near-singular designs; intervals too short |
| U1, complete attributions | Shares do not sum to the variance; report the remainder |
| Linearity over $\pm u$ | The gradient misses even effects and scale factors; use Shapley attributions |
| $\Sigma$ known | Shares near cancellation depend on $\rho$ in the third decimal |
| Posterior or ensemble right | Shares of a wrong variance; check its calibration first (Week 2.8) |
| The budget is complete | A missing effect has no share and raises no alarm |

## 11. Common misconceptions

1. *"The error bar on a SHAP value says how reliable the explanation is."* It usually covers coalition sampling only.
2. *"A negative share is a mistake in the calculation."* It is the sign of a cancellation, and a hint to change coordinates.
3. *"The shares and the Shapley effects both divide the variance, so they agree."* For independent inputs and a linear output. With correlation they come from different games.
4. *"The input with the largest attribution is the one that makes the model uncertain."* $|\phi_i|$, $K_{ii}$ and $(K\mathbf 1)_i$ are three rankings.
5. *"Two methods agree, so the attribution is right."* They can share a baseline and an error.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Kernel regression | $\phi = \tfrac\Delta k\mathbf 1 + 2hP\,\mathbb E[zv]$ | Shapley kernel |
| Sampling variance | $\Omega = 4h^2\,\mathbb E[r^2\,Pzz^\top P]$, divided by $M$ | E1–E3 |
| Paired coalitions | exact without interactions of three or more inputs | rank $k - 1$ |
| Variance shares | $s_i = J_i(\Sigma J^\top)_i = \tfrac12\partial V/\partial\ln u_i$ | linear output |
| Relation to Shapley | $s$: switched-on game; $\mathrm{Sh}$: explained-variance game | equal if independent and linear |
| Epistemic shares | $(K\mathbf 1)_i$; $u(\phi_i) = \sqrt{K_{ii}}$ | complete attributions |

- KernelSHAP: Lundberg & Lee (arXiv:1705.07874). Its variance and paired sampling are also studied by Covert & Lee, "Improving KernelSHAP" (AISTATS 2021). Result 3(b) is derived here and not attributed.
- Bayesian local explanations: Slack et al. (arXiv:2008.05030). Uncertainty attribution: Antorán et al. (arXiv:2006.06848), Watson et al. (arXiv:2306.05724), Bley et al. (arXiv:2401.17441), Iversen et al. (arXiv:2312.07252), Schiller et al. (arXiv:2603.24524); survey: Löfström et al. (arXiv:2603.26838).
- Central limit theorem, Slutsky: van der Vaart, *Asymptotic Statistics*, chapter 2. Law of propagation: JCGM 100.
- Numbers of this week: `tests/` in this folder. All are synthetic; noise laws and input uncertainties are assumed as labelled in the lab.
