# Week 4.3 — Evaluating and breaking explanations

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f$ model with scalar output; $\mathbf x \in \mathbb R^p$ the input to explain; $\mathbf b$ baseline input; $\mu$ baseline distribution, $\mu_j$ its $j$-th marginal; $\phi_j$ or $\Phi(f, \mu, \mathbf x)_j$ attribution of feature $j$; $N$ the set of all features, $S \subseteq N$; $v(S)$ model output with only $S$ known; $\delta$ half-width of a window around $x_j$.

## 1. The problem

An attribution is a number per feature with no observable truth to compare it with. It can therefore be wrong, arbitrary or manipulated without anything looking amiss. This week asks four questions. Which choices does an attribution contain? What can be inferred from it about the model? Can it be made to lie? And if methods are ranked by a metric, how certain is the ranking? The lab's numbers come from synthetic tiles and from a small CNN and a small vision transformer (ViT) trained on them; they illustrate the results and do not transfer to other networks.

## 2. Definitions needed (from *Shapley values* and *Attribution for deep networks*)

**Integrated gradients (IG).** $\phi_i = (x_i - b_i)\int_0^1 \partial_i f\big(\mathbf b + \alpha(\mathbf x - \mathbf b)\big)\,d\alpha$. With a distribution of baselines, average over $\mathbf b \sim \mu$.

**Shapley values.** $\phi_j = \sum_{S \not\ni j} \omega_{|S|}\,\big[v(S \cup \{j\}) - v(S)\big]$ with $\omega_s = s!\,(p - s - 1)!/p!$. **Marginal SHAP** uses $v(S) = \mathbb E_{\mathbf X \sim \mu}\,f(\mathbf x_S, \mathbf X_{\bar S})$: features outside $S$ come from another row.

**Complete:** $\sum_j \phi_j = f(\mathbf x) - \mathbb E_\mu f(\mathbf X)$. **Linear** (as Bilodeau et al. use the word): if $f(\mathbf x') = \sum_j f_j(x'_j)$, then $\Phi(f, \mu, \mathbf x)_j = \Phi(f_j, \mu_j, x_j)$, the method applied to the one-dimensional piece. IG and marginal SHAP have both properties; the gradient is not complete.

## 3. Result 1: integrated gradients answer a question set by the baseline

**Assumptions.** **I1** $f$ is continuously differentiable on the segment from $\mathbf b$ to $\mathbf x$. **I2** For part (b), twice continuously differentiable near it.

**Claim.** (a) $\sum_i \phi_i = f(\mathbf x) - f(\mathbf b)$. (b) The attribution moves with the baseline as
$$\frac{\partial \phi_i}{\partial b_k} = -\delta_{ik}\int_0^1 \partial_i f\,d\alpha + (x_i - b_i)\int_0^1 (1 - \alpha)\,\partial_i\partial_k f\,d\alpha, \qquad \sum_i \frac{\partial\phi_i}{\partial b_k} = -\partial_k f(\mathbf b),$$
with the derivatives of $f$ under the integrals taken at $\mathbf z(\alpha) = \mathbf b + \alpha(\mathbf x - \mathbf b)$. (c) If $x_i = b_i$, then $\phi_i = 0$ whatever $f$ is. (d) If $f(\mathbf x) = \mathbf w^\top\mathbf x + c$ with all $w_i \ne 0$, then every vector in $\mathbb R^p$ is the IG attribution for some baseline.

*Derivation.* (a) By the chain rule $\frac{d}{d\alpha}f(\mathbf z(\alpha)) = \sum_i \partial_i f(\mathbf z(\alpha))\,(x_i - b_i)$. Integrate from 0 to 1. (b) Differentiate the definition; $\partial z_k/\partial b_k = 1 - \alpha$, and the factor $x_i - b_i$ contributes the $\delta_{ik}$ term. The sum follows by differentiating (a). (c) The factor $x_i - b_i$ vanishes. (d) Here $\phi_i = w_i(x_i - b_i)$; choose $b_i = x_i - \phi_i/w_i$. $\qquad\blacksquare$

**Worked example: the retrieval.** With $d$ equal in input and baseline, $F$ is linear in the radiances: $\phi_\text{in} = (L_\text{in} - b_\text{in})/(1 - d)$, $\phi_\text{out} = -d\,(L_\text{out} - b_\text{out})/(1 - d)$, $\phi_d = 0$.

| Baseline | $\phi_\text{in}$ | $\phi_\text{out}$ | Sum | Question answered |
|---|---|---|---|---|
| zero radiance | $+104.36$ | $-102.86$ | 1.50 | why not no light at all |
| half the radiance in both bands | $+52.18$ | $-51.43$ | 0.75 | why not the same surface at half the light |
| non-fluorescent reference, $b_\text{in} = d\,L_\text{out} = 61.72$, $b_\text{out} = L_\text{out}$ | $+1.50$ | 0 | 1.50 | why not the same reflectance without fluorescence |

Same model, same pixel. Each row is complete, each is right. The first row is the pair $A$, $-B$ of Week 1.1; the third is the reason why a non-fluorescent reference cancels the reflected light (Week 1.7). The baseline is part of the question and has to be reported with the answer.

Part (c) matters for images: with a zero baseline a dark pixel cannot receive attribution, even if its darkness defines the class. In the lab a uniformly dark patch covers 11 % of the tile; in the CNN it receives 2 % of the absolute attribution with the zero baseline and 87 % with the mean spectrum as baseline.

> **Why?** Completeness is often presented as a guarantee that the attribution "accounts for the prediction". Explain why all rows of the table satisfy it, and what kind of error it can and cannot reveal.

## 4. Result 2: removal-based explanations make three choices

Covert, Lundberg & Lee show that 26 published methods share one structure. Each fixes (1) **how features are removed**, which defines $v(S)$; (2) **which behaviour** is observed (a prediction, a loss, a loss over a data set); (3) **how the set function is summarised**. Gradient methods, IG among them, do not remove features and lie outside the framework, though their baseline plays a similar role.

| Method | Removal | Behaviour | Summary |
|---|---|---|---|
| Occlusion | fixed fill | prediction | $v(N) - v(N \setminus S)$ for a window $S$ |
| Marginal SHAP | draws from $\mu$, independent of $\mathbf x_S$ | prediction | Shapley value |
| Conditional Shapley | draws from $p(\mathbf X_{\bar S} \mid \mathbf x_S)$ | prediction | Shapley value |
| LIME on images | fixed fill of superpixels | prediction | weighted linear fit |
| Permutation importance | other rows | loss over the data | single removal |
| Deletion metric (section 7) | fixed fill | prediction | area under a path of sets |

The last row is the important one: **a faithfulness metric is itself a removal-based explanation**, with its own fill.

**Claim.** (a) If $f = \sum_j f_j(x_j)$ and features are removed by independent draws from $\mu$, then single removal, the Shapley value and IG averaged over $\mu$ (each $f_j$ continuously differentiable) agree: $\phi_j = f_j(x_j) - \mathbb E f_j(X_j)$. (b) If features are removed conditionally, they need not, even for $f(\mathbf x) = x_1$. For standard normal $X_1, X_2$ with correlation $\rho$, the conditional Shapley values are $\phi_1 = x_1 - \tfrac12\rho x_2$ and $\phi_2 = \tfrac12\rho x_2$.

*Derivation.* (a) $v(S \cup \{j\}) - v(S) = f_j(x_j) - \mathbb E f_j(X_j)$ for every $S$, so any average of these increments is the same; for IG, integrate $f_j'$ along the segment and average. (b) $v(\varnothing) = 0$, $v(\{1\}) = x_1$, $v(\{2\}) = \mathbb E[X_1 \mid x_2] = \rho x_2$, $v(\{1,2\}) = x_1$. Then $\phi_2 = \tfrac12[v(\{2\}) - 0] + \tfrac12[v(\{1,2\}) - v(\{1\})] = \tfrac12\rho x_2$, and $\phi_1 = x_1 - \phi_2$ by completeness. $\qquad\blacksquare$

In (b) a feature that the function never reads receives credit, because it carries information about one that it does. In exchange, the model is queried only where data exist.

**How far off the manifold.** Combine $x_1$ from one row and $X_2$ from another, independent row. The squared Mahalanobis distance $D^2 = (x_1^2 - 2\rho x_1X_2 + X_2^2)/(1 - \rho^2)$ has expectation $2/(1 - \rho^2)$, against 2 for a real row, since the cross term averages to zero. For $\rho = 0.95$, plausible for neighbouring bands, that is 20.5. The model's output there is extrapolation.

**The dilemma.** Marginal removal describes what the function computes and asks it about inputs that do not occur. Conditional removal stays on the data and describes the information in the features, mixed with the correlations among them. Neither is the correct one; they have different estimands.

## 5. Result 3: what an attribution cannot tell you

The result is due to Bilodeau, Jaques, Koh & Kim. The user wants to know how the model would behave if $x_j$ changed a little: a statement about $f$ on the window $W = [x_j - \delta, x_j + \delta]$, other features held at $\mathbf x$.

**Assumptions.** **T1** The baseline has mass outside the window, $P_\mu(X_j \notin W) > 0$, and $\mathbb E_\mu|X_j| < \infty$. **T2** (rich class) For the functions $g: W \to \mathbb R$ considered (continuous), the model class $\mathcal F$ contains every $f(\mathbf x') = h(x'_j)$ with $h = g$ on $W$ and $h$ continuous and linear on each side of $W$. If $g$ is piecewise linear, such an $f$ is a one-hidden-layer ReLU network. **T3** $\Phi$ is complete and linear in the sense of section 2, also for one-dimensional functions.

**Claim A.** For every $g$ and every number $\varphi$ there is an $f \in \mathcal F$ that equals $g(x'_j)$ whenever $x'_j \in W$ and has $\Phi(f, \mu, \mathbf x)_j = \varphi$ and $\Phi(f, \mu, \mathbf x)_i = 0$ for $i \ne j$. The same $f$ serves for every $\Phi$ satisfying T3.

*Derivation.* By T1 there is mass on at least one side of $W$; take the right (the left is the mirror image). Let $h_s$ equal $g$ on $W$, the constant $g(x_j - \delta)$ to the left, and $g(x_j + \delta) + s\,(t - x_j - \delta)$ to the right. Then
$$\mathbb E\,h_s(X_j) = \mathbb E\,h_0(X_j) + s\,m, \qquad m = \mathbb E\,(X_j - x_j - \delta)_+ ,$$
with $0 < m < \infty$ by T1. Put $f(\mathbf x') = h_s(x'_j)$. It is additive with pieces $f_j = h_s$ and $f_i = 0$. Linearity reduces each attribution to one dimension, where completeness leaves no freedom: $\Phi_j = h_s(x_j) - \mathbb E\,h_s(X_j) = g(x_j) - \mathbb E\,h_0(X_j) - s\,m$, and $\Phi_i = 0 - 0 = 0$. Choose $s = \big(g(x_j) - \mathbb E\,h_0(X_j) - \varphi\big)/m$. $\qquad\blacksquare$

**Claim B (impossibility).** Let $g_0, g_1$ be two behaviours on $W$, and $\mathcal F_k = \{f \in \mathcal F: f(\mathbf x_{-j}, x'_j) = g_k(x'_j) \text{ on } W\}$. A user's rule is a function $T(\Phi) \in [0, 1]$, the probability of declaring "$\mathcal F_1$" after seeing the whole attribution vector. Define worst-case sensitivity and specificity, $\mathrm{Sens} = \inf_{f \in \mathcal F_1} T(\Phi(f, \mu, \mathbf x))$ and $\mathrm{Spec} = \inf_{f \in \mathcal F_0}[1 - T(\Phi(f, \mu, \mathbf x))]$. Under T1–T3, for every rule $T$: $\ \mathrm{Spec} \le 1 - \mathrm{Sens}$.

*Derivation.* Apply Claim A with the same $\varphi$ to $g_0$ and to $g_1$. This gives $f_0 \in \mathcal F_0$ and $f_1 \in \mathcal F_1$ with the same attribution vector $\Phi^\ast$. Then $\mathrm{Sens} \le T(\Phi^\ast)$ and $\mathrm{Spec} \le 1 - T(\Phi^\ast)$. Add. $\qquad\blacksquare$

The bound is attained by ignoring the attribution and answering "$\mathcal F_1$" with a fixed probability. In this sense the attribution is no better than a guess.

**Relation to the paper.** Claim A corresponds to its Theorem 3.4 and Claim B to Theorem 3.3. The paper's conditions are worded slightly differently (mass in a bounded interval around the window; vector outputs, which are treated output by output). Its Corollary 3.9 applies the result to recourse ("would raising feature $j$ raise the output?") and to spurious features ("does the output respond to $j$ at all?").

**A whole map at once.** For IG with one baseline and $b_i < x_i - \delta$ for all $i$, add to any network $\sum_i c_i\,\mathrm{relu}(x_i - \delta - x'_i)$. In the box $\lVert\mathbf x' - \mathbf x\rVert_\infty \le \delta$ every added term is zero, so nothing changes. IG is linear in $f$, and feature $i$'s attribution falls by $c_i(x_i - \delta - b_i)$ (completeness in one dimension). With $c_i = (\phi_i - \tau_i)/(x_i - \delta - b_i)$ the map becomes any chosen $\boldsymbol\tau$. In the lab the CNN's map is repainted as a cross while the network is unchanged in the whole box of half-width 0.05.

**What the theorem says.** From the attribution alone, without further knowledge of the model, no rule can guarantee better than guessing about the model's behaviour near $\mathbf x$, for any two behaviours, however different.

**What it does not say.**

- *It is not about the average network.* The infimum runs over a rich class. Attribution and local slope may agree in most trained networks. Nor is agreement automatic: for $f(x) = ax^2 - x$ at $x = 1$ with $a \sim \mathcal N(0, 1)$ and $\mathbb E_\mu X^2 = 0.6$, the signs of $\phi = 0.4a - 1$ and $f'(1) = 2a - 1$ differ for $\tfrac12 < a < \tfrac52$, in 30 % of cases.
- *It is not about restricted classes.* For a linear model $\phi_j = w_j(x_j - b_j)$ reveals the slope. T2 fails.
- *It is not about windows wider than the baseline.* If $\mu_j$ lives inside $W$, then $\mathbb E\,g(X_j)$ is part of the behaviour on $W$ and the attribution constrains it. T1 fails.
- *It is not about incomplete methods.* The gradient answers a question about an infinitesimal window, for differentiable $f$.
- *It does not make the model unknowable.* Evaluating $f(\mathbf x \pm \delta\mathbf e_j)$ answers a question about these two points, by asking it.
- *It does not say that the attribution is wrong.* In the construction $\phi_j = f(\mathbf x) - \mathbb E f$ exactly. It answers a question about a contrast with the baseline, which is not the question about local change.

> **Why?** An engineer replies: "my network was trained by gradient descent and is not one of your constructions". What is right about this reply, and what would have to be shown to make it a justification for reading the map as local behaviour?

## 6. Result 4: a model that fools SHAP

Slack et al. exploit section 4: marginal SHAP asks about composite points, and a model can recognise them. Let $f$ be the model the owner wants to hide, $\psi$ a harmless one, and $e(\mathbf x) = f(\mathbf x)$ where a detector says "real", $\psi(\mathbf x)$ elsewhere.

**Assumption.** **D1** The detector is ideal: $e = f$ at $\mathbf x$ and at all background rows, and $e = \psi$ at every composite point of a coalition $S \ne \varnothing, N$.

**Claim.** With $\Delta_N = f(\mathbf x) - \psi(\mathbf x)$ and $\Delta_\varnothing = \mathbb E_\mu[f - \psi]$, the marginal Shapley values satisfy
$$\phi_j^{e} = \phi_j^{\psi} + \frac{\Delta_N - \Delta_\varnothing}{p} \qquad \text{for every } j .$$

*Derivation.* By D1, $v_e(S) = v_\psi(S)$ except that $v_e(N) = v_\psi(N) + \Delta_N$ and $v_e(\varnothing) = v_\psi(\varnothing) + \Delta_\varnothing$. The full coalition enters $\phi_j$ once, with weight $\omega_{p-1} = 1/p$; the empty one once, with weight $-\omega_0 = -1/p$. $\qquad\blacksquare$

The feature $f$ relies on gets exactly the same extra credit as every feature it ignores. Completeness forces the explanation to admit that *something* is unexplained, and the formula spreads that evenly over all features, where it is easy to overlook. With $p = 6$, $f(\mathbf x) = 1$, $\psi(\mathbf x) = 0$ and both means 0.5, the hidden feature goes from $0.5$ to $1/6 = 0.17$, equal to four features that nobody reads, while the decoy shows $-0.33$.

**Limits of the detector.** Suppose the features fall into independent blocks. If $S$ is a union of blocks, $\mathbf x$ and $\mathbf X$ independent draws from the population, then $(\mathbf x_S, \mathbf X_{\bar S})$ has exactly the population's distribution, because it is the product of the right block marginals. A detector that judges one point at a time flags it at its false-alarm rate and no more often. In the lab 8 of the 64 coalitions are of this kind: 3 % of those points are flagged, against 80 % of the rest. Still, the time-of-day feature, the only one the model reads, comes first for 12 % of the points instead of 100 %, and the decoy for 84 %.

**A defence.** If removal is conditional, $v_e(S)$ averages $e$ over real points only. If $e = f$ on the support of the data, then $v_e = v_f$: nothing can be hidden off the support. In the lab, with the mean over nearest neighbours as an approximation, honest and fooled model get nearly the same attributions. The price is section 4(b): shade fraction, which the model does not read, gets about four fifths of the credit of the sun elevation that it predicts.

## 7. Evaluating without a truth

**Deletion and insertion.** Order the pixels by attribution, replace them in that order by a fill, and average the class probability along the path (deletion, low is good); or start from the fill and insert (insertion, high is good).

**Claim.** Let $f = \sum_i f_i(x_i)$, each $f_i$ continuously differentiable, and let the metric delete with fill $\mathbf b$ and record $f$. Then ordering by IG with baseline $\mathbf b$, largest first, gives the smallest possible output after $k$ deletions, for every $k$ at once.

*Derivation.* Deleting the set $S$ gives $f(\mathbf x) - \sum_{i \in S}[f_i(x_i) - f_i(b_i)] = f(\mathbf x) - \sum_{i \in S}\phi_i$. Among sets of size $k$ this is smallest for the $k$ largest $\phi_i$. $\qquad\blacksquare$

A metric with fill $\mathbf b$ is therefore not a neutral judge: it shares an assumption with the method that uses $\mathbf b$. Example: $f = x_1 - 2x_2$ at $(0.8, 0.1)$. With fill 0 the attributions are $(0.8, -0.2)$ and $x_1$ goes first; with fill 0.45 they are $(0.35, 0.70)$ and $x_2$ goes first. A network is not additive and the guarantee is lost, but in the lab the IG map whose baseline equals the fill came first in the deletion metric for all three fills and both networks (for the CNN under the zero fill by a margin that is not significant). This is a tendency and no law: when the same program was run on other processors, which changes the rounding and so the trained network, the matching map lost first place in some of the cases, mostly for the CNN.

**The fill changes the question for the network too.** Both networks assign the all-zero tile to the dark class. Zeroing a random ninth of the pixels takes the CNN's probability for the stripe classes to 0.02; with the mean fill it is 0.87. Under the zero fill all seven methods, a random map included, have nearly the same score.

**Metrics disagree.** Over seven metrics (deletion and insertion with three fills, and localisation in the known patch), the mean Kendall $\tau$ between the rankings of seven methods is 0.37 for the CNN and 0.29 for the ViT, with negative values for some pairs. Klotz, Burgert & Demir report for remote-sensing scene classification that faithfulness metrics inherit the baseline dependence of perturbation methods, and that localisation metrics are unreliable for classes of large spatial extent.

**Localisation is not faithfulness.** A known patch says what defines the class in the generator. A network that uses something else is explained *correctly* by a map that misses the patch.

**Sanity check by randomisation** (Adebayo et al.). Re-initialise the network from the output layer down; an explanation of the trained parameters must change. The test is necessary, not sufficient: a map of random numbers seeded by the parameters passes. In the lab's CNN, after head and last convolution are re-initialised, the signed guided-backpropagation map keeps a mean rank correlation of 0.81 with the original and the gradient 0.00 (four re-initialisations; the gradient's values scatter by 0.28). With absolute values both are near 0.5: the verdict depends on how similarity is measured.

## 8. Result 5: a ranking is an estimate

Let $s_{iA}$ be the score of method $A$ on tile $i$, $D_i = s_{iA} - s_{iB}$ with mean $\Delta > 0$ and standard deviation $\sigma_D$, tiles independent.

**Claim.** For large $n$, an evaluation with $n$ tiles puts $B$ above $A$ with probability $\Phi_\mathcal N\big(-\Delta\sqrt n/\sigma_D\big)$, where $\Phi_\mathcal N$ is the standard normal distribution function; the order is right with probability $1 - \alpha$ if $n \ge (z_{1-\alpha}\,\sigma_D/\Delta)^2$.

*Derivation.* $\bar D$ is approximately $\mathcal N(\Delta, \sigma_D^2/n)$ by the central limit theorem; the order is wrong when $\bar D < 0$. $\qquad\blacksquare$

**Numbers** (assumed): $\Delta = 0.02$, $\sigma_D = 0.15$. With 120 tiles the order is wrong in 7.2 % of studies; 5 % needs 153 tiles. With seven methods there are 21 pairs: if all methods were equal, 1.05 would be "significant" at 5 % on average. Holm's procedure controls the probability of any false claim among them: compare the smallest p-value with $\alpha/21$, the next with $\alpha/20$, and stop at the first failure.

**Bootstrap** (Week 1.3): resample tiles, keeping all methods of a tile together, recompute means and ranks. Ranks are not smooth functions of the means. Where two true means tie, the bootstrap distribution of the rank does not converge to the right one (Hall & Miller). Read "the winner stays first in 64 % of resamples" as a measure of stability, not as a probability that it is the best.

**Three sources, one interval.** In the lab the median standard error of a CNN score from the 120 tiles is 0.015; the standard deviation between three training seeds is 0.029. Two CNN winners were first in every bootstrap resample, and both lose that place with another seed. (Your winners may differ from these even with the same seed, because rounding differs between processors.) Resampling tiles holds the network fixed, and an effect that did not vary in the sample is invisible to the bootstrap. The choice of metric is not sampling error at all: more tiles make the disagreement sharper.

## 9. A protocol

State the question first (contrast with a baseline, local change, information in a feature). State baseline, fill and removal distribution as values. Query the model directly if the question is local. Check randomisation. Evaluate with at least two fills and give paired intervals over tiles, corrected for the number of pairs, for several trained networks. If the model's owner is not trusted, compare marginal with on-manifold explanations.

No pretrained ResNet or ViT was used in this week. On your own machine, `quantus.PixelFlipping` accepts any PyTorch classifier: pass the model, tiles, labels and maps as in lab part A3, with a numerical `perturb_baseline`, because "black" means the minimum of the tile (Quantus 0.6.0). Use with a pretrained network is untested here.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| I1, smooth $f$ | ReLU networks have kinks; (a) still holds if $f$ is piecewise linear along the segment, and numerical integration needs more steps |
| T1, baseline reaches outside $W$ | The attribution constrains the behaviour on $W$ |
| T2, rich class | For linear models, for instance, inference is possible |
| T3, complete and linear | The theorem is silent, not reassuring: an incomplete method needs its own analysis |
| D1, ideal detector | Partial hiding; the hidden feature gets extra credit from the coalitions that escape |
| Additive model in section 7 | The matched method may lose; the shared assumption remains |
| Independent tiles | Tiles of one orthomosaic are correlated: resample blocks (Week 1.3) |

## 11. Common misconceptions

1. *"The zero baseline means absence."* It means zero radiance, which is an unusual observation or, here, a class of its own.
2. *"Attributions that sum to the prediction are faithful."* Every row of the table in section 3 does.
3. *"The impossibility theorem proves SHAP useless."* It limits one kind of inference for a rich class in the worst case.
4. *"On-manifold is strictly better."* It credits features that the function does not read.
5. *"The metric showed that method A is best."* Under one fill, for one trained network, on these tiles.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| IG baseline dependence | $\sum_i \partial\phi_i/\partial b_k = -\partial_k f(\mathbf b)$; $x_i = b_i \Rightarrow \phi_i = 0$ | I1, I2 |
| Removal | additive $f$, independent draws: all summaries agree | additivity |
| Impossibility | $\mathrm{Spec} \le 1 - \mathrm{Sens}$ for local behaviour | T1–T3 |
| Fooling SHAP | $\phi^e_j = \phi^\psi_j + (\Delta_N - \Delta_\varnothing)/p$ | D1 |
| Matched fill | IG with baseline $\mathbf b$ is optimal for deletion with fill $\mathbf b$ | additive $f$ |
| Ranking | $P(\text{wrong order}) \approx \Phi_\mathcal N(-\Delta\sqrt n/\sigma_D)$ | independent tiles, large $n$ |

- Impossibility: Bilodeau et al. (arXiv:2212.11870), section 3; the proofs here are written for this course.
- Removal framework: Covert et al. (arXiv:2011.14878). Attack: Slack et al. (arXiv:1911.02508). Randomisation: Adebayo et al. (arXiv:1810.03292). Metrics: Hedström et al. (arXiv:2202.06861); Klotz et al. (arXiv:2507.05916).
- Bootstrap of rankings: Hall & Miller, *Using the bootstrap to quantify the authority of an empirical ranking*, Annals of Statistics (2009).
- Numbers of this week: `tests/` in this folder.
