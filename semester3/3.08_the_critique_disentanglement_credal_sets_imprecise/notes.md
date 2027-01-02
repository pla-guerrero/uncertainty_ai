# Week 3.8 — The critique: disentanglement, credal sets, imprecise probability

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $m(x) = \mathbb E[y \mid x]$ and $\sigma^2(x) = \mathbb V[y \mid x]$ the true conditional mean and noise; $\hat\mu$, $\hat\sigma^2$ the two outputs of a fitted model; $\mathcal D$ the training data and $\gamma$ the randomness of training (initialisation, order of batches); $b$ the bias of the mean; $\Phi$ an $N \times p$ design matrix of full column rank with rows $\varphi(x_i)^\top$, and $H = \Phi(\Phi^\top\Phi)^{-1}\Phi^\top$; $Q$ a distribution over first-order distributions; $\mathcal K$ a credal set, $\underline P, \overline P$ its lower and upper probability; $m(\cdot)$ with a set as argument is a mass function; Bel, Pl belief and plausibility; $\pi$ a possibility contour; $A, B$ the radiance terms of Week 1.6.

## 1. The problem

The last weeks produced methods that return two numbers per prediction, one called aleatoric and one epistemic. Week 1.11 showed that the entropy decomposition measures disagreement and is blind to errors shared by all members; Week 3.1 showed that a variance output absorbs squared misfit. This week asks what follows. Section 3 derives where the misfit goes as a function of the model class. Sections 2 and 4 show two limits that no better training removes. Sections 5 to 7 introduce representations that do not reduce ignorance to one distribution, and section 8 applies them to the budget of $F$. Section 9 separates what is proved, what was observed and what is disputed.

## 2. Result 1: what first-order data can say about a second-order distribution

A second-order method reports $Q(\theta)$, a distribution over the class probabilities $\theta$ at an input. It is trained on labels, by minimising the average of some loss $L(Q, y)$.

**Assumptions.** **O1** Each input carries one label. **O2** The label is generated as $\theta \sim Q^\ast$, $y \sim \theta$.

**Claim.** The expected loss $\mathbb E\,L(Q, y)$ depends on $Q^\ast$ only through its mean $\bar\theta^\ast = \mathbb E_{Q^\ast}\theta$. Hence no loss of this form is strictly proper for $Q$: two different $Q^\ast$ with the same mean have the same set of minimisers.

*Derivation.* $P(y = k) = \mathbb E_{Q^\ast}[P(y = k \mid \theta)] = \mathbb E_{Q^\ast}[\theta_k] = \bar\theta^\ast_k$. So $\mathbb E\,L(Q, y) = \sum_k\bar\theta^\ast_k\,L(Q, k)$, in which $Q^\ast$ no longer appears except through $\bar\theta^\ast$. Strict propriety requires the unique minimiser to be $Q^\ast$ for every $Q^\ast$, which is impossible for two that share a mean. $\qquad\blacksquare$

**What it means.** The mean of $Q$ can be learned from labels; its spread is set by the prior, the regulariser or the algorithm. Bengs, Hüllermeier & Waegeman develop this criticism for losses used in evidential learning. Two qualifications. Bayesian inference is not touched: its $Q$ is a posterior that shrinks by Bayes' rule, and the dependence on the prior is declared. And O1 matters: with $n$ labels at the *same* $x$, the counts reveal the first $n$ moments of $Q^\ast$ for two classes.

**Ignorance is not a distribution.** "The error lies within $\pm a$" is a statement about a set. A rectangular distribution says more: $P(\lvert\varepsilon\rvert \le a/2) = \tfrac12$. For two such errors treated as independent, the difference $\varepsilon_d$ is triangular on $\pm2a$ and $P(\lvert\varepsilon_d\rvert \le a) = \tfrac34$: a statement about the differential mode, the quantity that decides $F$ (Week 1.6), obtained from two documents that say nothing about it. Nor is a rectangular distribution neutral: it is not rectangular in $1/(1 + \varepsilon)$ or in $\varepsilon^2$.

## 3. Result 2: model bias inflates the aleatoric term and leaves or deflates the epistemic one

**Part A: where the bias enters.** Fix $x$. A trained member is a random function $\hat\mu(x; \mathcal D, \gamma)$. Let $b = \mathbb E_{\mathcal D, \gamma}\,\hat\mu - m$, and split its variance by the law of total variance: $v = v_\gamma + v_\mathcal D$, with $v_\gamma = \mathbb E_\mathcal D\mathbb V_\gamma[\hat\mu \mid \mathcal D]$ and $v_\mathcal D = \mathbb V_\mathcal D\mathbb E_\gamma[\hat\mu \mid \mathcal D]$.

**Assumptions.** **V** (settled variance) Each member's variance output equals the mean squared deviation of *new* labels from its own mean, $\hat\sigma^2 = \mathbb E\big[(y - \hat\mu)^2 \mid \hat\mu\big]$. **M** The $M$ members share $\mathcal D$ and have independent $\gamma$.

**Claim A.** The expected aleatoric and epistemic outputs of the ensemble are

$$\mathbb E\Big[\tfrac1M\textstyle\sum_j\hat\sigma_j^2\Big] = \sigma^2 + b^2 + v_\gamma + v_\mathcal D, \qquad \mathbb E\Big[\widehat{\mathbb V}_j\,\hat\mu_j\Big] = v_\gamma ,$$

while the expected squared error of the mean of a large ensemble is $b^2 + v_\mathcal D$.

*Derivation.* By V, $\hat\sigma_j^2 = \sigma^2 + (\hat\mu_j - m)^2$, the noise of a new label being independent of the fit; and $\mathbb E(\hat\mu_j - m)^2 = b^2 + v$. Given $\mathcal D$ the members are independent and identically distributed, so the sample variance with divisor $M - 1$ has expectation $\mathbb V_\gamma[\hat\mu \mid \mathcal D]$; average over $\mathcal D$. The mean of a large ensemble is $\mathbb E_\gamma[\hat\mu \mid \mathcal D]$, with bias $b$ and variance $v_\mathcal D$. $\qquad\blacksquare$

The bias enters the aleatoric term with coefficient one and the epistemic term with coefficient zero. So does $v_\mathcal D$, which *is* uncertainty from having seen one data set and which members trained on the same data cannot show. Everything reducible is then in the term labelled irreducible; only $v_\gamma$ appears in the other as well.

**Part B: squared error, and the role of capacity.** Model $\hat\mu = \varphi(x)^\top\hat{\mathbf w}$ fitted by least squares to $\mathbf y = \mathbf m + \boldsymbol\varepsilon$.

**Assumptions.** **S1** Fixed design, $\Phi$ of full rank, $N > p$. **S2** $\boldsymbol\varepsilon$ has mean zero and covariance $\sigma^2I$. **S3** One constant variance output, $\hat\sigma^2 = \lVert\mathbf y - H\mathbf y\rVert^2/(N - p)$. $\mathbf m$ is arbitrary: the class need not contain it.

**Claim B.** (i) $\mathbb E\,\hat\sigma^2 = \sigma^2 + \lVert(I - H)\mathbf m\rVert^2/(N - p)$.
(ii) Over replicates of the noise, $\mathbb V\,\hat\mu(x) = \sigma^2\,\varphi(x)^\top(\Phi^\top\Phi)^{-1}\varphi(x)$, which does not contain $\mathbf m$. Over initialisations with the same data it is zero.
(iii) If the class is reduced (a subspace of the coefficient space), the misfit $\lVert(I - H)\mathbf m\rVert$ does not decrease and the variance (ii) does not increase, at every $x$.

*Derivation.* (i) $\mathbf y - H\mathbf y = (I - H)\mathbf m + (I - H)\boldsymbol\varepsilon$. The cross term has mean zero, and $\mathbb E\lVert(I - H)\boldsymbol\varepsilon\rVert^2 = \sigma^2\operatorname{tr}(I - H) = \sigma^2(N - p)$, since $I - H$ is a projection. (ii) $\hat{\mathbf w} = (\Phi^\top\Phi)^{-1}\Phi^\top\mathbf y$ has covariance $\sigma^2(\Phi^\top\Phi)^{-1}$. The loss is strictly convex, so training to convergence ends at the same $\hat{\mathbf w}$ from any start. (iii) $H\mathbf m$ is the closest point to $\mathbf m$ in the column space; a smaller space cannot offer a closer one. For the variance, Cauchy–Schwarz in the inner product of $\Phi^\top\Phi$ gives

$$\varphi(x)^\top(\Phi^\top\Phi)^{-1}\varphi(x) = \max_{\mathbf w \ne 0}\frac{(\mathbf w^\top\varphi(x))^2}{\lVert\Phi\mathbf w\rVert^2},$$

and a maximum over a subspace of $\mathbf w$ is not larger. $\qquad\blacksquare$

This is the exact sense of "deflates". As the class becomes too poor for the truth, the aleatoric output rises and the epistemic output falls: among nested classes, and by the two estimates in (ii), the poorest model never reports more model uncertainty than a richer one. Ridge regularisation acts likewise. With $s_k$ the eigenvalues of $\Phi^\top\Phi$, $\varphi_k$ the components of $\varphi(x)$ on its eigenvectors and a true $\mathbf w^\ast$ with components $w_k$, the variance over noise replicates is $\sigma^2\sum_k\varphi_k^2s_k/(s_k + \lambda)^2$, decreasing in $\lambda$, and the sum of squared biases over the design is $\sum_ks_kw_k^2\lambda^2/(s_k + \lambda)^2$, increasing.

**Part C: the Gaussian likelihood.** **Assumptions.** **P** Population limit: the expected NLL is minimised exactly. **F** The variance output is a free function of $x$.

**Claim C.** At the minimum, $\hat\sigma^2(x) = \sigma^2(x) + b_w(x)^2$ with $b_w = \varphi^\top\mathbf w - m$, and $\mathbf w$ minimises $\mathbb E_x\,\tfrac12\log\big(\sigma^2(x) + b_w(x)^2\big)$. The average excess of the variance output over the noise is at least that of a squared-error fit of the same class followed by the same variance output:

$$\mathbb E_x\,b_\text{NLL}^2 \ \ge\ \mathbb E_x\,b_\text{SE}^2 .$$

*Derivation.* For fixed $\mathbf w$ the expected loss at $x$ is $\tfrac12\log s + (\sigma^2 + b_w^2)/2s$, minimal at $s = \sigma^2 + b_w^2$ with value $\tfrac12\log(\sigma^2 + b_w^2) + \tfrac12$. That leaves the stated objective for $\mathbf w$. The squared-error fit minimises $\mathbb E_x(\sigma^2 + b_w^2)$, hence $\mathbb E_x\,b_w^2$, over the same class; no other $\mathbf w$ has a smaller value. $\qquad\blacksquare$

The logarithm discounts large misfits, so the likelihood can prefer to miss one feature completely. In the lab a single bright strip gives an average excess of 0.036 under squared error and 0.043 under the likelihood. For periodic rows the two fits coincide. With a *constant* variance output they always coincide.

**Conditions, and where the slogan fails.**

- *Finite data.* V and F are idealisations. The maximum-likelihood variance $\lVert\mathbf y - H\mathbf y\rVert^2/N$ has expectation $\sigma^2(1 - p/N) + \lVert(I - H)\mathbf m\rVert^2/N$: it is inflated only if the squared misfit exceeds $p\sigma^2$. A network that interpolates its training labels *under*-estimates the noise.
- *Other epistemic estimates.* The flat-prior posterior with $\hat\sigma^2$ plugged in is *inflated* by the same factor as $\hat\sigma^2$. The pairs bootstrap resamples the misfit with the points, and for large $N$ gives $\varphi^\top C^{-1}\,\mathbb E[\varphi\varphi^\top(\sigma^2 + b^2)]\,C^{-1}\varphi/N$ with $C = \mathbb E[\varphi\varphi^\top]$. Both react to the misfit; both are of order $1/N$, and $b^2$ is not. For large $N$ they report certainty about a wrong function.
- *Members of different classes, or non-convex training.* If members carry different biases, the spread of those biases appears in the epistemic term. In the lab's reproduction the ensemble's epistemic term in the hard region is a quarter of the squared bias plus variance: too small, and not zero.
- *Labels.* Whether bias should be called epistemic is a definition. It is reducible by a better model, which is the usual criterion.

**The remedy for the aleatoric label is a measurement.** With $n \ge 2$ labels at the same $x$, the variance *within* positions has expectation $\sigma^2$ for any $m$: the model's mean never enters. This is the "pure error" of regression lack-of-fit tests. Repeated frames over a static target give it, for the part of the noise that is redrawn from frame to frame.

> **Why?** A network is made smaller to fit on board. Its reported epistemic uncertainty falls, its aleatoric rises, and a colleague concludes that the sensor is now the bottleneck and proposes a better camera. Which single experiment settles it?

## 4. Result 3: why the two terms can move together

**Assumptions.** **B1** Two classes. Member $j$ has logit $\ell + e_j$ with $\sum_je_j = 0$ and mean square $\tau^2$. **B2** $\tau$ is small.

**Claim.** With $p = \mathrm{sigmoid}(\ell)$, the epistemic term is $I = \tfrac12\,p(1 - p)\,\tau^2 + O(\tau^3)$, and the aleatoric term tends to $H(p)$, a strictly increasing function of $p(1 - p)$. If $\tau$ does not vary with $x$, both orders of the inputs are the order of $p(1 - p)$: to this order of approximation the rank correlation is one.

*Derivation.* $dp/d\ell = p(1 - p)$, so $p_j - \bar p = p(1 - p)e_j + O(\tau^2)$. For two classes $\mathrm{KL}(p_j\,\|\,\bar p) = (p_j - \bar p)^2/\big(2\bar p(1 - \bar p)\big) + O(\lvert p_j - \bar p\rvert^3)$. Averaging over $j$ gives $I$ (Week 1.11). $H$ is symmetric about $\tfrac12$ and increasing on $[0, \tfrac12]$, as is $p(1 - p)$. $\qquad\blacksquare$

A given disagreement in logits is worth little in nats near a corner of the simplex, so both terms shrink there together. The correlation is broken only if $\tau^2$ varies over inputs as strongly as $p(1 - p)$ does. The lab finds both cases: with nearly noise-free labels the rank correlation is at least 0.96, with noisy labels and 2000 examples it is 0.09.

## 5. Credal sets

A **credal set** $\mathcal K$ is a closed convex set of probability distributions, each of them admissible. It yields intervals: $\underline{\mathbb E}[g] = \min_{P \in \mathcal K}\mathbb E_P[g]$, $\overline{\mathbb E}[g] = \max_{P \in \mathcal K}\mathbb E_P[g]$, with $\overline{\mathbb E}[g] = -\underline{\mathbb E}[-g]$. Probability is the case of one element; complete ignorance is the set of all distributions, with every non-trivial event in $[0, 1]$. Neither needs a special convention.

**Claim.** If $\mathcal K$ is the convex hull of $P_1, \dots, P_M$, both expectations are attained at some $P_j$.

*Derivation.* $\mathbb E_{\sum w_jP_j}[g] = \sum_jw_j\mathbb E_{P_j}[g]$ is a weighted average of the $M$ values, hence between the smallest and the largest. $\qquad\blacksquare$

- **Decisions.** Each action gets an interval of expected loss, and intervals can overlap. $\Gamma$-minimax takes the action with the smallest upper expected loss; other criteria return a set of actions. Indecision is part of the answer, as abstention was in Week 1.12.
- **How imprecise?** For one event, the width $\overline P - \underline P$. For several classes the volume of the set is tempting and misleading: a set with a class interval of width 0.7 has volume zero if its extreme points lie on a line (Sale, Caprio & Hüllermeier). The entropy has a lower and an upper value; being concave, it takes its minimum at an extreme point and its maximum possibly inside.
- **Ensembles as credal sets.** The hull of the members' predictions uses the same numbers as their standard deviation. For $M$ independent normal values the expected range is $d_2(M)$ standard deviations, with $d_2 = 2.33$, 3.08 and 3.73 for $M = 5$, 10 and 20. The width therefore grows with $M$; the standard deviation does not. In the lab both order the inputs alike, and under a large shift both go to zero while the error is large.
- **Sets of priors.** Updating every prior in a set gives a set of posteriors. *Credal Bayesian deep learning* (Caprio et al.) builds this with finitely many priors and likelihoods and reports sets of predictions. The set expresses sensitivity to the assumptions that were varied. It contains the truth only if they did.
- **Dilation.** Conditioning can widen every interval, whatever is observed (Seidenfeld & Wasserman; problem P6). Learning something need not reduce imprecision.

## 6. Dempster–Shafer: mass on sets

A **mass function** assigns $m(B) \ge 0$ to subsets $B$ of a frame $\Omega$, with $m(\emptyset) = 0$ and $\sum_Bm(B) = 1$. Mass on $B$ means "the evidence says $B$ and does not say where in $B$". Define

$$\mathrm{Bel}(A) = \sum_{B \subseteq A}m(B), \qquad \mathrm{Pl}(A) = \sum_{B \cap A \ne \emptyset}m(B) = 1 - \mathrm{Bel}(A^c) .$$

**Claim.** If the mass of each $B$ is distributed over the elements of $B$ in any way, the resulting probability satisfies $\mathrm{Bel}(A) \le P(A) \le \mathrm{Pl}(A)$, and both bounds are attained.

*Derivation.* Mass of $B \subseteq A$ ends in $A$; mass of $B$ disjoint from $A$ ends outside; mass of any other $B$ can go either way. Sending all of it out of $A$ gives Bel, all of it into $A$ gives Pl. $\qquad\blacksquare$

A belief function is thus a credal set of a special kind. An interval-valued measurement $[\hat F - \beta, \hat F + \beta]$ whose centre carries random noise is a **random set**, and its belief function treats noise with probability and the bound without.

**Dempster's rule** combines sources taken as independent and reliable:

$$m_{12}(A) = \frac{1}{1 - \kappa}\sum_{B \cap C = A}m_1(B)\,m_2(C), \qquad \kappa = \sum_{B \cap C = \emptyset}m_1(B)\,m_2(C) .$$

**Zadeh's example.** $m_1$: drought 0.99, disease 0.01. $m_2$: healthy 0.99, disease 0.01. Only disease–disease survives, with product $10^{-4}$; $\kappa = 0.9999$, and after normalisation $m_{12}(\text{disease}) = 1$. What both sources nearly excluded becomes certain. Readings differ. Zadeh took it as an objection to the normalisation. Defenders answer that, with fully reliable sources and a complete frame, disease *is* the only hypothesis neither excluded; Bayes' rule with the same numbers as likelihoods agrees; and the fault is in the premise, which $\kappa$ flags. Smets' transferable belief model leaves $\kappa$ on the empty set as an alarm. Discounting each source by 10 % before combining gives drought and healthy a belief of 0.47 each and disease a plausibility of 0.06. In every reading, report $\kappa$ with the result.

## 7. Possibility, and confidence intervals as nested sets

A **possibility contour** is a function $\pi$ with $\sup\pi = 1$; $\Pi(A) = \sup_{t \in A}\pi(t)$ and the necessity is $N(A) = 1 - \Pi(A^c)$. Its cuts $\{\pi \ge \alpha\}$ are nested. Possibility measures are the plausibility functions of evidence that is nested instead of scattered.

**Assumptions.** **N1** $C_\alpha(Y)$, $\alpha \in (0, 1]$, are confidence sets: $P\big(\theta_0 \in C_\alpha(Y)\big) \ge 1 - \alpha$. **N2** They are nested: $C_\alpha \subseteq C_{\alpha'}$ for $\alpha \ge \alpha'$.

**Claim.** Let $\pi_Y(t) = \sup\{\alpha : t \in C_\alpha(Y)\}$, with supremum 0 if there is none. Then (i) $P\big(\pi_Y(\theta_0) \le \alpha\big) \le \alpha$; (ii) $N(C_\alpha) \ge 1 - \alpha$; (iii) for every set $A$ that contains $\theta_0$, $P\big(\Pi_Y(A) \le \alpha\big) \le \alpha$.

*Derivation.* (i) If $\pi_Y(\theta_0) < \alpha'$ then $\theta_0 \notin C_{\alpha'}$, an event of probability at most $\alpha'$. Take $\alpha' \downarrow \alpha$. (ii) If $t \notin C_\alpha$, then by N2 $t \notin C_{\alpha'}$ for $\alpha' \ge \alpha$, so $\pi_Y(t) \le \alpha$, and the supremum over the complement is at most $\alpha$. (iii) $\Pi_Y(A) \ge \pi_Y(\theta_0)$; use (i). $\qquad\blacksquare$

The contour is the p-value of $t$ as a function of $t$, and all the confidence intervals at once are its cuts. For a normal measurement $\pi(t) = 2\Phi(-\lvert t - \hat F\rvert/u)$. Statement (iii) is a guarantee against assigning low possibility to something true, for any $A$ at all. A probability distribution placed on $\theta$ after the fact has no such guarantee for every $A$ (Balch, Martin & Ferson call the failure false confidence). The price is caution: for $\hat F = 1.5$, $u = 0.234$, $\Pi(F < 1) = 0.033$ where the normal distribution says 0.016.

## 8. Result 4: the budget of $F$ with effects known by their bounds

Week 1.6 listed systematic effects, and the document behind such an effect often states a limit and no distribution. Take the mean of 100 pixels: noise $s = 0.0733$; a band-specific relative error within $\pm a = \pm\sqrt3 \times 0.15\,\%$ in each band; a common one within $\pm a_c = \pm\sqrt3 \times 2\,\%$. (The bounds are assumed values, chosen so that the rectangular rule returns the standard uncertainties of Week 1.6.)

**GUM.** A Type B evaluation assigns rectangular distributions, $u = a/\sqrt3$, independent unless stated: $u(\bar F) = \sqrt{0.0733^2 + 0.2198^2 + 0.0300^2} = 0.234$, and $1.96\,u = 0.458$.

**Credal set.** Admit every fixed total bias $\beta$ that the bounds allow, $\lvert\beta\rvert \le \beta_\text{max} = (A + B)\,a + F a_c = 0.538 + 0.052 = 0.590$, plus the noise $\mathcal N(0, s^2)$; and all mixtures over $\beta$.

**Claim.** The smallest symmetric interval whose *lower* probability is 0.95 has half-width $h$ with $\Phi\big(\tfrac{h - \beta_\text{max}}{s}\big) - \Phi\big(\tfrac{-h - \beta_\text{max}}{s}\big) = 0.95$. For $\beta_\text{max} \gg s$, $h \approx \beta_\text{max} + 1.645\,s$.

*Derivation.* The coverage for bias $\beta$ is $c(\beta) = \Phi\big(\tfrac{h - \beta}{s}\big) - \Phi\big(\tfrac{-h - \beta}{s}\big)$, even in $\beta$, with $c'(\beta) = -\tfrac1s\big[\phi\big(\tfrac{h - \beta}{s}\big) - \phi\big(\tfrac{h + \beta}{s}\big)\big] < 0$ for $\beta > 0$, since $\lvert h - \beta\rvert < h + \beta$. The minimum is at $\beta_\text{max}$; a mixture is an average of coverages and cannot be lower. For $\beta_\text{max} \gg s$ the second term vanishes. $\qquad\blacksquare$

| | GUM | Credal set | Random set (belief) |
|---|---|---|---|
| 95 % half-width | 0.458 | 0.711 | 0.734 |
| $P(F > 1)$ for $\bar F = 1.5$ | 0.984 | 0.109 to 1.000 | the same bounds |
| How systematic parts add | in quadrature | linearly | linearly |
| As pixels $\to \infty$ | 0.435 | 0.590 | 0.590 |

The belief function is wider than the credal set ($1.96\,s$ in place of $1.645\,s$) because it also admits a bias that depends on the noise. Lower probabilities depend on which dependences are allowed, and this must be stated.

**Which to use.** The GUM figure is right on average over calibrations in which the errors are spread as assumed and unrelated. In the lab it covers 0.957 there. It covers 0.84 if the two band errors share a cause that drives them apart, and 0.036 for a camera pair at the corner of the bounds. The credal interval covers at least 95 % in each case, and is too wide in most of them. For $K$ independent effects of equal size the ratio of half-widths is $\sqrt{3K}/1.96$ without noise: 1.25 for two effects, 4.8 for thirty. Linear addition is informative for one or two dominant effects with unknown dependence, and describes a conspiracy for thirty. A reasonable report gives the GUM budget and, for the differential effects, the half-width by bounds; a wide gap between the two says that the conclusion rests on an assumed distribution. Here it does: whether $F > 1$ is established cannot be decided from the documents, and the remedy is the measurement of Week 1.7, a non-fluorescent reference in the scene.

> **Why?** Both treatments leave a floor when pixels are averaged, 0.435 and 0.590. What is the difference in what the two floors promise to the owner of one camera pair?

## 9. Theorem, finding or dispute

| Statement | Status |
|---|---|
| Entropy and variance decompositions are identities | theorem (1.11, 3.1) |
| Single labels do not identify a second-order distribution beyond its mean | theorem (section 2), under O1–O2 |
| Bias is counted as aleatoric; capacity lowers one term as it raises the other | theorem under V, M, S1–S3, P, F; approximate for networks |
| Methods capture different and partial sources of epistemic variance; bias inflates aleatoric estimates | argued and shown in experiments by Jiménez, Jürgens & Waegeman; their conclusion is that existing estimates are incomplete, and should be used with that limit understood |
| On ImageNet no tested method gave a practically disentangled pair; estimates from one decomposition have rank correlation 0.78 to 0.99 | finding, Mucsányi, Kirchhof & Oh; the lab reproduces a high correlation for clean labels and not for noisy ones |
| The volume of a credal set is a poor measure beyond two classes | argued with examples and properties by Sale, Caprio & Hüllermeier |
| Credal Bayesian deep learning separates the two better than its baselines | claim of its authors on their case studies; not tested here |
| Whether aleatoric and epistemic are properties of the world or of a model and a question | open. Hüllermeier & Waegeman stress that the distinction depends on the context: features added to the input turn one into the other |
| Whether ignorance needs more than one distribution | open. Walley: yes, a single prior overstates what is known. O'Hagan & Oakley: probability suffices, the difficulty is elicitation |
| Whether Dempster's rule is at fault in Zadeh's example | open, section 6 |

**What remains usable.** Total predictive uncertainty, checked by proper scores and coverage. Disagreement, as a ranking signal judged on the task at hand. Repeated measurements for the noise. Labels such as "within-recipe disagreement" and "residual variance", which say what was computed.

## 10. Worked example

Rows $m(x) = 1.5 + 0.6\sin4\pi x$, $N = 64$ equidistant points, $\sigma^2 = 0.09$, trigonometric polynomials of order $K$ with $p = 2K + 1$. The columns are orthonormal over the design, so the variance of the fitted mean is $\sigma^2p/N$ at every $x$. Order 1 misses the rows, of mean square 0.18.

| | $K = 1$ | $K = 2$ | $K = 8$ |
|---|---|---|---|
| $\mathbb E\,\hat\sigma^2$ | $0.09 + 64 \times 0.18/61 = 0.279$ | 0.090 | 0.090 |
| Variance over noise replicates | 0.0042 | 0.0070 | 0.0239 |
| Over initialisations | 0 | 0 | 0 |
| Posterior with $\hat\sigma^2$ plugged in | 0.0131 | 0.0070 | 0.0239 |
| True mean squared error of the mean | 0.184 | 0.0070 | 0.0239 |

The wrong model has the smallest epistemic term of the three classes under replicates, and an aleatoric term 3.1 times the noise. Its error at the crest of a row is $0.36$ in square. The pairs bootstrap gives $0.27 \times 3/64 = 0.0127$ in the large-$N$ formula (0.0140 in the lab): three times the replicate value and a fourteenth of the truth. The correct class $K = 2$ has an epistemic term equal to its error; so does $K = 8$.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| V, settled variance | Early stopping or interpolation: the variance output can be below the noise |
| M, members share the data | Members trained on separate data sets also show $v_\mathcal D$; still not $b$ |
| S1, convex training | Members land in different minima with different biases; part of the bias becomes visible |
| S2, equal and independent noise | Correlated label errors are not redrawn between points and act like misfit |
| B2, small logit spread | The product form fails; correlation must be measured |
| Truth inside the credal set | Lower and upper probabilities bracket nothing; check containment where the truth is known |
| Independent sources in Dempster's rule | Evidence is counted twice, and beliefs become too sharp |
| Bounds are really bounds | A "limit" that is a two-sigma value makes the credal interval neither safe nor tight |

## 12. Common misconceptions

1. *"The epistemic output is small, so the model is right."* For a class that is too poor it is small because the class is poor.
2. *"Aleatoric means irreducible."* The output contains the squared bias, which a better model removes.
3. *"A credal set is a more honest ensemble."* The hull of an ensemble is the same information, with a width that depends on $M$.
4. *"A rectangular distribution expresses ignorance."* It expresses equal probability for equal lengths, and with independence a statement about the difference.
5. *"Intervals are the safe choice."* They are safe about the bounds given, and with many effects too wide to decide anything.
6. *"The rank correlation is high, so the decomposition failed."* Compare with the correlation of the true quantities: where classes meet, both are high.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Identifiability | expected loss sees only $\mathbb E_{Q^\ast}\theta$ | one label per input |
| Bias in an ensemble | aleatoric $\sigma^2 + b^2 + v_\gamma + v_\mathcal D$; epistemic $v_\gamma$ | V, M |
| Squared error | $\mathbb E\hat\sigma^2 = \sigma^2 + \lVert(I - H)\mathbf m\rVert^2/(N - p)$; variance free of $\mathbf m$, monotone in the class | S1–S3 |
| NLL | excess $b_w(x)^2$; on average at least that of squared error | P, F |
| Entanglement | $I \approx \tfrac12p(1 - p)\tau^2$ | two classes, small $\tau$ |
| Credal set | extremes at extreme points | convex hull of finitely many |
| Belief | $\mathrm{Bel} \le P \le \mathrm{Pl}$ | mass stays in its set |
| Possibility | cuts of $\pi$ are the confidence sets; $P(\pi_Y(\theta_0) \le \alpha) \le \alpha$ | nested, valid sets |
| Bounded bias plus noise | $h \approx \beta_\text{max} + 1.645\,s$ | $\beta_\text{max} \gg s$, bias independent of noise |

- The critique: Jiménez, Jürgens & Waegeman (arXiv:2505.23506); Mucsányi, Kirchhof & Oh (arXiv:2402.19460); Wimmer et al. (UAI 2023); Hüllermeier & Waegeman, Machine Learning 110 (2021). Losses for second-order distributions: Bengs, Hüllermeier & Waegeman (NeurIPS 2022; ICML 2023).
- Credal sets: Walley, *Statistical Reasoning with Imprecise Probabilities*; Sale, Caprio & Hüllermeier (arXiv:2306.09586); Caprio et al. (arXiv:2302.09656). Dilation: Seidenfeld & Wasserman, Annals of Statistics 21 (1993).
- Belief functions: Shafer, *A Mathematical Theory of Evidence*; Zadeh's review of it in AI Magazine (1984); Smets & Kennes, *The transferable belief model*, Artificial Intelligence 66 (1994).
- Possibility: Dubois & Prade, *Possibility Theory*; Martin & Liu, *Inferential Models*; Balch, Martin & Ferson, Proceedings of the Royal Society A 475 (2019).
- Metrology: JCGM 100:2008 (GUM), Type B evaluation; Ferson & Ginzburg and O'Hagan & Oakley, both in Reliability Engineering & System Safety (1996 and 2004), for the two sides of the dispute.
- Lack of fit and pure error: Draper & Smith, *Applied Regression Analysis*.
- Numbers of this week: `tests/test_solutions.py` in this folder.
