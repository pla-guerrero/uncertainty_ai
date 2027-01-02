# Week 4.12 — Reliable geospatial and vision foundation models

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $h$ a pretrained encoder with weights $\psi$; $h(x) \in \mathbb R^p$ the **embedding** of an input $x$; $\mathbf z$ the embedding after each coordinate has been standardised with the mean and standard deviation of the $n$ labelled tiles; $Z$ the $n \times p$ matrix of the $\mathbf z_i$, whose columns sum to zero; $S = Z^\top Z/n$; $b$, $\mathbf w$ intercept and weights of the **last layer** (or head, or linear probe); $a$ prior precision; $\sigma$ noise of the head; $s(\cdot)$ the logistic function; $f$ a logit with mean $m$ and variance $v$; $D_a^2$ a squared distance in embedding space; $d_\text{TV}$ total variation (Week 2.12); $P$, $\tilde P$ the distributions of home and of a new region.

## 1. The problem

A foundation model is an encoder trained by somebody else, on many unlabelled images, and used for tasks its makers did not have in mind. The common way to use it with few labels is to freeze it and fit a linear layer on top. That reduces the Bayesian part of the problem to regression with known features, which is solved. The question of the week is what the solution is worth. It is exact about the weights of the last layer. It knows nothing about what the encoder has discarded, nothing about the encoder's own uncertainty, and nothing about the relation between embedding and label in a region without labels. Each of these three omissions can be stated precisely.

## 2. Result 1: the last layer is exact, and its uncertainty is a distance

**Assumptions.** **A1** The encoder is fixed and was not fitted to the labels used here. **A2** $y_i = b + \mathbf z_i^\top\mathbf w + \varepsilon_i$, $\varepsilon_i \sim \mathcal N(0, \sigma^2)$ independent, $\sigma$ known. **A3** Flat prior on $b$, $\mathbf w \sim \mathcal N(0, a^{-1}I)$, $a > 0$.

**Claim.** (a) The Laplace approximation of Week 1.14 is the exact posterior: $b$ and $\mathbf w$ are independent, $b \sim \mathcal N(\bar y, \sigma^2/n)$, $\mathbf w \sim \mathcal N(\mathbf m, V)$ with

$$V = \Big(aI + \frac{Z^\top Z}{\sigma^2}\Big)^{-1}, \qquad \mathbf m = \frac{VZ^\top\mathbf y}{\sigma^2}, \qquad y_\ast \sim \mathcal N\big(\bar y + \mathbf z_\ast^\top\mathbf m,\ \sigma^2 + u_\text{ep}^2\big), \quad u_\text{ep}^2 = \frac{\sigma^2}n + \mathbf z_\ast^\top V\mathbf z_\ast .$$

(b) $u_\text{ep}^2 = \dfrac{\sigma^2}n\big(1 + D_a^2(\mathbf z_\ast)\big)$ with $D_a^2(\mathbf z) = \mathbf z^\top\Big(S + \dfrac{a\sigma^2}nI\Big)^{-1}\mathbf z$.

*Derivation.* (a) The negative log posterior is, up to a constant,

$$g(b, \mathbf w) = \frac1{2\sigma^2}\sum_i(y_i - b - \mathbf z_i^\top\mathbf w)^2 + \frac a2\lVert\mathbf w\rVert^2 .$$

It is a quadratic function, so its second-order Taylor expansion about the minimum has no remainder, and the normal density of the Laplace approximation is the posterior. The gradient is $\partial g/\partial b = -\sum_i(y_i - b - \mathbf z_i^\top\mathbf w)/\sigma^2$ and $\partial g/\partial\mathbf w = -Z^\top(\mathbf y - b\mathbf 1 - Z\mathbf w)/\sigma^2 + a\mathbf w$. Since $Z^\top\mathbf 1 = 0$, the first vanishes at $b = \bar y$ and the second at $(Z^\top Z/\sigma^2 + aI)\mathbf w = Z^\top\mathbf y/\sigma^2$. The second derivatives are $n/\sigma^2$ for $b$, $Z^\top Z/\sigma^2 + aI$ for $\mathbf w$, and $\mathbf 1^\top Z/\sigma^2 = 0$ for the mixed block. The covariance is the inverse of this block-diagonal matrix. A new observation is $b + \mathbf z_\ast^\top\mathbf w + \varepsilon_\ast$, a sum of three independent normal variables.

(b) $V = \big(\tfrac n{\sigma^2}S + aI\big)^{-1} = \tfrac{\sigma^2}n\big(S + \tfrac{a\sigma^2}nI\big)^{-1}$. Insert into $u_\text{ep}^2$. $\qquad\blacksquare$

**What it means.**

- The word "Laplace" promises an approximation; for regression there is none. The approximation is A1 and A2. $a$ and $\sigma$ are set by the evidence (Week 1.9), or by held-out data.
- $D_0^2$ is the squared Mahalanobis distance from the labelled tiles. **Last-layer uncertainty and a Mahalanobis detector on the same embedding are one quantity**, with the same ranking. Agreement between them is not confirmation.
- The distance is to the *labelled* tiles. The pretraining set does not appear.
- Scale: for $a \to 0$ the mean of $D^2$ over the fitting tiles is $p$ (the trace of $S^{-1}S$). Epistemic variance equals the noise variance only at $D^2 = n - 1$.

**Detector and uncertainty are on different scales.** With $n = 400$ and $p = 32$, if the embeddings were normal, a tile with $D^2 = 53.5$ would be beyond the 99 % point of home tiles and would be flagged. Its predictive standard deviation is larger than $\sigma$ by a factor $\sqrt{1 + 54.5/400} = 1.066$. The width reports how well 400 labels determine 33 numbers, *if the relation is linear everywhere*. With more home labels $u_\text{ep}$ shrinks like $1/\sqrt n$, and the tile is as strange as before.

> **Why?** A head has $\sigma = 0.44$ while the labels are known to have a noise of 0.15. The model calls $\sigma$ "aleatoric". What is it made of, and which part would stay the same in another region?

## 3. Result 2: classification, the Gaussian and the probit correction

**Assumptions.** A1, and **A4** $P(y = 1 \mid \mathbf x) = s(\boldsymbol\phi^\top\mathbf w)$, $\boldsymbol\phi = (1, \mathbf z^\top)^\top$, $\mathbf w \sim \mathcal N(0, A^{-1})$ with $A$ diagonal and positive.

**Claim.** (a) The Laplace approximation is $\mathcal N(\hat{\mathbf w}, H^{-1})$ with $H = A + \sum_i p_i(1 - p_i)\boldsymbol\phi_i\boldsymbol\phi_i^\top$, $p_i = s(\boldsymbol\phi_i^\top\hat{\mathbf w})$; the mode is unique. (b) With $m = \boldsymbol\phi_\ast^\top\hat{\mathbf w}$ and $v = \boldsymbol\phi_\ast^\top H^{-1}\boldsymbol\phi_\ast$,

$$P(y_\ast = 1) = \int s(f)\,\mathcal N(f; m, v)\,df \approx s\Big(\frac m{\sqrt{1 + \pi v/8}}\Big) .$$

(c) The answered class is that of the mode, and the confidence is not larger than that of the mode. Along a ray $\boldsymbol\phi_\ast = t\mathbf u$, $t \to \infty$, it tends to $s\big(\sqrt{8/\pi}\,\lvert\mathbf u^\top\hat{\mathbf w}\rvert/\sqrt{\mathbf u^\top H^{-1}\mathbf u}\big) < 1$, while the confidence of the mode tends to 1 (if $\mathbf u^\top\hat{\mathbf w} \ne 0$).

*Derivation.* (a) $-\log p(y \mid f) = \log(1 + \mathrm e^f) - yf$ has first derivative $s(f) - y$ and second derivative $s(f)(1 - s(f)) > 0$. With $f_i = \boldsymbol\phi_i^\top\mathbf w$ linear in $\mathbf w$, the chain rule gives $H$, which is positive definite because $A$ is: the function is strictly convex. (b) Replace $s(f)$ by $\Phi(\lambda f)$ with the same slope at 0: $\tfrac14 = \lambda/\sqrt{2\pi}$, so $\lambda^2 = \pi/8$. For $\varepsilon \sim \mathcal N(0, 1)$ independent of $f$, $\Phi(\lambda f) = P(\varepsilon \le \lambda f \mid f)$, hence

$$\int\Phi(\lambda f)\,\mathcal N(f; m, v)\,df = P(\varepsilon - \lambda f \le 0) = \Phi\Big(\frac{\lambda m}{\sqrt{1 + \lambda^2v}}\Big),$$

since $\varepsilon - \lambda f \sim \mathcal N(-\lambda m, 1 + \lambda^2v)$. Replace $\Phi(\lambda\,\cdot)$ by $s(\cdot)$ again. (c) The divisor is at least 1 and positive, so sign and order are kept. On the ray $m = t\,\mathbf u^\top\hat{\mathbf w}$ and $v = t^2\,\mathbf u^\top H^{-1}\mathbf u$; divide numerator and denominator by $t$. $\qquad\blacksquare$

- The two functions differ by at most 0.018, and the two replacements partly compensate: for $m = 2$, $v = 3$ the formula gives 0.795, quadrature 0.794, the mode 0.881. In the lab the largest error is 0.039, at $v$ of several hundred.
- Part (c) is the mechanism of Kristiadi, Hein & Hennig: a little Bayes prevents arbitrarily high confidence far away. It bounds the confidence. It does not correct an answer.
- The approximation in (a) needs a likelihood that is roughly parabolic. Features that separate the labelled tiles perfectly, typical for an encoder that was trained on those same labels, give a likelihood without a maximum and a posterior shaped by the prior. In the lab $v$ then reaches several hundred and the predictive is under-confident at home.

## 4. Result 3: what freezing leaves out

**Assumptions.** **C1** $h$ is a fixed function. **C2** Second moments exist.

**Claim.** (a) If $h(x) = h(x')$, then every head, every prior on it, every last-layer posterior and every score computed from the embedding give the same output for $x$ and $x'$. (b) The mean squared error at home of any function of the embedding is at least

$$\mathbb E\,\mathbb V[Y \mid h(X)] = \mathbb E\,\mathbb V[Y \mid X] + \mathbb E\,\mathbb V\big[\mathbb E[Y \mid X] \,\big|\, h(X)\big] .$$

(c) If $\tilde P$ changes $x$ but leaves the distribution of $h(X)$ as it was, every detector on the embedding has AUROC $\tfrac12$, whatever happens to the labels. (d) With a distribution $p(\psi \mid \cdot)$ over encoders, $\mathbb V[y_\ast] = \mathbb E_\psi\mathbb V[y_\ast \mid \psi] + \mathbb V_\psi\mathbb E[y_\ast \mid \psi]$; the frozen analysis reports the bracket of the first term at one $\psi$ and omits the second.

*Derivation.* (a) Each of them is a function of $h(x)$ (and of the training data, which are the same). (b) The best predictor from $h(X)$ is $\mathbb E[Y \mid h(X)]$ with error $\mathbb E\,\mathbb V[Y \mid h(X)]$. Because $h(X)$ is a function of $X$, the law of total variance conditional on $h(X)$ reads $\mathbb V[Y \mid h(X)] = \mathbb E\big[\mathbb V[Y \mid X] \mid h(X)\big] + \mathbb V\big[\mathbb E[Y \mid X] \mid h(X)\big]$; take expectations. (c) Apply Result 4(b) of Week 3.7 with $h(X)$ in the place of the input. (d) Law of total variance. $\qquad\blacksquare$

**Feature collapse** is the case of (a) in which $x$ and $x'$ differ in something the task needs. Its two faces:

- *At home it looks like noise.* The second term in (b) enters the fitted $\sigma$. Intervals are wide and have the right coverage. Nothing looks wrong unless $\sigma$ is compared with the known uncertainty of the labels or with another predictor on the input.
- *Under shift it is an unreported bias.* If the discarded quantity changes its mean, the prediction stays, and so do its variance, the distance and the conformal width.

Week 3.6 treated networks trained on the task, and a constraint that prevents collapse during training. With a frozen encoder that decision was made by others. The next result says which directions are at risk.

## 5. Result 4: reconstruction keeps variance, not relevance

**Assumptions.** **R1** $x$ has mean zero and covariance $C$ with eigenvalues $\lambda_1 \ge \dots \ge \lambda_q$ and eigenvectors $\mathbf e_i$. **R2** The encoder is linear, $h(x) = U^\top x$ with $K$ orthonormal columns, and is chosen to minimise $\mathbb E\lVert x - UU^\top x\rVert^2$.

**Claim.** The minimum is $\sum_{i > K}\lambda_i$, attained by the leading $K$ eigenvectors. Labels play no role: a quantity that moves $x$ along a discarded eigenvector is collapsed, however important it is.

*Derivation.* $\mathbb E\lVert x - UU^\top x\rVert^2 = \mathrm{tr}\,C - \mathrm{tr}(U^\top CU)$, and $\mathrm{tr}(U^\top CU) = \sum_i\lambda_ic_i$ with $c_i = \lVert U^\top\mathbf e_i\rVert^2$. Each $c_i$ lies in $[0, 1]$ (the squared length of a projection of a unit vector), and $\sum_ic_i = \lVert U\rVert_F^2 = K$. A weighted sum with these constraints is largest if the whole weight sits on the $K$ largest $\lambda_i$. $\qquad\blacksquare$

**Worked case: fluorescence in two bands.** $L_\text{out} = E_\text{out}r/\pi + F$, $L_\text{in} = dE_\text{out}r/\pi + F$ with $E_\text{out} = 1200$, $d = 0.40$; $r$ and $F$ independent with standard deviations 0.04 and 0.5. The reflectance moves $(L_\text{out}, L_\text{in})$ by $(15.28, 6.11)$ per standard deviation, the fluorescence by $(0.5, 0.5)$. The leading eigenvector is $(0.928, 0.372)$; the standard deviations along the two eigenvectors are 16.47 and 0.278. An encoder with one output retains 99.97 % of the variance and 0.16 % of the variance of $F$. The two bands together determine $F$ exactly, by the FLD formula. "Explained variance" of 99.97 % and the loss of the measurand are the same fact.

A masked autoencoder is not linear, and this result is an analogy for it, not a theorem. The lab finds the analogue: 32 numbers from a transformer pretrained on three bands, and a head for $F$ with $R^2 = 0.00$ (0.08 with 3000 labels instead of 400), where a regression on six band statistics reaches 0.93. Masking adds a second filter: what cannot be predicted from the other patches brings no reward either. When the third band is replaced by the contrast $L_\text{in} - dL_\text{out}$, standardised like the others, the same pretraining gives $R^2 = 0.88$. Channels and their scaling are a statement about what may be forgotten.

## 6. Result 5: detection in embedding space

**Claim.** For every $h$, $d_\text{TV}\big(P_{h(X)}, \tilde P_{h(X)}\big) \le d_\text{TV}\big(P_X, \tilde P_X\big)$. The ceiling on the AUROC from Week 3.7, $\tfrac12 + \delta - \tfrac12\delta^2$, therefore applies with the smaller $\delta_h$ to every score on the embedding.

*Derivation.* $d_\text{TV}$ is the supremum of $\lvert P(B) - \tilde P(B)\rvert$ over events $B$. Events defined through $h(X)$ have the form $\{x : h(x) \in A\}$, a subset of all events. The ceiling increases with $\delta$ on $[0, 1]$. $\qquad\blacksquare$

An embedding can make detection *easier in practice* (a distance in 32 numbers can work better than one in 768 pixel values; not tested in the lab) and never makes more shifts detectable in principle. Scores in use: Mahalanobis distance, and the distance to the $k$-th nearest labelled tile, which needs no single centre (Sun et al.). In the lab they agree within 0.02. Region C, which was *in* the pretraining set, has AUROC 0.96 and the largest error; the orchards, which were not, 0.99 and a smaller error. Detection is not damage (Week 3.7), and the pretraining set is not the reference that matters for a head.

**Representation uncertainty** is the attempt to attach an uncertainty to the embedding itself, before any task. Kondylatos et al. pretrain such uncertainties on large EO data sets and report in their abstract that they generalise to unseen locations and target granularities, which uncertainties pretrained on natural images do not do as strongly, and that they align with task-specific uncertainties downstream. By Result 3, such a quantity can report what makes an *image* ambiguous to the encoder; whether the encoder kept what a *new task* needs depends on the task and has to be tested with labels.

## 7. Calibration under geographic shift

**Conformal coverage is a home guarantee.** With the threshold $\hat q$ fixed on home scores, coverage in region $r$ is $G_r(\hat q)$, where $G_r$ is the distribution of the score there. If the standardised error in a region is $\mathcal N(\beta, \tau^2)$ instead of $\mathcal N(0, 1)$, the coverage is $\Phi\big((\hat q - \beta)/\tau\big) - \Phi\big((-\hat q - \beta)/\tau\big)$. For region C of the lab, in LAI units: half-width 0.947, bias 1.239, scatter about the bias 0.763 give 0.349; observed 0.346. More home tiles make $\hat q$ more precise and change nothing in this calculation.

**Reliability.** $\text{ECE} \ge \lvert\text{accuracy} - \text{mean confidence}\rvert$, because the sum of absolute bin differences is at least the absolute value of their sum. Equality holds if the deviation has one sign in all bins. In region C the frozen head has accuracy 0.610 and mean confidence 0.935, and ECE 0.325: overconfident in every bin. The reliability diagram pooled over regions can hide this; draw it per region (Week 2.9).

**What restores a guarantee.** (i) *Labels in the region.* Calibrating per region (Week 2.12) needs $\lceil(n_r + 1)(1 - \alpha)\rceil \le n_r$: at least 9 labelled, exchangeable tiles for a finite 90 % interval, and many more for a stable one. (ii) *Many regions.* **Claim:** if $J$ calibration regions and the new one are exchangeable, and one labelled tile is drawn at random from each, the split-conformal interval from these $J$ scores covers a random tile of the new region with probability at least $1 - \alpha$, for a head fitted on other data. *Derivation:* one tile per region gives $J + 1$ exchangeable scores; apply the quantile lemma of Week 2.11. $\qquad\blacksquare$ The guarantee averages over regions, it needs $J \ge 9$ for 90 %, and a thousand tiles from one region count as one. (iii) *Likelihood-ratio weights* (Week 2.12) if supports overlap, which an AUROC near 1 tells you they hardly do.

> **Why?** An encoder has seen the whole Earth in pretraining. Somebody concludes that no region is out of distribution for it. Where is the error?

## 8. Abstention

Three kinds of signal are available: the task's predictive uncertainty, a distance in embedding space, a distance in physical inputs. SHRUG-FM combines all three with a shallow decision tree and reports lower risk on the retained samples than single signals, on burn scars, floods and landslides. The results above say what each can contribute. The first two share a large part, by Result 1(b). The third is the one that can see what the encoder has collapsed: for region E, which differs only in fluorescence, the embedding has AUROC 0.51 and the band statistics 0.70. None of them sees a changed relation (Week 3.7).

In the lab, for the stress class on a mixture of four regions with an error of 0.26:

| Signal | Error in the best quarter | Error in the best half | Share of regions C and D in the best half |
|---|---|---|---|
| confidence of the mode | 0.225 | 0.208 | 0.60 |
| confidence of last-layer Laplace | 0.083 | 0.153 | 0.48 |
| Mahalanobis distance in the embedding | 0.159 | 0.163 | 0.11 |
| largest home rank of the last two and the input distance | 0.084 | 0.153 | 0.12 |

The variance of the last layer leaves the answers as they are and the ECE still high, and makes the ranking usable: confident errors far from the labelled tiles lose their rank. The fused score was not better than Laplace alone here.

## 9. Two controls, and a small reproduction

Conformal coverage of the nominal 90 % interval for LAI; range over three runs (encoder and training seeds).

| Extractor | Home | C dry | D orchard | Factor needed at home (1.64 expected) |
|---|---|---|---|---|
| frozen | 0.90–0.93 | 0.19–0.35 | 0.23–0.65 | 1.69 |
| fine-tuned on 400 tiles | 0.91–0.93 | 0.45–0.59 | 0.40–0.66 | 2.02 |
| from scratch on 400 tiles | 0.91–0.92 | 0.52–0.86 | 0.64–0.87 | 6.45 |

- Fitting features and head on the same labels violates A1. The head then sees small residuals: $\sigma = 0.116$ where the error is 0.46. Conformal calibration on other tiles repairs this, at home.
- In this lab the pretrained encoder was *not* the robust one. It has 19 232 parameters and was trained on 5000 synthetic tiles. This shows that robustness does not follow from pretraining as such; it says nothing about how large models compare.
- Across three pretraining seeds, the spread of the prediction in C is 0.40, the last-layer term 0.32, and 1.53 would be needed.

**Against Lehmann et al.** Their abstract reports, for 16 frozen encoders, that all degrade with corruption, that temperature scaling and deep ensembles do not counteract it, that a Gaussian-process probe about halves the ECE under severe cloud and triples it on clean data, and that abstention by confidence misses the confidently wrong. In the lab, with one encoder and synthetic haze: accuracy falls for all three extractors; temperature scaling changes the ECE by 0.01 or less; the Gaussian-process probe costs a factor of 1.6 on clean tiles and helps under severe haze only, at the end by answering "one half"; under severe haze the confident half is worse than the average. These are illustrations of mechanisms and no evidence about the paper's encoders.

## 10. Worked example

$n = 400$, $p = 32$, $\sigma = 0.44$, $a \to 0$.

1. An average labelled tile, $D^2 = 32$: $u_\text{ep} = 0.44\sqrt{33/400} = 0.126$; predictive standard deviation 0.458.
2. A tile with $D^2 = 250$: $u_\text{ep} = 0.44\sqrt{251/400} = 0.349$; predictive 0.561. With 4000 home labels and the same $S$: 0.110.
3. Classification, $m = 2$, $v = 3$: $\sqrt{1 + 3\pi/8} = 1.476$, $s(1.355) = 0.795$ against $s(2) = 0.881$. Ten times farther along the same ray, $m = 20$, $v = 300$: at most $s\big(2\sqrt{8/3\pi}\big) = 0.863$, where the mode says 1.000.
4. Collapse: the head for $F$ predicts the home mean with $\sigma = 0.5$; 90 % half-width 0.822. At home it covers 90 %. In a region where $F$ is lower by 1 with the same spread: $\Phi(3.645) - \Phi(0.355) = 0.361$, with unchanged width, unchanged distance and AUROC $\tfrac12$.

## 11. What breaks, and common misconceptions

| Assumption | If it fails |
|---|---|
| A1, encoder not fitted to these labels | $\sigma$ and $u_\text{ep}$ too small; separable classes; calibrate on other tiles |
| A2, linear in the embedding, everywhere | Bias in regions off the labelled cloud; $u_\text{ep}$ does not contain it |
| A2, independent noise | Neighbouring tiles are correlated: the effective $n$ is smaller, split by field or flight |
| C1, needed information kept | Result 3: compare with a physical baseline on the input |
| Inputs as in pretraining | Other bands, units or ground sampling distance move every tile |

1. *"Laplace plus Mahalanobis are two checks."* One (Result 1).
2. *"Good coverage at home shows that the features are good."* It shows that $\sigma$ is honest. A constant prediction has good coverage.
3. *"The region was in the pretraining data, so it is in distribution."* For the encoder. The head has never seen it.
4. *"Freezing avoids overconfidence."* It avoids fitting the features to the labels. Region C has coverage 0.35.
5. *"Low ECE under severe corruption means robustness."* A model that says one half and is right half of the time has ECE 0.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Last layer, regression | exact posterior; $u_\text{ep}^2 = \tfrac{\sigma^2}n(1 + D_a^2)$ | fixed features, normal noise |
| Last layer, classification | $s\big(m/\sqrt{1 + \pi v/8}\big)$; same class; confidence bounded below 1 | roughly parabolic log likelihood |
| Freezing | functions of $h(x)$ cannot separate inputs with equal embedding; collapse enters $\sigma$ at home and is bias elsewhere | $h$ fixed |
| Linear reconstruction | keeps the leading eigenvectors | linear encoder, squared error |
| Embedding-space detection | $\delta_h \le \delta$ | any $h$ |
| Regions | per region $n_r \ge 9$; or $J \ge 9$ exchangeable regions, for 90 % | exchangeability |

- Reading list, of which only the abstracts were consulted for these notes: Lehmann et al. (arXiv:2608.16614); Kondylatos et al. (arXiv:2503.07082); Gonzalez-Calabuig et al., SHRUG-FM (arXiv:2511.10370); Papamarkou et al. (arXiv:2402.00809), a position paper that argues for Bayesian deep learning beyond predictive accuracy and for combining it with foundation models.
- The Gaussian approximation and the probit formula: Bishop, *Pattern Recognition and Machine Learning*, chapter 4; MacKay, Neural Computation 4 (1992). Bounded confidence: Kristiadi, Hein & Hennig (arXiv:2002.10118). Last-layer Laplace in software: Daxberger et al. (arXiv:2106.14806).
- Nearest-neighbour detection: Sun et al. (arXiv:2204.06507). Principal components: Bishop, chapter 12. Masked autoencoders: He et al. (arXiv:2111.06377).
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (simulated) in this folder.
