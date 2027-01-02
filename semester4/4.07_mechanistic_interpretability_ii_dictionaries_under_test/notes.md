# Week 4.7 — Mechanistic interpretability II: dictionaries under test

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 15. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf x \in \mathbb R^n$ an activation vector; $D \in \mathbb R^{n \times m}$ dictionary (decoder) with columns $\mathbf d_j$, the **atoms**; $\mathbf z \in \mathbb R^m$ code, its entries the **latents**; $\mathbf b_d$ an offset; $S$ the active set $\{j: z_j \ne 0\}$; $D_S$ the columns in $S$; $G_S = D_S^\top D_S$; $b$ prior scale of a code; $\lambda$ penalty; $L_0$ average number of active latents; $K$ a fixed number of them; $\mu$ coherence; $(u)_+ = \max(u, 0)$; EV explained variance; $\varphi_\mathcal N, \Phi_\mathcal N$ standard normal density and distribution function.

## 1. The problem

A sparse autoencoder (SAE) turns an activation vector into a short list of active latents, and the latents are then given names. Two questions are easily confused: does the dictionary *reconstruct* the activations, and are its atoms the *features* the network uses? This week derives what the L1 objective estimates, what it biases, what it cannot identify, and what a dictionary that learned nothing achieves on the same scores. The lab's numbers come from synthetic activations and from small networks trained on synthetic tiles. They illustrate the results and do not transfer to large models.

## 2. What is needed about superposition (from *Mechanistic interpretability I: interventions*)

The hypothesis is that activations are sums of feature directions, $\mathbf x \approx \mathbf b_d + \sum_jz_j\mathbf d_j$, with more features than dimensions ($m > n$) and few of them active at a time. Directions then cannot be orthogonal, and reading a feature with $\mathbf d_j^\top\mathbf x$ picks up interference from the others. This is a hypothesis about the network. An SAE fits this form to any data, whether or not the hypothesis holds.

## 3. Result 1: the L1 sparse autoencoder as MAP estimation

**Assumptions.** **S1** $\mathbf x = \mathbf b_d + D\mathbf z + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \sigma^2I)$, $\sigma$ known. **S2** The codes are independent with a Laplace prior, $p(z_j) = \frac{1}{2b}e^{-|z_j|/b}$; or, for codes that cannot be negative, its one-sided form $p(z_j) = \frac1be^{-z_j/b}$, $z_j \ge 0$. $b$ is known and equal for all $j$. **S3** $D$ and $\mathbf b_d$ have flat priors on an allowed set $\mathcal D$.

**Claim.** The joint mode of dictionary and codes, given $\mathbf x_1, \dots, \mathbf x_N$, minimises
$$\sum_{i=1}^N\Big[\tfrac12\lVert\mathbf x_i - \mathbf b_d - D\mathbf z_i\rVert^2 + \lambda\lVert\mathbf z_i\rVert_1\Big], \qquad \lambda = \frac{\sigma^2}{b},$$
over $D \in \mathcal D$, $\mathbf b_d$ and all $\mathbf z_i$ (with $\mathbf z_i \ge 0$ for the one-sided prior).

*Derivation.* By Bayes' rule $-\log p(D, \mathbf b_d, \mathbf z_{1:N} \mid \mathbf x_{1:N}) = \sum_i\big[-\log p(\mathbf x_i \mid \mathbf z_i, D, \mathbf b_d) - \sum_j\log p(z_{ij})\big] + \text{const}$. By S1 the first term is $\lVert\mathbf x_i - \mathbf b_d - D\mathbf z_i\rVert^2/2\sigma^2$ plus a constant. By S2 the second is $\lVert\mathbf z_i\rVert_1/b$ plus a constant. Multiply by $\sigma^2$, which moves no minimum. $\qquad\blacksquare$

**From codes to an encoder.** An SAE does not optimise $\mathbf z_i$ for each sample. It restricts the codes to $\mathbf z_i = \mathrm{relu}\big(W_e(\mathbf x_i - \mathbf b_d) + \mathbf b_e\big)$ and minimises the same sum over $D$, $W_e$, $\mathbf b_d$, $\mathbf b_e$. This is **amortised** MAP. For a given $D$ its objective is at least that of the exact codes, because it searches a subset; the difference is the amortisation gap (lab A4: 1.841 against 1.795). In the lab the encoder also leaves more latents on, 2.9 against 2.0.

## 4. Result 2: the soft threshold and the shrinkage bias

**Claim (orthonormal atoms).** If $D^\top D = I$ and $\mathbf a = D^\top(\mathbf x - \mathbf b_d)$, the MAP code is $\hat z_j = \mathrm{sign}(a_j)\,(|a_j| - \lambda)_+$; with the one-sided prior, $\hat z_j = (a_j - \lambda)_+$.

*Derivation.* $\lVert\mathbf x - \mathbf b_d - D\mathbf z\rVert^2 = \lVert\mathbf z - \mathbf a\rVert^2 + \text{const}$, where the constant is the part of $\mathbf x - \mathbf b_d$ outside the span of $D$. The problem separates into $\min_z\tfrac12(z - a)^2 + \lambda|z|$, which is strictly convex. For $z > 0$ the derivative $z - a + \lambda$ vanishes at $z = a - \lambda$, which is positive only if $a > \lambda$; the case $z < 0$ is the mirror image. If $|a| \le \lambda$, then $0 \in -a + \lambda[-1, 1]$, the subdifferential at $z = 0$, so zero is the minimiser. For the one-sided prior with $a \le \lambda$ the derivative is non-negative on $z \ge 0$: the minimum is at the edge. $\qquad\blacksquare$

With $W_e = D^\top$ and $\mathbf b_e = -\lambda\mathbf 1$ the SAE encoder *is* this formula. For a general dictionary that encoder is one proximal-gradient step of unit length from $\mathbf z = 0$, and not the minimiser.

**Claim (general atoms).** Let $\hat{\mathbf z}$ be a minimiser for fixed $D$, $S$ its active set, $\mathbf s$ the signs on $S$, $G_S$ invertible. With $\hat{\mathbf z}_S^\text{LS} = G_S^{-1}D_S^\top(\mathbf x - \mathbf b_d)$, the least-squares fit on the same atoms,
$$\hat{\mathbf z}_S = \hat{\mathbf z}_S^\text{LS} - \lambda\,G_S^{-1}\mathbf s .$$
If $S$ and $\mathbf s$ are the true ones, and held fixed, the bias is $\mathbb E[\hat{\mathbf z}_S] - \mathbf z_S = -\lambda G_S^{-1}\mathbf s$.

*Derivation.* On $S$ the objective is differentiable, and stationarity reads $-D_S^\top(\mathbf x - \mathbf b_d - D_S\hat{\mathbf z}_S) + \lambda\mathbf s = 0$. Solve for $\hat{\mathbf z}_S$. Least squares on the true support is unbiased under S1 (Week 1.3). $\qquad\blacksquare$

**Reading it.**

- The bias does not average away: more samples do not reduce it. With orthogonal atoms every active code loses $\lambda$ in size. With $\mathbf d_1^\top\mathbf d_2 = 0.6$, both active and positive, each loses $\lambda/1.6 = 0.625\lambda$; with $-0.6$ each loses $2.5\lambda$.
- The same number does two jobs. $\lambda$ decides *which* atoms are on (it has to exceed noise and interference) and *how much* they are on. A $\lambda$ high enough for the first is harmful for the second.
- Refitting by least squares on $S$ separates the two jobs. In the lab the L1 model explains 0.58 of the variance, and 0.83 after a refit of the same active sets; TopK 0.83 and 0.86.
- At the scale of the prior the relative shrinkage is $\lambda/b = \sigma^2/b^2$: small only if typical codes are large compared with the noise.

**TopK.** With orthonormal atoms, minimising $\tfrac12\lVert\mathbf x - \mathbf b_d - D\mathbf z\rVert^2$ subject to $\lVert\mathbf z\rVert_0 \le K$ keeps the $K$ largest $|a_j|$ *unchanged*: for a given $S$ the error is $\sum_{j \notin S}a_j^2$ plus a constant. The constraint chooses without shrinking. Its price is that $K$ is the same for every sample: with more active features at least one is missed, with fewer a false one is usually added (problem P5). **BatchTopK** fixes the average over a batch instead.

> **Why?** An L1 SAE and a TopK SAE recover the same features but differ by 0.25 in explained variance. A colleague concludes that the L1 dictionary is worse. What should be computed before agreeing?

## 5. Result 3: the scale degeneracy

**Claim.** Let $\mathcal D$ be all matrices, and let an encoder–decoder pair have at least one non-zero code. Then the L1 objective has no minimum at any such pair: $(cD, \mathbf z/c)$ with $c > 1$ is strictly better. As $c \to \infty$ the penalty tends to zero and the objective to the plain reconstruction error. With $\lVert\mathbf d_j\rVert = 1$ for all $j$, or with the penalty $\lambda\sum_j\lVert\mathbf d_j\rVert\,|z_j|$, this direction is removed, and the two fixes are equivalent.

*Derivation.* $(cD)(\mathbf z/c) = D\mathbf z$, and the penalty becomes $\lambda\lVert\mathbf z\rVert_1/c$. The pair is reachable: $\mathrm{relu}$ is positively homogeneous, so $(W_e/c, \mathbf b_e/c)$ produces $\mathbf z/c$. For the second part, write $z_j' = \lVert\mathbf d_j\rVert z_j$ and $\mathbf d_j' = \mathbf d_j/\lVert\mathbf d_j\rVert$. Then $D'\mathbf z' = D\mathbf z$ and $\sum_j|z_j'| = \sum_j\lVert\mathbf d_j\rVert|z_j|$: every pair has an equivalent pair with unit atoms and the same value of the weighted objective. $\qquad\blacksquare$

In the lab the free model ends with atoms 3.5 long and 19 active latents instead of 5.7; it has loosened its own constraint.

**Probabilistic reading.** Under S1 and the two-sided prior, $\mathrm{Cov}(\mathbf x) = 2b^2DD^\top + \sigma^2I$: with $b$ fixed, the length of an atom has observable consequences. The marginal likelihood $p(\mathbf x \mid D)$, with the codes integrated out, therefore does not reward growing atoms without limit. The joint mode does, because it pays for the codes' prior density at one point and ignores the volume. This is the failure of joint modes seen for hierarchical models in Week 1.14. If $b$ is free too, only the product $b\lVert\mathbf d_j\rVert$ matters, and a convention is needed in any treatment.

## 6. Result 4: what a Laplace MAP does not give

**Claim.** One orthonormal atom, one-sided prior, $a = z + \varepsilon$, $h = (a - \lambda)/\sigma$. The posterior is $\mathcal N(a - \lambda, \sigma^2)$ cut off at $z \ge 0$. Its mode is $(a - \lambda)_+$, its mean $\sigma\,[h + R(h)]$ and its variance $\sigma^2\,[1 - R(h)(h + R(h))]$ with $R = \varphi_\mathcal N/\Phi_\mathcal N$. $P(z = 0 \mid a) = 0$ for every $a$.

*Derivation.* $-\frac{(a - z)^2}{2\sigma^2} - \frac zb = -\frac{(z - (a - \sigma^2/b))^2}{2\sigma^2} + \text{const}$ for $z \ge 0$. The moments are those of a normal variable cut off from below. A distribution with a density gives no mass to a point. $\qquad\blacksquare$

- **No uncertainty.** For $\sigma = b = 1$ and $a = 1$ the MAP is 0; the posterior has mean 0.80 and standard deviation 0.60. The MAP is zero for 54 % of the data the model generates.
- **No probability of being off.** The zero comes from the point estimate. To say "off with probability 0.95", the prior needs an atom at zero (spike and slab).
- **No Laplace approximation either.** The approximation of Week 1.14 needs an interior, smooth mode (conditions L1 and L2 there). At $\hat z = 0$ the mode sits on the edge or on the kink. The Laplace *prior* and the Laplace *approximation* share only the name.
- **Not the best estimate.** Averaged over the prior, the root mean square error is 0.82 for the MAP and 0.64 for the posterior mean (Week 1.12: the mean minimises squared loss).
- **Not a model of rare features.** Draws from the exponential prior carry 42 % of their energy in the largest 5 %; the rest is spread over codes that are on. The prior is chosen because its mode is sparse and the problem in $\mathbf z$ is convex.
- **Nothing about the dictionary.** $D$ is a point estimate as well. Repeating the training with other seeds shows part of its variability; it is not a posterior (Week 3.5).

## 7. Result 5: when the features are identifiable

The objective is convex in $\mathbf z$ for fixed $D$ and not jointly. Three separate questions have different answers.

**(a) Known dictionary.** Coherence $\mu = \max_{i \ne j}|\mathbf d_i^\top\mathbf d_j|$, unit atoms, no noise.

**Claim.** If $\mathbf x = D\mathbf z$ with $\lVert\mathbf z\rVert_0 < \tfrac12(1 + 1/\mu)$, then $\mathbf z$ is the unique sparsest code of $\mathbf x$.

*Derivation.* Take $p$ atoms with $(p - 1)\mu < 1$. Their Gram matrix has unit diagonal and off-diagonal row sums at most $(p-1)\mu < 1$, so by Gershgorin's theorem it is non-singular and the atoms are independent. Suppose $D\mathbf z' = D\mathbf z$ with $\lVert\mathbf z'\rVert_0 \le \lVert\mathbf z\rVert_0$. Then $\mathbf z - \mathbf z'$ has $p < 1 + 1/\mu$ non-zeros and lies in the null space of $D$, which independence allows only for $\mathbf z' = \mathbf z$. $\qquad\blacksquare$

Under the same condition the minimum-L1 solution finds this code (Donoho & Elad; Gribonval & Nielsen). Coherence cannot be made small at will: $\mu \ge \sqrt{(m - n)/(n(m - 1))}$, the Welch bound. For $n = 100$, $m = 3200$ that is 0.098, so the guarantee can cover at most 5 active atoms, for any dictionary. It is sufficient, not necessary: in lab A2 it covers one atom, and three are found.

**(b) Unknown dictionary, no noise.** Hillar & Sommer: if any $2k$ atoms are independent, and for *every* set of $k$ atoms there are at least $k + 1$ codes with randomly drawn values, then with probability one any other $k$-sparse factorisation of the data is the same up to **permutation and scaling**. For $m = 64$, $k = 3$ that is 166 656 samples. The theorem is about the existence of another solution; it does not promise that training finds the right one, and it says nothing about noise.

**(c) The L1 objective.** Wu & Yu give a condition, combining coherence and sparsity, for the true dictionary to be a *local* minimum of the expected L1 objective, for complete dictionaries ($m = n$) without noise. Overcomplete SAEs are outside it.

**A failure that no amount of data repairs.** If features 1 and 2 are always on together in a fixed ratio, the data contain only their sum. L1 prefers the merged atom: $\lVert z_1\mathbf d_1 + z_2\mathbf d_2\rVert \le |z_1| + |z_2|$ by the triangle inequality. For orthogonal atoms and equal codes the costs are 1.41 and 2. With spare atoms this pays even if the two are together only sometimes (problem P4): the objective rewards short descriptions, and a frequent combination has a shorter one.

> **Why?** The condition "every set of $k$ atoms occurs" sounds like a technicality. Translate it into a statement about the training data of an EO embedding, and give a pair of features for which it fails.

## 8. Result 6: what a dictionary that learned nothing achieves

Take $m$ independent random unit atoms, $\mathbf x$ with uniformly random direction, and for each sample the best single atom with a non-negative code.

**Claim.** The expected fraction of $\lVert\mathbf x\rVert^2$ explained is
$$\int_0^1\big(1 - F(t)^m\big)\,dt, \qquad F(t) = \tfrac12 + \tfrac12I_t\big(\tfrac12, \tfrac{n-1}2\big),$$
with $I_t$ the regularised incomplete beta function. The first principal component of such data explains $1/n$.

*Derivation.* The best code on atom $j$ is $(\mathbf d_j^\top\mathbf x)_+$, which explains the fraction $(c_j)_+^2$ with $c_j$ the cosine. For a random direction $c_j^2 \sim \mathrm{Beta}(\tfrac12, \tfrac{n-1}2)$ with either sign equally likely, so $P((c_j)_+^2 \le t) = F(t)$. Given $\mathbf x$ the $c_j$ are independent, the maximum has distribution $F^m$, and the mean of a variable on $[0, 1]$ is the integral of $1 - F^m$. For isotropic data each direction carries $1/n$ of the variance. $\qquad\blacksquare$

For $n = 32$ and $m = 64$: 0.168 against 0.031; for $m = 256$: 0.232. Nothing was learned. The gain comes from **choosing per sample**, and the chosen index, up to $\log_2m$ bits, is not counted by $L_0$. So "better than PCA at the same $L_0$" is no evidence of features when the activations are close to isotropic. When a few directions carry the variance the order reverses: in lab B six principal components explain 0.987 and the frozen TopK dictionary 0.71.

The same argument gives the chance level of recovery scores: the expected best cosine of a fixed direction with $m$ random atoms is $\int_0^1(1 - F(c^2)^m)\,dc$, which is 0.40 for $n = 32$, $m = 64$ and 0.48 for $m = 256$. A mean best cosine of 0.5 is close to nothing. A threshold of 0.9 is practically never passed by chance here.

## 9. Transcoders and attribution graphs

A **transcoder** has the form of an SAE and another target: it reads the input of an MLP layer and predicts that layer's *output*, $\min\tfrac12\lVert\mathrm{MLP}(\mathbf x) - \mathbf b_d - D\mathbf z(\mathbf x)\rVert^2 + \lambda\lVert\mathbf z\rVert_1$ (Dunefsky, Chlenski & Nanda). It approximates a computation, not a vector, and an atom is an effect rather than a component. A **cross-layer transcoder** (Ameisen et al.) lets a feature read at one layer and write to the MLP outputs of that layer and of all later ones.

In an **attribution graph** for one prompt, attention patterns and normalisation factors are frozen at their values, and the part of each MLP output that the transcoder misses enters as an **error node**. Everything between two features is then linear: the input to feature $t$ before its nonlinearity is a sum over sources, $u_t = \sum_sz_s\,(\mathbf w_t^\top A_{s \to t}\,\mathbf d_s) + \text{error terms} + \text{const}$, with $A_{s \to t}$ the frozen linear map between the layers. Each summand is an edge. The sum is exact for the *replacement* model. Whether the original network computes in the same way is a further claim, which the authors discuss as mechanistic faithfulness, and it is tested by intervening in the original network. The graph does not explain why attention looked where it did. The controls of section 8 can be built for transcoders too; Korznikov et al. did not test them (†, see section 10).

## 10. The evidence of 2025 and 2026

Taken from the abstracts, and where marked (†) from a machine-read copy of the full text.

| Study | What it reports |
|---|---|
| SAEBench, Karvonen et al. | Eight metrics, more than 200 SAEs. Gains on the usual proxy metrics do not reliably become gains in practical use |
| MIB, Mueller et al. | For locating causal variables a supervised method does best; SAE features do no better than neurons |
| AxBench, Wu et al. | On steering and concept detection in two Gemma-2 models, simple baselines beat SAEs: prompting for the first, a difference of class means for the second |
| Korznikov et al. | Synthetic data: 71 % explained variance with 9 % of the features recovered. Real activations: SAEs with randomly fixed directions or activation patterns score 0.87 against 0.90 (interpretability), 0.69 against 0.72 (sparse probing), 0.73 against 0.72 (causal editing). († TopK recovered clearly more synthetic features than the other architectures; the reconstruction of the frozen variants was worse) |
| Benson, Yang & Reichstein | Embeddings AlphaEarth and Tessera: trained SAEs reconstruct best at matched sparsity. Their latents match few reference concepts, and so do those of an SAE with a random decoder, which the authors attribute to sparsity. Trained SAEs leave eight times less variance unexplained († than the random decoder). Two applications are judged not yet reliable |

The studies agree on one point: reconstruction and interpretability scores measure different things. They do not show that dictionaries are useless, nor that a network lacks the features. They show that several scores in use do not test whether features were found.

**The lab.**

- *Synthetic, equal frequencies.* L1 and TopK recover 0.83 and 0.86 of the features, the frozen control none. The best single latent detects a true feature with AUROC 0.86 (TopK), 0.65 (frozen), and a raw neuron already reaches 0.80.
- *Synthetic, 256 features with long-tailed frequencies.* TopK recovers 0.49, BatchTopK 0.13, L1 0.035. Four times longer training takes BatchTopK on one generator from 0.17 to 0.33 and L1 from 0.02 to 0.43, so part of the failure is optimisation. The soft-frozen control explains as much variance as BatchTopK (0.74).
- *Embeddings.* The frozen TopK dictionary matches the trained one on the probe within wide intervals ($0.015 \pm 0.035$ over four networks) and not on reconstruction (0.71 against 0.99). Raw neurons have the best probe score, 0.84 against 0.80.

## 11. Worked example: explained variance can hide the retrieval

Two-band "activations" $(L_\text{in}, L_\text{out})$ of the default scene, with reflectance varying by $\pm0.05$ and fluorescence by $\pm0.5$ (standard deviations, assumed independent). Changes of $r$ move the pair along $\mathbf g = (E_\text{in}, E_\text{out})/\pi = (152.8, 382.0)$, changes of $F$ along $(1, 1)$.

1. The covariance $0.05^2\,\mathbf g\mathbf g^\top + 0.5^2\,\mathbf 1\mathbf 1^\top$ has eigenvalues 423.5 and 0.078. One atom along the first axis explains 99.98 % of the variance.
2. Apply the retrieval $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ to the one-atom reconstruction. Its response to a unit change of $F$ is 0.0010 instead of 1. The fluorescence is gone.

EV weights directions by their variance, and a network may read a direction of small variance, as the retrieval does. This is why the lab also **splices** the reconstruction into the network and scores the output, and why residuals deserve a name (error nodes) instead of being dropped.

## 12. A protocol

1. State the claim: reconstruction, feature recovery, usefulness for a task, or a causal role. Each needs its own test.
2. Match $L_0$. Report EV with and without a refit, and the downstream effect of splicing.
3. Report the same scores for a frozen random decoder *with a trained encoder*, a soft-frozen one, PCA and raw neurons. Add a difference of class means if labels exist.
4. Choose latents on training data, score on other data, and count the candidates.
5. Repeat over seeds *and* networks, and give paired intervals. "Not detected" is not "equal".
6. Prefer causal tests (*interventions*) before naming a mechanism.

## 13. What breaks

| Assumption | If it fails |
|---|---|
| S1, isotropic noise | Errors in low-variance directions are underweighted (section 11); whiten, or weight by what the network reads |
| S2, independent codes | Features that occur together are merged or split |
| S2, one scale $b$ | Weak features are shrunk to zero first; a per-latent threshold is more flexible |
| Active set correct | The bias formula misses selection errors |
| All supports occur | The dictionary is not identified (section 7) |
| Linear features | An atom is a direction; a feature on a circle needs several |
| Training has converged | Low recovery may be unfinished optimisation (lab A5) |

## 14. Common misconceptions

1. *"The SAE reconstructs 99 % of the variance, so it found the features."* In lab A5 a TopK dictionary held near its random start explains as much as a trained BatchTopK one, and both miss most features.
2. *"A latent that is off has been inferred to be absent."* The model behind L1 gives that event probability zero.
3. *"Shrinkage is a training artefact."* It is the exact solution of the stated objective.
4. *"A random decoder that scores well proves the trained one is useless."* It proves that the score does not test learning. On EV the two differ.
5. *"Latents respond to fewer concepts than neurons, so they are monosemantic."* So do the latents of a random dictionary: sparsity is enough.

## 15. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| MAP | $\min\tfrac12\lVert\mathbf x - \mathbf b_d - D\mathbf z\rVert^2 + \lambda\lVert\mathbf z\rVert_1$, $\lambda = \sigma^2/b$ | S1–S3 |
| Soft threshold | $\mathrm{sign}(a)(\lvert a\rvert - \lambda)_+$ | orthonormal atoms |
| Shrinkage | $\hat{\mathbf z}_S = \hat{\mathbf z}_S^\text{LS} - \lambda G_S^{-1}\mathbf s$ | $G_S$ invertible |
| Scale | $(cD, \mathbf z/c)$ lowers the penalty by $c$ | unconstrained atoms |
| Unique sparsest code | $\lVert\mathbf z\rVert_0 < \tfrac12(1 + 1/\mu)$ | $D$ known, no noise |
| Random dictionary | $\int_0^1(1 - F^m)\,dt$ against $1/n$ | isotropic data, one atom |

- SAEs on language models: Bricken et al., *Towards monosemanticity* (2023). Sparse coding with an L1 penalty and unit atoms: Olshausen & Field, Nature (1996), is the origin. TopK: Gao et al. (arXiv:2406.04093). The lasso and its shrinkage: Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, chapter 3.
- Identifiability: Donoho & Elad, PNAS (2003); Gribonval & Nielsen, IEEE Transactions on Information Theory (2003); Hillar & Sommer (arXiv:1106.3616); Wu & Yu (arXiv:1505.04363).
- Transcoders: Dunefsky et al. (arXiv:2406.11944); circuit tracing: Ameisen et al. (2025). Benchmarks and controls: arXiv:2503.09532, 2504.13151, 2501.17148, 2602.14111, 2611.11398.
- Numbers of this week: `tests/` in this folder.
