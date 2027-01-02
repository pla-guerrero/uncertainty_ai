# Solutions — Week 4.7

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The explained variance after a least-squares refit on each model's own active sets, and the recovery or downstream scores. The L1 codes are biased by construction, by $-\lambda G_S^{-1}\mathbf s$, and that bias lowers EV even if every atom and every active set is right. In lab A4 the gap of 0.26 in EV shrinks to 0.025 after the refit, and recovery does not differ detectably. What remains after the refit is a statement about atoms and active sets. If the codes themselves are going to be used as magnitudes, the shrinkage is a real defect of the L1 model; it is a defect of the code, not of the dictionary.

**Section 7.** It says that the training data must contain every combination of features, several times, with varying amplitudes. For EO embeddings that means, for instance, shade on every cover, at every wetness, with and without haze. Real scenes are not like that. Water and "crop row structure" never occur together in a pixel; irrigation and crop type, or soil moisture and recent rain over a whole tile, always do in a small campaign. For a pair that always comes together in a fixed ratio, only the sum is in the data. More pixels of the same campaign do not help; a flight under other conditions does.

---

## P1

(a) $\lambda = 0.36/0.9 = 0.4$. MAP code: $(2.0, 0)$, since $0.3 < 0.4$.

(b) $(2.4, 0)$: with orthonormal atoms least squares returns $a_1$.

(c) Normal with mean $0.3 - 0.4 = -0.1$ and standard deviation $0.6$, cut off at 0. $P(z_2 = 0 \mid \mathbf a) = 0$.

(d) The posterior is spread over $z_2 > 0$ with mean 0.44 and standard deviation 0.34. The mode is at the edge because the density falls from there, not because the edge carries mass. Under this model one may say "$z_2$ is small", for example with a 95 % quantile. "Feature 2 is off" is a statement about the estimate. To make it about the feature, the prior needs an atom at zero; the answer is then a probability that depends on how often the feature is on.

## P2

(a) Assumptions S1–S3 of the notes. $-\log p(D, \mathbf z_{1:N} \mid \mathbf x_{1:N}) = \sum_i\big[\lVert\mathbf x_i - \mathbf b_d - D\mathbf z_i\rVert^2/2\sigma^2 + \lVert\mathbf z_i\rVert_1/b\big] + \text{const}$. Multiply by $\sigma^2$: $\lambda = \sigma^2/b$.

(b) Orthonormal atoms: $\lVert\mathbf x - \mathbf b_d - D\mathbf z\rVert^2 = \lVert\mathbf a - \mathbf z\rVert^2 + \text{const}$, so each $z_j$ minimises $\tfrac12(a_j - z_j)^2 + \lambda|z_j|$. For $z > 0$: $z = a - \lambda$, valid if $a > \lambda$. For $z < 0$: $z = a + \lambda$, valid if $a < -\lambda$. Otherwise zero: the subdifferential $-a + \lambda[-1, 1]$ contains 0 exactly if $|a| \le \lambda$. The function is strictly convex, so the minimiser is unique.

(c) On $S$: $-D_S^\top(\mathbf x - \mathbf b_d) + G_S\hat{\mathbf z}_S + \lambda\mathbf s = 0$. Multiply by $G_S^{-1}$.

(d) $G_S = \begin{pmatrix}1 & \rho\\\rho & 1\end{pmatrix}$ gives $G_S^{-1}(1,1)^\top = (1,1)^\top/(1 + \rho)$. For $\rho = 0.6$ each code loses $0.2/1.6 = 0.125$; for $\rho = -0.6$ each loses $0.2/0.4 = 0.5$. Atoms that point against each other need long codes to produce a short vector, and the penalty falls on the length.

## P3

(a) For $c > 1$, $(cD, \mathbf z/c)$ has the same reconstruction and the penalty $\lambda\lVert\mathbf z\rVert_1/c$, strictly smaller if $\mathbf z \ne 0$ for some sample. So no such pair is a minimiser.

(b) $-\lambda A/c^2 + \omega c = 0$ gives $c = (\lambda A/\omega)^{1/3}$. Value: $\lambda A/c + \tfrac12\omega c^2 = \tfrac32\,\omega^{1/3}(\lambda A)^{2/3}$.

(c) One atom: proportional to $2^{2/3} = 1.59$. Two atoms: $1 + 1 = 2$. The cost is concave in the amount an atom carries, so weight decay rewards putting the use on few atoms. It removes the degeneracy and silently changes the objective. A unit-norm constraint does not do this.

## P4

(a) $\sqrt{448/(64 \times 511)} = 0.117$; $\tfrac12(1 + 1/0.117) = 4.77$: at most 4 active atoms, and only for a dictionary that reaches the bound.

(b) First dictionary: $2q + (1 - q) = 1 + q$. Second: $\sqrt2\,q + (1 - q) = 1 + 0.414\,q$. The third atom pays for every $q > 0$, and it also lowers the number of active atoms from two to one in those samples.

(c) Spare atoms are spent on combinations. A larger dictionary lowers the objective without coming closer to the two features, and the features themselves may be represented less often by their own atoms. Size is a modelling choice which the training loss cannot settle.

## P5

(a) $P(N > 3) = 0.353$ for the binomial with 64 trials and probability $3/64$.

(b) $\mathbb E(N - 3)_+ = 0.656$, so the missed share is $0.656/3 = 0.219$. The same 0.656 slots are filled with false features when fewer than three are on: $0.656/61 = 0.011$ per inactive feature.

(c) $\tfrac12(1 + 0.781 - 0.011) = 0.885$. The lab's trained TopK SAE reaches 0.858. So nearly all of its distance from 1 is the fixed budget, and little is left for the dictionary. The estimate is approximate, because the score is not on/off: a false alarm tends to have a small code, which ranks it below the true detections. BatchTopK moves the budget to where it is needed.

## P6

(a) The random dictionary may pick a different atom for every sample, and the best of 64 cosines is large compared with a typical one; the principal component is fixed, and for isotropic data no fixed direction holds more than $1/n$. The lab's embeddings have 98.7 % of their variance in six directions: PCA uses exactly these, while random atoms in 32 dimensions mostly point elsewhere.

(b) (i) Frozen and soft-frozen random decoders with trained encoders, scored by what the claim says: recovery where the truth is known, otherwise reconstruction and agreement between independent seeds. Agreement between seeds is necessary, not sufficient. (ii) The best raw neuron, the best principal component and a difference of class means, scored by AUROC on held-out data. In the lab the best neuron wins (0.94 against 0.79). (iii) The latents of a frozen SAE at the same $L_0$, scored by concepts per latent. In the lab the two do not differ detectably. (iv) An intervention in the network, compared with interventions of the same size along random directions; no observational score can settle it.

---

## C1

For $a > \lambda$ the mode is interior, the curvature of the negative log posterior is $1/\sigma^2$, and the Laplace approximation is $\mathcal N(a - \lambda, \sigma^2)$: the exact posterior without the cut. It is good when $a - \lambda$ is several $\sigma$, since the mass it puts below zero is $\Phi_\mathcal N(-(a - \lambda)/\sigma)$, half of it for $a$ just above $\lambda$. For $a < \lambda$ the gradient at the mode $z = 0$ does not vanish, condition L1 of Week 1.14 fails, and the quadratic expansion does not describe the density, which falls away from the edge almost exponentially. The sparse part of an SAE's output, which is most of it, is exactly where the approximation does not exist.

## C2

The null standard deviation is $\sqrt{101/30\,000} = 0.058$. The expected largest $|Z|$ of 128 is 2.83, so the best latent is reported with an AUROC of about $0.5 + 2.83 \times 0.058 = 0.66$ (after flipping its sign if necessary). That is above the 0.65 used in the lab as the threshold for "aligned". Remedy: choose on one half and score on the other, as the lab does, or compare with the distribution of the maximum under permuted labels. The same applies to the comparison of 128 latents with 32 neurons: the larger set has more chances.

## C3

It is lost. Reflectance moves the pair along $(152.8, 382.0)$, and this direction carries 99.98 % of the variance if $r$ varies by 0.05 and $F$ by 0.5. Fluorescence moves it along $(1, 1)$, and the retrieval reads precisely the small difference between the bands that the one-atom reconstruction removes: its response to $F$ falls from 1 to 0.0010. This is the differential mode of Week 1.6. The quantity to report is the error of the retrieval applied to the reconstruction, or an explained variance in coordinates weighted by what is read.
