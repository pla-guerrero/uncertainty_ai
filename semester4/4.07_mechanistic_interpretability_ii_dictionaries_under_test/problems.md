# Problems — Week 4.7

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.7`.

**Core (0.5 h, the time in the README): P2, which is the closed-book derivation, and P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. One code by hand (completion) — core

Two orthonormal atoms, one-sided Laplace prior with mean $b = 0.9$, noise $\sigma = 0.6$. A sample gives $\mathbf a = D^\top(\mathbf x - \mathbf b_d) = (2.4, 0.3)$.

(a) Complete: $\lambda = \underline{\quad}/\underline{\quad} = \underline{\quad}$, and the MAP code is $(\underline{\quad}, \underline{\quad})$.
(b) Complete: a least-squares refit on the active set gives $(\underline{\quad}, 0)$.
(c) Complete: the posterior of $z_2$ is a normal with mean $\underline{\quad}$ and standard deviation $\underline{\quad}$, cut off at $\underline{\quad}$; $P(z_2 = 0 \mid \mathbf a) = \underline{\quad}$.
(d) The posterior mean of $z_2$ is 0.44. Why is it not zero, and what may you say about "feature 2 is off"?

### P2. The L1 SAE as MAP (goal and hint) — core

(a) State the assumptions and derive the L1 objective as a joint MAP, with $\lambda$ in terms of $\sigma$ and $b$.
(b) For orthonormal atoms derive the soft threshold, including the case $\hat z = 0$.
(c) For a general dictionary with active set $S$ and signs $\mathbf s$, derive $\hat{\mathbf z}_S = \hat{\mathbf z}_S^\text{LS} - \lambda G_S^{-1}\mathbf s$.
(d) $\lambda = 0.2$, two active positive codes, $\mathbf d_1^\top\mathbf d_2 = 0.6$. Give the shrinkage of each code. Repeat for $-0.6$.

*Hint.* (a) Take $-\log$ and multiply by $\sigma^2$. (b) Separate, then treat $z > 0$, $z < 0$ and $z = 0$. (c) The gradient on the active set is zero.

### P3. Scale (bare)

(a) Show that the L1 objective with unconstrained $D$ has no minimiser with a non-zero code.
(b) Someone adds weight decay on one atom of length $c$: minimise $\lambda A/c + \tfrac12\omega c^2$ over $c$, where $A$ is the summed code at unit length. Find the minimal $c$ and the minimal value.
(c) Use (b) to compare one atom that carries $A = 2$ with two atoms that carry $A = 1$ each. What does weight decay reward?

### P4. What can be identified (bare)

(a) $n = 64$, $m = 512$. Compute the Welch bound and the largest number of active atoms that the coherence guarantee can cover.
(b) Two orthogonal features of size 1. With probability $q$ both are on, otherwise exactly one of them. Noise-free. Compare the expected L1 norm of the codes for the dictionary $\{\mathbf d_1, \mathbf d_2\}$ with that for $\{\mathbf d_1, \mathbf d_2, (\mathbf d_1 + \mathbf d_2)/\sqrt2\}$.
(c) What does (b) imply for the advice "if in doubt, use a larger dictionary"?

### P5. The budget of TopK (bare)

64 features, each on with probability $3/64$ independently; $K = 3$; true dictionary, perfect choice whenever the budget allows.

(a) How often are more than three features on?
(b) Compute the expected share of active features that are missed, and the probability that an inactive feature is switched on, if the budget is always used up.
(c) For an on/off score, AUROC $= \tfrac12(1 + \mathrm{TPR} - \mathrm{FPR})$, with the true and false positive rates. Which AUROC results? Compare with the lab's 0.858.

### P6. Choosing the control (bare)

(a) Random atoms, isotropic data: explain in two sentences why one atom out of 64 explains more than the first principal component, and why that reverses for the lab's embeddings.
(b) For each claim name the control that could refute it and the score to use: (i) "the SAE learned the features of this network"; (ii) "latent 17 detects haze"; (iii) "SAE latents are more specific than neurons"; (iv) "the network uses latent 17".

---

## Section C — cumulative (unlabelled)

### C1.

For which values of $a$ in the scalar model can the posterior of $z$ be approximated by a normal at its mode with the inverse curvature as variance? What is the result there, and what goes wrong elsewhere?

### C2.

A concept is on in 50 of 100 pixels. 128 latents, none of which has anything to do with it, are scored by AUROC on these pixels, and the best (in either direction) is reported. The null standard deviation of one AUROC is $\sqrt{(n_0 + n_1 + 1)/(12n_0n_1)}$. What will the report say, on average, if the scores are independent? What is the remedy?

### C3.

A dictionary with one atom is fitted to the radiance pairs $(L_\text{in}, L_\text{out})$ of a canopy and explains 99.98 % of their variance. Your colleague wants to store the codes and discard the radiances. What happens to the fluorescence, and which quantity should have been reported?
