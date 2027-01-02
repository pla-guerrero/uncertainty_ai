# Problems — Week 4.2

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.2`.

**Core (fits the 0.5 h of the time budget together with the closed-book derivation of completeness): P1 and P2.** P2(a) *is* the derivation. P3–P6 and C1–C3 are optional; do them when the week comes up for review.

Retrieval unless told otherwise: $d = 0.40$, $\boldsymbol\beta = (1.6667, -0.6667)$, $\mathbf g = (152.79, 381.97)$.

---

## Section A — this week

### P1. One pixel, two readings (completion) — core

Pixel: $r = 0.40$, $F = 1.5$. Baseline: $r' = 0.35$, $F' = 0$.

(a) Complete: $\Delta L_\text{in} = 0.05 \times 152.79 + 1.5 = \underline{\quad}$ and $\Delta L_\text{out} = \underline{\quad}$.
(b) Complete: the band attributions are $\underline{\quad}$ and $\underline{\quad}$, with sum $\underline{\quad}$.
(c) Complete: in the coordinates $(r, F)$ they are $\underline{\quad}$ and $\underline{\quad}$, because $\boldsymbol\beta^\top\mathbf g = \underline{\quad}$ and $\boldsymbol\beta^\top\mathbf 1 = \underline{\quad}$.
(d) Which of the two tables do you publish, and what knowledge did it need?

### P2. Completeness (goal and hint) — core

(a) Derive $\sum_ia_i = f(\mathbf x) - f(\mathbf x')$ for integrated gradients. State the regularity condition and where it is used.
(b) $f = x_1 + \mathrm{relu}(x_2 - x_1)$, $\mathbf x = (2, 2)$, $\mathbf x' = 0$, and the software sets $\mathrm{relu}'(0) = 0$. Give the attributions and their sum. What would $\mathrm{relu}'(0) = 1$ give?

*Hint.* Reduce $f$ to a function of one variable along the path. For (b), the unit's argument is zero on the whole path.

### P3. Biases (bare)

$f(z_1, z_2) = \mathrm{relu}(2z_1 - z_2 - 1)$ at $\mathbf z = (1, 0.5)$.

(a) Gradient times input, its sum, and the share of the bias.
(b) Integrated gradients with baseline 0.
(c) Which of the two is complete without the bias, and why do they differ?

### P4. LRP and the same function twice (bare)

(a) A unit has weights $(2, -1)$, no bias, input $(1, 1)$ and relevance 1. Compute its input relevances for $\gamma = 0$ and $\gamma = 1$.
(b) The weight 2 is replaced by two connections with weights 3 and $-1$ from copies of the first input. Repeat, and add the relevances of the copies.
(c) Which axiom fails, and for which $\gamma$?

### P5. Grad-CAM by hand (bare)

Two feature maps on four positions, $A_1 = (1, 0, 0, 3)$ and $A_2 = (0, 2, 0, 1)$; head $f = 2\bar A_1 - \bar A_2 + 0.1$ with $\bar A$ the spatial mean.

(a) Compute $f$, $\alpha_1$, $\alpha_2$ and the map before the ReLU. Check its sum.
(b) Apply the ReLU. What does the sum become, and what has been lost if $f$ is a regression output?

### P6. Attribution is not a budget (bare)

$\psi = 1 - e^{-F}$ at $F = 3$; baseline 0; $u(F) = 0.733$.

(a) Give the gradient, the path-averaged gradient and the attribution.
(b) Compute the first-order $u(\psi)$ with each of the two gradients. Which one is the law of propagation, and by what factor is the other wrong?
(c) Is the first-order value itself good here?

---

## Section C — cumulative (unlabelled)

### C1.

A network's gradient is $(1.6833, -0.6667)$: the first entry is 1 % too large. Both radiances of the default scene are off by a common 2 %. By how much does the network's output move, and by how much the retrieval's?

### C2.

A linear model was trained on radiances with classical noise and answers a unit of fluorescence at fixed reflectance with 0.584, and a unit of reflectance with 0.43. Attribute its output for $(r, F) = (0.50, 2.0)$ against $(0.40, 0)$. The attribution is complete. What does it say about the fluorescence of the pixel?

### C3.

Someone compares an attention map with 20 candidate variables over 36 patches and reports the one with $p < 0.05$. Treat the patches as independent. What correlation is needed for $p < 0.05$, and how likely is at least one such finding if the map is unrelated to all 20 (independent) variables? Neighbouring patches are in fact correlated: does that raise or lower the chance of a false finding?
