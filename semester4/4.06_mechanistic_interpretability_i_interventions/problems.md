# Problems — Week 4.6

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.6`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2(a) and (c); add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Two features in one dimension (completion) — core

$h = w_1x_1 + w_2x_2$, $\hat x_i = (w_ih)_+$, $I_1 = 1$, $I_2 = I$. Each feature is active with probability $p$ and then uniform on $[0, 1]$.

(a) Complete for $W = (1, -1)$: input $(0.8, 0)$ gives $\hat{\mathbf x} = (\underline{\quad}, \underline{\quad})$; input $(0.8, 0.5)$ gives $h = \underline{\quad}$, $\hat{\mathbf x} = (\underline{\quad}, \underline{\quad})$ and both errors equal $\underline{\quad}$.
(b) Complete for $W = (1, 1)$: input $(0.8, 0)$ gives $\hat{\mathbf x} = (\underline{\quad}, \underline{\quad})$.
(c) For $p = 0.1$, $I = 0.5$ compute $L_\text{ded} = I(p/3 - p^2/4)$, $L_\text{ant} = p^2(1 + I)/6$ and the $p^\ast$ at which they are equal.

### P2. The interference term (goal and hint) — (a) and (c) core

(a) For $\hat{\mathbf x} = W^\top W\mathbf x + \mathbf b$ with independent features of variance $v$ and the best bias, show that $L = v\sum_iI_i\big[(1 - \lvert\mathbf w_i\rvert^2)^2 + \sum_{j \ne i}(\mathbf w_i\cdot\mathbf w_j)^2\big]$.
(b) Show that $L \ge v\sum_{i>m}I_i$, and explain why sparsity cannot make superposition pay in this model.
(c) For $\hat{\mathbf x} = (W^\top W\mathbf x)_+$ and features that are active with small probability $p$, derive the loss to first order in $p$. Which part of the interference has disappeared, and why?

*Hint.* (a) Write the error of output $i$ as $\sum_j(\delta_{ij} - G_{ij})x_j$ minus a constant. (b) Write $L$ as a squared Frobenius distance between a diagonal matrix and a matrix of rank at most $m$. (c) Condition on the number of active features.

### P3. The best norm (bare)

$I = 1$, $W = (\sqrt g, -\sqrt g)$, $\mathbf b = 0$.

(a) Derive $L(g) = \tfrac23p(1-p)(1-g)^2 + 2p^2\big(\tfrac13 - \tfrac g4 + \tfrac{g^2}{12}\big)$ and the minimiser $g^\ast$.
(b) For $p = 0.5$ evaluate $L(1)$, $L(g^\ast)$ and $L_\text{ded}$.
(c) Why is $g^\ast > 1$, although a single active feature is then reproduced wrongly?

### P4. Packing (bare)

(a) Show by induction on $m$ that at most $2m$ non-zero vectors in $\mathbb R^m$ can have pairwise non-positive inner products.
(b) $n$ equal features in two dimensions on a regular $n$-gon, all with $\lvert\mathbf w_i\rvert^2 = g$, $\mathbf b = 0$, and only nearest neighbours with positive overlap. Show that the best $\Phi$ is $n\kappa/(1 + \kappa)$ with $\kappa = 2\cos^2(2\pi/n)$.
(c) Evaluate for $n = 5$ and $n = 6$ and compare with keeping four features in antipodal pairs and dropping the rest.

### P5. Reading a patching study (bare)

A network has two heads. $M = 16$ on the clean prompts, $-14$ on the corrupted; with head A clean and B corrupted $M = 0$; with B clean and A corrupted $M = 7$. No other component differs.

(a) Compute noising and denoising effects of both heads, normalised by the total effect, and the interaction $f_{11} - f_{10} - f_{01} + f_{00}$. Check the identity of section 6.
(b) Which number is the Shapley value of A?
(c) Five training runs give the noising effect of "head 0" as 0.405, 0.309, 0.193, 0.388, 0.564, each with a bootstrap standard error of 0.012. Give the mean and a 95 % interval for the population of training runs. How much would it narrow with ten times more prompts per run?
(d) What is wrong with pooling "head 0" over runs at all?

### P6. Aligned, and not (bare)

The network of section 7: $h_1 = a + b + c$, $h_2 = a + b - c$, $y = \tfrac32h_1 + \tfrac12h_2$; hypothesis $S = a + b$, $y = 2S + c$.

(a) Align the variable $c$ with the neuron $h_2$ and interchange it. Compute the IIA.
(b) Align $c$ with $(h_1 - h_2)/2$. Compute the IIA.
(c) A linear probe on $h_2$ alone is used to predict $S$. Give the correlation of $h_2$ and $S$. What does it say about the alignment?
(d) Show that no alignment with the hidden layer makes "$X = a$, $y = 2X + 2b + c$" an abstraction.

---

## Section C — cumulative (unlabelled)

### C1.

Apply the vocabulary of patching to the FLD retrieval $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$. Clean scene: the default ($E_\text{out} = 1200$, $d = 0.40$, $r = 0.40$, $F = 1.5$). Corrupted scene: the same with $r = 0.44$. Compute the total effect, and the noising effects of $L_\text{in}$ alone and of $L_\text{out}$ alone. What do you conclude about normalised effects, and about the statement "the output does not depend on the reflectance"?

### C2.

You compared 40 heads on the same 200 prompts and report the one with the largest effect, $t = 3.1$ against zero. Is it significant at the 5 % level after a Bonferroni correction (two-sided, normal approximation)? Why is its estimated effect biased even if it is?

### C3.

Five networks give $\hat\tau_k$ with between-network standard deviation 0.136 and within-network standard error 0.012. You are asked for the effect in network 3 itself. How strongly should its estimate be shrunk towards the mean of the five?
