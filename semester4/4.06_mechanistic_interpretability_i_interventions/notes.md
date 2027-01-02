# Week 4.6 — Mechanistic interpretability I: interventions

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $n$ features in $m$ hidden units; $W = (\mathbf w_1 \dots \mathbf w_n) \in \mathbb R^{m \times n}$; $G = W^\top W$; $I_i > 0$ importance of feature $i$, sorted $I_1 \ge I_2 \ge \dots$; $p$ probability that a feature is active; $\mathbb 1$ the identity matrix; $(\cdot)_+ = \max(0, \cdot)$; $M$ a scalar metric of the output; $\mathrm{do}(A = a)$ an intervention that sets an activation.

## 1. The problem

Attribution (Weeks 4.1–4.3) assigns an output to inputs. Mechanistic interpretability asks what the intermediate quantities stand for and which of them produce the output. Two obstacles organise the week. First, a network can store more features than it has units, so single units need not mean anything (sections 2–4). Second, a quantity that can be read from a layer need not be used by it (section 5). The remedy for the second is to intervene (sections 6–8).

A **feature** here is a property of the input; the **linear representation hypothesis** says that it is stored as a direction $\mathbf w_i$: the hidden state contains $x_i\mathbf w_i$. This is a hypothesis about trained networks, not a theorem.

## 2. Result 1: the interference term, and why a linear model has no superposition

**Assumptions.** **S1** The $x_i$ are independent; each is active with probability $p$ and then uniform on $[0, 1]$, otherwise zero. Its mean is $p/2$ and its variance $v = p/3 - p^2/4$. **S2** $\mathbf h = W\mathbf x$, $\hat{\mathbf x} = \sigma(G\mathbf x + \mathbf b)$, loss $L = \mathbb E\sum_iI_i(x_i - \hat x_i)^2$. A model has **superposition** if it represents features in non-orthogonal directions, in particular more than $m$ of them.

**Claim.** If $\sigma$ is the identity and $\mathbf b$ is optimal,

$$L = v\sum_iI_i\Big[\underbrace{(1 - \lvert\mathbf w_i\rvert^2)^2}_{\text{own feature}} + \underbrace{\textstyle\sum_{j \ne i}(\mathbf w_i\cdot\mathbf w_j)^2}_{\text{interference}}\Big] \;\ge\; v\sum_{i > m}I_i ,$$

and if $I_m > I_{m+1}$ the bound is attained only by $G = \mathrm{diag}(1, \dots, 1, 0, \dots, 0)$: the $m$ most important features on orthonormal directions, the others dropped.

*Derivation.* The error of output $i$ is $\sum_j(\delta_{ij} - G_{ij})x_j - b_i$. The best $b_i$ removes its mean. By independence the variance is $v\sum_j(\delta_{ij} - G_{ij})^2$; the term $j = i$ gives the first part, the terms $j \ne i$ the second. For the bound let $\Lambda = \mathrm{diag}(\sqrt{I_i})$. Then $L = v\lVert\Lambda(\mathbb 1 - G)\rVert_F^2 = v\lVert\Lambda - \Lambda G\rVert_F^2$, and $\Lambda G$ has rank at most $m$. By the Eckart–Young theorem the distance of $\Lambda$ from any matrix of rank $m$ is at least $\sum_{i>m}I_i$ (squared), with the truncation of $\Lambda$ to its $m$ largest entries as the only minimiser when $\sqrt{I_m} > \sqrt{I_{m+1}}$. That requires $\Lambda G$ to equal the truncation, hence $G$ as stated, which $W = (\mathbf e_1 \dots \mathbf e_m, 0 \dots 0)$ attains. $\qquad\blacksquare$

The sparsity $p$ enters only through the common factor $v$. In a linear model, no sparsity makes interference worth its price. (With equal importances other minimisers exist and tie.)

## 3. Result 2: with a ReLU, sparse features interfere only with positive overlap

**Claim.** With $\sigma(\cdot) = (\cdot)_+$ and $\mathbf b = 0$,

$$L = \frac p3\,\Phi(W) + O(p^2), \qquad \Phi(W) = \sum_j\Big[I_j(1 - \lvert\mathbf w_j\rvert^2)^2 + \sum_{i \ne j}I_i\,(\mathbf w_i\cdot\mathbf w_j)_+^2\Big] .$$

*Derivation.* Condition on the number of active features. None (probability $(1-p)^n$): all outputs are $(0)_+ = 0$, no loss. Two or more: probability $O(p^2)$, bounded loss for fixed $W$. Exactly feature $j$: probability $p(1-p)^{n-1}$; output $i$ is $(G_{ij}x_j)_+ = (G_{ij})_+x_j$ because $x_j \ge 0$. The own error is $(1 - G_{jj})x_j$, since $G_{jj} \ge 0$; the others are $(G_{ij})_+x_j$ against a target of zero. With $\mathbb E[x_j^2 \mid \text{active}] = 1/3$ and $(1-p)^{n-1} = 1 + O(p)$ the sum is the claim. $\qquad\blacksquare$

The non-linearity removes negative interference, and sparsity makes the situations rare in which the removed part was needed. Both are necessary for this gain. Since $\Phi = 0$ needs unit vectors with pairwise non-positive inner products, and at most $2m$ non-zero vectors of $\mathbb R^m$ have that property (problem P4), $2m$ features in antipodal pairs are free at leading order. Further features cost something, but possibly less than being dropped. For five equal features in two dimensions, in units of $p/3$: antipodal pairs and one dropped feature cost 1; a regular pentagon costs $5 \times 2\cos^2 72° = 0.955$ with unit vectors, 0.802 with the best norm, and 0.238 if a bias of $-0.28$ and a norm of 1.17 are allowed (numerical minimum), because the bias cuts small interference to zero.

## 4. Result 3: two features in one dimension, exactly

$m = 1$, $n = 2$, $W = (a, c)$, $I_1 = 1$, $I_2 = I \le 1$.

**Claim.** (a) At leading order in $p$, with $\mathbf b = 0$: if $ac \ge 0$ then $\Phi \ge I$; if $ac < 0$ the minimum is $\Phi = 0$, attained only at $W = \pm(1, -1)$. The best geometry is antipodal. (b) For every $p$, $W = (1, -1)$ with $\mathbf b = 0$ has $L_\text{ant} = \tfrac16p^2(1 + I)$, and $W = (1, 0)$ with its best bias has $L_\text{ded} = I\big(\tfrac p3 - \tfrac{p^2}4\big)$. (c) Hence sharing beats dedicating when

$$p < p^\ast = \frac{4I}{2 + 5I} .$$

(d) For $I = 1$ and $W = (\sqrt g, -\sqrt g)$ the best norm is $g^\ast = (8 - 5p)/(8 - 6p)$.

*Derivation.* (a) If $ac \ge 0$ no product is cut and $\Phi = \lVert\Lambda(\mathbb 1 - G)\rVert_F^2 \ge I$ by Result 1 with $m = 1$. If $ac < 0$ the interference vanishes and $\Phi = (1 - a^2)^2 + I(1 - c^2)^2$, zero only for $a^2 = c^2 = 1$.
(b) With $W = (1, -1)$: $\hat x_1 = (x_1 - x_2)_+$, $\hat x_2 = (x_2 - x_1)_+$. One active feature is reproduced exactly. If both are active and $x_1 > x_2$, then $\hat x_1 = x_1 - x_2$ and $\hat x_2 = 0$: both errors equal $x_2$, the smaller value. So $L_\text{ant} = p^2(1 + I)\,\mathbb E[\min(x_1, x_2)^2]$, and the minimum $t$ of two uniform variables has density $2(1 - t)$: $\int_0^1 t^2\,2(1-t)\,dt = \tfrac16$. With $W = (1, 0)$ feature 1 is exact and feature 2 is replaced by the constant $b_2 = p/2$, leaving its variance $v$.
(c) $\tfrac p6(1 + I) < I\big(\tfrac13 - \tfrac p4\big)$ rearranges to the claim.
(d) One active: error $(1 - g)x$, contribution $2p(1-p)(1-g)^2/3$. Both active: by symmetry $2\,\mathbb E\big[(x_1 - g(x_1 - x_2)_+)^2\big]$ with $\mathbb E[x_1(x_1 - x_2)_+] = \int_0^1\tfrac{x^3}2dx = \tfrac18$ and $\mathbb E[(x_1 - x_2)_+^2] = \int_0^1\tfrac{x^3}3dx = \tfrac1{12}$. So $L = \tfrac23p(1-p)(1-g)^2 + 2p^2\big(\tfrac13 - \tfrac g4 + \tfrac{g^2}{12}\big)$; setting the derivative to zero gives $g^\ast$. $\qquad\blacksquare$

The gain is of order $p$ (feature 2 is no longer lost), the price of order $p^2$ (coincidences). The lower the importance of feature 2, the sparser the features must be. Point (c) compares two named solutions; a model that also tunes bias and norm can share up to somewhat larger $p$.

> **Why?** The toy model says that a unit may respond to two unrelated features. What does that imply for an explanation of the form "unit 17 detects water"?

## 5. Result 4: probing shows presence, not use

A **probe** is a classifier trained to predict a label $z$ from an activation $\mathbf r = \phi(\mathbf x)$.

**Claim.** (a) There are two networks with the same representation $\mathbf r(\mathbf x)$ and the same output for every input, such that an intervention on the same component of $\mathbf r$ changes the output of one and never that of the other. (b) Consequently no function of the joint distribution of $(\mathbf x, \mathbf r, z, \hat y)$, and in particular no probe accuracy, determines the effect of an intervention on $\mathbf r$.

*Derivation.* Let $x = z \in \{0, 1\}$ and $\mathbf r = (z, z)$. Network 1 returns $\hat y = r_1$, network 2 returns $\hat y = r_2$. All observable quantities agree. Under $\mathrm{do}(r_1 = 1 - z)$ network 1 changes its output and network 2 does not. (b) is the contrapositive: a function that determined the effect would have to return two values for one argument. $\qquad\blacksquare$

The redundancy in this example is not exotic: a residual stream keeps its input and hands it to every later layer, used or not.

**Control tasks** (Hewitt & Liang, 2019) address a different doubt: did the probe find structure, or did it memorise? Give each input *type* (a word, a pair of tokens) a random label, fixed once, and train the same probe. **Selectivity** is the accuracy on the task minus the accuracy on the control. If the representation takes one value per type, and the $V$ vectors $\mathbf r_1 \dots \mathbf r_V$ are affinely independent (possible only for $V \le d + 1$ in $d$ dimensions), a linear probe solves *every* labelling: the matrix with rows $(\mathbf r_t^\top, 1)$ has full row rank, so the linear system for any targets is solvable. A control on few types is then at 100 % and its selectivity is useless. A useful control has many more types than dimensions. High selectivity means that the label is laid out simply; it says nothing about use.

## 6. Activation patching as an estimator

Let $A$ be a component (a head's output at a position, a layer), $\mathbf x$ a clean input and $\mathbf x'$ a corrupted one, $\mathrm{TE} = M(\mathbf x) - M(\mathbf x')$. Two patches, written as effects that are positive if $A$ matters:

$$\tau^\text{noise} = M(\mathbf x) - M\big(\mathbf x; \mathrm{do}(A = A(\mathbf x'))\big), \qquad \tau^\text{den} = M\big(\mathbf x'; \mathrm{do}(A = A(\mathbf x))\big) - M(\mathbf x') .$$

**Claim (estimation).** Let prompt pairs be independent draws from a distribution $P$. (a) $\bar\tau = \frac1n\sum_i\tau_i$ is unbiased for the average effect $\mathbb E_P[\tau]$ of *this* network, with variance $\sigma_w^2/n$, $\sigma_w^2 = \mathbb V_P[\tau_i]$ (taken equal for all networks below). (b) For $K$ independently trained networks with $n$ fresh prompts each, true average effects $\tau + a_k$ with $\mathbb V[a_k] = \sigma_b^2$, the grand mean has variance $\sigma_b^2/K + \sigma_w^2/(Kn)$, and the sample variance $S^2$ of the $K$ network means, divided by $K$, is an unbiased estimate of it. (c) The normalised effect $\hat R = \bar\tau/\overline{\mathrm{TE}}$ has approximate variance $\mathbb V[\tau_i - R\,\mathrm{TE}_i]/(n\,\mathbb E[\mathrm{TE}]^2)$, provided $\mathbb E[\mathrm{TE}]$ is many standard errors from zero.

*Derivation.* (a) Both outcomes are computed for the same prompt, so $\tau_i$ is observed, not inferred, and the mean of independent draws has the stated mean and variance. (b) The network means $T_k = \tau + a_k + \bar e_k$ are independent and identically distributed with variance $\sigma_b^2 + \sigma_w^2/n$; the mean of $K$ of them has this variance over $K$, and $S^2$ is unbiased for the variance of one. (c) Linearise: $\hat R - R \approx (\bar\tau - R\,\overline{\mathrm{TE}})/\mathbb E[\mathrm{TE}]$. $\qquad\blacksquare$

In (a) there is no fundamental problem of causal inference: a network can be run twice on one input. What is uncertain is the population of prompts and, usually forgotten, of networks. More prompts do not reduce $\sigma_b^2/K$. Labels such as "head 0" are exchangeable between training runs; effects must be pooled by role, and a role must be assigned from other data than those used for the effect, or the largest effect is biased upwards.

**Claim (noising and denoising).** Let $M$ depend on two components $(A, B)$ that carry the whole difference, $f_{11} = M(\mathbf x)$, $f_{00} = M(\mathbf x')$, $f_{10}$ the run with $A$ clean and $B$ corrupted, $f_{01}$ the reverse. Then

$$\mathrm{TE} = \tau_A^\text{den} + \tau_B^\text{noise}, \qquad \tau_A^\text{noise} - \tau_A^\text{den} = f_{11} - f_{10} - f_{01} + f_{00} ,$$

and $\tfrac12(\tau_A^\text{noise} + \tau_A^\text{den})$ is the Shapley value of $A$ (Week 4.1).

*Derivation.* $\tau_A^\text{den} = f_{10} - f_{00}$, $\tau_A^\text{noise} = f_{11} - f_{01}$, $\tau_B^\text{noise} = f_{11} - f_{10}$. Add and subtract. The Shapley value of a two-player game is the average of the two marginal contributions of $A$. $\qquad\blacksquare$

Denoising asks whether a component is *sufficient* to restore the behaviour, noising whether it is *necessary* to keep it. For an AND gate of two clean inputs each is necessary and neither is sufficient; for an OR gate the reverse. Report both, or say which.

> **Why?** A patching study reports "head 9 explains $62 \pm 1\,\%$ of the effect" from 5000 prompts on one network. Which sentence does the $\pm 1$ support, and which does a reader take it to support?

## 7. Causal abstraction: testing a whole mechanism

**Definitions** (after Geiger et al.). Two deterministic causal models: a low-level one $\mathcal L$ (the network) and a high-level one $\mathcal H$ (the hypothesis), with the same inputs and outputs. An **alignment** assigns to each intermediate variable $X$ of $\mathcal H$ a component $\Pi_X$ of $\mathcal L$, disjoint for different variables, and a map $\tau_X$ from values of $\Pi_X$ to values of $X$. An **interchange intervention** on $X$ with base $b$ and source $s$ runs the model on $b$ while $X$ is set to the value it takes on $s$:

$$\mathrm{Int}_\mathcal H(b, s, X) = \mathcal H\big(b; \mathrm{do}(X = X(s))\big), \qquad \mathrm{Int}_\mathcal L(b, s, \Pi_X) = \mathcal L\big(b; \mathrm{do}(\Pi_X = \Pi_X(s))\big) .$$

$\mathcal H$ is an **abstraction** of $\mathcal L$ under the alignment, as far as interchange interventions are concerned, if $\tau_X$ of the component equals $X$ on every input and the outputs of the two interventions agree for all $b, s$ and all $X$, jointly for several variables too. The share of pairs on which the outputs agree is the **interchange-intervention accuracy** (IIA). Activation patching is the left part of this definition without a prediction on the right.

**Example.** Inputs $a, b, c \in \{0, 1\}$. Hypothesis: $S = a + b$, $y = 2S + c$. Network: $h_1 = a + b + c$, $h_2 = a + b - c$, $y = \tfrac32h_1 + \tfrac12h_2$. The outputs agree for every input.

*The direction works.* Let $u = (h_1 + h_2)/2 = S$ and $t = (h_1 - h_2)/2 = c$; then $y = 2u + t$. Setting $u$ to its source value gives $2S_s + c_b$, as the hypothesis says: IIA $= 1$.

*The neuron does not.* Setting $h_1$ alone gives $\tfrac32(S_s + c_s) + \tfrac12(S_b - c_b)$. This equals $2S_s + c_b$ if and only if $3(c_s - c_b) = S_s - S_b$. Since $\lvert S_s - S_b\rvert \le 2$, both sides must vanish: probability $\tfrac12 \times (\tfrac1{16} + \tfrac14 + \tfrac1{16}) = \tfrac3{16}$. IIA $= 0.19$, although $h_1$ correlates with $S$ (correlation 0.82).

*Equal behaviour is not enough.* The hypothesis "$X = a$, $y = 2X + (2b + c)$" has the same input–output table. It is not an abstraction of this network under any alignment with the hidden layer: the inputs $(1, 0, c)$ and $(0, 1, c)$ give the same $\mathbf h$, so no function of $\mathbf h$ returns $a$. $\qquad\blacksquare$

**Two cautions.** An IIA has a floor: pairs for which the hypothesis predicts no change are satisfied by doing nothing, so the score on the pairs that should change must be given. And the alignment must be restricted. Allowing arbitrary non-linear maps makes the notion empty: under mild conditions every network that solves the task can then be aligned with every algorithm for it (arXiv:2507.08802). A hypothesis about the mechanism therefore always includes one about the form of the encoding.

## 8. Steering

Adding $\alpha\mathbf v$ to an activation is an intervention $\mathrm{do}(\mathbf r = \mathbf r(\mathbf x) + \alpha\mathbf v)$. If the rest of the network is differentiable, $\Delta M = \alpha\,\nabla_{\mathbf r}M\cdot\mathbf v + O(\alpha^2)$, and for a linear read-out (the last residual stream of the lab's model) the first term is exact. A common choice of $\mathbf v$ is a difference of group means, $\boldsymbol\mu_C - \boldsymbol\mu_A$: at $\alpha = 1$ it moves the average state of one group onto that of the other. Large $\alpha$ leaves the set of states the network produces; the output then describes the later layers under extrapolation. Random directions of equal length are the control.

## 9. What the lab finds

Synthetic task, small models trained in the lab; ranges are over five seeds, intervals are 95 % $t$-intervals over seeds.

- **Toy model.** The learned phase boundary follows $p^\ast$ on the grid for $I \le 0.7$ and reaches 0.7 (formula 0.571) for $I = 1$. Five features in two dimensions: two axes at $p = 1$, two antipodal pairs at 0.25, a pentagon at 0.01. This reproduces the qualitative claim of Elhage et al.
- **Transformer.** Two layers solve the repeated-sequence task (accuracy above 0.999), one layer does not (0.27).
- **Patching.** Layer 0 at the two positions after the swapped tokens: 0.994 [0.989, 1.000] of the total effect. Head 0 alone: 0.372 [0.203, 0.541]; the bootstrap error within one network is 0.012, the spread between networks 0.136.
- **Presence and use.** At the query position the current token and the position are both read with accuracy 1.000. Their effects are 0.992 and 0.015.
- **Ablation.** Setting one layer-1 head to zero leaves the accuracy above 0.98 in every seed; both, 0.04.
- **Abstraction.** IIA 0.994 for the hypothesised variable, 0.51 for a component one position away; on the pairs whose answer should change, 0.987 and 0.000.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| S1, independent features | Correlated features change the packing; co-occurring ones prefer orthogonal directions, as coincidences are then frequent |
| $\mathbf b = 0$, unit norms in the counts | Bias and norm make positive overlap cheaper (section 3) |
| Patched value is one the network can meet | Mean, zero and large steering values are outside the data; the effect describes extrapolation |
| The corruption changes the variable of interest | Patching is blind to everything the two prompts share |
| Components do not interact | Noising $\ne$ denoising; single ablations understate redundant groups |
| One network stands for the method | The seed is the unit of replication |
| Small $\mathrm{TE}$ | The normalised effect is a ratio with an unstable denominator |

## 11. Common misconceptions

1. *"The probe reaches 99 %, so the network uses the variable."* Section 5: it may be a passenger.
2. *"Superposition needs sparsity."* It needs sparsity *and* a non-linearity that removes interference; a linear model with distinct importances never uses it at the optimum.
3. *"Ablating the head changes nothing, so it is unimportant."* Or another head does the same work, or the metric is saturated.
4. *"The effects of all components should add to 100 %."* Interactions break this, in either direction; the lab's two heads add to 0.89–0.97 under noising.
5. *"IIA of 0.5 is half right."* It can be the score of an alignment that does nothing.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Linear interference | $L = v\sum_iI_i[(1 - \lvert\mathbf w_i\rvert^2)^2 + \sum_{j \ne i}(\mathbf w_i\cdot\mathbf w_j)^2]$ | S1, identity output, best bias |
| Sparse ReLU | only $(\mathbf w_i\cdot\mathbf w_j)_+^2$ costs at order $p$ | S1, $\mathbf b = 0$ |
| Two in one | antipodal; shared if $p < 4I/(2 + 5I)$ | S1, $g = 1$, $\mathbf b = 0$ against best dedicated |
| Probe | presence, not use | – |
| Patching | $\bar\tau$ unbiased; $\sigma_b^2/K + \sigma_w^2/(Kn)$ | independent prompts and networks |
| Two patches | $\mathrm{TE} = \tau_A^\text{den} + \tau_B^\text{noise}$ | $A$ and $B$ carry everything |
| Abstraction | interchange interventions agree on all pairs | a restricted alignment |

- Superposition: Elhage et al., *Toy Models of Superposition* (arXiv:2209.10652). The derivations of sections 2–4 are this week's own.
- Eckart–Young: any text on matrix computations. Interventions: Pearl, *Causality*, chapter on structural models.
- Control tasks: Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks* (EMNLP 2019). Induction heads: Olsson et al. (arXiv:2209.11895).
- Causal abstraction: Geiger et al. (arXiv:2301.04709); its limits: *The Non-Linear Representation Dilemma* (arXiv:2507.08802). Open problems of the field: Sharkey et al. (arXiv:2501.16496).
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
