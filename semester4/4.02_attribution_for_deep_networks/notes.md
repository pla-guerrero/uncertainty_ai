# Week 4.2 — Attribution for deep networks

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $f$ a trained network with one scalar output selected; $\mathbf x$ its input and $\mathbf x'$ a **baseline** (reference input); $\Delta\mathbf x = \mathbf x - \mathbf x'$; $a_i$ the attribution of input $i$, in units of the output; $\bar{\mathbf g}$ the gradient averaged along a path; $T$ an invertible matrix with $\mathbf x = T\mathbf z$; $R_j$ relevance; $A_{kp}$ feature map $k$ at position $p$ of $N$; $\mathbf g = (E_\text{in}, E_\text{out})/\pi$ and $\mathbf 1$, the changes of the two radiances per unit of reflectance and of fluorescence; $\boldsymbol\beta = (1, -d)/(1-d)$. The common and differential modes are called $c$ and $\delta$.

The canopy tiles, the response $\psi(F) = 1 - e^{-F}$ and the networks of the lab are teaching models.

## 1. The problem

A network maps a tile of radiances to one number. An attribution writes that number, or its difference from a reference, as a sum over the inputs. Two different questions are often mixed up:

- **Sensitivity**: how much would the output change for a small change of input $i$? The answer is the gradient. It is the sensitivity vector of Week 1.1 and the Jacobian of Week 3.2, and it is what propagates an uncertainty.
- **Contribution**: how much of the difference $f(\mathbf x) - f(\mathbf x')$ is due to input $i$? The answer depends on $\mathbf x'$, and for a non-linear function also on how the difference is divided.

This week derives the methods that answer the second question for deep networks, states what each assumes, and shows that for two correlated bands the choice of coordinates decides whether the answer can be read. All methods describe the function that was learned. None of them says whether that function is right. Week 4.1 (Interpretability foundations and Shapley values) and Week 4.3 (Evaluating and breaking explanations) treat the neighbouring questions.

## 2. Result 1: completeness of integrated gradients

For the straight path $\gamma(\alpha) = \mathbf x' + \alpha\,\Delta\mathbf x$, **integrated gradients** is

$$a_i = \Delta x_i\int_0^1\frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\,d\alpha = \Delta x_i\,\bar g_i .$$

**Assumptions.** **I1** $f$ is locally Lipschitz. **I2** For almost every $\alpha \in [0, 1]$, $f$ is differentiable at the point $\gamma(\alpha)$.

**Claim.** $\sum_ia_i = f(\mathbf x) - f(\mathbf x')$.

*Derivation.* Let $h(\alpha) = f(\gamma(\alpha))$. The segment is compact, so by I1 $f$ is Lipschitz in a neighbourhood of it with some constant $K$, and $|h(\alpha_1) - h(\alpha_2)| \le K\lVert\Delta\mathbf x\rVert\,|\alpha_1 - \alpha_2|$. A Lipschitz function of one variable is absolutely continuous. Therefore $h$ is differentiable almost everywhere, its derivative is integrable, and $h(1) - h(0) = \int_0^1h'(\alpha)\,d\alpha$. At every $\alpha$ where I2 holds the chain rule gives $h'(\alpha) = \nabla f(\gamma(\alpha))^\top\Delta\mathbf x = \sum_i\partial_if(\gamma(\alpha))\,\Delta x_i$. These $\alpha$ fill the interval up to a set of measure zero, which does not change an integral. Exchanging the finite sum with the integral,

$$f(\mathbf x) - f(\mathbf x') = \sum_i\Delta x_i\int_0^1\partial_if(\gamma(\alpha))\,d\alpha = \sum_ia_i . \qquad\blacksquare$$

**The regularity condition for ReLU networks.** A ReLU network is continuous and piecewise linear, so I1 holds. By Rademacher's theorem it is differentiable almost everywhere *in the input space*. That does not give I2, because the path has measure zero in that space and may run inside a kink. Example: $f = \max(x_1, x_2)$ along $x_1 = x_2$.

**Claim.** For a feed-forward ReLU network the sum of the attributions computed by automatic differentiation is $f(\mathbf x) - f(\mathbf x')$ for every straight path, whatever finite value $s$ the software uses for the slope of the unit at 0.

*Derivation.* Along the straight path every pre-activation $u(\alpha)$ is continuous and piecewise linear with finitely many pieces (by induction over the layers). Consider the interior of a piece on which no unit changes its state. If $u \ne 0$ there, the derivative of $\mathrm{relu}(u)$ along the path is the usual one. If $u = 0$ throughout the piece, then $u' = 0$, the true derivative of $\mathrm{relu}(u(\alpha))$ is 0, and the software's value is $s\,u' = 0$ as well. So layer by layer the software's directional derivative equals $h'(\alpha)$ except at finitely many $\alpha$, and the argument above applies. $\qquad\blacksquare$

The total is safe; the **shares** are not. At $\mathbf x = (1, 1)$ with baseline 0, the forms $x_2 + \mathrm{relu}(x_1 - x_2)$, $x_1 + \mathrm{relu}(x_2 - x_1)$ and $(x_1 + x_2 + |x_1 - x_2|)/2$ of the same maximum receive $(0, 1)$, $(1, 0)$ and $(\tfrac12, \tfrac12)$.

**The gap is a quadrature error.** With $m$ midpoints, a gradient that is smooth in $\alpha$ gives an error of order $m^{-2}$. For a ReLU network $h'$ is piecewise constant. A jump of height $J$ inside a cell misassigns at most half the cell, so the error is at most $V/(2m)$ with $V$ the sum of the $|J|$: order $m^{-1}$. Report the gap with the map.

> **Why?** For a network you compute a map with a completeness gap of $10^{-12}$. Name three things that can still be wrong with it as an explanation.

## 3. The axioms

Each holds for integrated gradients with a fixed baseline, and each proof is one line.

| Property | Statement | Reason |
|---|---|---|
| Completeness | $\sum_ia_i = f(\mathbf x) - f(\mathbf x')$ | section 2 |
| Sensitivity | if $\mathbf x$ and $\mathbf x'$ differ in one input only and the outputs differ, that input gets a non-zero attribution | only that $\Delta x_i \ne 0$; completeness gives it the whole difference |
| Dummy | an input on which $f$ does not depend gets 0 | its partial derivative vanishes |
| Linearity | $a(\lambda f + \mu g) = \lambda a(f) + \mu a(g)$ | the gradient and the integral are linear |
| Implementation invariance | two networks that compute the same function get the same attributions | $a$ depends on $f$ through its gradient along the path; needs I2 |
| Symmetry | if $f$ is unchanged by exchanging $x_i$ and $x_j$, $x_i = x_j$ and $x_i' = x_j'$, then $a_i = a_j$ | the path stays in $x_i = x_j$, where the two partial derivatives are equal; needs I2 |

The gradient alone violates sensitivity: for $\psi = 1 - e^{-F}$ at $F = 3$ with baseline 0, gradient times displacement gives 0.149 and the output has changed by 0.950. Integrated gradients gives 0.950.

Sundararajan, Taly & Yan argue further that the straight path is singled out among all paths by symmetry. That uniqueness is not derived here. The axioms do not single out a **baseline**: it is an input of the method, and it defines the question.

## 4. Result 2: gradient times input, and homogeneous networks

**Assumptions.** **H1** $f(\lambda\mathbf z) = \lambda f(\mathbf z)$ for $\lambda > 0$. **H2** $f$ is differentiable at $\mathbf z$.

**Claim.** $f(\mathbf z) = \sum_iz_i\,\partial_if(\mathbf z)$, and for a continuous $f$ the integrated gradients with baseline $\mathbf z' = 0$ are exactly $z_i\,\partial_if(\mathbf z)$.

*Derivation.* Differentiate H1 with respect to $\lambda$ at $\lambda = 1$: $\mathbf z^\top\nabla f(\mathbf z) = f(\mathbf z)$ (Euler). Differentiate H1 with respect to $\mathbf z$: $\lambda\nabla f(\lambda\mathbf z) = \lambda\nabla f(\mathbf z)$. So the gradient exists and is constant on the open ray through $\mathbf z$, and the path average is its value at the end. $\qquad\blacksquare$

**Networks.** A composition of linear maps without bias, ReLU units, and average or max pooling satisfies H1, because $\mathrm{relu}(\lambda u) = \lambda\,\mathrm{relu}(u)$. Biases break it. Scaling every bias together with the input restores it: the function $(\mathbf z, \mathbf b_1, \dots, \mathbf b_L) \mapsto f$ of a ReLU network is homogeneous of degree one, since each layer's bias is added to a quantity of degree one. Hence

$$f(\mathbf z) = \mathbf z^\top\nabla_{\mathbf z}f + \sum_l\mathbf b_l^\top\nabla_{\mathbf b_l}f .$$

Gradient times input is then complete only together with a bias part that belongs to no input. In the lab's network that part is larger than the output itself. Softplus, GELU, softmax and layer normalisation are not homogeneous of degree one, so neither identity can be relied on for a transformer.

**The retrieval is the oldest example.** $F$ is homogeneous of degree one in the two radiances, and Euler's identity of Week 1.1 is gradient times input: $104.36 - 102.86 = 1.50$.

## 5. Result 3: the coordinates of an attribution

That last line is complete, satisfies the axioms, and cannot be read. The two numbers describe the reflected light, which has no effect on $F$.

**Assumption.** **K1** $\mathbf x = T\mathbf z + \mathbf x_\ast$ with $T$ invertible and constant.

**Claim.** Integrated gradients in the coordinates $\mathbf z$ is $a_{z,k} = \Delta z_k\,(T^\top\bar{\mathbf g})_k$ with $\Delta\mathbf z = T^{-1}\Delta\mathbf x$ and the same $\bar{\mathbf g}$; the total is unchanged and the shares are not.

*Derivation.* An affine map takes the straight path in $\mathbf x$ to the straight path in $\mathbf z$ with the same $\alpha$. By the chain rule $\nabla_{\mathbf z}f = T^\top\nabla_{\mathbf x}f$ at each point, and averaging over $\alpha$ commutes with $T^\top$. The sum is $\Delta\mathbf z^\top T^\top\bar{\mathbf g} = \Delta\mathbf x^\top\bar{\mathbf g}$. $\qquad\blacksquare$

**Two useful choices for a band pair.**

- **Physical coordinates** $(r, F)$: $\mathbf x = r\,\mathbf g + F\,\mathbf 1$, so $T = (\mathbf g, \mathbf 1)$ and the two attributions are $\Delta r\,(\bar{\mathbf g}_f\!\cdot\mathbf g)$ and $\Delta F\,(\bar{\mathbf g}_f\!\cdot\mathbf 1)$, with $\bar{\mathbf g}_f$ the averaged gradient.
- **Common and differential mode** relative to a non-fluorescent reference $\mathbf L' = r'\mathbf g$: $x_\text{in} = L'_\text{in}(c + \delta/2)$, $x_\text{out} = L'_\text{out}(c - \delta/2)$. These are the modes of Week 1.6, and they need only the two readings of the reference.

For the retrieval $\boldsymbol\beta^\top\mathbf g = 0$ and $\boldsymbol\beta^\top\mathbf 1 = 1$. Hence the reflectance attribution and, because $\boldsymbol\beta^\top\mathbf L' = 0$, the common-mode attribution are zero for every pixel, and the other coordinate receives the whole of $F$ when the baseline is non-fluorescent. In the differential mode the coefficient is $r'g_\text{in}/(1 - d)$ and the displacement is $F$ divided by it. Both choices put the direction to which the retrieval is blind on an axis. They use the band ratio $d$. If $d$ is wrong, reflected light is credited to fluorescence, and the attribution is still complete.

> **Why?** The value of $F$ does not depend on the coordinates, and neither does the total. Why is it legitimate to choose the coordinates at all, and what would make the choice dishonest?

## 6. LRP: a conservation rule

**Layer-wise relevance propagation** starts from $R = f$ at the output and hands it down. For a layer $z_k = \sum_ja_jw_{jk} + b_k$ the family of rules used here is

$$R_j = \sum_k\frac{a_j\,\rho(w_{jk})}{\sum_{j'}a_{j'}\rho(w_{j'k}) + \rho(b_k)}\,R_k, \qquad \rho(w) = w + \gamma\max(w, 0),$$

and ReLU layers pass relevance through. LRP-0 is $\gamma = 0$; the $\epsilon$-rule adds a small term of the sign of the denominator to it. **Conservation:** summing over $j$, $\sum_jR_j = \sum_kR_k$ minus what the bias terms absorb. Conservation holds by construction at each layer, for any rule of this form with non-vanishing denominators; it says nothing about which input deserves the relevance.

**Claim.** For a ReLU network LRP-0 is gradient times input.

*Derivation.* By induction from the top: suppose $R_k = z_k\,\partial f/\partial z_k$. Then $R_j = \sum_k\dfrac{a_jw_{jk}}{z_k}z_k\dfrac{\partial f}{\partial z_k} = a_j\dfrac{\partial f}{\partial a_j}$. Across a ReLU, $a = \max(z, 0)$ and $\partial f/\partial z = [z > 0]\,\partial f/\partial a$, so $z\,\partial f/\partial z = a\,\partial f/\partial a$: the relevance passes unchanged. (Units with $z_k = 0$ carry no relevance and are skipped.) The bias of unit $k$ absorbs $b_k\,\partial f/\partial z_k$. $\qquad\blacksquare$

Rules with $\gamma > 0$ damp negative contributions and give smoother maps. The price is implementation invariance. For one unit with weights $(2, -1)$ at $(1, 1)$ and $\gamma = 1$ the output 1 is split as $(1.333, -0.333)$; if the weight 2 is realised as two connections $3$ and $-1$ from copies of the same input, the same function gives $(1.25, -0.25)$. LRP assumes that the chosen decomposition of the network into layers is meaningful.

## 7. Grad-CAM

For a convolutional layer with maps $A_{kp}$,

$$\alpha_k = \frac1N\sum_p\frac{\partial f}{\partial A_{kp}}, \qquad M_p = \mathrm{relu}\Big(\sum_k\alpha_kA_{kp}\Big),$$

enlarged to the input size. It is gradient times activation with the gradient averaged over positions.

**Claim.** If the head is $f = \sum_kw_k\,\frac1N\sum_pA_{kp} + b$, then before the final ReLU $M_p = \frac1N\sum_kw_kA_{kp}$ and $\sum_pM_p = f - b$.

*Derivation.* $\partial f/\partial A_{kp} = w_k/N$ for every $p$, hence $\alpha_k = w_k/N$. Insert and sum over $p$. $\qquad\blacksquare$

What it assumes: that a position in the feature map still corresponds to a position in the input (small receptive field, no mixing); that one weight per map is enough, which is exact for the head above and an approximation otherwise; that zero activation is the right reference; and that negative evidence can be dropped. The last is a choice for classification. For a regression it removes every region that lowers the value.

## 8. Regression and dense outputs

- **Units and baseline.** In a regression the attribution has the unit of the output. "0.03 from this patch" has a meaning only with "compared with a non-fluorescent target of the same reflectance". For a class score the baseline is often left implicit; for a physical quantity it cannot be.
- **Which output.** A dense network has one output per pixel. For a selected pixel the attribution lies inside the receptive field. It shows what the network reads to produce that pixel, typically a smoothing kernel.
- **Plot mean.** By linearity, with a common baseline, $a_i\big(\tfrac1N\sum_pf_p\big) = \tfrac1N\sum_pa_i(f_p)$. The map for the mean cannot tell how far the contributions travelled, and the map for a pixel does not represent the plot.
- **Additive truth.** If $f = \frac1N\sum_p\psi(F_p)$, every pixel receives exactly $(\psi(F_p) - \psi(F_p'))/N$ on any path, because $f$ is a sum of functions of separate pixels. The lab uses this to test the methods. Real frames offer no such truth.
- **Not an uncertainty.** An uncertainty budget needs the gradient at $\mathbf x$, $u^2 = \mathbf J\Sigma\mathbf J^\top$. Replacing $\mathbf J$ by attributions or by $\bar{\mathbf g}$ is wrong wherever $f$ is curved.

## 9. Vision transformers

Gradients and integrated gradients need only differentiability and apply unchanged. Attention is a different object. In one head the class token receives $\sum_pA_{0p}\mathbf v_p$ with weights $A_{0p} \ge 0$ that sum to one, and a contribution to the output is, to first order, $A_{0p}\,(\mathbf u\cdot\mathbf v_p)$ with $\mathbf u$ the gradient of the output with respect to what the token receives. The weight is one of two factors. With $A = (0.9, 0.1)$ and $\mathbf u\cdot\mathbf v = (0, 5)$ the contributions are 0 and 0.5.

Attention weights therefore do not show: **the sign** of an effect; **which output** is meant, if several are read from the same token; **the content** that was moved; **what later layers did** with it; or an amount in units of the output. Attention rollout multiplies the matrices of the layers, with half an identity added for the residual path. It addresses the mixing across layers and none of the other points. Attention may still correlate with the relevant region. In the lab the correlation with one and the same cause changes sign between two networks of about the same accuracy.

## 10. Worked example

Default scene, $r = 0.40$, $F = 1.5$; network equal to the retrieval, $\boldsymbol\beta = (1.667, -0.667)$.

| Baseline | $L_\text{in}$ | $L_\text{out}$ | $r$ or $c$ | $F$ or $\delta$ | $\sum\lvert a\rvert / \lvert\sum a\rvert$, bands |
|---|---|---|---|---|---|
| zero radiance | 104.36 | $-102.86$ | 0 | 1.50 | 138 |
| $r' = 0.30$, $F' = 0$ | 27.96 | $-26.46$ | 0 | 1.50 | 36 |
| same $r$, $F' = 0$ | 2.50 | $-1.00$ | 0 | 1.50 | 2.3 |

1. Second row: $\Delta\mathbf x = 0.10\,(152.79, 381.97) + 1.5 = (16.78, 39.70)$; times $\boldsymbol\beta$.
2. Modes relative to $\mathbf L' = (45.84, 114.59)$: $x_i/L'_i = (1.366, 1.346)$, so $\Delta c = 0.356$ and $\delta = 0.0196$. Coefficients: $\boldsymbol\beta^\top\mathbf L' = 0$ and $45.84/0.6 = 76.4$. The fluorescence signal is a differential reading of 2 %.
3. A network whose first gradient entry is 1 % too large: bands against zero 105.40 and $-102.86$, sum 2.54. In $(r, F)$ the error stands alone: $0.40 \times 0.01667 \times 152.79 = 1.02$ for the reflectance, which should be zero, and 1.525 for the fluorescence. (In common and differential mode relative to $\mathbf L'$: 1.04 and 1.51.)
4. In the lab, trained networks have $\mathbf J\mathbf g$ below 0.1 in magnitude, against products of 180 to 190 that cancel.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| I2, differentiable along the path | The total holds (ReLU), the shares depend on the implementation |
| Enough steps | Gap of order $1/m$ for ReLU networks: report it |
| Baseline inside the training range | $f(\mathbf x')$ is an extrapolation; two networks with the same skill give different totals |
| H1, no biases | Gradient times input and LRP-0 leave a part on the biases |
| Linear change of coordinates | For a non-linear change the straight path changes and $a_{z,k}$ must be recomputed along the new one |
| Known band ratio $d$ | Reflected light is credited to fluorescence |
| Grad-CAM: linear head on pooled maps | The map no longer adds up, and the localisation is not guaranteed |
| The network is right | Every attribution is a faithful account of a wrong function |

## 12. Common misconceptions

1. *"The gradient shows what the network used."* It shows what a small change would do. In a saturated region it is small where the contribution is large.
2. *"Complete means correct."* Completeness fixes the sum. Baseline, coordinates and path fix the shares.
3. *"ReLU networks are differentiable almost everywhere, so there is no issue."* Almost everywhere in the input space, not along your path.
4. *"Both bands are important, with opposite sign."* The pair is, through a difference of about 1 % of its size.
5. *"LRP conserves relevance, so the map decomposes the prediction."* Only if the biases' share is small.
6. *"The attention map shows where the model looks, hence why it decided."* It has no sign, no output and no reference.
7. *"The map looks plausible on my frames."* There is no ground truth there. Use a null target, where the answer is known to be zero.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Integrated gradients | $a_i = \Delta x_i\int_0^1\partial_if\,d\alpha$; $\sum a_i = f(\mathbf x) - f(\mathbf x')$ | locally Lipschitz; differentiable a.e. along the path |
| ReLU networks | total always complete; shares need I2 | finitely many linear pieces |
| Gradient times input | $f = \mathbf z^\top\nabla f$; with biases $+\sum_l\mathbf b_l^\top\nabla_{\mathbf b_l}f$ | homogeneity |
| Coordinates | $a_{z,k} = \Delta z_k(T^\top\bar{\mathbf g})_k$ | affine change |
| LRP-0 | equals gradient times input | ReLU network |
| Grad-CAM | $\sum_pM_p = f - b$ before the ReLU | linear head on spatial means |
| Dense outputs | attribution of a mean is the mean of the attributions | common baseline |

- Integrated gradients, axioms: Sundararajan, Taly & Yan (reading list). LRP and its rules: Samek et al. (reading list); Bach et al., PLoS ONE 10 (2015). Grad-CAM: Selvaraju et al. (reading list). Explanations in remote sensing: Höhl et al. (reading list).
- Attention: Abnar & Zuidema, "Quantifying attention flow in transformers" (ACL 2020), for rollout; Jain & Wallace, "Attention is not explanation" (NAACL 2019), and the reply by Wiegreffe & Pinter, "Attention is not not explanation" (EMNLP 2019).
- Absolutely continuous functions and Rademacher's theorem: a textbook on real analysis, for instance Folland, *Real Analysis*, for the first and Evans & Gariepy, *Measure Theory and Fine Properties of Functions*, for the second.
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
