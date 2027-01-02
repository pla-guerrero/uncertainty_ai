# Solutions — Week 4.2

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The gap says that the numbers add up to $f(\mathbf x) - f(\mathbf x')$. (1) The baseline may be meaningless: at zero radiance the lab's two networks give 0.31 and 0.17 for the same quantity, because neither was trained there. (2) The coordinates may make the map unreadable: two large opposite numbers per pixel. (3) The network may be wrong: an attribution is a faithful account of the function, and a wrong band ratio is credited to fluorescence with the same small gap. Also acceptable: the path runs in a kink, so the shares depend on the implementation; the wrong output was attributed (a plot mean instead of a pixel).

**Section 5.** An attribution answers "how much of the difference is due to *this* quantity", and the list of quantities is part of the question. Bands are one list, reflectance and fluorescence another; the function is the same. Choosing coordinates is legitimate if they have a meaning that was fixed without looking at the result: here the instrument supplies them, through the ratio of the two readings of a non-fluorescent target. It is dishonest to search over coordinates until the attribution supports a story, or not to report the choice. For a single non-zero $\bar{\mathbf g}$ and $\Delta\mathbf x$ with a non-zero total there is always a linear change of coordinates that puts the whole difference on one axis.

---

## P1

(a) $\Delta L_\text{in} = 7.639 + 1.5 = 9.139$; $\Delta L_\text{out} = 0.05 \times 381.97 + 1.5 = 20.599$.

(b) $1.6667 \times 9.139 = 15.232$; $-0.6667 \times 20.599 = -13.732$; sum 1.500.

(c) 0 and 1.5, because $\boldsymbol\beta^\top\mathbf g = 1.6667 \times 152.79 - 0.6667 \times 381.97 = 0$ and $\boldsymbol\beta^\top\mathbf 1 = 1$.

(d) The second. It needs the ratio of the two bands for a non-fluorescent target, $d$, and a statement of the baseline. The first table may be given as well, but not as "importance": its entries change from 104 to 15 to 2.5 with the reflectance of the baseline while the result stays at 1.5.

## P2

(a) Let $h(\alpha) = f(\mathbf x' + \alpha\,\Delta\mathbf x)$. $f$ is locally Lipschitz, so $h$ is Lipschitz on $[0, 1]$, hence absolutely continuous, and $h(1) - h(0) = \int_0^1h'\,d\alpha$. If $f$ is differentiable at $\mathbf x' + \alpha\,\Delta\mathbf x$ for almost every $\alpha$, the chain rule gives $h'(\alpha) = \sum_i\partial_if\,\Delta x_i$ there. Integrate, and exchange the finite sum and the integral. The Lipschitz condition is used for the fundamental theorem. Differentiability *along the path* is used for the chain rule. Differentiability almost everywhere in the input space is not enough, since the path has measure zero.

(b) On the path $x_2 - x_1 = 0$, so the software's gradient is $(1 - s, s)$ with $s = \mathrm{relu}'(0)$. For $s = 0$: attributions $(2, 0)$, sum 2 $= \max(2, 2)$. For $s = 1$: $(0, 2)$, sum 2. The total does not depend on $s$, because the unit's argument does not change along the path. The shares do.

## P3

(a) The unit is active, $f = 0.5$, gradient $(2, -1)$. Gradient times input: $(2, -0.5)$, sum 1.5; the bias contributes $-1 \times 1 = -1$. Together 0.5.

(b) Along the path the argument is $1.5\alpha - 1$, positive for $\alpha > 2/3$. The averaged gradient is $\tfrac13(2, -1)$, so the attributions are $(0.667, -0.167)$, sum $0.5 = f(\mathbf z) - f(0)$.

(c) Integrated gradients. The network is not homogeneous, so the gradient is not constant along the ray: the unit is off for the first two thirds of the path. Gradient times input uses the slope at the end for the whole path and needs the bias term to correct the sum.

## P4

(a) $\gamma = 0$: $(2, -1)$. $\gamma = 1$: $\rho(w) = (4, -1)$, denominator 3, relevances $(1.333, -0.333)$.

(b) $\gamma = 0$: $(3 - 1, -1) = (2, -1)$, as before. $\gamma = 1$: $\rho = (6, -1, -1)$, denominator 4, relevances $(1.5 - 0.25, -0.25) = (1.25, -0.25)$.

(c) Implementation invariance. It holds in this example for $\gamma = 0$, where LRP is gradient times input, and fails for $\gamma = 1$; for any $\gamma > 0$ the first input receives $(2 + 2\gamma)/(1 + 2\gamma)$ in one version and $(2 + 3\gamma)/(1 + 3\gamma)$ in the other, which differ. Both are conserving.

## P5

(a) $\bar A_1 = 1$, $\bar A_2 = 0.75$, $f = 2 - 0.75 + 0.1 = 1.35$. $\alpha = (2/4, -1/4) = (0.5, -0.25)$. Map: $(0.5, -0.5, 0, 1.25)$; sum $1.25 = f - 0.1$.

(b) $(0.5, 0, 0, 1.25)$, sum 1.75. The second position lowers the value by 0.5, and the map no longer says so. For a class score that may be acceptable; for a regression output the region that pulls the value down is part of the explanation.

## P6

(a) Gradient $e^{-3} = 0.0498$; path average $(1 - e^{-3})/3 = 0.3167$; attribution $3 \times 0.3167 = 0.950$.

(b) $0.0498 \times 0.733 = 0.0365$ and $0.3167 \times 0.733 = 0.232$. The law of propagation uses the derivative at the estimate, the first value. The other is 6.4 times too large: it describes the average slope between $F = 0$ and $F = 3$, where the quantity is not.

(c) Only roughly. For normal $F$ the exact standard deviation of $e^{-F}$ is $e^{-3}\,e^{u^2/2}\sqrt{e^{u^2} - 1} = 0.055$, half as large again as the first-order value, because the slope changes by a factor of about two within one standard deviation.

---

## C1

A common relative error $\varepsilon$ moves the output by $\varepsilon\,\mathbf J\mathbf x$. Retrieval: $0.02 \times 1.5 = 0.030$, by Euler's identity. Network: $\mathbf J\mathbf x = 1.6833 \times 62.6155 - 0.6667 \times 154.2887 = 2.544$, so 0.051. The 1 % error of one gradient entry has raised the sensitivity to common errors by 70 %. Gradient times input against the zero baseline is the same number, read as a sensitivity to a common scale.

## C2

Reflectance: $0.43 \times 0.10 = 0.043$. Fluorescence: $0.584 \times 2.0 = 1.168$. Total 1.211, exactly the model's change of output. The fluorescence differs by 2.0. The model credits 58 % of it, since it was trained on noisy inputs and shrinks towards the population mean (Week 3.2), and it credits something to reflectance, which should have none. The attribution describes the model correctly. Its second number would not be evidence of a low fluorescence, and its first number is a diagnostic of the training.

## C3

$|\rho| > 0.33$ (from $t_{34} = 2.03$). With 20 independent variables the chance of at least one is $1 - 0.95^{20} = 64\,\%$. With positively correlated neighbours, in the map and in the variables alike, the effective number of patches is below 36, chance correlations are larger than the formula assumes, and the chance of a false finding is higher still. Name the variable before looking, or correct for the 20 tests (Week 1.4), and calibrate the null distribution with unrelated maps of the same smoothness.
