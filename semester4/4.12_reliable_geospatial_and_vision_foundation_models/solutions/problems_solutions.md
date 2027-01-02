# Solutions — Week 4.12

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** $\sigma^2$ is the mean squared residual of a linear function of 32 numbers. It contains the noise of the reference labels ($0.15^2 = 0.0225$ of $0.44^2 = 0.1936$, or 12 %), what the encoder has discarded (Result 3b), and what it has kept in a form that a linear head cannot use. The first part belongs to the reference and stays the same in another region if the reference method does. The other two depend on how the home tiles are distributed: in a region where the discarded quantity varies more, or has another mean, they change, and a changed mean is a bias and not a variance. "Aleatoric" is the right name for none but the first part.

**Section 7.** "In distribution" needs a reference: which distribution, and for which component. The pretraining set is the reference for the encoder: it says that the encoder can describe the tile about as well as others. The head was fitted on the labelled tiles and extrapolates from those; conformal calibration refers to the calibration tiles. In the lab region C was part of the pretraining set, its tiles lie far from the labelled ones in the embedding (AUROC 0.96), and the coverage there is 0.35. Coverage of the Earth by unlabelled images does not provide a single label.

---

## P1

(a) $u_\text{ep}^2 = \frac{\sigma^2}{400}(1 + D^2)$; mean $D^2 = 32$; $u_\text{ep} = 0.44\sqrt{33/400} = 0.126$.

(b) $0.44\sqrt{251/400} = 0.349$; $\sqrt{0.44^2 + 0.349^2} = 0.561$.

(c) $D^2 = n - 1 = 399$.

(d) $0.44\sqrt{251/4000} = 0.110$. The variance *of the fitted plane* at this point is ten times smaller. Whether the plane is the right function there was never tested: no label is near. If the relation bends outside home, the error keeps its size while the stated epistemic variance has shrunk by ten.

## P2

(a) $g(b, \mathbf w) = \frac1{2\sigma^2}\lVert\mathbf y - b\mathbf 1 - Z\mathbf w\rVert^2 + \frac a2\lVert\mathbf w\rVert^2$ is the negative log posterior up to a constant. It is quadratic, so $g = g_\text{min} + \frac12\boldsymbol\delta^\top H\boldsymbol\delta$ exactly, with $\boldsymbol\delta$ the deviation from the minimiser and $H$ the constant matrix of second derivatives. $\exp(-g)$ is a normal density with covariance $H^{-1}$: this is the Laplace approximation, without error. $H$ has the blocks $n/\sigma^2$, $\mathbf 1^\top Z/\sigma^2 = 0$ and $Z^\top Z/\sigma^2 + aI$. Setting the gradient to zero: $\sum_i(y_i - b) - \mathbf 1^\top Z\mathbf w = 0$ gives $b = \bar y$; $Z^\top(\mathbf y - b\mathbf 1 - Z\mathbf w) = a\sigma^2\mathbf w$ with $Z^\top\mathbf 1 = 0$ gives $\mathbf m = VZ^\top\mathbf y/\sigma^2$. The variance of $b + \mathbf z_\ast^\top\mathbf w$ is the sum $\sigma^2/n + \mathbf z_\ast^\top V\mathbf z_\ast$, since the covariance of $b$ and $\mathbf w$ is zero.

(b) $Z^\top Z = nS$, so $V = \frac{\sigma^2}n\big(S + \frac{a\sigma^2}nI\big)^{-1}$ and $u_\text{ep}^2 = \frac{\sigma^2}n\big(1 + D_a^2\big)$.

## P3

(a) $s$ has slope $\frac14$ at 0 and $\Phi(\lambda f)$ has $\lambda/\sqrt{2\pi}$, so $\lambda^2 = \pi/8$. With $\varepsilon \sim \mathcal N(0, 1)$: $\int\Phi(\lambda f)\mathcal N(f; m, v)df = P(\varepsilon \le \lambda f) = \Phi\big(\lambda m/\sqrt{1 + \lambda^2v}\big) \approx s\big(m/\sqrt{1 + \lambda^2v}\big)$.

(b) $\sqrt{1 + 3\pi/8} = 1.476$; $s(1.355) = 0.795$ (quadrature: 0.794; mode: 0.881). Limit: $s\big(2\sqrt{8/(3\pi)}\big) = s(1.843) = 0.863$.

(c) $m/\sqrt{1 + \pi v/8} > 0$ if and only if $m > 0$: no answer changes, so neither does the accuracy.

## P4

(a) Per standard deviation, $r$ moves the bands by $381.97 \times 0.04 = 15.28$ and $6.11$, $F$ by 0.5 and 0.5. Covariance
$$\begin{pmatrix}233.69 & 93.63\\ 93.63 & 37.60\end{pmatrix},$$
trace 271.30, determinant $\big(0.5\,(15.28 - 6.11)\big)^2 = 21.01$. Eigenvalues 271.22 and 0.0775; retained 99.97 %.

(b) With $\mathbf e = (0.928, 0.372)$: $\mathrm{Cov}(F, \text{code}) = 0.5 \times 0.5 \times (0.928 + 0.372) = 0.325$; share $0.325^2/(271.22 \times 0.25) = 0.0016$. From both bands: everything, $F = (L_\text{in} - dL_\text{out})/(1 - d)$.

(c) The head predicts the home mean: $\sigma \approx 0.5$, half-width $1.645 \times 0.5 = 0.822$, home coverage 90 %. With $F$ lower by 1: $\Phi\big((0.822 + 1)/0.5\big) - \Phi\big((-0.822 + 1)/0.5\big) = \Phi(3.645) - \Phi(0.355) = 0.361$.

(d) Compare the head's $\sigma$ (0.5) with the uncertainty of the labels, or report $R^2$ (near zero); fit a regression on physical band statistics, here the FLD contrast, and compare. Change: give the contrast as a standardised channel, so that ignoring it costs as much as ignoring brightness. Fine-tuning *on labels of F* would be another way; fine-tuning on other tasks did not help in the lab.

## P5

(a) $\Phi\big((0.947 - 1.239)/0.763\big) - \Phi\big((-0.947 - 1.239)/0.763\big) = \Phi(-0.383) - \Phi(-2.865) = 0.349$.

(b) $\lceil0.95(n + 1)\rceil \le n$ first holds at $n = 19$.

(c) Assume that the 12 regions and the new one are exchangeable. Use some tiles to fit the head, and then, from regions that were not used for fitting, one randomly drawn labelled tile each as calibration scores. With all 12 used for calibration (head fitted elsewhere), $k = \lceil13 \times 0.9\rceil = 12$: the 90 % interval uses the largest of the 12 scores and covers a random tile of the new region with probability at least 90 %. At 95 % it would be infinite. The guarantee averages over the draw of the regions. The 2000 tiles improve the head and the knowledge of each region; for the guarantee the number that counts is 12.

## P6

(a) Input: $\Delta = \sqrt{0.25 + 1.44} = 1.3$, $\Phi(1.3/\sqrt2) = 0.821$. Embedding: $\Delta = 0.5$, $\Phi(0.5/\sqrt2) = 0.638$.

(b) $\delta = 2\Phi(0.65) - 1 = 0.484$ and $\delta_h = 2\Phi(0.25) - 1 = 0.197 \le \delta$. Ceilings $\frac12 + \delta - \frac12\delta^2$: 0.867 and 0.678; both AUROCs are below theirs.

(c) $x_1$ and $x_2$ are independent, so the best head on the embedding predicts the home mean 0, with home $\sigma^2 = 1 + 1 = 2$. In the new region: the prediction does not change (up to the fitted slope, which is near zero); the last-layer variance and the distance rise slightly, because $x_1$ has moved by half a standard deviation; the bias is $-1.2$, or 0.85 of the stated $\sigma$. The distance reports the part of the shift that is harmless.

---

## C1

No, not plausibly. Given the calibration set the home coverage has the distribution $\text{Beta}(361, 40)$, with mean 0.900 and standard deviation 0.015. The binomial noise of 1000 independent tiles at 90 % is 0.0095. Together 0.018: the observed 82.4 % is 4.3 standard deviations low. The region differs. (If the tiles of the region come from a few fields, their effective number is smaller and the conclusion weaker.)

## C2

None, up to the tolerance of the optimiser. Ridge regression on fixed features is strictly convex, so all five heads converge to the same weights $\mathbf m$. In the terms of Week 3.5 the spread estimates $v_\text{init}$, the variance due to initialisation, and this is zero here. It says nothing about $v_\text{data}$ or the bias. To obtain a spread the members must differ in something that matters: bootstrap samples of the labelled tiles (this approximates last-layer uncertainty, which Result 1 gives without any ensemble), or the encoder (Result 3d), which also leaves common biases out.

## C3

$\delta d = 0.004$, so the contrast changes by $-0.004 \times 154.29 = -0.617$. Since the contrast contains $(1 - d)F = 0.6F$, this looks like a change of $F$ by $-1.03$ (for the full FLD formula, whose denominator changes too, the sensitivity of Week 1.7 gives $-254.6 \times 0.004 = -1.02$). At home the error is nearly the same for every tile and the standardisation subtracts it with the mean; only its variation with $L_\text{out}$ remains, $0.004 \times 15.28 = 0.061$ per standard deviation. It returns when $d$ changes and $\hat d$ does not: another sun angle, flying height or temperature of the filter shifts all contrasts of the flight, which the head reads as a change of $F$. The channel makes the encoder sensitive to fluorescence and to the calibration alike.
