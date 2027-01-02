# Solutions — Week 3.9

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The factor $d = 0.4$ multiplies the error of $L_\text{out}$, and the error of $L_\text{out}$ caused by a displacement is its gradient times $\boldsymbol\delta$. The reflected light in the continuum band is $1/d$ times brighter, so its gradient is $1/d$ times steeper, and the product is the same. The factor helps only against errors that do not scale with the signal. What does change is the noise: interpolation smooths the noise of the band that is resampled, which alters the noise of $F$ and its correlation between pixels, not the misregistration.

**Section 8.** The step from single pixels to their mean. Calibration of pixels is a statement about each marginal distribution, averaged over pixels and tiles. The mean of a plot depends on the joint distribution. If all pixels of a tile are wrong in the same direction, then pooled over many tiles the standardised errors are perfectly standard normal, and in each single tile the plot is as wrong as one pixel. The reliability diagram pools over exactly the grouping that carries the information.

---

## P1

(a) $\partial_xL_\text{in} = 0.03 \times 61.1 = 1.83$; $\delta F = 1.83 \times 0.05/0.6 = +0.153$. The same from $G\,\partial_x\ln r\,\delta_x = 101.86 \times 0.03 \times 0.05$.

(b) $\partial_xL_\text{out} = 0.03 \times 152.8 = 4.58$; $\delta F = -0.4 \times 4.58 \times 0.05/0.6 = -0.153$.

(c) Zero to first order, since $F$ is uniform (here exactly, because the map of $F$ is constant and is only moved). With a gradient of 0.1 per pixel: $0.1 \times 0.05 = 0.005$, the shift of the map.

(d) $0.15/(101.86 \times 0.03) = 0.049$ pixel.

## P2

(a) $\hat F - F = \{[\tilde L_\text{in} - d\,L_\text{out}] - [L_\text{in} - d\,L_\text{out}]\}/(1 - d) = [L_\text{in}(\mathbf x + \boldsymbol\delta) - L_\text{in}(\mathbf x)]/(1 - d)$, exactly, with $d$ known. Taylor's theorem (twice differentiable radiance) gives $\big(\mathbf g\cdot\boldsymbol\delta + \tfrac12\boldsymbol\delta^\top H\boldsymbol\delta\big)/(1 - d)$. For the other band: $-d\,[L_\text{out}(\mathbf x + \boldsymbol\delta) - L_\text{out}(\mathbf x)]/(1 - d) \approx -d\,\nabla L_\text{out}\cdot\boldsymbol\delta/(1 - d)$; with uniform $d$, $d\,\nabla L_\text{out} = \nabla L_\text{in} - (1 - d)\nabla F$, hence $-\mathbf g\cdot\boldsymbol\delta/(1 - d) + \nabla F\cdot\boldsymbol\delta$.

(b) First order: the mean is zero and the variance $\mathbb E[(\mathbf g\cdot\boldsymbol\delta)^2]/(1 - d)^2 = \mathbf g^\top\Sigma_\delta\mathbf g/(1 - d)^2$, with $\mathbf g$ fixed. Second order: $\mathbb E[\tfrac12\boldsymbol\delta^\top H\boldsymbol\delta] = \tfrac12\mathrm{tr}(H\,\mathbb E[\boldsymbol\delta\boldsymbol\delta^\top]) = \tfrac12\mathrm{tr}(H\Sigma_\delta)$, over $1 - d$. Scene average, with $\boldsymbol\delta$ independent of the scene: $\mathbb E[\mathbf g^\top\Sigma_\delta\mathbf g] = \mathbb E[\mathrm{tr}(\mathbf g\mathbf g^\top\Sigma_\delta)] = \mathrm{tr}(\Gamma\Sigma_\delta)$.

(c) $\mathbb E[\partial_iL(\mathbf x)\,\partial_jL(\mathbf x')] = \partial_{x_i}\partial_{x'_j}C(\mathbf x - \mathbf x') = -\partial_i\partial_jC(\mathbf h)$; set $\mathbf h = 0$. The Gaussian form is $\sigma_L^2(1 - h^2/2\ell^2 + \dots)$, so $\Gamma = (\sigma_L/\ell)^2I$. Each axis has gradient $9.17/3 = 3.06$ per pixel; the rms error is $3.06 \times 0.05 \times \sqrt2/0.6 = 0.36$.

## P3

(a) $\partial Z/\partial p = -fb/p^2 = -Z^2/(fb)$ and $u(p) = \sqrt2\sigma$: $u(Z) = \sqrt2\,\sigma Z^2/(fb) = 1.414 \times 0.1 \times 900/200 = 0.64$ m. With $b = 0.5$ m: 0.127 m.

(b) $\delta_x = fb\,[1/(Z_0 - h) - 1/Z_0] = fb\,h/(Z_0(Z_0 - h))$. For $h = 0.3$ m: $200 \times 0.3/(30 \times 29.7) = 0.067$ pixel; with $b = 0.5$ m, 0.337 pixel.

(c) $\big(\sqrt2\,\sigma Z^2/(fb)\big)\big(fb/Z^2\big) = \sqrt2\,\sigma$. Whatever the baseline, a displacement measured by one match is uncertain by $\sqrt2\,\sigma = 0.14$ pixel. Correcting with the pair's own depth pays only where the parallax to be removed exceeds that, or where several matches can be averaged over ground of one height: at the short baseline, $0.02/0.067^2 = 4.5$, so five or more.

## P4

(a) Independent part $\sqrt{0.0484 - 0.0289} = 0.140$. Plot mean: $\sqrt{0.17^2 + 0.140^2/400} = 0.170$. Under independence: $0.22/20 = 0.011$. The interval has half-width $1.96 \times 0.011 = 0.0216$ against an error of standard deviation 0.170: coverage $2\Phi(0.127) - 1 = 10\,\%$.

(b) The expected loss is $\sum_i\mathbb E_{p_i}[-\log q_i(y_i)]$. It depends on the joint distribution only through the marginals $p_i$, and these are $\mathcal N(\mu_i, 0.22^2)$ in both situations. The loss, its gradient in expectation and its minimiser are identical.

(c) Independent: $\sqrt{400 \times 0.25} = 10$ pixels. One class: the area is 0 or 400 with equal probability, standard deviation 200 pixels.

## P5

(a) Near the solution the model is linear with rows $\mathbf g_i^\top$ for the displacement, orthogonal to the columns for offset and gain. So $\Sigma_\delta = \sigma_D^2M^{-1}$, $M = \sum\mathbf g_i\mathbf g_i^\top$. Mean over pixels: $\frac1N\sum\mathbf g_i^\top\Sigma_\delta\mathbf g_i = \frac{\sigma_D^2}{N}\mathrm{tr}(MM^{-1}) = 2\sigma_D^2/N$. Divide by $(1 - d)^2$; $\sigma_D^2/(1 - d)^2$ is the noise variance of $F$.

(b) $0.63\sqrt{6/10\,000} = 0.0154$.

(c) The matches disagree with the transform by far more than their noise: there is displacement the transform cannot represent (parallax, distortion, motion). The covariance of the transform, which shrinks with the number of matches, describes the average field. For a pixel, add the structural variance, $s^2$ minus the matches' own variance; it does not shrink with more matches, it is an underestimate if the structure is finer than the patches, and it is correlated between neighbouring pixels.

## P6

(a) $\langle d\rangle = 0.390$. With $d_0 = 0.400$: $150 \times (0.390 - 0.400)/0.6 = -2.5$. With the blended depth: zero.

(b) $\langle L_\text{in}\rangle - \langle d\rangle\langle L_\text{out}\rangle = \mathrm{Cov}_w(d, R) + (1 - \langle d\rangle)F$. For two equal weights $\mathrm{Cov} = \tfrac14(d_1 - d_2)(R_1 - R_2) = \tfrac14 \times 0.020 \times 6 = 0.030$; divided by 0.61: $+0.049$, 3 % of $F$.

(c) The depth used is the blended depth of that ground point, with the same weights in both bands; and depth and reflected light are uncorrelated over the views, in particular if either is constant. (Then the result is $\langle F\rangle$.)

---

## C1

The regression pairs $L_\text{out}(\mathbf x)$ with $L_\text{in}(\mathbf x + \boldsymbol\delta)$. Their covariance is $d\,\sigma_\text{out}^2\,\rho(\boldsymbol\delta)$, so the slope is $d\,\rho(\boldsymbol\delta)$ with $\rho = e^{-0.09/18} = 0.9950$: low by 0.50 %. The gain of Week 1.7 at $r = 0.40$ gives $\delta F = -101.86 \times (-0.00499) = +0.51$, a third of the signal, in the same direction for all pixels of that reflectance. It is the attenuation of Week 1.6 with a different cause, and more pixels do not help. This comes on top of the pixel-level errors of Result 1.

## C2

Noise $0.258/32 = 0.0081$; registration $0.34 \times 0.062 = 0.021$; common 0.03. Total $\sqrt{0.0081^2 + 0.021^2 + 0.03^2} = 0.038$. From the per-pixel values and $1/\sqrt N$: $\sqrt{0.258^2 + 0.34^2 + 0.03^2}/32 = 0.013$. The naive value is low by a factor of nearly three; the largest term is the one that is invisible in a single pixel.

## C3

The exact guarantee holds for pixels exchangeable with the calibration pixels: further pixels of the same 200 tiles, chosen at random. For a random pixel of a new tile it holds only approximately, and averaged over tiles. Pixels of a new tile share a calibration and a registration error that none of the 51 200 has, so the number of independent pieces of evidence is 200. And it says nothing about a mean. For the plot: one score per tile, $s_j = |\hat{\bar F}_j - \bar F_j|$, or divided by a stated standard deviation; the tiles are exchangeable with the new one. $k = \lceil 201 \times 0.95\rceil = 191$; the interval is $\hat{\bar F} \pm s_{(191)}$, with coverage at least 95 % over tiles. It holds for plots of this size under the same conditions.
