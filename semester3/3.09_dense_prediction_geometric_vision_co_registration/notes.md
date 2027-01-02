# Week 3.9 — Dense prediction, geometric vision, co-registration

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf x = (x, y)$ pixel position; $\boldsymbol\delta$ registration error in pixels with covariance $\Sigma_\delta$; $\mathbf g = \nabla L_\text{in}$ and $H$ the gradient and Hessian of the in-band radiance; $C(\mathbf h)$, $\rho(\mathbf h)$, $\gamma(\mathbf h)$ covariance, correlation and semivariogram of $L_\text{in}$ over the scene (Week 2.2); $\Gamma = \mathbb E[\mathbf g\mathbf g^\top]$; $\sigma_L, \ell$ standard deviation and correlation length of $L_\text{in}$; $f$ focal length in pixels, $b$ baseline, $Z$ range, $p$ disparity, $h$ height above the plane of alignment; $G = rE_\text{in}/(\pi(1-d)) = 101.86$ (Week 1.7, default scene); $w_k$ blending weights, $\langle\cdot\rangle$ the average with these weights; $\mathbf z$ latent vector.

**Illustrative values, used throughout and not properties of an instrument:** reflectance contrast 15 % with $\rho(\mathbf h) = e^{-h^2/2\ell^2}$ and $\ell = 3$ pixels, hence a gradient of 5 % per pixel and axis (rms) and $\sigma_L = 9.17$; $f = 2000$ pixels, $b = 0.10$ m, $Z = 30$ m; canopy relief with a standard deviation of 0.3 m.

## 1. The problem

The retrieval subtracts two nearly equal numbers that come from two cameras. Every earlier budget assumed that they come from the same piece of ground. This week removes that assumption. It derives what a misregistration does to $F$, where misregistration comes from in a pair with a baseline, and how well it can be known. It then asks the matching question about a predicted map: what a per-pixel uncertainty does and does not say about a plot, and how to sample whole maps whose pixels err together.

## 2. Convention

A band with registration error $\boldsymbol\delta$ records $\tilde L(\mathbf x) = L(\mathbf x + \boldsymbol\delta)$: the pixel labelled $\mathbf x$ shows the ground at $\mathbf x + \boldsymbol\delta$. If instead $\boldsymbol\delta$ is defined as the movement of the image content, all first-order signs below are reversed. The true signal model is $L_\text{in} = d\,L_\text{out} + (1 - d)F$ at each ground point.

## 3. Result 1: the misregistration error

**Assumptions.** **G1** $L_\text{in}$ is twice continuously differentiable on the scale of $\boldsymbol\delta$. **G2** $d$ is known and the same at $\mathbf x$ and $\mathbf x + \boldsymbol\delta$. **G3** Nothing else is wrong.

**Claim.** With the in-band image displaced,

$$\delta F(\mathbf x) = \frac{L_\text{in}(\mathbf x + \boldsymbol\delta) - L_\text{in}(\mathbf x)}{1 - d} = \frac{\nabla L_\text{in}\cdot\boldsymbol\delta}{1 - d} + \frac{\boldsymbol\delta^\top H\,\boldsymbol\delta}{2(1 - d)} + o(|\boldsymbol\delta|^2) .$$

With the out-of-band image displaced by the same $\boldsymbol\delta$, and $d$ additionally uniform,

$$\delta F(\mathbf x) = -\frac{d\,\nabla L_\text{out}\cdot\boldsymbol\delta}{1 - d} + O(|\boldsymbol\delta|^2) = -\frac{\nabla L_\text{in}\cdot\boldsymbol\delta}{1 - d} + \nabla F\cdot\boldsymbol\delta + O(|\boldsymbol\delta|^2) .$$

*Derivation.* The retrieval is linear in the radiances. Replacing $L_\text{in}(\mathbf x)$ by $L_\text{in}(\mathbf x + \boldsymbol\delta)$ in $(L_\text{in} - d\,L_\text{out})/(1 - d)$ changes it by the difference of the two values over $1 - d$; this is exact. Taylor's theorem under G1 gives the expansion. Replacing $L_\text{out}$ instead gives $-d\,[L_\text{out}(\mathbf x + \boldsymbol\delta) - L_\text{out}(\mathbf x)]/(1 - d)$. With uniform $d$ the signal model differentiates to $d\,\nabla L_\text{out} = \nabla L_\text{in} - (1 - d)\nabla F$, which gives the last form. $\qquad\blacksquare$

**What it means.**

- **In units of reflectance.** With $\nabla L_\text{in} = L_\text{refl}\nabla\ln r + \nabla F$ and $L_\text{refl} = rE_\text{in}/\pi$, the leading term is $G\,\nabla\ln r\cdot\boldsymbol\delta$. A displacement acts as a relative error of the reflected light equal to the relative change of reflectance across it. The gain is the one for the band depth (Week 1.7), so the tolerance is the same: $|\nabla\ln r\cdot\boldsymbol\delta| \le 0.147\,\%$ for 10 % of $F$ at $r = 0.40$. With 5 % per pixel, that is **0.029 pixel**. A tenth of a pixel gives 0.51, a third of $F$.
- **Which band is displaced** changes the sign. The two sizes differ only through $\nabla F$: the factor $d$ is made up for by the larger gradient of $L_\text{out}$.
- **Both bands displaced together:** the sum of the two is $\nabla F\cdot\boldsymbol\delta$. The map is shifted and nothing is amplified. Relative registration between the bands and absolute georeferencing are different requirements, and the first is far stricter.
- If $d$ varies over the sensor and the in-band image is displaced without its depth map (G2 fails), $+G\,\nabla\ln d\cdot\boldsymbol\delta$ is added. It is small, because $d$ varies over the frame and not over a pixel, and it vanishes if the depth map is resampled with the image.

> **Why?** Resampling the out-of-band image onto the in-band grid, instead of the reverse, seems attractive because its noise and its error are multiplied by $d = 0.4$. Why does it not reduce the misregistration error?

## 4. Result 2: over a scene, over a selection, over a plot

**Assumptions.** **S1** $L_\text{in}$ is second-order stationary with covariance $C(\mathbf h)$, twice differentiable at 0. **S2** $\boldsymbol\delta$ is fixed, or random and independent of the scene. **S3** (only for (c)) $L_\text{in}$ is a Gaussian field.

**Claim.** (a) For fixed $\boldsymbol\delta$ the scene average of $\delta F$ is zero and its mean square is exactly $2\gamma(\boldsymbol\delta)/(1 - d)^2$.
(b) For random $\boldsymbol\delta$ with mean zero and covariance $\Sigma_\delta$: at a given pixel, to first order, $u^2(\delta F) = \mathbf g^\top\Sigma_\delta\,\mathbf g/(1 - d)^2$, and to second order the mean is $\mathrm{tr}(H\Sigma_\delta)/(2(1 - d))$. Over the scene,

$$\mathbb E[\delta F^2] = \frac{\mathrm{tr}(\Gamma\,\Sigma_\delta)}{(1 - d)^2} \ \text{(leading order)}, \qquad \Gamma = -\nabla\nabla^\top C(\mathbf h)\big|_{\mathbf h = 0} .$$

(c) Among pixels whose in-band radiance is $l$, $\ \mathbb E[\delta F \mid L_\text{in}(\mathbf x) = l] = -\big(1 - \rho(\boldsymbol\delta)\big)(l - \mu)/(1 - d)$.
(d) The first-order error averaged over a plot $B$ with outward normal $\mathbf n$ is $\ \overline{\delta F} = \dfrac{1}{(1 - d)\,|B|}\displaystyle\oint_{\partial B} L_\text{in}\,(\mathbf n\cdot\boldsymbol\delta)\,ds$.

*Derivation.* (a) Stationarity makes $\mathbb E[L_\text{in}(\mathbf x + \boldsymbol\delta)] = \mathbb E[L_\text{in}(\mathbf x)]$; the mean square of the increment is $2\gamma(\boldsymbol\delta)$ by the definition of the semivariogram. (b) $\mathbb E[(\mathbf g\cdot\boldsymbol\delta)^2] = \mathbf g^\top\mathbb E[\boldsymbol\delta\boldsymbol\delta^\top]\mathbf g$, and $\mathbb E[\boldsymbol\delta^\top H\boldsymbol\delta] = \mathrm{tr}(H\Sigma_\delta)$. Averaging the first over the scene, $\mathbb E[\mathbf g^\top\Sigma_\delta\mathbf g] = \mathrm{tr}(\mathbb E[\mathbf g\mathbf g^\top]\Sigma_\delta)$ by S2. For $\Gamma$, differentiate $C(\mathbf x - \mathbf x') = \mathrm{Cov}(L(\mathbf x), L(\mathbf x'))$ once in $x_i$ and once in $x'_j$: $\mathrm{Cov}(\partial_iL, \partial_jL) = -\partial_i\partial_jC(\mathbf h)$, at $\mathbf h = 0$. (c) For a bivariate normal pair with equal means $\mu$ and variances and correlation $\rho$, $\mathbb E[L(\mathbf x + \boldsymbol\delta) \mid L(\mathbf x) = l] = \mu + \rho\,(l - \mu)$; subtract $l$ and divide. (d) $\boldsymbol\delta$ is constant, so $\nabla L\cdot\boldsymbol\delta = \nabla\cdot(L\boldsymbol\delta)$, and the divergence theorem applies. $\qquad\blacksquare$

**What it means.**

- For the Gaussian covariance $\Gamma = (\sigma_L/\ell)^2I$, and the rms error for a displacement of length $|\boldsymbol\delta|$ is $\sigma_L|\boldsymbol\delta|/(\ell(1 - d))$. The exact form (a) saturates at $\sqrt2\,\sigma_L/(1-d)$ once the two bands see unrelated ground. The mean term in (b) is a blur: peaks are lowered and hollows filled.
- **(c) is the dangerous one.** The average over all pixels is zero, but most uses select pixels. Choosing sunlit leaves by brightness selects pixels whose displaced partner is less extreme: regression to the mean, the attenuation of Week 1.6 in another form. For an isotropic scene the bias does not depend on the direction of $\boldsymbol\delta$, and averaging over more pixels or frames with the same $|\boldsymbol\delta|$ does not remove it. For pixels one standard deviation above the mean and brighter it is $-0.11$ at 0.3 pixel and $-1.2$ at one pixel in the lab.
- **(d) A plot mean depends on its border only.** The interior cancels. For square plots placed without regard to the scene, with $w \gg \ell$, the standard deviation of $\overline{\delta F}$ is the per-pixel rms times $\ell w^{-3/2}\sqrt{2\sqrt{2\pi}\,\ell}$. It falls faster than the $1/w$ of independent errors, and starts higher: the two meet at $w = 2\sqrt{2\pi}\,\ell^3 \approx 135$ pixels here. For $w = 32$ the plot error is twice the naive value. If the border follows a field edge, the radiances on opposite sides differ systematically and so does the error.
- In (b) the randomness of $\boldsymbol\delta$ is between registrations. Within one registration, two pixels have error covariance $\mathbf g(\mathbf x)^\top\Sigma_\delta\,\mathbf g(\mathbf x')/(1 - d)^2$: a per-pixel map of $u(\delta F)$ omits this.

## 5. Result 3: the covariance of a triangulated point

**Assumptions.** **T1** A rectified pair: a point at $(X, Z)$ has image coordinates $x_1 = fX/Z$ and $x_2 = x_1 - p$ with $p = fb/Z$. **T2** Independent noise of standard deviation $\sigma$ on $x_1$ and on $x_2$; $f$ and $b$ exact. **T3** $\sigma \ll p$.

**Claim.** With $Z = fb/p$ and $X = b\,x_1/p$,

$$\mathrm{Cov}(X, Z) = \frac{\sigma^2b^2}{p^4}\begin{pmatrix} x_1^2 + x_2^2 & f(x_1 + x_2) \\ f(x_1 + x_2) & 2f^2 \end{pmatrix}, \qquad u(Z) = \frac{\sqrt2\,\sigma\,Z^2}{fb} .$$

The variance of the depth grows as $Z^4$. To second order, $\mathbb E[\hat Z] = Z\,(1 + 2\sigma^2/p^2)$.

*Derivation.* $\partial p/\partial x_1 = 1$, $\partial p/\partial x_2 = -1$. Hence $\partial Z/\partial x_1 = -fb/p^2$, $\partial Z/\partial x_2 = +fb/p^2$; $\partial X/\partial x_1 = b/p - b\,x_1/p^2 = -b\,x_2/p^2$ and $\partial X/\partial x_2 = b\,x_1/p^2$. With these as the rows of $J$ (order $X, Z$), $\sigma^2JJ^\top$ is the matrix above. Its last entry is $2\sigma^2f^2b^2/p^4$; insert $p = fb/Z$. For the mean, $\tfrac12\,\partial^2Z/\partial p^2\;\mathbb V[p] = \tfrac12(2fb/p^3)(2\sigma^2) = 2\sigma^2Z/p^2$. $\qquad\blacksquare$

**What it means.**

- At $Z = 30$ m, $\sigma = 0.1$ pixel: $p = 6.67$ pixels, $u(Z) = 0.64$ m, while a point midway between the cameras has $u(X) = Z\sigma/(\sqrt2f) = 1.06$ mm. The error ellipsoid is a needle along the line of sight with axis ratio $2Z/b = 600$.
- $Z^4$ holds for a fixed baseline. At a fixed ratio $b/Z$ the variance grows as $Z^2$.
- The noise of $\hat Z$ is skewed, and the noise of $1/\hat Z$ is not: inverse depth is the better parameter when $\sigma/p$ is not small.

**Many cameras: bundle adjustment.** All camera parameters $\mathbf a$ and all points $\mathbf q$ are estimated together by weighted least squares. The normal matrix has blocks $U$ (cameras), $V$ (points, block-diagonal) and $W$ (mixed), and by the formula for the inverse of a block matrix

$$\Sigma_a = \big(U - WV^{-1}W^\top\big)^{-1}, \qquad \Sigma_q = V^{-1} + V^{-1}W^\top\,\Sigma_a\,W\,V^{-1} .$$

$V^{-1}$ is the covariance of points triangulated from perfectly known cameras: independent between points, as in Result 3. The second term is the camera uncertainty passed on to the points, and it is **shared** by all points that the same cameras see. Without control points or positions the matrix has seven null directions (three shifts, three rotations, scale) and $\Sigma_a$ exists only after they are fixed. James, Robson & Smith map this precision for surveys from unmanned aircraft. The formula covers noise; a wrong lens model is not in it and can bend a whole surface.

## 6. Parallax: misregistration that follows the canopy

Align the two bands for the plane at range $Z_0$. A point at height $h$ above it has disparity $fb/(Z_0 - h)$ instead of $fb/Z_0$, and keeps the displacement

$$\delta_x(h) = fb\Big(\frac{1}{Z_0 - h} - \frac{1}{Z_0}\Big) = \frac{fb\,h}{Z_0(Z_0 - h)} \approx \frac{fb}{Z_0^2}\,h$$

along the baseline (its sign depends on which camera carries which band). Here this is 0.23 pixel for one metre and 0.067 pixel for 0.3 m. By Result 2 the canopy relief alone costs $5.09 \times 0.067 = 0.34$ in $F$ per pixel, more than the noise of six frames (0.26) and more than twice the 10 % tolerance.

- **No shift, rotation or other transform of the plane removes it**, because it depends on the height at each pixel. In ground units it is $b\,h/Z_0$: a longer lens does not help, a shorter baseline or a greater height does.
- **The duality with depth.** $\partial\delta_x/\partial h = fb/Z_0^2$ and $u(Z) = \sqrt2\sigma Z^2/(fb)$ have product $\sqrt2\,\sigma$. A pair whose parallax is harmless cannot measure the canopy, and a pair that measures the canopy must be corrected by it. The correction from one match has an uncertainty of $\sqrt2\,\sigma = 0.14$ pixel whatever the baseline.
- **Occlusion.** At the edge of a leaf one camera sees ground that the other does not. G1 fails, and no displacement is correct.

## 7. Result 4: how well can registration be known?

**Assumptions.** **R1** Over $N$ pixels, $\tilde L_\text{in}(\mathbf x) = a + g\,L_\text{out}(\mathbf x + \boldsymbol\delta)$ plus white noise, with unknown $a$, $g$, $\boldsymbol\delta$; the total noise of the difference has variance $\sigma_D^2 = u^2(L_\text{in}) + d^2u^2(L_\text{out})$. **R2** Over the $N$ pixels the gradient has zero mean and is uncorrelated with $L_\text{out}$ (true on average for a stationary scene), and $\sum_i\mathbf g_i\mathbf g_i^\top$ is invertible: there is texture in both directions. **R3** Small $\boldsymbol\delta$ after the first iterations.

**Claim.** The least-squares displacement has covariance $\Sigma_\delta = \sigma_D^2\big(\sum_i\mathbf g_i\mathbf g_i^\top\big)^{-1}$, and the error of $F$ that it causes, averaged over the same pixels, is

$$\frac1N\sum_i u^2(\delta F_i) = \frac2N\,\frac{\sigma_D^2}{(1 - d)^2} = \frac2N\,u_\text{noise}^2(F) ,$$

which does not depend on how strong the texture is. For a transform with $m$ parameters, 2 is replaced by $m$.

*Derivation.* Linearised, the observations are $\mathbf y = \mathcal X\boldsymbol\theta + \text{noise}$ with rows $(\mathbf g_i^\top, 1, L_{\text{out},i})$; by R2 and the centring by the constant the normal matrix is block-diagonal, and the block of $\boldsymbol\delta$ gives $\Sigma_\delta$ (Week 1.9 with a flat prior). Then $\frac1N\sum_i\mathbf g_i^\top\Sigma_\delta\mathbf g_i = \frac{\sigma_D^2}{N}\mathrm{tr}\big[(\sum\mathbf g\mathbf g^\top)(\sum\mathbf g\mathbf g^\top)^{-1}\big] = \frac{2\sigma_D^2}{N}$. With $m$ parameters, $\mathbf g_i$ becomes the derivative of $L_\text{in}$ with respect to all of them and the trace is $m$. Dividing by $(1 - d)^2$ turns $\sigma_D^2$ into the noise variance of $F$. $\qquad\blacksquare$

**What it means.** The texture that amplifies a displacement also reveals it. In the lab 1024 pixels give a registration to 0.004 pixel, and the noise-limited part is negligible. What limits registration is what R1 leaves out: parallax, lens distortion, motion between two exposures, and differences between the bands. A fluorescence pattern is such a difference: on the stand-in, whose two bands are perfectly aligned, the hot spot of $F$ alone makes the regression report a displacement of 0.07 pixel.

**From matches.** Registering patches gives pairs $(\mathbf x_i, \hat{\boldsymbol\delta}_i)$. An affine field fitted to $n$ of them has, per axis, residual variance $s^2$ on $n - 3$ degrees of freedom and, at $\boldsymbol\phi = (1, x, y)$, variance $s^2\,\boldsymbol\phi^\top(X^\top X)^{-1}\boldsymbol\phi$. That is the uncertainty of the **average** field. The displacement error of a pixel is that plus the departure of the pixel from the field. Compare $s^2$ with the variance each match claims for itself: the excess is structure, and it belongs in the budget of a pixel. In the lab the ratio is 1.3 for a flat target and about 200 for a canopy; there the covariance of the transform alone predicts 0.04 for the error of $F$, the scatter of the matches 0.25, and the actual error is 0.34.

## 8. Result 5: a per-pixel loss cannot see correlation

A dense network returns $\mu_i(x)$ and $\sigma_i^2(x)$ for each pixel $i$ and is trained with the sum of the Gaussian losses of Week 3.1. Let $p(\mathbf y \mid x)$ be the true joint distribution of the map, $p_i$ its marginals.

**Claim.** Among all product distributions $q = \prod_iq_i$, the expected loss $\mathbb E[-\log q(\mathbf y)]$ is minimised by $q_i = p_i$, whatever the dependence between pixels. Its excess over the entropy of $p$ is $\sum_iH(p_i) - H(p) \ge 0$.

*Derivation.* $\mathbb E[-\log\prod_iq_i(y_i)] = \sum_i\mathbb E_{p_i}[-\log q_i(y_i)]$, which contains only marginals. Each term is at least $H(p_i)$, with equality if and only if $q_i = p_i$ (the log score is strictly proper, Week 1.11). The excess is $\mathrm{KL}(p\,\Vert\,\prod p_i) \ge 0$. $\qquad\blacksquare$

**What it means.** A network with perfect pixels has reached the optimum and has said nothing about a plot. Reading the map as independent gives $\sigma_{\bar F} = \sqrt{\sum\sigma_i^2}/N$. In the lab that is 0.013 where the actual error is 0.19, and the "95 %" interval covers about 15 %. The errors are shared because their causes are: one calibration and one registration per frame. By Week 2.2, $\mathbb V[\bar e] = \mathbf 1^\top C\,\mathbf 1/N^2$, and the map supplies only the diagonal of $C$.

**Segmentation.** The same holds for classes. With probabilities $p_i$ the expected area is $\sum p_i$; its variance is $\sum p_i(1 - p_i)$ only if pixels are independent. A patch of 400 pixels that is either all stressed or all healthy, with probability one half, has a per-pixel entropy of one bit everywhere, an area standard deviation of 200 pixels, and 10 under independence.

> **Why?** A reliability diagram computed from all pixels of all test tiles is perfect. A colleague concludes that the plot means are calibrated too, "since the plot is made of calibrated pixels". Which step fails?

## 9. Coherent samples: the probabilistic U-Net

Kohl et al. make the dependence explicit. Draw **one** latent vector per map, $\mathbf z \sim p_\omega(\mathbf z \mid x)$, and decode it together with the features of a U-Net; given $\mathbf z$ the pixels are independent. By the law of total covariance

$$\mathrm{Cov}(\mathbf y \mid x) = \mathbb E_{\mathbf z}\big[\mathrm{diag}\,\boldsymbol\sigma^2(x, \mathbf z)\big] + \mathrm{Cov}_{\mathbf z}\big(\boldsymbol\mu(x, \mathbf z)\big) .$$

The first term averages out over a plot, the second does not. Training maximises a lower bound on $\log p(\mathbf y \mid x)$ with a second network $q(\mathbf z \mid x, \mathbf y)$ that sees the truth:

$$\log p(\mathbf y \mid x) \ge \mathbb E_{q}\big[\log p(\mathbf y \mid x, \mathbf z)\big] - \mathrm{KL}\big(q(\mathbf z \mid x, \mathbf y)\,\Vert\,p_\omega(\mathbf z \mid x)\big) ,$$

by Jensen's inequality, as in Week 1.14. At prediction only the prior network is used.

- **Use of samples.** Draw maps, compute the plot mean (or area, or maximum) of each, and take the spread. Any functional of the map is served by the same draws. Averaging the draws first destroys the information.
- **Why it suits this case.** Given the input, three causes are shared by a tile in the lab: one calibration error and two components of $\boldsymbol\delta$, the latter multiplied by the known local gradient. A few latent dimensions can carry them.
- **What is not guaranteed.** The bound can be optimised with an ignored latent (posterior collapse) or a prior network that is too narrow. In the lab the sampled spread is 0.16 against an actual 0.19, and the interval covers 90 %: far better than 15 %, and still to be checked at plot level.
- **The plain alternative.** Measure the error at the level of use, on held-out plots, and quote that. It holds for plots of that size and kind.

**Implementation.** Lightning-UQ-Box, named in the README, contains these models and many others. The lab implements a small mean–variance U-Net and a small conditional autoencoder in plain torch on synthetic tiles, and does not use the library. On your own machine the route is `pip install lightning-uq-box`, a data module that yields `{"input", "target"}` and one of its dense-regression modules; this path was **not tested** here, so follow its documentation.

## 10. Result 6: retrieval per frame against retrieval on the mosaic

A ground point is seen in frames $k$ with band depths $d_k$ (the filters shift with the angle, Week 1.7). The mosaic stores $\langle L_\text{in}\rangle$ and $\langle L_\text{out}\rangle$.

**Assumptions.** **O1** The two bands are blended with the same weights, $\sum w_k = 1$. **O2** The frames are registered. **O3** $L_{\text{in},k} = d_kL_{\text{out},k} + (1 - d_k)F_k$.

**Claim.** If the mosaic is inverted with the blended depth $\langle d\rangle = \sum_kw_kd_k$,

$$\hat F_\text{ortho} = \langle F\rangle + \frac{\mathrm{Cov}_w(d_k, L_{\text{out},k} - F_k)}{1 - \langle d\rangle}, \qquad \mathrm{Cov}_w(a, b) = \langle ab\rangle - \langle a\rangle\langle b\rangle .$$

If it is inverted with another depth $d_0$ and the reflected light $R$ is the same in all frames, the error is $R\,(\langle d\rangle - d_0)/(1 - d_0)$.

*Derivation.* Write $L_{\text{out},k} = R_k + F_k$ and $L_{\text{in},k} = d_kR_k + F_k$. Then $\langle L_\text{in}\rangle - \langle d\rangle\langle L_\text{out}\rangle = \langle dR\rangle + \langle F\rangle - \langle d\rangle\langle R\rangle - \langle d\rangle\langle F\rangle = \mathrm{Cov}_w(d, R) + (1 - \langle d\rangle)\langle F\rangle$. Divide. For the second part, $\langle L_\text{in}\rangle - d_0\langle L_\text{out}\rangle = R(\langle d\rangle - d_0) + (1 - d_0)\langle F\rangle$. $\qquad\blacksquare$

**What it means.** The retrieval on the mosaic needs the weights. With them, the remainder is the covariance of depth and reflected light over the views, here 0.005 to 0.011 for a radial fall-off of 3 %. Without them, the error is $R/(1 - d_0) \approx 255$ per unit of depth at $r = 0.40$. In the lab's wide-field flight the depth of the centre is 0.4004 and the mean over the frame 0.3844; the centre's depth costs $-4.0$ with plain averaging. The mean depth is right for plain averaging over a regular grid of views, and wrong by $+2.0$ for feathered blending, which weights the centre more. Retrieving per frame, with the depth of each pixel, and mosaicking $F$ has neither problem. O1 also fails if the two bands are mosaicked separately and the seams differ.

## 11. Worked example

1. Six frames: noise of $F$ 0.258 per pixel (camera of Week 1.5, lab).
2. Flat target, affine registration from $10^4$ pixels: $\sqrt{6/10^4} \times 0.258 = 0.006$. Negligible.
3. Canopy relief of 0.3 m: $\delta_x$ with standard deviation 0.067 pixel; $\partial_x\ln r = 5\,\%$ per pixel; $101.86 \times 0.05 \times 0.067 = 0.34$.
4. Per pixel: $\sqrt{0.258^2 + 0.34^2} = 0.43$, 29 % of $F$; the geometry contributes more than the noise.
5. Remedies: baseline 2 cm gives 0.07; height 60 m gives a quarter of the displacement in pixels, but coarser pixels have steeper gradients per pixel, and in ground units the gain is only a factor of two; averaging to pixels of 3 × 3 before the ratio trades resolution for tolerance.

## 12. What breaks, and common misconceptions

| Assumption | If it fails |
|---|---|
| G1, smooth radiance | At leaf edges and occlusions the linear error is meaningless; mask by the local difference between the two images |
| S2, $\boldsymbol\delta$ independent of the scene | Parallax follows height. If brightness is offset from height, as with shading from one side, the scene mean need not be zero |
| R1, bands differ by gain, offset, noise | Registration biased towards explaining $F$; the covariance does not show it |
| T2, independent noise, exact $f$ and $b$ | Common calibration errors scale all depths together |
| O1, same weights | An extra term of the size of a misregistration at the seams |
| Training tiles like the flight | The latent represents only the shared errors it was shown |

1. *"Registered to a tenth of a pixel is good enough."* For a visual product. For a difference of two bands the tolerance follows from the gradient: 0.03 pixel here.
2. *"Errors with zero mean average out."* Not over pixels chosen by their brightness.
3. *"The registration report says 0.006 pixel."* That is the uncertainty of the fitted transform, not of a pixel.
4. *"The uncertainty map is calibrated, so the plot is."* The map holds the diagonal of a covariance matrix.
5. *"The orthomosaic is just the frames put together."* It is a weighted mean over view angles, and the retrieval is not linear in the depth.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Misregistration | $\delta F = \pm\nabla L_\text{in}\cdot\boldsymbol\delta/(1 - d)$; $+$ for the in-band, $-$ (and $+\nabla F\cdot\boldsymbol\delta$) for the out-of-band | G1–G3 |
| Random $\boldsymbol\delta$ | $\mathbf g^\top\Sigma_\delta\mathbf g/(1-d)^2$; over the scene $\mathrm{tr}(\Gamma\Sigma_\delta)/(1 - d)^2$ | S1, S2 |
| Selection by brightness | bias $-(1 - \rho(\boldsymbol\delta))(l - \mu)/(1 - d)$ | S1–S3 |
| Depth | $u(Z) = \sqrt2\,\sigma Z^2/(fb)$ | T1–T3 |
| Parallax | $\delta_x = fb\,h/(Z_0(Z_0 - h))$ | T1 |
| Noise-limited registration | $m/N$ of the noise variance of $F$ | R1–R3 |
| Per-pixel loss | optimal at the marginals, blind to correlation | – |
| Mosaic | $\langle F\rangle + \mathrm{Cov}_w(d, L_\text{out} - F)/(1 - \langle d\rangle)$ | O1–O3 |

- Propagation of covariance, triangulation, bundle adjustment: Förstner & Wrobel, *Photogrammetric Computer Vision*, chapters 2–4 for the statistics; Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, chapters on triangulation and bundle adjustment.
- Precision of surveys from unmanned aircraft: James, Robson & Smith (ESPL 2017).
- Gradient covariance of a random field: Rasmussen & Williams, *Gaussian Processes for Machine Learning*, chapter 9 (derivative observations).
- Probabilistic U-Net: Kohl et al. (arXiv:1806.05034). Library: Lehmann et al. (arXiv:2410.03390).
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
