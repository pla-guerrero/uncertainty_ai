# Problems — Week 3.9

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.9`. **The budget is 0.5 h: do the core, P1 and P2.** P3–P6 and section C are optional practice, about 10 minutes each; take them in later weeks as spaced repetition.

Default scene: $d = 0.40$, $r = 0.40$, $L_\text{refl} = rE_\text{in}/\pi = 61.1$, $G = 101.86$, $F = 1.5$. Geometry: $f = 2000$ pixels, $b = 0.10$ m, $Z = 30$ m. All values are illustrative.

---

## Section A — this week

### P1. One pixel (completion) — core

At one pixel the reflectance rises by 3 % per pixel in $x$; $F$ is uniform. The in-band image is displaced by $\delta_x = +0.05$ pixel: $\tilde L_\text{in}(\mathbf x) = L_\text{in}(\mathbf x + \boldsymbol\delta)$.

(a) Complete: $\partial_xL_\text{in} = \underline{\quad} \times 61.1 = \underline{\quad}$, so $\delta F = \underline{\quad} \times 0.05/\underline{\quad} = \underline{\quad}$.
(b) Complete, for the out-of-band image displaced instead: $\partial_xL_\text{out} = \underline{\quad}$, $\delta F = -\underline{\quad} \times \underline{\quad} \times 0.05/0.6 = \underline{\quad}$.
(c) What is $\delta F$ if both are displaced by 0.05 pixel, and what would it be if $F$ rose by 0.1 per pixel?
(d) State the largest $\delta_x$ for which $|\delta F| \le 0.15$ here.

### P2. The misregistration error and its variance (goal and hint) — core

(a) Derive $\delta F$ to second order for a displaced in-band image, and to first order for a displaced out-of-band image. State where each assumption enters.
(b) $\boldsymbol\delta$ is random with mean zero and covariance $\Sigma_\delta$, independent of the scene. Derive the variance at a pixel (first order), the mean (second order), and the scene average $\mathrm{tr}(\Gamma\Sigma_\delta)/(1 - d)^2$.
(c) Show $\Gamma = -\nabla\nabla^\top C(0)$ and evaluate it for $C(\mathbf h) = \sigma_L^2e^{-h^2/2\ell^2}$. Compute the rms error for $\sigma_L = 9.17$, $\ell = 3$ and 0.05 pixel per axis.

*Hint.* The retrieval is linear in the radiances. For (c), differentiate $C(\mathbf x - \mathbf x')$ once with respect to each argument.

### P3. Depth and parallax (bare) — optional

(a) Derive $u(Z)$ for independent noise $\sigma$ on both image coordinates. Evaluate it for $\sigma = 0.1$ pixel, and again for $b = 0.50$ m.
(b) Derive the parallax left at height $h$ after aligning the plane at $Z_0$. Evaluate for $h = 0.3$ m and both baselines.
(c) Show that the product of $u(Z)$ and the parallax per metre of height is $\sqrt2\,\sigma$ for small $h$. What does this say about correcting parallax with the pair's own depth?

### P4. From pixels to a plot (bare) — optional

A dense network reports a correct standard deviation of 0.22 for every pixel. Of each pixel's error, a part with standard deviation 0.17 is common to the whole tile; the rest is independent.

(a) Compute the standard deviation of the mean over 400 pixels, the value obtained by assuming independence, and the coverage of the resulting "95 %" interval.
(b) Show that the network's loss cannot distinguish this situation from one with fully independent errors.
(c) Each of 400 pixels is stressed with probability 0.5. Give the standard deviation of the stressed area if pixels are independent and if the patch is all one class.

### P5. Registration (bare) — optional

(a) Derive that noise-limited registration of a translation from $N$ pixels adds $2/N$ of the noise variance of $F$, on average over these pixels.
(b) An affine transform has 6 parameters, $N = 10\,000$, and the noise of $F$ is 0.63. What rms error of $F$ does the registration add?
(c) The residuals of the matches have a variance 200 times the one each match claims for itself. What does this say, and what would you put into the budget of a pixel?

### P6. The mosaic (bare) — optional

A ground point is seen in two frames, with $d_1 = 0.400$, $d_2 = 0.380$, blended with equal weights.

(a) The reflected light is $R = 150$ in both. Compute the error of $F$ if the mosaic is inverted with $d_0 = 0.400$, and with the blended depth.
(b) Now $R_1 = 150$ and $R_2 = 144$. Derive and compute the error with the blended depth.
(c) Under which two conditions is the retrieval on the mosaic exact?

---

## Section C — cumulative (unlabelled), optional

### C1.

You have no reference panel and estimate the band depth as the slope of $L_\text{in}$ against $L_\text{out}$ over the pixels of one frame pair, with uniform $F$ and $r$ around 0.40. The pair is misregistered by 0.3 pixel; the correlation function of the radiance is $e^{-h^2/2\ell^2}$ with $\ell = 3$ pixels. By how much is the slope wrong, and $F$ with it?

### C2.

One registration error of 0.067 pixel along $x$ applies to a whole frame (per-pixel rms 0.34 in $F$; for a plot of side 32 pixels the plot mean carries 0.062 of the per-pixel rms). The noise is 0.258 per pixel and independent, the common calibration error 0.03. Compute the uncertainty of the mean over a 32 × 32 plot, and compare it with the value from the per-pixel uncertainties and $1/\sqrt N$.

### C3.

You have 200 held-out tiles with known truth, each with 256 pixels in the plot. A colleague applies split conformal prediction to the 51 200 pixels and reports intervals with 95 % coverage. For what is that statement valid? Construct a valid 95 % interval for the plot mean of a new tile.
