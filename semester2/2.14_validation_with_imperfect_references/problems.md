# Problems — Week 2.14

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.14`. Suggested time 1.5 h for the derivation and Section A; Section C is short.

Validation example unless told otherwise: plots with true fluorescence of mean 1.5 and standard deviation 0.4; reference error 0.20, product error 0.15, independent; the product is perfect on average (true slope 1, true offset 0).

---

## Section A — this week

### P1. Compatibility scores (completion)

On one plot the product gives $1.62$ with $u = 0.15$ and the reference $1.30$ with $u = 0.10$.

(a) Complete: $\zeta = (1.62 - 1.30)/\sqrt{\underline{\quad} + \underline{\quad}} = 0.32/\underline{\quad} = \underline{\quad}$.
(b) Complete: with $k = 2$, $E_n = 0.32/\underline{\quad} = \underline{\quad}$, which is $\zeta$ divided by $\underline{\quad}$. Verdict by the usual pass mark: $\underline{\quad}$.
(c) Complete: under a correct budget $P(|E_n| > 1) = \underline{\quad}$, so among 30 independent comparisons the expected number of failures is $\underline{\quad}$ and the probability of none is $\underline{\quad}$.
(d) The reference sees a spot, the product a plot; $u_\text{rep} = 0.17$. Complete: $\zeta = 0.32/\underline{\quad} = \underline{\quad}$.
(e) Instead, product and reference share a calibration error of 0.08, contained in both stated uncertainties. Compute ζ. Did the shared error make the two values more or less compatible, and why?

### P2. Triple collocation (goal and hint)

Three systems, $x_j = \alpha_j + \beta_jT + \varepsilon_j$.

(a) State the assumptions and derive $C_{jk} = \beta_j\beta_k\sigma_T^2 + \delta_{jk}\sigma_j^2$.
(b) Derive the three error variances and the two scale factors relative to system 1 from the elements of $C$.
(c) Count second moments and unknowns for three systems and for two. What is not identified with three, and what is missing with two?
(d) A campaign gives variances $C_{11} = 0.2725$, $C_{22} = 0.2125$, $C_{33} = 0.4225$ and covariances $C_{12} = 0.225$, $C_{13} = 0.300$, $C_{23} = 0.270$. Compute the three error standard deviations, the scale factors and the standard deviation of the truth in the units of system 1.
(e) Express the three error standard deviations in the units of system 1. Which system is the most precise?

*Hint.* Write out $\mathrm{Cov}(x_j, x_k)$ term by term and say which assumption removes which term. Then look for a combination of the three covariances in which two of the three scale factors cancel.

### P3. When two systems share an error (bare)

As P2, but $\mathrm{Cov}(\varepsilon_2, \varepsilon_3) = c \ne 0$.

(a) Derive what the three formulas of P2(b) now return.
(b) Evaluate for the campaign of P2(d) with its true parameters ($\sigma = 0.15, 0.10, 0.25$; $\beta = 1, 0.9, 1.2$; $\sigma_T = 0.5$) and an error correlation of 0.5 between systems 2 and 3.
(c) Above which error correlation does the estimate for system 2 become negative?
(d) Your UAV product and the ground spectrometer were calibrated against the same lamp; the third system is independent. What will triple collocation report about each?

### P4. Attenuation (bare)

(a) Derive the large-sample limits of the least-squares slope and intercept of product on reference.
(b) Evaluate them for the validation example. What does the fitted line predict for the product on plots where the reference reads 2.5 and on plots where it reads 0.5? These predictions are correct. Explain why they nevertheless say nothing against the product.
(c) Derive the limit of the inverted slope of the reverse regression, evaluate it, and state what the two slopes together establish.
(d) Derive the residual variance about the fitted line and the large-sample standard error of the slope. From how many plots on does the 95 % interval of the slope fail, on average, to contain the true slope?

### P5. The effective variance and Deming's quadratic (bare)

(a) For one point with error covariance $\Sigma$, show that the minimum over $\xi$ of $\mathbf d^\top\Sigma^{-1}\mathbf d$, with $\mathbf d = (x - \xi,\ y - a - b\xi)$, is $(y - a - bx)^2/(\sigma_y^2 + b^2\sigma_x^2 - 2br\sigma_x\sigma_y)$.
(b) A point has $\sigma_x = 0.06$, $\sigma_y = 0.03$, and the slope is 1. Compute the standard deviation of its residual for $r = 0$ and for $r = 0.5$. By what factor does weighted least squares with exact $x$ overweight this point?
(c) For equal uncertainties and $r = 0$, derive the quadratic equation for the slope and its positive root.
(d) Show that this root tends to $\beta$ under the model of P4.
(e) A dose–response fit gives $b = 0.970$ with $\sigma_b = 0.0078$. The reference's scale has a relative uncertainty of 3 % common to all levels. State the uncertainty of the slope, and $\zeta$ of the slope against 1 with and without the common term.

### P6. Counting comparisons (bare)

(a) Derive the variance of the grand mean of $K$ clusters of $m$ values with between-cluster variance $\sigma_b^2$ and within-cluster variance $\sigma_w^2$, and write it with the design effect.
(b) $K = 30$ cells, $m = 400$ pixels, $\sigma_b = 0.08$, $\sigma_w = 0.73$. Compute the intraclass correlation, the design effect, the effective number of pixels, the standard deviation of the grand mean and the value a pixel count would give. How often does a two-sided 5 % test that counts pixels reject a true null?
(c) An error of 0.05 shared by each of the three overpasses is added. Compute the standard deviation of the grand mean and the 95 % half-width for the offset if the overpass is taken as the unit.
(d) Derive $u_\text{rep}^2 = \sigma_s^2(1/n_A - 1/n_B)$ for a footprint of $n_A$ pixels inside one of $n_B$ pixels of a field without spatial correlation, and evaluate it for 9 pixels in 225 with $\sigma_s = 0.3$.

---

## Section C — cumulative (unlabelled)

### C1.

An LED adds a radiance $F_\text{LED}$ to both bands of a non-fluorescent panel of reflectance $r$: $L_\text{in} = rE_\text{in}/\pi + F_\text{LED}$, $L_\text{out} = rE_\text{out}/\pi + F_\text{LED}$. The two measured radiances have relative errors $\varepsilon_\text{in}$ and $\varepsilon_\text{out}$; the band depth is exact. Derive the intercept and the slope of $\hat F$ against $F_\text{LED}$ in terms of the common and differential modes. Evaluate for $r = 0.40$, $\varepsilon_c = 2\,\%$, $\varepsilon_d = 0.1\,\%$. Which of the two can an LED with a scale uncertainty of 3 % detect?

### C2.

Thirty cell-level ζ scores come from a correct budget. What is the probability that at least one exceeds 2 in magnitude? Which threshold on $|\zeta|$ keeps the probability of any false alarm among the thirty at 5 %?

### C3.

A budget states uncertainties that are $f$ times the actual standard deviation of the differences. What is the standard deviation of ζ? Compute the expected loss in logarithmic score per comparison, relative to the correct statement, for $f = 2$ and for $f = 1/2$. Which mistake costs more, and what does the histogram of $\Phi(\zeta)$ look like in each case?
