# Solutions — Week 1.6

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompt

**Section 6.** $\mathrm{Cov}(\varepsilon_c, \varepsilon_d) = \mathrm{Cov}\big(\tfrac12(\varepsilon_\text{in} + \varepsilon_\text{out}),\ \varepsilon_\text{in} - \varepsilon_\text{out}\big) = \tfrac12\big(u^2(\varepsilon_\text{in}) - u^2(\varepsilon_\text{out})\big)$, because the two cross terms cancel. It is zero for equal variances, whatever the correlation between the bands. If the in-band radiance is noisier the covariance is positive and the cross term $2F\,\tfrac{A+B}{2}\,\mathrm{Cov}$ adds to $u^2(F)$. It is small, because it carries one factor of $F$ instead of two factors of $(A + B)/2$; P2(c) puts a number on it.

---

## P1

(a) $u^2(c_k)/c_k^2 = 2.0^2 + 0.15^2 + 0.05^2 = 4.025\ \%^2$, so $u(c_k)/c_k = 2.006\,\%$. Relative covariance $= 2.0^2 = 4\ \%^2$: only the shared effect contributes. $r = 4/4.025 = 0.9938$.

(b) The band-specific terms sum to $0.15^2 + 0.05^2 = 0.025\ \%^2$ per band. $u_c = \sqrt{4 + 0.025/2} = 2.003\,\%$ and $u_d = \sqrt{2 \times 0.025} = 0.2236\,\%$.

(c) Common mode: $1.5 \times 0.02003 = 0.0300$. Differential mode: $103.61 \times 0.002236 = 0.2317$. Together $u(F) = 0.2336$, which is 15.6 % of $F$.

(d) Independent: $\sqrt{A^2 + B^2}\; u = 146.5 \times 0.02006 = 2.94$, which is 196 % of $F$. Perfectly correlated: $(A - B)\,u = 1.5 \times 0.02006 = 0.030$, or 2.0 %. The truth, 0.234, is eight times the optimistic figure and a twelfth of the pessimistic one. Neither default is a usable approximation.

## P2

(a) $\delta F = A(\varepsilon_c + \tfrac12\varepsilon_d) - B(\varepsilon_c - \tfrac12\varepsilon_d) = (A - B)\varepsilon_c + \tfrac12(A + B)\varepsilon_d$, and $A - B = F$.

(b) $\mathrm{Cov}\big(\tfrac12(a + b),\ a - b\big) = \tfrac12\big(\mathbb V[a] - \mathrm{Cov}(a, b) + \mathrm{Cov}(b, a) - \mathbb V[b]\big) = \tfrac12(\mathbb V[a] - \mathbb V[b])$.

(c) $u_c^2 = \tfrac14(0.36 + 0.16) = 0.13\ \%^2$, so $u_c = 0.361\,\%$. $u_d^2 = 0.52\ \%^2$, so $u_d = 0.721\,\%$. Covariance $= \tfrac12(0.36 - 0.16) = 0.10\ \%^2$.

| Term | Value |
|---|---|
| $F^2 u_c^2$ | 0.00003 |
| $\big(\tfrac{A+B}{2}\big)^2 u_d^2$ | 0.5582 |
| $2F\,\tfrac{A+B}{2}\,\mathrm{Cov}$ | 0.0031 |
| Sum | 0.5613 |

$u(F) = 0.749$. Direct: $\sqrt{A^2 \times 0.006^2 + B^2 \times 0.004^2} = 0.749$. The cross term is 0.6 % of the total: the two modes can be treated as uncorrelated for most purposes, but the identity only closes with it.

## P3

(a) $u_d \le 0.10 \times 1.5/103.61 = 0.145\,\%$. With independent, equal errors in the two bands, each may be $0.145/\sqrt2 = 0.102\,\%$.

(b) In-band: $30\,\% \times 0.05 = 1.5\,\%$. Out-of-band: $0.2\,\% \times 0.05 = 0.01\,\%$. $\varepsilon_d = 1.49\,\%$, so $\delta F = 103.61 \times 0.0149 = 1.54$, which is 103 % of $F$. The common mode, 0.755 %, adds 0.011. A shift of a twentieth of a nanometre is an error as large as the signal.

(c) Under the lamp both bands change by $0.3\,\% \times 0.05 = 0.015\,\%$: purely common, with a differential part of zero. The calibration is unaffected, and so is any validation done under the lamp. The lamp measurement is blind to the error that dominates in sunlight, because the sensitivity to wavelength comes from the structure of the spectrum, and the lamp has none. Band knowledge has to be validated against a spectrum with the absorption feature in it.

## P4

(a) Population variance of the levels: 1125. Mean square: 12 150. Error variance: $0.03^2 \times 12\,150 = 10.9$. Attenuation: $1125/(1125 + 10.9) = 0.9904$. The slope is 0.96 % too small and $c = 1/\beta$ is 0.97 % too large.

(b) $\sum x_i y_i = \sum(\xi_i + \delta_i)(\beta\xi_i + \epsilon_i)$ has expectation $\beta\sum\xi_i^2$. $\sum x_i^2$ has expectation $\sum\xi_i^2 + n\sigma_\delta^2$. The ratio tends to $\beta\,\overline{\xi^2}/(\overline{\xi^2} + \sigma_\delta^2)$. Here $12\,150/(12\,150 + 10.9) = 0.9991$: an attenuation of 0.09 %, eleven times smaller. The denominator contains the levels' distance from zero instead of from their mean.

(c) For large $\lambda$ write $s_{yy} - \lambda s_{xx} = -\lambda s_{xx}(1 - s_{yy}/(\lambda s_{xx}))$. The square root is $\lambda s_{xx}\sqrt{(1 - s_{yy}/\lambda s_{xx})^2 + 4 s_{xy}^2/(\lambda s_{xx}^2)} \approx \lambda s_{xx} - s_{yy} + 2 s_{xy}^2/s_{xx}$, so the numerator tends to $2 s_{xy}^2/s_{xx}$ and $\hat\beta \to s_{xy}/s_{xx}$: ordinary least squares, right when all the error is in $y$. For $\lambda = 0$: $\hat\beta = (s_{yy} + |s_{yy}|)/(2 s_{xy}) = s_{yy}/s_{xy}$, the inverse of the regression of $x$ on $y$, right when all the error is in $x$. Deming regression interpolates between the two according to where the error is.

(d) The bias does not depend on the number of levels; it depends on the ratio of error variance to the spread of the levels. With 40 levels the scatter of the estimate shrinks while the bias stays, so the estimate becomes confidently wrong (in the lab: −1.35 % with a spread of 1.9 %, against −0.2 % with a spread of 5 % for four levels, where the finite-sample behaviour hides it). What helps: a wider range of levels, a better reference, Deming regression, or an estimator through the origin if the offset is trusted.

## P5

(a) $u(\bar F) = \sqrt{0.733^2/N + 0.220^2 + 0.030^2}$: 0.766 for one pixel, 0.321 for 10, 0.234 for 100, and 0.222 in the limit. Noise equals the band-specific term at $N = (0.733/0.220)^2 = 11$.

(b) Plot 2: $L_\text{in} = 0.5 \times 480/\pi + 1.5 = 77.89$ and $L_\text{out} = 0.5 \times 1200/\pi + 1.5 = 192.49$, so $A = 129.82$, $B = 128.32$ and $(A + B)/2 = 129.07$. The same $\varepsilon_d$ acts on both plots, so the error of the difference is $(129.07 - 103.61)\,\varepsilon_d$, with standard uncertainty $25.46 \times 0.00212 = 0.054$. Each plot on its own has 0.220 and 0.274.

(c) Exactly right only if the plots have the same $(A + B)/2$, which means the same reflectance under the same illumination. The calibration error of $F$ is proportional to the reflected radiance, not to $F$. Treatments that change canopy reflectance in the near infrared (structure, leaf area, wilting) therefore produce an apparent difference in $F$ through the calibration error alone: here 0.054, or 3.6 % of $F$, for a reflectance contrast of 0.10. A comparison cancels four fifths of the error, and the remainder is correlated with the treatment, which is the worst kind.

## P6

(a) Option 1: $u_c = \sqrt{1 + 0.0125} = 1.006\,\%$, common part 0.0151, total $\sqrt{0.0151^2 + 0.2317^2} = 0.2322$ (from 0.2336: no change). Option 2: $u_d = \sqrt{2(0.075^2 + 0.05^2)} = 0.1275\,\%$, differential part 0.1321, total 0.1355, or 9.0 % of $F$. Halving the small number nearly halves the result; halving the large number does nothing.

(b) Documented traceability to SI; an uncertainty budget for all instruments and steps; independence from the product being validated; published procedures. The second is the one that is insufficient as usually practised: a budget that lists sizes without the correlation structure between the bands cannot distinguish 2 % of $F$ from 196 %. For a differential retrieval, the budget must be an effects table.

---

## C1

A pixel's response deviation is a relative error of its radiance, independent between the two cameras: $u_d = \sqrt2 \times 1\,\% = 1.41\,\%$ and $u(F) = 103.61 \times 0.0141 = 1.47$ for one pixel, 98 % of $F$. Over 100 pixels with independent deviations: 0.147, or 9.8 %. The coefficient's own error from averaging 1000 pixels is $1\,\%/\sqrt{1000} = 0.03\,\%$ and is common to all pixels of that camera. From frame to frame a pixel's deviation is the same: it is a bias of that pixel, and averaging frames of a static scene does not reduce it. In a mosaic, where a ground point is seen by different pixels in different frames, it does average, which is one more reason to propagate per frame (Week 1.5 for the noise regimes; this week for the gain).

## C2

$(n - 1)s^2/\sigma^2 \sim \chi^2_2$, with 2.5 % and 97.5 % quantiles 0.0506 and 7.378. So $\sigma \in [s\sqrt{2/7.378},\ s\sqrt{2/0.0506}] = [0.52\,s,\ 6.3\,s]$. Three levels determine the differential uncertainty to within a factor of twelve between the ends of the interval. Part B of the lab is an indication of the order of magnitude at best; a requirement of 0.145 % cannot be verified with three levels.

## C3

Three points and two parameters leave one degree of freedom. $t = -1.5/1.5 = -1.0$, and $t_1$ is the Cauchy distribution: $p = 1 - \tfrac2\pi\arctan 1 = 0.50$. For six tests, Bonferroni requires $p < 0.05/6 = 0.0083$, which with one degree of freedom needs $|t| > 76$. A three-level calibration cannot detect an offset error by the intercept; the test has almost no power, so a non-significant intercept is no evidence that the offset is right.
