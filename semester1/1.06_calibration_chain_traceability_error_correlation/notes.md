# Week 1.6 — Calibration chain, traceability, error correlation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $c_k$ radiometric coefficient of band $k$, so that $L_k = c_k S_k$; $\varepsilon_k$ relative error of $L_k$; $A = c_{L_\text{in}} L_\text{in} = 104.36$ and $B = -c_{L_\text{out}} L_\text{out} = 102.86$, the two radiance terms of the retrieval from Week 1.1, with $A - B = F$.

## 1. The problem

Week 1.1 showed that the uncertainty of $F$ is decided by the correlation between the errors of the two radiances, and left that correlation as a given. It is not a given: it is produced by the calibration. Both cameras are compared with one spectrometer, so part of their error is shared. This week derives the correlation from a list of error sources, shows which part of the error harms $F$ and by how much, and sets a requirement on the calibration.

## 2. The chain

A radiometric coefficient is the last link of a chain:

> SI unit → national standard (primary radiometer or standard lamp) → transfer standard → calibration of the spectrometer → spectrometer measurement of the target → band integration with the filter response → camera coefficient.

A result is **traceable** when it is connected to a stated reference through an unbroken, documented chain of calibrations, each with a stated uncertainty. Traceability is a property of the result with its budget, not of an instrument.

**Fiducial reference measurements** apply this to field measurements used for validation. Their defining requirements: documented traceability to SI; an uncertainty budget for all instruments and all steps; independence from the product being validated; and published procedures. A reference measurement without an uncertainty budget is a second opinion, not a reference.

## 3. The measurement equation of the calibration

$$c_k = \frac{\bar L_k}{\overline{\mathrm{DN}}_k - D_k}, \qquad \bar L_k = \frac{\int R_k(\lambda)\, L(\lambda)\, d\lambda}{\int R_k(\lambda)\, d\lambda},$$

with $L(\lambda)$ the spectrum from the spectrometer, $R_k$ the filter response of band $k$ and $D_k$ the dark level. Every symbol on the right has an error, and each error has a structure.

## 4. Error-correlation structure and the effects table

For each effect, ask along each dimension of the data (between the two bands, between pixels, between frames, between flights) whether its error is

- **independent**: a new draw for every element;
- **structured**: correlated over some range, with a stated form (for example, the same within a flight line);
- **common**: one draw for all elements.

An **effects table** records, for each effect: its size, its sensitivity coefficient, its correlation form along each dimension, and its distribution. It is the uncertainty budget of Week 1.1 with the missing information added.

For the two-camera calibration:

| Effect | Between bands | Between pixels | Between flights |
|---|---|---|---|
| Spectrometer absolute scale | common | common | common |
| Spectrometer error varying with wavelength | partly correlated | common | common |
| Spectrometer wavelength calibration | different sensitivity in each band | common | common |
| Filter response knowledge (centre, width) | independent | structured (angle of incidence) | common |
| Footprint and timing mismatch | common, if the cameras are simultaneous | common | independent |
| Camera noise in the calibration frames | independent | independent | independent |
| Camera offset, non-linearity | independent | structured or common | common |
| Flat field | independent | structured | common |

## 5. Result 1: shared effects produce covariance

**Assumptions.** **E1** Errors are small, so first order suffices. **E2** The underlying effects $z_1, \dots, z_J$ are mutually independent with standard uncertainties $u(z_j)$.

**Claim.** If $\delta x_1 = \sum_j a_{1j} z_j$ and $\delta x_2 = \sum_j a_{2j} z_j$, then

$$u(x_1, x_2) = \sum_j a_{1j}\, a_{2j}\, u^2(z_j) .$$

*Derivation.* $\mathbb E[\delta x_1 \delta x_2] = \sum_j \sum_l a_{1j} a_{2l}\, \mathbb E[z_j z_l]$, and by E2 only the terms with $j = l$ survive. $\qquad\blacksquare$

An effect contributes to the covariance exactly when it enters both quantities ($a_{1j} a_{2j} \ne 0$). Correlation is not a separate piece of knowledge to be guessed; it follows from writing down which effects are shared.

**For the two radiances**, in relative terms, with a common effect of size $u_\text{com}$, band-specific effects of size $u_\text{b}$ in each band, and noise $u_\text{n}$:

$$\frac{u^2(L_k)}{L_k^2} = u_\text{com}^2 + u_\text{b}^2 + u_\text{n}^2, \qquad \frac{u(L_\text{in}, L_\text{out})}{L_\text{in} L_\text{out}} = u_\text{com}^2, \qquad r = \frac{u_\text{com}^2}{u_\text{com}^2 + u_\text{b}^2 + u_\text{n}^2} .$$

## 6. Result 2: common mode and differential mode

**Claim.** Write $\varepsilon_\text{in} = \varepsilon_c + \tfrac12 \varepsilon_d$ and $\varepsilon_\text{out} = \varepsilon_c - \tfrac12 \varepsilon_d$, that is $\varepsilon_c = \tfrac12(\varepsilon_\text{in} + \varepsilon_\text{out})$ and $\varepsilon_d = \varepsilon_\text{in} - \varepsilon_\text{out}$. Then, with the irradiances exact,

$$\boxed{\,\delta F = F\,\varepsilon_c + \frac{A + B}{2}\,\varepsilon_d\,}$$

*Derivation.* From Week 1.1, $\delta F = c_{L_\text{in}}\, \delta L_\text{in} + c_{L_\text{out}}\, \delta L_\text{out} = A\,\varepsilon_\text{in} - B\,\varepsilon_\text{out}$. Substituting,

$$\delta F = A(\varepsilon_c + \tfrac12\varepsilon_d) - B(\varepsilon_c - \tfrac12\varepsilon_d) = (A - B)\,\varepsilon_c + \tfrac12(A + B)\,\varepsilon_d,$$

and $A - B = F$ by the homogeneity identity. $\qquad\blacksquare$

The identity is exact at first order and needs no assumption on the correlation. It says:

- the **common mode** $\varepsilon_c$, the average relative error of the two radiances, passes into $F$ with gain $F = 1.5$: a 2 % common error is a 2 % error of $F$;
- the **differential mode** $\varepsilon_d$, the difference of the relative errors, passes with gain $(A + B)/2 = 103.6$: sixty-nine times larger relative to $F$. A differential error of 0.1 % is an error of 0.10 in $F$, or 7 %.

Hence $u^2(F) = F^2 u_c^2 + \big(\tfrac{A+B}{2}\big)^2 u_d^2 + 2F\,\tfrac{A+B}{2}\, u(\varepsilon_c, \varepsilon_d)$, and for equal variances in the two bands the last term vanishes, with $u_d^2 = 2u^2(1 - r)$.

> **Why?** For equal variances $\varepsilon_c$ and $\varepsilon_d$ are uncorrelated. Show it in one line. What happens if the in-band radiance is noisier than the out-of-band one?

## 7. Result 3: calibration is an errors-in-variables problem

Regressing camera signal $y$ on reference radiance $x$ over several levels treats $x$ as exact. It is not.

**Model.** $y_i = \alpha + \beta\,\xi_i + \epsilon_i$ and $x_i = \xi_i + \delta_i$, with true levels $\xi_i$ of variance $\sigma_\xi^2$, and independent errors $\epsilon_i$, $\delta_i$ of variances $\sigma_\epsilon^2$, $\sigma_\delta^2$.

**Claim (attenuation).** The ordinary least-squares slope with intercept converges to

$$\hat\beta_\text{OLS} \to \beta\, \frac{\sigma_\xi^2}{\sigma_\xi^2 + \sigma_\delta^2} .$$

*Derivation.* $\hat\beta_\text{OLS} = \widehat{\mathrm{Cov}}(x, y)/\widehat{\mathbb V}(x)$. In the limit $\mathrm{Cov}(x, y) = \mathrm{Cov}(\xi + \delta, \beta\xi + \epsilon) = \beta\sigma_\xi^2$ and $\mathbb V(x) = \sigma_\xi^2 + \sigma_\delta^2$. $\qquad\blacksquare$

The slope is biased towards zero, so $c = 1/\beta$ is biased upwards. The bias does not shrink with more levels; only its significance grows.

**Three remedies, with their prices.**

| Estimator | Bias from noise in $x$ | Price |
|---|---|---|
| Deming regression, $\hat\beta = \dfrac{s_{yy} - \lambda s_{xx} + \sqrt{(s_{yy} - \lambda s_{xx})^2 + 4\lambda s_{xy}^2}}{2 s_{xy}}$ with $\lambda = \sigma_\epsilon^2/\sigma_\delta^2$ | removed | needs the ratio of error variances |
| Through the origin, $\sum x_i y_i / \sum x_i^2$ | reduced to $\mathbb E[\xi^2]/(\mathbb E[\xi^2] + \sigma_\delta^2)$ | assumes the offset is exact |
| Ratio of means, $\bar y/\bar x$ | negligible | assumes the offset is exact and the response linear |

**What no estimator removes.** An error of the reference that is the same at every level (the absolute scale) is not noise in the regressor. It rescales all $x_i$ together, leaves the fit perfect, and passes unchanged into $c$. It is invisible in residuals. That is why it must come from the chain (section 2) and cannot be estimated from the calibration data.

## 8. Band integration and the wavelength scale

A wavelength error $\delta\lambda$ of the spectrometer, or an error in the assumed filter centre, changes the band radiance by

$$\frac{\delta \bar L_k}{\bar L_k} \approx \frac{d \ln L}{d\lambda}\bigg|_{\lambda_k}\, \delta\lambda .$$

Under a calibration lamp the spectrum is smooth: a slope of 0.3 % per nanometre makes a 0.1 nm error worth 0.03 %. In sunlight at the edge of the oxygen band the spectrum changes by tens of percent per nanometre, in the in-band channel only. The same 0.1 nm is then a differential error of several percent. A calibration under a lamp therefore says almost nothing about how well the instrument knows its bands in sunlight; Week 1.7 takes this up.

## 9. Worked example

Effects, as relative standard uncertainties of each radiance: noise 0.50 % (independent everywhere), band-specific calibration 0.15 % (independent between bands, common between pixels), common calibration 2.00 %.

**One pixel.** Each radiance: $\sqrt{0.5^2 + 0.15^2 + 2^2} = 2.07\,\%$. Correlation between the two radiances: $4/4.2725 = 0.936$ with noise, $4/4.0225 = 0.9944$ for the calibration alone.

**Calibration alone, in modes.** $u_c = 2.003\,\%$ and $u_d = \sqrt2 \times 0.15\,\% = 0.212\,\%$, so

$$u(F) = \sqrt{(1.5 \times 0.02003)^2 + (103.6 \times 0.00212)^2} = \sqrt{0.0300^2 + 0.2198^2} = 0.222 \quad (15\,\%\text{ of } F) .$$

The 2 % term contributes 0.030. The 0.15 % terms contribute 0.220.

**The correlation coefficient hides this.**

| Band-specific term | $r$ | $u(F)/F$ |
|---|---|---|
| 0 | 1.0000 | 2.0 % |
| 0.05 % | 0.9994 | 5.3 % |
| 0.15 % | 0.9944 | 14.8 % |
| 0.50 % | 0.9412 | 48.9 % |

**Requirement.** For the calibration to contribute at most 10 % of $F$: $u_d \le 0.15/103.6 = 0.145\,\%$, or about 0.10 % per band if the band-specific errors are independent and equal.

**Averaging pixels.** Per pixel the three components of $u(F)$ are 0.733 (noise), 0.220 (band-specific) and 0.030 (common). Over $N$ pixels, $u(\bar F) = \sqrt{0.733^2/N + 0.220^2 + 0.030^2}$: noise falls below the band-specific term beyond 11 pixels, and the floor is 0.222.

## 10. What breaks

| Assumption dropped | Consequence |
|---|---|
| E1, first order | Fine here: the retrieval is linear in the radiances |
| E2, independent effects | Two rows of the table that share a cause (for example temperature driving both offset and gain) must be merged into one effect or given a covariance |
| "Common between bands" taken for granted | The largest risk. Any band-dependence of a "common" effect moves part of it into the differential mode, where it is amplified 69 times |
| Calibration conditions equal flight conditions | Signal level, temperature, illumination geometry and spectrum differ; non-linearity, offset drift and the wavelength sensitivity of section 8 enter as differential terms not seen in the calibration |

## 11. Common misconceptions

1. *"The spectrometer is good to 2 %, so the calibration is good to 2 %."* For $F$, the 2 % hardly matters. What matters is a number the certificate does not contain.
2. *"The two radiances are 99 % correlated, so their errors cancel."* At $r = 0.994$ the uncertainty of $F$ is seven times what it would be at $r = 1$.
3. *"More calibration levels will average the errors away."* Independent errors, yes. The common scale and the attenuation bias, no.
4. *"A straight line fits perfectly, so the calibration is right."* A common scale error leaves the fit perfect.
5. *"Traceable means accurate."* It means the uncertainty is documented back to a reference.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Covariance from shared effects | $u(x_1, x_2) = \sum_j a_{1j} a_{2j} u^2(z_j)$ | first order, independent effects |
| Mode decomposition | $\delta F = F\,\varepsilon_c + \tfrac{A+B}{2}\,\varepsilon_d$ | first order; exact in the radiances |
| Differential uncertainty | $u_d^2 = 2u^2(1 - r)$ | equal variances |
| Attenuation | $\hat\beta_\text{OLS} \to \beta\,\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2)$ | additive independent errors in $x$ |
| Wavelength sensitivity | $\delta\bar L/\bar L \approx (d\ln L/d\lambda)\,\delta\lambda$ | band narrow compared with the spectral structure |

- Covariance from common influences: JCGM 100:2008 (GUM), 5.2 and F.1.2.
- Effects tables and error-correlation forms for Earth observation: Mittaz, Merchant & Woolliams, Metrologia 56 (2019); Merchant et al., ESSD 9 (2017); the `obsarray` documentation for the digital form.
- Fiducial reference measurements: Goryl et al., Remote Sensing 15 (2023).
- Errors in variables and Deming regression: Fuller, *Measurement Error Models*, chapter 1; York et al., American Journal of Physics 72 (2004) for unequal, correlated errors.
- Numbers of section 9: `tests/test_solutions.py` in this folder.
