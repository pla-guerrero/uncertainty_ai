# Week 1.7 — Retrieval theory: anatomy of the FLD error

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $d = E_\text{in}/E_\text{out}$ band depth; $\rho$ ratio of in-band to out-of-band **signal** of a reference; $\alpha_r = r_\text{out}/r_\text{in}$, $\alpha_F = F_\text{out}/F_\text{in}$; $\theta$ angle of incidence on the filter; $n_\text{eff}$ its effective refractive index; $\ell$ out-of-band leak as a fraction of the continuum signal; $G = rE_\text{in}/\big(\pi(1 - d)\big) = 101.86$ for the default scene.

Numbers that involve the oxygen band come from the teaching model in `uqcourse.spectra`. Their order of magnitude and their structure carry over to a real instrument; their values do not.

## 1. The problem

Weeks 1.5 and 1.6 treated the errors of the two radiances. This week treats the retrieval itself: the quantity $d$ that it needs besides the radiances, and the assumptions it makes about the target. The week ends with a result that changes the budget of Week 1.6: a non-fluorescent reference in the scene removes the differential calibration error from the retrieval.

## 2. Result 1: the retrieval in band-depth form

**Claim.** The FLD depends on the irradiances only through $d$:

$$F = \frac{L_\text{in} - d\,L_\text{out}}{1 - d}, \qquad \frac{\partial F}{\partial d} = \frac{F - L_\text{out}}{1 - d} .$$

*Derivation.* Divide numerator and denominator of $F = (E_\text{out}L_\text{in} - E_\text{in}L_\text{out})/(E_\text{out} - E_\text{in})$ by $E_\text{out}$. Differentiating the quotient,

$$\frac{\partial F}{\partial d} = \frac{-L_\text{out}(1 - d) + (L_\text{in} - dL_\text{out})}{(1 - d)^2} = \frac{-L_\text{out} + F}{1 - d} . \qquad\blacksquare$$

**Consequences.**

- For the default scene $\partial F/\partial d = -254.6$. A relative error of $d$ has gain $d\,\partial F/\partial d = -101.86 = -G$: **a 1 % error of $d$ is an error of 1.02 in $F$, 68 % of the signal.** For 10 % of $F$, $d$ must be known to 0.147 %.
- Since $L_\text{out} - F = rE_\text{out}/\pi$, the gain is $-rE_\text{in}/\big(\pi(1 - d)\big)$: proportional to the reflected radiance, not to $F$. Bright targets are the hard ones.
- Every sensitivity of the retrieval contains $1/(1 - d)$. A shallow band ($d \to 1$) amplifies everything.

> **Why?** The gain for $d$, 101.86, is almost the differential-mode gain of Week 1.6, 103.61. Explain why they are nearly but not exactly equal.

## 3. What $d$ is

For an instrument, $d$ is not a property of the atmosphere alone. With response functions $R_\text{in}(\lambda)$ and $R_\text{out}(\lambda)$,

$$d = \frac{\int R_\text{in}E\,d\lambda \big/ \int R_\text{in}\,d\lambda}{\int R_\text{out}E\,d\lambda \big/ \int R_\text{out}\,d\lambda} .$$

It therefore depends on

| What | Through | Varies |
|---|---|---|
| Filter centre and width | where the band is sampled | between pixels (section 5), with temperature |
| Out-of-band leakage | light from outside the feature fills it in | with the target's broadband spectrum (section 6) |
| Sun zenith angle | path length through the oxygen column | during the flight (Week 1.8) |
| Surface pressure, terrain height | amount of oxygen | between sites and days (Week 1.8) |
| Path from target to sensor | additional absorption | with flight height (Week 1.8) |
| Direct and diffuse share | different paths | with sky conditions and shading (Week 1.8) |

Inside a 1 nm filter the irradiance is not a smooth dip: it is a comb of saturated lines with light passing between them. In the teaching model the irradiance is below 1 % of the continuum over 18 % of the filter's range. Two consequences: the band depth changes by about 37 % per nanometre on the flank of the band, so that 4 pm of centre error costs 10 % of $F$; and absorption does not follow Beer–Lambert's law for the band as a whole, which Week 1.8 needs.

**Design rule.** Where the depth is stationary with respect to the centre wavelength, the first-order sensitivity vanishes. In the model the tolerance grows from 4 pm on the flank to 40 pm at the minimum.

## 4. Result 2: the assumptions about the target

The standard FLD assumes equal reflectance and equal fluorescence in both bands.

**Claim.** With $L_k = r_kE_k/\pi + F_k$,

$$\hat F = F_\text{in}\,\frac{1 - d\,\alpha_F}{1 - d} + (1 - \alpha_r)\,\frac{r_\text{in}E_\text{in}}{\pi(1 - d)} .$$

*Derivation.* $L_\text{in} - dL_\text{out} = r_\text{in}E_\text{in}/\pi + F_\text{in} - d\,r_\text{out}E_\text{out}/\pi - dF_\text{out}$. Since $dE_\text{out} = E_\text{in}$, the reflected terms combine to $(r_\text{in} - r_\text{out})E_\text{in}/\pi = (1 - \alpha_r)r_\text{in}E_\text{in}/\pi$ and the emitted ones to $F_\text{in}(1 - d\alpha_F)$. Divide by $1 - d$. $\qquad\blacksquare$

- **Fluorescence shape.** Far-red fluorescence falls with wavelength near 760 nm, so $\alpha_F > 1$ for a continuum band on the short side. With $\alpha_F = 1.108$: bias $-0.108$, or $-7\,\%$. It is a scale error of $F$: tolerable, and correctable with a fixed spectral shape.
- **Reflectance slope.** The second term has gain $G = 101.86$ again. A reflectance 0.14 % lower in the continuum band ($\alpha_r = 0.9986$, a slope of 0.05 % per nm) gives $+0.143$, or $+9.5\,\%$. It is an additive error proportional to the reflected radiance, and it varies with canopy structure.

The gain $G$ has now appeared three times: for a relative error of $d$, for a relative difference of the two calibration coefficients, and for a relative difference of the reflectance between the bands. The retrieval cannot distinguish them: each makes the in-band radiance differ from $d$ times the continuum radiance by something other than fluorescence.

**The FLD family.**

| Method | Idea | Needs | Trades |
|---|---|---|---|
| Standard FLD | two bands | 2 bands | assumes $\alpha_r = \alpha_F = 1$ |
| Three-band FLD | interpolate the continuum from both sides | 3 bands | removes a linear reflectance slope; a third radiance adds noise |
| Improved FLD | correction factors for $\alpha_r$ and $\alpha_F$ from the interpolated apparent reflectance | many continuum bands | a model of the spectral shapes |
| Spectral fitting | fit $r(\lambda)$ and $F(\lambda)$ as smooth functions over the whole feature | contiguous sub-nanometre spectra | the most information; needs an accurate instrument function |
| Singular-vector methods | represent fluorescence-free spectra by a few basis vectors learned from data, plus a fluorescence term | many non-fluorescent spectra | no explicit atmosphere; the basis can absorb part of the signal |

A two-camera system can only use the first. Everything in the remaining rows is bought with more spectral information.

## 5. The filter shifts with the angle of incidence

The centre of an interference filter moves to shorter wavelengths off-axis:

$$\lambda(\theta) = \lambda_0\sqrt{1 - \frac{\sin^2\theta}{n_\text{eff}^2}} \approx \lambda_0\Big(1 - \frac{\theta^2}{2n_\text{eff}^2}\Big) .$$

For $\lambda_0 = 760.7$ nm and $n_\text{eff} = 2$: 29 pm at 1°, 116 pm at 2°, 0.72 nm at 5°. With the flank slope of section 3, one depth for the whole frame is wrong by 10 % of $F$ at 0.4° and by 250 % at 2°; by 8° the in-band filter has left the feature altogether. Even with the filter at the depth minimum the limit is about 1°.

So **the band depth is a property of the pixel**. Either the optics make the angle the same for all pixels (telecentric on the filter side; the cone of rays then widens the effective band for all pixels alike), or $d$ is mapped per pixel and the retrieval is done per pixel and per frame, before mosaicking.

## 6. Out-of-band leakage

A filter with blocking $10^{-\mathrm{OD}}$ over a sensor range of width $W$ passes, for a grey target, a fraction $\ell \approx 10^{-\mathrm{OD}}\,W/w$ of its band signal, with $w$ the effective band width (1.06 nm for a Gaussian of 1 nm). For OD 4 and $W = 600$ nm, $\ell = 5.6\,\%$. Let the target's leak be $\ell\kappa\,rE_\text{out}/\pi$ in both bands, with $\kappa = 1$ for a grey target.

- With $d$ from the true irradiances, the leak fills in the band and is read as fluorescence: bias $= \ell\kappa\,rE_\text{out}/\pi$. For $\ell = 10^{-3}$ this is 0.15, or 10 %.
- With $d$ from a grey reference seen through the same filters: bias $= \ell(\kappa - 1)\,rE_\text{out}/\pi$. It vanishes for a grey target, and is $-5\,\%$ for $\kappa = 0.5$ at $\ell = 10^{-3}$.

## 7. Result 3: what a reference in the scene buys

**Assumptions.** **R1** Each channel is linear: $S_k = g_k\int R_k(\lambda)L(\lambda)\,d\lambda$, with any $R_k$ and any gain $g_k$. **R2** The target has $L = rE/\pi + F$ with $r$ and $F$ constant over the support of both $R_k$. **R3** A reference with $F = 0$ and constant reflectance is seen through the same $R_k$ and $g_k$, under the same $E$.

**Claim.** With $\rho = S_\text{in}^\text{ref}/S_\text{out}^\text{ref}$,

$$S_\text{in} - \rho\,S_\text{out} = g_\text{in}W_\text{in}\,F\,(1 - d_\text{eff}), \qquad d_\text{eff} = \rho\,\frac{g_\text{out}W_\text{out}}{g_\text{in}W_\text{in}},$$

where $W_k = \int R_k\,d\lambda$. Hence $F = c_\text{in}(S_\text{in} - \rho S_\text{out})/(1 - \rho\,c_\text{in}/c_\text{out})$ with $c_k = 1/(g_kW_k)$.

*Derivation.* Write $\bar E_k = \int R_kE\,d\lambda$. By R1 and R2, $S_k = g_k(r\bar E_k/\pi + FW_k)$; by R3, $\rho = g_\text{in}\bar E_\text{in}/(g_\text{out}\bar E_\text{out})$. Then

$$S_\text{in} - \rho S_\text{out} = g_\text{in}\Big[\frac{r\bar E_\text{in}}{\pi} + FW_\text{in}\Big] - \frac{g_\text{in}\bar E_\text{in}}{\bar E_\text{out}}\Big[\frac{r\bar E_\text{out}}{\pi} + FW_\text{out}\Big] = g_\text{in}F\Big[W_\text{in} - \frac{\bar E_\text{in}}{\bar E_\text{out}}W_\text{out}\Big] .$$

The reflected light has cancelled identically, for any filter shape and any gains. The bracket is $W_\text{in}(1 - d_\text{eff})$. $\qquad\blacksquare$

**What it means.**

- The cancellation of the reflected light, which is the whole difficulty of the retrieval, needs **no radiometric calibration and no knowledge of the filters**. It needs only that target and reference are seen through the same instrument.
- The ratio of the two coefficients survives only in $1 - d_\text{eff}$. A relative error $\varepsilon_d$ of $c_\text{in}/c_\text{out}$ now gives $\delta F = F\,\frac{d}{1-d}\,\varepsilon_d$: gain 1.0 instead of 103.6. The differential mode of Week 1.6 has become a scale error of $F$.
- The requirement moves from the calibration to the reference: $\rho$ must be known to 0.147 %, per pixel, at the time and height of the measurement.

**What it does not cover.** R2 and R3 are where the remaining errors live: the target's reflectance slope and fluorescence shape (section 4); leakage when target and reference differ spectrally (section 6); a reference that is not spectrally flat or not quite free of fluorescence; and any difference in illumination, path or pixel between reference and target (Week 1.8).

> **Why?** The noise of the map $\rho$ enters every frame processed with it. Why does it behave as a fixed pattern and not as noise, and what property of the map allows most of it to be removed?

## 8. Worked example

Default scene, reference panel of reflectance 0.5 seen in ten frames.

1. **Signals.** In-band 22 918 DN, out-of-band 55 386 DN. Relative noise per pixel and frame: 0.47 % and 0.30 % (Week 1.5).
2. **Ratio.** $u(\rho)/\rho = \sqrt{0.47^2 + 0.30^2}\,\%/\sqrt{10} = 0.176\,\%$ per pixel.
3. **Consequence.** $G \times 0.00176 = 0.18$ in $F$, or 12 %, the same in every frame: a fixed pattern.
4. **Smoothing.** The map is a smooth function of position. A surface with 28 coefficients fitted to 5120 pixels reduces the noise by $\sqrt{5120/28} = 13.5$, to 0.013 % and 0.013 in $F$.
5. **Calibration.** A 0.2 % error of $c_\text{in}/c_\text{out}$ now costs $1.5 \times 0.667 \times 0.002 = 0.002$ through $d_\text{eff}$, plus the in-band scale error. Without the reference it cost 0.21.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| R1, linear channels | Non-linearity between the signal levels of target and reference is a differential error again (Week 1.5) |
| R2, flat $r$ and $F$ | Section 4: gain $G$ on the reflectance difference, a scale factor on $F$ |
| R3, same instrument | A reference seen by other pixels has another depth (section 5) |
| R3, same illumination | Sun angle, height and shading change $d$ (Week 1.8) |
| R3, reference flat and dark | Its own $\alpha_r$ enters with gain $G$; residual fluorescence of a "non-fluorescent" surface biases all pixels alike |

## 10. Common misconceptions

1. *"The band depth is an atmospheric quantity."* It is a property of atmosphere, filter, pixel, path and target together.
2. *"Our filters are 1 nm wide, so a wavelength error of 0.1 nm is small."* On the flank of the band 4 pm costs 10 % of $F$.
3. *"Accurate radiometric calibration is the key to fluorescence."* With a reference in the scene, the cancellation of the reflected light needs no calibration at all; without one, no achievable calibration is good enough.
4. *"A wider filter gives a better signal-to-noise ratio."* It collects more light and loses more than that in amplification.
5. *"The three-band method fixes the assumptions."* It fixes a linear reflectance slope and pays with a third noisy radiance.

## 11. Further threads

- Fraunhofer lines offer the same principle without the atmosphere's variability, at the price of much narrower features.
- The retrieval as an inverse problem with a forward model and a prior is Semester 2; spectral fitting is its linear case.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Depth form | $F = (L_\text{in} - dL_\text{out})/(1 - d)$ | definition |
| Sensitivity to depth | $\partial F/\partial d = (F - L_\text{out})/(1 - d)$; gain $-G$ per relative error | first order |
| Assumption bias | $\hat F = F_\text{in}\frac{1 - d\alpha_F}{1 - d} + (1 - \alpha_r)G$ | $L_k = r_kE_k/\pi + F_k$ |
| Filter shift | $\lambda(\theta) \approx \lambda_0(1 - \theta^2/2n_\text{eff}^2)$ | thin-film interference |
| Leak bias | $\ell\kappa\,rE_\text{out}/\pi$, or $\ell(\kappa - 1)\,rE_\text{out}/\pi$ with a grey reference | equal leak in both bands |
| Reference | $S_\text{in} - \rho S_\text{out} = g_\text{in}W_\text{in}F(1 - d_\text{eff})$ | R1–R3 |

- The FLD principle: Plascyk, Optical Engineering 14 (1975). Three-band and improved variants: Maier, Günther & Stellmes (2003); Alonso et al., IEEE GRSL 5 (2008). Comparison of methods: Meroni et al., RSE 113 (2009); Cendrero-Mateo et al., Remote Sensing 11 (2019).
- Sensitivity of the FLD to band position, width and noise: Damm et al., RSE 115 (2011).
- Angle shift of interference filters: Macleod, *Thin-Film Optical Filters*, chapter on band-pass filters.
- Numbers of this week: `tests/test_solutions.py` in this folder.
