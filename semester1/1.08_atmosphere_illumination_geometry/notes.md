# Week 1.8 — Atmosphere, illumination, geometry

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $h$ height of the sensor above the target; $T_\uparrow(\lambda)$ transmittance of that path; $t_r$, $t_F$ its in-band means for reflected sunlight and for fluorescence; $\kappa_r$, $\kappa_F$ their absorption per metre near the ground; $\theta_s$ solar zenith angle; $m = 1/\cos\theta_s$ airmass; $q$ diffuse share of the continuum irradiance; $s$ sunlit fraction of a pixel; $d_\text{dir}$, $d_\text{dif}$ band depths of direct and diffuse light, $\Delta = d_\text{dif} - d_\text{dir}$.

All numbers for the oxygen band come from the teaching model in `uqcourse.spectra`.

## 1. The problem

The retrieval needs the band depth to 0.147 %, for each pixel, at the time and place of the measurement (Week 1.7). This week lists what changes the depth between the moment it was determined and the moment it is used: the air between target and sensor, the sun's position, the pressure, and the mixture of direct and diffuse light. For each, it gives the sensitivity and the tolerance.

## 2. Result 1: oxygen between target and sensor

**Set-up.** Per wavelength, Beer–Lambert's law holds on the path to the sensor: $T_\uparrow(\lambda) = e^{-k(\lambda)h}$. At the sensor,

$$L_\text{in}^\text{s} = \frac{rE_\text{in}}{\pi}\,t_r + F\,t_F, \qquad t_r = \frac{\overline{E\,T_\uparrow}}{\overline{E}}, \qquad t_F = \overline{T_\uparrow},$$

with bars for in-band means. The continuum band is unaffected (absorption below $2 \times 10^{-5}$ at 100 m).

**Claim.** (i) Ignoring the path: $\hat F - F = -G(1 - t_r) - \dfrac{F(1 - t_F)}{1 - d}$.
(ii) With the depth at the sensor, $d\,t_r$: $\hat F = F\,\dfrac{t_F - d\,t_r}{1 - d\,t_r}$.
(iii) Exact: $F = \dfrac{L_\text{in}^\text{s} - d\,t_r\,L_\text{out}}{t_F - d\,t_r}$.

*Derivation.* (i) $\hat F = (L_\text{in}^\text{s} - dL_\text{out})/(1 - d)$ and $L_\text{in}^\text{s} = L_\text{in} - (rE_\text{in}/\pi)(1 - t_r) - F(1 - t_F)$; the first part reproduces $F$. (ii), (iii) With $L_\text{out} = rE_\text{out}/\pi + F$: $L_\text{in}^\text{s} - d\,t_rL_\text{out} = F(t_F - d\,t_r)$, because the reflected terms cancel. $\qquad\blacksquare$

| $h$ | $1 - t_r$ | $1 - t_F$ | ignored | depth at the sensor | exact |
|---|---|---|---|---|---|
| 10 m | 0.0008 | 0.0040 | $-6\,\%$ | $-0.7\,\%$ | 0 |
| 30 m | 0.0024 | 0.0119 | $-18\,\%$ | $-2.0\,\%$ | 0 |
| 100 m | 0.0080 | 0.0379 | $-60\,\%$ | $-6.3\,\%$ | 0 |

- The loss of reflected light is under 1 % of the radiance and is 0.81 in $F$: it is a differential error with gain $G$.
- A reference on the ground seen from flight height gives $d\,t_r$ directly (Week 1.7, Result 3), and removes that part without any model.
- The reference cannot give $t_F$. What remains is a scale error, $-6\,\%$ at 100 m.

> **Why?** Fluorescence loses five times more than reflected sunlight on the same path. Explain without formulas.

## 3. Result 2: a band does not follow Beer–Lambert's law

$t_F(h) = \overline{e^{-k(\lambda)h}}$ is a mean of exponentials with very different $k$. It is not an exponential.

**Claim.** For a single Lorentzian line with a saturated core, the absorbed width grows as the square root of the absorber amount $u$: $W = 2\sqrt{S\gamma u}$.

*Derivation.* $W = \int\big(1 - e^{-Su\gamma/(\pi(x^2 + \gamma^2))}\big)dx$. When the core is saturated, the integrand is 1 there whatever the exact profile, so $\gamma^2$ may be dropped: $W \approx \int\big(1 - e^{-a/x^2}\big)dx$ with $a = Su\gamma/\pi$. Substituting $x = \sqrt a\,z$ gives $W = \sqrt a\int(1 - e^{-1/z^2})dz = 2\sqrt{\pi a} = 2\sqrt{S\gamma u}$. $\qquad\blacksquare$

Weak lines absorb in proportion to $u$; saturated lines in proportion to $\sqrt u$. A band is a mixture:

- On a log–log plot the slope of the in-band absorption of fluorescence falls from 0.99 at 10 m to 0.56 at 1–2 km.
- An exponential fitted at 10 m predicts 18.3 % absorption at 500 m; the truth is 15.0 %.
- Reflected sunlight has lost its line cores already. It is absorbed only in the wings, weakly and linearly: $\kappa_r = 0.80 \times 10^{-4}$ per metre, against $\kappa_F = 4.0 \times 10^{-4}$ for fluorescence.
- With pressure, $\kappa_F \propto p$ (number density), and $\kappa_r \propto p^2$ (density times line width).

So: one coefficient per band is valid for one path length and one kind of light only. Corrections must be computed by integrating over the lines, separately for reflected light and for fluorescence.

## 4. Height and pressure as inputs with uncertainty

From (iii), an error $\delta h$ of the assumed height gives, to first order,

$$\delta F = \Big(G\kappa_r + \frac{F\kappa_F}{1 - d}\Big)\delta h = (0.0081 + 0.0010)\,\delta h = 0.0092\,\delta h \text{ per metre}.$$

- 10 % of $F$ corresponds to 16 m. With $u(h) = 5$ m: $u(F) = 0.047$, or 3 %.
- The sensitivity per metre hardly depends on the height itself. What does grow with height is the size of the correction, and with it the effect of any relative error of the model: 10 % of model error is 1.8 % of $F$ at 30 m and 6 % at 100 m.
- Height above the **target** is meant: terrain relief and canopy height count.
- The pressure dependence of the path terms is negligible (0.0015 in $F$ per hPa at 100 m). The pressure dependence of the column is not: section 5.

## 5. Result 3: the sun and the column

The depth at the ground follows the absorber amount on the sun's path, proportional to $m\,p$.

- In the model, $-\ln d = 0.843\,m^{0.576}$ to within 0.2 % between 0° and 70°. Beer–Lambert would give the exponent 1, saturated lines 1/2.
- At $\theta_s = 30°$: $-0.54\,\%$ per degree. The tolerance of 0.147 % is 0.27°. In mid-morning the sun moves by 0.1° to 0.25° per minute: **one determination of the depth is valid for one to three minutes.**
- A 20-minute flight with the sun rising from 33° to 30° and the reference seen at the start only: $+1.7$ in $F$ at the end, 115 %.
- Two looks at the reference, at start and end, with linear interpolation in time: at most 0.026, under 2 %.
- Pressure: $-0.103\,\%$ per hPa. If the depth is modelled and not measured, 1.4 hPa (12 m of altitude) costs 10 % of $F$.

**Brightness does not matter; composition does.** The retrieval contains the irradiance only through $d$. A change of irradiance that leaves the spectrum's shape alone has no effect. A cloud matters only through what it does to the shape: section 6.

## 6. Direct and diffuse light, shade

Direct and diffuse light have travelled different paths and have different depths. A horizontal reference receives both; a pixel with sunlit fraction $s$ receives the direct part only in proportion:

$$d_\text{eff}(s) = \frac{s(1 - q)\,d_\text{dir} + q\,d_\text{dif}}{s(1 - q) + q} .$$

**Claim.** A pixel processed with the reference's depth $d = (1 - q)d_\text{dir} + q\,d_\text{dif}$ has

$$\hat F - F = (1 - s)\;q(1 - q)\,\Delta\;\frac{rE_\text{out}}{\pi(1 - d)} .$$

*Derivation.* The pixel's continuum radiance is $c\,(s(1 - q) + q)$ with $c = rE_\text{out}/\pi$, and $\hat F - F = c\,(s(1 - q) + q)\,(d_\text{eff} - d)/(1 - d)$. Multiplying out, $(s(1 - q) + q)(d_\text{eff} - d) = s(1-q)d_\text{dir} + q\,d_\text{dif} - d\,(s(1-q) + q) = q(1 - q)(1 - s)\Delta$. $\qquad\blacksquare$

The error is proportional to the shaded fraction. **For illustration**, with $q = 0.15$ and $\Delta = 0.035$: 1.14 in $F$ for a fully shaded pixel, 0.57 for a half-shaded one; 10 % of $F$ at a shaded fraction of 0.13. If thin cloud raises $q$ from 0.15 to 0.40 after the reference was seen, the depth on a sunlit surface changes by $0.25\,\Delta$ and $F$ by 2.2.

The value of $\Delta$ is assumed. Its size and sign depend on aerosol, sun angle and filter. It can be measured: shade the reference and take the ratio again.

**Geometry that does cancel.** The angular distribution of reflected light (BRDF) multiplies both bands alike, as long as it is the same at both wavelengths, and drops out of the retrieval like any factor on the reflectance. The same holds for a reference that is not Lambertian. Geometry enters $F$ through the sunlit fraction and through the directionality of the emission itself, which is signal.

## 7. Worked example: the budget of the band depth

Requirement: 0.147 % for 10 % of $F$ (default scene).

| Cause | Sensitivity | Tolerance | How to meet it |
|---|---|---|---|
| Sun angle | $-0.54\,\%$ per degree | 0.27°, about 2 min | reference at both ends, interpolate; or model $d(m)$ |
| Column (pressure) | $-0.10\,\%$ per hPa | 1.4 hPa | measure the depth, do not model it |
| Path, reflected light | $-0.008\,\%$ per metre | 16 m | reference seen from flight height |
| Path, fluorescence | scale $-0.06\,\%$ of $F$ per metre | — | model $t_F$ |
| Diffuse share (illustrative) | $+8.8\,\%$ per unit of $q$ | 0.017 | reference during the measurement |
| Shaded fraction (illustrative) | 1.14 in $F$ per unit | 0.13 | retrieve per frame; classify sunlit pixels |

Every row except the fluorescence path is met by the same measure: a non-fluorescent reference, seen by the same pixels, from the same height, within a couple of minutes.

## 8. What breaks

| Assumption | If it fails |
|---|---|
| Continuum band free of absorption | Water vapour or a badly placed band: the path then changes $L_\text{out}$ too |
| Homogeneous path | Temperature and pressure change along long or slanted paths; compute per layer |
| Oxygen only | Aerosol scattering into the path adds light without the target's fluorescence; matters in haze and at long range |
| Reference horizontal and unshaded | A tilted or partly shaded panel has its own $d_\text{eff}$ |
| Linear drift in time | Fails near noon (the sun's zenith angle turns) and under changing cloud |

## 9. Common misconceptions

1. *"At 30 m the atmosphere can be neglected."* 0.24 % of in-band light is 18 % of $F$.
2. *"Transmittance of the band at 100 m is 0.96, so divide by 0.96."* That is $t_F$. Reflected light has $t_r = 0.992$, and it is the one with the gain.
3. *"Calibrate the absorption at one height and scale it."* A band is not an exponential.
4. *"Clouds ruin fluorescence measurements because the light changes."* Brightness cancels. The change of the direct-to-diffuse mixture does not.
5. *"The irradiance sensor on the ground gives the band depth."* Only if its instrument function equals the camera pixel's, and only for sunlit horizontal surfaces at its own height.

## 10. Further threads

- Radiative transfer with scattering, and retrieval of aerosol and pressure from the band itself, belong to Semester 2 (inverse problems).
- The sunlit fraction per pixel is an image-analysis problem, with its own uncertainty: Semester 3.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Path, ignored | $\hat F - F = -G(1 - t_r) - F(1 - t_F)/(1 - d)$ | continuum band unaffected |
| Path, exact | $F = (L_\text{in}^\text{s} - d\,t_rL_\text{out})/(t_F - d\,t_r)$ | same |
| Saturated line | $W = 2\sqrt{S\gamma u}$ | Lorentzian line, saturated core |
| Height error | $\delta F = (G\kappa_r + F\kappa_F/(1 - d))\,\delta h$ | first order |
| Sun | $-\ln d \approx a\,m^b$, $0.5 < b < 1$ | direct beam |
| Shade | $\hat F - F = (1 - s)\,q(1 - q)\,\Delta\,rE_\text{out}/(\pi(1 - d))$ | two-component illumination |

- Oxygen absorption between target and sensor in proximal sensing: Sabater et al., Remote Sensing 10 (2018).
- UAV spectroscopy at low altitude, geometry and reference panels: Aasen et al., Remote Sensing 10 (2018).
- Strong- and weak-line limits, the curve of growth: Goody & Yung, *Atmospheric Radiation*, chapter on band models; Liou, *An Introduction to Atmospheric Radiation*, chapter 4.
- Numbers of this week: `tests/test_solutions.py` in this folder.
