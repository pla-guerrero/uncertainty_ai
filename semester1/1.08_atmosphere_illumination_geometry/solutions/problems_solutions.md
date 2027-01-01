# Solutions — Week 1.8

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompt

**Section 2.** Oxygen absorbs in narrow lines. Sunlight has crossed the whole atmosphere before it reaches the canopy, and at the centres of the strong lines nothing is left of it: the reflected light consists of what passed between the lines. On the way up, the air can only take away more at the edges of those gaps. Fluorescence is emitted by the leaf at all wavelengths alike, including the line centres, where even a few metres of air absorb strongly. The same air therefore removes a larger share of the fluorescence than of the reflected sunlight.

---

## P1

(a) $L_\text{in}^\text{s} = \dfrac{rE_\text{in}}{\pi}\,t_r + F\,t_F$.

(b) $\hat F - F = -G(1 - t_r) - \dfrac{F(1 - t_F)}{1 - d}$.

(c) At 30 m: $-101.86 \times 0.0024 = -0.244$ and $-2.5 \times 0.0119 = -0.030$; together $-0.274$, or $-18\,\%$. At 100 m: $-0.815$ and $-0.095$; together $-0.91$, or $-60\,\%$.

(d) The first term: $G$ is proportional to the reflectance. Ignoring the path therefore subtracts from $F$ an amount that follows the brightness of the canopy. A map of $F$ over a field with varying reflectance shows a negative image of the reflectance on top of the fluorescence, and bright patches can come out with negative $F$.

## P2

(a) $L_\text{in}^\text{s} - d\,t_rL_\text{out} = \dfrac{rE_\text{in}}{\pi}t_r + Ft_F - d\,t_r\dfrac{rE_\text{out}}{\pi} - d\,t_rF$. Since $dE_\text{out} = E_\text{in}$ the two reflected terms cancel, leaving $F(t_F - d\,t_r)$.

(b) The retrieval divides by one minus the depth it was given: $\hat F = F(t_F - d\,t_r)/(1 - d\,t_r)$. At 100 m: $d\,t_r = 0.3968$ and $\hat F/F = (0.9621 - 0.3968)/0.6032 = 0.937$: $-6.3\,\%$.

(c) $\delta F/\delta h = G\kappa_r + F\kappa_F/(1 - d) = 0.0081 + 0.0010 = 0.0092$ per metre. With $u(h) = 5$ m, $u(F) = 0.046$, or 3 %. Tolerance: $0.15/0.0092 = 16$ m.

## P3

(a) With $x = \sqrt a\,z$: $W(a) = \sqrt a\int\big(1 - e^{-1/z^2}\big)dz$. The integral is a number that does not depend on $a$, so $W \propto \sqrt a$. (It equals $2\sqrt\pi$.)

(b) Exponential: $\kappa = -\ln(0.996)/10 = 4.0 \times 10^{-4}$ per metre and $1 - e^{-0.200} = 18.2\,\%$. Saturated limit: $0.40\,\% \times \sqrt{50} = 2.8\,\%$. The model's 15.0 % lies between, nearer the exponential: over 500 m most of the in-band absorption still comes from wavelengths that are not saturated, but enough of the cores are for a single exponential to be off by a fifth. Neither limit is usable; the band has to be integrated.

(c) The reflected light contains almost nothing at the line cores, where saturation happens. It is absorbed in the wings, where the optical depth of a kilometre of air is still small, so the exponentials are in their linear range.

## P4

(a) $0.147/0.54 = 0.27°$, which the sun covers in $0.27/0.15 = 1.8$ minutes.

(b) The sun angle changes by 3°, the depth by $3 \times 0.54 = 1.6\,\%$, and $F$ by $101.86 \times 0.016 = 1.65$, or 110 % (the lab's exact calculation gives 1.72: the slope is steeper at 33° than at 30°). The sign is positive: the band is shallower than assumed, and the extra in-band light is read as fluorescence.

(c) One look serves 1.8 minutes on either side, 3.6 minutes in all: six looks for 20 minutes. With linear interpolation two looks suffice: the depth is nearly linear in time over 20 minutes and the residual is the curvature, 0.026 in $F$ in the lab.

(d) The sun angle to 0.27° (trivial from time and position, but the panel must be level to the same accuracy if direct light dominates); the surface pressure to 1.4 hPa, since the column scales with it; and, implicitly, an unchanged instrument: the fitted $a$ and $b$ belong to one filter position, and 4 pm of thermal drift of the filter costs as much (Week 1.7). The fit also inherits the aerosol and diffuse share of the day it was made.

## P5

(a) With $c = rE_\text{out}/\pi$, the pixel's radiances are $L_\text{out} = c\,w + F$ and $L_\text{in} = c\,w\,d_\text{eff} + F$ with $w = s(1 - q) + q$. Then $\hat F - F = c\,w\,(d_\text{eff} - d)/(1 - d)$, and

$$w\,(d_\text{eff} - d) = s(1 - q)d_\text{dir} + q\,d_\text{dif} - \big[(1 - q)d_\text{dir} + q\,d_\text{dif}\big]\big[s(1 - q) + q\big] = q(1 - q)(1 - s)(d_\text{dif} - d_\text{dir}) .$$

(b) $152.79 \times 0.15 \times 0.85 \times 0.035/0.6 = 1.14$ per unit of shaded fraction: 1.14 for $s = 0$, 0.57 for $s = 0.5$. Ten percent of $F$ at a shaded fraction of $0.15/1.14 = 0.13$.

(c) At $q = 1/2$, where $q(1 - q)$ is largest. For $q = 0$ a shaded pixel receives no light and contributes no error (and no signal); for $q = 1$ there is no direct beam, every surface receives the same light and the reference's depth is right for all.

(d) Shade the reference from the direct beam with a small occluder, far enough away not to block much sky. The shaded ratio gives $d_\text{dif}$; the ratio of shaded to unshaded continuum signal gives $q$; and $d_\text{dir} = (d - q\,d_\text{dif})/(1 - q)$. Repeat over the day: all three change with the sun.

## P6

(a) Size of the correction: 0.274 at 30 m, 0.906 at 100 m. Model error of 10 %: 0.027 (1.8 % of $F$) and 0.091 (6.0 %). Height error of 5 m: $5 \times 0.0092 = 0.046$ (3.1 %) at both heights. Combined: 0.053 (3.6 %) at 30 m and 0.102 (6.8 %) at 100 m.

(b) At 30 m the height dominates; at 100 m the model does. A ground reference seen from flight height measures $d\,t_r$, so the large term $G(1 - t_r)$ needs neither the model nor the height. Only the fluorescence term is left: 10 % of model error on $F(1 - t_F)/(1 - d)$ is 0.003 at 30 m and 0.009 at 100 m, and 5 m of height error is 0.005. The budget drops below 1 % of $F$ at both heights.

---

## C1

| Effect | Between pixels | Between frames | Between flights |
|---|---|---|---|
| Sun angle assumed wrongly | common | structured: it drifts smoothly in time | independent, or common if the clock or position is wrong |
| Terrain relief missing from the height model | structured: smooth over the scene | structured: overlapping footprints share it | common for the same site |
| Shaded fraction | nearly independent at canopy scale, structured along rows | structured: it changes with view direction | structured: it follows the sun's position |

None of the three is "random noise", and none averages away in a mosaic.

## C2

$u(\text{slope}) = u/\sqrt{\sum(t_i - \bar t)^2}$ with $\sum(t_i - 10)^2 = 2(100 + 64 + 36 + 16 + 4) = 440$ min²: $0.020\,\%/\sqrt{440} = 0.00095\,\%$ per minute. The drift of 0.087 % per minute is determined to about 1 % of its value.

## C3

$\chi^2 = 0.79 \times 9 = 7.1$ with 9 degrees of freedom. $P(\chi^2_9 \le 7.1) = 0.37$. A value this small or smaller occurs more than a third of the time: no evidence against the line, and no evidence that the uncertainties are overestimated either. With 9 degrees of freedom the reduced chi-square has a standard deviation of $\sqrt{2/9} = 0.47$.
