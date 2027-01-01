# Solutions — Week 1.7

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The two radiance terms are $A = L_\text{in}/(1 - d) = G + F/(1 - d) = 101.86 + 2.50$ and $B = dL_\text{out}/(1 - d) = G + Fd/(1 - d) = 101.86 + 1.00$, so $(A + B)/2 = G + 1.75$. A calibration error multiplies the whole radiance, including the fluorescence in it; an error of $d$ concerns only the reflected part. The difference is the share of fluorescence in the radiances, under 2 %.

**Section 7.** The map is measured once and then used for every frame. Its noise is a fixed realisation: the same error at the same pixel in every frame, independent between pixels and fully common between frames. In the language of Week 1.6 it is structured, and averaging frames does not reduce it. It can be removed because the true map is a smooth function of position (it depends on the angle of incidence), while the noise is independent from pixel to pixel: a fit with few parameters keeps the former and averages the latter.

---

## P1

(a) $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$.

(b) $\partial F/\partial d = (F - L_\text{out})/(1 - d) = (1.5 - 154.29)/0.6 = -254.6$.

(c) $d\,\partial F/\partial d = -d(L_\text{out} - F)/(1 - d) = -d\,rE_\text{out}/\big(\pi(1 - d)\big) = -rE_\text{in}/\big(\pi(1 - d)\big) = -101.86$. A 1 % error of $d$ changes $F$ by $-1.02$, which is 68 % of $F$.

(d) $0.15/101.86 = 0.147\,\%$. For $r = 0.20$ the gain halves to 50.93 and the requirement relaxes to 0.29 %. The requirement on $d$ is set by the brightest target in the scene.

## P2

(a) $L_\text{in} - dL_\text{out} = \dfrac{r_\text{in}E_\text{in}}{\pi} + F_\text{in} - \dfrac{d\,r_\text{out}E_\text{out}}{\pi} - dF_\text{out} = \dfrac{(r_\text{in} - r_\text{out})E_\text{in}}{\pi} + F_\text{in}(1 - d\alpha_F)$, using $dE_\text{out} = E_\text{in}$. Dividing by $1 - d$ and writing $r_\text{in} - r_\text{out} = (1 - \alpha_r)r_\text{in}$ gives the claim.

(b) Fluorescence alone: $1.5 \times (1 - 0.444)/0.6 - 1.5 = -0.110$, or $-7.3\,\%$. Reflectance alone: $0.0014 \times 101.86 = +0.143$, or $+9.5\,\%$. Both: $+0.033$.

(c) The fluorescence term is proportional to $F$ and independent of reflectance. The reflectance term is proportional to the reflected radiance: if the reflectance doubles it becomes $+0.285$ while the other stays at $-0.110$, and the net bias changes from $+0.033$ to $+0.175$. The cancellation holds for one brightness only. Across a scene the bias follows the near-infrared reflectance, which is the variable most treatments change.

## P3

(a) $\lambda(\theta) \approx \lambda_0\big(1 - \theta^2/(2n_\text{eff}^2)\big)$ with $\theta$ in radians, so the shift is $\lambda_0\theta^2/(2n_\text{eff}^2)$. For $n_\text{eff} = 2$: 0.029 nm at 1°, 0.116 nm at 2°, 0.724 nm at 5° (exact: 0.723). For $n_\text{eff} = 1.5$ at 2°: 0.206 nm. A lower index means a larger shift.

(b) At 1°: $\delta d/d = 0.37 \times 0.029 = 1.07\,\%$, so $\delta F = -101.86 \times 0.0107 = -1.09$, 73 % of $F$ (the lab's full calculation gives $-1.05$; the slope is not quite constant). For 10 %: $\delta d/d \le 0.147\,\%$, a shift of $0.147/37 = 0.0040$ nm, reached at $\theta = \sqrt{2n_\text{eff}^2\,\delta\lambda/\lambda_0} = \sqrt{8 \times 0.0040/760.7} = 0.0065$ rad $= 0.37°$.

(c) A flat field under the lamp measures how much light each pixel receives: vignetting and the change of peak transmission with angle. The lamp's spectrum is smooth, so a filter shifted by a tenth of a nanometre transmits the same signal as an unshifted one; the flat field contains no information about the shift. In sunlight the shift moves the filter across the absorption lines and changes the ratio of the two bands. The correction needed is of the band depth, per pixel, under the spectrum with the feature in it.

## P4

(a) $L_\text{in}$ and $L_\text{out}$ each gain $\ell\kappa\,c$ with $c = rE_\text{out}/\pi$. The numerator $L_\text{in} - dL_\text{out}$ gains $\ell\kappa\,c\,(1 - d)$; dividing by $1 - d$ gives $\hat F - F = \ell\kappa\,c$.

(b) Now $\hat F = (L_\text{in}' - \rho L_\text{out}')/(1 - \rho)$ with $L_\text{in}' = c(d + \ell\kappa) + F$, $L_\text{out}' = c(1 + \ell\kappa) + F$. The numerator is $c\big[d + \ell\kappa - \rho(1 + \ell\kappa)\big] + F(1 - \rho)$. With $\rho = (d + \ell)/(1 + \ell)$,

$$d + \ell\kappa - \rho(1 + \ell\kappa) = \frac{(d + \ell\kappa)(1 + \ell) - (d + \ell)(1 + \ell\kappa)}{1 + \ell} = \frac{\ell(1 - d)(\kappa - 1)}{1 + \ell},$$

and $1 - \rho = (1 - d)/(1 + \ell)$. The ratio is $\ell(\kappa - 1)\,c$.

(c) $\ell = 10^{-4} \times 600/1.064 = 0.0564$. Known irradiance: $0.0564 \times 0.5 \times 152.79 = +4.3$. With the reference: $0.0564 \times (-0.5) \times 152.79 = -4.3$. Either way almost three times the signal. For 10 % of $F$ with the reference: $\ell \le 0.15/(0.5 \times 152.79) = 0.0020$, a blocking of $0.0020 \times 1.064/600 = 3.5 \times 10^{-6}$, optical density 5.5 over the whole sensitive range of the sensor. (The model is crude: the sensor's sensitivity and the spectra are not flat. It gives the order of magnitude, and the reason to ask the supplier.)

## P5

(a) $\rho = g_\text{in}\bar E_\text{in}/(g_\text{out}\bar E_\text{out})$. Then $\rho S_\text{out} = g_\text{in}\dfrac{\bar E_\text{in}}{\bar E_\text{out}}\Big(\dfrac{r\bar E_\text{out}}{\pi} + FW_\text{out}\Big) = g_\text{in}\dfrac{r\bar E_\text{in}}{\pi} + g_\text{in}F\dfrac{\bar E_\text{in}}{\bar E_\text{out}}W_\text{out}$. The first term equals the reflected part of $S_\text{in}$ and cancels. The gains appear only as the common factor $g_\text{in}$; $g_\text{out}$ has dropped out entirely.

(b) The error enters through $d_\text{eff} = \rho\,c_\text{in}/c_\text{out}$: $\delta F = F\,\delta d/(1 - d) = 1.5 \times 0.4 \times 0.002/0.6 = 0.002$; and through the scale $c_\text{in}$: $1.5 \times 0.002 = 0.003$. Together 0.005, or 0.33 % of $F$. Without the reference: $A \times 0.002 = 0.209$, or 14 %. A factor of 42.

(c) $u(\rho)/\rho = \sqrt{0.47^2 + 0.30^2}\,\%/\sqrt{10} = 0.176\,\%$, and $101.86 \times 0.00176 = 0.18$ in $F$ (12 %). It is a bias per pixel, identical in every frame: a fixed pattern in the $F$ maps, which averaging flight frames does not reduce.

(d) $(0.556/0.147)^2 = 14.3$: fifteen pixel-frames. The requirement is easy to meet for the frame as a whole and for a smooth map; it is not met per pixel with ten frames unless the map is smoothed.

## P6

(a) $E_\text{in} = 758.4$, $L_\text{in} = 0.4 \times 758.4/\pi + 1.5 = 98.06$. $A = 98.06/0.368 = 266.5$ and $B = 0.632 \times 154.29/0.368 = 265.0$.

(b) $u^2(F) \propto A^2/(wL_\text{in}) + B^2/(wL_\text{out})$. At 1 nm: $104.36^2/62.62 + 102.86^2/154.29 = 242.5$. At 3 nm: $266.5^2/(3 \times 98.06) + 265.0^2/(3 \times 154.29) = 393.1$. The noise of $F$ is $\sqrt{393.1/242.5} = 1.27$ times larger with the wide filter, despite three times the light.

(c) $(A + B)/2$ is 265.7 against 103.6: every differential error (calibration, reflectance slope, depth) costs 2.6 times more.

---

## C1

Without a reference (Week 1.6, P1): $\sqrt{(1.5 \times 0.02003)^2 + (103.61 \times 0.002236)^2} = 0.234$, or 15.6 %. With a reference, $u_d$ has gain $F\,d/(1 - d) = 1.0$ and contributes 0.0022; the in-band coefficient's own uncertainty of 2.006 % has gain $F$ and contributes 0.030. Total 0.030, or 2.0 % of $F$: the budget is back to the figure on the certificate.

## C2

$(n - 1)s^2/\sigma^2 \sim \chi^2_\nu$ with $\nu = 9$, and $\mathbb E[1/\chi^2_\nu] = 1/(\nu - 2)$, so $\mathbb E[\sigma^2/s^2] = \nu/(\nu - 2) = 9/7 = 1.29$. A reduced chi-square with per-pixel variances from ten frames is inflated by up to 29 % for a perfect model: pixels whose variance happened to come out small are over-weighted. (Where the noise is a combination of two such variances, as for the ratio, the inflation is smaller.) The remedy is to pool: if the noise is the same for all pixels, or a smooth function of signal, estimate it from all of them. This is the Student-$t$ effect of Week 1.3 in another guise.

## C3

With $\nu = 5092$ the reduced chi-square has standard deviation $\sqrt{2/\nu} = 0.0198$. A value of 1.10 is five standard deviations high: the model is rejected, although "1.1" looks close to 1. A value of 0.98 is one standard deviation low: consistent. With thousands of degrees of freedom the reduced chi-square must be compared with $1 \pm 0.02$, not with "about 1".
