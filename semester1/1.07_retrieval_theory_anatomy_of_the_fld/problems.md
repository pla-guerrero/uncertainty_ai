# Problems — Week 1.7

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.7`. Suggested time 2 h.

Default scene: $L_\text{in} = 62.62$, $L_\text{out} = 154.29$, $d = 0.40$, $r = 0.40$, $E_\text{out} = 1200$, $F = 1.5$; reflected continuum radiance $rE_\text{out}/\pi = 152.79$; $G = rE_\text{in}/\big(\pi(1 - d)\big) = 101.86$.

---

## Section A — this week

### P1. Band-depth form (completion)

(a) Complete: dividing the FLD by $E_\text{out}$ gives $F = \big(L_\text{in} - \underline{\quad}\big)/\big(\underline{\quad}\big)$.
(b) Complete: $\partial F/\partial d = \big(\underline{\quad} - L_\text{out}\big)/(1 - d)$, which for the default scene is $\underline{\quad}$.
(c) Show that $d\,\partial F/\partial d = -rE_\text{in}/\big(\pi(1 - d)\big)$, and evaluate the error of $F$ for a 1 % error of $d$.
(d) How accurately must $d$ be known for this error to stay below 10 % of $F$? How does the requirement change for a target with $r = 0.20$ and the same $F$?

### P2. Two assumptions (goal and hint)

(a) Derive $\hat F = F_\text{in}\,\dfrac{1 - d\,\alpha_F}{1 - d} + (1 - \alpha_r)\,\dfrac{r_\text{in}E_\text{in}}{\pi(1 - d)}$.
(b) Evaluate the bias for $\alpha_F = 1.11$ alone, for $\alpha_r = 0.9986$ alone, and for both.
(c) The two biases partly cancel. Explain why this cancellation cannot be relied on, by saying how each term changes when the canopy's reflectance doubles at constant $F$.

*Hint.* Use $dE_\text{out} = E_\text{in}$ to combine the two reflected terms.

### P3. The filter off-axis (bare)

(a) Expand $\lambda(\theta) = \lambda_0\sqrt{1 - \sin^2\theta/n_\text{eff}^2}$ to second order in $\theta$ and compute the shift at 1°, 2° and 5° for $\lambda_0 = 760.7$ nm and $n_\text{eff} = 2.0$, and at 2° for $n_\text{eff} = 1.5$.
(b) On the flank of the band the depth changes by 37 % per nm. Estimate the error of $F$ at 1° when the on-axis depth is used, and the largest angle at which it stays below 10 % of $F$.
(c) A colleague suggests correcting the shift with a vignetting-style flat field measured under the calibration lamp. Why does this not work?

### P4. Leakage (bare)

Both filters pass a leak of $\ell\kappa\,rE_\text{out}/\pi$ in addition to their band radiance.

(a) With $d$ taken from the true irradiances, show that $\hat F - F = \ell\kappa\,rE_\text{out}/\pi$.
(b) With $d$ replaced by the ratio $\rho = (d + \ell)/(1 + \ell)$ seen on a grey reference, show that $\hat F - F = \ell(\kappa - 1)\,rE_\text{out}/\pi$.
(c) The filters have optical density 4 outside the band, the sensor is sensitive over 600 nm, and the band's effective width is 1.064 nm. Compute $\ell$ and both biases for vegetation with $\kappa = 0.5$. Which optical density keeps the bias with a reference below 10 % of $F$?

### P5. The reference (bare)

(a) Channels: $S_k = g_k(r\bar E_k/\pi + FW_k)$ for the target and $S_k^\text{ref} = g_kr_\text{ref}\bar E_k/\pi$ for the reference. Show that $S_\text{in} - \rho S_\text{out}$ contains no reflected light, whatever $g_k$, $\bar E_k$ and $W_k$ are.
(b) The ratio $c_\text{in}/c_\text{out}$ is wrong by 0.2 %. Compute the error of $F$ with the reference, assuming the in-band coefficient itself carries the whole error, and compare with the value without the reference from Week 1.6.
(c) A panel of reflectance 0.5 is imaged in ten frames. Per frame and pixel the relative noise is 0.47 % in band and 0.30 % out of band. Compute $u(\rho)/\rho$ per pixel and the resulting error of $F$. Is it noise or bias in the $F$ maps of the flight?
(d) How many pixel-frames of the reference must be averaged to know $\rho$ to the 0.147 % that 10 % of $F$ requires?

### P6. Wide or narrow (bare)

A 3 nm filter sees a depth of 0.632 instead of 0.40. Assume both radiances are shot-noise limited, so that their relative noise is proportional to $1/\sqrt{wL}$ with $w$ the filter width.

(a) Compute $L_\text{in}$, and the two radiance terms $A = L_\text{in}/(1 - d)$ and $B = dL_\text{out}/(1 - d)$, for the 3 nm filter.
(b) Compare the noise of $F$ for the two filters.
(c) Compare the gain for differential errors.

---

## Section C — cumulative (unlabelled)

### C1.

The budget of Week 1.6 had a common calibration term of 2.0 % and band-specific terms that made $u_d = 0.224\,\%$. Give the calibration contribution to $u(F)$ without a reference and with one.

### C2.

A variance $s^2$ estimated from ten frames is used to weight a pixel's residual, $\chi^2 = \text{residual}^2/s^2$. For normal noise, what is the expectation of $\chi^2$ for a perfect model? What does that do to a reduced chi-square computed with per-pixel variances, and what is the remedy?

### C3.

A surface with 28 coefficients is fitted to 5120 pixels with known noise. What is the standard deviation of the reduced chi-square under the hypothesis that the model is right? Two fits give 1.10 and 0.98. Decide.
