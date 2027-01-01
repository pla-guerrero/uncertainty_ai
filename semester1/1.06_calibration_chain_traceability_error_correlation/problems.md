# Problems — Week 1.6

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.6`. Suggested time 2 h.

Use the default scene unless told otherwise: $F = 1.5$, $A = 104.36$, $B = 102.86$, $(A + B)/2 = 103.61$. All uncertainties of radiances and coefficients are relative standard uncertainties.

---

## Section A — this week

### P1. Covariance from a list of effects (completion)

Both camera coefficients are obtained against the same spectrometer. The effects are: spectrometer absolute scale 2.0 % (the same error for both bands); a band-specific calibration error of 0.15 % in each band (independent between bands); camera noise in the calibration frames of 0.05 % in each band (independent).

(a) Complete: $u^2(c_k)/c_k^2 = \underline{\quad}$, relative covariance of $c_\text{in}$ and $c_\text{out}$ $= \underline{\quad}$, correlation $r = \underline{\quad}$.
(b) Compute the common-mode and differential-mode uncertainties $u_c$ and $u_d$.
(c) Compute the contribution of the calibration to $u(F)$, in absolute terms and as a percentage of $F$. Give the two parts separately.
(d) What would $u(F)$ be if the two coefficients were treated as independent with the same individual uncertainties? And as perfectly correlated?

### P2. The mode decomposition (goal and hint)

(a) Starting from $\delta F = A\,\varepsilon_\text{in} - B\,\varepsilon_\text{out}$, derive $\delta F = F\,\varepsilon_c + \tfrac12(A + B)\,\varepsilon_d$.
(b) Show that $\mathrm{Cov}(\varepsilon_c, \varepsilon_d) = \tfrac12\big(u^2(\varepsilon_\text{in}) - u^2(\varepsilon_\text{out})\big)$, whatever the correlation between the bands.
(c) The in-band radiance has 0.6 % noise and the out-of-band radiance 0.4 %, independent, and nothing else. Compute $u(F)$ through the modes, including the cross term, and check it against the direct formula.

*Hint.* For (b), expand the covariance of $\tfrac12(\varepsilon_\text{in} + \varepsilon_\text{out})$ with $\varepsilon_\text{in} - \varepsilon_\text{out}$.

### P3. A requirement, and the wavelength scale (bare)

(a) The calibration may contribute at most 10 % of $F$ to $u(F)$. What is the largest admissible $u_d$? If the differential error comes from independent, equal errors in the two bands, how large may each be?
(b) In sunlight, suppose the band radiance changes with a shift of the band centre by 30 % per nanometre for the in-band camera and by 0.2 % per nanometre for the out-of-band camera. Both filters are shifted by 0.05 nm relative to what the processing assumes. Compute $\varepsilon_d$ and the resulting error of $F$.
(c) Under the calibration lamp both slopes are 0.3 % per nanometre. What does the same shift do to the calibration? What does that say about validating the instrument under a lamp?

### P4. Errors in the regressor (bare)

Camera signal is regressed on spectrometer radiance over levels between 60 and 150 (same units as the radiances above). The spectrometer has an independent 3 % error at each level.

(a) For the four levels 60, 90, 120, 150, compute the attenuation factor of the least-squares slope with intercept, and the resulting bias of $c$.
(b) Derive the limit of the slope through the origin, $\sum x_i y_i/\sum x_i^2$, under the model of the notes with $\alpha = 0$, and evaluate its attenuation for the same levels.
(c) Show that Deming regression tends to ordinary least squares as $\lambda \to \infty$. What does it tend to as $\lambda \to 0$, and why is that sensible?
(d) A colleague proposes to use 40 levels instead of 4 "to get rid of the bias". Respond.

### P5. Pixels, plots and what cancels (bare)

Per pixel, the three components of $u(F)$ in the worked example are: noise 0.733, band-specific calibration 0.220, common calibration 0.030.

(a) Compute the uncertainty of the mean of $F$ over 1, 10, 100 pixels and in the limit of many pixels.
(b) Two plots are measured in the same flight. Both have $F = 1.5$; plot 1 has reflectance 0.40 and plot 2 has 0.50. Compute $(A + B)/2$ for plot 2 and the uncertainty of the **difference** of the plot means due to the band-specific calibration error ($u_d = 0.212\,\%$), ignoring noise.
(c) A colleague says: "we only compare treatments, so calibration errors cancel". Under what condition is that exactly right?

### P6. Where to spend the money (bare)

Using the effects of P1:

(a) Option 1 replaces the spectrometer by one with 1.0 % absolute uncertainty. Option 2 halves the band-specific calibration error to 0.075 %. Compute the calibration contribution to $u(F)$ for each.
(b) State the four defining requirements of a fiducial reference measurement, and say which of them your answer to (a) shows to be insufficient on its own for a fluorescence instrument.

---

## Section C — cumulative (unlabelled)

### C1.

The coefficient of each camera was determined from the mean of a 1000-pixel region. It is then applied to single pixels in flight, without a flat-field correction. Each camera has a response non-uniformity of 1 %, independent between the cameras. Compute the resulting error of $F$ for one pixel, and for the mean over a plot of $10 \times 10$ pixels. How does each pixel's error behave from frame to frame?

### C2.

The ratio $c_\text{in}/c_\text{out}$ was measured at three levels and its sample standard deviation $s$ is taken as an estimate of $u_d$. Give a 95 % confidence interval for the true standard deviation in units of $s$, assuming normal errors. What does it imply for the lab's Part B?

### C3.

A fit with three calibration levels gives an intercept of $-1.5$ DN with a standard error of 1.5 DN. Compute the two-sided p-value. The same test is made for two cameras in three calibration sessions; what threshold controls the family-wise error rate at 5 %?
