# Reference report — three 90 % intervals for FLD fluorescence, on synthetic data

**All numbers below are synthetic**: from the stand-in of `uqcourse.data` (marked D) or from simulated campaigns drawn from the full budget of Project 1 (marked S), executed by `solutions/project_solution.ipynb` and checked by `tests/test_solutions.py`. They describe no instrument. The report is a worked example of form; yours has six pages. $F$ is in mW m⁻² nm⁻¹ sr⁻¹. Intervals are 90 % intervals; plots are means of 16 by 16 pixels.

**Abstract.** A budget, a posterior and conformal calibration were used to state 90 % intervals for fluorescence retrieved with a reference in the scene. Budget and posterior coincide per plot (standard uncertainty 0.056 with all rows), because they share the model and its inputs; they cover 90.5 % of plots in new simulated flights. Each route fails when its assumption does: the budget without its assumed rows covers 60 %; the posterior that takes the band depth as exact covers 32 %, and one that learns the depth from the scene covers 11 of 20 plots; conformal calibration on 20 plots of one flight covers 73 %. Calibrated on 20 flights it covers 93 %. The data contain one flight with labels, and nine are needed. The recommendation is the budget interval, with its untested rows listed.

## 1. Retrieval and inputs

$F = (S'_\text{in} - \rho S'_\text{out})/(\beta_\text{in} - \rho\,\beta_\text{out})$, with $\rho$ the fitted map of the reference's signal ratio. Noise model, calibration covariance and effect sizes are those of Project 1; five of its nine rows are assumed. The rebuilt budget agrees with Project 1 to better than 0.1 %.

## 2. Evidence

*D:* one flight with a reference (10 reference and 6 target frames, 20 plots) and one with a uniform band depth. *S:* in each campaign the spectrometer scale and the session term are drawn once; the time since the reference and the height once per flight; map error, flat field and noise once per plot. Plots have reflectances of 0.3 to 0.5 and $F$ of 0.5 to 2.5. The median $u(F)$ per plot is then 0.064, of whose variance the time since the reference carries 65 % and the scale 24 %. The calibration line (0.3 % of the plot variance in Project 1) is left out of the simulation.

## 3. Three intervals on the data (D)

| | per pixel, exercised | per plot, exercised | per plot, full |
|---|---|---|---|
| GUM: $u(F)$ | 0.249 | 0.0275 | 0.0557 |
| posterior sd, band depth, calibration and path exact | 0.240 | 0.0154 | 0.0168 |
| posterior sd, their errors added | 0.241 | 0.0275 | 0.0557 |
| posterior sd, their errors integrated out | — | 0.0274 | 0.0543 |
| truth in the GUM interval | 90.4 % | 19 of 20 | 20 of 20 |
| truth in the posterior interval, errors added | 91.0 % | 19 of 20 | 20 of 20 |

*GUM.* Coverage factor 1.645; the Monte Carlo interval of the full budget has 1.63, because the leading term is rectangular.

*Posterior.* Prior $F \sim \mathcal N(1, 1^2)$, assumed. The averaging kernel is 0.94 per pixel and 0.9998 per plot: the prior matters for pixels only. Averaging pixel posteriors would move a plot mean by up to 0.042, more than its stated uncertainty.

*Conformal.* Score $|\hat F - y|/u$. With fluorescence injected into half of the reference frames, a random split of the pixels gives a factor of 1.61; it covers 89.7 % of the held-out pixels of the same frames and 89.8 % of the field's pixels. For plots of the next flight the factor is infinite: there is one flight with labels.

## 4. What each interval states

| | Conditions on | Covers if | Averages over | Broken by | Demonstrated |
|---|---|---|---|---|---|
| **GUM** | measurement model and effects table | the table is complete, its sizes and correlation forms are those of the actual errors | repetitions with every effect drawn again, calibration included | a missing or understated row | assumed rows left out: 60 % (S); one band depth for a wide field: 4 % of pixels (D) |
| **Posterior, band depth exact** | data, prior, model, $\hat{\mathbf b}$ | the model and $\hat{\mathbf b}$ are exact | truths from the prior, and noise | any error of $\hat{\mathbf b}$ | 32 % (S) |
| **Posterior, parameters integrated** | data, priors of $F$ and $\mathbf b$, form of the model | truths and parameters follow their priors, and the form is right | truths, parameters and noise from the model | a wrong form, which the data then reinforce | depth learned from the scene: 11 of 20 plots (D) |
| **Conformal** | how the units were collected | the new flight is exchangeable with the calibration flights, labels included; at least 9 flights | calibration sets, new flights, plots within them | calibration and test units of different kinds | plots of one flight: 73 % (S); central panel to the rest of the frame: 1.7 % (D) |

## 5. Failures

**New flights (S).** 2000 campaigns; coverage of plot means in new flights of the same campaign.

| Interval | Coverage | sd between campaigns | Mean width | Interval score |
|---|---|---|---|---|
| GUM, full budget | 0.905 | 0.077 | 0.209 | 0.248 |
| GUM, assumed rows missing | 0.595 | 0.077 | 0.118 | 0.376 |
| posterior, parameters exact | 0.319 | 0.044 | 0.059 | 0.619 |
| posterior, parameters integrated | 0.905 | 0.077 | 0.209 | 0.248 |
| conformal, 20 plots of 1 flight | 0.734 | 0.200 | 0.164 | 0.322 |
| conformal, 20 flights of 6 plots | 0.933 | 0.040 | 0.224 | 0.243 |
| the same, assumed rows missing from $u$ | 0.937 | 0.035 | 0.251 | 0.272 |

The budget's coverage is an average over campaigns; in one of twenty it is below 0.74, because the scale error stays for the season. Conformal calibration within the campaign contains that error in its labels, if they pass through the instrument. Its 0.933 lies above 0.90 because the rank rule is conservative for few flights.

*Learned band depth (D).* With $F$ taken as constant in a plot, the slope of $L_\text{in}$ on $L_\text{out}$ gives the depth, and the posterior standard deviation falls from 1.02 to 0.36. Fluorescence that varies with reflectance is read as a change of slope: errors up to 3.2. Of the 15 plots that pass a residual test, 9 are covered. With the whole frame as one plot the posterior is $0.70 \pm 0.06$ and the truth 1.12. On simulated plots that obey the model the coverage is 0.905.

*Central panel (D).* One band depth of 0.400 for the frame, calibrated on 576 injected pixels at the centre: factor 4.5, and 1.7 % of the other pixels covered. Their mean error is $-5.5$. A random split over the frame covers 88.9 % with a factor of 23.5: valid for these frames and useless.

*Calibration units (S).* The variance of the coverage corresponds to 45 independent scores for 20 flights of 6 plots, to 57 for 20 flights of 60 plots, and to 154 for 60 flights of 6. Beyond a few plots per flight, more of them hardly count.

## 6. Validation

*Null test (D).* 20 plots of one flight: root mean square of $\zeta$ 1.03, $|E_n| \le 1$ in all. One flight is one comparison for every error that the flight shares.

*Campaign of 6 flights with 5 zero targets (S).* With a correct budget, a test of the mean $\zeta$ that counts 30 comparisons rejects in 37 % of campaigns; with flights as units in 6.2 %, a little above 5 % because six flight means with a rectangular error are not normal. The 30 comparisons are worth 6.6.

*Labels (S).* Coverage on vegetation after calibration on 20 flights:

| Label | budget right | scale error three times larger | vegetation slope 0.0002 per nm |
|---|---|---|---|
| zero target | 0.92 | 0.70 | 0.33 |
| numerical injection | 0.88 | 0.66 | 0.28 |
| optical source, known to 3 % (assumed) | 0.95 | 0.90 | 0.41 |

Zero targets and numerical injection contain no error proportional to $F$. No panel label contains a property of vegetation.

*Shift (S).* With the reference seen after 3 minutes instead of 1, a constant-width conformal interval covers 0.44; normalised by the budget for the actual time it covers 0.93, as the GUM interval does. That is the budget's merit, not a conformal guarantee.

## 7. Recommendation and limitations

Deliver $\hat F \pm 1.645\,u$ per plot, with the sentence: "covers in 90 % of repetitions if the listed effects are complete and of the stated size; the rows marked assumed have not been tested". The assumed time since the reference decides the result: stated three times too short, it gives a coverage of 0.68. Nine labelled flights would allow a first check of the coverage factor. A threefold scale error would go unnoticed in every test that uses zero targets. The simulation assumes the budget it starts from and cannot confirm it.
