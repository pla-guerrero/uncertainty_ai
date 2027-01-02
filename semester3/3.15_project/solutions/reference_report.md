# Reference report — a learned correction of the FLD in new and in shifted flights, on synthetic data

**All numbers below are synthetic**: from simulated campaigns (marked S) or from the stand-in frames of `uqcourse.data` (marked D), executed by `solutions/project_solution.ipynb` and checked by `tests/test_solutions.py`. They describe no instrument. The report is a worked example of form; yours has six pages. $F$ is in mW m⁻² nm⁻¹ sr⁻¹. Intervals are 90 % intervals; patches are means of 8 by 8 pixels over 6 frames.

**Abstract.** A network that corrects the band depth of the FLD from sun angle and time was compared with the FLD and its budget by a rule fixed beforehand: lower interval score and coverage of at least 0.85 in new flights. Trained on 24 simulated flights and calibrated on 20, it passes in the same season (score 0.346 against 0.463; difference −0.118, 95 % interval −0.144 to −0.091; coverage 0.93). The FLD with two fitted coefficients has 0.303 and beats the network. The network's own uncertainty covers 0.88 of held-out patches of its training flights and 0.69 of vegetation patches in new ones. At low sun and under four times the assumed haze, the calibrated intervals of the FLD, the repair and the hybrid cover 0.55 to 0.77. Injected labels contain no scale, session or path error and nothing specific to vegetation. The recommendation is the repaired FLD.

## 1. Question and decision rule

$F = (L_\text{in} - d\,L_\text{out})/(1 - d)$, with the band depth $d$ taken from a reference seen before the flight. The largest row of the budget, 54 % of the variance, is the drift of $d$ with the sun. Its cause is known, so a model can remove it. The rule: worth using if, in new flights on vegetation, the interval score is lower than that of the FLD with its budget (95 % interval of the paired difference over campaigns below zero) and the coverage is at least 0.85.

## 2. Evidence

*S:* 12 campaigns. Scale and session error are drawn once per campaign; sun angle (20° to 45°), its rate, haze drift and height once per flight; time since the reference (0 to 3 minutes), reflectance, $F$ and noise once per patch. Each campaign has 24 training flights and 20 calibration flights with 12 labelled panel patches each, and 100 new flights. Settings were chosen on 4 other campaigns. Labels are fluorescence injected into panels. The effect sizes are those of Project 1; the haze drift (0.0003 per minute) is assumed. Forty-four flights with panels at several times after the reference would be a large field effort.

*D:* one flight with a reference and a wide field of view, and one without reference and with a uniform band depth.

## 3. Retrievals (S)

*FLD.* Eight rows; rms of error over $u$ 1.02. *Repair.* $\tilde d = \hat d\,[1 + qt(c_0 + c_1(\theta - 32.5))]$, with $q$ the rate of the sun angle $\theta$ and $t$ the time since the reference. *Hybrid.* A network gives the relative correction of $\hat d$ from $(\theta, q, t)$ and a second one the log of the noise. *Direct.* Six inputs, no FLD inside. Both networks are ensembles of five.

| rms error | FLD | repair | hybrid | direct |
|---|---|---|---|---|
| held-out patches of the training flights | 0.107 | 0.056 | 0.051 | 0.083 |
| panels in new flights | 0.104 | 0.061 | 0.068 | 0.114 |
| vegetation in new flights | 0.119 | 0.076 | 0.084 | 0.112 |

The table has no error bars. Week 4.13 adds them over twelve simulated campaigns: the repair beats the hybrid, narrowly on vegetation, and the order of the direct network and the FLD is not resolved.

Sun angle and rate are constant within a flight and identify it. With weak weight decay (0.0001) the network has the best log score on held-out patches, −1.68, and the worst in held-out flights, +1.46; the chosen value (0.001) has −1.32 there. Outside the training range the correction saturates: at 60° it is −0.19 %, where −0.44 % is needed and the repair gives −0.28 %.

## 4. Where the uncertainty comes from (S)

Hybrid; coverage and interval score without calibration.

| Variance used | training flights, held-out patches | new flights, panels | new flights, vegetation |
|---|---|---|---|
| spread of the members | 0.11, 0.659 | 0.13, 0.843 | 0.11, 1.104 |
| learned noise | 0.88, 0.196 | 0.76, 0.312 | 0.68, 0.448 |
| propagated budget, all rows | 0.96, 0.222 | 0.90, 0.272 | 0.84, 0.341 |
| spread + noise | 0.88, 0.195 | 0.77, 0.308 | 0.69, 0.442 |
| spread + noise + hidden rows | 0.95, 0.210 | 0.86, 0.291 | 0.79, 0.377 |
| everything, visible rows counted twice | 1.00, 0.261 | 0.96, 0.283 | 0.92, 0.337 |

| | Measures | Missing from it | Demonstrated |
|---|---|---|---|
| **Spread** | dependence on the initialisation | what the members share, above all the training flights | 0.005 beside an error of 0.084 |
| **Learned noise** | scatter of the labels around the fit | drift of each training flight that was fitted as signal; effects absent from the labels; which part is shared within a flight | 0.88 in its flights, 0.68 in new ones |
| **Propagated budget** | stated input errors through the Jacobian | the network's own error; unlisted or understated rows | 0.84 in new flights; haze four times larger: 0.61 after calibration |
| **Conformal factor** | stretch needed to cover injected labels of a new flight | errors that the labels do not contain; flights unlike those of the calibration | 2.62 instead of 1.645; low sun: 0.65 |

Visible rows are already in the learned noise, so only scale, session and path height are added. Counting all rows again gives the best coverage on vegetation in new flights, and 0.996 within the training flights: the repetition stands in for the between-flight error by accident.

*Mean of the 12 patches of a flight.* With the learned variance divided by 12, 0.58 of the intervals cover; with each row carried in its correlation form, 0.81.

## 5. New flights and shift (S)

Calibration factor from 20 flights, applied to the visible part; the hidden rows are added in quadrature and rest on the budget alone. Coverage and interval score on vegetation:

| | same season | late (2 to 3 minutes) | low sun (55° to 65°) | haze (four times) |
|---|---|---|---|---|
| FLD with its budget | 0.89, 0.463 | 0.89, 0.697 | 0.52, 0.865 | 0.67, 1.144 |
| repair, calibrated | 0.92, 0.303 | 0.92, 0.390 | 0.77, 0.287 | 0.55, 1.430 |
| hybrid, calibrated | 0.93, 0.346 | 0.90, 0.444 | 0.65, 0.644 | 0.61, 1.369 |
| direct, calibrated | 0.98, 0.559 | 0.96, 0.602 | 0.93, 7.721 | 0.81, 1.071 |
| hybrid worth using in place of the FLD | yes | yes | no: coverage | no: both |

The repair beats the hybrid in the season by 0.043 (95 % interval 0.016 to 0.070). The hybrid is not distinguishable from the FLD with 6 or 12 training flights and passes with 24; the repair passes with 6. At 48 flights the scores are 0.321 and 0.300.

*Calibration unit.* A factor from held-out patches of the training flights is 1.74 and covers 0.80 of the injected labels in new flights; from 20 other flights it is 2.62 and covers 0.94.

*What is noticed.* Low sun: the support check flags all flights, and no calibration flight is there, so the factor is infinite. Haze: no input changes; a null test on panels in the flight flags 47 %, at a false-alarm rate of 5 %. Late flights: recalibration on patches with $t > 2$ gives a factor of 2.96 and a coverage of 0.93.

*Abstention.* In a pool of ordinary and low-sun flights, keeping the half with the smallest learned noise keeps 87 % low-sun patches and raises the rms error from 0.097 to 0.101. The distance from the training range removes them (0.084).

*Frames (D).* Network with the position in the frame as input, trained on one flight's panel:

| rms error, coverage | one depth | ratio map | network |
|---|---|---|---|
| held-out panel patches | 2.39, 0.02 | 0.065, 0.97 | 0.076, 0.97 |
| field of the same flight | 1.93, 0.03 | 0.070, 0.90 | 0.076, 0.85 |
| other flight | 0.067, 0.92 | – | 2.08, 0.03 |

Patches are 4 by 4 pixels here. One labelled flight supports no statement about the next; nine are needed besides those used for training.

## 6. What the labels cannot show (S)

Coverage of the calibrated hybrid interval on injected panels (apparent) and on vegetation (true):

| World | Apparent | True | In the label? | Would be revealed by |
|---|---|---|---|---|
| as stated | 0.96 | 0.93 | | |
| height errors ten times larger | 0.96 | 0.86 | no | an active source on the ground seen from flight height |
| vegetation slope 0.0002 per nm | 0.96 | 0.45 | no | a spectrometer that resolves the band, over vegetation |
| scale error three times larger | 0.96 | 0.72 | no; the panel's brightness changes slightly | a source of known radiance seen through the optics |
| haze four times larger | 0.64 | 0.62 | yes, if the flight is labelled | panels in the flight |

For path and slope the signals of the panel have the same distribution in both worlds. Training, factor and apparent coverage are then the same whatever the number of labels. The session term belongs to the hidden rows as well and needs a second calibration session. The FLD is affected in the same way: 0.53 with the slope, 0.71 with the scale error.

## 7. Recommendation and limitations

Use the FLD with two fitted coefficients, calibrated over flights, with the sentence: "covers about 90 % of patches in flights with a sun angle of 20° to 45° and within 3 minutes of the reference, if scale, session and path height have their stated sizes and vegetation has no spectral slope; none of these was tested". Flights outside this range are refused. The comparison with the network is worth repeating when a row of the budget has a cause that is known but has no simple form, and when at least 24 labelled flights exist besides the calibration flights. Panels should be laid out in every flight: of the checks tried here they are the only one that responds to haze, and they miss about half of the affected flights. The simulation assumes its own budget and its own law for the sun drift; the number of flights at which the network passes depends on both.
