# Reference report — fluorescence from two cameras with a learned depth correction: what the interval means in a new day, on generated frames

**No instrument is described here.** Marked F: generated `.tif` frames of one campaign, read through the same code as real ones. Marked S: 40 simulated campaigns of the same design. All numbers come from `solutions/project_solution.ipynb` and are checked by `tests/test_solutions.py`, except those of the side runs at the end of section 7, which were recorded by hand. The report is a worked example of form; yours has eight pages and an instrument. $F$ is in mW m⁻² nm⁻¹ sr⁻¹; ± is the half-width of a 95 % $t$ interval over the stated unit.

**Abstract.** A band-depth correction was learned from panels of 12 flying days, calibrated on 15 and tested on 15 others, with all choices sealed beforehand. The correction with two fitted coefficients was adopted: its interval score is lower than that of the FLD by 0.122 ± 0.050 (15 days). The network also beats the FLD; its difference from the two coefficients, 0.027 ± 0.052, is not resolved. The 90 % interval covers 0.95 ± 0.06 of injected labels in the test days. For one patch the haze drift leads the variance (43 %), for the campaign mean the calibration scale (82 %). Error bars over the days of one campaign miss the change of training and calibration days. The budget was checked only against a generator written by the same hand.

## 1. Question, population, rules

What may be stated about $F$ in a patch of a new flying day of the same campaign: same calibration, sun angle within the training range, at most 3 minutes after the reference? The choices are in `reference_preregistration.md`. They were not changed after the first execution, but the author wrote the generator, so the seal shows the procedure and no foresight. Adoption rule: leave the FLD only for a retrieval with a significantly lower score (Holm, 5 %) and a coverage of at least 0.85; prefer the network only if it also beats the two coefficients.

## 2. Data and instrument (F)

Generated: 42 days of two flights, and 8 challenge days. Each flight has a reference, three panel passes and one pass over the field; a frame holds 6 patches of 8 × 8 pixels. Session error, path height and haze are drawn with assumed sizes. Gain, noise and dark level are estimated from the calibration frames. The items that a real instrument would need (brief, section 3) are all unfilled.

The flights of `uqcourse.data` play the part of "own flights with too few days". One of the two has no reference and is refused. For the other the panel, made of the second half of the reference frames, passes; it tests noise only. The median uncertainty is 0.197, of whose variance 76 % is a sun drift that the panel did not experience. One day allows a conformal level of at most 0.50.

## 3. Retrieval and its uncertainty

$\hat F = (\hat L_\text{in} - \tilde d\hat L_\text{out})/(1 - \tilde d)$ with $\tilde d = \hat d(1 + c)$. The correction $c$ depends on sun angle, rate and time. *FLD:* $c = 0$. *Repair:* $c = qt[c_0 + c_1(\theta - 32.5)]$. *Network:* ten small networks; weight decay 0.1, chosen by left-out training days (F).

*Budget check (F).* On the panels of 12 training days the mean of $(e/u)^2$ for the FLD is 0.99 ± 0.27. Variances wrong by a quarter would not have been noticed.

*Model uncertainty (S).* Each member gets one Dirichlet weight per training day. Error of the learned correction over the spread of the members, in new days:

| Weights | repair | network |
|---|---|---|
| equal, other starting values | no spread | 12.8 |
| one per pass | 1.68 | 2.21 |
| one per day | 1.20 | 1.70 |

The day-wise bootstrap is the best of the three and still too small for both. The conformal factor takes up the rest.

*Interval.* $\hat F \pm \sqrt{\hat q^2u_\text{vis}^2 + 1.645^2u_\text{hid}^2}$, $\hat q$ from 15 calibration days with the day as the unit: 1.81 (FLD), 1.98 (repair), 1.86 (network). The theorem covers the first term, for injected labels, on average over patches and days.

## 4. Results on the test days (F)

Population: new days of this campaign. Unit: day, 15. Redrawn: test days. Held fixed: calibration, training days, calibration days, starting values. Family: three differences, Holm.

| Injected panels, visible interval | score | coverage | half-width | rms error |
|---|---|---|---|---|
| FLD | 0.400 ± 0.133 | 0.93 ± 0.07 | 0.164 | 0.101 |
| repair | 0.278 ± 0.083 | 0.95 ± 0.06 | 0.115 | 0.065 |
| network | 0.305 ± 0.134 | 0.92 ± 0.08 | 0.111 | 0.071 |

| Difference of scores | mean | Holm | detectable (80 % power) |
|---|---|---|---|
| repair − FLD | −0.122 ± 0.050 | 0.0003 | 0.071 |
| network − FLD | −0.095 ± 0.024 | below 0.0001 | 0.034 |
| network − repair | +0.027 ± 0.052 | 0.29 | 0.073 |

Adopted: the repair. The third difference is unresolved: a difference of the size seen could not have been detected with these days.

*Audit on vegetation, full interval, generated truth:* coverage 0.89 ± 0.12 (FLD), 0.92 ± 0.10 (repair), 0.89 ± 0.12 (network). It does not exist for real flights.

## 5. Shift and refusal (F, S)

| Share of field patches | reported | support | null test | half-width above 0.20 |
|---|---|---|---|---|
| test days (F, 15 days) | 0.72 | 0.10 | 0.10 | 0.08 |
| low sun (F, 4 days) | 0.00 | 1.00 | 0.00 | 0.00 |
| four times the haze (F, 4 days) | 0.42 | 0.00 | 0.50 | 0.08 |
| ordinary days (S) | 0.81 | 0.05 | 0.04 | 0.10 |
| four times the haze (S) | 0.38 | 0.05 | 0.53 | 0.04 |

The probability of a false alarm for an exchangeable day is at most 1/16; 0.04 was found over campaigns. At low sun the stated half-width is smaller than on the test days (median 0.089 against 0.145), so the requirement alone would have let these patches through. Under strong haze the null test refuses 0.56 of the days. Coverage rises from 0.60 over all patches to 0.93 over the reported ones (S); this is a measurement, not a guarantee. Four challenge days of each kind are too few for rates.

## 6. What drives the uncertainty

Shares of the stated variance, adopted retrieval, field patches of the test days (F), in %:

| Mean over | $u$ | signal noise | reference noise | haze | correction | scale | session | height |
|---|---|---|---|---|---|---|---|---|
| a patch | 0.079 | 23 | 12 | 43 | 5 | 16 | 0.2 | 0.4 |
| a flight | 0.065 | 5 | 3 | 62 | 8 | 21 | 0.3 | 0.5 |
| a day | 0.060 | 3 | 2 | 66 | 5 | 24 | 0.3 | 0.3 |
| the campaign | 0.032 | 1 | 0.4 | 16 | 0.1 | 82 | 1 | 0.1 |

Action for a patch: see the reference more often. For the mean: a second calibration against another standard; more flights do not help much. Dividing the patch uncertainty by $\sqrt n$ would give 0.006 for the campaign mean; its rms error is 0.035, and the budget with scopes states 0.033 (S).

*Intervention (S).* Removing one cause at a time lowers the squared error by 44 ± 7 % for haze (stated 45 %), 23 ± 3 % for signal noise (22 %) and 14 ± 9 % for the scale (17 %). When the true haze drift is three times the stated one, its stated share stays at 45 %, its removal lowers the squared error by 88 ± 9 %, and the squared error is 4.4 times the stated variance. Shares explain the budget, not the error.

## 7. What one campaign can show (S)

*Unit of calibration.* Coverage of injected labels in new days by the repair, 40 campaigns:

| | budget, 1.645 | by patch | by flight | by day |
|---|---|---|---|---|
| haze as stated | 0.90 ± 0.01 | 0.91 ± 0.01 | 0.93 ± 0.01 | 0.96 ± 0.01 |
| three times the haze, all days | 0.66 ± 0.02 | 0.90 ± 0.02 | 0.92 ± 0.02 | 0.95 ± 0.01 |

Where the budget was right, calibration only cost width: the factor is 2.04 in place of 1.645. Where it was wrong, calibration repaired it. Calibration by patches did not fall clearly below 0.90 in either world. The reason to use the day is the guarantee, not a failure seen here.

*The error bar.* The interval over 15 test days for repair − FLD contains the mean of 150 further days of the same campaign in 98 % of the campaigns, and the mean over campaigns in 68 %; for network − repair it is 88 % and 65 %. The means scatter by 0.029 between campaigns; the standard error over days is 0.016. The results of section 4 therefore hold for these fitted retrievals in this campaign. Over campaigns the differences are −0.135 ± 0.009 (repair − FLD) and +0.022 ± 0.005 (network − repair). The repair was adopted in 39 campaigns, the FLD in one, the network in none.

*Side runs during development (F, not in `results.json`).* One further generated campaign gave the opposite choice from the sealed one: with generator seed 7, 40 days and hence 10 training days, the network was adopted, with −0.101 ± 0.015 (repair − FLD), −0.121 ± 0.016 (network − FLD) and −0.020 ± 0.006 (network − repair). This does not contradict "none in 40": those campaigns have 12 training days, and none in 40 still allows a rate of up to 7 % (one-sided 95 % bound); whether the shorter training or chance made the difference was not tested. Twelve more campaigns of the sealed size (seeds 7 to 18) all adopted the repair, but in 10 of them network − repair, between +0.005 and +0.045, was resolved in favour of the repair, unlike in section 4. A campaign of 14 days at the 80 % level (seed 9) also adopted the repair and resolved that difference, +0.031 ± 0.014; with its choices the 40 simulated campaigns adopted the repair in 26 and the FLD in 14.

## 8. Limitations and recommendation

Not tested, with what would test it: scale (a second standard), session (repeated calibrations), path height (a ladder of heights over a fluorescent target), slope of the reflectance and canopy structure (a spectrometer over vegetation that resolves the band), registration (a target with sharp edges), filter response (a tunable source). The generator contains none of the effects listed in section 6 of the brief, and its drift law is the one from which the two coefficients were derived. That favours the repair over the network.

Use the repair with the datasheet beside the map. Before a campaign is planned: 15 test days detect a difference of 0.043 in the score (S, standard deviation between days 0.055), 5 days one of 0.091, and 9 calibration days are the least for a 90 % statement. The network would need another campaign, or a row of the budget with a known cause and no simple form.
