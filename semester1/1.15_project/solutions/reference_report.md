# Reference report — uncertainty budget of FLD fluorescence from the synthetic two-camera stand-in

**All numbers below come from synthetic data** (the stand-in of `uqcourse.data`, executed by `solutions/project_solution.ipynb`; `tests/test_solutions.py` checks each against `results.json`). They describe no instrument. The report is a worked example of form and length: about two pages where yours has six. Radiances and $F$ are in mW m⁻² nm⁻¹ sr⁻¹; every uncertainty is a standard uncertainty.

**Abstract.** With a non-fluorescent reference in the scene, $u(F)$ is 0.28 per pixel (25 % of a median $F$ of 1.10) and 0.056 per mean of a plot of 16 by 16 pixels (5.1 %). Per pixel it is set by frame noise, the flat-field residual and the time since the reference was seen; per plot by the time since the reference, the spectrometer's scale and frame noise. Without a reference, with a band depth modelled to 1 %, $u(F)$ is 1.09 per pixel and 1.05 per plot: as large as $F$. The part of the budget that the data realise is confirmed against the known truth at both scales. Five of nine rows rest on assumptions, and the leading row per plot is one of them.

## 1. Model

Dark-corrected signals $S_k$, calibration lines $S_k = \alpha_k + \beta_k L_k$, $S'_k = S_k - \alpha_k$. Reference route: $F = (S'_\text{in} - \rho S'_\text{out})/(\beta_\text{in} - \rho\,\beta_\text{out})$, with $\rho$ the per-pixel ratio of the reference signals. Irradiance route: $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with one band depth $d$ for the frame. A path term for an error of the flight height multiplies or adds as in Week 1.8.

## 2. Data and calibration

Three calibration levels of 20 frames per camera and 10 dark frames; one flight of 6 frames with 10 reference frames, one flight of 6 frames with known irradiance; frames of 64 by 80 pixels, hence 20 plots.

*Noise.* Gain 0.500 ± 0.001 DN per electron and read noise 4.0 DN for both cameras; the model predicts the temporal variance of the flight frames to within 1.1 %.

*Calibration.* Joint posterior of $(\alpha_\text{in}, \beta_\text{in}, \alpha_\text{out}, \beta_\text{out})$; priors $\mathcal N(0, 5^2)$ DN on the offsets and 10 % on the gains; an **assumed** level-to-level error of the reference of 0.2 %, shared by the cameras; the spectrometer's scale of 2 % (manifest) as a separate term.

| | $\alpha_\text{in}$ | $\beta_\text{in}$ | $\alpha_\text{out}$ | $\beta_\text{out}$ |
|---|---|---|---|---|
| mean | $-1.1$ DN | 298.8 | $+1.1$ DN | 288.8 |
| sd from the line | 3.7 DN | 0.116 % | 3.5 DN | 0.116 % |
| sd with the scale | 3.7 DN | 2.00 % | 3.5 DN | 2.00 % |

Correlation of offset and gain from the line: $-0.12$ in both cameras ($-0.93$ and $-0.94$ without the assumed level-to-level term). The offsets are mostly prior: the prior standard deviation is 1.36 and 1.41 times the posterior one. Correlation of the two gains: 0.999996. In modes: common 2.00 %, differential 0.0056 %. The attenuation of the gains by the noisy regressor is 0.003 % and is neglected.

*Reference.* Surface of degree 6 (28 coefficients for 5120 pixels), chosen by a nested test. The ratio runs from 0.387 to 0.414 over the field. Its uncertainty per pixel falls from 0.178 % (raw) to 0.011 % (median of the fit; 0.050 % in the corners). Against the stand-in's truth the fitted map deviates by 0.017 % (rms) and at most 0.093 %, within the 0.147 % that 10 % of $F$ allows.

## 3. Effects

| Effect | Evaluation | Size | Band | Pixel | Frame | Flight |
|---|---|---|---|---|---|---|
| frame noise | A | photon transfer | independent | independent | independent | independent |
| calibration line | A, part assumed | 0.116 % per gain | structured | common | common | common |
| spectrometer scale | B | 2 % | common | common | common | common |
| reference ratio map | A | 0.011 % of $\rho$ | differential | structured | common | independent |
| flat-field residual | assumed | 0.079 % | independent | independent | common | common |
| session differential | assumed | 0.212 % | differential | common | common | structured |
| time since reference | assumed | ± 0.086 %, rectangular | differential | common | structured | independent |
| band depth from a model | assumed | 1 % of $d$ | differential | common | common | structured |
| path height | assumed | 5 m | differential | common | common | independent |

The session term is $\tau\sqrt2$ with $\tau = 0.15\,\%$ and one session. The time term is one minute at the 0.086 % per minute measured on the panel series. The flat-field figure is what the exposure series would give. None of the five assumed rows is realised in the stand-in's flight frames.

## 4. Propagation

Law of propagation with a finite-difference Jacobian for the scalar influence quantities and analytic handling of the per-pixel terms; covariance of the plot means in full. Monte Carlo with 4000 draws through the same functions. Over both routes and both budgets the ratio of Monte Carlo to first-order standard uncertainty is between 1.000 and 1.001 per pixel (median) and between 0.98 and 1.02 per plot, against a Monte Carlo error of 1.1 %. The largest shift of the mean, $+0.017$ on the irradiance route, equals its standard error of 0.017; the second-order term of the band depth predicts $-0.007$. First order suffices. For one plot, `punpy` reproduces the radiance part of the budget, with the offsets' uncertainty left out on both sides: 0.2271 for the plot mean by the library and 0.2271 from scratch.

## 5. Budget (full)

| Effect | Reference, pixel | Reference, plot | Irradiance, pixel | Irradiance, plot |
|---|---|---|---|---|
| frame noise | 0.247 (80.8 %) | 0.015 (7.6 %) | 0.261 (5.8 %) | 0.016 |
| flat-field residual | 0.107 (15.3 %) | 0.0067 (1.4 %) | 0.115 (1.1 %) | 0.0072 |
| time since reference | 0.048 (3.0 %) | 0.047 (71.8 %) | — | — |
| spectrometer scale | 0.022 (0.7 %) | 0.021 (16.1 %) | 0.022 | 0.021 |
| reference ratio map | 0.010 (0.2 %) | 0.0082 (2.2 %) | — | — |
| band depth from a model | — | — | 1.023 (88.7 %) | 1.023 (95.3 %) |
| session differential | 0.0026 | 0.0025 (0.2 %) | 0.220 (4.1 %) | 0.220 (4.4 %) |
| path height | 0.0036 | 0.0034 (0.4 %) | 0.045 | 0.044 |
| calibration line | 0.0029 | 0.0028 (0.3 %) | 0.012 | 0.012 |
| **total** | **0.275** | **0.056** | **1.086** | **1.048** |

Shares are of the variance; shares under 0.2 % are not printed. Averaging over the 256 pixels of a plot divides the rows that are independent between pixels by 16 and leaves the rest: the ranking turns over. The exercised budgets, without the assumed rows, are 0.249 and 0.0275 (reference) and 0.262 and 0.0267 (irradiance). Over four flights the plot mean has 0.034 on the reference route and 1.047 on the irradiance route, where the leading rows do not average. The reference turns a differential calibration error from 0.220 into 0.0026.

## 6. Validation

| Test | Budget | Pixel coverage | sd of $z$ | Plots covered | $\chi^2$ on 20 | $p$ |
|---|---|---|---|---|---|---|
| truth, reference route | exercised | 95.2 % | 0.99 | 20 | 21.3 | 0.38 |
| truth, irradiance route | exercised | 95.4 % | 0.98 | 20 | 21.4 | 0.37 |
| null test, degree 6 | exercised | 95.3 % | 0.99 | 20 | 23.5 | 0.26 |
| null test, degree 4 | exercised | 94.2 % | 1.02 | 13 | 63.0 | $2 \times 10^{-6}$ |
| truth, reference route | full | 97.1 % | 0.90 | 20 | 18.3 | 0.57 |
| truth, irradiance route | full | 100 % | 0.24 | 20 | 17.7 | 0.61 |

*A failure and its repair.* With the 5 reference frames of the null test, the degree rule of Week 1.7 accepted degree 4 (reduced chi-square 1.046). Per pixel nothing showed; per plot the test failed. The two surfaces differ by 0.062 % of $\rho$ per pixel (rms), a quarter of the per-pixel noise of 0.25 %; averaged over a plot they still differ by 0.030 %, twice the per-plot noise of 0.016 %. A nested test (drop of chi-square 306 against a threshold of 34.5) selects degree 6.

*What the tests do not see.* The full budget passes the plot-level $\chi^2$ although its $z$ has a standard deviation of 0.90 and 0.24: a common term cannot be tested on one realisation. The null test is blind to every error proportional to $F$.

*A missing effect.* The irradiance route on the reference flight, with the manifest's single depth of 0.400, is low by 4.0 on average against the truth and covers 5 % of the pixels and no plot, while stating 0.069 per plot. The band depth varies by 6 % over the field (filter shift with angle, Week 1.7), and no row of that route's table contains it.

## 7. Limitations and sensitivity

The leading row per plot is assumed. With the reference seen every 20 s instead of every minute, $u(F)$ per plot is 0.033 and the spectrometer scale leads; at three minutes it is 0.145 (13 % of $F$) and the time term carries 96 % of the variance. Not propagated: non-linearity, the target's spectral slopes, leakage, shade, registration. No test here has checked the size of any common row.
