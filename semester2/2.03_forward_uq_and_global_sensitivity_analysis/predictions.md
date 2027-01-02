# Predictions — Week 2.3

Commit your numbers before opening the lab. Questions 3 to 10 concern the error of the retrieved fluorescence of the default scene ($F = 1.5$) with ten independent inputs: common calibration error 2 %; differential calibration error 0.15 %; filter centre known to 2 pm; angle of incidence uniform within $\pm 0.5°$; time since the band depth was determined uniform within $\pm 1$ min; height error 5 m; shaded fraction uniform from 0 to 0.2; reflectance uniform from 0.2 to 0.6; noise 0.05 % in each band.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Ishigami function $\sin x_1 + 7\sin^2x_2 + 0.1\,x_3^4\sin x_1$: first-order and total index of $x_3$ | | |
| 2 | An input with no effect at all, $N = 1024$: scatter of its estimated first-order index with the estimator of Saltelli et al., and with the product form | | |
| 3 | Angle of incidence: its share in the linearised budget, and its first-order Sobol index | | |
| 4 | Fraction of the variance of the error of $F$ that the linearised budget at the input means accounts for | | |
| 5 | Reflectance: first-order and total index; standard deviation of the error of $F$ for a plot with $r = 0.2$ and for one with $r = 0.6$ | | |
| 6 | Mean error of $F$, and its two parts: from shade and from the angle of incidence | | |
| 7 | Training runs (32, 64, 128 or 256) from which a Gaussian-process emulator reproduces every total index to within 0.01 | | |
| 8 | Slope of $\log$ error against $\log N$ for the mean error: plain Monte Carlo, and scrambled Sobol' points | | |
| 9 | Calibration errors given per radiance (2 % each, nearly equal): full first-order index, total index and Shapley effect of the in-band radiance error; standard deviation of the error of $F$ if the two are sampled independently | | |
| 10 | Own data or stand-in: rank of the differential calibration term among the nine budget terms once its uncertainty is estimated from the calibration levels, and the term that leads | | |
