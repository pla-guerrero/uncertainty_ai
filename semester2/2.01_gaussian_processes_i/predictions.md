# Predictions — Week 2.1

Commit your numbers before opening the lab. Band depth against angle of incidence: 12 angles between 0.2° and 3.8°, deviations between 0 and $-6\,\%$, noise 0.15 %. Panel example: exponential kernel with $s = 0.30\,\%$, $\ell = 30$ min, noise 0.05 % (assumed values).

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Same variance and length-scale: ratio of the mean squared increments over $h = 0.1\,\ell$, exponential kernel against squared exponential | | |
| 2 | Panel read at 0 and 20 min: standard deviation at 10 min, and at 40 min. Is 0.147 % met? | | |
| 3 | Squared exponential, $s = 4$: fraction of the grid where the truth is inside the 95 % band for $\ell = 0.1°$, 1.5°, 10° | | |
| 4 | Bumps of width 1.06: largest spacing (of 2.0, 1.0, 0.5, 0.25) at which their kernel matches the squared exponential to $10^{-4}$ | | |
| 5 | Length-scale and noise fitted by marginal likelihood from the 12 angles; value of $\mathbf y^\top K_y^{-1}\mathbf y$ there | | |
| 6 | Coverage of the 95 % interval with fitted hyperparameters: 6, 12 and 48 points on 2.25 length-scales | | |
| 7 | Ordinary kriging far from six readings that average $+0.87$: prediction and standard deviation (simple kriging: $0 \pm 0.30$) | | |
| 8 | 2000 points in time: ratio of the run times, Cholesky against filter and smoother | | |
| 9 | Emulator of $d(\theta_s, \theta)$: runs needed (10, 20, 40 or 80) for a largest error below 0.147 %, squared exponential and Matérn 5/2; coverage of the squared exponential's 95 % interval with 20 runs | | |
| 10 | Own data or stand-in, in-band camera: largest error of the vignetting model $(1, r^2, r^4)$ alone, and the gain in log marginal likelihood from adding the GP | | |
