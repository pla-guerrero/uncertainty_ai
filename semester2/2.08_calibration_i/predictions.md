# Predictions — Week 2.8

Commit your numbers before opening the lab. Scene (teaching model): 30 % of the pixels are shaded; a naive Bayes classifier sees two log radiances with a within-class correlation of 0.9; its true calibration error $\mathbb E\lvert\mu(P) - P\rvert$ is 0.069. Regressor: trained on a simulation with a retrieval noise of 0.30 at the default scene, used in a field with an extra 0.3 % differential gain error.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | ECE of the classifier on 2000 test pixels with 15 equal-width bins, and ECE of the *true posterior* on the same pixels and bins | | |
| 2 | ECE of the true posterior on those 2000 pixels with 100 bins | | |
| 3 | Overconfident forecaster with exact parameters: mean ECE with one bin, and with 50 equal-width bins on 300 pixels | | |
| 4 | Calibrated forecaster, 15 equal-mass bins: mean ECE with 1000 pixels, and the factor by which it falls with 10 000 | | |
| 5 | Fitted temperature in the scene with 30 % shade, and in a scene with 50 % shade | | |
| 6 | Scene with 30 % shade: fraction of the mean distance to the true posterior left after temperature scaling; does the mean forecast move towards the base rate or away from it | | |
| 7 | Isotonic map fitted on 2000 pixels: its ECE on those pixels, and the share of new pixels given a probability of exactly 0 or 1 | | |
| 8 | Temperature, Platt, isotonic: which is closest to the true posterior and which is furthest, with 100 calibration pixels and with 10 000 | | |
| 9 | Field: coverage of the nominal 90 % interval as trained; the fitted scale factor; spread over RMSE in the darkest and in the brightest tenth after scaling | | |
| 10 | Fraction of outcomes outside an ensemble of 19 bootstrapped mean predictions; the same after each member adds its predicted noise; and after that noise is scaled | | |
