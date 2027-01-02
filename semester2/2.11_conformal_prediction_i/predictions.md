# Predictions — Week 2.11

Commit your numbers before opening the lab. Level $\alpha = 0.10$ throughout. The regression predicts the true fluorescence of a 16-pixel patch from its two measured band radiances (a teaching population generated in the lab); bright patches are two to three times noisier than dark ones.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | 20 calibration scores: coverage with the conformal rank, and with `np.quantile(scores, 0.9)` | | |
| 2 | 19 calibration scores, test score 1.5 times larger than it should be: coverage | | |
| 3 | Linear model with 3 parameters fitted on 10 points, $\hat q$ taken from the same 10 residuals: coverage on new points | | |
| 4 | Standard deviation, over calibration sets, of the coverage of one calibration: $n = 100$ and $n = 1000$ | | |
| 5 | $n = 1000$, each calibration checked on 2000 test points: how often does the exact 95 % binomial interval exclude 0.90 | | |
| 6 | $n = 1000$: the rank $k'$ that gives coverage of at least 0.90 for 95 % of calibration sets (the plain rank is 901), and the extra width in percent | | |
| 7 | Constant-width interval: coverage in the darkest and in the brightest fifth of the patches | | |
| 8 | Shot-and-read-noise budget as normaliser: coverage of $\hat\mu \pm 1.645\,u_F$ without calibration, and the conformal coverage factor $\hat q$ | | |
| 9 | Three classes, classifier accuracy 86 %: mean set size of LAC and of APS; coverage of each on ambiguous patches (top probability below 0.8) | | |
| 10 | MAPIE's default APS at a nominal 90 %: actual coverage. Own data or stand-in: coverage when calibrating on the left half of the image and testing on the right | | |
