# Predictions — Week 3.2

Commit your numbers before opening the lab. Population of scenes: $r \sim U(0.30, 0.50)$, $F \sim U(0, 3)$; pixel noise 0.5 % of each radiance (0.73 in units of $F$); effects table of Week 1.6 (noise 0.50 %, band-specific calibration 0.15 %, common calibration 2.00 %).

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | A straight line fitted to single noisy pixels: its response to a unit change of $F$ | | |
| 2 | Number of averaged pixels beyond which the exact FLD has the smaller error than that fit | | |
| 3 | A network trained on clean simulations: its Jacobian at the default scene, and $\sum_iJ_ix_i$ | | |
| 4 | A network trained on noisy pixels: its response to $F$ at $F = 1.5$ and at $F = 0$ | | |
| 5 | Calibration part of the budget through the clean network: $u(F)$ with the full covariance, and with its diagonal only | | |
| 6 | Mean of 100 pixels: $u$ with the full covariance, and with the pixels treated as independent | | |
| 7 | Noisy network at $F = 1.5$: ratio of the first-order to the sampled standard deviation | | |
| 8 | Noisy network on single pixels: coverage of 95 % intervals from $\mathbf J\Sigma_\delta\mathbf J^\top$, and from $\mathbf J\Sigma_\delta\boldsymbol\beta$ | | |
| 9 | 15 % planted label errors: precision and recall of confident learning; and of a detector that knows the true densities | | |
| 10 | Own data or stand-in: $u$ of the field-mean $F$, and the effect that supplies most of it | | |
