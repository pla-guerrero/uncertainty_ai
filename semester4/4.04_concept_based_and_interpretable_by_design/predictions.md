# Predictions — Week 4.4

Commit your numbers before opening the lab. A small CNN classifies synthetic tiles as row crop or meadow. In training, 20 % of the row crops and 80 % of the meadows are dry. Concept sets have 100 tiles.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Switching on `dry` in the scene: sign of the change of the row-crop logit | | |
| 2 | TCAV score of `dry` with a classifier normal, and with the mean displacement | | |
| 3 | Random tiles as the "concept", 20 runs, $t$-test at 5 %: fraction declared significant | | |
| 4 | The same with 5 and with 50 runs | | |
| 5 | Rank test with the score as statistic: smallest p-value that any concept can reach | | |
| 6 | Closed form, $\beta = \gamma = 1$, $\lambda = 10$: $R^2$ of the concept, and of the label (ceiling 0.5) | | |
| 7 | Incomplete world: leakage increment of the staged model, and of the joint model with $\lambda = 1$ | | |
| 8 | Incomplete world, all five concepts corrected: label RMSE of the independent model (0.90 before) and of the joint model with $\lambda = 0.1$ (0.87 before) | | |
| 9 | Control world, NDVI alone corrected naively: does the error of the independent model fall or rise | | |
| 10 | FLD, radiance errors 0.5 % with correlation 0.95: $u(F)$ before and after correcting $L_\text{in}$ alone | | |
