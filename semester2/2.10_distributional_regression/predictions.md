# Predictions — Week 2.10

Commit your numbers before opening the lab. Synthetic field of $64 \times 64$ cells; true fluorescence with mean 1.14 and standard deviation 0.45; camera noise of the retrieval between 0.17 and 0.66 per cell (median 0.34). All intervals are central 90 % intervals. "Random split": cells held out at random. "Blocked split": blocks of $16 \times 16$ cells held out.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Five retrievals $0.8, 1.1, 1.3, 1.6, 2.7$: the minimiser of the mean pinball loss for $\tau = 0.7$, and for $\tau = 0.8$ | | |
| 2 | Retrieval with the reference's band depth for every cell, interval from camera noise alone: coverage | | |
| 3 | Linear quantile regression with 7 coefficients fitted to 300 cells at $\tau = 0.05$: number of residuals that are exactly zero, and share that are negative | | |
| 4 | One residual standard deviation for all cells against quantile regression, random split: coverage of each in the quietest and in the noisiest third of the cells | | |
| 5 | Gaussian likelihood, mean model without the field-angle term, strip edge: share of misses above the interval and below it (nominal 0.05 each) | | |
| 6 | Boosting a Gaussian with the ordinary gradient, target in a unit ten times smaller: error of the mean after 80 stages, against 0.22 for the natural gradient and 0.44 for a constant | | |
| 7 | Random split: interval score of the best learned method, against 1.45 for the physical retrieval with each cell's true depth. Which of the five methods is it | | |
| 8 | Blocked split: coverage of that same method, and which method is now best | | |
| 9 | Blocked split: by how much do the interval widths change, and what is the coverage in the worst of the sixteen blocks | | |
| 10 | Area of applicability, blocked split: share of all cells outside it, and coverage of the methods inside it | | |
