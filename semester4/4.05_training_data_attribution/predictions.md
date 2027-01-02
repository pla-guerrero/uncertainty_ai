# Predictions — Week 4.5

Commit your numbers before opening the lab. Convex model: logistic regression, 300 spectra, 60 bands. Network: 1539 parameters, 300 tiles, three classes, four flights. LDS: 100 random halves, 5 networks each.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Calibration line, top level misread: influence function and exact change of the fitted signal there (DN) | | |
| 2 | Convex model, penalty 1: slope of exact retraining on the influence prediction, one spectrum removed | | |
| 3 | The same after division by $1 - \tilde h_i$ | | |
| 4 | Correlation of the influence function with retraining after 30 gradient steps, and at the optimum | | |
| 5 | The same two numbers for TracIn | | |
| 6 | Ceiling of the LDS from seed noise | | |
| 7 | LDS of TRAK with 1 and with 20 networks; of "same class and same flight" | | |
| 8 | LDS of `dattri` with its default projection dimension 512 on 300 tiles | | |
| 9 | One fixed run: score of the metagradient for 1 tile and for 150 tiles removed; correlation between the metagradients of two runs | | |
| 10 | 10 % wrong labels: precision among the 30 most suspicious tiles, by self-influence and by the final loss | | |
