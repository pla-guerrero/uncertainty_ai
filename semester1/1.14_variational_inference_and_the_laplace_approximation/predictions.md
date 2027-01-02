# Predictions — Week 1.14

Commit your numbers before opening the lab. Two targets. The calibration line of Week 1.9: posterior standard deviations 35.1 DN (offset) and 0.332 (gain), correlation $-0.912$. Eight simulated calibration sessions with the hierarchical model of Week 1.10 and a half-normal prior of scale 0.5 % on the between-session standard deviation $\tau$: the exact posterior of $\tau$ has mean 0.22 %, standard deviation 0.11 % and 95 % quantile 0.43 %.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Mean-field on the calibration line: its standard deviation of the gain over the true one, and the number of sweeps from an error of two standard deviations to 1 % of one | | |
| 2 | Uncertainty of a radiance near 100 from the calibration: exact 0.047 %. With the mean-field approximation: larger or smaller, and the value | | |
| 3 | Laplace approximation in $\tau$: percentage of its mass at $\tau < 0$, and its 95 % quantile of $\tau$ | | |
| 4 | Laplace evidence over exact evidence, in $\tau$ and in $\log\tau$ | | |
| 5 | Normal fitted to $\log\tau$ by maximising the ELBO: gap to the log evidence in nats; the same with two more shape parameters | | |
| 6 | Three normals for $\log\tau$ (Laplace, variational, moment-matched): order their widths. Which gives the worst 95 % quantile of $\tau$, and its value | | |
| 7 | Variance of the score-function estimate of $\partial\mathcal L/\partial m$ over that of the reparametrisation estimate, at the start of the optimisation | | |
| 8 | All ten unknowns: mean-field standard deviation over the exact one for $\tau$, for $\mu$ and for the $\theta_j$ (average); for $\tau$ with a full covariance matrix | | |
| 9 | Laplace on the joint density of all ten unknowns (non-centred): $\tau$ at the mode, and Laplace evidence over exact evidence | | |
| 10 | Own data or stand-in: mean-field standard deviation of $\mu$ over the exact one, in the model's coordinates and non-centred, with all exposures and with the two shortest | | |
