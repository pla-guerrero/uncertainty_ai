# Predictions — Week 5.6

Commit your numbers before opening the lab. Mission of Part B: fly along a line 0.2 m outside a keep-out circle of radius 1 m, with wind pushing towards the circle; 300 flights per controller.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | MPPI in one dimension, $S = \tfrac12(v - 2)^2$, $\lambda = 1$: the plan; and the result of one update from $\hat U = 1.5$ without the cross term | | |
| 2 | Violation rate of a 1 % Gaussian margin if the error is a shifted exponential | | |
| 3 | Velocity control towards a wall, filter with $\gamma T = 1.5$: lowest $x$ from $x = 1$ | | |
| 4 | A margin that covers 90 % of the *steps*: share of whole flights covered (shared and correlated errors, 70 steps) | | |
| 5 | Calm air, planner alone: smallest clearance; is the filter still active when added? | | |
| 6 | Wind, planner alone: share of flights entering the circle; with a filter that ignores wind | | |
| 7 | The same after adding the learned mean residual | | |
| 8 | Gaussian margin, nominal 5 % per step: empirical share of steps, and share of flights with at least one exceedance | | |
| 9 | Conformal margin from the flights without margin, nominal 10 % per flight: empirical rate once installed | | |
| 10 | No entry in 300 flights: upper end of the 95 % interval | | |
