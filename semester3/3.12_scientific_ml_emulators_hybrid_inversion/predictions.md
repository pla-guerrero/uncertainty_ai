# Predictions — Week 3.12

Commit your numbers before opening the lab. Eight channels across the oxygen band; state $(r, F, \delta)$ with an assumed prior; noise of 100 averaged pixel-frames; an emulator with four inputs fitted to 20, 30 or 60 runs of a teaching model. With the true forward model the error of $F$ is 0.035.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | 20 runs, inversion that ignores the emulator error: rmse of $F$ and coverage of its 95 % intervals (mean of three designs) | | |
| 2 | The same with the full $S_\text{em}$ in the inversion: rmse and coverage | | |
| 3 | 30 runs: coverage without and with the emulator term | | |
| 4 | Dropping $\log\lvert C\rvert$ with 30 runs: displacement of $F$ in units of its posterior standard deviation | | |
| 5 | Share of inversions that end outside the design box if started from the prior mean | | |
| 6 | Plot mean of 64 pixels: rms error over the value stated for independent pixels | | |
| 7 | Physics-informed fit with four collocation points: largest residual at the points, and anywhere | | |
| 8 | Emulator error of $F$ with 30 runs: black box over structured design (ratio) | | |
| 9 | Network trained on simulations, path of 30 m missing in the simulator: coverage | | |
| 10 | Share of pixels flagged by the residual test at 30 m: with the simulator's own code, and with the 20-run emulator | | |
