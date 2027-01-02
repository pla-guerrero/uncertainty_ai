# Predictions — Week 1.12

Commit your numbers before opening the lab. Camera: gain 0.5 DN per electron, read noise 4 DN, full well 65 535 DN, default scene. All costs and the spread of the brightness are illustrative and are stated in the lab.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Posterior $\mathcal N(0.5, 1)$ truncated at zero: the Bayes estimates under quadratic, absolute and pinball (0.9) loss | | |
| 2 | Reporting the mean to a user with the pinball (0.9) loss: how many times the minimal expected loss | | |
| 3 | Empty pixel priced at 0.09, prior $\mathcal N(1.5, 0.5^2)$, noise $0.3\,e^{0.5Z}$: fraction of pixels reported, and RMSE of the reported ones | | |
| 4 | The same rule with a stated noise of half the true one: fraction reported, and their RMSE against the claimed one | | |
| 5 | $u(F)$ of one pixel-frame at 2 ms; exposure at which the default scene saturates the continuum camera | | |
| 6 | Brightness uncertain by 15 % (lognormal), saturation charged as 100 % of $F$: exposure with the smallest expected loss, and its probability of saturation | | |
| 7 | The exposure with the smallest CVaR at 0.9: how much shorter, and what it costs in expected loss | | |
| 8 | Minimax exposure if the brightness is at most 1.5 times the default; and if it has no upper bound | | |
| 9 | Line of 1.5 min, drift $0.087 \pm 0.03$ % per minute, tolerance 0.147 %: $P(\text{bad})$; value of a look with one pixel-frame and with 768 | | |
| 10 | Flight as a Markov decision process, drift not corrected: after how many one-minute lines does the optimal policy return to the reference; and with the mean drift corrected | | |
