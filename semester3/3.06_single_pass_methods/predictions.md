# Predictions — Week 3.6

Commit your numbers before opening the lab. Task: correct a nominal FLD retrieval for a band depth that varies with field angle; 1000 training points, label noise with a median standard deviation of 0.20, rms error of the uncorrected retrieval about 1. Test sets: `id` (as in training), `gap` (field angles never seen, inside the range), `bright` (reflectance above the training range), `shift` (training scenes with a band depth larger by 0.004).

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Likelihood profiled over $\upsilon$ from 0.1 to 50: range in nats for 20 000 single observations, and for 20 000 pairs | | |
| 2 | One input, gradient flow without regulariser, starts at $\upsilon = 0.1$ and 2: epistemic shares at the end | | |
| 3 | The evidential $\mathbb V[\mu]$ at that input for $N = 10$ and 10 000 (noise variance 1), and the Bayesian one | | |
| 4 | Epistemic standard deviation on `id`: evidential, SNGP, ensemble of 5; and the actual rms error of the mean | | |
| 5 | AUROC of the epistemic term, `bright` against `id`, for five evidential networks: smallest and largest | | |
| 6 | Coverage of the 95 % intervals on `shift`, all three methods | | |
| 7 | Slope of log epistemic standard deviation against log $N$ (100 to 3000): evidential, SNGP, ensemble | | |
| 8 | Evidential networks with $\lambda$ from 0 to 0.1: range of the total standard deviation and range of the epistemic share | | |
| 9 | Three normalised residual blocks with bound 0.9: smallest ratio of hidden to input distance (the guarantee is 0.001) | | |
| 10 | Cubic example, $\lambda = 0.01$, four networks, two sides: in how many of the eight cases is the epistemic standard deviation outside the data larger than inside? | | |
