# Predictions — Week 3.4

Commit your numbers before opening the lab. One hidden layer, NTK parametrisation, prior $\mathcal N(0, I)$ on all weights, scales $s_w = 3$, $s_b = 1$, $s_v = 2$. Data: 20 points in $[-1, -0.3]$ and $[0.4, 1]$, $y = \sin 3x$ plus noise of 0.2. Under the prior the output has a standard deviation of about 1.7 at the training inputs.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | 50 erf units (150 weights) at the MAP: effective number of parameters, and number of weight-space directions that keep their prior variance to 0.1 % | | |
| 2 | Linearised (GLM) standard deviation of $f$: averaged over the training inputs, and in the middle of the gap | | |
| 3 | The same posterior sampled through the network: standard deviation of $f$ at the training inputs | | |
| 4 | Rms difference between predictive mean and data: 0.156 for the MAP. For the sampled predictive? | | |
| 5 | Draws shrunk sixteen-fold towards the MAP: does the sampled mean fit again, and what is the sampled standard deviation at $x = 2$ (linearised: 0.69)? | | |
| 6 | ReLU network with three hidden units: does the prior covariance of the output equal the infinite-width kernel? Excess kurtosis of the output with four units | | |
| 7 | Relative error of the empirical tangent kernel of one ReLU network at width 16 and at width 4096, and the exponent of the decay | | |
| 8 | Wide erf networks trained with a pull towards their initial weights: squared distance moved by the weights at width 64 and at 4096; relative error of the linearised prediction at both | | |
| 9 | Fifty such networks of width 1024: spread among the members at the training inputs (NTK-GP posterior: 0.125) and in the gap (1.08) | | |
| 10 | Part B, two hidden layers in the standard parametrisation with prior variance 1: sampled standard deviation of $f$ at the training inputs (linearised: 0.09) | | |
