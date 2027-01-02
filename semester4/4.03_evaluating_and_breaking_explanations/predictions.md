# Predictions — Week 4.3

Commit your numbers before opening the lab. Tiles of $24 \times 24$ pixels; the class is set by an $8 \times 8$ patch (stripes, or uniformly dark); a small CNN and a small ViT; seven attribution methods, seven metrics, 120 tiles.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | CNN, IG with the **zero** baseline: share of the absolute attribution in the dark patch (its area is 11 %) | | |
| 2 | The same with the mean spectrum as baseline | | |
| 3 | Which class do the networks give to an all-zero tile | | |
| 4 | Two networks with local slopes $+1$ and $-1$ built to have the same IG: difference of their SHAP values | | |
| 5 | Mean Kendall $\tau$ between the method rankings of two metrics | | |
| 6 | Which method wins deletion with the zero, the mean and the blurred fill | | |
| 7 | Of 21 pairs of methods, how many differ significantly (Holm) under deletion with the zero fill, CNN | | |
| 8 | Scatter of a mean score between training seeds, as a multiple of its standard error over tiles | | |
| 9 | Signed rank correlation with the original after re-initialising head and last convolution: gradient, guided backpropagation | | |
| 10 | Fooled model: share of points for which SHAP puts the sun elevation (the only feature read) first | | |
