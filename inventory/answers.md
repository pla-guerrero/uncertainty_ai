# Concept inventory: answers

Mark after committing your attempt. Brier score = mean of (confidence − correct)², where correct is 1 or 0. A score of 0.25 is what "always 50 % confident" earns; lower is better.

| # | Answer | Why | Taught in |
|---|---|---|---|
| 1 | B | The parameter is fixed; the interval is random. The 95 % belongs to the procedure. | 1.3 |
| 2 | C | Averaging reduces only what varies between readings. A common error survives any number of repeats. | 1.1 |
| 3 | C | A common multiplicative factor divides out of a ratio; in the propagation law the covariance term removes it. | 1.1 |
| 4 | C | The types classify the method of evaluation. A systematic effect can be evaluated by either. | 1.1 |
| 5 | B | A p-value is computed assuming the null; it is not a probability of the null. | 1.4 |
| 6 | B | Irreducible by more data of the same kind is the working definition of aleatoric, relative to the chosen inputs. | 1.1, 3.1 |
| 7 | B | Softmax normalises logits; far from the data it extrapolates and is typically overconfident. | 3.1, 3.7 |
| 8 | B | Dividing logits by a positive scalar keeps the argmax. | 2.8 |
| 9 | B | The guarantee is marginal. Conditional coverage for every $x$ is impossible without assumptions. | 2.11, 2.12 |
| 10 | B | Distribution-free is not assumption-free: exchangeability is required. | 2.12, 2.13 |
| 11 | B | Var(mean) = σ²[(1−ρ)/n + ρ], which tends to ρσ². | 2.2 |
| 12 | B | The posterior concentrates on the closest model in KL divergence, with no warning. | 1.9, 2.7 |
| 13 | B | Propriety is the incentive to be honest. | 1.11 |
| 14 | C | Calibration and sharpness are different properties. | 1.11, 2.8 |
| 15 | C | Agreement is not evidence; members share architecture, data and inductive bias. | 3.5, 3.8 |
| 16 | B | The variance is a function of a tuning parameter; its link to a posterior is approximate and contested. | 3.3 |
| 17 | B | The posterior covariance formula contains only kernel evaluations at input locations. | 2.1 |
| 18 | C | Extremes are not smooth functionals, and resampling single points destroys dependence. | 1.3 |
| 19 | C | The law is a first-order Taylor expansion. Correlation is handled exactly; curvature is not. | 1.1 |
| 20 | B | More trials sharpen the numerical answer. The measurement is as uncertain as before. | 1.1 |
| 21 | B | An attribution of the model's output, not a causal statement about the world. | 4.1, 4.8 |
| 22 | B | This is the model-randomisation sanity check. | 4.3 |
| 23 | B | Total minus first-order is the share of variance due to interactions involving the input. | 2.3 |
| 24 | B | The covariance recursion does not contain the measurements. | 2.5 |
| 25 | B | Attenuation (regression dilution) from noise in the regressor. | 2.14, 3.2 |
| 26 | B | A stated confidence means something only through its empirical frequency. | 2.8, 4.10 |
| 27 | C | Prediction interval = uncertainty of the mean plus the noise of the new observation. | 1.3 |
| 28 | B | Noise grows as the square root of the signal. | 1.5 |
| 29 | C | 100 × 0.05. | 1.4 |
| 30 | B | Disagreement measures variance between members, not their common bias. | 3.8 |
