# Predictions — Week 4.7

Commit your numbers before opening the lab. "Frozen" is an SAE whose decoder is random and never trained, with a trained encoder. EV is explained variance, AUROC the area under the ROC curve (0.5 is chance).

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | $\sigma = b = 1$, one-sided Laplace prior: share of the data for which the MAP code is exactly zero | | |
| 2 | Bias of the MAP for a true code of 3 | | |
| 3 | Free atom lengths: mean length after training (start 1) | | |
| 4 | 64 true features in 32 dimensions, 3 on: share recovered (cosine above 0.9) by L1 and by TopK | | |
| 5 | The same: EV of L1 before and after a least-squares refit | | |
| 6 | The same: EV of the frozen TopK SAE and of three principal components | | |
| 7 | AUROC for a true feature: best trained TopK latent, best raw neuron | | |
| 8 | 256 features with long-tailed frequencies: EV and recovery of BatchTopK | | |
| 9 | Embeddings of a small CNN, 6 active: EV of trained TopK, frozen TopK, six principal components | | |
| 10 | Embeddings: mean AUROC over ten concepts of the best trained latent, best frozen latent, best neuron | | |
