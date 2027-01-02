# Predictions — Week 3.7

Commit your numbers before opening the lab. The teaching scene: fluorescence predicted from a vegetation index, the illumination and the (irrelevant) temperature of the camera housing; 3000 training plots in region A; nominal coverage 90 %. Shifts at their largest grade: vegetation index or housing temperature by $+4$ standard deviations, labels tilted by $\mathrm e^{4y}$, yield lowered by 30 %.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Two normal classes at $\pm1$, $c = 0.1$: share of cases rejected, and mean cost | | |
| 2 | The same rule with logits twice too large: mean cost | | |
| 3 | Coverage under the covariate shift: one network (mean and range over ten), ensemble of five | | |
| 4 | Coverage under the concept shift: one network, ensemble | | |
| 5 | AUROC of the distance score for the nuisance shift, and for the concept shift | | |
| 6 | Mixture with the concept shift: cost paid by Chow's rule over the cost it believes it pays | | |
| 7 | False alarms per flight without shift: KS test every 100 arrivals at 5 %, and the martingale | | |
| 8 | The martingale on a stream with the same distribution but neighbours correlated at 0.9: false alarms | | |
| 9 | Snow, a class never seen: AUROC of the maximum softmax probability for five networks | | |
| 10 | Own data or stand-in: coverage of a learned retrieval on held-out blocks of its flight, on the other flight, and there after correction with the panel | | |
