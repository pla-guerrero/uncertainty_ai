# Problem zero — Week 2.3

Thirty minutes, before you read the notes.

The error of the retrieved fluorescence depends on about ten uncertain inputs: two calibration errors, the filter's centre wavelength, the angle of incidence on the filter, the time since the band depth was determined, the flight height, the shaded fraction, the reflectance, and noise. You have the budget of Week 1.1: sensitivities at the nominal point times standard uncertainties.

1. The centre of the in-band filter moves with the angle of incidence $\theta$ as $\lambda_0(1 - \theta^2/2n_\text{eff}^2)$. For a pixel whose $\theta$ lies anywhere between $-0.5°$ and $+0.5°$, what does the budget of Week 1.1 give as the contribution of $\theta$? Is that the right answer? If not, compute a better one, given that the error of $F$ is $-0.27$ at $\pm 0.5°$.
2. The retrieval is exact for every reflectance $r$ when no other error is present, so the sensitivity to $r$ at the nominal point is zero. Does the uncertainty of $F$ depend on $r$? Propose a number that says how much $r$ matters.
3. You can reduce the uncertainty of one input to zero and want to choose the input. Define, in words or as a formula, the quantity you would rank the inputs by. Then you want to drop inputs from the analysis to save work. Is the same quantity the right criterion?
4. Suppose one run of the model cost five minutes, and you could afford three hundred runs. How would you get at the quantities of question 3?
5. The calibration report gives 2 % for each radiance, and you know the two errors are nearly equal. A colleague samples them independently in a Monte Carlo propagation. What happens to the result? And with the two errors correlated: can "the share of the in-band radiance in the variance of $F$" be defined at all?

Write your attempt at the top of `attempt.md`. Then read the notes.
