# Concept inventory

Thirty questions that target common misconceptions across the whole programme. Take it in Week 0, closed-book, in about 40 minutes, and again at the end of each semester. You are not expected to know most of the later ones yet; the point is to measure the change.

For each question, write your answer **and your confidence that it is right (0.5 to 1.0)** in `inventory/attempt_<date>.md`. Then mark against `inventory/answers.md` and compute your Brier score.

---

**1.** A 95 % confidence interval for a fixed parameter was computed as [2.1, 3.4]. Which statement is correct?
- A. The parameter lies in [2.1, 3.4] with probability 0.95.
- B. The procedure that produced the interval covers the true value in 95 % of repetitions.
- C. 95 % of the data lie in [2.1, 3.4].
- D. A repeat experiment would give an estimate in [2.1, 3.4] with probability 0.95.

**2.** The mean of $n$ independent repeated readings has standard uncertainty $s/\sqrt{n}$. What does this number not contain?
- A. The scatter of the individual readings.
- B. The effect of the number of readings.
- C. Any error that is the same in every reading.
- D. The sample standard deviation.

**3.** Two radiances are measured by instruments calibrated against the same reference, so both carry the same unknown multiplicative error. In their ratio, that error
- A. doubles.
- B. adds in quadrature.
- C. cancels to first order.
- D. is unaffected.

**4.** In the GUM, "Type A" and "Type B" distinguish
- A. random from systematic errors.
- B. large from small contributions.
- C. how an uncertainty component was evaluated: statistically from repeats, or by other means.
- D. Gaussian from non-Gaussian distributions.

**5.** A test gives $p = 0.03$. This is
- A. the probability that the null hypothesis is true.
- B. the probability of data at least this extreme if the null hypothesis is true.
- C. the probability that the result will not replicate.
- D. one minus the probability that the alternative is true.

**6.** A classifier's uncertainty on overlapping classes stays the same however much more training data of the same kind is added. This uncertainty is
- A. epistemic.
- B. aleatoric.
- C. a sign of under-fitting.
- D. an artefact of the softmax.

**7.** A network trained on crops and soil outputs softmax probability 0.99 for "wheat" on an image of a car. The correct reading is:
- A. The network is 99 % likely to be right.
- B. The softmax value says nothing reliable about correctness far from the training data.
- C. The network has detected an out-of-distribution input.
- D. The calibration set was too small.

**8.** Temperature scaling of a trained classifier changes
- A. its accuracy and its confidence.
- B. its confidence but not its predicted classes.
- C. its predicted classes but not its confidence.
- D. neither.

**9.** Split conformal prediction at level $1-\alpha$ guarantees, for exchangeable data and any predictive model,
- A. coverage of at least $1-\alpha$ for every input $x$.
- B. coverage of at least $1-\alpha$ on average over calibration and test data.
- C. intervals of minimal width.
- D. coverage of at least $1-\alpha$ only if the model is well specified.

**10.** Conformal intervals are calibrated on pixels from one field and applied to another field with different soil. The coverage guarantee
- A. still holds, because conformal prediction is distribution-free.
- B. can fail, because calibration and test points are no longer exchangeable.
- C. holds if the model is a neural network.
- D. holds with a wider interval automatically.

**11.** The errors of $n$ pixels each have standard deviation $\sigma$ and pairwise correlation $\rho > 0$. As $n \to \infty$, the standard deviation of their mean tends to
- A. zero, as $\sigma/\sqrt{n}$.
- B. $\sigma\sqrt{\rho}$.
- C. $\sigma$.
- D. $\sigma\rho$.

**12.** A Bayesian posterior is computed with a model that cannot represent the process that generated the data. With more and more data, the posterior
- A. widens, signalling the problem.
- B. concentrates, and its credible intervals may exclude the truth.
- C. converges to the truth.
- D. becomes uniform.

**13.** A scoring rule is "proper" if
- A. it is bounded.
- B. its expected value is optimised by reporting the forecaster's true belief.
- C. it is symmetric in forecast and outcome.
- D. it rewards sharp forecasts.

**14.** A forecaster always predicts the base rate of rain, 30 %. Its expected calibration error is zero. It follows that the forecaster is
- A. accurate.
- B. sharp.
- C. calibrated but uninformative.
- D. overconfident.

**15.** The members of a deep ensemble agree closely on an input far from the training data. This shows that
- A. the prediction is reliable there.
- B. the input is in-distribution.
- C. nothing by itself: ensemble members can agree where none of them has evidence.
- D. the ensemble is too small.

**16.** The predictive variance obtained from Monte Carlo dropout
- A. is the Bayesian posterior variance.
- B. depends on the dropout rate and architecture and is not calibrated by construction.
- C. is zero for a trained network.
- D. measures only aleatoric uncertainty.

**17.** For a Gaussian process with fixed kernel hyperparameters, the posterior variance at a test point depends on
- A. the observed target values only.
- B. the input locations of the observations, not on the observed values.
- C. both equally.
- D. neither.

**18.** The non-parametric bootstrap is least trustworthy for
- A. the mean of independent data.
- B. the median of independent data.
- C. the maximum of a sample, or any statistic of strongly dependent data.
- D. a regression slope with independent residuals.

**19.** The first-order law of propagation of uncertainty becomes unreliable when
- A. there are more than two inputs.
- B. inputs are correlated.
- C. the measurement function is strongly non-linear over the range the inputs plausibly span.
- D. the inputs have different units.

**20.** Increasing the number of Monte Carlo trials in an uncertainty propagation from $10^4$ to $10^6$
- A. reduces the uncertainty of the measurement by a factor of 10.
- B. reduces the numerical error of the computed uncertainty, not the uncertainty itself.
- C. has no effect.
- D. removes the need to know input correlations.

**21.** A feature has a large SHAP value for a model's prediction. This means
- A. changing the feature in the real world would change the outcome.
- B. the model's output, relative to a baseline, is attributed to that feature by the Shapley rule.
- C. the feature is causally relevant.
- D. the feature is uncorrelated with the others.

**22.** A saliency method produces almost the same map after the network's weights are replaced by random ones. This indicates that the method
- A. is robust.
- B. is insensitive to what the model has learned, so its maps do not explain the model.
- C. has found the true salient pixels.
- D. needs a smaller learning rate.

**23.** For an input of a simulator, the total Sobol index exceeds the first-order index by a wide margin. This means the input
- A. is unimportant.
- B. acts mainly through interactions with other inputs.
- C. has a non-Gaussian distribution.
- D. is correlated with the output noise.

**24.** In the linear-Gaussian Kalman filter, the posterior covariance of the state at each step
- A. depends on the measured values.
- B. can be computed before any measurement is taken.
- C. grows without bound.
- D. equals the measurement noise covariance.

**25.** A camera is calibrated by ordinary least squares of its signal on a reference radiance that is itself noisy. The fitted slope is, on average,
- A. unbiased.
- B. biased towards zero.
- C. biased away from zero.
- D. unbiased, but with inflated variance.

**26.** A language model says it is "95 % confident" in each of 100 answers. To know what that means you need
- A. nothing more; it is a probability.
- B. the fraction of those answers that are correct.
- C. the model's parameter count.
- D. the temperature used in sampling.

**27.** Compared with a confidence interval for the mean response at $x$, a prediction interval for a new observation at $x$ is
- A. narrower.
- B. the same.
- C. wider, because it also contains the noise of the new observation.
- D. wider only for small samples.

**28.** For a detector limited by photon shot noise, doubling the collected signal changes the signal-to-noise ratio by a factor of
- A. 2.
- B. $\sqrt{2}$.
- C. 1.
- D. 4.

**29.** One hundred independent tests are run at level 0.05 and every null hypothesis is true. The expected number of rejections is
- A. 0.
- B. 0.05.
- C. 5.
- D. 95.

**30.** All members of an ensemble share a model class that cannot fit the true function. Their disagreement
- A. reveals the model error.
- B. can be small while every member is wrong in the same way.
- C. equals the aleatoric uncertainty.
- D. grows with the size of the model error.
