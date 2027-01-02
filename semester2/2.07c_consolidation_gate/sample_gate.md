# Written gate — sample paper

60 minutes, closed-book, 50 points. Paper 1 of the rotation: Weeks 1.9, 1.12, 1.13, 2.2, 2.3, 2.4 and 2.6. Write into `gate_attempt.md` and commit before opening `solutions/`.

All numbers are invented for this paper. Scene for Question 6: $E_\text{out} = 1100$, $d = 0.45$, $r = 0.35$, $F = 1.8$. Then $L_\text{in} = 56.95$ and $L_\text{out} = 124.35$.

---

**1. (8 points)** A camera is calibrated at three radiances, $L = 50, 110, 170$, with the line $S = \alpha' + \beta(L - 110) + \varepsilon$ and independent noise of known standard deviation 48 DN. The prior of $\alpha'$ is flat; earlier sessions give $\beta \sim \mathcal N(310, 0.4^2)$ DN per unit of radiance. Least squares on the three levels gives a slope of 311.5. 
(a) Compute the posterior mean and standard deviation of $\beta$. 
(b) Compute the predictive standard deviation of a new signal at $L = 200$, and name its three parts. 
(c) Suppose the least-squares slope had been 313.0. What would the posterior standard deviation of $\beta$ be? How surprising is this slope under the model, and what follows?

**2. (8 points)** A plot is stressed if $F < 1.2$. The posterior is $F \sim \mathcal N(1.4, 0.5^2)$. Irrigating a healthy plot costs 1; not irrigating a stressed plot costs 4; the right action costs nothing. 
(a) Which action has the smaller expected loss? Give both losses, and the probability of stress at which the action changes. 
(b) A second flight costs 0.7, in the same unit. Is it worth flying? Would your answer be settled if it cost 0.3? 
(c) Separately, one number must be reported for $F$. An overestimate costs three times as much as an underestimate of the same size, and both costs are proportional to the size. Which number do you report?

**3. (7 points)** 
(a) An event has probability $P = 0.002$. Compute the relative standard error of a plain Monte Carlo estimate from 20 000 independent draws, and the number of draws for 5 %. 
(b) Four chains of 1500 draws each have an integrated autocorrelation time of 30 draws. The posterior standard deviation of $F$ is 0.60. Compute the Monte Carlo standard error of the posterior mean, and the total number of draws for a standard error of 0.01. 
(c) Show in at most three lines that the Metropolis–Hastings acceptance probability gives detailed balance for moves $x \ne x'$. 
(d) The chains have $\hat R = 1.00$. Name one failure that this does not exclude.

**4. (8 points)** The error of a pixel of a fluorescence map has three independent parts, as standard uncertainties: independent noise 0.45; a spatially structured part 0.20; a part common to the whole mosaic 0.04. In a plot of $30 \times 30$ pixels the mean correlation of the structured part over all pairs of pixels (a pixel with itself included) is 0.090. 
(a) Compute the standard uncertainty of the plot mean, and the figure obtained by dividing the uncertainty of a pixel by $\sqrt N$. 
(b) Which reduces the uncertainty more: a plot of $60 \times 60$ pixels, where the mean correlation is 0.025, or a calibration that halves the common part? What is the limit for ever larger plots? 
(c) Two $30 \times 30$ plots in the same mosaic lie much farther apart than the range of the structured part. Compute the standard uncertainty of their difference. 
(d) Why does the variogram of the mosaic not show the common part?

**5. (7 points)** The error of a retrieval is modelled as $Y = 0.24\,Z_1 + 0.10\,Z_2 + 0.16\,Z_2Z_3$ with independent standard normal inputs: calibration $Z_1$, shade $Z_2$, reflectance $Z_3$. 
(a) Compute the variance of $Y$ and the first-order and total indices of the three inputs. 
(b) A colleague sees $S_3 = 0$ and sets $Z_3$ to its mean in the budget. Compute the standard uncertainty he reports and the true one. 
(c) Two proposals: measure the reflectance of every plot exactly, or halve the calibration term. By how much does each reduce the variance that is left, averaged over plots?

**6. (12 points)** The measurement is $\mathbf y = \mathbf f(\mathbf x, \mathbf b) + \boldsymbol\epsilon$. The retrieval is $\hat{\mathbf x} = \mathbf x_a + G[\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b})]$. 
(a) Derive the decomposition of $\hat{\mathbf x} - \mathbf x$ into smoothing, measurement and model-parameter error. State the assumption on $\mathbf f$. 
(b) Two-band camera, flat prior on the reflectance, prior $F \sim \mathcal N(1.2, 0.8^2)$. One pixel-frame measures $F$ with noise of standard deviation 0.40. Compute the averaging kernel, the posterior standard deviation, and for the scene above the smoothing error and the standard deviation of the measurement error. 
(c) The band depth used has a standard uncertainty of 0.3 % of its value, and it is not in the posterior. Compute its contribution to $F$ for one pixel-frame and for sixteen averaged pixel-frames. Can the misfit between the two measured radiances and the model reveal a wrong band depth? 
(d) You have sixteen pixel-frames and can afford either 64 instead of 16, or a non-fluorescent reference that gives the band depth at the sensor to 0.1 %. Choose, with the total uncertainty of each, and name one condition on which your choice depends.
