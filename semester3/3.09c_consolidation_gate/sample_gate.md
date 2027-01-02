# Written gate — sample paper

60 minutes, closed-book, 50 points. Paper 1 of the rotation: Weeks 2.8, 2.11, 2.12, 3.1, 3.2, 3.5 and 3.9. Write into `gate_attempt.md` and commit before opening `solutions/`.

All numbers are invented for this paper. Scene for Question 6: $E_\text{out} = 1000$, $d = 0.35$, $r = 0.45$, $F = 1.2$. Then $L_\text{in} = 51.33$ and $L_\text{out} = 144.44$; the reflected part of $L_\text{in}$ is $rE_\text{in}/\pi = 50.13$.

---

**1. (8 points)** A fluorescence model was fitted on other data. On 39 calibration plots, drawn independently from the same population as the plots to be mapped, the absolute difference between its prediction and a reference measurement is recorded. The differences are distinct and come from a continuous distribution. The five largest are 0.47, 0.52, 0.58, 0.66 and 0.81. 
(a) Give the split-conformal interval at $\alpha = 0.1$ for a new plot with prediction 1.40. What is the interval at $\alpha = 0.02$, and how many calibration plots would make it finite? 
(b) Compute the coverage at $\alpha = 0.1$ averaged over calibration sets, and the standard deviation of the coverage from one calibration set to another. 
(c) Another product has a very large calibration set. Half its plots are sunlit, with errors $\mathcal N(0, 0.2^2)$, and half shaded, with errors $\mathcal N(0, 0.4^2)$. Its 90 % interval is $\pm 0.523$. Compute the coverage of each group. 
(d) For the intervals of (a), say of each statement whether the method guarantees it, with one reason each: (i) over repeated draws of calibration plots and a new plot, at least 90 % of the intervals contain the reference value of the new plot; (ii) the intervals built from these 39 plots contain the reference value of at least 90 % of future plots; (iii) for plots that look like this one, at least 90 % of the intervals are right; (iv) at least 90 % of the intervals contain the true fluorescence.

**2. (8 points)** A stress classifier issues only three probabilities. On 400 independent test plots:

| Forecast | Plots | Stressed |
|---|---|---|
| 0.2 | 160 | 40 |
| 0.5 | 80 | 44 |
| 0.8 | 160 | 112 |

(a) Compute the ECE with one bin per forecast value. 
(b) Compute the ECE that a perfectly calibrated classifier with these forecasts would be expected to score, and test the forecast 0.8 on its own. What do you conclude? 
(c) With log-odds $z_i$, temperature scaling issues $q_i = \mathrm{sigmoid}(\beta z_i)$. Derive in at most three lines the equation that the maximum-likelihood $\beta$ satisfies. Solve it for the table and give $T = 1/\beta$. 
(d) Compute the ECE after scaling, on the same plots. Which row can no temperature change, and why?

**3. (7 points)** Three quarters of the patches of flight 1 are sunlit and one quarter shaded; in flight 2 the two kinds are equally frequent. Within each kind nothing changes. Twelve residuals from flight 1: sunlit 0.04, 0.06, 0.09, 0.11, 0.13, 0.16, 0.20, 0.24, 0.35; shaded 0.18, 0.42, 0.55. 
(a) Give the two weights and the effective sample size of the calibration set. At $\alpha = 0.25$ compute the conformal quantile without weights, with weights for a sunlit test patch, and with weights for a shaded one. 
(b) At $\alpha = 0.1$ the interval for a shaded patch is the whole line. Show this, and say what it reports. 
(c) Separately: a patch has the error $\mathcal N(0, 0.25^2)$ and the interval $\pm 0.411$. In flight 2 the band depth is wrong by an amount that shifts the error by 0.23. Compute the coverage. Could weights estimated from the unlabelled images of both flights have repaired it?

**4. (8 points)** Four networks, trained on the same data from different initial weights, predict 1.10, 1.22, 1.34 and 1.46 for one pixel. The noise-free value is $g = 1.50$. 
(a) Compute the average squared error of the members, their ambiguity, and the squared error of the mean. 
(b) For $M$ such networks derive, in at most five lines, $\mathbb E(\bar f - g)^2 = b^2 + v_\text{data} + v_\text{init}/M$. State what is assumed about the members. 
(c) Over many data sets $b^2 = 0.0016$, $v_\text{data} = 0.0049$ and $v_\text{init} = 0.0020$. Compute the root mean squared error for $M = 1$, $4$ and $\infty$, and the spread (root mean square of $s$, divisor $M - 1$) that the ensemble reports. 
(d) A colleague enlarges the ensemble from 4 to 40, sees that the spread stays the same, and calls it "converged, hence the error". What has converged, and what has the enlargement gained?

**5. (7 points)** A mean–variance network is trained with the Gaussian negative log-likelihood, $\ell = \tfrac12 s + \tfrac12(y - \mu)^2e^{-s}$, $s = \log\sigma^2$. Labels have noise of standard deviation $\sigma_t = 0.10$. In one region the mean output is wrong by $b = 0.30$. 
(a) Derive the gradients with respect to $\mu$ and $s$, their expectations, and the variance at which the expected gradient of $s$ vanishes. 
(b) At that variance compute the expected pull on the mean for $b = 0.30$ and for $b = 0.10$, under the likelihood and under β-NLL with $\beta = 1$. What does the comparison explain? 
(c) Five such networks are wrong in the region by 0.30 on average, with a variance of 0.0004 among them (divisor 5), and each has reached its equilibrium variance. Compute the "aleatoric" and the "epistemic" term. What fraction of the aleatoric term is noise? Name a measurement that would show it.

**6. (12 points)** 
(a) A network has one hidden layer, $f(\mathbf x) = \mathbf v^\top\tanh(W\mathbf x + \mathbf c)$. Its input has covariance $\Sigma$. Derive the first-order variance of its output in at most six lines, and state the assumptions. 
(b) At the scene above a network has learned the FLD exactly: $\mathbf J = \big(\tfrac{1}{1 - d},\ -\tfrac{d}{1 - d}\big)$. The relative standard uncertainties of the radiances are: noise 0.40 %, independent between bands and pixels; a band-specific calibration error of 0.10 %, independent between bands; a calibration error of 1.5 % common to both bands. Both calibration errors are the same in all pixels. Compute the contribution of each effect to $u(F)$ for one pixel, and the total. What would the two calibration effects give together if $\Sigma$ were entered without its off-diagonal element? 
(c) Compute $u(F)$ for the mean of 400 like pixels, and the figure obtained by treating the pixels as independent. 
(d) The in-band image is displaced against the other by an unknown amount, with a standard uncertainty of 0.06 pixel in the direction in which the reflectance rises by 4 % per pixel; $F$ is uniform. Compute the contribution to $F$ at that pixel. Is it contained in $\mathbf J\Sigma\mathbf J^\top$ of (b)? 
(e) The displacement contributes 0.05 to the plot mean of (c), through the border of the plot. You can afford one of three: four times as many frames, which divides the noise by two and changes nothing else; a registration that removes the displacement error; or a non-fluorescent reference that reduces the band-specific error to 0.03 %. Choose for the plot mean, and then for a map of single pixels, with the total of every option, and name one condition on which the choice for the plot depends.
