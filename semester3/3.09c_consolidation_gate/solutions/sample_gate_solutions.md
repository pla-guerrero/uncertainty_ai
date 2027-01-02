# Written gate — sample paper, solutions

Numbers are recomputed by `tests/test_solutions.py`.

**1.** (a) $k = \lceil 40 \times 0.9\rceil = 36$, the fourth largest of 39: $\hat q = 0.52$, interval $[0.88, 1.92]$. At $\alpha = 0.02$, $k = \lceil 39.2\rceil = 40 > 39$: the whole line. A finite interval needs $n + 1 \ge 1/0.02$, so $n = 49$. 
(b) Averaged over calibration sets, exactly $36/40 = 0.90$. Given the calibration set the coverage is a draw from $\mathrm{Beta}(36, 4)$, with standard deviation $\sqrt{36 \times 4/(40^2 \times 41)} = 0.047$. 
(c) Sunlit $2\Phi(0.523/0.2) - 1 = 0.991$, shaded $2\Phi(0.523/0.4) - 1 = 0.809$; the mean is 0.90. 
(d) (i) Guaranteed: this is the marginal statement, over the calibration plots and the new plot together, and exchangeability is all it needs. (ii) Not guaranteed: these 39 plots have one coverage, drawn from the distribution in (b); it is below 0.90 with probability 0.44. (iii) Not guaranteed: (c) is a counterexample. (iv) Not guaranteed: the scores were computed with the reference, so the statement is about the reference value, with its error.

**2.** (a) Observed frequencies 0.25, 0.55, 0.70; differences $+0.05$, $+0.05$, $-0.10$. $\mathrm{ECE} = 0.4 \times 0.05 + 0.2 \times 0.05 + 0.4 \times 0.10 = 0.070$. 
(b) $\sqrt{2/(\pi n)}\,\sum_b\sqrt{w_b}\,\sigma_b = 0.0399\,\big(2\sqrt{0.4} \times 0.4 + \sqrt{0.2} \times 0.5\big) = 0.029$. For the forecast 0.8: $z = -0.10/\sqrt{0.16/160} = -3.2$. The classifier is not calibrated: the deviation is too large for chance in the row 0.8, and the ECE is 2.4 times the level of a calibrated classifier. A value of 0.029 would have shown nothing. 
(c) The mean score is $L(\beta) = \frac1n\sum_i\big[\log(1 + e^{\beta z_i}) - \beta z_iy_i\big]$. Its derivative is $\frac1n\sum_iz_i(q_i - y_i)$, so $\sum_iz_i(y_i - q_i) = 0$; $L$ is convex, so this is the minimum. In the table $z = \mp\log 4$ and 0. With $q$ the new value of the forecast 0.8, the equation is $160\log 4\,\big[(0.70 - q) - (0.25 - (1 - q))\big] = 0$: $q = 0.725$. Then $\beta = \log(0.725/0.275)/\log 4 = 0.699$ and $T = 1.43$. 
(d) The forecasts are now 0.275, 0.5, 0.725: $0.4 \times 0.025 + 0.2 \times 0.05 + 0.4 \times 0.025 = 0.030$, about what a calibrated classifier would score. The row 0.5 cannot change: its log-odds are zero, and zero times any $\beta$ is zero.

**3.** (a) Weights: sunlit $0.5/0.75 = 2/3$, shaded $0.5/0.25 = 2$. Their sum over the calibration set is $6 + 6 = 12$; $n_\text{eff} = 144/(9 \times \tfrac49 + 3 \times 4) = 9$. Without weights $k = \lceil 13 \times 0.75\rceil = 10$ and $\hat q = 0.35$. Cumulative weights: 8 at 0.35, 10 at 0.42, 12 at 0.55. A sunlit patch needs $0.75\,(12 + \tfrac23) = 9.5$: $\hat q = 0.42$. A shaded one needs $0.75 \times 14 = 10.5$: $\hat q = 0.55$. 
(b) Needed: $0.9 \times 14 = 12.6$, more than the 12 that all finite scores carry. The patch itself carries $2/14 = 0.14 > 0.1$ of the mass. The interval reports that flight 1 holds too few shaded patches to promise 90 % for flight 2. It is not a statement about the size of the error. 
(c) $\Phi\big(\tfrac{0.411 - 0.23}{0.25}\big) - \Phi\big(-\tfrac{0.411 + 0.23}{0.25}\big) = 0.765 - 0.005 = 0.76$. No. The relation between measurement and fluorescence has changed, not the distribution of the inputs, and weights that depend on the inputs alone do not see it. Labels from flight 2, or a reference that removes the bias, are needed.

**4.** (a) Mean 1.28. Squared errors 0.1600, 0.0784, 0.0256, 0.0016: average 0.0664. Ambiguity $(0.18^2 + 0.06^2 + 0.06^2 + 0.18^2)/4 = 0.0180$. Error of the mean $0.22^2 = 0.0484 = 0.0664 - 0.0180$. 
(b) Assume that, given the data set $\mathcal D$, the members are independent and identically distributed with finite variance. Mean squared error is squared bias plus variance, and $\mathbb E\bar f = \mathbb Ef_m$ gives $b^2$. By the law of total variance
$$\mathbb V[\bar f] = \mathbb V_{\mathcal D}\big[\mathbb E[\bar f \mid \mathcal D]\big] + \mathbb E_{\mathcal D}\big[\mathbb V[\bar f \mid \mathcal D]\big] = v_\text{data} + \frac{v_\text{init}}M ,$$
because given $\mathcal D$ the mean of $\bar f$ is that of one member and the variance of an average of $M$ independent members is $1/M$ of theirs. $\qquad\blacksquare$ 
(c) $\sqrt{0.0085} = 0.092$, $\sqrt{0.0070} = 0.084$, $\sqrt{0.0065} = 0.081$. The reported spread is $\sqrt{0.0020} = 0.045$ for every $M \ge 2$, 53 % of the error for $M = 4$. 
(d) The estimate of $v_\text{init}$ has converged, that is the repeatability of the training. Bias and the effect of the one data set are shared by all members and do not show in the spread. The error goes from 0.084 to 0.081, a gain of 3 %.

**5.** (a) $\partial\ell/\partial\mu = (\mu - y)/\sigma^2$ and $\partial\ell/\partial s = \tfrac12\big(1 - (y - \mu)^2/\sigma^2\big)$. With $y = m + \varepsilon$ and $b = \mu - m$: $\mathbb E\,\partial\ell/\partial\mu = b/\sigma^2$ and $\mathbb E\,\partial\ell/\partial s = \tfrac12\big(1 - (\sigma_t^2 + b^2)/\sigma^2\big)$, which vanishes at $\sigma^2 = \sigma_t^2 + b^2 = 0.10$. 
(b) Likelihood: $b/(\sigma_t^2 + b^2) = 0.30/0.10 = 3.0$ and $0.10/0.02 = 5.0$. β-NLL with $\beta = 1$ multiplies by $\sigma^2$: 0.30 and 0.10. Under the likelihood the larger error is corrected with the smaller force, since the variance output has absorbed it; this is why regions that are hard to fit stay under-trained. With $\beta = 1$ the pull grows with the error. 
(c) Aleatoric $\sigma_t^2 + \bar b^2 + v = 0.01 + 0.09 + 0.0004 = 0.1004$; epistemic 0.0004. Noise is 10 % of the aleatoric term; the rest is misfit under the wrong name. Repeated labels of the same targets show it: their variance within a target is $\sigma_t^2$, whatever the model does.

**6.** (a) Assume that $f$ is well approximated by its tangent plane where the input plausibly lies, that the input error $\boldsymbol\delta$ has mean zero and covariance $\Sigma$, and that the weights are fixed. With $\mathbf a = W\mathbf x + \mathbf c$ and $D = \mathrm{diag}(1 - \tanh^2a_j)$ the chain rule gives
$$f(\mathbf x + \boldsymbol\delta) \approx f(\mathbf x) + \mathbf J\boldsymbol\delta, \qquad \mathbf J = \mathbf v^\top DW, \qquad \mathbb V[f] \approx \mathbb E\big[\mathbf J\boldsymbol\delta\boldsymbol\delta^\top\mathbf J^\top\big] = \mathbf J\Sigma\mathbf J^\top. \qquad\blacksquare$$ 
(b) Products $J_1L_\text{in} = 78.98$ and $J_2L_\text{out} = -77.78$; their sum is $F = 1.2$ and their root sum of squares 110.84. Noise $0.0040 \times 110.84 = 0.443$; band-specific $0.0010 \times 110.84 = 0.111$; common $0.015 \times 1.2 = 0.018$. Total 0.457. Without the off-diagonal element the common error would count as independent, $0.015 \times 110.84 = 1.663$, and the two calibration effects would give 1.67 instead of 0.112: 15 times too much. 
(c) Only the noise averages: $\sqrt{(0.443/20)^2 + 0.111^2 + 0.018^2} = 0.114$. Treated as independent: $0.457/20 = 0.023$, too small by a factor of 5.0. 
(d) $\partial_xL_\text{in} = 0.04 \times 50.13 = 2.01$ per pixel, so $u = 2.01 \times 0.06/0.65 = 0.185$. It is not contained: $\Sigma$ of (b) describes errors of the radiances of this pixel, and the displacement brings in the radiance of other ground. It can be added as a term of $\Sigma_{11}$, $(2.01 \times 0.06)^2$, once the gradient is known. 
(e) Totals:

| | Plot mean | Single pixel |
|---|---|---|
| now | 0.125 | 0.493 |
| four times the frames | 0.123 | 0.310 |
| registration | 0.114 | 0.457 |
| reference | 0.066 | 0.482 |

For the plot mean the reference, for the map of single pixels the frames. In the plot the noise has already averaged out and the band-specific error is the largest term; in a pixel the noise is. One condition for the reference is enough: that the band-specific error is the same for reference and plot (same optics, position in the frame, illumination, time), that the reference does not fluoresce, or that the 0.10 % is a fair statement of an error that nobody has observed.
