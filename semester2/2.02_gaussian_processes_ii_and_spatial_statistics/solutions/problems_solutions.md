# Solutions — Week 2.2

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The independent term is reduced by both: more frames lower $\sigma_n$ itself (it was 0.733 per frame and is 0.30 after six), more pixels divide its variance by $N$. The structured term is reduced by more pixels only through $\bar\rho$, that is only if the plot extends beyond the range; pixels added inside one correlation area carry the same error. More frames reduce it only if the pattern falls on different ground in each frame, which is the case for a pattern fixed on the sensor when the frames are displaced by more than its range, and not the case for a pattern fixed on the ground or for frames taken from the same position (Week 1.5: averaging does not remove a fixed pattern). The common term is touched by neither: the calibration error is the same in every frame and every pixel of the flight. It is reduced by a better calibration, or removed by a design in which it cancels.

**Section 5.** A common error shifts every plot mean by the same amount, so it contributes nothing to their scatter: this is Result 2 (ii) at the support of a plot. The scatter of the plot means contains their independent and structured errors and the real differences between the plots, and nothing else. (The calibration error is multiplicative, so strictly it rescales the contrast between plots by 2 %; that is undetectable without knowing the true contrast.) What could measure it is anything for which the common error is not common, or against which it shows: a target of known radiance in the scene; a reference plot measured at the same time by an independently calibrated instrument; or several flights after independent calibrations, whose between-flight scatter is the hierarchical variance of Week 1.10. Otherwise it is a Type B term from the calibration budget.

---

## P1

(a) $0.09/100 + 0.0225 \times 0.4573 + 0.0009 = 0.00090 + 0.01029 + 0.00090 = 0.01209$; $u(\bar e) = 0.1100$.

(b) $\sqrt{0.09 + 0.0225 + 0.0009} = \sqrt{0.1134} = 0.3367$; naive $0.3367/10 = 0.0337$; too small by a factor of 3.27.

(c) $1/\bar\rho = 2.19$ independent values of the structured component. The plot is worth $0.1134/0.01209 = 9.4$ independent pixels out of 100.

(d) $0.09/2500 = 0.000036$; $0.0225 \times 0.0654 = 0.001471$; $0.0009$. Sum $0.002407$, $u(\bar e) = 0.0491$. The common term is 37 % of the variance. For ever larger plots the first two terms vanish and $u(\bar e) \to \sigma_c = 0.03$, which is 2 % of $F$.

## P2

(a) With $\tilde e_i = e_i - \mathbb E[e_i]$: $\mathbb V[\bar e] = \mathbb E\big[\big(\tfrac1N\sum_i\tilde e_i\big)\big(\tfrac1N\sum_j\tilde e_j\big)\big] = N^{-2}\sum_i\sum_j\mathbb E[\tilde e_i\tilde e_j] = N^{-2}\sum_i\sum_jC_{ij}$. The expectation is linear, and all $N^2$ products are kept.

(b) The double sum has $N$ terms $\sigma^2$ and $N(N-1)$ terms $r\sigma^2$: $\mathbb V[\bar e] = N^{-2}\big(N\sigma^2 + N(N-1)r\sigma^2\big) = \frac{\sigma^2}{N}\big(1 + (N-1)r\big)$. Hence $N_\text{eff} = \sigma^2/\mathbb V[\bar e] = N/(1 + (N-1)r) \to 1/r$. Since a variance is non-negative, $1 + (N-1)r \ge 0$, that is $r \ge -1/(N-1)$: many variables cannot all be strongly negatively correlated with one another.

(c) Two different pixels share the common component only: $r = 0.0009/0.1134 = 0.0079$, and $N_\text{eff} \to 1/r = 126$. For $N = 400$: $400/(1 + 399 \times 0.0079) = 96$. For $N = 2500$: 120. The floor is $\sqrt{r}\,\sigma = \sigma_c = 0.03$: a correlation below one per cent limits every plot to the information of 126 pixels.

## P3

(a) Lag $k$ occurs $N - k$ times in each direction: $\sum_i\sum_j\phi^{\lvert i-j\rvert} = N + 2\sum_{k=1}^{N-1}(N-k)\phi^k$. With the two sums of the hint,

$$N + \frac{2N\phi(1-\phi^{N-1})}{1-\phi} - \frac{2\phi\big(1 - N\phi^{N-1} + (N-1)\phi^N\big)}{(1-\phi)^2} = N\,\frac{1+\phi}{1-\phi} - \frac{2\phi(1-\phi^N)}{(1-\phi)^2},$$

where the terms in $\phi^N$ are collected over the common denominator: $-2N\phi^N(1-\phi) + 2N\phi^N - 2(N-1)\phi^{N+1} = 2\phi^{N+1}$. Dividing by $N^2$ and multiplying by $\sigma^2$ gives the claim.

(b) $\phi = 0.8465$: $(1+\phi)/(1-\phi) = 12.03$; the second term is $2 \times 0.8465/(100 \times 0.02357) = 0.72$. The bracket is 11.31 and $N_\text{eff} = 100/11.31 = 8.8$. The approximation gives $100 \times 0.1535/1.8465 = 8.3$: it ignores the pixels near the two ends, which have fewer correlated neighbours.

(c) $\phi^2 = 0.7165$, $N = 50$: bracket $6.055 - 0.357 = 5.70$, $N_\text{eff} = 8.8$ again (8.77 against 8.84). Halving the number of pixels on the same ground loses less than 1 % of the information about the correlated component. Finer pixels help against independent noise only; what counts for a correlated error is the extent in units of the range, here $100/6 \approx 17$ range parameters for about 9 effective values.

## P4

(a) With $\mu$ the constant mean, $\tfrac12\mathbb E\big[\big((Z(s+h) - \mu) - (Z(s) - \mu)\big)^2\big] = \tfrac12\big(C(0) + C(0) - 2C(h)\big) = C(0) - C(h)$. If $Z' = Z + c$ with $c$ the same at all locations, $Z'(s+h) - Z'(s) = Z(s+h) - Z(s)$, so $\gamma$ is unchanged, whatever the variance of $c$.

(b) $\gamma(1) = 0.09 + 0.0225(1 - e^{-1/6}) = 0.0935$; $\gamma(6) = 0.09 + 0.0225(1 - e^{-1}) = 0.1042$; sill $0.1125$; variance of a pixel $0.1134$. The difference, 0.0009, is the common term.

(c) $\sqrt{0.0920/400 + 0.0197 \times 0.2191} = \sqrt{0.000230 + 0.004316} = 0.067$. With the common term: $\sqrt{0.004546 + 0.0009} = 0.074$. Both are below 0.081 because this field happened to give a low partial sill. Leaving out the common term costs a further 9 %.

(d) $\sum_i(Z_i - \bar Z)^2 = \sum_i(Z_i - \mu)^2 - N(\bar Z - \mu)^2$. The expectation of the first sum is $N\,C(0)$; that of the second term is $N\,\mathbb V[\bar Z] = N\bar C$ by Result 1. Dividing by $N$: $\mathbb E[S^2] = C(0) - \bar C$. For the $50 \times 50$ field, $C(0) = 0.1134$ and $\bar C = 0.002407$ (P1 d): $\mathbb E[S^2] = 0.1110$. The missing part is the variance of the field's own mean error, $0.0491^2$: the scatter within a region never contains the error of the region's mean.

## P5

Covariance matrix $C = \begin{pmatrix}1 & 0.5 & 0.25\\ 0.5 & 1 & 0.5\\ 0.25 & 0.5 & 1\end{pmatrix}$, $T = (Z_1 + Z_2 + Z_3)/3$.

(a) Error $\tfrac12(Z_1 + Z_2) - T = \tfrac16Z_1 + \tfrac16Z_2 - \tfrac13Z_3$. Variance $\tfrac1{36}(1 + 1 + 2 \times 0.5) + \tfrac19 - 2 \times \tfrac1{18}(0.25 + 0.5) = \tfrac{3}{36} + \tfrac{4}{36} - \tfrac{3}{36} = \tfrac19 = 0.111$.

(b) $\bar{\mathbf k} = (1.75/3,\ 2/3)$ and $K_{oo}^{-1} = \tfrac{1}{0.75}\begin{pmatrix}1 & -0.5\\ -0.5 & 1\end{pmatrix}$, so $\mathbf w = (1/3,\ 1/2)$. Check by the Markov property: $\mathbb E[Z_3 \mid Z_1, Z_2] = 0.5\,Z_2$ with variance $0.75$, so $\hat T = (Z_1 + Z_2 + 0.5Z_2)/3$ and the posterior variance is $0.75/9 = 1/12 = 0.083$. (By the formula: $\bar k_{BB} = 5.5/9$ and $\mathbf w^\top\bar{\mathbf k} = 0.528$.)

(c) With $w_1 = 1 - w$, $w_2 = w$ the error is $\alpha Z_1 + \beta Z_2 - \tfrac13Z_3$ with $\alpha = \tfrac23 - w$ and $\beta = \tfrac13 - \alpha$. Its variance, $\alpha^2 + \beta^2 + \tfrac19 + \alpha\beta - \tfrac{\alpha}{6} - \tfrac{\beta}{3}$, reduces to $\alpha^2 - \tfrac{\alpha}{6} + \tfrac19$, which is smallest at $\alpha = \tfrac1{12}$: weights $(5/12,\ 7/12)$, variance $\tfrac{1}{144} - \tfrac{1}{72} + \tfrac19 = \tfrac{15}{144} = 0.104$.

(d) Pixel 2 is the neighbour of the gap: it is the only source of information about $Z_3$ (given $Z_2$, $Z_1$ adds nothing), so it stands for itself and for part of the missing pixel. In (b) the weights sum to $5/6$ because the mean is known to be zero: the unpredictable half of $Z_3$ is replaced by the prior mean, which carries the remaining weight $1/6$. The order is $0.083 < 0.104 < 0.111$: knowing the mean helps; optimal weights with an unknown mean help a little; and the plain mean is the worst because it treats the two pixels alike although one of them is more informative about the gap.

## P6

(a) $P_{ii} = (1+\phi^2)/(1-\phi^2)$ and $P_{i,i\pm1} = -\phi/(1-\phi^2)$, all other entries of the row being zero. Result 4: mean $-\sum_{j\ne i}P_{ij}x_j/P_{ii} = \phi(x_{i-1} + x_{i+1})/(1+\phi^2) = 0.493\,(x_{i-1} + x_{i+1})$; variance $1/P_{ii} = (1-\phi^2)/(1+\phi^2) = 0.2835/1.7165 = 0.165$; standard deviation 0.41.

(b) By the Markov property the nearest retained pixel on each side screens off everything beyond it. Condition on $x_{i-k}, x_{i+k}$: covariances with the target $(\phi^k, \phi^k)$, covariance matrix $\begin{pmatrix}1 & \phi^{2k}\\ \phi^{2k} & 1\end{pmatrix}$, whose inverse applied to $(\phi^k, \phi^k)$ gives $\phi^k/(1+\phi^{2k})$ twice. Variance $1 - 2\phi^{2k}/(1+\phi^{2k}) = (1-\phi^{2k})/(1+\phi^{2k})$. For $k = 6$: $\phi^{12} = e^{-2} = 0.135$, variance 0.762, standard deviation 0.87. For $k = 12$: $e^{-4} = 0.018$, variance 0.964, standard deviation 0.98.

(c) The diagonal of $K_{ff} - Q_{ff}$ is the variance of the pixel given the inducing values. Midway between two inducing points six pixels apart, $k = 3$: $(1 - e^{-1})/(1 + e^{-1}) = 0.462$. Its contribution to the trace term is $0.462/(2 \times 4) = 0.058$ nats.

(d) 0.41: how well a pixel is known when both neighbours are, which is what leave-one-out measures. 0.87: how well it is known one range parameter away from the nearest data, which is what a prediction for unsampled ground needs. 0.46: how much of a pixel's variance six-pixel spacing of inducing points cannot represent, which is why the exponential field of the lab converges slowly. All three are the same conditional variance at different distances.

---

## C1

With $\varepsilon_c = (e_\text{in} + e_\text{out})/2$ and $\varepsilon_d = e_\text{in} - e_\text{out}$ (Week 1.6), $\delta F = F\varepsilon_c + \tfrac{A+B}{2}\varepsilon_d$, $\mathbb V[\varepsilon_c] = u^2(1+r)/2$, $\mathbb V[\varepsilon_d] = 2u^2(1-r)$, and the two are uncorrelated because the bands have equal variances. So $u^2(F) = u^2\big[F^2(1+r)/2 + \big(\tfrac{A+B}{2}\big)^2\,2(1-r)\big]$, which equals $u^2(A^2 + B^2 - 2rAB)$. With $u = 0.001$: $r = 0$: 0.147; $r = 0.95$: 0.033; $r = 1$: 0.0015. An error of what the two cameras share (illumination, a common flat-field target, a vignetting model applied to both) gives $r$ near 1 and hardly matters. An error of what they do not share (the two filters, the two sensors' response patterns, the band-depth map, which acts on one band only) gives $r$ near 0 and is amplified a hundredfold. The structured component of this week's error model is of the second kind.

## C2

The stated standard deviation is $0.0168/0.0809 = 1/4.81$ of the true one. Coverage: $2\Phi(1.96/4.81) - 1 = 2\Phi(0.408) - 1 = 32\,\%$ (Week 1.9: a posterior that is too narrow by a fixed factor). Logarithmic score (Week 1.11): the expected log density of $\mathcal N(0, s^2)$ under $\mathcal N(0, \sigma^2)$ is $-\tfrac12\log(2\pi s^2) - \sigma^2/2s^2$, so the stated distribution falls short of the correct one by $\sigma^2/2s^2 - \tfrac12 - \log(\sigma/s) = 11.55 - 0.5 - 1.57 = 9.5$ nats per plot. The score punishes overconfidence steeply: the error is regularly five stated standard deviations.

## C3

The bootstrap resamples pixels as if they were independent draws from one distribution. Its standard error converges to $s/\sqrt N$, with $s^2$ the sample variance of the 400 pixels about their own mean. By P4(d) at plot scale, $\mathbb E[s^2] = 0.09 + 0.0225\,(1 - 0.2411) \times 400/399 = 0.1071$: the result is 0.0164, even below the naive 0.0168, against a true 0.0809. Resampling pixels destroys the correlation between them and cannot vary anything they all share. To capture the structured component, resample blocks that are larger than the range (a block bootstrap), which needs a plot many ranges wide; a $20 \times 20$ plot with $a = 6$ holds about four independent patches, too few. To capture the common component, resample flights with independent calibrations: the between-session level of the hierarchy of Week 1.10. With one flight that level has one draw, and its variance comes from the budget.
