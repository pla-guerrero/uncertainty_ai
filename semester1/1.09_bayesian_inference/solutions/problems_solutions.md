# Solutions — Week 1.9

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The covariance of offset and gain, here a correlation of $-0.91$. The user converts signals to radiance with both parameters, and the uncertainty of the result depends on how their errors combine. Inside the calibrated range they nearly cancel: 0.047 % at $L = 100$. A user who only has the two standard deviations must assume something, and the natural assumption of independence gives 0.158 %, more than three times too large. Outside the range the cancellation fails, and a user who took only the gain's uncertainty would be too optimistic. Either report the covariance matrix, or report the line in centred form, where the two parameters are uncorrelated.

**Section 7.** The width of the posterior measures how well the data determine the parameters *of the model*. More data determines them better, so the width shrinks, around the best-fitting member of the model. Whether that member is close to what was wanted is a different question, which the posterior never addressed. With few data the noise hides the discrepancy and the wide interval happens to contain the target; with many data the interval is honest about the model's parameter and the discrepancy is exposed. The paradox dissolves once "the gain" of the fitted line and "the small-signal gain" of the camera are recognised as different quantities.

---

## P1

(a) $62\,500 + 694\,444 = 756\,944$; standard deviation $756\,944^{-1/2} = 0.00115$.

(b) $(62\,500 \times 0.400 + 694\,444 \times 0.4035)/756\,944 = 0.40321$.

(c) $62\,500/756\,944 = 8.3\,\%$.

(d) The posterior mean moves by the prior's weight times the prior's error: $0.021 \times 3\,\% = 0.063\,\%$, which is 43 % of the tolerance. A prior that is "worth one pixel-frame" when right costs nearly half the budget when wrong by three of its own standard deviations. A prior's stated width is a claim, and it has to be checked like one.

## P2

(a) $\log p(\mathbf w \mid \mathbf y) = -\tfrac{1}{2\sigma^2}(\mathbf y - X\mathbf w)^\top(\mathbf y - X\mathbf w) - \tfrac12(\mathbf w - \mathbf m_0)^\top V_0^{-1}(\mathbf w - \mathbf m_0) + \text{const}$. Terms in $\mathbf w$: $-\tfrac12\mathbf w^\top\big(X^\top X/\sigma^2 + V_0^{-1}\big)\mathbf w + \mathbf w^\top\big(X^\top\mathbf y/\sigma^2 + V_0^{-1}\mathbf m_0\big)$. A normal density has $-\tfrac12\mathbf w^\top V_N^{-1}\mathbf w + \mathbf w^\top V_N^{-1}\mathbf m_N$. Hence $V_N^{-1} = V_0^{-1} + X^\top X/\sigma^2$ and $\mathbf m_N = V_N\big(V_0^{-1}\mathbf m_0 + X^\top\mathbf y/\sigma^2\big)$.

(b) With $V_0^{-1} \to 0$: $V_N = \sigma^2(X^\top X)^{-1} = \dfrac{\sigma^2}{nS_{xx}}\begin{pmatrix} n\overline{L^2} & -n\bar L \\ -n\bar L & n \end{pmatrix}$. So $\mathbb V[\beta] = \sigma^2/S_{xx}$, $\mathbb V[\alpha] = \sigma^2\,\overline{L^2}/S_{xx}$, and the correlation is $-\bar L/\sqrt{\overline{L^2}}$. Numbers: $S_{xx} = 4500$, $\mathrm{sd}(\beta) = 30/67.08 = 0.447$; $\overline{L^2} = 12\,150$, correlation $-105/110.2 = -0.953$; $\mathrm{sd}(\alpha) = 49.3$ DN.

(c) $\alpha' = \alpha + \beta\bar L$ is the signal at the mean level, with standard deviation $\sigma/\sqrt n = 15$ DN. The columns of the design matrix are now orthogonal, $X^\top X$ is diagonal, and the correlation is zero. Nothing about the line has changed: the correlation was a property of the parametrisation.

## P3

(a) At 105: $30\sqrt{1 + 1/4} = 33.5$ DN. At 0: $30\sqrt{1 + 1/4 + 105^2/4500} = 30\sqrt{3.70} = 57.7$ DN.

(b) At 105: $30\sqrt{1/4}/306 = 0.049$, or 0.047 %. At 20: $30\sqrt{1/4 + 85^2/4500}/306 = 0.134$, or 0.67 %.

(c) The calibration is fourteen times worse in relative terms at a radiance of 20 than in the middle of its range. Shaded canopy at a fifth of the lowest level is measured by extrapolation, dominated by the offset. The design needs levels that bracket the radiances of the flight, and a low or dark level above all.

## P4

(a) $\bar y \sim \mathcal N(0, s^2)$ under $M_0$ and $\mathcal N(0, s^2 + \tau^2)$ under $M_1$ (prior and sampling variances add). The ratio of the densities at $\bar y$ is the claim.

(b) $\tau = 10s$: $\sqrt{1/101}\,e^{2(1 - 1/101)} = 0.0995 \times 7.24 = 0.72$. $\tau = \sqrt3\,s$: $\sqrt{1/4}\,e^{2 \times 0.75} = 0.5 \times 4.48 = 2.24$. The p-value is 0.046: "significant". The Bayes factor says the data are about as probable under either model, at best 2.2 to 1 for an effect, and with a wide prior they slightly favour no effect.

(c) $B_{10} \to 0$: an infinitely vague alternative predicts the data so poorly that any finite data favour the null (the Jeffreys–Lindley effect). Rule: in model comparison the prior on the extra parameters must express a real belief about their size; default vague priors are not admissible there.

(d) The likelihood is $(2\pi\sigma^2)^{-n/2}\exp\big[-\big(Q + n(\bar y - \theta)^2\big)/2\sigma^2\big]$ with $Q = \sum(y_i - \bar y)^2$. Integrating over $\theta$ gives a factor $\sqrt{2\pi\sigma^2/n}$, so the marginal is proportional to $\sigma^{-(n-1)}e^{-Q/2\sigma^2}$. Its logarithm, $-(n - 1)\log\sigma - Q/2\sigma^2$, is maximal at $\sigma^2 = Q/(n - 1)$.

## P5

(a) Prior precision $1/0.25 = 4$, data precision $1/0.2 = 5$. Weight of the prior $4/9 = 0.44$. Bias $0.44 \times (300 - 301) = -0.44$. Posterior standard deviation $1/\sqrt9 = 0.333$. Sampling standard deviation of the posterior mean $(1 - 0.44) \times 0.447 = 0.248$.

(b) The interval covers when $|0.248\,Z - 0.444| < 1.96 \times 0.333 = 0.653$, that is for $-0.84 < Z < 4.42$: probability 0.80.

(c) 95 %, exactly. If the gain is drawn from the prior and the data from the likelihood, then the posterior is the conditional distribution of the gain given the data, and a set of posterior probability 0.95 contains the gain with probability 0.95 for every data set, hence on average.

(d) Both, for different purposes. If the camera is one of a population the prior describes and nothing else is known, 95 % is the right statement about it. If there is reason to think this camera is unusual, the prior is the wrong prior for it. The fixed-truth number tells the owner how much the statement depends on the prior being right: here, a lot, because the prior carries 44 % of the weight. The defensible report states the prior's weight.

## P6

(a) The posterior standard deviation is computed with 30, the estimate scatters with 60. The standardised error is $Z \times 60/30$ in units of the posterior sd, so coverage is $P(|2Z| < 1.96) = 2\Phi(0.98) - 1 = 67\,\%$, at every sample size.

(b) For evenly spread levels the least-squares line through a quadratic has the quadratic's slope at the mid-point: $\beta(1 - 2 \times 0.02 \times 105/150) = 306 \times 0.972 = 297.4$. The difference is $-8.6$, or $-2.8\,\%$. The posterior standard deviation with 1024 levels is 0.036: the statement is wrong by 240 of its own standard deviations.

(c) Wrong noise: the residual scatter, or the reduced chi-square, is twice (four times) what the model expects. Wrong mean: the residuals plotted against $L$ are positive in the middle and negative at the ends, and the fitted offset is implausibly large compared with its prior. Both are visible without any external information; neither is reported by the posterior itself.

---

## C1

To the true gain times the attenuation factor $\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2) = 0.985$: 1.5 % low, with an interval that shrinks around the wrong value. Assumption B3, an exactly known regressor, is violated. It is misspecification of the second kind in section 7, and no prior on the weights repairs it; the errors of the reference have to enter the model.

## C2

Four points and two parameters leave 2 degrees of freedom. The Student-$t$ quantile is 4.30 against 1.96: the interval is wider by a factor of 2.2 on average (and varies from one calibration to the next with the estimated $\sigma$). With so few levels, knowing the noise from elsewhere (Week 1.5) is worth more than half the interval.

## C3

$X$ has one row per pixel and one column per polynomial term in the normalised pixel coordinates; $\mathbf w$ are the coefficients; $\Sigma$ is the pooled noise variance of the ratio. A sensible prior is centred on a constant map with widths that shrink for higher orders, since the physics (a shift quadratic in the field angle) says the map is smooth; this is ridge regression with a reason. The predictive variance $\mathbf x_\ast^\top V_N\mathbf x_\ast$ is smallest at the centre and largest in the corners, where high-order terms have leverage and few pixels constrain them: the map is least certain exactly where the depth deviates most, and that variance belongs in the per-pixel budget of $F$.
