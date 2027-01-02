# Problems — Week 2.8

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.8`. Suggested time 1.5 h including the derivation.

Notation as in the notes: forecast probability $p$, outcome $y \in \{0, 1\}$, log-odds $z$, temperature $T = 1/\beta$. Useful values: $\sqrt{2/\pi} = 0.798$, $\Phi(1.645) = 0.95$.

---

## Section A — this week

### P1. An ECE by hand (completion)

400 test pixels in four bins of 100. Mean forecasts $0.10, 0.30, 0.60, 0.90$; observed frequencies $0.13, 0.27, 0.66, 0.84$.

(a) Complete: the gaps $\bar y_b - \bar p_b$ are $\underline{\quad}, \underline{\quad}, \underline{\quad}, \underline{\quad}$, so $\widehat{\mathrm{ECE}} = \underline{\quad}$.
(b) Complete: with a single bin the estimate is $\lvert\underline{\quad} - \underline{\quad}\rvert = \underline{\quad}$. Explain the difference from (a).
(c) Complete: if the forecasts were calibrated, the gap of a bin would have mean 0 and standard deviation $\sqrt{\bar p_b(1 - \bar p_b)/n_b}$, that is $\underline{\quad}, \underline{\quad}, \underline{\quad}, \underline{\quad}$, and the expected ECE would be $0.798 \times \tfrac14 \times \underline{\quad} = \underline{\quad}$.
(d) Complete: the mean squared gap is $\underline{\quad}$ and the mean of the gap variances in (c) is $\underline{\quad}$, so the debiased squared calibration error is $\underline{\quad}$, with root $\underline{\quad}$ against a plug-in root of $\underline{\quad}$.
(e) In one sentence: what do these 400 pixels say about the calibration of the classifier?

### P2. The bias of the ECE (goal and hint)

(a) Show that for a calibrated forecaster and $n$ independent test cases in $B$ bins, $\mathbb E\,\widehat{\mathrm{ECE}} \approx \sqrt{2/(\pi n)}\sum_b\sqrt{w_b}\,\sigma_b$, with $w_b$ the probability of bin $b$ and $\sigma_b^2 = \mathbb E[P(1 - P) \mid P \in I_b]$. State where each assumption is used.
(b) For forecasts uniform on $(0, 1)$ and many equal bins, show that this is $\sqrt{\pi B/(32n)}$. Evaluate it for $B = 15$, $n = 1000$. How many test cases bring it below 0.01?
(c) Show that for $X \sim \mathcal N(\Delta, \tau^2)$, $\mathbb E\lvert X\rvert = \tau\sqrt{2/\pi}\,e^{-\Delta^2/2\tau^2} + \Delta\,(1 - 2\Phi(-\Delta/\tau))$, and evaluate the bias $\mathbb E\lvert X\rvert - \lvert\Delta\rvert$ for $\Delta = 0, \tau, 2\tau$.
(d) Show that the plug-in estimate of the squared calibration error, $\sum_b\frac{n_b}{n}\hat\Delta_b^2$, has bias $\frac1n\sum_b s_b^2$ exactly (given non-empty bins). Evaluate it for the calibrated uniform forecaster of (b).

*Hint.* $\mathbb E\lvert\mathcal N(0, \tau^2)\rvert = \tau\sqrt{2/\pi}$; $\int_0^1\sqrt{p(1 - p)}\,dp = \pi/8$; $\int_0^1 p(1 - p)\,dp = 1/6$. For (c), split the integral of $\lvert x\rvert$ at zero and use $\int_a^\infty u\,\phi(u)\,du = \phi(a)$.

### P3. Temperature scaling (bare)

(a) For a $K$-class classifier with logits $\mathbf z_i$ and labels $y_i$, derive the first and second derivative of the mean logarithmic score of $\mathrm{softmax}(\beta\mathbf z)$ with respect to $\beta$. Show that the score is convex and state the equation the optimum satisfies.
(b) Specialise to two classes with log-odds $z_i$.
(c) A binary classifier only ever outputs log-odds of $+2$ or $-2$. On the calibration set its decisions are right 75 % of the time, for both signs. Find $\hat T$ exactly.
(d) What does the likelihood do if the classifier is right on every calibration case? If it is right on exactly half of them in the setting of (c)?
(e) Why can temperature scaling not change the accuracy?

### P4. Two bands and naive Bayes (bare)

Two classes with Gaussian features, common within-class variance $\sigma^2$ and correlation $\rho$ between any two features; class 1 has all its means lower by $\delta$; prior log-odds $b$.

(a) For two features, show that the log-odds $z$ of naive Bayes and the true log-odds $z^\ast$ satisfy $z - b = (1 + \rho)(z^\ast - b)$.
(b) Generalise to $K$ equicorrelated features. Evaluate for $K = 4$, $\rho = 0.9$.
(c) Take $K = 2$, $\rho = 0.9$ and a base rate of 0.3. What is the true probability when the classifier says 0.95? When it says 0.02? For which forecast is it right?
(d) Show that for $b \ne 0$ no temperature calibrates this classifier, and give the map that does.
(e) The temperature that minimises the expected logarithmic score is 1.82. What does the rescaled classifier say about a pixel for which the two bands carry no evidence ($z^\ast = b$)? In which direction has the mean forecast moved?

### P5. Pool-adjacent-violators (bare)

Nine calibration pixels, ordered by increasing score, have outcomes $0, 1, 0, 0, 1, 1, 0, 1, 1$.

(a) Run the pool-adjacent-violators algorithm and give the fitted values.
(b) Verify that the fitted probabilities are calibrated on these nine pixels, and explain why this would hold for any data.
(c) What probability does the fit give to a new pixel with a score below the lowest of the nine? Above the highest? Propose something more defensible for the last block.
(d) Prove the pooling step: for $y_1 > y_2$, the minimiser of $(y_1 - g_1)^2 + (y_2 - g_2)^2$ subject to $g_1 \le g_2$ has $g_1 = g_2$.

### P6. A regressor in the field (bare)

A regressor issues $\mathcal N(m_i, \sigma_i^2)$. On a calibration set the standardised errors $z_i = (y_i - m_i)/\sigma_i$ have mean 0 and root mean square 1.39.

(a) Derive the maximum-likelihood scale factor $\hat s$ for the family $\mathcal N(m_i, s^2\sigma_i^2)$.
(b) If the $z_i$ are normal, what is the coverage of the nominal 90 % interval before rescaling?
(c) After rescaling, the ratio of spread to root mean squared error is 1.26 in the darkest tenth of the pixels and 0.88 in the brightest. Assuming normal errors within each tenth, what is the coverage of the 90 % interval in each? What is it over all pixels, roughly, and what does that show?
(d) An ensemble has 19 members. With what probability does the outcome lie outside the ensemble if it is exchangeable with the members? Write the probability as an integral if the members are instead independent $\mathcal N(0, 1/s^2)$ and the outcome is $\mathcal N(0, 1)$, and say without calculation whether it is above or below the exchangeable value for $s = 1.39$.
(e) The point forecast is the mean of the 19 members. By what factor must the ensemble standard deviation be multiplied before it is compared with the root mean squared error of that mean?

---

## Section C — cumulative (unlabelled)

### C1.

A forecaster reports the base rate 0.3 for every pixel of the scene of the notes, section 8. Give its calibration error, its Brier score and its expected logarithmic score. The true posterior has a Brier score of 0.103 and an expected logarithmic score of 0.330. What is the difference of the two logarithmic scores called, and which property does the calibration error lack?

### C2.

A reliability diagram has 15 bins, each drawn with a 95 % binomial interval. Two of the intervals miss the diagonal. If the classifier is calibrated, how probable is it that at least one interval misses, and that at least two do? At which level must each interval be drawn for the whole diagram to have a 5 % error rate?

### C3.

The regressor of the lab is trained on a simulation with a retrieval noise of 0.30 at the default scene. In the field the two cameras have a differential gain error of 0.3 % that the simulation did not contain. Compute the additional standard deviation of $F$ at the default scene and the factor by which the total exceeds the simulated value. How small would the differential gain error have to be for that factor to stay below 1.05, and how does that compare with the requirement derived in Week 1.6?
