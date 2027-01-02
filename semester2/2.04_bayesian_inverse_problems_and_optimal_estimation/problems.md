# Problems — Week 2.4

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.4`. Suggested time 1.5 h including the derivation of P2.

Unless told otherwise: default scene ($E_\text{in} = 480$, $E_\text{out} = 1200$, $d = 0.40$, $r = 0.40$, $F = 1.5$); noise of one pixel-frame $\sigma_\text{in} = 0.323$, $\sigma_\text{out} = 0.507$, which the FLD turns into $\sigma = 0.636$ ($\sigma^2 = 0.405$); assumed prior $F \sim \mathcal N(1, 1^2)$.

---

## Section A — this week

### P1. Optimal estimation of one number (completion)

The FLD value $y$ of one pixel-frame is a measurement of $F$ with $K = 1$ and noise variance $\sigma^2 = 0.405$.

(a) Complete: $\hat S = \big(\underline{\quad} + \underline{\quad}\big)^{-1} = \underline{\quad}$, a standard deviation of $\underline{\quad}$.
(b) Complete: $G = S_a/(S_a + \sigma^2) = 1/\underline{\quad} = \underline{\quad}$, so $A = \underline{\quad}$ and $d_s = \underline{\quad}$.
(c) Complete: for $y = 1.9$, $\hat F = 1 + \underline{\quad} \times \underline{\quad} = \underline{\quad}$.
(d) Complete: for a scene with $F = 1.5$ the smoothing error is $(\underline{\quad} - 1) \times \underline{\quad} = \underline{\quad}$, and the measurement error has standard deviation $\underline{\quad} \times \underline{\quad} = \underline{\quad}$.
(e) Over scenes drawn from the prior: $S_s = \underline{\quad}$, $S_m = \underline{\quad}$, and their sum is $\underline{\quad}$. Compare with (a).
(f) How many pixel-frames must be averaged before $A \ge 0.95$?

### P2. The error decomposition (goal and hint)

The measurement is $\mathbf y = \mathbf f(\mathbf x, \mathbf b) + \boldsymbol\epsilon$. The retrieval is $\hat{\mathbf x} = \mathbf x_a + G\big[\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b})\big]$, and $\mathbf f$ is linear in $\mathbf x$ and $\mathbf b$ over the ranges concerned, with Jacobians $K$ and $K_b$.

(a) Derive $\hat{\mathbf x} - \mathbf x = (A - I)(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon + GK_b(\mathbf b - \hat{\mathbf b})$ with $A = GK$.
(b) Give the covariance of each term, and state what has to be assumed about $\mathbf x$, $\mathbf b$ and $\boldsymbol\epsilon$.
(c) Show that for the optimal gain $G = \hat SK^\top S_\epsilon^{-1}$ and an ensemble of states with covariance $S_a$, the first two covariances add up to $\hat S$.
(d) Which term is a bias for one fixed scene? Which falls when pixels are averaged? Which is absent from $\hat S$?

*Hint.* Expand $\mathbf f(\mathbf x, \mathbf b) - \mathbf f(\mathbf x_a, \hat{\mathbf b})$ to first order. For (c), show first that $A - I = -\hat SS_a^{-1}$.

### P3. Two forms of the gain, and the FLD as a limit (bare)

(a) Show that $\hat SK^\top S_\epsilon^{-1} = S_aK^\top\big(KS_aK^\top + S_\epsilon\big)^{-1}$.
(b) Let $K$ be square and invertible and $S_a = \tau^2S_0$. Show that for $\tau \to \infty$: $G \to K^{-1}$, $A \to I$ and $\hat S \to K^{-1}S_\epsilon K^{-\top}$.
(c) For the two-band camera with state $(r, F)$, write $K$ and $K^{-1}$, and compute $u(F)$, $u(r)$ and their correlation for one pixel-frame.
(d) Explain the sign of the correlation in one sentence.

### P4. Counting what was measured (bare)

(a) With $\tilde K = S_\epsilon^{-1/2}KS_a^{1/2}$ and its singular values $\lambda_i$, show that $d_s = \sum_i\lambda_i^2/(1 + \lambda_i^2)$ and $H = \tfrac12\sum_i\log_2(1 + \lambda_i^2)$.
(b) An eight-channel instrument with state (reflectance, slope, fluorescence) has $\lambda = (278, 13.1, 2.36)$ for one pixel-frame. Compute $d_s$ and $H$. Compute both again for a hundred averaged pixel-frames.
(c) Two bands with the same three-element state have $\lambda = (133.3, 1.84)$ for one pixel-frame. Compute $d_s$, and its limit as the noise goes to zero. What does the retrieval return for the third element?

### P5. What the posterior covariance leaves out (bare)

Two-band camera, flat prior. Model parameters with **assumed** standard uncertainties: $\ln d$ to 0.1 %; a spectral shift of 2 pm since the depth was determined, with $\partial\ln d/\partial\delta = 0.37$ per nm; the height above the target to 5 m, with $\partial F/\partial h = 0.0092$ per metre.

(a) For $b = d$ and the forward model $L_\text{in} = r\,d\,E_\text{out}/\pi + F$, $L_\text{out} = rE_\text{out}/\pi + F$, write $K_b$ and show that the $F$-row of $GK_b$ is $rE_\text{out}/\big(\pi(1 - d)\big)$. Evaluate it, and relate it to $\partial F/\partial d$ of Week 1.7, sign included.
(b) Compute the model-parameter standard uncertainty of $F$ from the three parameters.
(c) After how many averaged pixel-frames has the measurement error fallen to that value?
(d) A plot of 1000 pixels in six frames shares $\mathbf b$. What does $\hat S$ report for the plot mean, and what is its standard uncertainty?
(e) The reflectance slope $a$ (per nm) enters as $r_\text{out} = r - 2.8\,a$. Treat it as a model parameter with $\hat a = 0$. Derive its entry of $GK_b$ and the error of $F$ for $a = 0.0002$ per nm. Why can it not be put into the state?

### P6. Beyond first order, and beyond pixels (bare)

(a) With the in-band filter at the depth minimum, the linearised retrieval has the error $e = c\,\delta^2 + \eta$, with $\delta \sim \mathcal N(0, \sigma_\delta^2)$ the spectral shift and $\eta \sim \mathcal N(0, s^2)$ independent noise. Derive mean, variance and third central moment of $e$. Evaluate mean, standard deviation and skewness for $c = 88$ nm$^{-2}$, $\sigma_\delta = 0.03$ nm, $s = 0.062$.
(b) From which $\lvert\delta\rvert$ on does $c\,\delta^2$ alone exceed $1.96\,s$, and in what fraction of cases does that happen?
(c) What do $K_b$ and $S_f$ say about $\delta$ at the minimum?
(d) A transect of $n = 200$ pixels is retrieved with $K = I$, noise $\sigma = 0.26$ per pixel and the prior $S_a = \sigma_a^2I$, $\sigma_a = 0.4$. Compute $d_s$. Each pixel is then divided into four, with four times the noise variance each. Compute $d_s$ again, and its limit for ever finer pixels. What does this say about a prior stated per pixel?

---

## Section C — cumulative (unlabelled)

### C1.

For the retrieval of P1, compute how often the 95 % credible interval contains the truth when the pixel's true value is $F = 3.0$. What is the answer averaged over pixels drawn from the prior?

### C2.

Both radiances of the default scene read 1 % high. Separately: the in-band radiance reads 0.5 % high and the continuum radiance 0.5 % low. Apply the $F$-row of $K^{-1}$ to each error. Which of the two singular values of $K$ governs each case?

### C3.

A map of $F$ is retrieved with a spatial prior, and the diagonal of its averaging kernel is 0.06 in the interior. Describe the retrieval in the vocabulary of partial pooling, and propose a check with held-out pixels and a proper scoring rule that would reveal a correlation length chosen too long.
