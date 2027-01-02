# Solutions — Week 2.4

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** $A = I - \hat SS_a^{-1}$, so $A = I$ exactly when the prior carries no weight and $K$ has full column rank. It says that every departure of the state from $\mathbf x_a$ is returned in full and that nothing of the prior is mixed into the result. It says nothing about what the retrieval adds to the truth. For the two-band camera $G = K^{-1}$ has an $F$-row of length 1.8, which turns the radiance noise into 0.64 per pixel-frame, 42 % of the signal, and a gain of 102 on a relative error of the band depth. An ill-conditioned $K$ gives a perfect averaging kernel and a useless noise level; a strong and correct prior gives a poor averaging kernel and a small error. $A$ describes how the retrieval treats the truth; $S_m$ and $S_f$ describe what it adds, and they have to be reported beside it.

**Section 5.** Five conditions. (1) The forward model is linear over the range between prior mean and truth. (2) $S_\epsilon$ is the covariance of the noise. (3) The true states scatter around $\mathbf x_a$ with covariance $S_a$, and the gain is the optimal one for it. (4) The model parameters are exact. (5) The forward model is the physics. With two bands and two unknowns the fit is exact for any data: there are no residuals, so nothing in the retrieval itself tests (2), (4) or (5). What can be checked from the camera's data: the noise covariance, from the scatter between frames (Week 1.5); the prior, by comparing it with the distribution of retrieved values over many pixels, less the noise. The model parameters need an external fact. A non-fluorescent reference in the scene is one: there the retrieval must return zero, and what it returns is $GK_b(\mathbf b - \hat{\mathbf b})$ (Week 1.7).

---

## P1

(a) $\hat S = (2.469 + 1)^{-1} = 0.288$; standard deviation 0.537.

(b) $G = 1/1.405 = 0.712$; $A = 0.712$; $d_s = 0.712$.

(c) $\hat F = 1 + 0.712 \times 0.9 = 1.641$.

(d) Smoothing error $(0.712 - 1) \times 0.5 = -0.144$. Measurement error: $0.712 \times 0.636 = 0.453$. For this scene the root-mean-square error is $\sqrt{0.144^2 + 0.453^2} = 0.475$, below the 0.537 of (a), because 1.5 is closer to the prior mean than a typical scene of the prior.

(e) $S_s = (1 - 0.712)^2 \times 1 = 0.083$, $S_m = 0.453^2 = 0.205$, sum 0.288: equal to $\hat S$, as Result 3 (iii) requires.

(f) $A = 1/(1 + 0.405/N) \ge 0.95$ needs $N \ge 0.405 \times 19 = 7.7$: eight pixel-frames.

## P2

(a) By linearity, $\mathbf f(\mathbf x, \mathbf b) - \mathbf f(\mathbf x_a, \hat{\mathbf b}) = K(\mathbf x - \mathbf x_a) + K_b(\mathbf b - \hat{\mathbf b})$, so $\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b}) = K(\mathbf x - \mathbf x_a) + K_b(\mathbf b - \hat{\mathbf b}) + \boldsymbol\epsilon$. Then

$$\hat{\mathbf x} - \mathbf x = (\mathbf x_a - \mathbf x) + GK(\mathbf x - \mathbf x_a) + GK_b(\mathbf b - \hat{\mathbf b}) + G\boldsymbol\epsilon = (A - I)(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon + GK_b(\mathbf b - \hat{\mathbf b}) .$$

(b) Assume $\mathbf x$, $\boldsymbol\epsilon$ and $\mathbf b$ mutually independent, with $\mathrm{Cov}(\mathbf x) = S_\text{ens}$ around $\mathbf x_a$, $\mathrm{Cov}(\boldsymbol\epsilon) = S_\epsilon$, and $\mathrm{Cov}(\mathbf b) = S_b$ around $\hat{\mathbf b}$. Then $S_s = (A - I)S_\text{ens}(A - I)^\top$, $S_m = GS_\epsilon G^\top$, $S_f = GK_bS_bK_b^\top G^\top$, and the total is their sum.

(c) $GK = \hat SK^\top S_\epsilon^{-1}K = \hat S(\hat S^{-1} - S_a^{-1}) = I - \hat SS_a^{-1}$, so $A - I = -\hat SS_a^{-1}$. Then $S_s = \hat SS_a^{-1}S_aS_a^{-1}\hat S = \hat SS_a^{-1}\hat S$ and $S_m = \hat SK^\top S_\epsilon^{-1}S_\epsilon S_\epsilon^{-1}K\hat S = \hat SK^\top S_\epsilon^{-1}K\hat S$. Their sum is $\hat S(S_a^{-1} + K^\top S_\epsilon^{-1}K)\hat S = \hat S$.

(d) The smoothing error is a bias for a fixed scene and a variance only over an ensemble of scenes. The measurement error falls as $1/\sqrt N$. The model-parameter error is absent from $\hat S$, and it is the same for all pixels that share $\mathbf b$. The smoothing error is in $\hat S$ only to the extent that $S_a$ is the covariance of the real ensemble.

## P3

(a) $K^\top S_\epsilon^{-1}(KS_aK^\top + S_\epsilon) = K^\top S_\epsilon^{-1}KS_aK^\top + K^\top = (K^\top S_\epsilon^{-1}K + S_a^{-1})S_aK^\top$. Multiply from the left by $\hat S = (K^\top S_\epsilon^{-1}K + S_a^{-1})^{-1}$ and from the right by $(KS_aK^\top + S_\epsilon)^{-1}$.

(b) $G = S_0K^\top(KS_0K^\top + S_\epsilon/\tau^2)^{-1} \to S_0K^\top K^{-\top}S_0^{-1}K^{-1} = K^{-1}$. Hence $A = GK \to I$, and $\hat S = (K^\top S_\epsilon^{-1}K + S_0^{-1}/\tau^2)^{-1} \to K^{-1}S_\epsilon K^{-\top}$.

(c) $K = \begin{pmatrix} 152.8 & 1 \\ 382.0 & 1 \end{pmatrix}$, $K^{-1} = \begin{pmatrix} -0.004363 & 0.004363 \\ 1.667 & -0.667 \end{pmatrix}$; the first row is $\pi/(E_\text{out} - E_\text{in})$ times $(-1, 1)$. $u^2(F) = 1.667^2 \times 0.323^2 + 0.667^2 \times 0.507^2 = 0.290 + 0.114$: $u(F) = 0.636$. $u(r) = 0.004363\sqrt{0.323^2 + 0.507^2} = 0.0026$. Covariance $-0.004363\,(1.667 \times 0.323^2 + 0.667 \times 0.507^2) = -0.00151$; correlation $-0.90$.

(d) The continuum radiance, $rE_\text{out}/\pi + F$, is the well-measured combination: a noise draw that raises the retrieved $F$ must lower the retrieved $r$ to keep it fixed.

## P4

(a) With $\mathbf x = \mathbf x_a + S_a^{1/2}\mathbf z$ and $\tilde{\mathbf y} = S_\epsilon^{-1/2}(\mathbf y - K\mathbf x_a) = \tilde K\mathbf z + \tilde{\boldsymbol\epsilon}$, prior and noise are standard normal. $\hat S^{-1} = S_a^{-1/2}(I + \tilde K^\top\tilde K)S_a^{-1/2}$, so $A = \hat SK^\top S_\epsilon^{-1}K = S_a^{1/2}(I + \tilde K^\top\tilde K)^{-1}\tilde K^\top\tilde K\,S_a^{-1/2}$. The trace is unchanged by the similarity transformation, and $(I + \tilde K^\top\tilde K)^{-1}\tilde K^\top\tilde K$ has eigenvalues $\lambda_i^2/(1 + \lambda_i^2)$. Likewise $\lvert S_a\hat S^{-1}\rvert = \lvert I + \tilde K^\top\tilde K\rvert = \prod(1 + \lambda_i^2)$.

(b) $d_s = 0.99999 + 0.99421 + 0.84778 = 2.842$. $H = \tfrac12(16.24 + 7.43 + 2.72) = 13.19$ bits. A hundred pixel-frames multiply every $\lambda$ by 10: $d_s = 2.998$ and $H = 23.04$ bits. The degrees of freedom saturate at 3; the information keeps growing by $\log_2 10 = 3.3$ bits per measured pattern.

(c) $d_s = 0.99994 + 0.77198 = 1.772$, with the limit 2. A matrix with two rows has at most two non-zero singular values: one pattern of the three-element state is never measured. Along that pattern the retrieval returns the prior. The retrieved slope and the retrieved fluorescence are then a division of one measured number between two unknowns, in proportion to their prior variances and sensitivities.

## P5

(a) Only $L_\text{in}$ depends on $d$: $K_b = (rE_\text{out}/\pi,\ 0)^\top = (152.8, 0)^\top$. The $F$-row of $G = K^{-1}$ is $(1, -d)/(1 - d)$, so the entry is $rE_\text{out}/\big(\pi(1 - d)\big) = 152.8/0.6 = 254.6$, or $d \times 254.6 = 101.86$ per unit of $\ln d$. The error is $+254.6\,(d - \hat d)$: a true depth above the assumed one gives too much $F$. Week 1.7 had $\partial\hat F/\partial\hat d = -254.6$, the derivative with respect to the assumed depth. An assumed depth that is too high is a true depth that is too low: the same statement.

(b) $101.86 \times 0.001 = 0.102$; $101.86 \times 0.37 \times 0.002 = 0.075$; $0.0092 \times 5 = 0.046$. In quadrature: 0.135.

(c) $(0.636/0.135)^2 = 22$ pixel-frames.

(d) $\hat S$ reports $0.636/\sqrt{6000} = 0.0082$. The standard uncertainty is $\sqrt{0.0082^2 + 0.135^2} = 0.135$, 16 times larger.

(e) Only $L_\text{out}$ depends on $a$: $K_b = (0,\ -2.8\,E_\text{out}/\pi)^\top = (0, -1069.5)^\top$. With the $F$-row $(1.667, -0.667)$: $+713$ per unit of $a$, and $+0.143$ for $a = 0.0002$ per nm, the bias of Week 1.7. In the state it would be a third unknown for two measurements: $K$ then has a null vector, the data say nothing along it, and the "retrieved" slope would be the prior. The honest place for it is $\mathbf b$, with an $S_b$ taken from knowledge of canopy spectra.

## P6

(a) With $Z = \delta/\sigma_\delta$: $\mathbb E[Z^2] = 1$, $\mathbb V[Z^2] = 2$, third central moment 8. Hence $\mathbb E[e] = c\sigma_\delta^2$, $\mathbb V[e] = 2c^2\sigma_\delta^4 + s^2$, and the third central moment is $8c^3\sigma_\delta^6$ (symmetric noise adds none). Numbers: $c\sigma_\delta^2 = 0.0792$; variance $2 \times 0.0792^2 + 0.062^2 = 0.01639$, standard deviation 0.128; skewness $8 \times 0.0792^3/0.01639^{3/2} = 1.89$. The retrieval reports a standard deviation of 0.062 and no bias.

(b) $c\,\delta^2 > 1.96 \times 0.062 = 0.122$ for $\lvert\delta\rvert > 0.037$ nm, which is $1.24\,\sigma_\delta$: 22 % of cases. In a fifth of the cases the reported interval misses because of the shift alone, always on the same side. (With the noise included, numerical integration gives a coverage of 73 %; the lab finds 78 % over scenes drawn from the prior.)

(c) At the minimum $\partial d/\partial\delta = 0$, so $K_b = 0$ and $S_f = 0$: the first-order analysis reports no sensitivity to the shift. The error is second order and one-sided, because the depth rises on both sides of the minimum.

(d) $d_s = 200 \times 0.16/(0.16 + 0.0676) = 140.6$. With four sub-pixels: $800 \times 0.16/(0.16 + 0.2704) = 297.4$. Limit: $n\sigma_a^2/\sigma^2 = 473$. The same light has been recorded, and the count of "measured quantities" has more than doubled, because the prior changed: it gives the mean over one original pixel the variance $\sigma_a^2/4$ instead of $\sigma_a^2$. A per-pixel prior is a statement about a grid. A prior for a field must be stated for the function, with a correlation length in physical units; then refining the grid changes nothing.

---

## C1

The posterior mean is biased by $(0.712 - 1) \times 2 = -0.576$ and scatters with $0.453$; the interval half-width is $1.96 \times 0.537 = 1.052$. It covers when $\lvert 0.453\,Z - 0.576\rvert < 1.052$, that is for $-1.05 < Z < 3.60$: 85 %. Averaged over the prior: 95 % exactly (Week 1.9). The smoothing error is what the fixed-truth coverage of Week 1.9 looks like in a retrieval.

## C2

Common: $K^{-1}(0.01\,\mathbf y) = 0.01\,\mathbf x$, so $F$ is 0.015 high, 1 % of $F$. The error vector $(0.63, 1.54)$ lies almost entirely along the first singular direction (singular value 411); its component along the second is 0.008. Differential: $(1.667 \times 62.6 + 0.667 \times 154.3)/2 \times 0.01 = 1.04$, 69 % of $F$. The error vector $(0.31, -0.77)$ has a component of 0.58 along the second singular direction, $(1, -d)/\sqrt{1 + d^2}$, and the error of $F$ is that component times $1/0.557$. Every error of $F$ arises this way, because the second right singular vector is the $F$ axis to within 0.4 %. In relative units (each radiance divided by its value) the two singular directions are $(1, 1)/\sqrt2$ and $(1, -1)/\sqrt2$ to within 1 %: the common and differential modes of Week 1.6.

## C3

Each retrieved pixel is a weighted mean: weight $A_{ii} = 0.06$ on its own measurement and 0.94 spread over its neighbours through the row of $A$. That is partial pooling (Week 1.10) with a pool that is local and weighted by distance; $1 - A_{ii}$ is the shrinkage factor, and $d_s = \sum_iA_{ii}$ is the effective number of parameters. Check: leave out blocks of pixels (single pixels are predicted too easily by their neighbours, Week 2.2), predict them from the rest, and score the predictive distributions with the logarithmic score or the CRPS (Week 1.11). A correlation length that is too long shows as poor scores concentrated where the field changes quickly, and as a probability integral transform that is not uniform there: the predictive intervals are too narrow around a value pulled towards the surroundings. The evidence used in the lab makes the same comparison in one number; the held-out score shows where the prior fails.
