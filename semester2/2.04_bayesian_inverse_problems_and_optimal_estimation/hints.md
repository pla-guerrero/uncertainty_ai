# Hints — Week 2.4

## P1
1. It is the normal–normal update of Week 1.9: precisions add.
2. $1/0.405 = 2.469$ and the prior precision is 1. The gain is the prior variance over prior variance plus noise variance; with $K = 1$, $A = G$.
3. Smoothing error $= (A - 1)(F - x_a)$; measurement error $= G\epsilon$. For (f): $A = 1/(1 + \sigma^2/n)$.

## P2
1. $\mathbf f(\mathbf x, \mathbf b) - \mathbf f(\mathbf x_a, \hat{\mathbf b}) = K(\mathbf x - \mathbf x_a) + K_b(\mathbf b - \hat{\mathbf b})$.
2. Insert into the retrieval, subtract $\mathbf x$, and collect $(GK - I)(\mathbf x - \mathbf x_a)$. The covariance of $M\mathbf v$ is $M\,\mathrm{Cov}(\mathbf v)\,M^\top$.
3. $GK = \hat SK^\top S_\epsilon^{-1}K = \hat S(\hat S^{-1} - S_a^{-1})$. Then $S_s = \hat SS_a^{-1}\hat S$ and $S_m = \hat SK^\top S_\epsilon^{-1}K\hat S$.

## P3
1. Find a matrix identity of the form $K^\top S_\epsilon^{-1}(\,\cdot\,) = (\,\cdot\,)S_aK^\top$.
2. Both sides equal $K^\top S_\epsilon^{-1}KS_aK^\top + K^\top$. For (b), use the second form of the gain and let $S_\epsilon$ become negligible beside $KS_aK^\top$.
3. $K^{-1} = \dfrac{\pi}{E_\text{out} - E_\text{in}}\begin{pmatrix} -1 & 1 \\ E_\text{out}/\pi & -E_\text{in}/\pi \end{pmatrix}$; the covariance is $K^{-1}\,\mathrm{diag}(\sigma_\text{in}^2, \sigma_\text{out}^2)\,K^{-\top}$.

## P4
1. Substitute $\mathbf x = \mathbf x_a + S_a^{1/2}\mathbf z$: in the new variables the prior is $\mathcal N(0, I)$ and the noise is white.
2. $\hat S^{-1} = S_a^{-1/2}(I + \tilde K^\top\tilde K)S_a^{-1/2}$; a trace and a determinant do not change under a similarity transformation.
3. Averaging $N$ pixel-frames multiplies every $\lambda$ by $\sqrt N$. For (c): two rows give at most two non-zero singular values.

## P5
1. Only $L_\text{in}$ depends on $d$: $K_b = (rE_\text{out}/\pi,\ 0)^\top$.
2. The $F$-row of $K^{-1}$ is $(1, -d)/(1 - d)$. Contributions: $101.86 \times 0.001$, $101.86 \times 0.37 \times 0.002$, $0.0092 \times 5$, added in quadrature.
3. For (c): $0.636/\sqrt N$ equal to the answer of (b). For (e): only $L_\text{out}$ depends on $a$, through $-2.8\,a\,E_\text{out}/\pi$.

## P6
1. For $Z \sim \mathcal N(0, 1)$: $\mathbb E[Z^2] = 1$, $\mathbb V[Z^2] = 2$, third central moment of $Z^2$ equal to 8.
2. Mean $c\sigma_\delta^2$; variance $2c^2\sigma_\delta^4 + s^2$; third central moment $8c^3\sigma_\delta^6$ (the noise contributes none). Skewness is the third central moment over the variance to the power $3/2$.
3. For (d): with $K = I$ and diagonal covariances, $A = \sigma_a^2/(\sigma_a^2 + \sigma^2)$ for every pixel.

## C1
1. Week 1.9, coverage for a fixed truth: the posterior mean is biased by $(A - 1)(F - x_a)$ and scatters with $G\sigma$.
2. The interval covers when $\lvert 0.453\,Z - 0.576\rvert < 1.96 \times 0.537$.
3. That is $-1.05 < Z < 3.60$.

## C2
1. Week 1.6: common and differential mode.
2. A common relative error of $\mathbf y = K\mathbf x$ is a relative error of $\mathbf x$.
3. The differential error is multiplied by $(1.667 \times 62.6 + 0.667 \times 154.3)/2$.

## C3
1. Week 1.10: a partially pooled estimate is a weighted mean of the unit's own data and the group.
2. $A_{ii}$ is the weight of the pixel's own measurement.
3. Predict each held-out pixel from the others and score the predictive distributions; look at where the score is worst.
