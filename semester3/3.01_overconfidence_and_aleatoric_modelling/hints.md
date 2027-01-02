# Hints — Week 3.1

## P1
1. $\partial\ell/\partial\mu = (\mu - y)/\sigma^2$ and $\partial\ell/\partial s = \tfrac12\big(1 - (y - \mu)^2/\sigma^2\big)$, with $\sigma^2 = 0.16$.
2. The β-NLL factor is $\sigma^{2\beta}$: $\sigma$ for $\beta = \tfrac12$, $\sigma^2$ for $\beta = 1$. The weight per unit residual is $1/\sigma^2$.
3. For (e): the variance output settles at the expected squared residual, $\sigma_t^2 + b^2 = 0.089^2 + 0.60^2$.

## P2
1. Differentiate $\tfrac12 s + \tfrac12(y - \mu)^2e^{-s}$ with respect to $\mu$ and to $s$; then take expectations using $\mathbb E[y] = m$.
2. $\mathbb E(y - \mu)^2 = \sigma_t^2 + b^2$ because the cross term $2b\,\mathbb E\varepsilon$ vanishes.
3. Differentiate $b/(\sigma_t^2 + b^2)$ with respect to $b$ to find its maximum. Then try $\tfrac12\log(\sigma_t^2 + b^2)$ and $\sqrt{\sigma_t^2 + b^2}$ as candidates for (c) and (d).

## P3
1. For a fitted point, $b \ll \sigma_t$, the flow is $db/dt = -\lambda\,\sigma_t^{2\beta - 2}\,b$: that defines the time constant.
2. Separate the variables: $d\tau = -(1 + u^2)^{1 - \beta}\,u^{-1}\,du$. For $\beta = 0$ the integrand is $1/u + u$.
3. For (c), differentiate the stated antiderivative: $\dfrac{d}{du}\operatorname{arsinh}(1/u) = -\dfrac{1}{u\sqrt{1 + u^2}}$.

## P4
1. Write the cross-entropy of one point as $-a\,z_y + \log\sum_k e^{az_k}$ and differentiate with respect to $a$.
2. The derivative is $-\sum_{k \ne y}p_k\,(z_y - z_k)$. For two classes the confidence is the logistic function of the margin.
3. Calibration at 0.80 needs a scaled margin of $\log(0.8/0.2) = \log 4$.

## P5
1. The variance of $\sum w_iy_i/\sum w_i$ with independent $y_i$ is a sum of $w_i^2\sigma_i^2$ over $(\sum w_i)^2$.
2. Cauchy–Schwarz on $\sum w_i = \sum (w_i\sigma_i)(1/\sigma_i)$, or a Lagrange multiplier.
3. With two equal groups and $\rho = \sigma_1/\sigma_2$: efficiency $(1 + \rho)^2/\big(2(1 + \rho^2)\big)$ for $\beta = \tfrac12$ and $4/\big((1 + \rho^2)(1 + \rho^{-2})\big)$ for $\beta = 1$.

## P6
1. "Aleatoric" is the mean of the $\hat\sigma^2$; "epistemic" is the variance of the means (divide by 5, not 4).
2. For (b): each settled variance is $0.09^2 + 0.30^2$; identical means have zero variance.
3. For (c): follow $\iota$ through $\text{DN} \to L \to F$ in each band. For (d): a difference of two means of eight; the standard error of a slope is the error's standard deviation over $\mathrm{sd}(\iota)\sqrt n$, with $\mathrm{sd}(\iota) = 3/\sqrt{12}$.

## C1
1. Week 1.11: the expected log score of $\mathcal N(\mu, v)$ when the outcome has mean squared deviation $v$ from $\mu$ is $\tfrac12\log(2\pi v) + \tfrac12$.
2. The difference is $\tfrac12\log\big(1 + b^2/\sigma_t^2\big)$. The information in one fair binary variable is at most $\log 2$.
3. The two components are 9.4 noise standard deviations apart: they do not overlap, and the mutual information is $\log 2$ to four decimals.

## C2
1. Week 1.5: temporal variance $KS + \sigma_r^2$; fixed pattern $(pS)^2$, the same in every frame.
2. The variance output converges to the total variance of the pixel values around the common mean.
3. Averaging divides the temporal part by fifty and leaves the fixed part.

## C3
1. Week 1.7: $\partial F/\partial d = (F - L_\text{out})/(1 - d)$. Evaluate it for the canopy: $L_\text{out} = 0.5 \times 1200/\pi + 1.5$.
2. 0.5 % of $d = 0.40$ is 0.002.
3. Every label shifts by the same amount: the network cannot tell a shifted label from a different truth.
