# Hints — Week 2.2

## P1
1. Result 1 under M2: $\sigma_n^2/N + \sigma_s^2\bar\rho + \sigma_c^2$.
2. $\sigma_n^2 = 0.09$, $\sigma_s^2 = 0.0225$, $\sigma_c^2 = 0.0009$.
3. Effective numbers: $1/\bar\rho$ for the structured component; (per-pixel variance)/(variance of the mean) for the plot.

## P2
1. Subtract the means first; then the variance is the expectation of a product of two sums.
2. With equal correlations: $N$ terms $\sigma^2$ and $N(N-1)$ terms $r\sigma^2$. A variance cannot be negative.
3. For (c): two pixels share only the common part, so $r = \sigma_c^2/0.1134$.

## P3
1. $\sum_i\sum_j\phi^{\lvert i-j\rvert} = N + 2\sum_{k=1}^{N-1}(N-k)\phi^k$: lag $k$ occurs $N - k$ times in each direction.
2. $\sum_{k=1}^{N-1}\phi^k = \phi(1-\phi^{N-1})/(1-\phi)$ and $\sum_{k=1}^{N-1}k\phi^k = \phi\big(1 - N\phi^{N-1} + (N-1)\phi^N\big)/(1-\phi)^2$.
3. For (c): twice the spacing means $\phi^2$ in place of $\phi$.

## P4
1. Expand $\tfrac12\mathbb E[(Z(s+h) - Z(s))^2]$ with the mean subtracted.
2. For $h > 0$: $\gamma(h) = \sigma_n^2 + \sigma_s^2(1 - e^{-h/a})$. For (c): nugget$/N$ + partial sill $\times\bar\rho$.
3. For (d): $\sum(Z_i - \bar Z)^2 = \sum(Z_i - \mu)^2 - N(\bar Z - \mu)^2$, and Result 1 for the last term.

## P5
1. Write each estimator's error as a combination $v_1Z_1 + v_2Z_2 + v_3Z_3$; its variance is $\mathbf v^\top C\,\mathbf v$.
2. For (b): $\bar{\mathbf k}$ is the covariance of each observed pixel with $T$: $(1.75/3,\ 2/3)$. Solve $K_{oo}\mathbf w = \bar{\mathbf k}$. Or predict $Z_3$ from $Z_2$ alone: the chain is Markov.
3. For (c): put $w_2 = w$, $w_1 = 1 - w$ and minimise the quadratic in $w$.

## P6
1. Result 4 with the interior row of $P$: $P_{ii} = (1+\phi^2)/(1-\phi^2)$, $P_{i,i\pm1} = -\phi/(1-\phi^2)$.
2. Given the nearest retained pixel on each side, nothing farther matters. Condition on two values with covariance matrix $\begin{pmatrix}1 & \phi^{2k}\\ \phi^{2k} & 1\end{pmatrix}$ and covariances $(\phi^k, \phi^k)$ with the target.
3. The diagonal of $K_{ff} - Q_{ff}$ is the variance of the pixel given the inducing values: the formula of (b) with $k = 3$. The trace term is half of it over the noise variance.

## C1
1. Week 1.6: $\delta F = F\varepsilon_c + \tfrac{A+B}{2}\varepsilon_d$ with $\varepsilon_c = (e_\text{in} + e_\text{out})/2$, $\varepsilon_d = e_\text{in} - e_\text{out}$.
2. $\mathbb V[\varepsilon_c] = u^2(1+r)/2$, $\mathbb V[\varepsilon_d] = 2u^2(1-r)$, and the two are uncorrelated.
3. $F = 1.5$, $(A+B)/2 = 103.61$.

## C2
1. Week 1.9, section on a wrong noise level: coverage $2\Phi(1.96\,s/\sigma) - 1$ when $s$ is stated and $\sigma$ is true.
2. Expected log density of $\mathcal N(0, s^2)$ under $\mathcal N(0, \sigma^2)$: $-\tfrac12\log(2\pi s^2) - \sigma^2/2s^2$.
3. The difference is $\sigma^2/2s^2 - \tfrac12 - \log(\sigma/s)$.

## C3
1. The bootstrap of Week 1.3 treats the resampled units as independent and identically distributed.
2. It converges to $s/\sqrt N$ with $s$ the scatter of the pixels about their own mean: use P4(d) at plot scale.
3. Resample what is independent: blocks larger than the range; flights with separate calibrations.
