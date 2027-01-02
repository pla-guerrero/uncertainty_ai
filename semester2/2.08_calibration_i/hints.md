# Hints — Week 2.8

## P1
1. $\widehat{\mathrm{ECE}} = \sum_b (n_b/n)\,\lvert\bar y_b - \bar p_b\rvert$; here every weight is $\tfrac14$.
2. With one bin the gaps are averaged *before* the absolute value is taken: the mean forecast is 0.475.
3. $\sqrt{0.1 \times 0.9/100} = 0.030$ and $\sqrt{0.3 \times 0.7/100} = 0.046$. The expected absolute value of a centred normal variable is 0.798 standard deviations. For (d), subtract the mean variance from the mean squared gap.

## P2
1. Given the counts, the gap of bin $b$ is a mean of $n_b$ independent terms $Y_i - P_i$. Find its mean and variance for a calibrated forecaster (law of total variance).
2. $\mathbb E\lvert\text{gap}_b\rvert = 0.798\,\sigma_b/\sqrt{n_b}$; weight by $n_b/n$ and put $n_b = nw_b$. For (b), $w_b = 1/B$ and $\frac1B\sum_b\sigma_b \to \int_0^1\sqrt{p(1 - p)}\,dp$.
3. For (c), substitute $u = (x - \Delta)/\tau$ and split at $u = -\Delta/\tau$. For (d), $\mathbb E\hat\Delta_b^2 = (\mathbb E\hat\Delta_b)^2 + \mathbb V\hat\Delta_b$, and $\frac{n_b}{n}\cdot\frac{s_b^2}{n_b} = \frac{s_b^2}{n}$.

## P3
1. Write the score of one case as $A(\beta) - \beta z_y$ with $A(\beta) = \log\sum_j e^{\beta z_j}$.
2. $A'$ is the mean of $z$ under $\mathrm{softmax}(\beta\mathbf z)$ and $A''$ its variance. For two classes use logits $(0, z)$.
3. For (c), every case has the same $\lvert z\rvert$, so the likelihood equation reduces to $\mathrm{sigmoid}(2\beta) = 0.75$.

## P4
1. For a common covariance $\Sigma$ the log-odds are $b + (\mathbf m_1 - \mathbf m_0)^\top\Sigma^{-1}(\mathbf x - \bar{\mathbf m})$. Naive Bayes uses $\sigma^2 I$ in place of $\Sigma$.
2. $\mathbf 1$ is an eigenvector of the equicorrelation matrix, with eigenvalue $\sigma^2(1 + (K - 1)\rho)$.
3. Invert: $z^\ast = z/(1 + \rho) + b\rho/(1 + \rho)$. For (d), compare the value of this map at $z = 0$ with that of $z/T$. For (e), evaluate $\mathrm{sigmoid}(b/T)$.

## P5
1. Walk from left to right keeping a list of blocks (mean, size). After adding a value, merge the last two blocks while the earlier mean exceeds the later one.
2. After the third value the blocks are $\{0\}$ and $\{1, 0\}$ with mean $\tfrac12$; the fourth value joins the second block.
3. Final blocks: $\{0\}$, $\{1, 0, 0\}$, $\{1, 1, 0\}$, $\{1, 1\}$. For (c), think of a Beta(1, 1) prior on the frequency of a block.

## P6
1. The logarithmic score of one case is $\log s + z_i^2/(2s^2)$ plus terms without $s$.
2. Before rescaling, the interval has half-width $1.645\sigma$ and the error has standard deviation $1.39\sigma$: coverage $2\Phi(1.645/1.39) - 1$.
3. For (c), coverage $2\Phi(1.645 \times \text{ratio}) - 1$. For (d), given the outcome $y$ each member lies above it with probability $1 - \Phi(sy)$, independently. For (e), outcome and ensemble mean are independent.

## C1
1. Week 1.11: the entropy of a score is the expected score of the truthful forecast.
2. Brier entropy of a Bernoulli(0.3): $0.3 \times 0.7$. Shannon entropy: $-0.3\log 0.3 - 0.7\log 0.7$.
3. The gap between two calibrated forecasters under the logarithmic score is the mutual information between what one of them uses and the outcome.

## C2
1. Each interval misses with probability 0.05 under calibration; treat the bins as independent.
2. $\mathbb P(\text{none}) = 0.95^{15}$; $\mathbb P(\text{exactly one}) = 15 \times 0.05 \times 0.95^{14}$.
3. Bonferroni (Week 1.4): $0.05/15$ per interval.

## C3
1. Week 1.6: $\delta F = \tfrac{A + B}{2}\varepsilon_d$ with $(A + B)/2 = 103.61$.
2. Independent errors add in quadrature: $\sqrt{0.30^2 + 0.311^2}$.
3. Solve $\sqrt{0.30^2 + x^2} = 1.05 \times 0.30$ for $x$, then divide by 103.61.
