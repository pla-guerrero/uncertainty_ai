# Hints — Week 3.3

## P1
1. $w = \mu + s\varepsilon$; $\hat\nabla_\mu = g(w) + \mu/s_0^2$; $\hat\nabla_s = g(w)\,\varepsilon + s/s_0^2 - 1/s$.
2. $\rho = \log(e^s - 1)$ and $ds/d\rho = 1/(1 + e^{-\rho}) = 1 - e^{-s}$.
3. Exact: $\nabla_\mu\mathcal F = \Lambda\mu - 320$ and $\nabla_s\mathcal F = \Lambda s - 1/s$ with $\Lambda = 401$. One weight: the family contains the posterior.

## P2
1. $\partial\theta_i/\partial\mu_i = 1$ and $\partial\theta_i/\partial s_i = \varepsilon_i$. Differentiate $\log q = \sum_i[-\log s_i - (\theta_i - \mu_i)^2/2s_i^2]$ with respect to $\theta_i$, $\mu_i$ and $s_i$ separately, then set $\theta_i - \mu_i = s_i\varepsilon_i$.
2. Prior term: $\mathbb E[\mu_i + s_i\varepsilon_i] = \mu_i$ and $\mathbb E[(\mu_i + s_i\varepsilon_i)\varepsilon_i] = s_i$. For (c): apply Stein's lemma to $h = g_i$ as a function of $\theta_i$.
3. For (d): $s_i = \Lambda_{ii}^{-1/2}$; variance of $\alpha + \beta L$ is $s_\alpha^2 + L^2s_\beta^2$ under $q$ and $V_{\alpha\alpha} + 2LV_{\alpha\beta} + L^2V_{\beta\beta}$ exactly, with $V_{\alpha\beta} = -0.912 \times 35.1 \times 0.332$.

## P3
1. At $\mu = m$: $w - m = s\varepsilon$, so $\ell' = \lambda s\varepsilon$ and $\ell = c + a\varepsilon^2$.
2. Variance of $(c + a\varepsilon^2)\varepsilon/s$: expand the square and use the moments. With a baseline, $c$ is replaced by $c - b$.
3. For (e): split $\sum_j\varepsilon_j^2$ into $\varepsilon_i^2$ and the rest, $S$, which is independent of $\varepsilon_i$ with mean $D - 1$ and variance $2(D - 1)$. Only the fluctuation of $S$ survives the best baseline.

## P4
1. The two terms of the update are independent: $\mathbb V_{k+1} = (1 - \epsilon\lambda/2)^2\,\mathbb V_k + \epsilon$.
2. $1 - (1 - \epsilon\lambda/2)^2 = \epsilon\lambda(1 - \epsilon\lambda/4)$. For (b): $(1 - 0.00025)^{4000} \approx e^{-1}$.
3. For (d): the per-observation gradient is $(w - y_n)/\sigma^2$, with variance $1/\sigma^2$ over the data; a sum of $B$ draws scaled by $N/B$ has variance $N^2/B\sigma^2$. The extra term in the recursion is $\epsilon^2c/4$.

## P5
1. $\mathbb E_z(y - zwx)^2 = (1 - p)(y - wx)^2 + p\,y^2$.
2. Mean prediction $(1 - p)\hat wx$; variance $p(1 - p)\hat w^2x^2$.
3. Posterior variance of $w$: $\sigma^2/\sum x_n^2$. Set $p(1 - p)\hat w^2$ equal to it.

## P6
1. Normal–normal update of Week 1.9 with the analyst's numbers: $V_a = (1/\tau_a^2 + 1/\sigma^2)^{-1}$, $m = V_a\bar y/\sigma^2$.
2. $\theta - m = (1 - V_a/\sigma^2)\,\theta - (V_a/\sigma^2)\,\bar e$, and $1 - V_a/\sigma^2 = V_a/\tau_a^2$.
3. Expected log score of $\mathcal N(m, v')$ when the error has variance $E$: $\tfrac12\log 2\pi v' + E/2v'$.

## C1
1. Week 1.11: logarithmic score of a normal forecast, $\log s + (y - m)^2/2s^2$ plus a constant.
2. The scores are equal where $\log(0.36/0.22) = \tfrac12(y - m)^2(1/0.22^2 - 1/0.36^2)$.
3. (b) is $\mathrm{KL}\big(\mathcal N(0, 0.36^2)\,\|\,\mathcal N(0, 0.22^2)\big)$. For (c) replace $(y - m)^2$ by its mean, $0.13^2$.

## C2
1. The estimate scatters with $\sigma/\sqrt N$; the interval has a fixed half-width.
2. Coverage $= 2\Phi\big(1.96\sqrt{N/40}\big) - 1$.
3. Week 1.11: calibration is not the only requirement; think of sharpness.

## C3
1. Week 1.14: the factorised optimum has the conditional variances $1/\Lambda_{ii}$.
2. Each input is correlated with one other only, so the conditional variance is $1 - \rho^2$ times the marginal.
3. With independent inputs every standard uncertainty is scaled by the same factor, so $u(F)$ is 1.03 times that factor. The mean of two correlated relative errors has variance $u^2(1 + \rho)/2$.
