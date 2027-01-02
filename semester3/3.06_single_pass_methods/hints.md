# Hints — Week 3.6

## P1
1. $\mathbb E[\sigma^2] = \beta/(\alpha - 1)$; the mean's variance is that divided by $\upsilon$.
2. $\nu = 2\alpha$, $c = \beta(1 + \upsilon)/\upsilon\alpha$, variance $c\,\nu/(\nu - 2)$.
3. Keep $\beta(1 + \upsilon)/\upsilon$ fixed. The share is $1/(1 + \upsilon)$.

## P2
1. $y \mid \sigma^2 \sim \mathcal N\big(\gamma, \sigma^2(1 + 1/\upsilon)\big)$.
2. $\int_0^\infty t^{-A - 1}e^{-B/t}dt = \Gamma(A)B^{-A}$ with $A = \alpha + \tfrac12$. Then pull $\beta$ out of the bracket.
3. Compare $(1 + e^2/2q\beta)$, $q = (1 + \upsilon)/\upsilon$, with $(1 + e^2/\nu c)$. For (c) count what the result depends on.

## P3
1. $y_k = \mu + e_k$ with $e_1, e_2, \mu$ uncorrelated.
2. Solve $1/(1 + \upsilon) = 0.80$.
3. Think of the distribution of $F$ over the canopy. Week 1.10: between-group variance.

## P4
1. The loss sees $\upsilon$ and $\beta$ only through $\log\beta + \log(1 + \upsilon) - \log\upsilon$. Differentiate with respect to $\log\upsilon$.
2. On the final curve $\beta = c\alpha\,\upsilon/(1 + \upsilon)$. Insert it into $I$.
3. Rate times time. Is $N$ in the rate?

## P5
1. $y - f = (y - m) - b$; the cross term has mean zero because the new $y$ is independent of the fit.
2. Condition E: the variance head settles at noise plus squared misfit.
3. On which data was the error model trained?

## P6
1. $(1 - \kappa)^L$ and $(1 + \kappa)^L$.
2. Set $(Ns^2/\sigma^2)\,e^{-\Delta^2/\ell^2} = \tfrac12$ for the hidden distance $\Delta$, then divide by the smallest expansion.
3. Which $g$ with Lipschitz constant 1 cancels $x$?

## C1
1. For a parametric model far from its prior, posterior variance is proportional to $1/N$.
2. Two networks trained on disjoint halves give two estimates of the same function.
3. Compare the variance of their difference with what the epistemic output claims.

## C2
1. Variance of the mean of $n$ values with a common part $v_c$ and an independent part $v_i$: $v_c + v_i/n$.
2. Share 1/3 of 3, and 1/11 of 3.
3. What does a score of one pixel at a time depend on?

## C3
1. $\delta\hat F$ for a retrieval with nominal $d_0$ when the true value is $d_0 + \Delta$: insert $L_\text{in} = F + (d_0 + \Delta)(L_\text{out} - F)$.
2. $\delta\hat F = \Delta\,(L_\text{out} - F)/(1 - d_0)$, and $L_\text{out} - F = rE_\text{out}/\pi$.
3. Are the inputs unusual? What does a non-fluorescent target tell you (Week 1.7)?
