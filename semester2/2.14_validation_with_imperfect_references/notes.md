# Week 2.14 — Validation with imperfect references

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $x$, $y$ two measurements of the same quantity (in sections 3–4, $x$ is the reference and $y$ the product); $\xi_i$ the true abscissa of point $i$; $\delta_i$, $\epsilon_i$ the errors of $x_i$ and $y_i$, with standard deviations $\sigma_{x,i}$, $\sigma_{y,i}$ and correlation $r_i$; $\kappa$ the reliability ratio; $\lambda = \sigma_\epsilon^2/\sigma_\delta^2$; $W_i$ York's weight; $T$ the unknown truth of triple collocation, $x_j = \alpha_j + \beta_jT + \varepsilon_j$ the three systems, $\sigma_j^2 = \mathbb V[\varepsilon_j]$, $C_{jk} = \mathrm{Cov}(x_j, x_k)$; $u_\text{rep}$ the representativeness uncertainty of a comparison; $K$ clusters of $m$ values with intraclass correlation $\rho_I$.

## 1. The problem

A validation compares a product with a reference, and every reference has errors of its own: a random error, a calibration scale, and a footprint that is not the product's. Three questions can be asked, in increasing order of ambition. Are the differences compatible with the two stated uncertainties (section 2)? What is the relation between product and reference, as a line (sections 3 and 4)? Can the error variance of each system be found when none of them is the truth (section 5)? The answers to all three depend on two things that are usually left out: the part of a difference that is an error of neither system (section 6), and the number of comparisons that are independent (section 7).

## 2. Result 1: compatibility scores and their distributions

For a product value $x$ and a reference value $y$ with standard uncertainties $u_x$, $u_y$, covariance $u(x, y)$ and expanded uncertainties $U = k\,u$:

$$\zeta = \frac{x - y}{\sqrt{u_x^2 + u_y^2 - 2u(x, y)}}, \qquad E_n = \frac{x - y}{\sqrt{U_x^2 + U_y^2}} .$$

**Assumptions.** **Z1** $x$ and $y$ are unbiased for the same measurand. **Z2** The stated uncertainties and covariance are the actual ones. **Z3** The errors are normal.

**Claim.** $\zeta \sim \mathcal N(0, 1)$. With $k = 2$ for both and no covariance, $E_n = \zeta/2$, so $P(|E_n| \le 1) = 95.45\,\%$. For $n$ independent comparisons, $\sum\zeta_i^2 \sim \chi^2_n$ and $\bar\zeta \sim \mathcal N(0, 1/n)$.

*Derivation.* $x - y$ is a linear combination of normal errors (Z3) with mean zero (Z1) and variance $u_x^2 + u_y^2 - 2u(x, y)$ (Z2 and the law of propagation, Week 1.1). Dividing by the standard deviation gives a standard normal variable; the rest are its standard properties. $\qquad\blacksquare$

The conventional pass marks are $|E_n| \le 1$ and $|\zeta| \le 2$. They judge one comparison. A budget is judged by the distribution of ζ over many, here for stated uncertainties of 0.15 and 0.10:

| What is wrong | ζ histogram | Numbers |
|---|---|---|
| A variance is missing from the budget (reference error understated, footprint mismatch of 0.20) | too wide | sd 1.49; 82 % pass $E_n$ |
| Product and reference share an error of 0.08 that is budgeted as independent | too narrow | sd 0.78 |
| A bias of 0.10 | shifted, width 1 | mean 0.55; 92 % pass $E_n$; the mean of 30 is 3.0 of its standard deviations from zero |

Too narrow is a finding as much as too wide: either the budgets are inflated, or the comparison does not test the shared part. And the single-comparison pass mark has almost no power against a bias of half the combined uncertainty; the mean of ζ does.

**Scores that share an error among themselves.** If all $n$ scores contain the same error (one overpass, one calibration), write $\zeta_i = \sqrt{\rho}\,c + \sqrt{1 - \rho}\,e_i$ with independent standard normal $c$, $e_i$. Each $\zeta_i$ is still standard normal, but the sample variance has expectation $1 - \rho$ and $\mathbb V[\bar\zeta] = \rho + (1 - \rho)/n$. One campaign's histogram is therefore slightly narrow and displaced, and the displacement does not shrink with $n$. Section 7 returns to this.

## 3. Result 2: attenuation of ordinary least squares

Week 1.6 stated the result for the slope. It is derived here in full, with the intercept and the reverse regression, because in validation it is read as a property of the product.

**Assumptions.** **A1** $y_i = \alpha + \beta\xi_i + \epsilon_i$: a straight line between the product and the true value. **A2** $x_i = \xi_i + \delta_i$: the reference is the true value plus an error. **A3** $\xi_i$, $\delta_i$, $\epsilon_i$ are mutually uncorrelated, with variances $\sigma_\xi^2 > 0$, $\sigma_\delta^2$, $\sigma_\epsilon^2$ and $\mathbb E[\xi] = \mu_\xi$; the points are independent draws.

**Claim.** With $\kappa = \sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2)$, as $n \to \infty$,

$$\hat b_\text{OLS} \to \kappa\,\beta, \qquad \hat a_\text{OLS} \to \alpha + (1 - \kappa)\,\beta\,\mu_\xi ,$$

and the slope of the reverse regression ($x$ on $y$), inverted, tends to $\beta\,\big(1 + \sigma_\epsilon^2/(\beta^2\sigma_\xi^2)\big)$. For $\beta > 0$ the two lines bracket the truth: $\kappa\beta \le \beta \le \beta\,(1 + \sigma_\epsilon^2/\beta^2\sigma_\xi^2)$.

*Derivation.* The least-squares slope is $\hat b = s_{xy}/s_{xx}$, a ratio of sample moments, which converge to the population moments by the law of large numbers. By A2 and A3, $\mathbb V[x] = \mathbb V[\xi] + \mathbb V[\delta] = \sigma_\xi^2 + \sigma_\delta^2$. By A1–A3, $\mathrm{Cov}(x, y) = \mathrm{Cov}(\xi + \delta,\ \alpha + \beta\xi + \epsilon) = \beta\sigma_\xi^2$, since the three cross terms vanish. Hence $\hat b \to \beta\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2)$. The intercept is $\hat a = \bar y - \hat b\bar x \to (\alpha + \beta\mu_\xi) - \kappa\beta\mu_\xi$. For the reverse regression, $s_{xy}/s_{yy} \to \beta\sigma_\xi^2/(\beta^2\sigma_\xi^2 + \sigma_\epsilon^2)$, and its reciprocal is the third expression. $\qquad\blacksquare$

**What it means.**

- The noise of the regressor is treated as signal that the product failed to follow. A perfect product ($\alpha = 0$, $\beta = 1$) validated on plots with $\sigma_\xi = 0.4$ around 1.5 against a reference with $\sigma_\delta = 0.20$ has $\kappa = 0.8$: slope 0.80, intercept $+0.30$. "The product overestimates low values and underestimates high values" is the signature of a noisy reference.
- The residual variance about the fitted line is $\sigma_\epsilon^2 + \kappa\beta^2\sigma_\delta^2$, so the textbook standard error of the slope, $\sqrt{(\sigma_\epsilon^2 + \kappa\beta^2\sigma_\delta^2)/(n(\sigma_\xi^2 + \sigma_\delta^2))}$, tends to zero around the wrong value. With a product error of 0.15 the 95 % interval stops covering the true slope on average from 27 plots on.
- The bracket needs no error variance: here 0.80 and 1.14. It is the most that the two series alone can say.

> **Why?** The slope of product on reference is 0.80; the slope of reference on product, inverted, is 1.14. Neither error variance is known. What may be concluded about the true slope, and what would the two numbers have to be for the data to contradict "the product is unbiased"?

## 4. Result 3: a line with errors in both coordinates (Deming, York)

**Assumptions.** **Y1** The true values lie on a line, $\eta_i = a + b\,\xi_i$. **Y2** The errors $(\delta_i, \epsilon_i)$ of point $i$ are normal with zero mean and known covariance $\Sigma_i$ (entries $\sigma_{x,i}^2$, $r_i\sigma_{x,i}\sigma_{y,i}$, $\sigma_{y,i}^2$), independent between points.

**Claim (effective variance).** The maximum-likelihood line minimises

$$S(a, b) = \sum_i W_i\,(y_i - a - b\,x_i)^2, \qquad W_i = \frac{1}{\sigma_{y,i}^2 + b^2\sigma_{x,i}^2 - 2\,b\,r_i\,\sigma_{x,i}\sigma_{y,i}} .$$

*Derivation.* The negative log-likelihood is $\tfrac12\sum_i \mathbf d_i^\top\Sigma_i^{-1}\mathbf d_i$ with $\mathbf d_i = (x_i - \xi_i,\ y_i - a - b\xi_i)$, to be minimised over $a$, $b$ and every $\xi_i$. Let $\mathbf w = (-b, 1)$. Then $\mathbf w^\top\mathbf d_i = y_i - a - b\,x_i = e_i$ whatever $\xi_i$ is, and as $\xi_i$ runs over the real line $\mathbf d_i$ runs over the whole line $\{\mathbf d: \mathbf w^\top\mathbf d = e_i\}$. Minimising $\mathbf d^\top\Sigma^{-1}\mathbf d$ under that constraint with a multiplier $2\mu$ gives $\Sigma^{-1}\mathbf d = \mu\mathbf w$, so $\mathbf d = \mu\Sigma\mathbf w$, $\mu = e_i/(\mathbf w^\top\Sigma\mathbf w)$, and the minimum is $e_i^2/(\mathbf w^\top\Sigma_i\mathbf w)$. The denominator is $\sigma_{y,i}^2 + b^2\sigma_{x,i}^2 - 2br_i\sigma_{x,i}\sigma_{y,i}$: the variance of the residual $e_i$. $\qquad\blacksquare$

The $n$ nuisance parameters are gone, and what remains is weighted least squares with weights that depend on the slope. Setting $\partial S/\partial a = 0$ gives $a = \bar Y - b\bar X$ with $W$-weighted means. Setting $\partial S/\partial b = 0$, with $U_i = x_i - \bar X$, $V_i = y_i - \bar Y$ and $\partial W_i/\partial b = -2W_i^2(b\sigma_{x,i}^2 - r_i\sigma_{x,i}\sigma_{y,i})$, gives $\sum_i W_i\beta_i(V_i - bU_i) = 0$ with

$$\beta_i = W_i\big[U_i\sigma_{y,i}^2 + bV_i\sigma_{x,i}^2 - (bU_i + V_i)\,r_i\sigma_{x,i}\sigma_{y,i}\big], \qquad\text{that is}\qquad b = \frac{\sum W_i\beta_iV_i}{\sum W_i\beta_iU_i},$$

which is solved by iteration because the right-hand side contains $b$. This is **York's method**. $\bar X + \beta_i$ is the adjusted abscissa $\hat\xi_i$; with $u_i$ its deviation from its weighted mean $\bar\xi$, York et al. give $\sigma_b^2 = 1/\sum W_iu_i^2$ and $\sigma_a^2 = 1/\sum W_i + \bar\xi^2\sigma_b^2$. At the minimum $S$ is approximately $\chi^2_{n-2}$ if the stated uncertainties are right, so $S/(n - 2)$ is a check of the two budgets together.

**Special cases.** $\sigma_x = 0$: weighted least squares. Equal uncertainties at all points and $r = 0$: $\partial S/\partial b = 0$ becomes $s_{xy}b^2 + (\lambda s_{xx} - s_{yy})\,b - \lambda s_{xy} = 0$, whose positive root is the **Deming** slope of Week 1.6; it is consistent (problem P5). Deming with a wrong λ stays inside the bracket of section 3: in the example, 0.88 for $4\lambda$ and 1.09 for $\lambda/4$.

**Three things the method does not do.** It does not estimate the uncertainties: they are inputs, from two budgets. It does not remove an error common to all $x_i$: a scale error $s$ of the reference multiplies every abscissa, leaves the fit perfect and turns the slope into $b/(1 + s)$, so the common relative uncertainty is added afterwards, $u^2(b) = \sigma_b^2 + b^2u_\text{common}^2$. And it assumes independent points (section 7).

## 5. Result 4: triple collocation

**Assumptions.** **T1** Linear calibration: $x_j = \alpha_j + \beta_jT + \varepsilon_j$ for $j = 1, 2, 3$, with the same $T$. **T2** The errors are mutually uncorrelated: $\mathrm{Cov}(\varepsilon_j, \varepsilon_k) = 0$ for $j \ne k$. **T3** The errors are uncorrelated with the truth: $\mathrm{Cov}(\varepsilon_j, T) = 0$. **T4** Stationarity: $\alpha_j$, $\beta_j$ and $\sigma_j^2$ are the same at all collocations, so that sample covariances estimate $C$.

**Claim.**

$$\boxed{\,\sigma_1^2 = C_{11} - \frac{C_{12}C_{13}}{C_{23}}, \qquad \sigma_2^2 = C_{22} - \frac{C_{12}C_{23}}{C_{13}}, \qquad \sigma_3^2 = C_{33} - \frac{C_{13}C_{23}}{C_{12}}\,}$$

and $\beta_2/\beta_1 = C_{23}/C_{13}$, $\beta_3/\beta_1 = C_{23}/C_{12}$, $\beta_1^2\sigma_T^2 = C_{12}C_{13}/C_{23}$. Each $\sigma_j^2$ is in the units of its own system.

*Derivation.* $\mathrm{Cov}(x_j, x_k) = \beta_j\beta_k\,\mathbb V[T] + \beta_j\mathrm{Cov}(T, \varepsilon_k) + \beta_k\mathrm{Cov}(\varepsilon_j, T) + \mathrm{Cov}(\varepsilon_j, \varepsilon_k)$. By T3 the two middle terms vanish, and by T2 the last is $\delta_{jk}\sigma_j^2$:

$$C_{jk} = \beta_j\beta_k\sigma_T^2 + \delta_{jk}\,\sigma_j^2 .$$

The three covariances contain no error variance. Their product-ratio isolates one system: $C_{12}C_{13}/C_{23} = (\beta_1\beta_2\sigma_T^2)(\beta_1\beta_3\sigma_T^2)/(\beta_2\beta_3\sigma_T^2) = \beta_1^2\sigma_T^2$, which is the signal variance in $C_{11} = \beta_1^2\sigma_T^2 + \sigma_1^2$. Subtracting gives $\sigma_1^2$; the other two follow by permuting the indices. Ratios of covariances give the scale factors: $C_{23}/C_{13} = \beta_2/\beta_1$. $\qquad\blacksquare$

**Counting.** Six second moments, seven unknowns ($\beta_{1,2,3}$, $\sigma_T^2$, $\sigma_{1,2,3}^2$). The error variances are identified; the absolute scale is not. One system is the scale by convention ($\beta_1 = 1$); the means add three equations for the three $\alpha_j$ and $\mu_T$, so one offset is conventional too. Two systems give three moments for five unknowns: that is the regression problem of sections 3–4, which needs λ from outside. The third system replaces that outside knowledge.

**How many collocations.** For normal errors, to first order,

$$N\,\mathbb V[\hat\sigma_1^2] = 2\sigma_1^4 + \sigma_1^2\tilde\sigma_2^2 + \sigma_1^2\tilde\sigma_3^2 + \tilde\sigma_2^2\tilde\sigma_3^2, \qquad \tilde\sigma_j = \sigma_j\beta_1/\beta_j .$$

*Derivation.* With the calibration known, $\hat\sigma_1^2$ is the sample mean of $pq$ with $p = \varepsilon_1 - \tilde\varepsilon_2$ and $q = \varepsilon_1 - \tilde\varepsilon_3$ (the truth cancels in each difference of rescaled series). $\mathbb E[pq] = \sigma_1^2$, and for zero-mean jointly normal variables $\mathbb E[p^2q^2] = \mathbb E[p^2]\mathbb E[q^2] + 2\mathbb E[pq]^2$, so $\mathbb V[pq] = (\sigma_1^2 + \tilde\sigma_2^2)(\sigma_1^2 + \tilde\sigma_3^2) + \sigma_1^4$. With the calibration estimated, the first-order change of $C_{11} - C_{12}C_{13}/C_{23}$ is $\delta C_{11} - \delta C_{12}\,\beta_1/\beta_2 - \delta C_{13}\,\beta_1/\beta_3 + \delta C_{23}\,\beta_1^2/(\beta_2\beta_3)$, which is the fluctuation of that same sample covariance. $\qquad\blacksquare$

With errors of 0.15, 0.10, 0.25 and scale factors 1, 0.9, 1.2, the right-hand side is $5.54\,\sigma_1^4$, against $2\sigma_1^4$ with a perfect reference: 2.8 times as many collocations for the same precision. At $N = 100$ the variance estimate is good to 23.5 %. The estimate can be negative; for the best system at $N = 30$ the normal approximation gives 7 % of campaigns (the lab finds 8 %).

**What each violation does** (same example; derivations in problem P3 and the lab).

| Violated | Mechanism | Result |
|---|---|---|
| T2: $\mathrm{Cov}(\varepsilon_2, \varepsilon_3) = c$ | $c$ enters $C_{23}$ only and is read as signal | $\hat\sigma_2^2 = \sigma_2^2 - c\,\beta_2/\beta_3$, $\hat\sigma_3^2 = \sigma_3^2 - c\,\beta_3/\beta_2$, $\hat\sigma_1^2 = \sigma_1^2 + \beta_1^2\sigma_T^2\,c/(\beta_2\beta_3\sigma_T^2 + c)$. Correlation 0.5: 0.025, 0.214, 0.183. The two that share look better; the independent one is blamed |
| T1: system 3 sees $T + \gamma(T - \mu)^2$ | for symmetric $T$ the quadratic term is uncorrelated with $T$ | counted as random error of system 3: $+2\beta_3^2\gamma^2\sigma_T^4$ for normal $T$. $\gamma = 0.3$: 0.281 |
| T3: $\varepsilon_1 = \varepsilon_1^\perp + g\,(T - \mu)$ | an error proportional to the truth is a gain | $\beta_1 \to \beta_1 + g$; $\hat\sigma_1$ keeps only $\varepsilon_1^\perp$. $g = -0.2$: the other scale factors become 1.125 and 1.5. Invisible in system 1 |
| Different footprints: 1 and 2 see $T + s$, 3 sees $T$ | $s$ is a correlated "error" of 1 and 2 | $\hat\sigma_1$, $\hat\sigma_2$ unchanged; system 3 is charged: 0.335, with scale factor 1.03 |
| T4 | the estimate is an average | error variance that grows with $T$ is reported as one number |

> **Why?** Two of the three systems were calibrated against the same lamp. Without calculation: which system does triple collocation blame for the shared error, and why can it not do otherwise?

## 6. Representativeness and footprint mismatch

A difference between two systems is $x - y = (\varepsilon_x - \varepsilon_y) + (T_A - T_B)$, where $T_A$ and $T_B$ are what the two systems would report without error: averages over different footprints, at different times, in different directions. The second bracket is an error of neither. Its variance, $u_\text{rep}^2$, is a term of the comparison.

**Claim.** For a field with covariance matrix $C$ over the pixels and footprints with normalised weights $\mathbf w_A$, $\mathbf w_B$: $u_\text{rep}^2 = (\mathbf w_A - \mathbf w_B)^\top C\,(\mathbf w_A - \mathbf w_B)$. For a field without spatial correlation and a footprint of $n_A$ pixels inside one of $n_B$: $u_\text{rep}^2 = \sigma_s^2\,(1/n_A - 1/n_B)$.

*Derivation.* $T_A - T_B = (\mathbf w_A - \mathbf w_B)^\top\mathbf Z$ is linear in the field $\mathbf Z$; its variance is the quadratic form. For $C = \sigma_s^2I$ the difference of weights has $n_A$ entries $1/n_A - 1/n_B$ and $n_B - n_A$ entries $-1/n_B$, with sum of squares $1/n_A - 1/n_B$. $\qquad\blacksquare$

A spot of 9 pixels in a plot of 225, $\sigma_s = 0.3$: 0.098 without correlation, 0.174 for an exponential covariance with a length of 5 pixels (the largest value: the spot follows structure that the plot averages out), and less again for a smooth field. Where it goes: into the denominator of ζ; in a regression, into $\sigma_x$ or $\sigma_y$, on the side of the system that is not the target; in triple collocation it is charged to whichever system does not share it. The analyst chooses the target scale, and must say which.

## 7. Honest effective sample size

**Claim.** For $K$ clusters of $m$ values, $D_{ki} = b_k + n_{ki}$ with $\mathbb V[b_k] = \sigma_b^2$ and $\mathbb V[n_{ki}] = \sigma_w^2$, all independent,

$$\mathbb V[\bar D] = \frac{\sigma_b^2}{K} + \frac{\sigma_w^2}{Km} = \frac{\sigma_b^2 + \sigma_w^2}{Km}\,\big[1 + (m - 1)\rho_I\big], \qquad \rho_I = \frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2} .$$

*Derivation.* $\bar D = \bar b + \bar n$, a mean of $K$ independent $b_k$ plus a mean of $Km$ independent $n_{ki}$. Substituting $\sigma_b^2 = \rho_I\sigma^2$, $\sigma_w^2 = (1 - \rho_I)\sigma^2$ gives the second form. $\qquad\blacksquare$

The bracket is the **design effect**; $n_\text{eff} = Km/[1 + (m - 1)\rho_I]$. As $m \to \infty$, $\mathbb V[\bar D] \to \sigma_b^2/K$: more values per cluster improve each cluster mean and add no comparison. With three levels, $\mathbb V[\bar D] = \sigma_o^2/O + \sigma_c^2/(PLO) + \sigma_n^2/(PLO\,m)$.

For an LED experiment with $P = 2$ panels, $L = 5$ levels, $O = 3$ overpasses and $m = 400$ pixels, $\sigma_n = 0.73$ and $\sigma_c = 0.08$: $\rho_I = 0.012$, design effect 5.7, $n_\text{eff} = 2092$ of 12 000; the grand mean has a standard deviation of 0.0161 where the pixel count says 0.0067, and a test that counts pixels finds a bias that is not there in 41 % of campaigns. **The comparisons are the 30 cells.** An error shared by a whole overpass ($\sigma_o = 0.05$) raises the standard deviation to 0.033 and makes the overpass the unit for the offset: three units, two degrees of freedom, $t = 4.30$. The slope of a dose–response line is not touched by it, because every overpass contains every level. So the count is at most panels × levels × overpasses, fewer for a quantity that a shared error touches, and never pixels.

## 8. Worked example: what an LED and a dark target test

An LED adds a known radiance $F_\text{LED}$ to both bands of a non-fluorescent panel of reflectance $r$. With relative radiance errors $\varepsilon_\text{in}$, $\varepsilon_\text{out}$ (problem C1),

$$\hat F = G\,\varepsilon_d + \Big(1 + \varepsilon_c + \frac{1 + d}{2(1 - d)}\,\varepsilon_d\Big)F_\text{LED}, \qquad G = \frac{rE_\text{in}}{\pi(1 - d)} = 101.86 .$$

1. **Intercept.** A differential error of 0.1 % gives 0.102: 6.8 % of $F = 1.5$. The zero-fluorescence target tests the mode that matters (Week 1.6: requirement 0.145 %), in proportion to its brightness.
2. **Slope.** $\varepsilon_c = 2\,\%$, $\varepsilon_d = 0.1\,\%$: 1.0212. The LED's scale is known to 3 %, so $E_n = 0.0212/0.06 = 0.35$: the gain error passes unseen. The line tests the gain no better than the LED is known.
3. **One comparison.** Product $1.62 \pm 0.15$, spot reference $1.30 \pm 0.10$: $\zeta = 1.78$, $E_n = 0.89$. With $u_\text{rep} = 0.17$: $\zeta = 1.29$. If instead the two shared a calibration error of 0.08: $\zeta = 2.28$.
4. **Count.** 12 000 pixels, 30 cells, 3 overpasses. Slope: 30 comparisons. Offset: 3.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| Z1, same measurand | Footprint mismatch: add $u_\text{rep}$ (section 6) |
| Z2 with few degrees of freedom | ζ follows a Student-$t$ distribution; wider tails are not a budget failure |
| A2, classical error | An error of Berkson type (the reference value is set, the true value scatters about it, as with a commanded LED level) does not attenuate |
| Y2, known $\Sigma_i$ | Wrong λ or wrong $r$: biased slope, wrong $\sigma_b$; $S/(n - 2) \ne 1$ shows a wrong size, not a wrong ratio |
| Independent points | Shared errors: $\sigma_a$, $\sigma_b$ too small; fit per cluster and use the scatter between clusters |
| T1–T4 | Table in section 5 |

## 10. Common misconceptions

1. *"The slope against the reference is 0.8, so the product loses 20 % of the signal."* With a reliability ratio of 0.8 a perfect product gives exactly that.
2. *"$|E_n| \le 1$ everywhere, so the budget is validated."* It passes 92 % of comparisons with a bias of half the uncertainty, and 99 % when the comparison shares its errors.
3. *"Triple collocation gives the errors without assumptions about the truth."* It gives random-error variances about a linear relation to whatever the three systems have in common, on a conventional scale.
4. *"Three systems that agree are better than two."* Two that agree because they share an error make the third look bad.
5. *"The LED is the truth."* It is a reference with a scale uncertainty, which bounds what its slope can test.
6. *"We validated on 12 000 pixels."* On 30 cells; for the offset, on 3 overpasses.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Compatibility | $\zeta \sim \mathcal N(0, 1)$, $E_n = \zeta/2$, $\sum\zeta^2 \sim \chi^2_n$ | Z1–Z3, independent comparisons |
| Attenuation | $\hat b \to \kappa\beta$, $\hat a \to \alpha + (1 - \kappa)\beta\mu_\xi$; two lines bracket $\beta$ | A1–A3 |
| Effective variance | $W_i = 1/(\sigma_y^2 + b^2\sigma_x^2 - 2br\sigma_x\sigma_y)$ | Y1–Y2 |
| Triple collocation | $\sigma_1^2 = C_{11} - C_{12}C_{13}/C_{23}$ | T1–T4 |
| Its precision | $N\,\mathbb V[\hat\sigma_1^2] = 2\sigma_1^4 + \sigma_1^2\tilde\sigma_2^2 + \sigma_1^2\tilde\sigma_3^2 + \tilde\sigma_2^2\tilde\sigma_3^2$ | normal errors, first order |
| Representativeness | $u_\text{rep}^2 = (\mathbf w_A - \mathbf w_B)^\top C(\mathbf w_A - \mathbf w_B)$ | second-order stationary field |
| Design effect | $\mathbb V[\bar D] = \sigma_b^2/K + \sigma_w^2/(Km)$ | independent clusters |

- Validation vocabulary, representativeness and the place of each method: Loew et al., Reviews of Geophysics 55 (2017).
- ζ and $E_n$ scores: ISO 13528, *Statistical methods for use in proficiency testing by interlaboratory comparison*.
- Attenuation and Deming regression: Fuller, *Measurement Error Models*, chapter 1. York's equations and standard errors: York, Evensen, López Martínez & De Basabe Delgado, American Journal of Physics 72 (2004).
- Triple collocation: Stoffelen, Journal of Geophysical Research 103 (1998), for the method and the role of representativeness; Gruber et al., International Journal of Applied Earth Observation and Geoinformation (2016), for the covariance notation used here and the assumptions.
- Design effect: Kish, *Survey Sampling* (1965).
- Numbers of this week: `tests/test_solutions.py` in this folder. The values marked as lab results are checked in `tests/test_lab.py`.
