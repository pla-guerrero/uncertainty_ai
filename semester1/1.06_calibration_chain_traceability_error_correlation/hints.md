# Hints — Week 1.6

## P1
1. Which effects enter both coefficients? Only those contribute to the covariance.
2. Variance: sum of all three squared. Covariance: the common term squared. $u_c^2 = u_\text{com}^2 + \tfrac12 u_\text{indep}^2$ and $u_d^2 = 2u_\text{indep}^2$, with $u_\text{indep}^2$ the sum of the squared band-specific terms.
3. $u^2(F) = (F u_c)^2 + (103.61\, u_d)^2$. For (d) use $u^2(F) = (A^2 + B^2 - 2rAB)\,u^2$.

## P2
1. Substitute $\varepsilon_\text{in} = \varepsilon_c + \tfrac12\varepsilon_d$ and $\varepsilon_\text{out} = \varepsilon_c - \tfrac12\varepsilon_d$.
2. $\mathrm{Cov}(\tfrac12(a + b),\, a - b) = \tfrac12(\mathbb V[a] - \mathbb V[b])$: the cross terms cancel.
3. $u_c^2 = \tfrac14(0.6^2 + 0.4^2)$, $u_d^2 = 0.6^2 + 0.4^2$, covariance $\tfrac12(0.6^2 - 0.4^2)$, all in %². Direct: $A^2 u_\text{in}^2 + B^2 u_\text{out}^2$.

## P3
1. The differential mode has gain $(A + B)/2$.
2. $u_d \le 0.10 F/103.61$; per band divide by $\sqrt2$. For (b): each band's relative change is slope times shift; $\varepsilon_d$ is their difference.
3. Under the lamp the two changes are equal, so the shift is purely common mode, and small.

## P4
1. Attenuation is true variance of the levels over observed variance. A 3 % relative error has variance $0.03^2\, \xi_i^2$ at level $\xi_i$; average it over the levels.
2. Population variance of 60, 90, 120, 150 is 1125; mean square is 12 150. For (b) take expectations of numerator and denominator separately.
3. For (c): divide the Deming formula by $\lambda$ and expand the square root for large $\lambda$; for small $\lambda$ set $\lambda = 0$ directly.

## P5
1. Which components are reduced by averaging over pixels?
2. $u^2(\bar F) = 0.733^2/N + 0.220^2 + 0.030^2$. For (b): $L_\text{in} = rE_\text{in}/\pi + F$, $L_\text{out} = rE_\text{out}/\pi + F$, then $A$ and $B$ as defined.
3. The same $\varepsilon_d$ multiplies both plots' gains; the error of the difference is $\varepsilon_d$ times the difference of the gains.

## P6
1. Recompute $u_c$ and $u_d$ for each option.
2. Option 1 changes only $u_c$; option 2 only $u_d$.
3. The four requirements are in section 2 of the notes. Ask which of them mentions the structure of the error between bands.

## C1
1. A pixel's response deviation is a relative error of that pixel's radiance; is it common to the two cameras?
2. $u_d = \sqrt2 \times 1\,\%$ per pixel. Over 100 pixels with independent deviations divide by 10.
3. The deviation is fixed in time: it is a bias of that pixel, not noise.

## C2
1. How is $(n - 1)s^2/\sigma^2$ distributed?
2. Chi-square with 2 degrees of freedom: quantiles 0.0506 and 7.378.
3. $\sigma \in \big[s\sqrt{2/7.378},\ s\sqrt{2/0.0506}\big]$.

## C3
1. How many degrees of freedom remain after fitting a line to three points?
2. $t = 1.0$ with one degree of freedom: the $t_1$ distribution is the Cauchy distribution.
3. $P(|T| > 1) = 1 - \tfrac{2}{\pi}\arctan 1$.
