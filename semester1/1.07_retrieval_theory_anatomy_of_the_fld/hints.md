# Hints — Week 1.7

## P1
1. Divide numerator and denominator by $E_\text{out}$; differentiate the quotient.
2. The numerator of the derivative is $-L_\text{out}(1 - d) + (L_\text{in} - dL_\text{out})$; recognise $F(1 - d)$ in it.
3. $L_\text{out} - F = rE_\text{out}/\pi$ and $dE_\text{out} = E_\text{in}$. The gain is proportional to $r$.

## P2
1. Write $L_k = r_kE_k/\pi + F_k$ and form $L_\text{in} - dL_\text{out}$.
2. The reflected part is $(r_\text{in} - r_\text{out})E_\text{in}/\pi$.
3. Fluorescence term: $F(1 - d\alpha_F)/(1 - d) - F = -F\,d(\alpha_F - 1)/(1 - d)$. Reflectance term: $(1 - \alpha_r)G$.

## P3
1. $\sqrt{1 - x} \approx 1 - x/2$ and $\sin\theta \approx \theta$ in radians.
2. Shift $= \lambda_0\theta^2/(2n_\text{eff}^2)$. Relative change of $d$ = 0.37 per nm times the shift; error of $F$ = $-G$ times that.
3. What does the lamp's spectrum look like inside the in-band filter, compared with sunlight?

## P4
1. Only $L_\text{in}$ is affected differently from what the retrieval expects; how does the leak enter $L_\text{in} - dL_\text{out}$?
2. For (a): numerator gains $\ell\kappa\,(rE_\text{out}/\pi)(1 - d)$. For (b): use $1 - \rho = (1 - d)/(1 + \ell)$ and collect the terms in $rE_\text{out}/\pi$.
3. $(d + \ell\kappa)(1 + \ell) - (d + \ell)(1 + \ell\kappa) = \ell(1 - d)(\kappa - 1)$.

## P5
1. Substitute $\rho = g_\text{in}\bar E_\text{in}/(g_\text{out}\bar E_\text{out})$.
2. With the reference, the coefficient ratio appears only in $d_\text{eff} = \rho\,c_\text{in}/c_\text{out}$: $\delta F = F\,\delta d/(1 - d)$. Add the scale error of $c_\text{in}$.
3. Ten frames: divide the combined relative noise by $\sqrt{10}$; multiply by $G$. The same map is used for every frame.

## P6
1. $E_\text{in} = 0.632 \times 1200$; $L_\text{in} = rE_\text{in}/\pi + F$.
2. $u^2(F) \propto A^2/(wL_\text{in}) + B^2/(wL_\text{out})$.
3. The gain for differential errors is $(A + B)/2$.

## C1
1. Which gain applies to $u_d$ in each case?
2. Without: $\sqrt{(Fu_c)^2 + (103.61\,u_d)^2}$. With: $u_d$ has gain $F\,d/(1 - d)$.
3. With the reference the in-band coefficient's own uncertainty remains, with gain $F$.

## C2
1. How is $s^2/\sigma^2$ distributed for ten frames?
2. $\mathbb E[1/\chi^2_\nu] = 1/(\nu - 2)$, so $\mathbb E[\sigma^2/s^2] = \nu/(\nu - 2)$.
3. Pool the variance over pixels when the noise is the same for all.

## C3
1. Variance of a chi-square variable with $\nu$ degrees of freedom is $2\nu$.
2. The reduced chi-square has standard deviation $\sqrt{2/\nu}$ with $\nu = 5120 - 28$.
3. Express 1.10 and 0.98 in units of that standard deviation.
