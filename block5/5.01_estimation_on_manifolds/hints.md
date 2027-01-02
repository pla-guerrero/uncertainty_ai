# Hints — Week 5.1

## P1
1. $\mathbf a \times \mathbf b = (a_yb_z - a_zb_y,\ a_zb_x - a_xb_z,\ a_xb_y - a_yb_x)$.
2. The displacement of the target is $\boldsymbol\rho_1 + \boldsymbol\theta_1 \times \bar{\mathbf p}_2$.
3. $0.5° = 0.008727$ rad; times 30 m is 0.262 m.

## P2
1. $T X^n T^{-1} = (TXT^{-1})^n$: conjugate the exponent.
2. $T_1T_2 = \bar T_1\bar T_2\,\mathrm{Exp}(A\boldsymbol\xi_1)\mathrm{Exp}(\boldsymbol\xi_2)$ with $A = \mathrm{Ad}_{\bar T_2^{-1}}$; nothing neglected yet.
3. For (c): the expectation of a product of independent factors factorises, and each has mean zero. For (d): $(\bar T_1\mathrm{Exp}(\boldsymbol\xi_1))^{-1} = \mathrm{Exp}(-\boldsymbol\xi_1)\bar T_1^{-1}$.

## P3
1. Write the true rate as corrected rate minus bias error minus noise.
2. $\mathrm{Exp}(\mathbf a)\,B = B\,\mathrm{Exp}(B^\top\mathbf a)$ for a rotation $B$.
3. The change is $\tfrac12\,\hat\theta \times$ (the perpendicular error): half the angle in radians.

## P4
1. Factor $P = LL^\top$ and look at $L^{-1}\mathbf e$.
2. The sum over the 25 flights is $25 \times 8.1$; degrees of freedom $25 \times 6$.
3. Are the errors at successive epochs independent? Are the innovations? For (e): the gain depends only on ratios of covariances.

## P5
1. Centre pixel: $\mathbf r = (0, 0, -1)$, $\lambda = h$.
2. Level flight: specific force $(0, 0, g)$. Write $\delta\dot{\mathbf v}$ with both contributions.
3. $0.05/9.81 = 5.1$ mrad.

## P6
1. Points $\pm\sqrt3\,\sigma$, weights $2/3, 1/6, 1/6$.
2. The likelihood is the same at $+8$ and $-8$: the odds are the ratio of prior densities.
3. Mean of a two-valued variable: $8(2p - 1)$.

## C1
1. Variance of a time average over $T$ of a process with correlation $e^{-|s|/\tau}$.
2. $\dfrac{2\tau}{T}\Big[1 - \dfrac{\tau}{T}\big(1 - e^{-T/\tau}\big)\Big]$ times the variance.
3. For $T = \tau$ the factor is $2e^{-1} = 0.736$.

## C2
1. Displacement between the exposures: speed times delay, in pixels.
2. Week 3.9: $\delta F = G\,\nabla\ln r\cdot\boldsymbol\delta$ with $G = 101.86$ at reflectance 0.40.
3. Tolerance: 0.147 % of the reflected light, divided by 5 % per pixel.

## C3
1. Expected negative log density of $\mathcal N(0, P')$ under $\mathcal N(0, P)$: $\tfrac12\ln|P'| + \tfrac12\mathrm{tr}(P'^{-1}P)$ plus a constant.
2. With $P' = P/c$ the difference is $\tfrac n2(c - 1 - \ln c)$.
3. Coverage: $P(|Z| < 1.96/2)$.
