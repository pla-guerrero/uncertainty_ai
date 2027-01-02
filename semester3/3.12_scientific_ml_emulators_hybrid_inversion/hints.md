# Hints — Week 3.12

## P1
1. The emulator errors of the two bands propagate through $\mathbf g$ like noise.
2. Uncorrelated: $u^2 = 0.03^2(1.667^2 + 0.667^2)$.
3. In a mean over pixels with one state, only the noise is divided by $\sqrt{100}$. For (d): fully correlated errors propagate with the sum of the two weights, which is 1.

## P2
1. For fixed $\mathbf x$ the measurement is $\mathbf u + \boldsymbol\epsilon$ with $\mathbf u \sim \mathcal N(\mathbf m, S_\text{em})$: add covariances.
2. $\hat{\mathbf x} - \mathbf x = (GK - I)(\mathbf x - \mathbf x_a) + G(\mathbf e_\text{em} + \boldsymbol\epsilon)$; then $P(G) = (G - G_\ast)M(G - G_\ast)^\top + \text{const}$.
3. (d) $\mathbb E[\mathbf e\mathbf e^\top] = C$ at the truth. At the minimiser of $J$ the gradient of $J - \log\lvert C\rvert$ is $-\mathbf t$; take a Newton step with the Hessian $2\hat S^{-1}$.

## P3
1. Weights are inverse variances, normalised.
2. Actual variance of a weighted mean: $\sum w_i^2C_{ii}$ with the full $C$.
3. Naive weights use $0.0009$ and $0.0025$; the actual variances are $0.0045$ and $0.0025$.

## P4
1. $C = \sigma^2I$, so $C^{-1}\partial C = 2(\partial\sigma/\sigma)I$.
2. $t = 2 \times 20 \times 0.5$; displacement $\tfrac12\hat s^2t$.
3. (b) One component: $\lvert t\rvert \le \lvert\partial\log v\rvert = 1$.

## P5
1. Solve both equations; the ratio is $e^{0.3z}$.
2. $\rho = \hat u' + \kappa\hat u = 0.3\,\hat u$.
3. $T(1)\int_0^1 0.3\,e^{0.3s}ds$.

## P6
1. $\mathbb V[a - b] = 2u^2(1 - c)$.
2. (b) With $S_a^{-1} \to 0$, $KS_aK^\top$ grows without bound in every direction of data space.
3. What is left for a misfit to show if every spectrum can be reproduced by some state?

## C1
1. Week 1.6.
2. $\delta F = F\varepsilon_c + \tfrac{A + B}{2}\varepsilon_d$.
3. $F = 1.5$, $(A + B)/2 = 103.61$.

## C2
1. Sensitivity of $F$ to an unmodelled metre of path.
2. 0.0092 per metre, and the sign is negative: oxygen lowers $L_\text{in}$.
3. Where did the test cases of the calibration come from?

## C3
1. Week 2.11, split conformal.
2. $\lceil(n + 1)(1 - \alpha)\rceil$.
3. Exchangeable with what?
