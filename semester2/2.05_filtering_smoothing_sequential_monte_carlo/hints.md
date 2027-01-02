# Hints — Week 2.5

## P1
1. Prediction adds the process variance; nothing else changes for a random walk.
2. $S = P^- + s^2$ and $K = P^-/S$ for a scalar state observed directly.
3. $1/0.0425 = 23.53$ and $1/0.0025 = 400$. The normalised innovation squared is $v^2/S$.

## P2
1. A linear function of a normal vector plus independent normal noise is normal: compute mean and covariance.
2. The update is Week 1.9 with $X = H$, $\Sigma = R$, prior $\mathcal N(\mathbf m^-, P^-)$. Multiply $(P^- - KHP^-)$ by $(P^-)^{-1} + H^\top R^{-1}H$.
3. Use $HP^-H^\top = S - R$ and $KS = P^-H^\top$. For (c): precisions add, so $1/P_{n-1} = 1/P_0 + (n - 1)/s^2$.

## P3
1. One cycle: update $P = P^-r/(P^- + r)$, then $P^- = P + q$. Set the two $P^-$ equal.
2. $(P^-)^2 - qP^- - qr = 0$. For (b), solve the same fixed-point equation for $q$ with $P^- = 0.147^2$: $q = (P^-)^2/(P^- + r)$.
3. For (d): in steady state the error after an update, $L$, satisfies $L = (1 - K)(L + c)$.

## P4
1. A random walk has variance $q_bt$ after a time $t$, in either direction of time.
2. Two independent estimates of the same quantity: precisions add.
3. $P^s = q_b\,t(T - t)/T$. For (c): $\delta F = \delta L_\text{in}/(1 - d)$ and $\delta L_\text{in} = \delta b/300$.

## P5
1. $\mathbb E\,w$ is the predictive density of $y$: $\mathcal N(y; m, P + s^2)$.
2. $\mathcal N(y; x, s^2)^2 = \mathcal N(y; x, s^2/2)/(2s\sqrt\pi)$.
3. The result at $y = m$ is $s\sqrt{2P + s^2}/(P + s^2)$. For independent components the fractions multiply.

## P6
1. Linearised at $(0, 0)$ the model reads $y_\text{in} = \delta + e$, $y_\text{out} = e$.
2. The true relation is $y_\text{in} - y_\text{out} = \delta(1 + e/100)$.
3. Sigma points for a diagonal covariance lie on the coordinate axes. For (d): propagate the noise of both signals through $\delta = (y_\text{in} - y_\text{out})/(1 + y_\text{out}/100)$.

## C1
1. Errors are $k$ times larger than stated: what is $k$?
2. Coverage $= 2\Phi(1.96/k) - 1$.
3. Week 1.9, section 7: the width follows the model's own information.

## C2
1. $\log\mathcal N(0.30; 0, \sigma^2)$ for the two values of $\sigma$.
2. Compare with the prediction-error decomposition of the notes.
3. Week 1.11: the logarithmic score is proper.

## C3
1. Is the depth's error different from pixel to pixel within a frame?
2. Week 1.1: a fully correlated error does not average down.
3. $\lvert\partial F/\partial d\rvert\,d = 254.6 \times 0.40 = 101.8$ per unit relative error of $d$.
