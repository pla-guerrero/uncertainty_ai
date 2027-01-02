# Hints — Week 4.8

## P1
1. Each noise is the observed value minus what the equation gives from the observed parents.
2. $0.40 - 0.03 = 0.37$; $1.5 - 0.15 - 2.56 \times 0.38$.
3. Keep both noises and recompute in causal order: first $R'$, then $\hat F'$ with the new $R'$.

## P2
1. For fixed $x_1$, $F_2(\cdot \mid x_1)$ is strictly increasing and continuous from 0 to 1.
2. $P(Z_2 \le q \mid x_1) = q$: no $x_1$ on the right-hand side.
3. For (c), $x_2 \mid x_1$ is normal with mean $x_1/\sqrt2$ and variance $1/2$.

## P3
1. In an additive model the noises cancel in the difference of two values of $\hat F$.
2. Given $W$ and $Z$, the residual $\hat F - \mathbb E\hat F$ equals $-2.56U_R + U_F$: one equation for two unknowns.
3. Gaussian conditioning: $\mathbb E[U_R \mid e] = \mathrm{Cov}(U_R, e)\,e/\mathbb V[e]$.

## P4
1. First compute $P(Z = 1 \mid W = 1)$ and $P(Z = 1 \mid W = 0)$.
2. Adjustment uses the weights $P(z) = 0.6, 0.4$ for both arms.
3. For (d): which cell of the table is empty?

## P5
1. Compare $|w_j|m_j$.
2. Along the graph, a unit of $x_1$ brings 1.1 units of $x_2$.
3. Setting a variable does not move its causes.

## P6
1. $L_\text{in} = d\,c + F$, $L_\text{out} = c + F$ with $c = rE_\text{out}/\pi$.
2. The retrieved effect is $\Delta F + k\,\Delta r$.
3. (b): $k(\delta) = -5$; solve the fraction for $\delta$.

## C1
1. Week 1.6: the slope on a noisy regressor is attenuated.
2. Reliability $1/(1 + 0.25)$.
3. Total contrast $= $ coefficient of $W$ + attenuated slope $\times\,\Delta r$.

## C2
1. Artefact in the effect: $254.6\,\delta\,|\Delta r|$.
2. Artefact in the level: $254.6\,\delta\,r$.

## C3
1. What is $\mathbb E[f \mid X_1 = x_1]$, and when does it equal $\mathbb E[f \mid do(X_1 = x_1)]$?
2. A bivariate normal distribution can be factorised in either direction.
