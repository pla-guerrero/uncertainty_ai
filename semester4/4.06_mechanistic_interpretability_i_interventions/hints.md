# Hints — Week 4.6

## P1
1. Compute $h$ first, then $w_ih$, then cut at zero.
2. $(0.8, 0.5)$ with $W = (1, -1)$: $h = 0.3$.
3. $p^\ast = 4I/(2 + 5I)$.

## P2
1. The variance of a sum of independent variables is the sum of the variances.
2. (b) With $\Lambda = \mathrm{diag}(\sqrt{I_i})$: $L = v\lVert\Lambda - \Lambda G\rVert_F^2$. What is the rank of $\Lambda G$? Which theorem bounds the distance?
3. (c) With only feature $j$ active, output $i$ is $(G_{ij}x_j)_+$ and $x_j \ge 0$.

## P3
1. Split into one active and both active.
2. $\mathbb E[x_1(x_1 - x_2)_+] = 1/8$ and $\mathbb E[(x_1 - x_2)_+^2] = 1/12$ for two uniform variables.
3. When both are active, the larger output is too small.

## P4
1. Pick one vector $\mathbf u$ and project the others onto its orthogonal complement.
2. $\mathbf v = -s\mathbf u + \mathbf v_\perp$ with $s \ge 0$. What is $\mathbf v_\perp\cdot\mathbf v'_\perp$? How many of the $\mathbf v_\perp$ can be zero?
3. (b) Minimise $(1 - g)^2 + \kappa g^2$.

## P5
1. $f_{11} = 16$, $f_{00} = -14$, $f_{10} = 0$, $f_{01} = 7$, where the first index is A.
2. Noising A: $f_{11} - f_{01}$. Denoising A: $f_{10} - f_{00}$.
3. Student-$t$ quantile with 4 degrees of freedom: 2.776.

## P6
1. Patched output: $\tfrac32(S_b + c_b) + \tfrac12(S_s - c_s)$. What should it be?
2. The condition is an equation between a multiple of 3 and a number between $-2$ and 2.
3. $\mathbb V[S] = 1/2$, $\mathbb V[c] = 1/4$.

## C1
1. $L_i = rE_i/\pi + F$.
2. The two radiances change by amounts in the ratio $d$.
3. The total effect is zero; what are the two parts?

## C2
1. Level per test: $0.05/40$.
2. Two-sided critical value: about 3.23.
3. Selection of a maximum.

## C3
1. Partial pooling, Week 1.10.
2. The weight on the network's own estimate is $\sigma_b^2/(\sigma_b^2 + s^2)$.
3. Compare $0.136^2$ with $0.012^2$.
