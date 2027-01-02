# Hints — Week 4.12

## P1
1. Result 1(b) with $a \to 0$.
2. The trace of a $32 \times 32$ identity is 32.
3. (d) $u_\text{ep}$ is the uncertainty of the weights under the assumption that the relation is linear out to that tile.

## P2
1. The function is quadratic in $(b, \mathbf w)$: what is the remainder of its second-order expansion?
2. Gradient zero: $b = \bar y$; $(Z^\top Z/\sigma^2 + aI)\mathbf w = Z^\top\mathbf y/\sigma^2$. Mixed block: $\mathbf 1^\top Z/\sigma^2$.
3. Take $\sigma^2/n$ out of $V = (\tfrac n{\sigma^2}S + aI)^{-1}$.

## P3
1. Replace $s(f)$ by $\Phi(\lambda f)$ with the same slope at zero.
2. $\Phi(\lambda f)$ is the probability that a standard normal variable is below $\lambda f$.
3. Limit: $m$ grows like $t$, $v$ like $t^2$.

## P4
1. Write $(L_\text{out}, L_\text{in}) = B(\epsilon_r, \epsilon_F)$ with $B = \begin{pmatrix}15.28 & 0.5\\ 6.11 & 0.5\end{pmatrix}$; the covariance is $BB^\top$.
2. Trace 271.30, determinant $(\det B)^2 = 21.01$.
3. Share of $F$: $(\mathbf e^\top\mathbf b_F)^2/\lambda_1$ with $\mathbf b_F$ the second column. For (c), the head can only predict the home mean.

## P5
1. Error between $-0.947$ and $0.947$.
2. $\lceil(n + 1)(1 - \alpha)\rceil \le n$.
3. What is exchangeable with the new region: a tile, or a region?

## P6
1. Week 3.7: the best AUROC for a normal shift by $\Delta$ standard deviations is $\Phi(\Delta/\sqrt2)$.
2. $d_\text{TV} = 2\Phi(\Delta/2) - 1$.
3. $x_2$ is independent of $x_1$: what does the best head on the embedding predict?

## C1
1. Week 2.11: the coverage given the calibration set has a Beta distribution.
2. $\mathrm{Beta}(361, 40)$; add the binomial noise of 1000 tiles.
3. Combined standard deviation 0.018.

## C2
1. Is the training objective convex?
2. Week 3.5, Result 2: the spread estimates $v_\text{init}$.
3. Which of the sources of variance is common to all members?

## C3
1. The contrast changes by $-\delta d\,L_\text{out}$.
2. The contrast contains $(1 - d)F$.
3. Standardisation subtracts the home mean. What happens when $d$ itself changes (Week 1.8)?
