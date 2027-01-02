# Hints — Week 3.8

## P1
1. Settled variance: each member reports noise plus its own squared misfit.
2. Mean of squares = square of the mean + variance.
3. The squared error of the ensemble mean contains $\bar b^2$ and the noise. The variance over members is in both reported terms and in neither of these.

## P2
1. $(I - H)\mathbf y = (I - H)\mathbf m + (I - H)\boldsymbol\varepsilon$; $\operatorname{tr}(I - H) = N - p$.
2. $\varphi^\top(\Phi^\top\Phi)^{-1}\varphi = \max_{\mathbf w}(\mathbf w^\top\varphi)^2/\lVert\Phi\mathbf w\rVert^2$.
3. For (c), minimise $\tfrac12\log s + c/2s$ over $s$; then ask which coefficients minimise $\mathbb E_x\,b_w^2$.

## P3
1. Expectations over a hull are extreme at the listed points.
2. The loss without irrigation is $4P(\text{drought})$.
3. For (c), write the point as a mixture with weights $w_1, w_2, w_3$ and solve: one weight comes out negative.

## P4
1. Four products of masses; intersect the sets.
2. In (b) three of the four products have an empty intersection.
3. Bayes: multiply the likelihoods class by class.

## P5
1. Noise: $0.733/30$. Largest bias: $(A + B)a + Fa_c$.
2. Credal half-width: $\beta_\text{max} + 1.645\,s$.
3. The difference of two independent rectangular errors is triangular on $\pm2a$.

## P6
1. $P(Z = 1) = \tfrac12$ for every $q$.
2. $P(Y = \text{heads}, Z = 1) = q/2$.
3. The supremum of the contour over $t < 1$ is approached at $t = 1$; the necessity of a set is one minus the possibility of its complement.

## C1
1. A set described by two moments (Week 1.2).
2. Chebyshev: $P(\lvert X\rvert \ge ku) \le 1/k^2$.
3. Is the bound attained? Put mass at $0$ and at $\pm ku$.

## C2
1. Week 1.9: the posterior mean is a weighted average.
2. Weight of the prior: $62\,500/756\,944$.
3. The set of posterior means is an interval whose width is that weight times 0.008.

## C3
1. Week 1.5: shot noise, read noise, response non-uniformity.
2. Which of them is redrawn from frame to frame?
3. A fixed pattern is the same in all frames and differs between pixels.
