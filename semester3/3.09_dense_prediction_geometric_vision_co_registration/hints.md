# Hints — Week 3.9

## P1
1. $L_\text{in} = L_\text{refl} + F$, and $F$ is uniform: the gradient of $L_\text{in}$ is that of the reflected light.
2. The reflected light in the other band is larger by $1/d$.
3. For (c), add (a) and (b); then recall that displacing everything only moves the map.

## P2
1. Subtract the retrieval with the true radiance from the one with the displaced radiance. Only one term survives.
2. $\mathbb E[(\mathbf g\cdot\boldsymbol\delta)^2] = \mathbf g^\top\mathbb E[\boldsymbol\delta\boldsymbol\delta^\top]\,\mathbf g$; a scalar equals its trace.
3. $\partial_{x_i}\partial_{x'_j}C(\mathbf x - \mathbf x') = -\partial_i\partial_jC$. For the Gaussian form, expand to second order in $h$.

## P3
1. $Z = fb/p$ and $\mathbb V[p] = 2\sigma^2$.
2. Disparity at range $Z_0 - h$ minus disparity at $Z_0$.
3. Both contain $fb/Z^2$, once in the numerator and once in the denominator.

## P4
1. Independent part: $\sqrt{0.22^2 - 0.17^2}$.
2. Coverage: the error has the true standard deviation, the interval has half-width $1.96$ times the stated one.
3. For (b): write the expected sum of log scores. Which distributions does it contain?

## P5
1. $\Sigma_\delta = \sigma_D^2(\sum\mathbf g\mathbf g^\top)^{-1}$.
2. $\mathrm{tr}(MM^{-1})$ is the number of parameters.
3. For (c): which uncertainty shrinks with the number of matches, and which does not?

## P6
1. $L_{\text{in},k} = d_kR_k + F$, $L_{\text{out},k} = R_k + F$.
2. Form $\langle L_\text{in}\rangle - d\,\langle L_\text{out}\rangle$ for the depth in question.
3. For two equal weights the covariance is a quarter of the product of the differences.

## C1
1. Week 1.6: attenuation. Here the "error in the regressor" comes from looking at another place.
2. The slope of $L_\text{in}(\mathbf x + \boldsymbol\delta)$ on $L_\text{out}(\mathbf x)$ is $d\,\rho(\boldsymbol\delta)$.
3. Week 1.7: a relative error of $d$ has gain $-101.86$ at $r = 0.40$.

## C2
1. Three components with three behaviours (Week 2.2).
2. Independent: divide by 32. Registration: multiply the rms by 0.062. Common: leave it.
3. The naive value divides the quadratic sum of the per-pixel terms by 32; decide whether your colleague would include the common term.

## C3
1. Week 2.11: what is exchangeable with what?
2. The pixels of a new tile share errors that no calibration tile has.
3. One score per tile: $k = \lceil 201 \times 0.95\rceil$.
