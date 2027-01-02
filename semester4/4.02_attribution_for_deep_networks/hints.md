# Hints — Week 4.2

## P1
1. $\Delta\mathbf x = \Delta r\,\mathbf g + \Delta F\,\mathbf 1$.
2. Band attributions: multiply by $\boldsymbol\beta$ entry by entry. The function is linear, so no integral is needed.
3. In $(r, F)$ the coefficients are $\boldsymbol\beta^\top\mathbf g$ and $\boldsymbol\beta^\top\mathbf 1$.

## P2
1. Define $h(\alpha) = f(\mathbf x' + \alpha\,\Delta\mathbf x)$. What is $h(1) - h(0)$?
2. The fundamental theorem needs $h$ absolutely continuous; the chain rule needs $f$ differentiable at almost every point of the path.
3. In (b) the gradient is $(1 - s, s)$ with $s = \mathrm{relu}'(0)$, everywhere on the path.

## P3
1. The unit is active at $\mathbf z$: $2 - 0.5 - 1 = 0.5$.
2. Along the path the argument is $1.5\alpha - 1$.
3. The gradient is zero for $\alpha < 2/3$.

## P4
1. $\rho(w) = w + \gamma\max(w, 0)$ doubles positive weights for $\gamma = 1$.
2. Denominator for $\gamma = 1$: $4 - 1 = 3$; with the split weights $6 - 1 - 1 = 4$.
3. Compare the relevance of the first input in the two versions.

## P5
1. The derivative of a spatial mean with respect to each position is $1/4$.
2. $\alpha = (0.5, -0.25)$.
3. The sum before the ReLU is $f$ minus the head's bias.

## P6
1. Gradient $e^{-3}$; path average $(1 - e^{-3})/3$.
2. The law of propagation uses the derivative at the estimate.
3. Exact spread for normal $F$: $e^{-F}$ is log-normal.

## C1
1. A common relative error $\varepsilon$ changes the output by $\varepsilon\,\mathbf J\mathbf x$.
2. Week 1.1, Euler's identity: for the retrieval $\mathbf J\mathbf x = F$.
3. For the network $\mathbf J\mathbf x = 105.40 - 102.86$.

## C2
1. The attribution is the coefficient times the displacement, in $(r, F)$.
2. The coefficient 0.584 is an attenuation (Week 3.2).
3. Completeness refers to the model's output, not to the truth.

## C3
1. $t = \rho\sqrt{34}/\sqrt{1 - \rho^2}$ with 34 degrees of freedom; the two-sided 5 % point is 2.03.
2. $1 - 0.95^{20}$.
3. How many independent patches are there really?
