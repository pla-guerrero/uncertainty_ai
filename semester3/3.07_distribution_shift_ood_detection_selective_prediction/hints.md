# Hints — Week 3.7

## P1
1. The cost of answering is the probability of being wrong; the rule compares it with $c$.
2. Lowest curve: accept in order of increasing $r$ and average what has been accepted.
3. In (d) compare $r/4$ with 0.04, but pay $r$.

## P2
1. Expected cost $= \int p(x)\,[\dots]\,dx$, and the bracket involves the action at $x$ only.
2. For regression, $\mathbb E[(Y - f)^2 \mid x] = \sigma^2 + (m - f)^2$.
3. With $Z = 1 - \max_k\eta_k$ and its density $h$: $\mathcal E = \int_0^t z\,h(z)\,dz$, $\mathcal R = \int_t^1 h(z)\,dz$.

## P3
1. For $Z \ge 0$: $\min(Z, c) = \int_0^c\mathbf 1\{Z > t\}\,dt$.
2. $\eta(x) = 1/(1 + \mathrm e^{-2x})$; $\min(\eta, 1 - \eta) = 0.1$ at $\lvert x\rvert = \tfrac12\ln 9$. Doubled logits halve this.
3. Which ingredient of (a) must be right for the region in which the images are taken?

## P4
1. Consider the sign of $(g^\ast - g)(r - t)$ at one $x$.
2. Take expectations and use $R(g^\ast) \le t$.
3. $\sigma^2(x) = 0.09$ at $x = 0.5$; $\int\sigma^2\,dx = \big[(0.1 + 0.4x)^3/1.2\big]$.

## P5
1. Posterior odds $=$ likelihood ratio $\times$ prior odds; the likelihood ratio stays.
2. Complete the square in $-(y - m)^2/2\sigma^2 + \lambda y$.
3. For (d): $\Phi(\Delta/\sqrt2)$, $2\Phi(\Delta/2) - 1$, $\tfrac12 + \delta - \tfrac12\delta^2$.

## P6
1. $1 - 0.95^{10}$.
2. How many orders of $N$ scores are there, and how many vectors of relative ranks?
3. $\mathbb E[\ln(\kappa p^{\kappa - 1})] = \ln\kappa + 1 - \kappa$ for uniform $p$. For a record score, $p = U/1300$.

## C1
1. The number of errors among the accepted is binomial.
2. Upper Clopper–Pearson limit: the $1 - \alpha$ quantile of $\mathrm{Beta}(k + 1, m - k)$.
3. Union bound over the 20 thresholds.

## C2
1. The stated variance knows the noise only.
2. Week 2.12: the bias of the normalised fluorescence is $rE_\text{out}\,d\,\delta/\big(\pi(1 - d)\big)$.
3. Conditional risk $=$ variance $+$ bias squared.

## C3
1. $3\hat\sigma^2/\sigma^2$ has a chi-square distribution with 3 degrees of freedom.
2. Kept if $\hat\sigma^2 \le c$.
3. Selection cannot change what is the same for all pixels.
