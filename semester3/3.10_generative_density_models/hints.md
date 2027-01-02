# Hints — Week 3.10

## P1
1. $x_t$ is a sum of two independent normal variables.
2. $u_t(x) = m + \text{slope} \times (x - tm)$; the divergence is the slope, and the slope is $\tfrac12\,d\log V_t/dt$.
3. For (d): conditional loss = floor + mean squared velocity error, with floor $\pi s_z/2$.

## P2
1. $\nabla p_\sigma(\tilde x) = \int\nabla p(\tilde x \mid z)\,p_\text{data}(z)\,dz$. Divide by $p_\sigma$ and use Bayes' rule.
2. With $\bar g = \mathbb E[g \mid \tilde x]$, the cross term is $\mathbb E\langle s - \bar g, \bar g - g\rangle$. Condition on $\tilde x$.
3. For (c): given $\tilde x$, the variance of $\varepsilon/\sigma$ is its total variance $1/\sigma^2$ minus the variance of its conditional mean, $1/(s_z^2 + \sigma^2)$.

## P3
1. Expand the square; only the cross term contains the unknown score.
2. $\int p\,\langle s, \nabla\log p\rangle = \int\langle s, \nabla p\rangle$; integrate by parts.
3. For (c): write down the boundary term of the integration by parts on $[0, 1]$.

## P4
1. In one dimension $A' = T^{-1}(A)$ is the half line below $\Phi^{-1}(q_A)$.
2. The preimage of the gap is an interval of length at least $w/L$. Does it matter that $T$ is increasing?
3. For (c): change of variables in one dimension, solved for $T'$.

## P5
1. Backwards, the drift in the clock $b$ is $+\tfrac12x - \tfrac{1 + \lambda^2}{2}\gamma x$, and the noise has variance $\lambda^2$ per unit of $b$.
2. For $dx = ax\,db + \lambda\,dw$, $dV/db = 2aV + \lambda^2$.
3. Fixed point: $\lambda^2/\big((1 + \lambda^2)\gamma - 1\big)$.

## P6
1. Velocity given $z$ and $\varepsilon$: $\dot\alpha z + \dot\sigma\varepsilon$. Replace $z$.
2. $\mathbb E[\varepsilon \mid x] = -\sigma s$.
3. Variance-preserving: $\dot\alpha = -\tfrac12\beta\alpha$, and $\alpha^2 + \sigma^2 = 1$ gives $\sigma\dot\sigma = -\alpha\dot\alpha$.

## C1
1. Week 1.13: effective sample size $(\sum w)^2/\sum w^2$.
2. First case: the weight is $1/(1 - \delta)$ or 0.
3. Second case: where no draw lands, no weight can be computed.

## C2
1. Without strays the rank of the true value is uniform (Week 2.6). Let $U$ be its normalised position among exact draws.
2. With strays, a share $\delta + (1 - \delta)U$ of the draws lies below the true value.
3. Standard error of a share 0.1 in $N$ replicates: $0.3/\sqrt N$.

## C3
1. The expected difference of logarithmic scores is a Kullback–Leibler divergence (Week 1.11).
2. For a normal with the same mean and covariance as $p$, $-\mathbb E_p[\log q]$ is the entropy of $q$ itself (Week 1.14).
3. Ask what the reader needs in order to rebuild the posterior.
