# Hints — Week 5.6

## P1
1. The cross term is $\lambda\,\hat U\,\Sigma^{-1}\varepsilon_k$.
2. Corrected costs 3.5, 2, 3.0; subtract 2 and take $e^{-c/\lambda}$.
3. Only differences of costs matter. Multiplying $S$ by 10 does not multiply the cross term.

## P2
1. $S = -\lambda\log(q^\ast/p) + \mathcal F$.
2. After insertion the objective is $\mathcal F + \lambda\,\mathrm{KL}(q\|q^\ast)$.
3. $\log p(V)/q_{\hat U}(V)$ with $V = \hat U + \varepsilon$: expand the two quadratic forms; one term does not depend on the sample.

## P3
1. $Y \ge t$ implies $(Y + s)^2 \ge (t + s)^2$ for $s \ge 0$. Markov, then choose $s$.
2. Bound: $1.09 + 0.64 + \kappa \times 0.38$.
3. (c) The mean is off by one standard deviation: $1 - \Phi(1.645 - 1)$. (d) $\delta/20$ per step.

## P4
1. Differentiate $e^{\gamma t}h$.
2. The correction is along $\mathbf a$: $\mathbf u = \mathbf u_0 + \eta\mathbf a$, with $\eta = 0$ or the constraint active.
3. $\mathbf n = (0, 1)$; $c = -(\lVert\mathbf v\rVert^2 - \dot h^2)/\lVert\mathbf p\rVert - 4\dot h - 4h$; the protected set needs $h \ge 0$ and $\psi = \dot h + 2h \ge 0$.

## P5
1. $x_{k+1} = (1 - \gamma T_s)x_k$.
2. Apply the invariance argument to $\psi + \epsilon/k_2$, then to $h + \epsilon/(k_1k_2)$.
3. Equality: everything at rest with a constant error. Price: later and harder interventions, and faster sampling.

## P6
1. $k = \lceil 31(1 - \alpha)\rceil$, and $k \le 30$ is required.
2. A share of steps is not a share of flights.
3. $(1 - p)^{n} = 0.05$.

## C1
1. Week 2.11, section 6.
2. $k = 181$.
3. Beta$(181, 20)$.

## C2
1. Week 1.1: the variance of an average with equal correlations.
2. $\sigma^2\big(\rho + (1 - \rho)/N\big)$.
3. The shared part does not average out.

## C3
1. Covariate shift means that the law of $\mathbf d$ given $y$ is the same under A and B.
2. What decided $y$ in the flights of A?
3. Weeks 3.7 and 4.8.
