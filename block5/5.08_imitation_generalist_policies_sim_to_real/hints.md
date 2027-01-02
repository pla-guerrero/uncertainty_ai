# Hints — Week 5.8

## P1
1. "Still on after $t$ steps" means $t$ times no leaving.
2. Geometric sum: $\sum_{t=1}^T(1 - \epsilon)^t = (1 - \epsilon)\big(1 - (1 - \epsilon)^T\big)/\epsilon$.
3. For (b), the average error is $\epsilon$ if the whole budget $T\epsilon$ is spent at one step. Which step is the most expensive?

## P2
1. Before the first disagreement the two runs are identical, so their costs cancel.
2. The learner's state at the first disagreement is a state of the expert. For (b): $\mathbb E[c(s_t, a_t) + V_{t+1}^\ast(s_{t+1}) \mid s_t, a_t] = Q_t^\ast(s_t, a_t)$.
3. For (c): each term of the lemma is 0 when the actions agree and at most $u$ otherwise; then average over the rounds and use the definition of regret.

## P3
1. A squared loss gives the mean, an absolute loss the median (Week 1.12).
2. Log-odds of the two modes given $a_t$: difference of two squared distances over $2(1 - t)^2$.
3. The slope of $\mathbb E[a \mid a_t] - a_t$ at zero is $t\,m^2/(1 - t)^2 - 1$. Solve the quadratic equation in $t$.

## P4
1. $k = \lceil(n + 1)(1 - \alpha)\rceil$; the false-alarm probability without ties is $1 - k/(n + 1)$.
2. $1 - 0.9^8$.
3. Bayes' rule with the base rate 0.2. For (d), count ranks from below and use failed episodes.

## P5
1. Put $y = w^2$; the objective is a parabola in $y$.
2. $\mathbb E[Q^2] = (1 + v^2)\,\bar Q^2$.
3. $\log Q = 2\log\kappa - \log\mu + \text{const}$; propagate (Week 1.1).

## P6
1. $ds = v\,dt$ and $dt = dv/\dot v$: integrate $v/(\mu g + c_dv)$ from 0 to $v$.
2. $\ln(1 + z) = z - z^2/2 + z^3/3 - \dots$
3. For (c): first the speed that the fitted simulator computes, $\sqrt{2\mu_\text{eff}\,g\,D}$, then the real distance at that speed.

## C1
1. No error in $n$ trials: solve $(1 - \epsilon)^n = 0.05$.
2. $\epsilon \le 3.0/n$.
3. States of one flight are not independent. What is the number of independent units?

## C2
1. Without drag, $s$ depends on the parameters through one number.
2. The posterior is a ridge. Along it the prior decides (Week 2.6).
3. Which combination does the push need?

## C3
1. Binomial tail with $n = 40$ and success probability 0.1, at 9 or more.
2. The threshold itself has sampling error: its false-alarm probability is a Beta variable (Week 2.11).
3. Repeated looks: Week 1.4.
