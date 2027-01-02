# Hints — Week 5.3

## P1
1. The increment is the log of a ratio of two probabilities of *the same reading*.
2. "Free" has probability 0.2 over an occupied cell and 0.9 over a free one.
3. For (c): $\operatorname{logit}0.667 = 0.69$; the correct increment is $0.69 - \ell_0$.

## P2
1. Three of the four maps are compatible with "yes".
2. The inverse model is $p(m_1 = 1 \mid \text{yes}) = 2/3$, log-odds $\ln2$; $\ell_0 = 0$.
3. Given $m_1 = 0$: before any reading the second cell is occupied with probability $1/2$; after one "yes" with certainty.

## P3
1. Sum over the hidden value $b$.
2. $h_1 = 0.5 + 0.5p$, $h_0 = 0.5p$.
3. In (b) the frequency tends to $h_b$. There are four values, two for each state of the cell.

## P4
1. $\partial R/\partial b = o$ and $\partial R/\partial o = b$; from behind $R_\ast = ob + (1 - o)$.
2. $H = J^\top J/\sigma^2 + 4I$.
3. Split $J_\ast$ into a part along $J$ and a part orthogonal to it: $H^{-1}$ is $1/4$ on the orthogonal part. For (c): the trace criterion sees only the squares of the entries of $J_\ast$.

## P5
1. Remove the pixel with $u = 4$ first, then $u = 3$, then $u = 2$.
2. Means of what remains, divided by 2.5.
3. For (c): $\int_0^t x e^{-x^2/2}dx = 1 - e^{-t^2/2}$.

## P6
1. The Gaussian log-likelihood is maximised by matching two moments.
2. The absolute error is minimised by a median.
3. Ask of each prediction: is there a surface at that depth?

## C1
1. Week 1.1: the variance of a mean of correlated values.
2. $\sigma^2\big(1 + (n - 1)\rho\big)/n$.
3. Set it equal to $\sigma^2/n_\text{eff}$.

## C2
1. The scene is the cluster (Week 4.13).
2. Mean and standard deviation over four scenes; $t_{0.975, 3} = 3.18$.
3. For a *new scene* the spread between scenes counts once in full and once divided by four.

## C3
1. Which transformations leave AUSE unchanged?
2. A threshold in metres is not invariant under them.
3. Look at errors near the threshold, not at the average over all pixels.
