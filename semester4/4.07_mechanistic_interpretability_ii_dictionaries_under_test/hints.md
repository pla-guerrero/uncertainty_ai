# Hints — Week 4.7

## P1
1. $\lambda = \sigma^2/b$.
2. Subtract $\lambda$ and cut at zero. The refit for orthonormal atoms returns $a_1$.
3. Complete the square in $-(a - z)^2/2\sigma^2 - z/b$.

## P2
1. Three factors: likelihood, prior of the codes, flat prior of the dictionary.
2. At $z = 0$ the subdifferential of $|z|$ is $[-1, 1]$.
3. $G_S^{-1}(1, 1)^\top = (1, 1)^\top/(1 + \rho)$ for two atoms with cosine $\rho$.

## P3
1. Multiply $D$ by $c$ and divide the codes by $c$.
2. Set the derivative $-\lambda A/c^2 + \omega c$ to zero.
3. The minimal value is proportional to $A^{2/3}$; compare $2^{2/3}$ with $1 + 1$.

## P4
1. $\mu \ge \sqrt{(m-n)/(n(m-1))}$ and $k < \tfrac12(1 + 1/\mu)$.
2. When both are on: $1 + 1$ against the length of $\mathbf d_1 + \mathbf d_2$.
3. Every frequent combination is a candidate for an atom of its own.

## P5
1. The number on, $N$, is binomial with 64 trials and mean 3.
2. Missed share: $\mathbb E(N - 3)_+/3$. False alarms: $\mathbb E(3 - N)_+$ spread over 61 inactive features on average.
3. $\mathbb E(N - 3)_+ = \mathbb E(3 - N)_+$, because $\mathbb E N = 3$.

## P6
1. Who may choose anew for each sample?
2. Six principal components hold 98.7 % of the embedding's variance.
3. A control should share everything with the candidate except the property claimed.

## C1
1. Conditions L1 and L2 of Week 1.14.
2. For $a > \lambda$ the mode is interior and the curvature is $1/\sigma^2$.
3. For the quality just above $\lambda$, look at how much of that normal lies below zero.

## C2
1. Week 1.4: the best of many.
2. The expected largest $|Z|$ among 128 independent standard normal variables is 2.83.
3. Choose on one part of the data, score on another.

## C3
1. Along which direction does reflectance move the pair, and along which does fluorescence?
2. The retrieval's sensitivities are large and of opposite sign.
3. Apply the retrieval to the reconstruction.
