# Hints — Week 1.5

## P1
1. For a Poisson variable, what is the relation between mean and variance?
2. $\mathbb V[KN] = K^2 \mathbb V[N] = K^2 \nu$, and $S = K\nu$.
3. For (b): everything before the second stage is multiplied by 2, including the read noise. Convert DN to electrons by dividing by the gain in force.

## P2
1. What happens to $m_i$ in the difference, and in the sum?
2. $A_i - B_i = a_i - b_i$; $\tfrac12(A_i + B_i) = m_i + \tfrac12(a_i + b_i)$.
3. Subtract half the result of (a), divided by 2 again, from (b): $\mathbb V[\tfrac12(A+B)] - \tfrac14 \mathbb V[A - B]$.

## P3
1. Set pairs of terms of $\sigma^2(S)$ equal.
2. $KS = \sigma_r^2$ and $(pS)^2 = KS$.
3. For (c): averaging divides the temporal variance by 1000 and leaves $(pS)^2$ unchanged.

## P4
1. The slope through two points, and the propagation law for a difference.
2. $u(v) = v\sqrt{2/(n-1)}$ for each point.
3. For (c): the difference gains a term $\delta\, g_i S$. Its mean over pixels is $\delta S$; its variance over pixels is $(\delta p S)^2$. Which of the two enters a *variance* of the difference?

## P5
1. A straight line through the three points.
2. Slope $= (104.0 - 100.4)/(0.020 - 0.002)$.
3. Dark shot noise variance is $K$ times the dark signal. For (c), the error in radiance is the offset error divided by the signal.

## P6
1. Treat the two contributions separately and add the variances.
2. White noise: block means have variance $\sigma^2/m$, and half the mean squared difference of two independent ones is $\sigma^2/m$. Drift: successive block means differ by exactly $rm$.
3. Minimise $\sigma^2/m + \tfrac12 r^2 m^2$ over $m$.

## C1
1. What is the relative uncertainty of a Poisson count of $N$?
2. $1/\sqrt N = 10^{-3}$.
3. Full well in electrons is $65\,535/K$.

## C2
1. Relative shot noise is $\sqrt{KS}/S$.
2. Multiply each relative noise by its $|c_i x_i|$ and add in quadrature: the two cameras' shot noises are independent.
3. Averaging $n$ independent pixel-frames divides the noise by $\sqrt n$.

## C3
1. What is $P(Z > 3)$?
2. Expected flags: $5120 \times 0.00135$. For the family-wise rate use a union bound.
3. The threshold is $\Phi^{-1}(1 - 0.05/5120)$, which is the number from Week 1.4.
