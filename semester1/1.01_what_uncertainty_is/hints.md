# Hints — Week 1.1

Three levels per problem. Use the lowest that unblocks you, and note in `attempt.md` which level you used.

## P1
1. Which term of the boxed formula in the notes involves both inputs?
2. The cross term is $2 c_1 c_2\, r\, u_1 u_2$.
3. With $c_1 = x_2$, $c_2 = x_1$: the cross term is $2 x_1 x_2\, r\, u_1 u_2$; dividing by $y^2 = x_1^2 x_2^2$ gives $2 r (u_1/x_1)(u_2/x_2)$.

## P2
1. What do $x_1$ and $x_2$ share, and what does each have alone?
2. To first order the relative deviation of $x_1$ is $\epsilon_g + \epsilon_a$ and of $x_2$ is $\epsilon_g + \epsilon_b$. Compute their variances and their covariance.
3. $\mathrm{Cov}(\epsilon_g + \epsilon_a, \epsilon_g + \epsilon_b) = \mathbb{V}[\epsilon_g] = u_g^2$. Then use the relative form with $p = (1, -1)$.

## P3
1. Which two formulas in the notes use the Hessian?
2. Bias $= \tfrac12 H u^2$; variance correction $= (\tfrac12 H^2 + c\,T)u^4$ for one normal input, with $T = f'''$.
3. $H = 2/x^3$, $T = -6/x^4$. For (c): what is the density of a normal $X$ at zero, and how does $1/x$ behave there?

## P4
1. Use the quotient rule with $D = E_\text{out} - E_\text{in}$; only the irradiances appear in the denominator.
2. For (b), either multiply out the coefficients from (a), or argue from what happens to $F$ when both radiances (or both irradiances) are multiplied by the same $\lambda$.
3. For (d): with $r = 1$ the two radiance contributions add linearly with their signs, $u_c = |c_1 u_1 + c_2 u_2|$. Write $u_1 = w L_\text{in}$, $u_2 = w(1 + \eta) L_\text{out}$ and use the identity from (b).

## P5
1. Which quantities enter $c$, and what limits the knowledge of each?
2. Four components: noise of the mean DN, digitisation, dark level, spectrometer. Convert each to a relative uncertainty of $c$.
3. Rounding to integers is a rectangular error of half-width 0.5 DN on each frame, independent between frames. The certificate gives $u = U/k$. For (d), use the corollary of section 6 of the notes.

## P6
1. Write down the urn's content after the first draw.
2. $P(\text{red}, \text{black}) = \tfrac12 \cdot \tfrac13$. For (c), look at the numerators and denominators of the product for a general sequence.
3. Denominators are $2, 3, \dots, n+1$ regardless of the sequence. Numerators for the reds are $1, 2, \dots, s$ in some order of occurrence, for the blacks $1, \dots, n-s$. For (d), compare with the integral given.

## P7
1. Condition on $\theta$: what are $\mathbb{E}[Y \mid \theta]$ and $\mathbb{V}[Y \mid \theta]$?
2. Aleatoric $= \mathbb{E}[\theta(1 - \theta)]$, epistemic $= \mathbb{V}[\theta]$. For the uniform prior, $\mathbb{E}[\theta] = \tfrac12$ and $\mathbb{E}[\theta^2] = \tfrac13$.
3. For (b): the posterior variance of a Beta distribution shrinks like $1/n$ and its mean tends to $\theta_0$.

## P8
1. A 95 % interval is the central region containing probability 0.95. Find its half-width $t$, then $k = t/u$.
2. Rectangular: $P(|X| \le t) = t/a$. Triangular: $P(|X| \le t) = 1 - (1 - t/a)^2$.
3. Rectangular: $t = 0.95a$ and $u = a/\sqrt3$. Triangular: $t = a(1 - \sqrt{0.05})$ and $u = a/\sqrt6$.
