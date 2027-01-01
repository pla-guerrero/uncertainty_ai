# Hints — Week 1.2

Use the lowest level that unblocks you, and note which in `attempt.md`.

## P1
1. Compare the two sides of the blank separately on $\{X \ge t\}$ and on $\{X < t\}$.
2. The blank is $X$. For (b), apply Markov to $(X - \mu)^2$ with threshold $t^2$.
3. For (c): $\mathbb V[\bar X] = \sigma^2/n$; set $\sigma^2/(n t^2) = \alpha$ and solve for $t$.

## P2
1. A convex function lies below the straight line through two of its points.
2. After taking expectations you should have $(b e^{sa} - a e^{sb})/(b - a)$. Substitute $p = -a/(b - a)$.
3. $\phi(h) = -hp + \log(1 - p + p e^h)$; $\phi''(h) = \tau(1 - \tau)$ with $\tau = p e^h/(1 - p + p e^h)$, and $\tau(1 - \tau) \le 1/4$.

## P3
1. Chernoff: exponentiate, apply Markov, use independence to factorise.
2. You should reach $\exp(-s n\varepsilon + n s^2 (b - a)^2/8)$ for the sum; minimise the quadratic in $s$.
3. For (b): two-sided, so solve $2\exp(-2n\varepsilon^2) = \alpha$. For (c): which variance does each bound use?

## P4
1. Write the tail as a sum of binomial probabilities and differentiate term by term.
2. Each term gives a positive and a negative part; consecutive terms cancel (telescoping).
3. For (b): $P_p(K \le 0) = (1 - p)^n = \alpha/2$. For (c): $(1 - p)^n = 0.05$ and $-\log 0.05 \approx 3$.

## P5
1. What characterises the projection onto a subspace? The residual is orthogonal to every element of it.
2. For (a): show that the candidate is $\mathcal H$-measurable and that $X$ minus it is orthogonal to every bounded $\mathcal H$-measurable $W$, using that such $W$ is also $\mathcal G$-measurable.
3. For (c): minimise $\mathbb E[(\theta - cY)^2] = (1 - c)^2 \tau^2 + c^2 \sigma^2$.

## P6
1. Write $L_n = L_{n-1} \cdot q(X_n)/p(X_n)$ and take out what is known.
2. $\mathbb E_p[q(X)/p(X)] = \int q(x)\,dx = 1$.
3. For (c): by the law of large numbers, $\frac1n \log L_n \to \mathbb E_q[\log(q/p)]$, the Kullback–Leibler divergence from $q$ to $p$.

## C1
1. What does the "$\pm 0.8\,\%$" assume about the 5000 pixels?
2. Two things are in doubt: the independence of the pixels, and the reference values themselves.
3. Neighbouring pixels share calibration and atmospheric errors; and a reference with its own uncertainty widens the spread of differences.

## C2
1. Count the degree of homogeneity of $y$ in $(x_1, x_2)$.
2. $y$ is unchanged when both inputs are multiplied by the same factor.
3. For (a): $c_1 = 2x_2/(x_1 + x_2)^2$, $c_2 = -2x_1/(x_1 + x_2)^2$.

## C3
1. Which of the interval constructions you know needs which assumption?
2. (b) uses Student's $t$ with 24 degrees of freedom. (c) uses Hoeffding with range 25.
3. $t_{0.975, 24} = 2.064$; Hoeffding half-width $= 25\sqrt{\log(40)/50}$.
