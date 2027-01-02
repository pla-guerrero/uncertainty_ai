# Hints — Week 2.3

## P1
1. A term belongs to the decomposition if it integrates to zero over each of its own arguments. Check the three terms of $Y$ as they stand.
2. $V_{12} = \mathbb E[X_1^2X_2^2] = \mathbb E[X_1^2]\,\mathbb E[X_2^2]$. $T_i$ adds the interaction to $S_i$; the Shapley effect adds half of it.
3. For (d) write $X_1 = 1 + Z$ with $Z$ standard normal and multiply out: $(1 + Z)X_2 = X_2 + ZX_2$.

## P2
1. Start from $f_1(x_1) = \mathbb E[Y \mid x_1] - f_0$ and define $f_{12}$ as what is left.
2. $\int f(x_1, x_2)\,p_1(x_1)\,dx_1 = \mathbb E[Y \mid x_2] = f_0 + f_2(x_2)$. This is where independence enters first.
3. For (c): conditioning on $X_i$ integrates over all other inputs, which kills every term containing one of them. For (d): given $X_{\sim i}$ the two outputs are independent and identically distributed, and $\mathbb E[(Y - Y')^2] = 2\,\mathbb V[Y]$ for such a pair.

## P3
1. Which inputs do the rows of $B$ and $A_B^{(i)}$ have in common? The rows of $B$ and $A$?
2. Given $x_i$, $f(B)$ and $f(A_B^{(i)})$ are independent with mean $\mathbb E[Y \mid x_i]$; and $\mathbb E[\mathbb E[Y \mid X_i]^2] = V_i + f_0^2$.
3. For (b): the product of two independent centred variables of variance $V$ has variance $V^2$. For (c): the design has $A$, $B$ and $k$ hybrids, each of $N$ rows; second order adds $k$ more hybrids.

## P4
1. $\mathbb E[\sin x] = 0$ on $(-\pi, \pi)$. Compute $\mathbb E[Y \mid x_1]$, $\mathbb E[Y \mid x_2]$, $\mathbb E[Y \mid x_3]$ in turn.
2. $\mathbb E[Y \mid x_1] = \sin x_1\,(1 + b\,\pi^4/5) + a/2$, and $\mathbb E[Y \mid x_3] = a/2$. The third term of $f$ splits into a main effect of $x_1$ and an interaction $b\,\sin x_1\,(x_3^4 - \pi^4/5)$.
3. $V_{13} = b^2\,\mathbb E[\sin^2x_1]\,\mathbb V[x_3^4] = b^2 \cdot \tfrac12 \cdot (\pi^8/9 - \pi^8/25)$. Shapley: each input gets its own term and half of the pair's.

## P5
1. $\mathbb E[\theta^2] = h^2/3$ and $\mathbb E[\theta^4] = h^4/5$ for $\theta$ uniform on $(-h, h)$; odd moments vanish.
2. Centre both factors: $R = 1 + W$, $\theta^2 = h^2/3 + q$, and multiply out. Four terms, each with the zero-mean property.
3. $\mathbb V[W] = 1/12$, $\mathbb V[q] = 4h^4/45$; the interaction has the product of the two variances (times $a^2$). For (d): $\mathbb E[\theta^n] = (2.5^{n+1} - 1.5^{n+1})/(n + 1)$, and the linearised standard deviation is $|2a\bar\theta|\,u(\theta)$ with $u(\theta) = 1/\sqrt{12}$.

## P6
1. Variances and covariance of $e_\text{in}$, $e_\text{out}$ follow from those of the independent $\varepsilon_c$, $\varepsilon_d$. $Y$ in terms of the modes is $(A - B)\,\varepsilon_c + \tfrac{A + B}{2}\,\varepsilon_d$.
2. For jointly normal $(Y, X)$: $\mathbb E[Y \mid X] = \mathrm{Cov}(Y, X)\,X/\mathbb V[X]$, so $\mathbb V[\mathbb E[Y \mid X]] = \mathrm{Cov}(Y, X)^2/\mathbb V[X]$.
3. With two inputs there are two orders. Input 1 gains $c(\{1\})$ when first and $1 - c(\{2\})$ when second: $\mathrm{Sh}_1 = \tfrac12[c(\{1\}) + 1 - c(\{2\})]$. The total index of input 1 is $1 - c(\{2\})$.

## C1
1. Week 1.1: for a linear model with independent inputs the share of input $i$ is $c_i^2u_i^2/u_c^2(y)$.
2. Section 6 of this week: those shares are the Sobol indices.
3. Fully correlated: all four errors are one random variable. What is $\mathbb E[Y \mid X_i]$ then?

## C2
1. Week 1.4: family-wise error rate of $m$ independent tests at level $\alpha$.
2. $1 - (1 - \alpha)^m$.
3. Bonferroni: $\alpha/m$.

## C3
1. Week 1.2: the number of covered runs is binomial.
2. Standard deviation of the covered fraction: $\sqrt{p(1 - p)/n}$ with $p = 0.95$.
3. Week 1.11: the probability integral transform and the shape of its histogram.
