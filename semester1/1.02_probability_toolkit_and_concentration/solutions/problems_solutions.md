# Solutions — Week 1.2

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The residual $X - \mathbb E[X \mid \mathcal G]$ is orthogonal to every $\mathcal G$-measurable variable, and $\mathbb E[X \mid \mathcal G] - \mathbb E X$ is $\mathcal G$-measurable. Their inner product, which is the cross term, is zero.

**Section 6.** Independence was used once, to write $\mathbb E[e^{sS}] = \prod_i \mathbb E[e^{s(X_i - \mu_i)}]$. For martingale differences $D_i$ the product is replaced by iterated conditioning: $\mathbb E[e^{sS_n}] = \mathbb E\big[e^{sS_{n-1}}\, \mathbb E[e^{sD_n} \mid \mathcal F_{n-1}]\big]$, and the lemma is applied to the conditional expectation. The Chernoff step and the optimisation over $s$ are unchanged.

**Section 10.** A block mean of 50 indicators near 0.95 takes few values, is bounded above by 1 and is strongly left-skewed, so with 80 blocks the $t$-interval's normal approximation for the mean of block means is still imperfect: the interval is symmetric where the sampling distribution is not. More blocks, or an interval built for skewed data, closes the gap.

---

## P1

(a) The blank is $X$: on $\{X \ge t\}$ the left side is $t \le X$; on $\{X < t\}$ it is $0 \le X$ because $X \ge 0$. Taking expectations, $t\,P(X \ge t) \le \mathbb E[X]$.

(b) $(X - \mu)^2 \ge 0$, so $P(|X - \mu| \ge t) = P\big((X - \mu)^2 \ge t^2\big) \le \mathbb E[(X - \mu)^2]/t^2 = \sigma^2/t^2$.

(c) $\mathbb V[\bar X] = \sigma^2/n$ by independence. Setting $\sigma^2/(n t^2) = \alpha$ gives $t = \sigma/\sqrt{n\alpha}$, so $\bar X \pm \sigma/\sqrt{n \alpha}$ has coverage at least $1 - \alpha$. For $\alpha = 0.05$ the factor is $1/\sqrt{0.05} = 4.47$ against $1.96$: wider by 2.28. That is the price of assuming nothing about the shape.

## P2

As in the notes, section 6. The steps to be marked:

1. Chord bound from convexity: $e^{sx} \le \frac{b - x}{b - a} e^{sa} + \frac{x - a}{b - a} e^{sb}$ for $x \in [a, b]$.
2. Expectation with $\mathbb E X = 0$: $\mathbb E\, e^{sX} \le (b e^{sa} - a e^{sb})/(b - a)$.
3. With $h = s(b - a)$, $p = -a/(b - a)$: $sa = -hp$ and $sb = h(1 - p)$, so the bound is $(1 - p) e^{-hp} + p\, e^{h(1 - p)} = e^{-hp}(1 - p + p e^{h}) = e^{\phi(h)}$.
4. $\phi'(h) = -p + \tau(h)$ with $\tau = p e^h/(1 - p + p e^h)$, so $\phi'(0) = 0$; $\phi''(h) = \tau(1 - \tau) \le \tfrac14$.
5. Taylor with Lagrange remainder: $\phi(h) = \tfrac12 \phi''(\xi) h^2 \le h^2/8$.

Note that $a \le 0 \le b$ is forced by $\mathbb E X = 0$, which is what makes $p \in [0, 1]$.

## P3

(a) For $s > 0$, with $S_n = \sum_i (X_i - \mu)$:

$$P(\bar X - \mu \ge \varepsilon) = P(S_n \ge n\varepsilon) \le e^{-sn\varepsilon} \prod_i \mathbb E\, e^{s(X_i - \mu)} \le \exp\!\Big(-sn\varepsilon + \frac{n s^2 (b - a)^2}{8}\Big) .$$

The exponent is minimised at $s = 4\varepsilon/(b - a)^2$, where it equals $-2n\varepsilon^2/(b - a)^2$.

(b) Indicators have $b - a = 1$. Two-sided: $2 e^{-2n\varepsilon^2} \le \alpha$ gives $n \ge \log(2/\alpha)/(2\varepsilon^2) = \log(40)/(2 \times 10^{-4}) = 18\,445$.

(c) Neither is wrong. Hoeffding must hold for every distribution on $[0, 1]$, so it effectively budgets for the largest possible variance, $\tfrac14$ at $p = \tfrac12$, and it is a bound, not an approximation. The normal figure uses the actual variance at $p = 0.95$, which is $0.0475$, about a fifth of the worst case, and a tail constant that is exact only asymptotically. The ratio of variances, $0.25/0.0475 = 5.3$, times the ratio of tail constants, $2\log(40)/1.96^2 = 7.38/3.84 = 1.92$, gives the factor of ten. If you know the coverage is near 0.95, Bernstein or the exact binomial interval recovers most of it.

## P4

(a) $P_p(K \ge k) = \sum_{j = k}^{n} \binom{n}{j} p^j (1 - p)^{n - j}$. Differentiating one term:

$$\frac{d}{dp} \binom{n}{j} p^j (1 - p)^{n - j} = \underbrace{\frac{n!}{(j - 1)!\,(n - j)!}\, p^{j - 1} (1 - p)^{n - j}}_{A_j} - \underbrace{\frac{n!}{j!\,(n - j - 1)!}\, p^{j} (1 - p)^{n - j - 1}}_{A_{j + 1}},$$

with the second part absent for $j = n$. The sum telescopes to $A_k = \frac{n!}{(k - 1)!\,(n - k)!}\, p^{k - 1} (1 - p)^{n - k}$. This is the $\mathrm{Beta}(k, n - k + 1)$ density, and both sides vanish at $p = 0$, so $P_p(K \ge k)$ is that distribution function.

(b) For $k = 0$ the lower limit is 0 and the upper limit solves $P_p(K \le 0) = (1 - p)^n = \alpha/2$: $p_\text{hi} = 1 - (\alpha/2)^{1/n}$. For $n = 10$: $1 - 0.025^{0.1} = 0.3085$.

(c) One-sided: $(1 - p)^n = 0.05$ gives $p = 1 - 0.05^{1/n} \approx -\log(0.05)/n = 2.996/n$. For $n = 100$ the exact value is 0.0295 against $3/n = 0.03$.

## P5

(a) Let $Z = \mathbb E[X \mid \mathcal H]$. It is $\mathcal H$-measurable, so we must show that $\mathbb E[X \mid \mathcal G] - Z$ is orthogonal to every bounded $\mathcal H$-measurable $W$. Write

$$\mathbb E\big[(\mathbb E[X \mid \mathcal G] - Z) W\big] = \mathbb E\big[(\mathbb E[X \mid \mathcal G] - X) W\big] + \mathbb E\big[(X - Z) W\big] .$$

The first term is zero because $W$ is also $\mathcal G$-measurable ($\mathcal H \subseteq \mathcal G$) and the residual of the projection onto $\mathcal G$ is orthogonal to it. The second is zero by the definition of $Z$. So $Z$ is the projection of $\mathbb E[X \mid \mathcal G]$ onto the $\mathcal H$-measurable variables.

(b) $X - \mathbb E X = R + Q$ with $R = X - \mathbb E[X \mid \mathcal G]$ and $Q = \mathbb E[X \mid \mathcal G] - \mathbb E X$. $Q$ is $\mathcal G$-measurable, so $\mathbb E[RQ] = 0$ and $\mathbb V[X] = \mathbb E[R^2] + \mathbb E[Q^2]$. By the tower property $\mathbb E[R^2] = \mathbb E\big[\mathbb E[R^2 \mid \mathcal G]\big] = \mathbb E[\mathbb V[X \mid \mathcal G]]$, and $\mathbb E[Q^2] = \mathbb V[\mathbb E[X \mid \mathcal G]]$ because $\mathbb E[Q] = 0$.

(c) $\mathbb E[(\theta - cY)^2] = (1 - c)^2 \tau^2 + c^2 \sigma^2$. Setting the derivative to zero: $c^\ast = \tau^2/(\tau^2 + \sigma^2)$, with error $\tau^2 \sigma^2/(\tau^2 + \sigma^2)$, smaller than both $\tau^2$ (ignore the data) and $\sigma^2$ (use $Y$ as it is). It is the projection of $\theta$ onto the line spanned by $Y$: $c^\ast = \langle \theta, Y\rangle / \langle Y, Y\rangle$. The estimate is shrunk towards the prior mean by the ratio of signal variance to total variance. For jointly normal variables this linear projection is the conditional expectation itself; the same formula returns as the Kalman gain and as the posterior mean of Week 1.9.

## P6

(a) $L_{n - 1}$ is $\mathcal F_{n - 1}$-measurable and $X_n$ is independent of $\mathcal F_{n - 1}$, so

$$\mathbb E[L_n \mid \mathcal F_{n - 1}] = L_{n - 1}\, \mathbb E\!\left[\frac{q(X_n)}{p(X_n)}\right] = L_{n - 1} \int \frac{q(x)}{p(x)}\, p(x)\, dx = L_{n - 1} \int q(x)\, dx = L_{n - 1} .$$

The condition on the supports makes the integral over $\{p > 0\}$ equal to 1. By the tower property $\mathbb E[L_n] = \mathbb E[L_0] = 1$.

(b) $L_n \ge 0$ and $\mathbb E[L_n] = 1$, so $P(L_n \ge 20) \le 1/20 = 0.05$. Under the null, a likelihood ratio of 20 against it is seen with probability at most 5 %, for any $n$ fixed in advance.

(c) Under $q$, $\frac1n \log L_n \to \mathbb E_q[\log(q(X)/p(X))] = \mathrm{KL}(q \,\|\, p) > 0$: $L_n$ grows exponentially. For Bernoulli with $p = 0.95$, $q = 0.90$:

$$\mathrm{KL} = 0.9 \log\frac{0.90}{0.95} + 0.1 \log\frac{0.10}{0.05} = -0.0487 + 0.0693 = 0.0207 \text{ nats per observation},$$

so $\log L_n$ reaches $\log 20 = 3.0$ after about $3.0/0.0207 \approx 145$ observations on average.

---

## C1

1. **The "$\pm 0.8\,\%$" assumes 5000 independent cases.** Pixels of one orthomosaic share calibration, illumination and atmospheric errors and are spatially correlated, so the effective sample size is far smaller and the interval for the coverage far wider. With a design effect of 11, as in the notes, the half-width would be $0.8\,\% \times \sqrt{11} = 2.7\,\%$, and 92 % would no longer be distinguishable from 95 %.
2. **The reference is not the truth.** If the reference values carry their own uncertainty, the differences between estimate and reference scatter more than the estimate's own error. Intervals that are correct for the estimate alone will then appear to under-cover. The check has to be made on intervals for the difference, with the reference uncertainty included.

Ask for: the spatial correlation length of the residuals, or a block-wise analysis with blocks larger than that length; and the uncertainty of the reference, with its own correlation structure.

## C2

(a) $y = 0.6667$. $c_1 = 2x_2/(x_1 + x_2)^2 = 0.2/0.36 = 0.5556$ and $c_2 = -2x_1/(x_1 + x_2)^2 = -2.7778$. With $u_1 = 0.010$ and $u_2 = 0.002$:

$$u(y) = \sqrt{(0.5556 \times 0.010)^2 + (2.7778 \times 0.002)^2} = \sqrt{2 \times 0.005556^2} = 0.0079 .$$

(b) Zero, to first order and exactly: $y$ is homogeneous of degree zero, so multiplying both inputs by the same factor does not change it. In the language of Week 1.1, $c_1 x_1 + c_2 x_2 = 0$, and a common relative error $\varepsilon$ contributes $\varepsilon (c_1 x_1 + c_2 x_2)$.

## C3

(a) $u = s/\sqrt n = 2.0/5 = 0.40$, a Type A evaluation.

(b) $12.40 \pm t_{0.975, 24} \times 0.40 = 12.40 \pm 2.064 \times 0.40 = 12.40 \pm 0.83$. The factor exceeds 1.96 because $\sigma$ is replaced by its estimate $s$; the ratio $(\bar X - \mu)/(s/\sqrt n)$ follows Student's $t$ with 24 degrees of freedom, whose tails are heavier than the normal's.

(c) Hoeffding with range 25: half-width $25 \sqrt{\log(40)/(2 \times 25)} = 25 \times 0.2716 = 6.79$, so $12.40 \pm 6.79$. It is eight times wider than (b). What it buys is a guarantee that holds for 25 readings from any distribution on $[0, 25]$, with no appeal to normality or to large $n$. What it wastes is the information in $s$: the readings visibly vary far less than the range allows. An interval that uses the observed variance without assuming normality (an empirical Bernstein bound) sits between the two.
