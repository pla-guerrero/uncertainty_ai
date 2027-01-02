# Solutions — Week 4.1

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Both rules satisfy symmetry, null player and additivity: each is a linear function of $v$, treats players alike and gives a null player nothing. Both fail efficiency. In dividends, the last contribution is $\sum_{T \ni i}c_T$: a joint effect of three players is paid three times. Paying $v(\{i\}) = c_{\{i\}}$ pays no joint effect at all. In the variance game with independent inputs these are the total index $T_i$ and the first-order index $S_i$ of Week 2.3, whose sums are above and below one unless the function is additive. Efficiency is what separates an *allocation* from a *measure*, and nothing says that a question about a model calls for an allocation.

**Section 6.** It is not an error. The conditional value of sunlit fraction is what learning it says about the prediction, and since it is correlated with brightness, which the model reads, it says a good deal. The marginal attribution is exactly zero. Neither answers the question about the map. The code already says that this model does not need the product. Whether *a* model would profit from it is a question about the joint distribution of the variables with the target $F$, not about this function: compare the error with and without the variable, refitted, on folds that resemble the use. A Shapley average over all smaller coalitions, including those without brightness, answers a question nobody asked.

---

## P1

(a) $c_{12} = 0.6 - 0.3 - 0.2 = 0.1$; $c_{13} = 0.4 - 0.3 - 0.1 = 0$; $c_{23} = 0.3 - 0.2 - 0.1 = 0$; $c_{123} = 1 - (0.3 + 0.2 + 0.1 + 0.1 + 0 + 0) = 1 - 0.7 = 0.3$.

(b) $\mathrm{Sh}_1 = 0.3 + 0.1/2 + 0.3/3 = 0.45$; $\mathrm{Sh}_2 = 0.2 + 0.05 + 0.1 = 0.35$; $\mathrm{Sh}_3 = 0.1 + 0.1 = 0.20$; sum 1.

(c) $S_1 = 0.3$, $T_1 = 0.3 + 0.1 + 0 + 0.3 = 0.7$, and $0.3 \le 0.45 \le 0.7$. The middle is 0.50. A pair interaction gives each member half, a three-way interaction only a third, so $\mathrm{Sh}_1$ lies below the middle as soon as a third-order term is present.

## P2

(a) Steps 1 to 4 of section 3 of the notes. The points that are often missed: linear independence has to be shown, not only the count of $2^k - 1$; additivity is applied to the multiples $c_Tu_T$, and the value of $c\,u_T$ follows from the axioms for every $c$, so homogeneity is not an extra assumption; existence is a separate step, since uniqueness alone would also hold if no rule satisfied the axioms. Existence can be shown by checking the four axioms on $\sum_{T \ni i}c_T/|T|$, or on the average over orders: efficiency by telescoping, additivity by linearity, null player because every gain is zero, symmetry because exchanging $i$ and $j$ in every order maps the gains of one onto those of the other.

(b) Under independence $v(S) = \sum_{\emptyset \ne u \subseteq S}S_u$ (Week 2.3). Since the expansion in unanimity games is unique, $c_u = S_u$. So $\mathrm{Sh}_i = \sum_{u \ni i}S_u/|u|$. All $S_u \ge 0$; the term $u = \{i\}$ alone gives $S_i$, and replacing $1/|u|$ by 1 gives $T_i$.

## P3

(a) The attributions are $\delta L_\text{in}/0.6$ and $-0.4\,\delta L_\text{out}/0.6$. Cell 1: $\delta L_\text{out} = 15.279$, $\delta L_\text{in} = 6.112$; attributions $+10.19$ and $-10.19$, sum 0. Cell 2: both deviations are 0.3; attributions $+0.50$ and $-0.20$, sum 0.30.

(b) $\mathbb V[L_\text{in}] = 0.16 \times 15.279^2 + 0.09 = 6.119^2$, $\mathbb V[L_\text{out}] = 15.282^2$, correlation 0.9996. Cell 1: $m_\text{in} = 0.09 \times 6.112/6.119^2 = 0.0147$, $m_\text{out} = 0.09 \times 15.279/15.282^2 = 0.0059$, $f = 0$: attributions $+0.0044$ and $-0.0044$. Cell 2: $m_\text{in} = 0.0007$, $m_\text{out} = 0.0001$, $f = 0.3$: attributions 0.150 and 0.150.

(c) "This cell is 10 % brighter than average and its fluorescence is average; brightness does not enter the result." The marginal attribution in the raw variables says instead that the in-band radiance adds 10 units of fluorescence and the continuum removes them, which is the mechanics of a subtraction and not a fact about the plants. In the coordinates $(c, F)$, or in practice brightness $L_\text{out}$ and the retrieval $F_0$, the attribution is $(0, 0)$ for cell 1 and $(0, 0.3)$ for cell 2.

## P4

(a) $f_1 = x_1$, $f_{12} = x_1x_2$, $f_2 = 0$, $f_0 = 0$. So $\phi_1 = x_1 + \tfrac12x_1x_2$ and $\phi_2 = \tfrac12x_1x_2$. At $(2, -1)$: $f = 0$, $\phi_1 = 1$, $\phi_2 = -1$. The prediction equals the average prediction and the attributions are not zero; "nothing to explain" and "contributions that cancel" cannot be told apart from $f$ alone.

(b) $V = 1 + 1 = 2$.

| | $S_i$ | $\mathbb V[\phi_i]/V$ | $\mathrm{Cov}(\phi_i, f)/V$ | $T_i$ |
|---|---|---|---|---|
| $x_1$ | 0.5 | 0.625 | 0.75 | 1 |
| $x_2$ | 0 | 0.125 | 0.25 | 0.5 |
| sum | 0.5 | 0.75 | 1 | 1.5 |

## P5

(a) $2A^2\sigma^2 = 2 \times 104.36^2 \times 4.0056 \times 10^{-4} = 8.73$, which is 348 times the variance $V = 0.0251$ of $f$ itself. A share of variance cannot exceed one; this number is not one, because the shuffled rows are not drawn from the distribution whose variance is $V$.

(b) $2A^2\sigma^2(1 - \rho^2) = 0.0489 = 2V \times 0.977$: twice the variance times the total index of Week 2.3. Smaller than (a) by the factor 178.

(c) $\mathbb E[(x_1 - x_1')^2x_2^2] = \mathbb E[x_1^2x_2^2] + \mathbb E[x_1'^2]\,\mathbb E[x_2^2] = (1 + 2 \times 0.64) + 1 = 3.28$; the cross term vanishes because $x_1'$ has mean zero and is independent. The variance of $f$ is $1 + \rho^2 = 1.64$.

## P6

(a) $v(\emptyset) = v(\{1\}) = 0$. $v(\{2\}) = \mathrm{Cov}(X_2, Y)^2/\mathbb V[X_2] = 1/2$. $v(\{1, 2\}) = 1$, since $X_2 - X_1 = Y$. Every set that contains 3 has value 1. $X_1$ gains only if it arrives after 2 and before 3: one order of six, gain $1/2$, hence $1/12$. The others: $\mathrm{Sh}_2 = 1/3$, $\mathrm{Sh}_3 = 7/12$. First-order and total index of $X_1$ are both 0, so $\mathrm{Sh}_1$ exceeds both.

(b) There are two orders. In one, $i$ gains $v(\{i\})$, in the other $v(\{i, j\}) - v(\{j\}) = 1 - v(\{j\})$. $\mathrm{Sh}_i$ is their mean and lies between them. With three inputs there are coalitions of intermediate size, and, as (a) shows, the gains there can exceed both extremes.

---

## C1

Orders: $100 \times (0.0189/0.002)^2 \approx 8900$. Background rows: $256 \times (0.0123/0.002)^2 \approx 9700$. The software's standard error is the scatter over orders for the given background (Type A). The dependence on the background is not visible in one run; it has to be evaluated by repeating the calculation with new backgrounds, or the background has to be declared part of the definition, in which case it contributes no uncertainty and limits what the number means. It is the distinction of Week 1.5 between noise that averages and a term that is common to all repeats.

## C2

$0.446^2/(0.446^2 + 0.34^2) = 0.63$: the attenuation factor of Week 1.6, here not a defect but the best linear prediction. The other variables already predict part of $F$, so the spread of $F$ among cells with the same brightness and shade is smaller than 0.446, the noise is the same, and the best weight on $F_0$ falls further. It is the weight of the data against a prior (Week 1.9), with the other variables supplying the prior.

## C3

$\phi_i = c_i(x_i - \mathbb E X_i)$, so $\mathbb V[\phi_i] = c_i^2u^2(x_i)$: the budget lists the variances of the Shapley values, and with independent inputs they add up to $u_c^2(y)$. The attribution of a single measurement would need the actual errors, which are unknown. The budget says what they may be.
