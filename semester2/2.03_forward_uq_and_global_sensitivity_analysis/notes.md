# Week 2.3 — Forward UQ and global sensitivity analysis

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $Y = f(X_1, \dots, X_k)$ model output; $f_0 = \mathbb E[Y]$, $V = \mathbb V[Y]$; $u \subseteq \{1, \dots, k\}$ a set of inputs, $|u|$ its size, $X_u$ those inputs, $X_{\sim i}$ all inputs but $X_i$; $f_u$, $V_u$, $S_u = V_u/V$ the terms of the decomposition, their variances and indices; $S_i$ first-order index, $T_i$ total index; $c(u) = \mathbb V[\mathbb E[Y \mid X_u]]/V$ fraction of the variance explained by $X_u$; $\mathrm{Sh}_i$ Shapley effect; $N$ number of model runs; $A$, $B$, $A_B^{(i)}$ sample matrices; $\Psi_\alpha$ orthonormal polynomials with coefficients $a_\alpha$.

**Sprint week.** Sections 3 to 5 are the core and contain the derivation to reproduce. Sections 2 and 7 may be read once; section 8 is needed for part A6 of the lab.

## 1. The problem

The budget of Week 1.1 is built from one gradient: sensitivities $c_i$ at the estimates, shares $c_i^2u^2(x_i)$. It is exact for a linear model and silent about everything else. It cannot see an input whose effect is even around the estimate, it assigns nothing to an input that only scales the effect of others, and it reports a variance where there may also be a bias. This week replaces the gradient by the whole input distribution. Forward propagation pushes the distribution through the model (Monte Carlo, quasi-Monte Carlo, or a surrogate when the model is expensive). Global sensitivity analysis then divides the output variance among the inputs without assuming linearity. The week ends where that division stops being unique: inputs that are not independent.

## 2. Result 1: Monte Carlo and quasi-Monte Carlo

**Claim.** For independent draws $X^{(1)}, \dots, X^{(N)}$, the estimate $\hat f_0 = \tfrac1N\sum_j f(X^{(j)})$ is unbiased with variance $V/N$, whatever the number of inputs.

*Derivation.* Expectation is linear, and the variance of a sum of independent terms is the sum of the variances: $\mathbb V[\hat f_0] = N\,V/N^2$. $\qquad\blacksquare$

The rate $N^{-1/2}$ is the price of that generality. For the retrieval error of the lab ($\sqrt V = 0.224$), a mean known to 0.001 needs $(0.224/0.001)^2 \approx 50\,000$ runs.

**Quasi-Monte Carlo** replaces random points by a low-discrepancy sequence, which fills the unit cube more evenly than random points can. The Koksma–Hlawka inequality bounds the error by the variation of the integrand times the discrepancy of the points, and for a Sobol' sequence the discrepancy is $O\big((\log N)^k/N\big)$. Scrambling the sequence randomly keeps the evenness and makes the estimate unbiased; for smooth integrands its root-mean-square error is $O\big(N^{-3/2}(\log N)^{(k-1)/2}\big)$ (Owen 1997). The powers of $\log N$ look fatal for $k = 10$. In practice they are not, because what counts is the *effective dimension*: if most of the variance sits in terms that involve one or two inputs at a time (section 3), the integrand behaves as a sum of low-dimensional functions, and the projections of a Sobol' sequence onto few coordinates are very even. The lab measures a slope of about $-1.3$ for the mean.

## 3. Result 2: the Hoeffding–Sobol decomposition

**Assumptions.** **H1** The inputs are independent. **H2** $\mathbb E[f(X)^2] < \infty$.

**Claim.** There is exactly one way to write

$$f(x) = \sum_{u \subseteq \{1..k\}} f_u(x_u), \qquad \int f_u(x_u)\,p_i(x_i)\,dx_i = 0 \ \text{ for every } i \in u,$$

with $f_\emptyset = f_0$. Its terms are mutually orthogonal, $\mathbb E[f_u(X_u)f_v(X_v)] = 0$ for $u \ne v$, and therefore

$$V = \sum_{u \ne \emptyset} V_u, \qquad V_u = \mathbb E\big[f_u(X_u)^2\big] .$$

*Derivation.* **Construction.** Let $g_u(x_u) = \mathbb E[f(X) \mid X_u = x_u]$, with $g_\emptyset = f_0$, and define the terms recursively by size:

$$f_u = g_u - \sum_{v \subsetneq u} f_v, \qquad\text{so that}\qquad g_u = \sum_{v \subseteq u} f_v \ \text{ for every } u. \tag{1}$$

For $u = \{1..k\}$, $g_u = f$, and (1) is the decomposition.

**Zero means.** Write $\mathbb E_i$ for the integral over $x_i$ with density $p_i$. By H1, integrating a conditional mean over one of its arguments gives the conditional mean on the smaller set: $\mathbb E_i\,g_u = g_{u \setminus i}$ for $i \in u$. Suppose the zero-mean property holds for all sets smaller than $u$ (for $|u| = 1$: $\mathbb E_i f_i = \mathbb E_i g_i - f_0 = 0$). Apply $\mathbb E_i$ to the definition of $f_u$ and split the sum: a set $v \subsetneq u$ that contains $i$ contributes $\mathbb E_i f_v = 0$ by the hypothesis; one that does not contain $i$ is a subset of $u \setminus i$ and is unchanged. Hence

$$\mathbb E_i f_u = g_{u \setminus i} - \sum_{v \subseteq u \setminus i} f_v = 0 \quad\text{by (1)}.$$

**Orthogonality.** If $u \ne v$, some $i$ lies in one and not the other, say $i \in u$, $i \notin v$. By H1 the expectation can be taken over $x_i$ first, and $f_v$ does not depend on $x_i$: $\mathbb E[f_uf_v] = \mathbb E\big[f_v\,\mathbb E_i f_u\big] = 0$.

**Variance.** Each $f_u$, $u \ne \emptyset$, has mean zero, so $V = \mathbb E\big[(\sum_{u \ne \emptyset} f_u)^2\big] = \sum_{u,v}\mathbb E[f_uf_v] = \sum_u \mathbb E[f_u^2]$.

**Uniqueness.** The difference of two such decompositions is a family $h_u$ with the zero-mean property and $\sum_u h_u = 0$. The orthogonality argument applies to it, so $0 = \mathbb E\big[(\sum_u h_u)^2\big] = \sum_u\mathbb E[h_u^2]$, and every $h_u$ vanishes. $\qquad\blacksquare$

**What it means.** $f_i(x_i) = \mathbb E[Y \mid x_i] - f_0$ is the *main effect* of input $i$: what is left of $f$ when all other inputs are averaged out. $f_{ij}$ is what the pair does beyond the sum of its two main effects: an *interaction*. The decomposition depends on the input distribution as much as on $f$: moving the mean of one input changes which part of a product is main effect and which is interaction (problem P1). H1 was used twice, in $\mathbb E_i\,g_u = g_{u\setminus i}$ and in the orthogonality step. Section 8 is about what remains without it.

## 4. Result 3: first-order and total indices

**Definitions.** $S_i = V_i/V$ and $T_i = \sum_{u \ni i} V_u/V$.

**Claim.** Under H1 and H2,

1. $S_i = \mathbb V\big[\mathbb E[Y \mid X_i]\big]/V$;
2. $T_i = \mathbb E\big[\mathbb V[Y \mid X_{\sim i}]\big]/V = 1 - \mathbb V\big[\mathbb E[Y \mid X_{\sim i}]\big]/V$;
3. $0 \le S_i \le T_i \le 1$ and $\sum_i S_i \le 1 \le \sum_i T_i$, with equality exactly when $f$ is additive;
4. if $X_i'$ is an independent copy of $X_i$, then $\mathbb E\big[(f(X_{\sim i}, X_i) - f(X_{\sim i}, X_i'))^2\big] = 2\,V\,T_i$.

*Derivation.* (1) is (1) of section 3 for $u = \{i\}$: $\mathbb E[Y \mid X_i] = f_0 + f_i$. (2) By the same equation for $u = \sim i$, $\mathbb E[Y \mid X_{\sim i}] = \sum_{v \not\ni i} f_v$, with variance $\sum_{v \not\ni i,\,v \ne \emptyset} V_v = V - V\,T_i$; the law of total variance gives the other form. (3) In $\sum_i S_i$ each $V_u$ appears once if $|u| = 1$ and not at all otherwise; in $\sum_i T_i$ it appears $|u|$ times. (4) Given $X_{\sim i}$, the two outputs are independent draws from the same conditional distribution, so the conditional mean of their squared difference is $2\,\mathbb V[Y \mid X_{\sim i}]$; take the expectation and use (2). $\qquad\blacksquare$

**The two indices answer two questions.**

- $S_i$ is the expected fraction of the variance removed by learning $X_i$ exactly. It ranks the inputs for measurement: *factor prioritisation*.
- $T_i$ is the expected fraction left when everything except $X_i$ is known. By (4), freezing $X_i$ at a value drawn from its distribution changes the output by $2VT_i$ in mean square. An input may be dropped from the budget only if $T_i$ is negligible: *factor fixing*.
- $T_i - S_i$ is the share of $X_i$ in interactions. $1 - \sum_i S_i$ is the share of all interactions in the variance.

> **Why?** An input has $S_i = 0$. A colleague concludes that its uncertainty does not matter and removes it from the budget. Construct a counter-example from the retrieval, and say which index would have justified the conclusion.

## 5. Result 4: estimating the indices

Take two independent $N \times k$ samples $A$ and $B$, and for each $i$ the matrix $A_B^{(i)}$: $A$ with column $i$ taken from $B$.

**Claim.** Row by row,

$$\mathbb E\big[f(B)\,\big(f(A_B^{(i)}) - f(A)\big)\big] = V_i, \qquad \tfrac12\,\mathbb E\big[\big(f(A) - f(A_B^{(i)})\big)^2\big] = V\,T_i .$$

*Derivation.* The rows of $B$ and $A_B^{(i)}$ share $x_i$ and nothing else. Given $x_i$ they are independent, each with conditional mean $\mathbb E[Y \mid x_i]$, so $\mathbb E[f(B)f(A_B^{(i)})] = \mathbb E\big[\mathbb E[Y \mid X_i]^2\big] = V_i + f_0^2$. The rows of $B$ and $A$ share nothing: $\mathbb E[f(B)f(A)] = f_0^2$. The difference is $V_i$. The rows of $A$ and $A_B^{(i)}$ differ in $x_i$ only, which is (4) of section 4. $\qquad\blacksquare$

Replacing expectations by sample means gives the estimators of Saltelli et al. (2010) for $S_i$ and of Jansen (1999) for $T_i$. The cost is $N(k + 2)$ runs for all $2k$ indices; second-order indices need the matrices $B_A^{(i)}$ as well, $N(2k + 2)$ runs. The errors fall as $N^{-1/2}$, or faster if $A$ and $B$ are the two halves of a $2k$-dimensional Sobol' sequence. Both estimators are built from differences of runs that share most inputs. That is why the first one returns exactly zero for an input without any effect, which the product form $\tfrac1N\sum f(B)f(A_B^{(i)}) - \hat f_0^2$ does not.

A first-order index alone needs no design: $\mathbb E[Y \mid X_i]$ is a function of one variable and can be estimated from any sample by binning or smoothing. Total indices cannot be had this way, since they need a conditional mean in $k - 1$ variables.

## 6. The budget as a special case, and two ways it fails

**Linear model.** For $Y = c_0 + \sum_i c_iX_i$ with independent inputs, $f_i = c_i(x_i - \mathbb E X_i)$ and there are no other terms: $S_i = T_i = c_i^2u_i^2/\sum_j c_j^2u_j^2$. The Sobol indices of a linear model are the shares of the GUM budget.

**A factor that scales.** Let $Y = g\,Z\,(1 + W)$ with $Z$ and $W$ independent, both of mean zero, with variances $u_Z^2$ and $u_W^2$. Then $f_Z = gZ$, $f_W = 0$, $f_{ZW} = gZW$, so

$$S_Z = \frac{1}{1 + u_W^2}, \qquad S_W = 0, \qquad T_W = \frac{u_W^2}{1 + u_W^2} .$$

This is the reflectance in the retrieval. Every large gain of the FLD is proportional to the reflected radiance, hence to $r$ (Week 1.7): $r$ multiplies the errors and adds none. For $r$ uniform between 0.2 and 0.6 the relative standard deviation is $u_W = 0.289$, $u_W^2 = 1/12$, and $T_W = 1/13 = 7.7\,\%$ of each such term, with $S_W = 0$. The gradient at the estimate is zero as well: a budget drawn up at $r = 0.4$ does not contain $r$, and it is wrong by a factor of 0.5 to 1.5 for the plots at the two ends of the range.

**An even response.** Let $Y = a\,\theta^2$ with $\theta$ uniform on $(-h, h)$. The derivative at the mean is zero and so is the correlation of $Y$ with $\theta$. Yet

$$\mathbb E[Y] = \frac{a h^2}{3}, \qquad \mathbb V[Y] = \frac{4}{45}\,a^2h^4 .$$

This is the shift of an interference filter with the angle of incidence (Week 1.7). In the lab $a = -1.09$ per square degree; with $h = 0.5°$ the term has mean $-0.091$ and standard deviation 0.082, both absent from the linearised budget. It is not an interaction: $S_\theta = T_\theta$, and the whole effect is in the main effect $f_\theta$. What failed is the tangent. The same filter seen 2° off axis has a response that is monotone over the pixel's range, and the linearisation recovers 99.6 % of its variance (problem P5).

## 7. Result 5: surrogates and polynomial chaos

When one run costs minutes, $N(k + 2)$ runs are out of reach, and the indices are computed on a surrogate fitted to a few hundred runs: a Gaussian process (Weeks 2.1 and 2.2) or a polynomial. Indices computed this way are indices of the surrogate. The figure of merit is the fraction of the variance the surrogate fails to reproduce on runs it has not seen, $1 - Q^2 = \text{MSE}/V$; gaps between indices smaller than this are not resolved.

**Polynomial chaos.** For independent inputs take for each one the polynomials $\psi_0 = 1, \psi_1, \psi_2, \dots$ orthonormal under its distribution (Hermite for a normal input, Legendre for a uniform one), and the products $\Psi_\alpha(x) = \prod_j \psi_{\alpha_j}(x_j)$. Write $f = \sum_\alpha a_\alpha\Psi_\alpha$ and let $\mathrm{supp}\,\alpha$ be the set of inputs with $\alpha_j > 0$.

**Claim.** $f_0 = a_0$, and $V_u = \sum_{\mathrm{supp}\,\alpha = u} a_\alpha^2$. Hence $V = \sum_{\alpha \ne 0} a_\alpha^2$, $S_i$ is the sum of $a_\alpha^2/V$ over the $\alpha$ that involve input $i$ alone, and $T_i$ the sum over all $\alpha$ with $\alpha_i > 0$.

*Derivation.* Group the expansion by support: $h_u = \sum_{\mathrm{supp}\,\alpha = u} a_\alpha\Psi_\alpha$. For $i \in u$ every term of $h_u$ contains a factor $\psi_{\alpha_i}(x_i)$ with $\alpha_i \ge 1$, which is orthogonal to $\psi_0 = 1$: its integral over $x_i$ vanishes. So the $h_u$ have the zero-mean property and sum to $f$; by the uniqueness of section 3, $h_u = f_u$. Orthonormality gives $\mathbb E[h_u^2] = \sum a_\alpha^2$. $\qquad\blacksquare$

The sensitivity analysis is then free once the coefficients are known. The cost is in the coefficients: a total degree $p$ in $k$ inputs has $\binom{k + p}{p}$ of them, 66 for $k = 10$, $p = 2$ and 286 for $p = 3$, and a truncated expansion cannot represent what lies beyond its degree however many runs are spent on it.

## 8. Result 6: dependent inputs and Shapley effects

Without H1 the construction of section 3 still produces functions, but they are no longer orthogonal and their variances do not add. What survives is $c(u) = \mathbb V[\mathbb E[Y \mid X_u]]/V$, which is defined for any joint distribution, is zero for $u = \emptyset$, one for the full set, and never decreases when $u$ grows. Two indices are read off it: the *full* first-order index $c(\{i\})$, which includes what $X_i$ reveals about the inputs it is correlated with, and the total index $1 - c(\sim i)$, what remains unknown when all other inputs are known. They no longer bracket anything, and neither set sums to one.

**Definition.** The Shapley effect of input $i$ is its average gain over all $k!$ orders in which the inputs can be learned:

$$\mathrm{Sh}_i = \sum_{u \subseteq \{1..k\} \setminus \{i\}} \frac{|u|!\,(k - |u| - 1)!}{k!}\,\big[c(u \cup \{i\}) - c(u)\big] .$$

**Claim.** (i) $\mathrm{Sh}_i \ge 0$ and $\sum_i\mathrm{Sh}_i = 1$ for any joint distribution. (ii) Under H1, $\mathrm{Sh}_i = \sum_{u \ni i} S_u/|u|$, so $S_i \le \mathrm{Sh}_i \le T_i$. (iii) For $Y = \boldsymbol\beta^\top X$ with $X \sim \mathcal N(0, \Sigma)$, $c(u) = \mathbf g_u^\top\Sigma_{uu}^{-1}\mathbf g_u/V$ with $\mathbf g_u = \Sigma_{u\cdot}\boldsymbol\beta$ the covariance of $X_u$ with $Y$.

*Derivation.* (i) In a given order, the inputs before $i$ form a set $u$, and $i$ gains $c(u \cup \{i\}) - c(u) \ge 0$. The number of orders with a given $u$ before $i$ is $|u|!\,(k - |u| - 1)!$, which gives the weights. Within one order the gains telescope to $c(\text{all}) - c(\emptyset) = 1$; so does their average. (ii) By (1), $c(u) = \sum_{v \subseteq u,\,v \ne \emptyset} S_v$ under H1. In a given order $S_v$ is gained at the moment the last member of $v$ arrives, and each member is the last in a fraction $1/|v|$ of the orders. (iii) For jointly normal variables $\mathbb E[Y \mid X_u] = \mathbf g_u^\top\Sigma_{uu}^{-1}X_u$; take its variance. $\qquad\blacksquare$

**Two radiances.** The calibration errors of the two radiances are $e_\text{in} = \varepsilon_c + \varepsilon_d/2$ and $e_\text{out} = \varepsilon_c - \varepsilon_d/2$ (Week 1.6). With $u_c = 2\,\%$ and $u_d = 0.15\,\%$ both have variance $\sigma^2 = u_c^2 + u_d^2/4$ and their correlation is $\rho = 0.99719$. To first order $Y = A\,e_\text{in} - B\,e_\text{out}$ with $A = 104.36$ and $B = 102.86$, and from (iii)

$$c(\text{in}) = \frac{\sigma^2(A - \rho B)^2}{V}, \qquad c(\text{out}) = \frac{\sigma^2(B - \rho A)^2}{V}, \qquad V = \sigma^2(A^2 + B^2 - 2\rho AB) = 0.1583^2 .$$

| | $e_\text{in}$ | $e_\text{out}$ | sum | | $\varepsilon_c$ | $\varepsilon_d$ |
|---|---|---|---|---|---|---|
| full first-order | 0.051 | 0.023 | 0.074 | first-order = total | 0.036 | 0.964 |
| total | 0.977 | 0.949 | 1.926 | | | |
| Shapley | 0.514 | 0.486 | 1 | | | |

Each radiance error alone explains a few percent, because knowing one tells nearly everything about the other and hence only about what they share, the common mode. Each has a total index near one, because with the other known the difference is still free. The Shapley effects split the variance evenly. All three rows are correct and none says what to do. The right-hand columns do: the variance belongs to the ratio of the two coefficients. Where dependent inputs can be rewritten as independent causes, that is the analysis to report.

> **Why?** The model $Y = A\,e_\text{in} - B\,e_\text{out}$ is additive, and for additive models the first-order indices sum to one. Here they sum to 0.07. Which step of section 3 fails, and where did the other 93 % go?

**Ignoring the dependence** is the worse error. Sampling the two radiance errors independently, each with 2 %, gives a standard deviation of 2.93 for $Y$ where the truth is 0.158, and every other term of the budget then looks negligible beside it. This is scenario S1 against S2 of Week 1.1, and no index computed on such a sample means anything.

## 9. Worked example: the retrieval in three inputs

Keep three inputs of the lab's model: the differential calibration error $\varepsilon_d \sim \mathcal N(0, 0.15\,\%)$ with gain 103.61, the shaded fraction $f \sim \mathcal U(0, 0.2)$ with gain 1.136 (Week 1.8), and the reflectance through $R = r/0.4 \sim \mathcal U(0.5, 1.5)$, which multiplies both: $Y = R\,(103.61\,\varepsilon_d + 1.136\,f)$.

1. **Centre the inputs.** $R = 1 + W$ with $\mathbb V[W] = 1/12$; $f = 0.1 + \varphi$ with standard deviation $0.2/\sqrt{12} = 0.0577$. Then $Y = 0.1136 + 0.1554\,z + 1.136\,\varphi + 0.1136\,W + 0.1554\,zW + 1.136\,\varphi W$, with $z$ standard normal. Each term has the zero-mean property: this is the decomposition.
2. **Mean.** $f_0 = 0.114$, or 7.6 % of $F$: a bias, from the one-sided shade term.
3. **Variances.** $V_{\varepsilon} = 0.02415$, $V_f = 0.00430$, $V_r = 0.00108$, $V_{\varepsilon r} = 0.00201$, $V_{fr} = 0.00036$. Sum $V = 0.03191$, $\sqrt V = 0.179$.
4. **Indices.** $S = (0.757, 0.135, 0.034)$ and $T = (0.820, 0.146, 0.108)$ for $(\varepsilon_d, f, r)$. $\sum S = 0.926$: interactions carry 7.4 % of the variance, all of them with $r$. Shapley effects: $(0.789, 0.141, 0.071)$.
5. **Linearised budget at the means.** Contributions 0.1554, 0.0656 and 0.0328; combined standard uncertainty 0.172, which is 96 % of the true standard deviation. The budget is nearly right in total and hides that reflectance is third by $T$ with three times the share the budget gives it.
6. **Conditional on reflectance.** Given $R$ the standard deviation is $0.169\,R$: 0.084 at $r = 0.2$ and 0.253 at $r = 0.6$. One number for the flight is an average over plots that differ threefold.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| H1, independent inputs | No unique decomposition; indices do not sum. Reparametrise to independent causes, or use $c(u)$ and Shapley effects (section 8). Sampling dependent inputs independently gives a wrong variance |
| H2, finite variance | Heavy-tailed outputs: indices unstable or undefined; analyse a transformed output or use moment-independent measures |
| Input distributions known | The indices are functionals of the input distribution. An assumed range gives an assumed rank (lab, Part B) |
| Variance is the quantity of interest | Indices allocate variance. They do not see a bias, a skewed tail, or a coverage probability |
| Surrogate reproduces the model | Unexplained variance $1 - Q^2$ is assigned to no input; truncated expansions miss interactions above their degree |
| Enough runs | Small indices are estimated with errors of order $N^{-1/2}$; an input is declared inert only if $\hat T_i$ is small against its half-width |

## 11. Common misconceptions

1. *"The sensitivity coefficient measures the importance of an input."* $c_i$ is a derivative at one point. Importance is $c_iu_i$ at least, and for a non-linear model the whole distribution of $X_i$.
2. *"$S_i = 0$ means the input does not matter."* It means the input has no effect on average over the others. $T_i = 0$ means it does not matter.
3. *"Interactions are a sign of correlated inputs."* Interaction is a property of the function, correlation a property of the input distribution. The decomposition of section 3 assumes there is no correlation at all.
4. *"Sobol indices tell me which input causes the error of this pixel."* They describe the variance over the input distribution, not one realisation.
5. *"Quasi-Monte Carlo suffers from the curse of dimensionality, Monte Carlo does not."* The bound does; the error depends on the effective dimension, which is often one or two.
6. *"Shapley effects solve the problem of dependent inputs."* They give an allocation that sums to one. Whether an allocation to individual inputs is the question is another matter.

## 12. Further threads

- Derivative-based global measures and the Morris screening design give cheap upper bounds on $T_i$ when $k$ is in the hundreds.
- Sensitivity analysis of a whole output distribution (moment-independent measures), of a quantile, or of a probability of failure.
- The posterior of a Gaussian-process emulator gives a distribution for each index and not only a value (Week 2.1 for the emulator).
- Shapley values reappear in Week 4.1 as an attribution method for the predictions of a model, with the same formula and a different value function.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Monte Carlo | $\mathbb V[\hat f_0] = V/N$ in any dimension | independent draws |
| Decomposition | $f = \sum_u f_u$, unique, orthogonal; $V = \sum_u V_u$ | H1, H2 |
| First-order index | $S_i = \mathbb V[\mathbb E[Y \mid X_i]]/V$ | H1 |
| Total index | $T_i = \mathbb E[\mathbb V[Y \mid X_{\sim i}]]/V = \sum_{u \ni i} S_u$ | H1 |
| Fixing | $\mathbb E[(f(X) - f(X_{\sim i}, X_i'))^2] = 2VT_i$ | H1 |
| Estimators | $\mathbb E[f(B)(f(A_B^{(i)}) - f(A))] = V_i$; $\tfrac12\mathbb E[(f(A) - f(A_B^{(i)}))^2] = VT_i$ | H1; $N(k + 2)$ runs |
| Linear model | $S_i = T_i = c_i^2u_i^2/\sum_j c_j^2u_j^2$ | linearity, H1 |
| Polynomial chaos | $V_u = \sum_{\mathrm{supp}\,\alpha = u} a_\alpha^2$ | orthonormal basis, H1 |
| Shapley effect | $\sum_i\mathrm{Sh}_i = 1$; under H1 $\mathrm{Sh}_i = \sum_{u \ni i} S_u/|u|$ | any joint distribution |

- Decomposition and indices: Sobol', Mathematical Modelling and Computational Experiments 1 (1993); Hoeffding, Annals of Mathematical Statistics 19 (1948); Homma & Saltelli, Reliability Engineering & System Safety 52 (1996). Textbook treatment: Saltelli et al., *Global Sensitivity Analysis: The Primer*, chapters on variance-based methods; Smith, *Uncertainty Quantification*, chapter on global sensitivity analysis.
- Estimators: Saltelli et al., Computer Physics Communications 181 (2010); Jansen, Computer Physics Communications 117 (1999). Error of fixing an input: Sobol' et al., Reliability Engineering & System Safety 92 (2007).
- Quasi-Monte Carlo: Niederreiter, *Random Number Generation and Quasi-Monte Carlo Methods*; Owen, Annals of Statistics 25 (1997), for the variance of scrambled nets.
- Polynomial chaos and Sobol indices: Sudret, Reliability Engineering & System Safety 93 (2008); Smith, chapter on spectral surrogates.
- Shapley effects: Owen, SIAM/ASA Journal on Uncertainty Quantification 2 (2014); Song, Nelson & Staum, same journal 4 (2016); Owen & Prieur, same journal 5 (2017).
- The Ishigami test function: Ishigami & Homma, Proceedings of ISUMA (1990).
- Emulators for the sensitivity analysis of radiative-transfer models: Verrelst et al., Remote Sensing (2016), on the reading list.
- Numbers of this week: `tests/test_solutions.py` in this folder; numbers quoted from the lab: `tests/test_lab.py`.
