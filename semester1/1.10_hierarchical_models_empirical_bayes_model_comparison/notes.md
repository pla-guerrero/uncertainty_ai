# Week 1.10 — Hierarchical models, empirical Bayes, model comparison

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 10. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta_j$ the true value in group $j$; $y_j$ its estimate with known standard deviation $s_j$; $\mu$, $\tau$ mean and standard deviation of the population of groups; $B_j = s_j^2/(s_j^2 + \tau^2)$ shrinkage factor; $p$ dimension; $w_k$ model weights.

## 1. The problem

Measurements come in groups: sessions, flights, pixels, cameras, plots. Each group has its own true value, and the groups resemble one another. Two simple analyses are both wrong: treating each group alone wastes what the others say about it, and lumping them together denies that they differ. The hierarchical model is the middle way, and it delivers something neither extreme can: the distribution of a group not yet seen. The second half of the week applies the same logic one level up, to models instead of groups.

## 2. Result 1: partial pooling

**Model.** $y_j \mid \theta_j \sim \mathcal N(\theta_j, s_j^2)$, $\theta_j \mid \mu, \tau \sim \mathcal N(\mu, \tau^2)$, independent over $j$.

**Claim.** Given $\mu$ and $\tau$,

$$\theta_j \mid y_j \sim \mathcal N\big((1 - B_j)\,y_j + B_j\,\mu,\ (1 - B_j)\,s_j^2\big), \qquad B_j = \frac{s_j^2}{s_j^2 + \tau^2},$$

and marginally $y_j \sim \mathcal N(\mu, s_j^2 + \tau^2)$.

*Derivation.* The normal–normal update of Week 1.9 with prior $\mathcal N(\mu, \tau^2)$ and one observation of variance $s_j^2$: the precision is $1/\tau^2 + 1/s_j^2$, whose inverse is $s_j^2\tau^2/(s_j^2 + \tau^2) = (1 - B_j)s_j^2$, and the weight of the prior is $B_j$. The marginal is the sum of two independent normal variables. $\qquad\blacksquare$

- $\tau \to 0$: $B_j = 1$, complete pooling. $\tau \to \infty$: $B_j = 0$, no pooling. The data choose between them through $\tau$.
- Noisy groups are shrunk most. A session measured to 0.30 % with $\tau = 0.15\,\%$ keeps a fifth of its own deviation.
- **A new group** has $\theta_\text{new} \sim \mathcal N(\mu, \tau^2)$, plus the uncertainty of $\mu$ and $\tau$. This predictive distribution is what an uncertainty budget needs for "the next flight".

For the eight sessions of the lab ($\tau = 0.15$, $s_j$ from 0.10 to 0.30): root-mean-square error 0.20 without pooling, 0.15 with complete pooling, 0.12 with partial pooling.

## 3. Result 2: the hyperparameters

**Empirical Bayes.** Maximise the marginal likelihood $\prod_j \mathcal N(y_j; \mu, s_j^2 + \tau^2)$ over $\mu$ and $\tau$ and plug the maximisers in. For equal $s_j = s$: $\hat\mu = \bar y$ and $\hat\tau^2 = \max\big(0,\ \tfrac1J\sum(y_j - \bar y)^2 - s^2\big)$.

**The boundary.** $\hat\tau = 0$ whenever the observed scatter is no larger than the noise explains. With few groups this happens often: for $J = 8$, $s = 0.20$, $\tau = 0.15$, in about 28 % of data sets. Plugging in $\hat\tau = 0$ asserts that the groups are identical.

**Full Bayes.** Give $\tau$ a prior and keep its posterior. The conclusion then averages over the plausible values of $\tau$ instead of committing to one.

What each is good for:

| Quantity | Sensitivity to $\tau$ | Empirical Bayes |
|---|---|---|
| Group means $\theta_j$ | low: $B_j$ changes slowly | adequate (0.13 against 0.12 with the true $\tau$) |
| Uncertainty of a group mean | moderate | somewhat too small |
| Predictive for a new group | direct: the variance is $\tau^2$ plus terms | can be badly too small; use the full posterior |

The prior on $\tau$ matters when $J$ is small. A half-normal or half-$t$ with a scale taken from what is physically plausible is the usual choice; a "non-informative" inverse-gamma with tiny parameters is not non-informative here.

> **Why?** Three calibration levels determine a standard deviation only to within a factor of twelve (Week 1.6). What does this week offer for that problem?

## 4. Result 3: James–Stein

**Stein's lemma.** For $X \sim \mathcal N(\theta, 1)$ and differentiable $g$ with $\mathbb E|g'(X)| < \infty$: $\mathbb E\big[(X - \theta)\,g(X)\big] = \mathbb E\big[g'(X)\big]$.

*Derivation.* The density $\phi(x - \theta)$ satisfies $\phi'(x - \theta) = -(x - \theta)\phi(x - \theta)$. Integrating by parts, $\int (x - \theta)g(x)\phi(x - \theta)\,dx = -\int g\,\phi'\,dx = \int g'\phi\,dx$, the boundary term vanishing. $\qquad\blacksquare$

**Claim.** For $X \sim \mathcal N(\boldsymbol\theta, I_p)$, $p \ge 3$, the estimator $\hat{\boldsymbol\theta}_\text{JS} = \big(1 - \tfrac{p - 2}{\lVert X\rVert^2}\big)X$ has risk

$$\mathbb E\lVert\hat{\boldsymbol\theta}_\text{JS} - \boldsymbol\theta\rVert^2 = p - (p - 2)^2\,\mathbb E\Big[\frac{1}{\lVert X\rVert^2}\Big] < p .$$

*Derivation.* Write $\hat{\boldsymbol\theta}_\text{JS} - \boldsymbol\theta = (X - \boldsymbol\theta) - (p - 2)X/\lVert X\rVert^2$. The squared norm has three terms: $\mathbb E\lVert X - \boldsymbol\theta\rVert^2 = p$; the cross term $-2(p - 2)\sum_i\mathbb E\big[(X_i - \theta_i)X_i/\lVert X\rVert^2\big]$; and $(p - 2)^2\mathbb E\big[1/\lVert X\rVert^2\big]$. By Stein's lemma applied to each coordinate with $g_i(X) = X_i/\lVert X\rVert^2$,

$$\mathbb E\Big[(X_i - \theta_i)\frac{X_i}{\lVert X\rVert^2}\Big] = \mathbb E\Big[\frac{1}{\lVert X\rVert^2} - \frac{2X_i^2}{\lVert X\rVert^4}\Big],$$

and the sum over $i$ is $(p - 2)\,\mathbb E\big[1/\lVert X\rVert^2\big]$. The cross term is therefore $-2(p - 2)^2\mathbb E[1/\lVert X\rVert^2]$, and adding the third term gives the claim. $\qquad\blacksquare$

- The maximum-likelihood estimate $X$ is **inadmissible** in three or more dimensions: another estimator is better for every $\boldsymbol\theta$.
- At $\boldsymbol\theta = 0$, $\lVert X\rVert^2 \sim \chi^2_p$ and $\mathbb E[1/\chi^2_p] = 1/(p - 2)$: the risk is 2, whatever $p$.
- The guarantee is for the total. Individual coordinates can get worse.
- **It is empirical Bayes.** If $\theta_i \sim \mathcal N(0, \tau^2)$ then the Bayes rule is $(1 - B)X$ with $B = 1/(1 + \tau^2)$, and $(p - 2)/\lVert X\rVert^2$ is an unbiased estimate of $B$. The price of estimating $B$ is $2B$ in risk.

## 5. Result 4: evidence, leave-one-out, stacking

**Evidence as prediction.** By the chain rule,

$$\log p(y_{1:n} \mid M) = \sum_{i=1}^n \log p(y_i \mid y_{1:i-1}, M) .$$

The evidence is the total log score of predicting each observation from those before it, **starting from the prior**. The first terms are predictions made with little or no data, so a vague prior is punished without limit. That is the prior sensitivity of Week 1.9, seen from another side.

**Leave-one-out** scores each observation with the model fitted to all the others: $\text{elpd}_\text{loo} = \sum_i \log p(y_i \mid y_{-i}, M)$. It estimates predictive performance at the sample size one actually has, and is insensitive to priors that the data overwhelm.

**Model averaging by evidence** gives weights $w_k \propto p(M_k)\,p(y \mid M_k)$. They are posterior probabilities under the assumption that one of the candidates is true. Log evidences differ by amounts that grow with $n$, so the weights collapse onto a single model: the one closest to the truth in Kullback–Leibler divergence.

**Stacking** chooses weights on the simplex to maximise the leave-one-out score of the mixture:

$$\hat{\mathbf w} = \arg\max_{\mathbf w}\ \sum_i \log\sum_k w_k\,p_k(y_i \mid y_{-i}) .$$

It makes no assumption that a candidate is true, and it can keep several models that are good in different places. In the lab, with three forward models each missing an effect: evidence weights $(0, 1, 0)$ and a test score of $-0.77$; stacking weights $(0, 0.69, 0.31)$ and $-0.62$.

> **Why?** A stacked mixture of two models, one without the angle effect and one without the time effect, is still worse than the single model with both. What does the mixture actually do?

## 6. Worked example

Session 7: $y_7 = 0.30\,\%$, $s_7 = 0.30\,\%$; $\mu = 0.05\,\%$, $\tau = 0.15\,\%$.

1. $B_7 = 0.09/(0.09 + 0.0225) = 0.80$.
2. $\hat\theta_7 = 0.2 \times 0.30 + 0.8 \times 0.05 = 0.10\,\%$, with standard deviation $\sqrt{0.2 \times 0.09} = 0.134\,\%$ instead of 0.30 %.
3. A session measured to 0.10 % with the same reading: $B = 0.31$, $\hat\theta = 0.223\,\%$, standard deviation 0.083 %.
4. Next flight, no session: $\sqrt{\tau^2 + (s^2 + \tau^2)/J} = \sqrt{0.0225 + 0.0625/8} = 0.174\,\%$ for $s = 0.20$, if $\tau$ were known. That number, multiplied by 103.6, is the differential calibration term of the budget of $F$: 0.18, or 12 %.

## 7. What breaks

| Assumption | If it fails |
|---|---|
| Groups exchangeable | A known difference (season, operator, hardware change) must enter as a covariate or a further level; otherwise groups are shrunk across a real boundary |
| Normal population | One outlying session inflates $\tau$ and reduces shrinkage for all; a heavy-tailed population protects the rest |
| $s_j$ known | Estimated $s_j$ from few repeats are themselves noisy; model them too |
| A candidate model is true | Evidence weights over-commit; use stacking |
| Independent observations in leave-one-out | Spatially or temporally correlated data leak; leave out blocks (Semester 2) |

## 8. Common misconceptions

1. *"Shrinkage biases my estimates."* It does, and it lowers their total error. Unbiasedness of each estimate is not the goal.
2. *"Pooling is only for similar groups."* The model learns how similar they are; if they are not, $\tau$ is large and nothing is pooled.
3. *"$\hat\tau = 0$, so the sessions agree."* With eight sessions that happens in a quarter of cases when they do not.
4. *"The model with the highest evidence is the true one."* It is the least wrong of those offered.
5. *"Model averaging accounts for model uncertainty."* Only if a candidate is true. Otherwise it selects.

## 9. Further threads

- Hierarchies with non-normal likelihoods need sampling: Week 1.13. Funnel geometry, the classic difficulty, arises exactly from small $\tau$.
- Pareto-smoothed importance sampling makes leave-one-out cheap for sampled posteriors: Week 1.13.
- Gaussian processes (Semester 2) are hierarchical models with a population of functions.

## 10. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Partial pooling | $\hat\theta_j = (1 - B_j)y_j + B_j\mu$, variance $(1 - B_j)s_j^2$ | normal–normal, known $\mu$, $\tau$ |
| Marginal | $y_j \sim \mathcal N(\mu, s_j^2 + \tau^2)$ | same |
| Stein's lemma | $\mathbb E[(X - \theta)g(X)] = \mathbb E[g'(X)]$ | unit normal noise |
| James–Stein risk | $p - (p - 2)^2\,\mathbb E[1/\lVert X\rVert^2]$ | $p \ge 3$ |
| Evidence | $\sum_i \log p(y_i \mid y_{1:i-1})$ | chain rule |
| Stacking | maximise the leave-one-out log score of the mixture | exchangeable observations |

- Hierarchical normal model, eight groups: Gelman et al., *Bayesian Data Analysis*, chapter 5. Priors for $\tau$: Gelman, Bayesian Analysis 1 (2006).
- James–Stein and empirical Bayes: Efron, *Large-Scale Inference*, chapter 1; Stein, Annals of Statistics 9 (1981).
- Leave-one-out and stacking: Vehtari, Gelman & Gabry, Statistics and Computing 27 (2017); Yao et al., Bayesian Analysis 13 (2018).
- Numbers of this week: `tests/test_solutions.py` in this folder.
