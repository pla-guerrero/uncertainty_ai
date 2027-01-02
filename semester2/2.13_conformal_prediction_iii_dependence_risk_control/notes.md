# Week 2.13 — Conformal prediction III: dependence, risk control, predictive distributions

Notation: [NOTATION.md](../../NOTATION.md), and that of Week 2.11: scores $S_1, \dots, S_{n+1}$, $S_{(k)}$ the $k$-th smallest of the first $n$, $k = \lceil (n+1)(1-\alpha) \rceil$, $\hat\mu(x)$ a prediction, $u(x)$ a scale. Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $K$ calibration units (plots, flights) of $m$ pixels; $L_i(\lambda)$ the loss of case $i$ at setting $\lambda \in \Lambda$, $B$ its upper bound, $\hat R_n(\lambda) = \frac1n\sum_{i \le n}L_i(\lambda)$, $R(\lambda) = \mathbb E[L_i(\lambda)]$; $\delta$ an error probability; $\tau$ a uniform random number; $f(x)$ a map's prediction; $n$ labelled and $N$ unlabelled plots; $\omega$ the weight of the map in a prediction-powered estimate.

## 1. The problem

Week 2.11 gave a guarantee for one kind of statement (the outcome lies in a set) under one assumption (exchangeability). This week relaxes both. Sections 2 and 3 ask what the guarantee becomes when pixels are spatially dependent, and what calibrating by plots repairs. Sections 4 and 5 replace "the outcome is missed" by any bounded loss, for example the fraction of shaded pixels that a mask misses. Section 6 replaces the set by a distribution. Sections 7 and 8 turn from single predictions to what is usually reported, a mean or an area over a field. Repairs for a *known* or *slowly changing* shift belong to Week 2.12, "Conformal prediction II: conditional coverage, shift, online".

## 2. Result 1: what broken exchangeability costs

Let $S^i$ be the vector $S = (S_1, \dots, S_{n+1})$ with the entries $i$ and $n + 1$ swapped, and $d_\text{TV}$ the total-variation distance between two distributions, the largest difference of the probabilities they give to one event.

**Assumption.** None on the distribution of $S$; $k \le n$.

**Claim.** $\displaystyle P\big(S_{n+1} \le S_{(k)}\big) \ \ge\ 1 - \alpha - \frac{1}{n+1}\sum_{i=1}^n d_\text{TV}\big(S, S^i\big) .$

*Derivation.* Let $T_{(k)}$ be the $k$-th smallest of all $n + 1$ scores and call index $j$ *strange* if $S_j > T_{(k)}$. At most $n + 1 - k \le \alpha(n+1)$ indices are strange. By step 1 of the quantile lemma, which used no probability, $S_{n+1} > S_{(k)}$ if and only if $n + 1$ is strange in $S$. Since $T_{(k)}$ is symmetric, $n + 1$ is strange in $S^i$ if and only if $i$ is strange in $S$. Hence, for every $i$,
$$P(n+1 \text{ strange in } S) \le P(n+1 \text{ strange in } S^i) + d_\text{TV}(S, S^i) = P(i \text{ strange in } S) + d_\text{TV}(S, S^i) .$$
Average over $i = 1, \dots, n + 1$ (the last distance is zero). The first terms average to $\mathbb E[\#\text{strange}]/(n+1) \le \alpha$. $\qquad\blacksquare$

**What it means.**

- Exchangeability is the case in which every distance is zero. Dependence as such costs nothing; what costs is that the test point stands in a *different relation* to the others than the calibration points do.
- **Space.** $K$ plots of $m$ pixels and a test pixel in a new plot: every calibration pixel has $m - 1$ neighbours with which it shares a structured error, the test pixel has none. Every swap changes the distribution.
- **Time.** For a stationary series the next value has neighbours on one side only, and early values are far from it. If the 99 calibration values span many correlation lengths the loss is small (0.89 for a correlation length of about 10 steps in the lab); if they span one, it is not (0.84).
- The distance is a worst case over events, and the bound can be far below the actual coverage or even negative. It explains; it does not predict the size of the loss.

## 3. Result 2: plots as the unit

Plot $i$ contributes $m$ scores $S_{i1}, \dots, S_{im}$. Give each pixel the mass $\frac{1}{(K+1)m}$, put the remaining $\frac{1}{K+1}$ at $+\infty$, and let $\hat q$ be the $(1-\alpha)$ quantile of this distribution: the smallest $q$ at which its distribution function reaches $1 - \alpha$.

**Assumptions.** **H1** The $K + 1$ plots, each with its whole vector of scores, are exchangeable. Inside a plot any dependence is allowed. **H2** The test pixel is drawn uniformly from plot $K + 1$, independently of the scores. **H3** The score function was fixed without these plots.

**Claim.** $P(S_{\text{test}} \le \hat q) \ge 1 - \alpha$.

*Derivation.* Let $H(q) = \frac{1}{(K+1)m}\sum_{i=1}^{K+1}\sum_{j=1}^m\mathbf 1\{S_{ij} \le q\}$ be the distribution function with the test plot included, and $q'$ its $(1-\alpha)$ quantile. Moving the mass of the test plot to $+\infty$ lowers the distribution function at every finite $q$, so $q' \le \hat q$. By H2, $P(S_\text{test} \le q') = \mathbb E\big[\frac1m\sum_j\mathbf 1\{S_{K+1,j} \le q'\}\big]$. Since $q'$ is a symmetric function of the plots, H1 makes this expectation the same for every plot $i$ in place of $K + 1$; it therefore equals the average over $i$, which is $\mathbb E[H(q')] \ge 1 - \alpha$. Finally $P(S_\text{test} \le \hat q) \ge P(S_\text{test} \le q')$. $\qquad\blacksquare$

Two other rules use the same unit, both by Result 2 of Week 2.11 applied to $K$ scores. **One pixel per plot**, drawn at random: coverage exactly $k/(K+1)$ without ties, with $k = \lceil (K+1)(1-\alpha) \rceil$. **One score per plot**, for example the 90th percentile of its absolute errors: with probability at least $1 - \alpha$, at least 90 % of the pixels of the new plot are covered.

**What blocking guarantees, and what it does not.**

- The number of observations is $K$. A finite interval needs $K + 1 \ge 1/\alpha$: nine plots for 90 %, however many pixels they contain.
- The first two rules are averages over plots. In the lab about 5 to 7 % of new plots have fewer than half of their pixels covered under pooling. Of the three, only the plot-level score speaks about a plot as a whole.
- The guarantee reaches as far as H1. Plots of one flight share the flight's error. They are exchangeable with other plots of that flight and not with the next flight, and no finer division of the flight changes that. The unit must be the thing that will be new.
- Blocks cut from **one** continuous field are not exchangeable: neighbouring blocks are more strongly dependent than distant ones. If the blocks are large compared with the correlation range, the guarantee holds approximately; no finite-sample statement follows from Result 2. An error that is constant over the field is invisible, as it was to the variogram of Week 2.2.
- For **interpolation** between observed pixels the relevant exchangeability is local: with dense sampling, nearby pixels are nearly exchangeable, and the calibration uses neighbours (Mao, Martin and Reich). That is an asymptotic statement about gaps in a map, not about new plots.

> **Why?** A colleague has one flight over one field and 20 000 pixels with reference values. He divides the field into 100 blocks "to remove the spatial dependence" and calibrates with Result 2. For which future statement is this an improvement over pooling, and for which is it no help?

## 4. Result 3: conformal risk control

A mask flags a pixel as shaded if its estimated probability is at least $1 - \lambda$. The loss of a tile is the fraction of its shaded pixels that are not flagged. The aim is an expected loss of at most $\alpha$ on a new tile. More generally each case $i$ has a random function $L_i: \Lambda \to \mathbb R$, and

$$\hat\lambda = \inf\Big\{\lambda \in \Lambda : \frac{n}{n+1}\,\hat R_n(\lambda) + \frac{B}{n+1} \le \alpha\Big\}, \qquad \hat\lambda = \lambda_\text{max} \text{ if the set is empty.}$$

**Assumptions.**
- **C1** $L_1, \dots, L_{n+1}$ are exchangeable random functions. In particular the model and the loss were fixed without these cases.
- **C2** Each $L_i$ is non-increasing in $\lambda$.
- **C3** Each $L_i$ is right-continuous, and $\Lambda$ is a closed bounded set of numbers with largest element $\lambda_\text{max}$. On a finite grid right-continuity is automatic.
- **C4** $0 \le L_i(\lambda) \le B < \infty$, with $B$ known.
- **C5** $L_i(\lambda_\text{max}) \le \alpha$ almost surely: the most cautious setting is acceptable.

**Claim.** $\mathbb E\big[L_{n+1}(\hat\lambda)\big] \le \alpha$.

*Derivation.* *Step 1: an oracle that has seen the test case.* Let $\hat R_{n+1}(\lambda) = \frac{1}{n+1}\sum_{i=1}^{n+1}L_i(\lambda)$ and $\hat\lambda' = \inf\{\lambda \in \Lambda : \hat R_{n+1}(\lambda) \le \alpha\}$. By C5 the set contains $\lambda_\text{max}$ and is not empty. By C3 the infimum belongs to $\Lambda$, and $\hat R_{n+1}$ is right-continuous, so the infimum belongs to the set: $\hat R_{n+1}(\hat\lambda') \le \alpha$.

*Step 2: the rule is at least as cautious as the oracle.* By C4, for every $\lambda$,
$$\hat R_{n+1}(\lambda) = \frac{n\hat R_n(\lambda) + L_{n+1}(\lambda)}{n+1} \le \frac{n\hat R_n(\lambda) + B}{n+1} .$$
Every $\lambda$ that satisfies the condition of the rule satisfies that of the oracle, so $\hat\lambda' \le \hat\lambda$. If the rule's set is empty, $\hat\lambda = \lambda_\text{max} \ge \hat\lambda'$ as well.

*Step 3: monotonicity.* By C2, $L_{n+1}(\hat\lambda) \le L_{n+1}(\hat\lambda')$.

*Step 4: symmetry.* $\hat\lambda'$ is a symmetric function of $L_1, \dots, L_{n+1}$. Exchanging $i$ and $n + 1$ leaves the joint distribution (C1) and $\hat\lambda'$ unchanged, so $\mathbb E[L_i(\hat\lambda')]$ is the same for all $i$. It equals the average,
$$\mathbb E\big[L_{n+1}(\hat\lambda')\big] = \frac{1}{n+1}\sum_{i=1}^{n+1}\mathbb E\big[L_i(\hat\lambda')\big] = \mathbb E\big[\hat R_{n+1}(\hat\lambda')\big] \le \alpha$$
by step 1. With step 3, $\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$. $\qquad\blacksquare$

**What it means.**

- It is the quantile lemma with an average in place of a count. For the loss $\mathbf 1\{S_i > \lambda\}$, $B = 1$, the condition reads $\#\{S_i \le \lambda\} \ge (n+1)(1-\alpha)$, so $\hat\lambda = S_{(k)}$: split conformal prediction.
- The term $B/(n+1)$ is the price of the unknown test case, taken at its worst. Without it (the plug-in rule $\hat R_n \le \alpha$) the risk is above $\alpha$ when $n$ is small: 0.112 for $n = 10$ in the lab. The correction needs $B/(n+1) \le \alpha$, that is $n \ge 9$ at $\alpha = 0.1$, or the rule returns $\lambda_\text{max}$.
- If the losses are also independent and identically distributed and have no jump at a common fixed $\lambda$, the risk is at least $\alpha - 2B/(n+1)$: the rule is nearly tight for large $n$ (Angelopoulos et al.; not derived here).
- **It is an expectation over calibration sets.** For one calibration the risk $R(\hat\lambda)$ can exceed $\alpha$; at $n = 200$ it did in about a third of the lab's runs.
- **The unit is the tile.** Counting pixels as cases changes the risk (pixels of heavily shaded tiles then weigh more) and overstates $n$.

> **Why?** Where exactly does the derivation fail if the loss first falls and then rises with $\lambda$? Propose a modification of the loss that restores the guarantee, and say what it costs.

## 5. Result 4: learn-then-test

For a loss that is not monotone, or for a guarantee about the calibration set at hand, each setting becomes a hypothesis. $H_\lambda: R(\lambda) > \alpha$ says that $\lambda$ is unacceptable, and rejecting it certifies $\lambda$.

**Assumptions.** **T1** The losses of different cases are independent and identically distributed (stronger than C1). **T2** $0 \le L_i \le B$. **T3** $\Lambda$ is finite and fixed in advance, with its order if an order is used. No monotonicity.

**Claim.** (i) $p_\lambda = \exp\big\{-2n\,(\alpha - \hat R_n(\lambda))_+^2/B^2\big\}$ is a p-value for $H_\lambda$. (ii) Let $\hat\Lambda$ be the settings with $p_\lambda \le \delta/\lvert\Lambda\rvert$ (Bonferroni), or those passed by testing at level $\delta$ in a fixed order until the first failure (fixed sequence). Then $P\big(R(\lambda) \le \alpha \text{ for all } \lambda \in \hat\Lambda\big) \ge 1 - \delta$, so any choice from $\hat\Lambda$, made in any way, is safe.

*Derivation.* (i) Let $R(\lambda) > \alpha$, $v \in (0, 1)$ and $t = B\sqrt{\ln(1/v)/(2n)}$. Then $p_\lambda \le v$ means $\hat R_n \le \alpha - t$, which implies $\hat R_n \le R - t$, and Hoeffding's inequality (Week 1.2) gives $P(\hat R_n \le R - t) \le \exp(-2nt^2/B^2) = v$. (ii) Bonferroni: the union bound of Week 1.4. Fixed sequence: let $\lambda_\ast$ be the first setting in the order with $R(\lambda_\ast) > \alpha$; the order is fixed, so $\lambda_\ast$ is not random. To certify any unacceptable setting the procedure must first pass $\lambda_\ast$, which has probability at most $\delta$. $\qquad\blacksquare$

**What it means.**

- It is family-wise error control with the roles of Week 1.4: a "discovery" is a certified setting, a false discovery is an unsafe one. The search over settings is paid for explicitly.
- The fixed sequence pays nothing for the number of settings if the order is good: from the most cautious downwards. It stops at the first failure, so one bad setting early in the order ends it.
- Hoeffding's p-value with zero observed loss is $e^{-2n\alpha^2}$ (for $B = 1$). Certifying anything at $\alpha = \delta = 0.1$ needs $n \ge 116$, and with Bonferroni over 201 settings $n \ge 381$. Sharper p-values exist (binomial for 0–1 losses, Hoeffding–Bentkus in MAPIE), as do e-values, which allow the sample to grow.
- **CRC or learn-then-test?** CRC: monotone loss, average guarantee, few cases, little waste. Learn-then-test: any loss, a guarantee with confidence $1 - \delta$ for this calibration, more cases.

## 6. Result 5: conformal predictive distributions

Use the **signed** score $s(x, y) = (y - \hat\mu(x))/u(x)$, $u > 0$, and let $C_i(x) = \hat\mu(x) + u(x)S_i$: the outcomes that would give the test point the score of calibration point $i$. Define

$$Q(y, \tau \mid x) = \frac{\#\{i \le n : C_i(x) < y\} + \tau\,\big(1 + \#\{i \le n : C_i(x) = y\}\big)}{n + 1}, \qquad \tau \sim U(0, 1) .$$

**Assumptions.** **D1** $Z_1, \dots, Z_{n+1}$ are exchangeable and the score was fixed without them. **D2** $\tau$ is uniform on $(0, 1)$ and independent of them.

**Claim.** $Q$ is non-decreasing in $y$, and $Q(Y_{n+1}, \tau \mid X_{n+1})$ is exactly uniform on $(0, 1)$, for every $n$, every distribution and every $\hat\mu$.

*Derivation.* As $y$ passes a value $C_i$ that occurs $a$ times, $Q$ moves from $(b + \tau)/(n+1)$ through $(b + \tau(1 + a))/(n+1)$ to $(b + a + \tau)/(n+1)$: non-decreasing. For the second part, $C_i < Y_{n+1}$ if and only if $S_i < S_{n+1}$, because $u > 0$. Condition on the multiset of the $n + 1$ scores: distinct values $v_1 < \dots < v_J$ with multiplicities $m_1, \dots, m_J$, $\sum m_j = n + 1$. By exchangeability $S_{n+1} = v_j$ with probability $m_j/(n+1)$. In that case $M_j = m_1 + \dots + m_{j-1}$ calibration scores lie below it and $m_j - 1$ are tied with it, so $Q = (M_j + \tau m_j)/(n + 1)$, which is uniform on an interval of length $m_j/(n+1)$. The intervals for $j = 1, \dots, J$ tile $(0, 1)$, and each is chosen with a probability equal to its length. $Q$ is therefore uniform given the multiset, and hence uniform. $\qquad\blacksquare$

**What it means.**

- This is the probability integral transform of Week 1.11, uniform by construction. Every one-sided or two-sided interval read off $Q$ has its nominal coverage, on average over calibration sets and test points.
- **The randomisation makes it exact.** Without $\tau$ the rank takes at most $n + 1$ values. For a report one gives the band between $\tau = 0$ and $\tau = 1$, of width $1/(n+1)$ away from ties, or $\tau = \tfrac12$.
- The distribution puts no finite limits on the tails: mass of order $1/(n+1)$ lies beyond the smallest and beyond the largest $C_i$, without a location. Statements about events rarer than that cannot be made.
- **Uniform PIT is not a ranking.** It holds for a useless $\hat\mu$. It is also marginal: with constant $u$ the distribution is too wide where the noise is small and too narrow where it is large, and the two cancel in the PIT histogram. Sharpness is measured by a proper score: the CRPS of the $n$ equally weighted values $C_i$. In the lab it is 0.110 with the noise budget as $u(x)$ and 0.113 with a constant.

## 7. Result 6: prediction-powered inference for a mean

**Assumptions.** **Q1** $(X_i, Y_i)$, $i = 1, \dots, n$, are independent draws from $P$. **Q2** $\tilde X_1, \dots, \tilde X_N$ are independent draws from the same distribution of $X$, independent of the labelled ones. **Q3** $f$ was fixed without these data; $Y$ and $f(X)$ have finite variances $\sigma_y^2$, $\sigma_f^2 > 0$, and covariance $c = \rho\,\sigma_y\sigma_f$.

**Claim.** For fixed $\omega$, the estimate $\hat\theta_\omega = \dfrac{\omega}{N}\sum_{i=1}^Nf(\tilde X_i) + \dfrac1n\sum_{i=1}^n\big(Y_i - \omega f(X_i)\big)$ of $\theta = \mathbb E[Y]$ is unbiased whatever the quality of $f$, and

$$\mathbb V[\hat\theta_\omega] = \frac{\omega^2\sigma_f^2}{N} + \frac{\mathbb V[Y - \omega f(X)]}{n} .$$

With $\omega = 1$ it beats the labelled mean, of variance $\sigma_y^2/n$, if and only if $\dfrac{c}{\sigma_f^2} > \dfrac12\Big(1 + \dfrac nN\Big)$. The best weight and its variance are

$$\omega^\ast = \frac{c}{\sigma_f^2\,(1 + n/N)}, \qquad \mathbb V[\hat\theta_{\omega^\ast}] = \frac{\sigma_y^2}{n}\Big(1 - \frac{\rho^2}{1 + n/N}\Big) \le \frac{\sigma_y^2}{n} .$$

*Derivation.* Expectation: $\omega\,\mathbb E[f] + \mathbb E[Y] - \omega\,\mathbb E[f] = \theta$, since $X$ and $\tilde X$ have the same distribution. The two sums are independent (Q1, Q2), each a mean of independent terms, so their variances add: the displayed formula. Expand $\mathbb V[Y - \omega f] = \sigma_y^2 - 2\omega c + \omega^2\sigma_f^2$:
$$\mathbb V[\hat\theta_\omega] = \frac1n\Big[\sigma_y^2 - 2\omega c + \omega^2\sigma_f^2\Big(1 + \frac nN\Big)\Big] .$$
At $\omega = 1$ this is below $\sigma_y^2/n$ if and only if $2c > \sigma_f^2(1 + n/N)$. As a quadratic in $\omega$ it is smallest at $\omega^\ast$, where the bracket is $\sigma_y^2 - c^2/\big(\sigma_f^2(1 + n/N)\big)$, and $c^2/\sigma_f^2 = \rho^2\sigma_y^2$. $\qquad\blacksquare$

**What it means.**

- The labelled plots measure the bias of the map; the map supplies the variation that the labelled plots did not sample. The predictions alone have variance $\sigma_f^2/N$ around $\mathbb E[f]$, a precise answer to the wrong question.
- $c/\sigma_f^2$ is the slope of the regression of $Y$ on $f$. For $N \gg n$ the condition is that this slope exceeds one half. A correlation alone is not enough: a map with exaggerated contrast can be highly correlated with $Y$ and still hurt at $\omega = 1$.
- For $N \gg n$ the tuned estimate is worth $n/(1 - \rho^2)$ labelled plots. It is the regression estimator of survey sampling.
- **Interval.** $\hat\theta_\omega \pm t\,\sqrt{\omega^2s_f^2/N + s_{y-\omega f}^2/n}$ with sample variances, by the central limit theorem: approximate, not finite-sample. Estimating $\omega$ from the same $n$ plots adds an error that vanishes with $n$; at $n = 30$ the lab finds 94.2 % in place of 95 %.

## 8. Result 7: one field, and where the plots stand

Q1 asks for independent plots, which a field does not provide. The target is usually the mean $\theta = \bar y$ of **this** field of $N$ plots, all of them mapped. Write $e_i = y_i - f_i$.

**Assumption.** **W1** The $n$ reference plots are a simple random sample without replacement of the $N$ plots. The $N$ values are fixed numbers; nothing is assumed about them.

**Claim.** $\hat\theta = \bar f + \bar e_n$ is unbiased for $\bar y$, with $\mathbb V[\hat\theta] = \Big(1 - \dfrac nN\Big)\dfrac{S_e^2}{n}$, $S_e^2 = \dfrac{1}{N-1}\sum_{i=1}^N(e_i - \bar e)^2$.

*Derivation.* Let $I_i$ indicate that plot $i$ is drawn; $\mathbb E[I_i] = n/N$, which gives $\mathbb E[\bar e_n] = \bar e$ and $\mathbb E[\hat\theta] = \bar f + \bar e = \bar y$. With $g = \frac nN(1 - \frac nN)$, $\mathbb V[I_i] = g$, and since $\sum_iI_i = n$ is constant, $0 = Ng + N(N-1)\,\mathrm{Cov}(I_i, I_j)$, so $\mathrm{Cov}(I_i, I_j) = -g/(N-1)$. With $a_i = e_i - \bar e$, $\sum_ia_i = 0$ and hence $\sum_{i \ne j}a_ia_j = -\sum_ia_i^2$:
$$\mathbb V[\bar e_n] = \frac{g}{n^2}\Big[\sum_ia_i^2 + \frac{1}{N-1}\sum_ia_i^2\Big] = \frac{g}{n^2}\,\frac{N}{N-1}\sum_ia_i^2 = \Big(1 - \frac nN\Big)\frac{S_e^2}{n} . \qquad\blacksquare$$

**What it means.**

- **Random placement makes spatial correlation irrelevant** for the variance of the estimated mean of this field: the probability comes from the draw, not from the field. (The normal or Student interval around it remains an approximation.) In the lab the coverage is 95 % although neighbouring plots are strongly correlated.
- **Clusters drawn at random** (strips, transects): apply the claim to cluster means, with $n$ the number of clusters. Treating the plots as independent gave 73 % in the lab, the design effect of Week 2.14; using six strip means with 5 degrees of freedom gave 95 %.
- **Plots placed for convenience** (one corner) have no design. Their common error is not visible in their scatter (coverage 31 %), and only a model of the covariance (Week 2.2) can supply the missing variance.
- The claim is about one field. For a statement about fields in general the field is the unit.

**Areas.** For the area fraction with a property, $y_i$ and $f_i$ are indicators. Counting map pixels estimates $\bar f = \bar y + \text{(false positives)} - \text{(false negatives)}$, as fractions of the field, which is biased unless the two cancel; $\bar f + \bar e_n$ corrects it. The stratified estimator recommended by Olofsson et al. uses the map classes $h$ with known shares $W_h$: $\hat A = \sum_hW_h\bar y_h$, with $\bar y_h$ the fraction with the property among the reference plots of class $h$. In the lab it had the smallest standard deviation of the three, and $\omega = 1$ was worse than the reference plots alone.

## 9. Worked example

1. **Plots.** 20 reference plots of 100 pixels, $\alpha = 0.1$. One pixel per plot: $k = \lceil 21 \times 0.9 \rceil = 19$, coverage $19/21 = 0.905$. Weighted rule: mass 0.9 needs $0.9 \times 21 \times 100 = 1890$ of the 2000 pixels, so $\hat q$ is the 1890th smallest score; pooling takes the 1801st.
2. **Mask.** 20 tiles; the losses at $\lambda = 0.5, 0.6, 0.7, 0.8$ sum to 2.40, 1.50, 1.05, 0.60. CRC needs $(\text{sum} + 1)/21 \le 0.1$: 0.162, 0.119, 0.098, 0.076, so $\hat\lambda = 0.7$. The plug-in rule accepts 0.6. Learn-then-test certifies nothing with 20 tiles: $e^{-2 \times 20 \times 0.01} = 0.67$.
3. **Distribution.** Signed residuals $-0.31, -0.17, -0.12, -0.05, 0.03, 0.08, 0.10, 0.22, 0.45$, constant $u$, prediction 1.40. For $F < 1.45$: five $C_i$ lie below, so $Q$ is between 0.5 and 0.6. The interval between the smallest and the largest $C_i$, $[1.09, 1.85]$, has coverage $8/10$.
4. **Field mean.** $\sigma_y^2 = 0.1225$, map error variance 0.0500 and independent of $y$, so $\sigma_f^2 = 0.1725$ and $c = 0.1225$; $n = 30$, $N = 1600$. Labelled only: 0.0639. $\omega = 1$: $\sqrt{0.1725/1600 + 0.05/30} = 0.0421$, worth 69 labelled plots. Slope $0.710 > 0.509$. Tuned: $\omega^\ast = 0.697$, 0.0352, worth 99.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| H1, exchangeable units | New flight, plots from one flight: 0.84 in place of 0.90 in the lab. Calibrate on flights |
| $K + 1 \ge 1/\alpha$ | The valid interval is infinite; a pooled one is finite and wrong |
| C2, monotone loss | No guarantee: 0.15 against a target of 0.10 in the lab's example. Learn-then-test, or the monotone envelope of the loss |
| C4, known bound $B$ | The correction $B/(n+1)$ is undefined; for unbounded losses (squared error) truncate or use another method |
| C5, a safe setting exists | The rule returns $\lambda_\text{max}$ and the risk may exceed $\alpha$. Undefined losses ($0/0$) must be assigned deliberately |
| T1, independent cases | Hoeffding's p-value is too small; tiles of one image are not independent cases |
| T3, settings fixed in advance | A grid or order refined on the same data is an unpaid search |
| Q2, same distribution | $\hat\theta_\omega$ is biased by $\omega(\mathbb E[f(\tilde X)] - \mathbb E[f(X)])$: reference plots from one variety, map over two |
| Q3, map trained elsewhere | Training residuals are too small; the correction and its variance are understated. Cross-fit |
| W1, random placement | No design-based variance; 31 % coverage in the lab for a corner |
| $y$ is the truth | The estimate inherits the error of the reference (Week 2.14) |

## 11. Common misconceptions

1. *"Spatial correlation invalidates conformal prediction."* It is harmless for a random pixel of the sampled plots, and for a new plot if the plot is the unit.
2. *"Blocking removes the dependence."* It moves the exchangeability assumption from pixels to blocks. The assumption has to be true there.
3. *"The mask misses at most 10 % in every tile."* On average over tiles and calibration sets.
4. *"Risk control and a 10 % validated error are the same."* The setting was selected on the calibration data; the validated error of a selected setting is optimistic.
5. *"A uniform PIT histogram shows a good forecast."* It shows a valid one. This one is uniform by construction.
6. *"More predictions reduce the uncertainty."* They reduce $\sigma_f^2/N$, the small term when $N \gg n$. The labelled plots and the quality of the map decide.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Swap bound | coverage $\ge 1 - \alpha - \frac{1}{n+1}\sum_id_\text{TV}(S, S^i)$ | nothing |
| Plots as units | weights $\frac{1}{(K+1)m}$ and $\frac{1}{K+1}$ at infinity: coverage $\ge 1 - \alpha$ | exchangeable plots, random test pixel |
| Risk control | $\hat\lambda = \inf\{\lambda: (n\hat R_n + B)/(n+1) \le \alpha\} \Rightarrow \mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$ | C1–C5 |
| Learn-then-test | $P(R(\hat\lambda) \le \alpha) \ge 1 - \delta$ when something is certified | T1–T3 |
| Predictive distribution | $Q(Y_{n+1}, \tau) \sim U(0, 1)$ | D1, D2 |
| Prediction-powered mean | $\omega^2\sigma_f^2/N + \mathbb V[Y - \omega f]/n$; $\omega = 1$ helps iff $c/\sigma_f^2 > \frac12(1 + n/N)$ | Q1–Q3 |
| One field | $(1 - n/N)S_e^2/n$ | random sample of plots |

- Swap bound: Barber, Candès, Ramdas & Tibshirani, "Conformal prediction beyond exchangeability", Annals of Statistics 51 (2023). Plots as units: Dunn, Wasserman & Ramdas, "Distribution-free prediction sets for two-layer hierarchical models" (JASA); Lee, Barber & Willett, "Distribution-free inference with hierarchical data" (arXiv, 2023).
- Spatial interpolation: Mao, Martin & Reich (arXiv:2006.15640). Conformal prediction with Earth-observation products: Singh et al. (Scientific Reports, 2024).
- Risk control: Angelopoulos, Bates, Fisch, Lei & Schuster (arXiv:2208.02814). Learn-then-test: Angelopoulos, Bates, Candès, Jordan & Lei, "Learn then test: calibrating predictive algorithms to achieve risk control".
- Predictive distributions: Vovk, Shen, Manokhin & Xie (PMLR 60, 2017).
- Prediction-powered inference: Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (arXiv:2301.09633); the tuned weight: Angelopoulos, Duchi & Zrnic, "PPI++: efficient prediction-powered inference". Sampling a finite population, regression and stratified estimators: Cochran, *Sampling Techniques*. Areas: Olofsson et al., Remote Sensing of Environment (2014).
- Numbers of this week: `tests/test_solutions.py` in this folder; lab figures: `tests/test_lab.py`.
