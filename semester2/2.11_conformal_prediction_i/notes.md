# Week 2.11 — Conformal prediction I

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $Z_i = (X_i, Y_i)$, $i = 1, \dots, n$, calibration points; $Z_{n+1}$ the test point; $s(x, y)$ a score function (large when $y$ is a poor fit to $x$); $S_i = s(X_i, Y_i)$; $S_{(k)}$ the $k$-th smallest of $S_1, \dots, S_n$; $\alpha$ the miscoverage level; $k = \lceil (n+1)(1-\alpha) \rceil$; $\hat q$ the conformal quantile; $C(x)$ the prediction set; $G$ the distribution function of the score; $\hat\mu(x)$ a point prediction; $\hat\pi_j(x)$ an estimated class probability.

## 1. The problem

Every interval so far came from a model: a budget with a coverage factor, a posterior, a predictive distribution. Each is right if its model is right, and Week 1.9 showed what happens otherwise. Week 1.11 gave tools to measure the failure on held-out data. Conformal prediction turns the measurement into a construction. It takes any predictor, good or bad, and held-out data with known outcomes, and returns sets with a coverage guarantee that holds for every sample size, every distribution and every model. The guarantee needs one assumption, exchangeability, and it has one limitation that must be understood exactly: it is marginal.

## 2. Exchangeability

Random variables $Z_1, \dots, Z_m$ are **exchangeable** if their joint distribution is the same in every order: $(Z_{\sigma(1)}, \dots, Z_{\sigma(m)})$ has the distribution of $(Z_1, \dots, Z_m)$ for every permutation $\sigma$.

- Independent and identically distributed variables are exchangeable. The converse is false: exchangeable variables are identically distributed and may be dependent.
- A common random factor keeps exchangeability: if $W_1, \dots, W_m$ are independent and identically distributed and $A$ is random, then $AW_1, \dots, AW_m$ are exchangeable and strongly dependent. An illumination level shared by all pixels of one frame is of this kind.
- Sampling without replacement is exchangeable: the pixels of one image, assigned at random to calibration and test, are exchangeable whatever the spatial structure of the image.
- If $Z_1, \dots, Z_m$ are exchangeable and $s$ is a fixed function, $s(Z_1), \dots, s(Z_m)$ are exchangeable.
- What breaks it is asymmetry between the positions, not dependence: a drift in time, a test point from another flight, a model that has seen some of the points and not others.

## 3. Result 1: the quantile lemma

**Assumptions.** **E1** $S_1, \dots, S_{n+1}$ are exchangeable. **E2** They are almost surely distinct.

**Claim.** For every $k \in \{1, \dots, n\}$, under E1,

$$P\big(S_{n+1} \le S_{(k)}\big) \ge \frac{k}{n+1},$$

with equality under E2.

*Derivation.* Let $T_{(k)}$ be the $k$-th smallest of all $n + 1$ scores.

*Step 1: $S_{n+1} \le S_{(k)}$ if and only if $S_{n+1} \le T_{(k)}$.* If $S_{n+1} > S_{(k)}$, at least $k$ of the first $n$ scores lie strictly below $S_{n+1}$; the $k$ smallest of all $n + 1$ are then among the first $n$, so $T_{(k)} = S_{(k)} < S_{n+1}$. If $S_{n+1} \le S_{(k)}$, the scores $S_{(k)}, \dots, S_{(n)}$ are not below $S_{n+1}$, so at most $k - 1$ scores lie strictly below it and $S_{n+1}$ is one of the $k$ smallest of all: $S_{n+1} \le T_{(k)}$.

*Step 2: symmetry.* $T_{(k)}$ is a symmetric function of the $n + 1$ scores. Exchanging positions $i$ and $n + 1$ leaves the joint distribution (E1) and $T_{(k)}$ unchanged, so $P(S_i \le T_{(k)})$ is the same number $p$ for every $i$.

*Step 3: counting.* At least $k$ of the $n + 1$ scores are not larger than $T_{(k)}$, and exactly $k$ if there are no ties. Taking expectations of $\sum_{i=1}^{n+1} \mathbf 1\{S_i \le T_{(k)}\} \ge k$ gives $(n + 1)\,p \ge k$, with equality under E2. $\qquad\blacksquare$

Equivalently: under E1 and E2 the rank of $S_{n+1}$ among the $n + 1$ scores is uniform on $\{1, \dots, n + 1\}$. Nothing was assumed about the distribution of the scores, and independence was not used.

## 4. Result 2: split conformal prediction

Split the labelled data in two. On the **training** part fit anything and fix a score function $s$, for example $s(x, y) = |y - \hat\mu(x)|$. On the **calibration** part compute $S_i = s(X_i, Y_i)$ and

$$\hat q = S_{(k)}, \quad k = \lceil (n+1)(1-\alpha) \rceil, \qquad \hat q = +\infty \text{ if } k > n, \qquad C(x) = \{y : s(x, y) \le \hat q\} .$$

**Assumptions.** **S1** $Z_1, \dots, Z_{n+1}$ are exchangeable given the training data. **S2** The score function does not depend on $Z_1, \dots, Z_{n+1}$. **S3** The scores are almost surely distinct.

**Claim.** Under S1 and S2,

$$P\big(Y_{n+1} \in C(X_{n+1})\big) \ge 1 - \alpha,$$

and if S3 holds and $k \le n$, also $P\big(Y_{n+1} \in C(X_{n+1})\big) = \dfrac{k}{n+1} < 1 - \alpha + \dfrac{1}{n+1}$.

*Derivation.* By the definition of $C$, $Y_{n+1} \in C(X_{n+1})$ if and only if $S_{n+1} \le \hat q$. If $k > n$ the set is everything and the coverage is 1. Otherwise $\hat q = S_{(k)}$. By S1 and S2 the scores $S_1, \dots, S_{n+1}$ are exchangeable (a fixed function of exchangeable variables), so the lemma gives $P(S_{n+1} \le S_{(k)}) \ge k/(n+1)$, and $k \ge (n+1)(1-\alpha)$ by the definition of the ceiling. Under S3 the lemma holds with equality, and $\lceil t \rceil < t + 1$ gives $k/(n+1) < 1 - \alpha + 1/(n+1)$. $\qquad\blacksquare$

**Reading it.**

- The probability is over the $n$ calibration points **and** the test point together. It is not a statement about one calibration set (section 6) or about one $x$ (section 5).
- The rank is taken among $n + 1$, not $n$: the test score is one of the exchangeable scores. Using the empirical $(1-\alpha)$ quantile of the $n$ calibration scores under-covers by about $1/(n+1)$.
- $k \le n$ requires $n + 1 \ge 1/\alpha$: at least 9 calibration points for 90 %, 19 for 95 %, 99 for 99 %. With fewer, the only valid set is everything.
- The lower bound survives ties; the upper bound does not. Discrete scores over-cover; randomising ties restores exactness.
- S2 is why the data are split. If $\hat\mu$ was fitted on the calibration points, their residuals are smaller than a fresh one and the positions are no longer symmetric.

> **Why?** The derivation never used the model: $\hat\mu$ may be arbitrarily bad and the coverage is still at least $1 - \alpha$. Where, then, does a better model show?

## 5. What the guarantee does not say

**It is not conditional on $x$.** Take two groups of equal size with Gaussian prediction errors of standard deviation 1 and 3, and the absolute residual as score. For large $n$, $\hat q$ solves $\tfrac12\big(2\Phi(q) - 1\big) + \tfrac12\big(2\Phi(q/3) - 1\big) = 0.9$: $\hat q = 3.85$. The first group is covered with probability 0.9999 and the second with 0.80. The average is 0.90, as promised. No one in the second group received 90 %.

**It is not conditional on the calibration set.** Section 6.

**It concerns $Y$, not the truth behind $Y$.** If the calibration outcomes are reference measurements, the set covers the reference value of the test point.

**It does not survive a change between calibration and test**, and it does not apply to test points selected after looking at them. A set is valid for a point drawn the way the calibration points were drawn.

Conditional coverage at every $x$ cannot be guaranteed without assumptions on the distribution (Week 2.12). It can be approached by the choice of score: if the conditional distribution of $s(X, Y)$ given $X = x$ does not depend on $x$, then $\{s \le \hat q\}$ has the same coverage at every $x$. A good score is one that is nearly a pivot. Section 8 lists four attempts.

## 6. Result 3: the coverage given the calibration set

**Assumption.** **B1** The scores $S_1, \dots, S_{n+1}$ are independent with a common continuous distribution function $G$. This is stronger than E1.

**Claim.** For $k \le n$, the coverage of the set built from one calibration set is a random variable with

$$P\big(Y_{n+1} \in C(X_{n+1}) \mid Z_1, \dots, Z_n\big) = G\big(S_{(k)}\big) \sim \text{Beta}(k,\ n + 1 - k),$$

with mean $\dfrac{k}{n+1}$ and variance $\dfrac{k\,(n + 1 - k)}{(n+1)^2(n+2)} \approx \dfrac{\alpha(1-\alpha)}{n+2}$.

*Derivation.* Given the calibration set, $\hat q = S_{(k)}$ is a number and $S_{n+1}$ is independent of it, so the conditional coverage is $P(S_{n+1} \le \hat q \mid \hat q) = G(\hat q)$. The variables $U_i = G(S_i)$ are independent and uniform on $(0, 1)$ (the probability integral transform of Week 1.11), and $G$ is non-decreasing, so $G(S_{(k)}) = U_{(k)}$, the $k$-th smallest of $n$ uniform variables. $U_{(k)}$ lies in $[u, u + du]$ when one of the $n$ variables falls there, $k - 1$ of the others fall below and $n - k$ above:

$$p(u) = n\binom{n-1}{k-1}\,u^{k-1}(1-u)^{n-k} = \frac{n!}{(k-1)!\,(n-k)!}\,u^{k-1}(1-u)^{n-k},$$

the density of $\text{Beta}(k, n + 1 - k)$. Its mean $k/(n+1)$ is Result 2 again, by the law of total expectation. $\qquad\blacksquare$

**Consequences**, for $\alpha = 0.1$:

| $n$ | $k$ | distribution | mean | standard deviation | central 90 % |
|---|---|---|---|---|---|
| 20 | 19 | Beta(19, 2) | 0.9048 | 0.063 | 0.784 to 0.982 |
| 100 | 91 | Beta(91, 10) | 0.9010 | 0.030 | 0.848 to 0.945 |
| 1000 | 901 | Beta(901, 100) | 0.9001 | 0.0095 | 0.884 to 0.915 |
| 10 000 | 9001 | Beta(9001, 1000) | 0.9000 | 0.0030 | 0.895 to 0.905 |

- A calibration set is drawn once. The intervals it produces then have one coverage, which is near $1 - \alpha$ and not equal to it, and which a larger test set measures more precisely without changing it.
- **Validation.** The number of covered points among $m$ test points is binomial given the calibration set, hence beta-binomial overall, and the observed coverage has variance close to $\alpha(1-\alpha)\big(1/m + 1/(n+2)\big)$. The exact binomial interval of Week 1.2 accounts for the first term only. With $n = 1000$ and $m = 2000$ the two standard deviations are 0.0095 and 0.0067, together 0.0116.
- **A guarantee for the calibration set at hand.** Choose the smallest rank $k'$ with $P\big(\text{Beta}(k', n + 1 - k') < 1 - \alpha\big) \le \delta$. Then with probability at least $1 - \delta$ over the calibration set, the coverage is at least $1 - \alpha$. For $n = 1000$, $\alpha = 0.1$, $\delta = 0.05$: $k' = 916$ in place of 901. This is the distribution-free tolerance interval of classical statistics, with content $1 - \alpha$ and confidence $1 - \delta$.
- **Without independence.** The beta-binomial law of the covered count does not need B1. The count depends on the scores only through their ranks, and the ranks of $n + m$ exchangeable, distinct scores are a uniformly random permutation, as for independent ones. The number of covered points among $m$ test points is therefore beta-binomial with parameters $(m, k, n + 1 - k)$ for a common random scale and for a random split of a finite set of pixels as well. What B1 adds is the reading of the coverage as one number $G(\hat q)$ attached to the calibration set. With a common random scale that reading holds given the scale, for further points that share it; the probability given the calibration set alone averages over what the set leaves unknown about the scale, and is less dispersed than the Beta distribution.

> **Why?** A colleague calibrates on 1000 points, tests on 2000, finds a coverage of 0.885 and an exact 95 % binomial interval that excludes 0.90. What has been shown, and what has not?

## 7. Result 4: full conformal prediction

Split conformal spends part of the data on calibration only. Full conformal uses all $n$ points for both purposes. For a candidate value $y$ at the test input $x$, fit the model on the augmented data $Z_1, \dots, Z_n, (x, y)$ with an algorithm that **treats its data points symmetrically**, and compute the scores $S_1^y, \dots, S_n^y, S_{n+1}^y$ of all $n + 1$ points under that fit.

**Claim.** If $Z_1, \dots, Z_{n+1}$ are exchangeable, $C(x) = \{y : S_{n+1}^y \le \text{the } k\text{-th smallest of } S_1^y, \dots, S_n^y\}$ covers $Y_{n+1}$ with probability at least $1 - \alpha$.

*Derivation.* At the true value $y = Y_{n+1}$ the augmented data are $Z_1, \dots, Z_{n+1}$. The fit is a symmetric function of them, so permuting the points permutes the scores: $S_1^y, \dots, S_{n+1}^y$ are exchangeable. The lemma applies to them, and $Y_{n+1} \in C(X_{n+1})$ is the event of the lemma. $\qquad\blacksquare$

The price is one fit per candidate $y$ and per test point. Split conformal is the special case in which the fit ignores the calibration and test points, so that the scores do not depend on $y$ and one fit serves all.

## 8. Four scores

| Score $s(x, y)$ | Set $C(x)$ | Nearly a pivot when |
|---|---|---|
| $\lvert y - \hat\mu(x)\rvert$ | $\hat\mu(x) \pm \hat q$ | the error distribution is the same at every $x$ |
| $\lvert y - \hat\mu(x)\rvert / u(x)$, any $u > 0$ | $\hat\mu(x) \pm \hat q\,u(x)$ | $u(x)$ is proportional to the true scale at $x$ |
| $\max\{\hat q_\text{lo}(x) - y,\ y - \hat q_\text{hi}(x)\}$ | $[\hat q_\text{lo}(x) - \hat q,\ \hat q_\text{hi}(x) + \hat q]$ | the quantile estimates are off by the same amount at every $x$ |
| classes: $1 - \hat\pi_y(x)$, or cumulative mass down to $y$ | labels with score $\le \hat q$ | see below |

**A budget as the score.** With $u(x)$ an uncertainty budget, the set is $\hat\mu \pm \hat q\,u$: the expanded uncertainty $U = k\,u_c$ with the coverage factor taken from data. If the budget is complete and the errors Gaussian, $\hat q$ comes out near 1.645 for 90 %. A larger value says that the budget is short on average, and repairs the marginal coverage without saying which term is missing.

**Conformalised quantile regression (CQR).** The $\tau$-quantile of $Y$ given $x$ minimises the expected pinball loss $\rho_\tau(y - q) = \max\{\tau(y - q),\ (\tau - 1)(y - q)\}$; fit $\hat q_\text{lo}$ and $\hat q_\text{hi}$ at $\tau = \alpha/2$ and $1 - \alpha/2$ on the training part.

**Claim.** The CQR set of the table has coverage at least $1 - \alpha$ under S1 and S2.

*Derivation.* $y \in [\hat q_\text{lo}(x) - \hat q,\ \hat q_\text{hi}(x) + \hat q]$ if and only if $\hat q_\text{lo}(x) - y \le \hat q$ and $y - \hat q_\text{hi}(x) \le \hat q$, that is $s(x, y) \le \hat q$. Result 2 applies to this score. $\qquad\blacksquare$

$\hat q$ is negative when the raw band is too wide. The correction is a constant; the adaptivity is the quantile regressors'. A variant calibrates the two bounds separately, each with the rank $\lceil (n+1)(1 - \alpha/2) \rceil$; each bound then fails with probability at most $\alpha/2$ and the union bound gives $1 - \alpha$.

**Classification.** The score $1 - \hat\pi_y(x)$ (LAC) yields the sets $\{j : \hat\pi_j(x) \ge 1 - \hat q\}$: the smallest on average if the probabilities are the true ones, with the misses concentrated on ambiguous inputs. Adaptive prediction sets (APS) order the labels by decreasing $\hat\pi$ and take $s(x, y) = \sum_{j \text{ before } y} \hat\pi_j(x) + U\,\hat\pi_y(x)$ with $U$ uniform on $(0, 1)$. If $\hat\pi$ were the true conditional probabilities, this score would be uniform on $(0, 1)$ given $x$, being the randomised probability integral transform of a discrete variable: the label ranked $j$-th, with mass $\pi_{(j)}$, spreads uniformly over an interval of length $\pi_{(j)}$, and these intervals tile $(0, 1)$. The score is then an exact pivot, $\hat q \to 1 - \alpha$, and the coverage is $1 - \alpha$ at every $x$. On inputs where the top probability exceeds $\hat q$ the set is empty with probability $1 - \hat q/\hat\pi_\text{top}$: exact coverage on easy inputs is bought with empty sets.

## 9. Worked example

Nine calibration residuals of a fluorescence prediction, in the units of $F$: 0.05, 0.31, 0.12, 0.22, 0.08, 0.45, 0.17, 0.27, 0.10.

1. $\alpha = 0.1$: $k = \lceil 10 \times 0.9 \rceil = 9$, so $\hat q = 0.45$, the largest. The interval is $\hat\mu(x) \pm 0.45$ and its coverage is exactly $9/10$.
2. $\alpha = 0.2$: $k = 8$, $\hat q = 0.31$, coverage exactly 0.80. With eight residuals and $\alpha = 0.1$, $k = 9 > 8$ and the interval is the whole line.
3. The coverage of the intervals from these nine points is one draw from $\text{Beta}(9, 1)$: mean 0.90, standard deviation 0.090. It is below 0.80 with probability $0.8^9 = 0.134$.
4. With 1000 calibration points the draw is from $\text{Beta}(901, 100)$: $0.9001 \pm 0.0095$. Measured on 2000 test points it scatters by 0.0116; an observed 0.885 is 1.3 standard deviations low.
5. Budget as score, default scene, 16 pixels, exposure 1.5 ms (225 DN per unit radiance): $u(L_\text{in}) = 0.0934$, $u(L_\text{out}) = 0.1465$, $u_F = \sqrt{0.0934^2 + 0.16 \times 0.1465^2}/0.6 = 0.184$. A band depth that scatters by 0.15 % adds $254.6 \times 0.0006 = 0.153$, which the budget does not contain; the two together are 0.239, a factor 1.30 above the budget.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| S1, exchangeability of calibration and test | No guarantee. A test score 1.5 times larger takes 90 % to about 82 % (lab). Shift and dependence: Weeks 2.12 and 2.13 |
| S2, score fixed before calibration | Calibrating on training residuals under-covers, the more the more flexible the model |
| S3, no ties | Lower bound holds; coverage may exceed $1 - \alpha + 1/(n+1)$ |
| $n + 1 \ge 1/\alpha$ | The set is everything |
| B1, independent scores | The marginal guarantee holds, and so does the beta-binomial count on $m$ exchangeable test points. The coverage is one number $G(\hat q)$ only given what the points share |
| Outcomes are the truth | Sets cover the reference value, with its errors (Week 2.14) |

## 11. Common misconceptions

1. *"The interval contains the true value with probability 90 % for this pixel."* On average over pixels and calibration sets. For this pixel the coverage may be 99.99 % or 80 %.
2. *"Conformal prediction needs a good model."* Validity needs none. The model decides the width, and the score decides how the width is distributed over $x$.
3. *"My calibration gave exactly 90 %."* It gave one draw from $\text{Beta}(k, n + 1 - k)$.
4. *"Distribution-free means assumption-free."* Exchangeability is an assumption about how the data were collected, and it is the one that fails between flights.
5. *"The data must be independent."* Exchangeable. A random split of a finite set is exchangeable by construction; whether that is the split that matters is another question.
6. *"Same coverage, same quality."* Coverage is fixed by construction and cannot rank methods. Width, the interval score of Week 1.11 and coverage within strata can.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Quantile lemma | $P(S_{n+1} \le S_{(k)}) \ge k/(n+1)$, equality without ties | exchangeable scores |
| Split conformal | $1 - \alpha \le$ coverage $< 1 - \alpha + 1/(n+1)$, $k = \lceil (n+1)(1-\alpha) \rceil$ | S1, S2; S3 for the upper bound |
| Conditional on calibration | coverage $\sim \text{Beta}(k, n + 1 - k)$, sd $\approx \sqrt{\alpha(1-\alpha)/(n+2)}$ | independent scores, continuous $G$ |
| Test coverage on $m$ points | beta-binomial count; variance $\approx \alpha(1-\alpha)(1/m + 1/(n+2))$ | $n + m$ exchangeable, distinct scores |
| Full conformal | same coverage, one fit per candidate | exchangeable data, symmetric algorithm |
| CQR | $[\hat q_\text{lo} - \hat q,\ \hat q_\text{hi} + \hat q]$ covers $\ge 1 - \alpha$ | S1, S2 |
| APS with true probabilities | score uniform given $x$; coverage $1 - \alpha$ at every $x$ | true $\pi$, randomisation |

- Lemma, split and full conformal, exchangeability: Angelopoulos, Barber & Bates, *Theoretical Foundations of Conformal Prediction* (arXiv:2411.11824), chapters 1–3; Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005). The upper bound: Lei, G'Sell, Rinaldo, Tibshirani & Wasserman, Journal of the American Statistical Association 113 (2018).
- The Beta distribution of the coverage and how to evaluate a conformal procedure: Angelopoulos & Bates (arXiv:2107.07511); Vovk, "Conditional validity of inductive conformal predictors" (2012). Tolerance intervals: Wilks, Annals of Mathematical Statistics 12 (1941).
- CQR: Romano, Patterson & Candès (arXiv:1905.03222). APS: Romano, Sesia & Candès, "Classification with valid and adaptive coverage" (NeurIPS 2020). LAC: Sadinle, Lei & Wasserman, Journal of the American Statistical Association 114 (2019).
- Numbers of this week: `tests/test_solutions.py` in this folder.
