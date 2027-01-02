# Solutions — Week 2.13

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Three statements have to be kept apart. For a *random pixel of the same field*, drawn like the 20 000, pooling is already exact: sampling from a finite set is exchangeable whatever its spatial structure, and blocking only widens the interval. For a *part of the same field without reference values*, a stretch as large as a block, blocking is the improvement: the blocks show how much the structured error varies from place to place, which pooling counts as if it were 20 000 independent observations. The guarantee is approximate, since neighbouring blocks are dependent and the new part may border on the calibrated ones. For *another field or the next flight* it is no help. The errors common to the flight (calibration, illumination, atmosphere) are the same in all 100 blocks and do not appear in their variation. There is one unit of the kind that will be new, and $K = 1$.

**Section 4.** In step 3. Steps 1 and 2 use the bound and the definition and give $\hat\lambda \ge \hat\lambda'$, and for a loss that rises again this does not imply $L_{n+1}(\hat\lambda) \le L_{n+1}(\hat\lambda')$: the more cautious-looking setting may be the worse one. The remedy is the monotone envelope $\tilde L_i(\lambda) = \sup_{\lambda' \ge \lambda}L_i(\lambda')$, the worst loss at this or any larger setting. It is non-increasing, bounded by the same $B$, and computed for each case separately, so exchangeability is kept. On a finite grid C3 is automatic, and C5 is unchanged because the two losses agree at $\lambda_\text{max}$. The theorem gives $\mathbb E[\tilde L_{n+1}(\hat\lambda)] \le \alpha$, and $L \le \tilde L$. The cost is conservatism: the envelope is large wherever any larger setting is bad for that case.

---

## P1

(a) (sum $+ 1)/20 \le 0.1$, that is sum $\le 1.0$: $\hat\lambda = 0.6$.

(b) Sum $\le 1.9$: $\lambda = 0.5$. Its mean loss is 0.089 on these tiles and it was selected for that.

(c) Sum $\le 20 \times 0.05 - 1 = 0$: $\hat\lambda = 1$, everything is flagged. $B/(n+1) \le 0.05$ needs $n \ge 19$. With exactly 19 tiles the observed loss must be zero on every tile.

## P2

(a) $\hat\lambda = \inf\{\lambda : (n\hat R_n(\lambda) + B)/(n+1) \le \alpha\}$, or $\lambda_\text{max}$ if there is none. Conditions: C1 the $n + 1$ loss functions are exchangeable; C2 non-increasing; C3 right-continuous on a closed bounded $\Lambda$; C4 bounded, $0 \le L_i \le B$; C5 $L_i(\lambda_\text{max}) \le \alpha$.

Let $\hat R_{n+1} = \frac{1}{n+1}\sum_{i \le n+1}L_i$ and $\hat\lambda' = \inf\{\lambda : \hat R_{n+1}(\lambda) \le \alpha\}$.

1. The set is not empty (C5) and contains its infimum (C3), so $\hat R_{n+1}(\hat\lambda') \le \alpha$.
2. $\hat R_{n+1}(\lambda) \le (n\hat R_n(\lambda) + B)/(n+1)$ for every $\lambda$ (C4). Whatever the rule accepts, the oracle accepts, so $\hat\lambda' \le \hat\lambda$; this is trivial if $\hat\lambda = \lambda_\text{max}$.
3. $L_{n+1}(\hat\lambda) \le L_{n+1}(\hat\lambda')$ (C2).
4. $\hat\lambda'$ does not change when the cases are permuted, and the joint distribution does not either (C1), so $\mathbb E[L_i(\hat\lambda')]$ does not depend on $i$. Averaging over $i$: $\mathbb E[L_{n+1}(\hat\lambda')] = \mathbb E[\hat R_{n+1}(\hat\lambda')] \le \alpha$.

Together, $\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$.

(b) C5 and C3 in step 1, C4 in step 2, C2 in step 3, C1 in step 4.

(c) $n\hat R_n(\lambda) = \#\{i: S_i > \lambda\} = n - \#\{S_i \le \lambda\}$. The condition becomes $n + 1 - \#\{S_i \le \lambda\} \le \alpha(n+1)$, that is $\#\{S_i \le \lambda\} \ge (1-\alpha)(n+1)$. A count is an integer, so it must be at least $k$, and the smallest $\lambda$ with at least $k$ scores at or below it is $S_{(k)}$. The loss of the test case is the indicator of a miss, and the theorem is the coverage statement of Week 2.11.

## P3

(a) $k = \lceil 13 \times 0.9 \rceil = 12$: the largest of the twelve. Coverage exactly $12/13 = 0.923$ (without ties).

(b) $0.9 \times 13 \times 400 = 4680$: the 4680th smallest. Pooling takes $\lceil 4801 \times 0.9 \rceil = 4321$.

(c) $K + 1 \ge 1/\alpha$: 9 plots at 90 %, 19 at 95 %.

(d) Plots of a fourth flight are not exchangeable with the twelve. The flights are, if they were flown under comparable conditions: $K = 3$, and $4 < 10$, so the only valid interval is the whole line. Nine flights are needed. With fewer one needs a model, for example a normal distribution for the flight effect with its variance estimated from three flights, and then the answer depends on that model.

## P4

(a) $p = 0.018,\ 0.027,\ 0.077,\ 0.141,\ 0.368$. Bonferroni: $p \le 0.02$ certifies only $\lambda = 1$. Fixed sequence: $1$, $0.9$, $0.8$ pass at 0.1, $0.7$ fails; the last certified setting is 0.8.

(b) Let $\lambda_\ast$ be the first unacceptable setting in the order. If there is none, nothing can go wrong. Any unacceptable setting is $\lambda_\ast$ or comes after it, and the procedure reaches what comes after only by passing $\lambda_\ast$. So the error event is contained in $\{p_{\lambda_\ast} \le \delta\}$, which has probability at most $\delta$. The argument uses that $\lambda_\ast$ is a fixed setting. If the order were chosen after looking at these p-values, $\lambda_\ast$ would be random, its p-value selected to be small, and the last inequality would fail.

(c) $(200 \times 0.05 + 1)/201 = 0.055 \le 0.1$: it accepts 0.6, the least cautious of the five. Risk control promises a loss of at most 0.1 on average over calibration sets and test tiles. Learn-then-test promises that, with probability at least 0.9 over the calibration set, the setting it returned has a risk of at most 0.1.

(d) $e^{-2n \times 0.01} \le 0.1$ gives $n \ge 115.1$, so 116.

## P5

(a) At 1.4: one below, two equal: $Q = (1 + 3\tau)/6$. At 1.5: three below, none equal: $(3 + \tau)/6$.

(b) Uniform on $(1/6, 4/6)$. The multiset with the new residual is $\{-0.2, -0.1, -0.1, -0.1, 0.1, 0.3\}$. The new one is equally likely to be any of the six: it is $-0.2$ with probability 1/6 and $Q$ falls in $(0, 1/6)$; $-0.1$ with probability 3/6 and $Q$ in $(1/6, 4/6)$; $0.1$ and $0.3$ with probability 1/6 each and $Q$ in $(4/6, 5/6)$ and $(5/6, 1)$. Each interval is as long as its probability, so $Q$ is uniform.

(c) $Q(2.5, \tau) = (5 + \tau)/6$: the distribution gives the event between 0 and $1/6$. Five residuals cannot say more. A smaller number comes from a distributional assumption.

## P6

(a) The two means are independent: $\mathbb V = \sigma_f^2/N + (\sigma_y^2 + \sigma_f^2 - 2c)/n$. It is below $\sigma_y^2/n$ if and only if $\sigma_f^2(1/N + 1/n) < 2c/n$, that is $c/\sigma_f^2 > \tfrac12(1 + n/N)$.

(b) $c = 0.16$. Labelled: $0.40/5 = 0.080$. $\mathbb V[Y - f] = 0.16 + 0.25 - 0.32 = 0.09$; $\sqrt{0.0001 + 0.0036} = 0.061$. Slope $0.64 > 0.505$. $\omega^\ast = 0.64/1.01 = 0.634$; $0.080\sqrt{1 - 0.64/1.01} = 0.048$.

(c) $c = 0.10$, slope $0.40 < 0.505$: $\mathbb V[Y - f] = 0.21$ and $\sqrt{0.0001 + 0.0084} = 0.092$, worse than 0.080. With $\omega^\ast = 0.396$: $0.080\sqrt{1 - 0.25/1.01} = 0.069$. A map with too much contrast for its correlation must be shrunk before it is used. Estimating $\omega$ does this.

(d) None of the standard errors. The estimate is still a number, but the 25 differences $Y - f$ share the local error of the map, their scatter does not contain it, and the design gives no way to estimate it. The formula needs independent or randomly placed plots; for one corner, only a covariance model of the map error can supply a variance.

---

## C1

Strip of five: pairs at $h = 1, 2, 3, 4$ with multiplicities 4, 3, 2, 1, mean of $e^{-h/5}$ over the ten pairs 0.683. Two different plots of a strip have correlation $0.04 \times 0.683/0.05 = 0.547$. Design effect $1 + 4 \times 0.547 = 3.19$; effective number $30/3.19 = 9.4$. Standard error $\sqrt{0.05 \times 3.19/30} = 0.073$, against $0.041$: short by a factor 1.79. (Weeks 2.2 and 2.14. The lab's 0.069 for the strips is slightly smaller, because its target is the mean of the same finite field, which shares part of the errors.)

## C2

$P(\text{Bin}(100, 0.15) \le 9) = 0.055$. At least one of fifty: $1 - (1 - 0.055)^{50} = 0.94$. Bonferroni at the boundary of "acceptable": a version with an error rate above 10 % passes a threshold $c$ with probability at most $P(\text{Bin}(100, 0.1) \le c)$, which must be at most $0.1/50 = 0.002$. $c = 2$ gives 0.0019 and $c = 3$ gives 0.0078, so at most 2 errors. This is learn-then-test with the exact binomial p-value, and the union bound does not need the independence of the versions. (Weeks 1.2 and 1.4.)

## C3

For A, $Y$ has the forecast distribution, so its PIT is uniform. For B, the PIT is uniform given every $x$, hence also overall. Expected CRPS of a correct normal forecast: $\sigma/\sqrt\pi$, that is 0.395 for A and 0.113 for B. Both are calibrated; B is sharper, and the proper score sees it. A conformal predictive distribution has a uniform PIT by construction, whether it is built on a model like B or on a constant like A. The guarantee says nothing about which one you have. (Week 1.11.)
