# Week 5.4 — Active perception and informative path planning

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf f$ the unknown field, a vector of plot means with prior $\mathcal N(0, K)$; $x_t$ the $t$-th look (position and altitude) and $\mathbf g_t$ its footprint weights; $y_t$ its reading, $\sigma^2(x)$ its noise variance; $\mathcal D_t$ looks and readings up to $t$; $\pi$ a **policy**, a rule $x_{t+1} = \pi(\mathcal D_t)$; $\Sigma(\mathcal X)$ posterior covariance after the looks $\mathcal X$; $m_i$, $v_i$ posterior mean and variance of plot $i$; $h$ threshold; $a_i = (m_i - h)/\sqrt{v_i}$; $\rho$ correlation of $f_i$ with its next posterior mean; $e(a, \rho)$ expected labelling error; $g$ a set function; $z$ altitude; $T$ flight time; $\phi$, $\Phi$ standard normal density and distribution function. Information is in nats.

Field, camera and vehicle of this week are **assumed teaching models**. No flight data were used.

## 1. The problem

Week 3.13 chose observations from a list. A UAV chooses a *path*: looks are connected, moving costs time, and altitude trades noise against footprint. Two questions come before any planner. Does the plan need the data, or can it be computed on the ground? And what is a greedy planner worth? The first has an exact answer that depends on the objective. The second has a well-known guarantee that stops holding when travel is paid for. The lab then asks the question that matters in the field: does a planner beat the pattern you already fly, in the same number of minutes?

## 2. Result 1: when the plan does not need the data

**Assumptions.** **D1** $\mathbf f \sim \mathcal N(0, K)$ with $K$ known and invertible. **D2** $y_t = \mathbf g_t^\top\mathbf f + \varepsilon_t$ with $\varepsilon_t \sim \mathcal N(0, \sigma^2(x_t))$, independent of each other and of $\mathbf f$. Footprint $\mathbf g_t$ and noise $\sigma^2(x_t)$ are known functions of the look. **D3** Which sequences of looks are feasible is known before take-off. **D4** The loss is $\varphi(\Sigma)$, a function of the final posterior covariance: its trace, its largest element, its determinant.

**Claim.** (a) For any policy, the posterior after $n$ looks is normal with precision matrix
$$\Sigma^{-1} = K^{-1} + \sum_{t=1}^n\frac{\mathbf g_t\mathbf g_t^\top}{\sigma^2(x_t)},$$
which does not contain the readings. (b) No policy has a smaller expected loss than the best plan fixed in advance.

*Derivation.* (a) Let the next look depend on the past through $\mathcal D_t$ only, possibly at random: $x_{t+1} \sim \pi(\cdot \mid \mathcal D_t)$. The joint density of field, looks and readings is
$$p(\mathbf f)\prod_t\pi(x_t \mid \mathcal D_{t-1})\prod_tp(y_t \mid x_t, \mathbf f) .$$
Given $\mathcal D_n$, the factors $\pi$ do not contain $\mathbf f$ and are constants. The logarithm of the rest is, up to terms without $\mathbf f$,
$$-\tfrac12\mathbf f^\top K^{-1}\mathbf f - \sum_t\frac{(y_t - \mathbf g_t^\top\mathbf f)^2}{2\sigma^2(x_t)} = -\tfrac12\mathbf f^\top\Big[K^{-1} + \sum_t\frac{\mathbf g_t\mathbf g_t^\top}{\sigma^2(x_t)}\Big]\mathbf f + \mathbf f^\top\sum_t\frac{\mathbf g_ty_t}{\sigma^2(x_t)} + \dots$$
By D2 the normalising factor $\sigma^{-1}(x_t)$ of each likelihood does not contain $\mathbf f$ either. A density whose logarithm is quadratic in $\mathbf f$ is normal, and its precision is the bracket. The readings enter the linear term only, hence the mean only. With $G$ the matrix of rows $\mathbf g_t^\top$ and $R = \mathrm{diag}(\sigma^2(x_t))$, the matrix identity of Week 2.1 turns this into $\Sigma = K - KG^\top(GKG^\top + R)^{-1}GK$, the GP formula.

(b) By (a), a run of the policy that made the looks $\mathcal X$ ends with the loss $\varphi(\Sigma(\mathcal X))$. By D3 every such $\mathcal X$ could have been fixed in advance, so $\varphi(\Sigma(\mathcal X)) \ge \min_{\mathcal X'}\varphi(\Sigma(\mathcal X'))$ over the feasible plans. This holds for every run, hence for the average over runs, and the plan that attains the minimum needs no readings. (The minimum exists because the looks are taken from a finite list.) $\qquad\blacksquare$

**What it means.**

- The expected squared error of the map is $\operatorname{tr}\Sigma$, so a planner for squared error can be run the night before. In the lab a variance planner that *receives* the readings flies the same path over five different fields.
- **Altitude-dependent noise does not change this.** The altitude is chosen, so its noise is known in advance: D2 allows any known $\sigma^2(x)$, and $K$ need not be stationary. The scope line of the README lists altitude-dependent noise among the conditions for adapting. Read it as: altitude makes *planning* worthwhile, since uniform coverage at one height is no longer obviously best. By itself it gives *adapting* nothing.
- The result is about the best plans. A greedy policy can be worse than a good fixed plan, and for a variance objective no amount of data repairs that.

**What does make adapting worthwhile.** For any loss, the best policy is at least as good as the best fixed plan, because a fixed plan is a policy that ignores its input. It can be strictly better only if an assumption fails:

| Departure | Which step fails | Consequence |
|---|---|---|
| Noise depends on the value, $\sigma^2(x, f)$: shot noise, counts, saturation | The likelihood is not the exponential of a quadratic in $\mathbf f$ with a fixed coefficient | The remaining variance depends on what was read; look again where the noise proved large (problem P3, exact) |
| Hyperparameters $\theta$ are learned | $K$ and $\sigma^2$ in the bracket are unknown | $\mathbb V[f_i \mid \mathcal D] = \mathbb E_\theta[v_i(\theta)] + \mathbb V_\theta[m_i(\theta)]$ over $p(\theta \mid \mathcal D)$: both terms contain the readings |
| The loss depends on the mean: level set, maximum, a decision with a threshold | D4 | Look where the decision is still open (section 3) |
| The feasible set depends on what is met: wind, obstacles, a cloud | D3 | Replanning, even for a variance objective |

The second line is the law of total variance. In the lab the same thirty looks leave a mean variance of 0.53 if the length-scale is known to be 15 m and 0.12 if it is 60 m. When it has to be learned, the data sets spread over the whole range between the two.

Each departure *allows* a gain. Its size has to be computed or measured.

> **Why?** After three legs the map shows a hot spot nobody expected. The variance planner flies on as if nothing had happened. Is that a defect of the planner, of the objective, or of the model?

## 3. Result 2: what a look is worth for a stress map

A plot is stressed if $f_i > h$, and the product is the label. With the posterior $\mathcal N(m_i, v_i)$ the more probable label is wrong with probability $\Phi(-\lvert a_i\rvert)$.

**Assumptions.** D1, D2 with fixed hyperparameters. **L1** The loss is the number of wrong labels, both kinds of error costing the same. Let a planned set of looks reduce $v$ to $v'$, and put $\rho^2 = 1 - v'/v$ with $0 \le \rho < 1$.

**Claim.** Before the looks are made, the expected error of the best label after them is
$$e(a, \rho) = \mathbb E_{u \sim \mathcal N(0, 1)}\,\Phi\Big(-\frac{\lvert a + \rho u\rvert}{\sqrt{1 - \rho^2}}\Big), \qquad e(0, \rho) = \frac{\arccos\rho}\pi .$$

*Derivation.* By the law of total variance $v = \mathbb V[m'] + v'$, so the future mean has variance $v - v' = \rho^2v$. It is normal, being linear in the readings, and has mean $m$. Write $m' = m + \rho\sqrt v\,u$. Then
$$a' = \frac{m' - h}{\sqrt{v'}} = \frac{a\sqrt v + \rho\sqrt v\,u}{\sqrt{v(1 - \rho^2)}} = \frac{a + \rho u}{\sqrt{1 - \rho^2}},$$
and the error given $u$ is $\Phi(-\lvert a'\rvert)$. Average over $u$. For $a = 0$ the label is wrong when $f - h$ and $m' - h$ have opposite signs. They are jointly normal with mean zero and correlation $\mathrm{Cov}(f, m')/\sqrt{v\,\rho^2v} = \rho$, because $\mathrm{Cov}(f, m') = \mathbb V[m']$. Write them, scaled to unit variance, as $U$ and $\rho U + \sqrt{1 - \rho^2}\,V$ with $U, V$ independent standard normal. The sign changes of the two lie on two lines through the origin at the angle $\arccos\rho$. The signs differ in two opposite sectors of that angle, and $(U, V)$ has a uniform direction: $2\arccos\rho/2\pi$. $\qquad\blacksquare$

**Reading it.**

- The gain $\Phi(-\lvert a\rvert) - e(a, \rho)$ contains $a$, hence the readings so far: a value-dependent objective. Summed over the plots of a footprint, it is the planner's score.
- It is the value of information of Week 1.12 for the decision "label this plot", so it is never negative.
- A variance planner would look at two equally uncertain plots alike. This one prefers the plot with its mean near $h$.
- **There need not be diminishing returns.** With $\sigma = \sqrt v$, one look at a plot with $a = 2$ is worth 0.0005 and the second adds 0.0018. At $a = 0$: 0.250 and 0.054. One weak look seldom overturns a confident label, several may. This matters in section 4.

## 4. Result 3: greedy selection under a cardinality constraint

**Assumptions.** **S1** The readings are independent given $\mathbf f$. **S2** $g(A) = I(\mathbf y_A; \mathbf f)$ for a set $A$ of looks, with finite entropies. **S3** Every look costs the same and $k$ are allowed.

**Claim.** (a) $g$ is normalised ($g(\emptyset) = 0$), monotone and **submodular**: for $A \subseteq B$ and $j \notin B$, $g(A \cup j) - g(A) \ge g(B \cup j) - g(B)$. (b) For *any* set function with these three properties, $l$ greedy picks reach
$$g(A_l) \ge \Big[1 - \Big(1 - \frac1k\Big)^l\Big]g(O) \ge \big(1 - e^{-l/k}\big)\,g(O), \qquad O = \text{best set of size } k,$$
and for $l = k$ at least $1 - 1/e = 0.632$ of the best.

*Derivation.* (a) $g(\emptyset) = 0$ since nothing is read. By the chain rule the increment is
$$g(A \cup j) - g(A) = I(y_j; \mathbf f \mid \mathbf y_A) = H[y_j \mid \mathbf y_A] - H[y_j \mid \mathbf f, \mathbf y_A] .$$
It is a mutual information, so it is not negative: monotone. By S1, $H[y_j \mid \mathbf f, \mathbf y_A] = H[y_j \mid \mathbf f]$, the same for $A$ and $B$. Conditioning on more readings does not increase an entropy on average, so $H[y_j \mid \mathbf y_A] \ge H[y_j \mid \mathbf y_B]$. Subtract.

(b) Let $A_i$ be the greedy set after $i$ picks and $O = \{o_1, \dots, o_k\}$. Then
$$g(O) \le g(A_i \cup O) = g(A_i) + \sum_{r=1}^k\big[g(A_i \cup \{o_1, \dots, o_r\}) - g(A_i \cup \{o_1, \dots, o_{r-1}\})\big] \le g(A_i) + \sum_{r=1}^k\big[g(A_i \cup o_r) - g(A_i)\big] .$$
The first step is monotonicity, the second adds the elements of $O$ one at a time, the third is submodularity applied to each. Greedy took the candidate with the largest increment, and **every $o_r$ was available to it**, so each bracket is at most $g(A_{i+1}) - g(A_i)$:
$$g(O) - g(A_i) \le k\,\big[g(A_{i+1}) - g(A_i)\big] .$$
With the gap $\delta_i = g(O) - g(A_i)$ this reads $\delta_i \le k(\delta_i - \delta_{i+1})$, or $\delta_{i+1} \le (1 - \tfrac1k)\,\delta_i$. Since $\delta_0 = g(O)$, $\delta_l \le (1 - \tfrac1k)^lg(O) \le e^{-l/k}g(O)$, using $1 - x \le e^{-x}$. $\qquad\blacksquare$

- An image that reads several plots is one look with a vector reading. The proof does not change, provided the noise is independent *between images*.
- **S1 fails for a shared error.** If all images of a flight share an unknown calibration offset $b$, the readings are not independent given $\mathbf f$, and $I(\mathbf y_A; \mathbf f)$ need not be submodular (the example of Week 3.13 with a shared reflectance). $I(\mathbf y_A; \mathbf f, b)$ is submodular, but it also pays for learning $b$.
- **Other objectives.** Krause, Singh and Guestrin place sensors by the information between the chosen and the *unchosen* locations. That function is submodular but not monotone in general, and their guarantee needs an extra condition. The variance of one summary of the field and the expected labelling error need not be submodular. In the lab, 1000 random draws of four looks (two in $A$, one added to form $B$, one as $j$) violate the inequality 0 times for the information, 74 times for the variance of the field mean and 879 times for the labelling error at the prior, where every plot has $\lvert a\rvert = 0.8$.
- The bound is a worst case over all such functions. Choosing 4 of 12 looks, greedy found the best set in 99 of 100 random problems, where the guarantee is 0.684.

## 5. What fails under a travel budget

The proof used equal cost in one place, the sentence in bold. With a budget of time, an element of $O$ may be out of reach of what greedy has left, and its increment need not be bounded by that of the element greedy took. Nothing replaces the step. Two examples with independent gains, which are submodular, and a budget of 10 s:

- **Largest gain first.** One remote look is worth 1.01 and costs 10 s; ten near ones are worth 1 each and cost 1 s. Greedy takes the remote look and ends with 1.01 of 10. With $n$ near looks at $10/n$ s the ratio is $1.01/n$: no constant bound exists.
- **Largest gain per second first.** A near look is worth 0.02 and costs 0.01 s, a rate of 2. A remote one is worth 10 and costs 10 s, a rate of 1. Greedy takes the near look, the remote one no longer fits, and it ends with 0.02 of 10.

**If each look has its own fixed cost**, and costs add, a constant factor can be recovered: run the rule "gain per cost" and compare its result with the best single look (Khuller, Moss and Naor for coverage).

**On a path** even that premise fails. The cost of a set of looks is the length of a route through it. It depends on the order and on the vehicle's state; a look changes the price of all later ones; and looks along a leg cost nothing extra. This is an orienteering problem with a submodular reward. Chekuri and Pál give an algorithm with a logarithmic, not a constant, factor. Greedy path planners are heuristics. In the lab's problems with eight sites and 40 s, the largest-gain rule collects 77 % of the best route on average and falls below $1 - 1/e$ in 18 of 100; gain per second collects 89 % and falls below once.

What remains useful: the analysis says what to check. Compare the greedy plan with a pattern under the same objective and fly the better one.

> **Why?** For the lab's field, the tuned lawnmower has a smaller expected error than the greedy plan, and this is known before take-off. Why is that no contradiction to Result 3, and what is the cheapest way to make sure a planner is never worse than your pattern in expectation?

## 6. Altitude: what one image buys

An image at altitude $z$ covers $n_z \propto z^2$ plots, and a plot receives a number of pixels proportional to $1/z^2$. If pixel noise is all there is, $\sigma^2(z) = c^2z^2$, and the total precision of one image, $n_z/\sigma^2(z)$, **does not depend on altitude**. A higher image spreads the same precision over more plots. For independent plots of equal variance the higher image then removes more variance, because precision on one plot has diminishing returns.

What brings the vehicle down is noise that grows faster: the path between canopy and sensor, which for a band inside the O2-A feature is no small matter (Week 1.8). The lab assumes $\sigma^2(z) = (0.3\,z/10)^2 + (0.1\,(z/10)^2)^2$ with $z$ in metres:

| Altitude | Plots | $\sigma$ of a reading | Total precision of one image |
|---|---|---|---|
| 10 m | 1 | 0.32 | 10 |
| 20 m | 4 | 0.72 | 7.7 |
| 40 m | 16 | 2.00 | 4 |

The best lawnmower follows: two lines at 40 m for 90 s, four lines at 20 m for 150 s, seven lines at 10 m for 240 s. This table is a planning input to be measured on your own camera. It contains no shared errors, which no altitude and no path average away (Week 1.5).

## 7. What the lab found

A field of 120 m with patches of 30 m, 21 % stressed; 240 s including climbs, stops and turns (the return flight is counted for neither); 160 fields; share of plots with the wrong label; differences paired by field.

| Flight | Error | Minus lawnmower, 95 % interval | Holm $p$ (family of 3) |
|---|---|---|---|
| Lawnmower, tuned before take-off | 5.64 % | | |
| Greedy for variance, fixed plan | 5.86 % | $+0.22\ [-0.11, +0.56]$ | 0.39 |
| Greedy for stress area, fixed plan | 5.66 % | $+0.02\ [-0.32, +0.36]$ | 0.90 |
| Greedy for stress area, **adaptive** | 5.02 % | $-0.62\ [-0.97, -0.28]$ | 0.0015 |

- **The lawnmower is hard to beat.** The fixed greedy plans do not beat it; their expected error computed before take-off is 6.25 % against 5.86 %. The adaptive planner removes about a tenth of the error, and on 28 % of the fields it was worse.
- The gain comes from adapting: $-0.64\ [-0.94, -0.34]$ against the fixed plan with the same objective.
- **Where it grows** (eight secondary cases, 60 fields each, one Holm family): resolved for a flight too short to cover the field (90 s, $-2.06$), for 400 s ($-0.98$) and for rare stress ($-0.66$). Not resolved for 150 s, for smaller or larger patches, or for either wrong model; all estimates were negative.
- **A wrong model deceives the planner about itself.** With patches of 15 m believed to be 30 m, the adaptive maps state an error of 4.87 % and have 9.31 %; the lawnmower's state 6.14 % and have 10.12 %.
- **What is fixed in this conclusion:** the kernel family, one vehicle, one camera model, one start corner, one-step greedy planning. A planner that looks several legs ahead might do better and was not tested.

## 8. Worked example: three looks for two plots

Two independent plots, $f_i \sim \mathcal N(0, 1)$, threshold $0$, noise $\sigma = 1$. Three looks are available.

1. One look at a plot: $v' = \tfrac12$, $\rho^2 = \tfrac12$, error $\arccos(0.707)/\pi = 0.250$. Two looks: $v' = \tfrac13$, $\rho^2 = \tfrac23$, error $0.196$.
2. **Fixed plan.** Two looks at one plot and one at the other: $0.196 + 0.250 = 0.446$ wrong labels expected. Three at one plot would leave the other at 0.5.
3. **Adaptive.** After one look each, $v = \tfrac12$ and the posterior means have variance $\tfrac12$, so $a_1, a_2$ are independent and standard normal. A third look has $\rho^2 = 1 - \tfrac13/\tfrac12 = \tfrac13$. Its gain is 0.196 at $a = 0$, 0.009 at $\lvert a\rvert = 1$ and practically zero at 2. Give it to the plot with the smaller $\lvert a\rvert$: the expected gain is 0.085 instead of 0.054, and the expected error is $0.500 - 0.085 = 0.415$.
4. **Variance objective.** After the same three looks the variances are $\tfrac13$ and $\tfrac12$ whichever plot received the third one. Adapting changes which, not how much.

Seeing the data made the third look worth 57 % more. Of the whole task it saved 7 % of the error. Gains from adapting are large per look and modest per map when most looks would have been made anyway.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| D1, D2 known $K$ and $\sigma^2$ | The stated error is wrong, and the planner follows it; learn the hyperparameters in flight and keep some looks for that |
| D2, independent noise | A shared offset: more looks seem to help and do not. Add the offset to the state, or fly over a reference |
| L1, equal costs of the two errors | Move the threshold on the probability (Week 1.12); the gain formula changes |
| $h$ known | If $h$ is set after the flight, the adaptive flight has sharpened the wrong contour. Cover the field instead |
| S1, S3 | No greedy guarantee (section 5) |
| The map is the only product | Readings of an adaptive flight are not a sample of the field (Week 3.13, section 8); the mean index of the plots as read is 0.31 above that of the field in the lab, the posterior mean of the field average is unbiased |

## 10. Common misconceptions

1. *"Adaptive is better than fixed."* For a Gaussian model with known hyperparameters and a variance objective, never better than the best fixed plan.
2. *"Noise that depends on altitude makes the problem adaptive."* It makes the plan three-dimensional. It is known before take-off.
3. *"Greedy is within 63 % of the optimum."* For a monotone submodular objective and looks of equal cost. A path has neither equal costs nor costs that add.
4. *"The planner's own map shows how well it did."* It shows what the model expected.
5. *"The planner beat a lawnmower."* At which altitude and spacing, tuned on what, and with turns on the clock?

## 11. Summary

| Result | Statement | Needs |
|---|---|---|
| Variance and readings | $\Sigma^{-1} = K^{-1} + \sum\mathbf g\mathbf g^\top/\sigma^2(x)$ for any policy; the best fixed plan is optimal | D1–D4 |
| Value of adapting | never negative for the best policy; can be positive if noise, kernel, objective or feasible set depend on values | |
| Labelling error after looks | $e(a, \rho) = \mathbb E\,\Phi(-\lvert a + \rho u\rvert/\sqrt{1 - \rho^2})$, $e(0, \rho) = \arccos(\rho)/\pi$ | D1, D2, L1 |
| Information is submodular | increments $H[y_j \mid \mathbf y_A] - H[y_j \mid \mathbf f]$ | S1, S2 |
| Greedy | $l$ picks reach $1 - e^{-l/k}$ of the best $k$ | normalised, monotone, submodular, equal cost |
| Travel budget | no constant factor for either greedy rule | |

## 12. Cross-checks

- Informative path planning for UAV terrain monitoring, with adaptive focus on regions of interest: Popović et al. (arXiv:1809.03870). The survey in the reading list, Popović, Ott, Rückin and Kochenderfer (arXiv:2404.06940), is about learning-based methods for the adaptive case.
- Sensor placement with Gaussian processes and submodularity: Krause, Singh & Guestrin, JMLR (2008). The greedy bound: Nemhauser, Wolsey & Fisher, Mathematical Programming 14 (1978).
- Level sets with a GP: Gotovos, Casati, Hitz & Krause, *Active learning for level set estimation* (IJCAI 2013). Budgets: Khuller, Moss & Naor, *The budgeted maximum coverage problem*, Information Processing Letters (1999); Chekuri & Pál, *A recursive greedy algorithm for walks in directed graphs* (FOCS 2005).
- Gaussian-process posterior: Week 2.1 and Rasmussen & Williams, chapter 2. BALD, the greedy bound for $l = k$ and selection bias: Week 3.13. Reporting rule: Week 4.13. Planning more than one step ahead under uncertainty is the subject of Week 5.5.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab results).
