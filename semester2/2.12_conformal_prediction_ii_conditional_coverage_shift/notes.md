# Week 2.12 — Conformal prediction II: conditional coverage, shift, online

Notation: [NOTATION.md](../../NOTATION.md) and Week 2.11. Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

From Week 2.11: $Z_i = (X_i, Y_i)$, $i \le n$, calibration points, $Z_{n+1}$ the test point; $S_i = s(Z_i)$ with a score $s$ fixed before calibration; $S_{(k)}$; $\alpha$; $\hat q$; $C(x)$. New: $P$ the distribution of a calibration point and $\tilde P$ that of the test point; $w = \mathrm d\tilde P/\mathrm dP$ their likelihood ratio; $p_i$ normalised weights; $\mathcal Q_{1-\alpha}(\mu)$ the smallest $q$ with $\mu((-\infty, q]) \ge 1 - \alpha$ for a distribution $\mu$ on the line; $\delta_s$ a unit mass at $s$; $d_\text{TV}(P, Q) = \sup_A |P(A) - Q(A)|$ the total variation distance; $\lambda$ length (Lebesgue measure); $e$ relative illumination. The $\alpha_t$ and $\gamma$ of section 8 are a level and a step size; $\delta$ without index is a relative error of the band depth.

## 1. The problem

Split conformal covers with probability $1 - \alpha$ on average over $x$, for a test point drawn like the calibration points. Both limits matter in the field. Averaging over $x$ allows the shaded patches to be covered at 77 % while the sunlit ones get 94 %. And the next flight is not drawn like the last one. This week asks what can be promised at a given $x$ (nothing useful without assumptions), within groups (the full guarantee), after a shift whose likelihood ratio is known (the full guarantee again, at a price), after a shift that is not of that kind (a bound on the loss), and on a stream whose truth is revealed step by step (a long-run statement that needs no probability at all).

## 2. Result 1: conditional coverage cannot be had for every distribution

Call a procedure $C$, built from $n$ labelled points, **conditionally valid** if $P\big(Y_{n+1} \in C(X_{n+1}) \mid X_{n+1} = x\big) \ge 1 - \alpha$ for $P_X$-almost every $x$, **for every distribution $P$** on $\mathcal X \times \mathbb R$, the $n + 1$ points being independent draws from $P$.

**Assumptions.** **I1** $C$ is conditionally valid in this sense. **I2** The labels range over the whole real line. **I3** The statement is about points $x$ that are not atoms: $P_X(\{x\}) = 0$.

**Claim.** For every $P$ and $P_X$-almost every $x$ that is not an atom,

$$P\big(\lambda(C(x)) = \infty\big) \ge 1 - \alpha,$$

the probability being over the $n$ labelled points: at least a fraction $1 - \alpha$ of all data sets return a set of infinite length at $x$.

*Derivation.* *Step 1: a distribution that cannot be told apart from $P$.* Let $B$ be a set of inputs with $P_X(B) = \varepsilon > 0$, and $A = [-m/2, m/2]$. Let $P'$ have the same inputs, the same conditional distribution of $Y$ for $x \notin B$, and $Y$ uniform on $A$ for $x \in B$. Unless one of the $n$ points falls in $B$, samples from $P$ and $P'$ can be taken equal, so the probabilities of any event about the $n$ points differ by at most $1 - (1 - \varepsilon)^n \le n\varepsilon$.

*Step 2: validity under $P'$.* $C$ must be valid under $P'$ too. For almost every $x \in B$ the label is uniform on $A$ and independent of the data, so $\mathbb E_{P'}\big[\lambda(C(x) \cap A)/m\big] \ge 1 - \alpha$. The quantity in brackets lies in $[0, 1]$ and depends on the $n$ points only; by Step 1, $\mathbb E_P\big[\lambda(C(x) \cap A)/m\big] \ge 1 - \alpha - n\varepsilon$.

*Step 3: shrink $B$, then widen $A$.* The non-atomic part of $P_X$ can be cut into countably many sets of probability at most $\varepsilon$, for every $\varepsilon > 0$. Doing so for a sequence $\varepsilon_j \to 0$ shows that for almost every non-atom $x$ the inequality holds with $n\varepsilon$ replaced by 0, for every integer $m$. Now let $m \to \infty$. If $\lambda(C(x)) < \infty$, then $\lambda(C(x) \cap A)/m \le \lambda(C(x))/m \to 0$; otherwise it is at most 1. By dominated convergence $1 - \alpha \le P\big(\lambda(C(x)) = \infty\big)$. $\qquad\blacksquare$

**Reading it.** The data contain no point exactly at $x$, and validity over *all* distributions forbids inferring anything from neighbours. $P'$ has the same inputs as $P$, so knowing $P_X$ does not help. Each condition marks a way out:

- atoms, or groups of positive probability: section 3;
- restricted labels: if $0 \le Y \le 5$ is known, sets are finite, but the same argument shows that they have expected length at least $(1 - \alpha) \times 5$;
- fewer distributions: smoothness in $x$, a noise model, a parametric family. Then the guarantee is conditional on the assumption. Approximate conditional coverage through a good score (Week 2.11, section 8) is of this kind.

> **Why?** The lab obtains 90 % coverage, with finite intervals, in each of three illumination groups, and a good noise model gives nearly 90 % at each single $e$. Why does neither contradict the claim?

## 3. Result 2: group-conditional (Mondrian) coverage

Let $K_i = g(Z_i) \in \{1, \dots, G\}$ assign each point to a group; $g$ is fixed before calibration, like the score. For a test point and a candidate $y$ in group $k$, compare the score with $\hat q_k$, the conformal quantile of the $n_k$ calibration scores of group $k$ alone ($\hat q_k = +\infty$ if $\lceil (n_k + 1)(1 - \alpha)\rceil > n_k$).

**Assumptions.** **M1** $Z_1, \dots, Z_{n+1}$ are exchangeable. **M2** $s$ and $g$ do not depend on them.

**Claim.** $P\big(Y_{n+1} \in C(X_{n+1}) \mid K_{n+1} = k\big) \ge 1 - \alpha$ for every group with $P(K_{n+1} = k) > 0$.

*Derivation.* Condition on all labels $(K_1, \dots, K_{n+1}) = (k_1, \dots, k_{n+1})$ with $k_{n+1} = k$, and let $I = \{i \le n : k_i = k\}$. A permutation of the positions $I \cup \{n + 1\}$ leaves the joint distribution of the points unchanged (M1) and maps the conditioning event onto itself, since those positions carry the same label. Hence the scores at $I \cup \{n + 1\}$ are exchangeable given the labels. The quantile lemma of Week 2.11 applies to these $n_k + 1$ scores and gives coverage of at least $1 - \alpha$. Averaging over the labels with $K_{n+1} = k$ fixed keeps the bound. $\qquad\blacksquare$

- M1 is stronger than needed: within group $k$ the calibration and test points must be exchangeable given the labels. The *proportions* of the groups may differ between calibration and test. If all that changed between two flights is the mix of crops, Mondrian by crop is valid without any weights.
- The price is sample size. Each group needs $n_k + 1 \ge 1/\alpha$ points, and its coverage scatters as $\text{Beta}$ with $n_k$ in place of $n$. With 500 patches, 30 illumination bins leave 13 % of the test patches with the whole line, and 100 bins 64 % (lab): Result 1 approached from the finite side.

## 4. Result 3: coverage under weighted exchangeability

**Definition.** $Z_1, \dots, Z_m$ are **weighted exchangeable** with weight functions $w_1, \dots, w_m \ge 0$ if their joint distribution has density $\prod_{j=1}^m w_j(z_j)$ with respect to a measure $M$ on $m$-tuples that is invariant under permutations of the positions.

Exchangeable variables have all $w_j = 1$. The case needed here is $m = n + 1$, calibration points independent from $P$, test point independent from $\tilde P$. If $\tilde P$ has the density $w = \mathrm d\tilde P/\mathrm dP$, take $M = P^{n+1}$, $w_1 = \dots = w_n = 1$ and $w_{n+1} = w$. Define, over permutations $\sigma$ of $\{1, \dots, m\}$,

$$p_i(z) = \frac{\sum_{\sigma:\,\sigma(m) = i}\ \prod_j w_j(z_{\sigma(j)})}{\sum_\sigma \prod_j w_j(z_{\sigma(j)})}, \qquad \sum_i p_i = 1 .$$

**Assumptions.** **W1** $Z_1, \dots, Z_{n+1}$ are weighted exchangeable with known weights. **W2** The score does not depend on them. **W3** (upper bound only) The scores are almost surely distinct.

**Claim.** With $\hat q = \mathcal Q_{1-\alpha}\Big(\sum_{i \le n} p_i\,\delta_{S_i} + p_{n+1}\,\delta_{+\infty}\Big)$ and $C(x) = \{y : s(x, y) \le \hat q\}$, where $p_i = p_i(Z_1, \dots, Z_{n+1})$,

$$1 - \alpha \le P\big(S_{n+1} \le \hat q\big), \qquad\text{and under W3}\qquad P\big(S_{n+1} \le \hat q\big) \le 1 - \alpha + \mathbb E\big[\max_i p_i\big].$$

If the calibration points are independent from $P$ and the test point from $\tilde P$ with $w = \mathrm d\tilde P/\mathrm dP$, then

$$p_i = \frac{w(Z_i)}{\sum_{j=1}^{n+1} w(Z_j)} .$$

*Derivation.* Write $m = n + 1$.

*Step 1: given the set of values, the test point is value $i$ with probability $p_i$.* Let $h(z_1, \dots, z_m)$ be bounded and symmetric and let $\varphi(z_i; z)$ be a bounded function of one of the values that depends on the others only through the unordered set. Since $M$ is invariant, the integral below may be averaged over all relabellings $z_j \to z_{\sigma(j)}$:

$$\mathbb E\big[h\,\varphi(Z_m; Z)\big] = \int h\,\varphi(z_m; z)\prod_j w_j(z_j)\,\mathrm dM = \frac{1}{m!}\int h\sum_\sigma \varphi(z_{\sigma(m)}; z)\prod_j w_j(z_{\sigma(j)})\,\mathrm dM .$$

Group the permutations by $i = \sigma(m)$ and use the definition of $p_i$:

$$= \int h\,\Big[\sum_i p_i(z)\,\varphi(z_i; z)\Big]\,\frac{1}{m!}\sum_\sigma\prod_j w_j(z_{\sigma(j)})\,\mathrm dM = \mathbb E\Big[h\sum_i p_i\,\varphi(Z_i; Z)\Big].$$

The last equality is the same averaging applied in reverse: $h\sum_i p_i\varphi(z_i; z)$ is symmetric, because a relabelling of the values permutes the $p_i$ with them, and the average of the density over permutations may be replaced by the density itself. (The denominator of $p_i$ is positive with probability one, as the density is positive at the realised point.)

*Step 2: the quantile that includes the test score.* Let $Q = \mathcal Q_{1-\alpha}\big(\sum_{i \le m} p_i\,\delta_{S_i}\big)$, a symmetric function of the values. Step 1 with $h = 1$ and $\varphi(z_i; z) = \mathbf 1\{s(z_i) \le Q\}$ gives

$$P(S_m \le Q) = \mathbb E\Big[\sum_i p_i\,\mathbf 1\{S_i \le Q\}\Big] \ge 1 - \alpha,$$

because the sum is the mass that the weighted distribution puts on $(-\infty, Q]$, at least $1 - \alpha$ by the definition of the quantile. Without ties the mass strictly below $Q$ is less than $1 - \alpha$ and the mass at $Q$ is a single $p_i$, so the sum is at most $1 - \alpha + \max_i p_i$.

*Step 3: the test score may be replaced by $+\infty$.* $S_m$ is unknown, $\hat q$ is not. Moving the mass $p_m$ from $S_m$ to $+\infty$ cannot lower the quantile, so $Q \le \hat q$ and $S_m \le Q$ implies $S_m \le \hat q$. Conversely let $S_m > Q$. The mass on $(-\infty, Q]$ then consists of calibration scores only and is unchanged by the move, so $\hat q \le Q < S_m$. Hence $\{S_m \le \hat q\} = \{S_m \le Q\}$, and Step 2 holds for $\hat q$.

*Step 4: the likelihood-ratio weights.* With $w_1 = \dots = w_n = 1$ and $w_m = w$ the product is $w(z_{\sigma(m)})$. The numerator of $p_i$ is $n!\,w(z_i)$ and the denominator $n!\sum_j w(z_j)$. $\qquad\blacksquare$

With $w$ constant, $p_i = 1/(n + 1)$, $\hat q = S_{(k)}$, and Week 2.11 is recovered.

**Covariate shift.** If $\tilde P = \tilde P_X \times P_{Y \mid X}$, that is, if only the inputs are drawn differently, the unknown conditional density cancels and $w(x, y) = \mathrm d\tilde P_X/\mathrm dP_X(x)$. This is what makes the result usable: the ratio concerns inputs, of which both flights supply any number without labels, and it is needed only up to a constant factor.

**What it asks and promises.**

- $\tilde P$ must have a density with respect to $P$: every kind of input met in the test must be possible in calibration. No weight compensates for conditions that were never flown.
- The coverage is marginal over $\tilde P_X$ and over calibration sets, not conditional on $x$.
- $\hat q$ depends on the test point through $w(X_{n+1})$. If $p_{n+1} > \alpha$ the interval is the whole line.

> **Why?** Two test patches have the same prediction and the same calibration set, yet receive intervals of different width, one of them infinite. What does the infinite interval report?

## 5. What weighting costs: the effective sample size

Define $n_\text{eff} = \big(\sum_i w_i\big)^2 / \sum_i w_i^2$, the quantity that measured the degeneracy of importance weights in Week 2.5. Fix $q$ with $\tilde P(S \le q) = 1 - \alpha$. The weighted mass below $q$ misses $1 - \alpha$ by $T = \sum_i w_i\big(\mathbf 1\{S_i \le q\} - (1 - \alpha)\big)/\sum_i w_i$, and for large $n$

$$\mathbb V[T] \approx \frac{\mathbb E_P\big[w^2\,(\mathbf 1\{S \le q\} - (1-\alpha))^2\big]}{n\,(\mathbb E_P w)^2} \approx \frac{\alpha(1 - \alpha)}{n_\text{eff}},$$

the second step treating the weight and the miss as independent. To leading order the coverage of one calibration set scatters by this amount. The approximation is a rule of thumb: where large weights go with large scores the scatter is larger (in the lab by up to 15 %).

For the lab's two flights, $p_1(e) \propto \mathrm e^{3e}$ and $p_2(e) \propto \mathrm e^{-3e}$ on $[0.2, 1]$, $n_\text{eff}/n = 0.248$: 500 labelled patches do the work of 124. The effective sample size depends on the weights alone. It does not tell whether they are right; equal weights have the largest $n_\text{eff}$ of all.

## 6. Result 4: wrong weights and wrong assumptions

**Assumptions.** **T1** Calibration points are independent from $P$, the test point independent from some $\tilde P$, *whatever it is*. **T2** The weight function $\hat w$, $0 < \mathbb E_P\hat w < \infty$, is fixed before calibration, for example estimated from other data.

**Claim.** Let $\hat P$ be the distribution with density $\hat w/\mathbb E_P\hat w$ with respect to $P$. The weighted interval computed with $\hat w$ satisfies

$$P\big(Y_{n+1} \in C(X_{n+1})\big) \ge 1 - \alpha - d_\text{TV}\big(\hat P, \tilde P\big).$$

If $\tilde P$ has density $w$ with respect to $P$, the last term is $\tfrac12\,\mathbb E_P\big|\hat w/\mathbb E_P\hat w - w\big|$.

*Derivation.* Fix the calibration points $D$. The covered test points form a set $A(D)$, and $\tilde P(A(D)) \ge \hat P(A(D)) - d_\text{TV}(\hat P, \tilde P)$ by the definition of the distance. Averaged over $D$, $\hat P(A(D))$ is the coverage for a test point from $\hat P$, for which $\hat w$ is the exact likelihood ratio up to a constant; by Result 3 it is at least $1 - \alpha$. The formula is the standard expression of the distance through densities. $\qquad\blacksquare$

**Estimated ratio.** Pool unlabelled inputs, class $c = 0$ from calibration and $c = 1$ from test. By Bayes' rule $w(x) \propto P(c = 1 \mid x)/P(c = 0 \mid x)$: the odds of a probabilistic classifier. Its calibration matters (Week 2.8), not its accuracy; a classifier that separates the flights perfectly reports that there is no overlap. Estimation errors are bounded by the claim. In the lab 50 unlabelled patches per flight suffice, because the log ratio is linear in one covariate. With the wrong covariate the weights are constant and the coverage stays where it was.

**Concept shift.** If $P_{Y \mid X}$ changes, the exact ratio is $\dfrac{\tilde p(x)}{p(x)}\cdot\dfrac{\tilde p(y \mid x)}{p(y \mid x)}$. The second factor depends on $y$ and cannot be estimated from unlabelled data. With weights in $x$ only, $d_\text{TV}(\hat P, \tilde P)$ keeps a part that no choice of $\hat w(x)$ removes. For the FLD retrieval the prototype is a band depth that is no longer the true one. If the true depth is $d(1 + \delta)$, the retrieval normalised to full sun is biased by

$$b = \frac{r\,E_\text{out}\,d\,\delta}{\pi\,(1 - d)},$$

0.306 for $\delta = 0.3\,\%$ and $r = 0.40$. The lab's coverage falls from 90 % to 74 % with exact illumination weights. The remedy is labels from the new conditions, or removal of the bias by a reference (Week 1.7).

## 7. Without a likelihood ratio: fixed weights

For a slow drift one may choose weights $w_i \in [0, 1]$ in advance, larger for recent points, and use $p_i = w_i/(1 + \sum_j w_j)$, $p_{n+1} = 1/(1 + \sum_j w_j)$. Barber, Candès, Ramdas and Tibshirani show that the coverage is at least $1 - \alpha - \sum_{i \le n} p_i\,d_\text{TV}(Z, Z^i)$, where $Z^i$ is the sequence with point $i$ and the test point exchanged. Nothing is assumed about the data; the loss is large where heavy weights meet points unlike the test point. The result is quoted here, not derived. The two uses of weights should not be confused: in section 4 they are likelihood ratios and restore exact validity; here they are a design choice and limit the damage.

## 8. Result 5: adaptive conformal inference

Points arrive in order; at step $t$ a set $C_t(a)$ can be formed for any level $a$, for instance from the last 200 scores, and afterwards $Y_t$ is revealed. Adaptive conformal inference (ACI) uses the level $\alpha_t$ and corrects it:

$$\mathrm{err}_t = \mathbf 1\{Y_t \notin C_t(\alpha_t)\}, \qquad \alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t), \qquad \gamma > 0 .$$

**Assumptions.** **O1** $C_t(a)$ is everything for $a \le 0$ and empty for $a \ge 1$. **O2** $\alpha_1 \in [0, 1]$, $0 < \alpha < 1$, and $Y_t$ is observed after each step. There is **no assumption on the data**: they may be dependent, drifting or chosen by an adversary.

**Claim.** For every sequence and every $T \ge 1$,

$$\Big|\frac1T\sum_{t=1}^T \mathrm{err}_t - \alpha\Big| \le \frac{\max(\alpha_1, 1 - \alpha_1) + \gamma}{T\,\gamma} .$$

*Derivation.* *The level stays in $[-\gamma, 1 + \gamma]$.* This holds for $\alpha_1$. Suppose it holds for $\alpha_t$; one step changes the level by $\gamma\alpha$ upwards or $\gamma(1 - \alpha)$ downwards, less than $\gamma$ either way. If $0 < \alpha_t < 1$, then $\alpha_{t+1} \in [-\gamma, 1 + \gamma]$. If $\alpha_t \le 0$, the set is everything, $\mathrm{err}_t = 0$, and the level rises by less than $\gamma$: it stays in $[-\gamma, \gamma]$. If $\alpha_t \ge 1$, the set is empty, $\mathrm{err}_t = 1$, and the level falls by less than $\gamma$: it stays in $[1 - \gamma, 1 + \gamma]$.

*Telescoping.* Summing the updates, $\alpha_{T+1} - \alpha_1 = \gamma\sum_{t \le T}(\alpha - \mathrm{err}_t) = -T\gamma\,\big(\tfrac1T\sum_t\mathrm{err}_t - \alpha\big)$. The left side is at most $1 + \gamma - \alpha_1$ and at least $-\gamma - \alpha_1$. Dividing by $T\gamma$ gives the claim. $\qquad\blacksquare$

**Reading it.** This is a property of a feedback controller, an integrator with bounded state, and not a statistical statement: no probability occurs in it.

- It concerns the long-run average. Misses may cluster, and no single set has a probability attached to it. The procedure that returns everything in nine steps of ten and the empty set in the tenth satisfies the same criterion. Against an adversary ACI ends up doing nearly that: in the lab it covers 90 % by returning the whole line in 90 % of the steps. Report widths and the share of infinite sets next to the coverage.
- $\gamma$ trades speed for steadiness. The bound falls as $1/(T\gamma)$, while a large $\gamma$ makes the level jump by $\gamma(1 - \alpha)$ at each miss.
- It needs $Y_t$ after each step. A reference panel reveals its own truth, $F = 0$. The canopy never reveals its fluorescence.

## 9. Worked example

Flight 1 has 2/3 sunlit and 1/3 shaded patches, flight 2 the reverse; within each kind nothing changes. Nine residuals from flight 1: sunlit 0.05, 0.08, 0.10, 0.12, 0.17, 0.27; shaded 0.22, 0.31, 0.45.

1. **Weights.** $w = (1/3)/(2/3) = 0.5$ for sunlit, $2$ for shaded. Sum over the calibration set: $6 \times 0.5 + 3 \times 2 = 9$; $n_\text{eff} = 81/(6 \times 0.25 + 3 \times 4) = 6$.
2. **$\alpha = 0.2$.** Cumulative weights of the sorted scores: 0.5, 1, 1.5, 2, 2.5, 4.5, 5, 7, 9. A sunlit test patch needs $0.8 \times 9.5 = 7.6$, reached at 0.45. A shaded one needs $0.8 \times 11 = 8.8$, also 0.45. Without weights $\hat q = S_{(8)} = 0.31$.
3. **$\alpha = 0.1$.** Sunlit: $0.9 \times 9.5 = 8.55$, $\hat q = 0.45$. Shaded: $0.9 \times 11 = 9.9 > 9$, the whole line; indeed $p_{n+1} = 2/11 = 0.18 > 0.1$.
4. **Mondrian, $\alpha = 0.2$.** Sunlit: $n_k = 6$, rank $\lceil 5.6 \rceil = 6$, $\hat q = 0.27$. Shaded: $n_k = 3$, rank $\lceil 3.2 \rceil = 4 > 3$, the whole line. Weighting promises 80 % over the mix of flight 2; Mondrian promises it for each kind, and here has too few shaded patches to keep that promise with a finite interval.
5. **Wrong weights.** Flight 2 is believed to be 60 % shaded instead of 67 %: $\hat w = 0.6$ and $1.8$. At most $\tfrac12\big(\tfrac23 \times 0.1 + \tfrac13 \times 0.2\big) = 0.067$ of coverage is lost, the error of the share itself.
6. **Concept shift.** A patch at $e = 0.5$ has $\sigma = 0.26$; its interval $\pm 1.645\,\sigma = \pm 0.428$ covers 90 %. A depth error of 0.3 % shifts the error by $b = 0.306$, and the coverage becomes $\Phi\big(\tfrac{0.428 - 0.306}{0.26}\big) - \Phi\big(-\tfrac{0.428 + 0.306}{0.26}\big) = 0.68$.
7. **ACI** with $\gamma = 0.02$, $\alpha_1 = 0.1$, $T = 3500$: the miss rate is within $0.92/70 = 0.013$ of 0.1, for any data.

## 10. What breaks, and common misconceptions

| Assumption | If it fails |
|---|---|
| I1–I3 (for the impossibility) | Atoms, bounded labels or a restricted class of distributions permit finite sets, each under its own condition |
| M1 within groups | A shift *inside* a group is not repaired: three broad illumination groups recover 88 %, not 90 %, on the stand-in |
| W1, overlap: $\tilde P$ has a density with respect to $P$ | No guarantee. Estimated ratios turn very large, and $n_\text{eff}$ collapses |
| W1, right covariate and only the inputs shift | Loss up to the total variation distance that remains (Result 4) |
| T2, $\hat w$ fitted on other data | The symmetry is broken; harmless for one coefficient from many points, not for a flexible classifier |
| O2, truth revealed | No feedback, no ACI |

1. *"Conditional coverage is impossible."* For every distribution at once, at non-atomic $x$, with finite sets. Under assumptions it is ordinary statistics.
2. *"Weighting corrects for the change between flights."* For a change in how often known conditions occur. A changed instrument or a changed canopy is a different problem.
3. *"The effective sample size is high, so the weights are good."* It is highest when no shift was found.
4. *"The density ratio needs the densities."* It needs their ratio, up to a constant, which a classifier supplies.
5. *"ACI guarantees 90 % at every time."* On the average over a long run, possibly through useless sets.
6. *"Injected labels make the flights labelled."* They label the response to added signal. An error that acts on the scene's own light, such as a wrong band depth, passes the test (lab, Part B).

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Impossibility | $P(\lambda(C(x)) = \infty) \ge 1 - \alpha$ at almost every non-atom | validity for all $P$, labels in $\mathbb R$ |
| Mondrian | coverage $\ge 1 - \alpha$ in each group | exchangeability within groups, $n_k + 1 \ge 1/\alpha$ for finite sets |
| Weighted conformal | $1 - \alpha \le$ coverage $\le 1 - \alpha + \mathbb E\max p_i$ | weighted exchangeability, known $w$; no ties for the upper bound |
| Effective sample size | sd of the coverage about $\sqrt{\alpha(1-\alpha)/n_\text{eff}}$ | large $n$; weight and miss roughly independent |
| Wrong weights, concept shift | loss $\le d_\text{TV}(\hat P, \tilde P)$ | $\hat w$ fixed before calibration |
| ACI | $\lvert\overline{\mathrm{err}} - \alpha\rvert \le (\max(\alpha_1, 1-\alpha_1) + \gamma)/(T\gamma)$ | revealed outcomes, O1; no distribution |

- Conditional coverage, Mondrian, weighted and online methods: Angelopoulos, Barber & Bates, *Theoretical Foundations of Conformal Prediction* (arXiv:2411.11824), chapter 4 onward. Mondrian prediction: Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005).
- Impossibility: Vovk, "Conditional validity of inductive conformal predictors" (2012); Lei & Wasserman, Journal of the Royal Statistical Society B 76 (2014).
- Weighted exchangeability and covariate shift: Tibshirani, Barber, Candès & Ramdas (arXiv:1904.06019). Fixed weights: Barber, Candès, Ramdas & Tibshirani (arXiv:2202.13415). ACI: Gibbs & Candès (arXiv:2106.00170).
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
