# Week 1.4 — Testing, multiple testing, e-values

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

## 1. The problem

Two situations recur in everything that follows.

- **Many tests at once.** A per-pixel anomaly test on an image is thousands of tests. At the 5 % level, an image with nothing in it still lights up in 5 % of its pixels.
- **Looking as you go.** Validation data arrive over time. Recomputing a fixed-sample test after every new point and stopping when it rejects does not have the level it claims.

Both are failures of the same kind: a guarantee proved for one test at one pre-chosen sample size is applied to a procedure that is neither. This week states the guarantees precisely and builds procedures that keep them.

## 2. Tests, errors, power

A **test** of a null hypothesis $H_0$ against an alternative $H_1$ is a rule that rejects or not. It can err in two ways: reject a true null (type I) or fail to reject a false one (type II). Its **level** is $\alpha$ if $P_{H_0}(\text{reject}) \le \alpha$; its **power** is $P_{H_1}(\text{reject})$.

**Neyman–Pearson lemma.** For simple hypotheses with densities $p_0$ and $p_1$, the test that rejects when the likelihood ratio $\Lambda = p_1(x)/p_0(x)$ exceeds a threshold $c$ has the largest power among all tests of the same level.

*Proof.* Let $\phi^\ast = \mathbf 1\{\Lambda > c\}$ have level $\alpha$ and let $\phi \in [0, 1]$ be any test of level at most $\alpha$. Pointwise, $(\phi^\ast - \phi)(p_1 - c\,p_0) \ge 0$: where $p_1 > c\,p_0$ the first factor is $1 - \phi \ge 0$, elsewhere it is $-\phi \le 0$ and the second factor is non-positive. Integrating,

$$\int (\phi^\ast - \phi)\, p_1\, dx \ \ge\ c \int (\phi^\ast - \phi)\, p_0\, dx = c\,\big(\alpha - \mathbb E_0[\phi]\big) \ge 0 . \qquad\blacksquare$$

The likelihood ratio is the right statistic. It reappears in section 7 in a different role.

## 3. p-values

A **p-value** is a statistic $P$ with $P_{H_0}(P \le u) \le u$ for all $u \in [0, 1]$. For a test statistic $T$ with continuous null distribution function $G$ and rejection for large values, $P = 1 - G(T)$ is exactly uniform under the null:

$$P_{H_0}(P \le u) = P_{H_0}\big(G(T) \ge 1 - u\big) = u .$$

A p-value is the probability, computed under the null, of data at least as extreme as those observed. It is not the probability that the null is true, and $1 - p$ is not the probability that the finding is real.

**Duality with confidence sets.** The set of parameter values not rejected at level $\alpha$ is a $1 - \alpha$ confidence set. The Clopper–Pearson interval of Week 1.2 was built exactly this way.

## 4. Many tests: two error rates

Test $m$ hypotheses, of which $m_0$ are true nulls. Let $R$ be the number rejected and $V$ the number of true nulls among them.

| Criterion | Definition | Reads as |
|---|---|---|
| Family-wise error rate (FWER) | $P(V \ge 1)$ | probability of *any* false discovery |
| False discovery rate (FDR) | $\mathbb E\big[V / \max(R, 1)\big]$ | expected *fraction* of discoveries that are false |

**Bonferroni** controls the FWER: reject when $p_i \le \alpha/m$. By the union bound, $P(V \ge 1) \le \sum_{i \in H_0} P(p_i \le \alpha/m) \le m_0\, \alpha/m \le \alpha$, under any dependence. The price is power: with $m = 5120$ the one-sided threshold is $z > 4.27$.

**Benjamini–Hochberg (BH)** controls the FDR. Sort the p-values, $p_{(1)} \le \dots \le p_{(m)}$; find $\hat k = \max\{k : p_{(k)} \le kq/m\}$; reject the $\hat k$ smallest. It is a *step-up* procedure: the threshold depends on how many are rejected, so strong signals lower the bar for the rest.

## 5. Result 1: BH controls the FDR

**Theorem.** If the p-values are independent and the null p-values are uniform, BH at level $q$ has $\mathrm{FDR} = q\, m_0/m \le q$.

*Proof.* Write $\mathrm{FDR} = \sum_{i \in H_0} \mathbb E\big[\mathbf 1\{H_i \text{ rejected}\} / \max(R, 1)\big]$.

Fix a true null $i$ and let $R^{(i)}$ be the number of rejections BH would make if $p_i$ were replaced by 0, the others unchanged. $R^{(i)} \ge 1$ and it depends only on the other p-values, so it is independent of $p_i$.

*Claim:* $H_i$ is rejected if and only if $p_i \le q R^{(i)}/m$, and then $R = R^{(i)}$. Let $r = R^{(i)}$. With $p_i$ set to 0 there are at least $r$ p-values below $qr/m$, and for every $k > r$ fewer than $k$ below $qk/m$. If $p_i \le qr/m$, restoring its actual value leaves the count at $r$ unchanged, so $\hat k \ge r$; the counts for $k > r$ cannot grow, so $\hat k = r$ and $H_i$ is among the rejected. Conversely, if $H_i$ is rejected with $R = \hat k$, then $p_i \le q\hat k/m$, lowering $p_i$ to 0 changes no count at $\hat k$ or above, so $r = \hat k$ and $p_i \le qr/m$.

Therefore, using independence and uniformity,

$$\mathbb E\!\left[\frac{\mathbf 1\{H_i \text{ rejected}\}}{\max(R, 1)}\right] = \mathbb E\!\left[\frac{\mathbf 1\{p_i \le q R^{(i)}/m\}}{R^{(i)}}\right] = \mathbb E\!\left[\frac{q R^{(i)}/m}{R^{(i)}}\right] = \frac{q}{m} .$$

Summing over the $m_0$ true nulls gives $q\,m_0/m$. $\qquad\blacksquare$

**Dependence.** The theorem extends to p-values that are positively dependent in a specific sense (PRDS), which covers positively correlated normal test statistics with one-sided tests, the usual situation for neighbouring pixels. Under arbitrary dependence, BH at level $q / \sum_{k=1}^m \tfrac1k$ (Benjamini–Yekutieli) is valid; for $m = 5120$ that divides $q$ by 9.1.

FDR is an expectation. Under positive dependence the realised fraction of false discoveries in a single image varies much more around it than under independence, as the lab shows.

> **Why?** BH at level $q$ has FDR $q\,m_0/m$, strictly below $q$ when some nulls are false. Suggest how one could spend the unused part, and what one would need to estimate.

## 6. The problem with looking as you go

A level-$\alpha$ test at sample size $n$ guarantees $P_{H_0}(\text{reject at } n) \le \alpha$ for that $n$. It says nothing about $P_{H_0}(\text{reject at some } n \le N)$. For a $z$-test examined at $n$ and $2n$, the two statistics have correlation $1/\sqrt2$ and the probability that at least one exceeds 1.96 in absolute value is 8.3 %, not 5 %. Examined after every observation up to 1000, it is about 46 %; examined forever, it is 100 % (the law of the iterated logarithm guarantees that $|Z_n|$ eventually exceeds any fixed threshold).

The two classical remedies are to fix $n$ in advance, or to plan the looks and spend $\alpha$ across them (group-sequential designs). The rest of this week is a third: statistics built so that the guarantee holds at every $n$ simultaneously, with no plan.

## 7. e-values and test martingales

An **e-value** for $H_0$ is a statistic $E \ge 0$ with $\mathbb E_{H_0}[E] \le 1$. By Markov's inequality,

$$P_{H_0}(E \ge 1/\alpha) \le \alpha,$$

so "reject when $E \ge 1/\alpha$" is a level-$\alpha$ test. Three properties make e-values convenient.

1. **The likelihood ratio is one.** $\mathbb E_{p_0}[p_1(X)/p_0(X)] = \int p_1 = 1$.
2. **They multiply.** The product of independent e-values is an e-value. So is the product of sequentially dependent ones, as long as each has conditional expectation at most 1 given the past.
3. **They average.** Any weighted average of e-values is an e-value, under any dependence. (P-values do not combine this easily.)

A **test martingale** is a non-negative process $(M_n)$ with $M_0 = 1$ that is a supermartingale under $H_0$. By Week 1.2, problem P6, the running likelihood ratio $\prod_{i \le n} p_1(X_i)/p_0(X_i)$ is one. Think of $M_n$ as the wealth of a gambler who starts with 1 and bets against $H_0$ at odds that are fair if $H_0$ is true: under the null the wealth is not expected to grow.

## 8. Result 2: Ville's inequality

**Theorem.** If $(M_n)_{n \ge 0}$ is a non-negative supermartingale, then for every $c > 0$

$$P\Big(\sup_{n \ge 0} M_n \ge c\Big) \le \frac{\mathbb E[M_0]}{c} .$$

With $M_0 = 1$ and $c = 1/\alpha$: under the null, the wealth *ever* reaches $1/\alpha$ with probability at most $\alpha$. Markov's inequality gives this for one fixed $n$; Ville's gives it for all $n$ at once.

*Proof, step 1 (optional stopping for a bounded time).* Let $\tau$ be a stopping time: $\{\tau \le k\} \in \mathcal F_k$ for every $k$. For any $n$,

$$M_{\tau \wedge n} = M_0 + \sum_{k=1}^{n} \mathbf 1\{\tau \ge k\}\,(M_k - M_{k-1}) .$$

The event $\{\tau \ge k\}$ is the complement of $\{\tau \le k - 1\}$ and so belongs to $\mathcal F_{k-1}$. Taking out what is known and using the supermartingale property,

$$\mathbb E\big[\mathbf 1\{\tau \ge k\}(M_k - M_{k-1})\big] = \mathbb E\big[\mathbf 1\{\tau \ge k\}\; \mathbb E[M_k - M_{k-1} \mid \mathcal F_{k-1}]\big] \le 0 .$$

Hence $\mathbb E[M_{\tau \wedge n}] \le \mathbb E[M_0]$.

*Step 2.* Let $\tau = \inf\{n : M_n \ge c\}$, a stopping time. On $\{\tau \le n\}$, $M_{\tau \wedge n} = M_\tau \ge c$; elsewhere $M_{\tau \wedge n} \ge 0$. So $c\,\mathbf 1\{\tau \le n\} \le M_{\tau \wedge n}$ and

$$c\, P(\tau \le n) \le \mathbb E[M_{\tau \wedge n}] \le \mathbb E[M_0] .$$

*Step 3.* The events $\{\tau \le n\}$ increase to $\{\sup_n M_n \ge c\}$, so by continuity of probability the bound holds in the limit. $\qquad\blacksquare$

> **Why?** Step 2 used non-negativity. Where exactly, and what would go wrong for a martingale that can go negative?

## 9. Result 3: a confidence sequence for a coverage

A **confidence sequence** is a sequence of intervals $C_n$ with $P(\theta \in C_n \text{ for all } n) \ge 1 - \alpha$. It can be inspected at any time, and data collection can stop for any reason, without loss of validity.

*Construction for Bernoulli data.* For a candidate value $p$, mix the likelihood ratios against $p$ over alternatives $\theta \sim \mathrm{Beta}(a, b)$:

$$M_n(p) = \frac{\int_0^1 \theta^{s}(1 - \theta)^{n - s}\, \pi(\theta)\, d\theta}{p^{s} (1 - p)^{n - s}} = \frac{B(a + s,\ b + n - s)}{B(a, b)\; p^{s} (1 - p)^{n - s}}, \qquad s = \sum_{i \le n} x_i .$$

For each fixed $\theta$ the ratio is a martingale under $p$, and a mixture of martingales is a martingale, so $M_n(p)$ is a test martingale for "the success probability is $p$". By Ville's inequality,

$$C_n = \{p : M_n(p) < 1/\alpha\}$$

is a $1 - \alpha$ confidence sequence. No planning of looks is needed, and the formula is closed-form.

**The price.** At $n = 2000$ with 1900 successes, the 95 % Clopper–Pearson interval is $[0.940, 0.959]$ and the confidence sequence is $[0.929, 0.967]$, about twice as wide. In return, monitoring a perfectly calibrated method over 2000 arrivals raises a false alarm about 2 % of the time with the confidence sequence, against about 35 % when the Clopper–Pearson interval is recomputed at every step.

## 10. Worked example: an image and a flight

**Image.** 5120 pixels, 253 of them elevated by four standard deviations, one-sided $z$-tests, independent noise.

| Procedure | Threshold on $z$ | $P(\text{any false discovery})$ | Fraction of discoveries that are false | Elevated pixels found |
|---|---|---|---|---|
| Unadjusted, 5 % | 1.64 | 1 | about half | nearly all |
| Bonferroni, 5 % | 4.27 | 0.04 | below 0.1 % | 39 % |
| BH, $q = 5\,\%$ | adaptive, near 2.8 | 1 | 4.6 % | 88 % |

BH finds more than twice as many of the elevated pixels as Bonferroni, and its promise is of a different kind: about one flagged pixel in twenty is false, not "none is false". Which promise is appropriate depends on what a false flag costs.

**Flight.** Monitoring a coverage with true value 0.90 against the nominal 0.95, the confidence sequence excludes 0.95 after a median of about 230 reference measurements. For a true value of 0.93 it needs a median of about 1000, and detects within 2000 in only two runs out of three, where a single fixed-sample test at $n = 2000$ would detect 96 % of the time. Anytime validity is not free; it buys the right to stop when the evidence is in.

## 11. What breaks, and common misconceptions

| Assumption dropped | Consequence |
|---|---|
| Independence or positive dependence of p-values | BH's guarantee is lost; use Benjamini–Yekutieli, or e-values (the e-BH procedure is valid under any dependence) |
| Uniform null p-values (for example, a wrong noise model) | Every procedure inherits the error; check the p-value histogram on known-null pixels |
| Fixed sample size | Fixed-$n$ tests and intervals lose their level under optional stopping; use confidence sequences |
| Correct conditional null for each increment | The product of e-values is no longer a supermartingale |

1. *"$p = 0.03$ means the null has a 3 % chance of being true."* No.
2. *"Bonferroni is the safe choice."* It controls a different error rate at a large cost in power. Safe for what?
3. *"FDR 5 % means 5 % of my discoveries in this image are false."* It is an expectation over repetitions; a single image can be far off, more so under spatial correlation.
4. *"I only looked twice."* Two looks at 1.96 already make 8.3 %.
5. *"An e-value is just $1/p$."* $\mathbb E[1/P] = \infty$ for a uniform $P$. Calibrators such as $\kappa P^{\kappa - 1}$ convert a p-value into an e-value, at a loss.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Neyman–Pearson | likelihood-ratio test is most powerful | simple hypotheses |
| Bonferroni | FWER $\le \alpha$ at threshold $\alpha/m$ | nothing |
| BH | FDR $= q\,m_0/m$ | independent (or PRDS) p-values, uniform nulls |
| e-value | $P(E \ge 1/\alpha) \le \alpha$ | $\mathbb E_{H_0} E \le 1$ |
| Ville | $P(\sup_n M_n \ge c) \le \mathbb E M_0/c$ | non-negative supermartingale |
| Confidence sequence | $\{p : M_n(p) < 1/\alpha\}$ valid for all $n$ | test martingale for each $p$ |

- Neyman–Pearson, p-values, duality: Wasserman, *All of Statistics*, chapter 10; Casella & Berger, 8.3.
- BH: Benjamini & Hochberg, JRSS-B 57 (1995). The proof in section 5 follows the leave-one-out argument; dependence: Benjamini & Yekutieli, Annals of Statistics 29 (2001).
- e-values, test martingales, Ville's inequality: Ramdas & Wang, *Hypothesis testing with e-values* (arXiv:2410.23614); Shafer, *Testing by betting*, JRSS-A 184 (2021).
- Confidence sequences by mixture: Howard, Ramdas, McAuliffe & Sekhon, Annals of Statistics 49 (2021).
- Numbers of sections 4, 6, 9 and 10: `tests/test_solutions.py` for the analytic ones; the simulated ones are reproduced by the lab, with tolerances in `tests/test_lab.py`.
