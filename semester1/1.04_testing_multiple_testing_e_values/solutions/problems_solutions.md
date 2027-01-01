# Solutions — Week 1.4

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 5.** BH is conservative by the factor $\pi_0 = m_0/m$. If $\pi_0$ could be estimated, running BH at level $q/\hat\pi_0$ would use the whole budget (adaptive BH, Storey's procedure). What must be estimated is the proportion of true nulls, typically from the density of p-values near 1, where almost all come from nulls: $\hat\pi_0 = \#\{p_i > \lambda\}/(m(1 - \lambda))$. In the worked example $\pi_0 = 0.95$, so the gain is small; it matters when signals are dense.

**Section 8.** Non-negativity gives $M_{\tau \wedge n} \ge 0$ on the event $\{\tau > n\}$, which is what allows $c\,\mathbf 1\{\tau \le n\} \le M_{\tau \wedge n}$ to hold everywhere. A martingale that can go negative can compensate a high probability of reaching $c$ with large negative values elsewhere while keeping its mean: a symmetric random walk started at 1 reaches any level $c$ with probability 1.

---

## P1

(a) $P_{H_0}(P \le u) = P_{H_0}\big(G(T) \ge 1 - u\big) = P_{H_0}\big(T \ge G^{-1}(1 - u)\big) = 1 - G\big(G^{-1}(1 - u)\big) = u$.

(b) Let $T \in \{0, 1\}$ with $P_{H_0}(T = 1) = 0.3$ and reject for large $T$. The p-value is $P_{H_0}(T \ge t_\text{obs})$: it equals $0.3$ when $T = 1$ and $1$ when $T = 0$. Then $P_{H_0}(P \le 0.5) = P(T = 1) = 0.3 < 0.5$. The p-value is valid (super-uniform); the test is conservative. This is the same discreteness that makes Clopper–Pearson over-cover.

(c) "A p-value is computed assuming there is no effect: it says that data this extreme would occur 3 % of the time if the null were true. The probability that the effect is real depends also on how plausible the effect was beforehand and on the power of the test, neither of which a p-value contains."

## P2

(a) $\{V \ge 1\} = \bigcup_{i \in H_0} \{p_i \le \alpha/m\}$. By the union bound, which needs no independence, and the validity of each null p-value,

$$P(V \ge 1) \le \sum_{i \in H_0} P(p_i \le \alpha/m) \le m_0\, \frac{\alpha}{m} \le \alpha .$$

(b) $z = \Phi^{-1}(1 - 0.05/5120) = \Phi^{-1}(1 - 9.77 \times 10^{-6}) = 4.27$.

(c) $P(Z + 4 > 4.27) = 1 - \Phi(0.27) = 0.39$. A four-sigma pixel is found four times in ten.

## P3

(a)

| $k$ | $p_{(k)}$ | $kq/m$ | below? |
|---|---|---|---|
| 1 | 0.001 | 0.00625 | yes |
| 2 | 0.008 | 0.0125 | yes |
| 3 | 0.012 | 0.01875 | yes |
| 4 | 0.030 | 0.025 | no |
| 5 | 0.040 | 0.03125 | no |
| 6–8 | 0.2, 0.5, 0.9 | 0.0375, 0.04375, 0.05 | no |

The largest $k$ with $p_{(k)} \le kq/m$ is 3: reject the three smallest.

(b) Bonferroni threshold $0.05/8 = 0.00625$: only the first.

(c) With $p_{(4)} = 0.024 \le 0.025$ the largest such $k$ is 4, so four are rejected. Nothing changes for the fifth here ($0.040 > 0.03125$). The point of the question: in a step-up procedure the threshold applied to each hypothesis is $q\hat k/m$, which depends on all the p-values through $\hat k$. Had the fifth p-value been 0.031, it would have been rejected *only because* the fourth moved, since then $\hat k = 5$.

## P4

(a) $\log \Lambda = -\dfrac{n}{2\sigma^2}\big[(\bar F - \mu_1)^2 - (\bar F - \mu_0)^2\big] = \dfrac{n(\mu_1 - \mu_0)}{\sigma^2}\Big(\bar F - \dfrac{\mu_0 + \mu_1}{2}\Big)$, increasing in $\bar F$ because $\mu_1 > \mu_0$. Rejecting for large $\Lambda$ is rejecting for large $\bar F$.

(b) Under $H_0$, $\bar F \sim \mathcal N(1.0, \sigma^2/n)$: threshold $1.0 + 1.645 \times 0.25/\sqrt n$. Under $H_1$ the power is

$$P\Big(\bar F > 1.0 + 1.645\,\tfrac{\sigma}{\sqrt n}\Big) = \Phi\Big(\frac{0.3\sqrt n}{0.25} - 1.645\Big) = \Phi\big(1.2\sqrt n - 1.645\big) .$$

(c) $1.2\sqrt n - 1.645 \ge 0.8416$ gives $n \ge \big(2.4866/1.2\big)^2 = 4.29$: five frames, with power $\Phi(1.2\sqrt5 - 1.645) = \Phi(1.038) = 0.85$.

## P5

(a) $\mathbb E[E_1 E_2] = \mathbb E[E_1]\,\mathbb E[E_2] \le 1$ by independence, and the product is non-negative.

(b) $\mathbb E[1/P] = \int_0^1 u^{-1}\, du = \infty$. And $\mathbb E[\kappa P^{\kappa - 1}] = \int_0^1 \kappa u^{\kappa - 1}\, du = \big[u^\kappa\big]_0^1 = 1$.

(c) $\kappa = \tfrac12$ gives $E = \tfrac12 p^{-1/2}$: $2.24$ for $p = 0.05$ and $5.0$ for $p = 0.01$. Rejection at level 5 % needs $E \ge 20$, that is $p \le (1/40)^2 = 0.000625$. So $p = 0.01$ does not suffice. Converting a p-value into an e-value costs evidence; e-values are worth having when they are built directly, as likelihood ratios.

(d) $\mathbb E\big[\tfrac1m \sum_i E_i\big] = \tfrac1m \sum_i \mathbb E[E_i] \le 1$ by linearity, with no assumption on dependence.

For p-values the property required is super-uniformity, $P(\bar P \le u) \le u$, which is not preserved by averaging. Fix $u < \tfrac12$, let $P_1 = U$ be uniform and set $P_2 = 2u - U$ when $U \le 2u$ and $P_2 = U$ otherwise. $P_2$ is uniform (a reflection inside $[0, 2u]$), yet the average equals $u$ whenever $U \le 2u$, so $P(\bar P \le u) = 2u$. In general $2\bar P$ is a valid p-value and the factor 2 cannot be improved under arbitrary dependence. Even for independent uniforms the average fails for $u > \tfrac12$, where $P(\bar P \le u) = 1 - 2(1 - u)^2 > u$.

## P6

As in the notes, section 8. To be marked:

1. Statement, with the supermartingale non-negative and $c > 0$.
2. The telescoping identity $M_{\tau \wedge n} = M_0 + \sum_{k \le n} \mathbf 1\{\tau \ge k\}(M_k - M_{k-1})$.
3. **Stopping-time property:** $\{\tau \ge k\} = \{\tau \le k - 1\}^c \in \mathcal F_{k-1}$, so the indicator can be taken out of the conditional expectation.
4. Supermartingale property gives each term non-positive expectation; hence $\mathbb E[M_{\tau \wedge n}] \le \mathbb E[M_0]$.
5. **Non-negativity:** $c\,\mathbf 1\{\tau \le n\} \le M_{\tau \wedge n}$.
6. Limit $n \to \infty$ by continuity from below.

## P7

(a) Let $Z'$ be the $z$-statistic of the second $n$ observations, independent of $Z_n$ and standard normal. The sum over $2n$ observations is the sum of the two halves, so $Z_{2n} = (Z_n + Z')/\sqrt2$ and $\mathrm{Cov}(Z_n, Z_{2n}) = 1/\sqrt2$, both having unit variance.

(b) At least $0.05$ (the first look alone) and at most $0.10$ (union bound). The exact value, from the bivariate normal with correlation $0.707$, is $0.083$.

(c) Each look at level $0.025$: threshold $\Phi^{-1}(1 - 0.0125) = 2.24$. Conservative, because the looks are positively correlated and the union bound ignores the overlap; the exact common threshold for two equally spaced looks is about 2.18 (Pocock's boundary).

---

## C1

You fixed $n = 400$ in advance, so the Clopper–Pearson interval is valid: for 368 of 400, $[0.889, 0.945]$, which excludes 0.95.

Your colleague's stopping time depended on the data. Conditional on stopping "because it looked bad", the fixed-$n$ interval is biased towards bad-looking values and does not have 95 % coverage. They are entitled to a confidence sequence, which is valid at any data-dependent stopping time: with the uniform mixture of the notes, $[0.863, 0.960]$ at the same data, which contains 0.95.

Same data, different conclusions, and both are correct: the two procedures answer for different sets of things that could have happened. The fixed-$n$ analyst gave up the option to stop early and is paid with a narrower interval.

## C2

1. **Multiplicity (this week).** With 5120 tests at the 5 % level, 256 exclusions are expected when nothing is elevated. 430 is more than that, but "430 elevated pixels" is not the conclusion; after BH or Bonferroni the list would be much shorter.
2. **The interval is frame noise only (Weeks 1.1 and 1.3).** It contains nothing that was constant over the 20 frames: calibration coefficients, irradiance, band depth. A common calibration error moves all pixels together, and a band-specific one is amplified by about 70 in $F$. A pixel can be "significantly" above 1.0 because the whole image is biased.
3. **Pixels are not independent (Week 1.2).** Neighbouring pixels share errors, so the count of exclusions is far more variable than a binomial count, and the per-pixel p-values are not independent; BH's guarantee then needs positive dependence, and the realised false discovery proportion is erratic.

A fourth, if you found it: the background value 1.0 is itself an estimate with an uncertainty.

## C3

Under the null the statistic is $z = 1.25\,Z$ with $Z$ standard normal. The one-sided p-values $1 - \Phi(z)$ are no longer uniform: small values are over-represented, $P(p \le 0.05) = P(1.25\,Z > 1.645) = 1 - \Phi(1.316) = 0.094$ instead of $0.05$, and the excess grows in the tail: $P(p \le 0.001) = 1 - \Phi(2.472) = 0.0067$, almost seven times nominal. The histogram on background pixels rises towards zero (and, for a one-sided test, towards one as well) instead of being flat.

BH's guarantee assumes valid null p-values, so it is lost. Because BH works in the far tail, where the inflation is largest, the false discovery rate can exceed $q$ by a large factor. The remedy is not a different multiple-testing procedure but a correct noise model, which is why checking the p-value histogram on known-background pixels comes before any thresholding.
