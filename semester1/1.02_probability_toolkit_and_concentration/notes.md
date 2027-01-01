# Week 1.2 — Probability toolkit and concentration

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

## 1. The problem

Every lab in this course ends with a claim of the form "this interval covers the truth 95 % of the time", checked on a finite number of simulated or real cases. The check is itself a measurement with an uncertainty. This week builds the tools to state that uncertainty without approximation: how far can an observed frequency be from the true probability, with what probability, for a given sample size? The answers become the tolerances of every automated test in the repository.

Along the way come the three pieces of probability that later weeks lean on: conditional expectation as a projection, martingales, and the Chernoff method.

## 2. Probability spaces at working level

A probability space is a triple $(\Omega, \mathcal F, P)$: outcomes, a $\sigma$-algebra of events (closed under complement and countable union), and a measure satisfying the axioms of Week 1.1. A random variable is a function $X: \Omega \to \mathbb R$ for which every event $\{X \le x\}$ belongs to $\mathcal F$.

The one idea worth keeping from measure theory is that **a sub-$\sigma$-algebra $\mathcal G \subseteq \mathcal F$ represents information**: the set of events whose occurrence you can decide. "$Z$ is $\mathcal G$-measurable" means that $Z$ can be computed from that information. A growing family $\mathcal F_0 \subseteq \mathcal F_1 \subseteq \dots$ (a filtration) represents information arriving over time.

## 3. Conditional expectation is a projection

Let $X$ have finite variance. The space $L^2$ of such variables is a Hilbert space with inner product $\langle X, Y\rangle = \mathbb E[XY]$, and the $\mathcal G$-measurable variables form a closed subspace.

**Definition.** $\mathbb E[X \mid \mathcal G]$ is the orthogonal projection of $X$ onto that subspace: the $\mathcal G$-measurable $Z$ minimising $\mathbb E[(X - Z)^2]$. Equivalently, it is the $\mathcal G$-measurable $Z$ with

$$\mathbb E[(X - Z)\,W] = 0 \quad \text{for every bounded } \mathcal G\text{-measurable } W .$$

With $W = \mathbf 1_G$ this is the textbook definition $\int_G Z\, dP = \int_G X\, dP$ for all $G \in \mathcal G$.

Three consequences follow from the geometry.

1. **Taking out what is known.** If $W$ is $\mathcal G$-measurable, $\mathbb E[WX \mid \mathcal G] = W\,\mathbb E[X \mid \mathcal G]$.
2. **Tower property.** For $\mathcal H \subseteq \mathcal G$, $\mathbb E\big[\mathbb E[X \mid \mathcal G] \mid \mathcal H\big] = \mathbb E[X \mid \mathcal H]$: projecting onto a subspace and then onto a smaller one inside it is the same as projecting onto the smaller one directly. With $\mathcal H$ trivial, $\mathbb E[\mathbb E[X \mid \mathcal G]] = \mathbb E[X]$.
3. **Total variance is Pythagoras.** $X - \mathbb E X = \big(X - \mathbb E[X \mid \mathcal G]\big) + \big(\mathbb E[X \mid \mathcal G] - \mathbb E X\big)$, and the two terms are orthogonal, so

   $$\mathbb V[X] = \mathbb E\big[\mathbb V[X \mid \mathcal G]\big] + \mathbb V\big[\mathbb E[X \mid \mathcal G]\big] .$$

   The aleatoric–epistemic split of Week 1.1 is the decomposition of a vector into its component in a subspace and the residual.

> **Why?** In consequence 3, which property of the projection makes the cross term vanish?

## 4. Martingales

A sequence $(M_n)$ adapted to a filtration $(\mathcal F_n)$ is a **martingale** if $\mathbb E[M_n \mid \mathcal F_{n-1}] = M_{n-1}$, and a **supermartingale** if the equality is replaced by $\le$. In words: given everything seen so far, the expected next value is the current one.

Two examples carry most of the weight later.

- **Centred sums.** For independent $X_i$ with means $\mu_i$, $M_n = \sum_{i \le n} (X_i - \mu_i)$.
- **Likelihood ratios.** If the data are drawn from density $p$ and $q$ is any other density, $L_n = \prod_{i \le n} q(X_i)/p(X_i)$ is a martingale under $p$ with $\mathbb E[L_n] = 1$ (problem P6). Week 1.4 turns this into tests that remain valid under continuous monitoring.

A martingale needs no independence, only the conditional-mean property. That is why results proved for martingales cover sequential, adaptive data collection.

## 5. From Markov to Chernoff

**Markov.** For $X \ge 0$ and $t > 0$: $P(X \ge t) \le \mathbb E[X]/t$, because $t\,\mathbf 1\{X \ge t\} \le X$ pointwise.

**Chebyshev.** Apply Markov to $(X - \mu)^2$: $P(|X - \mu| \ge t) \le \sigma^2/t^2$.

**Chernoff method.** Apply Markov to $e^{sX}$ for $s > 0$ and optimise:

$$P(X \ge t) = P(e^{sX} \ge e^{st}) \le \inf_{s > 0} e^{-st}\, \mathbb E[e^{sX}] .$$

Chebyshev uses the second moment and gives a tail that falls as $1/t^2$. Chernoff uses the whole moment generating function and gives exponential tails. Everything below is the Chernoff method plus a bound on $\mathbb E[e^{sX}]$.

## 6. Result 1: Hoeffding's inequality

**Lemma (Hoeffding).** If $\mathbb E[X] = 0$ and $a \le X \le b$, then $\mathbb E[e^{sX}] \le \exp\big(s^2 (b - a)^2 / 8\big)$ for all real $s$.

*Proof.* The function $x \mapsto e^{sx}$ is convex, so on $[a, b]$ it lies below its chord:

$$e^{sx} \le \frac{b - x}{b - a}\, e^{sa} + \frac{x - a}{b - a}\, e^{sb} .$$

Take expectations and use $\mathbb E[X] = 0$:

$$\mathbb E[e^{sX}] \le \frac{b\, e^{sa} - a\, e^{sb}}{b - a} .$$

Put $h = s(b - a)$ and $p = -a/(b - a) \in [0, 1]$. The right side equals $e^{\phi(h)}$ with $\phi(h) = -hp + \log(1 - p + p e^{h})$. Then $\phi(0) = 0$, $\phi'(0) = 0$, and

$$\phi''(h) = \tau(1 - \tau) \le \tfrac14, \qquad \tau = \frac{p e^{h}}{1 - p + p e^{h}} \in [0, 1] .$$

By Taylor's theorem with remainder, $\phi(h) \le h^2/8 = s^2 (b - a)^2/8$. $\qquad\blacksquare$

**Theorem (Hoeffding).** Let $X_1, \dots, X_n$ be independent with $a_i \le X_i \le b_i$, and $S = \sum_i (X_i - \mathbb E X_i)$. Then for $t > 0$

$$P(S \ge t) \le \exp\!\left(-\frac{2t^2}{\sum_i (b_i - a_i)^2}\right) .$$

*Proof.* Chernoff, independence, then the lemma:

$$P(S \ge t) \le e^{-st} \prod_i \mathbb E\big[e^{s(X_i - \mathbb E X_i)}\big] \le \exp\!\Big(-st + \tfrac{s^2}{8} \sum_i (b_i - a_i)^2\Big) .$$

The exponent is a quadratic in $s$, minimised at $s = 4t / \sum_i (b_i - a_i)^2$, which gives the claim. $\qquad\blacksquare$

**For a mean.** With a common range $[a, b]$ and $\bar X = \frac1n \sum X_i$, applying the theorem to $X$ and to $-X$:

$$P(|\bar X - \mu| \ge \varepsilon) \le 2 \exp\!\left(-\frac{2 n \varepsilon^2}{(b - a)^2}\right), \qquad \text{so with probability at least } 1 - \alpha: \quad |\bar X - \mu| \le (b - a) \sqrt{\frac{\log(2/\alpha)}{2n}} .$$

This holds for every $n$ and every distribution on $[a, b]$. No limit is taken and nothing is assumed about shape.

> **Why?** Where exactly was independence used? Which line would survive if the $X_i$ were only martingale differences?

**Azuma–Hoeffding.** The same argument, conditioning one step at a time, gives for a martingale with bounded increments $|M_i - M_{i-1}| \le c_i$: $P(M_n - M_0 \ge t) \le \exp\big(-t^2 / (2 \sum_i c_i^2)\big)$.

## 7. Result 2: using the variance (Bernstein)

Hoeffding uses only the range. A coverage indicator with $p = 0.95$ has range 1 but variance $0.0475$, far below the worst case $0.25$. Bernstein's inequality uses both: for independent $X_i$ with variance $\sigma^2$ and $|X_i - \mu| \le b$,

$$P(\bar X - \mu \ge t) \le \exp\!\left(-\frac{n t^2}{2\sigma^2 + \tfrac23 b\, t}\right) .$$

For small $t$ the exponent is $n t^2 / 2\sigma^2$, the Gaussian rate with the true variance. The price is that $\sigma^2$ must be known or bounded.

## 8. Result 3: the exact interval for a proportion (Clopper–Pearson)

For $K \sim \mathrm{Bin}(n, p)$ and an observed $k$, collect every $p$ that a two-sided level-$\alpha$ test would not reject:

$$C(k) = \big\{ p : P_p(K \ge k) > \alpha/2 \ \text{ and } \ P_p(K \le k) > \alpha/2 \big\} .$$

By construction $P_p\big(p \in C(K)\big) \ge 1 - \alpha$ for **every** $p$ and $n$: the coverage is guaranteed, and because $K$ is discrete it is usually somewhat above $1 - \alpha$.

The endpoints have a closed form. The binomial tail is a regularised incomplete beta function,

$$P_p(K \ge k) = \frac{n!}{(k - 1)!\,(n - k)!} \int_0^p t^{k - 1} (1 - t)^{n - k}\, dt,$$

that is, the distribution function of a $\mathrm{Beta}(k, n - k + 1)$ variable at $p$ (problem P4 proves it by differentiating with respect to $p$). Hence

$$p_\text{lo} = B^{-1}\big(\alpha/2;\ k,\ n - k + 1\big), \qquad p_\text{hi} = B^{-1}\big(1 - \alpha/2;\ k + 1,\ n - k\big),$$

with $p_\text{lo} = 0$ for $k = 0$ and $p_\text{hi} = 1$ for $k = n$.

## 9. Result 4: the whole distribution function at once (DKW)

Let $F_n$ be the empirical distribution function of $n$ independent draws from $F$. The Dvoretzky–Kiefer–Wolfowitz inequality, with Massart's constant, states

$$P\Big(\sup_x |F_n(x) - F(x)| > \varepsilon\Big) \le 2 e^{-2 n \varepsilon^2} \quad \text{for all } n \text{ and } \varepsilon > 0 .$$

The bound has the same form as Hoeffding's for a single proportion, yet it holds simultaneously for all $x$. It gives a confidence band of half-width $\sqrt{\log(2/\alpha)/(2n)}$ around the whole empirical distribution function. Its use in this course: checking that probability integral transform values are uniform, which is a statement about coverage at every level at once (Weeks 1.11 and 2.8).

## 10. Worked example: how sure is a coverage check?

**One check.** $n = 4000$ independent cases, 3800 covered, $\hat p = 0.95$.

| Method | Half-width | Guarantee |
|---|---|---|
| Normal approximation (Wald) | 0.0068 | asymptotic only |
| Clopper–Pearson | 0.0069 | coverage $\ge 95\,\%$ for all $n$, $p$ |
| Bernstein, $\sigma^2 = 0.0475$ | 0.0097 | all $n$; needs $\sigma^2$ |
| Hoeffding | 0.0215 | all $n$, any distribution on $[0, 1]$ |

At this sample size the normal approximation and the exact interval agree. At small $n$ they do not: for $n = 100$ and $p = 0.95$ the true coverage of the nominal 95 % Wald interval is 87.8 %, of Clopper–Pearson 98.3 %, of Hoeffding above 99.99 %.

**Sample size.** To distinguish a true coverage of 0.93 from the nominal 0.95 with a two-sided 5 % test and 80 % power, the normal approximation gives

$$n \approx \left(\frac{z_{0.975} \sqrt{p_0 (1 - p_0)} + z_{0.80} \sqrt{p_1 (1 - p_1)}}{p_0 - p_1}\right)^2 = \left(\frac{1.960 \times 0.2179 + 0.8416 \times 0.2551}{0.02}\right)^2 \approx 1030 .$$

A deviation half as large needs four times as many cases. A coverage check with a few hundred cases cannot see a two-point shortfall.

**Tolerances for automated tests.** A test at level 0.05 fails one run in twenty by chance even when the code is right. The course therefore tests at $\alpha = 0.001$ with the Clopper–Pearson interval; by the union bound, a suite of 50 such checks raises a false alarm with probability at most 5 %. The cost is power: a stricter level needs more simulated cases to detect the same defect.

**Dependence.** All of the above assumes independent cases. Take 4000 indicators in 80 blocks of 50, with correlation 0.20 between indicators in the same block. The variance of the observed frequency is inflated by the design effect $1 + (m - 1)\rho = 1 + 49 \times 0.204 = 11.0$, so the 4000 cases carry the information of 364 independent ones. In simulation, the naive Clopper–Pearson interval then contains the true coverage 45 % of the time instead of 95 %. Treating the 80 block means as the independent units restores it to about 91 %.

> **Why?** The block-level interval still falls short of 95 %. Name one reason, given that block means of indicators near 0.95 are far from normally distributed.

## 11. What breaks, and common misconceptions

| Assumption dropped | Consequence |
|---|---|
| Independence | All four intervals are too narrow by the square root of the design effect. Use blocks as units, or the martingale versions if the dependence is sequential |
| Boundedness | Hoeffding and Bernstein do not apply; heavy tails need other tools (median of means, or a bounded transformation such as an indicator) |
| Fixed sample size | Looking at the data and stopping when the interval looks good invalidates all of them. Week 1.4 |
| Identical distribution | Hoeffding survives (the ranges may differ). Clopper–Pearson does not: a sum of non-identical indicators is not binomial, though it is less variable than the binomial with the same mean |

1. *"Distribution-free means assumption-free."* Hoeffding assumes independence and a known range.
2. *"The Wald interval is fine for proportions."* Not near 0 or 1 at moderate $n$, which is exactly where coverage lives.
3. *"With 4000 pixels my coverage estimate is good to 0.7 %."* Only if the pixels are independent.
4. *"A test that fails sometimes is a flaky test."* A test at level $\alpha$ fails with probability $\alpha$ by design. Choose $\alpha$ for the suite, not per test.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Conditional expectation | $L^2$ projection onto $\mathcal G$-measurable variables | finite variance |
| Total variance | $\mathbb V[X] = \mathbb E\,\mathbb V[X \mid \mathcal G] + \mathbb V\,\mathbb E[X \mid \mathcal G]$ | orthogonality of the projection |
| Chernoff | $P(X \ge t) \le \inf_s e^{-st}\, \mathbb E\, e^{sX}$ | Markov |
| Hoeffding | $P(\lvert\bar X - \mu\rvert \ge \varepsilon) \le 2 e^{-2n\varepsilon^2/(b-a)^2}$ | independent, bounded |
| Bernstein | exponent $n t^2 / (2\sigma^2 + \tfrac23 b t)$ | independent, bounded, variance |
| Clopper–Pearson | beta quantiles; coverage $\ge 1 - \alpha$ | binomial count |
| DKW | $P(\sup \lvert F_n - F\rvert > \varepsilon) \le 2e^{-2n\varepsilon^2}$ | independent draws |

- Hoeffding's lemma and inequality: Vershynin, *High-Dimensional Probability*, section 2.2; Boucheron, Lugosi & Massart, *Concentration Inequalities*, section 2.6. Bernstein: Vershynin, section 2.8.
- Conditional expectation as projection: Williams, *Probability with Martingales*, chapter 9.
- Clopper–Pearson: Clopper & Pearson, Biometrika 26 (1934); the coverage figures for the Wald interval are in Brown, Cai & DasGupta, Statistical Science 16 (2001).
- DKW with the tight constant: Massart, Annals of Probability 18 (1990).
- Numbers of section 10: `tests/test_solutions.py` in this folder.
