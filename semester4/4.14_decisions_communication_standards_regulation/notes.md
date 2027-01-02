# Week 4.14 — Decisions, communication, standards, regulation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $S \in \{0, 1\}$ the state of a plot (1 = stressed), $\eta = P(S = 1 \mid \text{data})$; $c_\text{FN}$ the cost of leaving a stressed plot alone, $c_\text{FP}$ of irrigating a healthy one, both in excess of the right action; $c_D$ the price of deferring; $\alpha$, $\beta$ the false-alarm and miss probabilities of whoever decides after a deferral; $t = c_\text{FP}/(c_\text{FP} + c_\text{FN})$; $p$ a stated probability; $\hat F$, $m$ the estimate of $F$, $\sigma$ its standard uncertainty, $F_0$ a threshold; $\tilde\sigma^2$ the drop in variance brought by a measurement; $\phi$, $\Phi$ the standard normal density and distribution function.

**Every cost in this week is invented**, in arbitrary units, and so is the rule that low fluorescence means a plot needs water. The section on law reports what official texts say. **It is not legal advice.**

## 1. The problem

A map of $F$ with an uncertainty is finished when somebody can act on it. Three things are needed: a rule that turns a distribution and a statement of costs into an action, one action being "not yet"; an uncertainty that is right, because the rule trusts it; and a form of delivery that hands both to a person who did not make the map. Week 1.12 derived decision rules from a posterior, Week 3.7 the trade-off between errors and abstentions, Week 2.13 the control of a risk without a price. This week adds unequal costs and a fallible second opinion, the price of a wrong probability, the value of repeating a measurement whose errors are partly shared, and the written side: communication, standards and law.

## 2. Result 1: when to defer, under an explicit cost model

**Assumptions.** **A1** Each action $a$ has a known expected cost given $x$, $K_a(x) = \mathbb E[\text{cost of } a \mid x]$. **A2** Cases are decided one by one: no quota, costs add. **A3** The probabilities used are right (Result 2 removes this).

**Lemma.** The rule that takes, at every $x$, an action with the smallest $K_a(x)$ has the smallest expected total cost of all rules.

*Derivation.* A rule $a(\cdot)$ costs $\mathbb E[K_{a(X)}(X)] \ge \mathbb E[\min_a K_a(X)]$, with equality for the stated rule. Randomising gives an average of the $K_a(x)$, which is not below their minimum. $\qquad\blacksquare$

**Claim (a), two states.** Let deferring cost $c_D$ plus the errors made afterwards. Then

$$K_\text{irrigate} = (1 - \eta)c_\text{FP}, \qquad K_\text{leave} = \eta\,c_\text{FN}, \qquad K_\text{defer} = c_D + \eta\,\beta\,c_\text{FN} + (1 - \eta)\,\alpha\,c_\text{FP},$$

and deferring is the cheapest action exactly for $\eta_1 \le \eta \le \eta_2$ with

$$\eta_1 = \frac{c_D + \alpha c_\text{FP}}{(1 - \beta)c_\text{FN} + \alpha c_\text{FP}}, \qquad 1 - \eta_2 = \frac{c_D + \beta c_\text{FN}}{(1 - \alpha)c_\text{FP} + \beta c_\text{FN}} .$$

Below $\eta_1$ leave, above $\eta_2$ irrigate. If $\eta_1 > \eta_2$, never defer, and irrigate if $\eta > t$. For a perfect second decision ($\alpha = \beta = 0$) the interval is $c_D/c_\text{FN} \le \eta \le 1 - c_D/c_\text{FP}$, and it exists if and only if $c_D \le c_\text{FN}c_\text{FP}/(c_\text{FN} + c_\text{FP})$.

*Derivation.* By the lemma compare the three lines at each $\eta$. $K_\text{defer} \le K_\text{leave}$ reads $c_D + \alpha c_\text{FP} \le \eta\,[(1 - \beta)c_\text{FN} + \alpha c_\text{FP}]$, which is $\eta \ge \eta_1$. $K_\text{defer} \le K_\text{irrigate}$ reads $c_D + \eta\beta c_\text{FN} \le (1 - \eta)(1 - \alpha)c_\text{FP}$; with $\eta = 1 - (1 - \eta)$ this is $c_D + \beta c_\text{FN} \le (1 - \eta)[(1 - \alpha)c_\text{FP} + \beta c_\text{FN}]$, which is $\eta \le \eta_2$. $K_\text{irrigate} < K_\text{leave}$ reads $c_\text{FP} < \eta\,(c_\text{FP} + c_\text{FN})$. For $\alpha = \beta = 0$, $\eta_1 \le \eta_2$ means $c_D(1/c_\text{FN} + 1/c_\text{FP}) \le 1$. $\qquad\blacksquare$

**Claim (b), $K$ classes (Chow).** With cost 1 for any wrong class, 0 for the right one and $c$ for abstaining, answer the most probable class if $1 - \max_k\eta_k(x) \le c$, and abstain otherwise. *Derivation.* Answering $k$ costs $1 - \eta_k(x)$; the cheapest class is the most probable one; compare with $c$ by the lemma. $\qquad\blacksquare$ For two classes and equal costs, (a) gives the same: $c \le \eta \le 1 - c$.

**Claim (c), regression.** A reported value costs $k\,(a - F)^2$. Deferring costs $c_D$ and buys a second measurement with independent normal noise of standard deviation $s$; $F \mid x \sim \mathcal N(m, \sigma^2)$. Write $c = c_D/k$. Report $m$ now if

$$\frac{\sigma^4}{\sigma^2 + s^2} \le c, \qquad\text{that is}\qquad \sigma^2 \le \tfrac12\Big(c + \sqrt{c^2 + 4cs^2}\Big),$$

and defer otherwise. For $s \to 0$ the condition is $\sigma^2 \le c$.

*Derivation.* Reporting $a$ costs $k[\sigma^2 + (a - m)^2]$, smallest at $a = m$. After the second measurement the variance is $\sigma^2s^2/(\sigma^2 + s^2)$ whatever its outcome (Week 1.9), so deferring costs $c_D + k\sigma^2s^2/(\sigma^2 + s^2)$. The difference of the variances is $\sigma^4/(\sigma^2 + s^2)$. Setting it equal to $c$ gives $\sigma^4 - c\sigma^2 - cs^2 = 0$, whose positive root is the threshold; the left side increases with $\sigma^2$. $\qquad\blacksquare$ If a *given* predictor $f \ne m$ must be reported, its squared bias adds to $\sigma^2$ in the cost of reporting (Week 3.7).

**What it means.**

- **The threshold is computed, not tuned.** It contains the costs and the quality of the second decision, and nothing about the map. Two users of one map have different thresholds.
- **The centre of the interval is not $\tfrac12$.** It lies around $t$, where the two actions tie. A missed plot that costs more than three times an unneeded irrigation puts $t$ at 0.23.
- A fallible second decision moves both ends inwards: deferring then buys less.
- A2 fails if inspectors have limited time. Then rank the cases by $\min(K_\text{irrigate}, K_\text{leave}) - K_\text{defer}$ and defer the largest.

> **Why?** A colleague withholds all plots with $0.4 < \eta < 0.6$ "because these are the uncertain ones". For which costs is that the optimal rule, and what does it do with the costs of this week?

## 3. Result 2: what a wrong probability costs

The action is chosen with a stated $p$; the cost is paid at the frequency with which the state occurs among the cases that received the value $p$, $\eta = P(S = 1 \mid p)$. The **regret** is the cost paid minus the cost of the best action given $\eta$.

**Assumptions.** **B1** Expected costs are linear in $\eta$: $K_a(\eta) = u_a + v_a\eta$, as in Result 1(a). **B2** The user acts as Result 1 prescribes with $p$ in place of $\eta$.

**Claim.** (i) $0 \le \text{regret}(p) \le (\max_av_a - \min_av_a)\,\lvert p - \eta\rvert$, which for the costs of Result 1 is $(c_\text{FN} + c_\text{FP})\,\lvert p - \eta\rvert$. (ii) The expected regret is at most $(c_\text{FN} + c_\text{FP})\,\mathbb E\lvert p - \eta\rvert$: the cost scale times the calibration error. (iii) Without deferral, with $c_\text{FP} = t$ and $c_\text{FN} = 1 - t$, the regret averaged over $t$ uniform on $(0, 1)$ is $\tfrac12(p - \eta)^2$.

*Derivation.* (i) Let $a$ be best at $p$ and $b$ best at $\eta$. Then $K_a(\eta) - K_b(\eta) = [K_a(\eta) - K_a(p)] + [K_a(p) - K_b(p)] + [K_b(p) - K_b(\eta)]$. The middle bracket is $\le 0$. The others add to $(v_a - v_b)(\eta - p)$. The slopes are $-c_\text{FP}$ (irrigate), $c_\text{FN}$ (leave), and $\beta c_\text{FN} - \alpha c_\text{FP}$ (defer), which lies between them. (ii) Take expectations over $p$. (iii) $K_\text{leave} - K_\text{irrigate} = \eta(1 - t) - (1 - \eta)t = \eta - t$. The action chosen with $p$ differs from the best one only if $t$ lies between $p$ and $\eta$, and the regret is then $\lvert\eta - t\rvert$. Its integral over that range is $\tfrac12(p - \eta)^2$. $\qquad\blacksquare$

**What it means.**

- A wrong probability costs something only where it moves a case across a boundary. Hence the bound can be loose: 1.9 against 12.6 in the lab for a twofold overconfidence in the logit.
- (iii) says what the calibration part of the Brier score measures: twice the average regret over users with all possible cost ratios. A single user should compute his own.
- **Zero calibration error means zero regret relative to rules that use $p$ only.** It does not make $p$ informative: a map that states the base rate everywhere has no regret of this kind and distinguishes nothing.
- **The report shows the believed cost.** In the lab the overconfident user expects 5.1 and pays 9.1; with right probabilities he would pay 7.2. Only outcomes reveal the difference.
- **Regression.** With a stated standard deviation $\kappa\sigma$ and the rule "$\kappa^2\sigma^2 \le c$", the regret of a case is $\lvert\sigma^2 - c\rvert$ where $\sigma^2$ lies between $c$ and $c/\kappa^2$, and zero elsewhere. For $\kappa = \tfrac12$ the lab's option to abstain keeps a third of its value.

## 4. Result 3: the value of one more measurement

Week 1.12 defined the expected value of sample information (EVSI) and showed that it lies between zero and the value of perfect information. Here it is computed.

**Assumptions.** **V1** $F \sim \mathcal N(m, \sigma^2)$ now, and jointly normal with the new data. **V2** Two actions.

**Claim (a).** The mean after the measurement, seen from now, is $m' \sim \mathcal N(m, \tilde\sigma^2)$ with $\tilde\sigma^2 = \sigma^2 - \sigma'^2$, $\sigma'$ the standard deviation afterwards.

*Derivation.* By the law of total variance $\sigma^2 = \mathbb E[\mathbb V(F \mid y)] + \mathbb V[\mathbb E(F \mid y)]$. In the jointly normal case the first term is the constant $\sigma'^2$ and $m'$ is linear in $y$, hence normal; its mean is $m$. $\qquad\blacksquare$

**Claim (b), linear loss.** If leaving costs $b\,(F_0 - F)$ more than irrigating (negative where $F > F_0$), then

$$\text{EVSI} = b\,\tilde\sigma\,\Psi(u), \qquad \Psi(u) = \phi(u) - u\,\Phi(-u), \qquad u = \lvert m - F_0\rvert/\tilde\sigma .$$

*Derivation.* Take $m \ge F_0$, so that leaving is best now. After the measurement the action changes if $m' < F_0$, and the gain is then $b(F_0 - m')$. With $m' = m - \tilde\sigma Z$: $\text{EVSI} = b\,\mathbb E(F_0 - m + \tilde\sigma Z)_+ = b\tilde\sigma\,\mathbb E(Z - u)_+ = b\tilde\sigma\int_u^\infty(z - u)\phi(z)\,dz = b\tilde\sigma[\phi(u) - u\Phi(-u)]$, using $\int_u^\infty z\phi = \phi(u)$. The case $m < F_0$ is its mirror image. $\qquad\blacksquare$

**Claim (c), cost table.** With $S = \mathbf 1\{F < F_0\}$, the user irrigates after the measurement if $m' < m_t$, $m_t = F_0 - \sigma'\,\Phi^{-1}(t)$. The expected cost after it is $c_\text{FP}P(F \ge F_0,\ m' < m_t) + c_\text{FN}P(F < F_0,\ m' \ge m_t)$, a bivariate normal probability with correlation $\tilde\sigma/\sigma$; EVSI is the cost now minus this. *Derivation.* $\eta' = \Phi((F_0 - m')/\sigma') > t$ is $m' < m_t$. $\mathrm{Cov}(F, m') = \mathbb V[m'] = \tilde\sigma^2$, because $F - m'$ is uncorrelated with $m'$. $\qquad\blacksquare$

**Claim (d), shared errors.** Let $y_1 = F + C + R_1$ and a repeat $y_2 = F + C + R_2$, with independent normal $C$ (variance $\sigma_c^2$, for example the calibration) and $R_i$ ($\sigma_r^2$), and a flat prior on $F$. Then $\tilde\sigma^2 = \sigma_r^2/2$; after infinitely many repeats it is $\sigma_r^2$.

*Derivation.* Let $X = F + C$. The data depend on $F$ and $C$ through $X$ only. With a flat prior on $F$, $X$ is flat too and independent of $C$; so $X \mid y_1, \dots, y_n \sim \mathcal N(\bar y, \sigma_r^2/n)$, $C$ keeps its variance, and $F = X - C$ has variance $\sigma_c^2 + \sigma_r^2/n$. Subtract from $\sigma_c^2 + \sigma_r^2$. $\qquad\blacksquare$

**What it means.**

- **A repeat has value only through the errors it redraws.** A budget that gives one total invites the belief $\tilde\sigma^2 = \sigma^2/2$. In the worked example that belief values a second flight at 5.1; its value is 0.6.
- EVSI falls fast with the distance from the boundary: $\Psi(0) = 0.399$, $\Psi(1) = 0.083$, $\Psi(2) = 0.0085$. Measure again near a boundary that matters, not simply where $\sigma$ is largest.
- "Measure again" is the deferral of Result 1 with a price that depends on the case. It replaces $c_D$ by $c_M$ plus the expected cost afterwards.
- A measurement that removes a *shared* error is paid once and serves all plots: its value is the sum over plots. Expected costs add whatever the correlation; the spread of the total does not (lab B5).

> **Why?** A user receives plot values of $F$ and one total standard uncertainty per plot. Name two decisions for which that is enough and two for which it is not.

## 5. A datasheet that lets the user decide

Results 1 to 3 state what has to be delivered: a distribution per plot (for $\eta$), evidence that it is calibrated, and the split of the uncertainty by what is shared with what. Mittaz, Merchant & Woolliams recommend for satellite products that each *effect* be listed with the quantity it acts on, its size, its sensitivity coefficient, and the form and scale of its error correlation over elements, lines, images and channels; they observe that a full covariance matrix cannot be shipped and that it must be parameterised. `obsarray` implements this idea: one variable per effect, and the correlation form (`random`, `systematic`, or a matrix) per dimension in the attributes.

The lab's table for the plot map (assumed values, stand-in data), medians in the units of $F$:

| Effect | $u(F)$ | Bands | Plots | Redrawn by a repeat |
|---|---|---|---|---|
| noise | 0.033 | independent | independent | yes |
| flat-field residual | 0.055 | independent | independent | yes |
| drift of the light | 0.10 | independent | exponential, 3 plots | yes |
| band calibration | 0.22 | independent | common | no |
| spectrometer scale | 0.021 | common | common | no |
| band depth | 0.10 | – | common | no |
| total | 0.27 | | | |

The mean over the 80 plots has $u = 0.25$. Dividing the total by $\sqrt{80}$ gives 0.030, eight times too small. A datasheet also states what no number does: the measurand, the purpose, uses that are excluded, the conditions of the validation, and what was assumed.

## 6. Communicating uncertainty: what the evidence says

How each source was read is stated, because a summary of a summary is weak evidence.

| Finding | Source | Read |
|---|---|---|
| In a simulated road-salting task, adding the probability of frost to the forecast improved decisions, more than lowering the rate of false alarms did; 354 students analysed | LeClerc & Joslyn, Risk Analysis 35 (2015) | author copy |
| In a related series, uncertainty estimates improved decisions and trust; a recommendation alone did no better than the bare forecast | Joslyn & LeClerc, J. Exp. Psychol. Applied 18 (2012) | conference abstract of 2011 only |
| Numeric ranges lowered trust in a number little or not at all; verbal hedges lowered it clearly. Five studies, 5780 participants, mostly in the UK, news topics, trust measured at once | van der Bles et al., PNAS 117 (2020) | full text |
| The widening border of a hurricane cone is read as a growing storm by many; single ensemble tracks are over-weighted by those whose location one happens to cross | Padilla, Ruginski & Creem-Regehr, Cogn. Research 2:40 (2017) | full text |
| Map encodings, 44 user studies: saturation works poorly; colour value and transparency better; side-by-side and overlaid displays mostly without clear difference; preference often disagrees with performance; methods not standardised | Kinkeldey, MacEachren & Schiewe, Cartographic Journal 51 (2014) | repository copy |
| A sister review deals with the effect on decisions | Kinkeldey et al., Cartogr. Geogr. Inf. Sci. 44 (2017) | abstract only: findings not quoted |

None of these studied maps of fluorescence or farmers, and outside the study on news the participants were mostly students. What follows for a product is therefore advice, partly derived and partly empirical:

1. **Give the probability of the event the user acts on**, $P(F < F_0)$ for *his* $F_0$, next to the estimate. By Result 1 it is what the rule needs. The salting task shows the tie to costs: salting costs 1000 in any case, a missed frost 5000. In excess of the right action, $c_\text{FP} = 1000$ and $c_\text{FN} = 5000 - 1000$, so $t = 0.20$: act above a probability of 20 %.
2. **Numbers and ranges, not adjectives.** Say what the range is (one standard uncertainty, 95 %).
3. **Do not mask by significance.** "Irrigate only where the 95 % interval lies below $F_0$" is a decision with hidden costs. In the lab it is the most expensive of the six policies compared, although it uses the full uncertainty.
4. **Say what is shared.** A map of $u(F)$ looks as if every plot had its own error. Two or three maps drawn from the full covariance show that the whole field moves together (with the caution about single ensemble members above).
5. **Test it on decisions.** A human-centred evaluation assigns users at random to formats (one of them without uncertainty), gives them costs and outcomes, and compares the expected cost of their choices with that of the optimal rule. The participant is the unit, not the trial. Asking which map they like measures something else.

## 7. Standards and law, as consulted on 2 January 2027

**How it was read.** Through a web-reading tool that returns extracts, in part from stored copies some weeks old. EUR-Lex itself returned index pages or a truncated text. Read the articles yourself before relying on a word of this. **This is not legal advice.**

- **The Act.** Regulation (EU) 2024/1689 (AI Act), amended by Regulation (EU) 2026/1744 of 8 July 2026 (the "Digital Omnibus on AI"), published on 24 July 2026 and in force from 27 July 2026. Read: the Council's English text PE-CONS 30/26 REV 1 and the Official Journal text as mirrored by the Spanish state gazette; Articles 2, 13, 15 and Annex III on the Commission's AI Act Service Desk (consolidated as at 27 July 2026). A corrigendum of 29 September 2026 was seen only as a third-party copy; it changes one phrase of the German version, not a date.
- **Dates that moved.** Articles 13 and 15 belong to Chapter III, Section 2, and bind *high-risk* AI systems. Amended Article 113: they apply from **2 December 2027** to the systems of Article 6(2) and Annex III, and from **2 August 2028** to those of Article 6(1) and Annex I. For Annex III the date had been 2 August 2026 (taken from a law firm's summary). Amended Article 111(2): systems on the market before that date are covered only after a significant change of design, and those used by public authorities must comply by 2 August 2030. On this date, then, neither article is applicable yet. The text of both is not marked as amended.
- **Article 13** (transparency towards deployers). The system must be transparent enough for its output to be interpreted and used properly, and come with instructions for use. Paragraph 3 lists their content: provider; intended purpose; accuracy, its metrics, robustness, and the circumstances that affect them; foreseeable misuse that creates risks; input data; help in interpreting the output; human oversight; maintenance; logs.
- **Article 15** (accuracy, robustness, cybersecurity). An appropriate and consistent level over the life cycle; levels and metrics of accuracy declared in the instructions (paragraph 3); resilience to errors. Paragraph 2 has the Commission encourage benchmarks and measurement methods together with metrology and benchmarking authorities.
- **What is not there.** The words "uncertainty" and "confidence" do not occur in the operative text of either article. A declared accuracy is one number about the past; it is not a statement about this pixel. Stating the uncertainty per plot is good metrology, and a natural way of helping a user interpret an output; that the articles demand it cannot be read from their wording.
- **Is a fluorescence map concerned?** The eight areas of Annex III, as summarised on the Service Desk, do not name agriculture or Earth observation; the area "critical infrastructure" concerns safety components, including those of water supply. Article 2(6) excludes systems developed and put into service solely for scientific research. Whether a product is an AI system at all, and whether it is high-risk, depends on definitions not examined here. The lab uses the list of Article 13(3) as a checklist because it is a good one.
- **Harmonised standards (CEN-CENELEC).** According to the Commission's page (updated 25 November 2026) one reference has been published, that of the quality-management standard EN 18286, by Implementing Decision (EU) 2026/2274 of 12 October 2026. Standards on accuracy, robustness and transparency are among those requested, without a published reference. The decision's text could not be read.
- **ISO/IEC TS 6254:2025**, objectives and approaches for explainability and interpretability of ML models and AI systems; first edition, September 2025. Read: catalogue page and preview. It organises objectives by stakeholder, considerations by life-cycle stage, and a taxonomy of methods (empirical, post hoc, inherently interpretable, architecture-driven, data explanation). The body is sold and was **not read**; no requirement is quoted from it.
- **ISO/IEC TS 25223**, guidance and requirements for uncertainty quantification in AI systems: a registered project (stage 20.00 on the ISO page), **not published**. Nothing can conform to it yet.

## 8. Worked example

Costs $c_\text{FN} = 100$, $c_\text{FP} = 30$, $c_D = 8$ (invented).

1. **Interval.** $t = 30/130 = 0.231$. Perfect second decision: defer for $0.08 \le \eta \le 1 - 8/30 = 0.733$; it pays up to $c_D = 3000/130 = 23.1$. With $\alpha = \beta = 0.1$: $\eta_1 = 11/93 = 0.118$, $\eta_2 = 1 - 18/37 = 0.514$.
2. **In units of $F$.** $\sigma_r = 0.12$, $\sigma_c = 0.24$, $\sigma = 0.268$, $F_0 = 1.1$. Defer for $0.93 \le m \le 1.48$; the two actions tie at $m = 1.30$, not at 1.1.
3. **Regression.** $c = 0.09$. Perfect second measurement: report if $\sigma \le 0.3$. With $s = 0.3$: $\sigma^2 \le \tfrac12(0.09 + 0.201) = 0.146$, $\sigma \le 0.38$.
4. **Miscalibration.** $m = 1.4$: $\eta = \Phi(-1.118) = 0.132$, so defer at 8 (leaving costs 13.2). With half the uncertainty stated, $p = 0.013$: leave. Regret 5.2; the bound of Result 2(i) is $130 \times 0.119 = 15.5$.
5. **Second flight, same plot.** Believed $\tilde\sigma = 0.190$, EVSI 5.1. Actual $\tilde\sigma = 0.12/\sqrt2 = 0.085$, EVSI 0.62. A panel that reads the shared error to 0.06: $\tilde\sigma = 0.24^2/\sqrt{0.24^2 + 0.06^2} = 0.233$, EVSI 8.1.
6. **The map (lab, stand-in, expected cost of 80 plots).** Ignoring the uncertainty 1160; cost rule 955; with second flights at 2 per plot 948; with one panel visit at 150 first, 673.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| A1: the costs are known | Ask for the probability at which the user would act; it gives $t$. Report the range of costs for which the action stays the same |
| A2: cases are separate | Limited inspectors: rank by gain. Risk-averse users: the spread of the total matters, and with it the correlation (Week 1.12) |
| A3: $p$ is right | Regret up to the bound, and a believed cost that is too low if overconfident |
| B1: $\eta$ sums up the state | If damage grows with the deficit of $F$, use the linear loss of Result 3(b) |
| V1: normal and known $\sigma$ | Simulate: draw $F$, the new data, act, pay |
| (d): what is shared is known | The value of a repeat is wrong in either direction |
| No cost can be named at all | Control a risk instead (Week 2.13); the choice of the risk level then hides the cost |

## 10. Common misconceptions

1. *"Uncertain means defer."* Defer where the action is in doubt and waiting is cheap. An uncertain plot far from the boundary needs no second look.
2. *"We did not use costs."* A threshold of 0.5 uses equal ones, and a 95 % criterion for irrigating extremely unequal ones.
3. *"Flying again halves the variance."* It halves the part that is redrawn.
4. *"A calibrated map is a useful map."* Calibration removes regret, not ignorance.
5. *"The AI Act requires uncertainty maps."* It requires, of high-risk systems and from the dates above, declared accuracy and usable instructions.
6. *"Users cannot handle probabilities."* In the salting experiments students decided better with them than without. Other users and other tasks need their own test.

## 11. Further reading and its place

Tuia et al. review AI for Earth observation and give user-centric approaches and ethics their own parts; He et al. sort methods of uncertainty quantification for deep networks by the source of the uncertainty. Both were consulted for this week at the level of the abstract. Weeks 4.10 to 4.13 treat uncertainty and evaluation of language and foundation models.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Deferral | $\dfrac{c_D + \alpha c_\text{FP}}{(1 - \beta)c_\text{FN} + \alpha c_\text{FP}} \le \eta \le 1 - \dfrac{c_D + \beta c_\text{FN}}{(1 - \alpha)c_\text{FP} + \beta c_\text{FN}}$ | known costs, right $\eta$ |
| Regression | report iff $\sigma^4/(\sigma^2 + s^2) \le c_D/k$ | normal posterior, mean reported |
| Miscalibration | regret $\le (c_\text{FN} + c_\text{FP})\,\mathbb E\lvert p - \eta\rvert$; over uniform $t$: $\tfrac12\mathbb E(p - \eta)^2$ | costs linear in $\eta$; no deferral for the second |
| Value of a measurement | $b\tilde\sigma\Psi(\lvert m - F_0\rvert/\tilde\sigma)$, $\tilde\sigma^2 = \sigma^2 - \sigma'^2$ | joint normality, linear loss |
| Repeat | $\tilde\sigma^2 = \sigma_r^2/2$ | shared error, flat prior |

- Reject option: Chow, IEEE Transactions on Information Theory 16 (1970). Value of sample information with linear loss: Raiffa & Schlaifer, *Applied Statistical Decision Theory* (1961). Proper scores as mixtures over cost ratios: Schervish, "A general method for comparing probability assessors", Annals of Statistics 17 (1989).
- Effects tables: Mittaz, Merchant & Woolliams, Metrologia 56 (2019) 032002.
- Official pages: [AI Act Service Desk, Article 13](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-13), [Article 15](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-15); [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj), read as [PE-CONS 30/26 REV 1](https://data.consilium.europa.eu/doc/document/PE-30-2026-REV-1/en/pdf) and [OJ copy, in Spanish](https://www.boe.es/doue/2026/1744/L00001-00041.pdf); [standardisation](https://digital-strategy.ec.europa.eu/en/policies/ai-act-standardisation); [TS 6254](https://www.iso.org/standard/82148.html); [TS 25223](https://www.iso.org/standard/89475.html).
- Evidence on communication: [van der Bles et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149229), [Padilla et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5626802), [LeClerc & Joslyn](https://www.stat.berkeley.edu/~aldous/157/Papers/leclerk.pdf).
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab) in this folder.
