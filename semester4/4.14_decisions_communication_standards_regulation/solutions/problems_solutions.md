# Solutions — Week 4.14

All costs are invented.

## P1

(a) $t = 40/100 = 0.40$.

(b) $10/60 = 0.167$ to $1 - 10/40 = 0.75$. Largest price: $60 \times 40/100 = 24$.

(c) $\alpha c_\text{FP} = 2$, $\beta c_\text{FN} = 3$: $\eta_1 = (10 + 2)/(57 + 2) = 0.203$; $\eta_2 = 1 - (10 + 3)/(38 + 3) = 1 - 13/41 = 0.683$.

(d) At $\eta = 0.70$: the user of (b) defers (below 0.75), the user of (c) irrigates (above 0.683), the user with the week's costs defers (between 0.08 and 0.733). Same map, same number, different right actions.

## P2

(a) Assumptions: the expected cost of each action given $x$ is known, costs add and there is no quota, the probabilities are right. A rule $a(\cdot)$ costs $\mathbb E[K_{a(X)}(X)]$, which is at least $\mathbb E[\min_aK_a(X)]$, and the rule that takes a minimiser at every $x$ attains it. The three lines are $(1 - \eta)c_\text{FP}$, $\eta c_\text{FN}$ and $c_D + \eta\beta c_\text{FN} + (1 - \eta)\alpha c_\text{FP}$.

Defer rather than leave: $c_D + \alpha c_\text{FP} \le \eta[(1 - \beta)c_\text{FN} + \alpha c_\text{FP}]$. Defer rather than irrigate: $c_D + \beta c_\text{FN} \le (1 - \eta)[(1 - \alpha)c_\text{FP} + \beta c_\text{FN}]$. These are $\eta \ge \eta_1$ and $\eta \le \eta_2$ with the expressions of the notes. For $\alpha = \beta = 0$: $c_D/c_\text{FN} \le 1 - c_D/c_\text{FP}$, that is $c_D \le c_\text{FN}c_\text{FP}/(c_\text{FN} + c_\text{FP})$. This is the cost of either immediate action at $\eta = t$, the largest value of the cheaper one.

(b) Answering class $k$ costs $1 - \eta_k$. The best answer is the most probable class at cost $1 - \max_k\eta_k$; abstain if this exceeds $c$. The largest of $K$ probabilities is at least $1/K$, so for $c \ge 1 - 1/K$ nobody abstains.

(c) Reporting the mean costs $k\sigma^2$. Deferring costs $c_D + k\sigma^2s^2/(\sigma^2 + s^2)$. Report if $\sigma^2 - \sigma^2s^2/(\sigma^2 + s^2) = \sigma^4/(\sigma^2 + s^2) \le c = c_D/k$, that is $\sigma^4 - c\sigma^2 - cs^2 \le 0$, $\sigma^2 \le \tfrac12(c + \sqrt{c^2 + 4cs^2})$. For $s \to 0$: $\sigma^2 \le c$. For $s \to \infty$ the threshold grows without limit: a useless second measurement is never bought.

## P3

(a) At $p = 0.05$ the costs are $28.5$ (irrigate), $5$ (leave), $8$ (defer): leave. At $\eta = 0.20$ they are $24$, $20$, $8$: deferring is best. Regret $20 - 8 = 12$. Bound: $130 \times 0.15 = 19.5$. Slopes 100 (leave) and 0 (defer): $100 \times 0.15 = 15$.

(b) Both 0.85 and 0.95 lie above 0.733: irrigate, as with the right number. Regret 0, although the probability is wrong by 0.10; the general bound says 13.

(c) $\tfrac12 \times 0.15^2 = 0.01125$, in units in which the two costs add to 1.

(d) The regret is 0, since $P(S = 1 \mid p = 0.3) = 0.3$. The costs at 0.3 are 21, 30 and 8, so the user defers everywhere and pays 8 per plot. A map that is always certain and right costs him 0. Calibration makes the use of a statement optimal and says nothing about how much it states.

## P4

(a) For $m \ge F_0$ leaving is best now. With $m' \sim \mathcal N(m, \tilde\sigma^2)$ the gain is $b(F_0 - m')_+$; its expectation is $b\tilde\sigma\,\mathbb E(Z - u)_+ = b\tilde\sigma[\phi(u) - u\Phi(-u)]$ with $u = (m - F_0)/\tilde\sigma$.

(b) One repeat: $\tilde\sigma = 0.20/\sqrt2 = 0.1414$, $u = 0.707$, $\Psi = 0.1412$, EVSI $= 2.00$. Belief: $\tilde\sigma = \sqrt{0.05/2} = 0.158$, $u = 0.632$, $\Psi = 0.1599$, EVSI $= 2.53$. Infinitely many: $\tilde\sigma = 0.20$, $u = 0.5$, $\Psi = 0.1978$, EVSI $= 3.96$.

(c) No: $2.00 < 3$. Two repeats cost 6 and are worth less than 3.96, and more cost more. No number pays.

(d) Here most of the variance is redrawn ($0.04$ of $0.05$), so the belief is nearly right. In the notes only $0.0144$ of $0.072$ is. In addition $\Psi$ falls steeply: there the mean is $0.3/0.085 = 3.5$ standard deviations $\tilde\sigma$ from $F_0$ with linear loss, and for the cost table $0.11/0.085 = 1.3$ from the value 1.29 at which the action changes.

## P5

(a) As it is: $\Phi(-0.25/0.25) = \Phi(-1) = 0.159$. He uses $0.27/\sqrt{80} = 0.030$: $\Phi(-8.3)$, zero for every practical purpose.

(b) $0.08 < 0.159 < 0.733$: defer, at 8. He leaves the field, at an expected cost of 15.9. The difference is 7.9.

(c) The correlation form `systematic` over the plots in the components "band", "scale" and "depth".

## P6

(a) Outcome: the expected cost of the participant's choices, computed from the stated probabilities and not from the luck of the outcomes, minus that of the optimal rule on the same cases. Unit: the participant. Assignment: at random to one format (between participants), since those who have seen probabilities cannot forget them. Comparison: both formats with the optimal rule and with the best constant action. Preference is not the outcome because the review of map studies found that preference often disagrees with performance.

(b) $n = 2(1.96 + 0.84)^2/0.5^2 = 62.8$: 63 per format. Decisions of one participant are correlated, so 60 of them are not 60 observations. More plots per person reduce the noise of each participant's mean, and can thereby raise the standardised effect, but not the differences between people.

(c) (i) Not supported: in the five studies numeric ranges lowered trust little or not at all; verbal hedges did. (ii) Not supported, on three counts: the articles bind high-risk systems, apply from 2 December 2027 or 2 August 2028 after the amendment, and do not use the word uncertainty. Whether the map is concerned at all is a legal question. (iii) Impossible: on the date of consultation the document was a registered project without a published text.

## C1

$A = 104.36$, $B = 102.86$: $\sqrt{A^2 + B^2} = 146.5$, times $0.0015$: $0.220$. For 0.12: $0.12/146.5 = 0.082\,\%$ per band.

## C2

Conformal risk control with the loss "share of the stressed plots of a field that are missed", which grows with the threshold on $\eta$ and is at most 1. Deliver the largest threshold for which $(30\hat R + 1)/31 \le 0.1$, that is $\hat R \le 2.1/30 = 0.07$. Promised: for a new field exchangeable with the 30, an expected share of missed stressed plots of at most 10 %, averaged over calibration sets; not for each field. Fields without stressed plots need a defined loss (0). The delivered threshold $\lambda$ is the cost rule of a user with $c_\text{FP}/(c_\text{FP} + c_\text{FN}) = \lambda$: if the probabilities are calibrated, the choice of 10 % has fixed a cost ratio without naming it, and it may be worth telling him which.

## C3

Mean 300 in both cases. Independent: standard deviation $\sqrt{100 \times 900 \times 0.09} = 90$; $\mathrm{CVaR}_{0.9} \approx 300 + 1.755 \times 90 = 458$. Common: 3000 with probability 0.1, otherwise 0; standard deviation $3000\sqrt{0.09} = 900$; $\mathrm{CVaR}_{0.9} = 3000$. The expected cost does not see the correlation; whoever has one field does.

## W. Why? prompts

**Withholding $0.4 < \eta < 0.6$.** With a perfect second decision it requires $c_D/c_\text{FN} = 0.4$ and $c_D/c_\text{FP} = 0.4$: equal costs of the two errors and a price of deferring of 40 % of an error. With the week's costs the rule irrigates from 0.6 on, where it should still defer up to 0.733, and it leaves plots between 0.08 and 0.4, which is the dear mistake: at $\eta = 0.39$ leaving costs 39 in expectation, and looking costs 8.

**One total uncertainty per plot.** Enough: the action on a single plot (the cost rule needs $\hat F$ and $u$ of that plot only); the expected total cost of a map, since expectations add. Not enough: the mean of a field, or any difference between plots, whose uncertainty depends on the correlation; the value of another flight, which depends on what the flight redraws; the spread of the total cost.
