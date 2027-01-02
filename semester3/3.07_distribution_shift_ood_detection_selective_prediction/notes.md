# Week 3.7 — Distribution shift, OOD detection, selective prediction

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $P$ the distribution of training and validation cases, $\tilde P$ that of the cases met in use, with densities $p$, $\tilde p$; $f$ a predictor; $\ell$ a loss; $r(x) = \mathbb E[\ell(f(x), Y) \mid X = x]$ the **conditional risk** of $f$; $c$ the cost of abstaining; $g(x) \in [0, 1]$ a **selector**, the probability that the case is answered; $\varphi = \mathbb E[g(X)]$ the **coverage** (the share answered, not the coverage of an interval); $R(g) = \mathbb E[r(X)g(X)]/\varphi$ the **selective risk**; $d_\text{TV}$ the total variation distance (Week 2.12); $S = s(X)$ a score of the input, large for unusual inputs. (The reflectance, elsewhere $r$, occurs in problem C2 only.)

## 1. The problem

Every calibration statement so far was about cases drawn like the validation cases. The next flight is not. Three questions follow. What kinds of change are there, and which of them can be seen in the images alone? When should a prediction be withheld, and by which quantity? How can a program watch a flight and raise an alarm without raising it all the time? Week 1.12 derived an abstention rule for a given posterior, and Week 2.12 repaired prediction sets after a shift of known form. This week adds the optimality of ranking, the limits of detection, and the monitor.

## 2. Which factor changes

The joint density factors in two ways, $p(x, y) = p(x)\,p(y \mid x) = p(y)\,p(x \mid y)$. A shift is named by the factor that changes.

| Shift | Changes | Stays | Example for a fluorescence map |
|---|---|---|---|
| covariate | $p(x)$ | $p(y \mid x)$ | denser canopies, more cloud |
| label | $p(y)$ | $p(x \mid y)$ | a season with more high-fluorescence plots, each kind looking as before |
| concept | $p(y \mid x)$ | $p(x)$ (pure case) | stress lowers the yield at the same reflectance; a changed band depth |

These are idealisations; a real change usually mixes them. They also depend on what is called $x$: a changed sun angle is a concept shift for a network that does not receive the sun angle, and a covariate shift for one that does (provided the relation given the angle is stable).

Covariate shift adds no error to a predictor that is right at the new inputs, although the noise there may be larger. It does damage through extrapolation, where $f$ was never constrained by data.

## 3. Result 1: Chow's rule for classification

**Assumptions.** **C1** $K$ classes with posterior probabilities $\eta_k(x) = P(Y = k \mid X = x)$, known. **C2** A wrong answer costs 1, a right one 0, abstaining costs $c \in [0, 1]$, the same for every case. **C3** Decisions are taken case by case (no quota).

**Claim.** The expected cost is minimal if the class with the largest $\eta_k(x)$ is answered where $1 - \max_k\eta_k(x) \le c$, and no answer is given elsewhere. For $c \ge 1 - 1/K$ one never abstains. The minimal cost is $\mathbb E\big[\min(1 - \max_k\eta_k(X),\ c)\big]$.

*Derivation.* A rule assigns to each $x$ an action: a class $k$ or abstention $\varnothing$. Its expected cost is

$$\int p(x)\,\big[\textstyle\sum_k \mathbf 1\{a(x) = k\}\,(1 - \eta_k(x)) + \mathbf 1\{a(x) = \varnothing\}\,c\big]\,dx,$$

since answering $k$ is wrong with probability $1 - \eta_k(x)$. The integrand at $x$ depends on the action at $x$ only, and $p(x) \ge 0$, so the integral is minimal if the bracket is minimal at each $x$. The cheapest class is the one with the largest $\eta_k$, at cost $z(x) = 1 - \max_k\eta_k(x)$; it is compared with $c$. Randomising between actions gives an average of the same numbers and cannot be cheaper. The bracket becomes $\min(z(x), c)$. Since the largest of $K$ numbers that sum to one is at least $1/K$, $z(x) \le 1 - 1/K$. $\qquad\blacksquare$

**The error–reject trade-off.** Let $Z = z(X)$ and apply the rule with a threshold $t$. Answered wrongly: $\mathcal E(t) = \mathbb E[Z\,\mathbf 1\{Z \le t\}]$. Rejected: $\mathcal R(t) = P(Z > t)$. If $Z$ has density $h$, $\mathcal E'(t) = t\,h(t)$ and $\mathcal R'(t) = -h(t)$, so

$$\frac{d\mathcal E}{d\mathcal R} = -t, \qquad \mathcal E(c) + c\,\mathcal R(c) = \mathbb E[\min(Z, c)] = \int_0^c \mathcal R(t)\,dt .$$

The threshold is an exchange rate: the last case withheld removes $t$ errors. The second identity follows from $\mathbb E[\min(Z, c)] = \int_0^c P(Z > t)\,dt$. It says that the error share can be computed from reject shares, without a label, *if the posterior probabilities are right*. Under a concept shift they are not, and the computation continues to return its old, reassuring number.

## 4. Result 2: the reject option for regression

**Assumptions.** **G1** Squared error for a reported value, abstention costs $c$ (units of $Y^2$). **G2** $m(x) = \mathbb E[Y \mid x]$ and $\sigma^2(x) = \mathbb V[Y \mid x]$ are finite. **G3** As C3.

**Claim.** (a) For a *given* predictor $f$, abstain exactly where

$$r(x) = \sigma^2(x) + \big(f(x) - m(x)\big)^2 > c .$$

(b) If $f$ may be chosen too, $f = m$ and abstain where $\sigma^2(x) > c$.

*Derivation.* Answering costs $\mathbb E[(Y - f(x))^2 \mid x] = \mathbb E[(Y - m)^2 \mid x] + 2(m - f)\,\mathbb E[Y - m \mid x] + (m - f)^2$, and the middle term is zero. As in Result 1 the total cost is an integral over $x$ whose integrand may be minimised pointwise: the smaller of $r(x)$ and $c$. In (b), $r(x)$ is smallest for $f(x) = m(x)$, where it equals $\sigma^2(x)$. At $r(x) = c$ both actions cost the same. $\qquad\blacksquare$

- Part (b) is Week 1.12's rule with the variance of the label given the input. Part (a) is the situation in practice: the predictor exists and is wrong in places.
- A mean–variance network states $\hat\sigma^2(x)$, an ensemble adds the spread of its means as a stand-in for $(f - m)^2$. The rule is as good as that stand-in.
- The argument did not use the square. For any loss with finite conditional expectation: abstain where $r(x) > c$.

> **Why?** A network's aleatoric variance is correct at every input, and still ranking by it can have a larger average risk than ranking at random. How?

## 5. Result 3: the risk–coverage curve and the optimal ranking

If no price $c$ is given, one can show the whole trade-off: accept cases in order of increasing score and plot the selective risk against the coverage. The mean height of the curve is the **AURC** (area under the risk–coverage curve).

**Assumptions.** **S1** $r(x) \ge 0$ with finite mean. **S2** The selector depends on $x$ only (and on independent randomness).

**Claim.** Let $g^\ast(x) = \mathbf 1\{r(x) \le t\}$ with coverage $\varphi^\ast > 0$. Every selector $g$ with coverage $\varphi \ge \varphi^\ast$ has $R(g) \ge R(g^\ast)$.

*Derivation.* As in the Neyman–Pearson lemma (Week 1.4), look at one $x$: $(g^\ast - g)(r - t) \le 0$, because where $r \le t$ the first factor is $1 - g \ge 0$, and where $r > t$ it is $-g \le 0$. Taking expectations, $\mathbb E[r g^\ast] - \mathbb E[r g] \le t\,(\varphi^\ast - \varphi)$, that is

$$\varphi\,R(g) \ge \varphi^\ast R(g^\ast) + t\,(\varphi - \varphi^\ast) .$$

Cases accepted by $g^\ast$ have $r \le t$, so $R(g^\ast) \le t$, and the right side is at least $\varphi^\ast R(g^\ast) + (\varphi - \varphi^\ast)R(g^\ast) = \varphi\,R(g^\ast)$. $\qquad\blacksquare$

**Reading it.**

- *Ranking by conditional risk gives the lowest curve at every coverage* that is reached by a threshold (with ties, accept a random part of them). The lowest curve never falls as coverage increases, by the claim applied to two thresholds.
- *Chow's point is on this curve.* The unnormalised risk $\varphi R$ grows by $t\,d\varphi$ when the threshold passes $t$. A price $c$ selects the point where the next case would add more than $c$.
- *The curve is blind to the size of the uncertainties.* Any increasing function of a score gives the same ranking and the same curve. Calibration decides whether the rule stops at the right point (lab A1). Report a curve **and** a calibration check.
- *The ranking by realised loss is not a competitor.* It violates S2. The gap between its curve and that of $r(x)$ is luck, not skill.

**From a sample.** For a threshold fixed before the labels are seen, and $m$ accepted cases of which $k$ are wrong, $k$ given $m$ is binomial with success probability equal to the selective risk, and the Clopper–Pearson limit of Week 1.2 applies. If the threshold is picked among $J$ candidates on the same labels, use level $\alpha/J$ for each (Week 1.4). Geifman & El-Yaniv build their guaranteed selective classifier this way, with a search over few thresholds. The guarantee is for cases drawn like the sample. Week 2.13 treats such risk control in general.

## 6. Result 4: what unlabelled inputs can show

**(a) Claim: a label shift is a concept shift of size $\lambda\sigma^2$.** Let $\tilde p(y) \propto p(y)\,\mathrm e^{\lambda y}$ with $p(x \mid y)$ unchanged and $Y \mid x \sim \mathcal N(m(x), \sigma^2(x))$ under $P$. Then under $\tilde P$, $Y \mid x \sim \mathcal N\big(m(x) + \lambda\sigma^2(x),\ \sigma^2(x)\big)$.

*Derivation.* $\tilde p(x, y) = p(x \mid y)\,\tilde p(y) \propto p(x, y)\,\mathrm e^{\lambda y}$, hence $\tilde p(y \mid x) \propto p(y \mid x)\,\mathrm e^{\lambda y}$. The exponent $-(y - m)^2/2\sigma^2 + \lambda y$ equals $-(y - m - \lambda\sigma^2)^2/2\sigma^2$ plus terms without $y$. $\qquad\blacksquare$

The sharper the relation between $x$ and $y$, the closer a label shift is to a pure covariate shift. For class labels the same step multiplies the posterior odds by the ratio of the new to the old prior odds (problem P5).

**(b) Claim: a pure concept shift cannot be detected.** If $\tilde P_X = P_X$, every test based on unlabelled inputs of the new region, and on any data from $P$, rejects with the same probability whether $P_{Y \mid X}$ has changed or not. Every score $s(x)$ has AUROC $\tfrac12$.

*Derivation.* The new inputs are draws from $\tilde P_X = P_X$. The joint distribution of everything the test sees is therefore the same in both cases, and so is the distribution of its decision. For the score, $s(X)$ has the same distribution in both regions; for two independent copies, $P(S' > S) + \tfrac12P(S' = S) = \tfrac12$ by symmetry. $\qquad\blacksquare$

No architecture, training set or quantity of images evades this. It is a statement about the pure case. If $p(x)$ changes as well, something can be seen, but the inputs cannot tell which part of the change is harmful: every $\tilde P_X$ is compatible with an unchanged $p(y \mid x)$ and with a changed one.

**(c) Claim: detectability of one case is bounded by the distance of the input distributions.** With $\delta = d_\text{TV}(P_X, \tilde P_X)$, every score has

$$\text{AUROC} \le \tfrac12 + \delta - \tfrac12\delta^2 .$$

*Derivation.* The receiver operating characteristic gives the power $T(\alpha)$ of the test "score above a threshold" (randomised at ties) at level $\alpha$. By the definition of $\delta$, $T(\alpha) \le \min(1, \alpha + \delta)$. The AUROC is $\int_0^1 T(\alpha)\,d\alpha \le \int_0^{1-\delta}(\alpha + \delta)\,d\alpha + \delta = \tfrac12 + \delta - \tfrac12\delta^2$. $\qquad\blacksquare$

By the Neyman–Pearson lemma the likelihood ratio $\tilde p(x)/p(x)$ has the largest power at every level, hence the largest AUROC. For a normal variable moved by $\Delta$ standard deviations that maximum is $\Phi(\Delta/\sqrt2)$: 0.760 at $\Delta = 1$, where the bound gives 0.810. The bound is for one case. A window of many is easier to judge: the window tests of the lab find $\Delta = 1$ in every simulated flight, usually with the first 100 shifted arrivals.

**(d) Detection is not damage.** If *only* $p(x)$ changes and $0 \le r(x) \le B$, the expected loss changes by at most $B\,\delta$. It can also change by nothing, at any $\delta$, if the shifted input is irrelevant to $f$ and $Y$. Under a concept shift the loss can change by any amount at $\delta = 0$.

**Scores in use.** *Maximum softmax probability* (Hendrycks & Gimpel): distance to a decision boundary, not to the data. *Predictive standard deviation* of a mean–variance network: what the variance head extrapolates to. *Epistemic spread* of an ensemble: disagreement, which is small wherever the members share the same error. *Distance* to the training inputs or to class means: how rare the input is, in the chosen metric, relevant or not. Ensembles and distance-aware networks are the subjects of Weeks 3.5 and 3.6.

> **Why?** In the lab the best-detected shift does nearly no harm and the most harmful one has AUROC 0.5. A colleague proposes to choose among uncertainty methods by their OOD AUROC. What does that select for?

## 7. Result 5: a monitor with a guaranteed false-alarm rate

Inputs arrive one by one. A reference sample of $n$ held-out cases is available. Testing a window again and again at the 5 % level fails (Week 1.4). The following monitor may look after every arrival.

**Assumptions.** **M1** Under the null, reference and stream are **exchangeable**. **M2** The score $s$ was fixed on other data. **M3** No ties among scores. Let $S_1, \dots, S_n$ be the reference scores, $S_{n+1}, S_{n+2}, \dots$ the stream, $U_t \sim U(0, 1)$ independent of everything, and for $t > n$

$$p_t = \frac{\#\{i < t : S_i > S_t\} + U_t}{t} .$$

**Claim.** Under the null the $p_t$ are independent and uniform on $(0, 1)$. For $0 < \kappa \le 1$ the wealth $M_t = \prod_{n < i \le t}\kappa\,p_i^{\kappa - 1}$ is a test martingale, as is any fixed average over $\kappa$, and $P(\sup_t M_t \ge 1/\alpha) \le \alpha$.

*Derivation.* Consider $N$ cases in all. The relative rank $K_t = \#\{i < t : S_i > S_t\} \in \{0, \dots, t - 1\}$. The order of the $N$ scores determines $(K_1, \dots, K_N)$ and is determined by it (insert the cases one after another at the place their relative rank states). So the $N!$ orders correspond one to one to the $N!$ elements of $\prod_t\{0, \dots, t - 1\}$. Under exchangeability without ties all orders are equally likely, hence all vectors are: the $K_t$ are independent and $K_t$ is uniform on its $t$ values. Then $(K_t + U_t)/t$ is uniform on $(0, 1)$, and the $p_t$ are independent. Since $\int_0^1\kappa\,p^{\kappa - 1}\,dp = 1$, each factor has expectation 1 given the past; products and averages are test martingales, and Ville's inequality (Week 1.4) gives the bound. $\qquad\blacksquare$

**Reading it.**

- The guarantee is anytime-valid, free of distributional assumptions and holds on average over reference samples. The choice of score affects the power only.
- *Waiting costs wealth.* Without shift a bet loses $-\ln\kappa - 1 + \kappa$ per arrival on average. After 300 quiet arrivals the bet $\kappa = 0.9$ stands at $\mathrm e^{-1.6}$ and $\kappa = 0.5$ at $\mathrm e^{-58}$: only timid bets survive to see a late shift (worked example 5).
- *The reference is contaminated after the onset*, because shifted cases join the ranking. A shift that is not detected soon becomes the new normal.
- *Exchangeability is more than an equal distribution.* Neighbouring pixels and overlapping frames are correlated and violate M1 without any shift. So does a reference taken from the training cases, which lie closer to themselves than new cases do (M2).
- It watches one score. What the score does not respond to, it does not report.

## 8. What the methods do under shift

Lab A4 to A7, teaching scene: 3000 training plots, grade $s = 1$ of each shift. Coverage of the nominal 90 % interval, AUROC of the distance score, and the cost of Chow's rule at $c = 0.03$ in a half-and-half mixture, as the factor by which it exceeds the cost the rule believes it pays.

| Shift | Plain network | Ensemble of 5 | AUROC of distance | Paid / believed | Monitor |
|---|---|---|---|---|---|
| none | 89 % | 89 % | – | – | alarm in 2 % of flights |
| covariate (dense canopies) | 84 % | 87 % | 0.99 | 1.06 | alarm, median 13 arrivals |
| nuisance (camera housing) | 85 % | 87 % | 0.99 | 1.10 | alarm, median 14 |
| label | 77 % | 77 % | 0.66 | 1.58 | alarm, median 103 |
| concept (stress) | 7 % | 7 % | 0.50 | 7.2 | none (1 %) |

The ensemble protects against the accident of one initialisation in extrapolation, and not against a relation that has changed. The distance sees what is unusual, whether it matters or not. These numbers belong to this scene, where extrapolation is mild. Ovadia et al. compared methods on images, text and click data under graded corruption and found that accuracy and calibration of all of them degrade, ensembles least, and that recalibration on validation data does not carry over to shifted data.

**What to do about each.** Covariate shift: weights if the ratio is known and the supports overlap (Week 2.12), otherwise labels in the new inputs or abstention. Label shift: if it is *known* to be one, the new $p(y)$ can be estimated from unlabelled inputs through the predictions (Lipton, Wang & Smola). Concept shift: labels, a physical reference, or the missing variable as an input. Benchmarks such as WILDS (Koh et al.) hold out whole regions, years or hospitals for this reason: a random split measures none of it.

**On two flights of the stand-in** (lab, Part C; injected fluorescence as labels): a learned retrieval has an error of 0.24 on held-out blocks of its own flight, and 1.67 on a flight whose band depth is lower, with a stated 0.17. The monitor notices; yet 18 % of the blocks look familiar and are biased by $-0.81$. Correcting the in-band radiance with the reference panel (Week 1.7) brings the error back to 0.24.

## 9. Worked example

1. **Chow, two classes.** $x \mid y \sim \mathcal N(\pm1, 1)$, equal frequencies: $\eta(x) = 1/(1 + \mathrm e^{-2x})$. For $c = 0.1$ answer where $\lvert x\rvert \ge \tfrac12\ln 9 = 1.099$. Errors $\Phi(-2.099) = 0.0179$; rejected $\Phi(0.099) - \Phi(-2.099) = 0.521$; cost $0.0179 + 0.0521 = 0.0701$, against $\Phi(-1) = 0.159$ without the option.
2. **Overconfident by a factor of two in the logits.** The same rule answers where $\lvert x\rvert \ge 0.549$: errors 0.0607, rejected 0.265, cost 0.0872. Same curve, wrong point.
3. **Regression.** $\sigma(x) = 0.1 + 0.4x$ on $[0, 1]$, $f - m = 0.5$ for $x < 0.2$. With $c = 0.09$, $r(x) \le c$ for $0.2 \le x \le 0.5$: 30 % answered, mean cost 0.0806. The rule with $\sigma^2$ alone answers 50 %, including the wrong fifth, at cost 0.1167.
4. **Label shift.** At $\sigma = 0.15$ and $\lambda = 4$ the conditional mean moves by 0.09, or $0.6\,\sigma$.
5. **Delay of the monitor.** $n = 1000$, onset after 300 arrivals. Alarm at $M = 20$ for the average over nine values of $\kappa$. The bet $\kappa = 0.9$ must grow by a factor whose logarithm is $\ln 20 + \ln 9 + 1.6 = 6.8$. A case larger than all before has $p_t = U_t/1300$, which gives $\ln 0.9 + 0.1\,(\ln 1300 + 1) = 0.71$ on average: about ten cases. The lab's median is 13, since not every shifted case exceeds all others.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| C1, G2: the posterior or conditional risk is known | The rule stops at the wrong place; the believed cost is wrong without a sign of it |
| C2: one price for all cases | Use $c(x)$; the derivation is pointwise and unchanged. Unequal error costs: Week 1.12 |
| C3: no quota | With a fixed number of answers rank by $r(x)$ (Result 3) |
| S2: selector uses $x$ only | Thresholds tuned on the test labels make the curve optimistic |
| Same $P$ for guarantee and use | Clopper–Pearson limits and AURC from validation do not transfer |
| M1: exchangeable stream | False alarms without shift: 44 % of flights at a neighbour correlation of 0.9 in the lab |
| M2: score fixed on other data | False alarms in 24 % of flights with training cases as reference |

## 11. Common misconceptions

1. *"The model knows when it does not know."* It can know that an input is unusual. That the relation has changed is not in the input.
2. *"No alarm, so the map is fine."* No alarm is evidence about $p(x)$ only.
3. *"An OOD score is an uncertainty."* It has no units of $Y$, and ranking by it is optimal only if it orders cases like $r(x)$.
4. *"A lower AURC means better uncertainties."* It means a better ranking, or a better predictor: AURC contains the error level of $f$.
5. *"The ensemble is robust, so a concept shift will show as disagreement."* Members trained on the same relation agree on it.
6. *"Every window was tested at 5 %, so the false-alarm rate is 5 %."* Ten looks gave 37 % in the lab.
7. *"Abstention makes the map safer."* On the stand-in's second flight the stated uncertainty is smaller than at home, and the 80 % kept by it have a larger error than the whole.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Chow | answer iff $1 - \max_k\eta_k(x) \le c$; $d\mathcal E/d\mathcal R = -t$ | right posterior, constant $c$ |
| Regression | answer iff $\sigma^2(x) + (f - m)^2 \le c$; with $f = m$: $\sigma^2(x) \le c$ | finite conditional moments |
| Ranking | thresholding $r(x)$ minimises the selective risk at given coverage | selector a function of $x$ |
| Label tilt | $m \to m + \lambda\sigma^2$, $\sigma$ unchanged | normal $Y \mid x$, exponential tilt |
| Undetectable | $\tilde P_X = P_X$: power $=$ level, AUROC $= \tfrac12$ | unlabelled inputs only |
| Detectability | AUROC $\le \tfrac12 + \delta - \tfrac12\delta^2$; best score $\tilde p/p$ | one case at a time |
| Monitor | sequential rank p-values are i.i.d. uniform; Ville | exchangeability, held-out reference |

- Chow's rule and the trade-off: Chow, "On optimum recognition error and reject tradeoff", IEEE Transactions on Information Theory 16 (1970). Selective classification and its guarantee: Geifman & El-Yaniv (arXiv:1705.08500).
- Scores and shift in practice: Hendrycks & Gimpel (arXiv:1610.02136); Ovadia et al. (arXiv:1906.02530); Koh et al. (arXiv:2012.07421).
- Label shift from unlabelled inputs: Lipton, Wang & Smola (arXiv:1802.03916).
- Sequential ranks and exchangeability martingales: Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005), chapter on testing exchangeability.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (simulated) in this folder.
