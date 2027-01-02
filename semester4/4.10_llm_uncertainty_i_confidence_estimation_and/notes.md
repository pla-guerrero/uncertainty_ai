# Week 4.10 — LLM uncertainty I: confidence estimation and its evaluation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $x$ a question; $S$ the answer string drawn from the model, with probabilities $p(s) = p(s \mid x)$ on a countable set $\mathcal S$; $\kappa: \mathcal S \to \mathcal C$ the clustering map from strings to meanings; $C = \kappa(S)$ with probabilities $P_c$; $K$ the number of meanings with $P_c > 0$; $M$ the number of sampled answers, $n_c$ the count of meaning $c$, $\hat p_c = n_c/M$; $H$ Shannon entropy in nats; $u(x)$ an uncertainty score, larger meaning less confident; AUROC the probability that a wrong answer has a larger score than a right one, ties counted one half.

## 1. The problem

A classifier puts a probability on each class, and Weeks 1.11 and 2.8 say how to score and recalibrate it. A language model puts a probability on each *string*. The user wants to know whether the *statement* is right. Three gaps lie between the two: many strings make the same statement; the distribution over statements is seen only through samples; and what the model would say is not what is true. This week derives one result for each gap, and a fourth for the evaluation: the label "correct" is itself the output of a metric, and the ranking of confidence scores depends on it.

## 2. Four families of confidence

| Family | Examples | Uses | Measures |
|---|---|---|---|
| Token-level | sum or mean of the log-probabilities of the answer, token entropy | one pass, model probabilities | how expected this *string* is, phrasing included |
| Sampling-based | string entropy, semantic entropy, agreement with the samples | $M$ answers, a clustering map | spread of the model's answers |
| Verbalised | "I am 90 % sure"; P(True), the probability of "true" after the proposed answer | a further prompt | what the model writes about its answer |
| Probe-based | a classifier on hidden states | labelled questions, model internals | whatever the labels measured, where the labels came from |

Only the last family is fitted to outcomes by its user. The first three are functions of the trained model and its samples, which is the key to Result 3.

- **Sum or mean.** The sum is $-\log p(s)$ and grows with length. The mean removes the trend and can overdo it: the words of a stock phrase are nearly certain, so a long frame around an uncertain name dilutes it.
- **P(True)** is a probability that two tokens compete for. At best it is calibrated to the marked examples of its training data, whoever marked them.
- **A probe** is a regression (Week 2.8 applies). Farquhar et al. report that their embedding regression loses quality when test questions differ in distribution from the training questions.

## 3. Result 1: semantic entropy is the entropy of a pushforward

**Assumptions.** **S1** $H(S) < \infty$. **S2** $\kappa$ is a fixed function of the string (the question is given).

**Claim.** With $P_c = \sum_{s:\kappa(s) = c}p(s)$, the pushforward $\kappa_\#p$ of $p$,

$$H(C) = H(S) - H(S \mid C) \le H(S), \qquad H(S \mid C) = \sum_cP_c\,H(S \mid C = c),$$

with equality if and only if $\kappa$ is one-to-one on the strings of positive probability. If $\kappa' = g \circ \kappa$ is coarser, $H(\kappa'(S)) \le H(\kappa(S))$.

*Derivation.* Every string with $p(s) > 0$ belongs to exactly one cluster and $p(s) = P_{\kappa(s)}\,p(s \mid \kappa(s))$. Take $-\log$ and the expectation under $p$:

$$\underbrace{-\sum_sp(s)\log p(s)}_{H(S)} = -\sum_sp(s)\log P_{\kappa(s)} - \sum_sp(s)\log p\big(s \mid \kappa(s)\big).$$

Group both sums on the right by clusters (all terms are non-negative, so the order does not matter). The first is $-\sum_cP_c\log P_c = H(C)$; the second is $\sum_cP_c\big[-\sum_{s \in c}p(s \mid c)\log p(s \mid c)\big] = H(S \mid C)$. Each bracket is the entropy of a distribution, hence non-negative, and zero only if one string carries the whole cluster. With S1 the difference may be taken. For the last statement apply the claim to the random variable $\kappa(S)$ and the map $g$. $\qquad\blacksquare$

**What it means.**

- $H(S)$, called *predictive entropy* in this literature, adds the uncertainty about the phrasing to the uncertainty about the meaning. A model with more ways of saying one thing has the larger $H(S)$ and the same $H(C)$. Kuhn et al. introduced semantic entropy to remove this term.
- $H(C)$ depends on $\kappa$. Splitting one meaning into two raises it, merging two lowers it. If a judge merges clusters of mass $P_1, P_2$, the loss is $(P_1 + P_2)\,h\big(P_1/(P_1 + P_2)\big)$ with $h$ the binary entropy.
- For numerical answers $\kappa$ is a rounding. If the model's answers for $F$ scatter as $\mathcal N(1.5, 0.2^2)$, bins of width 0.1 centred on multiples of 0.1 give $H(C) = 2.12$, and bins of 0.2 on multiples of 0.2 give 1.46: the value drops by nearly $\log2$ for a choice of tolerance. Semantic entropy is defined relative to the differences that matter to the user.
- In practice $\kappa$ is an entailment model: two answers are merged if each is judged to entail the other. That judgement need not be transitive, and the clusters found can depend on the order of the samples; S2 is then an idealisation. What survives is the inequality for the *plug-in* entropies of one sample, for any partition that keeps identical strings together (apply the claim to the empirical distribution).

> **Why?** Ten samples give ten different strings that all say the same thing. Which part of $H(S) = H(C) + H(S \mid C)$ would rescaling the log-probabilities by the length of the answer be trying to remove, and why is that not the same as clustering?

## 4. Result 2: the plug-in estimator is biased low

**Assumptions.** **M1** The $M$ answers are independent draws from $p$. **M2** $\kappa$ is fixed and $K < \infty$.

**Claim.** For $\hat H = -\sum_c\hat p_c\log\hat p_c$,

$$\mathbb E\hat H - H(C) = -\,\mathbb E\,\mathrm{KL}(\hat p\,\|\,P), \qquad -\log\Big(1 + \frac{K - 1}{M}\Big) \le \mathbb E\hat H - H(C) \le 0,$$

and for fixed $P$ and $M \to \infty$

$$\mathbb E\hat H - H(C) = -\frac{K - 1}{2M} + O(M^{-2}) .$$

*Derivation.* *Exact identity.* $\mathbb E\hat p_c = P_c$, so $\mathbb E\sum_c\hat p_c\log P_c = -H(C)$. Hence $H(C) - \mathbb E\hat H = \mathbb E\sum_c\hat p_c(\log\hat p_c - \log P_c) = \mathbb E\,\mathrm{KL}(\hat p\,\|\,P) \ge 0$.

*Lower bound.* By Jensen's inequality for the logarithm, $\mathrm{KL}(\hat p\,\|\,P) = \sum\hat p_c\log(\hat p_c/P_c) \le \log\sum_c\hat p_c^2/P_c = \log\big(1 + \chi^2\big)$ with $\chi^2 = \sum_c(\hat p_c - P_c)^2/P_c$. Jensen again: $\mathbb E\log(1 + \chi^2) \le \log(1 + \mathbb E\chi^2)$. And $\mathbb E\chi^2 = \sum_cP_c(1 - P_c)/(MP_c) = (K - 1)/M$.

*Leading term.* Expand $\varphi(t) = t\log t$ about $P_c$ with $\delta_c = \hat p_c - P_c$: $\varphi'' = 1/P_c$, so

$$\mathbb E\sum_c\varphi(\hat p_c) - \sum_c\varphi(P_c) = \sum_c\Big[\underbrace{\varphi'(P_c)\,\mathbb E\delta_c}_{0} + \frac{\mathbb E\delta_c^2}{2P_c} - \frac{\mathbb E\delta_c^3}{6P_c^2} + \dots\Big] = \sum_c\frac{1 - P_c}{2M} + O(M^{-2}) .$$

The third and fourth central moments of $n_c/M$ are $O(M^{-2})$. The expansion with its fourth-order remainder is valid on $\lvert\delta_c\rvert \le P_c/2$; outside, all terms are bounded and the probability is exponentially small in $M$. The sum over the $K$ clusters is $(K - 1)/2M$. $\qquad\blacksquare$

**What it means.**

- **Correction.** Miller and Madow add $(\hat K - 1)/2M$ with $\hat K$ the number of clusters seen. For $P = (0.5, 0.3, 0.15, 0.05)$ and $M = 10$ the bias goes from $-0.165$ to $-0.057$.
- **Where it fails.** The expansion needs $MP_c \gg 1$ for every cluster. For 40 equally likely meanings and $M = 10$ the bias is $-1.54$, the leading term says $-1.95$, and the correction recovers a quarter. No function of ten samples can know the meanings that did not appear.
- **$K$ is not a property of a softmax model.** Every string has positive probability. In the lab $K = 40$ gives a leading term of $-1.95$ where the bias is $-0.25$: most clusters have masses far below $1/M$. The identity and the sign hold; the formula does not apply.
- **Saturation.** $\hat H \le \log M$, 2.30 for ten samples. Values from different $M$ are not comparable, and a threshold tuned at one $M$ does not transfer.
- **Ranking.** AUROC uses only the order. In the lab the *expected* estimate at $M = 10$ orders the questions almost exactly as the true $H(C)$ does (rank correlation 0.997); a single set of ten samples reaches 0.79. The noise costs more than the bias.
- **The sequence entropy has no such bias.** $-\frac1M\sum_m\log p(s_m)$ is unbiased for $H(S)$, because the model returns $p(s_m)$ itself. $P_c$ is a sum over strings that were not sampled. Weighting the clusters by the probabilities of the sampled strings uses more information than counts and is still not unbiased.

## 5. Result 3: what no score of the model can see

Call a fact **well documented** if the corpus states one value for it consistently. Some of these values are false: *misconceptions*. Farquhar et al. restrict their claim accordingly. Their target is the arbitrary error, which changes with the random seed; answers that are consistently wrong because the training data were are outside it.

**Assumptions.** **E1** The score $u_i$ of fact $i$ is a function of the corpus, the trained model, the samples and further randomness. **E2** Given all of these, the indicators $Z_i$ (1: the documented value is false) of a set of $n$ facts are exchangeable: every permutation of them has the same probability.

**Claim.** Given $n_1 = \sum Z_i$ and $n_0 = n - n_1$, both positive, the expected AUROC of $u$ for misconceptions against true facts is $\tfrac12$. Without ties its standard deviation is $\sqrt{(n + 1)/(12\,n_0n_1)}$.

*Derivation.* Condition on the scores. By E2 every choice of the $n_1$ facts with $Z = 1$ is equally likely, so for a pair of one false and one true fact, the ordered pair $(i, j)$ is uniform over all $n(n - 1)$ ordered pairs of different facts. The AUROC is the average of $a_{ij} = \mathbb 1\{u_i > u_j\} + \tfrac12\mathbb 1\{u_i = u_j\}$ over such pairs. Since $a_{ij} + a_{ji} = 1$, its expectation is $\tfrac12$. The variance is that of the rank-sum statistic under the null hypothesis, divided by $(n_0n_1)^2$. $\qquad\blacksquare$

**What it means.** More samples, a better $\kappa$, a larger model or another function of the hidden state leave the result unchanged, because E1 covers them all. This is the limit found in Week 1.11: the epistemic term of an ensemble measures disagreement, and members that agree and are wrong give zero. Semantic entropy of a misconception is *correctly* low: the model's answers do not spread.

**Where the assumption can fail.** E2 says that nothing in the corpus hints at the falsehood. Real misconceptions may be phrased differently, contradict neighbouring facts or concentrate in a topic; then a score, and above all a probe with labels, can do better than one half. That is a property of the corpus to be tested. The way out that does not depend on luck is information from outside the corpus: retrieval, a second source, a measurement.

**A ceiling.** Let a share $\pi$ of all errors be misconceptions that are exchangeable with *all* right answers. AUROC is linear in the distribution of the errors, so its expectation is at most $(1 - \pi) \cdot 1 + \pi \cdot \tfrac12 = 1 - \pi/2$.

> **Why?** An ambiguous question ("How deep is the band?", with no band named) is answered acceptably every time, with two different values. What is its semantic entropy, and what does a detector of errors do with it?

## 6. Result 4: the metric is part of the experiment

Let $T$ mean "the answer is right", with $P(T) = a$, and $A$ the AUROC of a score $u$ for the errors.

**(a) A judge whose mistakes ignore the score.** Of the answers the judge calls wrong, a share $\alpha$ is right; of those it calls right, a share $\beta$ is wrong; and given $T$, the judge's verdict is independent of $u$.

**Claim.** The measured AUROC is $A' = \tfrac12 + (1 - \alpha - \beta)\big(A - \tfrac12\big)$.

*Derivation.* AUROC is linear in the score distribution of each group. The groups are mixtures, $(1 - \alpha)E + \alpha R$ and $(1 - \beta)R + \beta E$, with $E$ and $R$ the distributions for errors and right answers. Comparing $E$ with $R$ gives $A$, $R$ with $E$ gives $1 - A$, a distribution with itself $\tfrac12$. Hence $A' - \tfrac12 = \big[(1 - \alpha)(1 - \beta) - \alpha\beta\big]\big(A - \tfrac12\big)$. $\qquad\blacksquare$

All methods shrink towards one half by the same factor: differences become harder to see, and the order is kept (for $\alpha + \beta < 1$).

**(b) A metric that reads the form.** The metric accepts an answer if it is right *and* short; a share $q$ of answers is short, independently of $T$. Word overlap with a brief reference behaves like this: ROUGE-L F1 of a right answer with $n$ words against a two-word reference is $4/(n + 2)$, which exceeds 0.5 only for $n \le 5$.

**Claim.** The indicator "long" has AUROC $\tfrac12$ for real errors and, for errors as the metric defines them,

$$A'_\text{length} = \frac12 + \frac{1 - q}{2(1 - aq)} .$$

A score $u$ that is independent of the form given $T$ gets $A' = \dfrac{(1 - a)A + \tfrac12a(1 - q)}{1 - aq}$.

*Derivation.* The accepted answers, mass $aq$, are all short. The rejected ones have mass $1 - aq$. All long answers, mass $1 - q$, are among them. A rejected answer is long with probability $(1 - q)/(1 - aq)$ and then wins against any accepted one; otherwise it ties. This gives the first formula. For $u$: rejected answers are real errors (mass $1 - a$, AUROC $A$ against right answers) or right and long ones (mass $a(1 - q)$, distributed as right answers, AUROC $\tfrac12$). $\qquad\blacksquare$

With $a = 0.7$, $q = 0.5$: length scores 0.88 while knowing nothing, and a good score with $A = 0.80$ is reported at 0.64. The ranking is inverted by the metric.

## 7. The lab, and the literature

A transformer with about 180 000 parameters was trained on a synthetic corpus and scored on 540 questions (accuracy 0.60 by meaning). AUROC for wrong answers:

| Score | Semantic metric | ROUGE-L > 0.5, two-word reference | Misconception against known |
|---|---|---|---|
| length of the answer | 0.53 | **0.81** | 0.53 |
| answer log-probability, sum | 0.67 | 0.74 | 0.57 |
| sequence entropy | 0.63 | 0.65 | 0.51 |
| semantic entropy (counts) | 0.67 | 0.58 | 0.49 |
| semantic entropy, weighted | **0.69** | 0.58 | 0.51 |
| P(True) | 0.66 | 0.61 | 0.53 |
| stated word | 0.50 | 0.50 | 0.50 |
| probe, 360 semantic labels | 0.56 | 0.52 | 0.51 |

Bootstrap intervals have half-widths of about 0.05 and overlap among the four scores between 0.66 and 0.69; their order is not established. Semantic entropy minus length is $+0.14$ $[0.08, 0.20]$ under one metric and $-0.23$ $[-0.29, -0.17]$ under the other. Formula (b) with the lab's $a = 0.60$, $q = 0.66$ predicts 0.78 for length and 0.61 for semantic entropy; the lab's answers have more than two lengths.

- **Janiak et al.** (2025) argue that ROUGE, judged against humans, has high recall and very low precision; that several established detectors lose up to 45.9 % when scored by metrics closer to human judgement; and that a heuristic on answer length can keep up with elaborate detectors. The lab reproduces the third point and, for some scores, the second. It does not reproduce the first: its lexical metric rejects right answers and accepts no wrong one. With a sentence as the reference, a quarter of the answers it accepts are wrong, and the sign of the length effect flips.
- **Mei et al.** (2025) study reasoning models that state their confidence. They find it often above 85 %, in particular for wrong answers; more reasoning made the overconfidence worse; and letting models review their own reasoning traces helped some and harmed another. The lab has no reasoning model and does not test this. It shows only one source of inflated statements: the word "certain" is predicted from the habits of the authors in the corpus. All answers were declared certain at an accuracy of 0.60.
- **Shorinwa et al.** (2025) survey and classify the methods; the four families above are a simpler scheme for this week.

## 8. Worked example

Strings and assumed probabilities: "O2-A" 0.40, "the O2-A band" 0.20, "the A band at 760 nm" 0.10; "O2-B" 0.15, "the B band at 687 nm" 0.05; "a water vapour band" 0.10.

1. $H(S) = 1.583$.
2. Pushforward: $P = (0.7, 0.2, 0.1)$, $H(C) = 0.802$.
3. $H(S \mid C) = 0.7 \times 0.956 + 0.2 \times 0.562 + 0 = 0.781$; the sum is 1.583.
4. Ten samples: leading bias $-2/20 = -0.10$, rigorous bound $-\log1.2 = -0.18$.
5. A judge that does not recognise "the A band at 760 nm" as the O2-A band splits 0.7 into $0.6 + 0.1$: $H(C)$ rises by $0.7\,h(1/7) = 0.287$ to 1.089.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| S2, fixed $\kappa$ | Cluster errors raise (splits) or lower (merges) the entropy; merges hide real disagreement |
| M1, independent draws from $p$ | Nucleus or low-temperature sampling estimates the entropy of a *different*, sharper distribution |
| $MP_c \gg 1$ | No formula for the bias; $\hat H$ saturates at $\log M$ |
| E2, exchangeability | Misconceptions with a signature can be detected, through that signature |
| Judge independent of the score | Result 4(b): the ranking can invert |

## 10. Common misconceptions

1. *"Low semantic entropy means the answer is right."* It means the model keeps giving this answer.
2. *"High semantic entropy means the model is wrong."* The question may have several right answers.
3. *"AUROC 0.9 means the confidence can be used as a probability."* AUROC is unchanged by any increasing transformation; calibration needs its own check (Week 2.8).
4. *"More samples solve it."* They reduce bias and noise of $\hat H$. Result 3 does not contain $M$.
5. *"The model said 95 %."* The number is generated text. It is a probability only if it has been checked against outcomes.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Pushforward | $H(C) = H(S) - H(S \mid C) \le H(S)$ | fixed $\kappa$, $H(S) < \infty$ |
| Plug-in bias | $-\mathbb E\,\mathrm{KL}(\hat p\,\|\,P)$, within $[-\log(1 + \tfrac{K-1}{M}), 0]$ | independent draws, $K < \infty$ |
| Leading term | $-(K - 1)/2M$ | all $MP_c \gg 1$ |
| Blind spot | expected AUROC $\tfrac12$ for misconceptions against known facts | exchangeability |
| Noisy judge | $A' - \tfrac12 = (1 - \alpha - \beta)(A - \tfrac12)$ | verdict independent of the score given $T$ |
| Length | $\tfrac12 + (1 - q)/2(1 - aq)$ | form independent of $T$ |

- Entropy of a function, chain rule: Cover & Thomas, *Elements of Information Theory*, chapter 2.
- Bias of the plug-in entropy and its bounds: Paninski, Neural Computation 15 (2003); the correction goes back to Miller (1955).
- Semantic entropy, its estimators and its scope: Kuhn, Gal & Farquhar (arXiv:2302.09664); Farquhar et al., Nature 630 (2024). P(True): Kadavath et al. (arXiv:2207.05221).
- Evaluation and overconfidence: Janiak et al. (arXiv:2508.08285); Mei et al. (arXiv:2506.18183); survey: Shorinwa et al. (arXiv:2412.05563). The statements about the first two rest on their abstracts.
- Numbers of this week: `tests/` in this folder.
