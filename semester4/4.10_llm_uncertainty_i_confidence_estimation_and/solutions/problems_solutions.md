# Solutions — Week 4.10

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`; lab values by `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 3.** It aims at $H(S \mid C)$, the part that belongs to the phrasing: longer answers have more ways of being phrased and a smaller $p(s)$. Dividing by the length assumes that the phrasing contributes in proportion to the number of words. It does not: two short answers with different meanings and two long paraphrases are treated by the same rule, which looks at neither meaning. Normalisation changes the scale of $\log p(s)$; clustering changes the random variable whose entropy is taken. Only the second gives zero for ten paraphrases of one statement.

**Section 5.** The model splits its answers over the two values, so $H(C)$ is near $\log2 = 0.69$ for equal shares, higher than for most known facts. A detector of errors flags the question although every answer is acceptable. In the lab semantic entropy separates ambiguous questions from known facts with an AUROC of 0.97, while the model answers 84 % of the ambiguous ones acceptably. The spread is real; it belongs to the question and not to the model's ignorance. The useful reaction is to ask which band is meant, not to abstain.

---

## P1

(a) Pushforward $(0.6, 0.4)$; $H(C) = 0.673$; $H(S) = 1.544$; $H(S \mid C) = 0.871$. Check: $0.6 \times 1.011 + 0.4 \times 0.662 = 0.871$.

(b) $\hat p = (0.8, 0.2)$: $\hat H = 0.500$. Corrected: $0.500 + 1/20 = 0.550$.

(c) The leading bias is $-(2 - 1)/20 = -0.05$ (the exact value, summing over the binomial distribution, is $-0.053$). The bound is $-\log1.1 = -0.095$. The shortfall of this one sample, $-0.17$, is mostly sampling noise and not bias.

## P2

(a) Each string of positive probability lies in one cluster, so $p(s) = P_{\kappa(s)}\,p(s \mid \kappa(s))$. Then
$$H(S) = -\sum_sp(s)\log P_{\kappa(s)} - \sum_sp(s)\log p(s \mid \kappa(s)) = -\sum_cP_c\log P_c + \sum_cP_cH(S \mid C = c) = H(C) + H(S \mid C).$$
The second term is an average of entropies, hence non-negative. It is zero exactly if each cluster of positive probability contains one string of positive probability, that is, if $\kappa$ is one-to-one on the support. Finite $H(S)$ is needed to subtract.

(b) $\mathbb E\hat p_c = P_c$ gives $\mathbb E\sum_c\hat p_c\log P_c = \sum_cP_c\log P_c = -H$. Therefore $\mathbb E\hat H - H = -\mathbb E\sum_c\hat p_c\log\hat p_c + \mathbb E\sum_c\hat p_c\log P_c = -\mathbb E\,\mathrm{KL}(\hat p\,\|\,P) \le 0$. For the leading term expand $\varphi(t) = t\log t$: the linear term has expectation zero, the quadratic term is $\mathbb V[\hat p_c]/2P_c = (1 - P_c)/2M$, and the sum over $c$ is $(K - 1)/2M$. The next terms involve third and fourth central moments, both $O(M^{-2})$. Hence $\mathbb E\hat H - H = -(K - 1)/2M + O(M^{-2})$ for fixed $P$.

(c) The logarithm is concave and $\hat p$ is a probability vector: $\sum\hat p_c\log(\hat p_c/P_c) \le \log\sum\hat p_c^2/P_c$. Since $\sum_c(\hat p_c - P_c)^2/P_c = \sum\hat p_c^2/P_c - 1$, the argument is $1 + \chi^2$. Jensen for the expectation, with $\mathbb E\chi^2 = \sum_c(1 - P_c)/M = (K - 1)/M$, gives $\mathbb E\,\mathrm{KL} \le \log(1 + (K - 1)/M)$.

## P3

(a) $H(C) = \log40 = 3.69$. At most $\log10 = 2.30$. Expected number of different meanings: $40\big(1 - 0.975^{10}\big) = 8.9$.

(b) $\prod_{i=0}^{9}(1 - i/40) = 0.29$. The Miller–Madow value is then $2.303 + 9/20 = 2.75$, still 0.94 below the truth. The correction counts the meanings that were seen; thirty were not.

(c) $3/2M = 0.05$ gives $M = 30$. For a softmax output every string has positive probability and $K$ is the number of all meanings that can be expressed, most with $MP_c \ll 1$. The expansion requires $MP_c \gg 1$ for each of them. The bias is then finite, negative and not given by the formula.

## P4

(a) Assumption: given whether the answer is really right, the judge's verdict is independent of the score. The group called wrong has score distribution $(1 - \alpha)E + \alpha R$, the group called right $(1 - \beta)R + \beta E$. Write $A(F, G)$ for the probability that a draw from $F$ exceeds one from $G$ (ties one half); it is linear in each argument, $A(F, F) = \tfrac12$, $A(G, F) = 1 - A(F, G)$. So
$$A' = (1 - \alpha)(1 - \beta)A + \tfrac12(1 - \alpha)\beta + \tfrac12\alpha(1 - \beta) + \alpha\beta(1 - A).$$
Subtract $\tfrac12$: the terms with one contamination vanish, and $A' - \tfrac12 = [(1 - \alpha)(1 - \beta) - \alpha\beta](A - \tfrac12) = (1 - \alpha - \beta)(A - \tfrac12)$.

(b) Factor 0.85: 0.6445 and 0.585. The difference shrinks from 0.07 to 0.06, and the order stays.

(c) The common factor. A verdict that depends on length depends, given the truth, on every score that is related to length. Scores then gain or lose by different amounts, and the ranking can change: P5.

## P5

(a) $\tfrac12 + 0.5/(2 \times 0.65) = 0.885$. For real errors it is $\tfrac12$: the form is independent of being right.

(b) $(0.3 \times 0.80 + 0.35 \times 0.5)/0.65 = 0.638$. More than half of the "errors" are right answers in long form, which the score rightly does not flag.

(c) $F_1 = 2\ell/(n + 2) = 4/(n + 2) > 0.5$ for $n < 6$: two to five words. With the sentence as the reference, the wrong answer shares seven of nine words: $F_1 = 14/18 = 0.78$, accepted. A short right answer of two words has $4/11 = 0.36$ and is rejected. The metric has changed the direction of its error, not removed it.

## P6

(a) Given everything the score uses, all permutations of the labels "the documented value is false" over the well-documented facts are equally probable. Then the false fact $i$ and the true fact $j$ of a random pair are a uniformly random ordered pair, and $(i, j)$ and $(j, i)$ are equally likely. The indicator $a_{ij}$ (one half for ties) satisfies $a_{ij} + a_{ji} = 1$, so its mean is $\tfrac12$. Averaging over the scores keeps it there.

(b) $1 - 0.355/2 = 0.82$. This assumes that the misconceptions are exchangeable with all the right answers, which is nearly but not exactly so in the lab: some right answers are to ambiguous questions.

(c) $A = (0.666 - 0.645 \times 0.798)/0.355 = 0.43$. Against *known* facts the value is 0.49, as Result 3 demands. The right answers also include the ambiguous questions, which have a high semantic entropy. Misconceptions look more confident than the average right answer.

---

## C1

*Week 1.11.* First question: mean probabilities $(0.5, 0.5)$, total 0.693; mean member entropy 0.325; difference 0.368. Second: total 0.199, mean 0.199, difference 0. The second is the dangerous one: both members agree on a false meaning, and all three numbers are small. Disagreement between models trained on one corpus is as blind to the corpus's errors as semantic entropy is.

## C2

*Week 3.7.* The believed probability of error is 0.05, below the price 0.2, so it answers everything and pays 0.402 per question. Abstaining always would cost 0.2. Recalibrated to a constant 0.598 the rule would abstain always. To do better than 0.2 it needs a score that *ranks*, so that some questions have a probability of error below 0.2: calibration alone fixes the price paid, ranking creates the gain.

## C3

*Week 1.5.* The scatter suggests $2/\sqrt{10} = 0.63\,\%$; the real value is $\sqrt{0.4 + 1} = 1.18\,\%$. The fixed error of the pixel is the same in all ten frames and leaves no trace in their scatter. Ten samples from one language model are ten frames from one pixel: their spread measures the sampling distribution, and what the model has learnt wrongly is common to all of them. The remedy has the same form too: an independent reference.
