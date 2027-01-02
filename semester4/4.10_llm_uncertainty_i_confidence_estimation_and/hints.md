# Hints — Week 4.10

## P1
1. Add the probabilities within each meaning.
2. $H(S \mid C)$ is the difference of the two entropies; check it with $0.6\,H(\tfrac12, \tfrac13, \tfrac16) + 0.4\,H(0.625, 0.375)$.
3. Miller–Madow adds $(\hat K - 1)/2M$, here $1/20$. The leading bias has the same size; the bound is $\log(1 + 1/10)$.

## P2
1. $p(s) = P_{\kappa(s)}\,p(s \mid \kappa(s))$; take $-\log$ and average.
2. $\mathbb E\sum_c\hat p_c\log P_c = \sum_cP_c\log P_c = -H$. Then expand $t\log t$ to second order; $\mathbb V[\hat p_c] = P_c(1 - P_c)/M$.
3. $\sum\hat p\log(\hat p/P) \le \log\sum\hat p^2/P$, and $\sum\hat p^2/P = 1 + \sum(\hat p - P)^2/P$.

## P3
1. A uniform distribution has the entropy $\log K$; ten samples have at most ten different values.
2. A given meaning is missed with probability $(1 - 1/40)^{10}$. All different: $\prod_{i=0}^{9}(1 - i/40)$.
3. Solve $(K - 1)/2M = 0.05$. For the softmax: how many meanings have positive probability?

## P4
1. Write both groups as mixtures of "really wrong" and "really right".
2. AUROC is linear in each of the two distributions; a distribution against itself gives $\tfrac12$.
3. For (c): the shrinkage factor is common to all scores only if the verdict is independent of the score.

## P5
1. Which answers does the metric reject? Split them into long and short.
2. A rejected long answer beats every accepted one; a rejected short one ties.
3. F1 $= 2\ell/(n_\text{answer} + n_\text{reference})$ with $\ell$ the common subsequence. For the sentence: nine words each, seven in common.

## P6
1. Given the scores, every assignment of the label "false" is equally likely.
2. AUROC for a mixture of errors is the mixture of the AUROCs.
3. Solve $0.666 = (1 - \pi) \times 0.798 + \pi A$. The right answers include the ambiguous questions.

## C1
1. Week 1.11: $H(\bar p) = \overline{H(p_m)} + I$.
2. $H(0.9, 0.1) = 0.325$, $H(0.95, 0.05) = 0.199$.
3. Which of the three numbers is zero when the members agree?

## C2
1. Week 3.7: answer where the probability of error is at most the price of abstaining.
2. Believed probability of error 0.05; actual 0.402.
3. Compare 0.402 with 0.2.

## C3
1. Week 1.5: averaging and fixed patterns.
2. $2/\sqrt{10}$, and a term that does not shrink.
3. What is common to all ten sampled answers?
