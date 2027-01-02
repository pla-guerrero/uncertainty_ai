# Diagnostic for Part K — answers

1. Over the answers 1.280 nats. Over the meanings, with 0.7, 0.2 and 0.1, 0.802 nats. No: merging answers is a function of the answer, and a function cannot have more entropy than its argument.
2. All five agree with probability $0.9^5 + 0.1^5 = 0.59$. The true entropy is 0.325 nats; the estimate is 0.219 on average. Entropy is concave, so the entropy of observed frequencies is too low on average.
3. Of the six pairs of a correct and a wrong answer, 0.9 wins two, 0.7 one and 0.6 one: $4/6 = 0.67$.
4. $\lceil 100 \times 0.9\rceil = 90$: the 90th smallest. The probability is over the calibration documents and the new document together, not for this document and not for one calibration set.
5. $0.95^8 = 0.66$. Without independence the union bound gives $1 - 8 \times 0.05 = 0.60$.
6. Posterior variance $1/(1 + 2^2/0.25) = 1/17 = 0.059$. Predictive variance $0.25 + 9/17 = 0.78$.
7. As if independent: $0.5/\sqrt{500} = 0.022$. The design effect is $1 + 9 \times 0.2 = 2.8$, and the standard error $0.022\sqrt{2.8} = 0.037$.
8. The difference has standard deviation $0.4\sqrt{2(1 - 0.8)} = 0.253$ and its mean the standard error 0.013. With the correlation ignored: $0.4\sqrt2/20 = 0.028$.
9. Answer if the expected cost $1 - p$ is below 0.15, so from $p = 0.85$. The probabilities must be calibrated; with overconfident ones the rule answers too often.
10. One on average. At least one with probability $1 - 0.95^{20} = 0.64$. Bonferroni: $0.05/20 = 0.0025$ per test.

**Prerequisite pointers.** Items 1, 2: Week 1.11, entropy; Week 3.13, Result 1, for the bias of an entropy from few samples. Items 3, 9: Week 3.7 (the receiver operating characteristic; the reject option). Item 4: Week 2.11. Items 5, 10: Week 1.4 (union bound, Bonferroni). Item 6: Week 1.9. Item 7: Week 1.2 (design effect) and Week 2.14 (clusters). Item 8: Week 1.1 (correlation) and Week 4.3, Result 5. The first half of item 1 and item 4 are close to the start of Weeks 4.10 and 4.11; a wrong answer there costs nothing beyond the point.
