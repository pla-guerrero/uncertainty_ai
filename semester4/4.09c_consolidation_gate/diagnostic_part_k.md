# Diagnostic for Part K — foundation models, evaluation, standards

20 minutes, closed-book, ten items, one point each. Answers in `solutions/diagnostic_part_k_answers.md`. Eight or more: a week of Part K whose subject you already know may be done in sprint mode. Five or fewer: read the prerequisite pointers in the answers before Week 4.10.

1. A language model gives four answers with probabilities 0.4, 0.3, 0.2 and 0.1. The first two mean the same. Compute the entropy over the answers and over the meanings, in nats. Can the second ever be the larger?
2. A question has two possible meanings of the answer, with probabilities 0.9 and 0.1. You draw five answers and compute the entropy of the observed frequencies. How probable is the result zero? Is the estimate biased, and in which direction?
3. Confidence scores of three correct answers are 0.9, 0.7 and 0.6, those of two wrong ones 0.8 and 0.3. Compute the AUROC of the score.
4. Each of 99 calibration documents receives as its score the smallest threshold at which no false claim is left in it. The scores are exchangeable with that of a new document and have no ties. Which order statistic is the threshold for 90 %, and over what is the 90 % a probability?
5. An agent takes eight steps, each correct with probability 0.95. What is the probability that all are correct if they are independent, and what is the lower bound without any assumption on dependence?
6. Bayesian linear regression on one frozen feature: weight $w \sim \mathcal N(0, 1)$, noise variance 0.25, one training case with feature value 2. Give the posterior variance of $w$ and the predictive variance at the feature value 3.
7. A benchmark has 50 passages with ten questions each. The score of a question has standard deviation 0.5, and two questions on one passage have correlation 0.2. Give the standard error of the mean score, once as if all questions were independent and once correctly.
8. Two models answer the same 400 independent questions. Each score has standard deviation 0.4 and the two are correlated with 0.8. Give the standard error of the difference of the means, and its value if the correlation is ignored.
9. A wrong answer costs 1, an abstention 0.15, a correct answer nothing. From which probability of being correct do you answer? What must be true of the probabilities?
10. Twenty models that are in truth no better than the baseline are each tested at 5 %, independently. How many false findings do you expect, how probable is at least one, and which level per test keeps that probability below 5 %?
