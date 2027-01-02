# Diagnostic for Part G — predictive uncertainty with guarantees

20 minutes, closed-book, ten items, one point each. Answers in `solutions/diagnostic_part_g_answers.md`. Eight or more: Week 2.8 may be done in sprint mode. Five or fewer: read the prerequisite pointers in the answers before Week 2.8.

1. A classifier says "0.70" for 300 independent cases, and 186 of them are positive. Is the statement tenable? Give a test statistic.
2. Predictive distributions are normal with the right mean, but their standard deviation is half the true one. What shape does the histogram of the probability integral transform have?
3. Which constant minimises the expected pinball loss at level 0.9? Evaluate it for $Y \sim \mathcal N(2, 0.5^2)$.
4. Define exchangeability of $Z_1, \dots, Z_n$. Give an example that is exchangeable but not independent.
5. Ten exchangeable scores have no ties. What is the probability that the tenth is at most the eighth smallest of the first nine?
6. A coverage probability has the distribution $\mathrm{Beta}(90, 10)$. Give its mean and standard deviation.
7. A bin holds 100 independent cases whose true probability is 0.5. What is the expected absolute difference between the observed frequency and 0.5, in the normal approximation?
8. Training data are 80 % wheat and 20 % maize; the field to be mapped is half and half. Which weights turn training averages into averages for the field? The error rate is 5 % on wheat and 20 % on maize: give it for the training mixture and for the field.
9. Two instruments measure the same varying quantity $T$ with errors that are independent of $T$ and of each other. Express the error variance of the first by the variances and the covariance of the two readings.
10. The predictor of a regression has true variance 9 and is measured with independent noise of variance 1. What does the least-squares slope tend to, relative to the true slope?
