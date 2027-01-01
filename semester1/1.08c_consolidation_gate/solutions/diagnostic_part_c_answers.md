# Diagnostic for Part C — answers

1. $0.01 \times 0.95/(0.01 \times 0.95 + 0.99 \times 0.05) = 0.161$. Most flagged pixels are unaffected.
2. $p(\theta \mid y) = p(y \mid \theta)\,p(\theta)/p(y)$: posterior, likelihood, prior, evidence (marginal likelihood).
3. Precisions add: $1/4 + 1 = 1.25$, so the variance is 0.8. Mean $= (10/4 + 12/1)/1.25 = 11.6$.
4. $\mathrm{Beta}(2 + 7, 2 + 3) = \mathrm{Beta}(9, 5)$, mean $9/14 = 0.643$.
5. $p(x) = \int p(x, y)\,dy$; $p(y \mid x) = p(x, y)/p(x)$.
6. True, where the flat prior is defined; note that "flat" depends on the parametrisation.
7. Independence makes the joint density a product, and the logarithm of a product is a sum.
8. Mean $\rho x_2$, variance $1 - \rho^2$.
9. Credible: given the data and the prior, the parameter lies in the interval with the stated probability. Confidence: the procedure covers the fixed true value in the stated fraction of repetitions.
10. The mean for squared error; the median for absolute error.

**Prerequisite pointers.** Items 1–2, 5: Week 1.2, conditional probability. Items 3, 8: the Gaussian identities in `NOTATION.md`. Item 9: Week 1.3. Item 10 is the subject of Week 1.12; a wrong answer here costs nothing.
