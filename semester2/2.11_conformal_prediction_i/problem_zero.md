# Problem zero — Week 2.11

Thirty minutes, before you read the notes.

A regression predicts the fluorescence $F$ of a pixel from its two band radiances. You do not trust its error model. You have 19 further pixels, drawn like the ones you will meet in use, for which $F$ is known, and you compute the 19 absolute errors of the prediction.

1. You want an interval $\hat F \pm q$ that contains the true $F$ of the next pixel with probability at least 0.90, whatever the distribution of the errors. Which of the 19 sorted errors do you take for $q$: the 17th, the 18th or the 19th? Argue from the rank of the next pixel's error among all 20.
2. What did you assume about the 20 pixels in question 1? Is independence needed? Give an example of dependent pixels for which your argument still holds, and one for which it fails.
3. You repeat the whole exercise with a different set of 19 pixels and obtain a different $q$. Each $q$, once fixed, gives intervals that cover some fraction of all future pixels. Is that fraction 0.90 for both? If not, guess how much it varies from one set of 19 to another, and how that changes with 1000 pixels instead of 19.
4. Bright pixels are noisier than dark ones. Your interval has the same width for all. Who receives more than 90 % and who less? Propose a change to the error you rank that would even this out, without giving up the argument of question 1.
5. With only 8 pixels, what is the narrowest interval for which the 0.90 statement of question 1 can be made?

Write your attempt at the top of `attempt.md`. Then read the notes.
