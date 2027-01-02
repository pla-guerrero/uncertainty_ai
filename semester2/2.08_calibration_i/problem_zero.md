# Problem zero — Week 2.8

Thirty minutes, before you read the notes.

A classifier labels each pixel of a flight as sunlit or shaded and attaches a probability. You have 1000 pixels that were labelled by hand and were not used in training.

1. For 200 of the pixels the classifier says "shaded, 90 %". Of these, 164 are shaded. Is the classifier wrong at this level, or could this be chance? Answer the same question for a group of 20 pixels of which 16 are shaded.
2. You sort the 1000 pixels into 15 groups by forecast probability and compute, over the groups, the weighted average of |observed frequency − mean forecast|. What value do you expect if the classifier's probabilities are exactly right? If it is not zero: roughly how large, and does it go up or down when you use 50 groups instead?
3. Suppose the classifier's log-odds are all twice too large. Propose a repair with one free number, and a criterion for choosing that number from the labelled pixels. Does your repair change which pixels are called shaded?
4. In your scene 30 % of the pixels are shaded. The classifier's log-odds are twice too far from the log-odds of that base rate. Does the repair of question 3 still work? Test it on a pixel for which the classifier has no evidence either way.
5. A retrieval reports $F \pm u$ for every pixel. Over the field, the 90 % intervals contain the reference value for 90 % of the pixels. Describe a retrieval for which this is true although the $u$ of every single pixel is wrong, and a plot that would expose it.

Write your attempt at the top of `attempt.md`. Then read the notes.
